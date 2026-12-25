# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.optim import Optimizer

from rlinf.hybrid_engines.fsdp import DTensor, Replicate
from rlinf.hybrid_engines.fsdp.optim import (
    CompositeOptimizer,
    build_adamw,
    group_params_by_lr,
)

try:
    from torch.distributed.tensor import Shard
except ImportError:
    from torch.distributed._tensor import Shard  # type: ignore[no-redef]

DEFAULT_MUON_EXCLUDE_PATTERNS: tuple[str, ...] = (
    "embed",
    "lm_head",
    "norm",
    "bias",
)
_SUPPORTED_ADJUST_LR_FNS: tuple[str, ...] = ("match_rms_adamw", "original")
_MEGABATCH_MAX_GROUP_SIZE: int = 32
_MEGABATCH_MAX_BUFFER_BYTES: int = 256 * 1024 * 1024


def _megabatch_chunk_size(
    padded_global_dim: int,
    other_dim: int,
    *,
    max_group_size: int = _MEGABATCH_MAX_GROUP_SIZE,
    max_buffer_bytes: int = _MEGABATCH_MAX_BUFFER_BYTES,
) -> int:
    """Return the 2D mega-batch size bounded by count and gathered BF16 bytes."""
    bytes_per_matrix = max(1, padded_global_dim * other_dim * torch.bfloat16.itemsize)
    return max(1, min(max_group_size, max_buffer_bytes // bytes_per_matrix))


def _can_orthogonalize_locally(param: DTensor) -> bool:
    """Return True if each local shard holds complete trailing ``[-2, -1]`` matrices."""
    for placement in param.placements:
        if isinstance(placement, Replicate):
            continue
        if isinstance(placement, Shard) and placement.dim < param.ndim - 2:
            continue
        return False
    return True


def _single_shard_2d_info(
    param: DTensor,
) -> tuple[dist.ProcessGroup, int, int, int] | None:
    """Return ``(pg, world_size, local_rank, shard_dim)`` for 1-axis sharded 2D DTensors."""
    if param.ndim != 2 or not dist.is_initialized():
        return None
    shard_info: tuple[dist.ProcessGroup, int, int, int] | None = None
    for mesh_dim, placement in enumerate(param.placements):
        if isinstance(placement, Replicate):
            continue
        if isinstance(placement, Shard):
            if shard_info is not None:
                return None
            ws = param.device_mesh.size(mesh_dim)
            if ws <= 1:
                continue
            shard_info = (
                param.device_mesh.get_group(mesh_dim),
                ws,
                param.device_mesh.get_local_rank(mesh_dim),
                placement.dim,
            )
            continue
        return None
    return shard_info


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Orthogonalize 2D or batched 3D updates with quintic Newton-Schulz iterations."""
    if grad.ndim < 2:
        raise ValueError(
            f"Newton-Schulz orthogonalization requires ndim >= 2, got {grad.ndim}."
        )
    if steps < 1:
        raise ValueError(f"Expected ns_steps >= 1, got {steps}.")

    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.to(torch.bfloat16)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT

    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    for _ in range(steps):
        gram = x @ x.mT
        if gram.ndim == 2:
            poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.addmm(x, poly, x, beta=a)
        elif gram.ndim == 3:
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            x = torch.baddbmm(x, poly, x, beta=a)
        else:
            poly = b * gram + c * (gram @ gram)
            x = a * x + poly @ x

    if transposed:
        x = x.mT
    return x


def adjust_muon_lr_scale(shape: torch.Size, adjust_lr_fn: str) -> float:
    """Return the matrix-shape learning-rate multiplier for Muon updates."""
    rows, cols = shape[-2], shape[-1]
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * math.sqrt(max(rows, cols))
    if adjust_lr_fn == "original":
        return math.sqrt(max(1.0, rows / cols))
    raise ValueError(
        f"Unsupported Muon adjust_lr_fn {adjust_lr_fn!r}; "
        f"expected one of {_SUPPORTED_ADJUST_LR_FNS}."
    )


class Muon(Optimizer):
    """Momentum Orthogonalized by Newton-Schulz with FSDP2 DTensor support.

    Stores momentum buffers sharded like the parameters so PyTorch DCP
    checkpoints and FSDP2 offload work without special casing. When a parameter
    is a ``DTensor``, the momentum update is gathered for orthogonalization and
    redistributed back to the parameter's local shard placement.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        adjust_lr_fn: str = "match_rms_adamw",
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Expected non-negative lr, got {lr}.")
        if weight_decay < 0.0:
            raise ValueError(f"Expected non-negative weight_decay, got {weight_decay}.")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Expected 0 <= momentum < 1, got {momentum}.")
        if ns_steps < 1:
            raise ValueError(f"Expected ns_steps >= 1, got {ns_steps}.")
        if eps <= 0.0:
            raise ValueError(f"Expected positive eps, got {eps}.")
        if adjust_lr_fn not in _SUPPORTED_ADJUST_LR_FNS:
            raise ValueError(
                f"Unsupported Muon adjust_lr_fn {adjust_lr_fn!r}; "
                f"expected one of {_SUPPORTED_ADJUST_LR_FNS}."
            )

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "eps": eps,
            "adjust_lr_fn": adjust_lr_fn,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Apply one Muon optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            adjust_lr_fn = group["adjust_lr_fn"]

            megabatch_buckets: dict[
                tuple[int, int, int, int, tuple[int, int]],
                tuple[
                    dist.ProcessGroup,
                    int,
                    int,
                    int,
                    list[DTensor],
                    list[torch.Tensor],
                ],
            ] = {}

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients.")
                if param.ndim < 2:
                    raise ValueError(
                        f"Muon requires parameters with ndim >= 2, got shape {tuple(param.shape)}."
                    )

                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(param)

                buf = state["momentum_buffer"]

                if (
                    isinstance(param, DTensor)
                    and isinstance(buf, DTensor)
                    and isinstance(grad, DTensor)
                    and grad.device_mesh == buf.device_mesh
                    and grad.placements == buf.placements
                ):
                    buf_local = buf.to_local()
                    grad_local = grad.to_local()
                    if grad_local.dtype != buf_local.dtype:
                        grad_local = grad_local.to(buf_local.dtype)
                    buf_local.lerp_(grad_local, 1.0 - momentum)
                    if lr == 0.0:
                        continue

                    update_local = (
                        grad_local.lerp(buf_local, momentum) if nesterov else buf_local
                    )
                    if _can_orthogonalize_locally(param):
                        local_param = param.to_local()
                        if local_param.numel() > 0:
                            scale = adjust_muon_lr_scale(param.shape, adjust_lr_fn)
                            local_ortho = zeropower_via_newtonschulz5(
                                update_local, steps=ns_steps, eps=eps
                            )
                            if weight_decay != 0.0:
                                local_param.mul_(1.0 - lr * weight_decay)
                            local_param.add_(
                                local_ortho.to(local_param.dtype), alpha=-lr * scale
                            )
                        continue

                    shard_2d = _single_shard_2d_info(param)
                    if shard_2d is not None:
                        pg, ws, rk, shard_dim = shard_2d
                        key = (
                            id(pg),
                            ws,
                            rk,
                            shard_dim,
                            (int(param.shape[0]), int(param.shape[1])),
                        )
                        bucket = megabatch_buckets.get(key)
                        if bucket is None:
                            bucket = (pg, ws, rk, shard_dim, [], [])
                            megabatch_buckets[key] = bucket
                        bucket[4].append(param)
                        # Newton-Schulz runs in bf16; pre-casting shards halves
                        # queued shard memory, NCCL traffic, and gather buffers.
                        bucket[5].append(update_local.to(torch.bfloat16))
                        continue

                    update = DTensor.from_local(
                        update_local,
                        device_mesh=param.device_mesh,
                        placements=param.placements,
                        run_check=False,
                    )
                else:
                    grad_buf = grad if grad.dtype == buf.dtype else grad.to(buf.dtype)
                    buf.lerp_(grad_buf, 1.0 - momentum)
                    if lr == 0.0:
                        # Skip full-tensor all-gather and Newton-Schulz when lr is
                        # zero (including warmup_optimizer_state initialization).
                        continue
                    update = grad_buf.lerp(buf, momentum) if nesterov else buf

                scale = adjust_muon_lr_scale(param.shape, adjust_lr_fn)

                if isinstance(param, DTensor):
                    full_update = update.full_tensor()
                    ortho = zeropower_via_newtonschulz5(
                        full_update, steps=ns_steps, eps=eps
                    )
                    replicated = DTensor.from_local(
                        ortho,
                        device_mesh=param.device_mesh,
                        placements=(Replicate(),) * param.device_mesh.ndim,
                        run_check=False,
                    )
                    local_ortho = replicated.redistribute(
                        device_mesh=param.device_mesh,
                        placements=param.placements,
                    ).to_local()
                    local_param = param.to_local()
                    if weight_decay != 0.0:
                        local_param.mul_(1.0 - lr * weight_decay)
                    local_param.add_(
                        local_ortho.to(local_param.dtype), alpha=-lr * scale
                    )
                else:
                    ortho = zeropower_via_newtonschulz5(update, steps=ns_steps, eps=eps)
                    if weight_decay != 0.0:
                        param.mul_(1.0 - lr * weight_decay)
                    param.add_(ortho.to(param.dtype), alpha=-lr * scale)

            for (
                pg,
                ws,
                rk,
                shard_dim,
                bucket_params,
                bucket_updates,
            ) in megabatch_buckets.values():
                self._step_megabatch_2d(
                    params=bucket_params,
                    local_updates=bucket_updates,
                    pg=pg,
                    world_size=ws,
                    rank=rk,
                    shard_dim=shard_dim,
                    lr=lr,
                    weight_decay=weight_decay,
                    ns_steps=ns_steps,
                    eps=eps,
                    adjust_lr_fn=adjust_lr_fn,
                )

        return loss

    @staticmethod
    def _step_megabatch_2d(
        *,
        params: list[DTensor],
        local_updates: list[torch.Tensor],
        pg: dist.ProcessGroup,
        world_size: int,
        rank: int,
        shard_dim: int,
        lr: float,
        weight_decay: float,
        ns_steps: int,
        eps: float,
        adjust_lr_fn: str,
    ) -> None:
        """All-gather and orthogonalize same-shape 2D sharded DTensors in batches."""
        global_shape = params[0].shape
        scale = adjust_muon_lr_scale(global_shape, adjust_lr_fn)
        global_dim = int(global_shape[shard_dim])
        other_dim = int(global_shape[1 - shard_dim])
        chunk_len = (global_dim + world_size - 1) // world_size
        shard_start = min(global_dim, rank * chunk_len)
        batch_limit = _megabatch_chunk_size(world_size * chunk_len, other_dim)

        for start_idx in range(0, len(params), batch_limit):
            sub_params = params[start_idx : start_idx + batch_limit]
            sub_updates = [
                u.to(torch.bfloat16)
                for u in local_updates[start_idx : start_idx + batch_limit]
            ]
            orig_len = sub_updates[0].size(shard_dim)
            pad_len = chunk_len - orig_len

            if shard_dim == 0:
                stacked_local = torch.stack(sub_updates, dim=1)  # [orig_len, N, K]
                if pad_len > 0:
                    stacked_local = F.pad(stacked_local, (0, 0, 0, 0, 0, pad_len))
                stacked_local = stacked_local.contiguous()
                gathered = torch.empty(
                    (world_size * chunk_len, len(sub_params), stacked_local.size(2)),
                    dtype=stacked_local.dtype,
                    device=stacked_local.device,
                )
                dist.all_gather_into_tensor(gathered, stacked_local, group=pg)
                del stacked_local
                stacked_full = gathered[:global_dim].permute(1, 0, 2).contiguous()
                del gathered
                ortho_full = zeropower_via_newtonschulz5(
                    stacked_full, steps=ns_steps, eps=eps
                )
                del stacked_full
                local_ortho_batch = ortho_full[
                    :, shard_start : shard_start + orig_len, :
                ]
            else:
                stacked_local = torch.stack(sub_updates, dim=0)  # [N, M, orig_len]
                if pad_len > 0:
                    stacked_local = F.pad(stacked_local, (0, pad_len))
                stacked_local = stacked_local.contiguous()
                gather_list = [
                    torch.empty_like(stacked_local) for _ in range(world_size)
                ]
                dist.all_gather(gather_list, stacked_local, group=pg)
                del stacked_local
                stacked_full = torch.cat(gather_list, dim=2)[
                    :, :, :global_dim
                ].contiguous()
                del gather_list
                ortho_full = zeropower_via_newtonschulz5(
                    stacked_full, steps=ns_steps, eps=eps
                )
                del stacked_full
                local_ortho_batch = ortho_full[
                    :, :, shard_start : shard_start + orig_len
                ]

            for idx, param in enumerate(sub_params):
                local_param = param.to_local()
                if local_param.numel() == 0:
                    continue
                if weight_decay != 0.0:
                    local_param.mul_(1.0 - lr * weight_decay)
                local_param.add_(
                    local_ortho_batch[idx].to(local_param.dtype), alpha=-lr * scale
                )


def build_muon(
    named_actor_params: Sequence[tuple[str, torch.nn.Parameter]],
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
    adam_eps: float = 1e-8,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    muon_eps: float = 1e-7,
    adjust_lr_fn: str = "match_rms_adamw",
    exclude_patterns: Sequence[str] | None = None,
    include_3d_params: bool = False,
    lr_multipliers: dict[str, float] | None = None,
    critic_params: Sequence[torch.nn.Parameter] = (),
    value_lr: float | None = None,
    fused_adamw: bool = False,
    require_muon_params: bool = True,
) -> Optimizer:
    """Build a hybrid Muon + AdamW optimizer partitioned by parameter shape and name.

    Matrix weights (2D, or 2D/3D when ``include_3d_params`` is True) that do not
    match ``exclude_patterns`` are optimized with :class:`Muon`; all remaining
    actor parameters and critic parameters are optimized with AdamW.
    """
    if exclude_patterns is None:
        resolved_excludes = DEFAULT_MUON_EXCLUDE_PATTERNS
    else:
        if isinstance(exclude_patterns, (str, bytes)) or not isinstance(
            exclude_patterns, Sequence
        ):
            raise ValueError(
                "exclude_patterns must be a sequence of strings, "
                f"got {type(exclude_patterns).__name__} {exclude_patterns!r}."
            )
        if not all(isinstance(pattern, str) for pattern in exclude_patterns):
            raise ValueError(
                "exclude_patterns entries must be strings, "
                f"got {list(exclude_patterns)!r}."
            )
        resolved_excludes = tuple(exclude_patterns)

    allowed_ndims = (2, 3) if include_3d_params else (2,)
    muon_named: list[tuple[str, torch.nn.Parameter]] = []
    adamw_named: list[tuple[str, torch.nn.Parameter]] = []

    for name, param in named_actor_params:
        if param.ndim in allowed_ndims and not any(
            pattern in name for pattern in resolved_excludes
        ):
            muon_named.append((name, param))
        else:
            adamw_named.append((name, param))

    if require_muon_params and not muon_named:
        raise ValueError(
            "Muon matched no trainable matrix parameters; ensure FSDP2 is used "
            "and check optim.muon_exclude_patterns."
        )

    muon_groups = group_params_by_lr(muon_named, lr, lr_multipliers)
    adamw_groups = group_params_by_lr(
        adamw_named, lr, lr_multipliers, extra_group_kwargs={"betas": betas}
    )
    if critic_params:
        if value_lr is None:
            raise ValueError("value_lr is required when critic_params is non-empty.")
        adamw_groups.append(
            {
                "params": list(critic_params),
                "lr": value_lr,
                "betas": betas,
                "role": "critic",
            }
        )

    optimizers: list[Optimizer] = []
    if muon_groups:
        optimizers.append(
            Muon(
                muon_groups,
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=nesterov,
                ns_steps=ns_steps,
                eps=muon_eps,
                adjust_lr_fn=adjust_lr_fn,
            )
        )
    if adamw_groups:
        optimizers.append(
            build_adamw(
                adamw_groups,
                eps=adam_eps,
                weight_decay=weight_decay,
                fused=fused_adamw,
            )
        )

    if not optimizers:
        raise ValueError("build_muon received no trainable parameters.")
    if len(optimizers) == 1:
        return optimizers[0]
    return CompositeOptimizer(optimizers, lr=lr)

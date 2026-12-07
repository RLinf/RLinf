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
from torch.optim import Optimizer

from rlinf.hybrid_engines.fsdp import DTensor
from rlinf.hybrid_engines.fsdp.optim import CompositeOptimizer, build_adamw

DEFAULT_MUON_EXCLUDE_PATTERNS: tuple[str, ...] = (
    "embed",
    "lm_head",
    "norm",
    "bias",
)
_SUPPORTED_ADJUST_LR_FNS: tuple[str, ...] = ("match_rms_adamw", "original")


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

    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        gram = x @ x.mT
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
                    state["momentum_buffer"] = torch.zeros_like(grad)

                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                update = grad.add(buf, alpha=momentum) if nesterov else buf
                scale = adjust_muon_lr_scale(param.shape, adjust_lr_fn)

                if isinstance(param, DTensor):
                    from torch.distributed.tensor import Replicate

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

        return loss


def _group_by_lr(
    named_params: list[tuple[str, torch.nn.Parameter]],
    base_lr: float,
    lr_multipliers: dict[str, float] | None,
    extra_group_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    extra = extra_group_kwargs or {}
    if not named_params:
        return []
    if not lr_multipliers:
        return [{"params": [p for _, p in named_params], "lr": base_lr, **extra}]

    grouped: dict[float, list[torch.nn.Parameter]] = {}
    for name, param in named_params:
        mult = 1.0
        for pattern, value in lr_multipliers.items():
            if pattern in name:
                mult = float(value)
                break
        grouped.setdefault(base_lr * mult, []).append(param)
    return [
        {"params": params, "lr": lr_value, **extra}
        for lr_value, params in sorted(grouped.items())
    ]


def build_muon(
    named_actor_params: Sequence[tuple[str, torch.nn.Parameter]],
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    adam_eps: float = 1e-8,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    muon_eps: float = 1e-7,
    adjust_lr_fn: str = "match_rms_adamw",
    exclude_patterns: Sequence[str] = DEFAULT_MUON_EXCLUDE_PATTERNS,
    include_3d_params: bool = False,
    lr_multipliers: dict[str, float] | None = None,
    critic_params: Sequence[torch.nn.Parameter] = (),
    value_lr: float | None = None,
    use_fp32_master_params: bool = False,
    fused_adamw: bool = False,
) -> Optimizer:
    """Build a hybrid Muon + AdamW optimizer partitioned by parameter shape and name.

    Matrix weights (2D, or 2D/3D when ``include_3d_params`` is True) that do not
    match ``exclude_patterns`` are optimized with :class:`Muon`; all remaining
    actor parameters and critic parameters are optimized with AdamW.
    """
    allowed_ndims = (2, 3) if include_3d_params else (2,)
    muon_named: list[tuple[str, torch.nn.Parameter]] = []
    adamw_named: list[tuple[str, torch.nn.Parameter]] = []

    for name, param in named_actor_params:
        if param.ndim in allowed_ndims and not any(
            pattern in name for pattern in exclude_patterns
        ):
            muon_named.append((name, param))
        else:
            adamw_named.append((name, param))

    muon_groups = _group_by_lr(muon_named, lr, lr_multipliers)
    adamw_groups = _group_by_lr(
        adamw_named, lr, lr_multipliers, extra_group_kwargs={"betas": betas}
    )
    if critic_params:
        if value_lr is None:
            raise ValueError("value_lr is required when critic_params is non-empty.")
        adamw_groups.append(
            {"params": list(critic_params), "lr": value_lr, "betas": betas}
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
                use_fp32_master_params=use_fp32_master_params,
                fused=fused_adamw,
            )
        )

    if not optimizers:
        raise ValueError("build_muon received no trainable parameters.")
    if len(optimizers) == 1:
        return optimizers[0]
    return CompositeOptimizer(optimizers)

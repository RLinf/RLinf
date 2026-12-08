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
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.optim import Optimizer

from rlinf.scheduler import Worker


class FP32MasterAdamW(Optimizer):
    """AdamW with FP32 state and master weights for low-precision parameters.

    The optimizer keeps the model parameters in their original dtype so the
    forward path is unchanged. For FP16/BF16 parameters, updates are applied to
    an FP32 master copy and then cast back to the model parameter.
    """

    _FP32_STATE_KEYS = ("fp32_master_param", "exp_avg", "exp_avg_sq")

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @staticmethod
    def _new_fp32_tensor_like(param: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(
            param, dtype=torch.float32, memory_format=torch.preserve_format
        )

    def _initialize_state(self, param: torch.Tensor) -> dict[str, Any]:
        if not param.is_floating_point():
            raise TypeError(
                "FP32MasterAdamW only supports floating-point parameters, got "
                f"{param.dtype}."
            )

        state = self.state[param]
        if state:
            return state

        state["step"] = torch.tensor(0.0)
        state["exp_avg"] = self._new_fp32_tensor_like(param)
        state["exp_avg_sq"] = self._new_fp32_tensor_like(param)
        if param.dtype != torch.float32:
            state["fp32_master_param"] = param.detach().to(torch.float32).clone()
        return state

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Apply one AdamW update through FP32 master parameters."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError(
                        "FP32MasterAdamW does not support sparse gradients."
                    )

                state = self._initialize_state(param)
                state["step"].add_(1)
                step = int(state["step"].item())

                update_param = state.get("fp32_master_param", param)
                grad_fp32 = grad.detach().to(torch.float32)
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                update_param.mul_(1.0 - lr * weight_decay)
                exp_avg.lerp_(grad_fp32, 1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1**step
                bias_correction2_sqrt = math.sqrt(1.0 - beta2**step)
                denom = exp_avg_sq.sqrt().div_(bias_correction2_sqrt).add_(eps)
                update_param.addcdiv_(exp_avg, denom, value=-(lr / bias_correction1))

                if update_param is not param:
                    param.copy_(update_param)

        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state without casting FP32 tensors to parameter dtype."""
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups) or any(
            len(saved_group["params"]) != len(current_group["params"])
            for saved_group, current_group in zip(
                saved_groups, self.param_groups, strict=False
            )
        ):
            raise ValueError(
                "Cannot load FP32MasterAdamW state with a different parameter topology."
            )

        saved_to_current = {
            param_id: param
            for saved_group, current_group in zip(
                saved_groups, self.param_groups, strict=True
            )
            for param_id, param in zip(
                saved_group["params"], current_group["params"], strict=True
            )
        }
        fp32_state: dict[torch.Tensor, dict[str, torch.Tensor]] = {}
        state_without_fp32 = {}
        for param_id, saved_state in state_dict["state"].items():
            stripped_state = dict(saved_state)
            param = saved_to_current.get(param_id)
            if param is not None:
                extracted = {}
                for key in (*self._FP32_STATE_KEYS, "step"):
                    value = stripped_state.pop(key, None)
                    if isinstance(value, torch.Tensor):
                        target_device = param.device if key != "step" else value.device
                        target_dtype = torch.float32 if key != "step" else value.dtype
                        extracted[key] = (
                            value.detach()
                            .to(device=target_device, dtype=target_dtype)
                            .clone()
                        )
                if extracted:
                    fp32_state[param] = extracted
            state_without_fp32[param_id] = stripped_state

        state_for_super = dict(state_dict)
        state_for_super["state"] = state_without_fp32
        super().load_state_dict(state_for_super)
        for param, saved_state in fp32_state.items():
            self.state[param].update(saved_state)


def validate_adam_mixed_precision(
    model: torch.nn.Module,
    *,
    use_fp32_master_params: bool = False,
    optimizer_name: str = "AdamW",
) -> None:
    """Check the dtype FSDP prepares for native Adam or AdamW updates."""
    if use_fp32_master_params:
        return
    for path, module in model.named_modules():
        if not isinstance(module, FSDP):
            continue
        handle = module._handle
        if handle is None or not handle._keep_low_precision_grads:
            continue
        param = handle.flat_param
        if not param.requires_grad:
            continue
        # Match FlatParamHandle.prepare_gradient_for_optim (PyTorch 2.4+).
        grad_dtype = (
            handle._fwd_bwd_param_dtype
            if handle.uses_sharded_strategy or handle._offload_params
            else handle._reduce_dtype
        )
        if grad_dtype == param.dtype:
            continue
        scope = path.replace("_fsdp_wrapped_module.", "") or "<root>"
        remedy = "Set keep_low_precision_grads=false in this wrapper's MP policy."
        if optimizer_name == "AdamW":
            remedy += (
                " For FSDP1 NO_SHARD, select "
                "actor.optim.use_fp32_master_params=true to retain these gradients."
            )
        raise ValueError(
            f"FSDP wrapper {scope!r} has {param.dtype} parameters and prepares "
            f"{grad_dtype} gradients. Native {optimizer_name} requires matching dtypes. "
            + remedy
        )


class StreamedAdamW(torch.optim.AdamW):
    """Host-resident FP32 AdamW streamed through GPU staging slots in fixed chunks.

    Optimizer moments—and FP32 master copies for low-precision parameters—stay
    in pinned host memory and are pipelined across H2D / compute / D2H streams
    in ``CHUNK_BYTES`` chunks so large updates run in FP32 without spiking GPU
    memory or hitting BF16/FP32 dtype mismatches in ``_multi_tensor_adam``.
    Subclassing ``torch.optim.AdamW`` keeps ``optimizer.step()``,
    ``load_state_dict()``, and ``LRScheduler`` tracking self-contained and
    thread-safe.
    """

    CHUNK_BYTES = 2 << 30
    SLOTS = 3
    _HOST_FP32_STATE_KEYS = ("exp_avg", "exp_avg_sq", "fp32_master_param")

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        foreach: bool | None = None,
        maximize: bool = False,
        capturable: bool = False,
        differentiable: bool = False,
        fused: bool | None = None,
        chunk_bytes: int | None = None,
    ) -> None:
        if chunk_bytes is not None:
            if int(chunk_bytes) <= 0:
                raise ValueError(
                    f"StreamedAdamW chunk_bytes must be positive, got {chunk_bytes}."
                )
            self.CHUNK_BYTES = int(chunk_bytes)
        if amsgrad:
            raise ValueError("StreamedAdamW does not support amsgrad=True.")
        if capturable:
            raise ValueError("StreamedAdamW does not support capturable=True.")
        if differentiable:
            raise ValueError("StreamedAdamW does not support differentiable=True.")
        if fused or foreach is False:
            raise ValueError(
                "StreamedAdamW requires multi-tensor AdamW (fused=False, foreach!=False)."
            )
        self._accel_available = self._has_accelerator()
        self.h2d = Worker.torch_platform.Stream() if self._accel_available else None
        self.d2h = Worker.torch_platform.Stream() if self._accel_available else None
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=False,
            foreach=foreach,
            maximize=maximize,
            capturable=False,
            differentiable=False,
            fused=False,
        )
        for group in self.param_groups:
            self._validate_group(group)
            for p in group["params"]:
                if p.requires_grad and p not in self.state:
                    self._init_param_state(p)

    @staticmethod
    def _has_accelerator() -> bool:
        return Worker.torch_platform is not None and bool(
            Worker.torch_platform.is_available()
        )

    @staticmethod
    def _validate_group(group: dict[str, Any]) -> None:
        if group.get("amsgrad", False):
            raise ValueError("StreamedAdamW does not support amsgrad=True.")
        if group.get("capturable", False):
            raise ValueError("StreamedAdamW does not support capturable=True.")
        if group.get("differentiable", False):
            raise ValueError("StreamedAdamW does not support differentiable=True.")
        if group.get("fused") or group.get("foreach") is False:
            raise ValueError(
                "StreamedAdamW requires multi-tensor AdamW (fused=False, foreach!=False)."
            )

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        self._validate_group(param_group)
        super().add_param_group(param_group)
        for p in self.param_groups[-1]["params"]:
            if p.requires_grad and p not in self.state:
                self._init_param_state(p)

    def _init_param_state(self, param: torch.Tensor) -> dict[str, Any]:
        state: dict[str, Any] = {
            "step": torch.tensor(0.0, dtype=torch.float32),
            "exp_avg": self.zeros(param),
            "exp_avg_sq": self.zeros(param),
        }
        if self.local(param).dtype != torch.float32:
            state["fp32_master_param"] = self.master_copy(param)
        self.state[param] = state
        return state

    @staticmethod
    def _coerce_step(value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.detach().to(device="cpu", dtype=torch.float32).clone()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return torch.tensor(float(value), dtype=torch.float32)
        return torch.tensor(0.0, dtype=torch.float32)

    def _ensure_param_host_state(
        self, param: torch.Tensor, *, need_pin: bool | None = None
    ) -> None:
        state = self.state.get(param)
        if not state:
            self._init_param_state(param)
            return
        step = state.get("step")
        if (
            not isinstance(step, torch.Tensor)
            or step.device.type != "cpu"
            or step.dtype != torch.float32
            or step.requires_grad
        ):
            state["step"] = self._coerce_step(step)
        if need_pin is None:
            need_pin = self._has_accelerator()
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = state.get(key)
            state[key] = (
                self._to_host_fp32(tensor, param, need_pin=need_pin)
                if isinstance(tensor, torch.Tensor)
                else self.zeros(param)
            )
        if self.local(param).dtype != torch.float32:
            master = state.get("fp32_master_param")
            state["fp32_master_param"] = (
                self._to_host_fp32(master, param, need_pin=need_pin)
                if isinstance(master, torch.Tensor)
                else self.master_copy(param)
            )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state while keeping moment/master tensors in CPU FP32."""
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups) or any(
            len(saved_group["params"]) != len(current_group["params"])
            for saved_group, current_group in zip(
                saved_groups, self.param_groups, strict=False
            )
        ):
            raise ValueError(
                "Cannot load StreamedAdamW state with a different parameter topology."
            )

        normalized_groups: list[dict[str, Any]] = []
        for saved_group in saved_groups:
            group_copy = dict(saved_group)
            group_copy["fused"] = False
            if group_copy.get("foreach") is False:
                group_copy["foreach"] = None
            self._validate_group(group_copy)
            normalized_groups.append(group_copy)

        saved_to_current = {
            param_id: param
            for saved_group, current_group in zip(
                saved_groups, self.param_groups, strict=True
            )
            for param_id, param in zip(
                saved_group["params"], current_group["params"], strict=True
            )
        }
        host_fp32_state: dict[torch.Tensor, dict[str, torch.Tensor]] = {}
        state_without_host = {}
        need_pin = self._has_accelerator()
        for param_id, saved_state in state_dict["state"].items():
            stripped_state = dict(saved_state)
            param = saved_to_current.get(param_id)
            if param is not None:
                extracted: dict[str, torch.Tensor] = {}
                if "step" in stripped_state:
                    extracted["step"] = self._coerce_step(stripped_state.pop("step"))
                for key in self._HOST_FP32_STATE_KEYS:
                    value = stripped_state.pop(key, None)
                    if isinstance(value, torch.Tensor):
                        extracted[key] = self._to_host_fp32(
                            value, param, clone=True, need_pin=need_pin
                        )
                if extracted:
                    host_fp32_state[param] = extracted
            state_without_host[param_id] = stripped_state

        state_for_super = dict(state_dict)
        state_for_super["param_groups"] = normalized_groups
        state_for_super["state"] = state_without_host
        super().load_state_dict(state_for_super)
        for param, saved_state in host_fp32_state.items():
            self.state[param].update(saved_state)
        self.restore_host_state()

    def restore_host_state(self) -> None:
        """Ensure every active parameter's optimizer state resides on CPU in FP32."""
        need_pin = self._has_accelerator()
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad or p in self.state:
                    self._ensure_param_host_state(p, need_pin=need_pin)

    @classmethod
    def _to_host_fp32(
        cls,
        value: torch.Tensor,
        param: torch.Tensor,
        *,
        clone: bool = False,
        need_pin: bool | None = None,
    ) -> torch.Tensor:
        from torch.distributed.tensor import DTensor

        if need_pin is None:
            need_pin = cls._has_accelerator()
        local = cls.local(value)
        if (
            not clone
            and not value.requires_grad
            and not local.requires_grad
            and local.device.type == "cpu"
            and local.dtype == torch.float32
            and (not need_pin or local.is_pinned())
            and (isinstance(value, DTensor) or not isinstance(param, DTensor))
        ):
            return value
        local = local.detach()
        if local.device.type != "cpu" or local.dtype != torch.float32:
            local = local.to(device="cpu", dtype=torch.float32)
            if need_pin and not local.is_pinned():
                local = local.pin_memory()
        elif need_pin and not local.is_pinned():
            # pin_memory() already allocates a fresh pinned host buffer, avoiding
            # a redundant intermediate unpinned clone on large 27B checkpoints.
            local = local.pin_memory()
        elif clone:
            if need_pin and local.is_pinned():
                pinned = torch.empty(local.shape, dtype=torch.float32, pin_memory=True)
                pinned.copy_(local)
                local = pinned
            else:
                local = local.clone()
        if isinstance(value, DTensor):
            return DTensor(local, value._spec, requires_grad=False)
        if isinstance(param, DTensor):
            return DTensor(local, param._spec, requires_grad=False)
        return local

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        from torch.optim.adam import _multi_tensor_adam

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        need_pin = self._has_accelerator()
        for group in self.param_groups:
            self._validate_group(group)
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            for p in params:
                self._ensure_param_host_state(p, need_pin=need_pin)
            if (
                not self._accel_available
                or Worker.torch_device_type is None
                or self.local(params[0]).device.type != Worker.torch_device_type
            ):
                self._step_cpu_fallback(group, params)
                continue
            self._step_accel_group(group, params, _multi_tensor_adam)

        return loss

    def _step_cpu_fallback(
        self, group: dict[str, Any], params: list[torch.Tensor]
    ) -> None:
        from torch.optim.adam import _multi_tensor_adam

        beta1, beta2 = group["betas"]
        update_params: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []
        masters: list[tuple[torch.Tensor, torch.Tensor]] = []
        for p in params:
            local_p = self.local(p)
            local_g = self.local(p.grad)
            state = self.state[p]
            master = state.get("fp32_master_param")
            if master is not None:
                local_master = self.local(master)
                update_params.append(local_master)
                masters.append((local_p, local_master))
            else:
                update_params.append(local_p)
            grads.append(
                local_g
                if local_g.dtype == torch.float32
                else local_g.detach().to(dtype=torch.float32)
            )
        _multi_tensor_adam(
            update_params,
            grads,
            [self.local(self.state[p]["exp_avg"]) for p in params],
            [self.local(self.state[p]["exp_avg_sq"]) for p in params],
            [],
            [self.state[p]["step"] for p in params],
            None,
            None,
            amsgrad=False,
            has_complex=False,
            beta1=beta1,
            beta2=beta2,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=group.get("maximize", False),
            capturable=False,
            differentiable=False,
            decoupled_weight_decay=True,
        )
        for local_p, local_master in masters:
            local_p.copy_(local_master)

    def _step_accel_group(
        self,
        group: dict[str, Any],
        params: list[torch.Tensor],
        multi_tensor_adam: Callable,
    ) -> None:
        platform = Worker.torch_platform
        device = self.local(params[0]).device
        chunks = self.chunks(params)
        offsets = [self.offsets(chunk) for chunk in chunks]
        compute = platform.current_stream(device)
        capacity = max((total for _, total in offsets), default=0)
        buffers = [
            torch.empty(capacity, device=device, dtype=torch.float32)
            for _ in range(min(self.SLOTS, len(chunks)))
        ]
        freed: list[Any] = [None] * len(buffers)
        self.h2d.wait_stream(compute)

        def load(i: int):
            slot = i % len(buffers)
            with platform.stream(self.h2d):
                if freed[slot] is not None:
                    self.h2d.wait_event(freed[slot])
                staged = []
                for p, (offset, n, has_master) in zip(
                    chunks[i], offsets[i][0], strict=True
                ):
                    state = self.state[p]
                    exp_avg = self.local(state["exp_avg"])
                    exp_avg_sq = self.local(state["exp_avg_sq"])
                    m = buffers[slot][offset : offset + n].view_as(exp_avg)
                    v = buffers[slot][offset + n : offset + 2 * n].view_as(exp_avg_sq)
                    m.copy_(exp_avg, non_blocking=True)
                    v.copy_(exp_avg_sq, non_blocking=True)
                    master = None
                    if has_master:
                        fp32_master = self.local(state["fp32_master_param"])
                        master = buffers[slot][offset + 2 * n : offset + 3 * n].view_as(
                            fp32_master
                        )
                        master.copy_(fp32_master, non_blocking=True)
                    staged.append((m, v, master))
                loaded = platform.Event()
                loaded.record(self.h2d)
            return staged, loaded

        beta1, beta2 = group["betas"]
        try:
            pending = [load(i) for i in range(len(buffers) - 1)]
            for i, chunk in enumerate(chunks):
                if i + len(buffers) - 1 < len(chunks):
                    pending.append(load(i + len(buffers) - 1))
                staged, loaded = pending.pop(0)
                compute.wait_event(loaded)
                update_params = [
                    master if master is not None else self.local(p)
                    for p, (_, _, master) in zip(chunk, staged, strict=True)
                ]
                grads = [
                    self.local(p.grad)
                    if self.local(p.grad).dtype == torch.float32
                    else self.local(p.grad).to(dtype=torch.float32)
                    for p in chunk
                ]
                multi_tensor_adam(
                    update_params,
                    grads,
                    [m for m, _, _ in staged],
                    [v for _, v, _ in staged],
                    [],
                    [self.state[p]["step"] for p in chunk],
                    None,
                    None,
                    amsgrad=False,
                    has_complex=False,
                    beta1=beta1,
                    beta2=beta2,
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    eps=group["eps"],
                    maximize=group.get("maximize", False),
                    capturable=False,
                    differentiable=False,
                    decoupled_weight_decay=True,
                )
                for p, (_, _, master) in zip(chunk, staged, strict=True):
                    if master is not None:
                        self.local(p).copy_(master)
                updated = platform.Event()
                updated.record(compute)
                with platform.stream(self.d2h):
                    self.d2h.wait_event(updated)
                    for p, (m, v, master) in zip(chunk, staged, strict=True):
                        state = self.state[p]
                        self.local(state["exp_avg"]).copy_(m, non_blocking=True)
                        self.local(state["exp_avg_sq"]).copy_(v, non_blocking=True)
                        if master is not None:
                            self.local(state["fp32_master_param"]).copy_(
                                master, non_blocking=True
                            )
                    written = platform.Event()
                    written.record(self.d2h)
                freed[i % len(buffers)] = written

            compute.wait_stream(self.d2h)
        finally:
            self.h2d.synchronize()
            self.d2h.synchronize()

    def chunks(self, params: list[torch.Tensor]) -> list[list[torch.Tensor]]:
        chunks: list[list[torch.Tensor]] = []
        current: list[torch.Tensor] = []
        size = 0
        for p in params:
            state = self.state[p]
            tensors_count = 3 if "fp32_master_param" in state else 2
            param_bytes = tensors_count * self.local(state["exp_avg"]).numel() * 4
            if current and size + param_bytes > self.CHUNK_BYTES:
                chunks.append(current)
                current, size = [], 0
            current.append(p)
            size += param_bytes
            if size >= self.CHUNK_BYTES:
                chunks.append(current)
                current, size = [], 0
        if current:
            chunks.append(current)
        return chunks

    def offsets(
        self, chunk: list[torch.Tensor]
    ) -> tuple[list[tuple[int, int, bool]], int]:
        offsets: list[tuple[int, int, bool]] = []
        total = 0
        for p in chunk:
            state = self.state[p]
            n = self.local(state["exp_avg"]).numel()
            has_master = "fp32_master_param" in state
            offsets.append((total, n, has_master))
            total += (3 if has_master else 2) * n
        return offsets, total

    @classmethod
    def zeros(cls, param: torch.Tensor) -> torch.Tensor:
        from torch.distributed.tensor import DTensor

        local = cls.local(param)
        pin = cls._has_accelerator()
        zeros = torch.zeros(local.shape, dtype=torch.float32, pin_memory=pin)
        return (
            DTensor(zeros, param._spec, requires_grad=False)
            if isinstance(param, DTensor)
            else zeros
        )

    @classmethod
    def master_copy(cls, param: torch.Tensor) -> torch.Tensor:
        from torch.distributed.tensor import DTensor

        local = cls.local(param)
        master = local.detach().to(device="cpu", dtype=torch.float32).clone()
        if cls._has_accelerator():
            master = master.pin_memory()
        return (
            DTensor(master, param._spec, requires_grad=False)
            if isinstance(param, DTensor)
            else master
        )

    @staticmethod
    def local(tensor: torch.Tensor) -> torch.Tensor:
        from torch.distributed.tensor import DTensor

        return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def build_adamw(
    params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
    *,
    eps: float,
    weight_decay: float,
    use_fp32_master_params: bool = False,
    streamed_adamw: bool = False,
    streamed_adamw_chunk_bytes: int | None = None,
    fused: bool = False,
) -> Optimizer:
    """Build the configured AdamW implementation.

    ``fused`` is ignored for ``FP32MasterAdamW`` and ``StreamedAdamW``. Native
    AdamW first tries ``fused=`` and falls back if the build or parameter set
    does not support it.
    """
    if use_fp32_master_params and streamed_adamw:
        raise ValueError(
            "use_fp32_master_params=True cannot be combined with streamed_adamw=True."
        )
    if use_fp32_master_params:
        return FP32MasterAdamW(params, eps=eps, weight_decay=weight_decay)
    if streamed_adamw:
        return StreamedAdamW(
            params,
            eps=eps,
            weight_decay=weight_decay,
            fused=False,
            chunk_bytes=streamed_adamw_chunk_bytes,
        )

    try:
        return torch.optim.AdamW(
            params, eps=eps, weight_decay=weight_decay, fused=fused
        )
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(params, eps=eps, weight_decay=weight_decay)

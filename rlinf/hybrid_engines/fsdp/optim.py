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


class CompositeOptimizer(Optimizer):
    """Wrap multiple optimizers behind one ``torch.optim.Optimizer`` interface.

    ``param_groups`` holds the exact group dictionaries owned by the inner
    optimizers so PyTorch ``LRScheduler`` instances update every sub-optimizer
    in place.
    """

    def __init__(
        self,
        optimizers: Iterable[Optimizer],
        lr: float | None = None,
    ) -> None:
        sub_optimizers = tuple(optimizers)
        if not sub_optimizers:
            raise ValueError("CompositeOptimizer requires at least one optimizer.")
        for opt in sub_optimizers:
            if not isinstance(opt, Optimizer):
                raise TypeError(
                    "CompositeOptimizer entries must be torch.optim.Optimizer "
                    f"instances, got {type(opt).__name__}."
                )

        self.optimizers: tuple[Optimizer, ...] = sub_optimizers
        self._initialized = False
        # Initialize PyTorch's hook registries and step wrapper, and validate
        # parameter disjointness across all sub-optimizers.
        group_specs = [
            {"params": group["params"]}
            for opt in self.optimizers
            for group in opt.param_groups
        ]
        default_lr = (
            lr
            if lr is not None
            else (
                self.optimizers[0].param_groups[0]["lr"]
                if self.optimizers[0].param_groups
                and "lr" in self.optimizers[0].param_groups[0]
                else self.optimizers[0].defaults.get("lr")
            )
        )
        defaults = {"lr": default_lr} if default_lr is not None else {}
        super().__init__(group_specs, defaults=defaults)
        self._initialized = True
        self.sync_param_groups()

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Reject post-init additions that would desynchronize inner optimizers."""
        if getattr(self, "_initialized", False):
            raise NotImplementedError(
                "CompositeOptimizer does not support add_param_group; "
                "modify a wrapped optimizer and call sync_param_groups()."
            )
        super().add_param_group(param_group)

    def sync_param_groups(self) -> None:
        """Rebind ``param_groups`` to the wrapped optimizers' active group dicts."""
        self.param_groups = [
            group for opt in self.optimizers for group in opt.param_groups
        ]

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients on every wrapped optimizer."""
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Evaluate ``closure`` once (if given) and step every wrapped optimizer."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self.optimizers:
            opt.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        """Serialize each wrapped optimizer's state dictionary."""
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore each wrapped optimizer and rebind shared ``param_groups``."""
        saved = state_dict.get("optimizers")
        if not isinstance(saved, list) or len(saved) != len(self.optimizers):
            raise ValueError(
                "CompositeOptimizer state_dict must contain "
                f"{len(self.optimizers)} sub-optimizer states, got "
                f"{len(saved) if isinstance(saved, list) else type(saved).__name__}."
            )
        for opt, sub_sd in zip(self.optimizers, saved, strict=True):
            opt.load_state_dict(sub_sd)
        self.sync_param_groups()


def unwrap_optimizers(
    optimizers: Optimizer | Iterable[Optimizer],
) -> list[Optimizer]:
    """Flatten composite optimizers exposing ``.optimizers`` into leaf optimizers."""
    if isinstance(optimizers, Optimizer):
        sub_optimizers = getattr(optimizers, "optimizers", None)
        if sub_optimizers is not None:
            return [leaf for sub in sub_optimizers for leaf in unwrap_optimizers(sub)]
        return [optimizers]
    return [leaf for opt in optimizers for leaf in unwrap_optimizers(opt)]


def collect_composite_optimizers(
    optimizers: Optimizer | Iterable[Optimizer],
) -> list[CompositeOptimizer]:
    """Collect all ``CompositeOptimizer`` instances (inner-most first)."""
    raw = (optimizers,) if isinstance(optimizers, Optimizer) else tuple(optimizers)
    found: list[CompositeOptimizer] = []
    for opt in raw:
        sub_optimizers = getattr(opt, "optimizers", None)
        if sub_optimizers is not None:
            found.extend(collect_composite_optimizers(sub_optimizers))
        if isinstance(opt, CompositeOptimizer):
            found.append(opt)
    return found


def group_params_by_lr(
    named_params: list[tuple[str, torch.nn.Parameter]],
    base_lr: float,
    lr_multipliers: dict[str, float] | None,
    extra_group_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Group named parameters by effective learning rate using substring multipliers."""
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


def build_adamw(
    params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
    *,
    eps: float,
    weight_decay: float,
    use_fp32_master_params: bool = False,
    fused: bool = False,
) -> Optimizer:
    """Build the configured AdamW implementation.

    ``fused`` is ignored for ``FP32MasterAdamW``. Native AdamW first tries
    ``fused=`` and falls back if the build or parameter set does not support it.
    """
    if use_fp32_master_params:
        return FP32MasterAdamW(params, eps=eps, weight_decay=weight_decay)

    try:
        return torch.optim.AdamW(
            params, eps=eps, weight_decay=weight_decay, fused=fused
        )
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(params, eps=eps, weight_decay=weight_decay)

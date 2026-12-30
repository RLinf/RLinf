# Copyright 2025 The RLinf Authors.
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

from contextlib import nullcontext
from typing import ContextManager, Union

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.optim import Optimizer

from rlinf.config import torch_dtype_from_precision
from rlinf.hybrid_engines.fsdp import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    OffloadPolicy,
)
from rlinf.hybrid_engines.fsdp.fp32_precision import (
    get_fp32_residual_text_modules,
    install_fp32_residual_stream,
    uninstall_fp32_residual_stream,
)
from rlinf.hybrid_engines.fsdp.optim import unwrap_optimizers
from rlinf.hybrid_engines.fsdp.strategy.base import FSDPStrategyBase
from rlinf.hybrid_engines.fsdp.utils import (
    FSDPVersion,
    apply_fsdp2_to_model,
    clip_grad_by_total_norm_,
    get_grad_norm,
)
from rlinf.utils.precision import normalize_fp32_modules
from rlinf.utils.utils import clear_memory


class FSDP2Strategy(FSDPStrategyBase):
    def wrap_model(self, model: nn.Module, device_mesh: DeviceMesh) -> FSDPModule:
        """
        Wrap the model with FSDP2's fully_shard.

        If ``model`` implements ``apply_fsdp2(device_mesh, fsdp_config)``, that
        hook may return an ``FSDPModule`` on ``device_mesh`` or ``None`` to fall
        back to RLinf's generic FSDP2 wrapping.

        Args:
            - model (nn.Module): The model to be wrapped.
            - device_mesh (DeviceMesh): The device mesh for FSDP2.

        Returns:
            - FSDPModule: The FSDP2 wrapped model.
        """
        apply_fsdp2 = getattr(model, "apply_fsdp2", None)
        if callable(apply_fsdp2):
            wrapped = apply_fsdp2(device_mesh, self.cfg.fsdp_config)
            if wrapped is not None:
                if not isinstance(wrapped, FSDPModule):
                    raise TypeError(
                        f"{type(model).__name__}.apply_fsdp2 must return an "
                        f"FSDPModule or None, got {type(wrapped).__name__}."
                    )
                return wrapped

        mixed_precision_config = self.cfg.fsdp_config.mixed_precision
        param_dtype = torch_dtype_from_precision(mixed_precision_config.param_dtype)
        reduce_dtype = torch_dtype_from_precision(mixed_precision_config.reduce_dtype)
        fp32_residual = bool(mixed_precision_config.get("fp32_residual", False))
        # Preserve configured cast_forward_inputs on non-text modules (such as
        # BF16 VLM vision towers); text_backbone units receive
        # cast_forward_inputs=False via residual_text_modules inside
        # apply_fsdp2_to_model so the text residual stream stays in FP32.
        cast_forward_inputs = mixed_precision_config.get("cast_forward_inputs", True)
        fp32_modules = normalize_fp32_modules(
            mixed_precision_config.get("fp32_modules", None),
            field_name="fsdp_config.mixed_precision.fp32_modules",
        )
        residual_fp32_norms: set[nn.Module] = set()
        residual_text_modules: set[nn.Module] = set()
        installed_residual_here = False
        if fp32_residual:
            was_installed = bool(
                getattr(model, "_rlinf_fp32_residual_installed", False)
            )
            residual_compute_dtype = param_dtype
            if residual_compute_dtype is None:
                amp_cfg = self.cfg.fsdp_config.get("amp_autocast", None)
                if amp_cfg is not None and bool(amp_cfg.get("enabled", False)):
                    residual_compute_dtype = torch_dtype_from_precision(
                        amp_cfg.get("precision", None)
                    )
            if residual_compute_dtype is None:
                residual_compute_dtype = next(
                    (p.dtype for p in model.parameters() if p.is_floating_point()),
                    torch.float32,
                )
            residual_fp32_norms = install_fp32_residual_stream(
                model,
                compute_dtype=residual_compute_dtype,
                fp32_modules=fp32_modules,
            )
            installed_residual_here = not was_installed
            residual_text_modules = get_fp32_residual_text_modules(model)

        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            cast_forward_inputs=cast_forward_inputs,
        )
        # FP32 modules always cast incoming bf16 activations (e.g. pixel_values)
        # up to fp32 on entry so vision encoders stay numerically stable.
        fp32_mp_policy = (
            MixedPrecisionPolicy(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                cast_forward_inputs=True,
            )
            if fp32_modules
            else None
        )

        offload_policy = (
            CPUOffloadPolicy(pin_memory=self.cfg.fsdp_config.offload_pin_memory)
            if self.cfg.fsdp_config.cpu_offload
            else OffloadPolicy()
        )

        try:
            fsdp2_model: FSDPModule = apply_fsdp2_to_model(
                module=model,
                config=self.cfg.fsdp_config,
                device_mesh=device_mesh,
                mp_policy=mp_policy,
                offload_policy=offload_policy,
                reshard_after_forward=self.cfg.fsdp_config.reshard_after_forward,
                fp32_modules=fp32_modules,
                fp32_mp_policy=fp32_mp_policy,
                residual_fp32_norms=residual_fp32_norms,
                residual_text_modules=residual_text_modules,
                fp32_residual=fp32_residual,
            )
        except BaseException:
            if installed_residual_here:
                uninstall_fp32_residual_stream(model)
            raise

        fp32_modules_tf32 = mixed_precision_config.get("fp32_modules_tf32", None)
        if fp32_modules and fp32_modules_tf32 is not None:
            allow_tf32 = bool(fp32_modules_tf32)
            if self.logger is not None:
                self.logger.info(
                    f"[FSDP2] Setting process-wide CUDA/cuDNN allow_tf32={allow_tf32} "
                    "from fsdp_config.mixed_precision.fp32_modules_tf32."
                )
            if hasattr(torch.backends, "cuda") and hasattr(
                torch.backends.cuda, "matmul"
            ):
                torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.allow_tf32 = allow_tf32

        return fsdp2_model

    @classmethod
    def get_fsdp_version(cls) -> FSDPVersion:
        return FSDPVersion.FSDP2

    @torch.no_grad()
    def onload_param_and_grad(
        self, model: FSDPModule, device: torch.device, onload_grad: bool
    ) -> None:
        """
        Load model parameters and gradients to the specified device.

        Args:
            - model (FSDPModule): The FSDP2 wrapped model.
            - device (torch.device): The target device.
            - onload_grad (bool): Whether to load gradients or not.
        """
        model.to(device=device)
        if onload_grad:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad = param.grad.to(device)
        clear_memory()

    @torch.no_grad()
    def offload_param_and_grad(self, model: FSDPModule, offload_grad: bool) -> None:
        """
        Offload model parameters and gradients to CPU.

        Args:
            - model (FSDPModule): The FSDP2 wrapped model.
            - offload_grad (bool): Whether to offload gradients or not.
        """
        model.to(device="cpu")

        if offload_grad:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad = param.grad.cpu()
        clear_memory()

    @torch.no_grad()
    def offload_optimizer(self, optimizer: Optimizer) -> None:
        """
        Offload optimizer states to CPU.

        Args:
            - optimizer (Optimizer): The optimizer.
        """
        for opt in unwrap_optimizers(optimizer):
            for st in opt.state.values():
                if not isinstance(st, dict):
                    continue
                for k, v in list(st.items()):
                    if torch.is_tensor(v):
                        if v.device.type != "cpu":
                            st[k] = v.detach().to("cpu", non_blocking=True)
                            del v
        clear_memory()

    @torch.no_grad()
    def onload_optimizer(self, optimizer: Optimizer, device: torch.device) -> None:
        """
        Load optimizer states to the specified device.

        Args:
            - optimizer (Optimizer): The optimizer.
            - device (torch.device): The target device.
        """
        for opt in unwrap_optimizers(optimizer):
            for st in opt.state.values():
                if not isinstance(st, dict):
                    continue
                for k, v in list(st.items()):
                    if torch.is_tensor(v):
                        if v.device != device:
                            st[k] = v.detach().to(device, non_blocking=True)
                            del v
        clear_memory()

    def clip_grad_norm_(
        self,
        model: FSDPModule,
        norm_type: Union[float, int] = 2.0,
    ) -> float:
        """
        Clip the gradients of the model parameters by total norm.

        Args:
            - model (FSDPModule): The FSDP2 wrapped model.
            - norm_type (float): The type of the used p-norm.

        Returns:
            - float: The total norm of the gradients before clipping.
        """
        grad_norm = get_grad_norm(
            model.parameters(),
            dp_group=self._dp_group,
            norm_type=norm_type,
        )
        clip_grad_by_total_norm_(
            model.parameters(),
            max_grad_norm=self.cfg.optim.clip_grad,
            total_norm=grad_norm,
        )
        return grad_norm

    def before_micro_batch(
        self, model: FSDPModule, is_last_micro_batch: bool
    ) -> ContextManager:
        """
        Context manager to control gradient synchronization for FSDP2.
        FSDP2 does not provide model.no_sync, but provides set_requires_gradient_sync.

        Args:
            - model (FSDPModule): The FSDP2 wrapped model.
            - is_last_micro_batch (bool): Whether this is the last micro batch.

        Returns:
            - ContextManager: nullcontext, just for interface consistency.
        """
        if not self.cfg.fsdp_config.enable_gradient_accumulation:
            return nullcontext()
        if is_last_micro_batch:
            model.set_requires_gradient_sync(True)
        else:
            model.set_requires_gradient_sync(False)
        return nullcontext()

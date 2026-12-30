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

import math
import os
import warnings
from contextlib import ExitStack
from typing import ContextManager, Optional, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.tensor import DTensor
from torch.multiprocessing.reductions import reduce_tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import AutoConfig, AutoModelForCausalLM

# AutoModelForVision2Seq was renamed to AutoModelForImageTextToText in transformers >= 5.0
try:
    from transformers import AutoModelForVision2Seq
except ImportError:
    try:
        from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq
    except ImportError:
        AutoModelForVision2Seq = None

from rlinf.config import (
    SupportedModel,
    torch_dtype_from_precision,
    validate_gradient_checkpointing_ratio,
)
from rlinf.hybrid_engines.fsdp import (
    FSDP,
    FSDPModule,
)
from rlinf.hybrid_engines.fsdp.activation_offload import (
    PinnedActivationPool,
    activation_cpu_offload_context,
)
from rlinf.hybrid_engines.fsdp.ema import FSDPEMA
from rlinf.hybrid_engines.fsdp.muon import build_muon
from rlinf.hybrid_engines.fsdp.optim import (
    StreamedAdamW,
    build_adamw,
    group_params_by_lr,
    validate_adam_mixed_precision,
    warmup_optimizer_state,
)
from rlinf.hybrid_engines.fsdp.strategy.base import FSDPStrategyBase
from rlinf.hybrid_engines.fsdp.strategy.checkpoint import (
    FSDPCheckpointTask,
)
from rlinf.hybrid_engines.fsdp.utils import (
    FSDPVersion,
    create_device_mesh,
    get_lr_scheduler,
    gradient_reduction_group,
    matches_fp32_module,
)
from rlinf.models.tokenization.hf import hf_tokenizer
from rlinf.scheduler import Worker
from rlinf.utils.attention import resolve_attn_implementation
from rlinf.utils.logging import get_logger
from rlinf.utils.precision import normalize_fp32_modules
from rlinf.utils.utils import collect_param_names_need_sync, materialize_tensors

warnings.filterwarnings(
    "ignore",
    message=".*NO_SHARD.*full_state_dict.*",
    category=UserWarning,
)


class FSDPModelManager:
    """
    FSDP Model Manager for RL training
    """

    _critic_param_group_idx: int | None = None
    _activation_cpu_offload: bool = False
    _activation_cpu_offload_pin_memory: bool = True
    _activation_cpu_offload_gpu_limit_bytes: int = 0
    _activation_cpu_offload_pinned_pool_bytes: Optional[int] = None
    _activation_offload_pool: Optional[PinnedActivationPool] = None

    def __init__(self, cfg: DictConfig, world_size: int, rank: int) -> None:
        """
        Initialize FSDP Model Manager.

        Args:
            cfg: actor config in yaml file.
            world_size: total number of FSDP actor processes.
        """
        self._cfg = cfg
        self._logger = get_logger()
        self.torch_dtype = torch_dtype_from_precision(self._cfg.model.precision)
        if self._cfg.get("optim", {}).get(
            "use_fp32_master_params", False
        ) or self._cfg.get("optim", {}).get("streamed_adamw", False):
            self._logger.info(
                "[FSDP] Using AdamW with FP32 optimizer state and master weights "
                "while preserving model parameter dtypes."
            )
        elif self.torch_dtype != torch.float32:
            self._logger.warning(
                "Provided there is sufficient GPU memory, "
                "set the actor.model.precision parameter to fp32 "
                "to allow the optimizer to run in fp32 for better convergence. "
                "Meanwhile, setting mixed_precision.param_dtype to 16-bit dtype "
                "can help maximize speed, as it will automatically "
                "convert fp32 to fp16 during operator execution."
            )

        self.optimizer_steps = 0
        self.critic_warmup_steps = 0
        if self._cfg.get("optim", {}).get(
            "critic_warmup_steps", None
        ) and self._cfg.model.get("add_value_head", False):
            self.critic_warmup_steps = self._cfg.optim.critic_warmup_steps
        self.store_requires_grad_param_name = []
        self._critic_param_group_idx = None

        if cfg.get("tokenizer", {}).get("tokenizer_model", None) is not None:
            self.tokenizer = hf_tokenizer(cfg.tokenizer.tokenizer_model)

        fsdp_strategy = self._cfg.fsdp_config.get("strategy", "fsdp")
        mesh_sharding = (
            str(self._cfg.fsdp_config.get("sharding_strategy", "full_shard"))
            .strip()
            .lower()
            .replace("-", "_")
            if fsdp_strategy == "fsdp2"
            else "full_shard"
        )
        self._device_mesh = create_device_mesh(
            world_size, sharding_strategy=mesh_sharding
        )
        self._dp_group = gradient_reduction_group(self._device_mesh)

        self._strategy = FSDPStrategyBase.create(
            self._cfg, world_size, self._dp_group, self._logger
        )
        self.amp_context = self._create_amp_context()

        Worker.torch_platform.set_device(int(os.environ["LOCAL_RANK"]))
        self.device = Worker.torch_platform.current_device()

        self.is_weight_offloaded = False
        self.is_optimizer_offloaded = False

        # Bucket capacity for weight sync (in bytes), default 512 MiB
        self.bucket_capacity = cfg.get("sync_bucket_capacity", 512 * 1024 * 1024)

        self.param_names_need_sync: list[str] = None
        self.ema: Optional[FSDPEMA] = None

        self._checkpoint_task = FSDPCheckpointTask(
            pin_memory=cfg.fsdp_config.get("async_save_pinned_memory", True),
            thread_count=cfg.fsdp_config.get("async_save_thread_count", 1),
        )

        fsdp_cfg = self._cfg.get("fsdp_config", {})
        self._activation_cpu_offload = bool(
            fsdp_cfg.get("activation_cpu_offload", False)
        )
        self._activation_cpu_offload_pin_memory = bool(
            fsdp_cfg.get("activation_cpu_offload_pin_memory", True)
        )
        gpu_limit_gb = float(fsdp_cfg.get("activation_cpu_offload_gpu_limit_gb", 0.0))
        self._activation_cpu_offload_gpu_limit_bytes = int(
            max(gpu_limit_gb, 0.0) * (1024**3)
        )
        pinned_pool_gb = fsdp_cfg.get("activation_cpu_offload_pinned_pool_gb", None)
        self._activation_cpu_offload_pinned_pool_bytes = (
            int(max(float(pinned_pool_gb), 0.0) * (1024**3))
            if pinned_pool_gb is not None
            else None
        )
        self._activation_offload_pool = None

    def _activation_offload_context(self) -> ContextManager:
        """Return an activation CPU offload context active only during autograd."""
        enabled = self._activation_cpu_offload and torch.is_grad_enabled()
        pinned_pool = None
        if enabled and self._activation_cpu_offload_pin_memory:
            if self._activation_offload_pool is None:
                self._activation_offload_pool = PinnedActivationPool(
                    max_pool_bytes=self._activation_cpu_offload_pinned_pool_bytes
                )
            pinned_pool = self._activation_offload_pool
        return activation_cpu_offload_context(
            enabled=enabled,
            pin_memory=self._activation_cpu_offload_pin_memory,
            gpu_memory_threshold_bytes=self._activation_cpu_offload_gpu_limit_bytes,
            pinned_pool=pinned_pool,
        )

    def _resolve_sync_fp32_modules(
        self, rollout_cfg: Optional[DictConfig] = None
    ) -> tuple[str, ...]:
        """Resolve ``rollout.sync_fp32_modules`` kept in FP32 during weight sync."""
        raw = (
            rollout_cfg.get("sync_fp32_modules", None)
            if rollout_cfg is not None
            else None
        )
        return normalize_fp32_modules(raw, field_name="rollout.sync_fp32_modules")

    def _create_amp_context(self) -> ContextManager:
        """
        Create AMP context manager based on configuration.

        Returns:
            A context manager for automatic mixed precision (AMP) if enabled,
            otherwise a null context manager.
        """
        from contextlib import nullcontext

        if not self._cfg.fsdp_config.amp_autocast.enabled:
            self._logger.info("[FSDP] AMP is disabled.")
            return nullcontext()

        precision = torch_dtype_from_precision(
            self._cfg.fsdp_config.amp_autocast.precision
        )

        device_type = Worker.torch_device_type
        if device_type is None:
            self._logger.info("[FSDP] AMP is disabled: no accelerator on this worker.")
            return nullcontext()

        self._logger.info(
            f"[FSDP] AMP is enabled with precision: {precision} on {device_type}."
        )

        # Not "cuda": on another backend that autocast disables itself (with a
        # warning) and AMP would silently never apply.
        return torch.amp.autocast(device_type=device_type, dtype=precision)

    def model_provider_func(self) -> torch.nn.Module:
        """
        Initialize model used by FSDP actor

        Returns:
            model: the initialized model.
        """
        cfg = self._cfg
        use_gptq = cfg.model.get("gptq_model", False)
        load_in_8bit = cfg.model.get("load_in_8bit", False)

        use_triton = cfg.get("use_triton", True)

        assert Worker.torch_platform.is_available(), (
            f"Accelerator type {Worker.torch_device_type} is not available."
        )
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"{Worker.torch_device_type}:{local_rank}")

        model_config = AutoConfig.from_pretrained(
            cfg.model.model_path,
            trust_remote_code=True,
            attn_implementation=resolve_attn_implementation(),
        )
        fp32_modules = normalize_fp32_modules(
            cfg.fsdp_config.get("mixed_precision", {}).get("fp32_modules", None),
            field_name="fsdp_config.mixed_precision.fp32_modules",
        )
        vision_cfg = getattr(model_config, "vision_config", None)
        if vision_cfg is not None and any(
            target == "visual" or target.endswith(".visual") for target in fp32_modules
        ):
            # FlashAttention does not support FP32 inputs when visual runs in FP32.
            vision_cfg._attn_implementation = "sdpa"

        if use_gptq:
            from auto_gptq import AutoGPTQForCausalLM  # type: ignore[import-not-found]

            model_wrapper = AutoGPTQForCausalLM.from_quantized(
                cfg.model.model_path,
                device=device,
                use_triton=use_triton,
            )
            model = model_wrapper.model
        elif load_in_8bit:
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model.model_path,
                config=model_config,
                load_in_8bit=True,
            )
        else:
            if (
                AutoModelForVision2Seq is not None
                and type(model_config) in AutoModelForVision2Seq._model_mapping.keys()
            ):
                auto_model_class = AutoModelForVision2Seq
            else:
                auto_model_class = AutoModelForCausalLM

            model = auto_model_class.from_pretrained(
                cfg.model.model_path,
                torch_dtype=self.torch_dtype,
                config=model_config,
                trust_remote_code=True,
            )

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        if cfg.fsdp_config.use_liger_kernel:
            self._optimize_with_liger_kernel(model)

        return model

    def _optimize_with_liger_kernel(self, model: torch.nn.Module) -> None:
        """
        Replace model modules with liger-kernel optimized modules.

        Args:
            model: the model to be optimized.
        """
        if self._cfg.model.get("gptq_model", False) or self._cfg.model.get(
            "load_in_8bit", False
        ):
            self._logger.info(
                "[FSDP] Skip using liger-kernel optimized modules for GPTQ/8bit models."
            )
            return
        try:
            from liger_kernel.transformers import (
                apply_liger_kernel_to_qwen2,
                apply_liger_kernel_to_qwen2_5_vl,
                apply_liger_kernel_to_qwen3_moe,
                apply_liger_kernel_to_qwen3_vl,
                apply_liger_kernel_to_qwen3_vl_moe,
            )

            LIGER_COMMON_KWARGS = {
                "rope": True,
                "rms_norm": True,
                "swiglu": True,
                "fused_linear_cross_entropy": True,
            }

            _liger_func_by_model = {
                SupportedModel.QWEN2_5: apply_liger_kernel_to_qwen2,
                SupportedModel.QWEN2_5_VL: apply_liger_kernel_to_qwen2_5_vl,
                SupportedModel.QWEN2_5_VL_SFT: apply_liger_kernel_to_qwen2_5_vl,
                SupportedModel.QWEN3_VL_SFT: apply_liger_kernel_to_qwen3_vl,
                SupportedModel.QWEN3_MOE: apply_liger_kernel_to_qwen3_moe,
                SupportedModel.QWEN3_VL_MOE_SFT: apply_liger_kernel_to_qwen3_vl_moe,
            }

            MODEL_LIGER_KERNEL_APPLY_FUNC = {
                model_type: (apply_fn, dict(LIGER_COMMON_KWARGS))
                for model_type, apply_fn in _liger_func_by_model.items()
            }

            model_type = SupportedModel(self._cfg.model.get("model_type", "").lower())
            if model_type in MODEL_LIGER_KERNEL_APPLY_FUNC:
                apply_func, apply_kwargs = MODEL_LIGER_KERNEL_APPLY_FUNC[model_type]
                apply_func(
                    model=model,
                    **apply_kwargs,
                )
                self._logger.info(
                    f"[FSDP] Applied liger-kernel optimizations for model_type: {model_type.value}, used kwargs: {apply_kwargs}"
                )
            else:
                self._logger.info(
                    f"[FSDP] No liger-kernel optimizations applied for model_type: {model_type.value}"
                )
                return
        except Exception as e:
            self._logger.warning(f"[FSDP] Liger kernels not applied: {e}")

    def setup_model_and_optimizer(self) -> None:
        """
        Setup model, lr_scheduler, optimizer and grad_scaler.
        """
        module = self.model_provider_func()

        # Enable gradient checkpointing if configured
        self._configure_gradient_checkpointing(module)

        # here record the original trainable parameters' names before FSDP wrapping
        # persist buffers' names are also recorded, which will be used for weight syncing.
        self.param_names_need_sync = collect_param_names_need_sync(module)

        # build model, ema, optimizer, lr_scheduler, grad_scaler
        self.model = self._strategy.wrap_model(
            model=module, device_mesh=self._device_mesh
        )
        self.ema = FSDPEMA.from_config(
            self.model, self._cfg.get("optim"), logger=self._logger
        )
        if self.ema is not None and self._cfg.fsdp_config.get("async_save", False):
            self._logger.warning(
                "FSDP will save checkpoints synchronously because EMA is enabled."
            )
        self.optimizer = self.build_optimizer(
            model=self.model, enable_critic_warmup=self.critic_warmup_steps > 0
        )

        self.lr_scheduler = self.build_lr_scheduler(
            optimizer=self.optimizer, optim_config=self._cfg.optim
        )

        assert self._cfg.fsdp_config.get("grad_scaler") is not None, (
            "fsdp_config.grad_scaler must be initialized before this step."
        )

        kwargs = {}
        for key in ["init_scale", "growth_interval"]:
            value = self._cfg.fsdp_config.grad_scaler.get(key, None)
            if value is not None:
                kwargs[key] = value
        self.grad_scaler = self.build_grad_scaler(
            self._cfg.fsdp_config.grad_scaler.get("enabled", False), **kwargs
        )

    def _configure_gradient_checkpointing(self, module: nn.Module) -> None:
        """Enable full or selective per-layer gradient checkpointing on ``module``."""
        if not self._cfg.fsdp_config.get("gradient_checkpointing", False):
            self._logger.info("[FSDP] Gradient checkpointing is disabled")
            return

        use_reentrant = self._cfg.fsdp_config.get(
            "gradient_checkpointing_use_reentrant", True
        )
        ckpt_ratio = validate_gradient_checkpointing_ratio(
            self._cfg.fsdp_config.get("gradient_checkpointing_ratio", 1.0)
        )
        self._logger.info(
            f"[FSDP] Enabling gradient checkpointing with use_reentrant={use_reentrant}, "
            f"ratio={ckpt_ratio}"
        )
        if use_reentrant:
            # use_reentrant=True is the default for HuggingFace models.
            # We pass no arguments to stay compatible with openpi's
            # PI0Pytorch.gradient_checkpointing_enable, which takes none.
            module.gradient_checkpointing_enable()
        else:
            module.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
            )
        if ckpt_ratio < 1.0:
            num_ckpt, total_layers = self._apply_selective_gradient_checkpointing(
                module, ckpt_ratio
            )
            if total_layers == 0:
                self._logger.warning(
                    "[FSDP] Selective gradient checkpointing requires enabled "
                    "per-layer GradientCheckpointingLayer modules (transformers >= 4.52); "
                    f"found 0 (ratio={ckpt_ratio}), retaining full gradient checkpointing."
                )
            else:
                self._logger.info(
                    f"[FSDP] Selective gradient checkpointing applied: "
                    f"{num_ckpt}/{total_layers} layers checkpointed (ratio={ckpt_ratio})"
                )

    @staticmethod
    def _apply_selective_gradient_checkpointing(
        module: nn.Module, ratio: float
    ) -> tuple[int, int]:
        """Keep gradient checkpointing enabled on a uniform ``ratio`` of enabled layers.

        Must be called after ``module.gradient_checkpointing_enable(...)``.
        Only narrows already-enabled HuggingFace ``GradientCheckpointingLayer``
        submodules (never flips ``False -> True`` on skipped submodules and never
        disables whole-backbone flags on models without per-layer classes).
        On multi-tower VLMs where both vision and language blocks inherit
        ``GradientCheckpointingLayer``, the unified ratio applies across all
        enabled layers in module traversal order.
        """
        try:
            from transformers.modeling_layers import GradientCheckpointingLayer
        except ImportError:
            return 0, 0

        layers = [
            m
            for m in module.modules()
            if isinstance(m, GradientCheckpointingLayer)
            and getattr(m, "gradient_checkpointing", None) is True
        ]
        total = len(layers)
        if total == 0:
            return 0, 0

        target = max(1, min(total, int(total * ratio + 0.5)))
        num_ckpt = 0
        for idx, layer in enumerate(layers):
            keep_ckpt = math.ceil((idx + 1) * target / total - 1e-9) > math.ceil(
                idx * target / total - 1e-9
            )
            layer.gradient_checkpointing = keep_ckpt
            if keep_ckpt:
                num_ckpt += 1
        return num_ckpt, total

    def get_model_state_dict(self, cpu_offload: bool, full_state_dict: bool) -> dict:
        """
        Get the model state dict according to the specified options.

        Args:
            - cpu_offload (bool): Whether returned state_dict's value will be offloaded to CPU
                If true, will be copied to CPU memory, or just keep a reference to the original GPU tensor.
            - full_state_dict (bool): Whether to get the full state dict.

        Returns:
            - dict: The state dict of the FSDP wrapped model according to the specified options
        """
        state_dict = self._strategy.get_model_state_dict(
            self.model, cpu_offload, full_state_dict
        )
        return state_dict

    def load_model_with_state_dict(
        self,
        state_dict: dict[str, torch.Tensor | DTensor],
        cpu_offload: bool,
        full_state_dict: bool,
    ) -> None:
        """Load a state dict into the managed FSDP model through its strategy."""
        self._strategy.load_model_with_state_dict(
            self.model,
            state_dict,
            cpu_offload,
            full_state_dict,
        )

    def load_checkpoint(self, load_path: str) -> None:
        """
        Load checkpoint from local path.

        Args:
            load_path: the directory to load checkpoint.
        """
        self.wait_checkpoint()
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
            self.is_weight_offloaded = False
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)
            self.is_optimizer_offloaded = False

        self._strategy.load_checkpoint(
            self.model, self.optimizer, self.lr_scheduler, load_path
        )
        if isinstance(self.optimizer, StreamedAdamW):
            self.optimizer.restore_host_state()
            if (
                Worker.torch_platform is not None
                and Worker.torch_platform.is_available()
            ):
                Worker.torch_platform.empty_cache()
        if self.ema is not None:
            self.ema.load_checkpoint(self.model, load_path)

    def poll_checkpoint(self) -> bool:
        """Return whether writes have finished, propagating any write error."""
        return self._checkpoint_task.poll()

    def wait_checkpoint(self) -> None:
        """Wait for outstanding writes before reusing checkpoint storage."""
        self._checkpoint_task.wait()

    def close_checkpoint(self) -> None:
        """Wait for outstanding writes and release the checkpoint queue."""
        self._checkpoint_task.close()

    def abort_checkpoint(self) -> None:
        """Release the write queue after a failed checkpoint."""
        self._checkpoint_task.abort()

    def save_checkpoint(
        self, save_path: str, step: int = 0, is_temporary: bool = False
    ) -> bool:
        """Save training state and return whether any writes are pending."""
        self.wait_checkpoint()
        config = self._cfg.fsdp_config
        async_task = (
            self._checkpoint_task
            if config.get("async_save", False) and self.ema is None
            else None
        )
        export = config.get("save_full_model_weights", True) and not is_temporary
        try:
            with ExitStack() as stack:
                if self.is_weight_offloaded and (
                    async_task is None
                    or export
                    or self._strategy.get_fsdp_version() != FSDPVersion.FSDP2
                ):
                    self.load_param_and_grad(self.device)
                    stack.callback(self.offload_param_and_grad)
                if self.is_optimizer_offloaded and async_task is None:
                    self.load_optimizer(self.device)
                    stack.callback(self.offload_optimizer)

                self._strategy.save_checkpoint(
                    self.model,
                    self.optimizer,
                    self.lr_scheduler,
                    save_path,
                    save_full_model_weights=export,
                    async_task=async_task,
                )
                if self.ema is not None:
                    self.ema.save_checkpoint(
                        self.model,
                        self._strategy,
                        save_path,
                        save_full_model_weights=export,
                    )
        except BaseException:
            try:
                self.abort_checkpoint()
            except BaseException:
                get_logger().exception("Failed to abort the FSDP checkpoint.")
            raise
        return self._checkpoint_task.pending

    def offload_param_and_grad(self, offload_grad: bool = False) -> None:
        """
        Offload FSDP parameters and gradients(options) to CPU.

        Args:
            offload_grad: whether to offload gradients.
        """
        self._strategy.offload_param_and_grad(self.model, offload_grad)
        if self.ema is not None:
            self.ema.offload()
        self.is_weight_offloaded = True

    def load_param_and_grad(self, device_id: int, load_grad: bool = False) -> None:
        """
        Load FSDP parameters and gradients(options) to the specified device.

        Args:
            device_id: the target device id to load parameters and gradients.
            load_grad: whether to load gradients.
        """
        self._strategy.onload_param_and_grad(self.model, device_id, load_grad)
        if self.ema is not None:
            self.ema.onload(self.model)
        self.is_weight_offloaded = False

    def offload_optimizer(self) -> None:
        """
        Offload optimizer states to CPU.
        """
        if isinstance(self.optimizer, StreamedAdamW):
            self.is_optimizer_offloaded = True
            return
        self._strategy.offload_optimizer(self.optimizer)
        self.is_optimizer_offloaded = True

    def load_optimizer(self, device_id: int) -> None:
        """
        Load optimizer states to the specified device.

        Args:
            device_id: the target device id to load optimizer states.
        """
        if isinstance(self.optimizer, StreamedAdamW):
            self.is_optimizer_offloaded = False
            return
        self._strategy.onload_optimizer(self.optimizer, device_id)
        self.is_optimizer_offloaded = False

    def optimizer_step(self) -> tuple[float, list[float]]:
        """
        Perform optimizer step using its optimizer, lr_scheduler and grad_scaler.

        Returns:
            A tuple of (grad_norm, lr_list), lr_list contains learning rates for all param groups.
        """
        self.optimizer_steps += 1
        self.grad_scaler.unscale_(self.optimizer)
        grad_norm = self._strategy.clip_grad_norm_(
            model=self.model,
        )

        if not torch.isfinite(torch.as_tensor(grad_norm)):
            self._logger.warning(
                f"[FSDP] Non-finite grad norm {grad_norm} detected. Skipping optimizer step."
            )
        else:
            # StreamedAdamW updates the host tensors borrowed by the DCP write.
            if isinstance(self.optimizer, StreamedAdamW):
                self.wait_checkpoint()
            self.grad_scaler.step(optimizer=self.optimizer)
            if self.ema is not None:
                self.ema.update(self.model)

        self.grad_scaler.update()

        if self.critic_warmup_steps > 0:
            lr_list = [0.0 for _ in self.optimizer.param_groups]
            if self.optimizer_steps >= self.critic_warmup_steps:
                self.optimizer = self.build_optimizer(model=self.model)
                self.critic_warmup_steps = 0
                self.lr_scheduler = self.build_lr_scheduler(
                    optimizer=self.optimizer,
                    optim_config=self._cfg.optim,
                )
        else:
            lr_list = [group["lr"] for group in self.optimizer.param_groups]

        return grad_norm, lr_list

    def build_optimizer_step_metrics(
        self, grad_norm: float, lr_list: list[float]
    ) -> dict[str, float]:
        """Build actor (and optional critic) logging metrics for an optimizer step."""
        metrics: dict[str, float] = {
            "actor/grad_norm": grad_norm,
            "actor/lr": lr_list[0],
        }
        critic_idx = self._critic_param_group_idx
        if critic_idx is not None and critic_idx < len(lr_list):
            metrics["critic/lr"] = lr_list[critic_idx]
        return metrics

    def build_lr_scheduler(
        self, optimizer: Optimizer, optim_config: DictConfig, last_epoch: int = -1
    ) -> LRScheduler:
        """
        Build the learning rate scheduler based on the configuration.
        Currently only support LambdaLR scheduler with various warmup styles.

        Args:
            optimizer (Optimizer): The optimizer for which to schedule the learning rate.
            optim_config (DictConfig): The optimizer config.
            last_epoch (int): The scheduler epoch to resume from.

        Returns:
            LRScheduler: The learning rate scheduler.
        """
        total_steps = optim_config.get("total_training_steps", 0)
        num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
        lr_scheduler = optim_config.get("lr_scheduler", None)
        if lr_scheduler is None:
            if optim_config.get("warmup_style", None) is not None:
                self._logger.warning(
                    "[FSDP] `actor.optim.warmup_style` is ignored; set "
                    "`actor.optim.lr_scheduler` explicitly. Keeping default 'constant'."
                )
            lr_scheduler = "constant"
        num_cycles = optim_config.get("num_cycles", 0.5)
        min_lr = optim_config.get("min_lr", 0.0)
        min_lr_rate = optim_config.get("min_lr_rate", None)
        if num_warmup_steps < 0:
            num_warmup_steps_ratio = optim_config.get("lr_warmup_steps_ratio", 0.0)
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        return get_lr_scheduler(
            lr_scheduler=lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_steps,
            num_cycles=num_cycles,
            min_lr=min_lr,
            min_lr_rate=min_lr_rate,
            last_epoch=last_epoch,
        )

    def build_optimizer(
        self,
        model: Union[nn.Module, FSDPModule, FSDP],
        enable_critic_warmup: bool = False,
    ) -> Optimizer:
        """Build the configured optimizer (``adam``/``adamw`` or ``muon``) and attach model hooks.

        Args:
            model: The model to optimize, can be nn.Module, FSDPModule (used in FSDP2) or FSDP.
            enable_critic_warmup: Whether to enable critic warmup used for value network.

        Returns:
            Optimizer: The constructed optimizer.
        """
        raw_optimizer = self._cfg.optim.get("optimizer", None)
        optimizer_type = (
            "adamw" if raw_optimizer is None else str(raw_optimizer).lower()
        )
        betas = (
            self._cfg.optim.get("adam_beta1", 0.9),
            self._cfg.optim.get("adam_beta2", 0.999),
        )
        adam_eps = self._cfg.optim.get("adam_eps", 1e-8)
        weight_decay = self._cfg.optim.get("weight_decay", 1e-2)

        params_actor = []
        params_critic = []
        actor_params_names = []

        if enable_critic_warmup:
            self._logger.info("[FSDP] Enable critic warmup for value head.")
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.store_requires_grad_param_name.append(name)
                    if "value_head" in name or "model.value_head" in name:
                        params_critic.append(param)
                        continue
                    param.requires_grad = False

        else:
            for name, param in model.named_parameters():
                if name in self.store_requires_grad_param_name:
                    param.requires_grad = True
                if param.requires_grad:
                    if "value_head" in name or "model.value_head" in name:
                        params_critic.append(param)
                    else:
                        params_actor.append(param)
                        actor_params_names.append(name)

        lr_multipliers = getattr(model, "lr_multipliers", None)
        use_fp32_master_params = bool(
            self._cfg.optim.get("use_fp32_master_params", False)
        )
        use_streamed_adamw = bool(self._cfg.optim.get("streamed_adamw", False))

        # Fused AdamW avoids a large foreach temp buffer during optimizer warmup
        # for NO_SHARD models. Sharded scalar parameters and StreamedAdamW cannot use this path.
        all_params = [*params_actor, *params_critic]
        use_fused_adamw = (
            not use_fp32_master_params
            and not use_streamed_adamw
            and self._cfg.fsdp_config.get("sharding_strategy", "full_shard")
            == "no_shard"
            and Worker.torch_device_type == "cuda"
            and Worker.torch_platform is not None
            and Worker.torch_platform.is_available()
            and not any(p.dim() == 0 for p in all_params)
        )

        if optimizer_type in ("adam", "adamw"):
            validate_adam_mixed_precision(
                model,
                use_fp32_master_params=use_fp32_master_params or use_streamed_adamw,
            )
            param_groups = group_params_by_lr(
                list(zip(actor_params_names, params_actor)),
                self._cfg.optim.lr,
                dict(lr_multipliers) if lr_multipliers else None,
                extra_group_kwargs={"betas": betas},
            )
            if lr_multipliers and param_groups:
                self._logger.info(
                    f"[FSDP] Applied lr_multipliers={dict(lr_multipliers)} -> "
                    f"{len(param_groups)} actor param group(s): "
                    f"{[g['lr'] for g in param_groups]}"
                )
            if len(params_critic) > 0:
                param_groups.append(
                    {
                        "params": params_critic,
                        "lr": self._cfg.optim.value_lr,
                        "betas": betas,
                        "role": "critic",
                    }
                )
            optimizer = build_adamw(
                param_groups,
                eps=adam_eps,
                weight_decay=weight_decay,
                use_fp32_master_params=use_fp32_master_params,
                streamed_adamw=use_streamed_adamw,
                streamed_adamw_chunk_bytes=self._cfg.optim.get(
                    "streamed_adamw_chunk_bytes", None
                ),
                fused=use_fused_adamw,
            )
        elif optimizer_type == "muon":
            optimizer = build_muon(
                list(zip(actor_params_names, params_actor)),
                lr=self._cfg.optim.lr,
                weight_decay=weight_decay,
                betas=betas,
                adam_eps=adam_eps,
                momentum=self._cfg.optim.get("momentum", 0.95),
                nesterov=self._cfg.optim.get("nesterov", True),
                ns_steps=int(self._cfg.optim.get("ns_steps", 5)),
                muon_eps=float(self._cfg.optim.get("muon_eps", 1e-7)),
                adjust_lr_fn=str(
                    self._cfg.optim.get("adjust_lr_fn", "match_rms_adamw")
                ),
                exclude_patterns=self._cfg.optim.get("muon_exclude_patterns", None),
                include_3d_params=bool(
                    self._cfg.optim.get("muon_include_3d_params", False)
                ),
                lr_multipliers=dict(lr_multipliers) if lr_multipliers else None,
                critic_params=params_critic,
                value_lr=self._cfg.optim.value_lr if params_critic else None,
                fused_adamw=use_fused_adamw,
                require_muon_params=bool(params_actor),
            )
        else:
            raise ValueError(
                f"Unsupported optim.optimizer {raw_optimizer!r}; "
                "expected 'adam', 'adamw', or 'muon'."
            )

        self._critic_param_group_idx = (
            len(optimizer.param_groups) - 1 if params_actor and params_critic else None
        )

        # run optimizer empty step to initialize optimizer.state
        # to avoid KeyError during get_state_dict/set_state_dict
        # in save/load_checkpoint calls
        warmup_optimizer_state(optimizer)
        # Register model hooks after warmup and only on the full optimizer so
        # empty or critic-only warmup steps never trigger them.
        if not enable_critic_warmup and hasattr(model, "register_optimizer_hooks"):
            model.register_optimizer_hooks(optimizer)
        return optimizer

    @staticmethod
    def _build_single_optimizer(
        params: list[torch.nn.Parameter], config: DictConfig
    ) -> torch.optim.Optimizer:
        if config.get("optimizer", "adam") == "muon":
            return torch.optim.Muon(
                params,
                lr=config.lr,
                weight_decay=config.get("weight_decay", 0.1),
                momentum=config.get("momentum", 0.95),
                nesterov=config.get("nesterov", True),
                adjust_lr_fn=config.get("adjust_lr_fn", None),
            )
        fused = config.get("fused", None)
        if fused is True and not (
            Worker.torch_device_type == "cuda" and Worker.torch_platform.is_available()
        ):
            fused = None
        return torch.optim.Adam(
            [
                {
                    "params": params,
                    "lr": config.lr,
                    "betas": (
                        config.get("adam_beta1", 0.9),
                        config.get("adam_beta2", 0.999),
                    ),
                    "eps": config.get("adam_eps", 1e-8),
                },
            ],
            fused=fused,
            capturable=bool(config.get("capturable", False)),
        )

    def build_optimizers(
        self,
        model: Union[nn.Module, FSDPModule, FSDP],
        main_optim_config: DictConfig,
        param_filters: dict[str, list[str]],
        filtered_optim_config: dict[str, DictConfig],
    ):
        """Build the main optimizer and one optimizer per entry of ``param_filters``.

        A config with ``optimizer: muon`` builds ``torch.optim.Muon`` for its
        parameters, which must all be matrices; any other config builds Adam.
        An Adam config may set ``fused`` on CUDA devices; ``capturable: True``
        keeps Adam's step count on the device, so a CUDA graph can record the
        step.
        """
        validate_adam_mixed_precision(model, optimizer_name="Adam")

        main_optim_params = []
        filtered_params_dict = {key: [] for key in param_filters.keys()}

        # ISSUE: currently the net weight still bind with the actor.
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            is_matched = False
            for key, filters in param_filters.items():
                for f in filters:
                    if f in name:
                        filtered_params_dict[key].append(param)
                        is_matched = True
                        break
                if is_matched:
                    break

            if is_matched:
                continue

            main_optim_params.append(param)

        assert len(main_optim_params) > 0
        optimizers = [
            self._build_single_optimizer(main_optim_params, main_optim_config)
        ]

        for key, params in filtered_params_dict.items():
            assert len(params) > 0, (
                f"optimer {key=} is not match any params, with {param_filters[key]=}"
            )
        for key, params in filtered_params_dict.items():
            optimizers.append(
                self._build_single_optimizer(params, filtered_optim_config[key])
            )
        return optimizers

    def build_grad_scaler(self, enabled: bool, **kwargs) -> ShardedGradScaler:
        """
        Build the gradient scaler based on the configuration.

        Args:
            enabled (bool): Whether to enable gradient scaling.
            kwargs: Optional parameters for ShardedGradScaler.

        Returns:
            ShardedGradScaler: The gradient scaler.
        """
        return ShardedGradScaler(enabled=enabled, **kwargs)

    def before_micro_batch(
        self, model: Union[FSDP, FSDPModule], is_last_micro_batch: bool
    ) -> ContextManager:
        """
            Setup context manager before processing a micro-batch.
            This is used to control gradient synchronization behavior.
            Depending on the specific FSDP strategy being used, if using
            FSDP, it will return model.no_sync() for non-last micro-batches to
            avoid gradient synchronization, and nullcontext() for the last
            micro-batch to ensure gradients are synchronized and updated.
            If using FSDP2, it will set requires_gradient_sync flag
            on the model accordingly.

        Args:
            model: The FSDP or FSDPModule model.
            is_last_micro_batch: A boolean indicating if this is the last micro-batch.

        Returns:
            A context manager for the micro-batch processing.
        """
        return self._strategy.before_micro_batch(
            model=model, is_last_micro_batch=is_last_micro_batch
        )

    @staticmethod
    def _rename_sync_key(key: str, agent_and_has_visual: bool) -> str:
        """Map HF VLM language-model keys to the SGLang naming scheme when needed."""
        if agent_and_has_visual and key.startswith("model.language_model."):
            return "model." + key[21:]
        return key

    def send_hf_weights(
        self,
        state_dict: dict,
        dst_group_name: str,
        dst_ranks: list[tuple[int, int]],
        *,
        use_cuda_ipc: bool = False,
        dtype: torch.dtype | None = None,
        cpu_offload: bool = False,
        version: int | None = None,
        rename_vlm_keys: bool = False,
        fp32_modules: tuple[str, ...] = (),
    ) -> None:
        """Gather full parameter tensors and send buckets to rollout receivers.

        All FSDP ranks participate, including ranks with no send targets.
        The first bucket carries its count and an optional policy version.
        """
        has_visual = rename_vlm_keys and any("visual." in name for name in state_dict)
        fp32_names: set[str] = set()
        if fp32_modules:
            for orig_key in state_dict:
                if "_extra_state" in orig_key:
                    continue
                renamed_key = self._rename_sync_key(orig_key, has_visual)
                if matches_fp32_module(
                    renamed_key, fp32_modules
                ) or matches_fp32_module(orig_key, fp32_modules):
                    fp32_names.add(renamed_key)
        buckets = self.divide_model_to_bucket(
            state_dict, has_visual, dtype=dtype, fp32_modules=fp32_modules
        )
        if not buckets:
            raise ValueError("Server weight synchronization requires nonempty state")
        if use_cuda_ipc and cpu_offload:
            raise ValueError("CUDA IPC weight synchronization requires GPU tensors")
        handles = []
        for index, bucket in enumerate(buckets):
            names = list(bucket.keys())
            if fp32_modules:
                target_dtypes: list[torch.dtype | None] | None = [
                    torch.float32 if name in fp32_names else dtype for name in names
                ]
            elif dtype is not None:
                target_dtypes = [dtype] * len(names)
            else:
                target_dtypes = None
            gathered = materialize_tensors(
                list(bucket.values()),
                dtypes=target_dtypes,
                discard_output=not dst_ranks,
            )
            if not dst_ranks:
                continue
            buffer = {}
            for name, tensor in zip(names, gathered):
                assert tensor is not None
                if cpu_offload:
                    tensor = tensor.cpu()
                buffer[name] = reduce_tensor(tensor) if use_cuda_ipc else tensor
            del gathered
            if index == 0:
                buffer["bucket_length"] = torch.tensor(
                    [len(buckets)], device="cpu" if cpu_offload else self.device
                )
                if version is not None:
                    buffer["weight_version"] = int(version)
            for handle in handles:
                handle.wait()
            handles = [
                self.send(buffer, dst_group_name, list(rank), async_op=True)
                for rank in dst_ranks
            ]
        for handle in handles:
            handle.wait()

    def divide_model_to_bucket(
        self,
        state_dict: dict[str, torch.Tensor | DTensor],
        agent_and_has_visual: bool = False,
        dtype: torch.dtype | None = None,
        fp32_modules: tuple[str, ...] = (),
    ) -> list[dict[str, torch.Tensor | DTensor]]:
        bucket_capacity = self.bucket_capacity
        model_bucket_list = []
        current_capacity = 0
        model_bucket = {}
        for key, val in state_dict.items():
            if "_extra_state" in key:
                continue
            # for agent, we use sglang backend so the name mapping is needed
            name = self._rename_sync_key(key, agent_and_has_visual)

            if (
                fp32_modules
                and val.is_floating_point()
                and (
                    matches_fp32_module(name, fp32_modules)
                    or matches_fp32_module(key, fp32_modules)
                )
            ):
                elem_size = torch.float32.itemsize
            elif dtype is not None and val.is_floating_point():
                elem_size = dtype.itemsize
            else:
                elem_size = val.element_size()
            # DTensor.numel() already reports the global element count.
            tensor_bytes = val.numel() * elem_size
            if model_bucket and current_capacity + tensor_bytes > bucket_capacity:
                model_bucket_list.append(model_bucket)
                current_capacity = 0
                model_bucket = {}

            model_bucket[name] = val
            current_capacity += tensor_bytes

            if current_capacity >= bucket_capacity:
                model_bucket_list.append(model_bucket)
                current_capacity = 0
                model_bucket = {}

        if len(model_bucket) > 0:
            model_bucket_list.append(model_bucket)
        return model_bucket_list

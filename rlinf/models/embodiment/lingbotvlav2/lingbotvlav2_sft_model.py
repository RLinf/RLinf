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

"""LingBot-VLA 2.0 policy adapter for RLinf FSDP2 SFT."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.distributed.device_mesh import DeviceMesh
from torch.optim import Optimizer
from torch.utils._pytree import tree_map

from rlinf.hybrid_engines.fsdp import FSDPModule
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.lingbotvlav2.utils import (
    build_moe_lr_multipliers,
    build_vla_policy,
    init_vla_parallel_state,
    load_training_config,
    parse_vision_lr_multiplier,
    read_checkpoint_metadata,
    validate_model_config,
)
from rlinf.utils.logging import get_logger

_SFT_REQUIRED_PATHS = (
    "model_path",
    "tokenizer_path",
    "lingbotvlav2.training_config_path",
)

_DEFAULT_SFT_METRIC_KEYS = (
    "router_z_loss",
    "moe_summary/maxvio_avg",
    "moe_summary/maxvio_max",
    "moe_summary/min_load_ratio",
    "moe_summary/entropy_avg_rank0",
)


class AlignmentTeachers:
    """Build frozen depth and video teachers and compute alignment targets."""

    def __init__(self, align_params: dict[str, Any], use_compile: bool):
        from lingbotvla.models.vla.vision_models.module_utils import (
            build_depth_model,
            build_video_model,
        )

        self.align_params = align_params
        depth_cfg = align_params.get("depth") or {}
        self.depth_models = build_depth_model(align_params) if depth_cfg else None
        if self.depth_models is not None and use_compile:
            self.depth_models = tuple(
                torch.compile(model) for model in self.depth_models
            )
        self.video_teacher = (
            build_video_model(align_params["video"])
            if align_params.get("use_future_video", False)
            else None
        )

    def add_targets(
        self, batch: dict[str, Any], device: torch.device, device_type: str
    ) -> dict[str, Any]:
        """Return the batch augmented with depth and future-video teacher targets."""
        batch = dict(batch)
        pil_images = batch.pop("pil_images").to(device)
        depth_cfg = self.align_params.get("depth") or {}
        use_future_depth = bool(depth_cfg.get("use_future_depth", False))
        use_future_video = bool(self.align_params.get("use_future_video", False))
        future_pil_images = None
        if use_future_depth or use_future_video:
            future_pil_images = batch.pop("future_pil_images", None)
            if future_pil_images is None:
                raise ValueError(
                    "Future alignment requires future_pil_images in the batch."
                )
            future_pil_images = future_pil_images.to(device)
        effective_fps = batch.pop("future_video_effective_fps", None)
        if isinstance(effective_fps, torch.Tensor):
            effective_fps = effective_fps.to(device)

        from lingbotvla.models.vla.vision_models.module_utils import (
            get_depth_target,
            get_video_target,
        )

        with (
            torch.no_grad(),
            torch.autocast(device_type, dtype=torch.bfloat16),
        ):
            if depth_cfg:
                batch["depth_targets"], _ = get_depth_target(
                    depth_cfg["model_type"],
                    self.depth_models,
                    pil_images,
                )
                if use_future_depth:
                    batch["future_depth_targets"], _ = get_depth_target(
                        depth_cfg["model_type"],
                        self.depth_models,
                        future_pil_images,
                    )
            if use_future_video:
                video_targets = get_video_target(
                    self.video_teacher,
                    pil_images,
                    future_pil_images,
                    self.align_params["video"],
                    effective_fps=effective_fps,
                )
                if isinstance(video_targets, dict):
                    batch["future_video_targets"] = video_targets["patch"]
                    batch["future_video_cls_targets"] = video_targets.get("cls")
                    batch["future_video_current_patch"] = video_targets.get(
                        "current_patch"
                    )
                elif isinstance(video_targets, tuple):
                    (
                        batch["future_video_targets"],
                        batch["future_video_cls_targets"],
                    ) = video_targets
                else:
                    batch["future_video_targets"] = video_targets
        return batch


class LingbotVLAV2SftModel(nn.Module, BasePolicy):
    """Adapt the LingBot-VLA 2.0 policy to RLinf FSDP2 SFT."""

    def __init__(self, config: DictConfig, torch_dtype: torch.dtype):
        super().__init__()
        from lingbotvla.checkpoint_metadata import build_checkpoint_config

        validate_model_config(config, torch_dtype, _SFT_REQUIRED_PATHS)
        self.config = config
        self.sft_teachers: AlignmentTeachers | None = None
        self.log_detailed_sft_metrics = bool(
            OmegaConf.select(config, "log_detailed_sft_metrics", default=False)
        )
        init_vla_parallel_state()

        checkpoint_dir = Path(config.model_path).expanduser()
        training_config = load_training_config(config.lingbotvlav2.training_config_path)
        self._training_config = training_config
        train_cfg = training_config["train"]
        checkpoint_meta = {
            **read_checkpoint_metadata(
                checkpoint_dir,
                config.lingbotvlav2.training_config_path,
                int(config.num_action_chunks),
            ),
            **training_config["model"],
            **train_cfg,
            "train_expert_only": bool(
                OmegaConf.select(
                    config,
                    "train_expert_only",
                    default=train_cfg.get("train_expert_only", False),
                )
            ),
            "freeze_vision_encoder": bool(
                OmegaConf.select(
                    config,
                    "freeze_vision_encoder",
                    default=train_cfg.get("freeze_vision_encoder", False),
                )
            ),
        }
        enable_expert_lr_multiplier = OmegaConf.select(
            config, "enable_expert_lr_multiplier", default=None
        )
        if enable_expert_lr_multiplier is not None:
            checkpoint_meta["use_moe_expert_lr"] = bool(enable_expert_lr_multiplier)
        self.lr_multipliers: dict[str, float] = build_moe_lr_multipliers(
            checkpoint_meta
        )
        vision_lr_multiplier = parse_vision_lr_multiplier(
            OmegaConf.select(config, "vision_lr_multiplier", default=1.0),
            field_name="actor.model.vision_lr_multiplier",
        )
        self._moe_load_balance_cfg: dict[str, Any] | None = (
            {
                "coeff": float(checkpoint_meta.get("bias_update_speed", 0.0)),
                "bias_centering": bool(checkpoint_meta.get("bias_centering", False)),
                "update_interval": int(checkpoint_meta.get("bias_update_interval", 1)),
            }
            if checkpoint_meta.get("use_moe", False)
            else None
        )

        model_config = build_checkpoint_config(checkpoint_meta, config.tokenizer_path)
        model_config.use_cache = False
        self.enable_alignment_heads = bool(
            OmegaConf.select(config, "enable_alignment_heads", default=True)
        )
        # Preserve Foundation weight precision before copying checkpoint tensors.
        self.vla_model, self.horizon, self.latent_dim = build_vla_policy(
            model_config,
            config,
            checkpoint_dir,
            enable_alignment_heads=self.enable_alignment_heads,
            pre_load_dtype=torch_dtype,
            require_full_horizon=True,
        )
        if vision_lr_multiplier != 1.0:
            vision_module = self.vla_model.model.qwenvl_with_expert.qwenvl.visual
            for name, module in self.named_modules():
                if module is vision_module:
                    self.lr_multipliers[f"{name}."] = vision_lr_multiplier
                    break
        get_logger().info(
            "LingBot-VLA V2 SFT loaded: trainable=%d total=%d horizon=%d latent_dim=%d",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
            sum(p.numel() for p in self.parameters()),
            self.horizon,
            self.latent_dim,
        )

    def apply_fsdp2(
        self, device_mesh: DeviceMesh, fsdp_config: DictConfig
    ) -> FSDPModule:
        """Wrap the LingBot-VLA V2 policy with upstream FSDP2 boundaries for SFT."""
        from lingbotvla.distributed.torch_parallelize import build_parallelize_model

        from rlinf.hybrid_engines.fsdp import fully_shard

        training_config = self._training_config
        train_cfg = training_config["train"]
        vla_model = self.vla_model
        align_params = vla_model.config.align_params
        if align_params:
            self.sft_teachers = AlignmentTeachers(
                align_params, train_cfg["use_compile"]
            )
        vla_model = build_parallelize_model(
            vla_model,
            enable_full_shard=train_cfg["enable_full_shard"],
            enable_mixed_precision=train_cfg.get("enable_mixed_precision", True),
            enable_fp32=train_cfg["enable_fp32"],
            enable_gradient_checkpointing=train_cfg["enable_gradient_checkpointing"],
            basic_modules=vla_model._no_split_modules,
            enable_reentrant=train_cfg.get("enable_reentrant", False),
            enable_forward_prefetch=train_cfg.get("enable_forward_prefetch", False),
            fsdp_llm_blocks=False,
            ignore_norm=False,
            use_depth_align=bool(align_params),
            split_fused_experts_from_decoder_fsdp=train_cfg.get(
                "split_fused_experts_from_decoder_fsdp", False
            ),
            vlm_fsdp=train_cfg["vlm_fsdp"],
            use_future_image=bool(align_params)
            and training_config["data"].get("use_future_image", False),
        )
        if train_cfg["use_compile"]:
            # Compile in-place so self.vla_model stays an FSDPModule without _orig_mod keys.
            vla_model.compile()
        self.vla_model = vla_model
        # Outer adapter holds no parameters; inner shards follow train.enable_full_shard.
        return fully_shard(self, mesh=device_mesh, reshard_after_forward=False)

    def register_optimizer_hooks(self, optimizer: Optimizer) -> None:
        """Attach the MoE load-balance pre-step hook when enabled."""
        if self._moe_load_balance_cfg is None:
            return
        from lingbotvla.models.vla.lingbot_vla.moe_load_balance import (
            build_moe_load_balance_hook,
        )

        optimizer.register_step_pre_hook(
            build_moe_load_balance_hook(self, **self._moe_load_balance_cfg)
        )

    def forward(self, forward_type: ForwardType = ForwardType.SFT, **kwargs: Any):
        if forward_type != ForwardType.SFT:
            raise NotImplementedError(
                f"LingbotVLAV2SftModel supports ForwardType.SFT only, got {forward_type}."
            )
        return self.sft_forward(**kwargs)

    def sft_forward(self, data: dict, **kwargs: Any) -> dict:
        """Compute SFT losses and auxiliary alignment or MoE metrics."""
        device = next(self.vla_model.parameters()).device
        if self.sft_teachers is not None:
            data = self.sft_teachers.add_targets(data, device, device.type)
        data = tree_map(
            lambda x: (
                x.contiguous().to(device=device, non_blocking=True)
                if isinstance(x, torch.Tensor)
                else x
            ),
            data,
        )
        dtype = data["state"].dtype
        outputs = self.vla_model(
            images=data["images"].to(dtype),
            img_masks=data["img_masks"],
            state=data["state"].to(dtype),
            lang_tokens=data["lang_tokens"],
            lang_masks=data["lang_masks"],
            actions=data["actions"].to(dtype),
            joint_mask=data.get("joint_mask"),
            action_is_pad=data.get("action_is_pad"),
            image_grid_thw=data.get("image_grid_thw"),
            noise=data.get("noise"),
            time=data.get("time"),
            depth_targets=data.get("depth_targets"),
            future_depth_targets=data.get("future_depth_targets"),
            future_video_targets=data.get("future_video_targets"),
            future_video_cls_targets=data.get("future_video_cls_targets"),
            future_video_current_patch=data.get("future_video_current_patch"),
        )
        (
            total_loss,
            loss_vla,
            loss_depth,
            loss_future_depth,
            loss_future_video,
            seq_wise_loss,
            loss_dict,
            *_,
        ) = outputs
        extra_metrics = {
            key: value
            for key, value in loss_dict.items()
            if key != "batch_mean_losses"
            and (self.log_detailed_sft_metrics or key in _DEFAULT_SFT_METRIC_KEYS)
        }
        if "moe_summary/entropy_avg_rank0" in extra_metrics:
            extra_metrics["moe_summary/entropy_avg"] = extra_metrics.pop(
                "moe_summary/entropy_avg_rank0"
            )
        return {
            "loss": total_loss,
            "l1_loss": loss_vla,
            "depth_loss": loss_depth,
            "future_depth_loss": loss_future_depth,
            "future_video_loss": loss_future_video,
            "seq_wise_loss": seq_wise_loss,
            **extra_metrics,
        }

    def default_forward(self, **kwargs: Any):
        raise NotImplementedError(
            "LingbotVLAV2SftModel supports ForwardType.SFT only; "
            "use LingbotVLAV2ActionModel for RL or evaluation."
        )

    def predict_action_batch(self, **kwargs: Any):
        raise NotImplementedError(
            "LingbotVLAV2SftModel supports ForwardType.SFT only; "
            "use LingbotVLAV2ActionModel for RL or evaluation."
        )

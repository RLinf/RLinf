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

"""LingBot-VLA 2.0 policy adapter for RLinf SFT and flow-SDE PPO."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import yaml
from lingbotvla.checkpoint_metadata import build_checkpoint_config
from lingbotvla.data.vla_data.utils import FeatureTransform
from lingbotvla.distributed.parallel_state import (
    get_parallel_state,
    init_parallel_state,
)
from lingbotvla.models import build_processor
from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import (
    LingbotVlaV2Policy,
)
from lingbotvla.models.vla.lingbot_vla.qwen2_action_expert import (
    apply_lingbot_qwen2_patch,
)
from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import (
    apply_lingbot_qwen3_vl_patch,
)
from omegaconf import DictConfig, OmegaConf
from torch.distributed.device_mesh import DeviceMesh
from torch.optim import Optimizer
from torch.utils._pytree import tree_map

from rlinf.hybrid_engines.fsdp import FSDPModule
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.lingbotvlav2.utils import (
    build_moe_lr_multipliers,
    is_rl_trainable,
    load_training_config,
    load_vla_checkpoint,
    read_checkpoint_metadata,
    resolve_image_size,
    sample_with_one_sde_step,
    score_sde_step,
)
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.scheduler import Worker
from rlinf.utils.logging import get_logger


class AlignmentTeachers:
    """Build frozen depth and video teachers and compute alignment targets."""

    def __init__(self, align_params: dict[str, Any], use_compile: bool):
        from lingbotvla.models.vla.vision_models.module_utils import (
            build_depth_model,
            build_video_model,
        )

        self.align_params = align_params
        self.depth_models = build_depth_model(align_params)
        if use_compile:
            self.depth_models = tuple(
                torch.compile(model) for model in self.depth_models
            )
        if align_params.get("use_future_video", False):
            self.video_teacher = build_video_model(align_params["video"])

    def add_targets(
        self, batch: dict[str, Any], device: torch.device, device_type: str
    ) -> dict[str, Any]:
        """Return the batch augmented with depth and future-video teacher targets."""
        from lingbotvla.models.vla.vision_models.module_utils import (
            get_depth_target,
            get_video_target,
        )

        batch = dict(batch)
        pil_images = batch.pop("pil_images").to(device)
        use_future_depth = self.align_params["depth"].get("use_future_depth", False)
        use_future_video = self.align_params.get("use_future_video", False)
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
        with (
            torch.no_grad(),
            torch.autocast(device_type, dtype=torch.bfloat16),
        ):
            batch["depth_targets"], _ = get_depth_target(
                self.align_params["depth"]["model_type"],
                self.depth_models,
                pil_images,
            )
            if use_future_depth:
                batch["future_depth_targets"], _ = get_depth_target(
                    self.align_params["depth"]["model_type"],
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


# Rollout and actor both compute in bf16. ``torch_dtype`` only sets how the
# trainable weights are stored: fp32 in the FSDP actor, so small optimizer steps
# are not rounded away, and bf16 in the rollout. FSDP2 casts the actor's fp32
# weights to bf16 for compute, which matches the rollout's bf16 copy.
_COMPUTE_DTYPE = torch.bfloat16
_COMMON_REQUIRED_PATHS = (
    "model_path",
    "tokenizer_path",
    "lingbotvlav2.training_config_path",
)
_RL_REQUIRED_PATHS = (
    "lingbotvlav2.robot_config_path",
    "lingbotvlav2.stats_path",
)


_DEFAULT_SFT_METRIC_KEYS = (
    "router_z_loss",
    "moe_summary/maxvio_avg",
    "moe_summary/maxvio_max",
    "moe_summary/min_load_ratio",
    "moe_summary/entropy_avg_rank0",
)


class LingbotVLAV2ActionModel(nn.Module, BasePolicy):
    """Adapt the LingBot-VLA 2.0 policy to RLinf SFT and flow-SDE PPO.

    In RL rollouts, one random denoising step per sample uses the flow-SDE
    transition while other steps follow the ODE; evaluation uses the ODE
    throughout. PPO scores that step on the latent coordinates decoded into
    the 14 RoboTwin controls.
    """

    _no_split_modules = ["Qwen2DecoderLayer", "Qwen3VLTextDecoderLayer"]
    # action_out_proj stays in the root FSDP unit: upstream casts its input to
    # action_out_proj.weight.dtype from outside that layer, which must read the
    # bf16 compute weight rather than the fp32 shard of a separate unit.
    _no_split_names = [
        "visual",
        "embed_tokens",
        "state_proj",
        "action_in_proj",
        "action_time_mlp_in",
        "action_time_mlp_out",
        "time_mlp_in",
        "time_mlp_out",
        "expert_final_norm",
        "value_head",
    ]

    def __init__(self, config: DictConfig, torch_dtype: torch.dtype):
        super().__init__()
        self.sft_teachers: AlignmentTeachers | None = None
        self.lr_multipliers: dict[str, float] = {}
        self._moe_load_balance_cfg: dict[str, Any] | None = None
        self._training_config: dict[str, Any] | None = None
        if torch_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                "Expected model.precision bf16 (rollout) or fp32 (actor), "
                f"got {torch_dtype}."
            )
        self.is_sft = bool(OmegaConf.select(config, "is_sft", default=False))
        required_paths = (
            _COMMON_REQUIRED_PATHS
            if self.is_sft
            else _COMMON_REQUIRED_PATHS + _RL_REQUIRED_PATHS
        )
        for key in required_paths:
            if not OmegaConf.select(config, key):
                raise ValueError(f"Expected an absolute path in model.{key}, got none.")
        self.config = config
        self.log_detailed_sft_metrics = bool(
            OmegaConf.select(config, "log_detailed_sft_metrics", default=False)
        )
        self.num_steps: int | None = None
        self.forward_micro_batch_size: int | None = None
        self.noise_level: float | None = None
        if not self.is_sft:
            self.num_steps = int(config.num_steps)
            self.forward_micro_batch_size = int(config.forward_micro_batch_size)
            if self.forward_micro_batch_size < 1:
                raise ValueError("forward_micro_batch_size must be positive")
            self.noise_level = float(config.noise_level)
            if self.num_steps < 2 or not self.noise_level > 0:
                raise ValueError(
                    "V2 flow-SDE requires num_steps >= 2 and noise_level > 0"
                )
        if config.is_lora:
            raise ValueError("V2 LoRA is not supported")
        # Rollout and standalone evaluation workers have no process group.
        # Actors initialize theirs before constructing the model.
        if torch.distributed.is_initialized():
            # RLinf owns the process group and parameter sharding. The native
            # MoE runtime still needs a matching topology to disable EP/TP.
            world_size = torch.distributed.get_world_size()
            init_parallel_state(
                dp_size=world_size,
                dp_shard_size=world_size,
                dp_mode="fsdp2",
                device_type=Worker.torch_device_type,
            )
            state = get_parallel_state()
            if (
                state.dp_size != world_size
                or state.dp_shard_size != world_size
                or state.ep_enabled
                or state.tp_enabled
                or state.pp_enabled
                or state.sp_enabled
            ):
                raise ValueError("V2 parallel state must match RLinf data parallelism")

        checkpoint_dir = Path(config.model_path).expanduser()
        checkpoint_meta = read_checkpoint_metadata(
            checkpoint_dir,
            config.lingbotvlav2.training_config_path,
            int(config.num_action_chunks),
        )
        if self.is_sft:
            training_config = load_training_config(
                config.lingbotvlav2.training_config_path
            )
            self._training_config = training_config
            train_cfg = training_config["train"]
            self.lr_multipliers = build_moe_lr_multipliers(train_cfg)
            if train_cfg.get("use_moe", False):
                self._moe_load_balance_cfg = {
                    "coeff": float(train_cfg["bias_update_speed"]),
                    "bias_centering": bool(train_cfg.get("bias_centering", False)),
                    "update_interval": int(train_cfg.get("bias_update_interval", 1)),
                }
            checkpoint_meta = {
                **checkpoint_meta,
                **training_config["model"],
                **train_cfg,
            }
            for key in ("train_expert_only", "freeze_vision_encoder"):
                checkpoint_meta[key] = bool(train_cfg.get(key, False))
        model_config = build_checkpoint_config(checkpoint_meta, config.tokenizer_path)
        if not self.is_sft:
            model_config.train_expert_only = True
            model_config.freeze_vision_encoder = True
        self.enable_alignment_heads = bool(
            OmegaConf.select(config, "enable_alignment_heads", default=True)
        )
        full_model_config = None
        if not self.enable_alignment_heads:
            full_model_config = deepcopy(model_config)
            model_config.align_params = {}
        model_config.use_cache = not self.is_sft
        if not self.is_sft:
            model_config.attention_implementation = (
                config.lingbotvlav2.attention_implementation
            )
            # Fixed-grid caches are batch-size dependent; actor micro-batches and
            # rollout batches need not have the same size.
            model_config.precompute_grid_thw = False
            model_config.use_qwen3_fixed_grid_cache = False
            model_config.bias_update_speed = 0.0
        self.horizon = int(model_config.n_action_steps)
        self.latent_dim = int(model_config.max_action_dim)
        if config.num_action_chunks != self.horizon:
            raise ValueError("num_action_chunks must match the V2 checkpoint horizon")
        if config.action_dim != 14 or model_config.max_state_dim != 55:
            raise ValueError(
                "This V2 adapter requires RoboTwin 14D controls and 55D state"
            )

        apply_lingbot_qwen3_vl_patch()
        apply_lingbot_qwen2_patch()
        self.vla_model = LingbotVlaV2Policy(model_config, eval=True)
        if self.is_sft:
            # Preserve Foundation weight precision before copying checkpoint tensors.
            self.vla_model.to(dtype=torch_dtype)

        def _disabled_alignment_keys() -> set[str]:
            from accelerate import init_empty_weights

            with init_empty_weights():
                full_policy = LingbotVlaV2Policy(full_model_config, eval=True)
            return set(full_policy.state_dict()) - set(self.vla_model.state_dict())

        load_vla_checkpoint(
            self.vla_model,
            checkpoint_dir,
            strict=self.enable_alignment_heads,
            allowed_extra_keys_fn=(
                None if self.enable_alignment_heads else _disabled_alignment_keys
            ),
        )
        if not self.is_sft:
            self.vla_model.to(dtype=_COMPUTE_DTYPE)
        # No-grad inference kernels can have different numerical reductions.
        # The source package exposes a common differentiable MoE backend.
        self.vla_model.set_moe_forward_backend("differentiable")
        for name, param in self.vla_model.named_parameters():
            if not self.is_sft:
                param.requires_grad_(is_rl_trainable(name))
            if param.requires_grad:
                # Cast parameters only: buffers such as MoE routing biases must
                # stay bf16 so actor and rollout route tokens identically.
                param.data = param.data.to(torch_dtype)
        self.value_head = None
        if config.add_value_head:
            self.value_head = ValueHead(
                input_dim=model_config.hidden_size + model_config.max_state_dim,
                hidden_sizes=list(config.value_head.hidden_sizes),
                activation=config.value_head.activation,
                output_dim=1,
                bias_last=True,
            ).to(dtype=torch_dtype)

        self.image_size: int | None = None
        self.processor = None
        self.transform = None
        if not self.is_sft:
            with (
                Path(config.lingbotvlav2.training_config_path)
                .expanduser()
                .open() as source
            ):
                data_config = dict(yaml.safe_load(source)["data"])
            for key in ("joints", "norm_type"):
                data_config[key] = [
                    str(item) if isinstance(item, dict) else item
                    for item in data_config[key]
                ]
            data_config["img_size"] = resolve_image_size(data_config)
            self.image_size = data_config["img_size"]
            self.processor = build_processor(config.tokenizer_path)
            self.transform = FeatureTransform(
                config.lingbotvlav2.robot_config_path,
                SimpleNamespace(**data_config),
                model_config,
                self.processor,
                chunk_size=self.horizon,
                norm_stats_path=config.lingbotvlav2.stats_path,
            )
            if self.transform.actions_convert_from_state:
                raise ValueError("RoboTwin V2 needs direct qpos action commands")
        for name, module in self.named_modules():
            module._fsdp_wrap_name = name.rsplit(".", 1)[-1]
        self.vla_model.model.qwenvl_with_expert.qwen_expert.model.norm._fsdp_wrap_name = "expert_final_norm"
        get_logger().info(
            "LingBot-VLA V2 loaded: trainable=%d total=%d horizon=%d latent_dim=%d",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
            sum(p.numel() for p in self.parameters()),
            self.horizon,
            self.latent_dim,
        )

    def apply_fsdp2(
        self, device_mesh: DeviceMesh, fsdp_config: DictConfig
    ) -> FSDPModule | None:
        """Wrap the LingBot-VLA V2 policy with upstream FSDP2 boundaries for SFT."""
        if not self.is_sft:
            return None
        from lingbotvla.distributed.torch_parallelize import build_parallelize_model

        from rlinf.hybrid_engines.fsdp import fully_shard

        training_config = (
            self._training_config
            if self._training_config is not None
            else load_training_config(self.config.lingbotvlav2.training_config_path)
        )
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
            vla_model = torch.compile(vla_model)
        self.vla_model = vla_model
        return fully_shard(self, mesh=device_mesh, reshard_after_forward=False)

    def register_optimizer_hooks(self, optimizer: Optimizer) -> None:
        """Attach the MoE load-balance pre-step hook when enabled for SFT."""
        if not self.is_sft or self._moe_load_balance_cfg is None:
            return
        from lingbotvla.models.vla.lingbot_vla.moe_load_balance import (
            build_moe_load_balance_hook,
        )

        optimizer.register_step_pre_hook(
            build_moe_load_balance_hook(self, **self._moe_load_balance_cfg)
        )

    def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
        """Recompute experts inside each decoder's FSDP ownership boundary."""
        # A checkpoint around the entire velocity call re-enters shared FSDP
        # modules while their backward hooks own sharded parameters.
        self.vla_model.set_moe_activation_checkpointing(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and not self.is_sft:
            self.vla_model.model.qwenvl_with_expert.qwenvl.eval()
        return self

    def prepare_observations(self, env_obs: dict) -> dict[str, torch.Tensor]:
        """Use V2's training transform once, retaining batch-major replay inputs."""
        from torchvision.transforms.v2 import Resize

        states = env_obs["states"]
        wrists = env_obs["wrist_images"]
        if states.ndim != 2 or states.shape[-1] != 14:
            raise ValueError("RoboTwin states must be [batch, 14]")
        if wrists.shape[1] != 2:
            raise ValueError("V2 RoboTwin requires both wrist cameras")
        resize = Resize((self.image_size, self.image_size))
        prepared = []
        for index in range(len(states)):
            raw = {
                "task": env_obs["task_descriptions"][index],
                "observation.state": states[index].detach().float().cpu(),
            }
            for key, frame in (
                ("observation.images.cam_high", env_obs["main_images"][index]),
                ("observation.images.cam_left_wrist", wrists[index, 0]),
                ("observation.images.cam_right_wrist", wrists[index, 1]),
            ):
                frame = torch.as_tensor(frame).detach().cpu()
                if frame.ndim != 3 or frame.shape[-1] != 3:
                    raise ValueError("RoboTwin images must be HWC RGB")
                raw[key] = resize(frame.permute(2, 0, 1).float())
            prepared.append(self.transform.apply(raw, policy_eval=True))
        keys = (
            "images",
            "img_masks",
            "lang_tokens",
            "lang_masks",
            "state",
            "image_grid_thw",
            "state_joint_mask",
            "action_joint_mask",
        )
        return {key: torch.stack([item[key] for item in prepared]) for key in keys}

    def _device_inputs(self, inputs: dict) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        return {
            key: value.to(
                device=device,
                dtype=_COMPUTE_DTYPE if key in {"images", "state"} else value.dtype,
            )
            for key, value in inputs.items()
        }

    def _prefix(self, inputs: dict):
        flow = self.vla_model.model
        # All prefix weights are frozen in action_expert scope, including
        # depth/video queries. Keep those queries in the attention context.
        with torch.no_grad():
            prefix, padding, attention, positions, visual_mask, deepstack = (
                flow.embed_prefix(
                    inputs["images"],
                    inputs["img_masks"],
                    inputs["lang_tokens"],
                    inputs["lang_masks"],
                    image_grid_thw=inputs["image_grid_thw"],
                )
            )
            groups = attention.cumsum(dim=1)
            mask = (
                (groups[:, None, :] <= groups[:, :, None])
                & padding[:, None, :]
                & padding[:, :, None]
            )
            outputs, cache, _ = flow.qwenvl_with_expert.forward(
                attention_mask=mask,
                position_ids=positions,
                vlm_position_ids=positions,
                inputs_embeds=[prefix, None],
                past_key_values=None,
                use_cache=True,
                fill_kv_cache=True,
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=deepstack,
            )
            valid = padding.to(outputs[0].dtype).unsqueeze(-1)
            pooled = (outputs[0] * valid).sum(1) / valid.sum(1).clamp_min(1)
            features = torch.cat((pooled, inputs["state"].to(pooled.dtype)), dim=-1)
        return padding, positions, cache, features

    def _velocity(self, x: torch.Tensor, time: torch.Tensor, inputs: dict, context):
        padding, positions, cache, _ = context
        return self.vla_model.model.predict_velocity(
            inputs["state"],
            padding,
            cache,
            x.to(_COMPUTE_DTYPE),
            time.expand(len(x)),
            prefix_position_ids=positions,
        ).float()

    def _values(self, features: torch.Tensor) -> torch.Tensor:
        if self.value_head is None:
            return features.new_zeros((len(features), 1), dtype=torch.float32)
        return self.value_head(features.to(_COMPUTE_DTYPE)).float()

    def _times(self, device: torch.device) -> torch.Tensor:
        return torch.linspace(
            1, 0, self.num_steps + 1, device=device, dtype=torch.float32
        )

    @torch.no_grad()
    def predict_action_batch(self, env_obs: dict, mode: str = "train", **kwargs: Any):
        """Return physical actions plus the stochastic step PPO replays."""
        if mode not in {"train", "eval"}:
            raise ValueError(f"Unknown V2 rollout mode {mode!r}")
        prepared = self.prepare_observations(env_obs)
        parts = [
            self._sample_actions(batch, mode) for batch in self._micro_batches(prepared)
        ]
        return torch.cat([part[0] for part in parts]), {
            "prev_logprobs": torch.cat([part[1]["prev_logprobs"] for part in parts]),
            "prev_values": torch.cat([part[1]["prev_values"] for part in parts]),
            "forward_inputs": {
                key: torch.cat([part[1]["forward_inputs"][key] for part in parts])
                for key in parts[0][1]["forward_inputs"]
            },
        }

    def _micro_batches(self, inputs: dict):
        # BF16 MoE routing can change with GEMM batch shape. Use the same
        # bounded shape for rollout and replay, regardless of env/actor batching.
        for start in range(0, len(inputs["state"]), self.forward_micro_batch_size):
            yield {
                key: value[start : start + self.forward_micro_batch_size]
                for key, value in inputs.items()
            }

    def _sample_actions(self, prepared: dict, mode: str):
        inputs = self._device_inputs(prepared)
        context = self._prefix(inputs)
        device = inputs["state"].device
        shape = (len(inputs["state"]), self.horizon, self.latent_dim)
        noise = torch.randn(shape, device=device, dtype=torch.float32)
        sde_steps = None
        if mode == "train":
            sde_steps = torch.randint(self.num_steps, (shape[0],), device=device)
        x, sde_states, logprobs = sample_with_one_sde_step(
            noise,
            lambda latent, time: self._velocity(latent, time, inputs, context),
            self._times(device),
            self.noise_level,
            sde_steps,
        )
        physical = []
        for index in range(len(x)):
            item = {key: value[index].cpu() for key, value in prepared.items()}
            item["actions"] = x[index].float().cpu()
            physical.append(self.transform.unapply(item)["action"])
        actions = torch.stack(physical).float()
        if actions.shape != (shape[0], self.horizon, self.config.action_dim):
            raise ValueError(f"Unexpected V2 robot action shape {actions.shape}")
        if not torch.isfinite(actions).all():
            raise ValueError("V2 generated non-finite robot actions")
        forward_inputs = dict(prepared)
        if sde_steps is not None:
            forward_inputs.update(sde_states=sde_states, sde_steps=sde_steps)
        return actions, {
            "prev_logprobs": self._decoded_coordinates(logprobs, inputs).flatten(1),
            "prev_values": self._values(context[-1]),
            "forward_inputs": forward_inputs,
        }

    def _decoded_coordinates(self, latent: torch.Tensor, inputs: dict) -> torch.Tensor:
        """Keep the latent coordinates the robot transform decodes into controls."""
        masks = inputs["action_joint_mask"]
        mask = masks[0]
        if not (masks == mask).all() or int(mask.sum()) != self.config.action_dim:
            raise ValueError(
                f"Expected one action_joint_mask with {self.config.action_dim} "
                f"decoded coordinates, got sums {masks.sum(-1).tolist()}."
            )
        return latent[..., mask]

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs: Any):
        if forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        if forward_type != ForwardType.DEFAULT:
            raise NotImplementedError("The V2 adapter implements PPO/GRPO/SFT only")
        return self.default_forward(**kwargs)

    def sft_forward(self, data: dict, **kwargs: Any) -> dict:
        """Compute SFT losses and auxiliary alignment or MoE metrics."""
        device = next(self.vla_model.parameters()).device
        if self.sft_teachers is not None:
            data = self.sft_teachers.add_targets(data, device, device.type)
        data = tree_map(
            lambda x: (
                x.to(device=device).contiguous() if isinstance(x, torch.Tensor) else x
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

    def default_forward(
        self, forward_inputs: dict, compute_values: bool = True, **kwargs: Any
    ):
        """Re-score recorded transitions; never draw noise during actor training."""
        if forward_inputs["sde_states"].dtype != torch.float32:
            raise ValueError(
                "V2 SDE samples must stay FP32; set FSDP cast_forward_inputs=false"
            )
        parts = [
            self._score_actions(batch, compute_values)
            for batch in self._micro_batches(forward_inputs)
        ]
        return {
            key: torch.cat([part[key] for part in parts])
            if parts[0][key] is not None
            else None
            for key in parts[0]
        }

    def _score_actions(self, forward_inputs: dict, compute_values: bool):
        inputs = self._device_inputs(forward_inputs)
        states = inputs["sde_states"].detach()
        expected = (len(inputs["state"]), 2, self.horizon, self.latent_dim)
        if tuple(states.shape) != expected:
            raise ValueError(
                f"Expected SDE states {expected}, got {tuple(states.shape)}"
            )
        context = self._prefix(inputs)
        logprobs = score_sde_step(
            states,
            lambda latent, time: self._velocity(latent, time, inputs, context),
            self._times(states.device),
            inputs["sde_steps"],
            self.noise_level,
        )
        return {
            "logprobs": self._decoded_coordinates(logprobs, inputs).flatten(1),
            "values": self._values(context[-1]) if compute_values else None,
            # The transition std depends only on the noise schedule, so entropy
            # is a constant; None makes an entropy bonus fail instead of no-op.
            "entropy": None,
        }

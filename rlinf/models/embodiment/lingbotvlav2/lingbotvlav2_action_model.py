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

"""LingBot-VLA 2.0 flow-SDE PPO with an explicit latent trajectory likelihood."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import yaml
from omegaconf import DictConfig, OmegaConf

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.lingbotvlav2.fp8 import LingbotFP8Model
from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_config import decoded_action_dim
from rlinf.models.embodiment.lingbotvlav2.utils import (
    EvalNoiseSampler,
    build_vla_policy,
    init_vla_parallel_state,
    is_rl_trainable,
    read_checkpoint_metadata,
    resolve_image_size,
    sample_with_one_sde_step,
    score_sde_step,
    validate_model_config,
)
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.utils.logging import get_logger

# Rollout and actor both compute in bf16. ``torch_dtype`` only sets how the
# trainable weights are stored: fp32 in the FSDP actor, so small optimizer steps
# are not rounded away, and bf16 in the rollout. FSDP2 casts the actor's fp32
# weights to bf16 for compute, which matches the rollout's bf16 copy.
_COMPUTE_DTYPE = torch.bfloat16
_REQUIRED_PATHS = (
    "model_path",
    "tokenizer_path",
    "lingbotvlav2.training_config_path",
    "lingbotvlav2.robot_config_path",
    "lingbotvlav2.stats_path",
)


class LingbotVLAV2ActionModel(LingbotFP8Model, BasePolicy):
    """Adapt the installed V2 policy and FeatureTransform to RLinf PPO.

    A training rollout takes the flow-SDE transition at one random denoising
    step per sample and the ODE elsewhere; evaluation uses the ODE throughout.
    PPO scores the decoded coordinates before conversion to robot controls.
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
        from lingbotvla.checkpoint_metadata import build_checkpoint_config
        from lingbotvla.data.vla_data.utils import FeatureTransform
        from lingbotvla.models import build_processor

        validate_model_config(config, torch_dtype, _REQUIRED_PATHS)
        self.config = config
        self.is_libero = config.lingbotvlav2.get("data_type", "robotwin") == "libero"
        self.action_dim = int(config.action_dim)
        self.decoded_action_dim = decoded_action_dim(config)
        self.k_pos = float(config.lingbotvlav2.get("k_pos", 0.01162))
        self.k_rot = float(config.lingbotvlav2.get("k_rot", 0.10788))
        self.libero_raw_delta = self.is_libero and (
            config.lingbotvlav2.get("libero_action_mode", "abs_pose") == "raw_delta"
        )
        self.num_steps = int(config.num_steps)
        self.forward_micro_batch_size = int(config.forward_micro_batch_size)
        if self.forward_micro_batch_size < 1:
            raise ValueError("forward_micro_batch_size must be positive")
        self.noise_level = float(config.noise_level)
        self.eval_noise_sampler = EvalNoiseSampler(int(config.get("eval_seed", 0)))
        if self.num_steps < 2 or not self.noise_level > 0:
            raise ValueError("V2 flow-SDE requires num_steps >= 2 and noise_level > 0")
        init_vla_parallel_state()

        checkpoint_dir = Path(config.model_path).expanduser()
        checkpoint_meta = read_checkpoint_metadata(
            checkpoint_dir,
            config.lingbotvlav2.training_config_path,
            int(config.num_action_chunks),
        )
        model_config = build_checkpoint_config(checkpoint_meta, config.tokenizer_path)
        model_config.attention_implementation = (
            config.lingbotvlav2.attention_implementation
        )
        model_config.use_cache = True
        # Fixed-grid caches are batch-size dependent; actor micro-batches and
        # rollout batches need not have the same size.
        model_config.precompute_grid_thw = False
        model_config.use_qwen3_fixed_grid_cache = False
        model_config.bias_update_speed = 0.0
        model_config.train_expert_only = True
        model_config.freeze_vision_encoder = True
        self.enable_alignment_heads = bool(
            OmegaConf.select(config, "enable_alignment_heads", default=True)
        )
        self.vla_model, self.horizon, self.latent_dim = build_vla_policy(
            model_config,
            config,
            checkpoint_dir,
            enable_alignment_heads=self.enable_alignment_heads,
        )
        self.vla_model.to(dtype=_COMPUTE_DTYPE)
        for name, param in self.vla_model.named_parameters():
            trainable = is_rl_trainable(name)
            param.requires_grad_(trainable)
            if trainable:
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

        with (
            Path(config.lingbotvlav2.training_config_path).expanduser().open() as source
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

    def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
        """Recompute experts inside each decoder's FSDP ownership boundary."""
        # A checkpoint around the entire velocity call re-enters shared FSDP
        # modules while their backward hooks own sharded parameters.
        self.vla_model.set_moe_activation_checkpointing(True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vla_model.model.qwenvl_with_expert.qwenvl.eval()
        return self

    def _libero_frame(self, frame, resize) -> torch.Tensor:
        frame = torch.as_tensor(frame).detach().cpu()
        while frame.ndim > 3 and frame.shape[0] == 1:
            frame = frame.squeeze(0)
        if frame.ndim != 3:
            raise ValueError(f"LIBERO image must be 3D, got {tuple(frame.shape)}")
        if frame.shape[0] == 3 and frame.shape[-1] != 3:
            frame = frame.permute(1, 2, 0)
        if frame.shape[-1] != 3:
            raise ValueError(f"LIBERO image must be RGB, got {tuple(frame.shape)}")
        frame = frame.permute(2, 0, 1)
        if frame.dtype == torch.uint8:
            frame = frame.float() / 255.0
        else:
            frame = frame.float()
            if frame.max() > 2.0:
                frame = frame / 255.0
        return resize(frame)

    def prepare_observations(self, env_obs: dict) -> dict[str, torch.Tensor]:
        """Use V2's training transform once, retaining batch-major replay inputs."""
        from torchvision.transforms.v2 import Resize

        states = env_obs["states"]
        wrists = env_obs["wrist_images"]
        resize = Resize((self.image_size, self.image_size))
        prepared = []
        state_dim = 8 if self.is_libero else 14
        if states.ndim != 2 or states.shape[-1] != state_dim:
            raise ValueError(
                f"Expected states [batch, {state_dim}], got {states.shape}"
            )
        if not self.is_libero and wrists.shape[1] != 2:
            raise ValueError("V2 RoboTwin requires both wrist cameras")
        for index in range(len(states)):
            state = states[index].detach().float().cpu()
            raw = {"task": env_obs["task_descriptions"][index]}
            main = env_obs["main_images"][index]
            if self.is_libero:
                raw["image"] = self._libero_frame(main, resize)
                raw["wrist_image"] = self._libero_frame(wrists[index], resize)
            else:
                for key, frame in (
                    ("observation.images.cam_high", main),
                    ("observation.images.cam_left_wrist", wrists[index, 0]),
                    ("observation.images.cam_right_wrist", wrists[index, 1]),
                ):
                    frame = torch.as_tensor(frame).detach().cpu()
                    if frame.ndim != 3 or frame.shape[-1] != 3:
                        raise ValueError("RoboTwin images must be HWC RGB")
                    raw[key] = resize(frame.permute(2, 0, 1).float())

            if self.is_libero and not self.libero_raw_delta:
                from scipy.spatial.transform import Rotation

                quat = torch.from_numpy(
                    Rotation.from_rotvec(state[3:6].numpy()).as_quat()
                ).float()
                raw["state_pose"] = torch.cat([state[:3], quat])
                raw["state_gripper"] = torch.clamp(
                    (state[6] - state[7]) / (2.0 * 0.042), 0.0, 1.0
                ).reshape(1)
            else:
                raw["observation.state"] = state
            item = self.transform.apply(raw, policy_eval=True)
            if self.is_libero and not self.libero_raw_delta:
                item["raw_state_pose"] = raw["state_pose"]
            prepared.append(item)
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
        if self.is_libero and not self.libero_raw_delta:
            keys += ("raw_state_pose",)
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
        noise = (
            self.eval_noise_sampler.sample(shape, device)
            if mode == "eval"
            else torch.randn(shape, device=device, dtype=torch.float32)
        )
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
            out = self.transform.unapply(item)
            if self.is_libero and not self.libero_raw_delta:
                action = self._libero_action_from_abs(
                    out["action_pose"].float(),
                    out["action_gripper"].float(),
                    prepared["raw_state_pose"][index].cpu().float(),
                )
            else:
                action = out["action"]
            physical.append(action)
        actions = torch.stack(physical).float()
        if actions.shape != (shape[0], self.horizon, self.action_dim):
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

    def _libero_action_from_abs(
        self, pose: torch.Tensor, gripper: torch.Tensor, current_pose: torch.Tensor
    ) -> torch.Tensor:
        """Convert absolute next-state pose/gripper chunk to LIBERO 7D delta actions."""
        from scipy.spatial.transform import Rotation

        pos = pose[:, 0:3]
        quat = pose[:, 3:7]
        quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        cur_pos = current_pose[0:3].unsqueeze(0)
        cur_quat = current_pose[3:7].unsqueeze(0)
        prev_pos = torch.cat([cur_pos, pos[:-1]], dim=0)
        prev_quat = torch.cat([cur_quat, quat[:-1]], dim=0)
        dpos = (pos - prev_pos) / self.k_pos
        dR = (
            Rotation.from_quat(quat.numpy())
            * Rotation.from_quat(prev_quat.numpy()).inv()
        )
        drot = torch.from_numpy(dR.as_rotvec()).float() / self.k_rot
        a6 = 1.0 - 2.0 * gripper.clamp(0.0, 1.0)
        return torch.cat([dpos, drot, a6], dim=-1)

    def _decoded_coordinates(self, latent: torch.Tensor, inputs: dict) -> torch.Tensor:
        """Keep the latent coordinates the robot transform decodes into controls."""
        masks = inputs["action_joint_mask"]
        mask = masks[0]
        if not (masks == mask).all() or int(mask.sum()) != self.decoded_action_dim:
            raise ValueError(
                f"Expected one action_joint_mask with {self.decoded_action_dim} "
                f"decoded coordinates, got sums {masks.sum(-1).tolist()}."
            )
        return latent[..., mask]

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs: Any):
        if forward_type != ForwardType.DEFAULT:
            raise NotImplementedError(
                "The V2 adapter currently implements PPO/GRPO only"
            )
        return self.default_forward(**kwargs)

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

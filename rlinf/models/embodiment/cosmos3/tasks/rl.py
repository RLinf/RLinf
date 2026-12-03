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

"""Hybrid Flow-SDE WAM policies using the embodied OpenPI PPO contract."""

from __future__ import annotations

import random
from typing import Any, Literal

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.cosmos3.cosmos3_policy import Cosmos3Policy
from rlinf.models.embodiment.cosmos3.env_io import Cosmos3EnvIO
from rlinf.models.embodiment.cosmos3.sampling import bridge, libero_sde, rl_sampler
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.utils.logging import get_logger

logger = get_logger()


class Cosmos3RL(Cosmos3EnvIO, Cosmos3Policy):
    """Generate joint video/actions and score one stored stochastic action step.

    Future video follows the ODE. One action update uses Flow-SDE, with the
    current video latent included in its conditioning state. PPO re-evaluates
    that exact transition and uses the existing chunk-level advantage pipeline.
    """

    def __init__(self, model: torch.nn.Module, model_cfg: DictConfig):
        super().__init__(
            model,
            lr_multipliers=dict(model_cfg.get("lr_multipliers", {})),
            ema_enabled=False,
        )
        self.model_cfg = model_cfg
        self.rl_cfg = model_cfg.cosmos3
        self.num_steps = int(model_cfg.get("num_inference_steps", 4))
        self.action_chunk = int(model_cfg.num_action_chunks)
        self.valid_action_dim = int(self.rl_cfg.get("valid_action_dim", 10))
        self.sde_action_space = self.rl_cfg.get("sde_action_space", "rot6d")
        if self.sde_action_space not in ("rot6d", "axisangle7"):
            raise ValueError(
                f"Unsupported Cosmos3 SDE action space: {self.sde_action_space}"
            )
        self.score_dim = (
            7 if self.sde_action_space == "axisangle7" else self.valid_action_dim
        )
        self._rotation_affines = None
        self._action_normalizer = None
        self.value_head = ValueHead(
            input_dim=int(model.net.hidden_size),
            hidden_sizes=list(self.rl_cfg.get("value_hidden_dims", [512, 256, 128])),
            output_dim=1,
            activation="relu",
            bias_last=True,
        ).float()

    def forward(self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        if forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        raise NotImplementedError(
            f"Cosmos3RL does not support forward_type={forward_type}."
        )

    def _value(self, features: torch.Tensor) -> torch.Tensor:
        if self.rl_cfg.get("detach_critic_input", True):
            features = features.detach()
        dtype = next(self.value_head.parameters()).dtype
        return self.value_head(features.to(dtype))[:, 0].float()

    def _score_mask(self, context: bridge.WAMContext) -> torch.Tensor:
        mask = context.action_mask[:, context.action_offset :].reshape(
            context.state.shape[0], *context.action_shape
        )
        mask = mask.clone()
        mask[:, self.action_chunk :] = False
        mask[:, :, self.valid_action_dim :] = False
        if self.sde_action_space == "axisangle7":
            rotation = (
                mask[..., 3:9].all(dim=-1, keepdim=True).expand(*mask.shape[:-1], 3)
            )
            mask = torch.cat((mask[..., :3], rotation, mask[..., 9:10]), dim=-1)
        return mask

    def _sde_rotation_affines(self, reference):
        if (
            self._rotation_affines is None
            or self._rotation_affines[0].device != reference.device
        ):
            native = self._get_action_normalizer()
            lo = reference.new_tensor(list(self.rl_cfg.rotation_q01))
            hi = reference.new_tensor(list(self.rl_cfg.rotation_q99))
            self._rotation_affines = (
                native.offset[3:9].to(reference),
                native.scale[3:9].to(reference),
                (hi + lo) / 2,
                (hi - lo) / 2,
            )
        return self._rotation_affines

    def _sde_distribution(self, actions, velocity, indices, times):
        if self.sde_action_space == "axisangle7":
            # Rectified flow uses x_t = (1-t)*x_clean + t*eps. The SFT
            # network predicts velocity in rot6d, so convert its implied clean
            # endpoint, not the velocity itself, into the seven policy coordinates.
            t = times[indices].reshape(-1, 1, 1)
            affines = self._sde_rotation_affines(actions)
            state7 = libero_sde.to_sde_action(actions, *affines)
            clean7 = libero_sde.to_sde_action(actions - t * velocity, *affines)
            angular_velocity = (state7[..., 3:6] - clean7[..., 3:6]) / t
            velocity = torch.cat(
                (velocity[..., :3], angular_velocity, velocity[..., 9:10]), dim=-1
            )
            actions = state7
        return rl_sampler.sample_mean_var(
            actions,
            velocity,
            indices,
            noise_method="flow_sde",
            noise_level=float(self.rl_cfg.noise_level),
            timesteps=times,
        )

    def _context(
        self, replay: dict[str, torch.Tensor], seeds: list[int]
    ) -> bridge.WAMContext:
        context = bridge.prepare_context(self.omni, self.native_batch(replay), seeds)
        limit = int(self.model_cfg.get("max_prompt_length", 1024))
        if any(len(tokens) > limit for tokens in context.text_tokens):
            raise ValueError(f"WAM prompt exceeds max_prompt_length={limit} tokens.")
        return context

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        compute_values: bool = True,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Use the PPO time grid; evaluation omits the stochastic action step."""
        del kwargs
        # Density recomputation must use the same deterministic denoiser mode.
        self.omni.eval()
        replay = self.replay_observation(env_obs)
        batch_size = replay["observation/image"].shape[0]
        if mode != "train":
            compute_values = False
        seeds = torch.randint(0, 2**31, (batch_size,)).tolist()
        context = self._context(replay, seeds)
        if self.action_chunk > context.action_shape[0]:
            raise ValueError(
                "Executed action chunk exceeds the WAM generation horizon."
            )
        times = rl_sampler.get_timesteps(self.num_steps, self.device)
        selected = random.randrange(self.num_steps) if mode == "train" else -1
        state = bridge.enforce_condition(context, context.state)
        score_mask = self._score_mask(context)
        values = []
        old_logprob = None
        for index in range(self.num_steps):
            velocity, features = bridge.predict_velocity(
                self.omni, context, state, times[index]
            )
            if compute_values:
                values.append(self._value(features))
            next_state = state + (times[index + 1] - times[index]) * velocity
            if index == selected:
                actions_pre = bridge.action_latents(context, state)
                action_velocity = bridge.action_latents(context, velocity)
                indices = torch.full(
                    (batch_size,), index, device=state.device, dtype=torch.long
                )
                mean, std = self._sde_distribution(
                    actions_pre, action_velocity, indices, times
                )
                sample = mean + std * torch.randn_like(mean)
                native_next = sample
                if self.sde_action_space == "axisangle7":
                    native_next = libero_sde.from_sde_action(
                        sample, actions_pre, *self._sde_rotation_affines(actions_pre)
                    )
                next_state[:, context.action_offset :] = native_next.reshape(
                    batch_size, -1
                )
                next_state = bridge.enforce_condition(context, next_state)
                # Retain the actual Gaussian draw, including unwrapped rotation.
                # A rot6d round trip can map distinct 7D samples to the same pose.
                actions_next = (
                    sample
                    if self.sde_action_space == "axisangle7"
                    else bridge.action_latents(context, next_state)
                )
                old_logprob = rl_sampler.gaussian_logprob(
                    actions_next, mean, std, mask=score_mask
                )
                replay["wam_state"] = state.clone()
                replay["wam_action_next"] = actions_next.clone()
                replay["denoise_inds"] = indices
            state = bridge.enforce_condition(context, next_state)
        native_actions = bridge.action_latents(context, state)
        actions = self.decode_actions(native_actions)
        if not torch.isfinite(actions).all():
            raise ValueError("WAM generated nonfinite environment actions.")
        model_actions = native_actions
        if self.sde_action_space == "axisangle7":
            # Match Pi0's LIBERO output layout with WAM's normalized coordinates.
            model_actions = libero_sde.to_sde_action(
                native_actions, *self._sde_rotation_affines(native_actions)
            )
            model_actions = F.pad(model_actions, (0, 32 - model_actions.shape[-1]))
        replay["action"] = actions.reshape(batch_size, -1).clone()
        replay["model_action"] = model_actions.reshape(batch_size, -1).clone()
        return actions, {
            "prev_logprobs": None
            if old_logprob is None
            else old_logprob[:, : self.action_chunk, : self.score_dim].contiguous(),
            "prev_values": torch.stack(values, dim=1).mean(dim=1, keepdim=True)
            if values
            else torch.zeros(batch_size, 1, device=self.device),
            "forward_inputs": replay,
            "model_actions": model_actions,
        }

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        compute_values: bool = True,
        *,
        return_sde_params: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Re-evaluate the cached state/output without resampling the WAM path."""
        del kwargs
        self.omni.eval()
        state = forward_inputs["wam_state"].detach().float()
        action_next = forward_inputs["wam_action_next"].detach().float()
        indices = forward_inputs["denoise_inds"].long()
        context = self._context(forward_inputs, [0] * state.shape[0])
        times = rl_sampler.get_timesteps(self.num_steps, state.device)
        velocity, features = bridge.predict_velocity(
            self.omni, context, state, times[indices]
        )
        mean, std = self._sde_distribution(
            bridge.action_latents(context, state),
            bridge.action_latents(context, velocity),
            indices,
            times,
        )
        if action_next.shape != mean.shape:
            raise ValueError(
                f"Stored WAM SDE draw has shape {tuple(action_next.shape)}, but "
                f"{self.sde_action_space} replay expects {tuple(mean.shape)}."
            )
        score_mask = self._score_mask(context)
        logprobs = rl_sampler.gaussian_logprob(action_next, mean, std, mask=score_mask)
        scored_actions = (
            slice(None),
            slice(self.action_chunk),
            slice(self.score_dim),
        )
        output = {
            "logprobs": logprobs[scored_actions].contiguous(),
            "values": self._value(features)
            if compute_values
            else torch.zeros(state.shape[0], device=state.device),
            "entropy": torch.zeros(state.shape[0], 1, device=state.device),
        }
        if return_sde_params:
            output.update(
                sde_mean=mean[scored_actions],
                sde_std=std[scored_actions],
                sde_mask=score_mask[scored_actions],
            )
        return output


def _read_ppo_checkpoint(checkpoint_path: str) -> dict[str, torch.Tensor]:
    state = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    return {
        key: value
        for key, value in state.items()
        if not key.startswith("omni.net_ema.")
    }


def _load_base_state(
    model: Cosmos3Policy, state: dict[str, torch.Tensor], checkpoint_path: str
) -> None:
    result = model.load_state_dict(state, strict=False)
    missing = [key for key in result.missing_keys if not key.startswith("value_head.")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"WAM checkpoint mismatch: missing={missing}, unexpected={result.unexpected_keys}."
        )
    logger.info(
        "Loaded WAM checkpoint %s; initialized value parameters=%d",
        checkpoint_path,
        len(result.missing_keys),
    )


def load_ppo_checkpoint(model: Cosmos3Policy, checkpoint_path: str) -> None:
    """Warm-start WAM from SFT or PPO weights, allowing only a new value head."""
    _load_base_state(model, _read_ppo_checkpoint(checkpoint_path), checkpoint_path)


def prepare_moe_gen_lora(
    model: Cosmos3Policy, rank: int, checkpoint_path: str | None = None
) -> None:
    """Initialize generation-only LoRA from base weights or a full LoRA PPO checkpoint."""
    from peft import LoraConfig, inject_adapter_in_model

    from rlinf.models.embodiment.cosmos3.sampling.scoring import align_lora_projection

    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError(f"Expected a positive integer LoRA rank, got {rank!r}")

    # Plain SFT weights use .weight; adapter checkpoints use .base_layer.weight.
    state = _read_ppo_checkpoint(checkpoint_path) if checkpoint_path else None
    has_adapters = state is not None and any(
        ".lora_A." in key or ".lora_B." in key for key in state
    )
    if state is not None and not has_adapters:
        _load_base_state(model, state, checkpoint_path)
        del state

    projections = {
        "self_attn.q_proj_moe_gen",
        "self_attn.k_proj_moe_gen",
        "self_attn.v_proj_moe_gen",
        "self_attn.o_proj_moe_gen",
        "mlp_moe_gen.up_proj",
        "mlp_moe_gen.down_proj",
    }
    layers = model.omni.net.language_model.model.layers
    targets = []
    for index, layer in enumerate(layers):
        selected = {}
        for name, module in layer.named_modules():
            path = name.replace("_checkpoint_wrapped_module.", "")
            if path in projections and isinstance(module, torch.nn.Linear):
                selected[path] = f"{index}.{name}"
        missing = projections.difference(selected)
        if missing:
            raise ValueError(
                f"WAM generation layer {index} lacks projections: {sorted(missing)}"
            )
        targets.extend(selected.values())
    if not targets:
        raise ValueError("Expected at least one WAM generation layer for LoRA")

    model.requires_grad_(False)
    config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=targets,
        init_lora_weights="gaussian",
    )
    # Adapter initialization must leave the rollout noise generators at the same state.
    cuda_devices = {param.device for param in layers.parameters() if param.is_cuda}
    with torch.random.fork_rng(devices=cuda_devices):
        inject_adapter_in_model(config, layers)
    for name in targets:
        align_lora_projection(layers.get_submodule(name))
    model.value_head.requires_grad_(True)
    # Match the role's parameter precision: FP32 actor masters, BF16 rollout weights.
    dtype = next(model.value_head.parameters()).dtype
    for param in layers.parameters():
        if param.requires_grad and param.dtype != dtype:
            param.data = param.data.to(dtype=dtype)
    if has_adapters:
        model.load_state_dict(state, strict=True)
    logger.info(
        "WAM generation LoRA: rank=%d, projections=%d, adapter parameters=%d",
        rank,
        len(targets),
        sum(p.numel() for p in layers.parameters() if p.requires_grad),
    )

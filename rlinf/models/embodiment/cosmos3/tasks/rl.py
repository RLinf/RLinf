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
from collections.abc import Callable
from functools import partial
from types import MethodType
from typing import Any, Literal

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.cosmos3.cosmos3_policy import Cosmos3Policy
from rlinf.models.embodiment.cosmos3.env_io import Cosmos3EnvIO
from rlinf.models.embodiment.cosmos3.sampling import rl_sampler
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

    def _score_mask(self, context: rl_sampler.WAMContext) -> torch.Tensor:
        mask = rl_sampler.action_latents(context, context.free_mask)
        rotation = mask[..., 3:9].all(dim=-1, keepdim=True).expand(*mask.shape[:-1], 3)
        return torch.cat((mask[..., :3], rotation, mask[..., 9:10]), dim=-1)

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
        # Rectified flow uses x_t = (1-t)*x_clean + t*eps. The SFT
        # network predicts velocity in rot6d, so convert its implied clean
        # endpoint, not the velocity itself, into the seven policy coordinates.
        t = times[indices].reshape(-1, 1, 1)
        affines = self._sde_rotation_affines(actions)
        state7 = rl_sampler.to_sde_action(actions, *affines)
        clean7 = rl_sampler.to_sde_action(actions - t * velocity, *affines)
        angular_velocity = (state7[..., 3:6] - clean7[..., 3:6]) / t
        velocity = torch.cat(
            (velocity[..., :3], angular_velocity, velocity[..., 9:10]), dim=-1
        )
        actions = state7
        return rl_sampler.sample_mean_var(
            actions,
            velocity,
            indices,
            noise_level=float(self.rl_cfg.noise_level),
            timesteps=times,
        )

    def _context(
        self, replay: dict[str, torch.Tensor], seeds: list[int]
    ) -> rl_sampler.WAMContext:
        return rl_sampler.prepare_context(self.omni, self.native_batch(replay), seeds)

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
        times = rl_sampler.get_timesteps(self.num_steps, self.device)
        selected = random.randrange(self.num_steps) if mode == "train" else -1
        state = rl_sampler.enforce_condition(context, context.state)
        score_mask = self._score_mask(context)
        values = []
        old_logprob = None
        for index in range(self.num_steps):
            velocity, features = rl_sampler.predict_velocity(
                self.omni, context, state, times[index]
            )
            if compute_values:
                values.append(self._value(features))
            next_state = state + (times[index + 1] - times[index]) * velocity
            if index == selected:
                actions_pre = rl_sampler.action_latents(context, state)
                action_velocity = rl_sampler.action_latents(context, velocity)
                indices = torch.full(
                    (batch_size,), index, device=state.device, dtype=torch.long
                )
                mean, std = self._sde_distribution(
                    actions_pre, action_velocity, indices, times
                )
                sample = mean + std * torch.randn_like(mean)
                native_next = rl_sampler.from_sde_action(
                    sample, actions_pre, *self._sde_rotation_affines(actions_pre)
                )
                next_state[:, context.action_offset :] = native_next.reshape(
                    batch_size, -1
                )
                # Keep the Gaussian draw before the many-to-one rot6d conversion.
                old_logprob = rl_sampler.gaussian_logprob(
                    sample, mean, std, mask=score_mask
                )
                replay["wam_state"] = state
                replay["wam_action_next"] = sample
                replay["denoise_inds"] = indices
            state = rl_sampler.enforce_condition(context, next_state)
        native_actions = rl_sampler.action_latents(context, state)
        actions = self.decode_actions(native_actions)
        replay["action"] = actions.reshape(batch_size, -1)
        return actions, {
            "prev_logprobs": None
            if old_logprob is None
            else old_logprob[:, : self.action_chunk].contiguous(),
            "prev_values": torch.stack(values, dim=1).mean(dim=1, keepdim=True)
            if values
            else torch.zeros(batch_size, 1, device=self.device),
            "forward_inputs": replay,
        }

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        compute_values: bool = True,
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
        velocity, features = rl_sampler.predict_velocity(
            self.omni, context, state, times[indices]
        )
        mean, std = self._sde_distribution(
            rl_sampler.action_latents(context, state),
            rl_sampler.action_latents(context, velocity),
            indices,
            times,
        )
        score_mask = self._score_mask(context)
        logprobs = rl_sampler.gaussian_logprob(action_next, mean, std, mask=score_mask)
        return {
            "logprobs": logprobs[:, : self.action_chunk].contiguous(),
            "values": self._value(features)
            if compute_values
            else torch.zeros(state.shape[0], device=state.device),
            "entropy": torch.zeros(state.shape[0], 1, device=state.device),
        }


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


def prepare_moe_gen_lora(
    model: Cosmos3Policy, rank: int, checkpoint_path: str | None = None
) -> None:
    """Initialize generation-only LoRA from base weights or a full LoRA PPO checkpoint."""
    from peft import LoraConfig, inject_adapter_in_model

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
    targets = [
        f"{index}.{name}"
        for index, layer in enumerate(layers)
        for name, module in layer.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.replace("_checkpoint_wrapped_module.", "") in projections
    ]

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


# A LIBERO rollout projects 16 samples of 16 noisy action frames per call.
# Fix only the output projection's matrix geometry across both policy roles.
_ACTION_PROJECTION_ROWS = 256


def _lora_linear_forward(layer: torch.nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.dtype == layer.weight.dtype
        and x.shape[-1] == layer.in_features
        and x.numel()
    ):
        from rlinf.models.embodiment.cosmos3.modules.lora import FixedLoRAMatmul

        return FixedLoRAMatmul.apply(x, layer.weight)
    return F.linear(x, layer.weight)


def align_lora_projection(projection: torch.nn.Module) -> None:
    """Keep the PEFT parameters and hooks; fix only the two adapter GEMMs."""
    for layer in (projection.lora_A["default"], projection.lora_B["default"]):
        layer.forward = MethodType(_lora_linear_forward, layer)


def _embed_timesteps(
    native: Callable,
    timesteps: torch.Tensor,
    packed_seq: Any,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    if packed_seq.uses_single_timestep or timesteps.numel() == 0:
        return native(timesteps, packed_seq, target_dtype)

    # Match the rollout's one-row MLP even when replay mixes denoising steps.
    # Embeddings must be computed with the current parameters on each forward.
    steps, inverse = torch.unique(timesteps, return_inverse=True)
    embeddings = torch.cat(
        [native(step.reshape(1), packed_seq, target_dtype) for step in steps]
    )
    return embeddings.index_select(0, inverse)


def _project_actions(
    native: Callable,
    x: torch.Tensor,
    domain_id: torch.Tensor | None = None,
    *,
    type_id: torch.Tensor | None = None,
) -> torch.Tensor:
    # Shared-weight Cosmos projectors call their otherwise identical ID argument type_id.
    domain_id = domain_id if domain_id is not None else type_id
    if x.ndim != 2 or x.shape[0] == 0 or domain_id is None:
        return native(x, domain_id)

    n = x.shape[0]
    domain_id = domain_id.reshape(-1)
    if domain_id.numel() != n:
        if domain_id.numel() == 0 or n % domain_id.numel():
            return native(x, domain_id)
        domain_id = domain_id.repeat_interleave(n // domain_id.numel())
    if n == _ACTION_PROJECTION_ROWS:
        return native(x, domain_id)

    outputs = []
    for start in range(0, n, _ACTION_PROJECTION_ROWS):
        rows = x[start : start + _ACTION_PROJECTION_ROWS]
        domains = domain_id[start : start + _ACTION_PROJECTION_ROWS]
        count = rows.shape[0]
        pad = _ACTION_PROJECTION_ROWS - count
        if pad:
            rows = F.pad(rows, (0, 0, 0, pad))
            domains = torch.cat((domains, domains[-1:].expand(pad)))
        outputs.append(native(rows, domains)[:count])
    return torch.cat(outputs)


def align_ppo_scoring(net: torch.nn.Module) -> None:
    """Install PPO-specific forwards on a newly built Cosmos network before FSDP."""
    # Keep native modules and their parameters in place for hooks and checkpoints.
    net._embed_packed_timesteps = partial(_embed_timesteps, net._embed_packed_timesteps)
    net.llm2action.forward = partial(_project_actions, net.llm2action.forward)

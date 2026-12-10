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
        self.logprob_action_dim = int(model_cfg.logprob_action_dim)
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

    def _action_step(self, context, state, velocity, indices, sample=None):
        """Draw or replay a stochastic action and score its executed prefix."""
        times = context.timesteps
        mean, std = rl_sampler.sample_mean_var(
            context.actions(state),
            context.actions(velocity),
            times[indices],
            times[indices + 1],
            float(self.rl_cfg.noise_level),
        )
        if sample is None:
            sample = mean + std * torch.randn_like(mean)
        chunk, dim = self.action_chunk, self.logprob_action_dim
        logprobs = rl_sampler.gaussian_logprob(
            sample[:, :chunk, :dim],
            mean[:, :chunk, :dim],
            std[:, :chunk, :dim],
            mask=context.actions(context.free_mask)[:, :chunk, :dim],
        )
        return sample, logprobs.contiguous()

    def _context(
        self, replay: dict[str, torch.Tensor], seeds: list[int]
    ) -> rl_sampler.WAMContext:
        # Rollout and replay must evaluate the same deterministic denoiser.
        self.omni.eval()
        return rl_sampler.prepare_context(
            self.omni, self.native_batch(replay), seeds, self.num_steps
        )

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
        replay = self.replay_observation(env_obs)
        batch_size = replay["observation/image"].shape[0]
        if mode != "train":
            compute_values = False
        seeds = torch.randint(0, 2**31, (batch_size,)).tolist()
        context = self._context(replay, seeds)
        times = context.timesteps
        selected = random.randrange(self.num_steps) if mode == "train" else -1
        state = rl_sampler.enforce_condition(context, context.state)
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
                indices = torch.full(
                    (batch_size,), index, device=state.device, dtype=torch.long
                )
                sample, old_logprob = self._action_step(
                    context, state, velocity, indices
                )
                context.actions(next_state).copy_(sample)
                replay["wam_state"] = state
                replay["wam_action_next"] = sample[
                    ..., : self.logprob_action_dim
                ].contiguous()
                replay["denoise_inds"] = indices
            state = rl_sampler.enforce_condition(context, next_state)
        actions = self.decode_actions(context.actions(state))
        replay["action"] = actions.reshape(batch_size, -1)
        return actions, {
            "prev_logprobs": old_logprob,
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
        state = forward_inputs["wam_state"].detach().float()
        action_next = forward_inputs["wam_action_next"].detach().float()
        indices = forward_inputs["denoise_inds"].long()
        context = self._context(forward_inputs, [0] * state.shape[0])
        velocity, features = rl_sampler.predict_velocity(
            self.omni, context, state, context.timesteps[indices]
        )
        _, logprobs = self._action_step(
            context,
            state,
            velocity,
            indices,
            sample=action_next,
        )
        return {
            "logprobs": logprobs,
            "values": self._value(features)
            if compute_values
            else torch.zeros(state.shape[0], device=state.device),
            "entropy": torch.zeros(state.shape[0], 1, device=state.device),
        }


def _adapt_sft_weights(projection_weights, model, state_dict, prefix, *_):
    """Load plain SFT projections into PEFT base layers and keep fresh PPO weights."""
    for key in tuple(state_dict):
        if key.startswith(prefix + "omni.net_ema."):
            del state_dict[key]

    if not any(key.endswith(projection_weights) for key in state_dict):
        return
    if any(".base_layer." in key or ".lora_" in key for key in state_dict):
        return

    for key, value in model.state_dict(prefix=prefix).items():
        if ".base_layer." in key:
            plain_key = key.replace(".base_layer.", ".")
            if plain_key in state_dict:
                state_dict[key] = state_dict.pop(plain_key)
        elif (
            ".lora_A." in key
            or ".lora_B." in key
            or key.startswith(prefix + "value_head.")
        ):
            state_dict.setdefault(key, value)


def prepare_moe_gen_lora(model: Cosmos3Policy, rank: int) -> None:
    """Initialize generation-only LoRA for Cosmos3 PPO."""
    from peft import LoraConfig, inject_adapter_in_model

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
    projection_weights = tuple(f".{name}.weight" for name in projections)
    model.register_load_state_dict_pre_hook(
        partial(_adapt_sft_weights, projection_weights)
    )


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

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
from collections.abc import Callable, Iterator
from functools import partial
from typing import Any, Literal

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.distributed.fsdp._common_utils import clean_tensor_name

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
        self._action_normalizer = None
        self.value_head = ValueHead(
            input_dim=int(model.net.hidden_size),
            hidden_sizes=list(self.rl_cfg.get("value_hidden_dims", [512, 256, 128])),
            output_dim=1,
            activation="relu",
            bias_last=True,
        ).float()

    def named_parameters(
        self, *args, **kwargs
    ) -> Iterator[tuple[str, torch.nn.Parameter]]:
        """Match the names exported by Cosmos checkpoint wrappers in state_dict."""
        for name, param in super().named_parameters(*args, **kwargs):
            yield clean_tensor_name(name), param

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
        chunk, dim = self.action_chunk, self._native_action_dim
        logprobs = rl_sampler.gaussian_logprob(
            sample[:, :chunk, :dim],
            mean[:, :chunk, :dim],
            std[:, :chunk, :dim],
            mask=context.actions(context.free_mask)[:, :chunk, :dim],
        )
        # Chunk PPO sums all coordinates. Pair the two Rot6D columns to keep
        # seven slots per step without changing the sampled transition.
        position, first, second, gripper = logprobs.split((3, 3, 3, 1), dim=-1)
        return sample, torch.cat((position, first + second, gripper), dim=-1)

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
        replay = self.preprocess_observation(env_obs)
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
                    ..., : self._native_action_dim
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


# A LIBERO rollout projects 16 samples of 16 noisy action frames per call.
# Fix only the output projection's matrix geometry across both policy roles.
_ACTION_PROJECTION_ROWS = 256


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

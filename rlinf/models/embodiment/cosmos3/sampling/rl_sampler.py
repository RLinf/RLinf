# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""WAM conditioning and Flow-SDE sampling for Cosmos3 PPO."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch


def sample_mean_var(
    actions: torch.Tensor,
    velocity: torch.Tensor,
    t: torch.Tensor,
    next_t: torch.Tensor,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the Flow-SDE transition in native WAM action coordinates."""
    t = t.reshape(-1, 1, 1)
    next_t = next_t.reshape(-1, 1, 1)
    delta = t - next_t
    noise_prediction = actions + (1 - t) * velocity
    safe_t = torch.where(t == 1, next_t, t)
    sigma_squared = noise_level**2 * (t / (1 - safe_t))
    mean = actions + (next_t - t) * velocity
    mean = mean - (sigma_squared * delta / (2 * t)) * noise_prediction
    std = torch.sqrt(sigma_squared * delta).expand_as(actions)
    return mean, std


def gaussian_logprob(
    sample: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    *,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Score each active native action coordinate."""
    safe_sigma = torch.where(mask, sigma, torch.ones_like(sigma))
    residual = torch.where(mask, sample - mu, torch.zeros_like(sample))
    score = (
        -torch.log(safe_sigma)
        - 0.5 * math.log(2 * math.pi)
        - 0.5 * (residual / safe_sigma) ** 2
    )
    return torch.where(mask, score, torch.zeros_like(score))


@dataclass
class WAMContext:
    """Frozen conditioning and tensor layout for one uniform WAM batch."""

    sequence_plans: list[Any]
    clean: Any
    text_tokens: list[list[int]]
    state: torch.Tensor
    reference: torch.Tensor
    condition_mask: torch.Tensor
    free_mask: torch.Tensor
    vision_counts: tuple[int, ...]
    action_shape: torch.Size
    action_offset: int
    timesteps: torch.Tensor

    def actions(self, state: torch.Tensor) -> torch.Tensor:
        """Return the native action view of a joint WAM tensor."""
        return state[:, self.action_offset :].reshape(
            state.shape[0], *self.action_shape
        )


@torch.no_grad()
def prepare_context(
    omni: torch.nn.Module, batch: dict[str, Any], seeds: list[int], num_steps: int
) -> WAMContext:
    """Encode fixed observations using the native Cosmos inference preparation.

    The returned layout is ``[vision | action]`` for each sample. Only uniform
    batches without sound or LiDAR are accepted by the WAM policy interface.
    """
    (
        plans,
        clean,
        text_tokens,
        _unconditional_tokens,
        initial,
        reference,
        condition,
        _,
    ) = omni._prepare_inference_data(batch, seeds, False)
    batch_size = len(initial)
    action_shape = clean.x0_tokens_action[0].shape
    counts = tuple(clean.num_vision_items_per_sample or [1] * batch_size)
    # LIBERO uses the same vision/action layout for every sample.
    action_offset = initial[0].numel() - clean.x0_tokens_action[0].numel()
    state = torch.stack(initial).float()
    reference_tensor = torch.stack(reference).to(state)
    condition_tensor = torch.stack(condition).to(state)
    free_mask = ~condition_tensor.bool()
    for i in range(batch_size):
        active = free_mask[i, action_offset:].view(action_shape)
        if clean.raw_action_dim is not None and clean.raw_action_dim[i] is not None:
            raw_dim = int(clean.raw_action_dim[i])
            active[:, raw_dim:] = False
        valid_masks = getattr(clean, "action_valid_mask", None)
        if valid_masks is not None and valid_masks[i] is not None:
            valid = valid_masks[i].to(device=state.device, dtype=torch.bool).reshape(-1)
            active[:, : valid.numel()] &= valid
    return WAMContext(
        sequence_plans=plans,
        clean=clean,
        text_tokens=text_tokens,
        state=state,
        reference=reference_tensor,
        condition_mask=condition_tensor,
        free_mask=free_mask,
        vision_counts=counts,
        action_shape=action_shape,
        action_offset=action_offset,
        timesteps=torch.linspace(1.0, 0.0, num_steps + 1, device=state.device),
    )


def enforce_condition(context: WAMContext, state: torch.Tensor) -> torch.Tensor:
    """Keep observed latents fixed and invalid action coordinates equal to zero."""
    result = state * context.free_mask.to(state.dtype)
    return result + context.condition_mask.to(state.dtype) * context.reference.to(state)


def predict_velocity(
    omni: torch.nn.Module,
    context: WAMContext,
    state: torch.Tensor,
    timestep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict joint velocity and pooled action hidden states without sampling.

    ``timestep`` uses normalized Cosmos time: one is noise and zero is data.
    The cached ``state`` is consumed unchanged, including observed vision
    latents, so actor replay evaluates the rollout's exact internal state.
    """
    batch_size = state.shape[0]
    times = timestep.to(device=state.device, dtype=torch.float32).reshape(-1)
    times = times.expand(batch_size)
    vision = []
    vision_layout = iter(context.clean.x0_tokens_vision)
    for row, count in zip(state, context.vision_counts):
        offset = 0
        for _ in range(count):
            item = next(vision_layout)
            end = offset + item.numel()
            vision.append(row[offset:end].reshape_as(item))
            offset = end
    actions = list(context.actions(state).unbind())
    clean = replace(context.clean, x0_tokens_vision=vision, x0_tokens_action=actions)
    train_steps = float(omni.config.rectified_flow_inference_config.num_train_timesteps)
    packed = omni._pack_input_sequence(
        context.sequence_plans,
        context.text_tokens,
        clean,
        (times * train_steps).cpu(),
        include_end_of_generation_token=omni._derive_include_end_of_generation_token(),
        skip_text_tokens=False,
    )
    # Match the native inference boundary: packing owns metadata, while noisy
    # token values are explicitly cast to the denoiser's configured precision.
    packed.vision.tokens = [x.to(**omni.tensor_kwargs) for x in vision]
    packed.action.tokens = [x.to(**omni.tensor_kwargs) for x in actions]
    packed.action.domain_id = context.clean.action_domain_id
    packed.to_cuda()
    output = omni.net(
        packed_seq=packed,
        memory=None,
        video_temporal_causal=None,
        correct_cp_gradients=omni.config.correct_cp_gradients,
    )
    # Packed vision items follow sample order and occupy the same width per sample.
    vision_velocity = torch.cat([v.reshape(-1) for v in output["preds_vision"]])
    action_velocity = torch.cat([v.reshape(-1) for v in output["preds_action"]])
    velocity = (
        torch.cat(
            (
                vision_velocity.reshape(batch_size, -1),
                action_velocity.reshape(batch_size, -1),
            ),
            dim=1,
        ).float()
        * context.free_mask
    )

    hidden = output["last_hidden_state"][packed.action.mse_loss_indexes]
    counts = [len(indexes) for indexes in packed.action.noisy_frame_indexes]
    features = torch.stack([part.mean(dim=0) for part in hidden.split(counts)])
    return velocity, features

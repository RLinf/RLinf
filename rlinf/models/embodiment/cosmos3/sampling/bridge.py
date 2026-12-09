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

"""Differentiable joint vision/action forwards for Cosmos WAM policies."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch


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
    vision_shapes: tuple[torch.Size, ...]
    action_shape: torch.Size
    action_offset: int


@torch.no_grad()
def prepare_context(
    omni: torch.nn.Module, batch: dict[str, Any], seeds: list[int]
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
    vision_shapes = tuple(x.shape for x in clean.x0_tokens_vision)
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
        vision_shapes=vision_shapes,
        action_shape=action_shape,
        action_offset=action_offset,
    )


def enforce_condition(context: WAMContext, state: torch.Tensor) -> torch.Tensor:
    """Keep observed latents fixed and invalid action coordinates equal to zero."""
    result = state * context.free_mask.to(state.dtype)
    return result + context.condition_mask.to(state.dtype) * context.reference.to(state)


def action_latents(context: WAMContext, state: torch.Tensor) -> torch.Tensor:
    """Return the padded normalized action portion of a flat WAM state."""
    return state[:, context.action_offset :].reshape(
        state.shape[0], *context.action_shape
    )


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
    actions = []
    vision_index = 0
    for i, count in enumerate(context.vision_counts):
        offset = 0
        for _ in range(count):
            shape = context.vision_shapes[vision_index]
            size = context.clean.x0_tokens_vision[vision_index].numel()
            vision.append(state[i, offset : offset + size].reshape(shape))
            offset += size
            vision_index += 1
        actions.append(state[i, offset:].reshape(context.action_shape))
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
    flat_velocity = []
    vision_index = 0
    for i, count in enumerate(context.vision_counts):
        parts = [
            output["preds_vision"][j].reshape(-1)
            for j in range(vision_index, vision_index + count)
        ]
        parts.append(output["preds_action"][i].reshape(-1))
        flat_velocity.append(torch.cat(parts))
        vision_index += count
    velocity = torch.stack(flat_velocity).float() * context.free_mask.to(state.dtype)

    hidden = output["last_hidden_state"][packed.action.mse_loss_indexes]
    counts = [len(indexes) for indexes in packed.action.noisy_frame_indexes]
    features = torch.stack([part.mean(dim=0) for part in hidden.split(counts)])
    return velocity, features

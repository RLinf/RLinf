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

"""WAM conditioning, LIBERO action transforms and Flow-SDE sampling for Cosmos3 PPO."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F


def get_timesteps(num_steps: int, device: torch.device) -> torch.Tensor:
    """Return the Cosmos denoising grid from noise to data."""
    return torch.linspace(1.0, 0.0, num_steps + 1, device=device)


def sample_mean_var(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    idx: torch.Tensor,
    *,
    noise_level: float,
    timesteps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Flow-SDE mean and standard deviation for each replay step."""
    t = timesteps[idx].reshape(-1, 1, 1)
    next_t = timesteps[idx + 1].reshape(-1, 1, 1)
    delta = t - next_t
    noise_prediction = x_t + (1 - t) * v_t
    safe_t = torch.where(t == 1, next_t, t)
    sigma_squared = noise_level**2 * (t / (1 - safe_t))
    mean = x_t + (next_t - t) * v_t
    mean = mean - (sigma_squared * delta / (2 * t)) * noise_prediction
    std = torch.sqrt(sigma_squared * delta).expand_as(x_t)
    return mean, std


def gaussian_logprob(
    sample: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    *,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Score the active coordinates of the sampled LIBERO action."""
    safe_sigma = torch.where(mask, sigma, torch.ones_like(sigma))
    residual = torch.where(mask, sample - mu, torch.zeros_like(sample))
    score = (
        -torch.log(safe_sigma)
        - 0.5 * math.log(2 * math.pi)
        - 0.5 * (residual / safe_sigma) ** 2
    )
    return torch.where(mask, score, torch.zeros_like(score))


def _rotation_matrix(columns: torch.Tensor) -> torch.Tensor:
    """Project two column vectors to the nearest right-handed rotation."""
    a, b = columns.split(3, dim=-1)
    eps = torch.finfo(columns.dtype).eps
    norm_a = torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    norm_b = torch.linalg.vector_norm(b, dim=-1, keepdim=True)
    normal = torch.linalg.cross(a, b)
    norm_normal = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)

    # The polar factor is nonunique for collinear columns. Choose a stable
    # normal perpendicular to the longer column. All-zero input picks identity.
    primary = torch.where(norm_a >= norm_b, a, b)
    eye = torch.eye(3, dtype=columns.dtype, device=columns.device)
    primary = torch.where(torch.maximum(norm_a, norm_b) > eps, primary, eye[0])
    primary = F.normalize(primary, dim=-1, eps=eps)
    auxiliary = eye[primary.abs().argmin(dim=-1)]
    fallback = torch.linalg.cross(primary, auxiliary)
    normal = torch.where(
        norm_normal > eps * (norm_a * norm_b).clamp_min(1), normal, fallback
    )
    n = F.normalize(normal, dim=-1, eps=eps)

    # At full rank n is the oriented plane normal. Under e1 = n x e0,
    # maximizing e0·a + e1·b selects e0 parallel to a + b x n. This gives
    # the same rotation as the native polar projection of [a,b,a x b].
    first = a + torch.linalg.cross(b, n)
    first = torch.where(
        torch.linalg.vector_norm(first, dim=-1, keepdim=True) > eps, first, primary
    )
    e0 = F.normalize(first, dim=-1, eps=eps)
    e1 = torch.linalg.cross(n, e0)
    return torch.stack((e0, e1, n), dim=-1)


def _rotation_vector(matrix: torch.Tensor) -> torch.Tensor:
    """Return the principal axis-angle vector through a well-conditioned quaternion."""
    row0, row1, row2 = matrix.unbind(-2)
    r00, r01, r02 = row0.unbind(-1)
    r10, r11, r12 = row1.unbind(-1)
    r20, r21, r22 = row2.unbind(-1)
    # Each row is 4*q_component*(w,x,y,z). The largest diagonal selects
    # a nonzero row even at identity or a half turn, without an SVD backward.
    rows = torch.stack(
        (
            torch.stack((1 + r00 + r11 + r22, r21 - r12, r02 - r20, r10 - r01), -1),
            torch.stack((r21 - r12, 1 + r00 - r11 - r22, r01 + r10, r02 + r20), -1),
            torch.stack((r02 - r20, r01 + r10, 1 - r00 + r11 - r22, r12 + r21), -1),
            torch.stack((r10 - r01, r02 + r20, r12 + r21, 1 - r00 - r11 + r22), -1),
        ),
        dim=-2,
    )
    index = rows.diagonal(dim1=-2, dim2=-1).argmax(-1)
    select = index[..., None, None].expand(*index.shape, 1, 4)
    quat = F.normalize(rows.gather(-2, select).squeeze(-2), dim=-1)
    quat = torch.where(quat[..., :1] < 0, -quat, quat)
    vector = quat[..., 1:]
    half_angle = torch.atan2(
        torch.linalg.vector_norm(vector, dim=-1, keepdim=True), quat[..., :1]
    )
    return 2 * vector / torch.sinc(half_angle / math.pi)


def _rotation_columns(vector: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula for the first two columns, including zero rotation."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(
        *vector.shape[:-1], 3, 3
    )
    angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True).unsqueeze(-1)
    eye = torch.eye(3, dtype=vector.dtype, device=vector.device)
    # Use the outer product identity for K^2 to avoid reduced-precision GEMM.
    skew_sq = vector.unsqueeze(-1) * vector.unsqueeze(-2) - angle.square() * eye
    matrix = (
        eye
        + torch.sinc(angle / math.pi) * skew
        + 0.5 * torch.sinc(angle / (2 * math.pi)).square() * skew_sq
    )
    return matrix[..., :, :2].transpose(-1, -2).flatten(-2)


def to_sde_action(
    action, rotation_offset, rotation_scale, axisangle_offset, axisangle_scale
):
    """Map normalized WAM [xyz,rot6d,gripper,pad] to normalized [xyz,rotvec,gripper]."""
    raw = action[..., 3:9] * rotation_scale.to(action) + rotation_offset.to(action)
    vector = _rotation_vector(_rotation_matrix(raw))
    rotation = (vector - axisangle_offset.to(action)) / axisangle_scale.to(action)
    return torch.cat((action[..., :3], rotation, action[..., 9:10]), dim=-1)


def from_sde_action(
    sample, template, rotation_offset, rotation_scale, axisangle_offset, axisangle_scale
):
    """Lift a normalized 7D sample to the network latent, with zero padding."""
    vector = sample[..., 3:6] * axisangle_scale.to(sample) + axisangle_offset.to(sample)
    columns = _rotation_columns(vector)
    rotation = (columns - rotation_offset.to(sample)) / rotation_scale.to(sample)
    padding = sample.new_zeros((*sample.shape[:-1], template.shape[-1] - 10))
    return torch.cat((sample[..., :3], rotation, sample[..., 6:7], padding), dim=-1)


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

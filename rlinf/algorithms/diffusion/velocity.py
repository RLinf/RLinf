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

"""Shared velocity forward and replay helpers for diffusion RL algorithms."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

import torch

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.nested_dict_process import put_tensor_device, select_nested_rows

_CONDITION_INPUT_EXCLUDED_KEYS = frozenset(
    {
        "chains",
        "denoise_inds",
        "action",
        "model_action",
        "nft_x0",
        "nft_xcur",
        "nft_v",
        "nft_xnext",
        "nft_step_index",
        "nft_noise_level",
    }
)


def filter_velocity_condition_inputs(
    forward_inputs: Mapping[str, Any],
    indices: torch.Tensor | slice | None = None,
) -> dict[str, Any]:
    """Strip rollout and diffusion bookkeeping keys, keeping model condition inputs.

    Preserves model-specific condition tensors such as Cosmos3's
    ``nft_joint_x0`` and ``nft_joint_noise``.
    """
    inputs = {
        key: value
        for key, value in forward_inputs.items()
        if not key.startswith("art_") and key not in _CONDITION_INPUT_EXCLUDED_KEYS
    }
    return inputs if indices is None else select_nested_rows(inputs, indices)


def forward_velocity(
    model: torch.nn.Module,
    condition_inputs: Mapping[str, Any],
    x_t: torch.Tensor,
    timesteps: torch.Tensor,
    *,
    amp_context: Any = nullcontext(),
    env_name: str | None = None,
    **velocity_kwargs: Any,
) -> torch.Tensor:
    """Predict model velocities at ``(x_t, timesteps)`` under ``amp_context``."""
    call_kwargs: dict[str, Any] = {
        "forward_type": ForwardType.VELOCITY,
        "forward_inputs": (
            condition_inputs
            if isinstance(condition_inputs, dict)
            else dict(condition_inputs)
        ),
        "velocity_inputs": {"x_t": x_t, "timesteps": timesteps},
        "compute_values": False,
    }
    if env_name is not None:
        call_kwargs["env_name"] = env_name
    call_kwargs.update(velocity_kwargs)
    with amp_context:
        output = model(**call_kwargs)
    return output["v_theta"]


@torch.no_grad()
def replay_velocities(
    model: torch.nn.Module,
    condition_inputs: Mapping[str, Any],
    states: torch.Tensor,
    timesteps: torch.Tensor,
    *,
    micro_batch_size: int,
    device: torch.device | int | str,
    amp_context: Any = nullcontext(),
    env_name: str | None = None,
    **velocity_kwargs: Any,
) -> torch.Tensor:
    """Replay frozen velocities in micro-batches into one pre-allocated tensor.

    Supports both single-step inputs (``timesteps`` of shape ``[N]``) and
    multi-timestep trajectories (``timesteps`` of shape ``[N, T]``). Model-
    specific options pass through via ``**velocity_kwargs``.

    When ``model`` is FSDP-wrapped, every rank must execute the same number of
    micro-batches and timesteps to keep FSDP collectives aligned.
    """
    row_count = states.shape[0]
    multi_step = timesteps.ndim == 2
    filtered_inputs = filter_velocity_condition_inputs(condition_inputs)
    states_seq = states if multi_step else states.unsqueeze(1)
    timesteps_seq = timesteps if multi_step else timesteps.unsqueeze(1)
    timestep_count = timesteps_seq.shape[1]

    if row_count == 0 or timestep_count == 0:
        empty_shape = (
            (row_count, timestep_count, *states.shape[2:])
            if multi_step
            else (0, *states.shape[1:])
        )
        return states.new_empty(empty_shape)

    replayed: torch.Tensor | None = None
    for start in range(0, row_count, micro_batch_size):
        rows = slice(start, min(start + micro_batch_size, row_count))
        fi_slice = put_tensor_device(select_nested_rows(filtered_inputs, rows), device)
        for timestep_index in range(timestep_count):
            v_chunk = forward_velocity(
                model,
                fi_slice,
                states_seq[rows, timestep_index].to(device),
                timesteps_seq[rows, timestep_index].to(device),
                amp_context=amp_context,
                env_name=env_name,
                **velocity_kwargs,
            ).detach()
            if replayed is None:
                replayed = torch.empty(
                    (row_count, timestep_count, *v_chunk.shape[1:]),
                    dtype=v_chunk.dtype,
                    device=states.device,
                )
            replayed[rows, timestep_index].copy_(v_chunk)

    assert replayed is not None, "Expected at least one replayed velocity chunk."
    return replayed if multi_step else replayed.squeeze(1)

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

"""Numerically consistent Cosmos forwards for rollout and PPO replay."""

from collections.abc import Callable
from functools import partial
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F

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
        from .lora_matmul import FixedLoRAMatmul

        return FixedLoRAMatmul.apply(x, layer.weight)
    return F.linear(x, layer.weight)


def align_lora_projection(projection: torch.nn.Module) -> None:
    """Keep the PEFT parameters and hooks; fix only the two adapter GEMMs."""
    for layer in (projection.lora_A["default"], projection.lora_B["default"]):
        if layer.bias is not None:
            raise ValueError("WAM generation LoRA requires bias-free adapter matrices")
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

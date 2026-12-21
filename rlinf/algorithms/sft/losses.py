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

"""Built-in SFT loss functions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from omegaconf import DictConfig

from rlinf.algorithms.sft.registry import (
    SftLossOutput,
    SftStepContext,
    register_sft_loss,
)
from rlinf.models.embodiment.base_policy import ForwardType


def resolve_forward_mode(mode: str | ForwardType) -> str | ForwardType:
    """Resolve ``mode`` to a ``ForwardType`` member when known, else keep string."""
    if isinstance(mode, ForwardType):
        return mode
    normalized = mode.strip()
    for member in ForwardType:
        if member.value == normalized or member.name.lower() == normalized.lower():
            return member
    return normalized


@register_sft_loss("model_native")
def model_native_sft_loss(
    model: torch.nn.Module,
    batch: Any,
    ctx: SftStepContext,
    cfg: DictConfig,
) -> SftLossOutput:
    """Default SFT loss delegating forward and loss calculation to the model."""
    del cfg
    forward_mode = resolve_forward_mode(ctx.forward_mode)
    with ctx.amp_context:
        output = model(forward_type=forward_mode, data=batch)

    if isinstance(output, SftLossOutput):
        return output
    if isinstance(output, torch.Tensor):
        return SftLossOutput(
            loss=output, metrics={"loss": float(output.detach().item())}
        )
    if isinstance(output, Mapping):
        if "loss" not in output:
            raise KeyError(
                "Expected model output dict from 'model_native' SFT loss to "
                f"contain key 'loss', got keys {sorted(output.keys())}."
            )
        loss = output["loss"]
        step_metrics: dict[str, float] = {"loss": float(loss.detach().item())}
        for key, value in output.items():
            if key == "loss":
                continue
            if torch.is_tensor(value):
                if value.numel() == 1:
                    step_metrics[key] = float(value.detach().item())
            elif isinstance(value, (float, int)):
                step_metrics[key] = float(value)
        return SftLossOutput(loss=loss, metrics=step_metrics)

    raise TypeError(
        "Expected model output to be Tensor, Mapping, or SftLossOutput, "
        f"got {type(output).__name__}."
    )

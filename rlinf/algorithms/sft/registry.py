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

"""SFT loss interfaces and flat registry with co-located schema validation."""

from __future__ import annotations

import dataclasses
import difflib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from omegaconf import DictConfig

from rlinf.models.embodiment.base_policy import ForwardType

ReduceOpName = Literal["mean", "sum"]
ConfigValidator = Callable[[DictConfig], None]
SftLossFn = Callable[
    [torch.nn.Module, Any, "SftStepContext", DictConfig], "SftLossOutput"
]


@dataclass
class SftLossOutput:
    """Explicit return type for registered SFT loss functions."""

    loss: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)
    reduce_ops: dict[str, ReduceOpName] = field(default_factory=dict)


@dataclass
class SftEvalOutput:
    """Explicit return type for generalized SFT evaluation steps."""

    metrics: dict[str, float] = field(default_factory=dict)
    sample_count: int | None = None
    reduce_ops: dict[str, ReduceOpName] = field(default_factory=dict)


@dataclass(frozen=True)
class SftStepContext:
    """Read-only per-micro-batch execution context supplied to SFT losses."""

    dataset_name: str
    global_step: int
    micro_batch_idx: int
    gradient_accumulation: int
    dataset_micro_batches: int
    forward_mode: str | ForwardType
    loss_weight: float
    rank: int
    world_size: int
    device: Any
    amp_context: Any
    dataloader_config: dict[str, Any] = field(default_factory=dict)
    loss_config: dict[str, Any] = field(default_factory=dict)
    is_eval: bool = False


@dataclass(frozen=True)
class SftLossSpec:
    """Declarative metadata for a registered SFT loss function."""

    name: str
    fn: SftLossFn
    config_cls: type[Any] | None = None
    validator: ConfigValidator | None = None


SFT_LOSS_REGISTRY: dict[str, SftLossSpec] = {}


def register_sft_loss(
    name: str,
    fn: SftLossFn | None = None,
    *,
    config_cls: type[Any] | None = None,
    validator: ConfigValidator | None = None,
    force: bool = False,
) -> Any:
    """Register an SFT loss function by case-insensitive name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Expected a non-empty string loss name, got {name!r}.")
    if config_cls is not None and not dataclasses.is_dataclass(config_cls):
        raise TypeError(f"Expected dataclass type for config_cls, got {config_cls!r}.")
    if validator is not None and not callable(validator):
        raise TypeError(f"Expected callable for validator, got {validator!r}.")

    key = name.strip().lower()

    def _register(loss_fn: SftLossFn) -> SftLossFn:
        if not callable(loss_fn):
            raise TypeError(f"Expected callable SFT loss function, got {loss_fn!r}.")
        if not force and key in SFT_LOSS_REGISTRY:
            raise ValueError(
                f"SFT loss '{name}' is already registered. Pass force=True to override."
            )
        SFT_LOSS_REGISTRY[key] = SftLossSpec(
            name=key, fn=loss_fn, config_cls=config_cls, validator=validator
        )
        return loss_fn

    return _register(fn) if fn is not None else _register


def has_sft_loss(name: str) -> bool:
    """Return ``True`` if ``name`` is present in the SFT loss registry."""
    return name.strip().lower() in SFT_LOSS_REGISTRY


def list_sft_losses() -> list[str]:
    """Return sorted names of all registered SFT loss functions."""
    return sorted(SFT_LOSS_REGISTRY.keys())


def get_sft_loss_spec(name: str) -> SftLossSpec:
    """Retrieve a registered ``SftLossSpec`` by case-insensitive name."""
    key = name.strip().lower()
    spec = SFT_LOSS_REGISTRY.get(key)
    if spec is None:
        available = list_sft_losses()
        close = difflib.get_close_matches(key, available, n=1, cutoff=0.6)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise KeyError(
            f"SFT loss '{name}' is not registered.{hint} Available: {available}."
        )
    return spec

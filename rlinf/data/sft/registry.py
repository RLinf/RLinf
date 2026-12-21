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

"""Flat registry for SFT dataloader builders with co-located schema validation."""

from __future__ import annotations

import dataclasses
import difflib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from omegaconf import DictConfig

SftDataLoaderBuilder = Callable[..., tuple[Any, Any]]
ConfigValidator = Callable[[DictConfig], None]


@dataclass(frozen=True)
class SftDataLoaderSpec:
    """Declarative metadata for a registered SFT dataloader builder."""

    name: str
    builder: SftDataLoaderBuilder
    config_cls: type[Any] | None = None
    validator: ConfigValidator | None = None


SFT_DATALOADER_REGISTRY: dict[str, SftDataLoaderSpec] = {}


def register_sft_dataloader(
    name: str,
    builder: SftDataLoaderBuilder | None = None,
    *,
    config_cls: type[Any] | None = None,
    validator: ConfigValidator | None = None,
    force: bool = False,
) -> Any:
    """Register an SFT dataloader builder by case-insensitive name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Expected a non-empty string dataloader name, got {name!r}.")
    if config_cls is not None and not dataclasses.is_dataclass(config_cls):
        raise TypeError(f"Expected dataclass type for config_cls, got {config_cls!r}.")
    if validator is not None and not callable(validator):
        raise TypeError(f"Expected callable for validator, got {validator!r}.")

    key = name.strip().lower()

    def _register(fn: SftDataLoaderBuilder) -> SftDataLoaderBuilder:
        if not callable(fn):
            raise TypeError(f"Expected callable dataloader builder, got {fn!r}.")
        if not force and key in SFT_DATALOADER_REGISTRY:
            raise ValueError(
                f"SFT dataloader '{name}' is already registered. "
                "Pass force=True to override."
            )
        SFT_DATALOADER_REGISTRY[key] = SftDataLoaderSpec(
            name=key, builder=fn, config_cls=config_cls, validator=validator
        )
        return fn

    return _register(builder) if builder is not None else _register


def has_sft_dataloader(name: str) -> bool:
    """Return ``True`` if ``name`` is present in the SFT dataloader registry."""
    return name.strip().lower() in SFT_DATALOADER_REGISTRY


def list_sft_dataloaders() -> list[str]:
    """Return sorted names of all registered SFT dataloader builders."""
    return sorted(SFT_DATALOADER_REGISTRY.keys())


def get_sft_dataloader_spec(name: str) -> SftDataLoaderSpec:
    """Retrieve a registered ``SftDataLoaderSpec`` by case-insensitive name."""
    key = name.strip().lower()
    spec = SFT_DATALOADER_REGISTRY.get(key)
    if spec is None:
        available = list_sft_dataloaders()
        close = difflib.get_close_matches(key, available, n=1, cutoff=0.6)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise KeyError(
            f"SFT dataloader '{name}' is not registered.{hint} Available: {available}."
        )
    return spec

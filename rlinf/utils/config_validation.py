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

"""Reusable dataclass schema validation helpers for Hydra/OmegaConf configs."""

from __future__ import annotations

import dataclasses
import difflib
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from omegaconf import DictConfig, OmegaConf


@runtime_checkable
class ValidatableConfig(Protocol):
    """Optional validation hook implemented by co-located dataclass schemas."""

    def validate(self) -> None: ...


def validate_dataclass_cfg(
    config_cls: type[Any],
    raw_cfg: Mapping[str, Any] | None,
    *,
    context: str,
) -> Any:
    """Validate a raw mapping against a co-located dataclass schema."""
    if not dataclasses.is_dataclass(config_cls):
        raise TypeError(f"Expected a dataclass type for {context}, got {config_cls!r}.")
    if raw_cfg is None:
        data: dict[str, Any] = {}
    elif isinstance(raw_cfg, DictConfig):
        container = OmegaConf.to_container(raw_cfg, resolve=True)
        if container is None:
            data = {}
        elif isinstance(container, Mapping):
            data = dict(container)
        else:
            raise TypeError(
                f"Expected mapping for {context}, got {type(container).__name__}."
            )
    elif isinstance(raw_cfg, Mapping):
        data = dict(raw_cfg)
    else:
        raise TypeError(
            f"Expected mapping for {context}, got {type(raw_cfg).__name__}."
        )

    field_names = [f.name for f in dataclasses.fields(config_cls) if f.init]
    allowed = set(field_names)
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        suggestions = []
        for key in unknown:
            close = difflib.get_close_matches(key, field_names, n=1, cutoff=0.6)
            hint = f" (did you mean '{close[0]}'?)" if close else ""
            suggestions.append(f"'{key}'{hint}")
        raise ValueError(
            f"Unknown config key(s) in {context}: {', '.join(suggestions)}. "
            f"Allowed keys: {sorted(allowed)}."
        )

    try:
        instance = config_cls(**data)
    except TypeError as exc:
        raise ValueError(f"Invalid config for {context}: {exc}") from exc

    if isinstance(instance, ValidatableConfig):
        instance.validate()
    return instance

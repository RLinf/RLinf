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

from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Mapping

import torch
from omegaconf import DictConfig, ListConfig
from torch.distributed.fsdp import MixedPrecision

from rlinf.hybrid_engines.fsdp import MixedPrecisionPolicy
from rlinf.utils.logging import get_logger
from rlinf.utils.precision import torch_dtype_from_precision

_FSDP1_DTYPE_FIELDS = frozenset({"param_dtype", "reduce_dtype", "buffer_dtype"})
_FSDP2_REQUIRED_DTYPE_FIELDS = frozenset({"param_dtype", "reduce_dtype"})
_FSDP2_DTYPE_FIELDS = frozenset({"param_dtype", "reduce_dtype", "output_dtype"})
_SELECTORS = frozenset({"module_names", "module_classes", "wrap_names"})
_STRATEGIES = frozenset({"fsdp", "fsdp2"})


class _WrapMode(str, Enum):
    INDIVIDUAL = "individual"
    SUBTREE = "subtree"
    COMBINED = "combined"


@dataclass(frozen=True)
class _WrapperSpec:
    """A validated selector with its optional precision override."""

    name: str
    selector: str
    targets: tuple[str, ...]
    wrap_mode: _WrapMode
    policy_name: str | None
    mixed_precision: MixedPrecision | MixedPrecisionPolicy | None


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, (DictConfig, Mapping)):
        raise ValueError(f"{name} must be a mapping")
    return value


def _optional_mapping(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = config.get(key)
    return {} if value is None else _require_mapping(value, key)


def normalize_fsdp_strategy(strategy: Any) -> str:
    """Validate and return the normalized FSDP strategy name."""
    normalized = strategy.lower() if isinstance(strategy, str) else ""
    if normalized not in _STRATEGIES:
        raise ValueError(
            f"Unsupported FSDP strategy {strategy!r}; expected 'fsdp' or 'fsdp2'"
        )
    return normalized


def build_mixed_precision(
    config: Mapping[str, Any],
    strategy: str = "fsdp",
    *,
    ignore_buffer_dtype: bool = False,
) -> MixedPrecision | MixedPrecisionPolicy:
    """Build FSDP1 or FSDP2 precision settings using PyTorch's public fields."""
    config = _require_mapping(config, "mixed_precision")
    normalized = normalize_fsdp_strategy(strategy)
    if normalized == "fsdp2":
        policy_cls: type[MixedPrecision] | type[MixedPrecisionPolicy] = (
            MixedPrecisionPolicy
        )
        dtype_fields = _FSDP2_DTYPE_FIELDS
        label = "FSDP2 MixedPrecisionPolicy"
        if ignore_buffer_dtype and "buffer_dtype" in config:
            if torch_dtype_from_precision(config["buffer_dtype"]) is not None:
                get_logger().warning(
                    "FSDP2 ignores global fsdp_config.mixed_precision.buffer_dtype=%r.",
                    config["buffer_dtype"],
                )
            config = {k: v for k, v in config.items() if k != "buffer_dtype"}
    else:
        policy_cls = MixedPrecision
        dtype_fields = _FSDP1_DTYPE_FIELDS
        label = "FSDP1 MixedPrecision"

    supported = {
        field.name for field in fields(policy_cls) if not field.name.startswith("_")
    }
    unknown = set(config) - supported
    if unknown:
        raise ValueError(f"Unsupported {label} options: {sorted(unknown)}")
    kwargs = dict(config)
    kwargs.setdefault("cast_forward_inputs", True)
    for name in dtype_fields & kwargs.keys():
        kwargs[name] = torch_dtype_from_precision(kwargs[name])
    for name in (supported - dtype_fields) & kwargs.keys():
        if not isinstance(kwargs[name], bool):
            raise ValueError(f"{policy_cls.__name__}.{name} must be a boolean")
    return policy_cls(**kwargs)


def has_low_precision_dtypes(
    mp_policy: MixedPrecision | MixedPrecisionPolicy,
) -> bool:
    """Return whether any configured precision dtype is lower than FP32."""
    extra = (
        mp_policy.output_dtype
        if isinstance(mp_policy, MixedPrecisionPolicy)
        else mp_policy.buffer_dtype
    )
    return any(
        dtype not in (None, torch.float32)
        for dtype in (mp_policy.param_dtype, mp_policy.reduce_dtype, extra)
    )


def _parse_wrapper_config(
    config: Mapping[str, Any], *, expected_strategy: str | None = None
) -> tuple[_WrapperSpec, ...]:
    config = _require_mapping(config, "fsdp_config")
    wrappers = _optional_mapping(config, "wrappers")
    policies = _optional_mapping(config, "mixed_precision_policies")
    rules = _optional_mapping(config, "mixed_precision_rules")
    if not wrappers and not policies and not rules:
        return ()

    default_strategy = expected_strategy or "fsdp"
    raw_strategy = config.get("strategy", default_strategy)
    strategy = normalize_fsdp_strategy(raw_strategy)
    if expected_strategy is not None and strategy != expected_strategy:
        raise ValueError(
            f"Named wrappers for strategy={expected_strategy!r} cannot use strategy={raw_strategy!r}"
        )
    if config.get("disable", False):
        raise ValueError("Named wrappers conflict with disable=true")
    if rules and _optional_mapping(config, "amp_autocast").get("enabled", False):
        raise ValueError("mixed_precision_rules requires amp_autocast.enabled=false")

    required_fields = (
        _FSDP2_REQUIRED_DTYPE_FIELDS if strategy == "fsdp2" else _FSDP1_DTYPE_FIELDS
    )
    precision: dict[str, MixedPrecision | MixedPrecisionPolicy] = {}
    for name, policy in policies.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Mixed precision policy names must be non-empty strings")
        policy = _require_mapping(policy, f"Policy {name!r}")
        missing = required_fields - policy.keys()
        if missing:
            raise ValueError(
                f"Policy {name!r} is missing dtype fields: {sorted(missing)}"
            )
        precision[name] = build_mixed_precision(policy, strategy=strategy)
    for name, policy_name in rules.items():
        if name not in wrappers:
            raise ValueError(f"Unknown wrapper {name!r} in mixed_precision_rules")
        if not isinstance(policy_name, str) or policy_name not in precision:
            raise ValueError(f"Wrapper {name!r}: unknown policy {policy_name!r}")

    specs: list[_WrapperSpec] = []
    for name, wrapper in wrappers.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Wrapper names must be non-empty strings")
        wrapper = _require_mapping(wrapper, f"Wrapper {name!r}")
        unknown = set(wrapper) - _SELECTORS - {"wrap_mode"}
        if unknown:
            raise ValueError(f"Wrapper {name!r}: unsupported options {sorted(unknown)}")
        selectors = set(wrapper) & _SELECTORS
        if len(selectors) != 1:
            raise ValueError(f"Wrapper {name!r} requires exactly one module selector")
        selector = next(iter(selectors))
        targets = wrapper[selector]
        if (
            not isinstance(targets, (list, ListConfig))
            or not targets
            or any(not isinstance(target, str) or not target for target in targets)
        ):
            raise ValueError(
                f"Wrapper {name!r}: selector must be a non-empty string list"
            )
        mode = wrapper.get("wrap_mode", "individual")
        try:
            wrap_mode = _WrapMode(mode)
        except ValueError as error:
            raise ValueError(
                f"Wrapper {name!r}: wrap_mode must be individual, subtree, or combined, got {mode!r}"
            ) from error
        policy_name = rules.get(name)
        specs.append(
            _WrapperSpec(
                name=name,
                selector=selector,
                targets=tuple(targets),
                wrap_mode=wrap_mode,
                policy_name=policy_name,
                mixed_precision=precision.get(policy_name),
            )
        )
    return tuple(specs)


def validate_fsdp_wrapper_config(
    config: Mapping[str, Any], *, expected_strategy: str | None = None
) -> None:
    """Validate wrapper definitions and policy references before loading a model."""
    _parse_wrapper_config(config, expected_strategy=expected_strategy)

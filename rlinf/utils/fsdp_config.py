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

"""FSDP1 and FSDP2 wrapper configuration and precision policy schema."""

from collections.abc import Iterable
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Mapping

import torch.nn as nn
from omegaconf import DictConfig, ListConfig
from torch.distributed.fsdp import MixedPrecision

try:
    from torch.distributed.fsdp import MixedPrecisionPolicy
except ImportError:
    from torch.distributed._composable.fsdp import MixedPrecisionPolicy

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


def _normalize_wrap_targets(value: Any) -> list[Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        return list(value)
    return [value]


def _resolve_module_classes_to_wrap(
    module: nn.Module, module_classes_to_wrap: Any
) -> set[type[nn.Module]]:
    """Resolve short or qualified module class names against the model tree."""
    classes = {
        cls
        for child in module.modules()
        for cls in type(child).__mro__
        if issubclass(cls, nn.Module)
    }
    resolved: set[type[nn.Module]] = set()
    for target in _normalize_wrap_targets(module_classes_to_wrap) or []:
        if not isinstance(target, str):
            raise TypeError("module_classes_to_wrap entries must be class name strings")
        matches = {
            cls
            for cls in classes
            if target in (cls.__name__, f"{cls.__module__}.{cls.__qualname__}")
        }
        if not matches:
            raise ValueError(
                f"Module class selector {target!r} matched no non-root modules"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous module class {target!r}; use a qualified class name"
            )
        resolved.update(matches)
    return resolved


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, (DictConfig, Mapping)):
        raise ValueError(f"{name} must be a mapping")
    return value


def build_mixed_precision(config: Mapping[str, Any]) -> MixedPrecision:
    """Build FSDP1 precision settings using the installed PyTorch's public fields."""
    config = _require_mapping(config, "mixed_precision")
    supported = {
        field.name for field in fields(MixedPrecision) if not field.name.startswith("_")
    }
    unknown = set(config) - supported
    if unknown:
        raise ValueError(f"Unsupported FSDP1 MixedPrecision options: {sorted(unknown)}")
    kwargs = dict(config)
    kwargs.setdefault("cast_forward_inputs", True)
    for name in _FSDP1_DTYPE_FIELDS & kwargs.keys():
        kwargs[name] = torch_dtype_from_precision(kwargs[name])
    for name in (supported - _FSDP1_DTYPE_FIELDS) & kwargs.keys():
        if not isinstance(kwargs[name], bool):
            raise ValueError(f"MixedPrecision.{name} must be a boolean")
    return MixedPrecision(**kwargs)


def build_fsdp2_mixed_precision(config: Mapping[str, Any]) -> MixedPrecisionPolicy:
    """Build FSDP2 precision settings using the installed PyTorch's public fields."""
    config = _require_mapping(config, "mixed_precision")
    supported = {
        field.name
        for field in fields(MixedPrecisionPolicy)
        if not field.name.startswith("_")
    }
    unknown = set(config) - supported
    if unknown:
        raise ValueError(
            f"Unsupported FSDP2 MixedPrecisionPolicy options: {sorted(unknown)}"
        )
    kwargs = dict(config)
    kwargs.setdefault("cast_forward_inputs", True)
    for name in _FSDP2_DTYPE_FIELDS & kwargs.keys():
        kwargs[name] = torch_dtype_from_precision(kwargs[name])
    for name in (supported - _FSDP2_DTYPE_FIELDS) & kwargs.keys():
        if not isinstance(kwargs[name], bool):
            raise ValueError(f"MixedPrecisionPolicy.{name} must be a boolean")
    return MixedPrecisionPolicy(**kwargs)


def build_global_fsdp2_mixed_precision(
    config: Mapping[str, Any],
) -> MixedPrecisionPolicy:
    """Build the global FSDP2 policy, ignoring shared template buffer_dtype."""
    config = _require_mapping(config, "mixed_precision")
    filtered = {k: v for k, v in config.items() if k != "buffer_dtype"}
    return build_fsdp2_mixed_precision(filtered)


def _parse_wrapper_config(
    config: Mapping[str, Any], expected_strategy: str | None = None
) -> tuple[_WrapperSpec, ...]:
    wrappers = _require_mapping(config.get("wrappers", {}), "wrappers")
    policies = _require_mapping(
        config.get("mixed_precision_policies", {}), "mixed_precision_policies"
    )
    rules = _require_mapping(
        config.get("mixed_precision_rules", {}), "mixed_precision_rules"
    )
    if not wrappers and not policies and not rules:
        return ()
    strategy = str(config.get("strategy", expected_strategy or "fsdp")).strip().lower()
    if strategy not in _STRATEGIES:
        raise ValueError(
            f"Named wrappers require strategy in {sorted(_STRATEGIES)}, got {strategy!r}"
        )
    if expected_strategy is not None and strategy != expected_strategy:
        raise ValueError(
            f"Named wrappers for strategy={expected_strategy!r} cannot use strategy={strategy!r}"
        )
    if config.get("disable", False):
        raise ValueError("Named wrappers conflict with disable=true")
    if rules and (config.get("amp_autocast") or {}).get("enabled", False):
        raise ValueError("mixed_precision_rules requires amp_autocast.enabled=false")

    required_dtype_fields = (
        _FSDP2_REQUIRED_DTYPE_FIELDS if strategy == "fsdp2" else _FSDP1_DTYPE_FIELDS
    )
    policy_builder = (
        build_fsdp2_mixed_precision if strategy == "fsdp2" else build_mixed_precision
    )

    precision: dict[str, MixedPrecision | MixedPrecisionPolicy] = {}
    for name, policy in policies.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Mixed precision policy names must be non-empty strings")
        policy = _require_mapping(policy, f"Policy {name!r}")
        missing = required_dtype_fields - policy.keys()
        if missing:
            raise ValueError(
                f"Policy {name!r} is missing dtype fields: {sorted(missing)}"
            )
        precision[name] = policy_builder(policy)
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


def validate_fsdp_wrapper_config(config: DictConfig) -> None:
    """Validate wrapper definitions and policy references before loading a model."""
    _parse_wrapper_config(config)

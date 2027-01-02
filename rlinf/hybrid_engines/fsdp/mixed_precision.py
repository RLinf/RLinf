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

from collections import defaultdict
from dataclasses import dataclass, fields
from enum import Enum
from fnmatch import fnmatchcase
from functools import partial
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn
from omegaconf import DictConfig, ListConfig
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import CustomPolicy
from torch.distributed.utils import _apply_to_tensors, _cast_forward_inputs
from torch.utils.hooks import RemovableHandle

from rlinf.hybrid_engines.fsdp import MixedPrecisionPolicy
from rlinf.utils.logging import get_logger
from rlinf.utils.precision import torch_dtype_from_precision

AutoWrapPolicy = Callable[..., bool]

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


def _validate_strategy_name(strategy: Any) -> str:
    """Validate and normalize a raw FSDP strategy string."""
    normalized = strategy.strip().lower() if isinstance(strategy, str) else ""
    if normalized not in _STRATEGIES:
        raise ValueError(
            f"Unsupported FSDP strategy {strategy!r}; expected 'fsdp' or 'fsdp2'"
        )
    return normalized


def normalize_fsdp_strategy(fsdp_cfg: Mapping[str, Any] | None) -> str:
    """Return the validated, normalized FSDP strategy name from ``fsdp_config``."""
    raw_strategy = "fsdp" if fsdp_cfg is None else fsdp_cfg.get("strategy", "fsdp")
    return _validate_strategy_name(raw_strategy)


def _mixed_precision_policy_schema(
    strategy: str,
) -> tuple[
    type[MixedPrecision] | type[MixedPrecisionPolicy],
    frozenset[str],
    set[str],
    str,
]:
    if strategy == "fsdp2":
        policy_cls: type[MixedPrecision] | type[MixedPrecisionPolicy] = (
            MixedPrecisionPolicy
        )
        dtype_fields = _FSDP2_DTYPE_FIELDS
        label = "FSDP2 MixedPrecisionPolicy"
    else:
        policy_cls = MixedPrecision
        dtype_fields = _FSDP1_DTYPE_FIELDS
        label = "FSDP1 MixedPrecision"
    supported = {
        field.name for field in fields(policy_cls) if not field.name.startswith("_")
    }
    return policy_cls, dtype_fields, supported, label


def _validate_fsdp2_global_mp_options(config: Mapping[str, Any]) -> None:
    """Reject unsupported FSDP1-only options in global ``mixed_precision``."""
    mp_cfg = config.get("mixed_precision")
    if mp_cfg is None:
        return
    mp_cfg = _require_mapping(mp_cfg, "mixed_precision")
    _, _, supported, label = _mixed_precision_policy_schema("fsdp2")
    unknown = set(mp_cfg) - supported - {"buffer_dtype"}
    if unknown:
        raise ValueError(f"Unsupported {label} options: {sorted(unknown)}")


def build_mixed_precision(
    config: Mapping[str, Any],
    strategy: str = "fsdp",
    *,
    ignore_buffer_dtype: bool = False,
) -> MixedPrecision | MixedPrecisionPolicy:
    """Build FSDP1 or FSDP2 precision settings using PyTorch's public fields."""
    config = _require_mapping(config, "mixed_precision")
    normalized = _validate_strategy_name(strategy)
    policy_cls, dtype_fields, supported, label = _mixed_precision_policy_schema(
        normalized
    )
    if normalized == "fsdp2" and ignore_buffer_dtype and "buffer_dtype" in config:
        if torch_dtype_from_precision(config["buffer_dtype"]) is not None:
            get_logger().warning(
                "FSDP2 ignores global fsdp_config.mixed_precision.buffer_dtype=%r.",
                config["buffer_dtype"],
            )
        config = {k: v for k, v in config.items() if k != "buffer_dtype"}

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

    raw_strategy = config.get("strategy", expected_strategy or "fsdp")
    strategy = _validate_strategy_name(raw_strategy)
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


@dataclass(frozen=True)
class WrapUnit:
    """One resolved non-root FSDP1/FSDP2 wrapper unit."""

    module: nn.Module
    mixed_precision: MixedPrecision | MixedPrecisionPolicy
    ignored_params: frozenset[nn.Parameter] = frozenset()


@dataclass(frozen=True)
class WrapPlan:
    """Unified inside-out mixed-precision wrapper plan for FSDP1 and FSDP2."""

    root_policy: MixedPrecision | MixedPrecisionPolicy
    units: tuple[WrapUnit, ...]

    def to_custom_policy(self) -> CustomPolicy:
        policies = {
            unit.module: (
                {"mixed_precision": unit.mixed_precision}
                if unit.mixed_precision is not self.root_policy
                else True
            )
            for unit in self.units
        }
        return CustomPolicy(lambda module: policies.get(module, False))


class _ModuleIndex:
    """Index original module paths, class names, and existing wrap tags once."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.by_path = dict(model.named_modules(remove_duplicate=False))
        self.paths: dict[nn.Module, list[str]] = defaultdict(list)
        self.classes: dict[type[nn.Module], set[str]] = defaultdict(set)
        self.tags: dict[str, set[str]] = defaultdict(set)
        for path, module in self.by_path.items():
            self.paths[module].append(path)
            if not path:
                continue
            for cls in type(module).__mro__:
                if issubclass(cls, nn.Module):
                    self.classes[cls].add(path)
            tag = getattr(module, "_fsdp_wrap_name", None)
            if isinstance(tag, str):
                self.tags[tag].add(path)

    def select(self, spec: _WrapperSpec) -> set[str]:
        """Resolve every selector entry, rejecting typos and ambiguous aliases."""
        selected: set[str] = set()
        for target in spec.targets:
            if spec.selector == "module_classes":
                from rlinf.hybrid_engines.fsdp.utils import (
                    _resolve_module_classes_to_wrap,
                )

                classes = _resolve_module_classes_to_wrap(self.model, [target])
                matches = set().union(
                    *(self.classes.get(cls, set()) for cls in classes)
                )
            elif spec.selector == "wrap_names":
                matches = self.tags.get(target, set())
            elif any(char in target for char in "*?["):
                matches = {
                    path for path in self.by_path if path and fnmatchcase(path, target)
                }
            else:
                matches = {target} if target in self.by_path and target else set()
            if not matches:
                raise ValueError(
                    f"Wrapper {spec.name!r}: selector {target!r} matched no non-root modules"
                )
            for path in matches:
                self.require_unique_path(self.by_path[path])
            selected.update(matches)
        return selected

    def require_unique_path(self, module: nn.Module) -> str:
        """Return the unique original path of a wrapper boundary."""
        paths = self.paths[module]
        if len(paths) != 1:
            raise ValueError(f"Shared module has multiple wrapper paths: {paths}")
        return paths[0]


def _contains_path(parent: str, path: str) -> bool:
    return path == parent or path.startswith(parent + ".")


def _resolve_combined_scope(spec: _WrapperSpec, selected: set[str]) -> str:
    """Find the non-root common ancestor of all selected modules."""
    ancestor = min(selected).split(".")
    while ancestor and not all(
        _contains_path(".".join(ancestor), path) for path in selected
    ):
        ancestor.pop()
    if not ancestor:
        raise ValueError(
            f"Wrapper {spec.name!r}: group resolves to the model root; select a non-root execution boundary"
        )
    scope_path = ".".join(ancestor)
    return scope_path


def _validate_group_scope(
    index: _ModuleIndex,
    spec: _WrapperSpec,
    scope_path: str,
    selected: set[str],
    restricted_classes: tuple[type[nn.Module], ...],
    ignored_label: str,
) -> None:
    """Validate full subtree ownership before suppressing inner boundaries."""
    scope = index.by_path[scope_path]
    covered = {child for path in selected for child in index.by_path[path].modules()}
    for relative_path, module in scope.named_modules():
        path = f"{scope_path}.{relative_path}" if relative_path else scope_path
        has_state = (
            next(module.parameters(recurse=False), None) is not None
            or next(module.buffers(recurse=False), None) is not None
        )
        if has_state and module not in covered:
            raise ValueError(
                f"Wrapper {spec.name!r}: grouping would include unselected states at {path!r}; select the parent explicitly or include this module"
            )
        if restricted_classes and isinstance(module, restricted_classes):
            raise ValueError(
                f"Wrapper {spec.name!r}: {ignored_label} would split the requested group"
            )
    if next(scope.parameters(), None) is None:
        raise ValueError(f"Wrapper {spec.name!r}: group has no parameters")


def _resolve_boundaries(
    index: _ModuleIndex,
    specs: tuple[_WrapperSpec, ...],
    restricted_classes: tuple[type[nn.Module], ...],
    ignored_label: str,
) -> dict[nn.Module, _WrapperSpec]:
    """Resolve explicit boundaries and reject contradictory definitions."""
    boundaries: dict[nn.Module, _WrapperSpec] = {}
    for spec in specs:
        selected = index.select(spec)
        if spec.wrap_mode is _WrapMode.COMBINED:
            scope = _resolve_combined_scope(spec, selected)
            _validate_group_scope(
                index, spec, scope, selected, restricted_classes, ignored_label
            )
            selected = {scope}
        for path in sorted(selected):
            if spec.wrap_mode is _WrapMode.SUBTREE:
                _validate_group_scope(
                    index, spec, path, {path}, restricted_classes, ignored_label
                )
            module = index.by_path[path]
            index.require_unique_path(module)
            if type(module).forward is nn.Module.forward:
                raise ValueError(
                    f"Module {path!r} has no forward execution boundary; select its executable parent or children"
                )
            if module in boundaries:
                raise ValueError(f"Multiple wrapper definitions match module {path!r}")
            if restricted_classes:
                parts = path.split(".")
                if any(
                    isinstance(index.by_path[".".join(parts[:i])], restricted_classes)
                    for i in range(1, len(parts) + 1)
                ):
                    raise ValueError(
                        f"Module {path!r} is subject to {ignored_label}; explicit wrappers are unsupported"
                    )
            boundaries[module] = spec
    for module, spec in boundaries.items():
        if spec.wrap_mode is not _WrapMode.INDIVIDUAL and any(
            child in boundaries for child in module.modules() if child is not module
        ):
            raise ValueError(
                f"Grouped wrapper {spec.name!r} contains explicitly selected inner wrappers"
            )
    return boundaries


def _collect_wrapped_modules(
    model: nn.Module,
    boundaries: Mapping[nn.Module, _WrapperSpec],
    base_policy: AutoWrapPolicy | None,
) -> list[nn.Module]:
    """Apply the FSDP1 base policy bottom-up, stopping traversal at grouped boundaries."""
    wrapped: list[nn.Module] = []

    def visit(module: nn.Module) -> int:
        numel = sum(param.numel() for param in module.parameters())
        spec = boundaries.get(module)
        if spec is not None and spec.wrap_mode is not _WrapMode.INDIVIDUAL:
            wrapped.append(module)
            return numel
        if base_policy is not None and not base_policy(
            module=module, recurse=True, nonwrapped_numel=numel
        ):
            if spec is not None:
                wrapped.append(module)
                return numel
            return 0
        child_numel = sum(visit(child) for child in module.children())
        should_wrap = spec is not None or (
            base_policy is not None
            and base_policy(
                module=module, recurse=False, nonwrapped_numel=numel - child_numel
            )
        )
        if module is not model and should_wrap:
            wrapped.append(module)
            return numel
        return child_numel

    visit(model)
    unreachable = set(boundaries) - set(wrapped)
    if unreachable:
        names = sorted({boundaries[module].name for module in unreachable})
        raise ValueError(f"Explicit wrappers {names} are below a non-recursing policy")
    return wrapped


def _collect_fsdp2_units(
    model: nn.Module,
    boundaries: Mapping[nn.Module, _WrapperSpec],
    default_mp: MixedPrecisionPolicy,
    base_target_fn: Callable[[nn.Module], bool] | None,
    ignored_classes: tuple[type[nn.Module], ...],
    ignored_params: frozenset[nn.Parameter],
) -> list[WrapUnit]:
    """Collect FSDP2 units in inside-out post-order, propagating ignored params across DAGs."""
    units: list[WrapUnit] = []
    propagated_ignored: dict[nn.Module, frozenset[nn.Parameter]] = {model: frozenset()}

    def visit(curr: nn.Module) -> set[nn.Parameter]:
        sub_ignored = (
            {p for p in curr.parameters(recurse=False) if p in ignored_params}
            if ignored_params
            else set()
        )
        for child in curr.children():
            if ignored_classes and isinstance(child, ignored_classes):
                sub_ignored.update(child.parameters())
                continue
            if child in propagated_ignored:
                sub_ignored.update(propagated_ignored[child])
                continue
            propagated_ignored[child] = frozenset()
            spec = boundaries.get(child)
            if spec is not None and spec.wrap_mode is not _WrapMode.INDIVIDUAL:
                units.append(WrapUnit(child, spec.mixed_precision or default_mp))
                continue
            child_ignored = visit(child)
            if spec is not None or (
                base_target_fn is not None and base_target_fn(child)
            ):
                units.append(
                    WrapUnit(
                        child,
                        (spec.mixed_precision if spec is not None else None)
                        or default_mp,
                        frozenset(child_ignored),
                    )
                )
            else:
                frozen = frozenset(child_ignored)
                propagated_ignored[child] = frozen
                sub_ignored.update(frozen)
        return sub_ignored

    visit(model)
    return units


def _validate_parameter_owners(
    model: nn.Module,
    wrapped: set[nn.Module],
    boundaries: Mapping[nn.Module, _WrapperSpec],
    *,
    implicit_owner_classes: tuple[type[nn.Module], ...] = (),
    unsharded_classes: tuple[type[nn.Module], ...] = (),
    unsharded_params: frozenset[nn.Parameter] = frozenset(),
    use_orig_params: bool = True,
    allow_mixed_frozen_dtype: bool = False,
) -> None:
    """Validate the parameters each final wrapper owns, excluding child wrappers."""
    owners: dict[nn.Parameter, nn.Module] = {}
    params_by_owner: dict[nn.Module, set[nn.Parameter]] = defaultdict(set)

    def visit(module: nn.Module, owner: nn.Module, in_unsharded: bool = False) -> None:
        if module in wrapped or (
            module is not model
            and implicit_owner_classes
            and isinstance(module, implicit_owner_classes)
        ):
            owner = module
        if (
            module is not model
            and unsharded_classes
            and isinstance(module, unsharded_classes)
        ):
            in_unsharded = True
        for param in module.parameters(recurse=False):
            if param in unsharded_params:
                if not in_unsharded and owner in boundaries:
                    raise ValueError(
                        "Shared parameter crosses an explicit wrapper boundary"
                    )
                continue
            params_by_owner[owner].add(param)
            previous = owners.setdefault(param, owner)
            if previous is not owner and (
                previous in boundaries or owner in boundaries
            ):
                raise ValueError(
                    "Shared parameter crosses an explicit wrapper boundary"
                )
        for child in module.children():
            visit(child, owner, in_unsharded)

    visit(model, model)
    for owner, params in params_by_owner.items():
        spec = boundaries.get(owner)
        name = spec.name if spec is not None else type(owner).__name__
        checked = (
            [param for param in params if param.requires_grad]
            if allow_mixed_frozen_dtype
            else params
        )
        if len({param.dtype for param in checked}) > 1:
            raise ValueError(
                f"FSDP wrapper {name!r} requires uniform original parameter dtype"
            )
        if not use_orig_params and len({param.requires_grad for param in params}) > 1:
            raise ValueError(
                f"FSDP wrapper {name!r}: mixed requires_grad needs use_orig_params=true"
            )


def _build_wrap_plan(
    model: nn.Module,
    config: Mapping[str, Any],
    default_mp: MixedPrecision | MixedPrecisionPolicy,
    specs: tuple[_WrapperSpec, ...],
    *,
    base_policy: AutoWrapPolicy | None = None,
    base_target_fn: Callable[[nn.Module], bool] | None = None,
    ignored_classes: tuple[type[nn.Module], ...] = (),
    ignored_params: frozenset[nn.Parameter] = frozenset(),
) -> WrapPlan:
    is_fsdp2 = isinstance(default_mp, MixedPrecisionPolicy)
    implicit_owners = () if is_fsdp2 else tuple(default_mp._module_classes_to_ignore)
    restricted_classes = ignored_classes if is_fsdp2 else implicit_owners
    ignored_label = (
        "ignored_module_classes" if is_fsdp2 else "PyTorch's BatchNorm exclusion"
    )
    index = _ModuleIndex(model) if specs else None
    boundaries = (
        _resolve_boundaries(index, specs, restricted_classes, ignored_label)
        if index is not None
        else {}
    )

    if is_fsdp2:
        units = _collect_fsdp2_units(
            model,
            boundaries,
            default_mp,
            base_target_fn,
            ignored_classes,
            ignored_params,
        )
    else:
        wrapped = _collect_wrapped_modules(model, boundaries, base_policy)
        units = [
            WrapUnit(
                mod,
                (
                    boundaries[mod].mixed_precision
                    if mod in boundaries and boundaries[mod].mixed_precision is not None
                    else default_mp
                ),
            )
            for mod in wrapped
        ]

    if index is not None:
        from rlinf.hybrid_engines.fsdp.utils import _torch_version_at_least

        wrapped_set = {unit.module for unit in units}
        for unit in units:
            index.require_unique_path(unit.module)
        _validate_parameter_owners(
            model,
            wrapped_set,
            boundaries,
            implicit_owner_classes=implicit_owners,
            unsharded_classes=ignored_classes if is_fsdp2 else (),
            unsharded_params=ignored_params if is_fsdp2 else frozenset(),
            use_orig_params=True if is_fsdp2 else config.get("use_orig_params", False),
            allow_mixed_frozen_dtype=is_fsdp2 and _torch_version_at_least("2.8.0"),
        )
        tag = "FSDP2" if is_fsdp2 else "FSDP"
        for module, spec in boundaries.items():
            get_logger().info(
                f"[{tag}] Wrapper {spec.name}: scope={index.require_unique_path(module)}, wrap_mode={spec.wrap_mode.value}, policy={spec.policy_name or 'default'}"
            )

    return WrapPlan(root_policy=default_mp, units=tuple(units))


def plan_mixed_precision(
    model: nn.Module,
    config: Mapping[str, Any],
    default_mp: MixedPrecision | MixedPrecisionPolicy,
    *,
    base_policy: AutoWrapPolicy | None = None,
    base_target_fn: Callable[[nn.Module], bool] | None = None,
    ignored_classes: tuple[type[nn.Module], ...] = (),
    ignored_params: frozenset[nn.Parameter] = frozenset(),
) -> WrapPlan:
    """Resolve an inside-out mixed-precision wrapper plan for FSDP1 or FSDP2."""
    strategy = "fsdp2" if isinstance(default_mp, MixedPrecisionPolicy) else "fsdp"
    specs = _parse_wrapper_config(config, expected_strategy=strategy)
    return _build_wrap_plan(
        model,
        config,
        default_mp,
        specs,
        base_policy=base_policy,
        base_target_fn=base_target_fn,
        ignored_classes=ignored_classes,
        ignored_params=ignored_params,
    )


def get_mixed_precision_wrap_policy(
    model: nn.Module,
    config: DictConfig,
    base_policy: AutoWrapPolicy | None,
    default_mp: MixedPrecision,
) -> AutoWrapPolicy | CustomPolicy | None:
    """Combine named wrapper overrides with the existing FSDP1 automatic wrap policy."""
    specs = _parse_wrapper_config(config, expected_strategy="fsdp")
    if not specs:
        return base_policy
    return _build_wrap_plan(
        model, config, default_mp, specs, base_policy=base_policy
    ).to_custom_policy()


def has_root_forward_input_cast(mp_cfg: Mapping | None) -> bool:
    """Return whether root FSDP1 mixed precision enables forward input casting."""
    cfg = mp_cfg or {}
    if torch_dtype_from_precision(cfg.get("param_dtype", None)) is None:
        return False
    return (
        cfg.get("cast_root_forward_inputs", True) is not False
        or cfg.get("cast_forward_inputs", True) is not False
    )


def resolve_mixed_precision(
    model: nn.Module, actor_cfg: DictConfig
) -> tuple[MixedPrecision, AutoWrapPolicy | CustomPolicy | None]:
    """Resolve the root FSDP1 mixed-precision and auto-wrap policies."""
    fsdp_cfg = actor_cfg.get("fsdp_config") or {}
    mp_cfg = fsdp_cfg.get("mixed_precision") or {}
    default_mp = build_mixed_precision(
        {
            **dict(mp_cfg),
            "cast_forward_inputs": mp_cfg.get("cast_forward_inputs", True),
            "cast_root_forward_inputs": mp_cfg.get("cast_root_forward_inputs", True),
        }
    )
    from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy

    base_policy = get_fsdp_wrap_policy(
        module=model,
        config=fsdp_cfg,
        is_lora=actor_cfg.model.get("is_lora", False),
        model_type=actor_cfg.model.model_type,
    )
    wrap_policy = get_mixed_precision_wrap_policy(
        model, fsdp_cfg, base_policy, default_mp
    )
    return default_mp, wrap_policy


def _cast_module_inputs(
    dtype: torch.dtype, _module: nn.Module, args: tuple, kwargs: dict
) -> tuple[tuple, dict]:
    return _cast_forward_inputs(dtype, *args, **kwargs)


def _register_ignored_class_hooks(module: nn.Module) -> list[RemovableHandle]:
    """Mirror FSDP1's full-precision pre/post casts without mutating global state."""
    input_dtype: list[torch.dtype | None] = [None]

    def cast_to_fp32(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            if input_dtype[0] is None:
                input_dtype[0] = tensor.dtype
            return tensor.to(dtype=torch.float32)
        return tensor

    def pre_hook(_module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        input_dtype[0] = None
        return (
            _apply_to_tensors(cast_to_fp32, args),
            _apply_to_tensors(cast_to_fp32, kwargs),
        )

    def post_hook(_module: nn.Module, _args: tuple, output):
        orig_dtype = input_dtype[0]
        input_dtype[0] = None
        if orig_dtype is None:
            return output
        return _cast_forward_inputs(orig_dtype, output)[0][0]

    return [
        module.register_forward_pre_hook(pre_hook, prepend=False, with_kwargs=True),
        module.register_forward_hook(post_hook),
    ]


def _collect_rollout_policies(
    model: nn.Module,
    default_mp: MixedPrecision,
    auto_wrap: AutoWrapPolicy | CustomPolicy | None,
) -> tuple[dict[nn.Module, MixedPrecision], set[nn.Module]]:
    """Map each FSDP1 wrapper boundary on ``model`` to its effective policy."""
    if auto_wrap is None:
        return {model: default_mp}, set()

    ignored_classes = tuple(default_mp._module_classes_to_ignore)
    ignored_modules: set[nn.Module] = set()
    if isinstance(auto_wrap, CustomPolicy):
        targets = auto_wrap._run_policy(model, set(), {"mixed_precision": default_mp})
        policies = {
            submodule: options["mixed_precision"]
            for submodule, options in targets.items()
        }
    else:

        def combined_policy(
            module: nn.Module, recurse: bool, nonwrapped_numel: int
        ) -> bool:
            if (recurse and ignored_classes) or isinstance(module, ignored_classes):
                return True
            return auto_wrap(
                module=module, recurse=recurse, nonwrapped_numel=nonwrapped_numel
            )

        wrapped = _collect_wrapped_modules(model, {}, combined_policy)
        policies = dict.fromkeys(wrapped, default_mp)

    if ignored_classes:
        for submodule in model.modules():
            if submodule is not model and isinstance(submodule, ignored_classes):
                ignored_modules.add(submodule)
                policies[submodule] = MixedPrecision()

    policies[model] = default_mp
    return policies, ignored_modules


@torch.no_grad()
def apply_mixed_precision(model: nn.Module, actor_cfg: DictConfig) -> None:
    """Mirror an FSDP1 actor's mixed-precision policies onto an unsharded model.

    Build ``model`` with the actor's original parameter dtypes and call this
    before weight synchronization. Rollout policies invoke task methods rather
    than ``model.forward``, so callers requiring exact root parity should keep
    root input casting disabled in ``actor_cfg.fsdp_config.mixed_precision``.
    """
    strategy = normalize_fsdp_strategy(actor_cfg.get("fsdp_config"))
    if strategy != "fsdp":
        raise ValueError(
            "apply_mixed_precision only supports actor.fsdp_config.strategy='fsdp', "
            f"got {strategy!r}."
        )

    for handle in getattr(model, "_rlinf_mp_hook_handles", ()):
        handle.remove()

    default_mp, auto_wrap = resolve_mixed_precision(model, actor_cfg)
    policies, ignored_modules = _collect_rollout_policies(model, default_mp, auto_wrap)

    owned_params: dict[nn.Module, list[nn.Parameter]] = defaultdict(list)
    owned_buffers: dict[nn.Module, list[torch.Tensor]] = defaultdict(list)
    seen_params: set[int] = set()
    seen_buffers: set[int] = set()

    def collect_owned_params(module: nn.Module) -> None:
        for child in module.children():
            collect_owned_params(child)
        if module not in policies:
            return
        for param in module.parameters():
            if id(param) not in seen_params:
                seen_params.add(id(param))
                owned_params[module].append(param)

    collect_owned_params(model)

    # Match PyTorch FSDP1's reversed pre-order buffer collection so later
    # wrappers claim shared buffers before earlier sibling wrappers.
    for module in reversed(list(model.modules())):
        if module not in policies:
            continue
        for buf in module.buffers():
            if id(buf) not in seen_buffers:
                seen_buffers.add(id(buf))
                owned_buffers[module].append(buf)

    for owner, policy in policies.items():
        if policy.param_dtype is not None:
            for param in owned_params[owner]:
                if param.is_floating_point() and param.dtype != policy.param_dtype:
                    param.data = param.data.to(dtype=policy.param_dtype)
        if policy.buffer_dtype is not None:
            for buf in owned_buffers[owner]:
                if buf.is_floating_point() and buf.dtype != policy.buffer_dtype:
                    buf.data = buf.data.to(dtype=policy.buffer_dtype)

    handles: list[RemovableHandle] = []
    for owner, policy in policies.items():
        if owner in ignored_modules:
            handles.extend(_register_ignored_class_hooks(owner))
        elif (
            owner is not model
            and owned_params[owner]
            and policy.cast_forward_inputs
            and policy.param_dtype is not None
        ):
            handles.append(
                owner.register_forward_pre_hook(
                    partial(_cast_module_inputs, policy.param_dtype),
                    prepend=True,
                    with_kwargs=True,
                )
            )
    model._rlinf_mp_hook_handles = handles

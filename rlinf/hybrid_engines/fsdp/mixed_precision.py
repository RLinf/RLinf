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

"""Named FSDP1 and FSDP2 wrapper boundaries and mixed precision policies."""

from collections import defaultdict
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn
from omegaconf import DictConfig
from packaging import version
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import CustomPolicy

from rlinf.hybrid_engines.fsdp import MixedPrecisionPolicy
from rlinf.utils.fsdp_config import (
    _normalize_wrap_targets,
    _parse_wrapper_config,
    _resolve_module_classes_to_wrap,
    _WrapMode,
    _WrapperSpec,
    build_global_fsdp2_mixed_precision,
)
from rlinf.utils.fsdp_config import (
    build_fsdp2_mixed_precision as build_fsdp2_mixed_precision,
)
from rlinf.utils.fsdp_config import build_mixed_precision as build_mixed_precision
from rlinf.utils.logging import get_logger

AutoWrapPolicy = Callable[..., bool]


@dataclass(frozen=True)
class FSDP2Plan:
    """Resolved inside-out FSDP2 sharding units and root policy."""

    units: tuple[tuple[nn.Module, MixedPrecisionPolicy], ...]
    root_mp_policy: MixedPrecisionPolicy
    ignored_params: frozenset[nn.Parameter] = frozenset()


def _fsdp2_allows_mixed_frozen_dtype() -> bool:
    """Whether FSDP2 allows frozen params of a different dtype alongside trainable params."""
    try:
        return version.parse(torch.__version__.split("+", 1)[0]) >= version.parse(
            "2.8.0"
        )
    except Exception:
        return False


def _fsdp2_supports_ignored_params() -> bool:
    """Whether :func:`fully_shard` accepts ``ignored_params`` (PyTorch 2.7+)."""
    try:
        return version.parse(torch.__version__.split("+", 1)[0]) >= version.parse(
            "2.7.0"
        )
    except Exception:
        return False


def _check_uniform_dtype(
    params: list[nn.Parameter] | set[nn.Parameter],
    allow_mixed_frozen: bool,
) -> bool:
    if not params:
        return True
    checked = params
    if allow_mixed_frozen:
        trainable = [param for param in params if param.requires_grad]
        if trainable:
            checked = trainable
    return len({param.dtype for param in checked}) == 1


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
    check_mixed_requires_grad: bool,
    ignored_classes: tuple[type[nn.Module], ...],
    ignored_label: str,
    allow_mixed_frozen_dtype: bool,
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
        if isinstance(module, ignored_classes):
            raise ValueError(
                f"Wrapper {spec.name!r}: {ignored_label} would split the requested group"
            )
    params = list(scope.parameters())
    if not params:
        raise ValueError(f"Wrapper {spec.name!r}: group has no parameters")
    if not _check_uniform_dtype(params, allow_mixed_frozen_dtype):
        raise ValueError(
            f"Wrapper {spec.name!r}: grouped wrapper requires uniform original parameter dtype"
        )
    if (
        check_mixed_requires_grad
        and len({param.requires_grad for param in params}) != 1
    ):
        raise ValueError(
            f"Wrapper {spec.name!r}: mixed requires_grad needs use_orig_params=true"
        )


def _resolve_boundaries(
    index: _ModuleIndex,
    specs: tuple[_WrapperSpec, ...],
    check_mixed_requires_grad: bool,
    ignored_classes: tuple[type[nn.Module], ...],
    ignored_label: str = "PyTorch's BatchNorm exclusion",
    allow_mixed_frozen_dtype: bool = False,
) -> dict[nn.Module, _WrapperSpec]:
    """Resolve explicit boundaries and reject contradictory definitions."""
    boundaries: dict[nn.Module, _WrapperSpec] = {}
    for spec in specs:
        selected = index.select(spec)
        if spec.wrap_mode is _WrapMode.COMBINED:
            scope = _resolve_combined_scope(spec, selected)
            _validate_group_scope(
                index,
                spec,
                scope,
                selected,
                check_mixed_requires_grad,
                ignored_classes,
                ignored_label,
                allow_mixed_frozen_dtype,
            )
            selected = {scope}
        for path in sorted(selected):
            if spec.wrap_mode is _WrapMode.SUBTREE:
                _validate_group_scope(
                    index,
                    spec,
                    path,
                    {path},
                    check_mixed_requires_grad,
                    ignored_classes,
                    ignored_label,
                    allow_mixed_frozen_dtype,
                )
            module = index.by_path[path]
            index.require_unique_path(module)
            if type(module).forward is nn.Module.forward:
                raise ValueError(
                    f"Module {path!r} has no forward execution boundary; select its executable parent or children"
                )
            if module in boundaries:
                raise ValueError(f"Multiple wrapper definitions match module {path!r}")
            parts = path.split(".")
            ancestor_paths = (".".join(parts[:i]) for i in range(1, len(parts) + 1))
            if any(
                isinstance(index.by_path[anc], ignored_classes)
                for anc in ancestor_paths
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
) -> set[nn.Module]:
    """Apply the base policy bottom-up, stopping traversal at grouped boundaries."""
    wrapped: set[nn.Module] = set()

    def visit(module: nn.Module) -> int:
        numel = sum(param.numel() for param in module.parameters())
        spec = boundaries.get(module)
        if spec is not None and spec.wrap_mode is not _WrapMode.INDIVIDUAL:
            wrapped.add(module)
            return numel
        if base_policy is not None and not base_policy(
            module=module, recurse=True, nonwrapped_numel=numel
        ):
            if spec is not None:
                wrapped.add(module)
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
            wrapped.add(module)
            return numel
        return child_numel

    visit(model)
    unreachable = set(boundaries) - wrapped
    if unreachable:
        names = sorted({boundaries[module].name for module in unreachable})
        raise ValueError(f"Explicit wrappers {names} are below a non-recursing policy")
    return wrapped


def _validate_parameter_owners(
    model: nn.Module,
    wrapped: set[nn.Module],
    boundaries: Mapping[nn.Module, _WrapperSpec],
    ignored_classes: tuple[type[nn.Module], ...],
    check_mixed_requires_grad: bool,
    ignored_params: frozenset[nn.Parameter] = frozenset(),
    allow_mixed_frozen_dtype: bool = False,
    ignored_classes_own_params: bool = True,
) -> None:
    """Validate the parameters each final wrapper owns, excluding child wrappers."""
    owners: dict[nn.Parameter, nn.Module] = {}
    params_by_owner: dict[nn.Module, set[nn.Parameter]] = defaultdict(set)

    def visit(module: nn.Module, owner: nn.Module) -> None:
        if module in wrapped or (
            ignored_classes_own_params and isinstance(module, ignored_classes)
        ):
            owner = module
        for param in module.parameters(recurse=False):
            if param in ignored_params:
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
            visit(child, owner)

    visit(model, model)
    for owner, params in params_by_owner.items():
        spec = boundaries.get(owner)
        name = spec.name if spec is not None else type(owner).__name__
        if not _check_uniform_dtype(params, allow_mixed_frozen_dtype):
            raise ValueError(
                f"FSDP wrapper {name!r} requires uniform original parameter dtype"
            )
        if (
            check_mixed_requires_grad
            and len({param.requires_grad for param in params}) != 1
        ):
            raise ValueError(
                f"FSDP wrapper {name!r}: mixed requires_grad needs use_orig_params=true"
            )


def get_mixed_precision_wrap_policy(
    model: nn.Module,
    config: DictConfig,
    base_policy: AutoWrapPolicy | None,
    default_mp: MixedPrecision,
) -> AutoWrapPolicy | CustomPolicy | None:
    """Combine named wrapper overrides with the existing automatic wrap policy.

    Individual matches retain automatic child wrappers. Subtree and combined
    boundaries own their entire subtree. Resolve this plan before FSDP mutates it.
    """
    specs = _parse_wrapper_config(config, expected_strategy="fsdp")
    if not specs:
        return base_policy
    index = _ModuleIndex(model)
    # PyTorch adds these boundaries itself and discards their MP overrides.
    ignored_classes = tuple(default_mp._module_classes_to_ignore)
    check_mixed_requires_grad = not config.get("use_orig_params", False)
    boundaries = _resolve_boundaries(
        index,
        specs,
        check_mixed_requires_grad=check_mixed_requires_grad,
        ignored_classes=ignored_classes,
    )
    wrapped = _collect_wrapped_modules(model, boundaries, base_policy)
    for module in wrapped:
        index.require_unique_path(module)
    _validate_parameter_owners(
        model,
        wrapped,
        boundaries,
        ignored_classes,
        check_mixed_requires_grad=check_mixed_requires_grad,
    )
    for module, spec in boundaries.items():
        get_logger().info(
            f"[FSDP] Wrapper {spec.name}: scope={index.require_unique_path(module)}, wrap_mode={spec.wrap_mode.value}, policy={spec.policy_name or 'default'}"
        )

    def policy(module: nn.Module) -> bool | dict[str, MixedPrecision]:
        spec = boundaries.get(module)
        if spec is not None and spec.mixed_precision is not None:
            return {"mixed_precision": spec.mixed_precision}
        return module in wrapped

    return CustomPolicy(policy)


def plan_fsdp2(
    module: nn.Module,
    config: Mapping[str, Any] | None = None,
    mp_policy: MixedPrecisionPolicy | None = None,
) -> FSDP2Plan:
    """Resolve inside-out FSDP2 sharding units and per-wrapper mixed precision policies."""
    config = config or {}
    if mp_policy is not None:
        root_mp_policy = mp_policy
    elif config.get("mixed_precision") is not None:
        root_mp_policy = build_global_fsdp2_mixed_precision(config["mixed_precision"])
    else:
        root_mp_policy = MixedPrecisionPolicy()

    specs = _parse_wrapper_config(config, expected_strategy="fsdp2")
    wrap_policy_config = config.get("wrap_policy", {}) or {}
    use_custom_wrap_policy = any(
        key in wrap_policy_config
        for key in (
            "transformer_layer_cls_to_wrap",
            "module_classes_to_wrap",
            "no_split_names",
        )
    )

    if use_custom_wrap_policy:
        fsdp_transformer_layer_cls_to_wrap = _normalize_wrap_targets(
            wrap_policy_config.get("transformer_layer_cls_to_wrap")
        )
        module_classes_to_wrap = wrap_policy_config.get("module_classes_to_wrap")
        no_split_names = _normalize_wrap_targets(
            wrap_policy_config.get("no_split_names")
        )
    else:
        if hasattr(module, "language_model"):
            default_transformer_cls_names_to_wrap = list(
                _normalize_wrap_targets(
                    getattr(module.language_model, "_no_split_modules", None)
                )
                or []
            )
            if hasattr(module, "visual"):
                default_transformer_cls_names_to_wrap.extend(
                    _normalize_wrap_targets(
                        getattr(module.visual, "_no_split_modules", None)
                    )
                    or []
                )
        else:
            default_transformer_cls_names_to_wrap = list(
                _normalize_wrap_targets(getattr(module, "_no_split_modules", None))
                or []
            )
        fsdp_transformer_layer_cls_to_wrap = default_transformer_cls_names_to_wrap
        module_classes_to_wrap = None
        no_split_names = _normalize_wrap_targets(
            getattr(module, "_no_split_names", None)
        )
        if not specs and not no_split_names:
            assert (
                len(fsdp_transformer_layer_cls_to_wrap) > 0
                and fsdp_transformer_layer_cls_to_wrap[0] is not None
            )

    transformer_cls_names = set(fsdp_transformer_layer_cls_to_wrap or [])
    custom_module_classes = tuple(
        _resolve_module_classes_to_wrap(module, module_classes_to_wrap)
    )
    no_split_name_set = set(no_split_names or [])
    tie_word_embeddings = getattr(
        getattr(module, "config", None), "tie_word_embeddings", False
    )
    # Models that read embedding weights directly opt out of per-embedding units.
    wrap_embeddings = not tie_word_embeddings and getattr(
        module, "_fsdp_wrap_embeddings", True
    )

    ignored_module_classes = config.get(
        "ignored_module_classes"
    ) or wrap_policy_config.get("ignored_module_classes")
    ignored_classes = (
        tuple(_resolve_module_classes_to_wrap(module, ignored_module_classes))
        if ignored_module_classes
        else ()
    )
    ignored_params: frozenset[nn.Parameter] = frozenset()
    if ignored_classes and _fsdp2_supports_ignored_params():
        ignored_params = frozenset(
            param
            for sub in module.modules()
            if isinstance(sub, ignored_classes)
            for param in sub.parameters()
        )

    allow_mixed_frozen_dtype = _fsdp2_allows_mixed_frozen_dtype()
    index = _ModuleIndex(module) if specs else None
    boundaries = (
        _resolve_boundaries(
            index,
            specs,
            check_mixed_requires_grad=False,
            ignored_classes=ignored_classes,
            ignored_label="ignored_module_classes",
            allow_mixed_frozen_dtype=allow_mixed_frozen_dtype,
        )
        if specs and index is not None
        else {}
    )

    def is_base_target(submodule: nn.Module) -> bool:
        return (
            submodule.__class__.__name__ in transformer_cls_names
            or (custom_module_classes and isinstance(submodule, custom_module_classes))
            or (
                no_split_name_set
                and getattr(submodule, "_fsdp_wrap_name", None) in no_split_name_set
            )
            or (isinstance(submodule, nn.Embedding) and wrap_embeddings)
        )

    ordered_modules: list[nn.Module] = []
    seen: set[nn.Module] = {module}
    skip_ignored_subtrees = bool(ignored_classes) and _fsdp2_supports_ignored_params()

    def visit(curr: nn.Module) -> None:
        for child in curr.children():
            if child in seen:
                continue
            seen.add(child)
            if skip_ignored_subtrees and isinstance(child, ignored_classes):
                continue
            spec = boundaries.get(child)
            if spec is not None:
                ordered_modules.append(child)
                if spec.wrap_mode is not _WrapMode.INDIVIDUAL:
                    continue
            elif is_base_target(child):
                ordered_modules.append(child)
            visit(child)

    visit(module)

    if specs and index is not None:
        wrapped = set(ordered_modules)
        for wrapped_module in ordered_modules:
            index.require_unique_path(wrapped_module)
        _validate_parameter_owners(
            module,
            wrapped,
            boundaries,
            ignored_classes,
            check_mixed_requires_grad=False,
            ignored_params=ignored_params,
            allow_mixed_frozen_dtype=allow_mixed_frozen_dtype,
            ignored_classes_own_params=False,
        )
        for boundary_module, spec in boundaries.items():
            get_logger().info(
                f"[FSDP2] Wrapper {spec.name}: scope={index.require_unique_path(boundary_module)}, wrap_mode={spec.wrap_mode.value}, policy={spec.policy_name or 'default'}"
            )

    units = tuple(
        (
            submodule,
            boundaries[submodule].mixed_precision
            if submodule in boundaries
            and boundaries[submodule].mixed_precision is not None
            else root_mp_policy,
        )
        for submodule in reversed(ordered_modules)
    )
    return FSDP2Plan(
        units=units,
        root_mp_policy=root_mp_policy,
        ignored_params=ignored_params,
    )

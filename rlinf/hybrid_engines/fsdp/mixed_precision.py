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

import warnings
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import partial
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn
from omegaconf import DictConfig
from packaging import version
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import CustomPolicy
from torch.distributed.utils import _apply_to_tensors, _cast_forward_inputs
from torch.utils.hooks import RemovableHandle

from rlinf.hybrid_engines.fsdp import MixedPrecisionPolicy
from rlinf.utils.fsdp_config import (
    _parse_wrapper_config,
    _WrapMode,
    _WrapperSpec,
    build_global_fsdp2_mixed_precision,
)
from rlinf.utils.fsdp_config import build_mixed_precision as build_mixed_precision
from rlinf.utils.logging import get_logger
from rlinf.utils.precision import torch_dtype_from_precision

AutoWrapPolicy = Callable[..., bool]


@dataclass(frozen=True)
class FSDP2Plan:
    """Resolved inside-out FSDP2 sharding units and root policy."""

    units: tuple[tuple[nn.Module, MixedPrecisionPolicy], ...]
    root_mp_policy: MixedPrecisionPolicy
    ignored_params: frozenset[nn.Parameter] = frozenset()


@dataclass(frozen=True)
class _WrapConstraints:
    """Backend-specific parameter and exclusion rules for wrapper validation."""

    check_mixed_requires_grad: bool
    ignored_classes: tuple[type[nn.Module], ...] = ()
    ignored_label: str = "PyTorch's BatchNorm exclusion"
    allow_mixed_frozen_dtype: bool = False
    ignored_params: frozenset[nn.Parameter] = frozenset()
    ignored_classes_own_params: bool = True

    def validate_params(
        self,
        params: list[nn.Parameter] | set[nn.Parameter],
        owner_label: str,
    ) -> None:
        if not _check_uniform_dtype(params, self.allow_mixed_frozen_dtype):
            raise ValueError(f"{owner_label} requires uniform original parameter dtype")
        if (
            self.check_mixed_requires_grad
            and len({param.requires_grad for param in params}) != 1
        ):
            raise ValueError(
                f"{owner_label}: mixed requires_grad needs use_orig_params=true"
            )


def _normalize_wrap_targets(value: Any) -> list[Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        return list(value)
    return [value]


def _resolve_base_wrap_targets(
    module: nn.Module,
    wrap_policy_config: Mapping[str, Any],
) -> tuple[bool, list[Any] | None, Any, list[Any] | None]:
    """Extract custom or model-default FSDP wrap targets without mutating model attributes."""
    use_custom_wrap_policy = any(
        key in wrap_policy_config
        for key in (
            "transformer_layer_cls_to_wrap",
            "module_classes_to_wrap",
            "no_split_names",
        )
    )
    if use_custom_wrap_policy:
        return (
            True,
            _normalize_wrap_targets(
                wrap_policy_config.get("transformer_layer_cls_to_wrap")
            ),
            wrap_policy_config.get("module_classes_to_wrap"),
            _normalize_wrap_targets(wrap_policy_config.get("no_split_names")),
        )

    if hasattr(module, "language_model"):
        lm_targets = _normalize_wrap_targets(
            getattr(module.language_model, "_no_split_modules", None)
        )
        visual_targets = (
            _normalize_wrap_targets(getattr(module.visual, "_no_split_modules", None))
            if hasattr(module, "visual")
            else None
        )
        if lm_targets is None and visual_targets is None:
            transformer_layer_cls_to_wrap = None
        else:
            transformer_layer_cls_to_wrap = [
                *(lm_targets or []),
                *(visual_targets or []),
            ]
    else:
        transformer_layer_cls_to_wrap = _normalize_wrap_targets(
            getattr(module, "_no_split_modules", None)
        )

    no_split_names = _normalize_wrap_targets(getattr(module, "_no_split_names", None))
    return False, transformer_layer_cls_to_wrap, None, no_split_names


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


def _torch_version_at_least(min_version: str) -> bool:
    """Return whether the installed PyTorch version is at least ``min_version``."""
    return version.parse(torch.__version__) >= version.parse(min_version)


def _check_uniform_dtype(
    params: list[nn.Parameter] | set[nn.Parameter],
    allow_mixed_frozen: bool,
) -> bool:
    if not params:
        return True
    checked = (
        [param for param in params if param.requires_grad]
        if allow_mixed_frozen
        else params
    )
    if not checked:
        return True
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
    constraints: _WrapConstraints,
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
        if isinstance(module, constraints.ignored_classes):
            raise ValueError(
                f"Wrapper {spec.name!r}: {constraints.ignored_label} would split the requested group"
            )
    params = list(scope.parameters())
    if not params:
        raise ValueError(f"Wrapper {spec.name!r}: group has no parameters")
    constraints.validate_params(params, f"Wrapper {spec.name!r}")


def _resolve_boundaries(
    index: _ModuleIndex,
    specs: tuple[_WrapperSpec, ...],
    constraints: _WrapConstraints,
) -> dict[nn.Module, _WrapperSpec]:
    """Resolve explicit boundaries and reject contradictory definitions."""
    boundaries: dict[nn.Module, _WrapperSpec] = {}
    for spec in specs:
        selected = index.select(spec)
        if spec.wrap_mode is _WrapMode.COMBINED:
            scope = _resolve_combined_scope(spec, selected)
            _validate_group_scope(index, spec, scope, selected, constraints)
            selected = {scope}
        for path in sorted(selected):
            if spec.wrap_mode is _WrapMode.SUBTREE:
                _validate_group_scope(index, spec, path, {path}, constraints)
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
                isinstance(index.by_path[anc], constraints.ignored_classes)
                for anc in ancestor_paths
            ):
                raise ValueError(
                    f"Module {path!r} is subject to {constraints.ignored_label}; explicit wrappers are unsupported"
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
    constraints: _WrapConstraints,
) -> None:
    """Validate the parameters each final wrapper owns, excluding child wrappers."""
    owners: dict[nn.Parameter, nn.Module] = {}
    params_by_owner: dict[nn.Module, set[nn.Parameter]] = defaultdict(set)

    def visit(module: nn.Module, owner: nn.Module) -> None:
        if module in wrapped or (
            constraints.ignored_classes_own_params
            and isinstance(module, constraints.ignored_classes)
        ):
            owner = module
        for param in module.parameters(recurse=False):
            if param in constraints.ignored_params:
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
        constraints.validate_params(params, f"FSDP wrapper {name!r}")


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
    constraints = _WrapConstraints(
        check_mixed_requires_grad=not config.get("use_orig_params", False),
        ignored_classes=tuple(default_mp._module_classes_to_ignore),
    )
    boundaries = _resolve_boundaries(index, specs, constraints)
    wrapped = _collect_wrapped_modules(model, boundaries, base_policy)
    for module in wrapped:
        index.require_unique_path(module)
    _validate_parameter_owners(model, wrapped, boundaries, constraints)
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
    (
        use_custom_wrap_policy,
        fsdp_transformer_layer_cls_to_wrap,
        module_classes_to_wrap,
        no_split_names,
    ) = _resolve_base_wrap_targets(module, wrap_policy_config)
    if not use_custom_wrap_policy and not specs and not no_split_names:
        assert (
            fsdp_transformer_layer_cls_to_wrap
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
    ignored_classes: tuple[type[nn.Module], ...] = ()
    ignored_params: frozenset[nn.Parameter] = frozenset()
    if ignored_module_classes:
        if _torch_version_at_least("2.7.0"):
            ignored_classes = tuple(
                _resolve_module_classes_to_wrap(module, ignored_module_classes)
            )
            ignored_params = frozenset(
                param
                for sub in module.modules()
                if isinstance(sub, ignored_classes)
                for param in sub.parameters()
            )
        else:
            warnings.warn(
                "ignored_module_classes is configured but the current PyTorch version "
                "does not support ignored_params in FSDP2 fully_shard; the setting will "
                "be ignored. Upgrade to PyTorch >= 2.7 for this feature.",
                UserWarning,
                stacklevel=2,
            )

    constraints = _WrapConstraints(
        check_mixed_requires_grad=False,
        ignored_classes=ignored_classes,
        ignored_label="ignored_module_classes",
        allow_mixed_frozen_dtype=_torch_version_at_least("2.8.0"),
        ignored_params=ignored_params,
        ignored_classes_own_params=False,
    )
    index = _ModuleIndex(module) if specs else None
    boundaries = (
        _resolve_boundaries(index, specs, constraints) if index is not None else {}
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

    def visit(curr: nn.Module) -> None:
        for child in curr.children():
            if child in seen:
                continue
            seen.add(child)
            if ignored_classes and isinstance(child, ignored_classes):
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

    if index is not None:
        wrapped = set(ordered_modules)
        for wrapped_module in ordered_modules:
            index.require_unique_path(wrapped_module)
        _validate_parameter_owners(module, wrapped, boundaries, constraints)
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


def normalize_fsdp_strategy(fsdp_cfg: Mapping | None) -> str:
    """Return the normalized FSDP strategy name from ``fsdp_config``."""
    return str((fsdp_cfg or {}).get("strategy", "fsdp")).lower()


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
    from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy

    fsdp_cfg = actor_cfg.get("fsdp_config") or {}
    mp_cfg = fsdp_cfg.get("mixed_precision") or {}
    default_mp = build_mixed_precision(
        {
            **dict(mp_cfg),
            "cast_forward_inputs": mp_cfg.get("cast_forward_inputs", True),
            "cast_root_forward_inputs": mp_cfg.get("cast_root_forward_inputs", True),
        }
    )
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

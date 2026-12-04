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

"""Named FSDP1 wrapper boundaries and mixed precision policies."""

from collections import defaultdict
from fnmatch import fnmatchcase
from functools import partial
from typing import Callable, Mapping

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import CustomPolicy
from torch.distributed.utils import _cast_forward_inputs
from torch.utils._pytree import tree_map

from rlinf.hybrid_engines.fsdp.utils import (
    _resolve_module_classes_to_wrap,
    get_fsdp_wrap_policy,
    plan_fsdp2,
)
from rlinf.utils.fsdp_config import _parse_wrapper_config, _WrapMode, _WrapperSpec
from rlinf.utils.fsdp_config import build_mixed_precision as build_mixed_precision
from rlinf.utils.logging import get_logger

AutoWrapPolicy = Callable[..., bool]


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
    use_orig_params: bool,
    ignored_classes: tuple[type[nn.Module], ...],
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
                f"Wrapper {spec.name!r}: BatchNorm exclusion would split the requested group"
            )
    params = list(scope.parameters())
    if not params:
        raise ValueError(f"Wrapper {spec.name!r}: group has no parameters")
    if len({param.dtype for param in params}) != 1:
        raise ValueError(
            f"Wrapper {spec.name!r}: FSDP1 groups require uniform original parameter dtype"
        )
    if not use_orig_params and len({param.requires_grad for param in params}) != 1:
        raise ValueError(
            f"Wrapper {spec.name!r}: mixed requires_grad needs use_orig_params=true"
        )


def _resolve_boundaries(
    index: _ModuleIndex,
    specs: tuple[_WrapperSpec, ...],
    use_orig_params: bool,
    ignored_classes: tuple[type[nn.Module], ...],
) -> dict[nn.Module, _WrapperSpec]:
    """Resolve explicit boundaries and reject contradictory definitions."""
    boundaries: dict[nn.Module, _WrapperSpec] = {}
    for spec in specs:
        selected = index.select(spec)
        if spec.wrap_mode is _WrapMode.COMBINED:
            scope = _resolve_combined_scope(spec, selected)
            _validate_group_scope(
                index, spec, scope, selected, use_orig_params, ignored_classes
            )
            selected = {scope}
        for path in sorted(selected):
            if spec.wrap_mode is _WrapMode.SUBTREE:
                _validate_group_scope(
                    index, spec, path, {path}, use_orig_params, ignored_classes
                )
            module = index.by_path[path]
            index.require_unique_path(module)
            if type(module).forward is nn.Module.forward:
                raise ValueError(
                    f"Module {path!r} has no forward execution boundary; select its executable parent or children"
                )
            if module in boundaries:
                raise ValueError(f"Multiple wrapper definitions match module {path!r}")
            if isinstance(module, ignored_classes):
                raise ValueError(
                    f"Module {path!r} is subject to PyTorch's BatchNorm exclusion; explicit wrappers are unsupported"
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
    use_orig_params: bool,
) -> None:
    """Validate the parameters each final wrapper owns, excluding child wrappers."""
    owners: dict[nn.Parameter, nn.Module] = {}
    params_by_owner: dict[nn.Module, set[nn.Parameter]] = defaultdict(set)

    def visit(module: nn.Module, owner: nn.Module) -> None:
        if module in wrapped or isinstance(module, ignored_classes):
            owner = module
        for param in module.parameters(recurse=False):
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
        if len({param.dtype for param in params}) != 1:
            raise ValueError(
                f"FSDP wrapper {name!r} requires uniform original parameter dtype"
            )
        if not use_orig_params and len({param.requires_grad for param in params}) != 1:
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
    specs = _parse_wrapper_config(config)
    if not specs:
        return base_policy
    index = _ModuleIndex(model)
    # PyTorch adds these boundaries itself and discards their MP overrides.
    ignored_classes = tuple(default_mp._module_classes_to_ignore)
    boundaries = _resolve_boundaries(
        index, specs, config.get("use_orig_params", False), ignored_classes
    )
    wrapped = _collect_wrapped_modules(model, boundaries, base_policy)
    for module in wrapped:
        index.require_unique_path(module)
    _validate_parameter_owners(
        model,
        wrapped,
        boundaries,
        ignored_classes,
        config.get("use_orig_params", False),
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


def resolve_mixed_precision(
    model: nn.Module, actor_cfg: DictConfig
) -> tuple[MixedPrecision, AutoWrapPolicy | CustomPolicy | None]:
    """Resolve the root FSDP1 mixed-precision and auto-wrap policies."""
    fsdp_cfg = actor_cfg.fsdp_config
    mp_cfg = fsdp_cfg.mixed_precision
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
        is_lora=actor_cfg.model.is_lora,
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


def _first_floating_dtype(value) -> torch.dtype | None:
    if isinstance(value, torch.Tensor):
        return value.dtype if value.is_floating_point() else None
    if isinstance(value, (tuple, list)):
        for item in value:
            dtype = _first_floating_dtype(item)
            if dtype is not None:
                return dtype
    elif isinstance(value, Mapping):
        for item in value.values():
            dtype = _first_floating_dtype(item)
            if dtype is not None:
                return dtype
    return None


def _register_ignored_class_hooks(module: nn.Module) -> None:
    """Mirror FSDP1's full-precision pre/post casts without mutating global state."""
    input_dtype: list[torch.dtype | None] = [None]

    def pre_hook(_module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        dtype = _first_floating_dtype(args)
        if dtype is None:
            dtype = _first_floating_dtype(kwargs)
        input_dtype[0] = dtype
        return _cast_forward_inputs(torch.float32, *args, **kwargs)

    def post_hook(_module: nn.Module, _args: tuple, output):
        orig_dtype = input_dtype[0]
        input_dtype[0] = None
        if orig_dtype is None:
            return output
        return _cast_forward_inputs(orig_dtype, output)[0][0]

    module.register_forward_pre_hook(pre_hook, prepend=True, with_kwargs=True)
    module.register_forward_hook(post_hook)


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


def _cast_fp_tensor(dtype: torch.dtype, value):
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        return value.to(dtype=dtype) if value.dtype != dtype else value
    return value


def _cast_fsdp2_inputs(
    dtype: torch.dtype, _module: nn.Module, args: tuple, kwargs: dict
) -> tuple[tuple, dict]:
    cast_fn = partial(_cast_fp_tensor, dtype)
    return tree_map(cast_fn, args), tree_map(cast_fn, kwargs)


def _cast_fsdp2_outputs(dtype: torch.dtype, _module: nn.Module, _args: tuple, output):
    return tree_map(partial(_cast_fp_tensor, dtype), output)


def _apply_fsdp1_mixed_precision(model: nn.Module, actor_cfg: DictConfig) -> None:
    default_mp, auto_wrap = resolve_mixed_precision(model, actor_cfg)
    policies, ignored_modules = _collect_rollout_policies(model, default_mp, auto_wrap)

    owned_params: dict[nn.Module, list[nn.Parameter]] = defaultdict(list)
    owned_buffers: dict[nn.Module, list[torch.Tensor]] = defaultdict(list)
    seen_params: set[int] = set()
    seen_buffers: set[int] = set()

    def collect_owned(module: nn.Module, owner: nn.Module) -> None:
        if module in policies:
            owner = module
        for child in module.children():
            collect_owned(child, owner)
        for param in module.parameters(recurse=False):
            if id(param) not in seen_params:
                seen_params.add(id(param))
                owned_params[owner].append(param)
        for buf in module.buffers(recurse=False):
            if id(buf) not in seen_buffers:
                seen_buffers.add(id(buf))
                owned_buffers[owner].append(buf)

    collect_owned(model, model)

    for owner, policy in policies.items():
        if policy.param_dtype is not None:
            for param in owned_params[owner]:
                if param.is_floating_point() and param.dtype != policy.param_dtype:
                    param.data = param.data.to(dtype=policy.param_dtype)
        if policy.buffer_dtype is not None:
            for buf in owned_buffers[owner]:
                if buf.is_floating_point() and buf.dtype != policy.buffer_dtype:
                    buf.data = buf.data.to(dtype=policy.buffer_dtype)

    for owner, policy in policies.items():
        if owner in ignored_modules:
            _register_ignored_class_hooks(owner)
        elif (
            owner is not model
            and owned_params[owner]
            and policy.cast_forward_inputs
            and policy.param_dtype is not None
        ):
            owner.register_forward_pre_hook(
                partial(_cast_module_inputs, policy.param_dtype),
                prepend=True,
                with_kwargs=True,
            )


def _apply_fsdp2_mixed_precision(model: nn.Module, actor_cfg: DictConfig) -> None:
    plan = plan_fsdp2(model, actor_cfg.fsdp_config)
    mp_policy = plan.mp_policy

    seen_params: set[int] = set()
    # Child fully_shard calls do not receive ignored_params; only root does.
    for submodule in plan.submodules:
        for param in submodule.parameters():
            if id(param) in seen_params:
                continue
            seen_params.add(id(param))
            if (
                mp_policy.param_dtype is not None
                and param.is_floating_point()
                and param.dtype != mp_policy.param_dtype
            ):
                param.data = param.data.to(dtype=mp_policy.param_dtype)

    for param in model.parameters():
        if id(param) in seen_params:
            continue
        seen_params.add(id(param))
        if param in plan.ignored_params:
            continue
        if (
            mp_policy.param_dtype is not None
            and param.is_floating_point()
            and param.dtype != mp_policy.param_dtype
        ):
            param.data = param.data.to(dtype=mp_policy.param_dtype)

    # PyTorch FSDP2 casts inputs/outputs unconditionally on every sharded module.
    for submodule in plan.submodules:
        if mp_policy.cast_forward_inputs and mp_policy.param_dtype is not None:
            submodule.register_forward_pre_hook(
                partial(_cast_fsdp2_inputs, mp_policy.param_dtype),
                prepend=True,
                with_kwargs=True,
            )
        if mp_policy.output_dtype is not None:
            submodule.register_forward_hook(
                partial(_cast_fsdp2_outputs, mp_policy.output_dtype),
            )


@torch.no_grad()
def apply_mixed_precision(model: nn.Module, actor_cfg: DictConfig) -> None:
    """Mirror an FSDP1 or FSDP2 actor's mixed-precision policies onto an unsharded model.

    Build ``model`` with the actor's original parameter dtypes and call this
    before weight synchronization. Rollout policies invoke task methods rather
    than ``model.forward``, so callers requiring exact root parity should keep
    root input/output casting disabled in ``actor_cfg.fsdp_config.mixed_precision``.
    """
    strategy = str(actor_cfg.fsdp_config.get("strategy", "fsdp")).lower()
    if strategy == "fsdp":
        _apply_fsdp1_mixed_precision(model, actor_cfg)
    elif strategy == "fsdp2":
        _apply_fsdp2_mixed_precision(model, actor_cfg)
    else:
        raise ValueError(
            f"Unsupported FSDP strategy for apply_mixed_precision: {strategy!r}."
        )

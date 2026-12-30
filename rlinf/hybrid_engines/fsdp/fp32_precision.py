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

"""FSDP2 FP32 precision planning and FP32 residual-stream management.

Centralizes all FSDP2 mixed-precision boundary decisions into a single
upfront :class:`FSDP2PrecisionPlan` computed without side effects before
mutating module configs, installing autocast wrappers, or calling
``fully_shard``:

1. Expands non-callable containers (``nn.ModuleList`` / ``nn.ModuleDict``) in
   ``fp32_modules`` to their callable children (rejecting empty containers and
   ``ParameterList`` / ``ParameterDict`` targets) so ``fully_shard`` never
   wraps container modules that do not implement ``forward``.
2. Drops ``cast_forward_inputs=False`` on the root ``fully_shard(model)`` unit
   when ``fp32_modules`` is non-empty and ``mp_policy.param_dtype`` is lower
   precision so FP32 inputs (e.g. ``pixel_values``) reach FP32 subtrees
   unquantized, while ensuring non-FP32 input-consuming subtrees (e.g. BF16
   vision towers, respecting ``ignored_params`` and skipping non-callable
   containers) still receive ``mp_policy`` with ``cast_forward_inputs=True``.
3. Preserves pure FP32 across consecutive FP32 ``ModuleList`` blocks and
   ``final_norm -> lm_head`` pairs, while always casting FP32 units nested
   inside a lower-precision sharded block (e.g. ``linear_attn.norm``,
   ``q_norm``, ``q_proj``) back to ``param_dtype`` so sibling BF16 ops never
   hit mixed-dtype errors even when ``fp32_residual=True``.
4. Defers deep-copied SDPA attention config isolation and autocast wrapping
   until after all target and tied-parameter validations succeed.
5. Scopes ``fp32_residual`` downcast hooks by **consumer** precision across all
   parents (enclosing decoder layer for layer norms, every consuming parent for
   ``rotary_emb``, and ``lm_head`` for ``final_norm``).
"""

from __future__ import annotations

import copy
import functools
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import torch
from torch.distributed.device_mesh import DeviceMesh

from rlinf.hybrid_engines.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    fully_shard,
)
from rlinf.scheduler import Worker
from rlinf.utils.precision import matches_fp32_module, normalize_fp32_modules

_FP32_RESIDUAL_LAYER_NORM_ATTRS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "ln_1",
    "ln_2",
)
_FP32_RESIDUAL_FINAL_NORM_ATTRS = ("norm", "final_layernorm", "ln_f")
_FP32_RESIDUAL_ROTARY_ATTRS = ("rotary_emb", "rotary_emb_local", "rotary_pos_emb")
_FP32_RESIDUAL_BUILTIN_NORM_TYPES = (torch.nn.LayerNorm, torch.nn.RMSNorm)
_NON_CALLABLE_CONTAINER_TYPES = (torch.nn.ModuleList, torch.nn.ModuleDict)
_UNSHARDABLE_PARAM_CONTAINER_TYPES = (
    torch.nn.ParameterList,
    torch.nn.ParameterDict,
)


@dataclass(frozen=True)
class FSDP2ShardUnit:
    """One callable submodule scheduled for ``fully_shard`` in the precision plan."""

    name: str
    module: torch.nn.Module
    mp_policy: Optional[MixedPrecisionPolicy]
    tag: str


@dataclass(frozen=True)
class FSDP2PrecisionPlan:
    """Validated FSDP2 sharding, autocast, and SDPA-config plan for a model."""

    shard_units: tuple[FSDP2ShardUnit, ...]
    root_mp_policy: Optional[MixedPrecisionPolicy]
    autocast_disabled_modules: tuple[torch.nn.Module, ...]
    sdpa_config_updates: tuple[tuple[torch.nn.Module, bool], ...]


def _resolve_fp32_residual_backbone(module: torch.nn.Module) -> torch.nn.Module:
    """Locate the text transformer backbone whose residual stream runs in FP32."""
    cur = module
    for _ in range(4):
        lm = getattr(cur, "language_model", None)
        if isinstance(lm, torch.nn.Module):
            cur = lm
            continue
        child = getattr(cur, "model", None)
        if isinstance(child, torch.nn.Module) and not any(
            hasattr(cur, attr) for attr in ("layers", "h", "blocks")
        ):
            cur = child
            continue
        break
    return cur


def _find_input_embeddings_module(
    module: torch.nn.Module,
) -> Optional[torch.nn.Module]:
    """Return the model's input embedding module if exposed via ``get_input_embeddings``."""
    inner = module
    if not hasattr(inner, "get_input_embeddings") and isinstance(
        getattr(module, "model", None), torch.nn.Module
    ):
        inner = module.model
    get_embed = getattr(inner, "get_input_embeddings", None)
    embed = get_embed() if callable(get_embed) else None
    return embed if isinstance(embed, torch.nn.Module) else None


def _find_output_embeddings_module(
    module: torch.nn.Module,
) -> Optional[torch.nn.Module]:
    """Return the model's output LM head module if exposed via ``get_output_embeddings``."""
    get_head = getattr(module, "get_output_embeddings", None)
    head = get_head() if callable(get_head) else None
    return head if isinstance(head, torch.nn.Module) else None


def _find_first_tensor_device(obj: Any) -> Optional[torch.device]:
    """Return the device of the first tensor inside nested args/kwargs."""
    if torch.is_tensor(obj):
        return obj.device
    if isinstance(obj, (tuple, list)):
        for item in obj:
            dev = _find_first_tensor_device(item)
            if dev is not None:
                return dev
    elif isinstance(obj, dict):
        for item in obj.values():
            dev = _find_first_tensor_device(item)
            if dev is not None:
                return dev
    return None


def _wrap_fp32_disable_autocast(submodule: torch.nn.Module) -> None:
    """Run ``submodule.forward`` outside AMP autocast so FP32 modules stay FP32."""
    if getattr(submodule, "_rlinf_fp32_autocast_disabled", False):
        return
    orig_forward = submodule.forward

    @functools.wraps(orig_forward)
    def _fp32_forward(*args, **kwargs):
        dev = _find_first_tensor_device(args)
        if dev is None:
            dev = _find_first_tensor_device(kwargs)
        if dev is not None:
            dev_type = dev.type
        else:
            first_param = next(submodule.parameters(), None)
            dev_type = (
                first_param.device.type
                if first_param is not None
                else (Worker.torch_device_type or "cpu")
            )
        ctx = (
            nullcontext()
            if dev_type == "meta"
            else torch.amp.autocast(device_type=dev_type, enabled=False)
        )
        with ctx:
            return orig_forward(*args, **kwargs)

    submodule.forward = _fp32_forward
    submodule._rlinf_fp32_autocast_disabled = True


def _cast_output_dtype(output: Any, dtype: torch.dtype) -> Any:
    if torch.is_tensor(output):
        return output.to(dtype=dtype) if output.is_floating_point() else output
    if isinstance(output, tuple):
        return tuple(_cast_output_dtype(item, dtype) for item in output)
    return output


def uninstall_fp32_residual_stream(module: torch.nn.Module) -> None:
    """Remove hooks installed by :func:`install_fp32_residual_stream` (for rollback)."""
    for handle in getattr(module, "_rlinf_fp32_residual_handles", ()):
        handle.remove()
    for norm_mod in getattr(module, "_rlinf_fp32_residual_tagged_norms", ()):
        norm_mod._rlinf_fp32_residual_norm_hooked = False
    for rot_mod in getattr(module, "_rlinf_fp32_residual_tagged_rotary", ()):
        rot_mod._rlinf_fp32_residual_rotary_hooked = False
    for attr in (
        "_rlinf_fp32_residual_installed",
        "_rlinf_fp32_residual_builtin_norms",
        "_rlinf_fp32_residual_text_backbone",
        "_rlinf_fp32_residual_handles",
        "_rlinf_fp32_residual_tagged_norms",
        "_rlinf_fp32_residual_tagged_rotary",
    ):
        if hasattr(module, attr):
            delattr(module, attr)


def install_fp32_residual_stream(
    module: torch.nn.Module,
    compute_dtype: torch.dtype = torch.bfloat16,
    fp32_modules: Optional[Iterable[str]] = None,
) -> set[torch.nn.Module]:
    """Keep the residual stream in FP32 while running layer projections in ``compute_dtype``.

    Promotes token embeddings to FP32, casts transformer block norms and final
    backbone norm outputs to ``compute_dtype`` so linear projections match
    ``param_dtype`` when FSDP2 sets ``cast_forward_inputs=False``, and attaches
    instance-scoped forward hooks to text ``rotary_emb`` modules so rotary
    ``(cos, sin)`` stay in ``compute_dtype`` without mutating module globals.

    Downcast hooks are skipped strictly according to **consumer** precision:
    - Layer norms skip downcasting only when their enclosing decoder layer is
      in ``fp32_modules`` (so targeting e.g. ``input_layernorm`` alone still
      keeps the norm weights in FP32 while feeding ``compute_dtype`` into BF16
      projections).
    - ``final_norm`` skips downcasting only when both ``final_norm`` and
      ``lm_head`` are in ``fp32_modules``.
    - ``rotary_emb`` skips downcasting only when every consuming parent (or,
      for a shared backbone-level ``rotary_emb``, ``text_backbone`` or all
      decoder layers) is in ``fp32_modules``.

    Returns:
        The set of hooked built-in ``LayerNorm`` / ``RMSNorm`` submodules whose
        parameters should remain in FP32 under FSDP2 (excluding norms already
        covered by ``fp32_modules``).
    """
    if getattr(module, "_rlinf_fp32_residual_installed", False):
        return set(getattr(module, "_rlinf_fp32_residual_builtin_norms", ()))

    fp32_targets = normalize_fp32_modules(
        fp32_modules,
        field_name="fsdp_config.mixed_precision.fp32_modules",
    )

    inner = module
    if not hasattr(inner, "get_input_embeddings") and isinstance(
        getattr(module, "model", None), torch.nn.Module
    ):
        inner = module.model

    embed = _find_input_embeddings_module(module)
    if embed is None:
        raise ValueError(
            "fp32_residual=True requires the model to expose get_input_embeddings()."
        )

    mod_to_full_names: dict[torch.nn.Module, list[str]] = {}
    if fp32_targets:
        for full_name, sub in module.named_modules(remove_duplicate=False):
            if full_name:
                mod_to_full_names.setdefault(sub, []).append(full_name)

    def _is_in_fp32_modules(sub: torch.nn.Module) -> bool:
        if not fp32_targets:
            return False
        return any(
            matches_fp32_module(full_name, fp32_targets)
            for full_name in mod_to_full_names.get(sub, ())
        )

    registered_handles: list[Any] = []
    tagged_norms: list[torch.nn.Module] = []
    tagged_rotary: list[torch.nn.Module] = []

    registered_handles.append(
        embed.register_forward_hook(
            lambda _m, _args, out: _cast_output_dtype(out, torch.float32)
        )
    )

    builtin_norms: set[torch.nn.Module] = set()
    text_backbone = _resolve_fp32_residual_backbone(inner)
    if compute_dtype != torch.float32:
        found_layer_norms = 0
        decoder_layers: list[torch.nn.Module] = []
        for submodule in text_backbone.modules():
            layer_has_norm = False
            for norm_attr in _FP32_RESIDUAL_LAYER_NORM_ATTRS:
                norm_mod = getattr(submodule, norm_attr, None)
                if not isinstance(norm_mod, torch.nn.Module):
                    continue
                layer_has_norm = True
                found_layer_norms += 1
                if _is_in_fp32_modules(submodule):
                    continue
                if not getattr(norm_mod, "_rlinf_fp32_residual_norm_hooked", False):
                    registered_handles.append(
                        norm_mod.register_forward_hook(
                            lambda _m, _args, out, dt=compute_dtype: _cast_output_dtype(
                                out, dt
                            )
                        )
                    )
                    norm_mod._rlinf_fp32_residual_norm_hooked = True
                    tagged_norms.append(norm_mod)
            if layer_has_norm:
                decoder_layers.append(submodule)

        # Cast the final language-model norm output back to compute_dtype so
        # lm_head and Fp32HeadLogProbs receive bf16 matching lm_head.weight,
        # skipping only when both final_norm and lm_head are in fp32_modules.
        lm_head_mod = _find_output_embeddings_module(module)
        lm_head_in_fp32 = isinstance(
            lm_head_mod, torch.nn.Module
        ) and _is_in_fp32_modules(lm_head_mod)
        found_final_norms = 0
        final_norm_parents = [text_backbone]
        if inner is not text_backbone:
            final_norm_parents.append(inner)
        for parent in final_norm_parents:
            for norm_attr in _FP32_RESIDUAL_FINAL_NORM_ATTRS:
                final_norm = getattr(parent, norm_attr, None)
                if not isinstance(final_norm, torch.nn.Module):
                    continue
                found_final_norms += 1
                if _is_in_fp32_modules(final_norm) and lm_head_in_fp32:
                    continue
                if not getattr(final_norm, "_rlinf_fp32_residual_norm_hooked", False):
                    registered_handles.append(
                        final_norm.register_forward_hook(
                            lambda _m, _args, out, dt=compute_dtype: _cast_output_dtype(
                                out, dt
                            )
                        )
                    )
                    final_norm._rlinf_fp32_residual_norm_hooked = True
                    tagged_norms.append(final_norm)
            if found_final_norms > 0:
                break

        if found_layer_norms == 0 or found_final_norms == 0:
            for handle in registered_handles:
                handle.remove()
            for norm_mod in tagged_norms:
                norm_mod._rlinf_fp32_residual_norm_hooked = False
            raise ValueError(
                "fp32_residual=True is not supported for architecture "
                f"{type(module).__name__} (backbone {type(text_backbone).__name__}): "
                f"matched {found_layer_norms} layer norm(s) and "
                f"{found_final_norms} final norm(s)."
            )

        # Keep rotary (cos, sin) in compute_dtype via instance-scoped forward
        # hooks on text rotary_emb submodules unless every consuming parent of
        # that rotary_emb runs in FP32. Collect all parents to handle aliased
        # rotary_emb instances shared across multiple modules.
        parents_of: dict[torch.nn.Module, list[torch.nn.Module]] = {}
        for parent_mod in text_backbone.modules():
            for child_mod in parent_mod.children():
                parents_of.setdefault(child_mod, []).append(parent_mod)
        all_decoder_layers_in_fp32 = bool(decoder_layers) and all(
            _is_in_fp32_modules(layer) for layer in decoder_layers
        )
        for name, submodule in text_backbone.named_modules():
            attr_name = name.rsplit(".", 1)[-1]
            if attr_name not in _FP32_RESIDUAL_ROTARY_ATTRS:
                continue
            parents = parents_of.get(submodule, ())
            if not parents:
                consumers_all_fp32 = (
                    _is_in_fp32_modules(text_backbone) or all_decoder_layers_in_fp32
                )
            else:
                consumers_all_fp32 = all(
                    (
                        _is_in_fp32_modules(text_backbone) or all_decoder_layers_in_fp32
                        if parent is text_backbone
                        else _is_in_fp32_modules(parent)
                    )
                    for parent in parents
                )
            if consumers_all_fp32:
                continue
            if not getattr(submodule, "_rlinf_fp32_residual_rotary_hooked", False):
                registered_handles.append(
                    submodule.register_forward_hook(
                        lambda _m, _args, out, dt=compute_dtype: _cast_output_dtype(
                            out, dt
                        )
                    )
                )
                submodule._rlinf_fp32_residual_rotary_hooked = True
                tagged_rotary.append(submodule)

        builtin_norms = {
            norm_mod
            for norm_mod in tagged_norms
            if isinstance(norm_mod, _FP32_RESIDUAL_BUILTIN_NORM_TYPES)
            and not _is_in_fp32_modules(norm_mod)
        }

    module._rlinf_fp32_residual_installed = True
    module._rlinf_fp32_residual_builtin_norms = frozenset(builtin_norms)
    # Store inside a 1-tuple so nn.Module.__setattr__ never registers
    # text_backbone in module._modules (which would duplicate state_dict keys
    # and create a self-cycle when text_backbone is module).
    module._rlinf_fp32_residual_text_backbone = (text_backbone,)
    module._rlinf_fp32_residual_handles = tuple(registered_handles)
    module._rlinf_fp32_residual_tagged_norms = tuple(tagged_norms)
    module._rlinf_fp32_residual_tagged_rotary = tuple(tagged_rotary)
    return builtin_norms


def get_fp32_residual_text_modules(
    module: torch.nn.Module,
) -> set[torch.nn.Module]:
    """Return the text-backbone submodule set managed by ``install_fp32_residual_stream``."""
    ref = getattr(module, "_rlinf_fp32_residual_text_backbone", None)
    text_backbone = ref[0] if isinstance(ref, tuple) and ref else ref
    if isinstance(text_backbone, torch.nn.Module):
        return set(text_backbone.modules())
    return set()


def _iter_callable_fp32_units(
    root_name: str, submodule: torch.nn.Module
) -> list[tuple[str, torch.nn.Module]]:
    """Expand ``ModuleList`` / ``ModuleDict`` targets into callable FSDP2 units."""
    if isinstance(submodule, _UNSHARDABLE_PARAM_CONTAINER_TYPES):
        raise ValueError(
            f"fsdp_config.mixed_precision.fp32_modules target {root_name!r} "
            f"is a {type(submodule).__name__} container without forward() and "
            "cannot be sharded separately under FSDP2; target its enclosing "
            "callable module instead."
        )
    if not isinstance(submodule, _NON_CALLABLE_CONTAINER_TYPES):
        return [(root_name, submodule)]
    units: list[tuple[str, torch.nn.Module]] = []
    for child_name, child in submodule.named_children():
        units.extend(_iter_callable_fp32_units(f"{root_name}.{child_name}", child))
    return units


def _validate_no_cross_boundary_tied_params(
    name: str,
    submodule: torch.nn.Module,
    param_owners: dict[int, set[torch.nn.Module]],
) -> None:
    subtree_mods = set(submodule.modules())
    for param in submodule.parameters():
        if param_owners.get(id(param), set()) - subtree_mods:
            raise ValueError(
                f"fsdp_config.mixed_precision.fp32_modules target {name!r} "
                "cannot be sharded separately under FSDP2 because it shares "
                "tied parameters with modules outside its subtree. Use "
                "actor.use_fp32_head=True for FP32 LM-head computation or "
                "untie weights."
            )


def _has_cross_boundary_tied_params(
    submodule: torch.nn.Module,
    param_owners: dict[int, set[torch.nn.Module]],
) -> bool:
    subtree_mods = set(submodule.modules())
    return any(
        bool(param_owners.get(id(param), set()) - subtree_mods)
        for param in submodule.parameters()
    )


def _subtree_has_ignored_params(
    submodule: torch.nn.Module,
    ignored_param_ids: set[int],
) -> bool:
    if not ignored_param_ids:
        return False
    return any(id(param) in ignored_param_ids for param in submodule.parameters())


def _has_unsharded_floating_params(
    submodule: torch.nn.Module,
    planned_module_ids: set[int],
    ignored_param_ids: set[int],
) -> bool:
    """Return True if ``submodule`` owns any non-ignored floating param outside planned children."""
    stack: list[torch.nn.Module] = [submodule]
    while stack:
        cur = stack.pop()
        for param in cur.parameters(recurse=False):
            if param.is_floating_point() and id(param) not in ignored_param_ids:
                return True
        for child in cur.children():
            if id(child) not in planned_module_ids:
                stack.append(child)
    return False


def _ancestor_prefixes(name: str) -> list[str]:
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts))]


def build_fsdp2_precision_plan(
    module: torch.nn.Module,
    *,
    transformer_cls_names: set[str],
    custom_module_classes: tuple[type[torch.nn.Module], ...],
    no_split_name_set: set[str],
    wrap_embeddings: bool,
    mp_policy: Optional[MixedPrecisionPolicy],
    fp32_modules: Iterable[str] = (),
    fp32_mp_policy: Optional[MixedPrecisionPolicy] = None,
    residual_fp32_norms: Optional[Iterable[torch.nn.Module]] = None,
    residual_text_modules: Optional[Iterable[torch.nn.Module]] = None,
    fp32_residual: bool = False,
    ignored_params: Optional[Iterable[torch.nn.Parameter]] = None,
) -> FSDP2PrecisionPlan:
    """Build and validate a unified FSDP2 sharding and dtype-boundary plan.

    Performs all target validation, container expansion, tied-parameter checks,
    root ``cast_forward_inputs`` policy derivation, non-FP32 input-boundary
    detection, and nested/exit ``output_dtype`` selection upfront without
    mutating ``module`` or any of its configs.
    """
    fp32_targets = normalize_fp32_modules(
        fp32_modules,
        field_name="fsdp_config.mixed_precision.fp32_modules",
    )
    residual_fp32_norm_set = set(residual_fp32_norms or ())
    residual_text_module_set = set(residual_text_modules or ())
    ignored_param_ids = {id(p) for p in (ignored_params or ())}

    param_owners: dict[int, set[torch.nn.Module]] = {}
    non_fp32_config_ids: set[int] = set()
    for mod_name, sub in module.named_modules(remove_duplicate=False):
        for param in sub.parameters(recurse=False):
            param_owners.setdefault(id(param), set()).add(sub)
        if fp32_targets and fp32_mp_policy is not None:
            if not (mod_name and matches_fp32_module(mod_name, fp32_targets)):
                sub_cfg = getattr(sub, "config", None)
                if sub_cfg is not None:
                    non_fp32_config_ids.add(id(sub_cfg))

    matched_fp32_targets: set[str] = set()
    sdpa_config_updates: list[tuple[torch.nn.Module, bool]] = []

    # Track planned shard tags by module identity; final list is assembled in
    # canonical outermost-first named_modules() order so reversed() shards
    # strictly inside-out with zero duplicates.
    planned_tags: dict[int, str] = {}
    autocast_disabled_ids: set[int] = set()

    for name, submodule in module.named_modules():
        if not name:
            continue
        matched_here = [
            target
            for target in fp32_targets
            if name == target or name.endswith(f".{target}")
        ]
        matched_fp32_targets.update(matched_here)
        is_fp32_root = bool(matched_here)
        is_in_fp32 = bool(fp32_targets) and matches_fp32_module(name, fp32_targets)
        is_residual_fp32_norm = submodule in residual_fp32_norm_set

        if is_in_fp32 and fp32_mp_policy is not None:
            sub_cfg = getattr(submodule, "config", None)
            if sub_cfg is not None:
                sdpa_config_updates.append(
                    (submodule, id(sub_cfg) in non_fp32_config_ids)
                )

        if is_fp32_root and fp32_mp_policy is not None:
            _validate_no_cross_boundary_tied_params(name, submodule, param_owners)
            expanded_units = _iter_callable_fp32_units(name, submodule)
            if not expanded_units:
                raise ValueError(
                    f"fsdp_config.mixed_precision.fp32_modules target {name!r} "
                    f"matched an empty {type(submodule).__name__} container with "
                    "no callable child modules to shard in FP32."
                )
            for unit_name, unit_mod in expanded_units:
                if unit_mod is not submodule:
                    _validate_no_cross_boundary_tied_params(
                        unit_name, unit_mod, param_owners
                    )
                planned_tags[id(unit_mod)] = "fp32"
                autocast_disabled_ids.add(id(unit_mod))
        elif is_residual_fp32_norm:
            autocast_disabled_ids.add(id(submodule))

        # Never shard ModuleList/ModuleDict containers; their callable children
        # are already scheduled above or via standard wrap selectors.
        if isinstance(submodule, _NON_CALLABLE_CONTAINER_TYPES):
            continue

        matches_standard_wrap = (
            submodule.__class__.__name__ in transformer_cls_names
            or (custom_module_classes and isinstance(submodule, custom_module_classes))
            or (
                no_split_name_set
                and getattr(submodule, "_fsdp_wrap_name", None) in no_split_name_set
            )
            or (isinstance(submodule, torch.nn.Embedding) and wrap_embeddings)
            or is_residual_fp32_norm
        )
        if matches_standard_wrap:
            mod_id = id(submodule)
            if fp32_mp_policy is not None and is_in_fp32:
                planned_tags[mod_id] = "fp32"
                autocast_disabled_ids.add(mod_id)
            elif is_residual_fp32_norm:
                planned_tags.setdefault(mod_id, "fp32_residual_norm")
            else:
                planned_tags.setdefault(mod_id, "default")

    if fp32_targets:
        unmatched = [
            target for target in fp32_targets if target not in matched_fp32_targets
        ]
        if unmatched:
            raise ValueError(
                "fsdp_config.mixed_precision.fp32_modules did not match any "
                f"submodule in {type(module).__name__}: {unmatched}."
            )

    # F19: When fp32_modules is non-empty and mp_policy casts forward inputs to
    # a lower precision, root fully_shard(model) must keep
    # cast_forward_inputs=False so FP32 inputs (e.g. VLM pixel_values) reach
    # FP32 subtrees unquantized.
    root_drops_input_cast = bool(
        fp32_targets
        and fp32_mp_policy is not None
        and mp_policy is not None
        and mp_policy.cast_forward_inputs
        and mp_policy.param_dtype is not None
        and mp_policy.param_dtype != torch.float32
    )
    root_mp_policy = (
        MixedPrecisionPolicy(
            param_dtype=mp_policy.param_dtype,
            reduce_dtype=mp_policy.reduce_dtype,
            output_dtype=mp_policy.output_dtype,
            cast_forward_inputs=False,
        )
        if root_drops_input_cast
        else mp_policy
    )

    output_head_mod = _find_output_embeddings_module(module)
    input_embed_mod = _find_input_embeddings_module(module)
    resolved_backbone = (
        _resolve_fp32_residual_backbone(module) if input_embed_mod is not None else None
    )
    if resolved_backbone is not None and not any(
        hasattr(resolved_backbone, attr) for attr in ("layers", "h", "blocks")
    ):
        resolved_backbone = None

    name_by_id: dict[int, str] = {}
    mod_by_name: dict[str, torch.nn.Module] = {}
    for name, sub in module.named_modules():
        if name:
            name_by_id[id(sub)] = name
            mod_by_name[name] = sub

    text_final_norms: set[int] = set()
    if resolved_backbone is not None:
        for attr in _FP32_RESIDUAL_FINAL_NORM_ATTRS:
            fn_mod = getattr(resolved_backbone, attr, None)
            if isinstance(fn_mod, torch.nn.Module):
                text_final_norms.add(id(fn_mod))
    elif input_embed_mod is not None:
        for attr in _FP32_RESIDUAL_FINAL_NORM_ATTRS:
            fn_mod = getattr(module, attr, None)
            if isinstance(fn_mod, torch.nn.Module):
                text_final_norms.add(id(fn_mod))

    # When root drops cast_forward_inputs=False, ensure non-FP32 input-consuming
    # subtrees (e.g. a BF16 vision tower when fp32_modules targets a decoder
    # layer or lm_head) still get an FSDP2 unit with mp_policy
    # (cast_forward_inputs=True) so raw FP32 inputs cast before hitting BF16
    # weights like patch_embed.
    if root_drops_input_cast:
        fp32_ancestor_names: set[str] = set()
        for mod_id, tag in planned_tags.items():
            if tag == "fp32" and mod_id in name_by_id:
                fp32_ancestor_names.update(_ancestor_prefixes(name_by_id[mod_id]))

        protected_ancestor_names: set[str] = set(fp32_ancestor_names)
        for special_mod in (resolved_backbone, input_embed_mod, output_head_mod):
            if special_mod is not None and id(special_mod) in name_by_id:
                protected_ancestor_names.update(
                    _ancestor_prefixes(name_by_id[id(special_mod)])
                )

        def _collect_non_fp32_cast_boundaries(
            parent: torch.nn.Module, prefix: str
        ) -> None:
            for child_name, child in parent.named_children():
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                child_id = id(child)
                if planned_tags.get(child_id) == "fp32":
                    continue
                if child is resolved_backbone or child in residual_text_module_set:
                    continue
                if child is output_head_mod or child is input_embed_mod:
                    continue
                if child_id in text_final_norms:
                    continue
                if isinstance(
                    child, (torch.nn.Embedding, *_UNSHARDABLE_PARAM_CONTAINER_TYPES)
                ):
                    continue
                is_non_callable_container = (
                    isinstance(child, _NON_CALLABLE_CONTAINER_TYPES)
                    or type(child).forward is torch.nn.Module.forward
                )
                if is_non_callable_container or full_name in protected_ancestor_names:
                    _collect_non_fp32_cast_boundaries(child, full_name)
                    continue
                if child_id in planned_tags:
                    continue
                if (
                    _has_unsharded_floating_params(
                        child, set(planned_tags), ignored_param_ids
                    )
                    and not _has_cross_boundary_tied_params(child, param_owners)
                    and not _subtree_has_ignored_params(child, ignored_param_ids)
                ):
                    planned_tags[child_id] = "default"

        _collect_non_fp32_cast_boundaries(module, "")

    residual_norm_mp_policy = (
        MixedPrecisionPolicy(
            param_dtype=torch.float32,
            reduce_dtype=(
                mp_policy.reduce_dtype if mp_policy is not None else torch.float32
            ),
            cast_forward_inputs=True,
        )
        if residual_fp32_norm_set
        else None
    )
    residual_text_mp_policy = (
        MixedPrecisionPolicy(
            param_dtype=mp_policy.param_dtype,
            reduce_dtype=mp_policy.reduce_dtype,
            output_dtype=mp_policy.output_dtype,
            cast_forward_inputs=False,
        )
        if residual_text_module_set and mp_policy is not None
        else None
    )
    fp32_exit_mp_policy = (
        MixedPrecisionPolicy(
            param_dtype=fp32_mp_policy.param_dtype,
            reduce_dtype=fp32_mp_policy.reduce_dtype,
            output_dtype=mp_policy.param_dtype,
            cast_forward_inputs=fp32_mp_policy.cast_forward_inputs,
        )
        if (
            fp32_mp_policy is not None
            and mp_policy is not None
            and mp_policy.param_dtype is not None
            and mp_policy.param_dtype != torch.float32
        )
        else None
    )

    ordered_entries: list[tuple[str, torch.nn.Module, str]] = []
    seen_ids: set[int] = set()
    autocast_disabled_modules: list[torch.nn.Module] = []
    seen_autocast_ids: set[int] = set()

    for name, submodule in module.named_modules():
        if not name:
            continue
        mod_id = id(submodule)
        if mod_id in autocast_disabled_ids and mod_id not in seen_autocast_ids:
            seen_autocast_ids.add(mod_id)
            autocast_disabled_modules.append(submodule)
        tag = planned_tags.get(mod_id)
        if tag is not None and mod_id not in seen_ids:
            seen_ids.add(mod_id)
            ordered_entries.append((name, submodule, tag))

    fp32_unit_names = {name for name, _, tag in ordered_entries if tag == "fp32"}
    fp32_unit_ids = {id(sub) for _, sub, tag in ordered_entries if tag == "fp32"}
    non_fp32_unit_names = {name for name, _, tag in ordered_entries if tag != "fp32"}

    def _next_modulelist_sibling_is_fp32(unit_name: str) -> bool:
        if "." not in unit_name:
            return False
        parent_name, idx_str = unit_name.rsplit(".", 1)
        if not idx_str.isdigit():
            return False
        parent_mod = mod_by_name.get(parent_name)
        if not isinstance(parent_mod, torch.nn.ModuleList):
            return False
        return f"{parent_name}.{int(idx_str) + 1}" in fp32_unit_names

    shard_units: list[FSDP2ShardUnit] = []
    for name, submodule, tag in ordered_entries:
        if tag == "fp32" and fp32_mp_policy is not None:
            is_inside_fp32_parent = any(
                name.startswith(f"{parent_name}.")
                for parent_name in fp32_unit_names
                if parent_name != name
            )
            is_inside_non_fp32_parent = any(
                name.startswith(f"{parent_name}.")
                for parent_name in non_fp32_unit_names
                if parent_name != name
            )
            if is_inside_fp32_parent or fp32_exit_mp_policy is None:
                unit_mp_policy: Optional[MixedPrecisionPolicy] = fp32_mp_policy
            elif is_inside_non_fp32_parent:
                # Sub-layer FP32 units nested inside a BF16 decoder layer or
                # vision block (e.g. Qwen3.5 linear_attn.norm, q_norm, q_proj)
                # must always cast output back to param_dtype for sibling BF16
                # ops, even when fp32_residual=True.
                unit_mp_policy = fp32_exit_mp_policy
            elif fp32_residual:
                unit_mp_policy = fp32_mp_policy
            elif (
                submodule is output_head_mod
                or _next_modulelist_sibling_is_fp32(name)
                or (
                    id(submodule) in text_final_norms
                    and output_head_mod is not None
                    and id(output_head_mod) in fp32_unit_ids
                )
            ):
                # Preserve pure FP32 for the output head, between consecutive
                # FP32 ModuleList siblings, and across an FP32 final_norm ->
                # FP32 lm_head boundary.
                unit_mp_policy = fp32_mp_policy
            else:
                unit_mp_policy = fp32_exit_mp_policy
            unit_tag = "fp32"
        elif tag == "fp32_residual_norm" and residual_norm_mp_policy is not None:
            unit_mp_policy = residual_norm_mp_policy
            unit_tag = "fp32_residual_norm"
        elif (
            residual_text_mp_policy is not None
            and submodule in residual_text_module_set
        ):
            unit_mp_policy = residual_text_mp_policy
            unit_tag = "residual_text"
        else:
            unit_mp_policy = mp_policy
            unit_tag = "default"
        shard_units.append(
            FSDP2ShardUnit(
                name=name,
                module=submodule,
                mp_policy=unit_mp_policy,
                tag=unit_tag,
            )
        )

    return FSDP2PrecisionPlan(
        shard_units=tuple(shard_units),
        root_mp_policy=root_mp_policy,
        autocast_disabled_modules=tuple(autocast_disabled_modules),
        sdpa_config_updates=tuple(sdpa_config_updates),
    )


def apply_fsdp2_precision_plan(
    plan: FSDP2PrecisionPlan,
    *,
    device_mesh: DeviceMesh,
    offload_policy: CPUOffloadPolicy,
    reshard_after_forward: bool,
    shard_fn: Callable[..., Any] = fully_shard,
) -> None:
    """Apply a validated :class:`FSDP2PrecisionPlan` to all planned child units."""
    cloned_sdpa_cfgs: dict[int, Any] = {}
    seen_dedicated_cfg_ids: set[int] = set()
    for target_mod, is_shared in plan.sdpa_config_updates:
        sub_cfg = getattr(target_mod, "config", None)
        if sub_cfg is None:
            continue
        cfg_id = id(sub_cfg)
        if is_shared:
            cloned = cloned_sdpa_cfgs.get(cfg_id)
            if cloned is None:
                # Deep-copy so HuggingFace PretrainedConfig._attn_implementation
                # setters never propagate into shared sub_configs.
                cloned = copy.deepcopy(sub_cfg)
                cloned._attn_implementation = "sdpa"
                cloned_sdpa_cfgs[cfg_id] = cloned
            target_mod.config = cloned
        elif cfg_id not in seen_dedicated_cfg_ids:
            seen_dedicated_cfg_ids.add(cfg_id)
            sub_cfg._attn_implementation = "sdpa"

    for submodule in plan.autocast_disabled_modules:
        _wrap_fp32_disable_autocast(submodule)

    # shard_units is ordered outermost-first; reverse to shard strictly inside-out.
    for unit in reversed(plan.shard_units):
        shard_fn(
            unit.module,
            mesh=device_mesh,
            mp_policy=unit.mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=reshard_after_forward,
        )


__all__ = [
    "FSDP2PrecisionPlan",
    "FSDP2ShardUnit",
    "_wrap_fp32_disable_autocast",
    "apply_fsdp2_precision_plan",
    "build_fsdp2_precision_plan",
    "get_fp32_residual_text_modules",
    "install_fp32_residual_stream",
    "uninstall_fp32_residual_stream",
]

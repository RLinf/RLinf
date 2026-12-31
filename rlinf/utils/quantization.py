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

"""Actor FP8 configuration, dense Linear conversion, and grouped MoE execution."""

from __future__ import annotations

import fnmatch
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

import torch
from torch import nn

# Kept on the FP8 Linear path so torchao-ascend selects its NPU rowwise kernel.
FP8_ROWWISE_POWER_OF_TWO_ROUNDING = False

# Dense-byte / block-width constraints of each torchao-ascend Linear recipe.
RECIPE_ALIGNMENTS = {
    "rowwise": 16,
    "blockwise": 128,
    "hifloat8": 32,
    "mxfp8": 32,
}
HIFLOAT8_RANGE_15_15_224 = (15.0, 15.0, 224.0)
MXFP8_QUANT_MODE = "jit_quant"

# Routed experts have a separate grouped conversion path.
DEFAULT_IGNORED_MODULES = (
    "gate",
    "*.gate",
    "*layernorm*",
    "*_norm*",
    "*shared_expert_gate*",
    "*.mlp.experts.*",
    "*value_head*",
    "*action_in_proj*",
    "*action_out_proj*",
    "*state_proj*",
)


GroupedLinear = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@runtime_checkable
class FP8Policy(Protocol):
    """Policy hooks for model-specific FP8 computation."""

    def fp8_moe_blocks(self) -> dict[nn.Module, nn.Module]:
        """Map each grouped block to the expert subtree excluded from dense FP8."""
        ...

    def configure_fp8(
        self,
        linears: Mapping[str, nn.Module],
        moe_blocks: Sequence[nn.Module],
        grouped_linear: GroupedLinear,
    ) -> None:
        """Connect the converted linears and grouped operator to this policy."""
        ...


@dataclass(frozen=True)
class DenseFP8Config:
    """Selection policy for dense ``nn.Linear`` modules."""

    enable: bool = True
    apply_modules: tuple[str, ...] = ()
    ignored_modules: tuple[str, ...] = DEFAULT_IGNORED_MODULES
    min_in_features: int = 0
    min_out_features: int = 0


@dataclass(frozen=True)
class MoEFP8Config:
    """Select grouped FP8 execution for routed experts."""

    enable: bool = False


@dataclass(frozen=True)
class ActorFP8Config:
    """Validated ``actor.fp8`` configuration."""

    enable: bool = False
    backend: str = "torchao_ascend"
    recipe: str = "rowwise"
    dense: DenseFP8Config = DenseFP8Config()
    moe: MoEFP8Config = MoEFP8Config()
    log_stats: bool = True

    @property
    def alignment(self) -> int:
        """Feature alignment required by the selected recipe."""
        return RECIPE_ALIGNMENTS[self.recipe]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, OmegaConf-compatible normalized dictionary."""
        return {
            "enable": self.enable,
            "backend": self.backend,
            "recipe": self.recipe,
            "dense": {
                "enable": self.dense.enable,
                "apply_modules": list(self.dense.apply_modules),
                "ignored_modules": list(self.dense.ignored_modules),
                "min_in_features": self.dense.min_in_features,
                "min_out_features": self.dense.min_out_features,
            },
            "moe": {"enable": self.moe.enable},
            "log_stats": self.log_stats,
        }


@dataclass(frozen=True)
class LinearSelection:
    """Resolved dense Linear targets and the reasons other Linears were skipped."""

    scanned_modules: int
    linear_candidates: int
    selected: dict[str, nn.Linear]
    skipped: dict[str, int]

    @property
    def selected_weight_numel(self) -> int:
        """Return the number of master weight elements on selected modules."""
        return sum(module.weight.numel() for module in self.selected.values())


@dataclass(frozen=True)
class FP8QuantizationSummary:
    """Evidence recorded after the FP8 conversion has passed its postconditions."""

    backend: str
    recipe: str
    alignment: int
    scanned_modules: int
    linear_candidates: int
    selected_modules: int
    selected_weight_numel: int
    skipped: dict[str, int]
    converted_types: dict[str, int]
    parameter_names_unchanged: bool
    parameter_shapes_dtypes_unchanged: bool
    state_dict_keys_unchanged: bool
    weight_objects_preserved: bool
    moe_recipe: str | None = None
    moe_blocks_converted: int = 0

    def to_log_line(self) -> str:
        """Render the summary as one log-friendly line."""
        skipped = ", ".join(
            f"{reason}={count}" for reason, count in sorted(self.skipped.items())
        )
        converted = ", ".join(
            f"{name}={count}" for name, count in sorted(self.converted_types.items())
        )
        return (
            f"backend={self.backend} recipe={self.recipe} alignment={self.alignment} "
            f"scanned={self.scanned_modules} linear_candidates={self.linear_candidates} "
            f"selected={self.selected_modules} "
            f"weight_params={self.selected_weight_numel:,} "
            f"converted=[{converted}] skipped=[{skipped}] "
            f"parameter_names_unchanged={self.parameter_names_unchanged} "
            f"parameter_shapes_dtypes_unchanged={self.parameter_shapes_dtypes_unchanged} "
            f"state_dict_keys_unchanged={self.state_dict_keys_unchanged} "
            f"weight_objects_preserved={self.weight_objects_preserved} "
            f"moe_recipe={self.moe_recipe} moe_blocks={self.moe_blocks_converted}"
        )


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(
            f"actor.fp8{name} must be a mapping, got {type(value).__name__}: {value!r}."
        )
    return value


def _reject_unknown(
    raw: Mapping[str, Any], allowed: tuple[str, ...], name: str
) -> None:
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValueError(
            f"Unknown actor.fp8{name} key(s) {unknown}; expected keys from {sorted(allowed)}."
        )


def _bool(raw: Mapping[str, Any], key: str, default: bool, name: str) -> bool:
    value = raw.get(key, default)
    if type(value) is not bool:
        raise ValueError(
            f"actor.fp8{name}.{key} must be a boolean, got {type(value).__name__}: {value!r}."
        )
    return value


def _nonnegative_int(raw: Mapping[str, Any], key: str, name: str) -> int:
    value = raw.get(key, 0)
    if type(value) is not int or value < 0:
        raise ValueError(
            f"actor.fp8{name}.{key} must be a non-negative integer, got {value!r}."
        )
    return value


def _pattern_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(
            f"actor.fp8{name} must be a sequence of non-empty strings, got {value!r}."
        )
    patterns: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise ValueError(
                f"actor.fp8{name} entries must be non-empty strings, got {item!r}."
            )
        patterns.append(item)
    return tuple(patterns)


def parse_fp8_config(raw: Mapping[str, Any]) -> ActorFP8Config:
    """Validate an ``actor.fp8`` mapping and apply its defaults.

    Patterns are matched against full module paths with :func:`fnmatch.fnmatchcase`.
    An empty ``apply_modules`` selects all eligible dense Linears apart from
    ``ignored_modules``; a non-empty list limits selection to matching paths.
    """
    raw = _mapping(raw, "")
    _reject_unknown(
        raw, ("enable", "backend", "recipe", "dense", "moe", "log_stats"), ""
    )
    enable = _bool(raw, "enable", False, "")
    backend = raw.get("backend", "torchao_ascend")
    if backend != "torchao_ascend":
        raise ValueError(
            f"actor.fp8.backend must be 'torchao_ascend', got {backend!r}."
        )
    recipe = raw.get("recipe", "rowwise")
    if recipe not in RECIPE_ALIGNMENTS:
        raise ValueError(
            "actor.fp8.recipe must be one of "
            f"{sorted(RECIPE_ALIGNMENTS)}, got {recipe!r}."
        )
    log_stats = _bool(raw, "log_stats", True, "")
    dense_raw = _mapping(raw.get("dense", {}), ".dense")
    _reject_unknown(
        dense_raw,
        (
            "enable",
            "apply_modules",
            "ignored_modules",
            "min_in_features",
            "min_out_features",
        ),
        ".dense",
    )
    ignored_value = dense_raw.get("ignored_modules", DEFAULT_IGNORED_MODULES)
    dense = DenseFP8Config(
        enable=_bool(dense_raw, "enable", True, ".dense"),
        apply_modules=_pattern_tuple(
            dense_raw.get("apply_modules", ()), ".dense.apply_modules"
        ),
        ignored_modules=_pattern_tuple(ignored_value, ".dense.ignored_modules"),
        min_in_features=_nonnegative_int(dense_raw, "min_in_features", ".dense"),
        min_out_features=_nonnegative_int(dense_raw, "min_out_features", ".dense"),
    )
    moe_raw = _mapping(raw.get("moe", {}), ".moe")
    _reject_unknown(moe_raw, ("enable",), ".moe")
    moe = MoEFP8Config(enable=_bool(moe_raw, "enable", False, ".moe"))
    config = ActorFP8Config(
        enable=enable,
        backend=backend,
        recipe=recipe,
        dense=dense,
        moe=moe,
        log_stats=log_stats,
    )
    if config.enable and config.moe.enable and config.recipe != "rowwise":
        raise NotImplementedError(
            "actor.fp8.moe.enable=true currently supports only recipe='rowwise', "
            f"got {config.recipe!r}."
        )
    if config.enable and not config.dense.enable and not config.moe.enable:
        raise ValueError(
            "actor.fp8.enable=true requires actor.fp8.dense.enable=true or "
            "actor.fp8.moe.enable=true."
        )
    return config


def normalize_fp8_config(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the normalized ``actor.fp8`` mapping, or ``None`` when not set."""
    if raw is None:
        return None
    return parse_fp8_config(raw).to_dict()


def _matches_any(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def _skip_reason(
    module: nn.Linear,
    path: str,
    config: ActorFP8Config,
    grouped: bool,
) -> str | None:
    if not config.dense.enable:
        return "dense_disabled"
    if path == "":
        return "root_linear"
    if type(module).forward is not nn.Linear.forward or "forward" in vars(module):
        return "custom_linear_forward"
    if grouped:
        return "grouped_moe_experts"
    if _matches_any(path, config.dense.ignored_modules):
        return "ignored"
    if config.dense.apply_modules and not _matches_any(
        path, config.dense.apply_modules
    ):
        return "outside_apply_modules"
    if module.in_features < config.dense.min_in_features:
        return "below_min_in_features"
    if module.out_features < config.dense.min_out_features:
        return "below_min_out_features"
    alignment = config.alignment
    if module.in_features % alignment or module.out_features % alignment:
        return f"unaligned_{alignment}"
    if config.recipe == "blockwise" and module.bias is not None:
        return "blockwise_bias"
    return None


def select_fp8_linears(
    model: nn.Module,
    config: ActorFP8Config,
    *,
    grouped_experts: Sequence[nn.Module] = (),
) -> LinearSelection:
    """Resolve which dense Linears ``quantize_`` should convert."""
    scanned = 0
    candidates = 0
    selected: dict[str, nn.Linear] = {}
    skipped: Counter[str] = Counter()
    grouped = {layer for experts in grouped_experts for layer in experts.modules()}
    for path, module in model.named_modules():
        scanned += 1
        if not isinstance(module, nn.Linear):
            continue
        candidates += 1
        reason = _skip_reason(module, path, config, module in grouped)
        if reason is None:
            selected[path] = module
        else:
            skipped[reason] += 1
    return LinearSelection(
        scanned_modules=scanned,
        linear_candidates=candidates,
        selected=selected,
        skipped=dict(sorted(skipped.items())),
    )


def _load_torchao_ascend_fp8_backend(
    config: ActorFP8Config,
) -> tuple[Callable[..., None], Any]:
    from rlinf.scheduler.hardware.accelerators.ascend_fp8_quantization import (
        load_dense_fp8_backend,
    )

    return load_dense_fp8_backend(
        config.recipe,
        rowwise_round_scales_to_power_of_two=FP8_ROWWISE_POWER_OF_TWO_ROUNDING,
        hifloat8_range=HIFLOAT8_RANGE_15_15_224,
        mxfp8_quant_mode=MXFP8_QUANT_MODE,
    )


def _grouped_fp8_linear(
    inputs: torch.Tensor,
    weight_out_first: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Run one rowwise FP8 grouped GEMM through torchao-ascend's NPU patch."""
    from rlinf.scheduler.hardware.accelerators.ascend_fp8_quantization import (
        grouped_fp8_linear,
    )

    return grouped_fp8_linear(inputs, weight_out_first, offsets)


def _assert_same_parameter_inventory(
    before: list[tuple[str, tuple[int, ...], torch.dtype]],
    after: list[tuple[str, tuple[int, ...], torch.dtype]],
    *,
    expected: str,
) -> bool:
    if after == before:
        return True
    before_by_name = {name: (shape, dtype) for name, shape, dtype in before}
    after_by_name = {name: (shape, dtype) for name, shape, dtype in after}
    missing = sorted(set(before_by_name) - set(after_by_name))
    unexpected = sorted(set(after_by_name) - set(before_by_name))
    changed = sorted(
        name
        for name in set(before_by_name) & set(after_by_name)
        if before_by_name[name] != after_by_name[name]
    )
    raise RuntimeError(
        f"FP8 quantization postcondition failed: expected {expected}; parameter "
        f"names missing={missing}, unexpected={unexpected}, changed shape/dtype={changed}."
    )


def apply_fp8_quantization(
    model: nn.Module,
    actor_cfg: Mapping[str, Any],
    logger: logging.Logger | None = None,
) -> FP8QuantizationSummary | None:
    """Convert selected dense Linears and grouped MoE blocks to FP8 in place.

    Returns ``None`` when ``actor.fp8`` is absent or disabled. Otherwise verifies
    that the master parameter inventory and selected weight objects are unchanged
    before returning a summary.
    """
    raw = actor_cfg.get("fp8", None)
    if raw is None:
        return None
    config = parse_fp8_config(raw)
    if not config.enable:
        return None
    policy = model if isinstance(model, FP8Policy) else None
    moe_blocks = (
        policy.fp8_moe_blocks() if config.moe.enable and policy is not None else {}
    )
    if config.moe.enable and not moe_blocks:
        raise ValueError(
            "actor.fp8.moe.enable=true requires a policy with grouped FP8 experts, "
            f"got {type(model).__name__} with no eligible blocks."
        )
    selection = select_fp8_linears(
        model, config, grouped_experts=tuple(moe_blocks.values())
    )
    if not selection.selected and not moe_blocks:
        raise ValueError(
            "actor.fp8.enable=true but no dense nn.Linear or grouped MoE block "
            f"matched (recipe={config.recipe}, alignment={config.alignment}, "
            f"skipped={selection.skipped})."
        )
    before_params = [
        (name, tuple(param.shape), param.dtype)
        for name, param in model.named_parameters()
    ]
    before_state_keys = list(model.state_dict().keys())
    original_weights = {
        path: module.weight for path, module in selection.selected.items()
    }
    original_id = id(model)
    selected_paths = set(selection.selected)

    def matches_selected(module: nn.Module, path: str) -> bool:
        return path in selected_paths

    if selected_paths:
        quantize_, backend_config = _load_torchao_ascend_fp8_backend(config)
        quantize_(model, backend_config, filter_fn=matches_selected)
        if id(model) != original_id:
            raise RuntimeError(
                "FP8 quantization replaced the root model object; expected in-place conversion."
            )
    after_modules = dict(model.named_modules())
    missing_modules = sorted(selected_paths - set(after_modules))
    if missing_modules:
        raise RuntimeError(
            "FP8 quantization postcondition failed: selected module paths missing "
            f"after conversion: {missing_modules}."
        )
    not_converted = sorted(
        path
        for path in selected_paths
        if type(after_modules[path]).forward is nn.Linear.forward
        and "forward" not in vars(after_modules[path])
    )
    if not_converted:
        raise RuntimeError(
            "FP8 quantization postcondition failed: selected Linears remain native "
            f"nn.Linear and would silently run BF16: {not_converted}."
        )
    after_params = [
        (name, tuple(param.shape), param.dtype)
        for name, param in model.named_parameters()
    ]
    parameter_names_unchanged = [name for name, _, _ in before_params] == [
        name for name, _, _ in after_params
    ]
    _assert_same_parameter_inventory(
        before_params,
        after_params,
        expected="identical parameter names and shapes/dtypes",
    )
    changed_weights = sorted(
        path
        for path, original in original_weights.items()
        if after_modules[path].weight is not original
    )
    if changed_weights:
        raise RuntimeError(
            "FP8 quantization postcondition failed: selected modules replaced the "
            f"master weight Parameter object at {changed_weights}."
        )
    after_state_keys = list(model.state_dict().keys())
    if after_state_keys != before_state_keys:
        missing = sorted(set(before_state_keys) - set(after_state_keys))
        unexpected = sorted(set(after_state_keys) - set(before_state_keys))
        raise RuntimeError(
            "FP8 quantization postcondition failed: expected identical state_dict "
            f"keys; missing={missing}, unexpected={unexpected}."
        )
    if policy is not None:
        policy.configure_fp8(
            {path: after_modules[path] for path in selected_paths},
            tuple(moe_blocks),
            _grouped_fp8_linear,
        )
    summary = FP8QuantizationSummary(
        backend=config.backend,
        recipe=config.recipe,
        alignment=config.alignment,
        scanned_modules=selection.scanned_modules,
        linear_candidates=selection.linear_candidates,
        selected_modules=len(selection.selected),
        selected_weight_numel=selection.selected_weight_numel,
        skipped=selection.skipped,
        converted_types=dict(
            Counter(
                _converted_type_label(after_modules[path]) for path in selected_paths
            )
        ),
        parameter_names_unchanged=parameter_names_unchanged,
        parameter_shapes_dtypes_unchanged=True,
        state_dict_keys_unchanged=True,
        weight_objects_preserved=True,
        moe_recipe=config.recipe if moe_blocks else None,
        moe_blocks_converted=len(moe_blocks),
    )
    if config.log_stats and logger is not None:
        logger.info("[FP8] %s", summary.to_log_line())
    return summary


def _converted_type_label(module: nn.Module) -> str:
    """Distinguish class replacement from an in-place forward patch."""
    name = type(module).__name__
    if "forward" in vars(module):
        config = vars(module).get("_quant_config")
        suffix = type(config).__name__ if config is not None else "forward_patch"
        return f"{name}+{suffix}"
    return name

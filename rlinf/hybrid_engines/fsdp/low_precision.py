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

"""FP8 projection compute for FSDP training on Ascend 950.

Parameters, gradients, optimizer state, checkpoints, and rollout weight sync
stay in BF16/FP32. The configured backend quantizes projection operands inside
the forward pass through a functional wrapper, installed before FSDP wrapping;
the wrapper must leave parameter and buffer names, shapes, and dtypes unchanged.
"""

from __future__ import annotations

import logging
import types
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Protocol

import torch
import torch.nn as nn
from omegaconf import DictConfig, open_dict

from rlinf.scheduler.hardware.accelerators.ascend_fp8 import (
    SUPPORTED_RECIPES,
    TorchAOAscendBackend,
    require_supported_device,
)
from rlinf.utils.precision import torch_dtype_from_precision

DEFAULT_BACKEND = "torchao_ascend"
DEFAULT_RECIPE = "mxfp8"
SUPPORTED_BACKENDS = ("torchao_ascend",)
# Conservative alignment for the first phase; the MX block size is 32 and the
# published integration selects 64-aligned projections.
PROJECTION_DIM_ALIGNMENT = 64

_DEFAULT_EXCLUDED_NAMES = frozenset(
    {
        "lm_head",
        "router",
        "gate",
        "embed_tokens",
        "score",
        "classifier",
        "vae2llm",
        "llm2vae",
        "action2llm",
        "llm2action",
        "action_modality_embed",
        "time_embedder",
        "timestep_embedder",
    }
)
_DEFAULT_EXCLUDED_SUFFIXES = ("_head", "_router", "_gate", "_embedding")
_DEFAULT_EXCLUDED_SEGMENTS = frozenset({"net_ema", "vae", "tokenizer"})
_DEFAULT_EXCLUDED_PREFIXES = ("action_", "time_", "timestep_")
_VISION_TOWER_SEGMENTS = frozenset(
    {"visual", "vision", "vision_tower", "vision_model", "vision_encoder"}
)
SUPPORTED_MODULE_PRESETS = (
    "cosmos3_generation",
    "cosmos3_generation_attention",
)
_COSMOS3_MODEL_TYPE = "cosmos3"
_COSMOS3_GENERATION_ATTENTION_LEAVES = frozenset(
    {"q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen"}
)
_COSMOS3_GENERATION_MLP_LEAVES = frozenset({"gate_proj", "up_proj", "down_proj"})
_WRAPPER_SEGMENTS = frozenset({"_checkpoint_wrapped_module", "_orig_mod"})


@dataclass(frozen=True)
class LowPrecisionSpec:
    """Validated ``fsdp_config.low_precision`` values."""

    backend: str = DEFAULT_BACKEND
    recipe: str = DEFAULT_RECIPE
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    module_preset: str | None = None
    apply_to_nft_reference_model: bool = True

    def __post_init__(self) -> None:
        if self.backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                "fsdp_config.low_precision.backend must be one of "
                f"{list(SUPPORTED_BACKENDS)}, got {self.backend!r}."
            )
        if self.recipe not in SUPPORTED_RECIPES:
            raise ValueError(
                "fsdp_config.low_precision.recipe must be one of "
                f"{list(SUPPORTED_RECIPES)}, got {self.recipe!r}."
            )
        if (
            self.module_preset is not None
            and self.module_preset not in SUPPORTED_MODULE_PRESETS
        ):
            raise ValueError(
                "fsdp_config.low_precision.module_preset must be null or one of "
                f"{list(SUPPORTED_MODULE_PRESETS)}, got {self.module_preset!r}."
            )
        if not isinstance(self.apply_to_nft_reference_model, bool):
            raise ValueError(
                "fsdp_config.low_precision.apply_to_nft_reference_model must be "
                f"a bool, got {self.apply_to_nft_reference_model!r}."
            )
        for field in ("include", "exclude"):
            patterns = getattr(self, field)
            if any(not isinstance(pattern, str) or not pattern for pattern in patterns):
                raise ValueError(
                    f"fsdp_config.low_precision.{field} must contain non-empty "
                    f"strings, got {list(patterns)!r}."
                )

    @classmethod
    def from_config(cls, fsdp_config: DictConfig) -> "LowPrecisionSpec | None":
        """Return the spec when enabled, or ``None`` when disabled."""
        raw = fsdp_config.get("low_precision", None)
        if raw is None:
            return None
        if not isinstance(raw, Mapping):
            raise ValueError(
                "fsdp_config.low_precision must be a mapping, "
                f"got {type(raw).__name__}."
            )
        enabled = raw.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError(
                f"fsdp_config.low_precision.enabled must be a bool, got {enabled!r}."
            )
        if not enabled:
            return None
        return cls(
            backend=raw.get("backend", DEFAULT_BACKEND),
            recipe=raw.get("recipe", DEFAULT_RECIPE),
            include=_parse_patterns(raw.get("include", ()), "include"),
            exclude=_parse_patterns(raw.get("exclude", ()), "exclude"),
            module_preset=raw.get("module_preset", None),
            apply_to_nft_reference_model=raw.get("apply_to_nft_reference_model", True),
        )


def _parse_patterns(value: object, field: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(
            f"fsdp_config.low_precision.{field} must be a list of non-empty "
            f"strings, got {value!r}."
        )
    patterns = tuple(value)
    if any(not isinstance(pattern, str) or not pattern for pattern in patterns):
        raise ValueError(
            f"fsdp_config.low_precision.{field} must contain non-empty "
            f"strings, got {list(patterns)!r}."
        )
    return patterns


def validate_low_precision_cfg(cfg: DictConfig) -> None:
    """Validate and normalize ``fsdp_config.low_precision`` for an FSDP actor."""
    fsdp_config = cfg.fsdp_config
    raw = fsdp_config.get("low_precision", None)
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"fsdp_config.low_precision must be a mapping, got {type(raw).__name__}."
        )
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(
            f"fsdp_config.low_precision.enabled must be a bool, got {enabled!r}."
        )
    backend = raw.get("backend", DEFAULT_BACKEND)
    recipe = raw.get("recipe", DEFAULT_RECIPE)
    include = _parse_patterns(raw.get("include", ()), "include")
    exclude = _parse_patterns(raw.get("exclude", ()), "exclude")
    module_preset = raw.get("module_preset", None)
    if module_preset is not None and module_preset not in SUPPORTED_MODULE_PRESETS:
        raise ValueError(
            "fsdp_config.low_precision.module_preset must be null or one of "
            f"{list(SUPPORTED_MODULE_PRESETS)}, got {module_preset!r}."
        )
    apply_to_nft_reference_model = raw.get("apply_to_nft_reference_model", True)
    if not isinstance(apply_to_nft_reference_model, bool):
        raise ValueError(
            "fsdp_config.low_precision.apply_to_nft_reference_model must be a "
            f"bool, got {apply_to_nft_reference_model!r}."
        )
    with open_dict(cfg):
        cfg.fsdp_config.low_precision = {
            "enabled": enabled,
            "backend": backend,
            "recipe": recipe,
            "include": list(include),
            "exclude": list(exclude),
            "module_preset": module_preset,
            "apply_to_nft_reference_model": apply_to_nft_reference_model,
        }
    if not enabled:
        return
    spec = LowPrecisionSpec(
        backend=backend,
        recipe=recipe,
        include=include,
        exclude=exclude,
        module_preset=module_preset,
        apply_to_nft_reference_model=apply_to_nft_reference_model,
    )
    _validate_enabled_low_precision(cfg, spec)


def _validate_enabled_low_precision(cfg: DictConfig, spec: LowPrecisionSpec) -> None:
    fsdp_config = cfg.fsdp_config
    strategy = str(fsdp_config.get("strategy", "fsdp"))
    if strategy not in ("fsdp", "fsdp2"):
        raise ValueError(
            "fsdp_config.low_precision requires actor.fsdp_config.strategy to be "
            f"'fsdp' or 'fsdp2', got {fsdp_config.get('strategy')!r}."
        )
    if strategy == "fsdp" and not bool(fsdp_config.get("use_orig_params", False)):
        raise ValueError(
            "fsdp_config.low_precision with strategy='fsdp' requires "
            "actor.fsdp_config.use_orig_params=true so converted projection "
            "weights stay addressable through the original module parameters."
        )

    model_cfg = cfg.get("model", None)
    precision_name = None if model_cfg is None else model_cfg.get("precision", None)
    if precision_name is None:
        raise ValueError(
            "fsdp_config.low_precision requires actor.model.precision to be "
            "'bf16' or 'fp32', got None."
        )
    precision = torch_dtype_from_precision(precision_name)
    if precision not in (torch.bfloat16, torch.float32):
        raise ValueError(
            "fsdp_config.low_precision requires BF16 compute, so "
            f"actor.model.precision must be 'bf16' or 'fp32', got {precision_name!r}."
        )

    mixed_precision = fsdp_config.get("mixed_precision", None) or {}
    param_dtype = mixed_precision.get("param_dtype", None)
    param_dtype_value = torch_dtype_from_precision(param_dtype)
    if precision == torch.bfloat16:
        if param_dtype_value not in (None, torch.bfloat16):
            raise ValueError(
                "fsdp_config.low_precision requires BF16 compute; with "
                "actor.model.precision='bf16', actor.fsdp_config.mixed_precision."
                f"param_dtype must be null or 'bf16', got {param_dtype!r}."
            )
    elif param_dtype_value != torch.bfloat16:
        raise ValueError(
            "fsdp_config.low_precision with actor.model.precision='fp32' requires "
            "actor.fsdp_config.mixed_precision.param_dtype='bf16' so projections "
            f"compute in BF16, got {param_dtype!r}."
        )
    reduce_dtype = mixed_precision.get("reduce_dtype", None)
    if torch_dtype_from_precision(reduce_dtype) != torch.float32:
        raise ValueError(
            "fsdp_config.low_precision requires FP32 gradient reduction; set "
            "actor.fsdp_config.mixed_precision.reduce_dtype='fp32', "
            f"got {reduce_dtype!r}."
        )
    buffer_dtype = mixed_precision.get("buffer_dtype", None)
    allowed_buffer_dtypes = (
        (None, torch.bfloat16, torch.float32)
        if strategy == "fsdp"
        else (None, torch.bfloat16)
    )
    if (
        buffer_dtype is not None
        and torch_dtype_from_precision(buffer_dtype) not in allowed_buffer_dtypes
    ):
        raise ValueError(
            "fsdp_config.low_precision requires actor.fsdp_config.mixed_precision."
            "buffer_dtype to be null or 'bf16'"
            + (" (or 'fp32' with strategy='fsdp')" if strategy == "fsdp" else "")
            + f", got {buffer_dtype!r}."
        )
    grad_scaler = fsdp_config.get("grad_scaler", None) or {}
    if grad_scaler.get("enabled", False):
        raise ValueError(
            "fsdp_config.low_precision requires actor.fsdp_config.grad_scaler."
            "enabled=false."
        )
    if bool(model_cfg.get("is_lora", False)):
        raise ValueError(
            "fsdp_config.low_precision does not support actor.model.is_lora=true; "
            "disable low_precision or use a model-specific LoRA path."
        )
    if bool(fsdp_config.get("cpu_offload", False)):
        raise ValueError(
            "fsdp_config.low_precision requires actor.fsdp_config.cpu_offload=false, "
            "got true."
        )
    if bool(fsdp_config.get("use_liger_kernel", False)):
        raise ValueError(
            "fsdp_config.low_precision requires actor.fsdp_config."
            "use_liger_kernel=false, got true."
        )

    optim_cfg = cfg.get("optim", None) or {}
    optimizer = str(optim_cfg.get("optimizer", None) or "adamw").lower()
    if optimizer not in ("adam", "adamw"):
        raise ValueError(
            "fsdp_config.low_precision supports only optim.optimizer 'adam' or "
            f"'adamw', got {optim_cfg.get('optimizer')!r}."
        )
    fp32_state = (
        precision == torch.float32
        or bool(optim_cfg.get("use_fp32_master_params", False))
        or bool(optim_cfg.get("streamed_adamw", False))
    )
    if not fp32_state:
        raise ValueError(
            "fsdp_config.low_precision requires FP32 optimizer state; set "
            "actor.model.precision='fp32', actor.optim.use_fp32_master_params=true, "
            "or actor.optim.streamed_adamw=true. Got model.precision="
            f"{precision_name!r} with both flags false."
        )
    _validate_cosmos3_low_precision(cfg, spec)


def _validate_cosmos3_low_precision(cfg: DictConfig, spec: LowPrecisionSpec) -> None:
    """Keep Cosmos3 selection on its generation-tower preset and supported scope."""
    model_cfg = cfg.model
    model_type = str(model_cfg.get("model_type", "")).lower()
    if model_type != _COSMOS3_MODEL_TYPE:
        if spec.module_preset is not None:
            raise ValueError(
                "fsdp_config.low_precision.module_preset is supported only for "
                f"model_type='{_COSMOS3_MODEL_TYPE}', got {model_type!r}."
            )
        return
    variant = str(model_cfg.get("model_variant", "nano")).lower()
    if spec.module_preset is None:
        raise ValueError(
            "Cosmos3 low_precision requires fsdp_config.low_precision.module_preset "
            "to be 'cosmos3_generation' or 'cosmos3_generation_attention'."
        )
    if variant not in ("nano", "edge"):
        raise ValueError(
            f"Expected Cosmos3 model_variant in ('nano', 'edge'), got {variant!r}."
        )
    for key in ("sft_context_parallel_size", "context_parallel_size"):
        cp = model_cfg.get(key, 1)
        if type(cp) is not int or cp != 1:
            raise ValueError(f"Cosmos3 low_precision requires {key}=1, got {cp!r}.")


def _strip_wrapper_segments(path: str) -> str:
    return ".".join(
        segment for segment in path.split(".") if segment not in _WRAPPER_SEGMENTS
    )


def _is_lora_adapter_path(path: str) -> bool:
    return any(segment in ("lora_A", "lora_B") for segment in path.split("."))


def _has_lora_adapter_children(module: nn.Module) -> bool:
    return any(
        name in ("lora_A", "lora_B", "base_layer")
        for name, _ in module.named_children()
    )


def _is_cosmos_lora_injected_linear(module: nn.Module) -> bool:
    try:
        from cosmos_framework.utils.generator.lora import LoraInjectedLinear
    except ImportError:
        return False
    return isinstance(module, LoraInjectedLinear)


def _is_cosmos3_generation_path(path: str, preset: str) -> bool:
    segments = path.split(".")
    if any("net_ema" in segment for segment in segments):
        return False
    if len(segments) < 2:
        return False
    parent, leaf = segments[-2], segments[-1]
    if parent == "self_attn" and leaf in _COSMOS3_GENERATION_ATTENTION_LEAVES:
        return True
    return (
        preset == "cosmos3_generation"
        and parent == "mlp_moe_gen"
        and leaf in _COSMOS3_GENERATION_MLP_LEAVES
    )


def select_projection_modules(
    model: nn.Module, spec: LowPrecisionSpec
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Return selected ``nn.Linear`` FQNs and skip counts by reason.

    Skip reasons are ``name`` (built-in, preset, or configured exclusion),
    ``dimension`` (not aligned to ``PROJECTION_DIM_ALIGNMENT``), ``lora``
    (generic adapter-wrapped projection or adapter child), and ``type`` (a
    non-Linear module matched by an explicit include pattern, or an unsupported
    Linear subclass). Cosmos3 ``LoraInjectedLinear`` modules are selected as
    their high-precision adapter siblings stay outside the functional base GEMM.
    Built-in exclusions cover output heads, embeddings, vision tower encoders,
    router/gate modules, and MoE expert paths. The Cosmos3 generation presets restrict selection to
    generation-tower projections and always exclude ``net_ema``.
    """
    selected: list[str] = []
    skipped: Counter[str] = Counter()
    for path, module in model.named_modules():
        if not path:
            continue
        match_path = _strip_wrapper_segments(path)
        if _is_lora_adapter_path(match_path):
            skipped["lora"] += 1
            continue
        if not isinstance(module, nn.Linear):
            if spec.include and any(
                fnmatchcase(match_path, pattern) for pattern in spec.include
            ):
                skipped["type"] += 1
            continue
        lora_children = _has_lora_adapter_children(module)
        supported_lora = lora_children and _is_cosmos_lora_injected_linear(module)
        if lora_children and not supported_lora:
            skipped["lora"] += 1
            continue
        if type(module) is not nn.Linear and not supported_lora:
            skipped["type"] += 1
            continue
        if spec.module_preset is not None and not _is_cosmos3_generation_path(
            match_path, spec.module_preset
        ):
            skipped["name"] += 1
            continue
        if _is_default_excluded(match_path):
            skipped["name"] += 1
            continue
        if spec.include and not any(
            fnmatchcase(match_path, pattern) for pattern in spec.include
        ):
            skipped["name"] += 1
            continue
        if any(fnmatchcase(match_path, pattern) for pattern in spec.exclude):
            skipped["name"] += 1
            continue
        weight = module.weight
        if weight.ndim != 2 or any(
            dim <= 0 or dim % PROJECTION_DIM_ALIGNMENT for dim in weight.shape
        ):
            skipped["dimension"] += 1
            continue
        selected.append(path)
    return tuple(selected), dict(skipped)


def _is_default_excluded(path: str) -> bool:
    segments = path.split(".")
    if segments[-1] in _DEFAULT_EXCLUDED_NAMES:
        return True
    if segments[-1].endswith(_DEFAULT_EXCLUDED_SUFFIXES):
        return True
    if any(segment in _DEFAULT_EXCLUDED_NAMES for segment in segments[:-1]):
        return True
    if any(segment in ("router", "gate") for segment in segments[:-1]):
        return True
    if any(segment in _DEFAULT_EXCLUDED_SEGMENTS for segment in segments):
        return True
    if any(segment.startswith(_DEFAULT_EXCLUDED_PREFIXES) for segment in segments):
        return True
    if any(segment in _VISION_TOWER_SEGMENTS for segment in segments):
        return True
    return any("expert" in segment for segment in segments)


LowPrecisionProjector = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor
]


class LowPrecisionBackend(Protocol):
    """Backend that builds a functional projection for a recipe."""

    def build_projector(self, recipe: str) -> LowPrecisionProjector: ...


def apply_low_precision(
    model: nn.Module,
    fsdp_config: DictConfig,
    *,
    device_type: str | None,
    device_name: str | None,
    logger: logging.Logger,
    backend: LowPrecisionBackend | None = None,
) -> int | None:
    """Apply configured low-precision projection compute to ``model``.

    Runs after model construction and LoRA setup, before FSDP wrapping. The
    selected modules keep their identity, parameters, and state-dict keys; their
    forward uses the backend's functional projection. Returns the number of
    wrapped projections, or ``None`` when disabled.
    """
    spec = LowPrecisionSpec.from_config(fsdp_config)
    if spec is None:
        return None
    require_supported_device(device_type, device_name)
    selected, skipped = select_projection_modules(model, spec)
    if not selected:
        raise RuntimeError(
            "fsdp_config.low_precision matched no nn.Linear projection modules "
            f"(module_preset={spec.module_preset!r}, "
            f"include={list(spec.include)}, exclude={list(spec.exclude)}, "
            f"skipped={skipped})."
        )
    if backend is None:
        backend = TorchAOAscendBackend()
    before = _state_signature(model)
    projector = backend.build_projector(spec.recipe)
    _wrap_projection_forwards(model, selected, projector)
    after = _state_signature(model)
    if before != after:
        raise RuntimeError(
            "fsdp_config.low_precision changed the model parameter/buffer "
            f"contract: {_signature_diff(before, after)}."
        )
    logger.info(
        "[FSDP] Applied %s %s low precision to %d projection modules; skipped %s.",
        spec.backend,
        spec.recipe,
        len(selected),
        skipped,
    )
    return len(selected)


_ParamSignature = tuple[tuple[int, ...], torch.dtype, bool]
_BufferSignature = tuple[tuple[int, ...], torch.dtype]
_ModelSignature = tuple[dict[str, _ParamSignature], dict[str, _BufferSignature]]


def _state_signature(model: nn.Module) -> _ModelSignature:
    parameters = {
        name: (tuple(param.shape), param.dtype, param.requires_grad)
        for name, param in model.named_parameters(remove_duplicate=False)
    }
    buffers = {
        name: (tuple(buffer.shape), buffer.dtype)
        for name, buffer in model.named_buffers(remove_duplicate=False)
    }
    return parameters, buffers


def _signature_diff(before: _ModelSignature, after: _ModelSignature) -> str:
    def diff(old: dict[str, object], new: dict[str, object], label: str) -> list[str]:
        added = sorted(new.keys() - old.keys())
        removed = sorted(old.keys() - new.keys())
        changed = sorted(
            name for name in old.keys() & new.keys() if old[name] != new[name]
        )
        parts = []
        if added:
            parts.append(f"{label} added {added[:5]}")
        if removed:
            parts.append(f"{label} removed {removed[:5]}")
        if changed:
            parts.append(f"{label} changed {changed[:5]}")
        return parts

    parts = diff(before[0], after[0], "parameters") + diff(
        before[1], after[1], "buffers"
    )
    return "; ".join(parts) if parts else "signatures differ"


def _wrap_projection_forwards(
    model: nn.Module,
    selected: Sequence[str],
    projector: LowPrecisionProjector,
) -> None:
    modules = dict(model.named_modules())
    for path in selected:
        module = modules[path]
        original_forward = module.forward

        lora_children = _has_lora_adapter_children(module)
        if lora_children and not _is_cosmos_lora_injected_linear(module):
            raise RuntimeError(
                f"Unsupported LoRA wrapper at {path!r}; only Cosmos3 "
                "LoraInjectedLinear base GEMMs can run in low precision."
            )

        if lora_children:

            def forward(
                self: nn.Linear,
                input: torch.Tensor,
                *args: object,
                _forward: Callable[..., torch.Tensor] = original_forward,
                **kwargs: object,
            ) -> torch.Tensor:
                if input.numel() == 0:
                    return _forward(input, *args, **kwargs)
                base = projector(input, self.weight, self.bias)
                return base + self._lora_scale * self.lora_B(self.lora_A(input))

        else:

            def forward(
                self: nn.Linear,
                input: torch.Tensor,
                *args: object,
                _forward: Callable[..., torch.Tensor] = original_forward,
                **kwargs: object,
            ) -> torch.Tensor:
                if input.numel() == 0:
                    return _forward(input, *args, **kwargs)
                return projector(input, self.weight, self.bias)

        module.forward = types.MethodType(forward, module)

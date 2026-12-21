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

"""Shared multimodal processor loading, image preprocessing, and vision collation."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import math
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.utils.logging import get_logger

logger = get_logger()


def load_multimodal_processor(cfg: DictConfig) -> Any:
    """Load the HuggingFace multimodal processor configured for the actor."""
    from transformers import AutoProcessor

    model_path = (
        OmegaConf.select(cfg, "actor.model.model_path", default=None)
        or OmegaConf.select(cfg, "actor.tokenizer.tokenizer_model", default=None)
        or OmegaConf.select(cfg, "rollout.model.model_path", default=None)
    )
    if not model_path:
        raise ValueError(
            "Cannot load multimodal AutoProcessor: none of "
            "actor.model.model_path, actor.tokenizer.tokenizer_model, or "
            "rollout.model.model_path is configured."
        )
    trust_remote_code = bool(
        OmegaConf.select(cfg, "actor.model.trust_remote_code", default=True)
    )
    return AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
    )


def _is_valid_token_id(value: Any, unk_token_id: int | None = None) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
        and (unk_token_id is None or value != unk_token_id)
    )


def get_visual_special_token_ids(config_or_processor: Any) -> list[int]:
    """Extract sorted unique visual special token IDs from a config, processor, or tokenizer.

    Args:
        config_or_processor: HuggingFace model config, processor, or tokenizer.

    Returns:
        Sorted list of valid integer visual special token IDs (empty if none exist).
    """
    visual_special_token_attrs = (
        "vision_start_token_id",
        "vision_end_token_id",
        "image_token_id",
        "video_token_id",
    )
    default_visual_special_tokens = (
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    )
    tokenizer = getattr(config_or_processor, "tokenizer", config_or_processor)
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    token_ids: set[int] = set()

    candidates = [config_or_processor]
    nested_config = getattr(config_or_processor, "config", None)
    if nested_config is not None:
        candidates.append(nested_config)
    vision_config = getattr(config_or_processor, "vision_config", None)
    if vision_config is not None:
        candidates.append(vision_config)
    if tokenizer is not config_or_processor:
        candidates.append(tokenizer)

    for source in candidates:
        for attr in visual_special_token_attrs:
            token_id = getattr(source, attr, None)
            if _is_valid_token_id(token_id, unk_token_id):
                token_ids.add(token_id)

    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab = get_vocab()
        if isinstance(vocab, dict):
            for token_str in default_visual_special_tokens:
                token_id = vocab.get(token_str)
                if _is_valid_token_id(token_id, unk_token_id):
                    token_ids.add(token_id)

    return sorted(token_ids)


def _resolve_model_config_file(model_path: str, filename: str) -> Path | None:
    """Resolve ``filename`` from a local checkpoint dir or offline Hub cache."""
    if not model_path:
        return None
    path = Path(model_path) / filename
    if path.is_file():
        return path
    if path.is_absolute() or Path(model_path).is_dir():
        return None
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.errors import HFValidationError

    try:
        cached = try_to_load_from_cache(model_path, filename)
    except HFValidationError:
        return None
    return Path(cached) if isinstance(cached, str) else None


def get_visual_special_token_ids_from_config_file(model_path: str) -> list[int]:
    """Read visual special token IDs offline from ``config.json`` if present.

    Checks local checkpoint directories first and falls back to the offline
    HuggingFace Hub cache without triggering network downloads.
    """
    config_file = _resolve_model_config_file(model_path, "config.json")
    if config_file is None:
        return []
    raw = json.loads(config_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []
    attrs = (
        "vision_start_token_id",
        "vision_end_token_id",
        "image_token_id",
        "video_token_id",
    )
    sources = [raw]
    vision_cfg = raw.get("vision_config")
    if isinstance(vision_cfg, dict):
        sources.append(vision_cfg)
    text_cfg = raw.get("text_config")
    if isinstance(text_cfg, dict):
        sources.append(text_cfg)
    token_ids: set[int] = set()
    for source in sources:
        for attr in attrs:
            val = source.get(attr)
            if _is_valid_token_id(val):
                token_ids.add(val)
    return sorted(token_ids)


ImageTokenEstimator = Callable[[bytes], int]
ImageTokenEstimatorBuilder = Callable[[dict[str, Any]], ImageTokenEstimator | None]
IMAGE_TOKEN_ESTIMATOR_REGISTRY: dict[str, ImageTokenEstimatorBuilder] = {}


def _int_or_default(value: Any, default: int) -> int:
    return default if value is None else int(value)


def register_image_token_estimator(
    *processor_types: str,
) -> Callable[[ImageTokenEstimatorBuilder], ImageTokenEstimatorBuilder]:
    """Register a visual-token estimator builder for HF processor type names.

    Builders receive a parsed ``preprocessor_config.json`` dict (or
    ``image_processor.to_dict()``) and return a lightweight
    ``(image_bytes: bytes) -> int`` callable, or ``None`` if disabled.
    Out-of-tree VLM families can register via ``RLINF_EXT_MODULE``'s
    ``register()`` hook without modifying RLinf source files.
    """
    if not processor_types or any(
        not isinstance(name, str) or not name for name in processor_types
    ):
        raise ValueError(
            "register_image_token_estimator requires one or more non-empty "
            "processor type names."
        )

    def _decorator(
        builder: ImageTokenEstimatorBuilder,
    ) -> ImageTokenEstimatorBuilder:
        for name in processor_types:
            IMAGE_TOKEN_ESTIMATOR_REGISTRY[name] = builder
        return builder

    return _decorator


def resolve_image_token_id(processor_or_tokenizer: Any) -> int:
    """Resolve the single image placeholder token ID from a HF processor or tokenizer."""
    tokenizer = getattr(processor_or_tokenizer, "tokenizer", processor_or_tokenizer)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for obj in (processor_or_tokenizer, tokenizer):
        token_id = getattr(obj, "image_token_id", None)
        if _is_valid_token_id(token_id, unk_id):
            return token_id
    convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert_fn):
        candidates: list[str] = []
        image_token = getattr(processor_or_tokenizer, "image_token", None)
        if isinstance(image_token, str) and image_token:
            candidates.append(image_token)
        candidates.append("<|image_pad|>")
        for token_str in candidates:
            token_id = convert_fn(token_str)
            if _is_valid_token_id(token_id, unk_id):
                return token_id
    raise ValueError(
        "Unable to resolve image_token_id from multimodal processor or tokenizer."
    )


def get_image_placeholder_token_id_from_config_file(model_path: str) -> int | None:
    """Read ``image_token_id`` offline from ``config.json`` if present."""
    config_file = _resolve_model_config_file(model_path, "config.json")
    if config_file is None:
        return None
    raw = json.loads(config_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    sources = [raw]
    for subkey in ("vision_config", "text_config"):
        sub = raw.get(subkey)
        if isinstance(sub, dict):
            sources.append(sub)
    for source in sources:
        val = source.get("image_token_id")
        if _is_valid_token_id(val):
            return val
    return None


def _estimate_qwen_vl_image_tokens(
    image_bytes: bytes,
    *,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> int:
    """Compute Qwen-VL merged visual token count from an image header."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as opened:
        width, height = opened.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}.")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return (h_bar // factor) * (w_bar // factor)


@register_image_token_estimator(
    "Qwen2VLImageProcessor",
    "Qwen2VLImageProcessorFast",
    "Qwen2VLImageProcessorPil",
    "Qwen3VLImageProcessor",
    "Qwen3VLImageProcessorFast",
)
def _build_qwen_vl_image_token_estimator(
    preprocessor_cfg: dict[str, Any],
) -> ImageTokenEstimator | None:
    """Build a Qwen-VL smart-resize visual token estimator from preprocessor config."""
    patch_size = _int_or_default(preprocessor_cfg.get("patch_size"), 14)
    merge_size = _int_or_default(preprocessor_cfg.get("merge_size"), 2)
    factor = patch_size * merge_size
    size = preprocessor_cfg.get("size")
    if isinstance(size, Mapping):
        min_raw = size.get("shortest_edge")
        max_raw = size.get("longest_edge")
    else:
        min_raw = getattr(size, "shortest_edge", None)
        max_raw = getattr(size, "longest_edge", None)
    if min_raw is None:
        min_raw = preprocessor_cfg.get("min_pixels")
    if max_raw is None:
        max_raw = preprocessor_cfg.get("max_pixels")
    min_pixels = _int_or_default(min_raw, 56 * 56)
    max_pixels = _int_or_default(max_raw, 28 * 28 * 1280)
    if factor <= 0 or not 0 < min_pixels <= max_pixels:
        return None

    def _estimate(image_bytes: bytes) -> int:
        return _estimate_qwen_vl_image_tokens(
            image_bytes,
            factor=factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

    return _estimate


def _preprocessor_config_dict(source: Any) -> tuple[dict[str, Any] | None, str]:
    """Normalize a checkpoint path, config dict, or HF processor into a config dict."""
    if isinstance(source, (str, Path)):
        model_path = str(source)
        cfg_path = _resolve_model_config_file(model_path, "preprocessor_config.json")
        if cfg_path is None:
            return None, model_path
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return (raw if isinstance(raw, dict) else None), model_path
    if isinstance(source, dict):
        return source, "<dict>"
    image_processor = getattr(source, "image_processor", source)
    to_dict = getattr(image_processor, "to_dict", None)
    if callable(to_dict):
        raw = to_dict()
        if isinstance(raw, dict):
            raw = dict(raw)
            raw.setdefault("image_processor_type", type(image_processor).__name__)
            if image_processor is not source:
                raw.setdefault("processor_class", type(source).__name__)
            return raw, type(source).__name__
    return None, type(source).__name__


def build_image_token_estimator(source: Any) -> ImageTokenEstimator | None:
    """Resolve a registered visual-token estimator from a model path, config dict, or processor.

    Checks ``image_processor_type`` and ``processor_class`` against
    :data:`IMAGE_TOKEN_ESTIMATOR_REGISTRY`. Returns ``None`` cleanly for text-only
    checkpoints (no ``preprocessor_config.json``) or unregistered vision processors
    (logging a warning with registration instructions).
    """
    raw, source_label = _preprocessor_config_dict(source)
    if raw is None:
        return None
    proc_type = raw.get("image_processor_type")
    if isinstance(proc_type, str) and proc_type:
        builder = IMAGE_TOKEN_ESTIMATOR_REGISTRY.get(proc_type)
        if builder is not None:
            return builder(raw)
    proc_class = raw.get("processor_class")
    if isinstance(proc_class, str) and proc_class:
        builder = IMAGE_TOKEN_ESTIMATOR_REGISTRY.get(proc_class)
        if builder is not None:
            return builder(raw)
    unrecognized = proc_type or proc_class
    if isinstance(unrecognized, str) and unrecognized:
        logger.warning(
            "No visual token estimator registered for image processor %r "
            "(source=%s); pre-flight visual prompt length estimation is "
            "disabled. Register one with "
            "rlinf.utils.multimodal.register_image_token_estimator(%r) "
            "(or via RLINF_EXT_MODULE for out-of-tree models).",
            unrecognized,
            source_label,
            unrecognized,
        )
    return None


def process_single_image(
    image_bytes: bytes,
    processor: Any,
    *,
    dtype: torch.dtype | None = None,
    device: str | None = None,
    cache: MutableMapping[
        tuple[str, torch.dtype | None, str | None],
        tuple[torch.Tensor, torch.Tensor, int],
    ]
    | None = None,
    cache_max_items: int | None = 1024,
    cache_max_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Preprocess one raw image into ``(pixel_values, image_grid_thw, num_tokens)``."""
    use_cache = (
        cache is not None
        and (cache_max_items is None or cache_max_items > 0)
        and (cache_max_bytes is None or cache_max_bytes > 0)
    )
    cache_key = (
        (hashlib.sha256(image_bytes).hexdigest(), dtype, device)
        if use_cache
        else ("", None, None)
    )
    if use_cache:
        cached = cache.get(cache_key)
        if cached is not None:
            cache[cache_key] = cache.pop(cache_key)
            return cached

    from PIL import Image

    image_processor = getattr(processor, "image_processor", processor)
    with Image.open(io.BytesIO(image_bytes)) as opened:
        rgb = opened.convert("RGB")
    try:
        kwargs: dict[str, Any] = {
            "images": [rgb],
            "return_tensors": "pt",
        }
        preprocess_fn = getattr(image_processor, "preprocess", image_processor)
        params = inspect.signature(preprocess_fn).parameters
        if device is not None and (
            "device" in params
            or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
        ):
            kwargs["device"] = device
        features = image_processor(**kwargs)
    finally:
        rgb.close()

    if "pixel_values" not in features:
        raise ValueError(
            f"Image processor {type(image_processor).__name__!r} did not return "
            f"'pixel_values'; got keys {sorted(features)}."
        )
    pixel_values = features["pixel_values"]
    if not torch.is_tensor(pixel_values):
        pixel_values = torch.as_tensor(pixel_values)
    if dtype is not None and pixel_values.dtype != dtype:
        pixel_values = pixel_values.to(dtype)
    if "image_grid_thw" not in features:
        raise NotImplementedError(
            f"process_single_image currently requires Qwen-VL style "
            f"'image_grid_thw' output, which {type(image_processor).__name__!r} "
            f"did not return (got keys {sorted(features)}). Non-grid vision "
            "processors require a model-specific multimodal assembly adapter."
        )
    image_grid_thw = features["image_grid_thw"]
    if not torch.is_tensor(image_grid_thw):
        image_grid_thw = torch.as_tensor(image_grid_thw, dtype=torch.long)
    image_grid_thw = image_grid_thw.reshape(-1, 3).to(dtype=torch.long)

    merge_size = int(getattr(image_processor, "merge_size", 2))
    num_tokens = int(image_grid_thw.prod(dim=1).sum().item()) // (merge_size**2)
    result = (
        pixel_values.detach().cpu().contiguous(),
        image_grid_thw.detach().cpu().contiguous(),
        num_tokens,
    )
    if use_cache:
        entry_bytes = result[0].nbytes + result[1].nbytes
        if cache_max_bytes is None or entry_bytes <= cache_max_bytes:
            cache.pop(cache_key, None)
            cached_bytes = (
                sum(p.nbytes + g.nbytes for p, g, _ in cache.values())
                if cache_max_bytes is not None
                else 0
            )
            while cache and (
                (cache_max_items is not None and len(cache) >= cache_max_items)
                or (
                    cache_max_bytes is not None
                    and cached_bytes + entry_bytes > cache_max_bytes
                )
            ):
                evicted = cache.pop(next(iter(cache)), None)
                if evicted is not None and cache_max_bytes is not None:
                    cached_bytes -= evicted[0].nbytes + evicted[1].nbytes
            cache[cache_key] = result
    return result


def build_mm_token_type_ids(
    seq_len: int, image_spans: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Build 1D int64 ``mm_token_type_ids`` (0=text, 1=image) for real spans.

    Args:
        seq_len: Total token sequence length.
        image_spans: Half-open ``[start, end)`` spans of image pad tokens.

    Returns:
        1D ``torch.long`` tensor of shape ``(seq_len,)``.
    """
    token_types = torch.zeros(seq_len, dtype=torch.long)
    for start, end in image_spans:
        if not (0 <= start < end <= seq_len):
            raise ValueError(
                f"Image span [{start}, {end}) must lie within sequence length {seq_len}."
            )
        token_types[start:end] = 1
    return token_types


def _normalize_tensor_list(
    value: torch.Tensor | Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    if torch.is_tensor(value):
        return [value]
    return list(value)


def collate_vision_tensors(
    payloads: Sequence[dict[str, Any] | None],
    device: str | torch.device,
    *,
    require_paired_grids: bool = False,
) -> dict[str, torch.Tensor]:
    """Concatenate per-row vision tensors in row order and move them to ``device``.

    Skips ``None`` entries and ``mm_token_type_ids`` (which backends align with
    their own sequence layout).

    Args:
        payloads: Per-row multimodal payload dicts (``None`` for text-only rows).
        device: Target accelerator device.
        require_paired_grids: When ``True``, require ``pixel_values``/``image_grid_thw``
            and ``pixel_values_videos``/``video_grid_thw`` to appear in pairs.

    Returns:
        Dict mapping each present vision key to its concatenated tensor on ``device``.
    """
    tensor_chunks: dict[str, list[torch.Tensor]] = {}
    for row, entry in enumerate(payloads):
        if not entry:
            continue
        if require_paired_grids:
            if (entry.get("pixel_values") is not None) != (
                entry.get("image_grid_thw") is not None
            ):
                raise ValueError(
                    f"Row {row} must provide pixel_values and image_grid_thw together."
                )
            if (entry.get("pixel_values_videos") is not None) != (
                entry.get("video_grid_thw") is not None
            ):
                raise ValueError(
                    f"Row {row} must provide pixel_values_videos and video_grid_thw together."
                )
        for key, value in entry.items():
            if key == "mm_token_type_ids" or value is None:
                continue
            chunks = _normalize_tensor_list(value)
            if chunks:
                tensor_chunks.setdefault(key, []).extend(chunks)

    return {
        key: torch.cat(chunks, dim=0).to(device)
        for key, chunks in tensor_chunks.items()
    }

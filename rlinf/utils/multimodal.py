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

"""Generic multimodal image preprocessing, token-type masking, and collation helpers."""

import hashlib
import inspect
import io
import threading
from collections import OrderedDict
from collections.abc import MutableMapping, Sequence
from typing import Any

import torch

_DEFAULT_IMAGE_CACHE_MAX_ITEMS = 1024
_IMAGE_CACHE_LOCK = threading.Lock()


def _image_processor_pixel_policy(
    image_processor: Any,
) -> tuple[int, int, int, int]:
    """Return ``(min_pixels, max_pixels, patch_size, merge_size)`` for vision preprocessing."""
    patch_size = int(getattr(image_processor, "patch_size", 14))
    merge_size = int(getattr(image_processor, "merge_size", 2))
    factor = patch_size * merge_size
    size = getattr(image_processor, "size", None) or {}
    min_pixels = int(
        size["shortest_edge"]
        if "shortest_edge" in size
        else getattr(image_processor, "min_pixels", 56 * 56)
    )
    max_pixels = int(
        size["longest_edge"]
        if "longest_edge" in size
        else getattr(image_processor, "max_pixels", 28 * 28 * 1280)
    )
    if factor <= 0 or not 0 < min_pixels <= max_pixels:
        raise ValueError(
            f"Invalid image pixel policy: factor={factor}, min={min_pixels}, max={max_pixels}."
        )
    return min_pixels, max_pixels, patch_size, merge_size


def process_single_image(
    image_bytes: bytes,
    processor: Any,
    *,
    dtype: torch.dtype | None = None,
    cache: MutableMapping[
        tuple[str, torch.dtype | None, int, int, int, int],
        tuple[torch.Tensor, torch.Tensor, int],
    ]
    | None = None,
    cache_max_items: int = _DEFAULT_IMAGE_CACHE_MAX_ITEMS,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Preprocess one raw Qwen-VL image into ``(pixel_values, image_grid_thw, num_tokens)``."""
    image_processor = getattr(processor, "image_processor", processor)
    min_pixels, max_pixels, patch_size, merge_size = _image_processor_pixel_policy(
        image_processor
    )
    use_cache = cache is not None and cache_max_items > 0
    cache_key = (
        (
            hashlib.sha256(image_bytes).hexdigest(),
            dtype,
            min_pixels,
            max_pixels,
            patch_size,
            merge_size,
        )
        if use_cache
        else None
    )
    if use_cache:
        with _IMAGE_CACHE_LOCK:
            cached = cache.get(cache_key)
            if cached is not None:
                if isinstance(cache, OrderedDict):
                    cache.move_to_end(cache_key)
                else:
                    cache[cache_key] = cache.pop(cache_key)
                return cached

    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as opened:
        rgb = opened.convert("RGB")
    try:
        kwargs: dict[str, Any] = {
            "images": [rgb],
            "return_tensors": "pt",
            "size": {"shortest_edge": min_pixels, "longest_edge": max_pixels},
        }
        preprocess_fn = getattr(image_processor, "preprocess", image_processor)
        params = inspect.signature(preprocess_fn).parameters
        if "device" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        ):
            kwargs["device"] = "cpu"
        features = image_processor(**kwargs)
    finally:
        rgb.close()

    pixel_values = features["pixel_values"]
    if not torch.is_tensor(pixel_values):
        pixel_values = torch.as_tensor(pixel_values)
    if dtype is not None and pixel_values.dtype != dtype:
        pixel_values = pixel_values.to(dtype)
    image_grid_thw = features["image_grid_thw"]
    if not torch.is_tensor(image_grid_thw):
        image_grid_thw = torch.as_tensor(image_grid_thw, dtype=torch.long)
    image_grid_thw = image_grid_thw.reshape(-1, 3).to(dtype=torch.long)

    num_tokens = int(image_grid_thw.prod(dim=1).sum().item()) // (merge_size**2)
    if num_tokens <= 0:
        raise ValueError(
            f"Preprocessed image produced non-positive token count ({num_tokens}) "
            f"for grid {image_grid_thw.tolist()} and merge_size={merge_size}."
        )
    result = (pixel_values.contiguous(), image_grid_thw.contiguous(), num_tokens)
    if use_cache:
        with _IMAGE_CACHE_LOCK:
            if cache_key in cache:
                if isinstance(cache, OrderedDict):
                    cache.move_to_end(cache_key)
                else:
                    cache.pop(cache_key, None)
                cache[cache_key] = result
            else:
                while len(cache) >= cache_max_items and cache:
                    if isinstance(cache, OrderedDict):
                        cache.popitem(last=False)
                    else:
                        cache.pop(next(iter(cache)), None)
                cache[cache_key] = result
    return result


def build_mm_token_type_ids(
    seq_len: int, image_spans: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Build 1D uint8 ``mm_token_type_ids`` (0=text, 1=image) for real spans."""
    token_types = torch.zeros(seq_len, dtype=torch.uint8)
    for start, end in image_spans:
        if not (0 < start < end < seq_len):
            raise ValueError(
                f"Image span [{start}, {end}) must lie strictly inside sequence length {seq_len}."
            )
        token_types[start:end] = 1
    return token_types


def _normalize_tensor_list(
    value: torch.Tensor | Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    if torch.is_tensor(value):
        return [value]
    return list(value)


def _collate_multimodal_payloads(
    non_empty: list[dict],
    device: str | torch.device,
) -> dict[str, torch.Tensor]:
    grouped: dict[str, list[torch.Tensor]] = {}
    for inputs in non_empty:
        for key, value in inputs.items():
            grouped.setdefault(key, []).extend(_normalize_tensor_list(value))
    return {key: torch.cat(parts, dim=0).to(device) for key, parts in grouped.items()}


def collate_fsdp_multimodal_inputs(
    payloads: list[dict | None],
    device: str | torch.device,
) -> dict[str, torch.Tensor]:
    """Collate non-empty per-row multimodal tensors for FSDP forward passes."""
    non_empty = [inputs for inputs in payloads if inputs]
    if not non_empty:
        return {}
    if any("mm_token_type_ids" in inputs for inputs in non_empty):
        raise ValueError(
            "Aligned multi-turn multimodal inputs with mm_token_type_ids require "
            "Megatron-Bridge, not FSDP."
        )
    return _collate_multimodal_payloads(non_empty, device)


def materialize_multimodal_inputs(
    payloads: list[dict | None],
    device: str | torch.device,
    *,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    aligned_mode: bool = False,
) -> dict[str, torch.Tensor]:
    """Build one microbatch's multimodal tensors and optional ``mm_token_type_ids``."""
    if not aligned_mode:
        non_empty = [entry for entry in payloads if entry]
        if any("mm_token_type_ids" in entry for entry in non_empty):
            raise ValueError(
                "Aligned multimodal rows with mm_token_type_ids require "
                "rollout.sglang.align_multimodal_inputs=True."
            )
        return _collate_multimodal_payloads(non_empty, device) if non_empty else {}
    if input_ids is None or attention_mask is None:
        raise ValueError(
            "aligned_mode=True requires both input_ids and attention_mask."
        )
    pixels: list[torch.Tensor] = []
    grids: list[torch.Tensor] = []
    token_types = torch.zeros(input_ids.shape, dtype=torch.uint8)
    if not payloads:
        payloads = [None] * input_ids.shape[0]
    if len(payloads) != input_ids.shape[0]:
        raise ValueError(
            "Aligned multi_modal_inputs must align with the training batch: "
            f"expected {input_ids.shape[0]} rows, got {len(payloads)}."
        )

    for row, entry in enumerate(payloads):
        if not entry:
            continue
        if "mm_token_type_ids" not in entry:
            raise ValueError(
                "Aligned multimodal training rows must include mm_token_type_ids."
            )
        row_mask = attention_mask[row].bool().cpu()
        valid_len = int(row_mask.sum().item())
        row_types = torch.as_tensor(entry["mm_token_type_ids"], dtype=torch.uint8).cpu()
        if row_types.ndim != 1:
            raise ValueError(
                f"Row {row} mm_token_type_ids must be 1D, "
                f"got shape {tuple(row_types.shape)}."
            )
        if len(row_types) > valid_len:
            raise ValueError(
                f"Row {row} mm_token_type_ids length ({len(row_types)}) exceeds "
                f"active sequence length ({valid_len})."
            )
        if len(row_types) < valid_len:
            padded_types = torch.zeros(valid_len, dtype=torch.uint8)
            padded_types[: len(row_types)] = row_types
            row_types = padded_types
        token_types[row, row_mask] = row_types
        if "pixel_values" not in entry or "image_grid_thw" not in entry:
            raise ValueError(
                "Aligned multimodal training rows must include pixel_values "
                "and image_grid_thw."
            )
        pixels.extend(_normalize_tensor_list(entry["pixel_values"]))
        grids.extend(_normalize_tensor_list(entry["image_grid_thw"]))

    result: dict[str, torch.Tensor] = {"mm_token_type_ids": token_types.to(device)}
    if not pixels:
        return result
    return {
        **result,
        "pixel_values": torch.cat(pixels, dim=0).to(device),
        "image_grid_thw": torch.cat(grids, dim=0).to(device),
    }


def dense_token_inputs(batch: dict) -> dict:
    """Pad ragged microbatch token inputs before Bridge embeds its inputs."""
    if torch.is_tensor(batch["input_ids"]):
        return batch
    from torch.nn.utils.rnn import pad_sequence

    tokens = pad_sequence(batch["input_ids"], batch_first=True)
    if "attention_mask" in batch:
        mask = pad_sequence(batch["attention_mask"], batch_first=True)
    else:
        lengths = torch.tensor(
            [len(row) for row in batch["input_ids"]], device=tokens.device
        )
        mask = (
            torch.arange(tokens.shape[1], device=tokens.device)[None, :]
            < lengths[:, None]
        )
    return {
        **batch,
        "input_ids": tokens,
        "attention_mask": mask,
    }

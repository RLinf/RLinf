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

"""Pure-CPU Qwen-VL image preprocessing and span helpers for SGLang alignment."""

import base64
import hashlib
import inspect
import io
import os
import re
import threading
from collections import OrderedDict
from collections.abc import MutableMapping, Sequence
from typing import Any

import torch

IMAGE_SPANS_PARAM = "rlinf_image_spans"
EXTERNAL_MM_PROCESSOR_PACKAGE = "rlinf.hybrid_engines.sglang.multimodal.processors"
MIN_MULTIMODAL_SGLANG_VERSION = "0.5.12.post1"
_DEFAULT_IMAGE_CACHE_MAX_ITEMS = 4096
_IMAGE_CACHE_LOCK = threading.Lock()
_SPAN_TAG_RE = re.compile(
    r"^data:[^;,]*;rlinf_span=(\d+)-(\d+);base64,(.+)$", re.DOTALL
)


def qwen_image_processor_policy(
    image_processor: Any,
) -> tuple[int, int, int]:
    """Return ``(factor, min_pixels, max_pixels)`` matching SGLang ``QwenVLImageProcessor``."""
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
            f"Invalid Qwen-VL image policy: factor={factor}, min={min_pixels}, max={max_pixels}."
        )
    return factor, min_pixels, max_pixels


def process_single_image(
    image_bytes: bytes,
    processor: Any,
    *,
    dtype: torch.dtype | None = None,
    cache: MutableMapping[
        tuple[str, torch.dtype | None], tuple[torch.Tensor, torch.Tensor, int]
    ]
    | None = None,
    cache_max_items: int = _DEFAULT_IMAGE_CACHE_MAX_ITEMS,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Preprocess one raw Qwen-VL image into ``(pixel_values, image_grid_thw, num_tokens)``."""
    use_cache = cache is not None and cache_max_items > 0
    cache_key = (
        (hashlib.sha256(image_bytes).hexdigest(), dtype) if use_cache else ("", None)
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

    image_processor = getattr(processor, "image_processor", processor)
    _factor, min_pixels, max_pixels = qwen_image_processor_policy(image_processor)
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

    merge_size = int(getattr(image_processor, "merge_size", 2))
    num_tokens = int(image_grid_thw.prod(dim=1).sum().item()) // (merge_size**2)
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


def ensure_multimodal_processor_env(sglang_version: object) -> None:
    """Validate SGLang version and register the RLinf multimodal processor."""
    from packaging.version import parse

    if parse(str(sglang_version)) < parse(MIN_MULTIMODAL_SGLANG_VERSION):
        raise ValueError(
            f"Aligned multimodal rollouts require SGLang >= {MIN_MULTIMODAL_SGLANG_VERSION}, "
            f"got {sglang_version}."
        )
    current = os.environ.get("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE")
    if not current:
        os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"] = (
            EXTERNAL_MM_PROCESSOR_PACKAGE
        )
    elif current != EXTERNAL_MM_PROCESSOR_PACKAGE:
        raise ValueError(
            f"SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE is set to {current!r}, "
            f"but aligned multimodal rollouts require {EXTERNAL_MM_PROCESSOR_PACKAGE!r}."
        )


def validate_image_spans(
    tokens: Sequence[int],
    spans: Sequence[Sequence[int]],
    *,
    vision_start_id: int,
    image_pad_id: int,
    vision_end_id: int,
    image_count: int,
) -> list[tuple[int, int]]:
    """Validate ordered, disjoint half-open ``[start, end)`` image pad spans."""
    if not spans or len(spans) != image_count:
        raise ValueError(
            "Aligned multimodal rollouts require one explicit image span per image: "
            f"got {len(spans) if spans else 0} spans for {image_count} images."
        )
    validated: list[tuple[int, int]] = []
    cursor = 0
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise ValueError(f"Expected [start, end) image span, got {span!r}.")
        start, end = span
        if (
            type(start) is not int
            or type(end) is not int
            or not (cursor <= start - 1 < start < end < len(tokens))
        ):
            raise ValueError(
                f"Image span [{start}, {end}) must be ordered, disjoint, and bounded "
                f"inside prompt length {len(tokens)} (cursor={cursor})."
            )
        if (
            tokens[start - 1] != vision_start_id
            or tokens[end] != vision_end_id
            or list(tokens[start:end]) != [image_pad_id] * (end - start)
        ):
            raise ValueError(
                f"Image span [{start}, {end}) does not match the structured prompt markers."
            )
        validated.append((start, end))
        cursor = end + 1
    return validated


def encode_span_tagged_image_data(
    raw_images: Sequence[bytes],
    spans: Sequence[Sequence[int]],
) -> list[str]:
    """Encode raw image bytes as RFC 2397 data URLs carrying ``rlinf_span=start-end``.

    ``sglang_router`` deserializes ``POST /generate`` into a typed Rust struct
    that strips ``sampling_params.custom_params`` while preserving ``image_data``
    strings verbatim. Tagging each ``image_data`` entry preserves explicit token
    spans across the router without relying on untyped sampling fields.
    """
    if len(raw_images) != len(spans):
        raise ValueError(
            f"raw_images ({len(raw_images)}) and spans ({len(spans)}) length mismatch."
        )
    encoded: list[str] = []
    for raw, span in zip(raw_images, spans, strict=True):
        if (
            not isinstance(span, (list, tuple))
            or len(span) != 2
            or type(span[0]) is not int
            or type(span[1]) is not int
            or span[0] < 0
            or span[1] <= span[0]
        ):
            raise ValueError(f"Invalid [start, end) image span: {span!r}.")
        b64 = base64.b64encode(bytes(raw)).decode("ascii")
        encoded.append(f"data:image/png;rlinf_span={span[0]}-{span[1]};base64,{b64}")
    return encoded


def extract_span_tagged_image_data(
    image_data: Any,
) -> tuple[list[list[int]] | None, Any]:
    """Unwrap ``rlinf_span=start-end`` data URLs into ``(spans, raw_bytes_list)``."""
    if not isinstance(image_data, (list, tuple)) or not image_data:
        return None, image_data
    matches = [
        _SPAN_TAG_RE.match(item) if isinstance(item, str) else None
        for item in image_data
    ]
    if not any(matches):
        return None, image_data
    if not all(matches):
        raise ValueError(
            "Mixed span-tagged and untagged items in image_data are not supported."
        )
    spans = [[int(m.group(1)), int(m.group(2))] for m in matches if m is not None]
    clean_images = [
        base64.b64decode(m.group(3), validate=True) for m in matches if m is not None
    ]
    return spans, clean_images

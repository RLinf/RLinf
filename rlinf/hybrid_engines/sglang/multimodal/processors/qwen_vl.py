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

"""Qwen-VL span-isolated SGLang processor discovered via SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE."""

import contextvars
import copy
import hashlib
import re
import threading
from collections import OrderedDict
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass, replace

import torch

from ..qwen_vl import (
    IMAGE_SPANS_PARAM,
    SUPPORTED_ALIGNED_QWEN_ARCHITECTURES,
    validate_image_spans,
)

_DEFAULT_ALIGNED_ITEM_CACHE_MAX_ITEMS = 512
_BASE64_PAYLOAD_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")
_INLINE_BASE64_IMAGE_PREFIXES = ("iVBORw0KGgo", "/9j/", "R0lGOD", "UklGR")

_ALIGNED_CPU_PREPROCESS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rlinf_aligned_cpu_preprocess", default=False
)


def _is_inline_cacheable_image(image: object) -> bool:
    """Return True only for immutable inline image payloads (never paths or URLs)."""
    if isinstance(image, bytes):
        return True
    if not isinstance(image, str):
        return False
    if image.startswith("data:"):
        return True
    if image.startswith(("http://", "https://", "file://", "./", "../")):
        return False
    return (
        len(image) >= 64
        and len(image) % 4 == 0
        and image.startswith(_INLINE_BASE64_IMAGE_PREFIXES)
        and bool(_BASE64_PAYLOAD_RE.fullmatch(image))
    )


def _inline_image_cache_key(image: bytes | str) -> bytes:
    """Hash an inline image payload with a type tag to prevent bytes/str collisions."""
    if isinstance(image, bytes):
        return hashlib.sha256(b"B" + image).digest()
    return hashlib.sha256(b"S" + image.encode("utf-8")).digest()


def _struct_or_dataclass_field_names(obj) -> set[str]:
    """Return mutable field names for a dataclass or msgspec.Struct container."""
    if is_dataclass(obj):
        return {f.name for f in dataclass_fields(obj)}
    struct_fields = getattr(type(obj), "__struct_fields__", None)
    if struct_fields is not None:
        return set(struct_fields)
    return set()


def _replace_fields(obj, **changes):
    """Copy a dataclass or msgspec.Struct (SGLang >= 0.5.19) with updated fields."""
    if is_dataclass(obj):
        return replace(obj, **changes)
    import msgspec

    if isinstance(obj, msgspec.Struct):
        return msgspec.structs.replace(obj, **changes)
    raise TypeError(
        f"Unsupported multimodal container type for replacement: {type(obj).__name__}"
    )


def _clone_mm_item(item):
    """Return an isolated per-request copy so SGLang release_features() cannot mutate cache."""
    specific = getattr(item, "model_specific_data", None)
    if isinstance(specific, dict):
        return _replace_fields(item, model_specific_data=dict(specific))
    return _replace_fields(item)


def _prepare_cached_mm_item(raw_item):
    """Detach and copy CPU tensors from a single-image item for thread-safe LRU reuse."""
    feat = getattr(raw_item, "feature", None)
    offsets = getattr(raw_item, "offsets", None)
    if (
        not isinstance(feat, torch.Tensor)
        or feat.device.type != "cpu"
        or not offsets
        or len(offsets) != 1
    ):
        return None
    left, right = offsets[0]
    width = right - left + 1
    field_names = _struct_or_dataclass_field_names(raw_item)
    updates = {
        "feature": feat.detach().cpu().contiguous().clone(),
        "offsets": [(0, width - 1)],
    }
    specific = getattr(raw_item, "model_specific_data", None)
    if isinstance(specific, dict):
        updates["model_specific_data"] = {
            mk: (mv.detach().cpu().clone() if torch.is_tensor(mv) else copy.copy(mv))
            for mk, mv in specific.items()
        }
    if "image_grid_thw" in field_names:
        grid = getattr(raw_item, "image_grid_thw", None)
        if torch.is_tensor(grid):
            updates["image_grid_thw"] = grid.detach().cpu().clone()
    if "hash" in field_names:
        updates["hash"] = None
    if "pad_value" in field_names:
        updates["pad_value"] = None
    cached_item = _replace_fields(raw_item, **updates)
    set_pad_fn = getattr(cached_item, "set_pad_value", None)
    if callable(set_pad_fn):
        try:
            from sglang.srt.environ import envs

            skip_hash = bool(envs.SGLANG_MM_SKIP_COMPUTE_HASH.get())
        except ImportError:
            skip_hash = False
        if not skip_hash:
            set_pad_fn()
    return cached_item


_SEQUENCE_RESET_FIELDS = (
    "mrope_positions",
    "mrope_position_delta",
    "padded_input_ids",
    "vision_position_ids",
    "media_nums_per_sample",
    "visible_frame_counts",
    "token_type_ids",
)


def _reset_sequence_field_updates(native) -> dict[str, None]:
    """Return None overrides for sequence-specific optional fields present on native."""
    field_names = _struct_or_dataclass_field_names(native)
    return {name: None for name in _SEQUENCE_RESET_FIELDS if name in field_names}


def _build_template_output(native):
    """Strip sequence-specific tensors/items from native output to reuse container metadata."""
    updates = {"input_ids": [], "mm_items": [], **_reset_sequence_field_updates(native)}
    return _replace_fields(native, **updates)


try:
    from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
except ImportError:
    pass
else:
    _SUPPORTED_QWEN_MODEL_NAMES = SUPPORTED_ALIGNED_QWEN_ARCHITECTURES
    _QWEN_MODELS = [
        model
        for model in QwenVLImageProcessor.models
        if model.__name__ in _SUPPORTED_QWEN_MODEL_NAMES
    ]

    class AlignedQwenVLProcessor(QwenVLImageProcessor):
        """Process only marked image spans so literal media tokens stay plain text.

        Registered automatically via ``SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`` when
        ``rollout.sglang.align_multimodal_inputs`` is enabled. Forces CPU image
        preprocessing so pixels match ``process_single_image()`` across CUDA hosts,
        and does not export pixel tensors back to rollout workers.
        """

        models = _QWEN_MODELS
        gpu_image_decode = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._init_aligned_state()

        def _init_aligned_state(self) -> None:
            self._aligned_item_lock = threading.Lock()
            self._aligned_preprocess_lock = threading.RLock()
            self._aligned_item_cache: OrderedDict[bytes, object] = OrderedDict()
            self._aligned_template_output = None
            self._aligned_item_cache_max_items = _DEFAULT_ALIGNED_ITEM_CACHE_MAX_ITEMS

        def process_mm_data(
            self, input_text, images=None, videos=None, audios=None, **kwargs
        ):
            if not (_ALIGNED_CPU_PREPROCESS.get() and images):
                with self._aligned_preprocess_lock:
                    return super().process_mm_data(
                        input_text,
                        images=images,
                        videos=videos,
                        audios=audios,
                        **kwargs,
                    )
            # BaseMultimodalProcessor.process_mm_data injects device="cuda" when
            # disable_fast_image_processor is False; keep span-aligned requests on CPU.
            with self._aligned_preprocess_lock:
                saved = self.server_args.disable_fast_image_processor
                self.server_args.disable_fast_image_processor = True
                try:
                    return super().process_mm_data(
                        input_text,
                        images=images,
                        videos=videos,
                        audios=audios,
                        **kwargs,
                    )
                finally:
                    self.server_args.disable_fast_image_processor = saved

        async def process_mm_data_async(
            self,
            image_data,
            input_text,
            request_obj,
            *,
            audio_data=None,
            video_data=None,
            max_req_input_len=None,
            **kwargs,
        ):
            forward_kwargs = dict(kwargs)
            if audio_data is not None:
                forward_kwargs["audio_data"] = audio_data
            if video_data is not None:
                forward_kwargs["video_data"] = video_data
            if max_req_input_len is not None:
                forward_kwargs["max_req_input_len"] = max_req_input_len

            params = getattr(request_obj, "sampling_params", None) or {}
            spans = (params.get("custom_params") or {}).get(IMAGE_SPANS_PARAM)
            if spans is None:
                return await super().process_mm_data_async(
                    image_data, input_text, request_obj, **forward_kwargs
                )
            if (
                not isinstance(input_text, list)
                or request_obj.video_data
                or request_obj.audio_data
                or video_data
                or audio_data
                or any(isinstance(image, dict) for image in image_data or [])
            ):
                raise ValueError(
                    "Span-aligned requests require a token-ID prompt and raw images."
                )
            validated = validate_image_spans(
                input_text,
                spans,
                vision_start_id=self.vision_start_token_id,
                image_pad_id=self.IM_TOKEN_ID,
                vision_end_id=self.vision_end_token_id,
                image_count=len(image_data or []),
            )
            markers = [
                self.vision_start_token_id,
                self.IM_TOKEN_ID,
                self.vision_end_token_id,
            ]
            lock = self._aligned_item_lock
            item_cache = self._aligned_item_cache
            max_items = self._aligned_item_cache_max_items
            can_cache_all = (
                bool(image_data)
                and not audio_data
                and not video_data
                and not kwargs
                and max_items > 0
                and all(_is_inline_cacheable_image(im) for im in image_data)
            )
            if not can_cache_all:
                token = _ALIGNED_CPU_PREPROCESS.set(True)
                try:
                    native = await super().process_mm_data_async(
                        image_data,
                        self._tokenizer.decode(markers * len(validated)),
                        request_obj,
                        **forward_kwargs,
                    )
                finally:
                    _ALIGNED_CPU_PREPROCESS.reset(token)
                return self._place_images(input_text, validated, native)

            keys = [_inline_image_cache_key(im) for im in image_data]
            resolved: dict[bytes, object] = {}
            miss_keys: list[bytes] = []
            miss_images: list[bytes | str] = []
            seen_miss: set[bytes] = set()
            with lock:
                template = self._aligned_template_output
                for key, raw_im in zip(keys, image_data, strict=True):
                    cached = item_cache.get(key)
                    if cached is not None and template is not None:
                        item_cache.move_to_end(key)
                        resolved[key] = _clone_mm_item(cached)
                    elif key not in seen_miss:
                        seen_miss.add(key)
                        miss_keys.append(key)
                        miss_images.append(raw_im)

            miss_native = None
            uncacheable_keys: set[bytes] = set()
            if miss_images:
                token = _ALIGNED_CPU_PREPROCESS.set(True)
                try:
                    miss_native = await super().process_mm_data_async(
                        miss_images,
                        self._tokenizer.decode(markers * len(miss_images)),
                        request_obj,
                        **forward_kwargs,
                    )
                finally:
                    _ALIGNED_CPU_PREPROCESS.reset(token)
                if len(miss_native.mm_items) != len(miss_keys):
                    raise ValueError(
                        f"Processed image count mismatch: prompt has {len(miss_keys)} spans, "
                        f"SGLang produced {len(miss_native.mm_items)} mm_items."
                    )
                new_cached: list[tuple[bytes, object]] = []
                for key, raw_item in zip(miss_keys, miss_native.mm_items, strict=True):
                    cacheable = _prepare_cached_mm_item(raw_item)
                    if cacheable is not None:
                        new_cached.append((key, cacheable))
                        resolved[key] = _clone_mm_item(cacheable)
                    else:
                        uncacheable_keys.add(key)
                        resolved[key] = raw_item
                if new_cached:
                    with lock:
                        if self._aligned_template_output is None:
                            self._aligned_template_output = _build_template_output(
                                miss_native
                            )
                        template = self._aligned_template_output
                        for key, cacheable in new_cached:
                            if key in item_cache:
                                item_cache.move_to_end(key)
                            item_cache[key] = cacheable
                            while len(item_cache) > max_items:
                                item_cache.popitem(last=False)
                elif len(miss_keys) == len(image_data) and len(set(keys)) == len(keys):
                    return self._place_images(input_text, validated, miss_native)

            if template is None:
                assert miss_native is not None
                template = _build_template_output(miss_native)
            items_for_request = [resolved[key] for key in keys]
            if uncacheable_keys:
                extra_positions: list[int] = []
                seen_uncacheable: set[bytes] = set()
                for idx, key in enumerate(keys):
                    if key in uncacheable_keys:
                        if key in seen_uncacheable:
                            extra_positions.append(idx)
                        else:
                            seen_uncacheable.add(key)
                if extra_positions:
                    token = _ALIGNED_CPU_PREPROCESS.set(True)
                    try:
                        extra_native = await super().process_mm_data_async(
                            [image_data[idx] for idx in extra_positions],
                            self._tokenizer.decode(markers * len(extra_positions)),
                            request_obj,
                            **forward_kwargs,
                        )
                    finally:
                        _ALIGNED_CPU_PREPROCESS.reset(token)
                    if len(extra_native.mm_items) != len(extra_positions):
                        raise ValueError(
                            "Processed image count mismatch: prompt has "
                            f"{len(extra_positions)} duplicate uncacheable spans, "
                            f"SGLang produced {len(extra_native.mm_items)} mm_items."
                        )
                    for idx, extra_item in zip(
                        extra_positions, extra_native.mm_items, strict=True
                    ):
                        items_for_request[idx] = extra_item
            native = _replace_fields(template, mm_items=items_for_request)
            return self._place_images(input_text, validated, native)

        def _place_images(self, ids, spans, native):
            from sglang.srt.layers.rotary_embedding import MRotaryEmbedding

            if len(native.mm_items) != len(spans):
                raise ValueError(
                    f"Processed image count mismatch: prompt has {len(spans)} spans, "
                    f"SGLang produced {len(native.mm_items)} mm_items."
                )
            items = []
            rope_ids = []
            cursor = 0
            for (start, end), item in zip(spans, native.mm_items, strict=True):
                if not item.offsets or len(item.offsets) != 1:
                    raise ValueError("Aligned multimodal items must carry one offset.")
                left, right = item.offsets[0]
                width = right - left + 1
                if width != end - start:
                    raise ValueError(
                        f"SGLang image patch width ({width}) differs from prompt span "
                        f"[{start}, {end}) width ({end - start}); ensure RLinf and SGLang "
                        "share the same image size policy."
                    )
                item_updates = {"offsets": [(start, end - 1)]}
                specific = getattr(item, "model_specific_data", None)
                if isinstance(specific, dict):
                    item_updates["model_specific_data"] = dict(specific)
                items.append(_replace_fields(item, **item_updates))
                rope_ids.extend([0] * (start - cursor - 1))
                rope_ids.extend(
                    [self.vision_start_token_id] + [self.IM_TOKEN_ID] * width
                )
                cursor = end
            rope_ids.extend([0] * (len(ids) - cursor))
            grid = torch.cat([item.image_grid_thw.reshape(-1, 3) for item in items])
            positions, delta = MRotaryEmbedding.get_rope_index(
                spatial_merge_size=self.spatial_merge_size,
                image_token_id=self.IM_TOKEN_ID,
                video_token_id=self.mm_tokens.video_token_id,
                vision_start_token_id=self.vision_start_token_id,
                model_type=self.model_type,
                input_ids=torch.tensor([rope_ids]),
                image_grid_thw=grid.cpu(),
            )
            updates = {
                **_reset_sequence_field_updates(native),
                "input_ids": list(ids),
                "mm_items": items,
                "mrope_positions": positions.squeeze(1),
                "mrope_position_delta": delta,
            }
            if hasattr(native, "padded_input_ids") and hasattr(
                type(native), "build_padded_input_ids"
            ):
                updates["padded_input_ids"] = type(native).build_padded_input_ids(
                    list(ids), items
                )
            return _replace_fields(native, **updates)

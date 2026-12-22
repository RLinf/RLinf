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
import os
import threading
from collections import OrderedDict
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass, replace

import torch

from ..aligned import (
    IMAGE_SPANS_PARAM,
    extract_span_tagged_image_data,
    validate_image_spans,
)

# 64 concurrent episodes/server on TP=4 x up to ~40 images/episode = ~2,560 active images;
# 3,072 prevents LRU thrashing (~16 GiB CPU RAM cap on 1.8 TiB nodes).
_DEFAULT_ALIGNED_ITEM_CACHE_MAX_ITEMS = 3072


def _resolve_aligned_cache_max_items() -> int:
    raw = os.environ.get("RLINF_ALIGNED_MM_CACHE_MAX_ITEMS")
    if raw is None or not raw.strip():
        return _DEFAULT_ALIGNED_ITEM_CACHE_MAX_ITEMS
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_ALIGNED_ITEM_CACHE_MAX_ITEMS


def _detach_shared_storage_feature(feat: object) -> object:
    """Break oversized shared-storage views so pickling N items stays O(N), not O(N^2).

    SGLang's ``get_new_expanded_mm_items`` / ``_slice_value`` slices a batched
    ``pixel_values`` tensor via ``value[start:end]`` (or ``.contiguous()`` which is
    a no-op on row-major slices). When pickled inline across ZMQ or Gloo
    ``broadcast_pyobj``, PyTorch serializes the entire underlying ``UntypedStorage``
    independently for every item, exploding 30 images from 162 MB to 4.87 GB.
    """
    if not isinstance(feat, torch.Tensor) or feat.is_cuda:
        return feat
    needed_bytes = feat.numel() * feat.element_size()
    try:
        storage_bytes = feat.untyped_storage().nbytes()
    except Exception:
        storage_bytes = needed_bytes
    if not feat.is_contiguous() or storage_bytes > needed_bytes:
        return feat.detach().contiguous().clone()
    return feat


def _cache_blocking_kwargs(kwargs: dict) -> dict:
    """Return kwargs that change image preprocessing and must bypass per-image cache.

    SGLang >= 0.5.19/0.5.22 ``TokenizerManager`` unconditionally forwards
    ``audio_data=obj.audio_data`` (``None`` for image-only requests) and
    ``max_req_input_len=self.max_req_input_len`` into ``process_mm_data_async``.
    Those metadata args do not alter single-image pixel preprocessing and must
    not disable ``_aligned_item_cache``.
    """
    blocking = {}
    for key, val in kwargs.items():
        if key == "max_req_input_len":
            continue
        if key == "audio_data" and not val:
            continue
        blocking[key] = val
    return blocking


_ALIGNED_CPU_PREPROCESS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rlinf_aligned_cpu_preprocess", default=False
)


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
        or feat.is_cuda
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


def _build_template_output(native):
    """Strip sequence-specific tensors/items from native output to reuse container metadata."""
    field_names = _struct_or_dataclass_field_names(native)
    updates = {"input_ids": [], "mm_items": []}
    for optional_none in (
        "mrope_positions",
        "mrope_position_delta",
        "padded_input_ids",
        "vision_position_ids",
        "media_nums_per_sample",
        "visible_frame_counts",
        "token_type_ids",
    ):
        if optional_none in field_names:
            updates[optional_none] = None
    return _replace_fields(native, **updates)


try:
    from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
except ImportError:
    _HAS_QWEN_VL_PROCESSOR = False
else:
    _HAS_QWEN_VL_PROCESSOR = True
    _SUPPORTED_QWEN_MODEL_NAMES = {
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }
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
            self._aligned_item_cache_max_items = _resolve_aligned_cache_max_items()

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
            # SGLang >= 0.5.19 caches self.disable_fast_image_processor on the processor
            # and freezes server_args as read-only; only fall back to server_args on
            # older SGLang versions that lack the instance attribute.
            with self._aligned_preprocess_lock:
                if hasattr(self, "disable_fast_image_processor"):
                    saved_self = self.disable_fast_image_processor
                    self.disable_fast_image_processor = True
                    try:
                        return super().process_mm_data(
                            input_text,
                            images=images,
                            videos=videos,
                            audios=audios,
                            **kwargs,
                        )
                    finally:
                        self.disable_fast_image_processor = saved_self
                saved_sa = self.server_args.disable_fast_image_processor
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
                    self.server_args.disable_fast_image_processor = saved_sa

        async def process_mm_data_async(
            self, image_data, input_text, request_obj, **kwargs
        ):
            tagged_spans, image_data = extract_span_tagged_image_data(image_data)
            params = getattr(request_obj, "sampling_params", None) or {}
            spans = (params.get("custom_params") or {}).get(IMAGE_SPANS_PARAM)
            if spans is None:
                spans = tagged_spans
            elif tagged_spans is not None and [list(s) for s in spans] != tagged_spans:
                raise ValueError(
                    f"Conflicting image spans between custom_params ({spans}) and "
                    f"image_data tags ({tagged_spans})."
                )
            if spans is None:
                return await super().process_mm_data_async(
                    image_data, input_text, request_obj, **kwargs
                )
            if (
                not isinstance(input_text, list)
                or request_obj.video_data
                or request_obj.audio_data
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
                and not _cache_blocking_kwargs(kwargs)
                and max_items > 0
                and all(isinstance(im, (bytes, str)) for im in image_data)
            )
            if not can_cache_all:
                token = _ALIGNED_CPU_PREPROCESS.set(True)
                try:
                    native = await super().process_mm_data_async(
                        image_data,
                        self._tokenizer.decode(markers * len(validated)),
                        request_obj,
                        **kwargs,
                    )
                finally:
                    _ALIGNED_CPU_PREPROCESS.reset(token)
                return self._place_images(input_text, validated, native)

            keys = [
                hashlib.sha256(
                    im if isinstance(im, bytes) else im.encode("utf-8")
                ).digest()
                for im in image_data
            ]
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
                if template is None and not miss_keys:
                    k0 = keys[0]
                    miss_keys.append(k0)
                    miss_images.append(image_data[0])

            miss_native = None
            if miss_images:
                token = _ALIGNED_CPU_PREPROCESS.set(True)
                try:
                    miss_native = await super().process_mm_data_async(
                        miss_images,
                        self._tokenizer.decode(markers * len(miss_images)),
                        request_obj,
                        **kwargs,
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
            native = _replace_fields(template, mm_items=[resolved[key] for key in keys])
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
                feat = getattr(item, "feature", None)
                detached_feat = _detach_shared_storage_feature(feat)
                if detached_feat is not feat:
                    item_updates["feature"] = detached_feat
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

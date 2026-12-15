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

import copy
import json
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass, replace

import torch
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

from rlinf.utils.multimodal_image import (
    IMAGE_SPANS_PARAM,
    SUPPORTED_ALIGNED_VLM_ARCHITECTURES,
    validate_image_spans,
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


def _use_cpu_image_preprocessing(processor):
    """Keep the same HF image processor as training, including its resize kernel."""
    # SGLang 0.5.22 snapshots this option on the processor and freezes ServerArgs.
    # Choosing the PIL backend at launch would also change the resize algorithm.
    if hasattr(processor, "disable_fast_image_processor"):
        processor.disable_fast_image_processor = True
    else:
        # Older SGLang reads this setting from ServerArgs for each image.
        processor.server_args = copy.copy(processor.server_args)
        processor.server_args.disable_fast_image_processor = True


class AlignedQwenVLProcessor(QwenVLImageProcessor):
    """Use CPU image preprocessing for both compact and pre-expanded Qwen prompts."""

    models = [
        model
        for model in QwenVLImageProcessor.models
        if model.__name__ in SUPPORTED_ALIGNED_VLM_ARCHITECTURES
    ]
    gpu_image_decode = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _use_cpu_image_preprocessing(self)

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, **kwargs
    ):
        params = getattr(request_obj, "sampling_params", None) or {}
        spans = (params.get("custom_params") or {}).get(IMAGE_SPANS_PARAM)
        if spans is None:
            labels = getattr(request_obj, "custom_labels", None)
            if isinstance(labels, dict) and IMAGE_SPANS_PARAM in labels:
                raw_spans = labels.pop(IMAGE_SPANS_PARAM)
                spans = (
                    json.loads(raw_spans) if isinstance(raw_spans, str) else raw_spans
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
        # Let SGLang decode the images but keep all caller-supplied text IDs,
        # including literal visual tokens outside the marked spans.
        native = await super().process_mm_data_async(
            image_data,
            self._tokenizer.decode(markers * len(validated)),
            request_obj,
            **kwargs,
        )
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
            rope_ids.extend([self.vision_start_token_id] + [self.IM_TOKEN_ID] * width)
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

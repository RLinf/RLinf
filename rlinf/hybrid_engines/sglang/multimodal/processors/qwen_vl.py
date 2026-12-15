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

"""Qwen image preprocessing for token-ID rollouts."""

import copy
import logging

import torch
from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.managers.schedule_batch import MultimodalProcessorOutput
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

from rlinf.data.multimodal_episode import image_token_ranges
from rlinf.utils.multimodal_image import SUPPORTED_ALIGNED_VLM_ARCHITECTURES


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
    """Use the training resize kernel and preserve supplied image token positions."""

    models = [
        model
        for model in QwenVLImageProcessor.models
        if model.__name__ in SUPPORTED_ALIGNED_VLM_ARCHITECTURES
    ]
    gpu_image_decode = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _use_cpu_image_preprocessing(self)
        logging.getLogger(__name__).info(
            "Loaded AlignedQwenVLProcessor for image requests"
        )
        # SGLang 0.5.22 can expand image artifacts directly from token IDs.
        self._use_image_artifacts = hasattr(
            QwenVLImageProcessor, "uses_media_artifacts_without_cache"
        ) and (
            self.uses_media_artifacts_without_cache or self.mm_preprocess_cache.enabled
        )

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, **kwargs
    ):
        if (
            not isinstance(input_text, list)
            or not image_data
            or request_obj.video_data
            or request_obj.audio_data
            or any(isinstance(image, dict) for image in image_data)
        ):
            return await super().process_mm_data_async(
                image_data, input_text, request_obj, **kwargs
            )

        ids, widths = self._compact_image_placeholders(input_text, len(image_data))
        # Without artifacts, SGLang decodes the prompt and tokenizes it again.
        # Give it only the image markers so sampled text never takes that path.
        prompt = (
            ids
            if self._use_image_artifacts
            else self.mm_tokens.image_token * len(image_data)
        )
        result = await super().process_mm_data_async(
            image_data, prompt, request_obj, **kwargs
        )
        if not self._use_image_artifacts:
            self._restore_prompt_ids(result, ids)

        if widths:
            # SGLang reports inclusive offsets after expanding each image.
            offsets = (pair for item in result.mm_items for pair in item.offsets)
            for width, (start, end) in zip(widths, offsets, strict=True):
                if width not in (1, end - start + 1):
                    raise ValueError(
                        f"Pre-expanded image has {width} tokens, "
                        f"but SGLang produced {end - start + 1}."
                    )
        return result

    def _restore_prompt_ids(
        self, result: MultimodalProcessorOutput, ids: list[int]
    ) -> None:
        """Expand only image pads and position the images in the original history."""
        grids = torch.cat(
            [item.image_grid_thw.reshape(-1, 3) for item in result.mm_items]
        )
        result.input_ids, offsets, _ = self.build_input_ids(ids, img_grid_thw=grids)
        for item, offset in zip(result.mm_items, offsets, strict=True):
            item.offsets = [offset]
        if hasattr(result, "padded_input_ids"):
            result.padded_input_ids = MultimodalProcessorOutput.build_padded_input_ids(
                result.input_ids, result.mm_items
            )

        # SGLang 0.5.12's compute_mrope_positions only uses the last image grid.
        positions, delta = MRotaryEmbedding.get_rope_index(
            spatial_merge_size=self.spatial_merge_size,
            image_token_id=self.IM_TOKEN_ID,
            video_token_id=self.mm_tokens.video_token_id,
            vision_start_token_id=self.vision_start_token_id,
            model_type=self.model_type,
            input_ids=torch.tensor([result.input_ids]),
            image_grid_thw=grids,
        )
        result.mrope_positions = positions.squeeze(1)
        result.mrope_position_delta = delta

    def _compact_image_placeholders(
        self, ids: list[int], image_count: int
    ) -> tuple[list[int], list[int]]:
        """Give SGLang one pad per image and retain supplied widths for validation."""
        markers = image_token_ranges(ids, self.IM_TOKEN_ID, image_count)
        if len(markers) != image_count:
            raise ValueError(
                f"Expected one placeholder per image, got {len(markers)} "
                f"placeholders for {image_count} images."
            )
        for start, end in markers:
            if (
                start == 0
                or end == len(ids)
                or ids[start - 1] != self.vision_start_token_id
                or ids[end] != self.vision_end_token_id
            ):
                raise ValueError(
                    f"Incomplete image placeholder at token {start}. "
                    "Expected <|vision_start|><|image_pad|><|vision_end|>."
                )
        if all(end == start + 1 for start, end in markers):
            return ids, []

        compact = []
        cursor = 0
        for start, end in markers:
            compact.extend(ids[cursor : start + 1])
            cursor = end
        compact.extend(ids[cursor:])
        return compact, [end - start for start, end in markers]

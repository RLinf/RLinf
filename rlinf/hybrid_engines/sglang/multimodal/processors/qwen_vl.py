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

from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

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
    """Keep the training resize kernel and expand one placeholder per image."""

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
        if (
            isinstance(input_text, list)
            and image_data
            and not request_obj.video_data
            and not request_obj.audio_data
            and not any(isinstance(image, dict) for image in image_data)
        ):
            self._validate_image_placeholders(input_text, len(image_data))
        return await super().process_mm_data_async(
            image_data, input_text, request_obj, **kwargs
        )

    def _validate_image_placeholders(self, ids: list[int], image_count: int) -> None:
        # A sampled image token must never be mistaken for another input image.
        count = ids.count(self.IM_TOKEN_ID)
        if count != image_count:
            raise ValueError(
                f"Expected one placeholder per image, got {count} image pad tokens "
                f"for {image_count} images. Check for pre-expanded or literal image tokens."
            )
        cursor = 0
        for _ in range(count):
            pos = ids.index(self.IM_TOKEN_ID, cursor)
            if (
                pos == 0
                or pos + 1 == len(ids)
                or ids[pos - 1] != self.vision_start_token_id
                or ids[pos + 1] != self.vision_end_token_id
            ):
                raise ValueError(
                    f"Incomplete image placeholder at token {pos}. "
                    "Expected <|vision_start|><|image_pad|><|vision_end|>."
                )
            cursor = pos + 1

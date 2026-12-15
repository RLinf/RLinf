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

"""Pure-CPU multimodal processor registration and image-span validation helpers."""

import os
from collections.abc import Sequence

IMAGE_SPANS_PARAM = "rlinf_image_spans"
EXTERNAL_MM_PROCESSOR_PACKAGE = "rlinf.hybrid_engines.sglang.multimodal.processors"
MIN_MULTIMODAL_SGLANG_VERSION = "0.5.12.post1"
SUPPORTED_ALIGNED_VLM_ARCHITECTURES = frozenset(
    {
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }
)


def ensure_multimodal_processor_env(sglang_version: object) -> None:
    """Validate SGLang version and register the RLinf multimodal processor package.

    Args:
        sglang_version: Installed SGLang version string or object.
    """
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
    """Validate ordered, disjoint half-open ``[start, end)`` image pad spans.

    Args:
        tokens: Prompt token ID sequence.
        spans: Explicit ``[start, end)`` spans covering ``image_pad_id`` tokens.
        vision_start_id: Expected token ID immediately before each span.
        image_pad_id: Expected token ID inside each span.
        vision_end_id: Expected token ID immediately after each span.
        image_count: Number of images accompanying this prompt.

    Returns:
        Validated list of ``(start, end)`` integer tuples.
    """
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

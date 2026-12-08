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

"""CPU helpers and constants for span-aligned SGLang multimodal rollouts.

External SGLang processors live under ``rlinf.hybrid_engines.sglang.multimodal.processors``
so CPU agent/worker processes do not import ``sglang.srt.*`` eagerly.
"""

from .qwen_vl import (
    EXTERNAL_MM_PROCESSOR_PACKAGE,
    IMAGE_SPANS_PARAM,
    MIN_MULTIMODAL_SGLANG_VERSION,
    SUPPORTED_ALIGNED_QWEN_ARCHITECTURES,
    ensure_multimodal_processor_env,
    validate_image_spans,
    validate_multimodal_processor_env,
    validate_multimodal_sglang_version,
)

__all__ = [
    "EXTERNAL_MM_PROCESSOR_PACKAGE",
    "IMAGE_SPANS_PARAM",
    "MIN_MULTIMODAL_SGLANG_VERSION",
    "SUPPORTED_ALIGNED_QWEN_ARCHITECTURES",
    "ensure_multimodal_processor_env",
    "validate_image_spans",
    "validate_multimodal_processor_env",
    "validate_multimodal_sglang_version",
]

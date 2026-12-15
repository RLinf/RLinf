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

"""SGLang image processor registration without importing SGLang."""

import os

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


def ensure_multimodal_processor_env(
    sglang_version: object, *, in_process: bool = True
) -> None:
    """Validate SGLang version and register the RLinf multimodal processor package.

    Args:
        sglang_version: Installed SGLang version string or object.
        in_process: Register in this process. HTTP servers get their own environment.
    """
    from packaging.version import parse

    if parse(str(sglang_version)) < parse(MIN_MULTIMODAL_SGLANG_VERSION):
        raise ValueError(
            f"Aligned multimodal rollouts require SGLang >= {MIN_MULTIMODAL_SGLANG_VERSION}, "
            f"got {sglang_version}."
        )
    key = "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"
    current = os.environ.get(key)
    if current is not None and current != EXTERNAL_MM_PROCESSOR_PACKAGE:
        raise ValueError(
            f"{key} is set to {current!r}, "
            f"but aligned multimodal rollouts require {EXTERNAL_MM_PROCESSOR_PACKAGE!r}."
        )
    if in_process:
        os.environ[key] = EXTERNAL_MM_PROCESSOR_PACKAGE

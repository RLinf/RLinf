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

"""Sampling parameter translation for SGLang engine and HTTP requests."""

from typing import Any


def to_sglang_sampling_params(params: dict[str, Any]) -> dict[str, Any]:
    """Translate RLinf's seed while preserving an explicit SGLang sampling_seed."""
    if "seed" not in params:
        return params
    result = params.copy()
    result.setdefault("sampling_seed", result.pop("seed"))
    return result

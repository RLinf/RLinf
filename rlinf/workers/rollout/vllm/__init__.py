# Copyright 2025-2026 The RLinf Authors.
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

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._native import VLLM_WORKER_CLS, VLLMExecutor
    from .vllm_http_worker import VllmHttpRolloutWorker

__all__ = ["VllmHttpRolloutWorker", "VLLMExecutor", "VLLM_WORKER_CLS"]


def __getattr__(name: str):
    if name == "VllmHttpRolloutWorker":
        from .vllm_http_worker import VllmHttpRolloutWorker

        return VllmHttpRolloutWorker
    if name in {"VLLMExecutor", "VLLM_WORKER_CLS", "get_version"}:
        from . import _native

        return getattr(_native, name)
    raise AttributeError(name)

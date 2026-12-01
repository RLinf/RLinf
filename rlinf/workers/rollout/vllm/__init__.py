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

from importlib.metadata import PackageNotFoundError, version

from packaging.version import parse

from .vllm_http_worker import VllmHttpRolloutWorker


def get_version(pkg):
    try:
        return parse(version(pkg))
    except PackageNotFoundError:
        return None


VLLMExecutor = None
VLLM_WORKER_CLS = None

package_version = get_version("vllm")
if package_version is not None:
    if parse("0.8.5") <= package_version < parse("0.9.0"):
        from rlinf.hybrid_engines.vllm.vllm_0_8_5.executor import VLLMExecutor

        VLLM_WORKER_CLS = "rlinf.hybrid_engines.vllm.vllm_0_8_5.worker.VLLMWorker"
    elif parse("0.22.0") <= package_version < parse("0.24.0"):
        from rlinf.hybrid_engines.vllm.vllm_0_23.executor import VLLMExecutor

        VLLM_WORKER_CLS = "rlinf.hybrid_engines.vllm.vllm_0_23.worker.VLLMWorker"

__all__ = ["VllmHttpRolloutWorker", "VLLMExecutor", "VLLM_WORKER_CLS"]

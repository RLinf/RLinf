# Copyright 2025 The RLinf Authors.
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

"""Load the in-process vLLM runtime only when its executor is requested."""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from packaging.version import parse

if TYPE_CHECKING:
    from rlinf.hybrid_engines.vllm.vllm_0_23.executor import VLLMExecutor

    VLLM_WORKER_CLS: str

__all__ = ["VLLMExecutor", "VLLM_WORKER_CLS"]


def get_version(pkg: str):
    try:
        return parse(version(pkg))
    except PackageNotFoundError:
        return None


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    package_version = get_version("vllm")
    if package_version is None:
        raise ValueError(
            "vllm package is not installed or its version could not be determined."
        )
    if parse("0.8.5") <= package_version < parse("0.9.0"):
        # torch 2.6 stack
        from rlinf.hybrid_engines.vllm.vllm_0_8_5.executor import VLLMExecutor

        worker_cls = "rlinf.hybrid_engines.vllm.vllm_0_8_5.worker.VLLMWorker"
    elif parse("0.22.0") <= package_version < parse("0.24.0"):
        # torch 2.11 stack
        from rlinf.hybrid_engines.vllm.vllm_0_23.executor import VLLMExecutor

        worker_cls = "rlinf.hybrid_engines.vllm.vllm_0_23.worker.VLLMWorker"
    else:
        raise ValueError(f"vllm version {package_version} not supported")

    globals()["VLLMExecutor"] = VLLMExecutor
    globals()["VLLM_WORKER_CLS"] = worker_cls
    return globals()[name]

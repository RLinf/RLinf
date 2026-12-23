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

"""Transfer weight buckets to a managed vLLM server."""

from __future__ import annotations

import time

import aiohttp
import requests
import torch

from rlinf.workers.rollout.vllm.wte.cuda_ipc import _encode_cuda_ipc_handles


class WteHttpClient:
    """Keep one receiver connection across streaming bucket updates."""

    def __init__(
        self, base_url: str, timeout: float = 120.0, device_index: int = 0
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.device_index = device_index
        self._session = requests.Session()
        self._session.trust_env = False

    def close(self) -> None:
        """Release pooled HTTP connections."""
        self._session.close()

    def _post(self, path: str, payload: dict) -> None:
        response = self._session.post(
            self.base_url + path, json=payload, timeout=self.timeout
        )
        response.raise_for_status()

    async def post_collective(
        self,
        path: str,
        payload: dict,
        deadline: float,
        *,
        session: aiohttp.ClientSession,
    ) -> dict:
        """Bound every peer request by the same NCCL operation deadline."""
        remaining = min(self.timeout, deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError(f"Weight transfer deadline expired before {path}")
        timeout = aiohttp.ClientTimeout(total=remaining, ceil_threshold=float("inf"))
        async with session.post(
            self.base_url + path, json=payload, timeout=timeout
        ) as response:
            response.raise_for_status()
            return (
                await response.json(content_type=None) if await response.read() else {}
            )

    def init_weight_transfer_engine(self) -> None:
        """Initialize the colocated IPC receiver once before the first update."""
        self._post("/init_weight_transfer_engine", {"init_info": {}})

    def start_weight_update(self) -> None:
        """Open a streaming update while inference is paused."""
        self._post("/start_weight_update", {})

    def update_weights(self, tensors: dict[str, torch.Tensor]) -> None:
        """Keep the CUDA storage alive until the IPC receiver accepts this bucket."""
        payload, live_tensors = _encode_cuda_ipc_handles(
            tensors, device_index=self.device_index
        )
        try:
            self._post("/update_weights", {"update_info": payload})
        finally:
            del live_tensors

    def finish_weight_update(self, weight_version: str) -> None:
        """Commit the version after all buckets have arrived."""
        self._post("/finish_weight_update", {"weight_version": weight_version})

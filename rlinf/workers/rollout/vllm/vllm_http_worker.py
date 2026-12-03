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

"""Standard HTTP + Native WTE rollout worker for vLLM nightly.

Replaces tight in-process Ray ``AsyncLLM`` coupling with vLLM's public HTTP
control plane (``vllm#69590`` WTE, ``vllm#70513`` WTE LoRA, ``vllm#70514``
pure-HTTP ``safetensors_b64`` LoRA, ``/sleep``, ``/wake_up``) and automatic
``ManagedHttpServerLauncher`` lifecycle + single-replica fault-tolerance catch-up.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Optional

import requests
import torch
from omegaconf import DictConfig

from rlinf.scheduler import Worker
from rlinf.workers.rollout.wte_http_client import WteHttpClient
from rlinf.workers.rollout.wte_http_launcher import (
    ManagedHttpServerLauncher,
    ManagedServerConfig,
)


def _snapshot(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().to("cpu", copy=True) for name, tensor in tensors.items()
    }


class VllmHttpRolloutWorker(Worker):
    """HTTP + Native WTE rollout worker for vLLM (nightly)."""

    def __init__(
        self, config: DictConfig, placement: Any = None, standalone: bool = False
    ):
        if not standalone:
            super().__init__()
        self._cfg = config
        self._placement = placement
        self._launcher: Optional[ManagedHttpServerLauncher] = None
        self._client: Optional[WteHttpClient] = None
        self._base_snapshot = None
        self._adapter_snapshots = {}

    def init_worker(
        self,
        server_url: Optional[str] = None,
        managed_server: Optional[ManagedServerConfig] = None,
    ) -> None:
        if managed_server is not None:
            self._launcher = ManagedHttpServerLauncher(managed_server)
            self._client = self._launcher.start(wait_ready=True)
        elif server_url is not None:
            self._client = WteHttpClient(server_url)
            self._client.wait_ready()
        else:
            rollout_cfg = self._cfg.rollout
            base_url = getattr(rollout_cfg, "vllm_http_url", None)
            if base_url:
                self._client = WteHttpClient(str(base_url))
                self._client.wait_ready()
            else:
                raise ValueError(
                    "Either server_url, managed_server, or rollout.vllm_http_url must be provided"
                )

    @property
    def client(self) -> WteHttpClient:
        assert self._client is not None, "Call init_worker() first"
        return self._client

    def sync_full_weights(
        self,
        tensors: dict[str, torch.Tensor],
        weight_version: Optional[str] = None,
    ) -> dict[str, Any]:
        result = self.client.sync_full_weights_ipc(
            tensors, weight_version=weight_version
        )
        if self._launcher is not None:
            self._base_snapshot = (_snapshot(tensors), weight_version)
        return result

    def sync_lora_adapters(
        self,
        lora_adapters: list[dict[str, Any]],
        adapter_tensors: dict[str, dict[str, torch.Tensor]],
        mode: str = "ipc",
        weight_version: Optional[str] = None,
        reset_prefix_cache: Optional[bool] = None,
    ) -> dict[str, Any]:
        results = {}
        for spec in lora_adapters:
            name = spec["lora_name"]
            result = self.client.sync_lora_adapters(
                [spec],
                {name: adapter_tensors[name]},
                mode,
                weight_version,
                reset_prefix_cache,
            )
            results.update(result["adapters"])
            if self._launcher is not None:
                self._adapter_snapshots.pop(name, None)
                self._adapter_snapshots[name] = (
                    deepcopy(spec),
                    _snapshot(adapter_tensors[name]),
                    mode,
                    weight_version,
                    reset_prefix_cache,
                )
        if not results:
            raise ValueError("Expected at least one LoRA adapter")
        return {"adapters": results, "finish": result["finish"]}

    def _restore(self, client: WteHttpClient) -> None:
        if self._base_snapshot is not None:
            client.sync_full_weights_ipc(*self._base_snapshot)
        for name, (
            spec,
            tensors,
            mode,
            version,
            reset,
        ) in self._adapter_snapshots.items():
            client.sync_lora_adapters([spec], {name: tensors}, mode, version, reset)

    def ensure_healthy_and_catchup(self) -> bool:
        """Single-replica FT: respawn dead server and replay latest committed weights."""
        if self._launcher is None:
            return False
        restarted = self._launcher.ensure_healthy_or_restart(
            on_restart_catchup=self._restore
        )
        if restarted:
            self._client = self._launcher.client
        return restarted

    def generate_chat(
        self, payload: dict[str, Any], retry_on_ft: bool = True
    ) -> dict[str, Any]:
        try:
            return self.client.chat_completions(payload)
        except requests.ConnectionError:
            if retry_on_ft and self.ensure_healthy_and_catchup():
                return self.client.chat_completions(payload)
            raise

    def sleep(self, level: int = 1) -> dict[str, Any]:
        return self.client.sleep(level=level)

    def wake_up(self) -> dict[str, Any]:
        return self.client.wake_up()

    def shutdown(self) -> None:
        if self._launcher is not None:
            self._launcher.stop()

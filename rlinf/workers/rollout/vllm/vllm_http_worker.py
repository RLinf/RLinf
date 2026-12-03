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

import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from threading import RLock
from typing import Any, Optional

import requests
import torch
from omegaconf import DictConfig, OmegaConf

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


def _managed_devices(
    config: ManagedServerConfig,
) -> tuple[ManagedServerConfig, list[int]]:
    """Translate worker-local ordinals into the child process's device mask."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    mask = visible.split(",") if visible is not None else None
    requested = config.env.get("CUDA_VISIBLE_DEVICES")
    if requested == "" or (
        requested is None and (visible == "" or config.gpu_ids == "")
    ):
        return replace(config, gpu_ids=""), []
    if requested is not None:
        # An explicit child environment contains physical device identifiers.
        ids = requested.split(",")
        devices = [mask.index(item) if mask is not None else int(item) for item in ids]
    else:
        devices = [int(item) for item in str(config.gpu_ids).split(",")]
        if any(
            i < 0 or (mask is not None and (i >= len(mask) or not mask[i]))
            for i in devices
        ):
            raise ValueError(
                f"GPU ordinals {devices} are outside worker visibility {visible!r}"
            )
        ids = [mask[i] if mask is not None else str(i) for i in devices]
    return replace(config, gpu_ids=",".join(ids)), devices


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
        self._control = RLock()
        self._base_snapshot = None
        self._adapter_snapshots = {}
        self._version = None
        self._ipc_device = 0
        self._ipc_supported = True
        self._needs_restore = False

    def init_worker(
        self,
        server_url: Optional[str] = None,
        managed_server: Optional[ManagedServerConfig] = None,
    ) -> None:
        """Connect to an endpoint or launch a server on worker-local GPU ordinals."""
        with self._control:
            if self._client is not None:
                raise RuntimeError("Call shutdown() before reinitializing the worker")
            if managed_server is not None:
                config, devices = _managed_devices(managed_server)
                launcher = ManagedHttpServerLauncher(config)
                client = launcher.start(wait_ready=True)
                self._launcher = launcher
                self._ipc_device = devices[0] if devices else 0
                self._ipc_supported = len(devices) == 1
                client.device_index = self._ipc_device
            else:
                url = server_url or OmegaConf.select(self._cfg, "rollout.vllm_http_url")
                if not url:
                    raise ValueError(
                        "Provide a server URL or managed server configuration"
                    )
                client = WteHttpClient(str(url))
                client.wait_ready()
            self._client = client

    @property
    def client(self) -> WteHttpClient:
        """The connected WTE client."""
        if self._client is None:
            raise RuntimeError("Call init_worker() first")
        return self._client

    def _check_ipc(self) -> None:
        if not self._ipc_supported:
            raise ValueError("CUDA IPC updates require a single colocated receiver GPU")

    @contextmanager
    def _update(self):
        # The worker owns pause/resume for its receiver. A failed transfer may
        # already have changed tensors even if /health and the version look good.
        with self._control:
            client = self.client
            if self._needs_restore:
                raise RuntimeError("Restore the receiver before another weight update")
            self._needs_restore = True
            try:
                client.pause()
                yield client
                client.resume()
            except Exception:
                if self._launcher is not None:
                    self._launcher.stop()
                raise
            self._needs_restore = False

    def sync_full_weights(
        self,
        tensors: dict[str, torch.Tensor],
        weight_version: Optional[str] = None,
    ) -> dict[str, Any]:
        """Replace the complete base checkpoint while requests are paused."""
        with self._control:
            self._check_ipc()
            snapshot = _snapshot(tensors) if self._launcher is not None else None
            with self._update() as client:
                result = client.sync_full_weights_ipc(tensors, weight_version)
                self._base_snapshot = snapshot
                if weight_version is not None:
                    self._version = weight_version
            return result

    def sync_lora_adapters(
        self,
        lora_adapters: list[dict[str, Any]],
        adapter_tensors: dict[str, dict[str, torch.Tensor]],
        mode: str = "ipc",
        weight_version: Optional[str] = None,
        reset_prefix_cache: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Install adapters and retain each acknowledged update for managed replay."""
        if not lora_adapters or mode not in {"http", "ipc"}:
            raise ValueError(
                "Provide at least one LoRA adapter and mode 'http' or 'ipc'"
            )
        with self._control:
            if mode == "ipc":
                self._check_ipc()
            results = {}
            with self._update() as client:
                for spec in lora_adapters:
                    name = spec["lora_name"]
                    tensors = adapter_tensors[name]
                    if self._launcher is not None:
                        snapshot = (
                            deepcopy(spec),
                            _snapshot(tensors),
                            mode,
                            reset_prefix_cache,
                        )
                    result = client.sync_lora_adapters(
                        [spec],
                        {name: tensors},
                        mode,
                        weight_version,
                        reset_prefix_cache,
                    )
                    results.update(result["adapters"])
                    if self._launcher is not None:
                        self._adapter_snapshots[name] = snapshot
                    if weight_version is not None:
                        self._version = weight_version
            return {"adapters": results, "finish": result["finish"]}

    def _restore(self, client: WteHttpClient) -> None:
        client.device_index = self._ipc_device
        if self._base_snapshot is None and not self._adapter_snapshots:
            return
        client.pause()
        if self._base_snapshot is not None:
            client.sync_full_weights_ipc(self._base_snapshot, self._version)
        for name, (spec, tensors, mode, reset) in self._adapter_snapshots.items():
            client.sync_lora_adapters(
                [spec], {name: tensors}, mode, self._version, reset
            )
        client.resume()

    def ensure_healthy_and_catchup(self) -> bool:
        """Restart an unhealthy managed server and restore acknowledged weights."""
        with self._control:
            if self._launcher is None:
                return False
            restarted = self._launcher.ensure_healthy_or_restart(self._restore)
            if restarted:
                self._client = self._launcher.client
                self._needs_restore = False
            return restarted

    def generate_chat(
        self, payload: dict[str, Any], retry_on_ft: bool = True
    ) -> dict[str, Any]:
        """Forward a chat request, retrying once after a managed server restart."""
        with self._control:
            if self._needs_restore:
                if not retry_on_ft or not self.ensure_healthy_and_catchup():
                    raise RuntimeError("Restore the receiver before serving inference")
            client = self.client
            launcher = self._launcher
        try:
            return client.chat_completions(payload)
        except requests.RequestException as exc:
            if not retry_on_ft or launcher is None:
                raise
            if isinstance(exc, requests.HTTPError):
                if exc.response is None or exc.response.status_code < 500:
                    raise
            elif not isinstance(
                exc,
                (
                    requests.ConnectionError,
                    requests.Timeout,
                    requests.exceptions.ChunkedEncodingError,
                ),
            ):
                raise
            with self._control:
                if launcher is not self._launcher:
                    raise
                if client is self._client and not self.ensure_healthy_and_catchup():
                    raise
                client = self.client
            return client.chat_completions(payload)

    def sleep(self, level: int = 1) -> dict[str, Any]:
        """Put the connected server into vLLM sleep mode."""
        with self._control:
            return self.client.sleep(level=level)

    def wake_up(self) -> dict[str, Any]:
        """Wake the connected server."""
        with self._control:
            return self.client.wake_up()

    def shutdown(self) -> None:
        """Release snapshots, detach the client and stop any owned server."""
        with self._control:
            if self._launcher is not None:
                self._launcher.stop()
            self._launcher = None
            self._client = None
            self._base_snapshot = None
            self._adapter_snapshots.clear()
            self._version = None
            self._needs_restore = False
            self._ipc_supported = True

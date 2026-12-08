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

"""HTTP rollout worker for an external or managed vLLM server.

Full checkpoint updates use vLLM's native CUDA IPC weight transfer. Adapter
updates require a receiver with vLLM #70513 (IPC) or #70514 (HTTP safetensors).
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


def _cuda_ordinal(device_id: str) -> int:
    # CUDA accepts an unambiguous prefix of a GPU UUID in a visibility mask.
    uuid = device_id.split("-", 1)[1].lower()
    ordinals = [
        i
        for i in range(torch.cuda.device_count())
        if str(torch.cuda.get_device_properties(i).uuid)
        .lower()
        .removeprefix("gpu-")
        .removeprefix("mig-")
        .startswith(uuid)
    ]
    if len(ordinals) != 1:
        raise ValueError(f"Expected one visible CUDA device matching {device_id!r}")
    return ordinals[0]


def _managed_devices(
    config: ManagedServerConfig,
) -> tuple[ManagedServerConfig, list[Optional[int]]]:
    """Translate worker-local ordinals into the child process's device mask."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    mask = None if visible is None else visible.split(",")
    override = config.env.get("CUDA_VISIBLE_DEVICES")
    requested = str(config.gpu_ids) if override is None else override
    if requested in {"", "-1"} or (override is None and visible in {"", "-1"}):
        return replace(config, gpu_ids=""), []

    child_ids = []
    ordinals = []
    for item in requested.split(","):
        item = item.strip()
        if item.startswith(("GPU-", "MIG-")):
            if mask is None:
                # HTTP-only trainers can launch the server without a CUDA runtime.
                ordinal = None
            else:
                ordinal = mask.index(item) if item in mask else _cuda_ordinal(item)
            child_id = item
        elif override is not None and mask is not None:
            ordinal = mask.index(item)
            child_id = item
        else:
            ordinal = int(item)
            if ordinal < 0 or (mask is not None and ordinal >= len(mask)):
                raise ValueError(
                    f"GPU ordinal {ordinal} is outside worker visibility {visible!r}"
                )
            child_id = mask[ordinal] if mask is not None else item
        child_ids.append(child_id)
        ordinals.append(ordinal)
    return replace(config, gpu_ids=",".join(child_ids)), ordinals


class VllmHttpRolloutWorker(Worker):
    """Forward multimodal chat and update a single vLLM service.

    Route serving traffic through the worker during managed recovery. It owns
    pause/resume during updates and retains the last acknowledged base and
    adapter tensors in host memory. An external service's owner must recover an
    ambiguous update before reconnecting the worker.
    """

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
                if self._ipc_device is not None:
                    client.device_index = self._ipc_device
            else:
                url = server_url or OmegaConf.select(self._cfg, "rollout.vllm_http_url")
                if not url:
                    raise ValueError(
                        "Provide a server URL or managed server configuration"
                    )
                client = WteHttpClient(
                    str(url), device_index=max(0, int(os.environ.get("LOCAL_RANK", 0)))
                )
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

        if self._launcher is not None and self._ipc_device is None:
            self._ipc_device = _cuda_ordinal(self._launcher.cfg.gpu_ids)
            self.client.device_index = self._ipc_device

    @contextmanager
    def _update(self):
        # The worker owns pause/resume for its receiver. A failed transfer may
        # already have changed tensors even if /health and the version look good.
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
            prepared = []
            for spec in lora_adapters:
                name = spec["lora_name"]
                tensors = adapter_tensors[name]
                snapshot = None
                if self._launcher is not None:
                    snapshot = (
                        deepcopy(spec),
                        _snapshot(tensors),
                        mode,
                        reset_prefix_cache,
                    )
                prepared.append((name, spec, tensors, snapshot))

            results = {}
            with self._update() as client:
                for name, spec, tensors, snapshot in prepared:
                    result = client.sync_lora_adapters(
                        [spec],
                        {name: tensors},
                        mode,
                        weight_version,
                        reset_prefix_cache,
                    )
                    results.update(result["adapters"])
                    if snapshot is not None:
                        self._adapter_snapshots[name] = snapshot
                    if weight_version is not None:
                        self._version = weight_version
            return {"adapters": results, "finish": result["finish"]}

    def _restore(self, client: WteHttpClient) -> None:
        if self._ipc_device is not None:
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
            try:
                restarted = self._launcher.ensure_healthy_or_restart(self._restore)
            except Exception:
                self._needs_restore = True
                raise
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
        for attempt in range(2):
            error = None
            try:
                response = client.chat_completions(payload)
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
                requests.HTTPError,
            ) as exc:
                error = exc

            with self._control:
                # A request admitted before a restart can reach its replacement
                # at the same URL while the checkpoint is still being replayed.
                current = client is self._client and not self._needs_restore
                if current:
                    if error is None:
                        return response
                    if isinstance(error, requests.HTTPError) and (
                        error.response is None or error.response.status_code < 500
                    ):
                        raise error
                if (
                    attempt == 0
                    and retry_on_ft
                    and launcher is not None
                    and launcher is self._launcher
                    and (
                        client is not self._client or self.ensure_healthy_and_catchup()
                    )
                ):
                    client = self.client
                    continue
            if error is not None:
                raise error
            raise RuntimeError("The receiver changed while processing the chat request")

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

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

"""Manage one colocated vLLM HTTP server and its weight update lifecycle."""

from __future__ import annotations

from omegaconf import DictConfig

from rlinf.scheduler import Worker
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.rollout.vllm.process import ManagedServerConfig, VLLMServerProcess


class VLLMServerWorker(Worker):
    """Own one local server. The colocated actor sends weights directly to it."""

    def __init__(
        self, cfg: DictConfig, placement: ModelParallelComponentPlacement | None = None
    ) -> None:
        super().__init__()
        if placement is not None and not placement.is_collocated:
            raise ValueError("vLLM IPC requires colocated actor and server workers")
        self._cfg = cfg.rollout
        self._process: VLLMServerProcess | None = None

    def init_server(self) -> None:
        """Start the server and initialize IPC before exposing its loopback URL."""
        if self._process is not None:
            raise RuntimeError("vLLM is already running")
        cfg = self._cfg.vllm
        env = cfg.get("env", {})
        if "CUDA_VISIBLE_DEVICES" in env:
            raise ValueError("Only worker placement may set CUDA_VISIBLE_DEVICES")
        port = self.acquire_free_port()
        self._process = VLLMServerProcess(
            ManagedServerConfig(
                command=[
                    cfg.server_bin,
                    "serve",
                    self._cfg.model.model_path,
                    *cfg.get("args", []),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--weight-transfer-config",
                    '{"backend":"ipc"}',
                ],
                port=port,
                log_path=cfg.get("log_path"),
                env={
                    **env,
                    "VLLM_SERVER_DEV_MODE": "1",
                    "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
                },
            )
        )
        try:
            client = self._process.start()
            client.ensure_wte_initialized()
        except BaseException:
            try:
                self.stop()
            except Exception as exc:
                self.log_warning(f"Failed to stop vLLM after startup failure: {exc}")
            raise

    @property
    def _server(self) -> VLLMServerProcess:
        if self._process is None:
            raise RuntimeError("Call init_server() before accessing the vLLM server")
        return self._process

    def get_server_url(self) -> str:
        """Return the same endpoint for inference and weight transfer."""
        return self._server.base_url

    def is_healthy(self) -> bool:
        """Check the managed process and its HTTP listener."""
        return self._process is not None and self._process.is_alive()

    def pause_generation(self, mode: str = "drain") -> None:
        """Drain inference requests and invalidate prefix caches."""
        if mode != "drain":
            raise ValueError(f"Expected pause mode 'drain', got {mode!r}")
        self._server.client.pause(mode="wait", clear_cache=True)

    def start_weight_update(self) -> None:
        """Open an update after all servers have paused inference."""
        self._server.client.start_weight_update()

    def finish_weight_update(self, version: int) -> None:
        """Publish the runner's version once all actors have finished sending."""
        self._server.client.finish_weight_update(weight_version=str(version))

    def get_weight_version(self) -> int:
        """Read the committed version from the serving engine."""
        info = self._server.client.get_weight_version()
        version = info.get("weight_version") if isinstance(info, dict) else None
        if type(version) is int or (isinstance(version, str) and version.isdecimal()):
            return int(version)
        raise ValueError(f"Expected an integer vLLM weight_version, got {info!r}")

    def continue_generation(self) -> None:
        """Resume inference after the runner verifies every server's version."""
        self._server.client.resume()

    def stop(self) -> None:
        """Release the process group, including any partially updated receiver."""
        if self._process is not None:
            self._process.stop()
            self._process = None

    def _shutdown(self, unregister: bool = True) -> None:
        try:
            self.stop()
        finally:
            super()._shutdown(unregister=unregister)

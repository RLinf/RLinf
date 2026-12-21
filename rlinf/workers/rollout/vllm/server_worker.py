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

"""RLinf-managed, colocated HTTP rollout for the WTE training example."""

from __future__ import annotations

from omegaconf import DictConfig

from rlinf.scheduler import Worker
from rlinf.workers.rollout.vllm.process import ManagedServerConfig, VLLMServerProcess


class VLLMRolloutWorker(Worker):
    """Own a local vLLM process. Weights go directly from Actor to vLLM."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self._cfg = cfg.rollout.vllm
        self._process: VLLMServerProcess | None = None

    def init_worker(self) -> str:
        """Bind development endpoints only on loopback on a trusted host."""
        if self._process is not None:
            raise RuntimeError("vLLM is already running")
        cfg = self._cfg
        port = self.acquire_free_port()
        self._process = VLLMServerProcess(
            ManagedServerConfig(
                command=[
                    cfg.server_bin,
                    "serve",
                    cfg.model,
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
                    **cfg.get("env", {}),
                    "VLLM_SERVER_DEV_MODE": "1",
                    "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
                },
            )
        )
        self._process.start()
        return self._process.base_url

    def pause(self) -> None:
        """Drain inference requests and invalidate prefix caches."""
        self._process.client.pause()

    def resume(self) -> None:
        """Resume only after the runner has checked the receiver version."""
        self._process.client.resume()

    def loaded_version(self) -> int:
        """Read back the committed version from the serving engine."""
        return int(self._process.client.get_weight_version()["weight_version"])

    def stop(self) -> None:
        """Release the managed process group."""
        if self._process is not None:
            self._process.stop()
            self._process = None

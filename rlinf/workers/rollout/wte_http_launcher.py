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

"""Managed subprocess launcher for external vLLM / vLLM-Omni HTTP servers."""

from __future__ import annotations

import atexit
import logging
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from rlinf.workers.rollout.wte_http_client import WteHttpClient

logger = logging.getLogger(__name__)


@dataclass
class ManagedServerConfig:
    """Configuration for auto-launching an external vLLM or vLLM-Omni HTTP server."""

    command: list[str]
    host: str = "127.0.0.1"
    port: int = 8100
    gpu_ids: str = "0"
    env: dict[str, str] = field(default_factory=dict)
    log_path: Optional[str] = None
    startup_timeout_s: float = 300.0


class ManagedHttpServerLauncher:
    """Lifecycle & fault-tolerance manager for an external vLLM / vLLM-Omni server."""

    _ISOLATED_DIST_ENV_KEYS = (
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
    )

    def __init__(self, cfg: ManagedServerConfig) -> None:
        self.cfg = cfg
        self.base_url = f"http://{cfg.host}:{cfg.port}"
        self.client = WteHttpClient(self.base_url)
        self._proc: Optional[subprocess.Popen] = None
        self._log_file: Optional[Any] = None
        self.restart_count = 0
        atexit.register(self.stop)

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        for key in self._ISOLATED_DIST_ENV_KEYS:
            env.pop(key, None)
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(29500 + (self.cfg.port % 1000))
        env["CUDA_VISIBLE_DEVICES"] = str(self.cfg.gpu_ids)
        env.update(self.cfg.env)
        return env

    def start(self, wait_ready: bool = True) -> WteHttpClient:
        if self._proc is not None and self._proc.poll() is None:
            return self.client

        stdout_target: Any = subprocess.DEVNULL
        if self.cfg.log_path:
            os.makedirs(os.path.dirname(self.cfg.log_path) or ".", exist_ok=True)
            self._log_file = open(self.cfg.log_path, "ab")
            stdout_target = self._log_file

        logger.info(
            "ManagedHttpServerLauncher: starting server on GPU %s (%s): %s",
            self.cfg.gpu_ids,
            self.base_url,
            " ".join(self.cfg.command),
        )
        self._proc = subprocess.Popen(
            self.cfg.command,
            env=self._build_env(),
            stdout=stdout_target,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.client._wte_initialized = False

        if wait_ready:
            try:
                self.wait_ready()
            except Exception:
                self.stop()
                raise
        return self.client

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self.cfg.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"Managed server at {self.base_url} exited prematurely with code "
                    f"{self._proc.returncode} (log: {self.cfg.log_path})"
                )
            if self.client.is_healthy(timeout=2.0):
                return
            time.sleep(1.0)
        raise TimeoutError(
            f"Managed server at {self.base_url} failed to become ready within "
            f"{self.cfg.startup_timeout_s}s"
        )

    def is_alive(self) -> bool:
        return (
            self._proc is not None
            and self._proc.poll() is None
            and self.client.is_healthy(timeout=2.0)
        )

    def stop(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
                    try:
                        self._proc.wait(timeout=10.0)
                    except subprocess.TimeoutExpired:
                        os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                        self._proc.wait(timeout=5.0)
            except ProcessLookupError:
                pass
            except Exception as exc:
                logger.warning("ManagedHttpServerLauncher: stop error: %s", exc)
            finally:
                self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def ensure_healthy_or_restart(
        self,
        on_restart_catchup: Optional[Callable[[WteHttpClient], None]] = None,
    ) -> bool:
        """Respawn an unhealthy/dead server and replay the latest weights."""
        if self.is_alive():
            return False
        logger.warning(
            "ManagedHttpServerLauncher: server %s unhealthy/dead; restarting (attempt #%d)",
            self.base_url,
            self.restart_count + 1,
        )
        self.stop()
        self.restart_count += 1
        self.start(wait_ready=True)
        if on_restart_catchup is not None:
            try:
                on_restart_catchup(self.client)
            except Exception:
                self.stop()
                raise
        return True

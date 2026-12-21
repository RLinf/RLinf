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
import os
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import psutil

from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.wte_http_client import WteHttpClient


@dataclass
class ManagedServerConfig:
    """Configuration for auto-launching an external vLLM or vLLM-Omni HTTP server.

    Set ``gpu_ids`` to the comma-separated NVIDIA device IDs for the child.
    Use ``env`` to enable the development endpoints on a trusted vLLM server
    (``VLLM_SERVER_DEV_MODE=1``). CUDA IPC with pickled handles also requires
    ``VLLM_ALLOW_INSECURE_SERIALIZATION=1`` on the receiver.
    """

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
        host = f"[{cfg.host}]" if ":" in cfg.host else cfg.host
        self.base_url = f"http://{host}:{cfg.port}"
        self.client = WteHttpClient(self.base_url)
        self._proc: Optional[subprocess.Popen] = None
        self._log_file: Optional[Any] = None
        self.restart_count = 0
        atexit.register(self.stop)

    def _build_env(self) -> dict[str, str]:
        from rlinf.scheduler.hardware.accelerators import (
            AcceleratorType,
            AcceleratorUtil,
        )

        env = os.environ.copy()
        for key in self._ISOLATED_DIST_ENV_KEYS:
            env.pop(key, None)
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(29500 + (self.cfg.port % 1000))
        env.update(
            AcceleratorUtil.get_accelerator_env_var(
                AcceleratorType.NV_GPU, str(self.cfg.gpu_ids).split(",")
            )
        )
        env.update(self.cfg.env)
        return env

    def _addresses(self) -> list[tuple]:
        return socket.getaddrinfo(self.cfg.host, self.cfg.port, type=socket.SOCK_STREAM)

    def _check_port_available(self) -> None:
        for family, _, _, _, address in self._addresses():
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(address)
                probe.listen(1)

    def _owns_listener(self) -> bool:
        if self._proc is None or self._proc.poll() is not None:
            return False
        addresses = {(family, addr[0]) for family, _, _, _, addr in self._addresses()}
        sockets = [
            conn
            for conn in psutil.net_connections(kind="tcp")
            if conn.status == psutil.CONN_LISTEN and conn.laddr.port == self.cfg.port
        ]
        listeners = []
        for family, host in addresses:
            wildcard = "0.0.0.0" if family == socket.AF_INET else "::"
            matches = [
                conn
                for conn in sockets
                if conn.family == family and conn.laddr.ip in {host, wildcard}
            ]
            if not matches and family == socket.AF_INET:
                # A dual-stack IPv6 listener can also serve IPv4 health checks.
                matches = [conn for conn in sockets if conn.laddr.ip == "::"]
            listeners.extend(matches)
        try:
            return bool(listeners) and all(
                conn.pid is not None and os.getpgid(conn.pid) == self._proc.pid
                for conn in listeners
            )
        except (ProcessLookupError, PermissionError):
            return False

    def start(self, wait_ready: bool = True) -> WteHttpClient:
        """Launch the managed process and optionally wait for its own listener."""
        if self._proc is not None:
            if self._proc.poll() is None:
                if wait_ready:
                    self.wait_ready()
                return self.client
            self.stop()

        self._check_port_available()
        stdout_target: Any = subprocess.DEVNULL
        if self.cfg.log_path:
            os.makedirs(os.path.dirname(self.cfg.log_path) or ".", exist_ok=True)
            self._log_file = open(self.cfg.log_path, "ab")
            stdout_target = self._log_file

        get_logger().info(
            "ManagedHttpServerLauncher: starting server on GPU %s (%s): %s",
            self.cfg.gpu_ids,
            self.base_url,
            " ".join(self.cfg.command),
        )
        try:
            self._proc = subprocess.Popen(
                self.cfg.command,
                env=self._build_env(),
                stdout=stdout_target,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.client = WteHttpClient(self.base_url)
            if wait_ready:
                self.wait_ready()
        except BaseException:
            self.stop()
            raise
        return self.client

    def wait_ready(self) -> None:
        """Poll the health endpoint until ready or raise TimeoutError."""
        deadline = time.monotonic() + self.cfg.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"Managed server at {self.base_url} exited prematurely with code "
                    f"{self._proc.returncode} (log: {self.cfg.log_path})"
                )
            if self.is_alive():
                return
            time.sleep(1.0)
        raise TimeoutError(
            f"Managed server at {self.base_url} failed to become ready within "
            f"{self.cfg.startup_timeout_s}s"
        )

    def is_alive(self) -> bool:
        """Check that the managed process is running and serving requests."""
        return (
            self._proc is not None
            and self._proc.poll() is None
            and self.client.is_healthy(timeout=2.0)
            and self._owns_listener()
        )

    def stop(self) -> None:
        """Terminate the managed process group and close its log file."""
        proc = self._proc
        try:
            if proc is not None:
                # start_new_session makes the child PID the process group ID.
                # Workers can outlive the server process that spawned them.
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        proc.poll()  # Reap the leader so an empty group disappears.
                        os.killpg(proc.pid, 0)
                        time.sleep(0.05)
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
                self._proc = None
        finally:
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None

    def ensure_healthy_or_restart(
        self,
        on_restart_catchup: Optional[Callable[[WteHttpClient], None]] = None,
    ) -> bool:
        """Respawn an unhealthy/dead server and replay the latest weights."""
        if self.is_alive():
            return False
        get_logger().warning(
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

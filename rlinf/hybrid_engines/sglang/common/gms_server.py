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

"""Node-local GMS daemons and weight state shared across rollout worker restarts."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ray.actor import ActorHandle

    from rlinf.scheduler import WorkerAddress

_TAGS = ("weights", "kv_cache")


@dataclass(frozen=True)
class GMSState:
    """Last completed memory transitions for one rollout rank."""

    ready: bool
    offloaded: frozenset[str] = frozenset()
    version: int = 0


class GMSServers:
    """Own one daemon per TP device for the lifetime of a rollout rank."""

    def __init__(
        self, manager: ActorHandle | None = None, address: WorkerAddress | None = None
    ) -> None:
        self._directory = tempfile.TemporaryDirectory(prefix="rlg-", dir="/tmp")
        self._children: list[subprocess.Popen] = []
        self._devices: range | None = None
        self._generation = 0
        self._state: GMSState | None = None
        if manager is not None:
            self._watcher = asyncio.create_task(self._watch_rank(manager, address))

    async def _watch_rank(self, manager: ActorHandle, address: WorkerAddress) -> None:
        """Retire a detached service when its rank or the owning job is gone."""
        import ray

        try:
            while True:
                info = await manager.get_worker_info.remote(address)
                if info is None or not (info.alive or info.auto_recovery):
                    break
                await asyncio.sleep(1)
        except ray.exceptions.RayActorError:
            pass
        self.close()
        # Ray schedules shutdown before raising its exit signal. This background
        # task has no Ray method wrapper to consume that signal.
        with suppress(ray.exceptions.AsyncioActorExit):
            ray.actor.exit_actor()

    @property
    def directory(self) -> str:
        """Private socket directory shared by successive owners of this rank."""
        return self._directory.name

    async def acquire(
        self, devices: range, generation: int
    ) -> tuple[str, GMSState | None]:
        """Start services on first use or reconnect a replacement on the same devices."""
        if generation < self._generation:
            raise RuntimeError(
                f"Stale GMS generation {generation}, current {self._generation}"
            )
        self._generation = generation
        if self._devices is None:
            try:
                await self._start(devices)
            except BaseException:
                self._stop()
                # A failed bind can leave sockets that must not count as ready.
                self._directory.cleanup()
                self._directory = tempfile.TemporaryDirectory(prefix="rlg-", dir="/tmp")
                raise
        elif self._devices != devices or any(
            child.poll() is not None for child in self._children
        ):
            raise RuntimeError(
                "Cannot restore GMS weights after a device change or daemon exit"
            )
        return self.directory, self._state

    def record(self, generation: int, state: GMSState) -> None:
        """Fence delayed acknowledgements from a retired worker."""
        if generation != self._generation:
            raise RuntimeError(
                f"Stale GMS generation {generation}, current {self._generation}"
            )
        self._state = state

    async def _start(self, devices: range) -> None:
        """Wait for every daemon to bind all sockets before launching SGLang."""
        for device in devices:
            self._children.append(
                subprocess.Popen(
                    [sys.executable, "-m", __name__, str(device)],
                    env={**os.environ, "GMS_SOCKET_DIR": self.directory},
                    stdin=subprocess.PIPE,
                )
            )
        async with asyncio.timeout(60):
            while True:
                for child in self._children:
                    if child.poll() is not None:
                        raise RuntimeError(
                            f"GMS daemon exited with status {child.returncode}"
                        )
                if len(list(Path(self.directory).glob("*.sock"))) == len(_TAGS) * len(
                    devices
                ):
                    self._devices = devices
                    return
                await asyncio.sleep(0.05)

    def close(self) -> None:
        """Release the rank's GPU memory and socket directory."""
        self._stop()
        self._directory.cleanup()

    def _stop(self) -> None:
        while self._children:
            child = self._children.pop()
            child.stdin.close()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


async def _serve(device: int) -> None:
    from gpu_memory_service.common.utils import get_socket_path
    from gpu_memory_service.server.rpc import GMSRPCServer

    # The pipe also closes when the driver loses its service actor.
    parent_exit = asyncio.Event()
    asyncio.get_running_loop().add_reader(sys.stdin, parent_exit.set)
    servers = [
        GMSRPCServer(
            get_socket_path(device, tag), device=device, allocation_retry_timeout=15
        )
        for tag in _TAGS
    ]
    tasks = [asyncio.create_task(server.serve()) for server in servers]
    tasks.append(asyncio.create_task(parent_exit.wait()))
    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in done:
        task.result()


if __name__ == "__main__":
    asyncio.run(_serve(int(sys.argv[1])))

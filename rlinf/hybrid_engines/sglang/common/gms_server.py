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

"""Private GMS servers owned by a rollout backend, independent of its schedulers."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_TAGS = ("weights", "kv_cache", "warm_weights")


class GMSServers:
    """Serve live weights, KV storage and isolated warmup weights per TP device."""

    def __init__(self) -> None:
        self._directory = tempfile.TemporaryDirectory(prefix="rlg-", dir="/tmp")
        self._children: list[subprocess.Popen] = []

    @property
    def directory(self) -> str:
        """Private socket directory shared only by this engine pair."""
        return self._directory.name

    async def start(self, devices: range) -> None:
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
                    return
                await asyncio.sleep(0.05)

    def close(self) -> None:
        """Stop serving after both SGLang process groups have been reaped."""
        while self._children:
            child = self._children.pop()
            child.stdin.close()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        self._directory.cleanup()


async def _serve(device: int) -> None:
    from gpu_memory_service.common.utils import get_socket_path
    from gpu_memory_service.server.rpc import GMSRPCServer

    # The pipe also closes when Ray kills the owning rollout worker.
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

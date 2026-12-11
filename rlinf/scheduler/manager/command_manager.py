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

import asyncio
from typing import Any, Optional

from .manager import Manager
from .worker_manager import WorkerAddress


class CommandManager(Manager):
    """Global manager that routes worker command requests and responses."""

    MANAGER_NAME = "CommandManager"

    def __init__(self):
        """Initialize the command manager."""
        super().__init__()
        self._request_queue_map: dict[WorkerAddress, asyncio.Queue[Any]] = {}
        self._response_queue_map: dict[str, asyncio.Queue[Any]] = {}
        self._request_owner_map: dict[str, WorkerAddress] = {}
        self._lock = asyncio.Lock()

    def _get_request_queue(self, worker_address: WorkerAddress) -> asyncio.Queue[Any]:
        """Return the request queue for the given worker."""
        return self._request_queue_map.setdefault(worker_address, asyncio.Queue())

    def _get_response_queue(self, request_id: str) -> asyncio.Queue[Any]:
        """Return the response queue for the given request id."""
        return self._response_queue_map.setdefault(request_id, asyncio.Queue())

    async def put_command(
        self,
        worker_address: WorkerAddress,
        cmd: Any,
        requester_address: Optional[WorkerAddress] = None,
    ):
        """Enqueue a command for the specified worker address."""
        async with self._lock:
            queue = self._get_request_queue(worker_address)
            if requester_address is not None and not getattr(cmd, "no_return", False):
                self._request_owner_map[cmd.id] = requester_address
        await queue.put(cmd)

    async def get_command(
        self, worker_address: WorkerAddress, nowait: bool = False
    ) -> Any:
        """Pop a pending command for the specified worker address."""
        async with self._lock:
            queue = self._get_request_queue(worker_address)
        if nowait:
            cmd = queue.get_nowait()
        else:
            cmd = await queue.get()
        if queue.empty():
            async with self._lock:
                if (
                    queue.empty()
                    and self._request_queue_map.get(worker_address) is queue
                ):
                    self._request_queue_map.pop(worker_address, None)
        return cmd

    async def put_response(self, request_id: str, response: Any):
        """Enqueue a response for the specified request id."""
        async with self._lock:
            queue = self._get_response_queue(request_id)
        await queue.put(response)

    async def get_response(self, request_id: str, nowait: bool = False) -> Any:
        """Pop one response for the specified request id."""
        async with self._lock:
            queue = self._get_response_queue(request_id)
        if nowait:
            response = queue.get_nowait()
        else:
            response = await queue.get()
        if queue.empty():
            async with self._lock:
                if queue.empty() and self._response_queue_map.get(request_id) is queue:
                    self._response_queue_map.pop(request_id, None)
        return response

    async def cleanup_request(self, request_id: str):
        """Remove response and ownership state for a completed request."""
        async with self._lock:
            self._response_queue_map.pop(request_id, None)
            self._request_owner_map.pop(request_id, None)

    async def unregister_worker(self, worker_address: WorkerAddress):
        """Drop command state owned by or targeted at the removed worker."""
        async with self._lock:
            self._request_queue_map.pop(worker_address, None)

            request_ids_to_clear = [
                request_id
                for request_id, owner in self._request_owner_map.items()
                if owner == worker_address
            ]
            for request_id in request_ids_to_clear:
                self._response_queue_map.pop(request_id, None)
                self._request_owner_map.pop(request_id, None)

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

from ..trace import emit_scheduler_trace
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
        self._active_unique_ids: dict[WorkerAddress, str] = {}
        self._pending_targets_map: dict[WorkerAddress, list[tuple[str, str]]] = {}
        self._lock = asyncio.Lock()

    async def register_worker(
        self, worker_address: WorkerAddress, unique_id: Optional[str]
    ):
        """Record the active incarnation ID for a registered worker address."""
        async with self._lock:
            if unique_id is not None:
                self._active_unique_ids[worker_address] = unique_id
        if unique_id is not None:
            emit_scheduler_trace(
                "cmd_register_worker",
                addr=worker_address.get_name(),
                unique_id=unique_id,
            )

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
        target_unique_id = getattr(cmd, "target_unique_id", None)
        rejected_response = None
        async with self._lock:
            if target_unique_id is not None:
                current_uid = self._active_unique_ids.get(worker_address)
                if current_uid != target_unique_id:
                    if not getattr(cmd, "no_return", False):
                        from ..worker.worker import WorkerCMDResponse

                        resp_queue = self._get_response_queue(cmd.id)
                        rejected_response = (
                            resp_queue,
                            WorkerCMDResponse(
                                id=cmd.id,
                                worker_address=worker_address.get_name(),
                                rank=worker_address.rank,
                                function_name=getattr(cmd, "function_name", ""),
                                success=False,
                                error=(
                                    f"Target worker {worker_address.get_name()} "
                                    f"incarnation {target_unique_id} is no longer active "
                                    f"(current={current_uid})."
                                ),
                            ),
                        )
                    queue = None
                else:
                    queue = self._get_request_queue(worker_address)
            else:
                queue = self._get_request_queue(worker_address)

            if queue is not None and not getattr(cmd, "no_return", False):
                if requester_address is not None:
                    self._request_owner_map[cmd.id] = requester_address
                self._pending_targets_map.setdefault(worker_address, []).append(
                    (cmd.id, getattr(cmd, "function_name", ""))
                )

        if rejected_response is not None:
            emit_scheduler_trace(
                "cmd_rejected",
                addr=worker_address.get_name(),
                req_id=getattr(cmd, "id", None),
                target_unique_id=target_unique_id,
                active_unique_id=current_uid,
                no_return=getattr(cmd, "no_return", False),
                function_name=getattr(cmd, "function_name", ""),
            )
            resp_queue, response = rejected_response
            await resp_queue.put(response)
            return
        if queue is not None:
            emit_scheduler_trace(
                "cmd_enqueued",
                addr=worker_address.get_name(),
                req_id=getattr(cmd, "id", None),
                target_unique_id=target_unique_id,
                no_return=getattr(cmd, "no_return", False),
                function_name=getattr(cmd, "function_name", ""),
            )
            await queue.put(cmd)
        elif target_unique_id is not None:
            emit_scheduler_trace(
                "cmd_rejected",
                addr=worker_address.get_name(),
                req_id=getattr(cmd, "id", None),
                target_unique_id=target_unique_id,
                active_unique_id=current_uid,
                no_return=getattr(cmd, "no_return", False),
                function_name=getattr(cmd, "function_name", ""),
            )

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
        resp_addr_name = getattr(response, "worker_address", None)
        async with self._lock:
            queue = self._get_response_queue(request_id)
            if resp_addr_name is not None:
                for addr, pending in list(self._pending_targets_map.items()):
                    if addr.get_name() == resp_addr_name:
                        for idx, (req_id, _) in enumerate(pending):
                            if req_id == request_id:
                                pending.pop(idx)
                                break
                        if not pending:
                            self._pending_targets_map.pop(addr, None)
                        break
        await queue.put(response)
        emit_scheduler_trace(
            "cmd_response",
            req_id=request_id,
            addr=resp_addr_name,
            success=getattr(response, "success", True),
        )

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
            for addr, pending in list(self._pending_targets_map.items()):
                remaining = [entry for entry in pending if entry[0] != request_id]
                if remaining:
                    self._pending_targets_map[addr] = remaining
                else:
                    self._pending_targets_map.pop(addr, None)

    async def unregister_worker(
        self, worker_address: WorkerAddress, unique_id: Optional[str] = None
    ):
        """Drop command state owned by or targeted at the removed worker."""
        failure_notifications: list[tuple[asyncio.Queue[Any], Any]] = []
        async with self._lock:
            if unique_id is not None:
                current_uid = self._active_unique_ids.get(worker_address)
                if current_uid is not None and current_uid != unique_id:
                    return
            self._active_unique_ids.pop(worker_address, None)
            self._request_queue_map.pop(worker_address, None)

            pending_targets = self._pending_targets_map.pop(worker_address, [])
            if pending_targets:
                from ..worker.worker import WorkerCMDResponse

                for req_id, fn_name in pending_targets:
                    resp_queue = self._get_response_queue(req_id)
                    failure_notifications.append(
                        (
                            resp_queue,
                            WorkerCMDResponse(
                                id=req_id,
                                worker_address=worker_address.get_name(),
                                rank=worker_address.rank,
                                function_name=fn_name,
                                success=False,
                                error=(
                                    f"Worker {worker_address.get_name()} died or was "
                                    f"unregistered before responding to '{fn_name}'."
                                ),
                            ),
                        )
                    )

            request_ids_to_clear = [
                request_id
                for request_id, owner in self._request_owner_map.items()
                if owner == worker_address
            ]
            for request_id in request_ids_to_clear:
                self._response_queue_map.pop(request_id, None)
                self._request_owner_map.pop(request_id, None)

        if failure_notifications:
            emit_scheduler_trace(
                "cmd_failed_on_unregister",
                addr=worker_address.get_name(),
                unique_id=unique_id,
                failed_req_ids=[resp.id for _, resp in failure_notifications],
            )
        emit_scheduler_trace(
            "cmd_unregister_worker",
            addr=worker_address.get_name(),
            unique_id=unique_id,
            failed_req_ids=[resp.id for _, resp in failure_notifications],
        )
        for resp_queue, response in failure_notifications:
            await resp_queue.put(response)

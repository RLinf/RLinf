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
    MAX_CONCURRENCY: Optional[int] = 10000

    def __init__(self):
        """Initialize the command manager."""
        super().__init__()
        self._request_queue_map: dict[WorkerAddress, asyncio.Queue[Any]] = {}
        self._request_queue_waiters: dict[asyncio.Queue[Any], int] = {}
        self._response_queue_map: dict[str, asyncio.Queue[Any]] = {}
        self._request_owner_map: dict[str, WorkerAddress] = {}
        self._active_unique_ids: dict[WorkerAddress, str] = {}
        self._active_generations: dict[WorkerAddress, int] = {}
        self._min_valid_generations: dict[WorkerAddress, int] = {}
        self._unregistered_addresses: set[WorkerAddress] = set()
        self._pending_targets_map: dict[WorkerAddress, list[tuple[str, str]]] = {}
        self._lock = asyncio.Lock()

    def _collect_pending_failures_locked(
        self,
        worker_address: WorkerAddress,
        reason: str,
    ) -> list[tuple[asyncio.Queue[Any], Any]]:
        """Drain ``_pending_targets_map[worker_address]`` into failure responses."""
        pending_targets = self._pending_targets_map.pop(worker_address, [])
        if not pending_targets:
            return []
        from ..worker.worker import WorkerCMDResponse

        notifications: list[tuple[asyncio.Queue[Any], Any]] = []
        for req_id, fn_name in pending_targets:
            resp_queue = self._get_response_queue(req_id)
            notifications.append(
                (
                    resp_queue,
                    WorkerCMDResponse(
                        id=req_id,
                        worker_address=worker_address.get_name(),
                        rank=worker_address.rank,
                        function_name=fn_name,
                        success=False,
                        error=reason.format(
                            addr=worker_address.get_name(), fn_name=fn_name
                        ),
                    ),
                )
            )
        return notifications

    def _cleanup_owned_requests_locked(self, worker_address: WorkerAddress) -> None:
        """Drop response queues and pending-target entries owned by a removed or superseded worker."""
        request_ids_to_clear = {
            request_id
            for request_id, owner in self._request_owner_map.items()
            if owner == worker_address
        }
        if not request_ids_to_clear:
            return
        for request_id in request_ids_to_clear:
            self._response_queue_map.pop(request_id, None)
            self._request_owner_map.pop(request_id, None)
        cleaned_by_req: dict[str, list[str]] = {}
        for target_addr in list(self._pending_targets_map.keys()):
            remaining = []
            for entry in self._pending_targets_map[target_addr]:
                if entry[0] in request_ids_to_clear:
                    cleaned_by_req.setdefault(entry[0], []).append(
                        target_addr.get_name()
                    )
                else:
                    remaining.append(entry)
            if remaining:
                self._pending_targets_map[target_addr] = remaining
            else:
                self._pending_targets_map.pop(target_addr, None)
        for req_id, addrs in cleaned_by_req.items():
            emit_scheduler_trace(
                "cmd_cleanup",
                req_id=req_id,
                addrs=addrs,
            )

    async def register_worker(
        self,
        worker_address: WorkerAddress,
        unique_id: Optional[str],
        generation: Optional[int] = None,
    ):
        """Record the active incarnation ID and monotonic generation for a worker address."""
        failure_notifications: list[tuple[asyncio.Queue[Any], Any]] = []
        async with self._lock:
            prev_uid = self._active_unique_ids.get(worker_address)
            prev_gen = self._active_generations.get(worker_address)
            if generation is not None:
                min_gen = self._min_valid_generations.get(worker_address, 0)
                if generation < min_gen:
                    emit_scheduler_trace(
                        "cmd_register_rejected",
                        addr=worker_address.get_name(),
                        unique_id=unique_id,
                        generation=generation,
                        min_valid_generation=min_gen,
                    )
                    return
                self._active_generations[worker_address] = generation
                self._min_valid_generations[worker_address] = generation
            if unique_id is not None:
                self._active_unique_ids[worker_address] = unique_id
            self._unregistered_addresses.discard(worker_address)
            superseded = (
                prev_gen is not None
                and generation is not None
                and generation > prev_gen
            ) or (
                prev_uid is not None and unique_id is not None and unique_id != prev_uid
            )
            if superseded:
                # A newer incarnation replaced an active one before unregister ran;
                # fail orphaned pending waiters, then drop stale queues and
                # owned response queues (after pending collection so self-targeted
                # requests cannot re-create leaked response queues).
                self._request_queue_map.pop(worker_address, None)
                failure_notifications = self._collect_pending_failures_locked(
                    worker_address,
                    "Worker {addr} was superseded by a newer incarnation before responding to '{fn_name}'.",
                )
                self._cleanup_owned_requests_locked(worker_address)
                if failure_notifications:
                    emit_scheduler_trace(
                        "cmd_failed_on_unregister",
                        addr=worker_address.get_name(),
                        unique_id=prev_uid,
                        failed_req_ids=[resp.id for _, resp in failure_notifications],
                    )
            if unique_id is not None or generation is not None:
                emit_scheduler_trace(
                    "cmd_register_worker",
                    addr=worker_address.get_name(),
                    unique_id=unique_id,
                    generation=generation,
                )
        for resp_queue, response in failure_notifications:
            await resp_queue.put(response)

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
        target_unique_id = cmd.target_unique_id
        target_generation = cmd.target_generation
        rejected_response = None
        async with self._lock:
            current_uid = self._active_unique_ids.get(worker_address)
            current_gen = self._active_generations.get(worker_address)
            min_valid_gen = self._min_valid_generations.get(worker_address, 0)
            uid_mismatch = (
                target_unique_id is not None and current_uid != target_unique_id
            )
            gen_mismatch = target_generation is not None and (
                target_generation < min_valid_gen or current_gen != target_generation
            )
            slot_unregistered = (
                worker_address in self._unregistered_addresses
                and current_uid is None
                and current_gen is None
            )
            if uid_mismatch or gen_mismatch or slot_unregistered:
                if not cmd.no_return:
                    from ..worker.worker import WorkerCMDResponse

                    resp_queue = self._get_response_queue(cmd.id)
                    if requester_address is not None:
                        self._request_owner_map[cmd.id] = requester_address
                    rejected_response = (
                        resp_queue,
                        WorkerCMDResponse(
                            id=cmd.id,
                            worker_address=worker_address.get_name(),
                            rank=worker_address.rank,
                            function_name=cmd.function_name,
                            success=False,
                            error=(
                                f"Target worker {worker_address.get_name()} "
                                f"incarnation ({target_unique_id}, gen={target_generation}) "
                                f"is no longer active "
                                f"(current={current_uid}, gen={current_gen}, min_gen={min_valid_gen})."
                            ),
                        ),
                    )
                queue = None
            else:
                queue = self._get_request_queue(worker_address)

            if queue is not None and not cmd.no_return:
                if requester_address is not None:
                    self._request_owner_map[cmd.id] = requester_address
                self._pending_targets_map.setdefault(worker_address, []).append(
                    (cmd.id, cmd.function_name)
                )

            if rejected_response is not None or queue is None:
                emit_scheduler_trace(
                    "cmd_rejected",
                    addr=worker_address.get_name(),
                    req_id=cmd.id,
                    target_unique_id=target_unique_id,
                    active_unique_id=current_uid,
                    target_generation=target_generation,
                    active_generation=current_gen,
                    no_return=cmd.no_return,
                    function_name=cmd.function_name,
                )
            elif queue is not None:
                emit_scheduler_trace(
                    "cmd_enqueued",
                    addr=worker_address.get_name(),
                    req_id=cmd.id,
                    target_unique_id=target_unique_id,
                    target_generation=target_generation,
                    no_return=cmd.no_return,
                    function_name=cmd.function_name,
                )

        if rejected_response is not None:
            resp_queue, response = rejected_response
            await resp_queue.put(response)
            return
        if queue is not None:
            await queue.put(cmd)

    async def get_command(
        self,
        worker_address: WorkerAddress,
        nowait: bool = False,
        timeout: Optional[float] = None,
    ) -> Any:
        """Pop a pending command for the specified worker address.

        When ``nowait`` is ``False`` and ``timeout`` is set, waits up to
        ``timeout`` seconds for a command and returns ``None`` if none arrives.
        """
        async with self._lock:
            queue = self._get_request_queue(worker_address)
            if not nowait:
                self._request_queue_waiters[queue] = (
                    self._request_queue_waiters.get(queue, 0) + 1
                )
        if nowait:
            cmd = queue.get_nowait()
            if queue.empty():
                async with self._lock:
                    if (
                        queue.empty()
                        and self._request_queue_waiters.get(queue, 0) == 0
                        and self._request_queue_map.get(worker_address) is queue
                    ):
                        self._request_queue_map.pop(worker_address, None)
            return cmd

        try:
            if timeout is None:
                cmd = await queue.get()
            else:
                try:
                    cmd = await asyncio.wait_for(queue.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    cmd = None
        finally:
            async with self._lock:
                remaining = self._request_queue_waiters.get(queue, 1) - 1
                if remaining <= 0:
                    self._request_queue_waiters.pop(queue, None)
                else:
                    self._request_queue_waiters[queue] = remaining
                if (
                    queue.empty()
                    and self._request_queue_waiters.get(queue, 0) == 0
                    and self._request_queue_map.get(worker_address) is queue
                ):
                    self._request_queue_map.pop(worker_address, None)
        return cmd

    async def put_response(self, request_id: str, response: Any):
        """Enqueue a response for the specified request id."""
        resp_addr_name = response.worker_address
        queue: Optional[asyncio.Queue[Any]] = None
        async with self._lock:
            matched_pending = False
            if resp_addr_name is not None:
                for addr, pending in list(self._pending_targets_map.items()):
                    if addr.get_name() == resp_addr_name:
                        for idx, (req_id, _) in enumerate(pending):
                            if req_id == request_id:
                                pending.pop(idx)
                                matched_pending = True
                                break
                        if not pending:
                            self._pending_targets_map.pop(addr, None)
                        break
            if (resp_addr_name is not None and not matched_pending) or (
                not matched_pending
                and request_id not in self._response_queue_map
                and request_id not in self._request_owner_map
            ):
                # This target's pending entry was already settled (by unregister,
                # supersede, cleanup, or an earlier response); drop the late
                # duplicate so multi-target waiters never exit early or leak queues.
                return
            queue = self._get_response_queue(request_id)
            emit_scheduler_trace(
                "cmd_response",
                req_id=request_id,
                addr=resp_addr_name,
                success=response.success,
            )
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
            cleaned_addrs: list[str] = []
            for addr, pending in list(self._pending_targets_map.items()):
                remaining = [entry for entry in pending if entry[0] != request_id]
                if len(remaining) != len(pending):
                    cleaned_addrs.append(addr.get_name())
                if remaining:
                    self._pending_targets_map[addr] = remaining
                else:
                    self._pending_targets_map.pop(addr, None)
            if cleaned_addrs:
                emit_scheduler_trace(
                    "cmd_cleanup",
                    req_id=request_id,
                    addrs=cleaned_addrs,
                )

    async def unregister_worker(
        self,
        worker_address: WorkerAddress,
        unique_id: Optional[str] = None,
        generation: Optional[int] = None,
    ):
        """Drop command state owned by or targeted at the removed worker."""
        failure_notifications: list[tuple[asyncio.Queue[Any], Any]] = []
        async with self._lock:
            if unique_id is not None:
                current_uid = self._active_unique_ids.get(worker_address)
                if current_uid is not None and current_uid != unique_id:
                    return
            if generation is not None:
                current_gen = self._active_generations.get(worker_address)
                if current_gen is not None and generation < current_gen:
                    return
                self._min_valid_generations[worker_address] = max(
                    self._min_valid_generations.get(worker_address, 0),
                    generation + 1,
                )
            else:
                current_gen = self._active_generations.get(worker_address)
                if current_gen is not None:
                    self._min_valid_generations[worker_address] = max(
                        self._min_valid_generations.get(worker_address, 0),
                        current_gen + 1,
                    )
            self._active_unique_ids.pop(worker_address, None)
            self._active_generations.pop(worker_address, None)
            self._unregistered_addresses.add(worker_address)
            self._request_queue_map.pop(worker_address, None)

            failure_notifications = self._collect_pending_failures_locked(
                worker_address,
                "Worker {addr} died or was unregistered before responding to '{fn_name}'.",
            )

            self._cleanup_owned_requests_locked(worker_address)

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
                generation=generation,
                failed_req_ids=[resp.id for _, resp in failure_notifications],
            )
        for resp_queue, response in failure_notifications:
            await resp_queue.put(response)

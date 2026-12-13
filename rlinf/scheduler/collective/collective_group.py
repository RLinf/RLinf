# Copyright 2025 The RLinf Authors.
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

import io
import itertools
import logging
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, is_dataclass, replace
from datetime import timedelta
from functools import partial
from pickle import Pickler, Unpickler
from queue import Empty, Queue
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

import ray
import torch
import torch.distributed as dist
from ray.cloudpickle import Pickler as CloudPickler
from torch.multiprocessing.reductions import reduce_tensor

from ..cluster import Cluster
from ..cluster.utils import (
    pack_dataclass_tensors,
    unpack_dataclass_tensors,
)
from ..manager import (
    CollectiveGroupInfo,
    CollectiveManager,
    NetEmulationManager,
    WorkerInfo,
)
from ..trace import emit_scheduler_trace
from ..worker import Worker, WorkerAddress
from .async_work import (
    AsyncFuncWork,
    AsyncWork,
    AsyncWorkRetryInterrupted,
    PeerCommunicationError,
)
from .tensor_buffer_pool import BufferLease
from .tensor_compression import TensorCompressionWireMetadata

if TYPE_CHECKING:
    from .collective import Collective
    from .multi_channel_pg import MultiChannelProcessGroup


@dataclass
class TensorData:
    """Metadata for tensor containers and dataclasses with nested tensors.

    Used by TENSOR_LIST, TENSOR_DICT, and DATACLASS_WITH_TENSORS object types
    to pass precomputed device info and an optional dataclass skeleton.
    """

    cpu_tensor_mask: list[bool]
    """Per-tensor mask for CPU placement; used for wire metadata."""

    cpu_tensors: list[torch.Tensor]
    """CPU payloads, replaced by encoded byte tensors after preparation."""

    accel_tensors: list[torch.Tensor]
    """Pre-partitioned accelerator tensors."""

    compression: Optional[TensorCompressionWireMetadata] = None
    """Compression metadata for the prepared CPU wire tensors."""

    # For dataclass
    tensors_list: Optional[list[torch.Tensor]] = None
    skeleton: Optional[Any] = None

    @property
    def has_cpu_tensor(self) -> bool:
        """Whether at least one tensor is on CPU."""
        return bool(self.cpu_tensors)

    @property
    def has_accel_tensor(self) -> bool:
        """Whether at least one tensor is on accelerator."""
        return bool(self.accel_tensors)


@dataclass
class CollectiveGroupOptions:
    """Options for the scheduler collective group.

    For accelerator communication options, see ProcessGroupNCCL.Options.
    """

    accel_cluster_size: Optional[int] = None
    """The cluster size for the accelerator communication."""

    accel_max_ctas: Optional[int] = None
    """The maximum number of collective threads to use for GPU communication via NCCL-like accelerator CCLs.
    Higher value of this option means more GPU computation resource (e.g., SM) consumption but better communication efficiency.
    Lower value of this option means less GPU computation resource (e.g., SM) consumption but worse communication efficiency."""

    accel_min_ctas: Optional[int] = None
    """The minimum number of collective threads to use for GPU communication via NCCL-like accelerator CCLs.
    Similar to accel_max_ctas, but with lower value means less GPU computation resource (e.g., SM) consumption but worse communication efficiency."""

    is_high_priority_stream: bool = False
    """Whether to use a high priority stream for GPU communication via NCCL-like accelerator CCLs."""

    use_ring_broadcast: bool = False
    """If True, force the broadcast tensor-list path to use the ring algorithm:
    the source sends each tensor to the first receiver, which then broadcasts
    it to the other receivers. While the first receiver async-broadcasts
    tensor K, it concurrently receives tensor K+1 from the source. When False
    (default), the ring algorithm is still auto-selected when all receivers
    share the same root WorkerGroup (a common pattern, e.g. actor -> all
    rollout ranks)."""

    retry_on_peer_death: bool = False
    """If True, keep retrying collective operations when a peer dies or is
    scaled down until a replacement incarnation registers. When False (default),
    collective operations fail fast with MCProcessGroupError unless the peer
    has auto-recovery enabled."""

    def is_empty_options(self) -> bool:
        """Check if the options are empty."""
        empty_options = CollectiveGroupOptions()
        return self == empty_options


class CollectiveWorkQueue:
    """A queue for managing asynchronous collective operations."""

    SEND = 0
    RECV = 1
    BROADCAST = 2
    _SHUTDOWN_SENTINEL = object()
    WorkQueueItem = tuple[AsyncFuncWork, int, Optional[torch.Event]]

    def __init__(
        self,
        comm_type: int,
        logger: logging.Logger,
        worker: Optional[Worker] = None,
    ):
        """Initialize the CollectiveWorkQueue.

        Args:
            comm_type (int): The type of the communication (SEND or RECV or BROADCAST).
            logger (logging.Logger): The logger to use for logging messages.
            worker (Optional[Worker]): The owning worker for accelerator context.

        """
        self._accel_stream = None
        self._stream_ctx = nullcontext()
        self._worker = worker or Worker.current_worker
        self._work_queue: Queue[tuple[Any, int, Optional[torch.Event]]] = Queue()
        self._work_done = True
        self._type = comm_type
        self._logger = logger
        self._lock = threading.Lock()
        self._shutting_down = False
        self._exited = False
        self._active_item: Optional[CollectiveWorkQueue.WorkQueueItem] = None
        self._requeue_items: list[CollectiveWorkQueue.WorkQueueItem] = []
        self._late_replay_sink: Optional[
            Callable[[list["CollectiveWorkQueue.WorkQueueItem"]], None]
        ] = None
        self._thread = threading.Thread(target=self._run_queue, daemon=True)
        self._thread.start()

    @property
    def done(self):
        """Check if the work queue is done."""
        return self._work_done

    @property
    def shutting_down(self):
        """Check if the work queue is shutting down."""
        with self._lock:
            return self._shutting_down

    def enqueue(
        self,
        work: AsyncFuncWork,
        comm_id: int,
        event: Optional[torch.Event] = None,
    ) -> bool:
        """Enqueue a work to the queue.

        Returns:
            bool: True if the work was accepted, or False if the queue is
                already shutting down (caller must route or fail the work).
        """
        with self._lock:
            if self._shutting_down:
                self._logger.debug(
                    f"Work queue is shutting down, deferring work with comm_id {comm_id}"
                )
                return False
            self._work_done = False
            work._should_abort_retry = lambda: self.shutting_down
            self._work_queue.put((work, comm_id, event))
            return True

    def begin_shutdown(self) -> None:
        """Mark the queue shutting down and drain pending work before aborting transports."""
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            self._requeue_items = []
            while True:
                try:
                    item = self._work_queue.get_nowait()
                    if (
                        item[0] is not CollectiveWorkQueue._SHUTDOWN_SENTINEL
                        and not item[0].done()
                    ):
                        self._requeue_items.append(item)
                except Empty:
                    break
            if self._requeue_items:
                self._logger.warning(
                    "Collected %d pending work items for replay during shutdown",
                    len(self._requeue_items),
                )
            self._work_queue.put((CollectiveWorkQueue._SHUTDOWN_SENTINEL, -1, None))

    def discard_and_shutdown(
        self,
        timeout: float = 5.0,
        on_late_replay: Optional[
            Callable[[list["CollectiveWorkQueue.WorkQueueItem"]], None]
        ] = None,
        return_pending_on_timeout: bool = False,
    ) -> tuple[bool, list[WorkQueueItem]]:
        """Stop the worker thread and return work that should be replayed.

        Pending queued work is removed from the queue immediately. Retryable
        work that is currently running will stop retrying once shutdown is
        observed and will also be handed back for replay. A thread sitting in a
        collective that has not failed yet cannot hand its work back within
        ``timeout``; that work goes to ``on_late_replay`` when the thread
        finally exits, since dropping it strands whoever waits on it.

        Args:
            timeout: Maximum seconds to wait for thread shutdown.
            on_late_replay: Receives the work of a thread that exits after
                ``timeout``, in queue order. Without it that work is dropped.
            return_pending_on_timeout: When True (e.g. final shutdown), return
                already-drained pending items immediately if ``timeout`` elapses
                so callers can fail them without waiting for the stuck thread.

        Returns:
            A tuple of ``(shutdown_complete, replay_items)``.
        """
        self.begin_shutdown()
        thread = self._thread

        thread.join(timeout=timeout)
        with self._lock:
            if not self._exited:
                self._late_replay_sink = on_late_replay
                if return_pending_on_timeout:
                    return False, self._pop_unsettled_locked()
                return False, []
            replay_items = sorted(self._requeue_items, key=lambda item: item[1])
            self._requeue_items = []
        return True, replay_items

    def _pop_unsettled_locked(self) -> list[WorkQueueItem]:
        """Return queued and currently-running items while holding ``self._lock``."""
        pending = list(self._requeue_items)
        self._requeue_items = []
        if self._active_item is not None:
            pending.append(self._active_item)
        pending.sort(key=lambda item: item[1])
        return pending

    def collect_unsettled_for_shutdown(self) -> list[WorkQueueItem]:
        """Collect any remaining queued or active items from a detached queue on final shutdown."""
        with self._lock:
            return self._pop_unsettled_locked()

    def _run_queue(self):
        try:
            while True:
                work: Optional[AsyncFuncWork] = None
                comm_id: int = -1
                event: Optional[torch.Event] = None
                with self._lock:
                    if self._shutting_down:
                        return
                    try:
                        work, comm_id, event = self._work_queue.get(block=False)
                    except Empty:
                        self._work_done = True
                        work = None
                    else:
                        if work is CollectiveWorkQueue._SHUTDOWN_SENTINEL:
                            return
                        if work.done():
                            work = None
                            continue
                        self._active_item = (work, comm_id, event)

                if work is None:
                    work, comm_id, event = self._work_queue.get()
                    if work is CollectiveWorkQueue._SHUTDOWN_SENTINEL:
                        return
                    with self._lock:
                        if work.done():
                            work = None
                            continue
                        if self._shutting_down:
                            self._requeue_items.append((work, comm_id, event))
                            return
                        self._active_item = (work, comm_id, event)

                try:
                    # Create CUDA stream if CUDA is initialized and not created yet
                    if (
                        self._worker is not None
                        and self._worker.has_accelerator
                        and Worker.torch_platform.is_initialized()
                        and self._accel_stream is None
                    ):
                        self._accel_stream = Worker.torch_platform.Stream()
                    if self._accel_stream is not None and isinstance(
                        self._stream_ctx, nullcontext
                    ):
                        self._stream_ctx = Worker.torch_platform.stream(
                            self._accel_stream
                        )

                    with self._stream_ctx:
                        if event is not None:
                            event.wait(self._accel_stream)
                        self._logger.debug(
                            f"Async {'send' if self._type == CollectiveWorkQueue.SEND else 'recv'} ID {comm_id} begins"
                        )
                        try:
                            work(None)
                        except AsyncWorkRetryInterrupted:
                            with self._lock:
                                if not work.done():
                                    self._requeue_items.append((work, comm_id, event))
                            self._logger.debug(
                                "Async %s ID %s interrupted for replay",
                                (
                                    "send"
                                    if self._type == CollectiveWorkQueue.SEND
                                    else "recv"
                                ),
                                comm_id,
                            )
                        self._logger.debug(
                            f"Async {'send' if self._type == CollectiveWorkQueue.SEND else 'recv'} ID {comm_id} done"
                        )
                finally:
                    with self._lock:
                        self._active_item = None
                    work = None  # The reference to work is released here to avoid potential memory leak
        finally:
            with self._lock:
                self._active_item = None
                self._exited = True
                self._work_done = True
                self._accel_stream = None
                self._stream_ctx = nullcontext()
                sink = self._late_replay_sink
                self._late_replay_sink = None
                late_items = (
                    sorted(self._requeue_items, key=lambda item: item[1])
                    if sink is not None
                    else []
                )
                if sink is not None:
                    self._requeue_items = []
            # Outside the lock: notify the sink even if late_items is empty so
            # any ordering barrier held on this detached queue releases cleanly.
            if sink is not None:
                sink(late_items)


class CollectiveGroup:
    """Collective group for constructing and performing collective operations."""

    ACCEL: str = Worker.torch_device_type
    CPU: str = "cpu"
    TENSOR: int = 0
    TENSOR_LIST: int = 1
    TENSOR_DICT: int = 2
    OBJECT: int = 3
    DATACLASS_WITH_TENSORS: int = 4
    POOL_SIZE: int = 1

    def __init__(
        self,
        group_info: Optional[CollectiveGroupInfo],
        collective: "Collective",
        group_name: str,
        worker_addresses: list[WorkerAddress],
        cur_worker_address: WorkerAddress,
    ):
        """Initialize the CollectiveGroup.

        Args:
            group_info (CollectiveGroupInfo): The collective group information.
            collective (Collective): The collective instance that owns this group.
            group_name (str): The name of the collective group.
            worker_addresses (List[WorkerAddress]): The addresses of the workers in the group.
            cur_worker_address (WorkerAddress): The address of the current worker.

        """
        self._group_info = group_info
        self._collective = collective
        self._group_name = group_name
        self._worker_addresses = worker_addresses
        self._cur_worker_address = cur_worker_address
        self._mc_group = None
        self._rank: int = -1
        self._peer_rank: int = -1
        self._worker = Worker.current_worker
        self._coll_manager = CollectiveManager.get_proxy()
        # The net emulation manager is only launched when cluster.net_emulation is
        # enabled. The driver advertises that through the env var, so that a manager
        # that is merely slow to register is waited for rather than mistaken for a
        # disabled one.
        from ..cluster import Cluster, ClusterEnvVar

        self._net_emu_manager = (
            NetEmulationManager.get_proxy()
            if Cluster.get_sys_env_var(ClusterEnvVar.NET_EMULATION, "0") == "1"
            else None
        )
        self._logger = logging.getLogger(cur_worker_address.get_name())
        self._reset_lock = threading.Lock()
        self._lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._state_trace_lock = threading.Lock()
        self._aborted_event = threading.Event()
        self._shut_down = False
        self._resetting_count = 0
        self._initialized_epoch: Optional[int] = None
        self._pending_reset_enqueues: dict[
            tuple[str, int], list[CollectiveWorkQueue.WorkQueueItem]
        ] = {}
        self._detached_work_queues: list[tuple[str, CollectiveWorkQueue]] = []
        self._blocking_detached_queues: dict[
            tuple[str, int], set[CollectiveWorkQueue]
        ] = {}
        # Lazily populated sub-groups for the hybrid broadcast path.
        # IPC sub-groups: one per (src_rank, same_device_dst_rank) pair.
        self._ipc_sub_groups: dict[tuple[int, int], "CollectiveGroup"] = {}
        # Broadcast sub-groups for different-device workers: keyed by src_rank.
        # Value is (sub_group, src_rank_within_sub_group).
        self._diff_dev_broadcast_sub_groups: dict[
            int, tuple["CollectiveGroup", int]
        ] = {}
        if self._group_info is not None:
            self._init_group()

        self._send_comm_id_iter = itertools.count()
        self._recv_comm_id_iter = itertools.count()
        self._broadcast_comm_id_iter = itertools.count()
        self._reset_work_queues()

    def _reset_work_queues(self) -> None:
        """Create fresh work queues after a failure reset."""
        self._send_work_queues = [
            CollectiveWorkQueue(CollectiveWorkQueue.SEND, self._logger, self._worker)
            for _ in range(CollectiveGroup.POOL_SIZE)
        ]
        self._recv_work_queues = [
            CollectiveWorkQueue(CollectiveWorkQueue.RECV, self._logger, self._worker)
            for _ in range(CollectiveGroup.POOL_SIZE)
        ]
        self.collective_work_queues = [
            CollectiveWorkQueue(
                CollectiveWorkQueue.BROADCAST, self._logger, self._worker
            )
            for _ in range(CollectiveGroup.POOL_SIZE)
        ]

        # The first exception of each direction, shared by every pool queue of
        # that direction: a send or recv that failed lost its place in the
        # stream, so later operations of that direction cannot run until reset.
        self._direction_failures: dict[str, Optional[Exception]] = {
            "send": None,
            "recv": None,
        }

    def _run_guarded(
        self,
        direction: str,
        func: Any,
        work: AsyncFuncWork,
        **kwargs,
    ) -> Optional[AsyncFuncWork]:
        """Run a direction's function, unless that direction already failed.

        The queue thread calls this through the work, and the synchronous path
        calls the work in the caller's thread, so both are refused here. A
        refused work never starts, and the first failure is chained to the
        error it raises.
        """
        failure = self._direction_failures[direction]
        if failure is not None:
            raise PeerCommunicationError(
                f"an earlier {direction} in collective group {self._group_name} "
                f"failed ({failure!r}); later {direction}s in this group are "
                f"not run"
            ) from failure
        return func(work, **kwargs)

    def _watch_work(
        self,
        work: AsyncFuncWork,
        direction: Optional[str],
        comm_id: int,
        *,
        is_async: bool = False,
    ) -> None:
        """Log this work's failure, and record it as its direction's failure.

        Registered with add_done_callback, so it runs when the work completes
        however it completes: on the queue thread for an async operation, in
        the caller's thread for a synchronous one. It reads the work's final
        outcome, so a work whose function returned another work reports the
        chain's failure. ``direction`` is None for broadcast work, which is
        logged but does not fail its group.
        """
        trace_dir = direction or "broadcast"

        def _record(future) -> None:
            from ..channel import StaleGenerationError
            from .multi_channel_pg import MCProcessGroupError

            try:
                future.wait()
            except Exception as exc:
                if is_async:
                    emit_scheduler_trace(
                        "wq_settle",
                        worker_addr=self._cur_worker_address.get_name(),
                        pg_name=self._group_name,
                        direction=trace_dir,
                        comm_id=comm_id,
                        status="failed",
                    )
                if direction is None:
                    self._logger.error(
                        f"collective broadcast {comm_id} failed in group "
                        f"{self._group_name}: {exc!r}"
                    )
                    return
                if isinstance(exc, (MCProcessGroupError, StaleGenerationError)):
                    # Recoverable transport errors and per-item stale-generation
                    # fences do not poison the collective direction for newer peers.
                    return
                if isinstance(exc, PeerCommunicationError):
                    # This work was refused because the direction had already
                    # failed, and that first failure was logged already.
                    self._logger.debug(
                        f"collective {direction} {comm_id} not run in group "
                        f"{self._group_name}: {exc!r}"
                    )
                    return
                self._logger.error(
                    f"collective {direction} {comm_id} failed in group "
                    f"{self._group_name}: {exc!r}"
                )
                if self._direction_failures[direction] is None:
                    self._direction_failures[direction] = exc
            else:
                if is_async:
                    emit_scheduler_trace(
                        "wq_settle",
                        worker_addr=self._cur_worker_address.get_name(),
                        pg_name=self._group_name,
                        direction=trace_dir,
                        comm_id=comm_id,
                        status="ok",
                    )

        work.add_done_callback(_record)

    def _enqueue_async_work(
        self,
        queue_attr: str,
        direction: str,
        work: AsyncFuncWork,
        comm_id: int,
        event: Optional[torch.Event],
    ) -> None:
        """Enqueue async work safely across concurrent ``reset_on_failure`` swaps."""
        from .multi_channel_pg import MCProcessGroupError

        index = comm_id % CollectiveGroup.POOL_SIZE
        shut_down = False
        with self._queue_lock:
            queues = getattr(self, queue_attr)
            if self._shut_down or not queues:
                shut_down = True
            else:
                emit_scheduler_trace(
                    "wq_enqueue",
                    worker_addr=self._cur_worker_address.get_name(),
                    pg_name=self._group_name,
                    direction=direction,
                    comm_id=comm_id,
                )
                if self._blocking_detached_queues.get(
                    (queue_attr, index)
                ) or not queues[index].enqueue(work, comm_id, event):
                    self._pending_reset_enqueues.setdefault(
                        (queue_attr, index), []
                    ).append((work, comm_id, event))
        if shut_down and not work.done():
            work._fail_done(
                MCProcessGroupError(
                    f"Collective group {self._group_name} was shut down before "
                    f"async {direction} {comm_id} could run."
                )
            )

    def _wait_for_sync_queue_idle(
        self, queue_attr: str, direction: str, comm_id: int
    ) -> None:
        """Wait for prior async work on the matching queue slot before running sync work."""
        from .multi_channel_pg import MCProcessGroupError

        index = comm_id % CollectiveGroup.POOL_SIZE
        slot = (queue_attr, index)
        while True:
            with self._queue_lock:
                queues = getattr(self, queue_attr)
                if self._shut_down or not queues:
                    raise MCProcessGroupError(
                        f"Collective group {self._group_name} was shut down before "
                        f"sync {direction} {comm_id} could run."
                    )
                blocked = bool(self._blocking_detached_queues.get(slot))
                work_queue = queues[index]
            if blocked:
                time.sleep(0.001)
                continue
            while not work_queue.done:
                if self._shut_down:
                    raise MCProcessGroupError(
                        f"Collective group {self._group_name} was shut down before "
                        f"sync {direction} {comm_id} could run."
                    )
                continue
            with self._queue_lock:
                queues = getattr(self, queue_attr)
                if self._shut_down or not queues:
                    raise MCProcessGroupError(
                        f"Collective group {self._group_name} was shut down before "
                        f"sync {direction} {comm_id} could run."
                    )
                if (
                    not self._blocking_detached_queues.get(slot)
                    and queues[index] is work_queue
                    and work_queue.done
                ):
                    return

    def _late_replay_handler(
        self,
        queue_attr: str,
        index: int,
        direction: str,
        source_queue: Optional[CollectiveWorkQueue] = None,
    ) -> Callable[[list[CollectiveWorkQueue.WorkQueueItem]], None]:
        """Build the sink that replays one queue's late work after a reset.

        The queue is replaced while its thread is still inside a collective, so
        replacement submissions on the same slot are held until ``source_queue``
        exits and returns its earlier work, preserving FIFO ``comm_id`` order.
        """

        def replay(items: list[CollectiveWorkQueue.WorkQueueItem]) -> None:
            from .multi_channel_pg import MCProcessGroupError

            sorted_items = [
                item
                for item in sorted(items, key=lambda item: item[1])
                if not item[0].done()
            ]
            failed_items: list[CollectiveWorkQueue.WorkQueueItem] = []
            requeued_ids: list[int] = []
            slot = (queue_attr, index)
            with self._queue_lock:
                if source_queue is not None:
                    blockers = self._blocking_detached_queues.get(slot)
                    if blockers is not None:
                        blockers.discard(source_queue)
                        if not blockers:
                            self._blocking_detached_queues.pop(slot, None)
                live_items = [item for item in sorted_items if not item[0].done()]
                if live_items:
                    self._pending_reset_enqueues.setdefault(slot, []).extend(live_items)
                queues = getattr(self, queue_attr)
                if self._shut_down or not queues:
                    failed_items = [
                        item
                        for item in self._pending_reset_enqueues.pop(slot, [])
                        if not item[0].done()
                    ]
                elif not self._blocking_detached_queues.get(slot):
                    pending = self._pending_reset_enqueues.pop(slot, [])
                    merged = [
                        item
                        for item in sorted(pending, key=lambda item: item[1])
                        if not item[0].done()
                    ]
                    if merged:
                        work_queue = queues[index]
                        requeued_ids = [comm_id for _, comm_id, _ in merged]
                        # Emit wq_requeue inside _queue_lock BEFORE enqueueing so the
                        # replacement queue thread cannot run and emit wq_settle first (CO-1).
                        emit_scheduler_trace(
                            "wq_requeue",
                            worker_addr=self._cur_worker_address.get_name(),
                            pg_name=self._group_name,
                            direction=direction,
                            comm_ids=requeued_ids,
                        )
                        for work, comm_id, event in merged:
                            if not work_queue.enqueue(work, comm_id, event):
                                self._pending_reset_enqueues.setdefault(
                                    slot, []
                                ).append((work, comm_id, event))
            if requeued_ids:
                self._logger.warning(
                    f"Replayed {len(requeued_ids)} work item(s) onto {queue_attr}[{index}] of "
                    f"group {self._group_name} after its thread left a stale collective"
                )
            for work, comm_id, _ in failed_items:
                if not work.done():
                    work._fail_done(
                        MCProcessGroupError(
                            f"Collective group {self._group_name} was shut down "
                            f"before late async {direction} {comm_id} could replay."
                        )
                    )

        return replay

    def _requeue_saved_work(
        self,
        queue_attr: str,
        direction: str,
        work_queues: list[CollectiveWorkQueue],
        replay_batches: list[list[CollectiveWorkQueue.WorkQueueItem]],
    ) -> None:
        """Replay drained and concurrently enqueued work items in ``comm_id`` order."""
        for index, (work_queue, replay_items) in enumerate(
            zip(work_queues, replay_batches, strict=True)
        ):
            slot = (queue_attr, index)
            pending_items = self._pending_reset_enqueues.pop(slot, [])
            merged = [
                item
                for item in sorted(
                    replay_items + pending_items, key=lambda item: item[1]
                )
                if not item[0].done()
            ]
            if not merged:
                continue
            if self._blocking_detached_queues.get(slot):
                self._pending_reset_enqueues[slot] = merged
                continue
            emit_scheduler_trace(
                "wq_requeue",
                worker_addr=self._cur_worker_address.get_name(),
                pg_name=self._group_name,
                direction=direction,
                comm_ids=[cid for _, cid, _ in merged],
            )
            for work, comm_id, event in merged:
                work_queue.enqueue(work, comm_id, event)

    def _async_retry_kwargs(
        self,
        action: str,
        async_op: bool,
        options: Optional[CollectiveGroupOptions] = None,
    ) -> dict[str, Any]:
        """Build retry settings for queue-backed async collective work."""
        from .multi_channel_pg import MCProcessGroupError

        if not async_op:
            return {}
        worker = self._worker
        group_name = self._group_name
        worker_addresses = self._worker_addresses
        retry_on_peer_death = bool(options is not None and options.retry_on_peer_death)

        def _self_dispatch_on_retry(_error: Exception, _retry_count: int) -> None:
            if worker is None:
                return
            self_dispatch = getattr(worker, "_self_dispatch_dead_peer_check", None)
            if self_dispatch is None:
                return
            self_dispatch(group_name)

        def _should_retry_collective(_error: Exception) -> bool:
            if retry_on_peer_death or worker is None:
                return True
            if worker._has_non_recoverable_dead_peer(worker_addresses):
                _self_dispatch_on_retry(_error, 1)
                return False
            return True

        return {
            "should_retry": _should_retry_collective,
            "retry_msg": (f"Collective {action} failed in group {self._group_name}"),
            "retry_exception": MCProcessGroupError,
            "retry_time": 0.01,
            "retry_warn_interval": Cluster.COLLECTIVE_RETRY_WARN_INTERVAL_S,
            "on_retry": _self_dispatch_on_retry,
        }

    def _get_global_accelerator_id(self, device: torch.device | int) -> str:
        """Return the worker placement's global accelerator id for UUID-less platforms."""
        if isinstance(device, torch.device):
            device_idx = device.index
        else:
            device_idx = int(device)

        if device_idx is None:
            device_idx = Worker.torch_platform.current_device()

        global_accelerator_ids = getattr(self._worker, "global_accelerator_ids", [])
        if 0 <= int(device_idx) < len(global_accelerator_ids):
            return str(global_accelerator_ids[int(device_idx)])
        return str(device_idx)

    def _get_accelerator_device_identity(self, device: torch.device | int) -> str:
        """Return a stable identity for comparing accelerator devices across workers."""
        properties = Worker.torch_platform.get_device_properties(device)
        device_uuid = getattr(properties, "uuid", None)
        if device_uuid is not None:
            return str(device_uuid)
        return self._get_global_accelerator_id(device)

    def send(
        self,
        object: torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor] | Any,
        async_op: bool = False,
        options: Optional[CollectiveGroupOptions] = None,
        piggyback_payload: Optional[Any] = None,
    ) -> Optional[AsyncFuncWork]:
        """Implement the Worker's send method.

        The real communication implementation is in the _atomic_send below.

        This function calls _atomic_send in a way so that it can be chained with previous send operations in the same channel.
        Otherwise, async send operations in the same channel may become out-of-order and mismatch with recv.
        """
        # Only iter the channel here and pass the channel id along the way.
        # Because the _atomic_send and all the send in the way may be called asynchronously while the channel_id in the class may be different.
        send_comm_id = next(self._send_comm_id_iter)
        object_type, tensor_data = self._get_object_info(object)

        # Create AsyncFuncWork for the send operation
        send_work = AsyncFuncWork(
            partial(self._run_guarded, "send", self._atomic_send),
            object=object,
            comm_id=send_comm_id,
            object_type=object_type,
            tensor_data=tensor_data,
            options=options,
            piggyback_payload=piggyback_payload,
            pass_self=True,
            **self._async_retry_kwargs("send", async_op, options),
        )
        self._watch_work(send_work, "send", send_comm_id, is_async=async_op)

        # Capture CUDA event of the main stream if sending accelerator tensors
        if tensor_data.has_accel_tensor:
            send_event = Worker.torch_platform.Event()
            send_event.record()
        else:
            send_event = None

        # Put the send work into queue if the work is async
        # Otherwise, wait for all enqueued works to finish and call the send work synchronously
        if async_op:
            self._enqueue_async_work(
                "_send_work_queues", "send", send_work, send_comm_id, send_event
            )
            return send_work
        else:
            self._wait_for_sync_queue_idle("_send_work_queues", "send", send_comm_id)
            send_work(None)
            self._logger.debug(f"Sync send ID {send_comm_id} done")
            return send_work.wait()

    def _atomic_send(
        self,
        work: AsyncFuncWork,
        object: torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor] | Any,
        comm_id: int,
        object_type: str,
        tensor_data: TensorData,
        options: Optional[CollectiveGroupOptions] = None,
        piggyback_payload: Optional[Any] = None,
    ) -> Optional[AsyncFuncWork]:
        """Send an object to a specific address in the collective group in an out-of-place manner.

        It runs in an atomic way, i.e., communications of two calls of _atomic_send are guaranteed to be in the same ordered as the send API is called.
        """
        self._init_process_group(options=options)
        raw_tensor_data = tensor_data
        tensor_data, payload_buffers = self._compress_tensor_data(tensor_data)
        try:
            if tensor_data.compression is None:
                self._wait_for_net_emulation(object, piggyback_payload)
            elif self._net_emu_manager is not None:
                payload_size = self._estimate_payload_size((object, piggyback_payload))
                payload_size -= sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in raw_tensor_data.cpu_tensors
                )
                payload_size += sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in tensor_data.cpu_tensors
                )
                payload_size += self._estimate_payload_size((tensor_data.compression,))
                self._wait_for_net_emulation(size_bytes=payload_size)

            # First send object type to the destination worker
            object_type_tensor = torch.tensor(
                object_type, dtype=torch.int, device="cpu"
            )
            self._send(object_type_tensor, CollectiveGroup.CPU, comm_id)
            self._logger.debug(
                f"Sending object type {object_type} from {self._cur_worker_address.get_name()} in group {self._group_name}"
            )

            if object_type == CollectiveGroup.TENSOR:
                # Out-of-place tensor send/recv is done via tensor list send/recv with a list of one tensor
                return self._send_tensor_list(
                    [object],
                    comm_id,
                    piggyback_payload=piggyback_payload,
                    tensor_data=tensor_data,
                    work=work,
                )
            elif object_type == CollectiveGroup.TENSOR_LIST:
                return self._send_tensor_list(
                    object,
                    comm_id,
                    piggyback_payload=piggyback_payload,
                    tensor_data=tensor_data,
                    work=work,
                )
            elif object_type == CollectiveGroup.TENSOR_DICT:
                return self._send_tensor_dict(
                    object,
                    comm_id,
                    tensor_data,
                    piggyback_payload=piggyback_payload,
                    work=work,
                )
            elif object_type == CollectiveGroup.DATACLASS_WITH_TENSORS:
                return self._send_tensor_dataclass(
                    object,
                    comm_id,
                    tensor_data=tensor_data,
                    piggyback_payload=piggyback_payload,
                    work=work,
                )
            elif object_type == CollectiveGroup.OBJECT:
                return self._send_object(
                    object, comm_id, piggyback_payload=piggyback_payload, work=work
                )
            else:
                raise ValueError(f"Unsupported object type: {object_type}")
        finally:
            for buffer in payload_buffers:
                buffer.release()

    def recv(
        self,
        async_op: bool = False,
        options: Optional[CollectiveGroupOptions] = None,
    ) -> (
        AsyncFuncWork
        | torch.Tensor
        | list[torch.Tensor]
        | dict[str, torch.Tensor]
        | Any
    ):
        """Implement Worker's recv method.

        Similar as the send method above, it ensures the correct ordering of multiple communications of two recv calls.
        """
        recv_comm_id = next(self._recv_comm_id_iter)

        if self._worker.has_accelerator and Worker.torch_platform.is_initialized():
            current_device = Worker.torch_platform.current_device()
        else:
            current_device = None

        recv_work = AsyncFuncWork(
            partial(self._run_guarded, "recv", self._atomic_recv),
            comm_id=recv_comm_id,
            current_device=current_device,
            options=options,
            pass_self=True,
            **self._async_retry_kwargs("recv", async_op, options),
        )
        self._watch_work(recv_work, "recv", recv_comm_id, is_async=async_op)

        if self._worker.has_accelerator and Worker.torch_platform.is_initialized():
            recv_event = Worker.torch_platform.Event()
            recv_event.record()
        else:
            recv_event = None

        if async_op:
            self._enqueue_async_work(
                "_recv_work_queues", "recv", recv_work, recv_comm_id, recv_event
            )
            return recv_work
        else:
            self._wait_for_sync_queue_idle("_recv_work_queues", "recv", recv_comm_id)
            recv_work(None)
            self._logger.debug(f"Sync recv ID {recv_comm_id} done")
            return recv_work.wait()

    def _atomic_recv(
        self,
        work: AsyncFuncWork,
        comm_id: int,
        current_device: Optional[int],
        options: Optional[CollectiveGroupOptions] = None,
    ) -> (
        AsyncFuncWork
        | torch.Tensor
        | list[torch.Tensor]
        | dict[str, torch.Tensor]
        | Any
    ):
        """Atomic recv implementation."""
        if current_device is not None:
            Worker.torch_platform.set_device(current_device)

        self._init_process_group(options=options)

        # First recv object type
        object_type_tensor = torch.empty(1, dtype=torch.int, device="cpu")
        self._recv(object_type_tensor, CollectiveGroup.CPU, comm_id)

        object_type = object_type_tensor.item()
        self._logger.debug(
            f"Receiving object type {object_type} from Rank {self._peer_rank} in group {self._group_name}"
        )
        if object_type == CollectiveGroup.TENSOR:
            tensor, pb_data = self._recv_tensor_list(comm_id, work=work)
            assert len(tensor) == 1, (
                f"Expected to receive one tensor but got {len(tensor)} tensors from Rank {self._peer_rank} in group {self._group_name}"
            )
            data = tensor[0]
        elif object_type == CollectiveGroup.TENSOR_LIST:
            data, pb_data = self._recv_tensor_list(comm_id, work=work)
        elif object_type == CollectiveGroup.TENSOR_DICT:
            data, pb_data = self._recv_tensor_dict(comm_id, work=work)
        elif object_type == CollectiveGroup.DATACLASS_WITH_TENSORS:
            data, pb_data = self._recv_tensor_dataclass(comm_id, work=work)
        elif object_type == CollectiveGroup.OBJECT:
            data, pb_data = self._recv_object(comm_id, work=work)
        else:
            raise ValueError(f"Unsupported object type: {object_type}")
        if pb_data is not None:
            return data, pb_data
        else:
            return data

    def send_tensor(
        self,
        tensor: torch.Tensor,
        async_op: bool = False,
        options: Optional[CollectiveGroupOptions] = None,
    ) -> Optional[AsyncFuncWork]:
        """Implement the Worker's send_tensor method.

        It's also a wrapper of _atomic_send_tensor to ensure the correct ordering of multiple send_tensor calls in the same channel.
        """
        send_comm_id = next(self._send_comm_id_iter)
        object_type, tensor_data = self._get_object_info(tensor)

        send_work = AsyncFuncWork(
            partial(self._run_guarded, "send", self._atomic_send_tensor),
            tensor=tensor,
            comm_id=send_comm_id,
            object_type=object_type,
            tensor_data=tensor_data,
            options=options,
            pass_self=True,
            **self._async_retry_kwargs("send_tensor", async_op, options),
        )
        self._watch_work(send_work, "send", send_comm_id, is_async=async_op)

        if tensor_data.has_accel_tensor:
            send_event = Worker.torch_platform.Event()
            send_event.record()
        else:
            send_event = None

        if async_op:
            self._enqueue_async_work(
                "_send_work_queues", "send", send_work, send_comm_id, send_event
            )
            return send_work
        else:
            self._wait_for_sync_queue_idle(
                "_send_work_queues", "send_tensor", send_comm_id
            )
            send_work(None)
            self._logger.debug(f"Sync send_tensor ID {send_comm_id} done")
            return send_work.wait()

    def _atomic_send_tensor(
        self,
        work: AsyncFuncWork,
        tensor: torch.Tensor,
        comm_id: int,
        object_type: str,
        tensor_data: TensorData,
        options: Optional[CollectiveGroupOptions] = None,
    ) -> None:
        """Atomic send_tensor implementation."""
        assert object_type == CollectiveGroup.TENSOR, (
            "The object must be a torch.Tensor when using send_tensor"
        )
        if not tensor.is_contiguous():
            raise ValueError(
                "All tensors must be contiguous when using P2P communication. Otherwise the recv side might recv wrong tensor data. Consider using .contiguous() to make the tensors contiguous."
            )

        self._init_process_group(options=options)
        self._wait_for_net_emulation(tensor)
        self._logger.debug(
            f"Sending tensor to Rank {self._peer_rank} in group {self._group_name}"
        )

        device = (
            CollectiveGroup.ACCEL
            if tensor_data.has_accel_tensor
            else CollectiveGroup.CPU
        )
        used_accel_ccl = False
        with self._track_payload_time(work=work):
            # Handle CUDA tensor sending with IPC if the peer worker is on the same device
            if tensor_data.has_accel_tensor:
                check_cuda_device_result = self._check_same_device_with_peer()
                if check_cuda_device_result == 0:
                    result = self._send_single_tensor_to_uncertain_peer(tensor, comm_id)
                    used_accel_ccl = True
                elif check_cuda_device_result == 1:
                    return self._send_single_tensor_via_ipc(tensor, comm_id)
                else:
                    result = self._send(tensor, device=device, comm_id=comm_id)
                    used_accel_ccl = True
            else:
                result = self._send(tensor, device=device, comm_id=comm_id)
        if used_accel_ccl:
            self._sync_and_check_abort(tensor.device)
        return result

    def recv_tensor(
        self,
        tensor: torch.Tensor,
        async_op: bool = False,
        options: Optional[CollectiveGroupOptions] = None,
    ) -> Optional[AsyncFuncWork]:
        """Implement Worker's recv_tensor method.

        It's also a wrapper of _atomic_recv_tensor to ensure the correct ordering of multiple recv_tensor calls in the same channel.
        """
        recv_comm_id = next(self._recv_comm_id_iter)

        recv_work = AsyncFuncWork(
            partial(self._run_guarded, "recv", self._atomic_recv_tensor),
            tensor=tensor,
            comm_id=recv_comm_id,
            options=options,
            pass_self=True,
            **self._async_retry_kwargs("recv_tensor", async_op, options),
        )
        self._watch_work(recv_work, "recv", recv_comm_id, is_async=async_op)

        if self._worker.has_accelerator and Worker.torch_platform.is_initialized():
            recv_event = Worker.torch_platform.Event()
            recv_event.record()
        else:
            recv_event = None

        if async_op:
            self._enqueue_async_work(
                "_recv_work_queues", "recv", recv_work, recv_comm_id, recv_event
            )
            return recv_work
        else:
            self._wait_for_sync_queue_idle(
                "_recv_work_queues", "recv_tensor", recv_comm_id
            )
            recv_work(None)
            self._logger.debug(f"Sync recv_tensor ID {recv_comm_id} done")
            return recv_work.wait()

    def broadcast(
        self,
        object: torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor] | Any,
        src_addr: WorkerAddress,
        async_op: bool = False,
        options: Optional[CollectiveGroupOptions] = None,
    ) -> (
        AsyncFuncWork
        | torch.Tensor
        | list[torch.Tensor]
        | dict[str, torch.Tensor]
        | Any
    ):
        """Broadcast an object to all workers in the collective group.

        The source rank is inferred as the first worker in the group. The source
        rank should provide the object, and all other ranks should pass None.
        """
        broadcast_comm_id = next(self._broadcast_comm_id_iter)
        if self._worker.has_accelerator and Worker.torch_platform.is_initialized():
            current_device = Worker.torch_platform.current_device()
        else:
            current_device = None
        broadcast_work = AsyncFuncWork(
            self._atomic_broadcast,
            object=object,
            src_addr=src_addr,
            comm_id=broadcast_comm_id,
            current_device=current_device,
            options=options,
            pass_self=True,
            **self._async_retry_kwargs("broadcast", async_op, options),
        )
        self._watch_work(broadcast_work, None, broadcast_comm_id, is_async=async_op)

        if self._worker.has_accelerator and Worker.torch_platform.is_initialized():
            broadcast_event = Worker.torch_platform.Event()
            broadcast_event.record()
        else:
            broadcast_event = None

        if async_op:
            self._enqueue_async_work(
                "collective_work_queues",
                "broadcast",
                broadcast_work,
                broadcast_comm_id,
                broadcast_event,
            )
            return broadcast_work
        else:
            self._wait_for_sync_queue_idle(
                "collective_work_queues", "broadcast", broadcast_comm_id
            )
            broadcast_work(None)
            self._logger.debug(f"Sync broadcast ID {broadcast_comm_id} done")
            return broadcast_work.wait()

    def _atomic_broadcast(
        self,
        work: AsyncFuncWork,
        object: torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor] | Any,
        src_addr: WorkerAddress,
        comm_id: int,
        current_device: Optional[int],
        options: Optional[CollectiveGroupOptions] = None,
    ) -> torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor] | Any:
        if current_device is not None:
            Worker.torch_platform.set_device(current_device)

        self._init_process_group(options=options)
        src_rank = self._worker_addresses.index(src_addr)
        self._wait_for_net_emulation_broadcast(src_rank, object)

        object_type_tensor = torch.empty(1, dtype=torch.int, device="cpu")
        if self._rank == src_rank:
            object_type, _ = self._get_object_info(object)
            object_type_tensor.fill_(object_type)

        self._broadcast(
            object_type_tensor,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            src_rank=src_rank,
        )
        object_type = object_type_tensor.item()

        if object_type == CollectiveGroup.TENSOR:
            tensor_list = [object] if self._rank == src_rank else None
            return self._broadcast_tensor_list(
                tensor_list,
                comm_id=comm_id,
                src_rank=src_rank,
                options=options,
                work=work,
            )[0]
        elif object_type == CollectiveGroup.TENSOR_LIST:
            tensor_list = object if self._rank == src_rank else None
            return self._broadcast_tensor_list(
                tensor_list,
                comm_id=comm_id,
                src_rank=src_rank,
                options=options,
                work=work,
            )
        elif object_type == CollectiveGroup.TENSOR_DICT:
            tensor_dict = object if self._rank == src_rank else None
            return self._broadcast_tensor_dict(
                tensor_dict,
                comm_id=comm_id,
                src_rank=src_rank,
                options=options,
                work=work,
            )
        elif object_type == CollectiveGroup.DATACLASS_WITH_TENSORS:
            tensor_dataclass = object if self._rank == src_rank else None
            return self._broadcast_tensor_dataclass(
                tensor_dataclass,
                comm_id=comm_id,
                src_rank=src_rank,
                options=options,
                work=work,
            )
        elif object_type == CollectiveGroup.OBJECT:
            return self._broadcast_object(
                object, comm_id=comm_id, src_rank=src_rank, work=work
            )
        else:
            raise ValueError(f"Unsupported object type: {object_type}")

    def _broadcast_tensor_list(
        self,
        tensors: Optional[list[torch.Tensor]],
        comm_id: int,
        src_rank: int,
        options: Optional[CollectiveGroupOptions] = None,
        work: Optional[AsyncFuncWork] = None,
    ) -> list[torch.Tensor]:
        """Broadcast a list of tensors from src_rank to all ranks."""
        if self._rank == src_rank and tensors is None:
            raise ValueError("Source rank must provide tensors for broadcast.")
        metadata_size = torch.empty(1, dtype=torch.long, device="cpu")
        if self._rank == src_rank:
            cpu_tensor_mask = [tensor.device.type == "cpu" for tensor in tensors]
            tensor_shape_dtype = [(tensor.shape, tensor.dtype) for tensor in tensors]
            metadata = {
                "meta": tensor_shape_dtype,
                "cpu_tensor_mask": cpu_tensor_mask,
            }
            metadata_tensor, metadata_size = self._object_to_tensor(metadata, "cpu")
        self._broadcast(
            metadata_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            src_rank=src_rank,
        )
        metadata_tensor = (
            metadata_tensor
            if self._rank == src_rank
            else torch.empty(metadata_size.item(), dtype=torch.uint8, device="cpu")
        )
        self._broadcast(
            metadata_tensor,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            src_rank=src_rank,
        )
        metadata = self._tensor_to_object(metadata_tensor, metadata_size)

        tensor_shapes = metadata["meta"]
        cpu_tensor_mask = metadata["cpu_tensor_mask"]
        has_accel_tensor = any(not m for m in cpu_tensor_mask)

        if self._should_use_ring_broadcast(src_rank, options, has_accel_tensor):
            if self._rank == src_rank:
                ring_tensors = tensors
            else:
                ring_tensors = [
                    torch.empty(
                        shape,
                        dtype=dtype,
                        device=(
                            "cpu"
                            if is_cpu
                            else Worker.torch_platform.current_device()
                            if has_accel_tensor
                            else "cpu"
                        ),
                    )
                    for (shape, dtype), is_cpu in zip(tensor_shapes, cpu_tensor_mask)
                ]
            with self._track_payload_time(work=work):
                return self._ring_broadcast_tensor_list(
                    ring_tensors,
                    comm_id=comm_id,
                    src_rank=src_rank,
                    tensor_shapes=tensor_shapes,
                    cpu_tensor_mask=cpu_tensor_mask,
                    options=options,
                )

        # CPU-only payload, no ring: fan out async ``_send`` from src to every
        # receiver in parallel over per-receiver pair sub-groups. Receivers
        # issue sequential ``_recv`` on their own pair sub-group. For Gloo
        # this is typically faster than a full-group collective broadcast.
        if not has_accel_tensor:
            if self._rank == src_rank:
                broadcast_tensors = tensors
            else:
                broadcast_tensors = [
                    torch.empty(shape, dtype=dtype, device="cpu")
                    for (shape, dtype) in tensor_shapes
                ]
            num_workers = len(self._get_ready_group_info().workers)
            receivers = [i for i in range(num_workers) if i != src_rank]
            with self._track_payload_time(work=work):
                if self._rank == src_rank:
                    pending: list = []
                    for r in receivers:
                        pg = self._get_or_create_ipc_sub_group(src_rank, r)
                        pg._init_process_group(options=options)
                        for tensor in broadcast_tensors:
                            handle = pg._send(
                                tensor,
                                device=CollectiveGroup.CPU,
                                comm_id=next(pg._send_comm_id_iter),
                                async_op=True,
                            )
                            if handle is not None:
                                pending.append(handle)
                    for h in pending:
                        h.wait()
                elif self._rank in receivers:
                    pg = self._get_or_create_ipc_sub_group(src_rank, self._rank)
                    pg._init_process_group(options=options)
                    for tensor in broadcast_tensors:
                        pg._recv(
                            tensor,
                            device=CollectiveGroup.CPU,
                            comm_id=next(pg._recv_comm_id_iter),
                        )
            return broadcast_tensors

        if has_accel_tensor:
            definitely_same_ranks, uncertain_ranks, diff_dev_ranks = (
                self._classify_broadcast_ranks(src_rank)
            )
            # Different-device receivers may still share an accelerator with each
            # other (just not with src). NCCL rejects a collective with two ranks
            # on one accelerator, so group them by device: only one representative
            # per distinct device joins the accelerator collective with src, then
            # re-broadcasts to its same-device peers via CUDA IPC.
            diff_dev_groups = self._group_ranks_by_device(diff_dev_ranks)
            diff_dev_repr_ranks = [group[0] for group in diff_dev_groups]
            diff_dev_ipc_recv_ranks = [
                rank for group in diff_dev_groups for rank in group[1:]
            ]
        else:
            definitely_same_ranks, uncertain_ranks, diff_dev_ranks = [], [], []
            diff_dev_groups = []
            diff_dev_repr_ranks = []
            diff_dev_ipc_recv_ranks = []

        # Non-src ranks that will receive accel tensors via the IPC hybrid path
        # (definitely-same-device, uncertain, or a different-device non-representative
        # peer) get freshly-allocated tensors back from the recv functions and
        # overwrite their slots in `broadcast_tensors`. Preallocating accel buffers
        # for those slots here would just churn device memory on large weight syncs,
        # so defer the allocation. CPU slots are still preallocated since the CPU
        # broadcast at the end of this function receives into them in-place.
        skip_accel_prealloc = self._rank != src_rank and (
            self._rank in definitely_same_ranks
            or self._rank in uncertain_ranks
            or self._rank in diff_dev_ipc_recv_ranks
        )

        if self._rank == src_rank:
            broadcast_tensors = tensors
        else:
            broadcast_tensors = [
                None
                if (not is_cpu and skip_accel_prealloc)
                else torch.empty(
                    shape,
                    dtype=dtype,
                    device=(
                        "cpu"
                        if is_cpu
                        else Worker.torch_platform.current_device()
                        if has_accel_tensor
                        else "cpu"
                    ),
                )
                for (shape, dtype), is_cpu in zip(tensor_shapes, cpu_tensor_mask)
            ]

        direct_accel_devices: list[torch.device] = []
        sub_grp_to_sync: Optional[tuple["CollectiveGroup", list[torch.device]]] = None
        with self._track_payload_time(work=work):
            if (
                not definitely_same_ranks
                and not uncertain_ranks
                and not diff_dev_ipc_recv_ranks
            ):
                # Every receiver sits on a distinct accelerator from src and from
                # each other: a straightforward full-group collective is safe.
                for idx, tensor in enumerate(broadcast_tensors):
                    self._broadcast(
                        tensor,
                        device=CollectiveGroup.CPU
                        if cpu_tensor_mask[idx]
                        else CollectiveGroup.ACCEL,
                        comm_id=comm_id,
                        src_rank=src_rank,
                    )
                    if not cpu_tensor_mask[idx]:
                        direct_accel_devices.append(tensor.device)
            else:
                # Hybrid path:
                #   - definitely-same-device workers: P2P IPC from src
                #   - uncertain workers (overlapping multi-device sets): exchange current device
                #     at runtime, then IPC or accelerator P2P send/recv per pair
                #   - different-device workers: one representative per distinct accelerator joins
                #     an accelerator collective with src; that representative then re-broadcasts
                #     to the remaining same-device receivers via CUDA IPC. This guarantees the
                #     collective never contains two ranks on the same accelerator.
                accel_tensors = [
                    t
                    for t, is_cpu in zip(broadcast_tensors, cpu_tensor_mask)
                    if not is_cpu
                ]
                accel_tensor_shapes = [
                    (shape, dtype)
                    for (shape, dtype), is_cpu in zip(tensor_shapes, cpu_tensor_mask)
                    if not is_cpu
                ]

                if self._rank == src_rank:
                    # P2P IPC send to each definitely-same-device receiver.
                    for dst in definitely_same_ranks:
                        ipc_grp = self._get_or_create_ipc_sub_group(src_rank, dst)
                        ipc_grp._init_process_group(options=options)
                        ipc_grp._send_tensor_list_via_ipc(
                            accel_tensors, next(ipc_grp._send_comm_id_iter)
                        )
                    # Uncertain receivers: exchange current device then route per pair.
                    for dst in uncertain_ranks:
                        ipc_grp = self._get_or_create_ipc_sub_group(src_rank, dst)
                        ipc_grp._init_process_group(options=options)
                        ipc_grp._send_tensor_list_to_uncertain_peer(
                            accel_tensors, next(ipc_grp._send_comm_id_iter)
                        )
                        if accel_tensors:
                            ipc_grp._sync_devices_and_check_abort(
                                t.device for t in accel_tensors
                            )
                    # Collective broadcast to one representative per distinct device.
                    if diff_dev_repr_ranks:
                        sub_grp, sub_src = (
                            self._get_or_create_diff_dev_broadcast_sub_group(
                                src_rank, diff_dev_repr_ranks
                            )
                        )
                        sub_grp._init_process_group(options=options)
                        sub_comm_id = next(sub_grp._broadcast_comm_id_iter)
                        for tensor in accel_tensors:
                            sub_grp._broadcast(
                                tensor, CollectiveGroup.ACCEL, sub_comm_id, sub_src
                            )
                        if accel_tensors:
                            sub_grp_to_sync = (
                                sub_grp,
                                [t.device for t in accel_tensors],
                            )
                elif self._rank in definitely_same_ranks:
                    # P2P IPC receive from source; replace pre-allocated slots.
                    ipc_grp = self._get_or_create_ipc_sub_group(src_rank, self._rank)
                    ipc_grp._init_process_group(options=options)
                    received = ipc_grp._recv_tensor_list_via_ipc(
                        next(ipc_grp._recv_comm_id_iter)
                    )
                    accel_iter = iter(received)
                    for i, is_cpu in enumerate(cpu_tensor_mask):
                        if not is_cpu:
                            broadcast_tensors[i] = next(accel_iter)
                elif self._rank in uncertain_ranks:
                    # Exchange current device with source, then receive via IPC or accelerator P2P.
                    ipc_grp = self._get_or_create_ipc_sub_group(src_rank, self._rank)
                    ipc_grp._init_process_group(options=options)
                    received = ipc_grp._recv_tensor_list_to_uncertain_peer(
                        accel_tensor_shapes, next(ipc_grp._recv_comm_id_iter)
                    )
                    if received:
                        ipc_grp._sync_devices_and_check_abort(
                            t.device for t in received
                        )
                    accel_iter = iter(received)
                    for i, is_cpu in enumerate(cpu_tensor_mask):
                        if not is_cpu:
                            broadcast_tensors[i] = next(accel_iter)
                elif self._rank in diff_dev_repr_ranks:
                    # Different-device representative: receive via the collective
                    # sub-group, then re-broadcast to same-device peers via IPC.
                    sub_grp, sub_src = self._get_or_create_diff_dev_broadcast_sub_group(
                        src_rank, diff_dev_repr_ranks
                    )
                    sub_grp._init_process_group(options=options)
                    sub_comm_id = next(sub_grp._broadcast_comm_id_iter)
                    for tensor in accel_tensors:
                        sub_grp._broadcast(
                            tensor, CollectiveGroup.ACCEL, sub_comm_id, sub_src
                        )
                    # The accelerator collective only enqueues the broadcast on the
                    # stream; force completion before exposing the tensors over IPC
                    # so same-device peers don't read stale memory.
                    same_device_peers = next(
                        group[1:] for group in diff_dev_groups if group[0] == self._rank
                    )
                    if same_device_peers:
                        if accel_tensors:
                            sub_grp._sync_devices_and_check_abort(
                                t.device for t in accel_tensors
                            )
                        else:
                            Worker.torch_platform.current_stream().synchronize()
                        for peer in same_device_peers:
                            ipc_grp = self._get_or_create_ipc_sub_group(
                                self._rank, peer
                            )
                            ipc_grp._init_process_group(options=options)
                            ipc_grp._send_tensor_list_via_ipc(
                                accel_tensors, next(ipc_grp._send_comm_id_iter)
                            )
                    elif accel_tensors:
                        sub_grp_to_sync = (sub_grp, [t.device for t in accel_tensors])
                else:
                    # Different-device non-representative: receive via IPC from this
                    # accelerator's representative (no collective involvement).
                    repr_rank = next(
                        group[0] for group in diff_dev_groups if self._rank in group
                    )
                    ipc_grp = self._get_or_create_ipc_sub_group(repr_rank, self._rank)
                    ipc_grp._init_process_group(options=options)
                    received = ipc_grp._recv_tensor_list_via_ipc(
                        next(ipc_grp._recv_comm_id_iter)
                    )
                    accel_iter = iter(received)
                    for i, is_cpu in enumerate(cpu_tensor_mask):
                        if not is_cpu:
                            broadcast_tensors[i] = next(accel_iter)

                # CPU tensors still go through the full-group CPU collective.
                for idx, tensor in enumerate(broadcast_tensors):
                    if cpu_tensor_mask[idx]:
                        self._broadcast(tensor, CollectiveGroup.CPU, comm_id, src_rank)

        if direct_accel_devices:
            self._sync_devices_and_check_abort(direct_accel_devices)
        if sub_grp_to_sync is not None:
            sub_grp_to_sync[0]._sync_devices_and_check_abort(sub_grp_to_sync[1])

        return broadcast_tensors

    def _broadcast_tensor_dict(
        self,
        tensor_dict: Optional[dict[str, torch.Tensor]],
        comm_id: int,
        src_rank: int,
        options: Optional[CollectiveGroupOptions] = None,
        work: Optional[AsyncFuncWork] = None,
    ) -> dict[str, torch.Tensor]:
        """Broadcast a dictionary of tensors from src_rank to all ranks."""
        keys = list(tensor_dict.keys()) if self._rank == src_rank else None
        keys = self._broadcast_object(keys, comm_id=comm_id, src_rank=src_rank)
        values = list(tensor_dict.values()) if self._rank == src_rank else None
        values = self._broadcast_tensor_list(
            values,
            comm_id=comm_id,
            src_rank=src_rank,
            options=options,
            work=work,
        )
        if len(keys) != len(values):
            raise RuntimeError(
                f"Broadcast received {len(values)} values but {len(keys)} keys from Rank {src_rank} in group {self._group_name}"
            )
        return dict(zip(keys, values))

    def _broadcast_object(
        self,
        object: Any,
        comm_id: int,
        src_rank: int,
        work: Optional[AsyncFuncWork] = None,
    ) -> Any:
        """Broadcast a Python object from src_rank to all ranks."""
        object_size = torch.empty(1, dtype=torch.long, device="cpu")
        if self._rank == src_rank:
            object_tensor, object_size = self._object_to_tensor(object, "cpu")
        self._broadcast(
            object_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            src_rank=src_rank,
        )
        object_tensor = (
            object_tensor
            if self._rank == src_rank
            else torch.empty(object_size.item(), dtype=torch.uint8, device="cpu")
        )
        with self._track_payload_time(work=work):
            self._broadcast(
                object_tensor,
                device=CollectiveGroup.CPU,
                comm_id=comm_id,
                src_rank=src_rank,
            )
        if self._rank == src_rank:
            return object
        return self._tensor_to_object(object_tensor, object_size)

    def _atomic_recv_tensor(
        self,
        work: AsyncFuncWork,
        tensor: torch.Tensor,
        comm_id: int,
        options: Optional[CollectiveGroupOptions] = None,
    ) -> None:
        """Atomic recv_tensor implementation."""
        object_type, tensor_data = self._get_object_info(tensor)
        assert object_type == CollectiveGroup.TENSOR, (
            "The object must be a torch.Tensor"
        )

        self._init_process_group(options=options)
        self._logger.debug(
            f"Receiving tensor from Rank {self._peer_rank} in group {self._group_name}"
        )
        device = (
            CollectiveGroup.ACCEL
            if tensor_data.has_accel_tensor
            else CollectiveGroup.CPU
        )
        used_accel_ccl = False
        with self._track_payload_time(work=work):
            if tensor_data.has_accel_tensor:
                check_cuda_device_result = self._check_same_device_with_peer()
                if check_cuda_device_result == 0:
                    result = self._recv_single_tensor_to_uncertain_peer(tensor, comm_id)
                    used_accel_ccl = True
                elif check_cuda_device_result == 1:
                    # The peer worker is on the same device, so we need to use CUDA IPC to receive the tensors
                    return self._recv_single_tensor_via_ipc(tensor, comm_id)
                else:
                    result = self._recv(tensor, device=device, comm_id=comm_id)
                    used_accel_ccl = True
            else:
                result = self._recv(tensor, device=device, comm_id=comm_id)
        if used_accel_ccl:
            self._sync_and_check_abort(tensor.device)
        return result

    def _get_ready_mc_group(self) -> "MultiChannelProcessGroup":
        """Return the committed, un-aborted process group or raise ``MCProcessGroupError``."""
        from .multi_channel_pg import MCProcessGroupError

        with self._state_trace_lock:
            mc_group = self._mc_group
            ready = (
                mc_group is not None
                and mc_group.is_initialized
                and self._initialized_epoch is not None
                and not self._aborted_event.is_set()
                and not mc_group.is_aborted
            )
        if not ready:
            raise MCProcessGroupError(
                f"Collective group {self._group_name} is not initialized or was reset."
            )
        return mc_group

    def _get_ready_group_info(self) -> CollectiveGroupInfo:
        """Snapshot ``_group_info`` or raise retryable ``MCProcessGroupError`` if reset."""
        from .multi_channel_pg import MCProcessGroupError

        with self._state_trace_lock:
            group_info = self._group_info
        if group_info is None:
            raise MCProcessGroupError(
                f"Collective group {self._group_name} metadata was reset concurrently."
            )
        return group_info

    def _send(
        self, tensor: torch.Tensor, device: str, comm_id: int, async_op: bool = False
    ):
        """Wrap the actual send operation to hide internal API changes."""
        channel_id = comm_id % CollectiveGroup.POOL_SIZE
        return self._get_ready_mc_group().send(
            tensor=tensor, device=device, channel_id=channel_id, async_op=async_op
        )

    def _recv(
        self, tensor: torch.Tensor, device: str, comm_id: int, async_op: bool = False
    ):
        """Wrap the actual recv operation to hide internal API changes."""
        channel_id = comm_id % CollectiveGroup.POOL_SIZE
        return self._get_ready_mc_group().recv(
            tensor=tensor, device=device, channel_id=channel_id, async_op=async_op
        )

    def _broadcast(
        self,
        tensor: torch.Tensor,
        device: str,
        comm_id: int,
        src_rank: int,
        async_op: bool = False,
    ):
        """Wrap the actual broadcast operation to hide internal API changes."""
        channel_id = comm_id % CollectiveGroup.POOL_SIZE
        return self._get_ready_mc_group().broadcast(
            tensor=tensor,
            device=device,
            channel_id=channel_id,
            src=src_rank,
            async_op=async_op,
        )

    def _wait_for_net_emulation(
        self, *payloads: Any, size_bytes: Optional[int] = None
    ) -> None:
        """Pause for the emulated link delay before a send, if emulation is on."""
        if self._net_emu_manager is None:
            return
        if size_bytes is None:
            size_bytes = self._estimate_payload_size(payloads)
        self._sleep_for_reservation(
            self._net_emu_manager.reserve(
                self._cur_worker_address.get_name(),
                self._worker_addresses[self._peer_rank].get_name(),
                size_bytes,
            )
        )

    def _wait_for_net_emulation_broadcast(self, src_rank: int, *payloads: Any) -> None:
        """Pause for the emulated link delay before a broadcast, if emulation is on.

        Only the source rank waits: the receivers are already blocked inside the
        collective until it starts sending.
        """
        if self._net_emu_manager is None or self._rank != src_rank:
            return
        dsts = [
            address.get_name()
            for rank, address in enumerate(self._worker_addresses)
            if rank != src_rank
        ]
        if not dsts:
            return
        self._sleep_for_reservation(
            self._net_emu_manager.reserve_broadcast(
                self._cur_worker_address.get_name(),
                dsts,
                self._estimate_payload_size(payloads),
            )
        )

    @staticmethod
    def _estimate_payload_size(payloads: Iterable[Any]) -> int:
        """Total estimated wire size of everything about to go out."""
        return sum(
            NetEmulationManager.estimate_payload_size_bytes(payload)
            for payload in payloads
        )

    @staticmethod
    def _sleep_for_reservation(remaining: float) -> None:
        """Wait out the transfer time the net emulation manager booked."""
        if remaining > 0:
            time.sleep(remaining)

    def _clear_abort_if_idle(self) -> None:
        """Clear ``_aborted_event`` under ``_queue_lock`` only when no reset/shutdown is active."""
        with self._queue_lock:
            if not self._shut_down and self._resetting_count == 0:
                self._aborted_event.clear()

    def _init_group(self, fail_fast_on_dead: bool = True):
        from .multi_channel_pg import MCProcessGroupError

        if self._shut_down:
            raise MCProcessGroupError(
                f"Collective group {self._group_name} has been shut down."
            )
        stale_mc = None
        aborted_before_init = False
        with self._state_trace_lock:
            if self._group_info is not None and (
                self._aborted_event.is_set()
                or (self._mc_group is not None and self._mc_group.is_aborted)
            ):
                stale_mc = self._mc_group
                self._group_info = None
                self._mc_group = None
                self._initialized_epoch = None
                self._clear_abort_if_idle()
                emit_scheduler_trace(
                    "pg_reset_complete",
                    pg_name=self._group_name,
                    worker_addr=self._cur_worker_address.get_name(),
                    peer_dead=True,
                )
            elif self._group_info is None and self._aborted_event.is_set():
                # Yield immediately on this attempt so a concurrent reset or
                # on_concerned_worker_death can acquire _lock / _comm_lock; if
                # no reset/shutdown is active (standalone abort_local), consume
                # the latch and emit pg_reset_complete under _state_trace_lock
                # so T4 stays ordered against pg_oob_abort.
                self._clear_abort_if_idle()
                if not self._aborted_event.is_set():
                    emit_scheduler_trace(
                        "pg_reset_complete",
                        pg_name=self._group_name,
                        worker_addr=self._cur_worker_address.get_name(),
                        peer_dead=True,
                    )
                aborted_before_init = True
        if stale_mc is not None:
            try:
                stale_mc.shutdown(peer_dead=True)
            except (RuntimeError, OSError, MCProcessGroupError) as exc:
                self._logger.debug(
                    f"Ignoring stale process-group shutdown error for "
                    f"{self._group_name}: {exc}"
                )
        if aborted_before_init:
            raise MCProcessGroupError(
                f"Collective group {self._group_name} was aborted before init."
            )
        group_info = self._group_info
        if group_info is None:
            master_worker_address = self._worker_addresses[0]
            if self._cur_worker_address == master_worker_address:
                # Create the group if I'm the master worker
                workers: list[WorkerInfo] = []
                for address in self._worker_addresses:
                    worker_info = self._collective._get_worker_info_safe(
                        address,
                        abort_event=self._aborted_event,
                        fail_fast_on_dead=fail_fast_on_dead,
                    )
                    workers.append(worker_info)

                master_addr = workers[0].node_ip

                group_info = CollectiveGroupInfo(
                    group_name=self._group_name,
                    workers=workers,
                    master_addr=master_addr,
                )

                self._coll_manager.register_collective_group(group_info)
                self._logger.debug(
                    f"Collective group {self._group_name} created with workers: {[worker.get_name() for worker in self._worker_addresses]}"
                )
            else:
                # Wait for the master worker to create the group
                group_info = self._collective._get_group_info_safe(
                    self._group_name,
                    abort_event=self._aborted_event,
                    worker_addresses=self._worker_addresses,
                    fail_fast_on_dead=fail_fast_on_dead,
                )
                self._logger.debug(
                    f"Collective group {self._group_name} found with workers: {[worker.get_name() for worker in self._worker_addresses]}"
                )

        new_mc_group = self._mc_group
        if new_mc_group is None:
            rank = -1
            for i, worker in enumerate(group_info.workers):
                if worker.address == self._cur_worker_address:
                    rank = i
                    break
            peer_rank = 1 if rank == 0 else 0

            from .multi_channel_pg import MultiChannelProcessGroup

            new_mc_group = MultiChannelProcessGroup(
                cur_rank=rank,
                num_channels=CollectiveGroup.POOL_SIZE,
                group_info=group_info,
                logger=self._logger,
            )
        else:
            rank = self._rank
            peer_rank = self._peer_rank

        aborted_during_init = False
        stale_mc_on_abort = None
        with self._state_trace_lock:
            if self._aborted_event.is_set():
                stale_mc_on_abort = self._mc_group
                self._group_info = None
                self._mc_group = None
                self._initialized_epoch = None
                self._clear_abort_if_idle()
                if not self._aborted_event.is_set():
                    emit_scheduler_trace(
                        "pg_reset_complete",
                        pg_name=self._group_name,
                        worker_addr=self._cur_worker_address.get_name(),
                        peer_dead=True,
                    )
                aborted_during_init = True
            else:
                self._group_info = group_info
                self._rank = rank
                self._peer_rank = peer_rank
                self._mc_group = new_mc_group
        if aborted_during_init:
            if stale_mc_on_abort is not None:
                try:
                    stale_mc_on_abort.shutdown(peer_dead=True)
                except (RuntimeError, OSError, MCProcessGroupError) as exc:
                    self._logger.debug(
                        f"Ignoring aborted process-group shutdown error for "
                        f"{self._group_name}: {exc}"
                    )
            raise MCProcessGroupError(
                f"Collective group {self._group_name} was aborted during init."
            )

    def _sync_and_check_abort(self, device: torch.device) -> None:
        """Synchronize the device stream and verify the active process group was not aborted."""
        self._get_ready_mc_group().sync_and_check_abort(device)

    def _sync_devices_and_check_abort(self, devices: Iterable[torch.device]) -> None:
        """Synchronize each unique accelerator device stream and verify no abort occurred."""
        seen: set[torch.device] = set()
        for device in devices:
            if device not in seen:
                seen.add(device)
                self._sync_and_check_abort(device)

    def abort_local(self, reason: str) -> None:
        """Abort a locally stalled init or active process group without touching peer state."""
        self._aborted_event.set()
        mc_group = self._mc_group
        if mc_group is not None:
            mc_group.abort(reason=reason)

    def abort_for_dead_peer(
        self,
        dead_worker_address: WorkerAddress,
        dead_unique_id: Optional[str] = None,
        *,
        _visited: Optional[set[int]] = None,
    ) -> bool:
        """Out-of-band abort to unblock stalled sync/async collectives without waiting on ``_comm_lock``."""
        if _visited is None:
            _visited = set()
        if id(self) in _visited:
            return False
        _visited.add(id(self))
        with self._state_trace_lock:
            group_info = self._group_info
            if group_info is None:
                # Wake a sync retry holding Worker._comm_lock in _get_worker_info_safe
                # or _get_group_info_safe so on_concerned_worker_death / update_state
                # do not stall behind the 120s membership wait.
                self._aborted_event.set()
                return False
            if dead_unique_id is not None:
                matched = next(
                    (w for w in group_info.workers if w.address == dead_worker_address),
                    None,
                )
                if matched is None or (
                    matched.unique_id and matched.unique_id != dead_unique_id
                ):
                    return False
            self._aborted_event.set()
            emit_scheduler_trace(
                "pg_oob_abort",
                pg_name=self._group_name,
                worker_addr=self._cur_worker_address.get_name(),
                dead_addr=dead_worker_address.get_name(),
                dead_unique_id=dead_unique_id,
                epoch=self._initialized_epoch,
            )
            mc_group = self._mc_group
        if mc_group is not None:
            mc_group.abort(reason=f"peer {dead_worker_address.get_name()} died")
        for sub_group in list(self._ipc_sub_groups.values()):
            if sub_group is not None and sub_group is not self:
                sub_group.abort_for_dead_peer(
                    dead_worker_address, dead_unique_id, _visited=_visited
                )
        for sub_group, _ in list(self._diff_dev_broadcast_sub_groups.values()):
            if sub_group is not None and sub_group is not self:
                sub_group.abort_for_dead_peer(
                    dead_worker_address, dead_unique_id, _visited=_visited
                )
        return True

    def reset_on_failure(
        self,
        drain_timeout: float = 5.0,
        peer_dead: bool = False,
        recreate_queues: bool = True,
    ):
        """Cleanup local process-group state so this group can be recreated.

        This method aborts any stalled process groups first so blocked queue
        threads unblock immediately, drains and shuts down the per-queue worker
        threads, shuts down the underlying process group, and resets internal
        state so the group can be safely reinitialized.

        Args:
            drain_timeout: Maximum seconds to wait for each work queue thread to
                exit. If a queue doesn't exit in time, a warning is logged but
                reset continues.
            peer_dead: When True the peer process is known to be unreachable.
                ``dist.destroy_process_group`` is skipped for accelerator CCL
                backends and local state is force-aborted instead.
            recreate_queues: When False (e.g. during final Worker shutdown),
                do not spawn replacement queue threads after draining.
        """
        self._logger.debug(f"Resetting collective group {self._group_name} on failure")

        resetting_decremented = False
        with self._queue_lock:
            if not recreate_queues:
                self._shut_down = True
            self._resetting_count += 1
            early_queues = [
                *self._send_work_queues,
                *self._recv_work_queues,
                *self.collective_work_queues,
            ]

        try:
            # Signal current queues and transports BEFORE waiting on _reset_lock so
            # a concurrent shutdown immediately wakes any in-flight reset/init.
            for wq in early_queues:
                wq.begin_shutdown()
            self._aborted_event.set()
            mc_group_to_abort = self._mc_group
            if peer_dead and mc_group_to_abort is not None:
                mc_group_to_abort.abort(reason="reset_on_failure")

            # Serialize queue drain/swap/shutdown across concurrent reset_on_failure
            # callers (lock order: _reset_lock -> _lock -> _queue_lock -> wq._lock).
            with self._reset_lock:
                with self._queue_lock:
                    send_queues = list(self._send_work_queues)
                    recv_queues = list(self._recv_work_queues)
                    coll_queues = list(self.collective_work_queues)
                    effective_recreate = recreate_queues and not self._shut_down

                for wq in (*send_queues, *recv_queues, *coll_queues):
                    wq.begin_shutdown()
                self._aborted_event.set()
                mc_group_to_abort = self._mc_group
                if peer_dead and mc_group_to_abort is not None:
                    mc_group_to_abort.abort(reason="reset_on_failure")

                send_replay_batches: list[list[CollectiveWorkQueue.WorkQueueItem]] = []
                recv_replay_batches: list[list[CollectiveWorkQueue.WorkQueueItem]] = []
                broadcast_replay_batches: list[
                    list[CollectiveWorkQueue.WorkQueueItem]
                ] = []
                newly_detached: list[tuple[str, CollectiveWorkQueue]] = []

                def _drain_lane(
                    queue_attr: str,
                    direction: str,
                    label: str,
                    queues: list[CollectiveWorkQueue],
                ) -> list[list[CollectiveWorkQueue.WorkQueueItem]]:
                    batches: list[list[CollectiveWorkQueue.WorkQueueItem]] = []
                    for i, wq in enumerate(queues):
                        slot = (queue_attr, i)
                        if effective_recreate:
                            with self._queue_lock:
                                self._blocking_detached_queues.setdefault(
                                    slot, set()
                                ).add(wq)
                        shutdown_complete, replay_items = wq.discard_and_shutdown(
                            timeout=drain_timeout,
                            on_late_replay=self._late_replay_handler(
                                queue_attr, i, direction, source_queue=wq
                            ),
                            return_pending_on_timeout=not effective_recreate,
                        )
                        if shutdown_complete or not effective_recreate:
                            with self._queue_lock:
                                blockers = self._blocking_detached_queues.get(slot)
                                if blockers is not None:
                                    blockers.discard(wq)
                                    if not blockers:
                                        self._blocking_detached_queues.pop(slot, None)
                        if not shutdown_complete:
                            self._logger.warning(
                                f"{label} work queue {i} did not exit within {drain_timeout}s"
                            )
                            if effective_recreate:
                                newly_detached.append((direction, wq))
                        batches.append(replay_items)
                    return batches

                send_replay_batches = _drain_lane(
                    "_send_work_queues", "send", "Send", send_queues
                )
                recv_replay_batches = _drain_lane(
                    "_recv_work_queues", "recv", "Recv", recv_queues
                )
                broadcast_replay_batches = _drain_lane(
                    "collective_work_queues", "broadcast", "Collective", coll_queues
                )

                sub_groups_to_reset: list["CollectiveGroup"] = []
                shutdown_dropped_works: list[
                    tuple[str, CollectiveWorkQueue.WorkQueueItem]
                ] = []
                with self._lock:
                    with self._state_trace_lock:
                        stale_mc = self._mc_group
                        self._mc_group = None
                        self._group_info = None
                        self._initialized_epoch = None
                        emit_scheduler_trace(
                            "pg_reset_complete",
                            pg_name=self._group_name,
                            worker_addr=self._cur_worker_address.get_name(),
                            peer_dead=peer_dead,
                        )
                        with self._queue_lock:
                            self._resetting_count -= 1
                            resetting_decremented = True
                            if (
                                recreate_queues
                                and not self._shut_down
                                and self._resetting_count == 0
                            ):
                                self._aborted_event.clear()
                    if stale_mc is not None:
                        stale_mc.shutdown(peer_dead=peer_dead)
                    sub_groups_to_reset.extend(self._ipc_sub_groups.values())
                    sub_groups_to_reset.extend(
                        sg for sg, _ in self._diff_dev_broadcast_sub_groups.values()
                    )
                    self._ipc_sub_groups.clear()
                    self._diff_dev_broadcast_sub_groups.clear()
                    with self._queue_lock:
                        if recreate_queues and not self._shut_down:
                            self._detached_work_queues = [
                                (d, q)
                                for d, q in self._detached_work_queues
                                if not q._exited
                            ]
                            self._detached_work_queues.extend(newly_detached)
                            self._reset_work_queues()
                            self._requeue_saved_work(
                                "_send_work_queues",
                                "send",
                                self._send_work_queues,
                                send_replay_batches,
                            )
                            self._requeue_saved_work(
                                "_recv_work_queues",
                                "recv",
                                self._recv_work_queues,
                                recv_replay_batches,
                            )
                            self._requeue_saved_work(
                                "collective_work_queues",
                                "broadcast",
                                self.collective_work_queues,
                                broadcast_replay_batches,
                            )
                        else:
                            for direction, batches in (
                                ("send", send_replay_batches),
                                ("recv", recv_replay_batches),
                                ("broadcast", broadcast_replay_batches),
                            ):
                                for batch in batches:
                                    for item in batch:
                                        shutdown_dropped_works.append((direction, item))
                            for direction, detached_wq in (
                                *self._detached_work_queues,
                                *newly_detached,
                            ):
                                for (
                                    item
                                ) in detached_wq.collect_unsettled_for_shutdown():
                                    shutdown_dropped_works.append((direction, item))
                            self._detached_work_queues.clear()
                            self._blocking_detached_queues.clear()
                            for (q_attr, _), items in list(
                                self._pending_reset_enqueues.items()
                            ):
                                direction = (
                                    "send"
                                    if q_attr == "_send_work_queues"
                                    else "recv"
                                    if q_attr == "_recv_work_queues"
                                    else "broadcast"
                                )
                                for item in items:
                                    shutdown_dropped_works.append((direction, item))
                            self._pending_reset_enqueues.clear()
                            self._send_work_queues = []
                            self._recv_work_queues = []
                            self.collective_work_queues = []

                if shutdown_dropped_works:
                    from .multi_channel_pg import MCProcessGroupError

                    for direction, (work, comm_id, _) in shutdown_dropped_works:
                        if not work.done():
                            work._fail_done(
                                MCProcessGroupError(
                                    f"Collective group {self._group_name} was shut down "
                                    f"before async {direction} {comm_id} completed."
                                )
                            )

                from .multi_channel_pg import MCProcessGroupError

                for sub_group in sub_groups_to_reset:
                    if sub_group is not None and sub_group is not self:
                        try:
                            sub_group.reset_on_failure(
                                drain_timeout=drain_timeout,
                                peer_dead=peer_dead,
                                recreate_queues=recreate_queues,
                            )
                        except (
                            RuntimeError,
                            OSError,
                            ValueError,
                            MCProcessGroupError,
                        ) as exc:
                            self._logger.debug(
                                f"Ignoring sub-group reset error in "
                                f"{self._group_name}: {exc}"
                            )

                if not recreate_queues:
                    emit_scheduler_trace(
                        "pg_shutdown_complete",
                        pg_name=self._group_name,
                        worker_addr=self._cur_worker_address.get_name(),
                    )
                self._logger.debug(
                    f"Collective group {self._group_name} reset complete"
                )
        finally:
            if not resetting_decremented:
                with self._queue_lock:
                    self._resetting_count -= 1

    # How often (in iterations of the 1ms-sleep rendezvous loops) to check
    # for external reasons to abort — peer death and epoch advance.  Each
    # check costs one Ray call per peer plus one for the epoch, so throttling
    # keeps steady-state overhead low while still bounding the stall to
    # ~RENDEZVOUS_ABORT_CHECK_INTERVAL * 1ms after a peer dies.
    RENDEZVOUS_ABORT_CHECK_INTERVAL: int = 100

    def _reset_group_for_rendezvous_retry(
        self,
        mc_group: "MultiChannelProcessGroup",
        group_name: str,
        peer_dead: bool = True,
        barrier_epoch: Optional[int] = None,
    ) -> None:
        """Force a clean re-synchronization after a failed process-group init."""
        should_advance_epoch = False
        with self._lock:
            with self._state_trace_lock:
                if self._mc_group is mc_group:
                    self._mc_group = None
                    self._group_info = None
                    self._initialized_epoch = None
                    should_advance_epoch = True
                    self._clear_abort_if_idle()
                    emit_scheduler_trace(
                        "pg_reset_complete",
                        pg_name=self._group_name,
                        worker_addr=self._cur_worker_address.get_name(),
                        peer_dead=peer_dead,
                    )
        if should_advance_epoch:
            try:
                self._coll_manager.advance_collective_group_epoch(
                    group_name, expected_epoch=barrier_epoch
                )
            except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                self._logger.debug(
                    f"Failed to advance epoch for {group_name} during reset: {exc}"
                )
        from .multi_channel_pg import MCProcessGroupError

        try:
            mc_group.shutdown(peer_dead=peer_dead)
        except (RuntimeError, OSError, MCProcessGroupError) as exc:
            self._logger.debug(
                f"Ignoring process-group shutdown error for {group_name}: {exc}"
            )

    def _raise_if_rendezvous_should_abort(
        self, barrier_epoch: int, *, joined_barrier: bool = True
    ) -> None:
        """Escape hatch for ``_init_process_group``'s rendezvous loops.

        Both the master-port wait and the reconnect-barrier wait run under
        ``Worker._comm_lock``.  The in-process death handler
        (``on_concerned_worker_death``) takes the same lock, so while we're
        spinning it cannot run — which is precisely the handler that would
        call ``unregister_collective_group`` and advance the group epoch to
        release us.  A 2-peer group in which the peer crashes during
        rendezvous therefore deadlocks: the watcher sits in the barrier
        forever, the dispatcher sits behind our lock forever.

        This method checks three signals: epoch advance, peer alive going false,
        and peer unique_id mismatch (fast restart with a stale rendezvous port).
        For the third case it also clears local group state before raising so the
        next retry fetches fresh group info without waiting for on_concerned_worker_death.
        """
        from .multi_channel_pg import MCProcessGroupError

        aborted_group_name = None
        with self._state_trace_lock:
            if self._aborted_event.is_set():
                aborted_group_name = self._group_info.group_name
                self._group_info = None
                self._mc_group = None
                self._initialized_epoch = None
                self._clear_abort_if_idle()
                emit_scheduler_trace(
                    "pg_reset_complete",
                    pg_name=aborted_group_name,
                    worker_addr=self._cur_worker_address.get_name(),
                    peer_dead=True,
                )
        if aborted_group_name is not None:
            if joined_barrier:
                # This worker already joined the barrier at barrier_epoch; advance
                # that epoch (guarded by expected_epoch) so ghost barrier membership
                # cannot let a replacement generation exit the barrier prematurely.
                try:
                    self._coll_manager.advance_collective_group_epoch(
                        aborted_group_name, expected_epoch=barrier_epoch
                    )
                except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                    self._logger.debug(
                        f"Failed to advance epoch for aborted group "
                        f"{aborted_group_name}: {exc}"
                    )
            raise MCProcessGroupError(
                f"Collective group {aborted_group_name} was aborted during rendezvous"
            )

        current_epoch = self._coll_manager.get_collective_group_epoch(
            self._group_info.group_name
        )
        if current_epoch != barrier_epoch:
            stale_group_name = self._group_info.group_name
            with self._state_trace_lock:
                self._group_info = None
                self._mc_group = None
                self._initialized_epoch = None
            raise MCProcessGroupError(
                f"Collective group {stale_group_name} was reset "
                f"during rendezvous (epoch {barrier_epoch} -> {current_epoch})"
            )

        for address in self._worker_addresses:
            if address == self._cur_worker_address:
                continue
            info = self._collective._worker_manager.get_worker_info(address)
            actor_alive = True
            if info is not None and info.alive and info.actor_name:
                try:
                    actor_alive = Worker.check_worker_alive(info.actor_name)
                except (ray.exceptions.RayError, RuntimeError):
                    actor_alive = True
            if info is None or not info.alive or not actor_alive:
                stale_group_name = self._group_info.group_name
                with self._state_trace_lock:
                    self._group_info = None
                    self._mc_group = None
                    self._initialized_epoch = None
                if joined_barrier:
                    try:
                        self._coll_manager.advance_collective_group_epoch(
                            stale_group_name, expected_epoch=barrier_epoch
                        )
                    except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                        self._logger.debug(
                            f"Failed to advance epoch for {stale_group_name}: {exc}"
                        )
                raise MCProcessGroupError(
                    f"Peer {address.get_name()} became unreachable during "
                    f"rendezvous of collective group {stale_group_name}"
                )
            # New incarnation: stale port causes an infinite spin without this check.
            recorded = next(
                (w for w in self._group_info.workers if w.address == address),
                None,
            )
            if (
                recorded is not None
                and recorded.unique_id
                and info.unique_id
                and info.unique_id != recorded.unique_id
            ):
                stale_group_name = self._group_info.group_name
                stale_unique_id = recorded.unique_id
                with self._state_trace_lock:
                    self._group_info = None
                    self._mc_group = None
                    self._initialized_epoch = None
                # Unblock peers waiting on the old group's epoch barrier.
                self._coll_manager.unregister_collective_group_if_stale(
                    stale_group_name, address, stale_unique_id
                )
                raise MCProcessGroupError(
                    f"Peer {address.get_name()} was replaced by a new incarnation "
                    f"during rendezvous of collective group {stale_group_name} "
                    f"(recorded unique_id={stale_unique_id!r}, "
                    f"current unique_id={info.unique_id!r}); "
                    f"local group state reset for retry"
                )

    def _is_pg_ready_locked(self) -> bool:
        """Return True when the active process group is committed and un-aborted."""
        with self._state_trace_lock:
            return (
                self._mc_group is not None
                and self._mc_group.is_initialized
                and self._initialized_epoch is not None
                and not self._aborted_event.is_set()
                and not self._mc_group.is_aborted
            )

    def _init_process_group(
        self, options: Optional[CollectiveGroupOptions] = None
    ) -> dist.ProcessGroup:
        """Initialize the process group for collective operations."""
        from .multi_channel_pg import MCProcessGroupError

        with self._lock:
            if self._is_pg_ready_locked():
                return

        # Serialize local init across concurrent queue threads without holding
        # self._lock across blocking store/PG init so reset_on_failure cannot deadlock.
        with self._init_lock:
            fail_fast_on_dead = not bool(
                options is not None and options.retry_on_peer_death
            )
            with self._lock:
                self._init_group(fail_fast_on_dead=fail_fast_on_dead)
                if self._is_pg_ready_locked():
                    return

                from ..cluster import Cluster

                connect_timeout = timedelta(
                    seconds=Cluster.GROUP_RENDEZVOUS_CONNECT_TIMEOUT_S
                )

                # Read the epoch BEFORE we start publishing/joining so the
                # rendezvous loops below notice any reset that lands between now
                # and barrier completion.  Used for both the master-port wait and
                # the barrier wait.
                barrier_epoch = self._coll_manager.get_collective_group_epoch(
                    self._group_info.group_name
                )
                rendezvous_group_name = self._group_info.group_name

                # Track whether rank 0 published a port so cleanup knows whether it
                # owns resetting the published master port.
                rank0_published_master_port = False
                master_port = None
                store = None
                try:
                    if self._aborted_event.is_set():
                        self._raise_if_rendezvous_should_abort(
                            barrier_epoch, joined_barrier=False
                        )
                    # Rank 0 binds port=0 on the TCPStore server and publishes its
                    # port BEFORE joining the barrier so no other socket can claim
                    # the port and every non-master reads this epoch's port after
                    # the barrier.
                    if self._rank == 0:
                        store = dist.TCPStore(
                            host_name=self._group_info.master_addr,
                            port=0,
                            world_size=self._group_info.world_size,
                            is_master=True,
                            timeout=connect_timeout,
                            wait_for_workers=False,
                        )
                        master_port = store.port
                        try:
                            self._coll_manager.set_master_port_info(
                                self._group_info.group_name,
                                master_port,
                                epoch=barrier_epoch,
                            )
                        except ValueError as error:
                            # Another rank unregistered this group concurrently while
                            # we were binding the store; reset local state and retry.
                            with self._state_trace_lock:
                                self._mc_group = None
                                self._group_info = None
                                self._initialized_epoch = None
                            raise MCProcessGroupError(
                                f"Collective group {rendezvous_group_name} was unregistered "
                                f"before master port could be published: {error}"
                            ) from error
                        rank0_published_master_port = True

                    # Rendezvous before process-group init so all expected workers are present.
                    self._coll_manager.join_collective_group_barrier(
                        self._group_info.group_name,
                        barrier_epoch,
                        self._cur_worker_address.get_name(),
                    )
                    barrier_count = (
                        self._coll_manager.get_collective_group_barrier_count(
                            self._group_info.group_name, barrier_epoch
                        )
                    )
                    count = 0
                    while barrier_count < self._group_info.world_size:
                        if self._aborted_event.is_set():
                            self._raise_if_rendezvous_should_abort(barrier_epoch)
                        time.sleep(0.001)
                        barrier_count = (
                            self._coll_manager.get_collective_group_barrier_count(
                                self._group_info.group_name, barrier_epoch
                            )
                        )
                        count += 1
                        if count % CollectiveGroup.RENDEZVOUS_ABORT_CHECK_INTERVAL == 0:
                            self._raise_if_rendezvous_should_abort(barrier_epoch)
                        if count % Cluster.TIMEOUT_WARN_TIME == 0:
                            self._logger.warning(
                                f"Waiting for reconnect barrier of collective group {self._group_info.group_name}: {barrier_count}/{self._group_info.world_size} joined for {count // 1000} seconds"
                            )

                    # Read the master port AFTER the barrier.
                    if self._rank != 0:
                        count = 0
                        while master_port is None:
                            master_port = self._coll_manager.get_master_port_info(
                                self._group_info.group_name, epoch=barrier_epoch
                            )
                            if master_port is not None:
                                break
                            time.sleep(0.001)
                            count += 1
                            if (
                                count % CollectiveGroup.RENDEZVOUS_ABORT_CHECK_INTERVAL
                                == 0
                            ):
                                self._raise_if_rendezvous_should_abort(barrier_epoch)
                            if count % Cluster.TIMEOUT_WARN_TIME == 0:
                                self._logger.warning(
                                    f"Waiting for master port for collective group {self._group_info.group_name} to be set for {count // 1000} seconds"
                                )

                    if self._aborted_event.is_set():
                        self._raise_if_rendezvous_should_abort(barrier_epoch)
                    self._logger.debug(
                        f"Initializing process group for collective group {self._group_info.group_name}, master address {self._group_info.master_addr}, master port {master_port}, world size {self._group_info.world_size}, rank {self._rank}"
                    )
                except BaseException:
                    if rank0_published_master_port:
                        self._coll_manager.reset_master_port_info(
                            rendezvous_group_name,
                            expected_port=master_port,
                            epoch=barrier_epoch,
                        )
                    raise

                # Capture init parameters; blocking TCPStore connect, store sync,
                # and process-group init run below WITHOUT ``self._lock`` held.
                mc_group = self._mc_group
                init_master_addr = self._group_info.master_addr
                init_world_size = self._group_info.world_size
                init_rank = self._rank
                init_group_name = self._group_info.group_name
                # The torch process-group name must be UNIQUE per rendezvous attempt.
                init_pg_name = f"{init_group_name}@e{barrier_epoch}"

            # Run the blocking rendezvous/init OUTSIDE ``self._lock`` so peer-death
            # resets are not blocked while waiting on the store or process group.
            try:
                if store is None:
                    store = dist.TCPStore(
                        host_name=init_master_addr,
                        port=master_port,
                        world_size=init_world_size,
                        is_master=False,
                        timeout=connect_timeout,
                        wait_for_workers=False,
                    )

                # Wait until every rank has joined the store before initializing
                # process groups and clearing the published master port.
                if store.add("__rlinf_init_workers__", 1) == init_world_size:
                    store.set("__rlinf_init_ready__", "1")
                store.wait(["__rlinf_init_ready__"], connect_timeout)

                mc_group.init(
                    world_size=init_world_size,
                    rank=init_rank,
                    group_name=init_pg_name,
                    options=options,
                    store=store,
                )
            except MCProcessGroupError:
                self._reset_group_for_rendezvous_retry(
                    mc_group, init_group_name, barrier_epoch=barrier_epoch
                )
                raise
            except Exception as error:
                self._reset_group_for_rendezvous_retry(
                    mc_group, init_group_name, barrier_epoch=barrier_epoch
                )
                raise MCProcessGroupError(
                    f"Process group init for collective group {init_group_name} "
                    f"failed: {error}"
                ) from error
            finally:
                if rank0_published_master_port:
                    self._coll_manager.reset_master_port_info(
                        init_group_name,
                        expected_port=master_port,
                        epoch=barrier_epoch,
                    )
            orphaned = False
            should_advance_epoch = False
            with self._lock:
                with self._state_trace_lock:
                    if (
                        self._mc_group is not mc_group
                        or self._aborted_event.is_set()
                        or mc_group.is_aborted
                    ):
                        orphaned = True
                        if self._mc_group is mc_group:
                            self._mc_group = None
                            self._group_info = None
                            self._initialized_epoch = None
                            self._clear_abort_if_idle()
                            should_advance_epoch = True
                            emit_scheduler_trace(
                                "pg_reset_complete",
                                pg_name=init_group_name,
                                worker_addr=self._cur_worker_address.get_name(),
                                peer_dead=True,
                            )
                    else:
                        self._initialized_epoch = barrier_epoch
                        emit_scheduler_trace(
                            "pg_init_complete",
                            pg_name=init_group_name,
                            worker_addr=self._cur_worker_address.get_name(),
                            epoch=barrier_epoch,
                        )
            if orphaned:
                if should_advance_epoch:
                    try:
                        self._coll_manager.advance_collective_group_epoch(
                            init_group_name, expected_epoch=barrier_epoch
                        )
                    except Exception:
                        pass
                try:
                    mc_group.shutdown(peer_dead=True)
                except Exception:
                    pass
                raise MCProcessGroupError(
                    f"Collective group {init_group_name} was reset during "
                    "initialization; retrying"
                )

            self._logger.debug(
                f"Process group {init_group_name} initialized successfully."
            )

    @contextmanager
    def _track_payload_time(self, work: Optional[AsyncFuncWork]):
        """Attribute payload-transfer time to ``work`` (no-op if ``work`` is None).

        Wrap only the payload (tensor data) sends/receives/broadcasts -- callers
        must exchange any metadata *before* entering this block so the measured
        window is exactly ``end-of-metadata -> end-of-payload``. CPU-side only:
        for accelerator transfers this captures submit/enqueue cost, not GPU
        transfer wall time, by design (no stream synchronization).
        """
        if work is None:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            work.add_perf_time(time.perf_counter() - start)

    def _partition_tensors(
        self, tensors: list[torch.Tensor]
    ) -> tuple[list[bool], list[torch.Tensor], list[torch.Tensor]]:
        """Partition tensors by device.

        Returns:
            (cpu_tensor_mask, cpu_tensors, accel_tensors).
        """
        cpu_tensor_mask: list[bool] = []
        cpu_tensors: list[torch.Tensor] = []
        accel_tensors: list[torch.Tensor] = []
        for t in tensors:
            cpu_tensor_mask.append(t.is_cpu)
            if t.is_cpu:
                cpu_tensors.append(t)
            else:
                accel_tensors.append(t)
        return cpu_tensor_mask, cpu_tensors, accel_tensors

    def _compress_tensor_data(
        self, tensor_data: TensorData
    ) -> tuple[TensorData, list[BufferLease]]:
        """Prepare eligible CPU tensors for transmission."""
        config = self._worker._tensor_compression_config
        cpu_tensors = tensor_data.cpu_tensors
        if config is None or not any(
            config.should_compress(tensor) for tensor in cpu_tensors
        ):
            return tensor_data, []

        provider = self._worker._get_tensor_codec_provider()
        compressor = provider.try_acquire_compressor()
        if compressor is None:
            return tensor_data, []

        wire_tensors = list(cpu_tensors)
        compressed_numel: list[Optional[int]] = [None] * len(cpu_tensors)
        payload_buffers: list[BufferLease] = []
        try:
            for index, tensor in enumerate(cpu_tensors):
                if not config.should_compress(tensor):
                    continue

                tensor_bytes = tensor.numel() * tensor.element_size()
                capacity = compressor.compress_bound(tensor_bytes)
                if capacity is None:
                    continue

                buffer = self._worker._tensor_buffer_pool.try_acquire(capacity)
                if buffer is None:
                    continue
                try:
                    compressed_bytes = compressor.compress_into(tensor, buffer.tensor)
                except BaseException:
                    buffer.release(cache=False)
                    raise

                if compressed_bytes >= tensor_bytes:
                    buffer.release(cache=False)
                    continue

                wire_tensors[index] = buffer.tensor[:compressed_bytes]
                compressed_numel[index] = compressed_bytes
                payload_buffers.append(buffer)
        except BaseException:
            for buffer in payload_buffers:
                buffer.release()
            raise
        finally:
            provider.release(compressor)

        if not payload_buffers:
            return tensor_data, []

        compression = TensorCompressionWireMetadata(
            codec=config.codec,
            compressed_numel=tuple(compressed_numel),
        )
        return (
            replace(
                tensor_data,
                cpu_tensors=wire_tensors,
                compression=compression,
            ),
            payload_buffers,
        )

    def _get_object_info(self, object: torch.Tensor | Any) -> tuple[int, TensorData]:
        """Classify the object and build precomputed tensor metadata.

        Returns:
            (object_type, tensor_data). tensor_data is always set; for OBJECT
            it has empty cpu/accel lists.
        """
        object_type = CollectiveGroup.OBJECT
        tensor_data = TensorData(
            cpu_tensor_mask=[],
            cpu_tensors=[],
            accel_tensors=[],
        )

        if isinstance(object, torch.Tensor):
            cpu_tensor_mask, cpu_tensors, accel_tensors = self._partition_tensors(
                [object]
            )
            self._check_tensor_contiguous(accel_tensors + cpu_tensors)
            object_type = CollectiveGroup.TENSOR
            tensor_data = TensorData(
                cpu_tensor_mask=cpu_tensor_mask,
                cpu_tensors=cpu_tensors,
                accel_tensors=accel_tensors,
            )

        elif (isinstance(object, list) or isinstance(object, tuple)) and all(
            isinstance(item, torch.Tensor) for item in object
        ):
            cpu_tensor_mask, cpu_tensors, accel_tensors = self._partition_tensors(
                list(object)
            )
            self._check_tensor_contiguous(accel_tensors + cpu_tensors)
            object_type = CollectiveGroup.TENSOR_LIST
            tensor_data = TensorData(
                cpu_tensor_mask=cpu_tensor_mask,
                cpu_tensors=cpu_tensors,
                accel_tensors=accel_tensors,
            )

        elif isinstance(object, dict) and all(
            isinstance(item, torch.Tensor) for item in object.values()
        ):
            values = list(object.values())
            cpu_tensor_mask, cpu_tensors, accel_tensors = self._partition_tensors(
                values
            )
            self._check_tensor_contiguous(accel_tensors + cpu_tensors)
            object_type = CollectiveGroup.TENSOR_DICT
            tensor_data = TensorData(
                cpu_tensor_mask=cpu_tensor_mask,
                cpu_tensors=cpu_tensors,
                accel_tensors=accel_tensors,
            )

        elif is_dataclass(object):
            skeleton, tensors_list = pack_dataclass_tensors(object)
            if tensors_list:
                (
                    cpu_tensor_mask,
                    cpu_tensors,
                    accel_tensors,
                ) = self._partition_tensors(tensors_list)
                self._check_tensor_contiguous(accel_tensors + cpu_tensors)
                object_type = CollectiveGroup.DATACLASS_WITH_TENSORS
                tensor_data = TensorData(
                    cpu_tensor_mask=cpu_tensor_mask,
                    cpu_tensors=cpu_tensors,
                    accel_tensors=accel_tensors,
                    tensors_list=tensors_list,
                    skeleton=skeleton,
                )

        return object_type, tensor_data

    def _check_tensor_contiguous(self, tensors: Iterable[torch.Tensor]):
        """Check if the tensors are contiguous."""
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError(
                "All tensors must be contiguous when using P2P communication. Otherwise the recv side might recv wrong tensor data. Consider using .contiguous() to make the tensors contiguous."
            )

    def _check_same_device_with_peer(self):
        """Check if the current worker and the peer worker are on the same device.

        Returns:
            int: -1 means no common device; 0 means have common devices, but not sure if the tensor will be on the same device (the worker has multiple devices); 1 means the two workers are on the same device.

        """
        workers = self._get_ready_group_info().workers
        peer_devices = workers[self._peer_rank].available_accelerators
        my_devices = workers[self._rank].available_accelerators

        # Check if the peer is on the same node
        if (
            workers[self._peer_rank].cluster_node_rank
            != workers[self._rank].cluster_node_rank
        ):
            return -1

        # Check if the two device list has intersection
        if not set(peer_devices).intersection(set(my_devices)):
            return -1
        if len(peer_devices) == 1 and len(my_devices) == 1:
            return 1
        return 0

    def _classify_broadcast_ranks(
        self, src_rank: int
    ) -> tuple[list[int], list[int], list[int]]:
        """Classify non-src ranks by their device relationship to src_rank.

        Returns:
            Tuple of (definitely_same, uncertain, definitely_diff):
            - definitely_same: same node, both have exactly one accelerator, identical
              device → use P2P IPC directly.
            - uncertain: same node, accelerator sets overlap but at least one side has
              multiple accelerators → exchange current-device at runtime to decide.
            - definitely_diff: different node or no accelerator overlap → accelerator collective.
        """
        workers = self._get_ready_group_info().workers
        src = workers[src_rank]
        src_devices = set(src.available_accelerators)
        definitely_same: list[int] = []
        uncertain: list[int] = []
        definitely_diff: list[int] = []
        for i, worker in enumerate(workers):
            if i == src_rank:
                continue
            if worker.cluster_node_rank != src.cluster_node_rank or not (
                src_devices & set(worker.available_accelerators)
            ):
                definitely_diff.append(i)
            elif (
                len(src.available_accelerators) == 1
                and len(worker.available_accelerators) == 1
            ):
                definitely_same.append(i)
            else:
                uncertain.append(i)
        return definitely_same, uncertain, definitely_diff

    def _group_ranks_by_device(self, ranks: list[int]) -> list[list[int]]:
        """Group ranks that are guaranteed to share the same accelerator.

        Two ranks share an accelerator when they sit on the same cluster node and
        each exposes exactly one (identical) accelerator id. Multi-accelerator
        workers cannot be matched statically -- their runtime device is unknown
        until the tensor is produced -- so each forms its own singleton group.

        Args:
            ranks: Ranks (indices within this collective group) to partition.

        Returns:
            A list of groups; within each group the first rank is the device
            representative. Group order and membership are deterministic across
            workers (they derive solely from ``group_info``), so every process
            computes the same partition.
        """
        workers = self._get_ready_group_info().workers
        groups: dict[tuple[int, int], list[int]] = {}
        singletons: list[list[int]] = []
        for rank in ranks:
            worker = workers[rank]
            accelerators = worker.available_accelerators
            if len(accelerators) == 1:
                key = (worker.cluster_node_rank, accelerators[0])
                groups.setdefault(key, []).append(rank)
            else:
                singletons.append([rank])
        return list(groups.values()) + singletons

    def _get_or_create_ipc_sub_group(
        self, src_rank: int, dst_rank: int
    ) -> "CollectiveGroup":
        """Return (creating if needed) the 2-worker CollectiveGroup for IPC.

        The group spans src_rank and dst_rank within the broadcast group.
        """
        key = (src_rank, dst_rank)
        if key not in self._ipc_sub_groups:
            workers = self._get_ready_group_info().workers
            src_address = workers[src_rank].address
            dst_address = workers[dst_rank].address
            self._ipc_sub_groups[key] = self._collective.create_collective_group(
                sorted([src_address, dst_address])
            )
        return self._ipc_sub_groups[key]

    def _get_or_create_diff_dev_broadcast_sub_group(
        self, src_rank: int, diff_dev_repr_ranks: list[int]
    ) -> tuple["CollectiveGroup", int]:
        """Return (creating if needed) the accelerator collective sub-group for different-device workers.

        The group spans src_rank and one representative per distinct accelerator
        among the different-device receivers, so no two members share an
        accelerator. Returns the sub-group and src's rank index within it.
        """
        if src_rank not in self._diff_dev_broadcast_sub_groups:
            workers = self._get_ready_group_info().workers
            src_address = workers[src_rank].address
            diff_addresses = [workers[r].address for r in diff_dev_repr_ranks]
            sub_addresses = sorted([src_address] + diff_addresses)
            sub_src_rank = sub_addresses.index(src_address)
            sub_grp = self._collective.create_collective_group(sub_addresses)
            self._diff_dev_broadcast_sub_groups[src_rank] = (sub_grp, sub_src_rank)
        return self._diff_dev_broadcast_sub_groups[src_rank]

    def _should_use_ring_broadcast(
        self,
        src_rank: int,
        options: Optional[CollectiveGroupOptions],
        has_accel_tensor: bool,
    ) -> bool:
        """Decide whether to use the ring broadcast algorithm for a tensor-list broadcast.

        Ring is used when explicitly requested via ``options.use_ring_broadcast`` or when
        the receivers (non-src ranks) all belong to the same root WorkerGroup. The latter
        is the common cross-WorkerGroup pattern (e.g. actor rank 0 -> all rollout ranks)
        and benefits from a single cross-group hop followed by an intra-group broadcast.

        Ring is force-disabled in two cases:

        - The src shares a device with any receiver: the src->first_receiver hop
          relies on plain ``_send``/``_recv`` over a 2-worker sub-group, and NCCL
          rejects same-device send/recv. In that case the existing hybrid path
          (which routes same-device pairs through IPC) is the correct choice.
        - The payload contains accelerator tensors *and* every participant has the
          same accelerator type and model. Such a homogeneous cluster supports a
          native NCCL/CCL collective broadcast, which is at least as good as the
          ring hop+broadcast pair. Ring is intended for the heterogeneous case
          (mixed GPU models, mixed accelerator vendors, or no shared CCL).
        """
        workers = self._get_ready_group_info().workers
        num_workers = len(workers)
        receivers = [i for i in range(num_workers) if i != src_rank]
        if len(receivers) < 2:
            return False  # nothing to gain over a direct send/broadcast

        same, uncertain, diff = self._classify_broadcast_ranks(src_rank)
        if same or uncertain:
            return False

        # Receiver-to-receiver same-device sharing would force the ring fan-out to
        # issue same-device P2P send/recv (which NCCL rejects); fall back to the
        # hybrid IPC path, which routes such pairs through CUDA IPC.
        if has_accel_tensor and any(
            len(group) > 1 for group in self._group_ranks_by_device(diff)
        ):
            return False

        if has_accel_tensor:
            participants = [workers[i] for i in [src_rank, *receivers]]
            ref_type = participants[0].accelerator_type
            ref_model = participants[0].accelerator_model
            homogeneous = all(
                w.accelerator_type == ref_type and w.accelerator_model == ref_model
                for w in participants
            )
            if homogeneous:
                return False

        if options is not None and options.use_ring_broadcast:
            return True
        return False

    def _ring_broadcast_tensor_list(
        self,
        broadcast_tensors: list[torch.Tensor],
        comm_id: int,
        src_rank: int,
        tensor_shapes: list[tuple[torch.Size, torch.dtype]],
        cpu_tensor_mask: list[bool],
        options: Optional[CollectiveGroupOptions],
    ) -> list[torch.Tensor]:
        """Two-hop fan-out of a tensor list, one tensor at a time.

        1. ``src_rank`` sends each tensor in order to the first receiver
           over a 2-worker hop sub-group.
        2. The first receiver, after receiving tensor K, fires async
           ``_send`` to every other receiver in parallel (one per-pair
           sub-group, so they share no communicator and run on independent
           streams), then immediately loops back to receive tensor K+1 from
           the source. The host-side recv of K+1 overlaps with the
           in-flight async sends of K.
        3. Other receivers each issue a sequential ``_recv`` from the first
           receiver on their own pair sub-group.

        The two-hop structure runs regardless of tensor device; the
        non-ring CPU-only path in :py:meth:`_broadcast_tensor_list` handles
        the "just fan out from src directly" case.
        """
        del comm_id, tensor_shapes  # both unused; we draw fresh per-sub-group ids below

        num_workers = len(self._get_ready_group_info().workers)
        receivers = [i for i in range(num_workers) if i != src_rank]

        def _tensor_device(idx: int) -> str:
            return (
                CollectiveGroup.CPU if cpu_tensor_mask[idx] else CollectiveGroup.ACCEL
            )

        first_receiver = receivers[0]
        other_receivers = receivers[1:]

        hop_grp: Optional[CollectiveGroup] = None
        if self._rank == src_rank or self._rank == first_receiver:
            hop_grp = self._get_or_create_ipc_sub_group(src_rank, first_receiver)
            hop_grp._init_process_group(options=options)

        # Per-pair sub-groups between first_receiver and each other receiver.
        # Each pair has its own communicator/stream, so async sends from the
        # first receiver to multiple other receivers really do run in
        # parallel, and they also run in parallel with the next hop recv.
        fanout_grps: dict[int, "CollectiveGroup"] = {}
        if self._rank == first_receiver:
            for r in other_receivers:
                pg = self._get_or_create_ipc_sub_group(first_receiver, r)
                pg._init_process_group(options=options)
                fanout_grps[r] = pg
        elif self._rank in other_receivers:
            pg = self._get_or_create_ipc_sub_group(first_receiver, self._rank)
            pg._init_process_group(options=options)
            fanout_grps[self._rank] = pg

        if self._rank == src_rank:
            accel_devices: list[torch.device] = []
            for idx, tensor in enumerate(broadcast_tensors):
                dev_kind = _tensor_device(idx)
                hop_grp._send(
                    tensor,
                    device=dev_kind,
                    comm_id=next(hop_grp._send_comm_id_iter),
                )
                if dev_kind == CollectiveGroup.ACCEL:
                    accel_devices.append(tensor.device)
            if accel_devices:
                hop_grp._sync_devices_and_check_abort(accel_devices)
        elif self._rank == first_receiver:
            prev_send_works: list = []
            for idx, tensor in enumerate(broadcast_tensors):
                # Sync recv tensor `idx` from src. While the host is blocked
                # here, the previous iteration's async fan-out sends are
                # still in flight on the other receivers' pair sub-groups,
                # so the two operations overlap.
                dev_kind = _tensor_device(idx)
                hop_grp._recv(
                    tensor,
                    device=dev_kind,
                    comm_id=next(hop_grp._recv_comm_id_iter),
                )
                if dev_kind == CollectiveGroup.ACCEL:
                    hop_grp._sync_and_check_abort(tensor.device)
                # Drain the previous iter's sends before queuing more on the
                # same per-pair channels.
                for w in prev_send_works:
                    w.wait()
                prev_send_works = []
                # Async-send tensor `idx` to every other receiver in
                # parallel. Distinct pair sub-groups => distinct streams,
                # so these N-1 sends really fire concurrently.
                for r in other_receivers:
                    pg = fanout_grps[r]
                    work = pg._send(
                        tensor,
                        device=dev_kind,
                        comm_id=next(pg._send_comm_id_iter),
                        async_op=True,
                    )
                    if work is not None:
                        prev_send_works.append(work)
            for w in prev_send_works:
                w.wait()
        else:
            pg = fanout_grps[self._rank]
            accel_devices = []
            for idx, tensor in enumerate(broadcast_tensors):
                dev_kind = _tensor_device(idx)
                pg._recv(
                    tensor,
                    device=dev_kind,
                    comm_id=next(pg._recv_comm_id_iter),
                )
                if dev_kind == CollectiveGroup.ACCEL:
                    accel_devices.append(tensor.device)
            if accel_devices:
                pg._sync_devices_and_check_abort(accel_devices)

        return broadcast_tensors

    def _object_to_tensor(self, obj: Any, device: str):
        """Convert an object to tensor.

        This is modified version of dist.distributed_c10d._object_to_tensor that removes the group argument.
        """
        f = io.BytesIO()
        try:
            Pickler(f).dump(obj)
        except Exception:
            CloudPickler(f).dump(obj)
        byte_storage = torch.ByteStorage._from_buffer(f.getvalue())  # type: ignore[attr-defined]
        # Do not replace `torch.ByteTensor` or `torch.LongTensor` with torch.tensor and specifying dtype.
        # Otherwise, it will casue 100X slowdown.
        # See: https://github.com/pytorch/pytorch/issues/65696
        byte_tensor = torch.ByteTensor(byte_storage).to(device)
        local_size = torch.LongTensor([byte_tensor.numel()]).to(device)
        return byte_tensor, local_size

    def _tensor_to_object(self, tensor: torch.Tensor, tensor_size: torch.Tensor):
        """Convert a tensor back to the object.

        This is modified version of dist.distributed_c10d._tensor_to_object that removes the group argument.
        """
        tensor = tensor.cpu()
        buf = tensor.numpy().tobytes()[:tensor_size]
        return Unpickler(io.BytesIO(buf)).load()

    def _send_single_tensor_via_ipc(
        self, tensor: torch.Tensor, comm_id: int, async_op: bool = False
    ):
        """For handling same device send/recv in send_tensor."""
        handle = reduce_tensor(tensor)
        self._logger.debug(
            f"Sending tensor via IPC from worker {self._cur_worker_address.get_name()}"
        )
        handle_tensor, handle_tensor_size = self._object_to_tensor(handle, "cpu")
        self._send(
            handle_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )
        self._send(
            handle_tensor,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )
        self._send(
            torch.tensor(0, dtype=torch.long, device="cpu"),
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
        )
        Worker.torch_platform.ipc_collect()

    def _recv_single_tensor_via_ipc(
        self, tensor: torch.Tensor, comm_id: int, async_op: bool = False
    ):
        """For handling same device send/recv in recv_tensor."""
        self._logger.debug(
            f"Receiving tensor via IPC in worker {self._cur_worker_address.get_name()}"
        )
        handle_tensor_size = torch.empty(1, dtype=torch.long, device="cpu")
        recv_work = self._recv(
            handle_tensor_size,
            CollectiveGroup.CPU,
            comm_id,
            async_op=async_op,
        )

        def recv_and_copy(handle_tensor_size: torch.Tensor):
            handle_tensor = torch.empty(
                handle_tensor_size.item(), dtype=torch.uint8, device="cpu"
            )
            self._recv(handle_tensor, CollectiveGroup.CPU, comm_id)
            handle = self._tensor_to_object(handle_tensor, handle_tensor_size)
            remote_tensor_func, remote_tensor_args = handle
            remote_tensor = remote_tensor_func(*remote_tensor_args)
            tensor.copy_(remote_tensor)
            Worker.torch_platform.current_stream().synchronize()
            del remote_tensor
            zero_tensor = torch.tensor(0, dtype=torch.long, device="cpu")
            self._recv(zero_tensor, CollectiveGroup.CPU, comm_id)
            Worker.torch_platform.ipc_collect()
            return None

        if async_op:
            return recv_work.then(recv_and_copy, handle_tensor_size)
        else:
            recv_and_copy(handle_tensor_size)

    def _send_single_tensor_to_uncertain_peer(
        self, tensor: torch.Tensor, comm_id: int, async_op: bool = False
    ):
        """For handling possible same devices send/recv in send_tensor."""
        # Exchange tensor device info
        tensor_device = self._get_accelerator_device_identity(tensor.device)
        device_tensor, device_tensor_size = self._object_to_tensor(tensor_device, "cpu")
        send_work = self._send(
            device_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )

        def check_and_send():
            self._send(device_tensor, CollectiveGroup.CPU, comm_id)
            peer_device_tensor_size = torch.empty(1, dtype=torch.long, device="cpu")
            self._recv(
                peer_device_tensor_size,
                CollectiveGroup.CPU,
                comm_id,
            )
            peer_device_tensor = torch.empty(
                peer_device_tensor_size.item(), dtype=torch.uint8, device="cpu"
            )
            self._recv(
                peer_device_tensor,
                CollectiveGroup.CPU,
                comm_id,
            )
            peer_device = self._tensor_to_object(
                peer_device_tensor, peer_device_tensor_size
            )
            if peer_device == tensor_device:
                # The peer worker is on the same device, so we need to use CUDA IPC to send the tensors
                handle = reduce_tensor(tensor)
                self._send_object(
                    handle,
                    comm_id=comm_id,
                    async_op=False,
                )
                self._send(
                    torch.tensor(0, dtype=torch.long, device="cpu"),
                    CollectiveGroup.CPU,
                    comm_id=comm_id,
                )
                Worker.torch_platform.ipc_collect()
            else:
                self._send(tensor, CollectiveGroup.ACCEL, comm_id=comm_id)

        if async_op:
            return send_work.then(check_and_send)
        else:
            check_and_send()

    def _recv_single_tensor_to_uncertain_peer(
        self, tensor: torch.Tensor, comm_id: int, async_op: bool = False
    ):
        """For handling possible same devices send/recv in recv_tensor."""
        # Exchange tensor device info
        tensor_device = self._get_accelerator_device_identity(tensor.device)
        device_tensor, device_tensor_size = self._object_to_tensor(tensor_device, "cpu")

        peer_device_tensor_size = torch.empty(1, dtype=torch.long, device="cpu")
        recv_work = self._recv(
            peer_device_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )

        def check_and_recv(peer_device_tensor_size: torch.Tensor):
            peer_device_tensor = torch.empty(
                peer_device_tensor_size.item(), dtype=torch.uint8, device="cpu"
            )
            self._recv(peer_device_tensor, device=CollectiveGroup.CPU, comm_id=comm_id)
            self._send(device_tensor_size, CollectiveGroup.CPU, comm_id=comm_id)
            self._send(device_tensor, CollectiveGroup.CPU, comm_id=comm_id)
            peer_device = self._tensor_to_object(
                peer_device_tensor, peer_device_tensor_size
            )
            if peer_device == tensor_device:
                # The peer worker is on the same device, so we need to use CUDA IPC to send the tensors
                handle, _ = self._recv_object(comm_id)
                remote_tensor_func, remote_tensor_args = handle
                remote_tensor = remote_tensor_func(*remote_tensor_args)
                tensor.copy_(remote_tensor)
                Worker.torch_platform.current_stream().synchronize()
                del remote_tensor
                zero_tensor = torch.tensor(0, dtype=torch.long, device="cpu")
                self._recv(zero_tensor, CollectiveGroup.CPU, comm_id)
                Worker.torch_platform.ipc_collect()
                return None
            else:
                return self._recv(tensor, CollectiveGroup.ACCEL, comm_id)

        if async_op:
            return recv_work.then(check_and_recv, peer_device_tensor_size)
        else:
            check_and_recv(peer_device_tensor_size)

    def _send_tensor_list_via_ipc(
        self,
        tensors: list[torch.Tensor],
        comm_id: int,
        async_op: bool = False,
    ) -> Optional[AsyncWork]:
        """Handle same device send/recv in _send_tensor_list."""
        tensor_handles = [reduce_tensor(tensor) for tensor in tensors]
        self._logger.debug(
            f"Sending {len(tensor_handles)} tensors via IPC from worker {self._cur_worker_address.get_name()}"
        )
        handles_tensor, handles_tensor_size = self._object_to_tensor(
            tensor_handles, "cpu"
        )

        self._send(
            handles_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )
        work = self._send(
            handles_tensor,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )

        self._send(
            torch.tensor(0, dtype=torch.long, device="cpu"),
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
        )
        Worker.torch_platform.ipc_collect()

        if async_op:
            return work

    def _recv_tensor_list_via_ipc(self, comm_id: int) -> list[torch.Tensor]:
        self._logger.debug(
            f"Receiving tensors via IPC in worker {self._cur_worker_address.get_name()}"
        )
        handles_tensor_size = torch.empty(1, dtype=torch.long, device="cpu")
        self._recv(
            handles_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
        )
        handles_tensor = torch.empty(
            handles_tensor_size.item(), dtype=torch.uint8, device="cpu"
        )
        self._recv(
            handles_tensor,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
        )
        tensor_handles = self._tensor_to_object(handles_tensor, handles_tensor_size)

        remote_tensors = [
            rebuild_func(*rebuild_args)
            for (rebuild_func, rebuild_args) in tensor_handles
        ]
        tensors = [
            tensor.clone().detach().to(Worker.torch_platform.current_device())
            for tensor in remote_tensors
        ]

        Worker.torch_platform.current_stream().synchronize()
        remote_tensors.clear()
        zero_tensor = torch.tensor(0, dtype=torch.long, device="cpu")
        self._recv(zero_tensor, CollectiveGroup.CPU, comm_id)
        Worker.torch_platform.ipc_collect()

        return tensors

    def _send_tensor_list_to_uncertain_peer(
        self,
        tensors: list[torch.Tensor],
        comm_id: int,
        async_op: bool = False,
    ):
        """For handling same device send/recv in _send_tensor_list."""
        # Exchange tensor device info
        devices = [
            self._get_accelerator_device_identity(tensor.device) for tensor in tensors
        ]

        devices_tensor, devices_tensor_size = self._object_to_tensor(devices, "cpu")
        send_work = self._send(
            devices_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )

        def send_tensors_with_peer_device_info():
            self._send(devices_tensor, device=CollectiveGroup.CPU, comm_id=comm_id)
            peer_device_tensor_size = torch.empty(1, dtype=torch.long, device="cpu")
            self._recv(
                peer_device_tensor_size,
                device=CollectiveGroup.CPU,
                comm_id=comm_id,
            )
            peer_device_tensor = torch.empty(
                peer_device_tensor_size.item(), dtype=torch.uint8, device="cpu"
            )
            self._recv(peer_device_tensor, device=CollectiveGroup.CPU, comm_id=comm_id)
            peer_device = self._tensor_to_object(
                peer_device_tensor, peer_device_tensor_size
            )

            tensors_via_ipc = []
            tensors_via_nccl = []
            for tensor, tensor_device in zip(tensors, devices):
                if tensor_device == peer_device:
                    tensors_via_ipc.append(tensor)
                else:
                    tensors_via_nccl.append(tensor)

            if len(tensors_via_ipc) > 0:
                self._send_tensor_list_via_ipc(tensors_via_ipc, comm_id)
            if len(tensors_via_nccl) > 0:
                self._logger.debug(f"Sending {len(tensors_via_nccl)} tensors via NCCL")
                for tensor in tensors_via_nccl:
                    self._send(
                        tensor=tensor,
                        device=CollectiveGroup.ACCEL,
                        comm_id=comm_id,
                    )

        if async_op:
            return send_work.then(send_tensors_with_peer_device_info)
        else:
            send_tensors_with_peer_device_info()

    def _recv_tensor_list_to_uncertain_peer(
        self, tensor_shapes: torch.Size, comm_id: int
    ):
        """For handling same device send/recv in _recv_tensor_list."""
        peer_tensor_devices_tensor_size = torch.empty(1, dtype=torch.long, device="cpu")
        self._recv(
            peer_tensor_devices_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
        )
        peer_tensor_devices_tensor = torch.empty(
            peer_tensor_devices_tensor_size.item(), dtype=torch.uint8, device="cpu"
        )
        self._recv(
            peer_tensor_devices_tensor,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
        )
        peer_tensor_devices = self._tensor_to_object(
            peer_tensor_devices_tensor, peer_tensor_devices_tensor_size
        )

        current_device = self._get_accelerator_device_identity(
            Worker.torch_platform.current_device()
        )
        device_tensor, device_tensor_size = self._object_to_tensor(
            current_device, "cpu"
        )
        self._send(device_tensor_size, device=CollectiveGroup.CPU, comm_id=comm_id)
        self._send(device_tensor, device=CollectiveGroup.CPU, comm_id=comm_id)

        ipc_tensor_indices = [
            i
            for i, device in enumerate(peer_tensor_devices)
            if device == current_device
        ]
        nccl_tensor_indices = [
            i
            for i, device in enumerate(peer_tensor_devices)
            if device != current_device
        ]
        self._logger.debug(
            f"Receiving tensors with {len(ipc_tensor_indices)} tensors via IPC and {len(nccl_tensor_indices)} tensors via NCCL"
        )

        tensors = [None for _ in range(len(tensor_shapes))]
        if len(ipc_tensor_indices) > 0:
            ipc_tensors = self._recv_tensor_list_via_ipc(comm_id)
            for i, tensor in zip(ipc_tensor_indices, ipc_tensors):
                tensors[i] = tensor
        if len(nccl_tensor_indices) > 0:
            for i in nccl_tensor_indices:
                shape, dtype = tensor_shapes[i]
                tensors[i] = torch.empty(
                    shape, dtype=dtype, device=Worker.torch_platform.current_device()
                )
                self._recv(
                    tensor=tensors[i],
                    device=CollectiveGroup.ACCEL,
                    comm_id=comm_id,
                )
        return tensors

    def _send_tensor_list(
        self,
        tensors: list[torch.Tensor],
        comm_id: int,
        tensor_data: TensorData,
        async_op: bool = False,
        piggyback_payload: Optional[Any] = None,
        work: Optional[AsyncFuncWork] = None,
    ) -> Optional[AsyncWork]:
        """Send a list of tensors to the specified destination address in the collective group.

        Args:
            tensors (List[torch.Tensor]): The list of tensors to send.
            comm_id (int): The ID for the send operation.
            tensor_data (TensorData): Pre-computed metadata from `_get_object_device_type`.
            async_op (bool): Whether to perform the operation asynchronously.
            piggyback_payload (Optional[Any]): The payload to piggyback on the send operation.
            work (Optional[AsyncFuncWork]): If provided, payload-transfer time is
                attributed to this work via :meth:`_track_payload_time`.

        Returns:
            Optional[AsyncWork]: If async_op is True, returns an AsyncWork object for the asynchronous operation. If async_op is False, returns None.

        """
        cpu_tensor_mask = tensor_data.cpu_tensor_mask
        cpu_tensors = tensor_data.cpu_tensors
        accel_tensors = tensor_data.accel_tensors

        dst_rank_in_group = self._peer_rank
        last_work: Optional[dist.Work] = None

        # First send tensor size list
        tensor_shape_dtype = [(tensor.shape, tensor.dtype) for tensor in tensors]
        assert len(cpu_tensor_mask) == len(tensors), (
            f"Length mismatch for precomputed tensor device flags: expected {len(tensors)}, got {len(cpu_tensor_mask)}"
        )
        metadata = {
            "meta": tensor_shape_dtype,
            "pb": piggyback_payload,
            "cpu_tensor_mask": cpu_tensor_mask,
        }
        if tensor_data.compression is not None:
            metadata["compression"] = tensor_data.compression
        self._logger.debug(
            f"Sending tensor metadata {metadata} to Rank {dst_rank_in_group} in group {self._group_name}"
        )
        metadata_tensor, metadata_tensor_size = self._object_to_tensor(metadata, "cpu")

        self._send(
            metadata_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=False,
        )
        self._send(
            metadata_tensor,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=False,
        )

        self._logger.debug(
            f"Sending list of {len(tensors)} tensors to Rank {dst_rank_in_group} in group {self._group_name}"
        )

        accel_sync_devices: list[torch.device] = []
        with self._track_payload_time(work=work):
            for tensor in cpu_tensors:
                last_work = self._send(
                    tensor,
                    device=CollectiveGroup.CPU,
                    comm_id=comm_id,
                    async_op=async_op,
                )
            if accel_tensors:
                # Handle CUDA tensor sending with IPC if the peer worker is on the same device
                check_cuda_device_result = self._check_same_device_with_peer()
                if check_cuda_device_result == 0:
                    last_work = self._send_tensor_list_to_uncertain_peer(
                        accel_tensors, comm_id, async_op
                    )
                    if not async_op:
                        accel_sync_devices = [t.device for t in accel_tensors]
                elif check_cuda_device_result == 1:
                    last_work = self._send_tensor_list_via_ipc(
                        accel_tensors, comm_id, async_op
                    )
                else:
                    for tensor in accel_tensors:
                        last_work = self._send(
                            tensor,
                            device=CollectiveGroup.ACCEL,
                            comm_id=comm_id,
                            async_op=async_op,
                        )
                    if not async_op:
                        accel_sync_devices = [t.device for t in accel_tensors]

        if accel_sync_devices:
            self._sync_devices_and_check_abort(accel_sync_devices)
        if async_op:
            return last_work

    def _recv_tensor_list(
        self,
        comm_id: int,
        work: Optional[AsyncFuncWork] = None,
    ) -> tuple[list[torch.Tensor], Any]:
        """Receive a list of tensors from the specified source address in the collective group.

        Args:
            comm_id (int): The ID for the recv operation.
            work (Optional[AsyncFuncWork]): If provided, payload-transfer time is
                attributed to this work.

        Returns:
            tuple[List[torch.Tensor], Any]: A tuple of the received list of tensors and the piggyback payload.

        """
        # Recv metadata of the list
        self._logger.debug(
            f"Receiving tensor list metadata from Rank {self._peer_rank} in group {self._group_name}"
        )
        metadata_size = torch.empty(1, dtype=torch.long, device="cpu")
        self._recv(metadata_size, CollectiveGroup.CPU, comm_id)
        metadata_tensor = torch.empty(
            metadata_size.item(), dtype=torch.uint8, device="cpu"
        )
        self._recv(metadata_tensor, CollectiveGroup.CPU, comm_id)
        metadata = self._tensor_to_object(metadata_tensor, metadata_size)
        self._logger.debug(
            f"Received metadata: {metadata} from Rank {self._peer_rank} in group {self._group_name}"
        )

        # Construct the tensors based on the metadata
        tensor_shapes = metadata["meta"]
        pb_data = metadata["pb"]
        cpu_tensor_mask = metadata["cpu_tensor_mask"]
        compression = metadata.get("compression")
        if compression is not None:
            if not isinstance(compression, TensorCompressionWireMetadata):
                raise ValueError("Invalid collective tensor compression metadata.")
            config = self._worker._tensor_compression_config
            if config is None or not config.enabled:
                raise ValueError(
                    "Received compressed tensors while tensor compression is disabled."
                )
            if compression.codec != config.codec:
                raise ValueError(
                    f"Received {compression.codec} tensors with {config.codec} configured."
                )
            compressed_numel = compression.compressed_numel
            if len(compressed_numel) != sum(cpu_tensor_mask):
                raise ValueError(
                    "Compression metadata does not match the CPU tensor count."
                )
            codec_provider = self._worker._get_tensor_codec_provider()
        else:
            compressed_numel = (None,) * sum(cpu_tensor_mask)
            codec_provider = None
        has_accel_tensor = any(not m for m in cpu_tensor_mask)

        tensors = [
            torch.empty(
                shape,
                dtype=dtype,
                device=(
                    "cpu"
                    if is_cpu
                    else Worker.torch_platform.current_device()
                    if has_accel_tensor and Worker.torch_platform is not None
                    else "cpu"
                ),
            )
            for (shape, dtype), is_cpu in zip(tensor_shapes, cpu_tensor_mask)
        ]

        # Recv the tensors
        self._logger.debug(
            f"Receiving {len(tensors)} tensors from Rank {self._peer_rank} in group {self._group_name}"
        )
        cpu_tensors: list[torch.Tensor] = []
        accel_entries: list[
            tuple[int, torch.Tensor, tuple[torch.Size, torch.dtype]]
        ] = []
        for idx, (tensor, is_cpu, shape_dtype) in enumerate(
            zip(tensors, cpu_tensor_mask, tensor_shapes)
        ):
            if is_cpu:
                cpu_tensors.append(tensor)
            else:
                accel_entries.append((idx, tensor, shape_dtype))

        with self._track_payload_time(work=work):
            for tensor, wire_numel in zip(cpu_tensors, compressed_numel):
                if wire_numel is None:
                    self._recv(tensor, CollectiveGroup.CPU, comm_id)
                    continue

                tensor_bytes = tensor.numel() * tensor.element_size()
                if type(wire_numel) is not int or not 0 < wire_numel < tensor_bytes:
                    raise ValueError("Invalid compressed tensor size in metadata.")

                buffer = self._worker._tensor_buffer_pool.try_acquire(wire_numel)
                wire_tensor = (
                    buffer.tensor[:wire_numel]
                    if buffer is not None
                    else torch.empty(wire_numel, dtype=torch.uint8, device="cpu")
                )
                decompressor = None
                try:
                    self._recv(wire_tensor, CollectiveGroup.CPU, comm_id)
                    decompressor = codec_provider.acquire_decompressor()
                    decompressor.decompress_into(
                        wire_tensor,
                        wire_numel,
                        tensor,
                    )
                finally:
                    if decompressor is not None:
                        codec_provider.release(decompressor)
                    if buffer is not None:
                        buffer.release()
            accel_sync_devices: list[torch.device] = []
            if has_accel_tensor:
                check_cuda_device_result = self._check_same_device_with_peer()
                if check_cuda_device_result == 0:
                    accel_shapes = [shape_dtype for _, _, shape_dtype in accel_entries]
                    received_accel_tensors = self._recv_tensor_list_to_uncertain_peer(
                        accel_shapes, comm_id
                    )
                    for (idx, _, _), tensor in zip(
                        accel_entries, received_accel_tensors
                    ):
                        tensors[idx] = tensor
                    accel_sync_devices = [t.device for t in received_accel_tensors]
                elif check_cuda_device_result == 1:
                    received_accel_tensors = self._recv_tensor_list_via_ipc(comm_id)
                    for (idx, _, _), tensor in zip(
                        accel_entries, received_accel_tensors
                    ):
                        tensors[idx] = tensor
                else:
                    for _, tensor, _ in accel_entries:
                        self._recv(tensor, CollectiveGroup.ACCEL, comm_id)
                    accel_sync_devices = [t.device for _, t, _ in accel_entries]
        if accel_sync_devices:
            self._sync_devices_and_check_abort(accel_sync_devices)
        return tensors, pb_data

    def _send_tensor_dict(
        self,
        tensor_dict: dict[str, torch.Tensor],
        comm_id: int,
        tensor_data: TensorData,
        async_op: bool = False,
        piggyback_payload: Optional[Any] = None,
        work: Optional[AsyncFuncWork] = None,
    ) -> Optional[AsyncWork]:
        """Send a dictionary of tensors to the specified destination address in the collective group.

        Args:
            tensor_dict (Dict[str, torch.Tensor]): The dictionary of tensors to send.
            comm_id (int): The ID for the send operation.
            tensor_data (TensorData): Pre-computed metadata from `_get_object_device_type`.
            async_op (bool): Whether to perform the operation asynchronously.
            piggyback_payload (Optional[Any]): The payload to piggyback on the send operation.
            work (Optional[AsyncFuncWork]): If provided, payload-transfer time is
                attributed to this work.

        Returns:
            Optional[AsyncWork]: If async_op is True, returns an AsyncWork object for the asynchronous operation. If async_op is False, returns None.

        """
        # Send keys
        keys = list(tensor_dict.keys())
        values = list(tensor_dict.values())
        keys = (keys, piggyback_payload)
        keys_tensor, key_tensor_size = self._object_to_tensor(keys, "cpu")
        self._logger.debug(
            f"Sending {len(keys)} keys to Rank {self._peer_rank} in group {self._group_name}"
        )
        self._send(
            key_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )
        self._send(
            keys_tensor,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )

        # Send values
        value_work = self._send_tensor_list(
            values,
            comm_id,
            tensor_data=tensor_data,
            async_op=async_op,
            work=work,
        )

        if async_op:
            return value_work

    def _recv_tensor_dict(
        self,
        comm_id: int,
        work: Optional[AsyncFuncWork] = None,
    ) -> tuple[dict[str, torch.Tensor], Any]:
        """Receive a dictionary of tensors from the specified source address in the collective group.

        Args:
            comm_id (int): The ID for the recv operation.
            work (Optional[AsyncFuncWork]): If provided, payload-transfer time is
                attributed to this work.

        Returns:
            tuple[Dict[str, torch.Tensor], Any]: A tuple of the received dictionary of tensors and the piggyback payload.

        """
        src_rank_in_group = self._peer_rank

        # Recv keys
        key_tensor_size = torch.empty(1, dtype=torch.long, device="cpu")
        self._recv(key_tensor_size, CollectiveGroup.CPU, comm_id)
        keys_tensor = torch.empty(
            key_tensor_size.item(), dtype=torch.uint8, device="cpu"
        )
        self._recv(keys_tensor, CollectiveGroup.CPU, comm_id)
        keys, pb_data = self._tensor_to_object(keys_tensor, key_tensor_size)
        self._logger.debug(
            f"Received {len(keys)} keys from Rank {src_rank_in_group} in group {self._group_name}"
        )

        # Recv values
        values, _ = self._recv_tensor_list(comm_id, work=work)
        assert len(keys) == len(values), (
            f"Received {len(values)} values but expected {len(keys)} keys from Rank {src_rank_in_group} in group {self._group_name}"
        )
        return dict(zip(keys, values)), pb_data

    def _send_tensor_dataclass(
        self,
        tensor_dataclass: Any,
        comm_id: int,
        tensor_data: TensorData,
        async_op: bool = False,
        piggyback_payload: Optional[Any] = None,
        work: Optional[AsyncFuncWork] = None,
    ):
        """Send a dataclass skeleton and its recursively nested tensors.

        Args:
            tensor_dataclass (Any): The dataclass with tensor fields to send.
            comm_id (int): The ID for the send operation.
            tensor_data (TensorData): Precomputed tensor placement and skeleton.
            async_op (bool): Whether to perform the operation asynchronously.
            piggyback_payload (Optional[Any]): Payload to piggyback with the skeleton.
            work (Optional[AsyncFuncWork]): If provided, payload-transfer time is
                attributed to this work.

        Returns:
            Optional[AsyncWork]: If async_op is True, returns an AsyncWork; otherwise None.
        """
        assert tensor_data.tensors_list is not None
        assert tensor_data.skeleton is not None
        flat_tensors = tensor_data.tensors_list

        # Send tensors independently from the lightweight nested skeleton.
        self._send_tensor_list(
            flat_tensors,
            comm_id,
            tensor_data=tensor_data,
            async_op=async_op,
            work=work,
        )
        return self._send_object(
            tensor_data.skeleton,
            comm_id=comm_id,
            async_op=async_op,
            piggyback_payload=piggyback_payload,
            work=work,
        )

    def _recv_tensor_dataclass(
        self,
        comm_id: int,
        work: Optional[AsyncFuncWork] = None,
    ) -> tuple[Any, Any]:
        r"""Receive a dataclass skeleton and its recursively nested tensors.

        Mirrors `_send_tensor_dataclass`:
        1) Receive the flat tensor list.
        2) Receive the skeleton and restore its tensor placeholders.
        """
        flat_tensors, _ = self._recv_tensor_list(comm_id, work=work)
        skeleton, pb_data = self._recv_object(comm_id, work=work)
        dataclass_obj = unpack_dataclass_tensors(skeleton, flat_tensors)
        return dataclass_obj, pb_data

    def _broadcast_tensor_dataclass(
        self,
        tensor_dataclass: Optional[Any],
        comm_id: int,
        src_rank: int,
        options: Optional[CollectiveGroupOptions] = None,
        work: Optional[AsyncFuncWork] = None,
    ) -> Any:
        """Broadcast a dataclass with tensor fields (tensor, list, or dict of tensors) from src_rank to all ranks.

        On the source rank:
            - `tensor_dataclass` must be the actual dataclass instance.
        On other ranks:
            - `tensor_dataclass` must be None.
        """
        if self._rank == src_rank:
            skeleton, flat_tensors = pack_dataclass_tensors(tensor_dataclass)
        else:
            flat_tensors = None
            skeleton = None

        recv_flat_tensors = self._broadcast_tensor_list(
            flat_tensors,
            comm_id=comm_id,
            src_rank=src_rank,
            options=options,
            work=work,
        )
        recv_skeleton = self._broadcast_object(
            skeleton, comm_id=comm_id, src_rank=src_rank, work=work
        )
        return unpack_dataclass_tensors(recv_skeleton, recv_flat_tensors)

    def _send_object(
        self,
        object: Any,
        comm_id: int = 0,
        async_op: bool = False,
        piggyback_payload: Optional[Any] = None,
        work: Optional[AsyncFuncWork] = None,
    ):
        """Send an object to the specified destination address in the collective group. The object can be any Python object that can be serialized into a tensor. Objects are always sent via CPU tensor.

        Args:
            object (Any): The object to send.
            comm_id (int): The ID for the send operation.
            async_op (bool): Whether to perform the operation asynchronously.
            piggyback_payload (Optional[Any]): The payload to piggyback on the send operation.
            work (Optional[AsyncFuncWork]): If provided, payload-transfer time is
                attributed to this work.

        Returns:
            Optional[AsyncWork]: If async_op is True, returns an AsyncWork object for the asynchronous operation. If async_op is False, returns None.

        """
        self._logger.debug(
            f"Sending object to Rank {self._peer_rank} in group {self._group_name}"
        )
        object = (object, piggyback_payload)
        object_tensor, object_tensor_size = self._object_to_tensor(object, "cpu")
        self._send(
            object_tensor_size,
            device=CollectiveGroup.CPU,
            comm_id=comm_id,
            async_op=async_op,
        )
        with self._track_payload_time(work=work):
            object_work = self._send(
                object_tensor,
                device=CollectiveGroup.CPU,
                comm_id=comm_id,
                async_op=async_op,
            )
        if async_op:
            return object_work

    def _recv_object(
        self,
        comm_id: int,
        work: Optional[AsyncFuncWork] = None,
    ) -> tuple[Any, Any]:
        """Receive an object from the specified source address in the collective group.

        Args:
            comm_id (int): The ID for the recv operation.
            work (Optional[AsyncFuncWork]): If provided, payload-transfer time is
                attributed to this work.

        Returns:
            tuple[Any, Any]: A tuple of the received object and the piggyback payload.

        """
        object_size = torch.empty(1, dtype=torch.long, device="cpu")
        self._recv(object_size, CollectiveGroup.CPU, comm_id)
        object_tensor = torch.empty(object_size.item(), dtype=torch.uint8, device="cpu")
        with self._track_payload_time(work=work):
            self._recv(object_tensor, CollectiveGroup.CPU, comm_id)
        return self._tensor_to_object(object_tensor, object_size)

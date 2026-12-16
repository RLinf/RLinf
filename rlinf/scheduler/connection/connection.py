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

"""Peer-to-peer and collective connection over the dual-plane transport.

Shared by cluster worker groups (negotiated via :class:`ClusterRendezvous`)
and HTTP server/client pairs (negotiated via :mod:`.http`). Nested payloads
mixing CPU tensors, accelerator tensors, NumPy arrays, and Python values are
split in one pass and routed across the CPU and accelerator planes.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import math
import select
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from queue import Empty, Queue
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.distributed as dist

from ..hardware import AcceleratorType, AcceleratorUtil, DeviceIpcRuntime
from ..trace import emit_scheduler_trace
from ..transport import (
    AccelPlane,
    BinaryFrameCodec,
    BufferLease,
    TensorCompressionWireMetadata,
    Transport,
    TransportError,
)
from .async_work import (
    AsyncCollWork,
    AsyncFuncWork,
    AsyncWork,
    AsyncWorkRetryInterrupted,
    PeerCommunicationError,
)
from .spec import ConnectionOptions, ConnectionSpec

if TYPE_CHECKING:
    from ..worker import WorkerAddress
    from .rendezvous import ClusterRendezvous


class _ActiveWorkContext(threading.local):
    """Per-thread active :class:`AsyncFuncWork` and pinned :class:`Transport` handles."""

    def __init__(self) -> None:
        self.work: Optional[AsyncFuncWork] = None
        self.pinned_transports: dict[int, Any] = {}


_ACTIVE_WORK_CTX = _ActiveWorkContext()

_SLAB_ALIGN: int = 16
_ACCEL_COALESCE_CHUNK_BYTES: int = 64 * 1024 * 1024
_SHM_SLAB_CHUNK_BYTES: int = 16 * 1024 * 1024
_DEVICE_IPC_SLAB_BYTES: int = 32 * 1024 * 1024
_PIPELINE_DEPTH: int = 2


def _as_contiguous_u8(tensor: torch.Tensor) -> torch.Tensor:
    """Return a flat contiguous ``uint8`` view of ``tensor``'s raw bytes."""
    base = tensor.detach().resolve_conj().resolve_neg()
    contig = base if base.is_contiguous() else base.contiguous()
    return contig.reshape(-1).view(torch.uint8)


def _pack_slab_cat(
    entries: Sequence[tuple[int, int, int]],
    tensors: Sequence[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Pack ``entries`` into one 16B-aligned uint8 slab via a single fused ``torch.cat``."""
    parts: list[torch.Tensor] = []
    pad_cache: dict[int, torch.Tensor] = {}
    cur_off = 0
    for idx, aligned_off, nbytes in entries:
        gap = aligned_off - cur_off
        if gap > 0:
            pad = pad_cache.get(gap)
            if pad is None:
                pad = torch.empty((gap,), dtype=torch.uint8, device=device)
                pad_cache[gap] = pad
            parts.append(pad)
        u8 = _as_contiguous_u8(tensors[idx])
        if u8.device != device:
            u8 = u8.to(device)
        parts.append(u8)
        cur_off = aligned_off + nbytes
    return torch.cat(parts)


def _copy_u8_pairs_batched(dsts: list[torch.Tensor], srcs: list[torch.Tensor]) -> None:
    """Copy same-device uint8 tensor pairs in one fused ``_foreach_copy_`` launch."""
    if not dsts:
        return
    if len(dsts) == 1:
        dsts[0].copy_(srcs[0])
        return
    try:
        torch._foreach_copy_(dsts, srcs)
    except RuntimeError:
        for dst, src in zip(dsts, srcs):
            dst.copy_(src)


def _unpack_slab_batched(
    slab: torch.Tensor,
    entries: Sequence[tuple[int, int, int]],
    specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
    target_device: torch.device,
    results: list[Optional[torch.Tensor]],
) -> None:
    """Unpack ``entries`` out of ``slab`` into independent tensors via batched copy."""
    batch_dsts: list[torch.Tensor] = []
    batch_srcs: list[torch.Tensor] = []
    with torch.no_grad():
        for idx, off, nbytes in entries:
            shape, dtype = specs[idx]
            src_u8 = slab[off : off + nbytes]
            existing = results[idx]
            if existing is None:
                dst = torch.empty(shape, dtype=dtype, device=target_device)
                results[idx] = dst
                batch_dsts.append(dst.reshape(-1).view(torch.uint8))
                batch_srcs.append(src_u8)
            elif (
                existing.device == slab.device
                and existing.is_contiguous()
                and not existing.is_conj()
                and not existing.is_neg()
            ):
                batch_dsts.append(existing.detach().reshape(-1).view(torch.uint8))
                batch_srcs.append(src_u8)
            else:
                existing.copy_(src_u8.view(dtype).reshape(shape))
        _copy_u8_pairs_batched(batch_dsts, batch_srcs)


def _plan_accel_chunks(
    specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
    max_chunk_bytes: int,
) -> list[tuple[str, Any, int]]:
    """Deterministically pack tensor specs into direct transfers and 16B-aligned slabs.

    Zero-byte tensors are omitted (reconstructed locally on receiver). Any
    oversized tensor (``nbytes > max_chunk_bytes``) or lone packable tensor
    emits ``("direct", idx, nbytes)`` to preserve zero-copy single-tensor paths;
    two or more packable tensors emit ``("slab", [(idx, off, nbytes), ...], total)``.
    """
    chunks: list[tuple[str, Any, int]] = []
    slab_entries: list[tuple[int, int, int]] = []
    slab_offset = 0

    def _flush_slab() -> None:
        nonlocal slab_entries, slab_offset
        if not slab_entries:
            return
        if len(slab_entries) == 1:
            idx, _, nbytes = slab_entries[0]
            chunks.append(("direct", idx, nbytes))
        else:
            chunks.append(("slab", slab_entries, slab_offset))
        slab_entries = []
        slab_offset = 0

    for idx, (shape, dtype) in enumerate(specs):
        nbytes = math.prod(shape) * dtype.itemsize
        if nbytes == 0:
            continue
        if nbytes > max_chunk_bytes:
            chunks.append(("direct", idx, nbytes))
            continue
        aligned_off = (slab_offset + _SLAB_ALIGN - 1) & ~(_SLAB_ALIGN - 1)
        if slab_entries and aligned_off + nbytes > max_chunk_bytes:
            _flush_slab()
            aligned_off = 0
        slab_entries.append((idx, aligned_off, nbytes))
        slab_offset = aligned_off + nbytes

    _flush_slab()
    return chunks


def _plan_byte_stream_chunks(
    specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
    chunk_bytes: int,
) -> list[tuple[int, list[tuple[int, int, int, int]]]]:
    """Deterministically slice and pack tensor specs into fixed-cap byte chunks.

    Each returned item is ``(chunk_nbytes, ops)`` where every op is
    ``(tensor_idx, tensor_byte_off, chunk_byte_off, copy_nbytes)``. Tensors
    larger than ``chunk_bytes`` span consecutive chunks; small tensors pack
    into the same chunk with 16-byte aligned offsets.
    """
    chunks: list[tuple[int, list[tuple[int, int, int, int]]]] = []
    ops: list[tuple[int, int, int, int]] = []
    chunk_off = 0

    for idx, (shape, dtype) in enumerate(specs):
        nbytes = math.prod(shape) * dtype.itemsize
        if nbytes == 0:
            continue
        t_off = 0
        while t_off < nbytes:
            if chunk_off > 0:
                aligned_off = (chunk_off + _SLAB_ALIGN - 1) & ~(_SLAB_ALIGN - 1)
                if aligned_off >= chunk_bytes:
                    chunks.append((chunk_off, ops))
                    ops = []
                    chunk_off = 0
                else:
                    chunk_off = aligned_off
            take = min(nbytes - t_off, chunk_bytes - chunk_off)
            ops.append((idx, t_off, chunk_off, take))
            t_off += take
            chunk_off += take
            if chunk_off >= chunk_bytes:
                chunks.append((chunk_off, ops))
                ops = []
                chunk_off = 0

    if ops:
        chunks.append((chunk_off, ops))
    return chunks


@dataclass
class _DeviceIpcSlabSession:
    """Persistent double-buffered raw device-IPC slab state owned by a Connection."""

    role: str
    runtime: DeviceIpcRuntime
    device: torch.device
    slab_bytes: int
    slabs: list[tuple[int, bytes]]
    closed: bool = False

    def close(self) -> None:
        """Release imported or exported device IPC slabs idempotently."""
        if self.closed:
            return
        self.closed = True
        slabs = self.slabs
        self.slabs = []
        for dev_ptr, key in slabs:
            with contextlib.suppress(Exception):
                if self.role == "rx":
                    self.runtime.close_imported_slab(key)
                else:
                    self.runtime.free_exported_slab(dev_ptr, key)


class ConnectionWorkQueue:
    """Dedicated FIFO thread queue for asynchronous connection operations."""

    SEND: int = 0
    RECV: int = 1
    BROADCAST: int = 2
    _SHUTDOWN_SENTINEL: Any = object()
    WorkQueueItem = tuple[AsyncFuncWork, int, Optional[Any]]

    def __init__(
        self,
        comm_type: int,
        logger: logging.Logger,
        *,
        has_accelerator: bool = False,
        torch_platform: Any = None,
    ) -> None:
        """Start the background queue thread for one communication direction."""
        self._accel_streams: dict[int, Any] = {}
        self._has_accelerator = has_accelerator
        self._torch_platform = torch_platform
        self._work_queue: Queue[tuple[Any, int, Any]] = Queue()
        self._work_done = True
        self._closed = False
        self._shutting_down = False
        self._retrying = False
        self._exited = False
        self._active_item: Optional[ConnectionWorkQueue.WorkQueueItem] = None
        self._requeue_items: list[ConnectionWorkQueue.WorkQueueItem] = []
        self._type = comm_type
        self._logger = logger
        self._lock = threading.Lock()
        self._idle_cond = threading.Condition(self._lock)
        self._thread = threading.Thread(target=self._run_queue, daemon=True)
        self._thread.start()

    @property
    def done(self) -> bool:
        """Return whether every enqueued operation has finished."""
        return self._work_done

    @property
    def shutting_down(self) -> bool:
        """Return whether this queue has entered failure/close shutdown."""
        with self._lock:
            return self._shutting_down or self._closed

    def mark_retrying(self) -> None:
        """Signal that the active work item hit a retryable transport error."""
        with self._idle_cond:
            self._retrying = True
            self._idle_cond.notify_all()

    def wait_idle(self) -> None:
        """Block without spinning until all previously enqueued work completes.

        Raises :class:`RuntimeError` if the queue is closed, or
        :class:`TransportError` if the queue entered shutdown or an active async
        work item entered retry so synchronous callers release ``Worker._comm_lock``
        and let peer-death recovery reset the connection instead of deadlocking.
        """
        with self._idle_cond:
            while not self._work_done:
                if self._closed:
                    raise RuntimeError("ConnectionWorkQueue is closed.")
                if self._shutting_down:
                    raise TransportError(
                        "Connection work queue entered shutdown while waiting for prior async work."
                    )
                if self._retrying:
                    raise TransportError(
                        "Prior async work on connection queue is retrying after transport failure."
                    )
                self._idle_cond.wait()
            if self._closed:
                raise RuntimeError("ConnectionWorkQueue is closed.")
            if self._shutting_down:
                raise TransportError(
                    "Connection work queue entered shutdown while waiting for prior async work."
                )

    def enqueue(
        self,
        work: AsyncFuncWork,
        comm_id: int,
        event: Optional[Any] = None,
        on_accepted: Optional[Callable[[int], None]] = None,
    ) -> None:
        """Enqueue ``work`` for sequential execution on the queue thread."""
        with self._lock:
            if self._closed:
                raise RuntimeError("ConnectionWorkQueue is closed.")
            if self._shutting_down:
                raise TransportError(
                    f"ConnectionWorkQueue is shutting down; cannot enqueue work {comm_id}."
                )
            if on_accepted is not None:
                on_accepted(comm_id)
            self._work_done = False
            work._should_abort_retry = lambda: self.shutting_down
            self._work_queue.put((work, comm_id, event))

    def enqueue_or_defer(
        self,
        work: AsyncFuncWork,
        comm_id: int,
        event: Optional[Any] = None,
        on_accepted: Optional[Callable[[int], None]] = None,
    ) -> bool:
        """Enqueue ``work`` or preserve it for replay if this queue is shutting down.

        Raises :class:`RuntimeError` if the queue is permanently closed and
        :class:`TransportError` if the queue has already shut down and exited.
        Never settles ``work`` while holding queue locks.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("ConnectionWorkQueue is closed.")
            if self._shutting_down:
                if not self._exited:
                    if on_accepted is not None:
                        on_accepted(comm_id)
                    self._requeue_items.append((work, comm_id, event))
                    return True
                raise TransportError(
                    "ConnectionWorkQueue shut down before late work could be replayed."
                )
            if on_accepted is not None:
                on_accepted(comm_id)
            self._work_done = False
            work._should_abort_retry = lambda: self.shutting_down
            self._work_queue.put((work, comm_id, event))
            return True

    def begin_shutdown(self, *, permanent: bool = False) -> threading.Thread:
        """Mark the queue shutting down, drain pending items, and enqueue sentinel."""
        with self._idle_cond:
            if permanent:
                self._closed = True
            if not self._shutting_down:
                self._shutting_down = True
                self._requeue_items = []
                while True:
                    try:
                        item = self._work_queue.get_nowait()
                        if (
                            item[0] is not ConnectionWorkQueue._SHUTDOWN_SENTINEL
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
                self._work_queue.put((ConnectionWorkQueue._SHUTDOWN_SENTINEL, -1, None))
                self._idle_cond.notify_all()
            elif permanent:
                self._idle_cond.notify_all()
            return self._thread

    def _pop_unsettled_locked(self) -> list[WorkQueueItem]:
        """Return queued and currently-running items while holding ``self._lock``."""
        pending = [item for item in self._requeue_items if not item[0].done()]
        self._requeue_items = []
        if self._active_item is not None and not self._active_item[0].done():
            pending.append(self._active_item)
        pending.sort(key=lambda item: item[1])
        return pending

    def finish_shutdown(
        self,
        thread: threading.Thread,
        timeout: float = 5.0,
        return_pending_on_timeout: bool = False,
    ) -> tuple[bool, list[WorkQueueItem]]:
        """Join the queue thread after :meth:`begin_shutdown` and collect replay items."""
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=timeout)
        with self._lock:
            if not self._exited:
                if return_pending_on_timeout:
                    return False, self._pop_unsettled_locked()
                return False, []
            replay_items = sorted(self._requeue_items, key=lambda item: item[1])
            self._requeue_items = []
        return True, replay_items

    def discard_and_shutdown(
        self,
        timeout: float = 5.0,
        return_pending_on_timeout: bool = False,
    ) -> tuple[bool, list[WorkQueueItem]]:
        """Stop the worker thread and return pending/interrupted work for replay."""
        thread = self.begin_shutdown()
        return self.finish_shutdown(
            thread,
            timeout=timeout,
            return_pending_on_timeout=return_pending_on_timeout,
        )

    def close(self) -> list[WorkQueueItem]:
        """Stop the background worker thread idempotently and return any unfinished items."""
        with self._idle_cond:
            if self._closed:
                return []
            self._closed = True
            self._shutting_down = True
            while True:
                try:
                    item = self._work_queue.get_nowait()
                    if (
                        item[0] is not ConnectionWorkQueue._SHUTDOWN_SENTINEL
                        and not item[0].done()
                    ):
                        self._requeue_items.append(item)
                except Empty:
                    break
            self._work_queue.put((ConnectionWorkQueue._SHUTDOWN_SENTINEL, -1, None))
            self._idle_cond.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)
        with self._lock:
            if not self._exited:
                return self._pop_unsettled_locked()
            drained = sorted(self._requeue_items, key=lambda item: item[1])
            self._requeue_items = []
            return drained

    def _run_queue(self) -> None:
        try:
            while True:
                work: Optional[AsyncFuncWork] = None
                comm_id: int = -1
                event: Optional[Any] = None
                with self._idle_cond:
                    if self._shutting_down:
                        return
                    try:
                        work, comm_id, event = self._work_queue.get(block=False)
                    except Empty:
                        self._work_done = True
                        self._idle_cond.notify_all()
                        work = None
                    else:
                        if work is ConnectionWorkQueue._SHUTDOWN_SENTINEL:
                            return
                        if work.done():
                            work = None
                            continue
                        self._active_item = (work, comm_id, event)

                if work is None:
                    work, comm_id, event = self._work_queue.get()
                    if work is ConnectionWorkQueue._SHUTDOWN_SENTINEL:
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
                    stream = None
                    stream_ctx: Any = nullcontext()
                    if self._has_accelerator and self._torch_platform is not None:
                        work._torch_platform = self._torch_platform
                        if self._torch_platform.is_initialized():
                            dev_idx = work._accel_device_index
                            if dev_idx is None:
                                dev_idx = int(self._torch_platform.current_device())
                            else:
                                self._torch_platform.set_device(dev_idx)
                            stream = self._accel_streams.get(dev_idx)
                            if stream is None:
                                stream = self._torch_platform.Stream(device=dev_idx)
                                self._accel_streams[dev_idx] = stream
                            stream_ctx = self._torch_platform.stream(stream)

                    with stream_ctx:
                        if event is not None and stream is not None:
                            event.wait(stream)
                        direction = (
                            "send"
                            if self._type == ConnectionWorkQueue.SEND
                            else "recv"
                            if self._type == ConnectionWorkQueue.RECV
                            else "broadcast"
                        )
                        self._logger.debug(f"Async {direction} ID {comm_id} begins")
                        try:
                            work(None)
                            with self._idle_cond:
                                self._retrying = False
                        except AsyncWorkRetryInterrupted:
                            with self._lock:
                                if not work.done():
                                    self._requeue_items.append((work, comm_id, event))
                            self._logger.debug(
                                "Async %s ID %s interrupted for replay",
                                direction,
                                comm_id,
                            )
                        self._logger.debug(f"Async {direction} ID {comm_id} done")
                finally:
                    with self._lock:
                        self._active_item = None
                    work = None
                    event = None
        finally:
            with self._idle_cond:
                self._active_item = None
                self._exited = True
                self._work_done = True
                self._accel_streams.clear()
                self._idle_cond.notify_all()


class Connection:
    """Unified P2P and N-rank connection over dual-plane :class:`Transport`.

    Construct directly with a :class:`ConnectionSpec` and connected ``dist.Store``
    for standalone/HTTP 2-rank channels, or via :meth:`from_rendezvous` inside a
    Ray :class:`Worker`.
    """

    CPU: str = "cpu"
    TAG_BARE_TENSOR: int = 0
    TAG_STRUCTURED: int = 1
    POOL_SIZE: int = 1

    def __init__(
        self,
        spec: Optional[ConnectionSpec],
        *,
        rank: int = -1,
        store: Optional[dist.Store] = None,
        timeout: Optional[timedelta] = None,
        handshake_timeout: Optional[timedelta] = None,
        options: Optional[ConnectionOptions] = None,
        local_device: Optional[torch.device | str] = None,
        small_accel_inline_bytes: int = 0,
        require_contiguous: bool = True,
        codec: Optional[BinaryFrameCodec] = None,
        logger: Optional[logging.Logger] = None,
        # Optional cluster-worker bindings supplied by from_rendezvous():
        name: Optional[str] = None,
        rendezvous: Optional[ClusterRendezvous] = None,
        worker_addresses: Optional[list[WorkerAddress]] = None,
        cur_worker_address: Optional[WorkerAddress] = None,
        worker: Optional[Any] = None,
        sub_connection_factory: Optional[Callable[..., Connection]] = None,
        start_work_queues: bool = True,
        abort_event: Optional[threading.Event] = None,
    ) -> None:
        """Initialize a :class:`Connection`.

        When ``spec`` and ``store`` are provided (standalone / HTTP 2-rank mode),
        the underlying :class:`Transport` initializes immediately with zero Ray
        involvement. When created via :meth:`from_rendezvous`, initialization is
        deferred until the first send/recv/broadcast.
        """
        self._spec = spec
        self._name = name or (spec.name if spec is not None else "")
        self._rank = rank
        self._peer_rank = 1 if rank == 0 else 0
        self._rendezvous = rendezvous
        self._worker_addresses = (
            worker_addresses
            if worker_addresses is not None
            else (
                [p.address for p in spec.peers if p.address is not None]
                if spec is not None
                else []
            )
        )
        self._cur_worker_address = cur_worker_address
        self._worker = worker
        self._sub_connection_factory = sub_connection_factory
        self._local_device = (
            torch.device(local_device) if local_device is not None else None
        )
        self._small_accel_inline_bytes = small_accel_inline_bytes
        self._require_contiguous = require_contiguous
        self._default_options = options or (spec.options if spec is not None else None)
        self._timeout = timeout or timedelta(seconds=60)
        self._logger = logger or logging.getLogger(self._name or __name__)
        # Lock hierarchy (strictly acyclic):
        # _reset_lock -> _lock -> _state_trace_lock -> _queue_lock -> wq._lock.
        self._reset_lock = threading.Lock()
        self._lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._state_trace_lock = threading.Lock()
        self._queue_lock = threading.Lock()
        # Leaf lock (strictly after wq._lock) tracking traced async works until
        # their wq_settle trace has been emitted so pg_shutdown_complete never races.
        self._traced_works_lock = threading.Lock()
        self._traced_works_cond = threading.Condition(self._traced_works_lock)
        self._inflight_traced_works: dict[tuple[str, int], AsyncFuncWork] = {}
        self._aborted_event = threading.Event()
        self._initialized_epoch: Optional[int] = None
        self._reset_gen: int = 0
        self._reset_in_progress: bool = False
        self._resetting_count: int = 0
        self._shut_down: bool = False
        self._shutdown_trace_emitted: bool = False
        self._pending_reset_enqueues: dict[
            tuple[str, int], list[ConnectionWorkQueue.WorkQueueItem]
        ] = {}
        self._closed = False
        self._start_work_queues = start_work_queues
        # Cluster worker P2P/broadcast waits for a receiver delivery ACK so a
        # send cannot silently succeed into a dying peer's kernel socket buffer.
        # HTTP 2-rank Connections already have an application-level reply RTT.
        self._require_delivery_ack = rendezvous is not None

        self._wire_codec = codec or BinaryFrameCodec(compression="none")
        self._strict_meta_codec = BinaryFrameCodec(
            compression="none", strict_types=True
        )

        self._transport: Optional[Transport] = None
        self._net_emu_manager: Any = None
        if worker is not None:
            from ..cluster import Cluster, ClusterEnvVar
            from ..manager import NetEmulationManager

            self._timeout = Cluster.get_collective_timeout()
            if Cluster.get_sys_env_var(ClusterEnvVar.NET_EMULATION, "0") == "1":
                self._net_emu_manager = NetEmulationManager.get_proxy()

        self._ipc_sub_connections: dict[tuple[int, int], Connection] = {}
        self._diff_dev_broadcast_sub_connections: dict[int, tuple[Connection, int]] = {}
        self._cpu_shm_pinned_buffers: dict[tuple[str, int], list[torch.Tensor]] = {}
        self._device_ipc_sessions: dict[
            tuple[str, int, int], _DeviceIpcSlabSession
        ] = {}
        self._device_ipc_slab_disabled: bool = False

        self._send_comm_id_iter = itertools.count()
        self._next_send_comm_id: int = 0
        self._recv_comm_id_iter = itertools.count()
        self._next_recv_comm_id: int = 0
        self._broadcast_comm_id_iter = itertools.count()

        self._send_work_queues: list[ConnectionWorkQueue] = []
        self._recv_work_queues: list[ConnectionWorkQueue] = []
        self._collective_work_queues: list[ConnectionWorkQueue] = []
        self._direction_failures: dict[str, Optional[Exception]] = {
            "send": None,
            "recv": None,
        }
        self._reset_work_queues()

        if self._spec is not None and store is not None:
            transport = self._bind_spec_and_transport(self._spec)
            transport.init(
                store=store,
                timeout=self._timeout,
                handshake_timeout=handshake_timeout,
                options=self._default_options,
                abort_event=abort_event,
            )
        elif self._spec is not None:
            self._bind_spec_and_transport(self._spec)

    @classmethod
    def from_rendezvous(
        cls,
        *,
        spec: Optional[ConnectionSpec],
        rendezvous: ClusterRendezvous,
        name: str,
        worker_addresses: list[WorkerAddress],
        cur_worker_address: WorkerAddress,
        worker: Any,
        sub_connection_factory: Callable[..., Connection],
        start_work_queues: bool = True,
    ) -> Connection:
        """Create a lazy cluster :class:`Connection` backed by :class:`ClusterRendezvous`."""
        return cls(
            spec=spec,
            name=name,
            rendezvous=rendezvous,
            worker_addresses=worker_addresses,
            cur_worker_address=cur_worker_address,
            worker=worker,
            sub_connection_factory=sub_connection_factory,
            logger=logging.getLogger(cur_worker_address.get_name()),
            start_work_queues=start_work_queues,
        )

    @property
    def name(self) -> str:
        """Return the logical connection name."""
        return self._name

    @property
    def spec(self) -> Optional[ConnectionSpec]:
        """Return the resolved :class:`ConnectionSpec`, if bound."""
        return self._spec

    @property
    def rank(self) -> int:
        """Return this process's rank within the connection."""
        return self._rank

    @property
    def transport(self) -> Optional[Transport]:
        """Return the underlying :class:`Transport`, if initialized."""
        return self._transport

    def _torch_platform(self) -> Any:
        if not self._has_local_accelerator():
            return None
        if self._worker is not None:
            return self._worker.torch_platform
        dev_type = (
            self._local_device.type
            if self._local_device is not None and self._local_device.type != "cpu"
            else AccelPlane.current_device_type()
        )
        return AccelPlane.torch_platform_for(dev_type) if dev_type else None

    def _accel_device_type(self) -> str:
        if self._worker is not None:
            return self._worker.torch_device_type
        if self._local_device is not None and self._local_device.type != "cpu":
            return self._local_device.type
        return AccelPlane.current_device_type() or "cuda"

    def _resolve_recv_accel_device(self) -> torch.device:
        if self._local_device is not None:
            return self._local_device
        if self._worker is not None:
            if not self._worker.has_accelerator:
                return torch.device("cpu")
            return torch.device(
                f"{self._worker.torch_device_type}:{self._worker.torch_platform.current_device()}"
            )
        dev_type = AccelPlane.current_device_type()
        if dev_type is not None:
            platform = AccelPlane.torch_platform_for(dev_type)
            idx = platform.current_device() if platform is not None else 0
            return torch.device(f"{dev_type}:{idx}")
        return torch.device("cpu")

    def _has_local_accelerator(self) -> bool:
        if self._worker is not None:
            return bool(self._worker.has_accelerator)
        if self._local_device is not None:
            return self._local_device.type != "cpu"
        return AccelPlane.accelerator_available()

    def _get_accelerator_device_identity(self, device: torch.device | int) -> str:
        """Return a stable physical identity for comparing accelerator devices across peers."""
        platform = self._torch_platform()
        if platform is not None:
            if isinstance(device, torch.device):
                device_idx = device.index
            else:
                device_idx = int(device)
            if device_idx is None:
                device_idx = platform.current_device()
            properties = platform.get_device_properties(device_idx)
            device_uuid = getattr(properties, "uuid", None)
            if device_uuid is not None:
                return str(device_uuid)
            if self._worker is not None:
                global_ids = self._worker.global_accelerator_ids
                if 0 <= int(device_idx) < len(global_ids):
                    return str(global_ids[int(device_idx)])
            return str(device_idx)
        return str(device)

    def _reset_work_queues(self) -> None:
        """Create fresh work queues and clear per-direction failure markers."""
        has_accel = self._has_local_accelerator()
        torch_platform = self._torch_platform() if has_accel else None
        if self._start_work_queues:
            self._send_work_queues = [
                ConnectionWorkQueue(
                    ConnectionWorkQueue.SEND,
                    self._logger,
                    has_accelerator=has_accel,
                    torch_platform=torch_platform,
                )
                for _ in range(Connection.POOL_SIZE)
            ]
            self._recv_work_queues = [
                ConnectionWorkQueue(
                    ConnectionWorkQueue.RECV,
                    self._logger,
                    has_accelerator=has_accel,
                    torch_platform=torch_platform,
                )
                for _ in range(Connection.POOL_SIZE)
            ]
            self._collective_work_queues = [
                ConnectionWorkQueue(
                    ConnectionWorkQueue.BROADCAST,
                    self._logger,
                    has_accelerator=has_accel,
                    torch_platform=torch_platform,
                )
                for _ in range(Connection.POOL_SIZE)
            ]
        else:
            self._send_work_queues = []
            self._recv_work_queues = []
            self._collective_work_queues = []
        self._direction_failures = {
            "send": None,
            "recv": None,
        }

    def _bind_spec_and_transport(self, spec: ConnectionSpec) -> Transport:
        self._spec = spec
        if self._cur_worker_address is not None:
            self._rank = spec.rank_of(self._cur_worker_address.get_name())
        elif self._rank < 0:
            raise ValueError(
                f"Connection {spec.name!r} requires explicit rank when created without cur_worker_address."
            )
        self._peer_rank = 1 if self._rank == 0 else 0
        if self._transport is None:
            self._transport = Transport(
                rank=self._rank,
                num_channels=Connection.POOL_SIZE,
                spec=spec,
                codec=self._wire_codec,
                logger=self._logger,
            )
        return self._transport

    def _emit_trace(self, event: str, **fields: Any) -> None:
        """Emit a scheduler verification trace event for cluster-bound connections."""
        if self._cur_worker_address is not None:
            emit_scheduler_trace(event, **fields)

    def _clear_abort_if_idle(self) -> None:
        """Clear ``_aborted_event`` under ``_queue_lock`` only when no reset/shutdown is active."""
        with self._queue_lock:
            if not self._shut_down and not self._closed and self._resetting_count == 0:
                self._aborted_event.clear()

    def _is_transport_ready_locked(self) -> bool:
        """Return True when the active transport is committed and un-aborted."""
        with self._state_trace_lock:
            t = self._transport
            if t is None or not t.is_initialized or t.is_aborted:
                return False
            if self._aborted_event.is_set():
                return False
            if self._rendezvous is not None and self._initialized_epoch is None:
                return False
            return True

    @contextmanager
    def _bind_active_work(self, work: Optional[AsyncFuncWork]):
        """Bind ``work`` to this thread and pin any transport it initializes."""
        prev_work = _ACTIVE_WORK_CTX.work
        prev_pinned = _ACTIVE_WORK_CTX.pinned_transports
        _ACTIVE_WORK_CTX.work = work
        _ACTIVE_WORK_CTX.pinned_transports = {}
        try:
            yield
        finally:
            _ACTIVE_WORK_CTX.work = prev_work
            _ACTIVE_WORK_CTX.pinned_transports = prev_pinned

    def _raise_if_active_work_settled(self) -> None:
        """Stop a detached timed-out thread before it touches a replacement transport."""
        active_work = _ACTIVE_WORK_CTX.work
        if active_work is not None and active_work.done():
            raise TransportError(
                f"Connection {self._name!r} work was already settled before wire transfer."
            )

    def _get_ready_transport(self) -> Transport:
        """Return the committed, un-aborted transport or raise retryable ``TransportError``."""
        self._raise_if_active_work_settled()
        pinned = _ACTIVE_WORK_CTX.pinned_transports.get(id(self))
        with self._state_trace_lock:
            t = self._transport
            ready = (
                t is not None
                and (pinned is None or t is pinned)
                and t.is_initialized
                and not t.is_aborted
                and not self._aborted_event.is_set()
                and (self._rendezvous is None or self._initialized_epoch is not None)
            )
        if not ready or t is None:
            raise TransportError(
                f"Connection {self._name!r} is not initialized or was reset."
            )
        return t

    def _get_ready_spec(self) -> ConnectionSpec:
        """Snapshot ``_spec`` or raise retryable ``TransportError`` if reset concurrently."""
        with self._state_trace_lock:
            spec = self._spec
        if spec is None:
            raise TransportError(
                f"Connection {self._name!r} metadata was reset concurrently."
            )
        return spec

    def _sync_and_check_abort(self, device: torch.device) -> None:
        """Synchronize the device stream once and verify the active transport was not aborted."""
        self._get_ready_transport().sync_and_check_abort(device)

    def is_transport_broken(self) -> bool:
        """Return whether the bound transport is aborted or has failed sockets."""
        with self._state_trace_lock:
            transport = self._transport
        return transport is not None and (transport.is_broken or transport.is_aborted)

    def _clear_local_state(self) -> None:
        """Clear local spec/transport/epoch under ``_lock`` + ``_state_trace_lock`` for retry."""
        with self._lock:
            with self._state_trace_lock:
                self._reset_gen += 1
                self._spec = None
                self._transport = None
                self._initialized_epoch = None
                self._clear_abort_if_idle()
                if self._cur_worker_address is not None:
                    self._emit_trace(
                        "pg_reset_complete",
                        pg_name=self._name,
                        worker_addr=self._cur_worker_address.get_name(),
                        peer_dead=True,
                    )

    def _reset_transport_for_rendezvous_retry(
        self,
        transport: Transport,
        conn_name: str,
        *,
        peer_dead: bool = True,
        barrier_epoch: Optional[int] = None,
    ) -> None:
        """Force clean re-synchronization after a failed transport init."""
        should_advance_epoch = False
        with self._lock:
            with self._state_trace_lock:
                if self._transport is transport:
                    self._reset_gen += 1
                    self._transport = None
                    self._spec = None
                    self._initialized_epoch = None
                    should_advance_epoch = True
                    self._clear_abort_if_idle()
                    if self._cur_worker_address is not None:
                        self._emit_trace(
                            "pg_reset_complete",
                            pg_name=self._name,
                            worker_addr=self._cur_worker_address.get_name(),
                            peer_dead=peer_dead,
                        )
        if should_advance_epoch and self._rendezvous is not None:
            self._rendezvous.advance_epoch(conn_name, expected_epoch=barrier_epoch)
        try:
            transport.shutdown(peer_dead=peer_dead)
        except Exception:
            pass

    def _ensure_initialized(self, options: Optional[ConnectionOptions] = None) -> None:
        self._raise_if_active_work_settled()
        with self._lock:
            if self._is_transport_ready_locked():
                _ACTIVE_WORK_CTX.pinned_transports[id(self)] = self._transport
                return

        # Serialize local init across concurrent queue threads without holding
        # self._lock across blocking rendezvous/store/transport init so
        # reset_on_failure cannot deadlock.
        with self._init_lock:
            self._raise_if_active_work_settled()
            fail_fast_on_dead = not bool(
                options is not None and options.retry_on_peer_death
            )
            stale_transport: Optional[Transport] = None
            stale_epoch: Optional[int] = None
            stale_conn_name: Optional[str] = None
            aborted_before_init = False
            with self._lock:
                if self._closed or self._shut_down:
                    raise TransportError(
                        f"Connection {self._name!r} has been shut down."
                    )
                if self._is_transport_ready_locked():
                    _ACTIVE_WORK_CTX.pinned_transports[id(self)] = self._transport
                    return
                if self._worker is not None and self._worker._has_pending_death_handler(
                    self._worker_addresses
                ):
                    raise TransportError(
                        f"Connection {self._name!r} yielding to pending peer death handler."
                    )
                with self._state_trace_lock:
                    if self._spec is not None and (
                        self._aborted_event.is_set()
                        or (
                            self._transport is not None
                            and (
                                self._transport.is_aborted or self._transport.is_broken
                            )
                        )
                    ):
                        stale_transport = self._transport
                        stale_epoch = self._initialized_epoch
                        stale_conn_name = self._spec.name
                        self._spec = None
                        self._transport = None
                        self._initialized_epoch = None
                        self._clear_abort_if_idle()
                        if self._cur_worker_address is not None:
                            self._emit_trace(
                                "pg_reset_complete",
                                pg_name=self._name,
                                worker_addr=self._cur_worker_address.get_name(),
                                peer_dead=True,
                            )
                    elif self._spec is None and self._aborted_event.is_set():
                        # Yield immediately on this attempt so a concurrent reset or
                        # on_concerned_worker_death can acquire _lock / _comm_lock; if
                        # no reset/shutdown is active (standalone abort_local), consume
                        # the latch and emit pg_reset_complete under _state_trace_lock.
                        self._clear_abort_if_idle()
                        if (
                            not self._aborted_event.is_set()
                            and self._cur_worker_address is not None
                        ):
                            self._emit_trace(
                                "pg_reset_complete",
                                pg_name=self._name,
                                worker_addr=self._cur_worker_address.get_name(),
                                peer_dead=True,
                            )
                        aborted_before_init = True
                start_gen = self._reset_gen
                need_spec = self._spec is None
                need_transport = self._transport is None
                existing_spec = self._spec

            if stale_epoch is not None and stale_conn_name is not None:
                if (
                    self._rendezvous is not None
                    and not self._closed
                    and not self._shut_down
                ):
                    self._rendezvous.advance_epoch(
                        stale_conn_name, expected_epoch=stale_epoch
                    )
            if stale_transport is not None:
                try:
                    stale_transport.shutdown(peer_dead=True)
                except Exception:
                    pass
            if aborted_before_init:
                raise TransportError(
                    f"Connection {self._name!r} was aborted before init."
                )

            if (
                not need_spec
                and self._rendezvous is not None
                and existing_spec is not None
            ):
                current_epoch = (
                    self._rendezvous.connection_manager.get_connection_epoch(
                        existing_spec.name
                    )
                )
                spec_stale = (
                    existing_spec.epoch != 0 and current_epoch != existing_spec.epoch
                ) or not self._rendezvous.spec_is_fresh(existing_spec)
                if spec_stale:
                    with self._lock:
                        with self._state_trace_lock:
                            if self._spec is existing_spec:
                                self._spec = None
                                self._transport = None
                                self._initialized_epoch = None
                    need_spec = True
                    need_transport = True

            if need_spec:
                if self._rendezvous is None:
                    raise RuntimeError(
                        f"Connection {self._name!r} has neither a ConnectionSpec nor a ClusterRendezvous."
                    )
                resolved_spec = self._rendezvous.resolve_spec(
                    self._name,
                    self._worker_addresses,
                    abort_event=self._aborted_event,
                    fail_fast_on_dead=fail_fast_on_dead,
                )
                aborted_during_bind = False
                stale_on_abort: Optional[Transport] = None
                with self._lock:
                    if self._closed or self._shut_down:
                        raise TransportError(
                            f"Connection {self._name!r} has been shut down."
                        )
                    with self._state_trace_lock:
                        if self._reset_gen != start_gen or self._aborted_event.is_set():
                            stale_on_abort = self._transport
                            self._spec = None
                            self._transport = None
                            self._initialized_epoch = None
                            self._clear_abort_if_idle()
                            if (
                                not self._aborted_event.is_set()
                                and self._cur_worker_address is not None
                            ):
                                self._emit_trace(
                                    "pg_reset_complete",
                                    pg_name=self._name,
                                    worker_addr=self._cur_worker_address.get_name(),
                                    peer_dead=True,
                                )
                            aborted_during_bind = True
                        else:
                            self._bind_spec_and_transport(resolved_spec)
                            spec = self._spec
                            transport = self._transport
                            init_rank = self._rank
                if aborted_during_bind:
                    if stale_on_abort is not None:
                        try:
                            stale_on_abort.shutdown(peer_dead=True)
                        except Exception:
                            pass
                    raise TransportError(
                        f"Connection {self._name!r} was reset during spec resolution; retrying"
                    )
            else:
                with self._lock:
                    if self._closed or self._shut_down:
                        raise TransportError(
                            f"Connection {self._name!r} has been shut down."
                        )
                    with self._state_trace_lock:
                        if self._reset_gen != start_gen or self._aborted_event.is_set():
                            raise TransportError(
                                f"Connection {self._name!r} was reset before rendezvous; retrying"
                            )
                        if need_transport and existing_spec is not None:
                            self._bind_spec_and_transport(existing_spec)
                        spec = self._spec
                        transport = self._transport
                        init_rank = self._rank

            if spec is None or transport is None:
                raise TransportError(
                    f"Connection {self._name!r} was reset before rendezvous; retrying"
                )
            with self._lock:
                if self._is_transport_ready_locked():
                    _ACTIVE_WORK_CTX.pinned_transports[id(self)] = self._transport
                    return
            if self._rendezvous is None:
                raise RuntimeError(
                    f"Standalone Connection {self._name!r} must be initialized with a dist.Store."
                )

            (
                barrier_epoch,
                store,
                master_port,
                rank0_published_master_port,
            ) = self._rendezvous.prepare_rendezvous(
                spec=spec,
                rank=init_rank,
                worker_addresses=self._worker_addresses,
                on_stale_reset=self._clear_local_state,
                abort_event=self._aborted_event,
            )
            connect_timeout = self._rendezvous.connect_timeout
            init_name = spec.name
            init_pg_name = f"{init_name}@e{barrier_epoch}"

            try:
                store = self._rendezvous.connect_store(
                    spec=spec,
                    store=store,
                    master_port=master_port,
                    connect_timeout=connect_timeout,
                    abort_event=self._aborted_event,
                    on_wait_slice=lambda: (
                        self._rendezvous.raise_if_rendezvous_should_abort(
                            spec,
                            barrier_epoch,
                            self._worker_addresses,
                            self._clear_local_state,
                            abort_event=self._aborted_event,
                        )
                    ),
                )
                transport.init(
                    store=store,
                    timeout=self._timeout,
                    handshake_timeout=connect_timeout,
                    pg_group_name=init_pg_name,
                    options=options or self._default_options,
                    abort_event=self._aborted_event,
                )
            except TransportError:
                self._reset_transport_for_rendezvous_retry(
                    transport, init_name, barrier_epoch=barrier_epoch
                )
                raise
            except Exception as error:
                self._reset_transport_for_rendezvous_retry(
                    transport, init_name, barrier_epoch=barrier_epoch
                )
                raise TransportError(
                    f"Transport init for connection {init_name} failed: {error}"
                ) from error
            finally:
                if rank0_published_master_port:
                    self._rendezvous.reset_master_port(
                        init_name, expected_port=master_port, epoch=barrier_epoch
                    )

            should_advance_epoch = False
            with self._lock:
                with self._state_trace_lock:
                    orphaned = (
                        self._closed
                        or self._shut_down
                        or (self._reset_gen != start_gen)
                        or (self._transport is not transport)
                        or self._aborted_event.is_set()
                        or transport.is_aborted
                    )
                    if orphaned:
                        if self._transport is transport:
                            self._transport = None
                            self._spec = None
                            self._initialized_epoch = None
                            self._clear_abort_if_idle()
                            should_advance_epoch = True
                            if self._cur_worker_address is not None:
                                self._emit_trace(
                                    "pg_reset_complete",
                                    pg_name=init_name,
                                    worker_addr=self._cur_worker_address.get_name(),
                                    peer_dead=True,
                                )
                    else:
                        self._initialized_epoch = barrier_epoch
                        _ACTIVE_WORK_CTX.pinned_transports[id(self)] = transport
                        if self._cur_worker_address is not None:
                            self._emit_trace(
                                "pg_init_complete",
                                pg_name=init_name,
                                worker_addr=self._cur_worker_address.get_name(),
                                epoch=barrier_epoch,
                            )
            if orphaned:
                if (
                    should_advance_epoch
                    and self._rendezvous is not None
                    and not self._closed
                    and not self._shut_down
                ):
                    self._rendezvous.advance_epoch(
                        init_name, expected_epoch=barrier_epoch
                    )
                try:
                    transport.shutdown(peer_dead=True)
                except Exception:
                    pass
                raise TransportError(
                    f"Connection {init_name} was reset during initialization; retrying"
                )

            self._raise_if_active_work_settled()
            self._logger.debug(
                f"Transport for connection {init_name} initialized at epoch {barrier_epoch}."
            )

    def _capture_caller_accel_device(
        self, tensor: Optional[torch.Tensor] = None
    ) -> Optional[int]:
        """Capture the submitting thread's accelerator device index for async queues."""
        if tensor is not None and not tensor.is_cpu and tensor.device.index is not None:
            return int(tensor.device.index)
        if (
            self._local_device is not None
            and self._local_device.type != "cpu"
            and self._local_device.index is not None
        ):
            return int(self._local_device.index)
        if not self._has_local_accelerator():
            return None
        platform = self._torch_platform()
        if platform is not None and platform.is_initialized():
            return int(platform.current_device())
        return None

    def _enqueue_async_work(
        self,
        queue_attr: str,
        direction: str,
        work: AsyncFuncWork,
        comm_id: int,
        event: Optional[Any],
    ) -> None:
        """Enqueue async work safely across concurrent ``reset_on_failure`` swaps."""
        if work._accel_device_index is None:
            work._accel_device_index = self._capture_caller_accel_device()
        index = comm_id % Connection.POOL_SIZE
        slot = (queue_attr, index)
        shut_down = False

        def _mark_and_emit_enqueue(cid: int) -> None:
            if self._cur_worker_address is not None:
                with self._traced_works_lock:
                    work._wq_traced = True
                    self._inflight_traced_works[(direction, cid)] = work
                    self._emit_trace(
                        "wq_enqueue",
                        worker_addr=self._cur_worker_address.get_name(),
                        pg_name=self._name,
                        direction=direction,
                        comm_id=cid,
                    )

        with self._queue_lock:
            queues = getattr(self, queue_attr)
            if self._closed or self._shut_down or not queues:
                shut_down = True
            elif self._reset_in_progress:
                _mark_and_emit_enqueue(comm_id)
                self._pending_reset_enqueues.setdefault(slot, []).append(
                    (work, comm_id, event)
                )
            else:
                try:
                    queues[index].enqueue(
                        work, comm_id, event, on_accepted=_mark_and_emit_enqueue
                    )
                except TransportError:
                    _mark_and_emit_enqueue(comm_id)
                    self._pending_reset_enqueues.setdefault(slot, []).append(
                        (work, comm_id, event)
                    )
                except RuntimeError:
                    shut_down = True
        if shut_down and not work.done():
            work._fail_done(
                TransportError(
                    f"Connection {self._name} was shut down before "
                    f"async {direction} {comm_id} could run."
                )
            )

    def _requeue_saved_work(
        self,
        queue_attr: str,
        direction: str,
        work_queues: list[ConnectionWorkQueue],
        replay_batches: list[list[ConnectionWorkQueue.WorkQueueItem]],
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
            if self._cur_worker_address is not None:
                with self._traced_works_lock:
                    live_merged = [
                        item
                        for item in merged
                        if not item[0].done()
                        and (
                            not item[0]._wq_traced
                            or (direction, item[1]) in self._inflight_traced_works
                        )
                    ]
                    traced_cids = [cid for w, cid, _ in live_merged if w._wq_traced]
                    if traced_cids:
                        self._emit_trace(
                            "wq_requeue",
                            worker_addr=self._cur_worker_address.get_name(),
                            pg_name=self._name,
                            direction=direction,
                            comm_ids=traced_cids,
                        )
            else:
                live_merged = merged
            for work, comm_id, event in live_merged:
                work_queue.enqueue(work, comm_id, event)

    def _wait_for_sync_queue_idle(
        self, queue_attr: str, direction: str, comm_id: int
    ) -> None:
        """Wait for prior async work on the matching queue slot before running sync work."""
        index = comm_id % Connection.POOL_SIZE
        slot = (queue_attr, index)
        while True:
            with self._queue_lock:
                queues = getattr(self, queue_attr)
                if self._closed or self._shut_down or not queues:
                    raise TransportError(
                        f"Connection {self._name!r} was shut down before "
                        f"sync {direction} {comm_id} could run."
                    )
                if self._aborted_event.is_set():
                    raise TransportError(
                        f"Connection {self._name!r} was aborted before "
                        f"sync {direction} {comm_id} could run."
                    )
                work_queue = queues[index]
                if work_queue._retrying:
                    raise TransportError(
                        f"Prior async work on connection {self._name!r} queue is retrying."
                    )
                if (
                    self._resetting_count == 0
                    and not self._reset_in_progress
                    and not work_queue.shutting_down
                    and not self._pending_reset_enqueues.get(slot)
                    and work_queue.done
                ):
                    return
            time.sleep(0.001)

    def _async_retry_kwargs(
        self,
        action: str,
        async_op: bool,
        queue_attr: Optional[str] = None,
        queue_index: int = 0,
        options: Optional[ConnectionOptions] = None,
    ) -> dict[str, Any]:
        """Build retry settings for cluster queue-backed async connection work."""
        if not async_op or self._rendezvous is None:
            return {}
        worker = self._worker
        conn_name = self._name
        worker_addresses = self._worker_addresses
        warn_interval = self._rendezvous.retry_warn_interval_s
        retry_on_peer_death = bool(options is not None and options.retry_on_peer_death)

        def _self_dispatch_on_retry(_error: Exception, _retry_count: int) -> None:
            if queue_attr is not None:
                with self._queue_lock:
                    queues = getattr(self, queue_attr)
                    current_q = (
                        queues[queue_index] if queue_index < len(queues) else None
                    )
                if current_q is not None:
                    current_q.mark_retrying()
            if worker is None:
                return
            worker._self_dispatch_dead_peer_check(conn_name)

        def _should_retry_connection(_error: Exception) -> bool:
            if retry_on_peer_death or worker is None:
                return True
            if worker._has_non_recoverable_dead_peer(worker_addresses):
                _self_dispatch_on_retry(_error, 1)
                return False
            return True

        return {
            "should_retry": _should_retry_connection,
            "retry_msg": f"Connection {action} failed in {self._name}",
            "retry_exception": TransportError,
            "retry_time": 0.01,
            "retry_warn_interval": warn_interval,
            "on_retry": _self_dispatch_on_retry,
        }

    def _snapshot_child_sub_groups_locked(self) -> list[Connection]:
        """Return deduplicated child broadcast sub-connections while holding ``_lock``."""
        seen: set[int] = {id(self)}
        result: list[Connection] = []
        for sub in (
            *self._ipc_sub_connections.values(),
            *(sg for sg, _ in self._diff_dev_broadcast_sub_connections.values()),
        ):
            if sub is not None and id(sub) not in seen:
                seen.add(id(sub))
                result.append(sub)
        return result

    def get_child_sub_groups(self) -> list[Connection]:
        """Return currently cached child broadcast sub-connections."""
        with self._lock:
            return self._snapshot_child_sub_groups_locked()

    def abort_local(
        self,
        reason: str,
        *,
        expected_epoch: Optional[int] = None,
        _visited: Optional[set[int]] = None,
    ) -> bool:
        """Abort a locally stalled init, active transport, work-queue wait, and cached child sub-connections.

        When ``expected_epoch`` is provided, only aborts if the connection's
        current ``_initialized_epoch`` still matches it. Returns whether an
        abort was applied.
        """
        visited = _visited if _visited is not None else set()
        if id(self) in visited:
            return False
        visited.add(id(self))
        with self._lock:
            with self._state_trace_lock:
                if (
                    expected_epoch is not None
                    and self._initialized_epoch != expected_epoch
                ):
                    return False
                self._reset_gen += 1
                self._aborted_event.set()
                transport = self._transport
                child_subs = self._snapshot_child_sub_groups_locked()
                if self._cur_worker_address is not None:
                    self._emit_trace(
                        "pg_oob_abort",
                        pg_name=self._name,
                        worker_addr=self._cur_worker_address.get_name(),
                        reason=reason,
                        epoch=self._initialized_epoch,
                    )
                with self._queue_lock:
                    queues = (
                        *self._send_work_queues,
                        *self._recv_work_queues,
                        *self._collective_work_queues,
                    )
        for wq in queues:
            wq.mark_retrying()
        if transport is not None:
            try:
                transport.abort(reason=reason)
            except Exception:
                pass
        for sub in child_subs:
            sub.abort_local(reason=reason, _visited=visited)
        return True

    def abort_for_dead_peer(
        self,
        dead_worker_address: Optional[WorkerAddress] = None,
        dead_unique_id: Optional[str] = None,
        _visited: Optional[set[int]] = None,
    ) -> list[Connection]:
        """Unblock in-flight I/O and work-queue waits after peer death without taking ``_init_lock``.

        Safe to invoke from ``Worker.on_concerned_worker_death`` before acquiring
        ``Worker._comm_lock`` so blocked synchronous sends, receives, broadcasts,
        or ``wait_idle`` calls abort promptly and release ``_comm_lock``. Leaves
        ``self._spec`` intact so the subsequent locked reset still observes the
        pinned incarnation.

        Returns:
            All :class:`Connection` instances aborted (``self`` plus any unique
            child broadcast sub-connections) so callers can recover surviving
            sub-connections.
        """
        visited = _visited if _visited is not None else set()
        if id(self) in visited:
            return []
        visited.add(id(self))

        with self._lock:
            with self._state_trace_lock:
                spec = self._spec
                dead_transport = self._transport
                sub_conns = self._snapshot_child_sub_groups_locked()
                with self._queue_lock:
                    queues = (
                        *self._send_work_queues,
                        *self._recv_work_queues,
                        *self._collective_work_queues,
                    )
                if spec is None:
                    # Even without a pinned spec, wake any thread currently blocked
                    # in rendezvous spec resolution or queue wait_idle so Phase B
                    # can acquire _comm_lock promptly.
                    self._reset_gen += 1
                    self._aborted_event.set()
                    if self._cur_worker_address is not None:
                        self._emit_trace(
                            "pg_oob_abort",
                            pg_name=self._name,
                            worker_addr=self._cur_worker_address.get_name(),
                            dead_addr=(
                                dead_worker_address.get_name()
                                if dead_worker_address is not None
                                else None
                            ),
                            dead_unique_id=dead_unique_id,
                        )
                else:
                    if dead_worker_address is not None:
                        matched_peer = next(
                            (p for p in spec.peers if p.address == dead_worker_address),
                            None,
                        )
                        if matched_peer is None or (
                            dead_unique_id is not None
                            and matched_peer.unique_id
                            and matched_peer.unique_id != dead_unique_id
                        ):
                            return []
                    self._reset_gen += 1
                    self._aborted_event.set()
                    if self._cur_worker_address is not None:
                        self._emit_trace(
                            "pg_oob_abort",
                            pg_name=self._name,
                            worker_addr=self._cur_worker_address.get_name(),
                            dead_addr=(
                                dead_worker_address.get_name()
                                if dead_worker_address is not None
                                else None
                            ),
                            dead_unique_id=dead_unique_id,
                            epoch=self._initialized_epoch,
                        )
        # Wake any synchronous caller blocked in wait_idle() non-destructively;
        # Phase B (reset_on_failure) owns shutting down and recreating queues.
        for wq in queues:
            wq.mark_retrying()
        reason = (
            f"peer {dead_worker_address.get_name()} died"
            if dead_worker_address is not None
            else "peer dead"
        )
        if dead_transport is not None:
            try:
                dead_transport.abort(reason=reason)
            except Exception:
                pass
        aborted: list[Connection] = [self]
        pending_subs = list(sub_conns)
        while pending_subs:
            sub = pending_subs.pop(0)
            if id(sub) in visited:
                continue
            nested_subs = sub.get_child_sub_groups()
            if sub.abort_local(
                reason=f"parent group {self._name} {reason}",
                _visited=visited,
            ):
                aborted.append(sub)
                pending_subs.extend(nested_subs)
        return aborted

    def reset_on_failure(
        self,
        drain_timeout: float = 5.0,
        peer_dead: bool = False,
        recreate_queues: bool = True,
        _visited: Optional[set[int]] = None,
    ) -> None:
        """Clean up local transport and queue state in place so this connection can rebuild.

        Marks work queues shutting down, aborts and tears down a dead peer's
        transport first so blocked socket/NCCL I/O wakes immediately, joins queue
        threads (installing late-replay sinks if any thread is still inside a C++
        collective), resets local metadata and sub-connections, and replays saved
        work onto fresh queues (or fails them when ``recreate_queues=False``).
        """
        visited = _visited if _visited is not None else set()
        if id(self) in visited:
            return
        visited.add(id(self))

        self._logger.debug(f"Resetting connection {self._name} on failure")

        resetting_decremented = False
        with self._queue_lock:
            if not recreate_queues:
                self._shut_down = True
                self._closed = True
            self._resetting_count += 1
            early_queues = [
                *self._send_work_queues,
                *self._recv_work_queues,
                *self._collective_work_queues,
            ]

        try:
            # Signal current queues and transports BEFORE waiting on _reset_lock so
            # a concurrent shutdown immediately wakes any in-flight reset/init.
            for wq in early_queues:
                wq.begin_shutdown(permanent=not recreate_queues)
            self._aborted_event.set()
            with self._state_trace_lock:
                early_transport = self._transport
            if peer_dead and early_transport is not None:
                try:
                    early_transport.abort(reason="reset_on_failure")
                except Exception:
                    pass

            # Serialize queue drain/swap/shutdown across concurrent reset_on_failure
            # callers (lock order: _reset_lock -> _lock -> _state_trace_lock -> _queue_lock -> wq._lock).
            with self._reset_lock:
                with self._lock:
                    with self._state_trace_lock:
                        self._aborted_event.set()
                        transport_to_abort = self._transport if peer_dead else None
                    with self._queue_lock:
                        self._reset_in_progress = True
                        old_send_queues = list(self._send_work_queues)
                        old_recv_queues = list(self._recv_work_queues)
                        old_coll_queues = list(self._collective_work_queues)
                        effective_recreate = (
                            recreate_queues and not self._shut_down and not self._closed
                        )

                failed_works: list[
                    tuple[str, ConnectionWorkQueue.WorkQueueItem, str]
                ] = []
                try:
                    send_threads = [
                        wq.begin_shutdown(permanent=not effective_recreate)
                        for wq in old_send_queues
                    ]
                    recv_threads = [
                        wq.begin_shutdown(permanent=not effective_recreate)
                        for wq in old_recv_queues
                    ]
                    coll_threads = [
                        wq.begin_shutdown(permanent=not effective_recreate)
                        for wq in old_coll_queues
                    ]

                    if transport_to_abort is not None:
                        try:
                            transport_to_abort.abort(reason="reset_on_failure")
                        except Exception:
                            pass

                    def _drain_lane(
                        direction: str,
                        label: str,
                        queues: list[ConnectionWorkQueue],
                        threads: list[threading.Thread],
                    ) -> list[list[ConnectionWorkQueue.WorkQueueItem]]:
                        batches: list[list[ConnectionWorkQueue.WorkQueueItem]] = []
                        for i, (wq, thread) in enumerate(zip(queues, threads)):
                            done, items = wq.finish_shutdown(
                                thread,
                                timeout=drain_timeout,
                                return_pending_on_timeout=True,
                            )
                            if not done:
                                self._logger.warning(
                                    f"{label} work queue {i} did not exit within {drain_timeout}s; "
                                    "failing its unsettled items so replacement queues can proceed."
                                )
                                for item in items:
                                    failed_works.append((direction, item, "timed out"))
                                batches.append([])
                            elif not effective_recreate:
                                for item in items:
                                    failed_works.append((direction, item, "shut down"))
                                batches.append([])
                            else:
                                batches.append(items)
                        return batches

                    send_replay_batches = _drain_lane(
                        "send", "Send", old_send_queues, send_threads
                    )
                    recv_replay_batches = _drain_lane(
                        "recv", "Recv", old_recv_queues, recv_threads
                    )
                    broadcast_replay_batches = _drain_lane(
                        "broadcast", "Collective", old_coll_queues, coll_threads
                    )

                    # Fail timed-out / shut-down drained works BEFORE installing
                    # replacement queues so earlier comm_ids always settle before
                    # later pending works run and detached threads observe done().
                    for direction, (work, comm_id, _), reason in failed_works:
                        if not work.done():
                            work._fail_done(
                                TransportError(
                                    f"Connection {self._name} reset ({reason}) before "
                                    f"async {direction} {comm_id} completed."
                                )
                            )
                    failed_works.clear()

                    remaining_transport: Optional[Transport] = None
                    stale_ipc_sessions: list[_DeviceIpcSlabSession] = []
                    stale_pinned_buffers: list[list[torch.Tensor]] = []
                    emit_shutdown_now = False
                    with self._lock:
                        with self._state_trace_lock:
                            self._reset_gen += 1
                            remaining_transport = self._transport
                            self._transport = None
                            self._spec = None
                            self._initialized_epoch = None
                            already_emitted_shutdown = self._shutdown_trace_emitted
                            if (
                                self._cur_worker_address is not None
                                and not already_emitted_shutdown
                            ):
                                self._emit_trace(
                                    "pg_reset_complete",
                                    pg_name=self._name,
                                    worker_addr=self._cur_worker_address.get_name(),
                                    peer_dead=peer_dead,
                                )
                            with self._queue_lock:
                                self._resetting_count -= 1
                                resetting_decremented = True
                                effective_recreate = (
                                    recreate_queues
                                    and not self._shut_down
                                    and not self._closed
                                )
                                if not effective_recreate:
                                    self._shut_down = True
                                    self._closed = True
                                if effective_recreate and self._resetting_count == 0:
                                    self._aborted_event.clear()
                        self._ipc_sub_connections.clear()
                        self._diff_dev_broadcast_sub_connections.clear()
                        stale_ipc_sessions = list(self._device_ipc_sessions.values())
                        self._device_ipc_sessions.clear()
                        stale_pinned_buffers = list(
                            self._cpu_shm_pinned_buffers.values()
                        )
                        self._cpu_shm_pinned_buffers.clear()
                        with self._queue_lock:
                            if effective_recreate:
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
                                    "_collective_work_queues",
                                    "broadcast",
                                    self._collective_work_queues,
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
                                            failed_works.append(
                                                (direction, item, "shut down")
                                            )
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
                                        failed_works.append(
                                            (direction, item, "shut down")
                                        )
                                self._pending_reset_enqueues.clear()
                                self._send_work_queues = []
                                self._recv_work_queues = []
                                self._collective_work_queues = []
                                emit_shutdown_now = True
                            self._reset_in_progress = False
                except BaseException:
                    with self._queue_lock:
                        self._reset_in_progress = False
                    raise

                # Shut down remaining transport strictly outside self._lock so
                # concurrent abort_for_dead_peer() can never deadlock behind it.
                if remaining_transport is not None:
                    try:
                        remaining_transport.shutdown(peer_dead=peer_dead)
                    except Exception:
                        pass
                # Release imported IPC mappings before exported slabs to honor
                # device driver teardown ordering.
                for session in sorted(
                    stale_ipc_sessions, key=lambda s: 0 if s.role == "rx" else 1
                ):
                    session.close()
                stale_ipc_sessions.clear()
                stale_pinned_buffers.clear()

                for direction, (work, comm_id, _), reason in failed_works:
                    if not work.done():
                        work._fail_done(
                            TransportError(
                                f"Connection {self._name} reset ({reason}) before "
                                f"async {direction} {comm_id} completed."
                            )
                        )

                if emit_shutdown_now:
                    # Also fail any traced async work caught mid-handoff and
                    # wait until every wq_settle callback finishes emitting.
                    with self._traced_works_lock:
                        remaining_traced = list(self._inflight_traced_works.items())
                    for (direction, comm_id), work in remaining_traced:
                        if not work.done():
                            work._fail_done(
                                TransportError(
                                    f"Connection {self._name} was shut down before "
                                    f"async {direction} {comm_id} completed."
                                )
                            )
                    with self._traced_works_cond:
                        deadline = time.monotonic() + max(drain_timeout, 1.0)
                        while self._inflight_traced_works:
                            remaining_s = deadline - time.monotonic()
                            if remaining_s <= 0:
                                break
                            self._traced_works_cond.wait(timeout=remaining_s)

                if emit_shutdown_now:
                    with self._state_trace_lock:
                        if not self._shutdown_trace_emitted:
                            self._shutdown_trace_emitted = True
                            if self._cur_worker_address is not None:
                                self._emit_trace(
                                    "pg_shutdown_complete",
                                    pg_name=self._name,
                                    worker_addr=self._cur_worker_address.get_name(),
                                )
                self._logger.debug(f"Connection {self._name} reset complete")
        finally:
            if not resetting_decremented:
                with self._queue_lock:
                    self._resetting_count -= 1

    def close(self, *, peer_dead: bool = False, drain_timeout: float = 5.0) -> None:
        """Tear down the underlying transport and close work queues idempotently."""
        self.reset_on_failure(
            drain_timeout=drain_timeout,
            peer_dead=peer_dead,
            recreate_queues=False,
        )

    # ------------------------------------------------------------------
    # Guarded direction state & work watching
    # ------------------------------------------------------------------

    def _run_guarded(
        self,
        direction: str,
        func: Any,
        work: AsyncFuncWork,
        **kwargs: Any,
    ) -> Any:
        failure = self._direction_failures[direction]
        if failure is not None:
            raise PeerCommunicationError(
                f"an earlier {direction} in connection {self._name} "
                f"failed ({failure!r}); later {direction}s in this connection are not run"
            ) from failure
        with self._bind_active_work(work):
            return func(work, **kwargs)

    def _watch_work(
        self,
        work: AsyncFuncWork,
        direction: Optional[str],
        comm_id: int,
        *,
        is_async: bool = False,
    ) -> None:
        trace_dir = direction or "broadcast"

        def _emit_and_mark_traced_settled(status: str) -> None:
            if not is_async or self._cur_worker_address is None:
                return
            with self._traced_works_cond:
                if not work._wq_traced:
                    return
                if (trace_dir, comm_id) not in self._inflight_traced_works:
                    return
                try:
                    self._emit_trace(
                        "wq_settle",
                        worker_addr=self._cur_worker_address.get_name(),
                        pg_name=self._name,
                        direction=trace_dir,
                        comm_id=comm_id,
                        status=status,
                    )
                finally:
                    self._inflight_traced_works.pop((trace_dir, comm_id), None)
                    if not self._inflight_traced_works:
                        self._traced_works_cond.notify_all()

        def _record(future: Any) -> None:
            try:
                future.wait()
            except Exception as exc:
                _emit_and_mark_traced_settled("failed")
                if direction is None:
                    self._logger.error(
                        f"connection broadcast {comm_id} failed in {self._name}: {exc!r}"
                    )
                    return
                if isinstance(exc, TransportError):
                    # Recoverable transport errors are retried by the caller or
                    # work queue until connection reset; do not poison the direction.
                    return
                if type(exc).__name__ == "StaleGenerationError":
                    # Per-item channel generation fences do not poison the direction
                    # for newer sender incarnations (avoids top-level channel/ray import).
                    return
                if isinstance(exc, PeerCommunicationError):
                    self._logger.debug(
                        f"connection {direction} {comm_id} not run in {self._name}: {exc!r}"
                    )
                    return
                self._logger.error(
                    f"connection {direction} {comm_id} failed in {self._name}: {exc!r}"
                )
                if self._direction_failures[direction] is None:
                    self._direction_failures[direction] = exc
            else:
                _emit_and_mark_traced_settled("ok")

        work.add_done_callback(_record)

    @contextmanager
    def _track_payload_time(self, work: Optional[AsyncFuncWork]):
        if work is None:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            work.add_perf_time(time.perf_counter() - start)

    # ------------------------------------------------------------------
    # Low-level transport wrappers
    # ------------------------------------------------------------------

    def _send_raw(
        self,
        tensor: torch.Tensor,
        device: str,
        comm_id: int,
        async_op: bool = False,
        sync_ack: bool = False,
    ) -> Optional[AsyncWork]:
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        raw_work = transport.send(
            tensor=tensor,
            device=device,
            channel_id=channel_id,
            async_op=async_op,
            sync_ack=sync_ack,
        )
        if raw_work is None:
            return None
        sync_device = (
            tensor.device if (device != self.CPU and transport.has_accel_ccl) else None
        )
        return AsyncCollWork(raw_work, transport=transport, sync_device=sync_device)

    def _recv_raw(
        self,
        tensor: torch.Tensor,
        device: str,
        comm_id: int,
        async_op: bool = False,
    ) -> Optional[AsyncWork]:
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        raw_work, staged = transport.recv(
            tensor=tensor,
            device=device,
            channel_id=channel_id,
            async_op=async_op,
        )
        if async_op and raw_work is not None:
            sync_device = (
                staged.device
                if (device != self.CPU and transport.has_accel_ccl)
                else None
            )
            coll_work = AsyncCollWork(
                raw_work, transport=transport, sync_device=sync_device
            )
            if staged is not tensor:
                return coll_work.then(
                    transport.copy_staged_to_accel, device, tensor, staged
                )
            return coll_work
        return None

    def _broadcast_raw(
        self,
        tensor: torch.Tensor,
        device: str,
        comm_id: int,
        src_rank: int,
        async_op: bool = False,
        sync_ack: bool = False,
    ) -> Optional[AsyncWork]:
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        raw_work, staged = transport.broadcast(
            tensor=tensor,
            device=device,
            channel_id=channel_id,
            src=src_rank,
            async_op=async_op,
            sync_ack=sync_ack,
        )
        if async_op and raw_work is not None:
            sync_device = (
                staged.device
                if (device != self.CPU and transport.has_accel_ccl)
                else None
            )
            coll_work = AsyncCollWork(
                raw_work, transport=transport, sync_device=sync_device
            )
            if self._rank != src_rank and staged is not tensor:
                return coll_work.then(
                    transport.copy_staged_to_accel, device, tensor, staged
                )
            return coll_work
        return None

    def _send_meta_bytes(
        self,
        obj: Any,
        comm_id: int,
        *,
        sync_ack: bool = False,
    ) -> None:
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        encoded = self._encode_meta(obj)
        transport.send_bytes(encoded, channel_id=channel_id, sync_ack=sync_ack)

    def _recv_meta_bytes(self, comm_id: int) -> Any:
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        raw = transport.recv_bytes(channel_id=channel_id)
        return self._decode_meta(raw)

    def _recv_reply_meta_bytes(self, comm_id: int) -> Any:
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        raw = transport.recv_reply_bytes(channel_id=channel_id)
        return self._decode_meta(raw)

    def _send_reply_meta_bytes(self, obj: Any, comm_id: int) -> None:
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        encoded = self._encode_meta(obj)
        transport.send_reply_bytes(encoded, channel_id=channel_id)

    def _encode_meta(self, obj: Any) -> bytes | bytearray:
        try:
            return self._strict_meta_codec.encode(obj)
        except (TypeError, ValueError, OverflowError):
            import pickle

            try:
                raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                import cloudpickle

                raw = cloudpickle.dumps(obj)
            return b"PKL1" + raw

    def _decode_meta(self, raw: bytes | bytearray | memoryview) -> Any:
        mv = memoryview(raw)
        if len(mv) >= 4:
            magic = bytes(mv[:4])
            if magic == b"RLF1":
                return self._strict_meta_codec.decode(mv)
            if magic == b"PKL1":
                import pickle

                return pickle.loads(mv[4:])
        import pickle

        return pickle.loads(bytes(mv))

    # ------------------------------------------------------------------
    # Peer device relationship checks (cluster + standalone HTTP)
    # ------------------------------------------------------------------

    def _check_same_device_with_peer(self) -> int:
        """Compare accelerator placement with peer rank in a 2-rank connection.

        Returns:
            ``1`` if definitely on the same physical accelerator (different PID),
            ``0`` if on the same host with overlapping/unknown device UUIDs,
            ``-1`` if on different hosts, same PID, or disjoint accelerators.
        """
        spec = self._get_ready_spec()
        my_peer = spec.peers[self._rank]
        other_peer = spec.peers[self._peer_rank]

        if my_peer.worker_info is not None and other_peer.worker_info is not None:
            if (
                my_peer.worker_info.cluster_node_rank
                != other_peer.worker_info.cluster_node_rank
            ):
                return -1
            my_devs = my_peer.worker_info.available_accelerators
            other_devs = other_peer.worker_info.available_accelerators
            if not set(other_devs).intersection(set(my_devs)):
                return -1
            if len(other_devs) == 1 and len(my_devs) == 1:
                return 1
            return 0

        # Standalone / HTTP 2-rank mode: both peers must have matching accelerators.
        if (
            my_peer.accelerator_type == AcceleratorType.NO_ACCEL
            or other_peer.accelerator_type == AcceleratorType.NO_ACCEL
            or my_peer.accelerator_type != other_peer.accelerator_type
        ):
            return -1
        if (
            my_peer.host_id is None
            or other_peer.host_id is None
            or my_peer.host_id != other_peer.host_id
        ):
            return -1
        if my_peer.pid is not None and my_peer.pid == other_peer.pid:
            return -1
        if my_peer.device_uuid is not None and other_peer.device_uuid is not None:
            return 1 if my_peer.device_uuid == other_peer.device_uuid else -1
        if not self._has_local_accelerator():
            return -1
        return 0

    def _can_use_ipc_with_peer(self) -> bool:
        """Return whether cross-process same-host IPC is allowed with peer."""
        if not self._has_local_accelerator():
            return False
        spec = self._get_ready_spec()
        my_peer = spec.peers[self._rank]
        other_peer = spec.peers[self._peer_rank]
        if (
            my_peer.accelerator_type == AcceleratorType.NO_ACCEL
            or other_peer.accelerator_type == AcceleratorType.NO_ACCEL
            or my_peer.accelerator_type != other_peer.accelerator_type
        ):
            return False
        if (
            my_peer.pid is not None
            and other_peer.pid is not None
            and my_peer.pid == other_peer.pid
            and my_peer.host_id == other_peer.host_id
        ):
            return False
        return True

    def _supports_native_tensor_ipc(self) -> bool:
        """Return whether peers support native zero-copy device IPC handles."""
        spec = self._get_ready_spec()
        if not spec.peers:
            return False
        return AcceleratorUtil.supports_tensor_ipc(
            spec.peers[self._rank].accelerator_type
        )

    def _get_device_ipc_runtime(self) -> Optional[DeviceIpcRuntime]:
        """Return the raw device-memory IPC runtime for this connection, or ``None``."""
        if self._device_ipc_slab_disabled:
            return None
        spec = self._get_ready_spec()
        if not spec.peers:
            return None
        return AcceleratorUtil.get_device_ipc_runtime(
            spec.peers[self._rank].accelerator_type
        )

    # ------------------------------------------------------------------
    # Optional CPU tensor compression (cluster Worker config)
    # ------------------------------------------------------------------

    def _compress_cpu_tensors(
        self, cpu_tensors: list[torch.Tensor]
    ) -> tuple[
        list[torch.Tensor], Optional[TensorCompressionWireMetadata], list[BufferLease]
    ]:
        if not cpu_tensors:
            return cpu_tensors, None, []
        if self._worker is None:
            codec_name = self._wire_codec.compression
            if codec_name == "none":
                return cpu_tensors, None, []
            min_bytes = self._wire_codec.min_compress_bytes
            wire_tensors = list(cpu_tensors)
            compressed_numel: list[Optional[int]] = [None] * len(cpu_tensors)
            compressed_any = False
            for idx, tensor in enumerate(cpu_tensors):
                nbytes = tensor.numel() * tensor.element_size()
                if nbytes < min_bytes:
                    continue
                owner_u8, mv = self._wire_codec.tensor_to_byte_view(tensor)
                comp_buf, comp_owner = self._wire_codec._compress(mv, owner_u8)
                cbytes = len(comp_buf)
                if cbytes >= nbytes:
                    continue
                if isinstance(comp_owner, torch.Tensor):
                    wire_tensors[idx] = comp_owner[:cbytes]
                else:
                    wire_tensors[idx] = torch.frombuffer(
                        bytearray(comp_buf), dtype=torch.uint8
                    )
                compressed_numel[idx] = cbytes
                compressed_any = True
            if not compressed_any:
                return cpu_tensors, None, []
            meta = TensorCompressionWireMetadata(
                codec=codec_name,
                compressed_numel=tuple(compressed_numel),
            )
            return wire_tensors, meta, []
        config = self._worker._tensor_compression_config
        if config is None or not any(config.should_compress(t) for t in cpu_tensors):
            return cpu_tensors, None, []
        provider = self._worker._get_tensor_codec_provider()
        compressor = provider.try_acquire_compressor()
        if compressor is None:
            return cpu_tensors, None, []

        wire_tensors = list(cpu_tensors)
        compressed_numel = [None] * len(cpu_tensors)
        leases: list[BufferLease] = []
        try:
            for idx, tensor in enumerate(cpu_tensors):
                if not config.should_compress(tensor):
                    continue
                nbytes = tensor.numel() * tensor.element_size()
                cap = compressor.compress_bound(nbytes)
                if cap is None:
                    continue
                lease = self._worker._tensor_buffer_pool.try_acquire(cap)
                if lease is None:
                    continue
                try:
                    cbytes = compressor.compress_into(tensor, lease.tensor)
                except BaseException:
                    lease.release(cache=False)
                    raise
                if cbytes >= nbytes:
                    lease.release(cache=False)
                    continue
                wire_tensors[idx] = lease.tensor[:cbytes]
                compressed_numel[idx] = cbytes
                leases.append(lease)
        except BaseException:
            for lease in leases:
                lease.release()
            raise
        finally:
            provider.release(compressor)

        if not leases:
            return cpu_tensors, None, []
        meta = TensorCompressionWireMetadata(
            codec=config.codec,
            compressed_numel=tuple(compressed_numel),
        )
        return wire_tensors, meta, leases

    def _decompress_cpu_tensor(
        self,
        wire_tensor: torch.Tensor,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        compressed_bytes: int,
        codec_name: str,
    ) -> torch.Tensor:
        if (
            self._worker is not None
            and self._worker._tensor_compression_config is not None
        ):
            out = torch.empty(shape, dtype=dtype, device="cpu")
            provider = self._worker._get_tensor_codec_provider()
            decompressor = provider.acquire_decompressor()
            try:
                decompressor.decompress_into(wire_tensor, compressed_bytes, out)
            finally:
                provider.release(decompressor)
            return out
        raw_nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if raw_nbytes == 0:
            return torch.empty(shape, dtype=dtype, device="cpu")
        u8_slice = wire_tensor[:compressed_bytes]
        mv = memoryview(u8_slice.numpy()).cast("B")
        dst_u8 = self._wire_codec._decompress_to_u8_tensor(
            mv, u8_slice, codec_name, raw_nbytes
        )
        return dst_u8.view(dtype).reshape(shape)

    # ------------------------------------------------------------------
    # Net emulation hooks
    # ------------------------------------------------------------------

    def _wait_for_net_emulation(
        self, *payloads: Any, size_bytes: Optional[int] = None
    ) -> None:
        if self._net_emu_manager is None or self._cur_worker_address is None:
            return
        from ..manager import NetEmulationManager

        if size_bytes is None:
            size_bytes = sum(
                NetEmulationManager.estimate_payload_size_bytes(p) for p in payloads
            )
        remaining = self._net_emu_manager.reserve(
            self._cur_worker_address.get_name(),
            self._worker_addresses[self._peer_rank].get_name(),
            size_bytes,
        )
        if remaining > 0:
            time.sleep(remaining)

    def _wait_for_net_emulation_broadcast(self, src_rank: int, *payloads: Any) -> None:
        if (
            self._net_emu_manager is None
            or self._rank != src_rank
            or self._cur_worker_address is None
        ):
            return
        from ..manager import NetEmulationManager

        dsts = [
            addr.get_name()
            for r, addr in enumerate(self._worker_addresses)
            if r != src_rank
        ]
        if not dsts:
            return
        size_bytes = sum(
            NetEmulationManager.estimate_payload_size_bytes(p) for p in payloads
        )
        remaining = self._net_emu_manager.reserve_broadcast(
            self._cur_worker_address.get_name(), dsts, size_bytes
        )
        if remaining > 0:
            time.sleep(remaining)

    # ------------------------------------------------------------------
    # Public P2P API: send / recv / send_tensor / recv_tensor
    # ------------------------------------------------------------------

    @staticmethod
    def _check_contiguous(tensors: Iterable[torch.Tensor]) -> None:
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError(
                "All tensors must be contiguous when using P2P communication. "
                "Call .contiguous() before sending."
            )

    def send(
        self,
        object: Any,
        async_op: bool = False,
        options: Optional[ConnectionOptions] = None,
        piggyback_payload: Optional[Any] = None,
    ) -> Optional[AsyncFuncWork]:
        """Send an arbitrary object (bare tensor or mixed CPU/GPU container) to peer."""
        # 1. Validate contiguity (and pre-split structured payloads) BEFORE
        #    allocating send_comm_id so invalid inputs fail fast without
        #    desynchronizing send/recv sequence numbers.
        presplit: Optional[tuple[bytes, list[torch.Tensor], list[torch.Tensor]]] = None
        has_accel_payload = False
        if isinstance(object, torch.Tensor):
            if self._require_contiguous:
                self._check_contiguous([object])
            elif not object.is_contiguous():
                object = object.contiguous()
            has_accel_payload = not object.is_cpu
        else:
            presplit = self._wire_codec.split_payload(
                object,
                small_accel_inline_bytes=self._small_accel_inline_bytes,
                require_contiguous=self._require_contiguous,
            )
            has_accel_payload = bool(presplit[2])

        send_comm_id = next(self._send_comm_id_iter)
        self._next_send_comm_id = send_comm_id + 1

        # 2. Standalone / HTTP 2-rank path (no background work queues):
        #    execute synchronously on the caller's thread.
        if not self._start_work_queues:
            if async_op:
                raise ValueError(
                    f"Connection {self._name!r} was created with start_work_queues=False "
                    "and does not support async_op=True."
                )
            self._atomic_send(
                None,
                object=object,
                comm_id=send_comm_id,
                options=options,
                piggyback_payload=piggyback_payload,
                presplit=presplit,
            )
            return None

        # 3. Cluster work-queue path: map comm_id to a striped channel queue,
        #    record a stream event so the async worker waits for producer
        #    kernels on any accelerator tensors, then enqueue or run in order.
        queue_index = send_comm_id % Connection.POOL_SIZE
        send_work = AsyncFuncWork(
            partial(self._run_guarded, "send", self._atomic_send),
            object=object,
            comm_id=send_comm_id,
            options=options,
            piggyback_payload=piggyback_payload,
            presplit=presplit,
            pass_self=True,
            **self._async_retry_kwargs(
                "send", async_op, "_send_work_queues", queue_index, options
            ),
        )
        self._watch_work(send_work, "send", send_comm_id, is_async=async_op)

        send_event = None
        platform = self._torch_platform()
        if (
            has_accel_payload
            and self._has_local_accelerator()
            and platform is not None
            and platform.is_initialized()
        ):
            send_event = platform.Event()
            send_event.record()

        if async_op:
            send_work._accel_device_index = self._capture_caller_accel_device(
                object if isinstance(object, torch.Tensor) else None
            )
            self._enqueue_async_work(
                "_send_work_queues", "send", send_work, send_comm_id, send_event
            )
            return send_work
        self._wait_for_sync_queue_idle("_send_work_queues", "send", send_comm_id)
        send_work(None)
        send_work.wait()
        return None

    def try_send_inline(self, obj: Any, *, max_bytes: int = 32768) -> bool:
        """Send a small tensor-free payload inline without blocking when the socket is ready.

        Used by HTTP 2-rank connections to avoid thread-pool handoff on small
        control/scalar envelopes when the underlying socket is immediately writable.
        """
        if (
            self._start_work_queues
            or self._require_delivery_ack
            or self._net_emu_manager is not None
            or self._transport is None
            or isinstance(obj, torch.Tensor)
        ):
            return False
        skeleton, cpu_tensors, accel_tensors = self._wire_codec.split_payload(
            obj,
            small_accel_inline_bytes=self._small_accel_inline_bytes,
            require_contiguous=self._require_contiguous,
        )
        if cpu_tensors or accel_tensors or len(skeleton) > max_bytes:
            return False
        channel_id = self._next_send_comm_id % Connection.POOL_SIZE
        sock = self._transport.get_ready_send_socket(channel_id)
        if sock is None:
            return False
        try:
            if not select.select([], [sock], [], 0.0)[1]:
                return False
        except OSError:
            return False
        send_comm_id = next(self._send_comm_id_iter)
        self._next_send_comm_id = send_comm_id + 1
        self._transport.send_bytes(skeleton, channel_id=channel_id, sync_ack=False)
        return True

    def peek_next_recv_inline_ready(self, *, max_bytes: int = 32768) -> bool:
        """Return ``True`` when the next incoming frame is a buffered small tensor-free skeleton."""
        if self._start_work_queues or self._transport is None:
            return False
        channel_id = self._next_recv_comm_id % Connection.POOL_SIZE
        return self._transport.peek_recv_inline_ready(
            channel_id, self._wire_codec._SPLIT_MAGIC, max_bytes
        )

    def register_next_recv_socket_callback(
        self, callback: Callable[[Any | None], None]
    ) -> tuple[Any | None, bool, int]:
        """Return ``(sock, closed, channel_id)`` if ready, else register ``callback``."""
        channel_id = self._next_recv_comm_id % Connection.POOL_SIZE
        if self._transport is None:
            return None, True, channel_id
        sock, closed = self._transport.register_recv_socket_callback(
            channel_id, callback
        )
        return sock, closed, channel_id

    def unregister_recv_socket_callback(
        self, channel_id: int, callback: Callable[[Any | None], None]
    ) -> None:
        """Unregister a pending callback from :meth:`register_next_recv_socket_callback`."""
        if self._transport is None:
            return
        self._transport.unregister_recv_socket_callback(channel_id, callback)

    def recv(
        self,
        async_op: bool = False,
        options: Optional[ConnectionOptions] = None,
    ) -> Any:
        """Receive an object sent by :meth:`send` from peer."""
        recv_comm_id = next(self._recv_comm_id_iter)
        self._next_recv_comm_id = recv_comm_id + 1

        if not self._start_work_queues:
            if async_op:
                raise ValueError(
                    f"Connection {self._name!r} was created with start_work_queues=False "
                    "and does not support async_op=True."
                )
            return self._atomic_recv(None, comm_id=recv_comm_id, options=options)

        queue_index = recv_comm_id % Connection.POOL_SIZE
        recv_work = AsyncFuncWork(
            partial(self._run_guarded, "recv", self._atomic_recv),
            comm_id=recv_comm_id,
            options=options,
            pass_self=True,
            **self._async_retry_kwargs(
                "recv", async_op, "_recv_work_queues", queue_index, options
            ),
        )
        self._watch_work(recv_work, "recv", recv_comm_id, is_async=async_op)

        if async_op:
            recv_work._accel_device_index = self._capture_caller_accel_device()
            self._enqueue_async_work(
                "_recv_work_queues", "recv", recv_work, recv_comm_id, None
            )
            return recv_work
        self._wait_for_sync_queue_idle("_recv_work_queues", "recv", recv_comm_id)
        recv_work(None)
        return recv_work.wait()

    def send_tensor(
        self,
        tensor: torch.Tensor,
        async_op: bool = False,
        options: Optional[ConnectionOptions] = None,
    ) -> Optional[AsyncFuncWork]:
        """Send a single pre-agreed contiguous tensor directly without metadata."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"send_tensor expects a torch.Tensor, got {type(tensor)}.")
        self._check_contiguous([tensor])
        send_comm_id = next(self._send_comm_id_iter)
        self._next_send_comm_id = send_comm_id + 1

        if not self._start_work_queues:
            if async_op:
                raise ValueError(
                    f"Connection {self._name!r} was created with start_work_queues=False "
                    "and does not support async_op=True."
                )
            self._atomic_send_tensor(
                None, tensor=tensor, comm_id=send_comm_id, options=options
            )
            return None

        queue_index = send_comm_id % Connection.POOL_SIZE
        send_work = AsyncFuncWork(
            partial(self._run_guarded, "send", self._atomic_send_tensor),
            tensor=tensor,
            comm_id=send_comm_id,
            options=options,
            pass_self=True,
            **self._async_retry_kwargs(
                "send_tensor", async_op, "_send_work_queues", queue_index, options
            ),
        )
        self._watch_work(send_work, "send", send_comm_id, is_async=async_op)

        send_event = None
        platform = self._torch_platform()
        if not tensor.is_cpu and platform is not None and platform.is_initialized():
            send_event = platform.Event()
            send_event.record()

        if async_op:
            send_work._accel_device_index = self._capture_caller_accel_device(tensor)
            self._enqueue_async_work(
                "_send_work_queues", "send", send_work, send_comm_id, send_event
            )
            return send_work
        self._wait_for_sync_queue_idle("_send_work_queues", "send_tensor", send_comm_id)
        send_work(None)
        send_work.wait()
        return None

    def recv_tensor(
        self,
        tensor: torch.Tensor,
        async_op: bool = False,
        options: Optional[ConnectionOptions] = None,
    ) -> Optional[AsyncFuncWork]:
        """Receive a single pre-allocated contiguous tensor in-place."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"recv_tensor expects a torch.Tensor, got {type(tensor)}.")
        self._check_contiguous([tensor])
        recv_comm_id = next(self._recv_comm_id_iter)
        self._next_recv_comm_id = recv_comm_id + 1

        if not self._start_work_queues:
            if async_op:
                raise ValueError(
                    f"Connection {self._name!r} was created with start_work_queues=False "
                    "and does not support async_op=True."
                )
            self._atomic_recv_tensor(
                None, tensor=tensor, comm_id=recv_comm_id, options=options
            )
            return None

        queue_index = recv_comm_id % Connection.POOL_SIZE
        recv_work = AsyncFuncWork(
            partial(self._run_guarded, "recv", self._atomic_recv_tensor),
            tensor=tensor,
            comm_id=recv_comm_id,
            options=options,
            pass_self=True,
            **self._async_retry_kwargs(
                "recv_tensor", async_op, "_recv_work_queues", queue_index, options
            ),
        )
        self._watch_work(recv_work, "recv", recv_comm_id, is_async=async_op)

        if async_op:
            recv_work._accel_device_index = self._capture_caller_accel_device(tensor)
            self._enqueue_async_work(
                "_recv_work_queues", "recv", recv_work, recv_comm_id, None
            )
            return recv_work
        self._wait_for_sync_queue_idle("_recv_work_queues", "recv_tensor", recv_comm_id)
        recv_work(None)
        return recv_work.wait()

    # ------------------------------------------------------------------
    # Atomic P2P implementations (bare tensor fast path + unified mixed split)
    # ------------------------------------------------------------------

    def _atomic_send(
        self,
        work: Optional[AsyncFuncWork],
        object: Any,
        comm_id: int,
        options: Optional[ConnectionOptions] = None,
        piggyback_payload: Optional[Any] = None,
        presplit: Optional[tuple[bytes, list[torch.Tensor], list[torch.Tensor]]] = None,
    ) -> None:
        self._ensure_initialized(options=options)

        # Path 1: Bare tensor fast path — skip container traversal, send a
        # compact metadata header, and transfer the tensor on its native plane.
        if isinstance(object, torch.Tensor):
            if self._require_contiguous:
                self._check_contiguous([object])
            is_cpu = object.is_cpu
            wire_tensors, compression_meta, leases = (
                self._compress_cpu_tensors([object]) if is_cpu else ([object], None, [])
            )
            try:
                if self._net_emu_manager is not None:
                    self._wait_for_net_emulation(wire_tensors[0], piggyback_payload)
                header: dict[str, Any] = {
                    "t": self.TAG_BARE_TENSOR,
                    "shape": list(object.shape),
                    "dtype": BinaryFrameCodec.dtype_to_wire_name(object.dtype),
                    "is_cpu": is_cpu,
                }
                if piggyback_payload is not None:
                    header["pb"] = piggyback_payload
                if compression_meta is not None:
                    header["comp"] = compression_meta
                self._send_meta_bytes(
                    header,
                    comm_id,
                    sync_ack=self._require_delivery_ack and not is_cpu,
                )
                try:
                    with self._track_payload_time(work):
                        if is_cpu:
                            self._send_raw(
                                wire_tensors[0],
                                self.CPU,
                                comm_id,
                                sync_ack=self._require_delivery_ack,
                            )
                        else:
                            self._send_accel_tensors([object], comm_id)
                except (EOFError, ConnectionError, OSError, TransportError):
                    raise
                except Exception as exc:
                    # Header is already on the wire; abort so peers do not desync.
                    self._abort_mid_transfer(
                        f"mid-transfer bare tensor send failed: {exc}"
                    )
                    raise TransportError(
                        f"Mid-transfer send failed on connection {self._name}: {exc}"
                    ) from exc
            finally:
                for lease in leases:
                    lease.release()
            return

        # Path 2: Nested/mixed containers — split into (RLS1 skeleton,
        # cpu_tensors, accel_tensors). Pure-scalar payloads with no tensors
        # skip the metadata wrapper and send the raw RLS1 bytes directly.
        if presplit is not None:
            skeleton, cpu_tensors, accel_tensors = presplit
        else:
            skeleton, cpu_tensors, accel_tensors = self._wire_codec.split_payload(
                object,
                small_accel_inline_bytes=self._small_accel_inline_bytes,
                require_contiguous=self._require_contiguous,
            )
        if (
            not cpu_tensors
            and not accel_tensors
            and piggyback_payload is None
            and self._net_emu_manager is None
        ):
            transport = self._get_ready_transport()
            transport.send_bytes(
                skeleton,
                channel_id=comm_id % Connection.POOL_SIZE,
                sync_ack=self._require_delivery_ack,
            )
            return
        # Path 3: Dual-plane transfer — send one TAG_STRUCTURED header (skeleton
        # + shapes/dtypes + optional compression metadata), stream CPU tensors
        # on the CPU plane, then route accelerator tensors on the accel plane.
        wire_cpu, compression_meta, leases = self._compress_cpu_tensors(cpu_tensors)
        try:
            if self._net_emu_manager is not None:
                self._wait_for_net_emulation(
                    skeleton, wire_cpu, accel_tensors, piggyback_payload
                )
            header = {
                "t": self.TAG_STRUCTURED,
                "skel": skeleton,
                "cpu": [
                    (list(t.shape), BinaryFrameCodec.dtype_to_wire_name(t.dtype))
                    for t in cpu_tensors
                ],
                "accel": [
                    (list(t.shape), BinaryFrameCodec.dtype_to_wire_name(t.dtype))
                    for t in accel_tensors
                ],
            }
            if piggyback_payload is not None:
                header["pb"] = piggyback_payload
            if compression_meta is not None:
                header["comp"] = compression_meta
            ack_on_header = self._require_delivery_ack and (
                not wire_cpu or bool(accel_tensors)
            )
            self._send_meta_bytes(header, comm_id, sync_ack=ack_on_header)
            try:
                with self._track_payload_time(work):
                    last_cpu_idx = len(wire_cpu) - 1
                    for idx, tensor in enumerate(wire_cpu):
                        self._send_raw(
                            tensor,
                            self.CPU,
                            comm_id,
                            sync_ack=(
                                self._require_delivery_ack
                                and not ack_on_header
                                and idx == last_cpu_idx
                            ),
                        )
                    if accel_tensors:
                        self._send_accel_tensors(accel_tensors, comm_id)
            except (EOFError, ConnectionError, OSError, TransportError):
                raise
            except Exception as exc:
                # Header is already on the wire; abort so peers do not desync.
                self._abort_mid_transfer(f"mid-transfer structured send failed: {exc}")
                raise TransportError(
                    f"Mid-transfer send failed on connection {self._name}: {exc}"
                ) from exc
        finally:
            for lease in leases:
                lease.release()

    def _atomic_recv(
        self,
        work: Optional[AsyncFuncWork],
        comm_id: int,
        options: Optional[ConnectionOptions] = None,
    ) -> Any:
        self._ensure_initialized(options=options)
        transport = self._get_ready_transport()
        # Fast path: bare RLS1 skeleton (no tensors, no metadata wrapper).
        raw_meta = transport.recv_bytes(channel_id=comm_id % Connection.POOL_SIZE)
        if len(raw_meta) >= 4 and raw_meta[:4] == self._wire_codec._SPLIT_MAGIC:
            return self._wire_codec.reassemble_payload(raw_meta, [], [])
        # Otherwise decode the RLF1/PKL1 header and dispatch by wire tag.
        header = self._decode_meta(raw_meta)
        tag = header["t"]
        has_pb = "pb" in header
        pb = header.get("pb")
        comp: Optional[TensorCompressionWireMetadata] = header.get("comp")

        if tag == self.TAG_BARE_TENSOR:
            shape = tuple(int(d) for d in header["shape"])
            dtype = BinaryFrameCodec.wire_name_to_dtype(str(header["dtype"]))
            is_cpu = bool(header["is_cpu"])
            with self._track_payload_time(work):
                if is_cpu:
                    if comp is not None and comp.compressed_numel[0] is not None:
                        cbytes = comp.compressed_numel[0]
                        wire_buf = torch.empty(cbytes, dtype=torch.uint8, device="cpu")
                        self._recv_raw(wire_buf, self.CPU, comm_id)
                        tensor = self._decompress_cpu_tensor(
                            wire_buf, shape, dtype, cbytes, comp.codec
                        )
                    else:
                        tensor = torch.empty(shape, dtype=dtype, device="cpu")
                        self._recv_raw(tensor, self.CPU, comm_id)
                else:
                    tensor = self._recv_accel_tensors([(shape, dtype)], comm_id)[0]
            return (tensor, pb) if has_pb else tensor

        if tag == self.TAG_STRUCTURED:
            cpu_specs = [
                (
                    tuple(int(d) for d in s),
                    BinaryFrameCodec.wire_name_to_dtype(str(dt)),
                )
                for s, dt in header["cpu"]
            ]
            accel_specs = [
                (
                    tuple(int(d) for d in s),
                    BinaryFrameCodec.wire_name_to_dtype(str(dt)),
                )
                for s, dt in header["accel"]
            ]
            cpu_tensors: list[torch.Tensor] = []
            with self._track_payload_time(work):
                for idx, (shape, dtype) in enumerate(cpu_specs):
                    cbytes = (
                        comp.compressed_numel[idx]
                        if comp is not None and idx < len(comp.compressed_numel)
                        else None
                    )
                    if cbytes is not None and comp is not None:
                        wire_buf = torch.empty(cbytes, dtype=torch.uint8, device="cpu")
                        self._recv_raw(wire_buf, self.CPU, comm_id)
                        cpu_tensors.append(
                            self._decompress_cpu_tensor(
                                wire_buf, shape, dtype, cbytes, comp.codec
                            )
                        )
                    else:
                        buf = torch.empty(shape, dtype=dtype, device="cpu")
                        self._recv_raw(buf, self.CPU, comm_id)
                        cpu_tensors.append(buf)
                accel_tensors = (
                    self._recv_accel_tensors(accel_specs, comm_id)
                    if accel_specs
                    else []
                )
            target_dev = (
                self._resolve_recv_accel_device
                if self._has_local_accelerator()
                else None
            )
            obj = self._wire_codec.reassemble_payload(
                header["skel"],
                cpu_tensors,
                accel_tensors,
                target_accel_device=target_dev,
            )
            return (obj, pb) if has_pb else obj

        raise ValueError(f"Unsupported Connection wire tag {tag!r}.")

    def _atomic_send_tensor(
        self,
        work: Optional[AsyncFuncWork],
        tensor: torch.Tensor,
        comm_id: int,
        options: Optional[ConnectionOptions] = None,
    ) -> None:
        self._ensure_initialized(options=options)
        self._wait_for_net_emulation(tensor)
        with self._track_payload_time(work):
            if tensor.is_cpu:
                self._send_raw(
                    tensor,
                    self.CPU,
                    comm_id,
                    sync_ack=self._require_delivery_ack,
                )
                return
            self._send_accel_tensors([tensor], comm_id)

    def _atomic_recv_tensor(
        self,
        work: Optional[AsyncFuncWork],
        tensor: torch.Tensor,
        comm_id: int,
        options: Optional[ConnectionOptions] = None,
    ) -> None:
        self._ensure_initialized(options=options)
        with self._track_payload_time(work):
            if tensor.is_cpu:
                self._recv_raw(tensor, self.CPU, comm_id)
                return
            self._recv_accel_tensors_into([tensor], comm_id)

    # ------------------------------------------------------------------
    # Accelerator tensor routing (CUDA IPC vs CCL vs pinned CPU staging)
    # ------------------------------------------------------------------

    def _sync_accel_devices(self, tensors: list[torch.Tensor]) -> None:
        for dev in {t.device for t in tensors if t.device.type != "cpu"}:
            self._sync_and_check_abort(dev)

    def _send_accel_tensors(self, tensors: list[torch.Tensor], comm_id: int) -> None:
        transport = self._get_ready_transport()
        if tensors and tensors[0].device.type != "cpu":
            AccelPlane.set_current_device(tensors[0].device)
        # Route accelerator tensors across four topology cases:
        # 1) No CCL and no IPC -> pipelined flat-slab CPU-SHM fallback.
        # 2) Same physical device across distinct PIDs (rel == 1) -> native IPC,
        #    persistent device-IPC slabs, or pipelined flat-slab CPU-SHM.
        # 3) Multi-device same-host peers (rel == 0) -> exchange per-tensor
        #    device IDs to partition same-device (IPC) vs cross-device (CCL/SHM).
        # 4) Different devices / nodes / same PID (rel == -1) -> coalesced CCL
        #    (or pipelined flat-slab CPU-SHM when CCL is unavailable).
        if not transport.has_accel_ccl and not self._can_use_ipc_with_peer():
            self._send_accel_chunks_via_cpu_shm(tensors, comm_id)
            return

        rel = self._check_same_device_with_peer()
        if rel == 1 and self._can_use_ipc_with_peer():
            self._send_accel_list_via_ipc(tensors, comm_id, send_specs=False)
            return
        if rel == 0 and self._can_use_ipc_with_peer():
            self._send_accel_list_uncertain(tensors, comm_id)
            return
        if not transport.has_accel_ccl:
            self._send_accel_chunks_via_cpu_shm(tensors, comm_id)
            return
        self._send_accel_coalesced_ccl(tensors, comm_id)

    def _recv_accel_tensors(
        self,
        specs: list[tuple[tuple[int, ...], torch.dtype]],
        comm_id: int,
    ) -> list[torch.Tensor]:
        transport = self._get_ready_transport()
        target_dev = self._resolve_recv_accel_device()
        if target_dev.type != "cpu":
            AccelPlane.set_current_device(target_dev)
        # Mirror _send_accel_tensors routing (fallback / IPC / uncertain / CCL).
        if target_dev.type == "cpu" or (
            not transport.has_accel_ccl and not self._can_use_ipc_with_peer()
        ):
            return self._recv_accel_chunks_via_cpu_shm(specs, target_dev, comm_id)

        rel = self._check_same_device_with_peer()
        if rel == 1 and self._can_use_ipc_with_peer():
            return self._recv_accel_list_via_ipc(target_dev, comm_id, specs=specs)
        if rel == 0 and self._can_use_ipc_with_peer():
            return self._recv_accel_list_uncertain(specs, target_dev, comm_id)

        if not transport.has_accel_ccl:
            return self._recv_accel_chunks_via_cpu_shm(specs, target_dev, comm_id)
        return self._recv_accel_coalesced_ccl(specs, target_dev, comm_id)

    def _recv_accel_tensors_into(
        self, targets: list[torch.Tensor], comm_id: int
    ) -> None:
        transport = self._get_ready_transport()
        if targets and targets[0].device.type != "cpu":
            AccelPlane.set_current_device(targets[0].device)
        specs = [(tuple(t.shape), t.dtype) for t in targets]
        # Mirror _send_accel_tensors routing into pre-allocated target buffers.
        if not transport.has_accel_ccl and not self._can_use_ipc_with_peer():
            if targets:
                self._recv_accel_chunks_via_cpu_shm(
                    specs, targets[0].device, comm_id, out_tensors=targets
                )
            return

        rel = self._check_same_device_with_peer()
        if rel == 1 and self._can_use_ipc_with_peer():
            self._recv_accel_list_via_ipc(
                targets[0].device, comm_id, out_tensors=targets, specs=specs
            )
            return
        if rel == 0 and self._can_use_ipc_with_peer():
            self._recv_accel_list_uncertain_into(targets, comm_id)
            return

        if not transport.has_accel_ccl:
            if targets:
                self._recv_accel_chunks_via_cpu_shm(
                    specs, targets[0].device, comm_id, out_tensors=targets
                )
            return
        if targets:
            self._recv_accel_coalesced_ccl(
                specs, targets[0].device, comm_id, out_tensors=targets
            )

    def _get_pinned_bounce_buffers(
        self,
        lane: str,
        channel_id: int,
        num_slots: int,
        needed_bytes: int,
        device_type: str,
    ) -> list[torch.Tensor]:
        """Return ``num_slots`` reusable host uint8 buffers (pinned for accel DMA)."""
        key = (lane, channel_id)
        with self._lock:
            bufs = list(self._cpu_shm_pinned_buffers.get(key, ()))
        alloc_size = min(max(needed_bytes, 1), _SHM_SLAB_CHUNK_BYTES)
        changed = False
        while len(bufs) < num_slots:
            bufs.append(self._alloc_bounce_buffer(alloc_size, device_type))
            changed = True
        for i in range(num_slots):
            if bufs[i].numel() < alloc_size or (
                device_type != "cpu" and not bufs[i].is_pinned()
            ):
                new_buf = self._alloc_bounce_buffer(alloc_size, device_type)
                if new_buf.numel() >= alloc_size:
                    bufs[i] = new_buf
                    changed = True
        if changed:
            with self._lock:
                self._cpu_shm_pinned_buffers[key] = list(bufs)
        return bufs[:num_slots]

    @staticmethod
    def _alloc_bounce_buffer(size_bytes: int, device_type: str) -> torch.Tensor:
        if device_type == "cpu":
            return torch.empty((size_bytes,), dtype=torch.uint8)
        try:
            return AccelPlane.empty_pinned((size_bytes,), torch.uint8, device_type)
        except RuntimeError:
            return torch.empty((size_bytes,), dtype=torch.uint8)

    def _send_accel_chunks_via_cpu_shm(
        self,
        tensors: list[torch.Tensor],
        comm_id: int,
        *,
        collective: bool = False,
        dst_rank: int = -1,
        lane: str = "p2p_tx",
    ) -> None:
        """Stream accelerator tensors through fixed 16 MB double-buffered pinned CPU-SHM.

        Phase 1 plans deterministic 16 MB chunks so tensors smaller than 256 KB
        coalesce into SHM frames and tensors larger than 32 MB stream without
        falling back to UDS sockets. Phase 2 overlaps async D2H DMA into two
        reusable pinned host bounce buffers with pipelined CPU-SHM writes.
        """
        if not tensors:
            return
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        specs = [(tuple(t.shape), t.dtype) for t in tensors]
        chunks = _plan_byte_stream_chunks(specs, _SHM_SLAB_CHUNK_BYTES)
        if not chunks:
            if self._require_delivery_ack:
                empty_u8 = torch.empty(0, dtype=torch.uint8)
                if collective:
                    self._broadcast_raw(
                        empty_u8, self.CPU, comm_id, self._rank, sync_ack=True
                    )
                else:
                    self._send_raw(empty_u8, self.CPU, comm_id, sync_ack=True)
            return

        src_dev = next(
            (t.device for t in tensors if t.device.type != "cpu"), torch.device("cpu")
        )
        if src_dev.type != "cpu":
            AccelPlane.set_current_device(src_dev)

        # Normalize each non-empty source tensor once to a flat contiguous uint8 view.
        u8_tensors: list[Optional[torch.Tensor]] = [
            _as_contiguous_u8(t) if t.numel() > 0 else None for t in tensors
        ]
        max_chunk = max(chunk_len for chunk_len, _ in chunks)
        num_slots = min(_PIPELINE_DEPTH, len(chunks))
        tx_bufs = self._get_pinned_bounce_buffers(
            lane, channel_id, num_slots, max_chunk, src_dev.type
        )
        # Use one temporary 16 MB device staging buffer only when a chunk packs
        # multiple small tensors so each chunk issues one bulk D2H DMA.
        need_dev_stage = src_dev.type != "cpu" and any(
            len(ops) >= 2 for _, ops in chunks
        )
        dev_stage = (
            torch.empty((max_chunk,), dtype=torch.uint8, device=src_dev)
            if need_dev_stage
            else None
        )
        tx_events = (
            [AccelPlane.create_event(src_dev) for _ in range(num_slots)]
            if src_dev.type != "cpu"
            else [None] * num_slots
        )

        def _enqueue_d2h(chunk_idx: int, slot: int) -> None:
            chunk_len, ops = chunks[chunk_idx]
            host_dst = tx_bufs[slot][:chunk_len]
            use_nb = src_dev.type != "cpu" and host_dst.is_pinned()
            if len(ops) == 1:
                t_idx, t_off, _, take = ops[0]
                src_u8 = u8_tensors[t_idx]
                assert src_u8 is not None
                host_dst[:take].copy_(src_u8[t_off : t_off + take], non_blocking=use_nb)
            elif dev_stage is not None:
                stage_view = dev_stage[:chunk_len]
                parts: list[torch.Tensor] = []
                pad_cache: dict[int, torch.Tensor] = {}
                cur_off = 0
                for t_idx, t_off, c_off, take in ops:
                    gap = c_off - cur_off
                    if gap > 0:
                        pad = pad_cache.get(gap)
                        if pad is None:
                            pad = torch.empty((gap,), dtype=torch.uint8, device=src_dev)
                            pad_cache[gap] = pad
                        parts.append(pad)
                    src_u8 = u8_tensors[t_idx]
                    assert src_u8 is not None
                    part = src_u8[t_off : t_off + take]
                    if part.device != src_dev:
                        part = part.to(src_dev)
                    parts.append(part)
                    cur_off = c_off + take
                torch.cat(parts, out=stage_view)
                host_dst.copy_(stage_view, non_blocking=use_nb)
            else:
                for t_idx, t_off, c_off, take in ops:
                    src_u8 = u8_tensors[t_idx]
                    assert src_u8 is not None
                    host_dst[c_off : c_off + take].copy_(
                        src_u8[t_off : t_off + take], non_blocking=use_nb
                    )
            ev = tx_events[slot]
            if ev is not None:
                ev.record()
            elif src_dev.type != "cpu":
                AccelPlane.sync_current_stream(src_dev)

        def _iter_tx_chunks() -> Iterator[torch.Tensor]:
            _enqueue_d2h(0, 0)
            for chunk_idx in range(len(chunks)):
                cur_slot = chunk_idx % num_slots
                # Overlap DMA of chunk_idx + 1 with CPU->SHM copy of chunk_idx.
                if chunk_idx + 1 < len(chunks) and num_slots > 1:
                    _enqueue_d2h(chunk_idx + 1, (chunk_idx + 1) % num_slots)
                ev = tx_events[cur_slot]
                if ev is not None:
                    ev.synchronize()
                chunk_len, _ = chunks[chunk_idx]
                yield tx_bufs[cur_slot][:chunk_len]

        if collective:
            transport.broadcast_cpu_pipelined(
                _iter_tx_chunks(),
                channel_id,
                dst_rank=dst_rank,
                total_count=len(chunks),
                max_inflight=_PIPELINE_DEPTH,
                sync_ack_last=self._require_delivery_ack,
            )
        else:
            transport.send_cpu_pipelined(
                _iter_tx_chunks(),
                channel_id,
                total_count=len(chunks),
                max_inflight=_PIPELINE_DEPTH,
                sync_ack_last=self._require_delivery_ack,
            )

    def _recv_accel_chunks_via_cpu_shm(
        self,
        specs: list[tuple[tuple[int, ...], torch.dtype]],
        target_device: torch.device,
        comm_id: int,
        *,
        out_tensors: Optional[list[torch.Tensor]] = None,
        collective: bool = False,
        src_rank: int = -1,
        lane: str = "p2p_rx",
    ) -> list[torch.Tensor]:
        """Receive accelerator tensors from fixed 16 MB double-buffered pinned CPU-SHM.

        Phase 1 pre-allocates contiguous destination views. Phase 2 receives each
        chunk into alternating pinned bounce buffers, launches async H2D copies
        with per-slot stream events, and synchronizes before returning.
        """
        if not specs:
            return []
        if target_device.type != "cpu":
            AccelPlane.set_current_device(target_device)

        chunks = _plan_byte_stream_chunks(specs, _SHM_SLAB_CHUNK_BYTES)
        copy_back: list[tuple[torch.Tensor, torch.Tensor]] = []
        results: list[torch.Tensor] = []
        dst_u8: list[Optional[torch.Tensor]] = []

        if out_tensors is not None:
            for dst in out_tensors:
                results.append(dst)
                if dst.numel() == 0:
                    dst_u8.append(None)
                elif dst.is_contiguous() and not dst.is_conj() and not dst.is_neg():
                    dst_u8.append(dst.detach().reshape(-1).view(torch.uint8))
                else:
                    tmp = torch.empty(dst.shape, dtype=dst.dtype, device=dst.device)
                    copy_back.append((dst, tmp))
                    dst_u8.append(tmp.reshape(-1).view(torch.uint8))
        else:
            for shape, dtype in specs:
                buf = torch.empty(shape, dtype=dtype, device=target_device)
                results.append(buf)
                dst_u8.append(
                    buf.reshape(-1).view(torch.uint8) if buf.numel() > 0 else None
                )

        if not chunks:
            if self._require_delivery_ack:
                empty_u8 = torch.empty(0, dtype=torch.uint8)
                if collective:
                    self._broadcast_raw(empty_u8, self.CPU, comm_id, src_rank)
                else:
                    self._recv_raw(empty_u8, self.CPU, comm_id)
            return results

        channel_id = comm_id % Connection.POOL_SIZE
        max_chunk = max(chunk_len for chunk_len, _ in chunks)
        num_slots = min(_PIPELINE_DEPTH, len(chunks))
        rx_bufs = self._get_pinned_bounce_buffers(
            lane, channel_id, num_slots, max_chunk, target_device.type
        )
        need_dev_stage = target_device.type != "cpu" and any(
            len(ops) >= 2 for _, ops in chunks
        )
        dev_stage = (
            torch.empty((max_chunk,), dtype=torch.uint8, device=target_device)
            if need_dev_stage
            else None
        )
        rx_events = (
            [AccelPlane.create_event(target_device) for _ in range(num_slots)]
            if target_device.type != "cpu"
            else [None] * num_slots
        )

        for chunk_idx, (chunk_len, ops) in enumerate(chunks):
            slot = chunk_idx % num_slots
            # Wait only for the previous H2D from this bounce slot before refilling it.
            if chunk_idx >= num_slots and rx_events[slot] is not None:
                rx_events[slot].synchronize()
            host_view = rx_bufs[slot][:chunk_len]
            if collective:
                self._broadcast_raw(host_view, self.CPU, comm_id, src_rank)
            else:
                self._recv_raw(host_view, self.CPU, comm_id)

            use_nb = target_device.type != "cpu" and host_view.is_pinned()
            if target_device.type == "cpu":
                for t_idx, t_off, c_off, take in ops:
                    target_u8 = dst_u8[t_idx]
                    assert target_u8 is not None
                    target_u8[t_off : t_off + take].copy_(
                        host_view[c_off : c_off + take]
                    )
            elif len(ops) == 1:
                t_idx, t_off, _, take = ops[0]
                target_u8 = dst_u8[t_idx]
                assert target_u8 is not None
                target_u8[t_off : t_off + take].copy_(
                    host_view[:take], non_blocking=use_nb
                )
                if rx_events[slot] is not None:
                    rx_events[slot].record()
                elif use_nb:
                    AccelPlane.sync_current_stream(target_device)
            elif dev_stage is not None:
                stage_view = dev_stage[:chunk_len]
                stage_view.copy_(host_view, non_blocking=use_nb)
                # Record right after H2D so host_view can be refilled while on-device
                # unpack runs in strict FIFO order on the same accelerator stream.
                if rx_events[slot] is not None:
                    rx_events[slot].record()
                elif use_nb:
                    AccelPlane.sync_current_stream(target_device)
                batch_dsts: list[torch.Tensor] = []
                batch_srcs: list[torch.Tensor] = []
                for t_idx, t_off, c_off, take in ops:
                    target_u8 = dst_u8[t_idx]
                    assert target_u8 is not None
                    batch_dsts.append(target_u8[t_off : t_off + take])
                    batch_srcs.append(stage_view[c_off : c_off + take])
                _copy_u8_pairs_batched(batch_dsts, batch_srcs)

        for orig, tmp in copy_back:
            with torch.no_grad():
                orig.copy_(tmp)
        if target_device.type != "cpu":
            self._sync_accel_devices(results)
        return results

    def _send_accel_coalesced_ccl(
        self, tensors: list[torch.Tensor], comm_id: int
    ) -> None:
        """Send accelerator tensors over CCL using 64 MB flat-slab coalescing."""
        if not tensors:
            return
        accel_dev = self._accel_device_type()
        specs = [(tuple(t.shape), t.dtype) for t in tensors]
        plan = _plan_accel_chunks(specs, _ACCEL_COALESCE_CHUNK_BYTES)
        src_dev = next(
            (t.device for t in tensors if t.device.type != "cpu"), torch.device("cpu")
        )
        for kind, payload, _ in plan:
            if kind == "direct":
                self._send_raw(tensors[payload], accel_dev, comm_id)
                continue
            slab = _pack_slab_cat(payload, tensors, src_dev)
            self._send_raw(slab, accel_dev, comm_id)
        self._sync_accel_devices(tensors)

    def _recv_accel_coalesced_ccl(
        self,
        specs: list[tuple[tuple[int, ...], torch.dtype]],
        target_device: torch.device,
        comm_id: int,
        *,
        out_tensors: Optional[list[torch.Tensor]] = None,
    ) -> list[torch.Tensor]:
        """Receive accelerator tensors over CCL using 64 MB flat-slab coalescing."""
        if not specs:
            return []
        accel_dev = self._accel_device_type()
        plan = _plan_accel_chunks(specs, _ACCEL_COALESCE_CHUNK_BYTES)
        results: list[Optional[torch.Tensor]] = (
            list(out_tensors) if out_tensors is not None else [None] * len(specs)
        )
        # Pre-populate zero-byte tensors locally without wire traffic.
        for idx, (shape, dtype) in enumerate(specs):
            if results[idx] is None and math.prod(shape) == 0:
                results[idx] = torch.empty(shape, dtype=dtype, device=target_device)

        for kind, payload, total_bytes in plan:
            if kind == "direct":
                idx = payload
                if results[idx] is None:
                    shape, dtype = specs[idx]
                    results[idx] = torch.empty(shape, dtype=dtype, device=target_device)
                self._recv_raw(results[idx], accel_dev, comm_id)
                continue
            slab = torch.empty((total_bytes,), dtype=torch.uint8, device=target_device)
            self._recv_raw(slab, accel_dev, comm_id)
            _unpack_slab_batched(slab, payload, specs, target_device, results)
        final_results: list[torch.Tensor] = results  # type: ignore[assignment]
        self._sync_accel_devices(final_results)
        return final_results

    def _broadcast_accel_coalesced(
        self,
        accel_tensors: list[torch.Tensor],
        accel_specs: list[tuple[tuple[int, ...], torch.dtype]],
        recv_accel_dev: torch.device,
        accel_dev: str,
        comm_id: int,
        src_rank: int,
        *,
        sync_after: bool = True,
    ) -> None:
        """Broadcast accelerator tensors in-place using flat-slab coalescing.

        Uses 64 MB slabs over accelerator CCL, 16 MB pipelined pinned CPU-SHM
        for 2-rank non-CCL connections, and 16 MB slabs over binomial-tree CPU
        broadcast for multi-rank non-CCL connections.
        """
        if not accel_specs:
            return
        transport = self._get_ready_transport()
        spec = self._get_ready_spec()
        if not transport.has_accel_ccl and spec.world_size == 2:
            lane = f"bcast_{src_rank}"
            if self._rank == src_rank:
                self._send_accel_chunks_via_cpu_shm(
                    accel_tensors,
                    comm_id,
                    collective=True,
                    dst_rank=1 - src_rank,
                    lane=lane,
                )
            else:
                self._recv_accel_chunks_via_cpu_shm(
                    accel_specs,
                    recv_accel_dev,
                    comm_id,
                    out_tensors=accel_tensors,
                    collective=True,
                    src_rank=src_rank,
                    lane=lane,
                )
            return

        chunk_bytes = (
            _ACCEL_COALESCE_CHUNK_BYTES
            if transport.has_accel_ccl
            else _SHM_SLAB_CHUNK_BYTES
        )
        plan = _plan_accel_chunks(accel_specs, chunk_bytes)
        if not plan:
            if not transport.has_accel_ccl and self._require_delivery_ack:
                empty_u8 = torch.empty(0, dtype=torch.uint8)
                self._broadcast_raw(
                    empty_u8,
                    self.CPU,
                    comm_id,
                    src_rank,
                    sync_ack=True,
                )
            return

        slab_dev = (
            next(
                (t.device for t in accel_tensors if t.device.type != "cpu"),
                torch.device("cpu"),
            )
            if self._rank == src_rank
            else recv_accel_dev
        )
        need_cpu_ack = self._require_delivery_ack and not transport.has_accel_ccl
        last_chunk_idx = len(plan) - 1
        for chunk_idx, (kind, payload, total_bytes) in enumerate(plan):
            sync_ack = need_cpu_ack and chunk_idx == last_chunk_idx
            if kind == "direct":
                self._broadcast_raw(
                    accel_tensors[payload],
                    accel_dev,
                    comm_id,
                    src_rank,
                    sync_ack=sync_ack,
                )
                continue
            if self._rank == src_rank:
                slab = _pack_slab_cat(payload, accel_tensors, slab_dev)
            else:
                slab = torch.empty((total_bytes,), dtype=torch.uint8, device=slab_dev)
            self._broadcast_raw(slab, accel_dev, comm_id, src_rank, sync_ack=sync_ack)
            if self._rank != src_rank:
                _unpack_slab_batched(
                    slab,
                    payload,
                    accel_specs,
                    slab_dev,
                    accel_tensors,  # type: ignore[arg-type]
                )
        if sync_after and (transport.has_accel_ccl or self._rank != src_rank):
            non_cpu = [t for t in accel_tensors if t.device.type != "cpu"]
            if non_cpu:
                self._sync_accel_devices(non_cpu)

    def _abort_mid_transfer(self, reason: str) -> None:
        """Abort the active transport after a partial frame has hit the wire."""
        try:
            self._get_ready_transport().abort(reason=reason)
        except Exception:
            pass

    def _send_accel_list_via_native_ipc(
        self,
        tensors: list[torch.Tensor],
        *,
        send_meta: Callable[[Any], None],
        recv_ack: Callable[[], None],
        send_specs: bool = True,
    ) -> None:
        """Send accelerator tensors via native CUDA/ROCm IPC with 64 MB slab coalescing.

        Single-tensor and oversized-only calls export handles directly with zero
        device copies; multi-tensor calls pack into 64 MB slabs streamed one slab
        per rendezvous to bound sender temporary HBM at 64 MB.
        """
        specs = [(tuple(t.shape), t.dtype) for t in tensors]
        plan = _plan_accel_chunks(specs, _ACCEL_COALESCE_CHUNK_BYTES)
        has_slab = any(kind == "slab" for kind, _, _ in plan)

        if not has_slab:
            for dev in {t.device for t in tensors if t.device.type != "cpu"}:
                AccelPlane.sync_current_stream(dev)
            try:
                handles = [AccelPlane.pack_ipc_tensor(t) for t in tensors]
            except RuntimeError as exc:
                self._abort_mid_transfer(f"CUDA IPC send failed: {exc}")
                raise TransportError(
                    f"CUDA IPC send failed on connection {self._name}: {exc}"
                ) from exc
            send_meta({"m": "direct", "h": handles})
            recv_ack()
            for dev in {t.device for t in tensors if t.device.type != "cpu"}:
                AccelPlane.ipc_collect(dev)
            return

        # Coalesced slab path: skip redundant spec encoding when receiver already
        # knows tensor shapes/dtypes from the outer envelope.
        if send_specs:
            raw_specs = [
                (list(shape), BinaryFrameCodec.dtype_to_wire_name(dtype))
                for shape, dtype in specs
            ]
            send_meta({"m": "coalesced", "specs": raw_specs})
        else:
            send_meta({"m": "coalesced"})
        src_dev = next(
            (t.device for t in tensors if t.device.type != "cpu"), torch.device("cpu")
        )
        for kind, payload, _ in plan:
            if kind == "direct":
                t = tensors[payload]
                AccelPlane.sync_current_stream(t.device)
                try:
                    handle = AccelPlane.pack_ipc_tensor(t)
                except RuntimeError as exc:
                    self._abort_mid_transfer(f"CUDA IPC send failed: {exc}")
                    raise TransportError(
                        f"CUDA IPC send failed on connection {self._name}: {exc}"
                    ) from exc
                send_meta(handle)
                recv_ack()
                AccelPlane.ipc_collect(t.device)
                continue

            slab = _pack_slab_cat(payload, tensors, src_dev)
            AccelPlane.sync_current_stream(src_dev)
            try:
                handle = AccelPlane.pack_ipc_tensor(slab)
            except RuntimeError as exc:
                self._abort_mid_transfer(f"CUDA IPC send failed: {exc}")
                raise TransportError(
                    f"CUDA IPC send failed on connection {self._name}: {exc}"
                ) from exc
            send_meta(handle)
            recv_ack()
            del slab
            AccelPlane.ipc_collect(src_dev)

    def _recv_accel_list_via_native_ipc(
        self,
        target_device: torch.device,
        *,
        recv_meta: Callable[[], Any],
        send_ack: Callable[[], None],
        out_tensors: Optional[list[torch.Tensor]] = None,
        specs: Optional[list[tuple[tuple[int, ...], torch.dtype]]] = None,
    ) -> list[torch.Tensor]:
        """Receive accelerator tensors from :meth:`_send_accel_list_via_native_ipc`."""
        msg = recv_meta()
        mode = msg["m"]
        if mode == "direct":
            handles = msg["h"]
            try:
                if out_tensors is not None:
                    results = [
                        AccelPlane.unpack_ipc_tensor(h, dst.device, out=dst)
                        for h, dst in zip(handles, out_tensors)
                    ]
                else:
                    results = [
                        AccelPlane.unpack_ipc_tensor(h, target_device) for h in handles
                    ]
            except RuntimeError as exc:
                self._abort_mid_transfer(f"CUDA IPC receive failed: {exc}")
                raise TransportError(
                    f"CUDA IPC receive failed on connection {self._name}: {exc}"
                ) from exc
            send_ack()
            ipc_devs = (
                {dst.device for dst in out_tensors if dst.device.type != "cpu"}
                if out_tensors is not None
                else ({target_device} if target_device.type != "cpu" else set())
            )
            for dev in ipc_devs:
                AccelPlane.ipc_collect(dev)
            return results

        if mode != "coalesced":
            self._abort_mid_transfer(f"Unexpected native IPC wire mode {mode!r}")
            raise TransportError(
                f"Unexpected native IPC wire mode {mode!r} on connection {self._name}."
            )

        resolved_specs = (
            [
                (
                    tuple(int(d) for d in shape),
                    BinaryFrameCodec.wire_name_to_dtype(str(dtype_name)),
                )
                for shape, dtype_name in msg["specs"]
            ]
            if "specs" in msg
            else specs
        )
        assert resolved_specs is not None, (
            "Coalesced native IPC receive expected specs either on wire or from caller."
        )
        plan = _plan_accel_chunks(resolved_specs, _ACCEL_COALESCE_CHUNK_BYTES)
        results_opt: list[Optional[torch.Tensor]] = (
            list(out_tensors)
            if out_tensors is not None
            else [None] * len(resolved_specs)
        )
        for idx, (shape, dtype) in enumerate(resolved_specs):
            if results_opt[idx] is None and math.prod(shape) == 0:
                results_opt[idx] = torch.empty(shape, dtype=dtype, device=target_device)

        for kind, payload, _ in plan:
            handle = recv_meta()
            try:
                if kind == "direct":
                    idx = payload
                    dst = out_tensors[idx] if out_tensors is not None else None
                    dst_dev = dst.device if dst is not None else target_device
                    results_opt[idx] = AccelPlane.unpack_ipc_tensor(
                        handle, dst_dev, out=dst
                    )
                else:
                    # Open remote slab once, unpack slices with batched copy,
                    # sync stream, and drop remote handle before ACKing.
                    with AccelPlane.open_ipc_tensor(
                        handle, target_device
                    ) as remote_slab:
                        _unpack_slab_batched(
                            remote_slab,
                            payload,
                            resolved_specs,
                            target_device,
                            results_opt,
                        )
                        AccelPlane.sync_current_stream(target_device)
            except RuntimeError as exc:
                self._abort_mid_transfer(f"CUDA IPC receive failed: {exc}")
                raise TransportError(
                    f"CUDA IPC receive failed on connection {self._name}: {exc}"
                ) from exc
            send_ack()
            AccelPlane.ipc_collect(target_device)

        return results_opt  # type: ignore[return-value]

    def _send_via_device_ipc_session(
        self,
        session: _DeviceIpcSlabSession,
        tensors: list[torch.Tensor],
        specs: list[tuple[tuple[int, ...], torch.dtype]],
        *,
        send_ready: Callable[[int], None],
        recv_done: Callable[[], int],
    ) -> None:
        """Stream tensors over persistent double-buffered raw device-IPC slabs."""
        chunks = _plan_byte_stream_chunks(specs, session.slab_bytes)
        if not chunks:
            return
        num_slabs = len(session.slabs)
        dev = session.device
        rt = session.runtime
        # Keep contiguous source views alive across all D2D copies.
        src_contigs: list[Optional[torch.Tensor]] = [
            t.detach().resolve_conj().resolve_neg().contiguous()
            if t.numel() > 0
            else None
            for t in tensors
        ]
        inflight = 0
        try:
            for chunk_idx, (_, ops) in enumerate(chunks):
                slot = chunk_idx % num_slabs
                if inflight >= num_slabs:
                    recv_done()
                    inflight -= 1
                slab_ptr, _ = session.slabs[slot]
                for t_idx, t_off, c_off, take in ops:
                    src_t = src_contigs[t_idx]
                    assert src_t is not None
                    rt.copy_d2d_async(
                        slab_ptr + c_off, src_t.data_ptr() + t_off, take, dev
                    )
                rt.sync_stream(dev)
                send_ready(slot)
                inflight += 1
            while inflight > 0:
                recv_done()
                inflight -= 1
        except Exception as exc:
            self._abort_mid_transfer(f"Device IPC slab send failed: {exc}")
            if isinstance(exc, TransportError):
                raise
            raise TransportError(
                f"Device IPC slab send failed on connection {self._name}: {exc}"
            ) from exc

    def _recv_via_device_ipc_session(
        self,
        session: _DeviceIpcSlabSession,
        specs: list[tuple[tuple[int, ...], torch.dtype]],
        target_device: torch.device,
        *,
        recv_ready: Callable[[], int],
        send_done: Callable[[int], None],
        out_tensors: Optional[list[torch.Tensor]] = None,
    ) -> list[torch.Tensor]:
        """Receive tensors from persistent double-buffered raw device-IPC slabs."""
        copy_back: list[tuple[torch.Tensor, torch.Tensor]] = []
        results: list[torch.Tensor] = []
        work_dsts: list[Optional[torch.Tensor]] = []
        if out_tensors is not None:
            for dst in out_tensors:
                results.append(dst)
                if dst.numel() == 0:
                    work_dsts.append(None)
                elif dst.is_contiguous() and not dst.is_conj() and not dst.is_neg():
                    work_dsts.append(dst)
                else:
                    tmp = torch.empty(dst.shape, dtype=dst.dtype, device=dst.device)
                    copy_back.append((dst, tmp))
                    work_dsts.append(tmp)
        else:
            for shape, dtype in specs:
                buf = torch.empty(shape, dtype=dtype, device=target_device)
                results.append(buf)
                work_dsts.append(buf if buf.numel() > 0 else None)

        chunks = _plan_byte_stream_chunks(specs, session.slab_bytes)
        if not chunks:
            return results
        num_slabs = len(session.slabs)
        dev = session.device
        rt = session.runtime
        try:
            for chunk_idx, (_, ops) in enumerate(chunks):
                slot = recv_ready()
                expected_slot = chunk_idx % num_slabs
                if slot != expected_slot:
                    raise RuntimeError(
                        f"Device IPC slab slot mismatch: expected {expected_slot}, got {slot}."
                    )
                remote_ptr, _ = session.slabs[slot]
                for t_idx, t_off, c_off, take in ops:
                    dst_t = work_dsts[t_idx]
                    assert dst_t is not None
                    rt.copy_d2d_async(
                        dst_t.data_ptr() + t_off, remote_ptr + c_off, take, dev
                    )
                rt.sync_stream(dev)
                send_done(slot)
        except Exception as exc:
            self._abort_mid_transfer(f"Device IPC slab receive failed: {exc}")
            if isinstance(exc, TransportError):
                raise
            raise TransportError(
                f"Device IPC slab receive failed on connection {self._name}: {exc}"
            ) from exc

        for orig, tmp in copy_back:
            with torch.no_grad():
                orig.copy_(tmp)
        if copy_back and target_device.type != "cpu":
            self._sync_accel_devices(results)
        return results

    def _send_accel_list_non_native_ipc(
        self,
        tensors: list[torch.Tensor],
        comm_id: int,
        *,
        lane: str,
        collective: bool,
        dst_rank: int,
        send_meta: Callable[[Any], None],
        recv_reply: Callable[[], Any],
        send_ready: Callable[[int], None],
        recv_done: Callable[[], int],
        send_specs: bool = True,
    ) -> None:
        """Send same-device tensors using raw device-IPC slabs or pipelined CPU-SHM."""
        specs = [(tuple(t.shape), t.dtype) for t in tensors]
        raw_specs = (
            [
                (list(shape), BinaryFrameCodec.dtype_to_wire_name(dtype))
                for shape, dtype in specs
            ]
            if send_specs
            else None
        )
        has_payload = any(t.numel() > 0 for t in tensors)
        runtime = self._get_device_ipc_runtime() if has_payload else None
        channel_id = comm_id % Connection.POOL_SIZE

        if runtime is not None:
            dev = next(
                (t.device for t in tensors if t.numel() > 0 and t.device.type != "cpu"),
                tensors[0].device,
            )
            sid = dev.index if dev.index is not None else 0
            session_key = (lane, channel_id, sid)
            session = self._device_ipc_sessions.get(session_key)
            if session is not None:
                hdr: dict[str, Any] = {"m": "dev_ipc", "sid": sid}
                if raw_specs is not None:
                    hdr["specs"] = raw_specs
                send_meta(hdr)
                self._send_via_device_ipc_session(
                    session,
                    tensors,
                    specs,
                    send_ready=send_ready,
                    recv_done=recv_done,
                )
                return

            # One-time handshake to establish persistent 2x32 MB exported slabs.
            init_hdr: dict[str, Any] = {
                "m": "dev_ipc_init",
                "sid": sid,
                "slab_bytes": _DEVICE_IPC_SLAB_BYTES,
            }
            if raw_specs is not None:
                init_hdr["specs"] = raw_specs
            send_meta(init_hdr)
            peer_probe = recv_reply()
            if peer_probe.get("ok"):
                peer_pid = peer_probe.get("pid")
                exported: list[tuple[int, bytes]] = []
                export_err: Optional[Exception] = None
                try:
                    for _ in range(_PIPELINE_DEPTH):
                        exported.append(
                            runtime.alloc_exported_slab(
                                _DEVICE_IPC_SLAB_BYTES, dev, peer_pid=peer_pid
                            )
                        )
                except Exception as exc:
                    export_err = exc
                    for ptr, key in exported:
                        with contextlib.suppress(Exception):
                            runtime.free_exported_slab(ptr, key)
                    exported.clear()

                if export_err is None:
                    send_meta({"ok": True, "keys": [k for _, k in exported]})
                    import_ack = recv_reply()
                    if import_ack.get("ok"):
                        session = _DeviceIpcSlabSession(
                            role="tx",
                            runtime=runtime,
                            device=dev,
                            slab_bytes=_DEVICE_IPC_SLAB_BYTES,
                            slabs=exported,
                        )
                        with self._lock:
                            self._device_ipc_sessions[session_key] = session
                        self._send_via_device_ipc_session(
                            session,
                            tensors,
                            specs,
                            send_ready=send_ready,
                            recv_done=recv_done,
                        )
                        return
                    # Receiver already closed any partially imported key before NACK.
                    for ptr, key in exported:
                        with contextlib.suppress(Exception):
                            runtime.free_exported_slab(ptr, key)
                    self._logger.warning(
                        "Device IPC slab import rejected on %s (%s); falling back to CPU-SHM.",
                        self._name,
                        import_ack.get("err", "unknown"),
                    )
                else:
                    send_meta({"ok": False})
                    self._logger.warning(
                        "Device IPC slab export failed on %s (%s); falling back to CPU-SHM.",
                        self._name,
                        export_err,
                    )
            self._device_ipc_slab_disabled = True
            self._send_accel_chunks_via_cpu_shm(
                tensors,
                comm_id,
                collective=collective,
                dst_rank=dst_rank,
                lane=lane,
            )
            return

        shm_hdr: dict[str, Any] = {"m": "cpu_shm"}
        if raw_specs is not None:
            shm_hdr["specs"] = raw_specs
        send_meta(shm_hdr)
        self._send_accel_chunks_via_cpu_shm(
            tensors,
            comm_id,
            collective=collective,
            dst_rank=dst_rank,
            lane=lane,
        )

    def _recv_accel_list_non_native_ipc(
        self,
        target_device: torch.device,
        comm_id: int,
        *,
        lane: str,
        collective: bool,
        src_rank: int,
        recv_meta: Callable[[], Any],
        send_reply: Callable[[Any], None],
        recv_ready: Callable[[], int],
        send_done: Callable[[int], None],
        out_tensors: Optional[list[torch.Tensor]] = None,
        specs: Optional[list[tuple[tuple[int, ...], torch.dtype]]] = None,
    ) -> list[torch.Tensor]:
        """Receive same-device tensors using raw device-IPC slabs or pipelined CPU-SHM."""
        msg = recv_meta()
        mode = msg["m"]
        resolved_specs = (
            [
                (
                    tuple(int(d) for d in shape),
                    BinaryFrameCodec.wire_name_to_dtype(str(dtype_name)),
                )
                for shape, dtype_name in msg["specs"]
            ]
            if "specs" in msg
            else specs
        )
        assert resolved_specs is not None, (
            "Non-native IPC receive expected specs either on wire or from caller."
        )
        channel_id = comm_id % Connection.POOL_SIZE

        if mode == "dev_ipc":
            sid = int(msg["sid"])
            session = self._device_ipc_sessions[(lane, channel_id, sid)]
            return self._recv_via_device_ipc_session(
                session,
                resolved_specs,
                target_device,
                recv_ready=recv_ready,
                send_done=send_done,
                out_tensors=out_tensors,
            )

        if mode == "dev_ipc_init":
            sid = int(msg["sid"])
            slab_bytes = int(msg["slab_bytes"])
            runtime = self._get_device_ipc_runtime()
            if runtime is None:
                send_reply({"ok": False})
                self._device_ipc_slab_disabled = True
                return self._recv_accel_chunks_via_cpu_shm(
                    resolved_specs,
                    target_device,
                    comm_id,
                    out_tensors=out_tensors,
                    collective=collective,
                    src_rank=src_rank,
                    lane=lane,
                )

            send_reply({"ok": True, "pid": runtime.get_peer_pid()})
            keys_msg = recv_meta()
            if keys_msg.get("ok"):
                imported: list[tuple[int, bytes]] = []
                import_err: Optional[Exception] = None
                try:
                    for key in keys_msg["keys"]:
                        key_b = bytes(key)
                        remote_ptr = runtime.import_slab(key_b, target_device)
                        imported.append((remote_ptr, key_b))
                except Exception as exc:
                    import_err = exc
                    for _, key_b in imported:
                        with contextlib.suppress(Exception):
                            runtime.close_imported_slab(key_b)
                    imported.clear()

                if import_err is None:
                    session = _DeviceIpcSlabSession(
                        role="rx",
                        runtime=runtime,
                        device=target_device,
                        slab_bytes=slab_bytes,
                        slabs=imported,
                    )
                    with self._lock:
                        self._device_ipc_sessions[(lane, channel_id, sid)] = session
                    send_reply({"ok": True})
                    return self._recv_via_device_ipc_session(
                        session,
                        resolved_specs,
                        target_device,
                        recv_ready=recv_ready,
                        send_done=send_done,
                        out_tensors=out_tensors,
                    )
                self._logger.warning(
                    "Device IPC slab import failed on %s (%s); falling back to CPU-SHM.",
                    self._name,
                    import_err,
                )
                send_reply({"ok": False, "err": str(import_err)})
            self._device_ipc_slab_disabled = True
            return self._recv_accel_chunks_via_cpu_shm(
                resolved_specs,
                target_device,
                comm_id,
                out_tensors=out_tensors,
                collective=collective,
                src_rank=src_rank,
                lane=lane,
            )

        if mode == "cpu_shm":
            return self._recv_accel_chunks_via_cpu_shm(
                resolved_specs,
                target_device,
                comm_id,
                out_tensors=out_tensors,
                collective=collective,
                src_rank=src_rank,
                lane=lane,
            )

        self._abort_mid_transfer(f"Unexpected non-native IPC wire mode {mode!r}")
        raise TransportError(
            f"Unexpected non-native IPC wire mode {mode!r} on connection {self._name}."
        )

    def _send_accel_list_via_ipc(
        self,
        tensors: list[torch.Tensor],
        comm_id: int,
        *,
        send_specs: bool = True,
    ) -> None:
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        if not self._supports_native_tensor_ipc():
            self._send_accel_list_non_native_ipc(
                tensors,
                comm_id,
                lane="p2p_tx",
                collective=False,
                dst_rank=self._peer_rank,
                send_meta=lambda obj: self._send_meta_bytes(obj, comm_id),
                recv_reply=lambda: self._recv_reply_meta_bytes(comm_id),
                send_ready=lambda slot: transport.send_bytes(
                    bytes([slot]), channel_id=channel_id
                ),
                recv_done=lambda: int(
                    transport.recv_reply_bytes(channel_id=channel_id)[0]
                ),
                send_specs=send_specs,
            )
            return

        self._send_accel_list_via_native_ipc(
            tensors,
            send_meta=lambda obj: self._send_meta_bytes(obj, comm_id),
            recv_ack=lambda: transport.recv_reply_bytes(channel_id=channel_id),
            send_specs=send_specs,
        )

    def _recv_accel_list_via_ipc(
        self,
        target_device: torch.device,
        comm_id: int,
        *,
        out_tensors: Optional[list[torch.Tensor]] = None,
        specs: Optional[list[tuple[tuple[int, ...], torch.dtype]]] = None,
    ) -> list[torch.Tensor]:
        transport = self._get_ready_transport()
        channel_id = comm_id % Connection.POOL_SIZE
        if not self._supports_native_tensor_ipc():
            return self._recv_accel_list_non_native_ipc(
                target_device,
                comm_id,
                lane="p2p_rx",
                collective=False,
                src_rank=self._peer_rank,
                recv_meta=lambda: self._recv_meta_bytes(comm_id),
                send_reply=lambda obj: self._send_reply_meta_bytes(obj, comm_id),
                recv_ready=lambda: int(transport.recv_bytes(channel_id=channel_id)[0]),
                send_done=lambda slot: transport.send_reply_bytes(
                    bytes([slot]), channel_id=channel_id
                ),
                out_tensors=out_tensors,
                specs=specs,
            )

        return self._recv_accel_list_via_native_ipc(
            target_device,
            recv_meta=lambda: self._recv_meta_bytes(comm_id),
            send_ack=lambda: transport.send_reply_bytes(b"\x01", channel_id=channel_id),
            out_tensors=out_tensors,
            specs=specs,
        )

    def _send_accel_list_uncertain(
        self, tensors: list[torch.Tensor], comm_id: int
    ) -> None:
        my_ids = [self._get_accelerator_device_identity(t.device) for t in tensors]
        self._send_meta_bytes(my_ids, comm_id)
        peer_id = self._recv_reply_meta_bytes(comm_id)

        ipc_tensors = [t for t, d in zip(tensors, my_ids) if d == peer_id]
        ccl_tensors = [t for t, d in zip(tensors, my_ids) if d != peer_id]
        if ipc_tensors:
            self._send_accel_list_via_ipc(ipc_tensors, comm_id, send_specs=False)
        if ccl_tensors:
            transport = self._get_ready_transport()
            if not transport.has_accel_ccl:
                self._send_accel_chunks_via_cpu_shm(ccl_tensors, comm_id)
            else:
                self._send_accel_coalesced_ccl(ccl_tensors, comm_id)

    def _recv_accel_list_uncertain(
        self,
        specs: list[tuple[tuple[int, ...], torch.dtype]],
        target_device: torch.device,
        comm_id: int,
    ) -> list[torch.Tensor]:
        peer_ids = self._recv_meta_bytes(comm_id)
        my_id = self._get_accelerator_device_identity(target_device)
        self._send_reply_meta_bytes(my_id, comm_id)

        ipc_indices = [i for i, d in enumerate(peer_ids) if d == my_id]
        ccl_indices = [i for i, d in enumerate(peer_ids) if d != my_id]

        results: list[Optional[torch.Tensor]] = [None] * len(specs)
        if ipc_indices:
            ipc_specs = [specs[idx] for idx in ipc_indices]
            ipc_received = self._recv_accel_list_via_ipc(
                target_device, comm_id, specs=ipc_specs
            )
            for idx, tensor in zip(ipc_indices, ipc_received):
                results[idx] = tensor
        if ccl_indices:
            ccl_specs = [specs[idx] for idx in ccl_indices]
            transport = self._get_ready_transport()
            if not transport.has_accel_ccl:
                ccl_received = self._recv_accel_chunks_via_cpu_shm(
                    ccl_specs, target_device, comm_id
                )
            else:
                ccl_received = self._recv_accel_coalesced_ccl(
                    ccl_specs, target_device, comm_id
                )
            for idx, tensor in zip(ccl_indices, ccl_received):
                results[idx] = tensor
        return results  # type: ignore[return-value]

    def _recv_accel_list_uncertain_into(
        self, targets: list[torch.Tensor], comm_id: int
    ) -> None:
        peer_ids = self._recv_meta_bytes(comm_id)
        my_id = self._get_accelerator_device_identity(targets[0].device)
        self._send_reply_meta_bytes(my_id, comm_id)

        ipc_targets = [t for t, d in zip(targets, peer_ids) if d == my_id]
        ccl_targets = [t for t, d in zip(targets, peer_ids) if d != my_id]
        if ipc_targets:
            ipc_specs = [(tuple(t.shape), t.dtype) for t in ipc_targets]
            self._recv_accel_list_via_ipc(
                ipc_targets[0].device,
                comm_id,
                out_tensors=ipc_targets,
                specs=ipc_specs,
            )
        if ccl_targets:
            ccl_specs = [(tuple(t.shape), t.dtype) for t in ccl_targets]
            transport = self._get_ready_transport()
            if not transport.has_accel_ccl:
                self._recv_accel_chunks_via_cpu_shm(
                    ccl_specs, ccl_targets[0].device, comm_id, out_tensors=ccl_targets
                )
            else:
                self._recv_accel_coalesced_ccl(
                    ccl_specs, ccl_targets[0].device, comm_id, out_tensors=ccl_targets
                )

    # ------------------------------------------------------------------
    # N-rank broadcast (preserving hybrid IPC + ring broadcast + mixed containers)
    # ------------------------------------------------------------------

    def broadcast(
        self,
        object: Any,
        src_addr: WorkerAddress,
        async_op: bool = False,
        options: Optional[ConnectionOptions] = None,
    ) -> Any:
        """Broadcast an arbitrary object from ``src_addr`` to every rank."""
        broadcast_comm_id = next(self._broadcast_comm_id_iter)
        platform = self._torch_platform()
        current_device = (
            platform.current_device()
            if (
                self._has_local_accelerator()
                and platform is not None
                and platform.is_initialized()
            )
            else None
        )

        if not self._start_work_queues:
            if async_op:
                raise ValueError(
                    f"Connection {self._name!r} was created with start_work_queues=False "
                    "and does not support async_op=True."
                )
            return self._atomic_broadcast(
                None,
                object=object,
                src_addr=src_addr,
                comm_id=broadcast_comm_id,
                current_device=current_device,
                options=options,
            )

        queue_index = broadcast_comm_id % Connection.POOL_SIZE
        broadcast_work = AsyncFuncWork(
            self._atomic_broadcast,
            object=object,
            src_addr=src_addr,
            comm_id=broadcast_comm_id,
            current_device=current_device,
            options=options,
            pass_self=True,
            **self._async_retry_kwargs(
                "broadcast", async_op, "_collective_work_queues", queue_index, options
            ),
        )
        self._watch_work(broadcast_work, None, broadcast_comm_id, is_async=async_op)

        broadcast_event = None
        if current_device is not None and platform is not None:
            broadcast_event = platform.Event()
            broadcast_event.record()

        if async_op:
            self._enqueue_async_work(
                "_collective_work_queues",
                "broadcast",
                broadcast_work,
                broadcast_comm_id,
                broadcast_event,
            )
            return broadcast_work
        self._wait_for_sync_queue_idle(
            "_collective_work_queues", "broadcast", broadcast_comm_id
        )
        broadcast_work(None)
        return broadcast_work.wait()

    def _broadcast_meta_object(self, obj: Any, comm_id: int, src_rank: int) -> Any:
        size_tensor = torch.empty(1, dtype=torch.long, device="cpu")
        if self._rank == src_rank:
            raw = self._encode_meta(obj)
            raw_tensor = torch.frombuffer(
                raw if isinstance(raw, bytearray) else bytearray(raw),
                dtype=torch.uint8,
            )
            size_tensor.fill_(raw_tensor.numel())
        self._broadcast_raw(
            size_tensor,
            self.CPU,
            comm_id,
            src_rank,
            sync_ack=self._require_delivery_ack,
        )
        nbytes = int(size_tensor.item())
        payload_tensor = (
            raw_tensor
            if self._rank == src_rank
            else torch.empty(nbytes, dtype=torch.uint8, device="cpu")
        )
        self._broadcast_raw(
            payload_tensor,
            self.CPU,
            comm_id,
            src_rank,
            sync_ack=self._require_delivery_ack,
        )
        if self._rank == src_rank:
            return obj
        return self._decode_meta(memoryview(payload_tensor.numpy()).cast("B"))

    def _atomic_broadcast(
        self,
        work: Optional[AsyncFuncWork],
        object: Any,
        src_addr: WorkerAddress,
        comm_id: int,
        current_device: Optional[int],
        options: Optional[ConnectionOptions] = None,
    ) -> Any:
        with self._bind_active_work(work):
            return self._atomic_broadcast_impl(
                work=work,
                object=object,
                src_addr=src_addr,
                comm_id=comm_id,
                current_device=current_device,
                options=options,
            )

    def _atomic_broadcast_impl(
        self,
        work: Optional[AsyncFuncWork],
        object: Any,
        src_addr: WorkerAddress,
        comm_id: int,
        current_device: Optional[int],
        options: Optional[ConnectionOptions] = None,
    ) -> Any:
        if current_device is not None:
            platform = self._torch_platform()
            if platform is not None:
                platform.set_device(current_device)

        self._ensure_initialized(options=options)
        src_rank = self._worker_addresses.index(src_addr)
        self._wait_for_net_emulation_broadcast(src_rank, object)

        if self._rank == src_rank:
            if isinstance(object, torch.Tensor):
                self._check_contiguous([object])
                meta = {
                    "t": self.TAG_BARE_TENSOR,
                    "shape": list(object.shape),
                    "dtype": BinaryFrameCodec.dtype_to_wire_name(object.dtype),
                    "is_cpu": object.is_cpu,
                }
                tensors_to_bcast: Optional[list[torch.Tensor]] = [object]
                cpu_mask = [object.is_cpu]
                tensor_specs = [(tuple(object.shape), object.dtype)]
                skel = None
            else:
                skel, cpu_t, accel_t = self._wire_codec.split_payload(
                    object,
                    require_contiguous=self._require_contiguous,
                )
                if self._require_contiguous:
                    self._check_contiguous(cpu_t + accel_t)
                tensors_to_bcast = cpu_t + accel_t
                cpu_mask = [True] * len(cpu_t) + [False] * len(accel_t)
                tensor_specs = [(tuple(t.shape), t.dtype) for t in tensors_to_bcast]
                meta = {
                    "t": self.TAG_STRUCTURED,
                    "skel": skel,
                    "n_cpu": len(cpu_t),
                    "specs": [
                        (list(s), BinaryFrameCodec.dtype_to_wire_name(dt))
                        for s, dt in tensor_specs
                    ],
                    "cpu_mask": cpu_mask,
                }
        else:
            meta = None
            tensors_to_bcast = None

        meta = self._broadcast_meta_object(meta, comm_id, src_rank)
        tag = meta["t"]

        if tag == self.TAG_BARE_TENSOR:
            shape = tuple(int(d) for d in meta["shape"])
            dtype = BinaryFrameCodec.wire_name_to_dtype(str(meta["dtype"]))
            is_cpu = bool(meta["is_cpu"])
            res = self._broadcast_tensor_list(
                tensors_to_bcast,
                tensor_specs=[(shape, dtype)],
                cpu_tensor_mask=[is_cpu],
                comm_id=comm_id,
                src_rank=src_rank,
                options=options,
                work=work,
            )
            return res[0]

        tensor_specs = [
            (
                tuple(int(d) for d in s),
                BinaryFrameCodec.wire_name_to_dtype(str(dt)),
            )
            for s, dt in meta["specs"]
        ]
        cpu_mask = list(meta["cpu_mask"])
        if not tensor_specs:
            return self._wire_codec.reassemble_payload(meta["skel"], [], [])

        all_tensors = self._broadcast_tensor_list(
            tensors_to_bcast,
            tensor_specs=tensor_specs,
            cpu_tensor_mask=cpu_mask,
            comm_id=comm_id,
            src_rank=src_rank,
            options=options,
            work=work,
        )
        n_cpu = int(meta["n_cpu"])
        if self._rank == src_rank:
            return object
        return self._wire_codec.reassemble_payload(
            meta["skel"],
            all_tensors[:n_cpu],
            all_tensors[n_cpu:],
            target_accel_device=self._resolve_recv_accel_device
            if self._has_local_accelerator()
            else None,
        )

    def _broadcast_tensor_list(
        self,
        tensors: Optional[list[torch.Tensor]],
        *,
        tensor_specs: list[tuple[tuple[int, ...], torch.dtype]],
        cpu_tensor_mask: list[bool],
        comm_id: int,
        src_rank: int,
        options: Optional[ConnectionOptions],
        work: Optional[AsyncFuncWork],
    ) -> list[torch.Tensor]:
        spec = self._get_ready_spec()
        has_accel = any(not m for m in cpu_tensor_mask)
        recv_accel_dev = (
            self._resolve_recv_accel_device() if has_accel else torch.device("cpu")
        )

        if self._should_use_ring_broadcast(src_rank, options, has_accel):
            ring_tensors = (
                tensors
                if self._rank == src_rank
                else [
                    torch.empty(
                        shape,
                        dtype=dtype,
                        device="cpu" if is_cpu else recv_accel_dev,
                    )
                    for (shape, dtype), is_cpu in zip(tensor_specs, cpu_tensor_mask)
                ]
            )
            with self._track_payload_time(work):
                return self._ring_broadcast_tensor_list(
                    ring_tensors,
                    src_rank=src_rank,
                    cpu_tensor_mask=cpu_tensor_mask,
                    options=options,
                )

        if not has_accel:
            broadcast_tensors = (
                tensors
                if self._rank == src_rank
                else [
                    torch.empty(shape, dtype=dtype, device="cpu")
                    for shape, dtype in tensor_specs
                ]
            )
            with self._track_payload_time(work):
                last_idx = len(broadcast_tensors) - 1
                for idx, tensor in enumerate(broadcast_tensors):
                    self._broadcast_raw(
                        tensor,
                        self.CPU,
                        comm_id,
                        src_rank,
                        sync_ack=self._require_delivery_ack and idx == last_idx,
                    )
            return broadcast_tensors

        definitely_same, uncertain, diff_dev = self._classify_broadcast_ranks(src_rank)
        diff_dev_groups = self._group_ranks_by_device(diff_dev)
        diff_dev_repr = [g[0] for g in diff_dev_groups]
        diff_dev_ipc_recv = [r for g in diff_dev_groups for r in g[1:]]

        skip_accel_prealloc = self._rank != src_rank and (
            self._rank in definitely_same
            or self._rank in uncertain
            or self._rank in diff_dev_ipc_recv
        )
        broadcast_tensors = (
            tensors
            if self._rank == src_rank
            else [
                None
                if (not is_cpu and skip_accel_prealloc)
                else torch.empty(
                    shape,
                    dtype=dtype,
                    device="cpu" if is_cpu else recv_accel_dev,
                )
                for (shape, dtype), is_cpu in zip(tensor_specs, cpu_tensor_mask)
            ]
        )

        accel_dev = (
            self.CPU
            if (self._rank != src_rank and recv_accel_dev.type == "cpu")
            else self._accel_device_type()
        )
        sub_conn_to_sync: Optional[tuple[Connection, list[torch.Tensor]]] = None
        with self._track_payload_time(work):
            accel_tensors = [
                t for t, is_cpu in zip(broadcast_tensors, cpu_tensor_mask) if not is_cpu
            ]
            accel_specs = [
                tspec
                for tspec, is_cpu in zip(tensor_specs, cpu_tensor_mask)
                if not is_cpu
            ]
            if not definitely_same and not uncertain and not diff_dev_ipc_recv:
                self._broadcast_accel_coalesced(
                    accel_tensors,
                    accel_specs,
                    recv_accel_dev,
                    accel_dev,
                    comm_id,
                    src_rank,
                )
                cpu_indices = [i for i, is_cpu in enumerate(cpu_tensor_mask) if is_cpu]
                last_cpu_idx = cpu_indices[-1] if cpu_indices else -1
                for idx in cpu_indices:
                    self._broadcast_raw(
                        broadcast_tensors[idx],
                        self.CPU,
                        comm_id,
                        src_rank,
                        sync_ack=self._require_delivery_ack and idx == last_cpu_idx,
                    )
                return broadcast_tensors

            if spec.world_size == 2 and (definitely_same or uncertain):
                if definitely_same:
                    received = self._broadcast_accel_list_via_ipc_2rank(
                        accel_tensors,
                        recv_accel_dev,
                        comm_id,
                        src_rank,
                        specs=accel_specs,
                    )
                else:
                    received = self._broadcast_accel_list_uncertain_2rank(
                        accel_tensors,
                        accel_specs,
                        recv_accel_dev,
                        accel_dev,
                        comm_id,
                        src_rank,
                    )
                if self._rank != src_rank:
                    self._fill_accel_slots(broadcast_tensors, cpu_tensor_mask, received)
            elif self._rank == src_rank:
                # Pre-initialize all sub-connections on the caller thread before
                # overlapping same-device IPC/SHM with cross-device CCL broadcast.
                same_jobs: list[tuple[Connection, int]] = []
                for dst in definitely_same:
                    sub = self._get_or_create_sub_connection(src_rank, dst)
                    sub._ensure_initialized(options=options)
                    same_jobs.append((sub, next(sub._send_comm_id_iter)))
                uncertain_jobs: list[tuple[Connection, int]] = []
                for dst in uncertain:
                    sub = self._get_or_create_sub_connection(src_rank, dst)
                    sub._ensure_initialized(options=options)
                    uncertain_jobs.append((sub, next(sub._send_comm_id_iter)))
                diff_sub_info: Optional[tuple[Connection, int, int]] = None
                if diff_dev_repr:
                    diff_sub, sub_src = self._get_or_create_diff_dev_sub_connection(
                        src_rank, diff_dev_repr
                    )
                    diff_sub._ensure_initialized(options=options)
                    diff_sub_info = (
                        diff_sub,
                        sub_src,
                        next(diff_sub._broadcast_comm_id_iter),
                    )

                def _run_same_device_fanout(
                    src_dev: Optional[torch.device], *, use_dedicated_stream: bool
                ) -> None:
                    if src_dev is not None and src_dev.type != "cpu":
                        AccelPlane.set_current_device(src_dev)
                    stream_guard = (
                        AccelPlane.dedicated_stream(src_dev)
                        if (
                            use_dedicated_stream
                            and src_dev is not None
                            and src_dev.type != "cpu"
                        )
                        else nullcontext()
                    )
                    with stream_guard:
                        for sub, cid in same_jobs:
                            sub._send_accel_list_via_ipc(
                                accel_tensors, cid, send_specs=False
                            )
                        for sub, cid in uncertain_jobs:
                            sub._send_accel_list_uncertain(accel_tensors, cid)

                if (same_jobs or uncertain_jobs) and diff_sub_info is not None:
                    if accel_tensors:
                        self._sync_accel_devices(accel_tensors)
                    src_dev = (
                        accel_tensors[0].device
                        if accel_tensors and accel_tensors[0].device.type != "cpu"
                        else None
                    )
                    same_err: list[Optional[BaseException]] = [None]

                    def _fanout_worker() -> None:
                        try:
                            _run_same_device_fanout(src_dev, use_dedicated_stream=True)
                        except BaseException as exc:
                            same_err[0] = exc

                    fanout_thread = threading.Thread(
                        target=_fanout_worker,
                        name=f"rlinf-bcast-fanout-{self._name}",
                        daemon=True,
                    )
                    fanout_thread.start()
                    diff_err: Optional[BaseException] = None
                    try:
                        diff_sub, sub_src, sub_cid = diff_sub_info
                        diff_sub._broadcast_accel_coalesced(
                            accel_tensors,
                            accel_specs,
                            recv_accel_dev,
                            accel_dev,
                            sub_cid,
                            sub_src,
                            sync_after=False,
                        )
                        if (
                            accel_tensors
                            and diff_sub._get_ready_transport().has_accel_ccl
                        ):
                            sub_conn_to_sync = (diff_sub, accel_tensors)
                    except BaseException as exc:
                        diff_err = exc
                        raise
                    finally:
                        fanout_thread.join()
                    if diff_err is None and same_err[0] is not None:
                        raise same_err[0]
                else:
                    _run_same_device_fanout(None, use_dedicated_stream=False)
                    if diff_sub_info is not None:
                        diff_sub, sub_src, sub_cid = diff_sub_info
                        diff_sub._broadcast_accel_coalesced(
                            accel_tensors,
                            accel_specs,
                            recv_accel_dev,
                            accel_dev,
                            sub_cid,
                            sub_src,
                            sync_after=False,
                        )
                        if (
                            accel_tensors
                            and diff_sub._get_ready_transport().has_accel_ccl
                        ):
                            sub_conn_to_sync = (diff_sub, accel_tensors)
            elif self._rank in definitely_same:
                sub = self._get_or_create_sub_connection(src_rank, self._rank)
                sub._ensure_initialized(options=options)
                received = sub._recv_accel_list_via_ipc(
                    recv_accel_dev, next(sub._recv_comm_id_iter), specs=accel_specs
                )
                self._fill_accel_slots(broadcast_tensors, cpu_tensor_mask, received)
            elif self._rank in uncertain:
                sub = self._get_or_create_sub_connection(src_rank, self._rank)
                sub._ensure_initialized(options=options)
                received = sub._recv_accel_list_uncertain(
                    accel_specs, recv_accel_dev, next(sub._recv_comm_id_iter)
                )
                self._fill_accel_slots(broadcast_tensors, cpu_tensor_mask, received)
            elif self._rank in diff_dev_repr:
                sub, sub_src = self._get_or_create_diff_dev_sub_connection(
                    src_rank, diff_dev_repr
                )
                sub._ensure_initialized(options=options)
                sub_cid = next(sub._broadcast_comm_id_iter)
                same_peers = next(g[1:] for g in diff_dev_groups if g[0] == self._rank)
                sub._broadcast_accel_coalesced(
                    accel_tensors,
                    accel_specs,
                    recv_accel_dev,
                    accel_dev,
                    sub_cid,
                    sub_src,
                    sync_after=bool(same_peers),
                )
                if same_peers:
                    if not accel_tensors:
                        AccelPlane.sync_current_stream(recv_accel_dev)
                    for peer in same_peers:
                        ipc_sub = self._get_or_create_sub_connection(self._rank, peer)
                        ipc_sub._ensure_initialized(options=options)
                        ipc_sub._send_accel_list_via_ipc(
                            accel_tensors,
                            next(ipc_sub._send_comm_id_iter),
                            send_specs=False,
                        )
                elif accel_tensors and sub._get_ready_transport().has_accel_ccl:
                    sub_conn_to_sync = (sub, accel_tensors)
            else:
                repr_rank = next(g[0] for g in diff_dev_groups if self._rank in g)
                ipc_sub = self._get_or_create_sub_connection(repr_rank, self._rank)
                ipc_sub._ensure_initialized(options=options)
                received = ipc_sub._recv_accel_list_via_ipc(
                    recv_accel_dev, next(ipc_sub._recv_comm_id_iter), specs=accel_specs
                )
                self._fill_accel_slots(broadcast_tensors, cpu_tensor_mask, received)

            cpu_indices = [i for i, is_cpu in enumerate(cpu_tensor_mask) if is_cpu]
            last_cpu_idx = cpu_indices[-1] if cpu_indices else -1
            for idx, tensor in enumerate(broadcast_tensors):
                if cpu_tensor_mask[idx]:
                    self._broadcast_raw(
                        tensor,
                        self.CPU,
                        comm_id,
                        src_rank,
                        sync_ack=self._require_delivery_ack and idx == last_cpu_idx,
                    )

        if sub_conn_to_sync is not None:
            sub_conn_to_sync[0]._sync_accel_devices(sub_conn_to_sync[1])

        return broadcast_tensors

    def _broadcast_accel_list_via_ipc_2rank(
        self,
        accel_tensors: list[Any],
        recv_accel_dev: torch.device,
        comm_id: int,
        src_rank: int,
        *,
        specs: Optional[list[tuple[tuple[int, ...], torch.dtype]]] = None,
    ) -> list[torch.Tensor]:
        """Exchange 2-rank same-device accel tensors strictly over the collective channel."""
        dst_rank = 1 - src_rank
        send_specs = specs is None

        def _send_tok(slot: int, from_rank: int) -> None:
            tok = torch.tensor([slot], dtype=torch.uint8, device="cpu")
            self._broadcast_raw(tok, self.CPU, comm_id, from_rank)

        def _recv_tok(from_rank: int) -> int:
            tok = torch.empty(1, dtype=torch.uint8, device="cpu")
            self._broadcast_raw(tok, self.CPU, comm_id, from_rank)
            return int(tok[0].item())

        if not self._supports_native_tensor_ipc():
            lane = f"bcast_{src_rank}"
            if self._rank == src_rank:
                self._send_accel_list_non_native_ipc(
                    accel_tensors,
                    comm_id,
                    lane=lane,
                    collective=True,
                    dst_rank=dst_rank,
                    send_meta=lambda obj: self._broadcast_meta_object(
                        obj, comm_id, src_rank
                    ),
                    recv_reply=lambda: self._broadcast_meta_object(
                        None, comm_id, dst_rank
                    ),
                    send_ready=lambda slot: _send_tok(slot, src_rank),
                    recv_done=lambda: _recv_tok(dst_rank),
                    send_specs=send_specs,
                )
                return accel_tensors
            return self._recv_accel_list_non_native_ipc(
                recv_accel_dev,
                comm_id,
                lane=lane,
                collective=True,
                src_rank=src_rank,
                recv_meta=lambda: self._broadcast_meta_object(None, comm_id, src_rank),
                send_reply=lambda obj: self._broadcast_meta_object(
                    obj, comm_id, dst_rank
                ),
                recv_ready=lambda: _recv_tok(src_rank),
                send_done=lambda slot: _send_tok(slot, dst_rank),
                specs=specs,
            )

        if self._rank == src_rank:
            self._send_accel_list_via_native_ipc(
                accel_tensors,
                send_meta=lambda obj: self._broadcast_meta_object(
                    obj, comm_id, src_rank
                ),
                recv_ack=lambda: _recv_tok(dst_rank),
                send_specs=send_specs,
            )
            return accel_tensors

        def _send_bcast_ack() -> None:
            ack = torch.ones(1, dtype=torch.uint8, device="cpu")
            self._broadcast_raw(
                ack,
                self.CPU,
                comm_id,
                dst_rank,
                sync_ack=self._require_delivery_ack,
            )

        return self._recv_accel_list_via_native_ipc(
            recv_accel_dev,
            recv_meta=lambda: self._broadcast_meta_object(None, comm_id, src_rank),
            send_ack=_send_bcast_ack,
            specs=specs,
        )

    def _broadcast_accel_list_uncertain_2rank(
        self,
        accel_tensors: list[Any],
        accel_specs: list[tuple[tuple[int, ...], torch.dtype]],
        recv_accel_dev: torch.device,
        accel_dev: str,
        comm_id: int,
        src_rank: int,
    ) -> list[torch.Tensor]:
        """Exchange 2-rank uncertain-device accel tensors strictly over the collective channel."""
        dst_rank = 1 - src_rank
        src_ids = self._broadcast_meta_object(
            [self._get_accelerator_device_identity(t.device) for t in accel_tensors]
            if self._rank == src_rank
            else None,
            comm_id,
            src_rank,
        )
        dst_id = self._broadcast_meta_object(
            self._get_accelerator_device_identity(recv_accel_dev)
            if self._rank == dst_rank
            else None,
            comm_id,
            dst_rank,
        )
        ipc_indices = [i for i, d in enumerate(src_ids) if d == dst_id]
        ccl_indices = [i for i, d in enumerate(src_ids) if d != dst_id]
        results: list[Optional[torch.Tensor]] = (
            list(accel_tensors) if self._rank == src_rank else [None] * len(accel_specs)
        )
        if ipc_indices:
            ipc_specs = [accel_specs[i] for i in ipc_indices]
            ipc_in = (
                [accel_tensors[i] for i in ipc_indices]
                if self._rank == src_rank
                else []
            )
            ipc_out = self._broadcast_accel_list_via_ipc_2rank(
                ipc_in, recv_accel_dev, comm_id, src_rank, specs=ipc_specs
            )
            if self._rank != src_rank:
                for idx, tensor in zip(ipc_indices, ipc_out):
                    results[idx] = tensor
        if ccl_indices:
            ccl_specs = [accel_specs[idx] for idx in ccl_indices]
            ccl_bufs: list[torch.Tensor] = (
                [accel_tensors[idx] for idx in ccl_indices]
                if self._rank == src_rank
                else [
                    torch.empty(shape, dtype=dtype, device=recv_accel_dev)
                    for shape, dtype in ccl_specs
                ]
            )
            self._broadcast_accel_coalesced(
                ccl_bufs, ccl_specs, recv_accel_dev, accel_dev, comm_id, src_rank
            )
            if self._rank != src_rank:
                for idx, buf in zip(ccl_indices, ccl_bufs):
                    results[idx] = buf
        return results  # type: ignore[return-value]

    @staticmethod
    def _fill_accel_slots(
        broadcast_tensors: list[Any],
        cpu_tensor_mask: list[bool],
        received: list[torch.Tensor],
    ) -> None:
        it = iter(received)
        for i, is_cpu in enumerate(cpu_tensor_mask):
            if not is_cpu:
                broadcast_tensors[i] = next(it)

    @staticmethod
    def _peer_node_and_devs(peer: Any) -> tuple[Any, tuple[int, ...]]:
        w = peer.worker_info
        if w is not None:
            return w.cluster_node_rank, tuple(w.available_accelerators)
        node_key = peer.node_rank if peer.node_rank is not None else peer.host_id
        return node_key, tuple(peer.global_accelerator_ids)

    def _classify_broadcast_ranks(
        self, src_rank: int
    ) -> tuple[list[int], list[int], list[int]]:
        spec = self._get_ready_spec()
        src_node, src_dev_tuple = Connection._peer_node_and_devs(spec.peers[src_rank])
        src_devs = set(src_dev_tuple)
        definitely_same: list[int] = []
        uncertain: list[int] = []
        definitely_diff: list[int] = []
        for i, peer in enumerate(spec.peers):
            if i == src_rank:
                continue
            peer_node, peer_dev_tuple = Connection._peer_node_and_devs(peer)
            if (
                src_node is None
                or peer_node is None
                or peer_node != src_node
                or not (src_devs & set(peer_dev_tuple))
            ):
                definitely_diff.append(i)
            elif len(src_dev_tuple) == 1 and len(peer_dev_tuple) == 1:
                definitely_same.append(i)
            else:
                uncertain.append(i)
        return definitely_same, uncertain, definitely_diff

    def _group_ranks_by_device(self, ranks: list[int]) -> list[list[int]]:
        spec = self._get_ready_spec()
        groups: dict[tuple[Any, int], list[int]] = {}
        singletons: list[list[int]] = []
        for r in ranks:
            node_key, devs = Connection._peer_node_and_devs(spec.peers[r])
            if node_key is not None and len(devs) == 1:
                groups.setdefault((node_key, devs[0]), []).append(r)
            else:
                singletons.append([r])
        return list(groups.values()) + singletons

    def _get_or_create_sub_connection(self, src_rank: int, dst_rank: int) -> Connection:
        key = (src_rank, dst_rank)
        with self._lock:
            existing = self._ipc_sub_connections.get(key)
            if existing is not None:
                return existing
            if self._closed or self._shut_down:
                raise TransportError(f"Connection {self._name!r} has been shut down.")
        spec = self._get_ready_spec()
        if self._sub_connection_factory is None:
            raise TransportError(
                f"Connection {self._name!r} expected a sub_connection_factory to open sub-connection, got None."
            )
        src_addr = spec.peers[src_rank].address
        dst_addr = spec.peers[dst_rank].address
        sub_addrs = sorted([src_addr, dst_addr])
        lo, hi = (src_rank, dst_rank) if src_rank <= dst_rank else (dst_rank, src_rank)
        sub_name = f"bcast-sub-{self._name}-{lo}-{hi}"
        sub_conn = self._sub_connection_factory(
            sub_addrs, name=sub_name, start_work_queues=False
        )
        if sub_conn is self:
            return self
        with self._lock:
            if self._closed or self._shut_down:
                raise TransportError(f"Connection {self._name!r} has been shut down.")
            self._ipc_sub_connections[key] = sub_conn
            return sub_conn

    def _get_or_create_diff_dev_sub_connection(
        self, src_rank: int, diff_dev_repr_ranks: list[int]
    ) -> tuple[Connection, int]:
        with self._lock:
            existing = self._diff_dev_broadcast_sub_connections.get(src_rank)
            if existing is not None:
                return existing
            if self._closed or self._shut_down:
                raise TransportError(f"Connection {self._name!r} has been shut down.")
        spec = self._get_ready_spec()
        if self._sub_connection_factory is None:
            raise TransportError(
                f"Connection {self._name!r} expected a sub_connection_factory to open diff-device broadcast sub-connection, got None."
            )
        src_addr = spec.peers[src_rank].address
        diff_addrs = [spec.peers[r].address for r in diff_dev_repr_ranks]
        sub_addrs = sorted([src_addr, *diff_addrs])
        sub_src = sub_addrs.index(src_addr)
        if sorted(self._worker_addresses) == sub_addrs:
            return self, sub_src
        sub_name = f"bcast-diff-{self._name}-{src_rank}"
        sub_conn = self._sub_connection_factory(
            sub_addrs, name=sub_name, start_work_queues=False
        )
        if sub_conn is self:
            return self, sub_src
        with self._lock:
            if self._closed or self._shut_down:
                raise TransportError(f"Connection {self._name!r} has been shut down.")
            self._diff_dev_broadcast_sub_connections[src_rank] = (sub_conn, sub_src)
            return sub_conn, sub_src

    def _should_use_ring_broadcast(
        self,
        src_rank: int,
        options: Optional[ConnectionOptions],
        has_accel_tensor: bool,
    ) -> bool:
        spec = self._get_ready_spec()
        receivers = [i for i in range(spec.world_size) if i != src_rank]
        if len(receivers) < 2:
            return False
        same, uncertain, diff = self._classify_broadcast_ranks(src_rank)
        if same or uncertain:
            return False
        if has_accel_tensor and any(
            len(g) > 1 for g in self._group_ranks_by_device(diff)
        ):
            return False
        if has_accel_tensor:
            participants = [spec.peers[i] for i in [src_rank, *receivers]]
            ref_type = participants[0].accelerator_type
            ref_model = participants[0].accelerator_model
            if all(
                p.accelerator_type == ref_type and p.accelerator_model == ref_model
                for p in participants
            ):
                return False
        return bool(options is not None and options.use_ring_broadcast)

    def _ring_broadcast_tensor_list(
        self,
        broadcast_tensors: list[torch.Tensor],
        *,
        src_rank: int,
        cpu_tensor_mask: list[bool],
        options: Optional[ConnectionOptions],
    ) -> list[torch.Tensor]:
        spec = self._get_ready_spec()
        receivers = [i for i in range(spec.world_size) if i != src_rank]
        accel_dev = (
            self.CPU
            if (self._rank != src_rank and not self._has_local_accelerator())
            else self._accel_device_type()
        )

        def _dev(idx: int) -> str:
            return self.CPU if cpu_tensor_mask[idx] else accel_dev

        first_receiver = receivers[0]
        other_receivers = receivers[1:]

        hop_conn: Optional[Connection] = None
        if self._rank in (src_rank, first_receiver):
            hop_conn = self._get_or_create_sub_connection(src_rank, first_receiver)
            hop_conn._ensure_initialized(options=options)

        fanout_conns: dict[int, Connection] = {}
        if self._rank == first_receiver:
            for r in other_receivers:
                sub = self._get_or_create_sub_connection(first_receiver, r)
                sub._ensure_initialized(options=options)
                fanout_conns[r] = sub
        elif self._rank in other_receivers:
            sub = self._get_or_create_sub_connection(first_receiver, self._rank)
            sub._ensure_initialized(options=options)
            fanout_conns[self._rank] = sub

        last_idx = len(broadcast_tensors) - 1
        if self._rank == src_rank:
            if hop_conn is None:
                raise TransportError(
                    f"Connection {self._name!r} expected ring hop sub-connection for src_rank={src_rank}, got None."
                )
            accel_sent: list[torch.Tensor] = []
            for idx, tensor in enumerate(broadcast_tensors):
                dev_kind = _dev(idx)
                hop_conn._send_raw(
                    tensor,
                    dev_kind,
                    next(hop_conn._send_comm_id_iter),
                    sync_ack=hop_conn._require_delivery_ack and idx == last_idx,
                )
                if dev_kind != self.CPU:
                    accel_sent.append(tensor)
            if accel_sent:
                hop_conn._sync_accel_devices(accel_sent)
        elif self._rank == first_receiver:
            if hop_conn is None:
                raise TransportError(
                    f"Connection {self._name!r} expected ring hop sub-connection for first_receiver={first_receiver}, got None."
                )
            prev_works: list[AsyncWork] = []
            for idx, tensor in enumerate(broadcast_tensors):
                dev_kind = _dev(idx)
                hop_conn._recv_raw(tensor, dev_kind, next(hop_conn._recv_comm_id_iter))
                if dev_kind != self.CPU:
                    hop_conn._sync_accel_devices([tensor])
                for w in prev_works:
                    w.wait()
                prev_works = []
                for r in other_receivers:
                    sub = fanout_conns[r]
                    w = sub._send_raw(
                        tensor,
                        dev_kind,
                        next(sub._send_comm_id_iter),
                        async_op=True,
                        sync_ack=sub._require_delivery_ack and idx == last_idx,
                    )
                    if w is not None:
                        prev_works.append(w)
            for w in prev_works:
                w.wait()
        else:
            sub = fanout_conns[self._rank]
            accel_recvd: list[torch.Tensor] = []
            for idx, tensor in enumerate(broadcast_tensors):
                dev_kind = _dev(idx)
                sub._recv_raw(tensor, dev_kind, next(sub._recv_comm_id_iter))
                if dev_kind != self.CPU:
                    accel_recvd.append(tensor)
            if accel_recvd:
                sub._sync_accel_devices(accel_recvd)

        return broadcast_tensors

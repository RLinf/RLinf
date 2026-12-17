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

"""CPU data plane for point-to-point tensor transfers, binary frames, and broadcast.

Same-host peers sharing IPC and network namespaces communicate over Unix
domain sockets with POSIX shared-memory offload for large tensors; cross-host
peers use persistent ``TCP_NODELAY`` streams.
"""

from __future__ import annotations

import array
import contextlib
import fcntl
import json
import logging
import os
import queue
import socket
import struct
import tempfile
import termios
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch.futures import Future

from .codec import BinaryFrameCodec
from .shm import SHMBufferPool, SHMTensorRef


class _DecoderError(Exception):
    """Internal wrapper isolating caller decoder failures from socket I/O errors."""

    def __init__(self, original: BaseException) -> None:
        super().__init__(str(original))
        self.original = original


class SocketStreamIO:
    """Shared blocking socket I/O and host-identity helpers for CPU transport."""

    SOCK_BUF_BYTES: ClassVar[int] = 4 * 1024 * 1024
    MAX_FRAME_BYTES: ClassVar[int] = 256 * 1024 * 1024
    MAX_IOV_BATCH: ClassVar[int] = 64

    @staticmethod
    def get_host_id() -> str:
        """Return an identifier shared only by processes in the same IPC/net namespace."""
        base_id = ""
        for candidate in ("/proc/sys/kernel/random/boot_id", "/etc/machine-id"):
            p = Path(candidate)
            if p.is_file():
                text = p.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    base_id = text
                    break
        if not base_id:
            base_id = socket.gethostname()
        parts = [base_id]
        for ns_name in ("ipc", "net"):
            try:
                parts.append(f"{ns_name}={os.readlink(f'/proc/self/ns/{ns_name}')}")
            except OSError:
                pass
        try:
            st = os.stat("/dev/shm")
            parts.append(f"shm={st.st_dev}:{st.st_ino}")
        except OSError:
            pass
        return "|".join(parts)

    @staticmethod
    def get_interface_ipv4(ifname: str) -> str | None:
        """Return the IPv4 address bound to interface ``ifname``, or ``None``."""
        if not ifname or not hasattr(fcntl, "ioctl"):
            return None
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            packed = fcntl.ioctl(
                sock.fileno(),
                0x8915,  # SIOCGIFADDR
                struct.pack("256s", ifname[:15].encode("utf-8")),
            )
            return socket.inet_ntoa(packed[20:24])
        except OSError:
            return None
        finally:
            sock.close()

    @classmethod
    def resolve_local_ip(cls, advertised_ip: str | None = None) -> str:
        """Resolve the local IP address for CPU transport listeners.

        Preserves explicit loopback addresses so local-only listeners stay bound
        to loopback even when ``GLOO_SOCKET_IFNAME`` or
        ``RLINF_COMM_NET_DEVICES`` is exported. Otherwise honors those interface
        overrides, then falls back to ``advertised_ip`` and finally loopback.
        """
        if advertised_ip in ("127.0.0.1", "localhost"):
            return "127.0.0.1"
        if advertised_ip == "::1":
            return "::1"
        for env_var in ("GLOO_SOCKET_IFNAME", "RLINF_COMM_NET_DEVICES"):
            raw = os.environ.get(env_var, "").strip()
            if not raw:
                continue
            for candidate in (part.strip() for part in raw.split(",")):
                if not candidate or candidate.startswith("^"):
                    continue
                ip = cls.get_interface_ipv4(candidate)
                if ip:
                    return ip
        if advertised_ip:
            return str(advertised_ip)
        return "127.0.0.1"

    @classmethod
    def tune_socket(cls, sock: socket.socket) -> None:
        """Apply ``TCP_NODELAY``, TCP keepalive, and enlarged send/receive buffers."""
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                if hasattr(socket, "TCP_KEEPIDLE"):
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 10)
                if hasattr(socket, "TCP_KEEPINTVL"):
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 3)
                if hasattr(socket, "TCP_KEEPCNT"):
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, cls.SOCK_BUF_BYTES)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, cls.SOCK_BUF_BYTES)

    @staticmethod
    def recv_exact_into(sock: socket.socket, dst: memoryview) -> None:
        """Read exactly ``len(dst)`` bytes directly into ``dst`` in blocking C I/O."""
        total = len(dst)
        offset = 0
        while offset < total:
            n = sock.recv_into(dst[offset:])
            if n == 0:
                raise EOFError("Peer closed CPU transport socket.")
            offset += n

    @classmethod
    def send_chunks(
        cls,
        sock: socket.socket,
        chunks: Sequence[bytes | bytearray | memoryview],
    ) -> None:
        """Gather-write ``chunks`` directly via blocking ``sock.sendmsg``."""
        views: list[memoryview] = []
        owned_views: list[memoryview] = []
        use_sendmsg = hasattr(sock, "sendmsg")
        try:
            for chunk in chunks:
                mv, owned = BinaryFrameCodec._as_byte_view(chunk)
                if len(mv) == 0:
                    if owned:
                        mv.release()
                    continue
                views.append(mv)
                if owned:
                    owned_views.append(mv)
            idx = 0
            n_views = len(views)
            while idx < n_views:
                if use_sendmsg:
                    sent = sock.sendmsg(views[idx : idx + cls.MAX_IOV_BATCH])
                else:
                    sent = sock.send(views[idx])
                if sent == 0:
                    raise ConnectionError(
                        "Peer closed CPU transport socket during send."
                    )
                while sent > 0 and idx < n_views:
                    vlen = len(views[idx])
                    if sent >= vlen:
                        sent -= vlen
                        idx += 1
                    else:
                        sliced = views[idx][sent:]
                        views[idx] = sliced
                        owned_views.append(sliced)
                        sent = 0
        finally:
            for mv in owned_views:
                mv.release()


class SocketDistWork:
    """``dist.Work``-compatible async handle backed by a ``torch.futures.Future``."""

    def __init__(self, future: Future) -> None:
        """Wrap ``future`` so ``AsyncCollWork`` and ``.wait()`` work seamlessly."""
        self._future = future

    def wait(self, timeout: timedelta | None = None) -> bool:
        """Block until the transfer finishes, re-raising any transport failure."""
        del timeout
        self._future.wait()
        return True

    def get_future(self) -> Future:
        """Return the underlying ``torch.futures.Future``."""
        return self._future

    def is_completed(self) -> bool:
        """Return ``True`` once the transfer future has settled."""
        return self._future.done()


class CPUTensorChannel:
    """Single directional or collective CPU channel in a :class:`CPUTensorGroup`.

    Supports both direct synchronous execution and strict-FIFO asynchronous
    execution (``async_op=True``) via a lazily started worker thread.
    """

    def __init__(
        self,
        *,
        group: CPUTensorGroup,
        channel_id: int,
        role: int,
        name: str,
    ) -> None:
        """Bind a channel to its owning :class:`CPUTensorGroup`."""
        self._group = group
        self._channel_id = channel_id
        self._role = role
        self.group_name = name
        self._queue_lock = threading.Lock()
        self._exec_lock = threading.Lock()
        self._queue: queue.Queue[tuple[Any, Future] | None] | None = None
        self._worker_thread: threading.Thread | None = None
        self._last_future: Future | None = None
        self._closed = False

    def _ensure_worker(self) -> queue.Queue[tuple[Any, Future] | None]:
        if self._queue is None:
            q: queue.Queue[tuple[Any, Future] | None] = queue.Queue()
            self._queue = q
            self._worker_thread = threading.Thread(
                target=self._run_worker,
                args=(q, self._exec_lock),
                name=f"rlinf-cpu-ch-{self._channel_id}-{self._role}",
                daemon=True,
            )
            self._worker_thread.start()
        return self._queue

    @staticmethod
    def _run_worker(
        q: queue.Queue[tuple[Any, Future] | None],
        exec_lock: threading.Lock,
    ) -> None:
        while True:
            item = q.get()
            if item is None:
                return
            fn, fut = item
            try:
                with exec_lock:
                    fn()
            except Exception as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(None)

    def _run_sync(self, fn: Any) -> Any:
        with self._queue_lock:
            prev = self._last_future
        if prev is not None and not prev.done():
            with contextlib.suppress(Exception):
                prev.wait()
        with self._exec_lock:
            return fn()

    def _submit_async(self, fn: Any) -> SocketDistWork:
        fut: Future = Future()
        with self._queue_lock:
            if self._closed:
                raise RuntimeError(f"CPUTensorChannel {self.group_name} is closed.")
            q = self._ensure_worker()
            self._last_future = fut
            q.put((fn, fut))
        return SocketDistWork(fut)

    def broadcast(
        self,
        tensor: torch.Tensor,
        *,
        src: int,
        async_op: bool = False,
        sync_ack: bool = False,
    ) -> SocketDistWork | None:
        """Broadcast ``tensor`` in-place from ``src`` across all ranks on this channel."""
        if self._group.world_size <= 1:
            if async_op:
                fut: Future = Future()
                fut.set_result(None)
                return SocketDistWork(fut)
            return None

        def _op() -> None:
            self._group._execute_broadcast(
                tensor,
                src=src,
                channel_id=self._channel_id,
                role=self._role,
                sync_ack=sync_ack,
            )

        if async_op:
            return self._submit_async(_op)
        self._run_sync(_op)
        return None

    def send_bytes(
        self,
        data: bytes | bytearray | memoryview,
        *,
        dst_rank: int,
        sync_ack: bool = False,
    ) -> None:
        """Send a variable-length byte buffer to ``dst_rank`` in a single packet."""
        if self._group.world_size <= 1:
            return

        def _op() -> None:
            self._group._send_bytes_to_peer(
                data,
                dst_rank=dst_rank,
                channel_id=self._channel_id,
                role=self._role,
                sync_ack=sync_ack,
            )

        self._run_sync(_op)

    def send_bytes_chunks(
        self,
        chunks: Sequence[bytes | bytearray | memoryview],
        *,
        dst_rank: int,
        sync_ack: bool = False,
    ) -> None:
        """Send multiple byte chunks to ``dst_rank`` as a single variable-length packet."""
        if self._group.world_size <= 1:
            return

        def _op() -> None:
            self._group._send_bytes_chunks_to_peer(
                chunks,
                dst_rank=dst_rank,
                channel_id=self._channel_id,
                role=self._role,
                sync_ack=sync_ack,
            )

        self._run_sync(_op)

    def recv_bytes(self, *, src_rank: int) -> bytearray:
        """Receive a variable-length byte buffer from ``src_rank`` in a single packet."""
        if self._group.world_size <= 1:
            return bytearray()

        def _op() -> bytearray:
            return self._group._recv_bytes_from_peer(
                src_rank=src_rank,
                channel_id=self._channel_id,
                role=self._role,
            )

        return self._run_sync(_op)

    def recv_bytes_decode(
        self,
        *,
        src_rank: int,
        decoder: Callable[[memoryview], Any],
    ) -> Any:
        """Receive a variable-length frame and decode directly from its buffer."""
        if self._group.world_size <= 1:
            empty_mv = memoryview(b"")
            try:
                return decoder(empty_mv)
            except BaseException as exc:
                raise _DecoderError(exc) from exc
            finally:
                empty_mv.release()

        def _op() -> Any:
            return self._group._recv_bytes_decode_from_peer(
                src_rank=src_rank,
                channel_id=self._channel_id,
                role=self._role,
                decoder=decoder,
            )

        return self._run_sync(_op)

    def recv_reply_bytes(self, *, dst_rank: int) -> bytearray:
        """Receive a reverse reply frame on this outgoing send channel."""
        if self._group.world_size <= 1:
            return bytearray()

        def _op() -> bytearray:
            return self._group._recv_reply_bytes_from_peer(
                dst_rank=dst_rank,
                channel_id=self._channel_id,
                role=self._role,
            )

        return self._run_sync(_op)

    def send_reply_bytes(
        self,
        data: bytes | bytearray | memoryview,
        *,
        src_rank: int,
    ) -> None:
        """Send a reverse reply frame on this incoming receive channel."""
        if self._group.world_size <= 1:
            return

        def _op() -> None:
            self._group._send_reply_bytes_to_peer(
                data,
                src_rank=src_rank,
                channel_id=self._channel_id,
                role=self._role,
            )

        self._run_sync(_op)

    def close(self) -> None:
        """Stop the optional async worker thread idempotently."""
        with self._queue_lock:
            self._closed = True
            q = self._queue
            thread = self._worker_thread
            self._queue = None
            self._worker_thread = None
        if q is not None:
            q.put(None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)


class CPUTensorGroup:
    """Multi-rank CPU tensor transport group replacing ``ProcessGroupGloo``.

    Exchanges lightweight endpoint descriptors through a ``torch.distributed``
    ``Store`` and lazily opens persistent directional sockets per
    ``(src_rank, dst_rank, channel_id, role)``.
    """

    _HANDSHAKE_STRUCT: ClassVar[struct.Struct] = struct.Struct("<4sIII")
    _HANDSHAKE_MAGIC: ClassVar[bytes] = b"RLC1"
    _HANDSHAKE_TIMEOUT_S: ClassVar[float] = 5.0
    _PACKET_HDR: ClassVar[struct.Struct] = struct.Struct("<BBHQQ")
    _MODE_INLINE: ClassVar[int] = 0
    _MODE_SHM: ClassVar[int] = 1
    _MODE_INLINE_ACK: ClassVar[int] = 2
    DEFAULT_SHM_THRESHOLD_BYTES: ClassVar[int] = 256 * 1024
    DEFAULT_SHM_POOL_BYTES: ClassVar[int] = 64 * 1024 * 1024

    @staticmethod
    def _tensor_raw_view(tensor: torch.Tensor) -> tuple[torch.Tensor, memoryview]:
        """Return a contiguous uint8 owner tensor and its raw byte ``memoryview``."""
        if tensor.numel() == 0:
            empty = torch.empty(0, dtype=torch.uint8)
            return empty, memoryview(b"")
        base = tensor.detach().resolve_conj().resolve_neg()
        contig = base if base.is_contiguous() else base.contiguous()
        u8 = contig.reshape(-1).view(torch.uint8)
        return u8, memoryview(u8.numpy()).cast("B")

    @staticmethod
    def _cleanup_resources(
        listen_socks: list[socket.socket],
        outgoing_conns: dict[tuple[int, int, int], socket.socket],
        incoming_conns: dict[tuple[int, int, int], socket.socket],
        attached_shm_pools: dict[str, SHMBufferPool],
        shm_pool_box: list[SHMBufferPool | None],
        uds_path_box: list[str | None],
    ) -> None:
        for sock in (
            *list(outgoing_conns.values()),
            *list(incoming_conns.values()),
            *list(listen_socks),
        ):
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        outgoing_conns.clear()
        incoming_conns.clear()
        listen_socks.clear()
        for pool in list(attached_shm_pools.values()):
            with contextlib.suppress(Exception):
                pool.close()
        attached_shm_pools.clear()
        if shm_pool_box and shm_pool_box[0] is not None:
            with contextlib.suppress(Exception):
                shm_pool_box[0].close()
            shm_pool_box[0] = None
        if uds_path_box and uds_path_box[0]:
            with contextlib.suppress(OSError):
                os.unlink(uds_path_box[0])
            uds_path_box[0] = None

    def __init__(
        self,
        *,
        store: Any,
        rank: int,
        world_size: int,
        num_channels: int,
        group_name: str,
        timeout: timedelta,
        connect_timeout_s: float | None = None,
        local_ip: str = "127.0.0.1",
        logger: logging.Logger | None = None,
        shm_threshold_bytes: int = DEFAULT_SHM_THRESHOLD_BYTES,
        shm_pool_bytes: int = DEFAULT_SHM_POOL_BYTES,
        abort_event: threading.Event | None = None,
    ) -> None:
        """Initialize the CPU tensor group and exchange rank endpoints via ``store``."""
        self.rank = rank
        self.world_size = world_size
        self.num_channels = num_channels
        self.group_name = group_name
        self._timeout_s = max(1.0, float(timeout.total_seconds()))
        self._connect_timeout_s = max(
            0.5,
            min(
                self._timeout_s,
                float(connect_timeout_s) if connect_timeout_s is not None else 5.0,
            ),
        )
        self._logger = logger or logging.getLogger(__name__)
        self._shm_threshold_bytes = shm_threshold_bytes
        self._shm_pool_bytes = shm_pool_bytes
        self._abort_event = abort_event
        self._host_id = SocketStreamIO.get_host_id()
        self._closed = False
        self._resources_closed = False

        self._lock = threading.Lock()
        self._incoming_cond = threading.Condition(self._lock)
        self._outgoing_conns: dict[tuple[int, int, int], socket.socket] = {}
        self._incoming_conns: dict[tuple[int, int, int], socket.socket] = {}
        self._incoming_waiters: dict[
            tuple[int, int, int], list[Callable[[socket.socket | None], None]]
        ] = {}
        self._failed_outgoing: set[tuple[int, int, int]] = set()
        self._failed_incoming: set[tuple[int, int, int]] = set()
        self._connect_locks: dict[tuple[int, int, int], threading.Lock] = {}
        self._attached_shm_pools: dict[str, SHMBufferPool] = {}
        self._shm_lock = threading.Lock()
        self._shm_pool_box: list[SHMBufferPool | None] = [None]
        self._listen_socks: list[socket.socket] = []
        self._accept_threads: list[threading.Thread] = []
        self._uds_path_box: list[str | None] = [None]
        self._peer_endpoints: dict[int, dict[str, Any]] = {}
        self._store: Any = store
        self.send_channels: list[CPUTensorChannel] = []
        self.recv_channels: list[CPUTensorChannel] = []
        self.collective_channels: list[CPUTensorChannel] = []

        if world_size > 1:
            try:
                self._start_listeners(local_ip)
                self._exchange_endpoints(store)
            except BaseException:
                self.close()
                raise
            self._finalizer = weakref.finalize(
                self,
                self._cleanup_resources,
                self._listen_socks,
                self._outgoing_conns,
                self._incoming_conns,
                self._attached_shm_pools,
                self._shm_pool_box,
                self._uds_path_box,
            )

        self.send_channels = [
            CPUTensorChannel(
                group=self,
                channel_id=i,
                role=0,
                name=f"{group_name}_cpu_send_{i}",
            )
            for i in range(num_channels)
        ]
        self.recv_channels = [
            CPUTensorChannel(
                group=self,
                channel_id=i,
                role=1,
                name=f"{group_name}_cpu_recv_{i}",
            )
            for i in range(num_channels)
        ]
        self.collective_channels = [
            CPUTensorChannel(
                group=self,
                channel_id=i,
                role=2,
                name=f"{group_name}_cpu_collective_{i}",
            )
            for i in range(num_channels)
        ]
        if rank == 1 and world_size == 2:
            # Pair rank 0 send (role=0) with rank 1 recv (role=0) and vice versa.
            self.send_channels, self.recv_channels = (
                self.recv_channels,
                self.send_channels,
            )

        if world_size == 2 and store is not None:
            # Eagerly establish both directions of 2-rank sockets while both
            # listeners are known up so (a) neither rank can tear down before
            # the peer finishes connecting and (b) any subsequent peer crash
            # immediately breaks blocked recv/send calls via OS FIN/RST.
            peer_rank = 1 - rank
            try:
                for ch in self.send_channels:
                    self._get_outgoing_socket(
                        dst_rank=peer_rank,
                        channel_id=ch._channel_id,
                        role=ch._role,
                    )
                for ch in self.collective_channels:
                    self._get_outgoing_socket(
                        dst_rank=peer_rank,
                        channel_id=ch._channel_id,
                        role=ch._role,
                    )
                for ch in self.recv_channels:
                    self._get_incoming_socket(
                        src_rank=peer_rank,
                        channel_id=ch._channel_id,
                        role=ch._role,
                        timeout_s=self._connect_timeout_s,
                    )
                for ch in self.collective_channels:
                    self._get_incoming_socket(
                        src_rank=peer_rank,
                        channel_id=ch._channel_id,
                        role=ch._role,
                        timeout_s=self._connect_timeout_s,
                    )
            except BaseException:
                self.close()
                raise

    @classmethod
    def from_init_method(
        cls,
        *,
        init_method: str,
        rank: int,
        world_size: int,
        num_channels: int,
        group_name: str,
        timeout: timedelta,
        local_ip: str = "127.0.0.1",
        logger: logging.Logger | None = None,
    ) -> CPUTensorGroup:
        """Create a :class:`CPUTensorGroup` via ``torch.distributed.rendezvous``."""
        from torch.distributed.distributed_c10d import PrefixStore, rendezvous

        if world_size <= 1:
            return cls(
                store=None,
                rank=rank,
                world_size=world_size,
                num_channels=num_channels,
                group_name=group_name,
                timeout=timeout,
                connect_timeout_s=timeout.total_seconds(),
                local_ip=local_ip,
                logger=logger,
            )
        rendezvous_iter = rendezvous(init_method, rank, world_size, timeout=timeout)
        store, rank, world_size = next(rendezvous_iter)
        store.set_timeout(timeout)
        prefixed = PrefixStore(f"rlinf_cpu_{group_name}", store)
        return cls(
            store=prefixed,
            rank=rank,
            world_size=world_size,
            num_channels=num_channels,
            group_name=group_name,
            timeout=timeout,
            connect_timeout_s=timeout.total_seconds(),
            local_ip=local_ip,
            logger=logger,
        )

    @property
    def is_broken(self) -> bool:
        """Return whether this group is closed or has permanently evicted a broken socket."""
        with self._lock:
            if self._closed or self._failed_outgoing:
                return True
        with self._incoming_cond:
            return bool(self._failed_incoming)

    def is_same_host(self, peer_rank: int) -> bool:
        """Return whether ``peer_rank`` shares this process's IPC/net namespaces."""
        peer = self._peer_endpoints.get(peer_rank)
        return peer is not None and peer.get("host_id") == self._host_id

    def get_ready_outgoing_socket(
        self, dst_rank: int, channel_id: int
    ) -> socket.socket | None:
        """Return an already-connected outgoing socket for ``(dst_rank, channel_id)``."""
        if not self.send_channels or self._is_aborted():
            return None
        ch = self.send_channels[channel_id % len(self.send_channels)]
        key = (dst_rank, ch._channel_id, ch._role)
        with self._lock:
            if self._is_aborted() or key in self._failed_outgoing:
                return None
            return self._outgoing_conns.get(key)

    def peek_incoming_inline_ready(
        self,
        src_rank: int,
        channel_id: int,
        magic: bytes,
        max_bytes: int,
    ) -> bool:
        """Return ``True`` when a full inline frame starting with ``magic`` is buffered."""
        if not self.recv_channels or self._is_aborted():
            return False
        ch = self.recv_channels[channel_id % len(self.recv_channels)]
        key = (src_rank, ch._channel_id, ch._role)
        with self._incoming_cond:
            if self._is_aborted() or key in self._failed_incoming:
                return False
            sock = self._incoming_conns.get(key)
        if sock is None:
            return False
        hdr_size = self._PACKET_HDR.size
        need_peek = hdr_size + len(magic)
        try:
            fd = sock.fileno()
            if fd < 0:
                return False
            avail = array.array("i", [0])
            fcntl.ioctl(fd, termios.FIONREAD, avail)
            if avail[0] < need_peek:
                return False
            peek = sock.recv(need_peek, socket.MSG_PEEK)
            if len(peek) < need_peek:
                return False
            mode, _, _, nbytes, _ = self._PACKET_HDR.unpack_from(peek, 0)
            if mode != self._MODE_INLINE or nbytes > max_bytes:
                return False
            if peek[hdr_size:] != magic:
                return False
            return avail[0] >= hdr_size + nbytes
        except OSError:
            return False

    def register_incoming_socket_callback(
        self,
        src_rank: int,
        channel_id: int,
        callback: Callable[[socket.socket | None], None],
    ) -> tuple[socket.socket | None, bool]:
        """Return ``(sock, closed)`` immediately if ready, else register ``callback``.

        When the incoming socket for ``(src_rank, channel_id)`` is not yet
        established, ``callback(sock)`` is invoked once the peer connects, or
        ``callback(None)`` if this group aborts or closes first.
        """
        if not self.recv_channels:
            return None, True
        ch = self.recv_channels[channel_id % len(self.recv_channels)]
        key = (src_rank, ch._channel_id, ch._role)
        with self._incoming_cond:
            if self._is_aborted() or key in self._failed_incoming:
                return None, True
            sock = self._incoming_conns.get(key)
            if sock is not None:
                return sock, False
            self._incoming_waiters.setdefault(key, []).append(callback)
            return None, False

    def unregister_incoming_socket_callback(
        self,
        src_rank: int,
        channel_id: int,
        callback: Callable[[socket.socket | None], None],
    ) -> None:
        """Remove a previously registered incoming-socket waiter if still pending."""
        if not self.recv_channels:
            return
        ch = self.recv_channels[channel_id % len(self.recv_channels)]
        key = (src_rank, ch._channel_id, ch._role)
        with self._incoming_cond:
            waiters = self._incoming_waiters.get(key)
            if not waiters:
                return
            with contextlib.suppress(ValueError):
                waiters.remove(callback)
            if not waiters:
                self._incoming_waiters.pop(key, None)

    def _start_listeners(self, local_ip: str) -> None:
        is_ipv6 = ":" in local_ip
        if local_ip in ("127.0.0.1", "localhost", ""):
            tcp_bind = "127.0.0.1"
        elif local_ip == "::1":
            tcp_bind = "::1"
        elif is_ipv6:
            tcp_bind = "::"
        else:
            tcp_bind = "0.0.0.0"

        infos = socket.getaddrinfo(
            tcp_bind,
            0,
            type=socket.SOCK_STREAM,
            flags=socket.AI_PASSIVE,
        )
        tcp_sock: socket.socket | None = None
        last_err: OSError | None = None
        for family, socktype, proto, _, sockaddr in infos:
            candidate = socket.socket(family, socktype, proto)
            try:
                candidate.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                SocketStreamIO.tune_socket(candidate)
                candidate.bind(sockaddr)
                candidate.listen(128)
                tcp_sock = candidate
                break
            except OSError as exc:
                candidate.close()
                last_err = exc
        if tcp_sock is None:
            raise OSError(
                f"Failed to bind CPUTensorGroup TCP listener on {tcp_bind}: {last_err}"
            )
        self._tcp_port = int(tcp_sock.getsockname()[1])
        if local_ip not in ("0.0.0.0", "::", ""):
            self._advertised_ip = local_ip
        else:
            self._advertised_ip = (
                "::1" if tcp_sock.family == socket.AF_INET6 else "127.0.0.1"
            )
        self._listen_socks.append(tcp_sock)

        uds_path = os.path.join(
            tempfile.gettempdir(),
            f"rlinf_cg_{os.getpid()}_{uuid.uuid4().hex[:10]}.sock",
        )
        uds_sock: socket.socket | None = None
        try:
            uds_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            SocketStreamIO.tune_socket(uds_sock)
            uds_sock.bind(uds_path)
            uds_sock.listen(128)
            self._uds_path_box[0] = uds_path
            self._listen_socks.append(uds_sock)
        except OSError:
            if uds_sock is not None:
                with contextlib.suppress(OSError):
                    uds_sock.close()
            with contextlib.suppress(OSError):
                os.unlink(uds_path)
            self._uds_path_box[0] = None

        for idx, lsock in enumerate(self._listen_socks):
            t = threading.Thread(
                target=self._accept_loop,
                args=(lsock,),
                name=f"rlinf-cpu-accept-{self.rank}-{idx}",
                daemon=True,
            )
            self._accept_threads.append(t)
            t.start()

    def _complete_incoming_handshake(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(min(self._HANDSHAKE_TIMEOUT_S, self._timeout_s))
            SocketStreamIO.tune_socket(conn)
            hdr = bytearray(self._HANDSHAKE_STRUCT.size)
            SocketStreamIO.recv_exact_into(conn, memoryview(hdr))
            magic, src_rank, channel_id, role = self._HANDSHAKE_STRUCT.unpack_from(
                hdr, 0
            )
            if (
                magic != self._HANDSHAKE_MAGIC
                or src_rank >= self.world_size
                or src_rank == self.rank
                or channel_id >= self.num_channels
                or role not in (0, 1, 2)
            ):
                conn.close()
                return
            conn.settimeout(self._timeout_s)
            key = (src_rank, channel_id, role)
            with self._incoming_cond:
                if (
                    self._closed
                    or key in self._incoming_conns
                    or key in self._failed_incoming
                ):
                    with contextlib.suppress(OSError):
                        conn.close()
                    return
                self._incoming_conns[key] = conn
                waiters = self._incoming_waiters.pop(key, [])
                self._incoming_cond.notify_all()
            for cb in waiters:
                with contextlib.suppress(Exception):
                    cb(conn)
        except Exception:
            with contextlib.suppress(OSError):
                conn.close()

    def _accept_loop(self, listen_sock: socket.socket) -> None:
        while not self._closed:
            try:
                conn, _ = listen_sock.accept()
            except OSError:
                break
            if self._closed:
                with contextlib.suppress(OSError):
                    conn.close()
                break
            t = threading.Thread(
                target=self._complete_incoming_handshake,
                args=(conn,),
                name=f"rlinf-cpu-hs-{self.rank}",
                daemon=True,
            )
            t.start()

    def _wait_store_key(self, store: Any, key: str, deadline: float) -> bytes:
        """Poll ``store.check([key])`` with abort checks before calling ``store.get``."""
        while True:
            if self._closed or (
                self._abort_event is not None and self._abort_event.is_set()
            ):
                raise RuntimeError(
                    f"CPUTensorGroup {self.group_name} aborted while waiting for {key}."
                )
            if store.check([key]):
                return store.get(key)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for store key {key!r} on CPUTensorGroup {self.group_name}."
                )
            time.sleep(min(0.02, remaining))

    def _exchange_endpoints(self, store: Any) -> None:
        my_key = f"cpu_ep/{self.group_name}/{self.rank}"
        my_val = json.dumps(
            {
                "host_id": self._host_id,
                "ip": self._advertised_ip,
                "port": self._tcp_port,
                "uds": self._uds_path_box[0],
            }
        )
        store.set(my_key, my_val)
        deadline = time.monotonic() + max(self._connect_timeout_s, 1.0)
        for r in range(self.world_size):
            if r == self.rank:
                self._peer_endpoints[r] = json.loads(my_val)
                continue
            raw = self._wait_store_key(store, f"cpu_ep/{self.group_name}/{r}", deadline)
            text = (
                raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            )
            self._peer_endpoints[r] = json.loads(text)
        store.set(f"cpu_ep_done/{self.group_name}/{self.rank}", "1")
        for r in range(self.world_size):
            if r != self.rank:
                self._wait_store_key(
                    store, f"cpu_ep_done/{self.group_name}/{r}", deadline
                )

    def _get_or_create_shm_pool(self) -> SHMBufferPool:
        with self._shm_lock:
            if self._closed:
                raise RuntimeError("CPUTensorGroup is closed.")
            pool = self._shm_pool_box[0]
            if pool is None:
                pool = SHMBufferPool.create(size_bytes=self._shm_pool_bytes)
                self._shm_pool_box[0] = pool
            return pool

    def _get_peer_shm_pool(self, pool_name: str) -> SHMBufferPool:
        with self._shm_lock:
            if self._closed:
                raise RuntimeError("CPUTensorGroup is closed.")
            pool = self._attached_shm_pools.get(pool_name)
            if pool is None:
                pool = SHMBufferPool.attach(pool_name)
                self._attached_shm_pools[pool_name] = pool
            return pool

    def _get_outgoing_socket(
        self,
        dst_rank: int,
        channel_id: int,
        role: int,
    ) -> socket.socket:
        key = (dst_rank, channel_id, role)
        with self._lock:
            if key in self._failed_outgoing:
                raise ConnectionResetError(
                    f"Outgoing CPU channel to rank {dst_rank} on group {self.group_name} "
                    "already failed; transport must be reset."
                )
            existing = self._outgoing_conns.get(key)
            if existing is not None:
                return existing
            key_lock = self._connect_locks.get(key)
            if key_lock is None:
                key_lock = threading.Lock()
                self._connect_locks[key] = key_lock

        with key_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("CPUTensorGroup is closed.")
                if key in self._failed_outgoing:
                    raise ConnectionResetError(
                        f"Outgoing CPU channel to rank {dst_rank} on group {self.group_name} "
                        "already failed; transport must be reset."
                    )
                existing = self._outgoing_conns.get(key)
                if existing is not None:
                    return existing

            peer = self._peer_endpoints[dst_rank]
            same_host = peer.get("host_id") == self._host_id
            uds_path = peer.get("uds")
            conn: socket.socket | None = None

            if same_host and uds_path:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    s.settimeout(self._timeout_s)
                    SocketStreamIO.tune_socket(s)
                    s.connect(uds_path)
                    conn = s
                except OSError:
                    with contextlib.suppress(OSError):
                        s.close()
                    conn = None

            if conn is None:
                peer_ip = str(peer["ip"])
                target_ip = (
                    ("::1" if ":" in peer_ip else "127.0.0.1") if same_host else peer_ip
                )
                target_port = int(peer["port"])
                infos = socket.getaddrinfo(
                    target_ip, target_port, type=socket.SOCK_STREAM
                )
                deadline = time.monotonic() + self._connect_timeout_s
                last_err: OSError | None = None
                while time.monotonic() < deadline and not self._is_aborted():
                    for family, socktype, proto, _, sockaddr in infos:
                        if self._is_aborted():
                            break
                        s = socket.socket(family, socktype, proto)
                        try:
                            s.settimeout(
                                min(
                                    0.25,
                                    max(0.05, deadline - time.monotonic()),
                                )
                            )
                            SocketStreamIO.tune_socket(s)
                            s.connect(sockaddr)
                            s.settimeout(self._timeout_s)
                            conn = s
                            break
                        except OSError as exc:
                            s.close()
                            last_err = exc
                    if conn is not None:
                        break
                    time.sleep(0.005)
                if conn is None:
                    if self._is_aborted():
                        raise RuntimeError(
                            f"CPUTensorGroup {self.group_name} was aborted while connecting to rank {dst_rank}."
                        )
                    raise RuntimeError(
                        f"Failed to connect CPU channel to rank {dst_rank} "
                        f"({target_ip}:{target_port}): {last_err}"
                    )

            hs = self._HANDSHAKE_STRUCT.pack(
                self._HANDSHAKE_MAGIC, self.rank, channel_id, role
            )
            try:
                SocketStreamIO.send_chunks(conn, [hs])
            except BaseException:
                with contextlib.suppress(OSError):
                    conn.close()
                raise
            with self._lock:
                if self._closed:
                    with contextlib.suppress(OSError):
                        conn.close()
                    raise RuntimeError("CPUTensorGroup is closed.")
                self._outgoing_conns[key] = conn
            return conn

    def _is_aborted(self) -> bool:
        return self._closed or (
            self._abort_event is not None and self._abort_event.is_set()
        )

    def _get_incoming_socket(
        self,
        src_rank: int,
        channel_id: int,
        role: int,
        *,
        timeout_s: float | None = None,
    ) -> socket.socket:
        key = (src_rank, channel_id, role)
        wait_limit = self._timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + wait_limit
        with self._incoming_cond:
            while key not in self._incoming_conns:
                if self._is_aborted():
                    raise RuntimeError("CPUTensorGroup is closed.")
                if key in self._failed_incoming:
                    raise ConnectionResetError(
                        f"Incoming CPU channel from rank {src_rank} on group {self.group_name} "
                        "already failed; transport must be reset."
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for incoming CPU channel from rank {src_rank} "
                        f"on group {self.group_name}."
                    )
                poll_s = 0.05 if self._abort_event is not None else 1.0
                self._incoming_cond.wait(timeout=min(remaining, poll_s))
            return self._incoming_conns[key]

    def _evict_outgoing_socket(
        self, key: tuple[int, int, int], sock: socket.socket
    ) -> None:
        with self._lock:
            self._failed_outgoing.add(key)
            if self._outgoing_conns.get(key) is sock:
                self._outgoing_conns.pop(key, None)
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            sock.close()

    def _evict_incoming_socket(
        self, key: tuple[int, int, int], sock: socket.socket
    ) -> None:
        with self._incoming_cond:
            self._failed_incoming.add(key)
            if self._incoming_conns.get(key) is sock:
                self._incoming_conns.pop(key, None)
            waiters = self._incoming_waiters.pop(key, [])
            self._incoming_cond.notify_all()
        for cb in waiters:
            with contextlib.suppress(Exception):
                cb(None)
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            sock.close()

    def _send_raw_chunks(
        self,
        chunks: Sequence[bytes | bytearray | memoryview],
        *,
        dst_rank: int,
        channel_id: int,
        role: int,
        sync_ack: bool = False,
    ) -> None:
        key = (dst_rank, channel_id, role)
        sock = self._get_outgoing_socket(dst_rank, channel_id, role)
        norm_chunks: list[bytes | bytearray | memoryview] = []
        owned_views: list[memoryview] = []
        nbytes = 0
        try:
            for chunk in chunks:
                if isinstance(chunk, (bytes, bytearray)):
                    clen = len(chunk)
                    if clen > 0:
                        norm_chunks.append(chunk)
                        nbytes += clen
                    continue
                mv, owned = BinaryFrameCodec._as_byte_view(chunk)
                clen = len(mv)
                if clen == 0:
                    if owned:
                        mv.release()
                    continue
                norm_chunks.append(mv)
                if owned:
                    owned_views.append(mv)
                nbytes += clen
            # Same-host transfers between 256 KB and half the SHM pool offload data
            # into POSIX shared memory: write all chunks contiguously into one slot,
            # send a 20B descriptor + pool name over UDS, wait for a 1B copy-done
            # ACK, then release the SHM slot for reuse.
            same_host = self._peer_endpoints[dst_rank].get("host_id") == self._host_id
            if (
                same_host
                and nbytes >= self._shm_threshold_bytes
                and nbytes <= self._shm_pool_bytes // 2
            ):
                shm_pool: SHMBufferPool | None = None
                ref: SHMTensorRef | None = None
                try:
                    shm_pool = self._get_or_create_shm_pool()
                    ref = shm_pool.put_chunks(
                        norm_chunks, total_bytes=nbytes, dtype_name="u8"
                    )
                except (MemoryError, OSError):
                    ref = None
                if ref is not None and shm_pool is not None:
                    try:
                        pool_name_b = ref.pool_name.encode("utf-8")
                        hdr = self._PACKET_HDR.pack(
                            self._MODE_SHM, 0, len(pool_name_b), nbytes, ref.offset
                        )
                        SocketStreamIO.send_chunks(sock, [hdr, pool_name_b])
                        ack = bytearray(1)
                        SocketStreamIO.recv_exact_into(sock, memoryview(ack))
                    except (OSError, TimeoutError, EOFError):
                        self._evict_outgoing_socket(key, sock)
                        raise
                    finally:
                        with contextlib.suppress(KeyError, RuntimeError):
                            shm_pool.release(ref)
                    return

            # Inline socket path (small same-host frames < 256 KB, oversized frames
            # > pool/2, or cross-host TCP): gather-write [20B header, *chunks].
            mode = self._MODE_INLINE_ACK if sync_ack else self._MODE_INLINE
            hdr = self._PACKET_HDR.pack(mode, 0, 0, nbytes, 0)
            try:
                if nbytes == 0:
                    SocketStreamIO.send_chunks(sock, [hdr])
                else:
                    SocketStreamIO.send_chunks(sock, [hdr, *norm_chunks])
                if sync_ack:
                    ack = bytearray(1)
                    SocketStreamIO.recv_exact_into(sock, memoryview(ack))
            except (OSError, TimeoutError, EOFError):
                self._evict_outgoing_socket(key, sock)
                raise
        finally:
            for mv in owned_views:
                mv.release()

    def _send_raw_view(
        self,
        mv: memoryview,
        *,
        dst_rank: int,
        channel_id: int,
        role: int,
        sync_ack: bool = False,
    ) -> None:
        self._send_raw_chunks(
            [mv],
            dst_rank=dst_rank,
            channel_id=channel_id,
            role=role,
            sync_ack=sync_ack,
        )

    def _send_to_peer(
        self,
        tensor: torch.Tensor,
        *,
        dst_rank: int,
        channel_id: int,
        role: int,
        sync_ack: bool = False,
    ) -> None:
        owner, mv = self._tensor_raw_view(tensor)
        self._send_raw_view(
            mv,
            dst_rank=dst_rank,
            channel_id=channel_id,
            role=role,
            sync_ack=sync_ack,
        )
        del owner

    def _send_bytes_to_peer(
        self,
        data: bytes | bytearray | memoryview,
        *,
        dst_rank: int,
        channel_id: int,
        role: int,
        sync_ack: bool = False,
    ) -> None:
        self._send_raw_chunks(
            [data],
            dst_rank=dst_rank,
            channel_id=channel_id,
            role=role,
            sync_ack=sync_ack,
        )

    def _send_bytes_chunks_to_peer(
        self,
        chunks: Sequence[bytes | bytearray | memoryview],
        *,
        dst_rank: int,
        channel_id: int,
        role: int,
        sync_ack: bool = False,
    ) -> None:
        self._send_raw_chunks(
            chunks,
            dst_rank=dst_rank,
            channel_id=channel_id,
            role=role,
            sync_ack=sync_ack,
        )

    def _recv_bytes_decode_from_peer(
        self,
        *,
        src_rank: int,
        channel_id: int,
        role: int,
        decoder: Callable[[memoryview], Any],
    ) -> Any:
        """Receive one byte frame and decode directly from SHM or an uninitialized buffer."""

        def _run_decoder(view: memoryview) -> Any:
            try:
                return decoder(view)
            except BaseException as exc:
                raise _DecoderError(exc) from exc

        key = (src_rank, channel_id, role)
        sock = self._get_incoming_socket(src_rank, channel_id, role)
        try:
            hdr_buf = bytearray(self._PACKET_HDR.size)
            SocketStreamIO.recv_exact_into(sock, memoryview(hdr_buf))
            mode, _, pool_name_len, nbytes, shm_offset = self._PACKET_HDR.unpack_from(
                hdr_buf, 0
            )
            if mode not in (self._MODE_INLINE, self._MODE_SHM, self._MODE_INLINE_ACK):
                self._evict_incoming_socket(key, sock)
                raise RuntimeError(
                    f"Unknown CPU frame wire mode {mode!r} on group {self.group_name} "
                    f"from rank {src_rank}."
                )
            if nbytes > SocketStreamIO.MAX_FRAME_BYTES:
                self._evict_incoming_socket(key, sock)
                raise ValueError(
                    f"CPU frame size {nbytes} exceeds limit {SocketStreamIO.MAX_FRAME_BYTES}."
                )
            if nbytes == 0:
                if mode == self._MODE_SHM:
                    if pool_name_len > 0:
                        SocketStreamIO.recv_exact_into(
                            sock, memoryview(bytearray(pool_name_len))
                        )
                    SocketStreamIO.send_chunks(sock, [b"\x01"])
                elif mode == self._MODE_INLINE_ACK:
                    SocketStreamIO.send_chunks(sock, [b"\x01"])
                empty_mv = memoryview(b"")
                try:
                    return _run_decoder(empty_mv)
                finally:
                    empty_mv.release()

            # Zero-copy SHM decode path: decode straight from the peer's mapped
            # SHM slice under pool._lock before sending the 1B ACK, avoiding an
            # extra 20+ MB allocation and copy on every receive.
            if mode == self._MODE_SHM:
                name_buf = bytearray(pool_name_len)
                SocketStreamIO.recv_exact_into(sock, memoryview(name_buf))
                try:
                    pool_name = name_buf.decode("utf-8")
                    pool = self._get_peer_shm_pool(pool_name)
                except BaseException:
                    self._evict_incoming_socket(key, sock)
                    raise
                ref = SHMTensorRef(
                    pool_name=pool_name,
                    offset=shm_offset,
                    nbytes=nbytes,
                    dtype="u8",
                    shape=(nbytes,),
                )
                try:
                    result = pool.read_with(ref, _run_decoder)
                except _DecoderError:
                    SocketStreamIO.send_chunks(sock, [b"\x01"])
                    raise
                except BaseException:
                    with contextlib.suppress(OSError):
                        SocketStreamIO.send_chunks(sock, [b"\x01"])
                    self._evict_incoming_socket(key, sock)
                    raise
                SocketStreamIO.send_chunks(sock, [b"\x01"])
                return result

            # Inline UDS/TCP path: for large frames (>= 64 KiB) use an uninitialized
            # uint8 tensor buffer instead of bytearray(nbytes) to skip glibc calloc
            # zero-filling pages that recv_exact_into immediately overwrites.
            if nbytes >= 64 * 1024:
                buf_owner = torch.empty(nbytes, dtype=torch.uint8)
                mv = memoryview(buf_owner.numpy()).cast("B")
            else:
                buf_owner = bytearray(nbytes)
                mv = memoryview(buf_owner)
            try:
                SocketStreamIO.recv_exact_into(sock, mv)
                if mode == self._MODE_INLINE_ACK:
                    SocketStreamIO.send_chunks(sock, [b"\x01"])
                ro_mv = mv.toreadonly()
                try:
                    return _run_decoder(ro_mv)
                finally:
                    ro_mv.release()
            finally:
                mv.release()
                del buf_owner
        except (OSError, TimeoutError, EOFError):
            self._evict_incoming_socket(key, sock)
            raise

    def _recv_bytes_from_peer(
        self,
        *,
        src_rank: int,
        channel_id: int,
        role: int,
    ) -> bytearray:
        key = (src_rank, channel_id, role)
        sock = self._get_incoming_socket(src_rank, channel_id, role)
        try:
            hdr_buf = bytearray(self._PACKET_HDR.size)
            SocketStreamIO.recv_exact_into(sock, memoryview(hdr_buf))
            mode, _, pool_name_len, nbytes, shm_offset = self._PACKET_HDR.unpack_from(
                hdr_buf, 0
            )
            if mode not in (self._MODE_INLINE, self._MODE_SHM, self._MODE_INLINE_ACK):
                self._evict_incoming_socket(key, sock)
                raise RuntimeError(
                    f"Unknown CPU frame wire mode {mode!r} on group {self.group_name} "
                    f"from rank {src_rank}."
                )
            if nbytes > SocketStreamIO.MAX_FRAME_BYTES:
                self._evict_incoming_socket(key, sock)
                raise ValueError(
                    f"CPU frame size {nbytes} exceeds limit {SocketStreamIO.MAX_FRAME_BYTES}."
                )
            if nbytes == 0:
                if mode == self._MODE_SHM:
                    if pool_name_len > 0:
                        SocketStreamIO.recv_exact_into(
                            sock, memoryview(bytearray(pool_name_len))
                        )
                    SocketStreamIO.send_chunks(sock, [b"\x01"])
                elif mode == self._MODE_INLINE_ACK:
                    SocketStreamIO.send_chunks(sock, [b"\x01"])
                return bytearray()

            out = bytearray(nbytes)
            # SHM path: attach (and cache) the sender's POSIX pool by name,
            # copy into out, and send 1B ACK so sender frees the slot.
            if mode == self._MODE_SHM:
                name_buf = bytearray(pool_name_len)
                SocketStreamIO.recv_exact_into(sock, memoryview(name_buf))
                pool_name = name_buf.decode("utf-8")
                pool = self._get_peer_shm_pool(pool_name)
                ref = SHMTensorRef(
                    pool_name=pool_name,
                    offset=shm_offset,
                    nbytes=nbytes,
                    dtype="u8",
                    shape=(nbytes,),
                )
                pool.copy_into(ref, memoryview(out))
                SocketStreamIO.send_chunks(sock, [b"\x01"])
                return out

            SocketStreamIO.recv_exact_into(sock, memoryview(out))
            if mode == self._MODE_INLINE_ACK:
                SocketStreamIO.send_chunks(sock, [b"\x01"])
            return out
        except (OSError, TimeoutError, EOFError):
            self._evict_incoming_socket(key, sock)
            raise

    def _send_reply_bytes_to_peer(
        self,
        data: bytes | bytearray | memoryview,
        *,
        src_rank: int,
        channel_id: int,
        role: int,
    ) -> None:
        """Send an inline reply frame back over the peer's incoming socket."""
        key = (src_rank, channel_id, role)
        sock = self._get_incoming_socket(src_rank, channel_id, role)
        mv = memoryview(data).cast("B")
        nbytes = len(mv)
        hdr = self._PACKET_HDR.pack(self._MODE_INLINE, 0, 0, nbytes, 0)
        try:
            if nbytes == 0:
                SocketStreamIO.send_chunks(sock, [hdr])
            else:
                SocketStreamIO.send_chunks(sock, [hdr, mv])
        except (OSError, TimeoutError, EOFError):
            self._evict_incoming_socket(key, sock)
            raise

    def _recv_reply_bytes_from_peer(
        self,
        *,
        dst_rank: int,
        channel_id: int,
        role: int,
    ) -> bytearray:
        """Read an inline reply frame from the reverse direction of an outgoing socket."""
        key = (dst_rank, channel_id, role)
        sock = self._get_outgoing_socket(dst_rank, channel_id, role)
        try:
            hdr_buf = bytearray(self._PACKET_HDR.size)
            SocketStreamIO.recv_exact_into(sock, memoryview(hdr_buf))
            mode, _, _, nbytes, _ = self._PACKET_HDR.unpack_from(hdr_buf, 0)
            if mode != self._MODE_INLINE:
                self._evict_outgoing_socket(key, sock)
                raise RuntimeError(
                    f"Unexpected CPU reply wire mode {mode!r} on group {self.group_name} "
                    f"from rank {dst_rank}."
                )
            if nbytes > SocketStreamIO.MAX_FRAME_BYTES:
                self._evict_outgoing_socket(key, sock)
                raise ValueError(
                    f"CPU reply frame size {nbytes} exceeds limit "
                    f"{SocketStreamIO.MAX_FRAME_BYTES}."
                )
            if nbytes == 0:
                return bytearray()
            out = bytearray(nbytes)
            SocketStreamIO.recv_exact_into(sock, memoryview(out))
            return out
        except (OSError, TimeoutError, EOFError):
            self._evict_outgoing_socket(key, sock)
            raise

    def _recv_from_peer(
        self,
        tensor: torch.Tensor,
        *,
        src_rank: int,
        channel_id: int,
        role: int,
    ) -> None:
        key = (src_rank, channel_id, role)
        sock = self._get_incoming_socket(src_rank, channel_id, role)
        try:
            hdr_buf = bytearray(self._PACKET_HDR.size)
            SocketStreamIO.recv_exact_into(sock, memoryview(hdr_buf))
            mode, _, pool_name_len, nbytes, shm_offset = self._PACKET_HDR.unpack_from(
                hdr_buf, 0
            )

            if mode not in (self._MODE_INLINE, self._MODE_SHM, self._MODE_INLINE_ACK):
                self._evict_incoming_socket(key, sock)
                raise RuntimeError(
                    f"Unknown CPU tensor wire mode {mode!r} on group {self.group_name} "
                    f"from rank {src_rank}."
                )

            expected_nbytes = tensor.numel() * tensor.element_size()
            if nbytes != expected_nbytes:
                self._evict_incoming_socket(key, sock)
                raise RuntimeError(
                    f"CPU tensor size mismatch on group {self.group_name}: "
                    f"expected {expected_nbytes} bytes, got {nbytes} from rank {src_rank}."
                )
            if nbytes == 0:
                if mode == self._MODE_SHM:
                    if pool_name_len > 0:
                        SocketStreamIO.recv_exact_into(
                            sock, memoryview(bytearray(pool_name_len))
                        )
                    SocketStreamIO.send_chunks(sock, [b"\x01"])
                elif mode == self._MODE_INLINE_ACK:
                    SocketStreamIO.send_chunks(sock, [b"\x01"])
                return

            # Copy directly into the destination tensor's raw byte view when
            # contiguous; otherwise receive into a temporary uint8 buffer first.
            contig_target = (
                tensor.is_contiguous() and not tensor.is_conj() and not tensor.is_neg()
            )
            if contig_target:
                dst_owner = tensor.detach().reshape(-1).view(torch.uint8)
            else:
                dst_owner = torch.empty(nbytes, dtype=torch.uint8)
            dst_mv = memoryview(dst_owner.numpy()).cast("B")

            # SHM path: attach (and cache) the sender's POSIX pool by name,
            # copy straight into dst_mv, and send 1B ACK so sender frees the slot.
            if mode == self._MODE_SHM:
                name_buf = bytearray(pool_name_len)
                SocketStreamIO.recv_exact_into(sock, memoryview(name_buf))
                pool_name = name_buf.decode("utf-8")
                pool = self._get_peer_shm_pool(pool_name)
                ref = SHMTensorRef(
                    pool_name=pool_name,
                    offset=shm_offset,
                    nbytes=nbytes,
                    dtype="u8",
                    shape=(nbytes,),
                )
                pool.copy_into(ref, dst_mv)
                if not contig_target:
                    with torch.no_grad():
                        tensor.copy_(dst_owner.view(tensor.dtype).reshape(tensor.shape))
                SocketStreamIO.send_chunks(sock, [b"\x01"])
                return

            # Inline UDS/TCP path: stream raw bytes directly into dst_mv.
            SocketStreamIO.recv_exact_into(sock, dst_mv)
            if not contig_target:
                with torch.no_grad():
                    tensor.copy_(dst_owner.view(tensor.dtype).reshape(tensor.shape))
            if mode == self._MODE_INLINE_ACK:
                SocketStreamIO.send_chunks(sock, [b"\x01"])
        except (OSError, TimeoutError, EOFError):
            self._evict_incoming_socket(key, sock)
            raise

    def _execute_broadcast(
        self,
        tensor: torch.Tensor,
        *,
        src: int,
        channel_id: int,
        role: int,
        sync_ack: bool = False,
    ) -> None:
        """Execute a binomial-tree broadcast from ``src`` (1-hop when world_size==2)."""
        if self.world_size <= 1:
            return
        if self.world_size == 2:
            if self.rank == src:
                self._send_to_peer(
                    tensor,
                    dst_rank=1 - src,
                    channel_id=channel_id,
                    role=role,
                    sync_ack=sync_ack,
                )
            else:
                self._recv_from_peer(
                    tensor, src_rank=src, channel_id=channel_id, role=role
                )
            return

        rel_rank = (self.rank - src) % self.world_size
        step = 1
        while step < self.world_size:
            if rel_rank < step:
                dst_rel = rel_rank + step
                if dst_rel < self.world_size:
                    dst_rank = (src + dst_rel) % self.world_size
                    self._send_to_peer(
                        tensor,
                        dst_rank=dst_rank,
                        channel_id=channel_id,
                        role=role,
                        sync_ack=sync_ack,
                    )
            elif rel_rank < step * 2:
                src_rel = rel_rank - step
                peer_src = (src + src_rel) % self.world_size
                self._recv_from_peer(
                    tensor, src_rank=peer_src, channel_id=channel_id, role=role
                )
            step *= 2

    def abort(self) -> None:
        """Unblock all pending socket I/O immediately without joining threads."""
        with self._incoming_cond:
            if self._closed:
                return
            self._closed = True
            self._incoming_cond.notify_all()
            out_conns = list(self._outgoing_conns.values())
            in_conns = list(self._incoming_conns.values())
            listen_socks = list(self._listen_socks)
            pending_waiters = [
                cb for wlist in self._incoming_waiters.values() for cb in wlist
            ]
            self._outgoing_conns.clear()
            self._incoming_conns.clear()
            self._incoming_waiters.clear()
            self._listen_socks.clear()

        for cb in pending_waiters:
            with contextlib.suppress(Exception):
                cb(None)

        for sock in (*out_conns, *in_conns, *listen_socks):
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()

    def close(self) -> None:
        """Close all sockets, worker threads, and shared-memory mappings idempotently."""
        with self._lock:
            if self._resources_closed:
                return
            self._resources_closed = True
        self.abort()

        for ch in (*self.send_channels, *self.recv_channels, *self.collective_channels):
            ch.close()
        for t in self._accept_threads:
            if t.is_alive():
                t.join(timeout=1.0)
        self._accept_threads.clear()

        with self._shm_lock:
            for pool in self._attached_shm_pools.values():
                with contextlib.suppress(Exception):
                    pool.close()
            self._attached_shm_pools.clear()
            if self._shm_pool_box[0] is not None:
                with contextlib.suppress(Exception):
                    self._shm_pool_box[0].close()
                self._shm_pool_box[0] = None

        if self._uds_path_box[0]:
            with contextlib.suppress(OSError):
                os.unlink(self._uds_path_box[0])
            self._uds_path_box[0] = None

        self._store = None

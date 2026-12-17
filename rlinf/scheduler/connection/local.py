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

"""Lightweight same-host peer-to-peer connection for parent-child processes.

Transfers nested Python objects, NumPy arrays, CPU PyTorch tensors, and
accelerator tensors over a Unix domain socket pair backed by POSIX shared
memory and accelerator IPC handles, without listening ports, ``TCPStore``,
or background threads.
"""

from __future__ import annotations

import contextlib
import dataclasses
import select
import selectors
import socket
import struct
import sys
import threading
import weakref
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar

from ..transport.codec import BinaryFrameCodec
from ..transport.shm import SHMBufferPool, SHMTensorRef

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None

# Baseline refcount of an otherwise-unreferenced object stored in a list slot
# (2 on CPython 3.10-3.13; probed once so buffer reuse stays exact across versions).
_REFCOUNT_PROBE: list[object] = [object()]
_IDLE_BUCKET_REFCOUNT: int | None = (
    sys.getrefcount(_REFCOUNT_PROBE[0]) if hasattr(sys, "getrefcount") else None
)
_REFCOUNT_PROBE.clear()


class LocalConnection:
    """Same-host peer-to-peer connection over a Unix domain socket pair.

    Construct paired endpoints via :meth:`pair`, pass one end across
    ``multiprocessing`` (``spawn``, ``fork``, or ``forkserver``), and exchange
    arbitrary payloads with :meth:`send` and :meth:`recv`. Large CPU arrays and
    tensors offload automatically to an auto-sized :class:`SHMBufferPool`, and
    non-CPU accelerator tensors transfer via :class:`AccelPlane` IPC handles.
    """

    # Wire header: [1B mode][1B flags][2B pool_name_len][4B nbytes][8B shm_offset]
    _HEADER_STRUCT: ClassVar[struct.Struct] = struct.Struct("<BBHIQ")
    _MODE_INLINE: ClassVar[int] = 1
    _MODE_SHM: ClassVar[int] = 2
    _FLAG_PLAIN: ClassVar[int] = 0
    _FLAG_ACCEL: ClassVar[int] = 1

    _SOCK_BUF_BYTES: ClassVar[int] = 4 * 1024 * 1024
    _MAX_FRAME_BYTES: ClassVar[int] = 256 * 1024 * 1024
    _MAX_IOV_BATCH: ClassVar[int] = 64
    _SHM_THRESHOLD_BYTES: ClassVar[int] = 64 * 1024
    _MIN_SHM_POOL_BYTES: ClassVar[int] = 2 * 1024 * 1024
    _MAX_SHM_POOL_BYTES: ClassVar[int] = 128 * 1024 * 1024
    _MAX_RECV_CACHED_PER_BUCKET: ClassVar[int] = 2
    _MAX_RECV_BUCKETS: ClassVar[int] = 8

    def __init__(
        self,
        sock: socket.socket,
        *,
        is_owner_end: bool = False,
    ) -> None:
        """Wrap an already-connected Unix domain socket.

        Prefer :meth:`pair` over calling this constructor directly.

        Args:
            sock: Connected ``AF_UNIX`` stream socket.
            is_owner_end: Whether this endpoint represents the supervising
                parent end that may unlink orphaned peer shared memory on
                ``close(peer_dead=True)``.
        """
        self._tune_socket(sock)
        self._sock: socket.socket | None = sock
        self._is_owner_end = is_owner_end
        self._closed = False
        self._codec = BinaryFrameCodec(compression="none")
        self._send_shm_box: list[SHMBufferPool | None] = [None]
        self._recv_shm_box: list[SHMBufferPool | None] = [None]
        self._sent_pool_name: str | None = None
        self._peer_pool_name: str | None = None
        self._hdr_buf = bytearray(self._HEADER_STRUCT.size)
        self._hdr_mv = memoryview(self._hdr_buf)
        self._ack_buf = bytearray(1)
        self._ack_mv = memoryview(self._ack_buf)
        self._recv_buf_cache: dict[int, list[Any]] = {}
        self._used_accel_ipc_devs: set[str] = set()
        self._lock = threading.Lock()
        self._finalizer = weakref.finalize(
            self,
            self._cleanup_handles,
            sock,
            self._send_shm_box,
            self._recv_shm_box,
            self._recv_buf_cache,
        )

    @classmethod
    def pair(cls) -> tuple[LocalConnection, LocalConnection]:
        """Create a connected ``(parent_conn, child_conn)`` local peer pair.

        Returns:
            Tuple of two connected :class:`LocalConnection` endpoints. The
            first endpoint is marked as the supervising end for dead-peer
            shared-memory cleanup.
        """
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        return (
            cls(parent_sock, is_owner_end=True),
            cls(child_sock, is_owner_end=False),
        )

    def __getstate__(self) -> tuple[socket.socket, bool]:
        """Serialize an unstarted local connection endpoint for multiprocessing transfer."""
        if self._sock is None or self._closed:
            raise ValueError("Cannot pickle a closed LocalConnection.")
        if self._send_shm_box[0] is not None or self._recv_shm_box[0] is not None:
            raise ValueError(
                "Cannot pickle a LocalConnection after shared-memory pools are active."
            )
        return (self._sock, self._is_owner_end)

    def __setstate__(self, state: tuple[socket.socket, bool]) -> None:
        """Restore a local connection endpoint received by a spawned child process."""
        sock, is_owner_end = state
        self.__init__(sock, is_owner_end=is_owner_end)

    @staticmethod
    def _cleanup_handles(
        sock: socket.socket | None,
        send_shm_box: list[SHMBufferPool | None],
        recv_shm_box: list[SHMBufferPool | None],
        recv_buf_cache: dict[int, list[Any]],
    ) -> None:
        recv_buf_cache.clear()
        send_shm = send_shm_box[0]
        send_shm_box[0] = None
        if send_shm is not None:
            with contextlib.suppress(Exception):
                send_shm.close()
        recv_shm = recv_shm_box[0]
        recv_shm_box[0] = None
        if recv_shm is not None:
            with contextlib.suppress(Exception):
                recv_shm.close()
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()

    @classmethod
    def _tune_socket(cls, sock: socket.socket) -> None:
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, cls._SOCK_BUF_BYTES)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, cls._SOCK_BUF_BYTES)

    @classmethod
    def _send_chunks(
        cls,
        sock: socket.socket,
        chunks: Sequence[bytes | memoryview],
    ) -> None:
        views = [memoryview(c).cast("B") for c in chunks if len(c) > 0]
        idx = 0
        n_views = len(views)
        use_sendmsg = hasattr(sock, "sendmsg")
        while idx < n_views:
            if use_sendmsg:
                sent = sock.sendmsg(views[idx : idx + cls._MAX_IOV_BATCH])
            else:
                sent = sock.send(views[idx])
            if sent == 0:
                raise BrokenPipeError("Peer closed LocalConnection during send.")
            while sent > 0 and idx < n_views:
                vlen = len(views[idx])
                if sent >= vlen:
                    sent -= vlen
                    idx += 1
                else:
                    views[idx] = views[idx][sent:]
                    sent = 0

    @staticmethod
    def _recv_exact_into(sock: socket.socket, dst: memoryview) -> None:
        total = len(dst)
        offset = 0
        while offset < total:
            n = sock.recv_into(dst[offset:])
            if n == 0:
                raise EOFError("Peer closed LocalConnection during recv.")
            offset += n

    @staticmethod
    def _has_accelerator_tensor(obj: Any) -> bool:
        """Return whether ``obj`` contains any non-CPU, non-meta PyTorch tensor."""
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return False
        tensor_cls = torch_mod.Tensor
        fast_scalars = (int, float, str, bytes, bool, type(None))

        def _scan(value: Any) -> bool:
            vtype = type(value)
            if vtype in fast_scalars:
                return False
            if vtype is tensor_cls or isinstance(value, tensor_cls):
                return value.device.type not in ("cpu", "meta")
            if vtype is tuple or vtype is list:
                return any(_scan(item) for item in value)
            if vtype is dict:
                return any(_scan(v) for v in value.values())
            if isinstance(value, dict):
                return any(_scan(v) for v in value.values())
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                return any(
                    _scan(getattr(value, f.name))
                    for f in dataclasses.fields(value)
                    if hasattr(value, f.name)
                )
            return False

        return _scan(obj)

    def _require_socket(self) -> socket.socket:
        sock = self._sock
        if sock is None or self._closed:
            raise OSError("LocalConnection is closed.")
        return sock

    def _alloc_recv_buffer(self, nbytes: int) -> Any:
        """Allocate a writable receive buffer, reusing idle pre-faulted arrays for large frames."""
        if _np is None or nbytes < self._SHM_THRESHOLD_BYTES:
            return bytearray(nbytes)
        if _IDLE_BUCKET_REFCOUNT is None:
            return _np.empty(nbytes, dtype=_np.uint8)
        cap = 1 << (nbytes - 1).bit_length()
        bucket = self._recv_buf_cache.get(cap)
        if bucket is None:
            if len(self._recv_buf_cache) >= self._MAX_RECV_BUCKETS:
                self._recv_buf_cache.clear()
            bucket = []
            self._recv_buf_cache[cap] = bucket
        for idx in range(len(bucket)):
            # Reuse only when no decoded NumPy array, slice, or PyTorch tensor
            # holds a reference to this root buffer.
            if sys.getrefcount(bucket[idx]) == _IDLE_BUCKET_REFCOUNT:
                return bucket[idx][:nbytes]
        raw = _np.empty(cap, dtype=_np.uint8)
        if len(bucket) < self._MAX_RECV_CACHED_PER_BUCKET:
            bucket.append(raw)
        return raw[:nbytes]

    def _ensure_send_shm(self, min_bytes: int) -> SHMBufferPool | None:
        aligned = SHMBufferPool._align_up(min_bytes)
        if aligned > self._MAX_SHM_POOL_BYTES:
            return None
        current = self._send_shm_box[0]
        if current is not None and current.size >= aligned:
            return current
        target = max(self._MIN_SHM_POOL_BYTES, 1 << (aligned - 1).bit_length())
        target = min(target, self._MAX_SHM_POOL_BYTES)
        try:
            new_pool = SHMBufferPool.create(target)
        except OSError:
            return None
        if current is not None:
            with contextlib.suppress(Exception):
                current.close()
        self._send_shm_box[0] = new_pool
        self._sent_pool_name = None
        return new_pool

    def _get_recv_shm(self, pool_name: str | None) -> SHMBufferPool:
        current = self._recv_shm_box[0]
        if pool_name is None:
            if current is None:
                raise RuntimeError(
                    "Received SHM frame without pool name before any SHM pool was announced."
                )
            return current
        if current is not None and current.name == pool_name:
            return current
        if current is not None:
            with contextlib.suppress(Exception):
                current.close()
            self._recv_shm_box[0] = None
        attached = SHMBufferPool.attach(pool_name)
        self._recv_shm_box[0] = attached
        self._peer_pool_name = pool_name
        return attached

    def _send_encoded_payload(
        self,
        sock: socket.socket,
        payload: Any,
        *,
        flags: int,
    ) -> None:
        # Phase 1: encode payload into zero-copy binary frame chunks before
        # touching the socket so serialization errors leave the stream aligned.
        with self._codec.encode_frame(payload) as frame:
            total_bytes = frame.total_bytes
            if total_bytes > self._MAX_FRAME_BYTES:
                raise ValueError(
                    f"LocalConnection frame size {total_bytes} exceeds limit "
                    f"{self._MAX_FRAME_BYTES}."
                )

            # Phase 2: offload large frames to reusable POSIX shared memory
            # with a 1-byte copy-done ACK so the slot frees immediately.
            if self._SHM_THRESHOLD_BYTES <= total_bytes <= self._MAX_SHM_POOL_BYTES:
                shm_pool = self._ensure_send_shm(total_bytes)
                ref: SHMTensorRef | None = None
                if shm_pool is not None:
                    try:
                        ref = shm_pool.put_chunks(frame.chunks, total_bytes=total_bytes)
                    except (MemoryError, OSError):
                        ref = None
                if ref is not None and shm_pool is not None:
                    try:
                        if self._sent_pool_name != ref.pool_name:
                            pool_name_b = ref.pool_name.encode("utf-8")
                            hdr = self._HEADER_STRUCT.pack(
                                self._MODE_SHM,
                                flags,
                                len(pool_name_b),
                                total_bytes,
                                ref.offset,
                            )
                            self._send_chunks(sock, [hdr, pool_name_b])
                            self._sent_pool_name = ref.pool_name
                        else:
                            hdr = self._HEADER_STRUCT.pack(
                                self._MODE_SHM,
                                flags,
                                0,
                                total_bytes,
                                ref.offset,
                            )
                            self._send_chunks(sock, [hdr])
                        self._recv_exact_into(sock, self._ack_mv)
                    finally:
                        with contextlib.suppress(KeyError, RuntimeError):
                            shm_pool.release(ref)
                    return

            # Phase 3: inline gather-write over UDS for small or oversized frames.
            hdr = self._HEADER_STRUCT.pack(self._MODE_INLINE, flags, 0, total_bytes, 0)
            if total_bytes == 0:
                self._send_chunks(sock, [hdr])
            else:
                self._send_chunks(sock, [hdr, *frame.chunks])

    def _recv_encoded_payload(self, sock: socket.socket) -> tuple[int, Any]:
        # Phase 1: read fixed 16-byte frame header.
        self._recv_exact_into(sock, self._hdr_mv)
        mode, flags, pool_name_len, nbytes, shm_offset = (
            self._HEADER_STRUCT.unpack_from(self._hdr_buf, 0)
        )
        if mode not in (self._MODE_INLINE, self._MODE_SHM):
            raise RuntimeError(
                f"Unknown LocalConnection wire mode {mode!r}; expected "
                f"{self._MODE_INLINE} or {self._MODE_SHM}."
            )
        if nbytes > self._MAX_FRAME_BYTES:
            raise ValueError(
                f"LocalConnection frame size {nbytes} exceeds limit "
                f"{self._MAX_FRAME_BYTES}."
            )

        # Phase 2: materialize an owned contiguous byte buffer from either
        # POSIX shared memory (followed by 1-byte ACK) or inline socket bytes.
        if mode == self._MODE_SHM:
            pool_name: str | None = None
            if pool_name_len > 0:
                name_buf = bytearray(pool_name_len)
                self._recv_exact_into(sock, memoryview(name_buf))
                pool_name = name_buf.decode("utf-8")
            dst = self._alloc_recv_buffer(nbytes)
            if nbytes > 0:
                shm_pool = self._get_recv_shm(pool_name)
                ref = SHMTensorRef(
                    pool_name=shm_pool.name,
                    offset=shm_offset,
                    nbytes=nbytes,
                    dtype="u8",
                    shape=(nbytes,),
                )
                mv = memoryview(dst).cast("B")
                try:
                    shm_pool.copy_into(ref, mv)
                finally:
                    mv.release()
            self._send_chunks(sock, [b"\x01"])
            return flags, self._codec.decode(dst)

        dst = self._alloc_recv_buffer(nbytes)
        if nbytes > 0:
            mv = memoryview(dst).cast("B")
            try:
                self._recv_exact_into(sock, mv)
            finally:
                mv.release()
        return flags, self._codec.decode(dst)

    def _send_with_accel(self, sock: socket.socket, obj: Any) -> None:
        from ..transport.accel_plane import AccelPlane

        # Phase 1: split payload into MessagePack skeleton, CPU tensors/arrays,
        # and contiguous accelerator tensors.
        skeleton, cpu_tensors, accel_tensors = self._codec.split_payload(
            obj,
            small_accel_inline_bytes=0,
            require_contiguous=False,
        )
        if not accel_tensors:
            self._send_encoded_payload(sock, obj, flags=self._FLAG_PLAIN)
            return

        # Phase 2: synchronize producing streams and export vendor IPC handles
        # (falling back cleanly to CPU staging if the runtime disallows IPC).
        ipc_devs = {t.device for t in accel_tensors}
        for dev in ipc_devs:
            AccelPlane.sync_current_stream(dev)

        accel_entries: list[tuple[str, str, Any]] = []
        used_ipc_devs: set[Any] = set()
        for tensor in accel_tensors:
            dev_str = str(tensor.device)
            try:
                handle = AccelPlane.pack_ipc_tensor(tensor)
            except RuntimeError:
                accel_entries.append(("cpu", dev_str, tensor.cpu().contiguous()))
            else:
                accel_entries.append(("ipc", dev_str, handle))
                used_ipc_devs.add(tensor.device)

        # Phase 3: transmit envelope (CPU tensors/arrays still use SHM) and hold
        # exported GPU storages until the receiver copies and reclaims IPC handles.
        self._send_encoded_payload(
            sock,
            (skeleton, cpu_tensors, accel_entries),
            flags=self._FLAG_ACCEL,
        )
        if used_ipc_devs:
            self._used_accel_ipc_devs.update(str(dev) for dev in used_ipc_devs)
            self._recv_exact_into(sock, self._ack_mv)
            for dev in used_ipc_devs:
                AccelPlane.ipc_collect(dev)

    def _recv_with_accel(self, sock: socket.socket, envelope: Any) -> Any:
        from ..transport.accel_plane import AccelPlane

        skeleton, cpu_tensors, accel_entries = envelope
        accel_tensors: list[Any] = []
        used_ipc_devs: set[str] = set()
        has_ipc = any(kind == "ipc" for kind, _, _ in accel_entries)
        try:
            for kind, dev_str, item in accel_entries:
                if kind == "ipc":
                    accel_tensors.append(AccelPlane.unpack_ipc_tensor(item, dev_str))
                    used_ipc_devs.add(dev_str)
                elif kind == "cpu":
                    accel_tensors.append(item.to(dev_str))
                else:
                    raise RuntimeError(
                        f"Unknown LocalConnection accelerator entry kind {kind!r}."
                    )
        finally:
            # Reclaim remote IPC blocks BEFORE signaling the sender so the
            # producer can safely release storage or exit on offload().
            self._used_accel_ipc_devs.update(used_ipc_devs)
            for dev_str in used_ipc_devs:
                AccelPlane.ipc_collect(dev_str)
            if has_ipc:
                with contextlib.suppress(OSError):
                    self._send_chunks(sock, [b"\x01"])

        return self._codec.reassemble_payload(skeleton, cpu_tensors, accel_tensors)

    def send(self, obj: Any, *, timeout: float | None = None) -> None:
        """Send an arbitrary Python object, array, or tensor to the peer.

        Args:
            obj: Payload to transmit. NumPy arrays and CPU tensors above the
                internal threshold travel over POSIX shared memory; accelerator
                tensors travel over device IPC handles.
            timeout: Optional socket timeout in seconds, or ``None`` to block.
        """
        sock = self._require_socket()
        if timeout is not None:
            sock.settimeout(timeout)
        try:
            if self._has_accelerator_tensor(obj):
                self._send_with_accel(sock, obj)
            else:
                self._send_encoded_payload(sock, obj, flags=self._FLAG_PLAIN)
        finally:
            if timeout is not None and not self._closed:
                with contextlib.suppress(OSError):
                    sock.settimeout(None)

    def recv(self, *, timeout: float | None = None) -> Any:
        """Receive the next payload sent by the peer.

        Returned arrays and tensors are owned by the receiver so they remain
        valid after subsequent messages or after the peer process exits.

        Args:
            timeout: Optional socket timeout in seconds, or ``None`` to block.

        Returns:
            Decoded payload object.

        Raises:
            RuntimeError: If an unknown frame flag is received.
        """
        sock = self._require_socket()
        if timeout is not None:
            sock.settimeout(timeout)
        try:
            flags, payload = self._recv_encoded_payload(sock)
            if flags == self._FLAG_ACCEL:
                return self._recv_with_accel(sock, payload)
            if flags != self._FLAG_PLAIN:
                raise RuntimeError(
                    f"Unknown LocalConnection frame flags {flags!r}; expected "
                    f"{self._FLAG_PLAIN} or {self._FLAG_ACCEL}."
                )
            return payload
        finally:
            if timeout is not None and not self._closed:
                with contextlib.suppress(OSError):
                    sock.settimeout(None)

    def fileno(self) -> int:
        """Return the underlying socket file descriptor for ``select`` / ``poll``."""
        return self._require_socket().fileno()

    def poll(self, timeout: float | None = 0.0) -> bool:
        """Return whether incoming data or peer EOF is ready to read.

        Args:
            timeout: Seconds to wait (``0.0`` checks immediately; ``None``
                blocks until readable).

        Returns:
            ``True`` if :meth:`recv` will not block waiting for the next header.
        """
        return bool(self.wait([self], timeout=timeout))

    @staticmethod
    def wait(
        conns: Iterable[LocalConnection],
        timeout: float | None = None,
    ) -> list[LocalConnection]:
        """Wait until one or more local connections become readable or reach EOF.

        Uses ``select.poll`` on POSIX (avoiding both ``FD_SETSIZE`` limits and
        per-call ``epoll_create1`` overhead), falling back to
        :class:`selectors.DefaultSelector` on platforms without ``poll``.

        Args:
            conns: Connections to monitor for readability.
            timeout: Optional timeout in seconds, or ``None`` to block.

        Returns:
            List of connections ready for :meth:`recv` (empty on timeout).
        """
        conn_list = list(conns)
        if not conn_list:
            return []
        if hasattr(select, "poll"):
            poller = select.poll()
            fd_map: dict[int, LocalConnection] = {}
            mask = select.POLLIN | select.POLLHUP | select.POLLERR
            for conn in conn_list:
                fd = conn.fileno()
                fd_map[fd] = conn
                poller.register(fd, mask)
            timeout_ms = None if timeout is None else max(0.0, timeout * 1000.0)
            return [fd_map[fd] for fd, _ in poller.poll(timeout_ms)]
        with selectors.DefaultSelector() as selector:
            for conn in conn_list:
                selector.register(conn.fileno(), selectors.EVENT_READ, data=conn)
            events = selector.select(timeout=timeout)
            return [key.data for key, _ in events]

    @property
    def closed(self) -> bool:
        """Return whether this connection has been closed."""
        return self._closed

    def close(self, *, peer_dead: bool = False) -> None:
        """Close the socket and release shared-memory pools idempotently.

        Args:
            peer_dead: When ``True`` on the supervising parent endpoint, also
                unlinks any last-seen shared-memory segment owned by a dead
                child process so abnormal crashes (e.g. ``SIGKILL``) never leak
                ``/dev/shm`` entries.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sock = self._sock
            self._sock = None
            peer_pool_name = self._peer_pool_name
            self._peer_pool_name = None
            ipc_devs = tuple(self._used_accel_ipc_devs)
            self._used_accel_ipc_devs.clear()
        self._finalizer.detach()
        self._cleanup_handles(
            sock,
            self._send_shm_box,
            self._recv_shm_box,
            self._recv_buf_cache,
        )
        if peer_dead and self._is_owner_end and peer_pool_name is not None:
            with contextlib.suppress(OSError):
                SHMBufferPool.unlink_name(peer_pool_name)
        if ipc_devs and sys.modules.get("torch") is not None:
            import gc

            from ..transport.accel_plane import AccelPlane

            gc.collect()
            for dev_str in ipc_devs:
                with contextlib.suppress(Exception):
                    AccelPlane.ipc_collect(dev_str)

    def __enter__(self) -> LocalConnection:
        """Return self on context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Close this connection on context manager exit."""
        del exc_type, exc, tb
        self.close()

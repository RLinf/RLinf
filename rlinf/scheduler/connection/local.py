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
import select
import selectors
import socket
import struct
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from ..transport.codec import BinaryFrameCodec
from ..transport.shm import SHMBufferPool, SHMTensorRef

if TYPE_CHECKING:
    import numpy as np
    import torch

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

    # Wire header: [1B mode][1B flags/ack_kind][2B pool_name_len][8B nbytes][8B shm_offset]
    _HEADER_STRUCT: ClassVar[struct.Struct] = struct.Struct("<BBHQQ")
    _MODE_INLINE: ClassVar[int] = 1
    _MODE_SHM: ClassVar[int] = 2
    _MODE_ACK: ClassVar[int] = 3
    _FLAG_PLAIN: ClassVar[int] = 0
    _FLAG_ACCEL: ClassVar[int] = 1
    _FLAG_IPC_ACK: ClassVar[int] = 2
    _VALID_FLAGS: ClassVar[frozenset[int]] = frozenset(
        (_FLAG_PLAIN, _FLAG_ACCEL, _FLAG_ACCEL | _FLAG_IPC_ACK)
    )
    _ACK_SHM: ClassVar[int] = 1
    _ACK_IPC: ClassVar[int] = 2
    _ACK_SHM_FRAME: ClassVar[bytes] = _HEADER_STRUCT.pack(_MODE_ACK, _ACK_SHM, 0, 0, 0)
    _ACK_IPC_FRAME: ClassVar[bytes] = _HEADER_STRUCT.pack(_MODE_ACK, _ACK_IPC, 0, 0, 0)

    _SOCK_BUF_BYTES: ClassVar[int] = 4 * 1024 * 1024
    _MAX_FRAME_BYTES: ClassVar[int] = 4 * 1024 * 1024 * 1024
    _MAX_IOV_BATCH: ClassVar[int] = 64
    _SHM_THRESHOLD_BYTES: ClassVar[int] = 64 * 1024
    _MIN_SHM_POOL_BYTES: ClassVar[int] = 2 * 1024 * 1024
    _MAX_SHM_POOL_BYTES: ClassVar[int] = 128 * 1024 * 1024
    _MAX_RECV_CACHED_PER_BUCKET: ClassVar[int] = 2
    _MAX_RECV_BUCKETS: ClassVar[int] = 8
    _ACK_TIMEOUT_S: ClassVar[float] = 30.0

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
        self._codec = BinaryFrameCodec(
            compression="none", max_decompressed_bytes=self._MAX_FRAME_BYTES
        )
        self._send_shm_box: list[SHMBufferPool | None] = [None]
        self._recv_shm_box: list[SHMBufferPool | None] = [None]
        self._sent_pool_name: str | None = None
        self._peer_pool_name: str | None = None
        self._hdr_buf = bytearray(self._HEADER_STRUCT.size)
        self._hdr_mv = memoryview(self._hdr_buf)
        self._recv_buf_cache: dict[int, list[np.ndarray]] = {}
        self._pending_recv: deque[Any] = deque()
        self._used_accel_ipc_devs: set[str] = set()
        self._local_dev_uuids: dict[torch.device, str | None] = {}
        self._uuid_to_local_dev: dict[str, torch.device] | None = None
        self._lock = threading.Lock()
        self._active_io = 0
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
        if (
            self._send_shm_box[0] is not None
            or self._recv_shm_box[0] is not None
            or self._pending_recv
        ):
            raise ValueError(
                "Cannot pickle a LocalConnection after transfers have started."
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
        recv_buf_cache: dict[int, list[np.ndarray]],
        *,
        shutdown_sock: bool = False,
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
            if shutdown_sock:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()

    @classmethod
    def _tune_socket(cls, sock: socket.socket) -> None:
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, cls._SOCK_BUF_BYTES)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, cls._SOCK_BUF_BYTES)

    @staticmethod
    def _deadline_from_timeout(timeout: float | None, *, op: str) -> float | None:
        if timeout is None:
            return None
        if timeout <= 0:
            raise ValueError(
                f"Expected LocalConnection {op} timeout > 0 or None, got {timeout!r}."
            )
        return time.monotonic() + timeout

    @staticmethod
    def _apply_deadline(
        sock: socket.socket, deadline: float | None, *, op: str
    ) -> None:
        if deadline is None:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError(f"LocalConnection {op} timed out.")
        sock.settimeout(remaining)

    @classmethod
    def _send_chunks(
        cls,
        sock: socket.socket,
        chunks: Sequence[bytes | bytearray | memoryview],
        *,
        deadline: float | None = None,
    ) -> None:
        views = [memoryview(c).cast("B") for c in chunks if len(c) > 0]
        idx = 0
        n_views = len(views)
        use_sendmsg = hasattr(sock, "sendmsg")
        while idx < n_views:
            cls._apply_deadline(sock, deadline, op="send")
            try:
                if use_sendmsg:
                    sent = sock.sendmsg(views[idx : idx + cls._MAX_IOV_BATCH])
                else:
                    sent = sock.send(views[idx])
            except (TimeoutError, BlockingIOError) as exc:
                raise TimeoutError("LocalConnection send timed out.") from exc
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

    def _recv_exact_into(
        self,
        sock: socket.socket,
        dst: memoryview,
        *,
        deadline: float | None = None,
        allow_idle_timeout: bool = False,
    ) -> None:
        total = len(dst)
        offset = 0
        while offset < total:
            try:
                self._apply_deadline(sock, deadline, op="recv")
                n = sock.recv_into(dst[offset:])
            except (TimeoutError, BlockingIOError) as exc:
                if offset > 0 or not allow_idle_timeout:
                    # Mid-frame timeout leaves unread bytes in the stream; close
                    # so subsequent calls fail fast instead of desyncing frames.
                    self.close()
                raise TimeoutError("LocalConnection recv timed out.") from exc
            except BaseException:
                self.close()
                raise
            if n == 0:
                raise EOFError("Peer closed LocalConnection during recv.")
            offset += n

    @contextlib.contextmanager
    def _ack_on_exit(self, sock: socket.socket, frame: bytes) -> Iterator[None]:
        """Send a framed completion ACK on normal exit, or close the stream on error.

        Never sends a completion ACK after a framing/read/unpack failure; closing
        the socket instead immediately unblocks the sender in :meth:`_wait_ack`
        with ``EOFError`` / ``BrokenPipeError`` rather than a false-success ACK.
        """
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            self.close()
            raise
        if not failed:
            prev_timeout = sock.gettimeout()
            deadline = time.monotonic() + self._ACK_TIMEOUT_S
            try:
                self._send_chunks(sock, [frame], deadline=deadline)
            except BaseException:
                self.close()
                raise
            finally:
                with contextlib.suppress(OSError):
                    sock.settimeout(prev_timeout)

    def _require_socket(self) -> socket.socket:
        with self._lock:
            sock = self._sock
            if sock is None or self._closed:
                raise OSError("LocalConnection is closed.")
            return sock

    @contextlib.contextmanager
    def _io_socket(self) -> Iterator[socket.socket]:
        with self._lock:
            sock = self._sock
            if sock is None or self._closed:
                raise OSError("LocalConnection is closed.")
            self._active_io += 1
        try:
            yield sock
        finally:
            with self._lock:
                self._active_io -= 1

    def _alloc_recv_buffer(self, nbytes: int) -> bytearray | np.ndarray:
        """Allocate a writable receive buffer, reusing idle pre-faulted arrays for medium frames."""
        if _np is None or nbytes < self._SHM_THRESHOLD_BYTES:
            return bytearray(nbytes)
        if _IDLE_BUCKET_REFCOUNT is None or nbytes > self._MAX_SHM_POOL_BYTES:
            return _np.empty(nbytes, dtype=_np.uint8)
        cap = 1 << (nbytes - 1).bit_length()
        with self._lock:
            if self._closed:
                raise OSError("LocalConnection is closed.")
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
        aligned = SHMBufferPool.align_up(min_bytes)
        if aligned > self._MAX_SHM_POOL_BYTES:
            return None
        with self._lock:
            if self._closed:
                raise OSError("LocalConnection is closed.")
            current = self._send_shm_box[0]
            if current is not None and current.size >= aligned:
                return current
        target = max(self._MIN_SHM_POOL_BYTES, 1 << (aligned - 1).bit_length())
        target = min(target, self._MAX_SHM_POOL_BYTES)
        try:
            new_pool = SHMBufferPool.create(target)
        except OSError:
            return None
        displaced: SHMBufferPool | None = None
        with self._lock:
            if self._closed:
                with contextlib.suppress(Exception):
                    new_pool.close()
                raise OSError("LocalConnection is closed.")
            displaced = self._send_shm_box[0]
            self._send_shm_box[0] = new_pool
            self._sent_pool_name = None
        if displaced is not None:
            with contextlib.suppress(Exception):
                displaced.close()
        return new_pool

    def _get_recv_shm(self, pool_name: str | None) -> SHMBufferPool:
        with self._lock:
            if self._closed:
                raise OSError("LocalConnection is closed.")
            current = self._recv_shm_box[0]
            if pool_name is None:
                if current is None:
                    raise RuntimeError(
                        "Received SHM frame without pool name before any SHM pool was announced."
                    )
                return current
            if current is not None and current.name == pool_name:
                return current
        attached = SHMBufferPool.attach(pool_name)
        displaced: SHMBufferPool | None = None
        with self._lock:
            if self._closed:
                with contextlib.suppress(Exception):
                    attached.close()
                raise OSError("LocalConnection is closed.")
            displaced = self._recv_shm_box[0]
            self._recv_shm_box[0] = attached
            self._peer_pool_name = pool_name
        if displaced is not None:
            with contextlib.suppress(Exception):
                displaced.close()
        return attached

    def _wait_ack(
        self,
        sock: socket.socket,
        expected_ack: int,
        *,
        deadline: float | None = None,
    ) -> None:
        """Await a framed ACK while buffering any concurrent incoming peer messages."""
        while True:
            mode, item = self._recv_next_frame(
                sock, deadline=deadline, allow_idle_timeout=False
            )
            if mode == self._MODE_ACK:
                if item != expected_ack:
                    self.close()
                    raise RuntimeError(
                        f"Unexpected LocalConnection ACK kind {item!r}; "
                        f"expected {expected_ack!r}."
                    )
                return
            self._pending_recv.append(item)

    def _send_encoded_payload(
        self,
        sock: socket.socket,
        payload: Any,
        *,
        flags: int,
        deadline: float | None = None,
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
            # with a framed copy-done ACK so the slot frees immediately while
            # staying safe under full-duplex concurrent peer sends.
            if self._SHM_THRESHOLD_BYTES <= total_bytes <= self._MAX_SHM_POOL_BYTES:
                shm_pool = self._ensure_send_shm(total_bytes)
                ref: SHMTensorRef | None = None
                if shm_pool is not None:
                    try:
                        ref = shm_pool.put_chunks(frame.chunks, total_bytes=total_bytes)
                    except (MemoryError, OSError):
                        ref = None
                if ref is not None and shm_pool is not None:
                    ack_received = False
                    try:
                        pool_name_b = (
                            ref.pool_name.encode("utf-8")
                            if self._sent_pool_name != ref.pool_name
                            else b""
                        )
                        hdr = self._HEADER_STRUCT.pack(
                            self._MODE_SHM,
                            flags,
                            len(pool_name_b),
                            total_bytes,
                            ref.offset,
                        )
                        self._send_chunks(
                            sock,
                            [hdr, pool_name_b] if pool_name_b else [hdr],
                            deadline=deadline,
                        )
                        self._sent_pool_name = ref.pool_name
                        self._wait_ack(sock, self._ACK_SHM, deadline=deadline)
                        ack_received = True
                    except BaseException:
                        # Poison/close before releasing SHM so the peer sees EOF
                        # and cannot observe a reused slot or send a late ACK.
                        self.close()
                        raise
                    finally:
                        if ack_received:
                            with contextlib.suppress(KeyError, RuntimeError):
                                shm_pool.release(ref)
                    return

            # Phase 3: inline gather-write over UDS for small or oversized frames.
            hdr = self._HEADER_STRUCT.pack(self._MODE_INLINE, flags, 0, total_bytes, 0)
            try:
                if total_bytes == 0:
                    self._send_chunks(sock, [hdr], deadline=deadline)
                else:
                    self._send_chunks(sock, [hdr, *frame.chunks], deadline=deadline)
            except BaseException:
                self.close()
                raise

    def _recv_next_frame(
        self,
        sock: socket.socket,
        *,
        deadline: float | None = None,
        allow_idle_timeout: bool = True,
    ) -> tuple[int, Any]:
        # Phase 1: read fixed 20-byte frame header and short-circuit ACK frames.
        self._recv_exact_into(
            sock,
            self._hdr_mv,
            deadline=deadline,
            allow_idle_timeout=allow_idle_timeout,
        )
        mode, flags, pool_name_len, nbytes, shm_offset = (
            self._HEADER_STRUCT.unpack_from(self._hdr_buf, 0)
        )
        if mode == self._MODE_ACK:
            return self._MODE_ACK, flags
        if mode not in (self._MODE_INLINE, self._MODE_SHM):
            self.close()
            raise RuntimeError(
                f"Unknown LocalConnection wire mode {mode!r}; expected "
                f"{self._MODE_INLINE}, {self._MODE_SHM}, or {self._MODE_ACK}."
            )
        if flags not in self._VALID_FLAGS:
            self.close()
            raise RuntimeError(
                f"Unknown LocalConnection frame flags {flags!r}; expected one of "
                f"{sorted(self._VALID_FLAGS)}."
            )
        if nbytes > self._MAX_FRAME_BYTES:
            self.close()
            raise ValueError(
                f"LocalConnection frame size {nbytes} exceeds limit "
                f"{self._MAX_FRAME_BYTES}."
            )

        # Phase 2 & 3: materialize an owned contiguous byte buffer (SHM or
        # inline) and decode the payload. Nest the SHM ACK scope inside the IPC
        # ACK scope so a dual-ACK frame (_MODE_SHM with _FLAG_IPC_ACK) always
        # emits _ACK_SHM before _ACK_IPC on both normal and error exits.
        with (
            self._ack_on_exit(sock, self._ACK_IPC_FRAME)
            if (flags & self._FLAG_IPC_ACK)
            else contextlib.nullcontext()
        ):
            # Phase 2: copy from POSIX shared memory (followed by framed SHM
            # ACK) or read inline socket bytes into an owned contiguous buffer.
            with (
                self._ack_on_exit(sock, self._ACK_SHM_FRAME)
                if mode == self._MODE_SHM
                else contextlib.nullcontext()
            ):
                pool_name: str | None = None
                if mode == self._MODE_SHM and pool_name_len > 0:
                    name_buf = bytearray(pool_name_len)
                    self._recv_exact_into(sock, memoryview(name_buf), deadline=deadline)
                    pool_name = name_buf.decode("utf-8")

                dst = self._alloc_recv_buffer(nbytes)
                if nbytes > 0:
                    mv = (
                        memoryview(dst).cast("B")
                        if isinstance(dst, bytearray)
                        else dst.data.cast("B")
                    )
                    try:
                        if mode == self._MODE_SHM:
                            shm_pool = self._get_recv_shm(pool_name)
                            ref = SHMTensorRef(
                                pool_name=shm_pool.name,
                                offset=shm_offset,
                                nbytes=nbytes,
                                dtype="u8",
                                shape=(nbytes,),
                            )
                            shm_pool.copy_into(ref, mv)
                        else:
                            self._recv_exact_into(sock, mv, deadline=deadline)
                    finally:
                        mv.release()

            # Phase 3: decode payload and unpack accelerator tensors.
            if flags == self._FLAG_PLAIN:
                return mode, self._codec.decode(dst)
            payload = self._codec.decode(dst)
            return mode, self._recv_with_accel(payload)

    def _cached_device_uuid(self, dev: torch.device) -> str | None:
        if dev not in self._local_dev_uuids:
            from ..transport.accel_plane import AccelPlane

            self._local_dev_uuids[dev] = AccelPlane.device_uuid(
                dev, init_if_needed=True
            )
        return self._local_dev_uuids[dev]

    def _resolve_recv_device(
        self,
        dev_str: str,
        dev_uuid: str | None,
        *,
        require_exact_ipc: bool,
    ) -> torch.device:
        import torch

        from ..transport.accel_plane import AccelPlane

        if dev_uuid is not None:
            if self._uuid_to_local_dev is None:
                uuid_map: dict[str, torch.device] = {}
                dev_type = AccelPlane.current_device_type()
                platform = (
                    AccelPlane.torch_platform_for(dev_type)
                    if dev_type is not None and dev_type != "cpu"
                    else None
                )
                count_fn: Any = getattr(platform, "device_count", None)
                if platform is not None and callable(count_fn):
                    raw_count: Any = count_fn()
                    for idx in range(int(raw_count)):
                        local_dev = torch.device(f"{dev_type}:{idx}")
                        uid = AccelPlane.device_uuid(local_dev, init_if_needed=True)
                        if uid is not None:
                            uuid_map[uid] = local_dev
                self._uuid_to_local_dev = uuid_map
            matched = self._uuid_to_local_dev.get(dev_uuid)
            if matched is not None:
                return matched
            if require_exact_ipc:
                raise RuntimeError(
                    f"Cannot unpack LocalConnection IPC tensor from physical device "
                    f"{dev_uuid!r} ({dev_str}): device is not visible to this process "
                    f"(visible UUIDs: {sorted(self._uuid_to_local_dev)})."
                )
            cur_dev = AccelPlane.current_device(init_if_needed=False)
            return cur_dev if cur_dev is not None else torch.device("cpu")
        return torch.device(dev_str)

    def _pack_device_group(
        self,
        dev: torch.device,
        group: list[tuple[int, torch.Tensor]],
        *,
        use_ipc: bool,
        keepalive_slabs: list[torch.Tensor],
    ) -> tuple[tuple[str, str, str | None, Any, Any], bool]:
        """Pack one device's tensors into an IPC handle, CPU fallback, or empty spec.

        Keeping slab construction in this helper ensures no local slab binding
        in :meth:`_send_with_accel` survives ``keepalive_slabs.clear()``.
        """
        import torch

        from ..transport.accel_plane import AccelPlane

        dev_str = str(dev)
        dev_uuid = self._cached_device_uuid(dev)
        if len(group) == 1:
            pos, tensor = group[0]
            if tensor.numel() == 0:
                spec = (
                    pos,
                    0,
                    0,
                    self._codec.dtype_to_wire_name(tensor.dtype),
                    list(tensor.shape),
                )
                return ("empty", dev_str, dev_uuid, None, [spec]), False
            if use_ipc:
                AccelPlane.sync_current_stream(dev)
                try:
                    handle = AccelPlane.pack_ipc_tensor(tensor)
                except RuntimeError:
                    pass
                else:
                    keepalive_slabs.append(tensor)
                    return ("ipc", dev_str, dev_uuid, handle, pos), True
            return ("cpu", dev_str, dev_uuid, tensor.cpu().contiguous(), pos), False

        specs: list[tuple[int, int, int, str, list[int]]] = []
        offset = 0
        for pos, tensor in group:
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes > 0:
                offset = (offset + 15) & ~15
            specs.append(
                (
                    pos,
                    offset,
                    nbytes,
                    self._codec.dtype_to_wire_name(tensor.dtype),
                    list(tensor.shape),
                )
            )
            offset += nbytes

        if offset == 0:
            return ("empty", dev_str, dev_uuid, None, specs), False

        slab = torch.empty(offset, dtype=torch.uint8, device=dev)
        for (_, tensor), (_, off, nbytes, _, _) in zip(group, specs):
            if nbytes == 0:
                continue
            src_u8 = torch.empty(0, dtype=torch.uint8, device=dev).set_(
                tensor.untyped_storage(),
                int(tensor.storage_offset()) * int(tensor.element_size()),
                (nbytes,),
                (1,),
            )
            slab[off : off + nbytes].copy_(src_u8)

        if use_ipc:
            AccelPlane.sync_current_stream(dev)
            try:
                handle = AccelPlane.pack_ipc_tensor(slab)
            except RuntimeError:
                pass
            else:
                keepalive_slabs.append(slab)
                return ("ipc_slab", dev_str, dev_uuid, handle, specs), True
        return ("cpu_slab", dev_str, dev_uuid, slab.cpu(), specs), False

    def _pack_all_device_groups(
        self,
        accel_tensors: list[torch.Tensor],
        *,
        use_ipc: bool,
        keepalive_slabs: list[torch.Tensor],
    ) -> tuple[list[tuple[str, str, str | None, Any, Any]], set[torch.device]]:
        """Group and pack accelerator tensors per device without retaining frame refs."""
        by_device: dict[torch.device, list[tuple[int, torch.Tensor]]] = {}
        for pos, tensor in enumerate(accel_tensors):
            by_device.setdefault(tensor.device, []).append((pos, tensor))

        accel_batches: list[tuple[str, str, str | None, Any, Any]] = []
        used_ipc_devs: set[torch.device] = set()
        for dev, group in by_device.items():
            entry, dev_used_ipc = self._pack_device_group(
                dev,
                group,
                use_ipc=use_ipc,
                keepalive_slabs=keepalive_slabs,
            )
            accel_batches.append(entry)
            if dev_used_ipc:
                used_ipc_devs.add(dev)
        return accel_batches, used_ipc_devs

    def _send_with_accel(
        self,
        sock: socket.socket,
        obj: Any,
        *,
        deadline: float | None = None,
    ) -> None:
        from ..transport.accel_plane import AccelPlane

        # Phase 1: split payload into MessagePack skeleton, CPU tensors/arrays,
        # and contiguous accelerator tensors.
        skeleton, cpu_tensors, accel_tensors = self._codec.split_payload(
            obj,
            small_accel_inline_bytes=0,
            require_contiguous=False,
        )
        num_accel = len(accel_tensors)
        if num_accel == 0:
            self._send_encoded_payload(
                sock, obj, flags=self._FLAG_PLAIN, deadline=deadline
            )
            return

        # Phase 2: coalesce multiple tensors per device into one 16B-aligned
        # uint8 slab so N tensors on the same GPU pay only ONE IPC handle export
        # and ONE stream sync instead of N. Non-IPC accelerators route directly
        # to CPU SHM without pickling device storages.
        keepalive_slabs: list[torch.Tensor] = []
        accel_batches, used_ipc_devs = self._pack_all_device_groups(
            accel_tensors,
            use_ipc=AccelPlane.supports_native_ipc(),
            keepalive_slabs=keepalive_slabs,
        )
        # Drop split_payload refs so keepalive_slabs is the sole owner of any
        # temporary contiguous copies and ipc_collect() reclaims them immediately.
        accel_tensors.clear()

        if used_ipc_devs:
            self._used_accel_ipc_devs.update(str(dev) for dev in used_ipc_devs)

        # Phase 3: transmit envelope (encoding IPC ACK requirement in header flags)
        # and hold exported storages until the receiver copies and reclaims IPC handles.
        flags = self._FLAG_ACCEL | (self._FLAG_IPC_ACK if used_ipc_devs else 0)
        try:
            self._send_encoded_payload(
                sock,
                (skeleton, cpu_tensors, num_accel, accel_batches),
                flags=flags,
                deadline=deadline,
            )
            if used_ipc_devs:
                try:
                    self._wait_ack(sock, self._ACK_IPC, deadline=deadline)
                except BaseException:
                    self.close()
                    raise
        finally:
            keepalive_slabs.clear()
            for dev in used_ipc_devs:
                with contextlib.suppress(Exception):
                    AccelPlane.ipc_collect(dev)

    def _recv_with_accel(self, envelope: Any) -> Any:
        import torch

        from ..transport.accel_plane import AccelPlane

        skeleton, cpu_tensors, num_accel, accel_batches = envelope
        accel_by_pos: dict[int, torch.Tensor] = {}
        used_ipc_devs: set[str] = set()
        try:
            for kind, dev_str, dev_uuid, item, meta in accel_batches:
                target_dev = self._resolve_recv_device(
                    dev_str,
                    dev_uuid,
                    require_exact_ipc=kind in ("ipc", "ipc_slab"),
                )
                target_dev_str = str(target_dev)
                if kind == "ipc":
                    used_ipc_devs.add(target_dev_str)
                    accel_by_pos[meta] = AccelPlane.unpack_ipc_tensor(
                        item, target_dev_str
                    )
                elif kind == "cpu":
                    accel_by_pos[meta] = item.to(target_dev)
                elif kind == "ipc_slab":
                    used_ipc_devs.add(target_dev_str)
                    slices = [
                        (off, nbytes, dtype_name, shape)
                        for _, off, nbytes, dtype_name, shape in meta
                    ]
                    unpacked = AccelPlane.unpack_ipc_slab(item, target_dev_str, slices)
                    for (pos, _, _, _, _), tensor in zip(meta, unpacked):
                        accel_by_pos[pos] = tensor
                elif kind == "cpu_slab":
                    enqueued = False
                    try:
                        for pos, off, nbytes, dtype_name, shape in meta:
                            dtype = self._codec.wire_name_to_dtype(dtype_name)
                            if nbytes == 0:
                                accel_by_pos[pos] = torch.empty(
                                    shape, dtype=dtype, device=target_dev
                                )
                            else:
                                accel_by_pos[pos] = (
                                    item[off : off + nbytes]
                                    .view(dtype)
                                    .reshape(shape)
                                    .to(target_dev, non_blocking=True)
                                )
                                enqueued = True
                    finally:
                        if enqueued and target_dev.type != "cpu":
                            AccelPlane.sync_current_stream(target_dev)
                elif kind == "empty":
                    for pos, _, _, dtype_name, shape in meta:
                        dtype = self._codec.wire_name_to_dtype(dtype_name)
                        accel_by_pos[pos] = torch.empty(
                            shape, dtype=dtype, device=target_dev
                        )
                else:
                    raise RuntimeError(
                        f"Unknown LocalConnection accelerator entry kind {kind!r}."
                    )
        finally:
            # Reclaim remote IPC blocks BEFORE _recv_next_frame's _ack_on_exit
            # signals the sender so the producer can release storage safely.
            self._used_accel_ipc_devs.update(used_ipc_devs)
            for dev_str in used_ipc_devs:
                with contextlib.suppress(Exception):
                    AccelPlane.ipc_collect(dev_str)

        accel_tensors = [accel_by_pos[i] for i in range(int(num_accel))]
        return self._codec.reassemble_payload(skeleton, cpu_tensors, accel_tensors)

    def send(self, obj: Any, *, timeout: float | None = None) -> None:
        """Send an arbitrary Python object, array, or tensor to the peer.

        Args:
            obj: Payload to transmit. NumPy arrays and CPU tensors above the
                internal threshold travel over POSIX shared memory; accelerator
                tensors travel over device IPC handles.
            timeout: Optional end-to-end timeout in seconds (``> 0``), or
                ``None`` to block.
        """
        deadline = self._deadline_from_timeout(timeout, op="send")
        with self._io_socket() as sock:
            try:
                if BinaryFrameCodec.contains_accelerator_tensor(obj):
                    self._send_with_accel(sock, obj, deadline=deadline)
                else:
                    self._send_encoded_payload(
                        sock, obj, flags=self._FLAG_PLAIN, deadline=deadline
                    )
            finally:
                if timeout is not None and not self._closed:
                    with contextlib.suppress(OSError):
                        sock.settimeout(None)

    def recv(self, *, timeout: float | None = None) -> Any:
        """Receive the next payload sent by the peer.

        Returned arrays and tensors are owned by the receiver so they remain
        valid after subsequent messages or after the peer process exits. Use
        :meth:`poll` with ``timeout=0.0`` to check readiness without blocking.

        Args:
            timeout: Optional end-to-end timeout in seconds (``> 0``), or
                ``None`` to block.

        Returns:
            Decoded payload object.

        Raises:
            RuntimeError: If an unexpected wire control frame is received.
        """
        deadline = self._deadline_from_timeout(timeout, op="recv")
        with self._io_socket() as sock:
            if self._pending_recv:
                return self._pending_recv.popleft()
            try:
                mode, payload = self._recv_next_frame(sock, deadline=deadline)
                if mode == self._MODE_ACK:
                    self.close()
                    raise RuntimeError(
                        f"Unexpected LocalConnection ACK kind {payload!r} during recv()."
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
        buffered = [conn for conn in conn_list if conn._pending_recv]
        if buffered:
            return buffered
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
        peer_pool_to_unlink: str | None = None
        sock: socket.socket | None = None
        send_shm: SHMBufferPool | None = None
        recv_shm: SHMBufferPool | None = None
        ipc_devs: tuple[str, ...] = ()
        shutdown_sock = False
        with self._lock:
            if peer_dead and self._is_owner_end and self._peer_pool_name is not None:
                peer_pool_to_unlink = self._peer_pool_name
                self._peer_pool_name = None
            already_closed = self._closed
            if not already_closed:
                self._closed = True
                shutdown_sock = self._active_io > 0
                sock = self._sock
                self._sock = None
                send_shm = self._send_shm_box[0]
                self._send_shm_box[0] = None
                recv_shm = self._recv_shm_box[0]
                self._recv_shm_box[0] = None
                self._recv_buf_cache.clear()
                ipc_devs = tuple(self._used_accel_ipc_devs)
                self._used_accel_ipc_devs.clear()
                self._pending_recv.clear()
        if not already_closed:
            self._finalizer.detach()
            self._cleanup_handles(
                sock,
                [send_shm],
                [recv_shm],
                {},
                shutdown_sock=shutdown_sock,
            )
            if ipc_devs and sys.modules.get("torch") is not None:
                import gc

                from ..transport.accel_plane import AccelPlane

                gc.collect()
                for dev_str in ipc_devs:
                    with contextlib.suppress(Exception):
                        AccelPlane.ipc_collect(dev_str)
        if peer_pool_to_unlink is not None:
            with contextlib.suppress(OSError):
                SHMBufferPool.unlink_name(peer_pool_to_unlink)

    def __enter__(self) -> LocalConnection:
        """Return self on context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Close this connection on context manager exit."""
        del exc_type, exc, tb
        self.close()

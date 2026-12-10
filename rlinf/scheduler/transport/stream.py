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

"""High-speed zero-copy binary stream transport over UDS+SHM and TCP.

Provides one shared length-prefixed multiplexed binary RPC protocol over both
same-host Unix Domain Sockets (with optional zero-copy :class:`SHMBufferPool`
tensor offload and piggybacked slot reclamation) and cross-host ``TCP_NODELAY``
sockets. Uses blocking C-level ``sendmsg`` gather-writes and ``recv_into``
reads straight into reusable :class:`TensorBufferPool` backing buffers so large
payloads cross TCP with zero intermediate copies and zero page-fault churn.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import socket
import struct
import threading
import weakref
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, ClassVar

import torch

from ..cluster.config import TensorBufferPoolConfig
from ..collective.tensor_buffer_pool import TensorBufferPool
from .codec import BinaryFrameCodec
from .ring import StagingRingBuffer
from .shm import SHMBufferPool, SHMTensorRef

StreamHandler = Callable[[Any], Awaitable[Any]]


class SocketStreamIO:
    """Shared framing constants and blocking socket I/O helpers for stream transports."""

    HEADER_STRUCT: ClassVar[struct.Struct] = struct.Struct("<IIBH")
    ACK_COUNT_STRUCT: ClassVar[struct.Struct] = struct.Struct("<H")
    ACK_ENTRY_STRUCT: ClassVar[struct.Struct] = struct.Struct("<II")
    FLAG_ERROR: ClassVar[int] = 0x01
    FLAG_SHM_ACKS: ClassVar[int] = 0x02
    FLAG_GPU_HINT: ClassVar[int] = 0x04
    MAX_FRAME_BYTES: ClassVar[int] = 256 * 1024 * 1024
    SOCK_BUF_BYTES: ClassVar[int] = 4 * 1024 * 1024
    POOLED_RECV_THRESHOLD_BYTES: ClassVar[int] = 16 * 1024
    INLINE_SEND_THRESHOLD_BYTES: ClassVar[int] = 256 * 1024
    DEFAULT_RECV_POOL_BYTES: ClassVar[int] = 128 * 1024 * 1024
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
        return "|".join(parts)

    @classmethod
    def pack_shm_acks(cls, acks: list[tuple[int, int]]) -> bytes:
        """Encode SHM ``(offset, nbytes)`` slot acknowledgements."""
        if not acks:
            return b""
        out = bytearray(
            cls.ACK_COUNT_STRUCT.size + len(acks) * cls.ACK_ENTRY_STRUCT.size
        )
        cls.ACK_COUNT_STRUCT.pack_into(out, 0, len(acks))
        pos = cls.ACK_COUNT_STRUCT.size
        for offset, nbytes in acks:
            cls.ACK_ENTRY_STRUCT.pack_into(out, pos, offset, nbytes)
            pos += cls.ACK_ENTRY_STRUCT.size
        return bytes(out)

    @classmethod
    def unpack_shm_acks(cls, buf: memoryview) -> tuple[list[tuple[int, int]], int]:
        """Decode SHM ``(offset, nbytes)`` slot acknowledgements from ``buf``."""
        if len(buf) < cls.ACK_COUNT_STRUCT.size:
            raise ValueError("Truncated SHM ack header in binary stream frame.")
        (count,) = cls.ACK_COUNT_STRUCT.unpack_from(buf, 0)
        needed = cls.ACK_COUNT_STRUCT.size + count * cls.ACK_ENTRY_STRUCT.size
        if len(buf) < needed:
            raise ValueError("Truncated SHM ack entries in binary stream frame.")
        acks: list[tuple[int, int]] = []
        pos = cls.ACK_COUNT_STRUCT.size
        for _ in range(count):
            offset, nbytes = cls.ACK_ENTRY_STRUCT.unpack_from(buf, pos)
            acks.append((offset, nbytes))
            pos += cls.ACK_ENTRY_STRUCT.size
        return acks, pos

    @classmethod
    def tune_socket(cls, sock: socket.socket) -> None:
        """Apply ``TCP_NODELAY`` and enlarged socket buffers."""
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, cls.SOCK_BUF_BYTES)
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, cls.SOCK_BUF_BYTES)

    @classmethod
    def alloc_recv_buffer(
        cls,
        nbytes: int,
        pool: TensorBufferPool,
    ) -> tuple[bytearray | memoryview | torch.Tensor, memoryview]:
        """Allocate a writable receive buffer backed by ``pool`` for large frames."""
        if nbytes == 0:
            empty = bytearray()
            return empty, memoryview(empty)
        if nbytes <= cls.POOLED_RECV_THRESHOLD_BYTES:
            buf = bytearray(nbytes)
            return buf, memoryview(buf)
        lease = pool.try_acquire(nbytes)
        if lease is not None:
            # Wrap in a ctypes array so torch/numpy retain the owner until GC.
            raw = lease.tensor[:nbytes].numpy()
            owner = (ctypes.c_ubyte * nbytes).from_buffer(raw)
            weakref.finalize(owner, lease.release)
            mv = memoryview(owner).cast("B")
            return mv, mv
        tensor = torch.empty(nbytes, dtype=torch.uint8)
        return tensor, memoryview(tensor.numpy()).cast("B")

    @staticmethod
    def recv_exact_into(sock: socket.socket, dst: memoryview) -> None:
        """Read exactly ``len(dst)`` bytes directly into ``dst`` in blocking C I/O."""
        total = len(dst)
        offset = 0
        while offset < total:
            n = sock.recv_into(dst[offset:])
            if n == 0:
                raise EOFError("Peer closed binary stream connection.")
            offset += n

    @classmethod
    def send_chunks(
        cls,
        sock: socket.socket,
        chunks: list[bytes | memoryview],
    ) -> None:
        """Gather-write ``chunks`` directly via blocking ``sock.sendmsg``."""
        views = [memoryview(c).cast("B") for c in chunks if len(c) > 0]
        idx = 0
        n_views = len(views)
        use_sendmsg = hasattr(sock, "sendmsg")
        while idx < n_views:
            if use_sendmsg:
                sent = sock.sendmsg(views[idx : idx + cls.MAX_IOV_BATCH])
            else:
                sent = sock.send(views[idx])
            if sent == 0:
                raise ConnectionError("Peer closed binary stream during send.")
            while sent > 0 and idx < n_views:
                vlen = len(views[idx])
                if sent >= vlen:
                    sent -= vlen
                    idx += 1
                else:
                    views[idx] = views[idx][sent:]
                    sent = 0

    @staticmethod
    def slice_body(
        buf: bytearray | memoryview | torch.Tensor,
        mv: memoryview,
        pos: int,
    ) -> bytearray | memoryview | torch.Tensor:
        """Return a view of ``buf`` starting at byte offset ``pos``."""
        if pos == 0:
            return buf
        if isinstance(buf, torch.Tensor):
            return buf[pos:]
        return mv[pos:]


class BinaryStreamServer:
    """Multiplexed persistent binary frame RPC server over UDS or TCP.

    When serving on a Unix Domain Socket with ``shm_pool`` enabled, tensors
    meeting ``shm_threshold_bytes`` are placed into POSIX shared memory and
    referenced by compact descriptors. Client slot releases are piggybacked on
    subsequent requests, and any remaining slots are reclaimed immediately when
    a client disconnects.
    """

    def __init__(
        self,
        routes: dict[str, StreamHandler],
        *,
        codec: BinaryFrameCodec | None = None,
        uds_path: str | Path | None = None,
        tcp_host: str | None = None,
        tcp_port: int = 0,
        shm_pool: SHMBufferPool | None = None,
        shm_threshold_bytes: int = 4096,
        staging_ring_bytes: int = 4 * 1024 * 1024,
        coalesce_threshold_bytes: int = 256 * 1024,
        recv_pool_bytes: int = SocketStreamIO.DEFAULT_RECV_POOL_BYTES,
    ) -> None:
        """Initialize the binary stream server without binding yet.

        Args:
            routes: Mapping of route path (e.g. ``"/chunk_step"``) to async handler.
            codec: Binary frame codec shared with the owning transport server.
            uds_path: Unix Domain Socket path to bind (mutually exclusive with ``tcp_host``).
            tcp_host: TCP bind address (mutually exclusive with ``uds_path``).
            tcp_port: TCP bind port (``0`` picks an ephemeral port).
            shm_pool: Optional owner :class:`SHMBufferPool` for UDS zero-copy offload.
            shm_threshold_bytes: Minimum tensor byte size offloaded into SHM.
            staging_ring_bytes: Capacity of the reusable send ring buffer.
            coalesce_threshold_bytes: Small-frame coalescing threshold.
            recv_pool_bytes: Memory budget for the reusable receive buffer pool.

        Raises:
            ValueError: If neither or both of ``uds_path`` and ``tcp_host`` are set.
        """
        if (uds_path is None) == (tcp_host is None):
            raise ValueError("Specify exactly one of 'uds_path' or 'tcp_host'.")
        self._routes = routes
        self._codec = codec or BinaryFrameCodec()
        self._uds_path = Path(uds_path) if uds_path is not None else None
        self._tcp_host = tcp_host
        self._tcp_port = tcp_port
        self._shm_pool = shm_pool if uds_path is not None else None
        self._shm_threshold_bytes = shm_threshold_bytes
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._recv_pool = TensorBufferPool(
            TensorBufferPoolConfig(max_bytes=recv_pool_bytes)
        )
        self._listen_sock: socket.socket | None = None
        self._accept_task: asyncio.Task[None] | None = None
        self._bound_port: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._conn_lock = threading.Lock()
        self._active_conns: set[socket.socket] = set()
        self._reader_threads: set[threading.Thread] = set()
        self._active_tasks: set[asyncio.Task[None]] = set()
        self._stopping = False

    @property
    def uds_path(self) -> Path | None:
        """Return the bound UDS path if running in UDS mode."""
        return self._uds_path

    @property
    def port(self) -> int:
        """Return the active bound TCP port once started.

        Raises:
            RuntimeError: If not running in TCP mode or not started.
        """
        if self._bound_port is None:
            raise RuntimeError("BinaryStreamServer is not bound to a TCP port.")
        return self._bound_port

    async def start(self) -> None:
        """Bind the UDS or TCP listener and begin accepting connections."""
        if self._listen_sock is not None:
            return
        self._stopping = False
        self._loop = asyncio.get_running_loop()
        if self._uds_path is not None:
            self._uds_path.parent.mkdir(parents=True, exist_ok=True)
            if self._uds_path.exists():
                self._uds_path.unlink()
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                SocketStreamIO.tune_socket(sock)
                sock.bind(str(self._uds_path))
                sock.listen(128)
                sock.setblocking(False)
            except BaseException:
                sock.close()
                raise
            self._listen_sock = sock
            self._accept_task = asyncio.create_task(self._accept_loop())
            return

        assert self._tcp_host is not None
        infos = socket.getaddrinfo(
            self._tcp_host,
            self._tcp_port,
            type=socket.SOCK_STREAM,
            flags=socket.AI_PASSIVE,
        )
        sock: socket.socket | None = None
        last_err: OSError | None = None
        for family, socktype, proto, _, sockaddr in infos:
            candidate = socket.socket(family, socktype, proto)
            try:
                candidate.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                SocketStreamIO.tune_socket(candidate)
                candidate.bind(sockaddr)
                candidate.listen(128)
                candidate.setblocking(False)
                sock = candidate
                break
            except OSError as exc:
                candidate.close()
                last_err = exc
        if sock is None:
            raise OSError(
                f"Failed to bind BinaryStreamServer on {self._tcp_host}:{self._tcp_port}: {last_err}"
            )
        self._listen_sock = sock
        self._bound_port = int(sock.getsockname()[1])
        self._accept_task = asyncio.create_task(self._accept_loop())

    async def _accept_loop(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._listen_sock is not None
        listen_sock = self._listen_sock
        while True:
            try:
                conn, _ = await loop.sock_accept(listen_sock)
            except (asyncio.CancelledError, OSError):
                break
            conn.setblocking(True)
            SocketStreamIO.tune_socket(conn)
            thread = threading.Thread(
                target=self._client_reader_thread,
                args=(conn, loop),
                name="rlinf-stream-srv",
                daemon=True,
            )
            with self._conn_lock:
                self._active_conns.add(conn)
                self._reader_threads.add(thread)
            thread.start()

    async def stop(self) -> None:
        """Stop accepting connections, drain handlers, and remove UDS socket."""
        self._stopping = True
        if self._accept_task is not None:
            self._accept_task.cancel()
        if self._listen_sock is not None:
            listen_sock = self._listen_sock
            self._listen_sock = None
            with contextlib.suppress(OSError):
                listen_sock.close()
        if self._accept_task is not None:
            with contextlib.suppress(asyncio.CancelledError, OSError):
                await self._accept_task
            self._accept_task = None

        with self._conn_lock:
            conns = list(self._active_conns)
        for conn in conns:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)

        for task in list(self._active_tasks):
            task.cancel()
        if self._active_tasks:
            await asyncio.gather(*self._active_tasks, return_exceptions=True)
        self._active_tasks.clear()

        with self._conn_lock:
            threads = list(self._reader_threads)
        for thread in threads:
            thread.join(timeout=2.0)
        with self._conn_lock:
            self._reader_threads.clear()
            self._active_conns.clear()

        self._bound_port = None
        if self._uds_path is not None and self._uds_path.exists():
            with contextlib.suppress(OSError):
                os.unlink(self._uds_path)

    def _client_reader_thread(
        self,
        conn: socket.socket,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        write_lock = threading.Lock()
        shm_lock = threading.Lock()
        conn_closed = False
        sock_closed = False
        outstanding_shm: dict[tuple[int, int], SHMTensorRef] = {}
        attached_client_shm: dict[str, SHMBufferPool] = {}
        allow_shm = self._uds_path is not None
        hdr_buf = bytearray(SocketStreamIO.HEADER_STRUCT.size)
        hdr_mv = memoryview(hdr_buf)

        def _release_acks(acks: list[tuple[int, int]]) -> None:
            if self._shm_pool is None:
                return
            with shm_lock:
                for key in acks:
                    ref = outstanding_shm.pop(key, None)
                    if ref is not None:
                        with contextlib.suppress(KeyError, RuntimeError):
                            self._shm_pool.release(ref)

        def _send_error_blocking(req_id: int, message: str) -> None:
            err_bytes = message.encode("utf-8", errors="replace")
            if len(err_bytes) > SocketStreamIO.MAX_FRAME_BYTES:
                err_bytes = err_bytes[: SocketStreamIO.MAX_FRAME_BYTES]
            hdr = SocketStreamIO.HEADER_STRUCT.pack(
                len(err_bytes), req_id, SocketStreamIO.FLAG_ERROR, 0
            )
            with contextlib.suppress(OSError, ConnectionError):
                with write_lock:
                    if sock_closed:
                        return
                    SocketStreamIO.send_chunks(conn, [hdr, err_bytes])

        async def _dispatch_request(
            req_id: int,
            handler: StreamHandler,
            payload: Any,
        ) -> None:
            try:
                result = await handler(payload)
            except Exception as exc:
                _send_error_blocking(req_id, str(exc))
                return

            with self._codec.encode_frame(
                result,
                ring=self._send_ring,
                coalesce_threshold=self._coalesce_threshold_bytes,
                shm_pool=self._shm_pool,
                shm_threshold_bytes=self._shm_threshold_bytes,
            ) as frame:
                if frame.total_bytes > SocketStreamIO.MAX_FRAME_BYTES:
                    if frame.shm_refs and self._shm_pool is not None:
                        for ref in frame.shm_refs:
                            with contextlib.suppress(KeyError, RuntimeError):
                                self._shm_pool.release(ref)
                    _send_error_blocking(
                        req_id,
                        f"Reply frame exceeds max size ({frame.total_bytes} > {SocketStreamIO.MAX_FRAME_BYTES}).",
                    )
                    return

                registered_keys: list[tuple[int, int]] = []
                if frame.shm_refs and self._shm_pool is not None:
                    with shm_lock:
                        if conn_closed:
                            for ref in frame.shm_refs:
                                with contextlib.suppress(KeyError, RuntimeError):
                                    self._shm_pool.release(ref)
                            return
                        for ref in frame.shm_refs:
                            if ref.nbytes > 0:
                                key = (ref.offset, ref.nbytes)
                                outstanding_shm[key] = ref
                                registered_keys.append(key)

                reply_flags = (
                    SocketStreamIO.FLAG_GPU_HINT if frame.has_accelerator_tensor else 0
                )
                hdr = SocketStreamIO.HEADER_STRUCT.pack(
                    frame.total_bytes, req_id, reply_flags, 0
                )
                out_chunks: list[bytes | memoryview] = (
                    [hdr, frame.body]
                    if frame.is_contiguous and frame.body is not None
                    else [hdr, *frame.chunks]
                )

                def _do_send() -> None:
                    with write_lock:
                        if sock_closed:
                            raise ConnectionError(
                                "BinaryStreamServer connection closed."
                            )
                        SocketStreamIO.send_chunks(conn, out_chunks)

                try:
                    if frame.total_bytes <= SocketStreamIO.INLINE_SEND_THRESHOLD_BYTES:
                        _do_send()
                    else:
                        await asyncio.to_thread(_do_send)
                except (OSError, ConnectionError):
                    if registered_keys:
                        _release_acks(registered_keys)
                except BaseException:
                    if registered_keys:
                        _release_acks(registered_keys)
                    raise

        def _schedule(req_id: int, handler: StreamHandler, payload: Any) -> None:
            if self._stopping or loop.is_closed():
                return
            task = loop.create_task(_dispatch_request(req_id, handler, payload))
            self._active_tasks.add(task)
            task.add_done_callback(self._active_tasks.discard)

        try:
            while not self._stopping:
                try:
                    SocketStreamIO.recv_exact_into(conn, hdr_mv)
                except (EOFError, ConnectionError, OSError):
                    break
                body_len, req_id, flags, path_len = (
                    SocketStreamIO.HEADER_STRUCT.unpack_from(hdr_mv, 0)
                )
                if body_len > SocketStreamIO.MAX_FRAME_BYTES:
                    _send_error_blocking(req_id, f"Frame exceeds max size: {body_len}")
                    break
                raw_buf, view = SocketStreamIO.alloc_recv_buffer(
                    body_len, self._recv_pool
                )
                if body_len > 0:
                    try:
                        SocketStreamIO.recv_exact_into(conn, view)
                    except (EOFError, ConnectionError, OSError):
                        break

                pos = 0
                if flags & SocketStreamIO.FLAG_SHM_ACKS:
                    try:
                        acks, consumed = SocketStreamIO.unpack_shm_acks(view)
                    except Exception as exc:
                        _send_error_blocking(req_id, str(exc))
                        continue
                    _release_acks(acks)
                    pos += consumed
                if path_len == 0:
                    continue
                if pos + path_len > body_len:
                    _send_error_blocking(req_id, "Corrupt stream request path length.")
                    continue
                try:
                    path = bytes(view[pos : pos + path_len]).decode("utf-8")
                except UnicodeDecodeError as exc:
                    _send_error_blocking(req_id, f"Invalid UTF-8 route path: {exc}")
                    continue
                pos += path_len

                handler = self._routes.get(path)
                if handler is None:
                    _send_error_blocking(
                        req_id, f"Unknown binary stream route {path!r}."
                    )
                    continue

                try:
                    payload = self._codec.decode(
                        SocketStreamIO.slice_body(raw_buf, view, pos),
                        allow_shm=allow_shm,
                        shm_pools=attached_client_shm if allow_shm else None,
                        shm_copy=True,
                    )
                except Exception as exc:
                    _send_error_blocking(req_id, str(exc))
                    continue

                if loop.is_closed():
                    break
                raw_buf = None
                view = None
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_schedule, req_id, handler, payload)
                payload = None
        finally:
            with shm_lock:
                conn_closed = True
                if self._shm_pool is not None:
                    for ref in list(outstanding_shm.values()):
                        with contextlib.suppress(KeyError, RuntimeError):
                            self._shm_pool.release(ref)
                    outstanding_shm.clear()
            for pool in attached_client_shm.values():
                with contextlib.suppress(Exception):
                    pool.close()
            attached_client_shm.clear()
            with self._conn_lock:
                self._active_conns.discard(conn)
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            with write_lock:
                sock_closed = True
                with contextlib.suppress(OSError):
                    conn.close()
            with self._conn_lock:
                self._reader_threads.discard(threading.current_thread())


class BinaryStreamClient:
    """Multiplexed persistent binary frame RPC client over UDS or TCP."""

    def __init__(
        self,
        *,
        codec: BinaryFrameCodec | None = None,
        uds_path: str | Path | None = None,
        tcp_host: str | None = None,
        tcp_port: int | None = None,
        staging_ring_bytes: int = 4 * 1024 * 1024,
        coalesce_threshold_bytes: int = 256 * 1024,
        shm_copy: bool = True,
        recv_pool_bytes: int = SocketStreamIO.DEFAULT_RECV_POOL_BYTES,
    ) -> None:
        """Initialize a persistent binary stream client without connecting yet.

        Args:
            codec: Binary frame codec used for encoding and decoding frames.
            uds_path: Same-host Unix Domain Socket path.
            tcp_host: Remote TCP host address.
            tcp_port: Remote TCP port.
            staging_ring_bytes: Capacity of the reusable send ring buffer.
            coalesce_threshold_bytes: Maximum frame size coalesced into one write.
            shm_copy: Whether to clone SHM-decoded tensors immediately so SHM
                slots can be reclaimed safely across multi-step rollout buffers.
            recv_pool_bytes: Memory budget for the reusable receive buffer pool.

        Raises:
            ValueError: If target endpoint arguments are invalid.
        """
        if uds_path is None and (tcp_host is None or tcp_port is None):
            raise ValueError("Provide either 'uds_path' or ('tcp_host', 'tcp_port').")
        self._codec = codec or BinaryFrameCodec()
        self._uds_path = Path(uds_path) if uds_path is not None else None
        self._tcp_host = tcp_host
        self._tcp_port = tcp_port
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._shm_copy = shm_copy
        self._recv_pool = TensorBufferPool(
            TensorBufferPoolConfig(max_bytes=recv_pool_bytes)
        )
        self._sock: socket.socket | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._reader_thread: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._connect_lock = asyncio.Lock()
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_req_id = 1
        self._shm_pools: dict[str, SHMBufferPool] = {}
        self._pending_shm_acks: list[tuple[int, int]] = []
        self._peer_has_gpu_responses = False
        self._closed = False

    @property
    def is_uds(self) -> bool:
        """Return ``True`` when connected over a local Unix Domain Socket."""
        return self._uds_path is not None

    @property
    def peer_has_gpu_responses(self) -> bool:
        """Return ``True`` once the server advertises GPU tensors in replies."""
        return self._peer_has_gpu_responses

    async def connect(self, *, timeout_s: float = 5.0) -> None:
        """Open the persistent UDS or TCP connection and start reader thread."""
        if self._sock is not None and self._sock.fileno() >= 0:
            return
        async with self._connect_lock:
            if self._sock is not None and self._sock.fileno() >= 0:
                return
            self._closed = False
            loop = asyncio.get_running_loop()
            self._loop = loop
            if self._uds_path is not None:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.setblocking(False)
                SocketStreamIO.tune_socket(sock)
                try:
                    await asyncio.wait_for(
                        loop.sock_connect(sock, str(self._uds_path)),
                        timeout=timeout_s,
                    )
                except BaseException:
                    sock.close()
                    raise
            else:
                assert self._tcp_host is not None and self._tcp_port is not None
                infos = await loop.getaddrinfo(
                    self._tcp_host, self._tcp_port, type=socket.SOCK_STREAM
                )
                sock = None
                last_err: BaseException | None = None
                for family, socktype, proto, _, sockaddr in infos:
                    candidate = socket.socket(family, socktype, proto)
                    candidate.setblocking(False)
                    SocketStreamIO.tune_socket(candidate)
                    try:
                        await asyncio.wait_for(
                            loop.sock_connect(candidate, sockaddr),
                            timeout=timeout_s,
                        )
                        sock = candidate
                        break
                    except BaseException as exc:
                        candidate.close()
                        last_err = exc
                        if isinstance(exc, asyncio.CancelledError):
                            raise
                if sock is None:
                    raise OSError(
                        f"Failed to connect BinaryStreamClient to "
                        f"{self._tcp_host}:{self._tcp_port}: {last_err}"
                    )
            sock.setblocking(True)
            with self._state_lock:
                self._sock = sock
            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                args=(sock, loop),
                name="rlinf-stream-cli",
                daemon=True,
            )
            self._reader_thread.start()

    def _resolve_future(
        self,
        loop: asyncio.AbstractEventLoop,
        fut: asyncio.Future[Any],
        *,
        value: Any = None,
        exc: BaseException | None = None,
    ) -> None:
        if loop.is_closed():
            return

        def _finish() -> None:
            if fut.done():
                return
            if exc is not None:
                fut.set_exception(exc)
            else:
                fut.set_result(value)

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_finish)

    def _reader_loop(
        self,
        sock: socket.socket,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        hdr_buf = bytearray(SocketStreamIO.HEADER_STRUCT.size)
        hdr_mv = memoryview(hdr_buf)
        allow_shm = self.is_uds
        exit_err: Exception | None = None
        try:
            while not self._closed:
                SocketStreamIO.recv_exact_into(sock, hdr_mv)
                body_len, req_id, flags, _ = SocketStreamIO.HEADER_STRUCT.unpack_from(
                    hdr_mv, 0
                )
                if body_len > SocketStreamIO.MAX_FRAME_BYTES:
                    raise ValueError(f"Reply frame exceeds max size: {body_len}")
                raw_buf, view = SocketStreamIO.alloc_recv_buffer(
                    body_len, self._recv_pool
                )
                if body_len > 0:
                    SocketStreamIO.recv_exact_into(sock, view)
                with self._state_lock:
                    fut = self._pending.pop(req_id, None)
                if fut is None or fut.done():
                    if (
                        allow_shm
                        and not (flags & SocketStreamIO.FLAG_ERROR)
                        and body_len > 0
                    ):
                        discarded_refs: list[SHMTensorRef] = []
                        with contextlib.suppress(Exception):
                            self._codec.decode(
                                raw_buf,
                                allow_shm=True,
                                shm_pools=self._shm_pools,
                                shm_copy=False,
                                shm_refs_out=discarded_refs,
                            )
                        if discarded_refs:
                            with self._state_lock:
                                for ref in discarded_refs:
                                    if ref.nbytes > 0:
                                        self._pending_shm_acks.append(
                                            (ref.offset, ref.nbytes)
                                        )
                    raw_buf = None
                    view = None
                    continue
                if flags & SocketStreamIO.FLAG_ERROR:
                    msg = bytes(view).decode("utf-8", errors="replace")
                    self._resolve_future(loop, fut, exc=RuntimeError(msg))
                    raw_buf = None
                    view = None
                    continue
                if flags & SocketStreamIO.FLAG_GPU_HINT:
                    self._peer_has_gpu_responses = True
                try:
                    decoded_refs: list[SHMTensorRef] = []
                    value = self._codec.decode(
                        raw_buf,
                        allow_shm=allow_shm,
                        shm_pools=self._shm_pools if allow_shm else None,
                        shm_copy=self._shm_copy,
                        shm_refs_out=decoded_refs,
                    )
                    if self._shm_copy and decoded_refs:
                        with self._state_lock:
                            for ref in decoded_refs:
                                if ref.nbytes > 0:
                                    self._pending_shm_acks.append(
                                        (ref.offset, ref.nbytes)
                                    )
                    self._resolve_future(loop, fut, value=value)
                except Exception as exc:
                    self._resolve_future(loop, fut, exc=exc)
                finally:
                    raw_buf = None
                    view = None
                    value = None
                    fut = None
        except Exception as exc:
            exit_err = exc
        finally:
            err = ConnectionError(
                f"BinaryStreamClient connection closed: {exit_err or 'EOF'}"
            )
            with self._state_lock:
                if self._sock is sock:
                    self._sock = None
                pending = list(self._pending.values())
                self._pending.clear()
            with contextlib.suppress(OSError):
                sock.close()
            for fut in pending:
                self._resolve_future(loop, fut, exc=err)

    async def call(
        self,
        path: str,
        payload: Any,
        *,
        timeout_s: float | None = 60.0,
    ) -> Any:
        """Send an RPC binary frame on ``path`` and await the decoded reply.

        Args:
            path: Route path such as ``"/chunk_step"``.
            payload: Structured payload containing tensors, arrays, or primitives.
            timeout_s: Optional per-call timeout in seconds.

        Returns:
            Decoded response payload from the server.
        """
        path_bytes = path.encode("utf-8")
        if len(path_bytes) > 0xFFFF:
            raise ValueError(
                f"Binary stream route path too long ({len(path_bytes)} > 65535 bytes)."
            )
        await self.connect()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        with self._state_lock:
            sock = self._sock
            if sock is None or sock.fileno() < 0 or self._closed:
                raise ConnectionError("BinaryStreamClient connection is closed.")
            req_id = self._next_req_id
            self._next_req_id = (self._next_req_id + 1) & 0xFFFFFFFF or 1
            self._pending[req_id] = fut

        acks: list[tuple[int, int]] = []
        send_started = False
        try:
            with self._codec.encode_frame(
                payload,
                ring=self._send_ring,
                coalesce_threshold=self._coalesce_threshold_bytes,
            ) as frame:
                with self._state_lock:
                    acks = self._pending_shm_acks
                    self._pending_shm_acks = []
                ack_bytes = SocketStreamIO.pack_shm_acks(acks)
                flags = SocketStreamIO.FLAG_SHM_ACKS if ack_bytes else 0
                total_body = len(ack_bytes) + len(path_bytes) + frame.total_bytes
                if total_body > SocketStreamIO.MAX_FRAME_BYTES:
                    if acks:
                        with self._state_lock:
                            self._pending_shm_acks = acks + self._pending_shm_acks
                        acks = []
                    raise ValueError(
                        f"Request frame exceeds max size ({total_body} > {SocketStreamIO.MAX_FRAME_BYTES})."
                    )
                hdr = SocketStreamIO.HEADER_STRUCT.pack(
                    total_body, req_id, flags, len(path_bytes)
                )
                out_chunks: list[bytes | memoryview] = [hdr]
                if ack_bytes:
                    out_chunks.append(ack_bytes)
                out_chunks.append(path_bytes)
                if frame.is_contiguous and frame.body is not None:
                    out_chunks.append(frame.body)
                else:
                    out_chunks.extend(frame.chunks)

                def _do_send() -> None:
                    nonlocal send_started
                    with self._write_lock:
                        send_started = True
                        SocketStreamIO.send_chunks(sock, out_chunks)

                if total_body <= SocketStreamIO.INLINE_SEND_THRESHOLD_BYTES:
                    _do_send()
                else:
                    await asyncio.to_thread(_do_send)
            if timeout_s is not None:
                return await asyncio.wait_for(fut, timeout=timeout_s)
            return await fut
        except BaseException:
            with self._state_lock:
                self._pending.pop(req_id, None)
                if acks and not send_started:
                    self._pending_shm_acks = acks + self._pending_shm_acks
            raise

    async def aclose(self) -> None:
        """Flush pending SHM acknowledgements and close the stream idempotently."""
        with self._state_lock:
            self._closed = True
            acks = self._pending_shm_acks
            self._pending_shm_acks = []
            sock = self._sock
            self._sock = None
        if sock is not None and sock.fileno() >= 0 and acks:
            with contextlib.suppress(Exception):
                ack_bytes = SocketStreamIO.pack_shm_acks(acks)
                hdr = SocketStreamIO.HEADER_STRUCT.pack(
                    len(ack_bytes), 0, SocketStreamIO.FLAG_SHM_ACKS, 0
                )
                with self._write_lock:
                    SocketStreamIO.send_chunks(sock, [hdr, ack_bytes])

        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2.0)
            self._reader_thread = None

        if sock is not None:
            with self._write_lock:
                with contextlib.suppress(OSError):
                    sock.close()

        for pool in self._shm_pools.values():
            with contextlib.suppress(Exception):
                pool.close()
        self._shm_pools.clear()
        with self._state_lock:
            self._pending_shm_acks.clear()

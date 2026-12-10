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

"""High-speed persistent binary stream transport over UDS+SHM and TCP.

Provides one shared length-prefixed multiplexed binary RPC protocol over both
same-host Unix Domain Sockets (with optional zero-copy :class:`SHMBufferPool`
tensor offload and piggybacked slot reclamation) and cross-host ``TCP_NODELAY``
sockets, eliminating per-step HTTP header parsing and WebSocket masking.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import struct
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .codec import BinaryFrameCodec
from .ring import StagingRingBuffer
from .shm import SHMBufferPool, SHMTensorRef

_STREAM_HDR = struct.Struct("<IIBH")  # body_len, req_id, flags, path_len
_ACK_COUNT_STRUCT = struct.Struct("<H")
_ACK_ENTRY_STRUCT = struct.Struct("<II")  # offset, nbytes

_FLAG_ERROR = 0x01
_FLAG_SHM_ACKS = 0x02

_MAX_STREAM_FRAME_BYTES = 256 * 1024 * 1024

StreamHandler = Callable[[Any], Awaitable[Any]]


def get_host_id() -> str:
    """Return a stable host identifier shared by processes on the same machine."""
    for candidate in ("/etc/machine-id", "/proc/sys/kernel/random/boot_id"):
        p = Path(candidate)
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text
    return socket.gethostname()


def _pack_shm_acks(acks: list[tuple[int, int]]) -> bytes:
    if not acks:
        return b""
    out = bytearray(_ACK_COUNT_STRUCT.size + len(acks) * _ACK_ENTRY_STRUCT.size)
    _ACK_COUNT_STRUCT.pack_into(out, 0, len(acks))
    pos = _ACK_COUNT_STRUCT.size
    for offset, nbytes in acks:
        _ACK_ENTRY_STRUCT.pack_into(out, pos, offset, nbytes)
        pos += _ACK_ENTRY_STRUCT.size
    return bytes(out)


def _unpack_shm_acks(buf: memoryview) -> tuple[list[tuple[int, int]], int]:
    if len(buf) < _ACK_COUNT_STRUCT.size:
        raise ValueError("Truncated SHM ack header in binary stream frame.")
    (count,) = _ACK_COUNT_STRUCT.unpack_from(buf, 0)
    needed = _ACK_COUNT_STRUCT.size + count * _ACK_ENTRY_STRUCT.size
    if len(buf) < needed:
        raise ValueError("Truncated SHM ack entries in binary stream frame.")
    acks: list[tuple[int, int]] = []
    pos = _ACK_COUNT_STRUCT.size
    for _ in range(count):
        offset, nbytes = _ACK_ENTRY_STRUCT.unpack_from(buf, pos)
        acks.append((offset, nbytes))
        pos += _ACK_ENTRY_STRUCT.size
    return acks, pos


def _enable_tcp_nodelay(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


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
        self._server: asyncio.AbstractServer | None = None
        self._bound_port: int | None = None
        self._active_tasks: set[asyncio.Task[None]] = set()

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
        if self._server is not None:
            return
        if self._uds_path is not None:
            self._uds_path.parent.mkdir(parents=True, exist_ok=True)
            if self._uds_path.exists():
                self._uds_path.unlink()
            self._server = await asyncio.start_unix_server(
                self._handle_client, path=str(self._uds_path)
            )
            return

        assert self._tcp_host is not None
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self._tcp_host,
            port=self._tcp_port,
        )
        sockets = self._server.sockets
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])

    async def stop(self) -> None:
        """Stop accepting connections, drain handlers, and remove UDS socket."""
        if self._server is not None:
            server = self._server
            self._server = None
            server.close()
            for task in list(self._active_tasks):
                task.cancel()
            if self._active_tasks:
                await asyncio.gather(*self._active_tasks, return_exceptions=True)
            self._active_tasks.clear()
            await server.wait_closed()
        self._bound_port = None
        if self._uds_path is not None and self._uds_path.exists():
            with contextlib.suppress(OSError):
                os.unlink(self._uds_path)

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        _enable_tcp_nodelay(writer)
        task = asyncio.current_task()
        if task is not None:
            self._active_tasks.add(task)
        write_lock = asyncio.Lock()
        outstanding_shm: dict[tuple[int, int], SHMTensorRef] = {}
        attached_client_shm: dict[str, SHMBufferPool] = {}

        def _release_acks(acks: list[tuple[int, int]]) -> None:
            if self._shm_pool is None:
                return
            for key in acks:
                ref = outstanding_shm.pop(key, None)
                if ref is not None:
                    with contextlib.suppress(KeyError, RuntimeError):
                        self._shm_pool.release(ref)

        async def _send_error(req_id: int, message: str) -> None:
            err_bytes = message.encode("utf-8", errors="replace")
            hdr = _STREAM_HDR.pack(len(err_bytes), req_id, _FLAG_ERROR, 0)
            async with write_lock:
                writer.write(hdr)
                writer.write(err_bytes)
                await writer.drain()

        try:
            while True:
                try:
                    raw_hdr = await reader.readexactly(_STREAM_HDR.size)
                except (asyncio.IncompleteReadError, ConnectionError, EOFError):
                    break
                body_len, req_id, flags, path_len = _STREAM_HDR.unpack(raw_hdr)
                if body_len > _MAX_STREAM_FRAME_BYTES:
                    await _send_error(req_id, f"Frame exceeds max size: {body_len}")
                    break
                try:
                    raw_body = bytearray(await reader.readexactly(body_len))
                except (asyncio.IncompleteReadError, ConnectionError, EOFError):
                    break

                view = memoryview(raw_body)
                pos = 0
                if flags & _FLAG_SHM_ACKS:
                    acks, consumed = _unpack_shm_acks(view)
                    _release_acks(acks)
                    pos += consumed
                if path_len == 0:
                    # Pure SHM-release flush packet (no RPC dispatch).
                    continue
                if pos + path_len > body_len:
                    await _send_error(req_id, "Corrupt stream request path length.")
                    continue
                path = bytes(view[pos : pos + path_len]).decode("utf-8")
                pos += path_len

                handler = self._routes.get(path)
                if handler is None:
                    await _send_error(req_id, f"Unknown binary stream route {path!r}.")
                    continue

                try:
                    payload = self._codec.decode(
                        raw_body[pos:] if pos > 0 else raw_body,
                        shm_pools=attached_client_shm,
                        shm_copy=True,
                    )
                    result = await handler(payload)
                except Exception as exc:
                    await _send_error(req_id, str(exc))
                    continue

                with self._codec.encode_frame(
                    result,
                    ring=self._send_ring,
                    coalesce_threshold=self._coalesce_threshold_bytes,
                    shm_pool=self._shm_pool,
                    shm_threshold_bytes=self._shm_threshold_bytes,
                ) as frame:
                    for ref in frame.shm_refs:
                        if ref.nbytes > 0:
                            outstanding_shm[(ref.offset, ref.nbytes)] = ref
                    hdr = _STREAM_HDR.pack(frame.total_bytes, req_id, 0, 0)
                    async with write_lock:
                        writer.write(hdr)
                        if frame.is_contiguous:
                            writer.write(frame.body)
                        else:
                            for chunk in frame.chunks:
                                writer.write(chunk)
                        await writer.drain()
        finally:
            if self._shm_pool is not None:
                for ref in list(outstanding_shm.values()):
                    with contextlib.suppress(KeyError, RuntimeError):
                        self._shm_pool.release(ref)
            outstanding_shm.clear()
            for pool in attached_client_shm.values():
                with contextlib.suppress(Exception):
                    pool.close()
            attached_client_shm.clear()
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            if task is not None:
                self._active_tasks.discard(task)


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
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._connect_lock = asyncio.Lock()
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_req_id = 1
        self._shm_pools: dict[str, SHMBufferPool] = {}
        self._pending_shm_acks: list[tuple[int, int]] = []

    @property
    def is_uds(self) -> bool:
        """Return ``True`` when connected over a local Unix Domain Socket."""
        return self._uds_path is not None

    async def connect(self, *, timeout_s: float = 5.0) -> None:
        """Open the persistent UDS or TCP connection and start reader loop."""
        if self._writer is not None and not self._writer.is_closing():
            return
        async with self._connect_lock:
            if self._writer is not None and not self._writer.is_closing():
                return
            if self._uds_path is not None:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_unix_connection(str(self._uds_path)),
                    timeout=timeout_s,
                )
            else:
                assert self._tcp_host is not None and self._tcp_port is not None
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(self._tcp_host, self._tcp_port),
                    timeout=timeout_s,
                )
                _enable_tcp_nodelay(writer)
            self._reader = reader
            self._writer = writer
            self._reader_task = asyncio.create_task(self._reader_loop())

    async def _reader_loop(self) -> None:
        assert self._reader is not None
        try:
            while True:
                raw_hdr = await self._reader.readexactly(_STREAM_HDR.size)
                body_len, req_id, flags, _ = _STREAM_HDR.unpack(raw_hdr)
                raw_body = bytearray(await self._reader.readexactly(body_len))
                fut = self._pending.pop(req_id, None)
                if fut is None or fut.done():
                    continue
                if flags & _FLAG_ERROR:
                    msg = raw_body.decode("utf-8", errors="replace")
                    fut.set_exception(RuntimeError(msg))
                    continue
                try:
                    decoded_refs: list[SHMTensorRef] = []
                    value = self._codec.decode(
                        raw_body,
                        shm_pools=self._shm_pools,
                        shm_copy=self._shm_copy,
                        shm_refs_out=decoded_refs,
                    )
                    if self._shm_copy:
                        for ref in decoded_refs:
                            if ref.nbytes > 0:
                                self._pending_shm_acks.append((ref.offset, ref.nbytes))
                    fut.set_result(value)
                except Exception as exc:
                    fut.set_exception(exc)
        except Exception as exc:
            err = ConnectionError(f"BinaryStreamClient connection closed: {exc}")
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(err)
            self._pending.clear()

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
        await self.connect()
        assert self._writer is not None
        req_id = self._next_req_id
        self._next_req_id = (self._next_req_id + 1) & 0xFFFFFFFF or 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut

        path_bytes = path.encode("utf-8")
        try:
            with self._codec.encode_frame(
                payload,
                ring=self._send_ring,
                coalesce_threshold=self._coalesce_threshold_bytes,
            ) as frame:
                async with self._write_lock:
                    acks = self._pending_shm_acks
                    self._pending_shm_acks = []
                    ack_bytes = _pack_shm_acks(acks)
                    flags = _FLAG_SHM_ACKS if ack_bytes else 0
                    total_body = len(ack_bytes) + len(path_bytes) + frame.total_bytes
                    hdr = _STREAM_HDR.pack(total_body, req_id, flags, len(path_bytes))
                    self._writer.write(hdr)
                    if ack_bytes:
                        self._writer.write(ack_bytes)
                    self._writer.write(path_bytes)
                    if frame.is_contiguous:
                        self._writer.write(frame.body)
                    else:
                        for chunk in frame.chunks:
                            self._writer.write(chunk)
                    await self._writer.drain()
            if timeout_s is not None:
                return await asyncio.wait_for(fut, timeout=timeout_s)
            return await fut
        except BaseException:
            self._pending.pop(req_id, None)
            raise

    async def aclose(self) -> None:
        """Flush pending SHM acknowledgements and close the stream idempotently."""
        if (
            self._writer is not None
            and not self._writer.is_closing()
            and self._pending_shm_acks
        ):
            with contextlib.suppress(Exception):
                async with self._write_lock:
                    acks = self._pending_shm_acks
                    self._pending_shm_acks = []
                    ack_bytes = _pack_shm_acks(acks)
                    hdr = _STREAM_HDR.pack(len(ack_bytes), 0, _FLAG_SHM_ACKS, 0)
                    self._writer.write(hdr)
                    self._writer.write(ack_bytes)
                    await self._writer.drain()

        if self._reader_task is not None:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
            self._reader_task = None

        if self._writer is not None:
            self._writer.close()
            with contextlib.suppress(Exception):
                await self._writer.wait_closed()
            self._writer = None
        self._reader = None

        for pool in self._shm_pools.values():
            with contextlib.suppress(Exception):
                pool.close()
        self._shm_pools.clear()
        self._pending_shm_acks.clear()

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

"""Shared HTTP and WebSocket binary-frame transport for RLinf services.

Provides a lightweight, Ray-independent client and server built on ``aiohttp``
with pooled Keep-Alive connections, intra-cluster proxy bypass, gather-write
binary frames via :class:`BinaryFrameCodec`, and optional same-port WebSocket
binary streaming.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import tempfile
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal
from urllib.parse import urlparse

import aiohttp
import numpy as np
import torch
from aiohttp import web

from .codec import BinaryFrameCodec
from .direct import DirectTensorBackend, DirectTensorChannel
from .ring import StagingRingBuffer
from .shm import SHMBufferPool
from .stream import BinaryStreamClient, BinaryStreamServer, SocketStreamIO

TransportMode = Literal[
    "auto",
    "ipc",
    "ccl",
    "shm",
    "tcp-stream",
    "ws-stream",
    "http-frame",
    "http-json",
]


@dataclass(frozen=True)
class _BinaryStreamRequest:
    """Minimal request view passed to frame handlers dispatched over binary streams."""

    content_type: str = BinaryFrameCodec.CONTENT_TYPE


JsonHandler = Callable[[web.Request], Awaitable[Any]]
FrameHandler = Callable[[Any, web.Request], Awaitable[Any]]
WebSocketHandler = Callable[["BinaryWebSocket", web.Request], Awaitable[None]]


class TransportError(RuntimeError):
    """Error raised when an HTTP transport request fails with status >= 400."""

    def __init__(self, status: int, message: str, body: str = "") -> None:
        """Create a transport error with HTTP status details.

        Args:
            status: HTTP status code returned by the peer.
            message: Human-readable error summary.
            body: Optional raw response body snippet.
        """
        super().__init__(message)
        self.status = status
        self.body = body


class BinaryWebSocket:
    """Thin binary-frame wrapper around an aiohttp client or server WebSocket."""

    def __init__(
        self,
        ws: web.WebSocketResponse | aiohttp.ClientWebSocketResponse,
        codec: BinaryFrameCodec,
        *,
        send_ring: StagingRingBuffer | None = None,
    ) -> None:
        """Wrap an open aiohttp WebSocket with a :class:`BinaryFrameCodec`.

        Args:
            ws: Active aiohttp server or client WebSocket.
            codec: Frame codec used for binary encoding and decoding.
            send_ring: Optional staging ring buffer for zero-alloc small frames.
        """
        self._ws = ws
        self._codec = codec
        self._send_ring = send_ring

    async def send_frame(self, payload: Any) -> None:
        """Encode and send ``payload`` as a single WebSocket binary frame.

        Args:
            payload: Structured payload containing tensors, arrays, or primitives.
        """
        with self._codec.encode_frame(
            payload,
            ring=self._send_ring,
            coalesce_threshold=self._send_ring.capacity_bytes
            if self._send_ring is not None
            else 256 * 1024,
        ) as frame:
            if frame.is_contiguous:
                await self._ws.send_bytes(frame.body)
            else:
                await self._ws.send_bytes(b"".join(frame.chunks))

    async def recv_frame(self) -> Any:
        """Receive and decode the next WebSocket binary frame.

        Returns:
            Decoded payload from the peer.

        Raises:
            EOFError: If the WebSocket closed before a binary frame arrived.
            ValueError: If a non-binary WebSocket message was received.
        """
        msg = await self._ws.receive()
        if msg.type == aiohttp.WSMsgType.BINARY:
            return self._codec.decode(bytearray(msg.data))
        if msg.type in (
            aiohttp.WSMsgType.CLOSE,
            aiohttp.WSMsgType.CLOSING,
            aiohttp.WSMsgType.CLOSED,
        ):
            raise EOFError("WebSocket closed before receiving next binary frame.")
        if msg.type == aiohttp.WSMsgType.ERROR:
            raise RuntimeError(f"WebSocket transport error: {self._ws.exception()}")
        raise ValueError(
            f"Expected BINARY WebSocket frame, got message type {msg.type!r}."
        )

    async def close(self) -> None:
        """Close the underlying WebSocket connection."""
        await self._ws.close()


class HTTPTransportServer:
    """Async HTTP and WebSocket binary-frame server.

    Supports JSON control routes, gather-streamed binary frame routes for
    zero-pickle tensor exchange, and same-port WebSocket binary routes.
    """

    TRANSPORT_INFO_PATH: ClassVar[str] = "/__rlinf_transport__"
    WS_STREAM_PATH: ClassVar[str] = "/__rlinf_stream__"
    DIRECT_INIT_PATH: ClassVar[str] = "/__rlinf_transport__/direct_init"
    DIRECT_RPC_PATH: ClassVar[str] = "/__rlinf_transport__/direct_rpc"

    @classmethod
    def to_json_compatible(cls, obj: Any) -> Any:
        """Convert tensors, arrays, and raw bytes into plain JSON-serializable values."""
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (bytes, bytearray, memoryview)):
            return base64.b64encode(bytes(obj)).decode("ascii")
        if isinstance(obj, dict):
            return {str(k): cls.to_json_compatible(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [cls.to_json_compatible(v) for v in obj]
        return obj

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        codec: BinaryFrameCodec | None = None,
        client_max_size: int = 256 * 1024 * 1024,
        staging_ring_bytes: int = 4 * 1024 * 1024,
        coalesce_threshold_bytes: int = 256 * 1024,
        enable_uds_shm: bool = True,
        enable_tcp_stream: bool = True,
        shm_pool_bytes: int = 64 * 1024 * 1024,
        shm_threshold_bytes: int = 4096,
        direct_threshold_bytes: int = 64 * 1024,
        direct_device: torch.device | str | None = None,
    ) -> None:
        """Initialize the transport server without binding a socket yet.

        Args:
            host: Bind address.
            port: Bind port; ``0`` lets the OS choose an ephemeral port.
            codec: Binary frame codec shared by frame and WebSocket routes.
            client_max_size: Maximum HTTP request body size in bytes.
            staging_ring_bytes: Capacity of the reusable send ring buffer for
                coalescing small frames with zero per-frame allocations.
            coalesce_threshold_bytes: Frames up to this size are packed into
                one contiguous ring slice for single-write low latency; larger
                frames stream via zero-copy gather-write.
            enable_uds_shm: Start a companion same-host UDS + POSIX SHM binary
                stream server for automatic zero-copy same-host upgrades.
            enable_tcp_stream: Start a companion persistent ``TCP_NODELAY``
                binary stream server for automatic cross-host upgrades.
            shm_pool_bytes: Capacity of the companion POSIX SHM tensor pool.
            shm_threshold_bytes: Minimum tensor byte size offloaded into SHM.
            direct_threshold_bytes: Minimum accelerator tensor byte size
                offloaded onto a negotiated direct GPU channel.
            direct_device: Optional local accelerator device bound by this
                server for direct GPU channels (defaults to active device).
        """
        self._host = host
        self._port = port
        self._codec = codec or BinaryFrameCodec()
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._enable_uds_shm = enable_uds_shm
        self._enable_tcp_stream = enable_tcp_stream
        self._shm_pool_bytes = shm_pool_bytes
        self._shm_threshold_bytes = shm_threshold_bytes
        self._direct_threshold_bytes = direct_threshold_bytes
        self._direct_device = direct_device
        self._host_id = SocketStreamIO.get_host_id()
        self._frame_routes: dict[str, Callable[[Any], Awaitable[Any]]] = {}
        self._uds_server: BinaryStreamServer | None = None
        self._tcp_stream_server: BinaryStreamServer | None = None
        self._shm_pool: SHMBufferPool | None = None
        self._direct_channels: dict[str, DirectTensorChannel] = {}
        self._direct_channel_futures: dict[
            str, asyncio.Future[DirectTensorChannel]
        ] = {}
        self._direct_channel_locks: dict[str, asyncio.Lock] = {}
        self._direct_tasks: set[asyncio.Task[Any]] = set()
        self._direct_close_tasks: set[asyncio.Task[Any]] = set()
        self._direct_send_tasks: set[asyncio.Task[Any]] = set()
        self._app = web.Application(client_max_size=client_max_size)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._bound_port: int | None = None
        self._register_builtin_transport_routes()

    def _resolve_server_direct_device(
        self, explicit_device: torch.device | str | None = None
    ) -> torch.device | None:
        if explicit_device is not None:
            return torch.device(explicit_device)
        if self._direct_device is not None:
            return torch.device(self._direct_device)
        dev_type = DirectTensorBackend.current_device_type()
        if dev_type is None:
            return None
        if dev_type == "cuda" and torch.cuda.is_initialized():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device(f"{dev_type}:0")

    def transport_capabilities(self) -> dict[str, Any]:
        """Return advertised fast data-plane capabilities for peer negotiation."""
        direct_info = {
            name: {
                "available": info.available,
                "supports_gpu": info.supports_gpu,
                "reason": info.reason,
            }
            for name, info in DirectTensorBackend.probe_all().items()
        }
        return {
            "protocol": "RLF1",
            "host_id": self._host_id,
            "pid": os.getpid(),
            "uds_path": (
                str(self._uds_server.uds_path)
                if self._uds_server is not None
                and self._uds_server.uds_path is not None
                else None
            ),
            "shm_pool_name": self._shm_pool.name
            if self._shm_pool is not None
            else None,
            "tcp_port": (
                self._tcp_stream_server.port
                if self._tcp_stream_server is not None
                else None
            ),
            "ws_stream_path": self.WS_STREAM_PATH,
            "direct_init_path": self.DIRECT_INIT_PATH,
            "direct_rpc_path": self.DIRECT_RPC_PATH,
            "direct_backends": direct_info,
        }

    def _register_builtin_transport_routes(self) -> None:
        async def _transport_info(request: web.Request) -> dict[str, Any]:
            del request
            return self.transport_capabilities()

        async def _ws_rpc(ws: BinaryWebSocket, request: web.Request) -> None:
            del request
            while True:
                try:
                    msg = await ws.recv_frame()
                except EOFError:
                    break
                req_id = msg.get("id")
                path = str(msg.get("path", ""))
                handler = self._frame_routes.get(path)
                if handler is None:
                    await ws.send_frame(
                        {"id": req_id, "error": f"Unknown route {path!r}."}
                    )
                    continue
                try:
                    result = await handler(msg.get("payload"))
                    await ws.send_frame({"id": req_id, "result": result})
                except Exception as exc:
                    await ws.send_frame({"id": req_id, "error": str(exc)})

        async def _direct_init(request: web.Request) -> dict[str, Any]:
            body = await request.json()
            requested_backend = str(body.get("backend", "auto"))
            server_device = self._resolve_server_direct_device(
                body.get("server_device")
            )
            if requested_backend == "auto":
                if server_device is None:
                    return {"available": False, "reason": "server has no accelerator"}
                client_host_id = body.get("client_host_id")
                client_pid = body.get("client_pid")
                client_uuid = body.get("client_device_uuid")
                client_backends = body.get("client_backends")
                same_host = bool(client_host_id and client_host_id == self._host_id)
                same_pid = same_host and (client_pid == os.getpid())
                server_uuid = DirectTensorBackend.device_uuid(
                    server_device, init_if_needed=True
                )
                same_gpu = bool(
                    same_host
                    and server_uuid is not None
                    and client_uuid is not None
                    and server_uuid == client_uuid
                )
                selected = DirectTensorBackend.select_auto_backend(
                    same_host=same_host,
                    same_pid=same_pid,
                    same_gpu=same_gpu,
                    peer_backends=client_backends
                    if isinstance(client_backends, dict)
                    else None,
                )
                if selected is None:
                    return {
                        "available": False,
                        "reason": "no compatible direct GPU backend for this peer",
                    }
                backend = selected
            else:
                backend = requested_backend
                if server_device is None:
                    return {
                        "available": False,
                        "reason": f"direct backend {backend!r} requires an accelerator on server",
                    }

            if self._host in ("0.0.0.0", "::", ""):
                bind_host = "0.0.0.0" if self._host != "::" else "::"
                advertised_host = request.url.host or "127.0.0.1"
            else:
                bind_host = self._host
                advertised_host = self._host
            store_port = DirectTensorBackend.allocate_store_port(bind_host)
            channel_id = f"dc-{uuid.uuid4().hex[:10]}"
            loop = asyncio.get_running_loop()
            ready_fut: asyncio.Future[DirectTensorChannel] = loop.create_future()
            self._direct_channel_futures[channel_id] = ready_fut
            self._direct_channel_locks[channel_id] = asyncio.Lock()

            async def _open_server() -> None:
                try:
                    if self._direct_close_tasks:
                        await asyncio.gather(
                            *list(self._direct_close_tasks), return_exceptions=True
                        )
                    ch = await DirectTensorBackend.open_channel_async(
                        backend=backend,
                        role="server",
                        store_host=bind_host,
                        store_port=store_port,
                        device=server_device,
                    )
                    self._direct_channels[channel_id] = ch
                    if not ready_fut.done():
                        ready_fut.set_result(ch)
                except Exception as exc:
                    self._direct_channel_futures.pop(channel_id, None)
                    self._direct_channel_locks.pop(channel_id, None)
                    if not ready_fut.done():
                        ready_fut.set_exception(exc)
                    from rlinf.utils.logging import get_logger

                    get_logger().warning(
                        f"Failed to open direct transport channel {channel_id} "
                        f"({backend} on {bind_host}:{store_port}): {exc}"
                    )

            task = asyncio.create_task(_open_server())
            self._direct_tasks.add(task)
            task.add_done_callback(self._direct_tasks.discard)
            return {
                "available": True,
                "channel_id": channel_id,
                "backend": backend,
                "store_host": advertised_host,
                "store_port": store_port,
            }

        async def _direct_close(request: web.Request) -> dict[str, Any]:
            channel_id = request.match_info["channel_id"]
            self._direct_channel_futures.pop(channel_id, None)
            self._direct_channel_locks.pop(channel_id, None)
            ch = self._direct_channels.pop(channel_id, None)
            if ch is not None:
                # Close off the event loop so collective CCL shutdown runs
                # concurrently with the client's local close().
                close_task = asyncio.create_task(asyncio.to_thread(ch.close))
                self._direct_close_tasks.add(close_task)
                close_task.add_done_callback(self._direct_close_tasks.discard)
            return {"closed": ch is not None, "channel_id": channel_id}

        async def _direct_rpc(payload: Any, request: web.Request) -> dict[str, Any]:
            del request
            if not isinstance(payload, dict):
                raise ValueError(
                    f"Expected dict direct RPC envelope, got {type(payload).__name__}."
                )
            channel_id = str(payload.get("channel_id", ""))
            path = str(payload.get("path", ""))
            route_handler = self._frame_routes.get(path)
            if route_handler is None or path == self.DIRECT_RPC_PATH:
                raise ValueError(f"Unknown direct RPC route {path!r}.")
            ready_fut = self._direct_channel_futures.get(channel_id)
            ch_lock = self._direct_channel_locks.get(channel_id)
            if ready_fut is None or ch_lock is None:
                raise KeyError(f"Unknown direct transport channel {channel_id!r}.")
            ch = await ready_fut
            await ch_lock.acquire()
            lock_handed_off = False
            try:
                req_frame = payload["frame"]
                req_specs_raw = payload.get("req_specs") or []
                if req_specs_raw:
                    req_specs = DirectTensorBackend.deserialize_tensor_specs(
                        req_specs_raw
                    )
                    req_tensors = await asyncio.to_thread(ch.recv_tensors, req_specs)
                    decoded = self._codec.decode(req_frame, direct_tensors=req_tensors)
                else:
                    decoded = self._codec.decode(req_frame)

                result = await route_handler(decoded)

                with self._codec.encode_frame(
                    result,
                    ring=self._send_ring,
                    coalesce_threshold=self._coalesce_threshold_bytes,
                    direct_device_type=ch.device.type,
                    direct_threshold_bytes=self._direct_threshold_bytes,
                ) as encoded:
                    resp_frame = (
                        bytes(encoded.body)
                        if encoded.is_contiguous and encoded.body is not None
                        else b"".join(encoded.chunks)
                    )
                    resp_tensors = list(encoded.direct_tensors)
                    resp_specs = DirectTensorBackend.serialize_tensor_specs(
                        resp_tensors
                    )

                if resp_tensors:

                    async def _send_resp() -> None:
                        try:
                            await asyncio.to_thread(ch.send_tensors, resp_tensors)
                        except Exception:
                            with contextlib.suppress(Exception):
                                ch.close()
                            self._direct_channels.pop(channel_id, None)
                            self._direct_channel_futures.pop(channel_id, None)
                            self._direct_channel_locks.pop(channel_id, None)
                        finally:
                            ch_lock.release()

                    send_task = asyncio.create_task(_send_resp())
                    self._direct_send_tasks.add(send_task)
                    send_task.add_done_callback(self._direct_send_tasks.discard)
                    lock_handed_off = True

                return {"frame": resp_frame, "resp_specs": resp_specs}
            finally:
                if not lock_handed_off:
                    ch_lock.release()

        self.add_json_route("GET", self.TRANSPORT_INFO_PATH, _transport_info)
        self.add_json_route("POST", self.DIRECT_INIT_PATH, _direct_init)
        self.add_json_route(
            "DELETE", f"{self.DIRECT_INIT_PATH}/{{channel_id}}", _direct_close
        )
        self.add_frame_route(self.DIRECT_RPC_PATH, _direct_rpc)
        self.add_ws_route(self.WS_STREAM_PATH, _ws_rpc)

    @property
    def host(self) -> str:
        """Return the configured bind host."""
        return self._host

    @property
    def port(self) -> int:
        """Return the active bound port after :meth:`start`.

        Raises:
            RuntimeError: If the server has not been started.
        """
        if self._bound_port is None:
            raise RuntimeError("HTTPTransportServer is not started.")
        return self._bound_port

    @property
    def url(self) -> str:
        """Return the base HTTP URL of the running server."""
        return f"http://{self._host}:{self.port}"

    def add_json_route(
        self,
        method: str,
        path: str,
        handler: JsonHandler,
    ) -> None:
        """Register a JSON control-plane HTTP route.

        Args:
            method: HTTP method (for example ``"GET"`` or ``"POST"``).
            path: Route path starting with ``"/"``.
            handler: Coroutine receiving ``web.Request`` and returning a
                JSON-serializable object or ``web.StreamResponse``.
        """

        async def _wrapped(request: web.Request) -> web.StreamResponse:
            result = await handler(request)
            if isinstance(result, web.StreamResponse):
                return result
            return web.json_response(result)

        self._app.router.add_route(method, path, _wrapped)

    def add_frame_route(self, path: str, handler: FrameHandler) -> None:
        """Register a dual-protocol binary-frame and JSON POST route.

        Requests carrying ``Content-Type: application/x-rlinf-frame`` use the
        zero-pickle :class:`BinaryFrameCodec` path; standard HTTP clients
        sending ``application/json`` transparently receive JSON responses
        (with tensors converted to nested lists and raw bytes to base64).

        Args:
            path: Route path starting with ``"/"``.
            handler: Coroutine receiving ``(decoded_payload, request)`` and
                returning a response payload.
        """

        async def _wrapped(request: web.Request) -> web.StreamResponse:
            if request.content_type == BinaryFrameCodec.CONTENT_TYPE:
                raw_body = bytearray(await request.read())
                payload = self._codec.decode(raw_body)
                result = await handler(payload, request)
                with self._codec.encode_frame(
                    result,
                    ring=self._send_ring,
                    coalesce_threshold=self._coalesce_threshold_bytes,
                ) as frame:
                    response = web.StreamResponse(
                        status=200,
                        headers={
                            "Content-Type": BinaryFrameCodec.CONTENT_TYPE,
                            "Content-Length": str(frame.total_bytes),
                        },
                    )
                    await response.prepare(request)
                    if frame.is_contiguous:
                        await response.write(frame.body)
                    else:
                        for chunk in frame.chunks:
                            await response.write(chunk)
                    await response.write_eof()
                    return response

            if request.content_type in ("application/json", ""):
                raw_text = await request.text()
                payload = json.loads(raw_text) if raw_text.strip() else {}
                result = await handler(payload, request)
                if isinstance(result, web.StreamResponse):
                    return result
                return web.json_response(self.to_json_compatible(result))

            return web.Response(
                status=415,
                text=(
                    f"Unsupported Content-Type {request.content_type!r}; expected "
                    f"{BinaryFrameCodec.CONTENT_TYPE!r} or 'application/json'."
                ),
            )

        async def _stream_dispatch(payload: Any) -> Any:
            return await handler(payload, _BinaryStreamRequest())

        self._frame_routes[path] = _stream_dispatch
        self._app.router.add_post(path, _wrapped)

    def add_ws_route(
        self,
        path: str,
        handler: WebSocketHandler,
        *,
        max_msg_size: int = 256 * 1024 * 1024,
    ) -> None:
        """Register a same-port WebSocket binary-frame route.

        Args:
            path: Route path starting with ``"/"``.
            handler: Coroutine receiving ``(BinaryWebSocket, request)``.
            max_msg_size: Maximum incoming WebSocket message size in bytes.
        """

        async def _wrapped(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse(max_msg_size=max_msg_size)
            await ws.prepare(request)
            wrapped = BinaryWebSocket(ws, self._codec, send_ring=self._send_ring)
            try:
                await handler(wrapped, request)
            finally:
                if not ws.closed:
                    await ws.close()
            return ws

        self._app.router.add_get(path, _wrapped)

    async def start(self) -> None:
        """Bind the listening HTTP socket and companion fast binary streams."""
        if self._runner is not None:
            return
        runner = web.AppRunner(self._app)
        await runner.setup()
        shm_pool: SHMBufferPool | None = None
        uds_server: BinaryStreamServer | None = None
        tcp_stream_server: BinaryStreamServer | None = None
        try:
            site = web.TCPSite(runner, self._host, self._port)
            await site.start()
            sockets = site._server.sockets
            bound_port = int(sockets[0].getsockname()[1])

            if self._enable_uds_shm:
                shm_pool = SHMBufferPool.create(size_bytes=self._shm_pool_bytes)
                uds_path = (
                    Path(tempfile.gettempdir())
                    / f"rlinf-tp-{os.getpid()}-{bound_port}-{uuid.uuid4().hex[:6]}.sock"
                )
                uds_server = BinaryStreamServer(
                    self._frame_routes,
                    codec=self._codec,
                    uds_path=uds_path,
                    shm_pool=shm_pool,
                    shm_threshold_bytes=self._shm_threshold_bytes,
                    staging_ring_bytes=self._send_ring.capacity_bytes,
                    coalesce_threshold_bytes=self._coalesce_threshold_bytes,
                )
                await uds_server.start()

            if self._enable_tcp_stream:
                tcp_stream_server = BinaryStreamServer(
                    self._frame_routes,
                    codec=self._codec,
                    tcp_host=self._host,
                    tcp_port=0,
                    staging_ring_bytes=self._send_ring.capacity_bytes,
                    coalesce_threshold_bytes=self._coalesce_threshold_bytes,
                )
                await tcp_stream_server.start()
        except BaseException:
            if tcp_stream_server is not None:
                with contextlib.suppress(Exception):
                    await tcp_stream_server.stop()
            if uds_server is not None:
                with contextlib.suppress(Exception):
                    await uds_server.stop()
            if shm_pool is not None:
                with contextlib.suppress(Exception):
                    shm_pool.close()
            await runner.cleanup()
            raise
        self._runner = runner
        self._site = site
        self._bound_port = bound_port
        self._shm_pool = shm_pool
        self._uds_server = uds_server
        self._tcp_stream_server = tcp_stream_server

    async def stop(self) -> None:
        """Stop serving HTTP and companion fast data planes idempotently."""
        for task in list(self._direct_tasks):
            task.cancel()
        if self._direct_tasks:
            await asyncio.gather(*self._direct_tasks, return_exceptions=True)
        self._direct_tasks.clear()
        for ch in list(self._direct_channels.values()):
            with contextlib.suppress(Exception):
                ch.close()
        self._direct_channels.clear()
        for task in list(self._direct_close_tasks):
            task.cancel()
        if self._direct_close_tasks:
            await asyncio.gather(*self._direct_close_tasks, return_exceptions=True)
        self._direct_close_tasks.clear()
        for task in list(self._direct_send_tasks):
            task.cancel()
        if self._direct_send_tasks:
            await asyncio.gather(*self._direct_send_tasks, return_exceptions=True)
        self._direct_send_tasks.clear()
        for fut in list(self._direct_channel_futures.values()):
            if not fut.done():
                fut.cancel()
        self._direct_channel_futures.clear()
        self._direct_channel_locks.clear()

        if self._tcp_stream_server is not None:
            srv = self._tcp_stream_server
            self._tcp_stream_server = None
            await srv.stop()
        if self._uds_server is not None:
            srv = self._uds_server
            self._uds_server = None
            await srv.stop()
        if self._shm_pool is not None:
            pool = self._shm_pool
            self._shm_pool = None
            pool.close()
        if self._runner is None:
            return
        runner = self._runner
        self._runner = None
        self._site = None
        self._bound_port = None
        await runner.cleanup()

    async def __aenter__(self) -> HTTPTransportServer:
        """Start the server when entering an async context manager."""
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        """Stop the server when leaving an async context manager."""
        del exc_type, exc, tb
        await self.stop()


class HTTPTransportClient:
    """Pooled async HTTP and WebSocket binary-frame client.

    Disables environment HTTP proxies by default (``trust_env=False``) so
    intra-cluster traffic is never routed through host proxy settings.
    """

    def __init__(
        self,
        base_url: str,
        *,
        codec: BinaryFrameCodec | None = None,
        timeout_s: float = 60.0,
        max_connections: int = 128,
        keepalive_timeout_s: float = 60.0,
        trust_env: bool = False,
        headers: dict[str, str] | None = None,
        staging_ring_bytes: int = 4 * 1024 * 1024,
        coalesce_threshold_bytes: int = 256 * 1024,
        transport: TransportMode = "auto",
        direct_threshold_bytes: int = 64 * 1024,
        direct_device: torch.device | str | None = None,
    ) -> None:
        """Initialize the transport client for a base HTTP URL.

        Args:
            base_url: Peer base URL such as ``"http://10.0.0.5:9090"``.
            codec: Binary frame codec for frame and WebSocket requests.
            timeout_s: Default total request timeout in seconds.
            max_connections: Maximum pooled TCP connections.
            keepalive_timeout_s: Idle Keep-Alive retention in seconds.
            trust_env: Whether to honor system proxy environment variables.
            headers: Optional default headers (e.g. authorization tokens).
            staging_ring_bytes: Capacity of the reusable send ring buffer for
                coalescing small frames with zero per-frame allocations.
            coalesce_threshold_bytes: Maximum frame size packed into one
                contiguous ring slice before switching to gather-write streaming.
            transport: Data-plane selection policy (``"auto"`` negotiates
                same-host UDS+SHM, cross-host persistent TCP stream, WebSocket
                binary stream, HTTP binary frames, or standard HTTP JSON, and
                lazily upgrades qualifying GPU tensors to CUDA IPC or CCL).
            direct_threshold_bytes: Minimum accelerator tensor byte size
                offloaded onto a direct GPU channel.
            direct_device: Optional local accelerator device bound by this
                client for direct GPU channels.
        """
        self._base_url = base_url.rstrip("/")
        self._codec = codec or BinaryFrameCodec()
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._requested_transport: TransportMode = transport
        self._direct_threshold_bytes = direct_threshold_bytes
        self._direct_device = direct_device
        self._active_transport: str = (
            transport if transport in ("http-frame", "http-json") else "unnegotiated"
        )
        self._negotiated = transport in ("http-frame", "http-json")
        self._negotiate_lock: asyncio.Lock | None = None
        self._peer_caps: dict[str, Any] = {}
        self._stream_client: BinaryStreamClient | None = None
        self._ws_rpc: aiohttp.ClientWebSocketResponse | None = None
        self._ws_rpc_wrapped: BinaryWebSocket | None = None
        self._ws_rpc_lock: asyncio.Lock | None = None
        self._ws_next_id = 1
        self._direct_channel: DirectTensorChannel | None = None
        self._direct_channel_id: str | None = None
        self._direct_backend_name: str | None = None
        self._direct_failed = False
        self._direct_init_lock: asyncio.Lock | None = None
        self._direct_rpc_lock: asyncio.Lock | None = None
        self._timeout_s = timeout_s
        self._max_connections = max_connections
        self._keepalive_timeout_s = keepalive_timeout_s
        self._trust_env = trust_env
        self._headers = dict(headers) if headers else {}
        self._session: aiohttp.ClientSession | None = None

    @property
    def active_transport(self) -> str:
        """Return the currently active frame transport tier."""
        return self._active_transport

    @property
    def active_direct_backend(self) -> str | None:
        """Return the active direct GPU channel backend (``"ipc"`` or ``"ccl"``), if open."""
        return self._direct_backend_name

    async def _ensure_data_plane(self) -> None:
        if self._negotiated:
            return
        if self._negotiate_lock is None:
            self._negotiate_lock = asyncio.Lock()
        async with self._negotiate_lock:
            if self._negotiated:
                return
            mode = self._requested_transport
            control_mode = "auto" if mode in ("ipc", "ccl") else mode
            try:
                caps = await self.get_json(
                    HTTPTransportServer.TRANSPORT_INFO_PATH,
                    timeout_s=min(self._timeout_s, 10.0),
                )
            except Exception:
                if mode == "auto":
                    self._active_transport = "http-json"
                    self._negotiated = True
                    return
                raise
            if not isinstance(caps, dict) or caps.get("protocol") != "RLF1":
                if mode == "auto":
                    self._active_transport = "http-json"
                    self._negotiated = True
                    return
                raise RuntimeError(
                    f"Peer {self._base_url} does not advertise RLF1 binary transport."
                )
            self._peer_caps = caps

            # Tier 1: Same-host UDS + POSIX SHM zero-copy data plane.
            if control_mode in ("auto", "shm"):
                uds_path = caps.get("uds_path")
                if (
                    uds_path
                    and caps.get("host_id") == SocketStreamIO.get_host_id()
                    and Path(str(uds_path)).exists()
                ):
                    client = BinaryStreamClient(
                        codec=self._codec,
                        uds_path=str(uds_path),
                        staging_ring_bytes=self._send_ring.capacity_bytes,
                        coalesce_threshold_bytes=self._coalesce_threshold_bytes,
                    )
                    try:
                        await client.connect(timeout_s=2.0)
                        self._stream_client = client
                        self._active_transport = "shm"
                        self._negotiated = True
                        return
                    except Exception:
                        await client.aclose()
                        if control_mode == "shm":
                            raise
                elif control_mode == "shm":
                    raise RuntimeError(
                        f"Requested transport='shm', but peer {self._base_url} has no reachable same-host UDS/SHM."
                    )

            # Tier 2: Persistent TCP_NODELAY binary stream (cross-host fast path).
            if control_mode in ("auto", "tcp-stream"):
                tcp_port = caps.get("tcp_port")
                parsed = urlparse(self._base_url)
                peer_host = parsed.hostname
                if tcp_port and peer_host:
                    client = BinaryStreamClient(
                        codec=self._codec,
                        tcp_host=peer_host,
                        tcp_port=int(tcp_port),
                        staging_ring_bytes=self._send_ring.capacity_bytes,
                        coalesce_threshold_bytes=self._coalesce_threshold_bytes,
                    )
                    try:
                        await client.connect(timeout_s=2.0)
                        self._stream_client = client
                        self._active_transport = "tcp-stream"
                        self._negotiated = True
                        return
                    except Exception:
                        await client.aclose()
                        if control_mode == "tcp-stream":
                            raise
                elif control_mode == "tcp-stream":
                    raise RuntimeError(
                        f"Requested transport='tcp-stream', but peer {self._base_url} did not advertise a TCP stream port."
                    )

            # Tier 3: Same-port WebSocket Binary stream (L7-proxy friendly).
            if control_mode in ("auto", "ws-stream"):
                ws_path = caps.get("ws_stream_path")
                if ws_path:
                    try:
                        session = self._get_session()
                        ws = await session.ws_connect(
                            self._resolve_url(str(ws_path)),
                            max_msg_size=256 * 1024 * 1024,
                        )
                        self._ws_rpc = ws
                        self._ws_rpc_wrapped = BinaryWebSocket(
                            ws, self._codec, send_ring=self._send_ring
                        )
                        self._ws_rpc_lock = asyncio.Lock()
                        self._active_transport = "ws-stream"
                        self._negotiated = True
                        return
                    except Exception:
                        if control_mode == "ws-stream":
                            raise
                elif control_mode == "ws-stream":
                    raise RuntimeError(
                        f"Requested transport='ws-stream', but peer {self._base_url} did not advertise a WebSocket stream."
                    )

            self._active_transport = "http-frame"
            self._negotiated = True

    def _resolve_client_direct_device(
        self, preferred_device: torch.device | None = None
    ) -> torch.device | None:
        if self._direct_device is not None:
            return torch.device(self._direct_device)
        if preferred_device is not None:
            return preferred_device
        dev_type = DirectTensorBackend.current_device_type()
        if dev_type is None:
            return None
        if dev_type == "cuda" and torch.cuda.is_initialized():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device(f"{dev_type}:0")

    async def _ensure_direct_channel(
        self, *, preferred_device: torch.device | None = None
    ) -> DirectTensorChannel | None:
        if self._direct_channel is not None:
            return self._direct_channel
        if self._direct_failed:
            return None
        if self._direct_init_lock is None:
            self._direct_init_lock = asyncio.Lock()
        async with self._direct_init_lock:
            if self._direct_channel is not None:
                return self._direct_channel
            if self._direct_failed:
                return None
            caps = self._peer_caps
            if not caps.get("direct_rpc_path"):
                self._direct_failed = True
                return None
            local_dev = self._resolve_client_direct_device(preferred_device)
            if local_dev is None:
                if self._requested_transport in ("ipc", "ccl"):
                    raise RuntimeError(
                        f"Requested transport={self._requested_transport!r}, "
                        "but no accelerator is available on this client."
                    )
                self._direct_failed = True
                return None

            local_host_id = SocketStreamIO.get_host_id()
            same_host = caps.get("host_id") == local_host_id
            same_pid = same_host and (caps.get("pid") == os.getpid())
            if same_pid and self._requested_transport == "auto":
                self._direct_failed = True
                return None

            req_backend = (
                "auto"
                if self._requested_transport == "auto"
                else self._requested_transport
            )
            client_backends = {
                name: {"available": info.available, "supports_gpu": info.supports_gpu}
                for name, info in DirectTensorBackend.probe_all().items()
            }
            init_payload: dict[str, Any] = {
                "backend": req_backend,
                "client_host_id": local_host_id,
                "client_pid": os.getpid(),
                "client_device_uuid": DirectTensorBackend.device_uuid(
                    local_dev, init_if_needed=True
                ),
                "client_backends": client_backends,
            }
            try:
                info = await self.post_json(
                    HTTPTransportServer.DIRECT_INIT_PATH,
                    init_payload,
                    timeout_s=min(self._timeout_s, 15.0),
                )
                if not info.get("available", True):
                    raise RuntimeError(
                        str(info.get("reason", "direct GPU channel unavailable"))
                    )
                try:
                    ch = await DirectTensorBackend.open_channel_async(
                        backend=str(info["backend"]),
                        role="client",
                        store_host=str(info["store_host"]),
                        store_port=int(info["store_port"]),
                        device=local_dev,
                        timeout_s=min(self._timeout_s, 30.0),
                    )
                except Exception:
                    # On same-host cross-GPU pairs where CCL fails to initialize,
                    # retry once with CUDA IPC before falling back to CPU data plane.
                    if (
                        self._requested_transport == "auto"
                        and same_host
                        and info.get("backend") == "ccl"
                        and client_backends.get("ipc", {}).get("available")
                    ):
                        fallback_payload = {**init_payload, "backend": "ipc"}
                        info = await self.post_json(
                            HTTPTransportServer.DIRECT_INIT_PATH,
                            fallback_payload,
                            timeout_s=min(self._timeout_s, 15.0),
                        )
                        if not info.get("available", True):
                            raise RuntimeError(
                                str(info.get("reason", "IPC fallback unavailable"))
                            )
                        ch = await DirectTensorBackend.open_channel_async(
                            backend=str(info["backend"]),
                            role="client",
                            store_host=str(info["store_host"]),
                            store_port=int(info["store_port"]),
                            device=local_dev,
                            timeout_s=min(self._timeout_s, 30.0),
                        )
                    else:
                        raise
            except Exception:
                if self._requested_transport in ("ipc", "ccl"):
                    raise
                self._direct_failed = True
                return None

            self._direct_channel = ch
            self._direct_channel_id = str(info["channel_id"])
            self._direct_backend_name = str(info["backend"])
            if self._direct_rpc_lock is None:
                self._direct_rpc_lock = asyncio.Lock()
            return ch

    async def _drop_direct_channel(self) -> None:
        ch = self._direct_channel
        ch_id = self._direct_channel_id
        self._direct_channel = None
        self._direct_channel_id = None
        self._direct_backend_name = None
        if ch_id is not None and self._session is not None and not self._session.closed:
            with contextlib.suppress(Exception):
                async with self._session.delete(
                    self._resolve_url(
                        f"{HTTPTransportServer.DIRECT_INIT_PATH}/{ch_id}"
                    ),
                    timeout=aiohttp.ClientTimeout(total=2.0),
                ):
                    pass
        if ch is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.to_thread(ch.close), timeout=5.0)

    async def _call_control_frame(
        self, path: str, payload: Any, *, timeout_s: float | None = None
    ) -> Any:
        sc = self._stream_client
        if self._active_transport in ("shm", "tcp-stream") and sc is not None:
            return await sc.call(path, payload, timeout_s=timeout_s or self._timeout_s)
        session = self._get_session()
        timeout = (
            aiohttp.ClientTimeout(total=timeout_s) if timeout_s is not None else None
        )
        with self._codec.encode_frame(
            payload,
            ring=self._send_ring,
            coalesce_threshold=self._coalesce_threshold_bytes,
        ) as frame:
            headers = {
                "Content-Type": BinaryFrameCodec.CONTENT_TYPE,
                "Content-Length": str(frame.total_bytes),
            }
            body_data: Any = (
                frame.body if frame.is_contiguous else b"".join(frame.chunks)
            )
            async with session.post(
                self._resolve_url(path),
                data=body_data,
                headers=headers,
                timeout=timeout,
            ) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    raise TransportError(
                        resp.status,
                        f"POST {path} failed with HTTP {resp.status}: {body[:200]}",
                        body=body,
                    )
                raw = bytearray(await resp.read())
                return self._codec.decode(raw)

    async def _post_frame_direct(
        self,
        path: str,
        payload: Any,
        *,
        ch: DirectTensorChannel,
        timeout_s: float | None = None,
    ) -> Any:
        assert self._direct_rpc_lock is not None
        assert self._direct_channel_id is not None
        async with self._direct_rpc_lock:
            if self._direct_channel is not ch or self._direct_channel_id is None:
                raise ConnectionError("Direct GPU channel closed before send.")
            with self._codec.encode_frame(
                payload,
                ring=self._send_ring,
                coalesce_threshold=self._coalesce_threshold_bytes,
                direct_device_type=ch.device.type,
                direct_threshold_bytes=self._direct_threshold_bytes,
            ) as encoded:
                req_frame = (
                    bytes(encoded.body)
                    if encoded.is_contiguous and encoded.body is not None
                    else b"".join(encoded.chunks)
                )
                req_tensors = list(encoded.direct_tensors)
                req_specs = DirectTensorBackend.serialize_tensor_specs(req_tensors)

            envelope = {
                "channel_id": self._direct_channel_id,
                "path": path,
                "frame": req_frame,
                "req_specs": req_specs,
            }
            rpc_task = asyncio.create_task(
                self._call_control_frame(
                    HTTPTransportServer.DIRECT_RPC_PATH,
                    envelope,
                    timeout_s=timeout_s,
                )
            )
            try:
                if req_tensors:
                    send_task = asyncio.create_task(
                        asyncio.to_thread(ch.send_tensors, req_tensors)
                    )
                    done, _pending = await asyncio.wait(
                        {rpc_task, send_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if send_task in done:
                        send_task.result()
                        reply = await rpc_task
                    else:
                        # Server rejected before receiving tensors; abort channel to unblock send_task.
                        try:
                            reply = rpc_task.result()
                        except BaseException:
                            with contextlib.suppress(Exception):
                                ch.close()
                            with contextlib.suppress(BaseException):
                                await send_task
                            raise
                        await send_task
                else:
                    reply = await rpc_task

                resp_specs_raw = reply.get("resp_specs") or []
                if resp_specs_raw:
                    resp_specs = DirectTensorBackend.deserialize_tensor_specs(
                        resp_specs_raw
                    )
                    resp_tensors = await asyncio.to_thread(ch.recv_tensors, resp_specs)
                    return self._codec.decode(
                        reply["frame"], direct_tensors=resp_tensors
                    )
                return self._codec.decode(reply["frame"])
            except BaseException:
                if not rpc_task.done():
                    rpc_task.cancel()
                    with contextlib.suppress(BaseException):
                        await rpc_task
                raise

    async def open_direct_channel(
        self,
        *,
        backend: str = "ccl",
        device: torch.device | str | None = None,
        server_device: torch.device | str | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[str, DirectTensorChannel]:
        """Negotiate and open a direct GPU-to-GPU CCL or IPC tensor channel.

        Args:
            backend: Registered direct backend (e.g. ``"ccl"``, ``"nccl"``, or ``"ipc"``).
            device: Local torch device to bind to the channel.
            server_device: Optional explicit server accelerator device override.
            timeout_s: Handshake timeout in seconds.

        Returns:
            Tuple of ``(channel_id, DirectTensorChannel)``.
        """
        info = await self.post_json(
            HTTPTransportServer.DIRECT_INIT_PATH,
            {
                "backend": backend,
                "server_device": (
                    str(server_device) if server_device is not None else None
                ),
            },
            timeout_s=timeout_s,
        )
        if not info.get("available", True):
            raise RuntimeError(
                str(info.get("reason", f"Direct backend {backend!r} unavailable."))
            )
        ch = await DirectTensorBackend.open_channel_async(
            backend=str(info["backend"]),
            role="client",
            store_host=str(info["store_host"]),
            store_port=int(info["store_port"]),
            device=device,
            timeout_s=timeout_s,
        )
        return str(info["channel_id"]), ch

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                limit=self._max_connections,
                keepalive_timeout=self._keepalive_timeout_s,
            )
            timeout = aiohttp.ClientTimeout(total=self._timeout_s)
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                trust_env=self._trust_env,
                headers=self._headers,
            )
        return self._session

    def _resolve_url(self, path: str) -> str:
        if path.startswith("http://") or path.startswith("https://"):
            return path
        suffix = path if path.startswith("/") else f"/{path}"
        return f"{self._base_url}{suffix}"

    async def get_json(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a GET request and decode a JSON response.

        Args:
            path: Route path or absolute URL.
            params: Optional query parameters.
            timeout_s: Optional per-request timeout override.

        Returns:
            Decoded JSON response object.

        Raises:
            TransportError: If the peer returns HTTP status >= 400.
        """
        session = self._get_session()
        timeout = (
            aiohttp.ClientTimeout(total=timeout_s) if timeout_s is not None else None
        )
        async with session.get(
            self._resolve_url(path), params=params, timeout=timeout
        ) as resp:
            if resp.status >= 400:
                body = await resp.text()
                raise TransportError(
                    resp.status,
                    f"GET {path} failed with HTTP {resp.status}: {body[:200]}",
                    body=body,
                )
            return await resp.json()

    async def post_json(
        self,
        path: str,
        payload: Any,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a JSON POST request and decode a JSON response.

        Args:
            path: Route path or absolute URL.
            payload: JSON-serializable request body.
            timeout_s: Optional per-request timeout override.

        Returns:
            Decoded JSON response object.

        Raises:
            TransportError: If the peer returns HTTP status >= 400.
        """
        session = self._get_session()
        timeout = (
            aiohttp.ClientTimeout(total=timeout_s) if timeout_s is not None else None
        )
        async with session.post(
            self._resolve_url(path), json=payload, timeout=timeout
        ) as resp:
            if resp.status >= 400:
                body = await resp.text()
                raise TransportError(
                    resp.status,
                    f"POST {path} failed with HTTP {resp.status}: {body[:200]}",
                    body=body,
                )
            return await resp.json()

    async def post_frame(
        self,
        path: str,
        payload: Any,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a zero-pickle binary frame via gather-write streaming POST.

        Args:
            path: Route path or absolute URL.
            payload: Structured payload containing tensors, arrays, or primitives.
            timeout_s: Optional per-request timeout override.

        Returns:
            Decoded response payload from the peer.

        Raises:
            TransportError: If the peer returns HTTP status >= 400.
        """
        await self._ensure_data_plane()

        # Direct GPU fast path (auto-upgraded CUDA IPC / multi-vendor CCL when
        # request or server responses carry qualifying accelerator tensors).
        if (
            self._requested_transport in ("auto", "ipc", "ccl")
            and self._active_transport in ("shm", "tcp-stream", "http-frame")
            and not self._direct_failed
        ):
            req_gpu_dev = BinaryFrameCodec.find_direct_tensor_device(
                payload, threshold_bytes=self._direct_threshold_bytes
            )
            peer_gpu_hint = (
                self._stream_client is not None
                and self._stream_client.peer_has_gpu_responses
            )
            if (
                self._direct_channel is not None
                or self._requested_transport in ("ipc", "ccl")
                or req_gpu_dev is not None
                or (peer_gpu_hint and DirectTensorBackend.accelerator_available())
            ):
                ch = await self._ensure_direct_channel(preferred_device=req_gpu_dev)
                if ch is not None:
                    try:
                        return await self._post_frame_direct(
                            path, payload, ch=ch, timeout_s=timeout_s
                        )
                    except (ConnectionError, OSError):
                        await self._drop_direct_channel()
                        if self._requested_transport != "auto":
                            raise
                        self._direct_failed = True

        # Fast paths: same-host UDS+SHM or cross-host persistent TCP stream.
        sc = self._stream_client
        if self._active_transport in ("shm", "tcp-stream") and sc is not None:
            try:
                return await sc.call(
                    path, payload, timeout_s=timeout_s or self._timeout_s
                )
            except ConnectionError:
                if self._stream_client is sc:
                    self._stream_client = None
                await sc.aclose()
                if self._requested_transport != "auto":
                    raise
                self._active_transport = "http-frame"

        # Fast path: same-port WebSocket binary stream.
        ws_wrapped = self._ws_rpc_wrapped
        ws_lock = self._ws_rpc_lock
        if (
            self._active_transport == "ws-stream"
            and ws_wrapped is not None
            and ws_lock is not None
        ):
            try:
                async with ws_lock:
                    req_id = self._ws_next_id
                    self._ws_next_id += 1
                    await ws_wrapped.send_frame(
                        {"id": req_id, "path": path, "payload": payload}
                    )
                    reply = await ws_wrapped.recv_frame()
                if "error" in reply:
                    raise TransportError(500, str(reply["error"]))
                return reply["result"]
            except (EOFError, ConnectionError, RuntimeError):
                ws_raw = self._ws_rpc
                if self._ws_rpc_wrapped is ws_wrapped:
                    self._ws_rpc = None
                    self._ws_rpc_wrapped = None
                if ws_raw is not None and not ws_raw.closed:
                    with contextlib.suppress(Exception):
                        await ws_raw.close()
                if self._requested_transport != "auto":
                    raise
                self._active_transport = "http-frame"

        if self._active_transport == "http-json":
            return await self.post_json(
                path,
                HTTPTransportServer.to_json_compatible(payload),
                timeout_s=timeout_s,
            )

        session = self._get_session()
        timeout = (
            aiohttp.ClientTimeout(total=timeout_s) if timeout_s is not None else None
        )
        with self._codec.encode_frame(
            payload,
            ring=self._send_ring,
            coalesce_threshold=self._coalesce_threshold_bytes,
        ) as frame:
            headers = {
                "Content-Type": BinaryFrameCodec.CONTENT_TYPE,
                "Content-Length": str(frame.total_bytes),
            }
            if frame.is_contiguous:
                body_data: Any = frame.body
            else:

                async def _body_stream() -> AsyncIterator[bytes | memoryview]:
                    for chunk in frame.chunks:
                        yield chunk

                body_data = _body_stream()

            async with session.post(
                self._resolve_url(path),
                data=body_data,
                headers=headers,
                timeout=timeout,
            ) as resp:
                if resp.status == 415 and self._requested_transport == "auto":
                    self._active_transport = "http-json"
                    return await self.post_json(
                        path,
                        HTTPTransportServer.to_json_compatible(payload),
                        timeout_s=timeout_s,
                    )
                if resp.status >= 400:
                    body = await resp.text()
                    raise TransportError(
                        resp.status,
                        f"POST {path} failed with HTTP {resp.status}: {body[:200]}",
                        body=body,
                    )
                if resp.content_type == "application/json":
                    return await resp.json()
                raw = bytearray(await resp.read())
                return self._codec.decode(raw)

    @asynccontextmanager
    async def ws_connect(
        self,
        path: str,
        *,
        max_msg_size: int = 256 * 1024 * 1024,
    ) -> AsyncIterator[BinaryWebSocket]:
        """Open a binary-frame WebSocket connection on the same HTTP endpoint.

        Args:
            path: WebSocket route path starting with ``"/"``.
            max_msg_size: Maximum incoming message size in bytes.

        Yields:
            Connected :class:`BinaryWebSocket`.
        """
        session = self._get_session()
        async with session.ws_connect(
            self._resolve_url(path), max_msg_size=max_msg_size
        ) as ws:
            yield BinaryWebSocket(ws, self._codec, send_ring=self._send_ring)

    async def aclose(self) -> None:
        """Close direct GPU channels, fast binary streams, and the HTTP session."""
        await self._drop_direct_channel()
        if self._stream_client is not None:
            sc = self._stream_client
            self._stream_client = None
            await sc.aclose()
        if self._ws_rpc is not None and not self._ws_rpc.closed:
            with contextlib.suppress(Exception):
                await self._ws_rpc.close()
        self._ws_rpc = None
        self._ws_rpc_wrapped = None
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def __aenter__(self) -> HTTPTransportClient:
        """Return self when entering an async context manager."""
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        """Close the HTTP session when leaving an async context manager."""
        del exc_type, exc, tb
        await self.aclose()

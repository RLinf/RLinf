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

"""HTTP / WebSocket service gateway built directly on :class:`Connection`.

The only module in ``rlinf/scheduler/`` that imports ``aiohttp``.

* **RLinf-to-RLinf clients** (``transport="auto"`` or ``"connection"``) perform
  one HTTP handshake (``POST /__rlinf_connection__/handshake``) to mint a
  2-rank :class:`ConnectionSpec` and run all RPCs over a dedicated
  :class:`Connection` (automatically using UDS+SHM / TCP for CPU tensors and
  CUDA IPC / multi-vendor CCL for accelerator tensors).
* **External non-RLinf clients** (``curl``, OpenEnv, browsers) or L7-proxied
  clients hit the exact same HTTP routes using standard JSON, ``RLF1`` binary
  HTTP frames, or WebSocket binary streams.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import os
import socket
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Any, ClassVar, Literal
from urllib.parse import urlsplit

import aiohttp
import numpy as np
import torch
import torch.distributed as dist
from aiohttp import web

from ..hardware import AcceleratorType, AcceleratorUtil
from ..transport import (
    AccelPlane,
    BinaryFrameCodec,
    SocketStreamIO,
    StagingRingBuffer,
    TransportError,
)
from .connection import Connection
from .spec import ConnectionSpec, PeerSpec

FrameHandler = Callable[[Any], Awaitable[Any]]
TransportMode = Literal["auto", "connection", "ws-stream", "http-frame", "http-json"]


class WebSocketBinaryStream:
    """Bidirectional zero-pickle binary frame stream over an aiohttp WebSocket."""

    def __init__(
        self,
        ws: web.WebSocketResponse | aiohttp.ClientWebSocketResponse,
        codec: BinaryFrameCodec,
    ) -> None:
        """Wrap an open aiohttp WebSocket with a shared :class:`BinaryFrameCodec`."""
        self._ws = ws
        self._codec = codec

    async def send(self, payload: Any) -> None:
        """Encode ``payload`` as an ``RLF1`` binary frame and send it."""
        await self._ws.send_bytes(bytes(self._codec.encode(payload)))

    async def recv(self) -> Any:
        """Receive and decode the next ``RLF1`` binary frame."""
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


class HTTPServer:
    """Async HTTP/WebSocket gateway that upgrades RLinf clients to :class:`Connection`."""

    TRANSPORT_INFO_PATH: ClassVar[str] = "/__rlinf_transport__"
    HANDSHAKE_PATH: ClassVar[str] = "/__rlinf_connection__/handshake"
    CONN_CLOSE_PATH: ClassVar[str] = "/__rlinf_connection__/{conn_id}"
    WS_STREAM_PATH: ClassVar[str] = "/__rlinf_stream__"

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
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {
                f.name: cls.to_json_compatible(getattr(obj, f.name))
                for f in dataclasses.fields(obj)
            }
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
        direct_threshold_bytes: int = 64 * 1024,
        local_device: torch.device | str | None = None,
        connection_timeout_s: float = 60.0,
        on_start: Callable[[str], None] | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        """Initialize the HTTP server without binding a socket yet."""
        self._host = host
        self._port = port
        self._codec = codec or BinaryFrameCodec()
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._direct_threshold_bytes = direct_threshold_bytes
        self._local_device = (
            torch.device(local_device) if local_device is not None else None
        )
        self._connection_timeout_s = connection_timeout_s
        self._on_start = on_start
        self._on_close = on_close

        self._host_id = SocketStreamIO.get_host_id()
        self._frame_routes: dict[str, FrameHandler] = {}
        self._connections: dict[str, Connection] = {}
        self._connection_tasks: dict[str, asyncio.Task[None]] = {}
        self._app = web.Application(client_max_size=client_max_size)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._bound_port: int | None = None
        self._register_builtin_routes()

    @property
    def host(self) -> str:
        """Return the configured bind host."""
        return self._host

    @property
    def port(self) -> int:
        """Return the bound port (available after :meth:`start`)."""
        if self._bound_port is None:
            raise RuntimeError("HTTPServer has not been started yet.")
        return self._bound_port

    @property
    def url(self) -> str:
        """Return the base HTTP URL (``http://<host>:<port>``)."""
        display_host = "127.0.0.1" if self._host in ("0.0.0.0", "") else self._host
        if ":" in display_host and not display_host.startswith("["):
            display_host = f"[{display_host}]"
        return f"http://{display_host}:{self.port}"

    def _build_local_peer_spec(self, advertised_ip: str) -> PeerSpec:
        accel_type, _ = AccelPlane.detect_host_ccl()
        if not AccelPlane.accelerator_available() or (
            self._local_device is not None and self._local_device.type == "cpu"
        ):
            accel_type = AcceleratorType.NO_ACCEL
        accel_model: str | None = None
        if accel_type != AcceleratorType.NO_ACCEL:
            with contextlib.suppress(Exception):
                accel_model = AcceleratorUtil.get_accelerator_model(accel_type)
        dev_uuid = (
            AccelPlane.device_uuid(
                self._local_device, init_if_needed=(self._local_device is not None)
            )
            if accel_type != AcceleratorType.NO_ACCEL
            else None
        )
        return PeerSpec(
            rank=0,
            name=f"http_srv_{os.getpid()}_{uuid.uuid4().hex[:8]}",
            ip=advertised_ip,
            host_id=self._host_id,
            pid=os.getpid(),
            accelerator_type=accel_type,
            accelerator_model=accel_model,
            device_uuid=dev_uuid,
        )

    def _resolve_advertised_ip(self, request: web.Request) -> str:
        if self._host not in ("0.0.0.0", "::", ""):
            return self._host
        parsed = urlsplit(f"//{request.host}")
        if parsed.hostname:
            return parsed.hostname
        return SocketStreamIO.resolve_local_ip("127.0.0.1")

    def transport_capabilities(self) -> dict[str, Any]:
        """Return server transport capability metadata for discovery and diagnostics."""
        return {
            "version": 2,
            "host_id": self._host_id,
            "pid": os.getpid(),
            "protocols": ["connection", "ws-stream", "http-frame", "http-json"],
            "handshake_path": self.HANDSHAKE_PATH,
            "ws_stream_path": self.WS_STREAM_PATH,
        }

    def _register_builtin_routes(self) -> None:
        async def _transport_info(_request: web.Request) -> web.Response:
            return web.json_response(self.transport_capabilities())

        async def _handshake(request: web.Request) -> web.Response:
            body = await request.json()
            raw_client_peer = body.get("client_peer")
            if not isinstance(raw_client_peer, dict):
                return web.json_response(
                    {"error": "Missing 'client_peer' in connection handshake."},
                    status=400,
                )
            client_peer = PeerSpec.from_wire_dict({**raw_client_peer, "rank": 1})
            if client_peer.ip in ("127.0.0.1", "::1", "0.0.0.0", "") and (
                request.remote and request.remote not in ("127.0.0.1", "::1")
            ):
                client_peer = dataclasses.replace(client_peer, ip=str(request.remote))
            advertised_ip = self._resolve_advertised_ip(request)
            server_peer = self._build_local_peer_spec(advertised_ip)
            conn_id = uuid.uuid4().hex[:16]
            store_bind = (
                "127.0.0.1"
                if self._host in ("127.0.0.1", "localhost")
                else "::1"
                if self._host == "::1"
                else "0.0.0.0"
                if ":" not in self._host
                else "::"
            )
            io_timeout = timedelta(seconds=self._connection_timeout_s)
            handshake_timeout = timedelta(seconds=min(self._connection_timeout_s, 15.0))
            store = dist.TCPStore(
                host_name=store_bind,
                port=0,
                world_size=2,
                is_master=True,
                timeout=handshake_timeout,
                wait_for_workers=False,
            )
            store_port = int(store.port)
            spec = ConnectionSpec(
                name=f"rlinf_http_{conn_id}",
                peers=(server_peer, client_peer),
                master_addr=advertised_ip,
                master_port=store_port,
            )
            task = asyncio.create_task(
                self._serve_connection(
                    conn_id, spec, store, io_timeout, handshake_timeout
                )
            )
            self._connection_tasks[conn_id] = task
            return web.json_response(
                {
                    "conn_id": conn_id,
                    "store_port": store_port,
                    "spec": spec.to_wire_dict(),
                }
            )

        async def _close_connection(request: web.Request) -> web.Response:
            conn_id = request.match_info["conn_id"]
            conn = self._connections.pop(conn_id, None)
            task = self._connection_tasks.pop(conn_id, None)
            if conn is not None:
                await asyncio.to_thread(conn.close, peer_dead=False)
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            return web.json_response({"closed": True})

        async def _ws_stream(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse(max_msg_size=256 * 1024 * 1024)
            await ws.prepare(request)
            stream = WebSocketBinaryStream(ws, self._codec)
            try:
                while True:
                    try:
                        envelope = await stream.recv()
                    except EOFError:
                        break
                    if not isinstance(envelope, dict) or "path" not in envelope:
                        await stream.send(
                            {"__err__": "Malformed WebSocket RPC envelope."}
                        )
                        continue
                    path = str(envelope["path"])
                    handler = self._frame_routes.get(path)
                    if handler is None:
                        await stream.send({"__err__": f"Unknown route {path!r}."})
                        continue
                    try:
                        result = await handler(envelope.get("payload"))
                    except Exception as exc:
                        await stream.send({"__err__": str(exc)})
                    else:
                        await stream.send({"__ok__": result})
            finally:
                await ws.close()
            return ws

        self._app.router.add_get(self.TRANSPORT_INFO_PATH, _transport_info)
        self._app.router.add_post(self.HANDSHAKE_PATH, _handshake)
        self._app.router.add_delete(self.CONN_CLOSE_PATH, _close_connection)
        self._app.router.add_get(self.WS_STREAM_PATH, _ws_stream)

    async def _serve_connection(
        self,
        conn_id: str,
        spec: ConnectionSpec,
        store: dist.Store,
        timeout: timedelta,
        handshake_timeout: timedelta,
    ) -> None:
        conn: Connection | None = None
        peer_dead = False
        cancelled = threading.Event()

        def _create_conn() -> Connection:
            created = Connection(
                spec,
                rank=0,
                store=store,
                timeout=timeout,
                handshake_timeout=handshake_timeout,
                local_device=self._local_device,
                small_accel_inline_bytes=self._direct_threshold_bytes,
                require_contiguous=False,
                codec=self._codec,
                start_work_queues=False,
            )
            if cancelled.is_set():
                with contextlib.suppress(Exception):
                    created.close(peer_dead=True)
                raise RuntimeError(f"Connection {conn_id} cancelled during handshake.")
            return created

        try:
            conn = await asyncio.to_thread(_create_conn)
            self._connections[conn_id] = conn
            while True:
                req = await asyncio.to_thread(conn.recv)
                if not isinstance(req, dict) or req.get("__close__"):
                    break
                path = str(req.get("path", ""))
                handler = self._frame_routes.get(path)
                if handler is None:
                    await asyncio.to_thread(
                        conn.send, {"__err__": f"Unknown route {path!r}."}
                    )
                    continue
                try:
                    result = await handler(req.get("payload"))
                except Exception as exc:
                    await asyncio.to_thread(conn.send, {"__err__": str(exc)})
                else:
                    await asyncio.to_thread(conn.send, {"__ok__": result})
        except asyncio.CancelledError:
            cancelled.set()
            peer_dead = True
        except (EOFError, ConnectionError, OSError, TransportError):
            peer_dead = True
        except Exception:
            peer_dead = True
        finally:
            cancelled.set()
            self._connections.pop(conn_id, None)
            self._connection_tasks.pop(conn_id, None)
            if conn is not None:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(conn.close, peer_dead=peer_dead)

    def add_json_route(
        self,
        method: str,
        path: str,
        handler: Callable[[web.Request], Awaitable[Any]],
    ) -> None:
        """Register an aiohttp route handler returning a Response or JSON-compatible value."""

        async def _wrapped(request: web.Request) -> web.StreamResponse:
            result = await handler(request)
            if isinstance(result, web.StreamResponse):
                return result
            return web.json_response(self.to_json_compatible(result))

        self._app.router.add_route(method.upper(), path, _wrapped)

    def add_frame_route(
        self,
        path: str,
        handler: FrameHandler,
    ) -> None:
        """Register a route serving Connection RPC, WS, RLF1 HTTP, and plain JSON."""
        self._frame_routes[path] = handler

        async def _http_handler(request: web.Request) -> web.StreamResponse:
            content_type = (request.content_type or "").lower()
            is_frame = content_type == BinaryFrameCodec.CONTENT_TYPE
            if is_frame:
                raw = await request.read()
                payload = self._codec.decode(bytearray(raw))
            else:
                payload = await request.json() if request.can_read_body else {}

            result = await handler(payload)

            if not is_frame:
                return web.json_response(self.to_json_compatible(result))

            with self._codec.encode_frame(
                result,
                ring=self._send_ring,
                coalesce_threshold=self._coalesce_threshold_bytes,
            ) as frame:
                if frame.is_contiguous:
                    return web.Response(
                        body=bytes(frame.chunks[0]),
                        content_type=BinaryFrameCodec.CONTENT_TYPE,
                    )
                resp = web.StreamResponse(
                    status=200,
                    headers={
                        "Content-Type": BinaryFrameCodec.CONTENT_TYPE,
                        "Content-Length": str(frame.total_bytes),
                    },
                )
                await resp.prepare(request)
                for chunk in frame.chunks:
                    await resp.write(chunk)
                await resp.write_eof()
                return resp

        self._app.router.add_post(path, _http_handler)

    def add_ws_frame_route(
        self,
        path: str,
        handler: Callable[[WebSocketBinaryStream], Awaitable[None]],
    ) -> None:
        """Register a dedicated WebSocket binary-frame route."""

        async def _ws_handler(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse(max_msg_size=256 * 1024 * 1024)
            await ws.prepare(request)
            stream = WebSocketBinaryStream(ws, self._codec)
            try:
                await handler(stream)
            finally:
                await ws.close()
            return ws

        self._app.router.add_get(path, _ws_handler)

    async def start(self) -> str:
        """Bind and start serving HTTP/WebSocket traffic; returns :attr:`url`."""
        if self._runner is not None:
            return self.url
        self._runner = web.AppRunner(self._app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self._host, self._port)
        await self._site.start()
        sockets = self._site._server.sockets  # type: ignore[union-attr]
        self._bound_port = int(sockets[0].getsockname()[1])
        if self._on_start is not None:
            self._on_start(self.url)
        return self.url

    async def close(self) -> None:
        """Stop serving and close all active 2-rank connections idempotently."""
        if self._on_close is not None:
            with contextlib.suppress(Exception):
                self._on_close()
            self._on_close = None
        conns = list(self._connections.values())
        self._connections.clear()
        tasks = list(self._connection_tasks.values())
        self._connection_tasks.clear()
        for conn in conns:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(conn.close, peer_dead=True)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._runner is not None:
            runner = self._runner
            self._runner = None
            self._site = None
            await runner.cleanup()
        self._bound_port = None

    async def __aenter__(self) -> HTTPServer:
        """Start the server on async context entry."""
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        """Close the server on async context exit."""
        del exc_type, exc, tb
        await self.close()


class HTTPClient:
    """Async and sync client negotiating RLinf :class:`Connection` or HTTP fallback."""

    def __init__(
        self,
        base_url: str,
        *,
        transport: TransportMode = "auto",
        codec: BinaryFrameCodec | None = None,
        timeout_s: float = 60.0,
        staging_ring_bytes: int = 4 * 1024 * 1024,
        coalesce_threshold_bytes: int = 256 * 1024,
        direct_threshold_bytes: int = 64 * 1024,
        local_device: torch.device | str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize the client for ``base_url`` without opening sockets yet."""
        if transport not in (
            "auto",
            "connection",
            "ws-stream",
            "http-frame",
            "http-json",
        ):
            raise ValueError(
                f"Unsupported transport mode {transport!r}; expected one of "
                "'auto', 'connection', 'ws-stream', 'http-frame', 'http-json'."
            )
        self._base_url = base_url.rstrip("/")
        self._requested_transport: TransportMode = transport
        self._negotiated_transport: str | None = (
            None if transport == "auto" else transport
        )
        self._codec = codec or BinaryFrameCodec()
        self._timeout_s = timeout_s
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._direct_threshold_bytes = direct_threshold_bytes
        self._local_device = (
            torch.device(local_device) if local_device is not None else None
        )
        self._headers = dict(headers) if headers else {}

        self._session: aiohttp.ClientSession | None = None
        self._conn: Connection | None = None
        self._conn_id: str | None = None
        self._conn_lock: asyncio.Lock | None = None
        self._ws_stream: WebSocketBinaryStream | None = None
        self._ws_lock: asyncio.Lock | None = None
        self._negotiate_lock: asyncio.Lock | None = None

        self._sync_loop: asyncio.AbstractEventLoop | None = None
        self._sync_thread: threading.Thread | None = None
        self._sync_lock = threading.Lock()

    @property
    def base_url(self) -> str:
        """Return the normalized target server URL."""
        return self._base_url

    @property
    def negotiated_transport(self) -> str | None:
        """Return the active transport mode (``None`` until first request in auto mode)."""
        return self._negotiated_transport

    @property
    def connection(self) -> Connection | None:
        """Return the underlying 2-rank :class:`Connection`, if active."""
        return self._conn

    def _ensure_locks(self) -> None:
        if self._conn_lock is None:
            self._conn_lock = asyncio.Lock()
        if self._ws_lock is None:
            self._ws_lock = asyncio.Lock()
        if self._negotiate_lock is None:
            self._negotiate_lock = asyncio.Lock()

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                limit=64,
                enable_cleanup_closed=True,
                force_close=False,
            )
            timeout = aiohttp.ClientTimeout(total=self._timeout_s)
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                headers=self._headers,
                trust_env=False,
            )
        return self._session

    def _resolve_outbound_ip(self) -> str:
        parsed = urlsplit(self._base_url)
        host = parsed.hostname or ""
        if host and host not in ("127.0.0.1", "localhost", "::1"):
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            family = socket.AF_INET6 if ":" in host else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_DGRAM)
            try:
                sock.connect((host, port))
                resolved = str(sock.getsockname()[0])
                if resolved:
                    return SocketStreamIO.resolve_local_ip(resolved)
            except OSError:
                pass
            finally:
                sock.close()
        return SocketStreamIO.resolve_local_ip("127.0.0.1")

    def _build_client_peer_spec(self) -> PeerSpec:
        accel_type, _ = AccelPlane.detect_host_ccl()
        if not AccelPlane.accelerator_available() or (
            self._local_device is not None and self._local_device.type == "cpu"
        ):
            accel_type = AcceleratorType.NO_ACCEL
        accel_model: str | None = None
        if accel_type != AcceleratorType.NO_ACCEL:
            with contextlib.suppress(Exception):
                accel_model = AcceleratorUtil.get_accelerator_model(accel_type)
        dev_uuid = (
            AccelPlane.device_uuid(
                self._local_device, init_if_needed=(self._local_device is not None)
            )
            if accel_type != AcceleratorType.NO_ACCEL
            else None
        )
        local_ip = self._resolve_outbound_ip()
        return PeerSpec(
            rank=1,
            name=f"http_cli_{os.getpid()}_{uuid.uuid4().hex[:8]}",
            ip=local_ip,
            host_id=SocketStreamIO.get_host_id(),
            pid=os.getpid(),
            accelerator_type=accel_type,
            accelerator_model=accel_model,
            device_uuid=dev_uuid,
        )

    async def _open_connection(self) -> Connection:
        session = await self._ensure_session()
        client_peer = self._build_client_peer_spec()
        url = f"{self._base_url}{HTTPServer.HANDSHAKE_PATH}"
        async with session.post(
            url, json={"client_peer": client_peer.to_wire_dict()}
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(
                    f"Connection handshake failed ({resp.status}): {text}"
                )
            data = await resp.json()

        conn_id = str(data["conn_id"])
        store_port = int(data["store_port"])
        spec = ConnectionSpec.from_wire_dict(data["spec"])
        parsed = urlsplit(self._base_url)
        connect_host = parsed.hostname or spec.master_addr
        timeout = timedelta(seconds=min(self._timeout_s, 15.0))
        try:
            store = await asyncio.to_thread(
                dist.TCPStore,
                host_name=connect_host,
                port=store_port,
                world_size=2,
                is_master=False,
                timeout=timeout,
                wait_for_workers=False,
            )
            conn = await asyncio.to_thread(
                Connection,
                spec,
                rank=1,
                store=store,
                timeout=timedelta(seconds=self._timeout_s),
                handshake_timeout=timeout,
                local_device=self._local_device,
                small_accel_inline_bytes=self._direct_threshold_bytes,
                require_contiguous=False,
                codec=self._codec,
                start_work_queues=False,
            )
        except Exception:
            with contextlib.suppress(Exception):
                async with session.delete(
                    f"{self._base_url}/__rlinf_connection__/{conn_id}"
                ) as _resp:
                    await _resp.release()
            raise
        self._conn = conn
        self._conn_id = conn_id
        return conn

    async def _open_ws_stream(self) -> WebSocketBinaryStream:
        session = await self._ensure_session()
        ws = await session.ws_connect(
            f"{self._base_url}{HTTPServer.WS_STREAM_PATH}",
            max_msg_size=256 * 1024 * 1024,
        )
        self._ws_stream = WebSocketBinaryStream(ws, self._codec)
        return self._ws_stream

    async def _ensure_transport(self) -> str:
        self._ensure_locks()
        if self._negotiated_transport is not None:
            if self._negotiated_transport == "connection" and self._conn is None:
                assert self._negotiate_lock is not None
                async with self._negotiate_lock:
                    if self._conn is None:
                        await self._open_connection()
            elif self._negotiated_transport == "ws-stream" and self._ws_stream is None:
                assert self._negotiate_lock is not None
                async with self._negotiate_lock:
                    if self._ws_stream is None:
                        await self._open_ws_stream()
            return self._negotiated_transport

        assert self._negotiate_lock is not None
        async with self._negotiate_lock:
            if self._negotiated_transport is not None:
                return self._negotiated_transport
            try:
                await self._open_connection()
                self._negotiated_transport = "connection"
                return "connection"
            except Exception:
                pass
            try:
                await self._open_ws_stream()
                self._negotiated_transport = "ws-stream"
                return "ws-stream"
            except Exception:
                pass
            session = await self._ensure_session()
            try:
                async with session.get(
                    f"{self._base_url}{HTTPServer.TRANSPORT_INFO_PATH}"
                ) as resp:
                    if resp.status == 200:
                        self._negotiated_transport = "http-frame"
                        return "http-frame"
            except Exception:
                pass
            self._negotiated_transport = "http-json"
            return "http-json"

    def _call_timeout(self, timeout_s: float | None) -> aiohttp.ClientTimeout | None:
        return aiohttp.ClientTimeout(total=timeout_s) if timeout_s is not None else None

    @staticmethod
    def _conn_rpc(conn: Connection, envelope: dict[str, Any]) -> Any:
        conn.send(envelope)
        return conn.recv()

    async def _reset_broken_connection(self) -> None:
        conn = self._conn
        conn_id = self._conn_id
        self._conn = None
        self._conn_id = None
        if conn is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(conn.close, peer_dead=True)
        if (
            conn_id is not None
            and self._session is not None
            and not self._session.closed
        ):
            with contextlib.suppress(Exception):
                async with self._session.delete(
                    f"{self._base_url}/__rlinf_connection__/{conn_id}"
                ) as _resp:
                    await _resp.release()

    async def _reset_broken_ws_stream(self) -> None:
        ws = self._ws_stream
        self._ws_stream = None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()

    async def post_frame(
        self,
        path: str,
        payload: Any,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Send an RPC payload over the negotiated transport and return the response."""
        mode = await self._ensure_transport()

        if mode == "connection":
            assert self._conn_lock is not None
            async with self._conn_lock:
                if self._conn is None:
                    await self._open_connection()
                assert self._conn is not None
                conn = self._conn
                envelope = {"path": path, "payload": payload}
                try:
                    rpc_coro = asyncio.to_thread(self._conn_rpc, conn, envelope)
                    reply = (
                        await asyncio.wait_for(rpc_coro, timeout=timeout_s)
                        if timeout_s is not None
                        else await rpc_coro
                    )
                except BaseException:
                    await self._reset_broken_connection()
                    raise
            if isinstance(reply, dict):
                if "__err__" in reply:
                    raise RuntimeError(
                        f"Remote RPC {path!r} failed: {reply['__err__']}"
                    )
                if "__ok__" in reply:
                    return reply["__ok__"]
            return reply

        if mode == "ws-stream":
            assert self._ws_lock is not None
            async with self._ws_lock:
                if self._ws_stream is None:
                    await self._open_ws_stream()
                assert self._ws_stream is not None
                ws_stream = self._ws_stream
                try:
                    if timeout_s is not None:
                        deadline = time.monotonic() + timeout_s
                        await asyncio.wait_for(
                            ws_stream.send({"path": path, "payload": payload}),
                            timeout=max(0.001, deadline - time.monotonic()),
                        )
                        reply = await asyncio.wait_for(
                            ws_stream.recv(),
                            timeout=max(0.001, deadline - time.monotonic()),
                        )
                    else:
                        await ws_stream.send({"path": path, "payload": payload})
                        reply = await ws_stream.recv()
                except BaseException:
                    await self._reset_broken_ws_stream()
                    raise
            if isinstance(reply, dict):
                if "__err__" in reply:
                    raise RuntimeError(
                        f"Remote RPC {path!r} failed: {reply['__err__']}"
                    )
                if "__ok__" in reply:
                    return reply["__ok__"]
            return reply

        if mode == "http-json":
            return await self.post_json(
                path,
                HTTPServer.to_json_compatible(payload),
                timeout_s=timeout_s,
            )

        session = await self._ensure_session()
        url = f"{self._base_url}{path}"
        with self._codec.encode_frame(
            payload,
            ring=self._send_ring,
            coalesce_threshold=self._coalesce_threshold_bytes,
        ) as frame:
            body = (
                bytes(frame.chunks[0])
                if frame.is_contiguous
                else b"".join(bytes(c) for c in frame.chunks)
            )
        async with session.post(
            url,
            data=body,
            headers={"Content-Type": BinaryFrameCodec.CONTENT_TYPE},
            timeout=self._call_timeout(timeout_s),
        ) as resp:
            if resp.status >= 400:
                text = await resp.text()
                raise TransportError(
                    f"HTTP frame POST {url} failed ({resp.status}): {text}",
                    status=resp.status,
                    body=text,
                )
            ct = (resp.content_type or "").lower()
            if ct == BinaryFrameCodec.CONTENT_TYPE:
                raw = await resp.read()
                return self._codec.decode(bytearray(raw))
            return await resp.json()

    async def post_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        params: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a standard JSON HTTP POST request."""
        session = await self._ensure_session()
        url = f"{self._base_url}{path}"
        async with session.post(
            url,
            json=payload,
            params=params,
            timeout=self._call_timeout(timeout_s),
        ) as resp:
            if resp.status >= 400:
                text = await resp.text()
                raise TransportError(
                    f"HTTP JSON POST {url} failed ({resp.status}): {text}",
                    status=resp.status,
                    body=text,
                )
            return await resp.json()

    async def get_json(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a standard JSON HTTP GET request."""
        session = await self._ensure_session()
        url = f"{self._base_url}{path}"
        async with session.get(
            url,
            params=params,
            timeout=self._call_timeout(timeout_s),
        ) as resp:
            if resp.status >= 400:
                text = await resp.text()
                raise TransportError(
                    f"HTTP JSON GET {url} failed ({resp.status}): {text}",
                    status=resp.status,
                    body=text,
                )
            return await resp.json()

    async def delete_json(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a standard JSON HTTP DELETE request."""
        session = await self._ensure_session()
        url = f"{self._base_url}{path}"
        async with session.delete(
            url,
            params=params,
            timeout=self._call_timeout(timeout_s),
        ) as resp:
            if resp.status >= 400:
                text = await resp.text()
                raise TransportError(
                    f"HTTP JSON DELETE {url} failed ({resp.status}): {text}",
                    status=resp.status,
                    body=text,
                )
            return await resp.json()

    async def open_ws_stream(self, path: str) -> WebSocketBinaryStream:
        """Open a dedicated WebSocket binary stream at ``path``."""
        session = await self._ensure_session()
        ws = await session.ws_connect(
            f"{self._base_url}{path}",
            max_msg_size=256 * 1024 * 1024,
        )
        return WebSocketBinaryStream(ws, self._codec)

    async def close(self) -> None:
        """Close the active connection, WebSocket, and aiohttp session idempotently."""
        conn = self._conn
        conn_id = self._conn_id
        self._conn = None
        self._conn_id = None
        if conn is not None:
            sent_close = False
            try:
                await asyncio.to_thread(conn.send, {"__close__": True})
                sent_close = True
            except Exception:
                sent_close = False
            # Close concurrently with the server's _serve_connection finally block
            # before any HTTP DELETE so collective CCL shutdowns never deadlock.
            with contextlib.suppress(Exception):
                await asyncio.to_thread(conn.close, peer_dead=not sent_close)
            if (
                not sent_close
                and conn_id is not None
                and self._session is not None
                and not self._session.closed
            ):
                with contextlib.suppress(Exception):
                    async with self._session.delete(
                        f"{self._base_url}/__rlinf_connection__/{conn_id}"
                    ) as _resp:
                        await _resp.release()

        if self._ws_stream is not None:
            ws = self._ws_stream
            self._ws_stream = None
            with contextlib.suppress(Exception):
                await ws.close()

        if self._session is not None:
            session = self._session
            self._session = None
            if not session.closed:
                await session.close()

    async def __aenter__(self) -> HTTPClient:
        """Return self on async context entry."""
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        """Close the client on async context exit."""
        del exc_type, exc, tb
        await self.close()

    # ------------------------------------------------------------------
    # Synchronous facade backed by a lazily started background event loop
    # ------------------------------------------------------------------

    def _ensure_sync_loop(self) -> asyncio.AbstractEventLoop:
        with self._sync_lock:
            if self._sync_loop is None or self._sync_loop.is_closed():
                loop = asyncio.new_event_loop()
                ready = threading.Event()

                def _run() -> None:
                    asyncio.set_event_loop(loop)
                    ready.set()
                    loop.run_forever()

                thread = threading.Thread(
                    target=_run, name="rlinf-http-client-loop", daemon=True
                )
                thread.start()
                ready.wait()
                self._sync_loop = loop
                self._sync_thread = thread
            return self._sync_loop

    def _run_sync(self, coro: Awaitable[Any]) -> Any:
        loop = self._ensure_sync_loop()
        return asyncio.run_coroutine_threadsafe(coro, loop).result()

    def post_frame_sync(self, path: str, payload: Any) -> Any:
        """Synchronous wrapper for :meth:`post_frame`."""
        return self._run_sync(self.post_frame(path, payload))

    def post_json_sync(self, path: str, payload: dict[str, Any]) -> Any:
        """Synchronous wrapper for :meth:`post_json`."""
        return self._run_sync(self.post_json(path, payload))

    def get_json_sync(self, path: str) -> Any:
        """Synchronous wrapper for :meth:`get_json`."""
        return self._run_sync(self.get_json(path))

    def delete_json_sync(self, path: str) -> Any:
        """Synchronous wrapper for :meth:`delete_json`."""
        return self._run_sync(self.delete_json(path))

    def close_sync(self) -> None:
        """Synchronously close the client and stop any background event loop."""
        with self._sync_lock:
            loop = self._sync_loop
            thread = self._sync_thread
            self._sync_loop = None
            self._sync_thread = None
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(self.close(), loop).result(timeout=5.0)
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
            loop.close()
        elif self._conn is not None:
            conn = self._conn
            self._conn = None
            conn.close(peer_dead=False)

    def __enter__(self) -> HTTPClient:
        """Return self on sync context entry."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the client on sync context exit."""
        del exc_type, exc, tb
        self.close_sync()

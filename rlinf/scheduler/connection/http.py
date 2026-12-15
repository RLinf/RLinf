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
import inspect
import itertools
import json
import logging
import os
import socket
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any, ClassVar, Literal
from urllib.parse import urlsplit

import aiohttp
import numpy as np
import torch
import torch.distributed as dist
from aiohttp import web

from ..hardware import AcceleratorType
from ..trace import emit_scheduler_trace
from ..transport import (
    AccelPlane,
    BinaryFrameCodec,
    SocketStreamIO,
    StagingRingBuffer,
    TransportError,
)
from .connection import Connection
from .spec import ConnectionSpec, PeerSpec

logger = logging.getLogger(__name__)


FrameHandler = Callable[[Any], Awaitable[Any]]
TransportMode = Literal["auto", "connection", "ws-stream", "http-frame", "http-json"]


class RPCError(RuntimeError):
    """Transport-agnostic application RPC error with an HTTP-style status code."""

    def __init__(self, status: int, message: str) -> None:
        """Create an RPC error carrying an HTTP-style ``status`` and ``message``."""
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)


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

    async def close(self, *, timeout_s: float = 0.5) -> None:
        """Close the underlying WebSocket connection with a bounded close handshake."""
        with contextlib.suppress(TimeoutError, asyncio.TimeoutError):
            await asyncio.wait_for(self._ws.close(), timeout=timeout_s)


class HTTPServer:
    """Async HTTP/WebSocket gateway that upgrades RLinf clients to :class:`Connection`."""

    TRANSPORT_INFO_PATH: ClassVar[str] = "/__rlinf_transport__"
    HANDSHAKE_PATH: ClassVar[str] = "/__rlinf_connection__/handshake"
    CONN_CLOSE_PATH: ClassVar[str] = "/__rlinf_connection__/{conn_id}"
    WS_STREAM_PATH: ClassVar[str] = "/__rlinf_stream__"
    WS_CLOSE_TIMEOUT_S: ClassVar[float] = 0.5
    BYTES_TAG: ClassVar[str] = "__rlinf_bytes_b64__"
    TENSOR_TAG: ClassVar[str] = "__rlinf_tensor__"
    NDARRAY_TAG: ClassVar[str] = "__rlinf_ndarray__"
    TUPLE_TAG: ClassVar[str] = "__rlinf_tuple__"
    JSON_TAGGED_HEADER: ClassVar[str] = "X-RLinf-JSON-Tagged"
    RPC_ERROR_HEADER: ClassVar[str] = "X-RLinf-RPC-Error"
    _server_counter: ClassVar[itertools.count] = itertools.count(1)
    _tcpstore_supports_use_libuv: ClassVar[bool] = True

    @classmethod
    def _create_tcp_store(
        cls,
        *,
        host_name: str,
        port: int,
        world_size: int,
        is_master: bool,
        timeout: timedelta,
        wait_for_workers: bool = False,
    ) -> dist.TCPStore:
        """Create a ``TCPStore`` preferring ``use_libuv=False`` to avoid libuv stalls."""
        if cls._tcpstore_supports_use_libuv:
            try:
                return dist.TCPStore(
                    host_name=host_name,
                    port=port,
                    world_size=world_size,
                    is_master=is_master,
                    timeout=timeout,
                    wait_for_workers=wait_for_workers,
                    use_libuv=False,
                )
            except TypeError:
                cls._tcpstore_supports_use_libuv = False
        return dist.TCPStore(
            host_name=host_name,
            port=port,
            world_size=world_size,
            is_master=is_master,
            timeout=timeout,
            wait_for_workers=wait_for_workers,
        )

    @classmethod
    def to_json_compatible(
        cls,
        obj: Any,
        *,
        tag_bytes: bool = False,
        tag_tensors: bool = False,
    ) -> Any:
        """Convert tensors, arrays, and raw bytes into JSON-serializable values.

        When ``tag_bytes=True``, raw byte payloads are wrapped in a single-key
        tagged object. When ``tag_tensors=True``, ``torch.Tensor``,
        ``np.ndarray``, and ``tuple`` values are also tagged so RLinf clients
        restore exact dtypes, shapes, and container types losslessly while
        external plain-JSON peers continue receiving standard JSON.
        """
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, torch.Tensor):
            if tag_tensors:
                t = obj.detach().cpu().contiguous()
                dtype_name = BinaryFrameCodec.dtype_to_wire_name(t.dtype)
                if t.numel() == 0:
                    raw_b = b""
                else:
                    _, mv = BinaryFrameCodec.tensor_to_byte_view(t)
                    raw_b = bytes(mv)
                return {
                    cls.TENSOR_TAG: {
                        "dtype": dtype_name,
                        "shape": list(t.shape),
                        "data": base64.b64encode(raw_b).decode("ascii"),
                    }
                }
            return obj.detach().cpu().tolist()
        if isinstance(obj, np.ndarray):
            if tag_tensors and not obj.dtype.hasobject:
                orig_shape = list(obj.shape)
                arr = np.ascontiguousarray(obj)
                raw_b = (
                    b""
                    if arr.nbytes == 0
                    else bytes(memoryview(arr.reshape(-1)).cast("B"))
                )
                return {
                    cls.NDARRAY_TAG: {
                        "dtype": BinaryFrameCodec._encode_numpy_dtype(obj.dtype),
                        "shape": orig_shape,
                        "data": base64.b64encode(raw_b).decode("ascii"),
                    }
                }
            return obj.tolist()
        if isinstance(obj, (bytes, bytearray, memoryview)):
            encoded = base64.b64encode(bytes(obj)).decode("ascii")
            return {cls.BYTES_TAG: encoded} if tag_bytes else encoded
        if isinstance(obj, dict):
            return {
                str(k): cls.to_json_compatible(
                    v, tag_bytes=tag_bytes, tag_tensors=tag_tensors
                )
                for k, v in obj.items()
            }
        if isinstance(obj, tuple):
            items = [
                cls.to_json_compatible(v, tag_bytes=tag_bytes, tag_tensors=tag_tensors)
                for v in obj
            ]
            return {cls.TUPLE_TAG: items} if tag_tensors else items
        if isinstance(obj, list):
            return [
                cls.to_json_compatible(v, tag_bytes=tag_bytes, tag_tensors=tag_tensors)
                for v in obj
            ]
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {
                f.name: cls.to_json_compatible(
                    getattr(obj, f.name),
                    tag_bytes=tag_bytes,
                    tag_tensors=tag_tensors,
                )
                for f in dataclasses.fields(obj)
            }
        return obj

    @classmethod
    def from_json_compatible(cls, obj: Any) -> Any:
        """Decode tagged binary, tensor, ndarray, and tuple markers from JSON."""
        if isinstance(obj, dict):
            if len(obj) == 1:
                if cls.BYTES_TAG in obj and isinstance(obj[cls.BYTES_TAG], str):
                    return base64.b64decode(obj[cls.BYTES_TAG])
                if cls.TENSOR_TAG in obj and isinstance(obj[cls.TENSOR_TAG], dict):
                    desc = obj[cls.TENSOR_TAG]
                    dtype = BinaryFrameCodec.wire_name_to_dtype(str(desc["dtype"]))
                    raw = base64.b64decode(str(desc["data"]))
                    shape = BinaryFrameCodec._validate_shape_and_nbytes(
                        desc["shape"], dtype.itemsize, len(raw)
                    )
                    if not raw:
                        return torch.empty(shape, dtype=dtype)
                    buf = bytearray(raw)
                    return BinaryFrameCodec.tensor_from_buffer(
                        buf, dtype=dtype, shape=shape, offset=0, nbytes=len(buf)
                    )
                if cls.NDARRAY_TAG in obj and isinstance(obj[cls.NDARRAY_TAG], dict):
                    desc = obj[cls.NDARRAY_TAG]
                    dtype = BinaryFrameCodec._decode_numpy_dtype(desc["dtype"])
                    if dtype.hasobject or dtype.itemsize <= 0:
                        raise ValueError(
                            f"JSON ndarray tag refuses unsupported dtype {dtype!r}."
                        )
                    raw = base64.b64decode(str(desc["data"]))
                    shape = BinaryFrameCodec._validate_shape_and_nbytes(
                        desc["shape"], dtype.itemsize, len(raw)
                    )
                    if not raw:
                        return np.empty(shape, dtype=dtype)
                    return np.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
                if cls.TUPLE_TAG in obj and isinstance(obj[cls.TUPLE_TAG], list):
                    return tuple(
                        cls.from_json_compatible(v) for v in obj[cls.TUPLE_TAG]
                    )
            return {k: cls.from_json_compatible(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [cls.from_json_compatible(v) for v in obj]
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
        max_pending_handshakes: int = 16,
        on_start: Callable[[str], Any] | None = None,
        on_close: Callable[[], Any] | None = None,
    ) -> None:
        """Initialize the HTTP server without binding a socket yet."""
        self._server_id = f"http-srv-{next(HTTPServer._server_counter)}"
        self._host = host
        self._port = port
        self._codec = codec or BinaryFrameCodec()
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._direct_threshold_bytes = direct_threshold_bytes
        self._explicit_local_device = (
            torch.device(local_device) if local_device is not None else None
        )
        self._local_device = self._explicit_local_device or AccelPlane.current_device(
            init_if_needed=False
        )
        self._connection_timeout_s = connection_timeout_s
        self._max_pending_handshakes = max(1, int(max_pending_handshakes))
        self._preparing_handshakes: int = 0
        self._handshake_executor: ThreadPoolExecutor | None = None
        self._on_start = on_start
        self._on_close = on_close

        self._host_id = SocketStreamIO.get_host_id()
        self._frame_routes: dict[str, FrameHandler] = {}
        self._connections: dict[str, Connection] = {}
        self._connection_tasks: dict[str, asyncio.Task[None]] = {}
        self._connection_cancel_events: dict[str, threading.Event] = {}
        self._connection_detach_readers: dict[str, Callable[[], None]] = {}
        self._open_traced_conns: set[str] = set()
        self._ws_connections: dict[str, web.WebSocketResponse] = {}
        self._open_traced_ws: set[str] = set()
        self._ws_counter = itertools.count(1)
        self._app = web.Application(client_max_size=client_max_size)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._bound_port: int | None = None
        self._started = False
        self._closed = False
        self._start_lock: asyncio.Lock | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._close_trace_emitted = False
        self._trace_lock = threading.Lock()
        self._register_builtin_routes()

    def _emit_conn_open(self, conn_id: str) -> bool:
        with self._trace_lock:
            if self._closed or self._close_trace_emitted:
                return False
            self._open_traced_conns.add(conn_id)
            emit_scheduler_trace(
                "http_conn_open", server_id=self._server_id, conn_id=conn_id
            )
            return True

    def _emit_conn_close(self, conn_id: str) -> None:
        with self._trace_lock:
            if conn_id in self._open_traced_conns:
                self._open_traced_conns.discard(conn_id)
                emit_scheduler_trace(
                    "http_conn_close", server_id=self._server_id, conn_id=conn_id
                )

    def _emit_ws_open(self, ws_id: str) -> bool:
        with self._trace_lock:
            if self._closed or self._close_trace_emitted:
                return False
            self._open_traced_ws.add(ws_id)
            emit_scheduler_trace("http_ws_open", server_id=self._server_id, ws_id=ws_id)
            return True

    def _emit_ws_close(self, ws_id: str) -> None:
        with self._trace_lock:
            if ws_id in self._open_traced_ws:
                self._open_traced_ws.discard(ws_id)
                emit_scheduler_trace(
                    "http_ws_close", server_id=self._server_id, ws_id=ws_id
                )

    def _finalize_server_close_traces(self) -> None:
        with self._trace_lock:
            for conn_id in sorted(self._open_traced_conns):
                emit_scheduler_trace(
                    "http_conn_close", server_id=self._server_id, conn_id=conn_id
                )
            self._open_traced_conns.clear()
            for ws_id in sorted(self._open_traced_ws):
                emit_scheduler_trace(
                    "http_ws_close", server_id=self._server_id, ws_id=ws_id
                )
            self._open_traced_ws.clear()
            if not self._close_trace_emitted:
                emit_scheduler_trace("http_server_close", server_id=self._server_id)
                self._close_trace_emitted = True

    @staticmethod
    async def _close_ws_bounded(ws: web.WebSocketResponse) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(ws.close(), timeout=HTTPServer.WS_CLOSE_TIMEOUT_S)

    @staticmethod
    def _close_tcp_site_sync(site: web.TCPSite) -> None:
        server = getattr(site, "_server", None)
        if server is None:
            return
        sockets = list(getattr(server, "sockets", None) or ())
        with contextlib.suppress(Exception):
            server.close()
        for sock in sockets:
            with contextlib.suppress(Exception):
                sock.close()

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
        display_host = (
            "127.0.0.1"
            if self._host in ("0.0.0.0", "")
            else "::1"
            if self._host == "::"
            else self._host
        )
        if ":" in display_host and not display_host.startswith("["):
            display_host = f"[{display_host}]"
        return f"http://{display_host}:{self.port}"

    def _resolve_local_device(self) -> torch.device | None:
        if self._explicit_local_device is not None:
            return self._explicit_local_device
        cur = AccelPlane.current_device(init_if_needed=False)
        if cur is not None:
            self._local_device = cur
        return self._local_device

    def _build_local_peer_spec(
        self,
        advertised_ip: str,
        *,
        local_device: torch.device | None = None,
    ) -> PeerSpec:
        accel_type, _ = AccelPlane.detect_host_ccl()
        if accel_type != AcceleratorType.NO_ACCEL:
            AccelPlane.apply_default_ccl_env()
        effective_dev = local_device if local_device is not None else self._local_device
        if not AccelPlane.accelerator_available() or (
            effective_dev is not None and effective_dev.type == "cpu"
        ):
            accel_type = AcceleratorType.NO_ACCEL
        accel_model = AccelPlane.get_accelerator_model(accel_type)
        dev_uuid = (
            AccelPlane.single_device_uuid(effective_dev)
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
            "json_tagged": True,
            "handshake_path": self.HANDSHAKE_PATH,
            "ws_stream_path": self.WS_STREAM_PATH,
        }

    def _register_builtin_routes(self) -> None:
        async def _transport_info(_request: web.Request) -> web.Response:
            return web.json_response(self.transport_capabilities())

        async def _handshake(request: web.Request) -> web.Response:
            if self._closed:
                return web.json_response(
                    {"error": "HTTPServer is shutting down."}, status=503
                )
            pending_count = (
                self._preparing_handshakes
                + len(self._connection_tasks)
                - len(self._connections)
            )
            if pending_count >= self._max_pending_handshakes:
                return web.json_response(
                    {"error": "Too many concurrent connection handshakes."}, status=503
                )
            body = await request.json()
            if self._closed:
                return web.json_response(
                    {"error": "HTTPServer is shutting down."}, status=503
                )
            pending_count = (
                self._preparing_handshakes
                + len(self._connection_tasks)
                - len(self._connections)
            )
            if pending_count >= self._max_pending_handshakes:
                return web.json_response(
                    {"error": "Too many concurrent connection handshakes."}, status=503
                )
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
            handshake_timeout = timedelta(
                seconds=min(max(self._connection_timeout_s, 5.0), 15.0)
            )

            effective_device = self._resolve_local_device()

            def _prepare_handshake() -> tuple[PeerSpec, dist.TCPStore]:
                srv_peer = self._build_local_peer_spec(
                    advertised_ip, local_device=effective_device
                )
                tcp_store = self._create_tcp_store(
                    host_name=store_bind,
                    port=0,
                    world_size=2,
                    is_master=True,
                    timeout=handshake_timeout,
                    wait_for_workers=False,
                )
                return srv_peer, tcp_store

            loop = asyncio.get_running_loop()
            self._preparing_handshakes += 1
            try:
                server_peer, store = await loop.run_in_executor(
                    self._get_handshake_executor(), _prepare_handshake
                )
            finally:
                self._preparing_handshakes = max(0, self._preparing_handshakes - 1)
            if self._closed:
                del store
                return web.json_response(
                    {"error": "HTTPServer is shutting down."}, status=503
                )
            store_port = int(store.port)
            spec = ConnectionSpec(
                name=f"rlinf_http_{conn_id}",
                peers=(server_peer, client_peer),
                master_addr=advertised_ip,
                master_port=store_port,
            )
            cancel_event = threading.Event()
            self._connection_cancel_events[conn_id] = cancel_event
            task = asyncio.create_task(
                self._serve_connection(
                    conn_id,
                    spec,
                    store,
                    io_timeout,
                    handshake_timeout,
                    cancel_event,
                    local_device=effective_device,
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
            cancel_event = self._connection_cancel_events.get(conn_id)
            if cancel_event is not None:
                cancel_event.set()
            # Detach any event-loop epoll reader synchronously BEFORE aborting or
            # closing the underlying socket FD so a reused FD never sees a stale key.
            detach = self._connection_detach_readers.pop(conn_id, None)
            if detach is not None:
                detach()
            conn = self._connections.pop(conn_id, None)
            # Keep conn_id in _connection_tasks until _serve_connection's finally
            # removes it so HTTPServer.close() never misses an active teardown.
            task = self._connection_tasks.get(conn_id)
            if task is not None and not task.done():
                task.cancel()
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.abort_local("DELETE /__rlinf_connection__")
            if task is not None and not task.done():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            if conn is not None:
                await asyncio.to_thread(conn.close, peer_dead=True)
            return web.json_response({"closed": True})

        async def _ws_stream(request: web.Request) -> web.WebSocketResponse:
            if self._closed:
                raise web.HTTPServiceUnavailable(text="HTTPServer is shutting down.")
            ws = web.WebSocketResponse(
                timeout=self.WS_CLOSE_TIMEOUT_S, max_msg_size=256 * 1024 * 1024
            )
            await ws.prepare(request)
            ws_id = f"ws-{next(self._ws_counter)}"
            if not self._emit_ws_open(ws_id):
                await self._close_ws_bounded(ws)
                return ws
            self._ws_connections[ws_id] = ws
            stream = WebSocketBinaryStream(ws, self._codec)
            try:
                while True:
                    try:
                        envelope = await stream.recv()
                    except EOFError:
                        break
                    try:
                        if not isinstance(envelope, dict) or "path" not in envelope:
                            await stream.send(
                                {"__err__": "Malformed WebSocket RPC envelope."}
                            )
                            continue
                        path = str(envelope["path"])
                        handler = self._frame_routes.get(path)
                        if handler is None:
                            await stream.send(
                                {
                                    "__err__": f"Unknown route {path!r}.",
                                    "__status__": 404,
                                }
                            )
                            continue
                        try:
                            result = await handler(envelope.get("payload"))
                        except RPCError as exc:
                            await stream.send(
                                {"__err__": exc.message, "__status__": exc.status}
                            )
                        except web.HTTPException as exc:
                            await stream.send(
                                {
                                    "__err__": exc.text or exc.reason,
                                    "__status__": exc.status,
                                }
                            )
                        except Exception as exc:
                            await stream.send({"__err__": str(exc)})
                        else:
                            await stream.send({"__ok__": result})
                    except (
                        ConnectionResetError,
                        aiohttp.ClientConnectionResetError,
                        EOFError,
                    ):
                        break
            finally:
                self._ws_connections.pop(ws_id, None)
                try:
                    ws_loop = self._loop
                    if ws_loop is not None and not ws_loop.is_closed():
                        await self._close_ws_bounded(ws)
                finally:
                    self._emit_ws_close(ws_id)
            return ws

        self._app.router.add_get(self.TRANSPORT_INFO_PATH, _transport_info)
        self._app.router.add_post(self.HANDSHAKE_PATH, _handshake)
        self._app.router.add_delete(self.CONN_CLOSE_PATH, _close_connection)
        self._app.router.add_get(self.WS_STREAM_PATH, _ws_stream)

    def _get_handshake_executor(self) -> ThreadPoolExecutor:
        if self._handshake_executor is None:
            self._handshake_executor = ThreadPoolExecutor(
                max_workers=self._max_pending_handshakes,
                thread_name_prefix="rlinf-http-hs",
            )
        return self._handshake_executor

    async def _serve_connection(
        self,
        conn_id: str,
        spec: ConnectionSpec,
        store: dist.Store,
        timeout: timedelta,
        handshake_timeout: timedelta,
        cancelled: threading.Event,
        *,
        local_device: torch.device | None = None,
    ) -> None:
        conn_box: list[Connection | None] = [None]
        peer_dead = False
        opened_traced = False
        effective_device = (
            local_device if local_device is not None else self._local_device
        )

        def _create_conn() -> Connection:
            created = Connection(
                spec,
                rank=0,
                store=store,
                timeout=timeout,
                handshake_timeout=handshake_timeout,
                local_device=effective_device,
                small_accel_inline_bytes=self._direct_threshold_bytes,
                require_contiguous=False,
                codec=self._codec,
                start_work_queues=False,
                abort_event=cancelled,
                allow_pickle=False,
            )
            # Record in conn_box BEFORE returning so even if the awaiting task
            # is cancelled before asyncio resumes, finally: closes created.
            conn_box[0] = created
            if cancelled.is_set():
                conn_box[0] = None
                with contextlib.suppress(Exception):
                    created.close(peer_dead=True)
                raise RuntimeError(f"Connection {conn_id} cancelled during handshake.")
            return created

        loop = asyncio.get_running_loop()
        try:
            if self._closed or cancelled.is_set():
                peer_dead = True
                return
            conn = await loop.run_in_executor(
                self._get_handshake_executor(), _create_conn
            )
            if self._closed or cancelled.is_set():
                peer_dead = True
                return
            if not self._emit_conn_open(conn_id):
                peer_dead = True
                return
            self._connections[conn_id] = conn
            opened_traced = True

            async def _wait_next_recv_readable() -> None:
                sock_fut: asyncio.Future[socket.socket | None] = loop.create_future()

                def _on_socket_ready(sock_or_none: Any | None) -> None:
                    def _resolve() -> None:
                        if not sock_fut.done():
                            sock_fut.set_result(sock_or_none)

                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(_resolve)

                sock, closed, ch_id = conn.register_next_recv_socket_callback(
                    _on_socket_ready
                )
                if closed:
                    raise EOFError("Connection transport closed.")
                if sock is None:
                    try:
                        sock = await sock_fut
                    finally:
                        conn.unregister_recv_socket_callback(ch_id, _on_socket_ready)
                    if sock is None:
                        raise EOFError("Connection transport closed.")
                if self._closed or cancelled.is_set():
                    raise EOFError("Connection transport closed.")
                fd = sock.fileno()
                if fd < 0:
                    raise EOFError("Connection socket closed.")
                ready_fut: asyncio.Future[None] = loop.create_future()
                reader_installed = False

                def _remove_reader_once() -> None:
                    nonlocal reader_installed
                    if reader_installed:
                        reader_installed = False
                        if (
                            self._connection_detach_readers.get(conn_id)
                            is _remove_reader_once
                        ):
                            self._connection_detach_readers.pop(conn_id, None)
                        with contextlib.suppress(Exception):
                            loop.remove_reader(fd)

                def _on_readable() -> None:
                    _remove_reader_once()
                    if not ready_fut.done():
                        ready_fut.set_result(None)

                loop.add_reader(fd, _on_readable)
                reader_installed = True
                self._connection_detach_readers[conn_id] = _remove_reader_once
                try:
                    await ready_fut
                finally:
                    _remove_reader_once()

            while True:
                await _wait_next_recv_readable()
                req = await asyncio.to_thread(conn.recv)
                if not isinstance(req, dict) or req.get("__close__"):
                    break
                path = str(req.get("path", ""))
                handler = self._frame_routes.get(path)
                if handler is None:
                    await asyncio.to_thread(
                        conn.send,
                        {"__err__": f"Unknown route {path!r}.", "__status__": 404},
                    )
                    continue
                try:
                    result = await handler(req.get("payload"))
                except RPCError as exc:
                    await asyncio.to_thread(
                        conn.send, {"__err__": exc.message, "__status__": exc.status}
                    )
                except web.HTTPException as exc:
                    await asyncio.to_thread(
                        conn.send,
                        {
                            "__err__": exc.text or exc.reason,
                            "__status__": exc.status,
                        },
                    )
                except Exception as exc:
                    await asyncio.to_thread(conn.send, {"__err__": str(exc)})
                else:
                    await asyncio.to_thread(conn.send, {"__ok__": result})
        except asyncio.CancelledError:
            cancelled.set()
            peer_dead = True
        except (EOFError, ConnectionError, OSError, TransportError):
            peer_dead = True
        except Exception as exc:
            peer_dead = True
            if not self._closed and not cancelled.is_set():
                logger.warning(
                    "HTTPServer connection %s closed on unexpected error: %s",
                    conn_id,
                    exc,
                )
        finally:
            cancelled.set()
            detach = self._connection_detach_readers.pop(conn_id, None)
            if detach is not None:
                detach()
            self._connection_cancel_events.pop(conn_id, None)
            self._connections.pop(conn_id, None)
            conn_to_close = conn_box[0]
            conn_box[0] = None
            try:
                if conn_to_close is not None:
                    if loop.is_closed():
                        with contextlib.suppress(Exception):
                            conn_to_close.close(peer_dead=True)
                    else:
                        close_fut = asyncio.ensure_future(
                            asyncio.to_thread(conn_to_close.close, peer_dead=peer_dead)
                        )
                        while not close_fut.done():
                            try:
                                await asyncio.shield(close_fut)
                            except asyncio.CancelledError:
                                continue
                            except Exception:
                                break
            finally:
                if opened_traced:
                    self._emit_conn_close(conn_id)
                self._connection_tasks.pop(conn_id, None)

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
            tagged_json = (
                not is_frame and request.headers.get(self.JSON_TAGGED_HEADER) == "1"
            )
            try:
                if is_frame:
                    raw = await request.read()
                    payload = self._codec.decode(bytearray(raw))
                else:
                    raw_json = await request.json() if request.can_read_body else {}
                    payload = self.from_json_compatible(raw_json)
            except (ValueError, KeyError, TypeError) as exc:
                return web.json_response({"error": str(exc)}, status=400)

            try:
                result = await handler(payload)
            except RPCError as exc:
                return web.json_response(
                    {"error": exc.message},
                    status=exc.status,
                    headers={self.RPC_ERROR_HEADER: "1"},
                )

            if not is_frame:
                return web.json_response(
                    self.to_json_compatible(
                        result, tag_bytes=tagged_json, tag_tensors=tagged_json
                    )
                )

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
            if self._closed:
                raise web.HTTPServiceUnavailable(text="HTTPServer is shutting down.")
            ws = web.WebSocketResponse(
                timeout=self.WS_CLOSE_TIMEOUT_S, max_msg_size=256 * 1024 * 1024
            )
            await ws.prepare(request)
            ws_id = f"ws-{next(self._ws_counter)}"
            if not self._emit_ws_open(ws_id):
                await self._close_ws_bounded(ws)
                return ws
            self._ws_connections[ws_id] = ws
            stream = WebSocketBinaryStream(ws, self._codec)
            try:
                await handler(stream)
            finally:
                self._ws_connections.pop(ws_id, None)
                try:
                    ws_loop = self._loop
                    if ws_loop is not None and not ws_loop.is_closed():
                        await self._close_ws_bounded(ws)
                finally:
                    self._emit_ws_close(ws_id)
            return ws

        self._app.router.add_get(path, _ws_handler)

    async def start(self) -> str:
        """Bind and start serving HTTP/WebSocket traffic; returns :attr:`url`."""
        if self._closed:
            raise RuntimeError("HTTPServer has been closed and cannot be restarted.")
        if self._started:
            return self.url
        if self._start_lock is None:
            self._start_lock = asyncio.Lock()
        async with self._start_lock:
            if self._closed:
                raise RuntimeError(
                    "HTTPServer has been closed and cannot be restarted."
                )
            if self._started:
                return self.url
            runner = web.AppRunner(self._app, access_log=None)
            site: web.TCPSite | None = None
            on_start_ran = False
            try:
                await runner.setup()
                if self._closed:
                    raise RuntimeError("HTTPServer was closed during start.")
                site = web.TCPSite(runner, self._host, self._port)
                await site.start()
                if self._closed:
                    raise RuntimeError("HTTPServer was closed during start.")
                sockets = site._server.sockets  # type: ignore[union-attr]
                bound_port = int(sockets[0].getsockname()[1])
                self._loop = asyncio.get_running_loop()
                self._runner = runner
                self._site = site
                self._bound_port = bound_port
                if self._on_start is not None:
                    res = self._on_start(self.url)
                    if inspect.isawaitable(res):
                        await res
                    on_start_ran = True
                if self._closed:
                    raise RuntimeError("HTTPServer was closed during start.")
                self._started = True
            except BaseException:
                self._started = False
                try:
                    if on_start_ran and self._on_close is not None:
                        cb = self._on_close
                        self._on_close = None
                        with contextlib.suppress(Exception):
                            res = cb()
                            if inspect.isawaitable(res):
                                await res
                    # Stop accepting new connections first, then detach epoll readers
                    # and stop connection tasks before closing sockets.
                    if site is not None:
                        self._site = None
                        with contextlib.suppress(Exception):
                            await site.stop()
                    rollback_conns: list[Connection] = []
                    try:
                        while (
                            self._connections
                            or self._ws_connections
                            or self._connection_tasks
                            or self._connection_cancel_events
                        ):
                            await self._drain_active_connections(
                                "HTTPServer start failed", rollback_conns
                            )
                        self._runner = None
                        self._site = None
                        self._bound_port = None
                        self._loop = None
                        with contextlib.suppress(Exception):
                            await runner.cleanup()
                        if self._connection_tasks or self._connections:
                            await self._drain_active_connections(
                                "HTTPServer start failed", rollback_conns
                            )
                    finally:
                        for conn in rollback_conns:
                            with contextlib.suppress(Exception):
                                conn.close(peer_dead=True)
                        rollback_conns.clear()
                finally:
                    if site is not None:
                        self._close_tcp_site_sync(site)
                    for task in list(self._connection_tasks.values()):
                        if not task.done():
                            with contextlib.suppress(Exception):
                                task.cancel()
                    self._connection_tasks.clear()
                    self._teardown_sync_handles(emit_close_traces=self._closed)
                    self._started = False
                    self._runner = None
                    self._site = None
                    self._bound_port = None
                    self._loop = None
                    if self._closed:
                        self._finalize_server_close_traces()
                raise
            return self.url

    async def close(self) -> None:
        """Stop serving and close all active 2-rank connections and WebSockets idempotently."""
        self._closed = True
        if self._close_trace_emitted:
            return
        running_loop = asyncio.get_running_loop()
        owner_loop = self._loop
        if owner_loop is not None and owner_loop is not running_loop:
            if owner_loop.is_running():
                try:
                    await asyncio.wrap_future(
                        asyncio.run_coroutine_threadsafe(self.close(), owner_loop)
                    )
                    return
                except Exception:
                    pass
            self._teardown_sync_handles(emit_close_traces=True)
            self._bound_port = None
            self._loop = None
            self._finalize_server_close_traces()
            return
        if (
            self._close_task is not None
            and not self._close_task.cancelled()
            and self._close_task.get_loop() is running_loop
        ):
            if self._close_task is not asyncio.current_task():
                await asyncio.shield(self._close_task)
            return
        self._close_task = running_loop.create_task(self._close_impl())
        await asyncio.shield(self._close_task)

    async def _close_impl(self) -> None:
        """Perform deduplicated asynchronous teardown of all server resources."""
        pending_site: web.TCPSite | None = None
        pending_conns: list[Connection] = []
        try:
            if self._on_close is not None:
                cb = self._on_close
                self._on_close = None
                with contextlib.suppress(Exception):
                    res = cb()
                    if inspect.isawaitable(res):
                        await res
            # Stop accepting new HTTP requests first, then drain all active connections,
            # WebSockets, tasks, and the handshake executor in a loop so no handler
            # resuming during shutdown can leak a task or executor past close().
            if self._site is not None:
                site = self._site
                self._site = None
                pending_site = site
                with contextlib.suppress(Exception):
                    await site.stop()
                pending_site = None
            while (
                self._connections
                or self._ws_connections
                or self._connection_tasks
                or self._connection_cancel_events
            ):
                await self._drain_active_connections(
                    "HTTPServer closing", pending_conns
                )
            if self._runner is not None:
                runner = self._runner
                self._runner = None
                with contextlib.suppress(Exception):
                    await runner.cleanup()
            # Drain any task or executor that raced into existence before runner.cleanup() finished.
            if self._connection_tasks or self._connections:
                await self._drain_active_connections(
                    "HTTPServer closing", pending_conns
                )
        finally:
            if pending_site is not None:
                self._close_tcp_site_sync(pending_site)
            for conn in pending_conns:
                with contextlib.suppress(Exception):
                    conn.close(peer_dead=True)
            pending_conns.clear()
            for task in list(self._connection_tasks.values()):
                if not task.done():
                    with contextlib.suppress(Exception):
                        task.cancel()
            self._connection_tasks.clear()
            self._teardown_sync_handles(emit_close_traces=True)
            self._bound_port = None
            self._loop = None
            self._finalize_server_close_traces()

    async def _drain_active_connections(
        self, reason: str, pending_conns: list[Connection]
    ) -> None:
        """Detach epoll readers, cancel tasks, abort, and close active connections."""
        for cancel_ev in list(self._connection_cancel_events.values()):
            cancel_ev.set()
        for detach in list(self._connection_detach_readers.values()):
            with contextlib.suppress(Exception):
                detach()
        self._connection_detach_readers.clear()
        ws_list = list(self._ws_connections.values())
        if ws_list:
            await asyncio.gather(
                *(self._close_ws_bounded(ws) for ws in ws_list),
                return_exceptions=True,
            )
        pending_conns.extend(self._connections.values())
        self._connections.clear()
        tasks = list(self._connection_tasks.values())
        for task in tasks:
            if not task.done():
                task.cancel()
        for conn in pending_conns:
            with contextlib.suppress(Exception):
                conn.abort_local(reason)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        while pending_conns:
            conn = pending_conns[0]
            with contextlib.suppress(Exception):
                await asyncio.to_thread(conn.close, peer_dead=True)
            pending_conns.pop(0)
        self._connection_tasks.clear()
        self._connection_cancel_events.clear()
        self._ws_connections.clear()

    def _teardown_sync_handles(self, *, emit_close_traces: bool = False) -> None:
        """Close non-loop-bound resources synchronously when the owning loop is gone."""
        if self._on_close is not None:
            cb = self._on_close
            self._on_close = None
            if not inspect.iscoroutinefunction(cb):
                with contextlib.suppress(Exception):
                    res = cb()
                    if inspect.iscoroutine(res):
                        res.close()
        for cancel_ev in list(self._connection_cancel_events.values()):
            cancel_ev.set()
        self._connection_cancel_events.clear()
        for detach in list(self._connection_detach_readers.values()):
            with contextlib.suppress(Exception):
                detach()
        self._connection_detach_readers.clear()
        conns = list(self._connections.values())
        self._connections.clear()
        for conn in conns:
            with contextlib.suppress(Exception):
                conn.close(peer_dead=True)
        if emit_close_traces:
            self._ws_connections.clear()
            self._connection_tasks.clear()
        self._started = False
        site = self._site
        self._site = None
        if site is not None:
            self._close_tcp_site_sync(site)
        self._runner = None
        executor = self._handshake_executor
        self._handshake_executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def close_sync(self) -> None:
        """Synchronously close the server (e.g. during synchronous Worker teardown)."""
        self._closed = True
        if self._close_trace_emitted:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        owner_loop = self._loop
        if (
            owner_loop is not None
            and owner_loop.is_running()
            and owner_loop is not running_loop
        ):
            try:
                asyncio.run_coroutine_threadsafe(self.close(), owner_loop).result(
                    timeout=5.0
                )
                return
            except Exception:
                pass
        if (
            running_loop is not None
            and running_loop.is_running()
            and (owner_loop is None or owner_loop is running_loop)
        ):
            # Already on the owning event loop thread: reject new admissions,
            # signal in-flight handshakes/connections without wiping _ws_connections,
            # and schedule deduplicated async cleanup once.
            self._closed = True
            for cancel_ev in list(self._connection_cancel_events.values()):
                cancel_ev.set()
            for conn in list(self._connections.values()):
                with contextlib.suppress(Exception):
                    conn.abort_local("HTTPServer closing")
            if (
                self._close_task is None
                or self._close_task.cancelled()
                or self._close_task.get_loop() is not running_loop
            ):
                self._close_task = running_loop.create_task(self._close_impl())
            return
        if owner_loop is None:
            asyncio.run(self.close())
            return
        if (
            not owner_loop.is_running()
            and not owner_loop.is_closed()
            and running_loop is None
        ):
            try:
                owner_loop.run_until_complete(self.close())
                return
            except Exception:
                pass
        # Owning loop is closed or unreachable from this thread: tear down sockets,
        # handles, and close traces synchronously so nothing leaks.
        self._closed = True
        self._teardown_sync_handles(emit_close_traces=True)
        self._bound_port = None
        self._loop = None
        self._finalize_server_close_traces()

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
        self._json_tagged: bool | None = None
        self._codec = codec or BinaryFrameCodec()
        self._timeout_s = timeout_s
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._direct_threshold_bytes = direct_threshold_bytes
        self._explicit_local_device = (
            torch.device(local_device) if local_device is not None else None
        )
        self._local_device = self._explicit_local_device or AccelPlane.current_device(
            init_if_needed=False
        )
        self._headers = dict(headers) if headers else {}

        self._session: aiohttp.ClientSession | None = None
        self._conn: Connection | None = None
        self._conn_id: str | None = None
        self._conn_lock: asyncio.Lock | None = None
        self._ws_stream: WebSocketBinaryStream | None = None
        self._ws_lock: asyncio.Lock | None = None
        self._negotiate_lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._close_trace_emitted = False
        self._close_task: asyncio.Task[None] | None = None
        self._trace_lock = threading.Lock()
        self._abort_event = threading.Event()
        self._client_id = f"http-cli-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        emit_scheduler_trace("http_client_open", client_id=self._client_id)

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
        with contextlib.suppress(RuntimeError):
            self._loop = asyncio.get_running_loop()
        if self._conn_lock is None:
            self._conn_lock = asyncio.Lock()
        if self._ws_lock is None:
            self._ws_lock = asyncio.Lock()
        if self._negotiate_lock is None:
            self._negotiate_lock = asyncio.Lock()

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        self._loop = asyncio.get_running_loop()
        if self._closed:
            self._loop = None
            raise RuntimeError("HTTPClient has been closed.")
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
        return SocketStreamIO.resolve_local_ip("::1" if host == "::1" else "127.0.0.1")

    def _resolve_local_device(self) -> torch.device | None:
        if self._explicit_local_device is not None:
            return self._explicit_local_device
        if (
            self._sync_thread is not None
            and threading.current_thread() is self._sync_thread
        ):
            return self._local_device
        cur = AccelPlane.current_device(init_if_needed=False)
        if cur is not None:
            self._local_device = cur
        return self._local_device

    def _build_client_peer_spec(
        self, *, local_device: torch.device | None = None
    ) -> PeerSpec:
        accel_type, _ = AccelPlane.detect_host_ccl()
        if accel_type != AcceleratorType.NO_ACCEL:
            AccelPlane.apply_default_ccl_env()
        effective_dev = local_device if local_device is not None else self._local_device
        if not AccelPlane.accelerator_available() or (
            effective_dev is not None and effective_dev.type == "cpu"
        ):
            accel_type = AcceleratorType.NO_ACCEL
        accel_model = AccelPlane.get_accelerator_model(accel_type)
        dev_uuid = (
            AccelPlane.single_device_uuid(effective_dev)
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
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        session = await self._ensure_session()
        effective_device = self._resolve_local_device()
        client_peer = await asyncio.to_thread(
            self._build_client_peer_spec, local_device=effective_device
        )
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
        hs_cancel = threading.Event()
        conn_box: list[Connection | None] = [None]

        class _ClientHandshakeAbort:
            def __init__(self, a: threading.Event, b: threading.Event) -> None:
                self._a = a
                self._b = b

            def is_set(self) -> bool:
                return self._a.is_set() or self._b.is_set()

        combined_abort: Any = _ClientHandshakeAbort(self._abort_event, hs_cancel)

        def _connect_client() -> Connection:
            if combined_abort.is_set():
                raise RuntimeError("HTTPClient handshake cancelled before connect.")
            probe_timeout = min(1.0, max(0.2, self._timeout_s))
            with socket.create_connection(
                (connect_host, store_port), timeout=probe_timeout
            ):
                pass
            if combined_abort.is_set():
                raise RuntimeError("HTTPClient handshake cancelled before connect.")
            store = HTTPServer._create_tcp_store(
                host_name=connect_host,
                port=store_port,
                world_size=2,
                is_master=False,
                timeout=timeout,
                wait_for_workers=False,
            )
            created = Connection(
                spec,
                rank=1,
                store=store,
                timeout=timedelta(seconds=self._timeout_s),
                handshake_timeout=timeout,
                local_device=effective_device,
                small_accel_inline_bytes=self._direct_threshold_bytes,
                require_contiguous=False,
                codec=self._codec,
                start_work_queues=False,
                abort_event=combined_abort,
                allow_pickle=False,
            )
            conn_box[0] = created
            if combined_abort.is_set():
                conn_box[0] = None
                with contextlib.suppress(Exception):
                    created.close(peer_dead=True)
                raise RuntimeError("HTTPClient handshake cancelled after connect.")
            return created

        try:
            conn = await asyncio.to_thread(_connect_client)
        except BaseException:
            hs_cancel.set()
            leaked = conn_box[0]
            conn_box[0] = None
            if leaked is not None:
                with contextlib.suppress(Exception):
                    await asyncio.shield(
                        asyncio.to_thread(leaked.close, peer_dead=True)
                    )
            if not session.closed:
                with contextlib.suppress(Exception, asyncio.CancelledError):

                    async def _delete_conn() -> None:
                        async with session.delete(
                            f"{self._base_url}/__rlinf_connection__/{conn_id}",
                            timeout=aiohttp.ClientTimeout(
                                total=min(self._timeout_s, 1.0)
                            ),
                        ) as _resp:
                            await _resp.release()

                    await asyncio.shield(_delete_conn())
            raise
        if self._closed:
            conn_box[0] = None
            with contextlib.suppress(Exception):
                await asyncio.to_thread(conn.close, peer_dead=True)
            raise RuntimeError("HTTPClient was closed during connection handshake.")
        self._conn = conn
        self._conn_id = conn_id
        return conn

    async def _open_ws_stream(self) -> WebSocketBinaryStream:
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        session = await self._ensure_session()
        ws = await session.ws_connect(
            f"{self._base_url}{HTTPServer.WS_STREAM_PATH}",
            max_msg_size=256 * 1024 * 1024,
        )
        stream = WebSocketBinaryStream(ws, self._codec)
        if self._closed:
            with contextlib.suppress(Exception):
                await stream.close()
            raise RuntimeError("HTTPClient was closed during WebSocket connect.")
        self._ws_stream = stream
        return stream

    async def _probe_rlinf_transport_info(
        self, session: aiohttp.ClientSession
    ) -> dict[str, Any] | None:
        """Fetch and validate RLinf transport discovery metadata, or return None for plain HTTP."""
        async with session.get(
            f"{self._base_url}{HTTPServer.TRANSPORT_INFO_PATH}"
        ) as resp:
            if resp.status != 200:
                return None
            try:
                data = await resp.json(content_type=None)
            except (ValueError, aiohttp.ContentTypeError):
                return None
        if not isinstance(data, dict):
            return None
        if not isinstance(data.get("version"), int):
            return None
        if data.get("handshake_path") != HTTPServer.HANDSHAKE_PATH:
            return None
        if data.get("ws_stream_path") != HTTPServer.WS_STREAM_PATH:
            return None
        protocols = data.get("protocols")
        if not isinstance(protocols, list) or not all(
            isinstance(p, str) for p in protocols
        ):
            return None
        return data

    async def _ensure_transport(self) -> str:
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        self._ensure_locks()
        assert self._negotiate_lock is not None
        assert self._conn_lock is not None
        assert self._ws_lock is not None
        if self._negotiated_transport is not None:
            if self._negotiated_transport == "connection" and self._conn is None:
                async with self._conn_lock:
                    if self._closed:
                        raise RuntimeError("HTTPClient has been closed.")
                    if self._conn is None:
                        await self._open_connection()
            elif self._negotiated_transport == "ws-stream" and self._ws_stream is None:
                async with self._ws_lock:
                    if self._closed:
                        raise RuntimeError("HTTPClient has been closed.")
                    if self._ws_stream is None:
                        await self._open_ws_stream()
            elif (
                self._negotiated_transport == "http-json" and self._json_tagged is None
            ):
                async with self._negotiate_lock:
                    if self._closed:
                        raise RuntimeError("HTTPClient has been closed.")
                    if self._json_tagged is None:
                        session = await self._ensure_session()
                        try:
                            info = await self._probe_rlinf_transport_info(session)
                        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
                            raise TransportError(
                                f"Failed to reach {self._base_url} during transport probe: {exc}"
                            ) from exc
                        self._json_tagged = bool(
                            info is not None
                            and info.get("json_tagged") is True
                            and "http-json" in info["protocols"]
                        )
            return self._negotiated_transport

        async with self._negotiate_lock:
            if self._closed:
                raise RuntimeError("HTTPClient has been closed.")
            if self._negotiated_transport is not None:
                return self._negotiated_transport
            try:
                async with self._conn_lock:
                    await self._open_connection()
                self._negotiated_transport = "connection"
                return "connection"
            except Exception:
                if self._closed:
                    raise
            try:
                async with self._ws_lock:
                    await self._open_ws_stream()
                self._negotiated_transport = "ws-stream"
                return "ws-stream"
            except Exception:
                if self._closed:
                    raise
            session = await self._ensure_session()
            try:
                info = await self._probe_rlinf_transport_info(session)
                if info is not None and "http-frame" in info["protocols"]:
                    self._negotiated_transport = "http-frame"
                    return "http-frame"
                # Server is reachable over HTTP but does not advertise valid RLinf
                # transport capability metadata: latch plain JSON.
                self._json_tagged = False
                self._negotiated_transport = "http-json"
                return "http-json"
            except (aiohttp.ClientError, TimeoutError, OSError) as exc:
                # Server is unreachable/transiently down: do NOT permanently latch
                # http-json so the next request retries full negotiation.
                raise TransportError(
                    f"Failed to reach {self._base_url} during transport negotiation: {exc}"
                ) from exc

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
                    f"{self._base_url}/__rlinf_connection__/{conn_id}",
                    timeout=aiohttp.ClientTimeout(total=min(self._timeout_s, 1.0)),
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
                if self._closed:
                    raise RuntimeError("HTTPClient has been closed.")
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
                    if "__status__" in reply:
                        raise RPCError(int(reply["__status__"]), str(reply["__err__"]))
                    raise RuntimeError(
                        f"Remote RPC {path!r} failed: {reply['__err__']}"
                    )
                if "__ok__" in reply:
                    return reply["__ok__"]
            return reply

        if mode == "ws-stream":
            assert self._ws_lock is not None
            async with self._ws_lock:
                if self._closed:
                    raise RuntimeError("HTTPClient has been closed.")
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
                    if "__status__" in reply:
                        raise RPCError(int(reply["__status__"]), str(reply["__err__"]))
                    raise RuntimeError(
                        f"Remote RPC {path!r} failed: {reply['__err__']}"
                    )
                if "__ok__" in reply:
                    return reply["__ok__"]
            return reply

        if mode == "http-json":
            session = await self._ensure_session()
            url = f"{self._base_url}{path}"
            tagged = bool(self._json_tagged)
            json_body = HTTPServer.to_json_compatible(
                payload, tag_bytes=tagged, tag_tensors=tagged
            )
            headers = {HTTPServer.JSON_TAGGED_HEADER: "1"} if tagged else None
            async with session.post(
                url,
                json=json_body,
                headers=headers,
                timeout=self._call_timeout(timeout_s),
            ) as resp:
                if resp.status >= 400:
                    text = await resp.text()
                    if resp.headers.get(HTTPServer.RPC_ERROR_HEADER) == "1":
                        try:
                            err_msg = str(json.loads(text).get("error", text))
                        except Exception:
                            err_msg = text
                        raise RPCError(resp.status, err_msg)
                    raise TransportError(
                        f"HTTP JSON POST {url} failed ({resp.status}): {text}",
                        status=resp.status,
                        body=text,
                    )
                return HTTPServer.from_json_compatible(await resp.json())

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
                if resp.headers.get(HTTPServer.RPC_ERROR_HEADER) == "1":
                    try:
                        err_msg = str(json.loads(text).get("error", text))
                    except Exception:
                        err_msg = text
                    raise RPCError(resp.status, err_msg)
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

    def _finalize_client_close_trace(self) -> None:
        with self._trace_lock:
            if not self._close_trace_emitted:
                emit_scheduler_trace("http_client_close", client_id=self._client_id)
                self._close_trace_emitted = True

    @staticmethod
    def _close_session_sync(session: aiohttp.ClientSession) -> None:
        if not session.closed:
            connector = getattr(session, "connector", None)
            if connector is not None:
                close_fn = getattr(connector, "_close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()
            with contextlib.suppress(Exception):
                session.detach()

    async def _shutdown_sync_loop(
        self, running_loop: asyncio.AbstractEventLoop
    ) -> None:
        with self._sync_lock:
            if self._sync_loop is None or self._sync_loop is running_loop:
                return
            loop = self._sync_loop
            thread = self._sync_thread
            self._sync_loop = None
            self._sync_thread = None
        if not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            await asyncio.to_thread(thread.join, 2.0)
        if (thread is None or not thread.is_alive()) and not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.close()

    async def close(self) -> None:
        """Close the active connection, WebSocket, and aiohttp session idempotently."""
        self._closed = True
        self._abort_event.set()
        running_loop = asyncio.get_running_loop()
        if self._close_trace_emitted:
            await self._shutdown_sync_loop(running_loop)
            return
        owner_loop = self._loop
        if owner_loop is not None and owner_loop is not running_loop:
            closed_ok = False
            if owner_loop.is_running():
                try:
                    await asyncio.wrap_future(
                        asyncio.run_coroutine_threadsafe(self.close(), owner_loop)
                    )
                    closed_ok = True
                except Exception:
                    closed_ok = False
            if not closed_ok:
                self._teardown_sync_fallback()
            await self._shutdown_sync_loop(running_loop)
            return
        if (
            self._close_task is not None
            and not self._close_task.cancelled()
            and self._close_task.get_loop() is running_loop
        ):
            if self._close_task is not asyncio.current_task():
                await asyncio.shield(self._close_task)
            await self._shutdown_sync_loop(running_loop)
            return
        self._close_task = running_loop.create_task(self._close_impl())
        await asyncio.shield(self._close_task)
        await self._shutdown_sync_loop(running_loop)

    async def _close_impl(self) -> None:
        """Perform deduplicated asynchronous teardown of all client resources."""
        pending_conn: Connection | None = None
        pending_session: aiohttp.ClientSession | None = None
        try:
            self._ensure_locks()
            assert self._negotiate_lock is not None
            assert self._conn_lock is not None
            assert self._ws_lock is not None
            # Abort any in-flight blocking RPC before awaiting _conn_lock / _ws_lock
            # so close() does not stall for timeout_s behind a blocked recv().
            inflight_conn = self._conn
            if inflight_conn is not None and self._conn_lock.locked():
                with contextlib.suppress(Exception):
                    inflight_conn.abort_local("HTTPClient closing")
            inflight_ws = self._ws_stream
            if inflight_ws is not None and self._ws_lock.locked():
                with contextlib.suppress(Exception):
                    await inflight_ws.close()
            # Acquire locks in deterministic order (_negotiate_lock -> _conn_lock -> _ws_lock)
            # so in-flight handshakes or RPCs finish cleanly and never leak resources
            # after close() returns.
            async with self._negotiate_lock:
                async with self._conn_lock:
                    conn = self._conn
                    conn_id = self._conn_id
                    self._conn = None
                    self._conn_id = None
                    if conn is not None:
                        pending_conn = conn
                        sent_close = False
                        if not conn.is_transport_broken():
                            try:
                                await asyncio.to_thread(conn.send, {"__close__": True})
                                sent_close = True
                            except Exception:
                                sent_close = False
                        with contextlib.suppress(Exception):
                            await asyncio.to_thread(
                                conn.close, peer_dead=not sent_close
                            )
                        pending_conn = None
                        if (
                            not sent_close
                            and conn_id is not None
                            and self._session is not None
                            and not self._session.closed
                        ):
                            with contextlib.suppress(Exception):
                                async with self._session.delete(
                                    f"{self._base_url}/__rlinf_connection__/{conn_id}",
                                    timeout=aiohttp.ClientTimeout(
                                        total=min(self._timeout_s, 1.0)
                                    ),
                                ) as _resp:
                                    await _resp.release()

                async with self._ws_lock:
                    if self._ws_stream is not None:
                        ws = self._ws_stream
                        self._ws_stream = None
                        with contextlib.suppress(Exception):
                            await ws.close()

                if self._session is not None:
                    session = self._session
                    self._session = None
                    pending_session = session
                    if not session.closed:
                        with contextlib.suppress(Exception):
                            await session.close()
                    pending_session = None
        finally:
            if pending_conn is not None:
                with contextlib.suppress(Exception):
                    pending_conn.close(peer_dead=True)
            if pending_session is not None:
                self._close_session_sync(pending_session)
            self._teardown_sync_fallback()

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

    def _ensure_sync_loop_locked(self) -> asyncio.AbstractEventLoop:
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        if self._sync_loop is None or self._sync_loop.is_closed():
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def _run() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                    for task in pending:
                        task.cancel()
                    if pending:
                        with contextlib.suppress(Exception):
                            loop.run_until_complete(
                                asyncio.wait_for(
                                    asyncio.gather(*pending, return_exceptions=True),
                                    timeout=1.5,
                                )
                            )
                    with contextlib.suppress(Exception):
                        loop.run_until_complete(loop.shutdown_asyncgens())

            thread = threading.Thread(
                target=_run, name="rlinf-http-client-loop", daemon=True
            )
            thread.start()
            ready.wait()
            self._sync_loop = loop
            self._sync_thread = thread
        return self._sync_loop

    def _run_sync(self, coro: Awaitable[Any]) -> Any:
        if self._explicit_local_device is None:
            cur = AccelPlane.current_device(init_if_needed=False)
            if cur is not None:
                self._local_device = cur
        try:
            with self._sync_lock:
                loop = self._ensure_sync_loop_locked()
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
        except BaseException:
            if inspect.iscoroutine(coro):
                coro.close()
            raise
        return fut.result()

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

    def _teardown_sync_fallback(self) -> None:
        """Close non-loop handles and emit close trace when async close cannot run."""
        conn = self._conn
        self._conn = None
        self._conn_id = None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close(peer_dead=True)
        self._ws_stream = None
        session = self._session
        self._session = None
        if session is not None:
            self._close_session_sync(session)
        self._loop = None
        self._finalize_client_close_trace()

    def close_sync(self) -> None:
        """Synchronously close the client and stop any background event loop."""
        self._closed = True
        self._abort_event.set()
        if self._close_trace_emitted and self._sync_loop is None:
            return
        with self._sync_lock:
            loop = self._sync_loop
            thread = self._sync_thread
            self._sync_loop = None
            self._sync_thread = None
        if loop is not None and not loop.is_closed():
            closed_ok = False
            try:
                asyncio.run_coroutine_threadsafe(self.close(), loop).result(timeout=5.0)
                closed_ok = True
            except Exception:
                closed_ok = False
            with contextlib.suppress(Exception):
                loop.call_soon_threadsafe(loop.stop)
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
            if thread is None or not thread.is_alive():
                with contextlib.suppress(Exception):
                    loop.close()
            if closed_ok:
                return
            self._teardown_sync_fallback()
            return

        # No background sync loop was started; close on the owning loop if alive,
        # or tear down thread/socket resources directly if the owning loop stopped.
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        owner_loop = self._loop
        if (
            owner_loop is not None
            and owner_loop.is_running()
            and owner_loop is not running_loop
        ):
            try:
                asyncio.run_coroutine_threadsafe(self.close(), owner_loop).result(
                    timeout=5.0
                )
                return
            except Exception:
                pass
        if (
            running_loop is not None
            and running_loop.is_running()
            and (owner_loop is None or owner_loop is running_loop)
        ):
            if (
                self._conn is not None
                and self._conn_lock is not None
                and self._conn_lock.locked()
            ):
                with contextlib.suppress(Exception):
                    self._conn.abort_local("HTTPClient closing")
            if (
                self._close_task is None
                or self._close_task.cancelled()
                or self._close_task.get_loop() is not running_loop
            ):
                self._close_task = running_loop.create_task(self._close_impl())
            return
        if owner_loop is None:
            try:
                asyncio.run(self.close())
                return
            except Exception:
                self._teardown_sync_fallback()
                return
        if (
            not owner_loop.is_running()
            and not owner_loop.is_closed()
            and running_loop is None
        ):
            try:
                owner_loop.run_until_complete(self.close())
                return
            except Exception:
                pass
        # Owning loop is closed or unreachable: close non-loop handles cleanly.
        self._teardown_sync_fallback()

    def __enter__(self) -> HTTPClient:
        """Return self on sync context entry."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close the client on sync context exit."""
        del exc_type, exc, tb
        self.close_sync()

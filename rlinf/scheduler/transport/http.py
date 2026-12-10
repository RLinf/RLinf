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

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
from aiohttp import web

from .codec import BINARY_FRAME_CONTENT_TYPE, BinaryFrameCodec
from .ring import StagingRingBuffer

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

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        codec: BinaryFrameCodec | None = None,
        client_max_size: int = 256 * 1024 * 1024,
        staging_ring_bytes: int = 4 * 1024 * 1024,
        coalesce_threshold_bytes: int = 256 * 1024,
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
        """
        self._host = host
        self._port = port
        self._codec = codec or BinaryFrameCodec()
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._app = web.Application(client_max_size=client_max_size)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._bound_port: int | None = None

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
        """Register a zero-pickle binary-frame POST route.

        Args:
            path: Route path starting with ``"/"``.
            handler: Coroutine receiving ``(decoded_payload, request)`` and
                returning a response payload encoded with :class:`BinaryFrameCodec`.
        """

        async def _wrapped(request: web.Request) -> web.StreamResponse:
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
                        "Content-Type": BINARY_FRAME_CONTENT_TYPE,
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
        """Bind the listening socket and start serving requests."""
        if self._runner is not None:
            return
        runner = web.AppRunner(self._app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, self._host, self._port)
            await site.start()
            sockets = site._server.sockets
            bound_port = int(sockets[0].getsockname()[1])
        except BaseException:
            await runner.cleanup()
            raise
        self._runner = runner
        self._site = site
        self._bound_port = bound_port

    async def stop(self) -> None:
        """Stop serving and release sockets idempotently."""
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
        """
        self._base_url = base_url.rstrip("/")
        self._codec = codec or BinaryFrameCodec()
        self._send_ring = StagingRingBuffer(staging_ring_bytes)
        self._coalesce_threshold_bytes = coalesce_threshold_bytes
        self._timeout_s = timeout_s
        self._max_connections = max_connections
        self._keepalive_timeout_s = keepalive_timeout_s
        self._trust_env = trust_env
        self._headers = dict(headers) if headers else {}
        self._session: aiohttp.ClientSession | None = None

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
                "Content-Type": BINARY_FRAME_CONTENT_TYPE,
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
                if resp.status >= 400:
                    body = await resp.text()
                    raise TransportError(
                        resp.status,
                        f"POST {path} failed with HTTP {resp.status}: {body[:200]}",
                        body=body,
                    )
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
        """Close the pooled HTTP session idempotently."""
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

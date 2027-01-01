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

"""HTTP and WebSocket service gateway with automatic transport upgrade.

Serves standard HTTP routes and WebSocket streams behind one ``http://``
endpoint. RLinf clients negotiate a 2-rank :class:`Connection` (shared memory,
TCP streams, CUDA IPC, or CCL) when available, falling back to binary
WebSockets, ``RLF1`` HTTP frames, or standard JSON for proxied, lightweight,
and external clients.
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
import re
import socket
import threading
import time
import uuid
import weakref
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Mapping,
)
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    TypeVar,
    overload,
)
from urllib.parse import parse_qsl, urlsplit

import aiohttp
import msgpack
from aiohttp import web

from ..trace import emit_scheduler_trace
from ..transport.codec import BinaryFrameCodec, CompressionCodec
from ..transport.errors import TransportError
from ..transport.ring import StagingRingBuffer

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional dependency
    _np = None

try:
    import torch as _torch
except ImportError:  # pragma: no cover - optional dependency
    _torch = None

if TYPE_CHECKING:
    from types import TracebackType

    import torch
    from torch._C._distributed_c10d import Store, TCPStore

    from ..hardware import AcceleratorType
    from ..transport.accel_plane import AccelPlane
    from ..transport.cpu_plane import SocketStreamIO
    from .connection import Connection
    from .spec import ConnectionSpec, PeerSpec

logger = logging.getLogger(__name__)


TransportMode = Literal[
    "auto", "connection", "ws-stream", "http-frame", "http-msgpack", "http-json"
]


def _is_msgpack_content_type(content_type: str) -> bool:
    """Return whether ``content_type`` denotes a standard MessagePack media type."""
    ct = content_type.split(";", 1)[0].strip().lower()
    return ct in ("application/msgpack", "application/x-msgpack") or ct.endswith(
        "+msgpack"
    )


def _set_header_ci(
    headers: dict[str, str],
    name: str,
    value: str,
    *,
    overwrite: bool = False,
    fallback: Mapping[str, str] | None = None,
) -> None:
    """Set HTTP header ``name`` case-insensitively without duplicate keys."""
    lower = name.lower()
    existing = [k for k in headers if k.lower() == lower]
    if not overwrite and (
        existing or (fallback is not None and any(k.lower() == lower for k in fallback))
    ):
        return
    for key in existing:
        del headers[key]
    headers[name] = value


def _extract_error_text(raw: bytes, content_type: str, fallback: str = "") -> str:
    """Decode an HTTP error body without failing on binary MessagePack payloads."""
    if not raw:
        return fallback
    ct = content_type.split(";", 1)[0].strip().lower()
    if _is_msgpack_content_type(ct):
        try:
            parsed = msgpack.unpackb(raw, raw=False, strict_map_key=False)
            if isinstance(parsed, dict) and "error" in parsed:
                return str(parsed["error"])
            return str(parsed)
        except Exception:
            return raw.decode("utf-8", errors="replace")
    text = raw.decode("utf-8", errors="replace")
    if ct == "application/json" or ct.endswith("+json"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "error" in parsed:
                return str(parsed["error"])
        except (json.JSONDecodeError, TypeError):
            pass
    return text


def _remaining_or_timeout(deadline: float | None, timeout_msg: str) -> float | None:
    """Return positive remaining seconds before ``deadline`` or raise ``TimeoutError``."""
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(timeout_msg)
    return remaining


async def _await_with_deadline(
    awaitable: Awaitable[_T],
    deadline: float | None,
    timeout_msg: str,
) -> _T:
    """Await ``awaitable`` within ``deadline`` or raise ``TimeoutError``."""
    try:
        remaining = _remaining_or_timeout(deadline, timeout_msg)
    except BaseException:
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        raise
    if remaining is None:
        return await awaitable
    try:
        return await asyncio.wait_for(awaitable, timeout=remaining)
    except (TimeoutError, asyncio.TimeoutError) as exc:
        raise TimeoutError(timeout_msg) from exc


@contextlib.asynccontextmanager
async def _acquire_lock(
    lock: asyncio.Lock,
    deadline: float | None,
    timeout_msg: str,
) -> AsyncIterator[None]:
    """Acquire an ``asyncio.Lock`` within ``deadline`` without leaking ownership."""
    if deadline is None:
        await lock.acquire()
    else:
        remaining = _remaining_or_timeout(deadline, timeout_msg)
        acquire_task = asyncio.ensure_future(lock.acquire())
        try:
            await asyncio.wait_for(asyncio.shield(acquire_task), timeout=remaining)
        except BaseException as exc:
            if not acquire_task.done():
                acquire_task.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                if await acquire_task:
                    lock.release()
            if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
                raise TimeoutError(timeout_msg) from exc
            raise
    try:
        yield
    finally:
        lock.release()


_AdaptedRouteHandler = Callable[[Any, dict[str, str]], Awaitable[Any]]
_T = TypeVar("_T")
_HandlerT = TypeVar("_HandlerT", bound=Callable[..., Any])
_WSHandlerT = TypeVar("_WSHandlerT", bound=Callable[["WebSocketStream"], Any])


class _ConnectionRuntime(NamedTuple):
    dist: Any
    accelerator_type: type[AcceleratorType]
    accel_plane: type[AccelPlane]
    socket_stream_io: type[SocketStreamIO]
    connection: type[Connection]
    connection_spec: type[ConnectionSpec]
    peer_spec: type[PeerSpec]


class _SecondaryPortUnreachableError(OSError):
    """Raised when a secondary Connection rendezvous port is unreachable or firewalled."""


class RPCError(RuntimeError):
    """Transport-agnostic application RPC error with an HTTP-style status code."""

    def __init__(self, status: int, message: str, code: str | None = None) -> None:
        """Create an RPC error carrying an HTTP-style ``status``, ``message``, and optional ``code``."""
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.code: str | None = str(code) if code is not None else None

    def __reduce__(self) -> tuple[type[RPCError], tuple[int, str, str | None]]:
        """Preserve ``status``, ``message``, and ``code`` when pickled across Ray workers."""
        return (type(self), (self.status, self.message, self.code))


class HTTPResponse(NamedTuple):
    """Raw HTTP response returned by :meth:`HTTPClient.request`."""

    status: int
    headers: Mapping[str, str]
    body: bytes

    def text(self, encoding: str = "utf-8", errors: str = "replace") -> str:
        """Decode ``body`` as text."""
        return self.body.decode(encoding, errors=errors)

    def json(self) -> Any:
        """Decode ``body`` as JSON."""
        return json.loads(self.body)

    def msgpack(self, *, object_hook: Callable[[Any], Any] | None = None) -> Any:
        """Decode ``body`` as MessagePack."""
        return msgpack.unpackb(
            self.body,
            object_hook=object_hook,
            raw=False,
            strict_map_key=False,
        )

    def raise_for_status(self, url: str = "") -> None:
        """Raise :class:`TransportError` when ``status`` is 400 or above."""
        if self.status >= 400:
            target = f" for {url}" if url else ""
            body_text = self.text()
            raise TransportError(
                f"HTTP {self.status}{target}: {body_text[:500]}",
                status=self.status,
                body=body_text,
            )


class WebSocketStream:
    """Bidirectional binary frame stream over an aiohttp WebSocket."""

    def __init__(
        self,
        ws: web.WebSocketResponse | aiohttp.ClientWebSocketResponse,
        codec: BinaryFrameCodec,
    ) -> None:
        """Wrap an open aiohttp WebSocket with a shared :class:`BinaryFrameCodec`."""
        self._ws = ws
        self._codec = codec

    async def send(self, data: Any) -> None:
        """Encode ``data`` as an ``RLF1`` binary frame and send it."""
        await self._ws.send_bytes(self._codec.encode(data))  # type: ignore[arg-type]

    async def recv(self) -> Any:
        """Receive and decode the next ``RLF1`` binary frame."""
        msg = await self._ws.receive()
        if msg.type == aiohttp.WSMsgType.BINARY:
            return self._codec.decode(msg.data)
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

    async def __aenter__(self) -> WebSocketStream:
        """Return self on async context entry."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the WebSocket stream on async context exit."""
        del exc_type, exc, tb
        await self.close()


class _WebSocketConnectContext:
    """Async context manager (and awaitable) yielding a :class:`WebSocketStream`."""

    def __init__(self, client: HTTPClient, path: str) -> None:
        self._client = client
        self._path = path
        self._stream: WebSocketStream | None = None

    def __await__(self) -> Generator[Any, None, WebSocketStream]:
        return self._client._open_custom_ws(self._path).__await__()

    async def __aenter__(self) -> WebSocketStream:
        self._stream = await self._client._open_custom_ws(self._path)
        return self._stream

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        if self._stream is not None:
            await self._stream.close()
            self._stream = None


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
    RPC_ERROR_CODE_HEADER: ClassVar[str] = "X-RLinf-RPC-Code"
    MSGPACK_CONTENT_TYPE: ClassVar[str] = "application/msgpack"

    # 2 GiB - 1: fits aiohttp's Cython WebSocketReader 32-bit unsigned int limit.
    _DEFAULT_CLIENT_MAX_SIZE: ClassVar[int] = 2 * 1024 * 1024 * 1024 - 1
    _DEFAULT_STAGING_RING_BYTES: ClassVar[int] = 4 * 1024 * 1024
    _DEFAULT_COALESCE_THRESHOLD_BYTES: ClassVar[int] = 256 * 1024
    _DEFAULT_DIRECT_THRESHOLD_BYTES: ClassVar[int] = 64 * 1024
    _DEFAULT_MAX_PENDING_HANDSHAKES: ClassVar[int] = 16
    _DEFAULT_HANDSHAKE_TIMEOUT_S: ClassVar[float] = 30.0
    _MIN_HANDSHAKE_TIMEOUT_S: ClassVar[float] = 15.0

    _server_counter: ClassVar[itertools.count] = itertools.count(1)
    _tcpstore_supports_use_libuv: ClassVar[bool] = True
    _tcpstore_init_releases_gil: ClassVar[bool | None] = None
    _tcpstore_init_lock: ClassVar[threading.Lock] = threading.Lock()
    _ipv6_loopback_supported: ClassVar[bool | None] = None

    @staticmethod
    def has_torch() -> bool:
        """Return ``True`` when PyTorch is importable in this process."""
        return _torch is not None

    @classmethod
    def _has_connection_runtime(cls) -> bool:
        """Return ``True`` when 2-rank ``Connection`` dependencies are importable."""
        if _torch is None:
            return False
        try:
            cls._import_connection_runtime()
        except ImportError:
            return False
        return True

    @staticmethod
    def _current_accel_device() -> torch.device | None:
        """Return the active accelerator device when ``AccelPlane`` is importable, else ``None``."""
        if _torch is None:
            return None
        try:
            from ..transport.accel_plane import AccelPlane
        except ImportError:
            return None
        return AccelPlane.current_device(init_if_needed=False)

    @staticmethod
    def _import_connection_runtime() -> _ConnectionRuntime:
        """Lazily import PyTorch-backed connection primitives for 2-rank upgrade."""
        if _torch is None:
            raise ImportError(
                "PyTorch is required for transport='connection'; install 'torch' or "
                "use transport='auto', 'ws-stream', 'http-frame', or 'http-json'."
            )
        import torch.distributed as dist

        from ..hardware import AcceleratorType
        from ..transport.accel_plane import AccelPlane
        from ..transport.cpu_plane import SocketStreamIO
        from .connection import Connection
        from .spec import ConnectionSpec, PeerSpec

        return _ConnectionRuntime(
            dist=dist,
            accelerator_type=AcceleratorType,
            accel_plane=AccelPlane,
            socket_stream_io=SocketStreamIO,
            connection=Connection,
            connection_spec=ConnectionSpec,
            peer_spec=PeerSpec,
        )

    @staticmethod
    def _adapt_route_handler(
        method: str,
        handler: Callable[..., Any],
    ) -> _AdaptedRouteHandler:
        """Wrap a sync or async route handler into ``async (payload, params) -> Any``."""
        if not callable(handler):
            raise TypeError(f"Expected a callable route handler, got {handler!r}.")
        sig = inspect.signature(handler)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        required_pos = sum(
            1 for p in pos_params if p.default is inspect.Parameter.empty
        )

        if method == "POST":
            if not pos_params and not has_varargs:
                call_mode = "none"
            elif required_pos >= 2 or (
                len(pos_params) >= 2 and pos_params[1].name == "params"
            ):
                call_mode = "payload_and_params"
            else:
                call_mode = "payload"
        else:
            if not pos_params and not has_varargs:
                call_mode = "none"
            elif (
                required_pos >= 1
                or (len(pos_params) >= 1 and pos_params[0].name == "params")
                or has_varargs
            ):
                call_mode = "params"
            else:
                call_mode = "none"

        async def _invoke(payload: Any, params: dict[str, str]) -> Any:
            if call_mode == "none":
                result = handler()
            elif call_mode == "payload":
                result = handler(payload)
            elif call_mode == "payload_and_params":
                result = handler(payload, params)
            else:
                result = handler(params)
            if inspect.isawaitable(result):
                return await result
            return result

        return _invoke

    @classmethod
    def _supports_ipv6_loopback(cls) -> bool:
        """Return whether dual-stack ``[::]`` accepts both ``::1`` and ``127.0.0.1``."""
        if cls._ipv6_loopback_supported is None:
            try:
                with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as srv:
                    srv.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                    srv.bind(("::", 0))
                    srv.listen(2)
                    port = int(srv.getsockname()[1])
                    with socket.create_connection(("::1", port), timeout=1.0):
                        pass
                    with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                        pass
                cls._ipv6_loopback_supported = True
            except OSError:
                cls._ipv6_loopback_supported = False
        return cls._ipv6_loopback_supported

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
    ) -> TCPStore:
        """Create a ``TCPStore`` preferring ``use_libuv=False`` to avoid libuv stalls."""
        import torch
        import torch.distributed as dist

        # Before torch 2.7, TCPStore.__init__ releases the GIL inside a pybind11
        # constructor; serialize concurrent calls in this process so handshake
        # bursts do not race pybind11's instance registry.
        if cls._tcpstore_init_releases_gil is None:
            from torch.torch_version import TorchVersion

            cls._tcpstore_init_releases_gil = TorchVersion(
                torch.__version__
            ) < TorchVersion("2.7")

        lock_ctx = (
            cls._tcpstore_init_lock
            if cls._tcpstore_init_releases_gil
            else contextlib.nullcontext()
        )
        with lock_ctx:
            if cls._tcpstore_supports_use_libuv:
                try:
                    return dist.TCPStore(  # pyright: ignore[reportPrivateImportUsage]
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
            return dist.TCPStore(  # pyright: ignore[reportPrivateImportUsage]
                host_name=host_name,
                port=port,
                world_size=world_size,
                is_master=is_master,
                timeout=timeout,
                wait_for_workers=wait_for_workers,
            )

    @classmethod
    def _to_json_compatible(
        cls,
        obj: Any,
        *,
        tag_bytes: bool = False,
        tag_tensors: bool = False,
    ) -> Any:
        """Convert tensors, arrays, and raw bytes into JSON-serializable values."""
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if _np is not None and isinstance(obj, _np.generic):
            return obj.item()
        if _torch is not None and isinstance(obj, _torch.Tensor):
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
        if _np is not None and isinstance(obj, _np.ndarray):
            if tag_tensors and not obj.dtype.hasobject:
                orig_shape = list(obj.shape)
                arr = _np.ascontiguousarray(obj)
                raw_b = (
                    b"" if arr.nbytes == 0 else bytes(arr.reshape(-1).data.cast("B"))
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
                str(k): cls._to_json_compatible(
                    v, tag_bytes=tag_bytes, tag_tensors=tag_tensors
                )
                for k, v in obj.items()
            }
        if isinstance(obj, tuple):
            items = [
                cls._to_json_compatible(v, tag_bytes=tag_bytes, tag_tensors=tag_tensors)
                for v in obj
            ]
            return {cls.TUPLE_TAG: items} if tag_tensors else items
        if isinstance(obj, list):
            return [
                cls._to_json_compatible(v, tag_bytes=tag_bytes, tag_tensors=tag_tensors)
                for v in obj
            ]
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {
                f.name: cls._to_json_compatible(
                    getattr(obj, f.name),
                    tag_bytes=tag_bytes,
                    tag_tensors=tag_tensors,
                )
                for f in dataclasses.fields(obj)
            }
        return obj

    @classmethod
    def _from_json_compatible(cls, obj: Any) -> Any:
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
                        torch_mod = BinaryFrameCodec._require_torch(
                            "decode torch.Tensor payload"
                        )
                        return torch_mod.empty(shape, dtype=dtype)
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
                    np_mod = BinaryFrameCodec._require_numpy(
                        "decode numpy.ndarray payload"
                    )
                    if not raw:
                        return np_mod.empty(shape, dtype=dtype)
                    return np_mod.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
                if cls.TUPLE_TAG in obj and isinstance(obj[cls.TUPLE_TAG], list):
                    return tuple(
                        cls._from_json_compatible(v) for v in obj[cls.TUPLE_TAG]
                    )
            return {k: cls._from_json_compatible(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [cls._from_json_compatible(v) for v in obj]
        return obj

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        compression: CompressionCodec = "none",
        device: torch.device | str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        """Initialize the HTTP server without binding a socket yet.

        Args:
            host: Bind address (e.g. ``"127.0.0.1"`` or ``"0.0.0.0"``).
            port: Bind port; ``0`` selects an ephemeral port on :meth:`start`.
            compression: Optional payload compression (``"none"``, ``"lz4"``,
                or ``"zstd"``).
            device: Optional PyTorch device (e.g. ``"cuda:0"`` or ``"cpu"``) for
                2-rank accelerator transfers. Requires PyTorch when specified.
            timeout_s: Optional timeout in seconds for upgraded 2-rank
                connection I/O (``None`` disables request I/O timeout).
        """
        torch_mod = _torch
        if device is not None and torch_mod is None:
            raise ImportError(
                "Setting 'device' on HTTPServer requires PyTorch ('torch')."
            )
        self._server_id = f"http-srv-{next(HTTPServer._server_counter)}"
        self._host = host
        self._port = port
        self._codec = BinaryFrameCodec(
            compression=compression,
            max_decompressed_bytes=self._DEFAULT_CLIENT_MAX_SIZE,
        )
        self._send_ring: StagingRingBuffer | None = None
        self._coalesce_threshold_bytes = self._DEFAULT_COALESCE_THRESHOLD_BYTES
        self._direct_threshold_bytes = self._DEFAULT_DIRECT_THRESHOLD_BYTES
        self._explicit_device: torch.device | None = None
        self._local_device: torch.device | None = None
        if torch_mod is not None:
            self._explicit_device = (
                torch_mod.device(device) if device is not None else None
            )
            if self._explicit_device is not None:
                self._local_device = self._explicit_device
            else:
                self._local_device = self._current_accel_device()
        self._connection_timeout_s: float | None = (
            float(timeout_s) if timeout_s is not None else None
        )
        self._max_pending_handshakes = self._DEFAULT_MAX_PENDING_HANDSHAKES
        self._handshake_sem: asyncio.Semaphore | None = None
        self._handshake_executor: ThreadPoolExecutor | None = None
        self._on_start: Callable[[str], Any] | None = None
        self._on_close: Callable[[], Any] | None = None

        self._host_id: str | None = None
        self._routes: dict[tuple[str, str], _AdaptedRouteHandler] = {}
        self._pattern_routes: list[
            tuple[str, re.Pattern[str], _AdaptedRouteHandler]
        ] = []
        self._connections: dict[str, Connection] = {}
        self._connection_tasks: dict[str, asyncio.Task[None]] = {}
        self._connection_cancel_events: dict[str, threading.Event] = {}
        self._connection_detach_readers: dict[str, Callable[[], None]] = {}
        self._open_traced_conns: set[str] = set()
        self._ws_connections: dict[str, web.WebSocketResponse] = {}
        self._open_traced_ws: set[str] = set()
        self._ws_counter = itertools.count(1)

        @web.middleware
        async def _rpc_error_middleware(
            request: web.Request,
            handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
        ) -> web.StreamResponse:
            try:
                return await handler(request)
            except web.HTTPException as exc:
                if exc.status >= 400:
                    exc.headers[self.RPC_ERROR_HEADER] = "1"
                raise

        self._app = web.Application(
            client_max_size=self._DEFAULT_CLIENT_MAX_SIZE,
            middlewares=[_rpc_error_middleware],
        )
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

    def _set_lifecycle_hooks(
        self,
        *,
        on_start: Callable[[str], Any] | None = None,
        on_close: Callable[[], Any] | None = None,
    ) -> None:
        """Attach internal start/close callbacks (used by ``Worker`` registry wiring)."""
        self._on_start = on_start
        self._on_close = on_close

    def _get_host_id(self) -> str:
        if self._host_id is None:
            if self.has_torch():
                from ..transport.cpu_plane import SocketStreamIO

                self._host_id = SocketStreamIO.get_host_id()
            else:
                self._host_id = socket.gethostname()
        return self._host_id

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
        if not self.has_torch():
            return None
        if self._explicit_device is not None:
            return self._explicit_device
        cur = self._current_accel_device()
        if cur is not None:
            self._local_device = cur
        return self._local_device

    def _build_local_peer_spec(
        self,
        advertised_ip: str,
        *,
        local_device: torch.device | None = None,
    ) -> PeerSpec:
        (
            _dist,
            AcceleratorType,
            AccelPlane,
            _SocketStreamIO,
            _Connection,
            _ConnectionSpec,
            PeerSpec,
        ) = self._import_connection_runtime()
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
            host_id=self._get_host_id(),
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
        if self.has_torch():
            from ..transport.cpu_plane import SocketStreamIO

            return SocketStreamIO.resolve_local_ip("127.0.0.1")
        return "127.0.0.1"

    def transport_capabilities(self) -> dict[str, Any]:
        """Return server transport capability metadata for discovery and diagnostics."""
        protocols = (
            ["connection", "ws-stream", "http-frame", "http-msgpack", "http-json"]
            if self._has_connection_runtime()
            else ["ws-stream", "http-frame", "http-msgpack", "http-json"]
        )
        return {
            "version": 2,
            "host_id": self._get_host_id(),
            "pid": os.getpid(),
            "protocols": protocols,
            "json_tagged": True,
            "handshake_path": self.HANDSHAKE_PATH,
            "ws_stream_path": self.WS_STREAM_PATH,
        }

    @staticmethod
    def _compile_path_pattern(path: str) -> re.Pattern[str]:
        """Compile a ``{param}`` route template into an anchored regex."""
        parts: list[str] = []
        pos = 0
        for match in re.finditer(r"\{([^{}:/]+)\}", path):
            parts.append(re.escape(path[pos : match.start()]))
            parts.append(f"(?P<{match.group(1)}>[^/]+)")
            pos = match.end()
        parts.append(re.escape(path[pos:]))
        return re.compile("^" + "".join(parts) + "$")

    def _resolve_route(
        self,
        method: str,
        path: str,
        params: dict[str, str],
    ) -> tuple[_AdaptedRouteHandler | None, dict[str, str]]:
        handler = self._routes.get((method, path))
        if handler is not None:
            return handler, params
        for route_method, pattern, route_handler in self._pattern_routes:
            if route_method == method:
                matched = pattern.match(path)
                if matched is not None:
                    return route_handler, {**params, **matched.groupdict()}
        return None, params

    @staticmethod
    def _response_to_rpc_envelope(result: Any) -> dict[str, Any]:
        """Convert a route handler return value into a ``ws-stream`` / ``connection`` envelope."""
        if isinstance(result, HTTPResponse):
            raw = result.body
            ct = next(
                (
                    v.split(";", 1)[0].strip().lower()
                    for k, v in result.headers.items()
                    if k.lower() == "content-type"
                ),
                "",
            )
            if result.status >= 400:
                err_msg = _extract_error_text(raw, ct, f"HTTP {result.status}")
                err_env: dict[str, Any] = {
                    "__err__": err_msg,
                    "__status__": int(result.status),
                }
                err_code = next(
                    (
                        v
                        for k, v in result.headers.items()
                        if k.lower() == HTTPServer.RPC_ERROR_CODE_HEADER.lower()
                    ),
                    None,
                )
                if err_code is not None:
                    err_env["__code__"] = err_code
                return err_env
            if _is_msgpack_content_type(ct):
                return {
                    "__ok__": (
                        None
                        if not raw
                        else msgpack.unpackb(raw, raw=False, strict_map_key=False)
                    )
                }
            if raw and (ct == "application/json" or ct.endswith("+json")):
                return {"__ok__": json.loads(raw.decode("utf-8"))}
            return {"__ok__": raw}
        if isinstance(result, web.Response):
            raw = (
                bytes(result.body)
                if isinstance(result.body, (bytes, bytearray, memoryview))
                else b""
            )
            if result.status >= 400:
                err_msg = _extract_error_text(
                    raw, result.content_type or "", result.reason or ""
                )
                err_env = {"__err__": err_msg, "__status__": int(result.status)}
                err_code = result.headers.get(HTTPServer.RPC_ERROR_CODE_HEADER)
                if err_code is not None:
                    err_env["__code__"] = err_code
                return err_env
            ct = (result.content_type or "").lower()
            if _is_msgpack_content_type(ct):
                return {
                    "__ok__": (
                        None
                        if not raw
                        else msgpack.unpackb(raw, raw=False, strict_map_key=False)
                    )
                }
            if raw and (ct == "application/json" or ct.endswith("+json")):
                return {"__ok__": json.loads(raw.decode("utf-8"))}
            return {"__ok__": raw}
        return {"__ok__": result}

    @staticmethod
    def _split_path_and_query(
        path: str, params: dict[str, str] | None = None
    ) -> tuple[str, dict[str, str]]:
        """Split an optional ``?query`` suffix from ``path`` and merge with ``params``."""
        if "?" in path:
            parts = urlsplit(path)
            merged = dict(parse_qsl(parts.query, keep_blank_values=True))
            if params:
                merged.update(params)
            return parts.path or "/", merged
        return path, dict(params) if params else {}

    def _extract_envelope_request(
        self, envelope: dict[str, Any]
    ) -> tuple[str, str, Any, dict[str, str]]:
        method = str(envelope.get("method", "POST")).upper()
        raw_path = str(envelope.get("path", ""))
        raw_params = envelope.get("params")
        explicit_params = (
            {str(k): str(v) for k, v in raw_params.items()}
            if isinstance(raw_params, dict)
            else None
        )
        path, params = self._split_path_and_query(raw_path, explicit_params)
        return method, path, envelope.get("payload"), params

    def _register_builtin_routes(self) -> None:
        async def _transport_info(_request: web.Request) -> web.Response:
            return web.json_response(self.transport_capabilities())

        async def _handshake(request: web.Request) -> web.Response:
            if not self._has_connection_runtime():
                return web.json_response(
                    {
                        "error": (
                            "Connection upgrade requires the RLinf scheduler "
                            "connection runtime on the server; use ws-stream or http-frame."
                        )
                    },
                    status=501,
                )
            if self._closed:
                return web.json_response(
                    {"error": "HTTPServer is shutting down."}, status=503
                )
            if self._handshake_sem is None:
                self._handshake_sem = asyncio.Semaphore(self._max_pending_handshakes)
            await self._handshake_sem.acquire()
            sem_released = False

            def _release_handshake_slot() -> None:
                nonlocal sem_released
                if not sem_released:
                    sem_released = True
                    assert self._handshake_sem is not None
                    self._handshake_sem.release()

            try:
                if self._closed:
                    _release_handshake_slot()
                    return web.json_response(
                        {"error": "HTTPServer is shutting down."}, status=503
                    )
                body = await request.json()
                if self._closed:
                    _release_handshake_slot()
                    return web.json_response(
                        {"error": "HTTPServer is shutting down."}, status=503
                    )
                raw_client_peer = body.get("client_peer")
                if not isinstance(raw_client_peer, dict):
                    _release_handshake_slot()
                    return web.json_response(
                        {"error": "Missing 'client_peer' in connection handshake."},
                        status=400,
                    )
                (
                    _dist,
                    _AcceleratorType,
                    _AccelPlane,
                    _SocketStreamIO,
                    _Connection,
                    ConnectionSpec,
                    PeerSpec,
                ) = self._import_connection_runtime()
                client_peer = PeerSpec.from_wire_dict({**raw_client_peer, "rank": 1})
                if client_peer.ip in ("127.0.0.1", "::1", "0.0.0.0", "") and (
                    request.remote and request.remote not in ("127.0.0.1", "::1")
                ):
                    client_peer = dataclasses.replace(
                        client_peer, ip=str(request.remote)
                    )
                advertised_ip = self._resolve_advertised_ip(request)
                conn_id = uuid.uuid4().hex[:16]
                io_timeout = (
                    timedelta(seconds=self._connection_timeout_s)
                    if self._connection_timeout_s is not None
                    else timedelta(days=1)
                )
                handshake_timeout = timedelta(
                    seconds=(
                        min(
                            max(
                                self._connection_timeout_s,
                                self._MIN_HANDSHAKE_TIMEOUT_S,
                            ),
                            self._DEFAULT_HANDSHAKE_TIMEOUT_S,
                        )
                        if self._connection_timeout_s is not None
                        else self._DEFAULT_HANDSHAKE_TIMEOUT_S
                    )
                )

                effective_device = self._resolve_local_device()

                def _prepare_handshake() -> tuple[PeerSpec, TCPStore]:
                    srv_peer = self._build_local_peer_spec(
                        advertised_ip, local_device=effective_device
                    )
                    # PyTorch's TCPStore(is_master=True) binds dual-stack [::]:0
                    # when IPv6 is enabled, but maps IPv4 host_name values to
                    # ::ffff:<ipv4> on its internal self-connect, bypassing
                    # /etc/hosts in glibc getnameinfo() and sending UDP DNS PTR
                    # queries. Use "::1" whenever dual-stack IPv6 loopback works.
                    store_bind = (
                        "::1"
                        if self._supports_ipv6_loopback()
                        else "127.0.0.1"
                        if self._host in ("127.0.0.1", "localhost")
                        else "::1"
                        if self._host == "::1"
                        else "0.0.0.0"
                        if ":" not in self._host
                        else "::"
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
                server_peer, store = await loop.run_in_executor(
                    self._get_handshake_executor(), _prepare_handshake
                )
                if self._closed:
                    del store
                    _release_handshake_slot()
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
                        release_handshake_slot=_release_handshake_slot,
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
            except BaseException:
                _release_handshake_slot()
                raise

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
                timeout=self.WS_CLOSE_TIMEOUT_S,
                max_msg_size=self._DEFAULT_CLIENT_MAX_SIZE,
            )
            await ws.prepare(request)
            ws_id = f"ws-{next(self._ws_counter)}"
            if not self._emit_ws_open(ws_id):
                await self._close_ws_bounded(ws)
                return ws
            self._ws_connections[ws_id] = ws
            stream = WebSocketStream(ws, self._codec)
            ws_send_lock = asyncio.Lock()
            inflight_tasks: set[asyncio.Task[None]] = set()
            ws_broken = False

            async def _send_ws_reply(reply: dict[str, Any], req_id: Any) -> None:
                nonlocal ws_broken
                if req_id is not None:
                    reply["__id__"] = req_id
                try:
                    encoded = self._codec.encode(reply)
                except Exception as exc:
                    err_reply: dict[str, Any] = {
                        "__err__": f"Failed to encode reply: {exc}",
                        "__status__": 500,
                    }
                    if req_id is not None:
                        err_reply["__id__"] = req_id
                    encoded = self._codec.encode(err_reply)
                async with ws_send_lock:
                    if ws_broken or ws.closed or self._closed:
                        return
                    try:
                        await ws.send_bytes(encoded)  # type: ignore[arg-type]
                    except (
                        ConnectionResetError,
                        aiohttp.ClientConnectionResetError,
                        EOFError,
                    ):
                        ws_broken = True

            async def _handle_ws_envelope(envelope: Any) -> None:
                req_id = envelope.get("__id__") if isinstance(envelope, dict) else None
                if not isinstance(envelope, dict) or "path" not in envelope:
                    await _send_ws_reply(
                        {"__err__": "Malformed WebSocket RPC envelope."}, req_id
                    )
                    return
                method, path, payload, params = self._extract_envelope_request(envelope)
                handler, route_params = self._resolve_route(method, path, params)
                if handler is None:
                    await _send_ws_reply(
                        {
                            "__err__": f"Unknown route {method} {path!r}.",
                            "__status__": 404,
                        },
                        req_id,
                    )
                    return
                try:
                    result = await handler(payload, route_params)
                except RPCError as exc:
                    reply: dict[str, Any] = {
                        "__err__": exc.message,
                        "__status__": exc.status,
                    }
                    if exc.code is not None:
                        reply["__code__"] = exc.code
                except web.HTTPException as exc:
                    reply = {
                        "__err__": exc.text or exc.reason,
                        "__status__": exc.status,
                    }
                except Exception as exc:
                    reply = {"__err__": str(exc), "__status__": 500}
                else:
                    reply = self._response_to_rpc_envelope(result)
                await _send_ws_reply(reply, req_id)

            try:
                while not ws_broken:
                    try:
                        envelope = await stream.recv()
                    except EOFError:
                        break
                    except (ValueError, ImportError) as exc:
                        try:
                            async with ws_send_lock:
                                await stream.send(
                                    {"__err__": str(exc), "__status__": 400}
                                )
                        except (
                            ConnectionResetError,
                            aiohttp.ClientConnectionResetError,
                            EOFError,
                        ):
                            break
                        continue
                    task = asyncio.create_task(_handle_ws_envelope(envelope))
                    inflight_tasks.add(task)
                    task.add_done_callback(inflight_tasks.discard)
            finally:
                ws_broken = True
                pending = list(inflight_tasks)
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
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
        store: Store,
        timeout: timedelta,
        handshake_timeout: timedelta,
        cancelled: threading.Event,
        *,
        local_device: torch.device | None = None,
        release_handshake_slot: Callable[[], None] | None = None,
    ) -> None:
        (
            _dist,
            _AcceleratorType,
            _AccelPlane,
            _SocketStreamIO,
            ConnectionCls,
            _ConnectionSpec,
            _PeerSpec,
        ) = self._import_connection_runtime()
        conn_box: list[Connection | None] = [None]
        peer_dead = False
        opened_traced = False
        effective_device = (
            local_device if local_device is not None else self._local_device
        )

        def _create_conn() -> Connection:
            created = ConnectionCls(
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
            if release_handshake_slot is not None:
                release_handshake_slot()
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

                def _on_socket_ready(sock_or_none: socket.socket | None) -> None:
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

            conn_send_lock = asyncio.Lock()
            inflight_tasks: set[asyncio.Task[None]] = set()
            send_failed = False
            serve_task = asyncio.current_task()

            async def _send_conn_reply(reply: dict[str, Any], req_id: Any) -> None:
                nonlocal peer_dead, send_failed
                if req_id is not None:
                    reply["__id__"] = req_id
                async with conn_send_lock:
                    if cancelled.is_set() or send_failed or self._closed:
                        return
                    try:
                        if not conn.try_send_inline(reply):
                            await asyncio.to_thread(conn.send, reply)
                    except (EOFError, ConnectionError, OSError, TransportError):
                        send_failed = True
                        peer_dead = True
                        if serve_task is not None and not serve_task.done():
                            serve_task.cancel()
                    except Exception as exc:
                        err_reply: dict[str, Any] = {
                            "__err__": f"Failed to encode reply: {exc}",
                            "__status__": 500,
                        }
                        if req_id is not None:
                            err_reply["__id__"] = req_id
                        try:
                            if not conn.try_send_inline(err_reply):
                                await asyncio.to_thread(conn.send, err_reply)
                        except (EOFError, ConnectionError, OSError, TransportError):
                            send_failed = True
                            peer_dead = True
                            if serve_task is not None and not serve_task.done():
                                serve_task.cancel()

            async def _handle_conn_req(req: dict[str, Any]) -> None:
                req_id = req.get("__id__")
                method, path, payload, params = self._extract_envelope_request(req)
                handler, route_params = self._resolve_route(method, path, params)
                if handler is None:
                    await _send_conn_reply(
                        {
                            "__err__": f"Unknown route {method} {path!r}.",
                            "__status__": 404,
                        },
                        req_id,
                    )
                    return
                try:
                    result = await handler(payload, route_params)
                except RPCError as exc:
                    reply: dict[str, Any] = {
                        "__err__": exc.message,
                        "__status__": exc.status,
                    }
                    if exc.code is not None:
                        reply["__code__"] = exc.code
                except web.HTTPException as exc:
                    reply = {
                        "__err__": exc.text or exc.reason,
                        "__status__": exc.status,
                    }
                except Exception as exc:
                    reply = {"__err__": str(exc), "__status__": 500}
                else:
                    reply = self._response_to_rpc_envelope(result)
                await _send_conn_reply(reply, req_id)

            # Server-side 2-rank Connection receive loop:
            # - Drain ready small inline frames directly on the event loop
            #   (yielding every 16 frames to avoid starving other coroutines).
            # - Otherwise wait for socket readability via loop.add_reader and
            #   offload blocking/large tensor receives to a worker thread.
            # - Dispatch each request concurrently by its "__id__" correlation tag.
            try:
                inline_streak = 0
                while not send_failed:
                    if conn.peek_next_recv_inline_ready():
                        req = conn.recv()
                        inline_streak += 1
                        if inline_streak >= 16:
                            inline_streak = 0
                            await asyncio.sleep(0)
                    else:
                        inline_streak = 0
                        await _wait_next_recv_readable()
                        if conn.peek_next_recv_inline_ready():
                            req = conn.recv()
                        else:
                            req = await asyncio.to_thread(conn.recv)
                    if not isinstance(req, dict) or req.get("__close__"):
                        break
                    task = asyncio.create_task(_handle_conn_req(req))
                    inflight_tasks.add(task)
                    task.add_done_callback(inflight_tasks.discard)
            finally:
                cancelled.set()
                pending = list(inflight_tasks)
                if pending:
                    if peer_dead and conn_box[0] is not None:
                        with contextlib.suppress(Exception):
                            conn_box[0].abort_local("HTTPServer connection closing")
                    for task in pending:
                        task.cancel()
                    if not loop.is_closed():
                        await asyncio.gather(*pending, return_exceptions=True)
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
            if release_handshake_slot is not None:
                release_handshake_slot()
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

    def _get_send_ring(self) -> StagingRingBuffer:
        if self._send_ring is None:
            self._send_ring = StagingRingBuffer(self._DEFAULT_STAGING_RING_BYTES)
        return self._send_ring

    def _register_route(
        self,
        method: str,
        path: str,
        handler: _HandlerT,
    ) -> _HandlerT:
        """Register a unified route served over Connection, WS, RLF1 HTTP, and JSON."""
        verb = method.upper()
        adapted = self._adapt_route_handler(verb, handler)
        if "{" in path:
            self._pattern_routes.append(
                (verb, self._compile_path_pattern(path), adapted)
            )
        else:
            self._routes[(verb, path)] = adapted

        async def _http_handler(request: web.Request) -> web.StreamResponse:
            content_type = (request.content_type or "").lower()
            accept = (request.headers.get("Accept") or "").lower()
            is_frame_req = content_type == BinaryFrameCodec.CONTENT_TYPE
            wants_frame = is_frame_req or (BinaryFrameCodec.CONTENT_TYPE in accept)
            is_msgpack_req = _is_msgpack_content_type(content_type)
            wants_msgpack = not wants_frame and (
                is_msgpack_req
                or any(_is_msgpack_content_type(part) for part in accept.split(","))
            )
            tagged_json = (
                not wants_frame
                and not wants_msgpack
                and request.headers.get(self.JSON_TAGGED_HEADER) == "1"
            )
            payload: Any = None
            try:
                if verb == "POST":
                    if is_frame_req:
                        raw = await request.read()
                        payload = self._codec.decode(raw)
                    elif is_msgpack_req:
                        raw = await request.read()
                        if raw:
                            payload = msgpack.unpackb(
                                raw, raw=False, strict_map_key=False
                            )
                    elif request.can_read_body:
                        raw = await request.read()
                        if raw:
                            payload = self._from_json_compatible(
                                json.loads(raw.decode("utf-8"))
                            )
            except (
                ValueError,
                KeyError,
                TypeError,
                ImportError,
                msgpack.ExtraData,
                msgpack.FormatError,
                msgpack.StackError,
            ) as exc:
                return web.json_response(
                    {"error": str(exc)},
                    status=400,
                    headers={self.RPC_ERROR_HEADER: "1"},
                )

            try:
                route_params = {**dict(request.query), **dict(request.match_info)}
                result = await adapted(payload, route_params)
            except RPCError as exc:
                err_headers = {self.RPC_ERROR_HEADER: "1"}
                err_body: dict[str, Any] = {"error": exc.message}
                if exc.code is not None:
                    err_headers[self.RPC_ERROR_CODE_HEADER] = exc.code
                    err_body["code"] = exc.code
                return web.json_response(
                    err_body,
                    status=exc.status,
                    headers=err_headers,
                )
            except web.HTTPException as exc:
                if exc.status >= 400:
                    exc.headers[self.RPC_ERROR_HEADER] = "1"
                raise
            except Exception as exc:
                return web.json_response(
                    {"error": str(exc)},
                    status=500,
                    headers={self.RPC_ERROR_HEADER: "1"},
                )

            if isinstance(result, HTTPResponse):
                resp_headers = dict(result.headers)
                if result.status >= 400:
                    _set_header_ci(
                        resp_headers, self.RPC_ERROR_HEADER, "1", overwrite=True
                    )
                return web.Response(
                    status=result.status,
                    headers=resp_headers,
                    body=result.body,
                )

            if isinstance(result, web.StreamResponse):
                if result.status >= 400:
                    result.headers[self.RPC_ERROR_HEADER] = "1"
                return result

            if wants_msgpack:
                try:
                    return web.Response(
                        body=msgpack.packb(result, use_bin_type=True),
                        content_type=self.MSGPACK_CONTENT_TYPE,
                    )
                except Exception as exc:
                    return web.json_response(
                        {"error": f"Failed to encode msgpack reply: {exc}"},
                        status=500,
                        headers={self.RPC_ERROR_HEADER: "1"},
                    )

            if not wants_frame:
                try:
                    return web.json_response(
                        self._to_json_compatible(
                            result, tag_bytes=tagged_json, tag_tensors=tagged_json
                        )
                    )
                except Exception as exc:
                    return web.json_response(
                        {"error": f"Failed to encode reply: {exc}"},
                        status=500,
                        headers={self.RPC_ERROR_HEADER: "1"},
                    )

            try:
                with self._codec.encode_frame(
                    result,
                    ring=self._get_send_ring(),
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
            except Exception as exc:
                return web.json_response(
                    {"error": f"Failed to encode reply: {exc}"},
                    status=500,
                    headers={self.RPC_ERROR_HEADER: "1"},
                )

        self._app.router.add_route(verb, path, _http_handler)
        return handler

    @overload
    def get(
        self, path: str, handler: None = None
    ) -> Callable[[_HandlerT], _HandlerT]: ...

    @overload
    def get(self, path: str, handler: _HandlerT) -> _HandlerT: ...

    def get(
        self,
        path: str,
        handler: _HandlerT | None = None,
    ) -> _HandlerT | Callable[[_HandlerT], _HandlerT]:
        """Register a ``GET`` route as a decorator or direct call.

        Accepts either sync or async handlers taking ``()`` or ``(params)``.
        """
        if handler is not None:
            return self._register_route("GET", path, handler)

        def _decorator(fn: _HandlerT) -> _HandlerT:
            return self._register_route("GET", path, fn)

        return _decorator

    @overload
    def post(
        self, path: str, handler: None = None
    ) -> Callable[[_HandlerT], _HandlerT]: ...

    @overload
    def post(self, path: str, handler: _HandlerT) -> _HandlerT: ...

    def post(
        self,
        path: str,
        handler: _HandlerT | None = None,
    ) -> _HandlerT | Callable[[_HandlerT], _HandlerT]:
        """Register a ``POST`` route as a decorator or direct call.

        Accepts either sync or async handlers taking ``()``, ``(data)``, or
        ``(data, params)``.
        """
        if handler is not None:
            return self._register_route("POST", path, handler)

        def _decorator(fn: _HandlerT) -> _HandlerT:
            return self._register_route("POST", path, fn)

        return _decorator

    @overload
    def delete(
        self, path: str, handler: None = None
    ) -> Callable[[_HandlerT], _HandlerT]: ...

    @overload
    def delete(self, path: str, handler: _HandlerT) -> _HandlerT: ...

    def delete(
        self,
        path: str,
        handler: _HandlerT | None = None,
    ) -> _HandlerT | Callable[[_HandlerT], _HandlerT]:
        """Register a ``DELETE`` route as a decorator or direct call.

        Accepts either sync or async handlers taking ``()`` or ``(params)``.
        """
        if handler is not None:
            return self._register_route("DELETE", path, handler)

        def _decorator(fn: _HandlerT) -> _HandlerT:
            return self._register_route("DELETE", path, fn)

        return _decorator

    @overload
    def websocket(
        self, path: str, handler: None = None
    ) -> Callable[[_WSHandlerT], _WSHandlerT]: ...

    @overload
    def websocket(self, path: str, handler: _WSHandlerT) -> _WSHandlerT: ...

    def websocket(
        self,
        path: str,
        handler: _WSHandlerT | None = None,
    ) -> _WSHandlerT | Callable[[_WSHandlerT], _WSHandlerT]:
        """Register a bidirectional WebSocket binary-frame route.

        Can be used as ``@server.websocket("/stream")`` or
        ``server.websocket("/stream", fn)``. The handler receives a
        :class:`WebSocketStream`.
        """

        def _register(fn: _WSHandlerT) -> _WSHandlerT:
            if not callable(fn):
                raise TypeError(f"Expected a callable WebSocket handler, got {fn!r}.")

            async def _ws_handler(request: web.Request) -> web.WebSocketResponse:
                if self._closed:
                    raise web.HTTPServiceUnavailable(
                        text="HTTPServer is shutting down."
                    )
                ws = web.WebSocketResponse(
                    timeout=self.WS_CLOSE_TIMEOUT_S,
                    max_msg_size=self._DEFAULT_CLIENT_MAX_SIZE,
                )
                await ws.prepare(request)
                ws_id = f"ws-{next(self._ws_counter)}"
                if not self._emit_ws_open(ws_id):
                    await self._close_ws_bounded(ws)
                    return ws
                self._ws_connections[ws_id] = ws
                stream = WebSocketStream(ws, self._codec)
                try:
                    res = fn(stream)
                    if inspect.isawaitable(res):
                        await res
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
            return fn

        if handler is not None:
            return _register(handler)
        return _register

    def is_on_current_loop(self) -> bool:
        """Return whether this server is running on the caller's active event loop."""
        if self._closed or self._loop is None:
            return False
        try:
            return self._loop is asyncio.get_running_loop()
        except RuntimeError:
            return False

    async def dispatch_local(self, method: str, path: str, payload: Any = None) -> Any:
        """Invoke a registered route handler directly in-process without serialization."""
        if self._closed or not self._started:
            raise RPCError(503, "HTTPServer is not running.")
        clean_path, params = self._split_path_and_query(path)
        handler, route_params = self._resolve_route(method.upper(), clean_path, params)
        if handler is None:
            raise RPCError(404, f"Unknown route {method.upper()} {clean_path!r}.")
        try:
            result = await handler(payload, route_params)
        except RPCError:
            raise
        except web.HTTPException as exc:
            raise RPCError(int(exc.status), str(exc.text or exc.reason)) from exc
        except Exception as exc:
            raise RPCError(500, str(exc)) from exc
        envelope = self._response_to_rpc_envelope(result)
        if "__err__" in envelope:
            raw_code = envelope.get("__code__")
            raise RPCError(
                int(envelope.get("__status__", 500)),
                str(envelope["__err__"]),
                code=str(raw_code) if raw_code is not None else None,
            )
        return envelope["__ok__"]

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
        self._closed = True
        self._teardown_sync_handles(emit_close_traces=True)
        self._bound_port = None
        self._loop = None
        self._finalize_server_close_traces()

    async def __aenter__(self) -> HTTPServer:
        """Start the server on async context entry."""
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the server on async context exit."""
        del exc_type, exc, tb
        await self.close()


class SyncHTTPClient:
    """Synchronous facade over :class:`HTTPClient` backed by a background event loop."""

    def __init__(
        self,
        url: str,
        *,
        transport: TransportMode = "auto",
        compression: CompressionCodec = "none",
        device: torch.device | str | None = None,
        timeout_s: float | None = None,
        connect_timeout_s: float | None = None,
        keepalive_timeout_s: float | None = None,
        max_connections: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Create a synchronous HTTP client for ``url``.

        Args:
            url: Target server base URL.
            transport: Transport mode (``"auto"``, ``"connection"``,
                ``"ws-stream"``, ``"http-frame"``, ``"http-msgpack"``, or
                ``"http-json"``).
            compression: Optional payload compression (``"none"``, ``"lz4"``,
                or ``"zstd"``).
            device: Optional PyTorch device for 2-rank accelerator transfers.
            timeout_s: Optional default request timeout in seconds (``None``
                disables per-request timeouts while keeping handshakes bounded).
            connect_timeout_s: Optional TCP connect timeout in seconds.
            keepalive_timeout_s: Optional idle keep-alive timeout in seconds.
            max_connections: Optional connection pool size limit.
            headers: Optional default HTTP headers.
        """
        self._client = HTTPClient(
            url,
            transport=transport,
            compression=compression,
            device=device,
            timeout_s=timeout_s,
            connect_timeout_s=connect_timeout_s,
            keepalive_timeout_s=keepalive_timeout_s,
            max_connections=max_connections,
            headers=headers,
        )

    @classmethod
    def _from_async(cls, client: HTTPClient) -> SyncHTTPClient:
        wrapper = cls.__new__(cls)
        wrapper._client = client
        return wrapper

    @property
    def url(self) -> str:
        """Return the normalized target server URL."""
        return self._client.url

    @property
    def transport(self) -> str | None:
        """Return the active transport mode (``None`` until first request in auto mode)."""
        return self._client.transport

    @property
    def connection(self) -> Connection | None:
        """Return the underlying 2-rank :class:`Connection`, if active."""
        return self._client.connection

    @property
    def closed(self) -> bool:
        """Return whether the underlying client has been closed."""
        return self._client.closed

    def request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | bytearray | memoryview | None = None,
        json: Any = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> HTTPResponse:
        """Send a synchronous raw HTTP request without RLinf transport probing."""
        return self._client._run_sync(
            self._client.request(
                method,
                path,
                data=data,
                json=json,
                params=params,
                headers=headers,
                timeout_s=timeout_s,
            )
        )

    def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a synchronous ``GET`` request (per-request ``headers`` apply only to HTTP modes)."""
        return self._client._run_sync(
            self._client.get(path, params=params, headers=headers, timeout_s=timeout_s)
        )

    def post(
        self,
        path: str,
        data: Any = None,
        *,
        params: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a synchronous ``POST`` request (per-request ``headers`` apply only to HTTP modes)."""
        return self._client._run_sync(
            self._client.post(
                path, data, params=params, headers=headers, timeout_s=timeout_s
            )
        )

    def delete(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a synchronous ``DELETE`` request (per-request ``headers`` apply only to HTTP modes)."""
        return self._client._run_sync(
            self._client.delete(
                path, params=params, headers=headers, timeout_s=timeout_s
            )
        )

    def close(self) -> None:
        """Synchronously close the underlying client and its background loop."""
        self._client.close_sync()

    def __enter__(self) -> SyncHTTPClient:
        """Return self on sync context entry."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the client on sync context exit."""
        del exc_type, exc, tb
        self.close()


class _ClientHandles:
    """Mutable transport handles owned by an HTTPClient without back-references."""

    __slots__ = (
        "client_id",
        "trace_lock",
        "close_trace_emitted",
        "session",
        "conn",
        "ws_stream",
        "conn_detach_reader",
    )

    def __init__(self, client_id: str) -> None:
        self.client_id = client_id
        self.trace_lock = threading.Lock()
        self.close_trace_emitted = False
        self.session: aiohttp.ClientSession | None = None
        self.conn: Connection | None = None
        self.ws_stream: WebSocketStream | None = None
        self.conn_detach_reader: Callable[[], None] | None = None

    def detach_reader(self) -> None:
        """Detach any installed event-loop reader callback idempotently."""
        detach = self.conn_detach_reader
        self.conn_detach_reader = None
        if detach is not None:
            with contextlib.suppress(Exception):
                detach()

    def emit_close_trace(self) -> None:
        """Emit the client close trace event at most once."""
        with self.trace_lock:
            if not self.close_trace_emitted:
                emit_scheduler_trace("http_client_close", client_id=self.client_id)
                self.close_trace_emitted = True

    def close_sync(self) -> None:
        """Synchronously close any remaining handles and emit close trace."""
        self.detach_reader()
        conn = self.conn
        self.conn = None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close(peer_dead=True)
        self.ws_stream = None
        session = self.session
        self.session = None
        if session is not None:
            HTTPClient._close_session_sync(session)
        self.emit_close_trace()

    def close_on_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Tear down remaining handles on a stopped loop before closing it."""
        self.detach_reader()
        if self.conn is not None:
            with contextlib.suppress(Exception):
                self.conn.abort_local("HTTPClient loop stopping")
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
        ws = self.ws_stream
        self.ws_stream = None
        if ws is not None:
            with contextlib.suppress(Exception):
                loop.run_until_complete(asyncio.wait_for(ws.close(), timeout=1.0))
        if self.session is not None and not self.session.closed:
            with contextlib.suppress(Exception):
                loop.run_until_complete(
                    asyncio.wait_for(self.session.close(), timeout=1.5)
                )
        with contextlib.suppress(Exception):
            loop.run_until_complete(loop.shutdown_asyncgens())
        self.close_sync()


class HTTPClient:
    """Async client negotiating RLinf :class:`Connection`, WebSocket, or HTTP."""

    _DEFAULT_STAGING_RING_BYTES: ClassVar[int] = 4 * 1024 * 1024
    _DEFAULT_COALESCE_THRESHOLD_BYTES: ClassVar[int] = 256 * 1024
    _DEFAULT_DIRECT_THRESHOLD_BYTES: ClassVar[int] = 64 * 1024

    def __init__(
        self,
        url: str,
        *,
        transport: TransportMode = "auto",
        compression: CompressionCodec = "none",
        device: torch.device | str | None = None,
        timeout_s: float | None = None,
        connect_timeout_s: float | None = None,
        keepalive_timeout_s: float | None = None,
        max_connections: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize the client for ``url`` without opening sockets yet.

        Args:
            url: Target server base URL.
            transport: Transport mode (``"auto"``, ``"connection"``,
                ``"ws-stream"``, ``"http-frame"``, ``"http-msgpack"``, or
                ``"http-json"``).
            compression: Optional payload compression (``"none"``, ``"lz4"``,
                or ``"zstd"``).
            device: Optional PyTorch device (e.g. ``"cuda:0"`` or ``"cpu"``) for
                2-rank accelerator transfers. Requires PyTorch when specified.
            timeout_s: Optional default request timeout in seconds (``None``
                disables per-request timeouts while keeping handshakes bounded).
            connect_timeout_s: Optional TCP connect timeout in seconds.
            keepalive_timeout_s: Optional idle keep-alive timeout in seconds.
            max_connections: Optional connection pool size limit (defaults to 64).
            headers: Optional default HTTP headers.
        """
        if transport not in (
            "auto",
            "connection",
            "ws-stream",
            "http-frame",
            "http-msgpack",
            "http-json",
        ):
            raise ValueError(
                f"Unsupported transport mode {transport!r}; expected one of "
                "'auto', 'connection', 'ws-stream', 'http-frame', "
                "'http-msgpack', 'http-json'."
            )
        torch_mod = _torch
        if transport == "connection" and torch_mod is None:
            raise ImportError(
                "transport='connection' requires PyTorch ('torch'); use "
                "transport='auto', 'ws-stream', 'http-frame', 'http-msgpack', "
                "or 'http-json'."
            )
        if device is not None and torch_mod is None:
            raise ImportError(
                "Setting 'device' on HTTPClient requires PyTorch ('torch')."
            )
        self._base_url = url.rstrip("/")
        self._requested_transport: TransportMode = transport
        self._negotiated_transport: str | None = (
            None if transport == "auto" else transport
        )
        self._json_tagged: bool | None = None
        self._codec = BinaryFrameCodec(
            compression=compression,
            max_decompressed_bytes=HTTPServer._DEFAULT_CLIENT_MAX_SIZE,
        )
        self._timeout_s: float | None = None if timeout_s is None else float(timeout_s)
        self._connect_timeout_s = (
            None if connect_timeout_s is None else float(connect_timeout_s)
        )
        self._keepalive_timeout_s = (
            None if keepalive_timeout_s is None else float(keepalive_timeout_s)
        )
        self._max_connections = (
            None if max_connections is None else int(max_connections)
        )
        self._send_ring: StagingRingBuffer | None = None
        self._coalesce_threshold_bytes = self._DEFAULT_COALESCE_THRESHOLD_BYTES
        self._direct_threshold_bytes = self._DEFAULT_DIRECT_THRESHOLD_BYTES
        self._explicit_device: torch.device | None = None
        self._local_device: torch.device | None = None
        if torch_mod is not None:
            self._explicit_device = (
                torch_mod.device(device) if device is not None else None
            )
            if self._explicit_device is not None:
                self._local_device = self._explicit_device
            else:
                self._local_device = HTTPServer._current_accel_device()
        self._headers = dict(headers) if headers else {}

        self._client_id = f"http-cli-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._handles = _ClientHandles(self._client_id)
        self._conn_id: str | None = None
        self._conn_lock: asyncio.Lock | None = None
        self._conn_req_counter = itertools.count(1)
        self._conn_pending: dict[int, asyncio.Future[Any]] = {}
        self._conn_reader_task: asyncio.Task[None] | None = None
        self._ws_lock: asyncio.Lock | None = None
        self._ws_req_counter = itertools.count(1)
        self._ws_pending: dict[int, asyncio.Future[Any]] = {}
        self._ws_reader_task: asyncio.Task[None] | None = None
        self._negotiate_lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._abort_event = threading.Event()
        emit_scheduler_trace("http_client_open", client_id=self._client_id)

        self._sync_loop: asyncio.AbstractEventLoop | None = None
        self._sync_thread: threading.Thread | None = None
        self._sync_finalizer: weakref.finalize | None = None
        self._sync_lock = threading.Lock()

    @property
    def url(self) -> str:
        """Return the normalized target server URL."""
        return self._base_url

    @property
    def transport(self) -> str | None:
        """Return the active transport mode (``None`` until first request in auto mode)."""
        return self._negotiated_transport

    @property
    def connection(self) -> Connection | None:
        """Return the underlying 2-rank :class:`Connection`, if active."""
        return self._handles.conn

    @property
    def closed(self) -> bool:
        """Return whether this client has been closed."""
        return self._closed

    def sync(self) -> SyncHTTPClient:
        """Return a synchronous :class:`SyncHTTPClient` sharing this client."""
        return SyncHTTPClient._from_async(self)

    def _ensure_locks(
        self,
    ) -> tuple[asyncio.Lock, asyncio.Lock, asyncio.Lock]:
        with contextlib.suppress(RuntimeError):
            self._loop = asyncio.get_running_loop()
        if self._conn_lock is None:
            self._conn_lock = asyncio.Lock()
        if self._ws_lock is None:
            self._ws_lock = asyncio.Lock()
        if self._negotiate_lock is None:
            self._negotiate_lock = asyncio.Lock()
        return self._negotiate_lock, self._conn_lock, self._ws_lock

    def _effective_timeout_s(self, default: float = 60.0) -> float:
        return default if self._timeout_s is None else self._timeout_s

    def _build_timeout(self, timeout_s: float | None) -> aiohttp.ClientTimeout:
        if self._connect_timeout_s is not None:
            return aiohttp.ClientTimeout(
                total=timeout_s,
                sock_connect=self._connect_timeout_s,
                sock_read=timeout_s,
            )
        return aiohttp.ClientTimeout(total=timeout_s)

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        self._loop = asyncio.get_running_loop()
        if self._closed:
            self._loop = None
            raise RuntimeError("HTTPClient has been closed.")
        if self._handles.session is None or self._handles.session.closed:
            connector_kwargs: dict[str, Any] = {
                "limit": (
                    self._max_connections if self._max_connections is not None else 64
                ),
                "enable_cleanup_closed": True,
                "force_close": False,
            }
            if self._max_connections is not None:
                connector_kwargs["limit_per_host"] = 0
            if self._keepalive_timeout_s is not None:
                connector_kwargs["keepalive_timeout"] = self._keepalive_timeout_s
            connector = aiohttp.TCPConnector(**connector_kwargs)
            timeout = self._build_timeout(self._timeout_s)
            self._handles.session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                headers=self._headers,
                trust_env=False,
            )
        return self._handles.session

    def _resolve_outbound_ip(self) -> str:
        from ..transport.cpu_plane import SocketStreamIO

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
        if not HTTPServer.has_torch():
            return None
        if self._explicit_device is not None:
            return self._explicit_device
        if (
            self._sync_thread is not None
            and threading.current_thread() is self._sync_thread
        ):
            return self._local_device
        cur = HTTPServer._current_accel_device()
        if cur is not None:
            self._local_device = cur
        return self._local_device

    def _build_client_peer_spec(
        self, *, local_device: torch.device | None = None
    ) -> PeerSpec:
        (
            _dist,
            AcceleratorType,
            AccelPlane,
            SocketStreamIO,
            _Connection,
            _ConnectionSpec,
            PeerSpec,
        ) = HTTPServer._import_connection_runtime()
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

    async def _open_connection(
        self,
        *,
        timeout_s: float | None = None,
        allow_fallback: bool = False,
    ) -> Connection:
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        (
            _dist,
            _AcceleratorType,
            _AccelPlane,
            _SocketStreamIO,
            ConnectionCls,
            ConnectionSpec,
            _PeerSpec,
        ) = HTTPServer._import_connection_runtime()
        session = await self._ensure_session()
        handshake_budget = (
            timeout_s if timeout_s is not None else self._effective_timeout_s()
        )
        deadline = time.monotonic() + handshake_budget
        effective_device = self._resolve_local_device()
        client_peer = await asyncio.to_thread(
            self._build_client_peer_spec, local_device=effective_device
        )
        url = f"{self._base_url}{HTTPServer.HANDSHAKE_PATH}"
        post_timeout = _remaining_or_timeout(
            deadline, f"HTTP POST {url} timed out during connection handshake"
        )
        async with session.post(
            url,
            json={"client_peer": client_peer.to_wire_dict()},
            timeout=self._build_timeout(post_timeout),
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
        remaining = _remaining_or_timeout(
            deadline, f"Connection handshake to {self._base_url} timed out"
        )
        assert remaining is not None
        io_timeout = (
            timedelta(seconds=self._timeout_s)
            if self._timeout_s is not None
            else timedelta(days=1)
        )
        timeout = timedelta(
            seconds=min(remaining, HTTPServer._DEFAULT_HANDSHAKE_TIMEOUT_S)
        )
        hs_cancel = threading.Event()
        conn_box: list[Connection | None] = [None]

        class _ClientHandshakeAbort:
            def __init__(self, a: threading.Event, b: threading.Event) -> None:
                self._a = a
                self._b = b

            def is_set(self) -> bool:
                return self._a.is_set() or self._b.is_set()

        combined_abort = _ClientHandshakeAbort(self._abort_event, hs_cancel)

        def _connect_client() -> Connection:
            if combined_abort.is_set():
                raise RuntimeError("HTTPClient handshake cancelled before connect.")
            probe_budget = (
                min(1.0, remaining * 0.5) if allow_fallback else min(1.0, remaining)
            )
            probe_deadline = time.monotonic() + probe_budget
            store_host = connect_host
            if (
                connect_host in ("127.0.0.1", "localhost")
                and HTTPServer._supports_ipv6_loopback()
            ):
                rem = probe_deadline - time.monotonic()
                if rem > 0:
                    try:
                        with socket.create_connection(("::1", store_port), timeout=rem):
                            pass
                        store_host = "::1"
                    except OSError:
                        store_host = connect_host
            if store_host == connect_host:
                rem = probe_deadline - time.monotonic()
                if rem <= 0:
                    err_msg = (
                        f"Connection handshake to {connect_host}:{store_port} timed out"
                    )
                    if allow_fallback:
                        raise _SecondaryPortUnreachableError(err_msg)
                    raise TimeoutError(err_msg)
                try:
                    with socket.create_connection(
                        (connect_host, store_port), timeout=rem
                    ):
                        pass
                except TimeoutError as exc:
                    if allow_fallback:
                        raise _SecondaryPortUnreachableError(
                            f"Secondary TCPStore port {connect_host}:{store_port} "
                            "timed out during probe"
                        ) from exc
                    raise
            if combined_abort.is_set():
                raise RuntimeError("HTTPClient handshake cancelled before connect.")
            store = HTTPServer._create_tcp_store(
                host_name=store_host,
                port=store_port,
                world_size=2,
                is_master=False,
                timeout=timeout,
                wait_for_workers=False,
            )
            created = ConnectionCls(
                spec,
                rank=1,
                store=store,
                timeout=io_timeout,
                handshake_timeout=timeout,
                local_device=effective_device,
                small_accel_inline_bytes=self._direct_threshold_bytes,
                require_contiguous=False,
                codec=self._codec,
                start_work_queues=False,
                abort_event=combined_abort,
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
                                total=min(self._effective_timeout_s(1.0), 1.0)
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
        self._handles.conn = conn
        self._conn_id = conn_id
        loop = asyncio.get_running_loop()
        self._conn_reader_task = loop.create_task(
            self._run_conn_reader(
                weakref.ref(self),
                conn,
                self._conn_pending,
                self._handles,
                self._abort_event,
                self._base_url,
                self._effective_timeout_s(1.0),
            )
        )
        return conn

    async def _open_ws_stream(
        self, *, timeout_s: float | None = None
    ) -> WebSocketStream:
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        session = await self._ensure_session()
        handshake_budget = (
            timeout_s if timeout_s is not None else self._effective_timeout_s(15.0)
        )
        ws = await asyncio.wait_for(
            session.ws_connect(
                f"{self._base_url}{HTTPServer.WS_STREAM_PATH}",
                max_msg_size=HTTPServer._DEFAULT_CLIENT_MAX_SIZE,
            ),
            timeout=handshake_budget,
        )
        stream = WebSocketStream(ws, self._codec)
        if self._closed:
            with contextlib.suppress(Exception):
                await stream.close()
            raise RuntimeError("HTTPClient was closed during WebSocket connect.")
        self._handles.ws_stream = stream
        loop = asyncio.get_running_loop()
        self._ws_reader_task = loop.create_task(
            self._run_ws_reader(
                weakref.ref(self), stream, self._ws_pending, self._handles
            )
        )
        return stream

    async def _open_custom_ws(self, path: str) -> WebSocketStream:
        session = await self._ensure_session()
        ws = await asyncio.wait_for(
            session.ws_connect(
                f"{self._base_url}{path}",
                max_msg_size=HTTPServer._DEFAULT_CLIENT_MAX_SIZE,
            ),
            timeout=self._effective_timeout_s(),
        )
        return WebSocketStream(ws, self._codec)

    async def _probe_rlinf_transport_info(
        self,
        session: aiohttp.ClientSession,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any] | None:
        """Fetch and validate RLinf transport discovery metadata, or return None for plain HTTP."""
        probe_budget = (
            timeout_s if timeout_s is not None else self._effective_timeout_s()
        )
        async with session.get(
            f"{self._base_url}{HTTPServer.TRANSPORT_INFO_PATH}",
            timeout=self._build_timeout(probe_budget),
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

    async def _ensure_transport(self, *, timeout_s: float | None = None) -> str:
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        negotiate_lock, conn_lock, ws_lock = self._ensure_locks()
        budget_s = timeout_s if timeout_s is not None else self._effective_timeout_s()
        deadline = time.monotonic() + budget_s
        timeout_msg = f"Timed out negotiating transport with {self._base_url}"

        if self._negotiated_transport is not None:
            if (
                self._negotiated_transport == "connection"
                and self._handles.conn is None
            ):
                async with _acquire_lock(conn_lock, deadline, timeout_msg):
                    if self._closed:
                        raise RuntimeError("HTTPClient has been closed.")
                    if self._handles.conn is None:
                        rem = _remaining_or_timeout(deadline, timeout_msg)
                        await self._open_connection(timeout_s=rem)
            elif (
                self._negotiated_transport == "ws-stream"
                and self._handles.ws_stream is None
            ):
                async with _acquire_lock(ws_lock, deadline, timeout_msg):
                    if self._closed:
                        raise RuntimeError("HTTPClient has been closed.")
                    if self._handles.ws_stream is None:
                        rem = _remaining_or_timeout(deadline, timeout_msg)
                        await self._open_ws_stream(timeout_s=rem)
            elif (
                self._negotiated_transport == "http-json" and self._json_tagged is None
            ):
                async with _acquire_lock(negotiate_lock, deadline, timeout_msg):
                    if self._closed:
                        raise RuntimeError("HTTPClient has been closed.")
                    if self._json_tagged is None:
                        session = await self._ensure_session()
                        try:
                            rem = _remaining_or_timeout(deadline, timeout_msg)
                            info = await self._probe_rlinf_transport_info(
                                session, timeout_s=rem
                            )
                        except (
                            aiohttp.ClientError,
                            asyncio.TimeoutError,
                            TimeoutError,
                            OSError,
                        ) as exc:
                            raise TransportError(
                                f"Failed to reach {self._base_url} during transport probe: {exc}"
                            ) from exc
                        self._json_tagged = bool(
                            info is not None
                            and info.get("json_tagged") is True
                            and "http-json" in info["protocols"]
                        )
            return self._negotiated_transport

        # Auto-negotiation order (fastest to most portable), sharing one
        # bounded deadline so stalled peers fail once instead of per step:
        # 1) 2-rank Connection (SHM/TCP/IPC/CCL) when PyTorch is available.
        # 2) Persistent binary WebSocket (ws-stream) on the HTTP port.
        # 3) Single-request binary HTTP frames (http-frame).
        # 4) Plain JSON (http-json) only if the server replied over HTTP
        #    without RLinf metadata; transient network errors stay retryable.
        async with _acquire_lock(negotiate_lock, deadline, timeout_msg):
            if self._closed:
                raise RuntimeError("HTTPClient has been closed.")
            if self._negotiated_transport is not None:
                return self._negotiated_transport
            if HTTPServer._has_connection_runtime():
                try:
                    async with _acquire_lock(conn_lock, deadline, timeout_msg):
                        rem = _remaining_or_timeout(deadline, timeout_msg)
                        await self._open_connection(timeout_s=rem, allow_fallback=True)
                    self._negotiated_transport = "connection"
                    return "connection"
                except Exception as exc:
                    if self._closed:
                        raise
                    if (
                        isinstance(exc, (TimeoutError, asyncio.TimeoutError))
                        or time.monotonic() >= deadline
                    ):
                        raise TransportError(
                            f"Failed to reach {self._base_url} during transport negotiation: {exc}"
                        ) from exc
            try:
                async with _acquire_lock(ws_lock, deadline, timeout_msg):
                    rem = _remaining_or_timeout(deadline, timeout_msg)
                    await self._open_ws_stream(timeout_s=rem)
                self._negotiated_transport = "ws-stream"
                return "ws-stream"
            except Exception as exc:
                if self._closed:
                    raise
                if (
                    isinstance(exc, (TimeoutError, asyncio.TimeoutError))
                    or time.monotonic() >= deadline
                ):
                    raise TransportError(
                        f"Failed to reach {self._base_url} during transport negotiation: {exc}"
                    ) from exc
            session = await self._ensure_session()
            try:
                rem = _remaining_or_timeout(deadline, timeout_msg)
                info = await self._probe_rlinf_transport_info(session, timeout_s=rem)
                if info is not None and "http-frame" in info["protocols"]:
                    self._negotiated_transport = "http-frame"
                    return "http-frame"
                # Server is reachable over HTTP but does not advertise valid RLinf
                # transport capability metadata: latch plain JSON.
                self._json_tagged = False
                self._negotiated_transport = "http-json"
                return "http-json"
            except (
                aiohttp.ClientError,
                asyncio.TimeoutError,
                TimeoutError,
                OSError,
            ) as exc:
                # Server is unreachable/transiently down: do NOT permanently latch
                # http-json so the next request retries full negotiation.
                raise TransportError(
                    f"Failed to reach {self._base_url} during transport negotiation: {exc}"
                ) from exc

    def _get_send_ring(self) -> StagingRingBuffer:
        if self._send_ring is None:
            self._send_ring = StagingRingBuffer(self._DEFAULT_STAGING_RING_BYTES)
        return self._send_ring

    def _call_timeout(self, timeout_s: float | None) -> aiohttp.ClientTimeout:
        return self._build_timeout(self._timeout_s if timeout_s is None else timeout_s)

    @staticmethod
    def _fail_pending(
        pending: dict[int, asyncio.Future[Any]], exc: BaseException
    ) -> None:
        items = list(pending.values())
        pending.clear()
        for fut in items:
            if not fut.done():
                fut.set_exception(exc)

    @staticmethod
    async def _wait_conn_readable(
        conn: Connection,
        handles: _ClientHandles,
        abort_event: threading.Event,
    ) -> None:
        loop = asyncio.get_running_loop()
        sock_fut: asyncio.Future[socket.socket | None] = loop.create_future()

        def _on_socket_ready(sock_or_none: socket.socket | None) -> None:
            def _resolve() -> None:
                if not sock_fut.done():
                    sock_fut.set_result(sock_or_none)

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_resolve)

        sock, closed, ch_id = conn.register_next_recv_socket_callback(_on_socket_ready)
        if closed:
            raise EOFError("Connection transport closed.")
        if sock is None:
            try:
                sock = await sock_fut
            finally:
                conn.unregister_recv_socket_callback(ch_id, _on_socket_ready)
            if sock is None:
                raise EOFError("Connection transport closed.")
        if abort_event.is_set():
            raise EOFError("HTTPClient closed.")
        fd = sock.fileno()
        if fd < 0:
            raise EOFError("Connection socket closed.")
        ready_fut: asyncio.Future[None] = loop.create_future()
        reader_installed = False

        def _remove_reader_once() -> None:
            nonlocal reader_installed
            if reader_installed:
                reader_installed = False
                if handles.conn_detach_reader is _remove_reader_once:
                    handles.conn_detach_reader = None
                with contextlib.suppress(Exception):
                    loop.remove_reader(fd)

        def _on_readable() -> None:
            _remove_reader_once()
            if not ready_fut.done():
                ready_fut.set_result(None)

        loop.add_reader(fd, _on_readable)
        reader_installed = True
        handles.conn_detach_reader = _remove_reader_once
        try:
            await ready_fut
        finally:
            _remove_reader_once()

    @staticmethod
    async def _run_conn_reader(
        client_ref: weakref.ref[HTTPClient],
        conn: Connection,
        pending: dict[int, asyncio.Future[Any]],
        handles: _ClientHandles,
        abort_event: threading.Event,
        base_url: str,
        delete_timeout_s: float,
    ) -> None:
        # Hold only a weakref to HTTPClient so unclosed sync clients can be
        # garbage-collected even while the background loop runs this reader.
        try:
            inline_streak = 0
            while True:
                if conn.peek_next_recv_inline_ready():
                    reply = conn.recv()
                    inline_streak += 1
                    if inline_streak >= 16:
                        inline_streak = 0
                        await asyncio.sleep(0)
                else:
                    inline_streak = 0
                    await HTTPClient._wait_conn_readable(conn, handles, abort_event)
                    if conn.peek_next_recv_inline_ready():
                        reply = conn.recv()
                    else:
                        reply = await asyncio.to_thread(conn.recv)
                req_id = reply.get("__id__") if isinstance(reply, dict) else None
                if req_id is not None:
                    fut = pending.pop(int(req_id), None)
                elif len(pending) == 1:
                    _, fut = pending.popitem()
                else:
                    fut = None
                if fut is not None and not fut.done():
                    fut.set_result(reply)
        except asyncio.CancelledError:
            HTTPClient._fail_pending(
                pending, RuntimeError("HTTPClient connection closed.")
            )
            raise
        except Exception as exc:
            HTTPClient._fail_pending(pending, exc)
            if handles.conn is conn:
                client = client_ref()
                conn_id = client._conn_id if client is not None else None
                handles.conn = None
                if client is not None:
                    client._conn_id = None
                session = handles.session
                client = None
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(conn.close, peer_dead=True)
                if conn_id is not None and session is not None and not session.closed:
                    with contextlib.suppress(Exception):
                        async with session.delete(
                            f"{base_url}/__rlinf_connection__/{conn_id}",
                            timeout=aiohttp.ClientTimeout(
                                total=min(delete_timeout_s, 1.0)
                            ),
                        ) as _resp:
                            await _resp.release()
        finally:
            client = client_ref()
            if (
                client is not None
                and client._conn_reader_task is asyncio.current_task()
            ):
                client._conn_reader_task = None

    @staticmethod
    async def _run_ws_reader(
        client_ref: weakref.ref[HTTPClient],
        ws_stream: WebSocketStream,
        pending: dict[int, asyncio.Future[Any]],
        handles: _ClientHandles,
    ) -> None:
        try:
            while True:
                reply = await ws_stream.recv()
                req_id = reply.get("__id__") if isinstance(reply, dict) else None
                if req_id is not None:
                    fut = pending.pop(int(req_id), None)
                elif len(pending) == 1:
                    _, fut = pending.popitem()
                else:
                    fut = None
                if fut is not None and not fut.done():
                    fut.set_result(reply)
        except asyncio.CancelledError:
            HTTPClient._fail_pending(
                pending, RuntimeError("HTTPClient WebSocket closed.")
            )
            raise
        except Exception as exc:
            HTTPClient._fail_pending(pending, exc)
            if handles.ws_stream is ws_stream:
                handles.ws_stream = None
                with contextlib.suppress(Exception):
                    await ws_stream.close()
        finally:
            client = client_ref()
            if client is not None and client._ws_reader_task is asyncio.current_task():
                client._ws_reader_task = None

    async def _stop_conn_reader(self, *, abort_conn: bool = False) -> None:
        self._handles.detach_reader()
        task = self._conn_reader_task
        self._conn_reader_task = None
        if task is not None and not task.done():
            task.cancel()
            if abort_conn and self._handles.conn is not None:
                with contextlib.suppress(Exception):
                    self._handles.conn.abort_local("HTTPClient closing")
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.05)
            except asyncio.TimeoutError:
                if self._handles.conn is not None:
                    with contextlib.suppress(Exception):
                        self._handles.conn.abort_local("HTTPClient closing")
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await task
            except (Exception, asyncio.CancelledError):
                pass
        self._fail_pending(
            self._conn_pending, RuntimeError("HTTPClient connection closed.")
        )

    async def _stop_ws_reader(self) -> None:
        task = self._ws_reader_task
        self._ws_reader_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await task
        self._fail_pending(
            self._ws_pending, RuntimeError("HTTPClient WebSocket closed.")
        )

    async def _reset_broken_connection(self) -> None:
        await self._stop_conn_reader(abort_conn=True)
        conn = self._handles.conn
        conn_id = self._conn_id
        self._handles.conn = None
        self._conn_id = None
        if conn is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(conn.close, peer_dead=True)
        session = self._handles.session
        if conn_id is not None and session is not None and not session.closed:
            with contextlib.suppress(Exception):
                async with session.delete(
                    f"{self._base_url}/__rlinf_connection__/{conn_id}",
                    timeout=aiohttp.ClientTimeout(
                        total=min(self._effective_timeout_s(1.0), 1.0)
                    ),
                ) as _resp:
                    await _resp.release()

    async def _reset_broken_ws_stream(self) -> None:
        ws = self._handles.ws_stream
        self._handles.ws_stream = None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        await self._stop_ws_reader()

    @staticmethod
    def _unwrap_envelope_reply(path: str, reply: Any) -> Any:
        if isinstance(reply, dict):
            if "__err__" in reply:
                if "__status__" in reply:
                    raw_code = reply.get("__code__")
                    raise RPCError(
                        int(reply["__status__"]),
                        str(reply["__err__"]),
                        code=str(raw_code) if raw_code is not None else None,
                    )
                raise RuntimeError(f"Remote RPC {path!r} failed: {reply['__err__']}")
            if "__ok__" in reply:
                return reply["__ok__"]
        return reply

    async def request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | bytearray | memoryview | None = None,
        json: Any = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> HTTPResponse:
        """Send a raw HTTP request over the pooled session without transport probing.

        Releases the underlying response context before returning so callers can
        inspect status codes or retry without pinning a pooled connection.
        """
        verb = method.upper()
        url = f"{self._base_url}{path}"
        req_params: list[tuple[str, str]] | None = None
        if params is not None:
            parts = urlsplit(path)
            merged_pairs = list(parse_qsl(parts.query, keep_blank_values=True))
            merged_pairs.extend((str(k), str(v)) for k, v in params.items())
            url = f"{self._base_url}{parts.path or '/'}"
            req_params = merged_pairs or None
        session = await self._ensure_session()
        req_kwargs: dict[str, Any] = {
            "params": req_params,
            "headers": dict(headers) if headers is not None else None,
            "timeout": self._call_timeout(timeout_s),
        }
        if data is not None:
            req_kwargs["data"] = data
        if json is not None:
            req_kwargs["json"] = json
        try:
            async with session.request(verb, url, **req_kwargs) as resp:
                body = await resp.read()
                return HTTPResponse(status=resp.status, headers=resp.headers, body=body)
        except asyncio.TimeoutError as exc:
            # On Python 3.10, asyncio.TimeoutError is not a subclass of TimeoutError.
            if not isinstance(exc, TimeoutError):
                raise TimeoutError(f"HTTP {verb} {url} timed out") from exc
            raise

    @staticmethod
    async def _raise_http_error(
        resp: aiohttp.ClientResponse,
        *,
        label: str,
        verb: str,
        url: str,
    ) -> None:
        raw = await resp.read()
        err_text = _extract_error_text(raw, resp.content_type or "", resp.reason or "")
        if resp.headers.get(HTTPServer.RPC_ERROR_HEADER) == "1":
            raise RPCError(
                resp.status,
                err_text,
                code=resp.headers.get(HTTPServer.RPC_ERROR_CODE_HEADER),
            )
        raise TransportError(
            f"{label} {verb} {url} failed ({resp.status}): {err_text}",
            status=resp.status,
            body=err_text,
        )

    async def _decode_http_response(
        self,
        resp: aiohttp.ClientResponse,
        *,
        tagged_json: bool = False,
        allow_frame: bool = False,
    ) -> Any:
        ct = (resp.content_type or "").lower()
        if allow_frame and ct == BinaryFrameCodec.CONTENT_TYPE:
            raw = await resp.read()
            return None if not raw else self._codec.decode(raw)
        if resp.status == 204:
            return None
        if _is_msgpack_content_type(ct):
            raw = await resp.read()
            return (
                None
                if not raw
                else msgpack.unpackb(raw, raw=False, strict_map_key=False)
            )
        if ct == "application/json" or ct.endswith("+json"):
            raw_json = await resp.json()
            return (
                HTTPServer._from_json_compatible(raw_json) if tagged_json else raw_json
            )
        return await resp.read()

    async def _request(
        self,
        method: str,
        path: str,
        data: Any = None,
        *,
        params: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        try:
            return await self._request_impl(
                method,
                path,
                data,
                params=params,
                headers=headers,
                timeout_s=timeout_s,
            )
        except asyncio.TimeoutError as exc:
            # On Python 3.10, asyncio.TimeoutError is not a subclass of TimeoutError.
            if not isinstance(exc, TimeoutError):
                raise TimeoutError(
                    f"HTTP {method.upper()} {self._base_url}{path} timed out"
                ) from exc
            raise

    async def _send_upgraded_rpc(
        self,
        mode: Literal["connection", "ws-stream"],
        path: str,
        envelope: dict[str, Any],
        deadline: float | None,
        timeout_msg: str,
    ) -> Any:
        """Send a multiplexed RPC envelope over ``connection`` or ``ws-stream``."""
        _, conn_lock, ws_lock = self._ensure_locks()
        is_conn = mode == "connection"
        lock = conn_lock if is_conn else ws_lock
        pending = self._conn_pending if is_conn else self._ws_pending
        req_id = next(self._conn_req_counter if is_conn else self._ws_req_counter)
        envelope["__id__"] = req_id
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        # Full-duplex multiplexed RPC: register the response future before writing,
        # reconnect broken streams under the per-transport lock, and share one
        # deadline across lock wait, send, and reply.
        async with _acquire_lock(lock, deadline, timeout_msg):
            if self._closed:
                raise RuntimeError("HTTPClient has been closed.")
            rem = _remaining_or_timeout(deadline, timeout_msg)
            conn: Connection | None = None
            ws_stream: WebSocketStream | None = None
            if is_conn:
                conn = self._handles.conn
                if (
                    conn is None
                    or self._conn_reader_task is None
                    or self._conn_reader_task.done()
                ):
                    if conn is not None:
                        await self._reset_broken_connection()
                    conn = await self._open_connection(timeout_s=rem)
            else:
                ws_stream = self._handles.ws_stream
                if (
                    ws_stream is None
                    or self._ws_reader_task is None
                    or self._ws_reader_task.done()
                ):
                    if ws_stream is not None:
                        await self._reset_broken_ws_stream()
                    ws_stream = await self._open_ws_stream(timeout_s=rem)
            # Check remaining budget before mutating pending or sending so an
            # already-expired deadline does not tear down a healthy shared stream.
            _remaining_or_timeout(deadline, timeout_msg)
            pending[req_id] = fut
            try:
                if is_conn:
                    assert conn is not None
                    if not conn.try_send_inline(envelope):
                        await _await_with_deadline(
                            asyncio.to_thread(conn.send, envelope),
                            deadline,
                            timeout_msg,
                        )
                else:
                    assert ws_stream is not None
                    await _await_with_deadline(
                        ws_stream.send(envelope), deadline, timeout_msg
                    )
            except BaseException:
                pending.pop(req_id, None)
                await (
                    self._reset_broken_connection()
                    if is_conn
                    else self._reset_broken_ws_stream()
                )
                raise
        try:
            reply = await _await_with_deadline(fut, deadline, timeout_msg)
        except BaseException:
            pending.pop(req_id, None)
            raise
        return self._unwrap_envelope_reply(path, reply)

    async def _request_impl(
        self,
        method: str,
        path: str,
        data: Any = None,
        *,
        params: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        verb = method.upper()
        explicit_params = (
            {str(k): str(v) for k, v in params.items()} if params is not None else None
        )
        clean_path, merged_params = HTTPServer._split_path_and_query(
            path, explicit_params
        )
        str_params = merged_params if merged_params else None
        effective_timeout_s = self._timeout_s if timeout_s is None else timeout_s
        call_deadline = (
            time.monotonic() + effective_timeout_s
            if effective_timeout_s is not None
            else None
        )
        timeout_msg = f"HTTP {verb} {self._base_url}{clean_path} timed out"
        mode = await self._ensure_transport(timeout_s=effective_timeout_s)

        if mode == "connection" or mode == "ws-stream":
            if headers:
                raise ValueError(
                    f"Per-request headers are not supported on upgraded {mode!r} "
                    "transport; use request() or an http-* transport mode."
                )
            envelope: dict[str, Any] = {"method": verb, "path": clean_path}
            if verb == "POST":
                envelope["payload"] = data
            if str_params is not None:
                envelope["params"] = str_params
            return await self._send_upgraded_rpc(
                mode, path, envelope, call_deadline, timeout_msg
            )

        session = await self._ensure_session()
        url = f"{self._base_url}{clean_path}"
        effective_call_timeout = _remaining_or_timeout(call_deadline, timeout_msg)

        if mode == "http-json":
            tagged = bool(self._json_tagged)
            req_headers = dict(headers) if headers else {}
            if tagged:
                _set_header_ci(
                    req_headers, HTTPServer.JSON_TAGGED_HEADER, "1", overwrite=True
                )
            req_kwargs: dict[str, Any] = {
                "params": str_params,
                "headers": req_headers or None,
                "timeout": self._call_timeout(effective_call_timeout),
            }
            if verb == "POST" and data is not None:
                req_kwargs["json"] = HTTPServer._to_json_compatible(
                    data, tag_bytes=tagged, tag_tensors=tagged
                )
            async with session.request(verb, url, **req_kwargs) as resp:
                if resp.status >= 400:
                    await self._raise_http_error(
                        resp, label="HTTP JSON", verb=verb, url=url
                    )
                return await self._decode_http_response(resp, tagged_json=tagged)

        if mode == "http-msgpack":
            mp_headers = dict(headers) if headers else {}
            _set_header_ci(
                mp_headers,
                "Accept",
                HTTPServer.MSGPACK_CONTENT_TYPE,
                fallback=self._headers,
            )
            mp_body: bytes | None = None
            if verb == "POST" and data is not None:
                _set_header_ci(
                    mp_headers,
                    "Content-Type",
                    HTTPServer.MSGPACK_CONTENT_TYPE,
                    fallback=self._headers,
                )
                mp_body = msgpack.packb(data, use_bin_type=True)
            async with session.request(
                verb,
                url,
                data=mp_body,
                params=str_params,
                headers=mp_headers or None,
                timeout=self._call_timeout(effective_call_timeout),
            ) as resp:
                if resp.status >= 400:
                    await self._raise_http_error(
                        resp, label="HTTP msgpack", verb=verb, url=url
                    )
                return await self._decode_http_response(resp)

        # http-frame
        frame_headers = dict(headers) if headers else {}
        _set_header_ci(
            frame_headers,
            "Accept",
            BinaryFrameCodec.CONTENT_TYPE,
            fallback=self._headers,
        )
        body: bytes | None = None
        if verb == "POST":
            _set_header_ci(
                frame_headers,
                "Content-Type",
                BinaryFrameCodec.CONTENT_TYPE,
                overwrite=True,
            )
            with self._codec.encode_frame(
                data,
                ring=self._get_send_ring(),
                coalesce_threshold=self._coalesce_threshold_bytes,
            ) as frame:
                body = (
                    bytes(frame.chunks[0])
                    if frame.is_contiguous
                    else b"".join(bytes(c) for c in frame.chunks)
                )
        async with session.request(
            verb,
            url,
            data=body,
            params=str_params,
            headers=frame_headers,
            timeout=self._call_timeout(effective_call_timeout),
        ) as resp:
            if resp.status >= 400:
                await self._raise_http_error(
                    resp, label="HTTP frame", verb=verb, url=url
                )
            return await self._decode_http_response(resp, allow_frame=True)

    async def get(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a ``GET`` request (per-request ``headers`` apply only to HTTP modes)."""
        return await self._request(
            "GET", path, params=params, headers=headers, timeout_s=timeout_s
        )

    async def post(
        self,
        path: str,
        data: Any = None,
        *,
        params: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a ``POST`` request (per-request ``headers`` apply only to HTTP modes)."""
        return await self._request(
            "POST", path, data, params=params, headers=headers, timeout_s=timeout_s
        )

    async def delete(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        """Send a ``DELETE`` request (per-request ``headers`` apply only to HTTP modes)."""
        return await self._request(
            "DELETE", path, params=params, headers=headers, timeout_s=timeout_s
        )

    def websocket(self, path: str) -> _WebSocketConnectContext:
        """Open a bidirectional WebSocket binary stream at ``path``.

        Use as ``async with client.websocket("/stream") as ws:`` or
        ``ws = await client.websocket("/stream")``.
        """
        return _WebSocketConnectContext(self, path)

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

    @staticmethod
    def _stop_sync_loop_handle(
        loop: asyncio.AbstractEventLoop,
        thread: threading.Thread | None,
    ) -> None:
        if not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.call_soon_threadsafe(loop.stop)
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=5.0)
        if (thread is None or not thread.is_alive()) and not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.close()

    @staticmethod
    def _run_sync_loop_thread(
        loop: asyncio.AbstractEventLoop,
        ready: threading.Event,
        handles: _ClientHandles,
        abort_event: threading.Event,
    ) -> None:
        asyncio.set_event_loop(loop)
        ready.set()
        try:
            loop.run_forever()
        finally:
            abort_event.set()
            handles.close_on_loop(loop)

    async def _shutdown_sync_loop(
        self, running_loop: asyncio.AbstractEventLoop
    ) -> None:
        with self._sync_lock:
            if self._sync_loop is None or self._sync_loop is running_loop:
                return
            loop = self._sync_loop
            thread = self._sync_thread
            finalizer = self._sync_finalizer
            self._sync_loop = None
            self._sync_thread = None
            self._sync_finalizer = None
        if finalizer is not None:
            finalizer.detach()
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
        if self._handles.close_trace_emitted:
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
            negotiate_lock, conn_lock, ws_lock = self._ensure_locks()
            inflight_conn = self._handles.conn
            if inflight_conn is not None and conn_lock.locked():
                with contextlib.suppress(Exception):
                    inflight_conn.abort_local("HTTPClient closing")
            inflight_ws = self._handles.ws_stream
            if inflight_ws is not None and ws_lock.locked():
                with contextlib.suppress(Exception):
                    await inflight_ws.close()
            async with negotiate_lock:
                async with conn_lock:
                    await self._stop_conn_reader(abort_conn=False)
                    conn = self._handles.conn
                    conn_id = self._conn_id
                    self._handles.conn = None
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
                        session = self._handles.session
                        if (
                            not sent_close
                            and conn_id is not None
                            and session is not None
                            and not session.closed
                        ):
                            with contextlib.suppress(Exception):
                                async with session.delete(
                                    f"{self._base_url}/__rlinf_connection__/{conn_id}",
                                    timeout=aiohttp.ClientTimeout(
                                        total=min(self._effective_timeout_s(1.0), 1.0)
                                    ),
                                ) as _resp:
                                    await _resp.release()

                async with ws_lock:
                    if self._handles.ws_stream is not None:
                        ws = self._handles.ws_stream
                        self._handles.ws_stream = None
                        with contextlib.suppress(Exception):
                            await ws.close()
                    await self._stop_ws_reader()

                if self._handles.session is not None:
                    session = self._handles.session
                    self._handles.session = None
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

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the client on async context exit."""
        del exc_type, exc, tb
        await self.close()

    # ------------------------------------------------------------------
    # Internal synchronous event-loop support backing SyncHTTPClient
    # ------------------------------------------------------------------

    def _ensure_sync_loop_locked(self) -> asyncio.AbstractEventLoop:
        if self._closed:
            raise RuntimeError("HTTPClient has been closed.")
        if self._sync_loop is None or self._sync_loop.is_closed():
            loop = asyncio.new_event_loop()
            ready = threading.Event()
            thread = threading.Thread(
                target=self._run_sync_loop_thread,
                args=(loop, ready, self._handles, self._abort_event),
                name="rlinf-http-client-loop",
                daemon=True,
            )
            thread.start()
            ready.wait()
            self._sync_loop = loop
            self._sync_thread = thread
            self._sync_finalizer = weakref.finalize(
                self, self._stop_sync_loop_handle, loop, thread
            )
        return self._sync_loop

    def _run_sync(self, coro: Coroutine[Any, Any, _T]) -> _T:
        if HTTPServer.has_torch() and self._explicit_device is None:
            cur = HTTPServer._current_accel_device()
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

    def _teardown_sync_fallback(self) -> None:
        """Close non-loop handles and emit close trace when async close cannot run."""
        self._handles.detach_reader()
        self._fail_pending(
            self._conn_pending, RuntimeError("HTTPClient connection closed.")
        )
        self._fail_pending(
            self._ws_pending, RuntimeError("HTTPClient WebSocket closed.")
        )
        self._conn_id = None
        self._loop = None
        self._handles.close_sync()

    def close_sync(self) -> None:
        """Synchronously close the client and stop any background event loop."""
        self._closed = True
        self._abort_event.set()
        if self._handles.close_trace_emitted and self._sync_loop is None:
            return
        with self._sync_lock:
            loop = self._sync_loop
            thread = self._sync_thread
            finalizer = self._sync_finalizer
            self._sync_loop = None
            self._sync_thread = None
            self._sync_finalizer = None
        if finalizer is not None:
            finalizer.detach()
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
            if self._handles.conn is not None and (
                self._conn_pending
                or (self._conn_lock is not None and self._conn_lock.locked())
            ):
                with contextlib.suppress(Exception):
                    self._handles.conn.abort_local("HTTPClient closing")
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
        self._teardown_sync_fallback()

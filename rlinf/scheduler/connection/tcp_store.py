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

"""Pure-Python TCP key-value ``torch.distributed.Store`` and store factory.

Provides :class:`TcpKvStore` for PyTorch ``< 2.7``, where C++
``torch.distributed.TCPStore.__init__`` releases the GIL inside a pybind11
factory and races pybind11's instance registry across threads.
"""

from __future__ import annotations

import contextlib
import socket
import struct
import threading
import time
import weakref
from collections.abc import Sequence
from datetime import timedelta
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.torch_version import TorchVersion

if TYPE_CHECKING:
    from torch._C._distributed_c10d import TCPStore

_C10D_TCPSTORE_RELEASES_GIL: bool = TorchVersion(torch.__version__) < TorchVersion(
    "2.7"
)
_TCPSTORE_SUPPORTS_USE_LIBUV: bool = True

_OP_SET = 1
_OP_GET = 2
_OP_ADD = 3
_OP_WAIT = 4
_OP_CHECK = 5
_OP_DELETE = 6
_OP_NUM_KEYS = 7
_OP_COMPARE_SET = 8
_OP_APPEND = 9

_STATUS_OK = 0
_STATUS_TIMEOUT = 1
_STATUS_ERR = 2

_REQ_HDR = struct.Struct(">BI")
_RESP_HDR = struct.Struct(">BI")
_U32 = struct.Struct(">I")
_U64 = struct.Struct(">Q")
_I64 = struct.Struct(">q")


def _as_bytes(value: str | bytes) -> bytes:
    """Normalize a store key or value to bytes."""
    if isinstance(value, bytes):
        return value
    return value.encode("utf-8")


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    """Read exactly ``nbytes`` from ``sock``, returning ``b''`` on clean EOF at boundary."""
    if nbytes == 0:
        return b""
    buf = bytearray(nbytes)
    view = memoryview(buf)
    read = 0
    while read < nbytes:
        chunk = sock.recv_into(view[read:])
        if chunk == 0:
            if read == 0:
                return b""
            raise EOFError("Unexpected EOF on TcpKvStore socket.")
        read += chunk
    return bytes(buf)


def _send_frame(sock: socket.socket, op: int, fields: Sequence[bytes]) -> None:
    """Write one length-prefixed request frame."""
    parts = [_REQ_HDR.pack(op, len(fields))]
    for field in fields:
        parts.append(_U32.pack(len(field)))
        parts.append(field)
    sock.sendall(b"".join(parts))


def _recv_frame(sock: socket.socket) -> tuple[int, list[bytes]] | None:
    """Read one request frame, returning ``None`` on clean peer close."""
    hdr = _recv_exact(sock, _REQ_HDR.size)
    if not hdr:
        return None
    op, count = _REQ_HDR.unpack(hdr)
    fields: list[bytes] = []
    for _ in range(count):
        len_raw = _recv_exact(sock, _U32.size)
        if not len_raw:
            raise EOFError("Truncated TcpKvStore request field length.")
        (field_len,) = _U32.unpack(len_raw)
        if field_len == 0:
            fields.append(b"")
        else:
            field = _recv_exact(sock, field_len)
            if not field:
                raise EOFError("Truncated TcpKvStore request field payload.")
            fields.append(field)
    return op, fields


def _send_reply(sock: socket.socket, status: int, payload: bytes = b"") -> None:
    """Write one length-prefixed response frame."""
    sock.sendall(_RESP_HDR.pack(status, len(payload)) + payload)


def _recv_reply(sock: socket.socket) -> tuple[int, bytes]:
    """Read one response frame."""
    hdr = _recv_exact(sock, _RESP_HDR.size)
    if not hdr:
        raise EOFError("TcpKvStore server closed connection.")
    status, payload_len = _RESP_HDR.unpack(hdr)
    if payload_len == 0:
        return status, b""
    payload = _recv_exact(sock, payload_len)
    if not payload:
        raise EOFError("Truncated TcpKvStore response payload.")
    return status, payload


def _close_socket(sock: socket.socket) -> None:
    """Close ``sock`` best-effort without raising."""
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)
    with contextlib.suppress(OSError):
        sock.close()


class _TcpKvServer:
    """In-process TCP key-value backing store for master :class:`TcpKvStore`."""

    def __init__(self, host_name: str, port: int) -> None:
        """Bind a listening TCP socket on ``host_name:port`` and start accepting clients."""
        self._data: dict[bytes, bytes] = {}
        self._cond = threading.Condition()
        self._closed = False
        self._clients_lock = threading.Lock()
        self._clients: set[socket.socket] = set()
        self._listen_sock = self._bind_listener(host_name or "0.0.0.0", port)
        self.port: int = int(self._listen_sock.getsockname()[1])
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name=f"rlinf-tcpkv-accept-{self.port}",
            daemon=True,
        )
        self._accept_thread.start()

    @staticmethod
    def _bind_listener(host_name: str, port: int) -> socket.socket:
        """Bind an IPv4 or IPv6 listening socket matching ``host_name``."""
        try:
            infos = socket.getaddrinfo(
                host_name, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
            )
        except OSError as exc:
            raise dist.DistNetworkError(
                f"Failed to resolve TcpKvStore host {host_name!r}:{port}: {exc}"
            ) from exc
        last_err: OSError | None = None
        for family, socktype, proto, _canon, sockaddr in infos:
            sock: socket.socket | None = None
            try:
                sock = socket.socket(family, socktype, proto)
                if port != 0:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6 and host_name == "::":
                    with contextlib.suppress(OSError):
                        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                sock.bind(sockaddr)
                sock.listen(256)
                return sock
            except OSError as exc:
                last_err = exc
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.close()
        raise dist.DistNetworkError(
            f"Failed to bind TcpKvStore on {host_name}:{port}: {last_err}"
        ) from last_err

    def close(self) -> None:
        """Stop accepting clients, close sockets, then wake blocked waiters idempotently."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
        _close_socket(self._listen_sock)
        with self._clients_lock:
            clients = list(self._clients)
            self._clients.clear()
        for client_sock in clients:
            _close_socket(client_sock)
        with self._cond:
            self._cond.notify_all()

    def op_set(self, key: bytes, value: bytes) -> None:
        """Store ``value`` under ``key`` and wake blocked readers."""
        with self._cond:
            self._data[key] = value
            self._cond.notify_all()

    def op_get(self, key: bytes, timeout_s: float) -> bytes | None:
        """Wait up to ``timeout_s`` for ``key`` and return its value or ``None``."""
        deadline = time.monotonic() + max(timeout_s, 0.0)
        with self._cond:
            while key not in self._data:
                if self._closed:
                    raise dist.DistNetworkError("TcpKvStore server is closed.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            return self._data[key]

    def op_add(self, key: bytes, amount: int) -> int:
        """Atomically add ``amount`` to the ASCII integer value at ``key``."""
        with self._cond:
            current = int(self._data[key].decode("ascii")) if key in self._data else 0
            updated = current + amount
            self._data[key] = str(updated).encode("ascii")
            self._cond.notify_all()
            return updated

    def op_wait(self, keys: Sequence[bytes], timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` until every key in ``keys`` exists."""
        deadline = time.monotonic() + max(timeout_s, 0.0)
        with self._cond:
            while not all(k in self._data for k in keys):
                if self._closed:
                    raise dist.DistNetworkError("TcpKvStore server is closed.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def op_check(self, keys: Sequence[bytes]) -> bool:
        """Return whether every key in ``keys`` is currently present."""
        with self._cond:
            return all(k in self._data for k in keys)

    def op_delete(self, key: bytes) -> bool:
        """Remove ``key`` if present and return whether it existed."""
        with self._cond:
            return self._data.pop(key, None) is not None

    def op_num_keys(self) -> int:
        """Return the number of stored keys."""
        with self._cond:
            return len(self._data)

    def op_compare_set(self, key: bytes, expected: bytes, desired: bytes) -> bytes:
        """Atomically update ``key`` to ``desired`` when its value matches ``expected``."""
        with self._cond:
            if key not in self._data:
                if expected == b"":
                    self._data[key] = desired
                    self._cond.notify_all()
                    return desired
                return expected
            current = self._data[key]
            if current == expected:
                self._data[key] = desired
                self._cond.notify_all()
                return desired
            return current

    def op_append(self, key: bytes, value: bytes) -> None:
        """Append ``value`` to the existing bytes at ``key``."""
        with self._cond:
            self._data[key] = self._data.get(key, b"") + value
            self._cond.notify_all()

    def _accept_loop(self) -> None:
        """Accept incoming TCP clients until closed."""
        while not self._closed:
            try:
                client_sock, _ = self._listen_sock.accept()
            except OSError:
                break
            if self._closed:
                _close_socket(client_sock)
                break
            with contextlib.suppress(OSError):
                client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._clients_lock:
                if self._closed:
                    _close_socket(client_sock)
                    break
                self._clients.add(client_sock)
            threading.Thread(
                target=self._serve_client,
                args=(client_sock,),
                name=f"rlinf-tcpkv-cli-{self.port}",
                daemon=True,
            ).start()

    def _serve_client(self, client_sock: socket.socket) -> None:
        """Handle binary KV requests from one connected peer until disconnect."""
        try:
            while not self._closed:
                frame = _recv_frame(client_sock)
                if frame is None:
                    break
                op, fields = frame
                if op == _OP_SET:
                    self.op_set(fields[0], fields[1])
                    _send_reply(client_sock, _STATUS_OK)
                elif op == _OP_GET:
                    (timeout_ms,) = _U64.unpack(fields[1])
                    val = self.op_get(fields[0], timeout_ms / 1000.0)
                    if self._closed:
                        break
                    if val is None:
                        _send_reply(client_sock, _STATUS_TIMEOUT)
                    else:
                        _send_reply(client_sock, _STATUS_OK, val)
                elif op == _OP_ADD:
                    (delta,) = _I64.unpack(fields[1])
                    try:
                        updated = self.op_add(fields[0], delta)
                    except (ValueError, UnicodeDecodeError) as exc:
                        _send_reply(client_sock, _STATUS_ERR, str(exc).encode("utf-8"))
                    else:
                        _send_reply(client_sock, _STATUS_OK, _I64.pack(updated))
                elif op == _OP_WAIT:
                    (timeout_ms,) = _U64.unpack(fields[0])
                    ok = self.op_wait(fields[1:], timeout_ms / 1000.0)
                    if self._closed:
                        break
                    _send_reply(client_sock, _STATUS_OK if ok else _STATUS_TIMEOUT)
                elif op == _OP_CHECK:
                    ok = self.op_check(fields)
                    _send_reply(client_sock, _STATUS_OK, b"\x01" if ok else b"\x00")
                elif op == _OP_DELETE:
                    deleted = self.op_delete(fields[0])
                    _send_reply(
                        client_sock, _STATUS_OK, b"\x01" if deleted else b"\x00"
                    )
                elif op == _OP_NUM_KEYS:
                    _send_reply(client_sock, _STATUS_OK, _I64.pack(self.op_num_keys()))
                elif op == _OP_COMPARE_SET:
                    current = self.op_compare_set(fields[0], fields[1], fields[2])
                    _send_reply(client_sock, _STATUS_OK, current)
                elif op == _OP_APPEND:
                    self.op_append(fields[0], fields[1])
                    _send_reply(client_sock, _STATUS_OK)
                else:
                    _send_reply(
                        client_sock, _STATUS_ERR, f"Unknown op {op}".encode("ascii")
                    )
        except (OSError, EOFError, struct.error, dist.DistNetworkError):
            pass
        finally:
            with self._clients_lock:
                self._clients.discard(client_sock)
            _close_socket(client_sock)


class TcpKvStore(dist.Store):
    """Pure-Python TCP-backed ``torch.distributed.Store`` safe across threads on torch < 2.7."""

    RPC_SOCKET_GRACE_S: float = 5.0

    def __init__(
        self,
        host_name: str,
        port: int,
        world_size: int | None = None,
        is_master: bool = False,
        timeout: timedelta = timedelta(seconds=300),
        wait_for_workers: bool = False,
    ) -> None:
        """Create a master or client :class:`TcpKvStore`."""
        super().__init__()
        super().set_timeout(timeout)
        self._server: _TcpKvServer | None = None
        self._sock: socket.socket | None = None
        self._sock_lock = threading.Lock()
        self._finalizer: weakref.finalize | None = None

        if is_master:
            server = _TcpKvServer(host_name, port)
            self._server = server
            self.port: int = server.port
            self._finalizer = weakref.finalize(self, server.close)
        else:
            connect_s = max(timeout.total_seconds(), 0.05)
            deadline = time.monotonic() + connect_s
            sleep_s = 0.01
            sock: socket.socket | None = None
            last_err: OSError | None = None
            while True:
                remaining = deadline - time.monotonic()
                attempt_timeout = max(remaining, 0.01)
                try:
                    sock = socket.create_connection(
                        (host_name, port), timeout=attempt_timeout
                    )
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    break
                except socket.gaierror as exc:
                    raise dist.DistNetworkError(
                        f"Failed to resolve TcpKvStore host {host_name!r}:{port}: {exc}"
                    ) from exc
                except OSError as exc:
                    last_err = exc
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(sleep_s, remaining))
                    sleep_s = min(sleep_s * 2.0, 0.05)
            if sock is None:
                raise dist.DistNetworkError(
                    f"Failed to connect TcpKvStore at {host_name}:{port}: {last_err}"
                ) from last_err
            self._sock = sock
            self.port = port
            self._finalizer = weakref.finalize(self, _close_socket, sock)

        if wait_for_workers and world_size is not None and world_size > 1:
            try:
                if self.add("__tcpkv_init_workers__", 1) == world_size:
                    self.set("__tcpkv_init_ready__", b"1")
                self.wait(["__tcpkv_init_ready__"], timeout)
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        """Release underlying server or client sockets idempotently."""
        sock = self._sock
        self._sock = None
        if self._finalizer is not None:
            self._finalizer()
        if sock is not None:
            _close_socket(sock)

    def _timeout_s(self, timeout: timedelta | None = None) -> float:
        """Return the effective timeout in seconds from ``timeout`` or ``self.timeout``."""
        effective = timeout if timeout is not None else self.timeout
        return max(effective.total_seconds(), 0.0)

    def _rpc(
        self,
        op: int,
        fields: Sequence[bytes],
        *,
        op_timeout_s: float | None = None,
    ) -> tuple[int, bytes]:
        """Send one RPC over the client TCP socket and return ``(status, payload)``."""
        sock_timeout = (
            max(op_timeout_s, 0.0) if op_timeout_s is not None else self._timeout_s()
        ) + self.RPC_SOCKET_GRACE_S
        with self._sock_lock:
            sock = self._sock
            if sock is None:
                raise dist.DistNetworkError("TcpKvStore client socket is closed.")
            try:
                sock.settimeout(sock_timeout)
                _send_frame(sock, op, fields)
                return _recv_reply(sock)
            except (OSError, EOFError, struct.error) as exc:
                self._sock = None
                self.close()
                raise dist.DistNetworkError(
                    f"TcpKvStore RPC failed (op={op}): {exc}"
                ) from exc
            except BaseException:
                self._sock = None
                self.close()
                raise

    def set(self, key: str, value: str | bytes) -> None:
        """Set ``key`` to ``value``."""
        k = _as_bytes(key)
        v = _as_bytes(value)
        if self._server is not None:
            self._server.op_set(k, v)
            return
        status, payload = self._rpc(_OP_SET, (k, v))
        if status != _STATUS_OK:
            raise dist.DistStoreError(
                f"TcpKvStore set({key!r}) failed: {payload.decode('utf-8', 'replace')}"
            )

    def get(self, key: str) -> bytes:
        """Return the value for ``key``, waiting up to ``self.timeout`` if absent."""
        k = _as_bytes(key)
        timeout_s = self._timeout_s()
        if self._server is not None:
            val = self._server.op_get(k, timeout_s)
            if val is None:
                raise dist.DistStoreError(
                    f"Timed out waiting for key {key!r} after {timeout_s:.3f}s."
                )
            return val
        timeout_ms = int(timeout_s * 1000)
        status, payload = self._rpc(
            _OP_GET, (k, _U64.pack(timeout_ms)), op_timeout_s=timeout_s
        )
        if status == _STATUS_TIMEOUT:
            raise dist.DistStoreError(
                f"Timed out waiting for key {key!r} after {timeout_s:.3f}s."
            )
        if status != _STATUS_OK:
            raise dist.DistStoreError(
                f"TcpKvStore get({key!r}) failed: {payload.decode('utf-8', 'replace')}"
            )
        return payload

    def add(self, key: str, amount: int) -> int:
        """Atomically increment ``key`` by ``amount`` and return the updated integer."""
        k = _as_bytes(key)
        if self._server is not None:
            try:
                return self._server.op_add(k, int(amount))
            except (ValueError, UnicodeDecodeError) as exc:
                raise dist.DistStoreError(
                    f"TcpKvStore add({key!r}) failed: {exc}"
                ) from exc
        status, payload = self._rpc(_OP_ADD, (k, _I64.pack(int(amount))))
        if status != _STATUS_OK:
            raise dist.DistStoreError(
                f"TcpKvStore add({key!r}) failed: {payload.decode('utf-8', 'replace')}"
            )
        return int(_I64.unpack(payload)[0])

    def wait(self, keys: Sequence[str], timeout: timedelta | None = None) -> None:
        """Block until all keys in ``keys`` are present or raise ``DistStoreError``."""
        key_bytes = [_as_bytes(k) for k in keys]
        timeout_s = self._timeout_s(timeout)
        if self._server is not None:
            if not self._server.op_wait(key_bytes, timeout_s):
                raise dist.DistStoreError(
                    f"Timed out waiting for keys {list(keys)!r} after {timeout_s:.3f}s."
                )
            return
        timeout_ms = int(timeout_s * 1000)
        status, payload = self._rpc(
            _OP_WAIT,
            (_U64.pack(timeout_ms), *key_bytes),
            op_timeout_s=timeout_s,
        )
        if status == _STATUS_TIMEOUT:
            raise dist.DistStoreError(
                f"Timed out waiting for keys {list(keys)!r} after {timeout_s:.3f}s."
            )
        if status != _STATUS_OK:
            raise dist.DistStoreError(
                f"TcpKvStore wait({list(keys)!r}) failed: {payload.decode('utf-8', 'replace')}"
            )

    def check(self, keys: Sequence[str]) -> bool:
        """Return whether every key in ``keys`` exists without blocking."""
        key_bytes = [_as_bytes(k) for k in keys]
        if self._server is not None:
            return self._server.op_check(key_bytes)
        status, payload = self._rpc(_OP_CHECK, key_bytes)
        if status != _STATUS_OK:
            raise dist.DistStoreError(
                f"TcpKvStore check({list(keys)!r}) failed: {payload.decode('utf-8', 'replace')}"
            )
        return payload == b"\x01"

    def delete_key(self, key: str) -> bool:
        """Delete ``key`` if present and return whether it existed."""
        k = _as_bytes(key)
        if self._server is not None:
            return self._server.op_delete(k)
        status, payload = self._rpc(_OP_DELETE, (k,))
        if status != _STATUS_OK:
            raise dist.DistStoreError(
                f"TcpKvStore delete_key({key!r}) failed: {payload.decode('utf-8', 'replace')}"
            )
        return payload == b"\x01"

    def num_keys(self) -> int:
        """Return the number of keys currently stored."""
        if self._server is not None:
            return self._server.op_num_keys()
        status, payload = self._rpc(_OP_NUM_KEYS, ())
        if status != _STATUS_OK:
            raise dist.DistStoreError(
                f"TcpKvStore num_keys() failed: {payload.decode('utf-8', 'replace')}"
            )
        return int(_I64.unpack(payload)[0])

    def compare_set(
        self, key: str, expected_value: str | bytes, desired_value: str | bytes
    ) -> bytes:
        """Atomically replace ``key`` with ``desired_value`` when it equals ``expected_value``."""
        k = _as_bytes(key)
        exp = _as_bytes(expected_value)
        des = _as_bytes(desired_value)
        if self._server is not None:
            return self._server.op_compare_set(k, exp, des)
        status, payload = self._rpc(_OP_COMPARE_SET, (k, exp, des))
        if status != _STATUS_OK:
            raise dist.DistStoreError(
                f"TcpKvStore compare_set({key!r}) failed: {payload.decode('utf-8', 'replace')}"
            )
        return payload

    def append(self, key: str, value: str | bytes) -> None:
        """Append ``value`` to the bytes stored under ``key``."""
        k = _as_bytes(key)
        v = _as_bytes(value)
        if self._server is not None:
            self._server.op_append(k, v)
            return
        status, payload = self._rpc(_OP_APPEND, (k, v))
        if status != _STATUS_OK:
            raise dist.DistStoreError(
                f"TcpKvStore append({key!r}) failed: {payload.decode('utf-8', 'replace')}"
            )

    def set_timeout(self, timeout: timedelta) -> None:
        """Update the default wait/get timeout for this store."""
        super().set_timeout(timeout)


def uses_python_tcp_store() -> bool:
    """Return whether this PyTorch runtime should use :class:`TcpKvStore` instead of ``TCPStore``."""
    return _C10D_TCPSTORE_RELEASES_GIL


def create_tcp_store(
    *,
    host_name: str,
    port: int,
    world_size: int | None,
    is_master: bool,
    timeout: timedelta,
    wait_for_workers: bool = False,
    force_python_store: bool = False,
) -> TcpKvStore | TCPStore:
    """Create a TCP-backed ``Store``, using :class:`TcpKvStore` on torch < 2.7.

    On PyTorch ``>= 2.7``, delegates to ``torch.distributed.TCPStore`` with
    ``use_libuv=False`` (falling back if unsupported). On PyTorch ``< 2.7`` (or
    when ``force_python_store=True`` for mixed-version HTTP peers), creates a
    pure-Python :class:`TcpKvStore` to avoid ``TCPStore.__init__``'s pybind11
    GIL-release race.
    """
    global _TCPSTORE_SUPPORTS_USE_LIBUV

    if force_python_store or _C10D_TCPSTORE_RELEASES_GIL:
        return TcpKvStore(
            host_name=host_name,
            port=port,
            world_size=world_size,
            is_master=is_master,
            timeout=timeout,
            wait_for_workers=wait_for_workers,
        )

    if _TCPSTORE_SUPPORTS_USE_LIBUV:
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
            _TCPSTORE_SUPPORTS_USE_LIBUV = False
    return dist.TCPStore(  # pyright: ignore[reportPrivateImportUsage]
        host_name=host_name,
        port=port,
        world_size=world_size,
        is_master=is_master,
        timeout=timeout,
        wait_for_workers=wait_for_workers,
    )

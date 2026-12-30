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

"""Pure-stdlib AF_UNIX IPC transport and refcounted subprocess client for RoboDojo cohorts.

Uses native ``socket.socket(AF_UNIX)`` with length-prefixed pickle frames,
HMAC-SHA256 peer authentication, and explicit socket timeouts on accept, send,
and receive so isolated simulator venvs need zero third-party IPC dependencies
and never block unboundedly on a wedged child process.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import multiprocessing.util
import os
import pickle
import secrets
import selectors
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from rlinf.envs.sandbox.base import ProcessGroupMixin

_AUTHKEY_ENV_VAR = "RLINF_ROBODOJO_COHORT_AUTHKEY"
_HEADER_FMT = "!I"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_MAX_FRAME_BYTES = 512 * 1024 * 1024  # 512 MiB sanity cap

__all__ = [
    "CohortProcessError",
    "SubprocessCohortClient",
]


class CohortProcessError(RuntimeError):
    """Raised when a RoboDojo cohort child process crashes, exits, or times out."""


def _sanitize_vulkan_icd_env(env: dict[str, str]) -> None:
    """Drop non-existent Vulkan ICD overrides injected by venv activate scripts.

    Some simulator venvs export ``VK_DRIVER_FILES`` / ``VK_ICD_FILENAMES``
    pointing to ``/etc/vulkan/icd.d/nvidia_icd.json`` even on hosts that install
    the NVIDIA ICD under ``/usr/share/vulkan/icd.d/nvidia_icd.json``. Leaving a
    stale path set causes Isaac Sim's headless RTX renderer to find zero Vulkan
    devices and fail camera capture.
    """
    for key in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
        raw = env.get(key, "")
        if not raw:
            continue
        existing = [p for p in raw.split(os.pathsep) if p and os.path.isfile(p)]
        if existing:
            env[key] = os.pathsep.join(existing)
        else:
            env.pop(key, None)


class _FramedUnixConnection:
    """Length-prefixed pickle connection over a standard ``AF_UNIX`` stream socket."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def _recv_exact(self, nbytes: int, timeout_s: float | None = None) -> bytes:
        buf = bytearray(nbytes)
        view = memoryview(buf)
        received = 0
        deadline = None if timeout_s is None else (time.monotonic() + float(timeout_s))
        while received < nbytes:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError("timed out reading from cohort IPC socket")
                self._sock.settimeout(rem)
            else:
                self._sock.settimeout(None)
            chunk = self._sock.recv_into(view[received:])
            if chunk == 0:
                raise EOFError("cohort IPC peer closed connection")
            received += chunk
        return bytes(buf)

    def _send_all(self, data: bytes, timeout_s: float | None = None) -> None:
        view = memoryview(data)
        sent = 0
        total = len(data)
        deadline = None if timeout_s is None else (time.monotonic() + float(timeout_s))
        while sent < total:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError("timed out writing to cohort IPC socket")
                self._sock.settimeout(rem)
            else:
                self._sock.settimeout(None)
            written = self._sock.send(view[sent:])
            if written == 0:
                raise BrokenPipeError("cohort IPC peer closed connection during write")
            sent += written

    def send_bytes(self, payload: bytes, *, timeout_s: float | None = None) -> None:
        deadline = None if timeout_s is None else (time.monotonic() + float(timeout_s))
        header = struct.pack(_HEADER_FMT, len(payload))
        self._send_all(header, timeout_s=timeout_s)
        rem = None if deadline is None else max(0.0, deadline - time.monotonic())
        self._send_all(payload, timeout_s=rem)

    def recv_bytes(self, *, timeout_s: float | None = None) -> bytes:
        deadline = None if timeout_s is None else (time.monotonic() + float(timeout_s))
        header = self._recv_exact(_HEADER_SIZE, timeout_s=timeout_s)
        (size,) = struct.unpack(_HEADER_FMT, header)
        if size > _MAX_FRAME_BYTES:
            raise ValueError(f"cohort IPC frame exceeds cap ({size} bytes)")
        rem = None if deadline is None else max(0.0, deadline - time.monotonic())
        return self._recv_exact(size, timeout_s=rem)

    def send(self, obj: Any, *, timeout_s: float | None = None) -> None:
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        self.send_bytes(payload, timeout_s=timeout_s)

    def recv(self, *, timeout_s: float | None = None) -> Any:
        payload = self.recv_bytes(timeout_s=timeout_s)
        return pickle.loads(payload)

    def poll(self, timeout_s: float | None = 0.0) -> bool:
        if self._closed:
            return False
        with selectors.DefaultSelector() as sel:
            sel.register(self._sock, selectors.EVENT_READ)
            events = sel.select(timeout=timeout_s)
            return bool(events)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(OSError):
            self._sock.close()


def _authenticate_server(
    conn: _FramedUnixConnection, authkey: bytes, *, timeout_s: float = 5.0
) -> None:
    nonce = secrets.token_bytes(32)
    conn.send_bytes(nonce, timeout_s=timeout_s)
    digest = conn.recv_bytes(timeout_s=timeout_s)
    expected = hmac.new(authkey, nonce, hashlib.sha256).digest()
    if not hmac.compare_digest(digest, expected):
        raise PermissionError("cohort IPC authentication failed")
    conn.send_bytes(b"OK", timeout_s=timeout_s)


def _authenticate_client(
    conn: _FramedUnixConnection, authkey: bytes, *, timeout_s: float = 5.0
) -> None:
    nonce = conn.recv_bytes(timeout_s=timeout_s)
    digest = hmac.new(authkey, nonce, hashlib.sha256).digest()
    conn.send_bytes(digest, timeout_s=timeout_s)
    ack = conn.recv_bytes(timeout_s=timeout_s)
    if ack != b"OK":
        raise PermissionError("cohort IPC server rejected authentication")


def connect_unix_client(
    socket_path: str, authkey: bytes, *, timeout_s: float = 10.0
) -> _FramedUnixConnection:
    """Connect and authenticate to a parent cohort IPC ``AF_UNIX`` listener."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout_s)
        sock.connect(socket_path)
        conn = _FramedUnixConnection(sock)
        _authenticate_client(conn, authkey, timeout_s=timeout_s)
        sock.settimeout(None)
        return conn
    except BaseException:
        with contextlib.suppress(OSError):
            sock.close()
        raise


class _ChildHandles:
    """Refcounted owner of one cohort child process, its IPC conn, and socket path.

    Process termination is idempotent and may be invoked concurrently by
    ``close()`` to unblock an in-flight RPC via peer EOF. The IPC connection is
    closed, socket path unlinked, and exit finalizer cancelled exactly once when
    the last reference (owner + any active ``_call()`` borrow) drops to zero.
    """

    def __init__(self, sock_path: Path) -> None:
        self._lock = threading.Lock()
        self._sock_path = sock_path
        self._proc: subprocess.Popen[bytes] | None = None
        self._conn: Any = None
        self._refs = 1
        self._closed = False
        self._closing = False
        self._owner_released = False
        self._proc_terminated = False
        self._terminated_event = threading.Event()
        self._finalizer: multiprocessing.util.Finalize | None = None

    def attach_finalizer(self, owner: Any) -> None:
        self._finalizer = multiprocessing.util.Finalize(
            owner,
            self._finalize,
            args=(self,),
            exitpriority=0,
        )

    @staticmethod
    def _finalize(handles: _ChildHandles) -> None:
        handles.terminate_process()
        handles.release_owner()

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def set_proc(self, proc: subprocess.Popen[bytes]) -> None:
        with self._lock:
            self._proc = proc

    def set_conn(self, conn: Any) -> None:
        with self._lock:
            self._conn = conn

    def borrow(self) -> tuple[Any, subprocess.Popen[bytes] | None] | None:
        with self._lock:
            if self._closed or self._conn is None:
                return None
            self._refs += 1
            return self._conn, self._proc

    def release_borrow(self) -> None:
        self._drop_ref()

    def begin_close(self) -> tuple[bool, Any, subprocess.Popen[bytes] | None]:
        """Claim shutdown ownership once; return ``(claimed, conn, proc)``."""
        with self._lock:
            if self._closing or self._closed:
                return False, None, None
            self._closing = True
            self._closed = True
            return True, self._conn, self._proc

    def terminate_process(self) -> None:
        with self._lock:
            if self._proc_terminated:
                proc = None
                already_claimed = True
            else:
                self._proc_terminated = True
                proc = self._proc
                self._proc = None
                already_claimed = False
        if already_claimed:
            self._terminated_event.wait()
            return
        try:
            if proc is not None:
                pid = proc.pid
                try:
                    if proc.poll() is None:
                        try:
                            os.killpg(pid, signal.SIGTERM)
                        except OSError:
                            proc.terminate()
                        proc.wait(timeout=5.0)
                except Exception:
                    with contextlib.suppress(Exception):
                        ProcessGroupMixin.terminate_pgid(pid)
                        proc.wait(timeout=2.0)
                # Unconditionally reap surviving grandchildren left in the child's
                # session even if the direct child process already exited.
                ProcessGroupMixin.terminate_pgid(pid)
        finally:
            self._terminated_event.set()

    def wait_terminated(self) -> None:
        """Block until the owning ``close()`` has finished terminating the child."""
        self._terminated_event.wait()

    def release_owner(self) -> None:
        with self._lock:
            if self._owner_released:
                return
            self._owner_released = True
            self._closed = True
            self._closing = True
        self._drop_ref()

    def _drop_ref(self) -> None:
        conn: Any = None
        finalizer: multiprocessing.util.Finalize | None = None
        unlink_sock = False
        with self._lock:
            self._refs -= 1
            if self._refs == 0:
                conn = self._conn
                self._conn = None
                finalizer = self._finalizer
                self._finalizer = None
                unlink_sock = True
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
        if unlink_sock:
            with contextlib.suppress(OSError):
                if self._sock_path.exists():
                    self._sock_path.unlink()
        if finalizer is not None:
            finalizer.cancel()


class SubprocessCohortClient:
    """Host-side synchronous proxy for one ``RoboDojoCohortProcess`` child process.

    Communicates over a private ``AF_UNIX`` framed stream socket so Isaac Sim /
    Omniverse Kit stdout/stderr logs never interfere with IPC frames and every
    handshake/send/recv honors explicit timeouts. Uses ``_rpc_lock`` to
    serialize RPCs and a refcounted :class:`_ChildHandles` owner so
    :meth:`close` terminates a hung child immediately without closing ``conn``
    out from under an active ``_call()``.
    """

    _SIGUSR1_FLUSH_WAIT_S = 0.3

    def __init__(
        self,
        *,
        task_config: dict[str, Any],
        num_envs: int,
        env_seeds: list[int] | None = None,
        enable_depth_tools: bool = True,
        enable_zoom_crop: bool = True,
        overlay_coord_ruler: bool = True,
        png_compress_level: int = 1,
        env_vars: dict[str, str] | None = None,
        python_executable: str | None = None,
        startup_timeout_s: float = 300.0,
        request_timeout_s: float = 300.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._task_name = str(task_config.get("task_name", ""))
        self._startup_timeout_s = float(startup_timeout_s)
        self._request_timeout_s = float(request_timeout_s)
        self._warmed_up = False
        self._rpc_lock = threading.Lock()
        sock_name = f"rd_cohort_{os.getpid()}_{uuid4().hex[:8]}.sock"
        sock_path = Path(tempfile.gettempdir()) / sock_name
        # AF_UNIX sun_path is capped at 104/108 bytes on macOS/Linux; fall back
        # to /tmp when TMPDIR points into a long cluster scratch path.
        if len(str(sock_path).encode("utf-8")) >= 100 and Path("/tmp").is_dir():
            sock_path = Path("/tmp") / sock_name
        self._sock_path = sock_path
        self._handles = _ChildHandles(sock_path)
        self._handles.attach_finalizer(self)
        authkey_hex = secrets.token_hex(16)
        authkey = bytes.fromhex(authkey_hex)

        server_sock: socket.socket | None = None
        try:
            server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server_sock.bind(str(self._sock_path))
            os.chmod(self._sock_path, 0o600)
            server_sock.listen(1)
            server_sock.settimeout(0.2)

            py_exe = str(python_executable or sys.executable)
            from rlinf.envs.serving.process import IsolatedVenvProcess

            child_env = IsolatedVenvProcess.build_env(
                python_executable, manifest_env_vars=env_vars
            )
            child_env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
            _sanitize_vulkan_icd_env(child_env)
            child_env[_AUTHKEY_ENV_VAR] = authkey_hex

            proc = subprocess.Popen(
                [
                    py_exe,
                    "-m",
                    "rlinf.envs.robot_use.robodojo.process",
                    "--socket",
                    str(self._sock_path),
                    "--parent-pid",
                    str(os.getpid()),
                ],
                env=child_env,
                start_new_session=True,
            )
            self._handles.set_proc(proc)

            deadline = time.monotonic() + float(startup_timeout_s)
            conn: _FramedUnixConnection | None = None
            while conn is None:
                if stop_event is not None and stop_event.is_set():
                    raise CohortProcessError(
                        "RoboDojo cohort startup aborted by pool stop"
                    )
                rc = proc.poll()
                if rc is not None:
                    raise CohortProcessError(
                        f"RoboDojo cohort child exited during startup with code {rc}"
                    )
                if time.monotonic() > deadline:
                    raise CohortProcessError(
                        f"RoboDojo cohort child did not connect within {startup_timeout_s:.1f}s"
                    )
                try:
                    client_sock, _ = server_sock.accept()
                except socket.timeout:
                    continue
                candidate = _FramedUnixConnection(client_sock)
                try:
                    _authenticate_server(
                        candidate,
                        authkey,
                        timeout_s=max(1.0, min(5.0, deadline - time.monotonic())),
                    )
                except (PermissionError, TimeoutError, EOFError, OSError):
                    candidate.close()
                    continue
                except BaseException:
                    candidate.close()
                    raise
                conn = candidate
            self._handles.set_conn(conn)
            conn.send(
                (
                    "init",
                    {
                        "task_config": dict(task_config),
                        "num_envs": int(num_envs),
                        "env_seeds": list(env_seeds) if env_seeds is not None else None,
                        "enable_depth_tools": bool(enable_depth_tools),
                        "enable_zoom_crop": bool(enable_zoom_crop),
                        "overlay_coord_ruler": bool(overlay_coord_ruler),
                        "png_compress_level": int(png_compress_level),
                    },
                ),
                timeout_s=max(1.0, deadline - time.monotonic()),
            )
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise CohortProcessError(
                        "RoboDojo cohort init aborted by pool stop"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    self._dump_hung_child_tracebacks(proc, "init()", startup_timeout_s)
                    raise CohortProcessError(
                        f"RoboDojo cohort child init timed out after {startup_timeout_s:.1f}s"
                    )
                if conn.poll(min(0.2, remaining)):
                    break
                rc = proc.poll()
                if rc is not None:
                    raise CohortProcessError(
                        f"RoboDojo cohort child exited during init with code {rc}"
                    )
            status, payload = conn.recv(timeout_s=max(1.0, deadline - time.monotonic()))
            if status != "ok":
                raise CohortProcessError(f"RoboDojo cohort init failed: {payload}")
        except BaseException:
            self._handles.terminate_process()
            self._handles.release_owner()
            raise
        finally:
            if server_sock is not None:
                with contextlib.suppress(OSError):
                    server_sock.close()
            with contextlib.suppress(OSError):
                if self._sock_path.exists():
                    self._sock_path.unlink()

    def _dump_hung_child_tracebacks(
        self,
        proc: subprocess.Popen[bytes] | None,
        phase: str,
        timeout_s: float,
    ) -> None:
        """Ask a timed-out cohort child to dump all-thread tracebacks via SIGUSR1."""
        if proc is None or proc.poll() is not None:
            return
        task_name = self._task_name or "unknown"
        ProcessGroupMixin.dump_hung_pid_tracebacks(
            proc.pid,
            label=f"RoboDojo cohort process (task={task_name})",
            action=f"during {phase}",
            timeout_s=timeout_s,
            flush_wait_s=self._SIGUSR1_FLUSH_WAIT_S,
        )

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        with self._rpc_lock:
            borrowed = self._handles.borrow()
            if borrowed is None:
                raise CohortProcessError("RoboDojo cohort process is closed")
            conn, proc = borrowed
            try:
                if proc is not None and proc.poll() is not None:
                    rc = proc.returncode
                    self._handles.terminate_process()
                    self._handles.release_owner()
                    raise CohortProcessError(
                        f"RoboDojo cohort process exited unexpectedly (code={rc})"
                    )
                is_cold_reset = method == "reset_macro" and not self._warmed_up
                timeout_s = (
                    max(self._request_timeout_s, self._startup_timeout_s)
                    if is_cold_reset
                    else self._request_timeout_s
                )
                phase = f"{method}()[cold]" if is_cold_reset else f"{method}()"
                deadline = time.monotonic() + timeout_s
                try:
                    if isinstance(conn, _FramedUnixConnection):
                        conn.send((method, args, kwargs), timeout_s=timeout_s)
                    else:
                        conn.send((method, args, kwargs))
                    remaining = max(0.0, deadline - time.monotonic())
                    if not conn.poll(remaining):
                        if not self._handles.is_closed:
                            self._dump_hung_child_tracebacks(proc, phase, timeout_s)
                        self._handles.terminate_process()
                        self._handles.release_owner()
                        raise CohortProcessError(
                            f"RoboDojo cohort process timed out after "
                            f"{timeout_s:.1f}s during {phase}"
                        )
                    if isinstance(conn, _FramedUnixConnection):
                        status, payload = conn.recv(
                            timeout_s=max(1.0, deadline - time.monotonic())
                        )
                    else:
                        status, payload = conn.recv()
                except CohortProcessError:
                    raise
                except (TimeoutError, socket.timeout) as exc:
                    if not self._handles.is_closed:
                        self._dump_hung_child_tracebacks(proc, phase, timeout_s)
                    self._handles.terminate_process()
                    self._handles.release_owner()
                    raise CohortProcessError(
                        f"RoboDojo cohort process timed out after "
                        f"{timeout_s:.1f}s during {phase}"
                    ) from exc
                except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
                    self._handles.terminate_process()
                    self._handles.release_owner()
                    raise CohortProcessError(
                        f"RoboDojo cohort process IPC failed during {method}(): {exc}"
                    ) from exc
            finally:
                self._handles.release_borrow()
            if status == "ok":
                if method == "reset_macro":
                    self._warmed_up = True
                return payload
            exc_type, msg = payload
            if exc_type == "UnStableError":
                raise RuntimeError(f"UnStableError: {msg}")
            raise RuntimeError(f"{exc_type}: {msg}")

    def ready(self) -> bool:
        return bool(self._call("ready"))

    def reset_macro(
        self,
        env_seeds: list[int] | None = None,
        *,
        encode_png_compress_level: int | None = None,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        return self._call(
            "reset_macro",
            env_seeds,
            encode_png_compress_level=encode_png_compress_level,
            overlay_coord_ruler=overlay_coord_ruler,
        )

    def step_macro(
        self,
        actions: list[dict[str, Any] | None],
        *,
        encode_png_compress_level: int | None = None,
        overlay_coord_ruler: bool | None = None,
    ) -> list[dict[str, Any]]:
        return self._call(
            "step_macro",
            actions,
            encode_png_compress_level=encode_png_compress_level,
            overlay_coord_ruler=overlay_coord_ruler,
        )

    def query_slot(self, slot: int, request: dict[str, Any]) -> dict[str, Any]:
        return self._call("query_slot", int(slot), request)

    def close(self, clear_cache: bool = False) -> None:
        """Close the child process immediately, even if another thread is blocked in ``_call()``."""
        acquired_rpc = self._rpc_lock.acquire(blocking=False)
        try:
            claimed, conn, proc = self._handles.begin_close()
            if not claimed:
                # Wait for the thread that claimed close ownership to finish
                # terminating the child process so callers like astop() never
                # return while the child still holds GPU VRAM.
                self._handles.wait_terminated()
                return
            try:
                if (
                    acquired_rpc
                    and conn is not None
                    and proc is not None
                    and proc.poll() is None
                ):
                    with contextlib.suppress(Exception):
                        if isinstance(conn, _FramedUnixConnection):
                            conn.send(
                                ("close", (bool(clear_cache),), {}), timeout_s=5.0
                            )
                            if conn.poll(5.0):
                                conn.recv(timeout_s=5.0)
                        else:
                            conn.send(("close", (bool(clear_cache),), {}))
                            if conn.poll(5.0):
                                conn.recv()
            finally:
                self._handles.terminate_process()
                self._handles.release_owner()
        finally:
            if acquired_rpc:
                self._rpc_lock.release()

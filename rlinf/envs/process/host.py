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

"""Single-instance persistent subprocess host built on :class:`LocalConnection`."""

from __future__ import annotations

import contextlib
import multiprocessing
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from rlinf.scheduler.connection import LocalConnection

from .group import (
    ProcessEnvGroup,
    StartMethod,
    _CloudpickleBox,
    _dump_hung_child_tracebacks,
    _ProcessWorker,
)

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess

EnvT = TypeVar("EnvT")


class ProcessEnv(Generic[EnvT]):
    """Run one environment instance on a dedicated child process's main thread.

    Reuses the zero-pickle :class:`LocalConnection` worker loop shared with
    :class:`ProcessEnvGroup` so thread-unsafe simulators (MuJoCo OpenGL/EGL,
    Isaac Sim main-thread singletons) stay isolated in a persistent child
    process without custom IPC plumbing. Calling :meth:`close` unblocks any
    hung RPC immediately by terminating the child outside the RPC lock.
    """

    def __init__(
        self,
        env_fn: Callable[[], EnvT],
        *,
        start_method: StartMethod | str | None = None,
        rpc_timeout_s: float | None = None,
        daemon: bool = True,
        default_num_envs: int = 1,
    ) -> None:
        if not callable(env_fn):
            raise TypeError(
                f"Expected callable env_fn in ProcessEnv(), got {type(env_fn).__name__}."
            )
        resolved_start = StartMethod.parse(start_method)
        if rpc_timeout_s is not None and float(rpc_timeout_s) <= 0:
            raise ValueError(
                f"Expected rpc_timeout_s > 0 or None, got {rpc_timeout_s!r}."
            )

        self._env_fn = env_fn
        self._start_method = resolved_start
        self._rpc_timeout_s: float | None = (
            float(rpc_timeout_s) if rpc_timeout_s is not None else None
        )
        self._daemon = bool(daemon)
        self._default_num_envs = int(default_num_envs)

        # Lock hierarchy: _rpc_lock serializes active RPCs; _state_lock is a short
        # leaf lock guarding (_conn, _proc, _closed) so close() can terminate a
        # hung child immediately without blocking behind a wedged recv().
        self._rpc_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._conn: LocalConnection | None = None
        self._proc: BaseProcess | None = None
        self._closed = False
        self._faulted_reason: str | None = None

        self._remote_methods: frozenset[str] = frozenset()
        self._remote_meta: dict[str, Any] = {
            "num_envs": self._default_num_envs,
            "device": None,
            "supports_cooperative_stop": False,
            "spec": {},
        }
        self._remote_physical: bool = False
        self._remote_has_custom_on_release: bool = False
        self._remote_capabilities: dict[str, bool] = {}
        self._reset_has_var_kw: bool = True
        self._reset_params: frozenset[str] = frozenset()

        self._spawn()

    @property
    def is_closed(self) -> bool:
        """Whether this subprocess host has been closed."""
        with self._state_lock:
            return self._closed

    @property
    def is_alive(self) -> bool:
        """Whether the backing child process is currently running."""
        with self._state_lock:
            return self._proc is not None and self._proc.is_alive()

    @property
    def remote_methods(self) -> frozenset[str]:
        """Public RPC method names exported by the child environment."""
        return self._remote_methods

    @property
    def remote_meta(self) -> dict[str, Any]:
        """Static metadata captured from the child environment on startup."""
        return dict(self._remote_meta)

    @property
    def physical(self) -> bool:
        """Whether the child environment controls physical hardware."""
        return self._remote_physical

    @property
    def has_custom_on_release(self) -> bool:
        """Whether the child environment overrides :meth:`Env.on_release`."""
        return self._remote_has_custom_on_release

    def supports_hook(self, name: str) -> bool:
        """Return whether the child environment defines an optional server hook."""
        return bool(self._remote_capabilities.get(name, False))

    @property
    def reset_signature_info(self) -> tuple[bool, frozenset[str]]:
        """Return ``(has_var_kw, param_names)`` for the child environment's ``reset()``."""
        return self._reset_has_var_kw, self._reset_params

    @property
    def num_envs(self) -> int:
        """Environment batch size reported by the child instance."""
        return int(self._remote_meta.get("num_envs", self._default_num_envs))

    @property
    def is_start(self) -> bool:
        """Forwarding descriptor property for optional ``is_start`` reset flag."""
        return False

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._send_op("setattr", ("is_start", bool(value)), action="setattr(is_start)")

    def _spawn(self) -> None:
        ctx: Any = multiprocessing.get_context(self._start_method.value)
        parent_conn, child_conn = LocalConnection.pair()
        inherited_parent_conns = (
            (parent_conn,) if self._start_method == StartMethod.FORK else ()
        )
        proc: BaseProcess = ctx.Process(
            target=_ProcessWorker.run,
            name="ProcessEnv",
            args=(
                child_conn,
                _CloudpickleBox(self._env_fn),
                inherited_parent_conns,
                True,
                self._default_num_envs,
            ),
            daemon=self._daemon,
        )
        try:
            proc.start()
        except BaseException:
            with contextlib.suppress(Exception):
                parent_conn.close()
            with contextlib.suppress(Exception):
                child_conn.close()
            raise
        child_conn.close()

        with self._state_lock:
            self._conn = parent_conn
            self._proc = proc

        try:
            tag, payload = self._recv_reply(
                parent_conn,
                proc,
                method_name="__init__",
                ok_tag="ready",
            )
            del tag
            if isinstance(payload, dict):
                self._remote_methods = frozenset(payload.get("methods") or ())
                if isinstance(payload.get("meta"), dict):
                    self._remote_meta = dict(payload["meta"])
                self._remote_physical = bool(payload.get("physical", False))
                self._remote_has_custom_on_release = bool(
                    payload.get("has_custom_on_release", False)
                )
                self._remote_capabilities = {
                    "chunk_step": bool(payload.get("has_chunk_step", False)),
                    "evaluate": bool(payload.get("has_evaluate", False)),
                    "prepare_actions": bool(payload.get("has_prepare_actions", False)),
                    "request_stop": bool(payload.get("has_request_stop", False)),
                    "state_api": bool(payload.get("has_state_api", False)),
                }
                self._reset_has_var_kw = bool(payload.get("reset_has_var_kw", True))
                self._reset_params = frozenset(payload.get("reset_params") or ())
        except BaseException:
            self._terminate(graceful=False, from_rpc_thread=True)
            raise

    def _recv_reply(
        self,
        conn: LocalConnection,
        proc: BaseProcess,
        *,
        method_name: str,
        ok_tag: str,
    ) -> tuple[str, Any]:
        action = f"waiting for {method_name}()"
        try:
            tag, payload = conn.recv(timeout=self._rpc_timeout_s)
        except TimeoutError as exc:
            _dump_hung_child_tracebacks(
                proc,
                label="ProcessEnv",
                action=action,
                timeout_s=self._rpc_timeout_s,
            )
            self._fault(f"timed out {action}")
            raise TimeoutError(f"ProcessEnv timed out {action}.") from exc
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError) as exc:
            exitcode = ProcessEnvGroup._reap_exitcode(proc)
            self._fault(f"child disconnected during {method_name}()")
            raise RuntimeError(
                f"ProcessEnv child terminated unexpectedly during {method_name}() "
                f"(exitcode={exitcode})."
            ) from exc

        if tag == ok_tag:
            return tag, payload
        if tag == "error" and ok_tag == "ok":
            exc_name, msg, tb = payload
            raise ProcessEnvGroup._build_remote_error(0, method_name, exc_name, msg, tb)
        if tag == "fatal":
            exc_name, msg, tb = payload
            self._fault(f"child failed fatally during {method_name}()")
            raise ProcessEnvGroup._build_remote_error(0, method_name, exc_name, msg, tb)
        self._fault(f"protocol error during {method_name}()")
        raise RuntimeError(
            f"ProcessEnv child sent unexpected reply tag {tag!r} during {method_name}()."
        )

    def _send_op(
        self,
        op: str,
        payload: Any,
        *,
        action: str,
        lock_timeout_s: float | None = None,
    ) -> Any:
        if lock_timeout_s is None:
            self._rpc_lock.acquire()
        elif not self._rpc_lock.acquire(timeout=lock_timeout_s):
            raise TimeoutError(
                f"ProcessEnv is busy in another RPC; timed out acquiring lock for {action}."
            )
        try:
            with self._state_lock:
                if self._closed:
                    raise RuntimeError(f"Cannot run {action} on a closed ProcessEnv.")
                if self._faulted_reason is not None:
                    raise RuntimeError(
                        f"Cannot run {action} on ProcessEnv after {self._faulted_reason}; close() it."
                    )
                conn = self._conn
                proc = self._proc
            if conn is None or proc is None:
                raise RuntimeError(f"Cannot run {action} on a closed ProcessEnv.")

            try:
                conn.send((op, payload), timeout=self._rpc_timeout_s)
            except TimeoutError as exc:
                _dump_hung_child_tracebacks(
                    proc,
                    label="ProcessEnv",
                    action=f"sending {action}",
                    timeout_s=self._rpc_timeout_s,
                )
                self._fault(f"timed out sending {action}")
                raise TimeoutError(f"ProcessEnv timed out sending {action}.") from exc
            except (BrokenPipeError, ConnectionResetError, EOFError, OSError) as exc:
                exitcode = ProcessEnvGroup._reap_exitcode(proc)
                self._fault(f"child closed connection while sending {action}")
                raise RuntimeError(
                    f"ProcessEnv child closed connection while sending {action} "
                    f"(exitcode={exitcode})."
                ) from exc

            _, reply = self._recv_reply(conn, proc, method_name=action, ok_tag="ok")
            return reply
        finally:
            self._rpc_lock.release()

    def call(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        """Invoke ``method_name(*args, **kwargs)`` on the child environment."""
        return self._send_op(
            "call", (method_name, args, kwargs), action=f"{method_name}()"
        )

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        """Forward ``reset()`` to the child environment."""
        return self.call("reset", *args, **kwargs)

    def step(self, *args: Any, **kwargs: Any) -> Any:
        """Forward ``step()`` to the child environment."""
        return self.call("step", *args, **kwargs)

    def on_release(self) -> Any:
        """Forward ``on_release()`` to the child environment."""
        return self.call("on_release")

    def hold(self) -> Any:
        """Forward ``hold()`` to the child environment without stalling behind a hung RPC."""
        return self._send_op(
            "call", ("hold", (), {}), action="hold()", lock_timeout_s=0.2
        )

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        def _forward(*args: Any, **kwargs: Any) -> Any:
            return self.call(name, *args, **kwargs)

        _forward.__name__ = name
        return _forward

    def _fault(self, reason: str) -> None:
        with self._state_lock:
            self._faulted_reason = reason
        self._terminate(graceful=False, from_rpc_thread=True)

    def _terminate(self, *, graceful: bool, from_rpc_thread: bool = False) -> None:
        with self._state_lock:
            conn = self._conn
            proc = self._proc
            self._conn = None
            self._proc = None
        if conn is None and proc is None:
            return

        close_error: tuple[str, str, str] | None = None
        graceful_locked = False
        if (
            graceful
            and not from_rpc_thread
            and conn is not None
            and proc is not None
            and proc.is_alive()
        ):
            if self._rpc_lock.acquire(blocking=False):
                graceful_locked = True
                try:
                    with contextlib.suppress(Exception):
                        conn.send(("close", None), timeout=1.0)
                        if conn.poll(5.0):
                            tag, payload = conn.recv(timeout=5.0)
                            if tag in ("error", "fatal"):
                                close_error = payload
                    with contextlib.suppress(Exception):
                        proc.join(timeout=5.0)
                finally:
                    self._rpc_lock.release()

        if proc is not None and proc.is_alive():
            with contextlib.suppress(Exception):
                proc.terminate()
            with contextlib.suppress(Exception):
                proc.join(timeout=2.0)
        if proc is not None and proc.is_alive():
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.join(timeout=1.0)
        if conn is not None:
            peer_dead = (not graceful) or (proc is not None and proc.exitcode != 0)
            # When terminating out-of-band while an RPC thread was blocked on recv(),
            # wait briefly for that thread to observe EOF and exit _rpc_lock before
            # closing the socket descriptor.
            drained = False
            if not from_rpc_thread and not graceful_locked:
                drained = self._rpc_lock.acquire(timeout=1.0)
            try:
                with contextlib.suppress(Exception):
                    conn.close(peer_dead=peer_dead)
            finally:
                if drained:
                    self._rpc_lock.release()
        if close_error is not None:
            exc_name, msg, tb = close_error
            raise ProcessEnvGroup._build_remote_error(0, "close", exc_name, msg, tb)

    def close(self) -> None:
        """Close the child environment and terminate the subprocess idempotently.

        If no RPC is active, asks the child to run ``env.close()`` gracefully
        before exiting. If an RPC is currently blocked, terminates the child
        immediately outside ``_rpc_lock`` so shutdown never stalls behind a hung call.
        """
        with self._state_lock:
            if self._closed and self._conn is None and self._proc is None:
                return
            self._closed = True
        self._terminate(graceful=True)

    def __enter__(self) -> ProcessEnv[EnvT]:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

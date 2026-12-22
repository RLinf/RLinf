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
import multiprocessing.util
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

from rlinf.scheduler.connection import LocalConnection

from ..sandbox.base import ProcessGroupMixin
from .config import OffloadMode, ProcessConfig, StartMethod
from .worker import _CloudpickleBox, _ProcessWorker

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess

EnvT = TypeVar("EnvT")


class ProcessEnv(Generic[EnvT]):
    """Run one environment instance on a dedicated child process's main thread.

    Uses :class:`LocalConnection` (zero-pickle binary frames, SHM, and merged
    CUDA IPC slabs) and :class:`ProcessConfig` for thread caps, CPU affinity,
    RPC timeouts with ``SIGUSR1`` hang tracebacks, non-blocking forced
    :meth:`close`, and ``offload="process_respawn"`` GPU memory release.
    """

    _CAPABILITY_HOOKS: ClassVar[frozenset[str]] = frozenset(
        {"chunk_step", "evaluate", "prepare_actions", "get_state", "load_state"}
    )
    _SERVER_HOOKS: ClassVar[frozenset[str]] = _CAPABILITY_HOOKS | frozenset(
        {"offload", "onload"}
    )

    def __init__(
        self,
        env_fn: Callable[[], EnvT],
        *,
        process: ProcessConfig | Mapping[str, Any] | None = None,
        start_method: StartMethod | str | None = None,
        offload: OffloadMode | str | None = None,
        rpc_timeout_s: float | None = None,
        num_threads: int | None = None,
        cpu_affinity: Sequence[int] | None = None,
        env_vars: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        daemon: bool | None = None,
        default_num_envs: int = 1,
        cfg: Any = None,
        device: Any = None,
    ) -> None:
        if not callable(env_fn):
            raise TypeError(
                f"Expected callable env_fn in ProcessEnv(), got {type(env_fn).__name__}."
            )
        resolved_cfg = ProcessConfig.resolve(
            process,
            start_method=start_method,
            offload=offload,
            rpc_timeout_s=rpc_timeout_s,
            num_threads=num_threads,
            cpu_affinity=cpu_affinity,
            env_vars=env_vars,
            cwd=cwd,
            daemon=daemon,
        )

        self._env_fn = env_fn
        self._process_cfg: ProcessConfig = resolved_cfg
        self._rpc_timeout_s: float | None = resolved_cfg.rpc_timeout_s
        self._default_num_envs = int(default_num_envs)
        self._device: str | None = str(device) if device is not None else None
        self.cfg = cfg

        # Lock hierarchy: _rpc_lock serializes active RPCs; _state_lock is a short
        # leaf lock guarding (_conn, _proc, _closed, _offloaded, _faulted_reason)
        # so close() can terminate a hung child immediately without blocking behind recv().
        self._rpc_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._conn: LocalConnection | None = None
        self._proc: BaseProcess | None = None
        self._live_handles: list[Any] = [None, None]
        self._saved_state: bytes | None = None
        self._offloaded: bool = False
        self._closed: bool = False
        self._faulted_reason: str | None = None
        # Run before multiprocessing._exit_function joins non-daemon children.
        self._exit_finalizer = multiprocessing.util.Finalize(
            self,
            self._finalize_child_handles,
            args=(self._state_lock, self._live_handles),
            exitpriority=0,
        )

        self._remote_methods: frozenset[str] = frozenset()
        self._remote_meta: dict[str, Any] = {
            "num_envs": self._default_num_envs,
            "device": None,
            "supports_cooperative_stop": False,
            "spec": {},
        }
        self._remote_hooks: frozenset[str] = frozenset()
        self._reset_has_var_kw: bool = True
        self._reset_params: frozenset[str] = frozenset()
        self._remote_attrs: dict[str, Any] = {}
        self._metadata: dict[str, Any] = {}
        self._is_start: bool = False
        self._pending_is_start: bool | None = None

        self._spawn()

    @staticmethod
    def _finalize_child_handles(
        state_lock: threading.Lock,
        live_handles: list[Any],
    ) -> None:
        with state_lock:
            conn: LocalConnection | None = live_handles[0]
            proc: BaseProcess | None = live_handles[1]
            live_handles[0] = None
            live_handles[1] = None
        if conn is None and proc is None:
            return
        pid = proc.pid if proc is not None else None
        if proc is not None and proc.is_alive():
            with contextlib.suppress(Exception):
                proc.terminate()
            with contextlib.suppress(Exception):
                proc.join(timeout=1.0)
        if proc is not None and proc.is_alive():
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.join(timeout=0.5)
        ProcessGroupMixin.terminate_pgid(pid)
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close(peer_dead=True)

    @property
    def process_config(self) -> ProcessConfig:
        """Resolved :class:`ProcessConfig` applied to the child process."""
        return self._process_cfg

    @property
    def offload_mode(self) -> OffloadMode:
        """Configured offload policy (``"none"`` or ``"process_respawn"``)."""
        return self._process_cfg.offload

    @property
    def supports_offload(self) -> bool:
        """Whether this host supports ``offload()``."""
        return self.supports_hook("offload")

    @property
    def is_offloaded(self) -> bool:
        """Whether the child process is currently terminated for offload."""
        with self._state_lock:
            return self._offloaded

    @property
    def has_saved_state(self) -> bool:
        """Whether serialized state bytes are buffered for the next :meth:`onload`."""
        with self._state_lock:
            return self._saved_state is not None

    @property
    def is_closed(self) -> bool:
        """Whether this subprocess host has been closed."""
        with self._state_lock:
            return self._closed

    @property
    def is_faulted(self) -> bool:
        """Whether the child process faulted due to crash, disconnect, or timeout."""
        with self._state_lock:
            return self._faulted_reason is not None

    @property
    def is_alive(self) -> bool:
        """Whether the backing child process is currently running."""
        with self._state_lock:
            return self._proc is not None and self._proc.is_alive()

    @property
    def is_healthy(self) -> bool:
        """Whether this host is open, unfaulted, and either offloaded or backed by a live child."""
        with self._state_lock:
            return (
                not self._closed
                and self._faulted_reason is None
                and (
                    self._offloaded
                    or (self._proc is not None and self._proc.is_alive())
                )
            )

    @property
    def remote_methods(self) -> frozenset[str]:
        """Public RPC method names exported by the child environment."""
        methods = set(self._remote_methods)
        if self._process_cfg.offload == OffloadMode.PROCESS_RESPAWN:
            methods.update(("offload", "onload"))
        return frozenset(methods)

    @property
    def remote_meta(self) -> dict[str, Any]:
        """Static metadata captured from the child environment on startup."""
        return dict(self._remote_meta)

    @property
    def physical(self) -> bool:
        """Whether the child environment controls physical hardware (always ``False``)."""
        return False

    def supports_hook(self, name: str) -> bool:
        """Return whether the child environment defines an optional server hook."""
        if name in ("offload", "onload"):
            return (
                self._process_cfg.offload == OffloadMode.PROCESS_RESPAWN
                or name in self._remote_hooks
            )
        if name == "state_api":
            return (
                "get_state" in self._remote_hooks and "load_state" in self._remote_hooks
            )
        if name == "instance_spec":
            return "spec" in self._remote_hooks
        return name in self._remote_hooks

    @property
    def reset_signature_info(self) -> tuple[bool, frozenset[str]]:
        """Return ``(has_var_kw, param_names)`` for the child environment's ``reset()``."""
        return self._reset_has_var_kw, self._reset_params

    @property
    def num_envs(self) -> int:
        """Environment batch size reported by the child instance."""
        return int(self._remote_meta.get("num_envs", self._default_num_envs))

    @property
    def device(self) -> Any:
        """Device reported by the child environment."""
        return self._remote_meta.get("device")

    @property
    def supports_cooperative_stop(self) -> bool:
        """Whether the child environment supports cooperative stop."""
        return bool(self._remote_meta.get("supports_cooperative_stop", False))

    @property
    def metadata(self) -> dict[str, Any]:
        """Static ``metadata`` dict reported by the child environment (e.g. ``render_fps``)."""
        return dict(self._metadata)

    @property
    def is_start(self) -> bool:
        """Whether the next :meth:`reset` starts a fresh episode sequence."""
        if self._pending_is_start is not None:
            return self._pending_is_start
        return self._is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        val = bool(value)
        self._is_start = val
        self._pending_is_start = val

    def _spawn(self) -> None:
        ctx: Any = multiprocessing.get_context(self._process_cfg.start_method.value)
        parent_conn, child_conn = LocalConnection.pair()
        inherited_parent_conns = (
            (parent_conn,) if self._process_cfg.start_method == StartMethod.FORK else ()
        )
        proc: BaseProcess = ctx.Process(
            target=_ProcessWorker.run,
            name="ProcessEnv",
            args=(
                child_conn,
                _CloudpickleBox(self._env_fn),
                inherited_parent_conns,
                self._process_cfg,
                True,
                self._default_num_envs,
                self._device,
                os.getpid(),
            ),
            daemon=self._process_cfg.daemon,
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
            if self._closed:
                closed_during_spawn = True
            else:
                closed_during_spawn = False
                self._conn = parent_conn
                self._proc = proc
                self._live_handles[0] = parent_conn
                self._live_handles[1] = proc
        if closed_during_spawn:
            with contextlib.suppress(Exception):
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.kill()
                    proc.join(timeout=1.0)
            with contextlib.suppress(Exception):
                parent_conn.close(peer_dead=True)
            raise RuntimeError("Cannot spawn ProcessEnv after close().")

        try:
            _, payload = self._recv_reply(
                parent_conn,
                proc,
                method_name="__init__",
                ok_tag="ready",
                fault_on_error=False,
            )
            if isinstance(payload, dict):
                if isinstance(payload.get("meta"), dict):
                    self._remote_meta = dict(payload["meta"])
                if payload.get("has_cooperative_stop", False) or self._remote_meta.get(
                    "supports_cooperative_stop", False
                ):
                    raise ValueError(
                        "Cannot host an environment with cooperative stop / request_stop() "
                        "in ProcessEnv: ProcessEnv serializes RPCs on one worker thread "
                        "and cannot deliver out-of-band request_stop() calls."
                    )
                if payload.get("physical", False):
                    raise ValueError(
                        "Cannot host a physical environment (physical=True) in ProcessEnv: "
                        "busy teardown terminates the child process without running close(). "
                        "Run physical environments in-process instead."
                    )
                self._remote_methods = frozenset(payload.get("methods") or ())
                self._remote_hooks = frozenset(payload.get("hooks") or ())
                self._reset_has_var_kw = bool(payload.get("reset_has_var_kw", True))
                self._reset_params = frozenset(payload.get("reset_params") or ())
                self._remote_attrs = dict(payload.get("attrs") or {})
                if isinstance(payload.get("metadata"), dict):
                    self._metadata = dict(payload["metadata"])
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
        fault_on_error: bool = True,
    ) -> tuple[str, Any]:
        action = f"waiting for {method_name}()"
        try:
            tag, payload = conn.recv(timeout=self._rpc_timeout_s)
        except TimeoutError as exc:
            _ProcessWorker.dump_hung_child_tracebacks(
                proc,
                label="ProcessEnv",
                action=action,
                timeout_s=self._rpc_timeout_s,
            )
            if fault_on_error:
                self._fault(f"timed out {action}")
            else:
                self._terminate(graceful=False, from_rpc_thread=True)
            raise TimeoutError(f"ProcessEnv timed out {action}.") from exc
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError) as exc:
            exitcode = _ProcessWorker.reap_exitcode(proc)
            if fault_on_error:
                self._fault(f"child disconnected during {method_name}()")
            else:
                self._terminate(graceful=False, from_rpc_thread=True)
            raise RuntimeError(
                f"ProcessEnv child terminated unexpectedly during {method_name}() "
                f"(exitcode={exitcode})."
            ) from exc
        except BaseException:
            if fault_on_error:
                self._fault(f"interrupted {action}")
            else:
                self._terminate(graceful=False, from_rpc_thread=True)
            raise

        if tag == ok_tag:
            return tag, payload
        if tag == "error" and ok_tag == "ok":
            exc_name, msg, tb = payload
            raise _ProcessWorker.build_remote_error(
                "ProcessEnv", method_name, exc_name, msg, tb
            )
        if tag == "fatal":
            exc_name, msg, tb = payload
            if fault_on_error:
                self._fault(f"child failed fatally during {method_name}()")
            else:
                self._terminate(graceful=False, from_rpc_thread=True)
            raise _ProcessWorker.build_remote_error(
                "ProcessEnv", method_name, exc_name, msg, tb
            )
        if fault_on_error:
            self._fault(f"protocol error during {method_name}()")
        else:
            self._terminate(graceful=False, from_rpc_thread=True)
        raise RuntimeError(
            f"ProcessEnv child sent unexpected reply tag {tag!r} during {method_name}()."
        )

    def _send_op_locked(self, op: str, payload: Any, *, method_name: str) -> Any:
        """Send one op and receive its reply while caller holds ``_rpc_lock``."""
        action = f"{method_name}()"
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
            _ProcessWorker.dump_hung_child_tracebacks(
                proc,
                label="ProcessEnv",
                action=f"sending {action}",
                timeout_s=self._rpc_timeout_s,
            )
            self._fault(f"timed out sending {action}")
            raise TimeoutError(f"ProcessEnv timed out sending {action}.") from exc
        except (BrokenPipeError, ConnectionResetError, EOFError, OSError) as exc:
            exitcode = _ProcessWorker.reap_exitcode(proc)
            self._fault(f"child closed connection while sending {action}")
            raise RuntimeError(
                f"ProcessEnv child closed connection while sending {action} "
                f"(exitcode={exitcode})."
            ) from exc
        except Exception as exc:
            if conn.closed:
                self._fault(f"connection protocol error while sending {action}: {exc}")
            raise
        except KeyboardInterrupt:
            self._fault(f"interrupted while sending {action}")
            raise

        _, reply = self._recv_reply(conn, proc, method_name=method_name, ok_tag="ok")
        return reply

    def _onload_locked(self) -> bool:
        """Respawn an offloaded child and restore saved state while holding ``_rpc_lock``."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Cannot call onload() on a closed ProcessEnv.")
            if self._faulted_reason is not None:
                raise RuntimeError(
                    f"Cannot call onload() on ProcessEnv after {self._faulted_reason}; "
                    "close() it or reset via offload(keep_state=False) and onload()."
                )
            if not self._offloaded:
                return False
            saved = self._saved_state

        self._spawn()
        with self._state_lock:
            if self._closed:
                closed_after_spawn = True
            else:
                closed_after_spawn = False
                self._offloaded = False
        if closed_after_spawn:
            self._terminate(graceful=False, from_rpc_thread=True)
            raise RuntimeError("Cannot call onload() on a closed ProcessEnv.")

        if saved is not None:
            try:
                self._send_op_locked(
                    "call", ("load_state", (saved,), {}), method_name="load_state"
                )
            except BaseException:
                with self._state_lock:
                    if not self._closed:
                        self._faulted_reason = None
                        self._saved_state = saved
                        self._offloaded = True
                self._terminate(graceful=False, from_rpc_thread=True)
                raise
            with self._state_lock:
                self._saved_state = None
            return True
        return False

    def _send_op(
        self,
        op: str,
        payload: Any,
        *,
        method_name: str,
    ) -> Any:
        with self._rpc_lock:
            with self._state_lock:
                is_offloaded = self._offloaded
            if is_offloaded:
                self._onload_locked()
            return self._send_op_locked(op, payload, method_name=method_name)

    def call(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        """Invoke ``method_name(*args, **kwargs)`` on the child environment."""
        return self._send_op(
            "call", (method_name, args, kwargs), method_name=method_name
        )

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        """Forward ``reset()`` to the child environment."""
        pending = self._pending_is_start
        self._pending_is_start = None
        self._is_start = False
        if pending is not None:
            return self._send_op(
                "reset_with_is_start",
                (pending, args, kwargs),
                method_name="reset",
            )
        return self.call("reset", *args, **kwargs)

    def step(self, *args: Any, **kwargs: Any) -> Any:
        """Forward ``step()`` to the child environment."""
        return self.call("step", *args, **kwargs)

    def offload(self, *args: Any, keep_state: bool | None = None, **kwargs: Any) -> Any:
        """Snapshot state (optional) and terminate the child process to release memory.

        When ``offload='none'`` and the child environment implements its own
        ``offload()`` method, forwards all arguments to the child instead.
        """
        if self._process_cfg.offload != OffloadMode.PROCESS_RESPAWN:
            if "offload" in self._remote_hooks:
                if keep_state is not None:
                    kwargs["keep_state"] = keep_state
                return self.call("offload", *args, **kwargs)
            raise ValueError(
                f"offload() requires offload='process_respawn', got {self._process_cfg.offload!r}."
            )
        if args or kwargs:
            raise TypeError(
                "ProcessEnv.offload() under offload='process_respawn' only accepts "
                "keyword argument keep_state."
            )

        effective_keep_state = True if keep_state is None else bool(keep_state)
        with self._rpc_lock:
            with self._state_lock:
                if self._closed:
                    return None
                if self._faulted_reason is not None:
                    if effective_keep_state:
                        raise RuntimeError(
                            f"Cannot offload(keep_state=True) after {self._faulted_reason}; "
                            "call offload(keep_state=False) or close()."
                        )
                    self._faulted_reason = None
                    self._saved_state = None
                    self._offloaded = True
                    return None
                if self._offloaded:
                    if not effective_keep_state:
                        self._saved_state = None
                    return None

            saved_state: bytes | None = None
            if effective_keep_state:
                raw_state = self._send_op_locked(
                    "call", ("get_state", (), {}), method_name="get_state"
                )
                if raw_state is None:
                    saved_state = None
                elif isinstance(raw_state, (bytes, bytearray)):
                    saved_state = bytes(raw_state)
                else:
                    raise TypeError(
                        f"Expected get_state() to return bytes or None, "
                        f"got {type(raw_state).__name__}."
                    )

            with self._state_lock:
                if self._closed:
                    return None
                self._saved_state = saved_state
                self._offloaded = True
            self._terminate(graceful=True, from_rpc_thread=True)
            return None

    def onload(self, *args: Any, force: bool | None = None, **kwargs: Any) -> Any:
        """Respawn an offloaded child process and restore buffered state if present.

        Returns ``True`` if state was restored via ``load_state(bytes)``, ``False``
        if the child started fresh or was already running. When offloaded without
        saved state (``keep_state=False`` or before the first ``reset()``), call
        ``reset()`` explicitly before stepping.
        """
        if self._process_cfg.offload != OffloadMode.PROCESS_RESPAWN:
            if "onload" in self._remote_hooks:
                if force is not None:
                    kwargs["force"] = force
                return self.call("onload", *args, **kwargs)
            return False
        if args or kwargs or force is not None:
            raise TypeError(
                "ProcessEnv.onload() under offload='process_respawn' does not accept arguments."
            )
        with self._rpc_lock:
            return self._onload_locked()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )
        if name in self._remote_attrs:
            return self._remote_attrs[name]
        if name in self._remote_methods or name in self._CAPABILITY_HOOKS:
            if name in self._CAPABILITY_HOOKS and name not in self._remote_hooks:
                raise AttributeError(
                    f"'{type(self).__name__}' object has no attribute '{name}'"
                )

            def _forward(*args: Any, **kwargs: Any) -> Any:
                return self.call(name, *args, **kwargs)

            _forward.__name__ = name
            return _forward
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def _fault(self, reason: str) -> None:
        with self._state_lock:
            if not self._closed:
                self._faulted_reason = reason
        self._terminate(graceful=False, from_rpc_thread=True)

    def _terminate(self, *, graceful: bool, from_rpc_thread: bool = False) -> None:
        with self._state_lock:
            conn = self._conn
            proc = self._proc
            self._conn = None
            self._proc = None
            self._live_handles[0] = None
            self._live_handles[1] = None
        if conn is None and proc is None:
            return

        close_error: tuple[str, str, str] | None = None
        graceful_locked = False
        if graceful and conn is not None and proc is not None and proc.is_alive():
            if from_rpc_thread:
                with contextlib.suppress(Exception):
                    conn.send(("close", None), timeout=1.0)
                    if conn.poll(5.0):
                        tag, payload = conn.recv(timeout=5.0)
                        if tag in ("error", "fatal"):
                            close_error = payload
                with contextlib.suppress(Exception):
                    proc.join(timeout=5.0)
            elif self._rpc_lock.acquire(blocking=False):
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

        pid = proc.pid if proc is not None else None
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
        ProcessGroupMixin.terminate_pgid(pid)
        if conn is not None:
            peer_dead = (not graceful) or (proc is not None and proc.exitcode != 0)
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
            raise _ProcessWorker.build_remote_error(
                "ProcessEnv", "close", exc_name, msg, tb
            )

    def close(self) -> None:
        """Close the child environment and terminate the subprocess idempotently.

        If no RPC is active, runs ``env.close()`` gracefully before exiting.
        If an RPC is currently blocked, terminates the child immediately outside
        ``_rpc_lock`` so shutdown never stalls behind a hung call.
        """
        with self._state_lock:
            if self._closed and self._conn is None and self._proc is None:
                return
            self._closed = True
            self._saved_state = None
            self._offloaded = False
            self._faulted_reason = None
        self._terminate(graceful=True)
        self._exit_finalizer.cancel()

    def __enter__(self) -> ProcessEnv[EnvT]:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

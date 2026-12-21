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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from rlinf.scheduler.connection import LocalConnection

from .config import OffloadMode, ProcessConfig, StartMethod
from .worker import (
    _build_remote_error,
    _CloudpickleBox,
    _dump_hung_child_tracebacks,
    _ProcessWorker,
    _reap_exitcode,
)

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
        daemon: bool | None = None,
        default_num_envs: int = 1,
        cfg: Any = None,
    ) -> None:
        if not callable(env_fn):
            raise TypeError(
                f"Expected callable env_fn in ProcessEnv(), got {type(env_fn).__name__}."
            )
        if process is False:
            raise ValueError(
                "ProcessEnv requires a ProcessConfig or mapping; process=False is invalid."
            )
        base_cfg = (
            ProcessConfig.parse(process, path="process")
            if process is not None
            else ProcessConfig()
        )
        assert base_cfg is not None
        overrides: dict[str, Any] = {}
        if start_method is not None:
            overrides["start_method"] = StartMethod.parse(start_method)
        if offload is not None:
            overrides["offload"] = OffloadMode.parse(offload)
        if rpc_timeout_s is not None:
            overrides["rpc_timeout_s"] = rpc_timeout_s
        if num_threads is not None:
            overrides["num_threads"] = num_threads
        if cpu_affinity is not None:
            overrides["cpu_affinity"] = tuple(cpu_affinity)
        if env_vars is not None:
            merged_env = dict(base_cfg.env_vars)
            merged_env.update({str(k): str(v) for k, v in env_vars.items()})
            overrides["env_vars"] = merged_env
        if daemon is not None:
            overrides["daemon"] = daemon
        resolved_cfg = replace(base_cfg, **overrides) if overrides else base_cfg

        self._env_fn = env_fn
        self._process_cfg: ProcessConfig = resolved_cfg
        self._rpc_timeout_s: float | None = resolved_cfg.rpc_timeout_s
        self._default_num_envs = int(default_num_envs)
        self.cfg = cfg

        # Lock hierarchy: _rpc_lock serializes active RPCs; _state_lock is a short
        # leaf lock guarding (_conn, _proc, _closed, _offloaded, _faulted_reason)
        # so close() can terminate a hung child immediately without blocking behind recv().
        self._rpc_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._conn: LocalConnection | None = None
        self._proc: BaseProcess | None = None
        self._saved_state: bytes | None = None
        self._offloaded: bool = False
        self._closed: bool = False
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
        self._has_seed: bool = False
        self._seed_value: int | None = None
        self._metadata: dict[str, Any] = {}
        self._is_start_value: bool = False

        self._spawn()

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
    def is_alive(self) -> bool:
        """Whether the backing child process is currently running."""
        with self._state_lock:
            return self._proc is not None and self._proc.is_alive()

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
        """Whether the child environment controls physical hardware."""
        return self._remote_physical

    @property
    def has_custom_on_release(self) -> bool:
        """Whether the child environment overrides :meth:`Env.on_release`."""
        return self._remote_has_custom_on_release

    def supports_hook(self, name: str) -> bool:
        """Return whether the child environment defines an optional server hook."""
        if name == "offload":
            return self._process_cfg.offload == OffloadMode.PROCESS_RESPAWN or bool(
                self._remote_capabilities.get("native_offload", False)
            )
        if name == "onload":
            return self._process_cfg.offload == OffloadMode.PROCESS_RESPAWN or bool(
                self._remote_capabilities.get("native_onload", False)
            )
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
        """Last ``is_start`` flag value written to the child environment."""
        return self._is_start_value

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._is_start_value = bool(value)
        self._send_op(
            "setattr", ("is_start", self._is_start_value), action="setattr(is_start)"
        )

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
                    "get_state": bool(payload.get("has_get_state", False)),
                    "load_state": bool(payload.get("has_load_state", False)),
                    "state_api": bool(payload.get("has_state_api", False)),
                    "native_offload": bool(payload.get("has_native_offload", False)),
                    "native_onload": bool(payload.get("has_native_onload", False)),
                    "instance_spec": bool(payload.get("has_instance_spec", False)),
                }
                self._reset_has_var_kw = bool(payload.get("reset_has_var_kw", True))
                self._reset_params = frozenset(payload.get("reset_params") or ())
                self._has_seed = bool(payload.get("has_seed", False))
                self._seed_value = payload.get("seed")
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
            _dump_hung_child_tracebacks(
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
            exitcode = _reap_exitcode(proc)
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
            raise _build_remote_error("ProcessEnv", method_name, exc_name, msg, tb)
        if tag == "fatal":
            exc_name, msg, tb = payload
            if fault_on_error:
                self._fault(f"child failed fatally during {method_name}()")
            else:
                self._terminate(graceful=False, from_rpc_thread=True)
            raise _build_remote_error("ProcessEnv", method_name, exc_name, msg, tb)
        if fault_on_error:
            self._fault(f"protocol error during {method_name}()")
        else:
            self._terminate(graceful=False, from_rpc_thread=True)
        raise RuntimeError(
            f"ProcessEnv child sent unexpected reply tag {tag!r} during {method_name}()."
        )

    def _send_op_locked(self, op: str, payload: Any, *, action: str) -> Any:
        """Send one op and receive its reply while caller holds ``_rpc_lock``."""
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
            exitcode = _reap_exitcode(proc)
            self._fault(f"child closed connection while sending {action}")
            raise RuntimeError(
                f"ProcessEnv child closed connection while sending {action} "
                f"(exitcode={exitcode})."
            ) from exc
        except KeyboardInterrupt:
            self._fault(f"interrupted while sending {action}")
            raise

        _, reply = self._recv_reply(conn, proc, method_name=action, ok_tag="ok")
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
                    "call", ("load_state", (saved,), {}), action="load_state()"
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
                is_offloaded = self._offloaded
            if is_offloaded:
                self._onload_locked()
            return self._send_op_locked(op, payload, action=action)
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

    def offload(self, *args: Any, keep_state: bool | None = None, **kwargs: Any) -> Any:
        """Snapshot state (optional) and terminate the child process to release memory.

        When ``offload='none'`` and the child environment implements its own
        ``offload()`` method, forwards all arguments to the child instead.
        """
        if self._process_cfg.offload != OffloadMode.PROCESS_RESPAWN:
            if self._remote_capabilities.get("native_offload", False):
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
                    "call", ("get_state", (), {}), action="get_state()"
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
            if self._remote_capabilities.get("native_onload", False):
                if force is not None:
                    kwargs["force"] = force
                return self.call("onload", *args, **kwargs)
            return False
        del force, args, kwargs
        with self._rpc_lock:
            return self._onload_locked()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )
        if name == "seed" and self._has_seed:
            return self._seed_value
        if name in self._remote_methods or name in (
            "chunk_step",
            "evaluate",
            "prepare_actions",
            "request_stop",
            "get_state",
            "load_state",
        ):
            if name in (
                "chunk_step",
                "evaluate",
                "prepare_actions",
                "request_stop",
                "get_state",
                "load_state",
            ) and not self._remote_capabilities.get(name, False):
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
            raise _build_remote_error("ProcessEnv", "close", exc_name, msg, tb)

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

    def __enter__(self) -> ProcessEnv[EnvT]:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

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

"""Transparent subprocess environment group with scatter/gather and respawn offload."""

from __future__ import annotations

import contextlib
import multiprocessing as _stdlib_mp
import numbers
import pickle
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

from rlinf.scheduler.connection import LocalConnection

EnvT = TypeVar("EnvT")
_ItemT = TypeVar("_ItemT")


class OffloadMode(str, Enum):
    """Offload strategy for :class:`ProcessEnvGroup` worker processes."""

    NONE = "none"
    PROCESS_RESPAWN = "process_respawn"


class StartMethod(str, Enum):
    """Multiprocessing start method for :class:`ProcessEnvGroup` workers."""

    SPAWN = "spawn"
    FORK = "fork"
    FORKSERVER = "forkserver"


class _CloudpickleBox:
    """Picklable wrapper for ``env_fn`` closures passed to ``spawn`` workers."""

    def __init__(self, obj: Any) -> None:
        self._obj = obj

    def __getstate__(self) -> tuple[bool, Any]:
        try:
            import cloudpickle
        except ImportError:
            return (False, self._obj)
        return (True, cloudpickle.dumps(self._obj))

    def __setstate__(self, state: tuple[bool, Any]) -> None:
        is_cloudpickled, payload = state
        self._obj = pickle.loads(payload) if is_cloudpickled else payload

    def unwrap(self) -> Any:
        return self._obj


@dataclass(frozen=True)
class _PerEnvArg(Generic[_ItemT]):
    """Marker wrapping per-worker argument values scattered 1-to-1 by :class:`ProcessEnvGroup`."""

    values: list[_ItemT]

    @classmethod
    def wrap(cls, values: Iterable[_ItemT] | _PerEnvArg[_ItemT]) -> _PerEnvArg[_ItemT]:
        """Validate and wrap an ordered sequence for 1-to-1 worker scattering."""
        if isinstance(values, (str, bytes, bytearray)):
            raise TypeError(
                "per_env() expects a sequence of per-worker items, not a bare "
                f"{type(values).__name__}."
            )
        if isinstance(values, _PerEnvArg):
            return cls(list(values.values))
        return cls(list(values))


def per_env(values: Iterable[_ItemT] | _PerEnvArg[_ItemT]) -> _PerEnvArg[_ItemT]:
    """Mark an argument sequence to be scattered one item per targeted worker.

    Args:
        values: Ordered sequence (list, tuple, NumPy array, tensor, etc.) with
            length matching the number of targeted workers.

    Returns:
        A marker recognized by :class:`ProcessEnvGroup`, its ``.on(ids)`` subset
        view, and ``group[i]`` single-worker proxies.
    """
    return _PerEnvArg.wrap(values)


class _ProcessWorker:
    """Child-side RPC worker loop executing method calls on one environment instance."""

    def __init__(
        self,
        child_conn: LocalConnection,
        env_fn_box: _CloudpickleBox,
    ) -> None:
        self._conn = child_conn
        self._env_fn_box = env_fn_box
        self._env: Any = None
        self._closed = False

    @staticmethod
    def run(
        child_conn: LocalConnection,
        env_fn_box: _CloudpickleBox,
    ) -> None:
        """Multiprocessing target spawning a :class:`_ProcessWorker` event loop."""
        _ProcessWorker(child_conn, env_fn_box).serve()

    @staticmethod
    def close_env(env: Any, *, suppress_errors: bool = False) -> None:
        """Close a hosted environment instance if it defines a callable ``close()``."""
        close_fn = getattr(env, "close", None)
        if not callable(close_fn):
            return
        if suppress_errors:
            with contextlib.suppress(Exception):
                close_fn()
        else:
            close_fn()

    def serve(self) -> None:
        """Construct the hosted env and serve connection RPC requests until close or EOF."""
        # Register custom RLinf OmegaConf resolvers in spawned children when available.
        try:
            from rlinf.utils.omega_resolver import omegaconf_register
        except ImportError:
            pass
        else:
            omegaconf_register()

        try:
            # Phase 1: construct the environment instance and signal readiness.
            self._env = self._env_fn_box.unwrap()()
            self._conn.send(("ready", None))

            # Phase 2: serve request-reply RPC messages until explicit close or EOF.
            while True:
                try:
                    op, payload = self._conn.recv()
                except (EOFError, BrokenPipeError, ConnectionResetError):
                    break

                if op == "close":
                    self._handle_close()
                    break

                if op != "call":
                    self._conn.send(
                        (
                            "error",
                            ("RuntimeError", f"Unknown worker op {op!r}.", ""),
                        )
                    )
                    continue

                self._handle_call(payload)
        except KeyboardInterrupt:
            pass
        except Exception as exc:
            with contextlib.suppress(Exception):
                self._conn.send(
                    (
                        "fatal",
                        (type(exc).__name__, str(exc), traceback.format_exc()),
                    )
                )
        finally:
            if self._env is not None and not self._closed:
                self.close_env(self._env, suppress_errors=True)
            # Drop env references before closing the connection so any exported
            # accelerator IPC storages can be collected cleanly on exit.
            self._env = None
            with contextlib.suppress(Exception):
                self._conn.close()

    def _handle_close(self) -> None:
        try:
            self.close_env(self._env)
            self._closed = True
            self._conn.send(("ok", None))
        except Exception as exc:
            self._closed = True
            self._conn.send(
                (
                    "error",
                    (type(exc).__name__, str(exc), traceback.format_exc()),
                )
            )

    def _handle_call(
        self, payload: tuple[str, tuple[Any, ...], dict[str, Any]]
    ) -> None:
        method_name, args, kwargs = payload
        try:
            target = getattr(self._env, method_name)
            if not callable(target):
                raise TypeError(
                    f"Attribute {method_name!r} on {type(self._env).__name__} is not callable."
                )
            result = target(*args, **kwargs)
            self._conn.send(("ok", result))
        except (BrokenPipeError, ConnectionResetError, EOFError):
            raise
        except Exception as exc:
            self._conn.send(
                (
                    "error",
                    (type(exc).__name__, str(exc), traceback.format_exc()),
                )
            )


class _WorkerProxy(Generic[EnvT]):
    """Typed single-worker proxy returning bare method results."""

    def __init__(self, group: ProcessEnvGroup[EnvT], index: int) -> None:
        self._group = group
        self._index = index

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        def _forward(*args: Any, **kwargs: Any) -> Any:
            return self._group._invoke([self._index], name, args, kwargs)[0]

        _forward.__name__ = name
        return _forward


class _GroupSubset(Generic[EnvT]):
    """Typed subset view returned by :meth:`ProcessEnvGroup.on`."""

    def __init__(self, group: ProcessEnvGroup[EnvT], indices: list[int]) -> None:
        self._group = group
        self._indices = indices

    def __len__(self) -> int:
        return len(self._indices)

    def __getattr__(self, name: str) -> Callable[..., list[Any]]:
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        def _forward(*args: Any, **kwargs: Any) -> list[Any]:
            return self._group._invoke(self._indices, name, args, kwargs)

        _forward.__name__ = name
        return _forward


class _WorkerDisconnectedError(RuntimeError):
    """Internal signal that a worker pipe broke or process exited mid-RPC."""


class ProcessEnvGroup(Generic[EnvT]):
    """Typed parallel worker group replacing per-simulator ``venv.py`` loops.

    Plain arguments broadcast identically to every targeted worker; arguments
    wrapped with :func:`per_env` scatter 1-to-1 across targeted workers:

    - ``group.method(x, per_env(ys))`` calls all workers in parallel and returns ``list[R]``.
    - ``group.on(ids).method(...)`` targets only ``ids`` in order and returns ``list[R]``.
    - ``group[i].method(...)`` targets worker ``i`` and returns bare ``R``.
    - ``offload="process_respawn"`` snapshots via ``get_state() -> bytes``, exits
      worker processes to release 100% GPU/native memory, and respawns + restores
      via ``load_state(bytes)`` on :meth:`onload` or the next method call.
    """

    _BUILTIN_ERRORS: ClassVar[dict[str, type[Exception]]] = {
        "AttributeError": AttributeError,
        "FileNotFoundError": FileNotFoundError,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "NotImplementedError": NotImplementedError,
        "RuntimeError": RuntimeError,
        "TypeError": TypeError,
        "ValueError": ValueError,
    }

    @staticmethod
    def _get_mp_context(start_method: str) -> Any:
        if "torch" in sys.modules:
            import torch.multiprocessing as torch_mp

            return torch_mp.get_context(start_method)
        return _stdlib_mp.get_context(start_method)

    @classmethod
    def _build_remote_error(
        cls,
        worker_idx: int,
        method_name: str,
        exc_type_name: str,
        message: str,
        remote_tb: str,
    ) -> Exception:
        exc_cls = cls._BUILTIN_ERRORS.get(exc_type_name, RuntimeError)
        detail = (
            f"ProcessEnvGroup worker {worker_idx} raised {exc_type_name} in "
            f"{method_name}(): {message}\n{remote_tb}"
        )
        return exc_cls(detail)

    @staticmethod
    def _reap_exitcode(proc: Any) -> int | None:
        """Briefly reap a freshly exited worker so ``exitcode`` is populated."""
        if proc.exitcode is None:
            with contextlib.suppress(Exception):
                proc.join(timeout=0.05)
        return proc.exitcode

    def __init__(
        self,
        env_fns: Sequence[Callable[[], EnvT]],
        *,
        in_process: bool = False,
        offload: OffloadMode | str = OffloadMode.NONE,
        start_method: StartMethod | str | None = None,
        rpc_timeout_s: float | None = None,
        daemon: bool = True,
    ) -> None:
        factories = list(env_fns)
        if not factories:
            raise ValueError("Expected at least one environment factory in env_fns.")
        for idx, fn in enumerate(factories):
            if not callable(fn):
                raise TypeError(
                    f"Expected callable factory at env_fns[{idx}], got {type(fn).__name__}."
                )
        try:
            resolved_offload = (
                offload if isinstance(offload, OffloadMode) else OffloadMode(offload)
            )
        except ValueError as exc:
            raise ValueError(
                f"Expected offload in ({OffloadMode.NONE.value!r}, "
                f"{OffloadMode.PROCESS_RESPAWN.value!r}), got {offload!r}."
            ) from exc
        raw_start = start_method if start_method is not None else StartMethod.SPAWN
        try:
            resolved_start = (
                raw_start
                if isinstance(raw_start, StartMethod)
                else StartMethod(raw_start)
            )
        except ValueError as exc:
            raise ValueError(
                f"Expected start_method in ({StartMethod.SPAWN.value!r}, "
                f"{StartMethod.FORK.value!r}, {StartMethod.FORKSERVER.value!r}), "
                f"got {raw_start!r}."
            ) from exc
        if rpc_timeout_s is not None and float(rpc_timeout_s) <= 0:
            raise ValueError(
                f"Expected rpc_timeout_s > 0 or None, got {rpc_timeout_s!r}."
            )

        self._env_fns: tuple[Callable[[], EnvT], ...] = tuple(factories)
        self._in_process: bool = bool(in_process)
        self._offload: OffloadMode = resolved_offload
        self._start_method: StartMethod = resolved_start
        self._rpc_timeout_s: float | None = (
            float(rpc_timeout_s) if rpc_timeout_s is not None else None
        )
        self._daemon: bool = bool(daemon)

        self._local_envs: list[EnvT] = []
        self._conns: list[LocalConnection] = []
        self._procs: list[Any] = []
        self._saved_states: list[bytes] | None = None
        self._offloaded: bool = False
        self._faulted_reason: str | None = None
        self._closed: bool = False

        self._spawn_all()

    def __len__(self) -> int:
        return len(self._env_fns)

    @property
    def is_closed(self) -> bool:
        """Whether this group has been closed."""
        return self._closed

    @property
    def is_offloaded(self) -> bool:
        """Whether worker processes are currently offloaded."""
        return self._offloaded

    @property
    def has_saved_state(self) -> bool:
        """Whether serialized states are buffered for the next :meth:`onload`."""
        return self._saved_states is not None

    @property
    def in_process(self) -> bool:
        """Whether environments run directly in the caller process."""
        return self._in_process

    @property
    def offload_mode(self) -> OffloadMode:
        """Configured offload policy (``"none"`` or ``"process_respawn"``)."""
        return self._offload

    def _normalize_index(self, index: int) -> int:
        if isinstance(index, bool):
            raise TypeError(f"Expected int worker index, got bool ({index!r}).")
        try:
            idx = int(index)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Expected int worker index, got {type(index).__name__}."
            ) from exc
        n = len(self._env_fns)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"Worker index {index} out of range for group size {n}.")
        return idx

    if TYPE_CHECKING:

        def __getitem__(self, index: int) -> EnvT: ...
    else:

        def __getitem__(self, index: int) -> _WorkerProxy[EnvT]:
            return _WorkerProxy(self, self._normalize_index(index))

    def on(self, ids: int | numbers.Integral | Iterable[int]) -> _GroupSubset[EnvT]:
        """Return a view targeting only the worker indices in ``ids``."""
        if isinstance(ids, bool):
            raise TypeError(f"Expected int or iterable of worker indices, got {ids!r}.")
        if isinstance(ids, (int, numbers.Integral)):
            normalized = [self._normalize_index(int(ids))]
        else:
            normalized = [self._normalize_index(i) for i in ids]
        return _GroupSubset(self, normalized)

    def __getattr__(self, name: str) -> Callable[..., list[Any]]:
        if name.startswith("_"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )
        all_ids = list(range(len(self._env_fns)))

        def _forward(*args: Any, **kwargs: Any) -> list[Any]:
            return self._invoke(all_ids, name, args, kwargs)

        _forward.__name__ = name
        return _forward

    def _spawn_all(self) -> None:
        """Instantiate local envs or spawn all worker subprocesses with startup rollback."""
        if self._in_process:
            envs: list[EnvT] = []
            try:
                for fn in self._env_fns:
                    envs.append(fn())
            except BaseException:
                for env in envs:
                    _ProcessWorker.close_env(env, suppress_errors=True)
                raise
            self._local_envs = envs
            return

        ctx = self._get_mp_context(self._start_method)
        conns: list[LocalConnection] = []
        procs: list[Any] = []
        try:
            # Phase 1: launch every child process before waiting so init overlaps.
            for idx, fn in enumerate(self._env_fns):
                parent_conn, child_conn = LocalConnection.pair()
                proc = ctx.Process(
                    target=_ProcessWorker.run,
                    name=f"ProcessEnvGroup-{idx}",
                    args=(child_conn, _CloudpickleBox(fn)),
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
                conns.append(parent_conn)
                procs.append(proc)

            # Phase 2: await readiness handshake from every worker, failing fast
            # as soon as any worker reports an error, exits, or misses deadline.
            deadline = (
                time.monotonic() + self._rpc_timeout_s
                if self._rpc_timeout_s is not None
                else None
            )
            pending: dict[LocalConnection, tuple[int, Any]] = {
                conn: (idx, proc) for idx, (conn, proc) in enumerate(zip(conns, procs))
            }
            while pending:
                timeout = (
                    max(0.0, deadline - time.monotonic())
                    if deadline is not None
                    else None
                )
                ready = LocalConnection.wait(pending.keys(), timeout=timeout)
                if not ready:
                    first_idx = min(idx for idx, _ in pending.values())
                    raise TimeoutError(
                        f"ProcessEnvGroup worker {first_idx} timed out waiting for __init__()."
                    )
                for conn in ready:
                    idx, proc = pending.pop(conn)
                    recv_timeout = (
                        max(0.0, deadline - time.monotonic())
                        if deadline is not None
                        else None
                    )
                    try:
                        status, payload = conn.recv(timeout=recv_timeout)
                    except TimeoutError as exc:
                        raise TimeoutError(
                            f"ProcessEnvGroup worker {idx} timed out waiting for __init__()."
                        ) from exc
                    except (
                        EOFError,
                        BrokenPipeError,
                        ConnectionResetError,
                        OSError,
                    ) as exc:
                        exitcode = self._reap_exitcode(proc)
                        raise _WorkerDisconnectedError(
                            f"ProcessEnvGroup worker {idx} terminated unexpectedly during "
                            f"__init__() (exitcode={exitcode})."
                        ) from exc
                    if status == "ready":
                        continue
                    if status == "fatal":
                        exc_name, msg, tb = payload
                        raise self._build_remote_error(
                            idx, "__init__", exc_name, msg, tb
                        )
                    raise RuntimeError(
                        f"ProcessEnvGroup worker {idx} sent unexpected startup status {status!r}."
                    )

            self._conns = conns
            self._procs = procs
        except BaseException:
            if not self._conns and conns:
                self._conns = conns
                self._procs = procs
                self._shutdown_workers(graceful=False)
            raise

    def _fault_message(self, method_name: str) -> str:
        recovery = (
            "close() it or reset via offload(keep_state=False) and onload()."
            if self._offload == "process_respawn"
            else "close() it."
        )
        return (
            f"Cannot call {method_name}() on ProcessEnvGroup after "
            f"{self._faulted_reason}; {recovery}"
        )

    def _fault(self, reason: str) -> None:
        # Record fault state before teardown so even a second interrupt during
        # worker join leaves the group explicitly faulted rather than empty.
        self._faulted_reason = reason
        self._shutdown_workers(graceful=False)

    @staticmethod
    def _prepare_worker_call(
        target_ids: list[int],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
        """Validate ``per_env`` lengths and build per-worker ``(args, kwargs)`` tuples."""
        count = len(target_ids)
        for pos, arg in enumerate(args):
            if isinstance(arg, _PerEnvArg) and len(arg.values) != count:
                raise ValueError(
                    f"per_env positional argument {pos} has length {len(arg.values)}, "
                    f"expected {count} to match target workers {target_ids}."
                )
        for key, val in kwargs.items():
            if isinstance(val, _PerEnvArg) and len(val.values) != count:
                raise ValueError(
                    f"per_env keyword argument {key!r} has length {len(val.values)}, "
                    f"expected {count} to match target workers {target_ids}."
                )

        per_worker: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for slot_pos in range(count):
            w_args = tuple(
                arg.values[slot_pos] if isinstance(arg, _PerEnvArg) else arg
                for arg in args
            )
            w_kwargs = {
                key: (
                    raw_val.values[slot_pos]
                    if isinstance(raw_val, _PerEnvArg)
                    else raw_val
                )
                for key, raw_val in kwargs.items()
            }
            per_worker.append((w_args, w_kwargs))
        return per_worker

    def _invoke(
        self,
        target_ids: list[int],
        method_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> list[Any]:
        if self._closed:
            raise RuntimeError(
                f"Cannot call {method_name}() on a closed ProcessEnvGroup."
            )
        if self._faulted_reason is not None:
            raise RuntimeError(self._fault_message(method_name))
        calls = self._prepare_worker_call(target_ids, args, kwargs)
        if not target_ids:
            return []
        if self._offloaded:
            self.onload()

        if self._in_process:
            results: list[Any] = []
            for idx, (w_args, w_kwargs) in zip(target_ids, calls):
                env = self._local_envs[idx]
                target = getattr(env, method_name)
                if not callable(target):
                    raise TypeError(
                        f"Attribute {method_name!r} on {type(env).__name__} is not callable."
                    )
                results.append(target(*w_args, **w_kwargs))
            return results

        # Duplicate indices share one connection; fall back to sequential
        # execution so replies cannot interleave on the same connection.
        if len(set(target_ids)) != len(target_ids):
            return [
                self._invoke_parallel([idx], method_name, [call])[0]
                for idx, call in zip(target_ids, calls)
            ]
        return self._invoke_parallel(target_ids, method_name, calls)

    def _invoke_parallel(
        self,
        target_ids: list[int],
        method_name: str,
        calls: list[tuple[tuple[Any, ...], dict[str, Any]]],
    ) -> list[Any]:
        # Single-owner fault invariant: remote Python errors and pre-send
        # serialization errors keep all workers alive and connections aligned;
        # any worker crash, timeout, or BaseException mid-RPC tears down the
        # whole group and marks it faulted so later calls never see stale
        # replies or split-brain state across surviving workers.
        sent: list[int] = []
        send_started = False
        send_error: Exception | None = None
        fault_reason: str | None = None
        results: list[Any] = []
        first_error: Exception | None = None
        deadline = (
            time.monotonic() + self._rpc_timeout_s
            if self._rpc_timeout_s is not None
            else None
        )
        try:
            # Phase 1 (scatter): send requests to all targeted workers before blocking.
            for idx, (w_args, w_kwargs) in zip(target_ids, calls):
                payload = (method_name, w_args, w_kwargs)
                send_timeout = (
                    max(0.0, deadline - time.monotonic())
                    if deadline is not None
                    else None
                )
                try:
                    send_started = True
                    self._conns[idx].send(("call", payload), timeout=send_timeout)
                    sent.append(idx)
                except TimeoutError as exc:
                    send_error = TimeoutError(
                        f"ProcessEnvGroup worker {idx} timed out sending {method_name}()."
                    )
                    send_error.__cause__ = exc
                    fault_reason = f"timed out sending {method_name}()"
                    break
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    EOFError,
                    OSError,
                ) as exc:
                    exitcode = self._reap_exitcode(self._procs[idx])
                    send_error = _WorkerDisconnectedError(
                        f"ProcessEnvGroup worker {idx} closed connection while sending "
                        f"{method_name}() (exitcode={exitcode})."
                    )
                    send_error.__cause__ = exc
                    fault_reason = f"worker {idx} disconnected during {method_name}()"
                    break
                except Exception as exc:
                    # Preserve serialization errors (e.g. TypeError / PicklingError)
                    # while still draining replies from earlier workers in Phase 2.
                    send_error = exc
                    break

            first_error = send_error

            # Phase 2 (gather): wait across all targeted connections simultaneously
            # so a fatal crash/disconnect on any worker fails fast, while non-fatal
            # remote Python exceptions still drain every sibling reply.
            if fault_reason is None and sent:
                results = [None] * len(sent)
                pending: dict[LocalConnection, tuple[int, int, Any]] = {
                    self._conns[idx]: (pos, idx, self._procs[idx])
                    for pos, idx in enumerate(sent)
                }
                while pending and fault_reason is None:
                    timeout = (
                        max(0.0, deadline - time.monotonic())
                        if deadline is not None
                        else None
                    )
                    ready = LocalConnection.wait(pending.keys(), timeout=timeout)
                    if not ready:
                        first_idx = min(idx for _, idx, _ in pending.values())
                        if first_error is None:
                            first_error = TimeoutError(
                                f"ProcessEnvGroup worker {first_idx} timed out waiting "
                                f"for {method_name}()."
                            )
                        fault_reason = f"timed out waiting for {method_name}()"
                        break
                    for conn in ready:
                        pos, idx, proc = pending.pop(conn)
                        recv_timeout = (
                            max(0.0, deadline - time.monotonic())
                            if deadline is not None
                            else None
                        )
                        try:
                            tag, payload = conn.recv(timeout=recv_timeout)
                        except TimeoutError as exc:
                            err = TimeoutError(
                                f"ProcessEnvGroup worker {idx} timed out waiting "
                                f"for {method_name}()."
                            )
                            err.__cause__ = exc
                            if first_error is None:
                                first_error = err
                            fault_reason = f"timed out waiting for {method_name}()"
                            break
                        except (
                            EOFError,
                            BrokenPipeError,
                            ConnectionResetError,
                            OSError,
                        ) as exc:
                            exitcode = self._reap_exitcode(proc)
                            err = _WorkerDisconnectedError(
                                f"ProcessEnvGroup worker {idx} terminated unexpectedly "
                                f"during {method_name}() (exitcode={exitcode})."
                            )
                            err.__cause__ = exc
                            if first_error is None:
                                first_error = err
                            fault_reason = (
                                f"worker {idx} disconnected during {method_name}()"
                            )
                            break
                        except Exception as exc:
                            if first_error is None:
                                first_error = exc
                            continue

                        if tag == "ok":
                            results[pos] = payload
                        elif tag == "error":
                            exc_name, msg, tb = payload
                            err = self._build_remote_error(
                                idx, method_name, exc_name, msg, tb
                            )
                            if first_error is None:
                                first_error = err
                        elif tag == "fatal":
                            exc_name, msg, tb = payload
                            err = self._build_remote_error(
                                idx, method_name, exc_name, msg, tb
                            )
                            if first_error is None:
                                first_error = err
                            fault_reason = (
                                f"worker {idx} failed fatally during {method_name}()"
                            )
                            break
                        else:
                            err = RuntimeError(
                                f"ProcessEnvGroup worker {idx} sent unexpected reply "
                                f"tag {tag!r} during {method_name}()."
                            )
                            if first_error is None:
                                first_error = err
                            fault_reason = (
                                f"worker {idx} protocol error during {method_name}()"
                            )
                            break
        except BaseException:
            if send_started:
                self._fault(f"interrupted during {method_name}()")
            raise

        if fault_reason is not None:
            self._fault(fault_reason)

        if first_error is not None:
            raise first_error
        return results

    def offload(self, *, keep_state: bool = True) -> None:
        """Snapshot worker states (optional) and terminate child processes to free memory."""
        if self._offload != "process_respawn":
            raise ValueError(
                f"offload() requires offload='process_respawn', got {self._offload!r}."
            )
        if self._closed or self._offloaded:
            return
        if self._faulted_reason is not None:
            if keep_state:
                raise RuntimeError(
                    f"Cannot offload(keep_state=True) after {self._faulted_reason}; "
                    "call offload(keep_state=False) or close()."
                )
            self._faulted_reason = None
            self._saved_states = None
            self._offloaded = True
            return

        saved_states: list[bytes] | None = None
        if keep_state:
            all_ids = list(range(len(self._env_fns)))
            raw_states = self._invoke(all_ids, "get_state", (), {})
            saved_states = []
            for idx, state in enumerate(raw_states):
                if not isinstance(state, (bytes, bytearray)):
                    raise TypeError(
                        f"Expected worker {idx} get_state() to return bytes, "
                        f"got {type(state).__name__}."
                    )
                saved_states.append(bytes(state))

        self._shutdown_workers(graceful=True)
        self._saved_states = saved_states
        self._offloaded = True

    def onload(self) -> bool:
        """Respawn offloaded workers and restore buffered states if present.

        Returns:
            ``True`` if states were restored via ``load_state(bytes)``, ``False``
            if workers started fresh or were already live.
        """
        if self._closed:
            raise RuntimeError("Cannot call onload() on a closed ProcessEnvGroup.")
        if self._faulted_reason is not None:
            raise RuntimeError(self._fault_message("onload"))
        if not self._offloaded:
            return False

        self._spawn_all()
        self._offloaded = False
        if self._saved_states is not None:
            states = self._saved_states
            all_ids = list(range(len(self._env_fns)))
            try:
                self._invoke(all_ids, "load_state", (per_env(states),), {})
            except BaseException:
                self._faulted_reason = None
                self._saved_states = states
                self._offloaded = True
                self._shutdown_workers(graceful=False)
                raise
            self._saved_states = None
            return True
        return False

    def _shutdown_workers(self, *, graceful: bool) -> None:
        if self._in_process:
            envs = self._local_envs
            self._local_envs = []
            for env in envs:
                _ProcessWorker.close_env(env, suppress_errors=True)
            return

        conns = self._conns
        procs = self._procs
        self._conns = []
        self._procs = []

        if graceful:
            for conn, proc in zip(conns, procs):
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        conn.send(("close", None), timeout=1.0)
            close_deadline = time.monotonic() + 5.0
            for conn, proc in zip(conns, procs):
                if proc.is_alive():
                    remaining = max(0.0, close_deadline - time.monotonic())
                    with contextlib.suppress(Exception):
                        if conn.poll(remaining):
                            conn.recv(timeout=remaining)

        if graceful:
            join_deadline = time.monotonic() + 5.0
            for proc in procs:
                if proc.is_alive():
                    remaining = max(0.0, join_deadline - time.monotonic())
                    with contextlib.suppress(Exception):
                        proc.join(timeout=remaining)

        for proc in procs:
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.terminate()
        for proc in procs:
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.join(timeout=2.0)
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.join(timeout=1.0)

        for conn, proc in zip(conns, procs):
            peer_dead = (not graceful) or (proc.exitcode != 0)
            with contextlib.suppress(Exception):
                conn.close(peer_dead=peer_dead)

    def close(self) -> None:
        """Close all environments and terminate worker processes idempotently."""
        if self._closed:
            return
        self._closed = True
        self._saved_states = None
        self._offloaded = False
        self._faulted_reason = None
        self._shutdown_workers(graceful=True)

    def __enter__(self) -> ProcessEnvGroup[EnvT]:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

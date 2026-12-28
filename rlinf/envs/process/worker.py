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

"""Shared child-process worker loop and multi-worker pool built on :class:`LocalConnection`."""

from __future__ import annotations

import contextlib
import faulthandler
import inspect
import logging
import multiprocessing
import multiprocessing.util
import numbers
import operator
import os
import pickle
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

from rlinf.scheduler.connection import LocalConnection

from ..sandbox.base import ProcessGroupMixin
from .config import OffloadMode, ProcessConfig, StartMethod

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess

logger = logging.getLogger(__name__)

EnvT = TypeVar("EnvT")
_ItemT = TypeVar("_ItemT")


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
    """Marker wrapping per-worker argument values scattered 1-to-1 by :class:`BatchVectorEnv`."""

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
        A marker recognized by :class:`BatchVectorEnv`, its ``.on(ids)`` subset
        view, and ``.call()`` invocations.
    """
    return _PerEnvArg.wrap(values)


class _SyncAsyncRunner:
    """Drive ``async def`` env hooks synchronously on a private event loop."""

    def __init__(self, *, owner: str) -> None:
        self._owner = owner
        self._loop: Any = None

    def run(self, awaitable: Any) -> Any:
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise RuntimeError(
                f"Cannot synchronously await an async method on {self._owner} while "
                "an asyncio event loop is running on this thread; use subprocess "
                "mode (in_process=False) or run via asyncio.to_thread()."
            )
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        if not inspect.iscoroutine(awaitable):

            async def _await() -> Any:
                return await awaitable

            return self._loop.run_until_complete(_await())
        return self._loop.run_until_complete(awaitable)

    def close(self) -> None:
        if self._loop is not None:
            with contextlib.suppress(Exception):
                self._loop.close()
            self._loop = None


class _ProcessWorker:
    """Child-side RPC worker loop executing method calls on one environment instance."""

    _SIGUSR1_FLUSH_WAIT_S: ClassVar[float] = 0.2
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
    def register_hang_dump_signal_handler() -> None:
        """Enable faulthandler and bind SIGUSR1 so timed-out children dump thread tracebacks."""
        target = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
        with contextlib.suppress(OSError, RuntimeError, ValueError, AttributeError):
            faulthandler.enable(file=target, all_threads=True)
        sigusr1 = getattr(signal, "SIGUSR1", None)
        if sigusr1 is not None:
            with contextlib.suppress(OSError, RuntimeError, ValueError, AttributeError):
                faulthandler.register(
                    sigusr1, file=target, all_threads=True, chain=False
                )

    @classmethod
    def dump_hung_child_tracebacks(
        cls,
        proc: BaseProcess,
        *,
        label: str,
        action: str,
        timeout_s: float | None,
    ) -> None:
        """Ask a timed-out child process to dump all-thread tracebacks via SIGUSR1 before kill."""
        pid = proc.pid
        if pid is None or not proc.is_alive():
            return
        sigusr1 = getattr(signal, "SIGUSR1", None)
        if sigusr1 is None:
            logger.warning("%s pid=%s timed out %s.", label, pid, action)
            return
        logger.warning(
            "%s pid=%s timed out %s (timeout=%ss); requesting SIGUSR1 traceback dump before kill.",
            label,
            pid,
            action,
            timeout_s,
        )
        try:
            os.kill(pid, sigusr1)
        except OSError:
            return
        time.sleep(cls._SIGUSR1_FLUSH_WAIT_S)

    @classmethod
    def build_remote_error(
        cls,
        label: str,
        method_name: str,
        exc_type_name: str,
        message: str,
        remote_tb: str,
    ) -> Exception:
        """Reconstruct a remote worker exception with its original traceback."""
        if exc_type_name == "MCPInvalidParamsError":
            from ..mcp import MCPInvalidParamsError

            exc_cls: type[Exception] = MCPInvalidParamsError
        else:
            exc_cls = cls._BUILTIN_ERRORS.get(exc_type_name, RuntimeError)
        return exc_cls(
            f"{label} raised {exc_type_name} in {method_name}(): {message}\n{remote_tb}"
        )

    @staticmethod
    def reap_exitcode(proc: BaseProcess) -> int | None:
        """Briefly reap a freshly exited worker so ``exitcode`` is populated."""
        if proc.exitcode is None:
            with contextlib.suppress(Exception):
                proc.join(timeout=0.05)
        return proc.exitcode

    @staticmethod
    def _physical_rejection_message(host_label: str) -> str:
        if host_label == "BatchVectorEnv":
            return (
                "Cannot host a physical environment (physical=True) in BatchVectorEnv "
                "subprocesses: fault or busy teardown terminates worker processes "
                "without running close(). Pass in_process=True to run physical "
                "environments in-process."
            )
        return (
            f"Cannot host a physical environment (physical=True) in {host_label}: "
            "busy teardown terminates the child process without running close(). "
            "Run physical environments in-process instead."
        )

    @staticmethod
    def _cooperative_stop_rejection_message(host_label: str) -> str:
        return (
            f"Cannot host an environment with cooperative stop / request_stop() in "
            f"{host_label}: subprocess workers serialize RPCs on one worker thread "
            "and cannot deliver out-of-band request_stop() calls."
        )

    @classmethod
    def validate_factory(
        cls,
        env_fn: Callable[[], Any],
        *,
        host_label: str,
    ) -> None:
        """Reject statically physical or cooperative-stop factories before spawning."""
        from ..serving.inspector import _EnvInspector

        target = _EnvInspector.unwrap_factory(env_fn)
        if _EnvInspector.is_physical(target):
            raise ValueError(cls._physical_rejection_message(host_label))
        if _EnvInspector.has_cooperative_stop(target):
            raise ValueError(cls._cooperative_stop_rejection_message(host_label))

    def __init__(
        self,
        child_conn: LocalConnection,
        env_fn_box: _CloudpickleBox,
        *,
        process_cfg: ProcessConfig | None = None,
        send_metadata: bool = False,
        default_num_envs: int = 1,
        device: str | None = None,
        parent_pid: int | None = None,
        host_label: str = "ProcessEnv",
    ) -> None:
        self._conn = child_conn
        self._env_fn_box = env_fn_box
        self._process_cfg = process_cfg
        self._send_metadata = send_metadata
        self._default_num_envs = default_num_envs
        self._device = device
        self._parent_pid = parent_pid
        self._host_label = host_label
        self._env: Any = None
        self._closed = False
        self._async_runner = _SyncAsyncRunner(owner="ProcessWorker")

    @staticmethod
    def run(
        child_conn: LocalConnection,
        env_fn_box: _CloudpickleBox,
        inherited_parent_conns: tuple[LocalConnection, ...] = (),
        process_cfg: ProcessConfig | None = None,
        send_metadata: bool = False,
        default_num_envs: int = 1,
        device: str | None = None,
        parent_pid: int | None = None,
        host_label: str = "ProcessEnv",
    ) -> None:
        """Multiprocessing target spawning a :class:`_ProcessWorker` event loop."""
        # Close parent-end sockets inherited across fork() so parent close/death
        # delivers EOF to this child immediately.
        for conn in inherited_parent_conns:
            conn.close()
        _ProcessWorker(
            child_conn,
            env_fn_box,
            process_cfg=process_cfg,
            send_metadata=send_metadata,
            default_num_envs=default_num_envs,
            device=device,
            parent_pid=parent_pid,
            host_label=host_label,
        ).serve()

    @staticmethod
    def close_env(
        env: Any,
        *,
        suppress_errors: bool = False,
        run_awaitable: Callable[[Any], Any] | None = None,
    ) -> None:
        """Close a hosted environment instance, awaiting ``async def close()`` when needed."""
        close_fn = getattr(env, "close", None)
        if not callable(close_fn):
            return

        def _do_close() -> None:
            res = close_fn()
            if inspect.isawaitable(res):
                if run_awaitable is not None:
                    run_awaitable(res)
                else:
                    runner = _SyncAsyncRunner(owner="close_env()")
                    try:
                        runner.run(res)
                    finally:
                        runner.close()

        if suppress_errors:
            with contextlib.suppress(Exception):
                _do_close()
        else:
            _do_close()

    def _collect_ready_metadata(self) -> dict[str, Any]:
        from ..serving.inspector import _EnvInspector

        reset_fn = _EnvInspector.resolve_method(self._env, "reset")
        reset_has_var_kw = True
        reset_params: list[str] = []
        if callable(reset_fn):
            try:
                sig = inspect.signature(reset_fn)
            except (TypeError, ValueError):
                pass
            else:
                reset_has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                reset_params = list(sig.parameters.keys())

        attrs = _EnvInspector.collect_public_attrs(self._env)
        raw_metadata = attrs.pop("metadata", None)
        metadata_attr: dict[str, Any] | None = (
            dict(raw_metadata) if isinstance(raw_metadata, dict) else None
        )

        _, cfg_val = _EnvInspector.own_attr(self._env, "cfg")
        meta = _EnvInspector.extract_static_meta(
            self._env,
            default_num_envs=self._default_num_envs,
            env_cfg=cfg_val,
        )

        return {
            "methods": sorted(_EnvInspector.collect_public_methods(self._env)),
            "has_on_release": _EnvInspector.has_custom_on_release(self._env),
            "meta": meta,
            "reset_has_var_kw": reset_has_var_kw,
            "reset_params": reset_params,
            "attrs": attrs,
            "metadata": metadata_attr,
        }

    def _validate_hosted_env(self) -> None:
        """Reject physical or cooperative-stop instances returned by opaque factories."""
        from ..serving.inspector import _EnvInspector

        if _EnvInspector.is_physical(self._env):
            raise ValueError(self._physical_rejection_message(self._host_label))
        if _EnvInspector.has_cooperative_stop(self._env):
            raise ValueError(self._cooperative_stop_rejection_message(self._host_label))

    def _close_hosted_env_once(self) -> None:
        """Close and drop ``self._env`` at most once before reporting fatal exit."""
        env = self._env
        self._env = None
        if env is not None and not self._closed:
            self._closed = True
            self.close_env(
                env,
                suppress_errors=True,
                run_awaitable=self._async_runner.run,
            )

    def serve(self) -> None:
        """Construct the hosted env and serve connection RPC requests until close or EOF."""
        with contextlib.suppress(OSError):
            os.setsid()
        parent_watch: threading.Event | None = None
        if self._parent_pid is not None:
            expect_direct = (
                self._process_cfg is None
                or self._process_cfg.start_method != StartMethod.FORKSERVER
            )
            parent_watch = ProcessGroupMixin.watch_parent_death(
                self._parent_pid,
                kill_group=True,
                expect_direct_parent=expect_direct,
            )
            if parent_watch is None:
                if os.getpgrp() == os.getpid():
                    ProcessGroupMixin.terminate_pgid(os.getpid())
                return
        self.register_hang_dump_signal_handler()
        try:
            from rlinf.utils.omega_resolver import omegaconf_register
        except ImportError:
            pass
        else:
            omegaconf_register()

        try:
            # Phase 1: apply process tuning (thread caps, CPU affinity, env vars),
            # bind any requested accelerator device, construct and validate the env
            # on the child's main thread, and signal readiness.
            if self._process_cfg is not None:
                self._process_cfg.apply_in_child(before_init=True)
            if self._device is not None:
                from ..serving.inspector import _EnvInspector

                _EnvInspector.set_thread_device(self._device)
            self._env = self._env_fn_box.unwrap()()
            self._validate_hosted_env()
            if self._process_cfg is not None:
                self._process_cfg.apply_in_child(before_init=False)
            # Re-register after simulator init in case native runtimes reset SIGUSR1.
            self.register_hang_dump_signal_handler()
            ready_payload = (
                self._collect_ready_metadata() if self._send_metadata else None
            )
            self._conn.send(("ready", ready_payload))

            # Phase 2: serve request-reply RPC messages until explicit close or EOF.
            while True:
                try:
                    op, payload = self._conn.recv()
                except (EOFError, BrokenPipeError, ConnectionResetError):
                    break

                if op == "close":
                    self._handle_close()
                    break

                if op == "reset_with_is_start":
                    is_start_val, args, kwargs = payload
                    self._handle_call(
                        ("reset", args, kwargs), set_is_start=bool(is_start_val)
                    )
                    continue

                if op != "call":
                    self._conn.send(
                        ("error", ("RuntimeError", f"Unknown worker op {op!r}.", ""))
                    )
                    continue

                self._handle_call(payload)
        except (KeyboardInterrupt, EOFError, BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            # Close any already-constructed env cleanly before notifying the parent
            # so rejection or late init failure never loses close() to teardown.
            self._close_hosted_env_once()
            with contextlib.suppress(Exception):
                self._conn.send(
                    ("fatal", (type(exc).__name__, str(exc), traceback.format_exc()))
                )
        finally:
            if parent_watch is not None:
                parent_watch.set()
            self._close_hosted_env_once()
            self._async_runner.close()
            with contextlib.suppress(Exception):
                self._conn.close()

    def _handle_close(self) -> None:
        env = self._env
        self._env = None
        try:
            self.close_env(env, run_awaitable=self._async_runner.run)
        except Exception as exc:
            self._closed = True
            self._conn.send(
                ("error", (type(exc).__name__, str(exc), traceback.format_exc()))
            )
            return
        self._closed = True
        self._conn.send(("ok", None))

    def _handle_call(
        self,
        payload: tuple[str, tuple[Any, ...], dict[str, Any]],
        *,
        set_is_start: bool | None = None,
    ) -> None:
        method_name, args, kwargs = payload
        try:
            if set_is_start is not None:
                self._env.is_start = set_is_start
            target = getattr(self._env, method_name)
            if not callable(target):
                raise TypeError(
                    f"Attribute {method_name!r} on {type(self._env).__name__} is not callable."
                )
            result = target(*args, **kwargs)
            if inspect.isawaitable(result):
                result = self._async_runner.run(result)
        except Exception as exc:
            self._conn.send(
                ("error", (type(exc).__name__, str(exc), traceback.format_exc()))
            )
            return
        try:
            self._conn.send(("ok", result))
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
            raise
        except Exception as exc:
            self._conn.send(
                ("error", (type(exc).__name__, str(exc), traceback.format_exc()))
            )


class _ProcessPool(Generic[EnvT]):
    """Internal parallel multi-worker subprocess engine backing :class:`BatchVectorEnv`."""

    _LABEL_PREFIX: ClassVar[str] = "BatchVectorEnv worker"

    def __init__(
        self,
        env_fns: Sequence[Callable[[], EnvT]],
        *,
        in_process: bool = False,
        process_cfg: ProcessConfig | Sequence[ProcessConfig],
    ) -> None:
        factories = list(env_fns)
        if not factories:
            raise ValueError("Expected at least one environment factory in env_fns.")
        for idx, fn in enumerate(factories):
            if not callable(fn):
                raise TypeError(
                    f"Expected callable factory at env_fns[{idx}], got {type(fn).__name__}."
                )
            if not in_process:
                _ProcessWorker.validate_factory(fn, host_label="BatchVectorEnv")

        if isinstance(process_cfg, ProcessConfig):
            worker_cfgs = tuple(process_cfg for _ in factories)
        else:
            worker_cfgs = tuple(process_cfg)
            if len(worker_cfgs) != len(factories):
                raise ValueError(
                    f"Expected {len(factories)} per-worker ProcessConfig entries, "
                    f"got {len(worker_cfgs)}."
                )

        self._env_fns: tuple[Callable[[], EnvT], ...] = tuple(factories)
        self._in_process: bool = bool(in_process)
        self._worker_cfgs: tuple[ProcessConfig, ...] = worker_cfgs
        self._process_cfg: ProcessConfig = worker_cfgs[0]
        self._rpc_timeout_s: float | None = self._process_cfg.rpc_timeout_s

        self._local_envs: list[EnvT] = []
        self._async_runner = _SyncAsyncRunner(owner="BatchVectorEnv(in_process=True)")
        self._conns: list[LocalConnection] = []
        self._procs: list[BaseProcess] = []
        self._live_handles: list[Any] = [[], []]
        self._saved_states: list[bytes] | None = None
        self._offloaded: bool = False
        self._faulted_reason: str | None = None
        self._closed: bool = False
        # Run before multiprocessing._exit_function joins non-daemon children.
        self._exit_finalizer = multiprocessing.util.Finalize(
            self,
            self._finalize_worker_handles,
            args=(self._live_handles,),
            exitpriority=0,
        )

        self._spawn_all()

    @staticmethod
    def _finalize_worker_handles(live_handles: list[Any]) -> None:
        conns: list[LocalConnection] = list(live_handles[0])
        procs: list[BaseProcess] = list(live_handles[1])
        live_handles[0] = []
        live_handles[1] = []
        for proc in procs:
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.terminate()
        term_deadline = time.monotonic() + 1.0
        for proc in procs:
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.join(timeout=max(0.0, term_deadline - time.monotonic()))
        for proc in procs:
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.kill()
        kill_deadline = time.monotonic() + 0.5
        for proc in procs:
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.join(timeout=max(0.0, kill_deadline - time.monotonic()))
        for proc in procs:
            ProcessGroupMixin.terminate_pgid(proc.pid)
        for conn in conns:
            with contextlib.suppress(Exception):
                conn.close(peer_dead=True)

    def __len__(self) -> int:
        return len(self._env_fns)

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def supports_offload(self) -> bool:
        return self._process_cfg.offload == OffloadMode.PROCESS_RESPAWN

    @property
    def is_offloaded(self) -> bool:
        return self._offloaded

    @property
    def has_saved_state(self) -> bool:
        return self._saved_states is not None

    @property
    def in_process(self) -> bool:
        return self._in_process

    @property
    def is_physical(self) -> bool:
        if not self._in_process:
            return False
        from ..serving.inspector import _EnvInspector

        return any(_EnvInspector.is_physical(env) for env in self._local_envs)

    @property
    def offload_mode(self) -> OffloadMode:
        return self._process_cfg.offload

    @property
    def process_config(self) -> ProcessConfig:
        return self._process_cfg

    @property
    def worker_process_configs(self) -> tuple[ProcessConfig, ...]:
        return self._worker_cfgs

    def normalize_index(self, index: int) -> int:
        if isinstance(index, bool):
            raise TypeError(f"Expected int worker index, got bool ({index!r}).")
        try:
            idx = operator.index(index)
        except TypeError as exc:
            raise TypeError(
                f"Expected int worker index, got {type(index).__name__}."
            ) from exc
        n = len(self._env_fns)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"Worker index {index} out of range for size {n}.")
        return idx

    def normalize_indices(
        self, ids: int | numbers.Integral | Iterable[int] | None
    ) -> list[int]:
        if ids is None:
            return list(range(len(self._env_fns)))
        if isinstance(ids, (bool, str, bytes, bytearray)):
            raise TypeError(
                f"Expected int or iterable of worker indices, got {type(ids).__name__} ({ids!r})."
            )
        if isinstance(ids, (int, numbers.Integral)):
            return [self.normalize_index(operator.index(ids))]
        return [self.normalize_index(i) for i in ids]

    @classmethod
    def _remaining_timeout(
        cls, deadline: float | None, *, worker_idx: int, action: str
    ) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError(f"{cls._LABEL_PREFIX} {worker_idx} timed out {action}.")
        return remaining

    def _gather_replies(
        self,
        items: list[tuple[int, LocalConnection, BaseProcess]],
        *,
        method_name: str,
        deadline: float | None,
        ok_tag: str,
    ) -> tuple[list[Any], Exception | None, str | None]:
        results: list[Any] = [None] * len(items)
        first_error: Exception | None = None
        fault_reason: str | None = None
        pending: dict[LocalConnection, tuple[int, int, BaseProcess]] = {
            conn: (pos, idx, proc) for pos, (idx, conn, proc) in enumerate(items)
        }
        wait_action = f"waiting for {method_name}()"

        while pending and fault_reason is None:
            first_idx = min(idx for _, idx, _ in pending.values())
            try:
                timeout = self._remaining_timeout(
                    deadline, worker_idx=first_idx, action=wait_action
                )
            except TimeoutError as exc:
                for _, idx, proc in pending.values():
                    _ProcessWorker.dump_hung_child_tracebacks(
                        proc,
                        label=f"{self._LABEL_PREFIX} {idx}",
                        action=wait_action,
                        timeout_s=self._rpc_timeout_s,
                    )
                first_error = first_error or exc
                fault_reason = f"timed out {wait_action}"
                break
            ready = LocalConnection.wait(pending.keys(), timeout=timeout)
            if not ready:
                for _, idx, proc in pending.values():
                    _ProcessWorker.dump_hung_child_tracebacks(
                        proc,
                        label=f"{self._LABEL_PREFIX} {idx}",
                        action=wait_action,
                        timeout_s=self._rpc_timeout_s,
                    )
                first_error = first_error or TimeoutError(
                    f"{self._LABEL_PREFIX} {first_idx} timed out {wait_action}."
                )
                fault_reason = f"timed out {wait_action}"
                break

            for conn in ready:
                pos, idx, proc = pending.pop(conn)
                try:
                    recv_timeout = self._remaining_timeout(
                        deadline, worker_idx=idx, action=wait_action
                    )
                    tag, payload = conn.recv(timeout=recv_timeout)
                except TimeoutError as exc:
                    _ProcessWorker.dump_hung_child_tracebacks(
                        proc,
                        label=f"{self._LABEL_PREFIX} {idx}",
                        action=wait_action,
                        timeout_s=self._rpc_timeout_s,
                    )
                    err = TimeoutError(
                        f"{self._LABEL_PREFIX} {idx} timed out {wait_action}."
                    )
                    err.__cause__ = exc
                    first_error = first_error or err
                    fault_reason = f"timed out {wait_action}"
                    break
                except (
                    EOFError,
                    BrokenPipeError,
                    ConnectionResetError,
                    OSError,
                ) as exc:
                    exitcode = _ProcessWorker.reap_exitcode(proc)
                    err = RuntimeError(
                        f"{self._LABEL_PREFIX} {idx} terminated unexpectedly "
                        f"during {method_name}() (exitcode={exitcode})."
                    )
                    err.__cause__ = exc
                    first_error = first_error or err
                    fault_reason = f"worker {idx} disconnected during {method_name}()"
                    break
                except Exception as exc:
                    first_error = first_error or exc
                    fault_reason = f"worker {idx} receive error during {method_name}()"
                    break

                if tag == ok_tag:
                    results[pos] = payload
                elif tag == "error" and ok_tag == "ok":
                    exc_name, msg, tb = payload
                    first_error = first_error or _ProcessWorker.build_remote_error(
                        f"{self._LABEL_PREFIX} {idx}", method_name, exc_name, msg, tb
                    )
                elif tag == "fatal":
                    exc_name, msg, tb = payload
                    first_error = first_error or _ProcessWorker.build_remote_error(
                        f"{self._LABEL_PREFIX} {idx}", method_name, exc_name, msg, tb
                    )
                    fault_reason = f"worker {idx} failed fatally during {method_name}()"
                    break
                else:
                    first_error = first_error or RuntimeError(
                        f"{self._LABEL_PREFIX} {idx} sent unexpected reply "
                        f"tag {tag!r} during {method_name}()."
                    )
                    fault_reason = f"worker {idx} protocol error during {method_name}()"
                    break

        return results, first_error, fault_reason

    def _spawn_all(self) -> None:
        if self._in_process:
            envs: list[EnvT] = []
            try:
                for fn in self._env_fns:
                    envs.append(fn())
            except BaseException:
                try:
                    for env in envs:
                        _ProcessWorker.close_env(
                            env,
                            suppress_errors=True,
                            run_awaitable=self._async_runner.run,
                        )
                finally:
                    self._async_runner.close()
                raise
            self._local_envs = envs
            return

        ctx: Any = multiprocessing.get_context(self._process_cfg.start_method.value)
        conns: list[LocalConnection] = []
        procs: list[BaseProcess] = []
        try:
            # Phase 1: launch every child process before waiting so init overlaps.
            for idx, fn in enumerate(self._env_fns):
                parent_conn, child_conn = LocalConnection.pair()
                # SOCK_CLOEXEC closes parent sockets on exec (spawn/forkserver),
                # whereas fork() keeps them open in the child unless closed explicitly.
                inherited_parent_conns = (
                    (*conns, parent_conn)
                    if self._process_cfg.start_method == StartMethod.FORK
                    else ()
                )
                proc = ctx.Process(
                    target=_ProcessWorker.run,
                    name=f"BatchVectorEnv-{idx}",
                    args=(
                        child_conn,
                        _CloudpickleBox(fn),
                        inherited_parent_conns,
                        self._worker_cfgs[idx],
                        False,
                        1,
                        None,
                        os.getpid(),
                        "BatchVectorEnv",
                    ),
                    daemon=self._worker_cfgs[idx].daemon,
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

            # Phase 2: await readiness from every worker, failing fast on error/timeout.
            deadline = (
                time.monotonic() + self._rpc_timeout_s
                if self._rpc_timeout_s is not None
                else None
            )
            items = [
                (idx, conn, proc) for idx, (conn, proc) in enumerate(zip(conns, procs))
            ]
            _, err, _ = self._gather_replies(
                items, method_name="__init__", deadline=deadline, ok_tag="ready"
            )
            if err is not None:
                raise err

            self._conns = conns
            self._procs = procs
            self._live_handles[0] = conns
            self._live_handles[1] = procs
        except BaseException as exc:
            if not self._conns and conns:
                self._conns = conns
                self._procs = procs
                self._live_handles[0] = conns
                self._live_handles[1] = procs
                # Roll back gracefully on init errors/rejections so sibling workers
                # finish env.close() cleanly before exiting; kill immediately on
                # timeouts or interrupts.
                self._shutdown_workers(
                    graceful=not isinstance(exc, (TimeoutError, KeyboardInterrupt))
                )
            raise

    def _fault_message(self, method_name: str) -> str:
        recovery = (
            "close() it or reset via offload(keep_state=False) and onload()."
            if self._process_cfg.offload == OffloadMode.PROCESS_RESPAWN
            else "close() it."
        )
        return (
            f"Cannot call {method_name}() on BatchVectorEnv after "
            f"{self._faulted_reason}; {recovery}"
        )

    def _fault(self, reason: str) -> None:
        self._faulted_reason = reason
        self._shutdown_workers(graceful=False)

    @staticmethod
    def _prepare_worker_call(
        target_ids: list[int],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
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

        return [
            (
                tuple(
                    arg.values[pos] if isinstance(arg, _PerEnvArg) else arg
                    for arg in args
                ),
                {
                    key: (val.values[pos] if isinstance(val, _PerEnvArg) else val)
                    for key, val in kwargs.items()
                },
            )
            for pos in range(count)
        ]

    def invoke(
        self,
        target_ids: list[int],
        method_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> list[Any]:
        if self._closed:
            raise RuntimeError(
                f"Cannot call {method_name}() on a closed BatchVectorEnv."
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
                result = target(*w_args, **w_kwargs)
                if inspect.isawaitable(result):
                    result = self._async_runner.run(result)
                results.append(result)
            return results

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
        sent: list[int] = []
        send_started = False
        first_error: Exception | None = None
        fault_reason: str | None = None
        results: list[Any] = []
        deadline = (
            time.monotonic() + self._rpc_timeout_s
            if self._rpc_timeout_s is not None
            else None
        )
        send_action = f"sending {method_name}()"

        try:
            for idx, (w_args, w_kwargs) in zip(target_ids, calls):
                try:
                    send_timeout = self._remaining_timeout(
                        deadline, worker_idx=idx, action=send_action
                    )
                    send_started = True
                    self._conns[idx].send(
                        ("call", (method_name, w_args, w_kwargs)),
                        timeout=send_timeout,
                    )
                    sent.append(idx)
                except TimeoutError as exc:
                    _ProcessWorker.dump_hung_child_tracebacks(
                        self._procs[idx],
                        label=f"{self._LABEL_PREFIX} {idx}",
                        action=send_action,
                        timeout_s=self._rpc_timeout_s,
                    )
                    err = TimeoutError(
                        f"{self._LABEL_PREFIX} {idx} timed out {send_action}."
                    )
                    err.__cause__ = exc
                    first_error = err
                    fault_reason = f"timed out {send_action}"
                    break
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    EOFError,
                    OSError,
                ) as exc:
                    exitcode = _ProcessWorker.reap_exitcode(self._procs[idx])
                    err = RuntimeError(
                        f"{self._LABEL_PREFIX} {idx} closed connection while "
                        f"{send_action} (exitcode={exitcode})."
                    )
                    err.__cause__ = exc
                    first_error = err
                    fault_reason = f"worker {idx} disconnected during {method_name}()"
                    break
                except Exception as exc:
                    first_error = exc
                    if self._conns[idx].closed:
                        fault_reason = (
                            f"worker {idx} protocol error during {method_name}(): {exc}"
                        )
                    break

            if fault_reason is None and sent:
                items = [(idx, self._conns[idx], self._procs[idx]) for idx in sent]
                results, gather_err, fault_reason = self._gather_replies(
                    items,
                    method_name=method_name,
                    deadline=deadline,
                    ok_tag="ok",
                )
                first_error = first_error or gather_err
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
        if self._process_cfg.offload != OffloadMode.PROCESS_RESPAWN:
            raise ValueError(
                f"offload() requires offload='process_respawn', got {self._process_cfg.offload!r}."
            )
        if self._closed:
            return
        if self._offloaded:
            if not keep_state:
                self._saved_states = None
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
            raw_states = self.invoke(all_ids, "get_state", (), {})
            if all(state is None for state in raw_states):
                saved_states = None
            else:
                saved_states = []
                for idx, state in enumerate(raw_states):
                    if not isinstance(state, (bytes, bytearray)):
                        raise TypeError(
                            f"Expected worker {idx} get_state() to return bytes, "
                            f"got {type(state).__name__}."
                        )
                    saved_states.append(bytes(state))

        self._saved_states = saved_states
        self._offloaded = True
        self._shutdown_workers(graceful=True)

    def onload(self) -> bool:
        if self._closed:
            raise RuntimeError("Cannot call onload() on a closed BatchVectorEnv.")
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
                self.invoke(all_ids, "load_state", (per_env(states),), {})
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
            try:
                for env in envs:
                    _ProcessWorker.close_env(
                        env,
                        suppress_errors=True,
                        run_awaitable=self._async_runner.run,
                    )
            finally:
                self._async_runner.close()
            return

        conns = self._conns
        procs = self._procs
        self._conns = []
        self._procs = []
        self._live_handles[0] = []
        self._live_handles[1] = []

        interrupted = False
        try:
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
                            if remaining > 0.0 and conn.poll(remaining):
                                conn.recv(timeout=remaining)
                join_deadline = time.monotonic() + 5.0
                for proc in procs:
                    if proc.is_alive():
                        with contextlib.suppress(Exception):
                            proc.join(
                                timeout=max(0.0, join_deadline - time.monotonic())
                            )
        except BaseException:
            interrupted = True
            raise
        finally:
            for proc in procs:
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.terminate()
            term_deadline = time.monotonic() + (0.2 if interrupted else 2.0)
            for proc in procs:
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.join(timeout=max(0.0, term_deadline - time.monotonic()))
            for proc in procs:
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.kill()
            kill_deadline = time.monotonic() + 1.0
            for proc in procs:
                if proc.is_alive():
                    with contextlib.suppress(Exception):
                        proc.join(timeout=max(0.0, kill_deadline - time.monotonic()))
            for proc in procs:
                ProcessGroupMixin.terminate_pgid(proc.pid)
            for conn, proc in zip(conns, procs):
                peer_dead = (not graceful) or interrupted or (proc.exitcode != 0)
                with contextlib.suppress(Exception):
                    conn.close(peer_dead=peer_dead)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._saved_states = None
        self._offloaded = False
        self._faulted_reason = None
        self._shutdown_workers(graceful=True)
        self._exit_finalizer.cancel()

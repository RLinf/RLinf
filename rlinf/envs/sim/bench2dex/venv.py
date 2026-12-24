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

"""Spawn isolated Bench2Dex scenes for the shared BaseVectorEnv scheduler."""

from __future__ import annotations

import ctypes
import multiprocessing
import multiprocessing.util
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Any, Callable

import cloudpickle
import numpy as np

from rlinf.utils.logging import get_logger


class CloudpickleWrapper:
    """Serialize worker factory callables across spawn multiprocessing pipes."""

    def __init__(self, data: Any) -> None:
        self.data = data

    def __getstate__(self) -> bytes:
        return cloudpickle.dumps(self.data)

    def __setstate__(self, data: bytes) -> None:
        self.data = cloudpickle.loads(data)


class _Bench2DexWorkerBase:
    """Minimal worker lifecycle base shared with Bench2DexVectorEnv."""

    def __init__(self, env_fn: Callable[[], Any]) -> None:
        self._env_fn = env_fn
        self.is_closed = False
        self._seed: int | None = None

    def seed(self, seed: int | None = None) -> None:
        self._seed = seed


class _Bench2DexVectorBase:
    """Minimal synchronous vector-env pool replacing removed rlinf.envs.venv.BaseVectorEnv."""

    def __init__(
        self,
        env_fns: list[Callable[[], Any]],
        worker_fn: Callable[[Callable[[], Any]], Any],
    ) -> None:
        self.worker_fn = worker_fn
        self.workers = [worker_fn(fn) for fn in env_fns]
        self.env_num = len(self.workers)
        self.is_closed = False
        self.is_async = False

    def _assert_is_not_closed(self) -> None:
        if self.is_closed:
            raise ValueError("Cannot operate on a closed Bench2DexVectorEnv.")

    def _wrap_id(self, env_id: Any = None) -> list[int]:
        if env_id is None:
            return list(range(self.env_num))
        if np.isscalar(env_id):
            return [int(env_id)]
        return [int(i) for i in env_id]

    def get_env_attr(self, key: str, id: Any = None) -> list[Any]:
        self._assert_is_not_closed()
        return [self.workers[i].get_env_attr(key) for i in self._wrap_id(id)]

    def set_env_attr(self, key: str, value: Any, id: Any = None) -> None:
        self._assert_is_not_closed()
        for i in self._wrap_id(id):
            self.workers[i].set_env_attr(key, value)

    def reset(self, id: Any = None, **kwargs: Any) -> tuple:
        self._assert_is_not_closed()
        ids = self._wrap_id(id)
        seed = kwargs.get("seed")
        if isinstance(seed, list):
            if len(seed) != len(ids):
                raise ValueError(f"Expected {len(ids)} reset seeds, got {len(seed)}.")
            reset_kwargs = [{**kwargs, "seed": s} for s in seed]
        else:
            reset_kwargs = [kwargs] * len(ids)
        for env_id, env_kwargs in zip(ids, reset_kwargs, strict=True):
            self.workers[env_id].send(None, **env_kwargs)
        results = [self.workers[env_id].recv() for env_id in ids]
        return (
            np.array([result[0] for result in results], dtype=object),
            [result[1] for result in results],
        )


if TYPE_CHECKING:
    from .runtime import Bench2DexRuntime


@dataclass(frozen=True)
class _WorkerFailure:
    command: str
    traceback: str


_READY = "ready"
_CLOSE_TIMEOUT_S = 10.0
_TERMINATE_TIMEOUT_S = 5.0


def _set_parent_death_signal() -> None:
    """Ask Linux to terminate this simulator child if its parent dies abruptly."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def _worker(remote: Connection, env_fn: CloudpickleWrapper) -> None:
    """Run the standard subprocess protocol with one scene/app owner."""
    _set_parent_death_signal()
    runtime = None
    command = "initialize"
    try:
        runtime = env_fn.data()
        remote.send(_READY)
        while True:
            command, data = remote.recv()
            if command == "chunk_step":
                actions, capture_intermediate_observations = data
                remote.send(
                    runtime.chunk_step(
                        actions,
                        capture_intermediate_observations=capture_intermediate_observations,
                    )
                )
            elif command == "reset":
                remote.send(runtime.reset(**data))
            elif command == "getattr":
                remote.send(getattr(runtime, data, None))
            elif command == "setattr":
                setattr(runtime, data["key"], data["value"])
                remote.send(None)
            elif command == "close":
                owner, runtime = runtime, None
                owner.close()
                remote.send(None)
                return
            else:
                raise ValueError(f"Unexpected Bench2Dex worker command {command!r}")
    except (EOFError, BrokenPipeError):
        pass  # The parent closed its connection.
    except Exception:
        failure = _WorkerFailure(command, traceback.format_exc())
        try:
            remote.send(failure)
        except (BrokenPipeError, EOFError, OSError):
            pass
        raise
    finally:
        try:
            if runtime is not None:
                runtime.close()
        finally:
            remote.close()


class Bench2DexSubprocEnvWorker(_Bench2DexWorkerBase):
    """Own one spawned simulator; reuse BaseVectorEnv's send-all/receive-all API.

    NumPy observations travel through the existing pipe protocol. Isaac imports
    and SimulationApp ownership stay inside the runtime factory in the child.
    """

    def __init__(self, env_fn: Callable[[], Bench2DexRuntime]) -> None:
        ctx = multiprocessing.get_context("spawn")
        self.parent_remote, self.child_remote = ctx.Pipe()
        self.process = ctx.Process(
            target=_worker,
            args=(self.child_remote, CloudpickleWrapper(env_fn)),
            daemon=True,
        )
        try:
            self.process.start()
        except BaseException:
            self.parent_remote.close()
            self.child_remote.close()
            raise
        self.child_remote.close()
        self.pending = True
        _Bench2DexWorkerBase.__init__(self, env_fn)

    def wait_ready(self) -> None:
        """Raise the child's initialization traceback, if any."""
        if self.recv() != _READY:
            raise RuntimeError("Expected Bench2Dex subprocess ready acknowledgment")

    def _send(self, message: list) -> None:
        if self.pending:
            raise RuntimeError("Bench2Dex subprocess already has a pending request")
        try:
            self.parent_remote.send(message)
        except (BrokenPipeError, EOFError, OSError):
            if self.parent_remote.poll(0):
                self.recv()
            raise
        self.pending = True

    def send(self, action: Any, **kwargs: Any) -> None:
        if action is None:
            if "seed" in kwargs:
                _Bench2DexWorkerBase.seed(self, kwargs["seed"])
            self._send(["reset", kwargs])
        else:
            raise NotImplementedError(
                "Bench2DexSubprocEnvWorker executes actions through send_chunk"
            )

    def recv(self) -> Any:
        """Receive a transition or raise the simulator's original traceback."""
        try:
            result = self.parent_remote.recv()
            self.pending = False
        except (EOFError, OSError) as exc:
            self.pending = False
            self.process.join(timeout=0.1)
            raise RuntimeError(
                f"Expected a Bench2Dex response; subprocess {self.process.pid} "
                f"closed its pipe (exit code {self.process.exitcode})"
            ) from exc
        if isinstance(result, _WorkerFailure):
            raise RuntimeError(
                f"Bench2Dex subprocess failed during {result.command}:\n"
                f"{result.traceback}"
            )
        return result

    def _request(self, command: str, data: Any) -> Any:
        self._send([command, data])
        return self.recv()

    def send_chunk(
        self, actions: Any, *, capture_intermediate_observations: bool = True
    ) -> None:
        """Send a scene's complete action chunk without waiting for its result."""
        self._send(["chunk_step", (actions, capture_intermediate_observations)])

    def reset(self, **kwargs: Any) -> tuple[dict, dict]:
        """Reset this scene through the same protocol as batched resets."""
        self.send(None, **kwargs)
        return self.recv()

    def get_env_attr(self, key: str) -> Any:
        return self._request("getattr", key)

    def set_env_attr(self, key: str, value: Any) -> None:
        self._request("setattr", {"key": key, "value": value})

    def render(self, **kwargs: Any) -> Any:
        del kwargs
        raise NotImplementedError(
            "Bench2Dex renders observations inside reset and chunk_step"
        )

    def request_close(self) -> None:
        """Ask an idle child to exit; drop the pipe if a reply is unconsumed."""
        if self.pending or not self.process.is_alive():
            self.parent_remote.close()
            return
        try:
            self.parent_remote.send(["close", None])
        except (BrokenPipeError, EOFError, OSError):
            self.parent_remote.close()

    def finish_close(self, deadline: float) -> None:
        """Join, then terminate or kill the child once the deadline passes."""
        try:
            self.process.join(timeout=max(0.0, deadline - time.monotonic()))
            for stop in (self.process.terminate, self.process.kill):
                if not self.process.is_alive():
                    break
                get_logger().warning(
                    f"Bench2Dex subprocess {self.process.pid} did not exit; "
                    f"calling {stop.__name__}"
                )
                stop()
                self.process.join(timeout=_TERMINATE_TIMEOUT_S)
            if self.process.is_alive():
                raise RuntimeError(
                    f"Expected Bench2Dex subprocess {self.process.pid} to exit "
                    "after killing; it is still alive"
                )
        finally:
            self.parent_remote.close()

    def close_env(self) -> None:
        self.request_close()
        self.finish_close(time.monotonic() + _CLOSE_TIMEOUT_S)


def _close_workers(workers: list[Bench2DexSubprocEnvWorker]) -> None:
    """Close all open workers against one shared deadline."""
    open_workers = [worker for worker in workers if not worker.is_closed]
    for worker in open_workers:
        worker.is_closed = True
        worker.request_close()
    deadline = time.monotonic() + _CLOSE_TIMEOUT_S
    errors: list[BaseException] = []
    for worker in open_workers:
        try:
            worker.finish_close(deadline)
        except BaseException as exc:
            errors.append(exc)
    if errors:
        raise errors[0]


class Bench2DexVectorEnv(_Bench2DexVectorBase):
    """Schedule scene chunks using the existing subprocess pool and lifecycle."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._finalizer = multiprocessing.util.Finalize(
            self,
            _close_workers,
            args=(list(self.workers),),
            exitpriority=10,
        )
        try:
            for worker in self.workers:
                worker.wait_ready()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close all children against one shared deadline."""
        self._assert_is_not_closed()
        self.is_closed = True
        self._finalizer.cancel()
        _close_workers(self.workers)

    def _validate_env_ids(self, ids: list) -> None:
        if any(
            isinstance(i, bool)
            or not isinstance(i, (int, np.integer))
            or not 0 <= int(i) < self.env_num
            for i in ids
        ):
            raise ValueError(
                f"Expected environment IDs in [0, {self.env_num}), got {ids}"
            )
        if self.is_async:
            self._assert_id(ids)

    def reset(self, id=None, *, reset_state_ids=None, **kwargs: Any) -> tuple:
        """Reset selected scenes with an optional initial-state ID per scene."""
        if reset_state_ids is None:
            return super().reset(id=id, **kwargs)
        self._assert_is_not_closed()
        ids = list(self._wrap_id(id))
        states = np.asarray(reset_state_ids)
        if (
            not ids
            or len(set(ids)) != len(ids)
            or states.shape != (len(ids),)
            or not np.issubdtype(states.dtype, np.integer)
            or (states < 0).any()
        ):
            raise ValueError(
                "Expected one nonnegative integer reset_state_id per unique "
                f"environment, got env_ids={ids}, reset_state_ids={reset_state_ids}"
            )
        self._validate_env_ids(ids)
        seed = kwargs.get("seed")
        if isinstance(seed, list):
            if len(seed) != len(ids):
                raise ValueError(f"Expected {len(ids)} reset seeds, got {len(seed)}.")
            reset_kwargs = [{**kwargs, "seed": s} for s in seed]
        else:
            reset_kwargs = [kwargs] * len(ids)
        for env_id, state_id, env_kwargs in zip(ids, states, reset_kwargs, strict=True):
            self.workers[env_id].send(None, reset_state_id=int(state_id), **env_kwargs)
        results = [self.workers[env_id].recv() for env_id in ids]
        return (
            np.array([result[0] for result in results], dtype=object),
            [result[1] for result in results],
        )

    def chunk_step(
        self,
        commands: list,
        env_ids=None,
        *,
        capture_intermediate_observations: bool = True,
    ) -> list[list[tuple]]:
        """Send to all selected scenes, then collect their executed transitions.

        Each command contains one scene's complete chunk. Results follow
        ``env_ids`` order and omit actions after that scene terminates.
        """
        self._assert_is_not_closed()
        ids = list(self._wrap_id(env_ids))
        if len(commands) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError(
                "Expected one chunk per unique environment ID, "
                f"got {len(commands)} chunks and env_ids={ids}"
            )
        self._validate_env_ids(ids)
        for command, env_id in zip(commands, ids, strict=True):
            self.workers[env_id].send_chunk(
                command,
                capture_intermediate_observations=capture_intermediate_observations,
            )
        return [self.workers[env_id].recv() for env_id in ids]

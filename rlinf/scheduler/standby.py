# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preload Python dependencies before handing a process to Ray's worker entrypoint.

This file also runs directly as a lightweight ``py_executable`` launcher. Keep
its imports independent of RLinf, Ray, and accelerator libraries.
"""

import argparse
import array
import contextlib
import ctypes
import fcntl
import importlib
import json
import logging
import os
import runpy
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Generic, TypeVar

_SCRIPT = str(Path(__file__).resolve())
_ENV_GUARDS = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "PYTHONPATH",
    "PYTHONHOME",
    "LD_LIBRARY_PATH",
    "OMP_NUM_THREADS",
    "RAY_JOB_ID",
    "RAY_RAYLET_PID",
)


def _raylet_environment() -> dict[str, str]:
    return {"RAY_RAYLET_PID": os.environ["RAY_RAYLET_PID"]}


@contextlib.contextmanager
def _locked(directory: Path):
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _parent_death_signal(value: int) -> None:
    if sys.platform == "linux":
        if ctypes.CDLL(None, use_errno=True).prctl(1, value, 0, 0, 0):
            raise OSError(ctypes.get_errno(), "Cannot set parent death signal")


class StandbyProcess:
    """Own one node-local Python process until Ray activates it.

    The child imports ``modules`` without constructing an actor or connecting
    to Ray. ``command`` can replace a Ray actor's ``runtime_env.py_executable``.
    Activation is single-use and preserves native ActorHandles and Ray APIs.

    Args:
        modules: Module names, optionally followed by ``:callable`` to run a
            zero-argument initializer after import. Initialization must not
            connect to Ray or initialize a process group in the standby parent.
            Private subprocesses must remain in its process group and terminate
            when their parent dies. Their resources belong to the standby.
        env_vars: Environment required during import and activation. These keys
            and accelerator/Python environment guards must match at activation.
        python_executable: Python interpreter used by the target actor.
        cwd: Target worker's working directory. Defaults to the current one.
    """

    def __init__(
        self,
        modules: Sequence[str],
        *,
        env_vars: Mapping[str, str] | None = None,
        python_executable: str = sys.executable,
        cwd: str | None = None,
    ) -> None:
        """Start a fresh interpreter and import its dependencies asynchronously."""
        self._closed = False
        self._failure = ""
        self._mutex = threading.Lock()
        environment = dict(os.environ)
        environment.update(env_vars or {})
        ray_module = sys.modules.get("ray")
        if (
            ray_module is not None
            and ray_module.is_initialized()
            and "RAY_JOB_ID" not in (env_vars or {})
        ):
            # Ray's native extension reads job configuration during import.
            # Updating os.environ only at activation is too late for that cache.
            environment["RAY_JOB_ID"] = ray_module.get_runtime_context().get_job_id()
        if (
            ray_module is not None
            and ray_module.is_initialized()
            and "RAY_RAYLET_PID" not in (env_vars or {})
            and not environment.get("RAY_RAYLET_PID")
        ):
            # Drivers do not inherit the Raylet environment. Query a worker on
            # this node before importing Ray's native extension in the spare.
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

            probe = ray_module.remote(num_cpus=0)(_raylet_environment).options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=ray_module.get_runtime_context().get_node_id(),
                    soft=False,
                )
            )
            environment.update(ray_module.get(probe.remote(), timeout=30))
        # Ray hides GPUs from CPU-only actors. Callers preparing GPU actors must
        # explicitly provide the same visibility that Ray will assign them.
        environment.setdefault("CUDA_VISIBLE_DEVICES", "")
        guards = set(_ENV_GUARDS) | set(env_vars or {})
        self._directory = Path(tempfile.mkdtemp(prefix="rlinf-standby-"))
        config = {
            "modules": list(modules),
            "environment": {key: environment.get(key) for key in guards},
            "parent_pid": os.getpid(),
        }
        (self._directory / "config.json").write_text(json.dumps(config))
        self.command = shlex.join(
            [python_executable, _SCRIPT, "--activate", str(self._directory)]
        )
        started: Future[subprocess.Popen] = Future()
        # Linux parent-death signals follow the creating thread. Keep that
        # thread alive until the child exits, even when the caller is transient.
        self._supervisor = threading.Thread(
            target=self._supervise,
            args=(started, python_executable, environment, cwd),
            daemon=True,
        )
        self._supervisor.start()
        self._process = started.result()

    @property
    def pid(self) -> int:
        """The preloaded process PID on its owning node."""
        return self._process.pid

    @property
    def ready(self) -> bool:
        """Whether imports completed and the process is still unclaimed."""
        return (
            not self._closed
            and (self._directory / "ready").exists()
            and not (self._directory / "active").exists()
            and self._process.poll() is None
        )

    def wait(self, timeout: float = 60.0) -> None:
        """Wait for imports; raise on import failure, closure, or timeout."""
        deadline = time.monotonic() + timeout
        while not self.ready:
            if (self._directory / "active").exists():
                raise RuntimeError("Standby process has already been activated")
            # The supervisor collects the import error after the child exits.
            if self._closed or not self._supervisor.is_alive():
                raise RuntimeError(
                    f"Standby process exited before becoming ready. {self._failure}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Standby imports did not finish before timeout")
            time.sleep(0.02)

    def close(self) -> None:
        """Terminate an unclaimed standby; leave an activated Ray actor alive."""
        with self._mutex:
            if self._closed:
                return
            self._closed = True
            try:
                with _locked(self._directory):
                    if (
                        not (self._directory / "active").exists()
                        and self._process.poll() is None
                    ):
                        os.killpg(self._process.pid, signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError):
                pass

    def _supervise(
        self, started: Future, interpreter: str, environment: dict, cwd: str | None
    ) -> None:
        try:
            with (self._directory / "import.log").open("wb") as output:
                process = subprocess.Popen(
                    [interpreter, _SCRIPT, "--serve", str(self._directory)],
                    env=environment,
                    cwd=cwd,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except BaseException as error:
            shutil.rmtree(self._directory, ignore_errors=True)
            started.set_exception(error)
            return
        started.set_result(process)
        code = process.wait()
        # Initializers may own subprocesses. They share this session until
        # explicitly detached; neither unused nor activated spares may orphan them.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        if code and not self._closed:
            self._failure = (self._directory / "import.log").read_text(
                errors="replace"
            )[-4096:]
        shutil.rmtree(self._directory, ignore_errors=True)


_Process = TypeVar("_Process")


class StandbySlot(Generic[_Process]):
    """Own one spare until a successful handoff or cleanup.

    The owner serializes operations (a Ray actor or a server transition lock).
    A failed readiness check retires the spare. Once taken, the caller owns
    it and closing the slot cannot terminate the active process.
    """

    def __init__(
        self,
        is_ready: Callable[[_Process], bool],
        terminate: Callable[[_Process], None],
    ) -> None:
        """Create an empty slot with process-specific health and cleanup hooks."""
        self._is_ready = is_ready
        self._terminate = terminate
        self.process: _Process | None = None
        self._warmup = None

    def prepare(self, process: _Process) -> None:
        """Replace any unused process with a new spare."""
        self.close()
        self.process = process

    def replenish(
        self,
        spawn: Callable[[], _Process],
        warmup: Callable[[_Process], Awaitable[None]],
    ) -> None:
        """Start at most one background replacement on the owner's event loop."""
        import asyncio

        if self._warmup is not None and not self._warmup.done():
            return
        if self.process is not None and self._is_ready(self.process):
            return
        self.close()

        async def prepare() -> None:
            process = spawn()
            self.process = process
            try:
                await warmup(process)
            except BaseException:
                if self.process is process:
                    self.process = None
                    self._terminate(process)
                raise

        def report_failure(task: asyncio.Task) -> None:
            if not task.cancelled() and (error := task.exception()) is not None:
                logging.getLogger("RLinf").warning("Standby warmup failed: %s", error)

        self._warmup = asyncio.create_task(prepare())
        self._warmup.add_done_callback(report_failure)

    async def wait(self) -> None:
        """Wait for a shared warmup without letting one cancelled waiter stop it."""
        import asyncio

        if self._warmup is not None:
            await asyncio.shield(self._warmup)

    async def aclose(self) -> None:
        """Cancel and drain any asynchronous warmup before releasing its owner."""
        import asyncio

        task = self._warmup
        self.close()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    def take(self) -> _Process | None:
        """Consume a ready spare at most once."""
        if self._warmup is not None and not self._warmup.done():
            return None
        self._warmup = None
        process = self.process
        if process is None:
            return None
        if not self._is_ready(process):
            self.close()
            return None
        self.process = None
        return process

    def close(self) -> None:
        """Retire an unused spare, if any."""
        if self._warmup is not None:
            self._warmup.cancel()
            self._warmup = None
        process, self.process = self.process, None
        if process is not None:
            self._terminate(process)


class StandbyPool:
    """Own named standbys on one node, optionally hosted as a Ray actor.

    ``prepare`` replaces an unused slot; consumed processes belong to Ray.
    The caller owns the pool and must call ``close`` before shutting it down.
    """

    def __init__(self) -> None:
        """Create an empty node-local pool."""
        self._slots: dict[str, tuple[dict[str, str], StandbySlot[StandbyProcess]]] = {}
        self._claimed: dict[str, StandbyProcess] = {}

    def prepare(
        self,
        key: str,
        modules: list[str],
        env_vars: dict[str, str],
        python_executable: str = sys.executable,
    ) -> int:
        """Prepare one replacement with its future environment; return its PID."""
        self.close([key])
        standby = StandbyProcess(
            modules, env_vars=env_vars, python_executable=python_executable
        )
        slot = StandbySlot[StandbyProcess](
            lambda proc: proc.ready, StandbyProcess.close
        )
        slot.prepare(standby)
        self._slots[key] = (dict(env_vars), slot)
        return standby.pid

    def take(self, key: str, env_vars: dict[str, str]) -> str | None:
        """Return a ready launch command matching the exact prepared environment."""
        slot = self._slots.pop(key, None)
        if slot is None:
            return None
        expected, spare = slot
        if expected != env_vars:
            changed = sorted(
                key
                for key in expected.keys() | env_vars.keys()
                if expected.get(key) != env_vars.get(key)
            )
            logging.getLogger("RLinf").warning(
                "Standby %s unavailable (changed keys=%s)",
                key,
                changed,
            )
            spare.close()
            return None
        standby = spare.take()
        if standby is None:
            return None
        self._claimed[key] = standby
        return standby.command

    def wait(self, key: str, timeout: float = 60.0) -> int:
        """Wait for a named standby to become ready and return its PID."""
        standby = self._slots[key][1].process
        assert standby is not None
        standby.wait(timeout)
        return standby.pid

    def close(self, keys: list[str]) -> None:
        """Retire named slots without terminating already-activated actors."""
        for key in keys:
            slot = self._slots.pop(key, None)
            if slot is not None:
                slot[1].close()
            standby = self._claimed.pop(key, None)
            if standby is not None:
                standby.close()


def _serve(directory: Path) -> None:
    config = json.loads((directory / "config.json").read_text())
    _parent_death_signal(signal.SIGKILL)
    if os.getppid() != config["parent_pid"]:
        return
    for entry in config["modules"]:
        module_name, separator, initializer = entry.partition(":")
        module = importlib.import_module(module_name)
        if separator:
            getattr(module, initializer)()
    ray_module = sys.modules.get("ray")
    distributed = sys.modules.get("torch.distributed")
    if (ray_module is not None and ray_module.is_initialized()) or (
        distributed is not None and distributed.is_initialized()
    ):
        raise RuntimeError(
            "Standby imports must not connect to Ray or initialize process groups"
        )
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(directory / "socket"))
        server.listen(1)
        (directory / "ready").touch()
        while True:
            connection, _ = server.accept()
            with connection:
                data, ancillary, _, _ = connection.recvmsg(
                    1, socket.CMSG_SPACE(3 * array.array("i").itemsize)
                )
                if not data:
                    continue
                descriptors = array.array("i")
                for level, kind, values in ancillary:
                    if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                        descriptors.frombytes(values)
                try:
                    request = json.loads(connection.makefile("rb").readline())
                    different_keys = [
                        key
                        for key, value in config["environment"].items()
                        if request["environment"].get(key) != value
                    ]
                    if request["cwd"] != os.getcwd():
                        different_keys.append("working directory")
                    with _locked(directory):
                        if different_keys or len(descriptors) != 3:
                            connection.sendall(
                                f"declined: {', '.join(different_keys)}\n".encode()
                            )
                            continue
                        _parent_death_signal(0)
                        (directory / "active").touch()
                        (directory / "socket").unlink()
                        connection.sendall(f"{os.getpid()}\n".encode())
                    sys.stdout.flush()
                    sys.stderr.flush()
                    for target, descriptor in enumerate(descriptors):
                        os.dup2(descriptor, target)
                    for descriptor in descriptors:
                        os.close(descriptor)
                    descriptors = array.array("i")
                    os.environ.clear()
                    os.environ.update(request["environment"])
                    sys.argv = request["argv"]
                    sys.path[0] = str(Path(sys.argv[0]).resolve().parent)

                    def watch_launcher():
                        with contextlib.suppress(OSError):
                            connection.recv(1)
                        os.kill(os.getpid(), signal.SIGKILL)

                    threading.Thread(target=watch_launcher, daemon=True).start()
                    runpy.run_path(sys.argv[0], run_name="__main__")
                    return
                finally:
                    for descriptor in descriptors:
                        os.close(descriptor)


def _activate(directory: Path, argv: list[str]) -> None:
    # The launcher deliberately does not import Ray or any target dependency.
    # If a standby is absent, not ready, or incompatible, execute normal Python.
    with socket.socket(socket.AF_UNIX) as connection:
        try:
            connection.settimeout(1.0)
            connection.connect(str(directory / "socket"))
            descriptors = array.array("i", [0, 1, 2])
            connection.sendmsg(
                [b"!"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, descriptors)]
            )
            request = {
                "argv": argv,
                "environment": dict(os.environ),
                "cwd": os.getcwd(),
            }
            connection.sendall(json.dumps(request).encode() + b"\n")
            response = connection.makefile("rb").readline()
            if response.startswith(b"declined"):
                logging.getLogger("RLinf").warning(
                    "Standby environment mismatch (%s); using cold startup",
                    response.decode().strip(),
                )
            pid = int(response)
        except (OSError, ValueError):
            os.execv(sys.executable, [sys.executable, *argv])
        connection.settimeout(None)

        def forward(signum, _frame):
            # Ray is terminating its worker launcher. A Python SIGTERM handler
            # in the child may be stuck behind an active accelerator operation.
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL if signum == signal.SIGTERM else signum)

        signal.signal(signal.SIGTERM, forward)
        signal.signal(signal.SIGINT, forward)
        # Closing this connection kills the activated child even if the Raylet
        # terminates the launcher with SIGKILL, which cannot run a handler.
        while connection.recv(1):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", type=Path)
    mode.add_argument("--activate", type=Path)
    args, worker_args = parser.parse_known_args()
    if args.serve is not None:
        _serve(args.serve)
    else:
        _activate(args.activate, worker_args)

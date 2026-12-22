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


"""Coordinate LIBERO offscreen context creation across Linux workers."""

import errno
import os
import socket
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing import connection
from multiprocessing.process import BaseProcess

_TIMEOUT = 60.0


def _egl_lock_uuid() -> str | None:
    """Resolve robosuite's rendering device once, before starting any workers."""
    if sys.platform != "linux" or os.environ.get("RLINF_LIBERO_EGL_LOCK") != "1":
        return None
    if os.environ.get("MUJOCO_GL") in ("osmesa", "glx"):
        return None

    from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager

    # For a list, robosuite can select a different device per environment.
    device = os.environ.get(
        "MUJOCO_EGL_DEVICE_ID", os.environ.get("CUDA_VISIBLE_DEVICES", "")
    )
    if not device.isdecimal():
        raise ValueError(
            "RLINF_LIBERO_EGL_LOCK=1 requires a single rendering device. "
            f"Set MUJOCO_EGL_DEVICE_ID to one EGL index (got {device!r})."
        )
    return NvidiaGPUManager.get_egl_device_uuid(int(device))


@contextmanager
def _reserve_gpu(uuid: str, timeout: float = _TIMEOUT) -> Iterator[None]:
    # A Linux abstract socket is shared across users in one network namespace
    # and released by the kernel even when a worker dies in the driver.
    address = f"\0rlinf-libero-egl-{uuid}"
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as reservation:
        while True:
            try:
                reservation.bind(address)
                break
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Could not reserve GPU {uuid} within {timeout:g}s"
                    ) from exc
                time.sleep(min(remaining, 0.01))
        yield


@contextmanager
def _guard_egl_contexts(uuid: str, progress: connection.Connection) -> Iterator[None]:
    """Wrap only robosuite's context factory in the spawned simulator."""
    from robosuite.utils import binding_utils

    # robosuite chooses its backend when it imports the bindings.
    if os.environ.get("MUJOCO_GL") != "egl":
        yield
        return
    original = binding_utils.GLContext

    def create_context(*args, **kwargs):
        # ControlEnv.reset can swallow exceptions. Report failures directly to
        # the parent, including a deadline for a worker stuck in native code.
        try:
            progress.send(("waiting for EGL lock", time.monotonic()))
            with _reserve_gpu(uuid):
                progress.send(("creating EGL context", time.monotonic()))
                result = original(*args, **kwargs)
        except TimeoutError as exc:
            progress.send(TimeoutError(str(exc)))
            raise
        except Exception as exc:
            progress.send(RuntimeError(f"{type(exc).__name__}: {exc}"))
            raise
        progress.send(None)
        return result

    binding_utils.GLContext = create_context
    try:
        yield
    finally:
        binding_utils.GLContext = original


class _EGLWorkerConnection:
    """Keep EGL progress separate from the vector environment's ready replies."""

    def __init__(
        self,
        remote: connection.Connection,
        progress: connection.Connection,
        process: BaseProcess,
        uuid: str,
    ) -> None:
        self._remote = remote
        self._progress = progress
        self._process = process
        self._uuid = uuid
        self.fileno = remote.fileno

    def send(self, command: list) -> None:
        """Send an environment command, preserving any startup error."""
        if self._remote.closed:
            raise BrokenPipeError("LIBERO worker has already stopped")
        try:
            self._remote.send(command)
        except BrokenPipeError:
            # The constructor can fail before the parent sends its first command.
            self.recv()
            raise

    def recv(self) -> object:
        """Wait for a reply, bounding only EGL acquisition and creation."""
        timeout = None
        stage = None
        while True:
            ready = connection.wait([self._remote, self._progress], timeout)
            if not ready:
                error = TimeoutError("timed out")
                break
            if self._progress not in ready:
                return self._remote.recv()
            try:
                update = self._progress.recv()
            except EOFError:
                if stage:
                    error = RuntimeError("worker exited")
                    break
                return self._remote.recv()
            if isinstance(update, (RuntimeError, TimeoutError)):
                error = update
                break
            stage = update
            timeout = (
                None
                if stage is None
                else max(0, stage[1] + _TIMEOUT - time.monotonic())
            )

        action, start = stage
        elapsed = time.monotonic() - start
        # Discard queued retries so close_env cannot mask the original error.
        self._progress.close()
        self._remote.close()
        if self._process.is_alive():
            self._process.kill()
        self._process.join(timeout=1)
        raise type(error)(
            f"LIBERO worker pid={self._process.pid} rank={os.environ.get('RANK', '?')} "
            f"GPU={self._uuid} failed while {action} after {elapsed:.2f}s: {error}"
        )

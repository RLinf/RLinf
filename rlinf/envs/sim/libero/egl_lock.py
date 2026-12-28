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

from __future__ import annotations

import errno
import os
import socket
import sys
import time
from collections import ChainMap
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from rlinf.envs.process import ProcessConfig

if TYPE_CHECKING:
    from libero.libero.envs.env_wrapper import ControlEnv


class _EGLSetupError(RuntimeError):
    """A lock or driver error that LIBERO must not retry during reset."""


def _egl_lock_device(worker_env: Mapping[str, str]) -> tuple[str, str] | None:
    """Return the worker's EGL index and the UUID to reserve for that index."""
    env = ChainMap(worker_env, os.environ)
    if sys.platform != "linux" or env.get("RLINF_LIBERO_EGL_LOCK") != "1":
        return None
    # The pool can select OSMesa on a compute-only host even if the parent uses EGL.
    defaults = ProcessConfig.resolve_software_render_env(
        "opengl", explicit_env=worker_env
    )
    if defaults.get("MUJOCO_GL", env.get("MUJOCO_GL")) in ("osmesa", "glx"):
        return None

    if env.get("CUDA_VISIBLE_DEVICES") != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError(
            "RLINF_LIBERO_EGL_LOCK=1 requires the same CUDA_VISIBLE_DEVICES in "
            "the parent and workers. Remove the process.env_vars override."
        )

    from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager

    # For a list, robosuite can select a different device per environment.
    device = env.get("MUJOCO_EGL_DEVICE_ID", env.get("CUDA_VISIBLE_DEVICES", ""))
    if not device.isdecimal():
        raise ValueError(
            "RLINF_LIBERO_EGL_LOCK=1 requires a single rendering device. "
            f"Set MUJOCO_EGL_DEVICE_ID to one EGL index (got {device!r})."
        )
    return device, NvidiaGPUManager.get_egl_device_uuid(int(device))


@contextmanager
def _reserve_gpu(uuid: str, timeout: float = 60.0) -> Iterator[None]:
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
                if remaining > 0:
                    time.sleep(min(remaining, 0.001))
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Could not reserve GPU {uuid} within {timeout:g}s"
                    ) from exc
        yield


@contextmanager
def _guard_egl_contexts(uuid: str | None) -> Iterator[None]:
    """Guard the actual context factory only in the simulator subprocess."""
    if uuid is None:
        yield
        return

    from robosuite.utils import binding_utils

    original = binding_utils.GLContext

    def create_context(*args: Any, **kwargs: Any) -> Any:
        try:
            with _reserve_gpu(uuid):
                return original(*args, **kwargs)
        except Exception as exc:
            raise _EGLSetupError(
                f"LIBERO worker pid={os.getpid()} rank={os.environ.get('RANK', '?')} "
                f"GPU={uuid} failed during EGL setup: {exc}"
            ) from exc

    binding_utils.GLContext = create_context
    try:
        yield
    finally:
        binding_utils.GLContext = original


def _reset_with_egl_lock(env: ControlEnv, uuid: str, **kwargs: Any) -> Any:
    """Keep LIBERO's randomization retries and observation processing intact."""
    simulator = env.env
    reset = simulator.reset
    instance_reset = "reset" in vars(simulator)
    failure: _EGLSetupError | None = None

    def reset_once(*args: Any, **options: Any) -> Any:
        nonlocal failure
        try:
            return reset(*args, **options)
        except _EGLSetupError as exc:
            # ControlEnv.reset retries every exception in a finally block.
            # End that loop and raise the error before any observation escapes.
            failure = exc
            return {}

    with _guard_egl_contexts(uuid):
        simulator.reset = reset_once
        try:
            obs = env.reset(**kwargs)
        finally:
            if instance_reset:
                simulator.reset = reset
            else:
                del simulator.reset
    if failure is not None:
        raise failure
    return obs

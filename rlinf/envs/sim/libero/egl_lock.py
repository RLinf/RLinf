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
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from rlinf.utils.logging import get_logger


def _egl_lock_uuid(env: Mapping[str, str]) -> str | None:
    """Resolve robosuite's rendering device once, before starting any workers."""
    if sys.platform != "linux" or env.get("RLINF_LIBERO_EGL_LOCK") != "1":
        return None
    if env.get("MUJOCO_GL") in ("osmesa", "glx"):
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
    return NvidiaGPUManager.get_egl_device_uuid(int(device))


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
                if remaining <= 0:
                    raise TimeoutError(
                        f"Could not reserve GPU {uuid} within {timeout:g}s"
                    ) from exc
                time.sleep(min(remaining, 0.001))
        yield


@contextmanager
def _guard_egl_contexts(uuid: str | None) -> Iterator[None]:
    """Guard the actual context factory only in the simulator subprocess."""
    if uuid is None:
        yield
        return

    from robosuite.utils import binding_utils

    original = binding_utils.GLContext
    failure = None

    def create_context(*args: Any, **kwargs: Any) -> Any:
        nonlocal failure
        try:
            with _reserve_gpu(uuid):
                return original(*args, **kwargs)
        except Exception as exc:
            # LIBERO's ControlEnv.reset can retry even after a renderer failure.
            # Keep the first error if a subsequent attempt succeeds.
            if failure is None:
                failure = RuntimeError(
                    f"LIBERO worker pid={os.getpid()} rank={os.environ.get('RANK', '?')} "
                    f"GPU={uuid} failed during EGL setup: {exc}"
                )
                get_logger().error("%s", failure)
            raise

    binding_utils.GLContext = create_context
    try:
        yield
        if failure is not None:
            raise failure
    finally:
        binding_utils.GLContext = original

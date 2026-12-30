# Copyright 2025 The RLinf Authors.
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


from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
import weakref
from contextlib import AbstractContextManager
from typing import BinaryIO, ClassVar

from ..manager import DeviceLockManager
from .worker import Worker


class DeviceLock(AbstractContextManager):
    """The lock (can be used as a context manager like conventional locks) to manage accelerator device resources.

    When multiple workers run on the same accelerators, this lock ensures that only one worker can access the accelerator resources at a time.
    This is useful for preventing contention on device memory and computation resources, especially when multiple workers colocate on the same device.

    This class is the worker-side handle for the device lock, which interacts with a global lock manager to acquire and release locks on behalf of the worker.
    """

    def __init__(self, worker: Worker):
        """Initialize the device lock."""
        self._worker = worker
        self._lock_manager = DeviceLockManager.get_proxy()

    def acquire(self):
        """Lock accelerator devices for the current worker.

        This is useful for resource isolation, e.g., accelerator memory and computation resources, when multiple workers run on the same accelerators.

        Raises:
            RuntimeError: If the worker is not running in a worker context.
        """
        if self._worker is not None:
            self._lock_manager.acquire_devices(
                self._worker.worker_address, self._worker.global_accelerator_ids
            )
        else:
            raise RuntimeError("Cannot lock accelerators when not running in a worker.")

    def release(self):
        """Unlock accelerators for the current worker.

        Raises:
            RuntimeError: If the worker is not running in a worker context.
        """
        if self._worker is not None:
            self._lock_manager.release_devices(
                self._worker.worker_address, self._worker.global_accelerator_ids
            )
        else:
            raise RuntimeError(
                "Cannot unlock accelerators when not running in a worker."
            )

    def __enter__(self):
        """Enter the runtime context related to this object."""
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Exit the runtime context related to this object."""
        self.release()


class PortLock:
    """A node-local lock to manage network port resources.

    On Linux, each acquired port is reserved by binding an abstract-namespace
    ``AF_UNIX`` socket in the worker's own network namespace. Reservations are
    atomic across processes, Ray clusters, and containers sharing a network
    namespace, do not block subsequent ``AF_INET`` binds on the reserved port,
    and are automatically released by the kernel when the worker exits. On
    other POSIX platforms, acquisition falls back to a local ``fcntl.flock``
    lock file.
    """

    ABSTRACT_SOCKET_PREFIX: ClassVar[str] = "rlinf-port-lock-"
    _INSTANCES: ClassVar[weakref.WeakSet[PortLock]] = weakref.WeakSet()
    _FORK_HOOK_LOCK: ClassVar[threading.Lock] = threading.Lock()
    _FORK_HOOK_REGISTERED: ClassVar[bool] = False

    def __init__(self, worker: Worker | None = None):
        """Create a process-local set of port reservations, also usable before Ray activation."""
        del worker
        self._use_abstract_socket = sys.platform == "linux"
        self._lock = threading.Lock()
        self._held_locks: dict[int, socket.socket | BinaryIO] = {}
        self._ensure_fork_hook()
        self._INSTANCES.add(self)

    @classmethod
    def _abstract_socket_address(cls, port: int) -> bytes:
        """Build the Linux abstract-namespace ``AF_UNIX`` address for ``port``."""
        return f"\x00{cls.ABSTRACT_SOCKET_PREFIX}{port}".encode("ascii")

    @classmethod
    def _lock_file_path(cls, port: int) -> str:
        """Build the fallback ``fcntl.flock`` file path for ``port`` on non-Linux POSIX."""
        return os.path.join(
            tempfile.gettempdir(), f"{cls.ABSTRACT_SOCKET_PREFIX}{port}.lock"
        )

    @classmethod
    def _ensure_fork_hook(cls) -> None:
        """Register a one-time post-fork hook so children drop inherited port locks."""
        if cls._FORK_HOOK_REGISTERED:
            return
        with cls._FORK_HOOK_LOCK:
            if not cls._FORK_HOOK_REGISTERED:
                os.register_at_fork(after_in_child=cls._reset_after_fork)
                cls._FORK_HOOK_REGISTERED = True

    @classmethod
    def _reset_after_fork(cls) -> None:
        """Close inherited lock descriptors in a forked child without affecting the parent."""
        cls._FORK_HOOK_LOCK = threading.Lock()
        for inst in list(cls._INSTANCES):
            inst._lock = threading.Lock()
            held = list(inst._held_locks.values())
            inst._held_locks.clear()
            for handle in held:
                try:
                    handle.close()
                except OSError:
                    pass

    def _acquire_os_lock(self, port: int) -> socket.socket | BinaryIO | None:
        """Claim the OS-level mutual-exclusion handle for ``port``."""
        if self._use_abstract_socket:
            lock_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                lock_sock.bind(self._abstract_socket_address(port))
            except OSError:
                lock_sock.close()
                return None
            return lock_sock

        import fcntl

        lock_file = open(self._lock_file_path(port), "a+b")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock_file.close()
            return None
        return lock_file

    def acquire_free_port(self, max_port_num: int | None = None) -> int:
        """Reserve an available TCP port until the lock is released or the process exits."""
        from ..cluster import Cluster

        max_tries = 10000  # Retry up to 10000 times to find a free port
        for _ in range(max_tries):
            port = Cluster.find_free_port(max_port_num)
            success = self.acquire(port)
            if success:
                return port
        raise RuntimeError(f"Failed to acquire a free port after {max_tries} attempts.")

    def acquire(self, port: int) -> bool:
        """Lock a network port for the current worker.

        This is useful for preventing port conflicts when multiple workers run on the same node.

        Args:
            port (int): The network port to lock.

        Returns:
            bool: True if the port is successfully locked, False otherwise.
        """
        # Claim the OS-level port lock first, then verify the TCP port is still
        # unbound so no non-RLinf process owns it.
        lock_handle = self._acquire_os_lock(port)
        if lock_handle is None:
            return False

        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("", port))
        except OSError:
            lock_handle.close()
            return False

        with self._lock:
            self._held_locks[port] = lock_handle
        return True

    def release(self, port: int) -> None:
        """Release a previously acquired port lock (idempotent)."""
        with self._lock:
            handle = self._held_locks.pop(port, None)
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass

    def close(self) -> None:
        """Release all port locks held by this instance (idempotent)."""
        with self._lock:
            held = list(self._held_locks.values())
            self._held_locks.clear()
        for handle in held:
            try:
                handle.close()
            except OSError:
                pass

    def __del__(self) -> None:
        """Release any remaining lock descriptors on garbage collection."""
        self.close()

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

"""Reusable circular staging buffer for frame coalescing and host DMA copies."""

from __future__ import annotations

import ctypes
import sys
import threading
from collections import deque
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    import torch


def _loaded_torch() -> Any | None:
    """Return ``torch`` only when already imported in this process."""
    return sys.modules.get("torch")


def _is_torch_tensor(value: object) -> TypeGuard[torch.Tensor]:
    """Return ``True`` when ``torch`` is already loaded and ``value`` is a Tensor."""
    torch_mod = _loaded_torch()
    return torch_mod is not None and isinstance(value, torch_mod.Tensor)


@dataclass
class _RingSlot:
    start: int
    end: int
    active: bool = True


class RingBufferLease:
    """Borrowed contiguous slice inside a :class:`StagingRingBuffer`.

    The backing region remains reserved until :meth:`release` is called (or the
    context manager exits), preventing concurrent writers from overwriting
    in-flight frame bytes.
    """

    def __init__(
        self,
        ring: StagingRingBuffer | None,
        slot: _RingSlot | None,
        tensor: torch.Tensor | None,
        view: memoryview,
    ) -> None:
        """Create a lease wrapping a contiguous byte slice.

        Args:
            ring: Owning ring buffer, or ``None`` for a zero-length lease.
            slot: Internal reservation slot tracked by ``ring``.
            tensor: Contiguous 1D ``torch.uint8`` tensor over the slice, or
                ``None`` when PyTorch is not installed.
            view: Zero-copy byte ``memoryview`` over the same storage.
        """
        self._ring = ring
        self._slot = slot
        self.tensor = tensor
        self.view = view
        self._released = False

    @property
    def nbytes(self) -> int:
        """Return the byte length of this leased slice."""
        return len(self.view)

    def release(self) -> None:
        """Release this slice back to the ring buffer idempotently."""
        if self._released:
            return
        self._released = True
        if self._ring is not None and self._slot is not None:
            self._ring._release_slot(self._slot)

    def __enter__(self) -> RingBufferLease:
        """Return self when entering a context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Release the slice when leaving a context manager."""
        del exc_type, exc, tb
        self.release()

    def __del__(self) -> None:
        """Release the slice if garbage-collected without explicit release."""
        self.release()


class StagingRingBuffer:
    """Thread-safe circular staging buffer for zero-alloc frame coalescing and DMA.

    Supports concurrent overlapping in-flight leases with out-of-order release.
    When the ring is saturated or a request exceeds capacity, :meth:`try_acquire`
    returns ``None`` immediately rather than blocking so small-message latency
    stays bounded and callers can fall back to one-off allocation or streaming.
    """

    def __init__(
        self,
        capacity_bytes: int = 4 * 1024 * 1024,
        *,
        pinned: bool = False,
    ) -> None:
        """Allocate a reusable contiguous staging ring buffer.

        Args:
            capacity_bytes: Total ring capacity in bytes.
            pinned: Request page-locked pinned host memory when an accelerator
                is available for non-blocking D2H copies.

        Raises:
            ValueError: If ``capacity_bytes`` is not positive.
        """
        if capacity_bytes <= 0:
            raise ValueError(f"Expected capacity_bytes > 0, got {capacity_bytes}.")
        self.capacity_bytes = capacity_bytes
        torch_mod = _loaded_torch()
        self._storage: torch.Tensor | bytearray
        self._tensor_storage: torch.Tensor | None = None
        if torch_mod is not None:
            use_pinned = (
                pinned
                and self._accelerator_available()
                and self._supports_cached_pinned_host_memory()
            )
            if use_pinned:
                try:
                    tensor_storage = torch_mod.empty(
                        capacity_bytes, dtype=torch_mod.uint8, pin_memory=True
                    )
                except Exception:
                    tensor_storage = torch_mod.empty(
                        capacity_bytes, dtype=torch_mod.uint8
                    )
                    use_pinned = False
            else:
                tensor_storage = torch_mod.empty(capacity_bytes, dtype=torch_mod.uint8)
            self._tensor_storage = tensor_storage
            self._storage = tensor_storage
            self.is_pinned = use_pinned
            self._mv = self._tensor_memoryview(tensor_storage, capacity_bytes)
        else:
            byte_storage = bytearray(capacity_bytes)
            self._storage = byte_storage
            self.is_pinned = False
            self._mv = memoryview(byte_storage).cast("B")
        self._lock = threading.Lock()
        self._head = 0
        self._slots: deque[_RingSlot] = deque()
        self._active_count = 0
        self._empty_tensor: torch.Tensor | None = (
            self._tensor_storage[:0] if self._tensor_storage is not None else None
        )
        self._empty_mv = memoryview(b"")

    @staticmethod
    def _tensor_memoryview(tensor: torch.Tensor, nbytes: int) -> memoryview:
        try:
            return tensor.numpy().data.cast("B")
        except Exception:
            buf = (ctypes.c_ubyte * nbytes).from_address(tensor.data_ptr())
            return memoryview(buf).cast("B")

    @staticmethod
    def _accelerator_available() -> bool:
        torch_mod = _loaded_torch()
        if torch_mod is None:
            return False
        accel = getattr(torch_mod, "accelerator", None)
        if accel is not None and callable(getattr(accel, "is_available", None)):
            try:
                return bool(accel.is_available())
            except Exception:
                return False
        return False

    @staticmethod
    def _supports_cached_pinned_host_memory() -> bool:
        try:
            from ..hardware import AcceleratorType, AcceleratorUtil
            from .accel_plane import AccelPlane
        except ImportError:
            return True
        accel_type, _ = AccelPlane.detect_host_ccl()
        if accel_type == AcceleratorType.NO_ACCEL:
            return True
        return AcceleratorUtil.supports_cached_pinned_host_memory(accel_type)

    @property
    def active_leases(self) -> int:
        """Return the number of currently unreleased leases."""
        with self._lock:
            return self._active_count

    def try_acquire(self, size: int) -> RingBufferLease | None:
        """Reserve a contiguous slice of ``size`` bytes without blocking.

        Args:
            size: Required contiguous byte length.

        Returns:
            A :class:`RingBufferLease` if contiguous space is available, or
            ``None`` if ``size`` exceeds capacity or the ring is currently full.

        Raises:
            ValueError: If ``size`` is negative.
        """
        if size < 0:
            raise ValueError(f"Expected size >= 0, got {size}.")
        if size == 0:
            return RingBufferLease(None, None, self._empty_tensor, self._empty_mv)
        if size > self.capacity_bytes:
            return None

        with self._lock:
            if not self._slots:
                start = 0
                end = size
                self._head = end
            else:
                tail = self._slots[0].start
                if self._head == tail:
                    return None
                if self._head > tail:
                    if self._head + size <= self.capacity_bytes:
                        start = self._head
                        end = start + size
                        self._head = end
                    elif size <= tail:
                        start = 0
                        end = size
                        self._head = end
                    else:
                        return None
                else:
                    if self._head + size <= tail:
                        start = self._head
                        end = start + size
                        self._head = end
                    else:
                        return None
            slot = _RingSlot(start=start, end=end, active=True)
            self._slots.append(slot)
            self._active_count += 1

        tensor_slice = (
            self._tensor_storage[start:end]
            if self._tensor_storage is not None
            else None
        )
        return RingBufferLease(
            self,
            slot,
            tensor_slice,
            self._mv[start:end],
        )

    def _release_slot(self, slot: _RingSlot) -> None:
        with self._lock:
            if not slot.active:
                return
            slot.active = False
            self._active_count -= 1
            if self._slots[0] is slot:
                self._slots.popleft()
            while self._slots and not self._slots[0].active:
                self._slots.popleft()
            if not self._slots:
                self._head = 0

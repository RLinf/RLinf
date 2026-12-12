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

"""POSIX shared-memory tensor pool for same-node zero-pickle IPC.

Enables zero-copy tensor exchange between isolated Python virtual environments
or processes on the same host without Ray or ``pickle``. One owner creates and
unlinks the segment; peers attach by name and read tensors directly from the
mapped buffer via :func:`tensor_from_buffer`.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from multiprocessing import resource_tracker, shared_memory
from typing import Any, ClassVar

import torch

from .codec import BinaryFrameCodec


@dataclass(frozen=True)
class SHMTensorRef:
    """Compact wire descriptor pointing to a tensor stored in shared memory.

    Attributes:
        pool_name: POSIX shared memory segment name.
        offset: Aligned byte offset within the segment.
        nbytes: Exact tensor byte length.
        dtype: Stable wire dtype name (from :func:`dtype_to_wire_name`).
        shape: Tensor shape tuple.
    """

    pool_name: str
    offset: int
    nbytes: int
    dtype: str
    shape: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this reference to a plain MessagePack/JSON-safe dict.

        Returns:
            Dictionary representation of this shared-memory tensor reference.
        """
        return {
            "pool_name": self.pool_name,
            "offset": self.offset,
            "nbytes": self.nbytes,
            "dtype": self.dtype,
            "shape": list(self.shape),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SHMTensorRef:
        """Reconstruct an :class:`SHMTensorRef` from a serialized dict.

        Args:
            data: Dictionary produced by :meth:`to_dict`.

        Returns:
            Parsed :class:`SHMTensorRef`.
        """
        return cls(
            pool_name=str(data["pool_name"]),
            offset=int(data["offset"]),
            nbytes=int(data["nbytes"]),
            dtype=str(data["dtype"]),
            shape=tuple(int(dim) for dim in data["shape"]),
        )


class SHMBufferPool:
    """Single-owner POSIX shared-memory allocator for cross-process tensors.

    The creator owns allocation and segment unlinking. Attached peers map the
    same segment to view tensors zero-copy without taking ownership of unlink.
    """

    ALIGNMENT: ClassVar[int] = 64
    _LOCAL_OWNED_SEGMENTS: ClassVar[set[str]] = set()
    _LOCAL_OWNED_LOCK: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def _align_up(cls, size: int) -> int:
        if size <= 0:
            return 0
        return ((size + cls.ALIGNMENT - 1) // cls.ALIGNMENT) * cls.ALIGNMENT

    def __init__(
        self,
        shm: shared_memory.SharedMemory,
        *,
        is_owner: bool,
    ) -> None:
        """Wrap an open ``SharedMemory`` handle.

        Use :meth:`create` or :meth:`attach` rather than calling this directly.

        Args:
            shm: Open ``SharedMemory`` segment.
            is_owner: Whether this instance owns allocation and unlinking.
        """
        self._shm: shared_memory.SharedMemory | None = shm
        self._name = shm.name
        self._size = shm.size
        self._is_owner = is_owner
        self._unlinked = False
        self._free_blocks: list[tuple[int, int]] = [(0, shm.size)] if is_owner else []
        self._allocated: dict[int, int] = {}
        self._lock = threading.Lock()
        if is_owner:
            with self._LOCAL_OWNED_LOCK:
                self._LOCAL_OWNED_SEGMENTS.add(self._name)

    @classmethod
    def create(
        cls,
        size_bytes: int,
        *,
        name: str | None = None,
    ) -> SHMBufferPool:
        """Create a new shared-memory tensor pool owned by this process.

        Args:
            size_bytes: Total pool capacity in bytes (must be > 0).
            name: Optional explicit POSIX shared-memory name.

        Returns:
            Newly created :class:`SHMBufferPool` owner.

        Raises:
            ValueError: If ``size_bytes <= 0``.
        """
        if size_bytes <= 0:
            raise ValueError(f"Expected size_bytes > 0, got {size_bytes}.")
        seg_name = name or f"rlinf_shm_{uuid.uuid4().hex[:16]}"
        shm = shared_memory.SharedMemory(name=seg_name, create=True, size=size_bytes)
        return cls(shm, is_owner=True)

    @classmethod
    def attach(cls, name: str) -> SHMBufferPool:
        """Attach to an existing shared-memory tensor pool by name.

        Unregisters the attached segment from this process's resource tracker
        so the creator remains the single owner responsible for unlinking.

        Args:
            name: Existing POSIX shared-memory segment name.

        Returns:
            Attached peer :class:`SHMBufferPool`.
        """
        shm = shared_memory.SharedMemory(name=name, create=False)
        # Attached peers do not own the segment; unregister in separate
        # processes so Python's resource_tracker does not emit leak warnings.
        with cls._LOCAL_OWNED_LOCK:
            is_local_owner = name in cls._LOCAL_OWNED_SEGMENTS
        if not is_local_owner:
            resource_tracker.unregister(shm._name, "shared_memory")
        return cls(shm, is_owner=False)

    @property
    def name(self) -> str:
        """Return the POSIX shared-memory segment name."""
        return self._name

    @property
    def size(self) -> int:
        """Return the segment size in bytes."""
        return self._size

    def _require_open(self) -> shared_memory.SharedMemory:
        if self._shm is None:
            raise RuntimeError(f"SHMBufferPool {self._name!r} is already closed.")
        return self._shm

    def _alloc(self, aligned_size: int) -> int:
        for idx, (start, length) in enumerate(self._free_blocks):
            if length >= aligned_size:
                if length == aligned_size:
                    self._free_blocks.pop(idx)
                else:
                    self._free_blocks[idx] = (
                        start + aligned_size,
                        length - aligned_size,
                    )
                self._allocated[start] = aligned_size
                return start
        raise MemoryError(
            f"SHMBufferPool {self._name!r} (size={self._size}) has no contiguous "
            f"free block of {aligned_size} bytes."
        )

    def put_view(
        self,
        mv: memoryview,
        *,
        dtype_name: str,
        shape: tuple[int, ...] | list[int],
    ) -> SHMTensorRef:
        """Copy raw tensor bytes from ``mv`` into an aligned shared-memory slot.

        Args:
            mv: Contiguous raw byte view of the tensor data.
            dtype_name: Wire dtype name from :func:`dtype_to_wire_name`.
            shape: Tensor shape.

        Returns:
            :class:`SHMTensorRef` describing the stored tensor.

        Raises:
            RuntimeError: If called on an attached non-owner pool or closed pool.
        """
        if not self._is_owner:
            raise RuntimeError(
                f"Cannot allocate in attached non-owner SHMBufferPool {self._name!r}."
            )
        shm = self._require_open()
        nbytes = len(mv)
        shape_tuple = tuple(int(d) for d in shape)
        if nbytes == 0:
            return SHMTensorRef(
                pool_name=self._name,
                offset=0,
                nbytes=0,
                dtype=dtype_name,
                shape=shape_tuple,
            )
        aligned_size = self._align_up(nbytes)
        with self._lock:
            shm = self._require_open()
            offset = self._alloc(aligned_size)
            try:
                shm.buf[offset : offset + nbytes] = mv
            except BaseException:
                self._free_locked(offset)
                raise
        return SHMTensorRef(
            pool_name=self._name,
            offset=offset,
            nbytes=nbytes,
            dtype=dtype_name,
            shape=shape_tuple,
        )

    def put_tensor(self, tensor: torch.Tensor) -> SHMTensorRef:
        """Copy ``tensor`` into an aligned shared-memory slot and return its ref.

        Args:
            tensor: Tensor to store (moved to CPU contiguous bytes if needed).

        Returns:
            :class:`SHMTensorRef` describing the stored tensor.
        """
        dtype_name = BinaryFrameCodec.dtype_to_wire_name(tensor.dtype)
        owner, mv = BinaryFrameCodec.tensor_to_byte_view(tensor)
        try:
            return self.put_view(mv, dtype_name=dtype_name, shape=tuple(tensor.shape))
        finally:
            del owner

    def get_tensor(self, ref: SHMTensorRef, *, copy: bool = False) -> torch.Tensor:
        """Reconstruct a tensor from ``ref`` directly over the shared segment.

        Args:
            ref: Shared-memory tensor reference from :meth:`put_tensor`.
            copy: If ``True``, return an owned CPU clone so callers can close
                the pool or release ``ref`` while keeping the tensor alive.

        Returns:
            PyTorch tensor with the original dtype and shape.

        Raises:
            ValueError: If ``ref`` belongs to a different pool or exceeds bounds.
        """
        if ref.pool_name != self._name:
            raise ValueError(
                f"SHMTensorRef pool {ref.pool_name!r} does not match "
                f"SHMBufferPool {self._name!r}."
            )
        if ref.offset < 0 or ref.nbytes < 0 or ref.offset + ref.nbytes > self._size:
            raise ValueError(
                f"SHMTensorRef slice [{ref.offset}:{ref.offset + ref.nbytes}] "
                f"out of bounds for pool size {self._size}."
            )
        dtype = BinaryFrameCodec.wire_name_to_dtype(ref.dtype)
        with self._lock:
            shm = self._require_open()
            tensor = BinaryFrameCodec.tensor_from_buffer(
                shm.buf,
                dtype=dtype,
                shape=ref.shape,
                offset=ref.offset,
                nbytes=ref.nbytes,
            )
            return tensor.clone() if copy else tensor

    def copy_into(self, ref: SHMTensorRef, dst: memoryview) -> None:
        """Copy bytes referenced by ``ref`` into ``dst`` under ``_lock``.

        Performing the copy inside ``_lock`` guarantees no exported ``memoryview``
        escapes into caller scope, so concurrent :meth:`close` never encounters
        ``BufferError`` or leaks the underlying mapping.
        """
        if ref.pool_name != self._name:
            raise ValueError(
                f"SHMTensorRef pool {ref.pool_name!r} does not match "
                f"SHMBufferPool {self._name!r}."
            )
        if ref.offset < 0 or ref.nbytes < 0 or ref.offset + ref.nbytes > self._size:
            raise ValueError(
                f"SHMTensorRef slice [{ref.offset}:{ref.offset + ref.nbytes}] "
                f"out of bounds for pool size {self._size}."
            )
        if ref.nbytes == 0:
            return
        with self._lock:
            shm = self._require_open()
            dst[: ref.nbytes] = shm.buf[ref.offset : ref.offset + ref.nbytes]

    def release(self, ref: SHMTensorRef) -> None:
        """Release a previously allocated slot back to the pool and coalesce.

        Args:
            ref: Reference previously returned by :meth:`put_tensor`.

        Raises:
            RuntimeError: If called on an attached non-owner pool.
            ValueError: If ``ref`` belongs to a different pool.
        """
        if not self._is_owner:
            raise RuntimeError(
                f"Cannot release in attached non-owner SHMBufferPool {self._name!r}."
            )
        if ref.pool_name != self._name:
            raise ValueError(
                f"SHMTensorRef pool {ref.pool_name!r} does not match "
                f"SHMBufferPool {self._name!r}."
            )
        if ref.nbytes == 0:
            return
        with self._lock:
            self._require_open()
            self._free_locked(ref.offset)

    def _free_locked(self, offset: int) -> None:
        aligned_size = self._allocated.pop(offset, None)
        if aligned_size is None:
            raise KeyError(
                f"Offset {offset} is not an active allocation in "
                f"SHMBufferPool {self._name!r}."
            )
        self._free_blocks.append((offset, aligned_size))
        self._free_blocks.sort(key=lambda blk: blk[0])
        merged: list[tuple[int, int]] = []
        for start, length in self._free_blocks:
            if merged and merged[-1][0] + merged[-1][1] == start:
                prev_start, prev_len = merged[-1]
                merged[-1] = (prev_start, prev_len + length)
            else:
                merged.append((start, length))
        self._free_blocks = merged

    def close(self) -> None:
        """Close the mapping and unlink the segment if owned (idempotent)."""
        with self._lock:
            if self._shm is None:
                return
            shm = self._shm
            try:
                shm.close()
                self._shm = None
            finally:
                if self._is_owner and not self._unlinked:
                    self._unlinked = True
                    with self._LOCAL_OWNED_LOCK:
                        self._LOCAL_OWNED_SEGMENTS.discard(self._name)
                    try:
                        shm.unlink()
                    except FileNotFoundError:
                        pass

    def __enter__(self) -> SHMBufferPool:
        """Return self when entering a context manager."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close (and unlink if owner) when leaving a context manager."""
        del exc_type, exc, tb
        self.close()

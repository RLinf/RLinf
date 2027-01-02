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

"""POSIX shared-memory buffer pool for same-host cross-process tensor transfer.

One owner creates and unlinks the shared segment; peer processes attach by
name and reconstruct tensors directly over the mapped memory.
"""

from __future__ import annotations

import mmap
import os
import sys
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing import shared_memory
from types import TracebackType
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

if TYPE_CHECKING:
    import torch

try:
    import _posixshmem  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-POSIX platforms
    _posixshmem = None


class _SharedMemoryHandle(Protocol):
    """Minimal mapping interface shared by owned and attached segments."""

    @property
    def name(self) -> str: ...

    @property
    def size(self) -> int: ...

    @property
    def buf(self) -> memoryview | None: ...

    def close(self) -> None: ...

    def unlink(self) -> None: ...


class _UntrackedSharedMemory:
    """POSIX shared-memory attachment that bypasses ``resource_tracker``.

    Used on Python < 3.13 where ``SharedMemory(create=False)`` always registers
    the segment with the process's (potentially shared parent/child)
    ``resource_tracker``, so unregistering from a child would delete the
    creator's sole tracking entry.
    """

    def __init__(self, name: str) -> None:
        if not name:
            raise ValueError("Expected non-empty shared memory segment name.")
        if _posixshmem is None:
            raise RuntimeError("POSIX shared memory (_posixshmem) is unavailable.")
        norm_name = name.lstrip("/")
        assert _posixshmem is not None
        fd = _posixshmem.shm_open(f"/{norm_name}", os.O_RDWR, mode=0o600)
        try:
            size = os.fstat(fd).st_size
            mm = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        self._name = norm_name
        self._size = size
        self._mmap: mmap.mmap | None = mm
        self._buf: memoryview | None = memoryview(mm)

    @property
    def name(self) -> str:
        """Return the segment name without a leading slash."""
        return self._name

    @property
    def size(self) -> int:
        """Return the mapped segment size in bytes."""
        return self._size

    @property
    def buf(self) -> memoryview:
        """Return the active memoryview over the mapped segment."""
        if self._buf is None:
            raise ValueError(f"Shared memory mapping {self._name!r} is closed.")
        return self._buf

    def close(self) -> None:
        """Release the memoryview and close the mmap handle."""
        if self._buf is not None:
            self._buf.release()
            self._buf = None
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None

    def unlink(self) -> None:
        """Reject unlinking from a non-owning attachment."""
        raise RuntimeError(
            f"Attached non-owner shared memory {self._name!r} cannot unlink."
        )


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

    @classmethod
    def align_up(cls, size: int) -> int:
        """Round ``size`` up to the pool's byte alignment boundary."""
        if size <= 0:
            return 0
        return ((size + cls.ALIGNMENT - 1) // cls.ALIGNMENT) * cls.ALIGNMENT

    def __init__(
        self,
        shm: _SharedMemoryHandle,
        *,
        is_owner: bool,
    ) -> None:
        """Wrap an open shared-memory handle.

        Use :meth:`create` or :meth:`attach` rather than calling this directly.

        Args:
            shm: Open shared-memory segment handle.
            is_owner: Whether this instance owns allocation and unlinking.
        """
        self._shm: _SharedMemoryHandle | None = shm
        self._name = shm.name
        self._size = shm.size
        self._is_owner = is_owner
        self._unlinked = False
        self._free_by_start: dict[int, int] = {}
        self._free_ends: dict[int, int] = {}
        self._bucket_mask: int = 0
        self._buckets: dict[int, set[int]] = {}
        if is_owner:
            self._insert_free_locked(0, shm.size)
        self._allocated: dict[int, int] = {}
        self._lock = threading.Lock()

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

        Opens the segment without registering it with ``resource_tracker`` so
        the creator remains the single owner responsible for unlinking, even
        when parent and child processes share one resource tracker.

        Args:
            name: Existing POSIX shared-memory segment name.

        Returns:
            Attached peer :class:`SHMBufferPool`.
        """
        shm: _SharedMemoryHandle
        if sys.version_info >= (3, 13):
            shm = shared_memory.SharedMemory(name=name, create=False, track=False)
        elif _posixshmem is not None:
            shm = _UntrackedSharedMemory(name)
        else:  # pragma: no cover - non-POSIX Python < 3.13
            shm = shared_memory.SharedMemory(name=name, create=False)
        return cls(shm, is_owner=False)

    @property
    def name(self) -> str:
        """Return the POSIX shared-memory segment name."""
        return self._name

    @property
    def size(self) -> int:
        """Return the segment size in bytes."""
        return self._size

    def _require_open(self) -> tuple[_SharedMemoryHandle, memoryview]:
        if self._shm is None or self._shm.buf is None:
            raise RuntimeError(f"SHMBufferPool {self._name!r} is already closed.")
        return self._shm, self._shm.buf

    @staticmethod
    def _size_to_bucket(size: int) -> int:
        """Map a block length to its two-level segregated-fit bucket index.

        Sizes below 4096 bytes map directly by 64-byte unit (bucket 0 holds
        sub-alignment tails < 64 bytes); sizes >= 4096 bytes map into 32
        power-of-two subdivisions starting at bucket 64.
        """
        if size < 4096:
            return size >> 6
        msb = size.bit_length() - 1
        return 64 + ((msb - 12) << 5) + ((size >> (msb - 5)) - 32)

    @staticmethod
    def _min_bucket_for_alloc(aligned_size: int) -> int:
        """Return the smallest bucket index guaranteed to hold blocks >= ``aligned_size``."""
        if aligned_size < 4096:
            return aligned_size >> 6
        msb = aligned_size.bit_length() - 1
        shift = msb - 5
        q = aligned_size >> shift
        sl = (q - 32) + (1 if (q << shift) < aligned_size else 0)
        fl = msb - 12
        if sl == 32:
            fl += 1
            sl = 0
        return 64 + (fl << 5) + sl

    def _insert_free_locked(self, start: int, length: int) -> None:
        self._free_by_start[start] = length
        self._free_ends[start + length] = start
        key = (length >> 6) if length < 4096 else self._size_to_bucket(length)
        self._bucket_mask |= 1 << key
        bucket = self._buckets.get(key)
        if bucket is None:
            self._buckets[key] = {start}
        else:
            bucket.add(start)

    def _remove_free_locked(self, start: int, length: int) -> None:
        del self._free_by_start[start]
        del self._free_ends[start + length]
        key = (length >> 6) if length < 4096 else self._size_to_bucket(length)
        bucket = self._buckets[key]
        bucket.remove(start)
        if not bucket:
            del self._buckets[key]
            self._bucket_mask &= ~(1 << key)

    def _alloc(self, aligned_size: int) -> int:
        min_key = self._min_bucket_for_alloc(aligned_size)
        mask = self._bucket_mask >> min_key
        if not mask:
            raise MemoryError(
                f"SHMBufferPool {self._name!r} (size={self._size}) has no contiguous "
                f"free block of {aligned_size} bytes."
            )
        chosen_key = min_key + (mask & -mask).bit_length() - 1
        bucket = self._buckets[chosen_key]
        start = bucket.pop()
        if not bucket:
            del self._buckets[chosen_key]
            self._bucket_mask &= ~(1 << chosen_key)
        length = self._free_by_start.pop(start)
        del self._free_ends[start + length]
        if length > aligned_size:
            self._insert_free_locked(start + aligned_size, length - aligned_size)
        self._allocated[start] = aligned_size
        return start

    def alloc_slot(self, nbytes: int) -> SHMTensorRef:
        """Reserve an aligned ``nbytes`` slot in this owner pool for repeated writes."""
        if not self._is_owner:
            raise RuntimeError(
                f"Cannot allocate in attached non-owner SHMBufferPool {self._name!r}."
            )
        if nbytes <= 0:
            raise ValueError(f"Expected positive SHM slot size, got {nbytes}.")
        aligned_size = self.align_up(nbytes)
        with self._lock:
            self._require_open()
            offset = self._alloc(aligned_size)
        return SHMTensorRef(
            pool_name=self._name,
            offset=offset,
            nbytes=nbytes,
            dtype="u8",
            shape=(nbytes,),
        )

    def write_slot(self, slot: SHMTensorRef, mv: memoryview) -> None:
        """Overwrite bytes ``[0 : len(mv)]`` inside an owned ``slot`` under ``_lock``."""
        if not self._is_owner:
            raise RuntimeError(
                f"Cannot write to attached non-owner SHMBufferPool {self._name!r}."
            )
        if slot.pool_name != self._name:
            raise ValueError(
                f"SHMTensorRef pool {slot.pool_name!r} does not match "
                f"SHMBufferPool {self._name!r}."
            )
        nbytes = len(mv)
        if nbytes > slot.nbytes or slot.offset < 0 or slot.offset + nbytes > self._size:
            raise ValueError(
                f"SHM write of {nbytes} bytes exceeds slot "
                f"[{slot.offset}:{slot.offset + slot.nbytes}] in pool size {self._size}."
            )
        if nbytes == 0:
            return
        with self._lock:
            _, buf = self._require_open()
            buf[slot.offset : slot.offset + nbytes] = mv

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
        """
        return self.put_chunks(
            (mv,),
            total_bytes=len(mv),
            dtype_name=dtype_name,
            shape=shape,
        )

    def put_chunks(
        self,
        chunks: Sequence[bytes | bytearray | memoryview],
        *,
        total_bytes: int,
        dtype_name: str = "u8",
        shape: tuple[int, ...] | list[int] | None = None,
    ) -> SHMTensorRef:
        """Scatter-copy ``chunks`` sequentially into one aligned shared-memory slot.

        Args:
            chunks: Ordered byte-like buffers whose byte lengths sum to
                ``total_bytes``.
            total_bytes: Exact total byte length across ``chunks``.
            dtype_name: Wire dtype name stored on the returned reference.
            shape: Optional logical shape; defaults to ``(total_bytes,)``.

        Returns:
            :class:`SHMTensorRef` describing the stored slice.

        Raises:
            RuntimeError: If called on an attached non-owner pool or closed pool.
            ValueError: If ``total_bytes`` is negative or disagrees with ``chunks``.
        """
        if not self._is_owner:
            raise RuntimeError(
                f"Cannot allocate in attached non-owner SHMBufferPool {self._name!r}."
            )
        if total_bytes < 0:
            raise ValueError(f"Expected total_bytes >= 0, got {total_bytes}.")
        self._require_open()
        shape_tuple = (
            tuple(int(d) for d in shape) if shape is not None else (total_bytes,)
        )

        def _chunk_byte_view(chunk: bytes | bytearray | memoryview) -> tuple[Any, bool]:
            if isinstance(chunk, (bytes, bytearray)):
                return chunk, False
            if (
                isinstance(chunk, memoryview)
                and chunk.ndim == 1
                and chunk.format == "B"
                and chunk.c_contiguous
            ):
                return chunk, False
            from .codec import BinaryFrameCodec

            return BinaryFrameCodec.as_byte_view(chunk)

        if total_bytes == 0:
            for chunk in chunks:
                view, owned = _chunk_byte_view(chunk)
                try:
                    if len(view) != 0:
                        raise ValueError(
                            "Non-empty chunks provided to SHMBufferPool.put_chunks with total_bytes=0."
                        )
                finally:
                    if owned:
                        view.release()
            return SHMTensorRef(
                pool_name=self._name,
                offset=0,
                nbytes=0,
                dtype=dtype_name,
                shape=shape_tuple,
            )
        aligned_size = self.align_up(total_bytes)
        with self._lock:
            _, buf = self._require_open()
            offset = self._alloc(aligned_size)
            try:
                pos = offset
                end = offset + total_bytes
                for chunk in chunks:
                    view, owned = _chunk_byte_view(chunk)
                    try:
                        cn = len(view)
                        if cn == 0:
                            continue
                        if pos + cn > end:
                            raise ValueError(
                                f"SHMBufferPool.put_chunks chunk bytes exceed total_bytes={total_bytes}."
                            )
                        buf[pos : pos + cn] = view
                        pos += cn
                    finally:
                        if owned:
                            view.release()
                if pos != end:
                    raise ValueError(
                        f"SHMBufferPool.put_chunks received {pos - offset} bytes, "
                        f"expected total_bytes={total_bytes}."
                    )
            except BaseException:
                self._free_locked(offset)
                raise
        return SHMTensorRef(
            pool_name=self._name,
            offset=offset,
            nbytes=total_bytes,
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
        from .codec import BinaryFrameCodec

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
        from .codec import BinaryFrameCodec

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
            _, buf = self._require_open()
            tensor = BinaryFrameCodec.tensor_from_buffer(
                buf,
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
            _, buf = self._require_open()
            dst[: ref.nbytes] = buf[ref.offset : ref.offset + ref.nbytes]

    def read_with(
        self,
        ref: SHMTensorRef,
        reader: Callable[[memoryview], Any],
    ) -> Any:
        """Invoke ``reader`` on a read-only ``memoryview`` over ``ref`` under ``_lock``.

        The temporary view is released before ``_lock`` exits so concurrent
        :meth:`close` never observes an exported pointer or raises ``BufferError``.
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
            return reader(memoryview(b""))
        with self._lock:
            _, buf = self._require_open()
            view = buf[ref.offset : ref.offset + ref.nbytes].toreadonly()
            try:
                return reader(view)
            finally:
                view.release()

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
        start = offset
        length = aligned_size
        left_start = self._free_ends.get(start)
        if left_start is not None:
            left_len = self._free_by_start[left_start]
            self._remove_free_locked(left_start, left_len)
            start = left_start
            length += left_len
        right_len = self._free_by_start.get(start + length)
        if right_len is not None:
            self._remove_free_locked(start + length, right_len)
            length += right_len
        self._insert_free_locked(start, length)

    @staticmethod
    def unlink_name(name: str) -> None:
        """Unlink a POSIX shared-memory segment by name (idempotent).

        Used by parent supervisors to reap an orphaned segment owned by a
        child process that exited abnormally (e.g. ``SIGKILL``).

        Args:
            name: POSIX shared-memory segment name.
        """
        norm = name.lstrip("/")
        if not norm:
            return
        if _posixshmem is not None:
            try:
                _posixshmem.shm_unlink(f"/{norm}")
            except FileNotFoundError:
                return
            # Spawned children share the parent's multiprocessing resource_tracker;
            # unregister only after a live segment was actually reaped and only
            # when the tracker is already active in this process.
            try:
                from multiprocessing import resource_tracker

                tracker = getattr(resource_tracker, "_resource_tracker", None)
                if tracker is not None and getattr(tracker, "_fd", None) is not None:
                    resource_tracker.unregister(f"/{norm}", "shared_memory")
            except Exception:
                pass
            return
        try:
            shm = shared_memory.SharedMemory(name=norm, create=False)
        except FileNotFoundError:
            return
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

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
                    try:
                        shm.unlink()
                    except FileNotFoundError:
                        pass

    def __enter__(self) -> SHMBufferPool:
        """Return self when entering a context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close (and unlink if owner) when leaving a context manager."""
        del exc_type, exc, tb
        self.close()

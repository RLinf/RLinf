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

"""Bounded reusable pinned-memory activation CPU offloading for FSDP training."""

import math
import os
import threading
import weakref
from collections import deque
from contextlib import nullcontext
from typing import Any, Callable, ContextManager, Optional

import torch

from rlinf.scheduler import Worker

__all__ = [
    "PinnedActivationPool",
    "activation_cpu_offload_context",
]


def _has_accelerator() -> bool:
    """Whether an accelerator platform is attached and available."""
    return Worker.torch_platform is not None and bool(
        Worker.torch_platform.is_available()
    )


def _detect_host_ram_bytes() -> Optional[int]:
    """Return total physical host RAM in bytes, or None if unavailable."""
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return int(page_size) * int(phys_pages)
    except (AttributeError, OSError, ValueError):
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return None


class _PinnedSlab:
    """One fixed-size pinned CPU byte slab sub-allocated via bump pointer."""

    __slots__ = (
        "storage",
        "capacity",
        "offset",
        "active_leases",
        "stream_read_events",
        "pending_events",
    )

    def __init__(self, storage: torch.Tensor):
        self.storage = storage
        self.capacity = int(storage.numel())
        self.offset = 0
        self.active_leases = 0
        self.stream_read_events: dict[Any, Any] = {}
        self.pending_events: list[Any] = []

    def mark_device_read(self, device: torch.device) -> bool:
        if device.type == "cpu":
            return False
        if not _has_accelerator():
            return False
        stream = Worker.torch_platform.current_stream(device)
        event = self.stream_read_events.get(stream)
        if event is None:
            event = Worker.torch_platform.Event()
            self.stream_read_events[stream] = event
        event.record(stream)
        return True

    def mark_event(self, event: Optional[Any]) -> None:
        if event is None:
            return
        self.pending_events.append(event)

    def wait_ready(self) -> None:
        if self.stream_read_events:
            for event in self.stream_read_events.values():
                event.synchronize()
            self.stream_read_events.clear()
        if self.pending_events:
            for event in self.pending_events:
                event.synchronize()
            self.pending_events.clear()


class _PinnedActivationHandle:
    """Autograd saved-tensor handle backed by a slice of a reusable pinned slab."""

    __slots__ = (
        "__weakref__",
        "_pool",
        "_slab",
        "cpu_view",
        "device",
        "_pack_stream",
        "_pack_event",
        "_unpacked",
        "_released",
    )

    def __init__(
        self,
        pool: "PinnedActivationPool",
        slab: _PinnedSlab,
        cpu_view: torch.Tensor,
        device: torch.device,
        pack_stream: Optional[Any] = None,
        pack_event: Optional[Any] = None,
    ):
        self._released = True
        self._pool: Optional[PinnedActivationPool] = pool
        self._slab: Optional[_PinnedSlab] = slab
        self.cpu_view: Optional[torch.Tensor] = cpu_view
        self.device = device
        self._pack_stream = pack_stream
        self._pack_event = pack_event
        self._unpacked = False
        self._released = False

    def unpack(self) -> torch.Tensor:
        assert (
            self.cpu_view is not None
            and self._slab is not None
            and self._pool is not None
        )
        if (
            self._pack_event is not None
            and self.device.type != "cpu"
            and _has_accelerator()
        ):
            cur_stream = Worker.torch_platform.current_stream(self.device)
            if cur_stream != self._pack_stream:
                cur_stream.wait_event(self._pack_event)
        out = self.cpu_view.to(self.device, non_blocking=True)
        if self._pool.mark_slab_device_read(self._slab, self.device):
            self._unpacked = True
        return out

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        pool = self._pool
        slab = self._slab
        pack_event = None if self._unpacked else self._pack_event
        self._pool = None
        self._slab = None
        self.cpu_view = None
        self._pack_stream = None
        self._pack_event = None
        if pool is not None and slab is not None:
            # Guard slab reuse if the autograd graph is freed without unpack()
            # while the async D2H copy from _pack() is still in flight.
            pool.release_slab_lease(slab, event=pack_event)

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


class PinnedActivationPool:
    """Bounded reusable pinned-memory slab pool for activation CPU offloading.

    PyTorch's built-in ``CachingHostAllocator`` caches pinned blocks by size and
    never returns them to the OS. Under variable-length sequence training, every
    distinct sequence length produces unique tensor byte sizes, causing pinned
    host RSS to grow without bound. This pool allocates a bounded number of
    fixed-size pinned ``uint8`` slabs, sub-allocates aligned views from them,
    and recycles each slab once all autograd handles referencing it are freed.
    Requests that exceed ``slab_bytes`` or ``max_pool_bytes`` return ``None`` so
    callers fall back transparently to pageable CPU memory.

    Long-lived training workers should own a persistent ``PinnedActivationPool``
    instance and pass it to :func:`activation_cpu_offload_context` so slabs are
    reused across micro-batches and freed when the worker is torn down.
    """

    SLAB_ALIGNMENT = 256
    DEFAULT_POOL_CAP_BYTES = 128 * (1024**3)
    # 4 GiB max slab accommodates single-layer SwiGLU MLP activations on >62K-token
    # 27B multimodal trajectories (~2.2-2.7 GiB) without synchronous pageable fallback;
    # smaller pools (<=32 GiB) still pick max_pool_bytes // 16 <= 2 GiB.
    DEFAULT_SLAB_MAX_BYTES = 4 * (1024**3)
    DEFAULT_SLAB_MIN_BYTES = 64 * (1024**2)

    @classmethod
    def default_pool_max_bytes(cls) -> int:
        """Compute a safe per-process pinned pool cap from host RAM and local ranks."""
        total_ram = _detect_host_ram_bytes()
        if total_ram is None or total_ram <= 0:
            return 16 * (1024**3)
        local_world_size = 1
        env_local = os.environ.get("NODE_LOCAL_WORLD_SIZE") or os.environ.get(
            "LOCAL_WORLD_SIZE"
        )
        if env_local and env_local.isdigit() and int(env_local) > 0:
            local_world_size = int(env_local)
        per_rank_share = int((total_ram * 0.35) // local_world_size)
        # Keep at least 256 MiB when host has enough RAM, never exceeding 128 GiB/rank.
        return max(
            min(per_rank_share, cls.DEFAULT_POOL_CAP_BYTES),
            min(total_ram // 4, 256 * (1024**2)),
        )

    @classmethod
    def default_slab_bytes(cls, max_pool_bytes: int) -> int:
        """Choose a fixed slab size that packs variable-length layers cleanly."""
        if max_pool_bytes <= 0:
            return 0
        if max_pool_bytes <= cls.DEFAULT_SLAB_MIN_BYTES:
            return max_pool_bytes & ~(cls.SLAB_ALIGNMENT - 1)
        target = min(
            cls.DEFAULT_SLAB_MAX_BYTES,
            max(cls.DEFAULT_SLAB_MIN_BYTES, max_pool_bytes // 16),
        )
        # Round down to 64 MiB multiple so max_pool_bytes divides cleanly into slabs.
        slab = (target // cls.DEFAULT_SLAB_MIN_BYTES) * cls.DEFAULT_SLAB_MIN_BYTES
        return min(slab, max_pool_bytes)

    @classmethod
    def resolve_slab_bytes(
        cls, max_pool_bytes: int, slab_bytes: Optional[int] = None
    ) -> int:
        """Align and clamp ``slab_bytes`` consistently with pool allocation."""
        resolved_max = max(int(max_pool_bytes), 0)
        if resolved_max == 0:
            return 0
        if slab_bytes is None:
            return cls.default_slab_bytes(resolved_max)
        return min(max(int(slab_bytes), 0), resolved_max) & ~(cls.SLAB_ALIGNMENT - 1)

    def __init__(
        self,
        max_pool_bytes: Optional[int] = None,
        slab_bytes: Optional[int] = None,
        *,
        slab_allocator: Optional[Callable[[int], torch.Tensor]] = None,
    ):
        self.max_pool_bytes = (
            self.default_pool_max_bytes()
            if max_pool_bytes is None
            else max(int(max_pool_bytes), 0)
        )
        self.slab_bytes = self.resolve_slab_bytes(self.max_pool_bytes, slab_bytes)
        self._slab_allocator = slab_allocator or self._default_slab_allocator
        # RLock avoids self-deadlock if cyclic GC finalizes a handle on the same
        # thread while try_allocate() or mark_slab_device_read() holds the lock.
        self._lock = threading.RLock()
        self._free_slabs: deque[_PinnedSlab] = deque()
        self._current_slab: Optional[_PinnedSlab] = None
        self._allocated_slabs = 0
        self.alloc_hits = 0
        self.alloc_fallbacks = 0
        self.slab_reuses = 0

    @staticmethod
    def _default_slab_allocator(num_bytes: int) -> torch.Tensor:
        return torch.empty(
            num_bytes,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )

    @property
    def allocated_slabs(self) -> int:
        with self._lock:
            return self._allocated_slabs

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return self._allocated_slabs * self.slab_bytes

    @property
    def free_slab_count(self) -> int:
        with self._lock:
            return len(self._free_slabs)

    def try_allocate(
        self, shape: torch.Size, dtype: torch.dtype
    ) -> Optional[tuple[_PinnedSlab, torch.Tensor]]:
        numel = math.prod(shape)
        nbytes = int(numel) * int(torch.empty((), dtype=dtype).element_size())
        aligned = (nbytes + self.SLAB_ALIGNMENT - 1) & ~(self.SLAB_ALIGNMENT - 1)
        if (
            nbytes <= 0
            or self.slab_bytes <= 0
            or aligned > self.slab_bytes
            or self.max_pool_bytes < self.slab_bytes
        ):
            with self._lock:
                self.alloc_fallbacks += 1
            return None

        with self._lock:
            slab = self._current_slab
            if slab is not None and slab.offset + aligned <= slab.capacity:
                if slab.offset == 0:
                    slab.wait_ready()
            else:
                if slab is not None and slab.active_leases == 0:
                    slab.offset = 0
                    self._free_slabs.append(slab)
                self._current_slab = None

                if self._free_slabs:
                    slab = self._free_slabs.popleft()
                    slab.offset = 0
                    self._current_slab = slab
                    slab.wait_ready()
                    self.slab_reuses += 1
                elif (
                    self._allocated_slabs + 1
                ) * self.slab_bytes <= self.max_pool_bytes:
                    try:
                        storage = self._slab_allocator(self.slab_bytes)
                    except RuntimeError:
                        self.alloc_fallbacks += 1
                        return None
                    slab = _PinnedSlab(storage)
                    self._allocated_slabs += 1
                    self._current_slab = slab
                else:
                    self.alloc_fallbacks += 1
                    return None

            start = slab.offset
            slab.offset = start + aligned
            slab.active_leases += 1
            self.alloc_hits += 1

        cpu_view = slab.storage[start : start + nbytes].view(dtype).view(shape)
        return slab, cpu_view

    def mark_slab_device_read(self, slab: _PinnedSlab, device: torch.device) -> bool:
        with self._lock:
            return slab.mark_device_read(device)

    def release_slab_lease(
        self, slab: _PinnedSlab, *, event: Optional[Any] = None
    ) -> None:
        with self._lock:
            if event is not None:
                slab.mark_event(event)
            slab.active_leases -= 1
            if slab.active_leases == 0:
                slab.offset = 0
                if slab is not self._current_slab:
                    self._free_slabs.append(slab)

    def clear(self) -> None:
        """Synchronize and drop all currently idle slabs."""
        to_drop: list[_PinnedSlab] = []
        with self._lock:
            to_drop.extend(self._free_slabs)
            self._free_slabs.clear()
            if self._current_slab is not None and self._current_slab.active_leases == 0:
                to_drop.append(self._current_slab)
                self._current_slab = None
            self._allocated_slabs = max(self._allocated_slabs - len(to_drop), 0)
        for slab in to_drop:
            slab.wait_ready()


class _ActivationOffloadContext:
    """Re-entrant context manager wrapping saved_tensors_hooks with dedup cleanup."""

    def __init__(
        self,
        hooks: ContextManager,
        dedup_cache: dict[Any, Any],
        dedup_lock: threading.RLock,
    ):
        self._hooks = hooks
        self._dedup_cache = dedup_cache
        self._dedup_lock = dedup_lock
        self._depth = 0

    def __enter__(self) -> None:
        self._hooks.__enter__()
        with self._dedup_lock:
            self._depth += 1

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            return self._hooks.__exit__(exc_type, exc_val, exc_tb)
        finally:
            with self._dedup_lock:
                self._depth = max(self._depth - 1, 0)
                if self._depth == 0:
                    self._dedup_cache.clear()


def activation_cpu_offload_context(
    enabled: bool = True,
    *,
    pin_memory: bool = True,
    min_bytes: int = 1024 * 1024,
    gpu_memory_threshold_bytes: int = 0,
    pinned_pool_max_bytes: Optional[int] = None,
    pinned_slab_bytes: Optional[int] = None,
    pinned_pool: Optional[PinnedActivationPool] = None,
) -> ContextManager:
    """Offload large autograd saved activations to host memory during forward.

    Non-plain ``torch.Tensor`` subclasses (including ``Parameter`` and
    ``DTensor``) and their views (such as ``nn.Linear`` ``weight.t()``),
    non-strided/nested/quantized/empty/expanded views, non-accelerator tensors,
    and tensors smaller than ``min_bytes`` stay on device. Shared inputs saved
    multiple times within the same context (e.g., Q/K/V or SwiGLU projections)
    are deduplicated via weak references cleared on exit so each unique live
    tensor is copied to host memory once. Under FSDP/FSDP2, wrapping
    gradient-checkpointed blocks is recommended so unsharded parameter tensors
    outside checkpoints are not offloaded.

    When ``gpu_memory_threshold_bytes > 0``, activations remain on the
    accelerator until current device allocation exceeds the threshold,
    splitting long-context checkpointed layers across GPU VRAM and host RAM.

    When ``pin_memory=True``, host buffers are sub-allocated from a bounded
    :class:`PinnedActivationPool`. Long-lived training loops should pass a
    caller-owned persistent ``pinned_pool`` instance for cross-step slab reuse
    (do not also pass ``pinned_pool_max_bytes`` or ``pinned_slab_bytes``); when
    ``pinned_pool`` is ``None``, a context-scoped pool is created. When
    ``pin_memory=False``, pageable CPU buffers are always used even if
    ``pinned_pool`` is supplied.
    """
    if not enabled:
        return nullcontext()

    if not pin_memory:
        pool = None
    elif pinned_pool is not None:
        if pinned_pool_max_bytes is not None or pinned_slab_bytes is not None:
            raise ValueError(
                "pinned_pool_max_bytes and pinned_slab_bytes cannot be set when "
                "pinned_pool is provided "
                f"(got pinned_pool_max_bytes={pinned_pool_max_bytes}, "
                f"pinned_slab_bytes={pinned_slab_bytes})."
            )
        pool = pinned_pool
    else:
        pool = PinnedActivationPool(
            max_pool_bytes=pinned_pool_max_bytes,
            slab_bytes=pinned_slab_bytes,
        )

    dedup_lock = threading.RLock()
    dedup_seq = [0]
    # Maps tensor identity key -> (seq, weakref(tensor), weakref(target), is_pinned).
    dedup_cache: dict[Any, tuple[int, weakref.ref, weakref.ref, bool]] = {}

    def _cache_packed(
        key: Any,
        tensor: torch.Tensor,
        target: Any,
        *,
        is_pinned: bool,
    ) -> None:
        with dedup_lock:
            dedup_seq[0] += 1
            seq = dedup_seq[0]

        def _evict(_ref: Any) -> None:
            with dedup_lock:
                cur = dedup_cache.get(key)
                if cur is not None and cur[0] == seq:
                    dedup_cache.pop(key, None)

        entry = (
            seq,
            weakref.ref(tensor, _evict),
            weakref.ref(target, _evict),
            is_pinned,
        )
        with dedup_lock:
            cur = dedup_cache.get(key)
            if cur is None or cur[0] < seq:
                dedup_cache[key] = entry

    def _pack(tensor: torch.Tensor):
        if (
            type(tensor) is not torch.Tensor
            or tensor.layout != torch.strided
            or tensor.is_nested
            or tensor.is_quantized
            or (tensor._base is not None and type(tensor._base) is not torch.Tensor)
            or Worker.torch_platform is None
            or Worker.torch_device_type is None
            or tensor.device.type != Worker.torch_device_type
        ):
            return False, tensor
        nbytes = tensor.numel() * tensor.element_size()
        if (
            nbytes == 0
            or nbytes < min_bytes
            or any(
                size > 1 and stride == 0
                for size, stride in zip(tensor.shape, tensor.stride())
            )
            or tensor.untyped_storage().nbytes() < nbytes
        ):
            return False, tensor
        dedup_key = (
            tensor.device,
            tensor.data_ptr(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor._version,
            tensor.is_conj(),
            tensor.is_neg(),
        )
        with dedup_lock:
            cached = dedup_cache.get(dedup_key)
        if cached is not None:
            _, ref_tensor, ref_target, is_pinned = cached
            if ref_tensor() is not None:
                target = ref_target()
                if target is not None:
                    if is_pinned:
                        if not target._released:
                            return True, target
                    else:
                        return True, (tensor.device, target)
        if (
            gpu_memory_threshold_bytes > 0
            and Worker.torch_platform.memory_allocated(tensor.device)
            < gpu_memory_threshold_bytes
        ):
            return False, tensor
        if pool is not None:
            allocated = pool.try_allocate(tensor.shape, tensor.dtype)
            if allocated is not None:
                slab, cpu_view = allocated
                pack_stream = None
                pack_event = None
                async_copy_started = False
                pack_event_recorded = False
                try:
                    if _has_accelerator():
                        pack_stream = Worker.torch_platform.current_stream(
                            tensor.device
                        )
                        pack_event = Worker.torch_platform.Event()
                        tensor.record_stream(pack_stream)
                        async_copy_started = True
                        cpu_view.copy_(tensor, non_blocking=True)
                        pack_event.record(pack_stream)
                        pack_event_recorded = True
                    else:
                        cpu_view.copy_(tensor, non_blocking=False)
                    handle = _PinnedActivationHandle(
                        pool=pool,
                        slab=slab,
                        cpu_view=cpu_view,
                        device=tensor.device,
                        pack_stream=pack_stream,
                        pack_event=pack_event,
                    )
                except BaseException:
                    if (
                        async_copy_started
                        and not pack_event_recorded
                        and pack_stream is not None
                    ):
                        pack_stream.synchronize()
                        pool.release_slab_lease(slab, event=None)
                    else:
                        pool.release_slab_lease(
                            slab, event=pack_event if pack_event_recorded else None
                        )
                    raise
                _cache_packed(dedup_key, tensor, handle, is_pinned=True)
                return True, handle
        cpu_buf = torch.empty(
            tensor.shape,
            dtype=tensor.dtype,
            device="cpu",
            pin_memory=False,
        )
        cpu_buf.copy_(tensor, non_blocking=False)
        _cache_packed(dedup_key, tensor, cpu_buf, is_pinned=False)
        return True, (tensor.device, cpu_buf)

    def _unpack(packed):
        is_offloaded, payload = packed
        if not is_offloaded:
            return payload
        if isinstance(payload, _PinnedActivationHandle):
            return payload.unpack()
        device, cpu_buf = payload
        return cpu_buf.to(device, non_blocking=False)

    return _ActivationOffloadContext(
        torch.autograd.graph.saved_tensors_hooks(_pack, _unpack),
        dedup_cache,
        dedup_lock,
    )

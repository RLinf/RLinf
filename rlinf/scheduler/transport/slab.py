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

"""Flat-slab tensor coalescing and persistent raw device-IPC slab ownership."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Iterator, Sequence
from typing import Any, ClassVar, Optional

import torch

from ..hardware import DeviceIpcRuntime


class SlabCodec:
    """Stateless planner, packer, and unpacker for 16-byte-aligned flat tensor slabs."""

    ALIGN: ClassVar[int] = 16
    ACCEL_COALESCE_BYTES: ClassVar[int] = 64 * 1024 * 1024
    SHM_CHUNK_BYTES: ClassVar[int] = 16 * 1024 * 1024
    DEVICE_IPC_SLAB_BYTES: ClassVar[int] = 32 * 1024 * 1024
    PIPELINE_DEPTH: ClassVar[int] = 2

    @staticmethod
    def as_contiguous_u8(tensor: torch.Tensor) -> torch.Tensor:
        """Return a flat contiguous ``uint8`` view of ``tensor``'s raw bytes."""
        base = tensor.detach().resolve_conj().resolve_neg()
        contig = base if base.is_contiguous() else base.contiguous()
        return contig.reshape(-1).view(torch.uint8)

    @classmethod
    def plan_chunks(
        cls,
        specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
        max_chunk_bytes: int,
    ) -> list[tuple[str, Any, int]]:
        """Pack tensor specs into direct transfers and 16-byte-aligned slabs.

        Zero-byte tensors are omitted (reconstructed locally on receiver). Any
        oversized tensor (``nbytes > max_chunk_bytes``) or lone packable tensor
        emits ``("direct", idx, nbytes)`` to preserve zero-copy single-tensor
        paths; two or more packable tensors emit
        ``("slab", [(idx, off, nbytes), ...], total)``.
        """
        align = cls.ALIGN
        chunks: list[tuple[str, Any, int]] = []
        slab_entries: list[tuple[int, int, int]] = []
        slab_offset = 0

        def _flush_slab() -> None:
            nonlocal slab_entries, slab_offset
            if not slab_entries:
                return
            if len(slab_entries) == 1:
                idx, _, nbytes = slab_entries[0]
                chunks.append(("direct", idx, nbytes))
            else:
                chunks.append(("slab", slab_entries, slab_offset))
            slab_entries = []
            slab_offset = 0

        for idx, (shape, dtype) in enumerate(specs):
            nbytes = math.prod(shape) * dtype.itemsize
            if nbytes == 0:
                continue
            if nbytes > max_chunk_bytes:
                chunks.append(("direct", idx, nbytes))
                continue
            aligned_off = (slab_offset + align - 1) & ~(align - 1)
            if slab_entries and aligned_off + nbytes > max_chunk_bytes:
                _flush_slab()
                aligned_off = 0
            slab_entries.append((idx, aligned_off, nbytes))
            slab_offset = aligned_off + nbytes

        _flush_slab()
        return chunks

    @classmethod
    def plan_byte_stream(
        cls,
        specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
        chunk_bytes: int,
    ) -> list[tuple[int, list[tuple[int, int, int, int]]]]:
        """Slice and pack tensor specs into fixed-cap byte chunks.

        Each returned item is ``(chunk_nbytes, ops)`` where every op is
        ``(tensor_idx, tensor_byte_off, chunk_byte_off, copy_nbytes)``. Tensors
        larger than ``chunk_bytes`` span consecutive chunks; small tensors pack
        into the same chunk with 16-byte aligned offsets.
        """
        align = cls.ALIGN
        chunks: list[tuple[int, list[tuple[int, int, int, int]]]] = []
        ops: list[tuple[int, int, int, int]] = []
        chunk_off = 0

        for idx, (shape, dtype) in enumerate(specs):
            nbytes = math.prod(shape) * dtype.itemsize
            if nbytes == 0:
                continue
            t_off = 0
            while t_off < nbytes:
                if chunk_off > 0:
                    aligned_off = (chunk_off + align - 1) & ~(align - 1)
                    if aligned_off >= chunk_bytes:
                        chunks.append((chunk_off, ops))
                        ops = []
                        chunk_off = 0
                    else:
                        chunk_off = aligned_off
                take = min(nbytes - t_off, chunk_bytes - chunk_off)
                ops.append((idx, t_off, chunk_off, take))
                t_off += take
                chunk_off += take
                if chunk_off >= chunk_bytes:
                    chunks.append((chunk_off, ops))
                    ops = []
                    chunk_off = 0

        if ops:
            chunks.append((chunk_off, ops))
        return chunks

    @staticmethod
    def pack_slices(
        ops: Sequence[tuple[int, int, int, int]],
        u8_tensors: Sequence[Optional[torch.Tensor]],
        device: torch.device,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pack byte-slice ``ops`` into one flat uint8 slab via a single ``torch.cat``."""
        parts: list[torch.Tensor] = []
        pad_cache: dict[int, torch.Tensor] = {}
        cur_off = 0
        for idx, t_off, c_off, take in ops:
            gap = c_off - cur_off
            if gap > 0:
                pad = pad_cache.get(gap)
                if pad is None:
                    pad = torch.empty((gap,), dtype=torch.uint8, device=device)
                    pad_cache[gap] = pad
                parts.append(pad)
            src_u8 = u8_tensors[idx]
            assert src_u8 is not None, (
                f"Expected non-empty uint8 tensor at index {idx}, got None."
            )
            part = (
                src_u8
                if (t_off == 0 and take == src_u8.numel())
                else src_u8[t_off : t_off + take]
            )
            if part.device != device:
                part = part.to(device)
            parts.append(part)
            cur_off = c_off + take
        if out is not None:
            return torch.cat(parts, out=out)
        return torch.cat(parts)

    @classmethod
    def pack_slab(
        cls,
        entries: Sequence[tuple[int, int, int]],
        tensors: Sequence[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """Pack whole-tensor ``entries`` into one 16-byte-aligned uint8 slab."""
        u8_tensors: list[Optional[torch.Tensor]] = [None] * len(tensors)
        ops: list[tuple[int, int, int, int]] = []
        for idx, aligned_off, nbytes in entries:
            if u8_tensors[idx] is None:
                u8_tensors[idx] = cls.as_contiguous_u8(tensors[idx])
            ops.append((idx, 0, aligned_off, nbytes))
        return cls.pack_slices(ops, u8_tensors, device)

    @staticmethod
    def copy_u8_pairs_batched(
        dsts: list[torch.Tensor], srcs: list[torch.Tensor]
    ) -> None:
        """Copy same-device uint8 tensor pairs in one fused ``_foreach_copy_`` launch."""
        if not dsts:
            return
        if len(dsts) == 1:
            dsts[0].copy_(srcs[0])
            return
        try:
            torch._foreach_copy_(dsts, srcs)
        except RuntimeError:
            for dst, src in zip(dsts, srcs):
                dst.copy_(src)

    @classmethod
    def unpack_slab_batched(
        cls,
        slab: torch.Tensor,
        entries: Sequence[tuple[int, int, int]],
        specs: Sequence[tuple[tuple[int, ...], torch.dtype]],
        target_device: torch.device,
        results: list[Optional[torch.Tensor]],
    ) -> None:
        """Unpack ``entries`` out of ``slab`` into independent tensors via batched copy."""
        batch_dsts: list[torch.Tensor] = []
        batch_srcs: list[torch.Tensor] = []
        with torch.no_grad():
            for idx, off, nbytes in entries:
                shape, dtype = specs[idx]
                src_u8 = slab[off : off + nbytes]
                existing = results[idx]
                if existing is None:
                    dst = torch.empty(shape, dtype=dtype, device=target_device)
                    results[idx] = dst
                    batch_dsts.append(dst.reshape(-1).view(torch.uint8))
                    batch_srcs.append(src_u8)
                elif (
                    existing.device == slab.device
                    and existing.is_contiguous()
                    and not existing.is_conj()
                    and not existing.is_neg()
                ):
                    batch_dsts.append(existing.detach().reshape(-1).view(torch.uint8))
                    batch_srcs.append(src_u8)
                else:
                    existing.copy_(src_u8.view(dtype).reshape(shape))
            cls.copy_u8_pairs_batched(batch_dsts, batch_srcs)


class DeviceIpcSlabSession:
    """RAII owner of persistent double-buffered raw device-IPC slabs.

    Tracks active transfers with a reference count so :meth:`close` defers
    releasing raw device pointers until any in-flight D2D transfer exits
    :meth:`use`, preventing C-level use-after-free during timed-out resets.
    """

    def __init__(
        self,
        *,
        role: str,
        runtime: DeviceIpcRuntime,
        device: torch.device,
        slab_bytes: int,
        slabs: list[tuple[int, bytes]],
    ) -> None:
        """Bind exported or imported slab pointers to their owning runtime and device."""
        self.role = role
        self.runtime = runtime
        self.device = device
        self.slab_bytes = slab_bytes
        self.slabs = list(slabs)
        self._lock = threading.Lock()
        self._active_users = 0
        self._close_requested = False
        self._released = False

    @contextlib.contextmanager
    def use(self) -> Iterator[list[tuple[int, bytes]]]:
        """Borrow raw slab pointers for one transfer; release on exit if closed concurrently."""
        with self._lock:
            if self._close_requested or self._released:
                raise RuntimeError("DeviceIpcSlabSession has been closed.")
            self._active_users += 1
            slabs = self.slabs
        try:
            yield slabs
        finally:
            to_release: list[tuple[int, bytes]] | None = None
            with self._lock:
                self._active_users -= 1
                if (
                    self._active_users == 0
                    and self._close_requested
                    and not self._released
                ):
                    self._released = True
                    to_release = self.slabs
                    self.slabs = []
            if to_release is not None:
                self._release_slabs(to_release)

    def close(self) -> None:
        """Release imported or exported device IPC slabs once no transfer is active."""
        to_release: list[tuple[int, bytes]] | None = None
        with self._lock:
            self._close_requested = True
            if self._active_users == 0 and not self._released:
                self._released = True
                to_release = self.slabs
                self.slabs = []
        if to_release is not None:
            self._release_slabs(to_release)

    def _release_slabs(self, slabs: list[tuple[int, bytes]]) -> None:
        for dev_ptr, key in slabs:
            with contextlib.suppress(Exception):
                if self.role == "rx":
                    self.runtime.close_imported_slab(key, self.device)
                else:
                    self.runtime.free_exported_slab(dev_ptr, key, self.device)

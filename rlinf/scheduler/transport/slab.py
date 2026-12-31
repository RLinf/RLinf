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
from typing import TYPE_CHECKING, Any, ClassVar, Optional

import torch

from ..hardware import DeviceIpcRuntime
from .accel_plane import AccelPlane

if TYPE_CHECKING:
    from .cpu_plane import CPUTensorChannel


class SlabCodec:
    """Stateless planner, packer, and unpacker for 16-byte-aligned flat tensor slabs."""

    ALIGN: ClassVar[int] = 16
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
        oversized tensor (``nbytes > max_chunk_bytes``), lone packable tensor,
        or any tensor when ``max_chunk_bytes <= 0`` emits
        ``("direct", idx, nbytes)`` to preserve zero-copy single-tensor paths;
        two or more packable tensors emit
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
            if max_chunk_bytes <= 0 or nbytes > max_chunk_bytes:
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
    def pack_slab(
        cls,
        entries: Sequence[tuple[int, int, int]],
        tensors: Sequence[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """Pack whole-tensor ``entries`` into one 16-byte-aligned uint8 slab via ``torch.cat``."""
        parts: list[torch.Tensor] = []
        pad_cache: dict[int, torch.Tensor] = {}
        cur_off = 0
        for idx, aligned_off, nbytes in entries:
            gap = aligned_off - cur_off
            if gap > 0:
                pad = pad_cache.get(gap)
                if pad is None:
                    pad = torch.empty((gap,), dtype=torch.uint8, device=device)
                    pad_cache[gap] = pad
                parts.append(pad)
            part = cls.as_contiguous_u8(tensors[idx])
            if part.device != device:
                part = part.to(device)
            parts.append(part)
            cur_off = aligned_off + nbytes
        return torch.cat(parts)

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
            torch._foreach_copy_(dsts, srcs)  # pyright: ignore[reportPrivateImportUsage]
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
                    and existing.dtype == dtype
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

    @classmethod
    def create_tx(
        cls,
        *,
        runtime: DeviceIpcRuntime,
        device: torch.device,
        slab_bytes: int,
        peer_pid: int | None,
        count: int = SlabCodec.PIPELINE_DEPTH,
    ) -> DeviceIpcSlabSession:
        """Allocate and export ``count`` raw device slabs under RAII ownership."""
        exported: list[tuple[int, bytes]] = []
        try:
            for _ in range(count):
                exported.append(
                    runtime.alloc_exported_slab(slab_bytes, device, peer_pid=peer_pid)
                )
        except BaseException:
            for ptr, key in exported:
                with contextlib.suppress(Exception):
                    runtime.free_exported_slab(ptr, key, device)
            raise
        return cls(
            role="tx",
            runtime=runtime,
            device=device,
            slab_bytes=slab_bytes,
            slabs=exported,
        )

    @classmethod
    def import_rx(
        cls,
        *,
        runtime: DeviceIpcRuntime,
        device: torch.device,
        slab_bytes: int,
        keys: Sequence[bytes | bytearray | memoryview],
    ) -> DeviceIpcSlabSession:
        """Import exported device slab ``keys`` under RAII ownership."""
        imported: list[tuple[int, bytes]] = []
        try:
            for key in keys:
                key_b = bytes(key)
                remote_ptr = runtime.import_slab(key_b, device)
                imported.append((remote_ptr, key_b))
        except BaseException:
            for _, key_b in imported:
                with contextlib.suppress(Exception):
                    runtime.close_imported_slab(key_b, device)
            raise
        return cls(
            role="rx",
            runtime=runtime,
            device=device,
            slab_bytes=slab_bytes,
            slabs=imported,
        )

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

    def stream_send(
        self,
        src_u8: torch.Tensor,
        chan: CPUTensorChannel,
        dst_rank: int,
    ) -> None:
        """Stream one contiguous uint8 tensor over this session's raw D2D slabs."""
        nbytes = src_u8.numel()
        if nbytes == 0:
            return
        dev = self.device
        rt = self.runtime
        slab_bytes = self.slab_bytes
        src_ptr = src_u8.data_ptr()
        inflight = 0
        with self.use() as slabs:
            num_slabs = len(slabs)
            chunk_idx = 0
            off = 0
            while off < nbytes:
                slot = chunk_idx % num_slabs
                if inflight >= num_slabs:
                    chan.recv_reply_bytes(dst_rank=dst_rank)
                    inflight -= 1
                take = min(slab_bytes, nbytes - off)
                slab_ptr, _ = slabs[slot]
                rt.copy_d2d_async(slab_ptr, src_ptr + off, take, dev)
                rt.sync_stream(dev)
                chan.send_bytes(bytes([slot]), dst_rank=dst_rank)
                inflight += 1
                off += take
                chunk_idx += 1
            while inflight > 0:
                chan.recv_reply_bytes(dst_rank=dst_rank)
                inflight -= 1

    def stream_recv(
        self,
        dst: torch.Tensor,
        chan: CPUTensorChannel,
        src_rank: int,
    ) -> None:
        """Receive one tensor from this session's raw D2D slabs into ``dst``."""
        nbytes = dst.numel() * dst.element_size()
        if nbytes == 0:
            return
        contig = dst.is_contiguous() and not dst.is_conj() and not dst.is_neg()
        tmp_dst = (
            None
            if contig
            else torch.empty(dst.shape, dtype=dst.dtype, device=dst.device)
        )
        work_dst = dst if contig else tmp_dst
        assert work_dst is not None
        dst_ptr = work_dst.data_ptr()
        dev = self.device
        rt = self.runtime
        slab_bytes = self.slab_bytes
        with self.use() as slabs:
            num_slabs = len(slabs)
            chunk_idx = 0
            off = 0
            while off < nbytes:
                slot = int(chan.recv_bytes(src_rank=src_rank)[0])
                expected_slot = chunk_idx % num_slabs
                if slot != expected_slot:
                    raise RuntimeError(
                        f"Device IPC slab slot mismatch: expected {expected_slot}, got {slot}."
                    )
                take = min(slab_bytes, nbytes - off)
                remote_ptr, _ = slabs[slot]
                rt.copy_d2d_async(dst_ptr + off, remote_ptr, take, dev)
                rt.sync_stream(dev)
                chan.send_reply_bytes(bytes([slot]), src_rank=src_rank)
                off += take
                chunk_idx += 1
        if tmp_dst is not None:
            with torch.no_grad():
                dst.copy_(tmp_dst)
            if dst.device.type != "cpu":
                AccelPlane.sync_current_stream(dst.device)

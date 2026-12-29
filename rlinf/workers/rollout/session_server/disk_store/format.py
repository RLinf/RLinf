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

"""Shared on-disk layout, data descriptors, and codecs for session server disk offload.

This leaf module defines the single source of truth for:

- directory layout constants and path validation (:class:`DiskOffloadLayout`),
- wire/file descriptors (:class:`BlobRef`, :class:`OffloadedBlobManifest`,
  :class:`PayloadDiskOffloadConfig`, :class:`PersistedGroupFiles`,
  :class:`SealedGroupResult`, :class:`PersistedGroupHeader`,
  :class:`PersistedGroupRecord`, :class:`RestorableGroupEntry`),
- binary blob I/O and optional compression (:class:`BlobCodec`), and
- zero-pickle ``.rskel`` skeleton framing (:class:`SkeletonCodec`).
"""

from __future__ import annotations

import os
import struct
import threading
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Sequence
from urllib.parse import unquote, urlsplit

import torch

from rlinf.workers.rollout.session_server.payload_schema import (
    BlobRef,
    OffloadedBlobManifest,
    PayloadPart,
)

if TYPE_CHECKING:
    from rlinf.scheduler.transport.codec import BinaryFrameCodec
    from rlinf.scheduler.transport.compression import TensorCodecProvider

__all__ = [
    "BlobCodec",
    "BlobRef",
    "DiskOffloadLayout",
    "OffloadedBlobManifest",
    "PayloadDiskOffloadConfig",
    "PersistedGroupFiles",
    "PersistedGroupHeader",
    "PersistedGroupRecord",
    "RestorableGroupEntry",
    "SealedGroupResult",
    "SkeletonCodec",
    "blob_nbytes",
    "parse_file_locator",
    "split_http_locator",
    "unlink_offload_file",
]


class DiskOffloadLayout:
    """Canonical directory and filename layout under ``session_server.disk_offload.dir``."""

    INFLIGHT_DIR: ClassVar[str] = "inflight"
    COMMITTED_DIR: ClassVar[str] = "committed"
    OWNER_FILE: ClassVar[str] = "owner.json"
    LOCK_FILE: ClassVar[str] = "active.lock"
    LEASE_FILE: ClassVar[str] = "lease.json"
    STATE_FILE: ClassVar[str] = "buffer_state.json"
    CURSOR_FILE: ClassVar[str] = "buffer_cursor.json"

    @classmethod
    def inflight_root(cls, base_dir: str) -> str:
        """Return ``<base_dir>/inflight``."""
        return os.path.join(os.path.abspath(base_dir), cls.INFLIGHT_DIR)

    @classmethod
    def inflight_server_dir(cls, base_dir: str, run_id: str, server_index: int) -> str:
        """Return ``<base_dir>/inflight/<run_id>/server_<server_index>``."""
        return os.path.join(
            cls.inflight_root(base_dir), run_id, f"server_{int(server_index)}"
        )

    @classmethod
    def committed_root(cls, base_dir: str) -> str:
        """Return ``<base_dir>/committed``."""
        return os.path.join(os.path.abspath(base_dir), cls.COMMITTED_DIR)

    @classmethod
    def committed_server_dir(cls, base_dir: str, server_index: int) -> str:
        """Return ``<base_dir>/committed/server_<server_index>``."""
        return os.path.join(cls.committed_root(base_dir), f"server_{int(server_index)}")

    @classmethod
    def ephemeral_server_dir(cls, base_dir: str, run_id: str, server_index: int) -> str:
        """Return ``<base_dir>/<run_id>/server_<server_index>`` for non-persisted offload."""
        return os.path.join(
            os.path.abspath(base_dir), run_id, f"server_{int(server_index)}"
        )

    @classmethod
    def resolve_committed_path(cls, committed_root: str, relative_path: str) -> str:
        """Resolve a path relative to ``committed_root`` and reject path traversal."""
        if not relative_path or os.path.isabs(relative_path):
            raise ValueError(
                f"Expected relative committed path, got {relative_path!r}."
            )
        root = os.path.abspath(committed_root)
        full_path = os.path.abspath(os.path.join(root, relative_path))
        if os.path.commonpath([root, full_path]) != root:
            raise ValueError(
                f"Committed path {relative_path!r} escapes committed directory "
                f"{root!r}."
            )
        return full_path


@dataclass(frozen=True)
class PayloadDiskOffloadConfig:
    """Runtime settings for :class:`PayloadDiskStore`."""

    offload_dir: str
    shared_storage: bool = True
    max_memory_bytes: int = 4 * 1024**3
    min_offload_bytes: int = 64 * 1024
    max_disk_bytes: int = 0
    io_threads: int = 4
    compression: str = "none"
    persist_completed_groups: bool = False


@dataclass(frozen=True)
class PersistedGroupFiles:
    """Paths relative to ``committed/`` written by :class:`PayloadDiskStore` for one group."""

    skeleton_relative_path: str
    blob_relative_path: Optional[str]
    blob_nbytes: int


@dataclass(frozen=True)
class SealedGroupResult:
    """Result returned by :meth:`PayloadDiskStore.seal_group_sync`."""

    blob_locator: Optional[str] = None
    blob_shared: bool = False
    persisted_files: Optional[PersistedGroupFiles] = None


@dataclass(frozen=True)
class PersistedGroupHeader:
    """Trailing metadata header embedded in one committed ``.rskel`` file."""

    format_version: int
    group_id: int
    task_name: Optional[str]
    group_size: int
    earliest_version: Optional[int]
    completion_version: Optional[int]
    rewards: list[float]
    num_gen_tokens: int
    num_generate_calls: int
    blob_filename: Optional[str]
    blob_nbytes: int
    num_parts: int


@dataclass(frozen=True)
class PersistedGroupRecord:
    """Buffer-side durable tracking entry stored in ``buffer_state.json``."""

    group_id: int
    sample_idx: int
    fetch_seq: int
    issue_version: Optional[int]
    consumed_step: Optional[int]
    release_order: Optional[int]
    skeleton_relative_path: str
    blob_relative_path: Optional[str]
    restore_priority: Optional[tuple[int, int, int]] = None


@dataclass(frozen=True)
class RestorableGroupEntry:
    """Validated committed group handed to :class:`SessionServerWorker` for restore."""

    group_id: int
    task_name: Optional[str]
    group_size: int
    sample_idx: int
    fetch_seq: int
    issue_version: Optional[int]
    earliest_version: Optional[int]
    completion_version: Optional[int]
    rewards: list[float]
    num_gen_tokens: int
    num_generate_calls: int
    skeleton_path: str
    blob_path: Optional[str]
    blob_nbytes: int
    skeleton_relative_path: str
    blob_relative_path: Optional[str]
    priority_rank: tuple[int, int, int]


def blob_nbytes(value: bytes | bytearray | memoryview | torch.Tensor) -> int:
    """Return the raw byte size of an offloadable blob value."""
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, memoryview):
        return value.nbytes
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    raise TypeError(
        f"Offloadable blob must be bytes, bytearray, memoryview, or torch.Tensor; "
        f"got {type(value).__name__}."
    )


def parse_file_locator(locator: str) -> str:
    """Extract the local filesystem path from a ``file://`` locator."""
    if not isinstance(locator, str) or not locator.startswith("file://"):
        raise ValueError(
            f"Expected a 'file://<path>' offload locator, got {locator!r}."
        )
    parsed = urlsplit(locator)
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        raise ValueError(
            f"Expected a local 'file://<abs_path>' offload locator, got {locator!r}."
        )
    path = unquote(parsed.path)
    if not path or not os.path.isabs(path):
        raise ValueError(
            f"Expected an absolute path in file offload locator {locator!r}."
        )
    return path


def unlink_offload_file(path: str) -> bool:
    """Remove an offload file idempotently, returning True if it existed."""
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False


def split_http_locator(locator: str) -> tuple[str, str]:
    """Split an ``http(s)://host:port/path`` locator into ``(base_url, path)``."""
    parsed = urlsplit(locator)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Expected an 'http(s)://<host>:<port>/<path>' locator, got {locator!r}."
        )
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    return base_url, path


class BlobCodec:
    """Shared zero-copy dtype, file I/O, and compression helpers for ``.rblob`` files."""

    @classmethod
    def dtype_name(cls, dtype: torch.dtype) -> str:
        from rlinf.scheduler.transport.codec import BinaryFrameCodec

        return BinaryFrameCodec.dtype_to_wire_name(dtype)

    @classmethod
    def resolve_dtype(cls, name: str) -> torch.dtype:
        from rlinf.scheduler.transport.codec import BinaryFrameCodec

        return BinaryFrameCodec.wire_name_to_dtype(name)

    @classmethod
    def tensor_to_byte_view(
        cls, tensor: torch.Tensor
    ) -> tuple[torch.Tensor, memoryview]:
        from rlinf.scheduler.transport.codec import BinaryFrameCodec

        return BinaryFrameCodec.tensor_to_byte_view(tensor)

    @classmethod
    def create_codec_provider(
        cls, compression: str, io_threads: int
    ) -> Optional[TensorCodecProvider]:
        if compression == "none":
            return None
        from rlinf.scheduler.transport.compression import (
            LZ4CompressionConfig,
            ZstdCompressionConfig,
        )

        if compression == "lz4":
            return LZ4CompressionConfig(codec="lz4").create_codec_provider()
        if compression == "zstd":
            return ZstdCompressionConfig(
                codec="zstd",
                max_inflight=max(1, int(io_threads)),
            ).create_codec_provider()
        raise ValueError(
            f"Unsupported disk offload compression {compression!r}; "
            "expected 'none', 'lz4', or 'zstd'."
        )

    @classmethod
    def pwrite_all(cls, fd: int, offset: int, buffer: memoryview) -> None:
        total = len(buffer)
        written = 0
        while written < total:
            count = os.pwrite(fd, buffer[written:], offset + written)
            if count <= 0:
                raise OSError("Short write (0 bytes) while offloading payload blob.")
            written += count

    @classmethod
    def pread_into_uint8(cls, fd: int, offset: int, nbytes: int) -> torch.Tensor:
        tensor = torch.empty(nbytes, dtype=torch.uint8)
        if nbytes == 0:
            return tensor
        view = memoryview(tensor.numpy())
        read = 0
        while read < nbytes:
            count = os.preadv(fd, [view[read:]], offset + read)
            if count <= 0:
                raise EOFError(
                    f"Unexpected EOF reading offloaded blob at offset {offset + read} "
                    f"(expected {nbytes} bytes, read {read})."
                )
            read += count
        return tensor

    @classmethod
    def compress_view(
        cls,
        raw_view: memoryview,
        codec_provider: Optional[TensorCodecProvider],
    ) -> tuple[memoryview, str, Optional[int], Optional[torch.Tensor]]:
        """Compress ``raw_view`` when configured and smaller than raw bytes.

        Returns ``(write_view, codec_name, raw_nbytes_or_none, owner_tensor)``.
        The caller must keep ``owner_tensor`` alive while using ``write_view``.
        """
        raw_len = len(raw_view)
        if codec_provider is None or raw_len == 0:
            return raw_view, "raw", None, None
        codec = codec_provider.try_acquire_compressor()
        if codec is None:
            return raw_view, "raw", None, None
        try:
            bound = codec.compress_bound(raw_len)
            if bound is None:
                return raw_view, "raw", None, None
            dst = torch.empty(bound, dtype=torch.uint8)
            compressed_len = codec.compress_into(raw_view, dst)
        finally:
            codec_provider.release(codec)
        if compressed_len >= raw_len:
            return raw_view, "raw", None, None
        sliced = dst[:compressed_len]
        return memoryview(sliced.numpy()), codec_provider.codec_name, raw_len, sliced

    @classmethod
    def decompress_uint8(
        cls,
        compressed: torch.Tensor,
        raw_nbytes: int,
        codec_name: str,
        codec_cache: dict[str, TensorCodecProvider],
        codec_cache_lock: threading.Lock,
    ) -> torch.Tensor:
        with codec_cache_lock:
            provider = codec_cache.get(codec_name)
            if provider is None:
                provider = cls.create_codec_provider(codec_name, io_threads=2)
                assert provider is not None
                codec_cache[codec_name] = provider
        dst = torch.empty(raw_nbytes, dtype=torch.uint8)
        codec = provider.acquire_decompressor()
        try:
            codec.decompress_into(compressed, int(compressed.numel()), dst)
        finally:
            provider.release(codec)
        return dst

    @classmethod
    def validate_read_request(
        cls,
        entries: dict[str, BlobRef],
        selected_keys: list[str],
        slices: Optional[dict[str, tuple[int, int]]],
        *,
        group_id: int,
    ) -> None:
        """Validate all requested keys and slice bounds before touching files."""
        if slices:
            selected_set = set(selected_keys)
            for slice_key in slices:
                if slice_key not in selected_set:
                    raise KeyError(
                        f"Slice key {slice_key!r} is not in requested keys for "
                        f"offloaded group {group_id}."
                    )
        for key in selected_keys:
            ref = entries.get(key)
            if ref is None:
                raise KeyError(
                    f"Blob key {key!r} not found in offloaded group {group_id}."
                )
            item_slice = slices.get(key) if slices else None
            if item_slice is None:
                continue
            start, end = item_slice
            if ref.kind == "bytes":
                total_raw = (
                    ref.nbytes if ref.codec == "raw" else int(ref.raw_nbytes or 0)
                )
                if not (0 <= start <= end <= total_raw):
                    raise ValueError(
                        f"Byte slice [{start}:{end}] out of range for blob "
                        f"{ref.key!r} of length {total_raw}."
                    )
            else:
                assert ref.shape is not None
                shape = tuple(ref.shape)
                if not shape:
                    raise ValueError(
                        f"Cannot slice 0-D tensor blob {ref.key!r} with slice "
                        f"{item_slice}."
                    )
                if not (0 <= start <= end <= shape[0]):
                    raise ValueError(
                        f"Leading-axis slice [{start}:{end}] out of range for tensor "
                        f"blob {ref.key!r} with shape {shape}."
                    )

    @classmethod
    def read_ref_as_tensor(
        cls,
        fd: int,
        ref: BlobRef,
        *,
        item_slice: Optional[tuple[int, int]] = None,
        codec_cache: dict[str, TensorCodecProvider],
        codec_cache_lock: threading.Lock,
    ) -> torch.Tensor:
        """Read ``ref`` (or an optional slice) directly into a CPU ``torch.Tensor``.

        For ``kind == "bytes"`` this returns a 1-D ``torch.uint8`` tensor; for
        ``kind == "tensor"`` it returns the reconstructed typed tensor.
        """
        if ref.kind == "bytes":
            return cls._read_bytes_ref_as_uint8(
                fd,
                ref,
                item_slice=item_slice,
                codec_cache=codec_cache,
                codec_cache_lock=codec_cache_lock,
            )
        return cls._read_tensor_ref(
            fd,
            ref,
            item_slice=item_slice,
            codec_cache=codec_cache,
            codec_cache_lock=codec_cache_lock,
        )

    @classmethod
    def _read_bytes_ref_as_uint8(
        cls,
        fd: int,
        ref: BlobRef,
        *,
        item_slice: Optional[tuple[int, int]],
        codec_cache: dict[str, TensorCodecProvider],
        codec_cache_lock: threading.Lock,
    ) -> torch.Tensor:
        total_raw = ref.nbytes if ref.codec == "raw" else int(ref.raw_nbytes or 0)
        if item_slice is not None:
            start, end = item_slice
            if not (0 <= start <= end <= total_raw):
                raise ValueError(
                    f"Byte slice [{start}:{end}] out of range for blob {ref.key!r} "
                    f"of length {total_raw}."
                )
            if ref.codec == "raw":
                return cls.pread_into_uint8(fd, ref.offset + start, end - start)
            full = cls._read_and_decode_uint8(fd, ref, codec_cache, codec_cache_lock)
            return full[start:end].clone()
        return cls._read_and_decode_uint8(fd, ref, codec_cache, codec_cache_lock)

    @classmethod
    def _read_tensor_ref(
        cls,
        fd: int,
        ref: BlobRef,
        *,
        item_slice: Optional[tuple[int, int]],
        codec_cache: dict[str, TensorCodecProvider],
        codec_cache_lock: threading.Lock,
    ) -> torch.Tensor:
        assert ref.dtype is not None and ref.shape is not None
        dtype = cls.resolve_dtype(ref.dtype)
        shape = tuple(ref.shape)
        if item_slice is not None:
            if not shape:
                raise ValueError(
                    f"Cannot slice 0-D tensor blob {ref.key!r} with slice {item_slice}."
                )
            start, end = item_slice
            if not (0 <= start <= end <= shape[0]):
                raise ValueError(
                    f"Leading-axis slice [{start}:{end}] out of range for tensor "
                    f"blob {ref.key!r} with shape {shape}."
                )
            row_elems = 1
            for dim in shape[1:]:
                row_elems *= dim
            elem_size = torch.empty((), dtype=dtype).element_size()
            row_bytes = row_elems * elem_size
            target_shape = (end - start, *shape[1:])
            if ref.codec == "raw":
                raw = cls.pread_into_uint8(
                    fd, ref.offset + start * row_bytes, (end - start) * row_bytes
                )
                return raw.view(dtype).reshape(target_shape)
            full_raw = cls._read_and_decode_uint8(
                fd, ref, codec_cache, codec_cache_lock
            )
            return full_raw.view(dtype).reshape(shape)[start:end].contiguous()

        raw = cls._read_and_decode_uint8(fd, ref, codec_cache, codec_cache_lock)
        return raw.view(dtype).reshape(shape)

    @classmethod
    def _read_and_decode_uint8(
        cls,
        fd: int,
        ref: BlobRef,
        codec_cache: dict[str, TensorCodecProvider],
        codec_cache_lock: threading.Lock,
    ) -> torch.Tensor:
        stored = cls.pread_into_uint8(fd, ref.offset, ref.nbytes)
        if ref.codec == "raw":
            return stored
        assert ref.raw_nbytes is not None
        return cls.decompress_uint8(
            stored, ref.raw_nbytes, ref.codec, codec_cache, codec_cache_lock
        )


class SkeletonCodec:
    """Zero-pickle streaming codec for ``.rskel`` group skeleton files.

    File layout::

        [uint64 LE frame_len][RLF1 PayloadPart dict] * num_parts
        [RLF1 PersistedGroupHeader dict]
        [8B magic b"RLSKL001"][uint64 LE header_offset][uint64 LE header_nbytes]

    Heavy bulk fields (``new_images``, ``extra_blobs``, ``topk_ids``,
    ``topk_logprobs``) must be detached into ``.rblob`` and represented only via
    ``offloaded_blobs`` before encoding so startup recovery never loads bulk
    media or tensor bytes into memory.
    """

    FORMAT_VERSION: ClassVar[int] = 1
    FOOTER_MAGIC: ClassVar[bytes] = b"RLSKL001"
    FRAME_LEN_STRUCT: ClassVar[struct.Struct] = struct.Struct("<Q")
    FOOTER_STRUCT: ClassVar[struct.Struct] = struct.Struct("<8sQQ")
    _CODEC_LOCK: ClassVar[threading.Lock] = threading.Lock()
    _CODEC: ClassVar[Optional[BinaryFrameCodec]] = None

    @classmethod
    def _codec(cls) -> BinaryFrameCodec:
        codec = cls._CODEC
        if codec is not None:
            return codec
        with cls._CODEC_LOCK:
            if cls._CODEC is None:
                from rlinf.scheduler.transport.codec import BinaryFrameCodec

                cls._CODEC = BinaryFrameCodec(compression="none")
            return cls._CODEC

    @classmethod
    def _encode_blob_ref(cls, ref: BlobRef) -> list[Any]:
        return [
            ref.offset,
            ref.nbytes,
            ref.kind,
            ref.dtype,
            list(ref.shape) if ref.shape is not None else None,
            ref.codec,
            ref.raw_nbytes,
        ]

    @classmethod
    def _decode_blob_ref(cls, key: str, raw: list[Any]) -> BlobRef:
        if not isinstance(raw, (list, tuple)) or len(raw) != 7:
            raise ValueError(f"Malformed BlobRef entry for key {key!r}: {raw!r}.")
        offset, nbytes, kind, dtype, raw_shape, codec, raw_nbytes = raw
        if kind not in ("bytes", "tensor"):
            raise ValueError(f"Invalid BlobRef kind {kind!r} for key {key!r}.")
        shape = tuple(int(dim) for dim in raw_shape) if raw_shape is not None else None
        return BlobRef(
            key=key,
            offset=int(offset),
            nbytes=int(nbytes),
            kind=kind,
            dtype=dtype,
            shape=shape,
            codec=str(codec),
            raw_nbytes=None if raw_nbytes is None else int(raw_nbytes),
        )

    @classmethod
    def _part_to_wire(cls, part: PayloadPart) -> dict[str, Any]:
        if part.new_images or part.extra_blobs or part.topk_ids or part.topk_logprobs:
            raise ValueError(
                f"SkeletonCodec requires bulk fields to be detached to .rblob "
                f"before encoding group {part.group_id} part "
                f"({part.traj_index}, {part.turn_index})."
            )
        encoded_refs = (
            {
                key: cls._encode_blob_ref(ref)
                for key, ref in part.offloaded_blobs.items()
            }
            if part.offloaded_blobs
            else None
        )
        return {
            "group_id": int(part.group_id),
            "traj_index": int(part.traj_index),
            "turn_index": int(part.turn_index),
            "input_ids": part.input_ids,
            "output_ids": part.output_ids,
            "logprobs": part.logprobs,
            "version_start": part.version_start,
            "weight_version": part.weight_version,
            "finish_reason": part.finish_reason,
            "prev_kept_len": part.prev_kept_len,
            "last": bool(part.last),
            "rewards": part.rewards,
            "verdicts": part.verdicts,
            "verify": part.verify,
            "topk_ids_empty": part.topk_ids is not None,
            "topk_logprobs_empty": part.topk_logprobs is not None,
            "prompt_tokens": part.prompt_tokens,
            "image_hashes": part.image_hashes,
            "prefix_len": part.prefix_len,
            "offloaded_blobs": encoded_refs,
        }

    @classmethod
    def _wire_to_part(cls, raw: dict[str, Any]) -> PayloadPart:
        if not isinstance(raw, dict):
            raise ValueError(
                f"Expected dict for decoded PayloadPart frame, got {type(raw).__name__}."
            )
        raw_refs = raw.get("offloaded_blobs")
        offloaded_blobs: Optional[dict[str, BlobRef]] = None
        if raw_refs:
            if not isinstance(raw_refs, dict):
                raise ValueError(
                    "Expected dict for offloaded_blobs in .rskel frame, "
                    f"got {type(raw_refs).__name__}."
                )
            offloaded_blobs = {
                str(key): cls._decode_blob_ref(str(key), value)
                for key, value in raw_refs.items()
            }
        return PayloadPart(
            group_id=int(raw["group_id"]),
            traj_index=int(raw["traj_index"]),
            turn_index=int(raw["turn_index"]),
            input_ids=list(raw["input_ids"]),
            output_ids=list(raw["output_ids"]),
            logprobs=raw.get("logprobs"),
            version_start=raw.get("version_start"),
            weight_version=raw.get("weight_version"),
            finish_reason=dict(raw["finish_reason"]),
            prev_kept_len=raw.get("prev_kept_len"),
            last=bool(raw.get("last", False)),
            rewards=raw.get("rewards"),
            verdicts=raw.get("verdicts"),
            verify=raw.get("verify"),
            topk_ids=[] if raw.get("topk_ids_empty") else None,
            topk_logprobs=[] if raw.get("topk_logprobs_empty") else None,
            prompt_tokens=raw.get("prompt_tokens"),
            image_hashes=raw.get("image_hashes"),
            prefix_len=raw.get("prefix_len"),
            offloaded_blobs=offloaded_blobs,
            blob_locator=None,
            blob_shared=False,
        )

    @classmethod
    def _header_to_wire(cls, header: PersistedGroupHeader) -> dict[str, Any]:
        return {
            "format_version": int(header.format_version),
            "group_id": int(header.group_id),
            "task_name": header.task_name,
            "group_size": int(header.group_size),
            "earliest_version": header.earliest_version,
            "completion_version": header.completion_version,
            "rewards": [float(r) for r in header.rewards],
            "num_gen_tokens": int(header.num_gen_tokens),
            "num_generate_calls": int(header.num_generate_calls),
            "blob_filename": header.blob_filename,
            "blob_nbytes": int(header.blob_nbytes),
            "num_parts": int(header.num_parts),
        }

    @classmethod
    def _wire_to_header(cls, raw: dict[str, Any]) -> PersistedGroupHeader:
        if not isinstance(raw, dict):
            raise ValueError(
                f"Expected dict for .rskel header, got {type(raw).__name__}."
            )
        format_version = int(raw["format_version"])
        if format_version != cls.FORMAT_VERSION:
            raise ValueError(
                f"Unsupported .rskel format_version={format_version}, "
                f"expected {cls.FORMAT_VERSION}."
            )
        return PersistedGroupHeader(
            format_version=format_version,
            group_id=int(raw["group_id"]),
            task_name=raw.get("task_name"),
            group_size=int(raw["group_size"]),
            earliest_version=raw.get("earliest_version"),
            completion_version=raw.get("completion_version"),
            rewards=[float(r) for r in raw["rewards"]],
            num_gen_tokens=int(raw["num_gen_tokens"]),
            num_generate_calls=int(raw["num_generate_calls"]),
            blob_filename=raw.get("blob_filename"),
            blob_nbytes=int(raw["blob_nbytes"]),
            num_parts=int(raw["num_parts"]),
        )

    @classmethod
    def encode_part_frame(cls, part: PayloadPart) -> bytes:
        """Encode one stripped :class:`PayloadPart` as a length-prefixed frame."""
        frame = cls._codec().encode(cls._part_to_wire(part))
        return cls.FRAME_LEN_STRUCT.pack(len(frame)) + bytes(frame)

    @classmethod
    def encode_header_and_footer(
        cls, header: PersistedGroupHeader, header_offset: int
    ) -> bytes:
        """Encode the trailing header frame and fixed-size 24-byte footer."""
        header_bytes = bytes(cls._codec().encode(cls._header_to_wire(header)))
        footer = cls.FOOTER_STRUCT.pack(
            cls.FOOTER_MAGIC, int(header_offset), len(header_bytes)
        )
        return header_bytes + footer

    @classmethod
    def write_skeleton_file(
        cls,
        path: str,
        parts: Sequence[PayloadPart],
        header: PersistedGroupHeader,
    ) -> None:
        """Write a complete ``.rskel`` file atomically via a sibling ``.tmp`` file."""
        if len(parts) != header.num_parts:
            raise ValueError(
                f"Expected {header.num_parts} parts for group {header.group_id}, "
                f"got {len(parts)}."
            )
        tmp_path = f"{path}.tmp.{uuid.uuid4().hex[:8]}"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        try:
            with open(tmp_path, "wb") as handle:
                offset = 0
                for part in parts:
                    frame = cls.encode_part_frame(part)
                    handle.write(frame)
                    offset += len(frame)
                handle.write(cls.encode_header_and_footer(header, offset))
            os.replace(tmp_path, path)
        except BaseException:
            unlink_offload_file(tmp_path)
            raise

    @classmethod
    def _read_footer_and_header(
        cls, handle: Any, file_size: int, path: str
    ) -> tuple[PersistedGroupHeader, int]:
        footer_size = cls.FOOTER_STRUCT.size
        if file_size < footer_size:
            raise ValueError(
                f"Truncated .rskel file {path!r}: size {file_size} < footer {footer_size}."
            )
        handle.seek(file_size - footer_size)
        footer_bytes = handle.read(footer_size)
        if len(footer_bytes) != footer_size:
            raise ValueError(f"Short read on .rskel footer in {path!r}.")
        magic, header_offset, header_nbytes = cls.FOOTER_STRUCT.unpack(footer_bytes)
        if magic != cls.FOOTER_MAGIC:
            raise ValueError(
                f"Invalid .rskel footer magic in {path!r}: got {magic!r}, "
                f"expected {cls.FOOTER_MAGIC!r}."
            )
        expected_end = file_size - footer_size
        if (
            header_offset > expected_end
            or header_nbytes == 0
            or header_offset + header_nbytes != expected_end
        ):
            raise ValueError(
                f"Corrupt .rskel header bounds in {path!r}: offset={header_offset}, "
                f"nbytes={header_nbytes}, file_size={file_size}."
            )
        handle.seek(header_offset)
        header_raw = handle.read(header_nbytes)
        if len(header_raw) != header_nbytes:
            raise ValueError(f"Short read on .rskel header in {path!r}.")
        decoded_header = cls._codec().decode(header_raw)
        return cls._wire_to_header(decoded_header), header_offset

    @classmethod
    def read_header(cls, path: str) -> PersistedGroupHeader:
        """Read and validate only the trailing :class:`PersistedGroupHeader`."""
        with open(path, "rb") as handle:
            file_size = os.fstat(handle.fileno()).st_size
            header, _ = cls._read_footer_and_header(handle, file_size, path)
            return header

    @classmethod
    def read_parts(cls, path: str) -> tuple[PersistedGroupHeader, list[PayloadPart]]:
        """Read and validate the full header and all :class:`PayloadPart` frames."""
        with open(path, "rb") as handle:
            file_size = os.fstat(handle.fileno()).st_size
            header, header_offset = cls._read_footer_and_header(handle, file_size, path)
            handle.seek(0)
            parts: list[PayloadPart] = []
            cursor = 0
            len_size = cls.FRAME_LEN_STRUCT.size
            codec = cls._codec()
            while cursor < header_offset:
                if cursor + len_size > header_offset:
                    raise ValueError(
                        f"Truncated frame length prefix at offset {cursor} in {path!r}."
                    )
                (frame_len,) = cls.FRAME_LEN_STRUCT.unpack(handle.read(len_size))
                cursor += len_size
                if frame_len == 0 or cursor + frame_len > header_offset:
                    raise ValueError(
                        f"Invalid frame length {frame_len} at offset {cursor} in {path!r}."
                    )
                frame_bytes = handle.read(frame_len)
                if len(frame_bytes) != frame_len:
                    raise ValueError(
                        f"Short read on frame at offset {cursor} in {path!r}."
                    )
                cursor += frame_len
                parts.append(cls._wire_to_part(codec.decode(frame_bytes)))
            if len(parts) != header.num_parts:
                raise ValueError(
                    f"Part count mismatch in {path!r}: header says {header.num_parts}, "
                    f"decoded {len(parts)}."
                )
            if not parts or not parts[-1].last:
                raise ValueError(
                    f"Skeleton file {path!r} is missing its trailing finalize part."
                )
            return header, parts

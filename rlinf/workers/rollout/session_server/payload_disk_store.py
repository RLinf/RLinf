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

"""Tiered payload disk offloading and dual-path reading for the session server.

Large per-group payload blobs (such as multimodal image bytes, large top-K
tables, or MoE routed-expert tensors) are appended sequentially into one
per-group binary ``.rblob`` file by a bounded background thread pool inside
:class:`SessionServerWorker` whenever inline channel memory crosses a
configured watermark. Only lightweight :class:`BlobRef` descriptors travel
through the payload channel, keeping :class:`ChannelWorker` untouched and free
of disk I/O.

Two storage backends share the same binary layout:

- **Shared storage** (``shared_storage=True``): ``file://`` locators allow the
  actor to ``os.preadv`` directly into preallocated buffers with zero cross-node
  network hops and unlink the group file on consumption.
- **Rollout-local storage** (``shared_storage=False``): opaque
  ``http://<host>:<port>/payload-blobs/<token>`` locators served from the
  session server's existing :class:`HTTPServer` return raw ``torch.Tensor``
  dicts so the actor's pooled :class:`HTTPClient` (``transport="auto"``)
  automatically upgrades to shared memory or direct TCP with zero pickle
  (on-disk storage optionally uses ``disk_offload.compression`` and is decoded
  into raw tensors before transfer).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import struct
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Literal, Optional
from urllib.parse import unquote, urlsplit

import torch

from rlinf.utils.logging import get_logger

if TYPE_CHECKING:
    from rlinf.scheduler.connection.http import HTTPClient, SyncHTTPClient
    from rlinf.scheduler.transport.codec import BinaryFrameCodec
    from rlinf.scheduler.transport.compression import TensorCodecProvider
    from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart

logger = get_logger()

PERSIST_GROUPS_SUBDIR = "groups"
PERSIST_META_SUBDIR = "meta"
_ARCHIVE_MAGIC = b"RLGRP001"
_ARCHIVE_FOOTER_STRUCT = struct.Struct("<8sQQ")
_ARCHIVE_FORMAT_VERSION = 1

__all__ = [
    "PERSIST_GROUPS_SUBDIR",
    "PERSIST_META_SUBDIR",
    "BlobRef",
    "OffloadedBlobManifest",
    "PayloadDiskOffloadConfig",
    "PayloadDiskStore",
    "PayloadBlobClientPool",
    "AsyncPayloadBlobCleaner",
    "blob_nbytes",
    "encode_part_record",
    "load_group_archive",
    "load_offloaded_blobs",
    "parse_file_locator",
    "persist_groups_dir",
    "persist_meta_dir",
    "unlink_offload_file",
]


@dataclass(frozen=True)
class BlobRef:
    """Descriptor for one binary or tensor blob inside a group's ``.rblob`` file.

    Attributes:
        key: Canonical blob key (``"img:<sha256>"`` or ``"extra:<name>"``).
        offset: Byte offset inside the group's binary file.
        nbytes: Stored byte count on disk (compressed length when compressed).
        kind: Payload representation, either ``"bytes"`` or ``"tensor"``.
        dtype: Wire dtype name from :class:`BinaryFrameCodec` (e.g. ``"u8"``,
            ``"bf16"``) for tensors.
        shape: Tensor shape tuple for tensors, else ``None``.
        codec: Storage codec (``"raw"``, ``"lz4"``, or ``"zstd"``).
        raw_nbytes: Uncompressed byte count when ``codec != "raw"``, else ``None``.
    """

    key: str
    offset: int
    nbytes: int
    kind: Literal["bytes", "tensor"]
    dtype: Optional[str] = None
    shape: Optional[tuple[int, ...]] = None
    codec: str = "raw"
    raw_nbytes: Optional[int] = None


@dataclass(frozen=True)
class OffloadedBlobManifest:
    """Group-level manifest locating all offloaded blobs of one :class:`GroupPayload`.

    Attributes:
        group_id: Group owning the offloaded blobs.
        locator: ``file://<abs_path>`` on shared storage or
            ``http://<host>:<port>/payload-blobs/<token>`` on rollout-local disk.
        shared: True when ``locator`` is a shared filesystem ``file://`` URI.
        entries: Mapping from canonical blob key to :class:`BlobRef`.
    """

    group_id: int
    locator: str
    shared: bool
    entries: dict[str, BlobRef]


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
    persist_ready_groups: bool = False


def persist_groups_dir(offload_dir: str) -> str:
    """Return the shared directory storing persistent per-group ``.rgrp`` archives."""
    return os.path.join(os.path.abspath(offload_dir), PERSIST_GROUPS_SUBDIR)


def persist_meta_dir(offload_dir: str) -> str:
    """Return the shared directory storing ready-group metadata index files."""
    return os.path.join(os.path.abspath(offload_dir), PERSIST_META_SUBDIR)


def encode_part_record(part: PayloadPart) -> dict[str, Any]:
    """Snapshot a :class:`PayloadPart` into a frame-codec-serializable dict.

    Transient disk-offload descriptors (``offloaded_blobs``, ``blob_locator``,
    ``blob_shared``) are omitted because the archive footer carries the group's
    authoritative blob manifest.
    """
    return {
        "group_id": part.group_id,
        "traj_index": part.traj_index,
        "turn_index": part.turn_index,
        "input_ids": part.input_ids,
        "output_ids": part.output_ids,
        "logprobs": part.logprobs,
        "version_start": part.version_start,
        "weight_version": part.weight_version,
        "finish_reason": part.finish_reason,
        "prev_kept_len": part.prev_kept_len,
        "last": part.last,
        "rewards": part.rewards,
        "verdicts": part.verdicts,
        "verify": part.verify,
        "topk_ids": part.topk_ids,
        "topk_logprobs": part.topk_logprobs,
        "prompt_tokens": part.prompt_tokens,
        "image_hashes": part.image_hashes,
        "new_images": part.new_images,
        "prefix_len": part.prefix_len,
        "extra_blobs": part.extra_blobs,
    }


def _decode_part_record(record: dict[str, Any]) -> PayloadPart:
    """Reconstruct a :class:`PayloadPart` from a decoded archive part dict."""
    from rlinf.workers.rollout.session_server.payload import PayloadPart

    return PayloadPart(
        group_id=record["group_id"],
        traj_index=record["traj_index"],
        turn_index=record["turn_index"],
        input_ids=record["input_ids"],
        output_ids=record["output_ids"],
        logprobs=record["logprobs"],
        version_start=record["version_start"],
        weight_version=record["weight_version"],
        finish_reason=record["finish_reason"],
        prev_kept_len=record.get("prev_kept_len"),
        last=bool(record.get("last", False)),
        rewards=record.get("rewards"),
        verdicts=record.get("verdicts"),
        verify=record.get("verify"),
        topk_ids=record.get("topk_ids"),
        topk_logprobs=record.get("topk_logprobs"),
        prompt_tokens=record.get("prompt_tokens"),
        image_hashes=record.get("image_hashes"),
        new_images=record.get("new_images"),
        prefix_len=record.get("prefix_len"),
        extra_blobs=record.get("extra_blobs"),
    )


def blob_nbytes(value: bytes | bytearray | memoryview | torch.Tensor) -> int:
    """Return the raw byte size of a offloadable blob value."""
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
    """Remove a offload file idempotently, returning True if it existed."""
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False


def _split_http_locator(locator: str) -> tuple[str, str]:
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


class _BlobCodecHelper:
    """Shared zero-copy dtype, file I/O, and compression helpers for offloaded blobs."""

    _frame_codec: ClassVar[Optional[BinaryFrameCodec]] = None
    _frame_codec_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def get_frame_codec(cls) -> BinaryFrameCodec:
        codec = cls._frame_codec
        if codec is None:
            with cls._frame_codec_lock:
                codec = cls._frame_codec
                if codec is None:
                    from rlinf.scheduler.transport.codec import BinaryFrameCodec

                    codec = BinaryFrameCodec(compression="none")
                    cls._frame_codec = codec
        return codec

    @classmethod
    def encode_frame(cls, obj: Any) -> bytearray:
        return cls.get_frame_codec().encode(obj)

    @classmethod
    def decode_frame(cls, data: bytearray | memoryview | bytes | torch.Tensor) -> Any:
        return cls.get_frame_codec().decode(data)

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


@dataclass
class _ActiveGroupFile:
    """In-flight append state for one group's ``.rblob`` or ``.rgrp`` file."""

    group_id: int
    path: str
    tmp_path: Optional[str] = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    fd: Optional[int] = None
    offset: int = 0
    accounted_bytes: int = 0
    entries: dict[str, BlobRef] = field(default_factory=dict)
    part_spans: list[tuple[int, int]] = field(default_factory=list)
    sealed: bool = False
    aborted: bool = False

    @property
    def write_path(self) -> str:
        """Filesystem path currently written to prior to atomic seal."""
        return self.tmp_path if self.tmp_path is not None else self.path


@dataclass
class _ServedGroupEntry:
    """Sealed local-disk offload file registered for HTTP retrieval."""

    group_id: int
    token: str
    path: str
    entries: dict[str, BlobRef]
    total_nbytes: int


class PayloadDiskStore:
    """In-process tiered blob disk offload store owned by :class:`SessionServerWorker`.

    Writes offloaded blobs asynchronously in a bounded ``ThreadPoolExecutor`` into
    one sequential ``.rblob`` file per group, enforces optional disk quotas, and
    serves local-disk blobs directly through the session server's
    :class:`HTTPServer` when ``shared_storage=False``.
    """

    MAX_ABORTED_HISTORY: ClassVar[int] = 4096

    def __init__(
        self,
        config: PayloadDiskOffloadConfig,
        *,
        server_index: int = 0,
        run_id: Optional[str] = None,
        get_base_url: Optional[Callable[[], str]] = None,
    ) -> None:
        if not config.offload_dir:
            raise ValueError(
                "PayloadDiskOffloadConfig.offload_dir must be a non-empty path."
            )
        if config.max_memory_bytes < 0:
            raise ValueError(
                "PayloadDiskOffloadConfig.max_memory_bytes must be >= 0, "
                f"got {config.max_memory_bytes}."
            )
        if config.min_offload_bytes < 0:
            raise ValueError(
                "PayloadDiskOffloadConfig.min_offload_bytes must be >= 0, "
                f"got {config.min_offload_bytes}."
            )
        if config.max_disk_bytes < 0:
            raise ValueError(
                "PayloadDiskOffloadConfig.max_disk_bytes must be >= 0, "
                f"got {config.max_disk_bytes}."
            )
        if config.io_threads < 1:
            raise ValueError(
                f"PayloadDiskOffloadConfig.io_threads must be >= 1, got {config.io_threads}."
            )
        if config.persist_ready_groups and not config.shared_storage:
            raise ValueError(
                "PayloadDiskOffloadConfig.persist_ready_groups=True requires "
                "shared_storage=True."
            )

        self._config = config
        self._server_index = int(server_index)
        self._run_id = run_id or uuid.uuid4().hex[:12]
        self._get_base_url = get_base_url
        if config.persist_ready_groups:
            self._root_dir = persist_groups_dir(config.offload_dir)
        else:
            self._root_dir = os.path.join(
                os.path.abspath(config.offload_dir),
                self._run_id,
                f"server_{self._server_index}",
            )
        os.makedirs(self._root_dir, exist_ok=True)

        self._codec_provider = _BlobCodecHelper.create_codec_provider(
            config.compression, config.io_threads
        )
        self._executor = ThreadPoolExecutor(
            max_workers=config.io_threads,
            thread_name_prefix=f"rlinf-disk-offload-{self._server_index}",
        )
        self._state_lock = threading.Lock()
        self._quota_cond = threading.Condition(self._state_lock)
        self._active: dict[int, _ActiveGroupFile] = {}
        self._sealing: dict[int, _ActiveGroupFile] = {}
        self._aborted: OrderedDict[int, None] = OrderedDict()
        self._served: dict[str, _ServedGroupEntry] = {}
        self._group_tokens: dict[int, str] = {}
        self._sealed_shared_paths: dict[int, tuple[str, int]] = {}
        self._closed = False

        # Metrics and quota tracking.
        self._approx_disk_bytes = 0
        self._reserved_disk_bytes = 0
        self._offloaded_bytes_total = 0
        self._offloaded_blobs_count = 0
        self._step_offloaded_bytes = 0
        self._step_offloaded_blobs = 0
        self._decode_codec_cache: dict[str, TensorCodecProvider] = {}
        self._decode_codec_lock = threading.Lock()
        if self._codec_provider is not None:
            self._decode_codec_cache[config.compression] = self._codec_provider

    @property
    def config(self) -> PayloadDiskOffloadConfig:
        """Return the active :class:`PayloadDiskOffloadConfig`."""
        return self._config

    @property
    def root_dir(self) -> str:
        """Return this server instance's isolated offload directory."""
        return self._root_dir

    def is_group_aborted(self, group_id: int) -> bool:
        """Return True if ``group_id`` was aborted before sealing."""
        with self._state_lock:
            state = self._active.get(group_id)
            if state is not None and state.aborted:
                return True
            return group_id in self._aborted

    def _get_or_create_active(self, group_id: int) -> Optional[_ActiveGroupFile]:
        with self._state_lock:
            if self._closed or group_id in self._aborted:
                return None
            state = self._active.get(group_id)
            if state is None:
                if self._config.persist_ready_groups:
                    filename = (
                        f"g_{time.time_ns():020d}_s{self._server_index}_"
                        f"g{group_id}_{uuid.uuid4().hex[:8]}.rgrp"
                    )
                    final_path = os.path.join(self._root_dir, filename)
                    state = _ActiveGroupFile(
                        group_id=group_id,
                        path=final_path,
                        tmp_path=f"{final_path}.tmp",
                    )
                else:
                    filename = f"g_{group_id}_{uuid.uuid4().hex[:8]}.rblob"
                    state = _ActiveGroupFile(
                        group_id=group_id,
                        path=os.path.join(self._root_dir, filename),
                    )
                self._active[group_id] = state
            return state

    def _scan_dir_usage(self) -> dict[str, int]:
        sizes: dict[str, int] = {}
        try:
            with os.scandir(self._root_dir) as entries:
                for entry in entries:
                    if not entry.name.endswith((".rblob", ".rgrp")):
                        continue
                    try:
                        sizes[entry.name] = entry.stat(follow_symlinks=False).st_size
                    except FileNotFoundError:
                        continue
        except FileNotFoundError:
            return {}
        return sizes

    def _reconcile_shared_usage_locked(
        self,
        scanned_sizes: dict[str, int],
        known_shared: list[tuple[int, tuple[str, int]]],
    ) -> tuple[int, int]:
        """Compute live shared-storage bytes and group count under ``_state_lock``.

        Active and sealing files are excluded from ``scanned_sizes`` so bytes
        written during concurrent ``pwrite_all()`` calls are never double-counted
        against ``_reserved_disk_bytes`` or ``state.accounted_bytes``.
        """
        active_states = list(self._active.values()) + list(self._sealing.values())
        active_names = {os.path.basename(state.path) for state in active_states}
        sealed_bytes = 0
        sealed_count = 0
        for name, size in scanned_sizes.items():
            if name not in active_names:
                sealed_bytes += size
                sealed_count += 1

        known_gids = {gid for gid, _ in known_shared}
        for gid, (path, _) in known_shared:
            name = os.path.basename(path)
            if name not in scanned_sizes and name not in active_names:
                self._sealed_shared_paths.pop(gid, None)

        # Include groups that finished sealing after scandir started and were
        # therefore absent from scanned_sizes.
        for gid, (path, total_nbytes) in self._sealed_shared_paths.items():
            if gid not in known_gids:
                name = os.path.basename(path)
                if name not in scanned_sizes and name not in active_names:
                    sealed_bytes += total_nbytes
                    sealed_count += 1

        active_bytes = sum(state.accounted_bytes for state in active_states)
        live_bytes = sealed_bytes + active_bytes
        live_files = sealed_count + len(active_states)
        self._approx_disk_bytes = live_bytes
        return live_bytes, live_files

    def _refresh_shared_usage_sync(self) -> tuple[int, int]:
        with self._state_lock:
            known_shared = list(self._sealed_shared_paths.items())
        scanned_sizes = self._scan_dir_usage()
        with self._state_lock:
            return self._reconcile_shared_usage_locked(scanned_sizes, known_shared)

    def _reserve_disk_quota(
        self, incoming_bytes: int, *, wait_timeout_s: float = 0.0
    ) -> int:
        """Reserve ``incoming_bytes`` against ``max_disk_bytes``.

        When ``wait_timeout_s > 0`` and disk space is transiently full, blocks
        until consumption or abort frees space (or the deadline elapses) so
        healthy groups experience backpressure instead of immediate voiding.
        """
        max_disk = self._config.max_disk_bytes
        if max_disk <= 0 or incoming_bytes <= 0:
            return 0
        if incoming_bytes > max_disk:
            raise OSError(
                f"Payload disk offload quota exceeded on server "
                f"{self._server_index}: single write of {incoming_bytes} bytes "
                f"exceeds max_disk_bytes={max_disk}."
            )
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        while True:
            with self._state_lock:
                if self._closed:
                    return 0
                projected = (
                    self._approx_disk_bytes + self._reserved_disk_bytes + incoming_bytes
                )
                if projected <= max_disk:
                    self._reserved_disk_bytes += incoming_bytes
                    return incoming_bytes
                if not self._config.shared_storage:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise OSError(
                            f"Payload disk offload quota exceeded on server "
                            f"{self._server_index}: {self._approx_disk_bytes} live + "
                            f"{self._reserved_disk_bytes} reserved + {incoming_bytes} "
                            f"incoming > max_disk_bytes={max_disk}."
                        )
                    self._quota_cond.wait(timeout=min(remaining, 0.25))
                    continue
                known_shared = list(self._sealed_shared_paths.items())

            # Shared storage: actors may have unlinked sealed files directly
            # without notifying this server, so rescan sealed files while
            # keeping active writes accounted via state.accounted_bytes +
            # _reserved_disk_bytes.
            scanned_sizes = self._scan_dir_usage()
            with self._state_lock:
                if self._closed:
                    return 0
                actual_bytes, _ = self._reconcile_shared_usage_locked(
                    scanned_sizes, known_shared
                )
                projected = actual_bytes + self._reserved_disk_bytes + incoming_bytes
                if projected <= max_disk:
                    self._reserved_disk_bytes += incoming_bytes
                    return incoming_bytes
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise OSError(
                        f"Payload disk offload quota exceeded on server "
                        f"{self._server_index}: {actual_bytes} live + "
                        f"{self._reserved_disk_bytes} reserved + {incoming_bytes} "
                        f"incoming > max_disk_bytes={max_disk}."
                    )
                self._quota_cond.wait(timeout=min(remaining, 0.25))

    def _write_blobs_locked(
        self,
        state: _ActiveGroupFile,
        group_id: int,
        blobs: dict[str, bytes | bytearray | memoryview | torch.Tensor],
    ) -> tuple[dict[str, BlobRef], int, int]:
        """Append ``blobs`` to an open ``state`` while holding ``state.lock``."""
        assert state.fd is not None
        refs: dict[str, BlobRef] = {}
        written_total = 0
        new_blob_count = 0
        for key, value in blobs.items():
            existing = state.entries.get(key)
            if existing is not None:
                if key.startswith("img:"):
                    refs[key] = existing
                    continue
                raise ValueError(
                    f"Duplicate offloaded blob key {key!r} in group {group_id}."
                )

            if isinstance(value, torch.Tensor):
                if value.device.type != "cpu":
                    raise ValueError(
                        f"Offloaded tensor {key!r} must live on CPU, "
                        f"got device {value.device}."
                    )
                dtype_name = _BlobCodecHelper.dtype_name(value.dtype)
                shape = tuple(int(dim) for dim in value.shape)
                raw_owner, raw_view = _BlobCodecHelper.tensor_to_byte_view(value)
                kind: Literal["bytes", "tensor"] = "tensor"
            else:
                dtype_name = None
                shape = None
                raw_owner = None
                mv = memoryview(value)
                raw_view = mv.cast("B") if mv.c_contiguous else memoryview(mv.tobytes())
                kind = "bytes"

            write_view, codec_name, raw_nbytes, owner = _BlobCodecHelper.compress_view(
                raw_view, self._codec_provider
            )
            try:
                start_offset = state.offset
                stored_nbytes = len(write_view)
                if stored_nbytes > 0:
                    _BlobCodecHelper.pwrite_all(state.fd, start_offset, write_view)
                state.offset += stored_nbytes
                ref = BlobRef(
                    key=key,
                    offset=start_offset,
                    nbytes=stored_nbytes,
                    kind=kind,
                    dtype=dtype_name,
                    shape=shape,
                    codec=codec_name,
                    raw_nbytes=raw_nbytes,
                )
                state.entries[key] = ref
                refs[key] = ref
                written_total += stored_nbytes
                new_blob_count += 1
            finally:
                del owner
                del raw_owner
        return refs, written_total, new_blob_count

    def write_blobs_sync(
        self,
        group_id: int,
        blobs: dict[str, bytes | bytearray | memoryview | torch.Tensor],
        *,
        wait_timeout_s: float = 0.0,
    ) -> Optional[dict[str, BlobRef]]:
        """Synchronously append ``blobs`` to ``group_id``'s offload file.

        Returns ``None`` if the group was already aborted or the store is
        closed, allowing the caller to drop late writes cleanly.
        """
        if not blobs:
            return {}
        incoming_bytes = sum(blob_nbytes(value) for value in blobs.values())
        reserved = self._reserve_disk_quota(
            incoming_bytes, wait_timeout_s=wait_timeout_s
        )
        try:
            state = self._get_or_create_active(group_id)
            if state is None:
                return None

            refs: dict[str, BlobRef] = {}
            written_total = 0
            new_blob_count = 0

            with state.lock:
                if state.aborted or state.sealed:
                    return None
                if state.fd is None:
                    state.fd = os.open(
                        state.write_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600
                    )

                try:
                    refs, written_total, new_blob_count = self._write_blobs_locked(
                        state, group_id, blobs
                    )
                finally:
                    if written_total > 0 or new_blob_count > 0:
                        with self._state_lock:
                            state.accounted_bytes += written_total
                            self._approx_disk_bytes += written_total
                            self._offloaded_bytes_total += written_total
                            self._offloaded_blobs_count += new_blob_count
                            self._step_offloaded_bytes += written_total
                            self._step_offloaded_blobs += new_blob_count
            return refs
        finally:
            if reserved > 0:
                with self._state_lock:
                    self._reserved_disk_bytes = max(
                        0, self._reserved_disk_bytes - reserved
                    )
                    self._quota_cond.notify_all()

    async def write_blobs(
        self,
        group_id: int,
        blobs: dict[str, bytes | bytearray | memoryview | torch.Tensor],
        *,
        wait_timeout_s: float = 0.0,
    ) -> Optional[dict[str, BlobRef]]:
        """Append ``blobs`` off the asyncio event loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.write_blobs_sync(
                group_id, blobs, wait_timeout_s=wait_timeout_s
            ),
        )

    def write_part_sync(
        self,
        group_id: int,
        part_record: dict[str, Any],
        blobs: Optional[
            dict[str, bytes | bytearray | memoryview | torch.Tensor]
        ] = None,
        *,
        wait_timeout_s: float = 0.0,
    ) -> Optional[dict[str, BlobRef]]:
        """Append ``blobs`` and one framed ``PayloadPart`` record to a persistent archive.

        Used when ``persist_ready_groups=True`` so every turn lands in the
        group's self-contained ``.rgrp.tmp`` file with O(1) memory retention on
        the session server.
        """
        part_bytes = _BlobCodecHelper.encode_frame(part_record)
        blob_total = sum(blob_nbytes(v) for v in blobs.values()) if blobs else 0
        incoming_bytes = blob_total + len(part_bytes)
        reserved = self._reserve_disk_quota(
            incoming_bytes, wait_timeout_s=wait_timeout_s
        )
        try:
            state = self._get_or_create_active(group_id)
            if state is None:
                return None

            refs: dict[str, BlobRef] = {}
            written_total = 0
            new_blob_count = 0

            with state.lock:
                if state.aborted or state.sealed:
                    return None
                if state.fd is None:
                    state.fd = os.open(
                        state.write_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600
                    )

                try:
                    if blobs:
                        refs, written_total, new_blob_count = self._write_blobs_locked(
                            state, group_id, blobs
                        )
                    part_offset = state.offset
                    part_len = len(part_bytes)
                    if part_len > 0:
                        _BlobCodecHelper.pwrite_all(
                            state.fd, part_offset, memoryview(part_bytes)
                        )
                    state.offset += part_len
                    state.part_spans.append((part_offset, part_len))
                    written_total += part_len
                finally:
                    if written_total > 0 or new_blob_count > 0:
                        with self._state_lock:
                            state.accounted_bytes += written_total
                            self._approx_disk_bytes += written_total
                            self._offloaded_bytes_total += written_total
                            self._offloaded_blobs_count += new_blob_count
                            self._step_offloaded_bytes += written_total
                            self._step_offloaded_blobs += new_blob_count
            return refs
        finally:
            if reserved > 0:
                with self._state_lock:
                    self._reserved_disk_bytes = max(
                        0, self._reserved_disk_bytes - reserved
                    )
                    self._quota_cond.notify_all()

    async def write_part(
        self,
        group_id: int,
        part_record: dict[str, Any],
        blobs: Optional[
            dict[str, bytes | bytearray | memoryview | torch.Tensor]
        ] = None,
        *,
        wait_timeout_s: float = 0.0,
    ) -> Optional[dict[str, BlobRef]]:
        """Append ``blobs`` and a ``PayloadPart`` record off the event loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.write_part_sync(
                group_id, part_record, blobs, wait_timeout_s=wait_timeout_s
            ),
        )

    def seal_group_sync(
        self,
        group_id: int,
        *,
        finalize_part: Optional[PayloadPart] = None,
    ) -> Optional[tuple[str, bool]]:
        """Flush and close ``group_id``'s file and return ``(locator, shared)``.

        When ``finalize_part`` is provided (``persist_ready_groups=True``),
        appends the finalize part, archive manifest, and fixed magic footer,
        then atomically renames ``.rgrp.tmp`` to ``.rgrp`` so interrupted
        writes never look complete on restart. Returns ``None`` in ephemeral
        mode when no blobs were offloaded for ``group_id``.
        """
        with self._state_lock:
            state = self._active.pop(group_id, None)
            if state is None and finalize_part is not None:
                if self._closed or group_id in self._aborted:
                    return None
                filename = (
                    f"g_{time.time_ns():020d}_s{self._server_index}_"
                    f"g{group_id}_{uuid.uuid4().hex[:8]}.rgrp"
                )
                final_path = os.path.join(self._root_dir, filename)
                state = _ActiveGroupFile(
                    group_id=group_id,
                    path=final_path,
                    tmp_path=f"{final_path}.tmp",
                )
            if state is not None:
                self._sealing[group_id] = state
        if state is None:
            return None

        try:
            with state.lock:
                if state.aborted:
                    freed = self._close_and_unlink_active(state)
                    with self._state_lock:
                        self._sealing.pop(group_id, None)
                        if freed > 0:
                            self._approx_disk_bytes = max(
                                0, self._approx_disk_bytes - freed
                            )
                            self._quota_cond.notify_all()
                    return None

                if finalize_part is not None:
                    # Append finalize part + self-describing manifest + footer
                    # into .rgrp.tmp, close, and atomically rename to .rgrp.
                    if state.fd is None:
                        state.fd = os.open(
                            state.write_path,
                            os.O_CREAT | os.O_WRONLY | os.O_TRUNC,
                            0o600,
                        )
                    extra_written = 0
                    try:
                        fin_bytes = _BlobCodecHelper.encode_frame(
                            encode_part_record(finalize_part)
                        )
                        fin_offset = state.offset
                        if fin_bytes:
                            _BlobCodecHelper.pwrite_all(
                                state.fd, fin_offset, memoryview(fin_bytes)
                            )
                        state.offset += len(fin_bytes)
                        state.part_spans.append((fin_offset, len(fin_bytes)))
                        extra_written += len(fin_bytes)

                        manifest_dict = {
                            "version": _ARCHIVE_FORMAT_VERSION,
                            "group_id": int(group_id),
                            "part_spans": [list(span) for span in state.part_spans],
                            "entries": {
                                key: {
                                    "key": ref.key,
                                    "offset": ref.offset,
                                    "nbytes": ref.nbytes,
                                    "kind": ref.kind,
                                    "dtype": ref.dtype,
                                    "shape": (
                                        list(ref.shape)
                                        if ref.shape is not None
                                        else None
                                    ),
                                    "codec": ref.codec,
                                    "raw_nbytes": ref.raw_nbytes,
                                }
                                for key, ref in state.entries.items()
                            },
                        }
                        manifest_bytes = _BlobCodecHelper.encode_frame(manifest_dict)
                        manifest_offset = state.offset
                        _BlobCodecHelper.pwrite_all(
                            state.fd, manifest_offset, memoryview(manifest_bytes)
                        )
                        state.offset += len(manifest_bytes)
                        extra_written += len(manifest_bytes)

                        footer = _ARCHIVE_FOOTER_STRUCT.pack(
                            _ARCHIVE_MAGIC, manifest_offset, len(manifest_bytes)
                        )
                        _BlobCodecHelper.pwrite_all(
                            state.fd, state.offset, memoryview(footer)
                        )
                        state.offset += len(footer)
                        extra_written += len(footer)

                        os.close(state.fd)
                        state.fd = None
                        os.replace(state.write_path, state.path)
                        state.tmp_path = None
                        state.sealed = True
                    except BaseException:
                        freed = self._close_and_unlink_active(state)
                        with self._state_lock:
                            self._sealing.pop(group_id, None)
                            if freed > 0:
                                self._approx_disk_bytes = max(
                                    0, self._approx_disk_bytes - freed
                                )
                                self._quota_cond.notify_all()
                        raise
                    if extra_written > 0:
                        with self._state_lock:
                            state.accounted_bytes += extra_written
                            self._approx_disk_bytes += extra_written
                            self._offloaded_bytes_total += extra_written
                            self._step_offloaded_bytes += extra_written
                else:
                    if state.fd is not None:
                        os.close(state.fd)
                        state.fd = None
                    state.sealed = True
                    if not state.entries:
                        freed = self._close_and_unlink_active(state)
                        with self._state_lock:
                            self._sealing.pop(group_id, None)
                            if freed > 0:
                                self._approx_disk_bytes = max(
                                    0, self._approx_disk_bytes - freed
                                )
                                self._quota_cond.notify_all()
                        return None

                total_nbytes = state.accounted_bytes
                entries = dict(state.entries)
                path = state.path

                if not self._config.shared_storage:
                    try:
                        if self._get_base_url is None:
                            raise RuntimeError(
                                "Local-disk payload disk offloading "
                                "(shared_storage=False) requires get_base_url so "
                                "actors can fetch blobs via HTTP."
                            )
                        base_url = self._get_base_url().rstrip("/")
                    except BaseException:
                        freed = self._close_and_unlink_active(state)
                        with self._state_lock:
                            self._sealing.pop(group_id, None)
                            if freed > 0:
                                self._approx_disk_bytes = max(
                                    0, self._approx_disk_bytes - freed
                                )
                                self._quota_cond.notify_all()
                        raise
                    token = uuid.uuid4().hex
                    entry = _ServedGroupEntry(
                        group_id=group_id,
                        token=token,
                        path=path,
                        entries=entries,
                        total_nbytes=total_nbytes,
                    )
                else:
                    base_url = ""
                    token = ""
                    entry = None

                cancelled = False
                with self._state_lock:
                    if self._closed or group_id in self._aborted:
                        cancelled = True
                    elif self._config.shared_storage:
                        self._sealing.pop(group_id, None)
                        self._sealed_shared_paths[group_id] = (path, total_nbytes)
                        # Bound tracking map in case actors unlink files directly.
                        while len(self._sealed_shared_paths) > self.MAX_ABORTED_HISTORY:
                            oldest_gid = next(iter(self._sealed_shared_paths))
                            self._sealed_shared_paths.pop(oldest_gid, None)
                        return Path(path).as_uri(), True
                    else:
                        assert entry is not None
                        self._sealing.pop(group_id, None)
                        self._served[token] = entry
                        self._group_tokens[group_id] = token
                        return f"{base_url}/payload-blobs/{token}", False

                if cancelled:
                    freed = self._close_and_unlink_active(state)
                    with self._state_lock:
                        self._sealing.pop(group_id, None)
                        if freed > 0:
                            self._approx_disk_bytes = max(
                                0, self._approx_disk_bytes - freed
                            )
                            self._quota_cond.notify_all()
                    return None
        finally:
            with self._state_lock:
                if self._sealing.get(group_id) is state:
                    self._sealing.pop(group_id, None)

    async def seal_group(
        self,
        group_id: int,
        *,
        finalize_part: Optional[PayloadPart] = None,
    ) -> Optional[tuple[str, bool]]:
        """Seal ``group_id`` off the asyncio event loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.seal_group_sync(group_id, finalize_part=finalize_part),
        )

    def _close_and_unlink_active(self, state: _ActiveGroupFile) -> int:
        if state.fd is not None:
            try:
                os.close(state.fd)
            except OSError:
                pass
            state.fd = None
        removed = unlink_offload_file(state.write_path)
        if state.tmp_path is not None and state.write_path != state.path:
            removed = unlink_offload_file(state.path) or removed
        if not removed:
            return 0
        freed = state.accounted_bytes
        state.accounted_bytes = 0
        return freed

    def abort_group_sync(self, group_id: int) -> None:
        """Mark ``group_id`` aborted and immediately unlink any active/sealed file."""
        with self._state_lock:
            self._aborted[group_id] = None
            self._aborted.move_to_end(group_id)
            while len(self._aborted) > self.MAX_ABORTED_HISTORY:
                self._aborted.popitem(last=False)
            active_state = self._active.pop(group_id, None)
            if active_state is not None:
                self._sealing[group_id] = active_state
            token = self._group_tokens.pop(group_id, None)
            served_entry = self._served.pop(token, None) if token is not None else None
            shared_path = self._sealed_shared_paths.pop(group_id, None)

        freed_bytes = 0
        try:
            if active_state is not None:
                with active_state.lock:
                    active_state.aborted = True
                    freed_bytes += self._close_and_unlink_active(active_state)
            if served_entry is not None:
                if unlink_offload_file(served_entry.path):
                    freed_bytes += served_entry.total_nbytes
            if shared_path is not None:
                file_path, file_nbytes = shared_path
                if unlink_offload_file(file_path):
                    freed_bytes += file_nbytes
        finally:
            with self._state_lock:
                if (
                    active_state is not None
                    and self._sealing.get(group_id) is active_state
                ):
                    self._sealing.pop(group_id, None)
                if freed_bytes > 0:
                    self._approx_disk_bytes = max(
                        0, self._approx_disk_bytes - freed_bytes
                    )
                    self._quota_cond.notify_all()

    async def abort_group(self, group_id: int) -> None:
        """Abort ``group_id`` and unlink any offloaded file off the event loop."""
        # Record aborted synchronously first so any concurrent coroutine sees it
        # before the background thread runs.
        with self._state_lock:
            self._aborted[group_id] = None
            self._aborted.move_to_end(group_id)
            while len(self._aborted) > self.MAX_ABORTED_HISTORY:
                self._aborted.popitem(last=False)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self.abort_group_sync, group_id)

    def _read_served_sync(
        self,
        token: str,
        *,
        keys: Optional[list[str]],
        slices: Optional[dict[str, tuple[int, int]]],
        consume: bool,
    ) -> dict[str, Any]:
        with self._state_lock:
            entry = self._served.get(token)
        if entry is None:
            raise KeyError(f"Offloaded blob token {token!r} not found.")

        selected_keys = list(entry.entries.keys()) if keys is None else list(keys)
        _BlobCodecHelper.validate_read_request(
            entry.entries, selected_keys, slices, group_id=entry.group_id
        )

        if consume:
            with self._state_lock:
                popped = self._served.pop(token, None)
                if popped is not None:
                    self._group_tokens.pop(popped.group_id, None)
            if popped is None:
                raise KeyError(f"Offloaded blob token {token!r} not found.")
            entry = popped

        result_tensors: dict[str, torch.Tensor] = {}
        try:
            fd = os.open(entry.path, os.O_RDONLY)
            try:
                for key in selected_keys:
                    ref = entry.entries[key]
                    item_slice = slices.get(key) if slices else None
                    result_tensors[key] = _BlobCodecHelper.read_ref_as_tensor(
                        fd,
                        ref,
                        item_slice=item_slice,
                        codec_cache=self._decode_codec_cache,
                        codec_cache_lock=self._decode_codec_lock,
                    )
            finally:
                os.close(fd)
        finally:
            if consume:
                if unlink_offload_file(entry.path):
                    with self._state_lock:
                        self._approx_disk_bytes = max(
                            0, self._approx_disk_bytes - entry.total_nbytes
                        )
                        self._quota_cond.notify_all()

        return {"group_id": entry.group_id, "blobs": result_tensors}

    async def handle_http_get(
        self,
        token: str,
        *,
        keys: Optional[list[str]] = None,
        slices: Optional[dict[str, tuple[int, int]]] = None,
        consume: bool = True,
    ) -> dict[str, Any]:
        """Serve offloaded blobs as a raw ``torch.Tensor`` dict over HTTP transport."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self._read_served_sync(
                token, keys=keys, slices=slices, consume=consume
            ),
        )

    def _delete_served_sync(self, token: str) -> bool:
        with self._state_lock:
            entry = self._served.pop(token, None)
            if entry is not None:
                self._group_tokens.pop(entry.group_id, None)
        if entry is None:
            return False
        deleted = unlink_offload_file(entry.path)
        if deleted:
            with self._state_lock:
                self._approx_disk_bytes = max(
                    0, self._approx_disk_bytes - entry.total_nbytes
                )
                self._quota_cond.notify_all()
        return deleted

    async def handle_http_delete(self, token: str) -> bool:
        """Idempotently unlink a local-disk offloaded group file."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._delete_served_sync, token
        )

    def stats(self) -> dict[str, int]:
        """Return cumulative offload counters and live disk/group gauges."""
        shared_usage: Optional[tuple[int, int]] = None
        if self._config.shared_storage:
            shared_usage = self._refresh_shared_usage_sync()
        with self._state_lock:
            if shared_usage is not None:
                disk_bytes, active_groups = shared_usage
            else:
                disk_bytes = self._approx_disk_bytes
                active_groups = (
                    len(self._active) + len(self._sealing) + len(self._served)
                )
            return {
                "offloaded_bytes_total": self._offloaded_bytes_total,
                "offloaded_blobs_count": self._offloaded_blobs_count,
                "offloaded_disk_bytes": disk_bytes,
                "offloaded_groups_active": active_groups,
            }

    def collect_metrics_sync(self) -> dict[str, int]:
        """Drain per-step offload counters and sample live disk/group gauges."""
        shared_usage: Optional[tuple[int, int]] = None
        if self._config.shared_storage:
            shared_usage = self._refresh_shared_usage_sync()
        with self._state_lock:
            step_bytes = self._step_offloaded_bytes
            step_blobs = self._step_offloaded_blobs
            self._step_offloaded_bytes = 0
            self._step_offloaded_blobs = 0
            if shared_usage is not None:
                disk_bytes, active_groups = shared_usage
            else:
                disk_bytes = self._approx_disk_bytes
                active_groups = (
                    len(self._active) + len(self._sealing) + len(self._served)
                )
            return {
                "offloaded_bytes": step_bytes,
                "offloaded_blobs_count": step_blobs,
                "offloaded_disk_bytes": disk_bytes,
                "offloaded_groups_active": active_groups,
            }

    async def collect_metrics(self) -> dict[str, int]:
        """Asynchronously drain per-step counters and sample live gauges."""
        if self._config.shared_storage:
            with self._state_lock:
                closed = self._closed
            if not closed:
                loop = asyncio.get_running_loop()
                try:
                    return await loop.run_in_executor(
                        self._executor, self.collect_metrics_sync
                    )
                except RuntimeError:
                    with self._state_lock:
                        if not self._closed:
                            raise
            with self._state_lock:
                step_bytes = self._step_offloaded_bytes
                step_blobs = self._step_offloaded_blobs
                self._step_offloaded_bytes = 0
                self._step_offloaded_blobs = 0
                return {
                    "offloaded_bytes": step_bytes,
                    "offloaded_blobs_count": step_blobs,
                    "offloaded_disk_bytes": 0,
                    "offloaded_groups_active": 0,
                }
        return self.collect_metrics_sync()

    def close(self) -> None:
        """Close all open files, stop the I/O thread pool, and clean up temporary files.

        In ephemeral mode (``persist_ready_groups=False``), removes the server's
        isolated offload directory. In persistent mode
        (``persist_ready_groups=True``), removes only unsealed in-flight
        ``.rgrp.tmp`` files so sealed ready-group archives survive restarts.
        """
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            active_states = list(self._active.values()) + list(self._sealing.values())
            self._active.clear()
            self._sealing.clear()
            self._served.clear()
            self._group_tokens.clear()
            self._sealed_shared_paths.clear()
            self._quota_cond.notify_all()

        self._executor.shutdown(wait=True, cancel_futures=False)
        for state in active_states:
            with state.lock:
                state.aborted = True
                self._close_and_unlink_active(state)
        if not self._config.persist_ready_groups:
            shutil.rmtree(self._root_dir, ignore_errors=True)
            with contextlib.suppress(OSError):
                os.rmdir(os.path.dirname(self._root_dir))

    async def aclose(self) -> None:
        """Asynchronously shut down the store without blocking the event loop."""
        await asyncio.to_thread(self.close)


class PayloadBlobClientPool:
    """Actor-side synchronous reader and pooled HTTP client for offloaded blobs."""

    def __init__(self, *, timeout_s: float = 120.0) -> None:
        self._timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._clients: dict[str, SyncHTTPClient] = {}
        self._codec_cache: dict[str, TensorCodecProvider] = {}
        self._codec_cache_lock = threading.Lock()

    def _get_client(self, base_url: str) -> SyncHTTPClient:
        with self._lock:
            client = self._clients.get(base_url)
            if client is None:
                from rlinf.scheduler.connection.http import HTTPClient

                client = HTTPClient(
                    base_url,
                    transport="auto",
                    timeout_s=self._timeout_s,
                ).sync()
                self._clients[base_url] = client
            return client

    def read_manifest(
        self,
        manifest: OffloadedBlobManifest,
        *,
        keys: Optional[list[str]] = None,
        slices: Optional[dict[str, tuple[int, int]]] = None,
        consume: bool = True,
        timeout_s: Optional[float] = None,
    ) -> dict[str, bytes | torch.Tensor]:
        """Read all (or selected/sliced) blobs described by ``manifest``."""
        selected_keys = list(manifest.entries.keys()) if keys is None else list(keys)
        if not selected_keys:
            if consume:
                self.delete_locator(manifest.locator, timeout_s=timeout_s)
            return {}
        _BlobCodecHelper.validate_read_request(
            manifest.entries, selected_keys, slices, group_id=manifest.group_id
        )

        if manifest.shared:
            return self._read_shared_manifest(
                manifest, selected_keys=selected_keys, slices=slices, consume=consume
            )
        return self._read_http_manifest(
            manifest,
            selected_keys=selected_keys,
            explicit_keys=keys is not None,
            slices=slices,
            consume=consume,
            timeout_s=timeout_s,
        )

    def _read_shared_manifest(
        self,
        manifest: OffloadedBlobManifest,
        *,
        selected_keys: list[str],
        slices: Optional[dict[str, tuple[int, int]]],
        consume: bool,
    ) -> dict[str, bytes | torch.Tensor]:
        path = parse_file_locator(manifest.locator)
        restored: dict[str, bytes | torch.Tensor] = {}
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                for key in selected_keys:
                    ref = manifest.entries[key]
                    item_slice = slices.get(key) if slices else None
                    tensor = _BlobCodecHelper.read_ref_as_tensor(
                        fd,
                        ref,
                        item_slice=item_slice,
                        codec_cache=self._codec_cache,
                        codec_cache_lock=self._codec_cache_lock,
                    )
                    if ref.kind == "bytes":
                        restored[key] = (
                            tensor.numpy().tobytes() if tensor.numel() > 0 else b""
                        )
                    else:
                        restored[key] = tensor
            finally:
                os.close(fd)
        finally:
            if consume:
                unlink_offload_file(path)
        return restored

    def _read_http_manifest(
        self,
        manifest: OffloadedBlobManifest,
        *,
        selected_keys: list[str],
        explicit_keys: bool,
        slices: Optional[dict[str, tuple[int, int]]],
        consume: bool,
        timeout_s: Optional[float],
    ) -> dict[str, bytes | torch.Tensor]:
        base_url, path = _split_http_locator(manifest.locator)
        params: dict[str, str] = {"consume": "1" if consume else "0"}
        if explicit_keys:
            params["keys"] = json.dumps(selected_keys)
        if slices:
            params["slices"] = json.dumps(
                {k: [int(v[0]), int(v[1])] for k, v in slices.items()}
            )
        client = self._get_client(base_url)
        response = client.get(
            path,
            params=params,
            timeout_s=self._timeout_s if timeout_s is None else float(timeout_s),
        )
        raw_blobs = response["blobs"]
        restored: dict[str, bytes | torch.Tensor] = {}
        for key in selected_keys:
            ref = manifest.entries[key]
            value = raw_blobs[key]
            if ref.kind == "bytes":
                if isinstance(value, torch.Tensor):
                    restored[key] = (
                        value.numpy().tobytes() if value.numel() > 0 else b""
                    )
                else:
                    restored[key] = bytes(value)
            else:
                if not isinstance(value, torch.Tensor):
                    raise TypeError(
                        f"Expected torch.Tensor for offloaded key {key!r}, "
                        f"got {type(value).__name__}."
                    )
                restored[key] = value
        return restored

    def delete_locator(
        self, locator: Optional[str], *, timeout_s: Optional[float] = None
    ) -> None:
        """Delete a offloaded group file via ``file://`` or ``http://``."""
        if not locator:
            return
        if locator.startswith("file://"):
            unlink_offload_file(parse_file_locator(locator))
            return
        base_url, path = _split_http_locator(locator)
        client = self._get_client(base_url)
        client.delete(
            path,
            timeout_s=self._timeout_s if timeout_s is None else float(timeout_s),
        )

    def close(self) -> None:
        """Close all cached HTTP clients."""
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            try:
                client.close()
            except Exception as exc:
                logger.warning(f"Failed to close payload blob HTTP client: {exc!r}")


class AsyncPayloadBlobCleaner:
    """Async cleanup pool used by :class:`RolloutBufferWorker` on dropped groups."""

    def __init__(self, *, timeout_s: float = 30.0) -> None:
        self._timeout_s = float(timeout_s)
        self._clients: dict[str, HTTPClient] = {}

    def _get_client(self, base_url: str) -> HTTPClient:
        client = self._clients.get(base_url)
        if client is None:
            from rlinf.scheduler.connection.http import HTTPClient

            client = HTTPClient(
                base_url,
                transport="http-json",
                timeout_s=self._timeout_s,
            )
            self._clients[base_url] = client
        return client

    async def release_locator(
        self, blob_locator: Optional[str], *, timeout_s: Optional[float] = None
    ) -> None:
        """Release a dropped group's offloaded file without blocking the event loop."""
        if not blob_locator:
            return
        if blob_locator.startswith("file://"):
            path = parse_file_locator(blob_locator)

            def _unlink_with_visibility_check() -> None:
                removed = unlink_offload_file(path)
                if not removed and not os.path.isdir(os.path.dirname(path)):
                    logger.warning(
                        f"Shared offload directory {os.path.dirname(path)!r} is not "
                        f"visible on this node while releasing {blob_locator!r}; "
                        "mount session_server.disk_offload.dir on the driver/buffer "
                        "node as well as rollout and actor nodes."
                    )

            await asyncio.to_thread(_unlink_with_visibility_check)
            return
        base_url, path = _split_http_locator(blob_locator)
        client = self._get_client(base_url)
        await client.delete(
            path,
            timeout_s=self._timeout_s if timeout_s is None else float(timeout_s),
        )

    async def aclose(self) -> None:
        """Close all cached async HTTP clients."""
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            try:
                await client.close()
            except Exception as exc:
                logger.warning(
                    f"Failed to close async payload blob cleaner client: {exc!r}"
                )


def _apply_restored_blobs(
    payload: GroupPayload,
    restored: dict[str, bytes | torch.Tensor],
) -> GroupPayload:
    """Attach restored blob values back onto ``payload`` and its ``PayloadPart``s."""
    image_blobs = dict(payload.image_blobs) if payload.image_blobs else {}
    extra_blobs = dict(payload.extra_blobs) if payload.extra_blobs else {}
    parts_by_pos: Optional[dict[tuple[int, int], Any]] = None
    for key, value in restored.items():
        if key.startswith("img:"):
            if not isinstance(value, bytes):
                raise TypeError(
                    f"Expected bytes for offloaded image {key!r}, "
                    f"got {type(value).__name__}."
                )
            image_blobs[key[len("img:") :]] = value
        elif key.startswith("topk_ids:") or key.startswith("topk_logprobs:"):
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"Expected torch.Tensor for offloaded top-K table {key!r}, "
                    f"got {type(value).__name__}."
                )
            field_name, pos_spec = key.split(":", 1)
            traj_str, turn_str = pos_spec.split(":", 1)
            pos = (int(traj_str), int(turn_str))
            if parts_by_pos is None:
                parts_by_pos = {
                    (part.traj_index, part.turn_index): part
                    for part in payload.parts
                    if not part.last
                }
            target_part = parts_by_pos.get(pos)
            if target_part is None:
                raise KeyError(
                    f"Offloaded {field_name} for trajectory {pos[0]} turn {pos[1]} "
                    f"has no matching PayloadPart in group {payload.group_id}."
                )
            if field_name == "topk_ids":
                target_part.topk_ids = value.tolist()
            else:
                target_part.topk_logprobs = value.tolist()
        elif key.startswith("extra:"):
            extra_blobs[key[len("extra:") :]] = value
        else:
            extra_blobs[key] = value

    payload.image_blobs = image_blobs or None
    payload.extra_blobs = extra_blobs or None
    payload.offloaded_blobs = None
    return payload


def load_offloaded_blobs(
    payload: GroupPayload,
    *,
    client_pool: Optional[PayloadBlobClientPool] = None,
    consume: bool = True,
) -> GroupPayload:
    """Restore any offloaded blobs in ``payload`` back into ``image_blobs``, ``extra_blobs``, and top-K tables.

    Hot payloads (``payload.offloaded_blobs is None``) return immediately with
    zero overhead.
    """
    manifest = payload.offloaded_blobs
    if manifest is None:
        return payload

    owned_pool: Optional[PayloadBlobClientPool] = None
    pool = client_pool
    if pool is None:
        owned_pool = PayloadBlobClientPool()
        pool = owned_pool
    try:
        restored = pool.read_manifest(manifest, consume=consume)
    finally:
        if owned_pool is not None:
            owned_pool.close()

    return _apply_restored_blobs(payload, restored)


def load_group_archive(
    locator_or_path: str,
    *,
    client_pool: Optional[PayloadBlobClientPool] = None,
    consume: bool = True,
) -> GroupPayload:
    """Read a self-contained ``.rgrp`` group archive directly from shared storage.

    Used on actor consumption of groups restored across a process restart
    (``persist_ready_groups=True``). Decodes all ``PayloadPart`` frames and
    offloaded blobs from a single file descriptor without ``pickle``, then
    unlinks the archive when ``consume=True``.
    """
    from rlinf.workers.rollout.session_server.payload import GroupPayload

    path = (
        parse_file_locator(locator_or_path)
        if locator_or_path.startswith("file://")
        else os.path.abspath(locator_or_path)
    )
    codec_cache = client_pool._codec_cache if client_pool is not None else {}
    codec_cache_lock = (
        client_pool._codec_cache_lock if client_pool is not None else threading.Lock()
    )
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            file_size = os.fstat(fd).st_size
            footer_size = _ARCHIVE_FOOTER_STRUCT.size
            if file_size < footer_size:
                raise ValueError(
                    f"Group archive {path!r} is truncated ({file_size} bytes < "
                    f"footer size {footer_size})."
                )
            footer_bytes = (
                _BlobCodecHelper.pread_into_uint8(
                    fd, file_size - footer_size, footer_size
                )
                .numpy()
                .tobytes()
            )
            magic, manifest_offset, manifest_nbytes = _ARCHIVE_FOOTER_STRUCT.unpack(
                footer_bytes
            )
            if magic != _ARCHIVE_MAGIC:
                raise ValueError(
                    f"Group archive {path!r} has invalid magic {magic!r}, "
                    f"expected {_ARCHIVE_MAGIC!r}."
                )
            if (
                manifest_nbytes == 0
                or manifest_offset + manifest_nbytes > file_size - footer_size
            ):
                raise ValueError(
                    f"Group archive {path!r} has out-of-range manifest "
                    f"[{manifest_offset}:{manifest_offset + manifest_nbytes}] for "
                    f"file size {file_size}."
                )
            manifest_raw = _BlobCodecHelper.pread_into_uint8(
                fd, manifest_offset, manifest_nbytes
            )
            manifest = _BlobCodecHelper.decode_frame(manifest_raw)
            if (
                not isinstance(manifest, dict)
                or manifest.get("version") != _ARCHIVE_FORMAT_VERSION
            ):
                raise ValueError(
                    f"Group archive {path!r} has unsupported format version "
                    f"{manifest.get('version') if isinstance(manifest, dict) else None!r}."
                )

            group_id = int(manifest["group_id"])
            parts = []
            image_blobs: dict[str, bytes] = {}
            extra_blobs: dict[str, bytes | torch.Tensor] = {}
            for span in manifest["part_spans"]:
                part_offset, part_nbytes = int(span[0]), int(span[1])
                if part_offset < 0 or part_offset + part_nbytes > manifest_offset:
                    raise ValueError(
                        f"Group archive {path!r} has invalid part span "
                        f"[{part_offset}:{part_offset + part_nbytes}]."
                    )
                part_raw = _BlobCodecHelper.pread_into_uint8(
                    fd, part_offset, part_nbytes
                )
                part = _decode_part_record(_BlobCodecHelper.decode_frame(part_raw))
                if part.new_images:
                    image_blobs.update(part.new_images)
                    part.new_images = None
                if part.extra_blobs:
                    extra_blobs.update(part.extra_blobs)
                    part.extra_blobs = None
                parts.append(part)

            restored: dict[str, bytes | torch.Tensor] = {}
            for key, raw_ref in manifest["entries"].items():
                shape_raw = raw_ref.get("shape")
                ref = BlobRef(
                    key=str(raw_ref["key"]),
                    offset=int(raw_ref["offset"]),
                    nbytes=int(raw_ref["nbytes"]),
                    kind=raw_ref["kind"],
                    dtype=raw_ref.get("dtype"),
                    shape=(
                        tuple(int(d) for d in shape_raw)
                        if shape_raw is not None
                        else None
                    ),
                    codec=str(raw_ref.get("codec", "raw")),
                    raw_nbytes=(
                        int(raw_ref["raw_nbytes"])
                        if raw_ref.get("raw_nbytes") is not None
                        else None
                    ),
                )
                tensor = _BlobCodecHelper.read_ref_as_tensor(
                    fd,
                    ref,
                    codec_cache=codec_cache,
                    codec_cache_lock=codec_cache_lock,
                )
                if ref.kind == "bytes":
                    restored[key] = (
                        tensor.numpy().tobytes() if tensor.numel() > 0 else b""
                    )
                else:
                    restored[key] = tensor
        finally:
            os.close(fd)
    finally:
        if consume:
            unlink_offload_file(path)

    payload = GroupPayload(
        group_id=group_id,
        parts=parts,
        image_blobs=image_blobs or None,
        extra_blobs=extra_blobs or None,
    )
    return _apply_restored_blobs(payload, restored)

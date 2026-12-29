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

"""Data-plane disk offload writer and local HTTP blob server for SessionServerWorker."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Literal, Optional

import torch

from rlinf.workers.rollout.session_server.disk_store.format import (
    BlobCodec,
    BlobRef,
    DiskOffloadLayout,
    PayloadDiskOffloadConfig,
    PersistedGroupFiles,
    PersistedGroupHeader,
    SealedGroupResult,
    SkeletonCodec,
    blob_nbytes,
    unlink_offload_file,
)
from rlinf.workers.rollout.session_server.payload_schema import PayloadPart

if TYPE_CHECKING:
    from rlinf.scheduler.transport.compression import TensorCodecProvider

__all__ = ["PayloadDiskStore"]


@dataclass
class _ActiveGroupFile:
    """In-flight append state for one group's ``.rblob`` and optional ``.rskel`` files."""

    group_id: int
    path: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    fd: Optional[int] = None
    offset: int = 0
    accounted_bytes: int = 0
    entries: dict[str, BlobRef] = field(default_factory=dict)
    sealed: bool = False
    aborted: bool = False
    has_hot_offload: bool = False
    skeleton_tmp_path: Optional[str] = None
    skeleton_fd: Optional[int] = None
    skeleton_offset: int = 0
    skeleton_num_parts: int = 0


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
    one sequential ``.rblob`` file per group (plus an optional ``.rskel`` file when
    ``persist_completed_groups=True``), enforces optional disk quotas, and serves
    local-disk blobs directly through the session server's :class:`HTTPServer`
    when ``shared_storage=False``.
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

        self._config = config
        self._server_index = int(server_index)
        self._run_id = run_id or uuid.uuid4().hex[:12]
        self._get_base_url = get_base_url
        base_dir = os.path.abspath(config.offload_dir)
        if config.persist_completed_groups:
            self._root_dir = DiskOffloadLayout.inflight_server_dir(
                base_dir, self._run_id, self._server_index
            )
            self._committed_root = DiskOffloadLayout.committed_root(base_dir)
            self._committed_dir: Optional[str] = DiskOffloadLayout.committed_server_dir(
                base_dir, self._server_index
            )
        else:
            self._root_dir = DiskOffloadLayout.ephemeral_server_dir(
                base_dir, self._run_id, self._server_index
            )
            self._committed_root = ""
            self._committed_dir = None
            os.makedirs(self._root_dir, exist_ok=True)

        self._codec_provider = BlobCodec.create_codec_provider(
            config.compression, config.io_threads
        )
        # Keep blocking disk-quota writes isolated from space-freeing and
        # control operations (HTTP GET/DELETE, seal, abort, metrics) so full-disk
        # backpressure can never starve consumers or deadlock the pool.
        self._write_executor = ThreadPoolExecutor(
            max_workers=config.io_threads,
            thread_name_prefix=f"rlinf-disk-offload-write-{self._server_index}",
        )
        self._ctrl_executor = ThreadPoolExecutor(
            max_workers=config.io_threads,
            thread_name_prefix=f"rlinf-disk-offload-ctrl-{self._server_index}",
        )
        self._state_lock = threading.Lock()
        self._quota_cond = threading.Condition(self._state_lock)
        self._active: dict[int, _ActiveGroupFile] = {}
        self._sealing: dict[int, _ActiveGroupFile] = {}
        self._aborted: OrderedDict[int, None] = OrderedDict()
        self._served: dict[str, _ServedGroupEntry] = {}
        self._group_tokens: dict[int, str] = {}
        self._sealed_shared_paths: dict[int, tuple[str, int]] = {}
        self._persisted_blobs: dict[int, tuple[str, int]] = {}
        self._persisted_skeletons: OrderedDict[int, str] = OrderedDict()
        self._closed = False

        # Metrics and quota tracking.
        self._approx_disk_bytes = 0
        self._reserved_disk_bytes = 0
        self._shared_reconcile_gen = 0
        self._offloaded_bytes_total = 0
        self._offloaded_blobs_count = 0
        self._step_offloaded_bytes = 0
        self._step_offloaded_blobs = 0
        self._decode_codec_cache: dict[str, TensorCodecProvider] = {}
        self._decode_codec_lock = threading.Lock()
        if self._codec_provider is not None and not config.shared_storage:
            decode_provider = BlobCodec.create_codec_provider(
                config.compression, config.io_threads
            )
            if decode_provider is not None:
                self._decode_codec_cache[config.compression] = decode_provider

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
                stem = f"g_{group_id}_{uuid.uuid4().hex[:8]}"
                skeleton_tmp_path = (
                    os.path.join(self._root_dir, f"{stem}.rskel.tmp")
                    if self._config.persist_completed_groups
                    else None
                )
                state = _ActiveGroupFile(
                    group_id=group_id,
                    path=os.path.join(self._root_dir, f"{stem}.rblob"),
                    skeleton_tmp_path=skeleton_tmp_path,
                )
                self._active[group_id] = state
            return state

    def _refresh_persisted_usage_sync(self) -> tuple[int, int]:
        """Reconcile live persisted ``.rblob`` bytes owned by this server."""
        with self._state_lock:
            known = list(self._persisted_blobs.items())
        live_stats: dict[int, tuple[str, int]] = {}
        for gid, (path, _) in known:
            try:
                live_stats[gid] = (path, os.stat(path).st_size)
            except FileNotFoundError:
                continue
        with self._state_lock:
            for gid, (path, _) in known:
                current = self._persisted_blobs.get(gid)
                if current is None or current[0] != path:
                    continue
                refreshed = live_stats.get(gid)
                if refreshed is None:
                    self._persisted_blobs.pop(gid, None)
                else:
                    self._persisted_blobs[gid] = refreshed
            persisted_bytes = sum(size for _, size in self._persisted_blobs.values())
            served_bytes = sum(entry.total_nbytes for entry in self._served.values())
            active_states = list(self._active.values()) + list(self._sealing.values())
            active_bytes = sum(state.accounted_bytes for state in active_states)
            live_bytes = persisted_bytes + served_bytes + active_bytes
            live_groups = (
                len(self._persisted_blobs)
                + len(self._served)
                + sum(1 for state in active_states if state.accounted_bytes > 0)
            )
            self._approx_disk_bytes = live_bytes
            self._shared_reconcile_gen += 1
            return live_bytes, live_groups

    def _scan_dir_usage(self) -> dict[str, int]:
        sizes: dict[str, int] = {}
        try:
            with os.scandir(self._root_dir) as entries:
                for entry in entries:
                    if not entry.name.endswith(".rblob"):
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
        self._shared_reconcile_gen += 1
        return live_bytes, live_files

    def _refresh_shared_usage_sync(self) -> tuple[int, int]:
        with self._state_lock:
            known_shared = list(self._sealed_shared_paths.items())
        scanned_sizes = self._scan_dir_usage()
        with self._state_lock:
            return self._reconcile_shared_usage_locked(scanned_sizes, known_shared)

    def _reserve_disk_quota(
        self,
        incoming_bytes: int,
        *,
        wait_timeout_s: float = 0.0,
        group_id: Optional[int] = None,
    ) -> int:
        """Reserve ``incoming_bytes`` against ``max_disk_bytes``.

        When ``wait_timeout_s > 0`` and disk space is transiently full, blocks
        until consumption or abort frees space (or the deadline elapses) so
        healthy groups experience backpressure instead of immediate voiding.
        """
        max_disk = self._config.max_disk_bytes
        if max_disk <= 0 or incoming_bytes <= 0:
            return 0
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        while True:
            with self._state_lock:
                if self._closed or (group_id is not None and group_id in self._aborted):
                    return 0
                if incoming_bytes > max_disk:
                    raise OSError(
                        f"Payload disk offload quota exceeded on server "
                        f"{self._server_index}: single write of {incoming_bytes} bytes "
                        f"exceeds max_disk_bytes={max_disk}."
                    )
                projected = (
                    self._approx_disk_bytes + self._reserved_disk_bytes + incoming_bytes
                )
                if projected <= max_disk:
                    self._reserved_disk_bytes += incoming_bytes
                    return incoming_bytes
                if (
                    not self._config.shared_storage
                    and not self._config.persist_completed_groups
                ):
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

            # Reconcile externally unlinked files (actors on shared storage, or
            # RolloutBufferWorker cleanup when persist_completed_groups is enabled).
            if self._config.persist_completed_groups:
                actual_bytes, _ = self._refresh_persisted_usage_sync()
                with self._state_lock:
                    if self._closed or (
                        group_id is not None and group_id in self._aborted
                    ):
                        return 0
                    projected = (
                        actual_bytes + self._reserved_disk_bytes + incoming_bytes
                    )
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
                continue

            scanned_sizes = self._scan_dir_usage()
            with self._state_lock:
                if self._closed or (group_id is not None and group_id in self._aborted):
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
        *,
        reserved_to_release: int = 0,
    ) -> dict[str, BlobRef]:
        """Append ``blobs`` to an open ``state`` while holding ``state.lock``.

        Accounts every blob written even if a later blob in the same batch raises,
        and atomically swaps ``reserved_to_release`` for ``written_total`` under
        ``_state_lock`` to avoid a transient double-counting window.
        """
        assert state.fd is not None
        refs: dict[str, BlobRef] = {}
        written_total = 0
        new_blob_count = 0
        try:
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
                    dtype_name = BlobCodec.dtype_name(value.dtype)
                    shape = tuple(int(dim) for dim in value.shape)
                    raw_owner, raw_view = BlobCodec.tensor_to_byte_view(value)
                    kind: Literal["bytes", "tensor"] = "tensor"
                else:
                    dtype_name = None
                    shape = None
                    raw_owner = None
                    mv = memoryview(value)
                    raw_view = (
                        mv.cast("B") if mv.c_contiguous else memoryview(mv.tobytes())
                    )
                    kind = "bytes"

                write_view, codec_name, raw_nbytes, owner = BlobCodec.compress_view(
                    raw_view, self._codec_provider
                )
                try:
                    start_offset = state.offset
                    stored_nbytes = len(write_view)
                    if stored_nbytes > 0:
                        BlobCodec.pwrite_all(state.fd, start_offset, write_view)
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
            return refs
        finally:
            if written_total > 0 or new_blob_count > 0 or reserved_to_release > 0:
                with self._state_lock:
                    if written_total > 0 or new_blob_count > 0:
                        state.accounted_bytes += written_total
                        self._approx_disk_bytes += written_total
                        self._offloaded_bytes_total += written_total
                        self._offloaded_blobs_count += new_blob_count
                        self._step_offloaded_bytes += written_total
                        self._step_offloaded_blobs += new_blob_count
                    if reserved_to_release > 0:
                        self._reserved_disk_bytes = max(
                            0, self._reserved_disk_bytes - reserved_to_release
                        )
                        self._quota_cond.notify_all()

    def write_blobs_sync(
        self,
        group_id: int,
        blobs: dict[str, bytes | bytearray | memoryview | torch.Tensor],
        *,
        wait_timeout_s: float = 0.0,
        hot_offload: bool = True,
    ) -> Optional[dict[str, BlobRef]]:
        """Synchronously append ``blobs`` to ``group_id``'s offload file.

        Returns ``None`` if the group was already aborted or the store is
        closed, allowing the caller to drop late writes cleanly.
        """
        if not blobs:
            return {}
        incoming_bytes = sum(blob_nbytes(value) for value in blobs.values())
        reserved_held = self._reserve_disk_quota(
            incoming_bytes, wait_timeout_s=wait_timeout_s, group_id=group_id
        )
        try:
            state = self._get_or_create_active(group_id)
            if state is None:
                return None

            with state.lock:
                if state.aborted or state.sealed:
                    return None
                if state.fd is None:
                    os.makedirs(self._root_dir, exist_ok=True)
                    state.fd = os.open(
                        state.path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600
                    )
                if hot_offload:
                    state.has_hot_offload = True

                to_release = reserved_held
                reserved_held = 0
                return self._write_blobs_locked(
                    state, group_id, blobs, reserved_to_release=to_release
                )
        finally:
            if reserved_held > 0:
                with self._state_lock:
                    self._reserved_disk_bytes = max(
                        0, self._reserved_disk_bytes - reserved_held
                    )
                    self._quota_cond.notify_all()

    async def write_blobs(
        self,
        group_id: int,
        blobs: dict[str, bytes | bytearray | memoryview | torch.Tensor],
        *,
        wait_timeout_s: float = 0.0,
        hot_offload: bool = True,
    ) -> Optional[dict[str, BlobRef]]:
        """Append ``blobs`` off the asyncio event loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._write_executor,
            lambda: self.write_blobs_sync(
                group_id,
                blobs,
                wait_timeout_s=wait_timeout_s,
                hot_offload=hot_offload,
            ),
        )

    def append_persisted_part_sync(
        self,
        group_id: int,
        slim_part: PayloadPart,
        *,
        extra_blobs: Optional[
            dict[str, bytes | bytearray | memoryview | torch.Tensor]
        ] = None,
        wait_timeout_s: float = 0.0,
    ) -> bool:
        """Append any unoffloaded blobs to ``.rblob`` and write one ``.rskel`` frame.

        Reuses any :class:`BlobRef` already present in ``slim_part.offloaded_blobs``
        with zero duplicate blob writes.
        """
        if not self._config.persist_completed_groups:
            return False
        existing_refs = dict(slim_part.offloaded_blobs or {})
        blobs_to_write = (
            {
                key: value
                for key, value in extra_blobs.items()
                if key not in existing_refs
            }
            if extra_blobs
            else {}
        )
        incoming_bytes = sum(blob_nbytes(value) for value in blobs_to_write.values())
        reserved_held = (
            self._reserve_disk_quota(
                incoming_bytes, wait_timeout_s=wait_timeout_s, group_id=group_id
            )
            if incoming_bytes > 0
            else 0
        )
        try:
            state = self._get_or_create_active(group_id)
            if state is None:
                return False
            with state.lock:
                if state.aborted or state.sealed:
                    return False
                if blobs_to_write:
                    if state.fd is None:
                        os.makedirs(self._root_dir, exist_ok=True)
                        state.fd = os.open(
                            state.path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600
                        )
                    to_release = reserved_held
                    reserved_held = 0
                    new_refs = self._write_blobs_locked(
                        state, group_id, blobs_to_write, reserved_to_release=to_release
                    )
                    existing_refs.update(new_refs)
                slim_part.offloaded_blobs = existing_refs or None
                frame = SkeletonCodec.encode_part_frame(slim_part)
                assert state.skeleton_tmp_path is not None
                if state.skeleton_fd is None:
                    os.makedirs(self._root_dir, exist_ok=True)
                    state.skeleton_fd = os.open(
                        state.skeleton_tmp_path,
                        os.O_CREAT | os.O_WRONLY | os.O_TRUNC,
                        0o600,
                    )
                BlobCodec.pwrite_all(
                    state.skeleton_fd, state.skeleton_offset, memoryview(frame)
                )
                state.skeleton_offset += len(frame)
                state.skeleton_num_parts += 1
                return True
        finally:
            if reserved_held > 0:
                with self._state_lock:
                    self._reserved_disk_bytes = max(
                        0, self._reserved_disk_bytes - reserved_held
                    )
                    self._quota_cond.notify_all()

    async def append_persisted_part(
        self,
        group_id: int,
        slim_part: PayloadPart,
        *,
        extra_blobs: Optional[
            dict[str, bytes | bytearray | memoryview | torch.Tensor]
        ] = None,
        wait_timeout_s: float = 0.0,
    ) -> bool:
        """Append one group part's shadow ``.rblob`` / ``.rskel`` frame off-loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._write_executor,
            lambda: self.append_persisted_part_sync(
                group_id,
                slim_part,
                extra_blobs=extra_blobs,
                wait_timeout_s=wait_timeout_s,
            ),
        )

    def register_restored_blob_sync(
        self,
        group_id: int,
        blob_path: str,
        entries: dict[str, BlobRef],
        blob_nbytes: int,
    ) -> tuple[str, bool]:
        """Register a restored ``.rblob`` for lazy actor reads and disk quota tracking."""
        abs_path = os.path.abspath(blob_path)
        size = int(blob_nbytes)
        if self._config.shared_storage:
            with self._state_lock:
                self._persisted_blobs[group_id] = (abs_path, size)
                self._approx_disk_bytes += size
            return Path(abs_path).as_uri(), True
        if self._get_base_url is None:
            raise RuntimeError(
                "Local-disk restored blob serving (shared_storage=False) requires "
                "get_base_url so actors can fetch blobs via HTTP."
            )
        base_url = self._get_base_url().rstrip("/")
        token = uuid.uuid4().hex
        entry = _ServedGroupEntry(
            group_id=group_id,
            token=token,
            path=abs_path,
            entries=dict(entries),
            total_nbytes=size,
        )
        with self._state_lock:
            self._served[token] = entry
            self._group_tokens[group_id] = token
            self._approx_disk_bytes += size
        return f"{base_url}/payload-blobs/{token}", False

    async def register_restored_blob(
        self,
        group_id: int,
        blob_path: str,
        entries: dict[str, BlobRef],
        blob_nbytes: int,
    ) -> tuple[str, bool]:
        """Asynchronously register a restored ``.rblob`` off the event loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._ctrl_executor,
            lambda: self.register_restored_blob_sync(
                group_id, blob_path, entries, blob_nbytes
            ),
        )

    def _seal_persisted_locked(
        self,
        group_id: int,
        state: _ActiveGroupFile,
        finalize_part: PayloadPart,
        *,
        task_name: Optional[str],
        group_size: int,
        num_gen_tokens: int,
        num_generate_calls: int,
    ) -> Optional[SealedGroupResult]:
        """Atomically publish both ``.rblob`` (if non-empty) and ``.rskel`` to ``committed/``."""
        assert state.skeleton_tmp_path is not None
        assert self._committed_dir is not None

        has_blobs = bool(state.entries)
        serve_via_http = (
            has_blobs and state.has_hot_offload and not self._config.shared_storage
        )
        if serve_via_http and self._get_base_url is None:
            unlinked = self._close_and_unlink_active(state)
            with self._state_lock:
                self._finish_unlinked_active_locked(group_id, state, unlinked)
            raise RuntimeError(
                "Local-disk payload disk offloading "
                "(shared_storage=False) requires get_base_url so "
                "actors can fetch blobs via HTTP."
            )

        committed_blob_path: Optional[str] = None
        committed_skeleton_path: Optional[str] = None
        blob_relative_path: Optional[str] = None
        blob_nbytes = 0
        blob_locator: Optional[str] = None
        blob_shared = False
        served_entry: Optional[_ServedGroupEntry] = None

        try:
            os.makedirs(self._committed_dir, exist_ok=True)
            if has_blobs:
                committed_blob_path = os.path.join(
                    self._committed_dir, os.path.basename(state.path)
                )
                os.replace(state.path, committed_blob_path)
                blob_nbytes = state.accounted_bytes
                blob_relative_path = os.path.relpath(
                    committed_blob_path, self._committed_root
                )
                if serve_via_http:
                    assert self._get_base_url is not None
                    base_url = self._get_base_url().rstrip("/")
                    token = uuid.uuid4().hex
                    served_entry = _ServedGroupEntry(
                        group_id=group_id,
                        token=token,
                        path=committed_blob_path,
                        entries=dict(state.entries),
                        total_nbytes=blob_nbytes,
                    )
                    blob_locator = f"{base_url}/payload-blobs/{token}"
                    blob_shared = False
                elif state.has_hot_offload:
                    blob_locator = Path(committed_blob_path).as_uri()
                    blob_shared = True
            else:
                unlink_offload_file(state.path)

            clean_finalize = PayloadPart(
                group_id=finalize_part.group_id,
                traj_index=finalize_part.traj_index,
                turn_index=finalize_part.turn_index,
                input_ids=finalize_part.input_ids,
                output_ids=finalize_part.output_ids,
                logprobs=finalize_part.logprobs,
                version_start=finalize_part.version_start,
                weight_version=finalize_part.weight_version,
                finish_reason=finalize_part.finish_reason,
                prev_kept_len=finalize_part.prev_kept_len,
                last=True,
                rewards=finalize_part.rewards,
                verdicts=finalize_part.verdicts,
                verify=finalize_part.verify,
                prompt_tokens=finalize_part.prompt_tokens,
                image_hashes=finalize_part.image_hashes,
                prefix_len=finalize_part.prefix_len,
                offloaded_blobs=None,
                blob_locator=None,
                blob_shared=False,
            )
            finalize_frame = SkeletonCodec.encode_part_frame(clean_finalize)
            if state.skeleton_fd is None:
                os.makedirs(self._root_dir, exist_ok=True)
                state.skeleton_fd = os.open(
                    state.skeleton_tmp_path,
                    os.O_CREAT | os.O_WRONLY | os.O_TRUNC,
                    0o600,
                )
            BlobCodec.pwrite_all(
                state.skeleton_fd, state.skeleton_offset, memoryview(finalize_frame)
            )
            state.skeleton_offset += len(finalize_frame)
            state.skeleton_num_parts += 1

            header = PersistedGroupHeader(
                format_version=SkeletonCodec.FORMAT_VERSION,
                group_id=group_id,
                task_name=task_name,
                group_size=int(group_size),
                earliest_version=finalize_part.version_start,
                completion_version=finalize_part.weight_version,
                rewards=[float(r) for r in (finalize_part.rewards or [])],
                num_gen_tokens=int(num_gen_tokens),
                num_generate_calls=int(num_generate_calls),
                blob_filename=(
                    os.path.basename(committed_blob_path)
                    if committed_blob_path is not None
                    else None
                ),
                blob_nbytes=int(blob_nbytes),
                num_parts=state.skeleton_num_parts,
            )
            tail_bytes = SkeletonCodec.encode_header_and_footer(
                header, state.skeleton_offset
            )
            BlobCodec.pwrite_all(
                state.skeleton_fd, state.skeleton_offset, memoryview(tail_bytes)
            )
            os.close(state.skeleton_fd)
            state.skeleton_fd = None
            state.sealed = True

            skeleton_name = os.path.basename(state.skeleton_tmp_path)
            if skeleton_name.endswith(".tmp"):
                skeleton_name = skeleton_name[: -len(".tmp")]
            committed_skeleton_path = os.path.join(self._committed_dir, skeleton_name)
            os.replace(state.skeleton_tmp_path, committed_skeleton_path)
            skeleton_relative_path = os.path.relpath(
                committed_skeleton_path, self._committed_root
            )
        except BaseException:
            if committed_skeleton_path is not None:
                unlink_offload_file(committed_skeleton_path)
            blob_unlinked = committed_blob_path is not None and unlink_offload_file(
                committed_blob_path
            )
            active_unlinked = self._close_and_unlink_active(state)
            with self._state_lock:
                self._finish_unlinked_active_locked(
                    group_id, state, blob_unlinked or active_unlinked
                )
            raise

        cancelled = False
        reconcile_gen = 0
        with self._state_lock:
            self._sealing.pop(group_id, None)
            state.accounted_bytes = 0
            if self._closed or group_id in self._aborted:
                cancelled = True
                reconcile_gen = self._shared_reconcile_gen
            else:
                if served_entry is not None:
                    self._served[served_entry.token] = served_entry
                    self._group_tokens[group_id] = served_entry.token
                elif committed_blob_path is not None:
                    self._persisted_blobs[group_id] = (committed_blob_path, blob_nbytes)
                self._persisted_skeletons[group_id] = committed_skeleton_path
                self._persisted_skeletons.move_to_end(group_id)
                while len(self._persisted_skeletons) > self.MAX_ABORTED_HISTORY:
                    self._persisted_skeletons.popitem(last=False)
                return SealedGroupResult(
                    blob_locator=blob_locator,
                    blob_shared=blob_shared,
                    persisted_files=PersistedGroupFiles(
                        skeleton_relative_path=skeleton_relative_path,
                        blob_relative_path=blob_relative_path,
                        blob_nbytes=blob_nbytes,
                    ),
                )

        if cancelled:
            unlink_offload_file(committed_skeleton_path)
            if (
                committed_blob_path is not None
                and unlink_offload_file(committed_blob_path)
                and blob_nbytes > 0
            ):
                with self._state_lock:
                    if self._shared_reconcile_gen == reconcile_gen:
                        self._approx_disk_bytes = max(
                            0, self._approx_disk_bytes - blob_nbytes
                        )
                    self._quota_cond.notify_all()
        return None

    def seal_group_sync(
        self,
        group_id: int,
        *,
        finalize_part: Optional[PayloadPart] = None,
        task_name: Optional[str] = None,
        group_size: int = 0,
        num_gen_tokens: int = 0,
        num_generate_calls: int = 0,
    ) -> Optional[SealedGroupResult]:
        """Seal ``group_id``'s on-disk files atomically in one step.

        When ``persist_completed_groups=False``, closes ``.rblob`` and returns a
        :class:`SealedGroupResult` carrying ``(blob_locator, blob_shared)`` (or
        ``None`` for a pure-RAM hot group / aborted group). When
        ``persist_completed_groups=True``, requires ``finalize_part`` and
        atomically publishes both ``.rblob`` (if non-empty) and ``.rskel`` under
        ``committed/``, returning ``persisted_files`` alongside any hot-offload
        ``blob_locator``.
        """
        if self._config.persist_completed_groups and finalize_part is None:
            raise ValueError(
                "seal_group_sync requires finalize_part when "
                "persist_completed_groups=True."
            )
        with self._state_lock:
            state = self._active.pop(group_id, None)
            if state is not None:
                self._sealing[group_id] = state
        if state is None:
            return None

        try:
            with state.lock:
                if state.aborted:
                    unlinked = self._close_and_unlink_active(state)
                    with self._state_lock:
                        self._finish_unlinked_active_locked(group_id, state, unlinked)
                    return None

                if state.fd is not None:
                    os.close(state.fd)
                    state.fd = None

                if self._config.persist_completed_groups:
                    assert finalize_part is not None
                    return self._seal_persisted_locked(
                        group_id,
                        state,
                        finalize_part,
                        task_name=task_name,
                        group_size=group_size,
                        num_gen_tokens=num_gen_tokens,
                        num_generate_calls=num_generate_calls,
                    )

                state.sealed = True
                if not state.entries:
                    unlinked = self._close_and_unlink_active(state)
                    with self._state_lock:
                        self._finish_unlinked_active_locked(group_id, state, unlinked)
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
                        unlinked = self._close_and_unlink_active(state)
                        with self._state_lock:
                            self._finish_unlinked_active_locked(
                                group_id, state, unlinked
                            )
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
                        return SealedGroupResult(
                            blob_locator=Path(path).as_uri(),
                            blob_shared=True,
                        )
                    else:
                        assert entry is not None
                        self._sealing.pop(group_id, None)
                        self._served[token] = entry
                        self._group_tokens[group_id] = token
                        return SealedGroupResult(
                            blob_locator=f"{base_url}/payload-blobs/{token}",
                            blob_shared=False,
                        )

                if cancelled:
                    unlinked = self._close_and_unlink_active(state)
                    with self._state_lock:
                        self._finish_unlinked_active_locked(group_id, state, unlinked)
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
        task_name: Optional[str] = None,
        group_size: int = 0,
        num_gen_tokens: int = 0,
        num_generate_calls: int = 0,
    ) -> Optional[SealedGroupResult]:
        """Seal ``group_id`` off the asyncio event loop."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._ctrl_executor,
            lambda: self.seal_group_sync(
                group_id,
                finalize_part=finalize_part,
                task_name=task_name,
                group_size=group_size,
                num_gen_tokens=num_gen_tokens,
                num_generate_calls=num_generate_calls,
            ),
        )

    def _close_and_unlink_active(self, state: _ActiveGroupFile) -> bool:
        if state.fd is not None:
            try:
                os.close(state.fd)
            except OSError:
                pass
            state.fd = None
        if state.skeleton_fd is not None:
            try:
                os.close(state.skeleton_fd)
            except OSError:
                pass
            state.skeleton_fd = None
        if state.skeleton_tmp_path is not None:
            unlink_offload_file(state.skeleton_tmp_path)
        return unlink_offload_file(state.path)

    def _finish_unlinked_active_locked(
        self, group_id: int, state: _ActiveGroupFile, unlinked: bool
    ) -> None:
        """Atomically retire an unlinked active/sealing state under ``_state_lock``.

        Keeping ``state.accounted_bytes`` intact until this lock acquisition
        prevents a concurrent shared-usage reconcile from zeroing the file first
        and causing a double subtraction on ``_approx_disk_bytes``.
        """
        if self._sealing.get(group_id) is state:
            self._sealing.pop(group_id, None)
        freed = state.accounted_bytes
        if unlinked and freed > 0:
            state.accounted_bytes = 0
            self._approx_disk_bytes = max(0, self._approx_disk_bytes - freed)
            self._quota_cond.notify_all()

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
            persisted_blob = self._persisted_blobs.pop(group_id, None)
            persisted_skeleton = self._persisted_skeletons.pop(group_id, None)
            shared_gen = self._shared_reconcile_gen
            self._quota_cond.notify_all()

        active_unlinked = False
        served_freed = 0
        shared_freed = 0
        try:
            if active_state is not None:
                with active_state.lock:
                    active_state.aborted = True
                    active_unlinked = self._close_and_unlink_active(active_state)
            if served_entry is not None:
                if unlink_offload_file(served_entry.path):
                    served_freed += served_entry.total_nbytes
            if shared_path is not None:
                file_path, file_nbytes = shared_path
                if unlink_offload_file(file_path):
                    shared_freed += file_nbytes
            if persisted_blob is not None:
                file_path, file_nbytes = persisted_blob
                if unlink_offload_file(file_path):
                    shared_freed += file_nbytes
            if persisted_skeleton is not None:
                unlink_offload_file(persisted_skeleton)
        finally:
            with self._state_lock:
                if active_state is not None:
                    self._finish_unlinked_active_locked(
                        group_id, active_state, active_unlinked
                    )
                extra_freed = served_freed
                if shared_freed > 0 and self._shared_reconcile_gen == shared_gen:
                    extra_freed += shared_freed
                if extra_freed > 0:
                    self._approx_disk_bytes = max(
                        0, self._approx_disk_bytes - extra_freed
                    )
                if extra_freed > 0 or shared_freed > 0:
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
            self._quota_cond.notify_all()
            if self._closed:
                return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._ctrl_executor, self.abort_group_sync, group_id)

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
        BlobCodec.validate_read_request(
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
                    result_tensors[key] = BlobCodec.read_ref_as_tensor(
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
            self._ctrl_executor,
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
            self._ctrl_executor, self._delete_served_sync, token
        )

    def stats(self) -> dict[str, int]:
        """Return cumulative offload counters and live disk/group gauges."""
        reconciled_usage: Optional[tuple[int, int]] = None
        if self._config.persist_completed_groups:
            reconciled_usage = self._refresh_persisted_usage_sync()
        elif self._config.shared_storage:
            reconciled_usage = self._refresh_shared_usage_sync()
        with self._state_lock:
            if reconciled_usage is not None:
                disk_bytes, active_groups = reconciled_usage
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
        reconciled_usage: Optional[tuple[int, int]] = None
        if self._config.persist_completed_groups:
            reconciled_usage = self._refresh_persisted_usage_sync()
        elif self._config.shared_storage:
            reconciled_usage = self._refresh_shared_usage_sync()
        with self._state_lock:
            step_bytes = self._step_offloaded_bytes
            step_blobs = self._step_offloaded_blobs
            self._step_offloaded_bytes = 0
            self._step_offloaded_blobs = 0
            if reconciled_usage is not None:
                disk_bytes, active_groups = reconciled_usage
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
        if self._config.shared_storage or self._config.persist_completed_groups:
            with self._state_lock:
                closed = self._closed
            if not closed:
                loop = asyncio.get_running_loop()
                try:
                    return await loop.run_in_executor(
                        self._ctrl_executor, self.collect_metrics_sync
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
        """Close all open files, stop the I/O thread pools, and remove temporary files."""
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
            self._persisted_blobs.clear()
            self._persisted_skeletons.clear()
            self._quota_cond.notify_all()

        self._write_executor.shutdown(wait=True, cancel_futures=False)
        self._ctrl_executor.shutdown(wait=True, cancel_futures=False)
        for state in active_states:
            with state.lock:
                state.aborted = True
                self._close_and_unlink_active(state)
                state.accounted_bytes = 0
        with self._state_lock:
            self._approx_disk_bytes = 0
            self._reserved_disk_bytes = 0
        shutil.rmtree(self._root_dir, ignore_errors=True)
        with contextlib.suppress(OSError):
            os.rmdir(os.path.dirname(self._root_dir))

    async def aclose(self) -> None:
        """Asynchronously shut down the store without blocking the event loop."""
        await asyncio.to_thread(self.close)

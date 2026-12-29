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

"""Control-plane lease, durable index, recovery scan, and cleanup coordinator.

:class:`DiskOffloadCoordinator` is owned solely by the singleton
:class:`RolloutBufferWorker`. It coordinates directory-level metadata and
lifecycle over the same ``<disk_offload.dir>`` tree written by
:class:`PayloadDiskStore` inside each :class:`SessionServerWorker`:

- ``active.lock`` (POSIX ``flock``) and ``lease.json`` (cross-host heartbeat),
- ``owner.json`` (experiment ownership guard),
- ``buffer_state.json`` (atomic per-group tracking index),
- ``buffer_cursor.json`` (cumulative dataloader cursor saved beside ``data.pt``),
- startup recovery validation under ``committed/``, and
- commit-gated file cleanup after :class:`CheckpointManager` commits.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import shutil
import socket
import threading
import time
import uuid
from typing import Any, ClassVar, Optional, Sequence

from rlinf.utils.down_sampling import rewards_all_equal
from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.session_server.disk_store.format import (
    DiskOffloadLayout,
    PersistedGroupRecord,
    RestorableGroupEntry,
    SkeletonCodec,
    unlink_offload_file,
)

logger = get_logger()

__all__ = ["DiskOffloadCoordinator"]


class DiskOffloadCoordinator:
    """Single-owner control-plane coordinator for persisted rollout groups."""

    STATE_FORMAT_VERSION: ClassVar[int] = 1
    CURSOR_FORMAT_VERSION: ClassVar[int] = 1
    HEARTBEAT_INTERVAL_S: ClassVar[float] = 5.0
    LEASE_TTL_S: ClassVar[float] = 15.0

    def __init__(
        self,
        offload_dir: str,
        *,
        run_id: Optional[str] = None,
        lease_ttl_s: float = 15.0,
        heartbeat_interval_s: float = 5.0,
    ) -> None:
        if not offload_dir:
            raise ValueError(
                "DiskOffloadCoordinator offload_dir must be a non-empty path."
            )
        self._base_dir = os.path.abspath(offload_dir)
        self._run_id = run_id or uuid.uuid4().hex[:12]
        self._lease_ttl_s = float(lease_ttl_s)
        self._heartbeat_interval_s = float(heartbeat_interval_s)
        self._owner_path = os.path.join(self._base_dir, DiskOffloadLayout.OWNER_FILE)
        self._lock_path = os.path.join(self._base_dir, DiskOffloadLayout.LOCK_FILE)
        self._lease_path = os.path.join(self._base_dir, DiskOffloadLayout.LEASE_FILE)
        self._state_path = os.path.join(self._base_dir, DiskOffloadLayout.STATE_FILE)
        self._inflight_dir = DiskOffloadLayout.inflight_root(self._base_dir)
        self._committed_dir = DiskOffloadLayout.committed_root(self._base_dir)

        self._lock = threading.Lock()
        self._lock_fd: Optional[int] = None
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._experiment_name: Optional[str] = None
        self._records: dict[int, PersistedGroupRecord] = {}
        self._acquired = False

    @property
    def base_dir(self) -> str:
        """Absolute root path of the offload persistence directory."""
        return self._base_dir

    @property
    def committed_dir(self) -> str:
        """Absolute path to the ``committed/`` directory."""
        return self._committed_dir

    @property
    def inflight_dir(self) -> str:
        """Absolute path to the ``inflight/`` directory."""
        return self._inflight_dir

    @property
    def is_acquired(self) -> bool:
        """Return True while this coordinator holds the active directory lease."""
        return self._acquired

    @staticmethod
    def _atomic_write_json(path: str, payload: dict[str, Any]) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        tmp_path = f"{path}.tmp.{uuid.uuid4().hex[:8]}"
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        try:
            with open(tmp_path, "wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            unlink_offload_file(tmp_path)
            raise

    @classmethod
    def write_buffer_cursor(cls, checkpoint_data_dir: str, fetched_at_ckpt: int) -> str:
        """Atomically persist ``buffer_cursor.json`` beside ``data.pt``."""
        cursor_path = os.path.join(checkpoint_data_dir, DiskOffloadLayout.CURSOR_FILE)
        cls._atomic_write_json(
            cursor_path,
            {
                "format_version": cls.CURSOR_FORMAT_VERSION,
                "fetched_at_ckpt": int(fetched_at_ckpt),
            },
        )
        return cursor_path

    @classmethod
    def read_buffer_cursor(cls, checkpoint_data_dir: str) -> Optional[int]:
        """Read ``fetched_at_ckpt`` from ``buffer_cursor.json``, or ``None`` if absent."""
        cursor_path = os.path.join(checkpoint_data_dir, DiskOffloadLayout.CURSOR_FILE)
        if not os.path.isfile(cursor_path):
            return None
        with open(cursor_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict) or "fetched_at_ckpt" not in data:
            raise ValueError(
                f"Malformed {DiskOffloadLayout.CURSOR_FILE} at {cursor_path!r}: {data!r}."
            )
        return int(data["fetched_at_ckpt"])

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _write_lease_file(self) -> None:
        self._atomic_write_json(
            self._lease_path,
            {
                "run_id": self._run_id,
                "experiment_name": self._experiment_name,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "heartbeat_at": time.time(),
            },
        )

    def _read_lease_file(self) -> Optional[dict[str, Any]]:
        if not os.path.isfile(self._lease_path):
            return None
        try:
            with open(self._lease_path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        return raw if isinstance(raw, dict) else None

    def _heartbeat_loop(self) -> None:
        while not self._heartbeat_stop.wait(self._heartbeat_interval_s):
            with self._lock:
                if self._lock_fd is None:
                    return
                try:
                    self._write_lease_file()
                except OSError as exc:
                    logger.warning(
                        f"Failed to refresh lease.json heartbeat in "
                        f"{self._base_dir!r}: {exc!r}"
                    )

    def _list_committed_files(self) -> list[str]:
        files: list[str] = []
        if not os.path.isdir(self._committed_dir):
            return files
        for root, _, filenames in os.walk(self._committed_dir):
            for name in filenames:
                if name.endswith((".rskel", ".rblob")):
                    files.append(os.path.join(root, name))
        return files

    def _load_state_from_disk(self) -> dict[int, PersistedGroupRecord]:
        if not os.path.isfile(self._state_path):
            return {}
        try:
            with open(self._state_path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                f"Failed to read {self._state_path!r} ({exc!r}); treating as empty."
            )
            return {}
        if not isinstance(raw, dict):
            return {}
        groups = raw.get("groups")
        if not isinstance(groups, dict):
            return {}
        records: dict[int, PersistedGroupRecord] = {}
        for gid_str, entry in groups.items():
            if not isinstance(entry, dict):
                continue
            try:
                gid = int(gid_str)
                raw_prio = entry.get("restore_priority")
                restore_priority = (
                    (int(raw_prio[0]), int(raw_prio[1]), int(raw_prio[2]))
                    if isinstance(raw_prio, list) and len(raw_prio) == 3
                    else None
                )
                records[gid] = PersistedGroupRecord(
                    group_id=gid,
                    sample_idx=int(entry["sample_idx"]),
                    fetch_seq=int(entry["fetch_seq"]),
                    issue_version=(
                        None
                        if entry.get("issue_version") is None
                        else int(entry["issue_version"])
                    ),
                    consumed_step=(
                        None
                        if entry.get("consumed_step") is None
                        else int(entry["consumed_step"])
                    ),
                    release_order=(
                        None
                        if entry.get("release_order") is None
                        else int(entry["release_order"])
                    ),
                    skeleton_relative_path=str(entry["skeleton_relative_path"]),
                    blob_relative_path=(
                        None
                        if entry.get("blob_relative_path") is None
                        else str(entry["blob_relative_path"])
                    ),
                    restore_priority=restore_priority,
                )
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning(
                    f"Skipping malformed buffer_state.json entry {gid_str!r}: {exc!r}"
                )
        return records

    def _flush_state_locked(self) -> None:
        payload = {
            "format_version": self.STATE_FORMAT_VERSION,
            "groups": {
                str(record.group_id): {
                    "sample_idx": record.sample_idx,
                    "fetch_seq": record.fetch_seq,
                    "issue_version": record.issue_version,
                    "consumed_step": record.consumed_step,
                    "release_order": record.release_order,
                    "skeleton_relative_path": record.skeleton_relative_path,
                    "blob_relative_path": record.blob_relative_path,
                    "restore_priority": (
                        list(record.restore_priority)
                        if record.restore_priority is not None
                        else None
                    ),
                }
                for record in self._records.values()
            },
        }
        self._atomic_write_json(self._state_path, payload)

    def committed_file_path(self, relative_path: str) -> str:
        """Resolve a committed relative path and reject traversal outside ``committed/``."""
        return DiskOffloadLayout.resolve_committed_path(
            self._committed_dir, relative_path
        )

    def unlink_group_files(
        self,
        skeleton_relative_path: Optional[str],
        blob_relative_path: Optional[str],
        *,
        skip_blob: bool = False,
    ) -> None:
        """Idempotently remove committed ``.rskel`` and ``.rblob`` files for a group."""
        if skeleton_relative_path:
            try:
                unlink_offload_file(self.committed_file_path(skeleton_relative_path))
            except ValueError as exc:
                logger.warning(
                    f"Skipping unsafe skeleton path {skeleton_relative_path!r}: {exc}"
                )
        if blob_relative_path and not skip_blob:
            try:
                unlink_offload_file(self.committed_file_path(blob_relative_path))
            except ValueError as exc:
                logger.warning(
                    f"Skipping unsafe blob path {blob_relative_path!r}: {exc}"
                )

    def acquire(
        self,
        experiment_name: str,
        task_name: Optional[str],
        *,
        is_resume: bool,
        allow_step0_auto_resume: bool = False,
    ) -> bool:
        """Acquire the active directory lease, verify ownership, and clean stale inflight dirs.

        Returns True when committed data from the same experiment is present and
        eligible for recovery (including step-0 crash recovery under ``resume_dir='auto'``).
        """
        os.makedirs(self._base_dir, exist_ok=True)
        fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        acquired_flock = False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired_flock = True
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN):
                    existing = self._read_lease_file()
                    raise RuntimeError(
                        f"Offload directory {self._base_dir!r} is already locked by an "
                        f"active run ({existing or 'locked'}). Use a distinct "
                        "session_server.disk_offload.dir per concurrent job."
                    ) from None
                raise

            # Guard against network filesystems where cross-host flock may not
            # serialize across nodes: check the atomically written lease.json.
            lease = self._read_lease_file()
            if lease is not None:
                lease_host = str(lease.get("host", ""))
                lease_pid = int(lease.get("pid", -1))
                heartbeat_at = float(lease.get("heartbeat_at", 0.0))
                age_s = time.time() - heartbeat_at
                same_host = lease_host == socket.gethostname()
                is_live_other = (
                    age_s < self._lease_ttl_s
                    and lease.get("run_id") != self._run_id
                    and (
                        not same_host
                        or (lease_pid != os.getpid() and self._pid_alive(lease_pid))
                    )
                )
                if is_live_other:
                    raise RuntimeError(
                        f"Offload directory {self._base_dir!r} has an active lease "
                        f"from host={lease_host!r} pid={lease_pid} "
                        f"(heartbeat {age_s:.1f}s ago). Use a distinct "
                        "session_server.disk_offload.dir per concurrent job."
                    )

            existing_files = self._list_committed_files()
            existing_records = self._load_state_from_disk()
            has_persisted_data = bool(existing_files or existing_records)

            if os.path.isfile(self._owner_path):
                with open(self._owner_path, "r", encoding="utf-8") as handle:
                    owner = json.load(handle)
                owner_exp = (
                    owner.get("experiment_name") if isinstance(owner, dict) else None
                )
                if owner_exp != experiment_name and has_persisted_data:
                    raise ValueError(
                        f"Offload directory {self._base_dir!r} belongs to experiment "
                        f"{owner_exp!r}, cannot reuse for {experiment_name!r} while "
                        f"{len(existing_files)} committed file(s) remain. Clean the "
                        "directory or set a distinct session_server.disk_offload.dir."
                    )

            can_recover = is_resume or (allow_step0_auto_resume and has_persisted_data)
            if not can_recover and has_persisted_data:
                raise ValueError(
                    f"Fresh run cannot start with non-empty persisted offload "
                    f"directory {self._base_dir!r} ({len(existing_files)} committed "
                    f"file(s), {len(existing_records)} tracked group(s)). Remove stale "
                    "files or set a fresh session_server.disk_offload.dir."
                )

            with self._lock:
                self._experiment_name = experiment_name
                self._lock_fd = fd
                self._write_lease_file()
                self._records = existing_records if can_recover else {}
                self._acquired = True

            self._atomic_write_json(
                self._owner_path,
                {
                    "experiment_name": experiment_name,
                    "task_name": task_name,
                    "updated_at": time.time(),
                },
            )
            os.makedirs(self._committed_dir, exist_ok=True)
            # Clean up any inflight directories left behind by crashed runs.
            if os.path.isdir(self._inflight_dir):
                for entry in os.scandir(self._inflight_dir):
                    if entry.name == self._run_id:
                        continue
                    shutil.rmtree(entry.path, ignore_errors=True)

            self._heartbeat_stop.clear()
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                name=f"rlinf-offload-coord-hb-{self._run_id[:6]}",
                daemon=True,
            )
            self._heartbeat_thread.start()
            return bool(can_recover and has_persisted_data)
        except BaseException:
            if acquired_flock:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)
            with self._lock:
                self._lock_fd = None
                self._acquired = False
            raise

    def record_buffered(
        self,
        group_id: int,
        *,
        sample_idx: int,
        fetch_seq: int,
        issue_version: Optional[int],
        skeleton_relative_path: str,
        blob_relative_path: Optional[str],
    ) -> None:
        """Record a kept group in ``buffer_state.json`` atomically."""
        with self._lock:
            self._records[int(group_id)] = PersistedGroupRecord(
                group_id=int(group_id),
                sample_idx=int(sample_idx),
                fetch_seq=int(fetch_seq),
                issue_version=(None if issue_version is None else int(issue_version)),
                consumed_step=None,
                release_order=None,
                skeleton_relative_path=skeleton_relative_path,
                blob_relative_path=blob_relative_path,
            )
            self._flush_state_locked()

    def mark_released(self, group_ids: Sequence[int], *, consumed_step: int) -> None:
        """Tag a released training batch with ``consumed_step`` atomically."""
        with self._lock:
            changed = False
            for order_idx, gid in enumerate(group_ids):
                existing = self._records.get(int(gid))
                if existing is None:
                    continue
                self._records[int(gid)] = PersistedGroupRecord(
                    group_id=existing.group_id,
                    sample_idx=existing.sample_idx,
                    fetch_seq=existing.fetch_seq,
                    issue_version=existing.issue_version,
                    consumed_step=int(consumed_step),
                    release_order=order_idx,
                    skeleton_relative_path=existing.skeleton_relative_path,
                    blob_relative_path=existing.blob_relative_path,
                )
                changed = True
            if changed:
                self._flush_state_locked()

    def remove_group(self, group_id: int) -> Optional[PersistedGroupRecord]:
        """Remove one group (for example, a stale drop) and flush ``buffer_state.json``."""
        with self._lock:
            record = self._records.pop(int(group_id), None)
            if record is not None:
                self._flush_state_locked()
            return record

    def pop_committed_groups(self, committed_step: int) -> list[PersistedGroupRecord]:
        """Pop all groups with ``consumed_step <= committed_step`` for async cleanup."""
        with self._lock:
            expired_ids = [
                gid
                for gid, record in self._records.items()
                if record.consumed_step is not None
                and record.consumed_step <= committed_step
            ]
            if not expired_ids:
                return []
            popped = [self._records.pop(gid) for gid in expired_ids]
            self._flush_state_locked()
            return popped

    def scan_recoverable_groups(
        self,
        *,
        resume_step: int,
        expected_task_name: Optional[str],
        expected_group_size: int,
        max_actor_accept_staleness: Optional[int],
        reject_equal_reward: bool,
    ) -> list[RestorableGroupEntry]:
        """Scan, validate, prune, and priority-order committed groups for resume.

        Every group that fails integrity, version (``earliest_version <= resume_step``
        and ``completion_version <= resume_step``), staleness, or config checks is
        unlinked immediately along with any orphan files left under ``committed/``.
        """
        with self._lock:
            records = dict(self._records)

        surviving_records: dict[int, PersistedGroupRecord] = {}
        restorable: list[RestorableGroupEntry] = []
        keep_paths: set[str] = set()

        for gid, record in sorted(records.items()):
            # Already committed in a prior step whose async cleanup did not finish before crash.
            if record.consumed_step is not None and record.consumed_step <= resume_step:
                self.unlink_group_files(
                    record.skeleton_relative_path, record.blob_relative_path
                )
                continue

            try:
                skeleton_path = self.committed_file_path(record.skeleton_relative_path)
            except ValueError as exc:
                logger.warning(f"Dropping persisted group {gid}: {exc}")
                continue
            if not os.path.isfile(skeleton_path):
                logger.warning(
                    f"Persisted skeleton {skeleton_path!r} for group {gid} is missing; "
                    "cleaning up companion files."
                )
                self.unlink_group_files(None, record.blob_relative_path)
                continue

            try:
                header = SkeletonCodec.read_header(skeleton_path)
            except (OSError, ValueError) as exc:
                logger.warning(
                    f"Corrupt persisted skeleton {skeleton_path!r} for group {gid} "
                    f"({exc!r}); deleting."
                )
                self.unlink_group_files(
                    record.skeleton_relative_path, record.blob_relative_path
                )
                continue

            if header.group_id != gid:
                logger.warning(
                    f"Persisted skeleton {skeleton_path!r} header group_id "
                    f"{header.group_id} disagrees with tracked id {gid}; deleting."
                )
                self.unlink_group_files(
                    record.skeleton_relative_path, record.blob_relative_path
                )
                continue

            blob_path: Optional[str] = None
            blob_relative_path: Optional[str] = None
            if header.blob_filename is not None:
                blob_path = os.path.abspath(
                    os.path.join(os.path.dirname(skeleton_path), header.blob_filename)
                )
                if os.path.commonpath(
                    [os.path.abspath(self._committed_dir), blob_path]
                ) != os.path.abspath(self._committed_dir):
                    logger.warning(
                        f"Unsafe blob filename {header.blob_filename!r} in "
                        f"{skeleton_path!r}; deleting."
                    )
                    self.unlink_group_files(
                        record.skeleton_relative_path, record.blob_relative_path
                    )
                    continue
                if not os.path.isfile(blob_path):
                    logger.warning(
                        f"Missing companion .rblob {blob_path!r} for group {gid}; "
                        "deleting skeleton."
                    )
                    self.unlink_group_files(
                        record.skeleton_relative_path, record.blob_relative_path
                    )
                    continue
                actual_size = os.stat(blob_path).st_size
                if actual_size != header.blob_nbytes:
                    logger.warning(
                        f"Size mismatch for companion .rblob {blob_path!r} of group "
                        f"{gid}: expected {header.blob_nbytes}, found {actual_size}; "
                        "deleting."
                    )
                    self.unlink_group_files(
                        record.skeleton_relative_path, record.blob_relative_path
                    )
                    unlink_offload_file(blob_path)
                    continue
                blob_relative_path = os.path.relpath(blob_path, self._committed_dir)

            # Strict version bound: reject any trajectory generated with weights
            # newer than the checkpoint being resumed.
            if (
                header.earliest_version is not None
                and header.earliest_version > resume_step
            ) or (
                header.completion_version is not None
                and header.completion_version > resume_step
            ):
                self.unlink_group_files(
                    record.skeleton_relative_path,
                    blob_relative_path or record.blob_relative_path,
                )
                continue
            if (
                max_actor_accept_staleness is not None
                and header.earliest_version is not None
                and resume_step - header.earliest_version > max_actor_accept_staleness
            ):
                self.unlink_group_files(
                    record.skeleton_relative_path,
                    blob_relative_path or record.blob_relative_path,
                )
                continue

            # Config compatibility checks.
            if (
                expected_task_name is not None
                and header.task_name != expected_task_name
            ):
                self.unlink_group_files(
                    record.skeleton_relative_path,
                    blob_relative_path or record.blob_relative_path,
                )
                continue
            if header.group_size != expected_group_size:
                self.unlink_group_files(
                    record.skeleton_relative_path,
                    blob_relative_path or record.blob_relative_path,
                )
                continue
            if (
                reject_equal_reward
                and header.rewards
                and rewards_all_equal(header.rewards)
            ):
                self.unlink_group_files(
                    record.skeleton_relative_path,
                    blob_relative_path or record.blob_relative_path,
                )
                continue

            if record.consumed_step == resume_step + 1:
                priority_rank = (
                    0,
                    record.release_order if record.release_order is not None else gid,
                    gid,
                )
            elif (
                record.consumed_step is not None
                and record.consumed_step > resume_step + 1
            ):
                priority_rank = (
                    1,
                    record.consumed_step,
                    record.release_order if record.release_order is not None else gid,
                )
            elif record.restore_priority is not None:
                priority_rank = record.restore_priority
            else:
                priority_rank = (2, 0, gid)

            # Clear consumed_step so restored groups re-enter the ready queue
            # and are never prematurely cleaned up if they remain buffered past
            # the next step commit (for example when rollout_batch_size shrinks).
            updated_record = PersistedGroupRecord(
                group_id=record.group_id,
                sample_idx=record.sample_idx,
                fetch_seq=record.fetch_seq,
                issue_version=record.issue_version,
                consumed_step=None,
                release_order=None,
                skeleton_relative_path=record.skeleton_relative_path,
                blob_relative_path=blob_relative_path,
                restore_priority=priority_rank,
            )
            surviving_records[gid] = updated_record
            keep_paths.add(skeleton_path)
            if blob_path is not None:
                keep_paths.add(blob_path)

            restorable.append(
                RestorableGroupEntry(
                    group_id=gid,
                    task_name=header.task_name,
                    group_size=header.group_size,
                    sample_idx=record.sample_idx,
                    fetch_seq=record.fetch_seq,
                    issue_version=record.issue_version,
                    earliest_version=header.earliest_version,
                    completion_version=header.completion_version,
                    rewards=list(header.rewards),
                    num_gen_tokens=header.num_gen_tokens,
                    num_generate_calls=header.num_generate_calls,
                    skeleton_path=skeleton_path,
                    blob_path=blob_path,
                    blob_nbytes=header.blob_nbytes,
                    skeleton_relative_path=record.skeleton_relative_path,
                    blob_relative_path=blob_relative_path,
                    priority_rank=priority_rank,
                )
            )

        # Sweep orphan .rskel / .rblob files left behind by mid-flight crashes.
        for file_path in self._list_committed_files():
            if os.path.abspath(file_path) not in keep_paths:
                unlink_offload_file(file_path)

        with self._lock:
            self._records = surviving_records
            self._flush_state_locked()

        restorable.sort(key=lambda entry: entry.priority_rank)
        return restorable

    def clear_committed_groups(self) -> int:
        """Delete all committed files and reset ``buffer_state.json``."""
        removed = 0
        for file_path in self._list_committed_files():
            if unlink_offload_file(file_path):
                removed += 1
        with self._lock:
            self._records.clear()
            self._flush_state_locked()
        return removed

    def close(self) -> None:
        """Stop the heartbeat thread and release ``active.lock`` idempotently."""
        self._heartbeat_stop.set()
        thread = self._heartbeat_thread
        self._heartbeat_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            fd = self._lock_fd
            self._lock_fd = None
            self._acquired = False
        if fd is not None:
            with contextlib.suppress(OSError):
                unlink_offload_file(self._lease_path)
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)

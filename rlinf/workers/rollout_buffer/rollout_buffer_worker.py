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

import asyncio
import os
import pickle
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Optional

import torch
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from torch.utils.data import Dataset, RandomSampler, SequentialSampler, Subset
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.data.schema.reasoning_requests import build_rollout_requests_from_batch
from rlinf.data.schema.reasoning_results import (
    DiscardedGroup,
    GroupDelivery,
    GroupMetadata,
    PayloadRef,
)
from rlinf.scheduler import Channel, Worker
from rlinf.utils.down_sampling import rewards_all_equal
from rlinf.utils.runner_utils import local_mkdir_safe
from rlinf.workers.rollout.session_server.payload import (
    SpilledGroupPayload,
    file_payload_locator_for,
    file_payload_path_for,
    payload_channel_for,
)

_PERSIST_FORMAT_VERSION = 2
_PERSIST_FILE_PREFIX = "meta_"
_PERSIST_FILE_SUFFIX = ".pt"
_MULTI_BUCKET_CKPT_KEY = "_multi_bucket_v1"


@dataclass(frozen=True)
class TaskQuota:
    """Per-bucket concurrency and valid-group batch quota for RolloutBuffer."""

    batch_groups: int
    max_inflight_groups: int
    max_ready_groups: int
    # Lowest number of groups this bucket may contribute to a step batch. When it is
    # below ``batch_groups``, other buckets holding extra ready groups fill the gap
    # so a slow bucket no longer stalls every step. Defaults to ``batch_groups``.
    min_batch_groups: Optional[int] = None

    @property
    def batch_floor(self) -> int:
        return (
            self.batch_groups
            if self.min_batch_groups is None
            else self.min_batch_groups
        )


def parse_task_quotas(
    raw_quotas: Any,
    *,
    rollout_batch_size: int,
    max_inflight_groups: int,
    max_buffered_groups: int,
) -> Optional[dict[str, TaskQuota]]:
    """Validate and normalize ``rollout_buffer.task_quotas`` config mapping.

    Returns ``None`` when ``raw_quotas`` is empty or ``None`` (legacy single-task
    mode). Otherwise enforces closed-loop batch-sum and deadlock-freedom
    invariants across all configured buckets.
    """
    if raw_quotas is None:
        return None
    if isinstance(raw_quotas, DictConfig):
        raw_quotas = OmegaConf.to_container(raw_quotas, resolve=True)
    if not isinstance(raw_quotas, Mapping):
        raise ValueError(
            f"rollout_buffer.task_quotas must be a mapping or null, got {type(raw_quotas).__name__}."
        )
    if not raw_quotas:
        return None

    quotas: dict[str, TaskQuota] = {}
    for raw_name, raw_entry in raw_quotas.items():
        name = str(raw_name).strip()
        if not name:
            raise ValueError(
                "rollout_buffer.task_quotas contains an empty bucket name."
            )
        if name in quotas:
            raise ValueError(
                f"rollout_buffer.task_quotas contains duplicate bucket name {name!r}."
            )
        if not isinstance(raw_entry, Mapping):
            raise ValueError(
                f"rollout_buffer.task_quotas[{name!r}] must be a mapping, got {type(raw_entry).__name__}."
            )
        if "batch_groups" not in raw_entry or raw_entry["batch_groups"] is None:
            raise ValueError(
                f"rollout_buffer.task_quotas[{name!r}].batch_groups is required."
            )
        if (
            "max_inflight_groups" not in raw_entry
            or raw_entry["max_inflight_groups"] is None
        ):
            raise ValueError(
                f"rollout_buffer.task_quotas[{name!r}].max_inflight_groups is required."
            )
        batch_groups = int(raw_entry["batch_groups"])
        bucket_inflight = int(raw_entry["max_inflight_groups"])
        raw_ready = raw_entry.get("max_ready_groups", None)
        max_ready = batch_groups if raw_ready is None else int(raw_ready)
        if batch_groups < 1:
            raise ValueError(
                f"rollout_buffer.task_quotas[{name!r}].batch_groups must be >= 1, "
                f"got {batch_groups}."
            )
        if bucket_inflight < 1:
            raise ValueError(
                f"rollout_buffer.task_quotas[{name!r}].max_inflight_groups must be >= 1, "
                f"got {bucket_inflight}."
            )
        if max_ready < batch_groups:
            raise ValueError(
                f"rollout_buffer.task_quotas[{name!r}].max_ready_groups ({max_ready}) "
                f"must be >= batch_groups ({batch_groups})."
            )
        raw_min = raw_entry.get("min_batch_groups", None)
        min_batch = batch_groups if raw_min is None else int(raw_min)
        if not 1 <= min_batch <= batch_groups:
            raise ValueError(
                f"rollout_buffer.task_quotas[{name!r}].min_batch_groups ({min_batch}) "
                f"must be in [1, batch_groups={batch_groups}]."
            )
        quotas[name] = TaskQuota(
            batch_groups=batch_groups,
            max_inflight_groups=bucket_inflight,
            max_ready_groups=max_ready,
            min_batch_groups=min_batch,
        )

    total_batch_groups = sum(q.batch_groups for q in quotas.values())
    if total_batch_groups != int(rollout_batch_size):
        raise ValueError(
            f"sum(rollout_buffer.task_quotas[*].batch_groups)={total_batch_groups} "
            f"must equal data.rollout_batch_size={rollout_batch_size}."
        )
    max_single_inflight = max(q.max_inflight_groups for q in quotas.values())
    if int(max_inflight_groups) < max_single_inflight:
        raise ValueError(
            f"rollout_buffer.max_inflight_groups ({max_inflight_groups}) must be >= "
            f"max per-bucket max_inflight_groups ({max_single_inflight})."
        )
    min_global_buffered = sum(
        q.max_ready_groups + q.max_inflight_groups for q in quotas.values()
    )
    if int(max_buffered_groups) < min_global_buffered:
        raise ValueError(
            f"rollout_buffer.max_buffered_groups ({max_buffered_groups}) must be >= "
            f"sum(max_ready_groups + max_inflight_groups)={min_global_buffered} "
            "across rollout_buffer.task_quotas to guarantee deadlock-free admission."
        )
    return quotas


class RolloutBuffer:
    """State and decisions of the buffered rollout pipeline, no channels.

    One admission coroutine issues prompts and one receive coroutine
    buffers finished groups; both run on the worker's event loop, so no
    method here needs locking. The admission unit is one query group (one
    prompt); `rollout_batch_size` groups form one training batch.

    Admission is by capacity, in two conditions: the number of in-flight
    groups (issued minus finished, tracked per task) stays below
    `max_inflight_groups`, and the number of in-flight plus buffered
    groups below `max_buffered_groups`. In-flight groups are counted
    because they enter the buffer on completion, so the buffer size never
    exceeds that limit. The issued count is incremented before the
    prompt is awaited onto the dataloader channel, so a prompt holds its
    slot from the moment it is issued; a result, a discard record, or a
    release to the actor returns capacity and wakes admission.

    Every group belongs to exactly one task (see `task_name`), and the
    per-group state is keyed by task name first. Only one task exists
    today; a release still takes the oldest buffered groups across all
    tasks, and per-task quotas or per-task batches are left for when a
    second task arrives.
    """

    def __init__(self, cfg: DictConfig, train_dataset: Dataset):
        self.rollout_batch_size = cfg.data.rollout_batch_size
        self.max_inflight_groups = cfg.rollout_buffer.max_inflight_groups
        self.max_buffered_groups = cfg.rollout_buffer.max_buffered_groups
        self.task_bucket_key = str(
            cfg.rollout_buffer.get("task_bucket_key", "env_name") or "env_name"
        )
        self.task_quotas: Optional[dict[str, TaskQuota]] = parse_task_quotas(
            cfg.rollout_buffer.get("task_quotas", None),
            rollout_batch_size=self.rollout_batch_size,
            max_inflight_groups=self.max_inflight_groups,
            max_buffered_groups=self.max_buffered_groups,
        )
        # Per-task state, keyed by task name; a task's dict is created at
        # its first issued group (or upfront for every configured quota bucket).
        self.tasks: dict[str, dict[str, Any]] = {}
        # Task name of every issued but not-yet-released group, so a
        # result, discard, or release finds the owning task without
        # trusting the producer's task stamp.
        self.group_tasks: dict[int, str] = {}
        # Counters drained by get_step_metrics(); the gauges (buffer
        # size, in-flight count) are read live when it is called.
        self._step_issued_groups = 0
        self._step_dropped_groups = 0
        self._step_dropped_by_reason: dict[str, int] = {}
        self._step_task_issued: dict[str, int] = {}
        self._step_task_dropped: dict[str, int] = {}
        self._step_admission_wait: dict[str, float] = {
            "buffer_full": 0.0,
            "inflight_limit": 0.0,
        }
        # The wait currently in progress (start time and block reason),
        # None while admission is not suspended. get_step_metrics charges
        # it up to the read so a wait spanning several windows lands in
        # each of them instead of entirely in the one where it ended.
        self._ongoing_wait_start: Optional[float] = None
        self._ongoing_wait_reason: Optional[str] = None
        self._step_batch_issue_versions = 0
        self._step_batch_oldest_issue_version_ratio = 0.0
        self._metrics_window_start = time.monotonic()
        self._admission_event = asyncio.Event()
        self._admission_event.set()
        # Weight version each rollout instance has loaded; None before
        # the first sync. Release-time staleness checks run against the
        # minimum; admission does not depend on it.
        self.loaded_versions: Optional[dict[int, int]] = None
        # Dataset samples this process has taken from the dataloader,
        # whether issued yet or not. A resume-relevant quantity, so it is
        # a process-local counter rather than dataloader state.
        self.num_samples_fetched = 0
        # Version of the release request waiting for a full batch.
        self.pending_release_version: Optional[int] = None
        self.next_group_id = 0
        # Groups restored from disk on startup were not fetched from this
        # process's dataloader; track them separately so checkpoint skip
        # accounting stays exact.
        self._restored_group_ids: set[int] = set()
        self._restored_released = 0
        self._restored_dropped = 0
        self.dataloader: Optional[StatefulDataLoader] = None
        self.bucket_dataloaders: dict[str, StatefulDataLoader] = {}
        if self.task_quotas is not None:
            for bucket_name in self.task_quotas:
                self._task(bucket_name)
            self._build_bucket_dataloaders(cfg, train_dataset)
        else:
            self._build_dataloader(cfg, train_dataset)

    def _task(self, task_name: Optional[str]) -> dict[str, Any]:
        """The per-task state dict, created at the task's first issued
        group. A None key appears only when the buffer is constructed
        directly without the config validation (tests); async training
        requires a task name.
        """
        return self.tasks.setdefault(
            task_name,
            {
                # Query groups issued so far.
                "num_issued_groups": 0,
                # Groups dropped before training, by reason; both the
                # running totals and the counts since the last release.
                "num_dropped_groups": {},
                # Finished groups, whether later released or discarded.
                "num_finished_groups": 0,
                # Finished groups awaiting a release, keyed by group id
                # and held as (metadata, result): decisions read the
                # metadata, the release forwards the result untouched —
                # None with the session server, where the payload sits
                # in its channel behind the metadata's payload ref.
                "buffer": {},
                # Loaded version at issue time of every not-yet-released
                # group.
                "issue_versions": {},
                # Dataset sample index of each issued group, recorded at
                # issue time so a discard can count how often its prompt
                # was dropped.
                "group_sample_indices": {},
                # Dataset sample indices dropped twice or more so far.
                "repeatedly_dropped_samples": set(),
                # Drop counts per dataset sample index (kept while > 0).
                "sample_drop_counts": {},
                # Drops since the last release, by reason.
                "drops_since_release": {},
            },
        )

    def _build_dataloader(self, cfg: DictConfig, train_dataset: Dataset):
        """Create the dataloader behind the buffer.

        Mirrors `ReasoningRunner._build_dataloader` (same sampler, seed,
        batch size and collate) so the checkpoint states stay
        interchangeable with the synchronous runner's.
        """
        from rlinf.data.datasets.reasoning import collate_fn

        if cfg.data.shuffle:
            generator = torch.Generator()
            generator.manual_seed(cfg.data.get("seed", 1))
            sampler = RandomSampler(data_source=train_dataset, generator=generator)
        else:
            sampler = SequentialSampler(data_source=train_dataset)

        self.dataloader = StatefulDataLoader(
            dataset=train_dataset,
            batch_size=cfg.data.rollout_batch_size
            * cfg.algorithm.get("max_num_gen_batches", 1),
            num_workers=cfg.data.num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )
        assert len(self.dataloader) >= 1, "Train dataloader is empty!"

    def _partition_dataset_by_bucket(
        self, train_dataset: Dataset
    ) -> dict[str, list[int]]:
        """Partition ``train_dataset`` indices by ``self.task_bucket_key``."""
        get_bucket_indices = getattr(train_dataset, "get_bucket_indices", None)
        if callable(get_bucket_indices):
            raw = get_bucket_indices(self.task_bucket_key)
            return {str(k).strip(): list(v) for k, v in raw.items()}

        buckets: dict[str, list[int]] = {}
        for i in range(len(train_dataset)):
            item = train_dataset[i]
            bucket: Optional[Any] = None
            meta = getattr(item, "meta", None)
            if isinstance(meta, Mapping):
                bucket = meta.get(self.task_bucket_key)
            if bucket is None:
                bucket = getattr(item, self.task_bucket_key, None)
            if bucket is None:
                bucket = getattr(item, "task_name", None)
            if bucket is not None:
                buckets.setdefault(str(bucket).strip(), []).append(i)
        return buckets

    def _build_bucket_dataloaders(self, cfg: DictConfig, train_dataset: Dataset):
        """Create one independent ``StatefulDataLoader`` per quota bucket.

        Keeping a separate iterator per bucket eliminates head-of-line blocking
        when a fast bucket (e.g. LIBERO) reaches its ready/inflight cap while a
        slower bucket (e.g. RoboDojo) still has admission capacity.
        """
        from rlinf.data.datasets.reasoning import collate_fn

        assert self.task_quotas is not None
        bucket_indices = self._partition_dataset_by_bucket(train_dataset)
        missing = [name for name in self.task_quotas if not bucket_indices.get(name)]
        if missing:
            raise ValueError(
                f"RolloutBuffer task_quotas bucket(s) {missing!r} have no matching "
                f"samples in train_dataset (bucket_key={self.task_bucket_key!r}, "
                f"discovered buckets={sorted(bucket_indices.keys())})."
            )

        base_seed = int(cfg.data.get("seed", 1))
        max_gen_batches = int(cfg.algorithm.get("max_num_gen_batches", 1))
        self.bucket_dataloaders = {}
        for bucket_idx, (bucket_name, quota) in enumerate(self.task_quotas.items()):
            subset = Subset(train_dataset, bucket_indices[bucket_name])
            if cfg.data.shuffle:
                generator = torch.Generator()
                generator.manual_seed(base_seed + bucket_idx * 1009)
                sampler = RandomSampler(data_source=subset, generator=generator)
            else:
                sampler = SequentialSampler(data_source=subset)
            batch_size = max(1, min(len(subset), quota.batch_groups * max_gen_batches))
            loader = StatefulDataLoader(
                dataset=subset,
                batch_size=batch_size,
                num_workers=cfg.data.num_workers,
                drop_last=False,
                collate_fn=collate_fn,
                sampler=sampler,
            )
            assert len(loader) >= 1, f"Dataloader for bucket {bucket_name!r} is empty!"
            self.bucket_dataloaders[bucket_name] = loader

    def set_loaded_versions(self, versions: dict[int, int]):
        """Record the version each rollout instance has loaded.

        Used by release-time staleness checks and the loaded-version
        metrics; admission does not depend on the loaded versions.
        """
        self.loaded_versions = dict(versions)

    def update_capacity(
        self,
        *,
        max_inflight_groups: Optional[int] = None,
        max_buffered_groups: Optional[int] = None,
        task_inflight_limits: Optional[dict[str, int]] = None,
    ) -> tuple[int, int]:
        """Dynamically adjust rollout admission capacity and wake admission.

        Called after scaling rollout instances out or in so the buffer admits
        more concurrent groups immediately without restarting training.

        Returns:
            The updated ``(max_inflight_groups, max_buffered_groups)`` pair.
        """
        if task_inflight_limits is not None and self.task_quotas is not None:
            updated_quotas = dict(self.task_quotas)
            for name, limit in task_inflight_limits.items():
                if name not in updated_quotas:
                    raise ValueError(
                        f"Unknown task_quotas bucket {name!r}; "
                        f"configured buckets: {sorted(updated_quotas.keys())}."
                    )
                new_limit = int(limit)
                if new_limit < 1:
                    raise ValueError(
                        f"Per-bucket max_inflight_groups for {name!r} must be >= 1, "
                        f"got {new_limit}."
                    )
                updated_quotas[name] = replace(
                    updated_quotas[name], max_inflight_groups=new_limit
                )
            self.task_quotas = updated_quotas
        if max_inflight_groups is not None:
            new_inflight = int(max_inflight_groups)
            if new_inflight < 1:
                raise ValueError(
                    f"max_inflight_groups must be >= 1, got {new_inflight}."
                )
            self.max_inflight_groups = new_inflight
        if max_buffered_groups is not None:
            new_buffered = int(max_buffered_groups)
            if new_buffered < self.rollout_batch_size:
                raise ValueError(
                    f"max_buffered_groups ({new_buffered}) must be >= "
                    f"rollout_batch_size ({self.rollout_batch_size})."
                )
            if self.task_quotas is not None:
                min_buffered = sum(
                    q.max_ready_groups + q.max_inflight_groups
                    for q in self.task_quotas.values()
                )
                new_buffered = max(new_buffered, min_buffered)
            self.max_buffered_groups = new_buffered
        self._admission_event.set()
        return self.max_inflight_groups, self.max_buffered_groups

    def _min_loaded_version(self) -> int:
        return min(self.loaded_versions.values())

    def min_loaded_version(self) -> Optional[int]:
        """The smallest version any rollout instance has loaded."""
        return self._min_loaded_version() if self.loaded_versions else None

    def _inflight_group_limit(self) -> int:
        """In-flight groups the rollout capacity allows right now.

        Returns the configured `max_inflight_groups` unchanged; a future
        per-task generate-occupancy estimate would adjust this per task,
        which is why admission and metrics both read it through here.
        """
        return self.max_inflight_groups

    def _task_inflight(self, task_name: str) -> int:
        task = self._task(task_name)
        return task["num_issued_groups"] - task["num_finished_groups"]

    def _task_buffered(self, task_name: str) -> int:
        return len(self._task(task_name)["buffer"])

    def inflight_groups(self) -> int:
        """Issued groups whose results have not come back yet."""
        return sum(
            task["num_issued_groups"] - task["num_finished_groups"]
            for task in self.tasks.values()
        )

    def _buffered_groups(self) -> int:
        return sum(len(task["buffer"]) for task in self.tasks.values())

    def can_admit_bucket(self, bucket: str) -> bool:
        """Whether ``bucket`` has both global and per-bucket admission capacity."""
        if self.inflight_groups() >= self._inflight_group_limit():
            return False
        if self.inflight_groups() + self._buffered_groups() >= self.max_buffered_groups:
            return False
        if self.task_quotas is None:
            return True
        quota = self.task_quotas[bucket]
        return (
            self._task_inflight(bucket) < quota.max_inflight_groups
            and self._task_buffered(bucket) < quota.max_ready_groups
        )

    def next_admissible_bucket(self) -> Optional[str]:
        """Select the highest-priority admissible bucket, or ``None`` if blocked.

        Prioritizes the bucket with the lowest relative inflight utilization
        (then lowest buffer progress toward its batch quota, then fewest issued
        groups) so fast and slow buckets fill concurrently without starvation.
        """
        assert self.task_quotas is not None
        if self.inflight_groups() >= self._inflight_group_limit():
            return None
        if self.inflight_groups() + self._buffered_groups() >= self.max_buffered_groups:
            return None
        candidates = [
            name
            for name, quota in self.task_quotas.items()
            if self._task_inflight(name) < quota.max_inflight_groups
            and self._task_buffered(name) < quota.max_ready_groups
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda name: (
                self._task_inflight(name) / self.task_quotas[name].max_inflight_groups,
                self._task_buffered(name) / self.task_quotas[name].batch_groups,
                self._task(name)["num_issued_groups"],
            ),
        )

    def _admission_block_reason(self) -> Optional[str]:
        """Why admission is blocked right now, or None when it is not.

        Checked again after every wake-up: a wake does not imply a slot
        freed. Reports the in-flight limit first so a caller blocked by
        both learns the capacity reason. The second condition counts
        in-flight groups too: they enter the buffer on completion, so
        `buffer_full` means the buffer would be full once every in-flight
        group finishes.
        """
        if self.inflight_groups() >= self._inflight_group_limit():
            return "inflight_limit"
        if self.inflight_groups() + self._buffered_groups() >= (
            self.max_buffered_groups
        ):
            return "buffer_full"
        if self.task_quotas is not None:
            if self.next_admissible_bucket() is not None:
                return None
            if any(
                self._task_buffered(name) < quota.max_ready_groups
                for name, quota in self.task_quotas.items()
            ):
                return "inflight_limit"
            return "buffer_full"
        return None

    async def wait_for_admission_slot(self):
        """Suspend until both admission conditions hold.

        The blocked time is charged per reason to the current metrics
        window only: a wake-up accrues now − max(wait_start,
        window_start), and a wait still running when get_step_metrics is
        called is charged up to that read by get_step_metrics itself, so
        no window ever reports more wait than it lasted.
        """
        while (reason := self._admission_block_reason()) is not None:
            self._admission_event.clear()
            wait_start = time.monotonic()
            self._ongoing_wait_start = wait_start
            self._ongoing_wait_reason = reason
            await self._admission_event.wait()
            now = time.monotonic()
            self._ongoing_wait_start = None
            self._ongoing_wait_reason = None
            self._step_admission_wait[reason] += now - max(
                wait_start, self._metrics_window_start
            )

    async def wait_for_admissible_bucket(self) -> str:
        """Suspend until at least one quota bucket can admit a new group."""
        assert self.task_quotas is not None
        while True:
            bucket = self.next_admissible_bucket()
            if bucket is not None:
                return bucket
            reason = self._admission_block_reason() or "inflight_limit"
            self._admission_event.clear()
            wait_start = time.monotonic()
            self._ongoing_wait_start = wait_start
            self._ongoing_wait_reason = reason
            await self._admission_event.wait()
            now = time.monotonic()
            self._ongoing_wait_start = None
            self._ongoing_wait_reason = None
            self._step_admission_wait[reason] += now - max(
                wait_start, self._metrics_window_start
            )

    def issue_group(
        self, sample_idx: int, task_name: Optional[str]
    ) -> tuple[int, Optional[int]]:
        """Reserve the next group id and its issue-time loaded version.

        The issued count is incremented here, before the caller awaits
        the prompt onto the dataloader channel: the slot is taken even
        while the prompt is still queued.
        """
        group_id = self.next_group_id
        self.next_group_id += 1
        task = self._task(task_name)
        task["num_issued_groups"] += 1
        self.group_tasks[group_id] = task_name
        self._step_issued_groups += 1
        if task_name is not None:
            self._step_task_issued[task_name] = (
                self._step_task_issued.get(task_name, 0) + 1
            )
        task["group_sample_indices"][group_id] = sample_idx
        issue_version = self._min_loaded_version() if self.loaded_versions else None
        if issue_version is not None:
            task["issue_versions"][group_id] = issue_version
        return group_id, issue_version

    def record_result(self, result: Any, metadata: GroupMetadata) -> int:
        """Buffer one finished group and return its group id.

        `metadata` is the decision view of `result`, computed by the
        caller at receive time; with the session server only the
        metadata travels here and `result` is None. A group id that is
        unknown or None is a producer bug and raises.
        """
        group_id = metadata.group_id
        if group_id is None:
            raise ValueError(
                "RolloutBuffer got a result without a group id. Merged or "
                "split results span several groups and cannot be buffered; "
                "only single-group results from the agent loop are routable."
            )
        try:
            task_name = self.group_tasks.pop(group_id)
        except KeyError:
            raise ValueError(
                f"RolloutBuffer got a result for unknown group id "
                f"{group_id}: the group was never issued here or has "
                "already returned. This is a producer bug."
            ) from None
        task = self._task(task_name)
        task["buffer"][group_id] = (metadata, result)
        task["num_finished_groups"] += 1
        self._admission_event.set()
        return group_id

    def restore_group(
        self, result: Any, metadata: GroupMetadata, task_name: Optional[str]
    ) -> int:
        """Insert a ready group reloaded from disk with a fresh local group id.

        Assigns the next local group id so restored groups never collide with
        newly issued prompts and preserves FIFO release order before new work.
        """
        group_id = self.next_group_id
        self.next_group_id += 1
        updated_metadata = replace(metadata, group_id=group_id)
        if result is not None:
            result.group_id = group_id
        task = self._task(task_name)
        task["num_issued_groups"] += 1
        task["num_finished_groups"] += 1
        task["buffer"][group_id] = (updated_metadata, result)
        self._restored_group_ids.add(group_id)
        self._admission_event.set()
        return group_id

    def drop_group(
        self,
        group_id: int,
        reason: str,
        max_dropped: int,
        already_buffered: bool,
        task_name: Optional[str] = None,
    ):
        """Drop one finished group: return its admission capacity and count it.

        The dropped group's data is released, never re-issued; its prompt
        comes around again in a later epoch. `already_buffered` marks a
        drop decided at release time, after `record_result` already
        counted the group as finished; that caller knows the owning task
        and passes it, while a receive-time drop looks it up from the
        issue record. Raises once the drops since the last release
        exceed `max_dropped`, which ends the resident method and the
        job.
        """
        if not already_buffered:
            try:
                task_name = self.group_tasks.pop(group_id)
            except KeyError:
                raise ValueError(
                    f"RolloutBuffer got a discard for unknown group id "
                    f"{group_id}: the group was never issued here or has "
                    "already returned. This is a producer bug."
                ) from None
        task = self._task(task_name)
        if already_buffered:
            task["buffer"].pop(group_id, None)
            if group_id in self._restored_group_ids:
                self._restored_group_ids.discard(group_id)
                self._restored_dropped += 1
        else:
            task["num_finished_groups"] += 1
        num_dropped = task["num_dropped_groups"]
        num_dropped[reason] = num_dropped.get(reason, 0) + 1
        drops = task["drops_since_release"]
        drops[reason] = drops.get(reason, 0) + 1
        self._step_dropped_groups += 1
        if task_name is not None:
            self._step_task_dropped[task_name] = (
                self._step_task_dropped.get(task_name, 0) + 1
            )
        self._step_dropped_by_reason[reason] = (
            self._step_dropped_by_reason.get(reason, 0) + 1
        )
        task["issue_versions"].pop(group_id, None)
        sample_idx = task["group_sample_indices"].pop(group_id, None)
        if sample_idx is not None:
            counts = task["sample_drop_counts"]
            count = counts.get(sample_idx, 0) + 1
            counts[sample_idx] = count
            if count >= 2:
                task["repeatedly_dropped_samples"].add(sample_idx)
        self._admission_event.set()
        total_dropped = sum(drops.values())
        if total_dropped > max_dropped:
            counts = ", ".join(
                f"{reason}: {count}" for reason, count in sorted(drops.items())
            )
            raise RuntimeError(
                f"RolloutBuffer dropped {total_dropped} groups since the "
                f"last release, over the limit of {max_dropped} "
                f"({counts})."
            )

    def _plan_release_counts(self) -> Optional[dict[str, int]]:
        """Per-bucket group counts for the next step batch, or ``None`` if not ready.

        Every bucket must hold at least its ``batch_floor``. Each bucket first
        contributes up to its ``batch_groups`` target; any shortfall is filled
        from buckets holding extra ready groups (in configured order) so the
        batch always has exactly ``rollout_batch_size`` groups.
        """
        assert self.task_quotas is not None
        buffered = {name: self._task_buffered(name) for name in self.task_quotas}
        if any(
            buffered[name] < quota.batch_floor
            for name, quota in self.task_quotas.items()
        ):
            return None
        counts = {
            name: min(buffered[name], quota.batch_groups)
            for name, quota in self.task_quotas.items()
        }
        deficit = self.rollout_batch_size - sum(counts.values())
        for name in self.task_quotas:
            if deficit <= 0:
                break
            take = min(buffered[name] - counts[name], deficit)
            counts[name] += take
            deficit -= take
        if deficit > 0:
            return None
        return counts

    def can_release(self) -> bool:
        if self.task_quotas is not None:
            return self._plan_release_counts() is not None
        return self._buffered_groups() >= self.rollout_batch_size

    def stale_group_ids(
        self, task: dict[str, Any], version: int, max_staleness: int
    ) -> list[int]:
        """Buffered groups too stale for the training version `version`.

        A group is too stale when `version - earliest generate version`
        exceeds `max_staleness`. The check runs here, at release time in
        the RolloutBufferWorker, rather than in the actor: dropping here
        returns the admission capacity so a replacement group is issued
        while the actor still trains.
        """
        stale = []
        for group_id, (metadata, _) in task["buffer"].items():
            earliest = metadata.earliest_version
            if earliest is not None and version - earliest > max_staleness:
                stale.append(group_id)
        return stale

    def release_groups(self) -> list[tuple[GroupMetadata, Any]]:
        """Take `rollout_batch_size` groups out of the buffer.

        In single-task mode, takes the oldest `rollout_batch_size` groups across
        all tasks. When `task_quotas` is configured, takes the oldest
        `quota.batch_groups` from each bucket and proportionally interleaves
        them so every contiguous actor DP shard receives a balanced bucket mix.

        Also clears the drops-since-release window of every task: the
        caller counts drops between consecutive releases.
        """
        if self.task_quotas is not None:
            plan = self._plan_release_counts()
            if plan is None:
                raise RuntimeError("release_groups() called before can_release().")
            bucket_queues = {
                name: deque(sorted(self._task(name)["buffer"])[: plan[name]])
                for name in self.task_quotas
            }
            bucket_targets = {name: len(q) for name, q in bucket_queues.items()}
            bucket_emitted = dict.fromkeys(bucket_queues, 0)
            buffered: list[tuple[int, str]] = []
            for _ in range(sum(bucket_targets.values())):
                active = [name for name, q in bucket_queues.items() if q]
                chosen = min(
                    active,
                    key=lambda name: (
                        (bucket_emitted[name] + 0.5) / bucket_targets[name],
                        bucket_queues[name][0],
                    ),
                )
                buffered.append((bucket_queues[chosen].popleft(), chosen))
                bucket_emitted[chosen] += 1
        else:
            buffered = sorted(
                (group_id, task_name)
                for task_name, task in self.tasks.items()
                for group_id in task["buffer"]
            )[: self.rollout_batch_size]
        entries = []
        issue_versions = []
        for group_id, task_name in buffered:
            task = self.tasks[task_name]
            entries.append(task["buffer"].pop(group_id))
            task["group_sample_indices"].pop(group_id, None)
            issue_versions.append(task["issue_versions"].pop(group_id, None))
            if group_id in self._restored_group_ids:
                self._restored_group_ids.discard(group_id)
                self._restored_released += 1
        known = [version for version in issue_versions if version is not None]
        if known:
            self._step_batch_issue_versions = len(set(known))
            self._step_batch_oldest_issue_version_ratio = known.count(min(known)) / len(
                known
            )
        for task in self.tasks.values():
            task["drops_since_release"] = {}
        # Handing groups to the actor freed buffer capacity; admission
        # may issue replacements while the actor trains.
        self._admission_event.set()
        return entries

    def get_step_metrics(self) -> dict:
        """Drain the per-step counters and read the gauges.

        Called once per training step; the window between calls is the
        step duration the admission-wait ratios are taken against. A
        wait still in progress is charged up to this read (the next
        window then accrues from here), so a long wait spanning several
        steps lands in each of them and no ratio exceeds 1.
        """
        now = time.monotonic()
        if self._ongoing_wait_start is not None:
            self._step_admission_wait[self._ongoing_wait_reason] += now - max(
                self._ongoing_wait_start, self._metrics_window_start
            )
            self._ongoing_wait_start = now
        window = now - self._metrics_window_start
        metrics = {
            "size": self._buffered_groups(),
            "issued_groups": self._step_issued_groups,
            "dropped_groups": self._step_dropped_groups,
            "inflight_groups": self.inflight_groups(),
            "inflight_group_limit": self._inflight_group_limit(),
            "batch_issue_versions": self._step_batch_issue_versions,
            "batch_oldest_issue_version_ratio": self._step_batch_oldest_issue_version_ratio,
            "admission_wait_buffer_full": (
                self._step_admission_wait["buffer_full"] / window if window > 0 else 0.0
            ),
            "admission_wait_inflight_limit": (
                self._step_admission_wait["inflight_limit"] / window
                if window > 0
                else 0.0
            ),
            "repeatedly_dropped_prompts": sum(
                len(task["repeatedly_dropped_samples"]) for task in self.tasks.values()
            ),
        }
        for reason, count in self._step_dropped_by_reason.items():
            metrics[f"dropped_{reason}"] = count
        if self.task_quotas is not None:
            for name, quota in self.task_quotas.items():
                metrics[f"task/{name}/buffered"] = self._task_buffered(name)
                metrics[f"task/{name}/inflight"] = self._task_inflight(name)
                metrics[f"task/{name}/inflight_limit"] = quota.max_inflight_groups
                metrics[f"task/{name}/issued_groups"] = self._step_task_issued.get(
                    name, 0
                )
                metrics[f"task/{name}/dropped_groups"] = self._step_task_dropped.get(
                    name, 0
                )
        self._step_issued_groups = 0
        self._step_dropped_groups = 0
        self._step_dropped_by_reason = {}
        self._step_task_issued = {}
        self._step_task_dropped = {}
        self._step_admission_wait = {
            "buffer_full": 0.0,
            "inflight_limit": 0.0,
        }
        self._step_batch_issue_versions = 0
        self._step_batch_oldest_issue_version_ratio = 0.0
        self._metrics_window_start = now
        return metrics


class RolloutBufferWorker(Worker):
    """Runs on the driver's node.

    Two payload layouts reach this worker. Without the session server the
    finished `DynamicRolloutResult` passes through here on its way to the
    actor; with the session server only the group metadata travels here,
    the payload waits in its channel, and the release puts a
    `GroupDelivery` pointing at it on the actor's channel. The dataloader, the admission
    capacity and the buffer state live in this worker, so a checkpoint
    counts as complete only after its `data/data.pt` (written last)
    exists.
    """

    def __init__(self, cfg: DictConfig, train_dataset: Dataset):
        super().__init__()
        self.cfg = cfg
        self.buffer = RolloutBuffer(cfg, train_dataset)
        down_sampling_cfg = cfg.algorithm.get("down_sampling", None) or {}
        down_sampling_config = down_sampling_cfg.get("down_sampling_config", None) or {}
        self.reject_equal_reward = bool(
            down_sampling_cfg.get("do_down_sampling", False)
            and down_sampling_config.get("reject_equal_reward", False)
        )
        self.max_actor_accept_staleness = OmegaConf.select(
            cfg, "agentloop.max_actor_accept_staleness", default=None
        )
        self.max_dropped_groups_per_step = (
            cfg.rollout_buffer.max_dropped_groups_per_step
        )
        # Agent task name stamped on every issued request; the buffer keys
        # its per-task state by it. Required in async training.
        self.task_name = OmegaConf.select(cfg, "agentloop.task_name", default=None)
        self._resident_task: Optional[asyncio.Task] = None
        self._data_iter = None
        self._bucket_iters: dict[str, Any] = {}
        self._bucket_pending: dict[str, deque[tuple[Any, int]]] = {
            name: deque() for name in (self.buffer.task_quotas or {})
        }
        self._rollout_channel: Optional[Channel] = None
        # Payload channels behind the metadata this worker buffers, set by
        # run_continuously; payloads are released through these.
        self._payload_channels: list[Channel] = []
        self._pending_fetch: Optional[asyncio.Future] = None
        self._progress_log_interval = int(
            cfg.rollout_buffer.get("progress_log_interval", 10)
        )
        self._progress_groups_total = 0
        self._progress_equal_reward_dropped = 0
        self._progress_other_dropped = 0
        self._progress_reward_sum = 0.0
        self._progress_reward_count = 0
        persist_dir = OmegaConf.select(cfg, "rollout_buffer.persist_dir", default=None)
        self._persist_dir: Optional[str] = (
            os.path.abspath(persist_dir) if persist_dir else None
        )
        self._persist_shared_fs = bool(
            OmegaConf.select(cfg, "rollout_buffer.persist_shared_fs", default=True)
        )
        self._persist_seq = 0
        self._persisted_files: dict[int, str] = {}
        self._restoring = False

    def _record_progress(
        self,
        *,
        rewards: Optional[list[float]] = None,
        drop_reason: Optional[str] = None,
    ) -> None:
        self._progress_groups_total += 1
        if rewards:
            self._progress_reward_sum += float(sum(rewards))
            self._progress_reward_count += len(rewards)
        if drop_reason == "equal_reward":
            self._progress_equal_reward_dropped += 1
        elif drop_reason is not None:
            self._progress_other_dropped += 1
        if (
            self._progress_log_interval > 0
            and self._progress_groups_total % self._progress_log_interval == 0
        ):
            mean_reward = (
                self._progress_reward_sum / self._progress_reward_count
                if self._progress_reward_count > 0
                else 0.0
            )
            bucket_summary = ""
            if self.buffer.task_quotas is not None:
                parts = [
                    f"{name}: buf={self.buffer._task_buffered(name)}/{quota.batch_groups} "
                    f"inf={self.buffer._task_inflight(name)}/{quota.max_inflight_groups}"
                    for name, quota in self.buffer.task_quotas.items()
                ]
                bucket_summary = f" [{'; '.join(parts)}]"
            self.log_info(
                f"RolloutBuffer progress: finished={self._progress_groups_total} "
                f"buffered={self.buffer._buffered_groups()}/{self.buffer.rollout_batch_size} "
                f"inflight={self.buffer.inflight_groups()} "
                f"equal_reward={self._progress_equal_reward_dropped} "
                f"other_dropped={self._progress_other_dropped} "
                f"mean_reward={mean_reward:.4f}{bucket_summary}"
            )

    @staticmethod
    def _write_record_atomic(path: str, record: dict[str, Any]) -> None:
        tmp_path = f"{path}.tmp"
        try:
            torch.save(record, tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    @staticmethod
    def _unlink_if_exists(path: str) -> None:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass

    async def _remove_file(self, path: str) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._unlink_if_exists, path)

    async def _persist_metadata_index(
        self, result: Any, metadata: GroupMetadata, task_name: Optional[str]
    ) -> Optional[str]:
        """Persist lightweight group metadata (never SessionServer payload bytes).

        On the SessionServer path, full payloads are spilled to disk directly by
        the rollout-side ``PayloadCollector``; this worker only peeks the
        lightweight :class:`SpilledGroupPayload` handle and writes a small
        metadata index file for cross-restart recovery when shared storage is
        enabled.
        """
        assert self._persist_dir is not None
        loop = asyncio.get_running_loop()
        if result is None and metadata.payload_ref is not None:
            if not self._persist_shared_fs:
                return None
            ref = metadata.payload_ref
            channel = payload_channel_for(ref.locator, self._payload_channels)
            peeked = await channel.peek_all(key=ref.key, async_op=True).async_wait()
            spilled: Optional[SpilledGroupPayload] = None
            for entry in peeked:
                candidate = getattr(entry, "item", entry)
                if isinstance(candidate, SpilledGroupPayload):
                    spilled = candidate
                    break
            if spilled is None:
                return None
            local_mkdir_safe(self._persist_dir)
            self._persist_seq += 1
            file_path = os.path.join(
                self._persist_dir,
                f"{_PERSIST_FILE_PREFIX}{time.time_ns():020d}_{self._persist_seq:08d}{_PERSIST_FILE_SUFFIX}",
            )
            record = {
                "format_version": _PERSIST_FORMAT_VERSION,
                "kind": "payload_index",
                "task_name": task_name,
                "metadata": replace(metadata, payload_ref=None),
                "payload_key": ref.key,
                "payload_path": spilled.path,
            }
            await loop.run_in_executor(
                None, self._write_record_atomic, file_path, record
            )
            return file_path

        local_mkdir_safe(self._persist_dir)
        self._persist_seq += 1
        file_path = os.path.join(
            self._persist_dir,
            f"{_PERSIST_FILE_PREFIX}{time.time_ns():020d}_{self._persist_seq:08d}{_PERSIST_FILE_SUFFIX}",
        )
        record = {
            "format_version": _PERSIST_FORMAT_VERSION,
            "kind": "direct_result",
            "task_name": task_name,
            "metadata": metadata,
            "result": result,
        }
        await loop.run_in_executor(None, self._write_record_atomic, file_path, record)
        return file_path

    async def _restore_persisted_groups(self) -> None:
        """Reload ready groups left in ``persist_dir`` from an interrupted run."""
        if self._persist_dir is None or not os.path.isdir(self._persist_dir):
            return
        loop = asyncio.get_running_loop()
        entries = sorted(
            await loop.run_in_executor(None, os.listdir, self._persist_dir)
        )
        candidate_files: list[str] = []
        for name in entries:
            full_path = os.path.join(self._persist_dir, name)
            if name.endswith(".tmp"):
                await self._remove_file(full_path)
            elif name.startswith(_PERSIST_FILE_PREFIX) and name.endswith(
                _PERSIST_FILE_SUFFIX
            ):
                candidate_files.append(full_path)
        restored = 0
        skipped_stale = 0
        skipped_equal_reward = 0
        skipped_invalid = 0
        referenced_payload_paths: set[str] = set()
        current_version = self.buffer.min_loaded_version()

        for file_path in candidate_files:
            try:
                record = await loop.run_in_executor(
                    None, lambda p=file_path: torch.load(p, weights_only=False)
                )
            except (
                OSError,
                EOFError,
                RuntimeError,
                ValueError,
                KeyError,
                pickle.UnpicklingError,
            ) as exc:
                self.log_warning(
                    f"Skipping unreadable persisted rollout buffer file "
                    f"{file_path}: {exc}"
                )
                await self._remove_file(file_path)
                skipped_invalid += 1
                continue

            if (
                not isinstance(record, dict)
                or record.get("format_version") != _PERSIST_FORMAT_VERSION
                or not isinstance(record.get("metadata"), GroupMetadata)
            ):
                self.log_warning(
                    f"Skipping persisted rollout buffer file with unsupported "
                    f"format: {file_path}"
                )
                await self._remove_file(file_path)
                skipped_invalid += 1
                continue

            metadata: GroupMetadata = record["metadata"]
            kind = record.get("kind")
            task_name = record.get("task_name", metadata.task_name)
            payload_path = (
                record.get("payload_path") if kind == "payload_index" else None
            )

            if self.buffer.task_quotas is not None:
                if task_name not in self.buffer.task_quotas:
                    self.log_warning(
                        f"Skipping persisted rollout group for unconfigured "
                        f"bucket {task_name!r} (configured: "
                        f"{sorted(self.buffer.task_quotas.keys())}): {file_path}"
                    )
                    await self._remove_file(file_path)
                    if isinstance(payload_path, str):
                        await self._remove_file(payload_path)
                    skipped_invalid += 1
                    continue
                quota = self.buffer.task_quotas[task_name]
                restore_cap = quota.max_ready_groups + quota.max_inflight_groups - 1
                if self.buffer._task_buffered(task_name) >= restore_cap:
                    self.log_warning(
                        f"Skipping surplus persisted group for bucket "
                        f"{task_name!r} (already restored {restore_cap}): {file_path}"
                    )
                    await self._remove_file(file_path)
                    if isinstance(payload_path, str):
                        await self._remove_file(payload_path)
                    skipped_invalid += 1
                    continue

            if self.reject_equal_reward and rewards_all_equal(metadata.rewards):
                await self._remove_file(file_path)
                if isinstance(payload_path, str):
                    await self._remove_file(payload_path)
                skipped_equal_reward += 1
                continue

            if (
                self.max_actor_accept_staleness is not None
                and current_version is not None
                and metadata.earliest_version is not None
                and abs(current_version - metadata.earliest_version)
                > self.max_actor_accept_staleness
            ):
                await self._remove_file(file_path)
                if isinstance(payload_path, str):
                    await self._remove_file(payload_path)
                skipped_stale += 1
                continue

            if kind == "payload_index":
                if not isinstance(payload_path, str) or not os.path.exists(
                    payload_path
                ):
                    self.log_warning(
                        f"Skipping persisted metadata index whose spilled payload "
                        f"file is missing: {payload_path!r}"
                    )
                    await self._remove_file(file_path)
                    skipped_invalid += 1
                    continue
                metadata = replace(
                    metadata,
                    payload_ref=PayloadRef(
                        locator=file_payload_locator_for(payload_path),
                        key=record.get("payload_key", 0),
                    ),
                )
                referenced_payload_paths.add(os.path.abspath(payload_path))
                result = None
            elif kind == "direct_result":
                result = record.get("result")
                if result is None:
                    self.log_warning(
                        f"Skipping persisted direct rollout file missing result: "
                        f"{file_path}"
                    )
                    await self._remove_file(file_path)
                    skipped_invalid += 1
                    continue
            else:
                self.log_warning(
                    f"Skipping persisted rollout buffer file with unknown kind "
                    f"{kind!r}: {file_path}"
                )
                await self._remove_file(file_path)
                skipped_invalid += 1
                continue

            group_id = self.buffer.restore_group(result, metadata, task_name=task_name)
            self._persisted_files[group_id] = file_path
            restored += 1

        payloads_dir = os.path.join(self._persist_dir, "payloads")
        pruned_orphans = 0
        if os.path.isdir(payloads_dir):
            payload_entries = await loop.run_in_executor(None, os.listdir, payloads_dir)
            for name in payload_entries:
                full_path = os.path.abspath(os.path.join(payloads_dir, name))
                if full_path not in referenced_payload_paths:
                    await self._remove_file(full_path)
                    pruned_orphans += 1

        self.log_info(
            f"RolloutBuffer restored {restored} ready group(s) from "
            f"{self._persist_dir} (skipped {skipped_stale} stale, "
            f"{skipped_equal_reward} equal_reward, {skipped_invalid} invalid, "
            f"pruned {pruned_orphans} orphan spilled payload(s); "
            f"buffered={self.buffer._buffered_groups()}/{self.buffer.rollout_batch_size})."
        )

    async def run_continuously(
        self,
        agent_output_channel: Channel,
        dataloader_channel: Channel,
        rollout_channel: Channel,
        payload_channels: Optional[list[Channel]] = None,
    ):
        """Admit prompts and buffer finished groups until `stop()`.

        Two coroutines: admission issues prompts from the dataloader onto
        `dataloader_channel` as the capacity allows; receive buffers
        results from `agent_output_channel` and dispatches a pending
        release onto `rollout_channel`. `payload_channels` back the
        metadata-only (session server) results; without them a payload
        ref cannot be resolved and a drop cannot release its payload. A
        failure of either ends this method; a stop cancels both and
        returns normally.
        """
        assert self._resident_task is None, "the resident method is already running."
        self._resident_task = asyncio.current_task()
        self._rollout_channel = rollout_channel
        self._payload_channels = list(payload_channels or [])
        admission: Optional[asyncio.Task] = None
        receive: Optional[asyncio.Task] = None
        try:
            self._restoring = True
            try:
                await self._restore_persisted_groups()
            finally:
                self._restoring = False
            if (
                self.buffer.pending_release_version is not None
                and self.buffer.can_release()
            ):
                await self._dispatch_release(rollout_channel)
            admission = asyncio.create_task(self._run_admission(dataloader_channel))
            receive = asyncio.create_task(
                self._run_receive(agent_output_channel, rollout_channel)
            )
            await asyncio.gather(admission, receive)
        except asyncio.CancelledError:
            # stop(): in-flight prompts are dropped, the run is ending.
            return
        finally:
            self._resident_task = None
            tasks = [task for task in (admission, receive) if task is not None]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    async def _next_batch(self) -> Any:
        """Pull the next dataloader batch without blocking the event loop.

        A cold `next()` can block on disk even with prefetching workers;
        blocking the loop would stall receive and the RPCs sharing it.
        Restarts the dataloader at the end of an epoch.
        """
        if self._data_iter is None:
            self._data_iter = iter(self.buffer.dataloader)

        def _next():
            return next(self._data_iter, None)

        batch = await self._run_fetch(_next)
        if batch is None:
            self._data_iter = iter(self.buffer.dataloader)
            batch = await self._run_fetch(_next)
        return batch

    async def _run_fetch(self, fetch) -> Any:
        """Run one dataloader access in the executor and record the future.

        `save_checkpoint` awaits the recorded future first: a
        `state_dict()` taken while a `next()` is still running in the
        thread pool would race with it (StatefulDataLoader is not
        thread-safe).
        """
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(None, fetch)
        self._pending_fetch = future
        try:
            return await future
        finally:
            if self._pending_fetch is future:
                self._pending_fetch = None

    async def _next_bucket_batch(self, bucket: str) -> Any:
        """Pull the next collated batch for ``bucket`` without blocking the loop."""
        loader = self.buffer.bucket_dataloaders[bucket]
        data_iter = self._bucket_iters.get(bucket)
        if data_iter is None:
            data_iter = iter(loader)
            self._bucket_iters[bucket] = data_iter

        def _next():
            return next(self._bucket_iters[bucket], None)

        batch = await self._run_fetch(_next)
        if batch is None:
            self._bucket_iters[bucket] = iter(loader)
            batch = await self._run_fetch(_next)
        return batch

    async def _next_item_for_bucket(self, bucket: str) -> tuple[Any, int]:
        pending = self._bucket_pending[bucket]
        while not pending:
            batch = await self._next_bucket_batch(bucket)
            sample_indices = batch["idx"].tolist()
            self.buffer.num_samples_fetched += len(sample_indices)
            requests = build_rollout_requests_from_batch(
                batch,
                group_size=self.cfg.algorithm.group_size,
                split_size=len(batch["prompt"]),
            )
            pending.extend(zip(requests, sample_indices))
        return pending.popleft()

    async def _run_admission(self, dataloader_channel: Channel):
        if self.buffer.task_quotas is not None:
            while True:
                bucket = await self.buffer.wait_for_admissible_bucket()
                request, sample_idx = await self._next_item_for_bucket(bucket)
                if not self.buffer.can_admit_bucket(bucket):
                    self._bucket_pending[bucket].appendleft((request, sample_idx))
                    continue
                group_id, _ = self.buffer.issue_group(sample_idx, bucket)
                request.group_ids = [group_id]
                request.task_names = [bucket]
                await dataloader_channel.put(request, async_op=True).async_wait()

        while True:
            batch = await self._next_batch()
            sample_indices = batch["idx"].tolist()
            self.buffer.num_samples_fetched += len(sample_indices)
            # One request carries one group (one prompt): the agent loop
            # starts one task per request and groups complete
            # independently, so a finished group can be buffered as soon
            # as it alone is done.
            for request, sample_idx in zip(
                build_rollout_requests_from_batch(
                    batch,
                    group_size=self.cfg.algorithm.group_size,
                    split_size=len(batch["prompt"]),
                ),
                sample_indices,
            ):
                await self.buffer.wait_for_admission_slot()
                group_id, _ = self.buffer.issue_group(sample_idx, self.task_name)
                request.group_ids = [group_id]
                request.task_names = [self.task_name]
                await dataloader_channel.put(request, async_op=True).async_wait()

    async def _run_receive(
        self, agent_output_channel: Channel, rollout_channel: Channel
    ):
        # Group filtering runs here rather than in RewardWorker so that a
        # dropped group returns its admission capacity and gets replaced.
        while True:
            result = await agent_output_channel.get(async_op=True).async_wait()
            if isinstance(result, DiscardedGroup):
                # The session server already released (or never wrote) the
                # payload of a group it discarded, so this path must not.
                self.buffer.drop_group(
                    result.group_id,
                    result.reason,
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                )
                self._record_progress(drop_reason=result.reason)
                continue
            if isinstance(result, GroupMetadata):
                # With the session server: the payload waits in its channel
                # behind the metadata's ref; nothing of it passes through.
                metadata = result
                result = None
            else:
                metadata = result.group_metadata()
            if self.reject_equal_reward and rewards_all_equal(metadata.rewards):
                await self._release_payload(metadata)
                self.buffer.drop_group(
                    metadata.group_id,
                    "equal_reward",
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                )
                self._record_progress(
                    rewards=metadata.rewards, drop_reason="equal_reward"
                )
                continue
            if (
                self.max_actor_accept_staleness is not None
                and metadata.earliest_version is not None
                and self.buffer.min_loaded_version() is not None
                and self.buffer.min_loaded_version() - metadata.earliest_version
                > self.max_actor_accept_staleness
            ):
                # First pass at receive time against the current loaded
                # version; release_batch re-checks against the version the
                # training batch actually runs under, which is the
                # authoritative one.
                await self._release_payload(metadata)
                self.buffer.drop_group(
                    metadata.group_id,
                    "stale",
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                )
                self._record_progress(rewards=metadata.rewards, drop_reason="stale")
                continue
            if (
                self._persist_dir is not None
                and metadata.group_id is not None
                and metadata.group_id in self.buffer.group_tasks
            ):
                task_name = self.buffer.group_tasks[metadata.group_id]
                persisted_path = await self._persist_metadata_index(
                    result, metadata, task_name
                )
                if persisted_path is not None:
                    self._persisted_files[metadata.group_id] = persisted_path
            self.buffer.record_result(result, metadata)
            self._record_progress(rewards=metadata.rewards)
            if (
                self.buffer.pending_release_version is not None
                and self.buffer.can_release()
            ):
                await self._dispatch_release(rollout_channel)

    async def _dispatch_release(self, rollout_channel: Channel):
        version = self.buffer.pending_release_version
        self.buffer.pending_release_version = None
        if self.max_actor_accept_staleness is not None:
            # Release-time check against the version the training batch
            # actually runs under; the receive-time check only prunes
            # early. The check runs here, not in the actor: dropping here
            # returns the admission capacity so a replacement is issued
            # while the actor still trains.
            for task_name, task in list(self.buffer.tasks.items()):
                for group_id in self.buffer.stale_group_ids(
                    task, version, self.max_actor_accept_staleness
                ):
                    # Read the entry before drop_group pops it: the
                    # payload ref is what tells where to release.
                    metadata = task["buffer"][group_id][0]
                    await self._release_payload(metadata)
                    self.buffer.drop_group(
                        group_id,
                        "stale",
                        self.max_dropped_groups_per_step,
                        already_buffered=True,
                        task_name=task_name,
                    )
        if not self.buffer.can_release():
            # Stale drops emptied the batch; keep the request pending and
            # let the receive coroutine dispatch once replacements arrive.
            self.buffer.pending_release_version = version
            return
        for metadata, result in self.buffer.release_groups():
            persisted_path = self._persisted_files.pop(metadata.group_id, None)
            if persisted_path is not None:
                await self._remove_file(persisted_path)
            if result is None:
                delivery = GroupDelivery(
                    group_id=metadata.group_id,
                    task_name=metadata.task_name,
                    payload_ref=metadata.payload_ref,
                )
                await rollout_channel.put(delivery, async_op=True).async_wait()
            else:
                await rollout_channel.put(result, async_op=True).async_wait()

    async def _release_payload(self, metadata: GroupMetadata) -> None:
        """Drop a discarded group's payload from disk or its channel.

        The actor fetches payloads by key, so a group dropped here would
        never be fetched and its queue or persisted file would leak. For
        SessionServer payloads spilled by ``PayloadCollector``, calling
        ``channel.remove_key`` triggers ``PayloadCollector.on_remove_key`` to
        delete the file locally on the rollout node without moving bytes
        through Node 0.
        """
        persisted_path = self._persisted_files.pop(metadata.group_id, None)
        ref = metadata.payload_ref
        if ref is not None:
            file_path = file_payload_path_for(ref.locator)
            if file_path is not None:
                await self._remove_file(file_path)
            else:
                channel = payload_channel_for(ref.locator, self._payload_channels)
                await channel.remove_key(key=ref.key, async_op=True).async_wait()
        if persisted_path is not None:
            await self._remove_file(persisted_path)

    async def release_batch(self, version: int):
        """Request a training batch of the oldest buffered groups.

        If the buffer already holds a full batch it is dispatched from
        here; otherwise the request is held and dispatched by the receive
        coroutine once enough groups have arrived.
        """
        assert self.buffer.pending_release_version is None, (
            "a release request is already pending; the runner must wait "
            "for the actor to consume the previous batch before releasing "
            "the next one."
        )
        assert self._rollout_channel is not None, (
            "release_batch was called before run_continuously wired the "
            "rollout channel."
        )
        self.buffer.pending_release_version = version
        if not self._restoring and self.buffer.can_release():
            await self._dispatch_release(self._rollout_channel)

    async def set_loaded_versions(self, versions: dict[int, int]):
        self.buffer.set_loaded_versions(versions)

    async def update_capacity(
        self,
        max_inflight_groups: Optional[int] = None,
        max_buffered_groups: Optional[int] = None,
        task_inflight_limits: Optional[dict[str, int]] = None,
    ) -> tuple[int, int]:
        """Dynamically update admission limits on the running buffer."""
        updated = self.buffer.update_capacity(
            max_inflight_groups=max_inflight_groups,
            max_buffered_groups=max_buffered_groups,
            task_inflight_limits=task_inflight_limits,
        )
        self.log_info(
            f"RolloutBuffer capacity updated: max_inflight_groups={updated[0]}, "
            f"max_buffered_groups={updated[1]}"
        )
        return updated

    async def get_metrics(self) -> dict:
        return self.buffer.get_step_metrics()

    async def save_checkpoint(self, path: str):
        """Write the dataloader state to `path/data.pt` atomically."""
        if self._pending_fetch is not None:
            await self._pending_fetch
        if self.buffer.task_quotas is not None:
            state_dict = {
                _MULTI_BUCKET_CKPT_KEY: True,
                "buckets": {
                    name: loader.state_dict()
                    for name, loader in self.buffer.bucket_dataloaders.items()
                },
            }
        else:
            assert self.buffer.dataloader is not None
            state_dict = self.buffer.dataloader.state_dict()
        dropped = sum(
            sum(task["num_dropped_groups"].values())
            for task in self.buffer.tasks.values()
        )
        finished = sum(
            task["num_finished_groups"] for task in self.buffer.tasks.values()
        )
        released = finished - dropped - self.buffer._buffered_groups()
        # The dataloader runs ahead of training: a resume restores the
        # weight checkpoint, so everything this process took beyond the
        # released groups is skipped (in flight, buffered, or fetched
        # but not yet issued). Dropped groups are subtracted: their
        # prompts are never re-issued, resume or not. Groups restored
        # from disk were not fetched by this process's dataloader.
        skipped = (
            self.buffer.num_samples_fetched
            - (released - self.buffer._restored_released)
            - (dropped - self.buffer._restored_dropped)
        )
        self.log_info(
            f"RolloutBuffer checkpoint: fetched "
            f"{self.buffer.num_samples_fetched} samples, {released} "
            f"groups released to training, {dropped} dropped; a resume "
            f"will skip {skipped} prompts that were issued ahead of the "
            f"resume point."
        )
        local_mkdir_safe(path)
        local_path = os.path.join(path, "data.pt")
        tmp_path = f"{local_path}.tmp"
        try:
            torch.save(state_dict, tmp_path)
            os.replace(tmp_path, local_path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    async def load_checkpoint(self, path: str, start_step: int):
        """Load the dataloader state; `start_step` is accepted for the
        synchronous runner's checkpoint interface and unused here (admission
        does not depend on the training step).

        Only the dataloader state depends on `data.pt` existing; without
        it the buffer starts from the beginning of the dataset.
        """
        local_path = os.path.join(path, "data.pt")
        if not os.path.exists(local_path):
            self.log_warning(
                f"No dataloader state found at {local_path}; the buffer "
                f"starts from the beginning of the dataset."
            )
            return
        state_dict = torch.load(local_path, weights_only=False)
        if self.buffer.task_quotas is not None:
            if not (
                isinstance(state_dict, dict) and state_dict.get(_MULTI_BUCKET_CKPT_KEY)
            ):
                self.log_warning(
                    f"Checkpoint {local_path} is not in multi-bucket format; "
                    "starting bucket dataloaders from the beginning."
                )
                return
            self._bucket_iters.clear()
            for pending in self._bucket_pending.values():
                pending.clear()
            buckets = state_dict.get("buckets") or {}
            for name, loader in self.buffer.bucket_dataloaders.items():
                if name in buckets:
                    loader.load_state_dict(buckets[name])
                else:
                    self.log_warning(
                        f"Bucket {name!r} not found in checkpoint {local_path}; "
                        "starting this bucket from the beginning."
                    )
            return

        if isinstance(state_dict, dict) and state_dict.get(_MULTI_BUCKET_CKPT_KEY):
            self.log_warning(
                f"Checkpoint {local_path} is in multi-bucket format but "
                "task_quotas is disabled; starting dataloader from the beginning."
            )
            return
        assert self.buffer.dataloader is not None
        self.buffer.dataloader.load_state_dict(state_dict)

    async def stop(self):
        """Cancel the resident coroutines; in-flight prompts are dropped."""
        if self._resident_task is not None and not self._resident_task.done():
            self._resident_task.cancel()

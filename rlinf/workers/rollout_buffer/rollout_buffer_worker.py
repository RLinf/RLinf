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
import dataclasses
import math
import os
import time
from typing import Any, Optional

import torch
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from torch.utils.data import ConcatDataset, Dataset, RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from rlinf.data.schema.reasoning_requests import build_rollout_requests_from_batch
from rlinf.data.schema.reasoning_results import (
    DiscardedGroup,
    GroupDelivery,
    GroupMetadata,
    TrajectoryFinished,
)
from rlinf.scheduler import Channel, Worker
from rlinf.utils.down_sampling import rewards_all_equal
from rlinf.utils.runner_utils import local_mkdir_safe
from rlinf.workers.rollout.session_server.payload import payload_channel_for
from rlinf.workers.rollout_buffer.difficulty_sampler import (
    DifficultySamplerConfig,
    HierarchicalDifficultySampler,
)

_ROBOPAINT_PASS_THRESHOLD = 0.5


def _sampler_outcome_rewards(
    task_name: Optional[str],
    rewards: Optional[list[float]],
    *,
    is_single_robopaint: bool = False,
) -> Optional[list[float]]:
    """Convert raw task rewards into DifficultyAwareSampler outcome signals."""
    if rewards is None:
        return None
    if task_name == "robopaint" or (
        is_single_robopaint and task_name in (None, "rpent")
    ):
        return [
            1.0 if (r is not None and float(r) >= _ROBOPAINT_PASS_THRESHOLD) else 0.0
            for r in rewards
        ]
    return rewards


def _with_sample_idx(raw_item: Any, idx: int) -> Any:
    """Return a copy of a dataset entry (``DatasetItem`` dataclass or dict) with ``idx`` set."""
    if isinstance(raw_item, dict):
        item = dict(raw_item)
        item["idx"] = idx
        return item
    if dataclasses.is_dataclass(raw_item) and not isinstance(raw_item, type):
        return dataclasses.replace(raw_item, idx=idx)
    raw_item.idx = idx
    return raw_item


class RolloutBuffer:
    """State and decisions of the buffered rollout pipeline, no channels.

    One admission coroutine issues prompts and one receive coroutine
    buffers finished groups; both run on the worker's event loop, so no
    method here needs locking. The admission unit is one query group (one
    prompt); `rollout_batch_size` groups form one training batch.

    Each issued group reserves a buffer slot until release or discard.
    Episode slots return individually as trajectories finish. An explicit
    group concurrency limit also bounds the number of unfinished groups.
    """

    def __init__(self, cfg: DictConfig, train_dataset: Dataset):
        self.rollout_batch_size = cfg.data.rollout_batch_size
        self.group_size = int(cfg.algorithm.get("group_size", 1))
        self.max_inflight_groups = cfg.rollout_buffer.get("max_inflight_groups")
        self.max_buffered_groups = cfg.rollout_buffer.max_buffered_groups
        raw_max_ep = cfg.rollout_buffer.get("max_inflight_episodes", None)
        self.max_inflight_episodes: Optional[int] = (
            None if raw_max_ep is None else int(raw_max_ep)
        )
        if (
            self.max_inflight_episodes is not None
            and self.max_inflight_episodes < self.group_size
        ):
            raise ValueError(
                f"rollout_buffer.max_inflight_episodes ({self.max_inflight_episodes}) "
                f"must be >= algorithm.group_size ({self.group_size})"
            )
        self.min_groups_per_task: dict[str, int] = {}
        self.max_groups_per_task: dict[str, int] = {}
        self.max_inflight_per_task: dict[str, int] = {}
        self.max_inflight_episodes_per_task: dict[str, int] = {}
        self.max_buffered_per_task: dict[str, int] = {}
        self.task_names_order: list[str] = []
        self._init_task_quotas(cfg)
        self.difficulty_sampler_cfg = DifficultySamplerConfig.from_cfg(
            cfg.rollout_buffer.get("difficulty_sampler", None)
        )
        self.release_step = 0
        self.task_datasets: dict[str, Dataset] = {}
        self.task_samplers: dict[str, HierarchicalDifficultySampler] = {}
        self.single_dataset: Optional[Dataset] = None
        self.single_sampler: Optional[HierarchicalDifficultySampler] = None
        rpent_envs_cfg = OmegaConf.select(cfg, "env.rpent", default=None)
        self._is_single_robopaint = (
            bool(
                rpent_envs_cfg
                and hasattr(rpent_envs_cfg, "keys")
                and list(rpent_envs_cfg.keys()) == ["robopaint"]
            )
            or str(OmegaConf.select(cfg, "tools.rpent.environment", default=""))
            == "robopaint"
        )
        # Equal-reward surplus throttle threshold per task per step: prevents a
        # floor-0 hard env or mastered fast env from spinning indefinitely or
        # tripping max_dropped_groups_per_step.
        raw_eq_limit = cfg.rollout_buffer.get("max_equal_reward_drops_per_step", None)
        self.max_equal_reward_drops_per_step: int = (
            int(raw_eq_limit)
            if raw_eq_limit is not None
            else max(64, 4 * self.rollout_batch_size)
        )
        raw_ready_factor = cfg.rollout_buffer.get("max_ready_buffer_factor", 1.3)
        if raw_ready_factor is None:
            raw_ready_factor = 1.3
        if isinstance(raw_ready_factor, bool) or not isinstance(
            raw_ready_factor, (int, float)
        ):
            raise ValueError(
                "rollout_buffer.max_ready_buffer_factor must be a finite number >= 1.0, "
                f"got {raw_ready_factor!r}"
            )
        self.max_ready_buffer_factor: float = float(raw_ready_factor)
        if (
            not math.isfinite(self.max_ready_buffer_factor)
            or self.max_ready_buffer_factor < 1.0
        ):
            raise ValueError(
                "rollout_buffer.max_ready_buffer_factor must be >= 1.0, "
                f"got {self.max_ready_buffer_factor!r}"
            )
        # Per-task state, keyed by task name; a task's dict is created at
        # its first issued group (or pre-initialized for required quota tasks).
        self.tasks: dict[str, dict[str, Any]] = {}
        for task_name in self.task_names_order:
            self._task(task_name)
        # Task name of every issued but not-yet-released group, so a
        # result, discard, or release finds the owning task without
        # trusting the producer's task stamp.
        self.group_tasks: dict[int, str] = {}
        # Counters drained by get_step_metrics(); the gauges (buffer
        # size, in-flight count) are read live when it is called.
        self._step_issued_groups = 0
        self._step_received_groups = 0
        self._step_received_by_task: dict[str, int] = {}
        self._step_dropped_groups = 0
        self._step_dropped_by_reason: dict[str, int] = {}
        self._step_equal_positive_drops = 0
        self._step_equal_zero_drops = 0
        self._step_equal_positive_by_task: dict[str, int] = {}
        self._step_equal_zero_by_task: dict[str, int] = {}
        self._step_ipw_numer = 0.0
        self._step_ipw_denom = 0.0
        self._step_ipw_task_numer: dict[str, float] = {}
        self._step_ipw_task_denom: dict[str, float] = {}
        self._step_ipw_paint_pass_numer = 0.0
        self._step_ipw_paint_pass_denom = 0.0
        self._step_admission_wait: dict[str, float] = {
            "buffer_full": 0.0,
            "inflight_limit": 0.0,
            "episode_limit": 0.0,
        }
        # The wait currently in progress (start time and block reason),
        # None while admission is not suspended. get_step_metrics charges
        # it up to the read so a wait spanning several windows lands in
        # each of them instead of entirely in the one where it ended.
        self._ongoing_wait_start: Optional[float] = None
        self._ongoing_wait_reason: Optional[str] = None
        self._step_batch_issue_versions = 0
        self._step_batch_oldest_issue_version_ratio = 0.0
        self._step_batch_task_counts: dict[str, int] = {}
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
        self._arrival_seq = 0
        self._rr_cursor = 0
        self.task_dataloaders: dict[str, StatefulDataLoader] = {}
        self._build_dataloader(cfg, train_dataset)
        if self.max_inflight_groups is None and (
            not self.task_dataloaders
            or self.task_dataloaders.keys()
            != self.max_inflight_episodes_per_task.keys()
        ):
            raise ValueError(
                "Episode admission requires a dataset and budget per task."
            )

    def _init_task_quotas(self, cfg: DictConfig) -> None:
        raw_min = cfg.rollout_buffer.get("min_groups_per_task", None)
        raw_max_grp = cfg.rollout_buffer.get("max_groups_per_task", None)
        raw_max_inf = cfg.rollout_buffer.get("max_inflight_per_task", None)
        raw_max_inf_ep = cfg.rollout_buffer.get("max_inflight_episodes_per_task", None)
        raw_max_buf = cfg.rollout_buffer.get("max_buffered_per_task", None)
        if raw_min is not None:
            raw_min = OmegaConf.to_container(raw_min, resolve=True)
            self.min_groups_per_task = {str(k): int(v) for k, v in raw_min.items()}
        if raw_max_grp is not None:
            raw_max_grp = OmegaConf.to_container(raw_max_grp, resolve=True)
            self.max_groups_per_task = {str(k): int(v) for k, v in raw_max_grp.items()}
        if raw_max_inf is not None:
            raw_max_inf = OmegaConf.to_container(raw_max_inf, resolve=True)
            self.max_inflight_per_task = {
                str(k): int(v) for k, v in raw_max_inf.items()
            }
        if raw_max_inf_ep is not None:
            raw_max_inf_ep = OmegaConf.to_container(raw_max_inf_ep, resolve=True)
            self.max_inflight_episodes_per_task = {
                str(k): int(v) for k, v in raw_max_inf_ep.items()
            }
            for task_k, ep_cap in self.max_inflight_episodes_per_task.items():
                if ep_cap < self.group_size:
                    raise ValueError(
                        f"rollout_buffer.max_inflight_episodes_per_task[{task_k!r}]="
                        f"{ep_cap} must be >= algorithm.group_size ({self.group_size})"
                    )
        if raw_max_buf is not None:
            raw_max_buf = OmegaConf.to_container(raw_max_buf, resolve=True)
            self.max_buffered_per_task = {
                str(k): int(v) for k, v in raw_max_buf.items()
            }

        rpent_envs = OmegaConf.select(cfg, "env.rpent", default=None)
        if rpent_envs:
            from rlinf.agents.rpent.simulators import mixed_simulators

            sims = mixed_simulators(cfg)
            self.task_names_order = list(sims.keys())
            sim_names = set(sims.keys())
            if not self.min_groups_per_task:
                self.min_groups_per_task = {
                    name: spec.rollout_groups for name, spec in sims.items()
                }
            elif set(self.min_groups_per_task.keys()) != sim_names:
                missing = sorted(sim_names - set(self.min_groups_per_task.keys()))
                extra = sorted(set(self.min_groups_per_task.keys()) - sim_names)
                raise ValueError(
                    "rollout_buffer.min_groups_per_task keys must match env.rpent "
                    f"(missing={missing}, extra={extra})."
                )
            if self.max_inflight_groups is None and not self.max_inflight_per_task:
                for name, spec in sims.items():
                    slots = spec.sampling_groups * self.group_size
                    self.max_inflight_episodes_per_task[name] = min(
                        slots, self.max_inflight_episodes_per_task.get(name, slots)
                    )
            elif not self.max_inflight_per_task:
                self.max_inflight_per_task = {
                    name: spec.sampling_groups for name, spec in sims.items()
                }
            elif set(self.max_inflight_per_task.keys()) != sim_names:
                missing = sorted(sim_names - set(self.max_inflight_per_task.keys()))
                extra = sorted(set(self.max_inflight_per_task.keys()) - sim_names)
                raise ValueError(
                    "rollout_buffer.max_inflight_per_task keys must match env.rpent "
                    f"(missing={missing}, extra={extra})."
                )
            for label, mapping in (
                ("max_groups_per_task", self.max_groups_per_task),
                ("max_buffered_per_task", self.max_buffered_per_task),
                (
                    "max_inflight_episodes_per_task",
                    self.max_inflight_episodes_per_task,
                ),
            ):
                extra = sorted(set(mapping.keys()) - sim_names)
                if extra:
                    raise ValueError(
                        f"rollout_buffer.{label} contains unknown env.rpent tasks: {extra}"
                    )
        elif self.min_groups_per_task or self.max_inflight_per_task:
            seen: list[str] = []
            for k in (
                *self.min_groups_per_task.keys(),
                *self.max_inflight_per_task.keys(),
                *self.max_groups_per_task.keys(),
                *self.max_buffered_per_task.keys(),
            ):
                if k not in seen:
                    seen.append(k)
            self.task_names_order = seen

        if any(v < 0 for v in self.min_groups_per_task.values()):
            raise ValueError("rollout_buffer.min_groups_per_task values must be >= 0")
        for task_name, cap in self.max_groups_per_task.items():
            floor = self.min_groups_per_task.get(task_name, 0)
            if cap < floor:
                raise ValueError(
                    f"rollout_buffer.max_groups_per_task[{task_name!r}]={cap} "
                    f"must be >= min_groups_per_task[{task_name!r}]={floor}"
                )
        for task_name, buf_cap in self.max_buffered_per_task.items():
            floor = self.min_groups_per_task.get(task_name, 0)
            if buf_cap < floor:
                raise ValueError(
                    f"rollout_buffer.max_buffered_per_task[{task_name!r}]={buf_cap} "
                    f"must be >= min_groups_per_task[{task_name!r}]={floor}"
                )
        if self.max_groups_per_task and len(self.max_groups_per_task) == len(
            self.task_names_order
        ):
            if sum(self.max_groups_per_task.values()) < self.rollout_batch_size:
                raise ValueError(
                    f"sum(max_groups_per_task)={sum(self.max_groups_per_task.values())} "
                    f"is less than rollout_batch_size={self.rollout_batch_size}"
                )
        for task_name, floor in self.min_groups_per_task.items():
            if floor > 0 and task_name in self.max_inflight_per_task:
                if self.max_inflight_per_task[task_name] <= 0:
                    raise ValueError(
                        f"rollout_buffer.max_inflight_per_task[{task_name!r}]="
                        f"{self.max_inflight_per_task[task_name]} must be > 0 when "
                        f"min_groups_per_task[{task_name!r}]={floor}"
                    )
        if sum(self.min_groups_per_task.values()) > self.rollout_batch_size:
            raise ValueError(
                f"sum(min_groups_per_task)={sum(self.min_groups_per_task.values())} "
                f"exceeds rollout_batch_size={self.rollout_batch_size}"
            )
        if sum(self.min_groups_per_task.values()) > self.max_buffered_groups:
            raise ValueError(
                f"sum(min_groups_per_task)={sum(self.min_groups_per_task.values())} "
                f"exceeds max_buffered_groups={self.max_buffered_groups}"
            )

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
                # Monotonic completion arrival order for FCFS surplus fill.
                "arrival_order": {},
                # Loaded version at issue time of every not-yet-released
                # group.
                "issue_versions": {},
                # Dataset sample index of each issued group, recorded at
                # issue time so a discard can count how often its prompt
                # was dropped.
                "group_sample_indices": {},
                # Issue-time subtask sampling weight w_g > 0 for IPW debiasing.
                "group_issue_weights": {},
                # Dataset sample indices dropped twice or more so far.
                "repeatedly_dropped_samples": set(),
                # Drop counts per dataset sample index (kept while > 0).
                "sample_drop_counts": {},
                # Drops since the last release, by reason.
                "drops_since_release": {},
                # Active (not-yet-finished) trajectories across in-flight groups.
                "active_episodes": 0,
                # Finished traj indexes per in-flight group_id for idempotent release.
                "finished_trajs": {},
            },
        )

    def _build_dataloader(self, cfg: DictConfig, train_dataset: Dataset):
        """Create the dataloader(s) behind the buffer.

        When multi-task quotas are paired with a ``ConcatDataset`` whose
        sub-datasets align with ``task_names_order``, builds one independent
        per-task dataloader so admission can guarantee every task's minimum
        floor without deadlocking behind faster tasks.
        """
        from rlinf.data.datasets.reasoning import collate_fn

        if (
            self.task_names_order
            and isinstance(train_dataset, ConcatDataset)
            and len(train_dataset.datasets) == len(self.task_names_order)
        ):
            base_seed = int(cfg.data.get("seed", 1))
            for idx, (task_name, sub_ds) in enumerate(
                zip(self.task_names_order, train_dataset.datasets, strict=True)
            ):
                if cfg.data.shuffle:
                    generator = torch.Generator()
                    generator.manual_seed(base_seed + idx)
                    sampler = RandomSampler(data_source=sub_ds, generator=generator)
                else:
                    sampler = SequentialSampler(data_source=sub_ds)
                dl = StatefulDataLoader(
                    dataset=sub_ds,
                    batch_size=1,
                    num_workers=cfg.data.num_workers,
                    drop_last=False,
                    collate_fn=collate_fn,
                    sampler=sampler,
                )
                assert len(dl) >= 1, (
                    f"Train dataloader for task {task_name!r} is empty!"
                )
                self.task_dataloaders[task_name] = dl
                self.task_datasets[task_name] = sub_ds
                if self.difficulty_sampler_cfg.enabled:
                    self.task_samplers[task_name] = HierarchicalDifficultySampler(
                        sub_ds,
                        self.difficulty_sampler_cfg,
                        seed=base_seed + idx,
                    )
            self.dataloader = None
            return

        self.single_dataset = train_dataset
        if self.difficulty_sampler_cfg.enabled:
            self.single_sampler = HierarchicalDifficultySampler(
                train_dataset,
                self.difficulty_sampler_cfg,
                seed=int(cfg.data.get("seed", 1)),
            )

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

    def set_loaded_versions(self, versions: dict[int, int]):
        """Record the version each rollout instance has loaded.

        Used by release-time staleness checks and the loaded-version
        metrics; admission does not depend on the loaded versions.
        """
        self.loaded_versions = dict(versions)

    def _min_loaded_version(self) -> int:
        return min(self.loaded_versions.values())

    def min_loaded_version(self) -> Optional[int]:
        """The smallest version any rollout instance has loaded."""
        return self._min_loaded_version() if self.loaded_versions else None

    def inflight_groups(self) -> int:
        """Issued groups whose results have not come back yet."""
        return sum(
            task["num_issued_groups"] - task["num_finished_groups"]
            for task in self.tasks.values()
        )

    def active_episodes(self) -> int:
        """Unfinished trajectories across all currently in-flight groups."""
        return sum(task.get("active_episodes", 0) for task in self.tasks.values())

    def _task_active_episodes(self, task_name: Optional[str]) -> int:
        return self._task(task_name).get("active_episodes", 0)

    def _buffered_groups(self) -> int:
        return sum(len(task["buffer"]) for task in self.tasks.values())

    def _admission_block_reason(self) -> Optional[str]:
        """Why admission is blocked right now, or None when it is not.

        Checked again after every wake-up: a wake does not imply a slot
        freed. Reports the in-flight limit first so a caller blocked by
        both learns the capacity reason. The second condition counts
        in-flight groups too: they enter the buffer on completion, so
        `buffer_full` means the buffer would be full once every in-flight
        group finishes.
        """
        if (
            self.max_inflight_groups is not None
            and self.inflight_groups() >= self.max_inflight_groups
        ):
            return "inflight_limit"
        if (
            self.max_inflight_episodes is not None
            and self.active_episodes() + self.group_size > self.max_inflight_episodes
        ):
            return "episode_limit"
        if self.inflight_groups() + self._buffered_groups() >= (
            self.max_buffered_groups
        ):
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
        task["active_episodes"] += self.group_size
        task["finished_trajs"][group_id] = set()
        self.group_tasks[group_id] = task_name
        self._step_issued_groups += 1
        task["group_sample_indices"][group_id] = sample_idx
        task_samplers = getattr(self, "task_samplers", {}) or {}
        sampler = (
            task_samplers.get(task_name)
            if task_name in task_samplers
            else getattr(self, "single_sampler", None)
        )
        w_g = sampler.sample_weight(sample_idx) if sampler is not None else 1.0
        task.setdefault("group_issue_weights", {})[group_id] = w_g
        issue_version = self._min_loaded_version() if self.loaded_versions else None
        if issue_version is not None:
            task["issue_versions"][group_id] = issue_version
        return group_id, issue_version

    def record_trajectory_finished(self, group_id: int, traj_index: int) -> bool:
        """Release one active-episode slot for a finished trajectory.

        Idempotent across duplicate notifications and safe if the group has
        already completed or been discarded. Wakes admission when a slot frees.
        """
        if group_id not in self.group_tasks:
            return False
        task = self._task(self.group_tasks[group_id])
        done_set = task["finished_trajs"].get(group_id)
        if (
            done_set is None
            or traj_index in done_set
            or len(done_set) >= self.group_size
        ):
            return False
        done_set.add(traj_index)
        task["active_episodes"] = max(0, task["active_episodes"] - 1)
        self._admission_event.set()
        return True

    def _release_group_active_episodes(
        self, task: dict[str, Any], group_id: int
    ) -> None:
        """Release all remaining active-episode slots owned by ``group_id``."""
        done_set = task["finished_trajs"].pop(group_id, None)
        remaining = self.group_size - (len(done_set) if done_set is not None else 0)
        if remaining > 0:
            task["active_episodes"] = max(0, task["active_episodes"] - remaining)

    def _record_ipw_outcome(
        self,
        task_name: Optional[str],
        raw_rewards: Optional[list[float]],
        weight: float,
    ) -> None:
        """Accumulate self-normalized Horvitz-Thompson IPW task reward for this step."""
        if not raw_rewards:
            return
        vals = [float(r) for r in raw_rewards if r is not None]
        if not vals:
            return
        w_g = float(weight) if weight and float(weight) > 1e-8 else 1.0
        inv_w = 1.0 / w_g
        mean_r = sum(vals) / len(vals)
        self._step_ipw_numer = getattr(self, "_step_ipw_numer", 0.0) + mean_r * inv_w
        self._step_ipw_denom = getattr(self, "_step_ipw_denom", 0.0) + inv_w
        if task_name is not None:
            t_num = getattr(self, "_step_ipw_task_numer", None)
            if t_num is None:
                t_num = {}
                self._step_ipw_task_numer = t_num
            t_den = getattr(self, "_step_ipw_task_denom", None)
            if t_den is None:
                t_den = {}
                self._step_ipw_task_denom = t_den
            t_num[task_name] = t_num.get(task_name, 0.0) + mean_r * inv_w
            t_den[task_name] = t_den.get(task_name, 0.0) + inv_w
        is_paint = task_name == "robopaint" or (
            getattr(self, "_is_single_robopaint", False)
            and task_name in (None, "rpent")
        )
        if is_paint:
            pass_vals = [1.0 if v >= _ROBOPAINT_PASS_THRESHOLD else 0.0 for v in vals]
            mean_pass = sum(pass_vals) / len(pass_vals)
            self._step_ipw_paint_pass_numer = (
                getattr(self, "_step_ipw_paint_pass_numer", 0.0) + mean_pass * inv_w
            )
            self._step_ipw_paint_pass_denom = (
                getattr(self, "_step_ipw_paint_pass_denom", 0.0) + inv_w
            )

    def _task_inflight(self, task_name: str) -> int:
        task = self._task(task_name)
        return task["num_issued_groups"] - task["num_finished_groups"]

    def _task_buffered(self, task_name: str) -> int:
        return len(self._task(task_name)["buffer"])

    def select_next_task(self) -> tuple[Optional[str], Optional[str]]:
        """Choose the next eligible task for multi-task admission, or block reason.

        Guarantees deadlock-free floor satisfaction:
        1. Checks the global buffer and any explicit concurrency limits.
        2. Starts a group only if all its episodes fit in the task's budget.
        3. Reserves buffer capacity for tasks still below ``min_groups_per_task``
           so faster tasks cannot fill the buffer and starve slower tasks.
        4. Prioritizes tasks with remaining floor deficit; once all floors are
           covered in-flight or buffered, balances remaining capacity across all
           tasks so whichever finishes first fills the FCFS batch slots.
        """
        global_block = self._admission_block_reason()
        if global_block is not None:
            return None, global_block

        free_buf = self.max_buffered_groups - (
            self.inflight_groups() + self._buffered_groups()
        )
        ordered = self.task_names_order
        n = len(ordered)
        rotated = [ordered[(self._rr_cursor + i) % n] for i in range(n)]

        # Reserve space for missing floors, even if a small pool needs several
        # waves. Legacy group limits also reserve that pool's full concurrency.
        reserved = 0
        for name, floor in self.min_groups_per_task.items():
            missing = floor - self._task_buffered(name)
            if missing > 0:
                target = max(missing, self.max_inflight_per_task.get(name, 0))
                reserved += max(0, target - self._task_inflight(name))

        floor_candidates: list[tuple[int, int, int, int, str]] = []
        surplus_candidates: list[tuple[int, float, int, str]] = []
        blocked_by_buffer = False
        blocked_by_episodes = False

        for rr_idx, task_name in enumerate(rotated):
            inf = self._task_inflight(task_name)
            buf = self._task_buffered(task_name)
            cap = self.max_inflight_per_task.get(task_name)
            if cap is not None and inf >= cap:
                continue
            ep_cap = self.max_inflight_episodes_per_task.get(task_name)
            if (
                ep_cap is not None
                and self._task_active_episodes(task_name) + self.group_size > ep_cap
            ):
                blocked_by_episodes = True
                continue

            req = self.min_groups_per_task.get(task_name, 0)
            total_t = inf + buf
            max_buf_t = self.max_buffered_per_task.get(task_name)
            if max_buf_t is not None and total_t >= max_buf_t:
                blocked_by_buffer = True
                continue
            if buf < req and total_t < req:
                deficit = req - total_t
                # Tier 0: cover every task's minimum floor first before any task oversubscribes.
                floor_candidates.append((0, -deficit, total_t, rr_idx, task_name))
                continue

            # Legacy pools may use their reserved group slots. Episode refills
            # beyond the floor must leave room for other pools' missing groups.
            if buf < req and (
                cap is not None or (ep_cap is not None and free_buf > reserved)
            ):
                remaining_floor = req - buf
                floor_candidates.append(
                    (1, total_t, -remaining_floor, rr_idx, task_name)
                )
                continue
            if free_buf <= reserved:
                blocked_by_buffer = True
                continue

            # Throttle surplus admission for tasks spinning heavily on equal_reward
            # once their floor is already satisfied.
            eq_drops = self._task(task_name)["drops_since_release"].get(
                "equal_reward", 0
            )
            if eq_drops >= self.max_equal_reward_drops_per_step:
                continue

            # Fast-pool stockpiling brake: stop admitting new work for a task once
            # its completed ready buffer reaches ceil(max_groups_per_task * factor)
            # so fast pools cannot hoard stale groups while slow pools finish.
            max_grp = self.max_groups_per_task.get(task_name)
            if max_grp is not None and buf >= math.ceil(
                round(max_grp * self.max_ready_buffer_factor, 9)
            ):
                blocked_by_buffer = True
                continue

            if cap is None and ep_cap is not None:
                load_ratio = self._task_active_episodes(task_name) / ep_cap
            else:
                load_ratio = inf / max(cap, 1) if cap is not None else float(inf)
            surplus_candidates.append((total_t, load_ratio, rr_idx, task_name))

        if floor_candidates:
            floor_candidates.sort()
            chosen = floor_candidates[0][-1]
            self._rr_cursor = (ordered.index(chosen) + 1) % n
            return chosen, None
        if surplus_candidates:
            surplus_candidates.sort()
            chosen = surplus_candidates[0][-1]
            self._rr_cursor = (ordered.index(chosen) + 1) % n
            return chosen, None
        if blocked_by_episodes:
            return None, "episode_limit"
        return None, ("buffer_full" if blocked_by_buffer else "inflight_limit")

    async def wait_for_next_admissible_task(self) -> str:
        """Suspend until a task is eligible for multi-task admission."""
        while True:
            task_name, reason = self.select_next_task()
            if task_name is not None:
                return task_name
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
        self._arrival_seq += 1
        task["buffer"][group_id] = (metadata, result)
        task["arrival_order"][group_id] = self._arrival_seq
        task["num_finished_groups"] += 1
        self._release_group_active_episodes(task, group_id)
        self._step_received_groups += 1
        if task_name is not None:
            rec_by_task = getattr(self, "_step_received_by_task", None)
            if rec_by_task is None:
                rec_by_task = {}
                self._step_received_by_task = rec_by_task
            rec_by_task[task_name] = rec_by_task.get(task_name, 0) + 1
        issue_weight = task.get("group_issue_weights", {}).pop(group_id, 1.0)
        raw_task_rewards = (
            metadata.task_rewards
            if metadata.task_rewards is not None
            else metadata.rewards
        )
        self._record_ipw_outcome(task_name, raw_task_rewards, issue_weight)
        sample_idx = task["group_sample_indices"].get(group_id)
        if sample_idx is not None:
            sampler = (
                self.task_samplers.get(task_name)
                if task_name in self.task_samplers
                else self.single_sampler
            )
            if sampler is not None:
                sampler_rewards = _sampler_outcome_rewards(
                    task_name,
                    raw_task_rewards,
                    is_single_robopaint=self._is_single_robopaint,
                )
                sampler.record_outcome(sample_idx, sampler_rewards, self.release_step)
        self._admission_event.set()
        return group_id

    def drop_group(
        self,
        group_id: int,
        reason: str,
        max_dropped: int,
        already_buffered: bool,
        task_name: Optional[str] = None,
        rewards: Optional[list[float]] = None,
    ):
        """Drop one finished group: return its admission capacity and count it.

        The dropped group's data is released, never re-issued; its prompt
        comes around again in a later epoch. `already_buffered` marks a
        drop decided at release time, after `record_result` already
        counted the group as finished; that caller knows the owning task
        and passes it, while a receive-time drop looks it up from the
        issue record. Raises once non-equal_reward drops since the last
        release exceed `max_dropped` (equal_reward drops are instead
        throttled via surplus cooldown and DifficultyAwareSampler so hard or
        near-mastered tasks never crash the cluster).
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
            task["arrival_order"].pop(group_id, None)
        else:
            task["num_finished_groups"] += 1
            self._release_group_active_episodes(task, group_id)
            self._step_received_groups += 1
            if task_name is not None:
                rec_by_task = getattr(self, "_step_received_by_task", None)
                if rec_by_task is None:
                    rec_by_task = {}
                    self._step_received_by_task = rec_by_task
                rec_by_task[task_name] = rec_by_task.get(task_name, 0) + 1
        issue_weight = task.get("group_issue_weights", {}).pop(group_id, 1.0)
        num_dropped = task["num_dropped_groups"]
        num_dropped[reason] = num_dropped.get(reason, 0) + 1
        drops = task["drops_since_release"]
        drops[reason] = drops.get(reason, 0) + 1
        self._step_dropped_groups += 1
        self._step_dropped_by_reason[reason] = (
            self._step_dropped_by_reason.get(reason, 0) + 1
        )
        if reason == "equal_reward":
            vals = [float(r) for r in rewards if r is not None] if rewards else []
            mean_r = (sum(vals) / len(vals)) if vals else 0.0
            if mean_r > 1e-6:
                self._step_equal_positive_drops = (
                    getattr(self, "_step_equal_positive_drops", 0) + 1
                )
                if task_name is not None:
                    pos_by_t = getattr(self, "_step_equal_positive_by_task", None)
                    if pos_by_t is None:
                        pos_by_t = {}
                        self._step_equal_positive_by_task = pos_by_t
                    pos_by_t[task_name] = pos_by_t.get(task_name, 0) + 1
            else:
                self._step_equal_zero_drops = (
                    getattr(self, "_step_equal_zero_drops", 0) + 1
                )
                if task_name is not None:
                    zero_by_t = getattr(self, "_step_equal_zero_by_task", None)
                    if zero_by_t is None:
                        zero_by_t = {}
                        self._step_equal_zero_by_task = zero_by_t
                    zero_by_t[task_name] = zero_by_t.get(task_name, 0) + 1
            if vals:
                self._record_ipw_outcome(task_name, rewards, issue_weight)
        task["issue_versions"].pop(group_id, None)
        sample_idx = task["group_sample_indices"].pop(group_id, None)
        if sample_idx is not None:
            counts = task["sample_drop_counts"]
            count = counts.get(sample_idx, 0) + 1
            counts[sample_idx] = count
            if count >= 2:
                task["repeatedly_dropped_samples"].add(sample_idx)
            if reason == "equal_reward" and rewards is not None:
                sampler = (
                    self.task_samplers.get(task_name)
                    if task_name in self.task_samplers
                    else self.single_sampler
                )
                if sampler is not None:
                    sampler_rewards = _sampler_outcome_rewards(
                        task_name,
                        rewards,
                        is_single_robopaint=self._is_single_robopaint,
                    )
                    sampler.record_outcome(
                        sample_idx, sampler_rewards, self.release_step
                    )
        self._admission_event.set()
        hard_dropped = sum(cnt for r, cnt in drops.items() if r != "equal_reward")
        if hard_dropped > max_dropped:
            counts = ", ".join(f"{r}: {count}" for r, count in sorted(drops.items()))
            raise RuntimeError(
                f"RolloutBuffer dropped {hard_dropped} non-equal-reward groups "
                f"since the last release, over the limit of {max_dropped} "
                f"({counts})."
            )

    def can_release(self) -> bool:
        for task_name, min_count in self.min_groups_per_task.items():
            if len(self._task(task_name)["buffer"]) < min_count:
                return False
        if self.max_groups_per_task:
            capped_total = sum(
                min(
                    len(task["buffer"]),
                    self.max_groups_per_task.get(task_name, self.rollout_batch_size),
                )
                for task_name, task in self.tasks.items()
            )
            return capped_total >= self.rollout_batch_size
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

        When ``min_groups_per_task`` is configured, first takes the earliest
        ``min_count`` completed groups per required task (guaranteed per-env
        floor), then fills the remaining batch slots first-come-first-served
        by completion arrival order across all tasks. Otherwise takes the
        oldest ``rollout_batch_size`` groups by group_id.

        Also clears the drops-since-release window of every task: the
        caller counts drops between consecutive releases.
        """
        if self.min_groups_per_task or self.max_groups_per_task:
            buffered: list[tuple[int, str]] = []
            picked_ids: set[int] = set()
            picked_per_task: dict[str, int] = {}
            for task_name, min_count in self.min_groups_per_task.items():
                if min_count <= 0:
                    continue
                task = self._task(task_name)
                ordered_gids = sorted(
                    task["buffer"],
                    key=lambda gid: (task["arrival_order"].get(gid, gid), gid),
                )
                for gid in ordered_gids[:min_count]:
                    buffered.append((gid, task_name))
                    picked_ids.add(gid)
                    picked_per_task[task_name] = picked_per_task.get(task_name, 0) + 1
            remaining = self.rollout_batch_size - len(buffered)
            if remaining > 0:
                surplus_all = sorted(
                    (
                        task["arrival_order"].get(gid, gid),
                        gid,
                        task_name,
                    )
                    for task_name, task in self.tasks.items()
                    for gid in task["buffer"]
                    if gid not in picked_ids
                )
                for _, gid, task_name in surplus_all:
                    if remaining <= 0:
                        break
                    cap = self.max_groups_per_task.get(task_name)
                    if cap is not None and picked_per_task.get(task_name, 0) >= cap:
                        continue
                    buffered.append((gid, task_name))
                    picked_per_task[task_name] = picked_per_task.get(task_name, 0) + 1
                    remaining -= 1
        else:
            buffered = sorted(
                (group_id, task_name)
                for task_name, task in self.tasks.items()
                for group_id in task["buffer"]
            )[: self.rollout_batch_size]
        self.release_step += 1
        entries = []
        issue_versions = []
        task_counts: dict[str, int] = {}
        for group_id, task_name in buffered:
            task = self.tasks[task_name]
            entries.append(task["buffer"].pop(group_id))
            task["arrival_order"].pop(group_id, None)
            task["group_sample_indices"].pop(group_id, None)
            issue_versions.append(task["issue_versions"].pop(group_id, None))
            if task_name is not None:
                task_counts[task_name] = task_counts.get(task_name, 0) + 1
        self._step_batch_task_counts = task_counts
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
        received_groups = self._step_received_groups
        eq_pos = getattr(self, "_step_equal_positive_drops", 0)
        eq_zero = getattr(self, "_step_equal_zero_drops", 0)
        ipw_num = getattr(self, "_step_ipw_numer", 0.0)
        ipw_den = getattr(self, "_step_ipw_denom", 0.0)
        metrics = {
            "size": self._buffered_groups(),
            "issued_groups": self._step_issued_groups,
            "received_groups": received_groups,
            "equal_reward_drop_rate": (
                self._step_dropped_by_reason.get("equal_reward", 0) / received_groups
                if received_groups
                else 0.0
            ),
            "dropped_equal_positive": eq_pos,
            "dropped_equal_zero": eq_zero,
            "equal_positive_drop_rate": (
                eq_pos / received_groups if received_groups else 0.0
            ),
            "equal_zero_drop_rate": (
                eq_zero / received_groups if received_groups else 0.0
            ),
            "ipw_unbiased_task_reward": (ipw_num / ipw_den if ipw_den > 0.0 else 0.0),
            "rpent_failure_rate": (
                sum(
                    count
                    for reason, count in self._step_dropped_by_reason.items()
                    if reason.startswith("rpent_")
                )
                / received_groups
                if received_groups
                else 0.0
            ),
            "dropped_groups": self._step_dropped_groups,
            "inflight_groups": self.inflight_groups(),
            "active_episodes": self.active_episodes(),
            "batch_issue_versions": self._step_batch_issue_versions,
            "batch_oldest_issue_version_ratio": self._step_batch_oldest_issue_version_ratio,
            "repeatedly_dropped_prompts": sum(
                len(task["repeatedly_dropped_samples"]) for task in self.tasks.values()
            ),
        }
        for reason, seconds in self._step_admission_wait.items():
            metrics[f"admission_wait_{reason}"] = (
                seconds / window if window > 0 else 0.0
            )
        if self.max_inflight_groups is not None:
            metrics["inflight_group_limit"] = self.max_inflight_groups
        if getattr(self, "max_inflight_episodes", None) is not None:
            metrics["max_inflight_episodes"] = self.max_inflight_episodes
        for reason, count in self._step_dropped_by_reason.items():
            metrics[f"dropped_{reason}"] = count
        rec_by_t = getattr(self, "_step_received_by_task", {}) or {}
        pos_by_t = getattr(self, "_step_equal_positive_by_task", {}) or {}
        zero_by_t = getattr(self, "_step_equal_zero_by_task", {}) or {}
        ipw_t_num = getattr(self, "_step_ipw_task_numer", {}) or {}
        ipw_t_den = getattr(self, "_step_ipw_task_denom", {}) or {}
        tracked_tasks = (
            list(self.task_names_order)
            if self.task_names_order
            else sorted(
                {k for k in (*rec_by_t.keys(), *ipw_t_den.keys()) if k is not None}
            )
        )
        if self.task_names_order:
            for task_name in self.task_names_order:
                metrics[f"batch_task_count/{task_name}"] = (
                    self._step_batch_task_counts.get(task_name, 0)
                )
                metrics[f"size/{task_name}"] = self._task_buffered(task_name)
                metrics[f"inflight/{task_name}"] = self._task_inflight(task_name)
                metrics[f"active_episodes/{task_name}"] = self._task_active_episodes(
                    task_name
                )
        for task_name in tracked_tasks:
            t_rec = rec_by_t.get(task_name, 0)
            t_pos = pos_by_t.get(task_name, 0)
            t_zero = zero_by_t.get(task_name, 0)
            metrics[f"dropped_equal_positive/{task_name}"] = t_pos
            metrics[f"dropped_equal_zero/{task_name}"] = t_zero
            metrics[f"equal_positive_drop_rate/{task_name}"] = (
                t_pos / t_rec if t_rec else 0.0
            )
            metrics[f"equal_zero_drop_rate/{task_name}"] = (
                t_zero / t_rec if t_rec else 0.0
            )
            td = ipw_t_den.get(task_name, 0.0)
            metrics[f"ipw_unbiased_task_reward/{task_name}"] = (
                ipw_t_num.get(task_name, 0.0) / td if td > 0.0 else 0.0
            )
        paint_den = getattr(self, "_step_ipw_paint_pass_denom", 0.0)
        paint_num = getattr(self, "_step_ipw_paint_pass_numer", 0.0)
        if "robopaint" in tracked_tasks:
            metrics["ipw_unbiased_pass_rate/robopaint"] = (
                paint_num / paint_den if paint_den > 0.0 else 0.0
            )
        elif getattr(self, "_is_single_robopaint", False):
            paint_rate = paint_num / paint_den if paint_den > 0.0 else 0.0
            metrics["ipw_unbiased_pass_rate"] = paint_rate
            metrics["ipw_unbiased_pass_rate/robopaint"] = paint_rate
        self._step_issued_groups = 0
        self._step_received_groups = 0
        self._step_received_by_task = {}
        self._step_dropped_groups = 0
        self._step_dropped_by_reason = {}
        self._step_equal_positive_drops = 0
        self._step_equal_zero_drops = 0
        self._step_equal_positive_by_task = {}
        self._step_equal_zero_by_task = {}
        self._step_ipw_numer = 0.0
        self._step_ipw_denom = 0.0
        self._step_ipw_task_numer = {}
        self._step_ipw_task_denom = {}
        self._step_ipw_paint_pass_numer = 0.0
        self._step_ipw_paint_pass_denom = 0.0
        self._step_batch_task_counts = {}
        self._step_admission_wait = dict.fromkeys(self._step_admission_wait, 0.0)
        self._step_batch_issue_versions = 0
        self._step_batch_oldest_issue_version_ratio = 0.0
        self._metrics_window_start = now
        if self.task_samplers:
            for name, sampler in self.task_samplers.items():
                for mk, mv in sampler.metrics(self.release_step).items():
                    metrics[f"sampler/{name}/{mk}"] = mv
        elif self.single_sampler is not None:
            for mk, mv in self.single_sampler.metrics(self.release_step).items():
                metrics[f"sampler/{mk}"] = mv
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
        self._task_data_iters: dict[str, Any] = {}
        self._rollout_channel: Optional[Channel] = None
        self._channel_ready: Optional[asyncio.Event] = None
        # Payload channels behind the metadata this worker buffers, set by
        # run_continuously; payloads are released through these.
        self._payload_channels: list[Channel] = []
        self._pending_fetch: Optional[asyncio.Future] = None
        self._release_waiter: Optional[asyncio.Future] = None

    def _get_channel_ready(self) -> asyncio.Event:
        event = getattr(self, "_channel_ready", None)
        if event is None:
            event = asyncio.Event()
            self._channel_ready = event
        return event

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
        self._get_channel_ready().set()
        admission = asyncio.create_task(self._run_admission(dataloader_channel))
        receive = asyncio.create_task(
            self._run_receive(agent_output_channel, rollout_channel)
        )
        try:
            await asyncio.gather(admission, receive)
        except asyncio.CancelledError:
            # stop(): in-flight prompts are dropped, the run is ending.
            return
        finally:
            self._resident_task = None
            self._rollout_channel = None
            channel_ready = getattr(self, "_channel_ready", None)
            if channel_ready is not None:
                channel_ready.clear()
            if self._release_waiter is not None and not self._release_waiter.done():
                self._release_waiter.cancel()
            self._release_waiter = None
            for task in (admission, receive):
                task.cancel()
            await asyncio.gather(admission, receive, return_exceptions=True)

    async def _next_batch(self) -> Any:
        """Pull the next dataloader batch without blocking the event loop.

        A cold `next()` can block on disk even with prefetching workers;
        blocking the loop would stall receive and the RPCs sharing it.
        Restarts the dataloader at the end of an epoch.
        """
        if (
            self.buffer.single_sampler is not None
            and self.buffer.single_dataset is not None
        ):
            from rlinf.data.datasets.reasoning import collate_fn

            sampler = self.buffer.single_sampler
            ds = self.buffer.single_dataset
            step_now = self.buffer.release_step

            def _draw_single():
                idx = sampler.sample_index(step_now)
                item = _with_sample_idx(ds[idx], idx)
                return collate_fn([item])

            return await self._run_fetch(_draw_single)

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

    async def _next_task_batch(self, task_name: str) -> Any:
        """Pull one prompt from ``task_name`` via DifficultyAwareSampler or uniform dataloader."""
        sampler = self.buffer.task_samplers.get(task_name)
        if sampler is not None:
            from rlinf.data.datasets.reasoning import collate_fn

            sub_ds = self.buffer.task_datasets[task_name]
            step_now = self.buffer.release_step

            def _draw():
                idx = sampler.sample_index(step_now)
                item = _with_sample_idx(sub_ds[idx], idx)
                return collate_fn([item])

            return await self._run_fetch(_draw)

        dl = self.buffer.task_dataloaders[task_name]
        if task_name not in self._task_data_iters:
            self._task_data_iters[task_name] = iter(dl)

        def _next():
            return next(self._task_data_iters[task_name], None)

        batch = await self._run_fetch(_next)
        if batch is None:
            self._task_data_iters[task_name] = iter(dl)
            batch = await self._run_fetch(_next)
        return batch

    async def _run_admission(self, dataloader_channel: Channel):
        if self.buffer.task_dataloaders:
            while True:
                task_name = await self.buffer.wait_for_next_admissible_task()
                batch = await self._next_task_batch(task_name)
                sample_indices = batch["idx"].tolist()
                self.buffer.num_samples_fetched += len(sample_indices)
                requests = build_rollout_requests_from_batch(
                    batch,
                    group_size=self.cfg.algorithm.group_size,
                    split_size=len(batch["prompt"]),
                )
                for request, sample_idx in zip(requests, sample_indices):
                    group_id, _ = self.buffer.issue_group(sample_idx, task_name)
                    request.group_ids = [group_id]
                    request.task_names = [task_name]
                    await dataloader_channel.put(request, async_op=True).async_wait()
            return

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
            if isinstance(result, TrajectoryFinished):
                self.buffer.record_trajectory_finished(
                    result.group_id, result.traj_index
                )
                continue
            if isinstance(result, DiscardedGroup):
                # The session server already released (or never wrote) the
                # payload of a group it discarded, so this path must not.
                self.buffer.drop_group(
                    result.group_id,
                    result.reason,
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                )
                continue
            if isinstance(result, GroupMetadata):
                # With the session server: the payload waits in its channel
                # behind the metadata's ref; nothing of it passes through.
                metadata = result
                result = None
            else:
                metadata = result.group_metadata()
            equal_check_rewards = (
                metadata.task_rewards
                if metadata.task_rewards is not None
                else metadata.rewards
            )
            if self.reject_equal_reward and rewards_all_equal(equal_check_rewards):
                await self._release_payload(metadata, result)
                self.buffer.drop_group(
                    metadata.group_id,
                    "equal_reward",
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                    rewards=equal_check_rewards,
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
                await self._release_payload(metadata, result)
                self.buffer.drop_group(
                    metadata.group_id,
                    "stale",
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                )
                continue
            self.buffer.record_result(result, metadata)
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
                    metadata, buffered_result = task["buffer"][group_id]
                    await self._release_payload(metadata, buffered_result)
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
            if result is None:
                delivery = GroupDelivery(
                    group_id=metadata.group_id,
                    task_name=metadata.task_name,
                    payload_ref=metadata.payload_ref,
                )
                await rollout_channel.put(delivery, async_op=True).async_wait()
            else:
                await rollout_channel.put(result, async_op=True).async_wait()
        if self._release_waiter is not None:
            if not self._release_waiter.done():
                self._release_waiter.set_result(None)
            self._release_waiter = None

    async def _release_payload(
        self, metadata: GroupMetadata, result: Any = None
    ) -> None:
        """Drop a discarded group's payload from its channel and clean disk replay images.

        The actor fetches payloads by key, so a group dropped here would
        never be fetched and its queue would hold the container forever.
        Metadata without a payload ref (the channel path) owns nothing to
        release from channels, but may still own on-disk image replay files.
        """
        from rlinf.utils.image_replay import (
            cleanup_replay_dirs,
            collect_result_replay_dirs,
        )

        dirs_to_clean: set[str] = set(getattr(metadata, "replay_dirs", ()) or ())
        if result is not None:
            dirs_to_clean.update(str(p) for p in collect_result_replay_dirs(result))
        if dirs_to_clean:
            cleanup_replay_dirs(dirs_to_clean)
        ref = metadata.payload_ref
        if ref is None:
            return
        channel = payload_channel_for(ref.locator, self._payload_channels)
        await channel.remove_key(key=ref.key, async_op=True).async_wait()

    async def release_batch(self, version: int, wait_for_dispatch: bool = False):
        """Request a training batch of the oldest buffered groups.

        If the buffer already holds a full batch it is dispatched from
        here; otherwise the request is held and dispatched by the receive
        coroutine once enough groups have arrived. Shared GPU runners wait for
        dispatch to finish before pausing generation.
        """
        assert self.buffer.pending_release_version is None, (
            "a release request is already pending; the runner must wait "
            "for the actor to consume the previous batch before releasing "
            "the next one."
        )
        if self._rollout_channel is None:
            # Async Ray RPCs for run_continuously() and the first
            # release_batch() can arrive out of order when run_continuously()
            # carries multiple channel proxy arguments.
            try:
                await asyncio.wait_for(self._get_channel_ready().wait(), timeout=30.0)
            except asyncio.TimeoutError:
                pass
        assert self._rollout_channel is not None, (
            "release_batch was called before run_continuously wired the "
            "rollout channel."
        )
        waiter = (
            asyncio.get_running_loop().create_future() if wait_for_dispatch else None
        )
        self._release_waiter = waiter
        self.buffer.pending_release_version = version
        if self.buffer.can_release():
            await self._dispatch_release(self._rollout_channel)
        if waiter is not None:
            await waiter

    async def set_loaded_versions(self, versions: dict[int, int]):
        self.buffer.set_loaded_versions(versions)
        if self.max_actor_accept_staleness is not None:
            min_loaded = self.buffer.min_loaded_version()
            if min_loaded is not None:
                for task_name, task in list(self.buffer.tasks.items()):
                    for group_id in self.buffer.stale_group_ids(
                        task, min_loaded, self.max_actor_accept_staleness
                    ):
                        metadata, buffered_result = task["buffer"][group_id]
                        await self._release_payload(metadata, buffered_result)
                        self.buffer.drop_group(
                            group_id,
                            "stale",
                            self.max_dropped_groups_per_step,
                            already_buffered=True,
                            task_name=task_name,
                        )

    async def get_metrics(self) -> dict:
        return self.buffer.get_step_metrics()

    async def save_checkpoint(self, path: str):
        """Write the dataloader state to `path/data.pt` atomically."""
        if self._pending_fetch is not None:
            await self._pending_fetch
        if self.buffer.task_dataloaders:
            state_dict = {
                "multi_task_dataloaders": {
                    name: dl.state_dict()
                    for name, dl in self.buffer.task_dataloaders.items()
                },
                "release_step": self.buffer.release_step,
                **(
                    {
                        "difficulty_samplers": {
                            name: sampler.state_dict()
                            for name, sampler in self.buffer.task_samplers.items()
                        }
                    }
                    if self.buffer.task_samplers
                    else {}
                ),
            }
        else:
            state_dict = self.buffer.dataloader.state_dict()
            if self.buffer.single_sampler is not None and isinstance(state_dict, dict):
                state_dict = {
                    **state_dict,
                    "release_step": self.buffer.release_step,
                    "single_difficulty_sampler": self.buffer.single_sampler.state_dict(),
                }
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
        # prompts are never re-issued, resume or not.
        skipped = self.buffer.num_samples_fetched - released - dropped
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
        if self.buffer.task_dataloaders:
            multi = state_dict.get("multi_task_dataloaders")
            if isinstance(multi, dict):
                for name, dl in self.buffer.task_dataloaders.items():
                    if name in multi:
                        try:
                            dl.load_state_dict(multi[name])
                        except Exception as exc:
                            self.log_warning(
                                f"Skipping incompatible dataloader state for task {name!r} "
                                f"({exc}); restarting task dataloader from epoch start."
                            )
            else:
                self.log_warning(
                    f"Checkpoint {local_path} lacks multi_task_dataloaders state; "
                    "per-task dataloaders start from the beginning."
                )
            if "release_step" in state_dict:
                self.buffer.release_step = int(state_dict["release_step"])
            saved_samplers = state_dict.get("difficulty_samplers")
            if isinstance(saved_samplers, dict):
                for name, sampler in self.buffer.task_samplers.items():
                    if name in saved_samplers:
                        sampler.load_state_dict(saved_samplers[name])
        else:
            if (
                isinstance(state_dict, dict)
                and "single_difficulty_sampler" in state_dict
            ):
                self.buffer.release_step = int(state_dict.get("release_step", 0))
                if self.buffer.single_sampler is not None:
                    self.buffer.single_sampler.load_state_dict(
                        state_dict["single_difficulty_sampler"]
                    )
                dl_state = {
                    k: v
                    for k, v in state_dict.items()
                    if k not in {"release_step", "single_difficulty_sampler"}
                }
                self.buffer.dataloader.load_state_dict(dl_state)
            else:
                self.buffer.dataloader.load_state_dict(state_dict)

    async def stop(self):
        """Cancel the resident coroutines and clean up buffered replay images."""
        if self._resident_task is not None and not self._resident_task.done():
            self._resident_task.cancel()
        from rlinf.utils.image_replay import (
            cleanup_replay_dirs,
            collect_result_replay_dirs,
        )

        replay_dirs: set[str] = set()
        for task in self.buffer.tasks.values():
            for metadata, buffered_result in task["buffer"].values():
                replay_dirs.update(getattr(metadata, "replay_dirs", ()) or ())
                replay_dirs.update(
                    str(p) for p in collect_result_replay_dirs(buffered_result)
                )
        if replay_dirs:
            cleanup_replay_dirs(replay_dirs)

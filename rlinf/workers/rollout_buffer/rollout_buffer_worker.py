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
import math
import os
import time
from collections.abc import Mapping
from typing import Any, Optional, Protocol, runtime_checkable

import torch
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from torch.utils.data import Dataset, RandomSampler, SequentialSampler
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
    DifficultySampler,
    DifficultySamplerConfig,
)


def _to_int_map(raw: Any) -> dict[str, int]:
    if not raw:
        return {}
    resolved = (
        OmegaConf.to_container(raw, resolve=True) if OmegaConf.is_config(raw) else raw
    )
    return {str(k): int(v) for k, v in resolved.items()}


@runtime_checkable
class _MultiTaskDataset(Protocol):
    task_datasets: Mapping[str, Dataset]


def _extract_task_datasets(train_dataset: Any) -> Optional[dict[str, Dataset]]:
    """Return a task-name -> Dataset map when ``train_dataset`` is multi-task."""
    if isinstance(train_dataset, Mapping):
        return {str(k): v for k, v in train_dataset.items()}
    if (
        isinstance(train_dataset, _MultiTaskDataset)
        and isinstance(train_dataset.task_datasets, Mapping)
        and train_dataset.task_datasets
    ):
        return {str(k): v for k, v in train_dataset.task_datasets.items()}
    return None


class RolloutBuffer:
    """State and decisions of the buffered rollout pipeline, no channels.

    One admission coroutine issues prompts and one receive coroutine
    buffers finished groups; both run on the worker's event loop, so no
    method here needs locking. The admission unit is one query group (one
    prompt); ``rollout_batch_size`` groups form one training batch.

    Supports both single-task admission (controlled by ``max_inflight_groups``,
    optional ``max_inflight_episodes``, and ``max_buffered_groups``) and
    multi-task admission with deadlock-free per-task quotas
    (``min_groups_per_task``, ``max_groups_per_task``,
    ``max_buffered_per_task``, ``max_inflight_per_task``,
    ``max_inflight_episodes_per_task``) and optional online
    :class:`DifficultySampler`.
    """

    def __init__(self, cfg: DictConfig, train_dataset: Any):
        self.rollout_batch_size = int(cfg.data.rollout_batch_size)
        self.group_size = int(cfg.algorithm.group_size)
        rb_cfg = cfg.rollout_buffer
        raw_max_inflight = rb_cfg.get("max_inflight_groups", None)
        self.max_inflight_groups: Optional[int] = (
            None if raw_max_inflight is None else int(raw_max_inflight)
        )
        raw_max_ep = rb_cfg.get("max_inflight_episodes", None)
        self.max_inflight_episodes: Optional[int] = (
            None if raw_max_ep is None else int(raw_max_ep)
        )
        self.max_buffered_groups = int(rb_cfg.max_buffered_groups)
        self.min_groups_per_task: dict[str, int] = _to_int_map(
            rb_cfg.get("min_groups_per_task", None)
        )
        self.max_groups_per_task: dict[str, int] = _to_int_map(
            rb_cfg.get("max_groups_per_task", None)
        )
        self.max_inflight_per_task: dict[str, int] = _to_int_map(
            rb_cfg.get("max_inflight_per_task", None)
        )
        self.max_inflight_episodes_per_task: dict[str, int] = _to_int_map(
            rb_cfg.get("max_inflight_episodes_per_task", None)
        )
        self.max_buffered_per_task: dict[str, int] = _to_int_map(
            rb_cfg.get("max_buffered_per_task", None)
        )
        self.max_ready_buffer_factor = float(rb_cfg.get("max_ready_buffer_factor", 1.3))
        raw_max_eq = rb_cfg.get("max_equal_reward_drops_per_step", None)
        self.max_equal_reward_drops_per_step = (
            max(self.rollout_batch_size, 1)
            if raw_max_eq is None
            else max(1, int(raw_max_eq))
        )
        self.difficulty_sampler_cfg = DifficultySamplerConfig.from_cfg(
            rb_cfg.get("difficulty_sampler", None)
        )

        self.task_names_order: list[str] = []
        self._rr_cursor = 0
        self._arrival_seq = 0
        self.release_step = 0

        # Per-task state, keyed by task name; a task's dict is created at
        # its first issued group (or from configured multi-task quotas).
        self.tasks: dict[str, dict[str, Any]] = {}
        # Task name of every issued but not-yet-finished group.
        self.group_tasks: dict[int, Optional[str]] = {}
        # Counters drained by get_step_metrics(); gauges are read live.
        self._step_issued_groups = 0
        self._step_received_groups = 0
        self._step_received_by_task: dict[str, int] = {}
        self._step_dropped_groups = 0
        self._step_dropped_by_reason: dict[str, int] = {}
        self._step_equal_positive_by_task: dict[str, int] = {}
        self._step_equal_zero_by_task: dict[str, int] = {}
        self._step_ipw_numer = 0.0
        self._step_ipw_denom = 0.0
        self._step_ipw_task_numer: dict[str, float] = {}
        self._step_ipw_task_denom: dict[str, float] = {}
        self._step_batch_task_counts: dict[str, int] = {}
        self._step_finished_groups = 0
        self._step_scored_groups = 0
        self._step_finished_trajectories = 0
        self._step_raw_reward_sum = 0.0
        self._step_raw_reward_count = 0
        self._step_equal_reward_groups = 0
        self._step_mixed_groups = 0
        self._step_raw_gen_tokens = 0
        self._step_raw_generate_calls = 0
        self._step_admission_wait: dict[str, float] = {
            "buffer_full": 0.0,
            "inflight_limit": 0.0,
            "episode_limit": 0.0,
        }
        self._ongoing_wait_start: Optional[float] = None
        self._ongoing_wait_reason: Optional[str] = None
        self._step_batch_issue_versions = 0
        self._step_batch_oldest_issue_version_ratio = 0.0
        self._metrics_window_start = time.monotonic()
        self._admission_event = asyncio.Event()
        self._admission_event.set()
        self.loaded_versions: Optional[dict[int, int]] = None
        self.num_samples_fetched = 0
        self.pending_release_version: Optional[int] = None
        self.next_group_id = 0

        self.dataloader: Optional[StatefulDataLoader] = None
        self.single_dataset: Optional[Dataset] = None
        self.single_sampler: Optional[DifficultySampler] = None
        self.task_datasets: dict[str, Dataset] = {}
        self.task_dataloaders: dict[str, StatefulDataLoader] = {}
        self.task_samplers: dict[str, DifficultySampler] = {}

        self._validate_quotas()
        self._build_dataloader(cfg, train_dataset)

    @property
    def is_multi_task(self) -> bool:
        return bool(self.task_datasets)

    def _validate_quotas(self) -> None:
        if (
            self.max_inflight_episodes is not None
            and self.max_inflight_episodes < self.group_size
        ):
            raise ValueError(
                f"rollout_buffer.max_inflight_episodes ({self.max_inflight_episodes}) "
                f"must be >= algorithm.group_size ({self.group_size})."
            )
        for task_name, ep_cap in self.max_inflight_episodes_per_task.items():
            if ep_cap < self.group_size:
                raise ValueError(
                    f"rollout_buffer.max_inflight_episodes_per_task[{task_name!r}]="
                    f"{ep_cap} must be >= algorithm.group_size ({self.group_size})."
                )
        if any(v < 0 for v in self.min_groups_per_task.values()):
            raise ValueError("rollout_buffer.min_groups_per_task values must be >= 0.")
        if sum(self.min_groups_per_task.values()) > self.rollout_batch_size:
            raise ValueError(
                f"sum(rollout_buffer.min_groups_per_task) "
                f"({sum(self.min_groups_per_task.values())}) exceeds "
                f"data.rollout_batch_size ({self.rollout_batch_size})."
            )
        for task_name, cap in self.max_groups_per_task.items():
            floor = self.min_groups_per_task.get(task_name, 0)
            if cap < floor:
                raise ValueError(
                    f"rollout_buffer.max_groups_per_task[{task_name!r}]={cap} "
                    f"must be >= min_groups_per_task[{task_name!r}]={floor}."
                )
        for task_name, buf_cap in self.max_buffered_per_task.items():
            floor = self.min_groups_per_task.get(task_name, 0)
            if buf_cap < floor:
                raise ValueError(
                    f"rollout_buffer.max_buffered_per_task[{task_name!r}]={buf_cap} "
                    f"must be >= min_groups_per_task[{task_name!r}]={floor}."
                )
        if self.max_ready_buffer_factor < 1.0:
            raise ValueError(
                f"rollout_buffer.max_ready_buffer_factor must be >= 1.0, "
                f"got {self.max_ready_buffer_factor}."
            )

    def _task(self, task_name: Optional[str]) -> dict[str, Any]:
        """Return or initialize the per-task state dict."""
        return self.tasks.setdefault(
            task_name,
            {
                "num_issued_groups": 0,
                "num_dropped_groups": {},
                "num_finished_groups": 0,
                "active_episodes": 0,
                "finished_trajs": {},
                "sampling_scores": {},
                "group_issue_weights": {},
                "buffer": {},
                "arrival_order": {},
                "issue_versions": {},
                "group_sample_indices": {},
                "repeatedly_dropped_samples": set(),
                "sample_drop_counts": {},
                "drops_since_release": {},
            },
        )

    def _build_dataloader(self, cfg: DictConfig, train_dataset: Any) -> None:
        """Build single-task or per-task dataloaders and optional difficulty samplers."""
        from rlinf.data.datasets.reasoning import collate_fn

        base_seed = int(cfg.data.get("seed", 1))
        task_ds_map = _extract_task_datasets(train_dataset)
        if task_ds_map is not None:
            known_tasks = set(task_ds_map)
            for label, mapping in (
                ("min_groups_per_task", self.min_groups_per_task),
                ("max_groups_per_task", self.max_groups_per_task),
                ("max_inflight_per_task", self.max_inflight_per_task),
                ("max_inflight_episodes_per_task", self.max_inflight_episodes_per_task),
                ("max_buffered_per_task", self.max_buffered_per_task),
            ):
                unknown = sorted(set(mapping) - known_tasks)
                if unknown:
                    raise ValueError(
                        f"rollout_buffer.{label} references unknown tasks: {unknown} "
                        f"(available: {sorted(known_tasks)})."
                    )
            self.task_names_order = list(task_ds_map.keys())
            if (
                self.max_groups_per_task
                and len(self.max_groups_per_task) == len(self.task_names_order)
                and sum(self.max_groups_per_task.values()) < self.rollout_batch_size
            ):
                raise ValueError(
                    f"sum(rollout_buffer.max_groups_per_task) "
                    f"({sum(self.max_groups_per_task.values())}) is smaller than "
                    f"data.rollout_batch_size ({self.rollout_batch_size})."
                )
            for idx, (task_name, sub_ds) in enumerate(task_ds_map.items()):
                if len(sub_ds) < 1:
                    raise ValueError(f"Task dataset {task_name!r} is empty!")
                if cfg.data.shuffle:
                    gen = torch.Generator()
                    gen.manual_seed(base_seed + idx)
                    sampler = RandomSampler(data_source=sub_ds, generator=gen)
                else:
                    sampler = SequentialSampler(data_source=sub_ds)
                batch_sz = max(1, min(len(sub_ds), self.rollout_batch_size))
                self.task_dataloaders[task_name] = StatefulDataLoader(
                    dataset=sub_ds,
                    batch_size=batch_sz,
                    num_workers=cfg.data.num_workers,
                    drop_last=False,
                    collate_fn=collate_fn,
                    sampler=sampler,
                )
                self.task_datasets[task_name] = sub_ds
                if self.difficulty_sampler_cfg.enabled:
                    self.task_samplers[task_name] = DifficultySampler(
                        sub_ds,
                        self.difficulty_sampler_cfg,
                        seed=base_seed + idx,
                    )
            return

        # Single-task mode (preserves exact synchronous/async dataloader layout).
        if (
            self.min_groups_per_task
            or self.max_inflight_per_task
            or self.max_inflight_episodes_per_task
        ):
            seen: list[str] = []
            for key in (
                *self.min_groups_per_task,
                *self.max_inflight_per_task,
                *self.max_inflight_episodes_per_task,
                *self.max_groups_per_task,
                *self.max_buffered_per_task,
            ):
                if key not in seen:
                    seen.append(key)
            self.task_names_order = seen

        self.single_dataset = train_dataset
        if self.difficulty_sampler_cfg.enabled:
            self.single_sampler = DifficultySampler(
                train_dataset,
                self.difficulty_sampler_cfg,
                seed=base_seed,
            )

        if cfg.data.shuffle:
            generator = torch.Generator()
            generator.manual_seed(base_seed)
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
        """Record the version each rollout instance has loaded."""
        self.loaded_versions = dict(versions)

    def _min_loaded_version(self) -> int:
        return min(self.loaded_versions.values())

    def min_loaded_version(self) -> Optional[int]:
        """The smallest version any rollout instance has loaded."""
        return self._min_loaded_version() if self.loaded_versions else None

    def _inflight_group_limit(self) -> int:
        """In-flight group limit gauge for admission and metrics."""
        if self.max_inflight_groups is not None:
            return self.max_inflight_groups
        if self.max_inflight_episodes is not None:
            return self.max_inflight_episodes // self.group_size
        if self.max_inflight_episodes_per_task:
            return sum(self.max_inflight_episodes_per_task.values()) // self.group_size
        return 0

    def inflight_groups(self) -> int:
        """Issued groups whose results have not come back yet."""
        return sum(
            task["num_issued_groups"] - task["num_finished_groups"]
            for task in self.tasks.values()
        )

    def active_episodes(self) -> int:
        """Unfinished trajectories across all currently in-flight groups."""
        return sum(task["active_episodes"] for task in self.tasks.values())

    def _task_inflight(self, task_name: Optional[str]) -> int:
        task = self._task(task_name)
        return task["num_issued_groups"] - task["num_finished_groups"]

    def _task_buffered(self, task_name: Optional[str]) -> int:
        return len(self._task(task_name)["buffer"])

    def _task_active_episodes(self, task_name: Optional[str]) -> int:
        return self._task(task_name)["active_episodes"]

    def _buffered_groups(self) -> int:
        return sum(len(task["buffer"]) for task in self.tasks.values())

    def _sampler_for(self, task_name: Optional[str]) -> Optional[DifficultySampler]:
        if task_name in self.task_samplers:
            return self.task_samplers[task_name]
        return self.single_sampler

    def _admission_block_reason(self) -> Optional[str]:
        """Why global admission is blocked right now, or None when open."""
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

    async def _wait_admission_once(self, reason: str) -> None:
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

    async def wait_for_admission_slot(self):
        """Suspend until global admission conditions hold."""
        while (reason := self._admission_block_reason()) is not None:
            await self._wait_admission_once(reason)

    def select_next_task(self) -> tuple[Optional[str], Optional[str]]:
        """Choose the next eligible task for multi-task admission, or block reason.

        Guarantees deadlock-free floor satisfaction:
        1. Enforces global buffer and concurrency limits.
        2. Admits a group only when all ``group_size`` episodes fit the task's
           active-episode budget.
        3. Reserves buffer slots for tasks still below ``min_groups_per_task``
           so fast tasks cannot fill the buffer and starve slower tasks.
        4. Prioritizes floor deficits first, then balances surplus capacity
           while applying the equal-reward drop throttle and ready-buffer brake.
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
                floor_candidates.append((0, -deficit, total_t, rr_idx, task_name))
                continue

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

            eq_drops = self._task(task_name)["drops_since_release"].get(
                "equal_reward", 0
            )
            if eq_drops >= self.max_equal_reward_drops_per_step:
                continue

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
            await self._wait_admission_once(reason or "inflight_limit")

    def issue_group(
        self, sample_idx: int, task_name: Optional[str]
    ) -> tuple[int, Optional[int]]:
        """Reserve the next group id, active-episode slots, and issue version."""
        group_id = self.next_group_id
        self.next_group_id += 1
        task = self._task(task_name)
        task["num_issued_groups"] += 1
        task["active_episodes"] += self.group_size
        task["finished_trajs"][group_id] = set()
        task["sampling_scores"][group_id] = {}
        self.group_tasks[group_id] = task_name
        self._step_issued_groups += 1
        task["group_sample_indices"][group_id] = sample_idx
        sampler = self._sampler_for(task_name)
        task["group_issue_weights"][group_id] = (
            sampler.sample_weight(sample_idx) if sampler is not None else 1.0
        )
        issue_version = self._min_loaded_version() if self.loaded_versions else None
        if issue_version is not None:
            task["issue_versions"][group_id] = issue_version
        return group_id, issue_version

    def record_trajectory_finished(
        self,
        group_id: int,
        traj_index: int,
        sampling_score: Optional[float] = None,
    ) -> bool:
        """Release one active-episode slot and record an optional unshaped score.

        Idempotent across duplicate notifications and safe if the group has
        already completed or been discarded.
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
        if sampling_score is not None:
            task["sampling_scores"].setdefault(group_id, {})[traj_index] = float(
                sampling_score
            )
        task["active_episodes"] = max(0, task["active_episodes"] - 1)
        self._admission_event.set()
        return True

    def _release_group_active_episodes(
        self, task: dict[str, Any], group_id: int
    ) -> None:
        done_set = task["finished_trajs"].pop(group_id, None)
        remaining = self.group_size - (len(done_set) if done_set is not None else 0)
        if remaining > 0:
            task["active_episodes"] = max(0, task["active_episodes"] - remaining)

    def _pop_group_sampling_scores(
        self,
        task: dict[str, Any],
        group_id: int,
        fallback_rewards: Optional[list[float]],
    ) -> Optional[list[float]]:
        scores_map = task["sampling_scores"].pop(group_id, None)
        if scores_map:
            return [scores_map[i] for i in sorted(scores_map)]
        if fallback_rewards:
            vals = [float(r) for r in fallback_rewards if r is not None]
            if vals:
                return vals
        return None

    def _record_ipw_outcome(
        self,
        task_name: Optional[str],
        scores: Optional[list[float]],
        weight: float,
    ) -> None:
        if not scores:
            return
        w_g = float(weight) if weight and float(weight) > 1e-8 else 1.0
        inv_w = 1.0 / w_g
        mean_score = sum(scores) / len(scores)
        self._step_ipw_numer += mean_score * inv_w
        self._step_ipw_denom += inv_w
        if task_name is not None:
            self._step_ipw_task_numer[task_name] = (
                self._step_ipw_task_numer.get(task_name, 0.0) + mean_score * inv_w
            )
            self._step_ipw_task_denom[task_name] = (
                self._step_ipw_task_denom.get(task_name, 0.0) + inv_w
            )

    def record_completed_group(self, metadata: GroupMetadata) -> None:
        """Record pre-filter rollout metrics for one completed query group."""
        self._step_finished_groups += 1
        self._step_raw_gen_tokens += int(metadata.num_gen_tokens)
        self._step_raw_generate_calls += int(metadata.num_generate_calls)
        rewards = metadata.rewards
        if not rewards:
            return
        self._step_finished_trajectories += len(rewards)
        scored = [reward for reward in rewards if reward is not None]
        if not scored:
            return
        self._step_raw_reward_sum += float(sum(scored))
        self._step_raw_reward_count += len(scored)
        if len(scored) != len(rewards):
            return
        self._step_scored_groups += 1
        if rewards_all_equal(scored):
            self._step_equal_reward_groups += 1
        else:
            self._step_mixed_groups += 1

    def record_result(self, result: Any, metadata: GroupMetadata) -> int:
        """Buffer one finished group and return its group id."""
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
        self._release_group_active_episodes(task, group_id)
        self._arrival_seq += 1
        task["buffer"][group_id] = (metadata, result)
        task["arrival_order"][group_id] = self._arrival_seq
        task["num_finished_groups"] += 1
        self._step_received_groups += 1
        if task_name is not None:
            self._step_received_by_task[task_name] = (
                self._step_received_by_task.get(task_name, 0) + 1
            )
        issue_weight = task["group_issue_weights"].pop(group_id, 1.0)
        scores = self._pop_group_sampling_scores(task, group_id, metadata.rewards)
        if scores is not None:
            self._record_ipw_outcome(task_name, scores, issue_weight)
            sampler = self._sampler_for(task_name)
            sample_idx = task["group_sample_indices"].get(group_id)
            if sampler is not None and sample_idx is not None:
                sampler.record_outcome(sample_idx, scores, self.release_step)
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

        Non-``equal_reward`` drops count against ``max_dropped`` and raise once
        exceeded; ``equal_reward`` drops are accounted in metrics and feed
        :class:`DifficultySampler` cooldowns without aborting training.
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
                self._step_received_by_task[task_name] = (
                    self._step_received_by_task.get(task_name, 0) + 1
                )
        issue_weight = task["group_issue_weights"].pop(group_id, 1.0)
        scores = self._pop_group_sampling_scores(task, group_id, rewards)
        num_dropped = task["num_dropped_groups"]
        num_dropped[reason] = num_dropped.get(reason, 0) + 1
        drops = task["drops_since_release"]
        drops[reason] = drops.get(reason, 0) + 1
        self._step_dropped_groups += 1
        self._step_dropped_by_reason[reason] = (
            self._step_dropped_by_reason.get(reason, 0) + 1
        )
        if reason == "equal_reward":
            mean_r = (sum(scores) / len(scores)) if scores else 0.0
            if task_name is not None:
                bucket = (
                    self._step_equal_positive_by_task
                    if mean_r > 1e-6
                    else self._step_equal_zero_by_task
                )
                bucket[task_name] = bucket.get(task_name, 0) + 1
            if scores is not None:
                self._record_ipw_outcome(task_name, scores, issue_weight)
        task["issue_versions"].pop(group_id, None)
        sample_idx = task["group_sample_indices"].pop(group_id, None)
        if sample_idx is not None:
            counts = task["sample_drop_counts"]
            count = counts.get(sample_idx, 0) + 1
            counts[sample_idx] = count
            if count >= 2:
                task["repeatedly_dropped_samples"].add(sample_idx)
            if reason == "equal_reward" and scores is not None:
                sampler = self._sampler_for(task_name)
                if sampler is not None:
                    sampler.record_outcome(sample_idx, scores, self.release_step)
        self._admission_event.set()
        hard_dropped = sum(cnt for r, cnt in drops.items() if r != "equal_reward")
        if hard_dropped > max_dropped:
            counts = ", ".join(f"{r}: {count}" for r, count in sorted(drops.items()))
            raise RuntimeError(
                f"RolloutBuffer dropped {hard_dropped} groups since the "
                f"last release, over the limit of {max_dropped} "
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
        """Buffered groups too stale for the training version ``version``."""
        stale = []
        for group_id, (metadata, _) in task["buffer"].items():
            earliest = metadata.earliest_version
            if earliest is not None and version - earliest > max_staleness:
                stale.append(group_id)
        return stale

    def release_groups(self) -> list[tuple[GroupMetadata, Any]]:
        """Take ``rollout_batch_size`` groups out of the buffer.

        When per-task quotas are configured, takes each task's earliest
        ``min_groups_per_task`` entries first, then fills remaining slots
        first-come-first-served by arrival order respecting
        ``max_groups_per_task``. Otherwise takes the oldest groups by group_id.
        """
        if self.min_groups_per_task or self.max_groups_per_task:
            buffered: list[tuple[int, Optional[str]]] = []
            picked_ids: set[int] = set()
            picked_per_task: dict[Optional[str], int] = {}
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

        entries = []
        issue_versions = []
        batch_task_counts: dict[str, int] = {}
        for group_id, task_name in buffered:
            task = self.tasks[task_name]
            entries.append(task["buffer"].pop(group_id))
            task["arrival_order"].pop(group_id, None)
            task["group_sample_indices"].pop(group_id, None)
            issue_versions.append(task["issue_versions"].pop(group_id, None))
            if task_name is not None:
                batch_task_counts[task_name] = batch_task_counts.get(task_name, 0) + 1
        self._step_batch_task_counts = batch_task_counts
        self.release_step += 1

        known = [version for version in issue_versions if version is not None]
        if known:
            self._step_batch_issue_versions = len(set(known))
            self._step_batch_oldest_issue_version_ratio = known.count(min(known)) / len(
                known
            )
        for task in self.tasks.values():
            task["drops_since_release"] = {}
        self._admission_event.set()
        return entries

    def get_step_metrics(self) -> dict:
        """Drain per-step counters and read instantaneous gauges."""
        now = time.monotonic()
        if self._ongoing_wait_start is not None:
            self._step_admission_wait[self._ongoing_wait_reason] += now - max(
                self._ongoing_wait_start, self._metrics_window_start
            )
            self._ongoing_wait_start = now
        window = now - self._metrics_window_start
        metrics: dict[str, Any] = {
            "size": self._buffered_groups(),
            "issued_groups": self._step_issued_groups,
            "dropped_groups": self._step_dropped_groups,
            "finished_groups": self._step_finished_groups,
            "finished_trajectories": self._step_finished_trajectories,
            "finished_trajectories_per_hour": (
                self._step_finished_trajectories * 3600.0 / window
                if window > 0
                else 0.0
            ),
            "raw_gen_tokens": self._step_raw_gen_tokens,
            "raw_gen_tokens_per_s": (
                self._step_raw_gen_tokens / window if window > 0 else 0.0
            ),
            "raw_generate_calls": self._step_raw_generate_calls,
            "inflight_groups": self.inflight_groups(),
            "inflight_group_limit": self._inflight_group_limit(),
            "active_episodes": self.active_episodes(),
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
            "admission_wait_episode_limit": (
                self._step_admission_wait["episode_limit"] / window
                if window > 0
                else 0.0
            ),
            "repeatedly_dropped_prompts": sum(
                len(task["repeatedly_dropped_samples"]) for task in self.tasks.values()
            ),
        }
        if self._step_raw_reward_count > 0:
            metrics["raw_rollout_reward_mean"] = (
                self._step_raw_reward_sum / self._step_raw_reward_count
            )
        if self._step_scored_groups > 0:
            metrics["group_equal_reward_rate"] = (
                self._step_equal_reward_groups / self._step_scored_groups
            )
            metrics["group_mixed_rate"] = (
                self._step_mixed_groups / self._step_scored_groups
            )
        if self._step_ipw_denom > 0.0:
            metrics["ipw_unbiased_task_reward"] = (
                self._step_ipw_numer / self._step_ipw_denom
            )
        for reason, count in self._step_dropped_by_reason.items():
            metrics[f"dropped_{reason}"] = count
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
                t_rec = self._step_received_by_task.get(task_name, 0)
                t_pos = self._step_equal_positive_by_task.get(task_name, 0)
                t_zero = self._step_equal_zero_by_task.get(task_name, 0)
                metrics[f"equal_positive_drop_rate/{task_name}"] = (
                    t_pos / t_rec if t_rec else 0.0
                )
                metrics[f"equal_zero_drop_rate/{task_name}"] = (
                    t_zero / t_rec if t_rec else 0.0
                )
                td = self._step_ipw_task_denom.get(task_name, 0.0)
                if td > 0.0:
                    metrics[f"ipw_unbiased_task_reward/{task_name}"] = (
                        self._step_ipw_task_numer[task_name] / td
                    )
        if self.task_samplers:
            for name, sampler in self.task_samplers.items():
                for mk, mv in sampler.metrics(self.release_step).items():
                    metrics[f"sampler/{name}/{mk}"] = mv
        elif self.single_sampler is not None:
            for mk, mv in self.single_sampler.metrics(self.release_step).items():
                metrics[f"sampler/{mk}"] = mv

        self._step_issued_groups = 0
        self._step_received_groups = 0
        self._step_received_by_task = {}
        self._step_dropped_groups = 0
        self._step_dropped_by_reason = {}
        self._step_equal_positive_by_task = {}
        self._step_equal_zero_by_task = {}
        self._step_ipw_numer = 0.0
        self._step_ipw_denom = 0.0
        self._step_ipw_task_numer = {}
        self._step_ipw_task_denom = {}
        self._step_batch_task_counts = {}
        self._step_finished_groups = 0
        self._step_scored_groups = 0
        self._step_finished_trajectories = 0
        self._step_raw_reward_sum = 0.0
        self._step_raw_reward_count = 0
        self._step_equal_reward_groups = 0
        self._step_mixed_groups = 0
        self._step_raw_gen_tokens = 0
        self._step_raw_generate_calls = 0
        self._step_admission_wait = {
            "buffer_full": 0.0,
            "inflight_limit": 0.0,
            "episode_limit": 0.0,
        }
        self._step_batch_issue_versions = 0
        self._step_batch_oldest_issue_version_ratio = 0.0
        self._metrics_window_start = now
        return metrics


class RolloutBufferWorker(Worker):
    """Runs on the driver's node.

    Two payload layouts reach this worker. Without the session server the
    finished ``DynamicRolloutResult`` passes through here on its way to the
    actor; with the session server only the group metadata travels here,
    the payload waits in its channel, and the release puts a
    ``GroupDelivery`` pointing at it on the actor's channel.
    """

    _release_dispatched_event: Optional[asyncio.Event] = None

    def __init__(self, cfg: DictConfig, train_dataset: Any):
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
        self.task_name = OmegaConf.select(cfg, "agentloop.task_name", default=None)
        self._resident_task: Optional[asyncio.Task] = None
        self._data_iter = None
        self._task_data_iters: dict[str, Any] = {}
        self._task_pending_items: dict[str, list[tuple[Any, int]]] = {}
        self._rollout_channel: Optional[Channel] = None
        self._payload_channels: list[Channel] = []
        self._pending_fetch: Optional[asyncio.Future] = None
        self._release_dispatched_event: Optional[asyncio.Event] = None

    async def run_continuously(
        self,
        agent_output_channel: Channel,
        dataloader_channel: Channel,
        rollout_channel: Channel,
        payload_channels: Optional[list[Channel]] = None,
    ):
        """Admit prompts and buffer finished groups until ``stop()``."""
        assert self._resident_task is None, "the resident method is already running."
        self._resident_task = asyncio.current_task()
        self._rollout_channel = rollout_channel
        self._payload_channels = list(payload_channels or [])
        self._task_data_iters = {}
        self._task_pending_items = {}
        admission = asyncio.create_task(self._run_admission(dataloader_channel))
        receive = asyncio.create_task(
            self._run_receive(agent_output_channel, rollout_channel)
        )
        try:
            await asyncio.gather(admission, receive)
        except asyncio.CancelledError:
            return
        finally:
            self._resident_task = None
            if self._release_dispatched_event is not None:
                self._release_dispatched_event.set()
            for task in (admission, receive):
                task.cancel()
            await asyncio.gather(admission, receive, return_exceptions=True)

    async def _next_batch(self) -> Any:
        """Pull the next single-task dataloader batch without blocking the loop."""
        if self._data_iter is None:
            self._data_iter = iter(self.buffer.dataloader)

        def _next():
            return next(self._data_iter, None)

        batch = await self._run_fetch(_next)
        if batch is None:
            self._data_iter = iter(self.buffer.dataloader)
            batch = await self._run_fetch(_next)
        return batch

    async def _next_task_request(self, task_name: str) -> tuple[Any, int]:
        """Pull one ``(RolloutRequest, sample_idx)`` for ``task_name``."""
        sampler = self.buffer.task_samplers.get(task_name)
        if sampler is not None:
            from rlinf.data.datasets.reasoning import collate_fn

            sample_idx = sampler.sample_index(self.buffer.release_step)
            sub_ds = self.buffer.task_datasets[task_name]
            batch = await self._run_fetch(lambda: collate_fn([sub_ds[sample_idx]]))
            self.buffer.num_samples_fetched += 1
            request = build_rollout_requests_from_batch(
                batch, group_size=self.cfg.algorithm.group_size, split_size=1
            )[0]
            return request, sample_idx

        pending = self._task_pending_items.setdefault(task_name, [])
        if not pending:
            dl = self.buffer.task_dataloaders[task_name]
            it = self._task_data_iters.get(task_name)
            if it is None:
                it = iter(dl)
                self._task_data_iters[task_name] = it

            def _next_for_task():
                return next(it, None)

            batch = await self._run_fetch(_next_for_task)
            if batch is None:
                it = iter(dl)
                self._task_data_iters[task_name] = it
                batch = await self._run_fetch(lambda: next(it, None))
            sample_indices = batch["idx"].tolist()
            self.buffer.num_samples_fetched += len(sample_indices)
            requests = build_rollout_requests_from_batch(
                batch,
                group_size=self.cfg.algorithm.group_size,
                split_size=len(batch["prompt"]),
            )
            pending.extend(zip(requests, sample_indices))
        return pending.pop(0)

    async def _run_fetch(self, fetch) -> Any:
        """Run one dataloader access in the executor and record the future."""
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(None, fetch)
        self._pending_fetch = future
        try:
            return await future
        finally:
            if self._pending_fetch is future:
                self._pending_fetch = None

    async def _run_admission(self, dataloader_channel: Channel):
        if self.buffer.is_multi_task:
            while True:
                task_name = await self.buffer.wait_for_next_admissible_task()
                request, sample_idx = await self._next_task_request(task_name)
                group_id, _ = self.buffer.issue_group(sample_idx, task_name)
                request.group_ids = [group_id]
                request.task_names = [task_name]
                await dataloader_channel.put(request, async_op=True).async_wait()

        if self.buffer.single_sampler is not None:
            from rlinf.data.datasets.reasoning import collate_fn

            while True:
                await self.buffer.wait_for_admission_slot()
                sample_idx = self.buffer.single_sampler.sample_index(
                    self.buffer.release_step
                )
                ds = self.buffer.single_dataset
                batch = await self._run_fetch(lambda: collate_fn([ds[sample_idx]]))
                self.buffer.num_samples_fetched += 1
                request = build_rollout_requests_from_batch(
                    batch, group_size=self.cfg.algorithm.group_size, split_size=1
                )[0]
                group_id, _ = self.buffer.issue_group(sample_idx, self.task_name)
                request.group_ids = [group_id]
                request.task_names = [self.task_name]
                await dataloader_channel.put(request, async_op=True).async_wait()

        while True:
            batch = await self._next_batch()
            sample_indices = batch["idx"].tolist()
            self.buffer.num_samples_fetched += len(sample_indices)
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
        while True:
            result = await agent_output_channel.get(async_op=True).async_wait()
            if isinstance(result, TrajectoryFinished):
                self.buffer.record_trajectory_finished(
                    result.group_id,
                    result.traj_index,
                    sampling_score=result.sampling_score,
                )
                continue
            if isinstance(result, DiscardedGroup):
                self.buffer.drop_group(
                    result.group_id,
                    result.reason,
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                )
                continue
            if isinstance(result, GroupMetadata):
                metadata = result
                result = None
            else:
                metadata = result.group_metadata()
            self.buffer.record_completed_group(metadata)
            if self.reject_equal_reward and rewards_all_equal(metadata.rewards):
                await self._release_payload(metadata)
                self.buffer.drop_group(
                    metadata.group_id,
                    "equal_reward",
                    self.max_dropped_groups_per_step,
                    already_buffered=False,
                    rewards=metadata.rewards,
                )
                continue
            if (
                self.max_actor_accept_staleness is not None
                and metadata.earliest_version is not None
                and self.buffer.min_loaded_version() is not None
                and self.buffer.min_loaded_version() - metadata.earliest_version
                > self.max_actor_accept_staleness
            ):
                await self._release_payload(metadata)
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
            for task_name, task in list(self.buffer.tasks.items()):
                for group_id in self.buffer.stale_group_ids(
                    task, version, self.max_actor_accept_staleness
                ):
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
        if self._release_dispatched_event is not None:
            self._release_dispatched_event.set()

    async def _release_payload(self, metadata: GroupMetadata) -> None:
        ref = metadata.payload_ref
        if ref is None:
            return
        channel = payload_channel_for(ref.locator, self._payload_channels)
        await channel.remove_key(key=ref.key, async_op=True).async_wait()

    async def release_batch(
        self, version: int, wait_for_dispatch: bool = False
    ) -> None:
        """Request a training batch of ``rollout_batch_size`` buffered groups.

        When ``wait_for_dispatch=True`` (collocated async training), awaits
        until the full batch has been placed on ``rollout_channel`` so the
        runner can safely pause and offload the rollout engines before training.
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
        event = asyncio.Event()
        self._release_dispatched_event = event
        self.buffer.pending_release_version = version
        if self.buffer.can_release():
            await self._dispatch_release(self._rollout_channel)
        if wait_for_dispatch:
            await event.wait()

    async def set_loaded_versions(self, versions: dict[int, int]):
        self.buffer.set_loaded_versions(versions)

    async def get_metrics(self) -> dict:
        return self.buffer.get_step_metrics()

    async def save_checkpoint(self, path: str):
        """Write dataloader and optional difficulty-sampler state to ``path/data.pt``."""
        if self._pending_fetch is not None:
            await self._pending_fetch
        if (
            not self.buffer.is_multi_task
            and self.buffer.single_sampler is None
            and self.buffer.dataloader is not None
        ):
            state_dict: Any = self.buffer.dataloader.state_dict()
        else:
            state_dict = {
                "format_version": 2,
                "release_step": self.buffer.release_step,
                "single_dataloader": (
                    self.buffer.dataloader.state_dict()
                    if self.buffer.dataloader is not None
                    else None
                ),
                "single_sampler": (
                    self.buffer.single_sampler.state_dict()
                    if self.buffer.single_sampler is not None
                    else None
                ),
                "task_dataloaders": {
                    name: dl.state_dict()
                    for name, dl in self.buffer.task_dataloaders.items()
                },
                "task_samplers": {
                    name: sampler.state_dict()
                    for name, sampler in self.buffer.task_samplers.items()
                },
            }

        dropped = sum(
            sum(task["num_dropped_groups"].values())
            for task in self.buffer.tasks.values()
        )
        finished = sum(
            task["num_finished_groups"] for task in self.buffer.tasks.values()
        )
        released = finished - dropped - self.buffer._buffered_groups()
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
        """Restore dataloader and optional difficulty-sampler state from ``path/data.pt``."""
        local_path = os.path.join(path, "data.pt")
        if not os.path.exists(local_path):
            self.log_warning(
                f"No dataloader state found at {local_path}; the buffer "
                f"starts from the beginning of the dataset."
            )
            return
        state_dict = torch.load(local_path, weights_only=False)
        if isinstance(state_dict, dict) and state_dict.get("format_version") == 2:
            self.buffer.release_step = int(state_dict.get("release_step", start_step))
            single_dl_state = state_dict.get("single_dataloader")
            if single_dl_state is not None and self.buffer.dataloader is not None:
                self.buffer.dataloader.load_state_dict(single_dl_state)
            single_sampler_state = state_dict.get("single_sampler")
            if (
                single_sampler_state is not None
                and self.buffer.single_sampler is not None
            ):
                self.buffer.single_sampler.load_state_dict(single_sampler_state)
            for name, dl_state in (state_dict.get("task_dataloaders") or {}).items():
                if name in self.buffer.task_dataloaders:
                    self.buffer.task_dataloaders[name].load_state_dict(dl_state)
            for name, sampler_state in (state_dict.get("task_samplers") or {}).items():
                if name in self.buffer.task_samplers:
                    self.buffer.task_samplers[name].load_state_dict(sampler_state)
            return

        if self.buffer.dataloader is not None:
            self.buffer.dataloader.load_state_dict(state_dict)
        else:
            self.log_warning(
                f"Ignoring legacy single-dataloader checkpoint at {local_path} "
                f"in multi-task mode."
            )

    async def stop(self):
        """Cancel the resident coroutines; in-flight prompts are dropped."""
        if self._resident_task is not None and not self._resident_task.done():
            self._resident_task.cancel()

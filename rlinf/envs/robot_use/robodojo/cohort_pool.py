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

"""Async GRPO group-barrier pool over persistent RoboDojo subprocess cohorts.

Each ``SubprocessCohortClient`` owns one dedicated OS child process running an
in-process RoboDojo ``CohortEnv`` of ``cohort_size`` (typically 8 = ``group_size``)
vectorized slots for a single task on a dedicated GPU — with zero Ray and zero
host-side ``torch`` dependencies.

Key invariants:
- One GRPO group (``1 <= group_size <= cohort_size``) binds exclusively to one
  cohort for its full episode lifetime; all slots step together via a
  deadlock-free intra-group barrier (early-exiting trajectories shrink
  ``alive_slots`` and never block siblings). For larger GRPO groups, callers
  split into distinct sub-group IDs so each sub-group maps cleanly to one cohort.
- Zero-step queries (``pixel_to_3d``, ``zoom_crop``) execute directly against
  the worker's local RGB-D cache without waiting on the motion barrier.
- Pre-open cancellations or barrier timeouts abort, wake waiting siblings
  immediately, and return any already-acquired cohort to the idle queue without
  leaking GPU capacity.
- Crashed child processes are evicted and optionally respawned; if all cohorts
  for a task exhaust retries, waiters fail fast with ``RuntimeError``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Hashable

from rlinf.envs.robot_use.robodojo.process import (
    UNSTABLE_RESET_ATTEMPTS,
    CohortProcessError,
    SubprocessCohortClient,
    build_robodojo_runtime_env_vars,
    build_robodojo_task_config,
    create_curobo_configs,
    is_unstable_scene,
    resolve_visible_gpu_selector,
)
from rlinf.envs.robot_use.robodojo.tools import (
    validate_tool_command,
)

logger = logging.getLogger(__name__)

__all__ = [
    "RoboDojoGroupCohortPool",
]

_MAX_WORKER_RESPAWNS_PER_SLOT = 3


class _CompositeStopEvent:
    """Thread-safe union of one or more ``threading.Event``-like stop signals."""

    def __init__(self, *events: Any) -> None:
        self._events = tuple(e for e in events if e is not None)

    def is_set(self) -> bool:
        return any(event.is_set() for event in self._events)


def _consume_task_exception(fut: asyncio.Future[Any]) -> None:
    """Retrieve exceptions from detached/shielded tasks to silence asyncio warnings."""
    if not fut.cancelled():
        with contextlib.suppress(BaseException):
            fut.exception()


def _close_actors(actors: list[Any]) -> None:
    """Close cohort actors, parallelizing when closing multiple handles."""
    if not actors:
        return
    if len(actors) == 1:
        with contextlib.suppress(Exception):
            actors[0].close(False)
        return

    def _close_one(actor: Any) -> None:
        with contextlib.suppress(Exception):
            actor.close(False)

    max_workers = min(len(actors), 16)
    with ThreadPoolExecutor(
        max_workers=max_workers, thread_name_prefix="robodojo-close"
    ) as pool:
        list(pool.map(_close_one, actors))


def _default_save_dir() -> str:
    return str(Path(tempfile.gettempdir()) / f"rlinf_robodojo_cohorts_{os.getpid()}")


def _is_dead_worker_error(exc: BaseException) -> bool:
    """Return whether ``exc`` indicates a crashed or unreachable cohort worker."""
    return isinstance(exc, CohortProcessError)


def _format_macro_result(
    item: dict[str, Any], image_data: list[str] | None
) -> dict[str, Any]:
    """Normalize one worker macro result into the RoboDojoRobotUseEnv obs/info contract."""
    out: dict[str, Any] = {
        "state": item.get("state"),
        "image_data": image_data,
        "instruction": item.get("instruction"),
        "done": bool(item.get("done", False)),
        "reward": float(item.get("reward", 0.0)),
        "success": bool(item.get("success", False)),
        "outcome": item.get("outcome"),
        "native_steps": int(item.get("native_steps", 0)),
        "env_end_reason": item.get("env_end_reason"),
    }
    if "feedback" in item:
        out["feedback"] = item["feedback"]
    if "budget_left_pct" in item:
        out["budget_left_pct"] = item["budget_left_pct"]
    if "native_budget" in item:
        out["native_budget"] = item["native_budget"]
    if "remaining_native_budget" in item:
        out["remaining_native_budget"] = item["remaining_native_budget"]
    if "cameras" in item:
        out["cameras"] = list(item["cameras"])
    if "progress_score" in item:
        out["progress_score"] = float(item["progress_score"])
    if "task_score" in item:
        out["task_score"] = float(item["task_score"])
    if "timing" in item:
        out["timing"] = item["timing"]
    return out


@dataclass
class _CohortHandle:
    """One persistent ``RoboDojoCohortProcess`` child bound to a fixed task scene."""

    cohort_id: str
    task_name: str
    gpu_id: int
    local_idx: int
    cohort_size: int
    actor: Any
    healthy: bool = True
    # Consecutive respawns without completing a group; reset after every group the
    # cohort serves end-to-end so only crash loops (not sporadic hangs) exhaust the cap.
    respawn_count: int = 0
    lifetime_respawns: int = 0


@dataclass
class _GroupCohortSession:
    """Deadlock-free intra-group barrier binding one GRPO group to one cohort."""

    group_id: str
    barrier_key: Hashable
    task_name: str
    expected_size: int
    cohort: _CohortHandle | None
    pool: RoboDojoGroupCohortPool

    session_to_slot: dict[str, int] = field(default_factory=dict)
    seeds: list[int] = field(default_factory=list)
    alive_slots: set[int] = field(default_factory=set)
    opened: bool = False
    open_failed: BaseException | None = None
    open_results: list[dict[str, Any]] = field(default_factory=list)
    barrier_ready: asyncio.Event = field(default_factory=asyncio.Event)
    open_event: asyncio.Event = field(default_factory=asyncio.Event)

    pending_actions: dict[int, dict[str, Any]] = field(default_factory=dict)
    pending_futures: dict[int, asyncio.Future] = field(default_factory=dict)
    _acquire_task: asyncio.Task | None = None
    active_worker_ops: int = 0
    stepping: bool = False
    closed: bool = False
    detached: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def _end_worker_op(self) -> None:
        should_return = False
        async with self.lock:
            self.active_worker_ops = max(0, self.active_worker_ops - 1)
            if self.closed and self.active_worker_ops == 0 and self.cohort is not None:
                should_return = True
        if should_return:
            await self.pool._return_group_cohort(self)

    async def reserve_slot(
        self,
        session_id: str,
        spec: dict[str, Any],
    ) -> tuple[int, bool]:
        """Atomically validate capacity/duplicate and reserve a slot for ``session_id``."""
        async with self.lock:
            if self.closed or self.open_failed is not None:
                raise self.open_failed or RuntimeError(
                    f"group {self.group_id!r} already closed before {session_id!r} joined"
                )
            if session_id in self.session_to_slot:
                raise RuntimeError(
                    f"session {session_id!r} already joined group {self.group_id!r}"
                )
            slot = len(self.session_to_slot)
            if slot >= self.expected_size:
                raise RuntimeError(
                    f"group {self.group_id!r} exceeded cohort_size={self.expected_size}"
                )
            raw_layout = spec.get("layout_id")
            if raw_layout is None:
                raw_layout = spec.get("reset_state_id")
            if raw_layout is None:
                raw_layout = spec.get("seed")
            layout_id = int(0 if raw_layout is None else raw_layout)
            self.session_to_slot[session_id] = slot
            self.alive_slots.add(slot)
            self.seeds.append(layout_id)
            trigger_reset = False
            if len(self.session_to_slot) == self.expected_size:
                self.barrier_ready.set()
                trigger_reset = True
            return slot, trigger_reset

    async def await_open(
        self,
        session_id: str,
        slot: int,
        *,
        trigger_reset: bool,
        barrier_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Wait for siblings and the batch reset after ``reserve_slot`` succeeded."""
        if trigger_reset:
            self.pool._track_bg_task(asyncio.create_task(self._run_open_reset()))

        try:
            if not self.barrier_ready.is_set():
                if barrier_timeout_s is not None:
                    await asyncio.wait_for(
                        self.barrier_ready.wait(), timeout=barrier_timeout_s
                    )
                else:
                    await self.barrier_ready.wait()
            await self.open_event.wait()
        except BaseException as exc:
            acquire_to_cancel: asyncio.Task | None = None
            async with self.lock:
                if not self.opened and self.open_failed is None:
                    if isinstance(exc, asyncio.TimeoutError):
                        self.open_failed = TimeoutError(
                            f"group {self.group_id!r} timed out waiting for "
                            f"{self.expected_size} siblings after {barrier_timeout_s}s"
                        )
                    elif isinstance(exc, asyncio.CancelledError):
                        self.open_failed = RuntimeError(
                            f"group {self.group_id!r} open cancelled by session {session_id!r}"
                        )
                    else:
                        self.open_failed = exc
                    if self._acquire_task is not None and not self._acquire_task.done():
                        acquire_to_cancel = self._acquire_task
                self.barrier_ready.set()
                self.open_event.set()
            if acquire_to_cancel is not None:
                acquire_to_cancel.cancel()
            if isinstance(exc, asyncio.TimeoutError):
                assert self.open_failed is not None
                raise self.open_failed from exc
            raise

        if self.open_failed is not None:
            raise self.open_failed
        return dict(self.open_results[slot])

    async def _run_open_reset(self) -> None:
        acquired: _CohortHandle | None = None
        worker_op_started = False
        try:
            if self.cohort is None:
                acquire_task = asyncio.create_task(
                    self.pool._acquire_cohort(self.task_name)
                )
                aborted_early = False
                async with self.lock:
                    if self.open_failed is not None or self.closed:
                        aborted_early = True
                    else:
                        self._acquire_task = acquire_task
                if aborted_early:
                    acquire_task.cancel()
                    try:
                        acquired = await acquire_task
                    except BaseException:
                        if (
                            acquired is None
                            and acquire_task.done()
                            and not acquire_task.cancelled()
                            and acquire_task.exception() is None
                        ):
                            acquired = acquire_task.result()
                    if acquired is not None:
                        self.pool._return_cohort_nowait(acquired)
                        acquired = None
                    return
                try:
                    acquired = await acquire_task
                except BaseException:
                    if (
                        acquired is None
                        and acquire_task.done()
                        and not acquire_task.cancelled()
                        and acquire_task.exception() is None
                    ):
                        acquired = acquire_task.result()
                    self._acquire_task = None
                    if acquired is not None:
                        self.pool._return_cohort_nowait(acquired)
                        acquired = None
                    raise
                async with self.lock:
                    self._acquire_task = None
                    if self.open_failed is not None or self.closed:
                        pass
                    else:
                        self.cohort = acquired
                        acquired = None
                if acquired is not None:
                    self.pool._return_cohort_nowait(acquired)
                    acquired = None
                    return

            async with self.lock:
                if self.open_failed is not None or self.closed or self.cohort is None:
                    cohort = None
                else:
                    cohort = self.cohort
                    self.active_worker_ops += 1
                    worker_op_started = True
            if cohort is None:
                await self._reclaim_orphan_cohort_if_closed()
                return

            seeds = list(self.seeds)
            while len(seeds) < cohort.cohort_size:
                seeds.append(seeds[-1] if seeds else 0)
            raw_list = await self.pool._call_cohort_reset_with_retry(
                cohort,
                seeds,
                should_abort=lambda: self.closed or self.open_failed is not None,
            )
            encoded = [
                _format_macro_result(item, item.get("image_data")) for item in raw_list
            ]
            async with self.lock:
                if self.open_failed is None and not self.closed:
                    self.open_results = encoded
                    for slot_idx in list(self.alive_slots):
                        if slot_idx < len(encoded) and encoded[slot_idx].get("done"):
                            self.alive_slots.discard(slot_idx)
                    self.opened = True
        except BaseException as exc:
            async with self.lock:
                if self.open_failed is None:
                    self.open_failed = (
                        exc
                        if not isinstance(exc, asyncio.CancelledError)
                        else RuntimeError(f"group {self.group_id!r} reset cancelled")
                    )
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            if worker_op_started:
                await self._end_worker_op()
            elif self.closed:
                await self._reclaim_orphan_cohort_if_closed()
            self.barrier_ready.set()
            self.open_event.set()

    async def _reclaim_orphan_cohort_if_closed(self) -> None:
        should_return = False
        async with self.lock:
            if self.closed and self.active_worker_ops == 0 and self.cohort is not None:
                should_return = True
        if should_return:
            await self.pool._return_group_cohort(self)

    async def query(self, session_id: str, query_req: dict[str, Any]) -> dict[str, Any]:
        """Execute a zero-step read-only sensor query without touching the step barrier."""
        async with self.lock:
            slot = self.session_to_slot.get(session_id)
            if slot is None:
                raise RuntimeError(
                    f"unknown session {session_id!r} in group {self.group_id!r}"
                )
            if (
                not self.opened
                or self.closed
                or self.cohort is None
                or slot not in self.alive_slots
            ):
                return {"error": "episode_closed"}
            cohort = self.cohort
            self.active_worker_ops += 1

        async def _run_guarded_query() -> dict[str, Any]:
            try:
                return await self.pool._call_cohort_query(cohort, slot, query_req)
            finally:
                await self._end_worker_op()

        q_task = self.pool._track_bg_task(asyncio.create_task(_run_guarded_query()))
        return await asyncio.shield(q_task)

    async def execute(self, session_id: str, action: dict[str, Any]) -> dict[str, Any]:
        """Submit one trajectory's motion command and await the cohort's batch step."""
        validate_tool_command(action)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        should_flush = False
        async with self.lock:
            slot = self.session_to_slot.get(session_id)
            if slot is None:
                raise RuntimeError(
                    f"unknown session {session_id!r} in group {self.group_id!r}"
                )
            if self.open_failed is not None:
                raise self.open_failed
            if self.closed or slot not in self.alive_slots:
                return {
                    "state": None,
                    "feedback": None,
                    "image_data": None,
                    "done": True,
                    "reward": 0.0,
                    "success": False,
                    "outcome": "already_done",
                    "native_steps": 0,
                }
            if not self.opened or self.cohort is None:
                raise RuntimeError(f"group {self.group_id!r} is not open yet")
            if not self.cohort.healthy:
                raise CohortProcessError(
                    f"group {self.group_id!r} cohort {self.cohort.cohort_id} is unhealthy"
                )
            if slot in self.pending_actions or slot in self.pending_futures:
                raise RuntimeError(
                    f"duplicate concurrent execute() for session {session_id!r} "
                    f"(group {self.group_id!r}, slot {slot})"
                )
            self.pending_actions[slot] = action
            self.pending_futures[slot] = fut
            if not self.stepping and self.alive_slots.issubset(self.pending_actions):
                self.stepping = True
                should_flush = True

        if should_flush:
            self.pool._track_bg_task(asyncio.create_task(self._flush_step_batch()))
        try:
            return await fut
        except asyncio.CancelledError:
            # Shield pending-slot cleanup so a second cancellation cannot leave
            # stale entries in pending_futures / pending_actions. Note: the slot
            # stays in alive_slots on cancellation, so callers must either retry
            # execute() or release/close the session to avoid blocking siblings
            # at the cohort step barrier.
            async def _cleanup_cancelled() -> None:
                async with self.lock:
                    if self.pending_futures.get(slot) is fut:
                        self.pending_futures.pop(slot, None)
                        self.pending_actions.pop(slot, None)

            cleanup_task = self.pool._track_bg_task(
                asyncio.create_task(_cleanup_cancelled())
            )
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                pass
            raise

    async def _flush_step_batch(self) -> None:
        while True:
            async with self.lock:
                if (
                    self.closed
                    or self.cohort is None
                    or not self.alive_slots
                    or not self.alive_slots.issubset(self.pending_actions)
                ):
                    self.stepping = False
                    if self.closed and self.pending_futures:
                        stale_futs = list(self.pending_futures.values())
                        self.pending_actions.clear()
                        self.pending_futures.clear()
                        err = RuntimeError(
                            f"group {self.group_id!r} closed before step"
                        )
                        for fut in stale_futs:
                            if not fut.done():
                                fut.set_exception(err)
                    return
                cohort = self.cohort
                actions_map = dict(self.pending_actions)
                futures = dict(self.pending_futures)
                self.pending_actions.clear()
                self.pending_futures.clear()
                self.active_worker_ops += 1

            action_vec: list[dict[str, Any] | None] = [
                actions_map.get(i) for i in range(cohort.cohort_size)
            ]
            try:
                raw_list = await self.pool._call_cohort_step(cohort, action_vec)
                encoded = [
                    _format_macro_result(item, item.get("image_data"))
                    for item in raw_list
                ]
                self.pool._stats["completed_steps"] += 1
            except BaseException as exc:
                err = (
                    exc
                    if isinstance(exc, Exception)
                    else RuntimeError(
                        f"group {self.group_id!r} step interrupted: {exc!r}"
                    )
                )
                for fut in futures.values():
                    if not fut.done():
                        fut.set_exception(err)
                more_ready = False
                async with self.lock:
                    if not cohort.healthy or self.closed:
                        for q_fut in self.pending_futures.values():
                            if not q_fut.done():
                                q_fut.set_exception(err)
                        self.pending_actions.clear()
                        self.pending_futures.clear()
                        self.stepping = False
                    else:
                        more_ready = bool(
                            self.alive_slots
                        ) and self.alive_slots.issubset(self.pending_actions)
                        if not more_ready:
                            self.stepping = False
                await self._end_worker_op()
                if not more_ready:
                    return
                continue

            async with self.lock:
                for slot, fut in futures.items():
                    res = dict(encoded[slot])
                    if res.get("done"):
                        self.alive_slots.discard(slot)
                        self.pending_actions.pop(slot, None)
                        retry_fut = self.pending_futures.pop(slot, None)
                        if retry_fut is not None and not retry_fut.done():
                            retry_fut.set_result(
                                {
                                    "state": None,
                                    "feedback": None,
                                    "image_data": None,
                                    "done": True,
                                    "reward": 0.0,
                                    "success": False,
                                    "outcome": "already_done",
                                    "native_steps": 0,
                                }
                            )
                    if not fut.done():
                        fut.set_result(res)
                more_ready = (
                    not self.closed
                    and bool(self.alive_slots)
                    and self.alive_slots.issubset(self.pending_actions)
                )
                if not more_ready:
                    self.stepping = False
            await self._end_worker_op()
            if not more_ready:
                return

    async def close_session(self, session_id: str) -> None:
        """Mark one trajectory done; wake remaining barrier waiters or release cohort."""
        should_flush = False
        release_cohort = False
        trigger_open_abort = False
        acquire_to_cancel: asyncio.Task | None = None
        async with self.lock:
            slot = self.session_to_slot.get(session_id)
            if slot is None:
                return
            self.alive_slots.discard(slot)
            fut = self.pending_futures.pop(slot, None)
            self.pending_actions.pop(slot, None)
            if fut is not None and not fut.done():
                fut.set_exception(
                    RuntimeError(
                        f"group {self.group_id!r} session {session_id!r} closed"
                    )
                )
            if not self.opened and not self.open_event.is_set():
                self.open_failed = RuntimeError(
                    f"group {self.group_id!r} aborted before open "
                    f"(session {session_id!r} closed early)"
                )
                trigger_open_abort = True
            if (
                not self.closed
                and self.opened
                and self.alive_slots
                and not self.stepping
                and self.alive_slots.issubset(self.pending_actions)
            ):
                self.stepping = True
                should_flush = True
            if not self.alive_slots and not self.closed:
                self.closed = True
                release_cohort = True
            if (
                trigger_open_abort
                and self._acquire_task is not None
                and not self._acquire_task.done()
            ):
                acquire_to_cancel = self._acquire_task

        if trigger_open_abort:
            if acquire_to_cancel is not None:
                acquire_to_cancel.cancel()
            self.barrier_ready.set()
            self.open_event.set()
        if should_flush:
            self.pool._track_bg_task(asyncio.create_task(self._flush_step_batch()))
        if release_cohort:
            await self.pool._release_group(self)

    def abort_waiters(self, exc: BaseException) -> None:
        """Synchronously fail all pending waiters during pool shutdown."""
        self.closed = True
        if not self.opened and self.open_failed is None:
            self.open_failed = exc
        if self._acquire_task is not None and not self._acquire_task.done():
            self._acquire_task.cancel()
        self.barrier_ready.set()
        self.open_event.set()
        for fut in list(self.pending_futures.values()):
            if not fut.done():
                fut.set_exception(exc)
        self.pending_futures.clear()
        self.pending_actions.clear()


class RoboDojoGroupCohortPool:
    """Manage persistent ``RoboDojoCohortProcess`` child workers per GRPO group."""

    def __init__(
        self,
        *,
        tasks: list[str],
        gpu_ids: list[int],
        cohorts_per_gpu: int = 4,
        cohort_size: int = 8,
        assets_path: str | None = None,
        source_root: str | None = None,
        save_dir: str | None = None,
        task_config: dict[str, Any] | None = None,
        cohort_python: str | None = None,
        png_compress_level: int = 1,
        enable_depth_tools: bool = True,
        enable_zoom_crop: bool = True,
        overlay_coord_ruler: bool = True,
        num_layouts_per_task: int = 50,
        task_layouts: dict[str, list[int]] | None = None,
        task_cohort_counts: dict[str, int] | None = None,
        max_actor_respawns: int = _MAX_WORKER_RESPAWNS_PER_SLOT,
        startup_timeout_s: float = 300.0,
        request_timeout_s: float = 300.0,
        open_barrier_timeout_s: float | None = None,
        curobo_cuda_graph: bool | None = None,
    ) -> None:
        if not tasks:
            raise ValueError("RoboDojoGroupCohortPool requires at least one task name")
        if not gpu_ids:
            raise ValueError("RoboDojoGroupCohortPool requires at least one GPU id")
        if cohort_size <= 0 or cohorts_per_gpu <= 0:
            raise ValueError("cohort_size and cohorts_per_gpu must be positive")
        self.tasks = list(
            dict.fromkeys(str(t).strip() for t in tasks if str(t).strip())
        )
        if not self.tasks:
            raise ValueError("RoboDojoGroupCohortPool requires non-empty task names")
        self.gpu_ids = [int(g) for g in gpu_ids]
        self.cohorts_per_gpu = int(cohorts_per_gpu)
        self.cohort_size = int(cohort_size)
        if self.total_cohorts < len(self.tasks):
            raise ValueError(
                f"RoboDojoGroupCohortPool has total_cohorts={self.total_cohorts} "
                f"(len(gpu_ids)={len(self.gpu_ids)} * cohorts_per_gpu={self.cohorts_per_gpu}) "
                f"< len(tasks)={len(self.tasks)}; every configured task needs at least one cohort."
            )
        self.task_cohort_counts: dict[str, int] | None = None
        if task_cohort_counts is not None:
            normalized_counts = {
                str(k).strip(): int(v) for k, v in task_cohort_counts.items()
            }
            unknown = [t for t in normalized_counts if t not in self.tasks]
            if unknown:
                raise ValueError(
                    f"task_cohort_counts contains unknown task(s) {unknown!r}; "
                    f"configured tasks: {self.tasks}"
                )
            missing = [t for t in self.tasks if t not in normalized_counts]
            if missing:
                raise ValueError(
                    f"task_cohort_counts must specify every configured task; "
                    f"missing: {missing!r}"
                )
            non_positive = {t: c for t, c in normalized_counts.items() if c <= 0}
            if non_positive:
                raise ValueError(
                    f"task_cohort_counts values must be positive, got {non_positive!r}"
                )
            total_assigned = sum(normalized_counts.values())
            if total_assigned != self.total_cohorts:
                raise ValueError(
                    f"sum(task_cohort_counts)={total_assigned} must equal "
                    f"total_cohorts={self.total_cohorts} "
                    f"(len(gpu_ids)={len(self.gpu_ids)} * cohorts_per_gpu={self.cohorts_per_gpu})"
                )
            self.task_cohort_counts = normalized_counts
        self.assets_path = assets_path or os.environ.get("ROBODOJO_ASSETS_ROOT")
        self.source_root = source_root or os.environ.get("ROBODOJO_SOURCE_ROOT")
        self.save_dir = Path(save_dir or _default_save_dir())
        self.base_task_config = dict(task_config or {})
        self.cohort_python = cohort_python
        self.png_compress_level = int(png_compress_level)
        self.enable_depth_tools = bool(enable_depth_tools)
        self.enable_zoom_crop = bool(enable_zoom_crop)
        self.overlay_coord_ruler = bool(overlay_coord_ruler)
        self.num_layouts_per_task = max(1, int(num_layouts_per_task))
        self.task_layouts: dict[str, list[int]] = {
            str(k): [int(v) for v in vals]
            for k, vals in (task_layouts or {}).items()
            if vals
        }
        self._max_actor_respawns = max(0, int(max_actor_respawns))
        self._startup_timeout_s = float(startup_timeout_s)
        self._request_timeout_s = float(request_timeout_s)
        self._open_barrier_timeout_s = (
            float(open_barrier_timeout_s)
            if open_barrier_timeout_s is not None
            else self._request_timeout_s
        )
        # None keeps RoboDojo's default (CUDA graphs on); False runs cuRobo IK eagerly
        # to avoid sporadic CUDA-graph sync hangs when many cohorts share one GPU.
        self._curobo_cuda_graph = curobo_cuda_graph
        if self.base_task_config.get("random", False) and self.cohort_size > 1:
            logger.warning(
                "RoboDojo task_config.random=True with cohort_size=%d: RoboDojo's "
                "_random_reset samples distinct layouts per slot within a cohort, "
                "which breaks identical-initial-state GRPO unless random=False is used.",
                self.cohort_size,
            )

        self._all_cohorts: list[_CohortHandle] = []
        self._dying_cohorts: list[_CohortHandle] = []
        self._idle_by_task: dict[str, asyncio.Queue[_CohortHandle | None]] = {}
        self._live_cohorts_by_task: dict[str, int] = {}
        self._groups: dict[Hashable, _GroupCohortSession] = {}
        self._aborted_group_tokens: dict[tuple[str, str], BaseException] = {}
        self._group_create_lock: asyncio.Lock | None = None
        self._session_to_group: dict[str, _GroupCohortSession] = {}
        self._spawn_executor: ThreadPoolExecutor | None = None
        self._spawn_tls = threading.local()
        self._bg_tasks: set[asyncio.Task] = set()
        self._start_task: asyncio.Task[None] | None = None
        self._astop_task: asyncio.Task[None] | None = None
        self._inflight_lock = threading.Lock()
        self._inflight_spawned_actors: dict[int, Any] = {}
        self._cleanup_lock = threading.Lock()
        self._cleanup_threads: set[threading.Thread] = set()
        self._stop_event = threading.Event()
        self._started = False
        self._stopped = False

        self._stats: dict[str, int] = {
            "completed_groups": 0,
            "completed_steps": 0,
            "completed_queries": 0,
            "unstable_retries": 0,
            "actor_respawns": 0,
        }

    @property
    def total_cohorts(self) -> int:
        return len(self.gpu_ids) * self.cohorts_per_gpu

    def _build_cohort_task_config(
        self, task_name: str, gpu_id: int, cohort_id: str
    ) -> dict[str, Any]:
        del gpu_id
        return build_robodojo_task_config(
            {
                "env_cfg_type": "arx_x5",
                "headless": True,
                "random": False,
                "use_fabric": True,
                "slim_physx": True,
                "use_batched_ik": True,
                "action_dims": [6, 6, 1, 1],
                **self.base_task_config,
                "task_name": task_name,
                "save_dir": str(self.save_dir / cohort_id),
            },
            enable_depth_tools=self.enable_depth_tools,
        )

    def _spawn_actor_for_slot(
        self, task_name: str, gpu_id: int, local_idx: int, cohort_id: str
    ) -> Any:
        del local_idx
        cfg = self._build_cohort_task_config(task_name, gpu_id, cohort_id)
        cuda_selector = resolve_visible_gpu_selector(gpu_id)
        env_vars = build_robodojo_runtime_env_vars(
            self.assets_path,
            source_root=self.source_root,
            cuda_visible_devices=cuda_selector,
            curobo_cuda_graph=self._curobo_cuda_graph,
        )
        cancel_event = getattr(self._spawn_tls, "cancel_event", None)
        effective_stop: Any = (
            _CompositeStopEvent(self._stop_event, cancel_event)
            if cancel_event is not None
            else self._stop_event
        )
        return SubprocessCohortClient(
            task_config=cfg,
            num_envs=self.cohort_size,
            env_seeds=list(range(self.cohort_size)),
            enable_depth_tools=self.enable_depth_tools,
            enable_zoom_crop=self.enable_zoom_crop,
            overlay_coord_ruler=self.overlay_coord_ruler,
            png_compress_level=self.png_compress_level,
            env_vars=env_vars,
            python_executable=self.cohort_python,
            startup_timeout_s=self._startup_timeout_s,
            request_timeout_s=self._request_timeout_s,
            stop_event=effective_stop,
        )

    def _track_bg_task(self, task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        """Track a background task and consume any unobserved exception on completion."""
        self._bg_tasks.add(task)

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            self._bg_tasks.discard(done_task)
            _consume_task_exception(done_task)

        task.add_done_callback(_on_done)
        return task

    def _get_spawn_executor(self) -> ThreadPoolExecutor:
        if self._spawn_executor is None:
            self._spawn_executor = ThreadPoolExecutor(
                max_workers=max(2, self.total_cohorts),
                thread_name_prefix="robodojo-spawn",
            )
        return self._spawn_executor

    def _kill_handles(self, handles: list[_CohortHandle]) -> None:
        _close_actors([handle.actor for handle in handles])

    def _spawn_cleanup_thread(self, actors: list[Any]) -> threading.Thread | None:
        """Close ``actors`` in parallel on a tracked thread drained by ``astop()``/``stop()``."""
        if not actors:
            return None
        batch = list(actors)
        thread_ref: list[threading.Thread] = []

        def _runner() -> None:
            try:
                _close_actors(batch)
            finally:
                with self._cleanup_lock:
                    if thread_ref:
                        self._cleanup_threads.discard(thread_ref[0])

        t = threading.Thread(
            target=_runner, name="robodojo-cohort-cleanup", daemon=True
        )
        thread_ref.append(t)
        with self._cleanup_lock:
            self._cleanup_threads.add(t)
        t.start()
        return t

    async def _spawn_actors_cancellable(
        self,
        specs: list[tuple[str, int, int, str]],
        *,
        check_committed: Callable[[], bool] | None = None,
    ) -> list[Any]:
        """Spawn one or more cohort actors off-loop with fast-fail sibling abort.

        Shared by :meth:`_start_impl` and :meth:`_respawn_cohort`. When any
        spawn fails or the pool stops/cancels mid-flight, sets ``cancel_event``
        so sibling :class:`SubprocessCohortClient` polls abort promptly instead
        of waiting out ``startup_timeout_s``, closes already-spawned actors in
        parallel, and ensures late-returning worker threads self-close.
        """
        if self._stopped or self._stop_event.is_set():
            raise RuntimeError("RoboDojoGroupCohortPool stopped during start()")
        cancel_event = threading.Event()
        spawned_lock = threading.Lock()
        spawned_actors: list[Any] = []

        def _spawn_guarded(
            task_name: str, gpu_id: int, local_idx: int, cohort_id: str
        ) -> Any:
            if cancel_event.is_set() or self._stop_event.is_set():
                return None
            prev_cancel = getattr(self._spawn_tls, "cancel_event", None)
            self._spawn_tls.cancel_event = cancel_event
            try:
                actor = self._spawn_actor_for_slot(
                    task_name, gpu_id, local_idx, cohort_id
                )
            finally:
                self._spawn_tls.cancel_event = prev_cancel
            with spawned_lock:
                if cancel_event.is_set() or self._stop_event.is_set():
                    close_now = True
                else:
                    spawned_actors.append(actor)
                    with self._inflight_lock:
                        self._inflight_spawned_actors[id(actor)] = actor
                    close_now = False
            if close_now:
                _close_actors([actor])
                return None
            return actor

        loop = asyncio.get_running_loop()
        spawn_executor = self._get_spawn_executor()
        futures: list[asyncio.Future[Any]] = [
            loop.run_in_executor(
                spawn_executor,
                _spawn_guarded,
                task_name,
                gpu_id,
                local_idx,
                cohort_id,
            )
            for task_name, gpu_id, local_idx, cohort_id in specs
        ]
        for fut in futures:
            fut.add_done_callback(_consume_task_exception)

        results: list[Any] = [None] * len(futures)
        fut_to_idx = {fut: idx for idx, fut in enumerate(futures)}
        pending: set[asyncio.Future[Any]] = set(futures)
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for fut in done:
                    idx = fut_to_idx[fut]
                    exc = fut.exception()
                    if exc is not None:
                        raise exc
                    results[idx] = fut.result()
                if self._stopped or self._stop_event.is_set():
                    raise RuntimeError("RoboDojoGroupCohortPool stopped during start()")
            with spawned_lock:
                committed = (
                    not cancel_event.is_set()
                    and not self._stop_event.is_set()
                    and not self._stopped
                    and all(r is not None for r in results)
                    and (check_committed is None or check_committed())
                )
                if committed:
                    with self._inflight_lock:
                        for actor in spawned_actors:
                            self._inflight_spawned_actors.pop(id(actor), None)
                    spawned_actors.clear()
                    return results
                cancel_event.set()
            raise RuntimeError("RoboDojoGroupCohortPool stopped during start()")
        except BaseException:
            cancel_event.set()
            with spawned_lock:
                seen_ids = {id(a) for a in spawned_actors}
                actors_to_kill = list(spawned_actors)
                for res in results:
                    if res is not None and id(res) not in seen_ids:
                        actors_to_kill.append(res)
                        seen_ids.add(id(res))
                spawned_actors.clear()
                with self._inflight_lock:
                    for actor in actors_to_kill:
                        self._inflight_spawned_actors.pop(id(actor), None)
            if actors_to_kill:
                cleanup_thread = self._spawn_cleanup_thread(actors_to_kill)
                if cleanup_thread is not None:
                    with contextlib.suppress(BaseException):
                        await asyncio.to_thread(cleanup_thread.join)
            raise

    def _join_cleanup_threads(self, timeout_s: float = 10.0) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while True:
            with self._cleanup_lock:
                threads = list(self._cleanup_threads)
            if not threads:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            for t in threads:
                t.join(timeout=max(0.0, deadline - time.monotonic()))
                if not t.is_alive():
                    with self._cleanup_lock:
                        self._cleanup_threads.discard(t)

    async def start(self) -> None:
        """Spawn persistent cohort worker processes across GPUs (single-flight)."""
        if self._started:
            return
        if self._stopped or self._stop_event.is_set():
            raise RuntimeError("RoboDojoGroupCohortPool cannot restart after stop()")
        if self._start_task is None or self._start_task.done():
            self._start_task = asyncio.create_task(self._start_impl())
            self._start_task.add_done_callback(_consume_task_exception)
        task = self._start_task
        try:
            await asyncio.shield(task)
        finally:
            if self._start_task is task and task.done() and not self._started:
                self._start_task = None

    async def _start_impl(self) -> None:
        """Internal single-flight spawn implementation for :meth:`start`."""
        if self._started:
            return
        if self._stopped or self._stop_event.is_set():
            raise RuntimeError("RoboDojoGroupCohortPool cannot restart after stop()")
        self._group_create_lock = asyncio.Lock()
        self._idle_by_task = {task: asyncio.Queue() for task in self.tasks}
        self._live_cohorts_by_task = dict.fromkeys(self.tasks, 0)

        spawn_specs: list[tuple[str, int, int, str]] = []
        if self.task_cohort_counts is not None:
            # Assign each task's cohorts round-robin across GPUs so every GPU
            # receives a balanced share of fast/slow tasks.
            per_gpu_local_idx = dict.fromkeys(self.gpu_ids, 0)
            gpu_cursor = 0
            for task_name in self.tasks:
                for _ in range(self.task_cohort_counts[task_name]):
                    gpu_id = self.gpu_ids[gpu_cursor % len(self.gpu_ids)]
                    gpu_cursor += 1
                    local_idx = per_gpu_local_idx[gpu_id]
                    per_gpu_local_idx[gpu_id] = local_idx + 1
                    cohort_id = f"gpu{gpu_id}_c{local_idx}_{task_name}"
                    spawn_specs.append((task_name, gpu_id, local_idx, cohort_id))
        else:
            idx = 0
            for gpu_id in self.gpu_ids:
                for local_idx in range(self.cohorts_per_gpu):
                    task_name = self.tasks[idx % len(self.tasks)]
                    cohort_id = f"gpu{gpu_id}_c{local_idx}_{task_name}"
                    spawn_specs.append((task_name, gpu_id, local_idx, cohort_id))
                    idx += 1

        handles: list[_CohortHandle] = []
        try:
            loop = asyncio.get_running_loop()
            spawn_executor = self._get_spawn_executor()
            if self.assets_path:
                await loop.run_in_executor(
                    spawn_executor, create_curobo_configs, self.assets_path
                )
            if self._stopped or self._stop_event.is_set():
                raise RuntimeError("RoboDojoGroupCohortPool stopped during start()")

            actors = await self._spawn_actors_cancellable(spawn_specs)
            for (task_name, gpu_id, local_idx, cohort_id), actor in zip(
                spawn_specs, actors
            ):
                handles.append(
                    _CohortHandle(
                        cohort_id=cohort_id,
                        task_name=task_name,
                        gpu_id=gpu_id,
                        local_idx=local_idx,
                        cohort_size=self.cohort_size,
                        actor=actor,
                    )
                )
        except BaseException as exc:
            self._idle_by_task.clear()
            self._live_cohorts_by_task.clear()
            if isinstance(exc, asyncio.CancelledError) and (
                self._stopped or self._stop_event.is_set()
            ):
                raise RuntimeError(
                    "RoboDojoGroupCohortPool stopped during start()"
                ) from None
            raise

        self._all_cohorts = handles
        for handle in handles:
            self._live_cohorts_by_task[handle.task_name] += 1
            self._idle_by_task[handle.task_name].put_nowait(handle)
        self._started = True

    def _return_cohort_nowait(self, cohort: _CohortHandle) -> None:
        """Synchronously return a cohort handle without yielding (cancellation-safe)."""
        if not cohort.healthy:
            self._schedule_dead_cohort_recovery(cohort)
            return
        if (
            self._started
            and not self._stopped
            and cohort.task_name in self._idle_by_task
        ):
            self._idle_by_task[cohort.task_name].put_nowait(cohort)

    def _decrement_live_cohorts(self, task_name: str) -> None:
        remaining = max(0, self._live_cohorts_by_task.get(task_name, 0) - 1)
        self._live_cohorts_by_task[task_name] = remaining
        if remaining == 0 and task_name in self._idle_by_task:
            self._idle_by_task[task_name].put_nowait(None)

    async def _acquire_cohort(self, task_name: str) -> _CohortHandle:
        queue = self._idle_by_task[task_name]
        while True:
            if self._live_cohorts_by_task.get(task_name, 0) <= 0:
                raise RuntimeError(
                    f"No live RoboDojo cohorts remain for task {task_name!r} "
                    f"(all workers exhausted max_actor_respawns={self._max_actor_respawns})."
                )
            cohort = await queue.get()
            if cohort is None:
                queue.put_nowait(None)
                raise RuntimeError(
                    f"No live RoboDojo cohorts remain for task {task_name!r} "
                    f"(all workers exhausted max_actor_respawns={self._max_actor_respawns})."
                )
            if cohort.healthy:
                return cohort
            self._schedule_dead_cohort_recovery(cohort)

    async def _kill_dying_cohort(self, cohort: _CohortHandle) -> None:
        try:
            await asyncio.to_thread(self._kill_handles, [cohort])
        finally:
            if cohort in self._dying_cohorts:
                self._dying_cohorts.remove(cohort)

    def _schedule_dead_cohort_recovery(self, cohort: _CohortHandle) -> None:
        if self._stopped or not self._started:
            return
        if cohort in self._all_cohorts:
            self._all_cohorts.remove(cohort)
        if cohort not in self._dying_cohorts:
            self._dying_cohorts.append(cohort)
        if cohort.respawn_count >= self._max_actor_respawns:
            logger.error(
                "RoboDojo cohort %s exceeded max_actor_respawns=%d; dropping slot.",
                cohort.cohort_id,
                self._max_actor_respawns,
            )
            self._decrement_live_cohorts(cohort.task_name)
            self._track_bg_task(asyncio.create_task(self._kill_dying_cohort(cohort)))
            return
        self._track_bg_task(asyncio.create_task(self._respawn_cohort(cohort)))

    async def _respawn_cohort(self, dead: _CohortHandle) -> None:
        await self._kill_dying_cohort(dead)
        if self._stopped or self._stop_event.is_set() or not self._started:
            return
        next_attempt = dead.respawn_count + 1
        lifetime = dead.lifetime_respawns + 1
        cohort_id = f"gpu{dead.gpu_id}_c{dead.local_idx}_{dead.task_name}_r{lifetime}"
        logger.warning(
            "Respawning dead RoboDojo cohort %s -> %s (consecutive attempt %d/%d, "
            "lifetime %d).",
            dead.cohort_id,
            cohort_id,
            next_attempt,
            self._max_actor_respawns,
            lifetime,
        )
        try:
            (actor,) = await self._spawn_actors_cancellable(
                [(dead.task_name, dead.gpu_id, dead.local_idx, cohort_id)],
                check_committed=lambda: self._started and not self._stopped,
            )
            replacement = _CohortHandle(
                cohort_id=cohort_id,
                task_name=dead.task_name,
                gpu_id=dead.gpu_id,
                local_idx=dead.local_idx,
                cohort_size=dead.cohort_size,
                actor=actor,
                healthy=True,
                respawn_count=next_attempt,
                lifetime_respawns=lifetime,
            )
            self._all_cohorts.append(replacement)
            self._stats["actor_respawns"] += 1
            self._idle_by_task[replacement.task_name].put_nowait(replacement)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if self._stopped or self._stop_event.is_set() or not self._started:
                return
            logger.error("Failed to respawn RoboDojo cohort %s: %r", cohort_id, exc)
            self._decrement_live_cohorts(dead.task_name)

    async def open_session(
        self,
        session_id: str,
        spec: dict[str, Any],
        *,
        cancelled_fn: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Join ``session_id`` to its GRPO group's cohort and return Turn 0 obs."""
        if self._stopped:
            raise RuntimeError("RoboDojoGroupCohortPool has been stopped")
        if not self._started:
            await self.start()
        assert self._group_create_lock is not None

        has_explicit_group = "group_id" in spec and spec["group_id"] is not None
        group_id: str = str(spec["group_id"]) if has_explicit_group else session_id
        raw_token = spec.get("group_token") if has_explicit_group else None
        barrier_key: Hashable = (
            (group_id, str(raw_token)) if raw_token is not None else group_id
        )
        task_name = str(spec.get("task_name") or self.tasks[0])
        if task_name not in self._idle_by_task:
            raise ValueError(
                f"Unknown RoboDojo task {task_name!r}; available pool tasks: {self.tasks}"
            )
        default_group_size = self.cohort_size if has_explicit_group else 1
        group_size = int(spec.get("group_size", default_group_size))
        if group_size <= 0 or group_size > self.cohort_size:
            raise ValueError(
                f"group_size must be in [1, cohort_size={self.cohort_size}], "
                f"got {group_size}; split larger GRPO groups into distinct "
                "sub-group IDs at the caller or increase cohort_size."
            )
        barrier_timeout_s = (
            float(spec["open_barrier_timeout_s"])
            if spec.get("open_barrier_timeout_s") is not None
            else self._open_barrier_timeout_s
        )

        async with self._group_create_lock:
            if cancelled_fn is not None and cancelled_fn():
                raise RuntimeError(
                    f"RoboDojo session {session_id!r} cancelled before group registration"
                )
            if session_id in self._session_to_group:
                raise RuntimeError(
                    f"RoboDojo session {session_id!r} is already active in pool"
                )
            if (
                isinstance(barrier_key, tuple)
                and barrier_key in self._aborted_group_tokens
            ):
                raise self._aborted_group_tokens[barrier_key]
            group = self._groups.get(barrier_key)
            created_new = False
            if group is None:
                group = _GroupCohortSession(
                    group_id=group_id,
                    barrier_key=barrier_key,
                    task_name=task_name,
                    expected_size=group_size,
                    cohort=None,
                    pool=self,
                )
                self._groups[barrier_key] = group
                created_new = True
            else:
                if group.task_name != task_name:
                    raise ValueError(
                        f"group {group_id!r} is bound to task {group.task_name!r}, "
                        f"got mismatched task_name={task_name!r}"
                    )
                if group.expected_size != group_size:
                    raise ValueError(
                        f"group {group_id!r} expected group_size={group.expected_size}, "
                        f"got conflicting group_size={group_size}"
                    )
            try:
                slot, trigger_reset = await group.reserve_slot(session_id, spec)
            except BaseException:
                if created_new and self._groups.get(barrier_key) is group:
                    self._groups.pop(barrier_key, None)
                raise
            self._session_to_group[session_id] = group

        try:
            return await group.await_open(
                session_id,
                slot,
                trigger_reset=trigger_reset,
                barrier_timeout_s=barrier_timeout_s,
            )
        except BaseException:
            close_task = self._track_bg_task(
                asyncio.create_task(self.close_session(session_id))
            )
            await asyncio.shield(close_task)
            raise

    async def query_session(
        self, session_id: str, query_req: dict[str, Any]
    ) -> dict[str, Any]:
        """Run a zero-step sensor query (``pixel_to_3d`` / ``zoom_crop``) on a slot."""
        group = self._session_to_group.get(session_id)
        if group is None:
            raise RuntimeError(f"unknown RoboDojo session {session_id!r}")
        res = await group.query(session_id, query_req)
        self._stats["completed_queries"] += 1
        return res

    async def step_session(
        self, session_id: str, action: dict[str, Any]
    ) -> dict[str, Any]:
        """Submit one trajectory's motion command to its group's cohort barrier."""
        group = self._session_to_group.get(session_id)
        if group is None:
            raise RuntimeError(f"unknown RoboDojo session {session_id!r}")
        return await group.execute(session_id, action)

    async def close_session(self, session_id: str) -> None:
        """Close one trajectory; release the cohort when the whole group finishes."""
        group = self._session_to_group.pop(session_id, None)
        if group is not None:
            await group.close_session(session_id)

    async def _release_group(self, group: _GroupCohortSession) -> None:
        assert self._group_create_lock is not None
        should_detach = False
        async with group.lock:
            if not group.detached:
                group.detached = True
                should_detach = True

        if should_detach:
            async with self._group_create_lock:
                if self._groups.get(group.barrier_key) is group:
                    self._groups.pop(group.barrier_key, None)
                for sid in list(group.session_to_slot):
                    if self._session_to_group.get(sid) is group:
                        self._session_to_group.pop(sid, None)
                if group.open_failed is not None and isinstance(
                    group.barrier_key, tuple
                ):
                    self._aborted_group_tokens[group.barrier_key] = group.open_failed
                    while len(self._aborted_group_tokens) > 4096:
                        oldest = next(iter(self._aborted_group_tokens))
                        self._aborted_group_tokens.pop(oldest, None)

        await self._return_group_cohort(group)

    async def _return_group_cohort(self, group: _GroupCohortSession) -> None:
        async with group.lock:
            if group.active_worker_ops > 0:
                # Defer returning cohort until the in-flight worker thread finishes.
                cohort = None
            else:
                cohort, group.cohort = group.cohort, None
        if cohort is not None:
            if not cohort.healthy:
                self._schedule_dead_cohort_recovery(cohort)
                return
            if group.opened:
                self._stats["completed_groups"] += 1
                cohort.respawn_count = 0
            if (
                self._started
                and not self._stopped
                and group.task_name in self._idle_by_task
            ):
                self._idle_by_task[group.task_name].put_nowait(cohort)

    def _next_retry_seeds(
        self, task_name: str, initial_seeds: list[int], attempt: int
    ) -> list[int]:
        """Choose retry seeds after ``UnStableError`` while staying inside valid layouts."""
        if attempt == 0:
            return list(initial_seeds)
        valid_layouts = self.task_layouts.get(task_name)
        if valid_layouts:
            n = len(valid_layouts)
            index_by_seed = {seed: idx for idx, seed in enumerate(valid_layouts)}
            return [
                valid_layouts[(index_by_seed.get(s, s % n) + attempt) % n]
                for s in initial_seeds
            ]
        return [(s + attempt) % self.num_layouts_per_task for s in initial_seeds]

    async def _call_cohort_reset_with_retry(
        self,
        cohort: _CohortHandle,
        seeds: list[int],
        *,
        should_abort: Callable[[], bool] | None = None,
    ) -> list[dict[str, Any]]:
        initial_seeds = list(seeds)
        for attempt in range(UNSTABLE_RESET_ATTEMPTS):
            if should_abort is not None and should_abort():
                raise RuntimeError("RoboDojo group aborted before cohort reset attempt")
            current_seeds = (
                initial_seeds
                if attempt == 0
                else self._next_retry_seeds(cohort.task_name, initial_seeds, attempt)
            )
            try:
                return await asyncio.to_thread(
                    cohort.actor.reset_macro,
                    current_seeds,
                    encode_png_compress_level=self.png_compress_level,
                    overlay_coord_ruler=self.overlay_coord_ruler,
                )
            except Exception as exc:
                if _is_dead_worker_error(exc):
                    cohort.healthy = False
                    raise
                if not is_unstable_scene(exc) or attempt == UNSTABLE_RESET_ATTEMPTS - 1:
                    raise
                self._stats["unstable_retries"] += 1
        raise RuntimeError("Unreachable reset retry loop")

    async def _call_cohort_step(
        self,
        cohort: _CohortHandle,
        actions: list[dict[str, Any] | None],
    ) -> list[dict[str, Any]]:
        try:
            return await asyncio.to_thread(
                cohort.actor.step_macro,
                actions,
                encode_png_compress_level=self.png_compress_level,
                overlay_coord_ruler=self.overlay_coord_ruler,
            )
        except Exception as exc:
            if _is_dead_worker_error(exc):
                cohort.healthy = False
            raise

    async def _call_cohort_query(
        self,
        cohort: _CohortHandle,
        slot: int,
        query_req: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(cohort.actor.query_slot, slot, query_req)
        except Exception as exc:
            if _is_dead_worker_error(exc):
                cohort.healthy = False
            raise

    def get_stats(self) -> dict[str, int]:
        """Return O(1) pool counters (completed groups/steps/queries, retries, respawns)."""
        return dict(self._stats)

    def _drain_inflight_actors(self) -> list[Any]:
        with self._inflight_lock:
            actors = list(self._inflight_spawned_actors.values())
            self._inflight_spawned_actors.clear()
            return actors

    def _detach_for_stop(
        self,
    ) -> tuple[
        list[_CohortHandle],
        list[Any],
        asyncio.Task[None] | None,
        list[asyncio.Task],
        ThreadPoolExecutor | None,
    ]:
        self._stop_event.set()
        stop_err = RuntimeError("RoboDojoGroupCohortPool stopped")
        for group in list(self._groups.values()):
            group.abort_waiters(stop_err)
        cohorts, self._all_cohorts = self._all_cohorts, []
        dying, self._dying_cohorts = self._dying_cohorts, []
        for handle in dying:
            if handle not in cohorts:
                cohorts.append(handle)
        inflight_actors = self._drain_inflight_actors()
        self._groups.clear()
        self._aborted_group_tokens.clear()
        self._session_to_group.clear()
        self._idle_by_task.clear()
        self._live_cohorts_by_task.clear()
        self._started = False
        self._stopped = True
        start_task = self._start_task
        self._start_task = None
        if start_task is not None and not start_task.done():
            start_task.cancel()
        bg_tasks = list(self._bg_tasks)
        self._bg_tasks.clear()
        for task in bg_tasks:
            task.cancel()
        spawn_executor, self._spawn_executor = self._spawn_executor, None
        return cohorts, inflight_actors, start_task, bg_tasks, spawn_executor

    def stop(self) -> None:
        """Synchronously close and terminate all persistent cohort worker processes."""
        cohorts, inflight_actors, _start_task, _bg_tasks, spawn_executor = (
            self._detach_for_stop()
        )
        actors = [h.actor for h in cohorts]
        seen = {id(a) for a in actors}
        for actor in inflight_actors:
            if id(actor) not in seen:
                actors.append(actor)
                seen.add(id(actor))
        _close_actors(actors)
        if spawn_executor is not None:
            spawn_executor.shutdown(wait=True)
        # Re-drain any actor registered just before spawn_executor finished.
        extra_actors = self._drain_inflight_actors()
        if extra_actors:
            _close_actors(extra_actors)
        self._join_cleanup_threads(timeout_s=10.0)

    async def astop(self) -> None:
        """Asynchronously close and terminate all cohort worker processes off-loop (single-flight)."""
        if self._astop_task is None or self._astop_task.done():
            self._astop_task = asyncio.create_task(self._astop_impl())
            self._astop_task.add_done_callback(_consume_task_exception)
        await asyncio.shield(self._astop_task)

    async def _astop_impl(self) -> None:
        cohorts, inflight_actors, start_task, bg_tasks, spawn_executor = (
            self._detach_for_stop()
        )
        closed_ids: set[int] = set()

        def _collect_unclosed(
            extra_cohorts: list[_CohortHandle], extra_actors: list[Any]
        ) -> list[Any]:
            out: list[Any] = []
            for actor in [*[h.actor for h in extra_cohorts], *extra_actors]:
                aid = id(actor)
                if aid not in closed_ids:
                    closed_ids.add(aid)
                    out.append(actor)
            return out

        initial_actors = _collect_unclosed(cohorts, inflight_actors)
        initial_closed = False
        try:
            # Close detached live cohorts FIRST so hung/slow spawn threads never
            # delay releasing GPU VRAM or unblocking in-flight worker RPCs.
            if initial_actors:
                await asyncio.to_thread(_close_actors, initial_actors)
            initial_closed = True
            if start_task is not None and not start_task.done():
                with contextlib.suppress(BaseException):
                    await start_task
            if bg_tasks:
                with contextlib.suppress(BaseException):
                    await asyncio.gather(*bg_tasks, return_exceptions=True)
            if spawn_executor is not None:
                await asyncio.to_thread(spawn_executor.shutdown, wait=True)
            extra_cohorts: list[_CohortHandle] = []
            if self._all_cohorts or self._dying_cohorts:
                extra, self._all_cohorts = self._all_cohorts, []
                dying, self._dying_cohorts = self._dying_cohorts, []
                extra_cohorts.extend([*extra, *dying])
            late_actors = _collect_unclosed(
                extra_cohorts, self._drain_inflight_actors()
            )
            if late_actors:
                await asyncio.to_thread(_close_actors, late_actors)
            await asyncio.to_thread(self._join_cleanup_threads, 10.0)
        finally:
            remaining: list[Any] = []
            if not initial_closed:
                remaining.extend(initial_actors)
            extra_cohorts_fin: list[_CohortHandle] = []
            if self._all_cohorts or self._dying_cohorts:
                extra, self._all_cohorts = self._all_cohorts, []
                dying, self._dying_cohorts = self._dying_cohorts, []
                extra_cohorts_fin.extend([*extra, *dying])
            remaining.extend(
                _collect_unclosed(extra_cohorts_fin, self._drain_inflight_actors())
            )
            if remaining:
                self._spawn_cleanup_thread(remaining)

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

"""Group-level async, intra-group vectorized RoboDojo cohort pool for VLM agents.

Maps each GRPO group (``group_size`` trajectories, typically 8) onto one
persistent ``RoboDojoCohortProcess(num_envs=group_size)`` Ray actor:

- Across groups: completely asynchronous (each cohort resets, steps, and renders
  independently with zero cross-group locking).
- Within a group: trajectories synchronize at a deadlock-free ``GroupBarrier``
  so all active slots step PhysX, solve batched cuRobo IK, and render together,
  and the whole cohort resets cleanly once every trajectory in the group ends.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from rlinf.envs.sim.robodojo.robodojo_process import (
    UNSTABLE_RESET_ATTEMPTS,
    RoboDojoCohortProcess,
    build_robodojo_runtime_env_vars,
    build_robodojo_task_config,
    create_curobo_configs,
    encode_rgb_to_png_b64,
    is_unstable_scene,
)
from rlinf.envs.sim.robodojo.vlm_action import validate_action

__all__ = [
    "MPSDaemonManager",
    "RoboDojoGroupCohortPool",
]

_CLOSE_TIMEOUT_S = 5.0


def _format_macro_result(
    item: dict[str, Any], image_data: list[str] | None
) -> dict[str, Any]:
    return {
        "state": item.get("state"),
        "image_data": image_data,
        "instruction": item.get("instruction", ""),
        "done": bool(item.get("done", False)),
        "reward": float(item.get("reward", 0.0)),
        "success": bool(item.get("success", False)),
        "outcome": item.get("outcome"),
        "native_steps": int(item.get("native_steps", 0)),
        "env_end_reason": item.get("env_end_reason"),
    }


def _query_gpu_uuid(gpu_index: int) -> str:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    return out.splitlines()[0].strip()


class MPSDaemonManager:
    """Manage per-GPU CUDA MPS daemons for concurrent Isaac Sim cohort actors."""

    def __init__(self, gpu_ids: list[int], base_dir: Path | None = None) -> None:
        self._gpu_ids = sorted({int(g) for g in gpu_ids})
        self._base_dir = base_dir or Path(
            tempfile.mkdtemp(prefix="rlinf_robodojo_mps_")
        )
        self._procs: dict[int, subprocess.Popen] = {}
        self._pipe_dirs: dict[int, Path] = {}
        self._gpu_uuids: dict[int, str] = {}

    def start(self, timeout_s: float = 30.0) -> tuple[dict[int, str], dict[int, str]]:
        """Start one CUDA MPS daemon per GPU; return ``(pipe_dirs, gpu_uuids)``."""
        self._base_dir.mkdir(parents=True, exist_ok=True)
        for gpu_id in self._gpu_ids:
            pipe_dir = self._base_dir / f"gpu_{gpu_id}"
            pipe_dir.mkdir(parents=True, exist_ok=True)
            log_path = self._base_dir / f"gpu_{gpu_id}.log"
            gpu_uuid = _query_gpu_uuid(gpu_id)
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": gpu_uuid,
                "CUDA_MPS_PIPE_DIRECTORY": str(pipe_dir),
                "CUDA_MPS_LOG_DIRECTORY": str(self._base_dir / f"log_{gpu_id}"),
            }
            (self._base_dir / f"log_{gpu_id}").mkdir(parents=True, exist_ok=True)
            with log_path.open("ab") as log_file:
                proc = subprocess.Popen(
                    ["nvidia-cuda-mps-control", "-f"],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            deadline = time.monotonic() + timeout_s
            while not (pipe_dir / "control").exists():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(
                        f"CUDA MPS daemon failed to start for GPU {gpu_id}; see {log_path}"
                    )
                time.sleep(0.25)
            self._procs[gpu_id] = proc
            self._pipe_dirs[gpu_id] = pipe_dir
            self._gpu_uuids[gpu_id] = gpu_uuid
        return (
            {g: str(p) for g, p in self._pipe_dirs.items()},
            dict(self._gpu_uuids),
        )

    def stop(self) -> None:
        """Stop all managed MPS daemons and clean up temporary pipe directories."""
        for gpu_id, pipe_dir in list(self._pipe_dirs.items()):
            try:
                subprocess.run(
                    ["nvidia-cuda-mps-control"],
                    input="quit\n",
                    text=True,
                    env={**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(pipe_dir)},
                    timeout=5.0,
                    check=False,
                    capture_output=True,
                )
            except Exception:
                pass
            proc = self._procs.pop(gpu_id, None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self._pipe_dirs.clear()
        shutil.rmtree(self._base_dir, ignore_errors=True)


@dataclass
class _CohortHandle:
    """One persistent ``RoboDojoCohortProcess`` actor bound to a fixed task scene."""

    cohort_id: str
    task_name: str
    gpu_id: int
    cohort_size: int
    actor: Any
    prefetched_open: Optional[list[dict[str, Any]]] = None


@dataclass
class _GroupCohortSession:
    """Deadlock-free intra-group barrier binding one GRPO group shard to one cohort."""

    group_id: int
    sub_key: tuple[int, int]
    task_name: str
    expected_size: int
    cohort: Optional[_CohortHandle]
    pool: RoboDojoGroupCohortPool

    session_to_slot: dict[str, int] = field(default_factory=dict)
    assigned_count: int = 0
    seeds: list[int] = field(default_factory=list)
    alive_slots: set[int] = field(default_factory=set)
    opened: bool = False
    open_failed: BaseException | None = None
    open_results: list[dict[str, Any]] = field(default_factory=list)
    open_event: asyncio.Event = field(default_factory=asyncio.Event)

    # Current turn barrier state.
    pending_actions: dict[int, dict[str, dict[str, float]]] = field(
        default_factory=dict
    )
    pending_futures: dict[int, asyncio.Future] = field(default_factory=dict)
    stepping: bool = False
    closed: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def join_and_open(
        self, session_id: str, spec: dict[str, Any]
    ) -> dict[str, Any]:
        """Assign a slot in this group's cohort and wait for the batch reset."""
        trigger_reset = False
        async with self.lock:
            if session_id in self.session_to_slot:
                raise RuntimeError(
                    f"session {session_id!r} already joined group {self.group_id}"
                )
            slot = len(self.session_to_slot)
            if slot >= self.expected_size:
                raise RuntimeError(
                    f"group {self.group_id} exceeded cohort_size={self.expected_size}"
                )
            self.session_to_slot[session_id] = slot
            self.alive_slots.add(slot)
            layout_id = int(spec.get("layout_id", spec.get("reset_state_id", slot)))
            self.seeds.append(layout_id)
            if len(self.session_to_slot) == self.expected_size:
                trigger_reset = True

        if trigger_reset:
            await self._run_open_reset()
        else:
            await self.open_event.wait()

        if self.open_failed is not None:
            raise self.open_failed
        return dict(self.open_results[slot])

    async def _run_open_reset(self) -> None:
        try:
            if self.cohort is None:
                self.cohort = await self.pool._idle_by_task[self.task_name].get()
            prefetched = self.cohort.prefetched_open
            if prefetched is not None:
                self.cohort.prefetched_open = None
                encoded = prefetched
                self.pool._stats["eager_reset_hits"] += 1
            else:
                seeds = list(self.seeds)
                while len(seeds) < self.cohort.cohort_size:
                    seeds.append(seeds[-1] if seeds else 0)
                raw_list = await self.pool._call_cohort_reset_with_retry(
                    self.cohort, seeds
                )
                encoded = await self.pool._encode_macro_results(raw_list)
            async with self.lock:
                self.open_results = encoded
                self.opened = True
        except BaseException as exc:
            async with self.lock:
                self.open_failed = exc
        finally:
            self.open_event.set()

    async def execute(
        self, session_id: str, action: dict[str, dict[str, float]]
    ) -> dict[str, Any]:
        """Submit one trajectory's macro action and await the cohort's batch step."""
        validate_action(action)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        should_flush = False
        async with self.lock:
            slot = self.session_to_slot.get(session_id)
            if slot is None:
                raise RuntimeError(
                    f"unknown session {session_id!r} in group {self.group_id}"
                )
            if slot not in self.alive_slots:
                return {
                    "state": None,
                    "image_data": None,
                    "done": True,
                    "reward": 0.0,
                    "success": False,
                    "outcome": "already_done",
                    "native_steps": 0,
                }
            self.pending_actions[slot] = action
            self.pending_futures[slot] = fut
            if not self.stepping and len(self.pending_actions) >= len(self.alive_slots):
                self.stepping = True
                should_flush = True

        if should_flush:
            await self._flush_step_batch()
        return await fut

    async def _flush_step_batch(self) -> None:
        while True:
            async with self.lock:
                if not self.pending_actions or len(self.pending_actions) < len(
                    self.alive_slots
                ):
                    self.stepping = False
                    return
                actions_map = dict(self.pending_actions)
                futures = dict(self.pending_futures)
                self.pending_actions.clear()
                self.pending_futures.clear()

            assert self.cohort is not None
            action_vec: list[dict[str, dict[str, float]] | None] = [
                actions_map.get(i) for i in range(self.cohort.cohort_size)
            ]
            try:
                raw_list = await self.pool._call_cohort_step(self.cohort, action_vec)
                encoded = await self.pool._encode_macro_results(raw_list)
                self.pool._stats["completed_steps"] += 1
            except BaseException as exc:
                for fut in futures.values():
                    if not fut.done():
                        fut.set_exception(exc)
                async with self.lock:
                    self.stepping = False
                return

            async with self.lock:
                for slot, fut in futures.items():
                    res = dict(encoded[slot])
                    if res.get("done"):
                        self.alive_slots.discard(slot)
                    if not fut.done():
                        fut.set_result(res)
                # Loop again if new actions already arrived for all remaining alive slots.
                if not self.alive_slots or len(self.pending_actions) < len(
                    self.alive_slots
                ):
                    self.stepping = False
                    return

    async def close_session(self, session_id: str) -> None:
        """Mark one trajectory done; wake remaining barrier waiters or release cohort."""
        should_flush = False
        release_cohort = False
        trigger_open_abort = False
        async with self.lock:
            slot = self.session_to_slot.get(session_id)
            if slot is None:
                return
            self.alive_slots.discard(slot)
            fut = self.pending_futures.pop(slot, None)
            self.pending_actions.pop(slot, None)
            if fut is not None and not fut.done():
                fut.cancel()
            if (
                not self.opened
                and not self.open_event.is_set()
                and not self.alive_slots
            ):
                self.open_failed = RuntimeError(
                    f"group {self.group_id} closed before open"
                )
                trigger_open_abort = True
            if (
                self.opened
                and self.alive_slots
                and not self.stepping
                and len(self.pending_actions) >= len(self.alive_slots)
            ):
                self.stepping = True
                should_flush = True
            if not self.alive_slots and not self.closed:
                self.closed = True
                release_cohort = True

        if trigger_open_abort:
            self.open_event.set()
        if should_flush:
            await self._flush_step_batch()
        if release_cohort:
            await self.pool._release_group(self)


class RoboDojoGroupCohortPool:
    """Manage persistent ``RoboDojoCohortProcess`` actors scheduled per GRPO group."""

    def __init__(
        self,
        *,
        tasks: list[str],
        gpu_ids: list[int],
        cohorts_per_gpu: int = 4,
        cohort_size: int = 8,
        assets_path: str | None = None,
        save_dir: str = "/tmp/rlinf_robodojo_cohorts",
        task_config: dict[str, Any] | None = None,
        python_interpreter_path: str | None = None,
        use_mps: bool = False,
        png_compress_level: int = 1,
        eager_reset: bool = False,
        actor_factory: Optional[Callable[[str, int, int, dict[str, Any]], Any]] = None,
    ) -> None:
        if not tasks:
            raise ValueError("RoboDojoGroupCohortPool requires at least one task name")
        if cohort_size <= 0 or cohorts_per_gpu <= 0:
            raise ValueError("cohort_size and cohorts_per_gpu must be positive")
        self.tasks = list(tasks)
        self.gpu_ids = [int(g) for g in gpu_ids]
        self.cohorts_per_gpu = int(cohorts_per_gpu)
        self.cohort_size = int(cohort_size)
        self.assets_path = assets_path or os.environ.get("ROBODOJO_ASSETS_ROOT")
        self.save_dir = Path(save_dir)
        self.base_task_config = dict(task_config or {})
        self.python_interpreter_path = python_interpreter_path
        self.use_mps = bool(use_mps)
        self.png_compress_level = int(png_compress_level)
        # Background pre-reset is only valid for random-layout training where reset
        # samples a fresh scene independent of deterministic per-session layout_id.
        self.eager_reset = bool(eager_reset) and bool(
            self.base_task_config.get("random", False)
        )
        self._actor_factory = actor_factory

        self._mps: Optional[MPSDaemonManager] = None
        self._all_cohorts: list[_CohortHandle] = []
        self._idle_by_task: dict[str, asyncio.Queue[_CohortHandle]] = {}
        self._groups: dict[tuple[int, int], _GroupCohortSession] = {}
        self._group_shard_cursor: dict[int, int] = {}
        self._group_create_lock: Optional[asyncio.Lock] = None
        self._session_to_group: dict[str, tuple[int, int]] = {}
        self._encode_executor: Optional[ThreadPoolExecutor] = None
        self._bg_reset_tasks: set[asyncio.Task] = set()
        self._started = False
        self._stopped = False

        self._stats: dict[str, int] = {
            "completed_groups": 0,
            "completed_steps": 0,
            "unstable_retries": 0,
            "eager_reset_hits": 0,
        }

    @property
    def total_cohorts(self) -> int:
        return len(self.gpu_ids) * self.cohorts_per_gpu

    @property
    def total_capacity(self) -> int:
        return self.total_cohorts * self.cohort_size

    async def start(self) -> None:
        """Spawn persistent cohort actors across configured GPUs and verify readiness."""
        if self._started:
            return
        self._group_create_lock = asyncio.Lock()
        self._encode_executor = ThreadPoolExecutor(
            max_workers=min(32, max(4, self.total_cohorts)),
            thread_name_prefix="robodojo-png",
        )
        for task in self.tasks:
            self._idle_by_task[task] = asyncio.Queue()

        mps_dirs: dict[int, str] = {}
        mps_uuids: dict[int, str] = {}
        if self.use_mps and self._actor_factory is None:
            self._mps = MPSDaemonManager(self.gpu_ids)
            mps_dirs, mps_uuids = self._mps.start()

        if self.assets_path is not None and self._actor_factory is None:
            create_curobo_configs(str(self.assets_path))

        handles: list[_CohortHandle] = []
        slot_counter = 0
        for gpu_id in self.gpu_ids:
            for local_idx in range(self.cohorts_per_gpu):
                task_name = self.tasks[slot_counter % len(self.tasks)]
                cohort_id = f"gpu{gpu_id}_c{local_idx}_{task_name}"
                slot_counter += 1
                base_kit_args = str(self.base_task_config.get("kit_args", "")).strip()
                if "renderer/activeGpu" not in base_kit_args:
                    kit_args = f"{base_kit_args} --/renderer/activeGpu={gpu_id}".strip()
                else:
                    kit_args = base_kit_args
                cfg = build_robodojo_task_config(
                    {
                        "env_cfg_type": "arx_x5",
                        "headless": True,
                        "random": False,
                        "use_fabric": True,
                        "slim_physx": True,
                        "use_batched_ik": True,
                        "action_dims": [6, 6, 1, 1],
                        **self.base_task_config,
                        "kit_args": kit_args,
                        "task_name": task_name,
                        "save_dir": str(self.save_dir / cohort_id),
                    }
                )
                if self._actor_factory is not None:
                    actor = self._actor_factory(
                        task_name, gpu_id, self.cohort_size, cfg
                    )
                else:
                    actor = self._spawn_ray_actor(
                        cohort_id,
                        gpu_id,
                        cfg,
                        mps_dirs.get(gpu_id),
                        mps_uuids.get(gpu_id),
                    )
                handles.append(
                    _CohortHandle(
                        cohort_id=cohort_id,
                        task_name=task_name,
                        gpu_id=gpu_id,
                        cohort_size=self.cohort_size,
                        actor=actor,
                    )
                )

        if self._actor_factory is None:
            ready_refs = [h.actor.ready.remote() for h in handles]
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, ray.get, ready_refs)

        self._all_cohorts = handles
        for handle in handles:
            self._idle_by_task[handle.task_name].put_nowait(handle)
        self._started = True

    def _spawn_ray_actor(
        self,
        cohort_id: str,
        gpu_id: int,
        task_config: dict[str, Any],
        mps_pipe_dir: str | None,
        cuda_device_spec: str | None = None,
    ) -> Any:
        # Under CUDA MPS, clients must match the MPS daemon's UUID so GPU 1..N
        # expose local cuda:0 instead of filtering out index >= 1.
        env_vars = build_robodojo_runtime_env_vars(
            self.assets_path,
            cuda_visible_devices=cuda_device_spec or str(gpu_id),
            cuda_mps_pipe_dir=mps_pipe_dir,
        )
        runtime_env: dict[str, Any] = {"env_vars": env_vars}
        if self.python_interpreter_path:
            runtime_env["py_executable"] = str(self.python_interpreter_path)
        node_strategy = NodeAffinitySchedulingStrategy(
            node_id=ray.get_runtime_context().get_node_id(), soft=False
        )
        return RoboDojoCohortProcess.options(
            name=f"RoboDojoCohort-{cohort_id}-{uuid4().hex[:8]}",
            scheduling_strategy=node_strategy,
            runtime_env=runtime_env,
        ).remote(task_config, self.cohort_size, list(range(self.cohort_size)))

    async def open_session(
        self, session_id: str, spec: dict[str, Any]
    ) -> dict[str, Any]:
        """Join ``session_id`` to its GRPO group's cohort and return Turn 0 obs."""
        if self._stopped:
            raise RuntimeError("RoboDojoGroupCohortPool has been stopped")
        if not self._started:
            await self.start()
        assert self._group_create_lock is not None
        group_id = int(spec.get("group_id", hash(session_id) & 0x7FFFFFFF))
        task_name = str(spec.get("task_name") or self.tasks[0])
        if task_name not in self._idle_by_task:
            raise ValueError(
                f"Unknown RoboDojo task {task_name!r}; available pool tasks: {self.tasks}"
            )
        group_size = int(spec.get("group_size", self.cohort_size))
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")

        async with self._group_create_lock:
            shard_idx = self._group_shard_cursor.get(group_id, 0)
            sub_key = (group_id, shard_idx)
            group = self._groups.get(sub_key)
            if group is None:
                remaining = group_size - shard_idx * self.cohort_size
                expected_size = (
                    min(self.cohort_size, remaining)
                    if remaining > 0
                    else min(self.cohort_size, group_size)
                )
                group = _GroupCohortSession(
                    group_id=group_id,
                    sub_key=sub_key,
                    task_name=task_name,
                    expected_size=expected_size,
                    cohort=None,
                    pool=self,
                )
                self._groups[sub_key] = group
            group.assigned_count += 1
            if group.assigned_count >= group.expected_size:
                self._group_shard_cursor[group_id] = shard_idx + 1
            self._session_to_group[session_id] = sub_key

        try:
            return await group.join_and_open(session_id, spec)
        except BaseException:
            await self.close_session(session_id)
            raise

    async def step_session(
        self, session_id: str, action: dict[str, dict[str, float]]
    ) -> dict[str, Any]:
        """Submit one trajectory's macro action to its group's cohort barrier."""
        group_id = self._session_to_group.get(session_id)
        if group_id is None or group_id not in self._groups:
            raise RuntimeError(f"unknown RoboDojo session {session_id!r}")
        return await self._groups[group_id].execute(session_id, action)

    async def close_session(self, session_id: str) -> None:
        """Close one trajectory; release the cohort when the whole group finishes."""
        group_id = self._session_to_group.pop(session_id, None)
        if group_id is None:
            return
        group = self._groups.get(group_id)
        if group is not None:
            await group.close_session(session_id)

    async def _release_group(self, group: _GroupCohortSession) -> None:
        assert self._group_create_lock is not None
        async with self._group_create_lock:
            if self._groups.get(group.sub_key) is group:
                self._groups.pop(group.sub_key, None)
            if not any(gid == group.group_id for gid, _ in self._groups):
                self._group_shard_cursor.pop(group.group_id, None)
        cohort, group.cohort = group.cohort, None
        if cohort is not None:
            self._stats["completed_groups"] += 1
            if self.eager_reset and self._started:
                task = asyncio.create_task(self._background_pre_reset(cohort))
                self._bg_reset_tasks.add(task)
                task.add_done_callback(self._bg_reset_tasks.discard)
            else:
                await self._idle_by_task[group.task_name].put(cohort)

    async def _background_pre_reset(self, cohort: _CohortHandle) -> None:
        try:
            seeds = list(range(cohort.cohort_size))
            raw_list = await self._call_cohort_reset_with_retry(cohort, seeds)
            cohort.prefetched_open = await self._encode_macro_results(raw_list)
        except asyncio.CancelledError:
            cohort.prefetched_open = None
            return
        except Exception:
            # Fall back to foreground reset when the next group acquires this cohort.
            cohort.prefetched_open = None
        if self._started:
            await self._idle_by_task[cohort.task_name].put(cohort)

    async def _call_cohort_reset_with_retry(
        self, cohort: _CohortHandle, seeds: list[int]
    ) -> list[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        current_seeds = list(seeds)
        for attempt in range(UNSTABLE_RESET_ATTEMPTS):
            try:
                if self._actor_factory is not None:
                    return await loop.run_in_executor(
                        None, cohort.actor.reset_macro, current_seeds
                    )
                ref = cohort.actor.reset_macro.remote(
                    current_seeds,
                    encode_png_compress_level=self.png_compress_level,
                )
                return await loop.run_in_executor(None, ray.get, ref)
            except Exception as exc:
                if not is_unstable_scene(exc) or attempt == UNSTABLE_RESET_ATTEMPTS - 1:
                    raise
                self._stats["unstable_retries"] += 1
                # Shift seeds slightly on retry if layout failed settle check.
                current_seeds = [s + 1 for s in current_seeds]
        raise RuntimeError("Unreachable reset retry loop")

    async def _call_cohort_step(
        self,
        cohort: _CohortHandle,
        actions: list[dict[str, dict[str, float]] | None],
    ) -> list[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        if self._actor_factory is not None:
            return await loop.run_in_executor(None, cohort.actor.step_macro, actions)
        ref = cohort.actor.step_macro.remote(
            actions,
            encode_png_compress_level=self.png_compress_level,
        )
        return await loop.run_in_executor(None, ray.get, ref)

    async def _encode_macro_results(
        self, raw_list: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if raw_list and all("image_data" in item for item in raw_list):
            return [
                _format_macro_result(item, item.get("image_data")) for item in raw_list
            ]
        loop = asyncio.get_running_loop()

        def _encode_one(item: dict[str, Any]) -> dict[str, Any]:
            images = item.get("images")
            image_data = (
                [
                    encode_rgb_to_png_b64(img, compress_level=self.png_compress_level)
                    for img in images
                ]
                if images
                else None
            )
            return _format_macro_result(item, image_data)

        tasks = [
            loop.run_in_executor(self._encode_executor, _encode_one, item)
            for item in raw_list
        ]
        return list(await asyncio.gather(*tasks))

    def get_stats(self) -> dict[str, int]:
        """Return O(1) pool counters (completed groups/steps, retries, eager hits)."""
        return dict(self._stats)

    def stop(self) -> None:
        """Close and terminate all persistent cohort actors and MPS daemons."""
        cohorts, self._all_cohorts = self._all_cohorts, []
        self._groups.clear()
        self._group_shard_cursor.clear()
        self._session_to_group.clear()
        self._started = False
        self._stopped = True
        for task in list(self._bg_reset_tasks):
            task.cancel()
        self._bg_reset_tasks.clear()
        if cohorts:
            if self._actor_factory is not None:
                for handle in cohorts:
                    try:
                        handle.actor.close(False)
                    except Exception:
                        pass
            elif ray.is_initialized():
                close_refs = [h.actor.close.remote(False) for h in cohorts]
                try:
                    ready_refs, _ = ray.wait(
                        close_refs,
                        num_returns=len(close_refs),
                        timeout=_CLOSE_TIMEOUT_S,
                    )
                    for ref in ready_refs:
                        try:
                            ray.get(ref)
                        except ray.exceptions.RayActorError:
                            pass
                finally:
                    for handle in cohorts:
                        try:
                            ray.kill(handle.actor, no_restart=True)
                        except ray.exceptions.RayActorError:
                            pass
        if self._encode_executor is not None:
            self._encode_executor.shutdown(wait=False)
            self._encode_executor = None
        if self._mps is not None:
            self._mps.stop()
            self._mps = None

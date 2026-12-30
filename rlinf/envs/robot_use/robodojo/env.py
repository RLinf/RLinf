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

"""RoboDojo cohort Robot-Use environment hosted by RLinf's unified ``EnvServer``."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from dataclasses import dataclass, field
from typing import Any, ClassVar
from uuid import uuid4

from rlinf.envs.env import SandboxMode, local_only
from rlinf.envs.robot_use.base import RobotUseEnv, to_plain_dict
from rlinf.envs.robot_use.robodojo.cohort_pool import RoboDojoGroupCohortPool
from rlinf.envs.robot_use.robodojo.tools import ROBODOJO_CAMERAS

__all__ = [
    "RoboDojoRobotUseEnv",
    "make_scoped_robodojo_env_cls",
]


def _normalize_tasks(raw: Any) -> list[str]:
    if raw is None:
        raise ValueError("RoboDojoRobotUseEnv requires 'tasks' in env_cfg.")
    if isinstance(raw, str):
        tasks = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        tasks = [str(t).strip() for t in raw if str(t).strip()]
    if not tasks:
        raise ValueError(f"RoboDojoRobotUseEnv requires non-empty tasks, got {raw!r}")
    return tasks


def _load_seed_map(seeds_path: str | None) -> dict[str, list[int]]:
    if not seeds_path:
        return {}
    with open(seeds_path) as stream:
        loaded = json.load(stream)
    out: dict[str, list[int]] = {}
    for name, entry in loaded.items():
        if isinstance(entry, dict) and entry.get("success_seeds"):
            out[str(name)] = [int(s) for s in entry["success_seeds"]]
        elif isinstance(entry, list):
            out[str(name)] = [int(s) for s in entry]
    return out


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _build_cohort_pool(cfg_dict: dict[str, Any]) -> RoboDojoGroupCohortPool:
    tasks = _normalize_tasks(cfg_dict.get("tasks"))
    gpu_ids = [int(g) for g in cfg_dict.get("gpu_ids", [0])]
    task_layouts = (
        dict(cfg_dict["task_layouts"])
        if cfg_dict.get("task_layouts")
        else _load_seed_map(cfg_dict.get("seeds_path"))
    )
    raw_cohort_counts = to_plain_dict(cfg_dict.get("task_cohort_counts"))
    task_cohort_counts = (
        {str(k): int(v) for k, v in raw_cohort_counts.items()}
        if raw_cohort_counts
        else None
    )
    return RoboDojoGroupCohortPool(
        tasks=tasks,
        gpu_ids=gpu_ids,
        cohorts_per_gpu=int(cfg_dict.get("cohorts_per_gpu", 4)),
        cohort_size=int(cfg_dict.get("cohort_size", 8)),
        assets_path=cfg_dict.get("assets_path")
        or os.environ.get("ROBODOJO_ASSETS_ROOT"),
        source_root=cfg_dict.get("source_root")
        or os.environ.get("ROBODOJO_SOURCE_ROOT"),
        save_dir=cfg_dict.get("save_dir"),
        task_config=to_plain_dict(cfg_dict.get("task_config")),
        cohort_python=(
            _normalize_optional_str(cfg_dict.get("cohort_python"))
            or _normalize_optional_str(cfg_dict.get("python_interpreter_path"))
        ),
        png_compress_level=int(cfg_dict.get("png_compress_level", 1)),
        enable_depth_tools=bool(cfg_dict.get("enable_depth_tools", True)),
        enable_zoom_crop=bool(cfg_dict.get("enable_zoom_crop", True)),
        overlay_coord_ruler=bool(cfg_dict.get("overlay_coord_ruler", True)),
        num_layouts_per_task=int(cfg_dict.get("num_layouts_per_task", 50)),
        task_layouts=task_layouts or None,
        task_cohort_counts=task_cohort_counts,
        max_actor_respawns=int(cfg_dict.get("max_actor_respawns", 3)),
        startup_timeout_s=float(cfg_dict.get("startup_timeout_s", 300.0)),
        request_timeout_s=float(cfg_dict.get("request_timeout_s", 300.0)),
        open_barrier_timeout_s=(
            float(cfg_dict["open_barrier_timeout_s"])
            if cfg_dict.get("open_barrier_timeout_s") is not None
            else None
        ),
        curobo_cuda_graph=(
            None
            if cfg_dict.get("curobo_cuda_graph") is None
            else bool(cfg_dict.get("curobo_cuda_graph"))
        ),
    )


@dataclass
class _StoppingPoolMarker:
    loop: asyncio.AbstractEventLoop | None
    done_event: asyncio.Event | None
    thread_event: threading.Event = field(default_factory=threading.Event)


class _ScopedCohortPoolHolder:
    """Server-scoped refcounted holder sharing one ``RoboDojoGroupCohortPool``
    across all ``RoboDojoRobotUseEnv`` instances inside a single ``EnvServer``.

    Each ``EnvServer`` resolves its own holder via :func:`make_scoped_robodojo_env_cls`,
    preventing independent local servers in the same process from colliding on
    pool state or refcounts while serializing teardown before restart.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: RoboDojoGroupCohortPool | None = None
        self._refcount = 0
        self._stopping: list[_StoppingPoolMarker] = []

    def acquire(self, cfg_dict: dict[str, Any]) -> RoboDojoGroupCohortPool:
        with self._lock:
            if self._pool is None:
                self._pool = _build_cohort_pool(cfg_dict)
            self._refcount += 1
            return self._pool

    def detach_for_release(
        self,
    ) -> tuple[RoboDojoGroupCohortPool, _StoppingPoolMarker] | None:
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        with self._lock:
            if self._pool is None:
                return None
            self._refcount -= 1
            if self._refcount <= 0:
                pool = self._pool
                self._pool = None
                self._refcount = 0
                marker = _StoppingPoolMarker(
                    loop=running_loop,
                    done_event=asyncio.Event() if running_loop is not None else None,
                )
                self._stopping.append(marker)
                return pool, marker
        return None

    def mark_stop_complete(self, marker: _StoppingPoolMarker) -> None:
        with self._lock:
            if marker in self._stopping:
                self._stopping.remove(marker)
        marker.thread_event.set()
        if marker.done_event is not None and marker.loop is not None:
            if not marker.loop.is_closed():
                marker.loop.call_soon_threadsafe(marker.done_event.set)

    async def wait_for_prior_stops(self) -> None:
        while True:
            with self._lock:
                markers = list(self._stopping)
            if not markers:
                return
            current_loop = asyncio.get_running_loop()
            for marker in markers:
                if (
                    marker.done_event is not None
                    and marker.loop is current_loop
                    and not marker.done_event.is_set()
                ):
                    await marker.done_event.wait()
                elif not marker.thread_event.is_set():
                    await asyncio.to_thread(marker.thread_event.wait)


class RoboDojoRobotUseEnv(RobotUseEnv):
    """Unified RLinf ``RobotUseEnv`` exposing one trajectory slot in a RoboDojo cohort.

    Hosted in-process by
    ``EnvServer.from_name("robot_use_robodojo", num_envs=..., env_cfg=...)``
    with all ``num_envs`` lightweight trajectory handles inside one server shard
    sharing a single server-scoped :class:`RoboDojoGroupCohortPool` (persistent
    Cohort-N subprocess workers with zero Ray dependency). Declares
    ``sandbox_mode = SandboxMode.NONE`` because wrapping individual instances in
    ``ProcessSandbox`` would break in-process cohort sharing.

    Advertises ``group_pinned = True`` via :meth:`static_spec` so ``EnvClient``
    routes all trajectories of the same GRPO ``group_id`` deterministically to
    the same shard (honoring either top-level ``reset(group_id=...)`` or
    ``options["group_id"]``). Pass an optional per-attempt
    ``options["group_token"]`` when reusing bounded ``group_id`` indices across
    steps and wanting immediate fail-fast for late siblings of an aborted group.
    """

    sandbox_mode: ClassVar[SandboxMode] = SandboxMode.NONE
    EMBODIMENT = "robodojo"
    GROUP_PINNED = True
    DEFAULT_CAMERAS = ROBODOJO_CAMERAS
    _pool_holder: ClassVar[_ScopedCohortPoolHolder | None] = None

    def __init__(
        self,
        cfg: Any = None,
        *,
        pool: RoboDojoGroupCohortPool | None = None,
        total_num_processes: int = 1,
    ) -> None:
        super().__init__(cfg)
        self._cfg = dict(self._raw_cfg)
        self._owns_holder_ref = False
        self._owns_private_pool = False
        if pool is not None:
            self._pool = pool
        elif self._pool_holder is not None:
            self._pool = self._pool_holder.acquire(self._cfg)
            self._owns_holder_ref = True
        else:
            cohort_size = int(self._cfg.get("cohort_size", 8))
            if int(total_num_processes) > 1 or cohort_size > 1:
                raise ValueError(
                    "RoboDojoRobotUseEnv requires a shared cohort pool when "
                    f"num_envs={int(total_num_processes)} or cohort_size={cohort_size} > 1. "
                    'Use EnvServer.from_name("robot_use_robodojo", ...) '
                    "(recommended, supports cluster/python sharding), "
                    "EnvServer(make_scoped_robodojo_env_cls(), ...), or pass a "
                    "shared pool=RoboDojoGroupCohortPool(...) explicitly."
                )
            self._pool = _build_cohort_pool(self._cfg)
            self._owns_private_pool = True
        self._active_session_id: str | None = None
        self._done: bool = False
        self._release_generation: int = 0
        self._closed = False

    @property
    def pool(self) -> RoboDojoGroupCohortPool:
        return self._pool

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Join the GRPO cohort barrier and return Turn 0 observation."""
        if self._closed:
            raise RuntimeError("RoboDojoRobotUseEnv has already been closed.")
        await self.on_release()
        gen = self._release_generation
        if self._pool_holder is not None and self._owns_holder_ref:
            await self._pool_holder.wait_for_prior_stops()
        if self._closed or self._release_generation != gen:
            raise RuntimeError("RoboDojoRobotUseEnv.reset() cancelled before open.")
        await self._pool.start()
        if self._closed or self._release_generation != gen:
            raise RuntimeError("RoboDojoRobotUseEnv.reset() cancelled before open.")

        episode_spec = dict(options or {})
        if seed is not None and episode_spec.get("layout_id") is None:
            episode_spec["layout_id"] = int(seed)
        sid = str(episode_spec.get("session_id") or f"rd-{uuid4().hex[:12]}")
        self._active_session_id = sid
        try:
            raw = await self._pool.open_session(
                sid,
                episode_spec,
                cancelled_fn=lambda: self._closed or self._release_generation != gen,
            )
        except BaseException:
            if self._active_session_id == sid:
                self._active_session_id = None
            raise
        if self._closed or self._release_generation != gen:
            if self._active_session_id == sid:
                self._active_session_id = None
            await self._pool.close_session(sid)
            raise RuntimeError("RoboDojoRobotUseEnv.reset() cancelled during open.")

        self._done = bool(raw.get("done", False))
        cameras = list(raw.get("cameras") or ROBODOJO_CAMERAS)
        obs = {
            "instruction": raw.get("instruction"),
            "state": raw.get("state"),
            "image_data": raw.get("image_data"),
            "cameras": cameras,
            "budget_left_pct": int(raw.get("budget_left_pct", 100)),
        }
        info = {
            "embodiment": self.EMBODIMENT,
            "cameras": cameras,
            "native_budget": raw.get("native_budget"),
        }
        return obs, info

    async def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Submit one Robot-Use motion tool command to the cohort step barrier."""
        if self._closed:
            raise RuntimeError("RoboDojoRobotUseEnv has already been closed.")
        if self._active_session_id is None:
            raise RuntimeError("RoboDojoRobotUseEnv.step() called before reset().")
        if self._done:
            return (
                {
                    "state": None,
                    "image_data": None,
                    "feedback": None,
                    "budget_left_pct": None,
                    "cameras": list(ROBODOJO_CAMERAS),
                },
                0.0,
                False,
                True,
                {
                    "done": True,
                    "success": False,
                    "outcome": "already_done",
                    "native_steps": 0,
                    "remaining_native_budget": None,
                    "budget_left_pct": None,
                    "env_end_reason": None,
                    "progress_score": 0.0,
                    "task_score": 0.0,
                    "timing": None,
                },
            )
        res = await self._pool.step_session(self._active_session_id, action)
        done = bool(res.get("done", False))
        self._done = done
        success = bool(res.get("success", False))
        terminated = done and success
        truncated = done and not success
        reward = float(res.get("reward", 0.0))
        cameras = list(res.get("cameras") or ROBODOJO_CAMERAS)
        obs = {
            "state": res.get("state"),
            "image_data": res.get("image_data"),
            "feedback": res.get("feedback"),
            "budget_left_pct": res.get("budget_left_pct"),
            "cameras": cameras,
        }
        info = {
            "done": done,
            "success": success,
            "outcome": res.get("outcome"),
            "native_steps": int(res.get("native_steps", 0)),
            "remaining_native_budget": res.get("remaining_native_budget"),
            "budget_left_pct": res.get("budget_left_pct"),
            "env_end_reason": res.get("env_end_reason"),
            "progress_score": float(res.get("progress_score", 0.0)),
            "task_score": float(res.get("task_score", 0.0)),
            "timing": res.get("timing"),
        }
        return obs, reward, terminated, truncated, info

    async def query(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute a zero-step read-only sensor query (``pixel_to_3d`` / ``zoom_crop``)."""
        if self._closed:
            raise RuntimeError("RoboDojoRobotUseEnv has already been closed.")
        if self._active_session_id is None or self._done:
            return {"error": "episode_closed"}
        return await self._pool.query_session(self._active_session_id, request)

    @local_only
    async def on_release(self) -> None:
        """Close the active trajectory in the cohort pool, waking waiting siblings."""
        self._release_generation += 1
        self._done = False
        sid = self._active_session_id
        self._active_session_id = None
        if sid is not None:
            await self._pool.close_session(sid)

    async def close(self) -> None:
        """Release active trajectory and shut down shared pool when last env closes."""
        if self._closed:
            return
        self._closed = True
        try:
            await self.on_release()
        finally:
            if self._owns_holder_ref and self._pool_holder is not None:
                self._owns_holder_ref = False
                detached = self._pool_holder.detach_for_release()
                if detached is not None:
                    pool_to_stop, stop_marker = detached
                    try:
                        await pool_to_stop.astop()
                    finally:
                        self._pool_holder.mark_stop_complete(stop_marker)
            elif self._owns_private_pool:
                self._owns_private_pool = False
                await self._pool.astop()


def make_scoped_robodojo_env_cls() -> type[RoboDojoRobotUseEnv]:
    """Return a ``RoboDojoRobotUseEnv`` subclass bound to a fresh server-scoped pool holder."""
    holder = _ScopedCohortPoolHolder()
    return type(
        "_ScopedRoboDojoRobotUseEnv",
        (RoboDojoRobotUseEnv,),
        {"_pool_holder": holder},
    )

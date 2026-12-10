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

"""Unified EnvPool supporting batched stepping and async session leases."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
import torch

from rlinf.scheduler.transport import (
    BinaryFrameCodec,
    CompressionCodec,
    HTTPTransportClient,
    TransportMode,
)
from rlinf.utils.logging import get_logger

from .manifest import EnvManifest
from .registry import EnvRegistry
from .runtime import (
    ExecResult,
    LeaseSpec,
    RuntimeDriver,
    RuntimeInstance,
    RuntimeRegistry,
)
from .session import EnvSession, EvalResult, StepResult
from .tuning import HostCapabilities, LaunchPlan, TuningResolver, TuningSpec

logger = get_logger()


class _VectorMicroBatcher:
    """Coalesce concurrent per-lane async ``step()`` calls into one vec-env step."""

    @staticmethod
    def extract_lane_slice(batch_val: Any, lane_idx: int) -> Any:
        if isinstance(batch_val, (torch.Tensor, np.ndarray)) and batch_val.ndim > 0:
            return batch_val[lane_idx]
        if isinstance(batch_val, dict):
            return {
                k: _VectorMicroBatcher.extract_lane_slice(v, lane_idx)
                for k, v in batch_val.items()
            }
        if isinstance(batch_val, list) and lane_idx < len(batch_val):
            return batch_val[lane_idx]
        return batch_val

    def __init__(
        self,
        vec_env: Any,
        *,
        num_envs: int,
        window_ms: float = 2.0,
        active_lane_count_fn: Any,
    ) -> None:
        self._vec_env = vec_env
        self._num_envs = num_envs
        self._window_s = max(0.0, window_ms / 1000.0)
        self._active_lane_count_fn = active_lane_count_fn
        self._pending: dict[int, tuple[Any, asyncio.Future[StepResult]]] = {}
        self._flush_handle: asyncio.TimerHandle | None = None
        self._last_actions: dict[int, Any] = {}
        self.dispatch_count = 0

    async def submit(self, lane_id: int, action: Any) -> StepResult:
        if lane_id in self._pending and not self._pending[lane_id][1].done():
            raise RuntimeError(
                f"Concurrent step() on vector lane {lane_id} while a previous step is still pending."
            )
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[StepResult] = loop.create_future()
        self._pending[lane_id] = (action, fut)
        self._last_actions[lane_id] = action
        active_lanes = max(1, int(self._active_lane_count_fn()))
        if len(self._pending) >= active_lanes or self._window_s == 0.0:
            if self._flush_handle is not None:
                self._flush_handle.cancel()
                self._flush_handle = None
            self._flush()
        elif self._flush_handle is None:
            self._flush_handle = loop.call_later(self._window_s, self._flush)
        return await fut

    def _build_batch_actions(
        self,
        pending: dict[int, tuple[Any, asyncio.Future[StepResult]]],
        sample_action: Any,
    ) -> Any:
        if isinstance(sample_action, torch.Tensor):
            batched = torch.zeros(
                (self._num_envs, *sample_action.shape),
                dtype=sample_action.dtype,
                device=sample_action.device,
            )
            for idx, (act, _) in pending.items():
                batched[idx] = act
            return batched
        if isinstance(sample_action, np.ndarray):
            batched_np = np.zeros(
                (self._num_envs, *sample_action.shape),
                dtype=sample_action.dtype,
            )
            for idx, (act, _) in pending.items():
                batched_np[idx] = act
            return batched_np
        return [
            pending[i][0] if i in pending else self._last_actions.get(i, sample_action)
            for i in range(self._num_envs)
        ]

    def close(self) -> None:
        if self._flush_handle is not None:
            self._flush_handle.cancel()
            self._flush_handle = None
        for _, fut in self._pending.values():
            if not fut.done():
                fut.cancel()
        self._pending.clear()

    def _flush(self) -> None:
        self._flush_handle = None
        if not self._pending:
            return
        pending = self._pending
        self._pending = {}
        if all(fut.done() for _, fut in pending.values()):
            return
        sample_action = next(iter(pending.values()))[0]
        try:
            batched_actions = self._build_batch_actions(pending, sample_action)
            self.dispatch_count += 1
            raw = self._vec_env.step(batched_actions)
        except BaseException as exc:
            for _, fut in pending.values():
                if not fut.done():
                    fut.set_exception(exc)
            return

        for lane_id, (_, fut) in pending.items():
            if fut.done():
                continue
            if isinstance(raw, StepResult):
                res = raw
            elif isinstance(raw, tuple) and len(raw) == 5:
                obs, reward, term, trunc, info = raw
                res = StepResult(
                    observation=self.extract_lane_slice(obs, lane_id),
                    reward=float(self.extract_lane_slice(reward, lane_id)),
                    done=bool(self.extract_lane_slice(term, lane_id)),
                    truncated=bool(self.extract_lane_slice(trunc, lane_id)),
                    info=self.extract_lane_slice(info, lane_id)
                    if isinstance(info, (dict, list))
                    else {},
                )
            elif isinstance(raw, tuple) and len(raw) == 4:
                obs, reward, done, info = raw
                res = StepResult(
                    observation=self.extract_lane_slice(obs, lane_id),
                    reward=float(self.extract_lane_slice(reward, lane_id)),
                    done=bool(self.extract_lane_slice(done, lane_id)),
                    info=self.extract_lane_slice(info, lane_id)
                    if isinstance(info, (dict, list))
                    else {},
                )
            else:
                res = StepResult(observation=self.extract_lane_slice(raw, lane_id))
            fut.set_result(res)


class EnvPool:
    """Single user-facing pool for both embodied simulators and agentic sandboxes.

    Supports two calling styles through the same object:

    * Batched lockstep stepping: ``await pool.reset()`` and ``await pool.step(actions)``.
    * Async session leases: ``async with await pool.acquire(task=...) as env:``.

    Operates in embedded local mode when ``endpoint`` and ``cluster`` are unset,
    distributes across ``rlinf.scheduler.Cluster`` when ``cluster`` is passed,
    or attaches to a pre-warmed standalone :class:`EnvServer` over standard HTTP
    with zero-pickle binary frames when ``endpoint`` is provided.
    """

    def __init__(
        self,
        name: str,
        *,
        num_envs: int = 1,
        runtime: str | None = None,
        dir: str | Path = ".rlinf",
        endpoint: str | None = None,
        cluster: Any | None = None,
        placement: Any | None = None,
        scratch_dir: str | Path | None = None,
        env_cfg: dict[str, Any] | None = None,
        warm_size: int = 0,
        envd_binary: str | Path | None = None,
        tuning: TuningSpec | dict[str, Any] | None = None,
        compression: CompressionCodec = "none",
        transport: TransportMode = "auto",
        heartbeat_interval_s: float = 30.0,
        coalesce_window_ms: float = 2.0,
    ) -> None:
        if num_envs <= 0:
            raise ValueError(f"Expected num_envs > 0, got {num_envs}.")
        if warm_size < 0:
            raise ValueError(f"Expected warm_size >= 0, got {warm_size}.")
        if endpoint is not None and cluster is not None:
            raise ValueError("Cannot pass both 'endpoint' and 'cluster' to EnvPool.")

        self.name = name
        self.num_envs = num_envs
        self.runtime_override = runtime
        self.dir = Path(dir)
        self.endpoint = endpoint.rstrip("/") if endpoint else None
        self._cluster = cluster
        self._placement = placement
        self.scratch_dir = Path(scratch_dir) if scratch_dir else None
        self.env_cfg = dict(env_cfg) if env_cfg else {}
        self.warm_size = min(warm_size, num_envs)
        self._envd_binary = self._resolve_envd_binary(envd_binary)
        self._tuning_override: TuningSpec | None = (
            tuning
            if isinstance(tuning, TuningSpec)
            else (TuningSpec.from_dict(tuning) if tuning is not None else None)
        )
        self._launch_plan: LaunchPlan | None = None
        self._codec = BinaryFrameCodec(compression=compression)
        self._transport: TransportMode = transport
        self._heartbeat_interval_s = heartbeat_interval_s
        self._coalesce_window_ms = coalesce_window_ms

        self._client_id = f"client-{uuid.uuid4().hex[:12]}"
        self._http_client: HTTPTransportClient | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._ray_backend: Any | None = None
        self._manifest: EnvManifest | None = None
        self._driver: RuntimeDriver | None = None
        self._vec_env: Any | None = None
        self._vec_batcher: _VectorMicroBatcher | None = None
        self._free_vector_lanes: deque[int] = deque(range(num_envs))
        self._warm_standby: deque[RuntimeInstance] = deque()
        self._task_warm: dict[str, deque[RuntimeInstance]] = {}
        self._queued_prefetch: deque[dict[str, Any]] = deque()
        self._active_sessions: dict[str, EnvSession] = {}
        self._group_sessions: dict[str, set[str]] = {}
        self._batch_sessions: list[EnvSession] = []
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._permit_cond: asyncio.Condition | None = None
        self._available_permits: int = num_envs
        self._start_lock: asyncio.Lock | None = None
        self._warm_lock: asyncio.Lock | None = None
        self._paused_instances: set[int] = set()
        self._remote_extra_clients: dict[str, HTTPTransportClient] = {}
        self._started = False
        self._closing = False
        self._paused = False
        self._warm_hits = 0
        self._cold_misses = 0
        self._fault_count = 0
        self._acquire_wait_ms_ema = 0.0

    def _resolve_envd_binary(self, explicit: str | Path | None) -> Path | None:
        if explicit is not None:
            p = Path(explicit)
            return p if p.is_file() else None
        candidate = self.dir / "runtimes" / "bin" / "rlinf-envd"
        return candidate if candidate.is_file() else None

    @property
    def warm_count(self) -> int:
        """Number of currently pre-warmed standby instances in local mode."""
        return len(self._warm_standby) + sum(len(q) for q in self._task_warm.values())

    @property
    def active_count(self) -> int:
        """Number of currently leased active sessions."""
        return len(self._active_sessions)

    @property
    def launch_plan(self) -> LaunchPlan | None:
        """Resolved 6-subsystem :class:`LaunchPlan` after :meth:`start`."""
        return self._launch_plan

    def pool_stats(self) -> dict[str, Any]:
        """Return runtime pool utilization, warm hit rate, and fault counters."""
        total = self._warm_hits + self._cold_misses
        stats: dict[str, Any] = {
            "name": self.name,
            "num_envs": self.num_envs,
            "warm_size": self.warm_size,
            "warm_count": self.warm_count,
            "task_warm_keys": len(self._task_warm),
            "active_count": self.active_count,
            "warm_hits": self._warm_hits,
            "cold_misses": self._cold_misses,
            "warm_hit_rate": (self._warm_hits / total) if total > 0 else 0.0,
            "fault_count": self._fault_count,
            "acquire_wait_ms_ema": self._acquire_wait_ms_ema,
            "paused": self._paused,
        }
        if self._launch_plan is not None:
            stats["launch_plan"] = self._launch_plan.summary_dict()
        return stats

    async def _heartbeat_loop(self) -> None:
        while self._http_client is not None:
            await asyncio.sleep(self._heartbeat_interval_s)
            if self._http_client is None:
                break
            try:
                await self._http_client.post_json(
                    "/heartbeat", {"client_id": self._client_id}
                )
            except Exception as exc:
                logger.warning(
                    "EnvPool %r heartbeat to %s failed: %s",
                    self.name,
                    self.endpoint,
                    exc,
                )

    def _try_build_legacy_embodied_env(self) -> Any | None:
        """Construct a built-in RLinf embodied simulator via ``get_env_cls()``."""
        if not self.env_cfg:
            return None
        from omegaconf import OmegaConf

        from . import SupportedEnvType, get_env_cls

        try:
            SupportedEnvType(self.name)
        except ValueError:
            return None

        cfg_dict = dict(self.env_cfg)
        cfg_dict.setdefault("env_type", self.name)
        cfg_obj = OmegaConf.create(cfg_dict)
        env_cls = get_env_cls(self.name, cfg_obj)
        return env_cls(
            cfg_obj,
            num_envs=self.num_envs,
            seed_offset=int(self.env_cfg.get("seed_offset", 0)),
            total_num_processes=int(self.env_cfg.get("total_num_processes", 1)),
            worker_info=None,
        )

    async def _reserve_permits(self, n: int, *, wait: bool = True) -> None:
        assert self._permit_cond is not None
        async with self._permit_cond:
            if not wait:
                if self._available_permits < n:
                    raise RuntimeError(
                        f"Cannot reserve {n} slots in EnvPool {self.name!r}: only "
                        f"{self._available_permits} of {self.num_envs} slots are free."
                    )
                self._available_permits -= n
                return
            await self._permit_cond.wait_for(lambda: self._available_permits >= n)
            self._available_permits -= n

    async def _release_permits(self, n: int = 1) -> None:
        if self._permit_cond is None:
            return
        async with self._permit_cond:
            self._available_permits = min(self.num_envs, self._available_permits + n)
            self._permit_cond.notify_all()

    async def start(self) -> None:
        """Initialize the pool backend and pre-warm configured standby slots."""
        if self._started:
            return
        if self._start_lock is None:
            self._start_lock = asyncio.Lock()
        async with self._start_lock:
            if self._started:
                return
            self._closing = False
            self._warm_lock = asyncio.Lock()
            self._permit_cond = asyncio.Condition()
            self._available_permits = self.num_envs

            if self.endpoint is not None:
                self._http_client = HTTPTransportClient(
                    self.endpoint, codec=self._codec, transport=self._transport
                )
                if self._heartbeat_interval_s > 0:
                    self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
                self._started = True
                return

            if self._cluster is not None:
                from .ray_pool import DistributedEnvPoolBackend

                backend = DistributedEnvPoolBackend(
                    env_name=self.name,
                    num_envs=self.num_envs,
                    cluster=self._cluster,
                    placement=self._placement,
                    runtime=self.runtime_override,
                    env_dir=self.dir,
                    scratch_dir=self.scratch_dir,
                    env_cfg=self.env_cfg,
                    warm_size=self.warm_size,
                    envd_binary=self._envd_binary,
                    tuning=(
                        self._tuning_override.to_dict()
                        if self._tuning_override is not None
                        else None
                    ),
                )
                await backend.start()
                self._ray_backend = backend
                self._started = True
                return

            manifest = EnvRegistry.get(self.name, env_dir=self.dir)
            self._manifest = manifest
            if manifest.mode == "vector":
                if manifest.loader is not None:
                    loader = manifest.resolve_loader()
                    self._vec_env = loader(num_envs=self.num_envs, **self.env_cfg)
                    self._started = True
                    return
                envhub_dir = manifest.env_vars.get("RLINF_ENVHUB_DIR")
                if envhub_dir and Path(envhub_dir).is_dir():
                    from .protocols.envhub import EnvHubAdapter

                    loader = EnvHubAdapter(envhub_dir).make_loader()
                    self._vec_env = loader(num_envs=self.num_envs, **self.env_cfg)
                    self._started = True
                    return
                legacy_env = self._try_build_legacy_embodied_env()
                if legacy_env is not None:
                    self._vec_env = legacy_env
                    self._started = True
                    return

            driver_cls = RuntimeRegistry.resolve(
                manifest, override=self.runtime_override
            )
            base_tuning = manifest.tuning or TuningSpec()
            effective_tuning = (
                base_tuning.merge(self._tuning_override)
                if self._tuning_override is not None
                else base_tuning
            )
            host_caps = HostCapabilities.probe(env_dir=self.dir)
            has_kernel: bool | None = (
                True
                if (
                    effective_tuning.boot.kernel
                    or manifest.env_vars.get("RLINF_VM_KERNEL")
                )
                else None
            )
            raw_shm_env = manifest.env_vars.get("RLINF_SHM_SIZE", "").strip().lower()
            default_shm_mb: int | None = None
            if raw_shm_env.endswith("g") and raw_shm_env[:-1].isdigit():
                default_shm_mb = int(raw_shm_env[:-1]) * 1024
            elif raw_shm_env.endswith("m") and raw_shm_env[:-1].isdigit():
                default_shm_mb = int(raw_shm_env[:-1])
            elif raw_shm_env.isdigit():
                default_shm_mb = int(raw_shm_env)
            plan = TuningResolver.resolve(
                resources=manifest.resources,
                tuning=effective_tuning,
                runtime_name=driver_cls.name,
                mode=manifest.mode,
                network_enabled=manifest.network,
                num_envs_per_node=self.num_envs,
                host=host_caps,
                env_dir=self.dir,
                has_envd_binary=self._envd_binary is not None,
                has_snapshot=None,
                has_kernel=has_kernel,
                default_shm_mb=default_shm_mb,
                default_display=manifest.env_vars.get("DISPLAY", ":99"),
                default_resolution=manifest.env_vars.get(
                    "RLINF_DESKTOP_RESOLUTION", "1280x720x24"
                ),
            )
            self._launch_plan = plan
            if plan.decisions:
                decision_lines = "; ".join(d.format_line() for d in plan.decisions)
                logger.info(
                    "EnvPool %r (%s) resolved LaunchPlan (preset=%s): %s",
                    self.name,
                    driver_cls.name,
                    plan.preset,
                    decision_lines,
                )
            self._driver = driver_cls()
            if self.warm_size > 0:
                try:
                    await self._warm_local(self.warm_size)
                except BaseException:
                    await self.close()
                    raise
            self._started = True

    async def _pause_instance_if_pool_paused(self, inst: RuntimeInstance) -> None:
        if not self._paused:
            return
        try:
            await inst.pause()
            self._paused_instances.add(id(inst))
        except NotImplementedError:
            pass

    async def _destroy_instance(self, inst: RuntimeInstance) -> None:
        self._paused_instances.discard(id(inst))
        if self._driver is not None:
            await self._driver.destroy(inst)

    async def _warm_local(self, count: int | None = None) -> int:
        if self._driver is None or self._manifest is None or self._closing:
            return 0
        if self._warm_lock is None:
            self._warm_lock = asyncio.Lock()
        async with self._warm_lock:
            if self._driver is None or self._manifest is None or self._closing:
                return 0
            target = self.num_envs if count is None else min(count, self.num_envs)
            max_standby = max(0, self.num_envs - len(self._active_sessions))
            desired_standby = min(target, max_standby)
            needed = max(0, desired_standby - self.warm_count)
            if needed == 0:
                return self.warm_count

            async def _spawn_one() -> RuntimeInstance:
                assert self._driver is not None and self._manifest is not None
                lease = self._make_lease(lease_id=f"warm-{uuid.uuid4().hex[:10]}")
                return await self._driver.spawn(self._manifest, lease)

            results = await asyncio.gather(
                *(_spawn_one() for _ in range(needed)), return_exceptions=True
            )
            spawned: list[RuntimeInstance] = []
            first_err: BaseException | None = None
            for item in results:
                if isinstance(item, BaseException):
                    if first_err is None:
                        first_err = item
                else:
                    spawned.append(item)
            if first_err is not None or self._closing:
                for inst in spawned:
                    try:
                        await self._destroy_instance(inst)
                    except Exception as exc:
                        logger.warning("Cleanup after warm() failure failed: %s", exc)
                if first_err is not None:
                    raise first_err
                return 0
            for inst in spawned:
                await self._pause_instance_if_pool_paused(inst)
                self._warm_standby.append(inst)
            return self.warm_count

    async def scale_warm(self, target_warm: int) -> int:
        """Dynamically adjust the warm standby watermark up or down."""
        await self.start()
        if self._http_client is not None or self._ray_backend is not None:
            raise NotImplementedError(
                "scale_warm() is currently supported on local EnvPool instances only."
            )
        clamped = max(0, min(int(target_warm), self.num_envs))
        self.warm_size = clamped
        if self._driver is None:
            return self.warm_count
        if self.warm_count < clamped:
            return await self._warm_local(clamped)
        if self._warm_lock is None:
            self._warm_lock = asyncio.Lock()
        async with self._warm_lock:
            while self.warm_count > clamped:
                inst = self._pop_any_standby()
                if inst is None:
                    break
                with contextlib.suppress(Exception):
                    await self._destroy_instance(inst)
            return self.warm_count

    def _pop_any_standby(self) -> RuntimeInstance | None:
        if self._warm_standby:
            return self._warm_standby.popleft()
        for key in list(self._task_warm):
            q = self._task_warm[key]
            if q:
                inst = q.popleft()
                if not q:
                    self._task_warm.pop(key, None)
                return inst
            self._task_warm.pop(key, None)
        return None

    async def warm(self, count: int | None = None) -> int:
        """Pre-warm ``count`` standby instances into the local or cluster pool."""
        await self.start()
        if self._ray_backend is not None:
            return await self._ray_backend.warm(
                self.num_envs if count is None else count
            )
        return await self._warm_local(count)

    async def prefetch(self, tasks: Sequence[dict[str, Any]]) -> None:
        """Hint upcoming DataLoader tasks so the pool pre-warms affinity-keyed slots."""
        await self.start()
        if self._http_client is not None:
            await self._http_client.post_json(
                "/prefetch",
                {"client_id": self._client_id, "tasks": list(tasks)},
            )
            return
        if self._ray_backend is not None:
            await self._ray_backend.prefetch(tasks)
            return
        if self._driver is None or self._manifest is None or self._closing:
            return
        if self._warm_lock is None:
            self._warm_lock = asyncio.Lock()
        async with self._warm_lock:
            if self._driver is None or self._manifest is None or self._closing:
                return
            budget = max(
                0, self.num_envs - self.warm_count - len(self._active_sessions)
            )
            to_spawn: list[tuple[str | None, dict[str, Any]]] = []
            for task in tasks:
                key = self._task_affinity_key(task)
                if len(to_spawn) < budget:
                    to_spawn.append((key, dict(task)))
                else:
                    self._queued_prefetch.append(dict(task))
            if not to_spawn:
                return

            async def _spawn_for_task(
                key: str | None, task: dict[str, Any]
            ) -> tuple[str | None, RuntimeInstance]:
                assert self._driver is not None and self._manifest is not None
                lease = self._make_lease(
                    lease_id=f"pf-{uuid.uuid4().hex[:10]}", task=task
                )
                return key, await self._driver.spawn(self._manifest, lease)

            results = await asyncio.gather(
                *(_spawn_for_task(k, t) for k, t in to_spawn), return_exceptions=True
            )
            for item in results:
                if isinstance(item, BaseException):
                    logger.warning("Prefetch spawn failed: %s", item)
                    continue
                key, inst = item
                if self._closing:
                    with contextlib.suppress(Exception):
                        await self._destroy_instance(inst)
                    continue
                await self._pause_instance_if_pool_paused(inst)
                if key is not None:
                    self._task_warm.setdefault(key, deque()).append(inst)
                else:
                    self._warm_standby.append(inst)

    def _make_lease(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
        base_workdir: Path | None = None,
    ) -> LeaseSpec:
        assert self._manifest is not None
        merged_task = dict(task) if task else {}
        if isinstance(self.env_cfg.get("k8s"), dict):
            base_k8s = dict(self.env_cfg["k8s"])
            if isinstance(merged_task.get("k8s"), dict):
                base_k8s.update(merged_task["k8s"])
            merged_task["k8s"] = base_k8s
        return LeaseSpec(
            lease_id=lease_id,
            task=merged_task,
            resources=self._manifest.resources,
            base_workdir=base_workdir,
            scratch_root=self.scratch_dir,
            env_dir=self.dir,
            envd_binary=self._envd_binary,
            launch_plan=self._launch_plan,
        )

    def _register_group_session(self, sess: EnvSession) -> None:
        if sess.group_id is not None:
            self._group_sessions.setdefault(sess.group_id, set()).add(sess.session_id)

    def _unregister_group_session(self, sess: EnvSession) -> None:
        if sess.group_id is not None:
            members = self._group_sessions.get(sess.group_id)
            if members is not None:
                members.discard(sess.session_id)
                if not members:
                    self._group_sessions.pop(sess.group_id, None)

    async def cancel_group(self, group_id: str) -> int:
        """Cancel and reclaim all active sessions belonging to ``group_id``."""
        if self._http_client is not None:
            resp = await self._http_client.post_json(
                "/cancel_group",
                {"client_id": self._client_id, "group_id": group_id},
            )
            member_ids = list(self._group_sessions.pop(group_id, ()))
            for sid in member_ids:
                sess = self._active_sessions.pop(sid, None)
                if sess is not None:
                    sess._closed = True
                extra_client = self._remote_extra_clients.pop(sid, None)
                if extra_client is not None:
                    with contextlib.suppress(Exception):
                        await extra_client.aclose()
            return int(resp.get("cancelled", 0))
        member_ids = list(self._group_sessions.pop(group_id, ()))
        cancelled = 0
        for sid in member_ids:
            sess = self._active_sessions.get(sid)
            if sess is not None:
                with contextlib.suppress(Exception):
                    await sess.close()
                cancelled += 1
        return cancelled

    def _track_session(self, sess: EnvSession) -> EnvSession:
        """Register ``sess`` in ``_active_sessions`` and untrack on close/fork."""
        self._active_sessions[sess.session_id] = sess
        self._register_group_session(sess)
        orig_close = sess._on_close
        orig_fork = sess._on_fork

        async def _tracked_close(s: EnvSession) -> None:
            self._active_sessions.pop(s.session_id, None)
            self._unregister_group_session(s)
            if orig_close is not None:
                await orig_close(s)

        sess._on_close = _tracked_close
        if orig_fork is not None:

            async def _tracked_fork(s: EnvSession, n: int) -> list[EnvSession]:
                children = await orig_fork(s, n)
                for c in children:
                    if c.group_id is None:
                        c.group_id = s.group_id
                return [self._track_session(c) for c in children]

            sess._on_fork = _tracked_fork
        return sess

    async def acquire(
        self,
        task: dict[str, Any] | None = None,
        *,
        base_workdir: str | Path | None = None,
        group_id: str | None = None,
    ) -> EnvSession:
        """Acquire a single isolated :class:`EnvSession` lease from the pool."""
        await self.start()
        if self._http_client is not None:
            return await self._acquire_remote(task, group_id=group_id)

        if self._ray_backend is not None:
            sess = await self._ray_backend.acquire(task=task)
            sess.group_id = group_id
            return self._track_session(sess)

        if self._vec_env is not None:
            return self._acquire_vector_lane(task, group_id=group_id)

        assert self._driver is not None
        assert self._manifest is not None
        t0 = time.monotonic()
        await self._reserve_permits(1, wait=True)
        wait_ms = (time.monotonic() - t0) * 1000.0
        self._acquire_wait_ms_ema = 0.2 * wait_ms + 0.8 * self._acquire_wait_ms_ema

        inst: RuntimeInstance | None = None
        try:
            if base_workdir is None:
                affinity_key = self._task_affinity_key(task)
                if affinity_key is not None and affinity_key in self._task_warm:
                    q = self._task_warm[affinity_key]
                    if q:
                        inst = q.popleft()
                        if not q:
                            self._task_warm.pop(affinity_key, None)
                if inst is None and self._warm_standby:
                    inst = self._warm_standby.popleft()
            if inst is not None:
                self._warm_hits += 1
                if not self._paused and id(inst) in self._paused_instances:
                    self._paused_instances.discard(id(inst))
                    with contextlib.suppress(NotImplementedError):
                        await inst.resume()
            if inst is None:
                self._cold_misses += 1
                while len(self._active_sessions) + 1 + self.warm_count > self.num_envs:
                    evicted = self._pop_any_standby()
                    if evicted is None:
                        break
                    with contextlib.suppress(Exception):
                        await self._destroy_instance(evicted)
                lease = self._make_lease(
                    lease_id=f"s-{uuid.uuid4().hex[:10]}",
                    task=task,
                    base_workdir=Path(base_workdir) if base_workdir else None,
                )
                inst = await self._driver.spawn(self._manifest, lease)
        except BaseException:
            await self._release_permits(1)
            raise

        session = self._wrap_local_instance(inst, task=task, group_id=group_id)
        self._active_sessions[session.session_id] = session
        self._register_group_session(session)
        return session

    def _schedule_bg(self, coro: Awaitable[Any]) -> None:
        if self._closing:
            return
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)

        def _done_cb(t: asyncio.Task[Any]) -> None:
            self._bg_tasks.discard(t)
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    logger.warning(
                        "EnvPool %r background task failed: %s", self.name, exc
                    )

        task.add_done_callback(_done_cb)

    def _wrap_local_instance(
        self,
        inst: RuntimeInstance,
        *,
        task: dict[str, Any] | None = None,
        group_id: str | None = None,
    ) -> EnvSession:
        assert self._driver is not None

        async def _release(sess: EnvSession) -> None:
            self._active_sessions.pop(sess.session_id, None)
            self._unregister_group_session(sess)
            need_replace = False
            try:
                if sess.faulted:
                    self._fault_count += 1
                    need_replace = self.warm_size > 0
                    await self._destroy_instance(inst)
                    return
                if self._closing:
                    await self._destroy_instance(inst)
                    return
                try:
                    healthy = await inst.health()
                except Exception:
                    healthy = False
                if healthy and self.warm_count < self.warm_size:
                    try:
                        await inst.reset()
                        if not self._closing and self.warm_count < self.warm_size:
                            await self._pause_instance_if_pool_paused(inst)
                            self._warm_standby.append(inst)
                            return
                    except Exception as exc:
                        logger.warning(
                            "Resetting instance %r before recycle failed; destroying: %s",
                            inst.instance_id,
                            exc,
                        )
                elif not healthy:
                    self._fault_count += 1
                    need_replace = self.warm_size > 0
                await self._destroy_instance(inst)
            finally:
                await self._release_permits(1)
                if need_replace and self._started and not self._closing:
                    self._schedule_bg(self._warm_local(self.warm_size))

        async def _fork(sess: EnvSession, n: int) -> list[EnvSession]:
            assert self._driver is not None
            assert self._manifest is not None
            await self._reserve_permits(n, wait=False)
            children: list[EnvSession] = []
            unassigned = n
            try:
                for _ in range(n):
                    lease = self._make_lease(
                        lease_id=f"s-{uuid.uuid4().hex[:10]}",
                        task=sess.task,
                        base_workdir=inst.workdir,
                    )
                    child_inst = await self._driver.spawn(self._manifest, lease)
                    child = self._wrap_local_instance(
                        child_inst, task=sess.task, group_id=sess.group_id
                    )
                    self._active_sessions[child.session_id] = child
                    self._register_group_session(child)
                    children.append(child)
                    unassigned -= 1
            except BaseException:
                if unassigned > 0:
                    await self._release_permits(unassigned)
                for child in children:
                    await child.close()
                raise
            return children

        session_adapter: Any | None = None
        if self._manifest is not None and self._manifest.loader is not None:
            loader = self._manifest.resolve_loader()
            if callable(loader):
                session_adapter = loader(instance=inst, task=dict(task) if task else {})

        reset_handler = None
        step_handler = None
        eval_handler = None
        if session_adapter is not None:
            if callable(getattr(session_adapter, "reset", None)):

                async def _adapter_reset(
                    s: EnvSession, t: dict[str, Any] | None, seed: int | None
                ) -> StepResult:
                    del s
                    res = session_adapter.reset(task=t, seed=seed)
                    return await res if asyncio.iscoroutine(res) else res

                reset_handler = _adapter_reset
            if callable(getattr(session_adapter, "step", None)):

                async def _adapter_step(s: EnvSession, action: Any) -> StepResult:
                    del s
                    res = session_adapter.step(action)
                    return await res if asyncio.iscoroutine(res) else res

                step_handler = _adapter_step
            if callable(getattr(session_adapter, "evaluate", None)):

                async def _adapter_eval(s: EnvSession) -> Any:
                    del s
                    res = session_adapter.evaluate()
                    return await res if asyncio.iscoroutine(res) else res

                eval_handler = _adapter_eval

        sess = EnvSession(
            session_id=inst.instance_id,
            env_name=self.name,
            runtime_name=inst.runtime_name,
            instance=inst,
            on_close=_release,
            on_fork=_fork,
            reset_handler=reset_handler,
            step_handler=step_handler,
            eval_handler=eval_handler,
            group_id=group_id,
        )
        if task:
            sess.task = dict(task)
        return sess

    def _acquire_vector_lane(
        self, task: dict[str, Any] | None, *, group_id: str | None = None
    ) -> EnvSession:
        if not self._free_vector_lanes:
            raise RuntimeError(
                f"All {self.num_envs} vector lanes in EnvPool {self.name!r} are active."
            )
        if self._vec_batcher is None:
            self._vec_batcher = _VectorMicroBatcher(
                self._vec_env,
                num_envs=self.num_envs,
                window_ms=self._coalesce_window_ms,
                active_lane_count_fn=lambda: len(self._active_sessions),
            )
        lane_id = self._free_vector_lanes.popleft()
        sid = f"lane-{lane_id}"

        async def _reset(
            sess: EnvSession, t: dict[str, Any] | None, seed: int | None
        ) -> StepResult:
            del sess, t
            obs = self._vec_env.reset(seed=seed)
            return StepResult(
                observation=_VectorMicroBatcher.extract_lane_slice(obs, lane_id)
            )

        async def _step(sess: EnvSession, action: Any) -> StepResult:
            del sess
            assert self._vec_batcher is not None
            return await self._vec_batcher.submit(lane_id, action)

        async def _close(sess: EnvSession) -> None:
            self._active_sessions.pop(sess.session_id, None)
            self._unregister_group_session(sess)
            self._free_vector_lanes.append(lane_id)

        sess = EnvSession(
            session_id=sid,
            env_name=self.name,
            runtime_name="venv",
            reset_handler=_reset,
            step_handler=_step,
            on_close=_close,
            group_id=group_id,
        )
        if task:
            sess.task = dict(task)
        self._active_sessions[sid] = sess
        self._register_group_session(sess)
        return sess

    async def _acquire_remote(
        self, task: dict[str, Any] | None, *, group_id: str | None = None
    ) -> EnvSession:
        assert self._http_client is not None
        resp = await self._http_client.post_json(
            "/acquire",
            {
                "client_id": self._client_id,
                "name": self.name,
                "task": task or {},
                "group_id": group_id,
            },
        )
        return self._build_remote_session_from_lease(resp, task=task, group_id=group_id)

    def _build_remote_session_from_lease(
        self,
        lease_info: dict[str, Any],
        *,
        task: dict[str, Any] | None = None,
        group_id: str | None = None,
    ) -> EnvSession:
        assert self._http_client is not None
        assert self.endpoint is not None
        lease_id = str(lease_info["lease_id"])
        raw_worker_url = lease_info.get("worker_url")
        worker_url = self.endpoint
        if raw_worker_url:
            candidate = str(raw_worker_url).rstrip("/")
            if urlparse(candidate).hostname not in ("0.0.0.0", "::", "", None):
                worker_url = candidate
        runtime_name = str(lease_info.get("runtime", "remote"))
        client = (
            self._http_client
            if worker_url == self.endpoint
            else HTTPTransportClient(worker_url, codec=self._codec)
        )
        owns_client = client is not self._http_client
        if owns_client:
            self._remote_extra_clients[lease_id] = client

        async def _reset(
            sess: EnvSession, t: dict[str, Any] | None, seed: int | None
        ) -> StepResult:
            del sess
            data = await client.post_frame(
                "/reset",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "task": t,
                    "seed": seed,
                },
            )
            return self._dict_to_step_result(data)

        async def _step(sess: EnvSession, action: Any) -> StepResult:
            del sess
            data = await client.post_frame(
                "/step",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "action": action,
                },
            )
            return self._dict_to_step_result(data)

        async def _exec(
            sess: EnvSession,
            command: str | Sequence[str],
            timeout_s: float,
            cwd: str | None,
            env: dict[str, str] | None,
        ) -> ExecResult:
            del sess
            data = await client.post_json(
                "/exec",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "command": command if isinstance(command, str) else list(command),
                    "timeout_s": timeout_s,
                    "cwd": cwd,
                    "env": env,
                },
                timeout_s=timeout_s + 10.0,
            )
            return ExecResult(
                exit_code=int(data["exit_code"]),
                stdout=str(data["stdout"]),
                stderr=str(data["stderr"]),
                timed_out=bool(data["timed_out"]),
                duration_s=float(data.get("duration_s", 0.0)),
            )

        async def _put_file(sess: EnvSession, rel_path: str, content: bytes) -> None:
            del sess
            await client.post_frame(
                "/put_file",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "rel_path": rel_path,
                    "content": content,
                },
            )

        async def _get_file(sess: EnvSession, rel_path: str) -> bytes:
            del sess
            data = await client.post_frame(
                "/get_file",
                {
                    "client_id": self._client_id,
                    "lease_id": lease_id,
                    "rel_path": rel_path,
                },
            )
            return bytes(data["content"])

        async def _evaluate(sess: EnvSession) -> EvalResult:
            del sess
            data = await client.post_json(
                "/evaluate",
                {"client_id": self._client_id, "lease_id": lease_id},
            )
            return EvalResult(
                score=float(data["score"]),
                passed=bool(data["passed"]),
                details=dict(data.get("details") or {}),
            )

        async def _fork(sess: EnvSession, n: int) -> list[EnvSession]:
            fork_resp = await client.post_json(
                "/fork",
                {"client_id": self._client_id, "lease_id": lease_id, "n": n},
            )
            return [
                self._build_remote_session_from_lease(
                    item, task=sess.task, group_id=sess.group_id
                )
                for item in fork_resp["leases"]
            ]

        async def _close(sess: EnvSession) -> None:
            self._active_sessions.pop(sess.session_id, None)
            self._unregister_group_session(sess)
            self._remote_extra_clients.pop(lease_id, None)
            try:
                if self._http_client is not None:
                    await self._http_client.post_json(
                        "/release",
                        {"client_id": self._client_id, "lease_id": lease_id},
                    )
            finally:
                if owns_client:
                    await client.aclose()

        sess = EnvSession(
            session_id=lease_id,
            env_name=self.name,
            runtime_name=runtime_name,
            reset_handler=_reset,
            step_handler=_step,
            exec_handler=_exec,
            put_file_handler=_put_file,
            get_file_handler=_get_file,
            eval_handler=_evaluate,
            on_fork=_fork,
            on_close=_close,
            remote_endpoint=worker_url,
            group_id=group_id,
        )
        if task:
            sess.task = dict(task)
        self._active_sessions[lease_id] = sess
        self._register_group_session(sess)
        return sess

    async def reset(
        self,
        *,
        seed: int | None = None,
        tasks: Sequence[dict[str, Any]] | None = None,
    ) -> Any:
        """Reset all ``num_envs`` lanes/sessions in batch."""
        await self.start()
        if self._http_client is not None:
            raw = await self._http_client.post_frame(
                "/reset",
                {
                    "client_id": self._client_id,
                    "batch": True,
                    "seed": seed,
                    "tasks": list(tasks) if tasks is not None else None,
                },
            )
            return self._wire_to_batch_result(raw)
        if self._ray_backend is not None:
            return await self._ray_backend.reset(seed=seed, tasks=tasks)
        if self._vec_env is not None:
            return self._vec_env.reset(seed=seed)

        while len(self._batch_sessions) < self.num_envs:
            idx = len(self._batch_sessions)
            task = tasks[idx] if tasks is not None and idx < len(tasks) else None
            self._batch_sessions.append(await self.acquire(task=task))
        return await asyncio.gather(
            *(
                sess.reset(
                    task=tasks[i] if tasks is not None and i < len(tasks) else None,
                    seed=None if seed is None else seed + i,
                )
                for i, sess in enumerate(self._batch_sessions)
            )
        )

    async def step(self, actions: Any) -> Any:
        """Step all ``num_envs`` lanes/sessions in batch.

        Takes the direct zero-copy vector path for embodied sims, sharded
        batching on Ray clusters, and concurrent async dispatch for sandboxes.
        """
        await self.start()
        if self._http_client is not None:
            raw = await self._http_client.post_frame(
                "/step",
                {
                    "client_id": self._client_id,
                    "batch": True,
                    "actions": actions,
                },
            )
            return self._wire_to_batch_result(raw)
        if self._ray_backend is not None:
            return await self._ray_backend.step(actions)
        if self._vec_env is not None:
            return self._vec_env.step(actions)

        if not self._batch_sessions:
            await self.reset()
        if len(actions) != len(self._batch_sessions):
            raise ValueError(
                f"Expected {len(self._batch_sessions)} actions for batch step, "
                f"got {len(actions)}."
            )
        return await asyncio.gather(
            *(sess.step(act) for sess, act in zip(self._batch_sessions, actions))
        )

    async def chunk_step(self, chunk_actions: Any) -> Any:
        """Execute a multi-step action chunk on a vectorized embodied environment."""
        await self.start()
        if self._http_client is not None:
            return await self._http_client.post_frame(
                "/chunk_step",
                {
                    "client_id": self._client_id,
                    "actions": chunk_actions,
                },
            )
        if self._ray_backend is not None:
            return await self._ray_backend.chunk_step(chunk_actions)
        if self._vec_env is not None and callable(
            getattr(self._vec_env, "chunk_step", None)
        ):
            return self._vec_env.chunk_step(chunk_actions)
        raise NotImplementedError(
            f"EnvPool {self.name!r} does not implement chunk_step()."
        )

    async def update_reset_state_ids(self) -> None:
        """Advance reset-state sampling on embodied environments."""
        await self.start()
        if self._http_client is not None:
            await self._http_client.post_json(
                "/update_reset_state_ids", {"client_id": self._client_id}
            )
            return
        if self._ray_backend is not None:
            await self._ray_backend.update_reset_state_ids()
            return
        if self._vec_env is not None and callable(
            getattr(self._vec_env, "update_reset_state_ids", None)
        ):
            self._vec_env.update_reset_state_ids()

    async def set_is_start(self, value: bool) -> None:
        """Set ``is_start`` flag on embodied environments for rollout boundaries."""
        await self.start()
        if self._http_client is not None:
            await self._http_client.post_json(
                "/set_is_start",
                {"client_id": self._client_id, "value": bool(value)},
            )
            return
        if self._ray_backend is not None:
            await self._ray_backend.set_is_start(bool(value))
            return
        if self._vec_env is not None and hasattr(self._vec_env, "is_start"):
            self._vec_env.is_start = bool(value)

    async def pause(self) -> None:
        """Suspend GPU/CPU consumption during actor update phases."""
        if self._paused:
            return
        if self._http_client is not None:
            await self._http_client.post_json(
                "/phase", {"client_id": self._client_id, "phase": "actor_update"}
            )
            self._paused = True
            return
        if self._ray_backend is not None:
            await self._ray_backend.pause()
            self._paused = True
            return
        if self._vec_env is not None and callable(
            getattr(self._vec_env, "offload", None)
        ):
            self._vec_env.offload()
            self._paused = True
            return

        instances = [
            *(s.instance for s in self._active_sessions.values() if s.instance),
            *self._warm_standby,
            *(inst for q in self._task_warm.values() for inst in q),
        ]
        for inst in instances:
            if id(inst) in self._paused_instances:
                continue
            try:
                await inst.pause()
                self._paused_instances.add(id(inst))
            except NotImplementedError:
                pass
        self._paused = True
        # Use idle host CPU/IO during actor update to replenish queued lookahead tasks.
        if self._queued_prefetch and self._driver is not None:
            queued = list(self._queued_prefetch)
            self._queued_prefetch.clear()
            await self.prefetch(queued)

    async def resume(self) -> None:
        """Resume environment execution when entering rollout."""
        if not self._paused:
            return
        if self._http_client is not None:
            await self._http_client.post_json(
                "/phase", {"client_id": self._client_id, "phase": "rollout"}
            )
            self._paused = False
            return
        if self._ray_backend is not None:
            await self._ray_backend.resume()
            self._paused = False
            return
        if self._vec_env is not None and callable(
            getattr(self._vec_env, "onload", None)
        ):
            self._vec_env.onload()
            self._paused = False
            return

        instances = [
            *(s.instance for s in self._active_sessions.values() if s.instance),
            *self._warm_standby,
            *(inst for q in self._task_warm.values() for inst in q),
        ]
        for inst in instances:
            if id(inst) not in self._paused_instances:
                continue
            try:
                await inst.resume()
            except NotImplementedError:
                pass
            finally:
                self._paused_instances.discard(id(inst))
        self._paused_instances.clear()
        self._paused = False

    async def on_phase_change(self, phase: Literal["rollout", "actor_update"]) -> None:
        """Notify the pool of an RL training phase transition."""
        if phase == "actor_update":
            await self.pause()
        elif phase == "rollout":
            await self.resume()
        else:
            raise ValueError(
                f"Expected phase in ('rollout', 'actor_update'), got {phase!r}."
            )

    async def close(self) -> None:
        """Release all active sessions, destroy warm instances, and close clients."""
        self._closing = True
        for bg in list(self._bg_tasks):
            bg.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()

        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._heartbeat_task
            self._heartbeat_task = None

        for sess in list(self._batch_sessions):
            try:
                await sess.close()
            except Exception as exc:
                logger.warning(
                    "Closing batch session %r failed: %s", sess.session_id, exc
                )
        self._batch_sessions.clear()

        for sess in list(self._active_sessions.values()):
            try:
                await sess.close()
            except Exception as exc:
                logger.warning(
                    "Closing active session %r failed: %s", sess.session_id, exc
                )
        self._active_sessions.clear()
        self._group_sessions.clear()

        if self._driver is not None:
            while self._warm_standby:
                inst = self._warm_standby.popleft()
                try:
                    await self._destroy_instance(inst)
                except Exception as exc:
                    logger.warning(
                        "Destroying warm instance %r failed: %s", inst.instance_id, exc
                    )
            for q in self._task_warm.values():
                while q:
                    inst = q.popleft()
                    with contextlib.suppress(Exception):
                        await self._destroy_instance(inst)
            self._task_warm.clear()
        self._paused_instances.clear()
        self._queued_prefetch.clear()
        for extra_client in list(self._remote_extra_clients.values()):
            with contextlib.suppress(Exception):
                await extra_client.aclose()
        self._remote_extra_clients.clear()
        if self._vec_batcher is not None:
            self._vec_batcher.close()
            self._vec_batcher = None

        if self._vec_env is not None:
            close_fn = getattr(self._vec_env, "close", None)
            if callable(close_fn):
                close_fn()
            self._vec_env = None

        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

        if self._ray_backend is not None:
            await self._ray_backend.close()
            self._ray_backend = None

        self._free_vector_lanes = deque(range(self.num_envs))
        self._available_permits = self.num_envs
        self._permit_cond = None
        self._paused = False
        self._started = False

    async def __aenter__(self) -> EnvPool:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()

    def sync(self) -> SyncEnvPool:
        """Return a blocking synchronous view over this :class:`EnvPool`."""
        return SyncEnvPool(self)

    @staticmethod
    def _task_affinity_key(task: dict[str, Any] | None) -> str | None:
        if not task:
            return None
        for field in ("affinity_key", "snapshot_id", "image", "repo"):
            val = task.get(field)
            if val:
                return f"{field}:{val}"
        return None

    @staticmethod
    def _dict_to_step_result(data: Any) -> StepResult:
        if isinstance(data, StepResult):
            return data
        if isinstance(data, dict) and "observation" in data:
            return StepResult(
                observation=data["observation"],
                reward=float(data.get("reward", 0.0)),
                done=bool(data.get("done", False)),
                truncated=bool(data.get("truncated", False)),
                info=dict(data.get("info") or {}),
            )
        return StepResult(observation=data)

    @classmethod
    def _wire_to_batch_result(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("__rlinf_step_result__"):
            return cls._dict_to_step_result(data)
        if isinstance(data, dict):
            return {k: cls._wire_to_batch_result(v) for k, v in data.items()}
        if isinstance(data, list):
            return [cls._wire_to_batch_result(item) for item in data]
        return data


class SyncEnvPool:
    """Synchronous facade over :class:`EnvPool` for sync embodied/eval loops.

    Runs its private asyncio event loop on a dedicated background daemon thread
    so it works safely inside async Ray workers (where the calling thread
    already has a running event loop) and keeps HTTP heartbeats ticking during
    blocking training steps.
    """

    def __init__(self, pool: EnvPool) -> None:
        self._pool = pool
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._is_start = True

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def _runner() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            thread = threading.Thread(
                target=_runner,
                name=f"rlinf-sync-env-{self._pool.name}",
                daemon=True,
            )
            thread.start()
            ready.wait()
            self._loop = loop
            self._thread = thread
        return self._loop

    def _run(self, coro: Awaitable[Any]) -> Any:
        loop = self._ensure_loop()
        return asyncio.run_coroutine_threadsafe(coro, loop).result()

    def start(self) -> None:
        """Initialize the underlying :class:`EnvPool`."""
        self._run(self._pool.start())

    @property
    def is_start(self) -> bool:
        """Current embodied rollout start flag."""
        return self._is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._is_start = bool(value)
        self._run(self._pool.set_is_start(self._is_start))

    def reset(
        self,
        *,
        seed: int | None = None,
        tasks: Sequence[dict[str, Any]] | None = None,
    ) -> Any:
        return self._run(self._pool.reset(seed=seed, tasks=tasks))

    def step(self, actions: Any) -> Any:
        return self._run(self._pool.step(actions))

    def chunk_step(self, chunk_actions: Any) -> Any:
        return self._run(self._pool.chunk_step(chunk_actions))

    def update_reset_state_ids(self) -> None:
        self._run(self._pool.update_reset_state_ids())

    def pause(self) -> None:
        self._run(self._pool.pause())

    def resume(self) -> None:
        self._run(self._pool.resume())

    def offload(self) -> None:
        """Embodied worker alias for :meth:`pause`."""
        self.pause()

    def onload(self) -> None:
        """Embodied worker alias for :meth:`resume`."""
        self.resume()

    def close(self) -> None:
        try:
            if self._loop is not None and not self._loop.is_closed():
                self._run(self._pool.close())
        finally:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(loop.stop)
                if thread is not None and thread.is_alive():
                    thread.join(timeout=5.0)
                loop.close()

    def __enter__(self) -> SyncEnvPool:
        self._run(self._pool.start())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.close()


class MultiEnvPool:
    """Heterogeneous pool coordinating multiple named :class:`EnvPool` instances.

    Enables mixed embodied + agentic training (for example ``code`` in containers
    plus ``gui`` in ``lite_desktop``/``crosvm`` plus ``maniskill`` in venvs)
    under one shared lifecycle, phase-change hook, and HTTP :class:`EnvServer`.
    """

    def __init__(self, pools: dict[str, EnvPool], *, name: str = "multi") -> None:
        if not pools:
            raise ValueError("MultiEnvPool requires at least one named EnvPool.")
        self.name = name
        self._pools: dict[str, EnvPool] = dict(pools)

    @property
    def pools(self) -> dict[str, EnvPool]:
        """Mapping of sub-pool alias to :class:`EnvPool`."""
        return dict(self._pools)

    @property
    def num_envs(self) -> int:
        """Total capacity across all managed sub-pools."""
        return sum(p.num_envs for p in self._pools.values())

    @property
    def warm_count(self) -> int:
        """Total warm standby instances across all managed sub-pools."""
        return sum(p.warm_count for p in self._pools.values())

    @property
    def active_count(self) -> int:
        """Total active leased sessions across all managed sub-pools."""
        return sum(p.active_count for p in self._pools.values())

    def __getitem__(self, alias: str) -> EnvPool:
        return self._pools[alias]

    def resolve_pool(self, alias_or_env_name: str) -> EnvPool:
        """Look up a sub-pool by its alias or underlying environment name."""
        if alias_or_env_name in self._pools:
            return self._pools[alias_or_env_name]
        for pool in self._pools.values():
            if pool.name == alias_or_env_name:
                return pool
        raise KeyError(
            f"Unknown sub-pool {alias_or_env_name!r}; available: {sorted(self._pools)}."
        )

    async def start(self) -> None:
        pools = list(self._pools.values())
        results = await asyncio.gather(
            *(p.start() for p in pools), return_exceptions=True
        )
        first_err = next((r for r in results if isinstance(r, BaseException)), None)
        if first_err is not None:
            await asyncio.gather(*(p.close() for p in pools), return_exceptions=True)
            raise first_err

    async def warm(self, count: int | None = None) -> int:
        counts = await asyncio.gather(*(p.warm(count) for p in self._pools.values()))
        return sum(counts)

    async def prefetch(
        self, tasks: dict[str, Sequence[dict[str, Any]]] | Sequence[dict[str, Any]]
    ) -> None:
        if isinstance(tasks, dict):
            await asyncio.gather(
                *(
                    self.resolve_pool(alias).prefetch(items)
                    for alias, items in tasks.items()
                )
            )
            return
        # Route each task dict by its ``pool`` / ``env`` key when given a flat list.
        grouped: dict[str, list[dict[str, Any]]] = {}
        default_alias = next(iter(self._pools))
        for t in tasks:
            alias = str(t.get("pool") or t.get("env") or default_alias)
            grouped.setdefault(alias, []).append(t)
        await asyncio.gather(
            *(
                self.resolve_pool(alias).prefetch(items)
                for alias, items in grouped.items()
            )
        )

    async def acquire(
        self,
        pool: str | None = None,
        *,
        task: dict[str, Any] | None = None,
        group_id: str | None = None,
    ) -> EnvSession:
        target = (
            self.resolve_pool(pool)
            if pool is not None
            else next(iter(self._pools.values()))
        )
        return await target.acquire(task=task, group_id=group_id)

    async def reset(
        self,
        *,
        seed: int | None = None,
        tasks: dict[str, Sequence[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        keys = list(self._pools)
        results = await asyncio.gather(
            *(
                self._pools[k].reset(
                    seed=seed,
                    tasks=tasks.get(k) if isinstance(tasks, dict) else None,
                )
                for k in keys
            )
        )
        return dict(zip(keys, results))

    async def step(self, actions: dict[str, Any]) -> dict[str, Any]:
        keys = list(actions)
        results = await asyncio.gather(
            *(self.resolve_pool(k).step(actions[k]) for k in keys)
        )
        return dict(zip(keys, results))

    async def pause(self) -> None:
        await asyncio.gather(*(p.pause() for p in self._pools.values()))

    async def resume(self) -> None:
        await asyncio.gather(*(p.resume() for p in self._pools.values()))

    async def on_phase_change(self, phase: Literal["rollout", "actor_update"]) -> None:
        await asyncio.gather(*(p.on_phase_change(phase) for p in self._pools.values()))

    async def cancel_group(self, group_id: str) -> int:
        counts = await asyncio.gather(
            *(p.cancel_group(group_id) for p in self._pools.values())
        )
        return sum(counts)

    def pool_stats(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "num_envs": self.num_envs,
            "warm_count": self.warm_count,
            "active_count": self.active_count,
            "sub_pools": {k: p.pool_stats() for k, p in self._pools.items()},
        }

    async def close(self) -> None:
        await asyncio.gather(
            *(p.close() for p in self._pools.values()), return_exceptions=True
        )

    async def __aenter__(self) -> MultiEnvPool:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()


__all__ = ["EnvPool", "MultiEnvPool", "SyncEnvPool"]

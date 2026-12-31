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

"""Env/sandbox instantiation, warm-pool management, teardown, and fork runtime for :class:`EnvServer`."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import inspect
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

from rlinf.scheduler.connection.http import RPCError

from ..agent_env import ToolArgumentError, ToolSpec
from ..env import ActionContext, Env
from ..manifest import EnvManifest, LazyEnvLoader
from ..process import OffloadMode, ProcessConfig
from ..sandbox import (
    ProcessSandbox,
    Sandbox,
    SandboxCapabilities,
    SandboxMode,
    SandboxSpec,
)
from ..wrappers.spec import WrapperContext, WrapperSpec
from .inspector import _EnvInspector
from .pool import (
    EnvPool,
    _Allocation,
    _EnvOpSnapshot,
    _EnvState,
    _EnvTeardown,
    _HostedEnv,
)

logger = logging.getLogger(__name__)

_ResultT = TypeVar("_ResultT")


def _build_hosted_env_instance(
    factory: Callable[..., Any],
    *,
    batched: bool,
    env_cfg: Any,
    num_envs: int,
    seed_offset: int,
    total_num_processes: int,
    worker_info: Any,
    sandboxes: Mapping[str, Sandbox] | None = None,
    stage_index: int = 0,
    stages_per_worker: int = 1,
    max_clients: int | None = 1,
) -> Any:
    """Construct one raw hosted environment instance (picklable for ``ProcessSandbox``)."""
    with ProcessConfig.stage_context(
        stage_id=stage_index, stages_per_worker=stages_per_worker
    ):
        inst = _EnvInspector.instantiate(
            factory,
            batched=batched,
            env_cfg=env_cfg,
            num_envs=num_envs,
            seed_offset=seed_offset,
            total_num_processes=total_num_processes,
            worker_info=worker_info,
            sandboxes=sandboxes,
        )
    if isinstance(inst, Env) and inst.max_clients != max_clients:
        inst.max_clients = max_clients
    return inst


@dataclass(frozen=True)
class _PreparedRuntime:
    """Prepared env/sandbox runtime returned by :meth:`EnvRuntimeManager.prepare_env_runtime`."""

    env: Any | None
    env_layers: tuple[Any, ...]
    sandboxes: dict[str, Sandbox]
    sandbox_mode: SandboxMode
    sandbox_caps_map: dict[str, SandboxCapabilities]
    created_env: bool
    created_sandbox: bool
    tools: tuple[dict[str, Any], ...] = ()


class EnvRuntimeManager:
    """Single owner for env/sandbox construction, warm pool, teardown, pause, and fork."""

    DEFAULT_WARM_CONCURRENCY: int = 4

    def __init__(
        self,
        *,
        pool: EnvPool,
        manifest: EnvManifest,
        env_factory: Callable[..., Any] | None,
        env_dir: Path,
        env_cfg: Any,
        wrappers: tuple[WrapperSpec, ...],
        worker_info: Any,
        rank: int,
        warm_size: int,
        warm_concurrency: int | None = None,
        sandbox_blueprints: Mapping[str, Sandbox],
        sandbox_caps_map: Mapping[str, SandboxCapabilities],
        explicit_sandbox_override: bool,
        allowed_methods: set[str],
        on_env_committed: Callable[[_HostedEnv, dict[str, Any]], None],
    ) -> None:
        self.pool: EnvPool = pool
        self.manifest: EnvManifest = manifest
        self.env_factory: Callable[..., Any] | None = env_factory
        self.env_dir: Path = env_dir
        self.env_cfg: Any = env_cfg
        self.wrappers: tuple[WrapperSpec, ...] = wrappers
        self.worker_info: Any = worker_info
        self.rank: int = rank
        self.warm_size: int = warm_size
        self._explicit_warm_concurrency: bool = warm_concurrency is not None
        self._warm_concurrency: int = (
            self.DEFAULT_WARM_CONCURRENCY
            if warm_concurrency is None
            else warm_concurrency
        )
        self.sandbox_blueprints: dict[str, Sandbox] = dict(sandbox_blueprints)
        self.sandbox_caps_map: dict[str, SandboxCapabilities] = dict(sandbox_caps_map)
        self.explicit_sandbox_override: bool = explicit_sandbox_override
        self.allowed_methods: set[str] = allowed_methods
        self._on_env_committed = on_env_committed

        self.warm_sandboxes_by_role: dict[str, list[Sandbox]] = {}
        self._warm_inflight_by_role: dict[str, int] = {}
        self._warm_waiters_by_role: dict[str, int] = {}
        self._warm_semaphore: asyncio.Semaphore | None = None
        self._warm_roles: tuple[str, ...] = ()
        self.warm_refill_task: asyncio.Task[int] | None = None
        self._warm_refill_pending: bool = False
        self.pending_teardowns: set[asyncio.Task[None]] = set()
        self.deferred_releases: set[asyncio.Task[None]] = set()
        self.pool.on_entry_freed = self.maybe_schedule_warm_refill_locked

    @property
    def closed(self) -> bool:
        """Whether the owning :class:`EnvPool` has begun shutdown."""
        return self.pool.closed

    @property
    def name(self) -> str:
        """Environment name managed by this runtime."""
        return self.manifest.name

    @property
    def warm_count(self) -> int:
        """Number of complete standby sandbox sets ready for atomic allocation."""
        if not self.warm_sandboxes_by_role:
            return 0
        expected_roles = self._warm_roles or tuple(self.sandbox_blueprints)
        if expected_roles:
            return min(
                len(self.warm_sandboxes_by_role.get(r, ())) for r in expected_roles
            )
        return sum(len(sbs) for sbs in self.warm_sandboxes_by_role.values())

    @property
    def sandbox_requires_task_start(self) -> bool:
        """Return whether any configured sandbox requires per-task start parameters."""
        return any(
            bp.requires_task_start(self.manifest)
            for bp in self.sandbox_blueprints.values()
        )

    def _validate_resolved_ownership(self, factory: Callable[..., Any]) -> None:
        resolved_cls = _EnvInspector.unwrap_factory(factory)
        if not (isinstance(resolved_cls, type) and issubclass(resolved_cls, Env)):
            return
        if _EnvInspector.is_physical(resolved_cls) and self.manifest.max_clients != 1:
            raise ValueError(
                f"Physical environment {self.manifest.name!r} "
                f"({resolved_cls.__name__}) requires exclusive ownership "
                f"(max_clients=1), got max_clients={self.manifest.max_clients!r}."
            )
        if (
            isinstance(self.manifest.loader, LazyEnvLoader)
            and not self.manifest.loader.explicit_max_clients
            and resolved_cls.max_clients != self.manifest.max_clients
        ):
            raise ValueError(
                f"Lazy @register_env({self.manifest.name!r}, lazy=True) omitted "
                f"max_clients (defaulting to {self.manifest.max_clients!r}), "
                f"which disagrees with {resolved_cls.__name__}.max_clients="
                f"{resolved_cls.max_clients!r}; pass "
                f"max_clients={resolved_cls.max_clients!r} to @register_env(...)."
            )

    def resolve_factory(self) -> Callable[..., Any]:
        """Resolve and cache the Python environment class or factory."""
        if self.env_factory is not None:
            self._validate_resolved_ownership(self.env_factory)
            return self.env_factory
        if self.manifest.loader is not None:
            resolved = self.manifest.resolve_env_cls(self.env_cfg)
            self._validate_resolved_ownership(resolved)
            self.env_factory = resolved
            return self.env_factory
        raise ValueError(
            f"Environment {self.manifest.name!r} must declare an Env or VectorEnv loader."
        )

    def sandbox_supports_warm_pool(self) -> bool:
        """Return whether warm standby sandboxes can be pre-started for this environment."""
        if not self.sandbox_blueprints or self.sandbox_requires_task_start:
            return False
        effective_bps, mode, effective_caps = self.resolve_sandboxes_mode(
            self.resolve_factory()
        )
        return (
            mode is SandboxMode.INJECT
            and bool(effective_bps)
            and all(caps.supports_exec for caps in effective_caps.values())
        )

    async def create_sandbox_instance(
        self,
        blueprint: Sandbox,
        *,
        instance_id: str,
        task: dict[str, Any] | None = None,
        base_workdir: Path | None = None,
    ) -> Sandbox:
        """Clone and start one sandbox instance, closing partial state on failure."""
        inst = blueprint.clone()
        spec = SandboxSpec(
            instance_id=instance_id,
            task=dict(task or {}),
            resources=self.manifest.resources,
            base_workdir=base_workdir,
            env_dir=self.env_dir,
        )
        try:
            await inst.start(self.manifest, spec)
        except BaseException:

            async def _close_partial() -> None:
                with contextlib.suppress(Exception):
                    await inst.close()

            close_task: asyncio.Task[None] = asyncio.create_task(_close_partial())
            self.pending_teardowns.add(close_task)
            close_task.add_done_callback(self.pending_teardowns.discard)
            await asyncio.shield(close_task)
            raise
        return inst

    async def _pop_healthy_warm_sandbox(self, role: str) -> Sandbox | None:
        """Pop and return the first healthy standby sandbox for ``role``, closing dead ones."""
        while True:
            async with self.pool.lock:
                role_pool = self.warm_sandboxes_by_role.get(role)
                sb = role_pool.pop() if role_pool else None
            if sb is None:
                return None
            if await sb.health():
                return sb
            with contextlib.suppress(Exception):
                await sb.close()

    async def acquire_sandbox(
        self,
        role: str,
        blueprint: Sandbox,
        *,
        instance_id: str,
        task: dict[str, Any] | None = None,
    ) -> Sandbox:
        """Pop a healthy standby sandbox for ``role`` from the warm pool or create one."""
        reusable = not blueprint.requires_task_start(self.manifest)
        if reusable:
            sb = await self._pop_healthy_warm_sandbox(role)
            if sb is not None:
                return sb
        throttle = self.sandbox_supports_warm_pool() and (
            self.warm_size > 0 or self._explicit_warm_concurrency
        )
        if throttle:
            self._warm_waiters_by_role[role] = (
                self._warm_waiters_by_role.get(role, 0) + 1
            )
            waiting = True
            try:
                async with self._get_warm_semaphore():
                    self._warm_waiters_by_role[role] -= 1
                    waiting = False
                    # Re-check warm pool after acquiring a permit in case background
                    # pre-warming completed while this caller waited in the queue.
                    if reusable:
                        sb = await self._pop_healthy_warm_sandbox(role)
                        if sb is not None:
                            return sb
                    return await self.create_sandbox_instance(
                        blueprint, instance_id=instance_id, task=task
                    )
            finally:
                if waiting:
                    self._warm_waiters_by_role[role] -= 1
        return await self.create_sandbox_instance(
            blueprint, instance_id=instance_id, task=task
        )

    async def acquire_sandboxes(
        self,
        blueprints: Mapping[str, Sandbox],
        *,
        instance_prefix: str,
        task: dict[str, Any] | None = None,
    ) -> dict[str, Sandbox]:
        """Atomically acquire all sandboxes in ``blueprints``, rolling back on partial failure."""
        acquired: dict[str, Sandbox] = {}
        # Phase 1: acquire each role deterministically from its warm pool or fresh startup.
        try:
            for role in sorted(blueprints):
                bp = blueprints[role]
                inst_id = (
                    instance_prefix
                    if len(blueprints) == 1
                    else f"{instance_prefix}-{role}"
                )
                acquired[role] = await self.acquire_sandbox(
                    role,
                    bp,
                    instance_id=inst_id,
                    task=task,
                )
        except BaseException:
            # Phase 2: on any failure or cancellation, close all already-started roles
            # inside a shielded task tracked by pending_teardowns so shutdown drains it.
            if acquired:
                to_close = list(acquired.values())
                acquired.clear()

                async def _rollback_acquired() -> None:
                    for sb in to_close:
                        with contextlib.suppress(Exception):
                            await sb.close()
                    async with self.pool.lock:
                        self.maybe_schedule_warm_refill_locked()

                rb_task: asyncio.Task[None] = asyncio.create_task(_rollback_acquired())
                self.pending_teardowns.add(rb_task)
                rb_task.add_done_callback(self.pending_teardowns.discard)
                await asyncio.shield(rb_task)
            raise
        return acquired

    def _get_warm_semaphore(self) -> asyncio.Semaphore:
        if self._warm_semaphore is None:
            self._warm_semaphore = asyncio.Semaphore(self._warm_concurrency)
        return self._warm_semaphore

    def _max_standby_for_role_locked(
        self,
        role: str,
        target: int,
        *,
        include_waiters: bool = False,
        count_releasing: bool = True,
    ) -> int:
        """Cap standby warm count so occupied + standby sandboxes stay within pool capacity."""
        occupied = sum(
            1
            for entry in self.pool.envs
            if (
                entry.state is not _EnvState.FREE
                if count_releasing
                else entry.state is _EnvState.ALLOCATED
            )
            or role in entry.sandboxes
        )
        headroom = len(self.pool.envs) - occupied
        if include_waiters:
            headroom += self._warm_waiters_by_role.get(role, 0)
        return min(target, max(0, headroom))

    async def fill_warm_pool(self, target: int, *, raise_on_error: bool = True) -> int:
        """Start standby sandboxes up to ``target`` per role with bounded concurrency."""
        if not self.sandbox_supports_warm_pool() or target <= 0:
            return 0
        effective_bps, _, _ = self.resolve_sandboxes_mode(self.resolve_factory())
        sem = self._get_warm_semaphore()

        # Phase 1: reserve exact per-role deficits under pool.lock so overlapping
        # fill/refill calls do not overshoot target or total pool capacity.
        work_items: list[tuple[str, Sandbox]] = []
        async with self.pool.lock:
            if self.closed:
                return 0
            for role in sorted(effective_bps):
                role_pool = self.warm_sandboxes_by_role.setdefault(role, [])
                inflight = self._warm_inflight_by_role.get(role, 0)
                max_standby = self._max_standby_for_role_locked(role, target)
                deficit = max(0, max_standby - len(role_pool) - inflight)
                if deficit > 0:
                    self._warm_inflight_by_role[role] = inflight + deficit
                    bp = effective_bps[role]
                    for _ in range(deficit):
                        work_items.append((role, bp))
        if not work_items:
            return 0

        # Phase 2: start reserved sandboxes concurrently, bounded by _warm_concurrency.
        async def _start_one(role: str, bp: Sandbox) -> int:
            sb: Sandbox | None = None
            released_inflight = False
            try:
                kept = False
                async with sem:
                    # Re-check headroom once a permit is acquired so queued warm
                    # items bail out before booting when a cold burst filled slots.
                    async with self.pool.lock:
                        role_pool = self.warm_sandboxes_by_role.setdefault(role, [])
                        if self.closed or len(
                            role_pool
                        ) >= self._max_standby_for_role_locked(role, target):
                            return 0
                    sb = await self.create_sandbox_instance(
                        bp, instance_id=f"warm-{role}-{uuid.uuid4().hex[:10]}"
                    )
                    # Park the ready sandbox before releasing sem so any queued
                    # acquire_sandbox() waking up next sees and reuses it immediately.
                    async with self.pool.lock:
                        self._warm_inflight_by_role[role] = max(
                            0, self._warm_inflight_by_role.get(role, 1) - 1
                        )
                        released_inflight = True
                        role_pool = self.warm_sandboxes_by_role.setdefault(role, [])
                        max_live_standby = self._max_standby_for_role_locked(
                            role, target, include_waiters=True
                        )
                        if not self.closed and len(role_pool) < max_live_standby:
                            role_pool.append(sb)
                            kept = True
                if kept:
                    sb = None
                    return 1
                return 0
            finally:
                if not released_inflight:
                    self._warm_inflight_by_role[role] = max(
                        0, self._warm_inflight_by_role.get(role, 1) - 1
                    )
                if sb is not None:
                    sb_to_close = sb

                    async def _close_unkept() -> None:
                        with contextlib.suppress(Exception):
                            await sb_to_close.close()

                    close_task = asyncio.create_task(_close_unkept())
                    self.pending_teardowns.add(close_task)
                    close_task.add_done_callback(self.pending_teardowns.discard)
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.shield(close_task)

        results = await asyncio.gather(
            *(_start_one(role, bp) for role, bp in work_items),
            return_exceptions=True,
        )

        # Phase 3: tally successes and propagate or log the first startup error.
        created = 0
        first_error: BaseException | None = None
        for res in results:
            if isinstance(res, BaseException):
                if first_error is None:
                    first_error = res
            else:
                created += res
        if first_error is not None and not self.closed:
            if raise_on_error:
                raise first_error
            logger.warning(
                "EnvServer(%s) background warm-pool boot failed (%d succeeded): %s",
                self.name,
                created,
                first_error,
            )
        return created

    async def _run_warm_refill_loop(self) -> int:
        """Continuously top up standby warm sandboxes in the background until full."""
        total_created = 0
        while not self.closed:
            self._warm_refill_pending = False
            try:
                created = await self.fill_warm_pool(
                    self.warm_size, raise_on_error=False
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "EnvServer(%s) background warm-pool refill failed: %s",
                    self.name,
                    exc,
                )
                break
            total_created += created
            if created == 0 and not self._warm_refill_pending:
                break
        return total_created

    def maybe_schedule_warm_refill_locked(self) -> None:
        """Schedule background warm-pool replenishment when any role has standby headroom."""
        if self.closed or self.warm_size <= 0 or not self.sandbox_supports_warm_pool():
            return
        roles = self._warm_roles or tuple(self.sandbox_blueprints)
        if any(
            len(self.warm_sandboxes_by_role.get(role, ()))
            + self._warm_inflight_by_role.get(role, 0)
            < self._max_standby_for_role_locked(role, self.warm_size)
            for role in roles
        ):
            self.schedule_warm_refill()

    def schedule_warm_refill(self) -> None:
        """Replenish standby warm sandboxes in the background until at target headroom."""
        if self.closed or self.warm_size <= 0 or not self.sandbox_supports_warm_pool():
            return
        if self.warm_refill_task is not None and not self.warm_refill_task.done():
            self._warm_refill_pending = True
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._warm_refill_pending = False
        self.warm_refill_task = loop.create_task(self._run_warm_refill_loop())

    async def stop_warm_refill(self) -> None:
        """Cancel any in-flight warm refill task and wait for its cleanup to settle."""
        self._warm_refill_pending = False
        task = self.warm_refill_task
        self.warm_refill_task = None
        if task is not None:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    @staticmethod
    async def invoke_env_hook(
        entry: _HostedEnv,
        env_obj: Any,
        method_name: str,
        *args: Any,
        out_of_band: bool = False,
        layers: Sequence[Any] | None = None,
        include_local_only: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Invoke a sync or async lifecycle hook on ``env_obj``."""
        fn = _EnvInspector.resolve_method(
            env_obj,
            method_name,
            layers=layers,
            include_local_only=include_local_only,
        )
        if not callable(fn):
            return None
        return await entry.call(fn, *args, out_of_band=out_of_band, **kwargs)

    def spawn_uncommitted_close(
        self,
        entry: _HostedEnv,
        *,
        env_obj: Any | None,
        env_layers: Sequence[Any] = (),
        sandboxes: Sequence[Sandbox] = (),
    ) -> asyncio.Task[None]:
        """Close uncommitted/displaced env and sandboxes in a non-cancellable cleanup task."""
        sbs_to_close = tuple(sandboxes)

        async def _close() -> None:
            if env_obj is not None:
                with contextlib.suppress(Exception):
                    await self.invoke_env_hook(
                        entry, env_obj, "close", layers=env_layers or None
                    )
            for sb in sbs_to_close:
                with contextlib.suppress(Exception):
                    await sb.close()
            if sbs_to_close:
                async with self.pool.lock:
                    self.maybe_schedule_warm_refill_locked()

        task: asyncio.Task[None] = asyncio.create_task(_close())
        entry.register_cleanup_task(task)
        self.pending_teardowns.add(task)
        task.add_done_callback(self.pending_teardowns.discard)
        return task

    async def close_uncommitted_runtime(
        self,
        entry: _HostedEnv,
        *,
        env_obj: Any | None,
        env_layers: Sequence[Any] = (),
        sandboxes: Sequence[Sandbox] = (),
    ) -> None:
        """Await a shielded, entry-tracked close of uncommitted env/sandbox resources."""
        if env_obj is None and not sandboxes:
            return
        task = self.spawn_uncommitted_close(
            entry, env_obj=env_obj, env_layers=env_layers, sandboxes=sandboxes
        )
        await asyncio.shield(task)

    def resolve_sandboxes_mode(
        self, factory: Callable[..., Any]
    ) -> tuple[
        dict[str, Sandbox],
        SandboxMode,
        dict[str, SandboxCapabilities],
    ]:
        """Resolve ``(effective_sandboxes, mode, caps_map)`` from ``factory`` and sandbox caps.

        - :attr:`SandboxMode.INJECT`: ``SandboxedEnv`` and ``AgentEnv`` subclasses
          receive exec/workspace sandbox(es) (``supports_exec=True``).
        - :attr:`SandboxMode.HOST`: plain ``Env`` / ``VectorEnv`` classes run inside a
          hosting sandbox (``supports_env_host=True``).
        - :attr:`SandboxMode.NONE`: runs in-process directly inside ``EnvServer``.
        """
        enable_offload = bool(
            _EnvInspector.cfg_get(self.env_cfg, "enable_offload", False)
        )
        proc_cfg = ProcessConfig.from_cfg(self.env_cfg)
        normalized_bps, mode = _EnvInspector.resolve_sandboxes(
            self.manifest.name,
            factory,
            self.sandbox_blueprints,
            self.sandbox_caps_map,
        )
        normalized_caps: dict[str, SandboxCapabilities] = {}
        for role, bp in normalized_bps.items():
            caps = self.sandbox_caps_map.get(role)
            if caps is None and len(self.sandbox_caps_map) == 1:
                caps = next(iter(self.sandbox_caps_map.values()))
            normalized_caps[role] = caps or type(bp).probe()
        if normalized_bps:
            self._warm_roles = tuple(normalized_bps)
        unwrapped_factory = _EnvInspector.unwrap_factory(factory)
        is_physical = self.manifest.physical or _EnvInspector.is_physical(
            unwrapped_factory
        )
        has_coop_stop = _EnvInspector.has_cooperative_stop(unwrapped_factory)
        sole_role = next(iter(normalized_bps)) if len(normalized_bps) == 1 else None
        sole_sb = normalized_bps[sole_role] if sole_role is not None else None
        if mode is SandboxMode.HOST and isinstance(sole_sb, ProcessSandbox):
            if is_physical:
                raise ValueError(
                    f"Cannot host physical environment {self.manifest.name!r} inside "
                    "ProcessSandbox: busy teardown terminates the child process without "
                    "running close(). Run physical environments in-process instead."
                )
            if has_coop_stop:
                raise ValueError(
                    f"Cannot host environment {self.manifest.name!r} with cooperative "
                    "stop / request_stop() inside ProcessSandbox: subprocess workers "
                    "serialize RPCs on one worker thread and cannot deliver out-of-band "
                    "request_stop() calls."
                )
        if not normalized_bps:
            if (
                not is_physical
                and not has_coop_stop
                and enable_offload
                and _EnvInspector.supports_state_offload(factory)
            ):
                auto_sb = (
                    ProcessSandbox.from_process_config(proc_cfg)
                    if proc_cfg is not None
                    else ProcessSandbox()
                )
                if auto_sb.offload is OffloadMode.NONE:
                    auto_sb = auto_sb.with_offload(OffloadMode.PROCESS_RESPAWN)
                return (
                    {"default": auto_sb},
                    SandboxMode.HOST,
                    {"default": ProcessSandbox.probe()},
                )
            return {}, SandboxMode.NONE, {}

        if (
            mode is SandboxMode.HOST
            and sole_role is not None
            and isinstance(sole_sb, ProcessSandbox)
        ):
            updated_sb = sole_sb
            if proc_cfg is not None and not self.explicit_sandbox_override:
                updated_sb = ProcessSandbox.from_process_config(
                    proc_cfg,
                    isolate_device=updated_sb.isolate_device or proc_cfg.isolate_device,
                )
            if (
                enable_offload
                and updated_sb.offload is OffloadMode.NONE
                and _EnvInspector.supports_state_offload(factory)
            ):
                updated_sb = updated_sb.with_offload(OffloadMode.PROCESS_RESPAWN)
            normalized_bps[sole_role] = updated_sb
            normalized_caps = {sole_role: normalized_caps[sole_role]}
        return normalized_bps, mode, normalized_caps

    async def prepare_env_runtime(
        self,
        entry: _HostedEnv,
        *,
        task: dict[str, Any] | None = None,
        existing_env: Any | None = None,
        existing_env_layers: tuple[Any, ...] = (),
        existing_sandboxes: Mapping[str, Sandbox] | None = None,
        existing_sandbox_mode: SandboxMode = SandboxMode.NONE,
        existing_sandbox_caps_map: Mapping[str, SandboxCapabilities] | None = None,
    ) -> _PreparedRuntime:
        """Construct missing env/sandboxes into local values without mutating ``entry``."""
        if existing_env is not None:
            return _PreparedRuntime(
                env=existing_env,
                env_layers=existing_env_layers or (existing_env,),
                sandboxes=dict(existing_sandboxes or {}),
                sandbox_mode=existing_sandbox_mode,
                sandbox_caps_map=dict(existing_sandbox_caps_map or {}),
                created_env=False,
                created_sandbox=False,
            )

        factory = self.resolve_factory()
        effective_bps, mode, effective_caps = self.resolve_sandboxes_mode(factory)

        sbs: dict[str, Sandbox] = dict(existing_sandboxes or {})
        created_sb = False
        if mode is SandboxMode.INJECT and not sbs:
            sbs = await self.acquire_sandboxes(
                effective_bps,
                instance_prefix=f"env-{entry.env_index}-{uuid.uuid4().hex[:8]}",
                task=task,
            )
            created_sb = True

        raw_env: Any = None
        built_layers: list[Any] = []
        build_fut: asyncio.Future[Any] | None = None
        wrap_fut: asyncio.Future[Any] | None = None
        try:
            raw_build_fn = functools.partial(
                _build_hosted_env_instance,
                factory,
                batched=self.manifest.batched,
                env_cfg=self.env_cfg,
                num_envs=entry.num_envs,
                seed_offset=entry.seed_offset,
                total_num_processes=entry.total_num_processes,
                worker_info=self.worker_info,
                sandboxes=sbs if mode is SandboxMode.INJECT else None,
                stage_index=entry.env_index,
                stages_per_worker=max(1, len(self.pool.envs)),
                max_clients=self.pool.max_clients,
            )
            if mode is SandboxMode.HOST:
                host_role, host_bp = next(iter(effective_bps.items()))
                host_sb = host_bp.clone()
                sbs = {host_role: host_sb}
                created_sb = True
                host_spec = SandboxSpec(
                    instance_id=f"env-{entry.env_index}-{uuid.uuid4().hex[:8]}",
                    task=dict(task or {}),
                    resources=self.manifest.resources,
                    env_dir=self.env_dir,
                )
                build_fut = entry.submit_sync(
                    host_sb.host_env,
                    raw_build_fn,
                    manifest=self.manifest,
                    spec=host_spec,
                    default_num_envs=entry.num_envs,
                    cfg=self.env_cfg,
                    device=entry.device,
                )
            else:
                build_fut = entry.submit_sync(raw_build_fn)

            raw_env = await asyncio.shield(build_fut)
            build_fut = None

            # Server-side wrappers stay outside hosted child processes so
            # stateful wrappers survive offload/respawn cycles.
            wrapped = raw_env
            if self.wrappers:
                wrapper_ctx = WrapperContext(
                    num_envs=entry.num_envs,
                    env_index=entry.env_index,
                    rank=self.rank,
                    seed_offset=entry.seed_offset,
                )
                for spec in self.wrappers:
                    wrap_fut = entry.submit_sync(spec.apply, wrapped, ctx=wrapper_ctx)
                    wrapped = await asyncio.shield(wrap_fut)
                    wrap_fut = None
                    built_layers.append(wrapped)
            env_obj = wrapped
            env_layers = tuple(reversed([raw_env, *built_layers]))
        except BaseException:
            # Close any partially constructed env, wrappers, and sandboxes cleanly
            # (supporting async close() hooks and surviving repeated cancellations).
            def _schedule_late_close(done_fut: asyncio.Future[Any]) -> None:
                if done_fut.cancelled():
                    return
                try:
                    late_obj = done_fut.result()
                except BaseException:
                    return
                if late_obj is None:
                    return
                self.spawn_uncommitted_close(
                    entry, env_obj=late_obj, env_layers=(late_obj,)
                )

            async def _rollback_prepare() -> None:
                nonlocal raw_env
                if build_fut is not None and raw_env is None:
                    try:
                        raw_env = await asyncio.shield(build_fut)
                    except asyncio.CancelledError:
                        if not build_fut.done():
                            build_fut.add_done_callback(_schedule_late_close)
                    except BaseException:
                        pass
                if wrap_fut is not None:
                    try:
                        built_layers.append(await asyncio.shield(wrap_fut))
                    except asyncio.CancelledError:
                        if not wrap_fut.done():
                            wrap_fut.add_done_callback(_schedule_late_close)
                    except BaseException:
                        pass

                layers_to_close = list(reversed(built_layers))
                if raw_env is not None and mode is not SandboxMode.HOST:
                    layers_to_close.append(raw_env)
                for layer in layers_to_close:
                    close_fn = _EnvInspector.resolve_method(
                        layer, "close", layers=(layer,)
                    )
                    if not callable(close_fn):
                        continue
                    try:
                        await self.invoke_env_hook(
                            entry, layer, "close", layers=(layer,)
                        )
                        # Outer gym.Wrapper.close() delegates to inner layers when it succeeds.
                        break
                    except Exception:
                        continue
                if created_sb and sbs:
                    for sb in sbs.values():
                        with contextlib.suppress(Exception):
                            await sb.close()
                    async with self.pool.lock:
                        self.maybe_schedule_warm_refill_locked()

            rb_task = asyncio.create_task(_rollback_prepare())
            entry.register_cleanup_task(rb_task)
            self.pending_teardowns.add(rb_task)
            rb_task.add_done_callback(self.pending_teardowns.discard)
            await asyncio.shield(rb_task)
            raise
        return _PreparedRuntime(
            env=env_obj,
            env_layers=env_layers,
            sandboxes=sbs,
            sandbox_mode=mode,
            sandbox_caps_map=effective_caps,
            created_env=True,
            created_sandbox=created_sb,
        )

    def commit_env_runtime_locked(
        self,
        entry: _HostedEnv,
        *,
        env_obj: Any | None = None,
        env_layers: tuple[Any, ...] = (),
        set_env: bool = False,
        sandboxes: Mapping[str, Sandbox] | None = None,
        sandbox_mode: SandboxMode = SandboxMode.NONE,
        sandbox_caps_map: Mapping[str, SandboxCapabilities] | None = None,
        set_sandbox: bool = False,
        sandbox_task: dict[str, Any] | None = None,
        update_meta: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[Any | None, tuple[Any, ...], list[Sandbox]]:
        """Atomically swap ``entry``'s env/sandboxes under ``pool.lock`` and return displaced objects."""
        displaced_env: Any | None = None
        displaced_layers: tuple[Any, ...] = ()
        displaced_sbs: list[Sandbox] = []
        committed_meta: dict[str, Any] | None = None
        if set_env:
            if entry.env is not None and entry.env is not env_obj:
                displaced_env = entry.env
                displaced_layers = entry.env_layers
            resolved_layers = (
                env_layers
                if env_layers
                else ((env_obj,) if env_obj is not None else ())
            )
            entry.env = env_obj
            entry.env_layers = resolved_layers
            entry.paused = False
            if env_obj is None:
                entry.cached_tools = None
            elif tools is not None:
                entry.cached_tools = tuple(dict(spec) for spec in tools)
            else:
                entry.cached_tools = None
            if env_obj is not None:
                self.allowed_methods.update(
                    _EnvInspector.collect_methods(env_obj, layers=resolved_layers)
                )
                if update_meta:
                    committed_meta = _EnvInspector.extract_static_meta(
                        env_obj,
                        default_num_envs=entry.num_envs,
                        env_cfg=self.env_cfg,
                        factory=self.resolve_factory(),
                        layers=resolved_layers,
                    )
        if set_sandbox:
            new_sbs = dict(sandboxes or {})
            new_ids = {id(sb) for sb in new_sbs.values()}
            for old_sb in entry.sandboxes.values():
                if id(old_sb) not in new_ids:
                    displaced_sbs.append(old_sb)
            entry.sandboxes = new_sbs
            entry.sandbox_mode = sandbox_mode if new_sbs else SandboxMode.NONE
            entry.sandbox_caps_map = dict(sandbox_caps_map or {}) if new_sbs else {}
            entry.sandbox_task = (
                dict(sandbox_task) if (new_sbs and sandbox_task) else None
            )
            entry.paused = False
        if committed_meta is not None:
            self._on_env_committed(entry, committed_meta)
        return displaced_env, displaced_layers, displaced_sbs

    @staticmethod
    def _find_tool_hook_layer(
        env_layers: Sequence[Any], method_name: str
    ) -> tuple[int, Callable[..., Any]] | None:
        """Locate the outermost layer overriding ``method_name`` (or the core ``Env`` / ``ProcessEnv``)."""
        from ..env import Env
        from ..process import ProcessEnv

        default_base_hook = inspect.getattr_static(Env, method_name)
        last_idx = len(env_layers) - 1
        for idx, layer in enumerate(env_layers):
            if isinstance(layer, ProcessEnv):
                fn = _EnvInspector.resolve_method(layer, method_name, layers=(layer,))
                if callable(fn):
                    return idx, fn
                continue
            raw_attr = inspect.getattr_static(layer, method_name, None)
            if raw_attr is not None:
                # Skip inherited default Env.list_tools/call_tool on outer wrapper layers so
                # Env-subclassed wrappers do not shadow the inner env's dynamic tools.
                if idx < last_idx and raw_attr is default_base_hook:
                    continue
                fn = getattr(layer, method_name)
                if callable(fn):
                    return idx, fn
        return None

    @staticmethod
    def tool_layers(env_obj: Any, env_layers: Sequence[Any]) -> tuple[Any, ...]:
        """Return the ordered wrapper chain from outermost wrapper to inner env."""
        if env_obj is None:
            return ()
        return tuple(_EnvInspector.walk_chain(env_obj, layers=env_layers))

    async def resolve_entry_tools(
        self,
        entry: _HostedEnv,
        env_obj: Any,
        env_layers: Sequence[Any],
    ) -> list[dict[str, Any]]:
        """Resolve tool descriptors across wrapper ``@tool``s and the outermost ``list_tools()`` hook.

        Must be called outside ``pool.lock`` because ``list_tools()`` may be
        async or run over ``ProcessEnv`` IPC.
        """
        if env_obj is None:
            return []
        layers = self.tool_layers(env_obj, env_layers)
        found = self._find_tool_hook_layer(layers, "list_tools")
        if found is None:
            return [
                spec.to_mcp_dict() for spec in ToolSpec.collect(env_obj, layers=layers)
            ]
        hook_idx, list_tools_fn = found

        merged: list[dict[str, Any]] = []
        seen_names: set[str] = set()

        # Phase 1: static @tool methods on wrappers above the list_tools() hook take precedence.
        if hook_idx > 0:
            for spec in ToolSpec.collect(env_obj, layers=layers[:hook_idx]):
                seen_names.add(spec.name)
                merged.append(spec.to_mcp_dict())

        # Phase 2: invoke the outermost list_tools() hook (wrapper override or core Env).
        raw_tools = await entry.call(list_tools_fn)
        if raw_tools is None:
            raw_specs: Sequence[Any] = ()
        elif isinstance(raw_tools, Sequence) and not isinstance(
            raw_tools, (str, bytes)
        ):
            raw_specs = raw_tools
        else:
            raise TypeError(
                f"Expected sequence of ToolSpec or tool dicts from "
                f"list_tools(), got {type(raw_tools).__name__}."
            )
        for item in raw_specs:
            if isinstance(item, ToolSpec):
                tool_dict = item.to_mcp_dict()
            elif isinstance(item, Mapping):
                if item.get("type") == "function" and isinstance(
                    item.get("function"), Mapping
                ):
                    tool_dict = ToolSpec.from_openai_dict(item).to_mcp_dict()
                else:
                    tool_dict = ToolSpec.from_mcp_dict(item).to_mcp_dict()
            else:
                raise TypeError(
                    f"Expected ToolSpec or mapping in list_tools(), got "
                    f"{type(item).__name__}."
                )
            if tool_dict["name"] not in seen_names:
                seen_names.add(tool_dict["name"])
                merged.append(tool_dict)

        return merged

    @staticmethod
    async def _call_static_tool(
        entry: _HostedEnv,
        env_obj: Any,
        layers: Sequence[Any],
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        missing_ok: bool,
    ) -> tuple[bool, Any]:
        """Look up and invoke one ``@tool`` method across ``layers``."""
        specs = {spec.name: spec for spec in ToolSpec.collect(env_obj, layers=layers)}
        spec = specs.get(tool_name)
        if spec is None or spec.method_name is None:
            if missing_ok:
                return False, None
            raise ToolArgumentError(
                f"Unknown tool {tool_name!r}; available tools: {sorted(specs)}."
            )
        method = _EnvInspector.resolve_method(env_obj, spec.method_name, layers=layers)
        if not callable(method):
            raise RPCError(404, f"Tool method {spec.method_name!r} not found.")
        spec.validate_arguments(arguments)
        return True, await entry.call(method, **arguments)

    async def call_entry_tool(
        self,
        entry: _HostedEnv,
        env_obj: Any,
        env_layers: Sequence[Any],
        tool_name: str,
        arguments: Mapping[str, Any] | str | None,
    ) -> Any:
        """Dispatch a tool call across outer wrapper ``@tool``s and the outermost ``call_tool()`` hook."""
        norm_args = ToolSpec.normalize_arguments(arguments, tool_name=tool_name)
        layers = self.tool_layers(env_obj, env_layers)
        found = self._find_tool_hook_layer(layers, "call_tool")
        if found is None:
            _, result = await self._call_static_tool(
                entry,
                env_obj,
                layers,
                tool_name,
                norm_args,
                missing_ok=False,
            )
            return result
        hook_idx, call_tool_fn = found

        # Phase 1: static @tool methods on wrappers above the call_tool() hook take precedence.
        if hook_idx > 0:
            matched, result = await self._call_static_tool(
                entry,
                env_obj,
                layers[:hook_idx],
                tool_name,
                norm_args,
                missing_ok=True,
            )
            if matched:
                return result

        # Phase 2: delegate to the outermost call_tool() hook (wrapper override or core Env).
        return await entry.call(call_tool_fn, tool_name, norm_args)

    async def ensure_env_instance(
        self,
        entry: _HostedEnv,
        *,
        task: dict[str, Any] | None = None,
    ) -> None:
        """Create and attach the Python env or sandboxes backing ``entry`` (startup path)."""
        prep = await self.prepare_env_runtime(
            entry,
            task=task,
            existing_env=entry.env,
            existing_env_layers=entry.env_layers,
            existing_sandboxes=entry.sandboxes,
            existing_sandbox_mode=entry.sandbox_mode,
            existing_sandbox_caps_map=entry.sandbox_caps_map,
        )
        try:
            resolved_tools = (
                await self.resolve_entry_tools(entry, prep.env, prep.env_layers)
                if prep.created_env and prep.env is not None
                else None
            )
            self.commit_env_runtime_locked(
                entry,
                env_obj=prep.env,
                env_layers=prep.env_layers,
                set_env=prep.created_env and prep.env is not None,
                sandboxes=prep.sandboxes,
                sandbox_mode=prep.sandbox_mode,
                sandbox_caps_map=prep.sandbox_caps_map,
                set_sandbox=prep.created_sandbox and bool(prep.sandboxes),
                sandbox_task=task,
                tools=resolved_tools,
            )
        except BaseException:
            await self.close_uncommitted_runtime(
                entry,
                env_obj=prep.env if prep.created_env else None,
                env_layers=prep.env_layers if prep.created_env else (),
                sandboxes=(
                    list(prep.sandboxes.values()) if prep.created_sandbox else ()
                ),
            )
            raise

    def schedule_deferred_release(
        self,
        entry: _HostedEnv,
        *,
        env_to_close: Any | None,
        env_layers: tuple[Any, ...],
        sandboxes: Sequence[Sandbox] = (),
    ) -> None:
        """Keep ``entry`` in ``RELEASING`` until a stuck worker thread exits, then close."""
        sbs_to_close = tuple(sandboxes)

        async def _finish_when_idle() -> None:
            try:
                await entry.wait_idle(timeout_s=None)
                if env_to_close is not None:
                    try:
                        await self.invoke_env_hook(
                            entry, env_to_close, "close", layers=env_layers
                        )
                    except Exception as exc:
                        logger.error(
                            "EnvServer(%s) env[%d] deferred close() failed: %s",
                            self.name,
                            entry.env_index,
                            exc,
                            exc_info=True,
                        )
                for sb in sbs_to_close:
                    try:
                        await sb.close()
                    except Exception as exc:
                        logger.error(
                            "EnvServer(%s) env[%d] deferred sandbox close() failed: %s",
                            self.name,
                            entry.env_index,
                            exc,
                            exc_info=True,
                        )
            finally:
                async with self.pool.lock:
                    if entry.state is _EnvState.RELEASING and not entry.is_busy:
                        self.pool.mark_entry_free_locked(entry)

        task: asyncio.Task[None] = asyncio.create_task(_finish_when_idle())
        self.deferred_releases.add(task)
        task.add_done_callback(self.deferred_releases.discard)

    async def run_env_teardown(
        self,
        td: _EnvTeardown,
        *,
        collect_errors: list[BaseException] | None = None,
        wait_for_physical_drain: bool = False,
    ) -> None:
        """Actively cancel/drain detached env work, close or recycle resources, then mark ``FREE``."""

        def _record_close_error(exc: BaseException) -> None:
            if collect_errors is not None:
                collect_errors.append(exc)
            else:
                logger.error(
                    "EnvServer(%s) env[%d] close() failed during teardown: %s",
                    self.name,
                    td.entry.env_index,
                    exc,
                    exc_info=exc,
                )

        keep_releasing_until_idle = False
        try:
            # Phase 1: actively cancel async tasks, kill running sandbox commands, and
            # interrupt blocking env work (ProcessEnv child kill or cooperative request_stop).
            for task in td.tasks_to_cancel:
                if not task.done():
                    task.cancel()
            if td.sandboxes and td.entry.is_busy:
                for sb in td.sandboxes.values():
                    with contextlib.suppress(Exception):
                        await sb.terminate_active_execs()

            env_to_close = td.env_to_close
            env_layers = td.env_layers
            proc_env = (
                _EnvInspector.find_process_env(env_to_close, layers=env_layers)
                if env_to_close is not None
                else None
            )
            proc_env_closed = False
            if env_to_close is not None and td.entry.is_busy:
                if proc_env is not None:
                    try:
                        await self.invoke_env_hook(
                            td.entry, proc_env, "close", out_of_band=True
                        )
                    except BaseException as exc:
                        _record_close_error(exc)
                    proc_env_closed = True
                else:
                    stop_fn = _EnvInspector.resolve_method(
                        env_to_close, "request_stop", layers=env_layers
                    )
                    if callable(stop_fn):
                        with contextlib.suppress(Exception):
                            await td.entry.call(stop_fn, out_of_band=True)

            # Phase 2: wait for active tasks and OS worker threads to truly exit.
            # Explicit /close_env on physical hardware waits for the active op to finish
            # so close() runs synchronously and surfaces parking failures to the caller.
            is_physical = self.manifest.physical or (
                env_to_close is not None
                and _EnvInspector.is_physical(env_to_close, layers=env_layers)
            )
            drain_timeout = None if (wait_for_physical_drain and is_physical) else 5.0
            drained = await td.entry.wait_idle(timeout_s=drain_timeout)
            if not drained:
                logger.warning(
                    "EnvServer(%s) env[%d] did not drain within 5.0s; retiring instance.",
                    self.name,
                    td.entry.env_index,
                )

            # Retire a warm env that failed to drain instead of returning a dirty instance.
            retired_host_sbs: list[Sandbox] = []
            if not drained and env_to_close is None:
                async with self.pool.lock:
                    if td.entry.env is not None:
                        env_to_close = td.entry.env
                        env_layers = td.entry.env_layers
                        td.entry.env = None
                        td.entry.env_layers = ()
                        td.entry.cached_tools = None
                        td.entry.paused = False
                        if (
                            td.entry.sandboxes
                            and td.entry.sandbox_mode is SandboxMode.HOST
                        ):
                            retired_host_sbs = list(td.entry.sandboxes.values())
                            td.entry.sandboxes.clear()
                            td.entry.sandbox_mode = SandboxMode.NONE
                            td.entry.sandbox_caps_map.clear()
                if env_to_close is not None:
                    proc_env = _EnvInspector.find_process_env(
                        env_to_close, layers=env_layers
                    )
                    if proc_env is not None:
                        try:
                            await self.invoke_env_hook(
                                td.entry, proc_env, "close", out_of_band=True
                            )
                        except BaseException as exc:
                            _record_close_error(exc)
                        proc_env_closed = True
                        drained = await td.entry.wait_idle(timeout_s=2.0)

            # Keep offloaded ProcessEnv instances offloaded on release by discarding
            # buffered snapshot state instead of invoking on_release() and respawning.
            offloaded_proc = td.offloaded_proc_to_clear
            if (
                drained
                and env_to_close is None
                and offloaded_proc is None
                and td.env_to_release is not None
            ):
                rel_proc = _EnvInspector.find_process_env(
                    td.env_to_release, layers=env_layers
                )
                if rel_proc is not None and rel_proc.is_offloaded:
                    offloaded_proc = rel_proc
            if drained and env_to_close is None and offloaded_proc is not None:
                with contextlib.suppress(Exception):
                    await self.invoke_env_hook(
                        td.entry,
                        offloaded_proc,
                        "offload",
                        keep_state=False,
                        out_of_band=True,
                    )
            elif drained and env_to_close is None and td.env_to_release is not None:
                # Run warm-instance episode cleanup once active calls have drained.
                release_failed = False
                try:
                    await self.invoke_env_hook(
                        td.entry,
                        td.env_to_release,
                        "on_release",
                        layers=env_layers,
                        include_local_only=True,
                    )
                except Exception as exc:
                    release_failed = True
                    logger.warning(
                        "EnvServer(%s) env[%d] on_release() failed; retiring instance: %r",
                        self.name,
                        td.entry.env_index,
                        exc,
                    )
                if release_failed or _EnvInspector.is_unhealthy_process_env(
                    td.env_to_release, layers=env_layers
                ):
                    async with self.pool.lock:
                        if td.entry.env is td.env_to_release:
                            env_to_close = td.entry.env
                            env_layers = td.entry.env_layers
                            td.entry.env = None
                            td.entry.env_layers = ()
                            td.entry.cached_tools = None
                            td.entry.paused = False
                            if (
                                td.entry.sandboxes
                                and td.entry.sandbox_mode is SandboxMode.HOST
                            ):
                                retired_host_sbs = list(td.entry.sandboxes.values())
                                td.entry.sandboxes.clear()
                                td.entry.sandbox_mode = SandboxMode.NONE
                                td.entry.sandbox_caps_map.clear()
                    if env_to_close is not None:
                        proc_env = _EnvInspector.find_process_env(
                            env_to_close, layers=env_layers
                        )
                else:
                    # Refresh cached_tools after on_release() so warm instances never
                    # advertise stale dynamic tools from the previous episode.
                    try:
                        refreshed_tools = await self.resolve_entry_tools(
                            td.entry, td.env_to_release, env_layers
                        )
                    except Exception:
                        refreshed_tools = None
                    async with self.pool.lock:
                        if td.entry.env is td.env_to_release:
                            td.entry.cached_tools = (
                                tuple(refreshed_tools)
                                if refreshed_tools is not None
                                else None
                            )

            # Phase 3: close retired/detached env and recycle or destroy sandbox.
            deferred_env: Any | None = None
            if env_to_close is not None:
                if proc_env is not None and env_to_close is proc_env:
                    if not proc_env_closed:
                        try:
                            await self.invoke_env_hook(
                                td.entry, proc_env, "close", out_of_band=True
                            )
                        except BaseException as exc:
                            _record_close_error(exc)
                elif drained:
                    try:
                        await self.invoke_env_hook(
                            td.entry, env_to_close, "close", layers=env_layers
                        )
                    except BaseException as exc:
                        _record_close_error(exc)
                else:
                    # OS worker thread is still running an uninterruptible call; keep
                    # RELEASING and close detached env/sandboxes once the thread exits.
                    deferred_env = env_to_close

            can_recycle = td.can_recycle and not self.sandbox_requires_task_start
            if not drained:
                keep_releasing_until_idle = True
                deferred_sbs = (*retired_host_sbs, *td.sandboxes.values())
                self.schedule_deferred_release(
                    td.entry,
                    env_to_close=deferred_env,
                    env_layers=env_layers if deferred_env is not None else (),
                    sandboxes=deferred_sbs,
                )
                retired_host_sbs.clear()
                return

            for host_sb in retired_host_sbs:
                with contextlib.suppress(Exception):
                    await host_sb.close()

            for role, sb in td.sandboxes.items():
                recycled = False
                if can_recycle and sb.is_recyclable() and not self.closed:
                    async with self.pool.lock:
                        role_pool = self.warm_sandboxes_by_role.get(role)
                        max_standby = self._max_standby_for_role_locked(
                            role, self.warm_size, count_releasing=False
                        )
                        has_room = (
                            len(role_pool) if role_pool is not None else 0
                        ) < max_standby
                    if has_room and await sb.health():
                        try:
                            await sb.reset()
                            async with self.pool.lock:
                                role_pool = self.warm_sandboxes_by_role.setdefault(
                                    role, []
                                )
                                max_standby = self._max_standby_for_role_locked(
                                    role, self.warm_size, count_releasing=False
                                )
                                if not self.closed and len(role_pool) < max_standby:
                                    role_pool.append(sb)
                                    recycled = True
                        except Exception:
                            recycled = False
                if not recycled:
                    try:
                        await sb.close()
                    except BaseException as exc:
                        _record_close_error(exc)
        finally:
            if not keep_releasing_until_idle:
                async with self.pool.lock:
                    if td.entry.state is _EnvState.RELEASING:
                        self.pool.mark_entry_free_locked(td.entry)

    def spawn_teardown_task(
        self,
        td: _EnvTeardown,
        *,
        collect_errors: list[BaseException] | None = None,
        wait_for_physical_drain: bool = False,
    ) -> asyncio.Task[None]:
        """Run :meth:`run_env_teardown` in a tracked task shielded from caller cancellation."""
        task: asyncio.Task[None] = asyncio.create_task(
            self.run_env_teardown(
                td,
                collect_errors=collect_errors,
                wait_for_physical_drain=wait_for_physical_drain,
            )
        )
        self.pending_teardowns.add(task)
        task.add_done_callback(self.pending_teardowns.discard)
        return task

    async def finalize_detached_envs(
        self,
        work: list[_EnvTeardown],
        *,
        collect_errors: list[BaseException] | None = None,
    ) -> None:
        """Complete async teardown for all detached envs concurrently outside ``pool.lock``."""
        if not work:
            return
        tasks = [
            self.spawn_teardown_task(td, collect_errors=collect_errors) for td in work
        ]
        await asyncio.gather(*(asyncio.shield(t) for t in tasks))

    async def run_env_op(
        self,
        client_id: str,
        env_index: int | None,
        fn: Callable[[_EnvOpSnapshot], Awaitable[_ResultT]],
    ) -> _ResultT:
        """Validate existing allocation, serialize exclusive ops on ``op_lock``, and run tracked."""
        async with self.pool.lock:
            alloc, entry = self.pool.resolve_allocated_env_locked(client_id, env_index)

        lock_ctx = entry.op_lock if self.pool.is_exclusive else contextlib.nullcontext()
        async with lock_ctx:
            async with self.pool.lock:
                if not self.pool.is_allocation_live_locked(alloc, entry):
                    raise RPCError(
                        409,
                        f"Allocation for client {client_id!r} was cancelled or expired "
                        "before operation started.",
                    )
                alloc.last_heartbeat = time.monotonic()
                snap = _EnvOpSnapshot(
                    entry=entry,
                    allocation=alloc,
                    env=entry.env,
                    env_layers=entry.env_layers,
                    sandboxes=dict(entry.sandboxes),
                    sandbox_mode=entry.sandbox_mode,
                    exec_sandboxes=entry.exec_sandboxes,
                )
            return await self.pool.await_tracked_op(
                entry, fn(snap), client_id=client_id
            )

    async def call_env_reset(
        self,
        entry: _HostedEnv,
        *,
        seed: Any,
        options: Any,
        env_ids: Any,
        is_start: bool | None,
        extra_kwargs: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        """Invoke ``reset()`` on ``entry`` with filtered kwargs and ``is_start`` propagation."""
        async with self.pool.lock:
            env_obj = entry.env
            env_layers = entry.env_layers
        if env_obj is not None:
            reset_fn = env_obj.reset
            call_kw = _EnvInspector.filter_reset_kwargs(
                reset_fn,
                seed=seed,
                options=options,
                env_ids=env_ids,
                extra_kwargs=extra_kwargs,
                layers=env_layers,
            )

            def _apply_is_start() -> None:
                if is_start is None:
                    return
                chain = list(_EnvInspector.walk_chain(env_obj, layers=env_layers))
                chain[-1].is_start = bool(is_start)

            if inspect.iscoroutinefunction(reset_fn):
                _apply_is_start()
                res = await entry.call(reset_fn, **call_kw)
            else:

                def _do_reset() -> Any:
                    _apply_is_start()
                    return reset_fn(**call_kw)

                res = await entry.call(_do_reset)
            if self.pool.is_exclusive:
                entry.step_count = 0
                entry.paused = False
                entry.last_options = (
                    dict(options) if isinstance(options, Mapping) else None
                )
            if isinstance(res, tuple) and len(res) == 2:
                return res[0], res[1]
            return res, {}

        raise RPCError(
            400,
            f"Environment index {entry.env_index} is not initialized; call reset() first.",
        )

    async def call_env_step(
        self,
        entry: _HostedEnv,
        env_obj: Any,
        action: Any,
    ) -> Any:
        """Invoke ``step(action)`` on ``entry`` and update step counters."""
        if env_obj is None:
            raise RPCError(
                400,
                f"Environment index {entry.env_index} is not initialized; call reset() first.",
            )
        res = await entry.call(env_obj.step, action)
        if self.pool.is_exclusive:
            entry.step_count += 1
            entry.paused = False
        return res

    def effective_env_cfg(
        self, env_obj: Any, *, layers: Sequence[Any] | None = None
    ) -> Any:
        """Resolve the effective environment config from server config or the env chain."""
        if self.env_cfg is not None:
            return self.env_cfg
        for target in _EnvInspector.walk_chain(env_obj, layers=layers):
            found, cfg_val = _EnvInspector.own_attr(target, "cfg")
            if found and cfg_val is not None:
                return cfg_val
        return None

    async def prepare_entry_actions(
        self,
        entry: _HostedEnv,
        env_obj: Any,
        env_layers: Sequence[Any],
        raw_actions: Any,
        raw_context: Mapping[str, Any] | ActionContext,
    ) -> Any:
        """Adapt policy chunk actions using the hosted environment's ``prepare_actions``."""
        if env_obj is None:
            raise RPCError(
                400,
                f"Environment index {entry.env_index} has no Python env instance.",
            )
        ctx = (
            raw_context
            if isinstance(raw_context, ActionContext)
            else ActionContext.from_dict(
                raw_context,
                env_cfg=self.effective_env_cfg(env_obj, layers=env_layers),
            )
        )
        if ctx.env_cfg is None:
            effective_cfg = self.effective_env_cfg(env_obj, layers=env_layers)
            if effective_cfg is not None:
                ctx = replace(ctx, env_cfg=effective_cfg)
        prepare_fn = _EnvInspector.resolve_method(
            env_obj, "prepare_actions", layers=env_layers
        )
        if callable(prepare_fn):
            return await entry.call(prepare_fn, raw_actions, ctx)
        return ActionContext.to_numpy(raw_actions)

    async def execute_reset(
        self,
        *,
        client_id: str,
        env_index: int | None,
        group_id: Any,
        seed: Any,
        options: Any,
        env_ids: Any,
        is_start: bool | None,
        extra_kwargs: dict[str, Any],
        get_spec_meta: Callable[[], Any],
        build_runtime_payload: Callable[[_HostedEnv, str], dict[str, Any]]
        | None = None,
    ) -> tuple[_HostedEnv, Any, dict[str, Any], dict[str, Any]]:
        """Validate ownership, ensure/replace runtime, and run ``reset()`` without mutating allocation."""
        task_dict = dict(options) if isinstance(options, Mapping) else None
        async with self.pool.lock:
            gid_str = self.pool.check_cancelled_group_locked(group_id, op_name="/reset")
            alloc, entry = self.pool.resolve_allocated_env_locked(client_id, env_index)
            if gid_str is not None:
                alloc.group_id = gid_str

        if self.pool.is_shared:

            async def _do_shared_reset() -> tuple[Any, dict[str, Any], dict[str, Any]]:
                obs, info = await self.call_env_reset(
                    entry,
                    seed=seed,
                    options=options,
                    env_ids=env_ids,
                    is_start=is_start,
                    extra_kwargs=extra_kwargs,
                )
                async with self.pool.lock:
                    if not self.pool.is_allocation_live_locked(alloc, entry):
                        raise RPCError(
                            410,
                            f"Allocation for client {client_id!r} was cancelled or expired during reset.",
                        )
                    alloc.last_heartbeat = time.monotonic()
                    runtime_info = (
                        build_runtime_payload(entry, client_id)
                        if build_runtime_payload is not None
                        else {}
                    )
                return obs, info, runtime_info

            obs, info, runtime_info = await self.pool.await_tracked_op(
                entry,
                _do_shared_reset(),
                client_id=client_id,
                cancelled_status=410,
            )
            return entry, obs, info, runtime_info

        req_task = task_dict or {}

        async def _do_reset() -> tuple[Any, dict[str, Any], dict[str, Any]]:
            async with self.pool.lock:
                if not self.pool.is_allocation_live_locked(alloc, entry):
                    raise RPCError(
                        410,
                        f"Allocation for client {client_id!r} was cancelled or expired during reset.",
                    )
                existing_env = entry.env
                existing_env_layers = entry.env_layers
                existing_sbs = dict(entry.sandboxes)
                existing_sb_mode = entry.sandbox_mode
                existing_sb_caps_map = dict(entry.sandbox_caps_map)
                existing_sb_task = entry.sandbox_task

            existing_proc_env = (
                _EnvInspector.find_process_env(existing_env, layers=existing_env_layers)
                if existing_env is not None
                else None
            )
            sb_unhealthy = False
            for sb in existing_sbs.values():
                try:
                    if not await sb.health():
                        sb_unhealthy = True
                        break
                except Exception:
                    sb_unhealthy = True
                    break
            replace_runtime = (
                existing_proc_env is not None and not existing_proc_env.is_healthy
            ) or (
                bool(existing_sbs)
                and (
                    sb_unhealthy
                    or (
                        self.sandbox_requires_task_start
                        and (existing_sb_task or {}) != req_task
                    )
                    or (
                        existing_sb_mode is SandboxMode.INJECT
                        and any(not sb.is_recyclable() for sb in existing_sbs.values())
                    )
                )
            )
            prep = await self.prepare_env_runtime(
                entry,
                task=task_dict,
                existing_env=None if replace_runtime else existing_env,
                existing_env_layers=() if replace_runtime else existing_env_layers,
                existing_sandboxes=None if replace_runtime else existing_sbs,
                existing_sandbox_mode=(
                    SandboxMode.NONE if replace_runtime else existing_sb_mode
                ),
                existing_sandbox_caps_map=(
                    None if replace_runtime else existing_sb_caps_map
                ),
            )
            if prep.created_env or prep.created_sandbox:
                displaced_env: Any | None = None
                displaced_layers: tuple[Any, ...] = ()
                displaced_sbs: list[Sandbox] = []
                async with self.pool.lock:
                    still_valid = self.pool.is_allocation_live_locked(alloc, entry)
                    if still_valid:
                        (
                            displaced_env,
                            displaced_layers,
                            displaced_sbs,
                        ) = self.commit_env_runtime_locked(
                            entry,
                            env_obj=prep.env,
                            env_layers=prep.env_layers,
                            set_env=prep.created_env and prep.env is not None,
                            sandboxes=prep.sandboxes,
                            sandbox_mode=prep.sandbox_mode,
                            sandbox_caps_map=prep.sandbox_caps_map,
                            set_sandbox=(prep.created_sandbox and bool(prep.sandboxes)),
                            sandbox_task=task_dict,
                        )
                if displaced_env is not None or displaced_sbs:
                    await self.close_uncommitted_runtime(
                        entry,
                        env_obj=displaced_env,
                        env_layers=displaced_layers,
                        sandboxes=displaced_sbs,
                    )
                if not still_valid:
                    await self.close_uncommitted_runtime(
                        entry,
                        env_obj=prep.env if prep.created_env else None,
                        env_layers=prep.env_layers if prep.created_env else (),
                        sandboxes=(
                            list(prep.sandboxes.values())
                            if prep.created_sandbox
                            else ()
                        ),
                    )
                    raise RPCError(
                        410,
                        f"Allocation for client {client_id!r} was cancelled or expired during reset.",
                    )

            reset_options = options
            spec_meta = get_spec_meta()
            if (
                isinstance(spec_meta, Mapping)
                and spec_meta.get("group_pinned")
                and group_id is not None
                and (
                    reset_options is None
                    or (
                        isinstance(reset_options, Mapping)
                        and reset_options.get("group_id") is None
                    )
                )
            ):
                reset_options = {
                    **dict(reset_options or {}),
                    "group_id": str(group_id),
                }

            obs, info = await self.call_env_reset(
                entry,
                seed=seed,
                options=reset_options,
                env_ids=env_ids,
                is_start=is_start,
                extra_kwargs=extra_kwargs,
            )

            # Refresh dynamic tool metadata after reset() outside pool.lock so
            # environments that compose tools during reset advertise mcp_url/tools.
            async with self.pool.lock:
                reset_env = entry.env
                reset_layers = entry.env_layers
            resolved_tools = (
                await self.resolve_entry_tools(entry, reset_env, reset_layers)
                if reset_env is not None
                else []
            )

            async with self.pool.lock:
                if not self.pool.is_allocation_live_locked(alloc, entry):
                    raise RPCError(
                        410,
                        f"Allocation for client {client_id!r} was cancelled or expired during reset.",
                    )
                if entry.env is reset_env:
                    entry.cached_tools = tuple(resolved_tools)
                alloc.last_heartbeat = time.monotonic()
                runtime_info = (
                    build_runtime_payload(entry, client_id)
                    if build_runtime_payload is not None
                    else {}
                )
            return obs, info, runtime_info

        async with entry.op_lock:
            obs, info, runtime_info = await self.pool.await_tracked_op(
                entry,
                _do_reset(),
                client_id=client_id,
                cancelled_status=410,
            )

        return entry, obs, info, runtime_info

    async def execute_fork(
        self,
        *,
        client_id: str,
        env_index: int | None,
        target_client_ids: Sequence[str],
    ) -> dict[str, Any]:
        """Snapshot ``client_id`` and hydrate pre-allocated ``target_client_ids``."""
        if not target_client_ids:
            raise RPCError(
                400, "Expected non-empty 'target_client_ids' in /fork request."
            )
        normalized_targets = [str(cid) for cid in target_client_ids]
        if any(not cid for cid in normalized_targets) or len(
            set(normalized_targets)
        ) != len(normalized_targets):
            raise RPCError(
                400,
                f"Expected unique non-empty target_client_ids, got {list(target_client_ids)!r}.",
            )
        if client_id in normalized_targets:
            raise RPCError(
                400,
                f"Source client {client_id!r} cannot appear in target_client_ids.",
            )

        # Resolve source and pre-allocated target ownership under pool.lock before
        # acquiring per-env op_locks in ascending env_index order.
        async with self.pool.lock:
            if self.closed:
                raise RPCError(503, f"EnvServer({self.name}) is closing.")
            parent_alloc, parent_entry = self.pool.resolve_allocated_env_locked(
                client_id, env_index
            )
            target_specs: list[tuple[str, _Allocation, _HostedEnv]] = []
            seen_indices: set[int] = {parent_entry.env_index}
            for b_cid in normalized_targets:
                b_alloc = self.pool.allocations.get(b_cid)
                if b_alloc is None:
                    raise RPCError(
                        404,
                        f"Target client {b_cid!r} has no active allocation; "
                        "call allocate() first.",
                    )
                b_entry = self.pool.envs[b_alloc.env_index]
                if b_entry.env_index in seen_indices:
                    raise RPCError(
                        400,
                        f"Duplicate target environment index {b_entry.env_index} in /fork.",
                    )
                if b_entry.num_envs != parent_entry.num_envs:
                    raise RPCError(
                        409,
                        f"Target client {b_cid!r} env[{b_entry.env_index}] has "
                        f"num_envs={b_entry.num_envs}, expected {parent_entry.num_envs}.",
                    )
                seen_indices.add(b_entry.env_index)
                target_specs.append((b_cid, b_alloc, b_entry))

        target_entries = [b_entry for _, _, b_entry in target_specs]
        ordered_lock_entries = sorted(
            [parent_entry, *target_entries], key=lambda e: e.env_index
        )

        # Lock [parent, *targets] in ascending env_index order so concurrent forks,
        # steps, and pause/resume calls serialize without deadlock.
        async with contextlib.AsyncExitStack() as stack:
            for lock_entry in ordered_lock_entries:
                await stack.enter_async_context(lock_entry.op_lock)

            async with self.pool.lock:
                if self.closed:
                    raise RPCError(503, f"EnvServer({self.name}) is closing.")
                if not self.pool.is_allocation_live_locked(parent_alloc, parent_entry):
                    raise RPCError(
                        409,
                        f"Allocation for client {client_id!r} was cancelled or expired during fork.",
                    )
                for b_cid, b_alloc, b_entry in target_specs:
                    if not self.pool.is_allocation_live_locked(b_alloc, b_entry):
                        raise RPCError(
                            409,
                            f"Target allocation {b_cid!r} was cancelled or expired during fork.",
                        )
                parent_env = parent_entry.env
                if parent_env is None:
                    raise RPCError(
                        409,
                        f"Cannot fork environment index {parent_entry.env_index}: "
                        "reset/initialization has not completed yet.",
                    )
                parent_env_layers = parent_entry.env_layers
                if self.manifest.physical or _EnvInspector.is_physical(
                    parent_env, layers=parent_env_layers
                ):
                    raise RPCError(
                        400,
                        f"Cannot fork physical environment {self.name!r}.",
                    )
                parent_sbs = dict(parent_entry.sandboxes)
                parent_exec_sbs = parent_entry.exec_sandboxes
                parent_sb_caps_map = dict(parent_entry.sandbox_caps_map)
                parent_step_count = parent_entry.step_count
                parent_options = (
                    dict(parent_entry.last_options)
                    if parent_entry.last_options is not None
                    else None
                )
                get_state_fn = _EnvInspector.resolve_method(
                    parent_env, "get_state", layers=parent_env_layers
                )
                load_state_fn = _EnvInspector.resolve_method(
                    parent_env, "load_state", layers=parent_env_layers
                )
                has_state_api = callable(get_state_fn) and callable(load_state_fn)
                if (
                    bool(parent_sbs)
                    or _EnvInspector.find_process_env(
                        parent_env, layers=parent_env_layers
                    )
                    is not None
                ) and not has_state_api:
                    raise RPCError(
                        400,
                        f"Cannot fork {self.name!r}: sandboxed Env must implement "
                        "get_state() and load_state().",
                    )
                for role, exec_sb in parent_exec_sbs.items():
                    if exec_sb.workdir is None:
                        raise RPCError(
                            400,
                            f"Sandbox {exec_sb.sandbox_name!r} (role={role!r}) has no forkable workspace.",
                        )
                now = time.monotonic()
                parent_alloc.last_heartbeat = now
                for _, b_alloc, _ in target_specs:
                    b_alloc.last_heartbeat = now

            async def _hydrate_branches() -> dict[str, Any]:
                prepared_branches: list[
                    tuple[str, _Allocation, _HostedEnv, _PreparedRuntime]
                ] = []
                uncommitted_cleanup: list[
                    tuple[_HostedEnv, Any | None, tuple[Any, ...], list[Sandbox]]
                ] = []
                swapped_branches: list[tuple[_HostedEnv, _PreparedRuntime]] = []

                try:
                    parent_state: Any = None
                    if has_state_api:
                        parent_state = await self.invoke_env_hook(
                            parent_entry,
                            parent_env,
                            "get_state",
                            layers=parent_env_layers,
                        )

                    # Phase 1: construct and hydrate every target branch outside pool.lock.
                    for b_cid, b_alloc, b_entry in target_specs:
                        b_sbs: dict[str, Sandbox] = {}
                        b_sb_mode: SandboxMode = SandboxMode.NONE
                        b_sb_caps_map: dict[str, SandboxCapabilities] = {}
                        b_env: Any | None = None
                        b_env_layers: tuple[Any, ...] = ()
                        try:
                            if parent_exec_sbs:
                                for role in sorted(parent_exec_sbs):
                                    p_sb = parent_exec_sbs[role]
                                    inst_id = (
                                        b_cid
                                        if len(parent_exec_sbs) == 1
                                        else f"{b_cid}-{role}"
                                    )
                                    b_sbs[role] = await self.create_sandbox_instance(
                                        p_sb,
                                        instance_id=inst_id,
                                        task=parent_options,
                                        base_workdir=p_sb.workdir,
                                    )
                                b_sb_mode = SandboxMode.INJECT
                                b_sb_caps_map = dict(parent_sb_caps_map)

                            if has_state_api:
                                b_prep = await self.prepare_env_runtime(
                                    b_entry,
                                    task=parent_options,
                                    existing_sandboxes=b_sbs,
                                    existing_sandbox_mode=b_sb_mode,
                                    existing_sandbox_caps_map=b_sb_caps_map,
                                )
                                b_env = b_prep.env
                                b_env_layers = b_prep.env_layers
                                b_sbs = b_prep.sandboxes
                                b_sb_mode = b_prep.sandbox_mode
                                b_sb_caps_map = b_prep.sandbox_caps_map
                                await self.invoke_env_hook(
                                    b_entry,
                                    b_env,
                                    "load_state",
                                    copy.deepcopy(parent_state),
                                    layers=b_env_layers,
                                )
                            else:
                                b_env, b_env_layers = await parent_entry.run_sync(
                                    copy.deepcopy, (parent_env, parent_env_layers)
                                )
                            b_tools = tuple(
                                await self.resolve_entry_tools(
                                    b_entry, b_env, b_env_layers
                                )
                            )
                        except BaseException:
                            if b_env is not None or b_sbs:
                                uncommitted_cleanup.append(
                                    (b_entry, b_env, b_env_layers, list(b_sbs.values()))
                                )
                            raise
                        prepared_branches.append(
                            (
                                b_cid,
                                b_alloc,
                                b_entry,
                                _PreparedRuntime(
                                    env=b_env,
                                    env_layers=b_env_layers,
                                    sandboxes=b_sbs,
                                    sandbox_mode=b_sb_mode,
                                    sandbox_caps_map=b_sb_caps_map,
                                    created_env=True,
                                    created_sandbox=bool(b_sbs),
                                    tools=b_tools,
                                ),
                            )
                        )

                    # Phase 2: atomically swap hydrated runtimes into target entries under pool.lock.
                    displaced_runtimes: list[
                        tuple[_HostedEnv, Any | None, tuple[Any, ...], list[Sandbox]]
                    ] = []
                    branches_out: list[dict[str, Any]] = []
                    async with self.pool.lock:
                        still_valid = (
                            not self.closed
                            and self.pool.is_allocation_live_locked(
                                parent_alloc, parent_entry
                            )
                            and all(
                                self.pool.is_allocation_live_locked(b_alloc, b_entry)
                                for _, b_alloc, b_entry, _ in prepared_branches
                            )
                        )
                        if still_valid:
                            commit_ts = time.monotonic()
                            parent_alloc.last_heartbeat = commit_ts
                            for b_cid, b_alloc, b_entry, b_rt in prepared_branches:
                                (
                                    displaced_env,
                                    displaced_layers,
                                    displaced_sbs,
                                ) = self.commit_env_runtime_locked(
                                    b_entry,
                                    env_obj=b_rt.env,
                                    env_layers=b_rt.env_layers,
                                    set_env=True,
                                    sandboxes=b_rt.sandboxes,
                                    sandbox_mode=b_rt.sandbox_mode,
                                    sandbox_caps_map=b_rt.sandbox_caps_map,
                                    set_sandbox=True,
                                    sandbox_task=parent_options,
                                    update_meta=False,
                                    tools=b_rt.tools,
                                )
                                b_entry.is_forked = True
                                b_entry.step_count = parent_step_count
                                b_entry.last_options = (
                                    dict(parent_options)
                                    if parent_options is not None
                                    else None
                                )
                                b_alloc.last_heartbeat = commit_ts
                                swapped_branches.append((b_entry, b_rt))
                                branches_out.append(
                                    {
                                        "client_id": b_cid,
                                        "env_index": b_entry.env_index,
                                        "num_envs": b_entry.num_envs,
                                    }
                                )
                                if displaced_env is not None or displaced_sbs:
                                    displaced_runtimes.append(
                                        (
                                            b_entry,
                                            displaced_env,
                                            displaced_layers,
                                            displaced_sbs,
                                        )
                                    )
                            prepared_branches.clear()
                    if not still_valid:
                        raise RPCError(
                            409,
                            f"Allocation for client {client_id!r} was cancelled or expired during fork.",
                        )

                    if displaced_runtimes:
                        close_tasks = [
                            self.spawn_uncommitted_close(
                                d_entry,
                                env_obj=d_env,
                                env_layers=d_layers,
                                sandboxes=d_sbs,
                            )
                            for d_entry, d_env, d_layers, d_sbs in displaced_runtimes
                        ]
                        await asyncio.gather(*(asyncio.shield(t) for t in close_tasks))

                    async with self.pool.lock:
                        still_valid = (
                            not self.closed
                            and self.pool.is_allocation_live_locked(
                                parent_alloc, parent_entry
                            )
                            and all(
                                self.pool.is_allocation_live_locked(b_alloc, b_entry)
                                for _, b_alloc, b_entry in target_specs
                            )
                        )
                        if still_valid:
                            done_ts = time.monotonic()
                            parent_alloc.last_heartbeat = done_ts
                            for _, b_alloc, _ in target_specs:
                                b_alloc.last_heartbeat = done_ts
                    if not still_valid:
                        raise RPCError(
                            409,
                            f"Allocation for client {client_id!r} was cancelled or expired during fork.",
                        )
                    return {"branches": branches_out}
                except BaseException:
                    # Detach any swapped branch runtimes still attached to target entries
                    # and spawn entry-tracked cleanup BEFORE awaiting/exiting so concurrent
                    # releases see is_busy=True until uncommitted sandboxes finish closing.
                    cleanup_items = list(uncommitted_cleanup) + [
                        (
                            b_entry,
                            b_rt.env,
                            b_rt.env_layers,
                            list(b_rt.sandboxes.values()),
                        )
                        for _, _, b_entry, b_rt in prepared_branches
                    ]
                    uncommitted_cleanup.clear()
                    prepared_branches.clear()
                    if swapped_branches:
                        async with self.pool.lock:
                            for b_entry, b_rt in swapped_branches:
                                env_to_clean = (
                                    b_rt.env if b_entry.env is b_rt.env else None
                                )
                                layers_to_clean = (
                                    b_rt.env_layers if env_to_clean is not None else ()
                                )
                                sbs_to_clean = (
                                    list(b_entry.sandboxes.values())
                                    if b_entry.sandboxes == b_rt.sandboxes
                                    and b_rt.sandboxes
                                    else []
                                )
                                if env_to_clean is not None:
                                    b_entry.env = None
                                    b_entry.env_layers = ()
                                    b_entry.cached_tools = None
                                if sbs_to_clean:
                                    b_entry.sandboxes.clear()
                                    b_entry.sandbox_mode = SandboxMode.NONE
                                    b_entry.sandbox_caps_map.clear()
                                    b_entry.sandbox_task = None
                                if env_to_clean is not None or sbs_to_clean:
                                    b_entry.is_forked = False
                                    b_entry.step_count = 0
                                    b_entry.last_options = None
                                    b_entry.paused = False
                                    cleanup_items.append(
                                        (
                                            b_entry,
                                            env_to_clean,
                                            layers_to_clean,
                                            sbs_to_clean,
                                        )
                                    )
                        swapped_branches.clear()
                    close_tasks = [
                        self.spawn_uncommitted_close(
                            u_entry,
                            env_obj=u_env,
                            env_layers=u_layers,
                            sandboxes=u_sbs,
                        )
                        for u_entry, u_env, u_layers, u_sbs in cleanup_items
                        if u_env is not None or u_sbs
                    ]
                    if close_tasks:
                        await asyncio.gather(
                            *(asyncio.shield(t) for t in close_tasks),
                            return_exceptions=True,
                        )
                    raise

            return await self.pool.await_tracked_op(
                parent_entry,
                _hydrate_branches(),
                extra_entries=target_entries,
                client_id=client_id,
                cancelled_status=409,
            )

    async def set_paused(
        self, client_id: str, env_index: int | None, *, paused: bool
    ) -> dict[str, Any]:
        """Pause/offload or resume/onload the targeted hosted environment instances."""
        if self.pool.is_shared:
            action = "pause" if paused else "resume"
            raise RPCError(400, f"Cannot {action} shared environment {self.name!r}.")
        async with self.pool.lock:
            if env_index is not None or client_id:
                candidates = self.pool.select_controlled_envs_locked(
                    client_id, env_index
                )
            else:
                candidates = [e for e in self.pool.envs if not e.is_releasing]
            target_envs = sorted(candidates, key=lambda e: e.env_index)

        hook_name = "offload" if paused else "onload"
        count = 0
        for entry in target_envs:
            async with entry.op_lock:
                async with self.pool.lock:
                    if entry.is_releasing:
                        continue
                    if (
                        env_index is None
                        and client_id
                        and client_id not in entry.owners
                    ):
                        continue
                    if entry.owners and client_id and client_id not in entry.owners:
                        continue
                    env_obj = entry.env
                    env_layers = entry.env_layers
                    sbs = dict(entry.sandboxes)
                    sb_mode = entry.sandbox_mode
                    sb_caps_map = dict(entry.sandbox_caps_map)
                    was_paused = entry.paused
                    if env_obj is None and not sbs:
                        continue

                async def _toggle(
                    _entry: _HostedEnv = entry,
                    _env_obj: Any = env_obj,
                    _env_layers: tuple[Any, ...] = env_layers,
                    _sbs: dict[str, Sandbox] = sbs,
                    _sb_mode: SandboxMode = sb_mode,
                    _sb_caps_map: dict[str, SandboxCapabilities] = sb_caps_map,
                    _was_paused: bool = was_paused,
                ) -> bool:
                    did_work = False
                    sole_host = (
                        next(iter(_sbs.values()))
                        if (_sb_mode is SandboxMode.HOST and len(_sbs) == 1)
                        else None
                    )
                    sole_host_caps = (
                        next(iter(_sb_caps_map.values()))
                        if len(_sb_caps_map) == 1
                        else None
                    )
                    if (
                        sole_host is not None
                        and not isinstance(sole_host, ProcessSandbox)
                        and sole_host_caps is not None
                        and sole_host_caps.supports_pause
                    ):
                        if paused:
                            await sole_host.pause()
                        else:
                            await sole_host.resume()
                        did_work = True
                    else:
                        if _env_obj is not None:
                            hook_fn = _EnvInspector.resolve_method(
                                _env_obj, hook_name, layers=_env_layers
                            )
                            if callable(hook_fn):
                                await _entry.call(hook_fn)
                                did_work = True
                        if _sb_mode is SandboxMode.INJECT and _sbs:
                            for role in sorted(_sbs):
                                role_sb = _sbs[role]
                                role_caps = _sb_caps_map.get(role)
                                if role_caps is not None and role_caps.supports_pause:
                                    if paused:
                                        await role_sb.pause()
                                    else:
                                        await role_sb.resume()
                                    did_work = True
                    return did_work or (not paused and _was_paused)

                toggled = await self.pool.await_tracked_op(
                    entry, _toggle(), client_id=client_id or None
                )
                if toggled:
                    async with self.pool.lock:
                        if (
                            not entry.is_releasing
                            and entry.env is env_obj
                            and entry.sandboxes == sbs
                            and (entry.env is not None or bool(entry.sandboxes))
                        ):
                            entry.paused = paused
                    count += 1
        return {"paused": paused, "count": count}

    async def close_all(self) -> None:
        """Drain pending teardowns, close all hosted instances and warm sandboxes, and stop executors."""
        # Drain any in-flight teardowns before closing remaining env instances so
        # no instance ever runs two overlapping teardowns concurrently.
        while self.pending_teardowns:
            await asyncio.gather(*list(self.pending_teardowns), return_exceptions=True)

        async with self.pool.lock:
            close_work = self.pool.detach_all_locked()
        if close_work:
            await self.finalize_detached_envs(close_work)
        while self.pending_teardowns:
            await asyncio.gather(*list(self.pending_teardowns), return_exceptions=True)
        # Wait for deferred cleanup (stuck worker threads finishing before env/sandbox close)
        # instead of cancelling it, then shut down executors.
        while self.deferred_releases:
            await asyncio.gather(*list(self.deferred_releases), return_exceptions=True)
        for entry in self.pool.envs:
            await asyncio.to_thread(entry.shutdown_executor)
        self.pool.envs.clear()
        self.pool.allocations.clear()

        warm_sbs = [
            sb for role_pool in self.warm_sandboxes_by_role.values() for sb in role_pool
        ]
        self.warm_sandboxes_by_role.clear()
        if warm_sbs:
            await asyncio.gather(
                *(sb.close() for sb in warm_sbs),
                return_exceptions=True,
            )

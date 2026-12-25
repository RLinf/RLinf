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

from ..env import ActionContext
from ..manifest import EnvManifest
from ..process import OffloadMode, ProcessConfig
from ..sandbox import (
    LeaseSpec,
    ProcessSandbox,
    Sandbox,
    SandboxCapabilities,
    SandboxMode,
)
from ..wrappers.spec import WrapperContext, WrapperSpec
from .inspector import STOPPED_HTTP_STATUS, _EnvInspector
from .pool import (
    EnvPool,
    _EnvOpSnapshot,
    _EnvState,
    _EnvTeardown,
    _HostedEnv,
    _LeaseRecord,
    _PendingFork,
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
    sandbox: Sandbox | None,
    stage_index: int = 0,
    stages_per_worker: int = 1,
) -> Any:
    """Construct one raw hosted environment instance (picklable for ``ProcessSandbox``)."""
    with ProcessConfig.stage_context(
        stage_id=stage_index, stages_per_worker=stages_per_worker
    ):
        return _EnvInspector.instantiate(
            factory,
            batched=batched,
            env_cfg=env_cfg,
            num_envs=num_envs,
            seed_offset=seed_offset,
            total_num_processes=total_num_processes,
            worker_info=worker_info,
            sandbox=sandbox,
        )


@dataclass(frozen=True)
class _PreparedRuntime:
    """Prepared env/sandbox runtime returned by :meth:`EnvRuntimeManager.prepare_env_runtime`."""

    env: Any | None
    env_layers: tuple[Any, ...]
    sandbox: Sandbox | None
    sandbox_mode: SandboxMode
    sandbox_caps: SandboxCapabilities | None
    created_env: bool
    created_sandbox: bool


class EnvRuntimeManager:
    """Single owner for env/sandbox construction, warm pool, teardown, pause, and fork."""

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
        sandbox_blueprint: Sandbox | None,
        sandbox_caps: SandboxCapabilities | None,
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
        self.sandbox_blueprint: Sandbox | None = sandbox_blueprint
        self.sandbox_caps: SandboxCapabilities | None = sandbox_caps
        self.explicit_sandbox_override: bool = explicit_sandbox_override
        self.allowed_methods: set[str] = allowed_methods
        self._on_env_committed = on_env_committed

        self.warm_sandboxes: list[Sandbox] = []
        self.warm_refill_task: asyncio.Task[int] | None = None
        self.pending_teardowns: set[asyncio.Task[None]] = set()
        self.deferred_releases: set[asyncio.Task[None]] = set()

    @property
    def closed(self) -> bool:
        """Whether the owning :class:`EnvPool` has begun shutdown."""
        return self.pool.closed

    @property
    def name(self) -> str:
        """Environment name managed by this runtime."""
        return self.manifest.name

    @property
    def sandbox_requires_task_start(self) -> bool:
        """Return whether the configured sandbox requires per-task start parameters."""
        return (
            self.sandbox_blueprint is not None
            and self.sandbox_blueprint.requires_task_start(self.manifest)
        )

    def resolve_factory(self) -> Callable[..., Any]:
        """Resolve and cache the Python environment class or factory."""
        if self.env_factory is not None:
            return self.env_factory
        if self.manifest.loader is not None:
            self.env_factory = self.manifest.resolve_env_cls(self.env_cfg)
            return self.env_factory
        raise ValueError(
            f"Environment {self.manifest.name!r} must declare an Env or VectorEnv loader."
        )

    def sandbox_supports_warm_pool(self) -> bool:
        """Return whether warm standby sandboxes can be pre-started for this environment."""
        if (
            self.sandbox_blueprint is None
            or self.sandbox_caps is None
            or not self.sandbox_caps.supports_exec
            or self.sandbox_requires_task_start
        ):
            return False
        _, mode, _ = self.resolve_sandbox_mode(self.resolve_factory())
        return mode is SandboxMode.INJECT

    async def create_sandbox_instance(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
        base_workdir: Path | None = None,
    ) -> Sandbox:
        """Clone and start one sandbox instance, closing partial state on failure."""
        assert self.sandbox_blueprint is not None
        inst = self.sandbox_blueprint.clone()
        lease_spec = LeaseSpec(
            lease_id=lease_id,
            task=dict(task or {}),
            resources=self.manifest.resources,
            base_workdir=base_workdir,
            env_dir=self.env_dir,
        )
        try:
            await inst.start(self.manifest, lease_spec)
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

    async def acquire_sandbox(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
    ) -> Sandbox:
        """Pop a healthy standby sandbox from the warm pool or create a fresh one."""
        if not self.sandbox_requires_task_start:
            while True:
                async with self.pool.lock:
                    sb = self.warm_sandboxes.pop() if self.warm_sandboxes else None
                if sb is None:
                    break
                if await sb.health():
                    return sb
                with contextlib.suppress(Exception):
                    await sb.close()
        return await self.create_sandbox_instance(lease_id=lease_id, task=task)

    async def fill_warm_pool(self, target: int) -> int:
        """Start standby sandboxes until the warm pool reaches ``target``."""
        if not self.sandbox_supports_warm_pool():
            return 0
        created = 0
        while not self.closed:
            async with self.pool.lock:
                if len(self.warm_sandboxes) >= target:
                    break
            sb = await self.create_sandbox_instance(
                lease_id=f"warm-{uuid.uuid4().hex[:10]}"
            )
            kept = False
            async with self.pool.lock:
                if not self.closed and len(self.warm_sandboxes) < target:
                    self.warm_sandboxes.append(sb)
                    kept = True
            if kept:
                created += 1
            else:
                with contextlib.suppress(Exception):
                    await sb.close()
                break
        return created

    def schedule_warm_refill(self) -> None:
        """Replenish standby warm sandboxes in the background when a non-recyclable one closes."""
        if self.closed or self.warm_size <= 0 or not self.sandbox_supports_warm_pool():
            return
        if self.warm_refill_task is not None and not self.warm_refill_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self.warm_refill_task = loop.create_task(self.fill_warm_pool(self.warm_size))

    async def stop_warm_refill(self) -> None:
        """Wait for any in-flight warm refill task to observe ``closed=True`` and finish."""
        if self.warm_refill_task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.warm_refill_task
            self.warm_refill_task = None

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
        sandbox: Sandbox | None,
    ) -> asyncio.Task[None]:
        """Close uncommitted/displaced env and sandbox in a non-cancellable cleanup task."""

        async def _close() -> None:
            if env_obj is not None:
                with contextlib.suppress(Exception):
                    await self.invoke_env_hook(
                        entry, env_obj, "close", layers=env_layers or None
                    )
            if sandbox is not None:
                with contextlib.suppress(Exception):
                    await sandbox.close()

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
        sandbox: Sandbox | None,
    ) -> None:
        """Await a shielded, entry-tracked close of uncommitted env/sandbox resources."""
        if env_obj is None and sandbox is None:
            return
        task = self.spawn_uncommitted_close(
            entry, env_obj=env_obj, env_layers=env_layers, sandbox=sandbox
        )
        await asyncio.shield(task)

    def resolve_sandbox_mode(
        self, factory: Callable[..., Any]
    ) -> tuple[
        Sandbox | None,
        SandboxMode,
        SandboxCapabilities | None,
    ]:
        """Resolve ``(effective_sandbox, mode, caps)`` from ``factory`` and sandbox caps.

        - :attr:`SandboxMode.INJECT`: ``SandboxedEnv`` subclasses (``sandbox_mode`` is
          ``INJECT``) receive an exec/workspace sandbox (``supports_exec=True``) via
          ``self.sandbox``.
        - :attr:`SandboxMode.HOST`: plain ``Env`` / ``VectorEnv`` classes run inside a
          hosting sandbox (``supports_env_host=True``).
        - :attr:`SandboxMode.NONE`: runs in-process directly inside ``EnvServer``.
        """
        enable_offload = bool(
            _EnvInspector.cfg_get(self.env_cfg, "enable_offload", False)
        )
        proc_cfg = ProcessConfig.from_cfg(self.env_cfg)
        sb = self.sandbox_blueprint
        caps = self.sandbox_caps
        mode = _EnvInspector.resolve_sandbox_mode(self.manifest.name, factory, sb, caps)
        unwrapped_factory = _EnvInspector.unwrap_factory(factory)
        is_physical = self.manifest.physical or _EnvInspector.is_physical(
            unwrapped_factory
        )
        has_coop_stop = _EnvInspector.has_cooperative_stop(unwrapped_factory)
        if mode is SandboxMode.HOST and isinstance(sb, ProcessSandbox):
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
        if sb is None:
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
                return auto_sb, SandboxMode.HOST, ProcessSandbox.probe()
            return None, SandboxMode.NONE, None

        if (
            mode is SandboxMode.HOST
            and isinstance(sb, ProcessSandbox)
            and proc_cfg is not None
            and not self.explicit_sandbox_override
        ):
            sb = ProcessSandbox.from_process_config(
                proc_cfg,
                isolate_device=sb.isolate_device or proc_cfg.isolate_device,
            )
        if (
            mode is SandboxMode.HOST
            and enable_offload
            and isinstance(sb, ProcessSandbox)
            and sb.offload is OffloadMode.NONE
            and _EnvInspector.supports_state_offload(factory)
        ):
            sb = sb.with_offload(OffloadMode.PROCESS_RESPAWN)
        return sb, mode, caps or type(sb).probe()

    async def prepare_env_runtime(
        self,
        entry: _HostedEnv,
        *,
        task: dict[str, Any] | None = None,
        existing_env: Any | None = None,
        existing_env_layers: tuple[Any, ...] = (),
        existing_sandbox: Sandbox | None = None,
        existing_sandbox_mode: SandboxMode = SandboxMode.NONE,
        existing_sandbox_caps: SandboxCapabilities | None = None,
    ) -> _PreparedRuntime:
        """Construct missing env/sandbox into local values without mutating ``entry``."""
        if existing_env is not None:
            return _PreparedRuntime(
                env=existing_env,
                env_layers=existing_env_layers or (existing_env,),
                sandbox=existing_sandbox,
                sandbox_mode=existing_sandbox_mode,
                sandbox_caps=existing_sandbox_caps,
                created_env=False,
                created_sandbox=False,
            )

        factory = self.resolve_factory()
        effective_sb, mode, effective_caps = self.resolve_sandbox_mode(factory)

        sb: Sandbox | None = existing_sandbox
        created_sb = False
        if mode is SandboxMode.INJECT and sb is None:
            sb = await self.acquire_sandbox(
                lease_id=f"env-{entry.env_index}-{uuid.uuid4().hex[:8]}",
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
                sandbox=sb if mode is SandboxMode.INJECT else None,
                stage_index=entry.env_index,
                stages_per_worker=max(1, len(self.pool.envs)),
            )
            if mode is SandboxMode.HOST:
                assert effective_sb is not None
                host_sb = effective_sb.clone()
                sb = host_sb
                created_sb = True
                host_lease = LeaseSpec(
                    lease_id=f"env-{entry.env_index}-{uuid.uuid4().hex[:8]}",
                    task=dict(task or {}),
                    resources=self.manifest.resources,
                    env_dir=self.env_dir,
                )
                build_fut = entry.submit_sync(
                    host_sb.host_env,
                    raw_build_fn,
                    manifest=self.manifest,
                    lease=host_lease,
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
            # Close any partially constructed env, wrappers, and sandbox cleanly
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
                    entry, env_obj=late_obj, env_layers=(late_obj,), sandbox=None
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
                if created_sb and sb is not None:
                    with contextlib.suppress(Exception):
                        await sb.close()

            rb_task = asyncio.create_task(_rollback_prepare())
            entry.register_cleanup_task(rb_task)
            self.pending_teardowns.add(rb_task)
            rb_task.add_done_callback(self.pending_teardowns.discard)
            await asyncio.shield(rb_task)
            raise
        return _PreparedRuntime(
            env=env_obj,
            env_layers=env_layers,
            sandbox=sb,
            sandbox_mode=mode,
            sandbox_caps=effective_caps,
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
        sandbox: Sandbox | None = None,
        sandbox_mode: SandboxMode = SandboxMode.NONE,
        sandbox_caps: SandboxCapabilities | None = None,
        set_sandbox: bool = False,
        sandbox_task: dict[str, Any] | None = None,
        update_meta: bool = True,
    ) -> tuple[Any | None, tuple[Any, ...], Sandbox | None]:
        """Atomically swap ``entry``'s env/sandbox under ``pool.lock`` and return displaced objects."""
        displaced_env: Any | None = None
        displaced_layers: tuple[Any, ...] = ()
        displaced_sb: Sandbox | None = None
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
            if entry.sandbox is not None and entry.sandbox is not sandbox:
                displaced_sb = entry.sandbox
            entry.sandbox = sandbox
            entry.sandbox_mode = (
                sandbox_mode if sandbox is not None else SandboxMode.NONE
            )
            entry.sandbox_caps = sandbox_caps if sandbox is not None else None
            entry.sandbox_task = (
                dict(sandbox_task) if (sandbox is not None and sandbox_task) else None
            )
            entry.paused = False
        if committed_meta is not None:
            self._on_env_committed(entry, committed_meta)
        return displaced_env, displaced_layers, displaced_sb

    async def ensure_env_instance(
        self,
        entry: _HostedEnv,
        *,
        task: dict[str, Any] | None = None,
    ) -> None:
        """Create and attach the Python env or sandbox backing ``entry`` (startup path)."""
        prep = await self.prepare_env_runtime(
            entry,
            task=task,
            existing_env=entry.env,
            existing_env_layers=entry.env_layers,
            existing_sandbox=entry.sandbox,
            existing_sandbox_mode=entry.sandbox_mode,
            existing_sandbox_caps=entry.sandbox_caps,
        )
        self.commit_env_runtime_locked(
            entry,
            env_obj=prep.env,
            env_layers=prep.env_layers,
            set_env=prep.created_env and prep.env is not None,
            sandbox=prep.sandbox,
            sandbox_mode=prep.sandbox_mode,
            sandbox_caps=prep.sandbox_caps,
            set_sandbox=prep.created_sandbox and prep.sandbox is not None,
            sandbox_task=task,
        )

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
                        entry.state = _EnvState.FREE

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
            if td.sandbox is not None and td.entry.is_busy:
                with contextlib.suppress(Exception):
                    await td.sandbox.terminate_active_execs()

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
            retired_host_sb: Sandbox | None = None
            if not drained and env_to_close is None:
                async with self.pool.lock:
                    if td.entry.env is not None:
                        env_to_close = td.entry.env
                        env_layers = td.entry.env_layers
                        td.entry.env = None
                        td.entry.env_layers = ()
                        td.entry.paused = False
                        if (
                            td.entry.sandbox is not None
                            and td.entry.sandbox_mode is SandboxMode.HOST
                        ):
                            retired_host_sb = td.entry.sandbox
                            td.entry.sandbox = None
                            td.entry.sandbox_mode = SandboxMode.NONE
                            td.entry.sandbox_caps = None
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
                            td.entry.paused = False
                            if (
                                td.entry.sandbox is not None
                                and td.entry.sandbox_mode is SandboxMode.HOST
                            ):
                                retired_host_sb = td.entry.sandbox
                                td.entry.sandbox = None
                                td.entry.sandbox_mode = SandboxMode.NONE
                                td.entry.sandbox_caps = None
                    if env_to_close is not None:
                        proc_env = _EnvInspector.find_process_env(
                            env_to_close, layers=env_layers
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
                deferred_sbs = tuple(
                    sb for sb in (retired_host_sb, td.sandbox) if sb is not None
                )
                self.schedule_deferred_release(
                    td.entry,
                    env_to_close=deferred_env,
                    env_layers=env_layers if deferred_env is not None else (),
                    sandboxes=deferred_sbs,
                )
                retired_host_sb = None
                if (
                    td.sandbox is not None
                    and can_recycle
                    and not self.closed
                    and self.warm_size > 0
                ):
                    self.schedule_warm_refill()
                return

            if retired_host_sb is not None:
                with contextlib.suppress(Exception):
                    await retired_host_sb.close()

            if td.sandbox is not None:
                recycled = False
                if (
                    can_recycle
                    and td.sandbox.is_recyclable()
                    and not self.closed
                    and len(self.warm_sandboxes) < self.warm_size
                    and await td.sandbox.health()
                ):
                    try:
                        await td.sandbox.reset()
                        async with self.pool.lock:
                            if (
                                not self.closed
                                and len(self.warm_sandboxes) < self.warm_size
                            ):
                                self.warm_sandboxes.append(td.sandbox)
                                recycled = True
                    except Exception:
                        recycled = False
                if not recycled:
                    try:
                        await td.sandbox.close()
                    except BaseException as exc:
                        _record_close_error(exc)
                    if can_recycle and not self.closed and self.warm_size > 0:
                        self.schedule_warm_refill()
        finally:
            if not keep_releasing_until_idle:
                async with self.pool.lock:
                    if td.entry.state is _EnvState.RELEASING:
                        td.entry.state = _EnvState.FREE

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

    async def rollback_created_lease(
        self,
        lease_id: str,
        lease_gen: int,
        cause: BaseException,
    ) -> None:
        """Detach and finalize a lease created by a failed first RPC."""
        rb_work: list[_EnvTeardown] = []
        async with self.pool.lock:
            cur = self.pool.leases.get(lease_id)
            if cur is not None and cur.generation == lease_gen:
                _, rb_work = self.pool.detach_lease_locked(lease_id)
        if not rb_work:
            return
        rb_errors: list[BaseException] = []
        await asyncio.shield(
            self.finalize_detached_envs(rb_work, collect_errors=rb_errors)
        )
        if not rb_errors:
            return
        for err in rb_errors:
            logger.error(
                "EnvServer(%s) close() failed while rolling back lease %r: %s",
                self.name,
                lease_id,
                err,
                exc_info=err,
            )
        is_cooperative_stop = isinstance(cause, KeyboardInterrupt) or (
            isinstance(cause, RPCError) and cause.status == STOPPED_HTTP_STATUS
        )
        if is_cooperative_stop:
            raise RPCError(
                500, f"Environment close failed: {rb_errors[0]}"
            ) from rb_errors[0]

    async def run_env_op(
        self,
        lease_id: str,
        env_index: int | None,
        fn: Callable[[_EnvOpSnapshot], Awaitable[_ResultT]],
        *,
        require_env_ready: bool = False,
    ) -> _ResultT:
        """Validate ownership, serialize per-env ops on ``op_lock``, and run in a child task."""
        async with self.pool.lock:
            rec, entry, created_lease = self.pool.resolve_owned_env_locked(
                lease_id, env_index
            )
            lease_gen = rec.generation
            if require_env_ready and entry.env is None:
                raise RPCError(
                    409,
                    f"Cannot fork environment index {entry.env_index}: "
                    "reset/initialization has not completed yet.",
                )

        try:
            async with entry.op_lock:
                async with self.pool.lock:
                    cur = self.pool.leases.get(lease_id)
                    if (
                        cur is None
                        or cur.generation != lease_gen
                        or entry.state is not _EnvState.LEASED
                        or entry.owner_lease_id != lease_id
                    ):
                        raise RPCError(
                            409,
                            f"Lease {lease_id!r} was cancelled or expired before operation started.",
                        )
                    cur.last_heartbeat = time.monotonic()
                    snap = _EnvOpSnapshot(
                        entry=entry,
                        generation=lease_gen,
                        env=entry.env,
                        env_layers=entry.env_layers,
                        sandbox=entry.sandbox,
                        exec_sandbox=entry.exec_sandbox,
                    )
                return await self.pool.await_tracked_op(
                    entry, fn(snap), lease_id=lease_id
                )
        except BaseException as exc:
            if created_lease:
                await self.rollback_created_lease(lease_id, lease_gen, exc)
            raise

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
            entry.step_count = 0
            entry.paused = False
            entry.last_options = dict(options) if isinstance(options, Mapping) else None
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
        lease_id: str,
        env_index: int | None,
        group_id: Any,
        seed: Any,
        options: Any,
        env_ids: Any,
        is_start: bool | None,
        extra_kwargs: dict[str, Any],
        get_spec_meta: Callable[[], Any],
    ) -> tuple[_HostedEnv, Any, dict[str, Any]]:
        """Claim ownership, ensure/replace runtime, run ``reset()``, and rollback on first failure."""
        task_dict = dict(options) if isinstance(options, Mapping) else None
        async with self.pool.lock:
            existing, entry, created_lease = self.pool.claim_for_reset_locked(
                lease_id, env_index, group_id=group_id
            )
            lease_gen = existing.generation

        req_task = task_dict or {}

        async def _do_reset() -> tuple[Any, dict[str, Any]]:
            async with self.pool.lock:
                cur = self.pool.leases.get(lease_id)
                if (
                    cur is None
                    or cur.generation != lease_gen
                    or entry.state is not _EnvState.LEASED
                    or entry.owner_lease_id != lease_id
                ):
                    raise RPCError(
                        410,
                        f"Lease {lease_id!r} was cancelled or expired during reset.",
                    )
                existing_env = entry.env
                existing_env_layers = entry.env_layers
                existing_sb = entry.sandbox
                existing_sb_mode = entry.sandbox_mode
                existing_sb_caps = entry.sandbox_caps
                existing_sb_task = entry.sandbox_task

            existing_proc_env = (
                _EnvInspector.find_process_env(existing_env, layers=existing_env_layers)
                if existing_env is not None
                else None
            )
            sb_unhealthy = False
            if existing_sb is not None:
                try:
                    sb_unhealthy = not await existing_sb.health()
                except Exception:
                    sb_unhealthy = True
            replace_runtime = (
                existing_proc_env is not None and not existing_proc_env.is_healthy
            ) or (
                existing_sb is not None
                and (
                    sb_unhealthy
                    or (
                        self.sandbox_requires_task_start
                        and (existing_sb_task or {}) != req_task
                    )
                    or (
                        existing_sb_mode is SandboxMode.INJECT
                        and not existing_sb.is_recyclable()
                    )
                )
            )
            prep = await self.prepare_env_runtime(
                entry,
                task=task_dict,
                existing_env=None if replace_runtime else existing_env,
                existing_env_layers=() if replace_runtime else existing_env_layers,
                existing_sandbox=None if replace_runtime else existing_sb,
                existing_sandbox_mode=(
                    SandboxMode.NONE if replace_runtime else existing_sb_mode
                ),
                existing_sandbox_caps=(None if replace_runtime else existing_sb_caps),
            )
            if prep.created_env or prep.created_sandbox:
                displaced_env: Any | None = None
                displaced_layers: tuple[Any, ...] = ()
                displaced_sb: Sandbox | None = None
                async with self.pool.lock:
                    cur = self.pool.leases.get(lease_id)
                    still_valid = (
                        cur is not None
                        and cur.generation == lease_gen
                        and entry.state is _EnvState.LEASED
                        and entry.owner_lease_id == lease_id
                    )
                    if still_valid:
                        (
                            displaced_env,
                            displaced_layers,
                            displaced_sb,
                        ) = self.commit_env_runtime_locked(
                            entry,
                            env_obj=prep.env,
                            env_layers=prep.env_layers,
                            set_env=prep.created_env and prep.env is not None,
                            sandbox=prep.sandbox,
                            sandbox_mode=prep.sandbox_mode,
                            sandbox_caps=prep.sandbox_caps,
                            set_sandbox=(
                                prep.created_sandbox and prep.sandbox is not None
                            ),
                            sandbox_task=task_dict,
                        )
                if displaced_env is not None or displaced_sb is not None:
                    await self.close_uncommitted_runtime(
                        entry,
                        env_obj=displaced_env,
                        env_layers=displaced_layers,
                        sandbox=displaced_sb,
                    )
                    if (
                        displaced_sb is not None
                        and not self.closed
                        and self.warm_size > 0
                    ):
                        self.schedule_warm_refill()
                if not still_valid:
                    await self.close_uncommitted_runtime(
                        entry,
                        env_obj=prep.env if prep.created_env else None,
                        env_layers=prep.env_layers if prep.created_env else (),
                        sandbox=prep.sandbox if prep.created_sandbox else None,
                    )
                    raise RPCError(
                        410,
                        f"Lease {lease_id!r} was cancelled or expired during reset.",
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

            async with self.pool.lock:
                current = self.pool.leases.get(lease_id)
                if (
                    current is None
                    or current.generation != lease_gen
                    or entry.state is not _EnvState.LEASED
                    or entry.owner_lease_id != lease_id
                ):
                    raise RPCError(
                        410,
                        f"Lease {lease_id!r} was cancelled or expired during reset.",
                    )
                current.last_heartbeat = time.monotonic()
            return obs, info

        try:
            async with entry.op_lock:
                obs, info = await self.pool.await_tracked_op(
                    entry,
                    _do_reset(),
                    lease_id=lease_id,
                    cancelled_status=410,
                )
        except BaseException as exc:
            if created_lease:
                await self.rollback_created_lease(lease_id, lease_gen, exc)
            raise

        return entry, obs, info

    async def execute_fork(
        self,
        *,
        lease_id: str,
        env_index: int | None,
        n: int,
        requested_branch_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Snapshot and clone an active environment into ``n`` independent branch instances."""
        pending_fork: _PendingFork | None = None
        if requested_branch_ids is not None:
            pending_fork = _PendingFork(branch_ids=tuple(requested_branch_ids))
            async with self.pool.lock:
                if self.closed:
                    raise RPCError(503, f"EnvServer({self.name}) is closing.")
                active_owners = {
                    e.owner_lease_id
                    for e in self.pool.envs
                    if e.owner_lease_id is not None
                }
                for b_lid in requested_branch_ids:
                    if (
                        b_lid in self.pool.leases
                        or b_lid in self.pool.pending_forks
                        or b_lid in active_owners
                    ):
                        raise RPCError(
                            409,
                            f"Branch lease_id {b_lid!r} is already in use.",
                        )
                for b_lid in requested_branch_ids:
                    self.pool.pending_forks[b_lid] = pending_fork

        async def _op(parent_snap: _EnvOpSnapshot) -> dict[str, Any]:
            parent_entry = parent_snap.entry
            parent_gen = parent_snap.generation
            cur_task = asyncio.current_task()
            assert cur_task is not None

            branch_specs: list[tuple[str, int, _HostedEnv]] = []
            prepared_branches: list[tuple[str, int, _HostedEnv, _PreparedRuntime]] = []
            uncommitted_cleanup: list[
                tuple[_HostedEnv, Any | None, tuple[Any, ...], Sandbox | None]
            ] = []
            swapped_branches: list[tuple[str, _HostedEnv]] = []

            try:
                # Reserve n free branch instances under pool.lock without inserting them
                # into pool.leases yet so their TTL clock does not start until delivery.
                async with self.pool.lock:
                    cur_parent = self.pool.leases.get(lease_id)
                    if (
                        cur_parent is None
                        or cur_parent.generation != parent_gen
                        or parent_entry.state is not _EnvState.LEASED
                        or parent_entry.owner_lease_id != lease_id
                        or (pending_fork is not None and pending_fork.cancelled)
                    ):
                        raise RPCError(
                            409,
                            f"Lease {lease_id!r} was cancelled or expired during fork.",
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
                    parent_sb = parent_entry.sandbox
                    parent_exec_sb = parent_entry.exec_sandbox
                    parent_sb_caps = parent_entry.sandbox_caps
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
                        parent_sb is not None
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
                    if parent_exec_sb is not None and parent_exec_sb.workdir is None:
                        raise RPCError(
                            400,
                            f"Sandbox {parent_exec_sb.sandbox_name!r} has no forkable workspace.",
                        )
                    if self.closed:
                        raise RPCError(503, f"EnvServer({self.name}) is closing.")
                    if requested_branch_ids is not None:
                        active_owners = {
                            e.owner_lease_id
                            for e in self.pool.envs
                            if e.owner_lease_id is not None
                        }
                        for b_lid in requested_branch_ids:
                            if b_lid in self.pool.leases or b_lid in active_owners:
                                raise RPCError(
                                    409,
                                    f"Branch lease_id {b_lid!r} is already in use.",
                                )
                    free_ids = [
                        e.env_index
                        for e in self.pool.envs
                        if e.is_free and e.num_envs == parent_entry.num_envs
                    ]
                    if len(free_ids) < n:
                        raise RPCError(
                            409,
                            f"Cannot fork {n} branches with num_envs={parent_entry.num_envs}: "
                            f"only {len(free_ids)} matching env instance(s) are free.",
                        )
                    for pos, idx in enumerate(free_ids[:n]):
                        b_lease_id = (
                            requested_branch_ids[pos]
                            if requested_branch_ids is not None
                            else f"fork-{uuid.uuid4().hex[:12]}"
                        )
                        self.pool.lease_gen += 1
                        b_gen = self.pool.lease_gen
                        b_entry = self.pool.envs[idx]
                        b_entry.claim(b_lease_id)
                        b_entry.register_task(cur_task)
                        branch_specs.append((b_lease_id, b_gen, b_entry))

                parent_state: Any = None
                if has_state_api:
                    parent_state = await self.invoke_env_hook(
                        parent_entry,
                        parent_env,
                        "get_state",
                        layers=parent_env_layers,
                    )

                # Phase 1: construct and hydrate every branch outside pool.lock.
                for b_lease_id, b_gen, b_entry in branch_specs:
                    b_sb: Sandbox | None = None
                    b_sb_mode: SandboxMode = SandboxMode.NONE
                    b_sb_caps: SandboxCapabilities | None = None
                    b_env: Any | None = None
                    b_env_layers: tuple[Any, ...] = ()
                    try:
                        if parent_exec_sb is not None:
                            b_sb = await self.create_sandbox_instance(
                                lease_id=b_lease_id,
                                task=parent_options,
                                base_workdir=parent_exec_sb.workdir,
                            )
                            b_sb_mode = SandboxMode.INJECT
                            b_sb_caps = parent_sb_caps

                        if has_state_api:
                            b_prep = await self.prepare_env_runtime(
                                b_entry,
                                task=parent_options,
                                existing_sandbox=b_sb,
                                existing_sandbox_mode=b_sb_mode,
                                existing_sandbox_caps=b_sb_caps,
                            )
                            b_env = b_prep.env
                            b_env_layers = b_prep.env_layers
                            b_sb = b_prep.sandbox
                            b_sb_mode = b_prep.sandbox_mode
                            b_sb_caps = b_prep.sandbox_caps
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
                    except BaseException:
                        if b_env is not None or b_sb is not None:
                            uncommitted_cleanup.append(
                                (b_entry, b_env, b_env_layers, b_sb)
                            )
                        raise
                    prepared_branches.append(
                        (
                            b_lease_id,
                            b_gen,
                            b_entry,
                            _PreparedRuntime(
                                env=b_env,
                                env_layers=b_env_layers,
                                sandbox=b_sb,
                                sandbox_mode=b_sb_mode,
                                sandbox_caps=b_sb_caps,
                                created_env=True,
                                created_sandbox=b_sb is not None,
                            ),
                        )
                    )

                # Phase 2: swap new runtimes in and close displaced warm runtimes
                # BEFORE inserting branch leases into pool.leases so slow cleanup
                # never eats into branch lease TTL.
                displaced_runtimes: list[
                    tuple[_HostedEnv, Any | None, tuple[Any, ...], Sandbox | None]
                ] = []
                async with self.pool.lock:
                    cur_parent = self.pool.leases.get(lease_id)
                    still_valid = (
                        not self.closed
                        and cur_parent is not None
                        and cur_parent.generation == parent_gen
                        and parent_entry.state is _EnvState.LEASED
                        and parent_entry.owner_lease_id == lease_id
                        and not (pending_fork is not None and pending_fork.cancelled)
                        and all(
                            b_entry.state is _EnvState.LEASED
                            and b_entry.owner_lease_id == b_lease_id
                            for b_lease_id, _, b_entry, _ in prepared_branches
                        )
                    )
                    if still_valid:
                        for b_lease_id, _, b_entry, b_rt in prepared_branches:
                            (
                                displaced_env,
                                displaced_layers,
                                displaced_sb,
                            ) = self.commit_env_runtime_locked(
                                b_entry,
                                env_obj=b_rt.env,
                                env_layers=b_rt.env_layers,
                                set_env=True,
                                sandbox=b_rt.sandbox,
                                sandbox_mode=b_rt.sandbox_mode,
                                sandbox_caps=b_rt.sandbox_caps,
                                set_sandbox=True,
                                sandbox_task=parent_options,
                                update_meta=False,
                            )
                            b_entry.is_forked = True
                            b_entry.step_count = parent_step_count
                            b_entry.last_options = (
                                dict(parent_options)
                                if parent_options is not None
                                else None
                            )
                            swapped_branches.append((b_lease_id, b_entry))
                            if displaced_env is not None or displaced_sb is not None:
                                displaced_runtimes.append(
                                    (
                                        b_entry,
                                        displaced_env,
                                        displaced_layers,
                                        displaced_sb,
                                    )
                                )
                        prepared_branches.clear()
                if not still_valid:
                    raise RPCError(
                        409,
                        f"Lease {lease_id!r} was cancelled or expired during fork.",
                    )

                if displaced_runtimes:
                    close_tasks = [
                        self.spawn_uncommitted_close(
                            d_entry,
                            env_obj=d_env,
                            env_layers=d_layers,
                            sandbox=d_sb,
                        )
                        for d_entry, d_env, d_layers, d_sb in displaced_runtimes
                    ]
                    await asyncio.gather(*(asyncio.shield(t) for t in close_tasks))

                # Phase 3: atomically publish branch leases with a fresh commit_ts
                # right before returning to the caller.
                branches_out: list[dict[str, Any]] = []
                async with self.pool.lock:
                    cur_parent = self.pool.leases.get(lease_id)
                    still_valid = (
                        not self.closed
                        and cur_parent is not None
                        and cur_parent.generation == parent_gen
                        and parent_entry.state is _EnvState.LEASED
                        and parent_entry.owner_lease_id == lease_id
                        and not (pending_fork is not None and pending_fork.cancelled)
                        and all(
                            b_entry.state is _EnvState.LEASED
                            and b_entry.owner_lease_id == b_lease_id
                            for b_lease_id, _, b_entry in branch_specs
                        )
                    )
                    if still_valid:
                        assert cur_parent is not None
                        commit_ts = time.monotonic()
                        cur_parent.last_heartbeat = commit_ts
                        for b_lease_id, b_gen, b_entry in branch_specs:
                            if (
                                pending_fork is not None
                                and self.pool.pending_forks.get(b_lease_id)
                                is pending_fork
                            ):
                                self.pool.pending_forks.pop(b_lease_id, None)
                            self.pool.leases[b_lease_id] = _LeaseRecord(
                                lease_id=b_lease_id,
                                env_index=b_entry.env_index,
                                generation=b_gen,
                                group_id=cur_parent.group_id,
                                last_heartbeat=commit_ts,
                            )
                            branches_out.append(
                                {
                                    "lease_id": b_lease_id,
                                    "env_index": b_entry.env_index,
                                    "num_envs": b_entry.num_envs,
                                }
                            )
                if not still_valid:
                    raise RPCError(
                        409,
                        f"Lease {lease_id!r} was cancelled or expired during fork.",
                    )
                return {"branches": branches_out}
            except BaseException:
                # Spawn non-cancellable per-entry cleanup tasks BEFORE unregistering
                # cur_task so concurrent branch releases see is_busy=True and cannot
                # mark any branch FREE while its uncommitted env/sandbox is still closing.
                cleanup_items = list(uncommitted_cleanup) + [
                    (b_entry, b_rt.env, b_rt.env_layers, b_rt.sandbox)
                    for _, _, b_entry, b_rt in prepared_branches
                ]
                uncommitted_cleanup.clear()
                prepared_branches.clear()
                close_tasks = [
                    self.spawn_uncommitted_close(
                        u_entry,
                        env_obj=u_env,
                        env_layers=u_layers,
                        sandbox=u_sb,
                    )
                    for u_entry, u_env, u_layers, u_sb in cleanup_items
                    if u_env is not None or u_sb is not None
                ]
                for _, _, b_entry in branch_specs:
                    b_entry.unregister_task(cur_task)
                swapped_snapshot = list(swapped_branches)
                specs_snapshot = list(branch_specs)

                async def _rollback_fork() -> None:
                    if close_tasks:
                        await asyncio.gather(*close_tasks, return_exceptions=True)
                    rb_work: list[_EnvTeardown] = []
                    swapped_set = {b_lid for b_lid, _ in swapped_snapshot}
                    async with self.pool.lock:
                        for b_lid, b_entry in swapped_snapshot:
                            if (
                                b_entry.state is _EnvState.LEASED
                                and b_entry.owner_lease_id == b_lid
                            ):
                                td = self.pool.detach_env_locked(
                                    b_entry,
                                    close_env=True,
                                    allow_recycle=False,
                                )
                                if td is not None:
                                    rb_work.append(td)
                        for b_lid, _, b_entry in specs_snapshot:
                            if b_lid in swapped_set:
                                continue
                            if (
                                b_entry.state is _EnvState.LEASED
                                and b_entry.owner_lease_id == b_lid
                            ):
                                td = self.pool.detach_env_locked(
                                    b_entry,
                                    close_env=False,
                                    allow_recycle=False,
                                )
                                if td is not None:
                                    rb_work.append(td)
                    if rb_work:
                        await self.finalize_detached_envs(rb_work)

                rb_task: asyncio.Task[None] = asyncio.create_task(_rollback_fork())
                self.pending_teardowns.add(rb_task)
                rb_task.add_done_callback(self.pending_teardowns.discard)
                await asyncio.shield(rb_task)
                raise
            finally:
                for _, _, b_entry in branch_specs:
                    b_entry.unregister_task(cur_task)

        try:
            return await self.run_env_op(
                lease_id, env_index, _op, require_env_ready=True
            )
        finally:
            if pending_fork is not None:
                for b_lid in pending_fork.branch_ids:
                    if self.pool.pending_forks.get(b_lid) is pending_fork:
                        self.pool.pending_forks.pop(b_lid, None)

    async def set_paused(
        self, lease_id: str, env_index: int | None, *, paused: bool
    ) -> dict[str, Any]:
        """Pause/offload or resume/onload the targeted hosted environment instances."""
        async with self.pool.lock:
            if env_index is not None or lease_id:
                candidates = self.pool.select_controlled_envs_locked(
                    lease_id, env_index
                )
            else:
                candidates = [
                    e
                    for e in self.pool.envs
                    if not e.is_releasing
                    and (
                        e.owner_lease_id is None or e.owner_lease_id in self.pool.leases
                    )
                ]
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
                        and lease_id
                        and entry.owner_lease_id != lease_id
                    ):
                        continue
                    if entry.owner_lease_id is not None:
                        if lease_id and entry.owner_lease_id != lease_id:
                            continue
                        if entry.owner_lease_id not in self.pool.leases:
                            continue
                    env_obj = entry.env
                    env_layers = entry.env_layers
                    sb = entry.sandbox
                    sb_mode = entry.sandbox_mode
                    sb_caps = entry.sandbox_caps
                    was_paused = entry.paused
                    if env_obj is None and sb is None:
                        continue

                async def _toggle(
                    _entry: _HostedEnv = entry,
                    _env_obj: Any = env_obj,
                    _env_layers: tuple[Any, ...] = env_layers,
                    _sb: Sandbox | None = sb,
                    _sb_mode: SandboxMode = sb_mode,
                    _sb_caps: SandboxCapabilities | None = sb_caps,
                    _was_paused: bool = was_paused,
                ) -> bool:
                    did_work = False
                    if (
                        _sb is not None
                        and _sb_mode is SandboxMode.HOST
                        and not isinstance(_sb, ProcessSandbox)
                        and _sb_caps is not None
                        and _sb_caps.supports_pause
                    ):
                        if paused:
                            await _sb.pause()
                        else:
                            await _sb.resume()
                        did_work = True
                    else:
                        if _env_obj is not None:
                            hook_fn = _EnvInspector.resolve_method(
                                _env_obj, hook_name, layers=_env_layers
                            )
                            if callable(hook_fn):
                                await _entry.call(hook_fn)
                                did_work = True
                        if (
                            _sb is not None
                            and _sb_mode is SandboxMode.INJECT
                            and _sb_caps is not None
                            and _sb_caps.supports_pause
                        ):
                            if paused:
                                await _sb.pause()
                            else:
                                await _sb.resume()
                            did_work = True
                    return did_work or (not paused and _was_paused)

                toggled = await self.pool.await_tracked_op(
                    entry, _toggle(), lease_id=lease_id or None
                )
                if toggled:
                    async with self.pool.lock:
                        if (
                            not entry.is_releasing
                            and entry.env is env_obj
                            and entry.sandbox is sb
                            and (entry.env is not None or entry.sandbox is not None)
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
        self.pool.leases.clear()

        for sb in self.warm_sandboxes:
            with contextlib.suppress(Exception):
                await sb.close()
        self.warm_sandboxes.clear()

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

"""Hosted environment state, ownership accounting, and resource pool for :class:`EnvServer`."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeVar

from rlinf.scheduler.connection.http import RPCError

from ..process import OffloadMode
from ..sandbox import Sandbox, SandboxCapabilities, SandboxMode
from .inspector import STOPPED_HTTP_STATUS, _EnvInspector

logger = logging.getLogger(__name__)

_ResultT = TypeVar("_ResultT")


class _EnvState(str, Enum):
    """Explicit lifecycle state for one hosted environment instance."""

    FREE = "free"
    LEASED = "leased"
    RELEASING = "releasing"


@dataclass
class _HostedEnv:
    """One hosted environment instance with dedicated thread affinity and explicit state."""

    env_index: int
    num_envs: int
    seed_offset: int
    total_num_processes: int
    device: Any = None
    env: Any = None
    env_layers: tuple[Any, ...] = ()
    sandbox: Sandbox | None = None
    sandbox_mode: SandboxMode = SandboxMode.NONE
    sandbox_caps: SandboxCapabilities | None = None
    executor: ThreadPoolExecutor | None = None
    state: _EnvState = _EnvState.FREE
    owner_lease_id: str | None = None
    step_count: int = 0
    _paused: bool = field(default=False, repr=False)
    last_options: dict[str, Any] | None = None
    sandbox_task: dict[str, Any] | None = None
    is_forked: bool = False
    op_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _active_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    _cleanup_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    _active_thread_futs: set[ConcurrentFuture[Any]] = field(default_factory=set)
    _idle_event: asyncio.Event | None = None

    @property
    def paused(self) -> bool:
        """Return whether this hosted environment is currently paused or offloaded."""
        if self.env is None and self.sandbox is None:
            return False
        proc_env = _EnvInspector.find_process_env(self.env, layers=self.env_layers)
        if (
            proc_env is not None
            and proc_env.offload_mode is OffloadMode.PROCESS_RESPAWN
        ):
            return proc_env.is_offloaded
        return self._paused

    @paused.setter
    def paused(self, value: bool) -> None:
        self._paused = bool(value)

    @property
    def exec_sandbox(self) -> Sandbox | None:
        """Injected command/file sandbox attached to this instance, if any."""
        return self.sandbox if self.sandbox_mode is SandboxMode.INJECT else None

    @property
    def host_sandbox(self) -> Sandbox | None:
        """Hosting sandbox owning this instance's runtime, if any."""
        return self.sandbox if self.sandbox_mode is SandboxMode.HOST else None

    @property
    def is_free(self) -> bool:
        """Return whether this instance is idle and available to claim."""
        return (
            self.state is _EnvState.FREE
            and not self.is_busy
            and not self.op_lock.locked()
        )

    @property
    def is_active(self) -> bool:
        """Return whether this instance is currently leased by a live client."""
        return self.state is _EnvState.LEASED and self.owner_lease_id is not None

    @property
    def is_releasing(self) -> bool:
        """Return whether this instance is currently detaching or tearing down."""
        return self.state is _EnvState.RELEASING

    @property
    def is_busy(self) -> bool:
        """Return whether any op, cleanup task, or OS worker thread is active on this env."""
        return bool(
            self._active_tasks or self._cleanup_tasks or self._active_thread_futs
        )

    def claim(self, lease_id: str) -> None:
        """Transition this hosted environment from ``FREE`` to ``LEASED``."""
        if not self.is_free:
            raise RuntimeError(
                f"Cannot claim env[{self.env_index}] in state {self.state.value!r}."
            )
        self.state = _EnvState.LEASED
        self.owner_lease_id = lease_id

    def _notify_idle_if_ready(self) -> None:
        if (
            not self._active_tasks
            and not self._cleanup_tasks
            and not self._active_thread_futs
            and self._idle_event is not None
        ):
            self._idle_event.set()

    def register_task(self, task: asyncio.Task[Any]) -> None:
        """Record an active child operation task running on this hosted environment."""
        self._active_tasks.add(task)
        if self._idle_event is not None:
            self._idle_event.clear()

    def unregister_task(self, task: asyncio.Task[Any]) -> None:
        """Remove a finished child operation task and notify waiters when idle."""
        self._active_tasks.discard(task)
        self._notify_idle_if_ready()

    def register_cleanup_task(self, task: asyncio.Task[Any]) -> None:
        """Record a non-cancellable cleanup task blocking reuse until completion."""
        self._cleanup_tasks.add(task)
        if self._idle_event is not None:
            self._idle_event.clear()

        def _done(done_task: asyncio.Task[Any]) -> None:
            self._cleanup_tasks.discard(done_task)
            self._notify_idle_if_ready()

        task.add_done_callback(_done)

    def active_tasks(self) -> list[asyncio.Task[Any]]:
        """Return a snapshot of active operation tasks on this hosted environment."""
        return list(self._active_tasks)

    def _on_thread_fut_done(self, fut: ConcurrentFuture[Any]) -> None:
        self._active_thread_futs.discard(fut)
        self._notify_idle_if_ready()

    async def wait_idle(self, timeout_s: float | None = None) -> bool:
        """Wait until all active operation tasks and executor OS threads have exited."""
        if not self.is_busy:
            return True
        if self._idle_event is None:
            self._idle_event = asyncio.Event()
        if not self.is_busy:
            self._idle_event.set()
            return True
        if timeout_s is None:
            await self._idle_event.wait()
            return True
        try:
            await asyncio.wait_for(self._idle_event.wait(), timeout=timeout_s)
            return True
        except asyncio.TimeoutError:
            return False

    def ensure_executor(self) -> ThreadPoolExecutor:
        """Lazily create this instance's dedicated single-thread executor."""
        if self.executor is None:
            dev = self.device
            self.executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"rlinf-env-{self.env_index}",
                initializer=_EnvInspector.set_thread_device,
                initargs=(dev,),
            )
        return self.executor

    def submit_sync(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> asyncio.Future[Any]:
        """Submit ``fn(*args, **kwargs)`` to this env's worker thread and track OS completion."""
        loop = asyncio.get_running_loop()
        executor = self.ensure_executor()
        cf = executor.submit(fn, *args, **kwargs)
        self._active_thread_futs.add(cf)
        if self._idle_event is not None:
            self._idle_event.clear()

        def _done(done_fut: ConcurrentFuture[Any]) -> None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._on_thread_fut_done, done_fut)

        cf.add_done_callback(_done)
        return asyncio.wrap_future(cf, loop=loop)

    async def call(
        self,
        fn: Callable[..., Any],
        *args: Any,
        out_of_band: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Invoke a sync, async, or awaitable-returning env callable with interrupt mapping."""
        try:
            if inspect.iscoroutinefunction(fn):
                return await fn(*args, **kwargs)
            if out_of_band:
                result = await asyncio.to_thread(fn, *args, **kwargs)
            else:
                result = await self.submit_sync(fn, *args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return result
        except KeyboardInterrupt as exc:
            raise RPCError(
                STOPPED_HTTP_STATUS,
                str(exc) or "Environment operation interrupted by cooperative stop.",
            ) from None

    async def run_sync(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run a synchronous callable on this env's executor with interrupt mapping."""
        try:
            return await self.submit_sync(fn, *args, **kwargs)
        except KeyboardInterrupt as exc:
            raise RPCError(
                STOPPED_HTTP_STATUS,
                str(exc) or "Environment operation interrupted by cooperative stop.",
            ) from None

    def shutdown_executor(self) -> None:
        """Shut down this instance's dedicated executor thread if initialized."""
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None


@dataclass(frozen=True)
class _EnvOpSnapshot:
    """Immutable runtime pointers captured under the pool lock for one active RPC."""

    entry: _HostedEnv
    generation: int
    env: Any | None
    env_layers: tuple[Any, ...]
    sandbox: Sandbox | None
    exec_sandbox: Sandbox | None


@dataclass(frozen=True)
class _EnvTeardown:
    """Detached env resources awaiting async teardown outside the pool lock."""

    entry: _HostedEnv
    env_to_release: Any | None = None
    offloaded_proc_to_clear: Any | None = None
    env_to_close: Any | None = None
    env_layers: tuple[Any, ...] = ()
    sandbox: Sandbox | None = None
    sandbox_mode: SandboxMode = SandboxMode.NONE
    can_recycle: bool = False
    tasks_to_cancel: tuple[asyncio.Task[Any], ...] = ()


@dataclass
class _LeaseRecord:
    """Active client ownership record binding one ``lease_id`` to one hosted env instance."""

    lease_id: str
    env_index: int
    generation: int = 0
    group_id: str | None = None
    last_heartbeat: float = field(default_factory=time.monotonic)


@dataclass
class _PendingFork:
    """In-flight fork request whose branch IDs may be released before claim."""

    branch_ids: tuple[str, ...]
    cancelled: bool = False


class EnvPool:
    """Single-owner pool tracking hosted env instances, ownership records, and expiry."""

    CANCELLED_GROUP_TTL_S: float = 60.0
    MAX_CANCELLED_GROUPS: int = 4096

    def __init__(
        self,
        *,
        name: str,
        manifest_physical: bool,
        lease_ttl_s: float | None = None,
    ) -> None:
        self.name: str = name
        self.manifest_physical: bool = manifest_physical
        self.lease_ttl_s: float | None = lease_ttl_s

        self.lock: asyncio.Lock = asyncio.Lock()
        self.envs: list[_HostedEnv] = []
        self.leases: dict[str, _LeaseRecord] = {}
        self.cancelled_groups: dict[str, float] = {}
        self.pending_forks: dict[str, _PendingFork] = {}
        self.lease_gen: int = 0
        self.server_cancelled_tasks: set[asyncio.Task[Any]] = set()
        self.reaper_task: asyncio.Task[None] | None = None
        self.closed: bool = False

    def init_envs(
        self,
        env_sizes: tuple[int, ...],
        env_devices: list[Any],
        *,
        seed_offset: int,
        total_num_processes: int,
    ) -> None:
        """Populate hosted env entries matching ``env_sizes`` and per-instance devices."""
        self.envs = [
            _HostedEnv(
                env_index=idx,
                num_envs=size,
                seed_offset=seed_offset + idx,
                total_num_processes=total_num_processes,
                device=env_devices[idx % len(env_devices)],
            )
            for idx, size in enumerate(env_sizes)
        ]

    def env_descriptors(self) -> list[dict[str, Any]]:
        """Return ordered environment discovery records for hosted instances in this pool."""
        return [
            {
                "env_index": entry.env_index,
                "global_index": entry.env_index,
                "num_envs": entry.num_envs,
                "seed_offset": entry.seed_offset,
                "total_num_processes": entry.total_num_processes,
                **({"device": str(entry.device)} if entry.device is not None else {}),
            }
            for entry in self.envs
        ]

    def health_summary(self) -> dict[str, int]:
        """Return live instance counts for ``GET /health``."""
        return {
            "active_envs": sum(1 for e in self.envs if e.is_active),
            "free_envs": sum(1 for e in self.envs if e.is_free),
            "unhealthy_envs": sum(
                1
                for e in self.envs
                if e.env is not None
                and _EnvInspector.is_unhealthy_process_env(e.env, layers=e.env_layers)
            ),
            "paused_envs": sum(1 for e in self.envs if e.paused),
        }

    def parse_lease_request(
        self, payload: Any
    ) -> tuple[dict[str, Any], str, int | None]:
        """Parse ``body``, ``lease_id``, and validated optional ``env_index``."""
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        raw_idx = body.get("env_index")
        if raw_idx is None:
            return body, lease_id, None
        if isinstance(raw_idx, bool):
            raise RPCError(400, f"Expected integer env_index, got {raw_idx!r}.")
        try:
            env_index = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise RPCError(
                400, f"Expected integer env_index, got {raw_idx!r}."
            ) from exc
        if env_index < 0 or env_index >= len(self.envs):
            raise RPCError(
                400,
                f"env_index {env_index} out of range [0, {len(self.envs)}).",
            )
        return body, lease_id, env_index

    def resolve_owned_env_locked(
        self, lease_id: str, env_index: int | None
    ) -> tuple[_LeaseRecord, _HostedEnv, bool]:
        """Validate ``lease_id`` ownership under ``lock`` and return ``(record, entry, created)``."""
        if not lease_id:
            raise RPCError(400, "Missing 'lease_id' in request.")
        created_lease = False
        rec = self.leases.get(lease_id)
        if rec is None:
            if env_index is not None and 0 <= env_index < len(self.envs):
                entry = self.envs[env_index]
                if entry.env is None and entry.sandbox is None:
                    raise RPCError(
                        404,
                        f"Environment index {env_index} is not initialized; call reset() first.",
                    )
                if entry.is_free:
                    self.lease_gen += 1
                    entry.claim(lease_id)
                    rec = _LeaseRecord(
                        lease_id=lease_id,
                        env_index=env_index,
                        generation=self.lease_gen,
                    )
                    self.leases[lease_id] = rec
                    created_lease = True
                else:
                    raise RPCError(
                        409,
                        f"Environment index {env_index} is currently owned by another active lease.",
                    )
            else:
                raise RPCError(
                    404,
                    f"Lease {lease_id!r} is not active; call reset() first.",
                )
        rec.last_heartbeat = time.monotonic()
        if env_index is not None and env_index != rec.env_index:
            raise RPCError(
                409,
                f"Lease {lease_id!r} does not own environment index {env_index}.",
            )
        return rec, self.envs[rec.env_index], created_lease

    def claim_for_reset_locked(
        self,
        lease_id: str,
        env_index: int | None,
        *,
        group_id: Any,
    ) -> tuple[_LeaseRecord, _HostedEnv, bool]:
        """Claim or validate ownership for ``/reset`` under ``lock``."""
        created_lease = False
        if group_id is not None:
            gid_str = str(group_id)
            cancelled_at = self.cancelled_groups.get(gid_str)
            if cancelled_at is not None:
                if time.monotonic() - cancelled_at < self.CANCELLED_GROUP_TTL_S:
                    raise RPCError(
                        410,
                        f"Group {gid_str!r} was cancelled; rejecting late /reset.",
                    )
                self.cancelled_groups.pop(gid_str, None)

        existing = self.leases.get(lease_id)
        if existing is not None:
            if env_index is not None and existing.env_index != env_index:
                raise RPCError(
                    409,
                    f"Lease {lease_id!r} already owns environment "
                    f"{existing.env_index}, cannot switch to {env_index}.",
                )
            existing.last_heartbeat = time.monotonic()
            if group_id is not None:
                existing.group_id = str(group_id)
        else:
            if env_index is not None:
                candidate = self.envs[env_index]
                if not candidate.is_free:
                    raise RPCError(
                        409,
                        f"Environment index {env_index} is already leased by another client.",
                    )
                chosen_idx = env_index
            else:
                free_ids = [e.env_index for e in self.envs if e.is_free]
                if not free_ids:
                    raise RPCError(
                        409,
                        f"Requested 1 env but 0 of {len(self.envs)} are free.",
                    )
                chosen_idx = free_ids[0]

            self.envs[chosen_idx].claim(lease_id)
            created_lease = True
            self.lease_gen += 1
            existing = _LeaseRecord(
                lease_id=lease_id,
                env_index=chosen_idx,
                generation=self.lease_gen,
                group_id=str(group_id) if group_id is not None else None,
            )
            self.leases[lease_id] = existing
        return existing, self.envs[existing.env_index], created_lease

    def select_controlled_envs_locked(
        self,
        lease_id: str,
        env_index: int | None,
        *,
        allow_releasing: bool = False,
    ) -> list[_HostedEnv]:
        """Resolve hosted envs for ``/stop`` or ``/close_env`` while enforcing ownership."""
        if env_index is not None:
            idx = int(env_index)
            if idx < 0 or idx >= len(self.envs):
                raise RPCError(
                    400,
                    f"env_index {idx} out of range [0, {len(self.envs)}).",
                )
            entry = self.envs[idx]
            if (not allow_releasing and entry.is_releasing) or (
                entry.owner_lease_id is not None and entry.owner_lease_id != lease_id
            ):
                raise RPCError(
                    409,
                    f"Environment index {idx} is owned by another active lease.",
                )
            return [entry]
        rec = self.leases.get(lease_id)
        if rec is None:
            return []
        return [self.envs[rec.env_index]]

    def detach_env_locked(
        self,
        entry: _HostedEnv,
        *,
        close_env: bool,
        release_env: bool = False,
        allow_recycle: bool,
        sandbox_requires_task_start: bool,
    ) -> _EnvTeardown | None:
        """Detach ``entry`` ownership and resources synchronously under ``lock``.

        Transitions ``entry.state`` to ``RELEASING`` whenever active work or async
        teardown exists so no new client can claim the instance until it is truly idle.
        """
        if entry.state is _EnvState.RELEASING:
            return None
        was_forked = entry.is_forked
        entry.owner_lease_id = None
        entry.step_count = 0
        entry.last_options = None
        entry.sandbox_task = None
        entry.is_forked = False

        tasks_to_cancel = entry.active_tasks()
        self.server_cancelled_tasks.update(tasks_to_cancel)
        env_layers = entry.env_layers
        env_to_close = entry.env if close_env else None
        proc_env = (
            _EnvInspector.find_process_env(entry.env, layers=env_layers)
            if entry.env is not None
            else None
        )
        is_offloaded_proc = proc_env is not None and proc_env.is_offloaded
        offloaded_proc_to_clear = (
            proc_env if (release_env and not close_env and is_offloaded_proc) else None
        )
        env_to_release = (
            entry.env
            if (
                release_env
                and not close_env
                and not is_offloaded_proc
                and entry.env is not None
                and _EnvInspector.has_custom_on_release(entry.env, layers=env_layers)
            )
            else None
        )
        if close_env:
            entry.env = None
            entry.env_layers = ()
        # Hosting sandboxes share entry.env's lifetime; keep them attached while
        # the hosted instance stays warm across leases and detach only on close.
        detach_sb = entry.sandbox is not None and (
            close_env or entry.sandbox_mode is SandboxMode.INJECT
        )
        sb = entry.sandbox if detach_sb else None
        sb_mode: SandboxMode = entry.sandbox_mode if detach_sb else SandboxMode.NONE
        if detach_sb:
            entry.sandbox = None
            entry.sandbox_mode = SandboxMode.NONE
            entry.sandbox_caps = None
        if close_env or detach_sb:
            entry.paused = False
        can_recycle = (
            allow_recycle
            and sb_mode is SandboxMode.INJECT
            and not was_forked
            and not sandbox_requires_task_start
        )
        if (
            env_to_release is None
            and offloaded_proc_to_clear is None
            and env_to_close is None
            and sb is None
            and not tasks_to_cancel
            and not entry.is_busy
        ):
            entry.state = _EnvState.FREE
            return None
        entry.state = _EnvState.RELEASING
        return _EnvTeardown(
            entry=entry,
            env_to_release=env_to_release,
            offloaded_proc_to_clear=offloaded_proc_to_clear,
            env_to_close=env_to_close,
            env_layers=env_layers,
            sandbox=sb,
            sandbox_mode=sb_mode,
            can_recycle=can_recycle,
            tasks_to_cancel=tuple(tasks_to_cancel),
        )

    def detach_lease_locked(
        self,
        lease_id: str,
        *,
        sandbox_requires_task_start: bool,
    ) -> tuple[int, list[_EnvTeardown]]:
        """Detach ``lease_id`` (active lease or pending fork claim) under ``lock``."""
        pending_fork = self.pending_forks.pop(lease_id, None)
        if pending_fork is not None:
            pending_fork.cancelled = True

        record = self.leases.pop(lease_id, None)
        if record is not None:
            entry = self.envs[record.env_index]
            if entry.owner_lease_id != lease_id:
                return (1 if pending_fork is not None else 0), []
        else:
            matched = next(
                (
                    e
                    for e in self.envs
                    if e.state is _EnvState.LEASED and e.owner_lease_id == lease_id
                ),
                None,
            )
            if matched is None:
                return (1 if pending_fork is not None else 0), []
            entry = matched

        proc_env = (
            _EnvInspector.find_process_env(entry.env, layers=entry.env_layers)
            if entry.env is not None
            else None
        )
        is_physical = entry.env is not None and (
            self.manifest_physical
            or _EnvInspector.is_physical(entry.env, layers=entry.env_layers)
        )
        # Retire on lease end whenever the instance cannot safely stay warm:
        # exec sandboxes, forked branches, physical hardware, busy cooperative-stop
        # instances (so Phase 1 interrupts them cleanly), or unhealthy ProcessEnvs.
        has_busy_stop = (
            entry.is_busy
            and entry.env is not None
            and callable(
                _EnvInspector.resolve_method(
                    entry.env, "request_stop", layers=entry.env_layers
                )
            )
        )
        should_close_env = (
            entry.exec_sandbox is not None
            or entry.is_forked
            or is_physical
            or has_busy_stop
            or (proc_env is not None and not proc_env.is_healthy)
        )
        td = self.detach_env_locked(
            entry,
            close_env=should_close_env,
            release_env=not should_close_env,
            allow_recycle=True,
            sandbox_requires_task_start=sandbox_requires_task_start,
        )
        return 1, ([td] if td is not None else [])

    def detach_group_locked(
        self,
        group_id: str,
        *,
        sandbox_requires_task_start: bool,
    ) -> tuple[int, list[_EnvTeardown]]:
        """Record a cancelled-group tombstone and detach all active leases in ``group_id``."""
        now = time.monotonic()
        self.cancelled_groups.pop(group_id, None)
        self.cancelled_groups[group_id] = now
        if len(self.cancelled_groups) > self.MAX_CANCELLED_GROUPS:
            cutoff = now - self.CANCELLED_GROUP_TTL_S
            while self.cancelled_groups:
                oldest_gid, oldest_ts = next(iter(self.cancelled_groups.items()))
                if (
                    oldest_ts <= cutoff
                    or len(self.cancelled_groups) > self.MAX_CANCELLED_GROUPS
                ):
                    self.cancelled_groups.pop(oldest_gid, None)
                else:
                    break
        matching = [lid for lid, rec in self.leases.items() if rec.group_id == group_id]
        cancelled = 0
        cancel_work: list[_EnvTeardown] = []
        for lid in matching:
            rel, work = self.detach_lease_locked(
                lid,
                sandbox_requires_task_start=sandbox_requires_task_start,
            )
            cancelled += rel
            cancel_work.extend(work)
        return cancelled, cancel_work

    def detach_all_locked(
        self, *, sandbox_requires_task_start: bool
    ) -> list[_EnvTeardown]:
        """Cancel pending forks and detach every hosted env instance for shutdown."""
        for pf in self.pending_forks.values():
            pf.cancelled = True
        self.pending_forks.clear()
        close_work: list[_EnvTeardown] = []
        for entry in self.envs:
            td = self.detach_env_locked(
                entry,
                close_env=True,
                allow_recycle=False,
                sandbox_requires_task_start=sandbox_requires_task_start,
            )
            if td is not None:
                close_work.append(td)
        return close_work

    def heartbeat_locked(self, lease_id: str) -> bool:
        """Refresh ``last_heartbeat`` for an active ``lease_id`` under ``lock``."""
        rec = self.leases.get(lease_id)
        if rec is None:
            return False
        rec.last_heartbeat = time.monotonic()
        return True

    async def await_tracked_op(
        self,
        entry: _HostedEnv,
        coro: Awaitable[_ResultT],
        *,
        lease_id: str | None = None,
        cancelled_status: int = 409,
    ) -> _ResultT:
        """Run ``coro`` in a tracked child task so server teardown cancels only this op."""
        op_task: asyncio.Task[_ResultT] = asyncio.create_task(coro)  # type: ignore[arg-type]
        entry.register_task(op_task)
        try:
            return await op_task
        except asyncio.CancelledError:
            server_cancelled = op_task in self.server_cancelled_tasks
            if not op_task.done():
                op_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.shield(op_task)
            if server_cancelled:
                detail = (
                    f"Lease {lease_id!r} was cancelled or released while operation was running."
                    if lease_id
                    else f"Environment index {entry.env_index} was released while operation was running."
                )
                raise RPCError(cancelled_status, detail) from None
            raise
        finally:
            self.server_cancelled_tasks.discard(op_task)
            entry.unregister_task(op_task)

    def start_reaper(
        self,
        *,
        sandbox_requires_task_start: Callable[[], bool],
        on_expired: Callable[[_EnvTeardown], Any],
    ) -> None:
        """Start the background expiry loop when ``lease_ttl_s`` is configured."""
        if self.lease_ttl_s is None:
            return
        self.reaper_task = asyncio.create_task(
            self._reap_expired_leases_loop(
                sandbox_requires_task_start=sandbox_requires_task_start,
                on_expired=on_expired,
            )
        )

    async def stop_reaper(self) -> None:
        """Cancel and await the background expiry loop if running."""
        if self.reaper_task is not None:
            self.reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.reaper_task
            self.reaper_task = None

    async def _reap_expired_leases_loop(
        self,
        *,
        sandbox_requires_task_start: Callable[[], bool],
        on_expired: Callable[[_EnvTeardown], Any],
    ) -> None:
        ttl = self.lease_ttl_s
        if ttl is None:
            return
        interval = max(0.2, min(5.0, ttl / 3.0))
        while not self.closed:
            await asyncio.sleep(interval)
            now = time.monotonic()
            reap_work: list[_EnvTeardown] = []
            async with self.lock:
                expired = [
                    lid
                    for lid, rec in self.leases.items()
                    if (now - rec.last_heartbeat) > ttl
                ]
                for lid in expired:
                    logger.warning(
                        "EnvServer(%s) reaping expired lease %r after %.1fs idle",
                        self.name,
                        lid,
                        ttl,
                    )
                    _, work = self.detach_lease_locked(
                        lid,
                        sandbox_requires_task_start=sandbox_requires_task_start(),
                    )
                    reap_work.extend(work)
            for td in reap_work:
                on_expired(td)

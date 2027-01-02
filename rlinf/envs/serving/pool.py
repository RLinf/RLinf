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
from collections.abc import Awaitable, Callable, Mapping, Sequence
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

ALLOCATION_NOT_FOUND_CODE = "allocation_not_found"

_ResultT = TypeVar("_ResultT")


class _EnvState(str, Enum):
    """Explicit lifecycle state for one hosted environment instance."""

    FREE = "free"
    ALLOCATED = "allocated"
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
    cached_tools: tuple[dict[str, Any], ...] | None = None
    sandboxes: dict[str, Sandbox] = field(default_factory=dict)
    sandbox_mode: SandboxMode = SandboxMode.NONE
    sandbox_caps_map: dict[str, SandboxCapabilities] = field(default_factory=dict)
    executor: ThreadPoolExecutor | None = None
    state: _EnvState = _EnvState.FREE
    owners: set[str] = field(default_factory=set)
    step_count: int = 0
    _paused: bool = field(default=False, repr=False)
    last_options: dict[str, Any] | None = None
    sandbox_task: dict[str, Any] | None = None
    is_forked: bool = False
    op_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _active_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    _client_tasks: dict[str, set[asyncio.Task[Any]]] = field(default_factory=dict)
    _cleanup_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    _active_thread_futs: set[ConcurrentFuture[Any]] = field(default_factory=set)
    _idle_event: asyncio.Event | None = None

    @property
    def paused(self) -> bool:
        """Return whether this hosted environment is currently paused or offloaded."""
        if self.env is None and not self.sandboxes:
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
    def exec_sandboxes(self) -> dict[str, Sandbox]:
        """Injected command/file sandboxes attached to this instance."""
        return dict(self.sandboxes) if self.sandbox_mode is SandboxMode.INJECT else {}

    @property
    def is_free(self) -> bool:
        """Return whether this instance has no active owners or pending work."""
        return (
            self.state is _EnvState.FREE
            and not self.owners
            and not self.is_busy
            and not self.op_lock.locked()
        )

    @property
    def is_active(self) -> bool:
        """Return whether at least one live client owns this instance."""
        return bool(self.owners) and not self.is_releasing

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

    def add_owner(self, client_id: str) -> None:
        """Record ``client_id`` as an active owner of this hosted environment."""
        if self.is_releasing:
            raise RuntimeError(
                f"Cannot allocate env[{self.env_index}] in state {self.state.value!r}."
            )
        self.owners.add(client_id)
        self.state = _EnvState.ALLOCATED

    def _notify_idle_if_ready(self) -> None:
        if not self.is_busy and self._idle_event is not None:
            self._idle_event.set()

    def register_task(
        self, task: asyncio.Task[Any], *, client_id: str | None = None
    ) -> None:
        """Record an active child operation task running on this hosted environment."""
        self._active_tasks.add(task)
        if client_id:
            self._client_tasks.setdefault(client_id, set()).add(task)
        if self._idle_event is not None:
            self._idle_event.clear()

    def unregister_task(
        self, task: asyncio.Task[Any], *, client_id: str | None = None
    ) -> None:
        """Remove a finished child operation task and notify waiters when idle."""
        self._active_tasks.discard(task)
        if client_id:
            tasks = self._client_tasks.get(client_id)
            if tasks is not None:
                tasks.discard(task)
                if not tasks:
                    self._client_tasks.pop(client_id, None)
        self._notify_idle_if_ready()

    def pop_client_tasks(self, client_id: str) -> list[asyncio.Task[Any]]:
        """Detach and return active operation tasks belonging to ``client_id``."""
        return list(self._client_tasks.pop(client_id, ()))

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


@dataclass
class _Allocation:
    """Active client ownership record binding one ``client_id`` to one hosted env instance."""

    client_id: str
    env_index: int
    group_id: str | None = None
    last_heartbeat: float = field(default_factory=time.monotonic)
    ephemeral: bool = False


@dataclass(frozen=True)
class _EnvOpSnapshot:
    """Immutable runtime pointers captured under the pool lock for one active RPC."""

    entry: _HostedEnv
    allocation: _Allocation
    env: Any | None
    env_layers: tuple[Any, ...]
    sandboxes: dict[str, Sandbox] = field(default_factory=dict)
    sandbox_mode: SandboxMode = SandboxMode.NONE
    exec_sandboxes: dict[str, Sandbox] = field(default_factory=dict)

    def resolve_exec_sandbox(self, role: str | None = None) -> Sandbox:
        """Resolve a target exec sandbox by role name or sole-sandbox default."""
        if not self.exec_sandboxes:
            raise RPCError(
                400,
                f"Environment index {self.entry.env_index} has no attached sandbox.",
            )
        if role is not None:
            target = self.exec_sandboxes.get(role)
            if target is None:
                raise RPCError(
                    400,
                    f"Unknown sandbox role {role!r} on environment index "
                    f"{self.entry.env_index}; available roles: {sorted(self.exec_sandboxes)}.",
                )
            return target
        if len(self.exec_sandboxes) == 1:
            return next(iter(self.exec_sandboxes.values()))
        raise RPCError(
            400,
            f"Environment index {self.entry.env_index} has multiple sandboxes "
            f"({sorted(self.exec_sandboxes)}); pass sandbox='<role>' explicitly.",
        )


@dataclass(frozen=True)
class _EnvTeardown:
    """Detached env resources awaiting async teardown outside the pool lock."""

    entry: _HostedEnv
    env_to_release: Any | None = None
    offloaded_proc_to_clear: Any | None = None
    env_to_close: Any | None = None
    env_layers: tuple[Any, ...] = ()
    sandboxes: dict[str, Sandbox] = field(default_factory=dict)
    sandbox_mode: SandboxMode = SandboxMode.NONE
    can_recycle: bool = False
    tasks_to_cancel: tuple[asyncio.Task[Any], ...] = ()


class EnvPool:
    """Single-owner pool tracking hosted env instances, allocations, and idle reclamation."""

    CANCELLED_GROUP_TTL_S: float = 60.0
    MAX_CANCELLED_GROUPS: int = 4096

    def __init__(
        self,
        *,
        name: str,
        manifest_physical: bool,
        max_clients: int | None = None,
        idle_timeout_s: float | None = None,
    ) -> None:
        self.name: str = name
        self.manifest_physical: bool = manifest_physical
        self.max_clients: int | None = max_clients
        self.idle_timeout_s: float | None = idle_timeout_s

        self.lock: asyncio.Lock = asyncio.Lock()
        self.envs: list[_HostedEnv] = []
        self.allocations: dict[str, _Allocation] = {}
        self.cancelled_groups: dict[str, float] = {}
        self.server_cancelled_tasks: set[asyncio.Task[Any]] = set()
        self.reaper_task: asyncio.Task[None] | None = None
        self.closed: bool = False
        self.on_entry_freed: Callable[[], None] | None = None

    @property
    def is_shared(self) -> bool:
        """Whether each hosted instance may serve multiple concurrent clients."""
        return self.max_clients != 1

    @property
    def is_exclusive(self) -> bool:
        """Whether each hosted instance is restricted to one exclusive client."""
        return self.max_clients == 1

    def entry_has_capacity(self, entry: _HostedEnv) -> bool:
        """Return whether ``entry`` can accept another client allocation."""
        if self.is_exclusive:
            return entry.is_free
        if entry.is_releasing:
            return False
        return self.max_clients is None or len(entry.owners) < self.max_clients

    def mark_entry_free_locked(self, entry: _HostedEnv) -> None:
        """Transition ``entry`` to ``FREE`` under ``lock`` and notify any listener."""
        entry.state = _EnvState.FREE
        if self.on_entry_freed is not None:
            self.on_entry_freed()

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
            "free_envs": sum(1 for e in self.envs if self.entry_has_capacity(e)),
            "unhealthy_envs": sum(
                1
                for e in self.envs
                if e.env is not None
                and _EnvInspector.is_unhealthy_process_env(e.env, layers=e.env_layers)
            ),
            "paused_envs": sum(1 for e in self.envs if e.paused),
        }

    def validate_env_index(self, raw_idx: Any) -> int:
        """Validate and convert an ``env_index`` field against hosted pool bounds."""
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
        return env_index

    def parse_client_request(
        self, payload: Any
    ) -> tuple[dict[str, Any], str, int | None]:
        """Parse ``body``, ``client_id``, and validated optional ``env_index``."""
        body = dict(payload) if isinstance(payload, Mapping) else {}
        client_id = str(body.get("client_id") or "")
        raw_idx = body.get("env_index")
        if raw_idx is None:
            return body, client_id, None
        return body, client_id, self.validate_env_index(raw_idx)

    def check_cancelled_group_locked(
        self, group_id: Any, *, op_name: str
    ) -> str | None:
        """Validate ``group_id`` against recent ``cancel_group`` tombstones under ``lock``."""
        if group_id is None:
            return None
        gid_str = str(group_id)
        cancelled_at = self.cancelled_groups.get(gid_str)
        if cancelled_at is not None:
            if time.monotonic() - cancelled_at < self.CANCELLED_GROUP_TTL_S:
                raise RPCError(
                    410,
                    f"Group {gid_str!r} was cancelled; rejecting late {op_name}.",
                )
            self.cancelled_groups.pop(gid_str, None)
        return gid_str

    def is_allocation_live_locked(self, alloc: _Allocation, entry: _HostedEnv) -> bool:
        """Return whether ``alloc`` is still an active ownership record on ``entry``."""
        return (
            self.allocations.get(alloc.client_id) is alloc
            and not entry.is_releasing
            and alloc.client_id in entry.owners
        )

    def allocate_locked(
        self,
        client_id: str,
        env_index: int | None = None,
        *,
        group_id: Any = None,
        require_initialized: bool = False,
        ephemeral: bool = False,
    ) -> tuple[_Allocation, _HostedEnv]:
        """Allocate or confirm one hosted environment for ``client_id`` under ``lock``."""
        if self.closed:
            raise RPCError(503, f"EnvServer({self.name}) is closing.")
        if not client_id:
            raise RPCError(400, "Missing 'client_id' in /allocate request.")
        gid_str = self.check_cancelled_group_locked(group_id, op_name="/allocate")

        existing = self.allocations.get(client_id)
        if existing is not None:
            if env_index is not None and existing.env_index != env_index:
                raise RPCError(
                    409,
                    f"Client {client_id!r} already owns environment "
                    f"{existing.env_index}, cannot switch to {env_index}.",
                )
            entry = self.envs[existing.env_index]
            if require_initialized and entry.env is None and not entry.sandboxes:
                raise RPCError(
                    404,
                    f"Environment index {entry.env_index} is not initialized; "
                    "call reset() first.",
                )
            existing.last_heartbeat = time.monotonic()
            if gid_str is not None:
                existing.group_id = gid_str
            return existing, entry

        if env_index is not None:
            candidate = self.envs[env_index]
            if not self.entry_has_capacity(candidate):
                raise RPCError(
                    409,
                    f"Environment index {env_index} is already at client capacity.",
                )
            if (
                require_initialized
                and candidate.env is None
                and not candidate.sandboxes
            ):
                raise RPCError(
                    404,
                    f"Environment index {env_index} is not initialized; call reset() first.",
                )
            chosen = candidate
        else:
            eligible = [e for e in self.envs if self.entry_has_capacity(e)]
            if require_initialized:
                ready_eligible = [
                    e for e in eligible if e.env is not None or bool(e.sandboxes)
                ]
                if not ready_eligible:
                    if not eligible:
                        raise RPCError(
                            409,
                            f"Requested 1 env but 0 of {len(self.envs)} are free.",
                        )
                    raise RPCError(
                        404,
                        "No initialized environment available; call reset() first.",
                    )
                chosen = min(ready_eligible, key=lambda e: (len(e.owners), e.env_index))
            else:
                if not eligible:
                    raise RPCError(
                        409,
                        f"Requested 1 env but 0 of {len(self.envs)} are free.",
                    )
                chosen = min(eligible, key=lambda e: (len(e.owners), e.env_index))

        chosen.add_owner(client_id)
        alloc = _Allocation(
            client_id=client_id,
            env_index=chosen.env_index,
            group_id=gid_str,
            ephemeral=ephemeral,
        )
        self.allocations[client_id] = alloc
        return alloc, chosen

    def allocate_batch_locked(
        self,
        client_ids: Sequence[str],
        *,
        source_client_id: str | None = None,
        source_env_index: int | None = None,
        group_id: Any = None,
    ) -> list[tuple[_Allocation, _HostedEnv]]:
        """Atomically allocate one free instance per entry in ``client_ids`` under ``lock``."""
        if self.closed:
            raise RPCError(503, f"EnvServer({self.name}) is closing.")
        if not client_ids:
            raise RPCError(400, "Expected non-empty 'client_ids' in /allocate request.")
        normalized_ids = [str(cid) for cid in client_ids]
        if any(not cid for cid in normalized_ids) or len(set(normalized_ids)) != len(
            normalized_ids
        ):
            raise RPCError(
                400,
                f"Expected unique non-empty client_ids, got {list(client_ids)!r}.",
            )
        for cid in normalized_ids:
            if cid in self.allocations:
                raise RPCError(409, f"Client {cid!r} is already allocated.")

        effective_group_id = group_id
        effective_match_num_envs: int | None = None
        if source_client_id is not None:
            if self.is_shared:
                raise RPCError(400, f"Cannot fork shared environment {self.name!r}.")
            source_alloc, source_entry = self.resolve_allocated_env_locked(
                source_client_id, source_env_index
            )
            if source_entry.env is None:
                raise RPCError(
                    409,
                    f"Cannot fork environment index {source_entry.env_index}: "
                    "reset/initialization has not completed yet.",
                )
            if self.manifest_physical or _EnvInspector.is_physical(
                source_entry.env, layers=source_entry.env_layers
            ):
                raise RPCError(
                    400,
                    f"Cannot fork physical environment {self.name!r}.",
                )
            if effective_group_id is None:
                effective_group_id = source_alloc.group_id
            effective_match_num_envs = source_entry.num_envs

        gid_str = self.check_cancelled_group_locked(
            effective_group_id, op_name="/allocate"
        )
        free_entries = [
            e
            for e in self.envs
            if self.entry_has_capacity(e)
            and (
                effective_match_num_envs is None
                or e.num_envs == effective_match_num_envs
            )
        ]
        count = len(normalized_ids)
        if self.is_exclusive and len(free_entries) < count:
            if effective_match_num_envs is not None:
                raise RPCError(
                    409,
                    f"Cannot allocate {count} env(s) with num_envs="
                    f"{effective_match_num_envs}: only {len(free_entries)} "
                    "matching env instance(s) are free.",
                )
            raise RPCError(
                409,
                f"Requested {count} env(s) but only {len(free_entries)} of "
                f"{len(self.envs)} are free.",
            )
        if self.max_clients is not None:
            available = sum(self.max_clients - len(e.owners) for e in free_entries)
            if available < count:
                raise RPCError(
                    409,
                    f"Requested {count} env(s) exceeds available instance client "
                    f"capacity ({available}).",
                )
        elif not free_entries:
            raise RPCError(409, f"Requested {count} env(s) but 0 are available.")

        now = time.monotonic()
        allocated: list[tuple[_Allocation, _HostedEnv]] = []
        for cid in normalized_ids:
            entry = min(
                (e for e in free_entries if self.entry_has_capacity(e)),
                key=lambda e: (len(e.owners), e.env_index),
            )
            entry.add_owner(cid)
            alloc = _Allocation(
                client_id=cid,
                env_index=entry.env_index,
                group_id=gid_str,
                last_heartbeat=now,
            )
            self.allocations[cid] = alloc
            allocated.append((alloc, entry))
        return allocated

    def resolve_allocated_env_locked(
        self, client_id: str, env_index: int | None
    ) -> tuple[_Allocation, _HostedEnv]:
        """Validate existing ``client_id`` ownership under ``lock`` without implicit allocation."""
        if not client_id:
            raise RPCError(400, "Missing 'client_id' in request.")
        alloc = self.allocations.get(client_id)
        if alloc is None:
            raise RPCError(
                404,
                f"Client {client_id!r} has no active allocation; "
                "call allocate() or reset() first.",
                code=ALLOCATION_NOT_FOUND_CODE,
            )
        if env_index is not None and env_index != alloc.env_index:
            raise RPCError(
                409,
                f"Client {client_id!r} does not own environment index {env_index}.",
            )
        alloc.last_heartbeat = time.monotonic()
        return alloc, self.envs[alloc.env_index]

    def select_controlled_envs_locked(
        self,
        client_id: str,
        env_index: int | None,
        *,
        allow_releasing: bool = False,
    ) -> list[_HostedEnv]:
        """Resolve hosted envs for ``/stop``, ``/close_env``, or ``/pause`` while enforcing ownership."""
        if env_index is not None:
            idx = int(env_index)
            if idx < 0 or idx >= len(self.envs):
                raise RPCError(
                    400,
                    f"env_index {idx} out of range [0, {len(self.envs)}).",
                )
            entry = self.envs[idx]
            if (not allow_releasing and entry.is_releasing) or any(
                owner != client_id for owner in entry.owners
            ):
                raise RPCError(
                    409,
                    f"Environment index {idx} is allocated to another client.",
                )
            return [entry]
        alloc = self.allocations.get(client_id)
        if alloc is None:
            return []
        return [self.envs[alloc.env_index]]

    def detach_env_locked(
        self,
        entry: _HostedEnv,
        *,
        close_env: bool,
        release_env: bool = False,
        allow_recycle: bool,
    ) -> _EnvTeardown | None:
        """Detach ``entry`` ownership and resources synchronously under ``lock``.

        Transitions ``entry.state`` to ``RELEASING`` whenever active work or async
        teardown exists so no new client can allocate the instance until it is truly idle.
        """
        if entry.state is _EnvState.RELEASING:
            return None
        was_forked = entry.is_forked
        for cid in list(entry.owners):
            self.allocations.pop(cid, None)
        entry.owners.clear()
        entry._client_tasks.clear()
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
            entry.cached_tools = None
        # Hosting sandboxes share entry.env's lifetime; keep them attached while
        # the hosted instance stays warm across allocations and detach only on close.
        detach_sb = bool(entry.sandboxes) and (
            close_env or entry.sandbox_mode is SandboxMode.INJECT
        )
        sbs = dict(entry.sandboxes) if detach_sb else {}
        sb_mode: SandboxMode = entry.sandbox_mode if detach_sb else SandboxMode.NONE
        if detach_sb:
            entry.sandboxes.clear()
            entry.sandbox_mode = SandboxMode.NONE
            entry.sandbox_caps_map.clear()
        if close_env or detach_sb:
            entry.paused = False
        can_recycle = allow_recycle and sb_mode is SandboxMode.INJECT and not was_forked
        if (
            env_to_release is None
            and offloaded_proc_to_clear is None
            and env_to_close is None
            and not sbs
            and not tasks_to_cancel
            and not entry.is_busy
        ):
            self.mark_entry_free_locked(entry)
            return None
        entry.state = _EnvState.RELEASING
        return _EnvTeardown(
            entry=entry,
            env_to_release=env_to_release,
            offloaded_proc_to_clear=offloaded_proc_to_clear,
            env_to_close=env_to_close,
            env_layers=env_layers,
            sandboxes=sbs,
            sandbox_mode=sb_mode,
            can_recycle=can_recycle,
            tasks_to_cancel=tuple(tasks_to_cancel),
        )

    def detach_client_locked(
        self,
        client_id: str,
    ) -> tuple[int, list[_EnvTeardown]]:
        """Detach ``client_id``'s active allocation under ``lock``."""
        alloc = self.allocations.pop(client_id, None)
        if alloc is None:
            return 0, []
        entry = self.envs[alloc.env_index]
        if client_id not in entry.owners:
            return 0, []
        entry.owners.discard(client_id)

        if self.is_shared:
            # Shared instances stay warm across clients; cancel only this client's tasks.
            client_tasks = entry.pop_client_tasks(client_id)
            self.server_cancelled_tasks.update(client_tasks)
            for task in client_tasks:
                if not task.done():
                    task.cancel()
            if not entry.owners and not entry.is_releasing:
                entry.state = _EnvState.FREE
            return 1, []

        proc_env = (
            _EnvInspector.find_process_env(entry.env, layers=entry.env_layers)
            if entry.env is not None
            else None
        )
        is_physical = entry.env is not None and (
            self.manifest_physical
            or _EnvInspector.is_physical(entry.env, layers=entry.env_layers)
        )
        # Retire on release whenever the instance cannot safely stay warm:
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
            bool(entry.exec_sandboxes)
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
        )
        return 1, ([td] if td is not None else [])

    def detach_group_locked(
        self,
        group_id: str,
    ) -> tuple[int, list[_EnvTeardown]]:
        """Record a cancelled-group tombstone and detach all active allocations in ``group_id``."""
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
        matching = [
            cid for cid, alloc in self.allocations.items() if alloc.group_id == group_id
        ]
        cancelled = 0
        cancel_work: list[_EnvTeardown] = []
        for cid in matching:
            rel, work = self.detach_client_locked(cid)
            cancelled += rel
            cancel_work.extend(work)
        return cancelled, cancel_work

    def detach_all_locked(self) -> list[_EnvTeardown]:
        """Detach every hosted env instance for server shutdown."""
        close_work: list[_EnvTeardown] = []
        for entry in self.envs:
            td = self.detach_env_locked(
                entry,
                close_env=True,
                allow_recycle=False,
            )
            if td is not None:
                close_work.append(td)
        return close_work

    def heartbeat_locked(self, client_id: str) -> bool:
        """Refresh ``last_heartbeat`` for an active ``client_id`` under ``lock``."""
        alloc = self.allocations.get(client_id)
        if alloc is None:
            return False
        alloc.last_heartbeat = time.monotonic()
        return True

    async def await_tracked_op(
        self,
        entry: _HostedEnv,
        coro: Awaitable[_ResultT],
        *,
        extra_entries: Sequence[_HostedEnv] = (),
        client_id: str | None = None,
        cancelled_status: int = 409,
    ) -> _ResultT:
        """Run ``coro`` in a tracked child task so server teardown cancels only this op."""
        op_task: asyncio.Task[_ResultT] = asyncio.create_task(coro)  # type: ignore[arg-type]
        tracked = (entry, *extra_entries)
        for tracked_entry in tracked:
            tracked_entry.register_task(op_task, client_id=client_id)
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
                    f"Allocation for client {client_id!r} was cancelled or released "
                    "while operation was running."
                    if client_id
                    else f"Environment index {entry.env_index} was released while operation was running."
                )
                raise RPCError(cancelled_status, detail) from None
            raise
        finally:
            self.server_cancelled_tasks.discard(op_task)
            for tracked_entry in tracked:
                tracked_entry.unregister_task(op_task, client_id=client_id)

    def start_reaper(
        self,
        *,
        on_expired: Callable[[_EnvTeardown], Any],
    ) -> None:
        """Start the background idle-reclamation loop when ``idle_timeout_s`` is configured."""
        if self.idle_timeout_s is None:
            return
        self.reaper_task = asyncio.create_task(
            self._reap_expired_allocations_loop(on_expired=on_expired)
        )

    async def stop_reaper(self) -> None:
        """Cancel and await the background idle-reclamation loop if running."""
        if self.reaper_task is not None:
            self.reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.reaper_task
            self.reaper_task = None

    async def _reap_expired_allocations_loop(
        self,
        *,
        on_expired: Callable[[_EnvTeardown], Any],
    ) -> None:
        timeout = self.idle_timeout_s
        if timeout is None:
            return
        interval = max(0.2, min(5.0, timeout / 3.0))
        while not self.closed:
            await asyncio.sleep(interval)
            now = time.monotonic()
            reap_work: list[_EnvTeardown] = []
            async with self.lock:
                expired = [
                    cid
                    for cid, alloc in self.allocations.items()
                    if not alloc.ephemeral and (now - alloc.last_heartbeat) > timeout
                ]
                for cid in expired:
                    logger.warning(
                        "EnvServer(%s) reclaiming idle allocation for client %r after %.1fs",
                        self.name,
                        cid,
                        timeout,
                    )
                    _, work = self.detach_client_locked(cid)
                    reap_work.extend(work)
            for td in reap_work:
                on_expired(td)

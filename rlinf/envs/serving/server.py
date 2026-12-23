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

"""Unified environment server hosting embodied simulators, Python envs, and sandboxes.

:class:`EnvServer` builds on :class:`rlinf.scheduler.HTTPServer` (zero ``torch``
and zero ``ray`` required for single-node use):

- Pass a Python environment class or zero-arg factory directly
  (``EnvServer(MyEnv, ...)``), or construct from a registry name, YAML file, or
  :class:`EnvManifest` via :meth:`from_name`, :meth:`from_yaml`, and
  :meth:`from_manifest`.
- Hosts one or more environment instances in one process (e.g.
  ``num_envs=[32, 32]`` for two 32-env pipeline stages sharing one CUDA context,
  or ``num_envs=4`` for four single-instance session envs), spawns isolated
  ``--dir`` venvs directly with zero parent proxying, or fans out across a Ray
  :class:`Cluster` with single-URL head discovery.
- Accounts for all leases under one lock with rollback on failure, applies
  ordered server-side wrappers (``wrappers=[...]``), and exposes a validated
  public-method whitelist over ``POST /rpc``.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import inspect
import json
import logging
import os
import signal
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar, overload

from rlinf.cli.launcher import VenvResolver
from rlinf.scheduler.connection.http import (
    HTTPClient,
    HTTPServer,
    RPCError,
    TransportMode,
)
from rlinf.scheduler.transport.codec import CompressionCodec

from ..env import ActionContext, EvalResult, ShardConfig
from ..manifest import EnvManifest
from ..process import OffloadMode, ProcessConfig
from ..registry import EnvRegistry
from ..sandbox import (
    LeaseSpec,
    ProcessSandbox,
    Sandbox,
    SandboxCapabilities,
    SandboxMode,
    SandboxRegistry,
)
from ..vector_env import VectorEnv
from ..wrappers.spec import (
    WrapperContext,
    WrapperLike,
    WrapperSpec,
    build_wrappers_from_cfg,
    normalize_wrappers,
)
from .inspector import (
    STOPPED_HTTP_STATUS,
    _EnvInspector,
    _YamlConfigLoader,
)
from .process import IsolatedVenvProcess

if TYPE_CHECKING:
    import torch

    from rlinf.scheduler.cluster import Cluster
    from rlinf.scheduler.placement import PlacementStrategy

    from .client import EnvClient

logger = logging.getLogger(__name__)

EnvT = TypeVar("EnvT")
_ResultT = TypeVar("_ResultT")


class _EnvState(str, Enum):
    """Explicit lifecycle state for one hosted environment instance."""

    FREE = "free"
    LEASED = "leased"
    RELEASING = "releasing"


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
) -> Any:
    """Construct one raw hosted environment instance (picklable for ``ProcessSandbox``)."""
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
        try:
            return await self.submit_sync(fn, *args, **kwargs)
        except KeyboardInterrupt as exc:
            raise RPCError(
                STOPPED_HTTP_STATUS,
                str(exc) or "Environment operation interrupted by cooperative stop.",
            ) from None

    def shutdown_executor(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None


@dataclass(frozen=True)
class _EnvOpSnapshot:
    """Immutable runtime pointers captured under ``_lease_lock`` for one active RPC."""

    entry: _HostedEnv
    generation: int
    env: Any | None
    env_layers: tuple[Any, ...]
    sandbox: Sandbox | None
    exec_sandbox: Sandbox | None


@dataclass(frozen=True)
class _EnvTeardown:
    """Detached env resources awaiting async teardown outside ``_lease_lock``."""

    entry: _HostedEnv
    env_to_release: Any | None = None
    env_to_close: Any | None = None
    env_layers: tuple[Any, ...] = ()
    sandbox: Sandbox | None = None
    sandbox_mode: SandboxMode = SandboxMode.NONE
    can_recycle: bool = False
    tasks_to_cancel: tuple[asyncio.Task[Any], ...] = ()


@dataclass(frozen=True)
class _PreparedRuntime:
    """Prepared env/sandbox runtime returned by :meth:`EnvServer._prepare_env_runtime`."""

    env: Any | None
    env_layers: tuple[Any, ...]
    sandbox: Sandbox | None
    sandbox_mode: SandboxMode
    sandbox_caps: SandboxCapabilities | None
    created_env: bool
    created_sandbox: bool


@dataclass
class _LeaseRecord:
    """Active client lease owning one hosted env instance under one ``lease_id``."""

    lease_id: str
    env_index: int
    generation: int = 0
    group_id: str | None = None
    last_heartbeat: float = field(default_factory=time.monotonic)


@dataclass
class _PendingFork:
    """In-flight fork request whose branch lease IDs may be released before claim."""

    branch_ids: tuple[str, ...]
    cancelled: bool = False


class _ShardHeadAggregator:
    """Aggregate ``GET /health`` across remote ``EnvServer`` shards behind one head URL.

    Shared by both Ray-managed :class:`ClusterShardManager` heads and Ray-free
    :meth:`EnvServer.from_endpoints` heads so topology stability, degraded shard
    reporting, and ``free_envs`` / ``shards`` metadata stay identical.
    """

    def __init__(
        self,
        endpoints: Sequence[str],
        *,
        env_name: str | None = None,
        batched: bool | None = None,
        static_envs: Sequence[Mapping[str, Any]] | None = None,
        methods: Sequence[str] = (),
        wrappers: Sequence[str] = (),
        meta: Mapping[str, Any] | None = None,
        lease_ttl_s: float | None = None,
        probe_timeout_s: float = 5.0,
    ) -> None:
        self._endpoints: tuple[str, ...] = tuple(
            str(u).strip().rstrip("/") for u in endpoints if str(u).strip()
        )
        self._env_name: str | None = env_name
        self._batched: bool | None = batched
        self._methods: set[str] = set(methods)
        self._wrappers: list[str] = [str(w) for w in wrappers]
        self._meta: dict[str, Any] = dict(meta) if meta is not None else {}
        self._lease_ttl_s: float | None = (
            float(lease_ttl_s) if lease_ttl_s is not None else None
        )
        self._probe_timeout_s: float = float(probe_timeout_s)
        self._envs_by_shard: dict[str, list[dict[str, Any]]] = {}
        if static_envs:
            for item in static_envs:
                entry = dict(item)
                url = str(entry.get("url") or "").rstrip("/")
                self._envs_by_shard.setdefault(url, []).append(entry)

    async def _probe(self, url: str) -> dict[str, Any] | None:
        try:
            async with HTTPClient(
                url, transport="http-json", timeout_s=self._probe_timeout_s
            ) as http:
                data = await http.get("/health", timeout_s=self._probe_timeout_s)
            if (
                isinstance(data, Mapping)
                and str(data.get("status") or "ok") != "unhealthy"
            ):
                return dict(data)
        except Exception:
            pass
        return None

    async def collect(
        self, *, strict_consistency: bool = False
    ) -> tuple[dict[str, Any], int]:
        """Probe all shards concurrently and build the aggregated ``/health`` payload."""
        responses = await asyncio.gather(*(self._probe(u) for u in self._endpoints))

        shards_out: list[dict[str, Any]] = []
        unreachable_shards: list[str] = []
        methods_union: set[str] = set(self._methods)
        merged_meta: dict[str, Any] = dict(self._meta)
        wrappers: list[str] = list(self._wrappers)
        discovered_name: str | None = self._env_name
        discovered_batched: bool | None = self._batched
        lease_ttl_s: float | None = self._lease_ttl_s
        active_total = 0
        free_total = 0
        unhealthy_total = 0
        warm_total = 0
        paused_total = 0
        healthy_backends = 0

        for backend_url, data in zip(self._endpoints, responses):
            if data is None:
                unreachable_shards.append(backend_url)
                shards_out.append(
                    {
                        "url": backend_url,
                        "capacity": 0,
                        "active_envs": 0,
                        "free_envs": 0,
                        "healthy": False,
                    }
                )
                continue

            healthy_backends += 1
            raw_name = data.get("env_name")
            if raw_name:
                backend_name = str(raw_name)
                if discovered_name is None:
                    discovered_name = backend_name
                elif strict_consistency and backend_name != discovered_name:
                    raise ValueError(
                        f"Expected all federated EnvServer backends to serve "
                        f"{discovered_name!r}, got {backend_name!r} at {backend_url}."
                    )
            if "batched" in data:
                backend_batched = bool(data["batched"])
                if discovered_batched is None:
                    discovered_batched = backend_batched
                elif strict_consistency and backend_batched != discovered_batched:
                    raise ValueError(
                        f"Expected all federated EnvServer backends to agree on "
                        f"batched={discovered_batched!r}, got {backend_batched!r} at {backend_url}."
                    )
            if isinstance(data.get("methods"), list):
                methods_union.update(str(m) for m in data["methods"])
            if isinstance(data.get("wrappers"), list) and not wrappers:
                wrappers = [str(w) for w in data["wrappers"]]
            if isinstance(data.get("meta"), Mapping):
                merged_meta.update(dict(data["meta"]))
            raw_ttl = data.get("lease_ttl_s")
            if raw_ttl is not None:
                ttl_val = float(raw_ttl)
                lease_ttl_s = (
                    ttl_val if lease_ttl_s is None else min(lease_ttl_s, ttl_val)
                )

            raw_envs = data.get("envs")
            backend_envs: list[dict[str, Any]] = []
            if isinstance(raw_envs, list) and raw_envs:
                for item in raw_envs:
                    entry = dict(item)
                    entry["url"] = str(entry.get("url") or backend_url).rstrip("/")
                    backend_envs.append(entry)
            else:
                cap = int(data.get("capacity", 1))
                per_env = max(1, int(data.get("num_envs", 1)) // max(1, cap))
                for idx in range(cap):
                    backend_envs.append(
                        {
                            "url": backend_url,
                            "env_index": idx,
                            "num_envs": per_env,
                            "seed_offset": idx,
                            "total_num_processes": cap,
                        }
                    )
            self._envs_by_shard[backend_url] = backend_envs

            raw_shards = data.get("shards")
            if isinstance(raw_shards, list) and raw_shards:
                for sh in raw_shards:
                    if isinstance(sh, Mapping):
                        sh_copy = dict(sh)
                        sh_copy["url"] = str(sh_copy.get("url") or backend_url).rstrip(
                            "/"
                        )
                        shards_out.append(sh_copy)
            else:
                cap = int(data.get("capacity", len(backend_envs)))
                active_n = int(data.get("active_envs", 0))
                free_n = int(data.get("free_envs", max(0, cap - active_n)))
                shards_out.append(
                    {
                        "url": backend_url,
                        "capacity": cap,
                        "active_envs": active_n,
                        "free_envs": free_n,
                        "healthy": True,
                    }
                )

            if isinstance(data.get("unreachable_shards"), list):
                unreachable_shards.extend(str(u) for u in data["unreachable_shards"])
            elif str(data.get("status") or "ok") != "ok":
                unreachable_shards.append(backend_url)

            cap = int(data.get("capacity", len(backend_envs)))
            active_n = int(data.get("active_envs", 0))
            active_total += active_n
            free_total += int(data.get("free_envs", max(0, cap - active_n)))
            unhealthy_total += int(data.get("unhealthy_envs", 0))
            warm_total += int(data.get("warm_count", 0))
            paused_total += int(data.get("paused_envs", 0))

        # Keep stable global_index ordering across all known shards so client[i]
        # views and group_pinned shard hashing never shift when one shard flaps.
        all_envs: list[dict[str, Any]] = []
        for backend_url in self._endpoints:
            for item in self._envs_by_shard.get(backend_url, ()):
                entry = dict(item)
                entry["global_index"] = len(all_envs)
                all_envs.append(entry)

        env_sizes = tuple(int(e.get("num_envs", 1)) for e in all_envs)
        total_num_envs = sum(env_sizes)
        if healthy_backends > 0:
            self._env_name = discovered_name
            self._batched = discovered_batched
            self._methods = set(methods_union)
            self._wrappers = list(wrappers)
            merged_meta["num_envs"] = total_num_envs
            self._meta = dict(merged_meta)
            self._lease_ttl_s = lease_ttl_s

        if not unreachable_shards:
            status = "ok"
        elif healthy_backends == 0:
            status = "unhealthy"
        else:
            status = "degraded"

        payload: dict[str, Any] = {
            "status": status,
            "env_name": self._env_name or "federated_env",
            "batched": bool(self._batched),
            "num_envs": total_num_envs,
            "env_sizes": list(env_sizes),
            "capacity": len(all_envs),
            "active_envs": active_total,
            "free_envs": free_total,
            "unhealthy_envs": unhealthy_total,
            "warm_count": warm_total,
            "paused_envs": paused_total,
            "envs": all_envs,
            "shards": shards_out,
            "methods": sorted(self._methods),
            "wrappers": list(self._wrappers),
            "meta": dict(self._meta),
            "lease_ttl_s": self._lease_ttl_s,
        }
        if unreachable_shards:
            payload["unreachable_shards"] = unreachable_shards
        return payload, healthy_backends


class EnvServer(Generic[EnvT]):
    """Unified environment server hosting embodied simulators, Python envs, and sandboxes."""

    _CANCELLED_GROUP_TTL_S: float = 60.0
    _MAX_CANCELLED_GROUPS: int = 4096

    @overload
    def __init__(
        self,
        env_cls_or_factory: type[EnvT],
        *,
        batched: bool | None = None,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        name: str | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        env_cls_or_factory: Callable[..., EnvT],
        *,
        batched: bool | None = None,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        name: str | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> None: ...

    def __init__(
        self,
        env_cls_or_factory: type[EnvT] | Callable[..., EnvT],
        *,
        batched: bool | None = None,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        name: str | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> None:
        """Create an :class:`EnvServer` hosting a Python environment class or factory.

        Pass ``batched=True`` for a legacy batched simulator that does not subclass
        :class:`VectorEnv` (when omitted, ``batched`` is inferred via
        ``issubclass(..., VectorEnv)``). Pass an integer ``num_envs`` for a single
        batched instance or ``num_envs`` independent single-instance ``Env``
        handles, or a sequence of positive integers (e.g. ``num_envs=[32, 32]``)
        to host multiple batched instances in one server process.

        To serve a registered or installed environment by name or YAML config,
        use :meth:`from_name`, :meth:`from_yaml`, or :meth:`from_manifest`.
        """
        if isinstance(env_cls_or_factory, str):
            raise TypeError(
                f"EnvServer() expects an Env class or callable factory, got str "
                f"{env_cls_or_factory!r}. Use EnvServer.from_name({env_cls_or_factory!r}, ...) "
                f"to serve a registered or installed environment by name."
            )
        if not callable(env_cls_or_factory):
            raise TypeError(
                f"Expected callable Env class or factory, got {env_cls_or_factory!r}."
            )
        target_cls = _EnvInspector.unwrap_factory(env_cls_or_factory)
        if batched is None:
            is_batched = isinstance(target_cls, type) and issubclass(
                target_cls, VectorEnv
            )
        elif isinstance(batched, bool):
            is_batched = batched
        else:
            raise TypeError(
                f"Expected bool or None for batched, got "
                f"{type(batched).__name__} ({batched!r})."
            )
        is_physical = bool(
            isinstance(target_cls, type) and getattr(target_cls, "physical", False)
        )
        manifest = EnvManifest(
            name=name
            or _EnvInspector.sanitize_env_name(getattr(target_cls, "__name__", None)),
            batched=is_batched,
            physical=is_physical,
            sandbox=sandbox.sandbox_name if sandbox is not None else None,
            loader=env_cls_or_factory,
        )
        self._init_from_manifest(
            manifest,
            env_factory=env_cls_or_factory,
            num_envs=num_envs,
            host=host,
            port=port,
            python=python,
            sandbox=sandbox,
            dir=dir,
            warm_size=warm_size,
            env_cfg=env_cfg,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            lease_ttl_s=lease_ttl_s,
            shard=shard,
            wrappers=wrappers,
        )

    def _init_from_manifest(
        self,
        manifest: EnvManifest,
        *,
        env_factory: Callable[..., Any] | None,
        num_envs: int | Sequence[int],
        host: str,
        port: int,
        python: str | Path | None,
        sandbox: Sandbox | None,
        dir: str | Path,
        warm_size: int,
        env_cfg: Any,
        cluster: Cluster | None,
        placement: PlacementStrategy | None,
        compression: CompressionCodec,
        device: str | int | torch.device | Sequence[str | int | torch.device] | None,
        lease_ttl_s: float | None,
        shard: ShardConfig | None,
        wrappers: Sequence[WrapperLike] | None = None,
        federated_endpoints: Sequence[str] = (),
    ) -> None:
        env_sizes = self.normalize_env_sizes(manifest.batched, num_envs)
        if warm_size < 0:
            raise ValueError(f"Expected warm_size >= 0, got {warm_size}.")
        if lease_ttl_s is not None and lease_ttl_s <= 0:
            raise ValueError(f"Expected lease_ttl_s > 0 or None, got {lease_ttl_s}.")
        resolved_python: str | None = None
        if python is not None:
            if not isinstance(python, (str, Path)) or not str(python).strip():
                raise ValueError(
                    f"Expected non-empty path string for python, got {python!r}."
                )
            resolved_python = str(python).strip()

        env_devices = _EnvInspector.normalize_device_list(device)
        shard_cfg = shard if shard is not None else ShardConfig()
        self._manifest = manifest
        self._env_factory: Callable[..., Any] | None = env_factory
        self._env_dir = Path(dir).expanduser().resolve()
        self._host = host
        self._port = int(port)
        self._python: str | None = resolved_python
        self._env_sizes: tuple[int, ...] = env_sizes
        self._num_envs: int = sum(env_sizes)
        self._env_cfg = env_cfg
        self._cluster = cluster
        self._placement = placement
        self._compression: CompressionCodec = compression
        self._env_devices: list[Any] = env_devices
        self._device: Any = env_devices[0]
        self._lease_ttl_s: float | None = (
            float(lease_ttl_s) if lease_ttl_s is not None else None
        )
        self._seed_offset = shard_cfg.seed_offset
        self._total_num_processes = shard_cfg.total_num_processes
        self._worker_info = shard_cfg.worker_info
        self._rank: int = shard_cfg.rank
        self._wrappers: tuple[WrapperSpec, ...] = normalize_wrappers(wrappers)
        self._federated_endpoints: tuple[str, ...] = tuple(federated_endpoints)

        self._explicit_sandbox_override: bool = sandbox is not None
        if self._cluster is not None or self._federated_endpoints:
            self._sandbox_blueprint = SandboxRegistry.resolve_blueprint(
                manifest, override=sandbox
            )
            self._sandbox_caps: SandboxCapabilities | None = None
        else:
            self._sandbox_blueprint, self._sandbox_caps = (
                SandboxRegistry.resolve_with_caps(manifest, override=sandbox)
            )
        if len(self._env_devices) > 1:
            if self._cluster is not None:
                raise ValueError(
                    f"Multiple devices ({self._env_devices!r}) cannot be combined with "
                    "cluster placement; assign per-shard GPUs via placement instead."
                )
            if not isinstance(self._sandbox_blueprint, ProcessSandbox):
                raise ValueError(
                    f"Multiple devices ({self._env_devices!r}) require "
                    "ProcessSandbox (sandbox=ProcessSandbox())."
                )
        self._warm_size = int(
            self._sandbox_blueprint.warm_size
            if (
                warm_size == 0
                and self._sandbox_blueprint is not None
                and self._sandbox_blueprint.warm_size
            )
            else warm_size
        )

        if (
            not self._federated_endpoints
            and env_factory is None
            and manifest.loader is None
        ):
            raise ValueError(
                f"Environment {manifest.name!r} must declare an Env or VectorEnv "
                "loader/factory."
            )
        if env_factory is not None and self._cluster is None:
            self._resolve_sandbox_mode(env_factory)

        self._capacity = len(env_sizes)

        self._http_server: HTTPServer | None = None
        self._isolated_proc: IsolatedVenvProcess | None = None
        self._external_url: str | None = None
        self._external_envs: list[dict[str, Any]] | None = None
        self._external_warm_count: int = 0
        self._cluster_manager: Any = None
        self._cluster_envs: list[dict[str, Any]] | None = None
        self._federated_envs: list[dict[str, Any]] | None = None

        self._envs: list[_HostedEnv] = []
        self._leases: dict[str, _LeaseRecord] = {}
        self._cancelled_groups: dict[str, float] = {}
        self._pending_forks: dict[str, _PendingFork] = {}
        self._lease_gen: int = 0
        self._warm_sandboxes: list[Sandbox] = []
        self._allowed_methods: set[str] = set()
        self._meta: dict[str, Any] = {
            "num_envs": self._num_envs,
            "device": (
                [str(d) if d is not None else None for d in self._env_devices]
                if len(self._env_devices) > 1
                else (str(self._device) if self._device is not None else None)
            ),
            "supports_cooperative_stop": False,
            "spec": {},
        }
        self._lease_lock: asyncio.Lock = asyncio.Lock()
        self._reaper_task: asyncio.Task[None] | None = None
        self._warm_refill_task: asyncio.Task[int] | None = None
        self._pending_teardowns: set[asyncio.Task[None]] = set()
        self._deferred_releases: set[asyncio.Task[None]] = set()
        self._server_cancelled_tasks: set[asyncio.Task[Any]] = set()
        self._start_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._started = False
        self._closed = False

    @staticmethod
    def normalize_env_sizes(
        batched: bool, num_envs: int | Sequence[int]
    ) -> tuple[int, ...]:
        """Normalize ``num_envs`` into per-instance environment counts.

        - When ``batched=True``: ``int`` ``n`` produces ``(n,)`` (one batched
          instance of ``n`` envs); a sequence ``[n0, n1, ...]`` produces
          ``(n0, n1, ...)`` (multiple batched instances).
        - When ``batched=False``: ``int`` ``n`` produces ``(1,) * n`` (``n``
          single-env instances); a sequence must contain only ``1`` entries.
        """
        if not isinstance(batched, bool):
            raise TypeError(
                f"Expected bool for batched, got {type(batched).__name__} ({batched!r})."
            )
        if isinstance(num_envs, bool):
            raise TypeError(
                f"Expected int or sequence of positive ints for num_envs, got {num_envs!r}."
            )
        if isinstance(num_envs, int):
            if num_envs <= 0:
                raise ValueError(f"Expected num_envs > 0, got {num_envs}.")
            if batched:
                return (num_envs,)
            return (1,) * num_envs
        if isinstance(num_envs, (str, bytes)) or not isinstance(num_envs, Sequence):
            raise TypeError(
                f"Expected int or sequence of positive ints for num_envs, "
                f"got {type(num_envs).__name__}."
            )
        if len(num_envs) == 0:
            raise ValueError("Expected non-empty sequence for num_envs.")
        sizes: list[int] = []
        for item in num_envs:
            if isinstance(item, bool) or not isinstance(item, int):
                raise TypeError(
                    f"Expected positive int entries in num_envs, got {item!r}."
                )
            if item <= 0:
                raise ValueError(
                    f"Expected positive int entries in num_envs, got {item}."
                )
            if not batched and item != 1:
                raise ValueError(
                    f"Non-batched environments host 1 env per instance; expected all "
                    f"entries == 1 in num_envs, got {list(num_envs)}."
                )
            sizes.append(item)
        return tuple(sizes)

    @classmethod
    def from_manifest(
        cls,
        manifest: EnvManifest,
        *,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> EnvServer[Any]:
        """Create an :class:`EnvServer` directly from an :class:`EnvManifest`."""
        inst: EnvServer[Any] = cls.__new__(cls)
        inst._init_from_manifest(
            manifest,
            env_factory=None,
            num_envs=num_envs,
            host=host,
            port=port,
            python=python,
            sandbox=sandbox,
            dir=dir,
            warm_size=warm_size,
            env_cfg=env_cfg,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            lease_ttl_s=lease_ttl_s,
            shard=shard,
            wrappers=wrappers,
        )
        return inst

    @classmethod
    def from_endpoints(
        cls,
        endpoints: Sequence[str],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        compression: CompressionCodec = "none",
        name: str | None = None,
    ) -> EnvServer[Any]:
        """Create a Ray-free head discovery :class:`EnvServer` aggregating remote shards.

        Clients connect to this server's single URL to discover every backend's
        live instance table and send ``reset``/``step``/``rpc`` traffic directly
        to each backend shard without a data-plane proxy hop.
        """
        if isinstance(endpoints, str):
            raise TypeError(
                "EnvServer.from_endpoints() expects a sequence of endpoint URLs, "
                f"got str {endpoints!r}."
            )
        normalized = tuple(
            dict.fromkeys(
                str(u).strip().rstrip("/") for u in endpoints if str(u).strip()
            )
        )
        if not normalized:
            raise ValueError(
                "EnvServer.from_endpoints() requires at least one non-empty HTTP endpoint URL."
            )
        manifest = EnvManifest(
            name=name or "federated_env",
            batched=False,
            sandbox=None,
        )
        inst: EnvServer[Any] = cls.__new__(cls)
        inst._init_from_manifest(
            manifest,
            env_factory=None,
            num_envs=1,
            host=host,
            port=port,
            python=None,
            sandbox=None,
            dir=".rlinf",
            warm_size=0,
            env_cfg=None,
            cluster=None,
            placement=None,
            compression=compression,
            device=None,
            lease_ttl_s=None,
            shard=None,
            wrappers=None,
            federated_endpoints=normalized,
        )
        return inst

    @classmethod
    def from_name(
        cls,
        name: str,
        *,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> EnvServer[Any]:
        """Create an :class:`EnvServer` by resolving ``name`` from registry or ``--dir``."""
        manifest = EnvRegistry.get(name, env_dir=dir)
        return cls.from_manifest(
            manifest,
            num_envs=num_envs,
            host=host,
            port=port,
            python=python,
            sandbox=sandbox,
            dir=dir,
            warm_size=warm_size,
            env_cfg=env_cfg,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            lease_ttl_s=lease_ttl_s,
            shard=shard,
            wrappers=wrappers,
        )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        split: str = "train",
        host: str = "127.0.0.1",
        port: int = 0,
        dir: str | Path | None = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        overrides: Sequence[str] | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> EnvServer[Any]:
        """Build an :class:`EnvServer` from an RLinf training or evaluation YAML file."""
        yaml_path = Path(path).expanduser().resolve()
        if not yaml_path.is_file():
            raise FileNotFoundError(f"YAML config not found: {yaml_path}")

        slices = _YamlConfigLoader.load_slices(
            yaml_path, split=split, overrides=overrides
        )
        split_dict = slices["split_dict"]
        env_name = str(split_dict.get("env_type") or "")
        if not env_name:
            raise ValueError(f"Missing 'env.{split}.env_type' in {yaml_path}.")

        # Derive embodied defaults (such as ManiSkill control_mode) without resolving
        # unrelated actor/runner config keys.
        split_dict_mutable = dict(split_dict)
        resolved_dir = (
            dir or split_dict_mutable.get("dir") or slices["env_dir"] or ".rlinf"
        )
        try:
            from rlinf.config import resolve_embodied_env_defaults

            minimal_full: dict[str, Any] = {}
            if slices["policy_setup"]:
                minimal_full["actor"] = {
                    "model": {"policy_setup": slices["policy_setup"]}
                }
            resolve_embodied_env_defaults(
                env_name,
                split_dict_mutable,
                minimal_full,
                mode=split,
                env_dir=resolved_dir,
            )
        except ImportError:
            pass

        manifest = EnvRegistry.get(env_name, env_dir=resolved_dir)
        raw_total = split_dict_mutable.get("total_num_envs")
        total_num_envs = int(raw_total) if raw_total is not None else 1
        stage_num = int(slices["stage_num"])

        resolved_placement = placement
        shard_count = 1
        if cluster is not None:
            if resolved_placement is None and slices["has_env_placement"]:
                from rlinf.utils.placement import HybridComponentPlacement

                resolved_placement = HybridComponentPlacement(
                    _EnvInspector.to_cfg_obj(slices["cfg"]), cluster
                ).get_strategy("env")
            if resolved_placement is not None:
                shard_count = max(1, len(resolved_placement.get_placement(cluster)))
            else:
                shard_count = max(1, int(cluster.num_nodes))

        if manifest.batched:
            total_instances = shard_count * stage_num
            if (
                total_num_envs < total_instances
                or total_num_envs % total_instances != 0
            ):
                raise ValueError(
                    f"env.{split}.total_num_envs ({total_num_envs}) must be a positive "
                    f"multiple of shard_count * stage_num "
                    f"({shard_count} * {stage_num} = {total_instances})."
                )
            num_envs_per_stage = total_num_envs // total_instances
            shard_num_envs: int | list[int] = (
                [num_envs_per_stage] * stage_num
                if stage_num > 1
                else num_envs_per_stage
            )
        else:
            if total_num_envs < shard_count or total_num_envs % shard_count != 0:
                raise ValueError(
                    f"env.{split}.total_num_envs ({total_num_envs}) must be a positive "
                    f"multiple of shard_count ({shard_count})."
                )
            envs_per_shard = total_num_envs // shard_count
            if envs_per_shard < stage_num:
                raise ValueError(
                    f"env.{split}.total_num_envs ({total_num_envs}) yields "
                    f"{envs_per_shard} env(s) per shard, which is less than "
                    f"rollout.pipeline_stage_num ({stage_num})."
                )
            shard_num_envs = envs_per_shard
            total_instances = shard_count * envs_per_shard

        # Inherit top-level env.process when the split does not override it.
        if (
            split_dict_mutable.get("process") is None
            and slices.get("env_process") is not None
        ):
            split_dict_mutable["process"] = copy.deepcopy(slices["env_process"])

        sandboxes = SandboxRegistry.parse_named_configs(slices["sandboxes"])
        sandbox_ref = split_dict_mutable.get("sandbox") or slices.get("env_sandbox")
        sandbox_override = SandboxRegistry.resolve_named_ref(
            sandbox_ref, sandboxes, path=f"env.{split}"
        )

        raw_warm = split_dict_mutable.get("warm_size")
        if raw_warm is None:
            raw_warm = slices.get("env_warm_size")
        warm_size = int(raw_warm) if raw_warm is not None else 0
        resolved_wrappers: Sequence[WrapperLike] = (
            wrappers
            if wrappers is not None
            else build_wrappers_from_cfg(
                split_dict_mutable,
                delay_sampler=slices["delay_sampler"] if split == "train" else None,
                video_sub_dir=split,
            )
        )

        python_override = split_dict_mutable.get("python") or slices.get("env_python")
        raw_lease_ttl = (
            lease_ttl_s
            if lease_ttl_s is not None
            else split_dict_mutable.get("lease_ttl_s")
        )
        if raw_lease_ttl is None:
            raw_lease_ttl = slices.get("env_lease_ttl_s")
        effective_lease_ttl = (
            float(raw_lease_ttl) if raw_lease_ttl is not None else None
        )
        if effective_lease_ttl is not None and effective_lease_ttl <= 0:
            raise ValueError(
                f"Expected positive lease_ttl_s, got {effective_lease_ttl!r}."
            )
        resolved_device = (
            device if device is not None else split_dict_mutable.get("device")
        )
        split_env_cfg = _EnvInspector.to_cfg_obj(split_dict_mutable)
        return cls.from_name(
            env_name,
            num_envs=shard_num_envs,
            host=host,
            port=port,
            python=python_override,
            sandbox=sandbox_override,
            dir=resolved_dir,
            warm_size=warm_size,
            env_cfg=split_env_cfg,
            cluster=cluster,
            placement=resolved_placement,
            compression=compression,
            device=resolved_device,
            lease_ttl_s=effective_lease_ttl,
            shard=ShardConfig(
                seed_offset=0,
                total_num_processes=total_instances,
            ),
            wrappers=resolved_wrappers,
        )

    @property
    def wrappers(self) -> tuple[str, ...]:
        """Ordered server-side wrapper names (innermost to outermost)."""
        return tuple(w.display_name for w in self._wrappers)

    @property
    def name(self) -> str:
        """Environment name hosted by this server."""
        return self._manifest.name

    @property
    def num_envs(self) -> int:
        """Total number of parallel environments hosted by this server."""
        return self._num_envs

    @property
    def env_sizes(self) -> tuple[int, ...]:
        """Per-instance environment counts across all hosted handles."""
        return self._env_sizes

    def __len__(self) -> int:
        """Number of hosted environment instances on this server."""
        return self._capacity

    def format_banner(self) -> str:
        """Format the one-line startup banner printed by CLI and subprocess runners."""
        wrappers_part = (
            f", wrappers=[{', '.join(self.wrappers)}]" if self.wrappers else ""
        )
        return (
            f"Serving env={self.name} (num_envs={self.num_envs}, "
            f"instances={len(self)}, warm={self.warm_count}"
            f"{wrappers_part}) at {self.url}"
        )

    @property
    def warm_count(self) -> int:
        """Current number of warm standby sandboxes."""
        if (
            self._cluster_manager is not None
            or self._isolated_proc is not None
            or bool(self._federated_endpoints)
        ):
            return self._external_warm_count
        return len(self._warm_sandboxes)

    @property
    def url(self) -> str:
        """Bound HTTP URL clients connect to (available after :meth:`start`)."""
        if self._external_url is not None:
            return self._external_url
        if self._http_server is not None:
            return self._http_server.url
        raise RuntimeError("EnvServer has not been started yet.")

    @property
    def is_running(self) -> bool:
        """Return True while the server is started and not closed."""
        return self._started and not self._closed

    @property
    def allowed_methods(self) -> frozenset[str]:
        """Public environment methods whitelisted for ``POST /rpc``."""
        return frozenset(self._allowed_methods)

    @property
    def meta(self) -> dict[str, Any]:
        """Static environment metadata advertised on ``GET /health``."""
        return dict(self._meta)

    @property
    def target_python(self) -> str | None:
        """Isolated venv Python executable if it differs from the current interpreter."""
        if self._python is not None:
            py_exec = IsolatedVenvProcess.resolve_python(self._python)
        else:
            candidate = self._env_dir / "envs" / self._manifest.name / "bin" / "python"
            if not candidate.is_file():
                return None
            py_exec = str(candidate)
        if VenvResolver.python_env_identity(
            py_exec
        ) == VenvResolver.python_env_identity(sys.executable):
            return None
        return py_exec

    def env_descriptors(self) -> list[dict[str, Any]]:
        """Return ordered environment discovery records exposed by this server."""
        if self._federated_envs is not None:
            return [dict(item) for item in self._federated_envs]
        if self._cluster_envs is not None:
            return list(self._cluster_envs)
        if self._external_envs is not None:
            return [dict(item) for item in self._external_envs]
        return [
            {
                "env_index": entry.env_index,
                "global_index": entry.env_index,
                "num_envs": entry.num_envs,
                "seed_offset": entry.seed_offset,
                "total_num_processes": entry.total_num_processes,
            }
            for entry in self._envs
        ]

    def client(
        self,
        *,
        env_index: int | None = None,
        transport: TransportMode = "auto",
        timeout_s: float | None = None,
    ) -> EnvClient[EnvT]:
        """Return an :class:`EnvClient` connected directly to this server."""
        from .client import EnvClient

        return EnvClient(
            self.url,
            env_index=env_index,
            transport=transport,
            compression=self._compression,
            device=self._device,
            timeout_s=timeout_s,
        )

    @property
    def _child_proc(self) -> Any:
        return self._isolated_proc.proc if self._isolated_proc is not None else None

    def _resolve_factory(self) -> Callable[..., Any]:
        if self._env_factory is not None:
            return self._env_factory
        if self._manifest.loader is not None:
            self._env_factory = self._manifest.resolve_env_cls(self._env_cfg)
            return self._env_factory
        raise ValueError(
            f"Environment {self._manifest.name!r} must declare an Env or VectorEnv loader."
        )

    def _sandbox_supports_warm_pool(self) -> bool:
        if (
            self._sandbox_blueprint is None
            or self._sandbox_caps is None
            or not self._sandbox_caps.supports_exec
            or self._sandbox_requires_task_start
        ):
            return False
        _, mode, _ = self._resolve_sandbox_mode(self._resolve_factory())
        return mode is SandboxMode.INJECT

    async def _create_sandbox_instance(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
        base_workdir: Path | None = None,
    ) -> Sandbox:
        assert self._sandbox_blueprint is not None
        inst = self._sandbox_blueprint.clone()
        lease_spec = LeaseSpec(
            lease_id=lease_id,
            task=dict(task or {}),
            resources=self._manifest.resources,
            base_workdir=base_workdir,
            env_dir=self._env_dir,
        )
        try:
            await inst.start(self._manifest, lease_spec)
        except BaseException:

            async def _close_partial() -> None:
                with contextlib.suppress(Exception):
                    await inst.close()

            close_task: asyncio.Task[None] = asyncio.create_task(_close_partial())
            self._pending_teardowns.add(close_task)
            close_task.add_done_callback(self._pending_teardowns.discard)
            await asyncio.shield(close_task)
            raise
        return inst

    @property
    def _sandbox_requires_task_start(self) -> bool:
        return (
            self._sandbox_blueprint is not None
            and self._sandbox_blueprint.requires_task_start(self._manifest)
        )

    async def _acquire_sandbox(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
    ) -> Sandbox:
        if not self._sandbox_requires_task_start:
            while True:
                async with self._lease_lock:
                    sb = self._warm_sandboxes.pop() if self._warm_sandboxes else None
                if sb is None:
                    break
                if await sb.health():
                    return sb
                with contextlib.suppress(Exception):
                    await sb.close()
        return await self._create_sandbox_instance(lease_id=lease_id, task=task)

    async def _fill_warm_pool(self, target: int) -> int:
        if not self._sandbox_supports_warm_pool():
            return 0
        created = 0
        while not self._closed:
            async with self._lease_lock:
                if len(self._warm_sandboxes) >= target:
                    break
            sb = await self._create_sandbox_instance(
                lease_id=f"warm-{uuid.uuid4().hex[:10]}"
            )
            kept = False
            async with self._lease_lock:
                if not self._closed and len(self._warm_sandboxes) < target:
                    self._warm_sandboxes.append(sb)
                    kept = True
            if kept:
                created += 1
            else:
                with contextlib.suppress(Exception):
                    await sb.close()
                break
        return created

    def _schedule_warm_refill(self) -> None:
        """Replenish standby warm sandboxes in the background when a non-recyclable one closes."""
        if (
            self._closed
            or self._warm_size <= 0
            or not self._sandbox_supports_warm_pool()
        ):
            return
        if self._warm_refill_task is not None and not self._warm_refill_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._warm_refill_task = loop.create_task(self._fill_warm_pool(self._warm_size))

    @staticmethod
    async def _invoke_env_hook(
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

    def _spawn_uncommitted_close(
        self,
        entry: _HostedEnv,
        *,
        env_obj: Any | None,
        env_layers: Sequence[Any] = (),
        sandbox: Sandbox | None,
    ) -> asyncio.Task[None]:
        """Close uncommitted/displaced env and sandbox in a non-cancellable slot cleanup task."""

        async def _close() -> None:
            if env_obj is not None:
                with contextlib.suppress(Exception):
                    await self._invoke_env_hook(
                        entry, env_obj, "close", layers=env_layers or None
                    )
            if sandbox is not None:
                with contextlib.suppress(Exception):
                    await sandbox.close()

        task: asyncio.Task[None] = asyncio.create_task(_close())
        entry.register_cleanup_task(task)
        self._pending_teardowns.add(task)
        task.add_done_callback(self._pending_teardowns.discard)
        return task

    async def _close_uncommitted_runtime(
        self,
        entry: _HostedEnv,
        *,
        env_obj: Any | None,
        env_layers: Sequence[Any] = (),
        sandbox: Sandbox | None,
    ) -> None:
        """Await a shielded, slot-tracked close of uncommitted env/sandbox resources."""
        if env_obj is None and sandbox is None:
            return
        task = self._spawn_uncommitted_close(
            entry, env_obj=env_obj, env_layers=env_layers, sandbox=sandbox
        )
        await asyncio.shield(task)

    def _resolve_sandbox_mode(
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
            _EnvInspector.cfg_get(self._env_cfg, "enable_offload", False)
        )
        proc_cfg = ProcessConfig.from_cfg(self._env_cfg)
        sb = self._sandbox_blueprint
        caps = self._sandbox_caps
        mode = _EnvInspector.resolve_sandbox_mode(
            self._manifest.name, factory, sb, caps
        )
        unwrapped_factory = _EnvInspector.unwrap_factory(factory)
        is_physical = self._manifest.physical or _EnvInspector.is_physical(
            unwrapped_factory
        )
        has_coop_stop = _EnvInspector.has_cooperative_stop(unwrapped_factory)
        if mode is SandboxMode.HOST and isinstance(sb, ProcessSandbox):
            if is_physical:
                raise ValueError(
                    f"Cannot host physical environment {self._manifest.name!r} inside "
                    "ProcessSandbox: busy teardown terminates the child process without "
                    "running close(). Run physical environments in-process instead."
                )
            if has_coop_stop:
                raise ValueError(
                    f"Cannot host environment {self._manifest.name!r} with cooperative "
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
            and not self._explicit_sandbox_override
        ):
            sb = ProcessSandbox.from_process_config(proc_cfg)
        if (
            mode is SandboxMode.HOST
            and enable_offload
            and isinstance(sb, ProcessSandbox)
            and sb.offload is OffloadMode.NONE
            and _EnvInspector.supports_state_offload(factory)
        ):
            sb = sb.with_offload(OffloadMode.PROCESS_RESPAWN)
        return sb, mode, caps or type(sb).probe()

    async def _prepare_env_runtime(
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

        factory = self._resolve_factory()
        effective_sb, mode, effective_caps = self._resolve_sandbox_mode(factory)

        sb: Sandbox | None = existing_sandbox
        created_sb = False
        if mode is SandboxMode.INJECT and sb is None:
            sb = await self._acquire_sandbox(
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
                batched=self._manifest.batched,
                env_cfg=self._env_cfg,
                num_envs=entry.num_envs,
                seed_offset=entry.seed_offset,
                total_num_processes=entry.total_num_processes,
                worker_info=self._worker_info,
                sandbox=sb if mode is SandboxMode.INJECT else None,
            )
            if mode is SandboxMode.HOST:
                assert effective_sb is not None
                host_sb = effective_sb.clone()
                sb = host_sb
                created_sb = True
                host_lease = LeaseSpec(
                    lease_id=f"env-{entry.env_index}-{uuid.uuid4().hex[:8]}",
                    task=dict(task or {}),
                    resources=self._manifest.resources,
                    env_dir=self._env_dir,
                )
                build_fut = entry.submit_sync(
                    host_sb.host_env,
                    raw_build_fn,
                    manifest=self._manifest,
                    lease=host_lease,
                    default_num_envs=entry.num_envs,
                    cfg=self._env_cfg,
                    device=entry.device,
                )
            else:
                build_fut = entry.submit_sync(raw_build_fn)

            raw_env = await asyncio.shield(build_fut)
            build_fut = None

            # Server-side wrappers stay outside hosted child processes so
            # stateful wrappers survive offload/respawn cycles.
            wrapped = raw_env
            if self._wrappers:
                wrapper_ctx = WrapperContext(
                    num_envs=entry.num_envs,
                    env_index=entry.env_index,
                    rank=self._rank,
                    seed_offset=entry.seed_offset,
                )
                for spec in self._wrappers:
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
                self._spawn_uncommitted_close(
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
                        await self._invoke_env_hook(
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
            self._pending_teardowns.add(rb_task)
            rb_task.add_done_callback(self._pending_teardowns.discard)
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

    def _commit_env_runtime_locked(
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
        """Atomically swap ``entry``'s env/sandbox under ``_lease_lock`` and return displaced objects."""
        displaced_env: Any | None = None
        displaced_layers: tuple[Any, ...] = ()
        displaced_sb: Sandbox | None = None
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
                self._allowed_methods.update(
                    _EnvInspector.collect_methods(env_obj, layers=resolved_layers)
                )
                if update_meta:
                    entry_meta = _EnvInspector.extract_static_meta(
                        env_obj,
                        default_num_envs=entry.num_envs,
                        env_cfg=self._env_cfg,
                        factory=self._resolve_factory(),
                        layers=resolved_layers,
                    )
                    entry.num_envs = int(entry_meta["num_envs"])
                    self._env_sizes = tuple(e.num_envs for e in self._envs)
                    self._num_envs = sum(self._env_sizes)
                    fallback_device = (
                        str(self._device)
                        if self._device is not None and HTTPServer.has_torch()
                        else None
                    )
                    self._meta = {
                        **entry_meta,
                        "num_envs": self._num_envs,
                        "device": entry_meta["device"] or fallback_device,
                    }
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
        return displaced_env, displaced_layers, displaced_sb

    async def _ensure_env_instance(
        self,
        entry: _HostedEnv,
        *,
        task: dict[str, Any] | None = None,
    ) -> None:
        """Create and attach the Python env or sandbox backing ``entry`` (startup path)."""
        prep = await self._prepare_env_runtime(
            entry,
            task=task,
            existing_env=entry.env,
            existing_env_layers=entry.env_layers,
            existing_sandbox=entry.sandbox,
            existing_sandbox_mode=entry.sandbox_mode,
            existing_sandbox_caps=entry.sandbox_caps,
        )
        self._commit_env_runtime_locked(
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

    def _detach_env_locked(
        self,
        entry: _HostedEnv,
        *,
        close_env: bool,
        release_env: bool = False,
        allow_recycle: bool,
    ) -> _EnvTeardown | None:
        """Detach ``entry`` ownership and resources synchronously under ``_lease_lock``.

        Transitions ``entry.state`` to ``RELEASING`` whenever active work or async
        teardown exists so no new lease can claim the instance until it is truly idle.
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
        self._server_cancelled_tasks.update(tasks_to_cancel)
        env_layers = entry.env_layers
        env_to_close = entry.env if close_env else None
        env_to_release = (
            entry.env
            if (
                release_env
                and not close_env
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
            and not self._sandbox_requires_task_start
        )
        if (
            env_to_release is None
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
            env_to_close=env_to_close,
            env_layers=env_layers,
            sandbox=sb,
            sandbox_mode=sb_mode,
            can_recycle=can_recycle,
            tasks_to_cancel=tuple(tasks_to_cancel),
        )

    def _detach_lease_locked(self, lease_id: str) -> tuple[int, list[_EnvTeardown]]:
        """Detach ``lease_id`` (active lease or pending fork claim) under ``_lease_lock``."""
        pending_fork = self._pending_forks.pop(lease_id, None)
        if pending_fork is not None:
            pending_fork.cancelled = True

        record = self._leases.pop(lease_id, None)
        if record is not None:
            entry = self._envs[record.env_index]
            if entry.owner_lease_id != lease_id:
                return (1 if pending_fork is not None else 0), []
        else:
            matched = next(
                (
                    e
                    for e in self._envs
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
            self._manifest.physical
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
        td = self._detach_env_locked(
            entry,
            close_env=should_close_env,
            release_env=not should_close_env,
            allow_recycle=True,
        )
        return 1, ([td] if td is not None else [])

    def _schedule_deferred_release(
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
                        await self._invoke_env_hook(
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
                async with self._lease_lock:
                    if entry.state is _EnvState.RELEASING and not entry.is_busy:
                        entry.state = _EnvState.FREE

        task: asyncio.Task[None] = asyncio.create_task(_finish_when_idle())
        self._deferred_releases.add(task)
        task.add_done_callback(self._deferred_releases.discard)

    async def _run_env_teardown(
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
                        await self._invoke_env_hook(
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
            is_physical = self._manifest.physical or (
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
                async with self._lease_lock:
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
                            await self._invoke_env_hook(
                                td.entry, proc_env, "close", out_of_band=True
                            )
                        except BaseException as exc:
                            _record_close_error(exc)
                        proc_env_closed = True
                        drained = await td.entry.wait_idle(timeout_s=2.0)

            # Run warm-instance episode cleanup once active calls have drained.
            if drained and env_to_close is None and td.env_to_release is not None:
                release_failed = False
                try:
                    await self._invoke_env_hook(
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
                    async with self._lease_lock:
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
                            await self._invoke_env_hook(
                                td.entry, proc_env, "close", out_of_band=True
                            )
                        except BaseException as exc:
                            _record_close_error(exc)
                elif drained:
                    try:
                        await self._invoke_env_hook(
                            td.entry, env_to_close, "close", layers=env_layers
                        )
                    except BaseException as exc:
                        _record_close_error(exc)
                else:
                    # OS worker thread is still running an uninterruptible call; keep
                    # RELEASING and close detached env/sandboxes once the thread exits.
                    deferred_env = env_to_close

            if not drained:
                keep_releasing_until_idle = True
                deferred_sbs = tuple(
                    sb for sb in (retired_host_sb, td.sandbox) if sb is not None
                )
                self._schedule_deferred_release(
                    td.entry,
                    env_to_close=deferred_env,
                    env_layers=env_layers if deferred_env is not None else (),
                    sandboxes=deferred_sbs,
                )
                retired_host_sb = None
                if (
                    td.sandbox is not None
                    and td.can_recycle
                    and not self._closed
                    and self._warm_size > 0
                ):
                    self._schedule_warm_refill()
                return

            if retired_host_sb is not None:
                with contextlib.suppress(Exception):
                    await retired_host_sb.close()

            if td.sandbox is not None:
                recycled = False
                if (
                    td.can_recycle
                    and td.sandbox.is_recyclable()
                    and not self._closed
                    and len(self._warm_sandboxes) < self._warm_size
                    and await td.sandbox.health()
                ):
                    try:
                        await td.sandbox.reset()
                        async with self._lease_lock:
                            if (
                                not self._closed
                                and len(self._warm_sandboxes) < self._warm_size
                            ):
                                self._warm_sandboxes.append(td.sandbox)
                                recycled = True
                    except Exception:
                        recycled = False
                if not recycled:
                    try:
                        await td.sandbox.close()
                    except BaseException as exc:
                        _record_close_error(exc)
                    if td.can_recycle and not self._closed and self._warm_size > 0:
                        self._schedule_warm_refill()
        finally:
            if not keep_releasing_until_idle:
                async with self._lease_lock:
                    if td.entry.state is _EnvState.RELEASING:
                        td.entry.state = _EnvState.FREE

    def _spawn_teardown_task(
        self,
        td: _EnvTeardown,
        *,
        collect_errors: list[BaseException] | None = None,
        wait_for_physical_drain: bool = False,
    ) -> asyncio.Task[None]:
        """Run ``_run_env_teardown`` in a tracked task shielded from caller cancellation."""
        task: asyncio.Task[None] = asyncio.create_task(
            self._run_env_teardown(
                td,
                collect_errors=collect_errors,
                wait_for_physical_drain=wait_for_physical_drain,
            )
        )
        self._pending_teardowns.add(task)
        task.add_done_callback(self._pending_teardowns.discard)
        return task

    async def _finalize_detached_envs(
        self,
        work: list[_EnvTeardown],
        *,
        collect_errors: list[BaseException] | None = None,
    ) -> None:
        """Complete async teardown for all detached envs concurrently outside ``_lease_lock``."""
        if not work:
            return
        tasks = [
            self._spawn_teardown_task(td, collect_errors=collect_errors) for td in work
        ]
        await asyncio.gather(*(asyncio.shield(t) for t in tasks))

    async def _rollback_created_lease(
        self,
        lease_id: str,
        lease_gen: int,
        cause: BaseException,
    ) -> None:
        """Detach and finalize a lease created by a failed first RPC."""
        rb_work: list[_EnvTeardown] = []
        async with self._lease_lock:
            cur = self._leases.get(lease_id)
            if cur is not None and cur.generation == lease_gen:
                _, rb_work = self._detach_lease_locked(lease_id)
        if not rb_work:
            return
        rb_errors: list[BaseException] = []
        await asyncio.shield(
            self._finalize_detached_envs(rb_work, collect_errors=rb_errors)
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

    async def _reap_expired_leases_loop(self) -> None:
        ttl = self._lease_ttl_s
        if ttl is None:
            return
        interval = max(0.2, min(5.0, ttl / 3.0))
        while not self._closed:
            await asyncio.sleep(interval)
            now = time.monotonic()
            reap_work: list[_EnvTeardown] = []
            async with self._lease_lock:
                expired = [
                    lid
                    for lid, rec in self._leases.items()
                    if (now - rec.last_heartbeat) > ttl
                ]
                for lid in expired:
                    logger.warning(
                        "EnvServer(%s) reaping expired lease %r after %.1fs idle",
                        self.name,
                        lid,
                        ttl,
                    )
                    _, work = self._detach_lease_locked(lid)
                    reap_work.extend(work)
            if reap_work:
                for td in reap_work:
                    self._spawn_teardown_task(td)

    def _resolve_owned_env_locked(
        self, lease_id: str, env_index: int | None
    ) -> tuple[_LeaseRecord, _HostedEnv, bool]:
        """Validate ``lease_id`` ownership and return ``(record, entry, created_lease)``."""
        if not lease_id:
            raise RPCError(400, "Missing 'lease_id' in request.")
        created_lease = False
        rec = self._leases.get(lease_id)
        if rec is None:
            if env_index is not None and 0 <= env_index < len(self._envs):
                entry = self._envs[env_index]
                if entry.env is None and entry.sandbox is None:
                    raise RPCError(
                        404,
                        f"Environment index {env_index} is not initialized; call reset() first.",
                    )
                if entry.is_free:
                    self._lease_gen += 1
                    entry.claim(lease_id)
                    rec = _LeaseRecord(
                        lease_id=lease_id,
                        env_index=env_index,
                        generation=self._lease_gen,
                    )
                    self._leases[lease_id] = rec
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
        return rec, self._envs[rec.env_index], created_lease

    def _parse_lease_request(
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
        if env_index < 0 or env_index >= len(self._envs):
            raise RPCError(
                400,
                f"env_index {env_index} out of range [0, {len(self._envs)}).",
            )
        return body, lease_id, env_index

    async def _await_tracked_op(
        self,
        entry: _HostedEnv,
        coro: Awaitable[_ResultT],
        *,
        lease_id: str | None = None,
    ) -> _ResultT:
        """Run ``coro`` in a tracked child task so server teardown cancels only this op."""
        op_task: asyncio.Task[_ResultT] = asyncio.create_task(coro)  # type: ignore[arg-type]
        entry.register_task(op_task)
        try:
            return await op_task
        except asyncio.CancelledError:
            server_cancelled = op_task in self._server_cancelled_tasks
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
                raise RPCError(409, detail) from None
            raise
        finally:
            self._server_cancelled_tasks.discard(op_task)
            entry.unregister_task(op_task)

    async def _run_env_op(
        self,
        lease_id: str,
        env_index: int | None,
        fn: Callable[[_EnvOpSnapshot], Awaitable[_ResultT]],
        *,
        require_env_ready: bool = False,
    ) -> _ResultT:
        """Validate lease ownership, serialize per-env ops on ``op_lock``, and run in a child task."""
        async with self._lease_lock:
            rec, entry, created_lease = self._resolve_owned_env_locked(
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
                async with self._lease_lock:
                    cur = self._leases.get(lease_id)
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
                return await self._await_tracked_op(entry, fn(snap), lease_id=lease_id)
        except BaseException as exc:
            if created_lease:
                await self._rollback_created_lease(lease_id, lease_gen, exc)
            raise

    async def _call_env_reset(
        self,
        entry: _HostedEnv,
        *,
        seed: Any,
        options: Any,
        env_ids: Any,
        is_start: bool | None,
        extra_kwargs: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        async with self._lease_lock:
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

    async def _call_env_step(
        self,
        entry: _HostedEnv,
        env_obj: Any,
        action: Any,
    ) -> Any:
        if env_obj is None:
            raise RPCError(
                400,
                f"Environment index {entry.env_index} is not initialized; call reset() first.",
            )
        res = await entry.call(env_obj.step, action)
        entry.step_count += 1
        entry.paused = False
        return res

    def _effective_env_cfg(
        self, env_obj: Any, *, layers: Sequence[Any] | None = None
    ) -> Any:
        if self._env_cfg is not None:
            return self._env_cfg
        for target in _EnvInspector.walk_chain(env_obj, layers=layers):
            found, cfg_val = _EnvInspector.own_attr(target, "cfg")
            if found and cfg_val is not None:
                return cfg_val
        return None

    async def _prepare_entry_actions(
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
                env_cfg=self._effective_env_cfg(env_obj, layers=env_layers),
            )
        )
        if ctx.env_cfg is None:
            effective_cfg = self._effective_env_cfg(env_obj, layers=env_layers)
            if effective_cfg is not None:
                ctx = replace(ctx, env_cfg=effective_cfg)
        prepare_fn = _EnvInspector.resolve_method(
            env_obj, "prepare_actions", layers=env_layers
        )
        if callable(prepare_fn):
            return await entry.call(prepare_fn, raw_actions, ctx)
        return ActionContext.to_numpy(raw_actions)

    async def _handle_health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "env_name": self._manifest.name,
            "batched": self._manifest.batched,
            "num_envs": self._num_envs,
            "env_sizes": list(self._env_sizes),
            "capacity": self._capacity,
            "active_envs": sum(1 for e in self._envs if e.is_active),
            "free_envs": sum(1 for e in self._envs if e.is_free),
            "unhealthy_envs": sum(
                1
                for e in self._envs
                if e.env is not None
                and _EnvInspector.is_unhealthy_process_env(e.env, layers=e.env_layers)
            ),
            "warm_count": len(self._warm_sandboxes),
            "paused_envs": sum(1 for e in self._envs if e.paused),
            "envs": self.env_descriptors(),
            "methods": sorted(self._allowed_methods),
            "wrappers": list(self.wrappers),
            "meta": dict(self._meta),
            "lease_ttl_s": self._lease_ttl_s,
        }

    async def _handle_reset(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        if not lease_id:
            raise RPCError(400, "Missing 'lease_id' in /reset request.")
        group_id = body.get("group_id")
        seed = body.get("seed")
        options = body.get("options") if "options" in body else body.get("task")
        opt_group_id = options.get("group_id") if isinstance(options, Mapping) else None
        if (
            group_id is not None
            and opt_group_id is not None
            and str(group_id) != str(opt_group_id)
        ):
            raise RPCError(
                400,
                f"Conflicting group_id ({group_id!r}) and options['group_id'] "
                f"({opt_group_id!r}) in /reset.",
            )
        if group_id is None and opt_group_id is not None:
            group_id = opt_group_id
        env_ids = body.get("env_ids")
        is_start = body.get("is_start")
        extra_kwargs = dict(body.get("kwargs") or {})
        task_dict = dict(options) if isinstance(options, Mapping) else None

        created_lease = False
        async with self._lease_lock:
            if group_id is not None:
                gid_str = str(group_id)
                cancelled_at = self._cancelled_groups.get(gid_str)
                if cancelled_at is not None:
                    if time.monotonic() - cancelled_at < self._CANCELLED_GROUP_TTL_S:
                        raise RPCError(
                            409,
                            f"Group {gid_str!r} was cancelled; rejecting late /reset.",
                        )
                    self._cancelled_groups.pop(gid_str, None)
            existing = self._leases.get(lease_id)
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
                    candidate = self._envs[env_index]
                    if not candidate.is_free:
                        raise RPCError(
                            409,
                            f"Environment index {env_index} is already leased by another client.",
                        )
                    chosen_idx = env_index
                else:
                    free_ids = [e.env_index for e in self._envs if e.is_free]
                    if not free_ids:
                        raise RPCError(
                            409,
                            f"Requested 1 env but 0 of {len(self._envs)} are free.",
                        )
                    chosen_idx = free_ids[0]

                self._envs[chosen_idx].claim(lease_id)
                created_lease = True
                self._lease_gen += 1
                existing = _LeaseRecord(
                    lease_id=lease_id,
                    env_index=chosen_idx,
                    generation=self._lease_gen,
                    group_id=str(group_id) if group_id is not None else None,
                )
                self._leases[lease_id] = existing
            lease_gen = existing.generation
            entry = self._envs[existing.env_index]

        req_task = task_dict or {}

        async def _do_reset() -> tuple[Any, dict[str, Any]]:
            async with self._lease_lock:
                cur = self._leases.get(lease_id)
                if (
                    cur is None
                    or cur.generation != lease_gen
                    or entry.state is not _EnvState.LEASED
                    or entry.owner_lease_id != lease_id
                ):
                    raise RPCError(
                        409,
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
                        self._sandbox_requires_task_start
                        and (existing_sb_task or {}) != req_task
                    )
                    or (
                        existing_sb_mode is SandboxMode.INJECT
                        and not existing_sb.is_recyclable()
                    )
                )
            )
            prep = await self._prepare_env_runtime(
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
                async with self._lease_lock:
                    cur = self._leases.get(lease_id)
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
                        ) = self._commit_env_runtime_locked(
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
                    await self._close_uncommitted_runtime(
                        entry,
                        env_obj=displaced_env,
                        env_layers=displaced_layers,
                        sandbox=displaced_sb,
                    )
                    if (
                        displaced_sb is not None
                        and not self._closed
                        and self._warm_size > 0
                    ):
                        self._schedule_warm_refill()
                if not still_valid:
                    await self._close_uncommitted_runtime(
                        entry,
                        env_obj=prep.env if prep.created_env else None,
                        env_layers=prep.env_layers if prep.created_env else (),
                        sandbox=prep.sandbox if prep.created_sandbox else None,
                    )
                    raise RPCError(
                        409,
                        f"Lease {lease_id!r} was cancelled or expired during reset.",
                    )

            reset_options = options
            spec_meta = self._meta.get("spec")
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

            obs, info = await self._call_env_reset(
                entry,
                seed=seed,
                options=reset_options,
                env_ids=env_ids,
                is_start=is_start,
                extra_kwargs=extra_kwargs,
            )

            async with self._lease_lock:
                current = self._leases.get(lease_id)
                if (
                    current is None
                    or current.generation != lease_gen
                    or entry.state is not _EnvState.LEASED
                    or entry.owner_lease_id != lease_id
                ):
                    raise RPCError(
                        409,
                        f"Lease {lease_id!r} was cancelled or expired during reset.",
                    )
                current.last_heartbeat = time.monotonic()
            return obs, info

        try:
            async with entry.op_lock:
                obs, info = await self._await_tracked_op(
                    entry, _do_reset(), lease_id=lease_id
                )
        except BaseException as exc:
            if created_lease:
                await self._rollback_created_lease(lease_id, lease_gen, exc)
            raise

        reply_meta = {
            **self._meta,
            "num_envs": entry.num_envs,
        }
        return {
            "obs": obs,
            "info": info,
            "lease_id": lease_id,
            "env_index": entry.env_index,
            "methods": sorted(self._allowed_methods),
            "meta": reply_meta,
        }

    async def _handle_step(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        if "action" not in body:
            raise RPCError(400, "Missing 'action' in /step request.")
        action = body["action"]

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            result = await self._call_env_step(snap.entry, snap.env, action)
            return {"result": result}

        return await self._run_env_op(lease_id, env_index, _op)

    async def _handle_prepare_actions(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        raw_actions = body.get("actions")
        raw_context = body.get("action_context")
        if raw_context is None:
            raise RPCError(400, "Missing 'action_context' in /prepare_actions request.")

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            prepared = await self._prepare_entry_actions(
                snap.entry, snap.env, snap.env_layers, raw_actions, raw_context
            )
            return {"actions": prepared}

        return await self._run_env_op(lease_id, env_index, _op)

    async def _handle_chunk_step(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        actions = body.get("actions")
        raw_context = body.get("action_context")

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            step_actions = actions
            if snap.env is None:
                raise RPCError(
                    400,
                    f"Environment {self.name!r} does not implement chunk_step().",
                )
            if raw_context is not None:
                if isinstance(step_actions, Mapping) and "raw_actions" in step_actions:
                    prepared = await self._prepare_entry_actions(
                        snap.entry,
                        snap.env,
                        snap.env_layers,
                        step_actions["raw_actions"],
                        raw_context,
                    )
                    step_actions = {**step_actions, "actions": prepared}
                else:
                    step_actions = await self._prepare_entry_actions(
                        snap.entry, snap.env, snap.env_layers, step_actions, raw_context
                    )
            chunk_fn = _EnvInspector.resolve_method(
                snap.env, "chunk_step", layers=snap.env_layers
            )
            if not callable(chunk_fn):
                raise RPCError(
                    400,
                    f"Environment {type(snap.env).__name__} does not implement chunk_step().",
                )
            result = await snap.entry.call(chunk_fn, step_actions)
            snap.entry.step_count += 1
            snap.entry.paused = False
            return {"result": result}

        return await self._run_env_op(lease_id, env_index, _op)

    async def _handle_exec(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        command = body.get("command")
        if command is None:
            raise RPCError(400, "Missing 'command' in /exec request.")
        raw_timeout = body.get("timeout_s")
        timeout_s = float(raw_timeout) if raw_timeout is not None else None
        cwd = body.get("cwd")
        env_vars = body.get("env")

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            if snap.exec_sandbox is None:
                raise RPCError(
                    400,
                    f"Environment index {snap.entry.env_index} has no attached sandbox for exec().",
                )
            res = await snap.exec_sandbox.exec(
                command,
                timeout_s=timeout_s,
                cwd=cwd,
                env=dict(env_vars) if isinstance(env_vars, Mapping) else None,
            )
            return res.to_dict()

        return await self._run_env_op(lease_id, env_index, _op)

    async def _handle_put_file(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        rel_path = str(body.get("path") or "")
        content = body.get("content", b"")
        if isinstance(content, str):
            content = content.encode("utf-8")
        elif isinstance(content, (bytearray, memoryview)):
            content = bytes(content)

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            if snap.exec_sandbox is None:
                raise RPCError(
                    400,
                    f"Environment index {snap.entry.env_index} has no attached sandbox for put_file().",
                )
            try:
                await snap.exec_sandbox.put_file(rel_path, content)
            except ValueError as exc:
                raise RPCError(400, str(exc)) from exc
            return {"ok": True}

        return await self._run_env_op(lease_id, env_index, _op)

    async def _handle_get_file(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        rel_path = str(body.get("path") or "")

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            if snap.exec_sandbox is None:
                raise RPCError(
                    400,
                    f"Environment index {snap.entry.env_index} has no attached sandbox for get_file().",
                )
            try:
                content = await snap.exec_sandbox.get_file(rel_path)
            except ValueError as exc:
                raise RPCError(400, str(exc)) from exc
            except FileNotFoundError as exc:
                raise RPCError(404, str(exc)) from exc
            return {"content": content}

        return await self._run_env_op(lease_id, env_index, _op)

    async def _handle_evaluate(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        sample = body.get("sample")

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            eval_fn = (
                _EnvInspector.resolve_method(
                    snap.env, "evaluate", layers=snap.env_layers
                )
                if snap.env is not None
                else None
            )
            if not callable(eval_fn):
                raise RPCError(
                    400,
                    f"Environment {self.name!r} does not implement evaluate().",
                )
            effective_sample = sample if sample is not None else snap.entry.last_options
            raw = (
                await snap.entry.call(eval_fn, effective_sample)
                if effective_sample is not None
                else await snap.entry.call(eval_fn)
            )
            if isinstance(raw, EvalResult):
                return raw.to_dict()
            if isinstance(raw, Mapping):
                return EvalResult.from_dict(dict(raw)).to_dict()
            return EvalResult(reward=float(raw), success=float(raw) > 0.0).to_dict()

        return await self._run_env_op(lease_id, env_index, _op)

    async def _handle_fork(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        n = int(body.get("n", 1))
        if n <= 0:
            raise RPCError(400, f"Expected fork n > 0, got {n}.")
        raw_branch_ids = body.get("branch_lease_ids")
        requested_branch_ids: list[str] | None = None
        if raw_branch_ids is not None:
            if (
                not isinstance(raw_branch_ids, Sequence)
                or isinstance(raw_branch_ids, (str, bytes))
                or len(raw_branch_ids) != n
            ):
                raise RPCError(
                    400,
                    f"Expected branch_lease_ids of length {n}, got {raw_branch_ids!r}.",
                )
            requested_branch_ids = [str(item) for item in raw_branch_ids]
            if (
                any(not item for item in requested_branch_ids)
                or len(set(requested_branch_ids)) != n
            ):
                raise RPCError(
                    400,
                    f"Expected {n} unique non-empty branch_lease_ids, got {raw_branch_ids!r}.",
                )

        pending_fork: _PendingFork | None = None
        if requested_branch_ids is not None:
            pending_fork = _PendingFork(branch_ids=tuple(requested_branch_ids))
            async with self._lease_lock:
                if self._closed:
                    raise RPCError(503, f"EnvServer({self.name}) is closing.")
                active_owners = {
                    e.owner_lease_id for e in self._envs if e.owner_lease_id is not None
                }
                for b_lid in requested_branch_ids:
                    if (
                        b_lid in self._leases
                        or b_lid in self._pending_forks
                        or b_lid in active_owners
                    ):
                        raise RPCError(
                            409,
                            f"Branch lease_id {b_lid!r} is already in use.",
                        )
                for b_lid in requested_branch_ids:
                    self._pending_forks[b_lid] = pending_fork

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
                # Reserve n free branch instances under _lease_lock without inserting them
                # into self._leases yet so their TTL clock does not start until delivery.
                async with self._lease_lock:
                    cur_parent = self._leases.get(lease_id)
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
                    if self._manifest.physical or _EnvInspector.is_physical(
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
                    if self._closed:
                        raise RPCError(503, f"EnvServer({self.name}) is closing.")
                    if requested_branch_ids is not None:
                        active_owners = {
                            e.owner_lease_id
                            for e in self._envs
                            if e.owner_lease_id is not None
                        }
                        for b_lid in requested_branch_ids:
                            if b_lid in self._leases or b_lid in active_owners:
                                raise RPCError(
                                    409,
                                    f"Branch lease_id {b_lid!r} is already in use.",
                                )
                    free_ids = [
                        e.env_index
                        for e in self._envs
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
                        self._lease_gen += 1
                        b_gen = self._lease_gen
                        b_entry = self._envs[idx]
                        b_entry.claim(b_lease_id)
                        b_entry.register_task(cur_task)
                        branch_specs.append((b_lease_id, b_gen, b_entry))

                parent_state: Any = None
                if has_state_api:
                    parent_state = await self._invoke_env_hook(
                        parent_entry,
                        parent_env,
                        "get_state",
                        layers=parent_env_layers,
                    )

                # Phase 1: construct and hydrate every branch outside _lease_lock.
                for b_lease_id, b_gen, b_entry in branch_specs:
                    b_sb: Sandbox | None = None
                    b_sb_mode: SandboxMode = SandboxMode.NONE
                    b_sb_caps: SandboxCapabilities | None = None
                    b_env: Any | None = None
                    b_env_layers: tuple[Any, ...] = ()
                    try:
                        if parent_exec_sb is not None:
                            b_sb = await self._create_sandbox_instance(
                                lease_id=b_lease_id,
                                task=parent_options,
                                base_workdir=parent_exec_sb.workdir,
                            )
                            b_sb_mode = SandboxMode.INJECT
                            b_sb_caps = parent_sb_caps

                        if has_state_api:
                            b_prep = await self._prepare_env_runtime(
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
                            await self._invoke_env_hook(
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
                # BEFORE inserting branch leases into self._leases so slow cleanup
                # never eats into branch lease TTL.
                displaced_runtimes: list[
                    tuple[_HostedEnv, Any | None, tuple[Any, ...], Sandbox | None]
                ] = []
                async with self._lease_lock:
                    cur_parent = self._leases.get(lease_id)
                    still_valid = (
                        not self._closed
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
                            ) = self._commit_env_runtime_locked(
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
                        self._spawn_uncommitted_close(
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
                async with self._lease_lock:
                    cur_parent = self._leases.get(lease_id)
                    still_valid = (
                        not self._closed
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
                                and self._pending_forks.get(b_lease_id) is pending_fork
                            ):
                                self._pending_forks.pop(b_lease_id, None)
                            self._leases[b_lease_id] = _LeaseRecord(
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
                    self._spawn_uncommitted_close(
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
                    async with self._lease_lock:
                        for b_lid, b_entry in swapped_snapshot:
                            if (
                                b_entry.state is _EnvState.LEASED
                                and b_entry.owner_lease_id == b_lid
                            ):
                                td = self._detach_env_locked(
                                    b_entry, close_env=True, allow_recycle=False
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
                                td = self._detach_env_locked(
                                    b_entry, close_env=False, allow_recycle=False
                                )
                                if td is not None:
                                    rb_work.append(td)
                    if rb_work:
                        await self._finalize_detached_envs(rb_work)

                rb_task: asyncio.Task[None] = asyncio.create_task(_rollback_fork())
                self._pending_teardowns.add(rb_task)
                rb_task.add_done_callback(self._pending_teardowns.discard)
                await asyncio.shield(rb_task)
                raise
            finally:
                for _, _, b_entry in branch_specs:
                    b_entry.unregister_task(cur_task)

        try:
            return await self._run_env_op(
                lease_id, env_index, _op, require_env_ready=True
            )
        finally:
            if pending_fork is not None:
                for b_lid in pending_fork.branch_ids:
                    if self._pending_forks.get(b_lid) is pending_fork:
                        self._pending_forks.pop(b_lid, None)

    async def _handle_rpc(self, payload: Any) -> dict[str, Any]:
        body, lease_id, env_index = self._parse_lease_request(payload)
        method_name = body.get("method")
        if not isinstance(method_name, str) or not method_name:
            raise RPCError(400, "Missing 'method' in /rpc request.")
        if method_name.startswith("_"):
            raise RPCError(
                403,
                f"Private method {method_name!r} cannot be invoked over EnvServer /rpc.",
            )
        if (
            method_name in _EnvInspector.client_reserved_names()
            or method_name not in self._allowed_methods
        ):
            raise RPCError(
                404,
                f"Method {method_name!r} is not an exported public method of {self.name!r}.",
            )
        args = tuple(body.get("args") or ())
        kwargs = dict(body.get("kwargs") or {})

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            if snap.env is None:
                raise RPCError(
                    400,
                    f"Environment index {snap.entry.env_index} has no Python env instance.",
                )
            fn = _EnvInspector.resolve_method(
                snap.env, method_name, layers=snap.env_layers
            )
            if not callable(fn):
                raise RPCError(
                    404,
                    f"Method {method_name!r} not found on environment index {snap.entry.env_index}.",
                )
            result = await snap.entry.call(fn, *args, **kwargs)
            if method_name == "offload":
                async with self._lease_lock:
                    if not snap.entry.is_releasing and snap.entry.env is snap.env:
                        snap.entry.paused = True
            elif method_name == "onload":
                async with self._lease_lock:
                    if not snap.entry.is_releasing and snap.entry.env is snap.env:
                        snap.entry.paused = False
            return {"result": result}

        return await self._run_env_op(lease_id, env_index, _op)

    def _select_controlled_envs_locked(
        self,
        lease_id: str,
        env_index: int | None,
        *,
        allow_releasing: bool = False,
    ) -> list[_HostedEnv]:
        """Resolve hosted envs for ``/stop`` or ``/close_env`` while enforcing lease ownership."""
        if env_index is not None:
            idx = int(env_index)
            if idx < 0 or idx >= len(self._envs):
                raise RPCError(
                    400,
                    f"env_index {idx} out of range [0, {len(self._envs)}).",
                )
            entry = self._envs[idx]
            if (not allow_releasing and entry.is_releasing) or (
                entry.owner_lease_id is not None and entry.owner_lease_id != lease_id
            ):
                raise RPCError(
                    409,
                    f"Environment index {idx} is owned by another active lease.",
                )
            return [entry]
        rec = self._leases.get(lease_id)
        if rec is None:
            return []
        return [self._envs[rec.env_index]]

    async def _handle_stop(self, payload: Any) -> dict[str, Any]:
        """Invoke cooperative ``request_stop()`` out-of-band outside the env executor."""
        _, lease_id, env_index = self._parse_lease_request(payload)
        async with self._lease_lock:
            target_envs = self._select_controlled_envs_locked(
                lease_id, env_index, allow_releasing=True
            )
            env_snapshots = [
                (entry, entry.env, entry.env_layers)
                for entry in target_envs
                if entry.env is not None
            ]

        stopped = 0
        for entry, env_obj, env_layers in env_snapshots:
            stop_fn = _EnvInspector.resolve_method(
                env_obj, "request_stop", layers=env_layers
            )
            if callable(stop_fn):
                # Run outside entry.executor so blocked reset()/chunk_step() unblocks.
                await entry.call(stop_fn, out_of_band=True)
                stopped += 1
        return {"stopped": stopped}

    async def _handle_close_env(self, payload: Any) -> dict[str, Any]:
        """Close the caller's hosted env/sandbox atomically, propagating any ``close()`` error."""
        _, lease_id, env_index = self._parse_lease_request(payload)
        async with self._lease_lock:
            target_envs = self._select_controlled_envs_locked(lease_id, env_index)
            rec = self._leases.get(lease_id)
            if rec is not None and rec.env_index in {e.env_index for e in target_envs}:
                self._leases.pop(lease_id, None)
            detached: list[_EnvTeardown] = []
            for entry in target_envs:
                td = self._detach_env_locked(
                    entry,
                    close_env=True,
                    allow_recycle=False,
                )
                if td is not None:
                    detached.append(td)

        errors: list[BaseException] = []
        for td in detached:
            await asyncio.shield(
                self._spawn_teardown_task(
                    td,
                    collect_errors=errors,
                    wait_for_physical_drain=True,
                )
            )

        if errors:
            raise RPCError(500, f"Environment close failed: {errors[0]}") from errors[0]
        return {"closed": len(target_envs)}

    async def _handle_release(self, payload: Any) -> dict[str, Any]:
        _, lease_id, _ = self._parse_lease_request(payload)
        async with self._lease_lock:
            released, work = self._detach_lease_locked(lease_id)
        if work:
            await self._finalize_detached_envs(work)
        return {"released": released}

    async def _handle_heartbeat(self, payload: Any) -> dict[str, Any]:
        _, lease_id, _ = self._parse_lease_request(payload)
        async with self._lease_lock:
            rec = self._leases.get(lease_id)
            if rec is None:
                return {"ok": False}
            rec.last_heartbeat = time.monotonic()
        return {"ok": True}

    async def _set_paused(self, payload: Any, *, paused: bool) -> dict[str, Any]:
        _, lease_id, env_index = self._parse_lease_request(payload)
        async with self._lease_lock:
            if env_index is not None or lease_id:
                candidates = self._select_controlled_envs_locked(lease_id, env_index)
            else:
                candidates = [
                    e
                    for e in self._envs
                    if not e.is_releasing
                    and (e.owner_lease_id is None or e.owner_lease_id in self._leases)
                ]
            target_envs = sorted(candidates, key=lambda e: e.env_index)

        hook_name = "offload" if paused else "onload"
        count = 0
        for entry in target_envs:
            async with entry.op_lock:
                async with self._lease_lock:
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
                        if entry.owner_lease_id not in self._leases:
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

                toggled = await self._await_tracked_op(
                    entry, _toggle(), lease_id=lease_id or None
                )
                if toggled:
                    async with self._lease_lock:
                        if (
                            not entry.is_releasing
                            and entry.env is env_obj
                            and entry.sandbox is sb
                            and (entry.env is not None or entry.sandbox is not None)
                        ):
                            entry.paused = paused
                    count += 1
        return {"paused": paused, "count": count}

    async def _handle_pause(self, payload: Any) -> dict[str, Any]:
        return await self._set_paused(payload, paused=True)

    async def _handle_resume(self, payload: Any) -> dict[str, Any]:
        return await self._set_paused(payload, paused=False)

    async def _handle_prefetch(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        tasks = body.get("tasks") or []
        count = int(body.get("count", len(tasks) or self._warm_size))
        target = max(self._warm_size, count)
        created = await self._fill_warm_pool(target)
        return {"warm_count": len(self._warm_sandboxes), "created": created}

    async def _handle_cancel_group(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        raw_gid = body.get("group_id")
        if raw_gid is None or str(raw_gid) == "":
            return {"cancelled": 0}
        group_id = str(raw_gid)
        cancelled = 0
        cancel_work: list[_EnvTeardown] = []
        async with self._lease_lock:
            now = time.monotonic()
            self._cancelled_groups.pop(group_id, None)
            self._cancelled_groups[group_id] = now
            if len(self._cancelled_groups) > self._MAX_CANCELLED_GROUPS:
                cutoff = now - self._CANCELLED_GROUP_TTL_S
                while self._cancelled_groups:
                    oldest_gid, oldest_ts = next(iter(self._cancelled_groups.items()))
                    if (
                        oldest_ts <= cutoff
                        or len(self._cancelled_groups) > self._MAX_CANCELLED_GROUPS
                    ):
                        self._cancelled_groups.pop(oldest_gid, None)
                    else:
                        break
            matching = [
                lid for lid, rec in self._leases.items() if rec.group_id == group_id
            ]
            for lid in matching:
                rel, work = self._detach_lease_locked(lid)
                cancelled += rel
                cancel_work.extend(work)
        if cancel_work:
            await self._finalize_detached_envs(cancel_work)
        return {"cancelled": cancelled}

    def _register_routes(self, http: HTTPServer) -> None:
        http.get("/health", self._handle_health)
        http.post("/reset", self._handle_reset)
        http.post("/step", self._handle_step)
        http.post("/prepare_actions", self._handle_prepare_actions)
        http.post("/chunk_step", self._handle_chunk_step)
        http.post("/exec", self._handle_exec)
        http.post("/put_file", self._handle_put_file)
        http.post("/get_file", self._handle_get_file)
        http.post("/evaluate", self._handle_evaluate)
        http.post("/fork", self._handle_fork)
        http.post("/rpc", self._handle_rpc)
        http.post("/stop", self._handle_stop)
        http.post("/close_env", self._handle_close_env)
        http.post("/release", self._handle_release)
        http.post("/heartbeat", self._handle_heartbeat)
        http.post("/pause", self._handle_pause)
        http.post("/resume", self._handle_resume)
        http.post("/prefetch", self._handle_prefetch)
        http.post("/cancel_group", self._handle_cancel_group)

    def _is_in_process_local(self) -> bool:
        """Return True when this server hosts environments directly on the caller's event loop."""
        http = self._http_server
        return (
            http is not None
            and not self._closed
            and self._cluster is None
            and self._isolated_proc is None
            and not self._federated_endpoints
            and http.is_on_current_loop()
        )

    async def _dispatch_local(self, method: str, path: str, payload: Any = None) -> Any:
        """Invoke a registered HTTPServer route directly in-process without serialization."""
        http = self._http_server
        if http is None or self._closed:
            raise RPCError(503, "EnvServer is not running.")
        return await http.dispatch_local(method, path, payload)

    def _build_launch_spec(self, *, context: str) -> dict[str, Any]:
        """Build the JSON-serializable launch payload shared by isolated venvs and Ray shards."""
        return {
            "manifest": self._manifest.to_dict(strict_loader=True, context=context),
            "num_envs": list(self._env_sizes),
            "python": self._python,
            "sandbox": (
                self._sandbox_blueprint.to_config()
                if self._explicit_sandbox_override
                and self._sandbox_blueprint is not None
                else None
            ),
            "dir": str(self._env_dir),
            "warm_size": self._warm_size,
            "env_cfg": _EnvInspector.to_plain_data(self._env_cfg),
            "compression": self._compression,
            "device": (
                [str(d) if d is not None else None for d in self._env_devices]
                if len(self._env_devices) > 1
                else (str(self._device) if self._device is not None else None)
            ),
            "lease_ttl_s": self._lease_ttl_s,
            "seed_offset": self._seed_offset,
            "rank": self._rank,
            "wrappers": [w.to_dict(context=context) for w in self._wrappers],
        }

    def write_launch_spec(
        self,
        spec_path: Path,
        *,
        ready_path: Path | None = None,
        announce_banner: bool = False,
        unlink_spec: bool = False,
        parent_pid: int | None = None,
    ) -> None:
        """Write a JSON launch specification for ``python -m rlinf.envs.serving.process``."""
        spec_data = {
            **self._build_launch_spec(context="Isolated venv EnvServer"),
            "host": self._host,
            "port": self._port,
            "total_num_processes": self._total_num_processes,
            "worker_info": _EnvInspector.serialize_worker_info(self._worker_info),
            "ready_file": str(ready_path) if ready_path is not None else None,
            "announce_banner": announce_banner,
            "unlink_spec": unlink_spec,
            "parent_pid": parent_pid,
        }
        spec_path.write_text(json.dumps(spec_data), encoding="utf-8")

    def build_subprocess_env(
        self, target_python: str | Path | None = None
    ) -> dict[str, str]:
        """Build the environment dict for launching this server in an isolated interpreter."""
        py_path = target_python if target_python is not None else self.target_python
        return IsolatedVenvProcess.build_env(
            py_path,
            manifest_env_vars=self._manifest.env_vars,
        )

    async def _start_isolated_venv_subprocess(self, target_python: str) -> str:
        """Spawn ``<target_python> -m rlinf.envs.serving.process`` and return its bound URL."""
        proc_owner = IsolatedVenvProcess()
        self._isolated_proc = proc_owner
        info = await proc_owner.start(
            target_python,
            write_spec=lambda sp, rp: self.write_launch_spec(
                sp, ready_path=rp, parent_pid=os.getpid()
            ),
            env=self.build_subprocess_env(target_python),
        )
        if isinstance(info.get("envs"), list):
            self._external_envs = [dict(e) for e in info["envs"]]
            self._env_sizes = tuple(
                int(e.get("num_envs", 1)) for e in self._external_envs
            )
            self._num_envs = sum(self._env_sizes)
            self._capacity = len(self._external_envs)
        if isinstance(info.get("methods"), list):
            self._allowed_methods.update(str(m) for m in info["methods"])
        if isinstance(info.get("meta"), Mapping):
            self._meta.update(dict(info["meta"]))
        self._external_warm_count = int(info.get("warm_count", 0))
        return str(info["url"])

    async def _start_cluster_shards(self) -> None:
        """Launch one ``EnvServerShardWorker`` per Ray placement rank with head discovery."""
        from .cluster import ClusterShardManager

        assert self._cluster is not None
        manager = ClusterShardManager()
        self._cluster_manager = manager
        head_http = await manager.start(
            env_name=self._manifest.name,
            batched=self._manifest.batched,
            wrappers=list(self.wrappers),
            shard_spec=self._build_launch_spec(context="Cluster EnvServer"),
            cluster=self._cluster,
            placement=self._placement,
            host=self._host,
            port=self._port,
            compression=self._compression,
        )
        self._cluster_envs = manager.envs
        self._allowed_methods = set(manager.methods)
        self._meta = dict(manager.meta)
        self._env_sizes = tuple(int(e.get("num_envs", 1)) for e in manager.envs)
        self._num_envs = sum(self._env_sizes)
        self._capacity = len(manager.envs)
        self._external_warm_count = int(manager.warm_count)
        self._http_server = head_http

    async def _start_federated_head(self) -> None:
        """Start a Ray-free head discovery endpoint aggregating remote ``EnvServer`` shards."""
        aggregator = _ShardHeadAggregator(
            self._federated_endpoints,
            env_name=None
            if self._manifest.name == "federated_env"
            else self._manifest.name,
            batched=None,
            probe_timeout_s=5.0,
        )
        initial_payload, healthy_on_start = await aggregator.collect(
            strict_consistency=True
        )
        if healthy_on_start == 0:
            raise RuntimeError(
                f"Expected at least one reachable backend EnvServer among "
                f"{list(self._federated_endpoints)!r}, found none."
            )

        def _sync_snapshot(payload: dict[str, Any]) -> None:
            env_name = str(payload.get("env_name") or self._manifest.name)
            batched = bool(payload.get("batched", self._manifest.batched))
            if self._manifest.name != env_name or self._manifest.batched != batched:
                self._manifest = replace(
                    self._manifest,
                    name=env_name,
                    batched=batched,
                )
            self._federated_envs = [dict(item) for item in payload.get("envs", ())]
            self._allowed_methods = set(payload.get("methods", ()))
            self._meta = dict(payload.get("meta") or {})
            sizes = tuple(int(s) for s in payload.get("env_sizes", ()))
            self._env_sizes = sizes if sizes else (1,)
            self._num_envs = int(payload.get("num_envs", 0))
            self._capacity = int(payload.get("capacity", 0))
            self._external_warm_count = int(payload.get("warm_count", 0))

        _sync_snapshot(initial_payload)

        head_http = HTTPServer(
            host=self._host,
            port=self._port,
            compression=self._compression,
            device=None,
        )

        async def _head_health() -> dict[str, Any]:
            payload, healthy_n = await aggregator.collect(strict_consistency=False)
            if healthy_n > 0:
                _sync_snapshot(payload)
            return payload

        head_http.get("/health", _head_health)
        await head_http.start()
        self._http_server = head_http

    async def _start_impl(self) -> None:
        if self._federated_endpoints:
            await self._start_federated_head()
            if self._closed:
                raise asyncio.CancelledError
            self._started = True
            return

        if self._cluster is not None:
            await self._start_cluster_shards()
            if self._closed:
                raise asyncio.CancelledError
            self._started = True
            return

        target_py = self.target_python
        if target_py is not None:
            self._external_url = await self._start_isolated_venv_subprocess(target_py)
            if self._closed:
                raise asyncio.CancelledError
            self._started = True
            return

        self._envs = [
            _HostedEnv(
                env_index=idx,
                num_envs=size,
                seed_offset=self._seed_offset + idx,
                total_num_processes=self._total_num_processes,
                device=self._env_devices[idx % len(self._env_devices)],
            )
            for idx, size in enumerate(self._env_sizes)
        ]

        if self._manifest.batched:
            for entry in self._envs:
                if self._closed:
                    raise asyncio.CancelledError
                await self._ensure_env_instance(entry)
        else:
            factory = self._resolve_factory()
            effective_sb, sb_mode, _ = self._resolve_sandbox_mode(factory)
            target_cls = _EnvInspector.unwrap_factory(factory)
            if isinstance(target_cls, type):
                self._allowed_methods.update(
                    _EnvInspector.collect_class_methods(target_cls)
                )
            for spec in self._wrappers:
                wrapper_cls = spec.resolve_wrapper_class()
                if wrapper_cls is not None:
                    self._allowed_methods.update(
                        _EnvInspector.collect_class_methods(wrapper_cls)
                    )
            if (
                sb_mode is SandboxMode.HOST
                and isinstance(effective_sb, ProcessSandbox)
                and effective_sb.offload is OffloadMode.PROCESS_RESPAWN
            ):
                self._allowed_methods.update(("offload", "onload"))
            factory_spec = _EnvInspector.extract_factory_spec(factory, self._env_cfg)
            if factory_spec:
                self._meta["spec"] = factory_spec
            if self._warm_size > 0:
                await self._fill_warm_pool(self._warm_size)

        if self._closed:
            raise asyncio.CancelledError

        http_device = (
            self._device
            if (len(self._env_devices) == 1 and HTTPServer.has_torch())
            else None
        )
        if http_device is None and self._device is not None:
            if self._meta.get("device") == str(self._device):
                self._meta["device"] = None
        http = HTTPServer(
            host=self._host,
            port=self._port,
            compression=self._compression,
            device=http_device,
        )
        self._register_routes(http)
        self._http_server = http
        await http.start()
        if self._closed:
            raise asyncio.CancelledError
        if self._lease_ttl_s is not None:
            self._reaper_task = asyncio.create_task(self._reap_expired_leases_loop())
        self._started = True

    async def start(self) -> EnvServer[EnvT]:
        """Start serving environments and bind the HTTP/Connection endpoint."""
        if self._closed:
            raise RuntimeError("Cannot restart a closed EnvServer.")
        if self._started:
            return self

        if self._start_task is None:
            self._start_task = asyncio.create_task(self._start_impl())
        task = self._start_task
        try:
            await asyncio.shield(task)
            if self._closed:
                raise RuntimeError("EnvServer was closed during startup.")
            return self
        except asyncio.CancelledError:
            closed_concurrently = self._closed
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            await self.close()
            if closed_concurrently:
                raise RuntimeError("EnvServer was closed during startup.") from None
            raise
        except BaseException:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            await self.close()
            raise
        finally:
            if self._start_task is task and task.done():
                self._start_task = None

    async def close(self) -> None:
        """Idempotently shut down HTTP server, workers, sandboxes, and hosted envs."""
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close_impl())
        await asyncio.shield(self._close_task)

    async def _close_impl(self) -> None:
        start_task = self._start_task
        if start_task is not None and not start_task.done():
            start_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await start_task

        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reaper_task
            self._reaper_task = None

        if self._warm_refill_task is not None:
            # Let any in-flight sandbox creation observe self._closed=True and close cleanly.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._warm_refill_task
            self._warm_refill_task = None

        if self._cluster_manager is not None:
            manager = self._cluster_manager
            self._cluster_manager = None
            self._http_server = None
            await manager.close()

        if self._http_server is not None:
            srv = self._http_server
            self._http_server = None
            with contextlib.suppress(Exception):
                await srv.close()

        if self._isolated_proc is not None:
            proc_owner = self._isolated_proc
            self._isolated_proc = None
            await asyncio.to_thread(proc_owner.terminate_sync)

        # Drain any in-flight lease teardowns before closing remaining slots so
        # no slot ever runs two overlapping teardowns concurrently.
        while self._pending_teardowns:
            await asyncio.gather(*list(self._pending_teardowns), return_exceptions=True)

        close_work: list[_EnvTeardown] = []
        async with self._lease_lock:
            for pf in self._pending_forks.values():
                pf.cancelled = True
            self._pending_forks.clear()
            for entry in self._envs:
                td = self._detach_env_locked(
                    entry,
                    close_env=True,
                    allow_recycle=False,
                )
                if td is not None:
                    close_work.append(td)
        if close_work:
            await self._finalize_detached_envs(close_work)
        while self._pending_teardowns:
            await asyncio.gather(*list(self._pending_teardowns), return_exceptions=True)
        # Wait for deferred cleanup (stuck worker threads finishing before env/sandbox close)
        # instead of cancelling it, then shut down executors.
        while self._deferred_releases:
            await asyncio.gather(*list(self._deferred_releases), return_exceptions=True)
        for entry in self._envs:
            await asyncio.to_thread(entry.shutdown_executor)
        self._envs.clear()
        self._leases.clear()

        for sb in self._warm_sandboxes:
            with contextlib.suppress(Exception):
                await sb.close()
        self._warm_sandboxes.clear()

    async def serve_forever(
        self,
        *,
        on_ready: Callable[[EnvServer[EnvT]], None] | None = None,
        on_start_error: Callable[[BaseException], None] | None = None,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Start this server and run until ``SIGINT``/``SIGTERM`` or ``stop_event``.

        Cancels an in-progress :meth:`start` if a termination signal arrives
        before startup finishes, and always runs :meth:`close` on exit.
        """
        stop = stop_event or asyncio.Event()
        loop = asyncio.get_running_loop()
        installed_signals: list[signal.Signals] = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
                installed_signals.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        start_task: asyncio.Task[EnvServer[EnvT]] | None = None
        stop_task: asyncio.Task[bool] | None = None
        try:
            start_task = asyncio.create_task(self.start())
            stop_task = asyncio.create_task(stop.wait())
            done, _ = await asyncio.wait(
                (start_task, stop_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if start_task in done:
                stop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stop_task
                stop_task = None
                try:
                    await start_task
                except BaseException as exc:
                    if on_start_error is not None:
                        on_start_error(exc)
                    raise
                finally:
                    start_task = None
            else:
                stop_task = None
                start_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await start_task
                start_task = None
                return
            if on_ready is not None:
                on_ready(self)
            await stop.wait()
        finally:
            for pending_task in (start_task, stop_task):
                if pending_task is not None:
                    if not pending_task.done():
                        pending_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await pending_task
            for sig in installed_signals:
                with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                    loop.remove_signal_handler(sig)
            await self.close()

    async def __aenter__(self) -> EnvServer[EnvT]:
        return await self.start()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()

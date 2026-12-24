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

"""Unified async and sync environment clients (:class:`EnvClient`, :class:`SyncEnvClient`).

Every :class:`EnvClient` instance owns one lightweight ``lease_id`` and talks
directly to the :class:`EnvServer` shard(s) hosting its environments over
:class:`rlinf.scheduler.HTTPClient` (zero ``torch`` and zero ``ray`` required).

- Before ``reset()``: inspect ``health()``, ``pause()``, ``resume()``,
  ``prefetch()``, and ``cancel_group()``.
- Multi-instance indexing: ``client[i]`` returns a same-type :class:`EnvClient`
  bound directly to hosted environment index ``i`` on its owning shard, and
  ``len(client)`` returns the number of hosted instances.
- Forking: ``await client.fork(n)`` returns ``list[EnvClient]`` supporting
  recursive branching with the identical API.
- Transparent typed RPC: public methods advertised by ``GET /health`` forward
  automatically over ``POST /rpc``, while static metadata (``num_envs``,
  ``device``, ``spec``, ``supports_cooperative_stop``) is cached locally.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import threading
import uuid
import zlib
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypedDict, TypeVar, cast, overload

import aiohttp

from rlinf.scheduler.connection.http import (
    HTTPClient,
    HTTPServer,
    RPCError,
    TransportMode,
)
from rlinf.scheduler.transport.codec import CompressionCodec
from rlinf.scheduler.transport.errors import TransportError

from ..env import ActionContext, EvalResult, ShardConfig
from ..sandbox import ExecResult, Sandbox
from ..wrappers.spec import WrapperLike
from .inspector import STOPPED_HTTP_STATUS, _EnvInspector
from .server import EnvServer
from .topology import ShardTopologyAggregator, merge_env_meta

if TYPE_CHECKING:
    import torch

    from rlinf.scheduler.cluster import Cluster
    from rlinf.scheduler.placement import PlacementStrategy

logger = logging.getLogger(__name__)

EnvT = TypeVar("EnvT")
_LaunchEnvT = TypeVar("_LaunchEnvT")


def _is_shard_unavailable_error(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates an unreachable, dead, or restarting shard.

    Excludes request timeouts (``TimeoutError`` subclasses ``OSError`` in Python 3.11+)
    because a slow ``/reset`` that times out may still hold an active lease on a live shard.
    """
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return False
    if isinstance(exc, RPCError):
        return exc.status in (502, 503, 504)
    return isinstance(
        exc,
        (
            ConnectionError,
            EOFError,
            TransportError,
            aiohttp.ClientConnectionError,
            aiohttp.ServerDisconnectedError,
        ),
    )


class _EnvEndpointOptional(TypedDict, total=False):
    device: str | None


class EnvEndpointInfo(_EnvEndpointOptional):
    """Discovery metadata for one hosted environment instance."""

    url: str
    env_index: int
    global_index: int
    num_envs: int
    seed_offset: int
    total_num_processes: int


_DEFAULT_TIMEOUT: Any = object()


class _InProcessHTTPClient:
    """Zero-copy transport facade for an :class:`EnvClient` talking to its own in-process :class:`EnvServer`."""

    def __init__(self, server: EnvServer[Any]) -> None:
        self._server = server

    @property
    def transport(self) -> str:
        return "in-process"

    async def _call(
        self,
        method: str,
        path: str,
        payload: Any,
        *,
        timeout_s: float | None,
    ) -> Any:
        coro = self._server._dispatch_local(method, path, payload)
        if timeout_s is None:
            return await coro
        try:
            return await asyncio.wait_for(coro, timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            # Normalize asyncio.TimeoutError to built-in TimeoutError on Python 3.10.
            raise TimeoutError(
                f"In-process {method} {path} timed out after {timeout_s}s."
            ) from exc

    async def get(self, path: str, *, timeout_s: float | None = None) -> Any:
        return await self._call("GET", path, None, timeout_s=timeout_s)

    async def post(
        self,
        path: str,
        payload: Any = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        return await self._call("POST", path, payload, timeout_s=timeout_s)

    async def close(self) -> None:
        return None


class EnvClient(Generic[EnvT]):
    """Asynchronous client for one or more :class:`EnvServer` shards."""

    def __init__(
        self,
        endpoint: str | Sequence[str],
        *,
        env_index: int | None = None,
        transport: TransportMode = "auto",
        compression: CompressionCodec = "none",
        device: str | torch.device | None = None,
        timeout_s: float | None = None,
        heartbeat_interval_s: float | None = None,
    ) -> None:
        """Connect to an existing :class:`EnvServer` at ``endpoint``.

        To launch and manage a local :class:`EnvServer` automatically
        (in-process on the current interpreter or isolated when ``dir`` provides
        a separate venv), use :meth:`EnvClient.launch`.
        """
        if isinstance(endpoint, str):
            seed_urls = [endpoint.rstrip("/")] if endpoint.strip() else []
        else:
            seed_urls = [str(u).rstrip("/") for u in endpoint if str(u).strip()]
        if not seed_urls:
            raise ValueError(
                "EnvClient() requires at least one non-empty HTTP endpoint URL."
            )
        self._init_state(
            seed_urls=seed_urls,
            env_index=env_index,
            lease_id=None,
            transport=transport,
            compression=compression,
            device=device,
            timeout_s=timeout_s,
            heartbeat_interval_s=heartbeat_interval_s,
            managed_server=None,
            shared_clients=None,
            root_owner=True,
            root_client=None,
            env_table=None,
            methods=None,
            meta=None,
            bound_url=None,
            local_env_index=None,
            bound_env_num_envs=None,
            lease_active=False,
        )

    def _init_state(
        self,
        *,
        seed_urls: list[str],
        env_index: int | None,
        lease_id: str | None,
        transport: TransportMode,
        compression: CompressionCodec,
        device: str | torch.device | None,
        timeout_s: float | None,
        heartbeat_interval_s: float | None,
        managed_server: EnvServer[Any] | None,
        shared_clients: dict[str, HTTPClient | _InProcessHTTPClient] | None,
        root_owner: bool,
        root_client: EnvClient[Any] | None,
        env_table: list[EnvEndpointInfo] | None,
        methods: frozenset[str] | None,
        meta: dict[str, Any] | None,
        bound_url: str | None,
        local_env_index: int | None,
        bound_env_num_envs: int | None,
        lease_active: bool,
        server_lease_ttl_s: float | None = None,
        wrappers: Sequence[str] | None = None,
    ) -> None:
        self._seed_urls: list[str] = seed_urls
        self._requested_env_index: int | None = (
            int(env_index) if env_index is not None else None
        )
        self._lease_id: str = lease_id or f"lease-{uuid.uuid4().hex[:12]}"
        self._transport: TransportMode = transport
        self._compression: CompressionCodec = compression
        self._device = _EnvInspector.normalize_device(device)
        self._timeout_s: float | None = (
            float(timeout_s) if timeout_s is not None else None
        )
        self._heartbeat_interval_s: float | None = (
            float(heartbeat_interval_s) if heartbeat_interval_s is not None else None
        )
        self._server_lease_ttl_s: float | None = (
            float(server_lease_ttl_s) if server_lease_ttl_s is not None else None
        )

        self._managed_server: EnvServer[Any] | None = managed_server
        self._shared_clients: dict[str, HTTPClient | _InProcessHTTPClient] = (
            shared_clients if shared_clients is not None else {}
        )
        self._root_owner: bool = root_owner
        self._root_client: EnvClient[Any] = (
            self if root_owner or root_client is None else root_client
        )
        self._child_views: set[EnvClient[Any]] = set()
        self._indexed_views: dict[int, EnvClient[EnvT]] = {}
        self._pending_branch_leases: dict[str, str] = {}
        self._own_pending_branch_leases: set[str] = set()
        self._parent_view: EnvClient[Any] | None = None
        self._parent_view_index: int | None = None

        self._env_table: list[EnvEndpointInfo] = (
            list(env_table) if env_table is not None else []
        )
        self._methods: frozenset[str] = methods if methods is not None else frozenset()
        self._wrappers: tuple[str, ...] = tuple(wrappers) if wrappers else ()
        self._meta: dict[str, Any] = dict(meta) if meta is not None else {}
        self._bound_url: str | None = bound_url
        self._pending_reset_url: str | None = None
        self._maybe_leased_urls: set[str] = set()
        self._in_flight_resets: dict[str, int] = {}
        self._local_env_index: int | None = local_env_index
        self._assigned_env_index: int | None = local_env_index
        self._bound_env_num_envs: int | None = bound_env_num_envs
        self._lease_active: bool = lease_active
        self._ordered_shard_urls: list[str] = []
        self._shard_free_envs: dict[str, int] = {}
        self._unhealthy_urls: set[str] = set()
        self._topology: ShardTopologyAggregator | None = None
        self._discovered: bool = env_table is not None and methods is not None
        self._closed: bool = False
        self._connect_lock: asyncio.Lock | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._rr_counter: int = 0

    @classmethod
    def _from_managed_server(
        cls,
        server: EnvServer[_LaunchEnvT],
        *,
        transport: TransportMode,
        compression: CompressionCodec,
        device: str | torch.device | None,
        timeout_s: float | None,
    ) -> EnvClient[_LaunchEnvT]:
        inst = cast(EnvClient[_LaunchEnvT], cls.__new__(cls))
        inst._init_state(
            seed_urls=[],
            env_index=None,
            lease_id=None,
            transport=transport,
            compression=compression,
            device=device,
            timeout_s=timeout_s,
            heartbeat_interval_s=None,
            managed_server=server,
            shared_clients=None,
            root_owner=True,
            root_client=None,
            env_table=None,
            methods=None,
            meta=None,
            bound_url=None,
            local_env_index=None,
            bound_env_num_envs=None,
            lease_active=False,
        )
        return inst

    @classmethod
    def _from_bound_env(
        cls,
        *,
        shard_url: str,
        local_env_index: int,
        bound_env_num_envs: int,
        lease_id: str | None,
        parent: EnvClient[_LaunchEnvT],
        env_table: list[EnvEndpointInfo],
        lease_active: bool,
    ) -> EnvClient[_LaunchEnvT]:
        child_meta = dict(parent._meta)
        child_meta["num_envs"] = bound_env_num_envs
        inst = cast(EnvClient[_LaunchEnvT], cls.__new__(cls))
        inst._init_state(
            seed_urls=[shard_url],
            env_index=local_env_index,
            lease_id=lease_id,
            transport=parent._transport,
            compression=parent._compression,
            device=parent._device,
            timeout_s=parent._timeout_s,
            heartbeat_interval_s=parent._heartbeat_interval_s,
            managed_server=None,
            shared_clients=parent._shared_clients,
            root_owner=False,
            root_client=parent._root_client,
            env_table=env_table,
            methods=parent._methods,
            meta=child_meta,
            bound_url=shard_url,
            local_env_index=local_env_index,
            bound_env_num_envs=bound_env_num_envs,
            lease_active=lease_active,
            server_lease_ttl_s=parent._server_lease_ttl_s,
            wrappers=parent._wrappers,
        )
        return inst

    @overload
    @classmethod
    def launch(
        cls,
        target: type[_LaunchEnvT],
        *,
        batched: bool | None = None,
        num_envs: int | Sequence[int] = 1,
        dir: str | Path = ".rlinf",
        python: str | Path | None = None,
        sandbox: Sandbox | None = None,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        warm_size: int = 0,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        transport: TransportMode = "auto",
        timeout_s: float | None = None,
    ) -> EnvClient[_LaunchEnvT]: ...

    @overload
    @classmethod
    def launch(
        cls,
        target: Callable[..., _LaunchEnvT],
        *,
        batched: bool | None = None,
        num_envs: int | Sequence[int] = 1,
        dir: str | Path = ".rlinf",
        python: str | Path | None = None,
        sandbox: Sandbox | None = None,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        warm_size: int = 0,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        transport: TransportMode = "auto",
        timeout_s: float | None = None,
    ) -> EnvClient[_LaunchEnvT]: ...

    @overload
    @classmethod
    def launch(
        cls,
        target: str,
        *,
        num_envs: int | Sequence[int] = 1,
        dir: str | Path = ".rlinf",
        python: str | Path | None = None,
        sandbox: Sandbox | None = None,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        warm_size: int = 0,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        transport: TransportMode = "auto",
        timeout_s: float | None = None,
    ) -> EnvClient[Any]: ...

    @classmethod
    def launch(
        cls,
        target: str | type[Any] | Callable[..., Any],
        *,
        batched: bool | None = None,
        num_envs: int | Sequence[int] = 1,
        dir: str | Path = ".rlinf",
        python: str | Path | None = None,
        sandbox: Sandbox | None = None,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        warm_size: int = 0,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        lease_ttl_s: float | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        transport: TransportMode = "auto",
        timeout_s: float | None = None,
    ) -> EnvClient[Any]:
        """Create an :class:`EnvClient` backed by a managed :class:`EnvServer`.

        The managed server starts automatically on ``async with`` / ``with client.sync()``
        entry or first call, and shuts down cleanly when this client closes.
        """
        if isinstance(target, str):
            if batched is not None:
                raise ValueError(
                    f"Cannot pass batched={batched!r} when launching registered "
                    f"environment {target!r} by name; batched comes from its manifest."
                )
            server: EnvServer[Any] = EnvServer.from_name(
                target,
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
        else:
            server = EnvServer(
                target,
                batched=batched,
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
        client_device: Any = (
            None
            if isinstance(device, Sequence) and not isinstance(device, (str, bytes))
            else device
        )
        return cls._from_managed_server(
            server,
            transport=transport,
            compression=compression,
            device=client_device,
            timeout_s=timeout_s,
        )

    @property
    def lease_id(self) -> str:
        """Unique lease identifier owned by this client instance."""
        return self._lease_id

    @property
    def env_index(self) -> int | None:
        """Bound or dynamically assigned local environment index on the active shard."""
        return (
            self._local_env_index
            if self._local_env_index is not None
            else self._assigned_env_index
        )

    @property
    def envs(self) -> tuple[EnvEndpointInfo, ...]:
        """Discovered hosted environment descriptors from ``GET /health``."""
        return tuple(EnvEndpointInfo(**entry) for entry in self._env_table)

    def __len__(self) -> int:
        """Return the number of hosted environment instances visible through this client."""
        if self._discovered:
            return len(self._env_table)
        if self._managed_server is not None:
            return len(self._managed_server)
        return 0

    def __iter__(self) -> Iterator[EnvClient[EnvT]]:
        """Iterate over bound views for each hosted environment instance."""
        if self._closed:
            raise RuntimeError("EnvClient has been closed.")
        if not self._discovered:
            raise RuntimeError(
                "Call connect() (or enter `async with`) before iterating over EnvClient."
            )
        for idx in range(len(self._env_table)):
            yield self[idx]

    @property
    def url(self) -> str:
        """Active shard URL (or primary discovery URL before binding)."""
        if self._bound_url is not None:
            return self._bound_url
        if self._seed_urls:
            return self._seed_urls[0]
        if self._managed_server is not None and self._managed_server.is_running:
            return self._managed_server.url
        raise RuntimeError("EnvClient is not connected yet.")

    @property
    def methods(self) -> frozenset[str]:
        """Whitelisted public methods advertised by the target :class:`EnvServer`."""
        return self._methods

    @property
    def wrappers(self) -> tuple[str, ...]:
        """Ordered server-side wrapper names (innermost to outermost)."""
        if self._discovered:
            return self._wrappers
        if self._managed_server is not None:
            return self._managed_server.wrappers
        return self._wrappers

    @property
    def num_envs(self) -> int:
        """Total parallel environments represented by this client handle (zero network RPC)."""
        if self._bound_env_num_envs is not None:
            return self._bound_env_num_envs
        if self._env_table:
            return sum(int(entry.get("num_envs", 1)) for entry in self._env_table)
        if self._managed_server is not None:
            return self._managed_server.num_envs
        return int(self._meta.get("num_envs", 1))

    @property
    def device(self) -> Any:
        """Cached device reported by the environment (zero network RPC)."""
        dev: Any = None
        if self._local_env_index is not None:
            if len(self._env_table) == 1:
                dev = self._env_table[0].get("device")
            elif self._bound_url is not None:
                for entry in self._env_table:
                    if (
                        str(entry["url"]).rstrip("/") == self._bound_url
                        and int(entry["env_index"]) == self._local_env_index
                    ):
                        dev = entry.get("device")
                        break
        if dev is None:
            dev = self._meta.get("device")
        if dev is None or (
            isinstance(dev, Sequence) and not isinstance(dev, (str, bytes, bytearray))
        ):
            return None
        try:
            import torch

            return torch.device(dev)
        except ImportError:
            return dev

    @property
    def spec(self) -> dict[str, Any]:
        """Cached static environment spec reported on ``GET /health``."""
        return dict(self._meta.get("spec") or {})

    @property
    def supports_cooperative_stop(self) -> bool:
        """Cached cooperative-stop capability flag (zero network RPC)."""
        return bool(self._meta.get("supports_cooperative_stop", False))

    def _bounded_timeout(self, cap_s: float) -> float:
        return cap_s if self._timeout_s is None else min(cap_s, self._timeout_s)

    def _get_http_client(self, url: str) -> HTTPClient | _InProcessHTTPClient:
        normalized = url.rstrip("/")
        client = self._shared_clients.get(normalized)
        if client is None:
            managed = self._root_client._managed_server
            if (
                self._transport == "auto"
                and managed is not None
                and managed._is_in_process_local()
                and normalized == managed.url.rstrip("/")
            ):
                client = _InProcessHTTPClient(managed)
            else:
                client = HTTPClient(
                    normalized,
                    transport=self._transport,
                    compression=self._compression,
                    device=self._device if HTTPServer.has_torch() else None,
                    timeout_s=self._timeout_s,
                )
            self._shared_clients[normalized] = client
        return client

    def _unique_shard_urls(self, *, include_unhealthy: bool = False) -> list[str]:
        seen: list[str] = []
        for entry in self._env_table:
            u = str(entry["url"]).rstrip("/")
            if not include_unhealthy and u in self._unhealthy_urls:
                continue
            if u not in seen:
                seen.append(u)
        # Only fall back to discovery seed URLs before topology discovery populates
        # _env_table; never direct data-plane RPCs at a /health-only discovery head
        # just because every discovered backend shard is currently marked unhealthy.
        if not seen and not self._env_table and self._seed_urls:
            for seed in self._seed_urls:
                if (
                    include_unhealthy or seed not in self._unhealthy_urls
                ) and seed not in seen:
                    seen.append(seed)
        return seen

    def _validate_discovered_shard(
        self,
        env_name: str,
        envs: list[EnvEndpointInfo],
        *,
        expected_env_name: str | None,
        expected_seed_offset: int | None,
        expected_total_num_processes: int | None,
    ) -> None:
        if expected_env_name is not None and env_name != expected_env_name:
            raise ValueError(
                f"Expected environment {expected_env_name!r}, "
                f"but server at {self._seed_urls[0]!r} serves {env_name!r}."
            )
        if expected_seed_offset is None and expected_total_num_processes is None:
            return
        check_envs = envs
        if self._requested_env_index is not None:
            if 0 <= self._requested_env_index < len(envs):
                check_envs = [envs[self._requested_env_index]]
            else:
                raise ValueError(
                    f"Requested env_index={self._requested_env_index} out of range for "
                    f"server with {len(envs)} hosted env instance(s)."
                )
        matched = any(
            (
                expected_seed_offset is None
                or int(entry.get("seed_offset", -1)) == expected_seed_offset
            )
            and (
                expected_total_num_processes is None
                or int(entry.get("total_num_processes", -1))
                == expected_total_num_processes
            )
            for entry in check_envs
        )
        if not matched:
            raise ValueError(
                f"Shard metadata mismatch at {self._seed_urls[0]!r}: expected "
                f"(seed_offset={expected_seed_offset}, "
                f"total_num_processes={expected_total_num_processes}), "
                f"found envs={check_envs}."
            )

    def _effective_heartbeat_interval_s(self) -> float:
        if self._heartbeat_interval_s is not None:
            return self._heartbeat_interval_s
        if self._server_lease_ttl_s is not None and self._server_lease_ttl_s > 0:
            return max(0.1, min(15.0, self._server_lease_ttl_s / 3.0))
        return 0.0

    def _ensure_heartbeat_running(self) -> None:
        if self._closed or self._effective_heartbeat_interval_s() <= 0:
            return
        if self._heartbeat_task is not None and not self._heartbeat_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._heartbeat_task = loop.create_task(self._heartbeat_loop())

    async def _heartbeat_loop(self) -> None:
        while not self._closed:
            interval = self._effective_heartbeat_interval_s()
            if interval <= 0:
                return
            await asyncio.sleep(interval)
            if self._closed:
                continue
            target_url = (
                self._bound_url if self._lease_active else self._pending_reset_url
            )
            if target_url is None:
                continue
            with contextlib.suppress(Exception):
                http = self._get_http_client(target_url)
                await http.post(
                    "/heartbeat",
                    {"lease_id": self._lease_id},
                    timeout_s=self._bounded_timeout(5.0),
                )

    async def _evict_stale_http_clients(self, active_urls: set[str]) -> None:
        """Close cached shard clients no longer referenced by any live endpoint or view."""
        if not self._root_owner:
            return
        keep = set(active_urls) | set(self._seed_urls) | set(self._maybe_leased_urls)
        for url in (self._bound_url, self._pending_reset_url):
            if url is not None:
                keep.add(url)
        for child in list(self._child_views):
            keep.update(child._maybe_leased_urls)
            for url in (child._bound_url, child._pending_reset_url):
                if url is not None:
                    keep.add(url)
        stale_urls = [u for u in self._shared_clients if u not in keep]
        for url in stale_urls:
            http = self._shared_clients.pop(url, None)
            if http is not None:
                with contextlib.suppress(Exception):
                    await http.close()

    async def _discover_topology(
        self,
        *,
        allow_degraded: bool,
        expected_env_name: str | None = None,
        expected_seed_offset: int | None = None,
        expected_total_num_processes: int | None = None,
    ) -> None:
        """Fetch ``GET /health`` across seed URLs and update cached shard metadata."""
        seed_tuple = tuple(self._seed_urls)
        if self._topology is None or self._topology.endpoints != seed_tuple:
            self._topology = ShardTopologyAggregator(
                seed_tuple,
                methods=sorted(self._methods),
                wrappers=list(self._wrappers),
                meta=self._meta,
                lease_ttl_s=self._server_lease_ttl_s,
            )

        probe_results: list[tuple[str, Mapping[str, Any] | None]] = []
        reachable_seeds = 0
        last_err: BaseException | None = None

        for seed_url in self._seed_urls:
            http = self._get_http_client(seed_url)
            try:
                info = await http.get("/health", timeout_s=self._timeout_s)
            except BaseException as exc:
                if (
                    allow_degraded
                    and len(self._seed_urls) > 1
                    and _is_shard_unavailable_error(exc)
                ):
                    probe_results.append((seed_url, None))
                    last_err = exc
                    continue
                raise

            shard_status = str(info.get("status") or "")
            raw_envs = info.get("envs")
            has_live_envs = isinstance(raw_envs, list) and bool(raw_envs)
            if shard_status and shard_status != "ok":
                if not (
                    allow_degraded and shard_status == "degraded" and has_live_envs
                ):
                    unreachable = info.get("unreachable_shards")
                    detail = (
                        f" (unreachable_shards={unreachable})" if unreachable else ""
                    )
                    raise RPCError(
                        503,
                        f"Environment server at {seed_url} reported status "
                        f"{shard_status!r}{detail}.",
                    )

            reachable_seeds += 1
            probe_results.append((seed_url, info))

        if reachable_seeds == 0:
            if last_err is not None:
                raise last_err
            raise RPCError(503, "No reachable EnvServer seed URLs during discovery.")

        snapshot = self._topology.aggregate(
            probe_results,
            strict_consistency=True,
            strict_batched=False,
            expected_env_name=expected_env_name,
            default_env_name="",
            mismatch_prefix="Expected environment",
        )
        all_envs: list[EnvEndpointInfo] = [
            EnvEndpointInfo(**entry) for entry in snapshot.envs
        ]

        self._validate_discovered_shard(
            snapshot.env_name,
            all_envs,
            expected_env_name=expected_env_name,
            expected_seed_offset=expected_seed_offset,
            expected_total_num_processes=expected_total_num_processes,
        )
        self._env_table = all_envs
        if snapshot.methods:
            self._methods = snapshot.methods
        if snapshot.wrappers:
            self._wrappers = snapshot.wrappers
        if snapshot.meta:
            self._meta = merge_env_meta(self._meta, snapshot.meta)
        self._server_lease_ttl_s = snapshot.lease_ttl_s
        self._ordered_shard_urls = list(snapshot.ordered_shard_urls)
        self._shard_free_envs = dict(snapshot.shard_free_envs)
        self._unhealthy_urls = set(snapshot.unhealthy_urls)

        if self._requested_env_index is not None:
            if self._requested_env_index < 0 or self._requested_env_index >= len(
                all_envs
            ):
                raise IndexError(
                    f"env_index {self._requested_env_index} out of range for "
                    f"{len(all_envs)} discovered env instance(s)."
                )
            entry = all_envs[self._requested_env_index]
            if not self._lease_active:
                self._bound_url = str(entry["url"]).rstrip("/")
                self._local_env_index = int(entry["env_index"])
                self._bound_env_num_envs = int(entry.get("num_envs", 1))
        elif not self._lease_active:
            healthy_urls = self._unique_shard_urls(include_unhealthy=False)
            if healthy_urls:
                self._bound_url = healthy_urls[0]
            elif all_envs:
                self._bound_url = str(all_envs[0]["url"]).rstrip("/")

        active_urls = {
            str(entry["url"]).rstrip("/")
            for entry in all_envs
            if str(entry["url"]).rstrip("/") not in self._unhealthy_urls
        }
        await self._evict_stale_http_clients(active_urls)

    async def connect(
        self,
        *,
        expected_env_name: str | None = None,
        expected_seed_offset: int | None = None,
        expected_total_num_processes: int | None = None,
    ) -> EnvClient[EnvT]:
        """Start any managed server, discover shard topology, and cache metadata."""
        if self._closed:
            raise RuntimeError("EnvClient has been closed.")
        if self._discovered:
            return self
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        async with self._connect_lock:
            if self._closed:
                raise RuntimeError("EnvClient has been closed.")
            if self._discovered:
                return self
            had_managed = self._managed_server is not None
            started_managed = False
            try:
                if (
                    self._managed_server is not None
                    and not self._managed_server.is_running
                ):
                    await self._managed_server.start()
                    started_managed = True
                    self._seed_urls = [self._managed_server.url.rstrip("/")]
                if not self._seed_urls:
                    raise RuntimeError(
                        "EnvClient has no server URLs available to connect to."
                    )

                await self._discover_topology(
                    allow_degraded=False,
                    expected_env_name=expected_env_name,
                    expected_seed_offset=expected_seed_offset,
                    expected_total_num_processes=expected_total_num_processes,
                )
                self._discovered = True
                return self
            except BaseException:
                if self._root_owner:
                    await self._cleanup_owned_resources()
                elif started_managed and self._managed_server is not None:
                    srv = self._managed_server
                    self._managed_server = None
                    with contextlib.suppress(Exception):
                        await srv.close()
                if started_managed:
                    self._seed_urls = []
                if had_managed and self._managed_server is None:
                    self._closed = True
                raise

    async def refresh(self) -> EnvClient[EnvT]:
        """Re-query seed endpoints to refresh live shard URLs, health, and free counts."""
        if self._closed:
            raise RuntimeError("EnvClient has been closed.")
        if not self._root_owner and self._parent_view_index is not None:
            await self._root_client.refresh()
            self._unhealthy_urls = set(self._root_client._unhealthy_urls)
            self._shard_free_envs = dict(self._root_client._shard_free_envs)
            self._ordered_shard_urls = list(self._root_client._ordered_shard_urls)
            if 0 <= self._parent_view_index < len(self._root_client._env_table):
                entry = self._root_client._env_table[self._parent_view_index]
                self._env_table = [entry]
                self._methods = self._root_client._methods
                self._wrappers = self._root_client._wrappers
                self._meta = dict(self._root_client._meta)
                if not self._lease_active:
                    self._bound_url = str(entry["url"]).rstrip("/")
                    self._local_env_index = int(entry["env_index"])
                    self._bound_env_num_envs = int(entry.get("num_envs", 1))
            return self
        if not self._discovered:
            return await self.connect()
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        async with self._connect_lock:
            await self._discover_topology(allow_degraded=True)
        return self

    def __getitem__(self, index: int) -> EnvClient[EnvT]:
        """Return a same-type :class:`EnvClient` bound to hosted environment ``index``."""
        if self._closed:
            raise RuntimeError("EnvClient has been closed.")
        if not self._discovered:
            raise RuntimeError(
                "Call connect() (or enter `async with`) before indexing client[index]."
            )
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(
                f"Expected int index for EnvClient, got {type(index).__name__}."
            )
        count = len(self._env_table)
        idx = index + count if index < 0 else index
        if idx < 0 or idx >= count:
            raise IndexError(f"Environment index {index} out of range [0, {count}).")
        if self._local_env_index is not None and count == 1:
            return self
        cached = self._indexed_views.get(idx)
        if cached is not None and not cached._closed:
            return cached
        entry = self._env_table[idx]
        child: EnvClient[EnvT] = EnvClient._from_bound_env(
            shard_url=str(entry["url"]).rstrip("/"),
            local_env_index=int(entry["env_index"]),
            bound_env_num_envs=int(entry.get("num_envs", 1)),
            lease_id=None,
            parent=self,
            env_table=[entry],
            lease_active=False,
        )
        child._parent_view = self
        child._parent_view_index = idx
        self._indexed_views[idx] = child
        self._root_client._child_views.add(child)
        return child

    def _is_group_pinned(self) -> bool:
        spec = self._meta.get("spec")
        return bool(isinstance(spec, Mapping) and spec.get("group_pinned"))

    def _resolve_group_pinned_url(self, group_id: Any) -> str:
        all_urls = (
            list(self._ordered_shard_urls)
            if self._ordered_shard_urls
            else self._unique_shard_urls(include_unhealthy=True)
        )
        if not all_urls:
            raise RuntimeError("No EnvServer shard URLs available.")
        gid_str = str(group_id)
        try:
            shard_idx = int(gid_str) % len(all_urls)
        except ValueError:
            shard_idx = zlib.crc32(gid_str.encode("utf-8")) % len(all_urls)
        return all_urls[shard_idx]

    def _candidate_reset_urls(self, *, group_id: Any = None) -> list[str]:
        if self._local_env_index is not None or self._lease_active:
            return [self._bound_url] if self._bound_url is not None else []
        if self._is_group_pinned() and group_id is not None:
            return [self._resolve_group_pinned_url(group_id)]
        urls = self._unique_shard_urls(include_unhealthy=False)
        if not urls:
            if not self._unique_shard_urls(include_unhealthy=True):
                raise RuntimeError("No EnvServer shard URLs available.")
            return []
        start = self._rr_counter % len(urls)
        self._rr_counter += 1
        rotated = urls[start:] + urls[:start]
        if self._shard_free_envs:
            rotated.sort(key=lambda u: -self._shard_free_envs.get(u, 1))
        return rotated

    def _require_target_http(self) -> HTTPClient | _InProcessHTTPClient:
        if self._bound_url is None:
            urls = self._unique_shard_urls()
            if not urls:
                raise RuntimeError("EnvClient is not bound to any server shard.")
            self._bound_url = urls[0]
        return self._get_http_client(self._bound_url)

    async def health(self) -> dict[str, Any]:
        """Query ``GET /health`` on the primary endpoint."""
        await self.connect()
        url = self._seed_urls[0] if self._seed_urls else self.url
        return await self._get_http_client(url).get(
            "/health", timeout_s=self._timeout_s
        )

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        env_ids: Any = None,
        group_id: str | int | None = None,
        is_start: bool | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        """Reset this client's bound environment (claiming an instance on first reset).

        ``group_id`` may be supplied either as the top-level ``group_id``
        argument or inside ``options["group_id"]`` (if both are provided, their
        ``str()`` values must match). For ``group_pinned`` environments, the
        effective ``group_id`` drives deterministic shard routing and is
        propagated into ``options["group_id"]`` when omitted there.
        """
        await self.connect()
        opt_group_id = options.get("group_id") if isinstance(options, Mapping) else None
        if (
            group_id is not None
            and opt_group_id is not None
            and str(group_id) != str(opt_group_id)
        ):
            raise ValueError(
                f"Conflicting group_id ({group_id!r}) and options['group_id'] "
                f"({opt_group_id!r}) in EnvClient.reset()."
            )
        effective_group_id = group_id if group_id is not None else opt_group_id
        effective_options = options
        if (
            self._is_group_pinned()
            and effective_group_id is not None
            and (
                effective_options is None
                or (
                    isinstance(effective_options, Mapping)
                    and effective_options.get("group_id") is None
                )
            )
        ):
            effective_options = {
                **dict(effective_options or {}),
                "group_id": str(effective_group_id),
            }

        # Re-route unindexed group_pinned clients when reusing an active client
        # for a new group_id that hashes to a different shard.
        if (
            self._local_env_index is None
            and self._requested_env_index is None
            and self._lease_active
            and self._is_group_pinned()
            and effective_group_id is not None
        ):
            pinned_url = self._resolve_group_pinned_url(effective_group_id)
            if self._bound_url is not None and self._bound_url != pinned_url:
                await self.release()

        # Best-effort release of stale uncertain leases left by a prior timeout or
        # cancellation (excluding URLs with an actively in-flight reset() on this client)
        # before selecting a new shard so leases never leak across retries.
        if not self._lease_active and self._maybe_leased_urls:
            stale_uncertain = [
                u
                for u in self._maybe_leased_urls
                if self._in_flight_resets.get(u, 0) == 0
            ]
            if stale_uncertain:
                await self._release_uncertain_urls(stale_uncertain)

        payload: dict[str, Any] = {"lease_id": self._lease_id}
        if self._local_env_index is not None:
            payload["env_index"] = self._local_env_index
        if seed is not None:
            payload["seed"] = seed
        if effective_options is not None:
            payload["options"] = effective_options
        if env_ids is not None:
            payload["env_ids"] = env_ids
        if effective_group_id is not None:
            payload["group_id"] = effective_group_id
        if is_start is not None:
            payload["is_start"] = bool(is_start)
        if kwargs:
            payload["kwargs"] = kwargs

        candidates = self._candidate_reset_urls(group_id=effective_group_id)
        last_retryable: BaseException | None = None
        reply: dict[str, Any] | None = None
        chosen_url = candidates[0] if candidates else ""
        tried_urls: set[str] = set()
        unavailable_tried_urls: set[str] = set()
        refreshed = False

        try:
            while True:
                saw_unavailable = not candidates
                for idx, target_url in enumerate(candidates):
                    tried_urls.add(target_url)
                    http = self._get_http_client(target_url)
                    # Keep the pending lease alive during slow resets while recording
                    # target_url in _maybe_leased_urls so cancellation/timeout still releases cleanly.
                    self._in_flight_resets[target_url] = (
                        self._in_flight_resets.get(target_url, 0) + 1
                    )
                    self._pending_reset_url = target_url
                    self._maybe_leased_urls.add(target_url)
                    self._ensure_heartbeat_running()
                    try:
                        reply = await http.post(
                            "/reset", payload, timeout_s=self._timeout_s
                        )
                        chosen_url = target_url
                        break
                    except RPCError as exc:
                        if exc.status in (400, 404, 409, 410):
                            self._maybe_leased_urls.discard(target_url)
                        if exc.status == STOPPED_HTTP_STATUS:
                            raise KeyboardInterrupt(str(exc)) from None
                        if exc.status == 410:
                            # Cancelled group or mid-reset cancelled lease is terminal;
                            # never fail over onto another shard or zero free counts.
                            raise
                        if exc.status == 409:
                            self._shard_free_envs[target_url] = 0
                            last_retryable = exc
                            if idx + 1 < len(candidates):
                                continue
                            break
                        if _is_shard_unavailable_error(exc):
                            self._maybe_leased_urls.discard(target_url)
                            self._unhealthy_urls.add(target_url)
                            self._shard_free_envs[target_url] = 0
                            unavailable_tried_urls.add(target_url)
                            saw_unavailable = True
                            last_retryable = exc
                            continue
                        raise
                    except BaseException as exc:
                        if _is_shard_unavailable_error(exc):
                            self._maybe_leased_urls.discard(target_url)
                            self._unhealthy_urls.add(target_url)
                            self._shard_free_envs[target_url] = 0
                            unavailable_tried_urls.add(target_url)
                            saw_unavailable = True
                            last_retryable = exc
                            continue
                        raise
                    finally:
                        rem = self._in_flight_resets.get(target_url, 1) - 1
                        if rem <= 0:
                            self._in_flight_resets.pop(target_url, None)
                        else:
                            self._in_flight_resets[target_url] = rem

                if reply is not None:
                    break
                # Single-pass topology refresh handles failed/restarted backend shards
                # without refreshing unnecessarily on pure capacity-full 409 responses.
                can_refresh = (
                    not refreshed
                    and not self._lease_active
                    and bool(self._seed_urls)
                    and saw_unavailable
                )
                if not can_refresh:
                    break
                refreshed = True
                try:
                    await self.refresh()
                except Exception:
                    break
                if self._local_env_index is not None:
                    payload["env_index"] = self._local_env_index
                next_candidates = [
                    u
                    for u in self._candidate_reset_urls(group_id=effective_group_id)
                    if (u not in tried_urls)
                    or (u in unavailable_tried_urls and u not in self._unhealthy_urls)
                ]
                if not next_candidates:
                    break
                candidates = next_candidates
        finally:
            self._pending_reset_url = None

        if reply is None:
            if last_retryable is not None:
                raise last_retryable
            raise RPCError(
                503,
                "No healthy EnvServer shard URLs available for reset().",
            )

        self._bound_url = chosen_url
        self._maybe_leased_urls.discard(chosen_url)
        self._lease_active = True
        self._unhealthy_urls.discard(chosen_url)
        if chosen_url in self._shard_free_envs:
            self._shard_free_envs[chosen_url] = max(
                0, self._shard_free_envs[chosen_url] - 1
            )
        if "env_index" in reply:
            self._assigned_env_index = int(reply["env_index"])
        if isinstance(reply.get("methods"), list):
            self._methods = frozenset(reply["methods"])
        if isinstance(reply.get("meta"), Mapping):
            self._meta = merge_env_meta(self._meta, reply["meta"])
        self._ensure_heartbeat_running()
        return reply["obs"], reply["info"]

    async def _post_lease_op(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout_s: Any = _DEFAULT_TIMEOUT,
    ) -> Any:
        """Send a lease-bound RPC, activate lease heartbeat, and translate cooperative stops."""
        await self.connect()
        req_payload: dict[str, Any] = {"lease_id": self._lease_id, **payload}
        if self._local_env_index is not None:
            req_payload["env_index"] = self._local_env_index
        effective_timeout = (
            self._timeout_s if timeout_s is _DEFAULT_TIMEOUT else timeout_s
        )
        http = self._require_target_http()
        prev_lease_active = self._lease_active
        if self._local_env_index is not None and not prev_lease_active:
            self._lease_active = True
            self._ensure_heartbeat_running()
        try:
            reply = await http.post(path, req_payload, timeout_s=effective_timeout)
        except RPCError as exc:
            if not prev_lease_active:
                self._lease_active = False
            if exc.status == STOPPED_HTTP_STATUS:
                raise KeyboardInterrupt(str(exc)) from None
            raise
        self._lease_active = True
        self._ensure_heartbeat_running()
        return reply

    async def step(self, action: Any) -> Any:
        """Step the bound environment with ``action``."""
        reply = await self._post_lease_op("/step", {"action": action})
        return reply["result"]

    async def prepare_actions(
        self, raw_chunk_actions: Any, context: ActionContext
    ) -> Any:
        """Adapt raw policy chunk actions via the hosted environment's ``prepare_actions``."""
        reply = await self._post_lease_op(
            "/prepare_actions",
            {
                "actions": raw_chunk_actions,
                "action_context": context.to_dict(),
            },
        )
        return reply["actions"]

    async def chunk_step(
        self,
        actions: Any,
        *,
        action_context: ActionContext | None = None,
    ) -> Any:
        """Step an action chunk on the bound environment.

        When ``action_context`` is provided, the server runs the environment's
        :meth:`prepare_actions` before stepping in the same RPC round-trip.
        """
        payload: dict[str, Any] = {"actions": actions}
        if action_context is not None:
            payload["action_context"] = action_context.to_dict()
        reply = await self._post_lease_op("/chunk_step", payload)
        return reply["result"]

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        """Execute a command inside the bound sandbox."""
        payload: dict[str, Any] = {
            "command": command,
            "timeout_s": float(timeout_s) if timeout_s is not None else None,
        }
        if cwd is not None:
            payload["cwd"] = cwd
        if env is not None:
            payload["env"] = dict(env)
        if self._timeout_s is None:
            req_timeout: float | None = None
        elif timeout_s is not None:
            req_timeout = max(self._timeout_s, float(timeout_s) + 10.0)
        else:
            req_timeout = self._timeout_s
        reply = await self._post_lease_op("/exec", payload, timeout_s=req_timeout)
        return ExecResult.from_dict(reply)

    async def put_file(self, path: str, content: bytes | str) -> None:
        """Write ``content`` to ``path`` relative to the bound sandbox workspace."""
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        await self._post_lease_op("/put_file", {"path": path, "content": raw})

    async def get_file(self, path: str) -> bytes:
        """Read bytes from ``path`` relative to the bound sandbox workspace."""
        reply = await self._post_lease_op("/get_file", {"path": path})
        data = reply["content"]
        return data.encode("utf-8") if isinstance(data, str) else bytes(data)

    async def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        """Evaluate the bound environment and return a structured :class:`EvalResult`."""
        payload: dict[str, Any] = {}
        if sample is not None:
            payload["sample"] = sample
        reply = await self._post_lease_op("/evaluate", payload)
        return EvalResult.from_dict(reply)

    async def _release_pending_branch_leases(
        self, branch_ids: Sequence[str] | None = None
    ) -> None:
        """Best-effort release of unconfirmed fork branch leases tracked on the root client."""
        pending = self._root_client._pending_branch_leases
        targets = (
            [(lid, pending[lid]) for lid in branch_ids if lid in pending]
            if branch_ids is not None
            else list(pending.items())
        )
        for b_lease_id, target_url in targets:
            http = self._shared_clients.get(target_url.rstrip("/"))
            if http is None:
                pending.pop(b_lease_id, None)
                self._own_pending_branch_leases.discard(b_lease_id)
                continue
            try:
                await asyncio.shield(
                    http.post(
                        "/release",
                        {"lease_id": b_lease_id},
                        timeout_s=15.0,
                    )
                )
            except BaseException:
                continue
            pending.pop(b_lease_id, None)
            self._own_pending_branch_leases.discard(b_lease_id)

    async def fork(self, n: int) -> list[EnvClient[EnvT]]:
        """Fork the current episode state/workspace into ``n`` independent clients."""
        count = int(n)
        await self.connect()
        branch_lease_ids = (
            [f"fork-{uuid.uuid4().hex[:12]}" for _ in range(count)] if count > 0 else []
        )
        target_url = (self._bound_url or self.url).rstrip("/")
        pending = self._root_client._pending_branch_leases
        for b_lid in branch_lease_ids:
            pending[b_lid] = target_url
            self._own_pending_branch_leases.add(b_lid)
        try:
            reply = await self._post_lease_op(
                "/fork",
                {"n": count, "branch_lease_ids": branch_lease_ids},
            )
        except RPCError:
            for b_lid in branch_lease_ids:
                pending.pop(b_lid, None)
                self._own_pending_branch_leases.discard(b_lid)
            raise
        except BaseException:
            await self._release_pending_branch_leases(branch_lease_ids)
            raise
        for b_lid in branch_lease_ids:
            pending.pop(b_lid, None)
            self._own_pending_branch_leases.discard(b_lid)

        fallback_url = (self._bound_url or self.url).rstrip("/")
        table_by_key = {
            (str(e["url"]).rstrip("/"), int(e["env_index"])): e for e in self._env_table
        }
        branches: list[EnvClient[EnvT]] = []
        for item in reply["branches"]:
            branch_url = str(item.get("url") or fallback_url).rstrip("/")
            branch_idx = int(item["env_index"])
            branch_num_envs = int(item.get("num_envs", 1))
            matched = table_by_key.get((branch_url, branch_idx))
            branch_entry: EnvEndpointInfo = (
                EnvEndpointInfo(**matched)
                if matched is not None
                else EnvEndpointInfo(
                    url=branch_url,
                    env_index=branch_idx,
                    global_index=int(item.get("global_index", branch_idx)),
                    num_envs=branch_num_envs,
                    seed_offset=int(item.get("seed_offset", 0)),
                    total_num_processes=int(item.get("total_num_processes", 1)),
                )
            )
            branch: EnvClient[EnvT] = EnvClient._from_bound_env(
                shard_url=branch_url,
                local_env_index=branch_idx,
                bound_env_num_envs=branch_num_envs,
                lease_id=str(item["lease_id"]),
                parent=self,
                env_table=[branch_entry],
                lease_active=True,
            )
            branch._ensure_heartbeat_running()
            self._root_client._child_views.add(branch)
            branches.append(branch)
        return branches

    async def _post_pause_resume(self, route: str) -> None:
        await self.connect()
        payload: dict[str, Any] = {}
        if self._local_env_index is not None:
            payload["env_index"] = self._local_env_index
            payload["lease_id"] = self._lease_id
            await self._require_target_http().post(
                route, payload, timeout_s=self._timeout_s
            )
            return
        if self._lease_active and self._bound_url is not None:
            payload["lease_id"] = self._lease_id
            await self._get_http_client(self._bound_url).post(
                route, payload, timeout_s=self._timeout_s
            )
            return
        for url in self._unique_shard_urls():
            await self._get_http_client(url).post(
                route, payload, timeout_s=self._timeout_s
            )

    async def pause(self) -> None:
        """Pause hosted sandboxes or offload hosted GPU environments."""
        await self._post_pause_resume("/pause")

    async def resume(self) -> None:
        """Resume paused sandboxes or onload offloaded GPU environments."""
        await self._post_pause_resume("/resume")

    async def prefetch(
        self,
        tasks: Sequence[dict[str, Any]] | None = None,
        *,
        count: int | None = None,
    ) -> dict[str, Any]:
        """Warm standby sandbox instances ahead of the next rollout phase."""
        await self.connect()
        payload: dict[str, Any] = {}
        if tasks is not None:
            payload["tasks"] = list(tasks)
        if count is not None:
            payload["count"] = int(count)
        total_warm = 0
        total_created = 0
        for url in self._unique_shard_urls():
            reply = await self._get_http_client(url).post(
                "/prefetch", payload, timeout_s=self._timeout_s
            )
            total_warm += int(reply.get("warm_count", 0))
            total_created += int(reply.get("created", 0))
        return {"warm_count": total_warm, "created": total_created}

    async def cancel_group(self, group_id: Any) -> int:
        """Cancel and release all active leases tagged with ``group_id`` across shards."""
        if group_id is None or str(group_id) == "":
            return 0
        await self.connect()
        gid = str(group_id)
        urls = self._unique_shard_urls(include_unhealthy=True)
        cancelled = 0
        reached = 0
        last_unavailable: BaseException | None = None
        for url in urls:
            try:
                reply = await self._get_http_client(url).post(
                    "/cancel_group", {"group_id": gid}, timeout_s=self._timeout_s
                )
            except BaseException as exc:
                if _is_shard_unavailable_error(exc):
                    self._unhealthy_urls.add(url)
                    self._shard_free_envs[url] = 0
                    last_unavailable = exc
                    continue
                raise
            reached += 1
            self._unhealthy_urls.discard(url)
            cancelled += int(reply.get("cancelled", 0))
        if reached == 0 and last_unavailable is not None:
            raise last_unavailable
        return cancelled

    async def _invoke_rpc(
        self, method_name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        reply = await self._post_lease_op(
            "/rpc",
            {
                "method": method_name,
                "args": list(args),
                "kwargs": kwargs,
            },
        )
        return reply["result"]

    async def stop(self) -> int:
        """Send an out-of-band cooperative ``request_stop()`` signal without blocking on data locks."""
        target_url = self._bound_url or (
            self._seed_urls[0] if self._seed_urls else None
        )
        if target_url is None:
            return 0
        payload: dict[str, Any] = {"lease_id": self._lease_id}
        if self._local_env_index is not None:
            payload["env_index"] = self._local_env_index
        timeout_s = self._bounded_timeout(10.0)
        async with HTTPClient(
            target_url, transport="http-json", timeout_s=timeout_s
        ) as http:
            data = await http.post("/stop", payload, timeout_s=timeout_s)
        return int(data.get("stopped", 0)) if isinstance(data, Mapping) else 0

    async def _release_uncertain_urls(self, urls: Iterable[str] | None = None) -> int:
        """Best-effort release of uncertain lease URLs left by prior timeouts/cancellations."""
        targets = (
            [u for u in urls if u in self._maybe_leased_urls]
            if urls is not None
            else list(self._maybe_leased_urls)
        )
        total_released = 0
        for target_url in targets:
            http = self._shared_clients.get(target_url)
            if http is None:
                self._maybe_leased_urls.discard(target_url)
                continue
            try:
                reply = await http.post(
                    "/release",
                    {"lease_id": self._lease_id},
                    timeout_s=15.0,
                )
            except Exception:
                continue
            self._maybe_leased_urls.discard(target_url)
            released = int(reply.get("released", 0))
            total_released += released
            if released > 0 and target_url in self._shard_free_envs:
                self._shard_free_envs[target_url] += released
        return total_released

    async def close_env(self) -> None:
        """Close the remote hosted environment and propagate any close error."""
        if self._closed:
            return
        self._closed = True
        await self._cancel_heartbeat()
        payload: dict[str, Any] = {"lease_id": self._lease_id}
        if self._local_env_index is not None:
            payload["env_index"] = self._local_env_index
        target_url = self._bound_url
        if target_url is None and self._maybe_leased_urls:
            target_url = next(iter(self._maybe_leased_urls))
        if target_url is None:
            urls = self._unique_shard_urls(include_unhealthy=True)
            target_url = urls[0] if urls else None
        stale_urls = [u for u in self._maybe_leased_urls if u != target_url]
        try:
            if target_url is not None:
                await self._get_http_client(target_url).post(
                    "/close_env", payload, timeout_s=self._timeout_s
                )
                self._maybe_leased_urls.discard(target_url)
        finally:
            if stale_urls:
                with contextlib.suppress(Exception):
                    await self._release_uncertain_urls(stale_urls)
            self._maybe_leased_urls.clear()
            self._lease_active = False
            self._assigned_env_index = None
            await self._close_local_views()
            await self._cleanup_owned_resources()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in _EnvInspector.client_reserved_names():
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        if name in self._methods:
            if name == "request_stop":
                return self.stop

            async def _rpc_call(*args: Any, **kwargs: Any) -> Any:
                return await self._invoke_rpc(name, args, kwargs)

            _rpc_call.__name__ = name
            return _rpc_call
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    async def release(self) -> int:
        """Release only this client's ``lease_id`` on the remote server."""
        urls: list[str] = []
        if self._lease_active and self._bound_url is not None:
            urls.append(self._bound_url)
        for uncertain_url in list(self._maybe_leased_urls):
            if uncertain_url not in urls:
                urls.append(uncertain_url)
        if not urls:
            return 0
        total_released = 0
        first_error: BaseException | None = None
        try:
            for url in urls:
                http = self._shared_clients.get(url)
                if http is None:
                    self._maybe_leased_urls.discard(url)
                    continue
                try:
                    reply = await http.post(
                        "/release",
                        {"lease_id": self._lease_id},
                        timeout_s=15.0,
                    )
                except BaseException as exc:
                    if not _is_shard_unavailable_error(exc):
                        self._maybe_leased_urls.add(url)
                    if first_error is None:
                        first_error = exc
                    continue
                self._maybe_leased_urls.discard(url)
                released = int(reply.get("released", 0))
                total_released += released
                if released > 0 and url in self._shard_free_envs:
                    self._shard_free_envs[url] += released
            if first_error is not None:
                raise first_error
            return total_released
        finally:
            self._lease_active = False
            if self._requested_env_index is None:
                self._assigned_env_index = None
                self._bound_url = None

    async def _cleanup_owned_resources(self) -> None:
        if not self._root_owner:
            return
        clients = list(self._shared_clients.values())
        self._shared_clients.clear()
        for http in clients:
            with contextlib.suppress(Exception):
                await http.close()
        if self._managed_server is not None:
            srv = self._managed_server
            self._managed_server = None
            with contextlib.suppress(Exception):
                await srv.close()

    def _detach_from_parent(self) -> None:
        """Remove this child view from its parent cache and root tracking set."""
        self._root_client._child_views.discard(self)
        parent = self._parent_view
        idx = self._parent_view_index
        if parent is not None and idx is not None:
            if parent._indexed_views.get(idx) is self:
                parent._indexed_views.pop(idx, None)
            self._parent_view = None
            self._parent_view_index = None

    async def _cancel_heartbeat(self) -> None:
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._heartbeat_task
            self._heartbeat_task = None

    async def _close_local_views(self) -> None:
        if self._root_owner:
            for child in list(self._child_views):
                with contextlib.suppress(Exception):
                    await child.close()
            self._child_views.clear()
            self._indexed_views.clear()
            with contextlib.suppress(Exception):
                await self._release_pending_branch_leases()
        else:
            if self._own_pending_branch_leases:
                with contextlib.suppress(Exception):
                    await self._release_pending_branch_leases(
                        list(self._own_pending_branch_leases)
                    )
            self._detach_from_parent()

    async def close(self) -> None:
        """Idempotently release this client's lease and clean up owned resources."""
        if self._closed:
            return
        self._closed = True
        await self._cancel_heartbeat()
        await self._close_local_views()

        if self._lease_active or self._maybe_leased_urls:
            try:
                await self.release()
            except Exception:
                self._lease_active = False
                self._maybe_leased_urls.clear()

        await self._cleanup_owned_resources()

    def sync(self) -> SyncEnvClient[EnvT]:
        """Return a synchronous facade backed by a dedicated event-loop thread."""
        return SyncEnvClient(self)

    async def __aenter__(self) -> EnvClient[EnvT]:
        try:
            return await self.connect()
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()


class _InterruptEnvelope(Exception):
    """Carries a remote ``KeyboardInterrupt`` across ``run_coroutine_threadsafe``.

    CPython's ``asyncio.Task._step`` re-raises ``KeyboardInterrupt`` directly
    into ``loop.run_forever()``, terminating the background event loop. Boxing
    it as a normal ``Exception`` keeps ``_LoopRunner`` alive so subsequent
    ``close_env()`` / ``close()`` calls still run cleanly.
    """

    def __init__(self, exc: KeyboardInterrupt) -> None:
        super().__init__(str(exc))
        self.interrupt = exc


class _LoopRunner:
    """Shared background asyncio event-loop thread backing :class:`SyncEnvClient`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._closed = False

    def run(self, coro: Awaitable[Any]) -> Any:
        async def _shielded() -> Any:
            try:
                return await coro
            except KeyboardInterrupt as exc:
                raise _InterruptEnvelope(exc) from None

        wrapped: Awaitable[Any] = _shielded()
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("SyncEnvClient has been closed.")
                if self._loop is None or self._loop.is_closed():
                    loop = asyncio.new_event_loop()
                    ready = threading.Event()

                    def _main() -> None:
                        asyncio.set_event_loop(loop)
                        ready.set()
                        try:
                            loop.run_forever()
                        finally:
                            # Mark closed under _lock BEFORE tearing down the loop
                            # so concurrent run() callers never enqueue onto a dying loop.
                            with self._lock:
                                if self._loop is loop:
                                    self._loop = None
                                    self._thread = None
                                    self._closed = True
                            pending = [
                                t for t in asyncio.all_tasks(loop) if not t.done()
                            ]
                            for t in pending:
                                t.cancel()
                            if pending:
                                with contextlib.suppress(Exception):
                                    loop.run_until_complete(
                                        asyncio.wait_for(
                                            asyncio.gather(
                                                *pending, return_exceptions=True
                                            ),
                                            timeout=2.0,
                                        )
                                    )
                            with contextlib.suppress(Exception):
                                loop.run_until_complete(loop.shutdown_asyncgens())
                            with contextlib.suppress(Exception):
                                loop.close()

                    thread = threading.Thread(
                        target=_main, name="rlinf-env-client-loop", daemon=True
                    )
                    thread.start()
                    ready.wait()
                    self._loop = loop
                    self._thread = thread
                fut = asyncio.run_coroutine_threadsafe(wrapped, self._loop)
        except BaseException:
            if inspect.iscoroutine(wrapped):
                wrapped.close()
            if inspect.iscoroutine(coro):
                coro.close()
            raise
        try:
            return fut.result()
        except _InterruptEnvelope as env_exc:
            raise env_exc.interrupt from None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.close()


class SyncEnvClient(Generic[EnvT]):
    """Synchronous facade over :class:`EnvClient` for blocking training/eval loops."""

    def __init__(self, client: EnvClient[EnvT]) -> None:
        self._init_sync(client, runner=_LoopRunner(), owns_runner=True)

    def _init_sync(
        self,
        client: EnvClient[EnvT],
        *,
        runner: _LoopRunner,
        owns_runner: bool,
    ) -> None:
        self._client = client
        self._runner = runner
        self._owns_runner = owns_runner
        self._closed = False

    @classmethod
    def _wrap_child(
        cls, client: EnvClient[EnvT], runner: _LoopRunner
    ) -> SyncEnvClient[EnvT]:
        inst = cls.__new__(cls)
        inst._init_sync(client, runner=runner, owns_runner=False)
        return inst

    @property
    def async_client(self) -> EnvClient[EnvT]:
        """Underlying asynchronous :class:`EnvClient`."""
        return self._client

    @property
    def lease_id(self) -> str:
        return self._client.lease_id

    @property
    def env_index(self) -> int | None:
        return self._client.env_index

    @property
    def envs(self) -> tuple[EnvEndpointInfo, ...]:
        return self._client.envs

    def __len__(self) -> int:
        return len(self._client)

    def __getitem__(self, index: int) -> SyncEnvClient[EnvT]:
        """Return a synchronous view bound to hosted environment ``index``."""
        return SyncEnvClient._wrap_child(self._client[index], self._runner)

    def __iter__(self) -> Iterator[SyncEnvClient[EnvT]]:
        for child in self._client:
            yield SyncEnvClient._wrap_child(child, self._runner)

    @property
    def url(self) -> str:
        return self._client.url

    @property
    def methods(self) -> frozenset[str]:
        return self._client.methods

    @property
    def wrappers(self) -> tuple[str, ...]:
        return self._client.wrappers

    @property
    def num_envs(self) -> int:
        return self._client.num_envs

    @property
    def device(self) -> Any:
        return self._client.device

    @property
    def spec(self) -> dict[str, Any]:
        return self._client.spec

    @property
    def supports_cooperative_stop(self) -> bool:
        return self._client.supports_cooperative_stop

    def connect(
        self,
        *,
        expected_env_name: str | None = None,
        expected_seed_offset: int | None = None,
        expected_total_num_processes: int | None = None,
    ) -> SyncEnvClient[EnvT]:
        """Connect to the server and cache shard topology and public methods."""
        self._runner.run(
            self._client.connect(
                expected_env_name=expected_env_name,
                expected_seed_offset=expected_seed_offset,
                expected_total_num_processes=expected_total_num_processes,
            )
        )
        return self

    def refresh(self) -> SyncEnvClient[EnvT]:
        """Re-query seed endpoints to refresh live shard URLs, health, and free counts."""
        self._runner.run(self._client.refresh())
        return self

    def health(self) -> dict[str, Any]:
        return self._runner.run(self._client.health())

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        env_ids: Any = None,
        group_id: str | int | None = None,
        is_start: bool | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        return self._runner.run(
            self._client.reset(
                seed=seed,
                options=options,
                env_ids=env_ids,
                group_id=group_id,
                is_start=is_start,
                **kwargs,
            )
        )

    def step(self, action: Any) -> Any:
        return self._runner.run(self._client.step(action))

    def prepare_actions(self, raw_chunk_actions: Any, context: ActionContext) -> Any:
        return self._runner.run(
            self._client.prepare_actions(raw_chunk_actions, context)
        )

    def chunk_step(
        self,
        actions: Any,
        *,
        action_context: ActionContext | None = None,
    ) -> Any:
        return self._runner.run(
            self._client.chunk_step(actions, action_context=action_context)
        )

    def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        return self._runner.run(
            self._client.exec(command, timeout_s=timeout_s, cwd=cwd, env=env)
        )

    def put_file(self, path: str, content: bytes | str) -> None:
        self._runner.run(self._client.put_file(path, content))

    def get_file(self, path: str) -> bytes:
        return self._runner.run(self._client.get_file(path))

    def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        return self._runner.run(self._client.evaluate(sample))

    def fork(self, n: int) -> list[SyncEnvClient[EnvT]]:
        branches = self._runner.run(self._client.fork(n))
        return [SyncEnvClient._wrap_child(b, self._runner) for b in branches]

    def pause(self) -> None:
        self._runner.run(self._client.pause())

    def resume(self) -> None:
        self._runner.run(self._client.resume())

    def prefetch(
        self,
        tasks: Sequence[dict[str, Any]] | None = None,
        *,
        count: int | None = None,
    ) -> dict[str, Any]:
        return self._runner.run(self._client.prefetch(tasks, count=count))

    def cancel_group(self, group_id: Any) -> int:
        return self._runner.run(self._client.cancel_group(group_id))

    def release(self) -> int:
        return self._runner.run(self._client.release())

    def stop(self) -> int:
        """Send an out-of-band cooperative ``request_stop()`` signal."""
        return self._runner.run(self._client.stop())

    def close_env(self) -> None:
        """Close the remote hosted environment and propagate any close error."""
        if self._closed:
            return
        self._closed = True
        try:
            self._runner.run(self._client.close_env())
        finally:
            if self._owns_runner:
                self._runner.close()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in _EnvInspector.client_reserved_names():
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        if name in self._client.methods:
            if name == "request_stop":
                return self.stop

            def _sync_rpc(*args: Any, **kwargs: Any) -> Any:
                return self._runner.run(self._client._invoke_rpc(name, args, kwargs))

            _sync_rpc.__name__ = name
            return _sync_rpc
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def close(self) -> None:
        """Close the client lease and stop any owned background event loop."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._runner.run(self._client.close())
        if self._owns_runner:
            self._runner.close()

    def __enter__(self) -> SyncEnvClient[EnvT]:
        try:
            return self.connect()
        except BaseException:
            self.close()
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.close()

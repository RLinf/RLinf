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

Every :class:`EnvClient` instance owns one lightweight ``client_id`` and talks
directly to the :class:`EnvServer` shard(s) hosting its environments over
:class:`rlinf.scheduler.HTTPClient` (zero ``torch`` and zero ``ray`` required).

- Resource lifecycle: call :meth:`EnvClient.allocate` explicitly or let the
  first :meth:`EnvClient.reset` allocate automatically; call :meth:`release`,
  :meth:`close_env`, or :meth:`close` to release ownership.
- Before allocation: inspect ``health()``, ``pause()``, ``resume()``,
  ``prefetch()``, and ``cancel_group()``.
- Multi-instance indexing: ``client[i]`` returns a same-type :class:`EnvClient`
  bound directly to hosted environment index ``i`` on its owning shard, and
  ``len(client)`` returns the number of hosted instances.
- Forking: ``await client.fork(n)`` batch-allocates ``n`` branch instances and
  returns ``list[EnvClient]`` supporting recursive branching with the same API.
- Transparent typed RPC: public methods advertised by ``GET /health`` forward
  automatically over ``POST /rpc``, while static metadata (``num_envs``,
  ``device``, ``spec``, ``supports_cooperative_stop``) is cached locally.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
import random
import threading
import time
import uuid
import zlib
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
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

from ..agent_env import ToolArgumentError, ToolResult, ToolSpec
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
    because a slow request that times out may still be running on a live shard.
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


@dataclass(frozen=True)
class _ClientTarget:
    """Pinned shard URL and local env index for an indexed :class:`EnvClient` view."""

    url: str
    env_index: int
    num_envs: int


@dataclass(frozen=True)
class _ClientAllocation:
    """Confirmed server allocation and runtime metadata owned by an :class:`EnvClient`."""

    url: str
    env_index: int
    num_envs: int
    group_id: str | int | None = None
    endpoints: dict[str, dict[str, str]] = field(default_factory=dict)
    tools: tuple[dict[str, Any], ...] = ()
    mcp_path: str | None = None

    def with_runtime_info(self, reply: Mapping[str, Any]) -> _ClientAllocation:
        """Return a copy updated with any endpoints, tools, or MCP path in ``reply``."""
        endpoints = self.endpoints
        raw_endpoints = reply.get("endpoints")
        if isinstance(raw_endpoints, Mapping):
            endpoints = {
                str(role): {str(k): str(v) for k, v in ports.items()}
                for role, ports in raw_endpoints.items()
                if isinstance(ports, Mapping)
            }
        tools = self.tools
        raw_tools = reply.get("tools")
        if isinstance(raw_tools, list):
            tools = tuple(dict(item) for item in raw_tools if isinstance(item, Mapping))
        mcp_path = self.mcp_path
        if "mcp_path" in reply:
            raw_mcp = reply.get("mcp_path")
            mcp_path = str(raw_mcp) if raw_mcp else None
        return replace(
            self,
            endpoints=endpoints,
            tools=tools,
            mcp_path=mcp_path,
        )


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
        default_group_id: str | int | None = None,
        allocate_wait_s: float = 0.0,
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
            client_id=None,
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
            target=None,
            allocation=None,
            default_group_id=default_group_id,
            allocate_wait_s=allocate_wait_s,
        )

    def _init_state(
        self,
        *,
        seed_urls: list[str],
        env_index: int | None,
        client_id: str | None,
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
        target: _ClientTarget | None,
        allocation: _ClientAllocation | None,
        server_idle_timeout_s: float | None = None,
        wrappers: Sequence[str] | None = None,
        default_group_id: str | int | None = None,
        allocate_wait_s: float = 0.0,
    ) -> None:
        if (
            isinstance(allocate_wait_s, bool)
            or not isinstance(allocate_wait_s, (int, float))
            or not math.isfinite(allocate_wait_s)
            or allocate_wait_s < 0
        ):
            raise ValueError(
                f"Expected finite non-negative allocate_wait_s, got {allocate_wait_s!r}."
            )
        self._seed_urls: list[str] = seed_urls
        self._requested_env_index: int | None = (
            int(env_index) if env_index is not None else None
        )
        self._client_id: str = client_id or f"client-{uuid.uuid4().hex[:12]}"
        self._transport: TransportMode = transport
        self._compression: CompressionCodec = compression
        self._device = _EnvInspector.normalize_device(device)
        self._timeout_s: float | None = self._validate_timeout_s(timeout_s)
        self._heartbeat_interval_s: float | None = (
            float(heartbeat_interval_s) if heartbeat_interval_s is not None else None
        )
        self._default_group_id: str | int | None = default_group_id
        self._allocate_wait_s: float = float(allocate_wait_s)
        self._server_idle_timeout_s: float | None = (
            float(server_idle_timeout_s) if server_idle_timeout_s is not None else None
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
        self._parent_view: EnvClient[Any] | None = None
        self._parent_view_index: int | None = None

        self._env_table: list[EnvEndpointInfo] = (
            list(env_table) if env_table is not None else []
        )
        self._methods: frozenset[str] = methods if methods is not None else frozenset()
        self._wrappers: tuple[str, ...] = tuple(wrappers) if wrappers else ()
        self._meta: dict[str, Any] = dict(meta) if meta is not None else {}
        self._target: _ClientTarget | None = target
        self._allocation: _ClientAllocation | None = allocation
        self._ordered_shard_urls: list[str] = []
        self._shard_free_envs: dict[str, int] = {}
        self._unhealthy_urls: set[str] = set()
        self._topology: ShardTopologyAggregator | None = None
        self._discovered: bool = env_table is not None and methods is not None
        self._closed: bool = False
        self._close_task: asyncio.Task[None] | None = None
        self._connect_lock: asyncio.Lock | None = None
        self._alloc_lock: asyncio.Lock | None = None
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
            client_id=None,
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
            target=None,
            allocation=None,
        )
        return inst

    @classmethod
    def _from_bound_env(
        cls,
        *,
        shard_url: str,
        local_env_index: int,
        bound_env_num_envs: int,
        client_id: str | None,
        parent: EnvClient[_LaunchEnvT],
        env_table: list[EnvEndpointInfo],
        allocated: bool,
    ) -> EnvClient[_LaunchEnvT]:
        child_meta = dict(parent._meta)
        child_meta["num_envs"] = bound_env_num_envs
        target = _ClientTarget(
            url=shard_url,
            env_index=local_env_index,
            num_envs=bound_env_num_envs,
        )
        allocation = (
            _ClientAllocation(
                url=shard_url,
                env_index=local_env_index,
                num_envs=bound_env_num_envs,
            )
            if allocated
            else None
        )
        inst = cast(EnvClient[_LaunchEnvT], cls.__new__(cls))
        inst._init_state(
            seed_urls=[shard_url],
            env_index=local_env_index,
            client_id=client_id,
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
            target=target,
            allocation=allocation,
            server_idle_timeout_s=parent._server_idle_timeout_s,
            wrappers=parent._wrappers,
            default_group_id=parent._default_group_id,
            allocate_wait_s=parent._allocate_wait_s,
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
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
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
        idle_timeout_s: float | None = None,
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
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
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
        idle_timeout_s: float | None = None,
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
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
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
        idle_timeout_s: float | None = None,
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
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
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
        idle_timeout_s: float | None = None,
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
                idle_timeout_s=idle_timeout_s,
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
                idle_timeout_s=idle_timeout_s,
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
    def client_id(self) -> str:
        """Unique client identifier used for server-side allocation ownership."""
        return self._client_id

    @property
    def env_index(self) -> int | None:
        """Allocated or pinned local environment index on the active shard."""
        if self._allocation is not None:
            return self._allocation.env_index
        if self._target is not None:
            return self._target.env_index
        return None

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
    def closed(self) -> bool:
        """Whether this client handle has been closed."""
        return self._closed

    @property
    def url(self) -> str:
        """Active shard URL (or primary discovery URL before allocation)."""
        if self._allocation is not None:
            return self._allocation.url
        if self._target is not None:
            return self._target.url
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
        if self._allocation is not None:
            return self._allocation.num_envs
        if self._target is not None:
            return self._target.num_envs
        if self._env_table:
            return sum(int(entry.get("num_envs", 1)) for entry in self._env_table)
        if self._managed_server is not None:
            return self._managed_server.num_envs
        return int(self._meta.get("num_envs", 1))

    @property
    def device(self) -> Any:
        """Cached device reported by the environment (zero network RPC)."""
        dev: Any = None
        endpoint = self._allocation or self._target
        if endpoint is not None:
            if len(self._env_table) == 1:
                dev = self._env_table[0].get("device")
            else:
                for entry in self._env_table:
                    if (
                        str(entry["url"]).rstrip("/") == endpoint.url
                        and int(entry["env_index"]) == endpoint.env_index
                    ):
                        dev = entry.get("device")
                        break
        if dev is None:
            dev = self._meta.get("device")
        if dev is None or (isinstance(dev, Sequence) and not isinstance(dev, str)):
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

    @property
    def endpoints(self) -> dict[str, dict[str, str]]:
        """Published ``{role: {port_name: host:port}}`` map for this allocated env."""
        alloc = self._allocation
        if alloc is None:
            return {}
        return {role: dict(ports) for role, ports in alloc.endpoints.items()}

    @property
    def _is_shared(self) -> bool:
        return self._meta.get("max_clients", 1) != 1

    @property
    def tools(self) -> tuple[dict[str, Any], ...]:
        """MCP tool schemas advertised by this environment."""
        alloc = self._allocation
        if alloc is not None:
            return tuple(dict(spec) for spec in alloc.tools)
        raw = self._meta.get("tools")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            return tuple(dict(spec) for spec in raw if isinstance(spec, Mapping))
        return ()

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        """OpenAI / HuggingFace ``apply_chat_template(tools=...)`` schemas for this env."""
        raw_tools = self.tools
        if not raw_tools:
            return []
        return [ToolSpec.from_mcp_dict(spec).to_openai_dict() for spec in raw_tools]

    @property
    def mcp_url(self) -> str | None:
        """Streamable HTTP MCP endpoint URL for this env, or ``None`` if no tools."""
        alloc = self._allocation
        if alloc is not None:
            return f"{alloc.url}{alloc.mcp_path}" if alloc.mcp_path else None
        mcp_path = self._meta.get("mcp_path")
        if self._is_shared and isinstance(mcp_path, str) and mcp_path:
            if self._target is not None:
                base_url = self._target.url
            else:
                shard_urls = self._unique_shard_urls(
                    include_unhealthy=False
                ) or self._unique_shard_urls(include_unhealthy=True)
                base_url = shard_urls[0] if shard_urls else self.url
            return f"{base_url}{mcp_path}"
        return None

    def _bounded_timeout(self, cap_s: float) -> float:
        return cap_s if self._timeout_s is None else min(cap_s, self._timeout_s)

    def _is_closing(self) -> bool:
        return self._closed or self._root_client._closed

    def _get_http_client(self, url: str) -> HTTPClient | _InProcessHTTPClient:
        if self._is_closing():
            raise RuntimeError("EnvClient has been closed.")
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
                    timeout_s=self._root_client._timeout_s,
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
        if self._server_idle_timeout_s is not None and self._server_idle_timeout_s > 0:
            return max(0.1, min(15.0, self._server_idle_timeout_s / 3.0))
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
            alloc = self._allocation
            if alloc is None:
                continue
            with contextlib.suppress(Exception):
                http = self._get_http_client(alloc.url)
                await http.post(
                    "/heartbeat",
                    {"client_id": self._client_id},
                    timeout_s=self._bounded_timeout(5.0),
                )

    async def _evict_stale_http_clients(self, active_urls: set[str]) -> None:
        """Close cached shard clients no longer referenced by any live endpoint or view."""
        if not self._root_owner:
            return
        keep = set(active_urls) | set(self._seed_urls)
        for endpoint in (self._allocation, self._target):
            if endpoint is not None:
                keep.add(endpoint.url)
        for child in list(self._child_views):
            for endpoint in (child._allocation, child._target):
                if endpoint is not None:
                    keep.add(endpoint.url)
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
                idle_timeout_s=self._server_idle_timeout_s,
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
        self._server_idle_timeout_s = snapshot.idle_timeout_s
        self._ordered_shard_urls = list(snapshot.ordered_shard_urls)
        self._shard_free_envs.clear()
        self._shard_free_envs.update(snapshot.shard_free_envs)
        self._unhealthy_urls.clear()
        self._unhealthy_urls.update(snapshot.unhealthy_urls)

        if self._requested_env_index is not None:
            if self._requested_env_index < 0 or self._requested_env_index >= len(
                all_envs
            ):
                raise IndexError(
                    f"env_index {self._requested_env_index} out of range for "
                    f"{len(all_envs)} discovered env instance(s)."
                )
            entry = all_envs[self._requested_env_index]
            if self._allocation is None:
                self._target = _ClientTarget(
                    url=str(entry["url"]).rstrip("/"),
                    env_index=int(entry["env_index"]),
                    num_envs=int(entry.get("num_envs", 1)),
                )

        active_urls = {
            str(entry["url"]).rstrip("/")
            for entry in all_envs
            if str(entry["url"]).rstrip("/") not in self._unhealthy_urls
        }
        await self._evict_stale_http_clients(active_urls)

    def _sync_from_root(self) -> None:
        """Mirror discovered topology and bind shared health/free-count state from ``_root_client``."""
        root = self._root_client
        self._env_table = list(root._env_table)
        self._ordered_shard_urls = list(root._ordered_shard_urls)
        self._methods = root._methods
        self._wrappers = root._wrappers
        self._meta = dict(root._meta)
        self._server_idle_timeout_s = root._server_idle_timeout_s
        self._unhealthy_urls = root._unhealthy_urls
        self._shard_free_envs = root._shard_free_envs
        self._discovered = root._discovered

    def new_session(
        self,
        *,
        group_id: str | int | None = None,
        timeout_s: float | None = None,
        allocate_wait_s: float | None = None,
    ) -> EnvClient[EnvT]:
        """Spawn a lightweight independent-allocation handle sharing this client's transports and topology."""
        root = self._root_client
        if root._closed:
            raise RuntimeError("EnvClient has been closed.")
        inst = cast(EnvClient[EnvT], type(self).__new__(type(self)))
        inst._init_state(
            seed_urls=list(root._seed_urls),
            env_index=None,
            client_id=None,
            transport=root._transport,
            compression=root._compression,
            device=root._device,
            timeout_s=timeout_s if timeout_s is not None else root._timeout_s,
            heartbeat_interval_s=root._heartbeat_interval_s,
            managed_server=None,
            shared_clients=root._shared_clients,
            root_owner=False,
            root_client=root,
            env_table=None,
            methods=None,
            meta=None,
            target=None,
            allocation=None,
            default_group_id=group_id,
            allocate_wait_s=(
                root._allocate_wait_s if allocate_wait_s is None else allocate_wait_s
            ),
        )
        if root._discovered:
            inst._sync_from_root()
        root._child_views.add(inst)
        return inst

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
        if not self._root_owner and self._target is None:
            await self._root_client.connect(
                expected_env_name=expected_env_name,
                expected_seed_offset=expected_seed_offset,
                expected_total_num_processes=expected_total_num_processes,
            )
            self._sync_from_root()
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
        if not self._root_owner and self._target is None:
            await self._root_client.refresh()
            self._sync_from_root()
            return self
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
                self._server_idle_timeout_s = self._root_client._server_idle_timeout_s
                if self._allocation is None:
                    self._target = _ClientTarget(
                        url=str(entry["url"]).rstrip("/"),
                        env_index=int(entry["env_index"]),
                        num_envs=int(entry.get("num_envs", 1)),
                    )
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
        if self._target is not None and count == 1:
            return self
        cached = self._indexed_views.get(idx)
        if cached is not None and not cached._closed:
            return cached
        entry = self._env_table[idx]
        child: EnvClient[EnvT] = EnvClient._from_bound_env(
            shard_url=str(entry["url"]).rstrip("/"),
            local_env_index=int(entry["env_index"]),
            bound_env_num_envs=int(entry.get("num_envs", 1)),
            client_id=None,
            parent=self,
            env_table=[entry],
            allocated=False,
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

    def _candidate_allocation_urls(self, *, group_id: Any = None) -> list[str]:
        if self._target is not None:
            return [self._target.url]
        if self._is_group_pinned() and group_id is not None:
            return [self._resolve_group_pinned_url(group_id)]
        urls = self._unique_shard_urls(include_unhealthy=False)
        if not urls:
            if not self._unique_shard_urls(include_unhealthy=True):
                raise RuntimeError("No EnvServer shard URLs available.")
            return []
        rr_owner = self._root_client
        start = rr_owner._rr_counter % len(urls)
        rr_owner._rr_counter += 1
        rotated = urls[start:] + urls[:start]
        free_envs = rr_owner._shard_free_envs
        if free_envs:
            if self._is_shared:
                rotated.sort(key=lambda u: free_envs.get(u, 1) <= 0)
            else:
                rotated.sort(key=lambda u: -free_envs.get(u, 1))
        return rotated

    def _require_target_url(self) -> str:
        if self._allocation is not None:
            return self._allocation.url
        if self._target is not None:
            return self._target.url
        urls = self._unique_shard_urls()
        if not urls:
            raise RuntimeError("EnvClient is not bound to any server shard.")
        return urls[0]

    async def health(self) -> dict[str, Any]:
        """Query ``GET /health`` on the primary endpoint."""
        await self.connect()
        url = self._seed_urls[0] if self._seed_urls else self.url
        return await self._get_http_client(url).get(
            "/health", timeout_s=self._timeout_s
        )

    async def _release_remote_ids(self, url: str, client_ids: Sequence[str]) -> None:
        """Best-effort shielded ``POST /release`` usable even after ``close()``."""
        if not client_ids:
            return
        normalized = url.rstrip("/")
        remaining: list[str] = []
        cached = self._shared_clients.get(normalized)
        if cached is not None:
            for cid in client_ids:
                try:
                    await asyncio.shield(
                        cached.post("/release", {"client_id": cid}, timeout_s=15.0)
                    )
                except Exception:
                    remaining.append(cid)
        else:
            remaining = list(client_ids)
        if not remaining:
            return
        managed = self._root_client._managed_server
        if managed is not None and not managed.is_running:
            return
        with contextlib.suppress(Exception):
            async with HTTPClient(
                normalized, transport="http-json", timeout_s=15.0
            ) as tmp_http:
                for cid in remaining:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(
                            tmp_http.post(
                                "/release", {"client_id": cid}, timeout_s=15.0
                            )
                        )

    async def _clear_stale_allocation(self, stale: _ClientAllocation) -> None:
        """Clear ``self._allocation`` only if it still points to ``stale``."""
        if self._alloc_lock is None:
            self._alloc_lock = asyncio.Lock()
        async with self._alloc_lock:
            if self._allocation is stale:
                self._allocation = None
                await self._cancel_heartbeat()

    async def _post_allocate_attempt(
        self,
        target_url: str,
        payload: dict[str, Any],
        *,
        release_on_abort: bool = True,
    ) -> tuple[dict[str, Any] | None, BaseException | None, bool]:
        """Attempt one ``POST /allocate`` call with unified close-fencing and cleanup."""
        if self._is_closing():
            raise RuntimeError("EnvClient has been closed.")
        http = self._get_http_client(target_url)
        try:
            reply = await http.post("/allocate", payload, timeout_s=self._timeout_s)
        except RPCError as exc:
            if self._is_closing():
                raise RuntimeError("EnvClient has been closed.") from None
            if exc.status == 410:
                raise
            if exc.status == 409:
                return None, exc, False
            if _is_shard_unavailable_error(exc):
                self._unhealthy_urls.add(target_url)
                self._shard_free_envs[target_url] = 0
                return None, exc, True
            raise
        except BaseException as exc:
            if self._is_closing():
                self._allocation = None
                await self._release_remote_ids(target_url, (self._client_id,))
                raise RuntimeError("EnvClient has been closed.") from None
            if _is_shard_unavailable_error(exc):
                self._unhealthy_urls.add(target_url)
                self._shard_free_envs[target_url] = 0
                return None, exc, True
            if release_on_abort:
                await self._release_remote_ids(target_url, (self._client_id,))
            raise

        if self._is_closing():
            self._allocation = None
            await self._release_remote_ids(target_url, (self._client_id,))
            raise RuntimeError("EnvClient has been closed.")
        return reply, None, False

    async def _ensure_allocated(
        self,
        *,
        group_id: Any = None,
        require_initialized: bool = False,
        refresh_existing: bool = False,
        stale_allocation: _ClientAllocation | None = None,
        wait_s: float | None = None,
    ) -> tuple[_ClientAllocation, bool]:
        """Ensure this client owns a confirmed server allocation and return ``(alloc, created)``."""
        if wait_s is not None and (
            isinstance(wait_s, bool)
            or not isinstance(wait_s, (int, float))
            or not math.isfinite(wait_s)
            or wait_s < 0
        ):
            raise ValueError(
                f"Expected finite non-negative wait_s or None, got {wait_s!r}."
            )
        effective_wait_s = self._allocate_wait_s if wait_s is None else float(wait_s)
        if self._is_closing():
            raise RuntimeError("EnvClient has been closed.")
        if self._alloc_lock is None:
            self._alloc_lock = asyncio.Lock()
        async with self._alloc_lock:
            if self._is_closing():
                raise RuntimeError("EnvClient has been closed.")
            if stale_allocation is not None and self._allocation is stale_allocation:
                self._allocation = None
                await self._cancel_heartbeat()
            # Re-route unindexed group_pinned clients when switching to a group_id
            # hashed to a different shard.
            if (
                self._allocation is not None
                and self._target is None
                and self._requested_env_index is None
                and self._is_group_pinned()
                and group_id is not None
            ):
                pinned_url = self._resolve_group_pinned_url(group_id)
                if self._allocation.url != pinned_url:
                    await self._release_locked()

            if self._allocation is not None:
                if not refresh_existing:
                    return self._allocation, False
                cached = self._allocation
                confirm_payload: dict[str, Any] = {
                    "client_id": self._client_id,
                    "env_index": cached.env_index,
                }
                if group_id is not None:
                    confirm_payload["group_id"] = group_id
                if require_initialized:
                    confirm_payload["require_initialized"] = True
                confirm_reply, confirm_err, _ = await self._post_allocate_attempt(
                    cached.url, confirm_payload, release_on_abort=False
                )
                if confirm_reply is not None:
                    refreshed_alloc = _ClientAllocation(
                        url=cached.url,
                        env_index=int(confirm_reply["env_index"]),
                        num_envs=int(confirm_reply.get("num_envs", cached.num_envs)),
                        group_id=group_id if group_id is not None else cached.group_id,
                        endpoints=cached.endpoints,
                        tools=cached.tools,
                        mcp_path=cached.mcp_path,
                    ).with_runtime_info(confirm_reply)
                    self._allocation = refreshed_alloc
                    self._unhealthy_urls.discard(cached.url)
                    self._ensure_heartbeat_running()
                    return refreshed_alloc, False
                self._allocation = None
                await self._cancel_heartbeat()
                if (
                    isinstance(confirm_err, RPCError)
                    and confirm_err.status == 409
                    and self._target is not None
                ):
                    raise confirm_err

            payload: dict[str, Any] = {"client_id": self._client_id}
            if self._target is not None:
                payload["env_index"] = self._target.env_index
            if group_id is not None:
                payload["group_id"] = group_id
            if require_initialized:
                payload["require_initialized"] = True

            candidates = self._candidate_allocation_urls(group_id=group_id)
            last_retryable: BaseException | None = None
            reply: dict[str, Any] | None = None
            chosen_url = candidates[0] if candidates else ""
            tried_urls: set[str] = set()
            unavailable_tried_urls: set[str] = set()
            refreshed = False
            saw_busy_409 = False
            wait_deadline = (
                time.monotonic() + effective_wait_s if effective_wait_s > 0.0 else None
            )
            backoff_s = 0.05

            while True:
                saw_unavailable = not candidates
                for idx, target_url in enumerate(candidates):
                    tried_urls.add(target_url)
                    reply, attempt_err, unavailable = await self._post_allocate_attempt(
                        target_url, payload, release_on_abort=True
                    )
                    if reply is not None:
                        chosen_url = target_url
                        break
                    last_retryable = attempt_err
                    if unavailable:
                        unavailable_tried_urls.add(target_url)
                        saw_unavailable = True
                        continue
                    if isinstance(attempt_err, RPCError) and attempt_err.status == 409:
                        saw_busy_409 = True
                    if not self._is_shared:
                        self._shard_free_envs[target_url] = 0
                    if idx + 1 >= len(candidates):
                        break

                if reply is not None:
                    break
                if self._is_closing():
                    raise RuntimeError("EnvClient has been closed.")
                if not refreshed and self._seed_urls and saw_unavailable:
                    refreshed = True
                    try:
                        await self.refresh()
                    except Exception:
                        break
                    if self._target is not None:
                        payload["env_index"] = self._target.env_index
                    candidates = [
                        u
                        for u in self._candidate_allocation_urls(group_id=group_id)
                        if (u not in tried_urls)
                        or (
                            u in unavailable_tried_urls
                            and u not in self._unhealthy_urls
                        )
                    ]
                    if candidates:
                        continue
                # Optional jittered backoff on 409 slot saturation (including group_pinned
                # shards and mixed busy+unavailable multi-shard clusters).
                if wait_deadline is not None and saw_busy_409:
                    remaining_wait = wait_deadline - time.monotonic()
                    if remaining_wait > 0.0:
                        sleep_s = min(
                            backoff_s * random.uniform(0.7, 1.3), remaining_wait
                        )
                        await asyncio.sleep(sleep_s)
                        if self._is_closing():
                            raise RuntimeError("EnvClient has been closed.")
                        backoff_s = min(backoff_s * 1.5, 2.0)
                        tried_urls.clear()
                        unavailable_tried_urls.clear()
                        refreshed = False
                        saw_busy_409 = False
                        candidates = self._candidate_allocation_urls(group_id=group_id)
                        if candidates:
                            continue
                break

            if reply is None:
                if last_retryable is not None:
                    raise last_retryable
                raise RPCError(
                    503,
                    "No healthy EnvServer shard URLs available for allocate().",
                )

            alloc = _ClientAllocation(
                url=chosen_url,
                env_index=int(reply["env_index"]),
                num_envs=int(
                    reply.get(
                        "num_envs",
                        self._target.num_envs if self._target is not None else 1,
                    )
                ),
                group_id=group_id,
            ).with_runtime_info(reply)
            self._allocation = alloc
            self._unhealthy_urls.discard(chosen_url)
            if not self._is_shared and chosen_url in self._shard_free_envs:
                self._shard_free_envs[chosen_url] = max(
                    0, self._shard_free_envs[chosen_url] - 1
                )
            self._ensure_heartbeat_running()
            return alloc, True

    async def allocate(
        self,
        *,
        group_id: str | int | None = None,
        wait_s: float | None = None,
    ) -> EnvClient[EnvT]:
        """Explicitly allocate or confirm a hosted environment instance and return ``self``."""
        await self.connect()
        effective_group_id = (
            group_id if group_id is not None else self._default_group_id
        )
        await self._ensure_allocated(
            group_id=effective_group_id, refresh_existing=True, wait_s=wait_s
        )
        return self

    @staticmethod
    def _validate_timeout_s(timeout_s: Any) -> float | None:
        if timeout_s is None:
            return None
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError(
                f"Expected finite positive timeout_s or None, got {timeout_s!r}."
            )
        return float(timeout_s)

    def _resolve_call_timeout(self, timeout_s: float | None) -> float | None:
        """Resolve an optional per-call HTTP timeout against the client default."""
        if timeout_s is None:
            return self._timeout_s
        return self._validate_timeout_s(timeout_s)

    async def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        env_ids: Any = None,
        group_id: str | int | None = None,
        is_start: bool | None = None,
        timeout_s: float | None = None,
        allocate_wait_s: float | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        """Reset this client's environment, allocating an instance first if needed.

        ``group_id`` may be supplied either as the top-level ``group_id``
        argument or inside ``options["group_id"]`` (if both are provided, their
        ``str()`` values must match). For ``group_pinned`` environments, the
        effective ``group_id`` drives deterministic shard routing and is
        propagated into ``options["group_id"]`` when omitted there.
        """
        effective_timeout = self._resolve_call_timeout(timeout_s)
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
        effective_group_id = (
            group_id
            if group_id is not None
            else (opt_group_id if opt_group_id is not None else self._default_group_id)
        )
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

        alloc, allocated_now = await self._ensure_allocated(
            group_id=effective_group_id, wait_s=allocate_wait_s
        )
        base_payload: dict[str, Any] = {"client_id": self._client_id}
        if seed is not None:
            base_payload["seed"] = seed
        if effective_options is not None:
            base_payload["options"] = effective_options
        if env_ids is not None:
            base_payload["env_ids"] = env_ids
        if effective_group_id is not None:
            base_payload["group_id"] = effective_group_id
        if is_start is not None:
            base_payload["is_start"] = bool(is_start)
        if kwargs:
            base_payload["kwargs"] = kwargs

        while True:
            payload = {**base_payload, "env_index": alloc.env_index}
            http = self._get_http_client(alloc.url)
            try:
                reply = await http.post("/reset", payload, timeout_s=effective_timeout)
                break
            except RPCError as exc:
                if exc.status == STOPPED_HTTP_STATUS:
                    raise KeyboardInterrupt(str(exc)) from None
                if exc.status == 404:
                    if not allocated_now:
                        # Cached allocation was reclaimed server-side (cancel_group or idle timeout);
                        # clear stale ownership under _alloc_lock, re-allocate once, and retry reset.
                        alloc, allocated_now = await self._ensure_allocated(
                            group_id=effective_group_id,
                            stale_allocation=alloc,
                            wait_s=allocate_wait_s,
                        )
                        continue
                    await self._clear_stale_allocation(alloc)
                raise

        if isinstance(reply.get("methods"), list):
            self._methods = frozenset(reply["methods"])
        if isinstance(reply.get("meta"), Mapping):
            self._meta = merge_env_meta(self._meta, reply["meta"])
        if self._allocation is alloc:
            self._allocation = replace(
                alloc.with_runtime_info(reply),
                group_id=(
                    effective_group_id
                    if effective_group_id is not None
                    else alloc.group_id
                ),
            )
        return self._decode_tool_result_obs(reply["obs"], reply), reply["info"]

    async def _post_op(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout_s: Any = _DEFAULT_TIMEOUT,
    ) -> Any:
        """Send an allocation-bound RPC, auto-allocating shared envs on first call."""
        await self.connect()
        effective_timeout = (
            self._timeout_s if timeout_s is _DEFAULT_TIMEOUT else timeout_s
        )
        if self._allocation is None and (self._target is not None or self._is_shared):
            await self._ensure_allocated(
                group_id=self._default_group_id,
                require_initialized=not self._is_shared,
            )

        retried_failover = False
        while True:
            alloc = self._allocation
            req_payload = {"client_id": self._client_id, **payload}
            if alloc is not None:
                req_payload["env_index"] = alloc.env_index
                target_url = alloc.url
            else:
                target_url = self._require_target_url()

            http = self._get_http_client(target_url)
            try:
                reply = await http.post(path, req_payload, timeout_s=effective_timeout)
                self._unhealthy_urls.discard(target_url)
                return reply
            except BaseException as exc:
                if isinstance(exc, RPCError) and exc.status == STOPPED_HTTP_STATUS:
                    raise KeyboardInterrupt(str(exc)) from None
                is_stale_404 = isinstance(exc, RPCError) and exc.status == 404
                is_unavail = self._target is None and _is_shard_unavailable_error(exc)
                if (
                    self._is_shared
                    and alloc is not None
                    and not retried_failover
                    and (is_stale_404 or is_unavail)
                ):
                    if is_unavail:
                        self._unhealthy_urls.add(target_url)
                        if target_url in self._shard_free_envs:
                            self._shard_free_envs[target_url] = 0
                    effective_group_id = (
                        alloc.group_id
                        if alloc.group_id is not None
                        else self._default_group_id
                    )
                    await self._ensure_allocated(
                        group_id=effective_group_id,
                        stale_allocation=alloc,
                    )
                    retried_failover = True
                    continue
                raise

    @staticmethod
    def _decode_tool_result_obs(obs: Any, reply: Mapping[str, Any]) -> Any:
        """Reconstruct ``ToolResult`` observations encoded by ``EnvServer``."""
        obs_kind = reply.get("obs_kind")
        if obs_kind == "tool_result" and isinstance(obs, Mapping):
            return ToolResult.from_dict(obs)
        if obs_kind == "tool_result_list" and isinstance(obs, list):
            raw_indices = reply.get("obs_tool_result_indices")
            indices = (
                set(raw_indices)
                if isinstance(raw_indices, (list, tuple))
                else set(range(len(obs)))
            )
            return [
                ToolResult.from_dict(item)
                if idx in indices and isinstance(item, Mapping)
                else item
                for idx, item in enumerate(obs)
            ]
        return obs

    @classmethod
    def _decode_step_reply(cls, reply: Mapping[str, Any]) -> Any:
        """Reconstruct ``ToolResult`` observations inside a ``step`` / ``chunk_step`` reply."""
        result = reply["result"]
        if not (reply.get("obs_kind") and isinstance(result, (tuple, list)) and result):
            return result
        return (cls._decode_tool_result_obs(result[0], reply), *result[1:])

    async def step(self, action: Any, *, timeout_s: float | None = None) -> Any:
        """Step the allocated environment with ``action``."""
        reply = await self._post_op(
            "/step",
            {"action": action},
            timeout_s=self._resolve_call_timeout(timeout_s),
        )
        return self._decode_step_reply(reply)

    async def prepare_actions(
        self, raw_chunk_actions: Any, context: ActionContext
    ) -> Any:
        """Adapt raw policy chunk actions via the hosted environment's ``prepare_actions``."""
        reply = await self._post_op(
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
        timeout_s: float | None = None,
    ) -> Any:
        """Step an action chunk on the allocated environment.

        When ``action_context`` is provided, the server runs the environment's
        :meth:`prepare_actions` before stepping in the same RPC round-trip.
        """
        payload: dict[str, Any] = {"actions": actions}
        if action_context is not None:
            payload["action_context"] = action_context.to_dict()
        reply = await self._post_op(
            "/chunk_step",
            payload,
            timeout_s=self._resolve_call_timeout(timeout_s),
        )
        return self._decode_step_reply(reply)

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        sandbox: str | None = None,
        timeout_s: float | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        """Execute a command inside the allocated sandbox (or named ``sandbox`` role)."""
        payload: dict[str, Any] = {
            "command": command,
            "timeout_s": float(timeout_s) if timeout_s is not None else None,
        }
        if sandbox is not None:
            payload["sandbox"] = sandbox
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
        reply = await self._post_op("/exec", payload, timeout_s=req_timeout)
        return ExecResult.from_dict(reply)

    async def put_file(
        self, path: str, content: bytes | str, *, sandbox: str | None = None
    ) -> None:
        """Write ``content`` to ``path`` relative to the allocated sandbox workspace."""
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        payload: dict[str, Any] = {"path": path, "content": raw}
        if sandbox is not None:
            payload["sandbox"] = sandbox
        await self._post_op("/put_file", payload)

    async def get_file(self, path: str, *, sandbox: str | None = None) -> bytes:
        """Read bytes from ``path`` relative to the allocated sandbox workspace."""
        payload: dict[str, Any] = {"path": path}
        if sandbox is not None:
            payload["sandbox"] = sandbox
        reply = await self._post_op("/get_file", payload)
        data = reply["content"]
        return data.encode("utf-8") if isinstance(data, str) else bytes(data)

    async def evaluate(
        self,
        sample: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> EvalResult:
        """Evaluate the allocated environment and return a structured :class:`EvalResult`."""
        payload: dict[str, Any] = {}
        if sample is not None:
            payload["sample"] = sample
        reply = await self._post_op(
            "/evaluate",
            payload,
            timeout_s=self._resolve_call_timeout(timeout_s),
        )
        return EvalResult.from_dict(reply)

    async def list_tools(self, *, timeout_s: float | None = None) -> list[ToolSpec]:
        """Query fresh tool descriptors from the allocated environment and refresh caches."""
        effective_timeout = self._resolve_call_timeout(timeout_s)
        reply = await self._post_op(
            "/list_tools",
            {},
            timeout_s=effective_timeout,
        )
        if isinstance(reply, Mapping) and self._allocation is not None:
            self._allocation = self._allocation.with_runtime_info(reply)
        raw_tools = reply.get("tools") if isinstance(reply, Mapping) else ()
        return [
            ToolSpec.from_mcp_dict(spec)
            for spec in (raw_tools or ())
            if isinstance(spec, Mapping)
        ]

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | str | None = None,
        *,
        timeout_s: float | None = None,
        raise_on_error: bool = True,
    ) -> Any:
        """Invoke a tool on the allocated environment.

        Accepts either a keyword mapping or a JSON object string for ``arguments``.
        When ``raise_on_error=False``, argument validation and tool execution errors
        are returned as ``ToolResult(..., is_error=True)`` while infrastructure and
        cancellation errors (:class:`RPCError`, :class:`TransportError`,
        ``CancelledError``) still propagate.
        """
        effective_timeout = self._resolve_call_timeout(timeout_s)
        if raise_on_error:
            payload_args: Any = ToolSpec.normalize_arguments(arguments, tool_name=name)
        else:
            # Let the server check allocation liveness first so cancelled/released
            # sessions always raise RPCError instead of returning a synthetic ToolResult.
            payload_args = arguments
        reply = await self._post_op(
            "/call_tool",
            {"name": name, "arguments": payload_args},
            timeout_s=effective_timeout,
        )
        if not reply.get("ok", True):
            err_msg = str(reply.get("error") or f"Tool {name!r} failed.")
            if not raise_on_error:
                return ToolResult.text(err_msg, is_error=True)
            if reply.get("error_kind") == "invalid_arguments":
                raise ToolArgumentError(err_msg)
            raise RuntimeError(err_msg)
        if reply.get("result_kind") == "tool_result":
            return ToolResult.from_dict(reply["result"])
        return reply["result"]

    async def fork(self, n: int) -> list[EnvClient[EnvT]]:
        """Allocate ``n`` branch instances and clone the current episode state/workspace."""
        count = int(n)
        if count <= 0:
            raise RPCError(400, f"Expected fork n > 0, got {count}.")
        await self.connect()
        if self._allocation is None and self._target is not None:
            await self._ensure_allocated(require_initialized=True)
        if self._allocation is None:
            raise RPCError(
                404,
                f"Client {self._client_id!r} has no active allocation; "
                "call allocate() or reset() first.",
            )

        parent_alloc = self._allocation
        target_ids = [f"fork-{uuid.uuid4().hex[:12]}" for _ in range(count)]
        http = self._get_http_client(parent_alloc.url)

        # Phase 1: atomically allocate n matching branch instances on parent's shard.
        try:
            alloc_reply = await http.post(
                "/allocate",
                {
                    "client_ids": target_ids,
                    "source_client_id": self._client_id,
                    "source_env_index": parent_alloc.env_index,
                },
                timeout_s=self._timeout_s,
            )
        except RPCError:
            raise
        except BaseException:
            await self._release_remote_ids(parent_alloc.url, target_ids)
            raise

        if self._closed or self._root_client._closed:
            await self._release_remote_ids(parent_alloc.url, target_ids)
            raise RuntimeError("EnvClient has been closed.")

        # Phase 2: materialize branch handles with full root metadata, register them
        # on _root_client immediately so concurrent root.close() releases them, and
        # start heartbeats so long hydration never expires under tight idle_timeout_s.
        source_table = self._root_client._env_table or self._env_table
        table_by_key = {
            (str(e["url"]).rstrip("/"), int(e["env_index"])): e for e in source_table
        }
        branches: list[EnvClient[EnvT]] = []
        for item in alloc_reply["allocations"]:
            branch_idx = int(item["env_index"])
            branch_num_envs = int(item.get("num_envs", parent_alloc.num_envs))
            matched = table_by_key.get((parent_alloc.url, branch_idx))
            branch_entry: EnvEndpointInfo = (
                EnvEndpointInfo(**matched)
                if matched is not None
                else EnvEndpointInfo(
                    url=parent_alloc.url,
                    env_index=branch_idx,
                    global_index=int(item.get("global_index", branch_idx)),
                    num_envs=branch_num_envs,
                    seed_offset=int(item.get("seed_offset", 0)),
                    total_num_processes=int(item.get("total_num_processes", 1)),
                    **({"device": item["device"]} if "device" in item else {}),
                )
            )
            branch: EnvClient[EnvT] = EnvClient._from_bound_env(
                shard_url=parent_alloc.url,
                local_env_index=branch_idx,
                bound_env_num_envs=branch_num_envs,
                client_id=str(item["client_id"]),
                parent=self,
                env_table=[branch_entry],
                allocated=True,
            )
            self._root_client._child_views.add(branch)
            branch._ensure_heartbeat_running()
            branches.append(branch)

        # Phase 3: hydrate all allocated branches; on any error or cancellation,
        # release every allocated branch via normal branch.close().
        try:
            fork_reply = await http.post(
                "/fork",
                {
                    "client_id": self._client_id,
                    "env_index": parent_alloc.env_index,
                    "target_client_ids": target_ids,
                },
                timeout_s=self._timeout_s,
            )
        except BaseException as exc:
            if branches:
                await asyncio.gather(
                    *(asyncio.shield(b.close()) for b in branches),
                    return_exceptions=True,
                )
            if isinstance(exc, RPCError) and exc.status == STOPPED_HTTP_STATUS:
                raise KeyboardInterrupt(str(exc)) from None
            raise

        branch_infos = fork_reply.get("branches")
        if isinstance(branch_infos, list):
            by_cid = {
                str(item.get("client_id") or ""): item
                for item in branch_infos
                if isinstance(item, Mapping)
            }
            for branch in branches:
                info = by_cid.get(branch.client_id)
                if info is not None and branch._allocation is not None:
                    branch._allocation = branch._allocation.with_runtime_info(info)
        return branches

    async def _post_pause_resume(self, route: str) -> None:
        await self.connect()
        if self._target is not None:
            payload: dict[str, Any] = {
                "client_id": self._client_id,
                "env_index": self._target.env_index,
            }
            await self._get_http_client(self._target.url).post(
                route, payload, timeout_s=self._timeout_s
            )
            return
        if self._allocation is not None:
            await self._get_http_client(self._allocation.url).post(
                route, {"client_id": self._client_id}, timeout_s=self._timeout_s
            )
            return
        for url in self._unique_shard_urls():
            await self._get_http_client(url).post(route, {}, timeout_s=self._timeout_s)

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
        """Cancel and release all active allocations tagged with ``group_id`` across shards."""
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
        reply = await self._post_op(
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
        payload: dict[str, Any] = {"client_id": self._client_id}
        if self._allocation is not None:
            target_url: str | None = self._allocation.url
            payload["env_index"] = self._allocation.env_index
        elif self._target is not None:
            target_url = self._target.url
            payload["env_index"] = self._target.env_index
        else:
            target_url = self._seed_urls[0] if self._seed_urls else None
        if target_url is None:
            return 0
        timeout_s = self._bounded_timeout(10.0)
        async with HTTPClient(
            target_url, transport="http-json", timeout_s=timeout_s
        ) as http:
            data = await http.post("/stop", payload, timeout_s=timeout_s)
        return int(data.get("stopped", 0)) if isinstance(data, Mapping) else 0

    async def close_env(self) -> None:
        """Close the remote hosted environment and propagate any close error."""
        if self._close_task is not None:
            await asyncio.shield(self._close_task)
            return
        payload: dict[str, Any] = {"client_id": self._client_id}
        target_url: str | None = None
        if self._allocation is not None:
            target_url = self._allocation.url
            payload["env_index"] = self._allocation.env_index
        elif self._target is not None:
            target_url = self._target.url
            payload["env_index"] = self._target.env_index
        http = (
            self._get_http_client(target_url)
            if target_url is not None and not self._is_closing()
            else None
        )
        self._closed = True
        close_error: list[BaseException] = []

        async def _close_env_impl() -> None:
            await self._cancel_heartbeat()
            try:
                if http is not None:
                    await http.post("/close_env", payload, timeout_s=self._timeout_s)
            except BaseException as exc:
                close_error.append(exc)
            finally:
                self._allocation = None
                await self._close_local_views()
                await self._cleanup_owned_resources()

        self._close_task = asyncio.create_task(_close_env_impl())
        await asyncio.shield(self._close_task)
        if close_error:
            raise close_error[0]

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

    async def _release_locked(self) -> int:
        """Release ``self._allocation`` while holding ``self._alloc_lock``."""
        alloc = self._allocation
        if alloc is None:
            return 0
        http = self._shared_clients.get(alloc.url)
        if http is None:
            self._allocation = None
            await self._cancel_heartbeat()
            await self._release_remote_ids(alloc.url, (self._client_id,))
            return 0
        try:
            reply = await http.post(
                "/release",
                {"client_id": self._client_id},
                timeout_s=15.0,
            )
        except BaseException as exc:
            if _is_shard_unavailable_error(exc):
                self._allocation = None
                await self._cancel_heartbeat()
            raise
        self._allocation = None
        await self._cancel_heartbeat()
        released = int(reply.get("released", 0))
        if released > 0 and alloc.url in self._shard_free_envs:
            if not self._is_shared:
                self._shard_free_envs[alloc.url] += released
            elif self._shard_free_envs[alloc.url] == 0:
                self._shard_free_envs[alloc.url] = 1
        return released

    async def release(self) -> int:
        """Release this client's allocated environment on the remote server."""
        if self._allocation is None:
            return 0
        if self._alloc_lock is None:
            self._alloc_lock = asyncio.Lock()
        async with self._alloc_lock:
            return await self._release_locked()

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
        else:
            self._detach_from_parent()

    async def _close_impl(self, *, release_alloc: bool = True) -> None:
        await self._cancel_heartbeat()
        await self._close_local_views()

        if release_alloc:
            alloc = self._allocation
            if alloc is not None:
                try:
                    await self.release()
                except Exception:
                    if self._allocation is alloc:
                        self._allocation = None
                    if self._root_client._closed:
                        await self._release_remote_ids(alloc.url, (self._client_id,))

        await self._cleanup_owned_resources()

    async def close(self) -> None:
        """Idempotently release this client's allocation and clean up owned resources."""
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close_impl())
        await asyncio.shield(self._close_task)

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
    def client_id(self) -> str:
        return self._client.client_id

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
    def closed(self) -> bool:
        """Whether this client handle has been closed."""
        return self._closed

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

    @property
    def endpoints(self) -> dict[str, dict[str, str]]:
        """Published ``{role: {port_name: host:port}}`` map for this allocated env."""
        return self._client.endpoints

    @property
    def tools(self) -> tuple[dict[str, Any], ...]:
        """MCP tool schemas advertised by the allocated environment."""
        return self._client.tools

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        """OpenAI / HuggingFace ``apply_chat_template(tools=...)`` schemas for this env."""
        return self._client.openai_tools

    @property
    def mcp_url(self) -> str | None:
        """Streamable HTTP MCP endpoint URL for this allocation, or ``None`` if no tools."""
        return self._client.mcp_url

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

    def allocate(
        self,
        *,
        group_id: str | int | None = None,
        wait_s: float | None = None,
    ) -> SyncEnvClient[EnvT]:
        """Explicitly allocate a hosted environment instance and return ``self``."""
        self._runner.run(self._client.allocate(group_id=group_id, wait_s=wait_s))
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
        timeout_s: float | None = None,
        allocate_wait_s: float | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        return self._runner.run(
            self._client.reset(
                seed=seed,
                options=options,
                env_ids=env_ids,
                group_id=group_id,
                is_start=is_start,
                timeout_s=timeout_s,
                allocate_wait_s=allocate_wait_s,
                **kwargs,
            )
        )

    def step(self, action: Any, *, timeout_s: float | None = None) -> Any:
        return self._runner.run(self._client.step(action, timeout_s=timeout_s))

    def prepare_actions(self, raw_chunk_actions: Any, context: ActionContext) -> Any:
        return self._runner.run(
            self._client.prepare_actions(raw_chunk_actions, context)
        )

    def chunk_step(
        self,
        actions: Any,
        *,
        action_context: ActionContext | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        return self._runner.run(
            self._client.chunk_step(
                actions, action_context=action_context, timeout_s=timeout_s
            )
        )

    def exec(
        self,
        command: str | Sequence[str],
        *,
        sandbox: str | None = None,
        timeout_s: float | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        return self._runner.run(
            self._client.exec(
                command, sandbox=sandbox, timeout_s=timeout_s, cwd=cwd, env=env
            )
        )

    def put_file(
        self, path: str, content: bytes | str, *, sandbox: str | None = None
    ) -> None:
        self._runner.run(self._client.put_file(path, content, sandbox=sandbox))

    def get_file(self, path: str, *, sandbox: str | None = None) -> bytes:
        return self._runner.run(self._client.get_file(path, sandbox=sandbox))

    def evaluate(
        self,
        sample: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> EvalResult:
        return self._runner.run(self._client.evaluate(sample, timeout_s=timeout_s))

    def list_tools(self, *, timeout_s: float | None = None) -> list[ToolSpec]:
        """Query fresh tool descriptors from the allocated environment."""
        return self._runner.run(self._client.list_tools(timeout_s=timeout_s))

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | str | None = None,
        *,
        timeout_s: float | None = None,
        raise_on_error: bool = True,
    ) -> Any:
        """Invoke a tool on the allocated environment."""
        return self._runner.run(
            self._client.call_tool(
                name,
                arguments,
                timeout_s=timeout_s,
                raise_on_error=raise_on_error,
            )
        )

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
        """Release the client allocation and stop any owned background event loop."""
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

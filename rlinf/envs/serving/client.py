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
directly to the :class:`EnvServer` shard(s) hosting its slots over
:class:`rlinf.scheduler.HTTPClient` (zero ``torch`` and zero ``ray`` required).

- Before ``reset()``: inspect ``health()``, ``pause()``, ``resume()``,
  ``prefetch()``, and ``cancel_group()``.
- Multi-slot views: ``client.slot(i)`` returns a same-type :class:`EnvClient`
  bound directly to global slot ``i`` on its owning shard.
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
import weakref
import zlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Generic, TypeVar

from rlinf.scheduler.connection.http import HTTPClient, RPCError, TransportMode
from rlinf.scheduler.transport.codec import CompressionCodec

from ..env import EnvPhase, EvalResult, ShardConfig
from ..sandbox import ExecResult, Sandbox
from .inspector import RESERVED_CLIENT_NAMES, STOPPED_HTTP_STATUS, _EnvInspector
from .server import EnvServer

logger = logging.getLogger(__name__)

EnvT = TypeVar("EnvT")


class _InProcessHTTPClient:
    """Zero-copy transport facade for an :class:`EnvClient` talking to its own in-process :class:`EnvServer`."""

    def __init__(self, server: EnvServer) -> None:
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
        slot_id: int | None = None,
        transport: TransportMode = "auto",
        compression: CompressionCodec = "none",
        device: Any = None,
        timeout_s: float = 120.0,
        heartbeat_interval_s: float = 15.0,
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
            slot_id=slot_id,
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
            slot_table=None,
            methods=None,
            meta=None,
            bound_url=None,
            local_slot_id=None,
            lease_active=False,
            endpoints=None,
        )

    def _init_state(
        self,
        *,
        seed_urls: list[str],
        slot_id: int | None,
        lease_id: str | None,
        transport: TransportMode,
        compression: CompressionCodec,
        device: Any,
        timeout_s: float,
        heartbeat_interval_s: float,
        managed_server: EnvServer | None,
        shared_clients: dict[str, HTTPClient | _InProcessHTTPClient] | None,
        root_owner: bool,
        root_client: EnvClient[Any] | None,
        slot_table: list[dict[str, Any]] | None,
        methods: frozenset[str] | None,
        meta: dict[str, Any] | None,
        bound_url: str | None,
        local_slot_id: int | None,
        lease_active: bool,
        endpoints: dict[str, str] | None,
    ) -> None:
        self._seed_urls: list[str] = seed_urls
        self._requested_slot_id: int | None = (
            int(slot_id) if slot_id is not None else None
        )
        self._lease_id: str = lease_id or f"lease-{uuid.uuid4().hex[:12]}"
        self._transport: TransportMode = transport
        self._compression: CompressionCodec = compression
        self._device = _EnvInspector.normalize_device(device)
        self._timeout_s = float(timeout_s)
        self._heartbeat_interval_s = float(heartbeat_interval_s)

        self._managed_server: EnvServer | None = managed_server
        self._shared_clients: dict[str, HTTPClient | _InProcessHTTPClient] = (
            shared_clients if shared_clients is not None else {}
        )
        self._root_owner: bool = root_owner
        self._root_client: EnvClient[Any] = (
            self if root_owner or root_client is None else root_client
        )
        self._child_views: weakref.WeakSet[EnvClient[Any]] = weakref.WeakSet()

        self._slot_table: list[dict[str, Any]] = (
            list(slot_table) if slot_table is not None else []
        )
        self._methods: frozenset[str] = methods if methods is not None else frozenset()
        self._meta: dict[str, Any] = dict(meta) if meta is not None else {}
        self._bound_url: str | None = bound_url
        self._pending_reset_url: str | None = None
        self._maybe_leased_url: str | None = None
        self._local_slot_id: int | None = local_slot_id
        self._assigned_slot_id: int | None = local_slot_id
        self._lease_active: bool = lease_active
        self._endpoints: dict[str, str] = dict(endpoints) if endpoints else {}
        self._pending_is_start: bool | None = None
        self._discovered: bool = slot_table is not None and methods is not None
        self._closed: bool = False
        self._connect_lock: asyncio.Lock | None = None
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._rr_counter: int = 0

    @classmethod
    def _from_managed_server(
        cls,
        server: EnvServer,
        *,
        transport: TransportMode,
        compression: CompressionCodec,
        device: Any,
        timeout_s: float,
    ) -> EnvClient[Any]:
        inst = cls.__new__(cls)
        inst._init_state(
            seed_urls=[],
            slot_id=None,
            lease_id=None,
            transport=transport,
            compression=compression,
            device=device,
            timeout_s=timeout_s,
            heartbeat_interval_s=15.0,
            managed_server=server,
            shared_clients=None,
            root_owner=True,
            root_client=None,
            slot_table=None,
            methods=None,
            meta=None,
            bound_url=None,
            local_slot_id=None,
            lease_active=False,
            endpoints=None,
        )
        return inst

    @classmethod
    def _from_bound_slot(
        cls,
        *,
        shard_url: str,
        local_slot_id: int,
        lease_id: str | None,
        parent: EnvClient[Any],
        slot_table: list[dict[str, Any]],
        lease_active: bool,
        endpoints: dict[str, str] | None = None,
    ) -> EnvClient[Any]:
        inst = cls.__new__(cls)
        inst._init_state(
            seed_urls=[shard_url],
            slot_id=local_slot_id,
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
            slot_table=slot_table,
            methods=parent._methods,
            meta=parent._meta,
            bound_url=shard_url,
            local_slot_id=local_slot_id,
            lease_active=lease_active,
            endpoints=endpoints,
        )
        return inst

    @classmethod
    def launch(
        cls,
        target: str | type[Any] | Callable[..., Any],
        *,
        num_envs: int = 1,
        num_slots: int = 1,
        dir: str | Path = ".rlinf",
        sandbox: Sandbox | None = None,
        env_cfg: Any = None,
        cluster: Any = None,
        placement: Any = None,
        warm_size: int = 0,
        compression: CompressionCodec = "none",
        device: Any = None,
        lease_ttl_s: float = 120.0,
        shard: ShardConfig | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        transport: TransportMode = "auto",
        timeout_s: float = 120.0,
    ) -> EnvClient[Any]:
        """Create an :class:`EnvClient` backed by a managed :class:`EnvServer`.

        The managed server starts automatically on ``async with`` / ``with client.sync()``
        entry or first call, and shuts down cleanly when this client closes.
        """
        if isinstance(target, str):
            server = EnvServer.from_name(
                target,
                num_envs=num_envs,
                num_slots=num_slots,
                host=host,
                port=port,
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
            )
        else:
            server = EnvServer(
                target,
                num_envs=num_envs,
                num_slots=num_slots,
                host=host,
                port=port,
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
            )
        return cls._from_managed_server(
            server,
            transport=transport,
            compression=compression,
            device=device,
            timeout_s=timeout_s,
        )

    @property
    def lease_id(self) -> str:
        """Unique lease identifier owned by this client instance."""
        return self._lease_id

    @property
    def slot_id(self) -> int | None:
        """Bound or dynamically assigned local slot index on the active shard."""
        return (
            self._local_slot_id
            if self._local_slot_id is not None
            else self._assigned_slot_id
        )

    @property
    def slots(self) -> tuple[dict[str, Any], ...]:
        """Discovered global slot descriptors from ``GET /health``."""
        return tuple(dict(entry) for entry in self._slot_table)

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
    def endpoints(self) -> dict[str, str]:
        """Protocol endpoints exposed by the bound sandbox (e.g. ``adb``, ``vnc``, ``ssh``)."""
        return self._endpoints

    @property
    def methods(self) -> frozenset[str]:
        """Whitelisted public methods advertised by the target :class:`EnvServer`."""
        return self._methods

    @property
    def num_envs(self) -> int:
        """Cached environment count per slot (zero network RPC)."""
        return int(self._meta.get("num_envs", 1))

    @property
    def device(self) -> Any:
        """Cached device reported by the environment (zero network RPC)."""
        dev = self._meta.get("device")
        if dev is None:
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
    def is_start(self) -> bool:
        """Pending ``is_start`` flag forwarded on the next :meth:`reset`."""
        return bool(self._pending_is_start)

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._pending_is_start = bool(value)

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
                    device=self._device,
                    timeout_s=self._timeout_s,
                )
            self._shared_clients[normalized] = client
        return client

    def _unique_shard_urls(self) -> list[str]:
        seen: list[str] = []
        for entry in self._slot_table:
            u = str(entry["url"]).rstrip("/")
            if u not in seen:
                seen.append(u)
        if not seen and self._seed_urls:
            seen.extend(self._seed_urls)
        return seen

    def _validate_discovered_shard(
        self,
        env_name: str,
        slots: list[dict[str, Any]],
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
        check_slots = slots
        if self._requested_slot_id is not None:
            if 0 <= self._requested_slot_id < len(slots):
                check_slots = [slots[self._requested_slot_id]]
            else:
                raise ValueError(
                    f"Requested slot_id={self._requested_slot_id} out of range for "
                    f"server with {len(slots)} slot(s)."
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
            for entry in check_slots
        )
        if not matched:
            raise ValueError(
                f"Shard metadata mismatch at {self._seed_urls[0]!r}: expected "
                f"(seed_offset={expected_seed_offset}, "
                f"total_num_processes={expected_total_num_processes}), "
                f"found slots={check_slots}."
            )

    def _ensure_heartbeat_running(self) -> None:
        if self._closed or self._heartbeat_interval_s <= 0:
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
            await asyncio.sleep(self._heartbeat_interval_s)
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
                    timeout_s=min(5.0, self._timeout_s),
                )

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
            if self._discovered:
                return self
            started_managed = False
            try:
                if (
                    self._managed_server is not None
                    and not self._managed_server.is_running
                ):
                    await self._managed_server.start()
                    started_managed = True
                    self._seed_urls = [self._managed_server.url.rstrip("/")]

                all_slots: list[dict[str, Any]] = []
                methods: set[str] = set()
                meta: dict[str, Any] = {}
                env_name = ""
                for seed_url in self._seed_urls:
                    http = self._get_http_client(seed_url)
                    info = await http.get("/health", timeout_s=self._timeout_s)
                    env_name = str(info.get("env_name", env_name))
                    methods.update(info.get("methods") or ())
                    if isinstance(info.get("meta"), Mapping):
                        meta.update(info["meta"])
                    raw_slots = info.get("slots")
                    if isinstance(raw_slots, list) and raw_slots:
                        for item in raw_slots:
                            entry = dict(item)
                            entry["url"] = str(entry.get("url") or seed_url).rstrip("/")
                            all_slots.append(entry)
                    else:
                        cap = int(info.get("capacity", info.get("num_slots", 1)))
                        for idx in range(cap):
                            all_slots.append(
                                {
                                    "url": seed_url,
                                    "slot_id": idx,
                                    "global_slot_id": len(all_slots),
                                    "seed_offset": idx,
                                    "total_num_processes": cap,
                                }
                            )

                self._validate_discovered_shard(
                    env_name,
                    all_slots,
                    expected_env_name=expected_env_name,
                    expected_seed_offset=expected_seed_offset,
                    expected_total_num_processes=expected_total_num_processes,
                )
                self._slot_table = all_slots
                self._methods = frozenset(methods)
                self._meta = meta
                if self._requested_slot_id is not None:
                    if self._requested_slot_id < 0 or self._requested_slot_id >= len(
                        all_slots
                    ):
                        raise IndexError(
                            f"slot_id {self._requested_slot_id} out of range for "
                            f"{len(all_slots)} discovered slot(s)."
                        )
                    entry = all_slots[self._requested_slot_id]
                    self._bound_url = str(entry["url"]).rstrip("/")
                    self._local_slot_id = int(entry["slot_id"])
                elif all_slots:
                    self._bound_url = str(all_slots[0]["url"]).rstrip("/")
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
                raise

    def slot(self, index: int) -> EnvClient[EnvT]:
        """Return a same-type :class:`EnvClient` bound directly to global slot ``index``."""
        if self._closed:
            raise RuntimeError("EnvClient has been closed.")
        if not self._discovered:
            raise RuntimeError(
                "Call connect() (or enter `async with`) before calling client.slot(index)."
            )
        idx = int(index)
        if idx < 0 or idx >= len(self._slot_table):
            raise IndexError(
                f"Slot index {idx} out of range [0, {len(self._slot_table)})."
            )
        entry = self._slot_table[idx]
        child: EnvClient[EnvT] = EnvClient._from_bound_slot(
            shard_url=str(entry["url"]).rstrip("/"),
            local_slot_id=int(entry["slot_id"]),
            lease_id=None,
            parent=self,
            slot_table=[entry],
            lease_active=False,
        )
        self._root_client._child_views.add(child)
        return child

    def _is_group_pinned(self) -> bool:
        spec = self._meta.get("spec") if isinstance(self._meta, Mapping) else None
        return bool(isinstance(spec, Mapping) and spec.get("group_pinned"))

    def _candidate_reset_urls(self, *, group_id: Any = None) -> list[str]:
        if self._bound_url is not None and (
            self._local_slot_id is not None or self._lease_active
        ):
            return [self._bound_url]
        urls = self._unique_shard_urls()
        if not urls:
            raise RuntimeError("No EnvServer shard URLs available.")
        if self._is_group_pinned() and group_id is not None:
            gid_str = str(group_id)
            try:
                shard_idx = int(gid_str) % len(urls)
            except ValueError:
                shard_idx = zlib.crc32(gid_str.encode("utf-8")) % len(urls)
            return [urls[shard_idx]]
        start = self._rr_counter % len(urls)
        self._rr_counter += 1
        return urls[start:] + urls[:start]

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
        batch_size: int | None = None,
        group_id: str | int | None = None,
        is_start: bool | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        """Reset this client's bound slot (acquiring a slot on first reset).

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

        effective_is_start = (
            is_start if is_start is not None else self._pending_is_start
        )
        self._pending_is_start = None
        payload: dict[str, Any] = {"lease_id": self._lease_id}
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        if seed is not None:
            payload["seed"] = seed
        if effective_options is not None:
            payload["options"] = effective_options
        if env_ids is not None:
            payload["env_ids"] = env_ids
        if batch_size is not None:
            payload["batch_size"] = int(batch_size)
        if effective_group_id is not None:
            payload["group_id"] = effective_group_id
        if effective_is_start is not None:
            payload["is_start"] = bool(effective_is_start)
        if kwargs:
            payload["kwargs"] = kwargs

        candidates = self._candidate_reset_urls(group_id=effective_group_id)
        last_409: RPCError | None = None
        reply: dict[str, Any] | None = None
        chosen_url = candidates[0]
        try:
            for idx, target_url in enumerate(candidates):
                http = self._get_http_client(target_url)
                # Keep the pending lease alive during slow resets (e.g. cold
                # simulator boot or queued cohort acquisition) while still
                # allowing the server to reap crashed/silent clients.
                self._pending_reset_url = target_url
                self._maybe_leased_url = target_url
                self._ensure_heartbeat_running()
                try:
                    reply = await http.post(
                        "/reset", payload, timeout_s=self._timeout_s
                    )
                    chosen_url = target_url
                    break
                except RPCError as exc:
                    if exc.status in (400, 404, 409):
                        self._maybe_leased_url = None
                    if exc.status == STOPPED_HTTP_STATUS:
                        raise KeyboardInterrupt(str(exc)) from None
                    if exc.status == 409 and idx + 1 < len(candidates):
                        last_409 = exc
                        continue
                    raise
        finally:
            self._pending_reset_url = None
        if reply is None:
            assert last_409 is not None
            raise last_409

        self._bound_url = chosen_url
        self._maybe_leased_url = None
        self._lease_active = True
        slot_ids = reply.get("slot_ids")
        if isinstance(slot_ids, list) and len(slot_ids) == 1:
            self._assigned_slot_id = int(slot_ids[0])
        elif isinstance(slot_ids, list) and len(slot_ids) > 1:
            self._assigned_slot_id = None
        elif "slot_id" in reply:
            self._assigned_slot_id = int(reply["slot_id"])
        if isinstance(reply.get("endpoints"), Mapping):
            self._endpoints = dict(reply["endpoints"])
        if isinstance(reply.get("methods"), list):
            self._methods = frozenset(reply["methods"])
        if isinstance(reply.get("meta"), Mapping):
            self._meta.update(reply["meta"])
        self._ensure_heartbeat_running()
        return reply["obs"], reply["info"]

    async def step(self, action: Any) -> Any:
        """Step the bound environment with ``action``."""
        await self.connect()
        payload: dict[str, Any] = {
            "lease_id": self._lease_id,
            "action": action,
        }
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        try:
            reply = await self._require_target_http().post(
                "/step", payload, timeout_s=self._timeout_s
            )
        except RPCError as exc:
            if exc.status == STOPPED_HTTP_STATUS:
                raise KeyboardInterrupt(str(exc)) from None
            raise
        self._lease_active = True
        self._ensure_heartbeat_running()
        return reply["result"]

    async def chunk_step(self, actions: Any) -> Any:
        """Step an action chunk on the bound environment."""
        await self.connect()
        payload: dict[str, Any] = {
            "lease_id": self._lease_id,
            "actions": actions,
        }
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        try:
            reply = await self._require_target_http().post(
                "/chunk_step", payload, timeout_s=self._timeout_s
            )
        except RPCError as exc:
            if exc.status == STOPPED_HTTP_STATUS:
                raise KeyboardInterrupt(str(exc)) from None
            raise
        self._lease_active = True
        self._ensure_heartbeat_running()
        return reply["result"]

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        """Execute a command inside the bound sandbox."""
        await self.connect()
        payload: dict[str, Any] = {
            "lease_id": self._lease_id,
            "command": command,
            "timeout_s": float(timeout_s),
        }
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        if cwd is not None:
            payload["cwd"] = cwd
        if env is not None:
            payload["env"] = dict(env)
        reply = await self._require_target_http().post(
            "/exec", payload, timeout_s=max(self._timeout_s, timeout_s + 10.0)
        )
        return ExecResult.from_dict(reply)

    async def put_file(self, path: str, content: bytes | str) -> None:
        """Write ``content`` to ``path`` relative to the bound sandbox workspace."""
        await self.connect()
        raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        payload: dict[str, Any] = {
            "lease_id": self._lease_id,
            "path": path,
            "content": raw,
        }
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        await self._require_target_http().post(
            "/put_file", payload, timeout_s=self._timeout_s
        )

    async def get_file(self, path: str) -> bytes:
        """Read bytes from ``path`` relative to the bound sandbox workspace."""
        await self.connect()
        payload: dict[str, Any] = {
            "lease_id": self._lease_id,
            "path": path,
        }
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        reply = await self._require_target_http().post(
            "/get_file", payload, timeout_s=self._timeout_s
        )
        data = reply["content"]
        return data.encode("utf-8") if isinstance(data, str) else bytes(data)

    async def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        """Evaluate the bound environment and return a structured :class:`EvalResult`."""
        await self.connect()
        payload: dict[str, Any] = {"lease_id": self._lease_id}
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        if sample is not None:
            payload["sample"] = sample
        try:
            reply = await self._require_target_http().post(
                "/evaluate", payload, timeout_s=self._timeout_s
            )
        except RPCError as exc:
            if exc.status == STOPPED_HTTP_STATUS:
                raise KeyboardInterrupt(str(exc)) from None
            raise
        return EvalResult.from_dict(reply)

    async def fork(self, n: int) -> list[EnvClient[EnvT]]:
        """Fork the current episode state/workspace into ``n`` independent clients."""
        await self.connect()
        payload: dict[str, Any] = {
            "lease_id": self._lease_id,
            "n": int(n),
        }
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        reply = await self._require_target_http().post(
            "/fork", payload, timeout_s=self._timeout_s
        )
        fallback_url = (self._bound_url or self.url).rstrip("/")
        branches: list[EnvClient[EnvT]] = []
        for item in reply["branches"]:
            branch: EnvClient[EnvT] = EnvClient._from_bound_slot(
                shard_url=str(item.get("url") or fallback_url).rstrip("/"),
                local_slot_id=int(item["slot_id"]),
                lease_id=str(item["lease_id"]),
                parent=self,
                slot_table=self._slot_table,
                lease_active=True,
                endpoints=dict(item.get("endpoints") or {}),
            )
            branch._ensure_heartbeat_running()
            self._root_client._child_views.add(branch)
            branches.append(branch)
        return branches

    async def _set_phase(self, phase: EnvPhase) -> None:
        await self.connect()
        payload: dict[str, Any] = {"phase": phase.value}
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
            payload["lease_id"] = self._lease_id
            await self._require_target_http().post(
                "/phase", payload, timeout_s=self._timeout_s
            )
            return
        if self._lease_active and self._bound_url is not None:
            payload["lease_id"] = self._lease_id
            await self._get_http_client(self._bound_url).post(
                "/phase", payload, timeout_s=self._timeout_s
            )
            return
        for url in self._unique_shard_urls():
            await self._get_http_client(url).post(
                "/phase", payload, timeout_s=self._timeout_s
            )

    async def pause(self) -> None:
        """Signal ``actor_update`` phase to offload GPUs or pause sandboxes."""
        await self._set_phase(EnvPhase.ACTOR_UPDATE)

    async def resume(self) -> None:
        """Signal ``rollout`` phase to onload GPUs or resume sandboxes."""
        await self._set_phase(EnvPhase.ROLLOUT)

    async def prefetch(
        self,
        tasks: Sequence[dict[str, Any]] | None = None,
        *,
        count: int | None = None,
    ) -> dict[str, Any]:
        """Warm standby sandbox slots ahead of the next rollout phase."""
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
        await self.connect()
        gid = str(group_id)
        cancelled = 0
        for url in self._unique_shard_urls():
            reply = await self._get_http_client(url).post(
                "/cancel_group", {"group_id": gid}, timeout_s=self._timeout_s
            )
            cancelled += int(reply.get("cancelled", 0))
        return cancelled

    async def _invoke_rpc(
        self, method_name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        await self.connect()
        payload: dict[str, Any] = {
            "lease_id": self._lease_id,
            "method": method_name,
            "args": list(args),
            "kwargs": kwargs,
        }
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        try:
            reply = await self._require_target_http().post(
                "/rpc", payload, timeout_s=self._timeout_s
            )
        except RPCError as exc:
            if exc.status == STOPPED_HTTP_STATUS:
                raise KeyboardInterrupt(str(exc)) from None
            raise
        self._lease_active = True
        self._ensure_heartbeat_running()
        return reply["result"]

    async def stop(self) -> int:
        """Send an out-of-band cooperative ``request_stop()`` signal without blocking on data locks."""
        import aiohttp

        target_url = self._bound_url or (
            self._seed_urls[0] if self._seed_urls else None
        )
        if target_url is None:
            return 0
        payload: dict[str, Any] = {"lease_id": self._lease_id}
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        timeout = aiohttp.ClientTimeout(total=min(10.0, self._timeout_s))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(f"{target_url}/stop", json=payload) as resp:
                data = await resp.json()
                if resp.status >= 400:
                    raise RPCError(
                        resp.status,
                        str(data.get("error") or data),
                    )
                return int(data.get("stopped", 0))

    async def close_slot(self) -> None:
        """Close the remote slot's hosted environment and propagate any close error."""
        if self._closed:
            return
        self._closed = True
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._heartbeat_task
            self._heartbeat_task = None
        payload: dict[str, Any] = {"lease_id": self._lease_id}
        if self._local_slot_id is not None:
            payload["slot_id"] = self._local_slot_id
        try:
            await self._require_target_http().post(
                "/close_slot", payload, timeout_s=self._timeout_s
            )
        finally:
            self._lease_active = False
            self._assigned_slot_id = None
            if self._root_owner:
                for child in list(self._child_views):
                    with contextlib.suppress(Exception):
                        await child.close()
                self._child_views.clear()
                await self._cleanup_owned_resources()
            else:
                self._root_client._child_views.discard(self)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in RESERVED_CLIENT_NAMES:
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
        url = self._bound_url if self._lease_active else self._maybe_leased_url
        if url is None:
            return 0
        http = self._shared_clients.get(url)
        if http is None:
            self._lease_active = False
            self._maybe_leased_url = None
            if self._requested_slot_id is None:
                self._assigned_slot_id = None
                self._bound_url = None
            return 0
        try:
            reply = await http.post(
                "/release",
                {"lease_id": self._lease_id},
                timeout_s=min(15.0, self._timeout_s),
            )
            return int(reply.get("released", 0))
        finally:
            self._lease_active = False
            self._maybe_leased_url = None
            if self._requested_slot_id is None:
                self._assigned_slot_id = None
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

    async def close(self) -> None:
        """Idempotently release this client's lease and clean up owned resources."""
        if self._closed:
            return
        self._closed = True

        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._heartbeat_task
            self._heartbeat_task = None

        if self._root_owner:
            for child in list(self._child_views):
                with contextlib.suppress(Exception):
                    await child.close()
            self._child_views.clear()
        else:
            self._root_client._child_views.discard(self)

        if self._lease_active or self._maybe_leased_url is not None:
            try:
                await self.release()
            except Exception:
                self._lease_active = False
                self._maybe_leased_url = None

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
    ``close_slot()`` / ``close()`` calls still run cleanly.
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
    def slot_id(self) -> int | None:
        return self._client.slot_id

    @property
    def slots(self) -> tuple[dict[str, Any], ...]:
        return self._client.slots

    @property
    def url(self) -> str:
        return self._client.url

    @property
    def endpoints(self) -> dict[str, str]:
        return self._client.endpoints

    @property
    def methods(self) -> frozenset[str]:
        return self._client.methods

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
    def is_start(self) -> bool:
        return self._client.is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._client.is_start = bool(value)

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

    def slot(self, index: int) -> SyncEnvClient[EnvT]:
        """Return a synchronous view bound to global slot ``index``."""
        return SyncEnvClient._wrap_child(self._client.slot(index), self._runner)

    def health(self) -> dict[str, Any]:
        return self._runner.run(self._client.health())

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        env_ids: Any = None,
        batch_size: int | None = None,
        group_id: str | None = None,
        is_start: bool | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        return self._runner.run(
            self._client.reset(
                seed=seed,
                options=options,
                env_ids=env_ids,
                batch_size=batch_size,
                group_id=group_id,
                is_start=is_start,
                **kwargs,
            )
        )

    def step(self, action: Any) -> Any:
        return self._runner.run(self._client.step(action))

    def chunk_step(self, actions: Any) -> Any:
        return self._runner.run(self._client.chunk_step(actions))

    def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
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

    def cancel_group(self, group_id: str) -> int:
        return self._runner.run(self._client.cancel_group(group_id))

    def release(self) -> int:
        return self._runner.run(self._client.release())

    def stop(self) -> int:
        """Send an out-of-band cooperative ``request_stop()`` signal."""
        return self._runner.run(self._client.stop())

    def close_slot(self) -> None:
        """Close the remote slot's hosted environment and propagate any close error."""
        if self._closed:
            return
        self._closed = True
        try:
            self._runner.run(self._client.close_slot())
        finally:
            if self._owns_runner:
                self._runner.close()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in RESERVED_CLIENT_NAMES:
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

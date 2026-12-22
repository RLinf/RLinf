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

"""Ray cluster shard worker for multi-node :class:`EnvServer` deployments.

Lazily imported only when ``EnvServer(..., cluster=cluster)`` is requested so
single-node and standalone pure-Python usage never imports ``ray`` or ``torch``.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from rlinf.scheduler import NodePlacementStrategy, Worker
from rlinf.scheduler.connection.http import HTTPClient, HTTPServer
from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

from ..manifest import EnvManifest
from ..sandbox import SandboxRegistry
from ..wrappers.spec import WrapperSpec


class EnvServerShardWorker(Worker):
    """Lightweight Ray worker hosting one :class:`EnvServer` shard per node/rank."""

    def __init__(self, shard_spec: dict[str, Any]) -> None:
        super().__init__()
        self._shard_spec = dict(shard_spec)
        self._server: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    def start_shard(self) -> dict[str, Any]:
        """Start the local :class:`EnvServer` shard and return its hosted env descriptors."""
        from ..env import ShardConfig
        from .inspector import _EnvInspector
        from .server import EnvServer

        spec = dict(self._shard_spec)
        manifest = EnvManifest.from_dict(spec["manifest"])
        raw_num_envs = spec["num_envs"]
        shard_num_envs: int | list[int] = (
            [int(n) for n in raw_num_envs]
            if isinstance(raw_num_envs, list)
            else int(raw_num_envs)
        )
        envs_per_shard = len(
            EnvServer.normalize_env_sizes(manifest.batched, shard_num_envs)
        )
        total_shards = self._world_size
        base_seed_offset = int(spec["seed_offset"]) + self._rank * envs_per_shard
        total_procs = total_shards * envs_per_shard
        sandbox_cfg = spec.get("sandbox")
        sb = (
            SandboxRegistry.from_config(sandbox_cfg)
            if isinstance(sandbox_cfg, Mapping)
            else None
        )
        raw_env_cfg = spec.get("env_cfg")
        env_cfg = (
            _EnvInspector.to_cfg_obj(raw_env_cfg) if raw_env_cfg is not None else None
        )
        shard_device = (
            spec["device"]
            if spec.get("device") is not None
            else (self._resolve_http_local_device() if self.has_accelerator else None)
        )
        raw_wrappers = spec.get("wrappers")
        wrappers = [
            WrapperSpec.from_dict(item)
            for item in (raw_wrappers if isinstance(raw_wrappers, Sequence) else ())
        ]
        raw_ttl = spec.get("lease_ttl_s")
        lease_ttl_s = float(raw_ttl) if raw_ttl is not None else None
        server = EnvServer.from_manifest(
            manifest,
            num_envs=shard_num_envs,
            host="0.0.0.0",
            port=0,
            python=spec.get("python"),
            sandbox=sb,
            dir=spec["dir"],
            warm_size=int(spec["warm_size"]),
            env_cfg=env_cfg,
            compression=spec["compression"],
            device=shard_device,
            lease_ttl_s=lease_ttl_s,
            shard=ShardConfig(
                seed_offset=base_seed_offset,
                total_num_processes=total_procs,
                worker_info=self.worker_info,
                rank=self._rank,
            ),
            wrappers=wrappers,
        )
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(
            target=_run_loop,
            name=f"rlinf-env-shard-{self._rank}",
            daemon=True,
        )
        thread.start()
        ready.wait()
        start_fut = asyncio.run_coroutine_threadsafe(server.start(), loop)
        try:
            start_fut.result()
        except BaseException:
            start_fut.cancel()
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(server.close(), loop).result(
                    timeout=15.0
                )
            with contextlib.suppress(Exception):
                loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=3.0)
            if not thread.is_alive() and not loop.is_closed():
                with contextlib.suppress(Exception):
                    loop.close()
            raise

        self._server = server
        self._loop = loop
        self._thread = thread

        node_ip = SocketStreamIO.resolve_local_ip(self._worker_info.node_ip)
        port = int(server.url.rsplit(":", 1)[1])
        advertised_url = f"http://{node_ip}:{port}"
        return {
            "rank": self._rank,
            "url": advertised_url,
            "methods": sorted(server.allowed_methods),
            "meta": dict(server.meta),
            "warm_count": server.warm_count,
            "envs": [
                {
                    "url": advertised_url,
                    "env_index": desc["env_index"],
                    "global_index": self._rank * envs_per_shard
                    + int(desc["env_index"]),
                    "num_envs": int(desc["num_envs"]),
                    "seed_offset": desc["seed_offset"],
                    "total_num_processes": total_procs,
                }
                for desc in server.env_descriptors()
            ],
        }

    def stop_shard(self) -> None:
        """Close the local :class:`EnvServer` shard and stop its event loop."""
        server = self._server
        loop = self._loop
        thread = self._thread
        self._server = None
        self._loop = None
        self._thread = None
        if server is not None and loop is not None and not loop.is_closed():
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(server.close(), loop).result(
                    timeout=15.0
                )
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.close()


class ClusterShardManager:
    """Lifecycle owner for multi-node Ray :class:`EnvServerShardWorker` groups and head health."""

    def __init__(self) -> None:
        self._workers: Any = None
        self.envs: list[dict[str, Any]] = []
        self.shard_urls: list[str] = []
        self.methods: set[str] = set()
        self.meta: dict[str, Any] = {}
        self.warm_count: int = 0
        self.head_http: HTTPServer | None = None

    async def start(
        self,
        *,
        env_name: str,
        batched: bool,
        wrappers: Sequence[str] = (),
        shard_spec: dict[str, Any],
        cluster: Any,
        placement: Any,
        host: str,
        port: int,
        compression: Any,
    ) -> HTTPServer:
        """Launch Ray shard workers and bind the single-URL head discovery endpoint."""
        resolved_placement = placement or NodePlacementStrategy(
            list(range(cluster.num_nodes))
        )
        group_name = f"env_server_{env_name}_{uuid.uuid4().hex[:8]}"
        workers_cls: Any = EnvServerShardWorker
        workers: Any = workers_cls.create_group(shard_spec).launch(
            cluster=cluster,
            name=group_name,
            placement_strategy=resolved_placement,
        )
        self._workers = workers
        try:
            shard_infos = await asyncio.to_thread(lambda: workers.start_shard().wait())
            shard_infos.sort(key=lambda item: int(item["rank"]))
            all_envs: list[dict[str, Any]] = []
            shard_urls: list[str] = []
            methods_union: set[str] = set()
            merged_meta: dict[str, Any] = {}
            for info in shard_infos:
                all_envs.extend(info["envs"])
                url_str = str(info["url"]).rstrip("/")
                if url_str not in shard_urls:
                    shard_urls.append(url_str)
                methods_union.update(info["methods"])
                if info.get("meta"):
                    merged_meta = dict(info["meta"])
            env_sizes = tuple(int(e.get("num_envs", 1)) for e in all_envs)
            total_num_envs = sum(env_sizes)
            merged_meta["num_envs"] = total_num_envs

            self.envs = all_envs
            self.shard_urls = shard_urls
            self.methods = methods_union
            self.meta = merged_meta
            self.warm_count = sum(
                int(info.get("warm_count", 0)) for info in shard_infos
            )

            head_http = HTTPServer(
                host=host,
                port=port,
                compression=compression,
                device=None,
            )

            async def _head_health() -> dict[str, Any]:
                active_total = 0
                warm_total = 0
                paused_total = 0
                unreachable_shards: list[str] = []

                async def _query(url: str) -> tuple[int, int, int, bool]:
                    try:
                        async with HTTPClient(
                            url, transport="http-json", timeout_s=10.0
                        ) as http:
                            data = await http.get("/health", timeout_s=10.0)
                        if isinstance(data, Mapping) and (
                            not data.get("status") or data.get("status") == "ok"
                        ):
                            return (
                                int(data.get("active_envs", 0)),
                                int(data.get("warm_count", 0)),
                                int(data.get("paused_envs", 0)),
                                True,
                            )
                    except Exception:
                        pass
                    return 0, 0, 0, False

                results = await asyncio.gather(*(_query(u) for u in shard_urls))
                for url, (active_n, warm_n, paused_n, ok) in zip(shard_urls, results):
                    if not ok:
                        unreachable_shards.append(url)
                        continue
                    active_total += active_n
                    warm_total += warm_n
                    paused_total += paused_n

                if not unreachable_shards:
                    status = "ok"
                elif len(unreachable_shards) == len(shard_urls):
                    status = "unhealthy"
                else:
                    status = "degraded"
                payload: dict[str, Any] = {
                    "status": status,
                    "env_name": env_name,
                    "batched": batched,
                    "num_envs": total_num_envs,
                    "env_sizes": list(env_sizes),
                    "capacity": len(all_envs),
                    "active_envs": active_total,
                    "warm_count": warm_total,
                    "paused_envs": paused_total,
                    "envs": list(all_envs),
                    "methods": sorted(methods_union),
                    "wrappers": list(wrappers),
                    "meta": dict(merged_meta),
                    "lease_ttl_s": shard_spec.get("lease_ttl_s"),
                }
                if unreachable_shards:
                    payload["unreachable_shards"] = unreachable_shards
                return payload

            head_http.get("/health", _head_health)
            await head_http.start()
            self.head_http = head_http
            return head_http
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Idempotently shut down the head HTTP endpoint and Ray shard workers."""
        if self.head_http is not None:
            http = self.head_http
            self.head_http = None
            with contextlib.suppress(Exception):
                await http.close()
        if self._workers is not None:
            workers = self._workers
            self._workers = None
            with contextlib.suppress(Exception):
                await asyncio.to_thread(lambda: workers.stop_shard().wait())
            with contextlib.suppress(Exception):
                await asyncio.to_thread(workers.shutdown)

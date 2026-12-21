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
from collections.abc import Mapping
from typing import Any

from rlinf.scheduler import Worker
from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

from ..install.manifest import EnvManifest
from ..sandbox import SandboxRegistry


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
            EnvServer.normalize_env_sizes(manifest.mode, shard_num_envs)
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
        raw_wrapper_cfg = spec.get("wrapper_cfg")
        wrapper_cfg = (
            {
                **raw_wrapper_cfg,
                "rank": raw_wrapper_cfg.get("rank", self._rank),
            }
            if isinstance(raw_wrapper_cfg, Mapping)
            else None
        )
        server = EnvServer.from_manifest(
            manifest,
            num_envs=shard_num_envs,
            host="0.0.0.0",
            port=0,
            python=spec.get("python"),
            subprocess=spec.get("subprocess"),
            sandbox=sb,
            dir=spec["dir"],
            warm_size=int(spec["warm_size"]),
            env_cfg=env_cfg,
            compression=spec["compression"],
            device=shard_device,
            lease_ttl_s=float(spec["lease_ttl_s"]),
            shard=ShardConfig(
                seed_offset=base_seed_offset,
                total_num_processes=total_procs,
                worker_info=self.worker_info,
                wrapper_cfg=wrapper_cfg,
            ),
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
        try:
            asyncio.run_coroutine_threadsafe(server.start(), loop).result(timeout=120.0)
        except BaseException:
            with contextlib.suppress(Exception):
                loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2.0)
            if not loop.is_closed():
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

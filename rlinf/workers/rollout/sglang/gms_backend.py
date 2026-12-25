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

"""SRT server with an independent memory service and optional warm standby."""

from __future__ import annotations

import asyncio
import os
import uuid
from importlib.metadata import PackageNotFoundError, version
from typing import NamedTuple

from omegaconf import OmegaConf

from rlinf.hybrid_engines.sglang.common.gms_server import GMSServers
from rlinf.scheduler import Worker
from rlinf.scheduler.manager import WorkerManager
from rlinf.scheduler.standby import StandbySlot
from rlinf.utils.http_client import InferenceHTTPClient

from .backends import SGLangServerBackend
from .process import SGLangServerProcess

_ALL_TAGS = frozenset(("weights", "kv_cache", "cuda_graph"))


class _StandbyServer(NamedTuple):
    uid: str
    process: SGLangServerProcess


class GMSServerBackend(SGLangServerBackend):
    """Fence weight updates and promote a parked SRT server on process loss."""

    def __init__(self, *args, standby: bool, **kwargs):
        """Create a backend that maintains one spare across repeated server failures."""
        super().__init__(*args, **kwargs)
        self._with_standby = standby
        self._services: GMSServers | None = None
        self._standby = StandbySlot[_StandbyServer](
            lambda spare: spare.process.is_child_alive(),
            lambda spare: spare.process.terminate(),
        )
        self._transition = asyncio.Lock()
        self._offloaded: set[str] = set()
        self._ready = self._server_args.get("load_format") != "dummy"
        self._incarnation = uuid.uuid4().hex

    def _check_config(self) -> None:
        if version("sglang") != "0.5.22":
            raise ValueError("RLinf GMS requires sglang==0.5.22")
        try:
            gms_version = version("gpu-memory-service")
        except PackageNotFoundError:
            gms_version = None
        if gms_version != "0.9.0":
            raise ValueError(
                f"Expected gpu-memory-service 0.9.0, found {gms_version!r}. "
                "Install requirements/agentic/sglang_gms.txt"
            )
        if self._rlinf_ctx.weight_reload != "sync" or not self._apply_rlinf_patch:
            raise ValueError("GMS requires RLinf actor weight synchronization")
        args = self._server_args
        if not args["enable_memory_saver"] or args.get("enable_weights_cpu_backup"):
            raise ValueError("GMS requires CUDA graphs and no weights CPU backup")
        if (
            args.get("dp_size", 1) != 1
            or args.get("pp_size", 1) != 1
            or args.get("speculative_algorithm")
        ):
            raise ValueError("GMS supports TP without DP, PP or speculative decoding")
        if self._with_standby and (
            self._expose_to_router
            or OmegaConf.select(
                self._rlinf_ctx.cfg, "session_server.enable", default=False
            )
        ):
            raise ValueError(
                "GMS standby requires direct SRT requests without a router"
            )
        if (self._extra_env or {}).get(
            "DYN_GMS_USE_V1", os.environ.get("DYN_GMS_USE_V1")
        ) == "true":
            raise ValueError("Disable DYN_GMS_USE_V1 when using RLinf GMS")

    def _launch_role(self, role: str, uid: str) -> SGLangServerProcess:
        process = self._create_server(
            {
                "GMS_SOCKET_DIR": self._services.directory,
                "RLINF_GMS_ROLE": role,
                "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "1",
                "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "0",
                "WORKER_UNIQUE_ID": uid,
            }
        )

        process.start(wait_for_health=role == "primary")
        return process

    def _spawn_standby(self) -> _StandbyServer:
        uid = uuid.uuid4().hex
        return _StandbyServer(uid, self._launch_role("standby", uid))

    async def _park_standby(self, spare: _StandbyServer) -> None:
        # A standby owns neither a TP registration nor live GMS pages.
        client = InferenceHTTPClient(spare.process.get_control_url())
        try:
            async with asyncio.timeout(900):
                while not await client.async_health():
                    if not spare.process.is_child_alive():
                        raise RuntimeError("SGLang standby exited during warmup")
                    await asyncio.sleep(0.5)
                await client.async_release_memory_occupation()
        finally:
            await client.aclose()
        self._log_info(f"SGLang standby {spare.uid} ready")

    def _replenish(self) -> None:
        if self._with_standby and self._services is not None:
            self._standby.replenish(self._spawn_standby, self._park_standby)

    async def initialize(self) -> None:
        """Prepare both servers before exposing the initial endpoint."""
        self._check_config()
        args = self._server_args
        start = args.get("base_gpu_id", 0)
        step = args.get("gpu_id_step", 1)
        devices = range(start, start + args["tp_size"] * step, step)
        self._services = GMSServers()
        try:
            await self._services.start(devices)
            self._process = self._launch_role("primary", self._incarnation)
            self._replenish()
            await self._standby.wait()
            await self._initialize_entry_frontend()
        except BaseException:
            await self.async_shutdown()
            raise

    def _unregister_primary(self) -> None:
        manager = WorkerManager.get_proxy()
        parent = self._rlinf_ctx.parent_address
        retired = manager.unregister_workers(
            [
                (parent.get_child_address(rank), self._incarnation, None)
                for rank in range(self._server_args["tp_size"])
            ],
            return_notify_request=True,
        )
        for notification in retired.values():
            if notification:
                Worker.wait_for_cmd_responses(*notification, timeout_s=5.0)

    async def _ensure_active(self) -> None:
        """Called under the transition lock, before serving or changing state."""
        if self.is_server_process_alive():
            self._replenish()
            return
        if self._process is not None:
            await super().async_shutdown()
            self._unregister_primary()
        # A second crash can arrive while the next spare is still booting.
        self._replenish()
        await self._standby.wait()
        spare = self._standby.take()
        if spare is None:
            raise RuntimeError("SGLang server died without a live GMS standby")
        self._incarnation, self._process = spare
        self._log_info(f"Promoting GMS standby {self._incarnation}")
        try:
            await self._initialize_entry_frontend(adopt_weights=self._ready)
            # The standby starts with all three tags paused. Only adopt weights
            # after an acknowledged update. A failed update requires a new sync.
            resident = _ALL_TAGS - self._offloaded
            if resident:
                await super().onload(sorted(resident))
            self._replenish()
        except BaseException:
            self._ready = False
            await self.async_shutdown()
            raise

    async def sync_weights(self, pause_mode: str | None = None) -> dict:
        """Acknowledge the new version only after every TP writer finished."""
        async with self._transition:
            await self._ensure_active()
            self._ready = False
            result = await super().sync_weights(pause_mode)
            self._offloaded.discard("weights")
            self._ready = True
            return result

    async def offload(self, tags: list[str] | None = None) -> None:
        """Invalidate released weights until the next actor synchronization."""
        async with self._transition:
            await self._ensure_active()
            released = set(tags or _ALL_TAGS)
            if "weights" in released:
                self._ready = False
            await super().offload(tags)
            self._offloaded.update(released)

    async def onload(self, tags: list[str] | None = None) -> None:
        """Keep deferred KV and CUDA graph restore separate from weight sync."""
        async with self._transition:
            await self._ensure_active()
            await super().onload(tags)
            self._offloaded.difference_update(tags or _ALL_TAGS)

    async def _generation_client(self) -> InferenceHTTPClient:
        # Concurrent requests, including retries after a lost connection,
        # share one promotion. Never hold the lock while the model generates.
        async with self._transition:
            await self._ensure_active()
            if not self._ready or self._offloaded:
                raise RuntimeError(
                    "Generation requires synchronized weights and resident KV and graphs"
                )
            return self.http_client

    def _close_services(self) -> None:
        self._standby.close()
        if self._services is not None:
            self._services.close()
            self._services = None

    async def async_shutdown(self) -> None:
        """Reap both SGLang process groups before stopping GMS."""
        await self._standby.aclose()
        try:
            await super().async_shutdown()
        finally:
            self._close_services()

    def shutdown(self) -> None:
        try:
            super().shutdown()
        finally:
            self._close_services()

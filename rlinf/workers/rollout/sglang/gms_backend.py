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

"""Independent GMS services and the SRT backend for one rollout rank."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import time
import uuid
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import ray
from omegaconf import OmegaConf

from rlinf.hybrid_engines.sglang.common.gms_server import GMSServers, GMSState
from rlinf.scheduler import Cluster, Worker, WorkerAddress
from rlinf.scheduler.manager import WorkerManager
from rlinf.utils.logging import get_logger

from .backends import SGLangServerBackend
from .process import SGLangServerProcess
from .server_args import build_srt_server_args, resolve_extra_env

if TYPE_CHECKING:
    from ray.actor import ActorHandle

    from rlinf.utils.http_client import InferenceHTTPClient

_ALL_TAGS = frozenset(("weights", "kv_cache", "cuda_graph"))


_GMS_ENV = {
    "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "1",
    "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "0",
}


def _get_service(address: WorkerAddress) -> ActorHandle:
    """Resolve the rank's named service before any SRT process opens its sockets."""
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    name = f"gms-{address.get_name()}"
    try:
        return ray.get_actor(name, namespace=Cluster.NAMESPACE)
    except ValueError:
        # A replacement must never silently substitute random weights.
        restart = Worker.current_worker.restart_info
        if restart is not None and not any(
            call.func_name == "init_worker" for call in restart.pending_calls
        ):
            raise RuntimeError(f"GMS service {name} is no longer available") from None
    manager = ray.get_actor(WorkerManager.MANAGER_NAME, namespace=Cluster.NAMESPACE)
    return (
        ray.remote(GMSServers)
        .options(
            name=name,
            namespace=Cluster.NAMESPACE,
            lifetime="detached",
            get_if_exists=True,
            num_cpus=0,
            max_concurrency=1,
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(), soft=False
            ),
            runtime_env={
                "py_executable": sys.executable,
                "env_vars": {
                    "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"]
                },
            },
        )
        .remote(manager, address)
    )


@dataclass
class _PreparedSRT:
    process: SGLangServerProcess
    schedulers: list[socket.socket]

    def release(self, directory: str, unique_id: str) -> None:
        """Give every parked TP scheduler the new identity and GMS endpoint."""
        message = json.dumps(
            {"GMS_SOCKET_DIR": directory, "WORKER_UNIQUE_ID": unique_id}
        ).encode()
        try:
            for channel in self.schedulers:
                channel.sendall(message)
        finally:
            self.close_channels()

    def close_channels(self) -> None:
        for channel in self.schedulers:
            channel.close()


# This interpreter becomes the Ray worker. Keep the process and connected
# sockets local until on_restart runs with the new worker identity.
_prepared: _PreparedSRT | None = None


def prepare_standby() -> None:
    """Start SRT and return only after every TP rank reaches graph capture."""
    global _prepared

    startup = os.environ.get("RLINF_GMS_STARTUP")
    if not startup:
        return
    from rlinf.scheduler.worker.lock import PortLock

    inputs = json.loads(startup)
    rollout = OmegaConf.create(inputs["rollout"])
    # The HTTP port must stay reserved throughout the potentially long pause.
    ports = PortLock()
    args = build_srt_server_args(
        rollout,
        "sync",
        resume=inputs["resume"],
        will_offload=inputs["will_offload"],
        auto_trust_mm_hashes=False,
        dist_port=ports.acquire_free_port(),
        log_info=get_logger().info,
    )
    extra = resolve_extra_env(rollout.sglang)
    # An abstract socket disappears even if Ray kills the whole standby.
    endpoint = f"rlinf-gms-{uuid.uuid4().hex}"
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind("\0" + endpoint)
        listener.listen(args["tp_size"])
        listener.settimeout(0.2)
        process = SGLangServerProcess(
            args,
            acquire_free_port=ports.acquire_free_port,
            bind_host="127.0.0.1",
            advertise_host="127.0.0.1",
            apply_rlinf_patch=True,
            extra_env={
                **(extra or {}),
                **_GMS_ENV,
                "RLINF_GMS_ROLE": "standby",
                "RLINF_GMS_HANDOFF": endpoint,
            },
        )
        prepared = _PreparedSRT(process, [])
        try:
            process.start(wait_for_health=False)
            deadline = time.monotonic() + 900
            while len(prepared.schedulers) < args["tp_size"]:
                if not process.is_child_alive():
                    raise RuntimeError("SRT exited during GMS standby initialization")
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "GMS standby TP ranks did not reach graph capture"
                    )
                try:
                    channel, _ = listener.accept()
                except TimeoutError:
                    continue
                prepared.schedulers.append(channel)
            _prepared = prepared
        except BaseException:
            prepared.close_channels()
            process.terminate()
            raise


class GMSServerBackend(SGLangServerBackend):
    """Run one SRT process group against the rank's persistent GMS service."""

    def __init__(self, *args, standby: bool, **kwargs):
        super().__init__(*args, **kwargs)
        self._with_standby = standby
        self._transition = asyncio.Lock()
        self._state = GMSState(ready=self._server_args.get("load_format") != "dummy")
        self.restored = False

    @property
    def weight_version(self) -> int:
        """Return the last acknowledged actor version."""
        return self._state.version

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

    async def _record(self, state: GMSState) -> None:
        await self._owner.record.remote(self._generation, state)
        self._state = state

    async def initialize(self) -> None:
        """Adopt committed weights before graph capture and restore offloaded tags."""
        self._check_config()
        args = self._server_args
        start = args.get("base_gpu_id", 0)
        step = args.get("gpu_id_step", 1)
        devices = range(start, start + args["tp_size"] * step, step)
        self._generation: int = Worker.current_worker.generation
        self._owner = _get_service(self._rlinf_ctx.parent_address)
        directory, state = await self._owner.acquire.remote(devices, self._generation)
        self.restored = state is not None
        if state is not None:
            self._state = state

        global _prepared
        prepared, _prepared = _prepared, None
        adopt = self.restored and self._state.ready
        try:
            if prepared is not None and adopt and prepared.process.is_child_alive():
                self._process = prepared.process
                prepared.release(directory, os.environ["WORKER_UNIQUE_ID"])
                self._process.wait_for_health()
            else:
                if prepared is not None:
                    prepared.close_channels()
                    prepared.process.terminate()
                self._process = self._create_server(
                    {
                        **_GMS_ENV,
                        "GMS_SOCKET_DIR": directory,
                        "RLINF_GMS_ROLE": "adopt" if adopt else "primary",
                    }
                )
                self._process.start()
            await self._initialize_entry_frontend(restored=self.restored)
            if self._state.offloaded:
                await super().offload(sorted(self._state.offloaded))
            await self._record(self._state)
        except BaseException:
            await self.async_shutdown()
            raise

    async def sync_weights(
        self, pause_mode: str | None = None, *, version: int | None = None
    ) -> dict:
        """Invalidate before the first write and acknowledge after the TP barrier."""
        async with self._transition:
            await self._record(replace(self._state, ready=False))
            result = await super().sync_weights(pause_mode)
            if isinstance(result, dict) and "version" in result:
                version = int(result["version"])
            await self._record(
                GMSState(
                    ready=True,
                    offloaded=self._state.offloaded - {"weights"},
                    version=self.weight_version if version is None else version,
                )
            )
            return result

    async def offload(self, tags: list[str] | None = None) -> None:
        """Invalidate the checkpoint before releasing weight pages."""
        async with self._transition:
            released = frozenset(tags or _ALL_TAGS)
            if "weights" in released:
                await self._record(replace(self._state, ready=False))
            await super().offload(tags)
            await self._record(
                replace(self._state, offloaded=self._state.offloaded | released)
            )

    async def onload(self, tags: list[str] | None = None) -> None:
        """Preserve the split restore order across a restart."""
        async with self._transition:
            await super().onload(tags)
            await self._record(
                replace(
                    self._state,
                    offloaded=self._state.offloaded.difference(tags or _ALL_TAGS),
                )
            )

    async def _generation_client(self) -> InferenceHTTPClient:
        async with self._transition:
            if not self._state.ready or self._state.offloaded:
                raise RuntimeError(
                    "Generation requires synchronized weights and resident KV and graphs"
                )
            if not self.is_server_process_alive():
                raise RuntimeError("GMS SRT server exited")
            return self.http_client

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


"""Per-scheduler GMS mappings for mutable weights and disposable KV storage."""

from __future__ import annotations

import json
import os
import socket
from bisect import bisect_right
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING

from gpu_memory_service.client.torch.allocator import (
    get_or_create_gms_client_memory_manager,
    get_or_create_scratch_manager,
    gms_use_mem_pool,
)
from gpu_memory_service.common.locks import GrantedLockType, RequestedLockType
from gpu_memory_service.common.utils import get_socket_path
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from torch_memory_saver import TorchMemorySaver, configure_subprocess

from rlinf.scheduler import Worker

if TYPE_CHECKING:
    import torch
    from gpu_memory_service.client.memory_manager import GMSClientMemoryManager
    from sglang.srt.model_executor.model_runner import ModelRunner


class GMSMemorySaver(TorchMemorySaverAdapter):
    """Share one pair of GMS sessions across all adapters in a scheduler."""

    def __init__(self) -> None:
        # Megatron can change the global saver to torch mode on import.
        # Keep graph capture on the allocator preloaded by the SRT parent.
        self.tms = TorchMemorySaver()
        self.tms.hook_mode = "preload"
        self.pools: dict[str, GMSClientMemoryManager] = {}
        self.standby = os.environ["RLINF_GMS_ROLE"] == "standby"
        self.adopt = self.standby or os.environ["RLINF_GMS_ROLE"] == "adopt"
        self.parameters: dict[str, int] = {}

    def region(
        self, tag: str, enable_cpu_backup: bool = False
    ) -> AbstractContextManager:
        """Enter a GMS allocation region after SGLang has selected the TP device."""
        if tag not in ("weights", "kv_cache"):
            return self.tms.region(tag, enable_cpu_backup)
        if enable_cpu_backup:
            raise ValueError("GMS weights require actor sync, disable CPU backup")
        device = Worker.torch_platform.current_device()
        if tag not in self.pools:
            if self.standby or (self.adopt and tag == "weights"):
                # Build tensors on private scratch pages. The loader can write
                # freely while GMS keeps the original weights intact.
                self.pools[tag] = get_or_create_scratch_manager(
                    get_socket_path(device, tag), device, tag=tag
                )
            else:
                self.pools[tag] = get_or_create_gms_client_memory_manager(
                    get_socket_path(device, tag),
                    device,
                    RequestedLockType.RW,
                    tag=tag,
                    timeout_ms=10000,
                )
        return gms_use_mem_pool(tag, device)

    def wait_for_activation(self, runner: ModelRunner, *args, **kwargs) -> None:
        """Park a fully initialized TP rank before its first graph capture."""
        if self.parameters:
            return  # A later graph recapture already has resident mappings.
        for pool in self.pools.values():
            pool.unmap_all_vas()
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
            channel.connect("\0" + os.environ["RLINF_GMS_HANDOFF"])
            message = channel.recv(4096)
        if not message:
            raise RuntimeError("GMS standby closed before activation")
        activation = json.loads(message)
        os.environ["GMS_SOCKET_DIR"] = activation["GMS_SOCKET_DIR"]
        os.environ["WORKER_UNIQUE_ID"] = activation["WORKER_UNIQUE_ID"]
        for tag, pool in self.pools.items():
            pool.socket_path = get_socket_path(pool.device, tag)
        self.seal(runner.model)
        kv = self.pools["kv_cache"]
        kv.connect(RequestedLockType.RW, timeout_ms=10000)
        kv.prepare_scratch_for_reallocation()
        kv.reallocate_all_handles("kv_cache")
        kv.remap_all_vas()

    def seal(self, model: torch.nn.Module) -> None:
        """Check the parameter layout and install physical pages before graph capture."""
        weights = self.pools["weights"]
        if self.adopt:
            if not self.standby:
                weights.unmap_all_vas()
            weights.connect(RequestedLockType.RW_DATA_OR_RW, timeout_ms=10000)
            if weights.granted_lock_type != GrantedLockType.RW_DATA:
                raise RuntimeError("GMS lost the committed weight layout")
            weights.prepare_scratch_for_reallocation()
        starts = sorted(weights.mappings)
        # Scratch mappings share a layout slot. Preserve allocation order
        # for ties to match the order used by remap_all_vas.
        slots = sorted(
            weights.mappings, key=lambda va: weights.mappings[va].layout_slot
        )
        order = {va: index for index, va in enumerate(slots)}
        layout = []
        for name, param in model.named_parameters():
            if not param.numel():
                continue
            ptr = param.data_ptr()
            index = bisect_right(starts, ptr) - 1
            if index < 0 or ptr >= starts[index] + weights.mappings[starts[index]].size:
                raise RuntimeError(f"Parameter {name} was allocated outside GMS")
            base = starts[index]
            self.parameters[name] = ptr
            layout.append(
                (
                    name,
                    order[base],
                    ptr - base,
                    param.shape,
                    param.stride(),
                    param.dtype,
                )
            )
        if not layout:
            raise RuntimeError("Expected a nonempty GMS parameter layout")
        # GMS checks allocation sizes. Parameter offsets must also agree
        # before any forward pass reads the imported pages.
        path = Path(get_socket_path(weights.device, "weights")).with_suffix(".layout")
        if self.adopt:
            if path.read_text() != repr(layout):
                raise RuntimeError(
                    "GMS replacement parameter layout differs from primary"
                )
            weights.remap_all_vas()
            return
        path.write_text(repr(layout))
        weights.commit_layout()

    def finish_sync(self, model: torch.nn.Module) -> None:
        """Do not acknowledge a bucket update that replaced a captured tensor."""
        Worker.torch_platform.synchronize()
        if self.parameters != {
            name: p.data_ptr() for name, p in model.named_parameters() if p.numel()
        }:
            raise RuntimeError("Weight sync replaced a GMS parameter allocation")

    def pause(self, tag: str) -> None:
        """Release physical memory and retain addresses used by CUDA graphs."""
        if tag not in self.pools:
            self.tms.pause(tag)
            return
        pool = self.pools[tag]
        pool.unmap_all_vas()
        pool.abort()
        if tag == "weights":
            # Disconnect preserves a sealed layout on crash. Only deliberate
            # offload opens a fresh RW epoch to discard the server's pages.
            pool.connect(RequestedLockType.RW, timeout_ms=10000)
            pool.abort()

    def resume(self, tag: str) -> None:
        """Allocate fresh pages after an explicit offload."""
        if tag not in self.pools:
            self.tms.resume(tag)
            return
        pool = self.pools[tag]
        pool.connect(RequestedLockType.RW, timeout_ms=10000)
        pool.reallocate_all_handles(tag)
        pool.remap_all_vas()
        if tag == "weights":
            pool.commit_layout()

    def configure_subprocess(self) -> AbstractContextManager:
        return configure_subprocess()

    def cuda_graph(self, **kwargs) -> AbstractContextManager:
        return self.tms.cuda_graph(**kwargs)

    def disable(self) -> AbstractContextManager:
        return self.tms.disable()

    @property
    def enabled(self) -> bool:
        return self.tms.enabled


def register_gms() -> None:
    """Install the adapter in this scheduler before SGLang loads its plugins."""
    adapter = GMSMemorySaver()
    HookRegistry.register(
        "sglang.srt.utils.torch_memory_saver_adapter.TorchMemorySaverAdapter.create",
        lambda original, enable: adapter if enable else original(enable=False),
        HookType.AROUND,
    )
    if adapter.standby:
        HookRegistry.register(
            "sglang.srt.model_executor.model_runner.ModelRunner.init_cuda_graphs",
            adapter.wait_for_activation,
            HookType.BEFORE,
        )
    else:
        HookRegistry.register(
            "sglang.srt.model_executor.model_runner.ModelRunner.initialize",
            lambda result, runner: adapter.seal(runner.model),
            HookType.AFTER,
        )

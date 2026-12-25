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

import os
from bisect import bisect_right
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING

from gpu_memory_service.client.torch.allocator import (
    get_or_create_gms_client_memory_manager,
    get_or_create_scratch_manager,
    gms_use_mem_pool,
    is_scratch,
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


class GMSMemorySaver(TorchMemorySaverAdapter):
    """Share one pair of GMS sessions across all adapters in a scheduler."""

    def __init__(self) -> None:
        # Megatron can change the global saver to torch mode on import.
        # Keep graph capture on the allocator preloaded by the SRT parent.
        self.tms = TorchMemorySaver()
        self.tms.hook_mode = "preload"
        self.pools: dict[str, GMSClientMemoryManager] = {}
        self.standby = os.environ["RLINF_GMS_ROLE"] == "standby"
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
            if self.standby and tag == "kv_cache":
                self.pools[tag] = get_or_create_scratch_manager(
                    get_socket_path(device, tag), device, tag=tag
                )
            else:
                # Warming weights must never request RW on the active layout.
                # GMS reconnects by the logical tag after pause/abort.
                socket_tag = "warm_weights" if self.standby else tag
                self.pools[tag] = get_or_create_gms_client_memory_manager(
                    get_socket_path(device, socket_tag),
                    device,
                    RequestedLockType.RW,
                    tag=tag,
                    timeout_ms=10000,
                )
        return gms_use_mem_pool(tag, device)

    def seal(self, model: torch.nn.Module) -> None:
        """Verify parameter offsets before allowing the two engines to share pages."""
        weights = self.pools["weights"]
        starts = sorted(weights.mappings)
        slots = sorted(starts, key=lambda va: weights.mappings[va].layout_slot)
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
        kv = self.pools["kv_cache"]
        if not layout or not (
            kv.scratch_summary()[0] if is_scratch(kv) else kv.mappings
        ):
            raise RuntimeError("Expected nonempty GMS weight and KV pools")
        # The active server defines the layout for every successor. Check
        # tensor offsets as well as GMS allocation sizes before parking.
        path = Path(get_socket_path(weights.device, "weights")).with_suffix(".layout")
        if self.standby:
            if path.read_text() != repr(layout):
                raise RuntimeError("GMS standby parameter layout differs from primary")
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
        if is_scratch(pool):
            return
        pool.abort()
        if tag == "weights" and not self.standby:
            # Disconnect preserves a sealed layout on crash. Only deliberate
            # offload opens a fresh RW epoch to discard the server's pages.
            pool.connect(RequestedLockType.RW, timeout_ms=10000)
            pool.abort()

    def resume(self, tag: str) -> None:
        """Adopt the last complete weight layout or allocate for an actor sync."""
        if tag not in self.pools:
            self.tms.resume(tag)
            return
        pool = self.pools[tag]
        if tag == "weights" and self.standby:
            pool.connect(RequestedLockType.RW_DATA_OR_RW, timeout_ms=10000)
            if pool.granted_lock_type != GrantedLockType.RW_DATA:
                raise RuntimeError(
                    "GMS lost the primary layout, full weight sync required"
                )
            pool.remap_all_vas()
            self.standby = False
            return
        pool.connect(RequestedLockType.RW, timeout_ms=10000)
        if is_scratch(pool):
            pool.prepare_scratch_for_reallocation()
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

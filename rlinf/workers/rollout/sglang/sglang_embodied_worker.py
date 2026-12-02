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

"""Host SGLang Diffusion server instances for embodied rollout.

Owns the GPU server subprocess lifecycle, loopback control client, weight
synchronization trigger, and memory offload/reload. Data-plane observation
handling and adapter HTTP dispatch live in :class:`EmbodiedSessionServerWorker`.
"""

from typing import Optional

from omegaconf import DictConfig, OmegaConf

from rlinf.scheduler import Cluster, Worker
from rlinf.utils.placement import EmbodiedComponentPlacement


class SGLangEmbodiedWorker(Worker):
    """Host one SGLang Diffusion server instance and manage its control plane."""

    def __init__(
        self,
        config: DictConfig,
        config_rollout: Optional[DictConfig] = None,
    ):
        Worker.__init__(self)
        self.cfg = config
        self.cfg_rollout = (
            config_rollout if config_rollout is not None else config.rollout
        )
        self.model_cfg = self.cfg_rollout.model
        self.model_type = str(getattr(self.model_cfg, "model_type", "")).lower()
        self.sglang_server_url: Optional[str] = None
        self._backend = None
        self._placement = EmbodiedComponentPlacement(config, Cluster())
        self.only_eval = bool(
            config.runner.get("only_eval", False)
            or config.runner.get("task_type") == "embodied_eval"
        )
        self.enable_offload = bool(config.rollout.get("enable_offload", False))
        self._is_offloaded = False
        self.version = 0

        if not self.only_eval and config.rollout.get("enable_cuda_graph", False):
            raise ValueError("SGLang embodied training requires CUDA graphs disabled")

    async def init_worker(self) -> None:
        """Validate the serving setup and start the SGLang Diffusion subprocess."""
        adapter_cls = None
        if self.model_type:
            from rlinf.models.embodiment.sglang_adapter import (
                get_sglang_adapter_cls,
            )

            adapter_cls = get_sglang_adapter_cls(self.model_type)
        if adapter_cls is None:
            raise RuntimeError(
                f"no sglang adapter registered for model_type "
                f"'{self.model_type}'; cannot run the embodied sglang path"
            )
        adapter = adapter_cls(self.cfg, self._rank)
        if not self.only_eval:
            adapter.validate_training(self.cfg)

        sglang_cfg = self.cfg_rollout.sglang
        if not sglang_cfg.get("launch_server", True):
            raise ValueError("Worker-owned SGLang requires launch_server=true")
        launch_router = bool(sglang_cfg.get("launch_router", False))
        if launch_router and not getattr(adapter, "supports_router", True):
            raise ValueError(
                f"{type(adapter).__name__} maintains per-server session "
                "state and does not support rollout.sglang.launch_router=true"
            )

        from rlinf.scheduler.hardware import AcceleratorUtil
        from rlinf.workers.rollout.backend import RlinfContext
        from rlinf.workers.rollout.sglang.backends import make_backend

        visible_devices = AcceleratorUtil.get_visible_devices(self._accelerator_type)
        num_gpus = self._placement.rollout_gpus_per_process
        if len(visible_devices) != num_gpus:
            raise ValueError(
                f"SGLang server requires {num_gpus} assigned GPUs, "
                f"got {visible_devices}; group rollout placement per instance"
            )

        server_args = OmegaConf.to_container(sglang_cfg.server, resolve=True)
        server_args["num_gpus"] = num_gpus
        needs_rlinf_patch = bool(
            not self.only_eval
            or self.cfg.runner.get("ckpt_path")
            or self.enable_offload
        )
        expose_to_router = bool(
            launch_router
            or int(self.cfg.cluster.get("num_nodes", 1)) > 1
            or self.cfg.cluster.get("node_groups") is not None
        )
        self._backend = make_backend(
            sglang_cfg.get("backend_type", "server"),
            server_args,
            RlinfContext(
                parent_address=self.worker_address,
                weight_reload=None if self.only_eval else "sync",
                placement=self._placement,
                cfg=self.cfg,
                model_instance_id=self._rank,
            ),
            acquire_free_port=self.acquire_free_port,
            log_info=self.log_info,
            log_error=self.log_error,
            server_type="embodied",
            expose_to_router=expose_to_router,
            apply_rlinf_patch=needs_rlinf_patch,
        )
        await self._backend.initialize()
        self.sglang_server_url = self._backend.server_url
        if self.enable_offload and not self.only_eval:
            await self.offload_model()

    def get_server_url(self) -> str:
        """Return this server instance's advertised HTTP URL."""
        if self.sglang_server_url is None:
            raise RuntimeError("Initialize the SGLang server before requesting its URL")
        return self.sglang_server_url

    async def offload_model(self, tags: Optional[list[str]] = None) -> None:
        """Offload the embodied SGLang server weights to CPU."""
        if self._backend is None or self._is_offloaded:
            return
        await self._backend.offload(tags=tags)
        self._is_offloaded = True

    async def reload_model(self, tags: Optional[list[str]] = None) -> None:
        """Restore offloaded embodied SGLang server weights back to GPU."""
        if self._backend is None or not self._is_offloaded:
            return
        await self._backend.onload(tags=tags)
        self._is_offloaded = False

    @Worker.timer("sync_model_from_actor")
    async def sync_model_from_actor(self) -> int:
        """Trigger direct actor-to-server transfer and return the synced version."""
        if self.only_eval:
            raise RuntimeError("Standalone evaluation has no actor to synchronize")
        if self.enable_offload:
            await self.reload_model()
        result = await self._backend.sync_weights()
        self.version = int(result["version"])
        return self.version

    async def stop(self) -> None:
        """Stop the server subprocess owned by this worker."""
        self.sglang_server_url = None
        if self._backend is not None:
            await self._backend.async_shutdown()
            self._backend = None

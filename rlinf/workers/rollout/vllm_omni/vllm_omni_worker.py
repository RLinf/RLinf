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

"""Control-plane worker for external vLLM-Omni embodied rollout servers."""

from __future__ import annotations

import gc
import json
import os
import uuid
from contextlib import contextmanager
from typing import Any, Optional
from urllib.parse import urlparse

import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer
from rlinf.scheduler import Cluster, ComponentPlacement, Worker
from rlinf.utils.ckpt_convertor.openpi.openpi_to_openpi_pytorch import (
    new_to_old_state_dict,
)
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.rollout.wte_http_client import WteHttpClient


class _VllmOmniWTEWeightTarget(torch.nn.Module):
    """BucketWeightSyncer target streaming actor weights via WTE."""

    def __init__(self, client: WteHttpClient, device_index: int = 0) -> None:
        super().__init__()
        self.client = client
        self.device_index = device_index
        self.loaded_count = 0

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> None:
        del strict, assign
        normalized = {
            (name[len("model.") :] if name.startswith("model.") else name): tensor
            for name, tensor in state_dict.items()
            if not name.startswith(("value_head.", "model.value_head."))
        }
        if not normalized:
            return
        converted = new_to_old_state_dict(normalized)
        self.client.update_weights(converted, device_index=self.device_index)
        self.loaded_count += len(converted)


class VllmOmniWorker(Worker):
    """Control-plane worker owning vLLM-Omni server lifecycle and WTE sync."""

    def __init__(
        self,
        cfg: DictConfig,
        placement: Optional[ComponentPlacement] = None,
    ) -> None:
        Worker.__init__(self)
        self.cfg = cfg
        raw_task_type = str(cfg.runner.get("task_type", "") or "")
        self.only_eval = bool(
            cfg.runner.get("only_eval", False) or raw_task_type == "embodied_eval"
        )
        self.model_cfg = cfg.rollout.model if self.only_eval else cfg.actor.model
        self.actor_group_name = (
            cfg.actor.get("group_name", None)
            if cfg.get("actor", None) is not None
            else None
        )

        if bool(cfg.rollout.get("enable_offload", False)):
            raise NotImplementedError(
                "VllmOmniWorker does not support rollout.enable_offload yet."
            )
        if bool(cfg.runner.get("enable_decoupled_mode", False)):
            raise NotImplementedError(
                "VllmOmniWorker does not support runner.enable_decoupled_mode yet."
            )

        self.placement = (
            placement
            if placement is not None
            else HybridComponentPlacement(cfg, Cluster())
        )
        rollout_world_size = self.placement.get_world_size("rollout")
        self.actor_weight_src_rank = 0
        self._weight_sync_rollout_ranks = list(range(rollout_world_size))
        self._weight_sync_is_sender = self._rank == 0

        self._omni_cfg = cfg.rollout.get("vllm_omni", {}) or {}
        self._server_url = self._resolve_server_url(rollout_world_size)
        self._timeout = float(self._omni_cfg.get("timeout", 120.0))
        ipc_devices = self._omni_cfg.get("ipc_device_indices", None)
        self._ipc_device_index = (
            int(list(ipc_devices)[self._rank % len(ipc_devices)])
            if ipc_devices
            else int(self._omni_cfg.get("ipc_device_index", 0))
        )

        self.version = 0
        self._launcher = None
        self._client: Optional[WteHttpClient] = None
        self._weight_target: Optional[_VllmOmniWTEWeightTarget] = None
        self.weight_syncer = None
        self._sync_weight_comm_options = None
        if not self.only_eval:
            weight_syncer_cfg = OmegaConf.select(cfg, "weight_syncer", default=None)
            if weight_syncer_cfg is None:
                raise ValueError(
                    "weight_syncer config must be provided for VllmOmniWorker training"
                )
            self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)
            self._sync_weight_comm_options = self.weight_syncer.comm_options

    def _resolve_server_url(self, rollout_world_size: int) -> str:
        auto_launch = bool(self._omni_cfg.get("auto_launch", False))
        server_urls = self._omni_cfg.get("server_urls", None)
        if server_urls is not None:
            urls = [str(u).strip().rstrip("/") for u in server_urls if str(u).strip()]
            if len(urls) != rollout_world_size or len(set(urls)) != rollout_world_size:
                raise ValueError(
                    f"Expected {rollout_world_size} distinct non-empty URLs in "
                    f"rollout.vllm_omni.server_urls, got {len(urls)} ({urls!r})."
                )
            return urls[self._rank]
        base_url = (
            str(self._omni_cfg.get("server_url", "http://127.0.0.1:8100"))
            .strip()
            .rstrip("/")
        )
        if rollout_world_size > 1 and not auto_launch:
            raise ValueError(
                "Multiple VllmOmniWorker ranks require "
                "rollout.vllm_omni.server_urls with one distinct URL per rank "
                "when auto_launch=false."
            )
        if auto_launch:
            parsed = urlparse(base_url)
            scheme = parsed.scheme or "http"
            host = parsed.hostname or "127.0.0.1"
            base_port = parsed.port or 8100
            port = base_port + (self._rank if rollout_world_size > 1 else 0)
            return f"{scheme}://{host}:{port}"
        return base_url

    def _launch_managed_server(self, wte_backend: str) -> None:
        from rlinf.workers.rollout.wte_http_launcher import (
            ManagedHttpServerLauncher,
            ManagedServerConfig,
        )

        parsed = urlparse(self._server_url)
        port = parsed.port or (8100 + self._rank)
        host = parsed.hostname or "127.0.0.1"
        omni_bin = str(self._omni_cfg.get("server_bin", "vllm"))
        model_path = str(self._omni_cfg.get("model_path", self.model_cfg.model_path))
        gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", str(self._ipc_device_index))
        gpu_tag = str(gpu_id).replace(",", "_")
        extra_env = {
            "VLLM_OMNI_PI05_COMPILE": (
                "1" if bool(self._omni_cfg.get("compile_policy", False)) else "0"
            ),
            "VLLM_SERVER_DEV_MODE": "0",
        }
        if wte_backend == "ipc":
            extra_env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        cmd = [
            omni_bin,
            "serve",
            model_path,
            "--omni",
            "--host",
            host,
            "--port",
            str(port),
            "--enforce-eager",
            "--disable-log-stats",
        ]
        deploy_cfg = self._omni_cfg.get("deploy_config", None)
        cmd.extend(
            ["--deploy-config", str(deploy_cfg)]
            if deploy_cfg
            else ["--weight-transfer-config", json.dumps({"backend": wte_backend})]
        )
        log_dir = str(self._omni_cfg.get("server_log_dir", "/tmp/rlinf_omni_servers"))
        self._launcher = ManagedHttpServerLauncher(
            ManagedServerConfig(
                command=cmd,
                host=host,
                port=port,
                gpu_ids=gpu_id,
                env=extra_env,
                log_path=f"{log_dir}/omni_rank{self._rank}_gpu{gpu_tag}.log",
                startup_timeout_s=float(self._omni_cfg.get("startup_timeout_s", 300.0)),
            )
        )
        self._launcher.start(wait_ready=True)

    def init_worker(self) -> None:
        """Optionally spawn ``vllm serve --omni``, verify capabilities, and bind WTE."""
        wte_backend = str(self._omni_cfg.get("weight_transfer_backend", "ipc"))
        self._launcher = None
        try:
            if bool(self._omni_cfg.get("auto_launch", False)):
                self._launch_managed_server(wte_backend)

            nccl_lib_path = self._omni_cfg.get("nccl_lib_path", None)
            self._client = WteHttpClient(
                self._server_url,
                timeout=self._timeout,
                wte_backend=wte_backend,
                nccl_lib_path=str(nccl_lib_path) if nccl_lib_path else None,
                device_index=self._ipc_device_index,
            )
            caps = self._client._get("/v1/rl/capabilities")
            ckpt_path = self.cfg.runner.get("ckpt_path", None)
            if not self.only_eval:
                for req_cap in ("train_trace", "weight_reload"):
                    if not caps.get(req_cap):
                        raise RuntimeError(
                            f"vLLM-Omni server at {self._server_url} lacks {req_cap} capability: {caps}"
                        )
            elif ckpt_path and not caps.get("weight_reload"):
                raise RuntimeError(
                    f"vLLM-Omni server at {self._server_url} lacks weight_reload "
                    f"capability required to load runner.ckpt_path={ckpt_path!r}. "
                    "Start vllm serve with --weight-transfer-config or set "
                    "rollout.model.model_path instead."
                )
            ver_str = str(caps.get("weight_version", "0"))
            self.version = int(ver_str) if ver_str.isdigit() else 0
            if not self.only_eval or ckpt_path:
                self._weight_target = _VllmOmniWTEWeightTarget(
                    self._client, device_index=self._ipc_device_index
                )
            if self.only_eval and ckpt_path:
                raw = torch.load(ckpt_path, map_location="cpu")
                if isinstance(raw, dict) and not any(
                    torch.is_tensor(v) for v in raw.values()
                ):
                    for key in ("model", "state_dict"):
                        if isinstance(raw.get(key), dict):
                            raw = raw[key]
                            break
                with self._wte_update(self.version + 1):
                    self._weight_target.load_state_dict(raw, strict=False)
        except BaseException:
            self.stop()
            raise
        self.log_info(
            f"VllmOmniWorker[rank={self._rank}] ready at {self._server_url} "
            f"(version={self.version}, ipc_device={self._ipc_device_index})."
        )

    def get_server_url(self) -> str:
        """Return the HTTP endpoint URL registered with :class:`SessionServerWorker`."""
        return self._server_url

    @contextmanager
    def _wte_update(self, default_version: Any = None):
        if self._client is None or self._weight_target is None:
            raise RuntimeError("init_worker() must be called before weight sync.")
        self._weight_target.loaded_count = 0
        ver_hint = self.version + 1 if default_version is None else default_version
        token = f"rlinf-rank{self._rank}-v{ver_hint}-{uuid.uuid4().hex[:8]}"
        state = {"version": ver_hint}
        self._client.start_weight_update(update_id=token)
        try:
            yield state
            target_ver = state["version"]
            fin = self._client.finish_weight_update(
                update_id=token, weight_version=str(target_ver)
            )
        except Exception:
            self._client._abort_failed_update(token)
            raise
        actual = str(
            fin.get("weight_version", target_ver)
            if isinstance(fin, dict)
            else target_ver
        )
        self.version = int(actual) if actual.isdigit() else int(target_ver)

    @Worker.timer("sync_model_from_actor")
    async def sync_model_from_actor(self) -> int:
        """Receive actor weights via BucketWeightSyncer and push via WTE."""
        if self.only_eval:
            raise RuntimeError("Standalone evaluation has no actor to synchronize")
        if self._client is None or self._weight_target is None:
            raise RuntimeError("init_worker() must be called before weight sync.")
        if not isinstance(self.weight_syncer, BucketWeightSyncer):
            raise NotImplementedError(
                f"Expected BucketWeightSyncer for VllmOmniWorker, got "
                f"{type(self.weight_syncer).__name__ if self.weight_syncer else None}."
            )

        async def recv_func() -> Any:
            return await self.broadcast(
                None,
                groups=[
                    (self.actor_group_name, self.actor_weight_src_rank),
                    (self._group_name, self._weight_sync_rollout_ranks),
                ],
                src=(self.actor_group_name, self.actor_weight_src_rank),
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        async def send_func(data: Any) -> None:
            if not self._weight_sync_is_sender:
                return
            for actor_rank in range(self.placement.get_world_size("actor")):
                await self.send(
                    data,
                    dst_group_name=self.actor_group_name,
                    dst_rank=actor_rank,
                    async_op=True,
                    options=self._sync_weight_comm_options,
                ).async_wait()

        if not self.weight_syncer.receiver_initialized():
            await self.weight_syncer.init_receiver(
                state_dict=None, recv=recv_func, send=send_func
            )

        with self._wte_update() as state:
            state["version"] = await self.weight_syncer.apply(
                self._weight_target, recv_func
            )
        self.log_info(
            f"VllmOmniWorker weight update applied: version={self.version}, "
            f"loaded={self._weight_target.loaded_count}."
        )
        gc.collect()
        if self.torch_platform is not None:
            self.torch_platform.empty_cache()
        return self.version

    def stop(self) -> None:
        """Close the control client and stop any auto-launched server."""
        if self._client is not None:
            try:
                nccl_sender = getattr(self._client, "_nccl_sender", None)
                if nccl_sender is not None and hasattr(nccl_sender, "destroy"):
                    nccl_sender.destroy()
                session = getattr(self._client, "_session", None)
                if session is not None:
                    session.close()
            except Exception as exc:
                self.log_warning(f"Failed to close WteHttpClient: {exc}")
            finally:
                self._client = None
        if self._launcher is not None:
            try:
                self._launcher.stop()
            finally:
                self._launcher = None

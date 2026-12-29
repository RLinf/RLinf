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

"""Manage a vLLM HTTP server and publish its endpoint through RLinf."""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig, OmegaConf

from rlinf.scheduler import Cluster, ErrorPolicy, Worker, WorkerGroup
from rlinf.scheduler.manager import ConnectionManager, WorkerAddress, WorkerManager
from rlinf.utils.logging import get_logger
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.precision import torch_dtype_from_precision
from rlinf.workers.rollout.utils import RankMapper
from rlinf.workers.rollout.vllm.process import VLLMServerProcess


class VLLMServerWorker(Worker):
    """Own one vLLM instance and control generation during weight updates."""

    def __init__(
        self, cfg: DictConfig, placement: ModelParallelComponentPlacement
    ) -> None:
        super().__init__()
        self._placement = placement
        self._cfg = cfg
        self._process: VLLMServerProcess | None = None

    def _build_server_args(self) -> dict:
        rollout = self._cfg.rollout
        cfg = rollout.vllm
        dtype = torch_dtype_from_precision(rollout.model.precision)
        # FSDP scores the full vocabulary at the policy temperature.
        temperature = OmegaConf.select(
            self._cfg, "algorithm.sampling_params.temperature", default=1.0
        )
        args = {
            "model": rollout.model.model_path,
            "trust_remote_code": rollout.model.trust_remote_code,
            "dtype": str(dtype).removeprefix("torch.") if dtype else "auto",
            "tensor_parallel_size": rollout.tensor_parallel_size,
            "pipeline_parallel_size": rollout.get("pipeline_parallel_size", 1),
            "gpu_memory_utilization": rollout.gpu_memory_utilization,
            "enforce_eager": rollout.get("enforce_eager", False),
            "max_model_len": self._cfg.runner.seq_length,
            # Do not inherit sampling transforms from generation_config.json.
            "generation_config": "vllm",
            "logprobs_mode": "raw_logprobs"
            if temperature == 1
            else "processed_logprobs",
            "enable_prompt_tokens_details": True,
            "enable_chunked_prefill": cfg.enable_chunked_prefill,
            # In-place updates retain live KV. Queued turns can start before
            # the session learns the new version, so never share their prefixes.
            "enable_prefix_caching": cfg.enable_prefix_caching
            and rollout.get("pause_mode") != "in_place",
            "attention_backend": cfg.attention_backend,
            "weight_transfer_config": {
                "backend": "nccl" if self._placement.is_disaggregated else "ipc"
            },
        }
        if rollout.get("max_running_requests") is not None:
            args["max_num_seqs"] = rollout.max_running_requests
        for name in (
            "max_num_batched_tokens",
            "kv_cache_memory_bytes",
            "worker_extension_cls",
        ):
            if cfg.get(name) is not None:
                args[name] = cfg[name]
        return args

    def init_worker(self) -> None:
        """Register the endpoint only after the server is ready."""
        if self._process is not None:
            raise RuntimeError("vLLM is already running")
        host = "127.0.0.1"
        args = self._build_server_args()
        if self._placement.is_disaggregated and Cluster().num_nodes > 1:
            # Worker groups register at launch, before model initialization.
            instance = self._placement.rollout_model_instance_id(self._rank)
            senders = RankMapper.get_rollout_instance_to_actor_rank_map(self._placement)
            sender = WorkerAddress(self._cfg.actor.group_name, senders[instance])
            info = WorkerManager.get_proxy().get_worker_info(sender)
            if info is None:
                raise RuntimeError(f"No WTE sender registered for {sender.get_name()}")
            host = self.worker_info.node_ip
            args["rlinf_wte_sender_ip"] = info.node_ip
            args["middleware"] = ["rlinf.workers.rollout.vllm.process.WtePeerWhitelist"]
        self._process = VLLMServerProcess(
            args,
            self.acquire_free_port(),
            host=host,
            engine_keep_alive_s=self._cfg.session_server.engine_keep_alive_s,
        )
        try:
            self._process.start()
            ConnectionManager.get_proxy().register_http_endpoint(
                self.worker_address.get_name(), self.get_server_url()
            )
        except BaseException:
            try:
                self.stop()
            except Exception as exc:
                self.log_warning(f"Failed to stop vLLM after startup failure: {exc}")
            raise

    @property
    def _server(self) -> VLLMServerProcess:
        if self._process is None:
            raise RuntimeError("Call init_worker() before accessing the vLLM server")
        return self._process

    def get_server_url(self) -> str:
        """Return the same endpoint for inference and weight transfer."""
        return self._server.base_url

    def is_healthy(self) -> bool:
        """Check the managed process and its HTTP listener."""
        return self._process is not None and self._process.is_alive()

    def pause_generation(self, mode: str = "retract") -> None:
        """Freeze active requests and discard stale KV unless explicitly retained."""
        if mode not in ("retract", "in_place"):
            raise ValueError(f"Expected retract or in_place, got {mode!r}")
        self._server.control(
            "/pause", mode="keep", clear_cache="true" if mode == "retract" else "false"
        )

    def sync_model_from_actor(self, *, version: int) -> None:
        """WTE pushes directly to the engine. Verify its commit before resuming."""
        loaded = self.get_weight_version()
        if loaded != version:
            raise RuntimeError(
                f"Expected version {version} on {self.get_server_url()}, found {loaded}."
            )

    def get_weight_version(self) -> int:
        """Read the committed version from the serving engine."""
        info = self._server.weight_info()
        version = info.get("weight_version") if isinstance(info, dict) else None
        if type(version) is int or (isinstance(version, str) and version.isdecimal()):
            return int(version)
        raise ValueError(f"Expected an integer vLLM weight_version, got {info!r}")

    def continue_generation(self) -> None:
        """Resume inference after the runner verifies every server's version."""
        self._server.control("/resume")

    def stop(self) -> None:
        """Release the process group, including any partially updated receiver."""
        if self._process is not None:
            process, self._process = self._process, None
            try:
                ConnectionManager.get_proxy().unregister_http_endpoint(
                    self.worker_address.get_name(), expected_url=process.base_url
                )
            finally:
                process.stop()

    def _shutdown(self, unregister: bool = True) -> None:
        try:
            self.stop()
        finally:
            super()._shutdown(unregister=unregister)

    @classmethod
    def validate_runner_placement(
        cls, placement: ModelParallelComponentPlacement
    ) -> None:
        """Allow disaggregated or single-node collocated vLLM placement."""
        assert placement.is_disaggregated or placement.is_collocated, (
            "AsyncAgentRunner: vLLM supports only disaggregated or "
            f"single-node collocated placement, got {placement.placement_mode}."
        )

    @classmethod
    def validate_async_placement(
        cls,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        cluster: Cluster,
    ) -> None:
        """Allow disaggregated NCCL or single-node 1:1 collocated IPC."""
        if placement.is_collocated:
            if (
                cluster.num_nodes != 1
                or placement.rollout_num_model_instances != placement.actor_world_size
            ):
                raise ValueError(
                    "vLLM IPC requires one node and one server per actor rank (TP=PP=1)."
                )
            if OmegaConf.select(cfg, "actor.enable_offload", default=False):
                raise ValueError(
                    "Collocated async vLLM keeps the actor and vLLM resident "
                    "concurrently and requires actor.enable_offload=false."
                )
        elif not placement.is_disaggregated:
            raise ValueError(
                "Async agent training requires the actor and the rollout "
                "to be deployed on separate GPUs (disaggregated placement); "
                "the current placement mode is "
                f"{placement.placement_mode.name}."
            )
        if cfg.rollout.get("pause_mode") == "in_place":
            get_logger().warning(
                "With rollout.pause_mode=in_place, vLLM resumes in-flight requests "
                "after weight sync with KV computed using older weights, even when "
                "prefix caching is disabled. Use rollout.pause_mode=retract to "
                "recompute KV with the updated weights."
            )

    @classmethod
    def pause_before_initial_sync(cls) -> bool:
        """vLLM requires a pause before the initial WTE weight transfer."""
        return True

    @classmethod
    def sync_weights_from_actor(
        cls, actor: Any, rollout_target: Any, version: int
    ) -> None:
        """Push weights directly through WTE, then verify the committed version."""
        # A partially applied update cannot be retried safely. Return failures
        # to the runner so it can stop the managed servers before Ray exits.
        actor.on_error(ErrorPolicy.RAISE).sync_model_to_rollout(version=version).wait()
        rollout_target.on_error(ErrorPolicy.RAISE).sync_model_from_actor(
            version=version
        ).wait()


def connect_session_server(
    session: WorkerGroup, rollout: WorkerGroup, num_instances: int
) -> None:
    """Bind each session server directly to the vLLM instances."""
    urls = rollout.get_server_url().wait()
    if len(urls) != num_instances or not all(urls) or len(set(urls)) != num_instances:
        raise RuntimeError(
            f"Expected one distinct vLLM URL per instance ({num_instances}), received {urls!r}."
        )
    session.set_backend_endpoints(server_urls=urls).wait()

# Copyright 2025 The RLinf Authors.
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

import itertools
import logging
import typing
from collections.abc import Mapping
from typing import Any, Optional, Union
from urllib.parse import urlsplit

from omegaconf.dictconfig import DictConfig
from torch.utils.data import Dataset
from tqdm import tqdm

from rlinf.runners.reasoning_runner import ReasoningRunner
from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.runner_utils import check_progress
from rlinf.workers.agent.agent_loop import AgentLoopWorker
from rlinf.workers.agent.tool_worker import ToolChannelInfo, ToolWorker, ToolWorkerInfo
from rlinf.workers.reward.reward_worker import RewardWorker

if typing.TYPE_CHECKING:
    from rlinf.envs.serving.server import EnvServer
    from rlinf.scheduler.placement.placement import ComponentPlacement
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor
    from rlinf.workers.critic.ma_megatron_critic_worker import MAMegatronCritic
    from rlinf.workers.inference.megatron_inference_worker import MegatronInference
    from rlinf.workers.rollout.session_server.proxy import SessionProxy
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker
    from rlinf.workers.rollout.vllm.vllm_worker import VLLMWorker

logging.getLogger().setLevel(logging.INFO)


class RunnerEnvServer:
    """Owns the runner-managed :class:`EnvServer` lifecycle for one split.

    Supports both homogeneous ``env.<split>`` configs (returning a single
    endpoint string or shard URL tuple) and heterogeneous
    ``env.<split>.envs.<name>`` configs (returning ``{name: endpoint}``,
    allowing managed and external servers with independent per-env
    ``cluster.component_placement.env_<name>`` placement).
    """

    def __init__(
        self,
        cfg: Union[DictConfig, Mapping[str, Any]],
        *,
        split: str = "train",
        placement: Optional["ComponentPlacement"] = None,
    ) -> None:
        self._cfg = cfg
        self._split = split
        self._placement = placement
        self._servers: dict[Optional[str], "EnvServer[Any]"] = {}
        self._endpoint: Optional[
            Union[
                str,
                tuple[str, ...],
                dict[str, Union[str, tuple[str, ...]]],
            ]
        ] = None

    @property
    def endpoint(
        self,
    ) -> Optional[Union[str, tuple[str, ...], dict[str, Union[str, tuple[str, ...]]]]]:
        """Advertised HTTP endpoint(s) after :meth:`start`, or ``None``."""
        if isinstance(self._endpoint, dict):
            return dict(self._endpoint)
        return self._endpoint

    @property
    def endpoints(self) -> dict[str, Union[str, tuple[str, ...]]]:
        """Named ``{env_name: endpoint}`` mapping for heterogeneous splits, or ``{}``."""
        return dict(self._endpoint) if isinstance(self._endpoint, dict) else {}

    @property
    def server(self) -> Optional["EnvServer[Any]"]:
        """Sole managed :class:`EnvServer` for a homogeneous split, if any."""
        return self._servers.get(None)

    @property
    def servers(self) -> dict[str, "EnvServer[Any]"]:
        """Managed :class:`EnvServer` instances keyed by env name for heterogeneous splits."""
        return {name: srv for name, srv in self._servers.items() if name is not None}

    @staticmethod
    def _normalize_endpoint(raw: Any) -> Union[str, tuple[str, ...]]:
        if isinstance(raw, str):
            return raw
        from rlinf.envs.manifest import to_plain_data

        plain = to_plain_data(raw)
        if isinstance(plain, list):
            return tuple(str(u) for u in plain)
        return str(plain)

    def _start_one(
        self,
        *,
        env_name: Optional[str],
        item_cfg: Optional[Mapping[str, Any]],
        fallback_endpoint: Any = None,
    ) -> Optional[Union[str, tuple[str, ...]]]:
        """Resolve an external endpoint or start one managed :class:`EnvServer`."""
        raw_ext = (
            item_cfg.get("endpoint", None) if isinstance(item_cfg, Mapping) else None
        )
        if raw_ext is None:
            raw_ext = fallback_endpoint
        if raw_ext is not None:
            return self._normalize_endpoint(raw_ext)

        if not isinstance(item_cfg, Mapping) or not item_cfg.get("env_type", None):
            return None

        # Phase 1: resolve optional Ray cluster placement (env_<name> -> env fallback).
        cluster = None
        env_placement = None
        if self._placement is not None:
            placement_key: Optional[str] = None
            if env_name is not None and f"env_{env_name}" in self._placement.components:
                placement_key = f"env_{env_name}"
            elif "env" in self._placement.components:
                placement_key = "env"
            if placement_key is not None:
                from rlinf.scheduler.cluster import Cluster

                cluster = Cluster()
                env_placement = self._placement.get_strategy(placement_key)

        cluster_cfg = self._cfg.get("cluster", None)
        num_nodes = (
            int(cluster_cfg.get("num_nodes", 1) or 1)
            if isinstance(cluster_cfg, Mapping)
            else 1
        )
        config_path = (
            f"env.{self._split}.envs.{env_name}"
            if env_name is not None
            else f"env.{self._split}"
        )
        if cluster is None and num_nodes > 1:
            placement_hint = (
                f"cluster.component_placement.env_{env_name} (or env)"
                if env_name is not None
                else "cluster.component_placement.env"
            )
            raise ValueError(
                f"Multi-node run (cluster.num_nodes={num_nodes}) with managed "
                f"{config_path}.env_type requires {placement_hint} "
                f"or an external {config_path}.endpoint."
            )
        host = "0.0.0.0" if cluster is not None else "127.0.0.1"

        # Phase 2: start the server on a daemon event-loop thread and compute its URL.
        from rlinf.envs.serving.server import EnvServer

        server = EnvServer.from_cfg(
            self._cfg,
            split=self._split,
            env_name=env_name,
            host=host,
            port=0,
            cluster=cluster,
            placement=env_placement,
        )
        thread_name = (
            f"rlinf-agent-envsrv-{self._split}-{env_name}"
            if env_name is not None
            else f"rlinf-agent-envsrv-{self._split}"
        )
        server.start_background(thread_name=thread_name)
        self._servers[env_name] = server
        if cluster is not None:
            from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

            head_ip = SocketStreamIO.resolve_local_ip(cluster.get_node_ip(0))
            host_part = (
                f"[{head_ip}]"
                if ":" in head_ip and not head_ip.startswith("[")
                else head_ip
            )
            parsed = urlsplit(server.url)
            return f"{parsed.scheme}://{host_part}:{parsed.port}"
        return server.url

    def start(
        self,
    ) -> Optional[Union[str, tuple[str, ...], dict[str, Union[str, tuple[str, ...]]]]]:
        """Resolve external endpoint(s) or start background :class:`EnvServer` instance(s)."""
        if self._endpoint is not None:
            return self.endpoint

        env_cfg = self._cfg.get("env", None)
        if not isinstance(env_cfg, Mapping):
            return None
        split_cfg = env_cfg.get(self._split, None)

        # Heterogeneous split: start or attach one endpoint per named entry under envs:.
        if isinstance(split_cfg, Mapping) and split_cfg.get("envs", None) is not None:
            envs_map = split_cfg.get("envs")
            if not isinstance(envs_map, Mapping) or not envs_map:
                raise ValueError(
                    f"Expected non-empty mapping at env.{self._split}.envs, "
                    f"got {envs_map!r}."
                )
            if split_cfg.get("endpoint", None) is not None:
                raise ValueError(
                    f"env.{self._split} lists envs under env.{self._split}.envs; "
                    f"set endpoint on each named env instead of env.{self._split}.endpoint."
                )
            endpoints: dict[str, Union[str, tuple[str, ...]]] = {}
            try:
                for raw_name, item_cfg in envs_map.items():
                    env_name = str(raw_name)
                    if not isinstance(item_cfg, Mapping):
                        raise ValueError(
                            f"Expected mapping at env.{self._split}.envs.{env_name}, "
                            f"got {type(item_cfg).__name__}."
                        )
                    ep = self._start_one(env_name=env_name, item_cfg=item_cfg)
                    if ep is None:
                        raise ValueError(
                            f"env.{self._split}.envs.{env_name} must specify either "
                            "'endpoint' or 'env_type'."
                        )
                    endpoints[env_name] = ep
            except BaseException:
                self.stop()
                raise
            self._endpoint = endpoints
            return dict(endpoints)

        # Homogeneous split: single endpoint or managed server.
        ep = self._start_one(
            env_name=None,
            item_cfg=split_cfg if isinstance(split_cfg, Mapping) else None,
            fallback_endpoint=env_cfg.get("endpoint", None),
        )
        self._endpoint = ep
        return ep

    def stop(self, *, timeout_s: float = 30.0) -> None:
        """Idempotently stop all :class:`EnvServer` instances owned by this controller."""
        servers = list(reversed(self._servers.values()))
        self._servers.clear()
        self._endpoint = None
        first_err: Optional[Exception] = None
        for server in servers:
            try:
                server.stop_background(timeout_s=timeout_s)
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err


class AgentRunner(ReasoningRunner):
    """Runner for agent task RL training."""

    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset],
        rollout: Union["SGLangWorker", "VLLMWorker"],
        inference: Optional["MegatronInference"],
        actor: Union["MegatronActor", "FSDPActor"],
        reward: Optional[RewardWorker],
        agent_loop: AgentLoopWorker,
        tool_workers: dict[ToolWorker, ToolWorkerInfo] = {},
        solid_rollouts: dict[str, Union["SGLangWorker", "VLLMWorker"]] = {},
        critic: Optional["MAMegatronCritic"] = None,
    ):
        super().__init__(
            cfg,
            placement,
            train_dataset,
            val_dataset,
            rollout,
            inference,
            actor,
            reward,
            critic=critic,
        )
        all_tool_calls = list(
            itertools.chain(
                *(worker_info.tool_names for worker_info in tool_workers.values())
            )
        )
        all_tool_worker_group_names = [
            worker.worker_group_name for worker in tool_workers
        ]
        assert len(set(all_tool_worker_group_names)) == len(
            all_tool_worker_group_names
        ), (
            f"AgentRunner: tool workers must be unique. all tool_worker_group_names are {all_tool_worker_group_names}"
        )
        assert len(set(all_tool_calls)) == len(all_tool_calls), (
            f"AgentRunner: tool_calls must be unique. all tool_calls are {all_tool_calls}"
        )
        self.agent_loop = agent_loop
        self.batch_split_num = len(agent_loop._workers)
        self.tool_workers = tool_workers
        self.solid_rollouts = solid_rollouts
        self.generate_input_channel = Channel.create("GenerateInput")
        self.generate_output_channel = Channel.create("GenerateOutput")
        self.solid_generate_input_channels = {}
        for solid_rollout_name in self.solid_rollouts:
            self.solid_generate_input_channels[solid_rollout_name] = Channel.create(
                f"SolidRolloutInput-{solid_rollout_name}"
            )
        # tool worker name to tool channel info.
        self.tool_channel_info_map = {}
        # tool name to tool worker. a tool worker may have multiple tools.
        self.tool_name_map = {}
        for worker, worker_info in self.tool_workers.items():
            self.tool_channel_info_map[worker.worker_group_name] = ToolChannelInfo(
                tool_names=worker_info.tool_names,
                has_session=worker_info.has_session,
                input_channel=Channel.create(f"Tool-{worker.worker_group_name}"),
            )
            for tool_name in worker_info.tool_names:
                self.tool_name_map[tool_name] = worker.worker_group_name

        self.tool_output_channel = Channel.create("ToolOutput")
        self._env_server = RunnerEnvServer(
            self.cfg, split="train", placement=self.component_placement
        )
        if self.recompute_logprobs:
            self.inference_channel = Channel.create("Inference", local=True)

    def init_workers(self) -> None:
        try:
            super().init_workers()
        except BaseException:
            self._env_server.stop()
            raise

    def _stop_rollouts(self):
        """Stop the main and solid rollout engines after training finishes."""
        super()._stop_rollouts()
        for solid_rollout in self.solid_rollouts.values():
            if hasattr(solid_rollout, "stop"):
                solid_rollout.stop().wait()

    def init_rollout_workers(self):
        """init rollout workers, tool workers and agent loop worker."""
        rollout_handles = [self.rollout.init_worker()]
        for solid_rollout in self.solid_rollouts.values():
            rollout_handle = solid_rollout.init_worker()
            rollout_handles.append(rollout_handle)

        for worker in self.tool_workers:
            input_channel = self.tool_channel_info_map[
                worker.worker_group_name
            ].input_channel
            tool_handle = worker.init_worker(input_channel, self.tool_output_channel)
            rollout_handles.append(tool_handle)

        # Must be done before actor init
        if self.cfg.runner.resume_dir is None:
            logging.info("Training from scratch")
            if (
                self.cfg.actor.training_backend == "megatron"
                and self.cfg.actor.megatron.use_hf_ckpt
                and not getattr(self.cfg.actor.megatron, "mbridge", False)
            ):
                from rlinf.utils.ckpt_convertor.megatron_convertor.convert_hf_to_mg import (
                    convert_hf_to_mg,
                )

                convert_hf_to_mg(
                    self.cfg.actor.megatron.ckpt_convertor.hf_model_path,
                    self.cfg.actor.megatron.ckpt_convertor,
                )

        for rollout_handle in rollout_handles:
            rollout_handle.wait()
        if self.use_pre_process_policy:
            self.rollout.offload_engine().wait()

        # A SessionProxy exists only on runners launched with a session server.
        session_proxy = self._start_session_servers()
        env_endpoint = self._env_server.start()
        try:
            self.agent_loop.init_worker(
                self.generate_input_channel,
                self.generate_output_channel,
                self.tool_channel_info_map,
                self.tool_name_map,
                self.tool_output_channel,
                self.solid_generate_input_channels,
                session_proxy=session_proxy,
                env_endpoint=env_endpoint,
            ).wait()
        except BaseException:
            self._env_server.stop()
            raise

    def _start_session_servers(self) -> Optional["SessionProxy"]:
        """Start the session server group, if this runner has one.

        Returns the serializable :class:`SessionProxy` passed to the agent loop,
        or ``None`` when the run uses the generate channel pair instead.
        """
        return None

    def _sync_weights(self):
        super()._sync_weights()
        if self.component_placement.is_collocated:
            onload_handles = []
            for solid_rollout in self.solid_rollouts.values():
                onload_handles.append(solid_rollout.onload_engine())
            for handle in onload_handles:
                handle.wait()

    def _run_training(
        self, rollout_handle: Handle
    ) -> tuple[dict | None, list[dict], dict]:
        """Update the actor and return rollout metrics, update metrics, and durations."""
        handles = {}
        input_channel = self.rollout_channel
        if self.reward is not None:
            handles["reward"] = self.reward.compute_rewards(
                input_channel=input_channel, output_channel=self.reward_channel
            )
            input_channel = self.reward_channel
        if self.recompute_logprobs:
            handles["inference"] = self.inference.run_inference(
                input_channel=input_channel,
                output_channel=self.inference_channel,
                compute_ref_logprobs=self.compute_ref_logprobs,
            )
            input_channel = self.inference_channel
        if not self.component_placement.is_collocated:
            rollout_handle.wait()
        handles["training"] = self.actor.run_training(input_channel=input_channel)
        rollout_metrics, training_metrics = handles["training"].wait()[0]
        durations = {
            key: handle.consume_duration(reduction_type="min")
            if key == "inference"
            else handle.consume_duration()
            for key, handle in handles.items()
        }
        return rollout_metrics, training_metrics, durations

    def run(self):
        epoch_iter = range(self.epoch, self.cfg.runner.max_epochs)
        if len(epoch_iter) <= 0 or self.global_steps >= self.max_steps:
            self._checkpoint_manager.close()
            self._stop_rollouts()
            self._env_server.stop()
            self.metric_logger.finish()
            return

        global_pbar = tqdm(
            initial=self.global_steps,
            total=self.max_steps,
            desc="Global Step",
            ncols=620,
        )

        try:
            self.run_timer.start_time()
            self.rollout.rollout_serverless(
                self.generate_input_channel, self.generate_output_channel
            )
            for solid_rollout_name, solid_rollout in self.solid_rollouts.items():
                solid_rollout.rollout_serverless(
                    self.solid_generate_input_channels[solid_rollout_name],
                    self.generate_output_channel,
                )
            for tool_worker in self.tool_workers:
                tool_worker.start_server()
            for _ in epoch_iter:
                for batch in self.train_dataloader:
                    with self.timer("step"):
                        with self.timer("prepare_data"):
                            self._put_batch(batch, self.batch_split_num)

                        with self.timer("sync_weights"):
                            self._sync_weights()

                        # Rollout
                        rollout_handle: Handle = self.agent_loop.run_agentloop_rollout(
                            input_channel=self.dataloader_channel,
                            output_channel=self.rollout_channel,
                        )

                        if self.component_placement.is_collocated:
                            agent_metrics = rollout_handle.wait()[0]
                            offload_handles = [self.rollout.offload_engine()]
                            for solid_rollout in self.solid_rollouts.values():
                                offload_handles.append(solid_rollout.offload_engine())
                            for handle in offload_handles:
                                handle.wait()

                        (
                            actor_rollout_metrics,
                            actor_training_metrics,
                            training_times,
                        ) = self._run_training(rollout_handle)
                        agent_metrics = rollout_handle.wait()[0]
                        self.global_steps += 1

                        run_time_exceeded = self.run_timer.is_finished()
                        _, save_model, is_train_end = check_progress(
                            self.global_steps,
                            self.max_steps,
                            self.cfg.runner.val_check_interval,
                            self.cfg.runner.save_interval,
                            1.0,
                            run_time_exceeded=run_time_exceeded,
                        )

                        self._maybe_save_checkpoint(save_model)

                    time_metrics = self.timer.consume_durations()
                    time_metrics.update(training_times)
                    time_metrics["rollout"] = rollout_handle.consume_duration()

                    logging_steps = (
                        self.global_steps - 1
                    ) * self.cfg.algorithm.n_minibatches
                    # add prefix to the metrics
                    log_time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}

                    self.metric_logger.log(agent_metrics, logging_steps)
                    self.metric_logger.log(log_time_metrics, logging_steps)
                    if actor_rollout_metrics is not None:
                        rollout_metrics = {
                            f"rollout/{k}": v for k, v in actor_rollout_metrics.items()
                        }
                        self.metric_logger.log(rollout_metrics, logging_steps)
                    for i in range(self.cfg.algorithm.n_minibatches):
                        training_metrics = {
                            f"train/{k}": v
                            for k, v in actor_training_metrics[i].items()
                        }
                        self.metric_logger.log(training_metrics, logging_steps + i)

                    logging_metrics = {f"{k}_time": v for k, v in time_metrics.items()}

                    logging_metrics.update(agent_metrics)
                    if actor_rollout_metrics is not None:
                        logging_metrics.update(actor_rollout_metrics)
                    logging_metrics.update(actor_training_metrics[-1])

                    global_pbar.set_postfix(logging_metrics, refresh=False)
                    global_pbar.update(1)

                    if is_train_end or run_time_exceeded:
                        self._checkpoint_manager.close()
                        self._stop_rollouts()
                        return

            self._checkpoint_manager.close()
            self._stop_rollouts()
        except BaseException:
            self._checkpoint_manager.abort()
            raise
        finally:
            if self._env_server.endpoint is not None:
                try:
                    self.agent_loop.aclose_env_clients().wait()
                except Exception as exc:
                    logging.warning(
                        f"Failed closing agent loop EnvClient pools: {exc!r}"
                    )
            self._env_server.stop()
            for tool_worker in self.tool_workers:
                tool_worker.stop_server()
            global_pbar.close()
            self.metric_logger.finish()

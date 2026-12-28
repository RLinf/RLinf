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
from typing import Any, Optional, Union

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
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor
    from rlinf.workers.critic.ma_megatron_critic_worker import MAMegatronCritic
    from rlinf.workers.inference.megatron_inference_worker import MegatronInference
    from rlinf.workers.rollout.session_server.proxy import SessionProxy
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker
    from rlinf.workers.rollout.vllm.vllm_worker import VLLMWorker

logging.getLogger().setLevel(logging.INFO)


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
        self._managed_env_server: Optional["EnvServer[Any]"] = None
        if self.recompute_logprobs:
            self.inference_channel = Channel.create("Inference", local=True)

    def _stop_managed_env_server(self) -> None:
        """Idempotently stop any runner-managed :class:`EnvServer`."""
        server = self._managed_env_server
        self._managed_env_server = None
        if server is not None:
            server.stop_background(timeout_s=30.0)

    def init_workers(self):
        try:
            super().init_workers()
        except BaseException:
            self._stop_managed_env_server()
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
        from rlinf.envs.serving.server import EnvServer

        env_endpoint, self._managed_env_server = EnvServer.start_for_runner(
            self.cfg, split="train", placement=self.component_placement
        )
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
            self._stop_managed_env_server()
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
            self._stop_managed_env_server()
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
            self._stop_managed_env_server()
            for tool_worker in self.tool_workers:
                tool_worker.stop_server()
            global_pbar.close()
            self.metric_logger.finish()

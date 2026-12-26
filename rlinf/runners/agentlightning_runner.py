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

from __future__ import annotations

import logging
import os
import typing
from typing import Any, Optional

import torch
from omegaconf.dictconfig import DictConfig
from torch.utils.data import Dataset, RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from rlinf.runners.reasoning_runner import ReasoningRunner
from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.runner_utils import check_progress

if typing.TYPE_CHECKING:
    from agentlightning.adapter.triplet import TraceToTripletBase
    from agentlightning.store.base import LightningStore

    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
    from rlinf.workers.agent.agentlightning_rollout_worker import (
        AgentLightningRolloutWorker,
    )
    from rlinf.workers.inference.megatron_inference_worker import MegatronInference
    from rlinf.workers.rollout.sglang.sglang_agent_worker import (
        SGLangAgentWorkerWithHTTPServer,
    )


def _get_lightning_store_endpoint(store: "LightningStore") -> str:
    """Get the HTTP endpoint used by a LightningStore server or client.

    The AgentLightning rollout worker is a Ray actor, so the in-process
    ``LightningStoreServer`` cannot be passed to it: the server holds thread
    locks that Ray cannot serialize. Pass only its HTTP endpoint instead.
    """
    endpoint = getattr(store, "endpoint", None)
    if isinstance(endpoint, str):
        return endpoint

    endpoint = getattr(store, "server_address_root", None)
    if isinstance(endpoint, str):
        return endpoint

    raise TypeError(
        "AgentLightning rollout workers require a LightningStoreServer or "
        "LightningStoreClient with an HTTP endpoint."
    )


class AgentLightningRLinfRunner(ReasoningRunner):
    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        train_dataset: Dataset,
        val_dataset: Dataset,
        rollout: SGLangAgentWorkerWithHTTPServer,
        inference: Optional["MegatronInference"],
        actor: MAMegatronActor,
        store: LightningStore,
        adapter: TraceToTripletBase,
        agentlightning_rollout_worker: "AgentLightningRolloutWorker",
    ):
        super().__init__(
            cfg,
            placement,
            train_dataset,
            val_dataset,
            rollout,
            inference,
            actor,
            reward=None,
        )

        self.store = store
        self.adapter = adapter
        self.agentlightning_rollout_worker = agentlightning_rollout_worker

    def _build_dataloader(self, train_dataset, val_dataset, collate_fn=None):
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if collate_fn is None:

            def agl_collate_fn(data_list: list[dict]) -> dict[str, Any]:
                batch = {}
                keys = list(data_list[0].keys())
                for key in keys:
                    batch[key] = [item[key] for item in data_list]
                return batch

            collate_fn = agl_collate_fn

        if self.cfg.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.cfg.data.get("seed", 1))
            sampler = RandomSampler(
                data_source=self.train_dataset, generator=train_dataloader_generator
            )
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        num_workers = self.cfg.data.num_workers

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.cfg.data.rollout_batch_size
            * self.cfg.algorithm.get("max_num_gen_batches", 1),
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )

    def init_rollout_workers(self):
        rollout_handle = self.rollout.init_worker()

        if self.cfg.runner.resume_dir is None:
            logging.info("[AgentLightningRLinfRunner] Training from scratch")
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

        rollout_handle.wait()

        if self.use_pre_process_policy:
            self.rollout.offload_engine().wait()

        agl_server_addresses = self.rollout.get_server_address().wait()

        self.agentlightning_rollout_worker.init_worker(
            store_endpoint=_get_lightning_store_endpoint(self.store),
            adapter=self.adapter,
            server_addresses=agl_server_addresses,
            group_size=self.cfg.algorithm.group_size,
            model=self.cfg.rollout.model.model_path,
            reward_fillna_value=self.cfg.algorithm.get("reward_fillna_value", 0.0),
            is_eval_mode=False,
        ).wait()

    def _put_batch(self, batch: dict):
        self.dataloader_channel.put(batch, async_op=True)

    def run(self) -> None:
        """Run training and abort pending checkpoints if training fails."""
        if self.global_steps >= self.max_steps:
            self._checkpoint_manager.close()
            self._stop_rollouts()
            self.metric_logger.finish()
            return

        global_pbar = tqdm(
            initial=self.global_steps,
            total=self.max_steps,
            desc="Global Step",
            ncols=620,
        )
        self.run_timer.start_time()
        try:
            for _ in range(self.epoch, self.cfg.runner.max_epochs):
                for batch in self.train_dataloader:
                    with self.timer("step"):
                        with self.timer("sync_weights"):
                            self._sync_weights()

                        with self.timer("prepare_data"):
                            self._put_batch(batch)

                        rollout_handle: Handle = (
                            self.agentlightning_rollout_worker.process_rollout_batch(
                                input_channel=self.dataloader_channel,
                                output_channel=self.rollout_channel,
                            )
                        )

                        if self.component_placement.is_collocated:
                            agent_metrics = rollout_handle.wait()[0]
                            offload_handles = []
                            if self.use_pre_process_policy:
                                offload_handles.append(self.rollout.offload_engine())
                            for handle in offload_handles:
                                handle.wait()

                        if self.recompute_logprobs:
                            infer_handle: Handle = self.inference.run_inference(
                                input_channel=self.rollout_channel,
                                output_channel=self.inference_channel,
                                compute_ref_logprobs=self.compute_ref_logprobs,
                            )
                            inference_channel = self.inference_channel
                        else:
                            infer_handle = None
                            inference_channel = self.rollout_channel

                        if not self.component_placement.is_collocated:
                            agent_metrics = rollout_handle.wait()[0]
                        actor_handle: Handle = self.actor.run_training(
                            input_channel=inference_channel,
                        )

                        metrics = actor_handle.wait()

                        actor_rollout_metrics = metrics[0][0]
                        actor_training_metrics = metrics[0][1]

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
                    time_metrics["training"] = actor_handle.consume_duration()
                    time_metrics["rollout"] = rollout_handle.consume_duration()
                    if infer_handle is not None:
                        time_metrics["inference"] = infer_handle.consume_duration(
                            reduction_type="min"
                        )

                    base_logging_steps = (
                        self.global_steps - 1
                    ) * self.cfg.algorithm.n_minibatches
                    agent_logging_steps = self.global_steps
                    log_time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}
                    rollout_metrics = {
                        f"rollout/{k}": v for k, v in actor_rollout_metrics.items()
                    }

                    self.metric_logger.log(agent_metrics, agent_logging_steps)
                    self.metric_logger.log(log_time_metrics, base_logging_steps)
                    self.metric_logger.log(rollout_metrics, base_logging_steps)
                    for i in range(self.cfg.algorithm.n_minibatches):
                        training_metrics = {
                            f"train/{k}": v
                            for k, v in actor_training_metrics[i].items()
                        }
                        self.metric_logger.log(training_metrics, base_logging_steps + i)

                    logging_metrics = {f"{k}_time": v for k, v in time_metrics.items()}

                    if self.cfg.actor.get("calculate_flops", False):
                        flops_metrics = self._compute_flops_metrics(
                            time_metrics, actor_rollout_metrics
                        )
                        flops_metrics = {
                            f"flops/{k}": v for k, v in flops_metrics.items()
                        }
                        self.metric_logger.log(flops_metrics, base_logging_steps)
                        logging_metrics.update(flops_metrics)

                    logging_metrics.update(agent_metrics)
                    logging_metrics.update(rollout_metrics)
                    logging_metrics.update(actor_rollout_metrics)
                    logging_metrics.update(actor_training_metrics[-1])
                    logging_metrics.update(self._last_stats_metrics)

                    global_pbar.set_postfix(logging_metrics, refresh=False)
                    global_pbar.update(1)

                    if is_train_end or run_time_exceeded:
                        reason = (
                            f"Step limit given by max_steps={self.max_steps}"
                            if is_train_end
                            else f"Time limit given by run_timer={self.run_timer}"
                        )
                        logging.info(f"{reason} reached. Stopping run")
                        self._checkpoint_manager.close()
                        self._stop_rollouts()
                        return

            self._checkpoint_manager.close()
            self._stop_rollouts()
        except BaseException:
            self._checkpoint_manager.abort()
            raise
        finally:
            global_pbar.close()
            self.metric_logger.finish()

    def _stop_rollouts(self) -> None:
        if hasattr(self.rollout, "http_server_stop"):
            self.rollout.http_server_stop().wait()


class AgentLightningEvalRunner:
    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        val_dataset: Dataset,
        rollout: "SGLangAgentWorkerWithHTTPServer",
        actor: "MAMegatronActor",
        store: LightningStore,
        adapter: TraceToTripletBase,
        agentlightning_rollout_worker: "AgentLightningRolloutWorker",
    ):
        if "CUDA_LAUNCH_BLOCKING" not in os.environ:
            os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

        self.cfg = cfg
        self.placement = placement
        self.val_dataset = val_dataset
        self.rollout = rollout
        self.actor = actor
        self.store = store
        self.adapter = adapter
        self.agentlightning_rollout_worker = agentlightning_rollout_worker

        self.dataloader_channel = Channel.create("DataLoader")
        self.rollout_channel = Channel.create("Rollout")
        self._build_dataloader()

    def _build_dataloader(self):
        def agl_collate_fn(data_list: list[dict]) -> dict[str, Any]:
            batch = {}
            keys = list(data_list[0].keys())
            for key in keys:
                batch[key] = [item[key] for item in data_list]
            return batch

        val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.cfg.data.num_workers,
            shuffle=self.cfg.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=agl_collate_fn,
        )

    def init_rollout_workers(self):
        logging.info(
            "[AgentLightningEvalRunner] init_rollout_workers: calling rollout.init_worker()"
        )
        rollout_handle = self.rollout.init_worker()
        rollout_handle.wait()
        logging.info("[AgentLightningEvalRunner] rollout.init_worker finished")

        use_pre_process_policy = getattr(
            self.cfg.cluster, "use_pre_process_policy", False
        )
        if use_pre_process_policy:
            self.rollout.offload_engine().wait()

        agl_server_addresses = self.rollout.get_server_address().wait()

        logging.info(
            "[AgentLightningEvalRunner] initializing AgentLightningRolloutWorker with server_addresses=%s",
            agl_server_addresses,
        )
        self.agentlightning_rollout_worker.init_worker(
            store_endpoint=_get_lightning_store_endpoint(self.store),
            adapter=self.adapter,
            server_addresses=agl_server_addresses,
            group_size=self.cfg.algorithm.group_size,
            model=self.cfg.rollout.model.model_path,
            reward_fillna_value=self.cfg.algorithm.get("reward_fillna_value", 0.0),
            is_eval_mode=True,
        ).wait()
        logging.info(
            "[AgentLightningEvalRunner] AgentLightningRolloutWorker.init_worker finished"
        )

    def init_workers(self):
        self.init_rollout_workers()

    def _put_batch(self, batch: dict):
        self.dataloader_channel.put(batch, async_op=True)

    def _run_eval_loop(self) -> float:
        logging.info(
            "[AgentLightningEvalRunner] _run_eval_loop: fetching first batch from val_dataloader"
        )
        batch = next(iter(self.val_dataloader))
        logging.info(
            "[AgentLightningEvalRunner] _run_eval_loop: got batch with keys=%s size=%d",
            list(batch.keys()) if isinstance(batch, dict) else type(batch),
            len(next(iter(batch.values()))) if isinstance(batch, dict) and batch else 0,
        )

        self._put_batch(batch)
        logging.info(
            "[AgentLightningEvalRunner] _run_eval_loop: submitted batch to dataloader_channel, calling process_eval_batch"
        )

        rollout_handle: Handle = self.agentlightning_rollout_worker.process_eval_batch(
            input_channel=self.dataloader_channel
        )

        logging.info(
            "[AgentLightningEvalRunner] _run_eval_loop: waiting for rollout_handle"
        )
        results = rollout_handle.wait()
        logging.info(
            "[AgentLightningEvalRunner] _run_eval_loop: rollout_handle returned results=%r",
            results,
        )
        avg_reward = results[0] if results and len(results) > 0 else 0.0
        return avg_reward

    def eval(self) -> None:
        if not self.cfg.rollout.validate_weight and not self.cfg.rollout.get(
            "validate_weight_first_sync", False
        ):
            logging.warning(
                "rollout.validate_weight and rollout.validate_weight_first_sync are both false; "
                "set validate_weight_first_sync=true for HF eval."
            )
            self.cfg.rollout.validate_weight_first_sync = True

        self.init_workers()
        avg_reward = self._run_eval_loop()
        logging.info("Evaluation Results:")
        logging.info(f"  Model: HF rollout model ({self.cfg.rollout.model.model_path})")
        logging.info(f"  Batches: {len(self.val_dataloader)}")
        logging.info(f"  Average Reward: {avg_reward:.6f}")

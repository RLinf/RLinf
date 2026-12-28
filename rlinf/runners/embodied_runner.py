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

import logging
import os
import queue
import sys
import threading
import time
from collections import defaultdict
from typing import TYPE_CHECKING, Union

from omegaconf.dictconfig import DictConfig

from rlinf.data.schema.embodied_trajectory import (
    select_trajectory_collector,
    select_trajectory_dispatcher,
)
from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.checkpoint import parse_global_step_from_checkpoint_path
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import compute_evaluate_metrics, print_metrics_table
from rlinf.utils.runner_utils import (
    check_progress,
    cleanup_old_checkpoints,
    validate_rollout_versions,
)
from rlinf.utils.timers import Timer

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rlinf.workers.actor.async_fsdp_sac_policy_worker import (
        AsyncEmbodiedSACFSDPPolicy,
    )
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.actor.fsdp_art_policy_worker import EmbodiedARTFSDPPolicy
    from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy
    from rlinf.workers.actor.fsdp_refl_policy_worker import EmbodiedReFLFSDPPolicy
    from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy
    from rlinf.workers.env.async_env_worker import AsyncEnvWorker
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.reward.reward_worker import EmbodiedRewardWorker
    from rlinf.workers.rollout.hf.async_huggingface_worker import (
        AsyncMultiStepRolloutWorker,
    )
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class EmbodiedRunner:
    def __init__(
        self,
        cfg: DictConfig,
        actor: Union[
            "EmbodiedFSDPActor",
            "EmbodiedARTFSDPPolicy",
            "EmbodiedNFTFSDPPolicy",
            "EmbodiedReFLFSDPPolicy",
            "EmbodiedSACFSDPPolicy",
            "AsyncEmbodiedSACFSDPPolicy",
        ],
        rollout: Union["MultiStepRolloutWorker", "AsyncMultiStepRolloutWorker"],
        env: Union["EnvWorker", "AsyncEnvWorker"],
        reward: Union["EmbodiedRewardWorker"] = None,
        critic=None,
        session_server=None,
        session_router=None,
        *,
        create_channels: bool = True,
        metric_logger=None,
        start_log_thread: bool = True,
        logger=None,
    ):
        self.cfg = cfg
        self.actor = actor
        self.rollout = rollout
        self.session_server = session_server
        self.session_router = session_router
        self._rollout_data_worker = (
            self.session_server if self.session_server is not None else self.rollout
        )
        self._session_rollout_offload = self.session_server is not None and bool(
            self.cfg.rollout.get("enable_offload", False)
        )
        self._session_stopped = False
        self._session_serve_handles: list[Handle] = []
        self._env_stopped = False
        self._log_stopped = False
        self.env = env
        self.critic = critic
        self.reward = reward
        self.weight_sync_interval = self.cfg.runner.weight_sync_interval
        self.overlap_env_bootstrap = bool(
            self.cfg.runner.get("overlap_env_bootstrap", False)
        )

        # Step-gated profiling: ``cluster.profiling.steps`` lists the global step
        profiling_raw = self.cfg.cluster.get("profiling", None)
        profiling_enabled = profiling_raw is not None and bool(
            profiling_raw.get("enabled", True)
        )
        profile_steps_raw = (
            profiling_raw.get("steps", None) if profiling_enabled else None
        )
        self._profile_all_steps = profiling_enabled and profile_steps_raw is None
        self._profile_steps: set[int] | None = (
            {int(s) for s in profile_steps_raw}
            if profile_steps_raw is not None
            else None
        )

        # Data channels
        if not create_channels:
            self.env_channel = None
            self.rollout_channel = None
            self.session_req_channel = None
            self.session_resp_channel = None
            self.actor_channel = None
            self.reward_channel = None
        else:
            if self.session_server is None:
                self.env_channel = Channel.create("Env")
                self.rollout_channel = Channel.create("Rollout")
                self.session_req_channel = None
                self.session_resp_channel = None
            else:
                self.env_channel = (
                    Channel.create("Env") if self.reward is not None else None
                )
                self.rollout_channel = None
                self.session_req_channel = Channel.create("SessionReq")
                self.session_resp_channel = Channel.create("SessionResp")
            # Trajectory assembly runs on the channel worker, so neither the env
            # nor the rollout worker has to hold partial trajectory state.
            self.actor_channel = None
            if self.cfg.env.get("train") is not None:
                self.actor_channel = Channel.create(
                    "Actor",
                    collector=select_trajectory_collector(self.cfg),
                    dispatcher=select_trajectory_dispatcher(self.cfg),
                    cfg=self.cfg,
                    producers=[self._rollout_data_worker],
                    consumers=[self.actor],
                )
            if self.reward is not None:
                self.reward_channel = Channel.create("Reward")
            else:
                self.reward_channel = None

        # this timer checks if we should stop training
        self.run_timer = Timer(None)  # Timer that checks if we should stop training

        self.consumed_samples = 0
        # the step here is GRPO step
        self.global_step = 0
        self.publication_version = 0

        # compute `max_steps`
        self.set_max_steps()

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)

        self.logger = logger if logger is not None else get_logger()
        if metric_logger is not None:
            self.metric_logger = metric_logger
        elif create_channels:
            self.metric_logger = MetricLogger(cfg)
        else:
            self.metric_logger = None
        self.enable_per_worker_metric_log = bool(
            self.cfg.runner.get("per_worker_log", False)
        )

        # Async logging setup
        self.log_queue = queue.Queue()
        self.log_thread: threading.Thread | None = None
        if start_log_thread:
            self.log_thread = threading.Thread(target=self._log_worker, daemon=True)
            self.log_thread.start()
        else:
            self._log_stopped = True

    def _log_worker(self):
        """Background thread for processing log messages."""
        while True:
            task = self.log_queue.get()
            try:
                if task is None:
                    return
                log_func, args = task
                log_func(*args)
            except Exception:
                self.logger.exception("Logging callback failed.")
            finally:
                self.log_queue.task_done()

    def print_metrics_table_async(
        self,
        step: int,
        total_steps: int,
        start_time: float,
        metrics: dict,
        start_step: int = 0,
    ):
        """Async version that puts table printing in queue."""
        self.log_queue.put(
            (
                print_metrics_table,
                (
                    step,
                    total_steps,
                    start_time,
                    metrics,
                    start_step,
                    self.metric_logger.log_path,
                ),
            )
        )

    def init_workers(self):
        # create worker in order to decrease the maximum memory usage
        env_proxy_bound = False
        try:
            rollout_handle = self.rollout.init_worker()
            session_handle = (
                self.session_server.init_worker()
                if self.session_server is not None
                else None
            )
            env_handle = self.env.init_worker()

            if self.reward is not None:
                self.reward.init_worker().wait()

            rollout_handle.wait()
            if session_handle is not None:
                session_handle.wait()
            if self.session_server is not None:
                from rlinf.workers.rollout.sglang.launcher import (
                    start_embodied_session_server,
                )

                def _mark_env_proxy_bound() -> None:
                    nonlocal env_proxy_bound
                    env_proxy_bound = True

                self._session_serve_handles.clear()
                start_embodied_session_server(
                    session_server=self.session_server,
                    rollout_group=self.rollout,
                    env_group=self.env,
                    env_init_handle=env_handle,
                    req_channel=self.session_req_channel,
                    resp_channel=self.session_resp_channel,
                    session_router=self.session_router,
                    actor_channel=self.actor_channel,
                    serve_handles_out=self._session_serve_handles,
                    on_env_proxy_bound=_mark_env_proxy_bound,
                )
            else:
                env_handle.wait()
            self.actor.init_worker().wait()

            resume_dir = self.cfg.runner.get("resume_dir", None)
            if resume_dir is None:
                return

            self.logger.info(
                f"Resuming training from checkpoint directory {resume_dir}."
            )
            self.global_step = parse_global_step_from_checkpoint_path(resume_dir)
            actor_checkpoint_path = os.path.join(resume_dir, "actor")
            assert os.path.exists(actor_checkpoint_path), (
                f"resume_dir {actor_checkpoint_path} does not exist."
            )
            self.actor.load_checkpoint(actor_checkpoint_path).wait()
        except BaseException:
            self._finish_run(close_env_proxy=env_proxy_bound)
            raise

    def update_rollout_weights(self) -> None:
        """Publish actor weights and verify the version confirmed by all rollout workers."""
        # Training and evaluation can publish different weights at the same step.
        # Reserve the version before sending in case only some workers commit.
        self.publication_version += 1
        num_workers = len(self.rollout.worker_info_list)

        rollout_handle: Handle = self.rollout.sync_model_from_actor()
        actor_handle: Handle = self.actor.sync_model_to_rollout(
            publication_version=self.publication_version
        )
        # Surface errors from either side without waiting on a blocked peer.
        if isinstance(actor_handle, Handle) and isinstance(rollout_handle, Handle):
            while not actor_handle.done() and not rollout_handle.done():
                time.sleep(0.05)
        if callable(getattr(rollout_handle, "done", None)) and rollout_handle.done():
            versions = rollout_handle.wait()
            actor_handle.wait()
        else:
            actor_handle.wait()
            versions = rollout_handle.wait()

        validate_rollout_versions(versions, self.publication_version, num_workers)
        if self.session_server is not None:
            # SessionServer does not receive weights directly; forward the
            # confirmed serving versions so it can gate and stamp train rollouts.
            self.session_server.set_loaded_versions(dict(enumerate(versions))).wait()

    def _wait_with_session_server(self, handle: Handle):
        from rlinf.workers.rollout.sglang.launcher import wait_with_session_server

        return wait_with_session_server(handle, self._session_serve_handles)

    def _offload_rollout_after_step(self) -> None:
        if sys.exc_info()[0] is None:
            self.rollout.offload_model().wait()
            return
        try:
            self.rollout.offload_model().wait()
        except BaseException as exc:
            self.logger.warning(f"Rollout offload failed during error unwind: {exc!r}")

    def evaluate(self):
        if self._session_rollout_offload:
            self.rollout.reload_model().wait()
        try:
            env_handle: Handle = self.env.evaluate(
                input_channel=self.env_channel,
                rollout_channel=self.rollout_channel,
            )
            if self.session_server is None:
                rollout_handle: Handle = self.rollout.evaluate(
                    input_channel=self.rollout_channel,
                    output_channel=self.env_channel,
                )
                env_results = env_handle.wait()
                rollout_handle.wait()
            else:
                env_results = self._wait_with_session_server(env_handle)
        finally:
            if self._session_rollout_offload and not self.cfg.runner.get(
                "only_eval", False
            ):
                self._offload_rollout_after_step()
        finalized = (
            self.env.execute_on(0)
            .finalize_eval_results(env_results, step=self.global_step)
            .wait()[0]
        )
        if finalized is not None:
            eval_metrics, out_dir = finalized
            if out_dir is not None:
                self.logger.info(f"Wrote evaluation results to {out_dir}")
            return eval_metrics
        eval_metrics_list = [results for results in env_results if results is not None]
        eval_metrics = compute_evaluate_metrics(eval_metrics_list)
        return eval_metrics

    def _log_ranked_metrics(
        self,
        metrics_list: list[dict] | None,
        step: int,
        prefix: str,
        worker_group_name: str,
        add_prefix: bool = True,
    ):
        if not self.enable_per_worker_metric_log or not metrics_list:
            return
        for rank, metrics in enumerate(metrics_list):
            if not metrics:
                continue
            metrics_to_log = (
                {f"{prefix}/{k}": v for k, v in metrics.items()}
                if add_prefix
                else metrics
            )
            self.metric_logger.log(
                data=metrics_to_log,
                step=step,
                worker_group_name=worker_group_name,
                rank=rank,
            )

    def _aggregate_numeric_metrics(self, metrics_list: list[dict] | None) -> dict:
        if not metrics_list:
            return {}
        merged_metrics = defaultdict(list)
        for metrics in metrics_list:
            if not metrics:
                continue
            for key, value in metrics.items():
                merged_metrics[key].append(value)
        return {
            key: (sum(values) / len(values))
            for key, values in merged_metrics.items()
            if values
        }

    def _process_ranked_numeric_results(
        self, results: list[dict], metric_field: str
    ) -> tuple[dict, list[dict]]:
        metric_list: list[dict] = []
        per_rank_metrics: dict[int, list[dict]] = defaultdict(list)
        for result in results:
            metrics = result.get(metric_field, None)
            if not metrics:
                continue
            metric_list.append(metrics)
            rank = result.get("rank", None)
            if rank is not None:
                per_rank_metrics[int(rank)].append(metrics)

        aggregated_metrics = self._aggregate_numeric_metrics(metric_list)
        ranked_metrics_list: list[dict] = []
        if per_rank_metrics:
            max_rank = max(per_rank_metrics.keys())
            ranked_metrics_list = [{} for _ in range(max_rank + 1)]
            for rank, metrics_list in per_rank_metrics.items():
                ranked_metrics_list[rank] = self._aggregate_numeric_metrics(
                    metrics_list
                )
        return aggregated_metrics, ranked_metrics_list

    def _process_ranked_eval_results(
        self, results: list[dict], metric_field: str
    ) -> tuple[dict, list[dict]]:
        metric_list: list[dict] = []
        per_rank_metrics: dict[int, list[dict]] = defaultdict(list)
        for result in results:
            metrics = result.get(metric_field, None)
            if not metrics:
                continue
            metric_list.append(metrics)
            rank = result.get("rank", None)
            if rank is not None:
                per_rank_metrics[int(rank)].append(metrics)

        aggregated_metrics = (
            compute_evaluate_metrics(metric_list) if metric_list else {}
        )
        ranked_metrics_list: list[dict] = []
        if per_rank_metrics:
            max_rank = max(per_rank_metrics.keys())
            ranked_metrics_list = [{} for _ in range(max_rank + 1)]
            for rank, metrics_list in per_rank_metrics.items():
                ranked_metrics_list[rank] = compute_evaluate_metrics(metrics_list)
        return aggregated_metrics, ranked_metrics_list

    @staticmethod
    def _split_pipeline_actor_results(
        results: list[dict] | None,
    ) -> tuple[list[dict], list[dict]]:
        if not results:
            return [], []
        rollout_metrics = [result.get("rollout_metrics", {}) for result in results]
        training_metrics = [result.get("training_metrics", {}) for result in results]
        return rollout_metrics, training_metrics

    def _maybe_eval_and_checkpoint(self, step: int) -> dict:
        run_val, save_model, _ = check_progress(
            self.global_step,
            self.max_steps,
            self.cfg.runner.val_check_interval,
            self.cfg.runner.save_interval,
            1.0,
            run_time_exceeded=False,
        )

        eval_metrics = {}
        if run_val:
            with self.timer("eval"):
                self.update_rollout_weights()
                eval_metrics = self.evaluate()
                eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}
                self.metric_logger.log(data=eval_metrics, step=step)

        if save_model:
            self._save_checkpoint()

        return eval_metrics

    def _log_step_metrics(
        self,
        step: int,
        start_time: float,
        start_step: int,
        env_handle: Handle,
        rollout_handle: Handle,
        actor_training_handle: Handle,
        reward_handle: Handle | None,
        actor_rollout_metrics: list[dict],
        actor_training_metrics: list[dict],
        eval_metrics: dict,
    ) -> None:
        time_metrics = self.timer.consume_durations()
        time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}
        env_time_metrics, env_time_metrics_per_rank = env_handle.consume_durations(
            return_per_rank=True
        )
        if rollout_handle is not None:
            rollout_time_metrics, rollout_time_metrics_per_rank = (
                rollout_handle.consume_durations(return_per_rank=True)
            )
        else:
            rollout_time_metrics = {}
            rollout_time_metrics_per_rank = None
        actor_time_metrics, actor_time_metrics_per_rank = (
            actor_training_handle.consume_durations(return_per_rank=True)
        )
        time_metrics.update({f"time/env/{k}": v for k, v in env_time_metrics.items()})
        time_metrics.update(
            {f"time/rollout/{k}": v for k, v in rollout_time_metrics.items()}
        )
        time_metrics.update(
            {f"time/actor/{k}": v for k, v in actor_time_metrics.items()}
        )
        if self.reward is not None:
            assert reward_handle is not None
            reward_time_metrics, reward_time_metrics_per_rank = (
                reward_handle.consume_durations(return_per_rank=True)
            )
            time_metrics.update(
                {f"time/reward/{k}": v for k, v in reward_time_metrics.items()}
            )

        env_results = env_handle.wait()
        env_results_list = [results for results in env_results if results is not None]
        env_metrics = compute_evaluate_metrics(env_results_list)
        env_metrics = {f"env/{k}": v for k, v in env_metrics.items()}
        ranked_env_results = [
            {"rank": rank, "env": rank_metrics}
            for rank, rank_metrics in enumerate(env_results)
            if rank_metrics is not None
        ]
        _, env_metrics_per_rank = self._process_ranked_eval_results(
            ranked_env_results, metric_field="env"
        )

        rollout_metrics = {
            f"rollout/{k}": v
            for k, v in self._aggregate_numeric_metrics(actor_rollout_metrics).items()
        }
        if self.session_server is not None:
            session_metrics_list = [
                m for m in self.session_server.get_metrics().wait() if m
            ]
            if session_metrics_list:
                session_metrics = {
                    key: sum(m.get(key, 0) for m in session_metrics_list)
                    for key in session_metrics_list[0]
                }
                forward_count = session_metrics.get("session_server/forward_count", 0)
                if forward_count:
                    session_metrics["session_server/forward_time_avg_s"] = (
                        session_metrics.get("session_server/forward_time_total_s", 0.0)
                        / forward_count
                    )
                rollout_metrics.update(
                    {f"rollout/{k}": v for k, v in session_metrics.items()}
                )
        training_metrics = {
            f"train/{k}": v
            for k, v in self._aggregate_numeric_metrics(actor_training_metrics).items()
        }

        self.metric_logger.log(env_metrics, step)
        self.metric_logger.log(rollout_metrics, step)
        self.metric_logger.log(time_metrics, step)
        self.metric_logger.log(training_metrics, step)
        self._log_ranked_metrics(
            metrics_list=actor_rollout_metrics,
            step=step,
            prefix="rollout",
            worker_group_name=self.actor.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=actor_training_metrics,
            step=step,
            prefix="train",
            worker_group_name=self.actor.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=actor_time_metrics_per_rank,
            step=step,
            prefix="time/actor",
            worker_group_name=self.actor.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=rollout_time_metrics_per_rank,
            step=step,
            prefix="time/rollout",
            worker_group_name=self._rollout_data_worker.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=env_time_metrics_per_rank,
            step=step,
            prefix="time/env",
            worker_group_name=self.env.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=env_metrics_per_rank,
            step=step,
            prefix="env",
            worker_group_name=self.env.worker_group_name,
        )
        if self.reward is not None:
            self._log_ranked_metrics(
                metrics_list=reward_time_metrics_per_rank,
                step=step,
                prefix="time/reward",
                worker_group_name=self.reward.worker_group_name,
            )

        logging_metrics = time_metrics
        logging_metrics.update(eval_metrics)
        logging_metrics.update(env_metrics)
        logging_metrics.update(rollout_metrics)
        logging_metrics.update(training_metrics)

        self.print_metrics_table_async(
            step, self.max_steps, start_time, logging_metrics, start_step
        )

    def _finish_run(self, *, close_env_proxy: bool = True) -> None:
        errors: list[BaseException] = []
        if self.session_server is not None and not self._session_stopped:
            from rlinf.workers.rollout.sglang.launcher import (
                stop_embodied_session_server,
            )

            self._session_stopped = True
            serve_handles = list(self._session_serve_handles)
            self._session_serve_handles = []
            errors.extend(
                stop_embodied_session_server(
                    env_group=self.env,
                    session_server=self.session_server,
                    session_router=self.session_router,
                    rollout_group=self.rollout,
                    serve_handles=serve_handles,
                    logger=self.logger,
                    close_env_proxy=close_env_proxy,
                )
            )
        if not self._env_stopped:
            self._env_stopped = True
            try:
                self.env.shutdown()
            except BaseException as exc:
                self.logger.warning(f"Teardown step env.shutdown failed: {exc!r}")
                errors.append(exc)
        try:
            self.metric_logger.finish()
        except BaseException as exc:
            self.logger.warning(f"Teardown step metric_logger.finish failed: {exc!r}")
            errors.append(exc)

        if not self._log_stopped:
            self._log_stopped = True
            self.log_queue.put(None)
            self.log_queue.join()
            self.log_thread.join(timeout=1.0)
        if errors and sys.exc_info()[0] is None:
            raise errors[0]

    def _should_profile_step(self, step_idx: int) -> bool:
        return self._profile_all_steps or (
            self._profile_steps is not None and step_idx in self._profile_steps
        )

    def _open_profiling_window(self, step_idx: int) -> None:
        """Dispatch ``start_profile`` to all compute worker groups for this step."""
        self.logger.info(f"Opening profiling window at step {step_idx}")
        self.actor.start_profile(step_idx).wait()
        self.rollout.start_profile(step_idx).wait()
        if self.session_server is not None:
            self.session_server.start_profile(step_idx).wait()
        self.env.start_profile(step_idx).wait()

    def _close_profiling_window(self, step_idx: int) -> None:
        """Dispatch ``stop_profile`` to all compute worker groups."""
        self.actor.stop_profile().wait()
        self.rollout.stop_profile().wait()
        if self.session_server is not None:
            self.session_server.stop_profile().wait()
        self.env.stop_profile().wait()
        self.logger.info(f"Closed profiling window at step {step_idx}")

    def run(self):
        if self.cfg.runner.get("use_training_pipeline", False):
            return self.run_pipeline()

        start_step = self.global_step
        start_time = time.time()
        try:
            self._run_steps(start_step, start_time)
        finally:
            self._finish_run()

    def _run_steps(self, start_step: int, start_time: float) -> None:
        for _step in range(start_step, self.max_steps):
            # set global step
            self.actor.set_global_step(self.global_step).wait()
            if self.session_server is None:
                self.rollout.set_global_step(self.global_step).wait()
            self.env.set_global_step(self.global_step).wait()

            profiled_step = (
                self.global_step
                if self._should_profile_step(self.global_step)
                else None
            )
            if profiled_step is not None:
                self._open_profiling_window(profiled_step)

            with self.timer("step", trace_args={"step_idx": _step}):
                with self.timer("sync_weights"):
                    if _step == start_step or _step % self.weight_sync_interval == 0:
                        self.update_rollout_weights()
                with self.timer("generate_rollouts"):
                    if self._session_rollout_offload:
                        self.rollout.reload_model().wait()
                    try:
                        env_handle: Handle = self.env.interact(
                            input_channel=self.env_channel,
                            rollout_channel=self.rollout_channel,
                            reward_channel=self.reward_channel,
                        )
                        rollout_handle: Handle | None = None
                        if self.session_server is None:
                            rollout_handle = self._rollout_data_worker.generate(
                                input_channel=self.rollout_channel,
                                output_channel=self.env_channel,
                                actor_channel=self.actor_channel,
                            )
                        reward_handle = None
                        if self.reward is not None:
                            reward_handle: Handle = self.reward.compute_rewards(
                                input_channel=self.reward_channel,
                                output_channel=self.env_channel,
                            )
                        actor_recv_handle = self.actor.recv_rollout_trajectories(
                            input_channel=self.actor_channel
                        )
                        if rollout_handle is not None:
                            actor_recv_handle.wait()
                            rollout_handle.wait()
                        else:
                            self._wait_with_session_server(env_handle)
                            self.session_server.flush().wait()
                            actor_recv_handle.wait()
                        if self.reward is not None:
                            reward_handle.wait()
                    finally:
                        if self._session_rollout_offload:
                            self._offload_rollout_after_step()

                # compute advantages and returns.
                with self.timer("cal_adv_and_returns"):
                    actor_rollout_metrics = (
                        self.actor.compute_advantages_and_returns().wait()
                    )

                # actor training.
                with self.timer("actor_training"):
                    actor_training_handle: Handle = self.actor.run_training()
                    env_bootstrap_handle: Handle | None = None
                    if self.overlap_env_bootstrap and _step + 1 < self.max_steps:
                        env_bootstrap_handle = self.env.prefetch_train_bootstrap(
                            rollout_channel=self.rollout_channel,
                        )

                    actor_training_metrics = actor_training_handle.wait()
                    if env_bootstrap_handle is not None:
                        env_bootstrap_handle.wait()

                self.global_step += 1
                eval_metrics = self._maybe_eval_and_checkpoint(_step)

            if profiled_step is not None:
                self._close_profiling_window(profiled_step)

            self._log_step_metrics(
                step=_step,
                start_time=start_time,
                start_step=start_step,
                env_handle=env_handle,
                rollout_handle=rollout_handle,
                actor_training_handle=actor_training_handle,
                reward_handle=reward_handle,
                actor_rollout_metrics=actor_rollout_metrics,
                actor_training_metrics=actor_training_metrics,
                eval_metrics=eval_metrics,
            )

    def run_pipeline(self):
        start_step = self.global_step
        start_time = time.time()
        try:
            self._run_pipeline_steps(start_step, start_time)
        finally:
            self._finish_run()

    def _run_pipeline_steps(self, start_step: int, start_time: float) -> None:
        for _step in range(start_step, self.max_steps):
            # set global step
            self.actor.set_global_step(self.global_step).wait()
            if self.session_server is None:
                self.rollout.set_global_step(self.global_step).wait()
            self.env.set_global_step(self.global_step).wait()

            profiled_step = (
                self.global_step
                if self._should_profile_step(self.global_step)
                else None
            )
            if profiled_step is not None:
                self._open_profiling_window(profiled_step)

            with self.timer("step", trace_args={"step_idx": _step}):
                with self.timer("sync_weights"):
                    if _step == start_step or _step % self.weight_sync_interval == 0:
                        self.update_rollout_weights()
                if self._session_rollout_offload:
                    self.rollout.reload_model().wait()
                try:
                    env_handle: Handle = self.env.interact(
                        input_channel=self.env_channel,
                        rollout_channel=self.rollout_channel,
                        reward_channel=self.reward_channel,
                    )
                    rollout_handle: Handle | None = None
                    if self.session_server is None:
                        rollout_handle = self._rollout_data_worker.generate(
                            input_channel=self.rollout_channel,
                            output_channel=self.env_channel,
                            actor_channel=self.actor_channel,
                        )
                    reward_handle = None
                    if self.reward is not None:
                        reward_handle: Handle = self.reward.compute_rewards(
                            input_channel=self.reward_channel,
                            output_channel=self.env_channel,
                        )
                    # actor training.
                    actor_training_handle: Handle = self.actor.run_training(
                        input_channel=self.actor_channel
                    )
                    with self.timer("generate_rollouts"):
                        if rollout_handle is not None:
                            rollout_handle.wait()
                        else:
                            self._wait_with_session_server(env_handle)
                            self.session_server.flush().wait()
                        if self.reward is not None:
                            reward_handle.wait()
                finally:
                    if self._session_rollout_offload:
                        self._offload_rollout_after_step()

                env_bootstrap_handle: Handle | None = None
                if self.overlap_env_bootstrap and _step + 1 < self.max_steps:
                    env_bootstrap_handle = self.env.prefetch_train_bootstrap(
                        rollout_channel=self.rollout_channel,
                    )

                actor_results = actor_training_handle.wait()
                actor_rollout_metrics, actor_training_metrics = (
                    self._split_pipeline_actor_results(actor_results)
                )
                if env_bootstrap_handle is not None:
                    env_bootstrap_handle.wait()

                self.global_step += 1
                eval_metrics = self._maybe_eval_and_checkpoint(_step)

            if profiled_step is not None:
                self._close_profiling_window(profiled_step)

            self._log_step_metrics(
                step=_step,
                start_time=start_time,
                start_step=start_step,
                env_handle=env_handle,
                rollout_handle=rollout_handle,
                actor_training_handle=actor_training_handle,
                reward_handle=reward_handle,
                actor_rollout_metrics=actor_rollout_metrics,
                actor_training_metrics=actor_training_metrics,
                eval_metrics=eval_metrics,
            )

    def _save_checkpoint(self):
        self.logger.info(f"Saving checkpoint at step {self.global_step}.")
        base_output_dir = os.path.join(
            self.cfg.runner.logger.log_path,
            self.cfg.runner.logger.experiment_name,
            f"checkpoints/global_step_{self.global_step}",
        )
        actor_save_path = os.path.join(base_output_dir, "actor")
        os.makedirs(actor_save_path, exist_ok=True)
        self.actor.save_checkpoint(actor_save_path, self.global_step).wait()
        cleanup_old_checkpoints(
            os.path.dirname(base_output_dir),
            self.cfg.runner.get("max_ckpt_to_keep", None),
            keep_steps={self.global_step},
        )

    def set_max_steps(self):
        self.num_steps_per_epoch = 1
        self.max_steps = self.num_steps_per_epoch * self.cfg.runner.max_epochs

        if (max_steps := self.cfg.runner.get("max_steps", -1)) >= 0:
            self.max_steps = min(self.max_steps, max_steps)

    @property
    def epoch(self):
        return self.global_step // self.num_steps_per_epoch

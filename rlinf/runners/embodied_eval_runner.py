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

import signal
import time
import typing

from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import compute_evaluate_metrics, print_metrics_table

if typing.TYPE_CHECKING:
    from omegaconf.dictconfig import DictConfig

    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class EmbodiedEvalRunner:
    def __init__(
        self,
        cfg: "DictConfig",
        rollout: "MultiStepRolloutWorker",
        env: "EnvWorker",
        run_timer=None,
    ):
        self.cfg = cfg
        self.rollout = rollout
        self.env = env

        # Data channels
        self.env_channel = Channel.create(
            "Env", producers=[self.rollout], consumers=[self.env]
        )
        self.rollout_channel = Channel.create(
            "Rollout", producers=[self.env], consumers=[self.rollout]
        )

        # this timer checks if we should stop training
        self.run_timer = run_timer

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)
        self.metric_logger = MetricLogger(cfg)

        self.logger = get_logger()

    def init_workers(self):
        rollout_handle = self.rollout.init_worker()
        env_handle = self.env.init_worker()

        rollout_handle.wait()
        env_handle.wait()

    def evaluate(self):
        # Channel direction convention (names follow the receiver, not the sender):
        #   rollout_channel: env -> rollout  (env sends obs/RTC requests, rollout receives)
        #   env_channel:     rollout -> env  (rollout sends actions/RTC responses, env receives)
        env_decoupled_mode = self.cfg.runner.get("enable_decoupled_mode", False)
        if env_decoupled_mode:
            # The rollout-side decoupled loop is unbounded, so run it as a
            # worker-owned service and stop it before returning.
            self.rollout.ensure_evaluate_service(
                input_channel=self.rollout_channel,
                output_channel=self.env_channel,
            ).wait()
        try:
            env_handle: Handle = self.env.evaluate(
                input_channel=self.env_channel,
                rollout_channel=self.rollout_channel,
            )
            if not env_decoupled_mode:
                rollout_handle: Handle = self.rollout.evaluate(
                    input_channel=self.rollout_channel,
                    output_channel=self.env_channel,
                )

                rollout_checked = False
                while not env_handle.done():
                    if not rollout_checked and rollout_handle.done():
                        rollout_handle.wait()
                        rollout_checked = True
                    time.sleep(0.05)
            env_results = env_handle.wait()
            if not env_decoupled_mode:
                rollout_results = rollout_handle.wait()
                rollout_metrics_list = [
                    results for results in rollout_results if results is not None
                ]
                rollout_metrics = compute_evaluate_metrics(rollout_metrics_list)
                rollout_metrics.pop("num_trajectories", None)
            else:
                rollout_metrics = {}
        finally:
            if env_decoupled_mode:
                self.rollout.stop_evaluate_service().wait()

        finalized = self.env.execute_on(0).finalize_eval_results(env_results).wait()[0]
        if finalized is not None:
            eval_metrics, out_dir = finalized
            if out_dir is not None:
                self.logger.info(f"Wrote evaluation results to {out_dir}")
        else:
            env_metrics_list = [
                results for results in env_results if results is not None
            ]
            eval_metrics = compute_evaluate_metrics(env_metrics_list)
        eval_metrics.update(rollout_metrics)
        return eval_metrics

    def run(self):
        start_time = time.time()
        cooperative = all(self.env.supports_cooperative_stop().wait())
        try:
            eval_metrics = self.evaluate()
            eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}
            self.logger.info(eval_metrics)
            self.metric_logger.log(step=0, data=eval_metrics)
            print_metrics_table(
                step=0,
                total_steps=1,
                start_time=start_time,
                metrics=eval_metrics,
                log_path=self.metric_logger.log_path,
            )
        except KeyboardInterrupt:
            if not cooperative:
                raise
        finally:
            try:
                if cooperative:
                    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
                    try:
                        self.env.close_eval_envs().wait()
                    finally:
                        signal.signal(signal.SIGINT, previous)
            finally:
                self.metric_logger.finish()

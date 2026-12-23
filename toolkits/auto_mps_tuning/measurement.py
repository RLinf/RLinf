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

"""Embodied runner adapters for MPS verification and calibration measurements."""

import json
import os
import signal
import statistics
import threading
import time
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler.cluster.cluster import Cluster
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import MPS_SESSION_ENV
from rlinf.scheduler.worker.worker_group import WorkerGroup
from rlinf.utils.logging import get_logger


def run_mps(
    cfg: DictConfig,
    cluster: Cluster,
    runner_cls: type[EmbodiedRunner],
    runner_kwargs: dict[str, Any],
    aux_groups: tuple[WorkerGroup | None, ...] = (),
) -> None:
    """Run calibration or managed training, owning worker and Ray cleanup.

    Args:
        cfg: Training or internal calibration configuration.
        cluster: Active Cluster instance owning the distributed log collector.
        runner_cls: Runner class selected by the training entry point.
        runner_kwargs: Keyword arguments passed to ``runner_cls``.
        aux_groups: Optional auxiliary worker groups to stop during teardown.
    """
    import ray

    trial = bool((cfg.get("mps") or {}).get("trial", False))
    rollout = runner_kwargs["rollout"]
    env = runner_kwargs["env"]
    teardown_started = False
    previous_sigterm = None
    previous_sigint = None
    if threading.current_thread() is threading.main_thread():
        previous_sigint = signal.getsignal(signal.SIGINT)

        def _handle_shutdown_signal(signum, frame):
            nonlocal teardown_started
            if teardown_started:
                return
            teardown_started = True
            if signum == signal.SIGTERM:
                raise SystemExit(128 + signal.SIGTERM)
            if callable(previous_sigint):
                previous_sigint(signum, frame)

        previous_sigterm = signal.signal(signal.SIGTERM, _handle_shutdown_signal)
        if callable(previous_sigint):
            signal.signal(signal.SIGINT, _handle_shutdown_signal)
        else:
            previous_sigint = None
    try:
        if trial:
            if runner_cls is not EmbodiedRunner or (
                runner_kwargs.get("session_server") is not None
                or runner_kwargs.get("session_router") is not None
            ):
                raise ValueError(
                    "Calibration trials require EmbodiedRunner without a session server"
                )
            runner = CalibrationRunner(**runner_kwargs)
        else:
            runner = runner_cls(**runner_kwargs)
        runner.init_workers()
        if os.environ.get(MPS_SESSION_ENV):
            for group in (rollout, env):
                group.verify_accelerator_runtime().wait()
        runner.run()
    finally:
        teardown_started = True
        try:
            for group in aux_groups:
                if group is not None:
                    try:
                        group.stop().wait()
                    except Exception as error:
                        get_logger().warning(
                            f"Failed to stop auxiliary worker group during MPS teardown: {error}"
                        )
            try:
                cluster.stop_distributed_log_collector()
            except Exception as error:
                get_logger().warning(
                    f"Failed to stop distributed log collector during MPS teardown: {error}"
                )
            if ray.is_initialized():
                ray.shutdown()
        finally:
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)


class CalibrationRunner(EmbodiedRunner):
    """Reuse embodied worker setup while owning the calibration loop and metrics."""

    def _set_global_step(self) -> None:
        for group in (self.actor, self.rollout, self.env):
            group.set_global_step(self.global_step).wait()

    def run(self) -> None:
        """Measure frozen-weight rollouts and save timings in the trial directory.

        Bootstrap is prepared before timing when overlap is enabled. Service
        times exclude waiting for the peer; window times include trajectory
        receipt and completion of both env and rollout workers.
        """
        settings = self.cfg.mps.auto_tuning
        windows = []

        try:
            self._set_global_step()
            self.update_rollout_weights()
            for _ in range(settings.warmup_windows + settings.measure_windows):
                self._set_global_step()
                if self.overlap_env_bootstrap:
                    self.env.prefetch_train_bootstrap(
                        rollout_channel=self.rollout_channel
                    ).wait()
                for group in (self.actor, self.rollout, self.env):
                    group.pop_execution_times().wait()
                started = time.perf_counter()
                env_handle = self.env.interact(
                    input_channel=self.env_channel,
                    rollout_channel=self.rollout_channel,
                    reward_channel=self.reward_channel,
                )
                rollout_handle = self.rollout.generate(
                    input_channel=self.rollout_channel,
                    output_channel=self.env_channel,
                    actor_channel=self.actor_channel,
                )
                self.actor.recv_rollout_trajectories(
                    input_channel=self.actor_channel
                ).wait()
                rollout_handle.wait()
                env_handle.wait()
                elapsed = time.perf_counter() - started
                env_times = env_handle.consume_durations()
                policy_times = rollout_handle.consume_durations()
                windows.append(
                    {
                        "window_s": elapsed,
                        "service_s": {
                            "rollout": policy_times["predict"],
                            "env": env_times["env_interact_step"],
                        },
                    }
                )
                self.global_step += 1
            measured = windows[settings.warmup_windows :]
            result = {
                "window_s": statistics.median(w["window_s"] for w in measured),
                "service_s": {
                    k: statistics.median(w["service_s"][k] for w in measured)
                    for k in ("rollout", "env")
                },
            }
        finally:
            self._finish_run()
        (Path(self.cfg.runner.logger.log_path) / "measurement.json").write_text(
            json.dumps(result)
        )

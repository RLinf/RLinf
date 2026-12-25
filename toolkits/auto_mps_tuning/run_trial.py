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

"""Isolated calibration trial runner and entry point invoked by ``tuning.py``."""

import json
import os
import statistics
import sys
import time
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf import DictConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
os.environ.setdefault("REPO_PATH", str(_REPO_ROOT))
os.environ.setdefault("EMBODIED_PATH", str(_REPO_ROOT / "examples" / "embodiment"))

from rlinf.config import validate_cfg  # noqa: E402
from rlinf.runners.embodied_runner import EmbodiedRunner  # noqa: E402
from rlinf.scheduler import Cluster  # noqa: E402
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import (  # noqa: E402
    MPS_SESSION_ENV,
)
from rlinf.scheduler.worker.worker_group import WorkerGroup  # noqa: E402
from rlinf.utils.logging import get_logger  # noqa: E402
from rlinf.utils.placement import EmbodiedComponentPlacement  # noqa: E402
from rlinf.workers.env.env_worker import EnvWorker  # noqa: E402
from rlinf.workers.rollout.utils import get_rollout_backend_worker  # noqa: E402
from toolkits.auto_mps_tuning.mps import handle_shutdown_signals  # noqa: E402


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


def run_calibration_trial(
    cfg: DictConfig,
    cluster: Cluster,
    actor: WorkerGroup,
    rollout: WorkerGroup,
    env: WorkerGroup,
) -> None:
    """Run one calibration trial with MPS runtime verification and Ray teardown."""
    import ray

    with handle_shutdown_signals() as mark_teardown:
        try:
            runner = CalibrationRunner(
                cfg=cfg,
                actor=actor,
                rollout=rollout,
                env=env,
                reward=None,
            )
            runner.init_workers()
            if os.environ.get(MPS_SESSION_ENV):
                for group in (rollout, env):
                    group.verify_accelerator_runtime().wait()
            runner.run()
        finally:
            mark_teardown()
            try:
                cluster.stop_distributed_log_collector()
            except Exception as error:
                get_logger().warning(
                    f"Failed to stop distributed log collector during MPS teardown: {error}"
                )
            if ray.is_initialized():
                ray.shutdown()


def _resolve_actor_worker_cls(loss_type: str):
    """Select the FSDP actor worker class matching ``algorithm.loss_type``."""
    if loss_type == "embodied_sac":
        from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

        return EmbodiedSACFSDPPolicy
    if loss_type == "embodied_dagger":
        from rlinf.workers.actor.fsdp_dagger_policy_worker import (
            EmbodiedDAGGERFSDPPolicy,
        )

        return EmbodiedDAGGERFSDPPolicy
    if loss_type == "embodied_nft":
        from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy

        return EmbodiedNFTFSDPPolicy
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

    return EmbodiedFSDPActor


@hydra.main(version_base="1.1")
def main(cfg: DictConfig) -> None:
    """Launch embodied workers and execute one frozen-weight calibration trial."""
    import ray

    cfg = validate_cfg(cfg, allow_mps=True)
    cluster = Cluster(
        cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path
    )
    try:
        component_placement = EmbodiedComponentPlacement(cfg, cluster)
        actor_worker_cls = _resolve_actor_worker_cls(cfg.algorithm.loss_type)
        actor_group = actor_worker_cls.create_group(cfg).launch(
            cluster,
            name=cfg.actor.group_name,
            placement_strategy=component_placement.get_strategy("actor"),
        )
        rollout_worker_cls = get_rollout_backend_worker(cfg)
        rollout_group = rollout_worker_cls.create_group(
            cfg, component_placement
        ).launch(
            cluster,
            name=cfg.rollout.group_name,
            placement_strategy=component_placement.get_strategy("rollout"),
        )
        env_group = EnvWorker.create_group(cfg).launch(
            cluster,
            name=cfg.env.group_name,
            placement_strategy=component_placement.get_strategy("env"),
        )
    except BaseException:
        try:
            cluster.stop_distributed_log_collector()
        finally:
            if ray.is_initialized():
                ray.shutdown()
        raise

    run_calibration_trial(
        cfg=cfg,
        cluster=cluster,
        actor=actor_group,
        rollout=rollout_group,
        env=env_group,
    )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

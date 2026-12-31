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
import signal
import statistics
import sys
import time
from pathlib import Path

import hydra
import ray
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
from rlinf.scheduler.hardware.accelerators.nvidia_mps import (  # noqa: E402
    attached_client_pids,
)
from rlinf.utils.placement import EmbodiedComponentPlacement  # noqa: E402
from rlinf.workers.env.env_worker import EnvWorker  # noqa: E402
from rlinf.workers.rollout.utils import get_rollout_backend_worker  # noqa: E402
from toolkits.auto_mps_tuning import (  # noqa: E402
    MEASURE_WINDOWS_ENV,
    WARMUP_WINDOWS_ENV,
)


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
        warmup_windows = int(os.environ.get(WARMUP_WINDOWS_ENV, "1"))
        measure_windows = int(os.environ.get(MEASURE_WINDOWS_ENV, "1"))
        windows = []
        env_handle = None

        try:
            self._set_global_step()
            self.update_rollout_weights()
            for _ in range(warmup_windows + measure_windows):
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
            measured = windows[warmup_windows:]
            result = {
                "window_s": statistics.median(w["window_s"] for w in measured),
                "service_s": {
                    k: statistics.median(w["service_s"][k] for w in measured)
                    for k in ("rollout", "env")
                },
            }
        except (SystemExit, KeyboardInterrupt):
            # Avoid closing environments while interact() is still using them.
            # Leave time for Ray shutdown within the parent's 15s grace period.
            deadline = time.monotonic() + 3
            while (
                env_handle is not None
                and not env_handle.done()
                and time.monotonic() < deadline
            ):
                time.sleep(0.05)
            raise
        finally:
            self._finish_run()
        (Path(self.cfg.runner.logger.log_path) / "measurement.json").write_text(
            json.dumps(result)
        )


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
    try:
        # validate_cfg can initialize the local Ray cluster before it returns.
        cfg = validate_cfg(cfg)
        cluster = Cluster()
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
        runner = CalibrationRunner(
            cfg=cfg,
            actor=actor_group,
            rollout=rollout_group,
            env=env_group,
            reward=None,
        )
        runner.init_workers()
        if cfg.cluster.mps.enabled:
            # Each calibration trial owns a private pipe with just these two groups.
            expected = sum(
                component_placement.get_world_size(name) for name in ("env", "rollout")
            )
            clients = attached_client_pids(
                {
                    **os.environ,
                    "CUDA_MPS_PIPE_DIRECTORY": cfg.cluster.mps.pipe_directory,
                }
            )
            if len(clients) != expected:
                raise RuntimeError(
                    f"Expected {expected} MPS clients for env/rollout, found {len(clients)}"
                )
        runner.run()
    finally:
        ray.shutdown()


if __name__ == "__main__":
    # Cover early setup until ray.init installs its own SIGTERM handler.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    mp.set_start_method("spawn", force=True)
    main()

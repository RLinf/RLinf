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
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from rlinf.data.schema.embodied_types import Trajectory
from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy


class ReferenceSACFSDPPolicy(EmbodiedSACFSDPPolicy):
    """Synchronous SAC with a global budget per newly collected valid query."""

    _sac_dtype = torch.float32
    _target_before_actor = True

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._pending_dsrl_queries = 0

    def _init_target_shadow(self):
        """Reference critics and their targets already accumulate in FP32."""

    def _add_replay_trajectories(self, trajectories: list[Trajectory]) -> None:
        previous = self.replay_buffer.total_samples
        super()._add_replay_trajectories(trajectories)
        self._pending_dsrl_queries += self.replay_buffer.total_samples - previous

    def _backward_alpha(self, batches, entropies):
        # Reuse the pre-update actor sample for temperature optimization.
        loss = self.entropy_temp.compute_alpha() * (
            float(np.mean(entropies)) - self.target_entropy
        )
        loss.backward()
        return [loss.item()]

    def _training_plan(self) -> tuple[int | None, bool]:
        """Agree on replay gates and global UTD before any rank enters backward.

        Replay is sharded by actor rank. A successful episode may contribute
        fewer queries than a timeout, so local counts cannot control collective
        execution. One update consumes the configured global batch across ranks;
        UTD therefore multiplies the SUM of newly collected queries.
        """
        min_size = self.cfg.algorithm.replay_buffer.get("min_buffer_size", 100)
        actor_min_size = max(min_size, self.cfg.algorithm.get("train_actor_steps", 0))
        counts = torch.tensor(
            [
                self.replay_buffer.total_samples,
                self._pending_dsrl_queries,
                int(
                    self.replay_buffer.total_samples > 0
                    and self.replay_buffer.is_ready(min_size)
                ),
                int(self.replay_buffer.is_ready(actor_min_size)),
            ],
            device=self.device,
            dtype=torch.int64,
        )
        torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
        total_samples, new_samples, ready_ranks, actor_ready_ranks = counts.tolist()
        if total_samples <= self.cfg.algorithm.get("dsrl_warmup_transitions", 500):
            # Preserve the reference: warmup-only rounds do not accrue updates.
            self._pending_dsrl_queries = 0
            return None, False
        if ready_ranks != self._world_size:
            # Keep pending queries until every replay shard can supply a batch.
            return None, False
        self._pending_dsrl_queries = 0
        return (
            new_samples * self.cfg.algorithm.get("dsrl_utd", 20) or None,
            actor_ready_ranks == self._world_size,
        )

    def _schedule_path(self, base):
        return (
            Path(base) / "sac_components" / "query_schedule" / f"rank_{self._rank}.pt"
        )

    def save_checkpoint(self, save_base_path, step):
        super().save_checkpoint(save_base_path, step)
        path = self._schedule_path(save_base_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "pending_queries": self._pending_dsrl_queries,
                "update_step": self.update_step,
                "world_size": self._world_size,
            },
            path,
        )

    def load_checkpoint(self, load_base_path):
        schedule = torch.load(
            self._schedule_path(load_base_path), map_location="cpu", weights_only=True
        )
        if schedule["world_size"] != self._world_size:
            raise ValueError(
                "Reference replay and query debt require the saved actor world size"
            )
        pending, completed = schedule["pending_queries"], schedule["update_step"]
        super().load_checkpoint(load_base_path)
        self._pending_dsrl_queries, self.update_step = pending, completed

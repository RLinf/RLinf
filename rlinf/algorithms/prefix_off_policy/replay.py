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

from dataclasses import dataclass, replace
from typing import Any

import torch

from rlinf.algorithms.prefix_off_policy.transition import (
    use_simulator_transition_replay,
)
from rlinf.data.schema.embodied_types import Trajectory
from rlinf.envs.layout import EnvLayout
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import (
    collect_trajectory_replay_metrics,
    trajectory_has_bool_tensor,
)


@dataclass(frozen=True)
class ReplayIngestResult:
    """Counts produced by one local replay-ingestion batch."""

    transitions: int
    completed_episodes: int


class PrefixReplayService:
    """Convert Prefix rollout trajectories into learner replay entries."""

    def __init__(self, cfg: Any, *, trace_writer: Any | None = None) -> None:
        self.cfg = cfg
        self.trace_writer = trace_writer
        self.replay_buffer = None
        self.demo_buffer = None
        self._metric_totals = dict.fromkeys(
            (
                "record_transition_sum",
                "record_transition_count",
                "actor_switch_sum",
                "actor_switch_count",
                "intervention_requested_sum",
                "intervention_requested_count",
                "intervention_sum",
                "intervention_count",
                "transition_count",
                "reward_sum",
                "reward_count",
                "reward_positive_sum",
                "done_sum",
                "done_count",
            ),
            0.0,
        )

    def bind_buffers(self, replay_buffer: Any, demo_buffer: Any | None) -> None:
        """Bind worker-owned buffers after SAC runtime initialization."""
        self.replay_buffer = replay_buffer
        self.demo_buffer = demo_buffer

    def ingest(self, trajectories: list[Trajectory]) -> ReplayIngestResult:
        """Add rollout data to replay using the configured Prefix storage mode."""
        if self.replay_buffer is None:
            raise RuntimeError("Prefix replay buffers must be bound before ingestion.")
        if self.trace_writer is not None:
            self.trace_writer.write(trajectories)

        for trajectory in trajectories:
            trajectory.trajectory_infos = {}

        if not use_simulator_transition_replay(self.cfg):
            trajectories = [
                self._filter_chunk_padding(trajectory)
                for trajectory in trajectories
                if trajectory.rewards is not None
            ]

        collect_trajectory_replay_metrics(
            trajectories, reducer=self._accumulate_metric_totals
        )
        if use_simulator_transition_replay(self.cfg):
            replay_trajectories: list[Trajectory] = []
            completed_episodes = 0
            for trajectory in trajectories:
                transition_trajectories, completed = (
                    self._transition_replay_trajectories(trajectory)
                )
                replay_trajectories.extend(transition_trajectories)
                completed_episodes += completed
            self._record_transition_metrics(replay_trajectories)
            self.replay_buffer.add_trajectories(replay_trajectories)
            self._add_transition_demonstrations(replay_trajectories)
            return ReplayIngestResult(
                transitions=len(replay_trajectories),
                completed_episodes=completed_episodes,
            )

        self.replay_buffer.add_trajectories(trajectories)
        self._add_intervention_demonstrations(trajectories)
        transitions = sum(
            self._trajectory_transition_count(trajectory) for trajectory in trajectories
        )
        completed_episodes = sum(
            self._trajectory_completed_episodes(trajectory)
            for trajectory in trajectories
        )
        return ReplayIngestResult(transitions, completed_episodes)

    def _filter_chunk_padding(self, trajectory: Trajectory) -> Trajectory:
        env_path = (
            "env.train"
            if trajectory.env_name is None
            else f"env.train.envs.{trajectory.env_name}"
        )
        env_cfg = EnvLayout.env_cfgs(self.cfg.env.train, "env.train")[env_path]
        if env_cfg.get("auto_reset", False) or trajectory.dones is None:
            return trajectory

        steps, num_envs = trajectory.rewards.shape[:2]
        # Rollouts with an initial done row per epoch carry their own boundaries.
        extra = trajectory.dones.shape[0] - steps
        epochs = extra if extra > 0 else env_cfg.get("rollout_epoch", 1)
        if extra < 0 or epochs < 1 or steps % epochs:
            raise ValueError(
                f"Inconsistent replay boundaries: {steps} reward steps, "
                f"{trajectory.dones.shape[0]} done rows and {epochs} epochs."
            )
        flat = self.replay_buffer._flatten_trajectory(trajectory)
        dones = flat["dones"].reshape(epochs, steps // epochs, num_envs, -1).any(-1)
        # Keep the first done chunk and restart the mask at each epoch's reset.
        valid = (dones.long().cumsum(1) - dones.long() == 0).flatten()
        if valid.all():
            return trajectory

        # Packing retains one replay entry per rollout, preserving window units.
        fields = {}
        for name, value in flat.items():
            fields[name] = (
                {key: tensor[valid].unsqueeze(1) for key, tensor in value.items()}
                if isinstance(value, dict)
                else value[valid].unsqueeze(1)
            )
        return replace(trajectory, **fields)

    def _accumulate_metric_totals(self, totals: dict[str, float]) -> dict[str, float]:
        for key, value in totals.items():
            self._metric_totals[key] += value
        return totals

    def collect_metrics(self) -> dict[str, float]:
        """Reduce local sums and counts once at a synchronized learner boundary."""
        totals = all_reduce_dict(self._metric_totals)
        self._metric_totals = dict.fromkeys(self._metric_totals, 0.0)
        metrics = {}
        for name, numerator, denominator in (
            (
                "record_transition_rate",
                "record_transition_sum",
                "record_transition_count",
            ),
            ("actor_switch_rate", "actor_switch_sum", "actor_switch_count"),
            (
                "intervention_requested_rate",
                "intervention_requested_sum",
                "intervention_requested_count",
            ),
            ("intervention_rate", "intervention_sum", "intervention_count"),
            ("reward_mean", "reward_sum", "reward_count"),
            ("reward_positive_rate", "reward_positive_sum", "reward_count"),
            ("done_rate", "done_sum", "done_count"),
        ):
            if totals[denominator] > 0:
                metrics[f"replay/{name}"] = totals[numerator] / totals[denominator]
        if use_simulator_transition_replay(self.cfg):
            metrics["replay/transition_count"] = totals["transition_count"]
        return metrics

    def _add_transition_demonstrations(
        self,
        trajectories: list[Trajectory],
    ) -> None:
        if self.demo_buffer is None:
            return
        demonstrations = [
            trajectory
            for trajectory in trajectories
            if trajectory_has_bool_tensor(trajectory.intervene_flags)
        ]
        if demonstrations:
            self.demo_buffer.add_trajectories(demonstrations)

    def _add_intervention_demonstrations(
        self,
        trajectories: list[Trajectory],
    ) -> None:
        if self.demo_buffer is None:
            return
        demonstrations = []
        for trajectory in trajectories:
            intervention_trajectories = trajectory.extract_intervene_traj()
            if intervention_trajectories is not None:
                demonstrations.extend(intervention_trajectories)
        if demonstrations:
            self.demo_buffer.add_trajectories(demonstrations)

    @staticmethod
    def _trajectory_transition_count(trajectory: Trajectory) -> int:
        if trajectory.actions is None:
            return 0
        return int(trajectory.actions.shape[0] * trajectory.actions.shape[1])

    @staticmethod
    def _trajectory_completed_episodes(trajectory: Trajectory) -> int:
        if trajectory.dones is None:
            return 0
        dones = trajectory.dones
        return int(dones.reshape(dones.shape[0], dones.shape[1], -1).any(dim=-1).sum())

    @staticmethod
    def _transition_reward_value(trajectory: Trajectory) -> float | None:
        rewards = trajectory.rewards
        if not isinstance(rewards, torch.Tensor) or rewards.numel() == 0:
            return None
        return float(rewards.detach().float().reshape(-1).sum().item())

    @staticmethod
    def _transition_done_value(trajectory: Trajectory) -> bool | None:
        dones = trajectory.dones
        if not isinstance(dones, torch.Tensor) or dones.numel() == 0:
            return None
        return bool(dones.detach().to(torch.bool).reshape(-1).any().item())

    @staticmethod
    def _row_tensor(tensor: torch.Tensor, index: int) -> torch.Tensor:
        return (
            tensor[index].detach().clone().unsqueeze(0).unsqueeze(0).cpu().contiguous()
        )

    @staticmethod
    def _step_env_tensor(
        tensor: torch.Tensor,
        step_index: int,
        env_index: int,
    ) -> torch.Tensor:
        return (
            tensor[step_index, env_index]
            .detach()
            .clone()
            .unsqueeze(0)
            .unsqueeze(0)
            .cpu()
            .contiguous()
        )

    def _row_tensor_dict(
        self,
        tensor_dict: dict[str, object],
        index: int,
    ) -> dict[str, torch.Tensor]:
        return {
            key: self._row_tensor(value, index)
            for key, value in tensor_dict.items()
            if isinstance(value, torch.Tensor) and index < value.shape[0]
        }

    def _prefix_obs_from_flat_dict(
        self,
        flat: dict[str, Any],
        dict_key: str,
        index: int,
    ) -> dict[str, torch.Tensor] | None:
        value = flat.get(dict_key)
        if not isinstance(value, dict):
            return None
        obs = self._row_tensor_dict(value, index)
        return obs if obs else None

    @staticmethod
    def _flat_record_transition(flat: dict[str, Any], index: int) -> bool:
        forward_inputs = flat.get("forward_inputs")
        if not isinstance(forward_inputs, dict):
            return False
        record_transition = forward_inputs.get("record_transition")
        if not isinstance(record_transition, torch.Tensor):
            return False
        if index >= record_transition.shape[0]:
            return False
        return bool(record_transition[index].detach().to(torch.bool).reshape(-1).all())

    def _transition_replay_trajectories(
        self,
        trajectory: Trajectory,
    ) -> tuple[list[Trajectory], int]:
        if trajectory.actions is None or trajectory.rewards is None:
            return [], 0

        flat = self.replay_buffer._flatten_trajectory(trajectory)
        actions = flat.get("actions")
        rewards = flat.get("rewards")
        if not isinstance(actions, torch.Tensor) or not isinstance(
            rewards,
            torch.Tensor,
        ):
            return [], 0

        tensor_fields = (
            "actions",
            "intervene_flags",
            "rewards",
            "terminations",
            "truncations",
            "dones",
            "prev_logprobs",
            "prev_values",
            "versions",
        )
        replay_trajectories = []
        completed_episodes = 0
        trajectory_length = int(trajectory.actions.shape[0])
        batch_size = int(trajectory.actions.shape[1])
        num_rows = int(actions.shape[0])
        env_path = (
            "env.train"
            if trajectory.env_name is None
            else f"env.train.envs.{trajectory.env_name}"
        )
        env_cfg = EnvLayout.env_cfgs(self.cfg.env.train, "env.train")[env_path]
        auto_reset = bool(env_cfg.get("auto_reset", False))

        for env_index in range(batch_size):
            for step_index in range(trajectory_length):
                index = step_index * batch_size + env_index
                if index >= num_rows:
                    break
                if not self._flat_record_transition(flat, index):
                    continue

                transition = Trajectory(
                    max_episode_length=1,
                    model_weights_id=trajectory.model_weights_id,
                    env_name=trajectory.env_name,
                )
                for field_name in tensor_fields:
                    value = flat.get(field_name)
                    if isinstance(value, torch.Tensor) and index < value.shape[0]:
                        setattr(
                            transition,
                            field_name,
                            self._row_tensor(value, index),
                        )
                forward_inputs = flat.get("forward_inputs")
                if isinstance(forward_inputs, dict):
                    transition.forward_inputs = self._row_tensor_dict(
                        forward_inputs, index
                    )

                curr_obs = self._prefix_obs_from_flat_dict(flat, "curr_obs", index)
                if curr_obs is None:
                    raise ValueError(
                        "Prefix transition replay requires curr_obs for recorded "
                        f"transitions, got row index {index}."
                    )
                transition.curr_obs = curr_obs

                done_index = min(
                    step_index + 1,
                    int(trajectory.dones.shape[0]) - 1
                    if isinstance(trajectory.dones, torch.Tensor)
                    else trajectory_length - 1,
                )
                for done_field in ("dones", "terminations", "truncations"):
                    done_value = getattr(trajectory, done_field, None)
                    if (
                        isinstance(done_value, torch.Tensor)
                        and done_index < done_value.shape[0]
                        and env_index < done_value.shape[1]
                    ):
                        setattr(
                            transition,
                            done_field,
                            self._step_env_tensor(
                                done_value,
                                done_index,
                                env_index,
                            ),
                        )

                is_done = bool(
                    isinstance(transition.dones, torch.Tensor)
                    and transition.dones.reshape(-1).to(torch.bool).any()
                )
                next_obs = (
                    curr_obs
                    if is_done
                    else self._prefix_obs_from_flat_dict(flat, "next_obs", index)
                )
                if next_obs is None:
                    raise ValueError(
                        "Prefix transition replay requires next_obs for non-terminal "
                        f"transitions, got row index {index}."
                    )
                transition.next_obs = next_obs

                replay_trajectories.append(transition)
                if is_done:
                    completed_episodes += 1
                    if not auto_reset:
                        break

        return replay_trajectories, completed_episodes

    def _record_transition_metrics(self, trajectories: list[Trajectory]) -> None:
        self._metric_totals["transition_count"] += len(trajectories)
        for trajectory in trajectories:
            reward = self._transition_reward_value(trajectory)
            if reward is not None:
                self._metric_totals["reward_sum"] += reward
                self._metric_totals["reward_count"] += 1
                self._metric_totals["reward_positive_sum"] += reward > 0.0
            done = self._transition_done_value(trajectory)
            if done is not None:
                self._metric_totals["done_sum"] += done
                self._metric_totals["done_count"] += 1

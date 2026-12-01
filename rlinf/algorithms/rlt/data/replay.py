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

from dataclasses import dataclass
from typing import Any

import torch

from rlinf.algorithms.rlt.data.subsampling import (
    expand_env_subsampled_transitions,
)
from rlinf.algorithms.rlt.data.transition import (
    RLT_SUBSTEP_PREFIX,
    resolve_chunk_subsample_stride,
    use_per_step_transition_replay,
)
from rlinf.data.schema.embodied_types import Trajectory
from rlinf.envs.layout import EnvLayout
from rlinf.models.embodiment.prefix_features import PREFIX_OBS_KEYS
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


class RLTReplayService:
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

        collect_trajectory_replay_metrics(
            trajectories, reducer=self._accumulate_metric_totals
        )
        if use_per_step_transition_replay(self.cfg):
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
        if use_per_step_transition_replay(self.cfg):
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
        *,
        exclude_prefixes: tuple[str, ...] = (),
    ) -> dict[str, torch.Tensor]:
        return {
            key: self._row_tensor(value, index)
            for key, value in tensor_dict.items()
            if isinstance(value, torch.Tensor)
            and index < value.shape[0]
            and not any(key.startswith(prefix) for prefix in exclude_prefixes)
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

        chunk_len = int(rewards.shape[-1]) if rewards.dim() >= 2 else 1
        subsample_stride = resolve_chunk_subsample_stride(
            self.cfg, chunk_len=chunk_len
        )
        forward_inputs_flat = flat.get("forward_inputs")
        has_substeps = (
            subsample_stride is not None
            and isinstance(forward_inputs_flat, dict)
            and all(
                f"{RLT_SUBSTEP_PREFIX}{key}" in forward_inputs_flat
                for key in PREFIX_OBS_KEYS
            )
        )
        if has_substeps:
            assert subsample_stride is not None
            return self._subsampled_replay_trajectories(
                trajectory=trajectory,
                flat=flat,
                stride=subsample_stride,
                chunk_len=chunk_len,
                auto_reset=auto_reset,
            )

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
                        forward_inputs,
                        index,
                        exclude_prefixes=(RLT_SUBSTEP_PREFIX,),
                    )

                curr_obs = self._prefix_obs_from_flat_dict(flat, "curr_obs", index)
                if curr_obs is None:
                    raise ValueError(
                        "Prefix transition replay requires curr_obs for recorded "
                        f"transitions, got row index {index}."
                    )
                transition.curr_obs = curr_obs

                # ``_flatten_trajectory`` already strips the initial done slot
                # for every rollout epoch, so ``transition.dones/terminations/
                # truncations`` from ``flat`` are action-aligned for any
                # ``rollout_epoch >= 1``.
                is_done = bool(
                    isinstance(transition.dones, torch.Tensor)
                    and transition.dones.reshape(-1).to(torch.bool).any()
                )
                next_obs = self._prefix_obs_from_flat_dict(flat, "next_obs", index)
                if next_obs is None:
                    if is_done:
                        next_obs = curr_obs
                    else:
                        raise ValueError(
                            "Prefix transition replay requires next_obs for "
                            f"non-terminal transitions, got row index {index}."
                        )
                transition.next_obs = next_obs

                replay_trajectories.append(transition)
                if is_done:
                    completed_episodes += 1
                    if not auto_reset:
                        break

        return replay_trajectories, completed_episodes

    def _subsampled_replay_trajectories(
        self,
        *,
        trajectory: Trajectory,
        flat: dict[str, Any],
        stride: int,
        chunk_len: int,
        auto_reset: bool,
    ) -> tuple[list[Trajectory], int]:
        actions_flat = flat["actions"]
        rewards_flat = flat["rewards"].reshape(-1, chunk_len)
        dones_flat = flat.get("dones")
        terms_flat = flat.get("terminations")
        truncs_flat = flat.get("truncations")
        intv_flat = flat.get("intervene_flags")
        curr_obs_flat = flat["curr_obs"]
        next_obs_flat = flat["next_obs"]
        forward_inputs_flat = flat["forward_inputs"]

        trajectory_length = int(trajectory.actions.shape[0])
        batch_size = int(trajectory.actions.shape[1])
        action_dim = int(actions_flat.reshape(actions_flat.shape[0], chunk_len, -1).shape[-1])
        actions_3d = actions_flat.reshape(-1, chunk_len, action_dim)

        def _done_like(tensor: torch.Tensor | None) -> torch.Tensor:
            if isinstance(tensor, torch.Tensor):
                return tensor.reshape(-1, chunk_len).to(torch.bool)
            return torch.zeros_like(rewards_flat, dtype=torch.bool)

        dones_2d = _done_like(dones_flat)
        terms_2d = _done_like(terms_flat)
        truncs_2d = _done_like(truncs_flat)
        intv_2d = (
            intv_flat.reshape(-1, chunk_len, action_dim).to(torch.bool).any(dim=-1)
            if isinstance(intv_flat, torch.Tensor)
            else None
        )

        replay_trajectories: list[Trajectory] = []
        completed_episodes = 0
        for env_index in range(batch_size):
            indices = [
                step_index * batch_size + env_index
                for step_index in range(trajectory_length)
                if step_index * batch_size + env_index < actions_3d.shape[0]
            ]
            if not indices:
                continue
            idx_tensor = torch.tensor(indices, dtype=torch.long)
            curr_seq = [
                {key: curr_obs_flat[key][idx] for key in PREFIX_OBS_KEYS}
                for idx in indices
            ]
            next_seq = [
                {key: next_obs_flat[key][idx] for key in PREFIX_OBS_KEYS}
                for idx in indices
            ]
            substep_seq = [
                {
                    key: forward_inputs_flat[f"{RLT_SUBSTEP_PREFIX}{key}"][idx]
                    for key in PREFIX_OBS_KEYS
                }
                for idx in indices
            ]
            record_flags = [
                self._flat_record_transition(flat, idx) for idx in indices
            ]
            env_transitions, env_completed = expand_env_subsampled_transitions(
                curr_obs_seq=curr_seq,
                next_obs_seq=next_seq,
                substep_obs_seq=substep_seq,
                actions_seq=actions_3d[idx_tensor],
                rewards_seq=rewards_flat[idx_tensor],
                terminations_seq=terms_2d[idx_tensor],
                truncations_seq=truncs_2d[idx_tensor],
                dones_seq=dones_2d[idx_tensor],
                intervene_flags_seq=(
                    intv_2d[idx_tensor] if intv_2d is not None else None
                ),
                record_flags=record_flags,
                stride=stride,
                chunk_len=chunk_len,
                auto_reset=auto_reset,
                model_weights_id=trajectory.model_weights_id,
                env_name=trajectory.env_name,
            )
            replay_trajectories.extend(env_transitions)
            completed_episodes += env_completed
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

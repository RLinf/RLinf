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

"""Tianji dual-arm joint reach: bring both arms to a target configuration.

The smallest task that exercises the whole path -- compose both arms, read
them, command them, and score the result -- so the Marvin can be brought up
before a manipulation task is written for it.
"""

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from rlinf.robotics.discovery import RobotInfo
from rlinf.scheduler import WorkerInfo

from .base import _NUM_JOINTS, TianjiEnv, TianjiEnvConfig, check_joint_pose


@dataclass
class TianjiReachConfig(TianjiEnvConfig):
    """Configuration for :class:`TianjiReachEnv`."""

    target_joint_qpos: list[float] = field(default_factory=lambda: [0.0] * _NUM_JOINTS)
    """Goal configuration, left arm then right arm, in radians."""

    reward_threshold: float = 0.05
    """Per-joint tolerance in radians. Every joint must be within it."""

    use_dense_reward: bool = False
    """Report the negative joint distance instead of a sparse hit."""

    success_hold_steps: int = 1
    """Consecutive successful steps before the episode terminates."""

    enable_random_reset: bool = False
    """Perturb the rest configuration at the start of each episode."""

    random_joint_noise: float = 0.05
    """Largest per-joint perturbation in radians when randomising."""

    def __post_init__(self) -> None:
        """Validate the target and reward settings against the bounds."""
        super().__post_init__()
        # Every command is clipped to the bounds, so a target outside them
        # would be unreachable.
        check_joint_pose("target_joint_qpos", self.target_joint_qpos, self)
        for name in ("reward_threshold", "random_joint_noise"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"'{name}' must be finite and nonnegative.")
        if self.success_hold_steps < 1:
            raise ValueError("'success_hold_steps' must be at least 1.")


class TianjiReachEnv(TianjiEnv):
    """Reach and hold a target configuration with both arms."""

    def __init__(
        self,
        override_cfg: dict[str, Any],
        worker_info: Optional[WorkerInfo] = None,
        robot_info: "Optional[RobotInfo[Any]]" = None,
        env_idx: int = 0,
    ) -> None:
        config = TianjiReachConfig(**override_cfg)
        self._success_hold_counter = 0
        self._base_reset_qpos = list(config.reset_joint_qpos)
        self._reset_rng = np.random.default_rng()
        super().__init__(config, worker_info, robot_info, env_idx)

    @property
    def task_description(self) -> str:
        """Natural-language task name, for policies that condition on one."""
        return "reach a dual-arm joint configuration"

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset, optionally from a perturbed rest pose.

        An explicit ``seed`` starts a fresh, reproducible noise stream; an
        automatic reset (``seed=None``) draws the next value from it, so a
        seeded run's later resets stay reproducible too.
        """
        self._success_hold_counter = 0
        if self.config.enable_random_reset:
            if seed is not None:
                self._reset_rng = np.random.default_rng(seed)
            noise = self._reset_rng.uniform(
                -self.config.random_joint_noise,
                self.config.random_joint_noise,
                size=_NUM_JOINTS,
            )
            self.config.reset_joint_qpos = list(
                np.clip(
                    np.asarray(self._base_reset_qpos, dtype=float) + noise,
                    self._joint_limit_low,
                    self._joint_limit_high,
                )
            )
        return super().reset(seed=seed, options=options)

    def _score(self, observation: dict[str, Any]) -> tuple[float, bool, dict[str, Any]]:
        measured = np.asarray(observation["state"]["arm_joint_position"], dtype=float)
        distance = np.abs(measured - np.asarray(self.config.target_joint_qpos, float))
        # Success is tracked whatever the reward shaping, so a dense-reward
        # run still terminates on success instead of running to the limit.
        hit = bool(np.all(distance <= self.config.reward_threshold))
        self._success_hold_counter = self._success_hold_counter + 1 if hit else 0
        terminated = self._success_hold_counter >= self.config.success_hold_steps
        if self.config.use_dense_reward:
            reward = float(-np.linalg.norm(distance))
        else:
            reward = 1.0 if hit else 0.0
        return reward, terminated, {"success": hit}

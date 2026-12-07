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

import copy
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .base import FrankaEnv, FrankaEnvConfig, compliance


@dataclass
class DexpnpConfig(FrankaEnvConfig):
    target_ee_pose: np.ndarray = field(default_factory=lambda: np.zeros(6))
    reset_ee_pose: Optional[np.ndarray] = None
    ee_pose_limit_min: Optional[np.ndarray] = None
    ee_pose_limit_max: Optional[np.ndarray] = None
    reset_ee_pose_offset: Optional[list[float]] = None
    ee_pose_limit_min_offset: Optional[list[float]] = None
    ee_pose_limit_max_offset: Optional[list[float]] = None
    compliance_param: dict = field(
        default_factory=lambda: compliance(
            translational_clip_neg_x=0.015,
            translational_clip_neg_y=0.015,
            translational_clip_neg_z=0.015,
            translational_clip_x=0.015,
            translational_clip_y=0.015,
            translational_clip_z=0.015,
        )
    )
    action_scale: np.ndarray = field(default_factory=lambda: np.array([0.03, 0.5, 1.0]))
    reward_threshold: np.ndarray = field(
        default_factory=lambda: np.array([0.01, 0.01, 0.01, 0.2, 0.2, 0.2])
    )
    enable_random_reset: bool = True
    enable_gripper_penalty: bool = False
    step_frequency: float = 5.0
    skip_reset_lift: bool = False

    def __post_init__(self) -> None:
        self.target_ee_pose = np.asarray(self.target_ee_pose, dtype=np.float64)
        self.reset_ee_pose = np.asarray(
            self.reset_ee_pose
            if self.reset_ee_pose is not None
            else self.target_ee_pose
            + np.asarray(
                self.reset_ee_pose_offset
                if self.reset_ee_pose_offset is not None
                else [0.0, 0.0, 0.05, 0.0, 0.0, 0.0],
                dtype=np.float64,
            ),
            dtype=np.float64,
        )
        self.ee_pose_limit_min = np.asarray(
            self.ee_pose_limit_min
            if self.ee_pose_limit_min is not None
            else self.target_ee_pose
            + np.asarray(
                self.ee_pose_limit_min_offset
                if self.ee_pose_limit_min_offset is not None
                else [-0.02, -0.02, -0.02, -0.003, -0.003, -0.003],
                dtype=np.float64,
            ),
            dtype=np.float64,
        )
        self.ee_pose_limit_max = np.asarray(
            self.ee_pose_limit_max
            if self.ee_pose_limit_max is not None
            else self.target_ee_pose
            + np.asarray(
                self.ee_pose_limit_max_offset
                if self.ee_pose_limit_max_offset is not None
                else [0.02, 0.02, 0.1, 0.003, 0.003, 0.003],
                dtype=np.float64,
            ),
            dtype=np.float64,
        )
        self.reward_threshold = np.asarray(self.reward_threshold, dtype=np.float64)
        self.action_scale = np.asarray(self.action_scale, dtype=np.float64)
        self.hand_target_state = np.asarray(self.hand_target_state, dtype=np.float64)
        super().__post_init__()
        self.hand_reset_state = np.asarray(self.hand_reset_state, dtype=np.float64)


class DexpnpEnv(FrankaEnv):
    CONFIG_CLS = DexpnpConfig

    @property
    def task_description(self) -> str:
        return "pick up the toy and place it onto the plate"

    def go_to_rest(self, joint_reset: bool = False) -> None:
        """Release the end-effector, optionally lift clear, and move to rest."""
        if self._is_hand:
            self._end_effector_action(self.config.hand_reset_state)
        else:
            self._end_effector_action(np.array([1.0]))
        self._franka_state = self._read_robot()
        self._move_action(self._franka_state.tcp_pose)

        if not self.config.skip_reset_lift:
            self._franka_state = self._read_robot()
            # Lift clear of the slot before returning to rest.
            reset_pose = copy.deepcopy(self._franka_state.tcp_pose)
            reset_pose[2] += 0.03
            time.sleep(5)
            self._interpolate_move(reset_pose, timeout=1)
            time.sleep(2)
            reset_pose[2] += 0.02
            self._interpolate_move(reset_pose, timeout=1)

        super().go_to_rest(joint_reset)

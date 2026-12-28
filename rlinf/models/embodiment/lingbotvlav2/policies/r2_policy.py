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

"""Robbyant R2 observation/action I/O adapter for LingBot-VLA 2.0."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from rlinf.models.embodiment.lingbotvlav2.policies.base import (
    GenericRobotIOAdapter,
    RobotConfigSchema,
    resolve_extra_view_order,
)

_R2_ARM_DOF = 7
_R2_TCP_DIM = 6
_R2_BASE_STATE_DIM = 6  # base_pose (3) + base_velocity (3)
_R2_BASE_ACTION_DIM = 3  # [vx, vy, wz]
_R2_DEFAULT_CAMERAS = ("head", "wrist_left", "wrist_right")
_EE_DIMS = {"gripper": 1, "hand": 6, "none": 0}


class R2RobotIOAdapter(GenericRobotIOAdapter):
    """Translate Robbyant R2 observations and actions across base/arm/EE variants.

    ``RealWorldEnv._wrap_obs`` flattens ``R2Env._read_state()`` in alphabetical
    key order:

    - ``enable_base=True``: ``[arm(7*A), base_pose(3), base_vel(3), ee(E*A), tcp(6*A)]``
      (34-D for dual arms + grippers).
    - ``enable_base=False``: ``[arm(7*A), ee(E*A), tcp(6*A)]``
      (28-D for dual arms + grippers, shifting ``gripper_position`` left by 6).

    This adapter maps both live R2 layouts (and offline 16-D/34-D replay
    datasets) into ``robot_config_path``'s expected state layout, maps camera
    views by explicit ``camera_names`` order, and appends zero base-velocity
    channels only when ``enable_base=True``.
    """

    def __init__(
        self,
        schema: RobotConfigSchema,
        *,
        env_action_dim: int,
        image_size: int,
        camera_names: Sequence[str] | None = None,
        active_arms: Sequence[str] = ("left", "right"),
        end_effector_type: str = "gripper",
        enable_base: bool = True,
    ) -> None:
        arms = tuple(str(side) for side in active_arms)
        if not arms or any(side not in ("left", "right") for side in arms):
            raise ValueError(
                "R2 active_arms must be a non-empty subset of ('left', 'right'), "
                f"got {list(arms)}."
            )
        if len(set(arms)) != len(arms):
            raise ValueError(f"R2 active_arms must not repeat sides, got {list(arms)}.")
        if end_effector_type not in _EE_DIMS:
            raise ValueError(
                f"R2 end_effector_type must be one of {sorted(_EE_DIMS)}, "
                f"got {end_effector_type!r}."
            )

        self.schema = schema
        self.image_size = int(image_size)
        self.active_arms = arms
        self.end_effector_type = end_effector_type
        self.enable_base = bool(enable_base)

        num_arms = len(arms)
        self.arm_dim = _R2_ARM_DOF * num_arms
        self.ee_dim_per_arm = _EE_DIMS[end_effector_type]
        self.ee_dim = self.ee_dim_per_arm * num_arms
        self.tcp_dim = _R2_TCP_DIM * num_arms
        self.base_state_dim = _R2_BASE_STATE_DIM if self.enable_base else 0
        self.base_action_dim = _R2_BASE_ACTION_DIM if self.enable_base else 0

        self.live_env_state_dim = (
            self.arm_dim + self.base_state_dim + self.ee_dim + self.tcp_dim
        )
        self.canonical_full_state_dim = (
            self.arm_dim + _R2_BASE_STATE_DIM + self.ee_dim + self.tcp_dim
        )
        expected_decoded = (_R2_ARM_DOF + self.ee_dim_per_arm) * num_arms
        self.decoded_action_dim = (
            int(schema.decoded_action_dim)
            if schema.decoded_action_dim > 0
            else expected_decoded
        )
        if self.decoded_action_dim != expected_decoded:
            raise ValueError(
                f"R2 robot_config_path decodes {self.decoded_action_dim} action dims, "
                f"but active_arms={list(arms)} and end_effector_type="
                f"{end_effector_type!r} require {expected_decoded}."
            )

        self.env_action_dim = int(env_action_dim)
        expected_env_action = self.decoded_action_dim + self.base_action_dim
        if self.env_action_dim != expected_env_action:
            raise ValueError(
                f"R2 action_dim={self.env_action_dim} does not match "
                f"decoded_action_dim ({self.decoded_action_dim}) + base_action_dim "
                f"({self.base_action_dim}) = {expected_env_action} "
                f"(enable_base={self.enable_base})."
            )

        resolved_cameras = camera_names
        if resolved_cameras is None and len(schema.camera_columns) == len(
            _R2_DEFAULT_CAMERAS
        ):
            resolved_cameras = _R2_DEFAULT_CAMERAS
        self.camera_names, self._extra_view_order = resolve_extra_view_order(
            len(schema.camera_columns), resolved_cameras
        )

    def _interleave_arm_and_ee(
        self, arms: torch.Tensor, ee: torch.Tensor
    ) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for idx in range(len(self.active_arms)):
            arm_slice = arms[:, idx * _R2_ARM_DOF : (idx + 1) * _R2_ARM_DOF]
            parts.append(arm_slice)
            if self.ee_dim_per_arm > 0:
                ee_slice = ee[
                    :, idx * self.ee_dim_per_arm : (idx + 1) * self.ee_dim_per_arm
                ]
                parts.append(ee_slice)
        return torch.cat(parts, dim=-1)

    def _translate_states(self, states: torch.Tensor) -> torch.Tensor:
        if states.ndim != 2:
            raise ValueError(
                f"Expected 2-D R2 states [batch, dim], got {tuple(states.shape)}."
            )
        width = states.shape[-1]
        interleaved_dim = self.arm_dim + self.ee_dim

        # Live R2Env observation (e.g. 34-D with base or 28-D without base).
        if width == self.live_env_state_dim:
            if self.schema.min_state_dim == interleaved_dim:
                arms = states[:, : self.arm_dim]
                ee_start = self.arm_dim + self.base_state_dim
                ee = states[:, ee_start : ee_start + self.ee_dim]
                return self._interleave_arm_and_ee(arms, ee)
            if not self.enable_base and self.schema.min_state_dim > interleaved_dim:
                zeros = states.new_zeros((len(states), _R2_BASE_STATE_DIM))
                return torch.cat(
                    (states[:, : self.arm_dim], zeros, states[:, self.arm_dim :]),
                    dim=-1,
                )
            return states

        # Offline dataset replay already matching robot_config_path's raw schema
        # (e.g. 16-D interleaved simulation parquet or 34-D real-robot parquet).
        if (
            self.schema.min_state_dim > 0
            and width >= self.schema.min_state_dim
            and width in {interleaved_dim, self.canonical_full_state_dim}
        ):
            return states

        raise ValueError(
            f"Expected R2 states of width {self.live_env_state_dim} "
            f"(live R2 with enable_base={self.enable_base}) or matching "
            f"robot_config_path (min_state_dim={self.schema.min_state_dim}), "
            f"got {tuple(states.shape)}."
        )

    def format_env_action(self, decoded_actions: torch.Tensor) -> torch.Tensor:
        """Append zero base-velocity channels when ``enable_base=True``."""
        if decoded_actions.shape[-1] != self.decoded_action_dim:
            raise ValueError(
                f"Expected decoded R2 action width {self.decoded_action_dim}, "
                f"got {tuple(decoded_actions.shape)}."
            )
        if self.base_action_dim:
            return F.pad(decoded_actions, (0, self.base_action_dim))
        return decoded_actions

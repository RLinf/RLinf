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

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

from rlinf.robotics.actions import ActionKind, ActionPart


class GripperCloseEnv(gym.ActionWrapper):
    """Remove the gripper action and keep the gripper closed."""

    #: Environment configuration flag that enables this wrapper.
    CONFIG_FLAG = "no_gripper"
    CONFIG_DEFAULT = True

    @classmethod
    def applies_to(cls, env: gym.Env) -> bool:
        """Return whether the env uses a one-axis gripper action."""
        parts = env.get_wrapper_attr("action_parts")()
        return (
            env.action_space.shape == (7,)
            and bool(parts)
            and parts[-1].kind is ActionKind.GRIPPER
            and parts[-1].width == 1
            and sum(part.width for part in parts[:-1]) == 6
            and all(part.kind is not ActionKind.GRIPPER for part in parts[:-1])
        )

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        ub = self.env.action_space
        assert ub.shape == (7,)
        self.action_space = Box(ub.low[:6], ub.high[:6])

    def action_parts(self) -> tuple[ActionPart, ...]:
        """Return the wrapped action parts without the end effector."""
        return tuple(
            part
            for part in self.env.get_wrapper_attr("action_parts")()
            if part.kind is not ActionKind.GRIPPER
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        new_action = np.zeros((7,), dtype=np.float32)
        new_action[:6] = action.copy()
        return new_action

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        new_action = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        # Report applied actions in the wrapper's six-value action space.
        for key in ("intervene_action", "executed_action"):
            if key in info:
                info[key] = np.asarray(info[key])[:6]
        return obs, rew, done, truncated, info

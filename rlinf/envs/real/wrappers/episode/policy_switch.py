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

from typing import Any, SupportsFloat

from gymnasium.core import ActType, ObsType

from .session import KeyboardSession


class KeyboardRLTPolicySwitchWrapper(KeyboardSession):
    """Press ``b`` to enter the RLT critical phase."""

    _rlt_switch_flags = False

    @property
    def rlt_switch_flags(self) -> bool:
        """Return whether the Stage2 actor is active."""
        return self._rlt_switch_flags

    def begin_episode(self) -> None:
        """Restore the Stage1 policy at the start of an episode."""
        self._rlt_switch_flags = False

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        event: str | None = None
        for key in self.presses():
            if key == "b":
                if not self._rlt_switch_flags:
                    event = "enter_actor"
                    self._rlt_switch_flags = True
                    self.log(
                        "Pedal 'b' pressed; entered RLT critical phase "
                        "(recording active; Stage2 takes over once warmup completes)."
                    )
                else:
                    event = "actor_already_active"

        info["rlt_switch_flags"] = self._rlt_switch_flags
        info["rlt_policy_switch_event"] = event
        return obs, reward, terminated, truncated, info


class KeyboardRLTPolicySwitchRewardWrapper(KeyboardRLTPolicySwitchWrapper):
    """Combined RLT pedal/keyboard wrapper: critical-phase switch + sparse label.

    Follows the RLT paper's operator supervision loop using a single keyboard or
    3-pedal device without key conflicts:
    - ``b``: enter the critical phase (switch rollout to the Stage 2 actor)
    - ``c``: terminate episode with sparse success reward (``+1.0``)
    - ``a``: terminate episode with sparse failure reward (default ``0.0``)
    """

    def __init__(
        self,
        env: Any,
        *,
        device: str | None = None,
        success_reward: float = 1.0,
        failure_reward: float = 0.0,
        override_non_terminal_reward: bool = True,
    ) -> None:
        super().__init__(env, device=device)
        self.success_reward = float(success_reward)
        self.failure_reward = float(failure_reward)
        self.override_non_terminal_reward = bool(override_non_terminal_reward)

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        event: str | None = None
        labeled_terminal = False
        for key in self.presses():
            if key == "b":
                if not self._rlt_switch_flags:
                    event = "enter_actor"
                    self._rlt_switch_flags = True
                    self.log(
                        "Pedal 'b' pressed; entered RLT critical phase "
                        "(recording active; Stage2 takes over once warmup completes)."
                    )
                else:
                    event = "actor_already_active"
            elif key == "c":
                reward = self.success_reward
                terminated = True
                labeled_terminal = True
                event = "success"
                self.log(
                    "Key 'c' pressed; terminating RLT episode as success (r=%s).",
                    self.success_reward,
                )
            elif key == "a":
                reward = self.failure_reward
                terminated = True
                labeled_terminal = True
                event = "failure"
                self.log(
                    "Key 'a' pressed; terminating RLT episode as failure (r=%s).",
                    self.failure_reward,
                )

        if not labeled_terminal and self.override_non_terminal_reward:
            reward = 0.0

        info["rlt_switch_flags"] = self._rlt_switch_flags
        info["rlt_policy_switch_event"] = event
        return obs, reward, terminated, truncated, info

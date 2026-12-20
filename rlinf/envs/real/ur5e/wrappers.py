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

"""UR5e online HG-DAgger episode controls."""

from typing import Any, SupportsFloat

import numpy as np
from gymnasium import Env
from gymnasium.core import ActType, ObsType

from rlinf.envs.real.wrappers.episode.eval_control import KeyboardEvalControlWrapper
from rlinf.robotics.parts.teleop.spacemouse import SpaceMouse


class UR5eDaggerControl(KeyboardEvalControlWrapper):
    """Use SpaceMouse takeover only during a keyboard-started rollout."""

    _idle_chunk = False

    def __init__(self, env: Env, *, device: str | None = None) -> None:
        devices = env.get_wrapper_attr("device").group.devices
        if (
            len(devices) != 1
            or not isinstance(devices[0], SpaceMouse)
            or not devices[0].toggle_intervention
        ):
            raise ValueError(
                "UR5e takeover requires one SpaceMouse with toggle_intervention=true."
            )
        self._spacemouse = devices[0]
        super().__init__(env, device=device, wait_for_reset_after_outcome=True)

    def _hold_fn(self) -> None:
        # While waiting for A, leave the arm at home and ignore puck motion.
        return None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Poll for A in idle chunks so operator waits never block the reset RPC."""
        _, info = self._reset_to_idle(seed=seed, options=options)
        self.log("Arm homed. Press USB-keyboard 'a' to start the rollout.")
        return self._idle_response(event=None)[0], info

    def smooth_intervention_active(self) -> bool:
        """Skip inference while idle or under operator control."""
        return not self._running or self._spacemouse.smooth_intervention_active()

    def on_action_chunk_begin(self) -> None:
        """Apply fresh policy actions only to a chunk started after confirmation."""
        self._idle_chunk = not self._running
        self.env.get_wrapper_attr("on_action_chunk_begin")()

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Keep idle frames out of the episode and ignore a completed chunk's tail."""
        if self._idle_chunk and self._running:
            obs, reward, terminated, truncated, info = self._idle_response(event=None)
        else:
            obs, reward, terminated, truncated, info = super().step(action)
        if self._idle_chunk:
            if info.get("eval_event") == "start":
                self._spacemouse.clear_intervention()
                self.log("Key 'a' pressed; starting rollout.")
            info["pre_record"] = True
        if info.pop("action_suppressed", False):
            info["executed_action"] = np.zeros_like(action)
        if terminated:
            info["end_action_chunk"] = True
        return obs, reward, terminated, truncated, info

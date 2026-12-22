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

import time
from copy import deepcopy
from typing import Any, SupportsFloat

import numpy as np
from gymnasium import Env
from gymnasium.core import ActType, ObsType

from rlinf.envs.real.wrappers.episode.session import KeyboardSession


class UR5eDaggerControl(KeyboardSession):
    """Gate UR5e online rollouts with the keyboard and SpaceMouse."""

    def __init__(self, env: Env, *, device: str | None = None) -> None:
        (self._spacemouse,) = env.get_wrapper_attr("device").group.devices
        super().__init__(env, device=device)
        self._running = False
        self._idle_chunk = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Home without blocking the reset RPC on operator confirmation."""
        self._idle_obs, info = self.env.reset(seed=seed, options=options)
        self.drain()
        self._idle_chunk = False
        self._running = False
        self.log("Arm homed. Press USB-keyboard 'a' to start the rollout.")
        # Outer pose transforms modify the returned state in place.
        return deepcopy(self._idle_obs), info

    def smooth_intervention_active(self) -> bool:
        """Skip inference while idle or under operator control."""
        if not self._running:
            return True
        previous, active = self._spacemouse.poll_intervention()
        if previous and not active:
            # At a chunk boundary no zero delta reaches the servo before inference.
            self.env.unwrapped.hold_measured_pose()
        return active

    def on_action_chunk_begin(self) -> None:
        """Start the policy on fresh observations after confirmation."""
        self._idle_chunk = not self._running
        self.env.get_wrapper_attr("on_action_chunk_begin")()

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """End before dispatch for queued outcomes, or after an action already sent."""
        if not self._running:
            time.sleep(0.05)
        # A press while idle must not debounce the same key after rollout starts.
        keys = set(self.listener.pop_pressed_keys())
        outcome = keys & {"b", "c"}
        if not self._running or (self._idle_chunk and not outcome):
            if not self._running and "a" in keys and not outcome:
                self._spacemouse.on_reset()
                self._idle_obs = self.env.unwrapped.observe()
                self._running = True
                self.log("Key 'a' pressed. Starting rollout.")
            return deepcopy(self._idle_obs), 0.0, False, False, {"pre_record": True}

        if outcome:
            info = {"pre_record": True}
        else:
            obs, _, _, _, info = self.env.step(action)
            if info.pop("action_suppressed", False):
                info["executed_action"] = np.zeros_like(action)
            outcome = set(self.listener.pop_pressed_keys()) & {"b", "c"}
            if not outcome:
                return obs, 0.0, False, False, info

        self._running = False
        self.env.unwrapped.hold_measured_pose()
        success = "b" not in outcome
        info.update(success=success, end_action_chunk=True)
        self.log("Rollout ended with %s.", "success" if success else "failure")
        return self.env.unwrapped.observe(), float(success), True, False, info

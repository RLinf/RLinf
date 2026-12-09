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

"""PICO demonstration boundaries for the native Tianji receiver."""

from typing import Any, SupportsFloat

import gymnasium as gym


class TianjiPicoEpisode(gym.Wrapper):
    """Track recording separately from live control using the station's PICO reader."""

    def __init__(
        self,
        env: gym.Env,
        *,
        max_record_steps: int | None,
        start_button: str = "X",
        success_button: str = "X",
        failure_button: str | None = None,
        return_button: str | None = None,
    ) -> None:
        super().__init__(env)
        self._poll_buttons = env.get_wrapper_attr("poll_episode_buttons")
        self.start_button = start_button
        self.success_button = success_button
        self.failure_button = failure_button
        if return_button is not None and return_button in (
            start_button,
            success_button,
            failure_button,
        ):
            raise ValueError(
                "The Tianji front-return button must be distinct from the recording buttons"
            )
        self.return_button = return_button
        self._recording = False
        self._between_takes = False
        self._pending_return_epoch: int | None = None
        self.max_record_steps = max_record_steps
        self._record_steps = 0

    def _drain_presses(self) -> list[str]:
        epoch, presses = self._poll_buttons()
        if self._pending_return_epoch != epoch:
            self._pending_return_epoch = None
        if self._between_takes and self.return_button in presses:
            # reset() also drains the queue just after saving. Retain an A tap
            # in that interval; actual motion is only allowed on a preview step.
            self._pending_return_epoch = epoch
        return presses

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Begin a live preview with a new clutch anchor and no recording."""
        self._record_steps = 0
        self._recording = False
        self._drain_presses()
        return self.env.reset(seed=seed, options=options)

    def step(
        self, action: Any
    ) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Apply live targets throughout preview; save only a completed marked take."""
        if not self._recording:
            presses = self._drain_presses()
            if self._pending_return_epoch is not None:
                self.env.get_wrapper_attr("return_to_front")()
                # Discard in-motion presses and rebuild the teleop anchors.
                self.env.reset()
                self._drain_presses()
                self._pending_return_epoch = None
                presses = []
            obs, reward, terminated, truncated, info = self.env.step(action)
            self._recording = self.start_button in presses
            if self._recording:
                self._between_takes = False
            event = "start" if self._recording else None
            info.update(
                pre_record=True,
                record_reset=self._recording,
                keyboard_phase="rec" if self._recording else "pre",
                keyboard_event=event,
                pico_episode_event=event,
            )
            return obs, reward, terminated, truncated, info

        obs, reward, _, _, info = self.env.step(action)
        self._record_steps += 1
        event = None
        for button in self._drain_presses():
            if button == self.success_button:
                event = "end_success"
                reward = 1.0
                self._between_takes = True
                info.update(success=True, manual_done=True)
                break
            if button == self.failure_button:
                event = "end_failure"
                reward = 0.0
                info["episode_discarded"] = True
                break

        terminated = event is not None
        truncated = (
            not terminated
            and self.max_record_steps is not None
            and self._record_steps >= self.max_record_steps
        )
        if truncated:
            event = "timeout"
            info["episode_discarded"] = True
        self._recording = not (terminated or truncated)
        info.update(
            pre_record=False,
            record_reset=False,
            keyboard_phase="rec",
            keyboard_event=event,
            pico_episode_event=event,
        )
        return obs, reward, terminated, truncated, info

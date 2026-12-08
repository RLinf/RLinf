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

"""PICO recording controls for a Tianji station in live preview."""

from typing import Any, SupportsFloat

import gymnasium as gym


class TianjiPicoEpisode(gym.Wrapper):
    """X starts or saves a take. A returns to the preset between saved takes."""

    def __init__(self, env: gym.Env, *, max_record_steps: int | None) -> None:
        super().__init__(env)
        (self._pico,) = env.get_wrapper_attr("device").group.devices
        self._max_record_steps = max_record_steps
        self._record_steps: int | None = None
        self._between_takes = False
        self._pending_return_epoch: int | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        self._record_steps = None
        epoch, presses = self._pico.poll_episode_buttons()
        # Keep an A tap made after saving, while the collector was resetting.
        self._pending_return_epoch = (
            epoch if self._between_takes and "A" in presses else None
        )
        return self.env.reset(seed=seed, options=options)

    def _preview_buttons(self) -> list[str]:
        epoch, presses = self._pico.poll_episode_buttons()
        if (
            self._between_takes
            and epoch is not None
            and ("A" in presses or epoch == self._pending_return_epoch)
        ):
            self.env.get_wrapper_attr("return_to_front")()
            self.env.reset()
            # Discard button edges accumulated during the return motion.
            self._pico.poll_episode_buttons()
            presses = []
        self._pending_return_epoch = None
        return presses

    def step(
        self, action: Any
    ) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        preview = self._record_steps is None
        if preview:
            presses = self._preview_buttons()
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not preview:
            # Include a save press received during the last action of the take.
            _, presses = self._pico.poll_episode_buttons()
        info["pre_record"] = preview
        if "X" in presses:
            if preview:
                self._record_steps = 0
                self._between_takes = False
                info.update(record_reset=True, keyboard_event="start")
            else:
                self._record_steps = None
                self._between_takes = True
                reward, terminated = 1.0, True
                info.update(
                    success=True, manual_done=True, keyboard_event="end_success"
                )
        elif self._record_steps is not None:
            self._record_steps += 1
            if (
                self._max_record_steps is not None
                and self._record_steps >= self._max_record_steps
            ):
                self._record_steps = None
                truncated = True
                info.update(episode_discarded=True, keyboard_event="timeout")

        return obs, reward, terminated, truncated, info

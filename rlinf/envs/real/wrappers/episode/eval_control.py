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
"""Evdev-gated wrapper for autonomous policy eval.

The device is the USB keyboard or pedal named by ``keyboard_device``.
``a`` starts a rollout from idle; ``c`` ends with reward=1 ("success");
``b`` ends with reward=0 ("failure"). On end, returns ``terminated=True``
so the outer ``auto_reset`` can return the robot home.
"""

import time
from collections.abc import Iterator
from typing import Any, Optional, SupportsFloat

from gymnasium.core import ActType, ObsType

from rlinf.utils.nested_dict_process import copy_dict_tensor

from .session import KeyboardSession


class KeyboardEvalControlWrapper(KeyboardSession):
    """Evdev start/stop for autonomous policy eval rollouts."""

    IDLE_POLL_S = 0.05
    WAIT_HEARTBEAT_S = 10.0
    _running = False
    _last_obs: Any = None
    _pending_outcome: str | None = None

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ) -> tuple[Any, dict[str, Any]]:
        # Reset first, then wait for explicit operator confirmation.
        obs, info = self.env.reset(seed=seed, options=options)
        # The device timestamps key presses before the listener thread queues them.
        homed_at = time.time()
        self._last_press.clear()
        self._last_obs = obs
        # Emit a heartbeat while the homed robot waits for the start signal.
        if self._hold_fn() is not None:
            self.log(
                "Arms homed and idle. Hold Pico grip to move an arm. "
                "Press USB-keyboard 'a' to start the policy rollout."
            )
        else:
            self.log(
                "Arms homed and idle. "
                "Press USB-keyboard 'a' to start the policy rollout."
            )
        last_heartbeat = time.monotonic()
        while True:
            # The wait used to only sleep, so Pico (applied inside step)
            # could not move the arms until 'a'. Step a hold pose each poll;
            # an active grip replaces it.
            obs, info = self._idle_env_step(obs, info)
            now = time.monotonic()
            if now - last_heartbeat >= self.WAIT_HEARTBEAT_S:
                last_heartbeat = now
                self.log("Still waiting for USB-keyboard 'a' to start the rollout...")
            if self._start_rollout(
                iter(self.listener.pop_pressed_keys(since=homed_at))
            ):
                self.log("Key 'a' pressed; starting rollout.")
                return self._observation(), info

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        if not self._running:
            # Same as the reset wait: keep Pico live until 'a'.
            self._idle_env_step(self._last_obs, {})
            started = self._start_rollout(self.presses())
            return self._idle_response(event="start" if started else None)

        key = self._pending_outcome or self._outcome_key(self.presses())
        info = {}
        if key is None:
            self._last_obs, reward, _, _, info = self.env.step(action)
            key = self._outcome_key(self.presses())
            if key is None:
                info.update(eval_phase="rec", eval_result=None)
                return self._observation(), reward, False, False, info

        success = key == "c"
        result = "success" if success else "failure"
        self._running = False
        self._pending_outcome = None
        info.update(success=success, eval_phase="pre", eval_result=result)
        self.log("Key '%s': %s.", key, result)
        return self._observation(), float(success), True, False, info

    def _start_rollout(self, keys: Iterator[str]) -> bool:
        """Consume the start press and retain any outcome that follows it."""
        if "a" not in keys:
            return False
        self._pending_outcome = self._outcome_key(keys)
        self._reset_inner_counters()
        self._running = True
        return True

    @staticmethod
    def _outcome_key(keys: Iterator[str]) -> str | None:
        return next((key for key in keys if key in ("b", "c")), None)

    def _observation(self) -> Any:
        # Outer pose wrappers replace state fields in place; keep the cached raw pose.
        if isinstance(self._last_obs, dict):
            return copy_dict_tensor(self._last_obs)
        return self._last_obs

    def _hold_fn(self) -> Any:
        env = self.env
        try:
            hold = env.get_wrapper_attr("get_hold_action")
        except AttributeError:
            hold = getattr(env, "get_hold_action", None)
        return hold if callable(hold) else None

    def _reset_inner_counters(self) -> None:
        """Clear step and reward counters advanced during pre-rollout jogging."""
        unwrapped = getattr(self.env, "unwrapped", self.env)
        if hasattr(unwrapped, "_num_steps"):
            unwrapped._num_steps = 0
        if hasattr(unwrapped, "_success_hold_counter"):
            unwrapped._success_hold_counter = 0

    def _idle_env_step(
        self, obs: Any, info: dict[str, Any]
    ) -> tuple[Any, dict[str, Any]]:
        """Step a hold pose when the inner env can produce one.

        Absolute TCP treats a zero action as the origin. A missing
        ``get_hold_action``, or one that raises ``AttributeError`` because the
        device commands deltas, sleeps so the robot stays at the reset pose.
        """
        hold = self._hold_fn()
        if hold is None:
            time.sleep(self.IDLE_POLL_S)
            return obs, info
        try:
            hold_action = hold()
        except AttributeError:
            time.sleep(self.IDLE_POLL_S)
            return obs, info
        started = time.monotonic()
        obs, _, _, _, stepped_info = self.env.step(hold_action)
        self._last_obs = obs
        elapsed = time.monotonic() - started
        if elapsed < self.IDLE_POLL_S:
            time.sleep(self.IDLE_POLL_S - elapsed)
        return obs, stepped_info if isinstance(stepped_info, dict) else {}

    def _idle_response(
        self, event: str | None
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        info = {"eval_phase": "pre", "eval_event": event, "eval_result": None}
        return self._observation(), 0.0, False, False, info

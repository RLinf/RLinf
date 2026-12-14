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

"""SO-101-specific episode controls for leader-follower collection."""

from __future__ import annotations

import math
import threading
import time
from contextlib import nullcontext
from typing import Any, Iterator, SupportsFloat

import numpy as np
from gymnasium import Env
from gymnasium.core import ActType, ObsType

from rlinf.envs.real.wrappers.episode.start_end import KeyboardStartEndWrapper
from rlinf.envs.real.wrappers.teleop.intervention import TeleopIntervention


class SO101StartEndWrapper(KeyboardStartEndWrapper):
    """Collect SO-101 demonstrations with explicit leader handover."""

    LOG_PREFIX = "[SO-101]"

    def _teleop_attr(self, name: str) -> Any:
        """Return an optional lifecycle hook from the SO-101 leader."""
        try:
            composed = self.env.get_wrapper_attr("device")
        except AttributeError:
            return None
        for device in getattr(composed.group, "devices", ()):
            hook = getattr(device, name, None)
            if hook is not None:
                return hook
        return None

    def _teleop_context(self) -> dict[str, Any]:
        """Build the context expected by the leader lifecycle hooks."""
        try:
            composed = self.env.get_wrapper_attr("device")
        except AttributeError:
            return {}
        context = composed.context_from(self.env)
        # The minimal PR leaves the common ComposedTeleop context unchanged.
        # Collect reset targets through SO-101's own environment getters so
        # the leader can synchronize its reset without widening that API.
        for key in (
            "reset_joint_positions",
            "reset_gripper_position",
            "reset_duration",
            "reset_joint_speed",
        ):
            try:
                getter = self.env.get_wrapper_attr(f"get_{key}")
            except AttributeError:
                continue
            if callable(getter):
                context[key] = getter()
        return context

    def _countdown(self, message: str, seconds: float) -> None:
        """Give the operator time to change hand position safely."""
        deadline = time.monotonic() + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.log("%s: %d", message, math.ceil(remaining))
            time.sleep(min(1.0, remaining))

    def _hold_before_reset(self, *, wait_for_operator: bool = True) -> None:
        """Reapply leader torque and wait before reset or park."""
        hold = self._teleop_attr("hold_for_reset")
        if hold is not None:
            hold(self._teleop_context())
        seconds = self._teleop_attr("manual_start_hold_seconds")
        if seconds is None:
            return
        seconds = float(seconds)
        if seconds < 0 or not math.isfinite(seconds):
            raise ValueError("manual_start_hold_seconds must be finite and nonnegative")
        if seconds and wait_for_operator:
            self._countdown("Keep hands clear; reset starts in", seconds)

    def _countdown_before_manual(self) -> None:
        """Wait for the configured preparation interval before manual control."""
        seconds = self._teleop_attr("manual_start_hold_seconds")
        if seconds is None:
            return
        seconds = float(seconds)
        if seconds < 0 or not math.isfinite(seconds):
            raise ValueError("manual_start_hold_seconds must be finite and nonnegative")
        if seconds:
            self._countdown("Manual control starts in", seconds)

    def before_recording_start(self) -> None:
        """Release the leader after the handover countdown."""
        self._countdown_before_manual()
        release = self._teleop_attr("release_for_manual")
        if release is not None:
            release(self._teleop_context())

    def before_recording_abort(self) -> None:
        """Hold the leader before the runner resets the discarded episode."""
        self._hold_before_reset()

    def before_recording_success(self) -> None:
        """Hold the leader before the runner resets the saved episode."""
        self._hold_before_reset()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Reset leader and follower together before the next episode."""
        prepare_target = getattr(self.env.unwrapped, "prepared_reset_target", None)
        target_context = prepare_target(seed) if prepare_target else nullcontext()
        with target_context:
            prepare_hook = self._teleop_attr("prepare_reset")
            abort = self._teleop_attr("abort_reset")
            context = self._teleop_context()
            errors: list[BaseException] = []
            reset_thread: threading.Thread | None = None
            completed = False

            def prepare_leader() -> None:
                try:
                    prepare_hook(context)
                except BaseException as error:  # noqa: BLE001
                    errors.append(error)

            try:
                if prepare_hook is not None:
                    reset_thread = threading.Thread(
                        target=prepare_leader, name="so101-leader-reset", daemon=True
                    )
                    reset_thread.start()
                result = super().reset(seed=seed, options=options)
                if reset_thread is not None:
                    reset_thread.join()
                if errors:
                    raise errors[-1]
                completed = True
                return result
            finally:
                if reset_thread is not None:
                    reset_thread.join()
                if not completed and abort is not None:
                    abort(context)

    def _step_with_hold(
        self, action: ActType, *, hold: bool
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Step explicit holds without inner teleop arbitration."""
        if hold and isinstance(self.env, TeleopIntervention):
            self.env.device.before_step(self.env)
            return self.env.env.step(action)
        return self.env.step(action)

    def _hold_action(self, action: ActType) -> ActType:
        """Use the follower pose while the absolute-position leader is idle."""
        try:
            hold = self.env.get_wrapper_attr("get_hold_action")
        except AttributeError:
            return action
        try:
            return hold(action)
        except AttributeError:
            return action

    def _abort_allowed(self) -> bool:
        return time.monotonic() - self._recording_since >= self.ABORT_LOCKOUT_S

    def _record_hold(self, info: dict[str, Any], action: ActType) -> None:
        """Store the executed hold in the offline demonstration."""
        info["intervene_action"] = action
        info["intervene_flag"] = np.ones(1, dtype=bool)

    def _begin_action_step(self) -> list[str]:
        return list(self.presses())

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Handle SO-101 handover before the wrapped environment steps."""
        pressed = self._begin_action_step()
        started = "a" in pressed and not self._recording
        aborted = "a" in pressed and self._recording and self._abort_allowed()
        if started:
            self.before_recording_start()
            self._recording = True
            self._recording_since = time.monotonic()
        elif aborted:
            self.before_recording_abort()
            self._recording = False
            self._recording_since = -math.inf

        # Abort wins when both keys arrive in one poll; never save an episode
        # after the operator explicitly discarded it.
        success = "c" in pressed and self._recording and not aborted
        if success:
            # Stop accepting leader actions before the terminal transition.
            self.before_recording_success()

        hold = not self._recording or started or aborted or success
        if hold:
            action = self._hold_action(action)

        obs, reward, terminated, truncated, info = self._step_with_hold(
            action, hold=hold
        )
        # Collection success comes from the operator's terminal key, not the
        # reach task's joint-distance reward.
        reward = 0.0
        idle_hold_action = info.pop("so101_idle_hold_action", None)
        if hold:
            self._record_hold(info, action)
        elif self._recording and idle_hold_action is not None:
            info["intervene_action"] = idle_hold_action
            info["intervene_flag"] = np.ones(1, dtype=bool)
        terminated = aborted
        truncated = False
        record_reset = False
        segment_advance = False
        event: str | None = None

        if started:
            event = "start"
            record_reset = True
            self._recording_since = time.monotonic()
            self._last_segment_ts = -math.inf
        elif aborted:
            event = "abort"
            record_reset = True
            self._last_segment_ts = -math.inf

        for key in pressed:
            if key == "a":
                if aborted:
                    reward = 0.0
                elif not self._recording and not started:
                    event = "abort"
                    self._recording = False
                    self._recording_since = -math.inf
                    record_reset = True
                    self._last_segment_ts = -math.inf
                    terminated = True
                    reward = 0.0
            elif key == "b" and self._recording:
                now = time.monotonic()
                if now - self._last_segment_ts >= self.SEGMENT_DEBOUNCE_S:
                    event = "segment"
                    segment_advance = True
                    self._last_segment_ts = now
            elif key == "c" and success:
                event = "end_success"
                reward = 1.0
                terminated = True
                info["success"] = True
                break

        if success:
            self._recording = False
            self._recording_since = -math.inf
            self._last_segment_ts = -math.inf

        info["pre_record"] = not self._recording and event != "end_success"
        info["episode_discarded"] = bool(event == "abort")
        info["record_reset"] = record_reset
        info["keyboard_phase"] = (
            "rec" if self._recording or event == "end_success" else "pre"
        )
        info["keyboard_event"] = event
        info["segment_advance"] = segment_advance
        return obs, reward, terminated, truncated, info


class SO101HGDAggerWrapper(SO101StartEndWrapper):
    """Switch SO-101 control between policy and leader at action-step boundaries."""

    def __init__(self, env: Env) -> None:
        """Initialize policy-owned control and clear pending handovers."""
        super().__init__(env)
        self._control_mode = "policy"
        self._pending_space = False
        self._hold_action_chunk = False
        self._next_chunk_skips_inference = False
        self._deferred_keys: list[str] = []

    def _set_control_mode(self, mode: str) -> None:
        """Assign control ownership to the policy or the SO-101 leader."""
        set_mode = self._teleop_attr("set_dagger_control_mode")
        if set_mode is None:
            raise RuntimeError("SO-101 HG-DAgger requires an SO-101 leader")
        set_mode(mode)
        self._control_mode = mode

    def begin_episode(self) -> None:
        """Start an episode with policy control and no queued handover."""
        super().begin_episode()
        self._pending_space = False
        self._hold_action_chunk = False
        self._next_chunk_skips_inference = False
        self._deferred_keys.clear()
        self._set_control_mode("policy")

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Show the operator controls after the robot reset is complete."""
        result = super().reset(seed=seed, options=options)
        self.drain()
        self.log(
            "HG-DAgger ready: reset is complete. Press 'a' to start the policy "
            "rollout; press Space to take over; press 'c' to save or 'a' to abort."
        )
        return result

    def before_recording_start(self) -> None:
        """Wait for a fresh prediction instead of entering a chunk mid-motion."""
        self._hold_action_chunk = True

    def before_recording_abort(self) -> None:
        """Hold the leader before reset; wait only if it owns control."""
        was_manual = self._control_mode == "manual"
        self._hold_before_reset(wait_for_operator=was_manual)
        self._set_control_mode("policy")

    def before_recording_success(self) -> None:
        """Hold the leader before reset; wait only if it owns control."""
        was_manual = self._control_mode == "manual"
        self._hold_before_reset(wait_for_operator=was_manual)
        self._set_control_mode("policy")

    def presses(self) -> Iterator[str]:
        """Queue Space for the next action step and pass episode keys through."""
        self._poll_control_keys()
        yield from self._take_deferred_keys()

    def _take_deferred_keys(self) -> list[str]:
        pending, self._deferred_keys = self._deferred_keys, []
        return pending

    def _begin_action_step(self) -> list[str]:
        self._poll_control_keys()
        self._apply_pending_space()
        # Alignment may have queued an episode-ending key for this same step.
        return self._take_deferred_keys()

    def _record_hold(self, info: dict[str, Any], action: ActType) -> None:
        """A safety hold is executed by the follower without operator input."""
        info.setdefault("executed_action", action)

    def _poll_control_keys(self, *, accept_space: bool = True) -> None:
        """Preserve episode keys and toggle once per Space key-down event."""
        for key in self.listener.pop_pressed_keys():
            if key == "Key.space":
                if self._recording and accept_space:
                    self._pending_space = not self._pending_space
            elif self._accept_press(key):
                if key == "a" and self._recording and not self._abort_allowed():
                    continue
                self._deferred_keys.append(key)

    def _terminal_key_pending(self) -> bool:
        return "c" in self._deferred_keys or "a" in self._deferred_keys

    def smooth_intervention_active(self) -> bool:
        """Decide whether the next chunk can use supplied actions."""
        self._poll_control_keys()
        self._next_chunk_skips_inference = self._recording and (
            (self._control_mode == "manual") != self._pending_space
        )
        return self._next_chunk_skips_inference

    def _apply_pending_space(self) -> None:
        """Apply a queued handover before the next action."""
        if not self._pending_space or not self._recording:
            return
        self._pending_space = False
        if self._terminal_key_pending():
            return
        if self._control_mode == "policy":
            align = self._teleop_attr("align_to_follower")
            release = self._teleop_attr("release_for_manual")
            if align is None or release is None:
                raise RuntimeError("SO-101 leader cannot perform manual handover")
            self.env.unwrapped.hold_for_takeover()
            context = self._teleop_context()
            align(context)
            self._countdown_before_manual()
            self._poll_control_keys(accept_space=False)
            if self._terminal_key_pending():
                self._hold_action_chunk = True
                return
            release(context)
            self._set_control_mode("manual")
            self._hold_action_chunk = False
            return

        hold = self._teleop_attr("hold_for_reset")
        if hold is None:
            raise RuntimeError("SO-101 leader cannot hold during policy handover")
        hold(self._teleop_context())
        self._set_control_mode("policy")
        self._hold_action_chunk = True

    def _step_with_hold(
        self, action: ActType, *, hold: bool
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Report handback holds as executed actions until the next policy chunk."""
        if hold:
            return super()._step_with_hold(action, hold=True)
        if not self._hold_action_chunk:
            return self.env.step(action)

        action = self._hold_action(action)
        obs, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" not in info:
            info.setdefault("executed_action", action)
        return obs, reward, terminated, truncated, info

    def on_action_chunk_begin(self) -> None:
        """Apply a pending handover after the previous action chunk completes."""
        self._poll_control_keys()
        try:
            on_begin = self.env.get_wrapper_attr("on_action_chunk_begin")
        except AttributeError:
            on_begin = None
        if callable(on_begin):
            on_begin()

        self._apply_pending_space()
        # A cancelled takeover or late handback may leave the policy without a fresh chunk.
        self._hold_action_chunk = (
            self._next_chunk_skips_inference and self._control_mode == "policy"
        )
        self._next_chunk_skips_inference = False

    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Apply explicit control ownership and report executed expert actions."""
        obs, reward, terminated, truncated, info = super().step(action)

        if self._control_mode == "manual" and "intervene_action" in info:
            if "executed_action" in info:
                info["intervene_action"] = info["executed_action"]
            info["intervene_flag"] = np.ones(1, dtype=bool)

        if info["keyboard_event"] in {"abort", "end_success"}:
            # Close the online episode at the last action before the safety hold.
            info["pre_record"] = True
            info["end_action_chunk"] = True
            self._pending_space = False
            self._hold_action_chunk = False
        return obs, reward, terminated, truncated, info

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

"""Map a pair of OpenXR controllers into native CCS-680 world TCP targets."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from rlinf.robotics.parts.transports.pico import PicoExpert


@dataclass(frozen=True)
class TianjiPicoConfig:
    """Controller endpoint, clutch and jaw settings, and per-step command limits."""

    zmq_addr: str = "tcp://127.0.0.1:5557"
    max_stale_s: float = 0.25
    position_scale: float = 1.2
    grip_threshold: float = 0.9
    max_position_step_m: float = 0.02
    max_rotation_step_rad: float = 0.15
    gripper_closed_m: float = 0.0
    gripper_open_m: float = 0.10
    gripper_rate: float = 2.0
    gripper_toggle_buttons: tuple[str | None, str | None] | None = None
    trigger_deadzone: float = 0.08
    thumbstick_deadzone: float = 0.20

    def __post_init__(self) -> None:
        limits = (
            self.position_scale,
            self.max_stale_s,
            self.max_position_step_m,
            self.max_rotation_step_rad,
            self.gripper_rate,
        )
        if not np.isfinite(limits).all() or min(limits) <= 0:
            raise ValueError(
                "Tianji PICO scale, timeout and motion limits must be positive and finite."
            )
        if not 0 < self.grip_threshold < 1:
            raise ValueError("Expected a Grip threshold between 0 and 1.")
        if not 0 <= self.gripper_closed_m < self.gripper_open_m <= 0.150:
            raise ValueError("Tianji PICO expects 0 <= closed < open <= 0.150 m.")
        buttons = self.gripper_toggle_buttons
        if buttons is not None and (
            len(buttons) != 2
            or any(b not in (None, "A", "B", "X", "Y") for b in buttons)
            or (buttons[0] is not None and buttons[0] == buttons[1])
        ):
            raise ValueError(
                "Expected distinct left and right PICO face buttons or null."
            )
        if not (0 <= self.trigger_deadzone < 1 and 0 <= self.thumbstick_deadzone < 1):
            raise ValueError(
                "Tianji PICO trigger and stick deadzones must lie in [0, 1)."
            )


class _TianjiPicoReader(PicoExpert):
    """Keep dual-hand clutch and button edges between Tianji control steps."""

    def __init__(self, config: TianjiPicoConfig) -> None:
        self._received_at = 0.0
        self._stream_epoch = 0
        self._was_gripping = [False, False]
        self._release_seq = [0, 0]
        self._both_released_seq = 0
        self._press_counts: Counter[str] = Counter()
        super().__init__(
            zmq_addr=config.zmq_addr,
            max_stale_s=config.max_stale_s,
            control_threshold=config.grip_threshold,
        )

    def _record_packet(self, data: dict[str, Any], received_at: float) -> list[str]:
        stamp = data.get("timestamp_ns")
        if type(stamp) is not int or stamp <= (self._last_timestamp_ns or 0):
            return []
        now = time.monotonic()
        reconnect = (
            self._latest_data is None or now - self._received_at > self.max_stale_s
        )
        presses = super()._record_packet(data, received_at)
        if reconnect:
            # A held button on the first frame is the baseline for the new stream.
            self._stream_epoch += 1
            self._button_events.clear()
            self._press_counts.clear()
            self._was_gripping = [False, False]
            presses = []
        self._press_counts.update(presses)
        had_grip = any(self._was_gripping)
        for index, side in enumerate(("left", "right")):
            controller = data.get(f"{side}_controller")
            grip = controller.get("grip") if isinstance(controller, Mapping) else None
            gripping = (
                isinstance(grip, (int, float)) and self.control_threshold < grip <= 1.0
            )
            if self._was_gripping[index] and not gripping:
                self._release_seq[index] += 1
            self._was_gripping[index] = gripping
        if had_grip and not any(self._was_gripping):
            self._both_released_seq += 1
        self._received_at = now
        return presses

    def get_packet(self) -> dict[str, Any] | None:
        """Return both hands and their edge counts from the same fresh frame."""
        with self._lock:
            if (
                self._latest_data is None
                or time.monotonic() - self._received_at > self.max_stale_s
            ):
                return None
            return {
                **self._latest_data,
                "stream_epoch": self._stream_epoch,
                "release_seq": tuple(self._release_seq),
                "both_released_seq": self._both_released_seq,
                "button_press_counts": dict(self._press_counts),
            }


@dataclass
class _Anchor:
    controller_position: np.ndarray
    controller_rotation: Rotation
    tcp_position: np.ndarray
    tcp_rotation: Rotation


@dataclass
class _Hand:
    arm_armed: bool = False
    jaw_armed: bool = False
    tracking: bool = False
    anchor: _Anchor | None = None
    jaw_goal: float | None = None
    last_toggle_count: int | None = None


def _vector(value: Any, size: int) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Expected a finite vector of length {size}")
    return result


def _rotation(quaternion: np.ndarray) -> Rotation:
    norm = np.linalg.norm(quaternion)
    if not 0.5 <= norm <= 1.5:
        raise ValueError("Invalid tracked quaternion")
    return Rotation.from_quat(quaternion)


def _head_yaw(head_pose: Any) -> Rotation:
    orientation = _rotation(_vector(head_pose, 7)[3:])
    forward = orientation.apply([0, 0, -1])
    if np.hypot(forward[0], forward[2]) < 1e-6:
        right = orientation.apply([1, 0, 0])
        yaw = np.arctan2(-right[2], right[0])
    else:
        yaw = np.arctan2(-forward[0], -forward[2])
    return Rotation.from_rotvec([0.0, yaw, 0.0])


def _controller(
    packet: Mapping[str, Any], side: str
) -> tuple[np.ndarray, Rotation, float, float, float]:
    ctrl = packet[f"{side}_controller"]
    pose = _vector(ctrl["position"], 3)
    rotation = _rotation(_vector(ctrl["orientation"], 4))
    grip, trigger = _vector([ctrl["grip"], ctrl["trigger"]], 2)
    axis = _vector(ctrl["axis"], 2)
    if not (0 <= grip <= 1 and 0 <= trigger <= 1 and np.all(np.abs(axis) <= 1)):
        raise ValueError("Invalid trigger, Grip or stick reading")
    return pose, rotation, grip, trigger, axis[1]


def _bounded(delta: np.ndarray, limit: float) -> np.ndarray:
    length = np.linalg.norm(delta)
    return delta if length <= limit else (limit / length) * delta


class TianjiPicoMapper:
    """Latch a world-frame hand/TCP pair separately at each Grip rising edge."""

    def __init__(self, config: TianjiPicoConfig) -> None:
        self.config = config
        # The standalone Marvin teleop world differs from RLinf's CCS-680 world
        # by a half-turn about Z. OpenXR right/up/back therefore map to -Y/+Z/-X.
        self.axes = Rotation.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
        self.reset()

    def reset(self) -> None:
        """Require release and neutral controls again on both hands."""
        self._basis: Rotation | None = None
        self._epoch: int | None = None
        self._last_releases: tuple[int, int] | None = None
        self._last_both_released: int | None = None
        self._hands = [_Hand(), _Hand()]

    @property
    def tracking(self) -> tuple[bool, bool]:
        """Identify hands driving arm IK on this step, independently of jaw motion."""
        return self._hands[0].tracking, self._hands[1].tracking

    def _move_arm(
        self,
        hand: _Hand,
        pose: np.ndarray,
        rotation: Rotation,
        yaw: Rotation,
        grip: float,
        target: np.ndarray,
    ) -> bool:
        hand.tracking = False
        if grip <= self.config.grip_threshold:
            hand.anchor = None
            hand.arm_armed = True
            return False
        if not hand.arm_armed:
            return False
        if self._basis is None:
            # Both arms keep the heading of the first Grip until both release.
            self._basis = self.axes * yaw.inv()
        current_rotation = Rotation.from_euler("xyz", target[3:6])
        if hand.anchor is None:
            hand.anchor = _Anchor(
                pose,
                rotation,
                target[:3].copy(),
                current_rotation,
            )
            return True
        hand.tracking = True
        a = hand.anchor
        goal = a.tcp_position + self.config.position_scale * self._basis.apply(
            pose - a.controller_position
        )
        target[:3] += _bounded(goal - target[:3], self.config.max_position_step_m)
        delta = self._basis * rotation * a.controller_rotation.inv() * self._basis.inv()
        error = (delta * a.tcp_rotation * current_rotation.inv()).as_rotvec()
        if np.linalg.norm(error) > 1e-12:
            step = Rotation.from_rotvec(
                _bounded(error, self.config.max_rotation_step_rad)
            )
            target[3:6] = (step * current_rotation).as_euler("xyz")
        return True

    def _move_jaw(
        self,
        hand: _Hand,
        trigger: float,
        stick: float,
        dt: float,
        target: np.ndarray,
        press_count: int | None,
    ) -> bool:
        cfg = self.config
        if press_count is None:
            close = trigger > cfg.trigger_deadzone or stick < -cfg.thumbstick_deadzone
            opened = stick > cfg.thumbstick_deadzone
            if not (close or opened):
                hand.jaw_armed = True
            if not hand.jaw_armed:
                return False
            if close:
                hand.jaw_goal = cfg.gripper_closed_m
            elif opened:
                hand.jaw_goal = cfg.gripper_open_m
        else:
            previous = hand.last_toggle_count
            hand.last_toggle_count = press_count
            if previous is not None and press_count > previous:
                # Reverse the latched goal even when the jaw is still moving.
                goal = target[6] if hand.jaw_goal is None else hand.jaw_goal
                midpoint = (cfg.gripper_open_m + cfg.gripper_closed_m) / 2
                open_goal = goal >= midpoint
                if (press_count - previous) % 2:
                    open_goal = not open_goal
                hand.jaw_goal = (
                    cfg.gripper_open_m if open_goal else cfg.gripper_closed_m
                )
        if hand.jaw_goal is None:
            return False
        step = dt * cfg.gripper_rate * (cfg.gripper_open_m - cfg.gripper_closed_m)
        delta = np.clip(hand.jaw_goal - target[6], -step, step)
        target[6] += delta
        return abs(delta) > 1e-7

    def map(
        self, packet: Mapping[str, Any] | None, hold: np.ndarray, dt: float
    ) -> tuple[np.ndarray, bool]:
        """Return a manual target from one fresh packet and the latest measured hold."""
        target = _vector(hold, 14).copy().reshape(2, 7)
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("Expected nonnegative finite elapsed time")
        if packet is None or packet.get("stream_epoch") != self._epoch:
            self.reset()
        if packet is None:
            return target.astype(np.float32).ravel(), False
        self._epoch = packet["stream_epoch"]
        try:
            yaw = _head_yaw(packet["headset_pose"])
        except (KeyError, TypeError, ValueError, OverflowError):
            self.reset()
            return target.astype(np.float32).ravel(), False
        # The headset can release and re-grip between environment steps. The
        # subscriber counts these edges while ingesting the faster XR stream.
        both_released = packet.get("both_released_seq")
        if (
            self._last_both_released is not None
            and both_released != self._last_both_released
        ):
            self._basis = None
            for hand in self._hands:
                hand.anchor = None
                hand.arm_armed = True
        self._last_both_released = both_released
        releases = packet.get("release_seq")
        if releases is not None and self._last_releases is not None:
            for hand, previous, latest in zip(
                self._hands, self._last_releases, releases, strict=True
            ):
                if latest != previous:
                    hand.anchor = None
                    hand.arm_armed = True
        self._last_releases = releases
        active = False
        for index, side in enumerate(("left", "right")):
            try:
                pose, rotation, grip, trigger, stick = _controller(packet, side)
            except (KeyError, TypeError, ValueError, OverflowError):
                self._hands[index] = _Hand()
                continue
            hand = self._hands[index]
            driving = self._move_arm(hand, pose, rotation, yaw, grip, target[index])
            buttons = self.config.gripper_toggle_buttons
            count = (
                None
                if buttons is None
                else packet["button_press_counts"].get(buttons[index], 0)
            )
            gripping = self._move_jaw(hand, trigger, stick, dt, target[index], count)
            active |= driving or gripping
        if all(hand.anchor is None for hand in self._hands):
            self._basis = None
        return target.astype(np.float32).ravel(), bool(active)


class TianjiPicoWrapper(gym.Wrapper):
    """Drive a native Tianji environment with one shared dual-hand PICO stream."""

    def __init__(self, env: gym.Env, *, config: Mapping[str, Any]) -> None:
        super().__init__(env)
        cfg = TianjiPicoConfig(**config)
        self.mapper = TianjiPicoMapper(cfg)
        self._period = 1.0 / env.unwrapped.config.step_frequency
        self._last_step = time.monotonic()
        self.pico_reader = _TianjiPicoReader(cfg)

    def _tracked_epoch(self) -> int | None:
        packet = self.pico_reader.get_packet()
        if packet is None:
            return None
        try:
            _head_yaw(packet["headset_pose"])
            for side in ("left", "right"):
                _controller(packet, side)
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        return packet["stream_epoch"]

    def pico_ready(self) -> bool:
        """Check for a fresh tracked headset and both hands before starting collection."""
        return self._tracked_epoch() is not None

    def poll_episode_buttons(self) -> tuple[int | None, list[str]]:
        """Read edges from one tracked stream, dropping taps that span a reconnect."""
        before = self.pico_reader.get_packet()
        events = self.pico_reader.pop_button_presses()
        epoch = self._tracked_epoch()
        if before is None or epoch is None or before["stream_epoch"] != epoch:
            return None, []
        return epoch, events

    def pop_button_presses(self) -> list[str]:
        """Drain rising edges from the same live stream used for motion."""
        events = self.pico_reader.pop_button_presses()
        return events if self.pico_reader.get_packet() is not None else []

    def reset(self, **kwargs: Any) -> tuple[dict, dict]:
        """Drop both clutch anchors and any latched jaw movement between episodes."""
        self.mapper.reset()
        self._last_step = time.monotonic()
        return self.env.reset(**kwargs)

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Apply one manually controlled target and record the accepted environment action."""
        hold = self.env.get_wrapper_attr("get_hold_action")()
        packet = self.pico_reader.get_packet()
        now = time.monotonic()
        dt = min(now - self._last_step, 2 * self._period)
        self._last_step = now
        target, active = self.mapper.map(packet, hold, dt)
        with self.env.unwrapped.track_arms(self.mapper.tracking):
            obs, reward, terminated, truncated, info = self.env.step(target)
        info["pico_active"] = active
        info["intervene_action"] = info["accepted_action"].copy()
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Release the controller reader and the wrapped hardware or dummy environment."""
        try:
            self.pico_reader.stop()
        finally:
            self.env.close()

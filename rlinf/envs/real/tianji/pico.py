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
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rlinf.envs.real.wrappers.teleop.facts import EnvFacts
from rlinf.robotics.actions import ActionKind
from rlinf.robotics.parts.base import Features, Observation
from rlinf.robotics.parts.teleop import TeleopAction, TeleopDevice, TeleopEntry
from rlinf.robotics.parts.transports.pico import R_PICO_TO_WORLD_ROT, PicoExpert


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
                "PICO gains, timeout and per-step limits must be positive and finite."
            )
        if (
            not 0 < self.grip_threshold < 1
            or not 0 <= self.gripper_closed_m < self.gripper_open_m <= 0.150
        ):
            raise ValueError("Invalid PICO clutch threshold or gripper aperture range.")


@dataclass
class _Anchor:
    position: np.ndarray
    rotation: Rotation
    tcp_position: np.ndarray
    tcp_rotation: Rotation


@dataclass
class _Hand:
    armed: bool = False
    anchor: _Anchor | None = None
    release_seq: int | None = None
    press_count: int | None = None
    jaw_goal: float | None = None


def _control_frame(headset_pose: list[float]) -> Rotation:
    """Map OpenXR axes into CCS-680 world axes with the operator's heading at clutch."""
    orientation = Rotation.from_quat(headset_pose[3:])
    forward = orientation.apply([0, 0, -1])
    if np.hypot(forward[0], forward[2]) < 1e-6:
        right = orientation.apply([1, 0, 0])
        yaw = np.arctan2(-right[2], right[0])
    else:
        yaw = np.arctan2(-forward[0], -forward[2])
    return R_PICO_TO_WORLD_ROT * Rotation.from_rotvec([0, -yaw, 0])


def _bounded(delta: np.ndarray, limit: float) -> np.ndarray:
    length = np.linalg.norm(delta)
    return delta if length <= limit else delta * (limit / length)


class TianjiPico(TeleopDevice):
    """One PICO reader produces synchronized absolute arm and gripper targets."""

    PRODUCES = {
        "left.arm": ActionKind.CARTESIAN_POSE_RPY,
        "left.end_effector": ActionKind.GRIPPER,
        "right.arm": ActionKind.CARTESIAN_POSE_RPY,
        "right.end_effector": ActionKind.GRIPPER,
    }
    NEEDS = ("hold_action", "step_period_s")
    APPLIES_WHILE_IDLE = True
    HOLD_WINDOW = 0.0

    def __init__(self, config: TianjiPicoConfig, layout: Mapping[str, slice]) -> None:
        self.config = config
        self._layout = layout
        self.on_reset({})

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any], options: Mapping[str, Any], facts: EnvFacts
    ) -> TeleopEntry:
        settings = {**cfg.get("pico", {}), **options}
        # Deployed collection profiles explicitly name the standard Y/B bindings.
        buttons = settings.pop("gripper_toggle_buttons", ("Y", "B"))
        if tuple(buttons or ()) != ("Y", "B"):
            raise ValueError("Tianji uses Y for the left gripper and B for the right.")
        return TeleopEntry(cls(TianjiPicoConfig(**settings), facts.layout))

    def _open(self) -> PicoExpert:
        cfg = self.config
        return PicoExpert(
            zmq_addr=cfg.zmq_addr,
            max_stale_s=cfg.max_stale_s,
            require_timestamp=True,
            control_threshold=cfg.grip_threshold,
        )

    @property
    def ready(self) -> bool:
        """A connected reader can return a measured hold before the first packet."""
        return self.is_connected

    @property
    def observation_features(self) -> Features:
        return {"packet": {}}

    def get_observation(self) -> Observation:
        """Read both hands and buttons from one frame, or report a stale stream."""
        return {"packet": self._device.get_packet()}

    def poll_episode_buttons(self) -> tuple[int | None, list[str]]:
        """Read edges from one tracked stream, dropping taps that span a reconnect."""
        before = self._device.get_packet()
        events = self._device.pop_button_presses()
        after = self._device.get_packet()
        if (
            before is None
            or after is None
            or before["stream_epoch"] != after["stream_epoch"]
        ):
            return None, []
        return after["stream_epoch"], events

    def on_reset(self, context: Mapping[str, Any]) -> None:
        self._last_step = time.monotonic()
        self._epoch: int | None = None
        self._reset_hands()

    def _reset_hands(self) -> None:
        self._hands = (_Hand(), _Hand())
        self._basis: Rotation | None = None
        self._both_released: int | None = None

    def _move_arm(
        self,
        hand: _Hand,
        ctrl: Mapping[str, Any],
        head: list[float],
        target: np.ndarray,
    ) -> bool:
        """Anchor the first held reading; later readings move the arm from that anchor."""
        if ctrl["grip"] <= self.config.grip_threshold or not hand.armed:
            return False
        if self._basis is None:
            self._basis = _control_frame(head)
        position = np.asarray(ctrl["position"])
        rotation = Rotation.from_quat(ctrl["orientation"])
        tcp_rotation = Rotation.from_euler("xyz", target[3:6])
        anchor = hand.anchor
        if anchor is None:
            hand.anchor = _Anchor(position, rotation, target[:3].copy(), tcp_rotation)
            return False
        goal = anchor.tcp_position + self.config.position_scale * self._basis.apply(
            position - anchor.position
        )
        target[:3] += _bounded(goal - target[:3], self.config.max_position_step_m)
        delta = self._basis * rotation * anchor.rotation.inv() * self._basis.inv()
        error = (delta * anchor.tcp_rotation * tcp_rotation.inv()).as_rotvec()
        if np.linalg.norm(error) > 1e-12:
            step = Rotation.from_rotvec(
                _bounded(error, self.config.max_rotation_step_rad)
            )
            target[3:6] = (step * tcp_rotation).as_euler("xyz")
        return True

    def _move_gripper(
        self, hand: _Hand, presses: int, dt: float, target: np.ndarray
    ) -> bool:
        cfg = self.config
        if hand.press_count is not None and presses > hand.press_count:
            # Several rising edges may arrive between environment steps.
            previous = target[6] if hand.jaw_goal is None else hand.jaw_goal
            is_open = previous >= (cfg.gripper_closed_m + cfg.gripper_open_m) / 2
            if (presses - hand.press_count) % 2:
                is_open = not is_open
            hand.jaw_goal = cfg.gripper_open_m if is_open else cfg.gripper_closed_m
        hand.press_count = presses
        if hand.jaw_goal is None:
            return False
        step = dt * cfg.gripper_rate * (cfg.gripper_open_m - cfg.gripper_closed_m)
        delta = np.clip(hand.jaw_goal - target[6], -step, step)
        target[6] += delta
        return abs(delta) > 1e-7

    def _parts(self, target: np.ndarray) -> dict[str, np.ndarray]:
        return {key: target[self._layout[key]] for key in self.PRODUCES}

    def hold(self, context: Mapping[str, Any]) -> dict[str, np.ndarray]:
        return self._parts(context["hold_action"])

    def action(
        self, reading: Mapping[str, Any], context: Mapping[str, Any]
    ) -> TeleopAction:
        """Apply both hands from one validated packet to the measured station hold."""
        now = time.monotonic()
        dt = min(now - self._last_step, 2 * context["step_period_s"])
        self._last_step = now
        packet = reading["packet"]
        epoch = None if packet is None else packet["stream_epoch"]
        if epoch != self._epoch:
            self._reset_hands()
            self._epoch = epoch

        target = np.array(context["hold_action"], dtype=np.float64, copy=True).reshape(
            2, 7
        )
        active = False
        tracking = [False, False]
        if packet is not None:
            released = packet["both_released_seq"]
            both_released = (
                self._both_released is not None and released != self._both_released
            )
            self._both_released = released
            if both_released:
                self._basis = None
            for index, (side, button) in enumerate((("left", "Y"), ("right", "B"))):
                hand = self._hands[index]
                ctrl = packet[f"{side}_controller"]
                seq = packet["release_seq"][index]
                # A release and re-grip can both occur between two environment steps.
                if (
                    both_released
                    or ctrl["grip"] <= self.config.grip_threshold
                    or (hand.release_seq is not None and seq != hand.release_seq)
                ):
                    hand.anchor = None
                    hand.armed = True
                hand.release_seq = seq
                tracking[index] = self._move_arm(
                    hand, ctrl, packet["headset_pose"], target[index]
                )
                presses = packet["button_press_counts"].get(button, 0)
                moving_jaw = self._move_gripper(hand, presses, dt, target[index])
                active |= hand.anchor is not None or moving_jaw
            if all(hand.anchor is None for hand in self._hands):
                self._basis = None
        return TeleopAction(
            parts=self._parts(target.astype(np.float32).ravel()),
            driving=bool(active),
            info={"pico_active": bool(active), "arm_tracking": tuple(tracking)},
        )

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

"""SpaceMouse: a 6-DoF puck and two buttons driving the arm and gripper."""

from __future__ import annotations

import threading
from types import MappingProxyType
from typing import Any, Mapping, Optional

import numpy as np

from rlinf.utils.logging import get_logger

from ...actions import ActionKind
from ..base import Features, Observation
from .base import TeleopAction, TeleopDevice
from .util import jittered_grip


@TeleopDevice.register("spacemouse")
class SpaceMouse(TeleopDevice):
    """A 6-DoF mouse: a twist from the puck, and two buttons.

    Args:
        device_index: Which HID device to open when several are attached.
        dexterous_hand: Whether the robot wears a hand rather than a gripper,
            which swaps which button the info reports as each side.
        left_button_mode: ``"hold"`` or ``"toggle"`` hand-intervention gating
            (dexterous hand only).
        right_button_labels_only: Report right-button clicks in step info
            without taking over robot control (dexterous hand only).
        right_button_ends_episode: Signal ``manual_failure`` on right-button
            clicks to terminate the episode as failed (dexterous hand only).
    """

    LEGACY_FLAGS = {"use_spacemouse": "spacemouse"}

    PRODUCES = {
        "arm": ActionKind.CARTESIAN_DELTA,
        "end_effector": ActionKind.GRIPPER,
    }

    #: gripper_open is read when offered, but a default covers its absence.
    NEEDS = ()

    def __init__(
        self,
        device_index: int = 0,
        dexterous_hand: bool = False,
        left_button_mode: str = "hold",
        right_button_labels_only: bool = False,
        right_button_ends_episode: bool = False,
    ) -> None:
        if left_button_mode not in ("hold", "toggle"):
            raise ValueError(
                f"left_button_mode must be 'hold' or 'toggle', got {left_button_mode!r}"
            )
        if not dexterous_hand and (
            left_button_mode != "hold"
            or right_button_labels_only
            or right_button_ends_episode
        ):
            raise ValueError(
                "Button toggle and label/failure modes require a dexterous hand"
            )
        self._toggle = _LeftButtonToggle() if left_button_mode == "toggle" else None
        self._labels_only = right_button_labels_only or right_button_ends_episode
        self._ends_episode = right_button_ends_episode
        self._right_count: Optional[int] = None
        self._generation: Optional[int] = None
        self._wait_release = True
        if dexterous_hand:
            self.HOLD_WINDOW = 0.0
        self._device_index = device_index
        self.dexterous_hand = dexterous_hand
        self._grip: Optional[np.ndarray] = None
        self.left = False
        self.right = False

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any], options: Mapping[str, Any], facts: Any
    ) -> Any:
        """Read the button layout from the end effector the robot wears."""
        from .group import TeleopEntry

        return TeleopEntry(
            cls(
                device_index=int(options.get("device_index", 0)),
                dexterous_hand="hand" in facts.kinds,
                left_button_mode=options.get("left_button_mode", "hold"),
                right_button_labels_only=bool(
                    options.get("right_button_labels_only", False)
                ),
                right_button_ends_episode=bool(
                    options.get("right_button_ends_episode", False)
                ),
            ),
            drives=options.get("drives"),
        )

    # Hardware.

    def _open(self) -> Any:
        return SpaceMouseExpert(device_index=self._device_index)

    @property
    def observation_features(self) -> Features:
        """Return the twist and button-state feature declarations."""
        return {
            "twist": {"shape": (6,), "dtype": "float32"},
            "buttons": {"shape": (2,), "dtype": "bool"},
            "press_counts": {"shape": (2,), "dtype": "int64"},
            "connected": {"shape": (), "dtype": "bool"},
            "generation": {"shape": (), "dtype": "int64"},
        }

    def get_observation(self) -> Observation:
        """Read the puck and the buttons."""
        return self._device.get_state()

    # Driving the robot.

    def on_reset(self, context: Mapping[str, Any] = MappingProxyType({})) -> None:
        """Release the buttons and resync the gripper after a reset."""
        self.left = False
        self.right = False
        self._grip = None
        self._wait_release = True
        if self._toggle is not None:
            self._toggle.reset()
        self._right_count = None
        self._generation = None
        if self.is_connected:
            self.publish(self.get_observation())

    def action(
        self, reading: Mapping[str, Any], context: Mapping[str, Any]
    ) -> TeleopAction:
        """Map the twist onto the arm, and the buttons onto the gripper."""
        buttons = reading["buttons"]
        self.left, self.right = bool(buttons[0]), bool(buttons[1])

        parts: dict[str, np.ndarray] = {"arm": np.asarray(reading["twist"])}

        if self.left:
            self._grip = jittered_grip(is_open=False)
        elif self.right:
            self._grip = jittered_grip(is_open=True)
        elif self._grip is None:
            self._grip = jittered_grip(is_open=bool(context.get("gripper_open", True)))
        parts["end_effector"] = self._grip.copy()

        moved = float(np.linalg.norm(reading["twist"])) > self.MOVEMENT_EPSILON
        if not self.dexterous_hand:
            return TeleopAction(
                parts=parts,
                driving=moved or self.left or self.right,
                info={"left": self.left, "right": self.right},
            )
        control = context if "hand_driving" in context else self.publish(reading)
        active = bool(control["hand_driving"])
        arm_active = moved and bool(reading["connected"])
        # Released components remain policy-owned, even while another part moves.
        parts = {"arm": parts["arm"]} if arm_active else {}
        info = {
            "left": self.right,
            "right": self.left,
            "left_button_active": active,
            "hand_intervening": active,
            "arm_intervening": arm_active,
            "right_click": bool(control["right_click"]),
            "right_button_labels_only": self._labels_only,
            "manual_failure": self._ends_episode and bool(control["right_click"]),
            "teleop_connected": bool(reading["connected"]),
        }
        return TeleopAction(
            parts=parts,
            driving=arm_active or active or (self.left and not self._labels_only),
            info=info,
        )

    def publish(self, reading: Mapping[str, Any]) -> dict[str, Any]:
        """Publish hand gating and counted right clicks.

        Dexhand uses physical button index 1 for left and 0 for right.
        ``left_button_active`` in step info is the effective hold/toggle state;
        ``left``/``right`` are physical levels and ``right_click`` preserves taps.
        Labels-only right clicks do not take control. Failure mode asks the
        intervention wrapper to terminate with zero reward and failed success.
        """
        if not self.dexterous_hand:
            return {"hand_driving": bool(reading["buttons"][1])}
        count = int(reading["press_counts"][0])
        clicked = self._right_count is not None and count > self._right_count
        self._right_count = count
        generation = int(reading["generation"])
        if not reading["connected"] or generation != self._generation:
            self._wait_release = True
            if self._toggle is not None:
                self._toggle.reset()
        self._generation = generation
        left = bool(reading["buttons"][1])
        rebaseline = False
        if self._toggle is not None:
            active, rebaseline = self._toggle.update(
                left, int(reading["press_counts"][1])
            )
        else:
            if not left:
                self._wait_release = False
            active = left and not self._wait_release
        return {
            "hand_driving": active and bool(reading["connected"]),
            "hand_rebaseline": rebaseline,
            "right_click": clicked,
        }


class _LeftButtonToggle:
    """Latch counted presses, disarming until release after reset or reconnect."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.active = False
        self._press_count: Optional[int] = None
        self._wait_release = True

    def update(self, pressed: bool, press_count: int) -> tuple[bool, bool]:
        if self._press_count is None or press_count < self._press_count:
            self.reset()
            self._press_count = press_count
        presses = press_count - self._press_count
        self._press_count = press_count
        if self._wait_release:
            self._wait_release = pressed
            return False, False
        if presses % 2:
            self.active = not self.active
        return self.active, self.active and presses > 0


# The vendor SDK this device speaks to.


class SpaceMouseExpert:
    """Own the HID reader, preserving press counts across reconnects.

    Disconnects publish zero motion and released buttons immediately. A new
    connection increments ``generation`` so callers can disarm held controls.
    Unexpected reader errors are raised by ``get_state`` instead of going silent.
    """

    def __init__(self, device_index: int = 0) -> None:
        import pyspacemouse

        self._sdk = pyspacemouse
        self._index = device_index
        self._device = None
        self.state_lock = threading.Lock()
        self._state = {
            "twist": np.zeros(6, dtype=np.float32),
            "buttons": np.zeros(2, dtype=bool),
            "press_counts": np.zeros(2, dtype=np.int64),
            "connected": False,
            "generation": 0,
        }
        self._armed = np.zeros(2, dtype=bool)
        self._error: Optional[Exception] = None
        self._stop = threading.Event()
        self._logger = get_logger()
        self._connect()
        self.thread = threading.Thread(
            target=self._read_spacemouse, daemon=True, name="spacemouse-reader"
        )
        self.thread.start()

    def _connect(self) -> None:
        self._device = self._sdk.open(device_index=self._index)
        if self._device is None or self._device is False:
            self._device = None
            raise OSError("SpaceMouse HID open returned no device")
        with self.state_lock:
            self._armed = np.zeros(2, dtype=bool)
            self._state["generation"] += 1

    def _disconnect(self) -> None:
        device, self._device = self._device, None
        with self.state_lock:
            self._state["twist"] = np.zeros(6, dtype=np.float32)
            self._state["buttons"] = np.zeros(2, dtype=bool)
            self._state["connected"] = False
        if device is not None:
            try:
                device.close()
            except OSError:
                self._logger.warning("SpaceMouse HID close failed", exc_info=True)

    def _read_spacemouse(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    if self._device is None:
                        self._connect()
                    state = self._device.read()
                    if state is not None:
                        buttons = np.asarray(state.buttons[:2], dtype=bool)
                        with self.state_lock:
                            # Disarm buttons held across open/reconnect until released.
                            self._armed |= ~buttons
                            effective = buttons & self._armed
                            self._state["press_counts"] += (
                                effective & ~self._state["buttons"]
                            )
                            self._state["twist"] = np.asarray(
                                [
                                    -state.y,
                                    state.x,
                                    state.z,
                                    -state.roll,
                                    -state.pitch,
                                    -state.yaw,
                                ],
                                dtype=np.float32,
                            )
                            self._state["buttons"] = effective
                            self._state["connected"] = True
                    self._stop.wait(0.001)
                except OSError:
                    self._disconnect()
                    self._stop.wait(0.25)
        except Exception as error:
            with self.state_lock:
                self._error = error
        finally:
            self._disconnect()

    def close(self) -> None:
        """Stop polling and close the handle once; safe to repeat."""
        self._stop.set()
        self.thread.join(timeout=1.0)
        if self.thread.is_alive():
            self._disconnect()
            self.thread.join(timeout=1.0)
        if self.thread.is_alive():
            raise RuntimeError("SpaceMouse reader did not stop after closing HID")

    def get_state(self) -> dict[str, Any]:
        """Return an atomic snapshot including counts and connection generation."""
        with self.state_lock:
            if self._error is not None:
                raise RuntimeError("SpaceMouse reader failed") from self._error
            return {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in self._state.items()
            }

    def get_action(self) -> tuple[np.ndarray, list[bool]]:
        """Return the latest motion and button levels."""
        state = self.get_state()
        return state["twist"], state["buttons"].tolist()

    def get_button_press_counts(self) -> tuple[int, int]:
        """Return lifetime rising-edge counts in physical HID button order."""
        counts = self.get_state()["press_counts"]
        return int(counts[0]), int(counts[1])


if __name__ == "__main__":
    import time

    def test_spacemouse() -> None:
        """Log SpaceMouse readings at 10 Hz until interrupted."""
        logger = get_logger()
        spacemouse = SpaceMouseExpert()
        try:
            with np.printoptions(precision=3, suppress=True):
                while True:
                    action, buttons = spacemouse.get_action()
                    logger.info("Spacemouse action: %s, buttons: %s", action, buttons)
                    time.sleep(0.1)
        finally:
            spacemouse.close()

    test_spacemouse()

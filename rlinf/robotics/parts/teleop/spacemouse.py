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
import time
from types import MappingProxyType
from typing import Any, Mapping, Optional

import numpy as np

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
        toggle_intervention: Use the left button to take or release control,
            and the right button to toggle the gripper while driving.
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
        toggle_intervention: bool = False,
    ) -> None:
        self._device_index = device_index
        self.dexterous_hand = dexterous_hand
        self.toggle_intervention = toggle_intervention
        if toggle_intervention:
            self.HOLD_WINDOW = 0.0
            self.APPLIES_WHILE_IDLE = True
        self._intervening = False
        self._toggle_grip = False
        self._chunk_taken_over = False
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
                toggle_intervention=options.get("toggle_intervention") is True,
            ),
            drives=options.get("drives"),
        )

    # Hardware.

    def _open(self) -> Any:
        return SpaceMouseExpert(
            device_index=self._device_index,
            record_button_presses=self.toggle_intervention,
        )

    @property
    def observation_features(self) -> Features:
        """Return the twist and button-state feature declarations."""
        return {
            "twist": {"shape": (6,), "dtype": "float32"},
            "buttons": {"shape": (2,), "dtype": "bool"},
        }

    def get_observation(self) -> Observation:
        """Read the puck and the buttons."""
        twist, buttons = self._device.get_action()
        return {
            "twist": np.asarray(twist, dtype=np.float32),
            "buttons": np.asarray(buttons, dtype=bool),
        }

    # Driving the robot.

    def on_reset(self, context: Mapping[str, Any] = MappingProxyType({})) -> None:
        """Release the buttons and resync the gripper after a reset."""
        self.left = False
        self.right = False
        self._grip = None
        if self.toggle_intervention:
            self.clear_intervention()

    def clear_intervention(self) -> None:
        """Discard button presses queued before the start of a rollout."""
        self._device.get_sample()
        self._intervening = False
        self._toggle_grip = False
        self._chunk_taken_over = False

    def _read_intervention(self) -> np.ndarray:
        twist, presses = self._device.get_sample()
        for button in presses:
            if button == 0:
                self._intervening = not self._intervening
                self._toggle_grip = False
                if self._intervening:
                    self._chunk_taken_over = True
            elif button == 1 and self._intervening:
                self._toggle_grip = not self._toggle_grip
        return twist

    def smooth_intervention_active(self) -> bool:
        """Include presses since the last control step in the inference decision."""
        self._read_intervention()
        return self._intervening

    def on_action_chunk_begin(self) -> None:
        """Keep holding if the operator released after inference was skipped."""
        self._chunk_taken_over = self._intervening

    def hold(self, context: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """Return neutral arm and gripper signals for skipped inference."""
        if not self.toggle_intervention:
            return {}
        return {"arm": np.zeros(6), "end_effector": np.zeros(1)}

    def drive(
        self, context: Mapping[str, Any], reading: Optional[Mapping[str, Any]] = None
    ) -> TeleopAction:
        """Drive the robot, consuming buffered HID presses in takeover mode."""
        if not self.toggle_intervention:
            return super().drive(context, reading)
        twist = self._read_intervention()
        if not self._chunk_taken_over:
            return TeleopAction()
        if not self._intervening:
            return TeleopAction(
                parts=self.hold(context), info={"action_suppressed": True}
            )
        gripper_open = bool(context.get("gripper_open", True)) ^ self._toggle_grip
        self._toggle_grip = False
        return TeleopAction(
            parts={
                "arm": twist,
                "end_effector": jittered_grip(is_open=gripper_open),
            },
            driving=True,
        )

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
        info = (
            {"left": self.right, "right": self.left}
            if self.dexterous_hand
            else {"left": self.left, "right": self.right}
        )
        return TeleopAction(
            parts=parts,
            driving=moved or self.left or self.right,
            info=info,
        )

    def publish(self, reading: Mapping[str, Any]) -> dict[str, Any]:
        """Publish whether the glove-control button is held."""
        return {"hand_driving": bool(reading["buttons"][1])}


# The vendor SDK this device speaks to.


class SpaceMouseExpert:
    """Read SpaceMouse motion and button state in a background thread."""

    def __init__(
        self, device_index: int = 0, record_button_presses: bool = False
    ) -> None:
        import pyspacemouse

        self._device = pyspacemouse.open(device_index=device_index)
        if record_button_presses and not self._device:
            raise OSError(f"Could not open SpaceMouse device {device_index}.")
        self._button_presses: list[int] | None = [] if record_button_presses else None
        self._read_error: Exception | None = None

        self.state_lock = threading.Lock()
        self.latest_data: dict = {"action": np.zeros(6), "buttons": [0, 0]}
        self._stop = False
        self.thread = threading.Thread(target=self._read_spacemouse, daemon=True)
        self.thread.start()

    def _read_spacemouse(self) -> None:
        while not self._stop:
            device = self._device
            if device is None:
                return
            try:
                state = device.read()
                buttons = list(state.buttons)
                action = np.array(
                    [-state.y, state.x, state.z, -state.roll, -state.pitch, -state.yaw]
                )  # Express SpaceMouse axes in the robot base frame.
            except Exception as error:
                if self._stop:
                    return
                if self._button_presses is None:
                    raise
                with self.state_lock:
                    self._read_error = error
                return
            with self.state_lock:
                if self._button_presses is not None:
                    self._button_presses.extend(
                        index
                        for index, (was_pressed, pressed) in enumerate(
                            zip(self.latest_data["buttons"], buttons)
                        )
                        if pressed and not was_pressed
                    )
                self.latest_data["action"] = action
                self.latest_data["buttons"] = buttons
            # HID reads are nonblocking; yield outside the state lock between polls.
            time.sleep(0.001)

    def close(self) -> None:
        """Stop the read loop and release the HID handle.

        Without this the puck stays open and its thread keeps polling after
        the device disconnects, so the next connect finds the HID handle
        taken.
        """
        self._stop = True
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        device, self._device = self._device, None
        if device is not None:
            device.close()

    def get_action(self) -> tuple[np.ndarray, list]:
        """Return the latest motion and button state."""
        with self.state_lock:
            return self.latest_data["action"], self.latest_data["buttons"]

    def get_sample(self) -> tuple[np.ndarray, list[int]]:
        """Read motion and consume button presses from the same HID snapshot."""
        with self.state_lock:
            if self._read_error is not None:
                raise RuntimeError("SpaceMouse input stopped.") from self._read_error
            if self._button_presses is None:
                raise RuntimeError("SpaceMouse button recording is disabled.")
            presses, self._button_presses = self._button_presses, []
            return self.latest_data["action"], presses


if __name__ == "__main__":

    def test_spacemouse() -> None:
        """Print SpaceMouse readings at 10 Hz until interrupted."""
        spacemouse = SpaceMouseExpert()
        with np.printoptions(precision=3, suppress=True):
            while True:
                action, buttons = spacemouse.get_action()
                print(f"Spacemouse action: {action}, buttons: {buttons}")
                time.sleep(0.1)

    test_spacemouse()

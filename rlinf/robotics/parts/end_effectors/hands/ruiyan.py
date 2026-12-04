# Copyright 2025 The RLinf Authors.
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

"""Ruiyan dexterous five-finger hand end-effector.

This is a thin wrapper that delegates to the ``rlinf_dexhand``
package (``pip install "RLinf-dexterous-hands>=0.2.0"``) and adapts it to the
:class:`EndEffector` interface used by the Franka env.
"""

import inspect
import time
from typing import Any, Optional

import numpy as np

from rlinf.robotics.parts.end_effectors.base import EndEffector
from rlinf.robotics.parts.end_effectors.hands.base import BaseHand
from rlinf.utils.logging import get_logger


@EndEffector.register("ruiyan_hand")
class RuiyanHand(BaseHand):
    """Ruiyan dexterous hand backed by ``rlinf_dexhand``.

    Install the driver package first::

        pip install "RLinf-dexterous-hands>=0.2.0"

    Args:
        port: Serial device path, e.g. ``"/dev/ttyUSB0"``.
        baudrate: Serial baudrate (default 460800).
        motor_ids: Tuple of motor IDs corresponding to the 6 fingers.
        default_velocity: Default command velocity for all motors.
        default_current: Default command current for all motors.
        default_state: Default hand state used during ``reset()``.
        command_interval_s: Delay between motor commands in seconds.
        require_feedback: Reject missing or stale measured positions.
    """

    _NUM_DOFS = 6
    action_dim = _NUM_DOFS
    state_dim = _NUM_DOFS
    control_mode = "continuous"
    _FINGER_NAMES = [
        "thumb_rotation",
        "thumb_bend",
        "index",
        "middle",
        "ring",
        "pinky",
    ]

    @classmethod
    def declare(
        cls,
        *,
        ros: Any = None,
        port: Optional[str] = None,
        robot_ip: Optional[str] = None,
        **settings: Any,
    ) -> "RuiyanHand":
        """Declare a hand using its serial port and driver settings."""
        if port is not None:
            settings["port"] = port
        return cls(**settings)

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 460800,
        motor_ids: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
        default_velocity: int = 2000,
        default_current: int = 800,
        default_state: Optional[list[float]] = None,
        command_interval_s: float = 0.001,
        require_feedback: bool = False,
    ) -> None:
        if (
            isinstance(command_interval_s, bool)
            or not np.isfinite(command_interval_s)
            or command_interval_s < 0
        ):
            raise ValueError(
                "command_interval_s must be finite and nonnegative, "
                f"got {command_interval_s!r}"
            )
        self._require_feedback = require_feedback
        # Store settings only; the placement node loads the SDK in _open().
        self._settings = {
            "port": port,
            "baudrate": baudrate,
            "motor_ids": motor_ids,
            "default_velocity": default_velocity,
            "default_current": default_current,
            "default_state": default_state,
            "command_interval_s": command_interval_s,
        }
        self._driver = None
        self._logger = get_logger()

    # Properties

    @property
    def finger_names(self) -> list[str]:
        """Human-readable DOF names for the Ruiyan hand."""
        return list(self._FINGER_NAMES)

    def get_detailed_state(self) -> dict[str, Any]:
        """Return detailed per-motor diagnostic information."""
        return self._driver.get_detailed_state()

    # Lifecycle

    def _open(self) -> Any:
        """Create the driver, open the serial port, and start control."""
        from rlinf_dexhand.ruiyan import RuiyanHandDriver

        settings = self._settings.copy()
        parameters = inspect.signature(RuiyanHandDriver).parameters
        if "command_interval_s" not in parameters and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        ):
            if settings.pop("command_interval_s") != 0.001:
                raise RuntimeError(
                    "This RuiyanHandDriver requires an upgrade to set command_interval_s"
                )
        self._driver = RuiyanHandDriver(**settings)
        try:
            self._driver.initialize()
            if self._require_feedback:
                state = getattr(self._driver, "get_detailed_state", dict)()
                if "feedback_valid" not in state:
                    raise RuntimeError(
                        "require_feedback needs RLinf-dexterous-hands>=0.2.0; "
                        'run: pip install -U "RLinf-dexterous-hands>=0.2.0"'
                    )
                deadline = time.monotonic() + 1.0
                while not self._driver.get_detailed_state()["feedback_valid"]:
                    if time.monotonic() >= deadline:
                        self.get_state()  # Raise with the driver's diagnostic fields.
                    time.sleep(0.01)
            return self._driver
        except BaseException:
            self._release(self._driver)
            raise

    def _release(self, device: Any) -> None:
        """Stop the background loop and close the serial port."""
        try:
            device.shutdown()
        finally:
            self._driver = None

    # State

    def get_state(self) -> np.ndarray:
        """Return the latest finger positions normalized to ``[0, 1]``."""
        if self._require_feedback:
            state = self._driver.get_detailed_state()
            if not state["feedback_valid"]:
                raise RuntimeError(
                    "Ruiyan measured feedback is missing or stale: "
                    f"port={state['port']} motor_ids={state['motor_ids']} "
                    f"stale_motor_ids={state['stale_motor_ids']} "
                    f"ages_s={state['feedback_age_s_by_motor']} "
                    f"missing_this_poll={state['missing_motor_ids']}"
                )
            return np.asarray(state["positions"], dtype=np.float32)
        return self._driver.get_state()

    # Commands

    def command(self, action: np.ndarray) -> bool:
        """Set target finger positions normalized to ``[0, 1]``."""
        return self._driver.command(action)

    def reset(self, target_state: np.ndarray | None = None) -> None:
        """Reset hand to the default or specified state."""
        self._driver.reset(target_state)

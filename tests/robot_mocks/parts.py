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

"""Fake parts that scheduler workers can import when a test hosts them."""

import threading
from typing import Any

from rlinf.robotics.parts.base import RobotPart


class GatePart(RobotPart):
    """A part whose ``wait_for_gate`` blocks until ``open_gate`` runs."""

    HOSTED_MAX_CONCURRENCY = 2

    @property
    def observation_features(self) -> dict[str, dict]:
        """Describe an empty observation."""
        return {}

    def _open(self) -> Any:
        self._gate = threading.Event()
        return "gate"

    def get_observation(self) -> dict[str, Any]:
        """Return an empty observation."""
        return {}

    def wait_for_gate(self, timeout: float) -> bool:
        """Block until the gate opens or ``timeout`` passes; return whether it opened."""
        return self._gate.wait(timeout)

    def fail(self, message: str) -> None:
        """Raise ``RuntimeError(message)``, as a driver reports a fault."""
        raise RuntimeError(message)

    def open_gate(self) -> None:
        """Release every caller blocked in :meth:`wait_for_gate`."""
        self._gate.set()

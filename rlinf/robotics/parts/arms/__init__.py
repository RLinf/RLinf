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

"""Arm interfaces and registered hardware backends.

Driver modules load lazily so importing the package does not require every arm
SDK.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    # Static declarations for the names __getattr__ resolves lazily.
    # A test keeps this block synchronized with _MODULE_BY_NAME.
    from .arx5 import ARX5Arm, ARX5State
    from .base import (
        ARM_STATE_FIELDS,
        Arm,
        ArmState,
        BaseArm,
    )
    from .dosw1 import (
        DOSW1Arm,
        DOSW1Connection,
        DOSW1EndEffector,
        DOSW1RobotState,
    )
    from .franka import FrankaRobotState
    from .franka_ros import FrankaROSArm
    from .franky import FrankyArm
    from .gim_arm import (
        GimArm,
        GimArmRobotState,
    )
    from .piper import (
        PiperArm,
        PiperRobotState,
    )
    from .r2 import (
        R2Arm,
        R2Camera,
        R2Connection,
        R2HandView,
        R2IKConfig,
        R2IKResult,
        R2KinematicsAdapter,
        R2MobileBase,
        R2RobotState,
    )
    from .so101 import (
        SO101Arm,
        SO101RobotState,
    )
    from .tianji import (
        TianjiRobotState,
        TianjiROS2Arm,
    )
    from .turtle2 import (
        Turtle2Connection,
        Turtle2RobotState,
    )
    from .ur_rtde import URRobotState, URRTDEArm
    from .yam import (
        YamArm,
        YamRobotState,
    )

_MODULE_BY_NAME: dict[str, str] = {
    "ARX5Arm": ".arx5",
    "ARM_STATE_FIELDS": ".base",
    "ARX5State": ".arx5",
    "Arm": ".base",
    "ArmState": ".base",
    "BaseArm": ".base",
    "DOSW1Arm": ".dosw1",
    "DOSW1RobotState": ".dosw1",
    "DOSW1EndEffector": ".dosw1",
    "DOSW1Connection": ".dosw1",
    "FrankaROSArm": ".franka_ros",
    "FrankaRobotState": ".franka",
    "FrankyArm": ".franky",
    "GimArm": ".gim_arm",
    "GimArmRobotState": ".gim_arm",
    "PiperArm": ".piper",
    "PiperRobotState": ".piper",
    "R2Arm": ".r2",
    "R2Camera": ".r2",
    "R2Connection": ".r2",
    "R2HandView": ".r2",
    "R2IKConfig": ".r2",
    "R2IKResult": ".r2",
    "R2KinematicsAdapter": ".r2",
    "R2MobileBase": ".r2",
    "R2RobotState": ".r2",
    "SO101Arm": ".so101",
    "SO101RobotState": ".so101",
    "TianjiROS2Arm": ".tianji",
    "TianjiRobotState": ".tianji",
    "Turtle2Connection": ".turtle2",
    "Turtle2RobotState": ".turtle2",
    "URRobotState": ".ur_rtde",
    "URRTDEArm": ".ur_rtde",
    "YamArm": ".yam",
    "YamRobotState": ".yam",
}

__all__ = [
    "ARM_STATE_FIELDS",
    "ARX5Arm",
    "ARX5State",
    "Arm",
    "ArmState",
    "BaseArm",
    "DOSW1Arm",
    "DOSW1Connection",
    "DOSW1EndEffector",
    "DOSW1RobotState",
    "FrankaROSArm",
    "FrankaRobotState",
    "FrankyArm",
    "GimArm",
    "GimArmRobotState",
    "PiperArm",
    "PiperRobotState",
    "R2Arm",
    "R2Camera",
    "R2Connection",
    "R2HandView",
    "R2IKConfig",
    "R2IKResult",
    "R2KinematicsAdapter",
    "R2MobileBase",
    "R2RobotState",
    "SO101Arm",
    "SO101RobotState",
    "TianjiROS2Arm",
    "TianjiRobotState",
    "Turtle2Connection",
    "Turtle2RobotState",
    "URRTDEArm",
    "URRobotState",
    "YamArm",
    "YamRobotState",
]


def load_drivers() -> None:
    """Import all arm modules to populate the backend registry."""
    for module_name in sorted(set(_MODULE_BY_NAME.values())):
        import_module(module_name, __name__)


def __getattr__(name: str) -> Any:
    """Load an arm module only when one of its symbols is requested."""
    module_name = _MODULE_BY_NAME.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value

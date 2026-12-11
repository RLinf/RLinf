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

"""Built-in robot compositions and their hardware configurations.

Importing this package registers each robot type and its discovery metadata.
"""

from .dosw1 import DOSW1Robot, DOSW1RobotConfig
from .dual_arx5 import DualARX5Config, DualARX5Robot
from .dual_franka import DualFrankaConfig, DualFrankaRobot
from .dual_yam import DualYamConfig, DualYamRobot
from .franka import FrankaConfig, FrankaRobot
from .gim_arm import GimArmConfig, GimArmRobot
from .kuavo import KuavoRobot, KuavoRobotConfig
from .lekiwi import LeKiwiConfig, LeKiwiRobot
from .piper import PiperConfig, PiperRobot
from .r2 import R2Config, R2Robot
from .so101 import SO101Config, SO101Robot
from .turtle2 import Turtle2Config, Turtle2Robot
from .ur5e import UR5eConfig, UR5eRobot

__all__ = [
    "DOSW1Robot",
    "DOSW1RobotConfig",
    "DualARX5Config",
    "DualARX5Robot",
    "DualFrankaConfig",
    "DualFrankaRobot",
    "DualYamConfig",
    "DualYamRobot",
    "FrankaConfig",
    "FrankaRobot",
    "GimArmConfig",
    "GimArmRobot",
    "KuavoRobot",
    "KuavoRobotConfig",
    "LeKiwiConfig",
    "LeKiwiRobot",
    "PiperConfig",
    "PiperRobot",
    "R2Config",
    "R2Robot",
    "SO101Config",
    "SO101Robot",
    "Turtle2Config",
    "Turtle2Robot",
    "UR5eConfig",
    "UR5eRobot",
]

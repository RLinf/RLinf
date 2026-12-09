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

"""One Tianji controller owns both arms, DAS grippers and wrist cameras."""

from dataclasses import dataclass

from ..discovery import RobotConfig
from ..parts.arms.base import Arm
from ..robot import Robot


@dataclass
class TianjiConfig(RobotConfig):
    """Node-local vendor runtime, calibration, and physical startup settings."""

    robot_ip: str = ""
    """Controller IPv4 address. An empty value uses the station profile."""

    runtime_dir: str = ""
    profile_path: str | None = None
    enable_hardware: bool = False
    confirmed_estop: bool = False
    confirmed_joint_mapping: bool = False
    confirmed_robot_model: str = ""
    startup_front_model: str | None = None
    front_gripper_aperture_m: float | None = None
    right_max_joint_step_rad: float | None = None
    post_front_reset_delay_s: float = 0.0
    collection_start_tcp: list[list[float]] | None = None
    policy_view_right_joints_deg: list[float] | None = None


class TianjiRobot(Robot):
    """A single native device session for the complete dual-arm station."""

    ROBOT_TYPE = "Tianji"
    BACKEND = "tianji"

    @classmethod
    def build(
        cls, config: TianjiConfig, *, node_rank: int | None = None
    ) -> "TianjiRobot":
        """Declare the station without opening the vendor SDK or DAS devices."""
        return cls(
            station=Arm.backend(cls.BACKEND).declare(
                config.robot_ip,
                runtime_dir=config.runtime_dir,
                profile_path=config.profile_path,
                right_max_joint_step_rad=config.right_max_joint_step_rad,
                post_front_reset_delay_s=config.post_front_reset_delay_s,
                collection_start_tcp=config.collection_start_tcp,
                policy_view_right_joints_deg=config.policy_view_right_joints_deg,
                enable_hardware=config.enable_hardware,
                confirmed_estop=config.confirmed_estop,
                confirmed_joint_mapping=config.confirmed_joint_mapping,
                confirmed_robot_model=config.confirmed_robot_model,
                startup_front_model=config.startup_front_model,
                front_gripper_aperture_m=config.front_gripper_aperture_m,
                node_rank=node_rank,
            )
        )


TianjiRobot.register_type(TianjiConfig)

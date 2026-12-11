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

"""Tianji Marvin M6: two 7-DOF arms on one stand."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from ..discovery import RobotConfig
from ..parts.base import PartGroup
from ..parts.cameras import Camera
from ..robot import Robot

#: Arm sides a Marvin carries, in the order actions and observations use.
TIANJI_ARM_SIDES: tuple[str, ...] = ("left", "right")


class TianjiRobot(Robot):
    """Composable Tianji Marvin M6 dual-arm robot.

    The tree is ``left`` and ``right`` groups, each holding ``arm`` and any
    wrist cameras, plus the head (global-view) cameras on the mast above the
    stand at the root -- the same shape as :class:`DualFrankaRobot`.
    """

    ROBOT_TYPE = "Tianji"

    BACKEND: str = "tianji_ros2"
    """Registered arm backend; :attr:`TianjiConfig.backend` may select another."""

    @classmethod
    def build_arms(
        cls,
        *,
        robot_ip: str,
        node_rank: int,
        sides: tuple[str, ...] = TIANJI_ARM_SIDES,
        backend: Optional[str] = None,
        arm_settings: Optional[Mapping[str, Mapping[str, Any]]] = None,
        arm_cameras: Optional[Mapping[str, Mapping[str, Any]]] = None,
        camera_node_rank: Optional[int] = None,
        worker_rank: int = 0,
        env_idx: int = 0,
    ) -> dict[str, Any]:
        """Return one group per side: the arm and its wrist cameras.

        Args:
            arm_settings: Per-side constructor settings for the arm backend,
                e.g. ``{"left": {"trajectory_action": "..."}}``.
            camera_node_rank: Node the wrist cameras are plugged into, which
                need not be the node running the arm controllers.
        """
        from ..parts.arms import Arm

        arm_cls = Arm.backend(backend or cls.BACKEND)
        groups: dict[str, Any] = {}
        for side in sides:
            if side not in TIANJI_ARM_SIDES:
                raise ValueError(
                    f"A Tianji arm side is one of {TIANJI_ARM_SIDES}, got {side!r}."
                )
            parts: dict[str, Any] = {
                "arm": arm_cls.declare(
                    robot_ip,
                    side=side,
                    **dict((arm_settings or {}).get(side) or {}),
                    node_rank=node_rank,
                    worker_name=f"{cls.ROBOT_TYPE}Arm-{side}-{worker_rank}-{env_idx}",
                )
            }
            parts.update(
                Camera.declare(
                    (arm_cameras or {}).get(side), node_rank=camera_node_rank
                )
            )
            groups[side] = PartGroup(**parts)
        return groups

    @classmethod
    def build(
        cls,
        *,
        robot_ip: str,
        node_rank: int,
        sides: tuple[str, ...] = TIANJI_ARM_SIDES,
        backend: Optional[str] = None,
        arm_settings: Optional[Mapping[str, Mapping[str, Any]]] = None,
        arm_cameras: Optional[Mapping[str, Mapping[str, Any]]] = None,
        cameras: Optional[Mapping[str, Any]] = None,
        camera_node_rank: Optional[int] = None,
        env_idx: int = 0,
        worker_rank: int = 0,
    ) -> "TianjiRobot":
        """Compose a Marvin from its arm groups and head cameras.

        ``node_rank`` places the arms; ``camera_node_rank`` places every camera.
        """
        return cls(
            **cls.build_arms(
                robot_ip=robot_ip,
                node_rank=node_rank,
                sides=sides,
                backend=backend,
                arm_settings=arm_settings,
                arm_cameras=arm_cameras,
                camera_node_rank=camera_node_rank,
                worker_rank=worker_rank,
                env_idx=env_idx,
            ),
            **Camera.declare(cameras, node_rank=camera_node_rank),
        )

    def disconnect(self) -> None:
        """Latch shutdown on both arms, then tear down as usual.

        Parts disconnect one after another, and each waits for its own
        cancellation to be confirmed. Latching both first means a slow
        teardown on one arm never delays stopping the other, or lets it
        accept a goal in the meantime.
        """
        arms = [
            self.child(side).child("arm")
            for side in TIANJI_ARM_SIDES
            if side in self.children
        ]
        try:
            for arm in arms:
                if arm.is_connected:
                    arm.begin_disconnect()
        finally:
            super().disconnect()


@dataclass
class TianjiConfig(RobotConfig):
    """Configuration for a Tianji Marvin M6 dual-arm robot."""

    backend: Optional[str] = None
    """Arm backend. ``None`` uses :attr:`TianjiRobot.BACKEND`."""

    robot_ip: str = "192.168.1.190"
    """Controller IP. Informational for the ROS2 backend."""

    arm_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Per-side arm backend settings, keyed ``left``/``right``: ``speed``,
    ``step_goal_time``, ``joint_names``, ``trajectory_action``,
    ``joint_states_topic``."""

    left_camera_serials: Optional[list[str]] = None
    """Left wrist camera serial(s)."""

    right_camera_serials: Optional[list[str]] = None
    """Right wrist camera serial(s)."""

    head_camera_serials: Optional[list[str]] = None
    """Head (global-view) camera serial(s), on the mast above the stand
    (``camera_mount`` Rev B: a D435 and an Astra S36, pitched 30 degrees down).
    Frames are named ``head_1``, ``head_2``, ... in this order."""

    camera_type: str = "realsense"
    """Wrist camera backend: ``"realsense"``, ``"zed"``, or ``"lumos"``."""

    head_camera_type: Optional[str] = None
    """Head camera backend. ``None`` uses :attr:`camera_type`."""

    controller_node_rank: Optional[int] = None
    """Node rank where the arm parts run. ``None`` co-locates them with the
    env worker. Cameras always stay on the env worker's node."""

    def __post_init__(self) -> None:
        """Validate and normalise the configuration."""
        assert isinstance(self.node_rank, int), (
            f"'node_rank' in Tianji config must be an integer. "
            f"But got {type(self.node_rank)}."
        )
        settings = dict(self.arm_settings or {})
        unknown = set(settings) - set(TIANJI_ARM_SIDES)
        if unknown:
            raise ValueError(
                f"'arm_settings' is keyed by arm side {TIANJI_ARM_SIDES}, got "
                f"{sorted(unknown)}."
            )
        self.arm_settings = {side: dict(v or {}) for side, v in settings.items()}
        for name in (
            "left_camera_serials",
            "right_camera_serials",
            "head_camera_serials",
        ):
            serials = getattr(self, name)
            if serials:
                setattr(self, name, [str(serial) for serial in serials])


TianjiRobot.register_type(TianjiConfig)

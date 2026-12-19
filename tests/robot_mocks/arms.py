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

"""Fake arm SDKs: franky, ROS, lerobot, pyAgxArm, i2rt, and ur_rtde."""

from __future__ import annotations

import importlib.machinery
import threading
import time
import types
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from ._fakes import module, package

#: Reachable, nonzero arm state used by the fake SDKs.
HOME_JOINTS = (0.0, -0.4, 0.0, -2.0, 0.0, 1.6, 0.8)
HOME_TCP = (0.4, 0.0, 0.3, 0.0, 1.0, 0.0, 0.0)


def franky() -> types.ModuleType:
    """Return a ``franky`` module that reports a fixed robot pose."""

    class RealtimeConfig(Enum):
        Enforce = 0
        Ignore = 1

    class Affine:
        def __init__(self, matrix=None):
            self.matrix = matrix
            self.translation = np.asarray(HOME_TCP[:3], dtype=np.float64)
            self.quaternion = np.asarray(HOME_TCP[3:], dtype=np.float64)

    class Gripper:
        """Franka Hand as libfranka exposes it: a width, in metres."""

        #: Stroke of the Franka Hand.
        MAX_WIDTH = 0.08

        def __init__(self, *_args, **_kwargs):
            self.width = 0.04
            self.max_width = self.MAX_WIDTH
            #: Commands received, for assertions.
            self.commands: list[Any] = []

        def open(self, speed):
            self.commands.append(("open", speed))
            self.width = self.max_width

        def move(self, width, speed):
            self.commands.append(("move", width, speed))
            self.width = width

        def grasp(self, width, speed, force, epsilon_inner=0.0, epsilon_outer=0.0):
            self.commands.append(("grasp", width, speed, force))
            self.width = width

        def stop(self):
            self.commands.append(("stop",))

    class Model:
        def zero_jacobian(self, _frame, _state):
            return np.zeros((6, 7))

    class Robot:
        instances: list[Any] = []

        def __init__(self, ip, *, realtime_config=RealtimeConfig.Enforce):
            self.instances.append(self)
            self.ip = ip
            self.realtime_config = realtime_config
            self.relative_dynamics_factor = 1.0
            self.model = Model()
            self.moved = []
            self.is_in_control = False
            self.motion_error: Exception | None = None
            self.recovery_count = 0
            self.trackers: list[Any] = []

        @property
        def state(self):
            return types.SimpleNamespace(
                O_T_EE=Affine(),
                q=np.asarray(HOME_JOINTS, dtype=np.float64),
                dq=np.zeros(7),
                # Wrench in the stiffness frame, which is what the arm reads.
                K_F_ext_hat_K=np.zeros(6),
                O_F_ext_hat_K=np.zeros(6),
                elbow=np.zeros(2),
            )

        def recover_from_errors(self):
            self.recovery_count += 1
            return True

        def set_collision_behavior(self, *_args):
            return True

        def move(self, motion):
            self.moved.append(motion)

        def join_motion(self):
            if self.motion_error is not None:
                error, self.motion_error = self.motion_error, None
                raise error
            return True

        def poll_motion(self):
            if self.is_in_control:
                return False
            return self.join_motion()

    class _Tracker:
        """Record impedance targets for assertions."""

        def __init__(self, robot, **kwargs):
            self._robot = robot
            robot.is_in_control = True
            robot.trackers.append(self)
            self.settings = kwargs
            self.targets: list[Any] = []
            self.gains: list[dict[str, Any]] = []

        @property
        def is_running(self):
            return self._robot.is_in_control

        def set_target(self, target, **kwargs):
            self.targets.append((target, kwargs))

        def set_gains(self, **kwargs):
            # The real tracker retunes a running loop; only the clips need a
            # rebuild, which is why the driver calls this for gains alone.
            self.gains.append(kwargs)

        def stop(self):
            self._robot.is_in_control = False
            self._robot.join_motion()

    return module(
        "franky",
        Robot=Robot,
        RealtimeConfig=RealtimeConfig,
        Gripper=Gripper,
        Affine=Affine,
        Frame=types.SimpleNamespace(EndEffector="EndEffector"),
        JointImpedanceTracker=_Tracker,
        CartesianImpedanceTracker=_Tracker,
        JointMotion=lambda *a, **k: ("joint", a, k),
        CartesianMotion=lambda *a, **k: ("cartesian", a, k),
        RelativeDynamicsFactor=lambda *a, **k: ("rdf", a, k),
        # A joint waypoint, which a reset motion is built from.
        JointState=lambda position=None, **_k: types.SimpleNamespace(
            position=np.asarray(
                HOME_JOINTS if position is None else position, dtype=np.float64
            )
        ),
        ReferenceType=types.SimpleNamespace(Absolute="Absolute"),
    )


def ros() -> dict[str, types.ModuleType]:
    """Return fake ``rospy`` and Franka ROS message modules."""
    published: list[tuple[str, Any]] = []

    class Publisher:
        """Record the declared message type and published messages."""

        def __init__(self, name, data_class, **_kwargs):
            self.name = name
            self.data_class = data_class

        def publish(self, message):
            published.append((self.name, message))

    class Subscriber:
        """Deliver an initial message when the subscriber is created."""

        def __init__(self, name, data_class, callback, **_kwargs):
            self.name = name
            self.callback = callback
            self.data_class = data_class
            self.publish()

        def publish(self, message=None):
            """Publish a supplied or default message to the topic."""
            self.callback(message if message is not None else self.data_class())

    class _Timer:
        """Run a ROS timer callback on a daemon thread."""

        def __init__(self, period, callback, oneshot=False, **_kwargs):
            self.period = float(period)
            self.callback = callback
            self._running = True
            self._thread = threading.Thread(target=self._tick, daemon=True)
            self._thread.start()

        def _tick(self):
            while self._running:
                time.sleep(max(self.period, 0.001))
                if not self._running:
                    return
                try:
                    self.callback(types.SimpleNamespace(current_real=0.0))
                except Exception:  # pragma: no cover - a timer must not die
                    return

        def shutdown(self):
            self._running = False

    def _message(**fields):
        """Create a message class with default fields."""

        names = list(fields)

        def __init__(self, *positional, **overrides):
            # ROS message types take their fields positionally too, which is
            # how geometry_msgs.Point(x, y, z) is spelled at the call site.
            values = dict(fields)
            values.update(dict(zip(names, positional)))
            values.update(overrides)
            for name, value in values.items():
                setattr(self, name, value)

        return type("Message", (), {"__init__": __init__, "_fields": fields})

    rospy = module(
        "rospy",
        init_node=lambda *a, **k: None,
        Publisher=Publisher,
        Subscriber=Subscriber,
        Message=object,
        set_param=lambda *a, **k: None,
        get_param=lambda *a, **k: None,
        Time=types.SimpleNamespace(now=lambda: 0.0),
        Duration=lambda seconds: seconds,
        Timer=_Timer,
        Rate=lambda _hz: types.SimpleNamespace(sleep=lambda: None),
        sleep=lambda _seconds: None,
        loginfo=lambda *_a, **_k: None,
        logwarn=lambda *_a, **_k: None,
        is_shutdown=lambda: False,
        signal_shutdown=lambda *_a: None,
    )
    rospy.published = published

    class _PoseMsg:
        def __init__(self, position=None, orientation=None) -> None:
            self.position = (
                position
                if position is not None
                else types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
            )
            self.orientation = (
                orientation
                if orientation is not None
                else types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
            )

    class _TwistMsg:
        def __init__(self, linear=None, angular=None) -> None:
            self.linear = (
                linear
                if linear is not None
                else types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
            )
            self.angular = (
                angular
                if angular is not None
                else types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
            )

    class _WrenchMsg:
        def __init__(self, force=None, torque=None) -> None:
            self.force = (
                force
                if force is not None
                else types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
            )
            self.torque = (
                torque
                if torque is not None
                else types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
            )

    class _WrenchStampedMsg:
        def __init__(self, header=None, wrench=None) -> None:
            self.header = (
                header
                if header is not None
                else types.SimpleNamespace(stamp=0.0, frame_id="")
            )
            self.wrench = wrench if wrench is not None else _WrenchMsg()

    pose = _message(
        header=types.SimpleNamespace(stamp=0.0, frame_id=""),
        pose=types.SimpleNamespace(
            position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
    )
    geometry = module(
        "geometry_msgs.msg",
        PoseStamped=pose,
        Pose=_PoseMsg,
        Point=_message(x=0.0, y=0.0, z=0.0),
        Quaternion=_message(x=0.0, y=0.0, z=0.0, w=1.0),
        Vector3=_message(x=0.0, y=0.0, z=0.0),
        Twist=_TwistMsg,
        Wrench=_WrenchMsg,
        WrenchStamped=_WrenchStampedMsg,
    )
    franka_msgs = module(
        "franka_msgs.msg",
        FrankaState=_message(
            # Column-major, as libfranka publishes it.
            O_T_EE=list(np.eye(4).flatten(order="F")),
            q=list(HOME_JOINTS),
            dq=[0.0] * 7,
            # Wrench in the stiffness frame; the arm reads force and torque
            # out of this one message.
            K_F_ext_hat_K=[0.0] * 6,
            O_F_ext_hat_K=[0.0] * 6,
            robot_mode=2,
        ),
        ErrorRecoveryActionGoal=_message(),
    )
    serl = module(
        "serl_franka_controllers.msg", ZeroJacobian=_message(zero_jacobian=[0.0] * 42)
    )
    reconfigure = module(
        "dynamic_reconfigure.client",
        Client=lambda *a, **k: types.SimpleNamespace(
            update_configuration=lambda *_: None
        ),
    )

    def _gripper_goal():
        """Create a gripper goal with writable command fields."""
        return types.SimpleNamespace(
            width=0.0,
            speed=0.0,
            force=0.0,
            epsilon=types.SimpleNamespace(inner=0.0, outer=0.0),
        )

    gripper_msgs = module(
        "franka_gripper.msg",
        GraspActionGoal=_message(goal=_gripper_goal()),
        MoveActionGoal=_message(goal=_gripper_goal()),
    )

    class _ImuMsg:
        def __init__(self) -> None:
            self.header = types.SimpleNamespace(stamp=0.0, frame_id="")
            self.orientation = types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
            self.angular_velocity = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)
            self.linear_acceleration = types.SimpleNamespace(x=0.0, y=0.0, z=0.0)

    sensor_msgs = module(
        "sensor_msgs.msg",
        JointState=_message(
            name=[],
            position=[0.0, 0.0],
            velocity=[],
            effort=[],
        ),
        Image=_message(
            height=480,
            width=640,
            encoding="rgb8",
            data=bytes(480 * 640 * 3),
        ),
        CompressedImage=_message(
            format="jpeg",
            data=bytes(480 * 640 * 3),
        ),
        Imu=_ImuMsg,
        BatteryState=_message(percentage=95.0),
    )
    bridge = module(
        "cv_bridge",
        CvBridge=lambda: types.SimpleNamespace(
            imgmsg_to_cv2=lambda *_a, **_k: np.zeros((48, 64, 3), dtype=np.uint8)
        ),
    )

    made = {
        "rospy": rospy,
        "geometry_msgs": module("geometry_msgs"),
        "geometry_msgs.msg": geometry,
        "franka_msgs": module("franka_msgs"),
        "franka_msgs.msg": franka_msgs,
        "serl_franka_controllers": module("serl_franka_controllers"),
        "serl_franka_controllers.msg": serl,
        "dynamic_reconfigure": module("dynamic_reconfigure"),
        "dynamic_reconfigure.client": reconfigure,
        "franka_gripper": module("franka_gripper"),
        "franka_gripper.msg": gripper_msgs,
        "sensor_msgs": module("sensor_msgs"),
        "sensor_msgs.msg": sensor_msgs,
        "cv_bridge": bridge,
    }
    for dotted, leaf in (
        ("geometry_msgs", geometry),
        ("franka_msgs", franka_msgs),
        ("serl_franka_controllers", serl),
        ("dynamic_reconfigure", reconfigure),
        ("franka_gripper", gripper_msgs),
        ("sensor_msgs", sensor_msgs),
    ):
        setattr(made[dotted], dotted.split(".")[-1] if False else "msg", leaf)
    made["dynamic_reconfigure"].client = reconfigure
    return made


def lerobot() -> dict[str, types.ModuleType]:
    """Fake lerobot package exposing an SO-101 follower.

    The follower holds one position per motor in lerobot's own units --
    degrees for the arm joints, ``0..100`` for the gripper -- so a test can
    assert that the driver converts rather than passes values through.
    """

    class FakeSO101FollowerConfig:
        def __init__(
            self,
            port: str,
            id: Any = None,
            cameras: Any = None,
            max_relative_target: Any = None,
            use_degrees: bool = False,
            **extra: Any,
        ) -> None:
            self.port = port
            self.id = id
            self.cameras = dict(cameras or {})
            self.max_relative_target = max_relative_target
            self.use_degrees = use_degrees
            self.extra = extra

    class FakeSO101Bus:
        """The motor bus lerobot exposes on a follower."""

        def __init__(self, owner: Any) -> None:
            self.owner = owner

        def disable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
            self.owner.teardown.append(("disable_torque", motors))

    class FakeSO101Follower:
        instances: list[Any] = []

        #: Set false to model an arm whose calibration file is missing.
        calibrated = True

        #: Opening the jaws cannot close past, modelling something held
        #: between them. ``None`` lets them reach whatever is commanded.
        jaw_limit: Any = None

        #: Travel per reading, modelling jaws that take several polls to
        #: arrive. ``None`` puts them there at once.
        jaw_step: Any = None

        #: Readings after a command during which the jaws have not visibly
        #: moved yet, modelling a servo getting under way.
        jaw_lag: int = 1

        def __init__(self, config: Any) -> None:
            type(self).instances.append(self)
            self.config = config
            self.bus = FakeSO101Bus(self)
            # Ordered record of the shutdown, so a test can show the gripper
            # is freed before the bus closes.
            self.teardown: list[tuple[str, Any]] = []
            self.jaw_goal: Any = None
            self.jaw_reads = 0
            self.is_connected = False
            self.is_calibrated = type(self).calibrated
            self.calibrate_calls = 0
            # lerobot's base class always sets this, from the arm's id.
            self.calibration_fpath = (
                Path.home()
                / ".cache/huggingface/lerobot/calibration/robots/so101_follower"
                / f"{config.id}.json"
            )
            self.sent: list[dict[str, float]] = []
            self.positions = {
                "shoulder_pan.pos": 0.0,
                "shoulder_lift.pos": 0.0,
                "elbow_flex.pos": 0.0,
                "wrist_flex.pos": 0.0,
                "wrist_roll.pos": 0.0,
                "gripper.pos": 0.0,
            }

        def connect(self, calibrate: bool = True) -> None:
            self.is_connected = True
            if calibrate:
                self.calibrate()

        def calibrate(self) -> None:
            # The real one blocks on input(); count calls so a test can show
            # the driver never reaches it.
            self.calibrate_calls += 1

        def disconnect(self) -> None:
            self.teardown.append(("disconnect", None))
            self.is_connected = False

        def get_observation(self) -> dict[str, float]:
            step = type(self).jaw_step
            if step is not None:
                # Real jaws cover ground over several reads, and barely move
                # on the first one after a command.
                goal, at = self.jaw_goal, self.positions["gripper.pos"]
                if goal is not None and self.jaw_reads < type(self).jaw_lag:
                    # Still getting under way: nothing has moved yet.
                    self.jaw_reads += 1
                    return dict(self.positions)
                if goal is not None and at != goal:
                    travel = min(float(step), abs(goal - at))
                    at += travel if goal > at else -travel
                    limit = type(self).jaw_limit
                    self.positions["gripper.pos"] = (
                        at if limit is None else max(at, float(limit))
                    )
            return dict(self.positions)

        def send_action(self, action: dict[str, float]) -> dict[str, float]:
            self.sent.append(dict(action))
            if "gripper.pos" in action:
                self.jaw_goal = float(action["gripper.pos"])
                self.jaw_reads = 0
            if type(self).jaw_step is not None:
                # Arrival is the reader's job while the jaws are travelling.
                return dict(action)
            self.positions.update(action)
            limit = type(self).jaw_limit
            if limit is not None and "gripper.pos" in action:
                # Jaws that meet something stop there, whatever was asked for.
                self.positions["gripper.pos"] = max(
                    float(action["gripper.pos"]), float(limit)
                )
            return dict(action)

    made = {parent.__name__: parent for parent in package("lerobot.robots.so_follower")}
    # lerobot 0.4 merged the SO-family followers into so_follower; the driver
    # prefers that path and falls back to the older one, so fake both.
    for leaf in ("so_follower", "so101_follower"):
        follower = module(
            f"lerobot.robots.{leaf}",
            SO101Follower=FakeSO101Follower,
            SO101FollowerConfig=FakeSO101FollowerConfig,
        )
        made[f"lerobot.robots.{leaf}"] = follower
        setattr(made["lerobot.robots"], leaf, follower)
    made["lerobot"].robots = made["lerobot.robots"]

    class FakeSO101LeaderConfig:
        def __init__(
            self, port: str, id: Any = None, use_degrees: bool = True, **extra: Any
        ) -> None:
            self.port = port
            self.id = id
            self.use_degrees = use_degrees

    class FakeSO101LeaderBus:
        """Small bus surface used by the leader reset trajectory."""

        def __init__(self, owner: Any) -> None:
            self.owner = owner

        def sync_write(self, register: str, values: dict[str, float]) -> None:
            assert register == "Goal_Position"
            for motor, value in values.items():
                self.owner.positions[f"{motor}.pos"] = value

        def enable_torque(self) -> None:
            self.owner.torque_enabled = True

        def disable_torque(self) -> None:
            self.owner.torque_enabled = False

    class FakeSO101Leader:
        #: Set false to model a leader whose calibration file is missing.
        calibrated = True

        def __init__(self, config: Any) -> None:
            self.config = config
            self.bus = FakeSO101LeaderBus(self)
            self.is_connected = False
            self.torque_enabled = False
            self.is_calibrated = type(self).calibrated
            self.calibrate_calls = 0
            # lerobot's base class always sets this, from the arm's id.
            self.calibration_fpath = (
                Path.home()
                / ".cache/huggingface/lerobot/calibration/teleoperators/so101_leader"
                / f"{config.id}.json"
            )
            # Degrees and lerobot's 0..100 gripper, as the hardware reports.
            self.positions = {
                "shoulder_pan.pos": 0.0,
                "shoulder_lift.pos": 0.0,
                "elbow_flex.pos": 0.0,
                "wrist_flex.pos": 0.0,
                "wrist_roll.pos": 0.0,
                "gripper.pos": 0.0,
            }

        def connect(self, calibrate: bool = True) -> None:
            self.is_connected = True
            if calibrate:
                self.calibrate()

        def calibrate(self) -> None:
            self.calibrate_calls += 1

        def disconnect(self) -> None:
            self.is_connected = False

        def get_action(self) -> dict[str, float]:
            return dict(self.positions)

    for parent in package("lerobot.teleoperators.so_leader"):
        made.setdefault(parent.__name__, parent)
    for leaf in ("so_leader", "so101_leader"):
        leader = module(
            f"lerobot.teleoperators.{leaf}",
            SO101Leader=FakeSO101Leader,
            SO101LeaderConfig=FakeSO101LeaderConfig,
        )
        made[f"lerobot.teleoperators.{leaf}"] = leader
        setattr(made["lerobot.teleoperators"], leaf, leader)
    made["lerobot"].teleoperators = made["lerobot.teleoperators"]
    # Only the robot and teleoperator modules are faked. Where lerobot is
    # installed, the rest of it, such as the dataset writer, stays importable.
    installed = importlib.machinery.PathFinder.find_spec("lerobot")
    if installed is not None and installed.submodule_search_locations:
        made["lerobot"].__path__ = list(installed.submodule_search_locations)
    # The driver gates on the Feetech SDK, which lerobot's feetech extra brings.
    made["scservo_sdk"] = module("scservo_sdk")

    class FakeMotor:
        """A motor entry; the bus keys it by name and stores its id."""

        def __init__(self, motor_id: int, model: str, norm_mode: Any) -> None:
            self.id = motor_id
            self.model = model
            self.norm_mode = norm_mode

    class _MotorNormMode:
        RANGE_M100_100 = "RANGE_M100_100"
        RANGE_M1_1 = "RANGE_M1_1"

    class FakeFeetechMotorsBus:
        """Feetech serial bus that holds per-wheel velocity in raw units.

        Raw velocity values are stored and read back unchanged, so a test can
        assert that the driver converts between body and wheel frames rather
        than passing values through.
        """

        instances: list[Any] = []
        fail_connect = False
        fail_read = False
        fail_write = False

        def __init__(self, port: str, motors: dict[str, Any], calibration: Any = None):
            type(self).instances.append(self)
            self.port = port
            self.motors = dict(motors)
            self._connected = False
            self.velocity = dict.fromkeys(self.motors, 0)
            self.mode = dict.fromkeys(self.motors, 0)
            self.torque = dict.fromkeys(self.motors, False)
            self.commands: list[dict[str, int]] = []
            self.writes: list[tuple[str, str, int]] = []
            self.disable_calls = 0
            self.enable_calls = 0

        @property
        def is_connected(self) -> bool:
            return self._connected

        def connect(self, handshake: bool = True) -> None:
            if type(self).fail_connect:
                raise OSError("simulated USB open failure")
            self._connected = True

        def disconnect(self, disable_torque: bool = True) -> None:
            self._connected = False

        def read(self, data_name: str, motor: str, **kwargs: Any) -> int:
            if type(self).fail_read:
                raise OSError("simulated read failure")
            if data_name != "Present_Velocity":
                raise KeyError(data_name)
            return self.velocity[motor]

        def sync_read(
            self, data_name: str, motors: Any = None, **kwargs: Any
        ) -> dict[str, int]:
            if type(self).fail_read:
                raise OSError("simulated read failure")
            if data_name != "Present_Velocity":
                raise KeyError(data_name)
            names = list(self.motors) if motors is None else motors
            return {name: self.velocity[name] for name in names}

        def write(self, data_name: str, motor: str, value: int, **kwargs: Any) -> None:
            if type(self).fail_write:
                raise OSError("simulated write failure")
            self.writes.append((data_name, motor, value))
            if data_name == "Goal_Velocity":
                self.velocity[motor] = value
            elif data_name == "Operating_Mode":
                self.mode[motor] = value

        def sync_write(
            self, data_name: str, values: dict[str, int], **kwargs: Any
        ) -> None:
            if type(self).fail_write:
                raise OSError("simulated write failure")
            if data_name == "Goal_Velocity":
                self.commands.append(dict(values))
                self.velocity.update(values)

        def enable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
            self.enable_calls += 1
            for name in self._names(motors):
                self.torque[name] = True

        def disable_torque(self, motors: Any = None, num_retry: int = 0) -> None:
            self.disable_calls += 1
            for name in self._names(motors):
                self.torque[name] = False

        def _names(self, motors: Any) -> list[str]:
            if motors is None:
                return list(self.motors)
            return list(motors) if isinstance(motors, (list, tuple)) else [motors]

    motors = module(
        "lerobot.motors",
        Motor=FakeMotor,
        MotorNormMode=_MotorNormMode,
    )
    feetech = module("lerobot.motors.feetech", FeetechMotorsBus=FakeFeetechMotorsBus)
    motors.feetech = feetech
    made["lerobot.motors"] = motors
    made["lerobot.motors.feetech"] = feetech
    made["lerobot"].motors = motors
    return made


def pyagxarm() -> dict[str, types.ModuleType]:
    """Fake ``pyAgxArm`` exposing an AgileX Piper arm and its gripper.

    Holds radians and metres, as the real SDK reports, so a test can assert
    that RLinf carries the gripper as a fraction and the pose as a quaternion.
    """

    class ArmModel:
        NERO = "nero"
        PIPER = "piper"
        PIPER_H = "piper_h"
        PIPER_L = "piper_l"
        PIPER_X = "piper_x"

    class PiperFW:
        DEFAULT = "default"
        V183 = "v183"
        V188 = "v188"
        V189 = "v189"

    class NeroFW:
        DEFAULT = "default"

    #: Travel the real SDK reports for the standard piper.
    LIMITS = [
        [-2.617994, 2.617994],
        [0.0, 3.141593],
        [-2.967060, 0.0],
        [-1.745330, 1.745330],
        [-1.221730, 1.221730],
        [-2.094396, 2.094396],
    ]

    def create_agx_arm_config(
        robot="piper", comm="can", firmeware_version="default", **kwargs
    ):
        names = [f"joint{index}" for index in range(1, 7)]
        return {
            "robot": robot,
            "firmeware_version": firmeware_version,
            "joint_names": names,
            "joint_limits": dict(zip(names, LIMITS)),
            "comm": {"type": comm, "can": dict(kwargs)},
        }

    class Message:
        """The SDK wraps every reading with its rate and timestamp."""

        def __init__(self, msg):
            self.msg = msg
            self.hz = 100.0
            self.timestamp = 0.0

    class GripperStatus:
        def __init__(self):
            # Width in metres, as the real gripper reports.
            self.value = 0.0
            self.force = 1.0
            self.mode = "width"
            self.foc_status = types.SimpleNamespace(
                driver_enable_status=True, driver_error_status=False
            )

    class FakeGripper:
        def __init__(self):
            self.status = GripperStatus()
            self.sent: list[dict[str, float]] = []

        def get_gripper_status(self):
            return Message(self.status)

        def move_gripper_m(self, value=0.0, force=1.0):
            self.sent.append({"value": value, "force": force})
            self.status.value = value
            self.status.force = force

        def move_gripper_deg(self, value=0.0, force=1.0):
            self.sent.append({"deg": value, "force": force})

    class FakeArm:
        #: Set false to model an arm whose motors refuse to enable.
        enables = True
        #: What get_firmware() reports; None models an arm that will not say.
        firmware_version = "S-V1.8-9"

        class OPTIONS:
            class EFFECTOR:
                AGX_GRIPPER = "agx_gripper"
                REVO2 = "revo2"

            class MOTION_MODE:
                J = "j"

            class INSTALLATION_POS:
                HORIZONTAL = "horizontal"

        def __init__(self, config):
            self.config = config
            self.joint_nums = 6
            self._connected = False
            self.effector = None
            self.speed_percent = None
            self.sent: list[list[float]] = []
            self.cleared = 0
            self.enabled = False
            self.joints = [0.0] * 6
            self.pose = [0.3, 0.0, 0.2, 0.0, 0.0, 0.0]

        def init_effector(self, effector):
            if self.effector is not None:
                raise RuntimeError("an effector is already initialised")
            self.effector = FakeGripper()
            return self.effector

        def connect(self, start_read_thread=True):
            self._connected = True

        def disconnect(self, join_timeout=1.0):
            self._connected = False

        def is_connected(self):
            return self._connected

        def is_ok(self):
            return self._connected

        def get_fps(self):
            return 100.0

        def get_firmware(self, timeout=1.0, min_interval=1.0):
            return (
                {"software_version": type(self).firmware_version}
                if self._connected
                else None
            )

        def enable(self, joint_index=255):
            self.enabled = type(self).enables
            return self.enabled

        def disable(self, joint_index=255):
            self.enabled = False
            return True

        def reset(self):
            self.enabled = False

        def electronic_emergency_stop(self):
            self.enabled = False

        def clear_joint_error(self, joint_index=255, timeout=1.0):
            self.cleared += 1
            return True

        def set_speed_percent(self, percent=100):
            self.speed_percent = percent

        def set_motion_mode(self, motion_mode="p"):
            self.motion_mode = motion_mode

        def get_joint_angles(self):
            # Nothing is reported until the read thread runs.
            return Message(list(self.joints)) if self._connected else None

        def get_tcp_pose(self):
            return Message(list(self.pose)) if self._connected else None

        def get_flange_pose(self):
            return self.get_tcp_pose()

        def get_arm_status(self):
            status = types.SimpleNamespace(
                ctrl_mode=1, arm_status=0, mode_feedback=1, motion_status=0
            )
            return Message(status) if self._connected else None

        def move_j(self, joints):
            self.sent.append(list(joints))
            self.joints = list(joints)

    class AgxArmFactory:
        @classmethod
        def create_arm(cls, config, **kwargs):
            return FakeArm(config)

    def resolve_firmware_profile(robot, firmware_version):
        # The real mapping: S-V1.8-9 and later is v189, and so down.
        minor = firmware_version.rsplit("-", 1)[-1]
        return {"9": PiperFW.V189, "8": PiperFW.V188}.get(
            minor, PiperFW.V183 if minor in "34567" else PiperFW.DEFAULT
        )

    return {
        "pyAgxArm": module(
            "pyAgxArm",
            create_agx_arm_config=create_agx_arm_config,
            AgxArmFactory=AgxArmFactory,
            ArmModel=ArmModel,
            PiperFW=PiperFW,
            NeroFW=NeroFW,
            resolve_firmware_profile=resolve_firmware_profile,
            __version__="1.0.0",
        )
    }


#: YAM joint travel from its MuJoCo model, before i2rt widens it.
YAM_XML_LIMITS = (
    (-2.61799, 3.14159),
    (0.0, 3.66519),
    (0.0, 3.14159),
    (-1.69297, 1.5708),
    (-1.5708, 1.5708),
    (-2.0944, 2.0944),
)

#: A YAM arm with two finger slides and the grasp site the IK solves for.
_YAM_MJCF = """
<mujoco model="fake_yam">
  <worldbody>
    <body name="link1" pos="0 0 0.1">
      <joint name="joint1" type="hinge" axis="0 0 1" range="{0}"/>
      <geom type="sphere" size="0.02" mass="0.1"/>
      <body name="link2" pos="0 0 0.1">
        <joint name="joint2" type="hinge" axis="0 1 0" range="{1}"/>
        <geom type="sphere" size="0.02" mass="0.1"/>
        <body name="link3" pos="0.25 0 0">
          <joint name="joint3" type="hinge" axis="0 1 0" range="{2}"/>
          <geom type="sphere" size="0.02" mass="0.1"/>
          <body name="link4" pos="0.2 0 0">
            <joint name="joint4" type="hinge" axis="0 1 0" range="{3}"/>
            <geom type="sphere" size="0.02" mass="0.1"/>
            <body name="link5" pos="0.05 0 0">
              <joint name="joint5" type="hinge" axis="0 0 1" range="{4}"/>
              <geom type="sphere" size="0.02" mass="0.1"/>
              <body name="gripper" pos="0.05 0 0">
                <joint name="joint6" type="hinge" axis="1 0 0" range="{5}"/>
                <geom type="sphere" size="0.02" mass="0.1"/>
                <site name="grasp_site" pos="0.1 0 0"/>
                <body name="finger_left" pos="0.08 0.02 0">
                  <joint name="joint7" type="slide" axis="0 1 0" range="0 0.04"/>
                  <geom type="box" size="0.01 0.005 0.02" mass="0.02"/>
                </body>
                <body name="finger_right" pos="0.08 -0.02 0">
                  <joint name="joint8" type="slide" axis="0 -1 0" range="0 0.04"/>
                  <geom type="box" size="0.01 0.005 0.02" mass="0.02"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def i2rt() -> dict[str, types.ModuleType]:
    """Fake ``i2rt`` exposing YAM followers and the YAM kinematics model.

    A follower reports the target it was last commanded, so a test reads back
    exactly what RLinf sent. A server thread stamps the joint feedback, as the
    real SDK's does, which gives a stale-feedback check something to measure.
    ``FakeYam.rest`` is the pose a follower reports when it connects.

    Where i2rt is installed only the followers are faked, so its YAM model
    and IK solve for real; elsewhere a toy model stands in for both.
    """
    import tempfile

    # i2rt widens the model's travel by this much before clipping commands.
    limits = np.asarray(YAM_XML_LIMITS) + np.array([-0.15, 0.15])

    class ArmType(Enum):
        YAM = "yam"

        @classmethod
        def from_string_name(cls, name):
            return cls(name)

    class GripperType(Enum):
        FLEXIBLE_4310 = "flexible_4310"
        LINEAR_4310 = "linear_4310"

        @classmethod
        def from_string_name(cls, name):
            return cls(name)

    class FakeYam:
        rest = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

        def __init__(self, **settings):
            self.settings = settings
            self._position = np.array(type(self).rest, dtype=np.float64)
            self.commands: list[np.ndarray] = []
            self.closed = False
            self._stop_event = threading.Event()
            self._joint_state = types.SimpleNamespace(timestamp=time.time())
            self.motor_chain = types.SimpleNamespace(running=True)
            self._server_thread = threading.Thread(target=self._serve, daemon=True)
            self._server_thread.start()
            control = threading.Thread(target=self._control, daemon=True)
            self.motor_chain._control_thread = control
            control.start()

        def _serve(self):
            while not self._stop_event.is_set():
                self._joint_state.timestamp = time.time()
                self._stop_event.wait(0.002)

        def _control(self):
            while self.motor_chain.running:
                time.sleep(0.002)

        def get_joint_pos(self):
            return self._position.copy()

        def command_joint_pos(self, target):
            # The real SDK clips the arm joints of the caller's array in place.
            target[:6] = np.clip(target[:6], limits[:, 0], limits[:, 1])
            self.commands.append(np.array(target, dtype=np.float64))
            self._position = np.array(target, dtype=np.float64)

        def get_robot_info(self):
            return {"joint_limits": limits.copy()}

        def close(self):
            self._stop_event.set()
            self.motor_chain.running = False
            self.closed = True

    robots: list[FakeYam] = []

    def get_yam_robot(
        channel="can0",
        arm_type=ArmType.YAM,
        gripper_type=GripperType.LINEAR_4310,
        zero_gravity_mode=True,
        ee_mass=None,
        ee_inertia=None,
        gravity_comp_factor=None,
        gripper_limits_override=None,
        gripper_kp=None,
        gripper_kd=None,
        sim=False,
        joint_state_saver_factory=None,
        set_realtime_and_pin_callback=None,
        enable_auto_recovery=False,
        use_coulomb_friction=False,
    ):
        robot = FakeYam(
            channel=channel,
            arm_type=arm_type,
            gripper_type=gripper_type,
            zero_gravity_mode=zero_gravity_mode,
            ee_mass=ee_mass,
            gravity_comp_factor=gravity_comp_factor,
            gripper_limits_override=gripper_limits_override,
            enable_auto_recovery=enable_auto_recovery,
            use_coulomb_friction=use_coulomb_friction,
        )
        robots.append(robot)
        return robot

    def combine_arm_and_gripper_xml(
        arm_type, gripper_type, ee_mass=None, ee_inertia=None
    ):
        ranges = [f"{low} {high}" for low, high in YAM_XML_LIMITS]
        with tempfile.NamedTemporaryFile(
            "w", suffix=".xml", prefix="fake_yam_", delete=False
        ) as handle:
            handle.write(_YAM_MJCF.format(*ranges))
        return handle.name

    class Kinematics:
        """Forward kinematics from the model; IK reports the seed unchanged."""

        def __init__(self, xml_path, site_name):
            import mujoco

            model = mujoco.MjModel.from_xml_path(str(xml_path))
            self._configuration = types.SimpleNamespace(model=model)
            self._data = mujoco.MjData(model)
            self._site = site_name

        def fk(self, qpos):
            import mujoco

            model = self._configuration.model
            self._data.qpos[:] = qpos
            mujoco.mj_kinematics(model, self._data)
            site = self._data.site(self._site)
            pose = np.eye(4)
            pose[:3, 3] = site.xpos
            pose[:3, :3] = site.xmat.reshape(3, 3)
            return pose

        def ik(self, target, site_name, init_q=None, **_solver):
            return True, np.asarray(init_q, dtype=np.float64).copy()

    made = {name: module(name) for name in ("i2rt", "i2rt.robots")}
    made["i2rt.robots.get_robot"] = module(
        "i2rt.robots.get_robot",
        get_yam_robot=get_yam_robot,
        robots=robots,
        FakeYam=FakeYam,
    )
    made["i2rt.robots.utils"] = module(
        "i2rt.robots.utils",
        ArmType=ArmType,
        GripperType=GripperType,
        combine_arm_and_gripper_xml=combine_arm_and_gripper_xml,
    )
    made["i2rt.robots.kinematics"] = module(
        "i2rt.robots.kinematics", Kinematics=Kinematics
    )
    if importlib.machinery.PathFinder.find_spec("i2rt") is not None:
        return {"i2rt.robots.get_robot": made["i2rt.robots.get_robot"]}
    made["i2rt"].robots = made["i2rt.robots"]
    for name in ("get_robot", "utils", "kinematics"):
        setattr(made["i2rt.robots"], name, made[f"i2rt.robots.{name}"])
    return made


class FreeToolKinematics:
    """IK of a tool floating free, standing in for the YAM model in tests.

    The YAM solver needs MuJoCo and mink, which the unit-test environment does
    not install. Here joints 1-3 are the tool position and 4-6 its rotation
    vector, so every pose solves exactly unless ``unreachable`` is set.
    """

    max_solve_s = 1.0

    def __init__(self) -> None:
        self.unreachable = False

    def fk(self, joints: Any, gripper: float) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        joints = np.asarray(joints, dtype=np.float64)
        pose = np.eye(4)
        pose[:3, 3] = joints[:3]
        pose[:3, :3] = Rotation.from_rotvec(joints[3:6]).as_matrix()
        return pose

    def solve(self, target: np.ndarray, seed: Any, gripper: float) -> Any:
        from scipy.spatial.transform import Rotation

        from rlinf.robotics.parts.arms.yam import YamIKResult

        joints = np.concatenate(
            [target[:3, 3], Rotation.from_matrix(target[:3, :3]).as_rotvec()]
        )
        reason = "residual" if self.unreachable else None
        return YamIKResult(reason is None, joints, 0.0, 0.0, 0.0, reason)


def ur_rtde() -> dict[str, types.ModuleType]:
    """Return RTDE control and receive SDK doubles for driver tests."""

    class RTDEReceiveInterface:
        instances: list[Any] = []
        connect_error: Exception | None = None

        def __init__(self, robot_ip, frequency=-1.0, variables=None, **kwargs):
            if self.connect_error is not None:
                raise self.connect_error
            self.instances.append(self)
            self.robot_ip = robot_ip
            self.frequency = frequency
            self.connected = True
            self.joints = [0.1, -1.2, 1.5, -1.8, -1.4, 0.2]
            self.velocity = [0.02] * 6
            self.pose = [0.4, 0.05, 0.3, 0.0, 0.0, np.pi / 2]
            self.tcp_speed = [0.01, 0.02, 0.03, 0.1, 0.2, 0.3]
            self.robot_mode = 7
            self.safety_mode = 1
            self.disconnect_count = 0

        def isConnected(self):
            return self.connected

        def getActualQ(self):
            return self.joints.copy()

        def getActualQd(self):
            return self.velocity.copy()

        def getActualTCPPose(self):
            return self.pose.copy()

        def getActualTCPSpeed(self):
            return self.tcp_speed.copy()

        def getRobotMode(self):
            return self.robot_mode

        def getSafetyMode(self):
            return self.safety_mode

        def disconnect(self):
            self.connected = False
            self.disconnect_count += 1

    class RTDEControlInterface:
        instances: list[Any] = []
        connect_error: Exception | None = None

        def __init__(self, robot_ip, frequency=-1.0, *args, **kwargs):
            if self.connect_error is not None:
                raise self.connect_error
            self.instances.append(self)
            self.robot_ip = robot_ip
            self.frequency = frequency
            self.connected = True
            self.program_running = True
            self.commands: list[tuple[str, tuple[Any, ...]]] = []
            self.servo_called = threading.Event()
            self.servo_error: Exception | None = None
            self.servo_result = True
            self.disconnect_count = 0

        def isConnected(self):
            return self.connected

        def isProgramRunning(self):
            return self.program_running

        def initPeriod(self):
            return time.monotonic()

        def waitPeriod(self, start):
            time.sleep(max(0, 1.0 / self.frequency - (time.monotonic() - start)))

        def servoL(self, pose, speed, acceleration, duration, lookahead, gain):
            self.commands.append(
                ("servoL", (list(pose), speed, acceleration, duration, lookahead, gain))
            )
            self.servo_called.set()
            if self.servo_error is not None:
                raise self.servo_error
            return self.servo_result

        def servoStop(self, *args):
            self.commands.append(("servoStop", args))
            return True

        def stopScript(self):
            self.commands.append(("stopScript", ()))
            self.program_running = False
            return True

        def disconnect(self):
            self.connected = False
            self.disconnect_count += 1

    return {
        "rtde_control": module(
            "rtde_control", RTDEControlInterface=RTDEControlInterface
        ),
        "rtde_receive": module(
            "rtde_receive", RTDEReceiveInterface=RTDEReceiveInterface
        ),
    }


def tianji_ros2() -> dict[str, types.ModuleType]:
    """Fake ROS2 graph for the Tianji Marvin arms.

    The ``tianji_ros2`` arm reads ``JointState`` and sends
    ``FollowJointTrajectory`` goals. A subscription delivers one reading
    synchronously, so no executor spin is needed, and every goal sent is
    recorded on ``rclpy.sent_goals``.

    The reading carries both arms on one topic, as a combined ``ros2_control``
    driver publishes them: right arm before left, each arm wrist-first, so a
    backend has to reorder by name. Joint ``k`` of the left arm starts at
    ``0.1 * k``, of the right at ``-0.1 * k``; velocity is ten times smaller.
    A goal that succeeds moves its joints to the goal's positions, and a new
    goal on an action preempts the one still running there, as a joint
    trajectory controller does.
    """
    names = tuple(f"Joint{k}_{s}" for s in ("R", "L") for k in range(7, 0, -1))
    joints = {
        f"Joint{k}_{s}": (0.1 if s == "L" else -0.1) * k
        for s in ("R", "L")
        for k in range(7, 0, -1)
    }

    sent_goals: list[Any] = []
    #: Test hooks: whether the controller accepts a goal, the status a goal
    #: finishes with (4 succeeded, 5 canceled, 6 aborted), whether the
    #: accept/reject decision ever arrives, whether a goal finishes on its own
    #: or keeps running until canceled or preempted, whether the driver
    #: keeps publishing joint states, and whether a cancel request ends a goal.
    behavior = {
        "accept": True,
        "status": 4,
        "acknowledge": True,
        "finish": True,
        "publish": True,
        "cancelable": True,
        # None, or how published readings break: "short" positions,
        # "partial_velocity", or "nan" positions.
        "malformed": None,
        # Status a goal ends with when a newer goal preempts it.
        "preempt_status": 5,
        # Seconds between joint_states messages.
        "publish_period": 0.05,
        # Action names whose controller rejects every goal.
        "reject_on": (),
    }
    #: ``(topic, qos)`` of every subscription created.
    subscriptions: list[Any] = []
    #: Contexts sessions created, and shutdowns of the default context.
    contexts: list[Any] = []
    default_shutdowns: list[Any] = []
    #: Goal handles the backend asked to cancel.
    canceled: list[Any] = []
    #: Sends held back while ``acknowledge`` is off: ``(client, goal, future)``.
    unacknowledged: list[Any] = []
    #: Goals the controller accepted after their client's node was destroyed:
    #: they run, and nothing is left to cancel them.
    orphaned: list[Any] = []

    def _result(status: int) -> Any:
        return types.SimpleNamespace(
            status=status, result=types.SimpleNamespace(error_code=0)
        )

    class _Future:
        """Completion and callback registration share a lock, as in rclpy."""

        def __init__(self, result: Any = None, done: bool = True) -> None:
            self._lock = threading.Lock()
            self._result = result
            self._done = done
            self._callbacks: list[Any] = []

        def done(self) -> bool:
            with self._lock:
                return self._done

        def result(self) -> Any:
            with self._lock:
                return self._result

        def set_result(self, result: Any) -> None:
            with self._lock:
                if self._done:
                    return
                self._result, self._done = result, True
                callbacks, self._callbacks = self._callbacks, []
            for callback in callbacks:
                callback(self)

        def add_done_callback(self, callback: Any) -> None:
            # rclpy runs the callback at once for an already-done future.
            with self._lock:
                if not self._done:
                    self._callbacks.append(callback)
                    return
            callback(self)

    class _GoalHandle:
        def __init__(self, accepted: bool, goal: Any) -> None:
            self.accepted = accepted
            self._finished = _Future(done=False)
            if accepted and behavior["finish"]:
                if behavior["status"] == 4:
                    points = goal.trajectory.points[-1].positions
                    joints.update(zip(goal.trajectory.joint_names, points))
                self._finished.set_result(_result(behavior["status"]))

        def get_result_async(self) -> _Future:
            return self._finished

        def end(self, status: int = 5) -> None:
            """Finish from another thread, as rclpy's executor does."""
            threading.Thread(
                target=self._finished.set_result, args=(_result(status),), daemon=True
            ).start()

        def cancel_goal_async(self) -> _Future:
            canceled.append(self)
            if behavior["cancelable"]:
                self.end()
            return _Future(types.SimpleNamespace(return_code=0))

    class ActionClient:
        def __init__(self, node: Any, action_type: Any, name: str) -> None:
            self.node = node
            self.name = name
            self._running: Any = None

        def wait_for_server(self, timeout_sec: float = 0.0) -> bool:
            return True

        def send_goal_async(self, goal: Any) -> _Future:
            sent_goals.append(goal)
            if not behavior["acknowledge"]:
                future = _Future(done=False)
                unacknowledged.append((self, goal, future))
                return future
            return _Future(self.decide(goal))

        def decide(self, goal: Any) -> "_GoalHandle":
            accept = behavior["accept"] and self.name not in behavior["reject_on"]
            handle = _GoalHandle(accept, goal)
            if handle.accepted:
                if self._running is not None:
                    self._running.end(behavior["preempt_status"])
                self._running = handle
            return handle

    def acknowledge_late() -> None:
        """Deliver the accept/reject decision of every held-back send."""
        while unacknowledged:
            client, goal, future = unacknowledged.pop(0)
            handle = client.decide(goal)
            if client.node.destroyed:
                # No executor is left to deliver the answer.
                if handle.accepted:
                    orphaned.append(handle)
                continue
            future.set_result(handle)

    def _reading() -> Any:
        positions = [joints[name] for name in names]
        velocities = [value / 10.0 for value in positions]
        broken = behavior["malformed"]
        if broken == "short":
            positions = positions[:-1]
        elif broken == "partial_velocity":
            velocities = velocities[:3]
        elif broken == "nan":
            positions = [float("nan")] * len(positions)
        return types.SimpleNamespace(
            name=list(names), position=positions, velocity=velocities
        )

    class Context:
        def __init__(self) -> None:
            self.initialized = False
            self.shut_down = False
            contexts.append(self)

        def try_shutdown(self) -> None:
            self.shut_down = True

    def _init(*_args: Any, context: Any = None, **_kwargs: Any) -> None:
        if context is not None:
            context.initialized = True

    def _shutdown(*_args: Any, context: Any = None, **_kwargs: Any) -> None:
        if context is None:
            default_shutdowns.append(True)

    class Node:
        def __init__(self, name: str, *, context: Any = None) -> None:
            assert context is not None and context.initialized, (
                "a node must live in an initialised context of its own"
            )
            self.name = name
            self.destroyed = False
            self.callbacks: list[Any] = []

        def create_subscription(self, msg_type, topic, callback, qos):
            # One reading at once, so connecting needs no spin; the executor
            # keeps publishing afterwards, as a running driver does.
            subscriptions.append((topic, qos))
            self.callbacks.append(callback)
            callback(_reading())
            return object()

        def destroy_node(self) -> None:
            self.destroyed = True
            self.callbacks.clear()

    class SingleThreadedExecutor:
        def __init__(self, *, context: Any = None) -> None:
            self._nodes: list[Node] = []
            self._stop = threading.Event()

        def add_node(self, node: Node) -> None:
            self._nodes.append(node)

        def spin(self) -> None:
            while not self._stop.wait(behavior["publish_period"]):
                if not behavior["publish"]:
                    continue
                for node in list(self._nodes):
                    for callback in list(node.callbacks):
                        callback(_reading())

        def shutdown(self) -> None:
            self._stop.set()

    class _TrajectoryGoal:
        def __init__(self) -> None:
            self.trajectory = types.SimpleNamespace(joint_names=[], points=[])

    class JointTrajectoryPoint:
        def __init__(self) -> None:
            self.positions: list[float] = []
            self.time_from_start: Any = None

    class Duration:
        def __init__(self, sec: int = 0, nanosec: int = 0) -> None:
            self.sec = sec
            self.nanosec = nanosec

    rclpy_node = module("rclpy.node", Node=Node)
    rclpy_qos = module(
        "rclpy.qos",
        qos_profile_sensor_data=types.SimpleNamespace(
            name="sensor_data", reliability="best_effort", depth=5
        ),
    )
    rclpy_context = module("rclpy.context", Context=Context)
    rclpy_action = module("rclpy.action", ActionClient=ActionClient)
    rclpy_executors = module(
        "rclpy.executors", SingleThreadedExecutor=SingleThreadedExecutor
    )
    control_action = module(
        "control_msgs.action",
        FollowJointTrajectory=type(
            "FollowJointTrajectory", (), {"Goal": _TrajectoryGoal}
        ),
    )
    trajectory_msg = module(
        "trajectory_msgs.msg", JointTrajectoryPoint=JointTrajectoryPoint
    )
    builtin_msg = module("builtin_interfaces.msg", Duration=Duration)
    return {
        "rclpy": module(
            "rclpy",
            ok=lambda: True,
            init=_init,
            shutdown=_shutdown,
            context=rclpy_context,
            qos=rclpy_qos,
            node=rclpy_node,
            action=rclpy_action,
            executors=rclpy_executors,
            sent_goals=sent_goals,
            tianji_behavior=behavior,
            tianji_canceled=canceled,
            tianji_acknowledge_late=acknowledge_late,
            tianji_contexts=contexts,
            tianji_subscriptions=subscriptions,
            tianji_orphaned=orphaned,
            tianji_default_shutdowns=default_shutdowns,
        ),
        "rclpy.node": rclpy_node,
        "rclpy.context": rclpy_context,
        "rclpy.qos": rclpy_qos,
        "rclpy.action": rclpy_action,
        "rclpy.executors": rclpy_executors,
        "control_msgs": module("control_msgs", action=control_action),
        "control_msgs.action": control_action,
        "trajectory_msgs": module("trajectory_msgs", msg=trajectory_msg),
        "trajectory_msgs.msg": trajectory_msg,
        "builtin_interfaces": module("builtin_interfaces", msg=builtin_msg),
        "builtin_interfaces.msg": builtin_msg,
    }


def modules(**_: Any) -> dict[str, types.ModuleType]:
    """Return fake arm SDKs keyed by import name."""
    made = {"franky": franky()}
    made.update(ros())
    made.update(lerobot())
    made.update(pyagxarm())
    made.update(i2rt())
    made.update(ur_rtde())
    made.update(tianji_ros2())
    return made

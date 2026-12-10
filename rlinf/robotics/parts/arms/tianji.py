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

"""One 7-DOF arm of a Tianji Marvin M6 dual-arm robot, over ROS2.

Registered as ``tianji_ros2``. The Marvin carries two identical 7-DOF arms on a
shared stand (URDF ``MarvinM6-S-CCS-696-V40``); each arm is its own part,
selected by ``side``, so the two compose as ``left`` and ``right`` groups
exactly like a dual Franka.

The backend speaks the standard ``ros2_control`` contract against an **already
running** driver: it reads ``sensor_msgs/JointState`` and commands a
``control_msgs/FollowJointTrajectory`` action, one controller per arm. Joint
names, joint order, and limits come from the URDF, so the observation a policy
sees has the same layout and units (radians, base to wrist) as a simulator
loading the same URDF. Every topic and action name is configurable, so a
vendor driver that names its controllers differently needs only config.

A stale joint feed refuses motion, a step goal the controller rejects, aborts,
or stops acknowledging raises on the next command, and disconnecting cancels a
goal that is still running.
"""

import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Optional, Sequence

import numpy as np

from rlinf.robotics.parts.base import Action, Features, Observation
from rlinf.robotics.parts.claims import DeviceClaim
from rlinf.robotics.parts.transports.ros2_node import ROS2NodeSession
from rlinf.utils.logging import get_logger

from .base import Arm, BaseArm

#: Joints per arm.
TIANJI_DOF = 7

#: URDF suffix of each side's joints, ``Joint1_L`` ... ``Joint7_R``.
TIANJI_SIDES: dict[str, str] = {"left": "L", "right": "R"}

#: Joint limits from the Marvin M6 URDF, in radians, base to wrist. Both arms
#: share them.
TIANJI_JOINT_LIMITS_LOWER = np.array(
    [-3.1067, -2.0944, -3.1067, -2.5307, -3.1067, -1.0472, -1.5708]
)
TIANJI_JOINT_LIMITS_UPPER = np.array(
    [3.1067, 2.0944, 3.1067, 1.0472, 3.1067, 1.0472, 1.5708]
)

#: Joint velocity limit from the URDF, in radians per second.
TIANJI_MAX_JOINT_VELOCITY = 3.1416

#: ``action_msgs/GoalStatus`` codes a goal result reports.
_STATUS_SUCCEEDED = 4
_STATUS_CANCELED = 5


_ROS_NAME_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def canonical_ros_name(name: str) -> str:
    """Return ``name`` as the absolute ROS name a root-namespace node resolves.

    ``a/b``, ``/a/b`` and ``//a/b/`` all name ``/a/b``. Private (``~``) and
    substitution (``{}``) names are refused; they resolve per node, so two
    arms would not agree on what they name.
    """
    tokens = [token for token in str(name).split("/") if token]
    if not tokens or not all(_ROS_NAME_TOKEN.fullmatch(t) for t in tokens):
        raise ValueError(
            f"{name!r} is not a ROS name made of letters, digits, and '_' "
            "separated by '/'."
        )
    return "/" + "/".join(tokens)


def tianji_joint_names(side: str) -> tuple[str, ...]:
    """Return one arm's URDF joint names in base-to-wrist order."""
    if side not in TIANJI_SIDES:
        raise ValueError(f"side must be one of {sorted(TIANJI_SIDES)}, got {side!r}.")
    suffix = TIANJI_SIDES[side]
    return tuple(f"Joint{index}_{suffix}" for index in range(1, TIANJI_DOF + 1))


@dataclass
class TianjiRobotState:
    """State snapshot for one Tianji Marvin arm."""

    arm_joint_position: np.ndarray = field(default_factory=lambda: np.zeros(TIANJI_DOF))
    """Joint positions in radians, base to wrist (``Joint1`` .. ``Joint7``)."""

    arm_joint_velocity: np.ndarray = field(default_factory=lambda: np.zeros(TIANJI_DOF))
    """Joint velocities in radians per second, same order. Zero when the
    driver does not publish velocity."""

    def to_dict(self) -> dict[str, Any]:
        """Convert the dataclass to a serializable dictionary."""
        return asdict(self)


@Arm.register("tianji_ros2")
class TianjiROS2Arm(BaseArm):
    """One arm of a Tianji Marvin M6, over a ``ros2_control`` driver.

    Args:
        address: Controller IP of the robot. Informational only -- the arm is
            reached through the ROS graph, not by connecting to the IP.
        side: ``"left"`` or ``"right"``; picks the URDF joint names and the
            default controller.
        speed: Joint speed used to time a commanded move, in radians per
            second, capped at the URDF velocity limit. A goal lasts
            ``max joint distance / speed``, floored at ``step_goal_time``.
        step_goal_time: Shortest ``time_from_start`` of a per-step goal, in
            seconds. Each ``send_action`` fires one goal that preempts the
            last, so a fixed-rate loop is never blocked on motion.
        joint_names: Override the URDF joint names, in base-to-wrist order.
        trajectory_action: Override the ``FollowJointTrajectory`` action name.
            Defaults to ``/{side}_arm_controller/follow_joint_trajectory``.
        joint_states_topic: ``JointState`` topic carrying this arm's joints.
    """

    SDK = "rclpy"

    DOF: ClassVar[int] = TIANJI_DOF

    JOINT_LIMITS_LOWER: ClassVar[np.ndarray] = TIANJI_JOINT_LIMITS_LOWER
    JOINT_LIMITS_UPPER: ClassVar[np.ndarray] = TIANJI_JOINT_LIMITS_UPPER

    #: ``ros2_control`` reports joints only; no tool pose or wrench.
    STATE_FIELDS = ("arm_joint_position", "arm_joint_velocity")

    #: A joint reading older than this is treated as lost connectivity.
    STATE_STALE_AFTER: ClassVar[float] = 1.0

    #: How long a goal may wait for the controller's accept/reject decision.
    GOAL_ACK_TIMEOUT: ClassVar[float] = 5.0

    #: Unacknowledged goals allowed at once before the next command faults.
    MAX_PENDING_STEP_SENDS: ClassVar[int] = 4

    #: Slack on top of a blocking goal's duration before it counts as stuck.
    RESULT_TIMEOUT_MARGIN: ClassVar[float] = 10.0

    #: How long disconnecting waits to confirm running goals were canceled.
    TEARDOWN_CONFIRM_TIMEOUT: ClassVar[float] = 5.0

    #: Further wait, after :attr:`TEARDOWN_CONFIRM_TIMEOUT`, for goals still
    #: unanswered or unconfirmed; only this node can still cancel them.
    TEARDOWN_GRACE_PERIOD: ClassVar[float] = 30.0

    #: Goal state is lock-guarded, so a hosted arm serves a stop or a
    #: disconnect while a blocking reset is still running.
    HOSTED_MAX_CONCURRENCY: ClassVar[int] = 4

    #: Settings ``declare`` forwards to the constructor.
    _SETTINGS: ClassVar[tuple[str, ...]] = (
        "side",
        "speed",
        "step_goal_time",
        "joint_names",
        "trajectory_action",
        "joint_states_topic",
    )

    def __init__(
        self,
        address: str,
        *,
        side: str = "left",
        speed: float = 0.5,
        step_goal_time: float = 0.2,
        joint_names: Optional[Sequence[str]] = None,
        trajectory_action: Optional[str] = None,
        joint_states_topic: str = "/joint_states",
    ) -> None:
        self._logger = get_logger()
        self._ip = address
        self._side = side
        self._joint_names = (
            tuple(joint_names) if joint_names else tianji_joint_names(side)
        )
        if len(self._joint_names) != self.DOF:
            raise ValueError(
                f"A Tianji arm has {self.DOF} joints, got {len(self._joint_names)} "
                "joint names."
            )
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError(f"speed must be finite and positive, got {speed}.")
        if not np.isfinite(step_goal_time) or step_goal_time <= 0:
            raise ValueError(
                f"step_goal_time must be finite and positive, got {step_goal_time}."
            )
        self._speed = min(float(speed), TIANJI_MAX_JOINT_VELOCITY)
        self._step_goal_time = float(step_goal_time)
        # Canonical, so two spellings of one action share one claim.
        self._trajectory_action = canonical_ros_name(
            trajectory_action or f"/{side}_arm_controller/follow_joint_trajectory"
        )
        self._joint_states_topic = joint_states_topic

        self._session = ROS2NodeSession(f"rlinf_tianji_{side}_arm")
        self._action: Any = None
        self._goal_cls: Any = None

        self._latest_lock = threading.Lock()
        self._latest: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._latest_stamp: Optional[float] = None
        self._warned_malformed = False
        #: Settling reads only joint states received after this instant.
        self._settle_after = 0.0

        self._goal_lock = threading.Lock()
        #: Goal counter; a response or result from an older goal than the
        #: newest accepted one belongs to a goal the controller preempted.
        self._goal_generation = 0
        self._accepted_goal_generation = 0
        self._active_goal: Any = None
        #: Sent but unanswered goals: ``id(future) -> (future, generation,
        #: deadline)``.
        self._pending: dict[int, tuple[Any, int, float]] = {}
        #: Late-accepted goals being canceled, keyed by ``id`` because rclpy
        #: goal handles are unhashable.
        self._canceling: dict[int, Any] = {}
        #: ``(generation, message, is_cancellation)``, raised on the next command.
        self._goal_error: Optional[tuple[int, str, bool]] = None
        self._shutting_down = False

        # The arm is reached through one action on one ROS graph, so that
        # pair, not the IP, is what two instances must not both drive.
        domain = os.environ.get("ROS_DOMAIN_ID", "0")
        self._claim = DeviceClaim(
            f"tianji_ros2:{domain}:{self._trajectory_action}", type(self).__name__
        )

    @classmethod
    def declare(
        cls,
        address: str,
        *,
        gripper_type: Optional[str] = None,
        gripper_connection: Optional[str] = None,
        end_effector_type: Optional[str] = None,
        end_effector_config: Optional[dict] = None,
        **placement: Any,
    ) -> "TianjiROS2Arm":
        """Declare one Tianji arm; it carries no built-in end effector."""
        cls.refuse_unused(
            gripper_type=gripper_type,
            gripper_connection=gripper_connection,
            end_effector_type=end_effector_type,
            end_effector_config=end_effector_config,
        )
        settings = {
            key: placement.pop(key) for key in cls._SETTINGS if key in placement
        }
        return cls(address, **settings, **placement)

    @property
    def side(self) -> str:
        """Which arm this is, ``"left"`` or ``"right"``."""
        return self._side

    @property
    def joint_names(self) -> tuple[str, ...]:
        """ROS joint names in the order observations and actions use."""
        return self._joint_names

    @property
    def action_features(self) -> Features:
        """Describe the absolute joint target, in radians."""
        return {"joint_position": {}}

    # Lifecycle.

    def _open(self) -> Any:
        """Create the ROS2 node and attach to the running controller."""
        with self._goal_lock:
            self._shutting_down = False
            self._goal_error = None
            self._active_goal = None
            self._pending = {}
            self._canceling = {}
        self._claim.acquire()
        try:
            from control_msgs.action import FollowJointTrajectory
            from rclpy.action import ActionClient
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import JointState

            self._goal_cls = FollowJointTrajectory
            node = self._session.open()
            # Best effort accepts both reliable and best-effort publishers.
            node.create_subscription(
                JointState,
                self._joint_states_topic,
                self._on_joint_states,
                qos_profile_sensor_data,
            )
            self._action = ActionClient(
                node, FollowJointTrajectory, self._trajectory_action
            )
            if not self._action.wait_for_server(timeout_sec=15.0):
                raise RuntimeError(
                    f"Trajectory action {self._trajectory_action} is not "
                    "available. Start the Tianji ROS2 driver first, or set "
                    "'trajectory_action' to the controller it runs."
                )
            self._wait_for_state(timeout=10.0)
        except BaseException:
            self._release(None)
            raise
        self._logger.info(
            "Tianji %s arm connected via %s", self._side, self._trajectory_action
        )
        return self._session.node

    def _release(self, device: Any) -> None:
        """Cancel running goals, then tear the node down; also unwinds a failed open.

        The node is closed once every goal is stopped, or the grace period
        ends, since only this node can still cancel them. A goal not confirmed
        stopped keeps the claim held until this process exits, so nothing else
        drives a controller that may still be moving.
        """
        stopped = False
        try:
            # Cancel before the executor that carries the cancel stops.
            stopped = self._cancel_goals()
        finally:
            try:
                self._session.close()
            finally:
                self._action = None
                with self._latest_lock:
                    self._latest = None
                    self._latest_stamp = None
                if stopped:
                    self._claim.release()
                else:
                    self._claim.hold_until_exit()
                    self._logger.error(
                        "Tianji %s arm keeps its claim on %s until this process "
                        "exits, since its goals were not confirmed stopped.",
                        self._side,
                        self._trajectory_action,
                    )

    # State.

    def _on_joint_states(self, msg: Any) -> None:
        """Cache a reading that carries every joint of this arm.

        A message missing any of this arm's joints (the other arm on a split
        topic) is ignored, so it never refreshes the staleness clock.
        """
        index = {name: i for i, name in enumerate(msg.name)}
        if not all(name in index for name in self._joint_names):
            return
        rows = [index[name] for name in self._joint_names]
        # JointState arrays are empty or as long as ``name``; anything else,
        # or a non-finite reading, is dropped and ages the feed into a fault.
        count = len(msg.name)
        malformed = len(msg.position) != count or len(msg.velocity) not in (0, count)
        if not malformed:
            positions = np.array([msg.position[i] for i in rows], dtype=float)
            velocities = (
                np.array([msg.velocity[i] for i in rows], dtype=float)
                if len(msg.velocity)
                else np.zeros(self.DOF)
            )
            malformed = not (
                np.all(np.isfinite(positions)) and np.all(np.isfinite(velocities))
            )
        if malformed:
            if not self._warned_malformed:
                self._warned_malformed = True
                self._logger.warning(
                    "Tianji %s arm is ignoring malformed joint_states (%d names, "
                    "%d positions, %d velocities, or non-finite values).",
                    self._side,
                    count,
                    len(msg.position),
                    len(msg.velocity),
                )
            return
        with self._latest_lock:
            self._latest = (positions, velocities)
            self._latest_stamp = time.monotonic()

    def _is_state_fresh(self) -> bool:
        """Whether a complete joint reading arrived recently."""
        with self._latest_lock:
            if self._latest_stamp is None:
                return False
            age = time.monotonic() - self._latest_stamp
        return age <= self.STATE_STALE_AFTER

    def _wait_for_state(self, timeout: float) -> None:
        """Block until every arm joint has been reported once."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._is_state_fresh():
                return
            time.sleep(0.05)
        raise RuntimeError(
            f"No {self._joint_states_topic} carrying {list(self._joint_names)} "
            f"within {timeout:.0f}s. Check the driver's joint names, or set "
            "'joint_names'."
        )

    def get_state(self) -> TianjiRobotState:
        """Read joints from the latest joint_states in URDF order.

        Raises on a missing or stale feed, which would otherwise look like an
        arm resting at its last pose.
        """
        with self._latest_lock:
            latest = self._latest
            stamp = self._latest_stamp
        if latest is None or stamp is None:
            raise RuntimeError(
                f"Tianji {self._side} arm: {self._joint_states_topic} has not "
                "reported this arm's joints yet."
            )
        if time.monotonic() - stamp > self.STATE_STALE_AFTER:
            raise RuntimeError(
                f"Tianji {self._side} arm: {self._joint_states_topic} is stale "
                f"(older than {self.STATE_STALE_AFTER:.1f}s)."
            )
        return TianjiRobotState(
            arm_joint_position=latest[0].copy(), arm_joint_velocity=latest[1].copy()
        )

    # Commanding.

    def send_action(self, action: Action) -> Observation:
        """Move the arm joints to an absolute target in radians."""
        if set(action) != {"joint_position"}:
            raise KeyError("A Tianji arm action holds only 'joint_position'.")
        return {"joint_position": self.move_joints(action["joint_position"])}

    def move_joints(self, q_target: "Sequence[float]") -> np.ndarray:
        """Command absolute joint positions in radians, without blocking.

        The goal lasts the joint distance over ``speed``, floored at
        ``step_goal_time``. Raises ``RuntimeError`` on a stale joint feed, an
        earlier failed goal, or a controller that stopped acknowledging.

        Returns:
            The target actually sent, after clipping to the URDF limits.
        """
        self._check_goal_error()
        target = self._clip_target(q_target)
        current = self._fresh_joint_position()
        distance = float(np.max(np.abs(target - current)))
        self._send_goal_async(target, max(distance / self._speed, self._step_goal_time))
        return target

    def reset_joint(
        self,
        positions: "Sequence[float]",
        duration: float = 3.0,
        *,
        max_velocity: float = np.deg2rad(30.0),
    ) -> None:
        """Move to a rest pose, returning once the arm has stopped.

        The move takes at least ``duration`` and is slowed further so no joint
        exceeds ``max_velocity``, capped at the URDF velocity limit. Raises
        ``RuntimeError`` if the goal is rejected, not acknowledged, late, or
        finishes unsuccessfully.
        """
        duration = float(duration)
        max_velocity = float(max_velocity)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"duration must be finite and positive, got {duration}.")
        if not np.isfinite(max_velocity) or max_velocity <= 0:
            raise ValueError(
                f"max_velocity must be finite and positive, got {max_velocity}."
            )
        max_velocity = min(max_velocity, TIANJI_MAX_JOINT_VELOCITY)
        self._check_goal_error()
        target = self._clip_target(positions)
        current = self._fresh_joint_position()
        distance = float(np.max(np.abs(target - current)))
        self._send_goal_blocking(target, max(duration, distance / max_velocity, 1.0))
        # A reading cached before the goal finished would settle at once on
        # the pose the arm was leaving.
        self._settle_after = time.monotonic()
        self.wait_until_still(duration)

    def _joint_reading(self) -> np.ndarray:
        """Joint positions from the first joint state newer than the last read.

        Two polls of one cached message would look like an arm at rest, so
        each settle poll waits for a new message, refusing a stalled feed.
        """
        deadline = time.monotonic() + self.STATE_STALE_AFTER
        while True:
            with self._latest_lock:
                latest, stamp = self._latest, self._latest_stamp
            if latest is not None and stamp is not None and stamp > self._settle_after:
                self._settle_after = stamp
                return latest[0].copy()
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Tianji {self._side} arm received no new "
                    f"{self._joint_states_topic} within "
                    f"{self.STATE_STALE_AFTER:.1f}s while settling; refusing to "
                    "report a stale pose."
                )
            time.sleep(0.005)

    def stop(self) -> None:
        """Cancel the running goal and any goal not yet acknowledged, without waiting.

        The arm stays connected and accepts new goals afterwards. A goal
        acknowledged later is canceled on arrival.
        """
        with self._goal_lock:
            handle, self._active_goal = self._active_goal, None
            # Every goal sent so far now counts as superseded.
            self._goal_generation += 1
            self._accepted_goal_generation = self._goal_generation
            # Goals whose earlier cancel is unconfirmed may still be running.
            unconfirmed = list(self._canceling.values())
            if handle is not None:
                self._canceling[id(handle)] = handle
        if handle is not None:
            self._cancel_tracked(handle)
        self._request_cancel(unconfirmed)

    def begin_disconnect(self) -> None:
        """Latch shutdown and ask the controller to cancel goals, without waiting.

        From here the arm sends no new goal and cancels any goal accepted
        late, until it reconnects. :class:`~rlinf.robotics.robots.TianjiRobot`
        calls this on both arms before either teardown waits, so one slow
        teardown never leaves the other arm free to start moving.
        """
        with self._goal_lock:
            self._shutting_down = True
            handles = [self._active_goal] if self._active_goal is not None else []
            handles.extend(self._canceling.values())
        self._request_cancel(handles)

    def is_robot_up(self) -> bool:
        """Whether the node is open and this arm's joints are reported freshly."""
        return self._session.node is not None and self._is_state_fresh()

    # Helpers.

    def _fresh_joint_position(self) -> np.ndarray:
        """Current joints, refusing to command motion on a stale feed."""
        if not self._is_state_fresh():
            raise RuntimeError(
                f"Tianji {self._side} arm: {self._joint_states_topic} is stale or "
                "not connected; refusing to command motion."
            )
        return self.get_state().arm_joint_position

    def _clip_target(self, q_target: "Sequence[float]") -> np.ndarray:
        """Validate shape and finiteness, then clip to the URDF joint limits."""
        target = np.asarray(q_target, dtype=float).reshape(-1)
        if target.shape != (self.DOF,):
            raise ValueError(
                f"Expected {self.DOF} joint targets for a Tianji arm, got shape "
                f"{target.shape}."
            )
        if not np.all(np.isfinite(target)):
            raise ValueError(f"Expected finite joint targets, got {target.tolist()}.")
        return np.clip(target, self.JOINT_LIMITS_LOWER, self.JOINT_LIMITS_UPPER)

    def _build_goal(self, target: np.ndarray, time_from_start: float) -> Any:
        """Build a single-point ``FollowJointTrajectory`` goal."""
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint

        goal = self._goal_cls.Goal()
        goal.trajectory.joint_names = list(self._joint_names)
        point = JointTrajectoryPoint()
        point.positions = [float(value) for value in target]
        sec = int(time_from_start)
        point.time_from_start = Duration(
            sec=sec, nanosec=int((time_from_start - sec) * 1e9)
        )
        goal.trajectory.points = [point]
        return goal

    def _submit(self, target: np.ndarray, time_from_start: float) -> tuple[Any, int]:
        """Send a goal and register it as pending under the shutdown lock.

        A concurrent disconnect therefore either cancels this goal or this
        call refuses to send.
        """
        goal = self._build_goal(target, time_from_start)
        with self._goal_lock:
            if self._shutting_down or self._action is None:
                raise RuntimeError(
                    f"Tianji {self._side} arm is not connected; goal not sent."
                )
            if len(self._pending) >= self.MAX_PENDING_STEP_SENDS:
                raise RuntimeError(
                    f"Tianji {self._side} arm: {len(self._pending)} earlier goal(s) "
                    "are still unacknowledged; the controller may be unresponsive."
                )
            now = time.monotonic()
            if any(now >= deadline for _, _, deadline in self._pending.values()):
                raise RuntimeError(
                    f"Tianji {self._side} arm: an earlier goal was not acknowledged "
                    f"within {self.GOAL_ACK_TIMEOUT:.1f}s; the controller may be "
                    "unresponsive."
                )
            self._goal_generation += 1
            generation = self._goal_generation
            future = self._action.send_goal_async(goal)
            self._pending[id(future)] = (
                future,
                generation,
                now + self.GOAL_ACK_TIMEOUT,
            )
        return future, generation

    def _send_goal_async(self, target: np.ndarray, time_from_start: float) -> None:
        """Send a step goal; its outcome is checked on the next command."""
        future, generation = self._submit(target, time_from_start)
        # Outside the lock: an already-done future runs the callback inline,
        # and the callback takes the lock itself.
        future.add_done_callback(
            lambda done: self._on_goal_response(done, generation, target)
        )

    def _on_goal_response(self, future: Any, generation: int, target: Any) -> None:
        """Handle a step goal's accept/reject; runs on the executor thread."""
        handle = future.result()
        superseded = False
        with self._goal_lock:
            entry = self._pending.pop(id(future), None)
            # Past its deadline the next command already faulted on it, so a
            # late answer must neither run a stale target nor clear that fault.
            late = entry is not None and time.monotonic() > entry[2]
            if handle.accepted:
                # Accepted after a newer goal, it would preempt that goal on the
                # controller, so it is canceled instead of installed.
                superseded = (
                    late
                    or self._shutting_down
                    or generation < self._accepted_goal_generation
                )
                if superseded:
                    self._canceling[id(handle)] = handle
                else:
                    self._accepted_goal_generation = generation
                    self._active_goal = handle
        if late:
            self._record_goal_error(
                generation,
                f"Tianji {self._side} goal to {target.tolist()} was acknowledged "
                f"after {self.GOAL_ACK_TIMEOUT:.1f}s"
                + ("; a cancel was requested." if handle.accepted else "."),
            )
        if not handle.accepted:
            if late:
                return
            self._record_goal_error(
                generation,
                f"Tianji {self._side} goal to {target.tolist()} was rejected by "
                "the controller.",
            )
        elif superseded:
            handle.cancel_goal_async()
            handle.get_result_async().add_done_callback(
                lambda done: self._on_canceled_result(handle, done, generation, target)
            )
        else:
            handle.get_result_async().add_done_callback(
                lambda done: self._on_goal_result(done, generation, target)
            )

    def _retire_late_goal(self, future: Any, generation: int, target: Any) -> None:
        """Cancel a blocking goal accepted after its caller gave up on it."""
        handle = future.result()
        with self._goal_lock:
            # A disconnect may already have dropped the entry after its wait
            # timed out; an accepted goal is canceled all the same.
            self._pending.pop(id(future), None)
            if not handle.accepted:
                return
            self._canceling[id(handle)] = handle
        handle.cancel_goal_async()
        handle.get_result_async().add_done_callback(
            lambda done: self._on_canceled_result(handle, done, generation, target)
        )

    def _on_canceled_result(
        self, handle: Any, future: Any, generation: int, target: Any
    ) -> None:
        """Retire a goal whose cancel was requested, and report it if it ran.

        A goal that ended other than canceled finished, or failed, before the
        cancel reached it, so the arm may have moved toward a stale target.
        """
        with self._goal_lock:
            self._canceling.pop(id(handle), None)
        status = future.result().status
        if status != _STATUS_CANCELED:
            self._record_goal_error(
                generation,
                f"Tianji {self._side} goal to {np.asarray(target).tolist()} "
                f"ended with status={status} before its requested cancel took "
                "effect; the arm may have moved toward it.",
            )

    def _on_goal_result(self, future: Any, generation: int, target: Any) -> None:
        """Record a step goal's failure unless a newer goal replaced it."""
        with self._goal_lock:
            if generation == self._accepted_goal_generation:
                self._active_goal = None
        message, is_cancellation = self._goal_failure(future.result(), target)
        if message:
            self._record_goal_error(generation, message, is_cancellation)

    def _goal_failure(self, result: Any, target: Any) -> tuple[Optional[str], bool]:
        """Return ``(why the goal failed or None, whether it was canceled)``.

        A joint trajectory controller ends a preempted goal canceled; an
        aborted goal is a real failure, such as a tolerance violation.
        """
        status = result.status
        error_code = result.result.error_code
        if status == _STATUS_SUCCEEDED and error_code == 0:
            return None, False
        return (
            f"Tianji {self._side} goal to {np.asarray(target).tolist()} finished "
            f"unsuccessfully (status={status}, error_code={error_code}).",
            status == _STATUS_CANCELED,
        )

    def _record_goal_error(
        self, generation: int, message: str, is_cancellation: bool = False
    ) -> None:
        """Keep a step goal's failure for the next command to raise.

        A cancellation of a goal older than the newest accepted one is that
        goal being preempted, so it is not kept. A rejection or abort always
        is, and is not overwritten by a cancellation.
        """
        with self._goal_lock:
            if self._shutting_down:
                return
            if is_cancellation and generation < self._accepted_goal_generation:
                return
            current = self._goal_error
            if (
                current is None
                or (current[2] and not is_cancellation)
                or (current[2] == is_cancellation and generation >= current[0])
            ):
                self._goal_error = (generation, message, is_cancellation)
        self._logger.error(message)

    def _check_goal_error(self) -> None:
        """Raise a failure an earlier step goal recorded, then clear it.

        A cancellation is dropped once a newer goal is accepted, and waits
        while a newer goal is still pending, since that goal most likely
        preempted it. A rejection or abort is always raised.
        """
        with self._goal_lock:
            if self._goal_error is None:
                return
            generation, message, is_cancellation = self._goal_error
            if is_cancellation and self._accepted_goal_generation > generation:
                self._goal_error = None
                return
            if is_cancellation and any(
                pending > generation for _, pending, _ in self._pending.values()
            ):
                return
            self._goal_error = None
        raise RuntimeError(message)

    def _send_goal_blocking(self, target: np.ndarray, time_from_start: float) -> None:
        """Send a goal and wait until it finishes successfully, or raise."""
        future, generation = self._submit(target, time_from_start)
        acknowledged = False
        try:
            acknowledged = ROS2NodeSession.wait(future, timeout=self.GOAL_ACK_TIMEOUT)
        finally:
            if not acknowledged:
                # Also on an interrupt: left pending until it resolves, then
                # canceled if accepted, so it never runs unattended.
                future.add_done_callback(
                    lambda done: self._retire_late_goal(done, generation, target)
                )
        if not acknowledged:
            raise RuntimeError(
                f"Tianji {self._side} goal to {target.tolist()} was not "
                f"acknowledged within {self.GOAL_ACK_TIMEOUT:.0f}s."
            )
        handle = future.result()
        with self._goal_lock:
            self._pending.pop(id(future), None)
            accepted = handle.accepted
            disconnecting = self._shutting_down
            # stop() was called while this goal awaited acknowledgment.
            stopped = generation < self._accepted_goal_generation
            if accepted and not (disconnecting or stopped):
                self._accepted_goal_generation = generation
                self._active_goal = handle
            elif accepted:
                # Tracked in the same step that retires the send, so a
                # disconnect never sees it as neither pending nor canceling.
                self._canceling[id(handle)] = handle
        if not accepted:
            raise RuntimeError(
                f"Tianji {self._side} goal to {target.tolist()} was rejected by "
                "the controller."
            )
        if disconnecting or stopped:
            self._cancel_tracked(handle)
            raise RuntimeError(
                f"Tianji {self._side} arm "
                + ("disconnected mid-goal." if disconnecting else "was stopped.")
            )

        result_future = handle.get_result_async()
        finished = False
        try:
            finished = ROS2NodeSession.wait(
                result_future, timeout=time_from_start + self.RESULT_TIMEOUT_MARGIN
            )
        finally:
            if not finished:
                # Also on an interrupt. Tracked until it really ends, so a
                # disconnect cancels it again if the controller ignores this.
                with self._goal_lock:
                    if self._active_goal is handle:
                        self._active_goal = None
                    self._canceling[id(handle)] = handle
                result_future.add_done_callback(
                    lambda done: self._on_canceled_result(
                        handle, done, generation, target
                    )
                )
                cancel_results = self._request_cancel([handle])
        if not finished:
            self._await_cancel(
                cancel_results, time.monotonic() + self.TEARDOWN_CONFIRM_TIMEOUT
            )
            raise RuntimeError(
                f"Tianji {self._side} goal to {target.tolist()} did not finish "
                f"within {time_from_start + self.RESULT_TIMEOUT_MARGIN:.0f}s; "
                "a cancel was requested."
            )
        with self._goal_lock:
            if self._active_goal is handle:
                self._active_goal = None
        message, _ = self._goal_failure(result_future.result(), target)
        if message:
            raise RuntimeError(message)

    def _cancel_goals(self) -> bool:
        """Cancel every goal; return whether none is left unanswered or unconfirmed.

        Known goals are canceled at once; an unanswered send is canceled the
        moment it is accepted. Goals stay tracked until the controller
        reports them ended.
        """
        with self._goal_lock:
            self._shutting_down = True
            handles = [self._active_goal] if self._active_goal is not None else []
            handles.extend(self._canceling.values())
            self._active_goal = None
            self._goal_generation += 1
            for handle in handles:
                self._canceling[id(handle)] = handle
        if self._action is None:
            # Nothing was ever sent through this node.
            return True
        # An unanswered send is retired, and canceled if accepted, by its own
        # response handler, which sees the shutdown latched above.
        for handle in handles:
            self._cancel_tracked(handle)
        if self._wait_until_stopped(self.TEARDOWN_CONFIRM_TIMEOUT):
            return True
        self._logger.warning(
            "Tianji %s arm has goals still unanswered or unconfirmed after %.1fs; "
            "waiting up to %.0fs more before closing its ROS2 node.",
            self._side,
            self.TEARDOWN_CONFIRM_TIMEOUT,
            self.TEARDOWN_GRACE_PERIOD,
        )
        if self._wait_until_stopped(self.TEARDOWN_GRACE_PERIOD):
            return True
        self._logger.error(
            "Tianji %s arm could not confirm its goals stopped; the arm may "
            "still be moving.",
            self._side,
        )
        return False

    def _cancel_tracked(self, handle: Any) -> None:
        """Cancel a handle in :attr:`_canceling`; it leaves once it has ended."""
        handle.cancel_goal_async()
        handle.get_result_async().add_done_callback(
            lambda _: self._forget_canceling(handle)
        )

    def _forget_canceling(self, handle: Any) -> None:
        with self._goal_lock:
            self._canceling.pop(id(handle), None)

    def _wait_until_stopped(self, timeout: float) -> bool:
        """Wait until no send is unanswered and no cancel is unconfirmed."""
        deadline = time.monotonic() + timeout
        while True:
            with self._goal_lock:
                if not self._pending and not self._canceling:
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)

    @staticmethod
    def _request_cancel(handles: list[Any]) -> list[Any]:
        """Ask the controller to cancel each handle; return their result futures."""
        results = []
        for handle in handles:
            handle.cancel_goal_async()
            results.append(handle.get_result_async())
        return results

    def _await_cancel(self, results: list[Any], deadline: float) -> None:
        """Wait for each canceled goal to reach a terminal state."""
        for result in results:
            if not ROS2NodeSession.wait(result, max(0.0, deadline - time.monotonic())):
                self._logger.error(
                    "Tianji %s goal cancellation was not confirmed; the arm may "
                    "still be moving.",
                    self._side,
                )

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

"""Closed-loop LIBERO macro-action controller for a Robot-Use agent.

Turns a validated tool command (``move_to``, ``move_delta``, or
``set_gripper``) into robosuite OSC steps and stops when the target is
reached, the arm is blocked, the task ends, or the native-step budget expires.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from rlinf.envs.robot_use.geometry import (
    infer_gripper_status,
    matrix_to_rpy,
    rpy_to_matrix,
)

LIBERO_SCHEMA: dict[str, tuple[str, ...]] = {
    "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "gripper": ("width",),
}
_DECIMAL_N = {"x": 1, "y": 1, "z": 1, "roll": 2, "pitch": 2, "yaw": 2, "width": 1}


def native_grip_direction(
    opening: float,
    opening_target: float | None,
    grip_rate: float | None = None,
) -> float:
    """Return the Panda command that walks the gripper opening toward its target.

    The command is ``1`` while the opening is above the target and ``-1`` while
    it is below. A zero command holds the gripper.
    """
    if opening_target is None:
        return 0.0
    rate = MotionController.GRIP_RATE if grip_rate is None else grip_rate
    if opening > opening_target + rate / 2:
        return 1.0
    if opening < opening_target - rate / 2:
        return -1.0
    return 0.0


def pd_offsets(
    position_error: np.ndarray,
    rotation_error: np.ndarray,
    linear_velocity: np.ndarray,
    angular_velocity: np.ndarray,
) -> np.ndarray:
    """Return clipped OSC offsets from the lead/PD law."""
    error = np.concatenate([position_error, rotation_error])
    twist = np.concatenate([linear_velocity, angular_velocity])
    span = np.array([MotionController.SPAN_M] * 3 + [MotionController.SPAN_RAD] * 3)
    return np.clip((error - MotionController.LEAD_S * twist) / span, -1.0, 1.0)


class ActionProgress:
    """Reached and blocked/stall stopping for one macro action."""

    POS_TOL_M = 0.003
    ROT_TOL_RAD = 0.02
    PROGRESS_M = 0.001
    PROGRESS_RAD = 0.005
    BLOCKED_STEP_N = 2
    STALL_STEP_N = 6

    def __init__(self) -> None:
        self.least_pos_err = math.inf
        self.least_rot_err = math.inf
        self.stall_step_n = 0
        self.slow_stall_step_n = 0
        self.is_stopping = False

    def update(
        self,
        *,
        pos_err: float,
        rot_err: float,
        is_slow: bool,
        fingers_done: bool,
        opening_reached: bool,
    ) -> str | None:
        """Return ``reached`` or ``stopped``, or None while the arm continues."""
        is_at_rest = is_slow and fingers_done and opening_reached
        arm_reached = pos_err < self.POS_TOL_M and rot_err < self.ROT_TOL_RAD
        if is_at_rest and (arm_reached or self.is_stopping):
            return "stopped" if self.is_stopping else "reached"
        if self.is_stopping:
            return None
        if (
            arm_reached
            or pos_err < self.least_pos_err - self.PROGRESS_M
            or rot_err < self.least_rot_err - self.PROGRESS_RAD
        ):
            self.least_pos_err = min(self.least_pos_err, pos_err)
            self.least_rot_err = min(self.least_rot_err, rot_err)
            self.stall_step_n = self.slow_stall_step_n = 0
        else:
            self.stall_step_n += 1
            self.slow_stall_step_n = self.slow_stall_step_n + 1 if is_slow else 0
        if not arm_reached and (
            self.slow_stall_step_n >= self.BLOCKED_STEP_N
            or self.stall_step_n >= self.STALL_STEP_N
        ):
            self.is_stopping = True
            if is_at_rest:
                return "stopped"
        return None


def _robosuite_env(env: Any) -> Any:
    seen: set[int] = set()
    current = env
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        # OffScreenRenderEnv exposes sim and robots, but _get_observations
        # lives on the wrapped robosuite env.
        if (
            hasattr(current, "_get_observations")
            and hasattr(current, "sim")
            and hasattr(current, "robots")
        ):
            return current
        current = getattr(current, "env", None)
    raise RuntimeError("Robot-Use control requires the robosuite environment.")


def _round_state(values: dict[str, float]) -> dict[str, dict[str, float]]:
    return {
        part: {
            name: round(float(values[name]), _DECIMAL_N[name]) + 0.0
            for name in quantities
        }
        for part, quantities in LIBERO_SCHEMA.items()
    }


def _base(scene: Any) -> tuple[np.ndarray, np.ndarray]:
    sim = scene.sim
    body = sim.model.body_name2id("robot0_base")
    return sim.data.body_xpos[body].copy(), sim.data.body_xmat[body].reshape(
        3, 3
    ).copy()


def _tool(observation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    return (
        np.asarray(observation["robot0_eef_pos"], dtype=np.float64),
        np.asarray(observation["robot0_eef_quat"], dtype=np.float64),
        float(
            observation["robot0_gripper_qpos"][0]
            - observation["robot0_gripper_qpos"][1]
        ),
    )


def measure_quantities(
    scene: Any, observation: dict[str, np.ndarray]
) -> dict[str, float]:
    """Read tool pose in the robot base frame and the finger gap."""
    import robosuite.utils.transform_utils as transform

    base_pos, base_rot = _base(scene)
    tool_pos, tool_quat, gap = _tool(observation)
    pos_cm = base_rot.T @ (tool_pos - base_pos) * 100.0
    rpy = matrix_to_rpy(base_rot.T @ transform.quat2mat(tool_quat))
    values = dict(zip(LIBERO_SCHEMA["arm"], [*pos_cm, *rpy]))
    values["width"] = gap * 100.0
    return values


def observe_state(env: Any) -> dict[str, dict[str, float]]:
    """Return the rounded arm and gripper state of one LIBERO environment."""
    scene = _robosuite_env(env)
    observation = scene._get_observations()
    return _round_state(measure_quantities(scene, observation))


class MotionController:
    """Closed-loop OSC execution of one embodied motion tool command.

    Supports:
    - ``move_to``: absolute robot-base target coordinates (cm) & optional angles (rad)
    - ``move_delta``: relative Cartesian displacement (cm) & base-frame incremental
      rotation matrix multiplication (avoiding Euler-angle gimbal coupling)
    - ``set_gripper``: explicit discrete ``"open"`` / ``"close"`` holding arm pose
    """

    WORKSPACE_LIMITS_CM: tuple[tuple[float, float], ...] = (
        (-10.0, 105.0),
        (-65.0, 65.0),
        (-20.0, 95.0),
    )
    POS_DELTA_M = 0.05
    ROT_DELTA_RAD = 0.5
    GRIP_RATE = 0.25
    GRIP_SPAN_CM = 8.0
    LEAD_S = 0.04
    SPAN_M = 0.015
    SPAN_RAD = 0.15
    DECOUPLE_DAMPING = 0.1
    DECOUPLE_MAX = 0.5
    DECOUPLE_JOINT_MARGIN_RAD = 0.2
    DECOUPLE_ROT_ERR_RAD = 0.1
    REST_MPS = 0.03
    REST_RADPS = 0.15
    GRIP_STILL_M = 0.0005
    GRIP_TOL_CM = 0.5
    MAX_ACTION_STEP_N = 100

    def __init__(
        self, scene: Any, observation: dict[str, np.ndarray], cmd: Mapping[str, Any]
    ) -> None:
        if not isinstance(cmd, Mapping):
            raise ValueError(
                f"LIBERO tool command must be a mapping, got {type(cmd).__name__}"
            )
        import robosuite.utils.transform_utils as transform

        self.scene = scene
        self.gripper = scene.robots[0].gripper
        measured = measure_quantities(scene, observation)
        base_pos, base_rot = _base(scene)
        tool_pos, tool_quat, _ = _tool(observation)
        curr_rot_base = base_rot.T @ transform.quat2mat(tool_quat)

        raw_tool = cmd.get("tool")
        tool = raw_tool.strip() if isinstance(raw_tool, str) else ""
        target_pos_cm = np.array(
            [measured["x"], measured["y"], measured["z"]], dtype=np.float64
        )
        target_rot_base = curr_rot_base.copy()
        opening_target: float | None = None

        def _finite_float(val: Any, name: str) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"LIBERO tool field {name!r} must be numeric, got {val!r}"
                )
            out = float(val)
            if not math.isfinite(out):
                raise ValueError(
                    f"LIBERO tool field {name!r} must be finite, got {val!r}"
                )
            return out

        if tool == "move_to":
            for idx, axis in enumerate(("x", "y", "z")):
                if cmd.get(axis) is not None:
                    target_pos_cm[idx] = _finite_float(cmd[axis], axis)
            if any(cmd.get(a) is not None for a in ("roll", "pitch", "yaw")):
                rpy = np.array(
                    [
                        _finite_float(cmd["roll"], "roll")
                        if cmd.get("roll") is not None
                        else measured["roll"],
                        _finite_float(cmd["pitch"], "pitch")
                        if cmd.get("pitch") is not None
                        else measured["pitch"],
                        _finite_float(cmd["yaw"], "yaw")
                        if cmd.get("yaw") is not None
                        else measured["yaw"],
                    ],
                    dtype=np.float64,
                )
                target_rot_base = rpy_to_matrix(rpy)
        elif tool == "move_delta":
            dx = _finite_float(cmd["dx"], "dx") if cmd.get("dx") is not None else 0.0
            dy = _finite_float(cmd["dy"], "dy") if cmd.get("dy") is not None else 0.0
            dz = _finite_float(cmd["dz"], "dz") if cmd.get("dz") is not None else 0.0
            target_pos_cm = target_pos_cm + np.array([dx, dy, dz], dtype=np.float64)
            droll = (
                _finite_float(cmd["droll"], "droll")
                if cmd.get("droll") is not None
                else 0.0
            )
            dpitch = (
                _finite_float(cmd["dpitch"], "dpitch")
                if cmd.get("dpitch") is not None
                else 0.0
            )
            dyaw = (
                _finite_float(cmd["dyaw"], "dyaw")
                if cmd.get("dyaw") is not None
                else 0.0
            )
            if abs(droll) > 1e-9 or abs(dpitch) > 1e-9 or abs(dyaw) > 1e-9:
                target_rot_base = (
                    rpy_to_matrix(np.array([droll, dpitch, dyaw])) @ curr_rot_base
                )
        elif tool == "set_gripper":
            raw_state = cmd.get("state")
            gstate = raw_state.strip().lower() if isinstance(raw_state, str) else ""
            if gstate == "open":
                opening_target = 1.0
            elif gstate == "close":
                opening_target = -1.0
            else:
                raise ValueError(f"Unsupported gripper state: {raw_state!r}")
        else:
            raise ValueError(f"Unsupported motion tool: {raw_tool!r}")

        for idx, (lo, hi) in enumerate(self.WORKSPACE_LIMITS_CM):
            target_pos_cm[idx] = float(np.clip(target_pos_cm[idx], lo, hi))

        self.pos_target = base_pos + base_rot @ (target_pos_cm / 100.0)
        self.quat_target = transform.mat2quat(base_rot @ target_rot_base)
        self.opening_target = opening_target
        self.width_target = (
            None
            if opening_target is None
            else self.GRIP_SPAN_CM * (opening_target + 1.0) / 2.0
        )
        self.observation = observation
        self.pos, self.quat, self.gap = _tool(observation)
        self.vel, self.ang_vel = self._velocity()
        self.progress = ActionProgress()

    def move(
        self, budget: int
    ) -> tuple[dict[str, np.ndarray], list[list[float]], list[float], bool, str]:
        """Step until reached, stopped, done, budget, or the action cap."""
        actions: list[list[float]] = []
        rewards: list[float] = []
        steps = min(self.MAX_ACTION_STEP_N, max(int(budget), 0))
        for _ in range(steps):
            native = np.concatenate([self._arm_offsets(), [self._grip_direction()]])
            self.observation, reward, task_done, _info = self.scene.step(native)
            actions.append(native.tolist())
            rewards.append(float(reward))
            if task_done:
                return self.observation, actions, rewards, True, "done"
            outcome = self._step_outcome()
            if outcome is not None:
                return self.observation, actions, rewards, False, outcome
        done = len(actions) >= budget
        return (
            self.observation,
            actions,
            rewards,
            done,
            "budget" if done else "timeout",
        )

    def _arm_offsets(self) -> np.ndarray:
        import robosuite.utils.transform_utils as transform

        rotation = transform.quat_multiply(
            self.quat_target, transform.quat_inverse(self.quat)
        )
        if rotation[3] < 0.0:
            rotation = -rotation
        rot_err = transform.quat2axisangle(rotation)
        offsets = pd_offsets(
            self.pos_target - self.pos, rot_err, self.vel, self.ang_vel
        )
        if (
            np.linalg.norm(rot_err) > self.DECOUPLE_ROT_ERR_RAD
            or self._joint_margin() < self.DECOUPLE_JOINT_MARGIN_RAD
        ):
            return offsets
        return self._decouple(offsets)

    def _joint_margin(self) -> float:
        robot = self.scene.robots[0]
        sim = self.scene.sim
        joint_positions = sim.data.qpos[robot._ref_joint_pos_indexes]
        lower_limits, upper_limits = sim.model.jnt_range[robot._ref_joint_indexes].T
        return float(
            np.min(
                np.minimum(
                    joint_positions - lower_limits, upper_limits - joint_positions
                )
            )
        )

    def _decouple(self, offsets: np.ndarray) -> np.ndarray:
        from robosuite.utils.control_utils import opspace_matrices

        ctrl = self.scene.robots[0].controller
        if not getattr(ctrl, "uncoupling", False):
            return offsets
        lambda_full, lambda_pos, lambda_ori, _ = opspace_matrices(
            ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori
        )
        block_inertia = np.zeros((6, 6))
        block_inertia[:3, :3], block_inertia[3:, 3:] = lambda_pos, lambda_ori
        scale = np.array([self.POS_DELTA_M] * 3 + [self.ROT_DELTA_RAD] * 3)
        coupling = np.linalg.solve(lambda_full, block_inertia) * (
            scale[None, :] / scale[:, None]
        )
        coupling_inverse = np.linalg.solve(
            coupling.T @ coupling + self.DECOUPLE_DAMPING**2 * np.eye(6), coupling.T
        )
        twist = np.concatenate([self.vel, self.ang_vel])
        decoupled = coupling_inverse @ offsets + float(ctrl.kd[0] / ctrl.kp[0]) * (
            np.eye(6) - coupling_inverse
        ) @ (twist / scale)
        correction = np.clip(decoupled - offsets, -self.DECOUPLE_MAX, self.DECOUPLE_MAX)
        return np.clip(offsets + correction, -1.0, 1.0)

    def _grip_direction(self) -> float:
        opening = (
            0.0
            if self.opening_target is None
            else float(self.gripper.current_action[0])
        )
        return native_grip_direction(opening, self.opening_target, self.GRIP_RATE)

    def _velocity(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self.scene.sim
        site = self.scene.robots[0].controller.eef_name
        return (
            np.array(sim.data.get_site_xvelp(site), dtype=np.float64),
            np.array(sim.data.get_site_xvelr(site), dtype=np.float64),
        )

    def _step_outcome(self) -> str | None:
        import robosuite.utils.transform_utils as transform

        previous_gap = self.gap
        self.pos, self.quat, self.gap = _tool(self.observation)
        self.vel, self.ang_vel = self._velocity()
        rotation = transform.quat_multiply(
            self.quat_target, transform.quat_inverse(self.quat)
        )
        if rotation[3] < 0.0:
            rotation = -rotation
        rot_err = float(np.linalg.norm(transform.quat2axisangle(rotation)))
        pos_err = float(np.linalg.norm(self.pos_target - self.pos))
        is_slow = (
            np.linalg.norm(self.vel) < self.REST_MPS
            and np.linalg.norm(self.ang_vel) < self.REST_RADPS
        )
        fingers_done = (
            self.width_target is None
            or abs(self.gap - previous_gap) < self.GRIP_STILL_M
            or abs(self.gap * 100.0 - self.width_target) < self.GRIP_TOL_CM
        )
        opening = float(self.gripper.current_action[0])
        opening_reached = (
            self.opening_target is None
            or abs(opening - self.opening_target) < self.GRIP_RATE / 2
        )
        was_stopping = self.progress.is_stopping
        outcome = self.progress.update(
            pos_err=pos_err,
            rot_err=rot_err,
            is_slow=is_slow,
            fingers_done=fingers_done,
            opening_reached=opening_reached,
        )
        if self.progress.is_stopping and not was_stopping:
            self.pos_target = self.pos.copy()
            self.quat_target = self.quat.copy()
        return outcome


def execute_command(
    env: Any,
    cmd: Mapping[str, Any] | None,
    *,
    native_budget: int,
    last_gripper_cmd: str = "open",
) -> dict[str, Any]:
    """Execute one motion command inside the simulator and return structured feedback."""
    if cmd is None:
        return {
            "observation": None,
            "reward": 0.0,
            "success": False,
            "done": True,
            "outcome": "parse",
            "native_steps": 0,
            "native_actions": [],
            "feedback": None,
        }
    if not isinstance(cmd, Mapping):
        raise ValueError(
            f"LIBERO tool command must be a mapping, got {type(cmd).__name__}"
        )
    scene = _robosuite_env(env)
    observation = scene._get_observations()
    prev_state = _round_state(measure_quantities(scene, observation))
    if int(native_budget) <= 0:
        return {
            "observation": observation,
            "reward": 0.0,
            "success": False,
            "done": True,
            "outcome": "budget",
            "native_steps": 0,
            "native_actions": [],
            "state": prev_state,
            "feedback": {
                "outcome": "budget",
                "actual_delta_cm": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                "gripper_status": infer_gripper_status(
                    prev_state["gripper"]["width"], last_gripper_cmd
                ),
            },
        }
    controller = MotionController(scene, observation, cmd)
    observation, actions, rewards, done, outcome = controller.move(int(native_budget))
    success = bool(done) and sum(rewards) > 0.0
    curr_state = _round_state(measure_quantities(scene, observation))
    eff_cmd = (
        str(cmd.get("state", "")).strip().lower()
        if cmd.get("tool") == "set_gripper"
        else last_gripper_cmd
    )
    prev_arm = prev_state["arm"]
    curr_arm = curr_state["arm"]
    feedback = {
        "outcome": str(outcome),
        "actual_delta_cm": {
            "dx": round(curr_arm["x"] - prev_arm["x"], 1),
            "dy": round(curr_arm["y"] - prev_arm["y"], 1),
            "dz": round(curr_arm["z"] - prev_arm["z"], 1),
        },
        "gripper_status": infer_gripper_status(curr_state["gripper"]["width"], eff_cmd),
    }
    return {
        "observation": observation,
        "reward": 1.0 if success else 0.0,
        "success": success,
        "done": done,
        "outcome": outcome,
        "native_steps": len(actions),
        "native_actions": actions,
        "state": curr_state,
        "feedback": feedback,
        "last_gripper_cmd": eff_cmd,
    }

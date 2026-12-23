#!/usr/bin/env python3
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

"""Check the R2 controller's own TCP servo (ServoL) with one small move.

The controller enters remote mode and solves its own inverse kinematics. The
script streams both measured TCP poses for a second (nothing should move),
then moves one hand ``--distance`` along ``--axis`` and back at
``--speed``, holding the other hand, and finally returns the controller to
ServoJ. Each phase prints the target and measured TCP and the joints that
moved. Keep the emergency stop at hand.

Example::

    python -m toolkits.realworld_check.test_r2_servol --arm right --axis x \\
        --distance 0.02 --speed 0.01
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.spatial.transform import Rotation as R


def _pose_xyzquat(xyz_rpy: np.ndarray) -> np.ndarray:
    """Turn ``/robotic/tcp_data``'s ``[x, y, z, r, p, y]`` into ``[xyz, xyzw]``."""
    v = np.asarray(xyz_rpy, dtype=np.float64).reshape(6)
    return np.concatenate([v[:3], R.from_euler("xyz", v[3:]).as_quat()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    parser.add_argument("--axis", choices=("x", "y", "z"), default="x")
    parser.add_argument(
        "--distance", type=float, default=0.02, help="Move length in m (<= 0.05)."
    )
    parser.add_argument(
        "--speed", type=float, default=0.01, help="Move speed in m/s (<= 0.03)."
    )
    parser.add_argument("--rate", type=float, default=50.0, help="Stream rate in Hz.")
    parser.add_argument(
        "--nullspace",
        choices=("empty", "joints"),
        default="empty",
        help="ServoL nullspace: empty, or the 14 measured arm joints.",
    )
    parser.add_argument(
        "--teleop-state",
        action="store_true",
        help=(
            "Ask the system state machine for AUTOMATIC/TELEOP before streaming "
            "and for AUTOMATIC/IDLE afterwards."
        ),
    )
    args = parser.parse_args()
    if not 0 < args.distance <= 0.05 or not 0 < args.speed <= 0.03:
        parser.error("keep --distance in (0, 0.05] m and --speed in (0, 0.03] m/s")

    from rlinf.robotics.parts.arms.r2 import (
        R2_MODE_REMOTE,
        R2_MODE_SERVOJ,
        R2Connection,
    )

    conn = R2Connection(enable_base=False, cameras=[])
    conn.connect()

    def change_state(main: int, sub: int) -> None:
        """Request a system state and print what the state machine answers."""
        from state_machine_msgs.srv import ChangeState

        if "/change_state" not in conn._services:
            conn._client("/change_state", ChangeState)

        def fill(req):
            req.target_main_state = main
            req.target_sub_state = sub
            req.trigger = "api_request"

        resp = conn._call_service("/change_state", fill, timeout=15.0)
        if resp is None:
            print(f"[change_state {main}/{sub}] no answer")
            return
        print(
            f"[change_state {main}/{sub}] success={resp.success} "
            f"error_code={resp.error_code} message={resp.message!r} "
            f"now={resp.current_main_state}/{resp.current_sub_state}"
        )

    np.set_printoptions(precision=4, suppress=True)
    period = 1.0 / args.rate
    axis = "xyz".index(args.axis)

    def measured() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        st = conn.read_state()
        arms = np.concatenate(
            [
                np.asarray(st["left_joint_positions"]),
                np.asarray(st["right_joint_positions"]),
            ]
        )
        return (
            _pose_xyzquat(st["left_tcp_pose"]),
            _pose_xyzquat(st["right_tcp_pose"]),
            arms,
        )

    def sm_state() -> str:
        """Return the state machine's ``main/sub`` state, or ``?``."""
        from state_machine_msgs.srv import GetSMState

        if "/get_sm_state" not in conn._services:
            conn._client("/get_sm_state", GetSMState)
        resp = conn._call_service("/get_sm_state", lambda _req: None, timeout=2.0)
        if resp is None:
            return "?"
        state = resp.state
        return f"{state.current_main_state}/{state.current_sub_state}"

    def controller_state(label: str) -> None:
        """Print what the controller reports about its mode and faults."""
        resp = conn._call_service(
            "/robotic/get_system_state_cmd", lambda _req: None, timeout=2.0
        )
        if resp is None:
            print(f"[{label}] get_system_state: no answer")
            return
        err = getattr(resp, "error_code", None)
        print(
            f"[{label}] run_mode={getattr(resp, 'run_mode', '?')} "
            f"cmd_start={getattr(resp, 'cmd_start', '?')} "
            f"state={getattr(resp, 'state', '?')} "
            f"message={getattr(resp, 'message', '')!r} "
            f"error_code={getattr(err, 'code', err)} "
            f"system_state={sm_state()}"
        )

    nullspace: list[float] = []

    def send(left: np.ndarray, right: np.ndarray) -> None:
        conn.servo_tcp(left, right, nullspace=nullspace)

    def stream(left: np.ndarray, right: np.ndarray, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            t0 = time.monotonic()
            send(left, right)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def report(label: str, target: np.ndarray, q0: np.ndarray) -> None:
        left, right, q = measured()
        hand = right if args.arm == "right" else left
        print(
            f"[{label}] target {args.arm} xyz={target[:3]} measured xyz={hand[:3]} "
            f"err={np.linalg.norm(hand[:3] - target[:3]) * 1000:.1f} mm, "
            f"max joint change {np.abs(q - q0).max():.4f} rad"
        )

    try:
        time.sleep(0.5)
        left0, right0, q0 = measured()
        print(f"start: left={left0[:3]} right={right0[:3]}")
        if args.nullspace == "joints":
            nullspace[:] = [float(x) for x in q0]
        controller_state("before")
        if args.teleop_state:
            # AUTOMATIC (3) / TELEOP (5) in state_machine_msgs/SystemState.
            change_state(3, 5)
            time.sleep(0.5)
        if not conn.switch_controller(R2_MODE_REMOTE):
            raise RuntimeError("The controller refused remote mode.")
        time.sleep(0.3)
        controller_state("remote")
        print("Controller in remote mode. Holding both measured TCP poses for 1 s.")
        stream(left0, right0, 1.0)
        report("hold", right0 if args.arm == "right" else left0, q0)
        controller_state("after hold")

        moving = (right0 if args.arm == "right" else left0).copy()
        n = max(1, int(round(args.distance / args.speed * args.rate)))
        for leg, sign in (("out", 1.0), ("back", -1.0)):
            for _ in range(n):
                t0 = time.monotonic()
                moving[axis] += sign * args.distance / n
                if args.arm == "right":
                    send(left0, moving)
                else:
                    send(moving, right0)
                time.sleep(max(0.0, period - (time.monotonic() - t0)))
            if args.arm == "right":
                stream(left0, moving, 0.5)
            else:
                stream(moving, right0, 0.5)
            report(leg, moving, q0)
    finally:
        try:
            conn.switch_controller(R2_MODE_SERVOJ)
            print("Controller back in ServoJ mode.")
            if args.teleop_state:
                change_state(3, 0)
        finally:
            conn.disconnect()


if __name__ == "__main__":
    main()

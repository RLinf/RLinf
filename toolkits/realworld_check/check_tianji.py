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

"""Inspect a Tianji station, supervise a hold release, or hold a connected CCS-680."""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import FrameType

from rlinf.robotics.parts.claims import DeviceClaim
from rlinf.robotics.parts.tianji.arm import NativeArm
from rlinf.robotics.parts.tianji.device import (
    TianjiDevice,
    require_das_devices,
    require_sdk_port,
)
from rlinf.robotics.robots.tianji import TianjiConfig, TianjiRobot


def _confirm_release() -> bool:
    if not sys.stdin.isatty():
        raise RuntimeError(
            "Releasing a held station requires an interactive control-host terminal."
        )
    answer = input(
        "双臂仍在持位，退出持位会解除支撑。请确认双臂静止、无悬吊负载、"
        "工作区无人、急停可用且无其他控制端。确认后输入 IDLE 并回车，其他输入取消："
    )
    return answer.strip() == "IDLE"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--probe",
        action="store_true",
        help="Read fresh arm feedback over an exclusive SDK connection",
    )
    mode.add_argument(
        "--hold",
        action="store_true",
        help="Enable joint impedance and start both DAS grippers at their configured startup apertures",
    )
    mode.add_argument(
        "--prepare-idle",
        action="store_true",
        help="Check idle feedback, or interactively release a verified stationary hold",
    )
    parser.add_argument(
        "--robot-ip",
        default=os.environ.get("TIANJI_ROBOT_IP", ""),
        help="Override the robot IP in the installation profile",
    )
    parser.add_argument("--sdk-root", default=os.environ.get("TIANJI_SDK_ROOT", ""))
    parser.add_argument(
        "--profile",
        default=os.environ.get("TIANJI_PROFILE") or None,
        help="Installation YAML; defaults to the packaged CCS-680 calibration",
    )
    parser.add_argument("--confirmed-estop", action="store_true")
    parser.add_argument("--confirmed-joint-mapping", action="store_true")
    parser.add_argument("--confirmed-robot-model", default="")
    args = parser.parse_args()
    if args.prepare_idle and not (
        args.confirmed_estop
        and args.confirmed_joint_mapping
        and args.confirmed_robot_model == "CCS-680"
    ):
        parser.error(
            "--prepare-idle requires --confirmed-estop, --confirmed-joint-mapping and --confirmed-robot-model CCS-680"
        )
    robot = TianjiRobot.build(
        TianjiConfig(
            node_rank=0,
            runtime_dir=args.sdk_root,
            profile_path=args.profile,
            robot_ip=args.robot_ip,
            enable_hardware=args.hold or args.prepare_idle,
            confirmed_estop=args.confirmed_estop,
            confirmed_joint_mapping=args.confirmed_joint_mapping,
            confirmed_robot_model=args.confirmed_robot_model,
        )
    )
    device = robot.child("station", TianjiDevice)
    if not (args.probe or args.hold or args.prepare_idle):
        print(
            json.dumps(
                {
                    "actions": device.action_features,
                    "observations": device.observation_features,
                },
                indent=2,
            )
        )
        return
    if not device.runtime_dir:
        parser.error("Set --sdk-root or TIANJI_SDK_ROOT")
    if args.probe or args.prepare_idle:
        with DeviceClaim(
            f"tianji:{device.profile['robot_ip']}", "Tianji controller check"
        ):
            require_sdk_port()
            if args.prepare_idle:
                require_das_devices(device.profile)
            arm = NativeArm(str(Path(device.runtime_dir) / "arm_sdk"), device.profile)
            try:
                arm.open()
                if args.prepare_idle:
                    released = arm.prepare_collection_idle(_confirm_release)
                    print(
                        "Station hold released; idle feedback confirmed."
                        if released
                        else "Station already idle."
                    )
                    return
                frame = arm.read()
                print(
                    json.dumps(
                        {
                            key: value.tolist() if hasattr(value, "tolist") else value
                            for key, value in frame.items()
                        },
                        indent=2,
                    )
                )
            finally:
                arm.close()
        return

    def stop(_signum: int, _frame: FrameType | None) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        robot.connect()
        print("Joint impedance active. Press Ctrl+C to release.", flush=True)
        while True:
            sample = device.get_observation()
            print(
                "Measured TCP/grips:",
                sample["state"].round(5),
                "grip targets:",
                sample["gripper_targets"],
                flush=True,
            )
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()

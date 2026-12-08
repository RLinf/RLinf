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

"""Check a Tianji CCS-680 station on its control host.

With no arguments, print the action and observation schemas offline. Pass
``--probe`` to read live feedback from both arms. The hold and idle modes
use the station's hardware confirmation options.
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import FrameType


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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for name, description in (
        ("probe", "Read fresh feedback from both arms"),
        ("hold", "Hold both arms and move the grippers to their startup apertures"),
        ("prepare-idle", "Check idle feedback or release a verified stationary hold"),
    ):
        mode.add_argument(
            f"--{name}", dest="mode", action="store_const", const=name, help=description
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
    if args.mode in ("hold", "prepare-idle") and not (
        args.confirmed_estop
        and args.confirmed_joint_mapping
        and args.confirmed_robot_model == "CCS-680"
    ):
        parser.error(
            f"--{args.mode} requires --confirmed-estop, --confirmed-joint-mapping "
            "and --confirmed-robot-model CCS-680"
        )
    if args.mode and not args.sdk_root:
        parser.error("Set --sdk-root or TIANJI_SDK_ROOT")
    return args


def main() -> None:
    """Inspect the station or run the selected physical check."""
    args = _parse_args()

    from rlinf.robotics.parts.claims import DeviceClaim
    from rlinf.robotics.parts.tianji.arm import NativeArm
    from rlinf.robotics.parts.tianji.device import (
        TianjiDevice,
        require_das_devices,
        require_sdk_port,
    )
    from rlinf.robotics.robots.tianji import TianjiConfig, TianjiRobot

    robot = TianjiRobot.build(
        TianjiConfig(
            node_rank=0,
            runtime_dir=args.sdk_root,
            profile_path=args.profile,
            robot_ip=args.robot_ip,
            enable_hardware=args.mode in ("hold", "prepare-idle"),
            confirmed_estop=args.confirmed_estop,
            confirmed_joint_mapping=args.confirmed_joint_mapping,
            confirmed_robot_model=args.confirmed_robot_model,
        )
    )
    device = robot.child("station", TianjiDevice)
    if args.mode is None:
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
    if args.mode in ("probe", "prepare-idle"):
        with DeviceClaim(
            f"tianji:{device.profile['robot_ip']}", "Tianji controller check"
        ):
            require_sdk_port()
            if args.mode == "prepare-idle":
                require_das_devices(device.profile)
            arm = NativeArm(str(Path(device.runtime_dir) / "arm_sdk"), device.profile)
            try:
                arm.open()
                if args.mode == "prepare-idle":
                    released = arm.prepare_collection_idle(_confirm_release)
                    print(
                        "Station hold released; idle feedback confirmed."
                        if released
                        else "Station already idle."
                    )
                    return
                print(
                    json.dumps(
                        arm.read(), default=lambda array: array.tolist(), indent=2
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

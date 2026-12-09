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

"""Inspect a Tianji profile, read arm feedback, or hold a connected CCS-680."""

import argparse
import json
import os
import signal
import time
from pathlib import Path
from types import FrameType

from rlinf.robotics.parts.claims import DeviceClaim
from rlinf.robotics.parts.tianji.arm import NativeArm
from rlinf.robotics.parts.tianji.device import (
    TianjiDevice,
    load_profile,
    require_sdk_port,
)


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
    parser.add_argument("--sdk-root", default=os.environ.get("TIANJI_SDK_ROOT", ""))
    parser.add_argument(
        "--profile",
        help="Installation YAML; defaults to the packaged CCS-680 calibration",
    )
    parser.add_argument("--confirmed-estop", action="store_true")
    parser.add_argument("--confirmed-joint-mapping", action="store_true")
    parser.add_argument("--confirmed-robot-model", default="")
    args = parser.parse_args()
    device = TianjiDevice(
        args.sdk_root,
        args.profile,
        args.hold,
        args.confirmed_estop,
        args.confirmed_joint_mapping,
        args.confirmed_robot_model,
    )
    if not args.probe and not args.hold:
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
    if not args.sdk_root:
        parser.error("Set --sdk-root or TIANJI_SDK_ROOT")
    if args.probe:
        profile = load_profile(args.profile)
        with DeviceClaim(f"tianji:{profile['robot_ip']}", "Tianji probe"):
            require_sdk_port()
            arm = NativeArm(str(Path(args.sdk_root) / "arm_sdk"), profile)
            try:
                arm.open()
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
        device.connect()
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
        device.disconnect()


if __name__ == "__main__":
    main()

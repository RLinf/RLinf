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

"""Request one operator-confirmed Go2 posture and report SDK state."""

import argparse
import json
import signal
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from rlinf.utils.logging import get_logger
from toolkits.realworld_check.check_go2_sport import competing_processes

POSTURES = {
    "stand_up": "StandUp",
    "stand_down": "StandDown",
    "balance_stand": "BalanceStand",
    "damp": "Damp",
    "recovery_stand": "RecoveryStand",
}
logger = get_logger()


def run_check(
    interface: str, posture: str, observe_seconds: float = 3.0
) -> dict[str, Any]:
    """Request a posture once after the caller obtains operator confirmation.

    Args:
        interface: Network interface attached to the Go2.
        posture: A key in POSTURES.
        observe_seconds: Seconds of state reception to check after acknowledgment.
    """
    if posture not in POSTURES:
        raise ValueError(f"Unknown Go2 posture {posture!r}.")
    if not 0 < observe_seconds <= 10:
        raise ValueError("observe_seconds must be positive and at most 10.")

    from rlinf.robotics.parts.mobility.unitree_go2 import Go2Base

    base = Go2Base(interface, enable_motion=True)
    report = {
        "interface": interface,
        "posture": posture,
        "sdk_method": POSTURES[posture],
        "sdk_acknowledged": False,
        "operator_confirmed_posture": None,
        "state_samples": 0,
        "errors": [],
    }
    try:
        base.connect()
        report["state_before"] = {
            key: value.tolist() for key, value in base.get_observation().items()
        }
        report["requested_at"] = time.monotonic()
        base.set_posture(posture)
        report["sdk_acknowledged"] = True
        report["acknowledged_at"] = time.monotonic()
        deadline = time.monotonic() + observe_seconds
        while time.monotonic() < deadline:
            state = base.get_observation()
            report["state_after"] = {
                key: value.tolist() for key, value in state.items()
            }
            report["state_samples"] += 1
            time.sleep(min(0.1, max(0, deadline - time.monotonic())))
    except (Exception, KeyboardInterrupt) as exc:
        report["errors"].append(repr(exc))
    finally:
        try:
            base.disconnect()
            report["close_completed"] = True
        except (Exception, KeyboardInterrupt) as exc:
            report["errors"].append("close: " + repr(exc))
    return report


def main() -> None:
    """Preview a request or confirm it before opening SDK channels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--posture", choices=POSTURES, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logger.info(
        "Posture plan: %s",
        json.dumps(
            {
                "interface": args.interface,
                "posture": args.posture,
                "sdk_method": POSTURES[args.posture],
                "hardware_access": False,
            }
        ),
    )
    if args.dry_run:
        return
    conflicts = competing_processes()
    if conflicts:
        raise RuntimeError(f"Other local Go2 Python processes found: {conflicts}")
    try:
        if (
            input(
                "Robot stable, area clear, tested remote stop ready: type GO: "
            ).strip()
            != "GO"
        ):
            return
    except (EOFError, KeyboardInterrupt):
        return
    output = args.output or Path("outputs/go2_posture") / (
        args.posture + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    def interrupted(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt("SIGTERM received")

    with output.open("x") as stream:
        old_handler = signal.signal(signal.SIGTERM, interrupted)
        try:
            report = run_check(args.interface, args.posture)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        finally:
            signal.signal(signal.SIGTERM, old_handler)
    logger.info("Report: %s; confirm the robot's posture on site", output)
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

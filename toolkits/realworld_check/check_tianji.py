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

"""Inspect a Tianji CCS-680 station, manage its native SDK, or publish PICO input."""

from __future__ import annotations

import argparse
import ctypes
import filecmp
import gzip
import hashlib
import io
import json
import logging
import math
import os
import shutil
import signal
import tarfile
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from types import FrameType
from typing import Any

FILES = (
    "arm_sdk/CommonConfig/config/ccs_680.MvKDCfg",
    "arm_sdk/LICENSE",
    "arm_sdk/SDK_PYTHON/fx_kine.py",
    "arm_sdk/SDK_PYTHON/fx_robot.py",
    "arm_sdk/SDK_PYTHON/libKine.so",
    "arm_sdk/SDK_PYTHON/libMarvinSDK.so",
    "arm_sdk/kinematicsSDK/FXBatch.cpp",
    "arm_sdk/kinematicsSDK/FXBatch.h",
    "arm_sdk/kinematicsSDK/README_batch.md",
    "arm_sdk/robot.ini",
    "das_sdk/LICENSE",
    "das_sdk/requirements.txt",
    "das_sdk/scripts/__init__.py",
    "das_sdk/scripts/camera.py",
    "das_sdk/scripts/camera_cmd.py",
    "das_sdk/scripts/das_protocol.py",
    "das_sdk/scripts/databus.py",
    "das_sdk/scripts/pack.py",
    "das_sdk/scripts/system.py",
)


def pack(root: Path, archive: Path) -> None:
    """Pack the station SDK in the existing CCS-680 archive format."""
    blobs = {name: (root / name).read_bytes() for name in FILES}
    blobs["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(content).hexdigest()}  {name}\n"
        for name, content in blobs.items()
    ).encode()
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=archive.parent) as output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as gz:
            with tarfile.open(mode="w|", fileobj=gz) as tar:
                for name, content in blobs.items():
                    entry = tarfile.TarInfo(name)
                    entry.size = len(content)
                    entry.mode = 0o600
                    tar.addfile(entry, io.BytesIO(content))
        output.flush()
        try:
            os.link(output.name, archive)
        except FileExistsError:
            if not filecmp.cmp(output.name, archive, shallow=False):
                raise
    print(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive}")


def install(root: Path, archive: Path) -> None:
    """Install the packaged files together without overwriting another SDK."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp) / "sdk"
        with tarfile.open(archive, "r:gz") as tar:
            for name in (*FILES, "SHA256SUMS"):
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(name) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
        if root.exists():
            if not all(
                filecmp.cmp(stage / name, root / name, shallow=False) for name in FILES
            ):
                raise FileExistsError(f"A different SDK exists at {root}")
        else:
            stage.rename(root)
    print(f"TIANJI_SDK_ROOT={root}")


_LOG = logging.getLogger(__name__)
_SDK_PATH = Path("/opt/apps/roboticsservice/SDK/x64/libPXREARobotSDK.so")
_DEVICE_STATE_JSON = 1 << 25
_BUTTON_STATES = {0: False, 1: True}
_CALLBACK = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
)


class _DeviceState(ctypes.Structure):
    """PXREADevStateJson from PC Service 1.0's PXREARobotSDK.h."""

    _fields_ = [("dev_id", ctypes.c_char * 32), ("state_json", ctypes.c_char * 16352)]


def _pose(controller: Mapping[str, Any]) -> list[float]:
    values = [float(field) for field in controller["pose"].split(",")]
    if (
        len(values) != 7
        or not all(map(math.isfinite, values))
        or abs(math.sqrt(sum(x * x for x in values[3:])) - 1.0) > 1e-3
    ):
        raise ValueError("Expected finite OpenXR XYZ and a normalized XYZW quaternion")
    return values


def _analog(value: object, lower: float) -> float:
    number = float(value)
    if not lower <= number <= 1.0:
        raise ValueError("PICO analog input is outside its range")
    return number


def decode_frame(payload: bytes) -> dict[str, Any]:
    """Convert one complete PC Service envelope without changing OpenXR coordinates."""
    state = json.loads(json.loads(payload)["value"])
    packet = {
        "timestamp_ns": int(str(state["timeStampNs"])),
        "headset_pose": _pose(state["Head"]),
        "buttons": {},
    }
    for side, first, second in (("left", "X", "Y"), ("right", "A", "B")):
        controller = state["Controller"][side]
        pose = _pose(controller)
        packet[f"{side}_controller"] = {
            "position": pose[:3],
            "orientation": pose[3:],
            "grip": _analog(controller["grip"], 0),
            "trigger": _analog(controller["trigger"], 0),
            "axis": [
                _analog(controller.get("axisX", 0), -1),
                _analog(controller["axisY"], -1),
            ],
        }
        packet["buttons"][first] = _BUTTON_STATES[controller["primaryButton"]]
        packet["buttons"][second] = _BUTTON_STATES[controller["secondaryButton"]]
    return packet


def load_pico_sdk(path: Path) -> ctypes.CDLL:
    sdk = ctypes.CDLL(str(path.expanduser().resolve()))
    sdk.PXREAInit.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_uint]
    sdk.PXREAInit.restype = ctypes.c_int
    sdk.PXREADeinit.argtypes = []
    sdk.PXREADeinit.restype = ctypes.c_int
    return sdk


def publish(sdk: ctypes.CDLL, address: str, device_id: str | None = None) -> None:
    """Copy state from the native callback; only the publisher thread uses ZeroMQ."""
    import zmq

    changed = threading.Condition()
    latest: tuple[bytes, bytes, float] | None = None
    source = device_id.encode() if device_id else None

    @_CALLBACK
    def receive(_context: int, kind: int, _status: int, ptr: int) -> None:
        nonlocal latest
        if kind != _DEVICE_STATE_JSON or not ptr:
            return
        state = ctypes.cast(ptr, ctypes.POINTER(_DeviceState)).contents
        with changed:
            if source is None or state.dev_id == source:
                latest = (state.dev_id, state.state_json, time.monotonic())
                changed.notify()

    with zmq.Context() as context, context.socket(zmq.PUB) as outgoing:
        outgoing.setsockopt(zmq.LINGER, 0)
        outgoing.setsockopt(zmq.SNDHWM, 2)
        outgoing.bind(address)
        if sdk.PXREAInit(None, receive, _DEVICE_STATE_JSON) != 0:
            raise RuntimeError("XRoboToolkit initialization failed; check PC Service")
        try:
            _LOG.info(
                "Listening for headset callbacks; publishing OpenXR frames at %s",
                address,
            )
            last_ts = 0
            while True:
                with changed:
                    if not changed.wait_for(lambda: latest is not None, timeout=0.25):
                        continue
                    headset, payload, arrived = latest
                    latest = None
                if time.monotonic() - arrived > 0.2:
                    continue
                try:
                    frame = decode_frame(payload)
                except (
                    KeyError,
                    TypeError,
                    AttributeError,
                    ValueError,
                    OverflowError,
                ):
                    continue
                if frame["timestamp_ns"] <= last_ts or (
                    source is not None and headset != source
                ):
                    continue
                if source is None:
                    with changed:
                        source = headset
                last_ts = frame["timestamp_ns"]
                outgoing.send_json(frame)
        finally:
            sdk.PXREADeinit()


def check_station(args: argparse.Namespace) -> None:
    """Inspect the profile or run the selected arm check."""
    from rlinf.robotics.parts.claims import DeviceClaim
    from rlinf.robotics.parts.tianji.arm import NativeArm
    from rlinf.robotics.parts.tianji.device import (
        TianjiDevice,
        load_profile,
        require_sdk_port,
    )

    if args.probe:
        profile = load_profile(args.profile)
        with DeviceClaim(f"tianji:{profile['robot_ip']}", "Tianji probe"):
            require_sdk_port()
            arm = NativeArm(str(Path(args.sdk_root) / "arm_sdk"), profile)
            try:
                arm.open()
                frame = arm.read()
                print(json.dumps(frame, default=lambda value: value.tolist(), indent=2))
            finally:
                arm.close()
        return

    device = TianjiDevice(
        args.sdk_root,
        args.profile,
        args.hold,
        args.confirmed_estop,
        args.confirmed_joint_mapping,
        args.confirmed_robot_model,
    )
    if not args.hold:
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
        "--sdk",
        choices=("pack", "install"),
        help="Manage the CCS-680 native SDK",
    )
    mode.add_argument(
        "--pico",
        choices=("publish",),
        help="Stream XRoboToolkit PICO input",
    )
    parser.add_argument("--archive", type=Path, help="SDK archive for pack or install")
    parser.add_argument("--sdk-root", default=os.environ.get("TIANJI_SDK_ROOT", ""))
    parser.add_argument(
        "--profile",
        help="Installation YAML; defaults to the packaged CCS-680 calibration",
    )
    parser.add_argument("--confirmed-estop", action="store_true")
    parser.add_argument("--confirmed-joint-mapping", action="store_true")
    parser.add_argument("--confirmed-robot-model", default="")
    parser.add_argument(
        "--sdk-lib", type=Path, default=_SDK_PATH, help="XRoboToolkit SDK library"
    )
    parser.add_argument("--bind", default="tcp://127.0.0.1:5557")
    parser.add_argument(
        "--device-id", help="Select one headset when several share the PC service"
    )
    args = parser.parse_args()

    if args.pico:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        sdk = load_pico_sdk(args.sdk_lib)
        try:
            publish(sdk, args.bind, args.device_id)
        except KeyboardInterrupt:
            pass
        return

    if (args.sdk or args.probe or args.hold) and not args.sdk_root:
        parser.error("Set --sdk-root or TIANJI_SDK_ROOT")
    if args.sdk:
        if args.archive is None:
            parser.error("--sdk requires --archive")
        root = Path(args.sdk_root).expanduser().resolve()
        archive = args.archive.expanduser().resolve()
        if args.sdk == "pack":
            pack(root, archive)
        else:
            install(root, archive)
        return

    check_station(args)


if __name__ == "__main__":
    main()

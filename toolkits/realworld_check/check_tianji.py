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
import gzip
import hashlib
import importlib.util
import inspect
import io
import json
import logging
import math
import os
import platform
import signal
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from types import FrameType, ModuleType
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
# SHA-256 of the sorted per-file SHA256SUMS, including the vendor bindings.
MANIFEST_SHA256 = "69f91144ae0b33e3d725ec1dda24447a7bca264ce76ac115b1983c9b34d8eff4"
BATCH_SYMBOLS = (
    "FX_Robot_Kine_Batch_ApiVersion",
    "FX_Robot_Kine_Batch_Layout",
    "FX_Robot_Kine_IK_NSP_List",
    "FX_Robot_Kine_FK_World_List",
    "FX_Robot_Kine_FK_World_Joints_List",
)


def manifest(blobs: dict[str, bytes]) -> bytes:
    """Identify the exact matched binary, binding, config and source set."""
    data = "".join(
        f"{hashlib.sha256(blobs[name]).hexdigest()}  {name}\n" for name in FILES
    ).encode()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Runtime checksum mismatch for the pinned CCS-680 kit")
    return data


def payload(root: Path) -> dict[str, bytes]:
    return {name: (root / name).read_bytes() for name in FILES}


def load_module(name: str, source: Path) -> ModuleType:
    """Import the selected file, including relative imports of the DAS package."""
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_sdk(root: Path) -> None:
    """Verify hashes, host architecture, vendor Python imports and native ABIs."""
    data = manifest(payload(root))
    listfile = root / "SHA256SUMS"
    if listfile.exists() and listfile.read_bytes() != data:
        raise ValueError("Installed SHA256SUMS differs from the expected manifest")
    if (sys.platform, platform.machine()) != ("linux", "x86_64"):
        raise RuntimeError("The supplied native runtime requires Linux x86_64")
    bindings = root / "arm_sdk/SDK_PYTHON"
    ctrl = load_module("_check_tianji_ctrl", bindings / "fx_robot.py")
    kine = load_module("_check_tianji_kine", bindings / "fx_kine.py")
    das = load_module("_check_tianji_das", root / "das_sdk/scripts/__init__.py")
    params = inspect.signature(das.FingerSystem).parameters
    for name in (
        "install_signal_handlers",
        "initial_distance_m",
        "capture_frames_callback",
    ):
        if name not in params:
            raise RuntimeError(f"DAS FingerSystem lacks {name}")
    if "initial_distance_m" not in inspect.signature(das.DataBus).parameters:
        raise RuntimeError("DAS DataBus lacks explicit startup distance")
    # Only local SDK version/type introspection. No connection, serial or camera.
    ctrl_dll = ctypes.CDLL(str(bindings / "libMarvinSDK.so"))
    for symbol in ("OnLinkTo", "OnRelease", "OnGetBuf", "OnSetSend"):
        getattr(ctrl_dll, symbol)
    ctrl_dll.CheckSDKTypeCompat.argtypes = [ctypes.POINTER(ctypes.c_int)]
    order = ctypes.c_int()
    if ctrl_dll.CheckSDKTypeCompat(ctypes.byref(order)) < 0 or order.value != 0:
        raise RuntimeError("Unsupported controller SDK type layout or endianness")
    if not hasattr(ctrl, "Marvin_Robot") or ctypes.sizeof(ctrl.DCSS) == 0:
        raise RuntimeError("Invalid Python arm control binding")
    kin = ctypes.CDLL(str(bindings / "libKine.so"))
    for symbol in BATCH_SYMBOLS:
        getattr(kin, symbol)
    kin.FX_Robot_Kine_Batch_ApiVersion.restype = ctypes.c_uint32
    kin.FX_Robot_Kine_Batch_ApiVersion.argtypes = []
    if kin.FX_Robot_Kine_Batch_ApiVersion() != 2:
        raise RuntimeError("Expected FXBatch ABI version 2")
    params_type = kine.FX_InvKineSolvePara
    fields = [getattr(params_type, field[0]).offset for field in params_type._fields_]
    offsets = (ctypes.c_size_t * len(fields))()
    layout = kin.FX_Robot_Kine_Batch_Layout
    layout.restype = ctypes.c_size_t
    layout.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
    if (
        layout(offsets, len(fields)) != ctypes.sizeof(params_type)
        or list(offsets) != fields
    ):
        raise RuntimeError("libKine layout differs from the Python binding")
    ctrl_dll.OnGetSDKVersion.restype = ctypes.c_long
    print(
        f"SDK {ctrl_dll.OnGetSDKVersion()}, FXBatch v2, DAS bindings and {len(FILES)} SHA-256 checks passed"
    )


def pack(root: Path, archive: Path) -> None:
    """Create a reproducible archive from the matched vendor runtime."""
    check_sdk(root)
    blobs = payload(root)
    blobs["SHA256SUMS"] = manifest(blobs)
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
            if Path(output.name).read_bytes() != archive.read_bytes():
                raise FileExistsError(
                    f"A different archive exists at {archive}"
                ) from None
    print(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive}")


def install(root: Path, archive: Path) -> None:
    """Verify into a sibling staging directory, then publish the SDK atomically."""
    root.parent.mkdir(parents=True, exist_ok=True)
    names = {*FILES, "SHA256SUMS"}
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp) / "sdk"
        stage.mkdir(mode=0o700)
        with tarfile.open(archive, "r|gz") as tar:
            for obj in tar:
                if obj.name not in names or not obj.isreg() or obj.size > 8 << 20:
                    raise ValueError(f"Unexpected archive member: {obj.name}")
                names.remove(obj.name)
                path = stage / obj.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(tar.extractfile(obj).read())
        if names:
            raise ValueError(f"Archive is missing: {', '.join(sorted(names))}")
        check_sdk(stage)
        if root.exists():
            check_sdk(root)
        else:
            stage.rename(root)
    print(f"TIANJI_SDK_ROOT={root}")


_LOG = logging.getLogger(__name__)
_SDK_PATH = Path("/opt/apps/roboticsservice/SDK/x64/libPXREARobotSDK.so")
_DEVICE_STATE_JSON = 1 << 25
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


def _button(value: object) -> bool:
    if value not in (False, True):
        raise ValueError("Expected a PICO button boolean")
    return bool(value)


def decode_frame(payload: bytes) -> dict[str, Any]:
    """Convert one complete PC Service envelope without changing OpenXR coordinates."""
    state = json.loads(json.loads(payload)["value"])
    raw_ts = state["timeStampNs"]
    if type(raw_ts) is str and raw_ts.isdecimal():
        raw_ts = int(raw_ts)
    if type(raw_ts) is not int or raw_ts <= 0:
        raise ValueError("Expected a positive OpenXR timestamp")
    packet = {
        "timestamp_ns": raw_ts,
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
        packet["buttons"][first] = _button(controller["primaryButton"])
        packet["buttons"][second] = _button(controller["secondaryButton"])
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
            last_ts, warned_at = 0, float("-inf")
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
                ) as exc:
                    if time.monotonic() - warned_at >= 2.0:
                        _LOG.warning("Dropped invalid PICO frame: %s", exc)
                        warned_at = time.monotonic()
                    continue
                if source is None:
                    with changed:
                        source = headset
                if headset != source or frame["timestamp_ns"] <= last_ts:
                    continue
                if last_ts == 0:
                    _LOG.info("Receiving both controllers from headset %r", source)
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
        choices=("check", "pack", "install"),
        help="Manage the CCS-680 native SDK",
    )
    mode.add_argument(
        "--pico",
        choices=("check", "publish"),
        help="Check or stream XRoboToolkit PICO input",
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
        if args.pico == "check":
            _LOG.info("XRoboToolkit callback API available from %s", args.sdk_lib)
        else:
            try:
                publish(sdk, args.bind, args.device_id)
            except KeyboardInterrupt:
                pass
        return

    if (args.sdk or args.probe or args.hold) and not args.sdk_root:
        parser.error("Set --sdk-root or TIANJI_SDK_ROOT")
    if args.sdk:
        sys.dont_write_bytecode = True
        root = Path(args.sdk_root).expanduser().resolve()
        if args.sdk == "check":
            check_sdk(root)
        else:
            if args.archive is None:
                parser.error("pack and install require --archive")
            archive = args.archive.expanduser().resolve()
            if args.sdk == "pack":
                pack(root, archive)
            else:
                install(root, archive)
        return

    check_station(args)


if __name__ == "__main__":
    main()

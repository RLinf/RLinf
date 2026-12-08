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

"""Publish PICO OpenXR feedback from XRoboToolkit PC Service for RLinf teleop."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import math
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import zmq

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


def load_sdk(path: Path) -> ctypes.CDLL:
    sdk = ctypes.CDLL(str(path.expanduser().resolve()))
    sdk.PXREAInit.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_uint]
    sdk.PXREAInit.restype = ctypes.c_int
    sdk.PXREADeinit.argtypes = []
    sdk.PXREADeinit.restype = ctypes.c_int
    return sdk


def publish(sdk: ctypes.CDLL, address: str, device_id: str | None = None) -> None:
    """Copy state from the native callback; only the publisher thread uses ZeroMQ."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-lib", type=Path, default=_SDK_PATH)
    parser.add_argument("--bind", default="tcp://127.0.0.1:5557")
    parser.add_argument(
        "--device-id", help="Select one headset when several share the PC service"
    )
    parser.add_argument(
        "--check-sdk", action="store_true", help="Check SDK symbols without connecting"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sdk = load_sdk(args.sdk_lib)
    if args.check_sdk:
        _LOG.info("XRoboToolkit callback API available from %s", args.sdk_lib)
        return
    try:
        publish(sdk, args.bind, args.device_id)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

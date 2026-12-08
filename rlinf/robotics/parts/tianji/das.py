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

"""Two DAS finger drivers with encoder and wrist-camera feedback in SI units."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import struct
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import cv2

SIDES = ("left", "right")
GRIPPER_MIN_M = 0.0  # DataBus rejects every negative setpoint.
GRIPPER_MAX_M = 0.150


def load_databus(sdk_root: str | Path) -> type:
    """Load the matched DAS package without adding its generic scripts to sys.path."""
    root = Path(sdk_root).expanduser().resolve()
    name = "_tianji_das_" + hashlib.sha256(str(root).encode()).hexdigest()
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, root / "scripts/__init__.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load DAS SDK from {root}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            for key in tuple(sys.modules):
                if key == name or key.startswith(name + "."):
                    sys.modules.pop(key, None)
            raise
    return sys.modules[name].DataBus


class NativeFingers:
    """Own one DAS camera and serial driver per arm.

    Calling open() starts the actual drivers. Each driver uses the configured
    startup_distance_m on its first encoder poll; construct without opening for
    offline configuration work. All feedback timestamps are Unix seconds.
    """

    def __init__(self, sdk_root: str, profile: dict) -> None:
        self._sdk_root = sdk_root
        self._config = [dict(profile["fingers"][side]) for side in SIDES]
        self._ready_s = float(profile.get("ready_timeout", 10.0))
        self._stale_s = float(profile.get("das_stale_timeout", 0.5))
        if not all(np.isfinite(x) and x > 0 for x in (self._ready_s, self._stale_s)):
            raise ValueError("DAS ready and stale timeouts must be positive and finite")
        paths = []
        for cfg in self._config:
            low, high = float(cfg["closed_distance_m"]), float(cfg["open_distance_m"])
            initial = float(cfg["startup_distance_m"])
            if not (0 <= low < high <= 0.2 and low <= initial <= high):
                raise ValueError("Invalid DAS calibrated range or startup distance")
            if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", cfg["camera_resolution"]):
                raise ValueError("DAS camera resolution must be WIDTHxHEIGHT")
            if type(cfg["camera_fps"]) is not int or cfg["camera_fps"] < 1:
                raise ValueError("DAS camera_fps must be a positive integer")
            for key in ("serial_port", "camera_device"):
                path = Path(cfg[key])
                if not path.is_absolute():
                    raise ValueError(f"Expected an absolute DAS {key}, got {path}")
                paths.append(path.resolve())
        if len(set(paths)) != len(paths):
            raise ValueError(
                "DAS needs a distinct serial port and camera for each finger"
            )
        self._lifecycle = threading.RLock()
        self._targets = np.array(
            [cfg["startup_distance_m"] for cfg in self._config], dtype=float
        )
        self._grips = np.full(2, np.nan)
        self._images = [None, None]
        self._encoder_times = np.zeros(2)
        self._image_times = np.zeros(2)
        self._error = None
        self._ready = False
        self._active = False
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._threads = []
        self._writer = None
        self._buses = []

    def _fail(self, error: BaseException) -> None:
        with self._condition:
            if self._error is None:
                self._error = error
            self._condition.notify_all()

    def _encoder(self, index: int, raw: bytes | bytearray | memoryview | float) -> None:
        try:
            if isinstance(raw, (bytes, bytearray, memoryview)):
                value = struct.unpack(">f", raw)[0]
            else:
                value = float(raw)
            with self._condition:
                if abs(value + 66.66) < 0.001 and not self._ready:
                    return  # Startup calibration sentinel is not a measurement.
                if not np.isfinite(value) or not 0 <= value <= 0.2:
                    raise ValueError(f"Invalid {SIDES[index]} DAS encoder: {value:g} m")
                self._grips[index] = value
                self._encoder_times[index] = time.time()
                self._condition.notify_all()
        except Exception as exc:
            self._fail(exc)

    def _image(self, index: int, frame: np.ndarray, timestamp_ns: int) -> None:
        try:
            bgr = np.asarray(frame)
            if (
                bgr.ndim != 3
                or bgr.shape[2] < 3
                or not bgr.size
                or bgr.dtype != np.uint8
            ):
                raise ValueError(f"Invalid {SIDES[index]} DAS camera frame")
            timestamp = int(timestamp_ns) / 1e9
            if not 0 < timestamp <= time.time():
                raise ValueError(f"Invalid {SIDES[index]} DAS capture timestamp")
            rgb = np.ascontiguousarray(bgr[:, :, 2::-1])
            with self._condition:
                if timestamp > self._image_times[index]:
                    self._image_times[index] = timestamp
                    self._images[index] = rgb
                self._condition.notify_all()
        except Exception as exc:
            self._fail(exc)

    def _start_camera(self, index: int, cfg: dict) -> None:
        import cv2

        cap = cv2.VideoCapture(cfg["camera_device"], cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                raise OSError(f"Cannot open DAS camera {cfg['camera_device']}")
            width, height = map(int, cfg["camera_resolution"].split("x"))
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, cfg["camera_fps"])
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            thread = threading.Thread(
                target=self._capture, args=(index, cap), daemon=True
            )
            thread.start()
            self._threads.append(thread)
        except BaseException:
            cap.release()
            raise

    def _capture(self, index: int, cap: cv2.VideoCapture) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                captured_ns = time.time_ns()
                if ok:
                    self._image(index, frame, captured_ns)
                else:
                    self._stop.wait(0.01)
        except Exception as exc:
            if not self._stop.is_set():
                self._fail(exc)
        finally:
            cap.release()

    def _stale(self) -> list[str]:
        now = time.time()
        stale = []
        for name, timestamps in (
            ("encoder", self._encoder_times),
            ("camera", self._image_times),
        ):
            for side, ts in zip(SIDES, timestamps):
                if not 0 <= now - ts <= self._stale_s:
                    stale.append(f"{side} {name}")
        return stale

    def _health(self) -> None:
        if self._error is not None:
            raise RuntimeError("DAS driver failed") from self._error
        if self._stop.is_set():
            raise RuntimeError("DAS is closed")

    def open(self) -> None:
        """Start the two fingers at startup_distance_m and wait for fresh feedback."""
        with self._lifecycle:
            self._open()

    def _open(self) -> None:
        with self._condition:
            self._health()
            if self._active:
                raise RuntimeError("DAS is already open or opening")
            self._active = True
        try:
            bus_type = load_databus(self._sdk_root)
            for index, cfg in enumerate(self._config):
                self._start_camera(index, cfg)
            for index, cfg in enumerate(self._config):
                bus = bus_type(
                    tty_port=cfg["serial_port"],
                    baudrate=921600,
                    encoder_freq=30,
                    encoder_callback=lambda raw, side=index: self._encoder(side, raw),
                    initial_distance_m=cfg["startup_distance_m"],
                )
                self._buses.append(bus)
            deadline = time.monotonic() + self._ready_s
            with self._condition:
                while True:
                    self._health()
                    stale = self._stale()
                    if not stale:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"No fresh DAS feedback for {', '.join(stale)}"
                        )
                    self._condition.wait(remaining)
                self._ready = True
            self._writer = threading.Thread(target=self._hold_targets, daemon=True)
            self._writer.start()
        except BaseException:
            self.close()
            raise

    def _hold_targets(self) -> None:
        try:
            while not self._stop.wait(0.02):
                with self._condition:
                    self._health()
                    stale = self._stale()
                    if stale:
                        raise TimeoutError(f"Stale DAS feedback for {', '.join(stale)}")
                    targets = self._targets.copy()
                for bus, target in zip(self._buses, targets):
                    bus.set_target_distance(float(target))
        except Exception as exc:
            if not self._stop.is_set():
                self._fail(exc)

    def _check_ready(self) -> None:
        self._health()
        if not self._ready:
            raise RuntimeError("DAS is not open")
        stale = self._stale()
        if stale:
            raise TimeoutError(f"Stale DAS feedback for {', '.join(stale)}")

    def read(self) -> dict:
        """Return measured aperture, accepted targets, RGB frames and timestamps."""
        with self._condition:
            self._check_ready()
            return {
                "grips": self._grips.copy(),
                "targets": self._targets.copy(),
                "images": {
                    f"{side}_wrist_view": image.copy()
                    for side, image in zip(SIDES, self._images)
                },
                "image_times": self._image_times.copy(),
            }

    def command(self, grips2: ArrayLike) -> None:
        """Publish one left/right aperture pair in metres to the 50 Hz writers."""
        grips = np.asarray(grips2, dtype=float)
        if grips.shape != (2,) or not np.all(np.isfinite(grips)):
            raise ValueError("DAS expects two finite aperture targets in metres")
        if np.any(grips < GRIPPER_MIN_M - 1e-7) or np.any(grips > GRIPPER_MAX_M + 1e-7):
            raise ValueError(
                f"DAS targets must be in [{GRIPPER_MIN_M}, {GRIPPER_MAX_M}] m"
            )
        with self._condition:
            self._check_ready()
            self._targets[:] = np.clip(grips, GRIPPER_MIN_M, GRIPPER_MAX_M)

    def close(self) -> None:
        """Stop pollers and release both serial ports and cameras."""
        with self._lifecycle:
            if not self._active:
                return
            self._stop.set()
            with self._condition:
                self._ready = False
                self._condition.notify_all()
            deadline = time.monotonic() + self._ready_s
            if self._writer is not None:
                self._writer.join(max(0.0, deadline - time.monotonic()))
            failures = []
            for bus in self._buses:
                try:
                    bus.stop()
                except Exception as exc:
                    failures.append(exc)
            self._buses.clear()
            for thread in self._threads:
                thread.join(max(0.0, deadline - time.monotonic()))
            if failures:
                raise RuntimeError("DAS serial cleanup failed") from failures[0]
            if (self._writer and self._writer.is_alive()) or any(
                thread.is_alive() for thread in self._threads
            ):
                raise TimeoutError("DAS camera or command worker did not stop")

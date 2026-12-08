# Copyright 2025 The RLinf Authors.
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

import errno
import os
import threading
import time
from collections import deque
from typing import Any

from rlinf.utils.logging import get_logger

_logger = get_logger()


class KeyboardListener:
    """Headless keyboard listener backed by Linux evdev input devices."""

    REQUIRED_KEY_NAMES = ("KEY_A", "KEY_B", "KEY_C", "KEY_Q")

    def __init__(self, device: str | None = None) -> None:
        try:
            from evdev import InputDevice, ecodes, list_devices
        except ImportError as exc:
            raise RuntimeError(
                "KeyboardListener requires the 'evdev' package. "
                "Install the real-world extras with evdev support."
            ) from exc

        self._input_device_cls = InputDevice
        self._ecodes = ecodes
        self._list_devices = list_devices
        self._device_path = device.strip() if isinstance(device, str) else None
        if not self._device_path:
            self._device_path = None

        self.state_lock = threading.Lock()
        self.latest_data = {"key": None}
        # Queue press edges so short taps are not lost between polls.
        self._press_events: deque[tuple[float, str]] = deque()
        self.device = self._open_keyboard_device()

        self.listener = threading.Thread(
            target=self._listen_loop,
            name=f"KeyboardListener:{self.device.path}",
            daemon=True,
        )
        self.listener.start()
        self.last_intervene = 0
        _logger.info(
            "KeyboardListener reading %s (%s). Episode keys are a/b/c on this device.",
            self.device.path,
            getattr(self.device, "name", ""),
        )

    def _configured_path(self) -> tuple[str | None, str]:
        """Return the evdev path and the name of the setting that supplied it.

        ``keyboard_device`` wins when it is set. ``RLINF_KEYBOARD_DEVICE`` is
        read only for an unset config path, and this process never writes it.
        """
        if self._device_path:
            return self._device_path, "keyboard_device"
        return os.environ.get("RLINF_KEYBOARD_DEVICE"), "RLINF_KEYBOARD_DEVICE"

    def _open_keyboard_device(self) -> Any:
        override_path, source = self._configured_path()
        if override_path:
            device = self._open_device(override_path, source=source)
            if not self._is_keyboard_device(device):
                device.close()
                raise RuntimeError(
                    f"KeyboardListener device set by {source}='{override_path}' does "
                    "not look like a keyboard device. Point it to the correct "
                    "/dev/input/eventX path."
                )
            return device

        permission_denied_paths: list[str] = []
        keyboards: list = []  # (path, device) for every device that has KEY_A/B/C/Q
        for device_path in sorted(self._list_devices()):
            try:
                device = self._open_device(device_path)
            except PermissionError:
                permission_denied_paths.append(device_path)
                continue

            if self._is_keyboard_device(device):
                keyboards.append((device_path, device))
            else:
                device.close()

        if len(keyboards) == 1:
            return keyboards[0][1]
        if len(keyboards) > 1:
            for _, dev in keyboards:
                dev.close()
            listing = "\n".join(
                f"  {path}  name={dev.name!r}" for path, dev in keyboards
            )
            raise RuntimeError(
                "Multiple keyboard-capable devices on /dev/input/event*; "
                "set RLINF_KEYBOARD_DEVICE to the intended one (prefer a "
                "/dev/input/by-id/... path so it survives reboots).\n"
                f"Candidates:\n{listing}"
            )

        if permission_denied_paths:
            denied = ", ".join(permission_denied_paths)
            raise RuntimeError(
                "KeyboardListener could not open any readable keyboard device under "
                f"/dev/input/event*. Permission denied for: {denied}. Grant the runtime "
                "user read access via the input group or udev rules, or set "
                "RLINF_KEYBOARD_DEVICE to a readable keyboard event device."
            )

        raise RuntimeError(
            "KeyboardListener could not find a readable keyboard device under "
            "/dev/input/event*. Ensure a physical keyboard is connected, the runtime "
            "user has access to input devices, or set RLINF_KEYBOARD_DEVICE to the "
            "correct /dev/input/eventX path."
        )

    def _open_device(self, device_path: str, source: str | None = None) -> Any:
        try:
            return self._input_device_cls(device_path)
        except FileNotFoundError as exc:
            if source:
                raise RuntimeError(
                    f"KeyboardListener path set by {source}='{device_path}' does not "
                    "exist."
                ) from exc
            raise
        except PermissionError as exc:
            if source:
                raise RuntimeError(
                    f"KeyboardListener cannot read the device set by {source}="
                    f"'{device_path}'. Grant the runtime user read access via the "
                    "input group or udev rules."
                ) from exc
            raise
        except OSError as exc:
            if source:
                raise RuntimeError(
                    f"KeyboardListener failed to open the device set by {source}="
                    f"'{device_path}': {exc}"
                ) from exc
            raise RuntimeError(
                f"KeyboardListener failed to open input device '{device_path}': {exc}"
            ) from exc

    def _is_keyboard_device(self, device: Any) -> bool:
        required_codes = {
            getattr(self._ecodes, key_name) for key_name in self.REQUIRED_KEY_NAMES
        }
        capabilities = device.capabilities(verbose=False)
        supported_key_codes = set(capabilities.get(self._ecodes.EV_KEY, []))
        return required_codes.issubset(supported_key_codes)

    def _listen_loop(self) -> None:
        # Retain the path so the listener can recover after USB disconnects.
        device_path = self.device.path
        while True:
            try:
                for event in self.device.read_loop():
                    try:
                        self._handle_event(event)
                    except Exception:
                        _logger.exception(
                            "Keyboard device %s dropped one event; listener stays up.",
                            device_path,
                        )
            except OSError as exc:
                if exc.errno != errno.ENODEV:
                    _logger.error(
                        "Keyboard device %s read failed (errno=%s): %s",
                        device_path,
                        exc.errno,
                        exc,
                    )
                    raise
                _logger.warning(
                    "Keyboard device %s disconnected (errno=ENODEV); "
                    "reopening until it returns.",
                    device_path,
                )
                with self.state_lock:
                    self.latest_data["key"] = None
                try:
                    self.device.close()
                except Exception:
                    pass
                # Keep retrying until the device returns or the process exits.
                while True:
                    time.sleep(0.5)
                    try:
                        self.device = self._input_device_cls(device_path)
                        break
                    except (FileNotFoundError, OSError):
                        continue
                _logger.info("Keyboard device %s reopened.", device_path)

    def _handle_event(self, event: Any) -> None:
        if event.type != self._ecodes.EV_KEY:
            return

        key = self._event_to_key(event.code)
        if key is None:
            return

        if event.value == 1:
            # Enqueue the initial press only, not key-repeat events.
            with self.state_lock:
                self.latest_data["key"] = key
                self._press_events.append((event.timestamp(), key))
        elif event.value == 2:
            with self.state_lock:
                self.latest_data["key"] = key
        elif event.value == 0:
            with self.state_lock:
                if self.latest_data["key"] == key:
                    self.latest_data["key"] = None

    def _event_to_key(self, key_code: int) -> str | None:
        key_name = self._ecodes.bytype[self._ecodes.EV_KEY].get(key_code)
        if isinstance(key_name, list):
            key_name = key_name[0]
        if not isinstance(key_name, str):
            return None

        if key_name.startswith("KEY_"):
            normalized_key = key_name.removeprefix("KEY_").lower()
            if len(normalized_key) == 1:
                return normalized_key
            return f"Key.{normalized_key}"
        return key_name.lower()

    def get_key(self) -> str | None:
        """Return the currently held key, or ``None``.

        Only reflects held state; fast taps may be missed between polls.
        Use :meth:`pop_pressed_keys` when you need lossless press detection.
        """
        with self.state_lock:
            return self.latest_data["key"]

    def pop_pressed_keys(self, *, since: float | None = None) -> list[str]:
        """Return and clear key presses recorded since the previous call.

        Set ``since`` to discard presses that occurred at or before that Unix
        timestamp, even if the reader delivered them late.
        """
        with self.state_lock:
            if not self._press_events:
                return []
            pressed = [
                key
                for timestamp, key in self._press_events
                if since is None or timestamp > since
            ]
            self._press_events.clear()
            return pressed

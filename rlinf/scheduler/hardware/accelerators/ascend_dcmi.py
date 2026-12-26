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

"""Ascend NPU device-level statistics via DCMI, with an ``npu-smi`` fallback.

DCMI is the driver C API shipped as ``libdcmi.so``; there is no official Python
binding, so this module loads it with ``ctypes``. Every entry point degrades to
``None``/``{}`` when the driver, the library, or the query is unavailable, so
callers never need to guard the call.
"""

import ctypes
import ctypes.util
import logging
import math
import os
import re
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Canonical metric keys reported by the vendor hook.
UTILIZATION_KEY = "util"
HBM_USED_KEY = "hbm_used_gib"
HBM_TOTAL_KEY = "hbm_total_gib"

# ``input_type`` value that selects AI Core utilization in DCMI.
_AICORE_UTIL_INPUT_TYPE = 2

_DCMI_LOCK = threading.Lock()
_DCMI_LIB = None
_DCMI_LOADED = False


class _DcmiHbmInfo(ctypes.Structure):
    """Layout of ``struct dcmi_hbm_info`` from ``dcmi_interface_api.h``."""

    _fields_ = [
        ("memory_size", ctypes.c_ulonglong),
        ("freq", ctypes.c_uint),
        ("memory_usage", ctypes.c_ulonglong),
        ("temp", ctypes.c_int),
        ("bandwith_util_rate", ctypes.c_uint),
    ]


# Matches lines such as ``Aicore Usage Rate(%) : 42`` and ``AI Core Usage
# Rate(%) : 42`` across npu-smi versions.
_UTIL_LINE = re.compile(r"(?im)^\s*(?:ai\s*core|aicore)[^:\n]*[:：]\s*(\d+(?:\.\d+)?)")
# ``npu-smi info`` prints each card on two rows: a header row carrying the card
# id and a usage row carrying ``AICore% mem_used/total hbm_used/total``.
_CARD_HEADER_RE = re.compile(r"^\|\s*(\d+)\s+[^\s|]\S*.*\|\s*[^\s|]\S*\s*\|")
_CARD_USAGE_RE = re.compile(
    r"^\|\s*\d+\s*\|\s*[0-9A-Fa-f:.]+\s*\|\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s+"
    r"(\d+)\s*/\s*(\d+)\s*\|"
)


def _reset_cache() -> None:
    """Drop the cached ``libdcmi.so`` handle. Intended for tests."""
    global _DCMI_LIB, _DCMI_LOADED
    with _DCMI_LOCK:
        _DCMI_LIB = None
        _DCMI_LOADED = False


def _candidate_paths() -> list[str]:
    """Return candidate ``libdcmi.so`` locations, most specific first."""
    paths = []
    ascend_home = os.environ.get("ASCEND_HOME_PATH") or os.environ.get(
        "ASCEND_TOOLKIT_HOME"
    )
    if ascend_home:
        paths.append(os.path.join(ascend_home, "driver/lib64/driver/libdcmi.so"))
    paths.extend(
        [
            "/usr/local/Ascend/driver/lib64/driver/libdcmi.so",
            "/usr/local/dcmi/libdcmi.so",
        ]
    )
    found = ctypes.util.find_library("dcmi")
    if found:
        paths.append(found)
    return paths


def _configure_signatures(lib) -> None:
    """Attach ctypes signatures to the functions this module calls."""
    util = getattr(lib, "dcmi_get_device_utilization_rate", None)
    if util is not None:
        util.restype = ctypes.c_int
        util.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint),
        ]
    card_fn = getattr(lib, "dcmi_get_card_id_device_id_from_logic_id", None)
    if card_fn is not None:
        card_fn.restype = ctypes.c_int
        card_fn.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
    hbm_fn = getattr(lib, "dcmi_get_device_hbm_info", None)
    if hbm_fn is not None:
        hbm_fn.restype = ctypes.c_int
        hbm_fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_DcmiHbmInfo),
        ]


def load_dcmi():
    """Load and initialize ``libdcmi.so`` once; return ``None`` on failure."""
    global _DCMI_LIB, _DCMI_LOADED
    if _DCMI_LOADED:
        return _DCMI_LIB
    _DCMI_LOADED = True
    for path in _candidate_paths():
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        try:
            lib.dcmi_init.restype = ctypes.c_int
            lib.dcmi_init.argtypes = []
            lib.dcmi_init()
        except Exception:  # noqa: BLE001 - init is best-effort
            pass
        try:
            _configure_signatures(lib)
        except Exception:  # noqa: BLE001 - symbols differ across driver versions
            pass
        _DCMI_LIB = lib
        return lib
    return None


def _visible_devices_from_env() -> Optional[list[int]]:
    """Parse ``ASCEND_RT_VISIBLE_DEVICES`` into physical device IDs."""
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if not raw:
        return None
    try:
        return [int(v.strip()) for v in raw.split(",") if v.strip()]
    except ValueError:
        return None


def _physical_id(logical_device_id: int, visible_devices: Optional[list[int]]) -> int:
    """Map a process-local logical index to a physical NPU ID."""
    logical = int(logical_device_id)
    if not visible_devices:
        return logical
    if 0 <= logical < len(visible_devices):
        return int(visible_devices[logical])
    if len(visible_devices) == 1:
        return int(visible_devices[0])
    return logical


def _resolve_card_device(
    lib, logical_device_id: int, visible_devices: Optional[list[int]]
) -> tuple[int, int]:
    """Return the ``(card_id, device_id)`` pair DCMI queries expect."""
    physical = _physical_id(logical_device_id, visible_devices)
    card_fn = getattr(lib, "dcmi_get_card_id_device_id_from_logic_id", None)
    if card_fn is not None:
        card = ctypes.c_int(0)
        dev = ctypes.c_int(0)
        try:
            ret = card_fn(physical, ctypes.byref(card), ctypes.byref(dev))
            if ret == 0:
                return card.value, dev.value
        except Exception:  # noqa: BLE001 - fall back to the identity mapping
            pass
    return physical, 0


def read_utilization(
    logical_device_id: int,
    *,
    lib=None,
    visible_devices: Optional[list[int]] = None,
) -> Optional[float]:
    """Return AI Core utilization percent for one device via DCMI.

    ``lib`` may be a pre-resolved ``libdcmi.so`` handle; ``None`` loads it.
    Returns ``None`` when DCMI is unavailable or the query fails.
    """
    lib = load_dcmi() if lib is None else lib
    if lib is None:
        return None
    fn = getattr(lib, "dcmi_get_device_utilization_rate", None)
    if fn is None:
        return None
    try:
        rate = ctypes.c_uint(0)
        with _DCMI_LOCK:
            card, dev = _resolve_card_device(lib, logical_device_id, visible_devices)
            ret = fn(card, dev, _AICORE_UTIL_INPUT_TYPE, ctypes.byref(rate))
        if ret != 0:
            return None
        value = float(rate.value)
    except Exception:  # noqa: BLE001 - a failed query is reported as None
        return None
    if not math.isfinite(value) or not 0.0 <= value <= 100.0:
        return None
    return value


def read_hbm_info(
    logical_device_id: int,
    *,
    lib=None,
    visible_devices: Optional[list[int]] = None,
) -> dict[str, float]:
    """Return HBM usage and capacity in GiB for one device via DCMI.

    Returns an empty dict when DCMI or ``dcmi_get_device_hbm_info`` is
    unavailable or reports an invalid value.
    """
    lib = load_dcmi() if lib is None else lib
    if lib is None:
        return {}
    fn = getattr(lib, "dcmi_get_device_hbm_info", None)
    if fn is None:
        return {}
    try:
        info = _DcmiHbmInfo()
        with _DCMI_LOCK:
            card, dev = _resolve_card_device(lib, logical_device_id, visible_devices)
            ret = fn(card, dev, ctypes.byref(info))
        if ret != 0:
            return {}
        used_mb = float(info.memory_usage)
        total_mb = float(info.memory_size)
    except Exception:  # noqa: BLE001 - a failed query is reported as empty
        return {}
    if not math.isfinite(used_mb) or used_mb < 0.0:
        return {}
    if not math.isfinite(total_mb) or total_mb <= 0.0:
        return {}
    return {
        HBM_USED_KEY: used_mb / 1024.0,
        HBM_TOTAL_KEY: total_mb / 1024.0,
    }


def parse_npu_smi_hbm(
    text: str, physical_card: Optional[int] = None
) -> Optional[tuple[float, float]]:
    """Extract ``(hbm_used_mb, hbm_total_mb)`` from ``npu-smi info`` output."""
    if not text:
        return None
    current_card: Optional[int] = None
    for line in text.splitlines():
        header = _CARD_HEADER_RE.match(line)
        if header is not None:
            current_card = int(header.group(1))
            continue
        usage = _CARD_USAGE_RE.match(line)
        if usage is None or current_card is None:
            continue
        if physical_card is not None and current_card != physical_card:
            continue
        try:
            hbm_used = float(usage.group(4))
            hbm_total = float(usage.group(5))
        except ValueError:
            return None
        if (
            not math.isfinite(hbm_used)
            or not math.isfinite(hbm_total)
            or hbm_used < 0.0
            or hbm_total <= 0.0
        ):
            return None
        return hbm_used, hbm_total
    return None


def read_hbm_via_npu_smi(
    logical_device_id: int,
    *,
    visible_devices: Optional[list[int]] = None,
    runner: Optional[Callable[[list[str]], str]] = None,
) -> dict[str, float]:
    """Return HBM usage/capacity in GiB by parsing ``npu-smi info``."""
    try:
        physical = _physical_id(logical_device_id, visible_devices)
        runner = runner or _default_npu_smi_runner
        text = runner(["npu-smi", "info"])
    except Exception:  # noqa: BLE001 - the fallback is best-effort
        return {}
    parsed = parse_npu_smi_hbm(text, physical_card=physical)
    if parsed is None:
        return {}
    used_mb, total_mb = parsed
    return {
        HBM_USED_KEY: used_mb / 1024.0,
        HBM_TOTAL_KEY: total_mb / 1024.0,
    }


def parse_npu_smi_usages(text: str) -> Optional[float]:
    """Extract AI Core utilization percent from ``npu-smi info -t usages``."""
    if not text:
        return None
    match = _UTIL_LINE.search(text)
    if match is None:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    if not math.isfinite(value) or not 0.0 <= value <= 100.0:
        return None
    return value


def _default_npu_smi_runner(cmd: list[str]) -> str:
    """Run an ``npu-smi`` command and return stdout, or an empty string."""
    import subprocess

    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except Exception:  # noqa: BLE001 - missing binary, timeout, permission
        return ""
    return completed.stdout or ""


def read_utilization_via_npu_smi(
    logical_device_id: int,
    *,
    visible_devices: Optional[list[int]] = None,
    runner: Optional[Callable[[list[str]], str]] = None,
) -> Optional[float]:
    """Return AI Core utilization percent by parsing ``npu-smi`` output."""
    try:
        physical = _physical_id(logical_device_id, visible_devices)
        runner = runner or _default_npu_smi_runner
        text = runner(
            ["npu-smi", "info", "-t", "usages", "-i", str(physical), "-c", "0"]
        )
    except Exception:  # noqa: BLE001 - the fallback is best-effort
        return None
    return parse_npu_smi_usages(text)


def query_npu_stats(
    logical_device_id: int,
    *,
    lib="auto",
    visible_devices: Optional[list[int]] = None,
    npu_smi_runner: Optional[Callable[[list[str]], str]] = None,
) -> dict[str, float]:
    """Return NPU utilization stats for a process-local logical device.

    DCMI is tried first, then ``npu-smi``. Returns an empty dict when neither
    source reports a value; this function never raises.
    """
    visible = (
        visible_devices if visible_devices is not None else _visible_devices_from_env()
    )
    resolved_lib = load_dcmi() if lib == "auto" else lib
    stats: dict[str, float] = {}
    util = read_utilization(
        logical_device_id, lib=resolved_lib, visible_devices=visible
    )
    if util is None:
        util = read_utilization_via_npu_smi(
            logical_device_id, visible_devices=visible, runner=npu_smi_runner
        )
    if util is not None:
        stats[UTILIZATION_KEY] = util
    hbm = read_hbm_info(logical_device_id, lib=resolved_lib, visible_devices=visible)
    if not hbm:
        hbm = read_hbm_via_npu_smi(
            logical_device_id, visible_devices=visible, runner=npu_smi_runner
        )
    stats.update(hbm)
    return stats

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

"""Shared pure-Python geometry, gripper feedback, and zoom-crop helpers.

Kept strictly free of ``torch``, ``ray``, and simulator imports.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .overlay import draw_coord_ruler

__all__ = [
    "crop_zoom_region",
    "infer_gripper_status",
    "matrix_to_rpy",
    "rpy_to_matrix",
]


def rpy_to_matrix(rpy: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """Fixed-axis roll, pitch, yaw rotation matrix: ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = math.cos(float(rpy[0])), math.sin(float(rpy[0]))
    cp, sp = math.cos(float(rpy[1])), math.sin(float(rpy[1]))
    cy, sy = math.cos(float(rpy[2])), math.sin(float(rpy[2]))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Invert :func:`rpy_to_matrix`, giving yaw the shared axis at gimbal lock."""
    sp = min(1.0, max(-1.0, -float(rot[2, 0])))
    if abs(sp) < 1.0 - 1e-9:
        return np.array(
            [
                math.atan2(float(rot[2, 1]), float(rot[2, 2])),
                math.asin(sp),
                math.atan2(float(rot[1, 0]), float(rot[0, 0])),
            ],
            dtype=np.float64,
        )
    return np.array(
        [0.0, math.asin(sp), math.atan2(-float(rot[0, 1]), float(rot[1, 1]))],
        dtype=np.float64,
    )


def infer_gripper_status(
    width_cm: float,
    last_gripper_cmd: str,
    *,
    min_closed_cm: float = 0.4,
    max_holding_cm: float = 7.4,
) -> str:
    """Infer proprioceptive gripper holding status without simulator oracle."""
    if str(last_gripper_cmd).lower() == "close":
        if float(min_closed_cm) < float(width_cm) < float(max_holding_cm):
            return "holding_object"
        return "closed_empty"
    return "open"


def crop_zoom_region(
    rgb: np.ndarray,
    *,
    camera: str,
    bbox: Any,
    encode_fn: Callable[[np.ndarray], str],
    overlay_coord_ruler: bool = True,
) -> dict[str, Any]:
    """Crop and upsample a normalized ``[u1, v1, u2, v2]`` region in ``0..1000``."""
    from PIL import Image

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return {"error": "bbox must be [u1, v1, u2, v2]"}
    try:
        u1, v1, u2, v2 = [float(x) for x in bbox]
    except (TypeError, ValueError):
        return {"error": "bbox entries must be finite numbers"}
    if not all(math.isfinite(x) for x in (u1, v1, u2, v2)):
        return {"error": "bbox entries must be finite numbers"}

    u1, u2 = sorted((max(0.0, min(1000.0, u1)), max(0.0, min(1000.0, u2))))
    v1, v2 = sorted((max(0.0, min(1000.0, v1)), max(0.0, min(1000.0, v2))))
    if u2 - u1 < 120.0:
        mid = 0.5 * (u1 + u2)
        u1 = max(0.0, min(880.0, mid - 60.0))
        u2 = u1 + 120.0
    if v2 - v1 < 120.0:
        mid = 0.5 * (v1 + v2)
        v1 = max(0.0, min(880.0, mid - 60.0))
        v2 = v1 + 120.0

    h, w = rgb.shape[:2]
    x1 = min(w - 2, max(0, int(round(u1 / 1000.0 * w))))
    x2 = min(w, max(x1 + 2, int(round(u2 / 1000.0 * w))))
    y1 = min(h - 2, max(0, int(round(v1 / 1000.0 * h))))
    y2 = min(h, max(y1 + 2, int(round(v2 / 1000.0 * h))))
    crop = rgb[y1:y2, x1:x2]
    zoomed = np.asarray(
        Image.fromarray(crop).resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    if overlay_coord_ruler:
        zoomed = draw_coord_ruler(zoomed, u_min=u1, u_max=u2, v_min=v1, v_max=v2)
    return {
        "payload": {
            "tool_result": "zoom_crop",
            "camera": camera,
            "bbox": [round(u1, 1), round(v1, 1), round(u2, 1), round(v2, 1)],
            "note": "Ruler shows ORIGINAL image (u, v) coordinates.",
        },
        "image_data": [encode_fn(zoomed)],
    }

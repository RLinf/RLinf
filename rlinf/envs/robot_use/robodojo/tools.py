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

"""Pure-Python Robot-Use tool translation, feedback, and RGB-D query helpers for RoboDojo.

Kept free of Isaac Sim / Ray imports so every transformation, feedback rule,
and camera back-projection can be unit-tested on CPU and shared identically
between ``RoboDojoCohortProcess`` actors and host-side fallbacks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Callable

import numpy as np

from rlinf.envs.robot_use.geometry import (
    crop_zoom_region,
    infer_gripper_status,
)

ROBODOJO_SCHEMA: dict[str, tuple[str, ...]] = {
    "left_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "right_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "left_gripper": ("width",),
    "right_gripper": ("width",),
}
ROBODOJO_CAMERAS: tuple[str, ...] = ("head", "left_wrist", "right_wrist")
ROBODOJO_ARMS: tuple[str, ...] = ("left", "right")

# Robot base frame matching RoboDojo's BatchMotionController:
#   +x forward (world +y), +y left (world -x), +z up (world +z).
WORLD_TO_ROBOT = np.array(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
ORIGIN_CM = np.array([-45.0, 0.0, 76.5], dtype=np.float64)

# Generous workspace clip in robot base cm (prevents extreme IK targets).
ROBODOJO_WORKSPACE_LIMITS_CM: tuple[tuple[float, float], ...] = (
    (-20.0, 100.0),
    (-85.0, 85.0),
    (-15.0, 85.0),
)

ROBODOJO_CAMERA_TO_NATIVE: dict[str, str] = {
    "head": "cam_head",
    "left_wrist": "cam_left_wrist",
    "right_wrist": "cam_right_wrist",
}
ROBODOJO_IMAGE_KEYS: tuple[tuple[str, str], ...] = (
    ("full_image", "head"),
    ("left_wrist_image", "left_wrist"),
    ("right_wrist_image", "right_wrist"),
)
DEFAULT_MAX_GRIPPER_WIDTH_CM = 8.8


def zero_macro_action() -> dict[str, dict[str, float]]:
    """Return a zero relative-delta macro action matching BatchMotionController."""
    return {
        "left_arm": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "right_arm": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "left_gripper": {"width": 0.0},
        "right_gripper": {"width": 0.0},
    }


def is_raw_macro_action(cmd: Any) -> bool:
    """Return whether ``cmd`` is already a 4-key BatchMotionController delta dict."""
    return isinstance(cmd, dict) and all(part in cmd for part in ROBODOJO_SCHEMA)


def validate_raw_macro_action(action: dict[str, dict[str, float]]) -> None:
    """Validate a raw 4-key BatchMotionController relative delta dict."""
    if not isinstance(action, dict):
        raise ValueError("RoboDojo macro action must be a dict")
    for part, keys in ROBODOJO_SCHEMA.items():
        if part not in action or not isinstance(action[part], dict):
            raise ValueError(f"RoboDojo macro action missing dict {part!r}")
        for key in keys:
            if key not in action[part]:
                raise ValueError(f"RoboDojo macro action missing {part}.{key}")
            val = action[part][key]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise ValueError(f"RoboDojo macro action {part}.{key} must be finite")


def _require_finite_float(value: Any, field: str) -> float:
    """Validate that ``value`` is a non-bool finite numeric value and return float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"RoboDojo tool field {field!r} must be numeric, got {value!r}"
        )
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"RoboDojo tool field {field!r} must be finite, got {value!r}")
    return out


def _extract_arm_targets(cmd: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Extract per-arm axis dicts from single-arm or nested dual-arm tool syntax.

    ``move_to`` and ``move_delta`` accept either single-arm syntax
    (``{"arm": "left"|"right", ...}``) or simultaneous dual-arm syntax
    (``{"left": {...}, "right": {...}}``).
    """
    if any(arm in cmd and cmd[arm] is not None for arm in ROBODOJO_ARMS):
        targets: dict[str, Mapping[str, Any]] = {}
        for arm in ROBODOJO_ARMS:
            sub = cmd.get(arm)
            if sub is None:
                continue
            if not isinstance(sub, Mapping):
                raise ValueError(
                    f"Expected mapping for {arm!r} arm target, got {type(sub).__name__}"
                )
            targets[arm] = dict(sub)
        return targets
    arm = str(cmd.get("arm", "")).strip().lower()
    if arm not in ROBODOJO_ARMS:
        raise ValueError(
            f"Expected arm in {ROBODOJO_ARMS} (or nested 'left'/'right' target dicts), "
            f"got {arm!r}"
        )
    return {arm: cmd}


def validate_tool_command(cmd: Any) -> None:
    """Validate one RoboDojo motion tool call or raw 4-key macro action.

    Runs in pure Python on the host before entering a cohort step barrier so
    malformed arguments from a single trajectory fail only that trajectory
    instead of aborting all siblings during batch translation.
    """
    if not isinstance(cmd, Mapping):
        raise ValueError(
            f"RoboDojo step command must be a dict, got {type(cmd).__name__}"
        )
    if is_raw_macro_action(cmd):
        validate_raw_macro_action(cmd)
        return

    tool = cmd.get("tool")
    if not isinstance(tool, str):
        raise ValueError(f"RoboDojo step command requires string 'tool', got {tool!r}")
    tool = tool.strip()

    if tool == "move_to":
        arm_targets = _extract_arm_targets(cmd)
        for arm, target in arm_targets.items():
            for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
                if target.get(axis) is not None:
                    _require_finite_float(target[axis], f"{arm}.{axis}")
        return

    if tool == "move_delta":
        arm_targets = _extract_arm_targets(cmd)
        for arm, target in arm_targets.items():
            for dkey in ("dx", "dy", "dz", "droll", "dpitch", "dyaw"):
                if target.get(dkey) is not None:
                    _require_finite_float(target[dkey], f"{arm}.{dkey}")
        return

    if tool == "set_gripper":
        has_dual = any(arm in cmd and cmd[arm] is not None for arm in ROBODOJO_ARMS)
        if has_dual:
            for arm in ROBODOJO_ARMS:
                if cmd.get(arm) is None:
                    continue
                gstate = str(cmd[arm]).strip().lower()
                if gstate not in ("open", "close"):
                    raise ValueError(f"Unsupported gripper state {gstate!r}")
            return
        arm_sel = str(cmd.get("arm", "")).strip().lower()
        gstate = str(cmd.get("state", "")).strip().lower()
        if gstate not in ("open", "close"):
            raise ValueError(f"Unsupported gripper state {gstate!r}")
        if arm_sel not in (*ROBODOJO_ARMS, "both"):
            raise ValueError(f"Unsupported arm {arm_sel!r}")
        return

    raise ValueError(f"Unsupported RoboDojo motion tool: {tool!r}")


def translate_tool_cmd_to_macro_action(
    cmd: dict[str, Any],
    current_state: dict[str, dict[str, float]],
    last_gripper_cmds: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Convert one Robot-Use JSON motion command into a BatchMotionController delta dict.

    Supports ``move_to``, ``move_delta``, and ``set_gripper`` (single-arm or
    simultaneous dual-arm), plus direct passthrough of already-translated 4-key
    relative delta dicts.
    """
    gripper_cmds = dict(last_gripper_cmds or {"left": "open", "right": "open"})
    if is_raw_macro_action(cmd):
        validate_raw_macro_action(cmd)
        macro = {
            part: {k: float(cmd[part][k]) for k in keys}
            for part, keys in ROBODOJO_SCHEMA.items()
        }
        for arm in ROBODOJO_ARMS:
            dw = macro[f"{arm}_gripper"]["width"]
            if dw > 0.0:
                gripper_cmds[arm] = "open"
            elif dw < 0.0:
                gripper_cmds[arm] = "close"
        return macro, gripper_cmds

    tool = str(cmd.get("tool", "")).strip()
    macro = zero_macro_action()

    if tool == "move_to":
        arm_targets = _extract_arm_targets(cmd)
        for arm, target in arm_targets.items():
            cur = current_state[f"{arm}_arm"]
            out_arm = macro[f"{arm}_arm"]
            for idx, axis in enumerate(("x", "y", "z")):
                if target.get(axis) is not None:
                    val = _require_finite_float(target[axis], f"{arm}.{axis}")
                    lo, hi = ROBODOJO_WORKSPACE_LIMITS_CM[idx]
                    clipped = float(np.clip(val, lo, hi))
                    out_arm[axis] = clipped - float(cur[axis])
            for axis in ("roll", "pitch", "yaw"):
                if target.get(axis) is not None:
                    val = _require_finite_float(target[axis], f"{arm}.{axis}")
                    out_arm[axis] = (
                        (val - float(cur[axis]) + math.pi) % (2.0 * math.pi)
                    ) - math.pi
        return macro, gripper_cmds

    if tool == "move_delta":
        arm_targets = _extract_arm_targets(cmd)
        for arm, target in arm_targets.items():
            cur = current_state[f"{arm}_arm"]
            out_arm = macro[f"{arm}_arm"]
            for idx, (axis, dkey) in enumerate((("x", "dx"), ("y", "dy"), ("z", "dz"))):
                if target.get(dkey) is not None:
                    delta = _require_finite_float(target[dkey], f"{arm}.{dkey}")
                    lo, hi = ROBODOJO_WORKSPACE_LIMITS_CM[idx]
                    clipped = float(np.clip(float(cur[axis]) + delta, lo, hi))
                    out_arm[axis] = clipped - float(cur[axis])
            for axis, dkey in (
                ("roll", "droll"),
                ("pitch", "dpitch"),
                ("yaw", "dyaw"),
            ):
                if target.get(dkey) is not None:
                    out_arm[axis] = _require_finite_float(target[dkey], f"{arm}.{dkey}")
        return macro, gripper_cmds

    if tool == "set_gripper":
        has_dual = any(arm in cmd and cmd[arm] is not None for arm in ROBODOJO_ARMS)
        if has_dual:
            for arm in ROBODOJO_ARMS:
                if cmd.get(arm) is None:
                    continue
                gstate = str(cmd[arm]).strip().lower()
                if gstate not in ("open", "close"):
                    raise ValueError(f"Unsupported gripper state {gstate!r}")
                macro[f"{arm}_gripper"]["width"] = 1.0 if gstate == "open" else -1.0
                gripper_cmds[arm] = gstate
            return macro, gripper_cmds

        arm_sel = str(cmd.get("arm", "")).strip().lower()
        gstate = str(cmd.get("state", "")).strip().lower()
        if gstate not in ("open", "close"):
            raise ValueError(f"Unsupported gripper state {gstate!r}")
        arms = ROBODOJO_ARMS if arm_sel == "both" else (arm_sel,)
        for arm in arms:
            if arm not in ROBODOJO_ARMS:
                raise ValueError(f"Unsupported arm {arm_sel!r}")
            macro[f"{arm}_gripper"]["width"] = 1.0 if gstate == "open" else -1.0
            gripper_cmds[arm] = gstate
        return macro, gripper_cmds

    raise ValueError(f"Unsupported RoboDojo motion tool: {tool!r}")


def infer_robodojo_gripper_status(
    width_cm: float,
    last_gripper_cmd: str,
    *,
    max_width_cm: float = DEFAULT_MAX_GRIPPER_WIDTH_CM,
) -> str:
    """Infer proprioceptive gripper holding status without simulator oracle."""
    upper = max(float(max_width_cm) - 0.8, 1.0)
    return infer_gripper_status(
        width_cm,
        last_gripper_cmd,
        min_closed_cm=0.4,
        max_holding_cm=upper,
    )


def build_robodojo_feedback(
    *,
    outcome: str,
    prev_state: dict[str, dict[str, float]] | None,
    curr_state: dict[str, dict[str, float]] | None,
    gripper_cmds: dict[str, str],
    budget_left_pct: int,
    max_width_cm: float = DEFAULT_MAX_GRIPPER_WIDTH_CM,
) -> dict[str, Any]:
    """Build structured execution feedback matching LIBERO's schema for dual arms."""
    actual_delta_cm: dict[str, dict[str, float]] = {}
    gripper_status: dict[str, str] = {}
    for arm in ROBODOJO_ARMS:
        arm_key = f"{arm}_arm"
        grip_key = f"{arm}_gripper"
        if (
            prev_state is not None
            and curr_state is not None
            and arm_key in prev_state
            and arm_key in curr_state
        ):
            p = prev_state[arm_key]
            c = curr_state[arm_key]
            actual_delta_cm[arm] = {
                "dx": round(float(c["x"]) - float(p["x"]), 1) + 0.0,
                "dy": round(float(c["y"]) - float(p["y"]), 1) + 0.0,
                "dz": round(float(c["z"]) - float(p["z"]), 1) + 0.0,
            }
        else:
            actual_delta_cm[arm] = {"dx": 0.0, "dy": 0.0, "dz": 0.0}
        width = (
            float(curr_state[grip_key]["width"])
            if curr_state is not None and grip_key in curr_state
            else float(max_width_cm)
        )
        gripper_status[arm] = infer_robodojo_gripper_status(
            width,
            gripper_cmds.get(arm, "open"),
            max_width_cm=max_width_cm,
        )
    return {
        "outcome": str(outcome),
        "actual_delta_cm": actual_delta_cm,
        "gripper_status": gripper_status,
        "budget_left_pct": int(budget_left_pct),
    }


def project_robodojo_pixel_to_3d(
    points_in: list[dict[str, Any]],
    *,
    depth_maps: dict[str, np.ndarray],
    cam_K: dict[str, np.ndarray],
    cam_T_world_from_cam: dict[str, np.ndarray],
    env_origin: np.ndarray,
    last_state: dict[str, dict[str, float]] | None,
) -> dict[str, Any]:
    """Back-project normalized [0, 1000] image pixels into RoboDojo robot base cm.

    Isaac Sim / USD camera prims use the OpenGL camera convention
    (``+X`` right, ``+Y`` up, ``-Z`` forward) and ``get_world_pose()`` returns
    global stage coordinates that include ``env_origin``. Subtracting
    ``env_origin`` aligns the projected point with ``BatchMotionController``'s
    per-env relative robot base frame.
    """
    if not depth_maps:
        return {"error": "depth_tools_disabled"}

    origin = np.asarray(env_origin, dtype=np.float64).reshape(3)
    left_eef = (last_state or {}).get("left_arm")
    right_eef = (last_state or {}).get("right_arm")

    results: list[dict[str, Any]] = []
    for pt in points_in:
        if not isinstance(pt, Mapping) or not all(
            k in pt for k in ("camera", "u", "v")
        ):
            return {"error": "each point must contain 'camera', 'u', and 'v'"}
        cam = str(pt.get("camera", "")).strip().lower()
        if cam not in depth_maps:
            return {"error": f"unknown camera {cam!r}"}
        try:
            u_f = float(pt["u"])
            v_f = float(pt["v"])
        except (TypeError, ValueError):
            return {"error": f"invalid (u, v) coordinates: {pt!r}"}
        if not (0.0 <= u_f <= 1000.0 and 0.0 <= v_f <= 1000.0):
            return {"error": f"(u, v)=({u_f}, {v_f}) out of [0, 1000]"}

        depth_map = np.asarray(depth_maps[cam], dtype=np.float64)
        if depth_map.ndim == 3:
            depth_map = depth_map[:, :, 0]
        h, w = depth_map.shape[:2]
        c_f = u_f / 1000.0 * (w - 1)
        r_f = v_f / 1000.0 * (h - 1)
        c_idx = int(round(c_f))
        r_idx = int(round(r_f))

        r0, r1 = max(0, r_idx - 1), min(h, r_idx + 2)
        c0, c1 = max(0, c_idx - 1), min(w, c_idx + 2)
        patch = depth_map[r0:r1, c0:c1]
        valid = patch[np.isfinite(patch) & (patch > 0.01) & (patch < 5.0)]
        if valid.size == 0:
            return {"error": f"no valid depth at ({u_f}, {v_f}) on {cam}"}
        z_m = float(np.median(valid))

        K = np.asarray(cam_K[cam], dtype=np.float64)
        T_world_from_cam = np.asarray(cam_T_world_from_cam[cam], dtype=np.float64)
        # USD / OpenGL camera local frame: +X right, +Y up, -Z forward.
        p_cam = np.array(
            [
                (c_f - K[0, 2]) * z_m / K[0, 0],
                -(r_f - K[1, 2]) * z_m / K[1, 1],
                -z_m,
                1.0,
            ],
            dtype=np.float64,
        )
        p_world = (T_world_from_cam @ p_cam)[:3]
        p_env = p_world - origin
        p_robot_cm = WORLD_TO_ROBOT @ p_env * 100.0 - ORIGIN_CM

        entry: dict[str, Any] = {
            "camera": cam,
            "u": round(u_f, 1),
            "v": round(v_f, 1),
            "depth_cm": round(z_m * 100.0, 1),
            "pos_cm": {
                "x": round(float(p_robot_cm[0]), 1) + 0.0,
                "y": round(float(p_robot_cm[1]), 1) + 0.0,
                "z": round(float(p_robot_cm[2]), 1) + 0.0,
            },
        }
        if left_eef is not None:
            entry["delta_from_left_eef_cm"] = {
                "dx": round(float(p_robot_cm[0]) - float(left_eef["x"]), 1) + 0.0,
                "dy": round(float(p_robot_cm[1]) - float(left_eef["y"]), 1) + 0.0,
                "dz": round(float(p_robot_cm[2]) - float(left_eef["z"]), 1) + 0.0,
            }
        if right_eef is not None:
            entry["delta_from_right_eef_cm"] = {
                "dx": round(float(p_robot_cm[0]) - float(right_eef["x"]), 1) + 0.0,
                "dy": round(float(p_robot_cm[1]) - float(right_eef["y"]), 1) + 0.0,
                "dz": round(float(p_robot_cm[2]) - float(right_eef["z"]), 1) + 0.0,
            }
        if pt.get("label"):
            entry["label"] = str(pt["label"])
        results.append(entry)

    return {
        "payload": {"tool_result": "pixel_to_3d", "points": results},
        "image_data": None,
    }


def crop_robodojo_zoom(
    request: dict[str, Any],
    *,
    rgb_maps: dict[str, np.ndarray],
    encode_fn: Callable[[Any], str],
    overlay_coord_ruler: bool = True,
) -> dict[str, Any]:
    """Execute a zero-step ``zoom_crop`` query on a cached RoboDojo RGB frame."""
    cam = str(request.get("camera", "")).strip().lower()
    if cam not in rgb_maps:
        return {"error": f"unknown camera {cam!r}"}
    rgb = np.asarray(rgb_maps[cam], dtype=np.uint8)
    return crop_zoom_region(
        rgb,
        camera=cam,
        bbox=request.get("bbox"),
        encode_fn=encode_fn,
        overlay_coord_ruler=overlay_coord_ruler,
    )


__all__ = [
    "DEFAULT_MAX_GRIPPER_WIDTH_CM",
    "ORIGIN_CM",
    "ROBODOJO_ARMS",
    "ROBODOJO_CAMERAS",
    "ROBODOJO_CAMERA_TO_NATIVE",
    "ROBODOJO_IMAGE_KEYS",
    "ROBODOJO_SCHEMA",
    "ROBODOJO_WORKSPACE_LIMITS_CM",
    "WORLD_TO_ROBOT",
    "build_robodojo_feedback",
    "crop_robodojo_zoom",
    "infer_robodojo_gripper_status",
    "is_raw_macro_action",
    "project_robodojo_pixel_to_3d",
    "translate_tool_cmd_to_macro_action",
    "validate_raw_macro_action",
    "validate_tool_command",
    "zero_macro_action",
]

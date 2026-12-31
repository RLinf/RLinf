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

"""Text protocol for the RUA white-box agent: prompts, JSON tool calls, LIBERO & RoboDojo schemas."""

from __future__ import annotations

import json
import math
import re
from typing import Any

LIBERO_SCHEMA: dict[str, tuple[str, ...]] = {
    "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "gripper": ("width",),
}
LIBERO_CAMERAS: tuple[str, ...] = ("agentview", "wrist")
ROBODOJO_SCHEMA: dict[str, tuple[str, ...]] = {
    "left_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "right_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "left_gripper": ("width",),
    "right_gripper": ("width",),
}
ROBODOJO_CAMERAS: tuple[str, ...] = ("head", "left_wrist", "right_wrist")
ROBODOJO_ARMS: tuple[str, ...] = ("left", "right")
STATE_DECIMALS: dict[str, int] = {
    "x": 1,
    "y": 1,
    "z": 1,
    "roll": 2,
    "pitch": 2,
    "yaw": 2,
    "width": 1,
}
ACTION_TOOLS: tuple[str, ...] = ("move_to", "move_delta", "set_gripper")
QUERY_TOOLS: tuple[str, ...] = ("pixel_to_3d", "zoom_crop")

__all__ = [
    "ACTION_TOOLS",
    "DEFAULT_REASONING_EFFORT",
    "JSON_BLOCK_PATTERN",
    "LIBERO_CAMERAS",
    "LIBERO_SCHEMA",
    "NATIVE_STEP_BUDGET",
    "QUERY_TOOLS",
    "REASONING_EFFORTS",
    "ROBODOJO_ARMS",
    "ROBODOJO_CAMERAS",
    "ROBODOJO_SCHEMA",
    "STATE_DECIMALS",
    "TURN_REMINDER",
    "InvalidAction",
    "answer_text",
    "build_tool_reply_content",
    "build_user_content",
    "cameras_for_embodiment",
    "chat_template_kwargs",
    "extract_json_block",
    "mirror_instruction",
    "native_step_budget",
    "parse_command",
    "reset_wait_steps",
    "round_state",
    "system_prompt",
]


def cameras_for_embodiment(embodiment: str) -> tuple[str, ...]:
    """Return default ordered camera aliases for ``embodiment``."""
    key = str(embodiment).strip().lower()
    if key == "robodojo":
        return ROBODOJO_CAMERAS
    return LIBERO_CAMERAS


TURN_REMINDER = (
    "The current camera frames follow. End your response with one fenced json block "
    "containing the next tool call."
)
JSON_BLOCK_PATTERN = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_CLOSE = "</think>"
# Qwen3.8 chat template at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0:
# when enable_thinking is true or omitted, reasoning_effort defaults to xhigh.
REASONING_EFFORTS = ("xhigh", "medium", "low")
DEFAULT_REASONING_EFFORT = "xhigh"
NATIVE_STEP_BUDGET = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
_MIRRORED_SIDE = {"left": "right", "right": "left"}


def chat_template_kwargs(
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
) -> dict[str, Any]:
    """Keyword arguments for Qwen3.8 ``apply_chat_template``.

    The official template resolves an omitted effort to ``xhigh``. Callers
    still pass it explicitly so a server-side template cannot pick another
    default.
    """
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be one of {REASONING_EFFORTS}, "
            f"got {reasoning_effort!r}"
        )
    return {"enable_thinking": True, "reasoning_effort": reasoning_effort}


def reset_wait_steps(configured: Any = None) -> int:
    """Return the settling step count after a LIBERO reset (default 10)."""
    if configured is not None:
        return int(configured)
    return 10


def native_step_budget(suite: str) -> int:
    """Return the native-step budget for one LIBERO suite."""
    key = str(suite).lower()
    if key not in NATIVE_STEP_BUDGET:
        raise KeyError(f"no native-step budget for suite {suite!r}")
    return NATIVE_STEP_BUDGET[key]


def mirror_instruction(text: str) -> str:
    """Swap left and right so the instruction matches a 180-degree image."""
    return re.sub(
        r"\b(left|right)\b",
        lambda match: _MIRRORED_SIDE[match.group(1)],
        text,
    )


class InvalidAction(ValueError):
    """A JSON block that is not a valid tool command for the active schema."""


def round_state(
    state: dict[str, dict[str, float]],
    decimals: dict[str, int] | None = None,
) -> dict[str, dict[str, float]]:
    """Round state values to display precision, avoiding -0.0 and fp32 drift."""
    precision = STATE_DECIMALS if decimals is None else decimals
    return {
        part: {
            name: (
                round(float(value), precision[name]) + 0.0
                if name in precision
                else float(value) + 0.0
            )
            for name, value in quantities.items()
        }
        for part, quantities in state.items()
    }


def answer_text(text: str) -> str:
    """Return the text after the last thinking close tag."""
    if _THINK_CLOSE in text:
        return text.rsplit(_THINK_CLOSE, 1)[-1]
    return text


def extract_json_block(text: str) -> dict[str, Any]:
    """Return the last fenced JSON object in the post-thinking answer."""
    matches = list(JSON_BLOCK_PATTERN.finditer(answer_text(text)))
    if not matches:
        raise InvalidAction("the answer has no fenced json block")
    try:
        value = json.loads(matches[-1].group(1))
    except json.JSONDecodeError as exc:
        raise InvalidAction("the json block is not valid json") from exc
    if not isinstance(value, dict):
        raise InvalidAction("the json block must be an object")
    return value


def _robodojo_system_prompt(
    instruction: str,
    *,
    enable_depth_tools: bool = True,
    enable_zoom_crop: bool = False,
    overlay_coord_ruler: bool = True,
) -> str:
    """System prompt for dual-arm ARX X5 manipulation in RoboDojo."""
    ruler_note = (
        "Yellow coordinate rulers on the top/left edges mark normalized coordinates "
        "u, v in [0, 1000] (top-left is (0, 0), u increases right, v increases down)."
        if overlay_coord_ruler
        else "Normalized image coordinates u, v are in [0, 1000] (top-left is (0, 0), "
        "u increases right, v increases down)."
    )
    tool_lines: list[str] = []
    if enable_depth_tools:
        tool_lines.append(
            '- `{"tool": "pixel_to_3d", "points": [{"label": "obj", "camera": "head", '
            '"u": 500, "v": 600}, ...]}` (query 1-4 normalized 2D image points at once to '
            "get exact 3D robot base-frame `pos_cm` & `delta_from_left_eef_cm` / "
            "`delta_from_right_eef_cm`; consumes 0 robot steps)"
        )
    if enable_zoom_crop:
        tool_lines.append(
            '- `{"tool": "zoom_crop", "camera": "head", "bbox": [u1, v1, u2, v2]}` '
            "(zoom into a region in 0..1000 for fine inspection; consumes 0 robot steps)"
        )
    tool_lines.extend(
        [
            '- `{"tool": "move_to", "arm": "left", "x": 45.0, "y": 15.0, "z": 18.0}` '
            '(absolute target in robot base cm for `"arm": "left"` or `"right"`; '
            "optional `roll`/`pitch`/`yaw` in rad; omitted axes stay unchanged; "
            'or move both arms at once via `{"tool": "move_to", "left": {...}, "right": {...}}`)',
            '- `{"tool": "move_delta", "arm": "left", "dx": 0.0, "dy": 0.0, "dz": -5.0}` '
            '(relative move in cm/rad for `"arm": "left"` or `"right"`; '
            "optional `droll`/`dpitch`/`dyaw`; omitted axes default to 0; "
            'or move both arms via `{"tool": "move_delta", "left": {...}, "right": {...}}`)',
            '- `{"tool": "set_gripper", "arm": "left", "state": "open"}` or '
            '`{"tool": "set_gripper", "arm": "left", "state": "close"}` '
            '(`"arm"` may be `"left"`, `"right"`, or `"both"`)',
        ]
    )
    strategy_lines = []
    if enable_depth_tools:
        strategy_lines.append(
            "- Use `pixel_to_3d` on `head` early to get exact 3D `(x, y, z)` cm coordinates "
            "of target object(s) and destination instead of guessing distances."
        )
    strategy_lines.extend(
        [
            "- Choose the arm (`left` for `+y` side, `right` for `-y` side) closest to the target object.",
            "- For top-down grasps, orient the gripper straight down (`roll=0.0, pitch=0.0, yaw=1.57`, "
            "or `yaw=0.0` to pinch along `x`) while approaching from above (`z + 8` to `z + 12` cm), "
            "verify alignment with `left_wrist` / `right_wrist`, descend to grasp height, `set_gripper` "
            "to `close`, check `gripper_status[arm] == 'holding_object'`, lift up (`+10` cm), move "
            "above destination, lower, and `set_gripper` to `open`.",
            "- Remember the initial Turn 0 poses of `left_arm` and `right_arm`. Unless the task "
            "asks to pick up and hold an object in the air (e.g. 'Pick up ... by 10 cm'), after "
            "finishing all placements/actions, open both grippers and use `move_to` to return both "
            "arms to their initial Turn 0 `(x, y, z, roll, pitch, yaw)` poses.",
        ]
    )
    return (
        "You are controlling a dual-arm ARX X5 robot in closed loop. Each turn you see the robot state, "
        "execution feedback, and camera images, and reply with ONE tool call.\n\n"
        "## COORDINATES & CAMERAS\n"
        "- Robot state `left_arm` and `right_arm` give end-effector poses `(x, y, z)` in centimeters "
        "and `(roll, pitch, yaw)` in radians in the shared robot base frame.\n"
        "- `+x` points FORWARD (away from the robot across the table), `+y` points LEFT, "
        "`+z` points UP (away from the table), `-z` points DOWN (toward the table).\n"
        "- Gripper orientation: both grippers start pointing horizontally forward "
        "(`roll=-1.57, pitch=0.0, yaw=1.57`). To grasp from above, first turn the gripper to point "
        "straight down (`roll=0.0, pitch=0.0, yaw=1.57`, i.e., `droll=+1.57` from the start). "
        "When pointing down, `yaw` rotates the gripper about the vertical axis: at `yaw=1.57` the "
        "fingers sit left/right and pinch along `y`; at `yaw=0.0` they sit front/back and pinch along `x`.\n"
        "- `head`: fixed camera above the robot looking forward and down (`+x` up/farther in the image, "
        "`+y` left, `+z` up).\n"
        "- `left_wrist` / `right_wrist`: mounted on each gripper looking along its fingers (visible at "
        "the left and right edges). When pointing straight down at `yaw=1.57`, up in the image is `+x` "
        "and left is `+y`.\n"
        f"- {ruler_note}\n"
        "- `left_gripper.width` and `right_gripper.width` are finger openings in cm "
        "(0 = fully closed, ~8.8 = fully open).\n"
        "- After each motion, `feedback` reports `outcome` (`reached`/`stopped`/`timeout`), "
        "`actual_delta_cm` per arm, `gripper_status` (`open`/`closed_empty`/`holding_object`) per arm, "
        "and `budget_left_pct`.\n"
        "- Most multi-step tasks require releasing all objects, fully opening both grippers, and "
        "returning both arms close to their initial Turn 0 poses (within ~15 cm and ~20 deg) before "
        "success is triggered (except lift-and-hold tasks that finish while holding the target).\n"
        "- The episode ends automatically as soon as the task succeeds.\n\n"
        "## TOOLS (choose exactly ONE per turn)\n"
        + "\n".join(tool_lines)
        + "\n\n## STRATEGY\n"
        + "\n".join(strategy_lines)
        + "\n\n## RESPONSE FORMAT\n"
        "End your response with exactly one fenced json block containing the tool call and nothing after it:\n\n"
        "```json\n<tool call>\n```\n\n"
        f"## TASK\n\n{instruction}\n"
    )


def system_prompt(
    instruction: str,
    *,
    enable_depth_tools: bool = True,
    enable_zoom_crop: bool = False,
    overlay_coord_ruler: bool = True,
    embodiment: str = "libero",
) -> str:
    """Return the RUA system prompt with explicit coordinates and tool schema."""
    if str(embodiment).strip().lower() == "robodojo":
        return _robodojo_system_prompt(
            instruction,
            enable_depth_tools=enable_depth_tools,
            enable_zoom_crop=enable_zoom_crop,
            overlay_coord_ruler=overlay_coord_ruler,
        )
    ruler_note = (
        "Yellow coordinate rulers on the top/left edges mark normalized coordinates "
        "u, v in [0, 1000] (top-left is (0, 0), u increases right, v increases down)."
        if overlay_coord_ruler
        else "Normalized image coordinates u, v are in [0, 1000] (top-left is (0, 0), "
        "u increases right, v increases down)."
    )
    tool_lines: list[str] = []
    if enable_depth_tools:
        tool_lines.append(
            '- `{"tool": "pixel_to_3d", "points": [{"label": "obj", "camera": "agentview", '
            '"u": 500, "v": 600}, ...]}` (query 1-4 normalized 2D image points at once to '
            "get exact 3D robot base-frame `pos_cm` & `delta_from_eef_cm`; consumes 0 robot steps)"
        )
    if enable_zoom_crop:
        tool_lines.append(
            '- `{"tool": "zoom_crop", "camera": "agentview", "bbox": [u1, v1, u2, v2]}` '
            "(zoom into a region in 0..1000 for fine inspection; consumes 0 robot steps)"
        )
    tool_lines.extend(
        [
            '- `{"tool": "move_to", "x": 45.0, "y": -5.0, "z": 18.0}` '
            "(absolute target in robot base cm; optional `yaw`/`roll`/`pitch` in rad; "
            "omitted axes stay unchanged)",
            '- `{"tool": "move_delta", "dx": 0.0, "dy": 0.0, "dz": -5.0}` '
            "(relative move in cm/rad; optional `dyaw`/`droll`/`dpitch`; omitted axes default to 0)",
            '- `{"tool": "set_gripper", "state": "open"}` or `{"tool": "set_gripper", "state": "close"}`',
        ]
    )
    strategy_lines = []
    if enable_depth_tools:
        strategy_lines.append(
            "- Use `pixel_to_3d` on `agentview` early to get exact 3D `(x, y, z)` cm coordinates "
            "of target object(s) and destination instead of guessing distances."
        )
    strategy_lines.append(
        "- Approach objects from above first (`z + 8` to `z + 12` cm), verify alignment with `wrist`, "
        "descend to grasp height, `set_gripper` to `close`, check `gripper_status == 'holding_object'`, "
        "lift up (`+10` cm), move above destination, lower, and `set_gripper` to `open`."
    )
    return (
        "You are controlling a Franka robot arm in closed loop. Each turn you see the robot state, "
        "execution feedback, and camera images, and reply with ONE tool call.\n\n"
        "## COORDINATES & CAMERAS\n"
        "- Robot state `arm` gives end-effector pose `(x, y, z)` in centimeters and `(roll, pitch, yaw)` "
        "in radians in the robot base frame.\n"
        "- `+z` points UP (away from table), `-z` points DOWN (toward table).\n"
        "- `agentview`: fixed camera; robot base is at the top of the image, `+x` points toward the bottom, "
        "`+y` toward the left.\n"
        "- `wrist`: gripper camera; when pointing down at yaw 0, `+x` points toward the top, `+y` toward the right.\n"
        f"- {ruler_note}\n"
        "- `gripper.width` is the finger opening in cm (0 = fully closed, ~8 = fully open).\n"
        "- After each motion, `feedback` reports `outcome` (`reached`/`stopped`/`timeout`), "
        "`actual_delta_cm`, `gripper_status` (`open`/`closed_empty`/`holding_object`), and `budget_left_pct`.\n"
        "- The episode ends automatically as soon as the task succeeds.\n\n"
        "## TOOLS (choose exactly ONE per turn)\n"
        + "\n".join(tool_lines)
        + "\n\n## STRATEGY\n"
        + "\n".join(strategy_lines)
        + "\n\n## RESPONSE FORMAT\n"
        "End your response with exactly one fenced json block containing the tool call and nothing after it:\n\n"
        "```json\n<tool call>\n```\n\n"
        f"## TASK\n\n{instruction}\n"
    )


def build_user_content(
    state: dict[str, dict[str, float]],
    images: list[Any],
    cameras: tuple[str, ...] | list[str] | None = None,
    *,
    feedback: dict[str, Any] | None = None,
    budget_left_pct: int | None = None,
) -> list[dict[str, Any]]:
    """Build observation turn content: state + feedback JSON, then tagged frames."""
    camera_names = LIBERO_CAMERAS if cameras is None else tuple(cameras)
    if len(images) != len(camera_names):
        raise ValueError(
            f"Expected {len(camera_names)} images for cameras {camera_names}, "
            f"got {len(images)}"
        )
    header: dict[str, Any] = {"state": round_state(state)}
    if feedback is not None:
        header["feedback"] = feedback
    elif budget_left_pct is not None:
        header["budget_left_pct"] = int(budget_left_pct)
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": json.dumps(header) + "\n\n" + TURN_REMINDER}
    ]
    for name, image in zip(camera_names, images):
        blocks.append({"type": "text", "text": f"[{name}]"})
        blocks.append({"type": "image", "image": image})
    return blocks


def build_tool_reply_content(
    payload: dict[str, Any],
    images: list[Any] | None = None,
    image_label: str = "zoom_crop",
) -> list[dict[str, Any]]:
    """Build a query-tool reply (text-only or single zoomed image)."""
    blocks: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(payload)}]
    if images:
        for image in images:
            blocks.append({"type": "text", "text": f"[{image_label}]"})
            blocks.append({"type": "image", "image": image})
    return blocks


def _require_finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidAction(f"{field} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise InvalidAction(f"{field} must be a finite number")
    return out


def _parse_arm_axes(
    src: dict[str, Any],
    axes: tuple[str, ...],
    *,
    prefix: str,
    require_any: bool,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for axis in axes:
        if src.get(axis) is not None:
            out[axis] = _require_finite_number(src[axis], f"{prefix}.{axis}")
    if require_any and not out:
        raise InvalidAction(f"{prefix} requires at least one axis ({'/'.join(axes)})")
    return out


def parse_command(
    text: str,
    *,
    enable_depth_tools: bool = True,
    enable_zoom_crop: bool = False,
    cameras: tuple[str, ...] | None = None,
    embodiment: str = "libero",
) -> dict[str, Any]:
    """Parse and strictly validate one RUA JSON tool command."""
    emb = str(embodiment).strip().lower()
    active_cameras = cameras_for_embodiment(emb) if cameras is None else tuple(cameras)
    cmd = extract_json_block(text)
    if "tool" not in cmd or not isinstance(cmd["tool"], str):
        raise InvalidAction("the json block must contain a string 'tool' field")

    tool = cmd["tool"].strip()
    allowed = set(ACTION_TOOLS)
    if enable_depth_tools:
        allowed.add("pixel_to_3d")
    if enable_zoom_crop:
        allowed.add("zoom_crop")
    if tool not in allowed:
        raise InvalidAction(
            f"unsupported tool {tool!r}; allowed: {', '.join(sorted(allowed))}"
        )

    valid_cameras = {c.lower() for c in active_cameras}
    if tool == "pixel_to_3d":
        raw_points = cmd.get("points")
        if raw_points is None and all(k in cmd for k in ("camera", "u", "v")):
            raw_points = [
                {
                    "label": cmd.get("label", ""),
                    "camera": cmd["camera"],
                    "u": cmd["u"],
                    "v": cmd["v"],
                }
            ]
        if not isinstance(raw_points, list) or not (1 <= len(raw_points) <= 4):
            raise InvalidAction(
                "pixel_to_3d requires 'points' as a list of 1 to 4 items"
            )
        points: list[dict[str, Any]] = []
        for idx, pt in enumerate(raw_points):
            if not isinstance(pt, dict):
                raise InvalidAction(f"points[{idx}] must be an object")
            cam = str(pt.get("camera", "")).strip().lower()
            if cam not in valid_cameras:
                raise InvalidAction(
                    f"points[{idx}].camera {cam!r} must be one of {sorted(valid_cameras)}"
                )
            u = _require_finite_number(pt.get("u"), f"points[{idx}].u")
            v = _require_finite_number(pt.get("v"), f"points[{idx}].v")
            if not (0.0 <= u <= 1000.0 and 0.0 <= v <= 1000.0):
                raise InvalidAction(
                    f"points[{idx}] (u={u}, v={v}) must be within [0, 1000]"
                )
            points.append(
                {
                    "label": str(pt.get("label", "")),
                    "camera": cam,
                    "u": u,
                    "v": v,
                }
            )
        return {"tool": "pixel_to_3d", "points": points}

    if tool == "zoom_crop":
        cam = str(cmd.get("camera", "")).strip().lower()
        if cam not in valid_cameras:
            raise InvalidAction(
                f"zoom_crop.camera {cam!r} must be one of {sorted(valid_cameras)}"
            )
        bbox = cmd.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise InvalidAction(
                "zoom_crop.bbox must be a list of 4 numbers [u1, v1, u2, v2]"
            )
        coords = [
            _require_finite_number(val, f"zoom_crop.bbox[{i}]")
            for i, val in enumerate(bbox)
        ]
        return {"tool": "zoom_crop", "camera": cam, "bbox": coords}

    if emb == "robodojo":
        return _parse_robodojo_motion_command(tool, cmd)

    if tool == "move_to":
        parsed: dict[str, Any] = {"tool": "move_to"}
        parsed.update(
            _parse_arm_axes(
                cmd,
                ("x", "y", "z", "roll", "pitch", "yaw"),
                prefix="move_to",
                require_any=True,
            )
        )
        return parsed

    if tool == "move_delta":
        parsed = {"tool": "move_delta"}
        parsed.update(
            _parse_arm_axes(
                cmd,
                ("dx", "dy", "dz", "droll", "dpitch", "dyaw"),
                prefix="move_delta",
                require_any=False,
            )
        )
        return parsed

    # set_gripper
    state = str(cmd.get("state", "")).strip().lower()
    if state not in ("open", "close"):
        raise InvalidAction("set_gripper.state must be 'open' or 'close'")
    return {"tool": "set_gripper", "state": state}


def _parse_robodojo_motion_command(tool: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Parse and validate one dual-arm RoboDojo motion command."""
    if tool in ("move_to", "move_delta"):
        axes = (
            ("x", "y", "z", "roll", "pitch", "yaw")
            if tool == "move_to"
            else ("dx", "dy", "dz", "droll", "dpitch", "dyaw")
        )
        require_any = tool == "move_to"
        has_dual_dicts = any(
            arm in cmd and cmd[arm] is not None for arm in ROBODOJO_ARMS
        )
        if has_dual_dicts:
            parsed: dict[str, Any] = {"tool": tool}
            for arm in ROBODOJO_ARMS:
                if cmd.get(arm) is None:
                    continue
                if not isinstance(cmd[arm], dict):
                    raise InvalidAction(f"{tool}.{arm} must be an object")
                parsed[arm] = _parse_arm_axes(
                    cmd[arm],
                    axes,
                    prefix=f"{tool}.{arm}",
                    require_any=require_any,
                )
            return parsed
        arm_raw = str(cmd.get("arm", "")).strip().lower()
        if arm_raw not in ROBODOJO_ARMS:
            raise InvalidAction(
                f"{tool} for RoboDojo requires 'arm' in {list(ROBODOJO_ARMS)} "
                f"(or 'left'/'right' sub-objects), got {cmd.get('arm')!r}"
            )
        parsed = {"tool": tool, "arm": arm_raw}
        parsed.update(_parse_arm_axes(cmd, axes, prefix=tool, require_any=require_any))
        return parsed

    # set_gripper: supports {"tool": "set_gripper", "arm": "left"|"right"|"both", "state": "open"|"close"}
    # as well as dual-arm shorthand {"tool": "set_gripper", "left": "open", "right": "close"}.
    has_dual_states = any(arm in cmd and cmd[arm] is not None for arm in ROBODOJO_ARMS)
    if has_dual_states:
        parsed = {"tool": tool}
        for arm in ROBODOJO_ARMS:
            if cmd.get(arm) is None:
                continue
            state = str(cmd[arm]).strip().lower()
            if state not in ("open", "close"):
                raise InvalidAction(
                    f"set_gripper.{arm} must be 'open' or 'close', got {cmd[arm]!r}"
                )
            parsed[arm] = state
        return parsed

    arm_raw = str(cmd.get("arm", "")).strip().lower()
    if arm_raw not in (*ROBODOJO_ARMS, "both"):
        raise InvalidAction(
            f"set_gripper for RoboDojo requires 'arm' in ['left', 'right', 'both'], "
            f"got {cmd.get('arm')!r}"
        )
    state = str(cmd.get("state", "")).strip().lower()
    if state not in ("open", "close"):
        raise InvalidAction("set_gripper.state must be 'open' or 'close'")
    return {"tool": "set_gripper", "arm": arm_raw, "state": state}

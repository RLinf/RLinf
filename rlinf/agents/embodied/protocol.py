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

"""Text protocol for an embodied VLM policy: prompts, JSON actions, LIBERO schema."""

from __future__ import annotations

import json
import math
import re
from typing import Any

LIBERO_SCHEMA: dict[str, tuple[str, ...]] = {
    "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "gripper": ("width",),
}
ROBODOJO_SCHEMA: dict[str, tuple[str, ...]] = {
    "left_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "right_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
    "left_gripper": ("width",),
    "right_gripper": ("width",),
}
LIBERO_CAMERAS: tuple[str, ...] = ("agentview", "wrist")
ROBODOJO_CAMERAS: tuple[str, ...] = ("head", "left_wrist", "right_wrist")
STATE_DECIMALS: dict[str, int] = {
    "x": 1,
    "y": 1,
    "z": 1,
    "roll": 2,
    "pitch": 2,
    "yaw": 2,
    "width": 1,
}
TURN_REMINDER = (
    "The current camera frames follow. End your response with one json block "
    "containing the next action."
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


LIBERO_ENVIRONMENT = """- agentview: a fixed camera; the robot's base is at the top of its image, +x points toward the bottom of the image and +y toward its left.
- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, +x points toward the top of its image and +y toward its right.
- the episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet.
"""

ROBODOJO_ENVIRONMENT = """- head, left_wrist and right_wrist are the three cameras.
- left_arm and right_arm are the two arms. left_gripper and right_gripper are their grippers.
- the episode ends by itself as soon as the task is done: while observations keep coming, the task is not done yet.
"""

_SYSTEM_TEMPLATE = """You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

```json
<action>
```

{environment}## TASK

{instruction}
"""


class InvalidAction(ValueError):
    """A JSON block that is not an action for the active schema."""


def system_prompt(instruction: str, schema: dict[str, tuple[str, ...]]) -> str:
    """Return the system prompt for one embodiment and task instruction."""
    if schema == ROBODOJO_SCHEMA:
        environment = f"## ENVIRONMENT\n\n{ROBODOJO_ENVIRONMENT}\n"
    else:
        environment = f"## ENVIRONMENT\n\n{LIBERO_ENVIRONMENT}\n"
    return _SYSTEM_TEMPLATE.replace("{environment}", environment).replace(
        "{instruction}", instruction
    )


def cameras_for_schema(schema: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Return ordered camera names matching PEAR's EnvironmentTool.CAMERAS."""
    if schema == ROBODOJO_SCHEMA:
        return ROBODOJO_CAMERAS
    return LIBERO_CAMERAS


def round_state(
    state: dict[str, dict[str, float]],
    decimals: dict[str, int] | None = None,
) -> dict[str, dict[str, float]]:
    """Round state values to PEAR's display precision, avoiding -0.0 and fp32 drift."""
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


def turn_text(state: dict[str, dict[str, float]]) -> str:
    """Return the user-turn text that precedes the camera frames."""
    return json.dumps(round_state(state)) + "\n\n" + TURN_REMINDER


def build_user_content(
    state: dict[str, dict[str, float]],
    images: list[Any],
    cameras: tuple[str, ...] | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build PEAR-format user content: JSON state + reminder, then ``[camera]`` + frame."""
    camera_names = LIBERO_CAMERAS if cameras is None else tuple(cameras)
    if len(images) != len(camera_names):
        raise ValueError(
            f"Expected {len(camera_names)} images for cameras {camera_names}, "
            f"got {len(images)}"
        )
    blocks: list[dict[str, Any]] = [{"type": "text", "text": turn_text(state)}]
    for name, image in zip(camera_names, images):
        blocks.append({"type": "text", "text": f"[{name}]"})
        blocks.append({"type": "image", "image": image})
    return blocks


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


def check_action(action: Any, schema: dict[str, tuple[str, ...]]) -> None:
    """Raise InvalidAction unless every schema quantity is a finite number."""
    if not isinstance(action, dict) or set(action) != set(schema):
        raise InvalidAction(
            f"the json block must map exactly the parts {', '.join(schema)}"
        )
    for part, quantities in schema.items():
        values = action[part]
        if not isinstance(values, dict) or set(values) != set(quantities):
            raise InvalidAction(f"{part} must give exactly {', '.join(quantities)}")
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidAction(f"{part}.{name} must be a finite number")
            if not math.isfinite(float(value)):
                raise InvalidAction(f"{part}.{name} must be a finite number")


def parse_action(
    text: str, schema: dict[str, tuple[str, ...]] | None = None
) -> dict[str, Any]:
    """Parse and validate one JSON macro action."""
    schema = LIBERO_SCHEMA if schema is None else schema
    action = extract_json_block(text)
    check_action(action, schema)
    return action


# ---------------------------------------------------------------------------
# Embodied v2 protocol: unified JSON tool-dispatch + structured feedback
# ---------------------------------------------------------------------------

PROTOCOL_VERSIONS: tuple[str, ...] = ("pear_v1", "embodied_v2")
V2_ACTION_TOOLS: tuple[str, ...] = ("move_to", "move_delta", "set_gripper")
V2_QUERY_TOOLS: tuple[str, ...] = ("pixel_to_3d", "zoom_crop")
V2_TURN_REMINDER = (
    "The current camera frames follow. End your response with one fenced json block "
    "containing the next tool call."
)


def draw_coord_ruler(
    rgb: Any,
    *,
    u_min: float = 0.0,
    u_max: float = 1000.0,
    v_min: float = 0.0,
    v_max: float = 1000.0,
) -> Any:
    """Overlay a lightweight 0..1000 border coordinate ruler on an RGB image."""
    import numpy as np
    from PIL import Image, ImageDraw

    pil = (
        rgb.convert("RGB")
        if isinstance(rgb, Image.Image)
        else Image.fromarray(rgb).convert("RGB")
    )
    w, h = pil.size
    draw = ImageDraw.Draw(pil, "RGBA")
    draw.rectangle([0, 0, w, 14], fill=(0, 0, 0, 150))
    draw.rectangle([0, 14, 24, h], fill=(0, 0, 0, 150))

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = int(round(frac * (w - 1)))
        u_val = int(round(u_min + frac * (u_max - u_min)))
        draw.line([(x, 0), (x, 18)], fill=(255, 255, 0, 230), width=1)
        tx = min(max(x + 2, 2), w - 28)
        draw.text((tx, 2), str(u_val), fill=(255, 255, 0, 255))

        y = int(round(frac * (h - 1)))
        v_val = int(round(v_min + frac * (v_max - v_min)))
        draw.line([(0, y), (26, y)], fill=(255, 255, 0, 230), width=1)
        ty = min(max(y + 2, 16), h - 12)
        draw.text((2, ty), str(v_val), fill=(255, 255, 0, 255))

    for frac in (0.25, 0.5, 0.75):
        x = int(round(frac * (w - 1)))
        y = int(round(frac * (h - 1)))
        draw.line([(x, h - 8), (x, h - 1)], fill=(255, 255, 0, 200), width=1)
        draw.line([(w - 8, y), (w - 1, y)], fill=(255, 255, 0, 200), width=1)

    return np.asarray(pil, dtype=np.uint8)


def system_prompt_v2(
    instruction: str,
    *,
    enable_depth_tools: bool = True,
    enable_zoom_crop: bool = False,
    overlay_coord_ruler: bool = True,
) -> str:
    """Return the embodied v2 system prompt with explicit coordinates and tool schema."""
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


def build_v2_user_content(
    state: dict[str, dict[str, float]],
    images: list[Any],
    cameras: tuple[str, ...] | list[str] | None = None,
    *,
    feedback: dict[str, Any] | None = None,
    budget_left_pct: int | None = None,
) -> list[dict[str, Any]]:
    """Build embodied v2 observation turn content: state + feedback JSON, then frames."""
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
        {"type": "text", "text": json.dumps(header) + "\n\n" + V2_TURN_REMINDER}
    ]
    for name, image in zip(camera_names, images):
        blocks.append({"type": "text", "text": f"[{name}]"})
        blocks.append({"type": "image", "image": image})
    return blocks


def build_v2_tool_reply_content(
    payload: dict[str, Any],
    images: list[Any] | None = None,
    image_label: str = "zoom_crop",
) -> list[dict[str, Any]]:
    """Build an embodied v2 query-tool reply (text-only or single zoomed image)."""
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


def parse_v2_command(
    text: str,
    *,
    enable_depth_tools: bool = True,
    enable_zoom_crop: bool = False,
    cameras: tuple[str, ...] = LIBERO_CAMERAS,
) -> dict[str, Any]:
    """Parse and strictly validate one embodied v2 JSON tool command."""
    cmd = extract_json_block(text)
    if "tool" not in cmd or not isinstance(cmd["tool"], str):
        raise InvalidAction("the json block must contain a string 'tool' field")

    tool = cmd["tool"].strip()
    allowed = set(V2_ACTION_TOOLS)
    if enable_depth_tools:
        allowed.add("pixel_to_3d")
    if enable_zoom_crop:
        allowed.add("zoom_crop")
    if tool not in allowed:
        raise InvalidAction(
            f"unsupported tool {tool!r}; allowed: {', '.join(sorted(allowed))}"
        )

    valid_cameras = {c.lower() for c in cameras}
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

    if tool == "move_to":
        parsed: dict[str, Any] = {"tool": "move_to"}
        has_axis = False
        for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
            if cmd.get(axis) is not None:
                parsed[axis] = _require_finite_number(cmd[axis], f"move_to.{axis}")
                has_axis = True
        if not has_axis:
            raise InvalidAction(
                "move_to requires at least one axis (x/y/z/roll/pitch/yaw)"
            )
        return parsed

    if tool == "move_delta":
        parsed = {"tool": "move_delta"}
        for axis in ("dx", "dy", "dz", "droll", "dpitch", "dyaw"):
            if cmd.get(axis) is not None:
                parsed[axis] = _require_finite_number(cmd[axis], f"move_delta.{axis}")
        return parsed

    # set_gripper
    state = str(cmd.get("state", "")).strip().lower()
    if state not in ("open", "close"):
        raise InvalidAction("set_gripper.state must be 'open' or 'close'")
    return {"tool": "set_gripper", "state": state}

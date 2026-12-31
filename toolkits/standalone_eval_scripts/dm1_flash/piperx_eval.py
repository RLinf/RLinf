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

"""Compare DM1-Flash OpenPI predictions with a direct PiperX checkpoint run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

_ACTION_SHAPE = (50, 14)
_ATOL = 1e-5


def load_observation(checkpoint: Path) -> dict[str, object]:
    """Load the synthetic three-camera PiperX joint observation in OpenPI order."""
    from PIL import Image

    example = checkpoint / "examples" / "piperx"
    images = {}
    for key, name in (
        ("head", "head"),
        ("left_wrist", "left"),
        ("right_wrist", "right"),
    ):
        with Image.open(example / f"{name}.png") as image:
            if image.size != (640, 480):
                raise ValueError(f"Expected a 640x480 {key} image, got {image.size}")
            images[key] = np.array(image.convert("RGB"))

    state = np.asarray(
        json.loads((example / "states.json").read_text()), dtype=np.float64
    )
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f"Expected 14 finite PiperX joint state values, got {state!r}")
    _check_openings(state)
    return {
        "images": images,
        "state": state,
        "state_space": "joint",
        "prompt": "pick up the blue block",
        "seed": 42,
    }


def _check_openings(values: np.ndarray) -> None:
    openings = values[..., [6, 13]]
    if np.any((openings < 0) | (openings > 0.07)):
        raise ValueError("Expected left and right gripper openings in [0, 0.07] metres")


def _validate_actions(actions: np.ndarray) -> None:
    if actions.shape != _ACTION_SHAPE or actions.dtype != np.float32:
        raise ValueError(
            f"Expected float32 {_ACTION_SHAPE} TCP targets, got {actions.dtype} {actions.shape}"
        )
    if not np.isfinite(actions).all():
        raise ValueError("Expected finite TCP targets, found NaN or infinity")
    _check_openings(actions)


def compare_actions(reference: np.ndarray, actions: np.ndarray) -> float:
    """Check all absolute TCP targets and return the largest absolute error."""
    _validate_actions(reference)
    _validate_actions(actions)
    errors = np.abs(reference - actions)
    step, column = np.unravel_index(errors.argmax(), errors.shape)
    maximum = float(errors[step, column])
    if maximum > _ATOL:
        arm = "left" if column < 7 else "right"
        field = (
            "x (m)",
            "y (m)",
            "z (m)",
            "rx (rad)",
            "ry (rad)",
            "rz (rad)",
            "opening (m)",
        )[column % 7]
        raise ValueError(
            f"{np.count_nonzero(errors > _ATOL)}/{errors.size} TCP values differ by more than {_ATOL}. "
            f"Largest error at step {step}, {arm} {field}: expected {reference[step, column]}, "
            f"got {actions[step, column]}"
        )
    return maximum


def replay(
    policy: WebsocketClientPolicy, observation: dict[str, object], reference: np.ndarray
) -> float:
    """Check the OpenPI handshake, unsupported modes and two seeded replays."""
    metadata = policy.get_server_metadata()
    if (
        metadata.get("action_horizon"),
        metadata.get("action_dim"),
    ) != _ACTION_SHAPE or metadata.get("supported_modes") != ["no_cot"]:
        raise ValueError(
            f"Expected a no_cot PiperX policy with shape {_ACTION_SHAPE}, got {metadata!r}"
        )
    for request in ({"mode": "cot"}, {"enable_cot": True}):
        rejected = policy.infer({**observation, **request})
        if (
            not isinstance(rejected, dict)
            or rejected.get("type") != "error"
            or "actions" in rejected
        ):
            raise ValueError(f"Expected an OpenPI error without actions for {request}")

    first = np.asarray(policy.infer(observation.copy()))
    second = np.asarray(policy.infer(observation.copy()))
    maximum = max(compare_actions(reference, first), compare_actions(reference, second))
    compare_actions(first, second)
    return maximum


def _direct_actions(checkpoint: Path, device: str) -> np.ndarray:
    import torch
    from vllm_omni.diffusion.models.dm1_flash.model import DM1Flash, sample_noise
    from vllm_omni.diffusion.models.dm1_flash.processor import Processor, restore_tcp

    observation = load_observation(checkpoint)
    processor = Processor(checkpoint)
    prompt, images, anchor = processor.prepare(observation)
    model = DM1Flash.from_checkpoint(checkpoint, torch.device(device))
    raw = model(prompt, images, sample_noise(observation["seed"]))
    return restore_tcp(raw.cpu().numpy(), anchor, processor.limits)


def main() -> None:
    """Write a local reference or check served and saved TCP targets against it."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    direct = commands.add_parser(
        "reference", help="Run the checkpoint once without the server"
    )
    direct.add_argument("--checkpoint", type=Path, required=True)
    direct.add_argument(
        "--device", required=True, help="PyTorch device for the reference run"
    )
    direct.add_argument(
        "--output", type=Path, required=True, help="New reference .npy file"
    )
    live = commands.add_parser(
        "replay", help="Replay the synthetic example through OpenPI"
    )
    live.add_argument("--checkpoint", type=Path, required=True)
    live.add_argument("--endpoint", required=True, help="OpenPI WebSocket URL")
    saved = commands.add_parser("compare", help="Compare two saved .npy files on CPU")
    saved.add_argument("--actions", type=Path, required=True)
    for command in (live, saved):
        command.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "reference":
        actions = _direct_actions(args.checkpoint, args.device)
        _validate_actions(actions)
        with args.output.open("xb") as output:
            np.save(output, actions, allow_pickle=False)
        return

    reference = np.load(args.reference, allow_pickle=False)
    if args.command == "compare":
        maximum = compare_actions(reference, np.load(args.actions, allow_pickle=False))
    else:
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        observation = load_observation(args.checkpoint)
        maximum = replay(
            WebsocketClientPolicy(host=args.endpoint), observation, reference
        )
    sys.stdout.write(
        f"Matched {reference.size} TCP values. Maximum absolute error {maximum:.8g}\n"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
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

"""Run LingBot-VLA 2.0 on live R2 observations without commanding the robot.

The robot is connected for its cameras and state only: no reset, no step, so
nothing moves unless ``--execute`` is passed. Each round prints how far the
predicted chunk would take every joint from where it is, and saves the chunk
for inspection.

Example::

    python -m toolkits.realworld_check.test_r2_lingbotvlav2 --rounds 5 \\
        --task "pick up the cup"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rlinf.models.embodiment.lingbotvlav2.policies import (
    RobotConfigSchema,
    RobotIOAdapter,
)
from rlinf.models.embodiment.lingbotvlav2.utils import load_lingbotvlav2_model_config

_MODEL_CONFIG = Path("examples/embodiment/config/model/lingbotvlav2_r2.yaml")
_DEFAULT_OUT = Path("logs/lingbotvlav2_dry_run")


def _joint_labels(active_arms: tuple[str, ...]) -> list[str]:
    labels: list[str] = []
    for side in active_arms:
        prefix = "L" if side == "left" else "R"
        labels.extend(f"{prefix}{i}" for i in range(1, 8))
    return labels


def _env_obs(obs: dict, task: str, io_adapter: RobotIOAdapter) -> dict:
    """Batch one R2 observation via the policy's configured :class:`RobotIOAdapter`."""
    state = obs["state"]
    states = np.concatenate([np.asarray(state[k], np.float32) for k in sorted(state)])
    return {
        "states": torch.from_numpy(states)[None],
        **io_adapter.pack_named_frames(obs["frames"]),
        "task_descriptions": [task],
    }


def _execute_chunk(
    env: Any,
    chunk: np.ndarray,
    ticks: int,
    *,
    initial_q: np.ndarray,
    schema: RobotConfigSchema,
) -> None:
    """Send the first ``ticks`` steps of a chunk with any base channels held at zero.

    The env clips each arm target to ``policy_max_joint_step`` from the
    measured joints, the bound the formal evaluation uses too.
    """
    before = np.asarray(initial_q, np.float32).copy()
    has_effector = "action.effector.position" in schema.action_slices
    for i in range(min(ticks, len(chunk))):
        action = chunk[i].astype(np.float32).copy()
        action[schema.decoded_action_dim :] = 0.0
        obs, *_ = env.step(action)
        after = np.asarray(obs["state"]["arm_joint_position"], np.float32)
        ee_note = ""
        if has_effector:
            eff = np.asarray(
                schema.extract_action_feature(action, "action.effector.position")
            ).reshape(-1)
            ee_note = ", effector=" + " ".join(f"{val:.2f}" for val in eff)
        print(
            f"    tick {i + 1}: measured move {np.abs(after - before).max():.3f} rad"
            f"{ee_note}"
        )
        before = after


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-config", type=Path, default=_MODEL_CONFIG)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--robot-config", type=Path, default=None)
    parser.add_argument("--training-config", type=Path, default=None)
    parser.add_argument("--stats", type=Path, default=None)
    parser.add_argument(
        "--zero-noise",
        action="store_true",
        help="Start flow-ODE denoising from deterministic zeros during evaluation.",
    )
    parser.add_argument("--task", default="pick up the cube and place into the bowl")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send the command to the robot; otherwise only print and save it.",
    )
    parser.add_argument(
        "--max-step",
        type=float,
        default=0.02,
        help="Largest joint move per tick, in rad, when executing.",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=10,
        help="Ticks to execute per predicted chunk.",
    )
    parser.add_argument(
        "--step-hz",
        type=float,
        default=10.0,
        help="Control rate while executing.",
    )
    args = parser.parse_args()

    from rlinf.envs.real.r2 import R2ReachEnv
    from rlinf.models.embodiment.lingbotvlav2 import get_model
    from rlinf.robotics import R2Config, RobotInfo

    cfg = load_lingbotvlav2_model_config(
        args.model_config,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        stats_path=args.stats,
        robot_config_path=args.robot_config,
        training_config_path=args.training_config,
        zero_noise=bool(args.zero_noise),
    )
    t0 = time.monotonic()
    model = get_model(cfg, torch_dtype=torch.bfloat16)
    if args.ckpt is not None:
        state = torch.load(
            str(args.ckpt.expanduser()),
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        model.load_state_dict(state, strict=True)
    model = model.to(args.device).eval()
    load_elapsed = time.monotonic() - t0

    io_adapter = model.io_adapter
    schema = io_adapter.schema
    vla_cfg = cfg.lingbotvlav2
    enable_base = bool(vla_cfg.get("enable_base", True))
    end_effector_type = str(vla_cfg.get("end_effector_type", "gripper"))
    active_arms = tuple(str(s) for s in vla_cfg.get("active_arms", ("left", "right")))
    cameras = list(
        io_adapter.camera_names
        if io_adapter.camera_names is not None
        else ("head", "wrist_left", "wrist_right")[: len(schema.camera_columns)]
    )
    joints = _joint_labels(active_arms)

    hw = R2Config(
        enable_base=enable_base,
        end_effector_type=end_effector_type,
        cameras=cameras,
    )
    env = R2ReachEnv(
        {
            "enable_camera_player": False,
            "reset_on_init": False,
            "active_arms": list(active_arms),
            "camera_image_size": [model.image_size, model.image_size],
            "camera_center_crop": False,
            "policy_max_joint_step": args.max_step,
            "step_frequency": args.step_hz,
        },
        robot_info=RobotInfo(type="R2", model=hw.hardware_model("R2"), config=hw),
    )
    try:
        print(
            f"Model loaded in {load_elapsed:.1f} s. "
            + (
                f"Executing {args.ticks} ticks per chunk at {args.step_hz:g} Hz, "
                f"at most {args.max_step} rad per tick."
                if args.execute
                else "The robot will not move."
            )
        )
        args.out.mkdir(parents=True, exist_ok=True)
        np.set_printoptions(precision=3, suppress=True, linewidth=150)
        for r in range(args.rounds):
            obs = env._get_observation()
            batch = _env_obs(obs, args.task, io_adapter)
            t0 = time.monotonic()
            actions, _ = model.predict_action_batch(batch, mode="eval")
            dt = time.monotonic() - t0
            chunk = actions[0].float().cpu().numpy()
            q = np.asarray(obs["state"]["arm_joint_position"], np.float32)
            arm = np.asarray(
                schema.extract_action_feature(chunk, "action.arm.position"), np.float32
            )
            delta = arm - q
            print(
                f"\n=== round {r + 1}/{args.rounds}: inference {dt:.2f} s, chunk {chunk.shape}"
            )
            print("joint          ", "  ".join(f"{j:>6}" for j in joints))
            print("current q      ", q)
            print("step-1 delta   ", delta[0])
            print("max |delta|    ", np.abs(delta).max(0))
            grip = np.asarray(
                obs["state"].get("gripper_position", np.zeros(0, np.float32)),
                np.float32,
            )
            if "action.effector.position" in schema.action_slices:
                pred_eff = np.asarray(
                    schema.extract_action_feature(chunk[0], "action.effector.position"),
                    np.float32,
                )
                print(f"effector now {grip}, predicted step-1 {pred_eff}")
            if enable_base and chunk.shape[-1] > schema.decoded_action_dim:
                print(f"base velocity (padded) {chunk[0, schema.decoded_action_dim :]}")
            print(
                f"largest move in chunk: {np.abs(delta).max():.3f} rad on "
                f"{joints[int(np.abs(delta).max(0).argmax())]}"
            )
            np.savez(
                args.out / f"round_{r + 1:02d}.npz",
                chunk=chunk,
                q=q,
                grip=grip,
                state=batch["states"][0].numpy(),
                task=args.task,
            )
            if args.execute:
                _execute_chunk(env, chunk, args.ticks, initial_q=q, schema=schema)
            elif r + 1 < args.rounds and args.interval > 0:
                time.sleep(args.interval)
        print(f"\nSaved chunks to {args.out}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

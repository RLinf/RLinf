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
nothing moves. Each round prints how far the predicted chunk would take every
joint from where it is, and saves the chunk for inspection.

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
from omegaconf import OmegaConf

_MODEL_CONFIG = Path("examples/embodiment/config/model/lingbotvlav2_r2.yaml")
_DEFAULT_OUT = Path("logs/lingbotvlav2_dry_run")
_JOINTS = [f"L{i}" for i in range(1, 8)] + [f"R{i}" for i in range(1, 8)]


def _model_config(path: Path):
    """Resolve the model YAML and its ``defaults`` parent without Hydra."""
    cfg = OmegaConf.load(path)
    parents = [d for d in cfg.pop("defaults", []) if d != "_self_"]
    merged = OmegaConf.create()
    for parent in parents:
        merged = OmegaConf.merge(merged, OmegaConf.load(path.parent / f"{parent}.yaml"))
    return OmegaConf.merge(merged, cfg)


def _env_obs(obs: dict, task: str, main: str, wrists: list[str]) -> dict:
    """Batch one R2 observation the way the real-world env wrapper does."""
    state = obs["state"]
    states = np.concatenate([np.asarray(state[k], np.float32) for k in sorted(state)])
    frames = obs["frames"]
    return {
        "states": torch.from_numpy(states)[None],
        "main_images": torch.from_numpy(np.asarray(frames[main]))[None],
        "extra_view_images": torch.from_numpy(
            np.stack([np.asarray(frames[w]) for w in wrists])
        )[None],
        "task_descriptions": [task],
    }


def _execute_chunk(env: Any, chunk: np.ndarray, ticks: int) -> None:
    """Send the first ``ticks`` steps of a chunk with the base held at zero.

    The env clips each arm target to ``policy_max_joint_step`` from the
    measured joints, the bound the formal evaluation uses too.
    """
    for i in range(min(ticks, len(chunk))):
        before = np.asarray(
            env._get_observation()["state"]["arm_joint_position"], np.float32
        )
        action = chunk[i].astype(np.float32).copy()
        action[16:] = 0.0
        obs, *_ = env.step(action)
        after = np.asarray(obs["state"]["arm_joint_position"], np.float32)
        print(
            f"    tick {i + 1}: measured move {np.abs(after - before).max():.3f} rad, "
            f"gripper L={action[7]:.2f} R={action[15]:.2f}"
        )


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

    cameras = ["head", "wrist_left", "wrist_right"]
    hw = R2Config(enable_base=True, end_effector_type="gripper", cameras=cameras)
    env = R2ReachEnv(
        {
            "enable_camera_player": False,
            "reset_on_init": False,
            "policy_max_joint_step": args.max_step,
            "step_frequency": args.step_hz,
        },
        robot_info=RobotInfo(type="R2", model=hw.hardware_model("R2"), config=hw),
    )
    try:
        cfg = _model_config(args.model_config)
        if args.model_path is not None:
            cfg.model_path = str(args.model_path)
        if args.tokenizer_path is not None:
            cfg.tokenizer_path = str(args.tokenizer_path)
        if args.robot_config is not None:
            cfg.lingbotvlav2.robot_config_path = str(args.robot_config)
        if args.training_config is not None:
            cfg.lingbotvlav2.training_config_path = str(args.training_config)
        if args.stats is not None:
            cfg.lingbotvlav2.stats_path = str(args.stats)
        if args.zero_noise:
            cfg.lingbotvlav2.eval_zero_noise = True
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
        print(
            f"Model loaded in {time.monotonic() - t0:.1f} s. "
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
            batch = _env_obs(obs, args.task, "head", sorted(cameras[1:]))
            t0 = time.monotonic()
            actions, _ = model.predict_action_batch(batch, mode="eval")
            dt = time.monotonic() - t0
            chunk = actions[0].numpy()  # [horizon, 19]
            q = np.asarray(obs["state"]["arm_joint_position"], np.float32)
            grip = np.asarray(obs["state"]["gripper_position"], np.float32)
            arm = np.concatenate([chunk[:, 0:7], chunk[:, 8:15]], axis=1)
            delta = arm - q
            print(
                f"\n=== round {r + 1}/{args.rounds}: inference {dt:.2f} s, chunk {chunk.shape}"
            )
            print("joint          ", "  ".join(f"{j:>6}" for j in _JOINTS))
            print("current q      ", q)
            print("step-1 delta   ", delta[0])
            print("max |delta|    ", np.abs(delta).max(0))
            print(
                f"grippers now {grip}, predicted step-1 L={chunk[0, 7]:.3f} R={chunk[0, 15]:.3f}"
            )
            print(f"base velocity (padded) {chunk[0, 16:]}")
            print(
                f"largest move in chunk: {np.abs(delta).max():.3f} rad on {_JOINTS[int(np.abs(delta).max(0).argmax())]}"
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
                _execute_chunk(env, chunk, args.ticks)
            elif r + 1 < args.rounds and args.interval > 0:
                time.sleep(args.interval)
        print(f"\nSaved chunks to {args.out}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

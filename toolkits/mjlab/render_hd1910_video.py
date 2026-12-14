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

"""Render a 3-scenario MuJoCo evaluation preview MP4 for an HD-1910 Microduck checkpoint."""

from __future__ import annotations

import argparse
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco
import numpy as np

from rlinf.envs.sim.mjlab.tasks.microduck_hd1910 import HD1910_ACTUATORS
from toolkits.mjlab._hd1910_sim import (
    build_hd1910_model,
    load_hd1910_actor,
    reset_hd1910_data,
    step_hd1910_policy,
)
from toolkits.mjlab.export_onnx import DeterministicActorExport


def render_clip(
    m: mujoco.MjModel,
    renderer: mujoco.Renderer,
    sess: DeterministicActorExport,
    cmd: list[float],
    duration: float = 8.0,
    pushes: dict[int, tuple[float, float]] | None = None,
    azimuth: float = 130.0,
    kp: float = float(HD1910_ACTUATORS.stiffness),
    kd: float = float(HD1910_ACTUATORS.damping),
    delay_substeps: int = 10,
) -> list[np.ndarray]:
    d, default_q, q_adrs, v_adrs = reset_hd1910_data(m)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.55
    cam.elevation = -18.0
    cam.azimuth = azimuth

    last_action = np.zeros(14, dtype=np.float32)
    dq_delayed = np.zeros(14, dtype=np.float32)
    cmd_buf: deque[np.ndarray] = deque(
        [default_q.copy() for _ in range(delay_substeps + 1)],
        maxlen=delay_substeps + 1,
    )

    frames: list[np.ndarray] = []
    n_steps = int(duration * 50)
    for step in range(n_steps):
        if pushes and step in pushes:
            dvx, dvy = pushes[step]
            d.qvel[0] += dvx
            d.qvel[1] += dvy

        raw_act, dq_delayed, _ = step_hd1910_policy(
            m,
            d,
            sess,
            default_q,
            q_adrs,
            v_adrs,
            cmd,
            last_action,
            dq_delayed,
            cmd_buf,
            kp=kp,
            kd=kd,
        )
        last_action = raw_act.copy()

        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.11]
        renderer.update_scene(d, camera=cam)
        frames.append(renderer.render())
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Render a 3-scenario evaluation preview MP4 for HD-1910 Microduck."
    )
    ap.add_argument("--ckpt", required=True, help="Path to full_weights.pt checkpoint.")
    ap.add_argument("--out", required=True, help="Destination .mp4 path.")
    ap.add_argument(
        "--kp",
        type=float,
        default=float(HD1910_ACTUATORS.stiffness),
        help="Actuator stiffness (N*m/rad).",
    )
    ap.add_argument(
        "--kd",
        type=float,
        default=float(HD1910_ACTUATORS.damping),
        help="Actuator damping (N*m*s/rad).",
    )
    ap.add_argument(
        "--delay-substeps",
        type=int,
        default=10,
        help="Pure command delay in 5 ms physics substeps (default: 10 = 50 ms).",
    )
    args = ap.parse_args()

    m = build_hd1910_model(with_visuals=True)
    sess = load_hd1910_actor(args.ckpt)

    renderer = mujoco.Renderer(m, height=480, width=640)
    kw = {"kp": args.kp, "kd": args.kd, "delay_substeps": args.delay_substeps}
    all_frames: list[np.ndarray] = []

    print("Rendering Clip 1: STAND + Pushes (8s)...")
    all_frames.extend(
        render_clip(
            m,
            renderer,
            sess,
            [0.0, 0.0, 0.0],
            duration=8.0,
            pushes={100: (0.30, 0.0), 220: (-0.30, 0.0), 320: (0.0, 0.22)},
            azimuth=125.0,
            **kw,
        )
    )
    all_frames.extend([np.zeros((480, 640, 3), dtype=np.uint8)] * 15)

    print("Rendering Clip 2: WALK Forward vx=+0.20 (8s)...")
    all_frames.extend(
        render_clip(
            m, renderer, sess, [0.20, 0.0, 0.0], duration=8.0, azimuth=120.0, **kw
        )
    )
    all_frames.extend([np.zeros((480, 640, 3), dtype=np.uint8)] * 15)

    print("Rendering Clip 3: WALK + Turn (6s)...")
    all_frames.extend(
        render_clip(
            m, renderer, sess, [0.15, 0.0, 0.50], duration=6.0, azimuth=135.0, **kw
        )
    )

    renderer.close()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {len(all_frames)} frames @ 50fps to {out_path}...")
    imageio.mimsave(out_path, all_frames, fps=50, quality=8)
    print("Done!")


if __name__ == "__main__":
    main()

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

"""Standalone pure-MuJoCo closed-loop verifier for Microduck HD-1910 checkpoints.

Mirrors the exact 50 Hz deployment observation contract and loaded Feetech HD-1910
DC-motor actuator dynamics (stiffness, damping, torque-speed envelope, and command
delay) across standing, push-recovery, forward/backward walking, and turning tests.
"""

from __future__ import annotations

import argparse
import math
from collections import deque

import mujoco
import numpy as np
import torch

from rlinf.envs.sim.mjlab.tasks.microduck_hd1910 import (
    HD1910_ACTION_CLIP,
    HD1910_ACTION_SCALE,
    HD1910_ACTUATORS,
)
from toolkits.mjlab._hd1910_sim import (
    build_hd1910_model,
    load_hd1910_actor,
    quat_rotate_inv,
    reset_hd1910_data,
    step_hd1910_policy,
)
from toolkits.mjlab.export_onnx import DeterministicActorExport


def run_episode(
    m: mujoco.MjModel,
    sess: DeterministicActorExport,
    name: str,
    cmd: list[float],
    duration: float = 10.0,
    pushes: dict[int, tuple[float, float]] | None = None,
    kp: float = float(HD1910_ACTUATORS.stiffness),
    kd: float = float(HD1910_ACTUATORS.damping),
    delay_substeps: int = 10,
) -> None:
    d, default_q, q_adrs, v_adrs = reset_hd1910_data(m)
    last_action = np.zeros(14, dtype=np.float32)
    dq_delayed = np.zeros(14, dtype=np.float32)
    cmd_buf: deque[np.ndarray] = deque(
        [default_q.copy() for _ in range(delay_substeps + 1)],
        maxlen=delay_substeps + 1,
    )

    n_steps = int(duration * 50)
    vx_hist: list[float] = []
    vy_hist: list[float] = []
    wz_hist: list[float] = []
    tilt_hist: list[float] = []
    act_rate_hist: list[float] = []
    survived = n_steps

    for step in range(n_steps):
        if pushes and step in pushes:
            dvx, dvy = pushes[step]
            d.qvel[0] += dvx
            d.qvel[1] += dvy

        proj_g = quat_rotate_inv(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -proj_g[2]))))
        tilt_hist.append(tilt_deg)

        if tilt_deg > 60.0 or d.qpos[2] < 0.04:
            survived = step
            break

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
        act_rate_hist.append(float(np.linalg.norm(raw_act - last_action)))
        last_action = raw_act.copy()

        if step >= 50:
            vel_b = quat_rotate_inv(d.qpos[3:7], d.qvel[0:3])
            vx_hist.append(float(vel_b[0]))
            vy_hist.append(float(vel_b[1]))
            wz_hist.append(float(d.qvel[5]))

    dist_x = float(d.qpos[0])
    print(
        f"[{name:24s}] survived={survived:4d}/{n_steps} ({survived * 0.02:4.1f}s) | "
        f"x={dist_x:+5.2f}m | avg_v=({np.mean(vx_hist) if vx_hist else 0:+.2f},"
        f"{np.mean(vy_hist) if vy_hist else 0:+.2f},{np.mean(wz_hist) if wz_hist else 0:+.2f}) | "
        f"max_tilt={max(tilt_hist):4.1f}deg | act_dL2={np.mean(act_rate_hist):.2f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Verify an HD-1910 Microduck checkpoint in standalone MuJoCo."
    )
    ap.add_argument("--ckpt", required=True, help="Path to full_weights.pt checkpoint.")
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

    m = build_hd1910_model(with_visuals=False)
    sess = load_hd1910_actor(args.ckpt)

    print(
        f"=== Standalone MuJoCo Verification "
        f"(kp={args.kp}, kd={args.kd}, delay={args.delay_substeps * 5}ms): {args.ckpt} ==="
    )
    obs_up = np.zeros((1, 61), dtype=np.float32)
    obs_up[0, 5] = -1.0
    with torch.no_grad():
        u0 = np.degrees(
            HD1910_ACTION_SCALE
            * np.clip(
                sess(torch.from_numpy(obs_up))[0].numpy(),
                -HD1910_ACTION_CLIP,
                HD1910_ACTION_CLIP,
            )
        )
    print(
        f"Upright preload (deg): L_an={u0[4]:+.1f}, R_an={u0[13]:+.1f}, "
        f"max|u0|={np.max(np.abs(u0)):.1f}"
    )

    kw = {"kp": args.kp, "kd": args.kd, "delay_substeps": args.delay_substeps}
    run_episode(m, sess, "STAND (no push)", [0.0, 0.0, 0.0], duration=10.0, **kw)
    run_episode(
        m,
        sess,
        "STAND + Strong Push",
        [0.0, 0.0, 0.0],
        duration=12.0,
        pushes={
            100: (0.35, 0.0),
            250: (-0.35, 0.0),
            400: (0.0, 0.25),
            500: (0.38, 0.0),
        },
        **kw,
    )
    run_episode(m, sess, "WALK Fwd vx=+0.15", [0.15, 0.0, 0.0], duration=10.0, **kw)
    run_episode(m, sess, "WALK Fwd vx=+0.25", [0.25, 0.0, 0.0], duration=10.0, **kw)
    run_episode(m, sess, "WALK Bwd vx=-0.15", [-0.15, 0.0, 0.0], duration=10.0, **kw)
    run_episode(m, sess, "TURN Left wz=+0.60", [0.0, 0.0, 0.60], duration=10.0, **kw)


if __name__ == "__main__":
    main()

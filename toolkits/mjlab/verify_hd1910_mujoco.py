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
import re
from collections import deque

import mujoco
import numpy as np
import torch

from rlinf.envs.sim.mjlab.tasks.microduck_hd1910 import (
    HOME_FRAME_HD1910,
    get_hd1910_walk_spec,
)
from rlinf.models.embodiment.mlp_policy.mlp_policy import MLPPolicy
from toolkits.mjlab.export_onnx import DeterministicActorExport, _load_state_dict

JOINT_NAMES = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
]


def build_model() -> mujoco.MjModel:
    spec = get_hd1910_walk_spec()
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[10, 10, 0.1],
        friction=[1.0, 0.005, 0.0001],
    )
    for jn in JOINT_NAMES:
        act = spec.add_actuator()
        act.name = jn
        act.target = jn
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gainprm[0] = 1.0
        act.forcelimited = True
        act.forcerange = [-0.72, 0.72]

    tb = spec.body("trunk_base")
    if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in tb.joints):
        tb.add_freejoint()

    for g in spec.geoms:
        if g.name in ("left_foot_collision", "right_foot_collision"):
            g.condim = 3
            g.friction = [1.0, 0.005, 0.0001]

    m = spec.compile()
    m.opt.timestep = 0.005
    for jn in JOINT_NAMES:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        dof = m.jnt_dofadr[jid]
        m.dof_armature[dof] = 0.003
        m.dof_frictionloss[dof] = 0.022
        m.dof_damping[dof] = 0.030
    return m


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    qv = np.array([x, y, z])
    t = 2.0 * np.cross(qv, v)
    return v - w * t + np.cross(qv, t)


def run_episode(
    m: mujoco.MjModel,
    sess: DeterministicActorExport,
    name: str,
    cmd: list[float],
    duration: float = 10.0,
    pushes: dict[int, tuple[float, float]] | None = None,
    kp: float = 2.0,
    kd: float = 0.22,
    delay_substeps: int = 10,
) -> None:
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    default_q = np.zeros(14, dtype=np.float64)
    q_adrs, v_adrs = [], []
    for i, jn in enumerate(JOINT_NAMES):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        q_adrs.append(m.jnt_qposadr[jid])
        v_adrs.append(m.jnt_dofadr[jid])
        val = 0.0
        for pat, v in HOME_FRAME_HD1910.joint_pos.items():
            if re.match(pat, jn):
                val = v
                break
        default_q[i] = val
        d.qpos[q_adrs[-1]] = val
    d.qpos[2] = 0.119
    mujoco.mj_forward(m, d)

    last_action = np.zeros(14, dtype=np.float32)
    dq_delayed = np.zeros(14, dtype=np.float32)
    cmd_buf = deque(
        [default_q.copy() for _ in range(delay_substeps + 1)],
        maxlen=delay_substeps + 1,
    )

    n_steps = int(duration * 50)
    vx_hist, vy_hist, wz_hist, tilt_hist, act_rate_hist = [], [], [], [], []
    survived = n_steps

    for step in range(n_steps):
        if pushes and step in pushes:
            dvx, dvy = pushes[step]
            d.qvel[0] += dvx
            d.qvel[1] += dvy

        q_cur = np.array([d.qpos[a] for a in q_adrs])
        dq_cur = np.array([d.qvel[a] for a in v_adrs])
        ang_vel_b = d.qvel[3:6].copy()
        proj_g = quat_rotate_inv(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -proj_g[2]))))
        tilt_hist.append(tilt_deg)

        if tilt_deg > 60.0 or d.qpos[2] < 0.04:
            survived = step
            break

        obs = np.zeros((1, 61), dtype=np.float32)
        obs[0, 0:3] = ang_vel_b
        obs[0, 3:6] = proj_g
        obs[0, 6:20] = q_cur - default_q
        obs[0, 20:34] = dq_delayed
        obs[0, 34:48] = last_action
        obs[0, 48:51] = cmd

        with torch.no_grad():
            raw_act = sess(torch.from_numpy(obs))[0].numpy().astype(np.float32)
        act_rate_hist.append(float(np.linalg.norm(raw_act - last_action)))
        last_action = raw_act.copy()
        target_q = default_q + 0.50 * np.clip(raw_act, -1.5, 1.5)
        dq_delayed = dq_cur.astype(np.float32)

        for _ in range(4):
            cmd_buf.append(target_q.copy())
            q_des = cmd_buf[0]
            q_now = np.array([d.qpos[a] for a in q_adrs])
            v_now = np.array([d.qvel[a] for a in v_adrs])
            tau = kp * (q_des - q_now) - kd * v_now
            tau_top = np.minimum(0.60, 0.72 * (1.0 - v_now / 6.5))
            tau_bot = np.maximum(-0.60, 0.72 * (-1.0 - v_now / 6.5))
            d.ctrl[:] = np.clip(tau, tau_bot, tau_top)
            mujoco.mj_step(m, d)

        if step >= 50:
            vel_b = quat_rotate_inv(d.qpos[3:7], d.qvel[0:3])
            vx_hist.append(vel_b[0])
            vy_hist.append(vel_b[1])
            wz_hist.append(d.qvel[5])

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
    ap.add_argument("--kp", type=float, default=2.0, help="Actuator stiffness (N*m/rad).")
    ap.add_argument("--kd", type=float, default=0.22, help="Actuator damping (N*m*s/rad).")
    ap.add_argument(
        "--delay-substeps",
        type=int,
        default=10,
        help="Pure command delay in 5 ms physics substeps (default: 10 = 50 ms).",
    )
    args = ap.parse_args()

    m = build_model()
    policy = MLPPolicy(
        obs_dim=61,
        action_dim=14,
        num_action_chunks=1,
        add_value_head=False,
        add_q_head=False,
        hidden_sizes=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        obs_norm_eps=1e-2,
    )
    sd = _load_state_dict(args.ckpt)
    actor_prefixes = ("actor_obs_normalizer.", "backbone.", "actor_mean.")
    policy.load_state_dict(
        {k: v for k, v in sd.items() if k.startswith(actor_prefixes)}, strict=False
    )
    sess = DeterministicActorExport(policy).to("cpu").eval()

    print(
        f"=== Standalone MuJoCo Verification "
        f"(kp={args.kp}, kd={args.kd}, delay={args.delay_substeps * 5}ms): {args.ckpt} ==="
    )
    obs_up = np.zeros((1, 61), dtype=np.float32)
    obs_up[0, 5] = -1.0
    with torch.no_grad():
        u0 = np.degrees(0.50 * np.clip(sess(torch.from_numpy(obs_up))[0].numpy(), -1.5, 1.5))
    print(
        f"Upright preload (deg): L_an={u0[4]:+.1f}, R_an={u0[13]:+.1f}, "
        f"max|u0|={np.max(np.abs(u0)):.1f}"
    )

    kw = dict(kp=args.kp, kd=args.kd, delay_substeps=args.delay_substeps)
    run_episode(m, sess, "STAND (no push)", [0.0, 0.0, 0.0], duration=10.0, **kw)
    run_episode(
        m,
        sess,
        "STAND + Strong Push",
        [0.0, 0.0, 0.0],
        duration=12.0,
        pushes={100: (0.35, 0.0), 250: (-0.35, 0.0), 400: (0.0, 0.25), 500: (0.38, 0.0)},
        **kw,
    )
    run_episode(m, sess, "WALK Fwd vx=+0.15", [0.15, 0.0, 0.0], duration=10.0, **kw)
    run_episode(m, sess, "WALK Fwd vx=+0.25", [0.25, 0.0, 0.0], duration=10.0, **kw)
    run_episode(m, sess, "WALK Bwd vx=-0.15", [-0.15, 0.0, 0.0], duration=10.0, **kw)
    run_episode(m, sess, "TURN Left wz=+0.60", [0.0, 0.0, 0.60], duration=10.0, **kw)


if __name__ == "__main__":
    main()

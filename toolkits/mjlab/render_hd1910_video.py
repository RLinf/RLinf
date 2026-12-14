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
import re
from collections import deque

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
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
    tex = spec.add_texture()
    tex.name = "grid_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.85, 0.87, 0.90]
    tex.rgb2 = [0.68, 0.72, 0.78]
    tex.width = 512
    tex.height = 512
    mat = spec.add_material()
    mat.name = "grid_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid_tex"
    mat.texrepeat = [20, 20]
    mat.reflectance = 0.05

    g_floor = spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[10, 10, 0.1],
        friction=[1.0, 0.005, 0.0001],
    )
    g_floor.material = "grid_mat"

    light = spec.worldbody.add_light()
    light.pos = [0.5, -0.5, 2.0]
    light.dir = [-0.2, 0.2, -1.0]
    light.diffuse = [0.85, 0.85, 0.85]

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


def render_clip(
    m: mujoco.MjModel,
    renderer: mujoco.Renderer,
    sess: DeterministicActorExport,
    cmd: list[float],
    duration: float = 8.0,
    pushes: dict[int, tuple[float, float]] | None = None,
    azimuth: float = 130.0,
    kp: float = 2.0,
    kd: float = 0.22,
    delay_substeps: int = 10,
) -> list[np.ndarray]:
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

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.55
    cam.elevation = -18.0
    cam.azimuth = azimuth

    last_action = np.zeros(14, dtype=np.float32)
    dq_delayed = np.zeros(14, dtype=np.float32)
    cmd_buf = deque(
        [default_q.copy() for _ in range(delay_substeps + 1)],
        maxlen=delay_substeps + 1,
    )

    frames = []
    n_steps = int(duration * 50)
    for step in range(n_steps):
        if pushes and step in pushes:
            dvx, dvy = pushes[step]
            d.qvel[0] += dvx
            d.qvel[1] += dvy

        q_cur = np.array([d.qpos[a] for a in q_adrs])
        dq_cur = np.array([d.qvel[a] for a in v_adrs])
        ang_vel_b = d.qvel[3:6].copy()
        proj_g = quat_rotate_inv(d.qpos[3:7], np.array([0.0, 0.0, -1.0]))

        obs = np.zeros((1, 61), dtype=np.float32)
        obs[0, 0:3] = ang_vel_b
        obs[0, 3:6] = proj_g
        obs[0, 6:20] = q_cur - default_q
        obs[0, 20:34] = dq_delayed
        obs[0, 34:48] = last_action
        obs[0, 48:51] = cmd

        with torch.no_grad():
            raw_act = sess(torch.from_numpy(obs))[0].numpy().astype(np.float32)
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

    renderer = mujoco.Renderer(m, height=480, width=640)
    kw = dict(kp=args.kp, kd=args.kd, delay_substeps=args.delay_substeps)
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
        render_clip(m, renderer, sess, [0.20, 0.0, 0.0], duration=8.0, azimuth=120.0, **kw)
    )
    all_frames.extend([np.zeros((480, 640, 3), dtype=np.uint8)] * 15)

    print("Rendering Clip 3: WALK + Turn (6s)...")
    all_frames.extend(
        render_clip(m, renderer, sess, [0.15, 0.0, 0.50], duration=6.0, azimuth=135.0, **kw)
    )

    renderer.close()
    print(f"Writing {len(all_frames)} frames @ 50fps to {args.out}...")
    imageio.mimsave(args.out, all_frames, fps=50, quality=8)
    print("Done!")


if __name__ == "__main__":
    main()

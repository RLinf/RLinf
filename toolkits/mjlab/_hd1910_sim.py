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

"""Shared pure-MuJoCo simulation and checkpoint helpers for HD-1910 Microduck tools."""

from __future__ import annotations

import re
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import torch

from rlinf.envs.sim.mjlab.tasks.microduck_hd1910 import (
    HD1910_ACTION_CLIP,
    HD1910_ACTION_SCALE,
    HD1910_ACTUATORS,
    HOME_FRAME_HD1910,
    get_hd1910_walk_spec,
)
from toolkits.mjlab.export_onnx import (
    DeterministicActorExport,
    load_mlp_actor_checkpoint,
)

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


def load_hd1910_actor(ckpt_path: str | Path) -> DeterministicActorExport:
    """Load an HD-1910 deterministic actor with strict missing-key validation."""
    policy = load_mlp_actor_checkpoint(
        ckpt_path=ckpt_path,
        obs_dim=61,
        action_dim=14,
        hidden_sizes=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        obs_norm_eps=1e-2,
    )
    return DeterministicActorExport(policy).to("cpu").eval()


def build_hd1910_model(with_visuals: bool = False) -> mujoco.MjModel:
    """Compile a standalone MuJoCo model matching ``HD1910_ACTUATORS`` constants."""
    spec = get_hd1910_walk_spec()

    if with_visuals:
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
    if with_visuals:
        g_floor.material = "grid_mat"
        light = spec.worldbody.add_light()
        light.pos = [0.5, -0.5, 2.0]
        light.dir = [-0.2, 0.2, -1.0]
        light.diffuse = [0.85, 0.85, 0.85]

    sat_effort = float(HD1910_ACTUATORS.saturation_effort)
    for jn in JOINT_NAMES:
        act = spec.add_actuator()
        act.name = jn
        act.target = jn
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gainprm[0] = 1.0
        act.forcelimited = True
        act.forcerange = [-sat_effort, sat_effort]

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
        m.dof_armature[dof] = float(HD1910_ACTUATORS.armature)
        m.dof_frictionloss[dof] = float(HD1910_ACTUATORS.frictionloss)
        m.dof_damping[dof] = float(HD1910_ACTUATORS.viscous_damping)
    return m


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector ``v`` from world frame into body frame given quaternion ``[w, x, y, z]``."""
    w, x, y, z = q
    qv = np.array([x, y, z])
    t = 2.0 * np.cross(qv, v)
    return v - w * t + np.cross(qv, t)


def reset_hd1910_data(
    m: mujoco.MjModel,
) -> tuple[mujoco.MjData, np.ndarray, list[int], list[int]]:
    """Reset ``MjData`` to ``HOME_FRAME_HD1910`` and return ``(data, default_q, q_adrs, v_adrs)``."""
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    default_q = np.zeros(len(JOINT_NAMES), dtype=np.float64)
    q_adrs: list[int] = []
    v_adrs: list[int] = []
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
    return d, default_q, q_adrs, v_adrs


def step_hd1910_policy(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    sess: DeterministicActorExport,
    default_q: np.ndarray,
    q_adrs: list[int],
    v_adrs: list[int],
    cmd: list[float],
    last_action: np.ndarray,
    dq_delayed: np.ndarray,
    cmd_buf: deque[np.ndarray],
    kp: float,
    kd: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one 50 Hz policy inference + 4x 5 ms ``DcMotorActuator`` physics substeps."""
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
    target_q = default_q + HD1910_ACTION_SCALE * np.clip(
        raw_act, -HD1910_ACTION_CLIP, HD1910_ACTION_CLIP
    )

    effort_lim = float(HD1910_ACTUATORS.effort_limit)
    sat_effort = float(HD1910_ACTUATORS.saturation_effort)
    vel_lim = float(HD1910_ACTUATORS.velocity_limit)
    # Match mjlab DcMotorActuator._clip_effort velocity clamp so tau_top >= tau_bot always holds
    vel_at_effort_lim = vel_lim * (1.0 + effort_lim / sat_effort)

    for _ in range(4):
        cmd_buf.append(target_q.copy())
        q_des = cmd_buf[0]
        q_now = np.array([d.qpos[a] for a in q_adrs])
        v_now = np.array([d.qvel[a] for a in v_adrs])
        tau = kp * (q_des - q_now) - kd * v_now
        v_clamped = np.clip(v_now, -vel_at_effort_lim, vel_at_effort_lim)
        tau_top = np.minimum(effort_lim, sat_effort * (1.0 - v_clamped / vel_lim))
        tau_bot = np.maximum(-effort_lim, sat_effort * (-1.0 - v_clamped / vel_lim))
        d.ctrl[:] = np.clip(tau, tau_bot, tau_top)
        mujoco.mj_step(m, d)

    return raw_act, dq_cur.astype(np.float32), proj_g

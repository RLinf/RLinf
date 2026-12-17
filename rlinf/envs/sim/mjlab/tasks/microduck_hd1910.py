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

"""Custom Sim2Real MuJoCo task for Feetech HD-1910-C001 + Radxa Cubie A7Z Microduck.

This task adapts the upstream Dynamixel XL330 Microduck flat-velocity task to a
heavier (~987 g) Feetech HD-1910 serial-bus servo build powered by a Radxa Cubie A7Z
compute board and rear NP-F550 2S Li-ion battery:

1. Mass & COM alignment (``get_hd1910_walk_spec``):
   - Replaces XL330 BAM actuators with ``DcMotorActuatorCfg`` fitted to loaded
     50 Hz flight traces.
   - Aligns whole-body COM directly over the ``tr=+6 deg`` balanced foot center
     (``Sim COM X = +13.9 mm`` vs ``Foot geom X = +14.5 mm``) so the policy learns
     zero upright ankle preload and symmetric forward/backward push recovery.
   - Applies wide ``trunk_base`` + ``jaw_soft`` mass/inertia (``+/-20%``) and COM
     (``+/-25 mm``) domain randomization.
2. Balanced '<' bird-leg standing pose (``HOME_FRAME_HD1910``):
   - Standard 57.3 deg knee bend + 6 deg hip/ankle shift keeping feet flat on the
     ground, matching real-robot ``--com-trim 6.0``.
3. Loaded actuator dynamics & delay (``HD1910_ACTUATORS``):
   - ``kp=2.0, kd=0.22`` with ``delay_min_lag=7, delay_max_lag=13`` physics steps
     (35..65 ms pure delay -> 60..80 ms closed-loop lag) matching real non-oscillating
     soft hardware PD ``(Kp=12..14, Kd=55..60)`` at ``Torque_Limit=550``.
4. Smooth native action space & rock-still standing:
   - ``action_scale=0.50``, ``clip=(-1.5, 1.5)``, ``torque_l2=-0.02``,
     ``action_rate_l2`` curriculum ``-0.45 -> -1.80``, ``stand_still=-1.20``,
     ``standing_envs`` curriculum ``25% -> 40%``, and symmetric pushes ``+/-0.42 m/s``.
"""

from __future__ import annotations

import math
from copy import deepcopy

import mujoco
import torch
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab_microduck.robot.microduck_constants import (
    FULL_COLLISION,
    MICRODUCK_WALK_XML,
)
from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

# =============================================================================
# 1. HD-1910 + Cubie A7Z + NP-F550 Mass / COM Spec (~987 g nominal)
# =============================================================================
_LEG_BODIES = {
    "yaw2roll",
    "hip_l",
    "upper_leg_left",
    "leg",
    "ankle_left",
    "bearing_roll",
    "hip_l_2",
    "upper_leg_right",
    "leg_2",
    "ankle_right",
}
_HEAD_BODIES = {
    "neck",
    "neck_pitch",
    "yaw_roll_motion",
    "jaw_soft",
    "bottom_head_shell",
}


def get_hd1910_walk_spec() -> mujoco.MjSpec:
    """Load official ``robot_walk.xml``, strip XL330 XML actuators, and apply HD-1910 BOM mass/COM."""
    spec = mujoco.MjSpec.from_file(str(MICRODUCK_WALK_XML))

    for act in list(spec.actuators):
        spec.delete(act)

    for body in spec.bodies:
        if body.name == "trunk_base":
            scale = 0.290 / max(1e-6, float(body.mass))
            body.mass = 0.290
            # Align trunk + head whole-body COM X (+13.9 mm) directly onto the tr=+6 deg
            # balanced foot center (+14.5 mm) to avoid baked-in upright ankle preload.
            body.ipos = [0.010, 0.0, float(body.ipos[2])]
            body.inertia = [float(x) * scale for x in body.inertia]
        elif body.name in _LEG_BODIES:
            scale = 1.20
            body.mass = float(body.mass) * scale
            body.inertia = [float(x) * scale for x in body.inertia]
        elif body.name == "jaw_soft":
            # Forward head payload: Cubie A7Z + heatsink/fan + Lygion driver board + harness.
            scale = 1.45
            body.mass = float(body.mass) * scale
            body.ipos = [
                float(body.ipos[0]) + 0.033,
                float(body.ipos[1]),
                float(body.ipos[2]),
            ]
            body.inertia = [float(x) * scale for x in body.inertia]
        elif body.name in _HEAD_BODIES:
            scale = 1.25
            body.mass = float(body.mass) * scale
            body.inertia = [float(x) * scale for x in body.inertia]

    return spec


# =============================================================================
# 2. Pose B + tr=+6 deg Balanced '<' Bird-Leg Standing Pose (trunk_h = 118.2 mm)
#    Matches real-robot deployment --com-trim 6.0 exactly (feet flat on ground):
#      left_hip_pitch=-0.5626 (-32.23 deg), left_ankle=+0.5577 (+31.95 deg), right mirrored
# =============================================================================
_TRIM6_RAD = math.radians(6.0)
HOME_FRAME_HD1910 = EntityCfg.InitialStateCfg(
    joint_pos={
        r".*hip_yaw.*": 0.0,
        r".*left_hip_roll.*": -0.0873,  # -5.0 deg (flat sole)
        r".*right_hip_roll.*": 0.0873,  # +5.0 deg
        r".*left_hip_pitch.*": -0.4579 - _TRIM6_RAD,
        r".*right_hip_pitch.*": 0.4579 + _TRIM6_RAD,
        r".*left_knee.*": -0.0049,  # 57.3 deg knee bend
        r".*right_knee.*": 0.0049,
        r".*left_ankle.*": 0.4530 + _TRIM6_RAD,
        r".*right_ankle.*": -0.4530 - _TRIM6_RAD,
        r".*neck_pitch.*": math.radians(17.0),
        r".*head_pitch.*": math.radians(13.0),
        r".*head_yaw.*": 0.0,
        r".*head_roll.*": 0.0,
    },
    joint_vel={".*": 0.0},
)


# =============================================================================
# 3. Gentle Feetech HD-1910 Actuator (real-robot validated, zero overshoot)
#    Moderate stiffness (kp=3.5, kd=0.22) + 10..25 ms pure command delay (2..5
#    substeps at 5 ms dt) keeps raw policy action gains gentle so real hardware
#    with gearbox friction/backlash stays smooth under soft SRAM PD=(12, 60).
# =============================================================================
HD1910_ACTUATORS = DcMotorActuatorCfg(
    target_names_expr=(r"^(?!passive_).*",),
    stiffness=3.5,
    damping=0.22,
    effort_limit=0.72,
    saturation_effort=0.88,
    velocity_limit=6.5,
    armature=0.003,
    frictionloss=0.022,
    viscous_damping=0.030,
    delay_min_lag=2,
    delay_max_lag=5,
    delay_update_period=32,
)

HD1910_ACTION_SCALE = 0.50
HD1910_ACTION_CLIP = 1.50

MICRODUCK_HD1910_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_hd1910_walk_spec,
    init_state=HOME_FRAME_HD1910,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(HD1910_ACTUATORS,),
        soft_joint_pos_limit_factor=0.9,
    ),
)


# =============================================================================
# 4. Custom Posture, Torque Smoothness & Rock-Still Standing Rewards
# =============================================================================
def leg_pose_l2_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Non-saturating quadratic penalty keeping leg joints close to ``HOME_FRAME_HD1910``."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    q0 = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.mean((q - q0) ** 2, dim=-1)


def torque_l2_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize squared actuator torque to suppress high-frequency bang-bang chatter."""
    asset = env.scene[asset_cfg.name]
    tau = asset.data.actuator_force
    return torch.sum(tau**2, dim=-1)


def stand_still_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    command_threshold: float = 0.01,
) -> torch.Tensor:
    """Strongly encourage calm two-foot standing when commanded velocity is zero."""
    cmd = env.command_manager.get_command(command_name)
    is_standing = (
        torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2]) < command_threshold
    ).float()
    asset = env.scene[asset_cfg.name]
    dq = asset.data.joint_vel[:, asset_cfg.joint_ids]
    v_lin = asset.data.root_link_lin_vel_b[:, :2]
    wz = asset.data.root_link_ang_vel_b[:, 2]
    return is_standing * (
        0.15 * torch.mean(dq**2, dim=-1)
        + 4.0 * torch.sum(v_lin**2, dim=-1)
        + 1.0 * (wz**2)
    )


def make_microduck_hd1910_velocity_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create Microduck HD-1910 flat-terrain standing + omnidirectional walking env config."""
    cfg = make_microduck_velocity_env_cfg(play=play, rough=False)

    cfg.scene.entities = {"robot": MICRODUCK_HD1910_WALK_ROBOT_CFG}

    # Native smooth action scale (0.50 rad/unit) & hard clip (-1.5..1.5 -> +/-43 deg max delta)
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = HD1910_ACTION_SCALE
    joint_pos_action.clip = {".*": (-HD1910_ACTION_CLIP, HD1910_ACTION_CLIP)}

    # Remove XL330 BAM-specific events
    cfg.events.pop("expand_bam_friction_fields", None)
    cfg.events.pop("randomize_bam_friction", None)
    cfg.events.pop("randomize_joint_friction", None)

    # Spawn height matched to Pose B + tr=+6 deg (trunk_h = 118.2 mm)
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.118, 0.128)
    if "body_pose_tracking" in cfg.rewards:
        cfg.rewards["body_pose_tracking"].params["nominal_height"] = 0.117

    # === Posture + Torque Smoothness + Rock-Still Standing Rewards ===
    cfg.rewards["pose"].weight = 2.0
    cfg.rewards["pose"].params["std_standing"] = {
        r".*hip_yaw.*": 0.15,
        r".*hip_roll.*": 0.12,
        r".*hip_pitch.*": 0.20,
        r".*knee.*": 0.20,
        r".*ankle.*": 0.18,
    }
    cfg.rewards["pose"].params["std_walking"] = {
        r".*hip_yaw.*": 0.30,
        r".*hip_roll.*": 0.15,
        r".*hip_pitch.*": 0.40,
        r".*knee.*": 0.35,
        r".*ankle.*": 0.30,
    }
    cfg.rewards["pose"].params["std_running"] = cfg.rewards["pose"].params[
        "std_walking"
    ]

    # Tighter head tracking so head stays naturally steady without deployment hacks
    cfg.rewards["head_pose_tracking"].weight = 2.5
    cfg.rewards["head_pose_tracking"].params["std"] = 0.25

    leg_cfg = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_|.*neck.*|.*head.*).*",)
    )
    cfg.rewards["leg_pose_l2"] = RewardTermCfg(
        func=leg_pose_l2_penalty,
        weight=-0.45,
        params={"asset_cfg": leg_cfg},
    )
    cfg.rewards["torque_l2"] = RewardTermCfg(
        func=torque_l2_penalty,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.rewards["stand_still"] = RewardTermCfg(
        func=stand_still_penalty,
        weight=-1.20,
        params={
            "command_name": "twist",
            "asset_cfg": deepcopy(leg_cfg),
            "command_threshold": 0.01,
        },
    )

    # Clear upstream COM events/curricula and re-insert in explicit order so
    # pseudo_inertia (which resets body_ipos before applying its own offset) runs
    # BEFORE body_com_offset and is never overwritten on episode reset.
    cfg.events.pop("base_com", None)
    cfg.events.pop("randomize_com", None)
    cfg.events.pop("randomize_head_com", None)
    cfg.events.pop("randomize_mass_inertia", None)
    cfg.curriculum.pop("com_range", None)
    cfg.curriculum.pop("head_com_range", None)

    # Wide mass + inertia DR (+/-20% across trunk & head)
    _mi_lo, _mi_hi = 0.80, 1.20
    cfg.events["randomize_mass_inertia"] = EventTermCfg(
        func=dr.pseudo_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base", "jaw_soft")),
            "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
        },
    )
    # Wide COM randomization across BOTH trunk_base and jaw_soft (+/-25 mm each -> ~+/-14 mm whole-body COM)
    cfg.events["randomize_com_offset"] = EventTermCfg(
        func=dr.body_com_offset,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base", "jaw_soft")),
            "ranges": {0: (-0.025, 0.025), 1: (-0.012, 0.012), 2: (-0.015, 0.015)},
            "operation": "add",
        },
    )

    # Moderate DcMotorActuator DR around gentle kp=3.5 (covers PD=12..24 & battery 7.0..8.4 V)
    cfg.events["randomize_pd_gains"] = EventTermCfg(
        func=dr.pd_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "operation": "scale",
            "kp_range": (0.70, 1.30),
            "kd_range": (0.70, 1.40),
        },
    )
    cfg.events["randomize_effort_limits"] = EventTermCfg(
        func=dr.effort_limits,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "operation": "scale",
            "effort_limit_range": (0.75, 1.25),
        },
    )
    cfg.events["randomize_joint_friction"] = EventTermCfg(
        func=dr.joint_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",)),
            "operation": "scale",
            "ranges": (0.5, 1.5),
        },
    )

    # Gentle symmetric forward/backward push recovery (avoids aggressive whip overshoot)
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (-0.28, 0.28),
            "y": (-0.20, 0.20),
        }

    cmd = deepcopy(cfg.commands["twist"])
    cmd.ranges.lin_vel_x = (-0.28, 0.28)
    cmd.ranges.lin_vel_y = (-0.20, 0.20)
    cmd.ranges.ang_vel_z = (-1.0, 1.0)
    cmd.rel_standing_envs = 0.25
    cfg.commands["twist"] = cmd

    # Standing fraction curriculum (25% -> 40%)
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=microduck_mdp.standing_envs_curriculum,
        params={
            "command_name": "twist",
            "standing_stages": [
                {"step": 0, "rel_standing_envs": 0.25},
                {"step": 400 * 24, "rel_standing_envs": 0.32},
                {"step": 800 * 24, "rel_standing_envs": 0.40},
            ],
        },
    )

    # Strong action_rate_l2 smoothing curriculum (native smooth even at 60..80 ms lag)
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.45},
                {"step": 300 * 24, "weight": -0.90},
                {"step": 600 * 24, "weight": -1.40},
                {"step": 1000 * 24, "weight": -1.80},
            ],
        },
    )

    # Sensor noise matched to real LSM6DSV16X + 50 Hz finite-diff dq
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(
        n_min=-0.03, n_max=0.03
    )
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(
        n_min=-0.02, n_max=0.02
    )
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(
        n_min=-0.003, n_max=0.003
    )
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.35, n_max=0.35)

    return cfg


register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-HD1910",
    env_cfg=make_microduck_hd1910_velocity_env_cfg(play=False),
    play_env_cfg=make_microduck_hd1910_velocity_env_cfg(play=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

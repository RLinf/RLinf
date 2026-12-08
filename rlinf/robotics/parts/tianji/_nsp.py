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
# SPDX-License-Identifier: Apache-2.0
# Adapted from the team's robot-bridge-main nsp_selection.py. See ARM_SOURCE.md.

"""Local NSP search, scored by elbow distance to a vertical line.

The distance score is a posture preference, not a whole-arm collision test.
The caller decides whether to execute or only inspect the selected command.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._kinematics import MarvinKinematics
from ._types import IkResult, rotation_errors_rad


@dataclass(frozen=True)
class NspSearchConfig:
    axis_xy_m: tuple[float, float] = (0.0, 0.0)
    distance_threshold_m: float = 0.10
    distance_inner_slope: float = 2.0
    distance_transition_end_m: float = 0.20
    distance_score_max_m: float = 0.50
    outer_slope: float = 0.1
    angle_step_deg: float = 3.0
    extra_candidates: int = 4
    # None selects the original common-limit/ramp behavior for comparisons.
    candidate_limit_multipliers: tuple[float, ...] | None = (1.0, 2.0, 3.0)
    limit_transition_s: float = 0.20
    nsp_acceleration_smoothing_s: float = 0.06
    max_nsp_jerk_deg_s3: float = 600.0  # shared across tiers, not multiplied
    # None disables the extra joint-motion gate, not its score penalty.
    max_joint_speed_rad_s: float | None = 0.30
    max_joint_acceleration_rad_s2: float | None = 10.0
    max_nsp_speed_deg_s: float = 15.0
    max_nsp_acceleration_deg_s2: float = 30.0
    goal_angle_weight: float = 0.0001  # metres / degree^2, local posture change
    speed_weight: float = 0.0005  # metres / (radians / second)^2, joint mean square
    acceleration_weight: float = 0.000002  # metres / (radians / second^2)^2
    switch_margin_m: float = 0.0001
    tcp_position_tolerance_m: float = 0.001
    tcp_rotation_tolerance_rad: float = np.deg2rad(0.1)

    def __post_init__(self) -> None:
        if np.asarray(self.axis_xy_m).shape != (2,) or not np.all(
            np.isfinite(self.axis_xy_m)
        ):
            raise ValueError("axis_xy_m must contain two finite coordinates")
        if (
            isinstance(self.extra_candidates, bool)
            or not isinstance(self.extra_candidates, int)
            or self.extra_candidates < 0
            or self.extra_candidates % 2
        ):
            raise ValueError("extra_candidates must be a nonnegative even integer")
        positive = (
            self.distance_threshold_m,
            self.angle_step_deg,
            self.tcp_position_tolerance_m,
            self.tcp_rotation_tolerance_rad,
            self.max_nsp_speed_deg_s,
            self.max_nsp_acceleration_deg_s2,
            self.max_nsp_jerk_deg_s3,
        )
        nonnegative = (
            self.speed_weight,
            self.acceleration_weight,
            self.switch_margin_m,
            self.goal_angle_weight,
        )
        if not np.all(np.isfinite(positive)) or min(positive) <= 0:
            raise ValueError(
                "threshold, angle step, speed and TCP tolerances must be positive"
            )
        if not np.all(np.isfinite(nonnegative)) or min(nonnegative) < 0:
            raise ValueError("score penalties and switch margin must be nonnegative")
        if not np.isfinite(self.outer_slope) or not 0 <= self.outer_slope <= 1:
            raise ValueError("outer_slope must lie in [0, 1]")
        controls = (
            self.distance_inner_slope,
            self.distance_transition_end_m,
            self.distance_score_max_m,
        )
        if (
            not np.all(np.isfinite(controls))
            or self.distance_inner_slope < self.outer_slope
            or not self.distance_threshold_m
            < self.distance_transition_end_m
            < self.distance_score_max_m
        ):
            raise ValueError(
                "distance score controls require inner slope >= outer slope and threshold < transition end < maximum"
            )
        for name, limit in (
            ("speed", self.max_joint_speed_rad_s),
            ("acceleration", self.max_joint_acceleration_rad_s2),
        ):
            if limit is not None and (not np.isfinite(limit) or limit <= 0):
                raise ValueError(f"{name} limit must be positive or None")
        multipliers = self.candidate_limit_multipliers
        if multipliers is not None:
            values = np.asarray(multipliers, dtype=float)
            if (
                values.ndim != 1
                or len(values) < self.extra_candidates // 2 + 1
                or not np.all(np.isfinite(values))
                or np.any(values < 1.0)
                or values[0] != 1.0
                or np.any(np.diff(values) < 0.0)
            ):
                raise ValueError(
                    "candidate_limit_multipliers must start at 1 and cover each increasing offset tier"
                )
            object.__setattr__(self, "candidate_limit_multipliers", tuple(values))
        if (
            not np.isfinite(self.limit_transition_s)
            or self.limit_transition_s <= 0
            or not np.isfinite(self.nsp_acceleration_smoothing_s)
            or self.nsp_acceleration_smoothing_s <= 0
        ):
            raise ValueError("NSP smoothing times must be finite and positive")
        # Initialize once; keep derived arrays out of dataclass/asdict manifests.
        object.__setattr__(
            self, "_distance_score_lookup", self._build_distance_score_lookup()
        )

    def offsets_deg(self) -> np.ndarray:
        positive = self.angle_step_deg * np.arange(1, self.extra_candidates // 2 + 1)
        return np.r_[0.0, np.column_stack((-positive, positive)).reshape(-1)]

    def _build_distance_score_lookup(self) -> tuple[np.ndarray, np.ndarray]:
        near, far, maximum = (
            self.distance_threshold_m,
            self.distance_transition_end_m,
            self.distance_score_max_m,
        )
        high, low = self.distance_inner_slope, self.outer_slope
        # 20 samples including all region boundaries; concentrate knots in
        # the curved 20..35 cm section. The two outer regions are linear.
        distances = np.r_[
            np.linspace(0.0, near, 5),
            np.linspace(near, far, 14)[1:],
            np.linspace(far, maximum, 3)[1:],
        ]
        width = far - near
        t = np.clip((distances - near) / width, 0.0, 1.0)
        # Integrate the smoothly declining slope only during initialization.
        scores = np.where(
            distances <= near,
            near + high * (distances - near),
            near
            + width * (low * t + (high - low) * (t - t**3 + 0.5 * t**4))
            + low * np.maximum(0.0, distances - far),
        )
        distances.setflags(write=False)
        scores.setflags(write=False)
        return distances, scores

    def distance_score(self, distance_m: float) -> float:
        distances, scores = self._distance_score_lookup
        return float(
            np.interp(
                np.clip(distance_m, distances[0], distances[-1]), distances, scores
            )
        )


@dataclass
class NspCandidate:
    offset_deg: float
    target_limit_multiplier: float = 1.0
    limit_multiplier: float = 1.0
    nsp_speed_limit_deg_s: float | None = None
    nsp_acceleration_limit_deg_s2: float | None = None
    applied_acceleration_deg_s2: float | None = None
    q_rad: np.ndarray | None = None
    command_q_rad: np.ndarray | None = None
    applied_offset_deg: float | None = None
    goal_angle_penalty_m: float | None = None
    elbow_world_m: np.ndarray | None = None
    distance_m: float | None = None
    distance_score_m: float | None = None
    speed_rms_rad_s: float | None = None
    acceleration_rms_rad_s2: float | None = None
    speed_penalty_m: float | None = None
    acceleration_penalty_m: float | None = None
    score: float | None = None
    position_error_m: float | None = None
    rotation_error_rad: float | None = None
    rejection: str | None = None


@dataclass
class NspSelection:
    q_rad: np.ndarray
    selected_index: int | None
    candidates: list[NspCandidate]
    applied_offset_deg: float = 0.0
    limit_multiplier: float = 1.0
    applied_acceleration_deg_s2: float = 0.0


def _transition(
    candidate: NspCandidate,
    index: int,
    config: NspSearchConfig,
    dt: float,
    previous_step: float,
    previous_scale: float,
    previous_acceleration: float,
) -> None:
    """Candidate-specific NSP ramp, independent of optional joint-motion gates.

    Filter the target multiplier and acceleration separately. A shared jerk
    bound and a stopping-distance-in-velocity-space bound avoid discontinuities
    at tier changes and the global speed cap. On downshifts retain the minimum
    speed/acceleration envelope needed to carry the smooth braking command.
    """
    tiers = config.candidate_limit_multipliers
    if tiers is None:
        scale = 1.0
    else:
        candidate.target_limit_multiplier = tiers[(index + 1) // 2]
        scale = previous_scale + dt / (config.limit_transition_s + dt) * (
            candidate.target_limit_multiplier - previous_scale
        )
    if tiers is None:
        speed_step = config.max_nsp_speed_deg_s * dt
        acceleration_step = config.max_nsp_acceleration_deg_s2 * dt**2
        lower = max(-speed_step, previous_step - acceleration_step)
        upper = min(speed_step, previous_step + acceleration_step)
        if lower > upper + 1e-12:
            raise ValueError("previous NSP rate exceeds the configured limit")
        applied = float(np.clip(candidate.offset_deg, lower, max(lower, upper)))
    else:
        velocity = previous_step / dt
        desired_velocity = float(
            np.clip(
                candidate.offset_deg / dt,
                -config.max_nsp_speed_deg_s * scale,
                config.max_nsp_speed_deg_s * scale,
            )
        )
        # Critical/overdamped approach to the speed target starts reducing
        # acceleration before reaching it, rather than clipping velocity there.
        response_s = max(4 * config.nsp_acceleration_smoothing_s, dt)
        desired_acceleration = float(
            np.clip(
                (desired_velocity - velocity) / response_s,
                -config.max_nsp_acceleration_deg_s2 * scale,
                config.max_nsp_acceleration_deg_s2 * scale,
            )
        )
        alpha = dt / (config.nsp_acceleration_smoothing_s + dt)
        acceleration = previous_acceleration + alpha * (
            desired_acceleration - previous_acceleration
        )
        global_scale = max(tiers[: config.extra_candidates // 2 + 1])
        global_speed = config.max_nsp_speed_deg_s * global_scale
        global_acceleration = config.max_nsp_acceleration_deg_s2 * global_scale
        jerk = config.max_nsp_jerk_deg_s3
        # Leave enough velocity headroom to ramp a back to zero at the allowed
        # jerk: v_next + a_next**2/(2*j) <= v_max (conservative discrete bound).
        safe_positive = (
            np.sqrt((jerk * dt) ** 2 + 2 * jerk * max(0.0, global_speed - velocity))
            - jerk * dt
        )
        safe_negative = (
            np.sqrt((jerk * dt) ** 2 + 2 * jerk * max(0.0, global_speed + velocity))
            - jerk * dt
        )
        acceleration_lower = max(
            -global_acceleration, previous_acceleration - jerk * dt, -safe_negative
        )
        acceleration_upper = min(
            global_acceleration, previous_acceleration + jerk * dt, safe_positive
        )
        if acceleration_lower > acceleration_upper + 1e-10:
            raise ValueError(
                "previous NSP state cannot satisfy speed/acceleration/jerk limits"
            )
        acceleration = float(
            np.clip(
                acceleration,
                acceleration_lower,
                max(acceleration_lower, acceleration_upper),
            )
        )
        applied = previous_step + acceleration * dt**2
        # Tier caps are moving targets. Never abruptly lower them below the
        # command required by acceleration/jerk continuity; settle after braking.
        scale = max(
            scale,
            abs(applied) / (config.max_nsp_speed_deg_s * dt),
            abs(acceleration) / config.max_nsp_acceleration_deg_s2,
        )
    candidate.limit_multiplier = float(scale)
    candidate.nsp_speed_limit_deg_s = config.max_nsp_speed_deg_s * scale
    candidate.nsp_acceleration_limit_deg_s2 = config.max_nsp_acceleration_deg_s2 * scale
    candidate.applied_offset_deg = applied
    candidate.applied_acceleration_deg_s2 = (applied - previous_step) / dt**2


def _tcp_errors(
    kinematics: MarvinKinematics,
    arm: int,
    target: np.ndarray,
    results: list[IkResult],
    *,
    with_joints: bool = False,
) -> tuple[dict[int, tuple[float, float]], dict[int, np.ndarray]]:
    """Evaluate every successful row; no transition-check reuse across goals."""
    indices = [index for index, result in enumerate(results) if result.success]
    errors = {}
    joint_points = {}
    if indices:
        joints = np.asarray([results[index].q_rad for index in indices])
        if with_joints and getattr(kinematics, "joint_fk_batch_enabled", False):
            poses, points = kinematics.fk_world_with_joints_list(arm, joints)
            joint_points = dict(zip(indices, points, strict=True))
        elif getattr(kinematics, "fk_batch_enabled", False):
            poses = kinematics.fk_world_list(arm, joints)
        else:
            poses = np.asarray([kinematics.fk_world(arm, q) for q in joints])
        positions = np.linalg.norm(poses[:, :3, 3] - target[:3, 3], axis=1)
        rotations = rotation_errors_rad(target[:3, :3], poses[:, :3, :3])
        errors = {
            index: (float(position), float(rotation))
            for index, position, rotation in zip(
                indices, positions, rotations, strict=True
            )
        }
    return errors, joint_points


def _joints(values: ArrayLike, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape != (7,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain seven finite joints")
    return values


def select_nsp_candidate(
    kinematics: MarvinKinematics,
    arm: int,
    world_from_tcp: np.ndarray,
    previous_q_rad: ArrayLike,
    previous_step_rad: ArrayLike,
    dt_s: float,
    elbow_fk: Callable[[int, np.ndarray], np.ndarray],
    config: NspSearchConfig,
    *,
    previous_nsp_step_deg: float = 0.0,
    previous_limit_multiplier: float = 1.0,
    previous_nsp_acceleration_deg_s2: float = 0.0,
    ordinary_result: IkResult | None = None,
) -> NspSelection:
    """Search around the ordinary IK solution nearest the previous command.

    FK_NSP of that ordinary solution defines the local zero-angle plane.
    If ordinary IK fails, continue searching from the last accepted joints'
    plane. Those joints are a reference only, never a solution for the new TCP.
    Coarse candidates select a posture goal; their joint vectors are not sent.
    Applied angular increments are limited in rate and acceleration, including
    braking toward the zero-offset goal. Every applied pose is re-solved by IK.
    Ties and gains smaller than switch_margin_m preserve the zero-offset goal.
    If no candidate is valid, hold the previous joints and report no selection.
    """
    if arm not in (0, 1):
        raise ValueError("arm must be 0 or 1")
    previous = _joints(previous_q_rad, "previous_q_rad")
    previous_step = _joints(previous_step_rad, "previous_step_rad")
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")
    if not np.isfinite(previous_nsp_step_deg):
        raise ValueError("previous_nsp_step_deg must be finite")
    if not np.isfinite(previous_limit_multiplier) or previous_limit_multiplier < 1.0:
        raise ValueError("previous_limit_multiplier must be finite and at least one")
    if not np.isfinite(previous_nsp_acceleration_deg_s2):
        raise ValueError("previous_nsp_acceleration_deg_s2 must be finite")
    if config.candidate_limit_multipliers is not None:
        maximum_scale = max(
            config.candidate_limit_multipliers[: config.extra_candidates // 2 + 1]
        )
        if (
            previous_limit_multiplier > maximum_scale + 1e-12
            or abs(previous_nsp_step_deg)
            > config.max_nsp_speed_deg_s * maximum_scale * dt_s + 1e-12
            or abs(previous_nsp_acceleration_deg_s2)
            > config.max_nsp_acceleration_deg_s2 * maximum_scale + 1e-10
        ):
            raise ValueError("previous NSP state exceeds the global tier envelope")
    target = np.asarray(world_from_tcp, dtype=float)
    if target.shape != (4, 4) or not np.all(np.isfinite(target)):
        raise ValueError("world_from_tcp must be a finite 4x4 transform")

    # Reuse the worker's ordinary solve for an apples-to-apples comparison.
    ordinary = (
        ordinary_result
        if ordinary_result is not None
        else kinematics.ik_world(arm, target, previous)
    )
    candidates = [NspCandidate(float(offset)) for offset in config.offsets_deg()]
    reference = ordinary.q_rad if ordinary.success else previous
    plane = kinematics.nsp_basis(arm, reference)[:, 0]
    for index, candidate in enumerate(candidates):
        _transition(
            candidate,
            index,
            config,
            dt_s,
            previous_nsp_step_deg,
            previous_limit_multiplier,
            previous_nsp_acceleration_deg_s2,
        )
    command_cache = {}
    goal_results = None
    if getattr(kinematics, "nsp_batch_enabled", False):
        # All goals and unique nonzero transition angles use the same target,
        # reference and plane. Initialize the SDK once inside one native call.
        offsets = config.offsets_deg()
        # An invalid ordinary result cannot supply the zero-angle target or
        # command. Solve zero through NSP as well in the recovery branch.
        search_offsets = offsets[1:] if ordinary.success else offsets
        requested = search_offsets.tolist()
        applied_offsets = np.asarray(
            [candidate.applied_offset_deg for candidate in candidates]
        )
        for applied in applied_offsets:
            if (not ordinary.success or abs(applied) >= 1e-12) and float(
                applied
            ) not in requested:
                requested.append(float(applied))
        results = kinematics.ik_nsp_list_world(arm, target, reference, plane, requested)
        if len(results) != len(requested):
            raise RuntimeError("NSP list solver returned an incorrect result count")
        by_angle = dict(zip(requested, results, strict=True))
        goal_results = (
            [ordinary, *(by_angle[float(angle)] for angle in offsets[1:])]
            if ordinary.success
            else [by_angle[float(angle)] for angle in offsets]
        )
        command_cache = {
            float(applied): ordinary
            if ordinary.success and abs(applied) < 1e-12
            else by_angle[float(applied)]
            for applied in applied_offsets
        }

    if goal_results is None:
        search_candidates = candidates[1:] if ordinary.success else candidates
        searched = [
            kinematics.ik_nsp_world(arm, target, reference, plane, candidate.offset_deg)
            for candidate in search_candidates
        ]
        goal_results = [ordinary, *searched] if ordinary.success else searched
    goal_errors, goal_points = _tcp_errors(
        kinematics, arm, target, goal_results, with_joints=True
    )
    command_results = []
    for candidate in candidates:
        applied = candidate.applied_offset_deg
        if applied not in command_cache:
            command_cache[applied] = (
                ordinary
                if ordinary.success and abs(applied) < 1e-12
                else kinematics.ik_nsp_world(arm, target, reference, plane, applied)
            )
        command_results.append(command_cache[applied])
    # IK may reuse truly identical angles. Each candidate still receives its
    # own FK/error and motion checks, regardless of shared direction or tier.
    command_errors, _ = _tcp_errors(kinematics, arm, target, command_results)

    for index, candidate in enumerate(candidates):
        result = goal_results[index]
        if not result.success:
            candidate.rejection = f"IK failed: {result.failure_reason}"
            continue
        candidate.q_rad = result.q_rad.copy()
        goal_pos_error, goal_rot_error = goal_errors[index]
        if (
            goal_pos_error > config.tcp_position_tolerance_m
            or goal_rot_error > config.tcp_rotation_tolerance_rad
        ):
            candidate.rejection = "goal TCP error tolerance"
            continue
        command = command_results[index]
        if not command.success:
            candidate.rejection = f"transition IK failed: {command.failure_reason}"
            continue
        candidate.command_q_rad = command.q_rad.copy()
        step = candidate.command_q_rad - previous
        velocity = step / dt_s
        joint_acceleration = (step - previous_step) / dt_s**2
        candidate.speed_rms_rad_s = float(np.sqrt(np.mean(velocity**2)))
        candidate.acceleration_rms_rad_s2 = float(
            np.sqrt(np.mean(joint_acceleration**2))
        )
        speed = config.max_joint_speed_rad_s
        if speed is not None and np.max(np.abs(step)) > speed * dt_s + 1e-12:
            candidate.rejection = "joint speed limit"
            continue
        acceleration = config.max_joint_acceleration_rad_s2
        if (
            acceleration is not None
            and np.max(np.abs(step - previous_step)) > acceleration * dt_s**2 + 1e-12
        ):
            candidate.rejection = "joint acceleration limit"
            continue
        candidate.position_error_m, candidate.rotation_error_rad = command_errors[index]
        if (
            candidate.position_error_m > config.tcp_position_tolerance_m
            or candidate.rotation_error_rad > config.tcp_rotation_tolerance_rad
        ):
            candidate.rejection = "TCP error tolerance"
            continue
        elbow = np.asarray(
            goal_points[index][3]
            if index in goal_points
            else elbow_fk(arm, candidate.q_rad),
            dtype=float,
        )
        if elbow.shape != (3,) or not np.all(np.isfinite(elbow)):
            raise ValueError("elbow_fk must return three finite world coordinates")
        candidate.elbow_world_m = elbow.copy()
        candidate.distance_m = float(
            np.linalg.norm(elbow[:2] - np.asarray(config.axis_xy_m))
        )
        candidate.distance_score_m = config.distance_score(candidate.distance_m)
        candidate.goal_angle_penalty_m = (
            config.goal_angle_weight * candidate.offset_deg**2
        )
        candidate.speed_penalty_m = config.speed_weight * candidate.speed_rms_rad_s**2
        candidate.acceleration_penalty_m = (
            config.acceleration_weight * candidate.acceleration_rms_rad_s2**2
        )
        candidate.score = (
            candidate.distance_score_m
            - candidate.goal_angle_penalty_m
            - candidate.speed_penalty_m
            - candidate.acceleration_penalty_m
        )

    valid = [
        index
        for index, candidate in enumerate(candidates)
        if candidate.rejection is None
    ]
    if not valid:
        return NspSelection(previous.copy(), None, candidates)
    best = max(valid, key=lambda index: candidates[index].score)
    if (
        0 in valid
        and candidates[best].score <= candidates[0].score + config.switch_margin_m
    ):
        best = 0
    selected = candidates[best]
    return NspSelection(
        selected.command_q_rad.copy(),
        best,
        candidates,
        selected.applied_offset_deg,
        selected.limit_multiplier,
        selected.applied_acceleration_deg_s2,
    )

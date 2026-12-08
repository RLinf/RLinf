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

"""Discrete verifiable physical milestone verifier and stagnation detector for LIBERO.

Evaluates strictly verifiable binary simulator predicates (physical grasp,
free-space lift, and native BDDL task success) without continuous distance
reward shaping:
- Un-grasped episodes receive ``0.0`` so equal-reward filtering keeps rejecting
  unproductive groups.
- Physical grasp and lift milestones provide clean, hack-free cold-start
  signals in Stage 1 and anneal cleanly to ``0.0`` in Stage 2 for pure 0/1
  outcome RL.
- An internal physical-motion check (used exclusively for stagnation early
  termination, never for reward) halts episodes that make neither milestone nor
  spatial progress over ``stagnation_max_turns`` consecutive turns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

LIFT_HEIGHT_M = 0.05
DEFAULT_STAGNATION_DIST_DELTA_M = 0.02


def compute_milestone_episode_reward(
    *,
    success: bool,
    grasped: bool,
    lifted: bool,
    num_turns: int,
    grasp_reward: float = 0.2,
    lift_reward: float = 0.4,
    efficiency_alpha: float = 0.05,
    efficiency_budget_turns: int = 64,
) -> float:
    """Compute discrete verifiable milestone reward for one episode.

    - ``success=True`` -> ``1.0 + efficiency_alpha * (1 - min(T / b, 1))``
    - ``lifted=True``  -> ``lift_reward``
    - ``grasped=True`` -> ``grasp_reward``
    - otherwise        -> ``0.0``

    Setting ``grasp_reward=0.0, lift_reward=0.0, efficiency_alpha=0.0`` recovers
    pure binary ``0.0 / 1.0`` outcome RL.
    """
    grasp_r = float(grasp_reward)
    lift_r = float(lift_reward)
    eff_a = float(efficiency_alpha)
    if grasp_r < 0.0 or lift_r < 0.0 or eff_a < 0.0:
        raise ValueError(
            "Milestone reward weights must be non-negative; got "
            f"grasp_reward={grasp_r}, lift_reward={lift_r}, efficiency_alpha={eff_a}."
        )
    if lift_r < grasp_r:
        raise ValueError(f"lift_reward ({lift_r}) must be >= grasp_reward ({grasp_r}).")
    if lift_r >= 1.0:
        raise ValueError(f"lift_reward ({lift_r}) must be strictly < 1.0.")

    if success:
        budget = max(int(efficiency_budget_turns), 1)
        efficiency = 1.0 - min(float(max(num_turns, 0)) / float(budget), 1.0)
        return float(1.0 + eff_a * efficiency)
    if lifted:
        return lift_r
    if grasped:
        return grasp_r
    return 0.0


@dataclass
class MilestoneSnapshot:
    """Discrete physical verification state after one decision turn."""

    grasped: bool
    lifted: bool
    success: bool
    milestone_level: int  # 0=none, 1=grasped, 2=lifted, 3=success
    stagnant_turns: int


class _PickPlaceMilestoneBranch:
    """Tracks discrete grasp/lift predicates and internal stagnation distance."""

    def __init__(self, scene: Any, obj_name: str, target_name: str) -> None:
        self._obj = scene.objects_dict.get(obj_name)
        self._target = scene.objects_dict.get(target_name) or scene.fixtures_dict.get(
            target_name
        )
        self._obj_body_id = self._resolve_body_id(scene, obj_name)
        self._target_body_id = self._resolve_body_id(scene, target_name)
        self._eef_site_id = self._resolve_eef_site_id(scene)
        self._robot_geom_names = self._collect_robot_geom_names(scene)
        self._obj_geom_names = self._collect_object_geom_names(self._obj)

        obj_pos = self._body_pos(scene, self._obj_body_id)
        target_pos = self._body_pos(scene, self._target_body_id)
        eef_pos = self._eef_pos(scene)
        self._initial_obj_z = float(obj_pos[2])
        self.grasped_achieved: bool = False
        self.lifted_achieved: bool = False
        self.min_eef_to_obj_dist: float = float(np.linalg.norm(eef_pos - obj_pos))
        self.min_obj_to_target_xy: float = float(
            np.linalg.norm(obj_pos[:2] - target_pos[:2])
        )

    @staticmethod
    def _resolve_body_id(scene: Any, name: str) -> Optional[int]:
        if hasattr(scene, "obj_body_id") and name in scene.obj_body_id:
            return int(scene.obj_body_id[name])
        sim = scene.sim
        for candidate in (f"{name}_main", name):
            try:
                return int(sim.model.body_name2id(candidate))
            except Exception:
                continue
        return None

    @staticmethod
    def _resolve_eef_site_id(scene: Any) -> Optional[int]:
        sim = scene.sim
        for candidate in ("gripper0_grip_site", "robot0_grip_site"):
            try:
                return int(sim.model.site_name2id(candidate))
            except Exception:
                continue
        return None

    @staticmethod
    def _collect_object_geom_names(obj: Any) -> set[str]:
        if obj is None:
            return set()
        geoms = getattr(obj, "contact_geoms", None)
        if geoms is None:
            return set()
        if isinstance(geoms, str):
            return {geoms}
        return {str(g) for g in geoms}

    @staticmethod
    def _collect_robot_geom_names(scene: Any) -> set[str]:
        names: set[str] = set()
        for robot in getattr(scene, "robots", ()):
            for attr in ("robot_model", "gripper"):
                part = getattr(robot, attr, None)
                geoms = getattr(part, "contact_geoms", None)
                if isinstance(geoms, str):
                    names.add(geoms)
                elif geoms is not None:
                    names.update(str(g) for g in geoms)
        return names

    @property
    def valid(self) -> bool:
        return (
            self._obj is not None
            and self._target is not None
            and self._obj_body_id is not None
            and self._target_body_id is not None
        )

    @staticmethod
    def _body_pos(scene: Any, body_id: Optional[int]) -> np.ndarray:
        if body_id is None:
            return np.zeros(3, dtype=np.float64)
        return np.asarray(scene.sim.data.body_xpos[body_id], dtype=np.float64)

    def _eef_pos(self, scene: Any) -> np.ndarray:
        if self._eef_site_id is not None:
            return np.asarray(
                scene.sim.data.site_xpos[self._eef_site_id], dtype=np.float64
            )
        obs = scene._get_observations()
        return np.asarray(obs["robot0_eef_pos"], dtype=np.float64)

    def _is_grasped(self, scene: Any) -> bool:
        if self._obj is None or not getattr(scene, "robots", None):
            return False
        return bool(
            scene._check_grasp(
                gripper=scene.robots[0].gripper,
                object_geoms=self._obj,
            )
        )

    def _has_non_robot_contact(self, scene: Any) -> bool:
        if not self._obj_geom_names:
            return False
        sim = scene.sim
        for i in range(int(sim.data.ncon)):
            contact = sim.data.contact[i]
            g1 = sim.model.geom_id2name(contact.geom1)
            g2 = sim.model.geom_id2name(contact.geom2)
            if g1 in self._obj_geom_names:
                other = g2
            elif g2 in self._obj_geom_names:
                other = g1
            else:
                continue
            if (
                other is not None
                and other not in self._obj_geom_names
                and other not in self._robot_geom_names
            ):
                return True
        return False

    def update(self, scene: Any, *, dist_delta_m: float) -> bool:
        """Update discrete milestones; return True if physical progress was made."""
        if not self.valid:
            return False
        made_progress = False
        grasped_now = self._is_grasped(scene)
        obj_pos = self._body_pos(scene, self._obj_body_id)
        target_pos = self._body_pos(scene, self._target_body_id)
        eef_pos = self._eef_pos(scene)

        if grasped_now and not self.grasped_achieved:
            self.grasped_achieved = True
            made_progress = True

        dz = float(obj_pos[2] - self._initial_obj_z)
        if (
            grasped_now
            and not self._has_non_robot_contact(scene)
            and dz >= LIFT_HEIGHT_M
            and not self.lifted_achieved
        ):
            self.lifted_achieved = True
            made_progress = True

        # Internal spatial motion check for stagnation detection only (not rewarded).
        if not self.grasped_achieved:
            eef_dist = float(np.linalg.norm(eef_pos - obj_pos))
            if eef_dist < self.min_eef_to_obj_dist - dist_delta_m:
                self.min_eef_to_obj_dist = eef_dist
                made_progress = True
        else:
            xy_dist = float(np.linalg.norm(obj_pos[:2] - target_pos[:2]))
            if xy_dist < self.min_obj_to_target_xy - dist_delta_m:
                self.min_obj_to_target_xy = xy_dist
                made_progress = True

        return made_progress


class LiberoMilestoneVerifier:
    """Episode-level discrete physical milestone verifier for LIBERO tasks."""

    def __init__(self, env: Any) -> None:
        from rlinf.envs.sim.libero.vlm_controller import _robosuite_env

        self._scene = _robosuite_env(env)
        self._branches: list[_PickPlaceMilestoneBranch] = []
        goal_state = (getattr(self._scene, "parsed_problem", None) or {}).get(
            "goal_state", ()
        )
        for pred in goal_state:
            if (
                isinstance(pred, (list, tuple))
                and len(pred) == 3
                and str(pred[0]).lower() == "on"
            ):
                branch = _PickPlaceMilestoneBranch(
                    self._scene, str(pred[1]), str(pred[2])
                )
                if branch.valid:
                    self._branches.append(branch)
        self.grasped: bool = False
        self.lifted: bool = False
        self.stagnant_turns: int = 0

    @property
    def supported(self) -> bool:
        return bool(self._branches)

    def step_update(
        self,
        *,
        success: bool,
        stagnation_dist_delta_m: float = DEFAULT_STAGNATION_DIST_DELTA_M,
    ) -> MilestoneSnapshot:
        """Evaluate discrete milestones after one turn and update stagnation counter."""
        if success:
            self.grasped = True
            self.lifted = True
            self.stagnant_turns = 0
            return MilestoneSnapshot(
                grasped=True,
                lifted=True,
                success=True,
                milestone_level=3,
                stagnant_turns=0,
            )

        if not self._branches:
            return MilestoneSnapshot(
                grasped=False,
                lifted=False,
                success=False,
                milestone_level=0,
                stagnant_turns=0,
            )

        delta = float(stagnation_dist_delta_m)
        made_progress = any(
            branch.update(self._scene, dist_delta_m=delta) for branch in self._branches
        )
        self.grasped = all(branch.grasped_achieved for branch in self._branches)
        self.lifted = all(branch.lifted_achieved for branch in self._branches)
        if made_progress:
            self.stagnant_turns = 0
        else:
            self.stagnant_turns += 1
        level = 2 if self.lifted else (1 if self.grasped else 0)
        return MilestoneSnapshot(
            grasped=self.grasped,
            lifted=self.lifted,
            success=False,
            milestone_level=level,
            stagnant_turns=self.stagnant_turns,
        )

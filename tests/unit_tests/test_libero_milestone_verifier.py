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

"""Unit tests for the discrete LIBERO physical milestone verifier."""

from __future__ import annotations

import math

import pytest

from rlinf.envs.sim.libero.milestone_verifier import compute_milestone_episode_reward


class TestLiberoMilestoneVerifierReward:
    def test_discrete_milestone_levels(self):
        # Ungrasped failure always receives exact 0.0 (enables DAPO equal-reward filtering).
        assert (
            compute_milestone_episode_reward(
                success=False,
                grasped=False,
                lifted=False,
                num_turns=15,
                grasp_reward=0.2,
                lift_reward=0.4,
                efficiency_alpha=0.05,
                efficiency_budget_turns=64,
            )
            == 0.0
        )

        # Grasped without lift -> grasp_reward.
        assert math.isclose(
            compute_milestone_episode_reward(
                success=False,
                grasped=True,
                lifted=False,
                num_turns=15,
                grasp_reward=0.2,
                lift_reward=0.4,
                efficiency_alpha=0.05,
                efficiency_budget_turns=64,
            ),
            0.2,
            rel_tol=1e-6,
        )

        # Lifted without completion -> lift_reward.
        assert math.isclose(
            compute_milestone_episode_reward(
                success=False,
                grasped=True,
                lifted=True,
                num_turns=20,
                grasp_reward=0.2,
                lift_reward=0.4,
                efficiency_alpha=0.05,
                efficiency_budget_turns=64,
            ),
            0.4,
            rel_tol=1e-6,
        )

        # Full success -> 1.0 + efficiency bonus (gated by success).
        assert math.isclose(
            compute_milestone_episode_reward(
                success=True,
                grasped=True,
                lifted=True,
                num_turns=32,
                grasp_reward=0.2,
                lift_reward=0.4,
                efficiency_alpha=0.05,
                efficiency_budget_turns=64,
            ),
            1.025,
            rel_tol=1e-6,
        )

        # Success beyond turn budget receives 1.0 (never negative efficiency).
        assert math.isclose(
            compute_milestone_episode_reward(
                success=True,
                grasped=True,
                lifted=True,
                num_turns=100,
                grasp_reward=0.2,
                lift_reward=0.4,
                efficiency_alpha=0.05,
                efficiency_budget_turns=64,
            ),
            1.0,
            rel_tol=1e-6,
        )

    def test_stage2_pure_binary_outcome_mode(self):
        assert (
            compute_milestone_episode_reward(
                success=False,
                grasped=True,
                lifted=True,
                num_turns=25,
                grasp_reward=0.0,
                lift_reward=0.0,
                efficiency_alpha=0.0,
            )
            == 0.0
        )
        assert (
            compute_milestone_episode_reward(
                success=True,
                grasped=True,
                lifted=True,
                num_turns=25,
                grasp_reward=0.0,
                lift_reward=0.0,
                efficiency_alpha=0.0,
            )
            == 1.0
        )

    def test_invalid_reward_ordering_rejected(self):
        with pytest.raises(ValueError, match="lift_reward"):
            compute_milestone_episode_reward(
                success=False,
                grasped=True,
                lifted=False,
                num_turns=10,
                grasp_reward=0.5,
                lift_reward=0.3,
            )
        with pytest.raises(ValueError, match="strictly < 1.0"):
            compute_milestone_episode_reward(
                success=False,
                grasped=True,
                lifted=True,
                num_turns=10,
                grasp_reward=0.2,
                lift_reward=1.0,
            )

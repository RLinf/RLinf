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

"""``insync_turn`` against the worked cases of InSync's verl patch (embodiedbench/tests/test_advantage.py)."""

import numpy as np
import pytest
import torch

from rlinf.agents.insync.advantage import compute_insync_turn_advantages
from rlinf.algorithms.registry import get_advantage_spec

# group -> [(success S_i, reward R_i, violations per turn)]; lambda = 0.5 with a success floor of 0.2
GROUPS = [
    [(1.0, 1.0, [0, 0, 0]), (0.0, -0.5, [0, 1, 0]), (0.0, -1.0, [1, 1])],
    [(1.0, 0.2, [2]), (0.0, 0.0, [0, 0, 0, 0]), (1.0, 1.0, [0]), (0.0, -0.5, [0, 1])],
]
# the paper's worked example: two successful two-turn rollouts, the second with one violation in its first turn
PAPER = [[(1.0, 1.0, [0, 0]), (1.0, 0.5, [1, 0])]]


def advantages(groups, fields=True):
    """Per (group, trajectory) list of per-turn advantages; every group must have the same size."""
    group_size = len(groups[0])
    idx_to_traj, rewards, tv, ts, tpe = [], [], [], [], []
    for g, trajs in enumerate(groups):
        assert len(trajs) == group_size
        for s, (succ, r, v) in enumerate(trajs):
            for vt in v:
                idx_to_traj.append(g * group_size + s)
                rewards.append(r)
                tv.append(vt)
                ts.append(succ)
                tpe.append(succ - r)
    mask = [torch.tensor([False, True, True]) for _ in idx_to_traj]
    extra = (
        {
            "turn_violations": torch.tensor(tv),
            "traj_success": torch.tensor(ts),
            "traj_p_eff": torch.tensor(tpe),
        }
        if fields
        else {}
    )
    adv, _ = compute_insync_turn_advantages(
        rewards=torch.tensor(rewards),
        loss_mask=mask,
        group_size=group_size,
        idx_to_traj=idx_to_traj,
        extra_fields=extra,
    )
    by = {}
    for row, traj in zip(adv, idx_to_traj):
        assert row[0] == 0 and row[1] == row[2]
        by.setdefault(divmod(traj, group_size), []).append(float(row[1]))
    return by


def kbar(groups):
    return sum(len(v) for trajs in groups for _, _, v in trajs) / sum(map(len, groups))


def test_registered_as_dynamic_group_estimator():
    spec = get_advantage_spec("insync_turn")
    assert spec.dynamic and spec.requires_group_baseline


def test_turn_credit_matches_insync():
    # RLinf groups are equal-sized, so InSync's 3- and 4-trajectory groups are checked one at a time
    for group in GROUPS:
        by = advantages([group])
        sbar = np.mean([s for s, _, _ in group])
        pbar = np.mean([s - r for s, r, _ in group])
        rbar = np.mean([r for _, r, _ in group])
        for s, (succ, r, v) in enumerate(group):
            k, tot = len(v), sum(v)
            want = [
                kbar([group])
                * ((succ - sbar) / k - (succ - r) * (v[i] / tot if tot else 1 / k) + pbar / k)
                for i in range(k)
            ]
            assert np.allclose(by[(0, s)], want, atol=1e-6)
            assert sum(by[(0, s)]) == pytest.approx(kbar([group]) * (r - rbar), abs=1e-6)


def test_kbar_spans_the_whole_batch():
    groups = [GROUPS[1], [(0.0, 0.0, [0]), (1.0, 1.0, [0, 0]), (0.0, -0.5, [1]), (1.0, 0.5, [0, 1, 0])]]
    by = advantages(groups)
    for g, trajs in enumerate(groups):
        rbar = np.mean([r for _, r, _ in trajs])
        for s, (_, r, _) in enumerate(trajs):
            assert sum(by[(g, s)]) == pytest.approx(kbar(groups) * (r - rbar), abs=1e-6)


def test_paper_example():
    by = advantages(PAPER)
    assert by[(0, 0)] == pytest.approx([0.25, 0.25])
    assert by[(0, 1)] == pytest.approx([-0.75, 0.25])


def test_unattributable_trajectory_falls_back_to_an_even_split():
    group = [(1.0, 1.0, [0, 0, 0]), (0.0, -0.5, [-1, -1, -1]), (0.0, -1.0, [1, 1])]
    by = advantages([group])
    rbar = np.mean([r for _, r, _ in group])
    assert by[(0, 1)] == pytest.approx([kbar([group]) * (-0.5 - rbar) / 3] * 3)


def test_single_turn_is_grpo_without_std():
    group = [(1.0, 1.0, [0]), (0.0, 0.0, [0]), (0.0, -0.5, [1])]
    by = advantages([group])
    rbar = np.mean([r for _, r, _ in group])
    for s, (_, r, _) in enumerate(group):
        assert by[(0, s)] == pytest.approx([r - rbar], abs=1e-6)


def test_missing_fields_fail_loudly():
    with pytest.raises(ValueError, match="per-turn fields"):
        advantages(PAPER, fields=False)

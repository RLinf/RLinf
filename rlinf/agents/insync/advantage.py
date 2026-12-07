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

"""Turn-level credit of InSync (Eq. 3-4): a trajectory's penalty moves onto the turns that violated.

Trajectory i of a group has K_i turns, success S_i, reward R_i and effective
penalty P_i = S_i - R_i (success-floored); turn t has v_it violations,
V_i = sum_t v_it. With the group means S_bar and P_bar, turn t gets

    K_bar * [(S_i - S_bar) / K_i - P_i * w_it + P_bar / K_i],

w_it = v_it / V_i (1 / K_i when V_i = 0), K_bar = rows / trajectories of the
whole batch. A trajectory whose violations cannot be attributed to turns
(``turn_violations`` = -1) gets K_bar * (R_i - R_bar) / K_i on every turn.
Either way a trajectory's turns sum to K_bar * (R_i - R_bar), and single-turn
rollouts get plain GRPO without std normalization.
"""

import torch

from rlinf.algorithms.registry import register_advantage

FIELDS = ("turn_violations", "traj_success", "traj_p_eff")


@register_advantage("insync_turn", dynamic=True, requires_group_baseline=True)
def compute_insync_turn_advantages(
    rewards: torch.Tensor,
    loss_mask: list[torch.Tensor],
    group_size: int,
    idx_to_traj: list[int],
    extra_fields: dict | None = None,
    **kwargs,
):
    fields = extra_fields or {}
    missing = [name for name in FIELDS if name not in fields]
    if missing:
        raise ValueError(
            f"insync_turn needs the per-turn fields {missing} in extra_fields_train"
        )
    reward = rewards.flatten().double().cpu()
    violations = torch.as_tensor(fields["turn_violations"]).flatten().double().cpu()
    success = torch.as_tensor(fields["traj_success"]).flatten().double().cpu()
    p_eff = torch.as_tensor(fields["traj_p_eff"]).flatten().double().cpu()

    rows: dict[int, list[int]] = {}
    for row, traj in enumerate(idx_to_traj):
        rows.setdefault(traj, []).append(row)
    num_traj = len(rows)
    if sorted(rows) != list(range(num_traj)) or num_traj % group_size:
        raise ValueError(
            f"insync_turn needs every trajectory of {num_traj // group_size or 1} "
            f"groups of {group_size}; got trajectories {sorted(rows)}"
        )
    for traj, idx in rows.items():
        for name, col in (("reward", reward), ("traj_success", success), ("traj_p_eff", p_eff)):
            if not torch.all(col[idx] == col[idx[0]]):
                raise ValueError(f"trajectory {traj} has turns with different {name}")

    first = [rows[t][0] for t in range(num_traj)]
    r_traj, s_traj, p_traj = reward[first], success[first], p_eff[first]
    k_bar = len(idx_to_traj) / num_traj
    adv = torch.zeros(len(idx_to_traj), dtype=torch.float64)
    for traj in range(num_traj):
        g = slice(traj // group_size * group_size, (traj // group_size + 1) * group_size)
        r_bar, s_bar, p_bar = r_traj[g].mean(), s_traj[g].mean(), p_traj[g].mean()
        idx = rows[traj]
        k = len(idx)
        v = violations[idx]
        if torch.any(v < 0):
            adv[idx] = (r_traj[traj] - r_bar) / k
            continue
        total = v.sum()
        w = v / total if total > 0 else torch.full_like(v, 1.0 / k)
        adv[idx] = (s_traj[traj] - s_bar) / k - p_traj[traj] * w + p_bar / k
    adv = (adv * k_bar).to(rewards.dtype)
    return [mask.to(rewards.dtype) * a for mask, a in zip(loss_mask, adv)], None

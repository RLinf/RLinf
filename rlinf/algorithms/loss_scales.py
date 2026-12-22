# Copyright 2025 The RLinf Authors.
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

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from rlinf.algorithms.registry import register_loss_scale

if TYPE_CHECKING:
    from rlinf.data.schema.actor_batch import DynamicActorBatch


@register_loss_scale("group_level")
def group_scale(context: dict, batch: DynamicActorBatch) -> DynamicActorBatch:
    """Apply the outer group-level normalization factor to advantages.

    This function handles the top-level `1 / G` normalization in GRPO.

    Concretely, it rescales the current advantages so that the effective batch
    contribution matches the configured actor global batch size after dynamic
    batches are merged across data-parallel workers.

    Args:
        context (dict): Shared scaling context built in `run_training`.
        batch (dict): Dynamic rollout batch containing `idx_to_traj` and `advantages`.

    Returns:
        dict: The input batch with group-normalized advantages.
    """
    folding_scale = context["folding_scale"]
    assert "group_level" not in folding_scale, (
        "`group_level` loss scaling can only be applied once. Apply the "
        "group-level factor before any `agent_level` or `turn_level` factor."
    )
    context["folding_scale"].append("group_level")

    num_sequence = len(batch["idx_to_traj"])
    dp_world_size = context.get("data_parallel_world_size", 1)
    # Convert the local dynamic-turn count back to the effective global batch
    # normalization used by the actor update.
    group_scale = num_sequence * dp_world_size / context["actor_global_batch_size"]
    context["applied_adv_scale"] = context.get("applied_adv_scale", 1.0) * group_scale
    batch["advantages"] = [row * group_scale for row in batch["advantages"]]
    return batch


@register_loss_scale("agent_level")
def agent_scale(
    context: dict,
    batch: DynamicActorBatch,
) -> DynamicActorBatch:
    """Apply per-agent and uniform per-turn scaling inside each trajectory.

    This stage contributes:
    - the `1 / A_i` factor that normalizes by the number of agents in trajectory `i`.
    - the temporary `1 / T_{i,a}` factor that uniformly weights each turn of the same agent `a` in trajectory `i`.

    Here, one trajectory corresponds to sampled rollout `i`, and one
    `sub_traj` corresponds to agent `a` inside that trajectory. Every turn of
    the same agent receives the same weight at this stage. If `turn_level` is
    applied afterwards, that later step refines the uniform per-turn weight
    into the token-proportional weighting.

    Args:
        context (dict): Shared scaling context built in `run_training`.
        batch: Dynamic rollout batch containing
            `idx_to_traj`, `extra:idx_to_sub_traj`, and `loss_scales`.

    Returns:
        dict: The input batch with updated `loss_scales`.
    """
    folding_scale = context["folding_scale"]
    assert "group_level" in folding_scale and "agent_level" not in folding_scale, (
        "`agent_level` loss scaling requires `group_level` to be applied first, "
        "and it can only be applied once."
    )
    context["folding_scale"].append("agent_level")

    idx_to_sub_traj = batch["extra:idx_to_sub_traj"].tolist()
    traj_to_idx = {}
    # Group all flattened turns by trajectory i.
    for idx, traj in enumerate(batch["idx_to_traj"]):
        if traj not in traj_to_idx:
            traj_to_idx[traj] = []
        traj_to_idx[traj].append(idx)

    for traj, traj_idxes in traj_to_idx.items():
        sub_traj_to_idx = {}
        # Inside one trajectory, group turns by sub-trajectory / agent a.
        for idx in traj_idxes:
            sub_traj = idx_to_sub_traj[idx]
            if sub_traj not in sub_traj_to_idx:
                sub_traj_to_idx[sub_traj] = []
            sub_traj_to_idx[sub_traj].append(idx)

        for sub_traj_idxes in sub_traj_to_idx.values():
            for idx in sub_traj_idxes:
                # Apply 1 / A_i and a uniform 1 / T_{i,a} across the turns of the same agent.
                batch["loss_scales"][idx] *= (
                    1 / len(sub_traj_to_idx) / len(sub_traj_idxes)
                )
    return batch


@register_loss_scale("turn_level")
def turn_scale(
    context: dict,
    batch: DynamicActorBatch,
) -> DynamicActorBatch:
    """Refine uniform per-turn weights into token-proportional turn weights.

    This function must run after `agent_scale`. At that point,
    `loss_scales` already contains the `1 / A_i` and `1 / T_{i,a}` factors.
    `turn_scale` converts the uniform turn weighting into the token-level
    weighting:

    `1 / A_i * 1 / T_{i,a}` becomes
    `1 / A_i * |o_t^{i,a}| / sum_t |o_t^{i,a}|`.

    Because the actor loss is still reduced over valid tokens afterwards, this
    produces the desired per-agent normalization by the total token count
    `sum_t |o_t^{i,a}|`.

    Args:
        context (dict): Shared scaling context built in `run_training`.
        batch: Dynamic rollout batch containing
            `idx_to_traj`, `extra:idx_to_sub_traj`, `response_mask`, and
            `loss_scales`.

    Returns:
        dict: The input batch with token-proportional `loss_scales`.
    """
    folding_scale = context["folding_scale"]
    assert (
        "group_level" in folding_scale
        and "agent_level" in folding_scale
        and "turn_level" not in folding_scale
    ), (
        "`turn_level` loss scaling requires both `group_level` and "
        "`agent_level` to be applied first, and it can only be applied once."
    )
    context["folding_scale"].append("turn_level")

    idx_to_sub_traj = batch["extra:idx_to_sub_traj"].tolist()
    traj_to_idx = {}
    # Group all flattened turns by trajectory i.
    for idx, traj in enumerate(batch["idx_to_traj"]):
        if traj not in traj_to_idx:
            traj_to_idx[traj] = []
        traj_to_idx[traj].append(idx)

    for traj, traj_idxes in traj_to_idx.items():
        sub_traj_to_idx = {}
        # Inside one trajectory, group turns by sub-trajectory / agent a.
        for idx in traj_idxes:
            sub_traj = idx_to_sub_traj[idx]
            if sub_traj not in sub_traj_to_idx:
                sub_traj_to_idx[sub_traj] = []
            sub_traj_to_idx[sub_traj].append(idx)

        for sub_traj_idxes in sub_traj_to_idx.values():
            # Count how many valid response tokens belong to each turn t of the
            # same agent a, then normalize by the agent's total token count.
            masked_counts = [
                batch["response_mask"][idx].sum().item() for idx in sub_traj_idxes
            ]
            masked_count_all = max(1, sum(masked_counts))
            for i, idx in enumerate(sub_traj_idxes):
                # `agent_scale` already applied 1 / T_{i,a}. Multiply by
                # T_{i,a} * |o_t| / sum_t |o_t| so the combined factor becomes
                # |o_t| / sum_t |o_t|.
                batch["loss_scales"][idx] *= (
                    1 * len(sub_traj_idxes) * masked_counts[i] / masked_count_all
                )
    return batch


def restore_source_dp_normalization(
    batch: DynamicActorBatch,
    context: dict,
    dp_group: torch.distributed.ProcessGroup,
    device: torch.device | str,
) -> None:
    """Retain source-DP loss weights after group redistribution and folding."""
    if "group_level" not in context["folding_scale"] or "extra:source_dp" not in batch:
        return
    world_size = torch.distributed.get_world_size(dp_group)
    sources = batch["extra:source_dp"].long()
    counts = torch.bincount(sources, minlength=world_size).to(device)
    torch.distributed.all_reduce(counts, group=dp_group)
    if len(sources) == 0:
        return
    # Normalize uniformly by global sequence count per DP rank so all groups
    # carry identical weight regardless of which source DP rank originally
    # generated them (both even and uneven DP group layouts).
    ratio = counts.sum().float().item() / (world_size * len(sources))
    context["applied_adv_scale"] = context.get("applied_adv_scale", 1.0) * ratio
    batch["advantages"] = [row * ratio for row in batch["advantages"]]


def align_finalized_minibatch_scale(
    mb_batch: DynamicActorBatch,
    *,
    real_local_trajs: int | float,
    scale_context: dict,
    dp_group: torch.distributed.ProcessGroup | None,
    device: torch.device | str,
) -> DynamicActorBatch:
    """Align finalized minibatch loss_scales to exact logical trajectory count ``G_k``.

    After ``partition_group_minibatches`` pads each DP rank to ``M_k`` rows,
    Megatron divides the minibatch gradient by ``D * M_k``. Setting outer scale
    ``gamma_k = (D * M_k) / G_k`` cancels ``M_k`` identically and makes every
    logical trajectory in minibatch ``k`` carry exact weight ``1 / G_k``,
    completely invariant to multi-row compaction splits and cross-DP dummy rows.
    """
    folding_scale = scale_context.get("folding_scale", [])
    if "group_level" not in folding_scale:
        return mb_batch

    if dp_group is not None and torch.distributed.is_initialized():
        traj_t = torch.tensor(
            float(real_local_trajs), dtype=torch.float64, device=device
        )
        torch.distributed.all_reduce(
            traj_t, op=torch.distributed.ReduceOp.SUM, group=dp_group
        )
        global_trajs = float(traj_t.item())
    else:
        global_trajs = float(real_local_trajs)

    g_k = max(1.0, global_trajs)
    m_k = len(mb_batch["input_ids"])
    dp_world_size = float(scale_context.get("data_parallel_world_size", 1))
    gamma_k = (dp_world_size * m_k) / g_k

    # Guard empty DP shard (`real_local_trajs <= 0`, `applied_adv_scale == 0.0`)
    # against `0.0 / 0.0 = NaN` contaminating all-reduced gradients.
    if real_local_trajs <= 0:
        return mb_batch

    applied_adv = float(scale_context.get("applied_adv_scale", 1.0))
    applied_ls = float(scale_context.get("applied_loss_scale", 1.0))
    if abs(applied_adv) > 0.0 and "advantages" in mb_batch:
        inv_adv = 1.0 / applied_adv
        mb_batch["advantages"] = [row * inv_adv for row in mb_batch["advantages"]]
    if "loss_scales" in mb_batch:
        ls_factor = gamma_k / (applied_ls if abs(applied_ls) > 0.0 else 1.0)
        mb_batch["loss_scales"] = [row * ls_factor for row in mb_batch["loss_scales"]]
    return mb_batch

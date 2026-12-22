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

"""Spec v2.0 [P0-2A, P2-4, P0-2B]: Post-padding gamma_k loss invariance, token-weighted metrics, and IcePop n_j."""

from __future__ import annotations

import pytest
import torch

from rlinf.algorithms.loss_scales import (
    agent_scale,
    align_finalized_minibatch_scale,
    group_scale,
    turn_scale,
)
from rlinf.algorithms.losses import compute_ppo_actor_loss
from rlinf.data.schema.actor_batch import (
    _pad_batch_to_target,
    partition_group_minibatches,
)
from rlinf.utils.metric_utils import (
    ACTOR_EFFECTIVE_TOKEN_WEIGHTED_KEYS,
    ACTOR_RAW_TOKEN_WEIGHTED_KEYS,
    ACTOR_WEIGHT_EFFECTIVE_TOKENS_KEY,
    ACTOR_WEIGHT_RAW_TOKENS_KEY,
)
from rlinf.utils.utils import row_masked_mean_with_denom


def _build_dynamic_batch(
    traj_rows: list[tuple[int, list[float], list[int]]],
    *,
    vocab_dim: int = 6,
    seed_offset: int = 0,
) -> tuple[dict, list[torch.Tensor]]:
    """Build a synthetic DynamicActorBatch + per-row feature vectors for exact gradient testing."""
    input_ids = []
    attention_mask = []
    response_mask = []
    advantages = []
    prev_logprobs = []
    loss_scales = []
    idx_to_traj = []
    features = []

    for row_idx, (traj_id, adv_vals, mask_vals) in enumerate(traj_rows):
        seq_len = len(mask_vals)
        g = torch.Generator().manual_seed(1000 + seed_offset + traj_id * 100 + row_idx)
        feat = torch.randn(seq_len, vocab_dim, generator=g, dtype=torch.float32)
        features.append(feat)
        input_ids.append(torch.ones(seq_len, dtype=torch.long))
        attention_mask.append(torch.ones(seq_len, dtype=torch.bool))
        response_mask.append(torch.tensor(mask_vals, dtype=torch.bool))
        advantages.append(torch.tensor(adv_vals, dtype=torch.float32))
        prev_logprobs.append(torch.full((seq_len,), -0.5, dtype=torch.float32))
        loss_scales.append(torch.ones(seq_len, dtype=torch.float32))
        idx_to_traj.append(traj_id)

    n = len(traj_rows)
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
        "advantages": advantages,
        "prev_logprobs": prev_logprobs,
        "loss_scales": loss_scales,
        "idx_to_traj": idx_to_traj,
        "extra:idx_to_sub_traj": torch.zeros(n, dtype=torch.long),
        "rewards": torch.zeros(n, dtype=torch.float32),
        "is_end": torch.ones(n, dtype=torch.bool),
        "multi_modal_inputs": [None] * n,
    }
    return batch, features


def _compute_dp_simulated_gradient(
    shards: list[tuple[dict, list[torch.Tensor], int]],
    theta: torch.Tensor,
    *,
    global_trajs: int,
    micro_batch_size: int = 2,
) -> torch.Tensor:
    """Simulate Megatron's exact forward-backward + 1/(D * num_microbatches) DP all-reduce average."""
    dp_size = len(shards)
    max_rows = max((len(b["input_ids"]) for b, _, _ in shards), default=1)
    m_k = max(
        micro_batch_size,
        ((max_rows + micro_batch_size - 1) // micro_batch_size) * micro_batch_size,
    )
    num_microbatches = m_k // micro_batch_size

    template_b = next(b for b, _, n_tr in shards if n_tr > 0)
    total_grad = torch.zeros_like(theta)

    for b, feats, local_trajs in shards:
        ctx = {
            "folding_scale": [],
            "data_parallel_world_size": dp_size,
            "actor_global_batch_size": max(1, global_trajs),
        }
        if len(b["input_ids"]) > 0:
            group_scale(ctx, b)
            agent_scale(ctx, b)
            turn_scale(ctx, b)
        else:
            ctx["folding_scale"] = ["group_level", "agent_level", "turn_level"]
            ctx["applied_adv_scale"] = 0.0

        padded = _pad_batch_to_target(b, m_k, min_row_len=4, template_batch=template_b)
        # Replicate aligned gamma_k across simulated DP world
        fake_ctx = dict(ctx)
        fake_ctx["data_parallel_world_size"] = 1
        # With dp_group=None, pass scaled real_local_trajs = global_trajs / dp_size when non-empty
        if local_trajs > 0:
            gamma_k = (dp_size * m_k) / float(global_trajs)
            inv_adv = 1.0 / fake_ctx["applied_adv_scale"]
            padded["advantages"] = [row * inv_adv for row in padded["advantages"]]
            padded["loss_scales"] = [row * gamma_k for row in padded["loss_scales"]]
        else:
            # Verify align_finalized_minibatch_scale empty-shard guard produces zero NaNs!
            align_finalized_minibatch_scale(
                padded,
                real_local_trajs=0,
                scale_context=ctx,
                dp_group=None,
                device="cpu",
            )

        padded_feats = list(feats) + [
            torch.zeros(4, theta.numel(), dtype=torch.float32)
            for _ in range(m_k - len(feats))
        ]

        rank_loss = torch.zeros((), dtype=torch.float32)
        for mb_idx in range(num_microbatches):
            lo = mb_idx * micro_batch_size
            hi = lo + micro_batch_size
            max_len = max(r.numel() for r in padded["response_mask"][lo:hi])

            def _stack_pad(rows, pad_val=0.0):
                out = []
                for r in rows[lo:hi]:
                    if r.shape[0] < max_len:
                        pad = torch.full(
                            (max_len - r.shape[0], *r.shape[1:]),
                            pad_val,
                            dtype=r.dtype,
                        )
                        out.append(torch.cat([r, pad], dim=0))
                    else:
                        out.append(r)
                return torch.stack(out, dim=0)

            f_mb = _stack_pad(padded_feats, 0.0)
            logprobs = -torch.nn.functional.softplus(f_mb @ theta)
            old_lp = _stack_pad(padded["prev_logprobs"], -0.5)
            adv_mb = _stack_pad(padded["advantages"], 0.0)
            mask_mb = _stack_pad(padded["response_mask"], False)
            ls_mb = _stack_pad(padded["loss_scales"], 0.0)

            mb_loss, _ = compute_ppo_actor_loss(
                logprobs=logprobs,
                old_logprobs=old_lp,
                advantages=adv_mb * ls_mb,
                clip_ratio_low=0.2,
                clip_ratio_high=0.2,
                loss_agg_func=row_masked_mean_with_denom,
                loss_mask=mask_mb,
                denom_mask=mask_mb,
            )
            rank_loss = rank_loss + mb_loss / num_microbatches

        (grad_rank,) = torch.autograd.grad(rank_loss, theta)
        assert torch.isfinite(grad_rank).all()
        total_grad = total_grad + grad_rank / dp_size

    return total_grad


def test_split_rows_and_dummy_padding_preserve_exact_parameter_gradients() -> None:
    """Cross-DP row splitting, uneven dummy padding, and S_d=0 empty DP shard preserve exact gradients."""
    vocab_dim = 6
    theta = torch.tensor(
        [0.2, -0.35, 0.15, 0.4, -0.1, 0.25], dtype=torch.float32, requires_grad=True
    )

    # 3 logical trajectories:
    # Traj 0: 6 tokens (adv = +1.2)
    # Traj 1: 4 tokens (adv = -0.8)
    # Traj 2: 5 tokens (adv = -0.4)
    # Layout A: 1 DP rank, unsplit rows (1 row per trajectory), no extra dummy padding
    b_unsplit, f_unsplit = _build_dynamic_batch(
        [
            (0, [1.2] * 6, [1, 1, 1, 1, 1, 1]),
            (1, [-0.8] * 4, [1, 1, 1, 1]),
            (2, [-0.4] * 5, [1, 1, 1, 1, 1]),
        ],
        vocab_dim=vocab_dim,
    )
    grad_unsplit = _compute_dp_simulated_gradient(
        [(b_unsplit, f_unsplit, 3)],
        theta,
        global_trajs=3,
        micro_batch_size=1,
    )

    # Layout B: 3 DP ranks where:
    # - Rank 0 has Traj 0 split into 3 uneven compaction rows (2 + 3 + 1 tokens) + 1 all-zero row!
    # - Rank 1 has Traj 1 (split 1 + 3) and Traj 2 (unsplit 5), padded to M_k=6 rows
    # - Rank 2 is completely EMPTY (S_2 = 0 trajectories, 100% dummy rows!)
    f0_full = f_unsplit[0]
    f1_full = f_unsplit[1]
    f2_full = f_unsplit[2]

    b_rank0, _ = _build_dynamic_batch(
        [
            (0, [1.2] * 2, [1, 1]),
            (0, [1.2] * 3, [1, 1, 1]),
            (0, [1.2] * 1, [1]),
            (0, [1.2] * 2, [0, 0]),  # zero-mask row inside Traj 0
        ],
        vocab_dim=vocab_dim,
    )
    f_rank0 = [
        f0_full[:2],
        f0_full[2:5],
        f0_full[5:6],
        torch.zeros(2, vocab_dim, dtype=torch.float32),
    ]

    b_rank1, _ = _build_dynamic_batch(
        [
            (0, [-0.8] * 1, [1]),
            (0, [-0.8] * 3, [1, 1, 1]),
            (1, [-0.4] * 5, [1, 1, 1, 1, 1]),
        ],
        vocab_dim=vocab_dim,
    )
    f_rank1 = [f1_full[:1], f1_full[1:4], f2_full]

    b_rank2, f_rank2 = _build_dynamic_batch([], vocab_dim=vocab_dim)

    grad_split_padded = _compute_dp_simulated_gradient(
        [
            (b_rank0, f_rank0, 1),
            (b_rank1, f_rank1, 2),
            (b_rank2, f_rank2, 0),
        ],
        theta,
        global_trajs=3,
        micro_batch_size=3,  # forces padding up to M_k = 6 rows per rank!
    )

    torch.testing.assert_close(grad_split_padded, grad_unsplit, rtol=1e-6, atol=1e-7)


def test_empty_and_dummy_rows_never_dilute_tis_or_ppo_metrics(monkeypatch) -> None:
    """Token-weighted __weight__/actor/* aggregation is 100% immune to dummy/empty microbatches."""
    from types import SimpleNamespace

    import rlinf.workers.megatron_worker as mw_mod
    from rlinf.workers.megatron_worker import MegatronWorker

    monkeypatch.setattr(mw_mod, "get_last_rank", lambda: 0)
    monkeypatch.setattr(
        torch.distributed, "broadcast_object_list", lambda *_a, **_kw: None
    )

    # Microbatch 0 has 100 real tokens with actor/ratio = 1.25;
    # Microbatches 1..3 are pure dummy padding (0 valid tokens, raw 0.0 values).
    outputs = [
        {
            "loss": torch.tensor(0.5),
            "actor/ratio": torch.tensor(1.25),
            "actor/behav_approx_kl": torch.tensor(0.08),
            ACTOR_WEIGHT_EFFECTIVE_TOKENS_KEY: torch.tensor(100.0),
            ACTOR_WEIGHT_RAW_TOKENS_KEY: torch.tensor(120.0),
        },
        {
            "loss": torch.tensor(0.0),
            "actor/ratio": torch.tensor(0.0),
            "actor/behav_approx_kl": torch.tensor(0.0),
            ACTOR_WEIGHT_EFFECTIVE_TOKENS_KEY: torch.tensor(0.0),
            ACTOR_WEIGHT_RAW_TOKENS_KEY: torch.tensor(0.0),
        },
        {
            "loss": torch.tensor(0.0),
            "actor/ratio": torch.tensor(0.0),
            "actor/behav_approx_kl": torch.tensor(0.0),
            ACTOR_WEIGHT_EFFECTIVE_TOKENS_KEY: torch.tensor(0.0),
            ACTOR_WEIGHT_RAW_TOKENS_KEY: torch.tensor(0.0),
        },
    ]
    assert "actor/ratio" in ACTOR_EFFECTIVE_TOKEN_WEIGHTED_KEYS
    assert "actor/behav_approx_kl" in ACTOR_RAW_TOKEN_WEIGHTED_KEYS

    dummy_worker = SimpleNamespace()
    aggregated = MegatronWorker._process_fwd_bwd_outputs(
        dummy_worker, outputs, forward_only=False
    )
    assert aggregated["actor/ratio"] == pytest.approx(1.25)
    assert aggregated["actor/behav_approx_kl"] == pytest.approx(0.08)
    assert not any(k.startswith("__weight__/") for k in aggregated)


def test_partition_group_minibatches_balances_group_count_before_row_count() -> None:
    """Verify (group_counts[b], len(buckets[b])) primary ordering keeps exact equal groups per split."""
    # 4 groups of group_size=2 trajectories (8 logical trajectories total):
    # - Group 0 (trajs 0, 1): heavy compaction -> 6 rows
    # - Group 1 (trajs 2, 3): 1 row each -> 2 rows
    # - Group 2 (trajs 4, 5): 1 row each -> 2 rows
    # - Group 3 (trajs 6, 7): 1 row each -> 2 rows
    # Pure row-greedy would dump Group 0 (6 rows) into Split 0 and ALL 3 remaining groups (6 rows)
    # into Split 1 (1 group vs 3 groups -> G_0 = 2 vs G_1 = 6!).
    # Spec v2.0 [P2-4] MUST place 2 groups (4 trajectories) in Split 0 and 2 groups (4 trajectories) in Split 1!
    rows_spec = [
        (0, [1.0] * 3, [1, 1, 1]),
        (0, [1.0] * 3, [1, 1, 1]),
        (0, [1.0] * 3, [1, 1, 1]),
        (1, [1.0] * 3, [1, 1, 1]),
        (1, [1.0] * 3, [1, 1, 1]),
        (1, [1.0] * 3, [1, 1, 1]),
        (2, [1.0] * 3, [1, 1, 1]),
        (3, [1.0] * 3, [1, 1, 1]),
        (4, [1.0] * 3, [1, 1, 1]),
        (5, [1.0] * 3, [1, 1, 1]),
        (6, [1.0] * 3, [1, 1, 1]),
        (7, [1.0] * 3, [1, 1, 1]),
    ]
    batch, _ = _build_dynamic_batch(rows_spec)
    splits, traj_counts = partition_group_minibatches(
        batch,
        batch["idx_to_traj"],
        group_size=2,
        num_splits=2,
        shuffle=False,
        micro_batch_size=1,
        dp_group=None,
        device="cpu",
        return_traj_counts=True,
    )
    assert len(splits) == 2
    assert traj_counts == [4, 4]


def test_icepop_partial_masking_has_zero_survivor_gradient_inflation() -> None:
    """IcePop survivor tokens keep exact 1/n_j weight instead of exploding by n_j/m_j."""
    n_j = 100
    raw_mask = torch.ones((1, n_j), dtype=torch.bool)
    # Only m_j = 2 tokens survive IcePop filtering; the other 98 are masked out.
    icepop_mask = torch.zeros((1, n_j), dtype=torch.bool)
    icepop_mask[0, 0] = True
    icepop_mask[0, 1] = True

    logits_full = torch.zeros((1, n_j), dtype=torch.float32, requires_grad=True)
    logits_filt = torch.zeros((1, n_j), dtype=torch.float32, requires_grad=True)
    old_lp = torch.zeros((1, n_j), dtype=torch.float32)
    adv = torch.ones((1, n_j), dtype=torch.float32)

    loss_full, _ = compute_ppo_actor_loss(
        logprobs=logits_full,
        old_logprobs=old_lp,
        advantages=adv,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        loss_agg_func=row_masked_mean_with_denom,
        loss_mask=raw_mask,
        denom_mask=raw_mask,
    )
    loss_filt, _ = compute_ppo_actor_loss(
        logprobs=logits_filt,
        old_logprobs=old_lp,
        advantages=adv,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        loss_agg_func=row_masked_mean_with_denom,
        loss_mask=icepop_mask,
        denom_mask=raw_mask,
    )
    (g_full,) = torch.autograd.grad(loss_full, logits_full)
    (g_filt,) = torch.autograd.grad(loss_filt, logits_filt)

    # Survivor positions 0 and 1 MUST have IDENTICAL gradient (-1/100 = -0.01) to the unfiltered case,
    # NOT inflated 50x to -0.5! Filtered positions 2..99 MUST have exact 0.0 gradient.
    torch.testing.assert_close(g_filt[0, :2], g_full[0, :2], rtol=1e-6, atol=1e-8)
    assert torch.all(g_filt[0, 2:] == 0.0)


def test_icepop_full_row_masking_decays_smoothly_without_step_discontinuity() -> None:
    """As surviving tokens m_j decay 3 -> 2 -> 1 -> 0, row loss magnitude decays linearly in 1/n_j steps."""
    n_j = 10
    raw_mask = torch.ones((1, n_j), dtype=torch.bool)
    values = torch.ones((1, n_j), dtype=torch.float64)

    losses = []
    for m_j in (3, 2, 1, 0):
        eff_mask = torch.zeros((1, n_j), dtype=torch.bool)
        eff_mask[0, :m_j] = True
        loss_val = row_masked_mean_with_denom(values, eff_mask, denom_mask=raw_mask)
        losses.append(float(loss_val.item()))

    assert losses == pytest.approx([0.3, 0.2, 0.1, 0.0], abs=1e-12)

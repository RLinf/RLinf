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

"""Top-K score centering correction for asynchronous off-policy rollouts.

Models the sampler tail as the trainer tail rescaled by ``rho`` so that
on-policy heads contribute zero correction while stale sampler distributions
are centered against the current trainer logits.
"""

from __future__ import annotations

from collections.abc import Callable

import torch


def score_centering_weight_fn(
    rollout_is: str | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the identity importance-sampling weight for score centering."""
    if rollout_is is not None:
        raise ValueError(
            "Top-K score centering currently composes with no importance "
            f"sampling, got {rollout_is!r}."
        )
    return torch.ones_like


def score_centering_correction(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    weight_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the per-token centering term and both head masses.

    Args:
        train_head_log_probs: Trainer log probabilities at the sampler head,
            shape ``[N, K]``, with gradient.
        sampler_head_log_probs: Sampler log probabilities at the same ids.
        weight_fn: Ratio weight. Defaults to no importance sampling.
        eps: Floor for tail masses.

    Returns:
        Correction ``[N]``, sampler head mass ``[N]``, and trainer head mass.
    """
    if weight_fn is None:
        weight_fn = score_centering_weight_fn()
    train_head_log_probs = train_head_log_probs.float()
    with torch.no_grad():
        trainer_prob = train_head_log_probs.exp()
        sampler_prob = sampler_head_log_probs.float().exp()
        trainer_mass = trainer_prob.sum(-1)
        sampler_mass = sampler_prob.sum(-1)
        rho = (1 - sampler_mass).clamp_min(eps) / (1 - trainer_mass).clamp_min(eps)
        alpha = rho * weight_fn(1.0 / rho)
        head_weights = weight_fn(
            (train_head_log_probs - sampler_head_log_probs.float()).exp()
        )
        residual = sampler_prob * head_weights - alpha.unsqueeze(-1) * trainer_prob
    correction = (residual * train_head_log_probs).sum(-1)
    return correction, sampler_mass, trainer_mass


def gather_train_head_logprobs(
    logits: torch.Tensor,
    response_masks: list[torch.Tensor],
    rollout_topk_ids: list[torch.Tensor],
    *,
    lengths: list[int],
    packed: bool = False,
) -> list[torch.Tensor]:
    """Gather temperature-scaled trainer log-probs at sampler top-K head ids.

    Args:
        logits: Temperature-scaled LM logits of shape ``[1, sum(lengths), V]``
            when ``packed=True``, or ``[B, max_len, V]`` when ``packed=False``.
        response_masks: Per-row boolean/binary mask of response positions.
        rollout_topk_ids: Per-row sampler top-K token ids of shape
            ``[num_resp_i, K]``.
        lengths: True unpadded token length of each row.
        packed: Whether rows are concatenated along dim 1 of ``logits[0]``.

    Returns:
        Per-row trainer head log-prob tensors ``[num_resp_i, K]`` in FP32 with
        gradients attached to ``logits``.
    """
    if len(rollout_topk_ids) != len(lengths) or len(response_masks) != len(lengths):
        raise ValueError(
            "Score centering row count mismatch: "
            f"lengths={len(lengths)}, response_masks={len(response_masks)}, "
            f"rollout_topk_ids={len(rollout_topk_ids)}."
        )
    train_head_rows: list[torch.Tensor] = []
    offset = 0
    for row_idx, (length, mask_row, topk_ids_row) in enumerate(
        zip(lengths, response_masks, rollout_topk_ids)
    ):
        if packed:
            row_logits = logits[0, offset : offset + length, :]
            offset += length
        else:
            row_logits = logits[row_idx, :length, :]
        resp_pos = (
            mask_row[:length]
            .to(device=logits.device, dtype=torch.bool)
            .nonzero(as_tuple=False)
            .flatten()
        )
        head_ids = topk_ids_row.to(device=logits.device, dtype=torch.long)
        if head_ids.ndim != 2 or head_ids.shape[0] != resp_pos.numel():
            raise ValueError(
                f"Score centering rollout_topk_ids shape mismatch on row {row_idx}: "
                f"got {tuple(head_ids.shape)}, expected ({resp_pos.numel()}, K)."
            )
        k = int(head_ids.shape[-1])
        if resp_pos.numel() == 0:
            train_head_rows.append(row_logits.new_zeros((0, k), dtype=torch.float32))
            continue
        valid = resp_pos > 0
        if not bool(valid.any()):
            train_head_rows.append(
                row_logits.new_zeros((resp_pos.numel(), k), dtype=torch.float32)
            )
            continue
        predict_from = resp_pos[valid] - 1
        sel_logits = row_logits[predict_from].float()
        log_z = torch.logsumexp(sel_logits, dim=-1, keepdim=True)
        gathered = sel_logits.gather(-1, head_ids[valid]) - log_z
        if bool(valid.all()):
            train_head = gathered
        else:
            train_head = row_logits.new_zeros(
                (resp_pos.numel(), k), dtype=torch.float32
            ).index_copy(0, valid.nonzero(as_tuple=False).flatten(), gathered)
        train_head_rows.append(train_head)
    return train_head_rows


def build_score_centering_kwargs(
    logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
    train_head_rows: list[torch.Tensor] | None,
    raw_topk_logprobs: list[torch.Tensor] | None,
    *,
    device: torch.device | int,
) -> dict[str, torch.Tensor]:
    """Compute top-K score-centering correction tensors for one micro-batch."""
    if train_head_rows is None or raw_topk_logprobs is None:
        raise RuntimeError(
            "algorithm.score_centering=True requires rollout_topk_ids "
            "and rollout_topk_logprobs on every training micro-batch; got "
            f"train_head_rows={'present' if train_head_rows is not None else 'None'}, "
            f"rollout_topk_logprobs={'present' if raw_topk_logprobs is not None else 'None'}."
        )
    sc_corr = logprobs.new_zeros(logprobs.shape, dtype=torch.float32)
    sc_sampler_mass = logprobs.new_zeros(logprobs.shape, dtype=torch.float32)
    sc_train_mass = logprobs.new_zeros(logprobs.shape, dtype=torch.float32)
    for row_idx, (train_head, sampler_head) in enumerate(
        zip(train_head_rows, raw_topk_logprobs)
    ):
        resp_pos = loss_mask[row_idx].nonzero(as_tuple=False).flatten()
        if resp_pos.numel() == 0:
            continue
        if (
            train_head.shape[0] != resp_pos.numel()
            or sampler_head.shape[0] != resp_pos.numel()
        ):
            raise ValueError(
                f"Score centering top-K head length mismatch on row {row_idx}: "
                f"train_head={train_head.shape[0]}, "
                f"sampler_head={sampler_head.shape[0]}, "
                f"expected response tokens={resp_pos.numel()}."
            )
        corr, s_mass, t_mass = score_centering_correction(
            train_head,
            sampler_head.to(device=device, dtype=torch.float32),
        )
        sc_corr[row_idx, resp_pos] = corr
        sc_sampler_mass[row_idx, resp_pos] = s_mass
        sc_train_mass[row_idx, resp_pos] = t_mass
    return {
        "sc_correction": sc_corr,
        "sc_sampler_head_mass": sc_sampler_mass,
        "sc_train_head_mass": sc_train_mass,
    }

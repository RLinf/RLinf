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

import torch


def score_centering_correction(
    train_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    *,
    eps: float = 1e-6,
    max_rho: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the per-token centering term and both head masses.

    Args:
        train_head_log_probs: Trainer log probabilities at the sampler head,
            shape ``[N, K]``, with gradient.
        sampler_head_log_probs: Sampler log probabilities at the same ids,
            shape ``[N, K]``.
        eps: Minimum trainer tail mass below which tail rescaling falls back to
            ``rho = 1.0`` to avoid exploding residuals on peaked tokens.
        max_rho: Upper bound on the tail mass ratio ``rho`` to keep residuals
            and FP32 backward precision well-conditioned.

    Returns:
        Correction ``[N]``, sampler head mass ``[N]``, and trainer head mass.
    """
    train_head_log_probs = train_head_log_probs.float()
    with torch.no_grad():
        trainer_prob = train_head_log_probs.to(dtype=torch.float64).exp()
        sampler_prob = sampler_head_log_probs.to(dtype=torch.float64).exp()
        trainer_mass = trainer_prob.sum(-1)
        sampler_mass = sampler_prob.sum(-1)
        trainer_tail = (1.0 - trainer_mass).clamp_min(0.0)
        sampler_tail = (1.0 - sampler_mass).clamp_min(0.0)
        rho = torch.where(
            trainer_tail > eps,
            (sampler_tail / trainer_tail.clamp_min(eps)).clamp(max=max_rho),
            torch.ones_like(trainer_tail),
        )
        residual = (sampler_prob - rho.unsqueeze(-1) * trainer_prob).to(
            dtype=torch.float32
        )
        sampler_mass_f32 = sampler_mass.to(dtype=torch.float32)
        trainer_mass_f32 = trainer_mass.to(dtype=torch.float32)
    safe_train_log_probs = torch.where(
        residual != 0,
        train_head_log_probs,
        torch.zeros_like(train_head_log_probs),
    )
    correction = (residual * safe_train_log_probs).sum(-1)
    return correction, sampler_mass_f32, trainer_mass_f32


def gather_train_head_logprobs(
    logits: torch.Tensor,
    response_masks: list[torch.Tensor],
    rollout_topk_ids: list[torch.Tensor],
    *,
    lengths: list[int],
    packed: bool = False,
    chunk_size: int = 1024,
) -> list[torch.Tensor]:
    """Gather temperature-scaled trainer log-probs at sampler top-K head ids.

    Args:
        logits: Temperature-scaled LM logits of shape ``[1, sum(lengths), V]``
            when ``packed=True``, or ``[B, max_len, V]`` when ``packed=False``.
        response_masks: Per-row boolean/binary mask of response positions.
        rollout_topk_ids: Per-row sampler top-K token ids of shape
            ``[num_resp_i, K]`` (or ``(0,)`` / ``(0, K)`` for 0-response rows).
        lengths: True unpadded token length of each row.
        packed: Whether rows are concatenated along dim 1 of ``logits[0]``.
        chunk_size: Maximum response tokens converted to FP32 per logsumexp
            chunk to bound peak activation memory on large vocabularies.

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
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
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
        if resp_pos.numel() == 0:
            if head_ids.ndim not in (1, 2) or head_ids.shape[0] != 0:
                raise ValueError(
                    f"Score centering rollout_topk_ids shape mismatch on row {row_idx}: "
                    f"got {tuple(head_ids.shape)}, expected (0, K)."
                )
            k = int(head_ids.shape[-1]) if head_ids.ndim == 2 else 0
            train_head_rows.append(row_logits.new_zeros((0, k), dtype=torch.float32))
            continue
        if head_ids.ndim != 2 or head_ids.shape[0] != resp_pos.numel():
            raise ValueError(
                f"Score centering rollout_topk_ids shape mismatch on row {row_idx}: "
                f"got {tuple(head_ids.shape)}, expected ({resp_pos.numel()}, K)."
            )
        k = int(head_ids.shape[-1])
        valid = resp_pos > 0
        if not bool(valid.any()):
            train_head_rows.append(
                row_logits.new_zeros((resp_pos.numel(), k), dtype=torch.float32)
            )
            continue
        predict_from = resp_pos[valid] - 1
        valid_heads = head_ids[valid]
        num_valid = int(predict_from.numel())
        gathered_chunks: list[torch.Tensor] = []
        for start in range(0, num_valid, chunk_size):
            end = min(start + chunk_size, num_valid)
            chunk_logits = row_logits[predict_from[start:end]].float()
            log_z = torch.logsumexp(chunk_logits, dim=-1, keepdim=True)
            gathered_chunks.append(
                chunk_logits.gather(-1, valid_heads[start:end]) - log_z
            )
        gathered = (
            gathered_chunks[0]
            if len(gathered_chunks) == 1
            else torch.cat(gathered_chunks, dim=0)
        )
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
    batch_rows = logprobs.shape[0]
    if len(train_head_rows) != batch_rows or len(raw_topk_logprobs) != batch_rows:
        raise ValueError(
            "Score centering batch row count mismatch: "
            f"logprobs={batch_rows}, train_head_rows={len(train_head_rows)}, "
            f"rollout_topk_logprobs={len(raw_topk_logprobs)}."
        )
    sc_corr = logprobs.new_zeros(logprobs.shape, dtype=torch.float32)
    sc_sampler_mass = logprobs.new_zeros(logprobs.shape, dtype=torch.float32)
    sc_train_mass = logprobs.new_zeros(logprobs.shape, dtype=torch.float32)
    for row_idx, (train_head, sampler_head) in enumerate(
        zip(train_head_rows, raw_topk_logprobs, strict=True)
    ):
        resp_pos = (
            loss_mask[row_idx].to(dtype=torch.bool).nonzero(as_tuple=False).flatten()
        )
        if resp_pos.numel() == 0:
            if train_head.shape[0] != 0 or sampler_head.shape[0] != 0:
                raise ValueError(
                    f"Score centering top-K head length mismatch on row {row_idx}: "
                    f"train_head={train_head.shape[0]}, "
                    f"sampler_head={sampler_head.shape[0]}, "
                    "expected response tokens=0."
                )
            continue
        if (
            train_head.shape[0] != resp_pos.numel()
            or sampler_head.shape != train_head.shape
        ):
            raise ValueError(
                f"Score centering top-K head shape mismatch on row {row_idx}: "
                f"train_head={tuple(train_head.shape)}, "
                f"sampler_head={tuple(sampler_head.shape)}, "
                f"expected response tokens={resp_pos.numel()}."
            )
        # Position 0 has no preceding logit in causal LMs; skip it so dummy 0.0
        # entries cannot inflate trainer_mass to K.
        valid = resp_pos > 0
        if not bool(valid.any()):
            continue
        corr, s_mass, t_mass = score_centering_correction(
            train_head[valid],
            sampler_head.to(device=device, dtype=torch.float32)[valid],
        )
        valid_pos = resp_pos[valid]
        sc_corr[row_idx, valid_pos] = corr
        sc_sampler_mass[row_idx, valid_pos] = s_mass
        sc_train_mass[row_idx, valid_pos] = t_mass
    return {
        "sc_correction": sc_corr,
        "sc_sampler_head_mass": sc_sampler_mass,
        "sc_train_head_mass": sc_train_mass,
    }

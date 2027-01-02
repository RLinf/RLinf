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

from typing import Callable, Optional

import torch

from rlinf.algorithms.registry import register_policy_loss
from rlinf.algorithms.utils import (
    apply_importance_sampling_correction,
    huber_loss,
    resolve_clip_ratio_c,
)
from rlinf.utils.metric_utils import (
    compute_critic_explained_variance_stats,
)
from rlinf.utils.utils import masked_mean, masked_mean_ratio, masked_reduce


def _aggregate_loss(
    values: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    loss_agg_func: Callable[..., torch.Tensor],
    loss_mask_ratio: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if loss_mask_ratio is not None:
        return masked_mean_ratio(values, loss_mask, loss_mask_ratio)
    return loss_agg_func(values, loss_mask)


def compute_decoupled_ppo_actor_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    clip_ratio_low: float,
    clip_ratio_high: float,
    advantages: torch.Tensor,
    proximal_logprobs: Optional[torch.Tensor] = None,
    versions: Optional[torch.Tensor] = None,
    current_version: Optional[float] = None,
    loss_mask: Optional[torch.Tensor] = None,
    clip_ratio_c: Optional[float] = None,
    loss_agg_func: Optional[Callable[..., torch.Tensor]] = masked_mean,
    loss_mask_ratio: Optional[torch.Tensor] = None,
    critic_warmup: Optional[bool] = False,
    behave_weight_threshold: Optional[float] = None,
    clip_log_ratio_min: Optional[float] = None,
    clip_log_ratio_max: Optional[float] = None,
    **kwargs,
) -> tuple[torch.Tensor, dict]:
    """Compute actor loss for decoupled PPO with optional proximal policy anchor."""
    clip_ratio_c = resolve_clip_ratio_c(clip_ratio_c)
    assert logprobs.dtype == torch.float32, (
        "logprobs must be float32 to keep numerical stability"
    )
    assert old_logprobs.dtype == torch.float32, (
        "old_logprobs must be float32 to keep numerical stability"
    )
    assert advantages.dtype == torch.float32, (
        "advantages must be float32 to keep numerical stability"
    )

    if loss_mask is None:
        loss_mask = torch.ones_like(logprobs).bool()

    if proximal_logprobs is None:
        if versions is None or current_version is None:
            proximal_logprobs = old_logprobs.detach()
        else:
            v_behav = versions.float()
            v_theta = float(current_version)
            v_prox = v_theta - 1.0

            version_diff = v_theta - v_behav
            version_gap = v_prox - v_behav
            generated_tokens_mask = versions >= 0
            alpha = torch.where(
                (version_diff > 0) & generated_tokens_mask,
                version_gap / version_diff,
                torch.zeros_like(v_behav),
            )
            while alpha.dim() < logprobs.dim():
                alpha = alpha.unsqueeze(-1)
            alpha = torch.clamp(alpha, 0.0, 1.0)
            proximal_logprobs = (
                old_logprobs + alpha * (logprobs - old_logprobs)
            ).detach()

    assert proximal_logprobs.dtype == torch.float32, (
        "proximal_logprobs must be float32 to keep numerical stability"
    )

    log_ratio = torch.where(loss_mask, logprobs - proximal_logprobs, 0.0)
    if clip_log_ratio_min is not None:
        log_ratio = torch.clamp(log_ratio, min=clip_log_ratio_min)
    if clip_log_ratio_max is not None:
        log_ratio = torch.clamp(log_ratio, max=clip_log_ratio_max)
    proximal_ratio = torch.where(loss_mask, torch.exp(log_ratio), 0.0)
    clipped_proximal_ratio = torch.clamp(
        proximal_ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high
    )

    pg_loss1 = -advantages * proximal_ratio
    pg_loss2 = -advantages * clipped_proximal_ratio
    pg_loss = torch.max(pg_loss1, pg_loss2)

    if clip_ratio_c is not None:
        pg_loss3 = torch.sign(advantages) * clip_ratio_c * advantages
        dual_clip_mask = pg_loss3.detach() < pg_loss.detach()
        pg_loss = torch.min(pg_loss, pg_loss3)
    else:
        dual_clip_mask = torch.zeros_like(pg_loss, dtype=torch.bool)

    behav_weight = torch.exp(
        torch.where(loss_mask, proximal_logprobs - old_logprobs, 0.0)
    )
    behav_mask = (
        (behav_weight <= behave_weight_threshold).logical_and(loss_mask)
        if behave_weight_threshold is not None
        else loss_mask
    )

    pg_loss = _aggregate_loss(
        pg_loss * behav_weight, behav_mask, loss_agg_func, loss_mask_ratio
    )
    if critic_warmup:
        pg_loss = torch.tensor(0.0, device=pg_loss.device)

    # Broadcast the masks to the metric tensors' width before reducing. In
    # token_level mode `proximal_ratio` and friends carry an extra action_dim
    # axis while loss_mask is [bsz, num_chunks, 1]; normalizing a full-width sum
    # by the un-broadcast mask count would inflate every per-element metric by
    # action_dim (issue #1471). Expanding the mask makes `masked_mean` divide by
    # the same elements it sums over. behav_mask is expanded the same way so
    # `behav_clip_fraction` (a ratio of two counts) stays on a consistent basis.
    metric_mask = loss_mask
    metric_behav_mask = behav_mask
    if (
        len(proximal_ratio.shape) > 2
        and loss_mask.shape[-1] == 1
        and proximal_ratio.shape[-1] > 1
    ):
        metric_mask = loss_mask.expand_as(proximal_ratio)
        metric_behav_mask = behav_mask.expand_as(proximal_ratio)
    metric_mask_count = metric_mask.count_nonzero() or 1
    metric_behav_mask_count = metric_behav_mask.count_nonzero() or 1

    with torch.no_grad():
        clip_fraction = masked_mean((pg_loss1 < pg_loss2).float(), metric_mask)
        dual_clip_fraction = masked_mean(dual_clip_mask.float(), metric_mask)
        proximal_approx_kl = -masked_mean(log_ratio.detach(), metric_mask)
        behav_approx_kl = -masked_mean(
            proximal_logprobs - old_logprobs, metric_behav_mask
        )
        behav_clip_fraction = 1.0 - (metric_behav_mask_count / metric_mask_count)

    metrics_data = {
        "actor/policy_loss": pg_loss.detach(),
        "actor/proximal_ratio": masked_mean(proximal_ratio.detach(), metric_mask),
        "actor/clipped_proximal_ratio": masked_mean(
            clipped_proximal_ratio.detach(), metric_mask
        ),
        "actor/clip_fraction": clip_fraction,
        "actor/dual_clip_fraction": dual_clip_fraction,
        "actor/behav_clip_fraction": behav_clip_fraction,
        "actor/proximal_approx_kl": proximal_approx_kl,
        "actor/behav_approx_kl": behav_approx_kl,
    }
    if (
        versions is not None
        and current_version is not None
        and versions.shape == metric_mask.shape
        and metric_mask.any()
    ):
        metrics_data["actor/average_version"] = versions[metric_mask].float().mean()
        metrics_data["actor/current_version"] = torch.tensor(
            float(current_version), device=logprobs.device
        )

    return pg_loss, metrics_data


def compute_ppo_actor_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    clip_ratio_low: float | torch.Tensor,
    clip_ratio_high: float | torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    clip_ratio_c: Optional[float] = None,
    loss_agg_func: Optional[Callable[..., torch.Tensor]] = masked_mean,
    loss_mask_ratio: Optional[torch.Tensor] = None,
    critic_warmup: Optional[bool] = False,
    clip_log_ratio_min: Optional[float] = None,
    clip_log_ratio_max: Optional[float] = None,
    fast_path_zero_loss_mask: Optional[bool] = False,
    log_logprob_diagnostics: bool = False,
    rollout_logprobs: Optional[torch.Tensor] = None,
    importance_sampling_clip: Optional[float] = None,
    importance_sampling_fix: Optional[bool] = None,
    **kwargs,
) -> tuple[torch.Tensor, dict]:
    """
    Compute PPO actor loss function.

    Args:
        logprobs (torch.FloatTensor): Log probabilities of actions.
        old_logprobs (torch.FloatTensor): Old log probabilities of actions.
        clip_ratio_low (float | torch.Tensor): Lower bound of clipping ratio
            (scalar or per-entry tensor matching ``logprobs``).
        clip_ratio_high (float | torch.Tensor): Upper bound of clipping ratio
            (scalar or per-entry tensor matching ``logprobs``).
        advantages (torch.FloatTensor): GAE (normalized) advantages.
        loss_mask (Optional[torch.BoolTensor], optional): Mask for valid entries. Defaults to None.
        clip_ratio_c (Optional[float], optional): Optional clipping coefficient. Defaults to None.
        loss_agg_func (callable, optional): Aggregation function (e.g., masked_mean). Defaults to None.
        loss_mask_ratio (Optional[torch.Tensor], optional): Reciprocal per-step loss weight; when given, the loss is ``masked_mean_ratio``. Defaults to None.
        fast_path_zero_loss_mask (Optional[bool], optional): Return a differentiable
            zero when the entire loss mask is empty. Defaults to False.
        rollout_logprobs (Optional[torch.Tensor], optional): Log probabilities from
            the rollout behavior policy. Defaults to None.
        importance_sampling_clip (Optional[float], optional): Upper bound for the
            actor-to-rollout importance-sampling ratio. Defaults to None.
        importance_sampling_fix (Optional[bool], optional): Whether to apply
            rollout-to-actor importance-sampling correction. When omitted (``None``),
            enabled whenever ``rollout_logprobs`` is provided.

    Returns:
        Tuple[torch.Tensor, Dict]: (actor_loss, metrics_dict)
    """
    clip_ratio_c = resolve_clip_ratio_c(clip_ratio_c)
    apply_importance_sampling = (
        rollout_logprobs is not None
        if importance_sampling_fix is None
        else bool(importance_sampling_fix)
    )
    # Optional diagnostics use the full path to keep metric keys consistent across DP.
    if (
        fast_path_zero_loss_mask
        and not log_logprob_diagnostics
        and not apply_importance_sampling
        and loss_mask is not None
        and not loss_mask.any()
    ):
        return logprobs.masked_fill(~loss_mask, 0.0).sum(), {
            "actor/policy_loss": torch.tensor(0.0, device=logprobs.device),
            "actor/policy_loss_abs": torch.tensor(0.0, device=logprobs.device),
            "actor/ratio": torch.tensor(0.0, device=logprobs.device),
            "actor/ratio_abs": torch.tensor(0.0, device=logprobs.device),
            "actor/clipped_ratio": torch.tensor(0.0, device=logprobs.device),
            "actor/dual_cliped_ratio": torch.tensor(0.0, device=logprobs.device),
            "actor/approx_kl": torch.tensor(0.0, device=logprobs.device),
            "actor/clip_fraction": torch.tensor(0.0, device=logprobs.device),
            "actor/dual_clip_fraction": torch.tensor(0.0, device=logprobs.device),
        }

    if loss_mask is None:
        loss_mask = torch.ones_like(logprobs).bool()

    assert logprobs.dtype == torch.float32, (
        "logprobs must be float32 to keep numerical stability"
    )
    assert old_logprobs.dtype == torch.float32, (
        "old_logprobs must be float32 to keep numerical stability"
    )
    assert advantages.dtype == torch.float32, (
        "advantages must be float32 to keep numerical stability"
    )

    importance_sampling_metrics = {}
    if apply_importance_sampling:
        if rollout_logprobs is None:
            raise ValueError(
                "rollout_logprobs is required when importance_sampling_fix is True"
            )
        assert rollout_logprobs.dtype == torch.float32, (
            "rollout_logprobs must be float32 to keep numerical stability"
        )
        if importance_sampling_clip is None:
            raise ValueError(
                "importance_sampling_clip is required with rollout_logprobs"
            )
        if old_logprobs.shape != rollout_logprobs.shape:
            raise ValueError(
                "Expected old_logprobs and rollout_logprobs to have the same "
                f"shape, got {tuple(old_logprobs.shape)} and "
                f"{tuple(rollout_logprobs.shape)}."
            )
        importance_sampling_mask = loss_mask.bool()
        if importance_sampling_mask.shape != old_logprobs.shape:
            importance_sampling_mask = torch.broadcast_to(
                importance_sampling_mask, old_logprobs.shape
            )
        masked_old_logprobs = torch.where(importance_sampling_mask, old_logprobs, 0.0)
        masked_rollout_logprobs = torch.where(
            importance_sampling_mask, rollout_logprobs, 0.0
        )
        advantages, importance_sampling_weight, log_importance_ratio = (
            apply_importance_sampling_correction(
                advantages,
                masked_old_logprobs,
                masked_rollout_logprobs,
                importance_sampling_clip,
            )
        )

        valid_weight = torch.where(
            importance_sampling_mask, importance_sampling_weight.detach(), 0.0
        )
        valid_log_ratio = torch.where(
            importance_sampling_mask, log_importance_ratio.detach(), 0.0
        )
        max_weight = (
            valid_weight.max()
            if valid_weight.numel() > 0
            else valid_weight.new_zeros(())
        )
        importance_sampling_metrics = {
            "actor/importance_sampling_weight": masked_mean(
                valid_weight, importance_sampling_mask
            ),
            "actor/importance_sampling_weight_max": max_weight,
            "actor/importance_sampling_clip_fraction": masked_mean(
                (valid_weight > importance_sampling_clip).float(),
                importance_sampling_mask,
            ),
            "actor/behav_approx_kl": -masked_mean(
                valid_log_ratio, importance_sampling_mask
            ),
            "actor/recomputed_logprob_abs_diff": masked_mean(
                valid_log_ratio.abs(), importance_sampling_mask
            ),
        }

    # For numerical stability.
    raw_log_ratio = logprobs - old_logprobs
    log_ratio = torch.where(loss_mask, raw_log_ratio, 0.0)
    if clip_log_ratio_min is not None:
        log_ratio = torch.clamp(log_ratio, min=clip_log_ratio_min)
    if clip_log_ratio_max is not None:
        log_ratio = torch.clamp(log_ratio, max=clip_log_ratio_max)
    ratio = torch.where(loss_mask, torch.exp(log_ratio), 0)

    clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
    policy_loss1 = -advantages * ratio
    policy_loss2 = -advantages * clipped_ratio

    clip_mask = policy_loss1.detach() < policy_loss2.detach()

    policy_loss = torch.max(policy_loss1, policy_loss2)
    if clip_ratio_c is not None:
        policy_loss3 = torch.sign(advantages) * clip_ratio_c * advantages
        dual_clip_mask = policy_loss3.detach() < policy_loss.detach()
        policy_loss = torch.min(policy_loss, policy_loss3)
    else:
        dual_clip_mask = torch.zeros_like(clip_mask)

    metric_policy_loss_abs = _aggregate_loss(
        policy_loss.abs(), loss_mask, loss_agg_func, loss_mask_ratio
    )
    policy_loss = _aggregate_loss(
        policy_loss, loss_mask, loss_agg_func, loss_mask_ratio
    )

    clip_mask = policy_loss1.detach() < policy_loss2.detach()
    dual_clip_mask = (dual_clip_mask * loss_mask).bool()

    dual_cliped_ratio = torch.where(dual_clip_mask, ratio, 0)

    if critic_warmup:
        policy_loss = torch.tensor(0.0, device=policy_loss.device)

    # Broadcast loss_mask to the metric tensors' width before reducing. In
    # token_level mode `ratio`/`clip_mask`/`log_ratio` carry an extra action_dim
    # axis while loss_mask is [bsz, num_chunks, 1]; normalizing a full-width sum
    # by the un-broadcast mask count would inflate the per-element metrics by
    # action_dim (issue #1471). `masked_mean` divides by the mask's own sum, so
    # expanding the mask makes numerator and denominator span the same elements.
    loss_mask_for_metrics = loss_mask
    if len(ratio.shape) > 2 and loss_mask.shape[-1] == 1 and ratio.shape[-1] > 1:
        loss_mask_for_metrics = loss_mask.expand_as(ratio)

    clip_fraction = masked_mean(clip_mask.float(), loss_mask_for_metrics)
    approx_kl = -masked_mean(log_ratio.detach(), loss_mask_for_metrics)

    # Compile metrics for logging
    ratio_for_metrics = ratio.detach()
    ratio_abs_for_metrics = (ratio - 1).abs().detach()
    clipped_ratio_for_metrics = clipped_ratio.detach()
    dual_cliped_ratio_for_metrics = dual_cliped_ratio.detach()

    metrics_data = {
        "actor/policy_loss": policy_loss.detach(),
        "actor/policy_loss_abs": metric_policy_loss_abs.detach(),
        "actor/ratio": masked_mean(ratio_for_metrics, loss_mask_for_metrics),
        "actor/ratio_abs": masked_mean(ratio_abs_for_metrics, loss_mask_for_metrics),
        "actor/clipped_ratio": masked_mean(
            clipped_ratio_for_metrics, loss_mask_for_metrics
        ),
        "actor/dual_cliped_ratio": masked_mean(
            dual_cliped_ratio_for_metrics, loss_mask_for_metrics
        ),
        "actor/approx_kl": approx_kl.detach(),
        "actor/clip_fraction": clip_fraction.detach(),
        "actor/dual_clip_fraction": masked_mean(
            dual_clip_mask.float(), loss_mask_for_metrics
        ),
    }
    if log_logprob_diagnostics:
        with torch.no_grad():
            valid = loss_mask_for_metrics
            stat_mask = valid & torch.isfinite(raw_log_ratio)
            valid_count = valid.sum()
            finite_count = stat_mask.sum()
            use_nan = (finite_count == 0) & (valid_count > 0)
            zero = raw_log_ratio.new_zeros(())
            nan = raw_log_ratio.new_full((), float("nan"))

            def _masked_reduce_or_nan(
                values: torch.Tensor, reducer: str
            ) -> torch.Tensor:
                return torch.where(
                    use_nan,
                    nan,
                    masked_reduce(values, stat_mask, reducer, empty_value=zero),
                )

            metrics_data.update(
                {
                    "actor/logprob_delta_mean": _masked_reduce_or_nan(
                        raw_log_ratio, "mean"
                    ),
                    "actor/logprob_delta_std": _masked_reduce_or_nan(
                        raw_log_ratio, "std"
                    ),
                    "actor/logprob_delta_min": _masked_reduce_or_nan(
                        raw_log_ratio, "min"
                    ),
                    "actor/logprob_delta_max": _masked_reduce_or_nan(
                        raw_log_ratio, "max"
                    ),
                    "actor/logprob_delta_abs": _masked_reduce_or_nan(
                        raw_log_ratio.abs(), "mean"
                    ),
                    "actor/logprob_finite_fraction": torch.where(
                        valid_count > 0,
                        finite_count.float() / valid_count.clamp_min(1),
                        raw_log_ratio.new_ones(()),
                    ),
                    "actor/logprob_new_mean": _masked_reduce_or_nan(logprobs, "mean"),
                    "actor/logprob_old_mean": _masked_reduce_or_nan(
                        old_logprobs, "mean"
                    ),
                }
            )
    metrics_data.update(importance_sampling_metrics)
    return policy_loss, metrics_data


def compute_ppo_critic_loss(
    values: torch.Tensor,
    returns: torch.Tensor,
    prev_values: torch.Tensor,
    value_clip: float,
    huber_delta: float,
    loss_mask: Optional[torch.Tensor] = None,
    loss_mask_ratio: Optional[torch.Tensor] = None,
    loss_agg_func: Optional[Callable[..., torch.Tensor]] = masked_mean,
    **kwargs,
) -> tuple[torch.Tensor, dict]:
    """
    Compute PPO critic loss function.

    Args:
        values (torch.Tensor): Current value predictions.
        returns (torch.Tensor): Return values.
        prev_values (torch.Tensor): Previous value predictions.
        value_clip (float): Value clipping threshold.
        huber_delta (float): Huber loss delta parameter.
        loss_mask (Optional[torch.Tensor], optional): Boolean mask selecting valid
            entries. Defaults to None (all entries valid).
        loss_mask_ratio (Optional[torch.Tensor], optional): Reciprocal per-step
            loss weight; when given, the loss uses ``masked_mean_ratio``.
            Defaults to None.
        loss_agg_func (Optional[Callable[..., torch.Tensor]], optional): Token
            aggregation function (e.g., ``masked_mean``). Defaults to ``masked_mean``.

    Returns:
        Tuple[torch.Tensor, Dict]: (critic_loss, metrics_dict)
    """
    value_pred_clipped = prev_values + (values - prev_values).clamp(
        -value_clip, value_clip
    )  # [bsz, ] | [bsz, chunk-step]

    value_loss_original = huber_loss(
        returns - values, huber_delta
    )  # [bsz, ] | [bsz, chunk-step]
    value_loss_clipped = huber_loss(
        returns - value_pred_clipped, huber_delta
    )  # [bsz, ] | [bsz, chunk-step]
    value_loss = torch.max(value_loss_original, value_loss_clipped)
    critic_mask = (
        kwargs["critic_loss_mask"] if "critic_loss_mask" in kwargs else loss_mask
    )
    if critic_mask is None:
        agg_mask = torch.ones_like(value_loss, dtype=torch.bool)
    else:
        agg_mask = critic_mask.to(device=value_loss.device, dtype=torch.bool)
        if agg_mask.shape != value_loss.shape:
            agg_mask = torch.broadcast_to(agg_mask, value_loss.shape)
    value_loss = _aggregate_loss(
        value_loss, agg_mask, loss_agg_func or masked_mean, loss_mask_ratio
    )

    # Measure the update *before* clipping: ``value_pred_clipped - prev_values``
    # is a clamp to +/- ``value_clip`` by construction, so comparing it against
    # ``value_clip`` can never be true. Padded entries are excluded so the ratio
    # stays comparable with ``critic/value_loss`` and ``critic/explained_variance``.
    value_clip_indicator = ((values - prev_values).detach().abs() > value_clip).float()
    if critic_mask is None:
        value_clip_ratio = value_clip_indicator.mean()
    else:
        value_clip_ratio = masked_mean(value_clip_indicator, agg_mask)

    explained_variance_stats = compute_critic_explained_variance_stats(
        returns=returns,
        values=values,
        loss_mask=critic_mask,
    )

    # Compile metrics for logging
    metrics_data = {
        "critic/value_loss": value_loss.detach(),
        "critic/value_clip_ratio": value_clip_ratio.detach(),
    }
    metrics_data.update(
        {key: value.detach() for key, value in explained_variance_stats.items()}
    )
    return value_loss, metrics_data


@register_policy_loss("decoupled_actor_critic", requires_value_head=True)
def compute_decoupled_ppo_actor_critic_loss(**kwargs) -> tuple[torch.Tensor, dict]:
    """Compute decoupled PPO actor+critic loss."""
    metrics_data = {}
    actor_loss, actor_metrics_data = compute_decoupled_ppo_actor_loss(**kwargs)
    critic_loss, critic_metrics_data = compute_ppo_critic_loss(**kwargs)

    loss = actor_loss + critic_loss
    metrics_data.update(actor_metrics_data)
    metrics_data.update(critic_metrics_data)
    return loss, metrics_data


@register_policy_loss(
    "actor_critic", requires_value_head=True, supports_importance_sampling_fix=True
)
def compute_ppo_actor_critic_loss(**kwargs) -> tuple[torch.Tensor, dict]:
    """
    Compute PPO actor loss function.

    Args:
        logprobs (torch.Tensor): Log probabilities of actions
        values (torch.Tensor): Current value predictions
        old_log_prob (torch.Tensor): Previous log probabilities
        advantages (torch.Tensor): Advantage values
        returns (torch.Tensor): Return values
        prev_values (torch.Tensor): Previous value predictions
        clip_ratio_low (float): Lower clipping ratio for PPO
        clip_ratio_high (float): Upper clipping ratio for PPO
        value_clip (float): Value clipping threshold
        huber_delta (float): Huber loss delta parameter

    Returns:
        Tuple[torch.Tensor, Dict]: Loss and metrics dictionary
    """
    metrics_data = {}
    actor_loss, actor_metrics_data = compute_ppo_actor_loss(**kwargs)
    critic_loss, critic_metrics_data = compute_ppo_critic_loss(**kwargs)

    loss = actor_loss + critic_loss
    metrics_data.update(actor_metrics_data)
    metrics_data.update(critic_metrics_data)

    return loss, metrics_data


@register_policy_loss("opd")
def compute_opd_actor_loss(
    logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    loss_agg_func: Optional[Callable[..., torch.Tensor]] = masked_mean,
    loss_mask_ratio: Optional[torch.Tensor] = None,
    **kwargs,
) -> tuple[torch.Tensor, dict]:
    """Compute the VLA-OPD actor loss with stop-gradient dense rewards."""
    assert logprobs.dtype == torch.float32, (
        "logprobs must be float32 to keep numerical stability"
    )
    assert advantages.dtype == torch.float32, (
        "advantages must be float32 to keep numerical stability"
    )
    assert advantages.shape == logprobs.shape, (
        f"OPD advantages shape {advantages.shape} must match logprobs shape "
        f"{logprobs.shape}."
    )
    assert loss_mask is not None, "OPD actor loss requires loss_mask."
    assert loss_mask_ratio is not None, "OPD actor loss requires loss_mask_ratio."

    if loss_mask.dim() == logprobs.dim() - 1:
        loss_mask = loss_mask.unsqueeze(-1)
    if loss_mask_ratio.dim() == logprobs.dim() - 1:
        loss_mask_ratio = loss_mask_ratio.unsqueeze(-1)
    if loss_mask.shape != logprobs.shape:
        assert loss_mask.dim() == logprobs.dim(), (
            f"OPD loss_mask rank {loss_mask.dim()} must match logprobs rank "
            f"{logprobs.dim()}."
        )
        assert loss_mask.shape[:-1] == logprobs.shape[:-1], (
            f"OPD loss_mask shape {loss_mask.shape} must match logprobs shape "
            f"{logprobs.shape} except the token dimension."
        )
        assert loss_mask.shape[-1] == 1, (
            f"OPD loss_mask token dimension {loss_mask.shape[-1]} must be 1 "
            f"or match logprobs token dimension {logprobs.shape[-1]}."
        )
        loss_mask = loss_mask.expand_as(logprobs)
    if loss_mask_ratio.shape != logprobs.shape:
        assert loss_mask_ratio.dim() == logprobs.dim(), (
            f"OPD loss_mask_ratio rank {loss_mask_ratio.dim()} must match "
            f"logprobs rank {logprobs.dim()}."
        )
        assert loss_mask_ratio.shape[:-1] == logprobs.shape[:-1], (
            f"OPD loss_mask_ratio shape {loss_mask_ratio.shape} must match "
            f"logprobs shape {logprobs.shape} except the token dimension."
        )
        assert loss_mask_ratio.shape[-1] == 1, (
            f"OPD loss_mask_ratio token dimension {loss_mask_ratio.shape[-1]} "
            f"must be 1 or match logprobs token dimension {logprobs.shape[-1]}."
        )
        loss_mask_ratio = loss_mask_ratio.expand_as(logprobs)
    assert loss_mask.shape == logprobs.shape, (
        f"OPD loss_mask shape {loss_mask.shape} must match logprobs shape "
        f"{logprobs.shape}."
    )
    assert loss_mask_ratio.shape == logprobs.shape, (
        f"OPD loss_mask_ratio shape {loss_mask_ratio.shape} must match "
        f"logprobs shape {logprobs.shape}."
    )

    loss_agg_func = masked_mean_ratio

    opd_rewards = advantages.detach()
    policy_loss = loss_agg_func(-logprobs * opd_rewards, loss_mask, loss_mask_ratio)

    metrics_data = {
        "actor/policy_loss": policy_loss.detach(),
        "actor/opd_reward": masked_mean(opd_rewards, loss_mask).detach(),
        "actor/opd_reverse_kl": masked_mean(-opd_rewards, loss_mask).detach(),
    }
    return policy_loss, metrics_data


def compute_drpo_actor_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    rewards: torch.Tensor,
    loss_mask: torch.Tensor,
    group_size: int,
    drpo_lambda: float = 0.1,
    drpo_tau: float = 10.0,
    drpo_beta: float = 1000.0,
    drpo_delta: float = 1e-4,
    drpo_kl_type: str = "kl",
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
    **kwargs,
) -> tuple[torch.Tensor, dict]:
    """Compute DRPO for complete, contiguous prompt groups on each DP rank.

    Positive responses use length-dependent weights normalized only among
    positives; negatives use a log-mean-exp of current sequence scores. Groups
    without both classes contribute zero, as in the authors' implementation.
    The KL constraint is token-weighted across the synchronized micro-batch on
    all DP ranks. FSDP must average gradients across these same ranks.

    The squared hinge uses beta / 2, matching the gradient of the official
    implementation's detached ``beta * relu(KL - delta)`` multiplier.
    See https://arxiv.org/abs/2510.04474, Eq. (7).

    Args:
        logprobs: Current response-token log probabilities, shaped [batch, capacity].
        old_logprobs: Old-policy log probabilities with the same shape.
        rewards: Binary correctness labels, shaped [batch].
        loss_mask: Valid response-token mask with the same shape as logprobs.
        group_size: Number of contiguous responses belonging to each prompt.
        drpo_lambda: Positive temperature for correct-response length weights.
        drpo_tau: Positive temperature for incorrect-response scores.
        drpo_beta: Nonnegative coefficient for the KL constraint.
        drpo_delta: Nonnegative KL threshold.
        drpo_kl_type: Sampled KL estimator, either kl or low_var_kl.
        dp_group: Gradient-averaging group; None selects the default world group.

    Returns:
        The differentiable loss and detached training metrics.
    """
    if logprobs.ndim != 2 or old_logprobs.shape != logprobs.shape:
        raise ValueError("DRPO requires matching [response, token] log probabilities.")
    batch_size, capacity = logprobs.shape
    if group_size < 2 or batch_size == 0 or batch_size % group_size:
        raise ValueError("DRPO requires a nonempty batch of complete prompt groups.")
    if capacity == 0 or loss_mask.shape != logprobs.shape:
        raise ValueError(
            "DRPO requires a nonempty response capacity and matching mask."
        )
    if rewards.shape != (batch_size,) or not torch.all((rewards == 0) | (rewards == 1)):
        raise ValueError(
            "DRPO requires one binary correctness reward (0 or 1) per response."
        )
    mask = loss_mask.bool()
    # Mask before arithmetic: padding may contain non-finite sentinel values.
    current = (
        logprobs.float()
        if logprobs.dtype in (torch.float16, torch.bfloat16)
        else logprobs
    )
    current = current.masked_fill(~mask, 0)
    previous = old_logprobs.detach().to(current.dtype).masked_fill(~mask, 0)
    lengths = mask.sum(-1)
    scores = (current.sum(-1) / lengths.clamp_min(1)).reshape(-1, group_size)
    lengths = lengths.reshape_as(scores)
    positive = (rewards.reshape_as(scores) == 1) & (lengths > 0)
    negative = (rewards.reshape_as(scores) == 0) & (lengths > 0)
    valid = positive.any(-1) & negative.any(-1)

    # The constant 1 / lambda cancels in the positive softmax. Subtracting
    # length instead avoids overflow for small lambda or large capacities.
    weight_logits = -lengths.to(scores.dtype) / (capacity * drpo_lambda)
    floor = torch.finfo(scores.dtype).min
    weights = torch.softmax(weight_logits.masked_fill(~positive, floor), dim=-1)
    positive_score = (weights * scores).sum(-1)
    negative_score = drpo_tau * (
        torch.logsumexp((scores / drpo_tau).masked_fill(~negative, floor), dim=-1)
        - negative.sum(-1).clamp_min(1).to(scores.dtype).log()
    )
    policy = torch.where(valid, negative_score - positive_score, 0).mean()

    if drpo_beta == 0:
        kl = penalty = policy.new_zeros(())
    else:
        difference = current - previous
        if drpo_kl_type == "kl":
            token_kl = -difference
        elif drpo_kl_type == "low_var_kl":
            token_kl = difference.exp() - 1 - difference
        else:
            raise ValueError("DRPO kl_type must be 'kl' or 'low_var_kl'.")
        stats = torch.stack(
            (token_kl.masked_fill(~mask, 0).sum(), mask.sum().to(current.dtype))
        )
        if torch.distributed.is_initialized():
            from torch.distributed.nn.functional import all_reduce

            stats = all_reduce(stats, group=dp_group)
        kl = stats[0] / stats[1].clamp_min(1)
        penalty = 0.5 * drpo_beta * torch.relu(kl - drpo_delta).square()
    loss = policy + penalty
    return loss, {
        "actor/policy_loss": policy.detach(),
        "actor/ppo_kl": kl.detach(),
        "actor/drpo_constraint": penalty.detach(),
        "actor/drpo_mixed_group_fraction": valid.float().mean().detach(),
    }


@register_policy_loss("drpo")
def compute_drpo_actor_loss_fn(
    algorithm_cfg=None, **kwargs
) -> tuple[torch.Tensor, dict]:
    """Read DRPO options from the reasoning actor's policy-loss config."""
    if algorithm_cfg is not None:
        for key in (
            "group_size",
            "drpo_lambda",
            "drpo_tau",
            "drpo_beta",
            "drpo_delta",
            "drpo_kl_type",
        ):
            if key in algorithm_cfg:
                kwargs[key] = algorithm_cfg[key]
    return compute_drpo_actor_loss(**kwargs)


@register_policy_loss("actor", supports_importance_sampling_fix=True)
def compute_grpo_actor_loss_fn(**kwargs) -> tuple[torch.Tensor, dict]:
    """
    Compute actor loss for Group Relative Policy Optimization (GRPO).

    This function implements the PPO-style actor loss with clipping for GRPO.
    Adapted from https://github.com/huggingface/trl/blob/main/trl/trainer/ppotrainer.py#L1122

    Args:
        log_prob (torch.Tensor): Current log probabilities
        old_log_prob (torch.Tensor): Previous log probabilities
        advantages (torch.Tensor): Advantage values of shape
        clip_ratio_high (float): Upper clipping ratio for PPO
        clip_ratio_low (float): Lower clipping ratio for PPO
        loss_mask (Optional[torch.Tensor]): Mask tensor of shape to apply to the loss

    Returns:
        Tuple[torch.Tensor, Dict]: Policy gradient loss and metrics dictionary containing:
            - actor/loss: Total actor loss
            - actor/policy_loss: Policy gradient loss
            - actor/clip_fraction: Fraction of clipped policy gradient loss
            - actor/ppo_kl: Approximate KL divergence
    """
    metrics_data = {}
    actor_loss, actor_metrics_data = compute_ppo_actor_loss(**kwargs)
    metrics_data.update(actor_metrics_data)

    return actor_loss, metrics_data


@register_policy_loss("reinforce")
def compute_reinforce_score_centering_loss(
    logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    loss_agg_func: Optional[Callable[..., torch.Tensor]] = None,
    loss_mask_ratio: Optional[torch.Tensor] = None,
    sc_correction: Optional[torch.Tensor] = None,
    sc_sampler_head_mass: Optional[torch.Tensor] = None,
    sc_train_head_mass: Optional[torch.Tensor] = None,
    **kwargs,
) -> tuple[torch.Tensor, dict]:
    """REINFORCE policy loss with optional top-K score centering.

    Computes ``pg_losses = -advantages * logprobs + advantages * sc_correction``
    with no PPO clipping, KL term, or entropy bonus, aggregated via
    ``loss_agg_func`` (defaulting to ``masked_mean``) or ``masked_mean_ratio``
    when ``loss_mask_ratio`` is provided.
    """
    del kwargs
    if loss_agg_func is None:
        loss_agg_func = masked_mean
    if loss_mask is None:
        loss_mask = torch.ones_like(logprobs, dtype=torch.bool)
    mask_bool = loss_mask.to(device=logprobs.device, dtype=torch.bool)
    token_loss = -advantages * logprobs
    if sc_correction is not None:
        token_loss = token_loss + advantages * sc_correction
    policy_loss = _aggregate_loss(token_loss, mask_bool, loss_agg_func, loss_mask_ratio)
    metrics = {
        "actor/policy_loss": policy_loss.detach(),
        "actor/clip_fraction": torch.zeros((), device=policy_loss.device),
        "actor/ratio": torch.ones((), device=policy_loss.device),
    }
    if sc_correction is not None:
        metrics["actor/sc_correction"] = masked_mean(sc_correction.detach(), mask_bool)
    if sc_sampler_head_mass is not None:
        metrics["actor/sc_sampler_head_mass"] = masked_mean(
            sc_sampler_head_mass.detach(), mask_bool
        )
    if sc_train_head_mass is not None:
        metrics["actor/sc_train_head_mass"] = masked_mean(
            sc_train_head_mass.detach(), mask_bool
        )
    return policy_loss, metrics

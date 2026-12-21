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

from typing import Any, Protocol, runtime_checkable

import torch

BEHAVIOR_TRANSITION_MEAN = "behavior_transition_mean"
BEHAVIOR_TRANSITION_STD = "behavior_transition_std"
MIN_CLIP_SCALE = 0.25

_KL_CLIP_STAT_KEYS = (
    "_kl_clip_kl_sum",
    "_kl_clip_kl_count",
    "_kl_clip_valid_count",
    "_kl_clip_tightened_count",
    "_kl_clip_extra_count",
)


@runtime_checkable
class TransitionStatsPolicy(Protocol):
    """Policy contract for returning selected-step Gaussian transition stats."""

    def validate_transition_stats_support(self) -> None: ...


def validate_kl_clip_target(target_kl: Any) -> float:
    """Validate and return a finite positive ``algorithm.kl_clip_target``."""
    if type(target_kl) not in (int, float) or not 0 < target_kl < float("inf"):
        raise ValueError(
            f"Expected a finite positive algorithm.kl_clip_target, got {target_kl!r}."
        )
    return float(target_kl)


def require_transition_stats(policy: Any) -> None:
    """Validate that a loaded policy can return Gaussian transition statistics."""
    if not isinstance(policy, TransitionStatsPolicy):
        raise NotImplementedError(
            f"KL clipping requires transition statistics, unsupported by {type(policy).__name__}."
        )
    policy.validate_transition_stats_support()


@torch.no_grad()
def transition_kl(
    behavior: dict[str, torch.Tensor], current: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Return per-sample Gaussian KL over dimensions with stochastic logprobs."""
    old_mean, old_std = behavior["mean"].float(), behavior["std"].float()
    new_mean, new_std = current["mean"].float(), current["std"].float()
    if old_mean.ndim < 2 or not (
        old_mean.shape == old_std.shape == new_mean.shape == new_std.shape
    ):
        raise ValueError(
            "Expected matching >=2D Gaussian transition shapes for behavior "
            f"({tuple(old_mean.shape)}, {tuple(old_std.shape)}) and current "
            f"({tuple(new_mean.shape)}, {tuple(new_std.shape)})."
        )
    old_det = old_std == 0
    new_det = new_std == 0
    safe_new_std = new_std.masked_fill(new_det, 1.0)
    ratio = old_std.masked_fill(old_det, 1.0) / safe_new_std
    shift = (old_mean - new_mean) / safe_new_std
    variance_kl = ratio.square() - 1.0 - 2.0 * ratio.log()
    kl = 0.5 * (shift.square() + variance_kl.clamp_min(0.0))
    kl = kl.masked_fill(old_det & new_det, 0.0)
    kl = kl.masked_fill(old_det ^ new_det, torch.inf)
    return kl.flatten(1).sum(dim=1)


def compute_kl_clip_ratio(
    ratio: torch.Tensor,
    clip_low: float,
    clip_high: float,
    conditional_kl: torch.Tensor,
    loss_mask: torch.Tensor,
    target_kl: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return KL-adapted clipped ratio, detached KL, scale, and broadcast mask."""
    target_kl = validate_kl_clip_target(target_kl)
    kl = conditional_kl.detach().to(device=ratio.device, dtype=torch.float32)
    if kl.shape != ratio.shape:
        raise ValueError(
            f"Expected conditional_kl shape {tuple(ratio.shape)}, got {tuple(kl.shape)}."
        )
    valid_mask = loss_mask.to(device=ratio.device, dtype=torch.bool)
    if valid_mask.shape != ratio.shape:
        valid_mask = torch.broadcast_to(valid_mask, ratio.shape)
    # NaN KL keeps standard bounds so a bad row cannot poison clipped_ratio gradients;
    # +inf KL contracts to MIN_CLIP_SCALE as an infinite divergence.
    safe_kl = torch.where(valid_mask & ~torch.isnan(kl), kl, 0.0)
    scale = (target_kl / safe_kl.clamp_min(target_kl)).sqrt().clamp_min(MIN_CLIP_SCALE)
    clipped = ratio.clamp(min=1.0 - clip_low * scale, max=1.0 + clip_high * scale)
    return clipped, kl, scale, valid_mask


def compute_kl_clip_stats(
    kl: torch.Tensor,
    scale: torch.Tensor,
    valid_mask: torch.Tensor,
    extra_clipped: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute sufficient statistics for sample-weighted KL-clipping metrics."""
    finite_mask = valid_mask & torch.isfinite(kl)
    finite_kl = torch.where(finite_mask, kl, 0.0)
    tightened = valid_mask & (scale < 1.0)
    return {
        "_kl_clip_kl_sum": finite_kl.sum(),
        "_kl_clip_kl_count": finite_mask.sum().float(),
        "_kl_clip_valid_count": valid_mask.sum().float(),
        "_kl_clip_tightened_count": tightened.sum().float(),
        "_kl_clip_extra_count": extra_clipped.sum().float(),
    }


def pop_kl_clip_stats(metrics: dict[str, Any]) -> dict[str, float]:
    """Pop hidden KL-clipping sufficient statistics and sum microbatch values."""
    stats: dict[str, float] = {}
    for key in _KL_CLIP_STAT_KEYS:
        if key not in metrics:
            continue
        value = metrics.pop(key)
        items = value if isinstance(value, list) else (value,)
        stats[key] = float(
            sum(
                item.detach().item() if isinstance(item, torch.Tensor) else float(item)
                for item in items
            )
        )
    return stats


def finalize_kl_clip_metrics(metrics: dict[str, float]) -> None:
    """Replace reduced KL-clipping sufficient statistics with final metrics."""
    kl_sum, kl_count, valid_count, tightened, extra = (
        metrics.pop(key) for key in _KL_CLIP_STAT_KEYS
    )
    metrics["actor/conditional_kl_mean"] = kl_sum / kl_count if kl_count else 0.0
    metrics["actor/kl_clip_tightened_fraction"] = (
        tightened / valid_count if valid_count else 0.0
    )
    metrics["actor/kl_clip_extra_fraction"] = (
        extra / valid_count if valid_count else 0.0
    )

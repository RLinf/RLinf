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

"""Tensor objectives and complete-rollout preparation for DiffusionART."""

import math
from collections.abc import Sequence

import torch
from omegaconf import DictConfig

_ART_LOSS_SPACES = ("velocity_linear_sigma", "velocity_uniform")
_ART_MASK_METRICS = ("sde_kl", "fixed_mse")


@torch.no_grad()
def prepare_art_training_inputs(
    forward_inputs: dict[str, torch.Tensor],
    rewards: torch.Tensor,
    *,
    config: DictConfig,
    generator: torch.Generator,
) -> tuple[dict[str, float], bool]:
    """Build frozen guidance and select training timesteps in place.

    Args:
        forward_inputs: Complete, contiguous prompt groups from one rollout.
            Replaces trajectory tensors with selected timesteps, adds guidance,
            and consumes ``art_endpoint``.
        rewards: Per-row rewards before the configured sum or mean reduction.
        config: Algorithm settings for guidance and timestep selection.
        generator: CPU generator used to sample timesteps in row order.

    Returns:
        Preparation metrics and whether any prompt group has active guidance.
    """
    endpoints = forward_inputs["art_endpoint"]
    row_count = endpoints.shape[0]
    group_size = int(config.group_size)
    group_count = row_count // group_size
    groups = torch.arange(row_count, device=endpoints.device) // group_size

    rewards = rewards.float().reshape(row_count, -1)
    reward_reduction = config.get("art_reward_reduction", "mean")
    rewards = rewards.sum(dim=1) if reward_reduction == "sum" else rewards.mean(dim=1)
    guidance_stats = art_scalar_covariance(
        endpoints,
        rewards,
        groups,
        group_count,
        reduction=config.get("art_covariance_reduction", "unbiased"),
        direction_mode=config.get("art_direction_mode", "historical"),
        scale_mode=config.get("art_scale_mode", "unit_normalized_covariance"),
        guidance_gain=float(config.get("art_guidance_gain", 1.0)),
        zero_signal_mode=config.get("art_zero_signal_mode", "exact"),
        zero_signal_atol=float(config.get("art_zero_signal_atol", 0.0)),
        eps=float(config.get("art_eps", 1e-5)),
    )
    eps = float(config.get("art_eps", 1e-5))
    group_directions = guidance_stats["group_directions"]
    group_direction_rms = group_directions.float().flatten(1).square().mean(1).sqrt()
    normalized_group_directions = group_directions / group_direction_rms.clamp_min(
        eps
    ).reshape((-1,) + (1,) * (group_directions.ndim - 1))
    forward_inputs["art_guidance_direction"] = normalized_group_directions[groups]
    forward_inputs["art_guidance_magnitude"] = guidance_stats[
        "group_guidance_magnitudes"
    ][groups]

    select_art_training_timesteps(forward_inputs, config=config, generator=generator)
    return (
        art_guidance_metrics(
            guidance_stats,
            forward_inputs["art_guidance_direction"],
            forward_inputs["art_guidance_magnitude"],
            rewards,
        ),
        bool(guidance_stats["group_active"].any()),
    )


def art_timestep_pool_and_count(
    num_steps: int,
    config: DictConfig | dict,
) -> tuple[int, int]:
    """Return ``(timestep_pool, train_timestep_count)`` for ART timestep selection."""
    if num_steps <= 0:
        raise ValueError(f"ART requires positive num_steps, got {num_steps}")
    timestep_pool = int(num_steps)
    if config.get("art_exclude_final_step", False) and timestep_pool > 1:
        timestep_pool -= 1
    fraction = float(config.get("art_timestep_fraction", 1.0))
    train_timestep_count = max(1, int(timestep_pool * fraction))
    return timestep_pool, train_timestep_count


@torch.no_grad()
def select_art_training_timesteps(
    forward_inputs: dict[str, torch.Tensor],
    *,
    config: DictConfig,
    generator: torch.Generator,
) -> None:
    """Select aligned state/sigma timesteps in place and consume ``art_endpoint``.

    Samples each row independently with a CPU generator. The final denoising
    step is excluded before sampling when ``art_exclude_final_step`` is enabled.
    When rollout already preselected timesteps, validates the schedule and
    consumes ``art_endpoint`` without subsampling again.
    """
    states = forward_inputs["art_states"]
    sigmas = forward_inputs["art_sigmas"]
    sigmas_next = forward_inputs["art_sigmas_next"]
    validate_art_rollout(
        states, sigmas, sigmas_next, forward_inputs["art_guidance_magnitude"]
    )
    if forward_inputs.pop("art_timesteps_selected", None) is not None:
        del forward_inputs["art_endpoint"]
        return
    row_count, recorded_timesteps = states.shape[:2]
    timestep_pool, train_timestep_count = art_timestep_pool_and_count(
        recorded_timesteps, config
    )
    selected = torch.stack(
        [
            torch.randperm(timestep_pool, generator=generator)[:train_timestep_count]
            for _ in range(row_count)
        ]
    )
    indices = (
        selected.to(states.device)
        .view(row_count, train_timestep_count, *([1] * (states.ndim - 2)))
        .expand(-1, -1, *states.shape[2:])
    )
    forward_inputs["art_states"] = states.gather(1, indices)
    forward_inputs["art_sigmas"] = sigmas.gather(1, selected.to(sigmas.device))
    forward_inputs["art_sigmas_next"] = sigmas_next.gather(
        1, selected.to(sigmas_next.device)
    )
    del forward_inputs["art_endpoint"]


def compute_art_loss(
    current_velocity: torch.Tensor,
    old_velocity: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
    guidance_direction: torch.Tensor,
    guidance_magnitude: torch.Tensor,
    *,
    config: DictConfig,
    coordinate_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reduce the frozen-target ART objective and report local actor metrics.

    Args:
        current_velocity: Actor predictions with their autograd graph.
        old_velocity: Frozen pre-update predictions for the same states.
        sigma: Current flow timesteps, one per item.
        sigma_next: Next flow timesteps, one per item.
        guidance_direction: Frozen, normalized prompt-group directions per item.
        guidance_magnitude: Nonnegative guidance strength per item.
        config: Algorithm settings for loss weighting and the corrective mask.
        coordinate_mask: Optional executed-action coordinates for robot chunks.

    Returns:
        The differentiable scalar loss and detached actor metrics. Weight
        active-only metrics by ``actor/active_count`` when aggregating batches.
    """
    terms = art_loss(
        current_velocity,
        old_velocity,
        sigma,
        sigma_next,
        guidance_direction,
        guidance_magnitude,
        loss_space=config.get("art_loss_space", "velocity_linear_sigma"),
        mask_metric=config.get("art_mask_metric", "sde_kl"),
        mask_threshold=float(config.get("art_mask_threshold", 1e-5)),
        reference_noise_level=float(config.get("art_reference_noise_level", 0.8)),
        corrective_mask_enabled=bool(config.get("art_corrective_mask_enabled", True)),
        coordinate_mask=coordinate_mask,
    )
    loss = terms["per_item_loss"].mean()
    active = terms["active"]
    active_count = active.sum().clamp_min(1)
    metrics = {
        "actor/active_count": active.sum().item(),
        "actor/masked_count": terms["masked"].sum().item(),
        "actor/outward_count": ((terms["outward_alignment"] > 0) & active).sum().item(),
        "actor/movement_score_sum_count": (terms["movement_score"] * active)
        .sum()
        .item(),
        "actor/art_loss": loss.detach().item(),
        "actor/total_loss": loss.detach().item(),
        "actor/unmasked_loss": (
            (terms["per_item_unmasked_loss"] * active).sum() / active_count
        ).item(),
        "actor/mask_frac": (terms["masked"].float().sum() / active_count).item(),
        "actor/outward_frac": (
            ((terms["outward_alignment"] > 0) & active).float().sum() / active_count
        ).item(),
        "actor/old_deviate": terms["movement_energy"].mean().item(),
        "actor/movement_score": terms["movement_score"].mean().item(),
    }
    return loss, metrics


@torch.no_grad()
def validate_art_rollout(
    states: torch.Tensor,
    sigmas: torch.Tensor,
    sigmas_next: torch.Tensor,
    guidance_magnitude: torch.Tensor,
) -> None:
    """Validate schedule values once before ART micro-batch training starts."""
    _validate_art_batch(states, "states")
    expected_schedule_shape = states.shape[:2]
    if sigmas.shape != expected_schedule_shape:
        raise ValueError(
            f"sigmas must have shape {tuple(expected_schedule_shape)}, "
            f"got {tuple(sigmas.shape)}"
        )
    if sigmas_next.shape != expected_schedule_shape:
        raise ValueError(
            f"sigmas_next must have shape {tuple(expected_schedule_shape)}, "
            f"got {tuple(sigmas_next.shape)}"
        )
    magnitude = _art_vector(
        guidance_magnitude,
        states,
        "guidance_magnitude",
    ).float()
    sigma = sigmas.detach().to(device=states.device, dtype=torch.float32)
    sigma_next = sigmas_next.detach().to(device=states.device, dtype=torch.float32)

    finite = (
        torch.isfinite(sigma).all()
        & torch.isfinite(sigma_next).all()
        & torch.isfinite(magnitude).all()
    )
    in_range = (
        ((sigma >= 0) & (sigma <= 1)).all()
        & ((sigma_next >= 0) & (sigma_next <= 1)).all()
        & (magnitude >= 0).all()
    )
    ordered = (sigma_next < sigma).all()
    if bool(finite & in_range & ordered):
        return
    if not bool(finite):
        raise ValueError("ART sigmas and guidance magnitudes must be finite")
    if not bool(in_range):
        raise ValueError(
            "ART sigmas must be in [0, 1] and guidance magnitudes must be nonnegative"
        )
    raise ValueError("ART requires sigma_next < sigma for every ODE step")


def art_loss(
    current_velocity: torch.Tensor,
    old_velocity: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
    guidance_direction: torch.Tensor,
    guidance_magnitude: torch.Tensor,
    *,
    loss_space: str = "velocity_linear_sigma",
    mask_metric: str = "sde_kl",
    mask_threshold: float = 1e-5,
    reference_noise_level: float = 0.8,
    corrective_mask_enabled: bool = True,
    coordinate_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return the paper's masked, frozen-target velocity loss per item."""
    _validate_art_batch(current_velocity, "current_velocity")
    _validate_art_same_shape(
        current_velocity,
        old_velocity=old_velocity,
        guidance_direction=guidance_direction,
    )
    if loss_space not in _ART_LOSS_SPACES:
        raise ValueError(f"loss_space must be one of {_ART_LOSS_SPACES}")
    if mask_metric not in _ART_MASK_METRICS:
        raise ValueError(f"mask_metric must be one of {_ART_MASK_METRICS}")
    threshold = _validate_art_scalar(mask_threshold, "mask_threshold", positive=True)
    noise = _validate_art_scalar(
        reference_noise_level, "reference_noise_level", positive=True
    )
    if type(corrective_mask_enabled) is not bool:
        raise ValueError("corrective_mask_enabled must be boolean")

    velocity = current_velocity.float()
    old = old_velocity.detach().to(velocity)
    direction = guidance_direction.detach().to(velocity)
    if coordinate_mask is not None:
        coordinate_mask = torch.broadcast_to(
            coordinate_mask.to(device=velocity.device, dtype=torch.bool), velocity.shape
        )
        velocity = torch.where(coordinate_mask, velocity, 0.0)
        old = torch.where(coordinate_mask, old, 0.0)
        direction = torch.where(coordinate_mask, direction, 0.0)
    magnitude = _art_vector(
        guidance_magnitude,
        velocity,
        "guidance_magnitude",
    ).float()
    sigma = _art_vector(sigma, velocity, "sigma").float()
    sigma_next = _art_vector(sigma_next, velocity, "sigma_next").float()

    displacement = _expand_art_vector(magnitude, velocity) * direction
    target = (old - displacement).detach()
    residual = target - velocity
    weight = sigma if loss_space == "velocity_linear_sigma" else torch.ones_like(sigma)
    unmasked = weight * _art_coordinate_mean(residual.square(), coordinate_mask)

    movement = velocity - old
    movement_energy = _art_coordinate_mean(movement.square(), coordinate_mask)
    outward_alignment = _art_coordinate_mean(
        movement * residual.detach(), coordinate_mask
    )
    if mask_metric == "sde_kl":
        eps = 1e-5
        step = sigma - sigma_next
        initial = torch.isclose(sigma, torch.ones_like(sigma), atol=eps, rtol=0)
        variance = torch.where(
            initial,
            torch.full_like(sigma, noise**2),
            (noise**2 * sigma / (1 - sigma).clamp_min(eps) * step).clamp_min(0),
        )
        coefficient = torch.where(
            initial,
            step,
            step * (1 + 0.5 * noise**2),
        )
        movement_score = (
            coefficient.square() * movement_energy / (2 * variance.clamp_min(eps**2))
        )
    else:
        movement_score = movement_energy

    direction_rms = _art_coordinate_mean(direction.square(), coordinate_mask).sqrt()
    active = (magnitude > 0) & (direction_rms > 0) & (sigma > 0)
    masked = (
        active
        & corrective_mask_enabled
        & (movement_score >= threshold)
        & (outward_alignment > 0)
    ).detach()
    keep = (active & ~masked).detach()
    loss = torch.where(keep, unmasked, torch.zeros_like(unmasked))
    terms = {
        "per_item_loss": loss,
        "per_item_unmasked_loss": unmasked,
        "target": target,
        "active": active,
        "keep_mask": keep,
        "masked": masked,
        "movement_energy": movement_energy.detach(),
        "movement_score": movement_score.detach(),
        "outward_alignment": outward_alignment.detach(),
    }
    return terms


def prompt_disjoint_windows(
    groups: torch.Tensor,
    updates: int = 2,
    *,
    order: Sequence[int] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Split every complete prompt group into disjoint row windows."""
    if (
        groups.ndim != 1
        or not groups.numel()
        or groups.dtype not in (torch.int32, torch.int64)
        or (groups < 0).any()
        or type(updates) is not int
        or updates <= 0
    ):
        raise ValueError(
            "prompt windows require nonempty integer groups and a positive update count"
        )
    ids = groups.detach().cpu().tolist()
    order = list(range(len(ids))) if order is None else list(order)
    if any(type(row) is not int for row in order) or sorted(order) != list(
        range(len(ids))
    ):
        raise ValueError("order must be a permutation of all rollout rows")
    members = {}
    for row in order:
        members.setdefault(ids[row], []).append(row)
    if any(len(rows) % updates for rows in members.values()):
        raise ValueError("each prompt group must divide evenly into update windows")
    assignments = [0] * len(ids)
    for rows in members.values():
        size = len(rows) // updates
        for position, row in enumerate(rows):
            assignments[row] = position // size
    return tuple(
        tuple(row for row in order if assignments[row] == window)
        for window in range(updates)
    )


@torch.no_grad()
def art_scalar_covariance(
    endpoints: torch.Tensor,
    rewards: torch.Tensor,
    row_group_indices: torch.Tensor,
    group_count: int,
    *,
    reduction: str = "unbiased",
    direction_mode: str = "historical",
    scale_mode: str = "unit_normalized_covariance",
    guidance_gain: float = 1.0,
    zero_signal_mode: str = "historical",
    zero_signal_atol: float = 0.0,
    eps: float = 1e-5,
    coordinate_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Complete-group covariance, never a microbatch estimator.

    Historical direction reduction divides covariance by reward MAD before
    RMS normalization with an epsilon floor. ``normalized_aggregate`` instead
    normalizes the aggregate covariance to exact unit RMS when active.
    ``exact`` clears roundoff from exactly constant rewards without a cutoff.
    ``threshold`` zero handling explicitly gates raw covariance and reward range;
    it is not silently applied to the historical fp32 computation.
    """
    _validate_art_batch(endpoints, "endpoints")
    eps = _validate_art_scalar(eps, "eps", positive=True)
    gain = _validate_art_scalar(guidance_gain, "guidance_gain")
    atol = _validate_art_scalar(zero_signal_atol, "zero_signal_atol")
    if reduction not in ("unbiased", "population"):
        raise ValueError("reduction must be unbiased or population")
    if direction_mode not in ("historical", "normalized_aggregate"):
        raise ValueError("unknown direction_mode")
    if zero_signal_mode not in ("historical", "exact", "threshold"):
        raise ValueError("unknown zero_signal_mode")
    if (zero_signal_mode in ("historical", "exact") and atol != 0) or (
        zero_signal_mode == "threshold" and atol <= 0
    ):
        raise ValueError(
            "threshold mode requires positive atol; historical/exact require zero"
        )
    if scale_mode not in (
        "reward_mad",
        "raw_covariance",
        "reward_std_normalized_covariance",
        "unit_normalized_covariance",
    ):
        raise ValueError("unknown scale_mode")
    if (
        isinstance(group_count, bool)
        or not isinstance(group_count, int)
        or group_count < 1
    ):
        raise ValueError("group_count must be a positive integer")
    if row_group_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("row_group_indices must be integer indices")
    x = endpoints.detach().float().flatten(1)
    r = rewards.detach().to(device=x.device, dtype=torch.float32).reshape(-1)
    mask = None
    valid_rows = torch.ones(len(x), device=x.device, dtype=torch.bool)
    if coordinate_mask is not None:
        mask = torch.broadcast_to(
            coordinate_mask.to(device=x.device, dtype=torch.bool), endpoints.shape
        ).flatten(1)
        valid_rows = mask.any(1)
        x = torch.where(mask, x, 0.0)
        r = torch.where(valid_rows, r, 0.0)
    groups = row_group_indices.to(device=x.device, dtype=torch.long).reshape(-1)
    if r.numel() != len(x) or groups.numel() != len(x):
        raise ValueError("rewards and groups must match the endpoint count")
    if (groups < 0).any() or (groups >= group_count).any():
        raise ValueError("group index out of range")
    if not torch.isfinite(x).all() or not torch.isfinite(r).all():
        raise ValueError("endpoints and rewards must be finite")
    counts = x.new_zeros(group_count).index_add_(0, groups, valid_rows.float())
    sums = x.new_zeros(group_count).index_add_(0, groups, r)
    square_sums = x.new_zeros(group_count).index_add_(0, groups, r.square())
    means = sums / counts.clamp_min(1)
    stds = (square_sums / counts.clamp_min(1) - means.square()).clamp_min(0).sqrt()
    centered = torch.where(valid_rows, r - means[groups], 0.0)
    if zero_signal_mode == "exact":
        maxima = r.new_full((group_count,), -torch.inf).scatter_reduce_(
            0, groups, torch.where(valid_rows, r, -torch.inf), reduce="amax"
        )
        minima = r.new_full((group_count,), torch.inf).scatter_reduce_(
            0, groups, torch.where(valid_rows, r, torch.inf), reduce="amin"
        )
        constant = maxima == minima
        # Summing identical FP32 rewards can round their mean away from the reward.
        centered = torch.where(constant[groups], 0.0, centered)
        means = torch.where(constant, maxima, means)
        stds = torch.where(constant, 0.0, stds)
    mad = x.new_zeros(group_count).index_add_(
        0, groups, centered.abs()
    ) / counts.clamp_min(1)
    if mask is None:
        numerator = x.new_zeros(group_count, x.shape[1]).index_add_(
            0, groups, centered[:, None] * x
        )
        denominator = (counts - int(reduction == "unbiased")).clamp_min(1)
        covariance = numerator / denominator[:, None]
        covariance = torch.where((counts > 1)[:, None], covariance, 0.0)
        coordinate_counts = counts[:, None].expand_as(covariance)
        supported_coordinates = None
    else:
        coordinate_counts = x.new_zeros(group_count, x.shape[1]).index_add_(
            0, groups, mask.float()
        )
        coordinate_reward_sums = torch.zeros_like(coordinate_counts).index_add_(
            0, groups, r[:, None] * mask
        )
        coordinate_means = coordinate_reward_sums / coordinate_counts.clamp_min(1)
        coordinate_centered = torch.where(
            mask, r[:, None] - coordinate_means[groups], 0.0
        )
        coordinate_groups = groups[:, None].expand_as(x)
        maxima = torch.full_like(coordinate_counts, -torch.inf).scatter_reduce_(
            0,
            coordinate_groups,
            torch.where(mask, r[:, None], -torch.inf),
            reduce="amax",
        )
        minima = torch.full_like(coordinate_counts, torch.inf).scatter_reduce_(
            0,
            coordinate_groups,
            torch.where(mask, r[:, None], torch.inf),
            reduce="amin",
        )
        coordinate_centered = torch.where(
            (maxima == minima)[groups], 0.0, coordinate_centered
        )
        numerator = torch.zeros_like(coordinate_counts).index_add_(
            0, groups, coordinate_centered * x
        )
        denominator = (coordinate_counts - int(reduction == "unbiased")).clamp_min(1)
        supported_coordinates = coordinate_counts > 1
        covariance = torch.where(supported_coordinates, numerator / denominator, 0.0)
    rms = _art_coordinate_mean(covariance.square(), supported_coordinates).sqrt()
    magnitudes = {
        "reward_mad": mad,
        "raw_covariance": rms,
        "reward_std_normalized_covariance": rms / (stds + eps),
        "unit_normalized_covariance": torch.ones_like(rms),
    }[scale_mode] * gain
    signal = covariance / torch.where(mad > 0, mad, 1.0)[:, None]
    signal_rms = _art_coordinate_mean(signal.square(), supported_coordinates).sqrt()
    active = (counts > 1) & (mad > 0) & (signal_rms > 0) & (magnitudes > 0)
    if zero_signal_mode == "exact":
        magnitudes = torch.where(active, magnitudes, 0.0)
    if zero_signal_mode == "threshold":
        maxima = r.new_full((group_count,), -torch.inf).scatter_reduce_(
            0, groups, torch.where(valid_rows, r, -torch.inf), reduce="amax"
        )
        minima = r.new_full((group_count,), torch.inf).scatter_reduce_(
            0, groups, torch.where(valid_rows, r, torch.inf), reduce="amin"
        )
        active &= (maxima - minima > atol) & (rms > atol)
        magnitudes = torch.where(active, magnitudes, 0.0)
    if direction_mode == "historical":
        directions = signal / signal_rms.clamp_min(eps)[:, None]
    else:
        # Float64 norm avoids underflow for tiny but nonzero aggregates.
        norm = _art_coordinate_mean(
            covariance.double().square(), supported_coordinates
        ).sqrt()
        directions = (
            covariance.double() / torch.where(norm > 0, norm, 1.0)[:, None]
        ).float()
    directions = torch.where(active[:, None], directions, 0.0)
    shape = (group_count, *endpoints.shape[1:])
    return {
        "group_covariance": covariance.reshape(shape),
        "group_directions": directions.reshape(shape),
        "group_guidance_magnitudes": magnitudes,
        "group_active": active,
        "group_counts": counts,
        "group_reward_means": means,
        "group_reward_stds": stds,
        "group_reward_abs_means": mad,
        "group_covariance_rms": rms,
        "group_coordinate_counts": coordinate_counts.reshape(shape),
    }


def _validate_art_scalar(value: float, name: str, *, positive: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )
    return value


def _validate_art_batch(value: torch.Tensor, name: str) -> None:
    if value.ndim < 2 or value.shape[0] == 0 or value.numel() == 0:
        raise ValueError(f"{name} must have nonempty batch and feature dimensions")


def _validate_art_same_shape(reference: torch.Tensor, **values: torch.Tensor) -> None:
    for name, value in values.items():
        if value.shape != reference.shape:
            raise ValueError(f"{name} must have shape {tuple(reference.shape)}")


def _art_vector(
    value: torch.Tensor, reference: torch.Tensor, name: str
) -> torch.Tensor:
    """Accept one value per item, including explicit singleton feature axes."""
    if (
        value.ndim == 0
        or value.numel() != reference.shape[0]
        or value.shape[0] != reference.shape[0]
    ):
        raise ValueError(f"{name} must contain one value per item")
    return value.detach().to(device=reference.device).reshape(-1)


def _expand_art_vector(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return value.reshape((-1,) + (1,) * (reference.ndim - 1))


def _art_coordinate_mean(
    value: torch.Tensor, coordinate_mask: torch.Tensor | None
) -> torch.Tensor:
    if coordinate_mask is None:
        return value.flatten(1).mean(1)
    mask = torch.broadcast_to(coordinate_mask, value.shape)
    return torch.where(mask, value, 0.0).flatten(1).sum(1) / mask.flatten(1).sum(
        1
    ).clamp_min(1)


@torch.no_grad()
def art_trajectory_guidance(
    endpoints: torch.Tensor,
    returns: torch.Tensor,
    action_mask: torch.Tensor,
    group_size: int,
    *,
    groups: torch.Tensor | None = None,
    **covariance_options,
) -> dict:
    """Aggregate candidate chunks into covariance groups, before flattening.

    By default a group is the same-condition episodes at one decision.

    Args:
        endpoints: ``[decisions, episodes, actions, dims]`` executed chunks.
        returns: ``[episodes]`` episode returns shared by every decision, or
            ``[decisions, episodes]`` returns from each decision.
        action_mask: ``[decisions, episodes, actions]`` executed action slots.
        group_size: Episodes per reset group.
        groups: Optional ``[decisions, episodes]`` group indices that replace
            the per-decision condition groups; a group holding one executed
            chunk receives no guidance.
    """
    if endpoints.ndim != 4 or action_mask.shape != endpoints.shape[:3]:
        raise ValueError(
            "ART actions must be [decisions, episodes, actions, dims] with a matching action mask"
        )
    decisions, episodes = endpoints.shape[:2]
    if group_size < 2 or episodes % group_size:
        raise ValueError(
            f"ART needs complete groups of at least two trajectories, got {episodes=} and {group_size=}"
        )
    if returns.shape == (episodes,):
        returns = returns[None].expand(decisions, -1)
    elif returns.shape != (decisions, episodes):
        raise ValueError(
            f"ART returns must have shape {(episodes,)} or {(decisions, episodes)}, "
            f"got {tuple(returns.shape)}"
        )
    device = endpoints.device
    if groups is None:
        condition_groups = torch.arange(episodes, device=device) // group_size
        decision_ids = torch.arange(decisions, device=device)[:, None]
        groups = decision_ids * (episodes // group_size) + condition_groups[None]
        group_count = decisions * (episodes // group_size)
    elif groups.shape != (decisions, episodes):
        raise ValueError(
            f"Explicit ART groups must have shape {(decisions, episodes)} and "
            f"replace reset groups; got {tuple(groups.shape)}."
        )
    else:
        groups = groups.to(device=device, dtype=torch.long)
        group_count = int(groups.max()) + 1
    stats = art_scalar_covariance(
        endpoints.flatten(0, 1),
        returns.reshape(-1),
        groups.reshape(-1),
        group_count,
        coordinate_mask=action_mask.flatten(0, 1)[..., None],
        **covariance_options,
    )
    coordinate_mask = action_mask[..., None] & (
        stats["group_coordinate_counts"][groups] > 1
    )
    directions = torch.where(coordinate_mask, stats["group_directions"][groups], 0.0)
    return {
        "directions": directions,
        "magnitudes": stats["group_guidance_magnitudes"][groups],
        "coordinate_mask": coordinate_mask,
        "stats": stats,
    }


@torch.no_grad()
def art_state_clusters(
    features: torch.Tensor,
    buckets: torch.Tensor,
    trajectories: torch.Tensor,
    eligible: torch.Tensor,
    *,
    radius: float,
    min_size: int,
    max_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cover eligible rows with balls of nearby states from distinct trajectories.

    Rows of one bucket are taken as seeds in decreasing order of neighbors
    within ``radius``. A cluster holds its seed and the seed's nearest free
    neighbors within ``radius``, at most one row per trajectory and at most
    ``max_size`` rows. A ball smaller than ``min_size`` is discarded and its
    rows stay free for later seeds. The result is deterministic, so every rank
    that clusters the same rows builds the same groups.

    Args:
        features: ``[rows, features]`` coordinates of each row's state.
        buckets: ``[rows]`` integer buckets; clusters never span two buckets.
        trajectories: ``[rows]`` trajectory of each row.
        eligible: ``[rows]`` rows that may join a cluster.
        radius: Largest feature distance from a member to its seed.
        min_size: Smallest kept cluster.
        max_size: Largest cluster.

    Returns:
        ``labels``, the cluster of each row or -1, and ``seeds``, the seed row
        of each cluster in creation order.
    """
    if not 2 <= min_size <= max_size or not radius > 0:
        raise ValueError(
            "ART clusters need 2 <= min_size <= max_size and a positive radius; "
            f"got {min_size=}, {max_size=}, {radius=}."
        )
    features = features.detach().cpu().float()
    buckets = buckets.detach().cpu().long()
    trajectories = trajectories.detach().cpu().long()
    eligible = eligible.detach().cpu().bool()
    labels = torch.full((len(features),), -1, dtype=torch.long)
    seeds = []
    for bucket in torch.unique(buckets[eligible]).tolist():
        rows = torch.nonzero(eligible & (buckets == bucket)).flatten()
        if len(rows) < min_size:
            continue
        distances = torch.cdist(features[rows], features[rows])
        near = distances <= radius
        owners = trajectories[rows].tolist()
        free = torch.ones(len(rows), dtype=torch.bool)
        order = torch.sort(near.sum(1), descending=True, stable=True).indices
        for seed in order.tolist():
            if not free[seed]:
                continue
            candidates = torch.nonzero(free & near[seed]).flatten()
            candidates = candidates[
                torch.sort(distances[seed, candidates], stable=True).indices
            ]
            members, seen = [seed], {owners[seed]}
            for candidate in candidates.tolist():
                if len(members) == max_size:
                    break
                if owners[candidate] not in seen:
                    members.append(candidate)
                    seen.add(owners[candidate])
            if len(members) < min_size:
                continue
            free[members] = False
            labels[rows[members]] = len(seeds)
            seeds.append(int(rows[seed]))
    return labels, torch.tensor(seeds, dtype=torch.long)


def art_guidance_metrics(
    stats: dict[str, torch.Tensor],
    directions: torch.Tensor,
    magnitudes: torch.Tensor,
    rewards: torch.Tensor,
    coordinate_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Summarize per-row guidance and the group statistics it came from."""
    active = stats["group_active"]
    covariance = stats["group_covariance_rms"][active]
    direction_rms = _art_coordinate_mean(
        directions.float().square(), coordinate_mask
    ).sqrt()
    return {
        "actor/active_group_frac": active.float().mean().item(),
        "actor/covariance_rms": covariance.mean().item() if covariance.numel() else 0.0,
        "actor/guidance_rms": (direction_rms * magnitudes.float()).mean().item(),
        "actor/art_reward_mean": rewards.mean().item(),
        "actor/art_reward_std": rewards.std(correction=0).item(),
    }

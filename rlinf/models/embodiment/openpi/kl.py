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

"""OpenPI conditional-KL update controls (per-chunk KL clipping and early stop)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf, open_dict

from rlinf.algorithms.utils import (
    align_valid_action_mask,
    normalize_valid_action_mask,
)
from rlinf.config import KLStopCfg, validate_positive_target_kl
from rlinf.utils.logging import get_logger

KL_CLIP_TRANSITION_MEAN = "kl_clip_transition_mean"
MIN_CLIP_SCALE = 0.25

_SUPPORTED_LOSS_TYPES = ("actor", "actor_critic")
_KL_CLIP_STAT_KEYS = (
    "_kl_clip_kl_sum",
    "_kl_clip_kl_count",
    "_kl_clip_nonfinite_count",
    "_kl_clip_valid_count",
    "_kl_clip_tightened_count",
    "_kl_clip_extra_count",
)

logger = get_logger()


def _validate_flow_sde_fields(
    *,
    noise_method: Any,
    noise_level: Any,
    joint_logprob: bool,
    is_nft: bool,
    num_steps: Any,
    prefix: str,
    role: str | None = None,
    allow_none_num_steps: bool = False,
) -> None:
    field_prefix = f"{role}.model.openpi." if role is not None else ""
    step_label = f"integer {role} num_steps" if role is not None else "num_steps"
    if noise_method != "flow_sde":
        raise ValueError(
            f"{prefix}{field_prefix}noise_method='flow_sde', got {noise_method!r}."
        )
    if (
        isinstance(noise_level, bool)
        or not isinstance(noise_level, (int, float))
        or not 0 < noise_level < float("inf")
    ):
        raise ValueError(
            f"{prefix}finite positive {field_prefix}noise_level, got {noise_level!r}."
        )
    if joint_logprob:
        raise ValueError(f"{prefix}{field_prefix}joint_logprob=False.")
    if is_nft:
        raise ValueError(f"{prefix}{field_prefix}is_nft=False.")
    if num_steps is None and allow_none_num_steps:
        return
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError(f"{prefix}{step_label} >= 1, got {num_steps!r}.")


def validate_openpi_rl_transition_cfg(rl_cfg: Any, num_steps: int) -> None:
    """Require one stochastic Flow-SDE transition per action chunk on ``Pi0RL``."""
    _validate_flow_sde_fields(
        noise_method=rl_cfg.noise_method,
        noise_level=rl_cfg.noise_level,
        joint_logprob=rl_cfg.joint_logprob,
        is_nft=rl_cfg.is_nft,
        num_steps=num_steps,
        prefix="OpenPI transition statistics require ",
    )


def _to_cfg(value: Any) -> DictConfig:
    if value is None:
        return OmegaConf.create({})
    return value if OmegaConf.is_config(value) else OmegaConf.create(value)


def _resolve_openpi_kl_fields(model_cfg: Any, role: str) -> tuple[Any, ...]:
    openpi_cfg = model_cfg.get("openpi")
    if openpi_cfg is not None and not isinstance(openpi_cfg, Mapping):
        raise ValueError(
            f"Expected mapping for {role}.model.openpi, got {openpi_cfg!r}."
        )
    openpi_cfg = openpi_cfg or {}
    raw_task = openpi_cfg.get("task")
    task = str(raw_task).lower() if raw_task is not None else "sft"
    num_steps = openpi_cfg.get("num_steps", None)
    action_chunk = openpi_cfg.get("action_chunk", None)
    action_env_dim = openpi_cfg.get("action_env_dim", None)
    return (
        task,
        openpi_cfg.get("noise_method", "flow_ode"),
        openpi_cfg.get("noise_level", 0.0),
        bool(openpi_cfg.get("joint_logprob", False)),
        bool(openpi_cfg.get("is_nft", False)),
        model_cfg.get("num_steps", None) if num_steps is None else num_steps,
        model_cfg.get("num_action_chunks", None)
        if action_chunk is None
        else action_chunk,
        model_cfg.get("action_dim", None) if action_env_dim is None else action_env_dim,
    )


def _validate_openpi_role_fields(
    fields: tuple[Any, ...], *, role: str, feature: str
) -> None:
    task, noise_method, noise_level, joint_logprob, is_nft, num_steps, _, _ = fields
    if task != "rl":
        raise ValueError(
            f"{feature} requires {role}.model.openpi.task='rl', got {task!r}."
        )
    _validate_flow_sde_fields(
        noise_method=noise_method,
        noise_level=noise_level,
        joint_logprob=joint_logprob,
        is_nft=is_nft,
        num_steps=num_steps,
        prefix=f"{feature} requires ",
        role=role,
        allow_none_num_steps=True,
    )


def _validate_shared_algo_modes(
    cfg: DictConfig, algorithm: Mapping[str, Any], *, feature: str
) -> None:
    actor = cfg.get("actor") or {}
    if bool(cfg.runner.get("use_training_pipeline", False)):
        raise ValueError(
            f"{feature} requires runner.use_training_pipeline=False, got True."
        )
    if actor.get("training_backend") != "fsdp":
        raise ValueError(
            f"{feature} requires actor.training_backend='fsdp', "
            f"got {actor.get('training_backend')!r}."
        )
    raw_envs = algorithm.get("envs")
    if raw_envs is not None and not isinstance(raw_envs, Mapping):
        raise ValueError(f"Expected mapping for algorithm.envs, got {raw_envs!r}.")
    scopes: list[tuple[str, Mapping[str, Any]]] = [("algorithm", algorithm)]
    for env_name, env_overrides in (raw_envs or {}).items():
        if not isinstance(env_overrides, Mapping):
            raise ValueError(
                f"Expected mapping for algorithm.envs.{env_name}, got {env_overrides!r}."
            )
        scopes.append((f"algorithm.envs.{env_name}", env_overrides))
    for prefix, scope in scopes:
        loss_type = scope.get("loss_type", algorithm.get("loss_type"))
        if loss_type not in _SUPPORTED_LOSS_TYPES:
            raise ValueError(
                f"{feature} requires {prefix}.loss_type in "
                f"{_SUPPORTED_LOSS_TYPES!r}, got {loss_type!r}."
            )
        for field in ("logprob_type", "reward_type"):
            val = scope.get(field, algorithm.get(field))
            if val != "chunk_level":
                raise ValueError(
                    f"{feature} requires {prefix}.{field}='chunk_level', got {val!r}."
                )


def validate_openpi_kl_cfg(
    cfg: DictConfig, *, kl_clip_target: float | None, kl_stop: KLStopCfg
) -> None:
    """Validate OpenPI ``algorithm.kl_clip_target`` and ``algorithm.kl_stop``."""
    algorithm = cfg.get("algorithm") or {}
    actor = cfg.get("actor") or {}
    rollout = cfg.get("rollout") or {}
    actor_model_cfg = _to_cfg(actor.get("model"))
    actor_fields = _resolve_openpi_kl_fields(actor_model_cfg, "actor")
    feature = "algorithm.kl_stop" if kl_stop.enabled else "algorithm.kl_clip_target"
    _validate_shared_algo_modes(cfg, algorithm, feature=feature)
    _validate_openpi_role_fields(actor_fields, role="actor", feature=feature)

    if kl_stop.enabled:
        update_epoch = algorithm.get("update_epoch", 1)
        if type(update_epoch) is not int or update_epoch < 1:
            raise ValueError(
                "algorithm.kl_stop requires integer algorithm.update_epoch >= 1, "
                f"got {update_epoch!r}."
            )
        actor_openpi = actor_model_cfg.get("openpi") or {}
        if kl_stop.cache_prefix and not actor_openpi.get("train_expert_only", False):
            raise ValueError(
                "algorithm.kl_stop.cache_prefix requires "
                "actor.model.openpi.train_expert_only=True."
            )

    if kl_clip_target is None:
        return
    rollout_backend = rollout.get("rollout_backend", "huggingface")
    if rollout_backend != "huggingface":
        raise ValueError(
            "algorithm.kl_clip_target requires "
            f"rollout.rollout_backend='huggingface', got {rollout_backend!r}."
        )
    if bool(algorithm.get("recompute_logprobs", False)):
        raise ValueError(
            "algorithm.kl_clip_target requires algorithm.recompute_logprobs=False, got True."
        )
    rollout_model_override = _to_cfg(rollout.get("model"))
    raw_rollout_openpi = rollout_model_override.get("openpi")
    if raw_rollout_openpi is not None and not isinstance(raw_rollout_openpi, Mapping):
        raise ValueError(
            f"Expected mapping for rollout.model.openpi, got {raw_rollout_openpi!r}."
        )
    with ExitStack() as stack:
        for node in (cfg, actor_model_cfg, actor_model_cfg.get("openpi")):
            if isinstance(node, DictConfig):
                stack.enter_context(open_dict(node))
        merged_rollout_model_cfg = OmegaConf.merge(
            actor_model_cfg, rollout_model_override
        )
    rollout_fields = _resolve_openpi_kl_fields(merged_rollout_model_cfg, "rollout")
    _validate_openpi_role_fields(
        rollout_fields, role="rollout", feature="algorithm.kl_clip_target"
    )

    for idx, label in (
        (2, "openpi.noise_level"),
        (5, "denoise num_steps"),
        (6, "action_chunk"),
        (7, "action_env_dim"),
    ):
        actor_val = float(actor_fields[idx]) if idx == 2 else actor_fields[idx]
        rollout_val = float(rollout_fields[idx]) if idx == 2 else rollout_fields[idx]
        if actor_val != rollout_val:
            raise ValueError(
                f"algorithm.kl_clip_target requires matching actor and rollout {label}, "
                f"got actor={actor_fields[idx]!r} and rollout={rollout_fields[idx]!r}."
            )


@torch.no_grad()
def gaussian_transition_kl(
    old_mean: torch.Tensor,
    old_std: torch.Tensor,
    new_mean: torch.Tensor,
    new_std: torch.Tensor,
    *,
    valid_action_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return per-sample Gaussian KL over stochastic OpenPI transition dims.

    Dimensions where both stds are zero contribute zero KL; mismatched
    zero/positive stds contribute ``+inf``; negative stds yield ``NaN``.
    """
    old_mean, old_std = old_mean.float(), old_std.float()
    new_mean, new_std = new_mean.float(), new_std.float()
    if old_mean.ndim < 2 or not (
        old_mean.shape == old_std.shape == new_mean.shape == new_std.shape
    ):
        raise ValueError(
            "Expected matching >=2D Gaussian transition shapes for behavior "
            f"({tuple(old_mean.shape)}, {tuple(old_std.shape)}) and current "
            f"({tuple(new_mean.shape)}, {tuple(new_std.shape)})."
        )
    invalid = (old_std < 0) | (new_std < 0)
    old_det = old_std == 0
    new_det = new_std == 0
    safe_old_std = old_std.masked_fill(old_det | invalid, 1.0)
    safe_new_std = new_std.masked_fill(new_det | invalid, 1.0)
    ratio = safe_old_std / safe_new_std
    shift = (old_mean - new_mean) / safe_new_std
    variance_kl = ratio.square() - 1.0 - 2.0 * ratio.log()
    kl = 0.5 * (shift.square() + variance_kl.clamp_min(0.0))
    kl = kl.masked_fill(old_det & new_det, 0.0)
    kl = kl.masked_fill(old_det ^ new_det, torch.inf)
    kl = kl.masked_fill(invalid, torch.nan)
    if valid_action_mask is not None:
        action_mask = align_valid_action_mask(
            valid_action_mask, kl.shape, device=kl.device
        )
        kl = torch.where(action_mask, kl, 0.0)
    return kl.flatten(1).sum(dim=1)


def compute_kl_clip_scale(
    conditional_kl: torch.Tensor,
    loss_mask: torch.Tensor,
    target_kl: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-chunk clip scale, detached fp32 KL, and boolean valid mask."""
    target_kl = validate_positive_target_kl(target_kl, "algorithm.kl_clip_target")
    kl = conditional_kl.detach().to(dtype=torch.float32)
    if kl.ndim != 1:
        raise ValueError(
            f"Expected 1D per-chunk conditional_kl, got shape {tuple(kl.shape)}."
        )
    valid_mask = loss_mask.to(device=kl.device, dtype=torch.bool).flatten()
    if valid_mask.shape != kl.shape:
        raise ValueError(
            f"Expected loss_mask with {kl.numel()} entries, "
            f"got shape {tuple(loss_mask.shape)}."
        )
    # NaN KL keeps standard bounds so a bad row cannot poison clipped_ratio gradients;
    # +inf KL contracts to MIN_CLIP_SCALE as an infinite divergence.
    safe_kl = torch.where(valid_mask & ~torch.isnan(kl), kl, 0.0)
    scale = (target_kl / safe_kl.clamp_min(target_kl)).sqrt().clamp_min(MIN_CLIP_SCALE)
    return scale, kl, valid_mask


@dataclass(frozen=True)
class _ProbeBatch:
    inputs: Any
    mean: torch.Tensor
    std: torch.Tensor
    valid: torch.Tensor
    valid_action_mask: torch.Tensor | None = None


class OpenPIUpdateKLProbe:
    """Measure conditional KL against the actor at the start of an update round."""

    def __init__(
        self,
        score: Callable[[Any], dict[str, Any]],
        *,
        target_kl: float,
        group: dist.ProcessGroup | None,
        cache_prefix: bool = False,
    ) -> None:
        self._score = score
        self._group = group
        self._target_kl = validate_positive_target_kl(
            target_kl, "algorithm.kl_stop.target_kl"
        )
        self._cache_prefix = cache_prefix
        self._replay_cache: str | None = None
        self._remaining = 0
        self._captured: list[_ProbeBatch] = []
        self._reference: list[_ProbeBatch] | None = None
        self.valid_count = 0
        self._first_kl = 0.0
        self.last_kl: float | None = None
        self.stopped = False

    def configure_capture(self, choose_cache: Callable[[bool], str]) -> None:
        """Resolve the model's replay cache before FSDP wraps parameters."""
        self._replay_cache = choose_cache(self._cache_prefix)

    def capture_kwargs(self) -> dict[str, Any]:
        """Return forward kwargs capturing up to the remaining probe quota."""
        kwargs: dict[str, Any] = {
            "denoise_probe": "capture",
            "denoise_probe_count": self._remaining,
        }
        if self._replay_cache is not None:
            kwargs["replay_cache"] = self._replay_cache
        return kwargs

    def begin_round(self, batch_size_per_rank: int) -> None:
        """Select the leading samples of the first policy update batch as the probe."""
        self._reference = None
        self._captured.clear()
        self._remaining = min(128, batch_size_per_rank)
        self.valid_count = 0
        self._first_kl = 0.0
        self.last_kl = None
        self.stopped = False

    @property
    def needs_reference(self) -> bool:
        """Whether the training forward should capture reference statistics."""
        return self._remaining > 0

    @property
    def has_captured_reference(self) -> bool:
        """Whether reference microbatches are staged and awaiting ``finish_reference``."""
        return bool(self._captured)

    def capture_reference(
        self,
        stats: dict[str, Any],
        loss_mask: torch.Tensor | None,
        *,
        valid_action_mask: torch.Tensor | None = None,
    ) -> None:
        """Record reference statistics from a microbatch in the first policy update."""
        count = min(self._remaining, stats["mean"].size(0))
        self._remaining -= count
        mean = stats["mean"][:count]
        std = stats["std"][:count]
        stochastic = std > 0
        probe_action_mask: torch.Tensor | None = None
        if valid_action_mask is not None:
            probe_action_mask = normalize_valid_action_mask(
                valid_action_mask[:count],
                batch_size=count,
                chunk_count=stochastic.shape[1],
                device=stochastic.device,
            )
            stochastic = stochastic & align_valid_action_mask(
                probe_action_mask, stochastic.shape, device=stochastic.device
            )
        valid = stochastic.flatten(1).any(dim=1)
        if loss_mask is not None:
            valid &= loss_mask[:count].reshape(count).to(valid)
        self._captured.append(
            _ProbeBatch(
                inputs=stats["probe_inputs"],
                mean=mean,
                std=std,
                valid=valid,
                valid_action_mask=probe_action_mask,
            )
        )

    def finish_reference(self) -> None:
        """Assemble the reference after the first gradient accumulation."""
        self._remaining = 0
        valid = torch.cat([batch.valid for batch in self._captured])
        valid_count = valid.sum()
        dist.all_reduce(valid_count, group=self._group)
        self.valid_count = int(valid_count.item())
        self._reference = list(self._captured) if self.valid_count > 0 else None
        self._captured.clear()

    def check(self) -> None:
        """Measure and all-reduce the current conditional KL against the reference."""
        reference = self._reference
        if not reference:
            return
        # Replay each microbatch with its original shape so heterogeneous envs
        # with differing action dimensions do not need cross-batch concatenation.
        kl_sum: torch.Tensor | None = None
        for entry in reference:
            scored = self._score(entry.inputs)
            count = entry.mean.size(0)
            chunk_kl = gaussian_transition_kl(
                entry.mean,
                entry.std,
                scored["mean"][:count],
                scored["std"][:count],
                valid_action_mask=entry.valid_action_mask,
            )
            batch_kl = chunk_kl.masked_fill(~entry.valid, 0.0).sum()
            kl_sum = batch_kl if kl_sum is None else kl_sum + batch_kl
        assert kl_sum is not None
        dist.all_reduce(kl_sum, group=self._group)
        kl = kl_sum.item() / self.valid_count
        if not math.isfinite(kl):
            raise RuntimeError(f"Expected finite policy update KL, got {kl}.")
        if self.last_kl is None:
            self._first_kl = kl
        self.last_kl = kl
        self.stopped = kl >= self._target_kl

    def round_metrics(
        self, steps_used: int, step_budget: int
    ) -> dict[str, int | float]:
        """Report update usage and measured KL for the current round."""
        metrics: dict[str, int | float] = {
            "actor/kl_stop/steps_used": steps_used,
            "actor/kl_stop/used_frac": steps_used / step_budget,
            "actor/kl_stop/stopped": int(self.stopped),
            "actor/kl_stop/probe_count": self.valid_count,
        }
        if self.last_kl is not None:
            metrics["actor/kl_stop/first_kl"] = self._first_kl
            metrics["actor/kl_stop/last_kl"] = self.last_kl
        return metrics

    def end_round(self) -> None:
        """Release staged probe inputs and reference tensors."""
        self._reference = None
        self._captured.clear()
        self._remaining = 0


class OpenPIKLClipper:
    """Per-chunk conditional-KL clip scaler and round-level sufficient statistics."""

    def __init__(self, target_kl: float) -> None:
        self._target_kl = validate_positive_target_kl(
            target_kl, "algorithm.kl_clip_target"
        )
        self._totals: torch.Tensor | None = None
        self._extra_count: torch.Tensor | None = None

    def prepare_forward(
        self, forward_inputs: dict[str, Any] | None
    ) -> tuple[dict[str, Any], torch.Tensor]:
        """Strip rollout transition mean before FSDP casting without mutating caller state."""
        if forward_inputs is None or KL_CLIP_TRANSITION_MEAN not in forward_inputs:
            raise ValueError(
                "algorithm.kl_clip_target requires rollout transition mean "
                f"({KL_CLIP_TRANSITION_MEAN}) in forward_inputs."
            )
        old_mean = forward_inputs[KL_CLIP_TRANSITION_MEAN]
        clean_inputs = {
            key: value
            for key, value in forward_inputs.items()
            if key != KL_CLIP_TRANSITION_MEAN
        }
        return clean_inputs, old_mean

    @torch.no_grad()
    def compute_scale(
        self,
        old_mean: torch.Tensor,
        current_stats: dict[str, torch.Tensor],
        loss_mask: torch.Tensor | None,
        *,
        valid_action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-chunk clip scale and accumulate KL statistics for the round.

        Flow-SDE transition std depends only on ``(num_steps, noise_level,
        denoise_ind)``, which validation requires to match between rollout and
        actor, so ``current_stats["std"]`` equals the rollout std.
        """
        cur_mean = current_stats["mean"]
        cur_std = current_stats["std"]
        conditional_kl = gaussian_transition_kl(
            old_mean.to(device=cur_mean.device),
            cur_std,
            cur_mean,
            cur_std,
            valid_action_mask=valid_action_mask,
        )
        bsz = cur_mean.shape[0]
        mask = (
            torch.ones(bsz, device=cur_mean.device, dtype=torch.bool)
            if loss_mask is None
            else loss_mask.detach()
        )
        if valid_action_mask is not None:
            action_mask = normalize_valid_action_mask(
                valid_action_mask,
                batch_size=bsz,
                chunk_count=cur_mean.shape[1],
                device=cur_mean.device,
            )
            mask = mask.to(device=cur_mean.device, dtype=torch.bool).reshape(
                bsz
            ) & action_mask.any(dim=1)
        scale, kl, valid_mask = compute_kl_clip_scale(
            conditional_kl, mask, self._target_kl
        )
        finite_mask = valid_mask & torch.isfinite(kl)
        nonfinite_mask = valid_mask & ~finite_mask
        finite_kl = torch.where(finite_mask, kl, 0.0)
        tightened = valid_mask & (scale < 1.0)
        batch_totals = torch.stack(
            (
                finite_kl.sum(),
                finite_mask.sum().float(),
                nonfinite_mask.sum().float(),
                valid_mask.sum().float(),
                tightened.sum().float(),
            )
        )
        self._totals = (
            batch_totals if self._totals is None else self._totals + batch_totals
        )
        return scale

    @torch.no_grad()
    def record_extra_count(self, extra_count: float | torch.Tensor) -> None:
        """Accumulate the microbatch count of chunks clipped only by narrowed bounds."""
        if isinstance(extra_count, torch.Tensor):
            value = extra_count.detach().to(dtype=torch.float32).reshape(())
        else:
            device = self._totals.device if self._totals is not None else None
            value = torch.tensor(float(extra_count), device=device, dtype=torch.float32)
        if self._extra_count is None:
            self._extra_count = value
        else:
            self._extra_count = self._extra_count + value.to(
                device=self._extra_count.device
            )

    def reduce_round_metrics(
        self, all_reduce_fn: Callable[..., dict[str, float]]
    ) -> dict[str, float]:
        """Sum-reduce per-chunk KL-clipping statistics across DP ranks."""
        if self._totals is None:
            self._extra_count = None
            return {}
        extra_tensor = (
            self._totals.new_zeros(())
            if self._extra_count is None
            else self._extra_count.to(
                device=self._totals.device, dtype=self._totals.dtype
            )
        )
        totals = (
            torch.cat((self._totals, extra_tensor.unsqueeze(0))).detach().cpu().tolist()
        )
        self._totals = None
        self._extra_count = None
        stats = dict(
            zip(
                _KL_CLIP_STAT_KEYS,
                (float(x) for x in totals),
                strict=True,
            )
        )
        reduced = all_reduce_fn(stats, op=dist.ReduceOp.SUM)
        kl_sum, kl_count, nonfinite, valid_count, tightened, extra = (
            reduced[key] for key in _KL_CLIP_STAT_KEYS
        )
        nonfinite_fraction = nonfinite / valid_count if valid_count else 0.0
        if nonfinite > 0:
            logger.warning(
                "openpi kl_clip: observed %.0f non-finite conditional KL sample(s) "
                "out of %.0f valid chunk(s) (fraction=%.4f); NaN rows kept standard "
                "clip bounds and +inf rows contracted to MIN_CLIP_SCALE=%.2f.",
                nonfinite,
                valid_count,
                nonfinite_fraction,
                MIN_CLIP_SCALE,
            )
        return {
            "actor/conditional_kl_mean": kl_sum / kl_count if kl_count else 0.0,
            "actor/kl_clip_tightened_fraction": (
                tightened / valid_count if valid_count else 0.0
            ),
            "actor/kl_clip_extra_fraction": extra / valid_count if valid_count else 0.0,
            "actor/kl_clip_nonfinite_fraction": nonfinite_fraction,
        }


def build_openpi_kl_controls(
    model: Any,
    *,
    kl_clip_target: float | None,
    kl_stop: KLStopCfg,
    score_fn: Callable[..., dict[str, Any]],
    group: dist.ProcessGroup | None,
) -> tuple[OpenPIKLClipper | None, OpenPIUpdateKLProbe | None]:
    """Build ``(OpenPIKLClipper, OpenPIUpdateKLProbe)`` before FSDP wraps ``model``."""
    from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL

    if kl_clip_target is None and not kl_stop.enabled:
        return None, None
    if not isinstance(model, Pi0RL):
        raise NotImplementedError(
            "OpenPI KL controls require Pi0RL (actor.model.openpi.task='rl'), "
            f"got {type(model).__name__}."
        )
    model.validate_transition_stats_support()

    clipper = OpenPIKLClipper(kl_clip_target) if kl_clip_target is not None else None
    probe = None
    if kl_stop.enabled:
        assert kl_stop.target_kl is not None
        probe = OpenPIUpdateKLProbe(
            lambda probe_inputs: score_fn(probe_inputs, denoise_probe="score"),
            target_kl=kl_stop.target_kl,
            group=group,
            cache_prefix=kl_stop.cache_prefix,
        )
        probe.configure_capture(model.select_replay_cache)
    return clipper, probe

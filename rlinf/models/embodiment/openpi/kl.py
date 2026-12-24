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
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf, open_dict

from rlinf.algorithms.utils import (
    align_valid_action_mask,
    normalize_valid_action_mask,
)

KL_CLIP_TRANSITION_MEAN = "kl_clip_transition_mean"
KL_CLIP_TRANSITION_STD = "kl_clip_transition_std"
MIN_CLIP_SCALE = 0.25

_SUPPORTED_LOSS_TYPES = ("actor", "actor_critic")
_KL_STOP_KEYS = frozenset({"enabled", "target_kl", "cache_prefix"})
_KL_CLIP_STAT_KEYS = (
    "_kl_clip_kl_sum",
    "_kl_clip_kl_count",
    "_kl_clip_valid_count",
    "_kl_clip_tightened_count",
    "_kl_clip_extra_count",
)


def validate_positive_target_kl(value: Any, field: str) -> float:
    """Validate and return a finite positive KL threshold."""
    if type(value) not in (int, float) or not 0 < value < float("inf"):
        raise ValueError(f"Expected a finite positive {field}, got {value!r}.")
    return float(value)


def validate_openpi_rl_transition_cfg(rl_cfg: Any, num_steps: int) -> None:
    """Require one stochastic Flow-SDE transition per action chunk on ``Pi0RL``."""
    if rl_cfg.noise_method != "flow_sde":
        raise ValueError(
            "OpenPI transition statistics require noise_method='flow_sde', "
            f"got {rl_cfg.noise_method!r}."
        )
    if not (math.isfinite(rl_cfg.noise_level) and rl_cfg.noise_level > 0):
        raise ValueError(
            "OpenPI transition statistics require a finite positive noise_level, "
            f"got {rl_cfg.noise_level!r}."
        )
    if rl_cfg.joint_logprob:
        raise ValueError("OpenPI transition statistics require joint_logprob=False.")
    if rl_cfg.is_nft:
        raise ValueError("OpenPI transition statistics require is_nft=False.")
    if num_steps < 1:
        raise ValueError(
            f"OpenPI transition statistics require num_steps >= 1, got {num_steps!r}."
        )


def _to_cfg(value: Any) -> DictConfig:
    if value is None:
        return OmegaConf.create({})
    return value if OmegaConf.is_config(value) else OmegaConf.create(value)


def _resolve_openpi_kl_fields(
    model_cfg: Any, role: str
) -> tuple[str, Any, Any, bool, bool, Any, Any, Any]:
    openpi_cfg = model_cfg.get("openpi")
    if openpi_cfg is not None and not isinstance(openpi_cfg, Mapping):
        raise ValueError(
            f"Expected mapping for {role}.model.openpi, got {openpi_cfg!r}."
        )
    openpi_cfg = openpi_cfg or {}
    raw_task = openpi_cfg.get("task")
    task = str(raw_task).lower() if raw_task is not None else "sft"
    noise_method = openpi_cfg.get("noise_method", "flow_ode")
    noise_level = openpi_cfg.get("noise_level", 0.0)
    joint_logprob = bool(openpi_cfg.get("joint_logprob", False))
    is_nft = bool(openpi_cfg.get("is_nft", False))
    num_steps = openpi_cfg.get("num_steps", None)
    if num_steps is None:
        num_steps = model_cfg.get("num_steps", None)
    action_chunk = openpi_cfg.get("action_chunk", None)
    if action_chunk is None:
        action_chunk = model_cfg.get("num_action_chunks", None)
    action_env_dim = openpi_cfg.get("action_env_dim", None)
    if action_env_dim is None:
        action_env_dim = model_cfg.get("action_dim", None)
    return (
        task,
        noise_method,
        noise_level,
        joint_logprob,
        is_nft,
        num_steps,
        action_chunk,
        action_env_dim,
    )


def _validate_openpi_role_fields(
    fields: tuple[str, Any, Any, bool, bool, Any, Any, Any],
    *,
    role: str,
    feature: str,
) -> None:
    task, noise_method, noise_level, joint_logprob, is_nft, num_steps, _, _ = fields
    if task != "rl":
        raise ValueError(
            f"{feature} requires {role}.model.openpi.task='rl', got {task!r}."
        )
    if noise_method != "flow_sde":
        raise ValueError(
            f"{feature} requires {role}.model.openpi.noise_method='flow_sde', "
            f"got {noise_method!r}."
        )
    if type(noise_level) not in (int, float) or not 0 < noise_level < float("inf"):
        raise ValueError(
            f"{feature} requires a finite positive {role}.model.openpi.noise_level, "
            f"got {noise_level!r}."
        )
    if joint_logprob:
        raise ValueError(f"{feature} requires {role}.model.openpi.joint_logprob=False.")
    if is_nft:
        raise ValueError(f"{feature} requires {role}.model.openpi.is_nft=False.")
    if num_steps is not None and (type(num_steps) is not int or num_steps < 1):
        raise ValueError(
            f"{feature} requires integer {role} num_steps >= 1, got {num_steps!r}."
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
                f"Expected mapping for algorithm.envs.{env_name}, "
                f"got {env_overrides!r}."
            )
        scopes.append((f"algorithm.envs.{env_name}", env_overrides))

    base_loss_type = algorithm.get("loss_type")
    base_logprob_type = algorithm.get("logprob_type")
    base_reward_type = algorithm.get("reward_type")
    for prefix, scope in scopes:
        loss_type = scope.get("loss_type", base_loss_type)
        if loss_type not in _SUPPORTED_LOSS_TYPES:
            raise ValueError(
                f"{feature} requires {prefix}.loss_type in "
                f"{_SUPPORTED_LOSS_TYPES!r}, got {loss_type!r}."
            )
        logprob_type = scope.get("logprob_type", base_logprob_type)
        if logprob_type != "chunk_level":
            raise ValueError(
                f"{feature} requires {prefix}.logprob_type='chunk_level', "
                f"got {logprob_type!r}."
            )
        reward_type = scope.get("reward_type", base_reward_type)
        if reward_type != "chunk_level":
            raise ValueError(
                f"{feature} requires {prefix}.reward_type='chunk_level', "
                f"got {reward_type!r}."
            )


def _parse_kl_stop_cfg(algorithm: Mapping[str, Any]) -> tuple[bool, float | None, bool]:
    raw_kl_stop = algorithm.get("kl_stop")
    if raw_kl_stop is not None and not isinstance(raw_kl_stop, Mapping):
        raise ValueError(
            f"Expected mapping for algorithm.kl_stop, got {raw_kl_stop!r}."
        )
    kl_stop = raw_kl_stop or {}
    unknown_keys = sorted(set(kl_stop.keys()) - _KL_STOP_KEYS)
    if unknown_keys:
        raise ValueError(
            f"Unexpected keys in algorithm.kl_stop: {unknown_keys}; "
            f"expected only {sorted(_KL_STOP_KEYS)}."
        )
    enabled = kl_stop.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(
            f"Expected boolean algorithm.kl_stop.enabled, got {enabled!r}."
        )
    if not enabled:
        return False, None, False
    cache_prefix = kl_stop.get("cache_prefix", False)
    if not isinstance(cache_prefix, bool):
        raise ValueError(
            f"Expected boolean algorithm.kl_stop.cache_prefix, got {cache_prefix!r}."
        )
    target_kl = validate_positive_target_kl(
        kl_stop.get("target_kl"), "algorithm.kl_stop.target_kl"
    )
    return True, target_kl, cache_prefix


def validate_openpi_kl_cfg(cfg: DictConfig, *, only_eval: bool) -> None:
    """Validate OpenPI ``algorithm.kl_clip_target`` and ``algorithm.kl_stop``.

    When ``algorithm.kl_clip_target`` is active, derives
    ``actor.model.openpi._collect_kl_stats = True`` so rollout and actor
    ``Pi0RL`` instances collect rollout transition stats without modifying
    shared rollout workers.
    """
    if only_eval:
        return

    algorithm = cfg.get("algorithm") or {}
    kl_clip_target = algorithm.get("kl_clip_target")
    kl_stop_enabled, _, cache_prefix = _parse_kl_stop_cfg(algorithm)
    kl_clip_enabled = kl_clip_target is not None
    if not kl_clip_enabled and not kl_stop_enabled:
        return
    if kl_clip_enabled:
        validate_positive_target_kl(kl_clip_target, "algorithm.kl_clip_target")

    actor = cfg.get("actor") or {}
    rollout = cfg.get("rollout") or {}
    actor_model_cfg = _to_cfg(actor.get("model"))
    actor_fields = _resolve_openpi_kl_fields(actor_model_cfg, "actor")

    if kl_stop_enabled:
        _validate_shared_algo_modes(cfg, algorithm, feature="algorithm.kl_stop")
        update_epoch = algorithm.get("update_epoch", 1)
        if type(update_epoch) is not int or update_epoch < 1:
            raise ValueError(
                "algorithm.kl_stop requires integer algorithm.update_epoch >= 1, "
                f"got {update_epoch!r}."
            )
        _validate_openpi_role_fields(
            actor_fields, role="actor", feature="algorithm.kl_stop"
        )
        actor_openpi = actor_model_cfg.get("openpi") or {}
        if cache_prefix and not actor_openpi.get("train_expert_only", False):
            raise ValueError(
                "algorithm.kl_stop.cache_prefix requires "
                "actor.model.openpi.train_expert_only=True."
            )

    if kl_clip_enabled:
        _validate_shared_algo_modes(cfg, algorithm, feature="algorithm.kl_clip_target")
        rollout_backend = rollout.get("rollout_backend", "huggingface")
        if rollout_backend != "huggingface":
            raise ValueError(
                "algorithm.kl_clip_target requires "
                f"rollout.rollout_backend='huggingface', got {rollout_backend!r}."
            )
        if bool(algorithm.get("recompute_logprobs", False)):
            raise ValueError(
                "algorithm.kl_clip_target requires "
                "algorithm.recompute_logprobs=False, got True."
            )

        _validate_openpi_role_fields(
            actor_fields, role="actor", feature="algorithm.kl_clip_target"
        )
        rollout_model_override = _to_cfg(rollout.get("model"))
        raw_rollout_openpi = rollout_model_override.get("openpi")
        if raw_rollout_openpi is not None and not isinstance(
            raw_rollout_openpi, Mapping
        ):
            raise ValueError(
                "Expected mapping for rollout.model.openpi, "
                f"got {raw_rollout_openpi!r}."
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

        if float(actor_fields[2]) != float(rollout_fields[2]):
            raise ValueError(
                "algorithm.kl_clip_target requires matching actor and rollout "
                f"openpi.noise_level, got actor={actor_fields[2]!r} and "
                f"rollout={rollout_fields[2]!r}."
            )
        if actor_fields[5] != rollout_fields[5]:
            raise ValueError(
                "algorithm.kl_clip_target requires matching actor and rollout "
                f"denoise num_steps, got actor={actor_fields[5]!r} and "
                f"rollout={rollout_fields[5]!r}."
            )
        if actor_fields[6] != rollout_fields[6]:
            raise ValueError(
                "algorithm.kl_clip_target requires matching actor and rollout "
                f"action_chunk, got actor={actor_fields[6]!r} and "
                f"rollout={rollout_fields[6]!r}."
            )
        if actor_fields[7] != rollout_fields[7]:
            raise ValueError(
                "algorithm.kl_clip_target requires matching actor and rollout "
                f"action_env_dim, got actor={actor_fields[7]!r} and "
                f"rollout={rollout_fields[7]!r}."
            )

        raw_actor_model = actor.get("model")
        raw_actor_openpi = (
            raw_actor_model.get("openpi")
            if isinstance(raw_actor_model, Mapping)
            else None
        )
        if isinstance(raw_actor_openpi, DictConfig):
            with open_dict(raw_actor_openpi):
                raw_actor_openpi["_collect_kl_stats"] = True
        elif isinstance(raw_actor_openpi, dict):
            raw_actor_openpi["_collect_kl_stats"] = True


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

    Dimensions where both standard deviations are zero have zero log-probability
    under ``rl_sampler.gaussian_logprob`` and contribute zero KL; dimensions
    where only one side is deterministic contribute ``+inf``; negative standard
    deviations yield ``NaN`` without a host sync.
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
        self.capture_kwargs: dict[str, Any] = {"denoise_probe": "capture"}
        self._remaining = 0
        self._captured: list[_ProbeBatch] = []
        self._reference: list[_ProbeBatch] | None = None
        self.valid_count = 0
        self._first_kl = 0.0
        self.last_kl: float | None = None
        self.stopped = False

    def configure_capture(self, choose_cache: Callable[[bool], str]) -> None:
        """Resolve the model's replay cache before FSDP wraps parameters."""
        self.capture_kwargs["replay_cache"] = choose_cache(self._cache_prefix)

    def begin_round(self, batch_size_per_rank: int) -> None:
        """Select the leading samples of the first optimizer batch as the probe."""
        self._reference = None
        self._captured.clear()
        self._remaining = min(128, batch_size_per_rank)
        self.valid_count = 0
        self._first_kl = 0.0
        self.last_kl = None
        self.stopped = False

    @property
    def needs_reference(self) -> bool:
        """Whether the training forward should return reference statistics."""
        return self._remaining > 0

    def capture_reference(
        self,
        stats: dict[str, Any],
        loss_mask: torch.Tensor | None,
        *,
        valid_action_mask: torch.Tensor | None = None,
    ) -> None:
        """Record reference statistics from a microbatch in the first update."""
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
        valid = torch.cat([batch.valid for batch in self._captured])
        valid_count = valid.sum()
        dist.all_reduce(valid_count, group=self._group)
        self.valid_count = int(valid_count.item())
        self._reference = list(self._captured) if self.valid_count > 0 else None
        self._captured.clear()

    @contextmanager
    def check(self) -> Iterator[None]:
        """Reduce the current KL while the caller handles host-only bookkeeping."""
        reference = self._reference
        if not reference:
            yield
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
        reduction = dist.all_reduce(kl_sum, group=self._group, async_op=True)
        try:
            yield
        finally:
            reduction.wait()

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
        """Release the staged inputs and reference tensors for the completed round."""
        self._reference = None
        self._captured.clear()
        self._remaining = 0


@dataclass(frozen=True)
class _MicroBatchKLState:
    behavior_stats: dict[str, torch.Tensor] | None
    captured_probe: bool


class OpenPIKLController:
    """Actor-side controller for OpenPI KL-adaptive clipping and KL early stop."""

    def __init__(
        self,
        *,
        kl_clip_target: float | None = None,
        probe: OpenPIUpdateKLProbe | None = None,
    ) -> None:
        self._kl_clip_target = (
            validate_positive_target_kl(kl_clip_target, "algorithm.kl_clip_target")
            if kl_clip_target is not None
            else None
        )
        self._probe = probe
        self._kl_clip_totals: torch.Tensor | None = None

    @property
    def has_step_check(self) -> bool:
        """Whether optimizer-step KL early stopping is enabled."""
        return self._probe is not None

    @property
    def stopped(self) -> bool:
        """Whether the current update round reached the early-stop threshold."""
        return self._probe is not None and self._probe.stopped

    def begin_round(self, batch_size_per_rank: int) -> None:
        """Reset per-round probe and clipping accumulators."""
        self._kl_clip_totals = None
        if self._probe is not None:
            self._probe.begin_round(batch_size_per_rank)

    def before_forward(
        self, forward_inputs: dict[str, Any] | None
    ) -> tuple[dict[str, Any] | None, dict[str, Any], _MicroBatchKLState]:
        """Extract rollout transition stats before FSDP input casting and select forward kwargs."""
        extra_kwargs: dict[str, Any] = {}
        behavior_stats = None
        captured_probe = False

        if self._probe is not None and self._probe.needs_reference:
            extra_kwargs.update(self._probe.capture_kwargs)
            captured_probe = True

        if self._kl_clip_target is not None:
            if forward_inputs is None or (
                KL_CLIP_TRANSITION_MEAN not in forward_inputs
                or KL_CLIP_TRANSITION_STD not in forward_inputs
            ):
                raise ValueError(
                    "algorithm.kl_clip_target requires rollout transition stats "
                    f"({KL_CLIP_TRANSITION_MEAN}, {KL_CLIP_TRANSITION_STD}) in "
                    "forward_inputs."
                )
            behavior_stats = {
                "mean": forward_inputs[KL_CLIP_TRANSITION_MEAN],
                "std": forward_inputs[KL_CLIP_TRANSITION_STD],
            }
            # Copy without mutating the caller's dict so later epochs reuse it,
            # and keep rollout stats out of FSDP forward-input casting.
            forward_inputs = {
                key: value
                for key, value in forward_inputs.items()
                if key not in (KL_CLIP_TRANSITION_MEAN, KL_CLIP_TRANSITION_STD)
            }
            extra_kwargs["return_transition_stats"] = True

        return (
            forward_inputs,
            extra_kwargs,
            _MicroBatchKLState(
                behavior_stats=behavior_stats, captured_probe=captured_probe
            ),
        )

    def after_forward(
        self,
        output_dict: dict[str, Any],
        loss_kwargs: dict[str, Any],
        state: _MicroBatchKLState,
    ) -> None:
        """Record probe references and tighten per-chunk PPO clip bounds in ``loss_kwargs``."""
        valid_action_mask = loss_kwargs.get("valid_action_mask")
        if state.captured_probe and self._probe is not None:
            self._probe.capture_reference(
                output_dict.pop("denoise_probe"),
                loss_kwargs.get("loss_mask"),
                valid_action_mask=valid_action_mask,
            )

        if self._kl_clip_target is None:
            return

        assert state.behavior_stats is not None
        current_stats = output_dict.pop("transition_stats")
        conditional_kl = gaussian_transition_kl(
            state.behavior_stats["mean"],
            state.behavior_stats["std"],
            current_stats["mean"],
            current_stats["std"],
            valid_action_mask=valid_action_mask,
        )
        self._apply_kl_clip(conditional_kl, loss_kwargs)

    @torch.no_grad()
    def _apply_kl_clip(
        self, conditional_kl: torch.Tensor, loss_kwargs: dict[str, Any]
    ) -> None:
        assert self._kl_clip_target is not None
        logprobs = loss_kwargs["logprobs"].detach()
        old_logprobs = loss_kwargs["old_logprobs"].detach()
        advantages = loss_kwargs["advantages"].detach().flatten()
        bsz = logprobs.shape[0]
        raw_mask = loss_kwargs.get("loss_mask")
        if raw_mask is None:
            loss_mask = torch.ones(bsz, device=logprobs.device, dtype=torch.bool)
        else:
            loss_mask = raw_mask.detach()
        valid_action_mask = loss_kwargs.get("valid_action_mask")
        if valid_action_mask is not None:
            chunk_count = valid_action_mask.shape[1]
            action_mask = normalize_valid_action_mask(
                valid_action_mask,
                batch_size=bsz,
                chunk_count=chunk_count,
                device=logprobs.device,
            )
            loss_mask = loss_mask.to(device=logprobs.device, dtype=torch.bool).reshape(
                bsz
            ) & action_mask.any(dim=1)
            logprobs = logprobs.reshape(bsz, chunk_count, -1).masked_fill(
                ~action_mask.unsqueeze(-1), 0.0
            )
            old_logprobs = old_logprobs.reshape(bsz, chunk_count, -1).masked_fill(
                ~action_mask.unsqueeze(-1), 0.0
            )

        scale, kl, valid_mask = compute_kl_clip_scale(
            conditional_kl.to(device=logprobs.device),
            loss_mask,
            self._kl_clip_target,
        )
        base_low = float(loss_kwargs["clip_ratio_low"])
        base_high = float(loss_kwargs["clip_ratio_high"])
        scaled_low = base_low * scale
        scaled_high = base_high * scale
        loss_kwargs["clip_ratio_low"] = scaled_low
        loss_kwargs["clip_ratio_high"] = scaled_high

        # Chunk-level ratio matching ``preprocess_loss_inputs`` + ``compute_ppo_actor_loss``.
        chunk_lp = logprobs.float().reshape(bsz, -1).sum(dim=1)
        chunk_old_lp = old_logprobs.float().reshape(bsz, -1).sum(dim=1)
        log_ratio = torch.where(valid_mask, chunk_lp - chunk_old_lp, 0.0)
        clip_min_lr = loss_kwargs.get("clip_log_ratio_min")
        if clip_min_lr is not None:
            log_ratio = torch.clamp(log_ratio, min=clip_min_lr)
        clip_max_lr = loss_kwargs.get("clip_log_ratio_max")
        if clip_max_lr is not None:
            log_ratio = torch.clamp(log_ratio, max=clip_max_lr)
        ratio = torch.where(valid_mask, torch.exp(log_ratio), 0.0)

        loss1 = -advantages * ratio
        adapted_clip = loss1 < -advantages * ratio.clamp(
            min=1.0 - scaled_low, max=1.0 + scaled_high
        )
        standard_clip = loss1 < -advantages * ratio.clamp(
            min=1.0 - base_low, max=1.0 + base_high
        )
        extra_clipped = adapted_clip & ~standard_clip & valid_mask

        finite_mask = valid_mask & torch.isfinite(kl)
        finite_kl = torch.where(finite_mask, kl, 0.0)
        tightened = valid_mask & (scale < 1.0)
        batch_totals = torch.stack(
            (
                finite_kl.sum(),
                finite_mask.sum().float(),
                valid_mask.sum().float(),
                tightened.sum().float(),
                extra_clipped.sum().float(),
            )
        )
        self._kl_clip_totals = (
            batch_totals
            if self._kl_clip_totals is None
            else self._kl_clip_totals + batch_totals
        )

    def finish_reference(self) -> None:
        """Reduce captured probe counts after the first global batch."""
        if self._probe is not None:
            self._probe.finish_reference()

    def check_step(self) -> AbstractContextManager[None]:
        """Run the post-step KL early-stopping check, overlapping async all-reduce."""
        if self._probe is not None:
            return self._probe.check()
        return nullcontext()

    def round_metrics(
        self, steps_used: int, step_budget: int
    ) -> dict[str, int | float]:
        """Return per-round early-stopping metrics, if enabled."""
        if self._probe is not None:
            return self._probe.round_metrics(steps_used, step_budget)
        return {}

    def end_round(self) -> None:
        """Release staged GPU probe tensors at the end of a training round."""
        if self._probe is not None:
            self._probe.end_round()

    def reduce_round_metrics(
        self, all_reduce_fn: Callable[..., dict[str, float]]
    ) -> dict[str, float]:
        """Sum-reduce per-chunk KL-clipping sufficient statistics across DP ranks."""
        if self._kl_clip_target is None or self._kl_clip_totals is None:
            self._kl_clip_totals = None
            return {}
        totals = self._kl_clip_totals.detach().cpu().tolist()
        self._kl_clip_totals = None
        stats = dict(zip(_KL_CLIP_STAT_KEYS, (float(x) for x in totals), strict=True))
        reduced = all_reduce_fn(stats, op=dist.ReduceOp.SUM)
        kl_sum, kl_count, valid_count, tightened, extra = (
            reduced[key] for key in _KL_CLIP_STAT_KEYS
        )
        return {
            "actor/conditional_kl_mean": kl_sum / kl_count if kl_count else 0.0,
            "actor/kl_clip_tightened_fraction": (
                tightened / valid_count if valid_count else 0.0
            ),
            "actor/kl_clip_extra_fraction": (
                extra / valid_count if valid_count else 0.0
            ),
        }


def build_openpi_kl_controller(
    cfg: DictConfig,
    model: Any,
    *,
    score_fn: Callable[..., dict[str, Any]],
    group: dist.ProcessGroup | None,
) -> OpenPIKLController | None:
    """Build an ``OpenPIKLController`` before FSDP wraps ``model``."""
    from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL

    algorithm = cfg.get("algorithm") or {}
    kl_clip_target = algorithm.get("kl_clip_target")
    kl_stop_enabled, kl_stop_target, cache_prefix = _parse_kl_stop_cfg(algorithm)
    if kl_clip_target is None and not kl_stop_enabled:
        return None

    if not isinstance(model, Pi0RL):
        raise NotImplementedError(
            "OpenPI KL controls require Pi0RL (actor.model.openpi.task='rl'), "
            f"got {type(model).__name__}."
        )
    model.validate_transition_stats_support()

    probe = None
    if kl_stop_enabled:
        assert kl_stop_target is not None
        probe = OpenPIUpdateKLProbe(
            lambda probe_inputs: score_fn(probe_inputs, denoise_probe="score"),
            target_kl=kl_stop_target,
            group=group,
            cache_prefix=cache_prefix,
        )
        probe.configure_capture(model.select_replay_cache)

    return OpenPIKLController(kl_clip_target=kl_clip_target, probe=probe)

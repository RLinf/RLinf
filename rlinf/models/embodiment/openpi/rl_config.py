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

"""Configuration for OpenPI's stochastic RL policy."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Sequence
from typing import Any

from omegaconf import DictConfig, OmegaConf


@dataclasses.dataclass(frozen=True)
class Pi0RLConfig:
    """RL options from ``actor.model.openpi``."""

    add_value_head: bool = False
    noise_method: str = "flow_ode"
    noise_level: float = 0.0
    noise_logvar_range: tuple[float, float] = (0.08, 0.16)
    joint_logprob: bool = False
    ignore_last: bool = False
    stochastic_step_range: tuple[int, int] | None = None
    value_after_vlm: bool = False
    value_vlm_mode: str = "mean_token"
    value_head_hidden_sizes: tuple[int, ...] | None = None
    detach_critic_input: bool = False
    chunk_critic_input: bool = False
    train_expert_only: bool = False
    is_nft: bool = False
    rl_mode: str = "default"
    collect_kl_stats: bool = False
    config_name: str = ""

    def __post_init__(self) -> None:
        if self.rl_mode not in {"default", "art"}:
            raise ValueError(
                f"openpi.rl_mode must be 'default' or 'art', got {self.rl_mode!r}"
            )
        if self.rl_mode == "art" and (
            self.is_nft or self.noise_method != "flow_ode" or self.noise_level != 0
        ):
            raise ValueError(
                "OpenPi ART requires is_nft=False, noise_method='flow_ode', "
                "and noise_level=0.0"
            )

    @classmethod
    def from_model_config(cls, cfg: Any) -> Pi0RLConfig:
        """Read the model configuration used by both actor and rollout."""
        model_cfg = cfg.get("openpi")
        if model_cfg is None:
            raise ValueError("Expected openpi config mapping, got None")
        step_range = model_cfg.get("stochastic_step_range")
        if step_range is not None:
            if not isinstance(step_range, Sequence) or isinstance(
                step_range, (str, bytes)
            ):
                raise ValueError(
                    "Expected stochastic_step_range=[start, end] or null, "
                    f"got {step_range!r}"
                )
            step_range = tuple(step_range)
        sizes = model_cfg.get("value_head_hidden_sizes")
        return cls(
            add_value_head=bool(cfg.get("add_value_head", False)),
            noise_method=str(model_cfg.get("noise_method", "flow_ode")),
            noise_level=float(model_cfg.get("noise_level", 0.0)),
            noise_logvar_range=tuple(
                float(x) for x in model_cfg.get("noise_logvar_range", [0.08, 0.16])
            ),
            joint_logprob=bool(model_cfg.get("joint_logprob", False)),
            ignore_last=bool(model_cfg.get("ignore_last", False)),
            stochastic_step_range=step_range,
            value_after_vlm=bool(model_cfg.get("value_after_vlm", False)),
            value_vlm_mode=str(model_cfg.get("value_vlm_mode", "mean_token")),
            value_head_hidden_sizes=(
                None if sizes is None else tuple(int(x) for x in sizes)
            ),
            detach_critic_input=bool(model_cfg.get("detach_critic_input", False)),
            chunk_critic_input=bool(model_cfg.get("chunk_critic_input", False)),
            train_expert_only=bool(model_cfg.get("train_expert_only", False)),
            is_nft=bool(model_cfg.get("is_nft", False)),
            rl_mode=str(model_cfg.get("rl_mode", "default")),
            collect_kl_stats=bool(model_cfg.get("_collect_kl_stats", False)),
            config_name=str(model_cfg.get("config_name", "")),
        )

    def validate(self, num_steps: int) -> None:
        """Validate options before allocating the policy's modules."""
        if (
            isinstance(num_steps, bool)
            or not isinstance(num_steps, int)
            or num_steps < 1
        ):
            raise ValueError(f"Expected positive integer num_steps, got {num_steps!r}")
        if self.stochastic_step_range is None:
            return
        bounds = self.stochastic_step_range
        if (
            isinstance(bounds, (str, bytes))
            or not isinstance(bounds, Sequence)
            or len(bounds) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in bounds)
        ):
            raise ValueError(
                "Expected stochastic_step_range=[start, end] with integer bounds, "
                f"got {bounds!r}"
            )
        start, end = bounds
        if not 0 <= start < end <= num_steps:
            raise ValueError(
                "Expected 0 <= start < end <= num_steps for stochastic_step_range, "
                f"got {bounds!r} with num_steps={num_steps}"
            )
        if self.joint_logprob or self.is_nft:
            raise ValueError(
                "stochastic_step_range requires single-transition sampling "
                "with joint_logprob=false and is_nft=false"
            )
        if self.noise_method == "flow_ode":
            raise ValueError("stochastic_step_range requires a stochastic noise_method")
        if self.ignore_last and start >= min(end, num_steps - 1):
            raise ValueError(
                "Expected nonempty stochastic_step_range after ignore_last, "
                f"got {bounds!r} with num_steps={num_steps}"
            )

    def stochastic_step_bounds(self, num_steps: int) -> tuple[int, int]:
        """Return the validated half-open candidate range."""
        if self.stochastic_step_range is None:
            return 0, max(num_steps - int(self.ignore_last), 1)
        start, end = self.stochastic_step_range
        return start, min(end, num_steps - int(self.ignore_last))


_OPENPI_RL_PARITY_FIELDS = (
    "stochastic_step_range",
    "noise_method",
    "noise_level",
    "noise_logvar_range",
    "joint_logprob",
    "ignore_last",
    "is_nft",
    "train_expert_only",
)


def _openpi_task_name(openpi_cfg: Any) -> str:
    task = openpi_cfg.get("task", "sft")
    return str(task).lower() if task is not None else "sft"


def _merge_openpi_rollout_cfg(
    model_cfg: DictConfig, rollout_override: DictConfig
) -> DictConfig:
    """Merge rollout overrides onto actor.model without mutating actor.model.

    Keeping ``actor.model`` intact on a deep copy of the root config prevents
    self-referential interpolation cycles when ``rollout.model`` references
    ``${actor.model.*}`` while preserving sibling/root interpolations.
    """
    base_data = (
        OmegaConf.to_container(model_cfg, resolve=False)
        if OmegaConf.is_config(model_cfg)
        else copy.deepcopy(model_cfg)
    )
    override_data = (
        OmegaConf.to_container(rollout_override, resolve=False)
        if OmegaConf.is_config(rollout_override)
        else copy.deepcopy(rollout_override)
    )
    if OmegaConf.is_config(model_cfg) and model_cfg._get_parent() is not None:
        copied_root = copy.deepcopy(model_cfg._get_root())
        if OmegaConf.is_dict(copied_root):
            parent = copied_root
            if (
                "rollout" in copied_root
                and not OmegaConf.is_interpolation(copied_root, "rollout")
                and OmegaConf.is_dict(copied_root.get("rollout"))
            ):
                parent = copied_root.get("rollout")
            OmegaConf.set_struct(parent, False)
            key = "_validated_openpi_rollout_model"
            parent[key] = base_data
            rollout_cfg = parent[key]
            OmegaConf.set_struct(rollout_cfg, False)
            rollout_cfg.merge_with(override_data)
            return rollout_cfg
    rollout_cfg = OmegaConf.create(base_data)
    OmegaConf.set_struct(rollout_cfg, False)
    rollout_cfg.merge_with(override_data)
    return rollout_cfg


def validate_openpi_rl_cfg(
    model_cfg: DictConfig, rollout_override: DictConfig | None = None
) -> None:
    """Validate OpenPI RL options and matching training-time rollout settings."""
    from rlinf.models.embodiment.openpi import resolve_num_steps

    actor_openpi = model_cfg.get("openpi")
    if actor_openpi is None or _openpi_task_name(actor_openpi) != "rl":
        return

    raw_rollout_openpi = (
        None if rollout_override is None else rollout_override.get("openpi", None)
    )
    actor_step_range = actor_openpi.get("stochastic_step_range")
    has_rollout_openpi_override = raw_rollout_openpi is not None and bool(
        OmegaConf.to_container(raw_rollout_openpi, resolve=False)
        if OmegaConf.is_config(raw_rollout_openpi)
        else raw_rollout_openpi
    )
    has_rollout_num_steps = (
        rollout_override is not None and "num_steps" in rollout_override
    )
    if (
        actor_step_range is None
        and not has_rollout_openpi_override
        and not has_rollout_num_steps
    ):
        return

    rollout_cfg = (
        _merge_openpi_rollout_cfg(model_cfg, rollout_override)
        if rollout_override is not None
        else None
    )
    rollout_openpi = None if rollout_cfg is None else rollout_cfg.get("openpi")

    actor = Pi0RLConfig.from_model_config(model_cfg)
    num_steps = resolve_num_steps(model_cfg)
    actor.validate(num_steps)

    if rollout_cfg is None:
        return
    if rollout_openpi is None:
        raise ValueError(
            "Expected matching actor/rollout OpenPI task='rl' and num_steps, "
            "got rollout.model.openpi=None"
        )

    actor_keys = actor_openpi.get("image_keys")
    rollout_keys = rollout_openpi.get("image_keys")
    actor_norm = None if actor_keys is None else tuple(actor_keys)
    rollout_norm = None if rollout_keys is None else tuple(rollout_keys)
    if actor_norm != rollout_norm:
        raise ValueError(
            "Expected matching actor/rollout openpi.image_keys, "
            f"got {actor_norm!r} and {rollout_norm!r}"
        )

    has_step_range = (
        actor_step_range is not None
        or rollout_openpi.get("stochastic_step_range") is not None
    )
    rollout_task = _openpi_task_name(rollout_openpi)
    if not has_step_range and rollout_task != "rl":
        return

    rollout_steps = resolve_num_steps(rollout_cfg)
    if rollout_task != "rl" or rollout_steps != num_steps:
        raise ValueError(
            "Expected matching actor/rollout OpenPI task='rl' and num_steps, "
            f"got actor=({_openpi_task_name(actor_openpi)!r}, {num_steps}) "
            f"and rollout=({rollout_task!r}, {rollout_steps})"
        )

    rollout = Pi0RLConfig.from_model_config(rollout_cfg)
    rollout.validate(rollout_steps)
    for field in _OPENPI_RL_PARITY_FIELDS:
        actor_value = getattr(actor, field)
        rollout_value = getattr(rollout, field)
        if actor_value != rollout_value:
            raise ValueError(
                f"Expected matching actor/rollout openpi.{field}, "
                f"got {actor_value!r} and {rollout_value!r}"
            )

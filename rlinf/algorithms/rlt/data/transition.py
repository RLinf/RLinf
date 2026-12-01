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

from typing import Any, Literal

import torch
from omegaconf import OmegaConf

from rlinf.envs import SupportedEnvType
from rlinf.envs.layout import EnvLayout
from rlinf.models.embodiment.prefix_features import PREFIX_OBS_KEYS
from rlinf.utils.nested_dict_process import copy_dict_tensor

RLT_TRANSITION_PREFIX = "rlt_transition_"
RLT_SUBSTEP_PREFIX = "rlt_substep_"
BootstrapMaskSource = Literal["terminations", "dones"]
BOOTSTRAP_MASK_SOURCES: tuple[BootstrapMaskSource, ...] = ("terminations", "dones")


def _env_uses_policy_switch(env_cfg: Any) -> bool:
    if _is_maniskill_rlt(env_cfg):
        return True
    switch_cfg = env_cfg.get("rlt_policy_switch", None)
    if switch_cfg is not None and bool(switch_cfg.get("enable", False)):
        return True
    kb_mode = env_cfg.get("keyboard_reward_wrapper", None)
    if isinstance(kb_mode, str):
        return kb_mode in {"rlt_policy_switch", "rlt_policy_switch_reward"}
    if kb_mode is not None:
        return any(
            str(item) in {"rlt_policy_switch", "rlt_policy_switch_reward"}
            for item in kb_mode
        )
    return False


def resolve_chunk_subsample_stride(
    cfg: Any,
    *,
    chunk_len: int | None = None,
) -> int | None:
    """Return validated overlapping chunk subsampling stride, or None if disabled."""
    raw = OmegaConf.select(cfg, "algorithm.chunk_subsample_stride", default=None)
    if raw is None:
        return None
    stride = int(raw)
    if stride <= 0:
        return None
    if chunk_len is None:
        chunk_len = OmegaConf.select(cfg, "actor.model.num_action_chunks", default=None)
        if chunk_len is None:
            chunk_len = OmegaConf.select(
                cfg, "rollout.model.num_action_chunks", default=None
            )
    if chunk_len is not None:
        chunk_len = int(chunk_len)
        if stride >= chunk_len:
            return None
        if chunk_len % stride != 0:
            raise ValueError(
                "algorithm.chunk_subsample_stride must evenly divide "
                f"num_action_chunks={chunk_len}, got stride={stride}."
            )
    return stride


def use_per_step_transition_replay(cfg: Any) -> bool:
    """Return True when trajectories are unpacked into per-step replay rows.

    Enabled whenever any of the following holds:
    - ``algorithm.record_only_critical_phase`` is explicitly set to True
    - ``algorithm.rlt_transition_replay`` is explicitly set to True
    - ``algorithm.chunk_subsample_stride`` is active (overlapping subsampling)
    - Train environments enable policy switching (e.g. ``maniskill_rlt`` or
      real-world ``rlt_policy_switch``)
    """
    algo_cfg = cfg.get("algorithm", None)
    if resolve_chunk_subsample_stride(cfg) is not None:
        return True
    if algo_cfg is not None:
        if (
            "record_only_critical_phase" in algo_cfg
            and algo_cfg.get("record_only_critical_phase") is not None
        ):
            return bool(algo_cfg.get("record_only_critical_phase"))
        if (
            "rlt_transition_replay" in algo_cfg
            and algo_cfg.get("rlt_transition_replay") is not None
        ):
            return bool(algo_cfg.get("rlt_transition_replay"))
    env_cfgs = EnvLayout.env_cfgs(cfg.env.get("train", None), "env.train")
    per_step = {
        path: _env_uses_policy_switch(env_cfg) for path, env_cfg in env_cfgs.items()
    }
    if len(set(per_step.values())) > 1:
        raise ValueError(
            "Prefix transition replay requires every train env to agree on "
            f"per-step replay mode (or set algorithm.record_only_critical_phase "
            f"explicitly), got {per_step}."
        )
    return any(per_step.values())


def use_simulator_transition_replay(cfg: Any) -> bool:
    """Backwards-compatible alias for :func:`use_per_step_transition_replay`."""
    return use_per_step_transition_replay(cfg)


def resolve_bootstrap_mask_source(cfg: Any) -> BootstrapMaskSource:
    """Return which terminal flag masks TD bootstrapping ('terminations' or 'dones')."""
    raw = OmegaConf.select(cfg, "algorithm.bootstrap_mask_source", default=None)
    if raw is not None:
        source = str(raw).strip().lower()
        if source not in BOOTSTRAP_MASK_SOURCES:
            raise ValueError(
                f"algorithm.bootstrap_mask_source must be one of "
                f"{BOOTSTRAP_MASK_SOURCES}, got {raw!r}."
            )
        return source  # type: ignore[return-value]
    return "dones" if use_per_step_transition_replay(cfg) else "terminations"


def _is_maniskill_rlt(env_cfg: Any) -> bool:
    try:
        return (
            SupportedEnvType(env_cfg.get("env_type", ""))
            == SupportedEnvType.MANISKILL_RLT
        )
    except ValueError:
        return False


def use_maniskill_rlt_env(cfg: Any) -> bool:
    """Return whether every environment in the active layout is ManiSkill RLT."""
    mode = "eval" if cfg.runner.get("only_eval", False) else "train"
    env_cfgs = EnvLayout.env_cfgs(cfg.env.get(mode, None), f"env.{mode}")
    return bool(env_cfgs) and all(
        _is_maniskill_rlt(env_cfg) for env_cfg in env_cfgs.values()
    )


def extract_prefix_obs_from_forward_inputs(
    forward_inputs: dict[str, Any],
    *,
    transition: bool = False,
) -> dict[str, Any]:
    prefix = RLT_TRANSITION_PREFIX if transition else ""
    missing = [
        f"{prefix}{key}"
        for key in PREFIX_OBS_KEYS
        if f"{prefix}{key}" not in forward_inputs
    ]
    if missing:
        raise ValueError(
            f"Missing Prefix forward_inputs keys: {missing}. Ensure "
            "rollout.prefix_feature_model is configured and the rollout worker "
            "populates Prefix features."
        )
    return copy_dict_tensor(
        {key: forward_inputs[f"{prefix}{key}"] for key in PREFIX_OBS_KEYS}
    )


def apply_rlt_interventions(
    obs: dict[str, Any],
    actions: torch.Tensor | None,
    flags: torch.Tensor | None,
) -> None:
    """Replace reference actions with interventions executed by the environment."""
    if actions is None or flags is None:
        return

    ref_chunk = obs["ref_chunk"]
    batch_size = ref_chunk.shape[0]
    flags = flags.reshape(batch_size, -1, 1).to(
        device=ref_chunk.device, dtype=torch.bool
    )
    actions = actions.reshape(batch_size, flags.shape[1], -1).to(
        device=ref_chunk.device, dtype=ref_chunk.dtype
    )
    ref_actions = ref_chunk.reshape(batch_size, -1, actions.shape[-1]).clone()
    ref_actions[:, : flags.shape[1]] = torch.where(
        flags,
        actions,
        ref_actions[:, : flags.shape[1]],
    )
    obs["ref_chunk"] = ref_actions.reshape_as(ref_chunk)

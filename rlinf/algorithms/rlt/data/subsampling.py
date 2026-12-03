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

"""Overlapping action-chunk subsampling for RLT off-policy replay.

Implements Section V ("Subsampling Action Chunks") of the RLT paper
(arXiv:2604.23073v2): given executed chunks of length ``C`` and intermediate
observations at stride ``S`` (e.g., ``C=10, S=2``), emits overlapping
transitions ``<x_0, a_{0:C}, x_C>, <x_2, a_{2:C+2}, x_{C+2}>, ...`` without
crossing episode boundaries.
"""

from __future__ import annotations

import torch

from rlinf.algorithms.rlt.data.transition import (
    apply_rlt_interventions,
)
from rlinf.data.schema.embodied_types import Trajectory
from rlinf.models.embodiment.prefix_features import PREFIX_OBS_KEYS


def substep_obs_indices(chunk_len: int, stride: int) -> tuple[int, ...]:
    """Return 0-based indices into ``obs_list`` for intermediate pre-action obs.

    During ``chunk_step`` of length ``C``, ``obs_list[i]`` is the post-action
    observation after step ``i``, i.e. the pre-action observation for step
    ``i + 1``. Thus pre-action observations for stride offsets
    ``S, 2S, ..., C - S`` sit at ``obs_list[S - 1], obs_list[2S - 1], ...``.
    """
    if stride <= 0 or stride >= chunk_len or chunk_len % stride != 0:
        raise ValueError(
            f"stride={stride} must satisfy 1 <= stride < chunk_len={chunk_len} "
            f"and evenly divide chunk_len."
        )
    return tuple(offset - 1 for offset in range(stride, chunk_len, stride))


def _clone_obs_dict(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().clone().cpu().contiguous() for key, value in obs.items()
    }


def _wrap_1x1(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().clone().unsqueeze(0).unsqueeze(0).cpu().contiguous()


def _wrap_obs_1x1(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: _wrap_1x1(value) for key, value in obs.items()}


def _pad_1d_or_2d(tensor: torch.Tensor, target_len: int) -> torch.Tensor:
    if tensor.shape[0] >= target_len:
        return tensor[:target_len]
    pad_len = target_len - tensor.shape[0]
    pad = torch.zeros(
        (pad_len, *tensor.shape[1:]),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([tensor, pad], dim=0)


def expand_env_subsampled_transitions(
    *,
    curr_obs_seq: list[dict[str, torch.Tensor]],
    next_obs_seq: list[dict[str, torch.Tensor]],
    substep_obs_seq: list[dict[str, torch.Tensor]],
    actions_seq: torch.Tensor,
    rewards_seq: torch.Tensor,
    terminations_seq: torch.Tensor,
    truncations_seq: torch.Tensor,
    dones_seq: torch.Tensor,
    intervene_flags_seq: torch.Tensor | None,
    record_flags: list[bool],
    stride: int,
    chunk_len: int,
    auto_reset: bool,
    model_weights_id: str = "",
    env_name: str | None = None,
) -> tuple[list[Trajectory], int]:
    """Expand one environment's chunk sequence into stride-``S`` transitions.

    Args:
        curr_obs_seq: Length-``T`` list of chunk-start prefix obs dicts (no batch dim).
        next_obs_seq: Length-``T`` list of chunk-end prefix obs dicts (no batch dim).
        substep_obs_seq: Length-``T`` list of intermediate prefix obs dicts where
            each tensor has leading dim ``K = chunk_len // stride - 1``.
        actions_seq: ``[T, C, A]`` executed actions.
        rewards_seq: ``[T, C]`` per-step rewards.
        terminations_seq: ``[T, C]`` per-step termination flags.
        truncations_seq: ``[T, C]`` per-step truncation flags.
        dones_seq: ``[T, C]`` per-step done flags.
        intervene_flags_seq: Optional ``[T, C]`` per-step bool intervention mask.
        record_flags: Length-``T`` list of critical-phase record booleans.
        stride: Subsampling stride ``S`` dividing ``chunk_len``.
        chunk_len: Action chunk length ``C``.
        auto_reset: Whether the environment auto-resets after done.
        model_weights_id: Metadata copied onto emitted trajectories.
        env_name: Optional env name copied onto emitted trajectories.

    Returns:
        ``(transitions, completed_episodes)`` where each transition is a
        single-row ``Trajectory(max_episode_length=1)``.
    """
    num_chunks = len(curr_obs_seq)
    if num_chunks == 0:
        return [], 0
    expected_substeps = chunk_len // stride - 1
    action_dim = int(actions_seq.shape[-1])
    if intervene_flags_seq is None:
        intervene_flags_seq = torch.zeros(
            (num_chunks, chunk_len), dtype=torch.bool, device=actions_seq.device
        )

    # Split into contiguous episode segments so no window crosses a reset.
    segments: list[tuple[int, int, int | None]] = []
    seg_start = 0
    for t in range(num_chunks):
        chunk_done_steps = dones_seq[t].to(torch.bool).nonzero(as_tuple=True)[0]
        if chunk_done_steps.numel() > 0:
            terminal_offset = int(chunk_done_steps[0].item())
            segments.append(
                (seg_start, t + 1, (t - seg_start) * chunk_len + terminal_offset)
            )
            seg_start = t + 1
            if not auto_reset:
                break
    if seg_start < num_chunks and (not segments or auto_reset):
        segments.append((seg_start, num_chunks, None))

    transitions: list[Trajectory] = []
    completed_episodes = 0

    for start_chunk, end_chunk, ep_end_step in segments:
        seg_chunks = end_chunk - start_chunk
        seg_steps = seg_chunks * chunk_len

        obs_at_step: dict[int, dict[str, torch.Tensor]] = {}
        for local_t, global_t in enumerate(range(start_chunk, end_chunk)):
            base_step = local_t * chunk_len
            obs_at_step[base_step] = curr_obs_seq[global_t]
            sub_dict = substep_obs_seq[global_t]
            for sub_idx in range(expected_substeps):
                offset = (sub_idx + 1) * stride
                obs_at_step[base_step + offset] = {
                    key: sub_dict[key][sub_idx] for key in PREFIX_OBS_KEYS
                }
        obs_at_step[seg_steps] = next_obs_seq[end_chunk - 1]

        seg_actions = actions_seq[start_chunk:end_chunk].reshape(seg_steps, action_dim)
        seg_rewards = rewards_seq[start_chunk:end_chunk].reshape(seg_steps)
        seg_terms = (
            terminations_seq[start_chunk:end_chunk].reshape(seg_steps).to(torch.bool)
        )
        seg_truncs = (
            truncations_seq[start_chunk:end_chunk].reshape(seg_steps).to(torch.bool)
        )
        seg_dones = dones_seq[start_chunk:end_chunk].reshape(seg_steps).to(torch.bool)
        seg_intv = (
            intervene_flags_seq[start_chunk:end_chunk].reshape(seg_steps).to(torch.bool)
        )
        seg_crit = [
            bool(record_flags[start_chunk + s // chunk_len]) for s in range(seg_steps)
        ]

        if ep_end_step is not None:
            completed_episodes += 1
            active_steps = ep_end_step + 1
            terminal_chunk_global = start_chunk + ep_end_step // chunk_len
            terminal_next_obs = next_obs_seq[terminal_chunk_global]
        else:
            active_steps = seg_steps
            terminal_next_obs = None

        step = 0
        while step < active_steps:
            if ep_end_step is None and step + chunk_len > seg_steps:
                break
            if not seg_crit[step]:
                step += stride
                continue

            if ep_end_step is not None and step + chunk_len > active_steps:
                window_end = active_steps
                win_actions = _pad_1d_or_2d(seg_actions[step:window_end], chunk_len)
                win_rewards = _pad_1d_or_2d(seg_rewards[step:window_end], chunk_len)
                win_terms = _pad_1d_or_2d(seg_terms[step:window_end], chunk_len)
                win_truncs = _pad_1d_or_2d(seg_truncs[step:window_end], chunk_len)
                win_dones = _pad_1d_or_2d(seg_dones[step:window_end], chunk_len)
                win_intv = _pad_1d_or_2d(seg_intv[step:window_end], chunk_len)
                assert terminal_next_obs is not None
                next_obs = terminal_next_obs
            else:
                window_end = step + chunk_len
                win_actions = seg_actions[step:window_end]
                win_rewards = seg_rewards[step:window_end]
                win_terms = seg_terms[step:window_end]
                win_truncs = seg_truncs[step:window_end]
                win_dones = seg_dones[step:window_end]
                win_intv = seg_intv[step:window_end]
                if ep_end_step is not None and window_end == active_steps:
                    assert terminal_next_obs is not None
                    next_obs = terminal_next_obs
                else:
                    next_obs = obs_at_step[window_end]

            curr_obs_raw = _clone_obs_dict(obs_at_step[step])
            flat_actions = win_actions.reshape(chunk_len * action_dim)
            expanded_intv = (
                win_intv.unsqueeze(-1)
                .expand(chunk_len, action_dim)
                .reshape(chunk_len * action_dim)
            )
            if bool(win_intv.any()):
                batched_curr = {k: v.unsqueeze(0) for k, v in curr_obs_raw.items()}
                apply_rlt_interventions(
                    batched_curr,
                    flat_actions.unsqueeze(0),
                    win_intv.unsqueeze(0),
                )
                curr_obs_raw = {k: v.squeeze(0) for k, v in batched_curr.items()}

            transition = Trajectory(
                max_episode_length=1,
                model_weights_id=model_weights_id,
                env_name=env_name,
                actions=_wrap_1x1(flat_actions),
                intervene_flags=_wrap_1x1(expanded_intv),
                rewards=_wrap_1x1(win_rewards),
                terminations=_wrap_1x1(win_terms),
                truncations=_wrap_1x1(win_truncs),
                dones=_wrap_1x1(win_dones),
                forward_inputs={
                    "record_transition": torch.ones((1, 1, 1), dtype=torch.bool),
                },
                curr_obs=_wrap_obs_1x1(curr_obs_raw),
                next_obs=_wrap_obs_1x1(_clone_obs_dict(next_obs)),
            )
            transitions.append(transition)
            step += stride

    return transitions, completed_episodes

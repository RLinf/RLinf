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

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from rlinf.algorithms.registry import register_advantage
from rlinf.algorithms.utils import kl_penalty, safe_normalize
from rlinf.utils.utils import masked_mean

if TYPE_CHECKING:
    from rlinf.data.schema.actor_batch import TokenRows


def _compute_gae_token_rows(
    rewards: torch.Tensor,
    values: Optional[TokenRows],
    loss_mask: TokenRows,
    idx_to_traj: Optional[list[int]] = None,
    prompt_lengths: Optional[torch.Tensor] = None,
    group_size: int = 1,
    gamma: float = 1.0,
    gae_lambda: float = 1.0,
    normalize_advantages: bool = True,
    normalize_returns: bool = False,
) -> tuple[TokenRows, TokenRows]:
    """Compute GAE across complete single-turn or multi-turn ``TokenRows`` episodes."""
    if not loss_mask:
        return [], []
    loss_mask = [mask.bool() for mask in loss_mask]
    if idx_to_traj is None:
        idx_to_traj = list(range(len(loss_mask)))
    device = loss_mask[0].device
    if prompt_lengths is None:
        prompt_lengths = torch.zeros(len(loss_mask), dtype=torch.long, device=device)

    times, trajectories, lengths, last_turns = _episode_action_indices(
        loss_mask, idx_to_traj, prompt_lengths
    )
    if group_size <= 0 or len(lengths) % group_size != 0:
        raise ValueError(
            f"Agent GAE requires the trajectory count ({len(lengths)}) to be "
            f"divisible by a positive group_size ({group_size})."
        )

    rewards_flat = rewards.reshape(-1).to(device=device, dtype=torch.float32)
    if rewards_flat.numel() != len(loss_mask):
        raise ValueError(
            f"Rewards size mismatch: {rewards_flat.numel()} != {len(loss_mask)}"
        )
    max_len = int(lengths.max())
    num_trajs = len(lengths)
    episode_mask = torch.arange(max_len, device=device)[:, None] < lengths
    episode_rewards = torch.zeros(
        (max_len, num_trajs), dtype=torch.float32, device=device
    )
    episode_rewards[lengths - 1, torch.arange(num_trajs, device=device)] = rewards_flat[
        last_turns
    ]
    dones = torch.zeros((max_len + 1, num_trajs), dtype=torch.bool, device=device)
    dones[lengths, torch.arange(num_trajs, device=device)] = True

    if values is not None:
        episode_values = values[0].new_zeros((max_len, num_trajs), dtype=torch.float32)
        episode_values[times, trajectories] = torch.cat(
            [row[mask] for row, mask in zip(values, loss_mask)]
        ).float()
        values_with_bootstrap: Optional[torch.Tensor] = torch.nn.functional.pad(
            episode_values, (0, 0, 0, 1)
        )
    else:
        values_with_bootstrap = None

    advantages, returns = compute_gae_advantages_and_returns(
        rewards=episode_rewards,
        values=values_with_bootstrap,
        dones=dones,
        gamma=gamma,
        gae_lambda=gae_lambda,
        normalize_advantages=False,
    )
    if normalize_advantages:
        valid = advantages[episode_mask].double()
        mean, variance = valid.mean(), valid.var(unbiased=False)
        advantages = (advantages - mean.float()) / variance.sqrt().clamp_min(
            1e-8
        ).float()
    if normalize_returns:
        valid_returns = returns[episode_mask].double()
        ret_mean, ret_var = valid_returns.mean(), valid_returns.var(unbiased=False)
        returns = (returns - ret_mean.float()) / ret_var.sqrt().clamp_min(1e-8).float()

    template_rows = values if values is not None else loss_mask
    turn_advantages = [
        torch.zeros(row.shape, dtype=torch.float32, device=row.device)
        for row in template_rows
    ]
    turn_returns = [torch.zeros_like(row) for row in turn_advantages]
    offset = 0
    for adv, ret, mask in zip(turn_advantages, turn_returns, loss_mask):
        end = offset + int(mask.sum())
        adv[mask] = advantages[times[offset:end], trajectories[offset:end]]
        ret[mask] = returns[times[offset:end], trajectories[offset:end]]
        offset = end
    return turn_advantages, turn_returns


def _gae_dense_parallel(
    deltas: torch.Tensor,
    not_dones: torch.Tensor,
    decay: float,
) -> torch.Tensor:
    """Solve ``gae[t] = deltas[t] + decay * not_dones[t] * gae[t + 1]`` in O(log T) steps."""
    seq_len = deltas.shape[0]
    if seq_len <= 1 or decay == 0.0:
        return deltas
    rev_deltas = deltas.flip(0)
    decay_val = deltas.new_tensor(decay) if deltas.dtype == torch.float64 else decay
    rev_a = not_dones.flip(0).to(dtype=deltas.dtype) * decay_val
    if deltas.requires_grad:
        stride = 1
        while stride < seq_len:
            rev_deltas = torch.cat(
                (
                    rev_deltas[:stride],
                    rev_deltas[stride:] + rev_a[stride:] * rev_deltas[:-stride],
                ),
                dim=0,
            )
            if stride * 2 < seq_len:
                rev_a = torch.cat(
                    (rev_a[:stride], rev_a[stride:] * rev_a[:-stride]),
                    dim=0,
                )
            stride <<= 1
        return rev_deltas.flip(0)

    y_cur = rev_deltas
    y_buf = torch.empty_like(rev_deltas)
    a_cur = rev_a
    a_buf = torch.empty_like(rev_a)
    stride = 1
    while stride < seq_len:
        torch.addcmul(
            y_cur[stride:], a_cur[stride:], y_cur[:-stride], out=y_buf[stride:]
        )
        y_buf[:stride].copy_(y_cur[:stride])
        y_cur, y_buf = y_buf, y_cur
        if stride * 2 < seq_len:
            torch.mul(a_cur[stride:], a_cur[:-stride], out=a_buf[stride:])
            a_buf[:stride].copy_(a_cur[:stride])
            a_cur, a_buf = a_buf, a_cur
        stride <<= 1
    return y_cur.flip(0)


def _gae_masked_loop(
    rewards: torch.Tensor,
    values: Optional[torch.Tensor],
    not_dones: torch.Tensor,
    valid_action_mask: torch.Tensor,
    gamma: float,
    decay: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked GAE using precomputed ``not_dones`` and reusable scratch buffers."""
    seq_len = rewards.shape[0]
    critic_free = values is None
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])
    zero = torch.zeros_like(gae)
    new_gae_buf = torch.empty_like(gae)
    gamma_val = rewards.new_tensor(gamma) if rewards.dtype == torch.float64 else gamma
    decay_val = rewards.new_tensor(decay) if rewards.dtype == torch.float64 else decay
    if critic_free:
        for step in range(seq_len - 1, -1, -1):
            nd = not_dones[step]
            step_valid = valid_action_mask[step]
            torch.addcmul(rewards[step], gae, nd, value=decay_val, out=new_gae_buf)
            gae = torch.where(step_valid, new_gae_buf, gae)
            torch.where(step_valid, new_gae_buf, zero, out=advantages[step])
        return advantages, advantages

    next_value = values[seq_len].clone()
    delta_buf = torch.empty_like(gae)
    for step in range(seq_len - 1, -1, -1):
        nd = not_dones[step]
        step_valid = valid_action_mask[step]
        torch.addcmul(rewards[step], next_value, nd, value=gamma_val, out=delta_buf)
        delta_buf.sub_(values[step])
        torch.addcmul(delta_buf, gae, nd, value=decay_val, out=new_gae_buf)
        gae = torch.where(step_valid, new_gae_buf, gae)
        next_value = torch.where(step_valid, values[step], next_value)
        torch.where(step_valid, new_gae_buf, zero, out=advantages[step])

    returns = torch.where(
        valid_action_mask, advantages + values[:-1], torch.zeros_like(advantages)
    )
    return advantages, returns


def _gae_masked_parallel(
    rewards: torch.Tensor,
    values: Optional[torch.Tensor],
    not_dones: torch.Tensor,
    valid_action_mask: torch.Tensor,
    gamma: float,
    decay: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked GAE via O(log T) pointer jumping across valid action positions."""
    seq_len = rewards.shape[0]
    critic_free = values is None
    rev_mask = valid_action_mask.flip(0)
    pos = torch.arange(seq_len, device=rewards.device, dtype=torch.long).unsqueeze(1)
    # u[r] is the nearest reversed index <= r with valid_action_mask True, or -1.
    u = torch.cummax(torch.where(rev_mask, pos, -1), dim=0).values
    prev_u = torch.cat(
        (
            torch.full((1, u.shape[1]), -1, device=rewards.device, dtype=torch.long),
            u[:-1],
        ),
        dim=0,
    )
    has_prev = prev_u >= 0
    safe_prev = prev_u.clamp_min(0)

    rev_not_dones = not_dones.flip(0)
    gamma_val = rewards.new_tensor(gamma) if rewards.dtype == torch.float64 else gamma
    decay_val = rewards.new_tensor(decay) if rewards.dtype == torch.float64 else decay

    if critic_free:
        y_cur = rewards.flip(0)
    else:
        rev_values = values[:-1].flip(0)
        next_val = torch.where(
            has_prev, rev_values.gather(0, safe_prev), values[seq_len : seq_len + 1]
        )
        y_cur = (
            rewards.flip(0)
            .addcmul(next_val, rev_not_dones, value=gamma_val)
            .sub_(rev_values)
        )

    a_cur = torch.where(
        has_prev,
        rev_not_dones.to(dtype=rewards.dtype) * decay_val,
        torch.zeros_like(y_cur),
    )
    p_idx = safe_prev
    hp = has_prev
    steps = (seq_len - 1).bit_length() if seq_len > 1 else 0
    for step_idx in range(steps):
        y_cur = y_cur.addcmul(a_cur, y_cur.gather(0, p_idx))
        if step_idx < steps - 1:
            hp = hp & hp.gather(0, p_idx)
            a_cur.mul_(a_cur.gather(0, p_idx))
            p_idx = p_idx.gather(0, p_idx)

    gae = y_cur.flip(0)
    if critic_free:
        returns = torch.where(valid_action_mask, gae, torch.zeros_like(gae))
        return returns, returns
    returns = torch.where(valid_action_mask, gae + values[:-1], torch.zeros_like(gae))
    advantages = torch.where(valid_action_mask, gae, torch.zeros_like(gae))
    return advantages, returns


@register_advantage("gae", dynamic=True, supports_dense=True, requires_critic=True)
def compute_gae_advantages_and_returns(
    rewards: torch.Tensor,
    gamma: float = 1.0,
    gae_lambda: float = 1.0,
    values: Optional[torch.Tensor | TokenRows] = None,
    normalize_advantages: bool = True,
    normalize_returns: bool = False,
    loss_mask: Optional[torch.Tensor | TokenRows] = None,
    dones: Optional[torch.Tensor] = None,
    valid_action_mask: Optional[torch.Tensor] = None,
    **kwargs,
) -> tuple[torch.Tensor | TokenRows, torch.Tensor | TokenRows]:
    """
    Calculate advantages and returns for Proximal Policy Optimization (PPO).
    Supports both dense ``[seq_len, bsz]`` tensors (embodied and transitional
    dense reasoning) and real-length ``TokenRows`` (unified single-turn and
    multi-turn actors). When ``valid_action_mask`` is provided in dense mode,
    padded action slots inside shortened chunks are zeroed out while
    non-terminal shortened chunks continue bootstrapping and propagating GAE
    across the padding until an explicit ``dones`` boundary.

    Args:
        rewards: Rewards per timestep ``[seq_len, bsz]`` for dense mode, or
            per-sequence rewards ``[num_turns]`` for ``TokenRows`` mode.
        values: Value function estimates ``[seq_len + 1, bsz]`` for dense mode,
            or ``TokenRows`` aligned with ``loss_mask`` for ragged mode.
        dones: Done flags (1 if episode ended, else 0) for dense mode.
        valid_action_mask: Optional executed-action mask of shape
            ``[seq_len, bsz]`` for dense mode; ``False`` marks unexecuted
            padding slots.
        gamma: Discount factor. Defaults to 1.0.
        gae_lambda: GAE smoothing factor. Defaults to 1.0.
        normalize_advantages: Whether to normalize advantages. Defaults to True.
        normalize_returns: Whether to normalize returns. Defaults to False.
        loss_mask: Action mask tensor or ``TokenRows``.

    Returns:
        Tuple of ``(advantages, returns)``.
    """
    if isinstance(loss_mask, list):
        return _compute_gae_token_rows(
            rewards=rewards,
            values=values,
            loss_mask=loss_mask,
            idx_to_traj=kwargs.get("idx_to_traj"),
            prompt_lengths=kwargs.get("prompt_lengths"),
            group_size=kwargs.get("group_size", 1),
            gamma=gamma,
            gae_lambda=gae_lambda,
            normalize_advantages=normalize_advantages,
            normalize_returns=normalize_returns,
        )

    T = rewards.shape[0]
    critic_free = values is None
    if critic_free:
        gae_lambda = 1
        gamma = 1
    decay = gamma * gae_lambda

    if valid_action_mask is not None:
        valid_action_mask = valid_action_mask.to(
            device=rewards.device, dtype=torch.bool
        )

    if T == 0:
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)
    else:
        not_dones = ~dones[1:]
        if valid_action_mask is not None:
            if T > 32 and (rewards.numel() // T) <= 128:
                advantages, returns = _gae_masked_parallel(
                    rewards,
                    values,
                    not_dones,
                    valid_action_mask,
                    gamma,
                    decay,
                )
            else:
                advantages, returns = _gae_masked_loop(
                    rewards,
                    values,
                    not_dones,
                    valid_action_mask,
                    gamma,
                    decay,
                )
        elif critic_free:
            advantages = _gae_dense_parallel(rewards, not_dones, 1.0)
            returns = advantages
        else:
            gamma_val = (
                rewards.new_tensor(gamma) if rewards.dtype == torch.float64 else gamma
            )
            deltas = rewards.addcmul(values[1:], not_dones, value=gamma_val)
            deltas.sub_(values[:-1])
            advantages = _gae_dense_parallel(deltas, not_dones, decay)
            returns = advantages + values[:-1]

    norm_mask = loss_mask
    if valid_action_mask is not None:
        norm_mask = (
            valid_action_mask
            if norm_mask is None
            else norm_mask.to(device=rewards.device, dtype=torch.bool)
            & valid_action_mask
        )

    if normalize_advantages:
        advantages = safe_normalize(advantages, loss_mask=norm_mask)
    if normalize_returns:
        returns = safe_normalize(returns, loss_mask=norm_mask)
    if valid_action_mask is not None:
        if normalize_advantages:
            advantages = torch.where(
                valid_action_mask, advantages, torch.zeros_like(advantages)
            )
        if normalize_returns:
            returns = torch.where(valid_action_mask, returns, torch.zeros_like(returns))

    return advantages, returns


def _episode_action_indices(
    loss_mask: TokenRows, idx_to_traj: list[int], prompt_lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map each generated token to its time and trajectory in a complete batch."""
    if len(idx_to_traj) != len(loss_mask) or not idx_to_traj:
        raise ValueError("Agent GAE requires one trajectory index per generated turn.")
    if min(idx_to_traj) < 0:
        raise ValueError("Agent GAE requires nonnegative trajectory indices.")
    if prompt_lengths.shape != (len(idx_to_traj),):
        raise ValueError("Agent GAE requires one prompt length per generated turn.")
    prompts = prompt_lengths.tolist()
    num_trajectories = max(idx_to_traj) + 1
    lengths = [0] * num_trajectories
    last_turns = [-1] * num_trajectories
    offsets = [0] * len(idx_to_traj)
    for turn in sorted(range(len(idx_to_traj)), key=lambda i: prompts[i]):
        trajectory = idx_to_traj[turn]
        length = int(loss_mask[turn].sum())
        if length == 0:
            raise ValueError("Agent GAE requires nonempty generated turns.")
        previous = last_turns[trajectory]
        if previous >= 0 and prompts[previous] == prompts[turn]:
            raise ValueError(
                "Agent GAE requires distinct prompt lengths within an episode."
            )
        offsets[turn] = lengths[trajectory]
        lengths[trajectory] += length
        last_turns[trajectory] = turn
    if any(length == 0 for length in lengths):
        raise ValueError(
            "Agent GAE requires contiguous trajectory indices starting at zero."
        )

    device = loss_mask[0].device
    times = torch.cat(
        [
            torch.arange(int(mask.sum()), device=device) + offset
            for mask, offset in zip(loss_mask, offsets)
        ]
    )
    trajectories = torch.cat(
        [
            torch.full((int(mask.sum()),), trajectory, device=device, dtype=torch.long)
            for mask, trajectory in zip(loss_mask, idx_to_traj)
        ]
    )
    return (
        times,
        trajectories,
        torch.tensor(lengths, device=device),
        torch.tensor(last_turns, device=device),
    )


@register_advantage("gae_dynamic", dynamic=True, requires_critic=True)
def compute_gae_dynamic_advantages_and_returns(
    rewards: torch.Tensor,
    values: TokenRows,
    loss_mask: TokenRows,
    idx_to_traj: list[int],
    prompt_lengths: torch.Tensor,
    group_size: int = 1,
    gamma: float = 1.0,
    gae_lambda: float = 1.0,
    normalize_advantages: bool = True,
    **kwargs,
) -> tuple[TokenRows, TokenRows]:
    """Compute GAE across complete multi-turn episodes.

    Args:
        rewards: Episode rewards repeated on each turn, shaped [num_turns].
        values: Fixed old action values, as real-length token rows.
        loss_mask: Generated action positions, with the same shape as values.
        idx_to_traj: Trajectory owning each turn; rows may arrive out of order.
        prompt_lengths: Growing conversation lengths used to order each episode.
        group_size: Number of complete trajectories per prompt.
        gamma: Discount per generated action.
        gae_lambda: GAE decay per generated action.
        normalize_advantages: Normalize over all actions in the rollout batch.

    Returns:
        Advantages and returns in the original turn layout, zero outside actions.
        The final turn's reward is applied once; completed episodes bootstrap zero.
    """
    return _compute_gae_token_rows(
        rewards=rewards,
        values=values,
        loss_mask=loss_mask,
        idx_to_traj=idx_to_traj,
        prompt_lengths=prompt_lengths,
        group_size=group_size,
        gamma=gamma,
        gae_lambda=gae_lambda,
        normalize_advantages=normalize_advantages,
        normalize_returns=kwargs.get("normalize_returns", False),
    )


@register_advantage(
    "grpo", dynamic=True, supports_dense=True, requires_group_baseline=True
)
def compute_grpo_advantages(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor | TokenRows,
    group_size: int,
    **kwargs,
):
    """
    Compute GRPO advantages for dense tensors or real-length ``TokenRows``.

    Args:
        rewards: Reward or score values.
        loss_mask: Dense loss mask tensor or ``TokenRows``.
        group_size: Group size for advantage computation.
        **kwargs: Optional ``TokenRows`` metadata including ``idx_to_traj`` and
            ``advantage_mode`` (defaults to ``"turn"`` to match ``grpo_dynamic``).
            In ``"turn"`` mode, all turn rewards within each question group are
            normalized together (turns from longer trajectories contribute more
            samples to the group mean/std); in ``"trajectory"`` mode, turn
            rewards are first aggregated per trajectory so each trajectory has
            equal weight before broadcasting back to its turns. Both modes are
            mathematically identical for single-turn batches.

    Returns:
        Tuple of ``(advantages, None)``.
    """
    if isinstance(loss_mask, list):
        if not loss_mask:
            return [], None
        idx_to_traj = kwargs.get("idx_to_traj")
        if idx_to_traj is None:
            idx_to_traj = list(range(len(loss_mask)))
        advantage_mode = kwargs.get("advantage_mode", "turn")
        turn_advantages = compute_grpo_turn_advantages(
            rewards, group_size, idx_to_traj, advantage_mode
        )
        return [
            mask.to(rewards.dtype) * value
            for mask, value in zip(loss_mask, turn_advantages)
        ], None

    grouped_rewards = rewards.view(-1, group_size)

    grouped_reward_mean = grouped_rewards.mean(dim=-1, keepdim=True).expand_as(
        grouped_rewards
    )
    grouped_reward_std = grouped_rewards.std(dim=-1, keepdim=True).expand_as(
        grouped_rewards
    )

    advantages = grouped_rewards - grouped_reward_mean
    advantages = advantages / (grouped_reward_std + 1e-6)

    advantages = (torch.zeros_like(loss_mask) + advantages.view(1, -1)) * loss_mask

    return advantages, None


@register_advantage("grpo_video")
def compute_grpo_video_advantages(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor,
    group_size: int,
    **kwargs,
):
    """
    Compute fine-grained GRPO advantages for video frame/chunk rewards.

    After embodied preprocessing, action-level video rewards have shape
    [num_steps, batch_size], where num_steps is usually the number of decoded
    frame chunks and batch_size is ordered as [num_prompts * group_size]. This
    function reshapes rewards to [num_steps, num_prompts, group_size] and returns
    advantages with the same [num_steps, batch_size] shape, so each frame/chunk
    can receive its own credit signal.

    advantage_mode="frame":
        Normalize each frame/chunk independently over the group_size samples.
        Frame 0 only competes with frame 0 from other samples of the same prompt;
        frame 1 only competes with frame 1, and so on.

    advantage_mode="video":
        Normalize all frame/chunk rewards within the same prompt group together
        over dimensions [num_steps, group_size]. This keeps frame-level
        advantages but uses one video-level mean/std per prompt group.
    """
    num_steps, batch_size = rewards.shape
    grouped_rewards = rewards.reshape(num_steps, -1, group_size)
    advantage_mode = kwargs.get("advantage_mode")
    if advantage_mode == "frame":
        grouped_reward_mean = grouped_rewards.mean(dim=-1, keepdim=True)
        grouped_reward_std = grouped_rewards.std(dim=-1, keepdim=True)
    elif advantage_mode == "video":
        grouped_reward_mean = grouped_rewards.mean(dim=(0, 2), keepdim=True)
        grouped_reward_std = grouped_rewards.std(dim=(0, 2), keepdim=True)
    else:
        raise ValueError(f"Unsupported grpo_video advantage_mode: {advantage_mode}")
    advantages = (grouped_rewards - grouped_reward_mean) / (grouped_reward_std + 1e-6)
    advantages = advantages.reshape(num_steps, batch_size)
    return advantages * loss_mask, None


def compute_grpo_turn_advantages(
    rewards: torch.Tensor,
    group_size: int,
    idx_to_traj: list[int],
    advantage_mode: str = "turn",
) -> torch.Tensor:
    """Normalize turn rewards within complete question groups."""
    num_sequence = len(idx_to_traj)

    rewards_flat = rewards.reshape(-1)

    assert rewards_flat.numel() == num_sequence, (
        f"Rewards size mismatch: {rewards_flat.numel()} != {num_sequence}"
    )

    num_trajectories = max(idx_to_traj) + 1
    num_questions = num_trajectories // group_size
    assert num_trajectories % group_size == 0, (
        f"num_trajectories {num_trajectories} not divisible by group_size {group_size}"
    )

    turn_advantages = torch.zeros(
        num_sequence, dtype=rewards.dtype, device=rewards.device
    )

    if advantage_mode == "trajectory":
        # Aggregate turn rewards into per-trajectory rewards first.
        trajectory_rewards = torch.zeros(
            num_trajectories, dtype=rewards.dtype, device=rewards.device
        )
        trajectory_counts = torch.zeros(
            num_trajectories, dtype=torch.long, device=rewards.device
        )

        for turn_idx, traj_idx in enumerate(idx_to_traj):
            trajectory_rewards[traj_idx] += rewards_flat[turn_idx]
            trajectory_counts[traj_idx] += 1

        # Step 1: Average rewards per trajectory.
        trajectory_rewards = trajectory_rewards / trajectory_counts.clamp(min=1).float()

        # Step 2: reshape to [num_questions, group_size] for per-question GRPO.
        trajectory_rewards_grouped = trajectory_rewards.view(num_questions, group_size)

        # Step 3: compute per-question mean and std.
        per_question_mean = trajectory_rewards_grouped.mean(
            dim=-1, keepdim=True
        )  # [num_questions, 1]
        per_question_std = trajectory_rewards_grouped.std(
            dim=-1, keepdim=True
        )  # [num_questions, 1]

        # Step 4: normalize within each question group.
        normalized_trajectory_rewards = (
            trajectory_rewards_grouped - per_question_mean
        ) / (per_question_std + 1e-6)  # [num_questions, group_size]

        # Step 5: flatten back to [num_trajectories].
        normalized_trajectory_rewards = normalized_trajectory_rewards.view(-1)

        # Step 6: broadcast trajectory advantages to all turns in that trajectory.
        for turn_idx, traj_idx in enumerate(idx_to_traj):
            turn_advantages[turn_idx] = normalized_trajectory_rewards[traj_idx]

    elif advantage_mode == "turn":
        # Step 1: map each turn to its owning question.
        turn_to_question = torch.tensor(
            [idx_to_traj[i] // group_size for i in range(num_sequence)],
            dtype=torch.long,
            device=rewards.device,
        )

        # Step 2: normalize turn rewards within each question group.
        for question_idx in range(num_questions):
            question_mask = turn_to_question == question_idx
            question_turn_rewards = rewards_flat[question_mask]

            # Step 3: compute mean and std for all turns in this question.
            question_mean = question_turn_rewards.mean()
            question_std = question_turn_rewards.std()

            # Step 4: normalize turn rewards within the question.
            normalized_question_rewards = (question_turn_rewards - question_mean) / (
                question_std + 1e-6
            )

            # Step 5: write normalized turn-level advantages back.
            turn_advantages[question_mask] = normalized_question_rewards

    else:
        raise ValueError(
            f"Invalid advantage_mode: {advantage_mode}. Must be 'trajectory' or 'turn'"
        )

    return turn_advantages


@register_advantage("grpo_dynamic", dynamic=True, requires_group_baseline=True)
def compute_grpo_dynamic_advantages(
    rewards: torch.Tensor,
    loss_mask: TokenRows,
    group_size: int,
    idx_to_traj: list[int],
    advantage_mode: str = "turn",  # "trajectory" or "turn"
    **kwargs,
) -> tuple[TokenRows, None]:
    """
    Compute GRPO advantages for multi-turn multi-agent scenarios.

    IMPORTANT: This function computes advantages PER QUESTION, not globally.
    - idx_to_traj maps turn_idx -> global_traj_idx (e.g., [0,0,1,1,2,2,3,3,4,4,...,15,15])
    - Trajectories 0-3 belong to question 0, 4-7 to question 1, etc.
    - We must compute GRPO separately for each question's group_size trajectories

    Two advantage computation modes:
    1. "trajectory": Trajectory-level GRPO (Method 1)
       - Compute mean/std over group_size trajectory rewards per question
       - Broadcast same advantage to all turns in a trajectory
       - Example: Q0 has 4 trajs with 1,2,3,4 turns. Compute GRPO over 4 traj rewards,
                  then assign traj0_adv to its 1 turn, traj1_adv to its 2 turns, etc.

    2. "turn": Turn-level GRPO (Method 2)
       - Compute mean/std over all turns within each question
       - Example: Q0 has 4 trajs with 1,2,3,4 turns = 10 turns total.
                  Compute GRPO over these 10 turn rewards (currently all same within traj).
       - Future-proof: works when turns have different rewards within same trajectory

    Args:
        rewards: Shape [num_sequence] or [num_sequence, 1] (num_sequence = total turns)
        loss_mask: Real-length token rows, one per sequence
        group_size: Number of trajectories per question (e.g., 4)
        idx_to_traj: List mapping turn_idx -> global_traj_idx
        advantage_mode: "trajectory" or "turn"

    Returns:
        advantages: TokenRows in the input row order, masked at absolute token positions
    """
    turn_advantages = compute_grpo_turn_advantages(
        rewards, group_size, idx_to_traj, advantage_mode
    )

    return [
        mask.to(rewards.dtype) * value
        for mask, value in zip(loss_mask, turn_advantages)
    ], None


def _compute_reinpp_token_rows(
    rewards: torch.Tensor,
    loss_mask: TokenRows,
    group_size: int,
    use_reinpp_baseline: bool = False,
    kl_beta: float = 0.0,
    logprob: Optional[TokenRows] = None,
    ref_logprob: Optional[TokenRows] = None,
    kl_penalty_type: str = "",
    idx_to_traj: Optional[list[int]] = None,
    prompt_lengths: Optional[torch.Tensor] = None,
    normalize_advantages: bool = True,
) -> tuple[TokenRows, None]:
    """Compute REINFORCE++ advantages on real-length ``TokenRows``."""
    if not loss_mask:
        return [], None
    bool_masks = [mask.bool() for mask in loss_mask]
    rewards_flat = rewards.reshape(-1).float()
    num_sequence = len(bool_masks)
    if rewards_flat.numel() != num_sequence:
        raise ValueError(
            f"Rewards size mismatch: {rewards_flat.numel()} != {num_sequence}"
        )

    if idx_to_traj is None:
        canonical_traj = list(range(num_sequence))
    else:
        if len(idx_to_traj) != num_sequence:
            raise ValueError(
                f"idx_to_traj length mismatch: {len(idx_to_traj)} != {num_sequence}"
            )
        for traj_id in idx_to_traj:
            if traj_id < 0:
                raise ValueError(
                    f"REINFORCE++ requires nonnegative trajectory indices, got {traj_id}."
                )
        traj_slot_map = {
            traj_id: slot for slot, traj_id in enumerate(sorted(set(idx_to_traj)))
        }
        canonical_traj = [traj_slot_map[traj_id] for traj_id in idx_to_traj]
    num_trajectories = max(canonical_traj) + 1

    if use_reinpp_baseline:
        if group_size <= 0 or num_trajectories % group_size != 0:
            raise ValueError(
                f"REINFORCE++ baseline requires num_trajectories ({num_trajectories}) "
                f"to be divisible by positive group_size ({group_size})."
            )
        traj_rewards = torch.zeros(
            num_trajectories, dtype=rewards_flat.dtype, device=rewards_flat.device
        )
        traj_counts = torch.zeros(
            num_trajectories, dtype=torch.long, device=rewards_flat.device
        )
        for turn_idx, traj_idx in enumerate(canonical_traj):
            traj_rewards[traj_idx] += rewards_flat[turn_idx]
            traj_counts[traj_idx] += 1
        traj_rewards = traj_rewards / traj_counts.clamp(min=1).float()
        grouped = traj_rewards.view(-1, group_size)
        group_means = grouped.mean(dim=1, keepdim=True).expand_as(grouped).reshape(-1)
        rewards_flat = torch.stack(
            [
                rewards_flat[i] - group_means[traj_idx]
                for i, traj_idx in enumerate(canonical_traj)
            ]
        )

    has_multi_turn = num_trajectories < num_sequence
    if kl_beta > 0 and has_multi_turn:
        if logprob is None or ref_logprob is None:
            raise ValueError(
                "REINFORCE++ with kl_beta > 0 requires logprob and ref_logprob."
            )
        if prompt_lengths is None:
            raise ValueError(
                "Multi-turn REINFORCE++ with kl_beta > 0 requires prompt_lengths."
            )
        device = bool_masks[0].device
        times, trajectories, lengths, last_turns = _episode_action_indices(
            bool_masks, canonical_traj, prompt_lengths
        )
        max_len = int(lengths.max())
        episode_rewards = torch.zeros(
            (max_len, num_trajectories), dtype=torch.float32, device=device
        )
        turn_klds = [
            kl_penalty(
                lp.float().to(device=device),
                rlp.float().to(device=device),
                kl_penalty=kl_penalty_type,
            )[mask.to(device=device)]
            for lp, rlp, mask in zip(logprob, ref_logprob, bool_masks)
        ]
        episode_rewards[times, trajectories] = -kl_beta * torch.cat(turn_klds)
        episode_rewards[lengths - 1, torch.arange(num_trajectories, device=device)] += (
            rewards_flat.to(device=device)[last_turns]
        )
        episode_returns = torch.cumsum(episode_rewards.flip(dims=[0]), dim=0).flip(
            dims=[0]
        )
        ret_rows: TokenRows = [
            torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)
            for mask in bool_masks
        ]
        offset = 0
        for ret_row, mask in zip(ret_rows, bool_masks):
            end = offset + int(mask.sum())
            ret_row[mask] = episode_returns[
                times[offset:end], trajectories[offset:end]
            ].to(device=mask.device)
            offset = end
    else:
        ret_rows = []
        for i, bool_mask in enumerate(bool_masks):
            r_row = torch.zeros(
                bool_mask.numel(), dtype=torch.float32, device=bool_mask.device
            )
            valid_positions = bool_mask.nonzero(as_tuple=False).flatten()
            if valid_positions.numel() > 0:
                r_row[valid_positions[-1]] = rewards_flat[i].to(device=bool_mask.device)
                if kl_beta > 0:
                    if logprob is None or ref_logprob is None:
                        raise ValueError(
                            "REINFORCE++ with kl_beta > 0 requires logprob and ref_logprob."
                        )
                    kld = kl_penalty(
                        logprob[i].float().to(device=bool_mask.device),
                        ref_logprob[i].float().to(device=bool_mask.device),
                        kl_penalty=kl_penalty_type,
                    )
                    r_row = r_row - kl_beta * kld * bool_mask.float()
                ret_row = torch.cumsum(r_row.flip(dims=[0]), dim=0).flip(dims=[0])
            else:
                ret_row = r_row
            ret_rows.append(ret_row)

    if not normalize_advantages:
        return [
            torch.where(mask, ret_row, torch.zeros_like(ret_row))
            for ret_row, mask in zip(ret_rows, bool_masks)
        ], None

    valid_chunks = [ret_row[mask] for ret_row, mask in zip(ret_rows, bool_masks)]
    valid_all = (
        torch.cat(valid_chunks)
        if valid_chunks
        else torch.empty(0, dtype=torch.float32, device=bool_masks[0].device)
    )
    if valid_all.numel() == 0:
        return [torch.zeros_like(ret_row) for ret_row in ret_rows], None

    mean = valid_all.mean()
    var = (valid_all - mean).pow(2).mean()
    rstd = var.clamp(min=1e-8).rsqrt()
    adv_rows = [
        torch.where(
            mask,
            (ret_row - mean) * rstd,
            torch.zeros_like(ret_row),
        )
        for ret_row, mask in zip(ret_rows, bool_masks)
    ]
    return adv_rows, None


@register_advantage("reinpp", dynamic=True, supports_dense=True)
def compute_reinpp_advantages(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor | TokenRows,
    group_size: int = 1,
    use_reinpp_baseline: bool = False,
    kl_beta: float = 0.0,
    logprob=None,
    ref_logprob=None,
    kl_penalty_type: str = "",
    normalize_advantages: bool = True,
    **kwargs,
):
    """
    Compute advantages for reinforce++ and reinforce++ baseline.

    Supports both dense ``[seq_len, bsz]`` tensors and real-length ``TokenRows``.

    Args:
        rewards: The reward or score values.
        loss_mask: Dense loss mask tensor or ``TokenRows``.
        group_size: The group size for advantage computation.
        use_reinpp_baseline: Whether to use reinforce++ baseline.
        kl_beta: KL penalty coefficient.
        logprob: Log probability of current policy.
        ref_logprob: Log probability of reference policy.
        kl_penalty_type: Type of KL penalty.
        normalize_advantages: Whether to apply local z-score normalization in
            ``TokenRows`` mode. Set to ``False`` when normalizing globally across
            DP ranks afterwards.

    Returns:
        Tuple of ``(advantages, None)``.
    """
    if isinstance(loss_mask, list):
        return _compute_reinpp_token_rows(
            rewards=rewards,
            loss_mask=loss_mask,
            group_size=group_size,
            use_reinpp_baseline=use_reinpp_baseline,
            kl_beta=kl_beta,
            logprob=logprob,
            ref_logprob=ref_logprob,
            kl_penalty_type=kl_penalty_type,
            idx_to_traj=kwargs.get("idx_to_traj"),
            prompt_lengths=kwargs.get("prompt_lengths"),
            normalize_advantages=normalize_advantages,
        )

    # first group baseline for reinforce++ baseline
    if use_reinpp_baseline:
        grouped_rewards = rewards.view(-1, group_size)  # [num_prompt, group_size]
        # Subtract out of place: rewards can be a view of the caller's batch.
        centered = grouped_rewards - grouped_rewards.mean(dim=1, keepdim=True)
        rewards = centered.view_as(rewards)  # [1, B]

    # build the reward matrix
    r_matrix = torch.zeros_like(loss_mask).float()  # [L, B]
    seq_length = loss_mask.size(0)
    mask_flipped = loss_mask.long().fliplr()
    eos_positions = mask_flipped.argmax(
        dim=0, keepdim=True
    )  # position of last True in original mask
    eos_indices = seq_length - 1 - eos_positions  # [1, B]

    r_matrix = r_matrix.scatter_(dim=0, index=eos_indices, src=rewards)  # [L, B]

    # add kl penalty
    if kl_beta > 0:
        kld = kl_penalty(logprob, ref_logprob, kl_penalty=kl_penalty_type)  # [L, B]
        r_matrix -= kl_beta * kld

    # compute return
    ret_matrix = torch.cumsum(r_matrix.flip(dims=[0]), dim=0).flip(dims=[0])

    # normalize
    advantages = ret_matrix.clone()

    mean = masked_mean(advantages, loss_mask)
    var = masked_mean((advantages - mean).pow(2), loss_mask)
    rstd = var.clamp(min=1e-8).rsqrt()

    advantages = (advantages - mean) * rstd

    return advantages, None


@register_advantage("opd")
def compute_opd_advantages(
    prev_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    normalize_advantages: bool = False,
    **kwargs,
):
    """Compute OPD advantages from frozen teacher token log-probabilities."""
    assert teacher_logprobs is not None, (
        "OPD advantage computation requires post-rollout teacher_logprobs."
    )
    assert prev_logprobs is not None, (
        "OPD advantage computation requires prev_logprobs from student rollout."
    )
    assert teacher_logprobs.shape == prev_logprobs.shape, (
        f"teacher_logprobs shape {teacher_logprobs.shape} must match "
        f"prev_logprobs shape {prev_logprobs.shape}."
    )
    assert not normalize_advantages, (
        "VLA-OPD uses raw reverse-KL rewards; set normalize_advantages to False."
    )
    num_action_chunks = kwargs.get("num_action_chunks", None)
    assert num_action_chunks is not None, (
        "OPD advantage computation requires num_action_chunks."
    )
    advantages = teacher_logprobs.float() - prev_logprobs.float()
    assert advantages.shape[-1] % num_action_chunks == 0, (
        f"OPD token count {advantages.shape[-1]} must be divisible by "
        f"num_action_chunks {num_action_chunks}."
    )
    advantages = advantages.reshape(*advantages.shape[:-1], num_action_chunks, -1)
    if loss_mask is not None:
        target_steps = loss_mask.shape[0]
        assert advantages.shape[0] in {target_steps, target_steps + 1}, (
            f"OPD advantages time dimension {advantages.shape[0]} must match "
            f"loss_mask time dimension {target_steps} or include one bootstrap step."
        )
        advantages = advantages[:target_steps]

    return advantages, None


@register_advantage("raw", dynamic=True, supports_dense=True)
def compute_raw_advantages(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor | TokenRows,
    normalize_advantages: bool = False,
    **kwargs,
):
    """
    Return raw rewards or normalized rewards for dense tensors or ``TokenRows``.

    Args:
        rewards: Reward or score values.
        loss_mask: Dense loss mask tensor or ``TokenRows``.
        normalize_advantages: Whether to normalize advantages.

    Returns:
        Tuple of ``(advantages, None)``.
    """
    if isinstance(loss_mask, list):
        if not loss_mask:
            return [], None
        rewards_flat = rewards.reshape(-1)
        if rewards_flat.numel() != len(loss_mask):
            raise ValueError(
                f"Rewards size mismatch: {rewards_flat.numel()} != {len(loss_mask)}"
            )
        adv_rows = [
            mask.to(rewards_flat.dtype) * value
            for mask, value in zip(loss_mask, rewards_flat)
        ]
        if normalize_advantages:
            valid = torch.cat(
                [row[mask.bool()] for row, mask in zip(adv_rows, loss_mask)]
            )
            if valid.numel() > 0:
                mean = valid.mean()
                std = (
                    valid.std()
                    if valid.numel() > 1
                    else torch.zeros((), dtype=valid.dtype, device=valid.device)
                )
                adv_rows = [
                    torch.where(
                        mask.bool(),
                        (row - mean) / (std + 1e-5),
                        torch.zeros_like(row),
                    )
                    for row, mask in zip(adv_rows, loss_mask)
                ]
        return adv_rows, None

    if rewards.ndim == 2:
        rewards = rewards.reshape(-1)
    advantages = rewards.unsqueeze(0).expand_as(loss_mask) * loss_mask

    # Simple baseline subtraction (mean of valid advantages)
    if normalize_advantages:
        valid = advantages[loss_mask.bool()]
        if valid.numel() > 0:
            advantages = (advantages - valid.mean()) / (valid.std() + 1e-5)

    return advantages, None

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

import itertools
import math
import operator
import re as _re

import torch

from rlinf.data.schema.reasoning_results import RolloutResult

_TOOL_RESPONSE_OPEN = "<tool_response>"
_TOOL_RESPONSE_CLOSE = "</tool_response>"
_TOOL_RESPONSE_RE = _re.compile(r"<tool_response>.*?</tool_response>", _re.DOTALL)
_ANSWER_OPEN = "<answer>"
_ANSWER_CLOSE = "</answer>"
_ANSWER_RE = _re.compile(r"<answer>.*?</answer>", _re.DOTALL)
_TURN_OPEN = "<|im_start|>assistant"
_TURN_CLOSE = "<|im_end|>"
_TURN_RE = _re.compile(r"<\|im_start\|>assistant.*?<\|im_end\|>", _re.DOTALL)


def _float_rewards_all_equal(rewards: list | tuple) -> bool:
    n = len(rewards)
    if n == 0:
        return False
    first = rewards[0]
    if first is None:
        return False
    r0 = float(first)
    if n == 1:
        return not math.isnan(r0)
    r0_finite = math.isfinite(r0)
    for reward in rewards[1:]:
        if reward is None:
            return False
        rv = float(reward)
        if rv == r0:
            continue
        if not (r0_finite and math.isfinite(rv)):
            return False
        if abs(rv - r0) > 1e-8 + 1e-5 * abs(rv):
            return False
    return True


def rewards_all_equal(rewards) -> bool:
    """Whether every reward in one query group is the same value.

    The `reject_equal_reward` filter drops such groups: with no reward
    spread the group carries no gradient signal for a within-group
    baseline. Per-trajectory reward views may hold None for trajectories
    with no retained sequence; a group with any None is kept, since the
    filter cannot judge a reward it does not have.
    """
    if rewards is None:
        return False
    if isinstance(rewards, (list, tuple)):
        return _float_rewards_all_equal(rewards)
    if isinstance(rewards, torch.Tensor):
        if rewards.numel() == 0:
            return False
        r0 = rewards[0]
        if bool((rewards == r0).all()):
            return True
        if not rewards.is_floating_point():
            return False
        return bool(
            (
                bool(torch.isfinite(r0).all())
                and bool(torch.isfinite(rewards).all())
                and bool(((rewards - r0).abs() <= 1e-8 + 1e-5 * rewards.abs()).all())
            )
        )
    return _float_rewards_all_equal(rewards)


def _error_ratio(text: str) -> float:
    open_cnt = text.count(_TOOL_RESPONSE_OPEN)
    if open_cnt == 0:
        return 0.5
    if open_cnt == 1 and text.count(_TOOL_RESPONSE_CLOSE) == 1:
        s = text.find(_TOOL_RESPONSE_OPEN)
        e = text.find(_TOOL_RESPONSE_CLOSE, s + 15)
        if e != -1:
            return 1.0 if "error" in text[s + 15 : e].lower() else 0.0
    total = 0
    errors = 0
    for match in _TOOL_RESPONSE_RE.finditer(text):
        total += 1
        if "error" in match.group(0).lower():
            errors += 1
    if total == 0:
        return 0.5
    return errors / total


def _answer_tag_penalty(text: str) -> float:
    open_cnt = text.count(_ANSWER_OPEN)
    if open_cnt == 0:
        return 1.0
    close_cnt = text.count(_ANSWER_CLOSE)
    if open_cnt != close_cnt:
        return 1.0
    if open_cnt == 1:
        s = text.find(_ANSWER_OPEN)
        if text.find(_ANSWER_CLOSE, s + 8) == -1:
            return 1.0
        closed_cnt = 1
    else:
        closed_cnt = sum(1 for _ in _ANSWER_RE.finditer(text))
        if close_cnt != closed_cnt:
            return 1.0
    turn_open_cnt = text.count(_TURN_OPEN)
    if turn_open_cnt == 0:
        return 1.0
    if turn_open_cnt == 1 and text.count(_TURN_CLOSE) == 1:
        ts = text.find(_TURN_OPEN)
        if text.find(_TURN_CLOSE, ts + 21) == -1:
            return 1.0
        num_turns = 1
    else:
        num_turns = sum(1 for _ in _TURN_RE.finditer(text))
        if num_turns == 0:
            return 1.0
    return min((closed_cnt - 1) / num_turns, 1.0)


def _reject_equal_reward_chunks(
    rewards,
    total_num: int,
    chunk_size: int,
) -> torch.Tensor:
    """Return a boolean keep-mask dropping contiguous chunks with equal rewards."""
    if total_num == 0 or rewards is None:
        return torch.ones(total_num, dtype=torch.bool)

    if isinstance(rewards, torch.Tensor):
        device = rewards.device
        n_full = total_num // chunk_size
        rem = total_num % chunk_size
        if n_full > 0 and rewards.ndim == 1:
            r2d = rewards[: n_full * chunk_size].reshape(n_full, chunk_size)
            r0 = r2d[:, :1]
            exact_eq = (r2d == r0).all(dim=1)
            if rewards.is_floating_point():
                if bool((~exact_eq).any()):
                    r0_fin = torch.isfinite(r0)
                    r_fin = torch.isfinite(r2d)
                    close_eq = (
                        r0_fin & r_fin & ((r2d - r0).abs() <= 1e-8 + 1e-5 * r2d.abs())
                    ).all(dim=1)
                    equal_groups = exact_eq | close_eq
                else:
                    equal_groups = exact_eq
            else:
                equal_groups = exact_eq

            keep_groups = ~equal_groups
            valid_mask = (
                keep_groups.unsqueeze(1).expand(n_full, chunk_size).reshape(-1).clone()
            )
            if rem > 0:
                tail_keep = not rewards_all_equal(rewards[n_full * chunk_size :])
                tail = torch.full((rem,), tail_keep, dtype=torch.bool, device=device)
                valid_mask = torch.cat((valid_mask, tail))
            return valid_mask.cpu() if device.type != "cpu" else valid_mask

        valid_mask = torch.ones(total_num, dtype=torch.bool, device=device)
        for start in range(0, total_num, chunk_size):
            end = min(start + chunk_size, total_num)
            if rewards_all_equal(rewards[start:end]):
                valid_mask[start:end] = False
        return valid_mask.cpu() if device.type != "cpu" else valid_mask

    valid = bytearray(b"\x01") * total_num
    for start in range(0, total_num, chunk_size):
        end = min(start + chunk_size, total_num)
        if rewards_all_equal(rewards[start:end]):
            valid[start:end] = b"\x00" * (end - start)
    return torch.frombuffer(valid, dtype=torch.bool).clone()


def _compute_chunk_quotas(
    n_zero: int,
    n_non_zero: int,
    down_sample_to_n: int,
    min_zero: int,
    min_non_zero: int,
) -> tuple[int, int]:
    """Compute non-negative (zero_quota, non_zero_quota) summing to down_sample_to_n."""
    total = n_zero + n_non_zero
    z_quota = min(n_zero, max(0, round(n_zero * down_sample_to_n / total)))
    nz_quota = down_sample_to_n - z_quota
    if nz_quota > n_non_zero:
        nz_quota = n_non_zero
        z_quota = down_sample_to_n - nz_quota

    min_z = min(max(0, min_zero), n_zero, down_sample_to_n)
    min_nz = min(max(0, min_non_zero), n_non_zero, down_sample_to_n)

    if min_z > 0 and z_quota < min_z:
        z_quota = min_z
        nz_quota = down_sample_to_n - z_quota
    if min_nz > 0 and nz_quota < min_nz:
        nz_quota = min_nz
        z_quota = down_sample_to_n - nz_quota

    if nz_quota > n_non_zero:
        nz_quota = n_non_zero
        z_quota = down_sample_to_n - nz_quota
    elif z_quota > n_zero:
        z_quota = n_zero
        nz_quota = down_sample_to_n - z_quota
    return z_quota, nz_quota


def _weighted_group_choice_chunks(
    rewards,
    response_texts,
    total_num: int,
    chunk_size: int,
    down_sampling_config: dict,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    down_sample_to_n = int(down_sampling_config.get("down_sample_to_n", -1))
    if down_sample_to_n <= 0 or total_num == 0 or rewards is None:
        return torch.ones(total_num, dtype=torch.bool)

    if chunk_size <= down_sample_to_n:
        n_full = total_num // chunk_size
        if n_full * chunk_size == total_num:
            return torch.ones(total_num, dtype=torch.bool)
        valid_mask = torch.zeros(total_num, dtype=torch.bool)
        valid_mask[: n_full * chunk_size] = True
        return valid_mask

    roc_error_ratio = bool(down_sampling_config.get("roc_error_ratio", False))
    roc_answer_format = bool(down_sampling_config.get("roc_answer_format", False))
    min_zero = int(down_sampling_config.get("min_zero_reward_trace_num", 0))
    min_non_zero = int(down_sampling_config.get("min_non_zero_reward_trace_num", 0))
    use_penalty = roc_error_ratio or roc_answer_format

    active_flags = active_mask.tolist()
    if not any(active_flags):
        return torch.zeros(total_num, dtype=torch.bool)

    # Pass 1 (O(N)): compute exact quotas per active group first so penalty regexes
    # are evaluated ONLY on non-zero candidates of groups with nz_quota > 0.
    group_plans: list[tuple[int, list[int], list[int], int, int]] = []
    nz_eval_indices: list[int] = []
    exact_keep_flags: list[bool] = [False] * total_num

    rewards_list = rewards.tolist() if isinstance(rewards, torch.Tensor) else rewards

    for start in range(0, total_num, chunk_size):
        end = min(start + chunk_size, total_num)
        grp_len = end - start
        if grp_len < down_sample_to_n:
            continue
        if grp_len == down_sample_to_n:
            exact_keep_flags[start:end] = [True] * grp_len
            continue
        if not any(active_flags[start:end]):
            continue

        zero_idxs: list[int] = []
        non_zero_idxs: list[int] = []
        for idx in range(start, end):
            r = rewards_list[idx]
            if r is None:
                continue
            if r <= 0:
                zero_idxs.append(idx)
            else:
                non_zero_idxs.append(idx)

        if len(zero_idxs) + len(non_zero_idxs) < down_sample_to_n:
            continue

        z_quota, nz_quota = _compute_chunk_quotas(
            len(zero_idxs),
            len(non_zero_idxs),
            down_sample_to_n,
            min_zero,
            min_non_zero,
        )
        if use_penalty and nz_quota > 0 and non_zero_idxs:
            nz_eval_indices.extend(non_zero_idxs)
        group_plans.append((start, zero_idxs, non_zero_idxs, z_quota, nz_quota))

    penalties_by_idx: dict[int, float] = {}
    if nz_eval_indices:
        texts = response_texts if response_texts is not None else []
        if roc_error_ratio:
            err_w = [_error_ratio(texts[i]) for i in nz_eval_indices]
        if roc_answer_format:
            fmt_w = [_answer_tag_penalty(texts[i]) for i in nz_eval_indices]
        if roc_error_ratio and roc_answer_format:
            for idx, e_w, f_w in zip(nz_eval_indices, err_w, fmt_w, strict=False):
                penalties_by_idx[idx] = e_w + f_w
        elif roc_error_ratio:
            for idx, e_w in zip(nz_eval_indices, err_w, strict=False):
                penalties_by_idx[idx] = e_w
        else:
            for idx, f_w in zip(nz_eval_indices, fmt_w, strict=False):
                penalties_by_idx[idx] = f_w

    valid = bytearray(active_flags)
    key_fn = operator.itemgetter(1)

    for start, zero_idxs, non_zero_idxs, z_quota, nz_quota in group_plans:
        end = min(start + chunk_size, total_num)
        if use_penalty and nz_quota > 0 and non_zero_idxs:
            non_zero_pairs = [(i, penalties_by_idx[i]) for i in non_zero_idxs]
            non_zero_pairs.sort(key=key_fn)
            chosen = [i for i, _ in non_zero_pairs[:nz_quota]] + zero_idxs[:z_quota]
        else:
            chosen = non_zero_idxs[:nz_quota] + zero_idxs[:z_quota]

        chosen_set = set(chosen)
        for idx in range(start, end):
            if idx not in chosen_set:
                valid[idx] = 0

    if any(exact_keep_flags):
        for idx, keep in enumerate(exact_keep_flags):
            if keep:
                valid[idx] = 1

    return torch.frombuffer(valid, dtype=torch.bool).clone()


def down_sample_batch(rollout_result: RolloutResult, down_sampling_config: dict):
    reject_equal = bool(down_sampling_config.get("reject_equal_reward", False))
    total_num = rollout_result.num_sequence
    chunk_size = max(1, rollout_result.group_size)

    if reject_equal and rollout_result.rewards is not None:
        mask1 = _reject_equal_reward_chunks(
            rollout_result.rewards, total_num, chunk_size
        )
    else:
        mask1 = torch.ones(total_num, dtype=torch.bool)

    mask2 = _weighted_group_choice_chunks(
        rollout_result.rewards,
        rollout_result.response_texts,
        total_num,
        chunk_size,
        down_sampling_config,
        mask1,
    )

    final_mask = mask1 & mask2
    mask_list = final_mask.tolist()

    def _apply_mask_to_list(lst, flags):
        return list(itertools.compress(lst, flags))

    rr = rollout_result
    rr.prompt_lengths = _apply_mask_to_list(rr.prompt_lengths, mask_list)
    rr.prompt_ids = _apply_mask_to_list(rr.prompt_ids, mask_list)
    rr.response_lengths = _apply_mask_to_list(rr.response_lengths, mask_list)
    rr.response_ids = _apply_mask_to_list(rr.response_ids, mask_list)
    rr.is_end = _apply_mask_to_list(rr.is_end, mask_list)
    if rr.rewards is not None:
        rewards_t = (
            rr.rewards
            if isinstance(rr.rewards, torch.Tensor)
            else torch.tensor(rr.rewards)
        )
        rr.rewards = rewards_t[final_mask]
    if rr.prompt_texts is not None:
        rr.prompt_texts = _apply_mask_to_list(rr.prompt_texts, mask_list)
    if rr.response_texts is not None:
        rr.response_texts = _apply_mask_to_list(rr.response_texts, mask_list)
    if rr.answers is not None:
        rr.answers = _apply_mask_to_list(rr.answers, mask_list)
    if rr.response_mask is not None:
        rr.response_mask = _apply_mask_to_list(rr.response_mask, mask_list)
    if rr.rollout_logprobs is not None:
        rr.rollout_logprobs = _apply_mask_to_list(rr.rollout_logprobs, mask_list)
    if rr.ref_logprobs is not None:
        rr.ref_logprobs = rr.ref_logprobs[final_mask]
    if rr.recomputed_logprobs is not None:
        rr.recomputed_logprobs = rr.recomputed_logprobs[final_mask]

    _dsn = int(down_sampling_config.get("down_sample_to_n", -1))
    if _dsn > 0:
        rr.group_size = _dsn
    return rr

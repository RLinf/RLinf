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

import re as _re

import numpy as np
import torch

from rlinf.data.schema.reasoning_results import RolloutResult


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
    if any(reward is None for reward in rewards):
        return False
    rewards_t = (
        rewards
        if isinstance(rewards, torch.Tensor)
        else torch.tensor(rewards, dtype=torch.float32)
    )
    if rewards_t.numel() == 0:
        return False
    return bool(torch.allclose(rewards_t[0], rewards_t))


def down_sample_batch(rollout_result: RolloutResult, down_sampling_config: dict):
    def _build_group_uids_by_chunks(total_num: int, group_size: int):
        return [i // max(1, group_size) for i in range(total_num)]

    def _reject_equal_reward(uids, rewards):
        rewards_t = (
            rewards
            if isinstance(rewards, torch.Tensor)
            else torch.tensor(rewards, dtype=torch.float32)
        )
        uids_arr = np.array(uids)
        unique_uids = np.unique(uids_arr)
        valid_mask = torch.ones(len(uids), dtype=torch.bool)
        for uid in unique_uids:
            idxs = np.where(uids_arr == uid)[0]
            if len(idxs) == 0:
                continue
            grp_rewards = rewards_t[idxs]
            if rewards_all_equal(grp_rewards):
                valid_mask[idxs] = False
        return valid_mask

    def _calc_penalty_weights(response_texts):
        def error_ratio(text, pattern=r"<tool_response>.*?</tool_response>"):
            matches = _re.findall(pattern, text, _re.DOTALL)
            error_count = len([m for m in matches if "error" in m.lower()])
            if len(matches) == 0:
                return 0.5
            return error_count / len(matches)

        def answer_tag_penalty(
            text: str,
            answer_tags=None,
            answer_pattern=r"<answer>.*?</answer>",
            turn_pattern=r"<\|im_start\|>assistant.*?<\|im_end\|>",
        ):
            if answer_tags is None:
                answer_tags = ["<answer>", "</answer>"]
            if any(tag not in text for tag in answer_tags):
                return 1.0
            closed_cnt = len(_re.findall(answer_pattern, text, _re.DOTALL))
            tags_cnt = [text.count(tag) for tag in answer_tags]
            if any(c != closed_cnt for c in tags_cnt):
                return 1.0
            turns = _re.findall(turn_pattern, text, _re.DOTALL)
            num_turns = len(turns)
            if num_turns == 0:
                return 1.0
            return min((closed_cnt - 1) / num_turns, 1.0)

        err_w = np.array([error_ratio(t) for t in response_texts], dtype=float)
        fmt_w = np.array([answer_tag_penalty(t) for t in response_texts], dtype=float)
        return err_w, fmt_w

    def _weighted_group_choice(uids, rewards, response_texts):
        cfg = down_sampling_config
        down_sample_to_n = int(cfg.get("down_sample_to_n", -1))
        if down_sample_to_n <= 0:
            return torch.ones(len(uids), dtype=torch.bool)

        roc_error_ratio = bool(cfg.get("roc_error_ratio", False))
        roc_answer_format = bool(cfg.get("roc_answer_format", False))
        min_zero = int(cfg.get("min_zero_reward_trace_num", 0))
        min_non_zero = int(cfg.get("min_non_zero_reward_trace_num", 0))

        err_w, fmt_w = _calc_penalty_weights(response_texts)

        uids_arr = np.array(uids)
        unique_uids = np.unique(uids_arr)
        rewards_t = (
            rewards
            if isinstance(rewards, torch.Tensor)
            else torch.tensor(rewards, dtype=torch.float32)
        )

        valid_mask = torch.zeros(len(uids), dtype=torch.bool)
        for uid in unique_uids:
            idxs = np.where(uids_arr == uid)[0]
            if len(idxs) < down_sample_to_n:
                continue
            if len(idxs) == down_sample_to_n:
                valid_mask[idxs] = True
                continue
            grp_rewards = rewards_t[idxs]
            grp_err_w = err_w[idxs]
            grp_fmt_w = fmt_w[idxs]
            penalty = (grp_err_w if roc_error_ratio else 0) + (
                grp_fmt_w if roc_answer_format else 0
            )

            zero_pairs = [
                (i, p)
                for i, r, p in zip(idxs, grp_rewards, penalty, strict=False)
                if r <= 0
            ]
            non_zero_pairs = [
                (i, p)
                for i, r, p in zip(idxs, grp_rewards, penalty, strict=False)
                if r > 0
            ]

            non_zero_pairs.sort(key=lambda x: x[1])

            z_quota = round(len(zero_pairs) * down_sample_to_n / len(idxs))
            nz_quota = round(len(non_zero_pairs) * down_sample_to_n / len(idxs))

            if z_quota <= min(min_zero, len(zero_pairs)):
                z_quota = min(min_zero, len(zero_pairs))
                nz_quota = down_sample_to_n - z_quota
            if nz_quota <= min(min_non_zero, len(non_zero_pairs)):
                nz_quota = min(min_non_zero, len(non_zero_pairs))
                z_quota = down_sample_to_n - nz_quota

            chosen = [i for i, _ in non_zero_pairs[:nz_quota]] + [
                i for i, _ in zero_pairs[:z_quota]
            ]
            if len(chosen) != down_sample_to_n:
                all_sorted = [
                    i
                    for i, _ in sorted(non_zero_pairs + zero_pairs, key=lambda x: x[1])
                ]
                chosen = all_sorted[:down_sample_to_n]
            valid_mask[torch.tensor(chosen, dtype=torch.long)] = True

        return valid_mask

    reject_equal = bool(down_sampling_config.get("reject_equal_reward", False))

    original_group_size = rollout_result.group_size
    uids = _build_group_uids_by_chunks(rollout_result.num_sequence, original_group_size)

    if reject_equal and rollout_result.rewards is not None:
        mask1 = _reject_equal_reward(uids, rollout_result.rewards)
    else:
        mask1 = torch.ones(rollout_result.num_sequence, dtype=torch.bool)

    mask2 = _weighted_group_choice(
        uids, rollout_result.rewards, rollout_result.response_texts
    )

    final_mask = mask1 & mask2

    def _apply_mask_to_list(lst, mask):
        return [x for i, x in enumerate(lst) if mask[i].item()]

    def _apply_mask_to_tensor(t, mask):
        return t[mask]

    idx_mask = final_mask
    rr = rollout_result
    rr.prompt_lengths = _apply_mask_to_list(rr.prompt_lengths, idx_mask)
    rr.prompt_ids = _apply_mask_to_list(rr.prompt_ids, idx_mask)
    rr.response_lengths = _apply_mask_to_list(rr.response_lengths, idx_mask)
    rr.response_ids = _apply_mask_to_list(rr.response_ids, idx_mask)
    rr.is_end = _apply_mask_to_list(rr.is_end, idx_mask)
    if rr.rewards is not None:
        rr.rewards = (
            rr.rewards
            if isinstance(rr.rewards, torch.Tensor)
            else torch.tensor(rr.rewards)
        )
        rr.rewards = _apply_mask_to_tensor(rr.rewards, idx_mask)
    if rr.prompt_texts is not None:
        rr.prompt_texts = _apply_mask_to_list(rr.prompt_texts, idx_mask)
    if rr.response_texts is not None:
        rr.response_texts = _apply_mask_to_list(rr.response_texts, idx_mask)
    if rr.answers is not None:
        rr.answers = _apply_mask_to_list(rr.answers, idx_mask)
    if rr.image_data is not None:
        rr.image_data = _apply_mask_to_list(rr.image_data, idx_mask)
    if rr.multi_modal_inputs is not None:
        rr.multi_modal_inputs = _apply_mask_to_list(rr.multi_modal_inputs, idx_mask)
    if rr.response_mask is not None:
        rr.response_mask = _apply_mask_to_list(rr.response_mask, idx_mask)
    if rr.rollout_logprobs is not None:
        rr.rollout_logprobs = _apply_mask_to_list(rr.rollout_logprobs, idx_mask)
    if rr.ref_logprobs is not None:
        rr.ref_logprobs = _apply_mask_to_tensor(rr.ref_logprobs, idx_mask)
    if rr.recomputed_logprobs is not None:
        rr.recomputed_logprobs = _apply_mask_to_tensor(rr.recomputed_logprobs, idx_mask)
    if rr.advantages is not None:
        rr.advantages = (
            _apply_mask_to_tensor(rr.advantages, idx_mask)
            if isinstance(rr.advantages, torch.Tensor)
            else _apply_mask_to_list(rr.advantages, idx_mask)
        )
    if rr.values is not None:
        rr.values = _apply_mask_to_tensor(rr.values, idx_mask)
    if rr.returns is not None:
        rr.returns = _apply_mask_to_tensor(rr.returns, idx_mask)

    rr.num_sequence = len(rr.response_ids)
    _dsn = int(down_sampling_config.get("down_sample_to_n", -1))
    if _dsn > 0:
        rr.group_size = _dsn
    return rr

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

"""The multi-turn actor batch shared by Megatron and FSDP."""

from typing import TypeAlias, TypedDict

import torch

TokenRows: TypeAlias = list[torch.Tensor]


class DynamicActorBatch(TypedDict, total=False):
    """Aligned sequence rows with token columns indexed by absolute position.

    Token rows have length prompt_lengths[i] + response_lengths[i]. Sequence
    columns and extra:* metadata contain one entry per row. Storage and exchange
    use CPU tensors; only the current loss microbatch is padded to a dense width.
    """

    input_ids: TokenRows
    attention_mask: TokenRows
    position_ids: TokenRows
    response_mask: TokenRows
    rollout_logprobs: TokenRows
    recomputed_logprobs: TokenRows
    ref_logprobs: TokenRows
    values: TokenRows
    returns: TokenRows
    advantages: TokenRows
    loss_scales: TokenRows
    prompt_lengths: torch.Tensor
    response_lengths: torch.Tensor
    rewards: torch.Tensor
    is_end: torch.Tensor
    idx_to_traj: list[int]
    multi_modal_inputs: list[dict | None]


def _pad_batch_to_target(
    batch: DynamicActorBatch,
    target: int,
    min_row_len: int = 1,
    template_batch: DynamicActorBatch | None = None,
) -> DynamicActorBatch:
    batch = {
        key: value.copy() if isinstance(value, list) else value
        for key, value in batch.items()
    }
    missing = target - len(batch["input_ids"])
    if missing <= 0:
        return batch
    ref = template_batch if template_batch is not None else batch
    row_len = max(1, int(min_row_len))
    for key, value in batch.items():
        if key == "idx_to_traj":
            value.extend([0] * missing)
        elif key == "multi_modal_inputs":
            value.extend([None] * missing)
        elif isinstance(value, list):
            proto = value[0] if value else ref[key][0]
            for _ in range(missing):
                row = proto.new_zeros((row_len, *proto.shape[1:]))
                if key == "attention_mask":
                    row.fill_(True)
                value.append(row)
        else:
            batch[key] = torch.cat(
                (value, value.new_zeros((missing, *value.shape[1:])))
            )
    return batch


def pad_actor_batch_rows(
    batch: DynamicActorBatch,
    divisor: int,
    dp_group: torch.distributed.ProcessGroup,
    device: torch.device | str,
    min_row_len: int = 1,
) -> DynamicActorBatch:
    """Align DP row counts to a multiple of the minibatch/microbatch schedule.

    Every column shares the divisible row count before splitting. Added rows
    have ``min_row_len`` attention tokens (at least ``tp * cp * 2`` when
    context parallelism is active so packed-sequence CP slicing never sees an
    empty shard) and no loss tokens. Input columns are not changed.
    """
    count = torch.tensor(len(batch["input_ids"]), device=device)
    torch.distributed.all_reduce(
        count, op=torch.distributed.ReduceOp.MAX, group=dp_group
    )
    target = (count.item() + divisor - 1) // divisor * divisor
    return _pad_batch_to_target(batch, target, min_row_len=min_row_len)


def _select_batch_rows(
    batch: DynamicActorBatch, indices: list[int]
) -> DynamicActorBatch:
    selected: DynamicActorBatch = {}
    for key, value in batch.items():
        if isinstance(value, list):
            selected[key] = [value[i] for i in indices]
        elif isinstance(value, torch.Tensor):
            selected[key] = value[indices]
        else:
            selected[key] = value
    return selected


def partition_group_minibatches(
    batch: DynamicActorBatch,
    idx_to_traj: list[int],
    group_size: int,
    num_splits: int,
    *,
    shuffle: bool = True,
    shuffle_seed: int = 0,
    micro_batch_size: int = 1,
    dp_group: torch.distributed.ProcessGroup | None = None,
    device: torch.device | str = "cpu",
    min_row_len: int = 1,
    return_traj_counts: bool = False,
) -> list[DynamicActorBatch] | tuple[list[DynamicActorBatch], list[int]]:
    """Partition ``batch`` into ``num_splits`` minibatches keeping every GRPO group intact.

    Prevents row-level shuffling from splitting an 8-trajectory GRPO group or
    a multi-row compacted trajectory across minibatches (which breaks zero-sum
    advantage balance per minibatch and causes opposite-sign MB0/MB1 oscillation).
    """
    num_rows = len(batch["input_ids"])
    if num_splits <= 1:
        padded = (
            pad_actor_batch_rows(
                batch,
                max(1, micro_batch_size),
                dp_group,
                device,
                min_row_len=min_row_len,
            )
            if dp_group is not None
            else _pad_batch_to_target(
                batch,
                (num_rows + max(1, micro_batch_size) - 1)
                // max(1, micro_batch_size)
                * max(1, micro_batch_size),
                min_row_len=min_row_len,
            )
        )
        real_traj_counts = [len(set(idx_to_traj)) if num_rows > 0 else 0]
        if return_traj_counts:
            return [padded], real_traj_counts
        return [padded]

    gsize = max(1, int(group_size))
    groups_map: dict[int, list[int]] = {}
    for row_idx, traj_idx in enumerate(idx_to_traj):
        gid = int(traj_idx) // gsize
        groups_map.setdefault(gid, []).append(row_idx)
    group_lists = list(groups_map.values())

    gen = torch.Generator()
    gen.manual_seed(int(shuffle_seed) & 0x7FFFFFFF)
    if shuffle and len(group_lists) > 1:
        order = torch.randperm(len(group_lists), generator=gen).tolist()
        group_lists = [group_lists[i] for i in order]

    # LPT ordering on shuffled groups: heavy multi-row groups place first while
    # equal-row groups strictly preserve the randperm shuffle order `item[0]`.
    indexed_groups = sorted(
        enumerate(group_lists), key=lambda item: (-len(item[1]), item[0])
    )
    dp_rank = (
        torch.distributed.get_rank(dp_group)
        if dp_group is not None and torch.distributed.is_initialized()
        else 0
    )

    # Balance logical group count first (diff <= 1), then row count (min peak M_k),
    # rotating tie-breaks across DP ranks so odd surplus groups don't all hit MB0.
    buckets: list[list[int]] = [[] for _ in range(num_splits)]
    group_counts: list[int] = [0] * num_splits
    for _, grp_rows in indexed_groups:
        target_bucket = min(
            range(num_splits),
            key=lambda b: (
                group_counts[b],
                len(buckets[b]),
                (b - dp_rank) % num_splits,
            ),
        )
        buckets[target_bucket].extend(grp_rows)
        group_counts[target_bucket] += 1

    if shuffle:
        for b in range(num_splits):
            if len(buckets[b]) > 1:
                perm = torch.randperm(len(buckets[b]), generator=gen).tolist()
                buckets[b] = [buckets[b][i] for i in perm]

    local_max = max(len(b) for b in buckets)
    if dp_group is not None:
        max_t = torch.tensor(local_max, device=device)
        torch.distributed.all_reduce(
            max_t, op=torch.distributed.ReduceOp.MAX, group=dp_group
        )
        global_max = int(max_t.item())
    else:
        global_max = local_max
    mbs = max(1, int(micro_batch_size))
    target_per_mb = max(mbs, ((global_max + mbs - 1) // mbs) * mbs)

    padded_batches = [
        _pad_batch_to_target(
            _select_batch_rows(batch, bucket),
            target_per_mb,
            min_row_len=min_row_len,
            template_batch=batch,
        )
        for bucket in buckets
    ]
    if return_traj_counts:
        real_traj_counts = [cnt * gsize for cnt in group_counts]
        return padded_batches, real_traj_counts
    return padded_batches

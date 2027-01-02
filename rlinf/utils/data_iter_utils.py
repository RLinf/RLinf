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

import heapq
import itertools
import logging
from collections import UserDict
from typing import TYPE_CHECKING, Any, Iterator, Optional, Union

import numpy as np
import torch
from sortedcontainers import SortedList
from torch import distributed as dist

if TYPE_CHECKING:
    from rlinf.data.schema.actor_batch import DynamicActorBatch


def concat_dict_list(list_of_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Concatenates torch.Tensor or np.ndarray objects corresponding to the same keys in a list of dictionaries.
    Values of other types are collected into lists.

    Args:
        list_of_dicts: Input list of dictionaries, where each dictionary contains the same set of keys

    Returns:
        Processed dictionary where tensors/arrays are concatenated, and other types are stored as lists
    """
    if not list_of_dicts:
        return {}

    # Get all keys (based on the first dictionary) and sort them for consistency
    keys = sorted(list_of_dicts[0].keys())
    result = {key: [] for key in keys}

    for d in list_of_dicts:
        for key in keys:
            assert key in d, f"Missing key in dictionary: {key}"
            result[key].append(d[key])

    for key in result:
        values = result[key]
        first_val = values[0]

        if isinstance(first_val, torch.Tensor):
            result[key] = torch.cat(values)
        elif isinstance(first_val, np.ndarray):
            result[key] = np.concatenate(values)
        # Keep non-tensor/non-array types as lists

    return result


def split_list(
    inputs: list,
    num_chunks: Union[int, list[int]],
    enforce_divisible_batch: Optional[bool] = True,
):
    """
    Split a list into equal sized chunks or fixed size chunks
    Args:
        inputs: Input list to split
        num_chunks: Number of chunks to split into. Can be a list of chunk sizes or a single integer.
        enforce_divisible_batch: Whether to enforce the batch size being divisible by num_chunks.
    Returns:
        List of chunks
    Raises:
        AssertionError: If the batch size configuration is invalid.
    """
    if isinstance(num_chunks, list):
        assert all((i > 0 for i in num_chunks)) and sum(num_chunks) == len(inputs), (
            "Issue with batch size configuration!"
        )
        passd_num = 0
        result = []
        for length in num_chunks:
            result.append(inputs[passd_num : passd_num + length])
            passd_num += length
        return result
    else:
        if enforce_divisible_batch:
            assert len(inputs) % num_chunks == 0, (
                f"Expected {len(inputs)} rows to be divisible by {num_chunks} chunks."
            )
        k, m = divmod(len(inputs), num_chunks)
        return [
            inputs[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)]
            for i in range(num_chunks)
        ]


def merge_tensor(dst_tensor: torch.Tensor, src_tensor: torch.Tensor):
    assert dst_tensor is None or torch.is_tensor(dst_tensor), (
        f"Expected tensor, got {type(dst_tensor)}"
    )
    assert torch.is_tensor(src_tensor), f"Expected tensor, got {type(src_tensor)}"
    if dst_tensor is None:
        return src_tensor
    else:
        return torch.cat([dst_tensor, src_tensor], dim=0)


def merge_list(dst_list: list, src_list: list):
    assert dst_list is None or isinstance(dst_list, list), (
        f"Expected list, got {type(dst_list)}"
    )
    assert isinstance(src_list, list), f"Expected list, got {type(src_list)}"
    if dst_list is None:
        return src_list
    else:
        dst_list.extend(src_list)
        return dst_list


def get_iterator_k_split(
    batch: Union[dict, list[torch.Tensor]],
    num_splits: Union[int, list[int]],
    enforce_divisible_batch: Optional[bool] = True,
    shuffle: bool = False,
    shuffle_seed: Optional[int] = None,
) -> Iterator:
    """
    Split aligned batch columns into k microbatches.

    Dictionary columns share a row count and identical split boundaries. When
    uneven splits are allowed, the first remainder chunks receive one extra row.

    Args:
        batch: Input batch data (dict or list of tensors).
        num_splits: Number of microbatches to split into.
        enforce_divisible_batch: Whether to enforce batch size being divisible by k.
        shuffle: Whether to shuffle the batch before splitting.
        shuffle_seed: Seed for reproducible shuffling.
    """
    if shuffle:
        g = torch.Generator()
        g.manual_seed(shuffle_seed)

        if isinstance(batch, (dict, UserDict)):
            tensor_items = {
                k: v for k, v in batch.items() if isinstance(v, torch.Tensor)
            }
            if tensor_items:
                batch_size = next(iter(tensor_items.values())).shape[0]
            else:
                list_items = {k: v for k, v in batch.items() if isinstance(v, list)}
                if not list_items:
                    raise ValueError(
                        "Batch contains no tensors or lists to determine batch size."
                    )
                batch_size = len(list_items[next(iter(list_items))])
        else:
            if not batch:
                raise ValueError("Batch is empty.")
            if torch.is_tensor(batch[0]):
                batch_size = batch[0].shape[0]
            elif isinstance(batch[0], list) and torch.is_tensor(batch[0][0]):
                batch_size = batch[0][0].shape[0]
            else:
                batch_size = len(batch[0])

        indices = torch.randperm(batch_size, generator=g).tolist()

        if isinstance(batch, (dict, UserDict)):
            for k, v in tensor_items.items():
                batch[k] = v[indices]

            list_items = {k: v for k, v in batch.items() if isinstance(v, list)}
            for k, v in list_items.items():
                batch[k] = [v[i] for i in indices]
        else:
            for i, item in enumerate(batch):
                if torch.is_tensor(item):
                    batch[i] = item[indices]
                elif isinstance(item, list):
                    if torch.is_tensor(item[0]):
                        batch[i] = [t[indices] for t in item]
                    else:
                        batch[i] = [item[idx] for idx in indices]
                elif item is None:
                    continue
                else:
                    raise ValueError(
                        f"Unsupported item type during shuffling: {type(item)}"
                    )

    if isinstance(batch, (dict, UserDict)):
        discard_items = [
            k for k, v in batch.items() if not isinstance(v, (torch.Tensor, list))
        ]
        if len(discard_items) > 0:
            logging.warning(
                f"Only support splitting torch.Tensor and List[torch.Tensor]. Discarding the following keys from the batch: {discard_items}",
            )

        batch = {k: v for k, v in batch.items() if isinstance(v, (torch.Tensor, list))}
        tensor_items = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
        list_items = {k: v for k, v in batch.items() if isinstance(v, list)}

        # Split tensor items
        batch_size = len(next(iter(batch.values())))
        if isinstance(num_splits, list):
            assert all((i > 0 for i in num_splits)) and sum(num_splits) == batch_size, (
                f"Issue with batch size configuration! batch_size = {batch_size}, num_splits = {num_splits}"
            )
            tensor_items = {
                k: torch.split(v, num_splits) for k, v in tensor_items.items()
            }
        else:
            if enforce_divisible_batch:
                assert batch_size % num_splits == 0, (
                    "Issue with batch size configuration!"
                )
            tensor_items = {
                k: torch.tensor_split(v, num_splits) for k, v in tensor_items.items()
            }
        list_items = {
            k: split_list(
                v,
                num_splits,
                enforce_divisible_batch=enforce_divisible_batch,
            )
            for k, v in list_items.items()
        }
        all_items = {**tensor_items, **list_items}
        if isinstance(num_splits, list):
            len_num_splits = len(num_splits)
        else:
            len_num_splits = num_splits
        microbatches = [
            {k: v[i] for k, v in all_items.items()} for i in range(len_num_splits)
        ]
    else:
        # Split a list of torch tensors
        assert batch[0].shape[0] % num_splits == 0, (
            "Issue with batch size configuration!"
        )
        split_batch = []
        for item in batch:
            if torch.is_tensor(item):
                split_batch.append(torch.tensor_split(item, num_splits, dim=0))
            elif isinstance(item, list):
                if isinstance(item[0], torch.Tensor):
                    split_tensors = [
                        torch.tensor_split(elem, num_splits, dim=0) for elem in item
                    ]
                    split_tuple = []
                    for mbi in range(num_splits):
                        split_tuple.append(
                            [split_tensors[i][mbi] for i in range(len(split_tensors))]
                        )
                    split_tuple = tuple(split_tuple)
                    split_batch.append(split_tuple)
                else:
                    split_batch.append(split_list(item, num_splits))
            elif item is None:
                split_batch.append(item)
            else:
                raise ValueError(f"Unsupported item type: {type(item)}")

        microbatches = [
            [elem[i] if elem is not None else elem for elem in split_batch]
            for i in range(num_splits)
        ]

    return itertools.chain(microbatches)


def get_last_rank():
    return torch.distributed.get_world_size() - 1


def ceildiv(a, b):
    return -(a // -b)


def roundup_divisible(a, b):
    return ((a + b - 1) // b) * b


class _RevList:
    """Reverse-order comparator wrapper used only as a heap tie-breaker."""

    __slots__ = ("val",)

    def __init__(self, val: list[tuple[int, int]]) -> None:
        self.val = val

    def __lt__(self, other: "_RevList") -> bool:
        return self.val > other.val

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _RevList):
            return NotImplemented
        return self.val == other.val


def karmarkar_karp(seqlen_list: list[int], k_partitions: int, equal_size: bool):
    # see: https://en.wikipedia.org/wiki/Largest_differencing_method
    n = len(seqlen_list)
    if equal_size:
        assert n % k_partitions == 0, f"{n} % {k_partitions} != 0"

    sorted_seqlen_list = sorted((seqlen, i) for i, seqlen in enumerate(seqlen_list))
    states_pq: list[
        tuple[int, int, int, _RevList, list[tuple[int, int, list[tuple[int, int]]]]]
    ] = []
    heappush = heapq.heappush
    if equal_size:
        for offset in range(0, n, k_partitions):
            sets = [
                (seqlen, 1, [(idx, seqlen)])
                for seqlen, idx in sorted_seqlen_list[offset : offset + k_partitions]
            ]
            sets.sort(reverse=True)
            top = sets[0]
            heappush(
                states_pq,
                (sets[-1][0] - top[0], -top[0], -top[1], _RevList(top[2]), sets),
            )
    else:
        single_part = k_partitions == 1
        for seqlen, idx in sorted_seqlen_list:
            sets = [(seqlen, 1, [(idx, seqlen)])]
            heappush(
                states_pq,
                (
                    0 if single_part else -seqlen,
                    -seqlen,
                    -1,
                    _RevList([(idx, seqlen)]),
                    sets,
                ),
            )

    heappop = heapq.heappop
    while len(states_pq) > 1:
        _, _, _, _, state0 = heappop(states_pq)
        _, _, _, _, state1 = heappop(states_pq)
        la = len(state0)
        lb = len(state1)
        overlap = la + lb - k_partitions
        if overlap <= 0:
            merged = state0 + state1
        else:
            a_keep = la - overlap
            merged = state0[:a_keep]
            for t in range(overlap):
                sa = state0[a_keep + t]
                sb = state1[lb - 1 - t]
                merged.append((sa[0] + sb[0], sa[1] + sb[1], sa[2] + sb[2]))
            b_rem = lb - overlap
            if b_rem > 0:
                merged.extend(state1[:b_rem])
        merged.sort(reverse=True)
        top = merged[0]
        min_sum = merged[-1][0] if len(merged) == k_partitions else 0
        heappush(
            states_pq, (min_sum - top[0], -top[0], -top[1], _RevList(top[2]), merged)
        )

    partitions = [[idx for idx, _ in partition[2]] for partition in states_pq[0][4]]
    if len(partitions) < k_partitions:
        partitions.extend([] for _ in range(k_partitions - len(partitions)))
    if equal_size:
        target = n // k_partitions
        for i, partition in enumerate(partitions):
            assert len(partition) == target, f"{len(partition)} * {k_partitions} != {n}"
    return partitions


def get_seqlen_balanced_partitions(
    seqlen_list: list[int], k_partitions: int, equal_size: bool
):
    """get order of seq lengths to make partitions balanced, this is
        used in balacing sum of seqlength across dp ranks and microbatches
    Parameters:
        seqlen_list (List[int]):
            seq lengths of each items
        k_partitions (int):
            resulting number of partitions
        equal_size (bool):
            if True, number of items in each partitions must be equal.
            if False, only consider balancing the sum, each partition can have
            variable number of items
    Returns:
        partitions (List[List[int]]):
            return k_partitions list containing the index of items.
    """
    assert len(seqlen_list) >= k_partitions, (
        f"number of items:[{len(seqlen_list)}] < k_partitions:[{k_partitions}]"
    )

    def _check_and_sort_partitions(partitions):
        assert len(partitions) == k_partitions, f"{len(partitions)} != {k_partitions}"
        seen_idx = set()
        sorted_partitions = [None] * k_partitions
        for i, partition in enumerate(partitions):
            assert len(partition) > 0, f"the {i}-th partition is empty"
            for idx in partition:
                seen_idx.add(idx)
            sorted_partitions[i] = sorted(partition)
        assert seen_idx == set(range(len(seqlen_list)))
        return sorted_partitions

    partitions = karmarkar_karp(
        seqlen_list=seqlen_list, k_partitions=k_partitions, equal_size=equal_size
    )
    return _check_and_sort_partitions(partitions)


def get_seqlen_BFD_partitions(seq_len_list, max_tokens_per_mbs):
    seq_lengths = np.asarray(seq_len_list)
    n = len(seq_lengths)
    if n == 0:
        return []

    max_seq = int(seq_lengths.max())
    if max_seq > max_tokens_per_mbs:
        raise ValueError(
            f"Sequence length {max_seq} exceeds the threshold {max_tokens_per_mbs}"
        )

    order = np.argsort(-seq_lengths, kind="stable").tolist()
    seq_list = seq_lengths.tolist()
    keep_zero = int(seq_lengths.min()) == 0

    partitions: list[list[int]] = []
    open_bins: SortedList[tuple[int, int]] = SortedList()

    # Best Fit Decreasing in O(N log M): key by (remaining_capacity, group_idx)
    # so bisect_left((seq_len, -1)) selects the tightest fitting bin and breaks
    # ties by earliest group index, matching the original linear scan exactly.
    for original_idx in order:
        seq_len = seq_list[original_idx]
        pos = open_bins.bisect_left((seq_len, -1))
        if pos < len(open_bins):
            rem, best_group_idx = open_bins.pop(pos)
            partitions[best_group_idx].append(original_idx)
            new_rem = rem - seq_len
            if new_rem > 0 or keep_zero:
                open_bins.add((new_rem, best_group_idx))
        else:
            best_group_idx = len(partitions)
            partitions.append([original_idx])
            new_rem = max_tokens_per_mbs - seq_len
            if new_rem > 0 or keep_zero:
                open_bins.add((new_rem, best_group_idx))

    all_assigned_indices = set()
    for i, group in enumerate(partitions):
        group_total = sum(seq_list[idx] for idx in group)
        assert group_total <= max_tokens_per_mbs, (
            f"Group {i} total length {group_total} exceeds the threshold {max_tokens_per_mbs}"
        )
        for idx in group:
            assert idx not in all_assigned_indices, (
                f"Index {idx} is assigned repeatedly"
            )
            all_assigned_indices.add(idx)
    assert len(all_assigned_indices) == n, (
        f"Number of assigned indices {len(all_assigned_indices)} does not equal number of original sequences {n}"
    )

    return partitions


def get_iterator_dynamic(
    batch: "DynamicActorBatch | dict[str, torch.Tensor] | list[torch.Tensor]",
    max_tokens_per_mbs: Optional[int] = None,
    dp_group=None,
    num_batches_divided_by=None,
    same_micro_num_in_dp=True,
    min_num_micro_batch=None,
    seq_len_effective: Optional[torch.Tensor] = None,
) -> tuple[Iterator, list[list[int]], int]:
    """
    Split a batch into microbatches based on max token length or fixed number

    Args:
        batch: Input batch as dict or list of tensors
        max_tokens_per_mbs: Max sum of attention_mask per micro-batch
        dp_group: Data parallel group for synchronizing micro-batch numbers
        num_batches_divided_by: Ensure number of micro-batches is divisible by this number
        same_micro_num_in_dp: Whether to synchronize micro-batch numbers across data parallel ranks
        min_num_micro_batch: Minimum number of micro-batches to create
        seq_len_effective: Per-row compute lengths, including backend alignment.
    """
    from rlinf.scheduler import Worker

    assert dist.is_initialized()
    collective_device = (
        "cpu"
        if dist.get_backend(dp_group) == "gloo"
        else Worker.torch_platform.current_device()
    )
    if isinstance(batch, (dict, UserDict)):
        if seq_len_effective is None:
            seq_len_effective = batch["attention_mask"].sum(dim=1)
        max_seq_len = seq_len_effective.max().item()

        # Validate max_tokens_per_mbs
        assert max_tokens_per_mbs >= max_seq_len, (
            f"max_tokens_per_mbs must be greater than sequence length. Got {max_tokens_per_mbs=} and {max_seq_len=}"
        )

        # Compute total token count and the actual number of microbatches needed
        seq_len_list = seq_len_effective.tolist()
        num_micro_batches = len(
            get_seqlen_BFD_partitions(seq_len_list, max_tokens_per_mbs)
        )

        if min_num_micro_batch is not None:
            # used to support pp
            num_micro_batches = max(min_num_micro_batch, num_micro_batches)
        if same_micro_num_in_dp:
            num_micro_batches = torch.tensor(
                [num_micro_batches], device=collective_device
            )
            dist.all_reduce(num_micro_batches, op=dist.ReduceOp.MAX, group=dp_group)
            num_micro_batches = num_micro_batches.cpu().item()
        if num_batches_divided_by is not None:
            num_micro_batches = roundup_divisible(
                num_micro_batches, num_batches_divided_by
            )

        valid_max_token = 0
        while valid_max_token == 0:
            # Use get_seqlen_balanced_partitions for partitioning
            partitions = get_seqlen_balanced_partitions(
                seqlen_list=seq_len_list,
                k_partitions=num_micro_batches,
                equal_size=False,
            )

            # Create microbatches
            valid_max_token = 1
            microbatches = []
            for partition in partitions:
                curr_batch = {}
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        curr_batch[key] = torch.stack([value[idx] for idx in partition])
                    elif isinstance(value, list):
                        curr_batch[key] = [value[idx] for idx in partition]
                    else:
                        continue
                microbatches.append(curr_batch)
                token_count = sum(seq_len_list[idx] for idx in partition)
                if token_count > max_tokens_per_mbs:
                    valid_max_token = 0
                    # print(
                    #     "[Warning] get_iterator_dynamic: "
                    #     f"max len > max_tokens_per_mbs in dict batch! "
                    #     f"prompt_lengths: {curr_batch['prompt_lengths'].tolist()}, "
                    #     f"response_lengths: {curr_batch['response_lengths'].tolist()}, "
                    #     f"max_tokens_per_mbs: {max_tokens_per_mbs}"
                    # )
                    break
            valid_max_token = torch.tensor([valid_max_token], device=collective_device)
            dist.all_reduce(valid_max_token, op=dist.ReduceOp.MIN, group=dp_group)
            valid_max_token = valid_max_token.cpu().item()
            if valid_max_token == 0:
                num_micro_batches += 1
    else:
        # Handle list of tensors
        if not batch:
            return itertools.chain([])

        # Check if attention_mask exists and calculate sequence lengths
        attention_mask = batch[1]
        seq_len_effective = attention_mask.sum(dim=1)
        max_seq_len = attention_mask.shape[-1]

        assert max_tokens_per_mbs >= max_seq_len, (
            f"max_tokens_per_mbs must be greater than sequence length. Got {max_tokens_per_mbs=} and {max_seq_len=}"
        )

        seq_len_list = seq_len_effective.tolist()
        num_micro_batches = len(
            get_seqlen_BFD_partitions(seq_len_list, max_tokens_per_mbs)
        )
        # num_micro_batches = min(len(seq_len_effective), ceildiv(total_seqlen, max_tokens_per_mbs))
        if min_num_micro_batch is not None:
            # used to support pp
            num_micro_batches = max(min_num_micro_batch, num_micro_batches)
        if same_micro_num_in_dp:
            num_micro_batches = torch.tensor(
                [num_micro_batches], device=collective_device
            )
            dist.all_reduce(num_micro_batches, op=dist.ReduceOp.MAX, group=dp_group)
            num_micro_batches = num_micro_batches.cpu().item()
        if num_batches_divided_by is not None:
            num_micro_batches = roundup_divisible(
                num_micro_batches, num_batches_divided_by
            )

        seq_len_list = seq_len_effective.tolist()

        valid_max_token = 0
        while valid_max_token == 0:
            partitions = get_seqlen_balanced_partitions(
                seqlen_list=seq_len_list,
                k_partitions=num_micro_batches,
                equal_size=False,
            )

            valid_max_token = 1
            microbatches = []
            for partition in partitions:
                curr_batch = []
                for item in batch:
                    if torch.is_tensor(item):
                        curr_batch.append(torch.stack([item[idx] for idx in partition]))
                    elif isinstance(item, list):
                        if isinstance(item[0], torch.Tensor):
                            curr_batch.append([item[idx] for idx in partition])
                        else:
                            curr_batch.append([item[idx] for idx in partition])
                    elif item is None:
                        curr_batch.append(None)
                    else:
                        raise ValueError(f"Unsupported item type: {type(item)}")
                microbatches.append(curr_batch)
                if (
                    sum(curr_batch["prompt_lengths"])
                    + sum(curr_batch["response_lengths"])
                    > max_tokens_per_mbs
                ):
                    valid_max_token = 0
                    # print(
                    #     "[Warning] get_iterator_dynamic: "
                    #     f"max len > max_tokens_per_mbs in iterator batch! "
                    #     f"prompt_lengths: {curr_batch['prompt_lengths'].tolist()}, "
                    #     f"response_lengths: {curr_batch['response_lengths'].tolist()}, "
                    #     f"max_tokens_per_mbs: {max_tokens_per_mbs}"
                    # )
                    break
            valid_max_token = torch.tensor([valid_max_token], device=collective_device)
            dist.all_reduce(valid_max_token, op=dist.ReduceOp.MIN, group=dp_group)
            valid_max_token = valid_max_token.cpu().item()
            if valid_max_token == 0:
                num_micro_batches += 1
    n_micro_batch = len(microbatches)
    return itertools.chain(microbatches), partitions, n_micro_batch


def split_dynamic_batch_size(
    batch: "DynamicActorBatch | dict[str, torch.Tensor]",
    cp_world_size: int,
    vpp_world_size: Optional[int],
    max_tokens_per_mbs: int,
    microbatch_group_size_per_vp_stage: int,
    seq_len_effective: Optional[torch.Tensor] = None,
) -> tuple[Iterator, int, int, list[list[int]]]:
    """Split a global batch using dynamic batch sizing."""
    max_tokens_per_mbs = max_tokens_per_mbs * cp_world_size
    vpp_size = vpp_world_size
    if vpp_size is not None and vpp_size > 1:
        microbatch_group_size_per_vp_stage = microbatch_group_size_per_vp_stage
        data_iter, indices, n_micro_batch = get_iterator_dynamic(
            batch,
            num_batches_divided_by=microbatch_group_size_per_vp_stage,
            max_tokens_per_mbs=max_tokens_per_mbs,
            seq_len_effective=seq_len_effective,
        )
        assert n_micro_batch % microbatch_group_size_per_vp_stage == 0, (
            f"micro_batches {data_iter} must be divisible by microbatch_group_size_per_vp_stage {microbatch_group_size_per_vp_stage} for megatron backend"
        )
    else:
        data_iter, indices, n_micro_batch = get_iterator_dynamic(
            batch,
            max_tokens_per_mbs=max_tokens_per_mbs,
            seq_len_effective=seq_len_effective,
        )
    total_seqlen = max_tokens_per_mbs
    return data_iter, total_seqlen, n_micro_batch, indices


def get_reverse_idx(idx_map):
    """
    Build the inverse of an index mapping.

    Args:
        idx_map (Sequence[int]): Sequence where idx_map[i] = j.

    Returns:
        List[int]: Inverse mapping list such that output[j] = i for each i.
    """
    reverse_idx_map = [0] * len(idx_map)

    for i, idx in enumerate(idx_map):
        reverse_idx_map[idx] = i

    return reverse_idx_map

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

import copy
import os
import pickle
import sys
import time
from collections import UserDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, fields, is_dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ContextManager,
    Optional,
    Sequence,
    Union,
)

import numpy as np
import torch
import torch.distributed
from torch.distributed import ProcessGroup, ReduceOp
from typing_extensions import Self

from rlinf.scheduler import Tracer, Worker
from rlinf.utils.timers import NamedTimer

if TYPE_CHECKING:
    from rlinf.data.schema.actor_batch import DynamicActorBatch
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult


class _LazyParallelState:
    """Resolve ``megatron.core.parallel_state`` on first use.

    Importing ``megatron.core`` initializes CUDA, so importing it here would
    create a CUDA context in every process that merely imports this module --
    including CPU-only workers, which afterwards cannot safely fork a child
    (the child inherits an unusable context and aborts when it frees any
    ``torch.cuda`` object). Both the embodied and reasoning stacks import this
    module, so the deferral keeps Megatron out of processes that never train.
    """

    _module: Optional[Any] = None

    def __getattr__(self, name: str) -> Any:
        """Forward attribute access to the real module, importing it once."""
        if _LazyParallelState._module is None:
            from megatron.core import parallel_state as megatron_parallel_state

            _LazyParallelState._module = megatron_parallel_state
        return getattr(_LazyParallelState._module, name)


parallel_state = _LazyParallelState()


def _all_to_all_pickled(
    outgoing: list[list],
    dp_group: ProcessGroup,
) -> tuple[list, int]:
    """Exchange variable-sized Python payloads across ``dp_group`` via byte all-to-all.

    Returns:
        ``(incoming_items, local_sent_bytes)`` where ``local_sent_bytes`` is the
        total serialized payload size sent by this rank to remote DP peers.
    """
    payloads = [pickle.dumps(items, protocol=5) if items else b"" for items in outgoing]
    device = (
        "cpu"
        if torch.distributed.get_backend(dp_group) == "gloo"
        else Worker.torch_platform.current_device()
    )
    send_sizes = torch.tensor(
        [len(data) for data in payloads], dtype=torch.int64, device=device
    )
    recv_sizes = torch.empty_like(send_sizes)
    torch.distributed.all_to_all_single(recv_sizes, send_sizes, group=dp_group)
    send_counts, recv_counts = send_sizes.cpu().tolist(), recv_sizes.cpu().tolist()
    local_sent_bytes = sum(send_counts)
    data = bytearray(b"".join(payloads))
    send = (
        torch.frombuffer(data, dtype=torch.uint8).to(device)
        if data
        else torch.empty(0, dtype=torch.uint8, device=device)
    )
    recv = torch.empty(sum(recv_counts), dtype=torch.uint8, device=device)
    torch.distributed.all_to_all_single(
        recv, send, recv_counts, send_counts, group=dp_group
    )
    received = recv.cpu().numpy().tobytes()
    incoming: list = []
    offset = 0
    for size in recv_counts:
        if size:
            incoming.extend(pickle.loads(received[offset : offset + size]))
        offset += size
    return incoming, local_sent_bytes


@dataclass(frozen=True)
class DynamicDPBalancePlan:
    """Routing plan and imbalance statistics for row-level DP balancing."""

    did_rebalance: bool
    orig_num_rows: int
    orig_real_indices: list[int]
    partitions: list[list[int]]
    origin_rank: list[int]
    origin_local_idx: list[int]
    all_rows_real: bool = True
    metrics: dict[str, float] = field(default_factory=dict)


def compute_dp_balance_metrics(
    costs_by_rank: Sequence[Sequence[int]],
    seqlens_by_rank: Sequence[Sequence[int]],
    partitions: Sequence[Sequence[int]],
) -> dict[str, float]:
    """Compute before/after DP FLOP and sequence-length balance statistics."""
    world_size = len(costs_by_rank)
    if world_size == 0:
        return {}
    all_costs = [c for rank_costs in costs_by_rank for c in rank_costs]
    all_seqlens = [s for rank_lens in seqlens_by_rank for s in rank_lens]
    total_real = len(all_costs)
    if total_real == 0:
        return {}

    flops_before = [sum(c) for c in costs_by_rank]
    flops_after = [sum(all_costs[i] for i in part) for part in partitions]
    tokens_before = [sum(s) for s in seqlens_by_rank]
    tokens_after = [sum(all_seqlens[i] for i in part) for part in partitions]

    mean_flops = sum(flops_before) / world_size
    mean_tokens = sum(tokens_before) / world_size

    stayed = 0
    start = 0
    for rank_idx, rank_costs in enumerate(costs_by_rank):
        end = start + len(rank_costs)
        stayed += sum(1 for gidx in partitions[rank_idx] if start <= gidx < end)
        start = end

    return {
        "flop_max_over_mean_before": (
            max(flops_before) / mean_flops if mean_flops > 0 else 1.0
        ),
        "flop_max_over_mean_after": (
            max(flops_after) / mean_flops if mean_flops > 0 else 1.0
        ),
        "seqlen_max_over_mean_before": (
            max(tokens_before) / mean_tokens if mean_tokens > 0 else 1.0
        ),
        "seqlen_max_over_mean_after": (
            max(tokens_after) / mean_tokens if mean_tokens > 0 else 1.0
        ),
        "seqlen_minmax_diff_before": float(max(tokens_before) - min(tokens_before)),
        "seqlen_minmax_diff_after": float(max(tokens_after) - min(tokens_after)),
        "migrated_row_ratio": 1.0 - (stayed / total_real),
    }


def balance_rollout_groups(
    results: list["DynamicRolloutResult"],
    dp_group: ProcessGroup,
    *,
    balance_by_flops: bool = True,
    flop_hidden_coeff: int | None = None,
) -> list["DynamicRolloutResult"]:
    """Redistribute complete, real-length question groups before model broadcast.

    Only group costs and byte counts are gathered. Local groups stay on their
    owner; remote groups travel once in variable-sized all-to-all byte buffers.

    Args:
        results: Complete CPU question groups received by this DP data-I/O rank.
            Counts may differ by rank; the global count must be divisible by
            the DP world size and provide at least one group per rank.
        dp_group: Process group connecting the DP data-I/O ranks.
        balance_by_flops: When True (default), weight each sequence by linear +
            quadratic attention FLOP proxy (``a * S + S^2``) so long-context
            attention compute is balanced across DP ranks instead of token sum alone.
        flop_hidden_coeff: Optional linear-to-quadratic crossover coefficient ``a``.
            Defaults to ``DEFAULT_FLOP_HIDDEN_COEFF`` (24576, matching veRL).

    Returns:
        The complete groups assigned to this rank, in partition order.
    """
    from rlinf.utils.data_iter_utils import (
        DEFAULT_FLOP_HIDDEN_COEFF,
        estimate_sequence_flop_cost,
        get_seqlen_balanced_partitions,
    )

    world_size = torch.distributed.get_world_size(dp_group)
    rank = torch.distributed.get_rank(dp_group)
    if world_size == 1:
        return results
    if balance_by_flops:
        coeff = (
            DEFAULT_FLOP_HIDDEN_COEFF
            if flop_hidden_coeff is None
            else int(flop_hidden_coeff)
        )
        local_costs = [
            sum(
                estimate_sequence_flop_cost(len(seq), hidden_coeff=coeff)
                for seq in result.input_ids
            )
            for result in results
        ]
    else:
        local_costs = [sum(map(len, result.input_ids)) for result in results]
    costs = [None] * world_size
    torch.distributed.all_gather_object(costs, local_costs, group=dp_group)
    all_costs = sum(costs, [])
    if len(all_costs) % world_size == 0:
        partitions = get_seqlen_balanced_partitions(
            all_costs, k_partitions=world_size, equal_size=True
        )
    else:
        # Greedy LPT with guaranteed non-empty partitions when group count is not
        # divisible by DP world size (e.g. 16 groups across 6 DP ranks).
        if len(all_costs) < world_size:
            raise ValueError(
                f"Cannot balance {len(all_costs)} groups across {world_size} DP ranks"
            )
        order = sorted(range(len(all_costs)), key=lambda i: (-all_costs[i], i))
        partitions = [[] for _ in range(world_size)]
        loads = [0] * world_size
        # Seed every partition with one of the heaviest groups so none is empty.
        for rank_idx, item_idx in enumerate(order[:world_size]):
            partitions[rank_idx].append(item_idx)
            loads[rank_idx] += all_costs[item_idx]
        for item_idx in order[world_size:]:
            target = min(
                range(world_size), key=lambda r: (loads[r], len(partitions[r]), r)
            )
            partitions[target].append(item_idx)
            loads[target] += all_costs[item_idx]
        partitions = [sorted(part) for part in partitions]
    start_idx = sum(len(rank_costs) for rank_costs in costs[:rank])
    destination = {
        idx: target for target, part in enumerate(partitions) for idx in part
    }
    outgoing = [[] for _ in range(world_size)]
    owned = {}
    for i, result in enumerate(results):
        idx = start_idx + i
        target = destination[idx]
        if target == rank:
            owned[idx] = result
        else:
            outgoing[target].append((idx, result))
    incoming, _ = _all_to_all_pickled(outgoing, dp_group)
    owned.update(incoming)
    return [owned[idx] for idx in partitions[rank]]


def balance_dynamic_actor_batch(
    batch: "DynamicActorBatch",
    dp_group: ProcessGroup,
    *,
    balance_by_flops: bool = True,
    flop_hidden_coeff: int | None = None,
    equal_size: bool = False,
    divisor: int = 1,
    min_row_len: int = 1,
    pad_rows: bool = True,
    return_plan: bool = False,
) -> "DynamicActorBatch | tuple[DynamicActorBatch, DynamicDPBalancePlan]":
    """Redistribute individual real sequence rows across DP ranks by FLOP load.

    Used both after group-level advantage computation (in ``run_training``) and
    around forward-only logprob passes (in ``run_inference``, paired with
    :func:`unbalance_dynamic_row_tensors`). Only real rows (``_is_real_row != 0``
    if present, else all rows) participate in balancing; local rows remain in
    place without serialization while remote rows travel once in variable-sized
    all-to-all byte buffers. When ``pad_rows`` is True, the balanced batches are
    padded to a uniform row count divisible by ``divisor`` with zero-loss dummy
    rows.
    """
    from rlinf.data.schema.actor_batch import pad_actor_batch_rows
    from rlinf.utils.data_iter_utils import (
        DEFAULT_FLOP_HIDDEN_COEFF,
        estimate_sequence_flop_cost,
        get_seqlen_balanced_partitions,
    )

    world_size = torch.distributed.get_world_size(dp_group)
    rank = torch.distributed.get_rank(dp_group)
    start_time = time.perf_counter()
    num_rows = len(batch["input_ids"])
    is_real = batch.get("_is_real_row")
    if is_real is not None:
        real_indices = [i for i, flag in enumerate(is_real.tolist()) if int(flag) != 0]
    else:
        real_indices = list(range(num_rows))
    local_all_real = len(real_indices) == num_rows

    if world_size <= 1:
        if return_plan:
            noop_plan = DynamicDPBalancePlan(
                did_rebalance=False,
                orig_num_rows=num_rows,
                orig_real_indices=real_indices,
                partitions=[list(range(len(real_indices)))],
                origin_rank=[0] * len(real_indices),
                origin_local_idx=list(range(len(real_indices))),
                all_rows_real=local_all_real,
                metrics={},
            )
            return batch, noop_plan
        return batch

    local_seqlens = [len(batch["input_ids"][i]) for i in real_indices]
    if balance_by_flops:
        coeff = (
            DEFAULT_FLOP_HIDDEN_COEFF
            if flop_hidden_coeff is None
            else int(flop_hidden_coeff)
        )
        local_costs = [
            estimate_sequence_flop_cost(seqlen, hidden_coeff=coeff)
            for seqlen in local_seqlens
        ]
    else:
        local_costs = list(local_seqlens)

    gathered: list[tuple[list[int], list[int], bool] | None] = [None] * world_size
    torch.distributed.all_gather_object(
        gathered, (local_costs, local_seqlens, local_all_real), group=dp_group
    )
    costs = [item[0] for item in gathered]
    seqlens = [item[1] for item in gathered]
    all_rows_real = all(item[2] for item in gathered)
    all_costs = sum(costs, [])
    total_real = len(all_costs)
    origin_rank = [
        r for r, rank_costs in enumerate(costs) for _ in range(len(rank_costs))
    ]
    origin_local_idx = [pos for rank_costs in costs for pos in range(len(rank_costs))]
    if total_real < world_size:
        if return_plan:
            identity_partitions: list[list[int]] = []
            offset = 0
            for rank_costs in costs:
                identity_partitions.append(
                    list(range(offset, offset + len(rank_costs)))
                )
                offset += len(rank_costs)
            noop_metrics = compute_dp_balance_metrics(
                costs, seqlens, identity_partitions
            )
            noop_metrics["migrated_mb"] = 0.0
            noop_metrics["balance_time_s"] = 0.0
            noop_plan = DynamicDPBalancePlan(
                did_rebalance=False,
                orig_num_rows=num_rows,
                orig_real_indices=real_indices,
                partitions=identity_partitions,
                origin_rank=origin_rank,
                origin_local_idx=origin_local_idx,
                all_rows_real=all_rows_real,
                metrics=noop_metrics,
            )
            return batch, noop_plan
        return batch

    avg_cost = sum(all_costs) / world_size
    base, rem = divmod(total_real, world_size)
    max_cap = (total_real + world_size - 1) // world_size
    # Locality-preserving donor-recipient FLOP balancing:
    # keep each rank's own rows in place and balance FLOPs via capped moves
    # and 1-for-1 swaps, cutting multimodal all-to-all migration ~4-6x vs
    # global LPT for both equal_size=True (exact base/base+1 counts) and
    # equal_size=False (capped max_cap). Falls back to LPT + optimal
    # partition permutation if residual imbalance exceeds 2%.
    caps = (
        [base + (1 if r < rem else 0) for r in range(world_size)]
        if equal_size
        else [max_cap] * world_size
    )
    partitions = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for idx in range(total_real):
        r0 = origin_rank[idx]
        partitions[r0].append(idx)
        loads[r0] += all_costs[idx]
    # Satisfy per-rank row caps before FLOP balancing. When equal_size=True,
    # sum(caps) == total_real so every rank reaches exact target count caps[r].
    for r in range(world_size):
        while len(partitions[r]) > caps[r]:
            rec = min(
                (d for d in range(world_size) if len(partitions[d]) < caps[d]),
                key=lambda d: (loads[d], len(partitions[d]), d),
            )
            row = max(partitions[r], key=lambda idx: (all_costs[idx], -idx))
            partitions[r].remove(row)
            loads[r] -= all_costs[row]
            partitions[rec].append(row)
            loads[rec] += all_costs[row]
    if not equal_size:
        for r in range(world_size):
            if not partitions[r]:
                donor = max(
                    (d for d in range(world_size) if len(partitions[d]) > 1),
                    key=lambda d: (loads[d], -d),
                )
                row = min(partitions[donor], key=lambda idx: (all_costs[idx], idx))
                partitions[donor].remove(row)
                loads[donor] -= all_costs[row]
                partitions[r].append(row)
                loads[r] += all_costs[row]
    for _ in range(total_real * 4):
        r_max = max(range(world_size), key=lambda r: (loads[r], -r))
        r_min = min(range(world_size), key=lambda r: (loads[r], r))
        if avg_cost <= 0 or loads[r_max] <= avg_cost * 1.008:
            break
        improved = False
        best_move = None
        best_move_max = loads[r_max]
        if (
            not equal_size
            and len(partitions[r_max]) > 1
            and len(partitions[r_min]) < max_cap
        ):
            cand = min(
                partitions[r_max],
                key=lambda idx: (
                    max(
                        loads[r_max] - all_costs[idx],
                        loads[r_min] + all_costs[idx],
                    ),
                    idx,
                ),
            )
            c = all_costs[cand]
            nm = max(loads[r_max] - c, loads[r_min] + c)
            if nm < best_move_max:
                best_move_max = nm
                best_move = cand
        best_swap = None
        best_swap_max = loads[r_max]
        for a in partitions[r_max]:
            ca = all_costs[a]
            for b in partitions[r_min]:
                cb = all_costs[b]
                if ca <= cb:
                    continue
                nm = max(loads[r_max] - ca + cb, loads[r_min] - cb + ca)
                if nm < best_swap_max:
                    best_swap_max = nm
                    best_swap = (a, b)
        if best_move is not None and (
            best_swap is None or best_move_max <= best_swap_max
        ):
            c = all_costs[best_move]
            partitions[r_max].remove(best_move)
            loads[r_max] -= c
            partitions[r_min].append(best_move)
            loads[r_min] += c
            improved = True
        elif best_swap is not None:
            a, b = best_swap
            partitions[r_max].remove(a)
            partitions[r_min].remove(b)
            partitions[r_max].append(b)
            partitions[r_min].append(a)
            loads[r_max] += all_costs[b] - all_costs[a]
            loads[r_min] += all_costs[a] - all_costs[b]
            improved = True
        else:
            best_any = None
            best_any_max = loads[r_max]
            for r_other in range(world_size):
                if r_other == r_max or loads[r_other] >= avg_cost:
                    continue
                for a in partitions[r_max]:
                    ca = all_costs[a]
                    for b in partitions[r_other]:
                        cb = all_costs[b]
                        if ca <= cb:
                            continue
                        nm = max(
                            loads[r_max] - ca + cb,
                            loads[r_other] - cb + ca,
                        )
                        if nm < best_any_max:
                            best_any_max = nm
                            best_any = (r_other, a, b)
            if best_any is not None:
                r_other, a, b = best_any
                partitions[r_max].remove(a)
                partitions[r_other].remove(b)
                partitions[r_max].append(b)
                partitions[r_other].append(a)
                loads[r_max] += all_costs[b] - all_costs[a]
                loads[r_other] += all_costs[a] - all_costs[b]
                improved = True
        if not improved:
            break
    if avg_cost > 0 and max(loads) > avg_cost * 1.02:
        # Fallback to global LPT + locality-maximizing partition permutation,
        # adopted only when it materially improves max load over local swaps.
        local_max_load = max(loads)
        if equal_size and total_real % world_size == 0:
            fb_partitions = get_seqlen_balanced_partitions(
                all_costs, k_partitions=world_size, equal_size=True
            )
        elif equal_size:
            order = sorted(range(total_real), key=lambda i: (-all_costs[i], i))
            fb_partitions = [[] for _ in range(world_size)]
            fb_loads = [0] * world_size
            for item_idx in order:
                target = min(
                    (r for r in range(world_size) if len(fb_partitions[r]) < caps[r]),
                    key=lambda r: (fb_loads[r], len(fb_partitions[r]), r),
                )
                fb_partitions[target].append(item_idx)
                fb_loads[target] += all_costs[item_idx]
        else:
            order = sorted(range(total_real), key=lambda i: (-all_costs[i], i))
            fb_partitions = [[] for _ in range(world_size)]
            fb_loads = [0] * world_size
            for rank_idx, item_idx in enumerate(order[:world_size]):
                fb_partitions[rank_idx].append(item_idx)
                fb_loads[rank_idx] += all_costs[item_idx]
            for item_idx in order[world_size:]:
                target = min(
                    range(world_size),
                    key=lambda r: (fb_loads[r], len(fb_partitions[r]), r),
                )
                fb_partitions[target].append(item_idx)
                fb_loads[target] += all_costs[item_idx]
        fb_max_load = max(sum(all_costs[i] for i in part) for part in fb_partitions)
        if fb_max_load < local_max_load * 0.985:
            all_seqlens = sum(seqlens, [])
            overlap = [[0] * world_size for _ in range(world_size)]
            for p_idx, part in enumerate(fb_partitions):
                for gidx in part:
                    overlap[p_idx][origin_rank[gidx]] += all_seqlens[gidx]
            try:
                from scipy.optimize import linear_sum_assignment

                row_ind, col_ind = linear_sum_assignment(
                    [[-v for v in row] for row in overlap]
                )
                permuted = [[] for _ in range(world_size)]
                for p_idx, r_idx in zip(
                    row_ind.tolist(), col_ind.tolist(), strict=True
                ):
                    permuted[r_idx] = fb_partitions[p_idx]
                fb_partitions = permuted
            except Exception:
                pass
            partitions = fb_partitions
    partitions = [sorted(part) for part in partitions]

    start_idx = sum(len(rank_costs) for rank_costs in costs[:rank])
    destination = {
        idx: target for target, part in enumerate(partitions) for idx in part
    }

    list_keys = [
        k for k, v in batch.items() if isinstance(v, list) and len(v) == num_rows
    ]
    tensor_keys = [
        k
        for k, v in batch.items()
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == num_rows
    ]
    static_keys = [
        k for k in batch.keys() if k not in list_keys and k not in tensor_keys
    ]

    def _extract_row(row_idx: int) -> dict:
        row = {k: batch[k][row_idx] for k in list_keys}
        for k in tensor_keys:
            row[k] = batch[k][row_idx]
        return row

    outgoing = [[] for _ in range(world_size)]
    owned: dict[int, dict] = {}
    for local_pos, orig_idx in enumerate(real_indices):
        gidx = start_idx + local_pos
        target = destination[gidx]
        row = _extract_row(orig_idx)
        if target == rank:
            owned[gidx] = row
        else:
            outgoing[target].append((gidx, row))

    incoming, local_sent_bytes = _all_to_all_pickled(outgoing, dp_group)
    owned.update(incoming)

    ordered = [owned[idx] for idx in partitions[rank]]
    balanced: DynamicActorBatch = {}
    # Preserve optional list keys (e.g. multi_modal_inputs) when only a subset
    # of DP ranks carry images.
    all_list_keys = list(list_keys)
    for row in ordered:
        for k in row.keys():
            if k not in all_list_keys and k not in tensor_keys:
                all_list_keys.append(k)
    for k in all_list_keys:
        vals = [row.get(k) for row in ordered]
        if k == "multi_modal_inputs" and all(v is None for v in vals):
            continue
        balanced[k] = vals
    for k in tensor_keys:
        balanced[k] = torch.stack([row[k] for row in ordered], dim=0)
    for k in static_keys:
        balanced[k] = batch[k]

    if pad_rows:
        device = (
            "cpu"
            if torch.distributed.get_backend(dp_group) == "gloo"
            else Worker.torch_platform.current_device()
        )
        balanced = pad_actor_batch_rows(
            balanced,
            max(1, int(divisor)),
            dp_group,
            device,
            min_row_len=min_row_len,
        )

    if return_plan:
        local_elapsed_s = time.perf_counter() - start_time
        comm_stats: list[tuple[int, float] | None] = [None] * world_size
        torch.distributed.all_gather_object(
            comm_stats, (local_sent_bytes, local_elapsed_s), group=dp_group
        )
        metrics = compute_dp_balance_metrics(costs, seqlens, partitions)
        metrics["migrated_mb"] = sum(item[0] for item in comm_stats) / (1024.0 * 1024.0)
        metrics["balance_time_s"] = max(item[1] for item in comm_stats)
        plan = DynamicDPBalancePlan(
            did_rebalance=True,
            orig_num_rows=num_rows,
            orig_real_indices=real_indices,
            partitions=partitions,
            origin_rank=origin_rank,
            origin_local_idx=origin_local_idx,
            all_rows_real=all_rows_real,
            metrics=metrics,
        )
        return balanced, plan
    return balanced


def unbalance_dynamic_row_tensors(
    rows: list[torch.Tensor],
    plan: DynamicDPBalancePlan,
    dp_group: ProcessGroup,
) -> list[torch.Tensor]:
    """Restore per-row forward outputs back to their pre-balance DP rank and order.

    Inverse of :func:`balance_dynamic_actor_batch` for lightweight 1D outputs
    such as ``recomputed_logprobs`` or ``ref_logprobs``: only migrated output
    tensors cross DP ranks; rows that stayed local are returned without copying.
    Requires all pre-balance input rows to be real (no dummy rows), which is
    validated symmetrically across DP ranks before any collective.
    """
    if not plan.all_rows_real:
        raise ValueError(
            "unbalance_dynamic_row_tensors requires all pre-balance rows to be "
            "real (no dummy padding rows in the original batch)."
        )
    if not plan.did_rebalance:
        return rows
    world_size = torch.distributed.get_world_size(dp_group)
    rank = torch.distributed.get_rank(dp_group)
    if world_size <= 1:
        return rows

    assigned = plan.partitions[rank]
    if len(rows) < len(assigned):
        raise ValueError(
            f"Expected at least {len(assigned)} balanced row outputs on DP rank {rank}, "
            f"got {len(rows)}"
        )

    outgoing: list[list[tuple[int, torch.Tensor]]] = [[] for _ in range(world_size)]
    owned: dict[int, torch.Tensor] = {}
    for local_pos, gidx in enumerate(assigned):
        row = rows[local_pos]
        dst = plan.origin_rank[gidx]
        dst_pos = plan.origin_local_idx[gidx]
        if dst == rank:
            owned[dst_pos] = row
        else:
            payload = row.detach().cpu() if torch.is_tensor(row) else row
            outgoing[dst].append((dst_pos, payload))

    incoming, _ = _all_to_all_pickled(outgoing, dp_group)
    owned.update(incoming)

    expected_real = len(plan.orig_real_indices)
    if len(owned) != expected_real:
        raise RuntimeError(
            f"DP unbalance on rank {rank} recovered {len(owned)} rows, "
            f"expected {expected_real}"
        )
    return [owned[pos] for pos in range(expected_real)]


def receive_balanced_groups(
    receive: Callable[[], "DynamicRolloutResult"],
    count: int,
    *,
    is_local: bool,
    source_rank: Optional[int],
    dp_group: Optional[ProcessGroup],
    balance: bool,
    flop_hidden_coeff: Optional[int] = None,
    timer_ctx: Optional[Callable[[str], ContextManager]] = None,
    timer_name: str = "group_dp_balance",
) -> list["DynamicRolloutResult"]:
    """Receive one step's groups on this DP rank, tag ``source_dp``, and optionally balance.

    When ``is_local`` is True, distributed ``source_dp`` tagging and DP
    balancing are skipped (``source_rank`` and ``dp_group`` are unused).
    ``timer_ctx``, when given, wraps ``balance_rollout_groups`` under
    ``timer_name``.
    """
    results = [receive() for _ in range(count)]
    if not is_local:
        for result in results:
            result.extra_fields_train["source_dp"] = [source_rank] * result.num_sequence
        if balance:
            ctx = timer_ctx(timer_name) if timer_ctx is not None else nullcontext()
            with ctx:
                results = balance_rollout_groups(
                    results, dp_group, flop_hidden_coeff=flop_hidden_coeff
                )
    return results


def compute_rollout_metrics_dynamic(
    rollout_batch: "DynamicActorBatch",
    max_prompt_len: int,
    response_len: int,
    data_parallel_group: Optional[ProcessGroup] = None,
    use_critic: bool = False,
):
    """Compute rollout metrics for dynamic multi-turn scenarios.

    Key features:
    - Reward scores computed at TRAJECTORY level (not turn level)
    - Uses idx_to_traj to map turns to trajectories
    - Aggregates turn rewards to trajectory level before averaging
    - Supports tool call metrics, eval metrics, and MAS turn metrics

    Args:
        rollout_batch: Batch containing turn-level data with idx_to_traj mapping
        max_prompt_len: Maximum prompt length
        response_len: Response length
        data_parallel_group: Data parallel group for distributed training
        use_critic: Whether using critic (unused)

    Returns:
        Tuple of (rollout_metrics dict, total_prompt_lengths tensor, total_decode_lengths tensor)
    """
    device = Worker.torch_platform.current_device()

    # Extract basic tensors
    advantages = (
        torch.cat(rollout_batch["advantages"]).to(device=device)
        if rollout_batch["advantages"]
        else torch.empty(0, dtype=torch.float32, device=device)
    )
    mask = (
        torch.cat(rollout_batch["response_mask"]).to(device=device)
        if rollout_batch["response_mask"]
        else torch.empty(0, dtype=torch.bool, device=device)
    )
    prompt_lengths = rollout_batch["prompt_lengths"].clone().to(device=device)
    response_lengths = rollout_batch["response_lengths"].clone().to(device=device)
    reward_scores = rollout_batch["rewards"].clone().to(device=device)
    is_end = rollout_batch["is_end"].clone().float().to(device=device)
    idx_to_traj = rollout_batch["idx_to_traj"]
    num_trajectories = max(idx_to_traj) + 1 if idx_to_traj else 0
    num_seq = prompt_lengths.numel()

    dp_world_size = torch.distributed.get_world_size(data_parallel_group)

    # Gather prompt/response lengths across DPs
    prompt_lengths_list: list[list[int]] = [None for _ in range(dp_world_size)]
    decode_lengths_list: list[list[int]] = [None for _ in range(dp_world_size)]
    torch.distributed.all_gather_object(
        prompt_lengths_list, prompt_lengths.tolist(), group=data_parallel_group
    )
    torch.distributed.all_gather_object(
        decode_lengths_list, response_lengths.tolist(), group=data_parallel_group
    )

    total_prompt_lengths = torch.tensor(sum(prompt_lengths_list, []), device=device)
    total_decode_lengths = torch.tensor(sum(decode_lengths_list, []), device=device)

    # Compute trajectory-level rewards
    trajectory_rewards = torch.zeros(
        num_trajectories, dtype=reward_scores.dtype, device=device
    )
    trajectory_counts = torch.zeros(num_trajectories, dtype=torch.long, device=device)
    for turn_idx, traj_idx in enumerate(idx_to_traj):
        trajectory_rewards[traj_idx] += reward_scores[turn_idx]
        trajectory_counts[traj_idx] += 1
    trajectory_rewards = trajectory_rewards / trajectory_counts.clamp(min=1).float()

    # Compute local sums
    sum_plen = prompt_lengths.sum().detach().item()
    sum_rlen = response_lengths.sum().detach().item()
    sum_turn_rewards = reward_scores.sum().detach().item()
    sum_traj_rewards = trajectory_rewards.sum().detach().item()
    sum_end = is_end.sum().detach().item()

    valid_adv = torch.masked_select(advantages, mask)
    n_valid_token = mask.sum().detach().item()
    sum_adv = valid_adv.to(torch.float64).sum().detach().item()

    # All-reduce basic metrics
    reduce_metrics = torch.as_tensor(
        [
            sum_plen,
            sum_rlen,
            sum_traj_rewards,
            sum_turn_rewards,
            sum_end,
            sum_adv,
            num_seq,
            n_valid_token,
            num_trajectories,
        ],
        device=device,
        dtype=torch.float32,
    )
    torch.distributed.all_reduce(
        reduce_metrics, torch.distributed.ReduceOp.SUM, group=data_parallel_group
    )
    (
        sum_plen,
        sum_rlen,
        sum_traj_rewards,
        sum_turn_rewards,
        sum_end,
        sum_adv,
        num_seq,
        n_valid_token,
        num_trajectories,
    ) = reduce_metrics.tolist()

    # All-reduce advantage min/max. Empty local batches contribute the
    # neutral value for a MAX reduction and still participate in the collective.
    if valid_adv.numel() > 0:
        adv_max = torch.max(valid_adv).detach().item()
        neg_adv_min = -torch.min(valid_adv).detach().item()
    else:
        adv_max = float("-inf")
        neg_adv_min = float("-inf")
    reduce_tensor = torch.as_tensor(
        [neg_adv_min, adv_max], device=device, dtype=torch.float32
    )
    torch.distributed.all_reduce(
        reduce_tensor, torch.distributed.ReduceOp.MAX, group=data_parallel_group
    )
    neg_adv_min, adv_max = reduce_tensor.tolist()
    adv_min = -neg_adv_min

    # All-reduce max lengths. Empty local batches contribute zero.
    # ``num_seq`` holds the reduced global count by this point, so the guard
    # must use the local tensor size instead.
    if prompt_lengths.numel() > 0:
        local_max_prompt = prompt_lengths.max().item()
        local_max_response = response_lengths.max().item()
        local_max_total = (prompt_lengths + response_lengths).max().item()
    else:
        local_max_prompt = local_max_response = local_max_total = 0
    max_length_metrics = torch.as_tensor(
        [local_max_prompt, local_max_response, local_max_total],
        device=device,
        dtype=torch.float32,
    )
    torch.distributed.all_reduce(
        max_length_metrics, torch.distributed.ReduceOp.MAX, group=data_parallel_group
    )
    global_max_prompt, global_max_response, global_max_total = (
        max_length_metrics.tolist()
    )

    # Build final metrics dict
    rollout_metrics = {
        "total_num_sequence": num_seq,
        "prompt_length": sum_plen / num_seq,
        "response_length": sum_rlen / num_seq,
        "total_length": (sum_plen + sum_rlen) / num_seq,
        "max_prompt_length": int(global_max_prompt),
        "max_response_length": int(global_max_response),
        "max_total_length": int(global_max_total),
        "reward_scores_traj": sum_traj_rewards / num_trajectories,
        "reward_scores_turn": sum_turn_rewards / num_seq,
        "avg_turns_per_traj": num_seq / num_trajectories,
        "fraction_of_samples_properly_ended": sum_end / num_seq,
        "advantages_mean": sum_adv / max(n_valid_token, 1),
        "advantages_max": adv_max,
        "advantages_min": adv_min,
    }
    return rollout_metrics, total_prompt_lengths, total_decode_lengths


def compute_rollout_metrics(
    rollout_batch: dict[str, torch.Tensor],
    max_prompt_len: int,
    response_len: int,
    data_parallel_group: Optional[ProcessGroup] = None,
    use_critic: bool = False,
):
    device = Worker.torch_platform.current_device()
    advantages = rollout_batch["advantages"].to(device=device)
    mask = rollout_batch["response_mask"][:, -response_len:].to(device=device)
    prompt_lengths = rollout_batch["prompt_lengths"].clone().to(device=device)
    response_lengths = rollout_batch["response_lengths"].clone().to(device=device)
    reward_scores = rollout_batch["rewards"].clone().to(device=device)
    is_end = rollout_batch["is_end"].clone().float().to(device=device)

    dp_world_size = torch.distributed.get_world_size(data_parallel_group)

    prompt_lengths_list: list[list[int]] = [None for _ in range(dp_world_size)]
    decode_lengths_list: list[list[int]] = [None for _ in range(dp_world_size)]
    torch.distributed.all_gather_object(
        prompt_lengths_list,
        prompt_lengths.tolist(),
        group=data_parallel_group,
    )
    torch.distributed.all_gather_object(
        decode_lengths_list,
        response_lengths.tolist(),
        group=data_parallel_group,
    )

    total_prompt_lengths = torch.tensor(sum(prompt_lengths_list, []), device="cpu")
    total_decode_lengths = torch.tensor(sum(decode_lengths_list, []), device="cpu")

    sum_plen = prompt_lengths.sum().detach().item()
    sum_rlen = response_lengths.sum().detach().item()
    sum_rewards = reward_scores.sum().detach().item()
    sum_end = is_end.sum().detach().item()

    if total_decode_lengths.numel() > 0:
        mean_rlen = total_decode_lengths.float().mean().detach().item()
        var_rlen = total_decode_lengths.float().var().detach().item()
        min_rlen, max_rlen = total_decode_lengths.float().aminmax()
        min_rlen, max_rlen = min_rlen.detach().item(), max_rlen.detach().item()
    else:
        mean_rlen = var_rlen = min_rlen = max_rlen = 0.0

    valid_adv = torch.masked_select(advantages, mask)
    n_valid_token = mask.sum().detach().item()
    sum_adv = valid_adv.to(torch.float64).sum().detach().item()

    num_seq = prompt_lengths.numel()
    reduce_metrics = torch.as_tensor(
        [sum_plen, sum_rlen, sum_rewards, sum_end, sum_adv, num_seq, n_valid_token],
        device=device,
        dtype=torch.float32,
    )

    torch.distributed.all_reduce(
        reduce_metrics,
        torch.distributed.ReduceOp.SUM,
        group=data_parallel_group,
    )

    sum_plen, sum_rlen, sum_rewards, sum_end, sum_adv, num_seq, n_valid_token = (
        reduce_metrics.tolist()
    )

    if valid_adv.numel() > 0:
        adv_max = torch.max(valid_adv).detach().item()
        neg_adv_min = -torch.min(valid_adv).detach().item()
    else:
        adv_max = float("-inf")
        neg_adv_min = float("-inf")
    reduce_tensor = torch.as_tensor(
        [neg_adv_min, adv_max],
        device=device,
        dtype=torch.float32,
    )
    torch.distributed.all_reduce(
        reduce_tensor,
        torch.distributed.ReduceOp.MAX,
        group=data_parallel_group,
    )
    neg_adv_min, adv_max = reduce_tensor.tolist()
    if n_valid_token > 0:
        adv_min = -neg_adv_min
    else:
        adv_min = 0.0
        adv_max = 0.0

    values_metrics = None
    if "values" in rollout_batch:
        values = rollout_batch["values"].float().to(device=device)
        values = torch.masked_select(values, mask)
        sum_values = values.to(torch.float64).sum().detach().item()
        n_values = values.numel()
        reduce_value_sum = torch.as_tensor(
            [sum_values, n_values],
            device=device,
            dtype=torch.float64,
        )
        torch.distributed.all_reduce(
            reduce_value_sum,
            op=torch.distributed.ReduceOp.SUM,
            group=data_parallel_group,
        )
        total_values_sum, total_values_count = reduce_value_sum.tolist()
        mean_value = (
            total_values_sum / total_values_count if total_values_count > 0 else 0.0
        )
        if n_values > 0:
            max_value = torch.max(values).detach().item()
            neg_min_value = -torch.min(values).detach().item()
        else:
            max_value = float("-inf")
            neg_min_value = float("-inf")
        reduce_value_tensor = torch.as_tensor(
            [neg_min_value, max_value],
            device=device,
            dtype=torch.float32,
        )
        torch.distributed.all_reduce(
            reduce_value_tensor,
            op=torch.distributed.ReduceOp.MAX,
            group=data_parallel_group,
        )
        neg_min_value, max_value = reduce_value_tensor.tolist()
        if total_values_count > 0:
            min_value = -neg_min_value
        else:
            min_value = 0.0
            max_value = 0.0

        values_metrics = {
            "values_mean": mean_value,
            "values_max": max_value,
            "values_min": min_value,
        }

    rollout_metrics = {
        "total_num_sequence": num_seq,
        "prompt_length": sum_plen / num_seq if num_seq > 0 else 0.0,
        "response_length": sum_rlen / num_seq if num_seq > 0 else 0.0,
        "average_response_length": mean_rlen,
        "variance_of_response_length": var_rlen,
        "max_of_response_length": max_rlen,
        "min_of_response_length": min_rlen,
        "total_length": (sum_plen + sum_rlen) / num_seq if num_seq > 0 else 0.0,
        "reward_scores": sum_rewards / num_seq if num_seq > 0 else 0.0,
        "fraction_of_samples_properly_ended": sum_end / num_seq if num_seq > 0 else 0.0,
        "advantages_mean": sum_adv / n_valid_token if n_valid_token > 0 else 0.0,
        "advantages_max": adv_max,
        "advantages_min": adv_min,
    }
    if values_metrics is not None:
        rollout_metrics.update(values_metrics)

    return rollout_metrics, total_prompt_lengths, total_decode_lengths


class RolloutDataBalance(UserDict):
    def __init__(
        self,
        dictionary_data: Optional[dict[str, torch.Tensor]] = None,
        ordered_keys_hint: Optional[list[str]] = None,
    ):
        super().__init__(dictionary_data if dictionary_data is not None else {})

        if ordered_keys_hint and self.data:
            self._ordered_keys = [k for k in ordered_keys_hint if k in self.data]
            if len(self._ordered_keys) != len(self.data) or not all(
                k in self.data for k in self._ordered_keys
            ):
                self._ordered_keys = sorted(self.data.keys())
        elif self.data:
            self._ordered_keys = sorted(self.data.keys())
        else:
            self._ordered_keys = []

    def __getitem__(self, key: Any) -> torch.Tensor:
        if isinstance(key, int):
            if not self._ordered_keys:
                raise IndexError(
                    f"RolloutDataBalance is empty or has no ordered keys for integer indexing. Data keys: {list(self.data.keys())}"
                )
            if 0 <= key < len(self._ordered_keys):
                actual_key = self._ordered_keys[key]
                if actual_key not in self.data:
                    raise KeyError(
                        f"Internal error: Key '{actual_key}' (from index {key}) not in data. Ordered: {self._ordered_keys}. Data: {list(self.data.keys())}"
                    )
                return self.data[actual_key]
            else:
                raise IndexError(
                    f"Integer index {key} out of range for {len(self._ordered_keys)} ordered keys. Ordered: {self._ordered_keys}"
                )
        return super().__getitem__(key)

    @classmethod
    def from_rollout_batches(
        cls: Self,
        rollout_batches: dict[str, torch.Tensor],
        dp_world_size: int,
        dp_rank: int,
        dp_group: Optional[ProcessGroup],
        partitioning_tool: Callable,
    ) -> Self:
        current_device = Worker.torch_platform.current_device()

        # 1. Get local sample count
        current_num_samples = 0
        if rollout_batches:
            first_tensor = next(iter(rollout_batches.values()))
            if isinstance(first_tensor, torch.Tensor) and first_tensor.numel() > 0:
                current_num_samples = first_tensor.size(0)

        # 2. Calculate local token counts
        local_token_counts = torch.zeros(
            current_num_samples, dtype=torch.int, device=current_device
        )
        if current_num_samples > 0 and "attention_mask" in rollout_batches:
            attn_mask = rollout_batches["attention_mask"]
            if (
                isinstance(attn_mask, torch.Tensor)
                and attn_mask.size(0) == current_num_samples
            ):
                local_token_counts = attn_mask.sum(dim=1).int()

        # 3. Gather global information: sample counts from each rank
        if dp_world_size > 1 and dp_group is not None:
            # Multi-rank case: use all_gather_object
            all_num_samples = [None] * dp_world_size
            torch.distributed.all_gather_object(
                all_num_samples, current_num_samples, group=dp_group
            )
        else:
            # Single-rank case:
            all_num_samples = [current_num_samples]

        all_num_samples = [
            int(num_samples) if num_samples is not None else 0
            for num_samples in all_num_samples
        ]

        global_total_samples = sum(all_num_samples)
        max_samples_rank = max(all_num_samples) if global_total_samples > 0 else 0

        # 4. Gather global token counts for all samples
        global_token_counts_list: list[int] = []
        all_ranks_local_token_counts_list: list[list[int]] = [
            [] for _ in range(dp_world_size)
        ]

        if global_total_samples > 0:
            padded_local_tokens = torch.zeros(
                max_samples_rank, dtype=torch.int, device=current_device
            )
            if local_token_counts.numel() > 0:
                padded_local_tokens[: local_token_counts.size(0)] = local_token_counts

            all_padded_tokens_t = [
                torch.empty_like(padded_local_tokens) for _ in range(dp_world_size)
            ]
            if dp_group and dp_world_size > 1:
                all_padded_tokens_t = [
                    torch.zeros(
                        max_samples_rank, dtype=torch.int, device=current_device
                    )
                    for _ in range(dp_world_size)
                ]
                torch.distributed.all_gather(
                    all_padded_tokens_t, padded_local_tokens, group=dp_group
                )
            else:
                all_padded_tokens_t = [padded_local_tokens]

            for i_rank in range(dp_world_size):
                num_s_rank = all_num_samples[i_rank]
                if num_s_rank > 0:
                    rank_tokens = all_padded_tokens_t[i_rank][:num_s_rank].tolist()
                    global_token_counts_list.extend(rank_tokens)
                    all_ranks_local_token_counts_list[i_rank] = rank_tokens

        # 5. Calculate global sample indices assigned to current rank
        my_assigned_global_indices: list[int] = []
        all_ranks_assigned_tokens_after_balance: list[int] = [
            0
        ] * dp_world_size  # For rank 0 to print summary

        if global_total_samples > 0:
            if not global_token_counts_list:
                global_token_counts_list = [1] * global_total_samples

            k_partitions = min(global_total_samples, dp_world_size)
            if k_partitions > 0 and len(global_token_counts_list) >= k_partitions:
                partitions_indices_all_ranks = partitioning_tool(
                    seqlen_list=global_token_counts_list,
                    k_partitions=k_partitions,
                    equal_size=True,
                )

                if dp_rank < k_partitions and dp_rank < len(
                    partitions_indices_all_ranks
                ):
                    my_assigned_global_indices = partitions_indices_all_ranks[dp_rank]

                if dp_group and dp_world_size > 1:
                    if dp_rank == 0:
                        for r_idx in range(k_partitions):
                            if r_idx < len(partitions_indices_all_ranks):
                                rank_indices = partitions_indices_all_ranks[r_idx]
                                all_ranks_assigned_tokens_after_balance[r_idx] = sum(
                                    global_token_counts_list[g_idx]
                                    for g_idx in rank_indices
                                )

        # 6. Get superset of all keys that appear on all DP ranks and sort them
        local_keys = set(rollout_batches.keys())
        all_keys_sets: list[Optional[set[str]]] = [None] * dp_world_size
        if dp_group and dp_world_size > 1:
            torch.distributed.all_gather_object(
                all_keys_sets, local_keys, group=dp_group
            )
        else:
            all_keys_sets = [local_keys]

        superset_keys = set().union(*(s for s in all_keys_sets if s is not None))
        final_ordered_keys = sorted(superset_keys)

        # 7. Gather all data from all ranks (CPU)
        payload_cpu = {
            k: v.cpu()
            for k, v in rollout_batches.items()
            if k in final_ordered_keys and isinstance(v, torch.Tensor)
        }
        all_payloads_cpu: list[Optional[dict[str, torch.Tensor]]] = [
            None
        ] * dp_world_size
        if dp_group and dp_world_size > 1:
            torch.distributed.all_gather_object(
                all_payloads_cpu, payload_cpu, group=dp_group
            )
            remove_len = len(all_payloads_cpu) % dp_world_size
            if remove_len > 0:
                all_payloads_cpu = all_payloads_cpu[:-remove_len]
        else:
            all_payloads_cpu = [payload_cpu]

        # 8. Rebuild global batch on CPU and record template specifications
        global_batch_cpu: dict[str, torch.Tensor] = {}
        template_specs: dict[str, dict[str, Any]] = {}
        if global_total_samples > 0:
            for key in final_ordered_keys:
                tensors_for_key = []
                for i_rank, rank_payload in enumerate(all_payloads_cpu):
                    if isinstance(rank_payload, dict) and all_num_samples[i_rank] > 0:
                        tensor = rank_payload.get(key)
                        if (
                            isinstance(tensor, torch.Tensor)
                            and tensor.numel() > 0
                            and tensor.size(0) == all_num_samples[i_rank]
                        ):
                            tensors_for_key.append(tensor)
                            if (
                                key not in template_specs
                            ):  # Store spec from first valid tensor
                                template_specs[key] = {
                                    "dtype": tensor.dtype,
                                    "shape_suffix": list(tensor.shape[1:]),
                                }

                if tensors_for_key:
                    try:
                        cat_tensor = torch.cat(tensors_for_key, dim=0)
                        global_batch_cpu[key] = cat_tensor
                        if (
                            key not in template_specs and cat_tensor.numel() > 0
                        ):  # Update spec if first was empty
                            template_specs[key] = {
                                "dtype": cat_tensor.dtype,
                                "shape_suffix": list(cat_tensor.shape[1:]),
                            }
                    except Exception:
                        pass

        # 9. Select data for current rank
        final_rank_data: dict[str, torch.Tensor] = {}

        def _create_empty_tensor_for_key(
            k: str, specs: dict[str, dict[str, Any]], dev: torch.device
        ) -> torch.Tensor:
            spec = specs.get(k)
            if spec:
                return torch.empty(
                    [0] + spec["shape_suffix"], dtype=spec["dtype"], device=dev
                )
            return torch.empty(0, dtype=torch.float32, device=dev)

        if my_assigned_global_indices:
            indices_cpu = torch.tensor(my_assigned_global_indices, dtype=torch.long)
            for key in final_ordered_keys:
                full_tensor = global_batch_cpu.get(key)
                if (
                    isinstance(full_tensor, torch.Tensor)
                    and full_tensor.numel() > 0
                    and full_tensor.size(0) == global_total_samples
                ):
                    try:
                        final_rank_data[key] = full_tensor.index_select(
                            0, indices_cpu
                        ).to(current_device)
                    except IndexError:
                        final_rank_data[key] = _create_empty_tensor_for_key(
                            key, template_specs, current_device
                        )
        else:
            for key in final_ordered_keys:
                final_rank_data[key] = _create_empty_tensor_for_key(
                    key, template_specs, current_device
                )

        return cls(final_rank_data, ordered_keys_hint=final_ordered_keys)

    def gather_and_balance_globally(self):
        global_rollout_batch = type(self)()

        for k, tensor in self.data.items():
            tensor = rebalance_nd_tensor(
                tensor, group=parallel_state.get_data_parallel_group()
            )
            global_rollout_batch[k] = tensor

        return global_rollout_batch

    def chunk(self, rank, split_size):
        chunked_rollout_batch = type(self)()

        batch_set = {tensor.size(0) for tensor in self.data.values()}
        assert len(batch_set) == 1, (
            "batch sizes are not the same across the rollout batch"
        )
        B = batch_set.pop()

        indices = torch.arange(B).tensor_split(split_size)[rank]

        for k in self.data:
            chunked_rollout_batch[k] = self.data[k][indices].clone()

        return chunked_rollout_batch


def rebalance_nd_tensor(tensor, group):
    """
    Takes tensors with variable leading sizes (at dim=0) and then stack them into a single tensor.

    NOTE: assumes all other (i.e., non-zero) dimensions are equal.
    """
    num_samples = torch.as_tensor(
        tensor.size(0), dtype=torch.int64, device=Worker.torch_platform.current_device()
    )
    batch_num_per_rank = torch.zeros(
        torch.distributed.get_world_size(group),
        dtype=torch.int64,
        device=Worker.torch_platform.current_device(),
    )
    torch.distributed.all_gather_into_tensor(
        batch_num_per_rank, num_samples, group=group
    )

    B = batch_num_per_rank.sum()
    other_dims = tensor.shape[1:]

    indices = batch_num_per_rank.cumsum(dim=0)
    output_tensor = torch.zeros(
        B,
        *other_dims,
        dtype=tensor.dtype,
        device=Worker.torch_platform.current_device(),
    )

    # tensor_split is a view we can copy into
    output_tensor.tensor_split(indices[0:-1].cpu())[
        torch.distributed.get_rank(group=group)
    ].copy_(tensor)
    torch.distributed.all_reduce(output_tensor, group=group)
    return output_tensor


def broadcast_tensor(
    tensor: Union[torch.Tensor, None],
    src,
    group,
    dtype: Union[torch.dtype, None] = None,
):
    """
    Broadcast a tensor from the source rank to every other rank in the given group.
    All the ranks that send or receive data must call this function.

    Parameters:
    - tensor: The tensor to be broadcasted (or None for non source ranks).
    - src: The rank of the source tensor.
    - group: The process group to use for the broadcast.
    - dtype: (Optional) The desired data type to cast the tensor before broadcasting.

    Returns:
    - The broadcasted tensor.
    """

    device = (
        "cpu"
        if torch.distributed.get_backend(group) == "gloo"
        else Worker.torch_platform.current_device()
    )
    if torch.distributed.get_rank() == src:
        tensor = tensor.to(device)
        if dtype:
            tensor = tensor.to(dtype)

        metadata = [tensor.dtype, tensor.shape]

        torch.distributed.broadcast_object_list(metadata, src, group)
        torch.distributed.broadcast(tensor, src, group)
    else:
        metadata = [None, None]
        torch.distributed.broadcast_object_list(metadata, src, group)

        dtype, input_shape = metadata
        tensor = torch.empty(input_shape, dtype=dtype, device=device)
        torch.distributed.broadcast(tensor, src, group)
    return tensor


def broadcast_tensor_within_mp(tensor, dtype=torch.float32):
    """helper function to broadcast within the model parallel group"""
    group = parallel_state.get_model_parallel_group()

    if torch.distributed.get_world_size(group) > 1:
        return broadcast_tensor(
            tensor, parallel_state.get_model_parallel_src_rank(), group, dtype=dtype
        )

    return tensor


def broadcast_tensor_within_pp(
    tensor: Union[torch.Tensor, None], dtype: torch.dtype = None, from_last: bool = True
):
    """
    tensor: Should be a valid tensor on src rank and None elsewhere
    dtype: no dtype means that the dtype is inferred
    from_last: True=broadcast from the last PP rank and False=broadcast from first PP rank (default=True)
    """
    if parallel_state.get_pipeline_model_parallel_world_size() > 1:
        return broadcast_tensor(
            tensor,
            parallel_state.get_pipeline_model_parallel_last_rank()
            if from_last
            else parallel_state.get_pipeline_model_parallel_first_rank(),
            parallel_state.get_pipeline_model_parallel_group(),
            dtype=dtype,
        )

    return tensor


def broadcast_tensor_within_dp(tensor: torch.Tensor, dtype: torch.dtype):
    if parallel_state.get_tensor_model_parallel_world_size() > 1:
        tensor = broadcast_tensor(
            tensor,
            parallel_state.get_tensor_model_parallel_src_rank(),
            parallel_state.get_tensor_model_parallel_group(),
            dtype,
        )
    return tensor


def gather_tensor(tensor, dst, group, dtype=None):
    """Gather any tensor to the dst rank from every other rank in the given group.
    All the ranks that send or receive data must call this function."""
    tensor = tensor.to(device=Worker.torch_platform.current_device(), dtype=dtype)
    if torch.distributed.get_rank() == dst:
        gather_list = [
            torch.empty_like(tensor)
            for _ in range(torch.distributed.get_world_size(group))
        ]
    else:
        gather_list = None

    torch.distributed.gather(tensor, gather_list=gather_list, dst=dst, group=group)
    return gather_list


def all_reduce_int(
    obj: int,
    op: ReduceOp = ReduceOp.MIN,
    group: ProcessGroup = None,
):
    obj_tensor = torch.tensor(
        [obj], dtype=torch.long, device=Worker.torch_platform.current_device()
    )
    torch.distributed.all_reduce(
        obj_tensor,
        op,
        group=group,
    )
    return obj_tensor.item()


def run_if_model_parallel_src(fn, *fn_args, **fn_kwargs):
    """This function is meant to wrap an arbitary function to only call the function
    if it's the model parallel src. So if we have DP=2, this function will be called
    only twice."""
    src_rank = parallel_state.get_model_parallel_src_rank()

    output = None
    if torch.distributed.get_rank() == src_rank:
        output = fn(*fn_args, **fn_kwargs)

    return output


def normalize_tensor(tensor, mask, group=None):
    """normalizes a tensor using global mean and std"""
    dtype = torch.float64
    tensor = tensor.to(dtype)
    tensor = tensor.to(Worker.torch_device_type)
    mask = mask.to(Worker.torch_device_type)

    tensor_global_mean, tensor_global_var = masked_global_mean_var(
        tensor, mask, group=group
    )
    tensor = (tensor - tensor_global_mean) * torch.rsqrt(tensor_global_var + 1e-5)
    return tensor.float()


@torch.no_grad()
def masked_normalization(
    x: torch.Tensor,
    mask: Optional[torch.BoolTensor] = None,
    dim: Optional[int | tuple[int, ...]] = None,
    inplace: Optional[bool] = False,
    unbiased: Optional[bool] = False,
    eps: Optional[float] = 1e-5,
    high_precision: Optional[bool] = True,
    all_reduce: Optional[bool] = True,
    group: Optional[ProcessGroup] = None,
):
    """Normalize x with a mask. Typically used in advantage normalization.

    Args:
        x (torch.Tensor):
            Tensor to be normalized.
        mask (torch.Tensor, optional):
            A mask with the same shape as x. Defaults to None.
        dim (int or tuple of ints, optional):
            Dimensions to be normalized. Defaults to None.
        inplace (bool, optional):
            Whether to perform in-place operation. Defaults to False.
        eps (torch.Tensor, optional):
            Minimal denominator. Defaults to 1e-5.

    Returns:
        torch.Tensor:
            Normalized x, with the same shape as x.
    """
    dtype = torch.float64 if high_precision else torch.float32
    x = x.to(dtype=dtype).cuda()
    if not inplace:
        x = x.clone()
    if dim is None:
        dim = tuple(range(len(x.shape)))
    if mask is None:
        factor = torch.tensor(
            np.prod([x.shape[d] for d in dim]), dtype=dtype, device=x.device
        )
    else:
        mask = mask.to(dtype=dtype).cuda()
        assert len(mask.shape) == len(x.shape), (mask.shape, x.shape, dim)
        for i in range(len(x.shape)):
            if i in dim:
                assert mask.shape[i] == x.shape[i], (mask.shape, x.shape, dim)
            else:
                assert mask.shape[i] == 1, (mask.shape, x.shape, dim)
        x = x * mask
        factor = mask.sum(dim, keepdim=True)
    x_sum = x.sum(dim=dim, keepdim=True)
    x_sum_sq = x.square().sum(dim=dim, keepdim=True)

    if torch.distributed.is_initialized() and all_reduce:
        torch.distributed.all_reduce(
            factor,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
        torch.distributed.all_reduce(
            x_sum,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
        torch.distributed.all_reduce(
            x_sum_sq,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
    safe_factor = factor.clamp(min=1)
    mean = x_sum / safe_factor
    meansq = x_sum_sq / safe_factor
    var = (meansq - mean**2).clamp(min=0)
    if unbiased:
        var = torch.where(
            factor > 1,
            var * factor / (factor - 1).clamp(min=1),
            torch.zeros_like(var),
        )
    normalized = ((x - mean) / (var.sqrt() + eps)).float()
    return torch.where(factor > 0, normalized, torch.zeros_like(normalized))


def masked_stats(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Return count, sum, and squared sum for valid values."""
    x = x.to(dtype=torch.float64)
    if mask is not None:
        assert mask.shape == x.shape, (mask.shape, x.shape)
        x = x[mask.bool()]
    else:
        x = x.reshape(-1)
    return torch.tensor(
        [x.numel(), x.sum(), x.square().sum()],
        dtype=torch.float64,
        device=x.device,
    )


def normalize_from_stats(x: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    """Normalize values using count, sum, and squared sum stats."""
    stats = stats.to(device=x.device, dtype=torch.float64)
    count = stats[0].clamp_min(1.0)
    mean = stats[1] / count
    var = stats[2] / count - mean.square()
    return (
        (x.to(dtype=torch.float64) - mean) * torch.rsqrt(var.clamp_min(0.0) + 1e-5)
    ).float()


def masked_global_mean_var(values, mask, group=None):
    """computes the global mean and var when there is a mask

    NOTE: the variance here is uncorrected

    mask and values must have same shape, with mask being {0,1} with 1 being the values we want to keep
    """
    assert values.shape == mask.shape, (values.shape, mask.shape)
    values = values.to(Worker.torch_device_type)
    mask = mask.to(Worker.torch_device_type)

    values = values * mask

    # Get global sum and count and calculate the global mean and variance
    sum_and_count = torch.tensor(
        [values.sum(), mask.sum()],
        dtype=torch.float64,
        device=Worker.torch_platform.current_device(),
    )
    torch.distributed.all_reduce(sum_and_count, group=group)
    global_sum, global_count = sum_and_count
    global_mean = global_sum / global_count
    variance_summed = (
        (((values - global_mean) ** 2) * mask)
        .sum()
        .to(device=Worker.torch_platform.current_device(), dtype=torch.float64)
    )

    torch.distributed.all_reduce(variance_summed, group=group)

    return global_mean, variance_summed / global_count


def report_device_info(info_str):
    free_gpu_memory, total_gpu_memory = Worker.torch_platform.mem_get_info()
    free_gpu_memory /= 2**30
    total_gpu_memory /= 2**30

    memory_allocated = Worker.torch_platform.memory_allocated() / 2**30
    memory_reserved = Worker.torch_platform.memory_reserved() / 2**30

    print(
        f"[Rank {torch.distributed.get_rank()}] {info_str}, {free_gpu_memory=:.2f} GiB, {total_gpu_memory=:.2f} GiB, {memory_allocated=:.2f} GiB, {memory_reserved=:.2f} GiB"
    )


def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    assert numerator % denominator == 0, "{} is not divisible by {}".format(
        numerator, denominator
    )


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return the
    division value."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator


class VocabUtility:
    """Split the vocabulary into `world_size` chunks and return the first
    and last index of the vocabulary belonging to the `rank`
    partition: Note that indices in [fist, last)

    """

    @staticmethod
    def vocab_range_from_per_partition_vocab_size(
        per_partition_vocab_size: int, rank, world_size: int
    ) -> Sequence[int]:
        index_f = rank * per_partition_vocab_size
        index_l = index_f + per_partition_vocab_size
        return index_f, index_l

    @staticmethod
    def vocab_range_from_global_vocab_size(
        global_vocab_size: int, rank: int, world_size: int
    ) -> Sequence[int]:
        per_partition_vocab_size = divide(global_vocab_size, world_size)
        return VocabUtility.vocab_range_from_per_partition_vocab_size(
            per_partition_vocab_size, rank, world_size
        )


def all_reduce_dict(
    dictionary, dtype=torch.float32, group=None, op=torch.distributed.ReduceOp.SUM
):
    keys = sorted(dictionary)
    is_gloo = (
        torch.distributed.is_initialized()
        and torch.distributed.get_backend(group) == "gloo"
    )
    device = "cpu" if is_gloo else Worker.torch_platform.current_device()
    tensor = torch.as_tensor(
        [dictionary[k] for k in keys],
        dtype=dtype,
        device=device,
    )
    use_gloo_avg = op == torch.distributed.ReduceOp.AVG and is_gloo
    reduce_op = torch.distributed.ReduceOp.SUM if use_gloo_avg else op
    torch.distributed.all_reduce(tensor, op=reduce_op, group=group)
    if use_gloo_avg:
        world_size = torch.distributed.get_world_size(group)
        tensor = (
            tensor / world_size
            if tensor.is_floating_point()
            else torch.div(tensor, world_size, rounding_mode="trunc")
        )
    return dict(zip(keys, tensor.tolist()))


class _VocabParallelEntropyAndCrossEntropy(torch.autograd.Function):
    """Compute entropy and cross-entropy (corresponding to log-probs) in a single forward pass. Returns (entropy, ce_loss)."""

    @staticmethod
    def forward(
        ctx,
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        label_smoothing: float = 0.0,
        calculate_entropy_loss: bool = True,
    ):
        """Forward pass: returns two tensors — entropy and cross-entropy loss"""
        vocab_parallel_logits = vocab_parallel_logits.float()
        logits_max = vocab_parallel_logits.max(dim=-1, keepdim=True).values
        torch.distributed.all_reduce(
            logits_max,
            op=torch.distributed.ReduceOp.MAX,
            group=parallel_state.get_tensor_model_parallel_group(),
        )
        norm_logits = vocab_parallel_logits - logits_max
        exp_logits = norm_logits.exp()
        sum_exp_logits = exp_logits.sum(dim=-1, keepdim=True)

        torch.distributed.all_reduce(
            sum_exp_logits,
            op=torch.distributed.ReduceOp.SUM,
            group=parallel_state.get_tensor_model_parallel_group(),
        )

        softmax = exp_logits.div_(sum_exp_logits)
        sum_exp_logits_log = sum_exp_logits.log()

        sum_softmax_times_norm_logits = (softmax * norm_logits).sum(
            dim=-1, keepdim=True
        )
        torch.distributed.all_reduce(
            sum_softmax_times_norm_logits,
            group=parallel_state.get_tensor_model_parallel_group(),
        )
        entropy = (sum_exp_logits_log - sum_softmax_times_norm_logits).squeeze(-1)

        partition_vocab_size = norm_logits.size(-1)
        rank = parallel_state.get_tensor_model_parallel_rank()
        world_size = parallel_state.get_tensor_model_parallel_world_size()
        vocab_start, vocab_end = VocabUtility.vocab_range_from_per_partition_vocab_size(
            partition_vocab_size, rank, world_size
        )

        target_mask = (target < vocab_start) | (target >= vocab_end)
        masked_target = target.clone() - vocab_start
        masked_target[target_mask] = 0

        logits_2d = norm_logits.view(-1, partition_vocab_size)
        masked_target_1d = masked_target.view(-1)
        arange_1d = torch.arange(logits_2d.size(0), device=logits_2d.device)
        predicted_logits_1d = logits_2d[arange_1d, masked_target_1d]
        predicted_logits = predicted_logits_1d.view_as(target)
        predicted_logits[target_mask] = 0.0

        torch.distributed.all_reduce(
            predicted_logits,
            op=torch.distributed.ReduceOp.SUM,
            group=parallel_state.get_tensor_model_parallel_group(),
        )
        ce_loss = sum_exp_logits_log.squeeze(dim=-1) - predicted_logits

        if label_smoothing > 0:
            smoothing = (
                label_smoothing * partition_vocab_size / (partition_vocab_size - 1)
            )
            mean_log_probs = softmax.log().mean(dim=-1)
            ce_loss = (1.0 - smoothing) * ce_loss - smoothing * mean_log_probs

        calculate_entropy_tensor = torch.tensor(
            calculate_entropy_loss,
            dtype=torch.bool,
            device=vocab_parallel_logits.device,
        )
        ctx.label_smoothing = label_smoothing
        ctx.vocab_size = partition_vocab_size

        if calculate_entropy_loss:
            ctx.save_for_backward(
                softmax,
                norm_logits,
                sum_softmax_times_norm_logits,
                target_mask,
                masked_target_1d,
                calculate_entropy_tensor,
            )
        else:
            ctx.save_for_backward(
                softmax,
                None,
                None,
                target_mask,
                masked_target_1d,
                calculate_entropy_tensor,
            )

        return entropy, ce_loss

    @staticmethod
    def backward(ctx, grad_entropy, grad_ce):
        saved_tensors = ctx.saved_tensors
        (
            softmax,
            norm_logits,
            sum_softmax_times_norm_logits,
            target_mask,
            masked_target_1d,
            calculate_entropy_tensor,
        ) = saved_tensors

        label_smoothing = ctx.label_smoothing
        vocab_size = ctx.vocab_size
        calculate_entropy_loss = calculate_entropy_tensor.item()

        if grad_ce is not None:
            from megatron.core.tensor_parallel.cross_entropy import (
                VocabParallelCrossEntropy as _CEUtils,
            )

            # Core writes the CE gradient in place. Entropy backward still needs p.
            grad_2d, arange_1d, softmax_update, grad_input = (
                _CEUtils.prepare_gradient_calculation_operands(
                    softmax.clone(), target_mask
                )
            )

            if label_smoothing > 0:
                smoothing = label_smoothing * vocab_size / (vocab_size - 1)
                grad_2d[arange_1d, masked_target_1d] -= (
                    1.0 - smoothing
                ) * softmax_update
                grad_2d[arange_1d, :] -= smoothing / vocab_size
                grad_input.mul_(grad_ce.unsqueeze(dim=-1))
            else:
                grad_input = _CEUtils.calculate_gradients(
                    grad_2d,
                    arange_1d,
                    masked_target_1d,
                    softmax_update,
                    grad_input,
                    grad_ce,
                )
        else:
            grad_input = torch.zeros_like(softmax)

        # Memory optimized entropy gradient with chunking
        if (
            calculate_entropy_loss
            and grad_entropy is not None
            and norm_logits is not None
            and sum_softmax_times_norm_logits is not None
        ):
            batch_size, seq_len, vocab_size = softmax.shape
            chunk_size = min(128, seq_len)

            for start_idx in range(0, seq_len, chunk_size):
                end_idx = min(start_idx + chunk_size, seq_len)

                softmax_chunk = softmax[:, start_idx:end_idx, :]
                norm_logits_chunk = norm_logits[:, start_idx:end_idx, :]
                sum_softmax_times_norm_logits_chunk = sum_softmax_times_norm_logits[
                    :, start_idx:end_idx, :
                ]
                grad_entropy_chunk = grad_entropy[:, start_idx:end_idx]

                grad_entropy_expanded = grad_entropy_chunk.unsqueeze(dim=-1)
                sum_expanded = sum_softmax_times_norm_logits_chunk
                grad_entropy_input_chunk = (
                    grad_entropy_expanded
                    * softmax_chunk
                    * (sum_expanded - norm_logits_chunk)
                )
                grad_input[:, start_idx:end_idx, :] += grad_entropy_input_chunk

        return grad_input, None, None, None


def vocab_parallel_entropy_and_log_probs(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float = 0.0,
    calculate_entropy_loss: bool = True,
):
    """Perform a single forward pass to obtain entropy and log_probs (-cross_entropy)"""
    entropy, ce_loss = _VocabParallelEntropyAndCrossEntropy.apply(
        vocab_parallel_logits, target, label_smoothing, calculate_entropy_loss
    )
    log_probs = -ce_loss
    return entropy, log_probs


class _ChunkedVocabParallelLogProbs(torch.autograd.Function):
    """Recompute vocabulary softmax in bounded token chunks during backward."""

    @staticmethod
    def forward(ctx, logits, labels, chunk_size, temperature):
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        tp_rank = parallel_state.get_tensor_model_parallel_rank() if tp_size > 1 else 0
        group = (
            parallel_state.get_tensor_model_parallel_group() if tp_size > 1 else None
        )
        width = logits.size(-1)
        local = labels.long() - tp_rank * width
        outside = (local < 0) | (local >= width)
        local.masked_fill_(outside, 0)

        # Reduce all rows at once; only the FP32 vocabulary workspace needs chunking.
        extreme = torch.amax if temperature > 0 else torch.amin
        maxima = extreme(logits, dim=-1).float().div_(temperature)
        if group is not None:
            torch.distributed.all_reduce(maxima, op=ReduceOp.MAX, group=group)
        stats = maxima.new_empty((2, *labels.shape))
        for start in range(0, logits.shape[-2], chunk_size):
            rows = slice(start, start + chunk_size)
            chunk = logits[..., rows, :].to(torch.float32, copy=True)
            if temperature != 1.0:
                chunk.div_(temperature)
            chunk.sub_(maxima[..., rows, None])
            target = chunk.gather(-1, local[..., rows, None]).squeeze(-1)
            stats[0, ..., rows] = target.masked_fill_(outside[..., rows], 0)
            stats[1, ..., rows] = chunk.exp_().sum(dim=-1)
            del chunk
        if group is not None:
            torch.distributed.all_reduce(stats, op=ReduceOp.SUM, group=group)
        predicted, denominator = stats.unbind()
        ctx.save_for_backward(logits, local, outside, maxima, denominator)
        ctx.chunk_size = chunk_size
        ctx.temperature = temperature
        return predicted - denominator.log()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        logits, local, outside, maxima, denominator = ctx.saved_tensors
        grad_input = torch.empty_like(logits)
        # d log p(y) / d logits = (one_hot(y) - p) / temperature on this shard.
        for start in range(0, logits.shape[-2], ctx.chunk_size):
            rows = slice(start, start + ctx.chunk_size)
            chunk = logits[..., rows, :].to(torch.float32, copy=True)
            if ctx.temperature != 1.0:
                chunk.div_(ctx.temperature)
            chunk.sub_(maxima[..., rows, None]).exp_().div_(
                denominator[..., rows, None]
            )
            chunk.scatter_add_(
                -1, local[..., rows, None], outside[..., rows, None].float() - 1
            )
            chunk.mul_(-grad_output[..., rows, None])
            if ctx.temperature != 1.0:
                chunk.div_(ctx.temperature)
            grad_input[..., rows, :].copy_(chunk)
            del chunk
        return grad_input, None, None, None


def vocab_parallel_log_probs_from_logits(
    logits, labels, *, chunk_size=0, temperature=1.0
):
    """Compute log probabilities, optionally recomputing FP32 softmax by chunk.

    Tensor-parallel peers must use the same token count and chunk size.
    Chunking preserves the input logits and stores no full FP32 softmax.
    """
    if chunk_size > 0:
        return _ChunkedVocabParallelLogProbs.apply(
            logits, labels, chunk_size, temperature
        )

    from megatron.core import tensor_parallel

    return -tensor_parallel.vocab_parallel_cross_entropy(
        vocab_parallel_logits=logits / temperature if temperature != 1.0 else logits,
        target=labels,
    )


class ScopedTimer:
    """
    A thin adapter over the NamedTimer class to help time sections of code
    using a context manager.

    This class is useful for tracking timings automatically so you don't need
    to manually collect them. You only need to pass the timer around and can
    collect the durations in one place, instead of returning and mutating
    dictionaries throughout your code.

    The ScopedTimer ensures that durations are logged and consumed properly,
    preventing accidental overwriting of previous measurements.

    Usage:
        timer = ScopedTimer()

        # All durations are logged in the timer
        with timer("step_time"):
            with timer("fwd"):
                model.fwd()
            with timer("bwd"):
                model.bwd()

        # Consume all durations and reset internal store
        durations = timer.consume_durations()

        # Durations that are not consumed will raise a ValueError
        with timer("fwd"):
            model.fwd()
        with timer("fwd"):
            model.fwd()  # <-- This will raise an error as timer.consume_durations()
                         # is not called, meaning the previous measurement is
                         # still stored.

    Methods:
        consume_durations() -> dict[str, float]:
            Returns a dictionary of all logged durations and resets the internal log.

        __call__(name: str):
            Context manager for timing a section of code. Raises a ValueError if
            durations are not consumed before starting a new measurement for the
            same name.

    Raises:
        ValueError: If attempting to start a new timing section for a name that
                    already has a recorded duration without consuming the previous
                    measurement using consume_durations().
    """

    def __init__(self, *args, trace: bool = True, **kwargs):
        self._timer = NamedTimer(*args, **kwargs)
        self._duration_log = {}
        self._trace = trace

    def consume_durations(self) -> dict[str, float]:
        durations = self._duration_log
        self._duration_log = {}
        self._timer.reset()
        return durations

    @contextmanager
    def __call__(self, name: str, trace_args: Optional[dict] = None):
        """Time a section of code, also emitting a trace event if the tracer is initialized."""
        if self._trace:
            Tracer.trace_begin(name, cat="runner", args=trace_args)
        try:
            self._timer.start(name=name)
            yield
        finally:
            self._timer.stop(name=name)
            if self._trace:
                Tracer.trace_end(name, cat="runner")
            if name in self._duration_log:
                raise ValueError(
                    f"Attempted to store new duration for {name=} before consuming last measurement. Call consume_durations() to consume the last set of measurements."
                )
            self._duration_log[name] = self._timer.get(name=name)


_SHM_BROADCAST_MIN_TENSOR_BYTES = 64 * 1024
_SHM_ALIGN_BYTES = 64


@dataclass(slots=True)
class _ShmTensorPlaceholder:
    index: int


class _ShmBroadcastEnvelope:
    # Plain __slots__ class (intentionally NOT a dataclass!) so
    # CollectiveGroup._get_object_info treats it as OBJECT and sends the
    # skeleton + small (<64KB) tensors in one _broadcast_object instead of
    # splitting them into DATACLASS_WITH_TENSORS per-tensor Gloo broadcasts.
    __slots__ = ("shm_name", "sender_pid", "specs", "skeleton")

    def __init__(
        self,
        shm_name: str,
        sender_pid: int,
        specs: list[tuple[int, int, tuple[int, ...], torch.dtype]],
        skeleton: Any,
    ) -> None:
        self.shm_name = shm_name
        self.sender_pid = sender_pid
        self.specs = specs
        self.skeleton = skeleton


def close_and_unlink_shm(shm: Optional[SharedMemory]) -> None:
    """Close and unlink a creator-owned shared-memory segment."""
    if shm is None:
        return
    try:
        shm.close()
    finally:
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


def open_shm_untracked(name: str, *, sender_pid: Optional[int] = None) -> SharedMemory:
    """Open an existing /dev/shm segment without registering it for unlink."""
    if sys.version_info >= (3, 13):
        return SharedMemory(name=name, create=False, track=False)
    shm = SharedMemory(name=name, create=False)
    if sender_pid != os.getpid():
        try:
            from multiprocessing import resource_tracker

            resource_tracker.unregister(shm._name, "shared_memory")
        except Exception:
            pass
    return shm


def _map_containers(value: Any, leaf_fn) -> Any:
    """Recursively transform nested dataclasses/dicts/lists/tuples, skipping scalar ints/floats."""
    mapped = leaf_fn(value)
    if mapped is not None:
        return mapped
    if is_dataclass(value) and not isinstance(value, type):
        cloned = copy.copy(value)
        for f in fields(value):
            object.__setattr__(
                cloned, f.name, _map_containers(getattr(value, f.name), leaf_fn)
            )
        return cloned
    if type(value) is dict:
        return {k: _map_containers(v, leaf_fn) for k, v in value.items()}
    if type(value) is list:
        return [
            x if type(x) is int or type(x) is float else _map_containers(x, leaf_fn)
            for x in value
        ]
    if type(value) is tuple:
        return tuple(_map_containers(x, leaf_fn) for x in value)
    return value


def pack_cpu_tensors_to_shm(
    obj: Any,
    *,
    min_bytes: int = _SHM_BROADCAST_MIN_TENSOR_BYTES,
) -> tuple[Optional[SharedMemory], Any]:
    """Pack large CPU tensors inside ``obj`` into one contiguous /dev/shm segment."""
    tensors: list[torch.Tensor] = []
    tensor_indices: dict[int, int] = {}

    def _extract_leaf(value: Any) -> Any:
        if not isinstance(value, torch.Tensor):
            return None
        if (
            value.device.type != "cpu"
            or value.requires_grad
            or value.numel() * value.element_size() < min_bytes
        ):
            return value
        idx = tensor_indices.get(id(value))
        if idx is None:
            idx = len(tensors)
            tensor_indices[id(value)] = idx
            tensors.append(value)
        return _ShmTensorPlaceholder(idx)

    skeleton = _map_containers(obj, _extract_leaf)
    if not tensors:
        return None, obj

    specs: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
    cursor = 0
    for t in tensors:
        nbytes = t.numel() * t.element_size()
        offset = (cursor + _SHM_ALIGN_BYTES - 1) & ~(_SHM_ALIGN_BYTES - 1)
        specs.append((offset, nbytes, tuple(t.shape), t.dtype))
        cursor = offset + nbytes

    try:
        shm = SharedMemory(create=True, size=max(cursor, 1))
    except OSError:
        return None, obj

    shm_u8 = None
    failed = False
    try:
        shm_u8 = torch.frombuffer(shm.buf, dtype=torch.uint8)
        for t, (offset, nbytes, _shape, _dtype) in zip(tensors, specs):
            if nbytes > 0:
                shm_u8[offset : offset + nbytes].copy_(
                    t.detach().contiguous().reshape(-1).view(torch.uint8)
                )
    except BaseException:
        failed = True
        raise
    finally:
        shm_u8 = None
        if failed:
            close_and_unlink_shm(shm)

    return shm, _ShmBroadcastEnvelope(
        shm_name=shm.name, sender_pid=os.getpid(), specs=specs, skeleton=skeleton
    )


def unpack_cpu_tensors_from_shm(envelope: _ShmBroadcastEnvelope) -> Any:
    """Materialize owned CPU tensor clones from a /dev/shm broadcast envelope."""
    shm = open_shm_untracked(envelope.shm_name, sender_pid=envelope.sender_pid)
    shm_u8 = None
    try:
        shm_u8 = torch.frombuffer(shm.buf, dtype=torch.uint8)
        tensors = [
            torch.empty(shape, dtype=dtype)
            if nbytes == 0
            else shm_u8[offset : offset + nbytes].view(dtype).reshape(shape).clone()
            for offset, nbytes, shape, dtype in envelope.specs
        ]
    finally:
        shm_u8 = None
        shm.close()

    return _map_containers(
        envelope.skeleton,
        lambda v: tensors[v.index] if isinstance(v, _ShmTensorPlaceholder) else None,
    )


_COLLOCATED_IPC_BUCKET_KEY = "__rlinf_ipc_bucket__"


def _expandable_segments_requested() -> bool:
    """Return True when PyTorch CUDA expandable_segments is enabled in env."""
    for env_name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        conf = os.environ.get(env_name, "")
        for entry in conf.split(","):
            key, _, val = entry.partition(":")
            if key.strip() == "expandable_segments":
                return val.strip().lower() in ("true", "1", "yes")
    return False


def _set_cuda_allocator_expandable(enabled: bool) -> None:
    """Toggle PyTorch CUDA caching allocator expandable_segments mode."""
    setting = f"expandable_segments:{enabled}"
    if hasattr(torch._C, "_accelerator_setAllocatorSettings"):
        torch._C._accelerator_setAllocatorSettings(setting)
    elif hasattr(torch.cuda, "memory") and hasattr(
        torch.cuda.memory, "_set_allocator_settings"
    ):
        torch.cuda.memory._set_allocator_settings(setting)


def pack_collocated_ipc_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Pack a collocated weight bucket into per-dtype contiguous CUDA IPC buffers.

    Coalesces hundreds of per-parameter ``reduce_tensor`` calls into one IPC
    handle per ``(device, dtype)`` group, and temporarily switches the CUDA
    allocator out of ``expandable_segments`` while allocating staging buffers so
    cross-process IPC works cleanly in unprivileged containers (avoiding
    ``pidfd_getfd: Operation not permitted``) while keeping
    ``expandable_segments:True`` active during training.
    """
    from torch.multiprocessing.reductions import reduce_tensor

    grouped: dict[tuple[torch.device, torch.dtype], list[tuple[str, torch.Tensor]]] = {}
    has_cuda = False
    for name, tensor in state_dict.items():
        if tensor.device.type == "cuda":
            has_cuda = True
        grouped.setdefault((tensor.device, tensor.dtype), []).append((name, tensor))

    toggled = has_cuda and _expandable_segments_requested()
    staging_tensors: list[torch.Tensor] = []
    wire_groups: list[
        tuple[Any, torch.dtype, list[tuple[str, int, int, tuple[int, ...]]]]
    ] = []
    synced_devices: set[torch.device] = set()

    if toggled:
        _set_cuda_allocator_expandable(False)
    try:
        for (device, dtype), items in grouped.items():
            empty_specs: list[tuple[str, int, int, tuple[int, ...]]] = []
            non_empty: list[tuple[str, torch.Tensor, int]] = []
            total_numel = 0
            for name, tensor in items:
                numel = tensor.numel()
                if numel == 0:
                    empty_specs.append((name, 0, 0, tuple(tensor.shape)))
                else:
                    non_empty.append((name, tensor, numel))
                    total_numel += numel

            if empty_specs:
                wire_groups.append((None, dtype, empty_specs))
            if not non_empty:
                continue

            flat = torch.empty(total_numel, dtype=dtype, device=device)
            specs: list[tuple[str, int, int, tuple[int, ...]]] = []
            offset = 0
            for name, tensor, numel in non_empty:
                flat[offset : offset + numel].copy_(
                    tensor.detach().contiguous().reshape(-1)
                )
                specs.append((name, offset, numel, tuple(tensor.shape)))
                offset += numel

            if device.type == "cuda":
                synced_devices.add(device)
            staging_tensors.append(flat)
            wire_groups.append((flat, dtype, specs))
    finally:
        if toggled:
            _set_cuda_allocator_expandable(True)

    for device in synced_devices:
        torch.cuda.current_stream(device).synchronize()

    reduced_groups = [
        (
            None if flat_or_none is None else reduce_tensor(flat_or_none),
            dtype,
            specs,
        )
        for flat_or_none, dtype, specs in wire_groups
    ]
    return {_COLLOCATED_IPC_BUCKET_KEY: reduced_groups}, staging_tensors


def unpack_collocated_ipc_state_dict(
    state_dict: dict[str, Any],
    device: int | torch.device,
) -> tuple[list[tuple[str, torch.Tensor]], list[torch.Tensor]]:
    """Rebuild tensors from either a bucketed or legacy per-tensor IPC dict."""
    device_idx = device.index if isinstance(device, torch.device) else device
    weights: list[tuple[str, torch.Tensor]] = []
    owners: list[torch.Tensor] = []

    if _COLLOCATED_IPC_BUCKET_KEY in state_dict:
        for handle, dtype, specs in state_dict[_COLLOCATED_IPC_BUCKET_KEY]:
            if handle is None:
                for name, _off, _numel, shape in specs:
                    weights.append(
                        (name, torch.empty(shape, dtype=dtype, device=device))
                    )
                continue
            func, args = handle
            list_args = list(args)
            if len(list_args) > 6:
                list_args[6] = device_idx
            flat = func(*list_args)
            owners.append(flat)
            for name, offset, numel, shape in specs:
                weights.append((name, flat[offset : offset + numel].view(shape)))
        return weights, owners

    for name, handle in state_dict.items():
        func, args = handle
        list_args = list(args)
        if len(list_args) > 6:
            list_args[6] = device_idx
        new_weight = func(*list_args)
        owners.append(new_weight)
        weights.append((name, new_weight))
    return weights, owners

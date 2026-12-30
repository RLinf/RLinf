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

import pickle
from collections import UserDict
from contextlib import contextmanager, nullcontext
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


def _exchange_chunked_all_to_all(
    outgoing: list[list[tuple[int, Any]]],
    dp_group: ProcessGroup,
    *,
    chunk_bytes: int = 128 * 1024 * 1024,
) -> dict[int, Any]:
    """Exchange keyed Python records across DP ranks with bounded staging memory."""
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes!r}.")

    world_size = torch.distributed.get_world_size(dp_group)
    rank = torch.distributed.get_rank(dp_group)
    payloads = [pickle.dumps(rows, protocol=5) if rows else b"" for rows in outgoing]
    device = (
        "cpu"
        if torch.distributed.get_backend(dp_group) == "gloo"
        else Worker.torch_platform.current_device()
    )
    is_cpu = device == "cpu"

    # Gather the full world_size x world_size byte-count matrix in a single
    # collective so every rank derives both its receive counts and an identical
    # global chunk-round count with no extra synchronization.
    send_sizes = torch.tensor(
        [len(data) for data in payloads], dtype=torch.int64, device=device
    )
    gathered_sizes = [torch.empty_like(send_sizes) for _ in range(world_size)]
    torch.distributed.all_gather(gathered_sizes, send_sizes, group=dp_group)
    size_matrix = [row.cpu().tolist() for row in gathered_sizes]
    send_counts = size_matrix[rank]
    recv_counts = [size_matrix[src][rank] for src in range(world_size)]
    global_max_bytes = max(max(row) for row in size_matrix)

    received: dict[int, Any] = {}
    if global_max_bytes == 0:
        del payloads
        return received

    # Each rank keeps its own records locally, so at most (world_size - 1) peers
    # carry payload in any round.
    per_peer_chunk = max(1, chunk_bytes // max(1, world_size - 1))
    num_rounds = (global_max_bytes + per_peer_chunk - 1) // per_peer_chunk

    def _pack_send_chunk(
        src_payloads: list[bytes], counts: list[int], offset: int
    ) -> torch.Tensor:
        total_send = sum(counts)
        if total_send <= 0:
            return torch.empty(0, dtype=torch.uint8, device=device)
        send_cpu = torch.empty(total_send, dtype=torch.uint8)
        send_np = send_cpu.numpy()
        pos = 0
        for peer, chunk_len in enumerate(counts):
            if chunk_len:
                send_np[pos : pos + chunk_len] = np.frombuffer(
                    src_payloads[peer],
                    dtype=np.uint8,
                    count=chunk_len,
                    offset=offset,
                )
                pos += chunk_len
        if is_cpu:
            return send_cpu
        send_tensor = send_cpu.to(device)
        del send_cpu
        return send_tensor

    if num_rounds == 1:
        send_tensor = _pack_send_chunk(payloads, send_counts, offset=0)
        del payloads

        recv_tensor = torch.empty(sum(recv_counts), dtype=torch.uint8, device=device)
        torch.distributed.all_to_all_single(
            recv_tensor, send_tensor, recv_counts, send_counts, group=dp_group
        )
        del send_tensor
        recv_cpu = recv_tensor if is_cpu else recv_tensor.cpu()
        del recv_tensor
        recv_view = memoryview(recv_cpu.numpy())
        offset = 0
        for size in recv_counts:
            if size:
                received.update(pickle.loads(recv_view[offset : offset + size]))
            offset += size
        del recv_view, recv_cpu
        return received

    recv_buffers: list[Optional[torch.Tensor]] = [
        torch.empty(size, dtype=torch.uint8) if size else None for size in recv_counts
    ]
    for round_idx in range(num_rounds):
        offset = round_idx * per_peer_chunk
        chunk_send_counts = [
            max(0, min(per_peer_chunk, total - offset)) for total in send_counts
        ]
        chunk_recv_counts = [
            max(0, min(per_peer_chunk, total - offset)) for total in recv_counts
        ]
        send_tensor = _pack_send_chunk(payloads, chunk_send_counts, offset=offset)

        total_recv = sum(chunk_recv_counts)
        recv_tensor = torch.empty(total_recv, dtype=torch.uint8, device=device)
        torch.distributed.all_to_all_single(
            recv_tensor,
            send_tensor,
            chunk_recv_counts,
            chunk_send_counts,
            group=dp_group,
        )
        del send_tensor
        if total_recv > 0:
            recv_cpu = recv_tensor if is_cpu else recv_tensor.cpu()
            pos = 0
            for peer, chunk_len in enumerate(chunk_recv_counts):
                if chunk_len:
                    recv_buffers[peer][offset : offset + chunk_len].copy_(
                        recv_cpu[pos : pos + chunk_len]
                    )
                    pos += chunk_len
            del recv_cpu
        del recv_tensor
    del payloads
    for peer, buf in enumerate(recv_buffers):
        if buf is not None:
            received.update(pickle.loads(memoryview(buf.numpy())))
            recv_buffers[peer] = None
    return received


def balance_rollout_groups(
    results: list["DynamicRolloutResult"],
    dp_group: ProcessGroup,
    *,
    chunk_bytes: int = 128 * 1024 * 1024,
) -> list["DynamicRolloutResult"]:
    """Redistribute complete, real-length question groups before model broadcast.

    Only group costs and byte counts are gathered. Local groups stay on their
    owner; remote groups travel in bounded-size all-to-all byte buffers so large
    multimodal payloads stay within GPU VRAM and host RAM limits.

    Args:
        results: Complete CPU question groups received by this DP data-I/O rank.
            Counts may differ by rank; the global count must be divisible by
            the DP world size and provide at least one group per rank.
        dp_group: Process group connecting the DP data-I/O ranks.
        chunk_bytes: Maximum per-round staging buffer budget (in bytes) per
            direction for ``all_to_all_single``.

    Returns:
        The complete groups assigned to this rank, in partition order.
    """
    from rlinf.utils.data_iter_utils import get_seqlen_balanced_partitions

    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes!r}.")

    world_size = torch.distributed.get_world_size(dp_group)
    rank = torch.distributed.get_rank(dp_group)
    if world_size == 1:
        return results
    local_costs = [sum(map(len, result.input_ids)) for result in results]
    costs = [None] * world_size
    torch.distributed.all_gather_object(costs, local_costs, group=dp_group)
    partitions = get_seqlen_balanced_partitions(
        sum(costs, []), k_partitions=world_size, equal_size=True
    )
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
    owned.update(
        _exchange_chunked_all_to_all(outgoing, dp_group, chunk_bytes=chunk_bytes)
    )
    return [owned[idx] for idx in partitions[rank]]


def receive_balanced_groups(
    receive: Callable[[], "DynamicRolloutResult"],
    count: int,
    *,
    is_local: bool,
    source_rank: Optional[int],
    dp_group: Optional[ProcessGroup],
    balance: bool,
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
                results = balance_rollout_groups(results, dp_group)
    return results


def compute_unified_rollout_metrics(
    rollout_batch: "DynamicActorBatch",
    data_parallel_group: Optional[ProcessGroup] = None,
    device: Optional[torch.device | str] = None,
) -> tuple[dict[str, float | int], torch.Tensor, torch.Tensor]:
    """Compute canonical rollout metrics for ragged single-turn and multi-turn batches.

    Outputs one unified metric schema across FSDP and Megatron actors without
    task-specific branching or deprecated key aliases:
    - Counts: ``total_num_sequence``, ``avg_turns_per_traj``
    - Lengths: ``prompt_length``, ``response_length``, ``total_length``,
      ``max_prompt_length``, ``max_response_length``, ``max_total_length``,
      ``min_response_length``, ``var_response_length``
    - Rewards: ``reward_scores_traj``, ``reward_scores_turn``
    - Completion & advantages: ``fraction_of_samples_properly_ended``,
      ``advantages_mean``, ``advantages_max``, ``advantages_min``
    - Optional critic values (when ``values`` is present): ``values_mean``,
      ``values_max``, ``values_min``

    Empty local DP ranks participate safely in all distributed collectives.

    Args:
        rollout_batch: Ragged ``DynamicActorBatch`` containing ``TokenRows``
            and per-sequence metadata.
        data_parallel_group: Optional process group for DP-wide reduction.
        device: Optional collective tensor device override.

    Returns:
        Tuple of ``(rollout_metrics, total_prompt_lengths, total_decode_lengths)``.
    """
    distributed = data_parallel_group is not None and torch.distributed.is_initialized()
    if device is None:
        if distributed and torch.distributed.get_backend(data_parallel_group) == "gloo":
            device = "cpu"
        elif distributed:
            device = Worker.torch_platform.current_device()
        else:
            device = "cpu"

    advantages = (
        torch.cat(rollout_batch["advantages"]).to(device=device)
        if rollout_batch["advantages"]
        else torch.empty(0, dtype=torch.float32, device=device)
    )
    mask = (
        torch.cat(rollout_batch["response_mask"]).to(device=device, dtype=torch.bool)
        if rollout_batch["response_mask"]
        else torch.empty(0, dtype=torch.bool, device=device)
    )
    prompt_lengths = rollout_batch["prompt_lengths"].clone().to(device=device)
    response_lengths = rollout_batch["response_lengths"].clone().to(device=device)
    reward_scores = (
        rollout_batch["rewards"].clone().to(device=device, dtype=torch.float32)
    )
    is_end = rollout_batch["is_end"].clone().float().to(device=device)

    num_seq_local = int(prompt_lengths.numel())
    idx_to_traj = rollout_batch.get("idx_to_traj")
    if idx_to_traj is None:
        idx_to_traj = list(range(num_seq_local))
    unique_trajs: dict[int, int] = {}
    remapped_traj_indices: list[int] = []
    for traj_idx in idx_to_traj:
        slot = unique_trajs.get(traj_idx)
        if slot is None:
            slot = len(unique_trajs)
            unique_trajs[traj_idx] = slot
        remapped_traj_indices.append(slot)
    num_trajectories_local = len(unique_trajs)

    if distributed:
        dp_world_size = torch.distributed.get_world_size(data_parallel_group)
        prompt_lengths_list: list[Any] = [None] * dp_world_size
        decode_lengths_list: list[Any] = [None] * dp_world_size
        torch.distributed.all_gather_object(
            prompt_lengths_list, prompt_lengths.tolist(), group=data_parallel_group
        )
        torch.distributed.all_gather_object(
            decode_lengths_list, response_lengths.tolist(), group=data_parallel_group
        )
        total_prompt_lengths = torch.tensor(
            sum(prompt_lengths_list, []), dtype=torch.long, device=device
        )
        total_decode_lengths = torch.tensor(
            sum(decode_lengths_list, []), dtype=torch.long, device=device
        )
    else:
        total_prompt_lengths = prompt_lengths.to(dtype=torch.long)
        total_decode_lengths = response_lengths.to(dtype=torch.long)

    if num_trajectories_local > 0:
        trajectory_rewards = torch.zeros(
            num_trajectories_local, dtype=reward_scores.dtype, device=device
        )
        trajectory_counts = torch.zeros(
            num_trajectories_local, dtype=torch.long, device=device
        )
        for turn_idx, traj_slot in enumerate(remapped_traj_indices):
            trajectory_rewards[traj_slot] += reward_scores[turn_idx]
            trajectory_counts[traj_slot] += 1
        trajectory_rewards = trajectory_rewards / trajectory_counts.clamp(min=1).float()
        sum_traj_rewards = trajectory_rewards.sum().detach().item()
    else:
        sum_traj_rewards = 0.0

    sum_plen = prompt_lengths.sum().detach().item() if num_seq_local > 0 else 0.0
    sum_rlen = response_lengths.sum().detach().item() if num_seq_local > 0 else 0.0
    sum_turn_rewards = reward_scores.sum().detach().item() if num_seq_local > 0 else 0.0
    sum_end = is_end.sum().detach().item() if num_seq_local > 0 else 0.0

    valid_adv = torch.masked_select(advantages, mask)
    n_valid_token = int(mask.sum().detach().item())
    sum_adv = (
        valid_adv.to(torch.float64).sum().detach().item() if n_valid_token > 0 else 0.0
    )

    has_values_local = float(
        "values" in rollout_batch and rollout_batch["values"] is not None
    )
    if has_values_local > 0.0:
        raw_values = (
            torch.cat(rollout_batch["values"]).float().to(device=device)
            if rollout_batch["values"]
            else torch.empty(0, dtype=torch.float32, device=device)
        )
        valid_values = torch.masked_select(raw_values, mask)
        n_values_local = valid_values.numel()
        sum_values_local = (
            valid_values.to(torch.float64).sum().detach().item()
            if n_values_local > 0
            else 0.0
        )
        if n_values_local > 0:
            max_value = torch.max(valid_values).detach().item()
            neg_min_value = -torch.min(valid_values).detach().item()
        else:
            max_value = float("-inf")
            neg_min_value = float("-inf")
    else:
        n_values_local = 0
        sum_values_local = 0.0
        max_value = float("-inf")
        neg_min_value = float("-inf")

    reduce_metrics = torch.as_tensor(
        [
            sum_plen,
            sum_rlen,
            sum_traj_rewards,
            sum_turn_rewards,
            sum_end,
            sum_adv,
            num_seq_local,
            n_valid_token,
            num_trajectories_local,
            has_values_local,
            sum_values_local,
            n_values_local,
        ],
        device=device,
        dtype=torch.float64,
    )
    if distributed:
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
        has_values,
        total_values_sum,
        total_values_count,
    ) = reduce_metrics.tolist()

    if valid_adv.numel() > 0:
        adv_max = torch.max(valid_adv).detach().item()
        neg_adv_min = -torch.min(valid_adv).detach().item()
    else:
        adv_max = float("-inf")
        neg_adv_min = float("-inf")
    reduce_adv_bounds = torch.as_tensor(
        [neg_adv_min, adv_max, neg_min_value, max_value],
        device=device,
        dtype=torch.float32,
    )
    if distributed:
        torch.distributed.all_reduce(
            reduce_adv_bounds, torch.distributed.ReduceOp.MAX, group=data_parallel_group
        )
    neg_adv_min, adv_max, neg_min_value, max_value = reduce_adv_bounds.tolist()
    if n_valid_token > 0:
        adv_min = -neg_adv_min
    else:
        adv_min = 0.0
        adv_max = 0.0

    if num_seq_local > 0:
        local_max_prompt = prompt_lengths.max().item()
        local_max_response = response_lengths.max().item()
        local_max_total = (prompt_lengths + response_lengths).max().item()
    else:
        local_max_prompt = 0
        local_max_response = 0
        local_max_total = 0
    max_length_metrics = torch.as_tensor(
        [local_max_prompt, local_max_response, local_max_total],
        device=device,
        dtype=torch.float32,
    )
    if distributed:
        torch.distributed.all_reduce(
            max_length_metrics,
            torch.distributed.ReduceOp.MAX,
            group=data_parallel_group,
        )
    global_max_prompt, global_max_response, global_max_total = (
        max_length_metrics.tolist()
    )

    if total_decode_lengths.numel() > 0:
        min_rlen = int(total_decode_lengths.min().detach().item())
        var_rlen = (
            total_decode_lengths.float().var().detach().item()
            if total_decode_lengths.numel() > 1
            else 0.0
        )
    else:
        min_rlen = 0
        var_rlen = 0.0

    rollout_metrics: dict[str, float | int] = {
        "total_num_sequence": num_seq,
        "avg_turns_per_traj": (
            num_seq / num_trajectories if num_trajectories > 0 else 0.0
        ),
        "prompt_length": sum_plen / num_seq if num_seq > 0 else 0.0,
        "response_length": sum_rlen / num_seq if num_seq > 0 else 0.0,
        "total_length": (sum_plen + sum_rlen) / num_seq if num_seq > 0 else 0.0,
        "max_prompt_length": int(global_max_prompt),
        "max_response_length": int(global_max_response),
        "max_total_length": int(global_max_total),
        "min_response_length": min_rlen,
        "var_response_length": var_rlen,
        "reward_scores_traj": (
            sum_traj_rewards / num_trajectories if num_trajectories > 0 else 0.0
        ),
        "reward_scores_turn": sum_turn_rewards / num_seq if num_seq > 0 else 0.0,
        "fraction_of_samples_properly_ended": (
            sum_end / num_seq if num_seq > 0 else 0.0
        ),
        "advantages_mean": sum_adv / n_valid_token if n_valid_token > 0 else 0.0,
        "advantages_max": adv_max,
        "advantages_min": adv_min,
    }

    if has_values > 0:
        mean_value = (
            total_values_sum / total_values_count if total_values_count > 0 else 0.0
        )
        if total_values_count > 0:
            min_value = -neg_min_value
        else:
            min_value = 0.0
            max_value = 0.0
        rollout_metrics.update(
            {
                "values_mean": mean_value,
                "values_max": max_value,
                "values_min": min_value,
            }
        )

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

    # A single global shift keeps exp finite and preserves relative weights
    # across ranks. Reuse the advantage MAX and SUM collectives for ESS.
    old = rollout_batch.get("recomputed_logprobs")
    rollout = rollout_batch.get("rollout_logprobs")
    extrema = torch.full((3,), -torch.inf, dtype=torch.float32, device=device)
    if valid_adv.numel():
        extrema[0] = -valid_adv.detach().min()
        extrema[1] = valid_adv.detach().max()
    log_weights = None
    if old is not None and rollout is not None and n_valid_token:
        log_weights = old.detach().to(
            device=device, dtype=torch.float32
        ) - rollout.detach().to(device=device, dtype=torch.float32)
        invalid = (~torch.isfinite(log_weights) & mask).any()
        log_weights.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        log_weights.masked_fill_(~mask, -torch.inf)
        extrema[2] = log_weights.max()
    torch.distributed.all_reduce(
        extrema,
        torch.distributed.ReduceOp.MAX,
        group=data_parallel_group,
    )

    # Keep the collective layout identical even when an empty rank lacks logprobs.
    num_seq = prompt_lengths.numel()
    totals = torch.as_tensor(
        [
            sum_plen,
            sum_rlen,
            sum_rewards,
            sum_end,
            sum_adv,
            num_seq,
            n_valid_token,
            old is not None and rollout is not None,
        ],
        dtype=torch.float32,
        device=device,
    )
    if log_weights is not None:
        weights = log_weights.sub_(extrema[2]).exp_()
        ess_stats = torch.stack((invalid, weights.sum(), weights.square().sum()))
    else:
        ess_stats = totals.new_tensor([n_valid_token > 0, 0, 0])
    totals = torch.cat((totals, ess_stats))
    torch.distributed.all_reduce(totals, ReduceOp.SUM, group=data_parallel_group)
    neg_adv_min, adv_max, _ = extrema.tolist()
    (
        sum_plen,
        sum_rlen,
        sum_rewards,
        sum_end,
        sum_adv,
        num_seq,
        n_valid_token,
        ranks_with_weights,
        incomplete_ranks,
        sum_w,
        sum_w2,
    ) = totals.tolist()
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
    if ranks_with_weights and not incomplete_ranks:
        rollout_metrics["importance_sampling_ess_ratio"] = (
            sum_w**2 / (n_valid_token * sum_w2) if n_valid_token else 0.0
        )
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


def vocab_parallel_log_probs_from_logits(logits, labels):
    from megatron.core import tensor_parallel

    return -tensor_parallel.vocab_parallel_cross_entropy(
        vocab_parallel_logits=logits, target=labels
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

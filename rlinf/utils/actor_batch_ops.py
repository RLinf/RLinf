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

"""Framework-agnostic pure functions for unified ragged actor batch processing."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable, ContextManager, Iterator, Optional, Sequence, TypeVar

import numpy as np
import torch

from rlinf.algorithms.loss_scales import restore_source_dp_normalization
from rlinf.algorithms.registry import (
    ADV_REGISTRY,
    calculate_adv_and_returns,
    get_advantage_spec,
)
from rlinf.algorithms.utils import build_dynamic_advantage_kwargs
from rlinf.data.schema.actor_batch import DynamicActorBatch, TokenRows
from rlinf.data.schema.reasoning_results import DynamicRolloutResult, RolloutResult
from rlinf.utils.data_iter_utils import (
    get_iterator_k_split,
    get_seqlen_balanced_partitions,
    split_dynamic_batch_size,
)
from rlinf.utils.distributed import (
    _exchange_chunked_all_to_all,
    compute_unified_rollout_metrics,
    masked_stats,
    normalize_from_stats,
    receive_balanced_groups,
)
from rlinf.utils.metric_utils import compute_dp_staleness_metrics
from rlinf.utils.utils import cpu_dict, validate_valid_token_scale_cfg

_RowT = TypeVar("_RowT")

_TORCH_TO_NUMPY_DTYPE: dict[torch.dtype, np.dtype[Any]] = {
    torch.float32: np.dtype(np.float32),
    torch.float64: np.dtype(np.float64),
    torch.float16: np.dtype(np.float16),
    torch.uint8: np.dtype(np.uint8),
    torch.int8: np.dtype(np.int8),
    torch.int16: np.dtype(np.int16),
    torch.int32: np.dtype(np.int32),
    torch.int64: np.dtype(np.int64),
    torch.bool: np.dtype(np.bool_),
}

# Keep chunked NumPy backing buffers below glibc's default 128 KiB mmap
# threshold so allocations reuse the fast per-thread brk arena without
# triggering per-call mmap/munmap syscalls and kernel page zeroing.
_CHUNK_TARGET_BYTES = 65536


def _iter_chunk_ranges(
    lengths: list[int], chunk_elems: int
) -> Iterator[tuple[int, int, int]]:
    """Yield ``(start, end, total_elems)`` ranges whose sum stays within ``chunk_elems``."""
    n = len(lengths)
    i = 0
    while i < n:
        start = i
        acc = 0
        while i < n:
            row_len = lengths[i]
            if acc > 0 and acc + row_len > chunk_elems:
                break
            acc += row_len
            i += 1
        yield start, i, acc


def _dense_tail_to_token_rows(
    values: Optional[torch.Tensor | list[float]],
    prompt_lengths: list[int],
    response_lengths: list[int],
) -> Optional[TokenRows]:
    """Convert dense response-tail tensors or per-sequence scalars into full-sequence rows."""
    if values is None:
        return None
    n = min(len(prompt_lengths), len(response_lengths))
    if n == 0:
        return []
    prompt_lengths = prompt_lengths[:n]
    response_lengths = response_lengths[:n]

    if isinstance(values, list):
        np_dtype = _TORCH_TO_NUMPY_DTYPE[torch.float32]
        chunk_elems = max(1, _CHUNK_TARGET_BYTES // np_dtype.itemsize)
        rows: TokenRows = []
        for start, end, chunk_tokens in _iter_chunk_ranges(
            [p + r for p, r in zip(prompt_lengths, response_lengths)], chunk_elems
        ):
            if chunk_tokens == 0:
                rows.extend(
                    torch.empty(0, dtype=torch.float32) for _ in range(start, end)
                )
                continue
            buf = np.empty(chunk_tokens, dtype=np_dtype)
            off = 0
            for k in range(start, end):
                p = prompt_lengths[k]
                r = response_lengths[k]
                tl = p + r
                if p > 0:
                    buf[off : off + p] = 0.0
                if r > 0:
                    buf[off + p : off + tl] = float(values[k])
                off += tl
            t_buf = torch.from_numpy(buf)
            rows.extend(
                t_buf.split(
                    [prompt_lengths[k] + response_lengths[k] for k in range(start, end)]
                )
            )
        return rows

    cpu_values = values.detach().cpu()
    dtype = cpu_values.dtype
    np_dtype = _TORCH_TO_NUMPY_DTYPE.get(dtype)

    if cpu_values.ndim == 1:
        vals = cpu_values.tolist()
        if np_dtype is not None:
            chunk_elems = max(1, _CHUNK_TARGET_BYTES // np_dtype.itemsize)
            rows = []
            for start, end, chunk_tokens in _iter_chunk_ranges(
                [p + r for p, r in zip(prompt_lengths, response_lengths)], chunk_elems
            ):
                if chunk_tokens == 0:
                    rows.extend(
                        cpu_values.new_empty(0, dtype=dtype) for _ in range(start, end)
                    )
                    continue
                buf = np.empty(chunk_tokens, dtype=np_dtype)
                off = 0
                for k in range(start, end):
                    p = prompt_lengths[k]
                    r = response_lengths[k]
                    tl = p + r
                    if p > 0:
                        buf[off : off + p] = 0
                    if r > 0:
                        buf[off + p : off + tl] = vals[k]
                    off += tl
                t_buf = torch.from_numpy(buf)
                off = 0
                for k in range(start, end):
                    tl = prompt_lengths[k] + response_lengths[k]
                    rows.append(t_buf.narrow(0, off, tl))
                    off += tl
            return rows
        new_empty = cpu_values.new_empty
        rows = []
        for val, p, r in zip(vals, prompt_lengths, response_lengths):
            tl = p + r
            row = new_empty(tl, dtype=dtype)
            if p > 0:
                row[:p].zero_()
            if r > 0:
                row[p:] = val
            rows.append(row)
        return rows

    max_cols = cpu_values.shape[1]
    if cpu_values.ndim == 2 and np_dtype is not None:
        src_np = cpu_values.numpy()
        chunk_elems = max(1, _CHUNK_TARGET_BYTES // np_dtype.itemsize)
        rows = []
        for start, end, chunk_tokens in _iter_chunk_ranges(
            [p + r for p, r in zip(prompt_lengths, response_lengths)], chunk_elems
        ):
            if chunk_tokens == 0:
                rows.extend(
                    cpu_values.new_empty(0, dtype=dtype) for _ in range(start, end)
                )
                continue
            buf = np.empty(chunk_tokens, dtype=np_dtype)
            off = 0
            for k in range(start, end):
                p = prompt_lengths[k]
                r = response_lengths[k]
                tl = p + r
                if p > 0:
                    buf[off : off + p] = 0
                copy_len = r if r <= max_cols else max_cols
                if copy_len > 0:
                    buf[off + p : off + p + copy_len] = src_np[k, :copy_len]
                pad_len = tl - p - copy_len
                if pad_len > 0:
                    buf[off + p + copy_len : off + tl] = 0
                off += tl
            t_buf = torch.from_numpy(buf)
            rows.extend(
                t_buf.split(
                    [prompt_lengths[k] + response_lengths[k] for k in range(start, end)]
                )
            )
        return rows

    new_empty = cpu_values.new_empty
    rows = []
    for i, (p, r) in enumerate(zip(prompt_lengths, response_lengths)):
        tl = p + r
        row = new_empty(tl, dtype=dtype)
        if p > 0:
            row[:p].zero_()
        copy_len = r if r <= max_cols else max_cols
        if copy_len > 0:
            row.narrow(0, p, copy_len).copy_(cpu_values[i, :copy_len])
        pad_len = tl - p - copy_len
        if pad_len > 0:
            row[p + copy_len :].zero_()
        rows.append(row)
    return rows


def _collective_device(
    dp_group: Optional[torch.distributed.ProcessGroup],
    fallback_device: torch.device | str,
) -> torch.device | str:
    """Resolve the tensor device required by the process group backend."""
    if (
        dp_group is not None
        and torch.distributed.is_initialized()
        and torch.distributed.get_backend(dp_group) == "gloo"
    ):
        return "cpu"
    return fallback_device


def normalize_rollout_result_to_dynamic(
    result: RolloutResult | DynamicRolloutResult,
) -> DynamicRolloutResult:
    """Convert a ``RolloutResult`` into a real-length ``DynamicRolloutResult``.

    ``DynamicRolloutResult`` inputs are returned unchanged. For ``RolloutResult``,
    each sequence becomes its own single-turn trajectory with real-length
    concatenated ``input_ids`` and full-sequence absolute-coordinate token rows.

    Args:
        result: Either a single-turn ``RolloutResult`` or an already dynamic
            ``DynamicRolloutResult``.

    Returns:
        A ``DynamicRolloutResult`` with zero padding on token rows.
    """
    if isinstance(result, DynamicRolloutResult):
        return result
    if not isinstance(result, RolloutResult):
        raise TypeError(
            "Expected RolloutResult or DynamicRolloutResult, "
            f"got {type(result).__name__}."
        )

    prompt_lengths = list(result.prompt_lengths)
    response_lengths = list(result.response_lengths)
    input_ids: list[list[int]] = []
    for prompt, response in zip(result.prompt_ids, result.response_ids):
        if type(prompt) is list and type(response) is list:
            input_ids.append(prompt + response)
        else:
            p_list = (
                prompt.tolist() if isinstance(prompt, torch.Tensor) else list(prompt)
            )
            r_list = (
                response.tolist()
                if isinstance(response, torch.Tensor)
                else list(response)
            )
            input_ids.append(p_list + r_list)

    response_mask: Optional[list[list[bool]]] = None
    if result.response_mask is not None:
        response_mask = []
        for prompt_len, resp_len, mask_row in zip(
            prompt_lengths, response_lengths, result.response_mask
        ):
            if isinstance(mask_row, torch.Tensor):
                sl_t = mask_row[:resp_len]
                resp_flags = (
                    sl_t if sl_t.dtype == torch.bool else sl_t.bool()
                ).tolist()
                if len(resp_flags) < resp_len:
                    resp_flags.extend([False] * (resp_len - len(resp_flags)))
                response_mask.append([False] * prompt_len + resp_flags)
            else:
                sliced_m = mask_row[:resp_len]
                n_mask = len(sliced_m)
                row_mask = [False] * (prompt_len + resp_len)
                if n_mask > 0:
                    row_mask[prompt_len : prompt_len + n_mask] = map(bool, sliced_m)
                response_mask.append(row_mask)

    rollout_logprobs: Optional[list[list[float]]] = None
    if result.rollout_logprobs is not None:
        rollout_logprobs = []
        for resp_len, lp_row in zip(response_lengths, result.rollout_logprobs):
            if isinstance(lp_row, torch.Tensor):
                sl_lp = lp_row[:resp_len]
                sliced_lp = (
                    sl_lp if sl_lp.is_floating_point() else sl_lp.float()
                ).tolist()
            else:
                sliced_lp = list(map(float, lp_row[:resp_len]))
            if len(sliced_lp) < resp_len:
                sliced_lp.extend([0.0] * (resp_len - len(sliced_lp)))
            rollout_logprobs.append(sliced_lp)

    rewards: Optional[torch.Tensor | list[float]] = None
    if result.rewards is not None:
        if torch.is_tensor(result.rewards):
            detached = result.rewards.detach()
            rewards = (
                detached.clone()
                if detached.device.type == "cpu"
                else detached.cpu().clone()
            )
        else:
            rewards = list(result.rewards)

    multi_modal_inputs: Optional[list[Optional[dict[str, Any]]]] = None
    if result.multi_modal_inputs is not None and any(
        item is not None for item in result.multi_modal_inputs
    ):
        multi_modal_inputs = list(result.multi_modal_inputs)

    return DynamicRolloutResult(
        num_sequence=result.num_sequence,
        group_size=result.group_size,
        idx_to_traj=list(range(result.num_sequence)),
        input_ids=input_ids,
        rollout_logprobs=rollout_logprobs,
        recomputed_logprobs=_dense_tail_to_token_rows(
            result.recomputed_logprobs, prompt_lengths, response_lengths
        ),
        ref_logprobs=_dense_tail_to_token_rows(
            result.ref_logprobs, prompt_lengths, response_lengths
        ),
        prompt_lengths=prompt_lengths,
        response_lengths=response_lengths,
        is_end=list(result.is_end),
        rewards=rewards,
        advantages=_dense_tail_to_token_rows(
            result.advantages, prompt_lengths, response_lengths
        ),
        values=_dense_tail_to_token_rows(
            result.values, prompt_lengths, response_lengths
        ),
        returns=_dense_tail_to_token_rows(
            result.returns, prompt_lengths, response_lengths
        ),
        group_id=result.group_id,
        task_name=result.task_name,
        response_mask=response_mask,
        multi_modal_inputs=multi_modal_inputs,
    )


def receive_step_groups(
    channel: Any,
    count: int,
    *,
    receive_fn: Optional[Callable[[], RolloutResult | DynamicRolloutResult]] = None,
    payload_channels: Optional[list[Any]] = None,
    cfg: Optional[Any] = None,
    processor_factory: Optional[Callable[[], Any]] = None,
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_rank: Optional[int] = None,
    dp_balance_mode: str = "none",
    timer_ctx: Optional[Callable[[str], ContextManager]] = None,
) -> list[DynamicRolloutResult]:
    """Receive one step's rollout groups, normalize to dynamic format, and optionally balance.

    Args:
        channel: Input rollout channel providing ``RolloutResult``,
            ``DynamicRolloutResult``, or ``GroupDelivery`` items.
        count: Number of group items to read from ``channel``.
        receive_fn: Optional custom single-item fetch callable (e.g. a worker's
            ``_receive_rollout_result``). When omitted, fetches from ``channel``
            (using ``receive_rollout_result`` when ``cfg`` or ``payload_channels``
            is supplied).
        payload_channels: Optional SessionServer payload channels for
            out-of-band ``GroupDelivery`` assembly.
        cfg: Optional RLinf config required when assembling ``GroupDelivery``.
        processor_factory: Optional lazy HuggingFace processor factory for
            multimodal payload assembly.
        dp_group: Data-parallel process group connecting DP data-I/O ranks.
        dp_rank: Rank inside ``dp_group`` (inferred when omitted).
        dp_balance_mode: One of ``"none"``, ``"group"``, or ``"sample"``.
            Group-level DP balancing runs here only when ``"group"`` is set.
        timer_ctx: Optional named timer context factory.

    Returns:
        Normalized list of ``DynamicRolloutResult`` objects for this DP rank.
    """
    if dp_balance_mode not in ("none", "group", "sample"):
        raise ValueError(
            "dp_balance_mode must be one of 'none', 'group', or 'sample', "
            f"got {dp_balance_mode!r}."
        )
    if receive_fn is None and payload_channels is not None and cfg is None:
        raise ValueError("cfg is required when payload_channels is provided.")

    def _fetch_one() -> DynamicRolloutResult:
        if receive_fn is not None:
            raw = receive_fn()
        elif cfg is not None:
            from rlinf.workers.rollout.session_server.assembly import (
                receive_rollout_result,
            )

            raw = receive_rollout_result(
                channel,
                payload_channels,
                cfg,
                processor_factory=processor_factory,
            )
        else:
            raw = channel.get()
        return normalize_rollout_result_to_dynamic(raw)

    is_local = bool(channel.is_local)
    if not is_local and dp_balance_mode == "group" and dp_group is None:
        raise ValueError(
            "dp_group is required when dp_balance_mode='group' on a non-local channel."
        )
    resolved_rank = dp_rank
    if not is_local and resolved_rank is None and dp_group is not None:
        resolved_rank = torch.distributed.get_rank(dp_group)

    if is_local or (dp_balance_mode != "group" and resolved_rank is None):
        return [_fetch_one() for _ in range(count)]

    return receive_balanced_groups(
        _fetch_one,
        count,
        is_local=False,
        source_rank=resolved_rank,
        dp_group=dp_group,
        balance=(dp_balance_mode == "group"),
        timer_ctx=timer_ctx,
    )


def normalize_ragged_advantages(
    advantages: TokenRows,
    response_mask: TokenRows,
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
    device: torch.device | str = "cpu",
) -> TokenRows:
    """Normalize ragged advantages across all valid tokens in the DP group.

    Non-response positions are explicitly masked to zero. Empty local ranks still
    participate in the DP reduction so collectives never deadlock.

    Args:
        advantages: Per-sequence advantage tensors at absolute token positions.
        response_mask: Per-sequence boolean masks aligned with ``advantages``.
        dp_group: Optional data-parallel process group for global statistics.
        device: Preferred collective device when using NCCL.

    Returns:
        Normalized CPU float32 advantage rows matching input lengths.
    """
    reduce_device = _collective_device(dp_group, device)
    if advantages:
        flat_adv = torch.cat([row.detach().cpu() for row in advantages])
        flat_mask = torch.cat([mask.detach().cpu().bool() for mask in response_mask])
        stats = masked_stats(flat_adv, flat_mask).to(device=reduce_device)
    else:
        stats = torch.zeros(3, dtype=torch.float64, device=reduce_device)

    if dp_group is not None and torch.distributed.is_initialized():
        torch.distributed.all_reduce(
            stats, op=torch.distributed.ReduceOp.SUM, group=dp_group
        )

    stats_cpu = stats.cpu()
    if stats_cpu[0].item() <= 0.0:
        return [
            torch.zeros(row.shape, dtype=torch.float32, device="cpu")
            for row in advantages
        ]

    normalized: TokenRows = []
    for adv_row, mask_row in zip(advantages, response_mask):
        cpu_adv = adv_row.detach().cpu()
        cpu_mask = mask_row.detach().cpu().bool()
        norm_row = normalize_from_stats(cpu_adv, stats_cpu)
        normalized.append(torch.where(cpu_mask, norm_row, torch.zeros_like(norm_row)))
    return normalized


def balance_ragged_samples(
    batch: DynamicActorBatch,
    dp_group: torch.distributed.ProcessGroup,
) -> DynamicActorBatch:
    """Redistribute ragged ``DynamicActorBatch`` rows across DP ranks by token length.

    Uses Karmarkar-Karp balanced partitioning on real sequence lengths and
    transfers remote rows via bounded-memory chunked ``all_to_all_single``.

    Args:
        batch: Local CPU ``DynamicActorBatch`` on this DP rank.
        dp_group: Process group connecting the DP data-I/O ranks.

    Returns:
        A balanced ``DynamicActorBatch`` containing the rows assigned to this rank.
    """
    world_size = torch.distributed.get_world_size(dp_group)
    rank = torch.distributed.get_rank(dp_group)
    if world_size == 1:
        return batch

    local_costs = [len(row) for row in batch["input_ids"]]
    local_schema = {key: isinstance(val, list) for key, val in batch.items()}
    gathered_meta: list[Any] = [None] * world_size
    torch.distributed.all_gather_object(
        gathered_meta, (local_costs, local_schema), group=dp_group
    )

    all_rank_costs: list[list[int]] = [item[0] for item in gathered_meta]
    non_empty_schemas = [
        {key: is_list for key, is_list in schema.items() if key != "multi_modal_inputs"}
        for costs, schema in gathered_meta
        if costs
    ]
    if non_empty_schemas:
        ref_schema = non_empty_schemas[0]
        for schema in non_empty_schemas[1:]:
            if schema != ref_schema:
                raise ValueError(
                    "Cross-rank schema mismatch in balance_ragged_samples: "
                    f"expected columns {sorted(ref_schema)}, got {sorted(schema)}."
                )
    column_is_list: dict[str, bool] = {}
    for costs, schema in gathered_meta:
        if not costs:
            continue
        for key, is_list in schema.items():
            if key not in column_is_list:
                column_is_list[key] = is_list

    global_costs = sum(all_rank_costs, [])
    total_rows = len(global_costs)
    if total_rows == 0:
        return batch

    if total_rows < world_size:
        partitions: list[list[int]] = [[i] for i in range(total_rows)] + [
            [] for _ in range(world_size - total_rows)
        ]
    else:
        partitions = get_seqlen_balanced_partitions(
            global_costs,
            k_partitions=world_size,
            equal_size=(total_rows % world_size == 0),
        )

    start_idx = sum(len(rank_costs) for rank_costs in all_rank_costs[:rank])
    destination = {
        idx: target for target, part in enumerate(partitions) for idx in part
    }

    outgoing: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(world_size)]
    owned: dict[int, dict[str, Any]] = {}
    num_local = len(local_costs)
    for local_idx in range(num_local):
        global_idx = start_idx + local_idx
        row_record: dict[str, Any] = {}
        for key, value in batch.items():
            item = value[local_idx]
            if torch.is_tensor(item):
                item = item.detach().cpu()
            row_record[key] = item
        target = destination[global_idx]
        if target == rank:
            owned[global_idx] = row_record
        else:
            outgoing[target].append((global_idx, row_record))

    owned.update(_exchange_chunked_all_to_all(outgoing, dp_group))

    ordered_rows = [owned[idx] for idx in partitions[rank]]
    if not ordered_rows:
        empty_batch: DynamicActorBatch = {}
        for key, value in batch.items():
            if key == "multi_modal_inputs":
                continue
            if isinstance(value, list):
                empty_batch[key] = []
            elif torch.is_tensor(value):
                empty_batch[key] = value.new_zeros((0, *value.shape[1:])).cpu()
        return empty_batch

    balanced: DynamicActorBatch = {}
    for key, is_list in column_is_list.items():
        if key == "multi_modal_inputs":
            mm_values = [row.get(key) for row in ordered_rows]
            if any(item is not None for item in mm_values):
                balanced[key] = mm_values
            continue
        if not all(key in row for row in ordered_rows):
            raise ValueError(
                f"Cross-rank schema mismatch in balance_ragged_samples: "
                f"column {key!r} is missing from some transferred rows."
            )
        if is_list:
            balanced[key] = [row[key] for row in ordered_rows]
        else:
            balanced[key] = torch.stack([row[key] for row in ordered_rows], dim=0)
    return balanced


def prepare_actor_step_batch(
    batch: DynamicActorBatch,
    *,
    algorithm_cfg: Any,
    task_type: str,
    device: torch.device | str,
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_world_size: int = 1,
    rollout_batch_size: Optional[int] = None,
    sequence_length: Optional[int] = None,
    kl_beta: float = 0.0,
    kl_penalty_type: str = "",
    loss_scale_fns: Sequence[
        Callable[[dict[str, Any], DynamicActorBatch], DynamicActorBatch]
    ] = (),
    pack_traj: bool = False,
    dp_balance_mode: str = "none",
    fixed_ppo_targets: bool = False,
    compute_metrics: bool = False,
    metrics_group: Optional[torch.distributed.ProcessGroup] = None,
    flops_calculator: Any = None,
    rollout_results: Optional[Sequence[DynamicRolloutResult]] = None,
    version: Optional[int] = None,
    group_size_override: Optional[int] = None,
    timer_ctx: Optional[Callable[[str], ContextManager]] = None,
) -> tuple[DynamicActorBatch, Optional[dict[str, Any]]]:
    """Run the shared step-level batch preparation pipeline for FSDP and Megatron actors.

    Pipeline order:
      1. Compute advantages/returns (unless pre-supplied by a critic worker).
      2. Initialize per-token ``loss_scales`` from ``response_mask``.
      3. Optionally apply global cross-DP advantage normalization.
      4. Optionally compute canonical rollout metrics, FLOPs, and staleness metrics.
      5. Apply ``loss_scales`` transforms, optional trajectory folding (``pack_traj``),
         valid-token/critic scale reset, and source-DP normalization restoration.
      6. Drop ``idx_to_traj`` and ``extra:*`` metadata columns.
      7. Optionally run sample-level DP load balancing when
         ``dp_balance_mode == "sample"``.

    Returns:
        Tuple of ``(prepared_batch, rollout_metrics)``.
    """
    if dp_balance_mode not in ("none", "group", "sample"):
        raise ValueError(
            "dp_balance_mode must be one of 'none', 'group', or 'sample', "
            f"got {dp_balance_mode!r}."
        )

    reduce_device = _collective_device(dp_group, device)

    if fixed_ppo_targets:
        if batch.get("advantages") is None:
            raise ValueError(
                "Critic-owned PPO advantages are missing from the actor batch."
            )
    elif batch.get("advantages") is None:
        if not batch["input_ids"]:
            batch["advantages"] = []
            adv_type = algorithm_cfg.get("adv_type")
            if (
                isinstance(adv_type, str)
                and adv_type.lower() in ADV_REGISTRY
                and get_advantage_spec(adv_type).requires_critic
            ):
                batch["returns"] = []
        else:
            adv_timer = (
                timer_ctx("compute_advantages_and_returns")
                if timer_ctx is not None
                else nullcontext()
            )
            with adv_timer:
                adv_kwargs = build_dynamic_advantage_kwargs(
                    batch,
                    algorithm_cfg,
                    task_type=task_type,
                    device=device,
                    kl_beta=kl_beta,
                    kl_penalty_type=kl_penalty_type,
                    sequence_length=sequence_length,
                    normalize_advantages=False,
                )
                if group_size_override is not None:
                    adv_kwargs["group_size"] = group_size_override
                advantages, returns = calculate_adv_and_returns(**adv_kwargs)
                batch["advantages"] = [row.detach().cpu() for row in advantages]
                if returns is not None:
                    batch["returns"] = [row.detach().cpu() for row in returns]

    batch["loss_scales"] = [
        mask.to(dtype=torch.float32) for mask in batch["response_mask"]
    ]

    adv_type_name = str(algorithm_cfg.get("adv_type", "")).lower()
    should_normalize = (
        bool(algorithm_cfg.get("normalize_advantages", False))
        or adv_type_name == "reinpp"
    )
    if should_normalize and not fixed_ppo_targets:
        batch["advantages"] = normalize_ragged_advantages(
            batch["advantages"],
            batch["response_mask"],
            dp_group=dp_group,
            device=reduce_device,
        )

    rollout_metrics: Optional[dict[str, Any]] = None
    if compute_metrics:
        metric_device = _collective_device(metrics_group, device)
        metrics, total_prompt_lengths, total_decode_lengths = (
            compute_unified_rollout_metrics(
                batch,
                data_parallel_group=metrics_group,
                device=metric_device,
            )
        )
        rollout_metrics = cpu_dict(metrics)
        if flops_calculator is not None:
            rollout_tflops = (
                flops_calculator.flops_generate(
                    total_prompt_lengths, total_decode_lengths
                )
                .float()
                .sum()
                .item()
                / 1e12
            )
            inference_tflops = (
                flops_calculator.flops_inference(
                    total_prompt_lengths + total_decode_lengths
                )
                .float()
                .sum()
                .item()
                / 1e12
            )
            rollout_metrics.update(
                {
                    "rollout_tflops": rollout_tflops,
                    "inference_tflops": inference_tflops,
                    "training_tflops": inference_tflops * 3,
                }
            )
        if rollout_results is not None:
            staleness_metrics = compute_dp_staleness_metrics(
                rollout_results, version, metrics_group
            )
            if staleness_metrics is not None:
                rollout_metrics.update(staleness_metrics)

    if fixed_ppo_targets and loss_scale_fns:
        raise ValueError(
            "critic.use_critic_model=True cannot be combined with "
            f"non-empty algorithm.loss_scales={algorithm_cfg.get('loss_scales')!r}."
        )

    if rollout_batch_size is not None:
        actor_global_batch_size = (
            rollout_batch_size
            * algorithm_cfg.get("group_size", 1)
            / algorithm_cfg.get("n_minibatches", 1)
        )
    else:
        if loss_scale_fns:
            raise ValueError(
                "rollout_batch_size is required when algorithm.loss_scales is non-empty."
            )
        actor_global_batch_size = (
            len(batch["input_ids"])
            * dp_world_size
            / algorithm_cfg.get("n_minibatches", 1)
        )

    scale_context: dict[str, Any] = {
        "folding_scale": [],
        "enable_scale_of_group": False,
        "actor_global_batch_size": actor_global_batch_size,
        "data_parallel_world_size": dp_world_size,
    }
    use_valid_token_scale = validate_valid_token_scale_cfg(algorithm_cfg)
    for loss_scale_fn in loss_scale_fns:
        batch = loss_scale_fn(scale_context, batch)
    if pack_traj:
        batch = DynamicRolloutResult.pack_traj_batch(scale_context, batch)
        if fixed_ppo_targets or use_valid_token_scale:
            batch["loss_scales"] = [
                mask.to(dtype=torch.float32) for mask in batch["response_mask"]
            ]
    if dp_group is not None:
        restore_source_dp_normalization(batch, scale_context, dp_group, reduce_device)

    prior_source_dp = batch.get("extra:source_dp")
    if (
        dp_balance_mode == "sample"
        and dp_group is not None
        and "group_level" in scale_context["folding_scale"]
    ):
        local_has_remote = int(
            prior_source_dp is not None
            and prior_source_dp.numel() > 0
            and bool((prior_source_dp != torch.distributed.get_rank(dp_group)).any())
        )
        remote_flag = torch.tensor(
            local_has_remote, dtype=torch.int32, device=reduce_device
        )
        torch.distributed.all_reduce(
            remote_flag, op=torch.distributed.ReduceOp.MAX, group=dp_group
        )
        if int(remote_flag.item()) > 0:
            raise ValueError(
                "dp_balance_mode='sample' with group_level loss scaling cannot be "
                "combined with prior cross-rank group DP balancing (extra:source_dp)."
            )

    for key in list(batch.keys()):
        if key == "idx_to_traj" or key.startswith("extra:"):
            batch.pop(key, None)

    if dp_balance_mode == "sample" and dp_group is not None:
        rescale_group_level = "group_level" in scale_context["folding_scale"]
        if rescale_group_level:
            pre_n = len(batch["input_ids"])
            batch["extra:_pre_sample_balance_n"] = torch.full(
                (pre_n,), float(pre_n), dtype=torch.float32
            )
        balance_ctx = (
            timer_ctx("sample_dp_balance") if timer_ctx is not None else nullcontext()
        )
        with balance_ctx:
            batch = balance_ragged_samples(batch, dp_group)
        if rescale_group_level:
            pre_counts = batch.pop("extra:_pre_sample_balance_n")
            post_n = len(batch["input_ids"])
            if post_n > 0:
                ratios = float(post_n) / pre_counts
                batch["advantages"] = [
                    row * ratio for row, ratio in zip(batch["advantages"], ratios)
                ]

    return batch, rollout_metrics


def split_ragged_microbatches(
    batch: DynamicActorBatch,
    *,
    enable_dynamic_batch_size: bool,
    max_tokens_per_mbs: Optional[int] = None,
    split_num: int = 1,
    cp_world_size: int = 1,
    vpp_world_size: Optional[int] = 1,
    microbatch_group_size_per_vp_stage: int = 1,
    alignment: int = 1,
) -> tuple[Iterator[DynamicActorBatch], int, int, Optional[list[list[int]]]]:
    """Split a ragged ``DynamicActorBatch`` into microbatches for forward/backward.

    Args:
        batch: Ragged actor batch to split.
        enable_dynamic_batch_size: If True, pack rows by token budget up to
            ``max_tokens_per_mbs`` using aligned effective sequence lengths.
        max_tokens_per_mbs: Token budget per microbatch when dynamic batch sizing
            is enabled.
        split_num: Number of microbatches when dynamic batch sizing is disabled.
        cp_world_size: Context-parallel world size (1 for FSDP).
        vpp_world_size: Virtual pipeline-parallel world size (1 for FSDP).
        microbatch_group_size_per_vp_stage: VPP schedule divisibility constraint.
        alignment: Per-row sequence alignment boundary (e.g. ``tp * (2 * cp if cp > 1 else 1)``).

    Returns:
        Tuple of ``(batch_iter, total_seqlen, num_microbatches, dbs_indices)``.
    """
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}.")
    if enable_dynamic_batch_size:
        if max_tokens_per_mbs is None:
            raise ValueError(
                "max_tokens_per_mbs must be set when enable_dynamic_batch_size=True."
            )
        raw_lengths = torch.tensor(
            [len(row) for row in batch["input_ids"]], dtype=torch.int64
        )
        effective_lengths = ((raw_lengths + alignment - 1) // alignment) * alignment
        return split_dynamic_batch_size(
            batch=batch,
            cp_world_size=cp_world_size,
            vpp_world_size=vpp_world_size,
            max_tokens_per_mbs=max_tokens_per_mbs,
            microbatch_group_size_per_vp_stage=microbatch_group_size_per_vp_stage,
            seq_len_effective=effective_lengths,
        )

    total_seqlen = sum(len(row) for row in batch["input_ids"])
    batch_iter = get_iterator_k_split(
        batch, num_splits=split_num, enforce_divisible_batch=False
    )
    return batch_iter, total_seqlen, split_num, None


def restore_ragged_order(
    rows: list[_RowT],
    dbs_indices: Optional[list[list[int]]],
) -> list[_RowT]:
    """Restore per-row forward outputs from dynamic-batch-size partition order.

    Args:
        rows: Flattened list of per-row outputs produced across microbatches.
        dbs_indices: Partition index lists returned by ``split_ragged_microbatches``,
            or ``None`` when no reordering occurred.

    Returns:
        Rows ordered by their original pre-split batch index.
    """
    if dbs_indices is None:
        return rows
    flat_indices = sum(dbs_indices, [])
    if len(flat_indices) != len(rows):
        raise ValueError(
            f"Dynamic batch size index count ({len(flat_indices)}) does not "
            f"match row output count ({len(rows)})."
        )
    restored: list[Any] = [None] * len(rows)
    for original_index, row in zip(flat_indices, rows):
        restored[original_index] = row
    return restored

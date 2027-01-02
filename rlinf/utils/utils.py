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

import atexit
import gc
import importlib
import math
import os
import random
import sys
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial, wraps
from typing import Any, Callable, Iterable, Literal, NamedTuple, Optional, overload

import numpy as np
import torch
import torch.distributed
import torch.nn.functional as F

from rlinf.hybrid_engines.fsdp import DTensor, Replicate, Shard
from rlinf.scheduler import Worker
from rlinf.utils.metric_utils import compute_loss_mask


def clear_memory(sync=True):
    if sync:
        Worker.torch_platform.synchronize()
    gc.collect()
    Worker.torch_platform.ipc_collect()
    Worker.torch_platform.empty_cache()


def apply_func_to_dict(func, dictionary):
    return {k: func(v) for k, v in dictionary.items()}


def move_to_device_if_tensor(device, item):
    if torch.is_tensor(item):
        item = item.to(device)
    return item


cuda_dict = partial(apply_func_to_dict, partial(move_to_device_if_tensor, "cuda"))
cpu_dict = partial(apply_func_to_dict, partial(move_to_device_if_tensor, "cpu"))
_UINT32_MOD = 2**32


_COALESCE_ALIGN = 16
_COALESCE_DIRECT_BYTES = 32 * 1024 * 1024
_COALESCE_MAX_RECV_BYTES = 256 * 1024 * 1024


class _DirectShardSpec(NamedTuple):
    idx: int
    shape: tuple[int, ...]
    chunk_len: int
    local: torch.Tensor
    out_dtype: torch.dtype
    pg: torch.distributed.ProcessGroup
    device: torch.device


class _CoalescedShardSpec(NamedTuple):
    idx: int
    shape: tuple[int, ...]
    shard_dim: int
    chunk_len: int
    outer: int
    inner: int
    local: torch.Tensor
    out_dtype: torch.dtype
    padded_bytes: int


class _CoalescedSlot(NamedTuple):
    spec: _CoalescedShardSpec
    offset: int


def _align_up(offset: int) -> int:
    return (offset + _COALESCE_ALIGN - 1) & ~(_COALESCE_ALIGN - 1)


def _copy_tensors_batched(dsts: list[torch.Tensor], srcs: list[torch.Tensor]) -> None:
    """Copy paired tensors via fused ``_foreach_copy_`` launches grouped by dtype."""
    if not dsts:
        return
    if len(dsts) == 1:
        dsts[0].copy_(srcs[0])
        return
    groups: dict[
        tuple[torch.dtype, torch.dtype],
        tuple[list[torch.Tensor], list[torch.Tensor]],
    ] = {}
    for dst, src in zip(dsts, srcs):
        key = (dst.dtype, src.dtype)
        pair = groups.get(key)
        if pair is None:
            groups[key] = ([dst], [src])
        else:
            pair[0].append(dst)
            pair[1].append(src)
    for g_dsts, g_srcs in groups.values():
        if len(g_dsts) == 1:
            g_dsts[0].copy_(g_srcs[0])
            continue
        try:
            torch._foreach_copy_(g_dsts, g_srcs)  # pyright: ignore[reportPrivateImportUsage]
        except RuntimeError:
            for dst, src in zip(g_dsts, g_srcs):
                dst.copy_(src)


def _gather_direct_shard0(
    entries: Sequence[_DirectShardSpec],
    results: list[torch.Tensor | None],
    *,
    discard_output: bool,
) -> None:
    """Gather large ``Shard(0)`` tensors directly into their output tensors."""
    for entry in entries:
        group_size = torch.distributed.get_world_size(entry.pg)
        dim_len = entry.shape[0]
        local_det = entry.local.detach()
        if local_det.shape[0] == entry.chunk_len:
            send_tensor = (
                local_det
                if local_det.dtype == entry.out_dtype and local_det.is_contiguous()
                else local_det.to(dtype=entry.out_dtype).contiguous()
            )
        else:
            send_tensor = torch.empty(
                (entry.chunk_len, *entry.shape[1:]),
                dtype=entry.out_dtype,
                device=entry.device,
            )
            if local_det.shape[0] > 0:
                send_tensor[: local_det.shape[0]].copy_(local_det)
        recv_full = torch.empty(
            (group_size * entry.chunk_len, *entry.shape[1:]),
            dtype=entry.out_dtype,
            device=entry.device,
        )
        # View as 1-D uint8 so NCCL, Gloo, and HCCL accept all dtypes (including FP8 on sm80).
        torch.distributed.all_gather_into_tensor(
            recv_full.reshape(-1).view(torch.uint8),
            send_tensor.reshape(-1).view(torch.uint8),
            group=entry.pg,
        )
        del send_tensor
        if discard_output:
            del recv_full
            continue
        results[entry.idx] = (
            recv_full
            if group_size * entry.chunk_len == dim_len
            else recv_full[:dim_len]
        )


def _plan_coalesced_batches(
    entries: Sequence[_CoalescedShardSpec],
    group_size: int,
) -> list[tuple[int, list[_CoalescedSlot]]]:
    """Split coalesced shard entries into aligned sub-batches capped by receive bytes."""
    sub_batches: list[tuple[int, list[_CoalescedSlot]]] = []
    cur_layout: list[_CoalescedSlot] = []
    offset = 0
    for spec in entries:
        aligned_off = _align_up(offset)
        next_per_rank = _align_up(aligned_off + spec.padded_bytes)
        if cur_layout and group_size * next_per_rank > _COALESCE_MAX_RECV_BYTES:
            sub_batches.append((_align_up(offset), cur_layout))
            cur_layout = []
            offset = 0
            aligned_off = 0
        cur_layout.append(_CoalescedSlot(spec=spec, offset=aligned_off))
        offset = aligned_off + spec.padded_bytes
    if cur_layout:
        sub_batches.append((_align_up(offset), cur_layout))
    return sub_batches


def _gather_coalesced_batch(
    pg: torch.distributed.ProcessGroup,
    device: torch.device,
    group_size: int,
    per_rank_bytes: int,
    layout: Sequence[_CoalescedSlot],
    results: list[torch.Tensor | None],
    *,
    discard_output: bool,
) -> None:
    """Pack one sub-batch into a uint8 buffer, all-gather, and unpack in O(N)."""
    send_buf = torch.empty((per_rank_bytes,), dtype=torch.uint8, device=device)
    pack_dsts: list[torch.Tensor] = []
    pack_srcs: list[torch.Tensor] = []
    for spec, off in layout:
        local_det = spec.local.detach()
        if local_det.numel() == 0:
            continue
        if spec.shard_dim == 0 or local_det.shape[spec.shard_dim] == spec.chunk_len:
            src = local_det if local_det.is_contiguous() else local_det.contiguous()
            local_bytes = src.numel() * spec.out_dtype.itemsize
            dst = (
                send_buf[off : off + local_bytes]
                .view(spec.out_dtype)
                .reshape(src.shape)
            )
            pack_dsts.append(dst)
            pack_srcs.append(src)
        else:
            local_len = local_det.shape[spec.shard_dim]
            slot = (
                send_buf[off : off + spec.padded_bytes]
                .view(spec.out_dtype)
                .reshape(spec.outer, spec.chunk_len, spec.inner)
            )
            slot[:, :local_len, :].copy_(
                local_det.reshape(spec.outer, local_len, spec.inner)
            )
    _copy_tensors_batched(pack_dsts, pack_srcs)
    del pack_dsts, pack_srcs

    # Keep recv_buf 1-D for all_gather_into_tensor so both NCCL and Gloo accept it.
    recv_buf = torch.empty(
        (group_size * per_rank_bytes,), dtype=torch.uint8, device=device
    )
    torch.distributed.all_gather_into_tensor(recv_buf, send_buf, group=pg)
    del send_buf
    if discard_output:
        del recv_buf
        return

    recv_2d = recv_buf.view(group_size, per_rank_bytes)
    unpack_dsts: list[torch.Tensor] = []
    unpack_srcs: list[torch.Tensor] = []
    for spec, off in layout:
        dim_len = spec.shape[spec.shard_dim]
        if spec.shard_dim == 0:
            full = torch.empty(spec.shape, dtype=spec.out_dtype, device=device)
            results[spec.idx] = full
            full_u8 = full.reshape(-1).view(torch.uint8)
            row_bytes = spec.inner * spec.out_dtype.itemsize
            # At most 2 views per tensor (all full-chunk ranks + optional tail rank),
            # keeping unpack O(N) even at large world_size.
            num_full_ranks = dim_len // spec.chunk_len
            full_bytes = num_full_ranks * spec.padded_bytes
            if num_full_ranks > 0:
                unpack_dsts.append(
                    full_u8[:full_bytes].view(num_full_ranks, spec.padded_bytes)
                )
                unpack_srcs.append(
                    recv_2d[:num_full_ranks, off : off + spec.padded_bytes]
                )
            rem_len = dim_len - num_full_ranks * spec.chunk_len
            if rem_len > 0:
                rem_bytes = rem_len * row_bytes
                unpack_dsts.append(full_u8[full_bytes:])
                unpack_srcs.append(recv_2d[num_full_ranks, off : off + rem_bytes])
        else:
            gathered = (
                recv_2d[:, off : off + spec.padded_bytes]
                .contiguous()
                .view(spec.out_dtype)
                .reshape(group_size, spec.outer, spec.chunk_len, spec.inner)
            )
            results[spec.idx] = (
                gathered.transpose(0, 1)
                .reshape(spec.outer, group_size * spec.chunk_len, spec.inner)[
                    :, :dim_len, :
                ]
                .contiguous()
                .reshape(spec.shape)
            )
    _copy_tensors_batched(unpack_dsts, unpack_srcs)
    del unpack_dsts, unpack_srcs, recv_2d, recv_buf


def _gather_coalesced_shards(
    coalesced_groups: Mapping[
        tuple[torch.distributed.ProcessGroup, torch.device],
        Sequence[_CoalescedShardSpec],
    ],
    results: list[torch.Tensor | None],
    *,
    discard_output: bool,
) -> None:
    """Coalesce and gather each ``(process_group, device)`` shard group in sub-batches."""
    for (pg, device), entries in coalesced_groups.items():
        group_size = torch.distributed.get_world_size(pg)
        for per_rank_bytes, layout in _plan_coalesced_batches(entries, group_size):
            _gather_coalesced_batch(
                pg,
                device,
                group_size,
                per_rank_bytes,
                layout,
                results,
                discard_output=discard_output,
            )


def materialize_tensor(tensor: torch.Tensor | DTensor) -> torch.Tensor:
    """Materialize a DTensor into a dense tensor, or return tensors as-is."""
    if isinstance(tensor, DTensor):
        return tensor.full_tensor()
    assert isinstance(tensor, torch.Tensor), "Expected a torch.Tensor or DTensor"
    return tensor


@overload
def materialize_tensors(
    tensors: Sequence[torch.Tensor | DTensor],
    *,
    dtypes: Sequence[torch.dtype | None] | None = None,
    discard_output: Literal[False] = False,
) -> list[torch.Tensor]: ...


@overload
def materialize_tensors(
    tensors: Sequence[torch.Tensor | DTensor],
    *,
    dtypes: Sequence[torch.dtype | None] | None = None,
    discard_output: Literal[True],
) -> list[None]: ...


@overload
def materialize_tensors(
    tensors: Sequence[torch.Tensor | DTensor],
    *,
    dtypes: Sequence[torch.dtype | None] | None = None,
    discard_output: bool,
) -> list[torch.Tensor | None]: ...


@torch.no_grad()
def materialize_tensors(
    tensors: Sequence[torch.Tensor | DTensor],
    *,
    dtypes: Sequence[torch.dtype | None] | None = None,
    discard_output: bool = False,
) -> list[torch.Tensor | None]:
    """Materialize a sequence of tensors/DTensors with coalesced FSDP2 all-gather.

    Small/medium single-dimension ``Shard`` DTensors sharing a process group and
    device are cast to their target floating-point dtypes on local shards,
    packed into bounded 16-byte-aligned buffers (capped at 256 MiB per receive
    buffer), gathered with ``all_gather_into_tensor``, and unpacked in O(N)
    batched copies. Large ``Shard(0)`` DTensors (>= 32 MiB target size) gather
    directly into their output tensors after pre-gather casting to avoid extra
    ``recv_buf`` memory and unpack D2D copies. Plain, replicated, and size-1
    sharded tensors avoid collective traffic; multi-dim, partial, or
    non-standard placements fall back to ``DTensor.full_tensor()``.

    Args:
        tensors: Tensors or DTensors to materialize in order. All ranks in a
            DTensor's process group must pass entries in the same order.
        dtypes: Optional per-tensor target dtype applied to floating-point
            tensors before gathering. Non-floating tensors keep their dtype.
        discard_output: When ``True``, still participate in all required
            collectives but skip allocating and unpacking dense outputs.

    Returns:
        Dense tensors matching ``tensors`` order (or ``None`` entries when
        ``discard_output=True``).
    """
    if not tensors:
        return []
    if dtypes is not None and len(dtypes) != len(tensors):
        raise ValueError(
            f"Expected dtypes length {len(tensors)} to match tensors, got {len(dtypes)}."
        )

    results: list[torch.Tensor | None] = [None] * len(tensors)
    direct_entries: list[_DirectShardSpec] = []
    # Coalesced single-shard groups keyed by (process_group, device) in first-seen order.
    coalesced_groups: dict[
        tuple[torch.distributed.ProcessGroup, torch.device],
        list[_CoalescedShardSpec],
    ] = {}
    fallback_entries: list[tuple[int, DTensor, torch.dtype]] = []

    # Phase 1: Classify tensors into zero-comm fast paths, coalesced 1-D Shard
    # groups, and generic DTensor.full_tensor() fallbacks.
    for idx, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"Expected torch.Tensor or DTensor at index {idx}, got {type(tensor).__name__}."
            )
        req_dtype = dtypes[idx] if dtypes is not None else None
        out_dtype = (
            req_dtype
            if req_dtype is not None and tensor.is_floating_point()
            else tensor.dtype
        )
        if not isinstance(tensor, DTensor):
            if not discard_output:
                results[idx] = (
                    tensor.to(out_dtype)
                    if tensor.dtype != out_dtype
                    else (tensor.detach() if tensor.requires_grad else tensor)
                )
            continue

        mesh = tensor.device_mesh
        placements = tensor.placements
        active_shards: list[tuple[int, int, int]] = []
        supported = True
        for mesh_dim, placement in enumerate(placements):
            dim_size = mesh.size(mesh_dim)
            if isinstance(placement, Replicate):
                continue
            # Exact type check excludes _StridedShard (which subclasses Shard on PyTorch < 2.11).
            if type(placement) is Shard:
                if dim_size > 1:
                    active_shards.append((mesh_dim, placement.dim, dim_size))
                continue
            supported = False
            break

        if not supported or len(active_shards) > 1:
            fallback_entries.append((idx, tensor, out_dtype))
            continue

        local = tensor.to_local()
        global_shape = tuple(tensor.shape)
        if len(active_shards) == 0:
            if tuple(local.shape) != global_shape:
                raise ValueError(
                    f"Replicated DTensor at index {idx} has local shape {tuple(local.shape)}, "
                    f"expected {global_shape}."
                )
            if not discard_output:
                results[idx] = (
                    local.to(out_dtype)
                    if local.dtype != out_dtype
                    else (local.detach() if local.requires_grad else local)
                )
            continue

        if tensor.numel() == 0:
            if not discard_output:
                results[idx] = torch.empty(
                    global_shape, dtype=out_dtype, device=local.device
                )
            continue

        if (
            local.device.type == "meta"
            or local.device.type != mesh.device_type
            or local.is_conj()
            or local.is_neg()
        ):
            fallback_entries.append((idx, tensor, out_dtype))
            continue

        mesh_dim, shard_dim, group_size = active_shards[0]
        if shard_dim < 0:
            shard_dim += len(global_shape)
        dim_len = global_shape[shard_dim]
        chunk_len = (dim_len + group_size - 1) // group_size
        local_rank = mesh.get_local_rank(mesh_dim)
        expected_local_len = max(0, min(chunk_len, dim_len - local_rank * chunk_len))
        expected_local_shape = (
            global_shape[:shard_dim]
            + (expected_local_len,)
            + global_shape[shard_dim + 1 :]
        )
        if tuple(local.shape) != expected_local_shape:
            raise ValueError(
                f"Sharded DTensor at index {idx} has local shape {tuple(local.shape)}, "
                f"expected {expected_local_shape} for global shape {global_shape} "
                f"sharded on dim {shard_dim} across {group_size} ranks (local_rank={local_rank})."
            )

        pg = mesh.get_group(mesh_dim)
        full_bytes = math.prod(global_shape) * out_dtype.itemsize
        if shard_dim == 0 and full_bytes >= _COALESCE_DIRECT_BYTES:
            direct_entries.append(
                _DirectShardSpec(
                    idx=idx,
                    shape=global_shape,
                    chunk_len=chunk_len,
                    local=local,
                    out_dtype=out_dtype,
                    pg=pg,
                    device=local.device,
                )
            )
            continue

        outer = math.prod(global_shape[:shard_dim])
        inner = math.prod(global_shape[shard_dim + 1 :])
        coalesced_groups.setdefault((pg, local.device), []).append(
            _CoalescedShardSpec(
                idx=idx,
                shape=global_shape,
                shard_dim=shard_dim,
                chunk_len=chunk_len,
                outer=outer,
                inner=inner,
                local=local,
                out_dtype=out_dtype,
                padded_bytes=outer * chunk_len * inner * out_dtype.itemsize,
            )
        )

    # Phase 2: Materialize Shard DTensors with pre-gather dtype casting.
    _gather_direct_shard0(direct_entries, results, discard_output=discard_output)
    _gather_coalesced_shards(coalesced_groups, results, discard_output=discard_output)

    # Phase 3: Fall back to PyTorch's full_tensor() for unsupported placements.
    for idx, tensor, out_dtype in fallback_entries:
        full = tensor.full_tensor()
        if not discard_output:
            results[idx] = (
                full.to(out_dtype)
                if full.dtype != out_dtype
                else (full.detach() if full.requires_grad else full)
            )

    return results


_TORCH_STR_DTYPE_MAPPING = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}

_TORCH_DTYPE_SIZE_MAPPING = {
    torch.bool: 1,
    torch.uint8: 1,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 4,
    torch.int64: 8,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
    torch.complex64: 8,
    torch.complex128: 16,
}


def dtype_size(dtype: torch.dtype | str) -> int:
    """Return the size in bytes of a given torch.dtype."""
    dtype = normalize_dtype(dtype)
    if dtype not in _TORCH_DTYPE_SIZE_MAPPING:
        return torch.empty((), dtype=dtype).element_size()
    return _TORCH_DTYPE_SIZE_MAPPING[dtype]


def normalize_dtype(dtype: torch.dtype | str | None) -> torch.dtype | None:
    """Normalize string dtype aliases into torch.dtype values."""
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        key = dtype.lower()
        if key in _TORCH_STR_DTYPE_MAPPING:
            return _TORCH_STR_DTYPE_MAPPING[key]
    raise TypeError(f"Unsupported dtype: {dtype}")


def normalize_device(device: torch.device | str | None) -> torch.device:
    """Convert a device string into torch.device, defaulting to the worker device."""
    if device is None:
        device = Worker.torch_device_type
    return device if isinstance(device, torch.device) else torch.device(device)


def collect_param_names_need_sync(module: torch.nn.Module) -> list[str]:
    """Collect trainable parameters and persistent buffers for selective sync."""
    trainable_param_names = [
        name
        for name, param in module.named_parameters(remove_duplicate=False)
        if param.requires_grad
    ]

    persistent_buffer_names: list[str] = []
    for module_name, submodule in module.named_modules(remove_duplicate=False):
        non_persistent_buffers = getattr(
            submodule, "_non_persistent_buffers_set", set()
        )
        for buffer_name, _ in submodule.named_buffers(
            recurse=False, remove_duplicate=False
        ):
            if buffer_name in non_persistent_buffers:
                continue
            full_name = (
                buffer_name if not module_name else f"{module_name}.{buffer_name}"
            )
            persistent_buffer_names.append(full_name)

    # Distributed state dicts omit activation-checkpoint and compile wrappers.
    return [
        name.replace("_checkpoint_wrapped_module.", "").replace("_orig_mod.", "")
        for name in trainable_param_names + persistent_buffer_names
    ]


def tensors_record_stream(
    tensors: Iterable[torch.Tensor], stream: torch.Stream | None = None
) -> list[torch.Tensor]:
    """
    Record a stream for a collection of accelerator tensors.

    In some cases, the backend may not support record_stream,
    in which case we keep a reference to the tensors in a list to prevent the tensor storage
    from being freed prematurely and allocated again by pytorch caching allocator.
    The caller should synchronize before clearing these tensors.

    Args:
        tensors (Iterable[torch.Tensor]): An iterable of tensors to record.
        stream (torch.Stream | None): Stream to record for every tensor. When
            unset, each tensor records the current stream for its own device.

    Returns:
        list[torch.Tensor]: A list of tensors that failed to record the stream,
            which should be kept alive until synchronization.
    """
    if not Worker.torch_platform.is_initialized():
        raise RuntimeError("Torch platform is not initialized, cannot record stream.")
    fallback_keepalive: list[torch.Tensor] = []
    for tensor in tensors:
        if tensor.device.type != Worker.torch_device_type:
            raise RuntimeError(
                "Tensor device type does not match the worker device type, cannot record stream."
            )
        try:
            record_stream = stream or Worker.torch_platform.current_stream(
                tensor.device
            )
            tensor.record_stream(record_stream)
        except (AttributeError, RuntimeError, TypeError):
            fallback_keepalive.append(tensor)
    return fallback_keepalive


def seed_everything(seed: int) -> int:
    """Seed Python, NumPy, and PyTorch RNGs."""
    normalized_seed = int(seed)
    numpy_seed = normalized_seed % _UINT32_MOD

    random.seed(normalized_seed)
    np.random.seed(numpy_seed)
    torch.manual_seed(normalized_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(normalized_seed)
        torch.cuda.manual_seed_all(normalized_seed)

    return normalized_seed


def retrieve_model_state_dict_in_cpu(
    resident_model, offloaded_buffer=None, is_fsdp: bool = False
):
    """Return a pinned CPU copy of regular-module or FSDP local model states.

    Args:
        resident_model: A regular ``torch.nn.Module`` or an FSDP actor when
            ``is_fsdp`` is set.
        offloaded_buffer: Optional buffer to reuse for a regular-module CPU
            state dict. FSDP state dicts do not support this buffer.
        is_fsdp: Whether to retrieve local FSDP/FSDP2 state through its strategy.
    """
    if is_fsdp:
        # FSDP/FSDP2 local state dicts contain DTensors. Keep them intact so
        # ``load_model_with_state_dict`` can reconstruct the local shards.
        if offloaded_buffer is not None:
            raise ValueError(
                "offloaded_buffer is unsupported for FSDP state dicts; "
                "pass None so the strategy can preserve DTensor metadata."
            )
        return resident_model.get_model_state_dict(
            cpu_offload=True,
            full_state_dict=False,
        )

    if offloaded_buffer is None:
        offloaded_buffer = {}

    state_dict = resident_model.state_dict()
    for name, item in state_dict.items():
        if isinstance(item, torch.Tensor):
            if isinstance(item, DTensor):
                item = item.to_local()
            if name in offloaded_buffer:
                offloaded_buffer[name].copy_(item.detach(), non_blocking=True)
            else:
                item = (
                    item.detach()
                    .to(device="cpu", non_blocking=True, copy=True)
                    .pin_memory()
                )
                offloaded_buffer[name] = item
        else:
            offloaded_buffer[name] = item
    Worker.torch_platform.synchronize()
    return offloaded_buffer


@torch.no_grad()
def swap_dict(
    resident_model,
    cpu_weights,
    offload_onto_cpu: bool = True,
    offloaded_buffer=None,
    is_fsdp: bool = False,
):
    """Swap model weights and optionally retain the replaced weights on CPU."""
    if offload_onto_cpu:
        if is_fsdp and offloaded_buffer is not None:
            raise ValueError(
                "offloaded_buffer is unsupported for FSDP weight swapping; "
                "pass None so the strategy can preserve DTensor metadata."
            )
        offloaded_buffer = retrieve_model_state_dict_in_cpu(
            resident_model,
            None if is_fsdp else offloaded_buffer,
            is_fsdp=is_fsdp,
        )

    if is_fsdp:
        resident_model.load_model_with_state_dict(
            cpu_weights,
            cpu_offload=False,
            full_state_dict=False,
        )
    else:
        resident_model.load_state_dict(cpu_weights)
    return offloaded_buffer


@contextmanager
def cpu_weight_swap(
    resident_model, cpu_weights, offloaded_buffer=None, is_fsdp: bool = False
):
    """Temporarily swap regular-module or FSDP/FSDP2 weights from CPU."""
    offloaded_buffer = swap_dict(
        resident_model,
        cpu_weights,
        offloaded_buffer=offloaded_buffer,
        is_fsdp=is_fsdp,
    )

    try:
        yield
    finally:
        swap_dict(
            resident_model,
            offloaded_buffer,
            offload_onto_cpu=False,
            is_fsdp=is_fsdp,
        )


def _get_nvtx_module():
    try:
        return importlib.import_module("nvtx")
    except ImportError:
        return None


@contextmanager
def nvtx_range(name: str, color: str | int | None = None):
    """Annotate a code range for Nsight or other NVTX-aware profilers."""
    nvtx_module = _get_nvtx_module()
    if nvtx_module is not None:
        annotate_kwargs = {"message": name}
        if color is not None:
            annotate_kwargs["color"] = color
        with nvtx_module.annotate(**annotate_kwargs):
            yield
        return

    from rlinf.utils.logging import get_logger

    get_logger().warning(
        "nvtx_range: NVTX module not found, NVTX annotations are disabled. "
        "Using torch.cuda.nvtx instead",
    )

    if hasattr(torch.cuda, "nvtx") and torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
        return
    get_logger().warning(
        "nvtx_range: torch.cuda.nvtx is not available, NVTX annotations are disabled."
    )
    yield


def configure_batch_sizes(rank, mbs, gbs, dp=1):
    from megatron.core.num_microbatches_calculator import (
        reconfigure_num_microbatches_calculator,
    )

    reconfigure_num_microbatches_calculator(
        rank=rank,
        rampup_batch_size=None,
        global_batch_size=gbs,
        micro_batch_size=mbs,
        data_parallel_size=dp,
    )


def _reduce_mean(values: torch.Tensor, axis=None):
    # Not every torch backend accepts `axis=None` for a full reduction
    # (torch-musa raises "bad optional access"), so spell it out.
    if axis is None:
        return values.mean()
    return values.mean(dim=axis)


def _reduce_sum(values: torch.Tensor, axis=None):
    if axis is None:
        return values.sum()
    return values.sum(dim=axis)


def masked_mean(values: torch.Tensor, mask: torch.Tensor, axis=None):
    """Average selected values and return differentiable zero for empty slices.

    Each nonzero entry in the supplied mask counts once, even when it broadcasts.
    """
    if mask is None:
        return _reduce_mean(values, axis)
    mask_bool = mask.bool()
    masked = torch.where(mask_bool, values, 0)
    count = _reduce_sum(mask_bool, axis).clamp_min(1)
    return _reduce_sum(masked, axis) / count


def masked_sum(values: torch.Tensor, mask: torch.Tensor, axis=None):
    """Compute sum of tensor with a masked values."""
    return _reduce_sum(values * mask, axis)


def masked_reduce(
    values: torch.Tensor,
    mask: Optional[torch.Tensor],
    reducer: Literal["mean", "std", "min", "max"],
    empty_value: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reduce masked values to a scalar.

    Empty masks return ``empty_value`` (zeros with ``values`` dtype/device if
    omitted). Callers that need NaN for "mask is non-empty but all-invalid"
    should substitute after the fact.
    """
    if empty_value is None:
        empty_value = values.new_zeros(())
    if mask is None:
        mask = torch.ones_like(values, dtype=torch.bool)
    else:
        mask = torch.broadcast_to(mask.bool(), values.shape)

    if reducer == "mean":
        value = masked_mean(values, mask)
    elif reducer == "std":
        mean = masked_mean(values, mask)
        value = masked_mean((values - mean) ** 2, mask).sqrt()
    elif reducer == "min":
        value = torch.where(mask, values, values.new_full((), float("inf"))).amin()
    elif reducer == "max":
        value = torch.where(mask, values, values.new_full((), float("-inf"))).amax()
    else:
        raise ValueError(f"Unsupported reducer: {reducer}")

    return torch.where(mask.any(), value, empty_value)


def sequence_masked_sum(
    values: torch.Tensor,
    mask: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    """Sum masked values along ``dim`` safely against masked non-finite entries."""
    mask_bool = torch.broadcast_to(mask.bool(), values.shape)
    return torch.where(mask_bool, values, 0.0).sum(dim=dim, keepdim=keepdim)


def sequence_masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    """Mean masked values along ``dim``, returning differentiable zero for empty rows."""
    mask_bool = torch.broadcast_to(mask.bool(), values.shape)
    masked_sum = torch.where(mask_bool, values, 0.0).sum(dim=dim, keepdim=keepdim)
    denom = mask_bool.sum(dim=dim, keepdim=keepdim).clamp_min(1)
    return masked_sum / denom


def seq_mean_token_sum(
    values: torch.Tensor, mask: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """Average token sums over sequences with at least one valid token."""
    mask_bool = torch.broadcast_to(mask.bool(), values.shape)
    seq_losses = sequence_masked_sum(values, mask_bool, dim=dim)
    return masked_mean(seq_losses, mask_bool.any(dim=dim))


def seq_mean_token_mean(
    values: torch.Tensor, mask: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """Average token means over sequences with at least one valid token."""
    mask_bool = torch.broadcast_to(mask.bool(), values.shape)
    seq_losses = sequence_masked_mean(values, mask_bool, dim=dim)
    return masked_mean(seq_losses, mask_bool.any(dim=dim))


def validate_positive_norm_constant(
    value: Any, field_name: str = "norm_constant"
) -> float:
    """Validate and convert a positive finite normalization constant."""
    if isinstance(value, bool):
        raise ValueError(f"Expected a positive finite {field_name}, got {value!r}.")
    try:
        const = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Expected a positive finite {field_name}, got {value!r}."
        ) from exc
    if not math.isfinite(const) or const <= 0:
        raise ValueError(f"Expected a positive finite {field_name}, got {value!r}.")
    return const


def seq_mean_token_sum_norm(
    values: torch.Tensor,
    mask: torch.Tensor,
    dim: int = -1,
    *,
    norm_constant: Optional[float] = None,
) -> torch.Tensor:
    """Average constant-normalized token sums over sequences with valid tokens."""
    denom = (
        float(max(values.shape[dim], 1))
        if norm_constant is None
        else validate_positive_norm_constant(norm_constant, "norm_constant")
    )
    mask_bool = torch.broadcast_to(mask.bool(), values.shape)
    seq_losses = sequence_masked_sum(values, mask_bool, dim=dim) / denom
    return masked_mean(seq_losses, mask_bool.any(dim=dim))


def masked_mean_ratio(
    values: torch.Tensor, mask: torch.Tensor, loss_mask_ratio: torch.Tensor
):
    # for embodied tasks
    return (values / loss_mask_ratio * mask).mean()


def get_loss_agg_func(
    loss_agg: str,
    *,
    algorithm_cfg: Optional[Mapping[str, Any]] = None,
    default_norm_constant: Optional[float] = None,
) -> Callable[..., torch.Tensor]:
    """Resolve a registered loss aggregation function by name.

    Built-in options are ``"token-mean"``, ``"seq-mean-token-sum"``,
    ``"seq-mean-token-mean"``, and ``"seq-mean-token-sum-norm"``. Custom
    aggregators can be registered with :func:`rlinf.algorithms.registry.register_loss_agg`.
    """
    from rlinf.algorithms.registry import (
        get_loss_agg_func as registry_get_loss_agg_func,
    )

    return registry_get_loss_agg_func(
        loss_agg,
        algorithm_cfg=algorithm_cfg,
        default_norm_constant=default_norm_constant,
    )


def get_packed_row_sum_agg_func(
    loss_agg_func: Callable[..., torch.Tensor],
) -> Optional[Callable[..., torch.Tensor]]:
    """Return a per-row sum equivalent for a built-in loss aggregator.

    When dynamic batching packs variable numbers of sequences into each
    microbatch, reducing each sequence independently and summing across rows
    (paired with a ``num_microbatches / num_rows`` microbatch scale) matches
    single-sequence (``mbs=1``) aggregation across all built-in modes.

    Returns ``None`` for custom aggregators so callers leave them unchanged.
    """
    if loss_agg_func in (masked_mean, seq_mean_token_mean):

        def _packed_row_mean_sum(
            values: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            return sequence_masked_mean(values, mask, dim=-1).sum()

        return _packed_row_mean_sum

    if loss_agg_func is seq_mean_token_sum:

        def _packed_row_token_sum(
            values: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            return sequence_masked_sum(values, mask, dim=-1).sum()

        return _packed_row_token_sum

    if loss_agg_func is seq_mean_token_sum_norm or (
        isinstance(loss_agg_func, partial)
        and loss_agg_func.func is seq_mean_token_sum_norm
    ):
        norm_constant = (
            loss_agg_func.keywords.get("norm_constant")
            if isinstance(loss_agg_func, partial)
            else None
        )

        def _packed_row_token_sum_norm(
            values: torch.Tensor, mask: torch.Tensor
        ) -> torch.Tensor:
            denom = (
                float(max(values.shape[-1], 1))
                if norm_constant is None
                else validate_positive_norm_constant(norm_constant, "norm_constant")
            )
            return sequence_masked_sum(values, mask, dim=-1).sum() / denom

        return _packed_row_token_sum_norm

    return None


DEFAULT_SCALED_LOSS_METRIC_KEYS: tuple[str, ...] = (
    "actor/policy_loss",
    "actor/policy_loss_abs",
    "actor/kl_loss",
    "actor/entropy_loss",
    "critic/value_loss",
)


def validate_valid_token_scale_cfg(algorithm_cfg: Any) -> bool:
    """Validate ``algorithm.use_valid_token_scale`` and reject incompatible ``loss_scales``."""
    raw = algorithm_cfg.get("use_valid_token_scale", False)
    if raw is None:
        use_valid_token_scale = False
    elif isinstance(raw, bool):
        use_valid_token_scale = raw
    else:
        raise ValueError(
            f"Expected algorithm.use_valid_token_scale to be a bool, got {raw!r}."
        )
    if use_valid_token_scale and algorithm_cfg.get("loss_scales"):
        raise ValueError(
            "algorithm.use_valid_token_scale=True cannot be combined with "
            f"non-empty algorithm.loss_scales={algorithm_cfg.get('loss_scales')!r}."
        )
    return use_valid_token_scale


def count_valid_tokens(
    mask: torch.Tensor | Sequence[torch.Tensor],
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """Count valid tokens in a dense tensor or ragged sequence of mask rows."""
    if isinstance(mask, torch.Tensor):
        count = mask.bool().sum().to(dtype=torch.float32)
        return count if device is None else count.to(device=device)
    if len(mask) == 0:
        return torch.tensor(
            0.0, device="cpu" if device is None else device, dtype=torch.float32
        )
    count = (
        torch.stack([row.bool().sum() for row in mask]).sum().to(dtype=torch.float32)
    )
    return count if device is None else count.to(device=device)


def all_reduce_valid_tokens(
    mask: torch.Tensor | Sequence[torch.Tensor],
    dp_size: int,
    *,
    dp_group: Any = None,
    torch_platform: Any = None,
) -> torch.Tensor:
    """Count valid tokens in ``mask`` and sum across data-parallel ranks."""
    if dp_size <= 1:
        return count_valid_tokens(mask)
    device = (
        "cpu"
        if torch.distributed.get_backend(dp_group) == "gloo" or torch_platform is None
        else Worker.current_device(torch_platform)
    )
    total = count_valid_tokens(mask, device=device)
    torch.distributed.all_reduce(
        total,
        op=torch.distributed.ReduceOp.SUM,
        group=dp_group,
    )
    return total


@dataclass(frozen=True)
class MicrobatchLossContext:
    """Stateless per-minibatch loss aggregation and microbatch-scaling context.

    Centralizes dynamic-batching and valid-token loss normalization across
    Megatron actors/critics and FSDP actors without mutable worker attributes:

    - ``"packed_row_sum"``: reduce each sequence independently via
      :func:`get_packed_row_sum_agg_func` and rescale loss and loss metrics by
      ``num_microbatches / num_rows`` (matches ``mbs=1`` across dynamic packing
      and static ``micro_batch_size > 1`` for ``seq-mean-*`` or
      ``preserve_row_mean=True``).
    - ``"token_mean"``: rescale loss and loss metrics by
      ``mask.bool().sum() / global_valid_tokens * dp_world_size * num_microbatches``
      so ``token-mean`` objectives stay unbiased and invariant across static
      micro-batches, dynamic packing, and DP ranks (used for full-minibatch
      ``token-mean`` when ``preserve_row_mean=False``, and whenever
      ``use_valid_token_scale=True``).
    - ``"passthrough"``: keep aggregator and loss scale unchanged.
    """

    agg_func: Callable[..., torch.Tensor]
    mode: Literal["passthrough", "packed_row_sum", "token_mean"] = "passthrough"
    num_microbatches: int = 1
    num_rows: int = 1
    global_valid_tokens: Optional[float | torch.Tensor] = None
    dp_world_size: int = 1
    weight_token_metrics: bool = False

    def scale_loss_and_metrics(
        self,
        loss: torch.Tensor,
        metrics_data: dict[str, Any],
        mask: torch.Tensor,
        *,
        scaled_metric_keys: tuple[str, ...] = DEFAULT_SCALED_LOSS_METRIC_KEYS,
    ) -> torch.Tensor:
        """Apply the microbatch loss scale to ``loss`` and matching loss metrics."""
        if self.mode == "passthrough":
            return loss
        if self.mode == "packed_row_sum":
            scale: float | torch.Tensor = self.num_microbatches / self.num_rows
        else:
            denom = torch.as_tensor(
                self.global_valid_tokens
                if self.global_valid_tokens is not None
                else 0.0,
                device=loss.device,
                dtype=torch.float32,
            )
            scale = torch.where(
                denom > 0.0,
                mask.to(device=loss.device, dtype=torch.bool).sum().float()
                / denom.clamp_min(1.0)
                * (self.dp_world_size * self.num_microbatches),
                loss.new_zeros((), dtype=torch.float32),
            )
        loss = loss * scale
        for key in scaled_metric_keys:
            val = metrics_data.get(key)
            if val is not None:
                if isinstance(scale, torch.Tensor) and isinstance(val, torch.Tensor):
                    scale_on_dev = scale.to(device=val.device)
                    metrics_data[key] = torch.where(
                        scale_on_dev > 0.0,
                        val * scale_on_dev,
                        val.new_zeros(()),
                    )
                else:
                    metrics_data[key] = val * scale
        return loss


def _resolve_global_valid_tokens(
    global_valid_tokens: Optional[
        float | torch.Tensor | Callable[[], float | torch.Tensor]
    ],
    reason: str,
) -> float | torch.Tensor:
    resolved = (
        global_valid_tokens() if callable(global_valid_tokens) else global_valid_tokens
    )
    if resolved is None:
        raise ValueError(f"{reason} requires global_valid_tokens.")
    return resolved


def build_microbatch_loss_context(
    loss_agg_func: Callable[..., torch.Tensor],
    *,
    enable_dynamic_batch_size: bool,
    num_microbatches: int,
    num_rows: int = 0,
    use_valid_token_scale: bool = False,
    global_valid_tokens: Optional[
        float | torch.Tensor | Callable[[], float | torch.Tensor]
    ] = None,
    dp_world_size: int = 1,
    preserve_row_mean: bool = False,
    weight_token_metrics: bool = True,
) -> MicrobatchLossContext:
    """Resolve the stateless loss normalization context for one minibatch.

    ``global_valid_tokens`` may be a scalar/tensor or a zero-argument callable
    that is evaluated lazily only when ``mode="token_mean"`` is selected.
    """
    if use_valid_token_scale:
        if loss_agg_func is not masked_mean:
            raise ValueError(
                "use_valid_token_scale=True requires loss_agg_func='token-mean' (masked_mean)."
            )
        return MicrobatchLossContext(
            agg_func=loss_agg_func,
            mode="token_mean",
            num_microbatches=num_microbatches,
            num_rows=max(num_rows, 1),
            global_valid_tokens=_resolve_global_valid_tokens(
                global_valid_tokens, "use_valid_token_scale=True"
            ),
            dp_world_size=dp_world_size,
            weight_token_metrics=weight_token_metrics,
        )
    if num_rows > 0 and loss_agg_func is masked_mean and not preserve_row_mean:
        if num_microbatches > 1 or dp_world_size > 1:
            return MicrobatchLossContext(
                agg_func=loss_agg_func,
                mode="token_mean",
                num_microbatches=num_microbatches,
                num_rows=num_rows,
                global_valid_tokens=_resolve_global_valid_tokens(
                    global_valid_tokens, "Token-mean normalization"
                ),
                dp_world_size=dp_world_size,
                weight_token_metrics=weight_token_metrics,
            )
        return MicrobatchLossContext(
            agg_func=loss_agg_func,
            mode="passthrough",
            num_microbatches=num_microbatches,
            num_rows=num_rows,
            dp_world_size=dp_world_size,
            weight_token_metrics=weight_token_metrics,
        )
    if (enable_dynamic_batch_size or num_rows > num_microbatches) and num_rows > 0:
        packed_agg_func = get_packed_row_sum_agg_func(loss_agg_func)
        if packed_agg_func is not None:
            return MicrobatchLossContext(
                agg_func=packed_agg_func,
                mode="packed_row_sum",
                num_microbatches=num_microbatches,
                num_rows=num_rows,
                dp_world_size=dp_world_size,
                weight_token_metrics=weight_token_metrics,
            )
    return MicrobatchLossContext(
        agg_func=loss_agg_func,
        mode="passthrough",
        num_microbatches=num_microbatches,
        num_rows=max(num_rows, 1),
        dp_world_size=dp_world_size,
        weight_token_metrics=weight_token_metrics,
    )


def build_worker_microbatch_loss_context(
    *,
    algorithm_cfg: Any,
    loss_agg_func: Callable[..., torch.Tensor],
    batch: Optional[Mapping[str, Any]],
    num_microbatches: int,
    enable_dynamic_batch_size: bool,
    dp_size: int,
    get_response_mask: Callable[[Any], torch.Tensor | Sequence[torch.Tensor]],
    pipeline_tokens_per_mbs: Optional[float] = None,
    preserve_row_mean: bool = False,
    dp_group: Any = None,
    torch_platform: Any = None,
    weight_token_metrics: bool = True,
) -> MicrobatchLossContext:
    """Build a worker's stateless minibatch loss context with lazy DP token counting."""
    use_valid_token_scale = validate_valid_token_scale_cfg(algorithm_cfg)

    def _count_global_tokens() -> float | torch.Tensor:
        if batch is None:
            if pipeline_tokens_per_mbs is None:
                raise ValueError(
                    "Pipeline mode (batch=None) requires pipeline_tokens_per_mbs."
                )
            return float(pipeline_tokens_per_mbs * num_microbatches * dp_size)
        return all_reduce_valid_tokens(
            get_response_mask(batch),
            dp_size,
            dp_group=dp_group,
            torch_platform=torch_platform,
        )

    return build_microbatch_loss_context(
        loss_agg_func,
        enable_dynamic_batch_size=enable_dynamic_batch_size and batch is not None,
        num_microbatches=num_microbatches,
        num_rows=len(batch["input_ids"]) if batch is not None else 0,
        use_valid_token_scale=use_valid_token_scale,
        global_valid_tokens=_count_global_tokens,
        dp_world_size=dp_size,
        preserve_row_mean=preserve_row_mean,
        weight_token_metrics=weight_token_metrics,
    )


def logprobs_from_logits_flash_attn(
    logits: torch.Tensor, labels: torch.Tensor, inplace_backward: bool = True
) -> torch.Tensor:
    """
    Compute logprobs by logits using flash-attn's cross_entropy_loss.

    Args:
        logits(torch.Tensor): [B*seq-len, vocab-size]
        labels(torch.Tensor): [B*seq-len]
        inplace_backward(bool): whether to use inplace backward to save memory

    Returns:
        logprobs(torch.Tensor): [B*seq-len]
    """
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss

    output = cross_entropy_loss(logits, labels, inplace_backward=inplace_backward)
    assert isinstance(output, tuple), (
        "please make sure flash-attn>=2.4.3 where cross_entropy_loss returns Tuple[losses, z_losses]."
    )
    return -output[0]


def logprobs_from_logits_liger_kernel(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """
    Compute logprobs by logits using liger-kernel's cross_entropy_loss.

    Args:
        logits(torch.Tensor): [B*seq-len, vocab-size]
        labels(torch.Tensor): [B*seq-len]

    Returns:
        logprobs(torch.Tensor): [B*seq-len]
    """
    from liger_kernel.transformers.cross_entropy import LigerCrossEntropyLoss

    loss_func = LigerCrossEntropyLoss(reduction="none")
    logprobs = -loss_func(logits, labels)
    return logprobs


def compute_logprobs_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    op_type: Literal["torch", "flash_attn", "liger_kernel"] = "torch",
) -> torch.Tensor:
    """
    Compute logprobs by logits.

    Args:
        logits(torch.Tensor): [B, seq-len, vocab-size]
        target(torch.Tensor): [B, seq-len]
        op_type(str): the type of logprobs computation method, options are "torch", "flash_attn", "liger_kernel"
            default is "torch".
            flash_attn calc in fp32, torch and liger_kernel calc in logits.dtype.

    Returns:
        logprobs(torch.Tensor): [B, seq-len]
    """
    batch_dim = logits.shape[:-1]
    last_dim = logits.shape[-1]
    logits = logits.reshape(-1, last_dim)
    labels = target.reshape(-1)

    assert op_type in ["torch", "flash_attn", "liger_kernel"], (
        f"Unsupported op_type: {op_type} for logprobs computation. Supported types are 'torch', 'flash_attn', 'liger_kernel'."
    )
    if op_type == "liger_kernel":
        # liger_kernel will use input dtype to compute logprobs.
        logprobs = logprobs_from_logits_liger_kernel(logits, labels)
    elif op_type == "flash_attn":
        # flash_attn will use fp32 to compute logprobs.
        logprobs = logprobs_from_logits_flash_attn(logits, labels)
    elif op_type == "torch":
        # torch will use input dtype to compute logprobs.
        logprobs = -F.cross_entropy(logits, labels, reduction="none")

    # reshape back to [B, seq-len]
    logprobs = logprobs.view(*batch_dim).float()
    return logprobs


def compute_entropy_from_logits(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Compute entropy by logits,formula: H(X) = - sum(p(x) * log(p(x)))
    In case logits are too small to cause numerical instability(like downflow to zero after softmax),
    we use log_softmax to compute(it will automatically stabilize the computation) logp.

    Args:
        - logits(torch.Tensor): [B,seq-len,vocab-size]
        - dim(int): the dimension to compute entropy
    Returns:
        - entropy(torch.Tensor): [B, seq-len]
    """
    logp = F.log_softmax(logits, dim=dim)
    p = logp.exp()
    # if some p are zero, p*logp will be nan, we set those terms to zero
    entropy_term = torch.where(p > 0, p * logp, 0.0)
    entropy = -entropy_term.sum(dim=dim)
    return entropy


class DualOutput:
    def __init__(self, file, terminal):
        self.file = file
        self.terminal = terminal

    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)
        self.flush()  # Flush immediately to ensure the data is written.

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def fileno(self):
        # Return the terminal's fileno to maintain expected behavior
        return self.terminal.fileno()

    def isatty(self):
        return self.terminal.isatty()

    def close(self):
        self.flush()
        self.file.close()

    def readable(self):
        return False

    def writable(self):
        return True

    def seekable(self):
        return False


def output_redirector(func):
    """Tee an entrypoint's output into ``main.log`` and end the process after it.

    When the entrypoint returns, the process exits 0 at once, without running
    interpreter teardown: on the torch 2.11 stack ray's core worker can
    segfault there after the run has finished. When it raises, the exception
    propagates and the process exits through the normal path with its own
    exit code.
    """

    @wraps(func)
    def wrapper(cfg, *args, **kwargs):
        log_path = os.path.join(
            cfg.runner.output_dir, cfg.runner.experiment_name, "log", "main.log"
        )
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        f = open(log_path, "w", encoding="utf-8", buffering=1)

        def close():
            dual_out.flush()
            dual_err.flush()
            f.flush()
            f.close()

        atexit.register(close)

        dual_out = DualOutput(f, sys.stdout)
        dual_err = DualOutput(f, sys.stderr)

        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = dual_out
            sys.stderr = dual_err
            func(cfg, *args, **kwargs)

        except Exception as e:
            import traceback

            error_msg = f"\nException occurred: {e}\n{traceback.format_exc()}\n"
            dual_err.write(error_msg)
            dual_err.flush()
            f.flush()
            raise

        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        # Only a run that returned gets here, so exiting 0 cannot hide a
        # failure. Skipping teardown also skips atexit, so close the log first.
        close()
        os._exit(0)

    return wrapper


def get_rng_state() -> dict:
    """
    Get the current RNG state for both CPU and CUDA (if available).

    Returns:
        dict: A dictionary containing the RNG states("cpu", "numpy", "random", and optionally "cuda").
    """
    rng_state = {
        "cpu": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }
    from rlinf.scheduler.worker.worker import Worker

    if Worker.torch_platform is not None and Worker.torch_platform.is_available():
        rng_state[Worker.torch_device_type] = Worker.torch_platform.get_rng_state()
    return rng_state


def set_rng_state(rng_state: dict) -> None:
    """
    Set the RNG state for both CPU and CUDA (if available) from the provided state dictionary.

    Args:
        rng_state (dict): A dictionary containing the RNG states("cpu", "numpy", "random", and optionally "cuda").
    """
    required_keys = ["cpu", "numpy", "random"]
    assert set(required_keys).issubset(rng_state.keys()), (
        f"rng_state must contain the keys: {required_keys}"
    )
    torch.set_rng_state(rng_state["cpu"])
    np.random.set_state(rng_state["numpy"])
    random.setstate(rng_state["random"])
    from rlinf.scheduler.worker.worker import Worker

    if (
        Worker.torch_platform is not None
        and Worker.torch_platform.is_available()
        and Worker.torch_device_type in rng_state
    ):
        Worker.torch_platform.set_rng_state(rng_state[Worker.torch_device_type])


PIPELINE_BATCH_KEY_SEPARATOR = "::"


def pack_batch(batch: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    packed_batch: dict[str, Any] = {}
    for key, value in batch.items():
        packed_key = (
            key if not prefix else f"{prefix}{PIPELINE_BATCH_KEY_SEPARATOR}{key}"
        )
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            packed_batch[packed_key] = value
        elif isinstance(value, dict):
            packed_batch.update(pack_batch(value, prefix=packed_key))
        else:
            raise ValueError(
                f"Unsupported value type in batch: {type(value)} for key: {key}"
            )
    return packed_batch


def unpack_batch(batch: dict[str, Any]) -> dict[str, Any]:
    unpack_batch_dict: dict[str, Any] = {}
    for packed_key, value in batch.items():
        cursor = unpack_batch_dict
        key_parts = packed_key.split(PIPELINE_BATCH_KEY_SEPARATOR)
        for key_part in key_parts[:-1]:
            cursor = cursor.setdefault(key_part, {})
        cursor[key_parts[-1]] = value
    return unpack_batch_dict


def flatten_embodied_batch(
    batch: dict[str, Any], shuffle_id: torch.Tensor
) -> dict[str, Any]:
    # here to flatten the batch for embodied data, which is originally
    # in shape [T, B, ...] to [T*B, ...], and also shuffle the batch according to shuffle_id
    ret_dict: dict[str, Any] = {}
    for key, value in batch.items():
        if key in ["dones", "terminations", "truncations", "prev_values"]:
            value = value[:-1]
        if "env_info" in key:
            raise NotImplementedError
        if value is None:
            # could we just ignore it?
            ret_dict[key] = None
        elif isinstance(value, torch.Tensor):
            ret_dict[key] = value.reshape(-1, *value.shape[2:])[shuffle_id]
        elif isinstance(value, dict):
            ret_dict[key] = flatten_embodied_batch(value, shuffle_id)
    return ret_dict


def merge_rollout_epochs(batch: dict[str, Any], rollout_epoch: int) -> dict[str, Any]:
    ret_dict: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            # here to merge the batch for embodied data
            # which is originally in shape [rollout_epoch, B, ...] to [rollout_epoch*B, ...]
            new_value = value.reshape(rollout_epoch, -1, *value.shape[1:]).transpose(
                0, 1
            )
            new_value = new_value.reshape(new_value.shape[0], -1, *new_value.shape[3:])
            ret_dict[key] = new_value
        elif isinstance(value, dict):
            ret_dict[key] = merge_rollout_epochs(value, rollout_epoch)
        else:
            raise ValueError(
                f"Unsupported value type in batch: {type(value)} for key: {key}"
            )
    return ret_dict


def compute_trajectory_loss_mask(
    dones: torch.Tensor,
    reward_type: str,
    valid_action_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the loss mask that stops each trajectory at its first done.

    When ``valid_action_mask`` is provided, unexecuted padding slots inside
    action chunks are masked out as well.

    Args:
        dones: Dones of shape ``[n_chunk_steps + 1, B, num_action_chunks]``.
        reward_type: ``"chunk_level"`` keeps one mask entry per chunk.
        valid_action_mask: Optional executed-action prefix mask of shape
            ``[n_chunk_steps, B, num_action_chunks]``.

    Returns:
        The loss mask and each trajectory's valid length in env steps.
    """
    loss_mask, _ = compute_loss_mask(dones)
    if valid_action_mask is not None:
        loss_mask = loss_mask & valid_action_mask.to(
            device=loss_mask.device, dtype=torch.bool
        )
    if reward_type == "chunk_level":
        num_action_chunks = loss_mask.shape[-1]
        loss_mask = loss_mask.any(dim=-1, keepdim=True)
        loss_mask_sum = (
            loss_mask.sum(dim=0, keepdim=True).clamp_min(1) * num_action_chunks
        ).expand_as(loss_mask)
        return loss_mask, loss_mask_sum
    loss_mask_sum = (
        loss_mask.sum(dim=(0, 2), keepdim=True).clamp_min(1).expand_as(loss_mask)
    )
    return loss_mask, loss_mask_sum


def add_loss_weights(
    batch: dict[str, Any],
    *,
    reward_type: str,
    reference_length: float,
    loss_weight: float,
) -> dict[str, Any]:
    """Give every step of an embodied batch a loss mask and a loss weight.

    The steps of a trajectory share its weight: a valid step is scaled by
    ``reference_length * loss_weight`` over the trajectory's valid length, which
    ``masked_mean_ratio`` reads as the reciprocal ``loss_mask_ratio``. A batch
    without a done mask counts every step as valid, and a ``loss_mask`` it
    already holds, such as a reward filter, is kept.

    Args:
        batch: One env's batch of shape ``[n_chunk_steps, B, ...]``.
        reward_type: ``algorithm.reward_type`` of the env.
        reference_length: Env steps a trajectory's loss is normalized to.
        loss_weight: Multiplier of the env's weights.

    Returns:
        ``batch`` with ``loss_mask``, ``loss_mask_sum`` and ``loss_mask_ratio``.
    """
    if batch.get("loss_mask_sum") is None:
        loss_mask, loss_mask_sum = compute_trajectory_loss_mask(
            torch.zeros_like(batch["dones"]), reward_type
        )
        if batch.get("loss_mask") is None:
            batch["loss_mask"] = loss_mask
        batch["loss_mask_sum"] = loss_mask_sum
    batch["loss_mask_ratio"] = (batch["loss_mask_sum"] * 1.0) / (
        reference_length * loss_weight
    )
    return batch


def preprocess_embodied_batch(
    batch: dict[str, Any],
    *,
    rollout_epoch: int,
    auto_reset: bool,
    ignore_terminations: bool,
    reward_type: str,
    filter_rewards: bool,
    group_size: int,
    rewards_lower_bound: float | None = None,
    rewards_upper_bound: float | None = None,
) -> dict[str, torch.Tensor]:
    batch = merge_rollout_epochs(batch, rollout_epoch)

    valid_action_mask = batch.get("valid_action_mask", None)
    if not auto_reset and not ignore_terminations:
        loss_mask, loss_mask_sum = compute_trajectory_loss_mask(
            batch["dones"], reward_type, valid_action_mask=valid_action_mask
        )
        batch["loss_mask"] = loss_mask
        batch["loss_mask_sum"] = loss_mask_sum
    elif valid_action_mask is not None:
        loss_mask, loss_mask_sum = compute_trajectory_loss_mask(
            torch.zeros_like(batch["dones"]),
            reward_type,
            valid_action_mask=valid_action_mask,
        )
        batch["loss_mask"] = loss_mask
        batch["loss_mask_sum"] = loss_mask_sum

    if filter_rewards:
        rewards = batch["rewards"]
        if batch.get("loss_mask", None) is not None:
            rewards = rewards * batch["loss_mask"]
        n_chunk_step, batch_size, _ = rewards.shape

        assert batch_size % group_size == 0, (
            f"batch {batch_size} not divisible by group_size {group_size}"
        )
        n_prompts = batch_size // group_size

        rewards = rewards.transpose(0, 1).reshape(rewards.shape[1], -1)
        reward_matrix = rewards.reshape(n_prompts, group_size, rewards.shape[-1])
        reward_matrix = reward_matrix.sum(dim=-1)
        mean_reward_in_group = reward_matrix.mean(dim=1)

        reward_filter_mask = (mean_reward_in_group >= rewards_lower_bound) & (
            mean_reward_in_group <= rewards_upper_bound
        )
        reward_filter_mask = reward_filter_mask.repeat_interleave(group_size)
        reward_filter_mask = (
            reward_filter_mask.unsqueeze(0).expand(n_chunk_step, -1).unsqueeze(-1)
        )

        if batch.get("loss_mask", None) is not None:
            batch["loss_mask"] = reward_filter_mask & batch["loss_mask"]
        else:
            batch["loss_mask"] = reward_filter_mask

    return batch

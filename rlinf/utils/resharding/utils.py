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


import math
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch
from torch.multiprocessing.reductions import reduce_tensor

from rlinf.config import SupportedModel
from rlinf.scheduler import Worker

if TYPE_CHECKING:
    from rlinf.utils.resharding.reshard_config import ReshardConfig


def get_tp_gather_fn(
    model_type: str, reshard_config: Optional["ReshardConfig"] = None
) -> Callable:
    """Select the TP gather function, optionally binding target-layout settings."""
    model_type = SupportedModel(model_type)
    if model_type == SupportedModel.QWEN2_5:
        return tp_gather_fn_qwen2_5
    elif model_type == SupportedModel.QWEN3:
        return tp_gather_fn_qwen3_dense
    elif model_type == SupportedModel.QWEN3_5:
        if reshard_config is None:
            return tp_gather_fn_qwen3_5
        return partial(
            tp_gather_fn_qwen3_5,
            model_config=reshard_config.model_config,
            target_vision_tp_size=reshard_config.rollout_vision_tp_size,
            enable_dp_attention=reshard_config.enable_dp_attention,
            replicate_output_layer=(
                reshard_config.enable_dp_attention
                and reshard_config.reshard_pp_size == 1
                and reshard_config.model_config.share_embeddings_and_output_weights
            ),
        )
    elif model_type == SupportedModel.QWEN3_MOE:
        return tp_gather_fn_qwen3_moe
    elif model_type in (SupportedModel.DEEPSEEK_V3,):
        return tp_gather_fn_deepseek_v3
    elif model_type == SupportedModel.GLM4_MOE_LITE:
        return tp_gather_fn_deepseek_v3  # GLM-4.7-Flash: reuse DeepSeek-V3 MLA+MoE layout (verify at e2e)
    else:
        raise NotImplementedError(
            f"get_tp_gather_fn for model_type {model_type} is not implemented"
        )


def get_tpe_gather_fn(model_type: str):
    model_type = SupportedModel(model_type)
    if model_type == SupportedModel.QWEN3_MOE:
        return tpe_gather_fn_qwen3_moe
    elif model_type in (SupportedModel.DEEPSEEK_V3,):
        return tpe_gather_fn_deepseek_v3
    elif model_type == SupportedModel.GLM4_MOE_LITE:
        return tpe_gather_fn_deepseek_v3  # GLM-4.7-Flash: reuse DeepSeek-V3 MLA+MoE layout (verify at e2e)
    else:
        raise NotImplementedError(
            f"get_tpe_gather_fn for model_type {model_type} is not implemented"
        )


##############################
# tp reshard fn implementation
##############################


def all_gather_tensor(tensor, dim, group):
    """All-gather tensor across the given process group, cat along dim.

    Uses group.world_size (not an external merge_factor) to size the output
    list, avoiding mismatch errors.
    """
    world_size = torch.distributed.get_world_size(group)
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, tensor, group=group)
    return torch.cat(gathered, dim=dim)


def coalesced_all_gather_dict(
    params: dict[str, torch.Tensor],
    group: torch.distributed.ProcessGroup,
) -> dict[str, list[torch.Tensor]]:
    """All-gather a parameter dict across ``group`` using one flat buffer per dtype.

    All ranks in ``group`` must pass identical keys, shapes, and dtypes in the
    same order. Returns ``{key: [rank_0_tensor, ..., rank_{W-1}_tensor]}``,
    where each value is a view into the gathered flat buffer.
    """
    if not params:
        return {}

    world_size = torch.distributed.get_world_size(group)
    dtype_groups: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
    for key, val in params.items():
        dtype_groups.setdefault(val.dtype, []).append((key, val))

    gathered_by_key: dict[str, list[torch.Tensor]] = {}
    for dtype, entries in dtype_groups.items():
        shapes = [t.shape for _, t in entries]
        numels = [t.numel() for _, t in entries]
        total_numel = sum(numels)
        device = entries[0][1].device

        send_buf = torch.empty(total_numel, dtype=dtype, device=device)
        offset = 0
        for (_, tensor), numel in zip(entries, numels):
            send_buf[offset : offset + numel].copy_(tensor.reshape(-1))
            offset += numel

        recv_buf = torch.empty((world_size, total_numel), dtype=dtype, device=device)
        torch.distributed.all_gather_into_tensor(recv_buf, send_buf, group=group)

        offset = 0
        for (key, _), shape, numel in zip(entries, shapes, numels):
            gathered_by_key[key] = [
                recv_buf[rank_idx, offset : offset + numel].view(shape)
                for rank_idx in range(world_size)
            ]
            offset += numel

    return gathered_by_key


PACKED_IPC_KEY = "__rlinf_packed_ipc__"


def pack_ipc_state_dict(
    tensor_dict: dict[str, torch.Tensor],
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Pack a GPU state dict into one CUDA IPC handle per dtype.

    Returns ``(payload, flat_buffers)``. The caller must keep ``flat_buffers``
    alive until the peer has finished reading the IPC handles.
    """
    if not tensor_dict:
        return {PACKED_IPC_KEY: []}, []

    dtype_groups: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
    for name, tensor in tensor_dict.items():
        dtype_groups.setdefault(tensor.dtype, []).append((name, tensor))

    flat_buffers: list[torch.Tensor] = []
    entries_meta: list[list[tuple[str, tuple[int, ...], int, int]]] = []
    for dtype, group in dtype_groups.items():
        numels = [t.numel() for _, t in group]
        total_numel = sum(numels)
        device = group[0][1].device
        flat = torch.empty(total_numel, dtype=dtype, device=device)
        meta: list[tuple[str, tuple[int, ...], int, int]] = []
        offset = 0
        for (name, tensor), numel in zip(group, numels):
            if numel > 0:
                flat[offset : offset + numel].copy_(tensor.reshape(-1))
            meta.append((name, tuple(tensor.shape), offset, numel))
            offset += numel
        flat_buffers.append(flat)
        entries_meta.append(meta)

    # Ensure flat buffer copies complete on the producer stream before the
    # consumer process opens and reads the exported IPC memory.
    if Worker.torch_platform is not None and Worker.torch_platform.is_available():
        Worker.torch_platform.current_stream().synchronize()

    packed = [
        (reduce_tensor(flat), meta) for flat, meta in zip(flat_buffers, entries_meta)
    ]
    return {PACKED_IPC_KEY: packed}, flat_buffers


def unpack_ipc_state_dict(
    state_dict: dict[str, Any],
    device: int,
) -> tuple[list[tuple[str, torch.Tensor]], list[torch.Tensor]]:
    """Open IPC handles from either a packed or legacy per-tensor state dict.

    Returns ``(named_weights, backing_tensors)``. Keep ``backing_tensors`` alive
    until ``model.load_weights(named_weights)`` finishes so IPC handles stay
    mapped while views are read.
    """
    if PACKED_IPC_KEY in state_dict:
        named_weights: list[tuple[str, torch.Tensor]] = []
        backing_tensors: list[torch.Tensor] = []
        for handle, meta in state_dict[PACKED_IPC_KEY]:
            func, args = handle
            list_args = list(args)
            list_args[6] = device
            flat = func(*list_args)
            backing_tensors.append(flat)
            for name, shape, offset, numel in meta:
                named_weights.append((name, flat[offset : offset + numel].view(shape)))
        return named_weights, backing_tensors

    named_weights = []
    for name, handle in state_dict.items():
        func, args = handle
        list_args = list(args)
        list_args[6] = device
        named_weights.append((name, func(*list_args)))
    return named_weights, []


def reshard_tensor_by_rank(tensor, dim, rank, world_size):
    """Slice tensor on dim to rank's 1/world_size share.

    narrow() returns a view; for a dim>0 slice (row-parallel weights) the view
    is non-contiguous, which P2P send (collective_group._check_tensor_contiguous)
    rejects. .contiguous() makes row-parallel slices contiguous; for dim=0
    slices (column-parallel) and 1-D tensors narrow already yields a contiguous
    block so .contiguous() is a no-op.
    """
    full_size = tensor.shape[dim]
    assert full_size % world_size == 0, (
        f"reshard_tensor_by_rank: dim {dim} size {full_size} not divisible "
        f"by world_size {world_size} (rank={rank})"
    )
    shard_size = full_size // world_size
    return tensor.narrow(dim, rank * shard_size, shard_size).contiguous()


# The tp_gather_fn_* family is the gather half of the TP reshard: it
# all_gathers each parameter across the actor TP group and tags it with a
# narrow spec; narrow_to_target (mcore_weight_reshard.py) does the per-target
# slicing. All per-model knowledge (the name lists below) stays here, so that
# narrow stays model-agnostic. See gather_full_model for the spec format.
#
# ``cat`` labels the destination shard grid: "attn" / "dense" / "shared" for
# the DPA split; non-DPA callers pass "attn", the single grid.
#
# ``tp_gather_is_identity`` identifies matching ranks on the primary TP grid.
# Model hooks clone matching shards and still gather independently laid-out
# parameters, such as a replicated MTP projection or a DP vision encoder.


def _gather_tp_param(value, dim, tp_group, cat, tp_gather_is_identity):
    """Gather one TP-sharded param to full and tag its narrow spec."""
    if tp_gather_is_identity:
        return value.clone(), None
    return all_gather_tensor(value, dim, tp_group), ("slice", dim, cat)


def _gather_fused_fc1(value, tp_group, tp_gather_is_identity):
    """Split a fused gate+up fc1 into the full (gate, up) pair across the TP group.

    Each rank's local fc1 weight is [gate_i; up_i] — two contiguous halves
    (mcore's apply_swiglu_sharded_factory chunks it the same way).
    """
    local_gate, local_up = torch.chunk(value, 2, dim=0)
    if tp_gather_is_identity:
        return local_gate.clone(), local_up.clone()
    return (
        all_gather_tensor(local_gate, 0, tp_group),
        all_gather_tensor(local_up, 0, tp_group),
    )


def _apply_layer_offset(key, layer_offset):
    """Shift the decoder layer number in ``key`` by ``layer_offset``.

    Only language ``decoder.layers.*`` keys, optionally under ``language_model.``, are shifted. A pipeline-stage offset applies
    to decoder layers alone; mcore leaves MTP layers un-offset, so ``mtp.*``
    keys keep their own numbering.
    """
    prefix = "language_model." if key.startswith("language_model.") else ""
    name = key.removeprefix(prefix)
    if layer_offset == 0 or not name.startswith("decoder.layers."):
        return key
    _, _, layer_num, remaining = name.split(".", 3)
    return f"{prefix}decoder.layers.{int(layer_num) + layer_offset}.{remaining}"


def pp_merge_params(params, pp_group, layer_offset=0):
    """Merge a parameter dict across pipeline-parallel ranks.

    Every rank broadcasts the entries it owns and receives the rest, so the
    result holds the union of all stages' entries. Each source applies
    ``layer_offset`` to its own ``decoder.layers.*`` keys, so receivers never
    have to infer a peer's global layer number from a fixed stride, which
    breaks under uneven PP splits and unaligned buckets.

    Communication is one all_gather_object for metadata plus one broadcast per
    (source, dtype) flat buffer, instead of one all_gather per tensor.

    Returns the input unchanged when pp_size == 1. Otherwise every value,
    including this rank's own, is a view into a freshly allocated flat buffer.

    Args:
        params: local parameter dict (values on GPU).
        pp_group: pipeline-parallel process group.
        layer_offset: this rank's pipeline-stage layer offset, from mcore's
            get_transformer_layer_offset.
    """
    pp_size = torch.distributed.get_world_size(pp_group)
    if pp_size == 1:
        return params

    pp_rank = torch.distributed.get_rank(pp_group)
    group_ranks = torch.distributed.get_process_group_ranks(pp_group)
    device = (
        "cpu"
        if torch.distributed.get_backend(pp_group) == "gloo"
        else Worker.torch_platform.current_device()
    )

    own_params = {
        _apply_layer_offset(key, layer_offset): value for key, value in params.items()
    }
    own_meta = {
        key: (tuple(value.shape), value.dtype) for key, value in own_params.items()
    }
    all_meta = [None] * pp_size
    torch.distributed.all_gather_object(all_meta, own_meta, group=pp_group)

    merged_params = {}
    for src_index, src_meta in enumerate(all_meta):
        # Broadcast order must be identical on every rank: each one groups
        # the same src_meta in insertion order and walks it the same way.
        # Never sort the keys or dedupe them through a set here; that silently
        # breaks broadcast symmetry across ranks.
        dtype_groups = {}
        for key, (shape, dtype) in src_meta.items():
            dtype_groups.setdefault(dtype, []).append((key, shape))

        for dtype, src_entries in dtype_groups.items():
            flat_numel = sum(math.prod(shape) for _, shape in src_entries)
            flat_buffer = torch.empty(flat_numel, dtype=dtype, device=device)
            if src_index == pp_rank:
                offset = 0
                for key, shape in src_entries:
                    entry_numel = math.prod(shape)
                    flat_buffer[offset : offset + entry_numel].copy_(
                        own_params[key].reshape(-1)
                    )
                    offset += entry_numel
            # torch.distributed.broadcast takes the source as a global rank.
            torch.distributed.broadcast(
                flat_buffer, src=group_ranks[src_index], group=pp_group
            )
            offset = 0
            for key, shape in src_entries:
                entry_numel = math.prod(shape)
                # A view, not a copy: the flat buffer stays alive as long as
                # any of its views, and is freed together with them.
                merged_params[key] = flat_buffer[offset : offset + entry_numel].view(
                    shape
                )
                offset += entry_numel
    return merged_params


def tp_gather_fn_qwen2_5(
    model_state_dict, tp_group, cat, split_fc1=True, tp_gather_is_identity=False
):
    # Parameters that should skip TP resharding (just clone)
    param_skip_tp_reshard = [
        "linear_qkv.layer_norm_weight",
        "mlp.linear_fc1.layer_norm_weight",
        "final_layernorm.weight",
    ]

    # Parameters that need to be gathered on dim=0
    param_reshard_column_parallel_linear = [
        "word_embeddings.weight",
        "output_layer.weight",
        "self_attention.linear_qkv.weight",
        "self_attention.linear_qkv.bias",
        "mlp.linear_fc1.weight",
    ]

    # Parameters that need to be gathered on dim=1
    param_reshard_row_parallel_linear = [
        "self_attention.linear_proj.weight",
        "mlp.linear_fc2.weight",
    ]

    full_state_dict = {}
    for k, v in model_state_dict.items():
        if any(param in k for param in param_skip_tp_reshard):
            # Replicated param: clone so it never aliases a live parameter.
            full_state_dict[k] = (v.clone(), None)
            continue

        if any(param in k for param in param_reshard_column_parallel_linear):
            dim = 0
        elif any(param in k for param in param_reshard_row_parallel_linear):
            dim = 1
        else:
            assert False, f"Unknown parameter: {k}"

        # Fused fc1: split gate/up per rank, then gather each half to full.
        # Megatron targets keep the fused name and per-rank gate/up ordering.
        if "linear_fc1" in k:
            gate, up = _gather_fused_fc1(v, tp_group, tp_gather_is_identity)
            if split_fc1:
                spec = None if tp_gather_is_identity else ("slice", 0, cat)
                full_state_dict[k.replace("linear_fc1", "gate_proj")] = (gate, spec)
                full_state_dict[k.replace("linear_fc1", "up_proj")] = (up, spec)
            else:
                spec = None if tp_gather_is_identity else ("fused_glu", cat)
                full_state_dict[k] = (torch.cat((gate, up)), spec)
            continue

        full_state_dict[k] = _gather_tp_param(
            v, dim, tp_group, cat, tp_gather_is_identity
        )

    return full_state_dict


def tp_gather_fn_qwen3_dense(
    model_state_dict, tp_group, cat, split_fc1=True, tp_gather_is_identity=False
):
    # Parameters that should skip TP resharding (just clone)
    param_skip_tp_reshard = [
        "linear_qkv.layer_norm_weight",
        "linear_fc1.layer_norm_weight",
        "final_layernorm.weight",
        "q_layernorm.weight",
        "k_layernorm.weight",
        "pre_mlp_layernorm.weight",
        "router.weight",
    ]

    # Parameters that need to be gathered on dim=0
    param_reshard_column_parallel_linear = [
        "word_embeddings.weight",
        "output_layer.weight",
        "self_attention.linear_qkv.weight",
        "mlp.linear_fc1.weight",
    ]

    # Parameters that need to be gathered on dim=1
    param_reshard_row_parallel_linear = [
        "self_attention.linear_proj.weight",
        "mlp.linear_fc2.weight",
    ]

    full_state_dict = {}
    for k, v in model_state_dict.items():
        if any(param in k for param in param_skip_tp_reshard):
            # Replicated param: clone so it never aliases a live parameter.
            full_state_dict[k] = (v.clone(), None)
            continue

        if any(param in k for param in param_reshard_column_parallel_linear):
            dim = 0
        elif any(param in k for param in param_reshard_row_parallel_linear):
            dim = 1
        else:
            assert False, f"Unknown parameter: {k}"

        # Fused fc1: split gate/up per rank, then gather each half to full.
        # Megatron targets keep the fused name and per-rank gate/up ordering.
        if "linear_fc1" in k:
            gate, up = _gather_fused_fc1(v, tp_group, tp_gather_is_identity)
            if split_fc1:
                spec = None if tp_gather_is_identity else ("slice", 0, cat)
                full_state_dict[k.replace("linear_fc1", "gate_proj")] = (gate, spec)
                full_state_dict[k.replace("linear_fc1", "up_proj")] = (up, spec)
            else:
                spec = None if tp_gather_is_identity else ("fused_glu", cat)
                full_state_dict[k] = (torch.cat((gate, up)), spec)
            continue

        full_state_dict[k] = _gather_tp_param(
            v, dim, tp_group, cat, tp_gather_is_identity
        )

    return full_state_dict


def tp_gather_fn_qwen3_5(
    model_state_dict: dict[str, torch.Tensor],
    tp_group,
    cat: str,
    split_fc1: bool = True,
    tp_gather_is_identity: bool = False,
    model_config=None,
    enable_dp_attention: bool = False,
    replicate_output_layer: bool = False,
    target_vision_tp_size: int | None = None,
) -> dict:
    """Gather Qwen3.5 language, vision, merger and MTP parameters."""
    tp_size = torch.distributed.get_world_size(tp_group)
    qk = model_config.linear_key_head_dim * model_config.linear_num_key_heads
    v = model_config.linear_value_head_dim * model_config.linear_num_value_heads
    heads = model_config.linear_num_value_heads
    assert all(size % tp_size == 0 for size in (qk, v, heads)), (
        f"Qwen3.5 GDN dimensions {(qk, v, heads)} must be divisible by actor TP={tp_size}."
    )
    full_state_dict = {}
    for key, tensor in model_state_dict.items():
        vision = key.startswith("vision_model.")
        target_cat = "vision" if vision else cat
        local_shard = tp_gather_is_identity and (
            not vision or target_vision_tp_size == tp_size
        )
        if not vision and enable_dp_attention and ".mlp." in key:
            target_cat = "shared"
        if key.endswith(
            (
                "self_attention.in_proj.weight",
                "self_attention.conv1d.weight",
            )
        ):
            if local_shard:
                full_state_dict[key] = (tensor.clone(), None)
                continue
            sizes = (
                (qk, qk, v, v, heads, heads)
                if key.endswith("in_proj.weight")
                else (qk, qk, v)
            )
            parts = tensor.split([size // tp_size for size in sizes], dim=0)
            gathered = torch.cat(
                [all_gather_tensor(part.contiguous(), 0, tp_group) for part in parts],
                dim=0,
            )
            full_state_dict[key] = (gathered, ("segments", 0, sizes, cat))
            continue

        replicated = key.endswith(
            (
                "layer_norm_weight",
                "layer_norm_bias",
                "final_layernorm.weight",
                "q_layernorm.weight",
                "k_layernorm.weight",
                "out_norm.weight",
                "enorm.weight",
                "hnorm.weight",
                "linear_proj.bias",
                "linear_fc2.bias",
            )
        ) or (
            vision
            and (
                key.startswith("vision_model.patch_embed.")
                or key.startswith("vision_model.merger.patch_norm.")
            )
        )
        if key == "vision_model.pos_embed.weight":
            # Megatron replicates the table; SGLang uses VocabParallelEmbedding.
            spec = ("slice", 0, target_cat) if split_fc1 else None
            full_state_dict[key] = (tensor.clone(), spec)
        elif not vision and (
            (key.endswith("word_embeddings.weight") and enable_dp_attention)
            or (key.endswith("output_layer.weight") and replicate_output_layer)
        ):
            # With one rollout PP stage, a tied head aliases the DPA embedding.
            full_state_dict[key] = (all_gather_tensor(tensor, 0, tp_group), None)
        elif (
            split_fc1
            and not vision
            and key.endswith("self_attention.linear_qkv.weight")
        ):
            if local_shard and tp_size <= model_config.num_query_groups:
                full_state_dict[key] = (tensor.clone(), None)
                continue
            full_state_dict[key] = (
                all_gather_tensor(tensor, 0, tp_group),
                (
                    "gated_qkv",
                    model_config.num_query_groups,
                    model_config.num_attention_heads // model_config.num_query_groups,
                    model_config.kv_channels,
                ),
            )
        elif replicated:
            full_state_dict[key] = (tensor.clone(), None)
        elif key.endswith("eh_proj.weight"):
            # Megatron shards the fusion projection; SGLang replicates it.
            if not split_fc1:
                full_state_dict[key] = _gather_tp_param(
                    tensor, 0, tp_group, target_cat, local_shard
                )
            else:
                full_state_dict[key] = (all_gather_tensor(tensor, 0, tp_group), None)
        elif not vision and key.endswith("mlp.linear_fc1.weight"):
            gate, up = _gather_fused_fc1(tensor, tp_group, local_shard)
            if split_fc1:
                for name, value in (("gate_proj", gate), ("up_proj", up)):
                    full_state_dict[key.replace("linear_fc1", name)] = (
                        value,
                        None if local_shard else ("slice", 0, target_cat),
                    )
            else:
                full_state_dict[key] = (
                    torch.cat((gate, up), dim=0),
                    None if local_shard else ("fused_glu", target_cat),
                )
        elif key.endswith(
            (
                "word_embeddings.weight",
                "output_layer.weight",
                "linear_qkv.weight",
                "linear_qkv.bias",
                "linear_fc1.weight",
                "linear_fc1.bias",
                "self_attention.A_log",
                "self_attention.dt_bias",
            )
        ):
            full_state_dict[key] = _gather_tp_param(
                tensor, 0, tp_group, target_cat, local_shard
            )
        elif key.endswith(
            (
                "linear_proj.weight",
                "linear_fc2.weight",
                "out_proj.weight",
            )
        ):
            full_state_dict[key] = _gather_tp_param(
                tensor, 1, tp_group, target_cat, local_shard
            )
        else:
            assert False, f"Unknown parameter: {key}"
    return full_state_dict


def tp_gather_fn_qwen3_moe(
    model_state_dict, tp_group, cat, split_fc1=True, tp_gather_is_identity=False
):
    # split_fc1 is unused: qwen3_moe has no dense MLP, and routed-expert
    # fc1/fc2 never reach this fn (they live in expert_params). The parameter
    # only keeps the tp_gather_fn_* signature uniform.
    # Parameters that should skip TP resharding (just clone)
    param_skip_tp_reshard = [
        "linear_qkv.layer_norm_weight",
        "linear_fc1.layer_norm_weight",
        "final_layernorm.weight",
        "q_layernorm.weight",
        "k_layernorm.weight",
        "pre_mlp_layernorm.weight",
        "router.weight",
    ]

    # Parameters that need to be gathered on dim=0
    param_reshard_column_parallel_linear = [
        "word_embeddings.weight",
        "output_layer.weight",
        "self_attention.linear_qkv.weight",
    ]

    # Parameters that need to be gathered on dim=1
    param_reshard_row_parallel_linear = [
        "self_attention.linear_proj.weight",
    ]

    full_state_dict = {}
    for k, v in model_state_dict.items():
        if any(param in k for param in param_skip_tp_reshard):
            # Replicated param: clone so it never aliases a live parameter.
            full_state_dict[k] = (v.clone(), None)
            continue

        if any(param in k for param in param_reshard_column_parallel_linear):
            dim = 0
        elif any(param in k for param in param_reshard_row_parallel_linear):
            dim = 1
        else:
            assert False, f"Unknown parameter: {k}"

        full_state_dict[k] = _gather_tp_param(
            v, dim, tp_group, cat, tp_gather_is_identity
        )

    return full_state_dict


def tp_gather_fn_deepseek_v3(
    model_state_dict, tp_group, cat, split_fc1=True, tp_gather_is_identity=False
):
    # DeepSeek-V3 / Kimi K2 / GLM-4.7-Flash text backbone: MLA attention + MoE.
    # This fn covers the MLA projections and the dense/shared MLP; routed
    # experts live in expert_params and never reach it.

    # Replicated / non-TP params: clone, no gather. q_down_proj and
    # kv_down_proj are replicated in TE even though the spec marks them
    # column-parallel (confirmed by dump: 1536 / 576 are not divided by TP).
    param_skip_tp_reshard = [
        "linear_q_up_proj.layer_norm_weight",
        "linear_kv_up_proj.layer_norm_weight",
        "linear_q_down_proj.weight",
        "linear_kv_down_proj.weight",
        "input_layernorm.weight",
        "pre_mlp_layernorm.weight",
        "linear_fc1.layer_norm_weight",
        "final_layernorm.weight",
        "router.weight",
        "router.expert_bias",
        "enorm.weight",
        "hnorm.weight",
    ]

    param_reshard_column_parallel_linear = [
        "word_embeddings.weight",
        "output_layer.weight",
        "self_attention.linear_q_up_proj.weight",
        "self_attention.linear_q_proj.weight",
        "self_attention.linear_kv_up_proj.weight",
        "mlp.linear_fc1.weight",
        "shared_experts.linear_fc1.weight",
        # eh_proj is column-parallel in mcore. Only the mcore-format target
        # reaches here; the sglang-format case is intercepted below.
        "eh_proj.weight",
    ]

    param_reshard_row_parallel_linear = [
        "self_attention.linear_proj.weight",
        "mlp.linear_fc2.weight",
        "shared_experts.linear_fc2.weight",
    ]

    full_state_dict = {}
    for k, v in model_state_dict.items():
        if any(param in k for param in param_skip_tp_reshard):
            # Replicated param: clone so it never aliases a live parameter.
            full_state_dict[k] = (v.clone(), None)
            continue
        if k.endswith("eh_proj.weight") and split_fc1:
            # sglang target: deepseek_nextn uses a replicated nn.Linear, so
            # gather to full and never slice. The identity fast path does not
            # apply, since the target wants the full tensor rather than this
            # rank's shard. An mcore-format target falls through instead.
            full_state_dict[k] = (all_gather_tensor(v, 0, tp_group), None)
            continue
        if any(param in k for param in param_reshard_column_parallel_linear):
            dim = 0
        elif any(param in k for param in param_reshard_row_parallel_linear):
            dim = 1
        else:
            assert False, f"Unknown parameter: {k}"

        # Unified fused fc1 (dense + shared): split gate/up per rank, then
        # gather each half to full. split_fc1=False (mcore-format inference
        # reshard) keeps the fused key instead.
        if "linear_fc1" in k:
            gate, up = _gather_fused_fc1(v, tp_group, tp_gather_is_identity)
            if split_fc1:
                spec = None if tp_gather_is_identity else ("slice", 0, cat)
                full_state_dict[k.replace("linear_fc1", "gate_proj")] = (gate, spec)
                full_state_dict[k.replace("linear_fc1", "up_proj")] = (up, spec)
            else:
                spec = None if tp_gather_is_identity else ("fused_glu", cat)
                full_state_dict[k] = (torch.cat((gate, up)), spec)
            continue

        full_state_dict[k] = _gather_tp_param(
            v, dim, tp_group, cat, tp_gather_is_identity
        )
    return full_state_dict


##############################
# tpe reshard fn implementation
##############################


# The tpe_gather_fn_* family is the gather half of the routed-expert reshard:
# it gathers expert weights across the expert-tensor-parallel (tpe) group and
# tags each with a narrow spec, always under the "expert_tp" grid.
#
#   fc1: full fused [gate; up], tagged ("fused_glu", "expert_tp"). The key
#       stays fused; convert_fn renames it to gate/up later.
#   fc2: full row-parallel tensor, tagged ("slice", 1, "expert_tp").
#
# The TP identity fast path does not apply here, because the tpe all_gather is
# a separate collective under separate conditions.


def tpe_gather_fn_qwen3_moe(expert_params, tpe_size, tpe_group):
    full_params = {}
    for key, value in expert_params.items():
        if "linear_fc1.weight" in key:
            if tpe_size == 1:
                # No tpe split: the local value is already the full fused
                # [gate; up].
                full_params[key] = (value, ("fused_glu", "expert_tp"))
                continue
            value = all_gather_tensor(value, 0, tpe_group)
            # Each tpe rank's fused shard is [gate_i; up_i], so the gathered
            # tensor is [g0; u0; g1; u1; ...]. Regroup it into [full_gate;
            # full_up] so that narrow can chunk the two halves apart.
            tpe_split_size = value.shape[0] // tpe_size

            gate_proj_shards = []
            up_proj_shards = []
            for weight in torch.split(value, tpe_split_size, dim=0):
                gate_proj_shard, up_proj_shard = torch.chunk(weight, 2, dim=0)
                gate_proj_shards.append(gate_proj_shard)
                up_proj_shards.append(up_proj_shard)

            gate_weight = torch.cat(gate_proj_shards, dim=0)
            up_weight = torch.cat(up_proj_shards, dim=0)
            full_params[key] = (
                torch.cat([gate_weight, up_weight], dim=0),
                ("fused_glu", "expert_tp"),
            )
        elif "linear_fc2.weight" in key:
            if tpe_size != 1:
                value = all_gather_tensor(value, 1, tpe_group)
            full_params[key] = (value, ("slice", 1, "expert_tp"))
        else:
            # Neither expert fc1 nor fc2 (none exist in practice today):
            # clone so it never aliases a live parameter, since narrow passes
            # None-spec entries straight through.
            full_params[key] = (value.clone(), None)
    return full_params


def tpe_gather_fn_deepseek_v3(expert_params, tpe_size, tpe_group):
    # Same logic as tpe_gather_fn_qwen3_moe. DeepSeek-V3 routed experts
    # usually run with tpe_size == 1, so the gather is skipped, but fc1 and
    # fc2 are still tagged for narrow's per-target rollout-TP slicing.
    full_params = {}
    for key, value in expert_params.items():
        if "linear_fc1.weight" in key:
            if tpe_size == 1:
                # No tpe split: the local value is already the full fused
                # [gate; up].
                full_params[key] = (value, ("fused_glu", "expert_tp"))
                continue
            value = all_gather_tensor(value, 0, tpe_group)
            # Each tpe rank's fused shard is [gate_i; up_i], so the gathered
            # tensor is [g0; u0; g1; u1; ...]. Regroup it into [full_gate;
            # full_up] so that narrow can chunk the two halves apart.
            tpe_split_size = value.shape[0] // tpe_size

            gate_proj_shards = []
            up_proj_shards = []
            for weight in torch.split(value, tpe_split_size, dim=0):
                gate_proj_shard, up_proj_shard = torch.chunk(weight, 2, dim=0)
                gate_proj_shards.append(gate_proj_shard)
                up_proj_shards.append(up_proj_shard)

            gate_weight = torch.cat(gate_proj_shards, dim=0)
            up_weight = torch.cat(up_proj_shards, dim=0)
            full_params[key] = (
                torch.cat([gate_weight, up_weight], dim=0),
                ("fused_glu", "expert_tp"),
            )
        elif "linear_fc2.weight" in key:
            if tpe_size != 1:
                value = all_gather_tensor(value, 1, tpe_group)
            full_params[key] = (value, ("slice", 1, "expert_tp"))
        else:
            # Neither expert fc1 nor fc2 (none exist in practice today):
            # clone so it never aliases a live parameter, since narrow passes
            # None-spec entries straight through.
            full_params[key] = (value.clone(), None)
    return full_params

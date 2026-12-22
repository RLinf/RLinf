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

import inspect
from contextlib import contextmanager
from typing import Optional

import torch

try:
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.packed_seq_params import PackedSeqParams

except (ImportError, ModuleNotFoundError) as e:
    raise ImportError("Megatron core was not found.") from e


def preprocess_ragged_seqs(
    rows: list[torch.Tensor],
) -> tuple[torch.Tensor, PackedSeqParams]:
    """Pack real-length rows with the same TP/CP boundaries as dense packing."""
    tp = parallel_state.get_tensor_model_parallel_world_size()
    cp = parallel_state.get_context_parallel_world_size()
    rank = parallel_state.get_context_parallel_rank()
    alignment = tp * cp * 2 if cp > 1 else tp
    lengths = [((len(row) + alignment - 1) // alignment) * alignment for row in rows]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    packed = rows[0].new_zeros((offsets[-1] // cp, *rows[0].shape[1:]))
    for row, start, length in zip(rows, offsets, lengths):
        if cp == 1:
            packed[start : start + len(row)] = row
        else:
            padded = row.new_zeros((length, *row.shape[1:]))
            padded[: len(row)] = row
            half = length // (2 * cp)
            start //= cp
            packed[start : start + half] = padded[rank * half : (rank + 1) * half]
            reverse = length - (rank + 1) * half
            packed[start + half : start + 2 * half] = padded[reverse : reverse + half]
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=packed.device)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens,
        cu_seqlens_kv_padded=cu_seqlens,
        max_seqlen_q=max(lengths),
        max_seqlen_kv=max(lengths),
    )
    return packed.unsqueeze(0), params


def postprocess_ragged_seqs(
    output: torch.Tensor, params: PackedSeqParams, lengths: list[int]
) -> list[torch.Tensor]:
    """Restore real-length rows, preserving the local autograd graph."""
    cp = parallel_state.get_context_parallel_world_size()
    outputs = [output]
    if cp > 1:
        outputs = [torch.empty_like(output) for _ in range(cp)]
        torch.distributed.all_gather(
            outputs, output.detach(), group=parallel_state.get_context_parallel_group()
        )
        outputs[parallel_state.get_context_parallel_rank()] = output
    offsets = params.cu_seqlens_q_padded.tolist()
    rows = []
    for i, length in enumerate(lengths):
        start, end = offsets[i : i + 2]
        if cp == 1:
            row = output[0, start : start + length]
        else:
            half = (end - start) // (cp * 2)
            chunks = [data[0, start // cp : start // cp + 2 * half] for data in outputs]
            row = torch.cat(
                [data[:half] for data in chunks]
                + [data[half:] for data in reversed(chunks)]
            )[:length]
        rows.append(row)
    return rows


def collect_mtp_loss(
    num_microbatches: int, num_layers: int, device: torch.device
) -> torch.Tensor:
    """Reduce the step's mean MTP loss to every pipeline stage and clear its tracker."""
    from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

    MTPLossLoggingHelper.reduce_loss_in_tracker()
    values = MTPLossLoggingHelper.tracker.get("values")
    loss = torch.zeros((), device=device)
    if values is not None:
        loss.copy_(values.sum() / (num_microbatches * num_layers))
        MTPLossLoggingHelper.clean_loss_in_tracker()
    if parallel_state.get_pipeline_model_parallel_world_size() > 1:
        torch.distributed.all_reduce(
            loss, group=parallel_state.get_pipeline_model_parallel_group()
        )
    return loss


def align_next_token_scores(scores: torch.Tensor) -> torch.Tensor:
    """Move each prediction to the token it scores, after unpacking trajectory rows."""
    return torch.nn.functional.pad(scores[..., :-1], (1, 0))


def supports_fp32_output(model: torch.nn.Module) -> bool:
    """Return whether a precision wrapper accepts fp32_output before dispatch to GPT."""
    while hasattr(model, "module"):
        if "fp32_output" in inspect.signature(type(model).forward).parameters:
            return True
        model = model.module
    return False


def _resolve_output_layer(module: torch.nn.Module) -> torch.nn.Module:
    """Return the layer that produces logits for ``module``.

    A vision-language wrapper keeps its language model -- and that model's
    output layer -- one level down.
    """
    layer = getattr(module, "output_layer", None)
    if layer is None:
        layer = getattr(getattr(module, "language_model", None), "output_layer", None)
    if layer is None:
        raise AttributeError(
            f"{type(module).__name__} has no output layer to restrict."
        )
    return layer


@contextmanager
def output_layer_positions(module: torch.nn.Module, positions: torch.Tensor):
    """Evaluate ``module.output_layer`` only at ``positions`` of a packed sequence.

    The output layer receives hidden states as [tokens, batch, hidden] in its
    first argument and returns one logit row per selected position. With
    sequence parallelism, hidden states are gathered before selection and the
    selected rows are scattered back for the output layer's own SP collectives.
    Context parallelism is not supported.
    """

    output_layer = _resolve_output_layer(module)
    sequence_parallel = getattr(output_layer, "sequence_parallel", False)

    def select_positions(_, args, kwargs):
        hidden, *rest = args
        if sequence_parallel:
            # The output layer already sums vocabulary-shard gradients. This
            # gather's backward must only split, rather than sum them again.
            hidden = tensor_parallel.gather_from_sequence_parallel_region(
                hidden, tensor_parallel_output_grad=False
            )
        hidden = hidden.index_select(0, positions)
        if sequence_parallel:
            tp_size = parallel_state.get_tensor_model_parallel_world_size()
            padding = -len(positions) % tp_size
            if padding:
                hidden = torch.cat(
                    [hidden, hidden.new_zeros(padding, *hidden.shape[1:])]
                )
            hidden = tensor_parallel.scatter_to_sequence_parallel_region(hidden)
        return (hidden, *rest), kwargs

    def trim_padding(_, args, output):
        logits, bias = output
        return logits[: len(positions)], bias

    hook = output_layer.register_forward_pre_hook(select_positions, with_kwargs=True)
    output_hook = (
        output_layer.register_forward_hook(trim_padding) if sequence_parallel else None
    )
    try:
        yield
    finally:
        hook.remove()
        if output_hook is not None:
            output_hook.remove()


def preprocess_packed_seqs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pre_process: bool = True,
    padding_seqlen: Optional[int] = None,
) -> tuple[torch.Tensor, PackedSeqParams]:
    """
    Preprocess packed sequences
    CP splits sequence into CP*2 chunks, and each GPU gets 2 chunks (GPU0 gets first and last chunks, GPU1 gets second and second last chunks, and so on), this is for load balancing with causal masking.
    See https://github.com/NVIDIA/TransformerEngine/issues/1368
    """
    batch_size = input_ids.shape[0]

    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    cp_size = parallel_state.get_context_parallel_world_size()
    cp_rank = parallel_state.get_context_parallel_rank()
    align_size = tp_size * cp_size * 2 if cp_size > 1 else tp_size

    pad_size = (align_size - seqlens_in_batch % align_size) % align_size
    seqlens_in_batch_padded = seqlens_in_batch + pad_size
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device=input_ids.device)
    cu_seqlens[1:] = torch.cumsum(seqlens_in_batch, dim=0)
    cu_seqlens_padded = torch.zeros(
        batch_size + 1, dtype=torch.int32, device=input_ids.device
    )
    cu_seqlens_padded[1:] = torch.cumsum(seqlens_in_batch_padded, dim=0)
    max_seqlen_in_batch = seqlens_in_batch_padded.max().item()

    shape = list(input_ids.shape[1:])
    if padding_seqlen is None:
        shape[0] = seqlens_in_batch_padded.sum().item() // cp_size
    else:
        shape[0] = padding_seqlen * batch_size // cp_size
    if pre_process:
        input_ids_rmpad = torch.zeros(
            shape, dtype=input_ids.dtype, device=input_ids.device
        )
        for i in range(batch_size):
            if cp_size <= 1:
                seqlen = seqlens_in_batch[i]
                input_ids_rmpad[
                    cu_seqlens_padded[i] : cu_seqlens_padded[i] + seqlen
                ] = input_ids[i, attention_mask[i]]
                continue
            seqlen = seqlens_in_batch_padded[i] // cp_size
            half_seqlen = seqlen // 2
            start_idx = cu_seqlens_padded[i] // cp_size
            # split to 2 chunks
            d = input_ids[i, attention_mask[i]]
            first_half = d[half_seqlen * cp_rank : half_seqlen * (cp_rank + 1)]
            input_ids_rmpad[start_idx : start_idx + first_half.shape[0]] = first_half

            remain_start = seqlens_in_batch_padded[i] - half_seqlen * (cp_rank + 1)
            remain_end = seqlens_in_batch_padded[i] - half_seqlen * cp_rank
            remain_end = min(remain_end, d.shape[0])
            remain_len = remain_end - remain_start
            if remain_len > 0:
                input_ids_rmpad[
                    start_idx + half_seqlen : start_idx + half_seqlen + remain_len
                ] = d[remain_start:remain_end]

    packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens_padded,
        max_seqlen_q=max_seqlen_in_batch,
        cu_seqlens_kv=cu_seqlens_padded,
        max_seqlen_kv=max_seqlen_in_batch,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv_padded=cu_seqlens_padded,
    )
    if pre_process:
        return input_ids_rmpad.unsqueeze(0), packed_seq_params
    else:
        return input_ids, packed_seq_params


def model_packs_inputs(model: torch.nn.Module) -> bool:
    """Whether the backend packs and CP-splits complete input sequences."""
    from megatron.training.training import unwrap_model

    try:
        from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    except ImportError:
        return False
    return isinstance(unwrap_model(model), Qwen3VLModel)


def prepare_full_model_inputs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    padding_seqlen: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, PackedSeqParams]:
    """Left-align complete sequences before model-owned mRoPE and CP packing.

    Fixed-size trailing padding is a separate dummy sequence, so the model's
    internal packing produces the same local extent as RLinf's padded labels.
    """
    mask = attention_mask.bool()
    lengths = mask.sum(-1)
    tp = parallel_state.get_tensor_model_parallel_world_size()
    cp = parallel_state.get_context_parallel_world_size()
    alignment = tp * cp * 2 if cp > 1 else tp
    aligned = (lengths + alignment - 1) // alignment * alignment
    width = int(aligned.max())
    # Bridge numbers mRoPE by column, so each sample starts at column zero.
    order = torch.sort((~mask).to(torch.int8), dim=1, stable=True).indices
    tokens = input_ids.gather(1, order)
    tokens = torch.nn.functional.pad(tokens, (0, max(width - tokens.shape[1], 0)))[
        :, :width
    ]
    columns = torch.arange(width, device=mask.device)
    tokens = tokens.masked_fill(columns >= lengths[:, None], 0)
    mask = columns < aligned[:, None]
    if padding_seqlen is not None:
        extra = padding_seqlen * input_ids.shape[0] - int(aligned.sum())
        if extra > 0:
            width = max(tokens.shape[1], extra)
            tokens = torch.nn.functional.pad(tokens, (0, width - tokens.shape[1]))
            mask = torch.nn.functional.pad(mask, (0, width - mask.shape[1]))
            tokens = torch.cat((tokens, tokens.new_zeros((1, width))))
            dummy_mask = torch.arange(width, device=mask.device) < extra
            mask = torch.cat((mask, dummy_mask.unsqueeze(0)))
    _, params = preprocess_packed_seqs(tokens, mask, pre_process=False)
    return tokens, mask, params


def prepare_ragged_model_inputs(
    rows: list[torch.Tensor], model: torch.nn.Module
) -> tuple[
    torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], PackedSeqParams
]:
    """Prepare ragged batches according to the model's packing ownership.

    Model-owned packing consumes complete rows and computes mRoPE internally;
    other models consume local packed tokens and matching position IDs.
    """
    if model_packs_inputs(model):
        tokens = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        lengths = torch.tensor([len(row) for row in rows], device=tokens.device)
        mask = (
            torch.arange(tokens.shape[1], device=tokens.device)[None, :]
            < lengths[:, None]
        )
        tokens, mask, params = prepare_full_model_inputs(tokens, mask)
        return tokens, mask, None, params
    tokens, params = preprocess_ragged_seqs(rows)
    positions, _ = preprocess_ragged_seqs(
        [torch.arange(len(row), device=row.device) for row in rows]
    )
    return tokens, None, positions, params


def postprocess_packed_seqs(
    output: torch.Tensor,
    packed_seq_params: PackedSeqParams,
    attention_mask: torch.Tensor,
    batch_size: int,
    seq_len: int,
    post_process: bool = True,
) -> torch.Tensor:
    """
    Postprocess packed sequences
    """
    if not post_process:
        return output
    shape = [batch_size, seq_len] + list(
        output.shape[2:]
    )  # 1,packed, dim -> batch_size, seq_len, dim
    output_new = torch.zeros(shape, dtype=output.dtype, device=output.device)

    cp_size = parallel_state.get_context_parallel_world_size()
    # all gather output across context parallel group
    if cp_size > 1:
        # output shape: [1, packed_len, hidden_dim]
        # need to gather across cp group and concatenate in sequence dimension
        output_list = [torch.empty_like(output) for _ in range(cp_size)]
        torch.distributed.all_gather(
            output_list,
            output.detach(),
            group=parallel_state.get_context_parallel_group(),
        )
        output_list[parallel_state.get_context_parallel_rank()] = output
    else:
        output_list = [output]
    for i in range(batch_size):
        if cp_size <= 1:
            s = attention_mask[i].sum().item()
            output_new[i, attention_mask[i]] = output[0][
                packed_seq_params.cu_seqlens_q_padded[
                    i
                ] : packed_seq_params.cu_seqlens_q_padded[i] + s
            ]
            continue
        s_len_padded_chunk = (
            packed_seq_params.cu_seqlens_q_padded[i + 1]
            - packed_seq_params.cu_seqlens_q_padded[i]
        ) // cp_size
        half_seqlen = s_len_padded_chunk // 2
        s_len = attention_mask[i].sum().item()
        s_len_padded = s_len_padded_chunk * cp_size
        tmp = torch.empty(s_len_padded, *output.shape[2:], device=output.device)
        for j in range(cp_size):
            o = output_list[j][0]
            # split to 2 chunks
            packed_start_idx = packed_seq_params.cu_seqlens_q_padded[i] // cp_size
            o0, o1 = (
                o[packed_start_idx : packed_start_idx + half_seqlen],
                o[
                    packed_start_idx + half_seqlen : packed_start_idx
                    + s_len_padded_chunk
                ],
            )
            tmp[j * half_seqlen : (j + 1) * half_seqlen] = o0
            tmp[
                s_len_padded - (j + 1) * half_seqlen : s_len_padded - j * half_seqlen
            ] = o1
        output_new[i, attention_mask[i]] = tmp[:s_len]

    return output_new


def remove_left_padding(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor = None,
    sequence_parallel: bool = False,
    pre_process: bool = True,
):
    """
    Remove left padding from input_ids, attention_mask and position_ids
    return new_input_ids, new_attention_mask, new_position_ids
    """
    assert attention_mask.ndim == 2
    cp_size = parallel_state.get_context_parallel_world_size()
    assert cp_size == 1, "Context parallel size without seq_pack is not supported"
    batch_size = input_ids.shape[0]
    shape = list(input_ids.shape)  # batch_size, seq_len,...
    seq_lens = attention_mask.sum(dim=1)
    seq_len = seq_lens.max().item()
    if sequence_parallel:
        sp_world_size = parallel_state.get_tensor_model_parallel_world_size()
        pad_size = (sp_world_size - seq_len % sp_world_size) % sp_world_size
        seq_len = seq_len + pad_size
    shape[1] = seq_len
    if pre_process:
        new_input_ids = torch.zeros(
            dtype=input_ids.dtype, device=input_ids.device, size=shape
        )
    new_attention_mask = torch.zeros(
        dtype=attention_mask.dtype,
        device=attention_mask.device,
        size=(batch_size, seq_len),
    )
    if position_ids is not None:
        assert position_ids.ndim == 2
        new_position_ids = torch.zeros(
            dtype=position_ids.dtype,
            device=position_ids.device,
            size=(batch_size, seq_len),
        )
    else:
        new_position_ids = None

    for i in range(batch_size):
        if pre_process:
            new_input_ids[i, : seq_lens[i]] = input_ids[i, attention_mask[i]]
        new_attention_mask[i, : seq_lens[i]] = attention_mask[i, attention_mask[i]]
        if new_position_ids is not None:
            new_position_ids[i, : seq_lens[i]] = position_ids[i, attention_mask[i]]
    if pre_process:
        return new_input_ids, new_attention_mask, new_position_ids
    else:
        return input_ids, new_attention_mask, new_position_ids


def recover_left_padding(
    result,
    attention_mask: torch.Tensor,
    original_attention_mask: torch.Tensor,
    origin_seqlen: int,
    post_process: bool = True,
):
    """
    Recover left padding from result
    return result
    """
    if not post_process:
        return result
    shape = list(result.shape)
    batch_size = shape[0]
    shape[1] = origin_seqlen
    new_result = torch.zeros(dtype=result.dtype, device=result.device, size=shape)
    for i in range(batch_size):
        new_result[i, original_attention_mask[i]] = result[i, attention_mask[i]]
    return new_result


def tensor_rm_left_padding(
    x: torch.Tensor, attention_mask: torch.Tensor, sequence_parallel=False
) -> torch.Tensor:
    assert attention_mask.ndim == 2
    cp_size = parallel_state.get_context_parallel_world_size()
    assert cp_size == 1, "Context parallel size without seq_pack is not supported"
    if x.ndim < 2 or x.shape[:2] != attention_mask.shape:
        raise ValueError(
            f"x shape {x.shape} does not match attention_mask shape {attention_mask.shape}"
        )
    seq_lens = attention_mask.sum(dim=1)
    batch_size = x.shape[0]
    max_len = seq_lens.max().item()
    if sequence_parallel:
        sp_world_size = parallel_state.get_tensor_model_parallel_world_size()
        pad_size = (sp_world_size - max_len % sp_world_size) % sp_world_size
        max_len = max_len + pad_size
    out_shape = (batch_size, max_len) + tuple(x.shape[2:])
    output = torch.zeros(out_shape, dtype=x.dtype, device=x.device)
    for i in range(batch_size):
        output[i, : seq_lens[i]] = x[i, attention_mask[i]]
    return output

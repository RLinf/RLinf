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

"""Chunked fp32 log-probabilities of the language-model head.

Training never stores the ``[token, vocab]`` logits. Each chunk is a GEMM of the
bf16 hidden state and the head weight accumulated in fp32. The chunk keeps
only the log-probability of the target ids and the entropy, then it is freed.
The backward recomputes that same chunk from the saved hidden state.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Optional

import torch

from rlinf.scheduler import Worker


def _supports_fp32_out_dtype(tensor: torch.Tensor) -> bool:
    """Whether ``torch.mm(..., out_dtype=torch.float32)`` can be attempted."""
    return (
        Worker.torch_device_type == "cuda"
        and Worker.torch_platform is not None
        and Worker.torch_platform.is_available()
        and tensor.device.type == Worker.torch_device_type
    )


def _fp32_mm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """``left @ right`` with the products summed in fp32."""
    if _supports_fp32_out_dtype(left):
        try:
            return torch.mm(left, right, out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            pass
    return torch.mm(left.float(), right.float())


def _fp32_addmm(total: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> None:
    """Add ``left @ right`` into ``total``, summing the products in fp32."""
    if _supports_fp32_out_dtype(left):
        try:
            torch.addmm(total, left, right, out_dtype=torch.float32, out=total)
            return
        except (TypeError, RuntimeError):
            pass
    total.addmm_(left.float(), right.float())


class Fp32HeadLogProbs(torch.autograd.Function):
    """Log-probs at given ids and the entropy of the head logits, one chunk of rows at a time."""

    # 1024 rows keeps backward peak logits+grad_logits around ~3.6 GiB
    # (plus ~5.1 GiB fp32 grad_weight) at Qwen3.8's vocabulary.
    CHUNK_ROWS = 1024

    @staticmethod
    def forward(ctx, hidden_states, weight, ids, temperature):
        hidden_states = hidden_states.contiguous()
        ids = ids.contiguous()
        temperature = float(temperature)
        count = hidden_states.shape[0]
        log_probs = hidden_states.new_empty(ids.shape, dtype=torch.float32)
        log_normalizers = hidden_states.new_empty(count, dtype=torch.float32)
        entropy = hidden_states.new_empty(count, dtype=torch.float32)

        for rows in Fp32HeadLogProbs.chunks(count):
            logits = _fp32_mm(hidden_states[rows], weight.t()).div_(temperature)
            log_normalizers[rows] = logits.logsumexp(-1)
            log_probs[rows] = logits.gather(1, ids[rows]) - log_normalizers[rows, None]
            log_p = logits.sub_(log_normalizers[rows, None])
            entropy[rows] = -log_p.exp().mul_(log_p).sum(-1)
            del logits

        ctx.save_for_backward(hidden_states, weight, ids, log_normalizers, entropy)
        ctx.temperature = temperature
        ctx.set_materialize_grads(False)
        return log_probs, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_log_probs, grad_entropy):
        if grad_log_probs is None and grad_entropy is None:
            return None, None, None, None
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not need_h and not need_w:
            return None, None, None, None
        hidden_states, weight, ids, log_normalizers, entropy = ctx.saved_tensors
        grad_hidden_states = torch.empty_like(hidden_states) if need_h else None
        grad_weight = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            if need_w
            else None
        )
        grad_log_probs_f32 = (
            grad_log_probs.float() if grad_log_probs is not None else None
        )

        for rows in Fp32HeadLogProbs.chunks(hidden_states.shape[0]):
            log_p = _fp32_mm(hidden_states[rows], weight.t()).div_(ctx.temperature)
            log_p.sub_(log_normalizers[rows, None])
            probs = log_p.exp()
            if grad_log_probs_f32 is not None:
                grad_logits = probs * -grad_log_probs_f32[rows].sum(-1, keepdim=True)
            else:
                grad_logits = torch.zeros_like(probs)
            if grad_entropy is not None:
                grad_logits = grad_logits - log_p.add_(entropy[rows, None]).mul_(
                    probs
                ).mul_(grad_entropy[rows, None])
            if grad_log_probs_f32 is not None:
                for column in range(ids.shape[1]):
                    grad_logits.scatter_add_(
                        1,
                        ids[rows, column, None],
                        grad_log_probs_f32[rows, column, None],
                    )
            grad_logits = grad_logits.div_(ctx.temperature)
            if hidden_states.dtype == weight.dtype:
                grad_logits = grad_logits.to(hidden_states.dtype)
                if need_h:
                    grad_hidden_states[rows] = grad_logits @ weight
                if need_w:
                    _fp32_addmm(grad_weight, grad_logits.t(), hidden_states[rows])
            else:
                if need_h:
                    grad_hidden_states[rows] = (
                        grad_logits.to(weight.dtype) @ weight
                    ).to(hidden_states.dtype)
                if need_w:
                    _fp32_addmm(
                        grad_weight,
                        grad_logits.to(hidden_states.dtype).t(),
                        hidden_states[rows],
                    )
            del log_p, probs, grad_logits

        return (
            grad_hidden_states,
            grad_weight.to(dtype=weight.dtype) if grad_weight is not None else None,
            None,
            None,
        )

    @staticmethod
    def chunks(count: int):
        for start in range(0, count, Fp32HeadLogProbs.CHUNK_ROWS):
            yield slice(start, min(start + Fp32HeadLogProbs.CHUNK_ROWS, count))


def response_logprobs_from_hidden(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    input_ids: torch.Tensor,
    response_index: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-prob and entropy of the response tokens, without storing the logits.

    ``response_index`` addresses ``input_ids``. The token at that position is
    predicted by the hidden state one step earlier. A nonpositive index is
    padding and both returned values there are zero.

    Args:
        hidden: Backbone states, ``[batch, sequence, hidden]``.
        weight: ``lm_head`` weight, ``[vocab, hidden]``. Read inside the FSDP
            forward so the gathered parameter, not a shard, is what this sees.
        input_ids: Token ids, ``[batch, sequence]``.
        response_index: Positions in ``input_ids``, ``[batch, responses]``.
        temperature: Divides the fp32 logits. Training uses 1.

    Returns:
        Log-probs and entropy, each ``[batch, responses]`` in fp32.
    """
    valid = response_index > 0
    log_probs = hidden.new_zeros(response_index.shape, dtype=torch.float32)
    entropy = hidden.new_zeros(response_index.shape, dtype=torch.float32)
    if not bool(valid.any()):
        if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
            zero_anchor = hidden.float().sum() * 0.0 + weight.float().sum() * 0.0
            log_probs = log_probs + zero_anchor
        return log_probs, entropy

    batch_index = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
    predict_from = response_index.clamp(min=1) - 1
    token_ids = input_ids.gather(1, response_index.clamp(min=1))
    selected_hidden = hidden[batch_index, predict_from][valid]
    selected_ids = token_ids[valid].unsqueeze(-1)
    selected_log_probs, selected_entropy = Fp32HeadLogProbs.apply(
        selected_hidden.to(dtype=weight.dtype),
        weight,
        selected_ids,
        float(temperature),
    )
    log_probs[valid] = selected_log_probs[:, 0]
    entropy[valid] = selected_entropy
    return log_probs, entropy


def response_logprobs_and_heads_from_hidden(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    input_ids: torch.Tensor,
    response_index: torch.Tensor,
    head_ids: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute response log-probs, entropy, and top-K head log-probs in one chunked fp32 GEMM.

    Args:
        hidden: Backbone states, ``[batch, sequence, hidden]``.
        weight: ``lm_head`` weight, ``[vocab, hidden]``.
        input_ids: Token ids, ``[batch, sequence]``.
        response_index: Positions in ``input_ids``, ``[batch, responses]``.
        head_ids: Sampler top-K head token ids, ``[batch, responses, K]``.
        temperature: Divides the fp32 logits. Training uses 1.

    Returns:
        ``(log_probs, entropy, train_head_log_probs)`` in fp32 with shapes
        ``[batch, responses]``, ``[batch, responses]``, and
        ``[batch, responses, K]``.
    """
    valid = response_index > 0
    k = int(head_ids.shape[-1])
    log_probs = hidden.new_zeros(response_index.shape, dtype=torch.float32)
    entropy = hidden.new_zeros(response_index.shape, dtype=torch.float32)
    train_head_log_probs = hidden.new_zeros(
        (*response_index.shape, k), dtype=torch.float32
    )
    if not bool(valid.any()):
        if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
            zero_anchor = hidden.float().sum() * 0.0 + weight.float().sum() * 0.0
            log_probs = log_probs + zero_anchor
        return log_probs, entropy, train_head_log_probs

    batch_index = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
    predict_from = response_index.clamp(min=1) - 1
    token_ids = input_ids.gather(1, response_index.clamp(min=1))
    selected_hidden = hidden[batch_index, predict_from][valid]
    selected_target = token_ids[valid].unsqueeze(-1)
    selected_heads = head_ids[valid].to(device=selected_target.device, dtype=torch.long)
    combined_ids = torch.cat([selected_target, selected_heads], dim=-1)
    combined_log_probs, selected_entropy = Fp32HeadLogProbs.apply(
        selected_hidden.to(dtype=weight.dtype),
        weight,
        combined_ids,
        float(temperature),
    )
    log_probs[valid] = combined_log_probs[:, 0]
    entropy[valid] = selected_entropy
    train_head_log_probs[valid] = combined_log_probs[:, 1:]
    return log_probs, entropy, train_head_log_probs


def _chunked_fp32_logprobs_no_grad(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Compute FP32 target log-probs in chunks without autograd or entropy overhead."""
    hidden_states = hidden_states.contiguous()
    ids = ids.contiguous()
    temperature = float(temperature)
    count = hidden_states.shape[0]
    log_probs = hidden_states.new_empty(ids.shape, dtype=torch.float32)

    for rows in Fp32HeadLogProbs.chunks(count):
        logits = _fp32_mm(hidden_states[rows], weight.t()).div_(temperature)
        log_z = logits.logsumexp(-1, keepdim=True)
        log_probs[rows] = logits.gather(1, ids[rows]) - log_z
        del logits, log_z

    return log_probs


def _extract_hidden_states(output: Any) -> torch.Tensor:
    """Extract the ``[batch, seq, hidden]`` tensor from a backbone forward output."""
    if torch.is_tensor(output):
        return output
    last_hidden = getattr(output, "last_hidden_state", None)
    if torch.is_tensor(last_hidden):
        return last_hidden
    if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
        return output[0]
    raise TypeError(
        "actor.use_fp32_head=True expects backbone output to be a Tensor or expose "
        f"`last_hidden_state` / `tuple[0]`, got {type(output).__name__}."
    )


def validate_fp32_head_model(
    model: torch.nn.Module,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Validate and return ``(backbone, lm_head)`` for chunked FP32 head execution."""
    backbone = getattr(model, "model", None)
    get_head = getattr(model, "get_output_embeddings", None)
    lm_head = get_head() if callable(get_head) else None
    if not isinstance(backbone, torch.nn.Module) or not isinstance(
        lm_head, torch.nn.Module
    ):
        raise ValueError(
            "actor.use_fp32_head=True requires the model to expose both `.model` "
            "and `get_output_embeddings()`."
        )
    if getattr(lm_head, "weight", None) is None:
        raise ValueError(
            "actor.use_fp32_head=True requires `get_output_embeddings()` to expose `.weight`."
        )
    if getattr(lm_head, "bias", None) is not None:
        raise ValueError(
            "actor.use_fp32_head=True does not support an lm_head with bias."
        )
    return backbone, lm_head


def _unwrap_fp32_head_output(raw_out: Any) -> dict[str, torch.Tensor]:
    """Locate the hooked FP32 head output dict returned through the root forward."""
    if isinstance(raw_out, dict) and "_rlinf_fp32_head_lp" in raw_out:
        return raw_out
    logits_attr = getattr(raw_out, "logits", None)
    if isinstance(logits_attr, dict) and "_rlinf_fp32_head_lp" in logits_attr:
        return logits_attr
    if (
        isinstance(raw_out, (tuple, list))
        and raw_out
        and isinstance(raw_out[0], dict)
        and "_rlinf_fp32_head_lp" in raw_out[0]
    ):
        return raw_out[0]
    raise RuntimeError(
        "actor.use_fp32_head=True failed to receive chunked FP32 head outputs "
        f"from {type(raw_out).__name__}."
    )


def forward_chunked_fp32_head(
    model: torch.nn.Module,
    model_inputs: dict[str, Any],
    *,
    batch_indices: torch.Tensor,
    predict_positions: torch.Tensor,
    target_ids: torch.Tensor,
    temperature: float,
    amp_context: Any,
    activation_offload_context: Any = None,
    calculate_entropy: bool = True,
    head_ids: Optional[torch.Tensor] = None,
    dummy_hidden_slice: Optional[tuple[slice, slice]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run one batched or packed forward pass with a chunked FP32 LM head.

    Avoids materializing ``[batch, seq_len, vocab_size]`` logits for both
    padded and packed (``enable_dynamic_batch_size``) batches across training
    and inference/recompute passes. Backbone hidden states are captured via a
    forward hook and projected in chunks inside the ``lm_head`` forward hook so
    FSDP2 root unsharding and post-backward hook registration stay intact.

    Args:
        model: Root causal LM / VLM (optionally FSDP2-wrapped).
        model_inputs: Keyword arguments forwarded to ``model(...)``
            (``input_ids``, ``attention_mask``, ``position_ids``, ``use_cache``,
            and any multimodal inputs).
        batch_indices: 1D long tensor ``[N]`` selecting batch rows in the
            backbone hidden state tensor.
        predict_positions: 1D long tensor ``[N]`` selecting sequence positions
            in the backbone hidden states that predict ``target_ids``.
        target_ids: 1D long tensor ``[N]`` of target vocabulary token ids.
        temperature: Softmax temperature dividing FP32 logits.
        amp_context: AMP autocast context manager.
        activation_offload_context: Optional activation CPU offload context
            manager (defaults to ``nullcontext()``).
        calculate_entropy: Whether to also compute per-token entropy in FP32.
        head_ids: Optional 2D long tensor ``[N, K]`` of top-K candidate ids for
            score centering.
        dummy_hidden_slice: Optional ``(batch_slice, seq_slice)`` locating a
            dummy visual row in the backbone hidden states so its zero-weighted
            sum stays in the autograd graph when gradients are enabled.

    Returns:
        ``(selected_logprobs, selected_entropy, selected_head_logprobs)`` in
        FP32 with shapes ``[N]``, ``[N]`` (or ``None`` when
        ``calculate_entropy=False``), and ``[N, K]`` (or ``None`` when
        ``head_ids is None``).
    """
    backbone, lm_head = validate_fp32_head_model(model)
    call_inputs = dict(model_inputs)
    call_inputs["use_cache"] = False

    captured_hidden: list[torch.Tensor] = []

    def _capture_backbone(_module, _args, output):
        captured_hidden.append(_extract_hidden_states(output))

    def _slice_empty_lm_head_input(_module, args):
        # Guarantee lm_head never materializes [B, S, V] logits even on models
        # whose forward() ignores logits_to_keep.
        if (
            args
            and torch.is_tensor(args[0])
            and args[0].ndim >= 2
            and args[0].shape[1] > 0
        ):
            return (args[0][:, :0, :], *args[1:])
        return None

    def _chunked_head_hook(_module, _args, _output):
        if not captured_hidden:
            raise RuntimeError(
                "actor.use_fp32_head=True did not capture backbone hidden states "
                "before lm_head executed."
            )
        hidden = captured_hidden.pop()
        lm_weight = lm_head.weight
        dev = hidden.device

        if batch_indices.numel() == 0:
            sel_lp = hidden.new_zeros((0,), dtype=torch.float32)
            if torch.is_grad_enabled() and (
                hidden.requires_grad or lm_weight.requires_grad
            ):
                # Keep both backbone hidden states and lm_head.weight in the
                # autograd graph so all-masked / DP-padded rows still run
                # backward() with exact zero grads and trigger FSDP2 hooks.
                zero_anchor = hidden.float().sum() * 0.0 + lm_weight.float().sum() * 0.0
                sel_lp = sel_lp + zero_anchor
            out: dict[str, torch.Tensor] = {"_rlinf_fp32_head_lp": sel_lp}
            if calculate_entropy:
                out["_rlinf_fp32_head_ent"] = hidden.new_zeros(
                    (0,), dtype=torch.float32
                )
            if head_ids is not None:
                k = int(head_ids.shape[-1]) if head_ids.ndim == 2 else 0
                out["_rlinf_fp32_head_topk"] = hidden.new_zeros(
                    (0, k), dtype=torch.float32
                )
            return out

        b_idx = batch_indices.to(device=dev, dtype=torch.long)
        p_idx = predict_positions.to(device=dev, dtype=torch.long)
        tgt = target_ids.to(device=dev, dtype=torch.long).unsqueeze(-1)
        selected_hidden = hidden[b_idx, p_idx].to(dtype=lm_weight.dtype)
        if head_ids is not None:
            combined_ids = torch.cat(
                [tgt, head_ids.to(device=dev, dtype=torch.long)], dim=-1
            )
        else:
            combined_ids = tgt

        if not torch.is_grad_enabled() and not calculate_entropy:
            combined_lp = _chunked_fp32_logprobs_no_grad(
                selected_hidden, lm_weight, combined_ids, float(temperature)
            )
            sel_ent = None
        else:
            combined_lp, sel_ent = Fp32HeadLogProbs.apply(
                selected_hidden, lm_weight, combined_ids, float(temperature)
            )

        # Clone sliced outputs so FSDP2 root post-forward never registers
        # pre-backward hooks on view tensors.
        sel_lp = combined_lp[:, 0].clone()
        if (
            dummy_hidden_slice is not None
            and torch.is_grad_enabled()
            and hidden.requires_grad
        ):
            dummy_anchor = (
                hidden[dummy_hidden_slice[0], dummy_hidden_slice[1], :].float().sum()
                * 0.0
            )
            sel_lp = sel_lp + dummy_anchor

        out = {"_rlinf_fp32_head_lp": sel_lp}
        if calculate_entropy:
            assert sel_ent is not None
            out["_rlinf_fp32_head_ent"] = sel_ent
        if head_ids is not None:
            out["_rlinf_fp32_head_topk"] = combined_lp[:, 1:].clone()
        return out

    # Call the root module so FSDP2 unshards root-level parameters (final
    # norm and lm_head) and attaches pre-/post-backward hooks to the returned
    # chunked logprob tensors, while never allocating [B, S, V] logits.
    backbone_hook = backbone.register_forward_hook(_capture_backbone)
    head_pre_hook = lm_head.register_forward_pre_hook(_slice_empty_lm_head_input)
    head_hook = lm_head.register_forward_hook(_chunked_head_hook)
    offload_ctx = (
        activation_offload_context
        if activation_offload_context is not None
        else nullcontext()
    )
    try:
        with amp_context, offload_ctx:
            raw_out = model(**call_inputs)
    finally:
        backbone_hook.remove()
        head_pre_hook.remove()
        head_hook.remove()

    head_dict = _unwrap_fp32_head_output(raw_out)
    return (
        head_dict["_rlinf_fp32_head_lp"],
        head_dict.get("_rlinf_fp32_head_ent"),
        head_dict.get("_rlinf_fp32_head_topk"),
    )

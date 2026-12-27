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

from typing import Any, Callable, Optional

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


def forward_chunked_fp32_head(
    model: torch.nn.Module,
    m_batch: dict[str, Any],
    *,
    device: torch.device | int,
    temperature: float,
    amp_context: Any,
    activation_offload_context_fn: Callable[[], Any],
    collect_heads: bool = False,
    accepts_mm_token_type_ids: bool = True,
    dummy_visual_row_fn: Optional[
        Callable[
            [Optional[dict[str, Any]]],
            Optional[tuple[torch.Tensor, dict[str, torch.Tensor]]],
        ]
    ] = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], Optional[list[torch.Tensor]]]:
    """Run unpadded backbone forward + chunked FP32 LM head on response tokens.

    Avoids materializing full ``[seq_len, vocab_size]`` logits on long
    sequences. When ``collect_heads`` is True and ``m_batch`` carries
    ``rollout_topk_ids``, also evaluates trainer log-probs on those candidate
    token ids in the same chunked GEMM.
    """
    backbone = model.model
    lm_head = model.get_output_embeddings()
    mm_list = m_batch.get("multi_modal_inputs")
    topk_ids_list = m_batch.get("rollout_topk_ids") if collect_heads else None

    logprobs_rows: list[torch.Tensor] = []
    entropy_rows: list[torch.Tensor] = []
    train_head_rows: Optional[list[torch.Tensor]] = (
        [] if topk_ids_list is not None else None
    )

    for idx, (row, mask_row) in enumerate(
        zip(m_batch["input_ids"], m_batch["response_mask"])
    ):
        row_mm = mm_list[idx] if mm_list is not None else None
        dummy_visual = (
            dummy_visual_row_fn(row_mm) if dummy_visual_row_fn is not None else None
        )
        sample_mask = mask_row.to(device=device, dtype=torch.bool)
        resp_pos = sample_mask.nonzero(as_tuple=False).flatten()
        effective_mm = row_mm
        appended_dummy_len = 0
        if dummy_visual is not None:
            dummy_ids, dummy_mm = dummy_visual
            if resp_pos.numel() == 0:
                sample_ids = dummy_ids.to(device).unsqueeze(0)
                effective_mm = dummy_mm
            else:
                sample_ids = torch.cat(
                    [row.to(device), dummy_ids.to(device)], dim=0
                ).unsqueeze(0)
                appended_dummy_len = int(dummy_ids.shape[0])
                merged_mm: dict[str, Any] = dict(row_mm) if row_mm is not None else {}
                for key, val in dummy_mm.items():
                    if key == "mm_token_type_ids":
                        base_types = (
                            merged_mm[key].to(device=device, dtype=torch.long).flatten()
                            if key in merged_mm
                            else torch.zeros(
                                row.shape[0], dtype=torch.long, device=device
                            )
                        )
                        merged_mm[key] = torch.cat(
                            [
                                base_types,
                                val.to(device=device, dtype=torch.long).flatten(),
                            ],
                            dim=0,
                        )
                    else:
                        merged_mm[key] = val
                effective_mm = merged_mm
        else:
            sample_ids = row.to(device).unsqueeze(0)
        sample_attn = torch.ones_like(sample_ids, dtype=torch.long)
        model_inputs: dict[str, Any] = {
            "input_ids": sample_ids,
            "attention_mask": sample_attn,
            "use_cache": False,
            "return_dict": False,
            "logits_to_keep": slice(0, 0),
        }
        if effective_mm is not None:
            for key, val in effective_mm.items():
                if key == "mm_token_type_ids" and not accepts_mm_token_type_ids:
                    continue
                tensor = val.to(device)
                if key == "mm_token_type_ids" and tensor.ndim == 1:
                    tensor = tensor.unsqueeze(0)
                model_inputs[key] = tensor

        captured_hidden: list[torch.Tensor] = []

        def _capture_backbone(_module, _args, output):
            captured_hidden.append(output[0])

        def _chunked_head_hook(_module, _args, _output):
            hidden = captured_hidden.pop()
            lm_weight = lm_head.weight
            if resp_pos.numel() == 0:
                sel_lp = hidden.new_zeros((1, 0), dtype=torch.float32)
                if torch.is_grad_enabled() and (
                    hidden.requires_grad or lm_weight.requires_grad
                ):
                    # Keep both backbone hidden states and lm_head.weight in the
                    # autograd graph so all-masked / DP-padded rows still run
                    # backward() with exact zero grads and trigger FSDP2 hooks.
                    zero_anchor = (
                        hidden.float().sum() * 0.0 + lm_weight.float().sum() * 0.0
                    )
                    sel_lp = sel_lp + zero_anchor
                sel_ent = hidden.new_zeros((1, 0), dtype=torch.float32)
                if train_head_rows is not None:
                    k = (
                        int(topk_ids_list[idx].shape[-1])
                        if topk_ids_list[idx].ndim == 2
                        else 0
                    )
                    return (
                        sel_lp,
                        sel_ent,
                        hidden.new_zeros((1, 0, k), dtype=torch.float32),
                    )
                return (sel_lp, sel_ent)
            dummy_anchor = (
                hidden[:, -appended_dummy_len:, :].float().sum() * 0.0
                if appended_dummy_len > 0
                and torch.is_grad_enabled()
                and hidden.requires_grad
                else None
            )
            if train_head_rows is not None:
                head_ids = topk_ids_list[idx].to(device=device, dtype=torch.long)
                sel_lp, sel_ent, sel_head = response_logprobs_and_heads_from_hidden(
                    hidden,
                    lm_weight,
                    sample_ids,
                    resp_pos.unsqueeze(0),
                    head_ids.unsqueeze(0),
                    temperature=temperature,
                )
                if dummy_anchor is not None:
                    sel_lp = sel_lp + dummy_anchor
                return sel_lp, sel_ent, sel_head
            sel_lp, sel_ent = response_logprobs_from_hidden(
                hidden,
                lm_weight,
                sample_ids,
                resp_pos.unsqueeze(0),
                temperature=temperature,
            )
            if dummy_anchor is not None:
                sel_lp = sel_lp + dummy_anchor
            return sel_lp, sel_ent

        # Call the root module so FSDP2 unshards root-level parameters (final
        # norm and lm_head) and attaches pre-/post-backward hooks to the
        # returned chunked logprob tensors, while logits_to_keep=slice(0, 0)
        # keeps the full [seq_len, vocab] logits unallocated.
        backbone_hook = backbone.register_forward_hook(_capture_backbone)
        head_hook = lm_head.register_forward_hook(_chunked_head_hook)
        try:
            with amp_context, activation_offload_context_fn():
                head_out = model(**model_inputs)[0]
        finally:
            backbone_hook.remove()
            head_hook.remove()

        if train_head_rows is not None:
            sel_lp, sel_ent, sel_head = head_out
        else:
            sel_lp, sel_ent = head_out
            sel_head = None

        seq_lp = sel_lp.new_zeros(row.shape[0], dtype=torch.float32)
        seq_ent = sel_ent.new_zeros(row.shape[0], dtype=torch.float32)
        if resp_pos.numel() > 0:
            seq_lp[resp_pos] = sel_lp[0]
            seq_ent[resp_pos] = sel_ent[0]
        elif sel_lp.requires_grad:
            seq_lp = seq_lp + sel_lp.sum()
        if train_head_rows is not None and sel_head is not None:
            train_head_rows.append(sel_head[0])

        logprobs_rows.append(seq_lp)
        entropy_rows.append(seq_ent)

    return logprobs_rows, entropy_rows, train_head_rows

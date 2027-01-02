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


def _disable_autocast(device: torch.device):
    """Return a context manager disabling AMP autocast on ``device``."""
    if device.type == "meta":
        return nullcontext()
    return torch.amp.autocast(device_type=device.type, enabled=False)


def _fp32_mm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """``left @ right`` with the products summed in fp32."""
    with _disable_autocast(left.device):
        if _supports_fp32_out_dtype(left):
            try:
                return torch.mm(left, right, out_dtype=torch.float32)
            except (TypeError, RuntimeError, NotImplementedError):
                pass
        return torch.mm(left.float(), right.float())


def _fp32_addmm(total: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> None:
    """Add ``left @ right`` into ``total``, summing the products in fp32."""
    with _disable_autocast(left.device):
        if _supports_fp32_out_dtype(left):
            try:
                torch.addmm(total, left, right, out_dtype=torch.float32, out=total)
                return
            except (TypeError, RuntimeError, NotImplementedError):
                pass
        total.addmm_(left.float(), right.float())


class Fp32HeadLogProbs(torch.autograd.Function):
    """Log-probs at given ids and the entropy of the head logits, one chunk of rows at a time."""

    # 1024 rows keeps backward peak logits+grad_logits around ~3.6 GiB
    # (plus ~5.1 GiB fp32 grad_weight) at Qwen3.8's vocabulary.
    CHUNK_ROWS = 1024

    @staticmethod
    def forward(ctx, hidden_states, weight, ids, temperature, calculate_entropy=True):
        with _disable_autocast(hidden_states.device):
            hidden_states = hidden_states.contiguous()
            ids = ids.contiguous()
            temperature = float(temperature)
            calculate_entropy = bool(calculate_entropy)
            count = hidden_states.shape[0]
            log_probs = hidden_states.new_empty(ids.shape, dtype=torch.float32)
            log_normalizers = hidden_states.new_empty(count, dtype=torch.float32)
            entropy = (
                hidden_states.new_empty(count, dtype=torch.float32)
                if calculate_entropy
                else None
            )

            for rows in Fp32HeadLogProbs.chunks(count):
                logits = _fp32_mm(hidden_states[rows], weight.t()).div_(temperature)
                log_normalizers[rows] = logits.logsumexp(-1)
                log_probs[rows] = (
                    logits.gather(1, ids[rows]) - log_normalizers[rows, None]
                )
                if calculate_entropy:
                    assert entropy is not None
                    log_p = logits.sub_(log_normalizers[rows, None])
                    entropy[rows] = -log_p.exp().mul_(log_p).sum(-1)
                    del log_p
                del logits

            if calculate_entropy:
                assert entropy is not None
                ctx.save_for_backward(
                    hidden_states, weight, ids, log_normalizers, entropy
                )
            else:
                ctx.save_for_backward(hidden_states, weight, ids, log_normalizers)
            ctx.temperature = temperature
            ctx.calculate_entropy = calculate_entropy
            ctx.set_materialize_grads(False)
            return log_probs, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_log_probs, grad_entropy):
        if grad_log_probs is None and grad_entropy is None:
            return None, None, None, None, None
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not need_h and not need_w:
            return None, None, None, None, None
        if ctx.calculate_entropy:
            hidden_states, weight, ids, log_normalizers, entropy = ctx.saved_tensors
        else:
            hidden_states, weight, ids, log_normalizers = ctx.saved_tensors
            entropy = None
        with _disable_autocast(hidden_states.device):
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
                    grad_logits = probs * -grad_log_probs_f32[rows].sum(
                        -1, keepdim=True
                    )
                else:
                    grad_logits = torch.zeros_like(probs)
                if grad_entropy is not None:
                    assert entropy is not None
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
                None,
            )

    @staticmethod
    def chunks(count: int):
        for start in range(0, count, Fp32HeadLogProbs.CHUNK_ROWS):
            yield slice(start, min(start + Fp32HeadLogProbs.CHUNK_ROWS, count))


def _chunked_fp32_logprobs_no_grad(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    ids: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Compute FP32 target log-probs in chunks without autograd or entropy overhead."""
    with _disable_autocast(hidden_states.device):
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


def validate_fp32_head_model(model: torch.nn.Module) -> torch.nn.Module:
    """Validate and return ``lm_head`` for chunked FP32 head execution."""
    get_head = getattr(model, "get_output_embeddings", None)
    lm_head = get_head() if callable(get_head) else None
    if not isinstance(lm_head, torch.nn.Module):
        raise ValueError(
            "actor.use_fp32_head=True requires the model to expose "
            "`get_output_embeddings()` returning an nn.Module."
        )
    if getattr(lm_head, "weight", None) is None:
        raise ValueError(
            "actor.use_fp32_head=True requires `get_output_embeddings()` to expose `.weight`."
        )
    if getattr(lm_head, "bias", None) is not None:
        raise ValueError(
            "actor.use_fp32_head=True does not support an lm_head with bias."
        )
    if (
        getattr(lm_head, "lora_A", None) is not None
        or getattr(lm_head, "base_layer", None) is not None
    ):
        raise ValueError(
            "actor.use_fp32_head=True does not support a LoRA-wrapped lm_head."
        )
    cfg = getattr(model, "config", None)
    for sub_cfg in (cfg, getattr(cfg, "text_config", None)):
        if sub_cfg is None:
            continue
        softcap = getattr(sub_cfg, "final_logit_softcapping", None)
        if softcap is not None and float(softcap) != 0.0:
            raise ValueError(
                "actor.use_fp32_head=True does not support models with "
                f"final_logit_softcapping={softcap!r}."
            )
        logit_scale = getattr(sub_cfg, "logit_scale", None)
        if logit_scale is not None and float(logit_scale) != 1.0:
            raise ValueError(
                "actor.use_fp32_head=True does not support models with "
                f"logit_scale={logit_scale!r}."
            )
    return lm_head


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
    entropy_requires_grad: bool = True,
    head_ids: Optional[torch.Tensor] = None,
    dummy_hidden_slice: Optional[tuple[slice, slice]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run one batched or packed forward pass with a chunked FP32 LM head.

    Avoids materializing ``[batch, seq_len, vocab_size]`` logits for both
    padded and packed (``enable_dynamic_batch_size``) batches across training
    and inference/recompute passes. Hidden states are captured directly from
    ``lm_head``'s input pre-hook (without assuming a ``.model`` backbone
    attribute), projected in FP32 chunks inside ``lm_head``'s ``prepend=True``
    post-hook so ``lm_head`` FSDP2 hooks run on the chunked output, intercepted
    after ``lm_head``'s FSDP2 post-forward so HF ``model.forward()`` only sees
    a zero-element logits tensor, and restored at the root ``prepend=True``
    post-hook so root FSDP2 post-forward hooks attach cleanly.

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
        entropy_requires_grad: Whether entropy gradients are needed for loss
            backward. When ``False``, ``selected_entropy`` is detached before
            packing so ``Fp32HeadLogProbs.backward`` receives
            ``grad_entropy=None`` via ``set_materialize_grads(False)``.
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
    lm_head = validate_fp32_head_model(model)
    call_inputs = dict(model_inputs)
    call_inputs["use_cache"] = False

    captured_hidden: list[torch.Tensor] = []
    captured_empty_meta: list[tuple[torch.Size, torch.dtype]] = []
    captured_vocab_size: list[int] = []
    captured_packed: list[torch.Tensor] = []
    head_hook_ran = False

    def _capture_and_slice_lm_head_input(_module, args):
        # Capture the un-sliced hidden states directly at lm_head entry (works
        # for standard HF models, PeftModel, and .transformer/.gpt_neox
        # backbones), then pass a 0-length slice so lm_head never materializes
        # [B, S, V] / [N, V] logits.
        if not args or not torch.is_tensor(args[0]) or args[0].ndim < 2:
            raise TypeError(
                "actor.use_fp32_head=True expects lm_head input to be a Tensor "
                "with ndim >= 2."
            )
        raw_hidden = args[0]
        captured_hidden.append(raw_hidden)
        seq_dim = raw_hidden.ndim - 2
        empty_in = (
            raw_hidden.narrow(seq_dim, 0, 0)
            if raw_hidden.shape[seq_dim] > 0
            else raw_hidden
        )
        captured_empty_meta.append((empty_in.shape, empty_in.dtype))
        return (empty_in, *args[1:])

    def _align_empty_lm_head_input_dtype(_module, args):
        # Runs after lm_head's FSDP2 _pre_forward (if sharded) so lm_head.weight
        # is already unsharded to its live compute dtype. Align the 0-element
        # dummy input dtype so F.linear never fails with a mixed-dtype error when
        # amp_autocast is disabled and cast_forward_inputs=False.
        if args and torch.is_tensor(args[0]):
            target_dtype = lm_head.weight.dtype
            if args[0].dtype != target_dtype:
                aligned = args[0].to(dtype=target_dtype)
                if captured_empty_meta:
                    captured_empty_meta[-1] = (aligned.shape, aligned.dtype)
                return (aligned, *args[1:])
        return None

    def _chunked_head_hook(_module, _args, _output):
        nonlocal head_hook_ran
        head_hook_ran = True
        if not captured_hidden:
            raise RuntimeError(
                "actor.use_fp32_head=True did not capture hidden states "
                "before lm_head executed."
            )
        hidden = captured_hidden.pop()
        if hidden.ndim == 2:
            input_ids = call_inputs.get("input_ids")
            if (
                torch.is_tensor(input_ids)
                and input_ids.ndim == 2
                and hidden.shape[0] == input_ids.shape[0] * input_ids.shape[1]
            ):
                hidden = hidden.reshape(
                    input_ids.shape[0], input_ids.shape[1], hidden.shape[-1]
                )
            else:
                raise ValueError(
                    "actor.use_fp32_head=True received 2D lm_head hidden states "
                    f"of shape {tuple(hidden.shape)} that cannot be reshaped to "
                    "match input_ids."
                )
        lm_weight = lm_head.weight
        captured_vocab_size.append(int(lm_weight.shape[0]))
        dev = hidden.device

        # Pack [sel_lp, (sel_ent), (sel_topk...)] into a single contiguous FP32
        # tensor so FSDP2 post-forward hooks attach cleanly.
        with _disable_autocast(dev):
            if batch_indices.numel() == 0:
                k = (
                    int(head_ids.shape[-1])
                    if (head_ids is not None and head_ids.ndim == 2)
                    else 0
                )
                cols = 1 + int(calculate_entropy) + (k if head_ids is not None else 0)
                packed = hidden.new_zeros((0, cols), dtype=torch.float32)
                if torch.is_grad_enabled() and (
                    hidden.requires_grad or lm_weight.requires_grad
                ):
                    # Keep active tensors in the autograd graph without allocating
                    # full FP32 copies so all-masked / DP-padded rows still run
                    # backward() with exact zero grads and trigger FSDP2 hooks.
                    zero_anchor = packed.new_zeros(())
                    if hidden.requires_grad:
                        zero_anchor = (
                            zero_anchor + hidden.sum(dtype=torch.float32) * 0.0
                        )
                    if lm_weight.requires_grad:
                        zero_anchor = (
                            zero_anchor + lm_weight.sum(dtype=torch.float32) * 0.0
                        )
                    packed = packed + zero_anchor
                return packed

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
                    selected_hidden,
                    lm_weight,
                    combined_ids,
                    float(temperature),
                    bool(calculate_entropy),
                )

            sel_lp = combined_lp[:, 0]
            if (
                dummy_hidden_slice is not None
                and torch.is_grad_enabled()
                and hidden.requires_grad
            ):
                dummy_anchor = (
                    hidden[dummy_hidden_slice[0], dummy_hidden_slice[1], :].sum(
                        dtype=torch.float32
                    )
                    * 0.0
                )
                sel_lp = sel_lp + dummy_anchor

            parts: list[torch.Tensor] = [sel_lp.unsqueeze(-1)]
            if calculate_entropy:
                assert sel_ent is not None
                ent_col = sel_ent if entropy_requires_grad else sel_ent.detach()
                parts.append(ent_col.unsqueeze(-1))
            if head_ids is not None:
                parts.append(combined_lp[:, 1:])
            # torch.cat allocates a fresh non-view FP32 tensor so FSDP2
            # post-forward hooks never register on view tensors.
            return torch.cat(parts, dim=-1)

    def _intercept_post_fsdp_head_output(_module, _args, output):
        # Runs after lm_head's FSDP2 _post_forward (if lm_head is an FSDPModule)
        # so ``output`` already carries lm_head's post-backward hook. Hand HF's
        # model.forward() a harmless 0-element logits tensor so post-head model
        # code cannot inspect or mutate the packed FP32 outputs.
        captured_packed.append(output)
        empty_shape, empty_dtype = captured_empty_meta.pop()
        vocab_size = captured_vocab_size.pop()
        return output.new_empty((*empty_shape[:-1], vocab_size), dtype=empty_dtype)

    def _restore_packed_for_root_fsdp(_module, _args, _output):
        # Runs before root FSDP2 _post_forward so the root module attaches its
        # post-backward hook directly to the packed FP32 tensor.
        if captured_packed:
            return captured_packed[-1]
        return None

    # Hook execution order:
    # 1. lm_head pre-hook (prepend=True): capture full hidden, narrow input to 0.
    # 2. lm_head FSDP2 _pre_forward (if sharded) unshards lm_head.weight.
    # 3. lm_head pre-hook (prepend=False): align 0-element input dtype to live
    #    lm_head.weight.dtype -> lm_head.forward(empty).
    # 4. lm_head post-hook (prepend=True): compute packed FP32 head outputs while
    #    lm_head.weight is unsharded.
    # 5. lm_head FSDP2 _post_forward (if sharded): wrap packed with post-backward hook.
    # 6. lm_head post-hook (prepend=False): stash wrapped packed, return 0-element
    #    logits tensor to HF model.forward().
    # 7. root post-hook (prepend=True): hand stashed packed to root FSDP2 _post_forward.
    head_pre_hook = lm_head.register_forward_pre_hook(
        _capture_and_slice_lm_head_input, prepend=True
    )
    head_pre_cast_hook = lm_head.register_forward_pre_hook(
        _align_empty_lm_head_input_dtype, prepend=False
    )
    head_hook = lm_head.register_forward_hook(_chunked_head_hook, prepend=True)
    head_post_hook = lm_head.register_forward_hook(
        _intercept_post_fsdp_head_output, prepend=False
    )
    root_post_hook = model.register_forward_hook(
        _restore_packed_for_root_fsdp, prepend=True
    )
    offload_ctx = (
        activation_offload_context
        if activation_offload_context is not None
        else nullcontext()
    )
    try:
        with amp_context, offload_ctx:
            raw_out = model(**call_inputs)
    finally:
        head_pre_hook.remove()
        head_pre_cast_hook.remove()
        head_hook.remove()
        head_post_hook.remove()
        root_post_hook.remove()

    if not head_hook_ran or not torch.is_tensor(raw_out):
        raise RuntimeError(
            "actor.use_fp32_head=True did not trigger lm_head during model forward."
        )
    packed = raw_out
    sel_lp = packed[:, 0]
    col = 1
    sel_ent: Optional[torch.Tensor] = None
    if calculate_entropy:
        sel_ent = packed[:, col]
        if not entropy_requires_grad:
            sel_ent = sel_ent.detach()
        col += 1
    sel_topk: Optional[torch.Tensor] = None
    if head_ids is not None:
        sel_topk = packed[:, col:]
    return sel_lp, sel_ent, sel_topk

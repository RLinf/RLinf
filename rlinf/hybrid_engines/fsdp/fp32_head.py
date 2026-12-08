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


def _disable_autocast(device_type: str):
    """Disable AMP autocast for ``device_type`` when supported by PyTorch."""
    is_available = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
    if callable(is_available) and not is_available(device_type):
        return nullcontext()
    try:
        return torch.amp.autocast(device_type=device_type, enabled=False)
    except (RuntimeError, ValueError):
        return nullcontext()


def _fp32_mm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """``left @ right`` with the products summed in fp32."""
    with _disable_autocast(left.device.type):
        if _supports_fp32_out_dtype(left):
            try:
                return torch.mm(left, right, out_dtype=torch.float32)
            except (TypeError, RuntimeError):
                pass
        return torch.mm(left.float(), right.float())


def _fp32_addmm(total: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> None:
    """Add ``left @ right`` into ``total``, summing the products in fp32."""
    with _disable_autocast(left.device.type):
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


def resolve_chunked_fp32_lm_head(model: torch.nn.Module) -> torch.nn.Linear | None:
    """Return ``lm_head`` if ``model`` can safely run chunked FP32 LM-head CE.

    Requires a bias-free ``nn.Linear`` output embedding without PEFT/LoRA
    adapters wrapped directly on ``lm_head`` and without post-head logit
    softcapping.
    """
    get_base = getattr(model, "get_base_model", None)
    base_model = get_base() if callable(get_base) else model

    for candidate in (model, base_model):
        cfg = getattr(candidate, "config", None)
        if cfg is None:
            continue
        text_cfg = getattr(cfg, "text_config", cfg)
        if getattr(cfg, "final_logit_softcapping", None) or getattr(
            text_cfg, "final_logit_softcapping", None
        ):
            return None

    get_out = getattr(model, "get_output_embeddings", None)
    if not callable(get_out):
        get_out = getattr(base_model, "get_output_embeddings", None)
    lm_head = get_out() if callable(get_out) else None
    if (
        lm_head is None
        or not isinstance(lm_head, torch.nn.Linear)
        or lm_head.bias is not None
        or hasattr(lm_head, "base_layer")
        or hasattr(lm_head, "lora_A")
        or hasattr(lm_head, "modules_to_save")
    ):
        return None
    return lm_head


def forward_chunked_fp32_ce_loss(
    model: torch.nn.Module,
    *,
    labels: torch.Tensor,
    lm_head: torch.nn.Linear | None = None,
    **model_kwargs,
) -> torch.Tensor:
    """Compute exact FP32 next-token CE loss without materializing full logits.

    Hooks ``lm_head`` directly with a ``forward_pre_hook`` (after FSDP2 unshard)
    and a ``forward_hook`` (before FSDP2 reshard): the pre-hook captures the
    hidden states and feeds a zero-token slice to ``lm_head.forward`` so no
    ``[batch, seq_len, vocab_size]`` logits are allocated, while the post-hook
    computes exact chunked FP32 cross-entropy through :class:`Fp32HeadLogProbs`
    using the unsharded ``lm_head.weight`` inside the normal FSDP lifecycle.
    """
    if lm_head is None:
        lm_head = resolve_chunked_fp32_lm_head(model)
        if lm_head is None:
            raise RuntimeError(
                "Chunked FP32 LM-head loss requires a plain, bias-free nn.Linear "
                "output embedding without post-head logit softcapping."
            )

    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    captured_hidden: list[torch.Tensor] = []
    hook_fired = False

    def _capture_and_stub_hidden(_module, args, kwargs):
        if args:
            hidden = args[0]
            captured_hidden.append(hidden)
            empty_hidden = hidden.narrow(1, 0, 0) if hidden.dim() >= 3 else hidden[:0]
            return (empty_hidden, *args[1:]), kwargs
        if "input" in kwargs:
            hidden = kwargs["input"]
            captured_hidden.append(hidden)
            empty_hidden = hidden.narrow(1, 0, 0) if hidden.dim() >= 3 else hidden[:0]
            new_kwargs = dict(kwargs)
            new_kwargs["input"] = empty_hidden
            return args, new_kwargs
        return args, kwargs

    def _chunked_ce_hook(_module, _args, _output):
        nonlocal hook_fired
        hidden = captured_hidden.pop()
        if hidden.dim() != 3 or hidden.shape[:2] != labels.shape:
            raise RuntimeError(
                f"Expected 3D hidden states matching labels shape "
                f"{tuple(labels.shape)}, got {tuple(hidden.shape)}."
            )
        hook_fired = True
        if not bool(valid.any()):
            return (
                hidden.reshape(-1)[:1].float().sum() * 0.0
                + lm_head.weight.reshape(-1)[:1].float().sum() * 0.0
            )
        shift_hidden = hidden[:, :-1, :]
        lm_weight = lm_head.weight
        selected_hidden = shift_hidden[valid].to(dtype=lm_weight.dtype)
        selected_ids = shift_labels[valid].unsqueeze(-1)
        log_probs, _ = Fp32HeadLogProbs.apply(
            selected_hidden, lm_weight, selected_ids, 1.0
        )
        return -log_probs[:, 0].mean()

    forward_kwargs = dict(model_kwargs)
    forward_kwargs.pop("labels", None)
    forward_kwargs.setdefault("use_cache", False)
    forward_kwargs["return_dict"] = False

    pre_hook = lm_head.register_forward_pre_hook(
        _capture_and_stub_hidden, prepend=False, with_kwargs=True
    )
    post_hook = lm_head.register_forward_hook(_chunked_ce_hook, prepend=True)
    try:
        outputs = model(**forward_kwargs)
    finally:
        pre_hook.remove()
        post_hook.remove()

    if not hook_fired:
        raise RuntimeError(
            "Chunked FP32 LM-head hook did not run during model forward."
        )
    return outputs[0] if isinstance(outputs, (tuple, list)) else outputs.logits

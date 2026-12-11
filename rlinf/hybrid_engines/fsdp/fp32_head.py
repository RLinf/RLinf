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

"""Chunked FP32 target log-probabilities and cross-entropy for large-vocab LM heads.

Training never materializes the full ``[tokens, vocab]`` logit matrix. Each chunk
runs a GEMM of low-precision hidden states against ``lm_head.weight`` accumulated
in FP32, keeping only the target log-probability and log-normalizer before freeing
the chunk logits. Backward recomputes each chunk in place.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch

_MM_OUT_DTYPE_SUPPORT: dict[tuple[str, torch.dtype], bool] = {}
_ADDMM_OUT_DTYPE_SUPPORT: dict[tuple[str, torch.dtype], bool] = {}


def _disable_autocast(device_type: str):
    """Disable AMP autocast for ``device_type`` when supported by PyTorch."""
    is_available = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
    if callable(is_available) and not is_available(device_type):
        return nullcontext()
    return torch.amp.autocast(device_type=device_type, enabled=False)


def _probe_out_dtype_support(
    cache: dict[tuple[str, torch.dtype], bool],
    op_name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> bool:
    """Probe once on a tiny aligned tensor whether ``out_dtype=fp32`` works."""
    if device.type == "cpu" or dtype not in (torch.bfloat16, torch.float16):
        return False
    key = (device.type, dtype)
    cached = cache.get(key)
    if cached is not None:
        return cached
    try:
        a = torch.zeros((16, 16), device=device, dtype=dtype)
        b = torch.zeros((16, 16), device=device, dtype=dtype)
        if op_name == "mm":
            torch.mm(a, b, out_dtype=torch.float32)
        else:
            acc = torch.zeros((16, 16), device=device, dtype=torch.float32)
            torch.addmm(acc, a, b, out_dtype=torch.float32, out=acc)
        supported = True
    except torch.OutOfMemoryError:
        raise
    except (TypeError, RuntimeError):
        supported = False
    cache[key] = supported
    return supported


def _fp32_mm_linear(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    vocab_tiles: int,
) -> torch.Tensor:
    """Compute ``hidden @ weight.t()`` accumulated in FP32 with bounded fallback VRAM."""
    with _disable_autocast(hidden.device.type):
        if hidden.dtype == weight.dtype and _probe_out_dtype_support(
            _MM_OUT_DTYPE_SUPPORT, "mm", hidden.device, hidden.dtype
        ):
            try:
                return torch.mm(hidden, weight.t(), out_dtype=torch.float32)
            except torch.OutOfMemoryError:
                raise
            except RuntimeError:
                # Shape/alignment-specific fallback for this chunk without poisoning cache.
                pass

        hidden_f32 = hidden.float()
        if weight.dtype == torch.float32 or weight.shape[0] == 0 or vocab_tiles <= 1:
            return torch.mm(hidden_f32, weight.float().t())

        out = hidden.new_empty(
            (hidden.shape[0], weight.shape[0]),
            dtype=torch.float32,
        )
        col = 0
        for w_tile in weight.chunk(vocab_tiles, dim=0):
            next_col = col + w_tile.shape[0]
            out[:, col:next_col] = torch.mm(hidden_f32, w_tile.float().t())
            col = next_col
        return out


def _fp32_addmm(total: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> None:
    """Accumulate ``left @ right`` into FP32 buffer ``total``."""
    with _disable_autocast(left.device.type):
        if left.dtype == right.dtype and _probe_out_dtype_support(
            _ADDMM_OUT_DTYPE_SUPPORT, "addmm", left.device, left.dtype
        ):
            try:
                torch.addmm(total, left, right, out_dtype=torch.float32, out=total)
                return
            except torch.OutOfMemoryError:
                raise
            except RuntimeError:
                # Shape/alignment-specific fallback for this chunk without poisoning cache.
                pass
        total.addmm_(left.float(), right.float())


class Fp32HeadLogProbs(torch.autograd.Function):
    """Exact chunked FP32 target log-probabilities of a bias-free LM head."""

    # 1024 rows keeps chunk logits around ~0.95 GiB at Qwen3.8's 248K vocabulary.
    CHUNK_ROWS = 1024
    # Convert FP32 weight gradients in 4 tiles to bound peak conversion VRAM.
    _WEIGHT_GRAD_TILES = 4

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.dim() != 2 or weight.dim() != 2 or target_ids.dim() != 1:
            raise ValueError(
                "Expected hidden_states [N, H], weight [V, H], and target_ids [N]; "
                f"got {tuple(hidden_states.shape)}, {tuple(weight.shape)}, "
                f"{tuple(target_ids.shape)}."
            )
        if (
            hidden_states.shape[0] != target_ids.shape[0]
            or hidden_states.shape[1] != weight.shape[1]
        ):
            raise ValueError(
                "Mismatched dimensions between hidden_states "
                f"{tuple(hidden_states.shape)}, weight {tuple(weight.shape)}, "
                f"and target_ids {tuple(target_ids.shape)}."
            )
        if hidden_states.dtype != weight.dtype:
            raise ValueError(
                "hidden_states and weight must share the same dtype; "
                f"got {hidden_states.dtype} and {weight.dtype}."
            )
        if target_ids.dtype != torch.long:
            raise ValueError(
                f"target_ids must have dtype torch.long; got {target_ids.dtype}."
            )

        hidden_states = hidden_states.contiguous()
        target_ids = target_ids.contiguous()
        count = hidden_states.shape[0]
        log_probs = hidden_states.new_empty(count, dtype=torch.float32)
        log_normalizers = hidden_states.new_empty(count, dtype=torch.float32)

        for rows in Fp32HeadLogProbs.chunks(count):
            logits = _fp32_mm_linear(
                hidden_states[rows],
                weight,
                vocab_tiles=Fp32HeadLogProbs._WEIGHT_GRAD_TILES,
            )
            lse = logits.logsumexp(dim=-1)
            log_normalizers[rows] = lse
            log_probs[rows] = logits.gather(1, target_ids[rows, None]).squeeze(1) - lse
            del logits

        ctx.save_for_backward(hidden_states, weight, target_ids, log_normalizers)
        ctx.set_materialize_grads(False)
        return log_probs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_log_probs: torch.Tensor | None):
        if grad_log_probs is None:
            return None, None, None
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not need_h and not need_w:
            return None, None, None

        hidden_states, weight, target_ids, log_normalizers = ctx.saved_tensors
        if hidden_states.shape[0] == 0:
            return (
                torch.empty_like(hidden_states) if need_h else None,
                torch.zeros_like(weight) if need_w else None,
                None,
            )

        grad_hidden_states = torch.empty_like(hidden_states) if need_h else None
        weight_tiles: list[torch.Tensor] | None = None
        grad_weight: torch.Tensor | None = None
        if need_w:
            if weight.dtype != torch.float32 and weight.shape[0] > 0:
                weight_tiles = [
                    torch.zeros_like(tile, dtype=torch.float32)
                    for tile in weight.chunk(Fp32HeadLogProbs._WEIGHT_GRAD_TILES, dim=0)
                ]
            else:
                grad_weight = torch.zeros_like(weight)

        grad_log_probs_f32 = grad_log_probs.float()
        tile_sizes = (
            [tile.shape[0] for tile in weight_tiles]
            if weight_tiles is not None
            else None
        )
        # Keep float16 backward GEMMs in FP32 over vocab tiles: casting probs/N
        # to float16 underflows non-target entries to 0 at large vocab sizes and
        # overflows GradScaler-scaled targets (> 65504) to -inf/NaN.
        keep_fp32_backward = weight.dtype == torch.float16
        w_chunks = (
            list(weight.chunk(Fp32HeadLogProbs._WEIGHT_GRAD_TILES, dim=0))
            if keep_fp32_backward and weight.shape[0] > 0
            else None
        )
        fp16_tile_sizes = (
            [chunk.shape[0] for chunk in w_chunks] if w_chunks is not None else None
        )

        for rows in Fp32HeadLogProbs.chunks(hidden_states.shape[0]):
            probs = _fp32_mm_linear(
                hidden_states[rows],
                weight,
                vocab_tiles=Fp32HeadLogProbs._WEIGHT_GRAD_TILES,
            )
            probs.sub_(log_normalizers[rows, None]).exp_()
            probs.mul_(-grad_log_probs_f32[rows, None])
            probs.scatter_add_(
                1,
                target_ids[rows, None],
                grad_log_probs_f32[rows, None],
            )

            if keep_fp32_backward:
                with _disable_autocast(weight.device.type):
                    h_rows_f32 = hidden_states[rows].float() if need_w else None
                    gh_acc = (
                        torch.zeros(
                            (probs.shape[0], weight.shape[1]),
                            device=weight.device,
                            dtype=torch.float32,
                        )
                        if need_h
                        else None
                    )
                    if w_chunks is not None and fp16_tile_sizes is not None:
                        for idx, (w_tile, p_tile) in enumerate(
                            zip(
                                w_chunks,
                                probs.split(fp16_tile_sizes, dim=1),
                                strict=True,
                            )
                        ):
                            if gh_acc is not None:
                                gh_acc.addmm_(p_tile, w_tile.float())
                            if weight_tiles is not None and h_rows_f32 is not None:
                                weight_tiles[idx].addmm_(p_tile.t(), h_rows_f32)
                    if grad_hidden_states is not None and gh_acc is not None:
                        grad_hidden_states[rows] = gh_acc.to(dtype=weight.dtype)
                del probs
                continue

            grad_logits = probs.to(weight.dtype)
            del probs

            if need_h:
                with _disable_autocast(weight.device.type):
                    grad_hidden_states[rows] = grad_logits @ weight
            if need_w:
                if weight_tiles is not None and tile_sizes is not None:
                    for tile, gl_tile in zip(
                        weight_tiles,
                        grad_logits.split(tile_sizes, dim=1),
                        strict=True,
                    ):
                        _fp32_addmm(tile, gl_tile.t(), hidden_states[rows])
                else:
                    _fp32_addmm(grad_weight, grad_logits.t(), hidden_states[rows])
            del grad_logits

        if weight_tiles is not None:
            for i in range(len(weight_tiles)):
                weight_tiles[i] = weight_tiles[i].to(dtype=weight.dtype)
            grad_weight = torch.cat(weight_tiles, dim=0)

        return grad_hidden_states, grad_weight, None

    @staticmethod
    def chunks(count: int):
        for start in range(0, count, Fp32HeadLogProbs.CHUNK_ROWS):
            yield slice(start, min(start + Fp32HeadLogProbs.CHUNK_ROWS, count))


def resolve_chunked_fp32_lm_head(model: torch.nn.Module) -> torch.nn.Linear | None:
    """Return ``lm_head`` if ``model`` can safely run chunked FP32 LM-head CE.

    Requires a plain, bias-free floating-point ``nn.Linear`` output embedding
    without PEFT/LoRA adapters on ``lm_head``, post-head logit softcapping or
    scaling, or MoE router auxiliary loss enabled.
    """
    get_base = getattr(model, "get_base_model", None)
    base_model = get_base() if callable(get_base) else model

    for candidate in (model, base_model):
        cfg = getattr(candidate, "config", None)
        if cfg is None:
            continue
        text_cfg = getattr(cfg, "text_config", cfg)
        for sub_cfg in (cfg, text_cfg):
            if getattr(sub_cfg, "final_logit_softcapping", None):
                return None
            if getattr(sub_cfg, "output_router_logits", False):
                return None
            for scale_attr in ("logit_scale", "logits_scaling"):
                logit_scale = getattr(sub_cfg, scale_attr, None)
                if logit_scale is not None and logit_scale != 1.0:
                    return None

    get_out = getattr(model, "get_output_embeddings", None)
    if not callable(get_out):
        get_out = getattr(base_model, "get_output_embeddings", None)
    lm_head = get_out() if callable(get_out) else None
    weight = getattr(lm_head, "weight", None)
    bias = getattr(lm_head, "bias", None)
    if (
        lm_head is None
        or not isinstance(lm_head, torch.nn.Linear)
        or type(lm_head).forward is not torch.nn.Linear.forward
        or "forward" in lm_head.__dict__
        or bias is not None
        or weight is None
        or not weight.is_floating_point()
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
    if model_kwargs.get("output_router_logits"):
        raise RuntimeError(
            "Chunked FP32 LM-head loss does not support output_router_logits=True "
            "because MoE router aux_loss would be omitted when labels are stripped."
        )
    if lm_head is None:
        lm_head = resolve_chunked_fp32_lm_head(model)
        if lm_head is None:
            raise RuntimeError(
                "Chunked FP32 LM-head loss requires a plain, bias-free nn.Linear "
                "output embedding without post-head logit softcapping or MoE aux loss."
            )

    if labels.dim() != 2:
        raise ValueError(
            f"Expected 2D labels [batch, seq_len], got shape {tuple(labels.shape)}."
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
        if hook_fired:
            raise RuntimeError(
                "Chunked FP32 LM-head hook ran more than once during a single "
                "model forward (e.g., shared auxiliary/MTP head)."
            )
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
        selected_ids = shift_labels[valid]
        log_probs = Fp32HeadLogProbs.apply(selected_hidden, lm_weight, selected_ids)
        return -log_probs.mean()

    forward_kwargs = dict(model_kwargs)
    forward_kwargs.pop("labels", None)
    forward_kwargs.setdefault("use_cache", False)
    forward_kwargs["return_dict"] = True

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
    return outputs.logits

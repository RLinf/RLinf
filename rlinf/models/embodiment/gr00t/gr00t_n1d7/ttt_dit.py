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

# Native block operations adapted from NVIDIA Isaac-GR00T (Apache-2.0).
"""Functional recurrence at the native GR00T attention/FFN boundary."""

import torch
import torch.nn.functional as F
from gr00t.model.modules.dit import AlternateVLDiT, BasicTransformerBlock, _sdpa_context
from omegaconf import DictConfig, OmegaConf
from torch import nn

from .ttt import FastWeightTTT, TTTConfig, TTTMemory


class TTTTransformerBlock(BasicTransformerBlock):
    """Native spatial block with an explicit, caller-owned fast state."""

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        temb=None,
        *,
        incoming=None,
        position=None,
        anchor_valid=None,
        reset_mask=None,
        active_tokens=None,
    ):
        if anchor_valid is None:
            raise ValueError(
                "Native TTT requires an explicit memory protocol; "
                "use predict_with_memory/ttt_predict_actions"
            )
        # Keep the pinned native block's order, mask selection and squeeze behavior.
        normed = (
            self.norm1(hidden_states, temb)
            if self.norm_type == "ada_norm"
            else self.norm1(hidden_states)
        )
        if self.pos_embed is not None:
            normed = self.pos_embed(normed)
        with _sdpa_context():
            attention = self.attn1(
                normed,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=(
                    encoder_attention_mask
                    if encoder_hidden_states is not None
                    else attention_mask
                ),
            )
        if self.final_dropout:
            attention = self.final_dropout(attention)
        hidden_states = attention + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        b, t = anchor_valid.shape
        residual, candidate, update = self.ttt(
            hidden_states.reshape(b, t, *hidden_states.shape[1:]),
            incoming,
            position,
            anchor_valid,
            reset_mask,
            active_tokens=active_tokens,
        )
        hidden_states = hidden_states + residual.flatten(0, 1).to(hidden_states.dtype)
        hidden_states = self.ff(self.norm3(hidden_states)) + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states, candidate, update


class TTTDiT(AlternateVLDiT):
    """Native mask routing with explicit state arguments through each block."""

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep=None,
        encoder_attention_mask=None,
        return_all_hidden_states=False,
        image_mask=None,
        backbone_attention_mask=None,
        *,
        memory=None,
        anchor_valid=None,
        reset_mask=None,
        active_tokens=None,
    ):
        if anchor_valid is None:
            raise ValueError(
                "Installed TTT/registers require an explicit memory protocol; "
                "use predict_with_memory/ttt_predict_actions"
            )
        if not self._native_ttt_enabled:
            result = super().forward(
                hidden_states,
                encoder_hidden_states,
                timestep,
                encoder_attention_mask,
                return_all_hidden_states,
                image_mask,
                backbone_attention_mask,
            )
            return result, None, hidden_states.new_zeros((), dtype=torch.float32)
        if return_all_hidden_states:
            raise ValueError(
                "Recurrent DiT returns explicit memory, not hidden snapshots"
            )
        if image_mask is None or backbone_attention_mask is None:
            raise ValueError("Native alternating DiT requires image and backbone masks")
        b = anchor_valid.shape[0]
        _validate_memory(memory, b, len(self.transformer_blocks))
        position = (
            torch.zeros(b, device=hidden_states.device, dtype=torch.long)
            if memory is None
            else memory.position
        )
        if reset_mask is not None:
            position = torch.where(reset_mask, 0, position)
        temb = self.timestep_encoder(timestep)
        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()
        image_attention_mask = image_mask & backbone_attention_mask
        non_image_attention_mask = (~image_mask) & backbone_attention_mask
        states, updates = [], []
        token_mask = None
        if active_tokens is not None:
            token_mask = (
                torch.arange(hidden_states.shape[1], device=hidden_states.device)
                < active_tokens
            ).expand(hidden_states.shape[0], -1)
        for index, block in enumerate(self.transformer_blocks):
            cross = index % 2 == 0
            selected_mask = (
                non_image_attention_mask
                if index % (2 * self.attend_text_every_n_blocks) == 0
                else image_attention_mask
            )
            hidden_states, candidate, update = block(
                hidden_states,
                attention_mask=token_mask if not cross else None,
                encoder_hidden_states=encoder_hidden_states if cross else None,
                encoder_attention_mask=selected_mask if cross else None,
                temb=temb,
                incoming=None if memory is None else memory.layers[index],
                position=position,
                anchor_valid=anchor_valid,
                reset_mask=reset_mask,
                active_tokens=active_tokens,
            )
            states.append(candidate)
            updates.append(update)
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        hidden_states = (
            self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        )
        candidate = TTTMemory(tuple(states), position + anchor_valid.long().sum(1))
        return self.proj_out_2(hidden_states), candidate, torch.stack(updates).mean()


def install_ttt(model, cfg) -> None:
    """Install only new modules after strict base loading, before FSDP/checkpointing."""
    with torch.random.fork_rng(devices=[]):
        _install_ttt(model, cfg)


def _install_ttt(model, cfg):
    if getattr(model, "_native_ttt_installed", False):
        raise ValueError("Native TTT is already configured")
    config = (
        OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else cfg
    )
    model._batch_sequence_forward = bool(config.get("batch_sequence_forward", False))
    enabled = bool(config["rl_head_config"]["use_ttt"])
    options = dict(config["rl_head_config"]["ttt"])
    registers = int(options.pop("num_register_tokens"))
    if registers < 0:
        raise ValueError("Register count must be nonnegative")
    model._native_ttt_enabled = enabled
    model._native_ttt_installed = enabled or registers > 0
    if not model._native_ttt_installed:
        return
    head = model.action_head
    mask_dims = config.get("mask_padded_action_dims", False)
    valid_dim = config.get("valid_action_dim")
    if type(mask_dims) is not bool:
        raise ValueError("mask_padded_action_dims must be a boolean")
    if mask_dims and (
        type(valid_dim) is not int or not 1 <= valid_dim <= head.action_dim
    ):
        raise ValueError("valid_action_dim must be an integer in [1, action_dim]")
    head._mask_padded_action_dims = mask_dims
    head._valid_action_dim = valid_dim
    dit = head.model
    if not isinstance(dit, AlternateVLDiT) or not dit.config.interleave_self_attention:
        raise ValueError("Native TTT requires the pinned alternating GR00T DiT")
    memory_source = config.get("training_memory_source", "predicted_final")
    if memory_source not in {"predicted_final", "supervised_noisy"}:
        raise ValueError(f"Unsupported memory source: {memory_source}")
    model._training_memory_source = memory_source
    padding_aware = config.get("padding_aware_ttt", False)
    horizon = config.get("memory_action_horizon", head.action_horizon)
    if type(padding_aware) is not bool or (
        padding_aware
        and (
            not enabled
            or type(horizon) is not int
            or not 1 <= horizon <= head.action_horizon
        )
    ):
        raise ValueError(
            "Padding-aware TTT requires TTT and a valid memory_action_horizon"
        )
    model._padding_aware_ttt = padding_aware
    model._memory_action_horizon = horizon
    width = dit.inner_dim
    if enabled:
        options.setdefault("hidden_size", width)
        options.setdefault("tokens_per_anchor", 1 + head.action_horizon + registers)
        ttt_config = TTTConfig(**options)
        if ttt_config.hidden_size != width or ttt_config.tokens_per_anchor != (
            1 + head.action_horizon + registers
        ):
            raise ValueError(
                "TTT dimensions must match native state/action/register tokens"
            )
    # Specialize only these loaded instances; native parameters keep their names.
    dit.__class__ = TTTDiT
    dit._native_ttt_enabled = enabled
    if enabled:
        for block in dit.transformer_blocks:
            if type(block) is not BasicTransformerBlock:
                raise ValueError("Install native TTT before activation/FSDP wrapping")
            block.__class__ = TTTTransformerBlock
            block.ttt = FastWeightTTT(ttt_config)
            block.ttt._fsdp_wrap_name = "robottt_fast_weights"
    if registers:
        head.ttt_registers = nn.Parameter(torch.randn(1, registers, width) * 0.02)
    head._native_ttt_register_count = registers
    head.num_inference_timesteps = int(
        config.get("denoising_steps", head.num_inference_timesteps)
    )
    if head.num_inference_timesteps < 1:
        raise ValueError("Denoising steps must be positive")


def _validate_memory(memory, batch_size, layers=None):
    if memory is None:
        return
    if memory.position.shape != (batch_size,) or memory.position.dtype != torch.long:
        raise ValueError("TTTMemory position must match the environment batch")
    if (memory.position < 0).any():
        raise ValueError("TTTMemory positions must be nonnegative")
    if layers is not None and len(memory.layers) != layers:
        raise ValueError("TTTMemory layer count must match the native DiT")
    if any(value.dtype != torch.float32 for state in memory.layers for value in state):
        raise TypeError(
            "Fast memory must enter the model in FP32; disable FSDP input casting"
        )
    if any(value.shape[0] != batch_size for state in memory.layers for value in state):
        raise ValueError("Every fast-state tensor must match the environment batch")


def _finite_memory(memory):
    if memory is None or not memory.layers:
        return
    # Reduce on the device before reading one scalar, including every layer.
    finite = torch.stack(
        [torch.isfinite(value).all() for state in memory.layers for value in state]
    ).all()
    if not finite:
        raise FloatingPointError("Non-finite recurrent fast state")


def _encode(model, data, *, training):
    backbone_inputs, action_inputs = model.prepare_input(data)
    head = model.action_head
    head.set_frozen_modules_to_eval_mode()
    output = head.process_backbone_output(model.backbone(backbone_inputs))
    state = action_inputs.state
    if state.shape[1] != head.config.state_history_length:
        raise ValueError("State history does not match the native head")
    state_features = head.state_encoder(
        state.view(state.shape[0], 1, -1), action_inputs.embodiment_id
    )
    if training and head.training and head.state_dropout_prob > 0:
        dropped = (
            torch.rand(state_features.shape[0], device=state_features.device)
            < head.state_dropout_prob
        )
        dropped = dropped[:, None, None].to(state_features.dtype)
        state_features = state_features * (1 - dropped)
    features = {
        key: output[key]
        for key in ("backbone_features", "backbone_attention_mask", "image_mask")
    }
    return features, state_features, action_inputs


def _velocity(
    head,
    actions,
    buckets,
    embodiment,
    features,
    state,
    memory,
    valid,
    reset=None,
    *,
    active_tokens=None,
):
    if head._mask_padded_action_dims:
        valid_dims = (
            torch.arange(actions.shape[-1], device=actions.device)
            < head._valid_action_dim
        )
        actions = actions.masked_fill(~valid_dims, 0)
    encoded = head.action_encoder(actions, buckets, embodiment)
    if head.config.add_pos_embed:
        slots = torch.arange(encoded.shape[1], dtype=torch.long, device=encoded.device)
        encoded = encoded + head.position_embedding(slots).unsqueeze(0)
    tokens = [state, encoded]
    if head._native_ttt_register_count:
        tokens.insert(0, head.ttt_registers.expand(actions.shape[0], -1, -1))
    output, candidate, update = head.model(
        hidden_states=torch.cat(tokens, dim=1),
        encoder_hidden_states=features["backbone_features"],
        timestep=buckets,
        image_mask=features["image_mask"],
        backbone_attention_mask=features["backbone_attention_mask"],
        memory=memory,
        anchor_valid=valid,
        reset_mask=reset,
        active_tokens=active_tokens,
    )
    prediction = head.action_decoder(output, embodiment)[:, -head.action_horizon :]
    return prediction, candidate, update


def _sample_actions(
    head,
    noise,
    embodiment,
    features,
    state,
    memory,
    valid,
    reset=None,
    *,
    active_tokens=None,
):
    # Preserve native Euler dtype/arithmetic; only fast-weight algebra is FP32.
    actions = noise
    dt = 1.0 / head.num_inference_timesteps
    for index in range(head.num_inference_timesteps):
        bucket = int(
            index / float(head.num_inference_timesteps) * head.num_timestep_buckets
        )
        buckets = torch.full((actions.shape[0],), bucket, device=actions.device)
        velocity, _, _ = _velocity(
            head,
            actions,
            buckets,
            embodiment,
            features,
            state,
            memory,
            valid,
            reset,
            active_tokens=active_tokens,
        )
        actions = actions + dt * velocity
    return actions


def _write(
    head,
    actions,
    embodiment,
    features,
    state,
    memory,
    valid,
    reset=None,
    *,
    active_tokens=None,
):
    buckets = torch.full(
        (actions.shape[0],),
        head.num_timestep_buckets - 1,
        device=actions.device,
        dtype=torch.long,
    )
    _, candidate, update = _velocity(
        head,
        actions,
        buckets,
        embodiment,
        features,
        state,
        memory,
        valid,
        reset,
        active_tokens=active_tokens,
    )
    return candidate, update


def ttt_sequence_forward(model, data, memory=None) -> dict:
    """Train with differentiable supervised-noisy or predicted-final memory."""
    from rlinf.models.embodiment.base_policy import ForwardType

    if not model._native_ttt_installed:
        result = native_sequence_forward(model, ForwardType.SFT, data)
        return {
            **result,
            "memory": None,
            "ttt_update_rms": result["loss"].new_zeros(()),
        }
    valid = data["anchor_valid"]
    b, t = valid.shape
    _validate_memory(memory, b)
    _finite_memory(memory)
    enabled = model._native_ttt_enabled
    memory_source = model._training_memory_source
    seeds = data.get("policy_noise_seed")
    if (
        enabled
        and memory_source == "predicted_final"
        and (seeds is None or seeds.shape != (b, t))
    ):
        raise ValueError("Expected policy_noise_seed with shape [B,T]")
    head = model.action_head
    features, state, action_inputs = _encode(model, data, training=True)
    actions = action_inputs.action
    active_tokens = None
    if model._padding_aware_ttt and memory_source == "supervised_noisy":
        action_valid = action_inputs.action_mask.bool().any(dim=-1)
        expected = (
            torch.arange(actions.shape[1], device=actions.device)
            < model._memory_action_horizon
        )
        if not torch.equal(
            action_valid[valid.flatten()],
            expected.expand_as(action_valid)[valid.flatten()],
        ):
            raise ValueError(
                "action_mask must match the configured memory_action_horizon prefix"
            )
        active_tokens = (
            head._native_ttt_register_count + 1 + model._memory_action_horizon
        )
    # Exactly native sampling order and dtypes, including its CPU Beta sampler.
    noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
    time = head.sample_time(
        actions.shape[0], device=actions.device, dtype=actions.dtype
    )
    time = time[:, None, None]
    trajectory = (1 - time) * noise + time * actions
    target = actions - noise
    buckets = (time[:, 0, 0] * head.num_timestep_buckets).long()
    if not enabled:
        prediction, _, update = _velocity(
            head,
            trajectory,
            buckets,
            action_inputs.embodiment_id,
            features,
            state,
            None,
            valid,
        )
        errors = (
            F.mse_loss(prediction, target, reduction="none") * action_inputs.action_mask
        )
        loss = sequence_loss(
            errors,
            action_inputs.action_mask,
            valid,
            data["supervision"],
            data["denominator"],
        )
        return {"loss": loss, "memory": None, "ttt_update_rms": update}

    def anchor(value, index):
        return value.reshape(b, t, *value.shape[1:])[:, index]

    losses, updates = [], []
    reset = data.get("reset_mask")
    if memory_source == "supervised_noisy" and model._batch_sequence_forward:
        # TTT scans time within each layer; spatial operations use the B*T batch.
        prediction, candidate, update = _velocity(
            head,
            trajectory,
            buckets,
            action_inputs.embodiment_id,
            features,
            state,
            memory,
            valid,
            reset,
            active_tokens=active_tokens,
        )
        errors = (
            F.mse_loss(prediction, target, reduction="none") * action_inputs.action_mask
        )
        for index in range(t):
            losses.append(
                sequence_loss(
                    anchor(errors, index),
                    anchor(action_inputs.action_mask, index),
                    valid[:, index : index + 1],
                    data["supervision"][:, index : index + 1],
                    data["denominator"],
                )
            )
        _finite_memory(candidate)
        return {
            "loss": torch.stack(losses).sum(),
            "memory": candidate,
            "ttt_update_rms": update,
        }
    for index in range(t):
        current_features = {
            key: anchor(value, index) for key, value in features.items()
        }
        current_state = anchor(state, index)
        embodiment = anchor(action_inputs.embodiment_id, index)
        current_valid = valid[:, index : index + 1]
        current_reset = reset if index == 0 else None
        prediction, candidate, update = _velocity(
            head,
            anchor(trajectory, index),
            anchor(buckets, index),
            embodiment,
            current_features,
            current_state,
            memory,
            current_valid,
            current_reset,
            active_tokens=active_tokens,
        )
        mask = anchor(action_inputs.action_mask, index)
        errors = F.mse_loss(prediction, anchor(target, index), reduction="none") * mask
        losses.append(
            sequence_loss(
                errors,
                mask,
                current_valid,
                data["supervision"][:, index : index + 1],
                data["denominator"],
            )
        )
        if memory_source == "supervised_noisy":
            # Preserve cross-anchor gradients; the worker detaches at TBPTT boundaries.
            memory = candidate
        else:
            policy_noise = torch.stack(
                [
                    torch.randn(
                        actions.shape[1:],
                        device=actions.device,
                        dtype=features["backbone_features"].dtype,
                        generator=torch.Generator(device=actions.device).manual_seed(
                            int(seed)
                        ),
                    )
                    for seed in seeds[:, index]
                ]
            )
            with torch.no_grad():
                predicted = _sample_actions(
                    head,
                    policy_noise,
                    embodiment,
                    current_features,
                    current_state,
                    memory,
                    current_valid,
                    current_reset,
                )
            memory, update = _write(
                head,
                predicted.detach(),
                embodiment,
                current_features,
                current_state,
                memory,
                current_valid,
                current_reset,
            )
        updates.append(update)
    _finite_memory(memory)
    return {
        "loss": torch.stack(losses).sum(),
        "memory": memory,
        "ttt_update_rms": torch.stack(updates).mean(),
    }


@torch.no_grad()
def ttt_predict_actions(model, data, memory=None, **kwargs) -> dict:
    """Generate a model-space action chunk and return a single detached candidate."""
    noise = kwargs.pop("policy_noise", None)
    legacy_noise = kwargs.pop("noise", None)
    if noise is not None and legacy_noise is not None:
        raise ValueError("Supply policy_noise only once")
    if noise is None:
        noise = legacy_noise
    reset = kwargs.pop("reset_mask", None)
    mode = kwargs.pop("memory_mode", "carry")
    if kwargs:
        raise TypeError(
            f"Unsupported native recurrent inference options: {sorted(kwargs)}"
        )
    if mode not in {"carry", "reset"}:
        raise ValueError("memory_mode must be carry or reset")
    if not model._native_ttt_installed:
        raise ValueError(
            "Use the original native predictor when TTT/registers are disabled"
        )
    features, state, action_inputs = _encode(model, data, training=False)
    head = model.action_head
    b = state.shape[0]
    device = state.device
    _validate_memory(memory, b)
    _finite_memory(memory)
    if mode == "reset":
        reset = torch.ones(b, device=device, dtype=torch.bool)
    elif reset is not None:
        reset = reset.to(device=device, dtype=torch.bool)
        if reset.shape != (b,):
            raise ValueError("reset_mask must have one entry per environment")
    if noise is None:
        noise = torch.randn(
            (b, head.action_horizon, head.action_dim),
            device=device,
            dtype=features["backbone_features"].dtype,
        )
    if noise.shape != (b, head.action_horizon, head.action_dim):
        raise ValueError(
            "Policy noise must match the full native action horizon and width"
        )
    if noise.device != device or noise.dtype != features["backbone_features"].dtype:
        raise ValueError("Policy noise must match the native feature device and dtype")
    if not torch.isfinite(noise).all():
        raise FloatingPointError("Non-finite policy noise")
    valid = torch.ones(b, 1, device=device, dtype=torch.bool)
    active_tokens = None
    if model._padding_aware_ttt and model._training_memory_source == "supervised_noisy":
        active_tokens = (
            head._native_ttt_register_count + 1 + model._memory_action_horizon
        )
    actions = _sample_actions(
        head,
        noise,
        action_inputs.embodiment_id,
        features,
        state,
        memory,
        valid,
        reset,
        active_tokens=active_tokens,
    )
    if model._native_ttt_enabled:
        candidate, update = _write(
            head,
            actions,
            action_inputs.embodiment_id,
            features,
            state,
            memory,
            valid,
            reset,
            active_tokens=active_tokens,
        )
    else:
        candidate, update = None, actions.new_zeros((), dtype=torch.float32)
    if not torch.isfinite(actions).all():
        raise FloatingPointError("Non-finite predicted model-space actions")
    _finite_memory(candidate)
    return {
        "actions": actions,
        "memory": None if candidate is None else candidate.detach(),
        "ttt_update_rms": update,
    }


def sequence_loss(
    action_loss: torch.Tensor,
    action_mask: torch.Tensor,
    anchor_valid: torch.Tensor,
    supervision: torch.Tensor,
    denominator: torch.Tensor,
) -> torch.Tensor:
    """Reduce native masked action errors with equal full-sequence weight.

    Each segment retains the full sequence denominator so that segment
    gradients add to the unsplit sequence gradient.
    """
    if action_loss.shape != action_mask.shape or action_loss.ndim != 3:
        raise ValueError("Action loss and mask must have matching [B*T,H,A] shapes")
    if anchor_valid.shape != supervision.shape or anchor_valid.ndim != 2:
        raise ValueError("Anchor masks must have matching [B,T] shapes")
    b, t = anchor_valid.shape
    if action_loss.shape[0] != b * t or denominator.shape != (b,):
        raise ValueError("Action batch and denominators must match anchor masks")
    if not torch.all(denominator > 0):
        raise ValueError("Every sequence must have a positive supervision denominator")
    selected = anchor_valid & supervision
    counts = action_mask.float().sum(dim=(1, 2)).reshape(b, t)
    if torch.any(selected & (counts <= 0)):
        raise ValueError("Supervised anchors must contain valid actions")
    per_anchor = action_loss.float().sum(dim=(1, 2)).reshape(b, t) / counts.clamp_min(1)
    masked = torch.where(selected, per_anchor, torch.zeros_like(per_anchor))
    return (masked.sum(1) / denominator.float()).mean()


def native_sequence_forward(model, forward_type, data: dict, memory=None) -> dict:
    """Route only SFT through the native training head, without RL replay."""
    from rlinf.models.embodiment.base_policy import ForwardType

    if forward_type != ForwardType.SFT:
        raise ValueError("This adapter accepts only ForwardType.SFT")
    if model._native_ttt_installed:
        return ttt_sequence_forward(model, data, memory)
    if memory is not None:
        raise ValueError("The native baseline does not accept recurrent memory")
    backbone_inputs, action_inputs = model.prepare_input(data)
    output = model.action_head(model.backbone(backbone_inputs), action_inputs)
    loss = sequence_loss(
        output["action_loss"],
        output["action_mask"],
        data["anchor_valid"],
        data["supervision"],
        data["denominator"],
    )
    return {"loss": loss}


def sequence_no_split_modules(
    gradient_checkpointing: bool, use_ttt: bool = False
) -> list[str]:
    """Select FSDP boundaries for the native sequence policy."""
    return [
        "Qwen3VLTextDecoderLayer",
        "Qwen3VLVisionBlock",
        # FSDP must enclose activation checkpointing to retain canonical Adam names.
        (
            "CheckpointWrapper"
            if gradient_checkpointing
            else "TTTTransformerBlock"
            if use_ttt
            else "BasicTransformerBlock"
        ),
    ]


def build_sequence_model(
    cfg: DictConfig, torch_dtype: torch.dtype = torch.float32
) -> nn.Module:
    """Load native GR00T weights strictly; keep original parameter names."""
    import json
    import subprocess
    from pathlib import Path

    import gr00t
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from safetensors.torch import load_file

    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
        redirect_qwen3_backbone_to_local,
    )

    if torch_dtype != torch.float32:
        raise ValueError("Native sequence SFT requires FP32 master parameters")
    dependency = Path(gr00t.__file__).resolve().parent.parent
    if dependency != Path(cfg.dependency_path).resolve():
        raise ValueError(
            f"Expected GR00T dependency at {cfg.dependency_path}, loaded {dependency}"
        )
    commit = subprocess.check_output(
        ["git", "-C", str(dependency), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != cfg.dependency_commit:
        raise ValueError(f"Expected GR00T commit {cfg.dependency_commit}, got {commit}")
    subprocess.run(
        ["git", "-C", str(dependency), "diff", "--quiet", "HEAD"], check=True
    )

    split_modules = sequence_no_split_modules(
        cfg.gradient_checkpointing, cfg.rl_head_config.use_ttt
    )

    class NativeSequencePolicy(Gr00tN1d7):
        _no_split_modules = split_modules
        _native_ttt_installed = False

        def forward(
            self, forward_type=ForwardType.SFT, data=None, memory=None, **kwargs
        ):
            return native_sequence_forward(self, forward_type, data, memory)

        def predict_with_memory(self, data, memory=None, **kwargs):
            return ttt_predict_actions(self, data, memory, **kwargs)

    root = Path(cfg.model_path)
    config = Gr00tN1d7Config.from_pretrained(root, local_files_only=True)
    if config.action_horizon != 40 or config.max_action_dim != 132:
        raise ValueError("Expected native H40, 132-dimensional padded action head")
    config.load_bf16 = False
    config.backbone_trainable_params_fp32 = True
    config.no_split_modules = split_modules
    config._no_split_modules = split_modules
    # Eager construction leaves the native Beta sampler on real CPU tensors.
    with redirect_qwen3_backbone_to_local(config.model_name, cfg.backbone_model_path):
        model = NativeSequencePolicy(
            config, transformers_loading_kwargs={"local_files_only": True}
        )
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weights = {}
    for name in sorted(set(index["weight_map"].values())):
        shard = load_file(str(root / name), device="cpu")
        if weights.keys() & shard.keys():
            raise ValueError("Duplicate tensor names in base checkpoint shards")
        weights.update(shard)
    model.load_state_dict(weights, strict=True)
    del weights
    model.float()
    if cfg.rl_head_config.use_ttt or cfg.rl_head_config.ttt.num_register_tokens:
        # New CPU parameter initialization must not consume native training RNG.
        with torch.random.fork_rng(devices=[]):
            install_ttt(model, cfg)
    if cfg.rl_head_config.disable_dropout:
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    if cfg.gradient_checkpointing:
        from functools import partial

        from gr00t.model.modules.dit import BasicTransformerBlock
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            apply_activation_checkpointing,
            checkpoint_wrapper,
        )

        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        apply_activation_checkpointing(
            model.action_head,
            checkpoint_wrapper_fn=partial(
                checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
            ),
            check_fn=lambda module: isinstance(module, BasicTransformerBlock),
        )
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise TypeError("Native sequence SFT master parameters must all be FP32")
    return model

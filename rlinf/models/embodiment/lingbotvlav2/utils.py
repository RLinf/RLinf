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

"""LingBot-VLA V2 checkpoint and RL helpers.

A training rollout follows the flow ODE except at one random denoising step per
sample, where it draws from the flow-SDE transition. PPO scores only that step,
as RLinf's LingBot-VLA and OpenPI policies do.
"""

import gc
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import yaml
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn

_DEFAULT_IMAGE_SIZE = 256


def read_checkpoint_metadata(
    checkpoint_dir: str | Path,
    training_config_path: str | Path,
    action_chunk_size: int,
) -> dict[str, Any]:
    """Read checkpoint metadata, falling back to the training config if incomplete."""
    checkpoint_dir = Path(checkpoint_dir).expanduser()
    with (checkpoint_dir / "config.json").open() as f:
        metadata = json.load(f)
    if "max_action_dim" in metadata and "chunk_size" in metadata:
        return metadata

    cli_config_path = checkpoint_dir.parent.parent.parent / "lingbotvla_cli.yaml"
    if cli_config_path.is_file():
        from lingbotvla.checkpoint_metadata import read_checkpoint_config

        return read_checkpoint_config(checkpoint_dir)

    fallback_config = load_training_config(training_config_path)
    metadata = {**fallback_config["model"], **fallback_config["train"]}
    data_chunk_size = (fallback_config.get("data") or {}).get("chunk_size")
    if "chunk_size" not in metadata and data_chunk_size is not None:
        metadata["chunk_size"] = int(data_chunk_size)
    metadata.setdefault("chunk_size", action_chunk_size)
    for field in ("max_action_dim", "max_state_dim", "chunk_size"):
        if not isinstance(metadata.get(field), int) or metadata[field] <= 0:
            raise ValueError(
                f"Expected positive {field} in {training_config_path}, "
                f"got {metadata.get(field)!r}."
            )
    return metadata


def load_lingbotvlav2_model_config(
    path: str | Path,
    *,
    model_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    stats_path: str | Path | None = None,
    robot_config_path: str | Path | None = None,
    training_config_path: str | Path | None = None,
    eval_seed: int | None = None,
    zero_noise: bool = False,
) -> DictConfig:
    """Load an embodiment LingBot-VLA V2 YAML, merging its ``defaults`` parents."""
    config_path = Path(path).expanduser()
    cfg = OmegaConf.load(config_path)
    merged = OmegaConf.create()
    for parent in [d for d in cfg.pop("defaults", []) if d != "_self_"]:
        merged = OmegaConf.merge(
            merged, OmegaConf.load(config_path.parent / f"{parent}.yaml")
        )
    cfg = OmegaConf.merge(merged, cfg)
    if model_path is not None:
        cfg.model_path = str(model_path)
    if tokenizer_path is not None:
        cfg.tokenizer_path = str(tokenizer_path)
    if stats_path is not None:
        cfg.lingbotvlav2.stats_path = str(stats_path)
    if robot_config_path is not None:
        cfg.lingbotvlav2.robot_config_path = str(robot_config_path)
    if training_config_path is not None:
        cfg.lingbotvlav2.training_config_path = str(training_config_path)
    if eval_seed is not None:
        with open_dict(cfg):
            cfg.eval_seed = int(eval_seed)
    if zero_noise:
        cfg.lingbotvlav2.eval_zero_noise = True
    return cfg


def resolve_image_size(data_config: dict[str, Any]) -> int:
    """Return the configured image size or the V2 data default."""
    return int(data_config.get("img_size", _DEFAULT_IMAGE_SIZE))


def parse_vision_lr_multiplier(
    value: Any, *, field_name: str = "vision_lr_multiplier"
) -> float:
    """Validate and coerce ``vision_lr_multiplier`` to a positive finite float."""
    if value is None or isinstance(value, bool):
        raise ValueError(
            f"LingBot-VLA V2 SFT requires {field_name} > 0, got {value!r}."
        )
    try:
        multiplier = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"LingBot-VLA V2 SFT requires {field_name} > 0, got {value!r}."
        ) from exc
    if not (multiplier > 0.0 and multiplier != float("inf")):
        raise ValueError(
            f"LingBot-VLA V2 SFT requires {field_name} > 0, got {value!r}."
        )
    return multiplier


_TRAINABLE_PARTS = (
    ".qwen_expert.",
    ".state_proj.",
    ".action_in_proj.",
    ".action_out_proj.",
    ".action_time_mlp_",
    ".time_mlp_",
)
# MoE routers stay frozen: a small router change can flip the discrete expert
# choice for inputs far from the training batch.
_FROZEN_PARTS = (".mlp.gate.",)


def is_rl_trainable(name: str) -> bool:
    """Return whether RL updates the V2 policy parameter ``name``."""
    return any(part in name for part in _TRAINABLE_PARTS) and not any(
        part in name for part in _FROZEN_PARTS
    )


def load_training_config(training_config_path: str | Path) -> dict[str, Any]:
    """Load the upstream LingBot-VLA V2 training YAML and coerce float coefficients."""
    with Path(training_config_path).expanduser().open() as f:
        training_config = yaml.safe_load(f)
    training_config["train"].setdefault("align_params", {})
    for key in (
        "bias_update_speed",
        "sequence_wise_loss_coeff",
        "router_z_loss_coeff",
        "routed_scaling_factor",
    ):
        if key in training_config["train"]:
            training_config["train"][key] = float(training_config["train"][key])
    return training_config


def _validate_checkpoint_keys(
    missing: set[str],
    unexpected: set[str],
    strict: bool,
    allowed_extra_keys_fn: Callable[[], set[str]] | None,
) -> None:
    if missing:
        raise RuntimeError(
            f"Checkpoint is missing required LingBot-VLA V2 keys: {sorted(missing)}"
        )
    if not unexpected:
        return
    if strict or allowed_extra_keys_fn is None:
        raise RuntimeError(
            f"Unexpected LingBot-VLA V2 checkpoint keys: {sorted(unexpected)}"
        )

    allowed = allowed_extra_keys_fn()
    extra = unexpected - allowed
    if extra:
        raise RuntimeError(
            "Unexpected checkpoint keys outside the disabled alignment heads: "
            f"extra={sorted(extra)} allowed={sorted(allowed)}"
        )


def load_vla_checkpoint(
    model: nn.Module,
    checkpoint_dir: Path,
    strict: bool = True,
    allowed_extra_keys_fn: Callable[[], set[str]] | None = None,
) -> None:
    """Load safetensors weights, optionally allowing extra keys from a provider."""
    from safetensors.torch import load_file, load_model

    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        model_keys = set(model.state_dict().keys())
        indexed_keys = set(weight_map.keys())
        _validate_checkpoint_keys(
            model_keys - indexed_keys,
            indexed_keys - model_keys,
            strict=strict,
            allowed_extra_keys_fn=allowed_extra_keys_fn,
        )
        for shard_file in sorted(set(weight_map.values())):
            state_dict = load_file(str(checkpoint_dir / shard_file), device="cpu")
            model.load_state_dict(state_dict, strict=False)
            del state_dict
            gc.collect()
        return

    single_path = checkpoint_dir / "model.safetensors"
    if single_path.is_file():
        raw_missing, raw_unexpected = load_model(
            model,
            str(single_path),
            strict=strict,
        )
        _validate_checkpoint_keys(
            set(raw_missing),
            set(raw_unexpected),
            strict=strict,
            allowed_extra_keys_fn=allowed_extra_keys_fn,
        )
        return

    raise FileNotFoundError(f"No safetensors checkpoint in {checkpoint_dir}")


def build_moe_lr_multipliers(train_cfg: dict[str, Any]) -> dict[str, float]:
    """Return per-layer MoE expert LR multipliers from the training config."""
    if not (
        train_cfg.get("use_moe", False) and train_cfg.get("use_moe_expert_lr", False)
    ):
        return {}
    token_moe_layers = train_cfg.get("token_moe_layers") or ()
    if not token_moe_layers:
        return {}
    token_scale = (
        float(train_cfg["token_num_experts"]) / float(train_cfg["token_top_k"])
    ) ** 0.5
    return {f".layers.{int(idx)}.mlp.experts.": token_scale for idx in token_moe_layers}


def validate_model_config(
    config: DictConfig, torch_dtype: torch.dtype, required_paths: tuple[str, ...]
) -> None:
    """Validate precision, LoRA, and required path entries for a V2 adapter."""
    if torch_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            "Expected model.precision bf16 (rollout) or fp32 (actor), "
            f"got {torch_dtype}."
        )
    for key in required_paths:
        value = OmegaConf.select(config, key)
        if not value or not Path(str(value)).expanduser().exists():
            raise FileNotFoundError(
                f"Expected an existing path in model.{key}, got {value!r}."
            )
    if config.is_lora:
        raise ValueError("V2 LoRA is not supported")


def validate_lingbotvlav2_sft_cfg(cfg: DictConfig) -> None:
    """Validate LingBot-VLA V2 SFT config and mark the model config for SFT."""
    from rlinf.config import torch_dtype_from_precision

    model_cfg = cfg.actor.model
    for key in (
        "model_path",
        "tokenizer_path",
        "lingbotvlav2.config_path",
        "lingbotvlav2.training_config_path",
    ):
        value = OmegaConf.select(model_cfg, key, default=None)
        if not value:
            raise ValueError(
                f"LingBot-VLA V2 SFT requires a non-empty actor.model.{key}, "
                f"got {value!r}."
            )
    if model_cfg.get("is_lora", False):
        raise ValueError(
            "LingBot-VLA V2 SFT does not support actor.model.is_lora=true."
        )
    precision = model_cfg.get("precision")
    try:
        precision_dtype = torch_dtype_from_precision(precision)
    except (AssertionError, TypeError, ValueError):
        precision_dtype = None
    if precision_dtype != torch.float32:
        raise ValueError(
            "LingBot-VLA V2 SFT requires actor.model.precision=fp32, "
            f"got {precision!r}."
        )

    data_cfg = cfg.get("data") or {}
    if data_cfg.get("train_data_paths") is None:
        raise ValueError("LingBot-VLA V2 SFT requires data.train_data_paths to be set.")
    if data_cfg.get("val_data_paths") is not None:
        raise ValueError(
            "LingBot-VLA V2 SFT does not support data.val_data_paths; keep it null."
        )
    parse_vision_lr_multiplier(
        model_cfg.get("vision_lr_multiplier", 1.0),
        field_name="actor.model.vision_lr_multiplier",
    )
    if cfg.actor.get("enable_offload", False):
        raise ValueError(
            "LingBot-VLA V2 SFT does not support actor.enable_offload=true."
        )

    fsdp_cfg = cfg.actor.get("fsdp_config") or {}
    raw_strategy = fsdp_cfg.get("strategy")
    strategy = raw_strategy.lower() if isinstance(raw_strategy, str) else raw_strategy
    if strategy != "fsdp2":
        raise ValueError(
            "LingBot-VLA V2 SFT requires actor.fsdp_config.strategy=fsdp2, "
            f"got {raw_strategy!r}."
        )
    raw_sharding = fsdp_cfg.get("sharding_strategy", "full_shard")
    sharding_strategy = (
        raw_sharding.strip().lower().replace("-", "_")
        if isinstance(raw_sharding, str)
        else raw_sharding
    )
    if sharding_strategy != "full_shard":
        raise ValueError(
            "LingBot-VLA V2 SFT requires "
            f"actor.fsdp_config.sharding_strategy=full_shard, got {raw_sharding!r}."
        )
    if fsdp_cfg.get("gradient_checkpointing", False):
        raise ValueError(
            "LingBot-VLA V2 SFT configures gradient checkpointing via "
            "train.enable_gradient_checkpointing in "
            "actor.model.lingbotvlav2.training_config_path; "
            "keep actor.fsdp_config.gradient_checkpointing=false."
        )
    if fsdp_cfg.get("cpu_offload", False):
        raise ValueError(
            "LingBot-VLA V2 SFT does not support actor.fsdp_config.cpu_offload=true."
        )
    amp_cfg = fsdp_cfg.get("amp_autocast") or {}
    if amp_cfg.get("enabled", False):
        raise ValueError(
            "LingBot-VLA V2 SFT manages mixed precision in "
            "training_config_path; keep actor.fsdp_config.amp_autocast.enabled=false."
        )
    grad_scaler_cfg = fsdp_cfg.get("grad_scaler") or {}
    if grad_scaler_cfg.get("enabled", False):
        raise ValueError(
            "LingBot-VLA V2 SFT does not support actor.fsdp_config.grad_scaler.enabled=true."
        )
    mp_cfg = fsdp_cfg.get("mixed_precision") or {}
    for mp_key in ("param_dtype", "reduce_dtype", "buffer_dtype"):
        if mp_cfg.get(mp_key) is not None:
            raise ValueError(
                "LingBot-VLA V2 SFT manages mixed precision in "
                "training_config_path; keep "
                f"actor.fsdp_config.mixed_precision.{mp_key}=null, "
                f"got {mp_cfg.get(mp_key)!r}."
            )
    with open_dict(cfg.actor.model):
        cfg.actor.model.is_sft = True


def init_vla_parallel_state(world_size: int | None = None) -> None:
    """Align upstream V2 data-parallel state with RLinf's active process group."""
    # Rollout and standalone evaluation workers have no process group.
    # Actors initialize theirs before constructing the model.
    if world_size is None:
        if not torch.distributed.is_initialized():
            return
        world_size = torch.distributed.get_world_size()
    from lingbotvla.distributed.parallel_state import (
        get_parallel_state,
        init_parallel_state,
    )

    from rlinf.scheduler import Worker

    # RLinf owns the process group and parameter sharding. The native
    # MoE runtime still needs a matching topology to disable EP/TP.
    init_parallel_state(
        dp_size=world_size,
        dp_shard_size=world_size,
        dp_mode="fsdp2",
        device_type=Worker.torch_device_type or "cpu",
    )
    state = get_parallel_state()
    if (
        state.dp_size != world_size
        or state.dp_shard_size != world_size
        or state.ep_enabled
        or state.tp_enabled
        or state.pp_enabled
        or state.sp_enabled
    ):
        raise ValueError("V2 parallel state must match RLinf data parallelism")


def build_vla_policy(
    model_config: Any,
    config: DictConfig,
    checkpoint_dir: Path,
    *,
    enable_alignment_heads: bool,
    pre_load_dtype: torch.dtype | None = None,
    decoded_action_dim: int | None = None,
    require_full_horizon: bool = False,
) -> tuple[nn.Module, int, int]:
    """Build, patch, and load the upstream LingBot-VLA V2 policy."""
    from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import (
        LingbotVlaV2Policy,
    )
    from lingbotvla.models.vla.lingbot_vla.qwen2_action_expert import (
        apply_lingbot_qwen2_patch,
    )
    from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import (
        apply_lingbot_qwen3_vl_patch,
    )

    full_model_config = None
    if not enable_alignment_heads:
        full_model_config = deepcopy(model_config)
        model_config.align_params = {}

    horizon = int(model_config.n_action_steps)
    latent_dim = int(model_config.max_action_dim)
    num_action_chunks = int(config.num_action_chunks)
    if require_full_horizon:
        if num_action_chunks != horizon:
            raise ValueError("num_action_chunks must match the V2 checkpoint horizon")
    elif not (1 <= num_action_chunks <= horizon):
        raise ValueError(
            f"Expected 1 <= num_action_chunks <= V2 checkpoint horizon ({horizon}), "
            f"got {num_action_chunks}."
        )

    check_action_dim = (
        int(config.action_dim)
        if decoded_action_dim is None
        else int(decoded_action_dim)
    )
    if (
        check_action_dim <= 0
        or check_action_dim > latent_dim
        or model_config.max_state_dim != 55
    ):
        raise ValueError(
            f"Expected 1 <= decoded action dim <= max_action_dim={latent_dim} "
            f"and max_state_dim=55, got {check_action_dim} and "
            f"max_state_dim={model_config.max_state_dim}."
        )

    apply_lingbot_qwen3_vl_patch()
    apply_lingbot_qwen2_patch()
    vla_model = LingbotVlaV2Policy(model_config, eval=True)
    if pre_load_dtype is not None:
        vla_model.to(dtype=pre_load_dtype)

    def _disabled_alignment_keys() -> set[str]:
        if not full_model_config.align_params:
            raise RuntimeError(
                "Checkpoint contains unexpected keys while enable_alignment_heads=false "
                "and train.align_params is empty in training_config_path; declare the "
                "checkpoint's align_params in training_config_path or verify the checkpoint."
            )
        from accelerate import init_empty_weights

        with init_empty_weights():
            full_policy = LingbotVlaV2Policy(full_model_config, eval=True)
        return set(full_policy.state_dict()) - set(vla_model.state_dict())

    load_vla_checkpoint(
        vla_model,
        checkpoint_dir,
        strict=enable_alignment_heads,
        allowed_extra_keys_fn=(
            None if enable_alignment_heads else _disabled_alignment_keys
        ),
    )
    # No-grad inference kernels can have different numerical reductions.
    # The source package exposes a common differentiable MoE backend.
    vla_model.set_moe_forward_backend("differentiable")
    return vla_model, horizon, latent_dim


# Maps a latent [batch, horizon, dim] and per-sample times [batch] to a velocity.
VelocityFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class EvalNoiseSampler:
    """Keep evaluation noise independent of model initialization and training RNGs.

    The initial flow-matching latent changes the actions, and the global RNG
    state depends on prior work such as value-head initialization, so global
    ``torch.randn`` gives checkpoints different noise on the same environment
    seeds. Each device has a private generator seeded by
    ``rollout.model.eval_seed``: draws advance within a run and repeat exactly
    across runs. Noise is drawn per device in batch order, so paired comparisons
    also need the same worker placement and batch size. Training and rollout
    keep the global RNG for exploration.
    """

    def __init__(self, seed: int):
        self.seed = seed
        self.generators: dict[torch.device, torch.Generator] = {}

    def sample(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        device = torch.device(device)
        if device not in self.generators:
            self.generators[device] = torch.Generator(device=device).manual_seed(
                self.seed
            )
        return torch.randn(
            shape, device=device, dtype=torch.float32, generator=self.generators[device]
        )


def flow_sde_transition(
    x: torch.Tensor,
    velocity: torch.Tensor,
    time: torch.Tensor,
    delta: torch.Tensor,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP32 Gaussian transition used by sampling and PPO replay.

    At t=1 the diffusion denominator uses the next time, as in RLinf's
    LingBot-VLA/OpenPI flow-SDE. Every step has positive variance, including
    the final step.
    """
    x, velocity = x.float(), velocity.float()
    denominator = torch.where(time == 1, delta, 1 - time)
    sigma_squared = noise_level**2 * time / denominator
    mean = (
        x
        - delta * velocity
        - sigma_squared * delta / (2 * time) * (x + (1 - time) * velocity)
    )
    std = torch.sqrt(delta * sigma_squared)
    return mean, std


def gaussian_logprob(
    sample: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Score a detached continuous sample without reducing latent dimensions."""
    return torch.distributions.Normal(mean.float(), std.float()).log_prob(
        sample.float()
    )


def _denoise_step(
    x: torch.Tensor,
    velocity_fn: VelocityFn,
    times: torch.Tensor,
    steps: torch.Tensor,
    noise_level: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the ODE update and the SDE mean and std at grid indices ``steps``.

    Sampling and replay both go through here, so a replayed step repeats the
    sampled arithmetic exactly.
    """
    time = times[steps]
    delta = (time - times[steps + 1]).view(-1, 1, 1)
    velocity = velocity_fn(x, time).float()
    mean, std = flow_sde_transition(
        x, velocity, time.view(-1, 1, 1), delta, noise_level
    )
    return x - delta * velocity, mean, std


def sample_with_one_sde_step(
    noise: torch.Tensor,
    velocity_fn: VelocityFn,
    times: torch.Tensor,
    noise_level: float,
    sde_steps: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Denoise ``noise`` along ``times``, drawing from the SDE at ``sde_steps``.

    Args:
        noise: Latent at ``times[0] == 1``, shaped ``[batch, horizon, dim]``.
        velocity_fn: Velocity for a latent and per-sample times.
        times: Decreasing time grid from 1 to 0, shaped ``[num_steps + 1]``.
        noise_level: Flow-SDE noise scale.
        sde_steps: Index of each sample's stochastic step, shaped ``[batch]``;
            None follows the ODE at every step.

    Returns:
        The final latent; the latent before and after each sample's stochastic
        step, shaped ``[batch, 2, horizon, dim]``; and that step's log density
        per coordinate, shaped ``[batch, horizon, dim]``. The last two are zero
        when ``sde_steps`` is None.
    """
    x = noise.float()
    states = x.new_zeros((len(x), 2, *x.shape[1:]))
    logprobs = torch.zeros_like(x)
    for step in range(len(times) - 1):
        steps = torch.full((len(x),), step, device=x.device, dtype=torch.long)
        ode, mean, std = _denoise_step(x, velocity_fn, times, steps, noise_level)
        if sde_steps is None:
            x = ode
            continue
        chosen = (sde_steps == step).view(-1, 1, 1)
        sample = mean + std * torch.randn_like(mean)
        states[:, 0] = torch.where(chosen, x, states[:, 0])
        states[:, 1] = torch.where(chosen, sample, states[:, 1])
        logprobs = torch.where(chosen, gaussian_logprob(sample, mean, std), logprobs)
        x = torch.where(chosen, sample, ode)
    return x, states, logprobs


def score_sde_step(
    states: torch.Tensor,
    velocity_fn: VelocityFn,
    times: torch.Tensor,
    sde_steps: torch.Tensor,
    noise_level: float,
) -> torch.Tensor:
    """Return the log density of each recorded stochastic step per coordinate.

    ``states`` and ``sde_steps`` are what :func:`sample_with_one_sde_step`
    recorded. The density is differentiable through ``velocity_fn``.
    """
    _, mean, std = _denoise_step(
        states[:, 0], velocity_fn, times, sde_steps, noise_level
    )
    return gaussian_logprob(states[:, 1], mean, std)

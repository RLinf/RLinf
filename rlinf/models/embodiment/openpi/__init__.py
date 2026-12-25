# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlinf.models.embodiment.openpi.checkpoint import (
    FULL_WEIGHTS_CANDIDATES,
    load_base_safetensors,
    load_full_weights,
    resolve_full_weights,
    resolve_model_safetensors,
)
from rlinf.models.embodiment.openpi.modules.utils import (
    inductor_available,
    set_torch_compile,
)
from rlinf.models.embodiment.openpi.rlt_config import build_rlt_config
from rlinf.utils.logging import get_logger
from rlinf.utils.precision import torch_dtype_from_precision

if TYPE_CHECKING:
    import torch

logger = get_logger()


def resolve_openpi_embed_dtype(
    embed_dtype: torch.dtype | int | str | None,
    model_precision: torch.dtype | int | str | None,
) -> torch.dtype:
    """Resolve OpenPI's effective backbone embed dtype.

    Uses ``embed_dtype`` when explicitly set (falling back to
    ``torch.bfloat16`` if it resolves to ``None``, e.g., ``"null"``).
    Otherwise falls back to ``model_precision``, or ``torch.bfloat16`` if that
    also resolves to ``None``.
    """
    import torch

    if isinstance(embed_dtype, torch.dtype):
        resolved: torch.dtype | None = embed_dtype
    elif embed_dtype is not None:
        resolved = torch_dtype_from_precision(embed_dtype)
    elif isinstance(model_precision, torch.dtype):
        resolved = model_precision
    else:
        resolved = torch_dtype_from_precision(model_precision)
    return torch.bfloat16 if resolved is None else resolved


def _sft_image_options(cfg: Any) -> tuple[str | None, bool]:
    """Resolve a fixed padding slot so every FSDP rank skips the same encoder call."""
    model_cfg = cfg.openpi
    skip = model_cfg.get("skip_masked_image_encoding", False)
    remove = model_cfg.get("remove_masked_image_tokens", False)
    if not isinstance(skip, bool) or not isinstance(remove, bool):
        raise ValueError(
            "openpi.skip_masked_image_encoding and remove_masked_image_tokens "
            f"must be booleans, got {skip!r} and {remove!r}."
        )
    batch = model_cfg.get("batch_image_augmentation", False)
    if not isinstance(batch, bool):
        raise ValueError(
            f"openpi.batch_image_augmentation must be a boolean, got {batch!r}."
        )
    if batch and not skip:
        raise ValueError(
            "openpi.batch_image_augmentation requires skip_masked_image_encoding=true."
        )
    if remove and not skip:
        raise ValueError(
            "openpi.remove_masked_image_tokens requires skip_masked_image_encoding=true."
        )
    if not skip:
        return None, False
    _require_libero_sft(cfg, "skip_masked_image_encoding")
    return "right_wrist_0_rgb", remove


def _require_libero_sft(cfg: Any, option: str) -> None:
    model_cfg = cfg.openpi
    if (
        model_cfg.get("config_name") != "pi05_libero"
        or not cfg.get("pi05", True)
        or cfg.get("envs")
        or str(model_cfg.get("task", "sft")).lower() != "sft"
        or model_cfg.get("num_images_in_input") != 2
        or model_cfg.get("short_memory", False)
        or model_cfg.get("use_rlt", False)
    ):
        raise ValueError(
            f"openpi.{option} requires a single two-camera "
            "pi05_libero SFT dataset without short_memory or RLT. "
            f"Got config_name={model_cfg.get('config_name')!r}, "
            f"task={model_cfg.get('task', 'sft')!r}."
        )


def _sft_flag(cfg: Any, key: str) -> bool:
    enabled = cfg.openpi.get(key, False)
    if not isinstance(enabled, bool):
        raise ValueError(f"openpi.{key} must be a boolean, got {enabled!r}.")
    if enabled:
        _require_libero_sft(cfg, key)
    return enabled


def sft_foreach_options(cfg: Any, device_type: str) -> tuple[bool, bool]:
    """Resolve the local EMA and gradient-norm fast paths for an SFT actor."""
    if cfg.get("model_type") != "openpi":
        return False, False
    ema = _sft_flag(cfg, "sft_foreach_ema")
    norm = _sft_flag(cfg, "sft_foreach_grad_norm")
    return (ema, norm) if device_type == "npu" else (False, False)


def configure_sft_adamw(
    cfg: Any, optimizer: torch.optim.Optimizer, device_type: str
) -> None:
    """Batch native AdamW updates only for the opted-in Ascend SFT actor."""
    if cfg.get("model_type") != "openpi" or not _sft_flag(cfg, "sft_foreach_adamw"):
        return
    if device_type != "npu":
        return
    import torch

    if type(optimizer) is not torch.optim.AdamW or any(
        group["fused"] for group in optimizer.param_groups
    ):
        raise ValueError(
            "openpi.sft_foreach_adamw requires native AdamW with fused disabled, "
            f"got {type(optimizer).__name__}."
        )

    # Keep the execution policy local to this run, even across checkpoint loads.
    def enable_foreach(opt: torch.optim.Optimizer) -> None:
        for group in opt.param_groups:
            group["foreach"] = True

    def save_defaults(opt: torch.optim.Optimizer, state: dict) -> None:
        for group in state["param_groups"]:
            group["foreach"] = opt.defaults["foreach"]

    enable_foreach(optimizer)
    optimizer.register_load_state_dict_post_hook(enable_foreach)
    optimizer.register_state_dict_post_hook(save_defaults)


def _sft_no_recompute_count(cfg: Any, key: str) -> int:
    count = cfg.openpi.get(key, 0)
    if type(count) is not int or count < 0:
        raise ValueError(f"openpi.{key} must be a non-negative integer, got {count!r}.")
    if count:
        _require_libero_sft(cfg, key)
    return count


def get_model(cfg: Any, torch_dtype: Any = None) -> Any:
    """Build an OpenPI PyTorch Pi0/Pi0.5 model from ``actor.model`` config.

    ``cfg.model_path`` may point at either a new-format base checkpoint
    containing ``model.safetensors`` or ``model.safetensors.index.json``, or an
    RLinf FSDP SFT checkpoint containing ``full_weights.pt``. Model shape comes
    from YAML; no checkpoint ``config.json`` is read.
    ``cfg.openpi.task`` selects ``Pi0`` (SFT) or a
    task subclass; omitted ``task`` defaults to SFT.

    ``cfg.precision`` controls parameter storage. ``cfg.openpi.embed_dtype``
    controls backbone activations and defaults to the parameter precision.
    """
    import pathlib

    from omegaconf import OmegaConf

    if OmegaConf.select(cfg, "is_lora", default=False):
        raise NotImplementedError(
            "PEFT LoRA (is_lora=True) is not supported for model_type='openpi' "
            "on RLinf's PyTorch Pi0 backbone."
        )

    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    model_cfg = cfg.openpi
    batch_invariant_ops = model_cfg.get("batch_invariant_ops", False)
    if not isinstance(batch_invariant_ops, bool):
        raise ValueError(
            f"Expected a boolean for openpi.batch_invariant_ops, got {batch_invariant_ops!r}."
        )
    if batch_invariant_ops:
        from rlinf.models.embodiment.openpi.modules.batch_invariant import (
            validate_batch_invariant_support,
        )

        validate_batch_invariant_support()
        if bool(OmegaConf.select(cfg, "is_lora", default=False)):
            logger.warning(
                "openpi: is_lora=True wraps matched layers with standard nn.Linear "
                "LoRA adapters, which are not batch-invariant."
            )
    padding_camera, remove_masked_image_tokens = _sft_image_options(cfg)
    batch_cameras = _sft_flag(cfg, "sft_batch_camera_encoding")
    batch_first_qkv = _sft_flag(cfg, "sft_siglip_batch_first_qkv")
    fused_rope = _sft_flag(cfg, "sft_fused_rope")
    native_gqa = _sft_flag(cfg, "sft_native_gqa")
    skip_rng = _sft_flag(cfg, "sft_skip_checkpoint_rng")
    if fused_rope and model_cfg.get("pytorch_numerics", False):
        raise ValueError("openpi.sft_fused_rope requires pytorch_numerics=false.")
    if native_gqa and model_cfg.get("pytorch_numerics", False):
        raise ValueError("openpi.sft_native_gqa requires pytorch_numerics=false.")
    if batch_cameras and padding_camera is None:
        raise ValueError(
            "openpi.sft_batch_camera_encoding requires skip_masked_image_encoding=true."
        )
    if batch_first_qkv and model_cfg.get("pytorch_numerics", False):
        raise ValueError(
            "openpi.sft_siglip_batch_first_qkv requires pytorch_numerics=false."
        )
    gemma_count = _sft_no_recompute_count(cfg, "sft_gemma_no_recompute_layers")
    siglip_count = _sft_no_recompute_count(cfg, "sft_siglip_no_recompute_layers")
    set_torch_compile(
        bool(OmegaConf.select(model_cfg, "torch_compile", default=True))
        and inductor_available()
    )
    # Existing Pi0.5 templates predate the explicit switch, so preserve their
    # behavior by default. Pi0 templates set this field to False explicitly.
    pi05 = bool(OmegaConf.select(cfg, "pi05", default=True))
    target_dtype = (
        torch_dtype
        if torch_dtype is not None
        else torch_dtype_from_precision(cfg.precision)
    )
    embed_dtype = resolve_openpi_embed_dtype(
        OmegaConf.select(model_cfg, "embed_dtype", default=None),
        target_dtype,
    )

    model_path = pathlib.Path(cfg.model_path).expanduser()
    safetensors_path = resolve_model_safetensors(model_path)
    full_weights_path = resolve_full_weights(model_path)
    if safetensors_path is None and full_weights_path is None:
        raise FileNotFoundError(
            "openpi checkpoint not found. Expected either "
            f"{model_path}/model.safetensors, "
            f"{model_path}/model.safetensors.index.json, or one of "
            f"{[str(model_path / rel) for rel in FULL_WEIGHTS_CANDIDATES]}."
        )
    if full_weights_path is not None and safetensors_path is not None:
        logger.warning(
            "openpi: both %s and %s exist; loading full_weights (RLinf "
            "resume) and ignoring the safetensors checkpoint. Remove the "
            "leftover file if that is not what you intended.",
            full_weights_path,
            safetensors_path,
        )

    action_horizon, action_chunk = _resolve_action_horizon_and_chunk(cfg, model_cfg)
    action_env_dim = int(
        OmegaConf.select(model_cfg, "action_env_dim", default=cfg.action_dim)
    )
    num_steps = OmegaConf.select(model_cfg, "num_steps", default=None)
    num_steps = int(num_steps) if num_steps is not None else int(cfg.num_steps)

    pi0_kwargs = {
        "pi05": pi05,
        "sft_padding_camera": padding_camera,
        "remove_masked_image_tokens": remove_masked_image_tokens,
        "batch_image_augmentation": model_cfg.get("batch_image_augmentation", False),
        "sft_gemma_no_recompute_layers": gemma_count,
        "sft_siglip_no_recompute_layers": siglip_count,
        "sft_batch_camera_encoding": batch_cameras,
        "sft_siglip_batch_first_qkv": batch_first_qkv,
        "sft_fused_rope": fused_rope,
        "sft_native_gqa": native_gqa,
        "sft_skip_checkpoint_rng": skip_rng,
        "action_horizon": action_horizon,
        "action_dim": int(model_cfg.model_action_dim),
        "paligemma_variant": str(model_cfg.paligemma_variant),
        "action_expert_variant": str(model_cfg.action_expert_variant),
        "dtype": _pi0_dtype_name(embed_dtype),
        "pcd": False,
        "batch_invariant_ops": batch_invariant_ops,
        "pytorch_numerics": bool(
            OmegaConf.select(model_cfg, "pytorch_numerics", default=False)
        ),
    }
    discrete_state_input = OmegaConf.select(
        model_cfg, "discrete_state_input", default=None
    )
    if discrete_state_input is not None:
        pi0_kwargs["discrete_state_input"] = bool(discrete_state_input)
    max_token_len = OmegaConf.select(model_cfg, "max_token_len", default=None)
    if max_token_len is not None:
        pi0_kwargs["max_token_len"] = int(max_token_len)
    pi0_kwargs["short_memory"] = bool(
        OmegaConf.select(model_cfg, "short_memory", default=False)
    )
    if pi0_kwargs["short_memory"]:
        temporal_layers = model_cfg.get("short_memory_temporal_layers")
        if temporal_layers is not None:
            pi0_kwargs["short_memory_temporal_layers"] = tuple(temporal_layers)
        drop_history_layer = model_cfg.get("short_memory_drop_history_layer")
        if drop_history_layer is not None:
            pi0_kwargs["short_memory_drop_history_layer"] = int(drop_history_layer)

    pi0_config = Pi0Config(**pi0_kwargs)
    rlt_cfg = build_rlt_config(model_cfg, parent_cfg=cfg)
    runtime = {
        "num_steps": num_steps,
        "action_env_dim": action_env_dim,
        "action_chunk": action_chunk,
    }

    task = OmegaConf.select(model_cfg, "task", default="sft")
    task = str(task).lower() if task is not None else "sft"
    if pi0_config.short_memory and task not in ("eval", "sft"):
        raise ValueError(
            f"openpi.short_memory supports task='eval' or 'sft'; got {task!r}. "
            "RL replay does not carry camera history."
        )

    if task == "sft":
        model = Pi0(
            pi0_config,
            num_steps=num_steps,
            action_env_dim=action_env_dim,
            action_chunk=action_chunk,
            rlt_cfg=rlt_cfg,
        )
    elif task == "eval":
        from rlinf.models.embodiment.openpi.tasks.eval import Pi0Eval

        config_name = _require_config_name(model_cfg, task)
        model = Pi0Eval(
            pi0_config,
            **runtime,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
            rlt_cfg=rlt_cfg,
            eval_batch_size=OmegaConf.select(
                model_cfg, "eval_batch_size", default=None
            ),
            eval_seed=OmegaConf.select(model_cfg, "eval_seed", default=None),
            sample_compile=bool(
                OmegaConf.select(model_cfg, "sample_compile", default=False)
            ),
            rtc_enabled=bool(OmegaConf.select(model_cfg, "rtc_enabled", default=False)),
            rtc_guidance_mode=str(
                OmegaConf.select(model_cfg, "rtc_guidance_mode", default="approx")
            ),
            rtc_guidance_clip=float(
                OmegaConf.select(model_cfg, "rtc_guidance_clip", default=5.0)
            ),
        )
        _install_transforms(model, cfg, config_name)
    elif task == "rl":
        from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig

        config_name = _require_config_name(model_cfg, task)
        noise_logvar = OmegaConf.select(
            model_cfg, "noise_logvar_range", default=[0.08, 0.16]
        )
        rl_cfg = Pi0RLConfig(
            add_value_head=bool(OmegaConf.select(cfg, "add_value_head", default=False)),
            noise_method=str(
                OmegaConf.select(model_cfg, "noise_method", default="flow_ode")
            ),
            noise_level=float(OmegaConf.select(model_cfg, "noise_level", default=0.0)),
            noise_logvar_range=tuple(float(x) for x in noise_logvar),
            joint_logprob=bool(
                OmegaConf.select(model_cfg, "joint_logprob", default=False)
            ),
            ignore_last=bool(OmegaConf.select(model_cfg, "ignore_last", default=False)),
            value_after_vlm=bool(
                OmegaConf.select(model_cfg, "value_after_vlm", default=False)
            ),
            value_vlm_mode=str(
                OmegaConf.select(model_cfg, "value_vlm_mode", default="mean_token")
            ),
            value_head_hidden_sizes=_value_head_hidden_sizes(model_cfg),
            detach_critic_input=bool(
                OmegaConf.select(model_cfg, "detach_critic_input", default=False)
            ),
            chunk_critic_input=bool(
                OmegaConf.select(model_cfg, "chunk_critic_input", default=False)
            ),
            train_expert_only=bool(
                OmegaConf.select(model_cfg, "train_expert_only", default=False)
            ),
            is_nft=bool(OmegaConf.select(model_cfg, "is_nft", default=False)),
            rl_mode=str(OmegaConf.select(model_cfg, "rl_mode", default="default")),
            collect_kl_stats=bool(
                OmegaConf.select(model_cfg, "_collect_kl_stats", default=False)
            ),
            config_name=config_name,
        )
        model = Pi0RL(
            pi0_config,
            **runtime,
            rl_cfg=rl_cfg,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
        )
        _install_transforms(model, cfg, config_name)
    elif task == "dagger":
        from rlinf.models.embodiment.openpi.tasks.dagger import Pi0DAgger

        config_name = _require_config_name(model_cfg, task)
        model = Pi0DAgger(
            pi0_config,
            **runtime,
            train_expert_only=bool(model_cfg.get("train_expert_only", False)),
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
        )
        _install_transforms(model, cfg, config_name)
    elif task == "dsrl":
        from rlinf.models.embodiment.openpi.tasks.dsrl import (
            Pi0DSRL,
            Pi0DSRLConfig,
        )

        config_name = _require_config_name(model_cfg, task)
        train_expert_only = OmegaConf.select(
            model_cfg, "train_expert_only", default=None
        )
        if train_expert_only is not None and not bool(train_expert_only):
            logger.warning(
                "openpi.train_expert_only=False is ignored for task=dsrl; "
                "the Pi0 decoder is always frozen."
            )
        hidden = OmegaConf.select(
            model_cfg, "dsrl_hidden_dims", default=[128, 128, 128]
        )
        dsrl_cfg = Pi0DSRLConfig(
            state_dim=int(OmegaConf.select(model_cfg, "dsrl_state_dim", default=8)),
            action_noise_dim=int(
                OmegaConf.select(model_cfg, "dsrl_action_noise_dim", default=32)
            ),
            num_q_heads=int(
                OmegaConf.select(model_cfg, "dsrl_num_q_heads", default=10)
            ),
            image_latent_dim=int(
                OmegaConf.select(model_cfg, "dsrl_image_latent_dim", default=64)
            ),
            state_latent_dim=int(
                OmegaConf.select(model_cfg, "dsrl_state_latent_dim", default=64)
            ),
            hidden_dims=tuple(int(x) for x in hidden),
        )
        model = Pi0DSRL(
            pi0_config,
            **runtime,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
            dsrl_cfg=dsrl_cfg,
        )
        _install_transforms(model, cfg, config_name)
    elif task == "cfg":
        from rlinf.models.embodiment.openpi.tasks.cfg import Pi0CFG, Pi0CFGConfig

        config_name = _require_config_name(model_cfg, task)
        cfg_task_cfg = Pi0CFGConfig(
            cfgrl_guidance_scale=float(
                OmegaConf.select(model_cfg, "cfgrl_guidance_scale", default=1.0)
            ),
            unconditional_prob=float(
                OmegaConf.select(model_cfg, "unconditional_prob", default=0.3)
            ),
            guidance_type=str(
                OmegaConf.select(model_cfg, "guidance_type", default="positive")
            ),
            positive_only_conditional=bool(
                OmegaConf.select(model_cfg, "positive_only_conditional", default=False)
            ),
            train_expert_only=bool(
                OmegaConf.select(model_cfg, "train_expert_only", default=False)
            ),
        )
        model = Pi0CFG(
            pi0_config,
            **runtime,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
            cfg_cfg=cfg_task_cfg,
        )
        _install_transforms(model, cfg, config_name)
    else:
        raise ValueError(
            f"actor.model.openpi.task={task!r} is not supported; "
            "use 'eval', 'sft', 'rl', 'dagger', 'dsrl', or 'cfg'."
        )

    if full_weights_path is not None:
        load_full_weights(
            model,
            full_weights_path,
            expect_rlt=task in ("sft", "eval")
            and bool(OmegaConf.select(model_cfg, "use_rlt", default=False)),
        )
    elif safetensors_path is not None:
        load_base_safetensors(model, safetensors_path)

    _freeze_after_load(model, task)
    _apply_openpi_param_dtypes(model, target_dtype)

    _install_env_ios(model, cfg)

    n_params = sum(param.numel() for param in model.parameters())
    source = full_weights_path if full_weights_path is not None else safetensors_path
    logger.info(
        "openpi[%s]: loaded %s (%.2fB params) from %s precision=%s "
        "num_steps=%s action_horizon=%s action_chunk=%s",
        task,
        pi0_config,
        n_params / 1e9,
        source,
        cfg.precision,
        num_steps,
        action_horizon,
        action_chunk,
    )
    return model


def _freeze_after_load(model, task: str) -> None:
    """Freeze after weights load so ``requires_grad`` is the post-load truth."""
    if task == "dagger" and model.train_expert_only:
        frozen = model.freeze_vlm()
        logger.info(
            "openpi[dagger]: train_expert_only=True; froze %d parameter "
            "tensors (SigLIP + gemma expert-0) after weight load",
            frozen,
        )
        return
    if task == "rl" and getattr(model, "rl_cfg", None) is not None:
        if model.rl_cfg.train_expert_only:
            frozen = model.freeze_vlm()
            logger.info(
                "openpi[rl]: train_expert_only=True; froze %d parameter "
                "tensors (SigLIP + gemma expert-0) after weight load",
                frozen,
            )
        return
    if task == "cfg":
        if model.cfg_cfg.train_expert_only:
            frozen = model.freeze_vlm()
            logger.info(
                "openpi[cfg]: train_expert_only=True; froze %d parameter "
                "tensors (SigLIP + gemma expert-0) after weight load",
                frozen,
            )
        return
    if task == "dsrl":
        frozen = model.freeze_vlm(freeze_action_expert=True)
        logger.info(
            "openpi[dsrl]: froze %d Pi0 parameter tensors after weight "
            "load; SAC heads remain trainable",
            frozen,
        )


def _apply_openpi_param_dtypes(model, target_dtype) -> None:
    """Apply OpenPI's selective mixed precision after checkpoint load.

    YAML ``precision: null`` (OpenPI default) and ``bf16`` both mean: Gemma /
    SigLIP weights in bf16, RMSNorm + vision stem + action/value heads in fp32.
    A global ``model.to(bf16)`` would also cast those fp32 islands and is the
    source of higher PPO KL versus OpenPI. ``fp32`` keeps the whole net in
    fp32 (SFT).
    """
    import torch

    if target_dtype is None or target_dtype == torch.bfloat16:
        model.to_bfloat16_for_selected_params("bfloat16")
    elif target_dtype == torch.float32:
        model.to_bfloat16_for_selected_params("float32")
    else:
        model.to(target_dtype)

    sample_keys = (
        "img.stem.weight",
        "img.pos_embedding",
        "llm.layers.0.pre_attention_norms.0.scale",
        "llm.layers.0.attn.q_proj.0.weight",
        "action_out_proj.weight",
        "state_proj.weight",
        "value_head.mlp.0.weight",
    )
    named = dict(model.named_parameters())
    parts = [f"{key}={named[key].dtype}" for key in sample_keys if key in named]
    if parts:
        logger.info("openpi param dtypes: %s", ", ".join(parts))


def _pi0_dtype_name(target_dtype) -> str:
    """Map a torch dtype onto ``Pi0Config.dtype`` (embed dtype)."""
    import torch

    if target_dtype is None or target_dtype == torch.bfloat16:
        return "bfloat16"
    if target_dtype == torch.float32:
        return "float32"
    if target_dtype == torch.float16:
        return "float16"
    raise ValueError(
        f"Unsupported openpi dtype {target_dtype!r}; "
        "expected float32, float16, or bfloat16."
    )


def _resolve_action_horizon_and_chunk(cfg, model_cfg) -> tuple[int, int]:
    """Split model horizon from the env-executed chunk.

    ``num_action_chunks`` / ``openpi.action_chunk`` is the env interface.
    The network horizon is ``openpi.action_horizon`` when set, otherwise the
    official OpenPI ``TrainConfig`` for ``config_name``, otherwise
    ``num_action_chunks``.
    """
    from omegaconf import OmegaConf

    chunk = OmegaConf.select(model_cfg, "action_chunk", default=None)
    action_chunk = int(chunk) if chunk is not None else int(cfg.num_action_chunks)

    yaml_horizon = OmegaConf.select(model_cfg, "action_horizon", default=None)
    if yaml_horizon is not None:
        return int(yaml_horizon), action_chunk

    config_name = str(OmegaConf.select(model_cfg, "config_name", default="") or "")
    if config_name:
        from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

        official_horizon = int(
            get_openpi_config(
                config_name,
                model_path=cfg.model_path,
                data_kwargs=_resolve_data_kwargs(cfg),
            ).model.action_horizon
        )
        return official_horizon, action_chunk

    return int(cfg.num_action_chunks), action_chunk


def _require_config_name(model_cfg, task: str) -> str:
    from omegaconf import OmegaConf

    config_name = str(OmegaConf.select(model_cfg, "config_name", default=""))
    if not config_name:
        raise ValueError(
            f"actor.model.openpi.config_name is required for task={task!r} "
            "(it selects the upstream openpi TrainConfig)."
        )
    return config_name


def _value_head_hidden_sizes(model_cfg):
    from omegaconf import OmegaConf

    sizes = OmegaConf.select(model_cfg, "value_head_hidden_sizes", default=None)
    return None if sizes is None else tuple(int(x) for x in sizes)


def _resolve_data_kwargs(cfg):
    from omegaconf import OmegaConf

    data_kwargs = OmegaConf.select(cfg, "openpi_data", default=None)
    if data_kwargs is not None:
        data_kwargs = OmegaConf.to_container(data_kwargs, resolve=True)
    return data_kwargs


_OPENPI_ENV_FIELDS = frozenset(
    {
        "config_name",
        "action_dim",
        "norm_stats_path",
        "adapt_to_pi",
        "extra_delta_transform",
    }
)


def validate_env_cfg(model_cfg: Any, env_name: str, env_model_cfg: Any) -> None:
    """Validate one ``model.envs.<env_name>`` entry for OpenPI."""
    from omegaconf import OmegaConf

    raw_task = OmegaConf.select(model_cfg, "openpi.task", default="sft")
    task = str(raw_task).lower() if raw_task is not None else "sft"
    assert task in ("rl", "eval", "cfg"), (
        f"model.envs is only supported for OpenPI task 'rl', 'eval', or 'cfg', "
        f"got {task!r}."
    )
    assert not bool(
        OmegaConf.select(model_cfg, "openpi.short_memory", default=False)
    ), "model.envs is not supported with openpi.short_memory=True."
    unknown = {str(k) for k in env_model_cfg.keys()} - _OPENPI_ENV_FIELDS
    assert not unknown, (
        f"model.envs.{env_name} may set {sorted(_OPENPI_ENV_FIELDS)}, "
        f"got {sorted(unknown)}."
    )
    config_name = env_model_cfg.get("config_name")
    assert isinstance(config_name, str) and config_name.strip(), (
        f"model.envs.{env_name}.config_name must be a non-empty string, "
        f"got {config_name!r}."
    )
    action_dim = env_model_cfg.get("action_dim")
    assert (
        isinstance(action_dim, int)
        and not isinstance(action_dim, bool)
        and action_dim > 0
    ), f"model.envs.{env_name}.action_dim must be a positive int, got {action_dim!r}."
    model_action_dim = int(
        OmegaConf.select(model_cfg, "openpi.model_action_dim", default=32)
    )
    assert action_dim <= model_action_dim, (
        f"model.envs.{env_name}.action_dim ({action_dim}) exceeds "
        f"openpi.model_action_dim ({model_action_dim})."
    )


def _shared_openpi_model_overrides(model, cfg) -> dict[str, Any]:
    """Model overrides aligning each per-env pipeline with the shared network."""
    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        extract_openpi_model_overrides,
    )

    model_cfg = model._config
    overrides: dict[str, Any] = {
        "pi05": bool(model.pi05),
        "action_dim": int(model.action_dim),
        "action_horizon": int(model.action_horizon),
        "paligemma_variant": model_cfg.paligemma_variant,
        "action_expert_variant": model_cfg.action_expert_variant,
    }
    overrides.update(extract_openpi_model_overrides(getattr(cfg, "openpi", None)))
    return overrides


def _install_env_ios(model, cfg) -> None:
    """Install one transform pipeline per ``model.envs`` entry.

    The network stays the one built above. Each entry only changes how that
    env's observations and actions are packed, normalized, and sliced.
    """
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        build_openpi_transforms,
    )

    envs = OmegaConf.select(cfg, "envs", default=None)
    if not envs:
        return
    for name, spec in envs.items():
        validate_env_cfg(cfg, str(name), spec)
    shared_overrides = _shared_openpi_model_overrides(model, cfg)
    data_fields = ("adapt_to_pi", "extra_delta_transform")
    for name, spec in envs.items():
        env_name = str(name)
        config_name = str(spec["config_name"])
        action_env_dim = int(spec["action_dim"])
        data_kwargs = {}
        norm_stats_path = spec.get("norm_stats_path")
        if norm_stats_path:
            data_kwargs["norm_stats_path"] = str(norm_stats_path)
        for field in data_fields:
            if field in spec and spec.get(field) is not None:
                data_kwargs[field] = bool(spec.get(field))
        input_transforms, output_transforms = build_openpi_transforms(
            str(cfg.get("model_path") or ""),
            config_name,
            data_kwargs=data_kwargs or None,
            model_overrides=shared_overrides,
            use_model_path_assets=False,
        )
        model.register_env_io(
            env_name,
            config_name=config_name,
            action_env_dim=action_env_dim,
            transforms=input_transforms,
            output_transforms=output_transforms,
        )
    logger.info(
        "openpi: installed per-env I/O %s on one network (action_horizon=%s)",
        list(envs),
        int(model.action_horizon),
    )


def _install_transforms(model, cfg, config_name: str):
    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        build_openpi_transforms,
        extract_openpi_model_overrides,
    )

    input_transforms, output_transforms = build_openpi_transforms(
        cfg.model_path,
        config_name,
        data_kwargs=_resolve_data_kwargs(cfg),
        model_overrides=extract_openpi_model_overrides(getattr(cfg, "openpi", None)),
    )
    model.setup_transforms(input_transforms, output_transforms)
    return model

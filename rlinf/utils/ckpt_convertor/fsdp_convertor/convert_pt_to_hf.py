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

"""Convert FSDP PT checkpoint to HuggingFace safetensors format.

Usage with an SFT training config:
    python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf \
        convertor.train_config_path=/path/to/franka_sft_dreamzero.yaml \
        convertor.ckpt_path=/path/to/model.pt \
        convertor.save_path=/path/to/hf_model

Usage with RLinf training ``config.yaml`` (auto-discovered near ``ckpt_path``):
    python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf \
        --config-name fsdp_dreamzero_convertor \
        convertor.train_config_path=/path/to/config.yaml \
        convertor.ckpt_path=/path/to/model.pt \
        convertor.save_path=/path/to/hf_model \
        convertor.torch_dtype=bf16

Usage with OpenPI SFT training config (e.g. RLT stage1):
    export REPO_PATH=/path/to/RLinf  # required when train yaml uses hydra searchpath
    python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf \
        --config-path /path/to/RLinf/rlinf/utils/ckpt_convertor/fsdp_convertor/config \
        --config-name fsdp_openpi_convertor \
        convertor.train_config_path=/path/to/maniskill_rlt_stage1_sft_openpi_pi05.yaml \
        convertor.ckpt_path=/path/to/model.pt \
        convertor.save_path=/path/to/hf_model

Usage with an explicit convertor config:
    python -m rlinf.utils.ckpt_convertor.fsdp_convertor.convert_pt_to_hf \
        --config-path /path/to/config \
        --config-name fsdp_model_convertor \
        convertor.ckpt_path=/path/to/model.pt \
        convertor.save_path=/path/to/hf_model

If the checkpoint uses a custom ``model_type`` registered only through
``RLINF_EXT_MODULE``, export that variable the same way as for Ray workers so
``get_model`` can resolve the builder.
"""

import os
from collections.abc import Mapping
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.config import SupportedModel
from rlinf.models import get_model
from rlinf.scheduler.cluster import load_user_extension_module

from .utils import (
    copy_model_config_and_code,
    get_model_save_helper,
    resolve_save_torch_dtype,
    save_state_dict_sharded_safetensors,
    torch_dtype_to_hf_str,
)


def _has_actor_model_config(config_path: str) -> bool:
    try:
        loaded = OmegaConf.load(config_path)
    except Exception:
        return False
    return "actor" in loaded and "model" in loaded.actor


def _find_rlinf_train_config_near_ckpt(ckpt_path: str) -> str | None:
    """Locate RLinf ``config.yaml`` saved under ``{log_path}/tensorboard/``."""
    ckpt_dir = Path(os.path.abspath(ckpt_path)).parent
    search_dirs = [ckpt_dir, *ckpt_dir.parents]
    for directory in search_dirs[:10]:
        candidates = [
            directory / "config.yaml",
            directory / "tensorboard" / "config.yaml",
        ]
        for candidate in candidates:
            if candidate.is_file() and _has_actor_model_config(str(candidate)):
                return str(candidate)
    return None


def _resolve_train_config_path(cfg: DictConfig) -> str | None:
    if not cfg.convertor.get("auto_find_train_config", True):
        return None

    ckpt_path = cfg.convertor.get("ckpt_path", None)
    if not ckpt_path:
        return None

    found = _find_rlinf_train_config_near_ckpt(ckpt_path)
    if found:
        print(f"Auto-discovered RLinf training config: {found}")
    return found


def _load_train_cfg(train_config_path: str) -> DictConfig:
    """Load a training yaml with Hydra defaults/searchpath, then resolve interpolations."""
    train_config_path = os.path.abspath(train_config_path)
    config_dir = Path(train_config_path).parent
    config_name = Path(train_config_path).stem

    try:
        from hydra import compose
        from hydra.core.global_hydra import GlobalHydra
        from hydra.initialize import initialize_config_dir

        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
            train_cfg = compose(config_name=config_name)
        return train_cfg
    except Exception as exc:
        print(
            f"Hydra compose failed for {train_config_path} ({exc}); "
            "falling back to OmegaConf.load + resolve."
        )
        train_cfg = OmegaConf.load(train_config_path)
        OmegaConf.resolve(train_cfg)
        return train_cfg


def _model_cfg_from_train_file(train_config_path: str, cfg: DictConfig) -> DictConfig:
    train_cfg = _load_train_cfg(train_config_path)
    if "actor" not in train_cfg or "model" not in train_cfg.actor:
        raise KeyError(
            f"Could not find actor.model in training config: {train_config_path}"
        )

    # Resolve ${actor.model.*} while still attached to the full training config,
    # then detach so downstream get_model() does not need actor.* in scope.
    model_cfg = OmegaConf.create(
        OmegaConf.to_container(train_cfg.actor.model, resolve=True)
    )
    model_overrides = cfg.convertor.get("model_overrides", None)
    if model_overrides:
        model_cfg = OmegaConf.merge(model_cfg, model_overrides)
    return model_cfg


def _resolve_model_cfg(cfg: DictConfig) -> DictConfig:
    """Return the model config used to build the checkpointed actor."""
    train_config_path = cfg.convertor.get("train_config_path", None)
    if train_config_path:
        return _model_cfg_from_train_file(train_config_path, cfg)

    if "actor" in cfg and "model" in cfg.actor:
        return cfg.actor.model
    if "model" in cfg:
        return cfg.model

    auto_found = _resolve_train_config_path(cfg)
    if auto_found:
        return _model_cfg_from_train_file(auto_found, cfg)

    raise KeyError(
        "No model config found. Provide either cfg.model, cfg.actor.model, "
        "convertor.train_config_path, or place RLinf config.yaml near ckpt_path."
    )


def _prepare_model_cfg(model_cfg: DictConfig) -> DictConfig:
    """Apply model-type validation (e.g. DreamZero cold start without config.json)."""
    model_type = model_cfg.get("model_type", None)
    if model_type is None:
        return model_cfg

    if str(model_type) == SupportedModel.DREAMZERO.value:
        from rlinf.models.embodiment.dreamzero.dreamzero_config import (
            validate_dreamzero_sft_model_cfg,
        )

        return validate_dreamzero_sft_model_cfg(model_cfg)
    return model_cfg


def _openpi_use_rlt(model_cfg: DictConfig) -> bool:
    openpi_cfg = model_cfg.get("openpi", None)
    if openpi_cfg is None:
        return False
    return bool(openpi_cfg.get("use_rlt", False))


def _verify_openpi_rlt_conversion(
    model,
    model_cfg: DictConfig,
    checkpoint_state_dict: Mapping,
    missing_keys: list[str],
) -> None:
    if str(model_cfg.get("model_type", "")) != SupportedModel.OPENPI.value:
        return
    if not _openpi_use_rlt(model_cfg):
        return

    ckpt_keys = list(_normalize_state_dict_keys(dict(checkpoint_state_dict)).keys())
    ckpt_rlt_keys = [key for key in ckpt_keys if key.startswith("rlt_module.")]
    if not ckpt_rlt_keys:
        raise ValueError(
            "OpenPI use_rlt=True but checkpoint has no rlt_module.* weights. "
            "Train Stage1 with use_rlt enabled before converting."
        )

    missing_rlt = [key for key in missing_keys if key.startswith("rlt_module.")]
    if missing_rlt:
        raise ValueError(
            "Failed to load RLT transformer weights into the OpenPI model. "
            f"Missing keys (first 10): {missing_rlt[:10]}"
        )

    if not hasattr(model, "rlt_module"):
        raise ValueError(
            "OpenPI use_rlt=True but converted model has no rlt_module submodule. "
            "Check actor.model.openpi in the training config."
        )

    saved_rlt_keys = [
        key for key in model.state_dict().keys() if key.startswith("rlt_module.")
    ]
    if not saved_rlt_keys:
        raise ValueError(
            "Converted OpenPI model state_dict has no rlt_module.* tensors to save."
        )


def _extract_state_dict(checkpoint) -> Mapping:
    """Accept direct state_dict files and common nested checkpoint layouts."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError(
            f"Expected a mapping checkpoint/state_dict, got {type(checkpoint).__name__}"
        )

    candidates = [
        ("fsdp_checkpoint", "model"),
        ("state_dict",),
        ("model_state_dict",),
        ("model",),
        ("module",),
    ]
    for path in candidates:
        current = checkpoint
        for key in path:
            if not isinstance(current, Mapping) or key not in current:
                break
            current = current[key]
        else:
            if isinstance(current, Mapping) and any(
                torch.is_tensor(v) for v in current.values()
            ):
                return current

    if any(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint

    raise KeyError(
        "Could not locate tensor weights in checkpoint. Expected a direct state_dict "
        "or one of: fsdp_checkpoint.model, state_dict, model_state_dict, model, module."
    )


def _normalize_state_dict_keys(state_dict: Mapping) -> dict:
    normalized = {}
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue

        name = key
        for prefix in ("_orig_mod.", "module."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        name = name.replace(".base_layer.", ".")
        normalized[name] = value
    return normalized


def _is_hf_pretrained_model(model) -> bool:
    from transformers import PreTrainedModel

    return isinstance(model, PreTrainedModel)


def _is_registered_model_type(model_cfg: DictConfig) -> bool:
    model_type = model_cfg.get("model_type", None)
    return bool(model_type) and str(model_type) in SupportedModel.models


def _load_checkpoint_state_dict(
    model,
    model_dict: Mapping,
    *,
    strict: bool = True,
    preserve_dtypes: bool = False,
):
    """Load checkpoint tensors into ``model``, preserving per-tensor dtypes on HF fallback."""
    if preserve_dtypes and _is_hf_pretrained_model(model):
        # Assign tensors directly so mixed-dtype checkpoints (e.g. BF16 weights
        # alongside FP32 norms) keep their exact dtypes regardless of skeleton
        # precision, then re-tie embeddings before export.
        missing_keys, unexpected_keys = model.load_state_dict(
            model_dict, strict=strict, assign=True
        )
        # PreTrainedModel.tie_weights() inspects both top-level and composite
        # sub-configs (e.g. text_config.tie_word_embeddings) and is a no-op
        # when weights are untied.
        model.tie_weights()
        return missing_keys, unexpected_keys
    return model.load_state_dict(model_dict, strict=strict)


def _save_hf_checkpoint(
    model,
    model_cfg: DictConfig,
    cfg: DictConfig,
    save_path: str,
    *,
    use_hf_save_pretrained: bool | None = None,
) -> None:
    save_dtype = resolve_save_torch_dtype(cfg.convertor.get("torch_dtype", None))
    if save_dtype is not None:
        print(f"Saving weights with torch_dtype={save_dtype}")
        model = model.to(dtype=save_dtype)

    model_save_helper_func = get_model_save_helper(model_cfg.get("model_type", None))
    helper_kwargs: dict = {"model": model}
    if save_dtype is not None:
        helper_kwargs["save_torch_dtype"] = save_dtype
        helper_kwargs["save_torch_dtype_str"] = torch_dtype_to_hf_str(save_dtype)

    if model_cfg.get("is_lora", False):
        if cfg.convertor.merge_lora_weighs:
            copy_model_config_and_code(
                model_path=model_cfg.model_path, save_path=save_path
            )
            model = model.merge_and_unload()
            if save_dtype is not None:
                model = model.to(dtype=save_dtype)
            model.save_pretrained(save_path, safe_serialization=True)

            model_state_dict = model.state_dict()
            if model_save_helper_func is not None:
                model_save_helper_func(
                    model_state_dict, model_cfg, save_path, **helper_kwargs
                )

        else:
            copy_model_config_and_code(
                model_path=model_cfg.model_path, save_path=save_path
            )
            save_path = os.path.join(save_path, "lora_adapter")
            model.save_pretrained(save_path, safe_serialization=True)
    else:
        copy_model_config_and_code(model_path=model_cfg.model_path, save_path=save_path)
        should_use_hf_save = (
            not _is_registered_model_type(model_cfg)
            if use_hf_save_pretrained is None
            else use_hf_save_pretrained
        )
        if (
            should_use_hf_save
            and model_save_helper_func is None
            and _is_hf_pretrained_model(model)
        ):
            # Remove any stale shard index copied from model_path before HF
            # save_pretrained writes either single-file or newly sharded weights,
            # and let save_pretrained deduplicate tied embeddings cleanly.
            stale_index = os.path.join(save_path, "model.safetensors.index.json")
            if os.path.exists(stale_index):
                os.remove(stale_index)
            if save_dtype is not None:
                model.config.torch_dtype = torch_dtype_to_hf_str(save_dtype)
            model.save_pretrained(save_path, safe_serialization=True)
        else:
            model_state_dict = model.state_dict()
            save_state_dict_sharded_safetensors(
                state_dict=model_state_dict,
                out_dir=save_path,
                dtype=save_dtype,
            )

            if model_save_helper_func is not None:
                model_save_helper_func(
                    model_state_dict, model_cfg, save_path, **helper_kwargs
                )


def _build_model_for_conversion(model_cfg: DictConfig) -> tuple[object, bool]:
    """Build the model skeleton for FSDP-to-HF conversion and report HF fallback usage."""
    if model_cfg.get("model_type", None) is not None:
        model = get_model(model_cfg)
        if model is not None:
            return model, False

    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None
    try:
        from transformers import AutoModelForVision2Seq
    except ImportError:
        AutoModelForVision2Seq = None

    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
    hf_config = AutoConfig.from_pretrained(
        model_cfg.model_path, trust_remote_code=trust_remote_code
    )
    auto_map = getattr(hf_config, "auto_map", None) or {}
    if AutoModelForImageTextToText is not None and (
        type(hf_config) in AutoModelForImageTextToText._model_mapping.keys()
        or "AutoModelForImageTextToText" in auto_map
    ):
        auto_model_cls = AutoModelForImageTextToText
    elif AutoModelForVision2Seq is not None and (
        type(hf_config) in AutoModelForVision2Seq._model_mapping.keys()
        or "AutoModelForVision2Seq" in auto_map
    ):
        auto_model_cls = AutoModelForVision2Seq
    else:
        auto_model_cls = AutoModelForCausalLM

    # Keep the skeleton lightweight in actor.model.precision; _load_checkpoint_state_dict
    # uses assign=True on this fallback path so mixed-dtype checkpoint tensors keep
    # their exact dtypes without doubling peak CPU RAM on large models.
    dtype = resolve_save_torch_dtype(model_cfg.get("precision", None))
    return (
        auto_model_cls.from_config(
            hf_config,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        ),
        True,
    )


def _load_model_for_conversion(model_cfg: DictConfig):
    """Build the model skeleton for FSDP-to-HF conversion, falling back to HF AutoModel."""
    model, _ = _build_model_for_conversion(model_cfg)
    return model


@hydra.main(
    version_base="1.1", config_path="config", config_name="fsdp_model_convertor"
)
def main(cfg) -> None:
    load_user_extension_module()
    model_cfg = _prepare_model_cfg(_resolve_model_cfg(cfg))
    model, used_hf_fallback = _build_model_for_conversion(model_cfg)

    checkpoint = torch.load(cfg.convertor.ckpt_path, map_location="cpu")
    model_dict = _normalize_state_dict_keys(_extract_state_dict(checkpoint))
    strict_load = cfg.convertor.get("strict_load", True)
    missing_keys, unexpected_keys = _load_checkpoint_state_dict(
        model,
        model_dict,
        strict=strict_load,
        preserve_dtypes=used_hf_fallback,
    )
    if missing_keys or unexpected_keys:
        print(
            "Loaded checkpoint with "
            f"{len(missing_keys)} missing keys and {len(unexpected_keys)} unexpected keys."
        )
        if missing_keys:
            print(f"First missing keys: {missing_keys[:20]}")
        if unexpected_keys:
            print(f"First unexpected keys: {unexpected_keys[:20]}")

    _verify_openpi_rlt_conversion(model, model_cfg, model_dict, missing_keys)

    _save_hf_checkpoint(
        model,
        model_cfg,
        cfg,
        cfg.convertor.save_path,
        use_hf_save_pretrained=used_hf_fallback,
    )

    print(f"Saved checkpoint to {cfg.convertor.save_path}")


if __name__ == "__main__":
    main()

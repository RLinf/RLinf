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

import importlib.util

import torch
from omegaconf import DictConfig

from rlinf.utils.logging import get_logger

from .musa_patches import apply_musa_patches, restore_musa_patches
from .npu_patches import apply_npu_patches, restore_npu_patches

logger = get_logger()


def apply_sdpa_fallback(patcher) -> dict | None:
    """Redirect GR00T N1.5 Eagle2 attention to PyTorch SDPA when flash_attn is absent.

    Isaac-GR00T N1.5's Eagle2 backbone imports ``flash_attn`` unconditionally in
    ``radio_model.py`` (unused by the SigLIP vision encoder) and requests
    ``flash_attention_2`` on both the Eagle config and ``SiglipVisionModel``.
    Returns restore state when the fallback is installed, or ``None`` when
    ``flash_attn`` is already available.
    """
    from transformers import AutoConfig, SiglipVisionModel
    from transformers.utils import is_flash_attn_2_available

    if (
        is_flash_attn_2_available()
        or importlib.util.find_spec("flash_attn") is not None
    ):
        return None

    logger.warning(
        "flash_attn is unavailable; loading GR00T N1.5 Eagle backbone with sdpa."
    )
    patcher.skip_import("flash_attn")

    original_from_pretrained_descriptor = AutoConfig.__dict__["from_pretrained"]
    original_from_pretrained = AutoConfig.from_pretrained
    original_siglip_init = SiglipVisionModel.__init__

    def _from_pretrained_with_sdpa(cls, *args, **kwargs):
        config = original_from_pretrained(*args, **kwargs)
        if getattr(config, "model_type", None) == "eagle_2_5_vl":
            patcher.clear_stub_import("flash_attn")
            for subconfig in (config, config.text_config, config.vision_config):
                if subconfig is not None:
                    subconfig._attn_implementation = "sdpa"
        return config

    def _siglip_init_with_sdpa(self, config, *args, **kwargs):
        if getattr(config, "_attn_implementation", None) == "flash_attention_2":
            config._attn_implementation = "sdpa"
        return original_siglip_init(self, config, *args, **kwargs)

    AutoConfig.from_pretrained = classmethod(_from_pretrained_with_sdpa)
    SiglipVisionModel.__init__ = _siglip_init_with_sdpa

    return {
        "autoconfig_from_pretrained": original_from_pretrained_descriptor,
        "siglip_init": original_siglip_init,
    }


def restore_sdpa_fallback(patcher, state: dict | None) -> None:
    """Undo process-global patches installed by :func:`apply_sdpa_fallback`."""
    if state is None:
        return

    from transformers import AutoConfig, SiglipVisionModel

    AutoConfig.from_pretrained = state["autoconfig_from_pretrained"]
    SiglipVisionModel.__init__ = state["siglip_init"]
    patcher.clear_stub_import("flash_attn")


def get_model(cfg: DictConfig, torch_dtype=torch.bfloat16):
    from pathlib import Path

    from rlinf.utils.patcher import Patcher

    Patcher.clear()
    Patcher.add_patch(
        "gr00t.data.embodiment_tags.EmbodimentTag",
        "rlinf.models.embodiment.gr00t.embodiment_tags.EmbodimentTag",
    )
    Patcher.add_patch(
        "gr00t.data.embodiment_tags.EMBODIMENT_TAG_MAPPING",
        "rlinf.models.embodiment.gr00t.embodiment_tags.EMBODIMENT_TAG_MAPPING",
    )

    # Register the accelerator-specific patches (each a no-op off its own
    # platform) before applying, and restore the process-global ones once model
    # construction finishes.
    npu_patch_state = apply_npu_patches(Patcher)
    musa_patch_state = apply_musa_patches(Patcher)
    sdpa_fallback_state = (
        apply_sdpa_fallback(Patcher)
        if npu_patch_state is None and musa_patch_state is None
        else None
    )
    try:
        Patcher.apply()
        from gr00t.experiment.data_config import load_data_config

        from rlinf.models.embodiment.gr00t.gr00t_n1d5.gr00t_action_model import (
            GR00T_N1_5_ForRLActionPrediction,
        )
        from rlinf.models.embodiment.gr00t.utils import replace_dropout_with_identity

        if (
            cfg.embodiment_tag == "libero_franka"
            or cfg.embodiment_tag == "isaaclab_franka"
        ):
            data_config = load_data_config(
                "rlinf.models.embodiment.gr00t.gr00t_n1d5.modality_config:LiberoFrankaDataConfig"
            )
        elif cfg.embodiment_tag == "maniskill_widowx":
            data_config = load_data_config(
                "rlinf.models.embodiment.gr00t.gr00t_n1d5.modality_config:ManiskillWidowXDataConfig"
            )
        else:
            raise ValueError(f"Invalid embodiment tag: {cfg.embodiment_tag}")
        modality_config = data_config.modality_config()
        modality_transform = data_config.transform()

        # The transformer registration is done in gr00t/model/gr00t_n1.py
        model_path = Path(cfg.model_path)
        if not model_path.exists():
            # raise error or it triggers auto download from hf(It's cool but we don't have internet connection.)
            raise FileNotFoundError(f"Model path does not exist: {model_path}")

        model = GR00T_N1_5_ForRLActionPrediction.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            embodiment_tag=cfg.embodiment_tag,  # This tag determines the state encoder and action head to use
            modality_config=modality_config,
            modality_transform=modality_transform,
            denoising_steps=cfg.denoising_steps,
            output_action_chunks=cfg.num_action_chunks,
            obs_converter_type=cfg.obs_converter_type,  # TODO(lx): unify the embodiment data format and obs converter
            tune_visual=False,
            tune_llm=False,
            rl_head_config=cfg.rl_head_config,
        )
    finally:
        restore_sdpa_fallback(Patcher, sdpa_fallback_state)
        restore_npu_patches(Patcher, npu_patch_state)
        restore_musa_patches(Patcher, musa_patch_state)

    model.to(torch_dtype)
    if cfg.rl_head_config.add_value_head:
        # reinitialize the value head after model loading, or there are nan values in the value head after model loading.
        model.action_head.value_head._init_weights()

    if cfg.rl_head_config.disable_dropout:
        replace_dropout_with_identity(model)

    return model

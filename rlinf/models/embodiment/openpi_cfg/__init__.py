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

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

from omegaconf import DictConfig, OmegaConf

from rlinf.config import torch_dtype_from_precision
from rlinf.models.embodiment.openpi import (
    _apply_openpi_param_dtypes,
    _pi0_dtype_name,
    _resolve_data_kwargs,
)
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
from rlinf.utils.logging import get_logger

logger = get_logger()


def get_model(cfg: DictConfig, torch_dtype: Any = None):
    """Build an OpenPI PyTorch CFG model from ``actor.model`` config."""
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        apply_openpi_model_overrides,
        build_openpi_transforms,
        extract_openpi_model_overrides,
    )
    from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import (
        OpenPi0Config,
        OpenPi0ForCFGActionPrediction,
    )

    model_cfg = cfg.openpi
    set_torch_compile(
        bool(OmegaConf.select(model_cfg, "torch_compile", default=True))
        and inductor_available()
    )

    config_name = str(OmegaConf.select(model_cfg, "config_name", default="") or "")
    if not config_name:
        raise ValueError("actor.model.openpi.config_name is required for cfg_model.")

    data_kwargs = _resolve_data_kwargs(cfg)
    actor_train_config = get_openpi_config(
        config_name,
        model_path=str(cfg.model_path),
        data_kwargs=data_kwargs,
    )
    model_overrides = extract_openpi_model_overrides(model_cfg)
    upstream_model_config = apply_openpi_model_overrides(
        actor_train_config.model, model_overrides
    )

    target_dtype = (
        torch_dtype
        if torch_dtype is not None
        else torch_dtype_from_precision(cfg.precision)
    )
    embed_precision = OmegaConf.select(model_cfg, "embed_dtype", default=None)
    embed_dtype = (
        target_dtype
        if embed_precision is None
        else torch_dtype_from_precision(embed_precision)
    )

    valid_fields = {f.name for f in dataclasses.fields(OpenPi0Config)}
    config_kwargs = {
        key: val
        for key, val in vars(upstream_model_config).items()
        if key in valid_fields
    }
    config_kwargs["dtype"] = _pi0_dtype_name(embed_dtype)
    config_kwargs["pytorch_numerics"] = bool(
        OmegaConf.select(model_cfg, "pytorch_numerics", default=False)
    )

    override_dict = (
        OmegaConf.to_container(model_cfg, resolve=True)
        if isinstance(model_cfg, DictConfig)
        else dict(model_cfg)
    )
    managed_keys = {"dtype", "max_token_len", "discrete_state_input"}
    for key, val in override_dict.items():
        if val is None or key in managed_keys:
            continue
        if key in valid_fields:
            config_kwargs[key] = val
        elif key == "model_action_dim" and override_dict.get("action_dim") is None:
            config_kwargs["action_dim"] = int(val)

    actor_model_config = OpenPi0Config(**config_kwargs)

    model_path = pathlib.Path(cfg.model_path).expanduser()
    safetensors_path = resolve_model_safetensors(model_path)
    full_weights_path = resolve_full_weights(model_path)
    if safetensors_path is None and full_weights_path is None:
        raise FileNotFoundError(
            "openpi_cfg checkpoint not found. Expected either "
            f"{model_path}/model.safetensors, "
            f"{model_path}/model.safetensors.index.json, or one of "
            f"{[str(model_path / rel) for rel in FULL_WEIGHTS_CANDIDATES]}."
        )
    if full_weights_path is not None and safetensors_path is not None:
        logger.warning(
            "openpi_cfg: both %s and %s exist; loading full_weights (RLinf "
            "resume) and ignoring the safetensors checkpoint.",
            full_weights_path,
            safetensors_path,
        )

    model = OpenPi0ForCFGActionPrediction(actor_model_config)
    if full_weights_path is not None:
        load_full_weights(model, full_weights_path, expect_rlt=False)
    elif safetensors_path is not None:
        load_base_safetensors(model, safetensors_path)

    if actor_model_config.train_expert_only:
        frozen = model.freeze_vlm()
        logger.info(
            "openpi_cfg: train_expert_only=True; froze %d parameter tensors "
            "(SigLIP + gemma expert-0) after weight load",
            frozen,
        )

    _apply_openpi_param_dtypes(model, target_dtype)

    input_transforms, output_transforms = build_openpi_transforms(
        str(model_path),
        config_name,
        data_kwargs=data_kwargs,
        model_overrides=model_overrides,
    )
    model.setup_wrappers(
        transforms=input_transforms,
        output_transforms=output_transforms,
    )

    return model

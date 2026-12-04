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

from __future__ import annotations

import logging
import os
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from rlinf.models.embodiment.openpi.checkpoint import (
    load_base_safetensors,
    load_full_weights,
    resolve_full_weights,
    resolve_model_safetensors,
)
from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
from rlinf.models.embodiment.openpi.dataconfig.base import (
    TrainConfig,
    load_norm_stats,
)
from rlinf.models.embodiment.openpi.modules import model as _model
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.transforms import core as _transforms
from rlinf.models.embodiment.openpi.transforms import download
from rlinf.models.embodiment.openpi.transforms import normalize as _normalize


def setup_logger(exp_name, log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{exp_name}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[logging.FileHandler(log_file, mode="w"), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger(__name__)
    return logger


def _copy_containers(value: Any) -> Any:
    """Recursively copy nested mappings so transforms cannot mutate caller dicts."""
    if isinstance(value, Mapping):
        return {k: _copy_containers(v) for k, v in value.items()}
    return value


def _to_batched_tensor(value: Any, device: str) -> Any:
    if isinstance(value, dict):
        return {k: _to_batched_tensor(v, device) for k, v in value.items()}
    if isinstance(value, torch.Tensor):
        return value.unsqueeze(0).to(device=device)
    if isinstance(value, np.ndarray):
        return (
            torch.as_tensor(np.ascontiguousarray(value)).unsqueeze(0).to(device=device)
        )
    if isinstance(value, (bool, np.bool_)):
        return torch.tensor([bool(value)], dtype=torch.bool, device=device)
    return value


class StandaloneOpenPIPolicy:
    """Lightweight inference wrapper around RLinf's built-in ``Pi0`` model."""

    def __init__(
        self,
        model: Pi0,
        *,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
    ) -> None:
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = dict(sample_kwargs or {})
        self._metadata = dict(metadata or {})
        self._device = pytorch_device

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def reset(self) -> None:
        """Reset episode state (no-op for stateless Pi0/Pi0.5 policies)."""

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        inputs = self._input_transform(_copy_containers(obs))
        batched = _to_batched_tensor(inputs, self._device)
        observation = _model.Observation.from_dict(batched)
        with torch.inference_mode():
            actions = self._model.sample_actions(observation, **self._sample_kwargs)
        outputs = {
            "state": np.asarray(inputs["state"]),
            "actions": actions[0].to(dtype=torch.float32).cpu().numpy(),
        }
        return self._output_transform(outputs)


def load_pytorch(train_config: TrainConfig, checkpoint_dir: pathlib.Path | str) -> Pi0:
    model = Pi0(config=train_config.model)
    full_weights_path = resolve_full_weights(checkpoint_dir)
    safetensors_path = resolve_model_safetensors(checkpoint_dir)
    if full_weights_path is not None:
        load_full_weights(model, full_weights_path, expect_rlt=False)
    elif safetensors_path is not None:
        load_base_safetensors(model, safetensors_path)
    else:
        raise FileNotFoundError(
            f"No PyTorch OpenPI checkpoint (model.safetensors or full_weights.pt) "
            f"found under {checkpoint_dir}."
        )
    return model


def create_trained_policy(
    train_config: TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: _transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, _normalize.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> StandaloneOpenPIPolicy:
    """Create a standalone policy from a trained PyTorch OpenPI checkpoint."""
    repack_transforms = repack_transforms or _transforms.Group()
    checkpoint_path = download.maybe_download(str(checkpoint_dir))

    if pytorch_device is None:
        if torch.cuda.is_available():
            pytorch_device = "cuda"
        elif hasattr(torch, "npu") and torch.npu.is_available():
            pytorch_device = "npu"
        else:
            pytorch_device = "cpu"

    logging.info("Loading model...")
    model = load_pytorch(train_config, checkpoint_path)
    model.to_bfloat16_for_selected_params("bfloat16")
    model.to(device=pytorch_device)
    model.eval()

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        stats_root = (
            checkpoint_path.parent if checkpoint_path.is_file() else checkpoint_path
        )
        if (stats_root / "norm_stats.json").is_file():
            norm_stats = _normalize.load(stats_root)
        else:
            if data_config.asset_id is None:
                raise ValueError("Asset id is required to load norm stats.")
            norm_stats = load_norm_stats(stats_root, data_config.asset_id)

    return StandaloneOpenPIPolicy(
        model,
        transforms=[
            *repack_transforms.inputs,
            _transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            _transforms.Normalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            _transforms.Unnormalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        pytorch_device=pytorch_device,
    )


def setup_policy(args) -> StandaloneOpenPIPolicy:
    config = get_openpi_config(args.config_name)
    policy = create_trained_policy(
        config,
        args.pretrained_path,
        sample_kwargs={"num_steps": args.num_steps},
    )
    return policy

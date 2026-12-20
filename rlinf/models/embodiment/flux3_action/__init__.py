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

"""Build the native Flux Action policy for FSDP2, HF rollout and evaluation."""

from __future__ import annotations

import torch
from omegaconf import DictConfig

from rlinf.models.embodiment.flux3_action.policy import Flux3ActionPolicy


def get_model(
    cfg: DictConfig, torch_dtype: torch.dtype | None = None
) -> Flux3ActionPolicy:
    """Load unquantized native weights on CPU and preserve their module hierarchy."""
    model_path = cfg.get("model_path")
    if not model_path:
        raise ValueError("Flux3 requires model_path to name a native policy package")
    checkpoint_format = str(cfg.get("checkpoint_format", "native"))
    if checkpoint_format != "native":
        raise ValueError(
            f"Flux3 supports checkpoint_format='native' only, got {checkpoint_format!r}"
        )
    from flux_action.models.transformer import JointSingleSeq

    from rlinf.models.embodiment.flux3_action.checkpoint import load_flux3_checkpoint

    native = load_flux3_checkpoint(
        str(model_path),
        device="cpu",
        revision=cfg.get("revision"),
        subfolder=cfg.get("subfolder"),
    )
    if not isinstance(native.dit, JointSingleSeq):
        raise ValueError(
            "Flux3 RLinf training and weight sync require JointSingleSeq; "
            f"got {type(native.dit).__name__}. Do not prepare the inference-only backend."
        )
    eval_steps = cfg.get("num_inference_steps")
    if eval_steps is not None:
        if int(eval_steps) < 1:
            raise ValueError(
                f"Flux3 num_inference_steps must be positive, got {eval_steps}"
            )
        native.config.num_inference_steps = int(eval_steps)
    native.set_compute_dtype(torch_dtype)
    return Flux3ActionPolicy(
        native,
        model_cfg=cfg,
        nft_num_steps=int(cfg.get("nft_num_steps", 4)),
        noise_level=float(cfg.get("noise_level", 0.5)),
    )


__all__ = ["Flux3ActionPolicy", "get_model"]

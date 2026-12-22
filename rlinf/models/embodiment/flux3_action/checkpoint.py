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

"""Strict loading of native Flux Action policy packages."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_flux3_checkpoint(
    model_path: str,
    *,
    device: str = "cpu",
    revision: str | None = None,
    subfolder: str | None = None,
    video_vae: Any = None,
    text_encoder: Any = None,
):
    """Load a native directory or Hub snapshot with the upstream strict loader."""
    path = Path(model_path).expanduser()
    if path.is_file():
        raise ValueError(
            "Flux3 model_path must be a native policy directory or Hugging Face repo ID, "
            f"got file {model_path!r}. Restore RLinf model_state_dict/full_weights.pt "
            "through runner.ckpt_path instead."
        )
    from flux_action.policy import FluxActionPolicy

    try:
        policy = FluxActionPolicy.from_pretrained(
            model_path,
            video_vae=video_vae,
            text_encoder=text_encoder,
            device=device,
            revision=revision,
            subfolder=subfolder,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to load Flux3 native checkpoint "
            f"{model_path!r} (revision={revision!r}, subfolder={subfolder!r}). "
            "The upstream loader validates the manifest, checksums, missing/unexpected "
            "keys and tensor shapes; its error is preserved below."
        ) from exc
    if policy.config.quantization is not None:
        raise ValueError(
            "Flux3 RLinf SFT/NFT requires unquantized JointSingleSeq weights; "
            f"got quantization={policy.config.quantization!r}. FP8 inference is not supported."
        )
    return policy

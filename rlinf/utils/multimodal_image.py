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

"""SGLang image processor registration without importing SGLang."""

import json
import os
from pathlib import Path

from omegaconf import DictConfig

EXTERNAL_MM_PROCESSOR_PACKAGE = "rlinf.hybrid_engines.sglang.multimodal.processors"
MIN_MULTIMODAL_SGLANG_VERSION = "0.5.12.post1"
_ALIGNED_ARCHITECTURES = {
    "qwen3_vl": (
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
    ),
    "qwen3_vl_moe": ("Qwen3VLMoeForConditionalGeneration",),
    "qwen3_5": (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    ),
}
SUPPORTED_ALIGNED_VLM_ARCHITECTURES = frozenset().union(
    *_ALIGNED_ARCHITECTURES.values()
)


def visual_placeholder_ids(rollout: DictConfig) -> frozenset[int]:
    """Read the Qwen feature placeholders once, without loading a tokenizer."""
    model = rollout.get("model")
    if not model or model.get("model_type") not in _ALIGNED_ARCHITECTURES:
        return frozenset()
    path = model.model_path
    aligned = (rollout.get("sglang") or {}).get("align_multimodal_inputs", False)
    if not aligned and not (Path(path) / "config.json").is_file():
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

        try:
            cached = hf_hub_download(path, "config.json", local_files_only=True)
        except (HFValidationError, LocalEntryNotFoundError):
            return frozenset()
        path = Path(cached).parent

    from transformers import PretrainedConfig

    config, _ = PretrainedConfig.get_config_dict(path)
    return frozenset(
        config[key]
        for key in ("image_token_id", "video_token_id")
        if config.get(key) is not None
    )


def validate_aligned_model(
    model_type: str, model_path: str, actor_model_path: str | None = None
) -> None:
    """Check the rollout model and any local checkpoint metadata without downloading it."""
    supported = _ALIGNED_ARCHITECTURES.get(model_type)
    if not supported:
        raise ValueError(
            "rollout.sglang.align_multimodal_inputs requires Qwen3-VL or Qwen3.5, "
            f"got rollout.model.model_type={model_type!r}."
        )

    config = Path(model_path) / "config.json"
    if config.is_file():
        with config.open() as f:
            architectures = json.load(f).get("architectures")
        if not isinstance(architectures, list) or not any(
            arch in supported for arch in architectures
        ):
            raise ValueError(
                f"rollout.sglang.align_multimodal_inputs with {model_type!r} "
                f"requires one of {supported}, got architectures={architectures!r} "
                f"in {config}."
            )

    if not actor_model_path or actor_model_path == model_path:
        return
    if not (Path(model_path).is_dir() and Path(actor_model_path).is_dir()):
        return

    # Compare resolved defaults, including checkpoints saved in different HF formats.
    from transformers import AutoImageProcessor

    rollout, actor = (
        AutoImageProcessor.from_pretrained(path, local_files_only=True).to_dict()
        for path in (model_path, actor_model_path)
    )
    for key in (
        "image_processor_type",
        "do_resize",
        "size",
        "resample",
        "do_convert_rgb",
        "do_rescale",
        "rescale_factor",
        "do_normalize",
        "image_mean",
        "image_std",
        "patch_size",
        "temporal_patch_size",
        "merge_size",
    ):
        if rollout.get(key) != actor.get(key):
            raise ValueError(
                f"Image processor {key} differs between rollout ({rollout.get(key)}) "
                f"and actor ({actor.get(key)}). Use matching image preprocessing settings."
            )


def ensure_multimodal_processor_env(
    sglang_version: object, *, in_process: bool = True
) -> None:
    """Validate SGLang version and register the RLinf multimodal processor package.

    Args:
        sglang_version: Installed SGLang version string or object.
        in_process: Register in this process. HTTP servers get their own environment.
    """
    from packaging.version import parse

    if parse(str(sglang_version)) < parse(MIN_MULTIMODAL_SGLANG_VERSION):
        raise ValueError(
            f"Aligned multimodal rollouts require SGLang >= {MIN_MULTIMODAL_SGLANG_VERSION}, "
            f"got {sglang_version}."
        )
    key = "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"
    current = os.environ.get(key)
    if current is not None and current != EXTERNAL_MM_PROCESSOR_PACKAGE:
        raise ValueError(
            f"{key} is set to {current!r}, "
            f"but aligned multimodal rollouts require {EXTERNAL_MM_PROCESSOR_PACKAGE!r}."
        )
    if in_process:
        os.environ[key] = EXTERNAL_MM_PROCESSOR_PACKAGE

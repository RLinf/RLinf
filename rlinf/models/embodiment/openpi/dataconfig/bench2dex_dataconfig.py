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

import dataclasses
from pathlib import Path

import openpi.models.model as model
import openpi.transforms as transforms
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory

from rlinf.models.embodiment.openpi.policies.bench2dex_policy import (
    Bench2DexInputs,
    Bench2DexNormalize,
    Bench2DexOutputs,
    Bench2DexUnnormalize,
)


@dataclasses.dataclass(frozen=True)
class Bench2DexDataConfig(DataConfigFactory):
    """Use checkpoint quantiles and dimensions supplied by the model factory."""

    action_dim: int | None = dataclasses.field(
        default=None, metadata={"bind_env_action_dim": True}
    )

    def create(
        self, assets_dirs: Path, model_config: model.BaseModelConfig
    ) -> DataConfig:
        base = self.create_base_config(assets_dirs, model_config)
        if base.norm_stats is None:
            raise ValueError("Bench2Dex requires the checkpoint's norm_stats.json")
        for key in ("state", "actions"):
            if key not in base.norm_stats:
                raise ValueError(
                    f"Bench2Dex norm_stats.json is missing required key {key!r}"
                )
        action_dim = self.action_dim
        if action_dim is None:
            inferred_actions = len(base.norm_stats["actions"].mean)
            inferred_state = len(base.norm_stats["state"].mean)
            if inferred_actions != inferred_state:
                raise ValueError(
                    f"Bench2Dex norm_stats state/actions widths differ ({inferred_state} vs {inferred_actions}); "
                    "pass action_dim explicitly."
                )
            action_dim = inferred_actions
            if action_dim > model_config.action_dim:
                model_config = dataclasses.replace(model_config, action_dim=action_dim)
        if not 0 < action_dim <= model_config.action_dim:
            raise ValueError(
                f"Expected 0 < Bench2Dex action_dim <= {model_config.action_dim}, got {action_dim}"
            )
        allowed_widths = (action_dim, model_config.action_dim)
        for key in ("state", "actions"):
            stats = base.norm_stats[key]
            if len(stats.mean) not in allowed_widths:
                raise ValueError(
                    f"{key} norm width {len(stats.mean)} does not match environment/model dimensions"
                )
            if stats.q01 is None or stats.q99 is None:
                raise ValueError(f"Bench2Dex {key} normalization requires q01 and q99")
            if (
                len(stats.q01) not in allowed_widths
                or len(stats.q99) not in allowed_widths
                or len(stats.q01) != len(stats.q99)
            ):
                raise ValueError(
                    f"{key} quantile norm widths ({len(stats.q01)}, {len(stats.q99)}) "
                    "do not match environment/model dimensions"
                )
        model_transforms = ModelTransformFactory()(model_config)
        # Normalize real joints with either D- or M-wide checkpoint stats, then
        # pad once before tokenizing state. Padding coordinates stay zero.
        model_transforms = dataclasses.replace(
            model_transforms,
            inputs=[
                transforms.PadStatesAndActions(model_config.action_dim),
                *[
                    transform
                    for transform in model_transforms.inputs
                    if not isinstance(transform, transforms.PadStatesAndActions)
                ],
            ],
        )
        # Expose empty norm_stats (not None) because Bench2DexNormalize/Unnormalize
        # in data_transforms already own normalization: an empty dict makes
        # external Normalize/Unnormalize passes a no-op without triggering
        # checkpoint fallback reloads in callers that treat None as missing.
        return dataclasses.replace(
            base,
            norm_stats={},
            use_quantile_norm=True,
            data_transforms=transforms.Group(
                inputs=[
                    Bench2DexInputs(action_dim),
                    Bench2DexNormalize(base.norm_stats, use_quantiles=True),
                ],
                outputs=[
                    Bench2DexUnnormalize(base.norm_stats, use_quantiles=True),
                    Bench2DexOutputs(action_dim),
                ],
            ),
            model_transforms=model_transforms,
        )

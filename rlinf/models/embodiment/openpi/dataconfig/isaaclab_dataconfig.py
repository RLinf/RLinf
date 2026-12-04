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
import pathlib

from typing_extensions import override

from rlinf.models.embodiment.openpi.dataconfig.base import (
    DataConfig,
    DataConfigFactory,
    ModelTransformFactory,
)
from rlinf.models.embodiment.openpi.modules import model as _model
from rlinf.models.embodiment.openpi.policies import isaaclab_policy
from rlinf.models.embodiment.openpi.transforms import core as _transforms


@dataclasses.dataclass(frozen=True)
class LeRobotIsaacLabStackCubeDataConfig(DataConfigFactory):
    """OpenPI data config aligned with stack-cube fine-tuning recipe."""

    default_prompt: str | None = (
        "Stack the red block on the blue block, then stack the green block on the red block"
    )

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "observation.images.front",
                        "observation/wrist_image": "observation.images.wrist",
                        "observation/state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[isaaclab_policy.IsaacLabInputs(model_type=model_config.model_type)],
            outputs=[isaaclab_policy.IsaacLabOutputs()],
        )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(
            model_config
        )

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("action",),
        )

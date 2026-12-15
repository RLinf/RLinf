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
import dataclasses
import pathlib

from typing_extensions import Dict, Union, override

from rlinf.models.embodiment.openpi.dataconfig.base import (
    DataConfig,
    DataConfigFactory,
    ModelTransformFactory,
)
from rlinf.models.embodiment.openpi.modules import model as _model
from rlinf.models.embodiment.openpi.policies import robocasa_policy
from rlinf.models.embodiment.openpi.transforms import core as _transforms


@dataclasses.dataclass(frozen=True)
class LeRobotRobocasaDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    action_space: Union[str, Dict] = "12d"
    state_space: Union[str, Dict] = "25d"
    image_space: Union[str, Dict] = "2views"
    extra_delta_transform: bool = False  # TODO

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.

        # FIXME: repack_transform is not used in RLinf, neither RL nor SFT;
        # an empty repack_transform is used to wrap the model.
        # these keys are features in LerobotDataset, so you can use it to make SFT right.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "image_left": "image_left",
                        "image_right": "image_right",
                        "wrist_image": "wrist_image",
                        "state": "state",
                        "actions": "actions",
                        "task_index": "task_index",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `robocasa.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.

        data_transforms = _transforms.Group(
            inputs=[
                robocasa_policy.RobocasaInputs(
                    action_space=self.action_space,
                    state_space=self.state_space,
                    image_space=self.image_space,
                    model_type=model_config.model_type,
                )
            ],
            outputs=[robocasa_policy.RobocasaOutputs(action_space=self.action_space)],
        )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )

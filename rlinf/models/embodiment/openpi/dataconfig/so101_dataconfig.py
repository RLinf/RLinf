# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

import dataclasses
import pathlib

from typing_extensions import override

from rlinf.models.embodiment.openpi.dataconfig.base import (
    DataConfig,
    DataConfigFactory,
    ModelTransformFactory,
)
from rlinf.models.embodiment.openpi.modules import model as _model
from rlinf.models.embodiment.openpi.policies import so101_policy
from rlinf.models.embodiment.openpi.transforms import core as _transforms


@dataclasses.dataclass(frozen=True)
class SO101JointDataConfig(DataConfigFactory):
    """OpenPI data transforms for six-dimensional SO-101 joint control."""

    default_prompt: str | None = None

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/state": "state",
                        "actions": "actions",
                        # LeRobot v3 stores the task text under ``task``.
                        # Avoid OpenPI's legacy task-index transform here.
                        "prompt": "task",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[
                so101_policy.SO101Inputs(
                    action_dim=model_config.action_dim,
                    model_type=model_config.model_type,
                )
            ],
            outputs=[so101_policy.SO101Outputs()],
        )
        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(
            model_config
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )

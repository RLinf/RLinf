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

import torch
from omegaconf import DictConfig, OmegaConf


def get_model(cfg: DictConfig, torch_dtype: torch.dtype | None = None):
    """Build LingBot-VLA V2 for SFT or RL/evaluation."""
    if OmegaConf.select(cfg, "is_sft", default=False):
        from .lingbotvlav2_sft_model import LingbotVLAV2SftModel

        return LingbotVLAV2SftModel(cfg, torch_dtype=torch_dtype)
    from .lingbotvlav2_action_model import LingbotVLAV2ActionModel

    return LingbotVLAV2ActionModel(cfg, torch_dtype=torch_dtype)

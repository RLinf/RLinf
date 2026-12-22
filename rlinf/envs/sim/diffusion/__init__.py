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

"""Diffusion generation environment registration and reward builders."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from rlinf.envs.env import EnvMode
from rlinf.envs.registry import register_env


@register_env("diffusion", mode=EnvMode.VECTOR, lazy=True)
def load_diffusion(_env_cfg: Any = None) -> type[Any]:
    """Lazily import :class:`GenerationEnv`."""
    from rlinf.envs.sim.diffusion.generation_env import GenerationEnv

    return GenerationEnv


def build_reward_dataset(cfg: Any) -> Any:
    from rlinf.envs.sim.diffusion.utils import cfg_require, normalize_type

    dataset_type = normalize_type(cfg_require(cfg, "type"))
    module = import_module(f"rlinf.data.datasets.diffusion.{dataset_type}")
    return module.DATASET_CLS.from_config(cfg)


def _build_single_reward_backend(cfg: Any) -> Any:
    from rlinf.envs.sim.diffusion.utils import cfg_require, normalize_type

    reward_model = normalize_type(cfg_require(cfg, "model"))
    module = import_module(f"rlinf.envs.sim.diffusion.rewards.{reward_model}")
    return module.REWARD_CLS.from_config(cfg)


def build_reward_backend(cfg: Any) -> Any:
    from rlinf.envs.sim.diffusion.rewards import MultiRewardBackend
    from rlinf.envs.sim.diffusion.utils import cfg_require, normalize_type

    reward_type = normalize_type(cfg_require(cfg, "type"))
    if reward_type == "single":
        return _build_single_reward_backend(cfg)
    if reward_type == "multi":
        return MultiRewardBackend.from_config(cfg, _build_single_reward_backend)
    raise ValueError(f"Unknown diffusion reward type: {reward_type}")


__all__ = [
    "build_reward_backend",
    "build_reward_dataset",
    "load_diffusion",
]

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

"""Black-box RPent R1 agent integration over RLinf's native SessionServer."""

from .agent_loop import RPentAgentLoopWorker
from .data import RPentMultiTaskDataset, RPentTaskDataset, create_rpent_datasets
from .episodes import (
    EpisodeSessionPool,
    OpenedEpisode,
    RPentEpisodePool,
    RPentSimulatorSpec,
    apply_rpent_buffer_defaults,
    episode_task,
    parse_rpent_endpoint_list,
    parse_rpent_simulators,
    validate_rpent_endpoints,
    validate_rpent_pool_capacity,
)
from .rewards import compute_rpent_episode_reward, score_rpent_episode

__all__ = [
    "EpisodeSessionPool",
    "OpenedEpisode",
    "RPentAgentLoopWorker",
    "RPentEpisodePool",
    "RPentMultiTaskDataset",
    "RPentSimulatorSpec",
    "RPentTaskDataset",
    "apply_rpent_buffer_defaults",
    "compute_rpent_episode_reward",
    "create_rpent_datasets",
    "episode_task",
    "parse_rpent_endpoint_list",
    "parse_rpent_simulators",
    "score_rpent_episode",
    "validate_rpent_endpoints",
    "validate_rpent_pool_capacity",
]

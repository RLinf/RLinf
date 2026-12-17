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

"""Embodied VLM-as-Policy agent components built on SessionServer, AgentLoop & EnvServer."""

from rlinf.agents.embodied.env_client import (
    EmbodiedEnvRouter,
    EmbodiedEpisodeSession,
    close_embodied_env_servers,
    launch_embodied_env_servers,
    resolve_embodied_envs_cfg,
)
from rlinf.agents.embodied.task_dataset import EmbodiedTaskDataset, EmbodiedTaskItem
from rlinf.agents.embodied.vlm_agent_loop import EmbodiedVLMAgentLoopWorker

__all__ = [
    "EmbodiedEnvRouter",
    "EmbodiedEpisodeSession",
    "EmbodiedTaskDataset",
    "EmbodiedTaskItem",
    "EmbodiedVLMAgentLoopWorker",
    "close_embodied_env_servers",
    "launch_embodied_env_servers",
    "resolve_embodied_envs_cfg",
]

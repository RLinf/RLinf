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

"""RUA (Robot-Use Agent) white-box agent package for multi-turn RL."""

from rlinf.agents.rua.agent_loop import (
    RuaAgentLoopWorker,
    compute_length_penalized_success_reward,
)
from rlinf.agents.rua.env_client import (
    RuaEnvRouter,
    RuaEpisodeSession,
    close_rua_env_servers,
    launch_rua_env_servers,
    resolve_rua_envs_cfg,
)
from rlinf.agents.rua.task_dataset import (
    RuaTaskDataset,
    RuaTaskItem,
    build_libero_task_specs,
    build_mixed_task_specs,
    build_multi_env_task_specs,
    build_robodojo_task_specs,
    build_specs_for_env,
)

__all__ = [
    "RuaAgentLoopWorker",
    "RuaEnvRouter",
    "RuaEpisodeSession",
    "RuaTaskDataset",
    "RuaTaskItem",
    "build_libero_task_specs",
    "build_mixed_task_specs",
    "build_multi_env_task_specs",
    "build_robodojo_task_specs",
    "build_specs_for_env",
    "close_rua_env_servers",
    "compute_length_penalized_success_reward",
    "launch_rua_env_servers",
    "resolve_rua_envs_cfg",
]

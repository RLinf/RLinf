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

"""OSWorld desktop computer-use agent package for RLinf."""

from rlinf.agents.osworld.env_tool_worker import OSWorldEnvToolWorker
from rlinf.agents.osworld.osworld_agent_loop import (
    OfficialOSWorldAgentFactory,
    OSWorldAgentLoopWorker,
)
from rlinf.agents.osworld.task_dataset import OSWorldTaskDataset

__all__ = [
    "OSWorldAgentLoopWorker",
    "OSWorldEnvToolWorker",
    "OSWorldTaskDataset",
    "OfficialOSWorldAgentFactory",
]

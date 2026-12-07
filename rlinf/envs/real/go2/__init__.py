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

"""Go2 high-level tasks; importing this package never connects hardware."""

from gymnasium.envs.registration import register

from .base import Go2Env, Go2EnvConfig
from .drive import Go2DriveEnv, Go2DriveWrappers

TASKS = {"Go2DriveEnv-v1": Go2DriveEnv}
for env_id, env_cls in TASKS.items():
    register(
        id=env_id,
        entry_point=f"{__name__}:{env_cls.__name__}",
        additional_wrappers=(Go2DriveWrappers.wrapper_spec(),),
    )

__all__ = ["TASKS", "Go2Env", "Go2EnvConfig", "Go2DriveEnv"]

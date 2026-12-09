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

"""InSync EB-ALFRED multi-turn planner RL.

Workers register the ``insync_turn`` advantage through
``RLINF_EXT_MODULE=rlinf.agents.insync``.
"""


def register() -> None:
    from rlinf.agents.insync import advantage  # noqa: F401

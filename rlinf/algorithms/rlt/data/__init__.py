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

"""RLT transition processing, replay ingestion, subsampling, and update scheduling."""

from rlinf.algorithms.rlt.data.replay import RLTReplayService, ReplayIngestResult
from rlinf.algorithms.rlt.data.schedule import RLTUpdatePlan, RLTUpdateSchedule
from rlinf.algorithms.rlt.data.subsampling import (
    expand_env_subsampled_transitions,
    substep_obs_indices,
)
from rlinf.algorithms.rlt.data.transition import (
    RLT_SUBSTEP_PREFIX,
    RLT_TRANSITION_PREFIX,
    apply_rlt_interventions,
    extract_prefix_obs_from_forward_inputs,
    resolve_bootstrap_mask_source,
    resolve_chunk_subsample_stride,
    use_per_step_transition_replay,
    use_simulator_transition_replay,
)

__all__ = [
    "RLTReplayService",
    "RLTUpdatePlan",
    "RLTUpdateSchedule",
    "RLT_SUBSTEP_PREFIX",
    "RLT_TRANSITION_PREFIX",
    "ReplayIngestResult",
    "apply_rlt_interventions",
    "expand_env_subsampled_transitions",
    "extract_prefix_obs_from_forward_inputs",
    "resolve_bootstrap_mask_source",
    "resolve_chunk_subsample_stride",
    "substep_obs_indices",
    "use_per_step_transition_replay",
    "use_simulator_transition_replay",
]

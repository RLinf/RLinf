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

"""SGLang route allowlists for :class:`PeerWhitelistMiddleware`."""

# Paths a non-local peer may request on an SRT SGLang server under
# `policy: manual` with `disable_health_check: true`: the registration probes
# (GET /server_info, GET /model_info, GET /health) and forwarded POST /generate.
WHITELISTED_PATHS = frozenset({"/generate", "/health", "/server_info", "/model_info"})
EMBODIED_WHITELISTED_PATHS = frozenset(
    {
        "/v1/actions/generations",
        "/rollout/generate",
        "/health",
        "/server_info",
        "/model_info",
    }
)

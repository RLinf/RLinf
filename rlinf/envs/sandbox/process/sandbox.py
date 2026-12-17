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

"""L0 subprocess isolation sandbox with process-respawn offload support."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...install.manifest import EnvManifest
from ..base import (
    ArtifactRef,
    IsolationLevel,
    LeaseSpec,
    LocalWorkspaceSandbox,
    SandboxCapabilities,
)
from ..registry import SandboxRegistry
from .group import OffloadMode, StartMethod


@SandboxRegistry.register("process")
class ProcessSandbox(LocalWorkspaceSandbox):
    """L0 host subprocess sandbox backing :class:`ProcessEnvGroup` execution."""

    name = "process"

    def __init__(
        self,
        *,
        start_method: StartMethod | str = StartMethod.SPAWN,
        offload: OffloadMode | str = OffloadMode.NONE,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(env_vars=env_vars, warm_size=warm_size)
        self.start_method: StartMethod = StartMethod.parse(start_method)
        self.offload: OffloadMode = OffloadMode.parse(offload)

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.start_method != StartMethod.SPAWN:
            data["start_method"] = self.start_method.value
        if self.offload != OffloadMode.NONE:
            data["offload"] = self.offload.value
        return data

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        return SandboxCapabilities(
            isolation=IsolationLevel.NONE,
            supports_snapshot=False,
            supports_fork=True,
            supports_pause=False,
            supports_gpu=True,
            supports_vectorized=True,
            available=True,
        )

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        abs_root = Path(env_dir).expanduser().resolve()
        return ArtifactRef(
            path=abs_root / "envs" / manifest.name,
            python_executable=os.path.abspath(sys.executable),
        )

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> ProcessSandbox:
        self._require_unstarted()
        resolved = self._resolve_lease(manifest, lease)
        merged_env = dict(os.environ)
        if manifest is not None:
            merged_env.update(manifest.env_vars)
        merged_env.update(self.env_vars)
        merged_env.update(resolved.env_vars)

        self._init_local_workspace(resolved)
        self._runtime_env = merged_env
        return self

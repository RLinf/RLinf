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
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ...install.manifest import EnvManifest
from ..base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    IsolationLevel,
    LeaseSpec,
    LocalWorkspaceSandbox,
    SandboxCapabilities,
)
from ..registry import SandboxRegistry
from .group import EnvT, OffloadMode, ProcessEnvGroup, StartMethod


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
        try:
            resolved_start = (
                start_method
                if isinstance(start_method, StartMethod)
                else StartMethod(start_method)
            )
        except ValueError as exc:
            raise ValueError(
                f"Expected start_method in ({StartMethod.SPAWN.value!r}, "
                f"{StartMethod.FORK.value!r}, {StartMethod.FORKSERVER.value!r}), "
                f"got {start_method!r}."
            ) from exc
        try:
            resolved_offload = (
                offload if isinstance(offload, OffloadMode) else OffloadMode(offload)
            )
        except ValueError as exc:
            raise ValueError(
                f"Expected offload in ({OffloadMode.NONE.value!r}, "
                f"{OffloadMode.PROCESS_RESPAWN.value!r}), got {offload!r}."
            ) from exc
        self.start_method: StartMethod = resolved_start
        self.offload: OffloadMode = resolved_offload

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

    def create_group(
        self,
        env_fns: Sequence[Callable[[], EnvT]],
        *,
        in_process: bool = False,
        rpc_timeout_s: float | None = None,
        daemon: bool = True,
    ) -> ProcessEnvGroup[EnvT]:
        """Launch a :class:`ProcessEnvGroup` using this sandbox's process settings."""
        return ProcessEnvGroup(
            env_fns,
            in_process=in_process,
            offload=self.offload,
            start_method=self.start_method,
            rpc_timeout_s=rpc_timeout_s,
            daemon=daemon,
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

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_alive()
        assert self.workdir is not None
        argv = (
            ["/bin/sh", "-c", command]
            if isinstance(command, str)
            else [str(arg) for arg in command]
        )
        run_cwd = (
            CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
            if cwd is not None
            else self.workdir
        )
        merged_env = dict(self._runtime_env)
        if env:
            merged_env.update(env)
        return await self.run_subprocess_exec(
            argv, cwd=run_cwd, env=merged_env, timeout_s=timeout_s
        )

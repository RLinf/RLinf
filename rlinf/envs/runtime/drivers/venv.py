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

"""L0 isolated Python venv / host process runtime driver."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

from ..manifest import EnvManifest
from .base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    LeaseSpec,
    LocalWorkspaceInstance,
    RuntimeCapabilities,
    RuntimeDriver,
    RuntimeInstance,
)
from .registry import RuntimeRegistry


class VenvRuntimeInstance(LocalWorkspaceInstance):
    """Process-isolated workspace instance backed by a Python interpreter."""

    def __init__(
        self,
        *,
        instance_id: str,
        workdir: Path,
        env_vars: dict[str, str],
        python_executable: str,
        owns_workdir: bool,
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name="venv",
            workdir=workdir,
            env_vars=env_vars,
            owns_workdir=owns_workdir,
        )
        self.python_executable = python_executable

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_alive()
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
        merged_env = dict(self._env_vars)
        if env:
            merged_env.update(env)
        return await self.run_subprocess_exec(
            argv, cwd=run_cwd, env=merged_env, timeout_s=timeout_s
        )


@RuntimeRegistry.register("venv")
class VenvRuntime(RuntimeDriver, CoWWorkspaceMixin):
    """L0 isolated venv runtime for embodied simulators and trusted Python envs."""

    name = "venv"

    @classmethod
    def probe(cls) -> RuntimeCapabilities:
        return RuntimeCapabilities(
            isolation="none",
            supports_snapshot=False,
            supports_fork=True,
            supports_pause=False,
            supports_gpu=True,
            supports_vectorized=True,
            available=True,
        )

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        abs_root = Path(env_dir).expanduser().resolve()
        candidate = abs_root / "envs" / manifest.name / "bin" / "python"
        py_exec = str(candidate) if candidate.is_file() else sys.executable
        return ArtifactRef(
            path=abs_root / "envs" / manifest.name,
            python_executable=py_exec,
        )

    async def spawn(
        self,
        manifest: EnvManifest,
        lease: LeaseSpec,
    ) -> VenvRuntimeInstance:
        workdir = self.create_workspace(
            lease_id=lease.lease_id,
            base_workdir=lease.base_workdir,
            scratch_root=lease.scratch_root,
            explicit_workdir=lease.workdir,
        )
        py_exec = os.path.abspath(sys.executable)
        if lease.env_dir is not None:
            abs_root = Path(lease.env_dir).expanduser().resolve()
            isolated = abs_root / "envs" / manifest.name / "bin" / "python"
            if isolated.is_file():
                py_exec = str(isolated)

        merged_env = dict(os.environ)
        bin_dir = os.path.dirname(py_exec)
        merged_env["PATH"] = f"{bin_dir}:{merged_env.get('PATH', '')}"
        merged_env.update(manifest.env_vars)
        merged_env.update(lease.env_vars)

        return VenvRuntimeInstance(
            instance_id=lease.lease_id,
            workdir=workdir,
            env_vars=merged_env,
            python_executable=py_exec,
            owns_workdir=lease.workdir is None,
        )

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, VenvRuntimeInstance):
            instance._alive = False
            if instance._owns_workdir:
                self.remove_workspace(instance.workdir)

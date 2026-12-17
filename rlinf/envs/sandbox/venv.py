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

"""L0 isolated Python venv / host process sandbox."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..install.manifest import EnvManifest
from .base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    IsolationLevel,
    LeaseSpec,
    LocalWorkspaceSandbox,
    SandboxCapabilities,
)
from .registry import SandboxRegistry


@SandboxRegistry.register("venv")
class VenvSandbox(LocalWorkspaceSandbox):
    """L0 isolated Python venv sandbox for embodied simulators and trusted Python envs."""

    name = "venv"

    def __init__(
        self,
        *,
        python: str | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(env_vars=env_vars, warm_size=warm_size)
        if python is not None:
            if not isinstance(python, str) or not python.strip():
                raise ValueError(
                    f"Expected non-empty string for python, got {python!r}."
                )
            python = python.strip()
        self.python: str | None = python
        self.python_executable: str = os.path.abspath(sys.executable)

    @staticmethod
    def _resolve_python_executable(python_spec: str) -> str:
        expanded = os.path.expanduser(python_spec)
        if os.sep not in expanded and (os.altsep is None or os.altsep not in expanded):
            found = shutil.which(expanded)
            if found is None:
                raise FileNotFoundError(
                    f"Configured VenvSandbox python {python_spec!r} not found in PATH."
                )
            return os.path.abspath(found)
        resolved = os.path.abspath(expanded)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"Configured VenvSandbox python {python_spec!r} does not exist at {resolved!r}."
            )
        return resolved

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.python is not None:
            data["python"] = self.python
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
        if self.python is not None:
            py_exec = self._resolve_python_executable(self.python)
        else:
            candidate = abs_root / "envs" / manifest.name / "bin" / "python"
            py_exec = str(candidate) if candidate.is_file() else sys.executable
        return ArtifactRef(
            path=abs_root / "envs" / manifest.name,
            python_executable=py_exec,
        )

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> VenvSandbox:
        self._require_unstarted()
        resolved = self._resolve_lease(manifest, lease)
        if self.python is not None:
            py_exec = self._resolve_python_executable(self.python)
        else:
            py_exec = os.path.abspath(sys.executable)
            if resolved.env_dir is not None and manifest is not None:
                abs_root = Path(resolved.env_dir).expanduser().resolve()
                isolated = abs_root / "envs" / manifest.name / "bin" / "python"
                if isolated.is_file():
                    py_exec = str(isolated)

        merged_env = dict(os.environ)
        bin_dir = os.path.dirname(py_exec)
        merged_env["PATH"] = f"{bin_dir}:{merged_env.get('PATH', '')}"
        if manifest is not None:
            merged_env.update(manifest.env_vars)
        merged_env.update(self.env_vars)
        merged_env.update(resolved.env_vars)

        self._init_local_workspace(resolved)
        self.python_executable = py_exec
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

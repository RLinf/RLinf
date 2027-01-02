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

"""L1 Linux namespace sandbox powered by ``bubblewrap`` (``bwrap``)."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..manifest import EnvManifest
from .base import (
    CoWWorkspaceMixin,
    ExecResult,
    IsolationLevel,
    LocalWorkspaceSandbox,
    SandboxCapabilities,
    SandboxSpec,
)
from .registry import SandboxRegistry


@SandboxRegistry.register("bwrap")
class BwrapSandbox(LocalWorkspaceSandbox):
    """L1 Linux user/mount/network namespace sandbox using ``bubblewrap``."""

    name = "bwrap"

    def __init__(
        self,
        *,
        network: bool | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
        ports: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(
            network=network,
            env_vars=env_vars,
            warm_size=warm_size,
            ports=ports,
        )
        self._bwrap_bin: str = ""
        self._effective_network: bool = False

    @staticmethod
    def build_command(
        *,
        bwrap_bin: str,
        workdir: Path,
        command: str | Sequence[str],
        network: bool,
        cwd_in_sandbox: str = "/workspace",
    ) -> list[str]:
        """Assemble an isolated ``bwrap`` argv mounting ``workdir`` at ``/workspace``."""
        inner = (
            ["/bin/sh", "-c", command]
            if isinstance(command, str)
            else [str(arg) for arg in command]
        )
        argv = [
            bwrap_bin,
            "--unshare-all",
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(workdir),
            "/workspace",
            "--chdir",
            cwd_in_sandbox,
        ]
        if network:
            argv.insert(2, "--share-net")
        argv.extend(["--", *inner])
        return argv

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        bwrap_bin = shutil.which("bwrap")
        if bwrap_bin is None:
            return SandboxCapabilities(
                isolation=IsolationLevel.OS,
                available=False,
                reason="`bwrap` binary not found in PATH",
            )
        with tempfile.TemporaryDirectory(prefix="rlinf-bwrap-probe-") as tmpdir:
            argv = cls.build_command(
                bwrap_bin=bwrap_bin,
                workdir=Path(tmpdir),
                command=["/bin/true"],
                network=False,
                cwd_in_sandbox="/workspace",
            )
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                check=False,
            )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            return SandboxCapabilities(
                isolation=IsolationLevel.OS,
                available=False,
                reason=f"bwrap namespace check failed: {err}",
            )
        return SandboxCapabilities(
            isolation=IsolationLevel.OS,
            available=True,
        )

    async def start(
        self,
        manifest: EnvManifest | None = None,
        spec: SandboxSpec | None = None,
    ) -> BwrapSandbox:
        self._require_unstarted()
        resolved = self._resolve_spec(manifest, spec)
        effective_network = self._resolve_network(manifest, resolved)
        if resolved.ports and not effective_network:
            raise ValueError(
                f"BwrapSandbox cannot expose ports {sorted(resolved.ports)} "
                "with network=False; set network=True."
            )
        caps = await asyncio.to_thread(self.probe)
        if not caps.available:
            raise RuntimeError(f"bwrap sandbox unavailable: {caps.reason}")
        bwrap_bin = shutil.which("bwrap")
        if bwrap_bin is None:
            raise RuntimeError("`bwrap` binary not found in PATH.")
        self._init_local_workspace(resolved)
        self._bwrap_bin = bwrap_bin
        self._effective_network = effective_network
        self._runtime_env = self.build_minimal_sandbox_env(
            home_dir="/workspace",
            manifest_env=manifest.env_vars if manifest is not None else None,
            sandbox_env=self.env_vars,
            spec_env=resolved.env_vars,
        )
        return self

    async def start_clone(
        self,
        *,
        instance_id: str,
        workdir: Path,
    ) -> BwrapSandbox:
        """Start an isolated clone reusing this sandbox's already-probed ``bwrap`` binary."""
        if not self._alive or not self._bwrap_bin:
            return await super().start_clone(instance_id=instance_id, workdir=workdir)
        clone = self.clone()
        resolved = clone._resolve_spec(
            self._start_manifest,
            self._build_clone_spec(instance_id=instance_id, workdir=workdir),
        )
        clone._init_local_workspace(resolved)
        clone._bwrap_bin = self._bwrap_bin
        clone._effective_network = self._effective_network
        clone._runtime_env = dict(self._runtime_env)
        return clone

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_alive()
        assert self.workdir is not None
        if cwd is not None:
            safe = CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
            rel = safe.relative_to(self.workdir.resolve())
            cwd_in_sandbox = (
                f"/workspace/{rel.as_posix()}" if str(rel) != "." else "/workspace"
            )
        else:
            cwd_in_sandbox = "/workspace"
        argv = self.build_command(
            bwrap_bin=self._bwrap_bin,
            workdir=self.workdir,
            command=command,
            network=self._effective_network,
            cwd_in_sandbox=cwd_in_sandbox,
        )
        merged_env = dict(self._runtime_env)
        if env:
            merged_env.update(env)
        return await self._exec_tracked(
            argv,
            cwd=self.workdir,
            env=merged_env,
            timeout_s=timeout_s,
        )

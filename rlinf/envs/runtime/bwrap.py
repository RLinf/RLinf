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

"""L1 Linux namespace sandbox driver powered by ``bubblewrap`` (``bwrap``)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from ..manifest import EnvManifest
from .base import (
    CoWWorkspaceMixin,
    ExecResult,
    LeaseSpec,
    LocalWorkspaceInstance,
    RuntimeCapabilities,
    RuntimeDriver,
    RuntimeInstance,
)
from .registry import RuntimeRegistry


class BwrapRuntimeInstance(LocalWorkspaceInstance):
    """Namespace-isolated workspace instance enforced by ``bwrap``."""

    def __init__(
        self,
        *,
        instance_id: str,
        workdir: Path,
        bwrap_bin: str,
        network: bool,
        env_vars: dict[str, str],
        owns_workdir: bool,
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name="bwrap",
            workdir=workdir,
            env_vars=env_vars,
            owns_workdir=owns_workdir,
        )
        self._bwrap_bin = bwrap_bin
        self._network = network

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_alive()
        if cwd is not None:
            safe = CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
            rel = safe.relative_to(self.workdir.resolve())
            cwd_in_sandbox = (
                f"/workspace/{rel.as_posix()}" if str(rel) != "." else "/workspace"
            )
        else:
            cwd_in_sandbox = "/workspace"
        argv = BwrapRuntime.build_command(
            bwrap_bin=self._bwrap_bin,
            workdir=self.workdir,
            command=command,
            network=self._network,
            cwd_in_sandbox=cwd_in_sandbox,
        )
        merged_env = dict(self._env_vars)
        if env:
            merged_env.update(env)
        return await self.run_subprocess_exec(
            argv, cwd=self.workdir, env=merged_env, timeout_s=timeout_s
        )


@RuntimeRegistry.register("bwrap")
class BwrapRuntime(RuntimeDriver, CoWWorkspaceMixin):
    """L1 Linux user/mount/network namespace sandbox using ``bubblewrap``."""

    name = "bwrap"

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
    def probe(cls) -> RuntimeCapabilities:
        bwrap_bin = shutil.which("bwrap")
        if bwrap_bin is None:
            return RuntimeCapabilities(
                isolation="os",
                supports_fork=True,
                available=False,
                reason="`bwrap` binary not found in PATH",
            )
        # Verify the exact namespace flags used at runtime actually succeed.
        proc = subprocess.run(
            [
                bwrap_bin,
                "--unshare-all",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--",
                "/bin/true",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            return RuntimeCapabilities(
                isolation="os",
                supports_fork=True,
                available=False,
                reason=f"bwrap namespace check failed: {err}",
            )
        return RuntimeCapabilities(
            isolation="os",
            supports_fork=True,
            available=True,
        )

    async def spawn(
        self,
        manifest: EnvManifest,
        lease: LeaseSpec,
    ) -> BwrapRuntimeInstance:
        bwrap_bin = shutil.which("bwrap")
        if bwrap_bin is None:
            raise RuntimeError("`bwrap` binary not found in PATH.")
        workdir = self.create_workspace(
            lease_id=lease.lease_id,
            base_workdir=lease.base_workdir,
            scratch_root=lease.scratch_root,
            explicit_workdir=lease.workdir,
        )
        network = manifest.network if lease.network is None else lease.network
        merged_env = self.build_minimal_sandbox_env(
            home_dir="/workspace",
            manifest_env=manifest.env_vars,
            lease_env=lease.env_vars,
        )
        return BwrapRuntimeInstance(
            instance_id=lease.lease_id,
            workdir=workdir,
            bwrap_bin=bwrap_bin,
            network=network,
            env_vars=merged_env,
            owns_workdir=lease.workdir is None,
        )

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, BwrapRuntimeInstance):
            instance._alive = False
            if instance._owns_workdir:
                self.remove_workspace(instance.workdir)

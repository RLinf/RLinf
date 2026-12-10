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

"""L1 capability-based OS sandbox driver powered by ``nono`` (Landlock/Seatbelt)."""

from __future__ import annotations

import platform
import shutil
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


class NonoRuntimeInstance(LocalWorkspaceInstance):
    """OS-kernel-isolated workspace instance enforced by ``nono``."""

    def __init__(
        self,
        *,
        instance_id: str,
        workdir: Path,
        nono_bin: str,
        network: bool,
        env_vars: dict[str, str],
        owns_workdir: bool,
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name="nono",
            workdir=workdir,
            env_vars=env_vars,
            owns_workdir=owns_workdir,
        )
        self._nono_bin = nono_bin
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
        run_cwd = (
            CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
            if cwd is not None
            else self.workdir
        )
        argv = NonoRuntime.build_command(
            nono_bin=self._nono_bin,
            workdir=self.workdir,
            command=command,
            network=self._network,
        )
        merged_env = dict(self._env_vars)
        if env:
            merged_env.update(env)
        return await self.run_subprocess_exec(
            argv, cwd=run_cwd, env=merged_env, timeout_s=timeout_s
        )


@RuntimeRegistry.register("nono")
class NonoRuntime(RuntimeDriver, CoWWorkspaceMixin):
    """L1 zero-daemon capability sandbox using ``nono`` (Landlock / Seatbelt)."""

    name = "nono"

    @staticmethod
    def _kernel_supports_nono() -> tuple[bool, str | None]:
        sys_name = platform.system()
        if sys_name == "Darwin":
            return True, None
        if sys_name != "Linux":
            return False, f"Unsupported OS {sys_name!r} for nono"
        release = platform.release().split("-", 1)[0]
        parts = release.split(".")
        try:
            major, minor = int(parts[0]), int(parts[1])
        except (IndexError, ValueError):
            return False, f"Could not parse Linux kernel version {platform.release()!r}"
        if (major, minor) < (5, 13):
            return (
                False,
                f"Landlock requires Linux >= 5.13, host kernel is {platform.release()}",
            )
        return True, None

    @staticmethod
    def build_command(
        *,
        nono_bin: str,
        workdir: Path,
        command: str | Sequence[str],
        network: bool,
    ) -> list[str]:
        """Assemble a deny-by-default ``nono run`` argv restricted to ``workdir``."""
        inner = (
            ["/bin/sh", "-c", command]
            if isinstance(command, str)
            else [str(arg) for arg in command]
        )
        argv = [nono_bin, "run", "--allow", str(workdir)]
        if not network:
            argv.append("--net-deny")
        argv.extend(["--", *inner])
        return argv

    @classmethod
    def probe(cls) -> RuntimeCapabilities:
        nono_bin = shutil.which("nono")
        kernel_ok, kernel_reason = cls._kernel_supports_nono()
        reasons: list[str] = []
        if nono_bin is None:
            reasons.append("`nono` binary not found in PATH")
        if not kernel_ok and kernel_reason:
            reasons.append(kernel_reason)
        available = nono_bin is not None and kernel_ok
        return RuntimeCapabilities(
            isolation="os",
            supports_snapshot=False,
            supports_fork=True,
            supports_pause=False,
            supports_gpu=False,
            supports_vectorized=False,
            available=available,
            reason=None if available else "; ".join(reasons),
        )

    async def spawn(
        self,
        manifest: EnvManifest,
        lease: LeaseSpec,
    ) -> NonoRuntimeInstance:
        nono_bin = shutil.which("nono")
        if nono_bin is None:
            raise RuntimeError("`nono` binary not found in PATH.")
        workdir = self.create_workspace(
            lease_id=lease.lease_id,
            base_workdir=lease.base_workdir,
            scratch_root=lease.scratch_root,
            explicit_workdir=lease.workdir,
        )
        network = manifest.network if lease.network is None else lease.network
        merged_env = self.build_minimal_sandbox_env(
            home_dir=str(workdir),
            manifest_env=manifest.env_vars,
            lease_env=lease.env_vars,
        )
        return NonoRuntimeInstance(
            instance_id=lease.lease_id,
            workdir=workdir,
            nono_bin=nono_bin,
            network=network,
            env_vars=merged_env,
            owns_workdir=lease.workdir is None,
        )

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, NonoRuntimeInstance):
            instance._alive = False
            if instance._owns_workdir:
                self.remove_workspace(instance.workdir)

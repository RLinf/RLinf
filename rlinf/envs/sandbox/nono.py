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

"""L1 capability-based OS sandbox powered by ``nono`` (Landlock / Seatbelt)."""

from __future__ import annotations

import platform
import shutil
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


@SandboxRegistry.register("nono")
class NonoSandbox(LocalWorkspaceSandbox):
    """L1 zero-daemon capability sandbox using ``nono`` (Landlock / Seatbelt)."""

    name = "nono"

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
        self._nono_bin: str = ""
        self._effective_network: bool = False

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
    def probe(cls) -> SandboxCapabilities:
        nono_bin = shutil.which("nono")
        kernel_ok, kernel_reason = cls._kernel_supports_nono()
        reasons: list[str] = []
        if nono_bin is None:
            reasons.append("`nono` binary not found in PATH")
        if not kernel_ok and kernel_reason:
            reasons.append(kernel_reason)
        available = nono_bin is not None and kernel_ok
        return SandboxCapabilities(
            isolation=IsolationLevel.OS,
            supports_pause=False,
            available=available,
            reason=None if available else "; ".join(reasons),
        )

    async def start(
        self,
        manifest: EnvManifest | None = None,
        spec: SandboxSpec | None = None,
    ) -> NonoSandbox:
        self._require_unstarted()
        resolved = self._resolve_spec(manifest, spec)
        effective_network = self._resolve_network(manifest, resolved)
        if resolved.ports and not effective_network:
            raise ValueError(
                f"NonoSandbox cannot expose ports {sorted(resolved.ports)} "
                "with network=False; set network=True."
            )
        caps = self.probe()
        if not caps.available:
            raise RuntimeError(f"nono sandbox unavailable: {caps.reason}")
        nono_bin = shutil.which("nono")
        if nono_bin is None:
            raise RuntimeError("`nono` binary not found in PATH.")
        workdir = self._init_local_workspace(resolved)
        self._nono_bin = nono_bin
        self._effective_network = effective_network
        self._runtime_env = self.build_minimal_sandbox_env(
            home_dir=str(workdir),
            manifest_env=manifest.env_vars if manifest is not None else None,
            sandbox_env=self.env_vars,
            spec_env=resolved.env_vars,
        )
        return self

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
        run_cwd = (
            CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
            if cwd is not None
            else self.workdir
        )
        argv = self.build_command(
            nono_bin=self._nono_bin,
            workdir=self.workdir,
            command=command,
            network=self._effective_network,
        )
        merged_env = dict(self._runtime_env)
        if env:
            merged_env.update(env)
        return await self._exec_tracked(
            argv,
            cwd=run_cwd,
            env=merged_env,
            timeout_s=timeout_s,
        )

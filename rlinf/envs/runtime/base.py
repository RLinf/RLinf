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

"""Pluggable RuntimeDriver SPI and reusable workspace/process mixins."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from ..manifest import EnvManifest, ResourceSpec

if TYPE_CHECKING:
    from ..tuning import LaunchPlan

IsolationLevel = Literal["none", "os", "container", "vm", "remote"]


@dataclass(frozen=True)
class RuntimeCapabilities:
    """Host capability report produced by :meth:`RuntimeDriver.probe`."""

    isolation: IsolationLevel
    supports_snapshot: bool = False
    supports_fork: bool = False
    supports_pause: bool = False
    supports_gpu: bool = False
    supports_vectorized: bool = False
    available: bool = True
    reason: str | None = None


@dataclass(frozen=True)
class ArtifactRef:
    """Prepared runtime artifact returned by :meth:`RuntimeDriver.prepare`."""

    path: Path | None = None
    image: str | None = None
    python_executable: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LeaseSpec:
    """Per-instance launch specification passed to :meth:`RuntimeDriver.spawn`."""

    lease_id: str
    task: dict[str, Any] = field(default_factory=dict)
    resources: ResourceSpec = field(default_factory=ResourceSpec)
    workdir: Path | None = None
    base_workdir: Path | None = None
    scratch_root: Path | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    network: bool | None = None
    env_dir: Path | None = None
    envd_binary: Path | None = None
    launch_plan: LaunchPlan | None = None

    def __post_init__(self) -> None:
        EnvManifest.validate_safe_name(self.lease_id, field_name="LeaseSpec.lease_id")


@dataclass(frozen=True)
class ExecResult:
    """Structured result of executing a command inside a runtime instance."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_s: float = 0.0


class RuntimeInstance(ABC):
    """Live isolated execution handle owned by a :class:`RuntimeDriver`."""

    def __init__(
        self,
        *,
        instance_id: str,
        runtime_name: str,
        workdir: Path,
        endpoint: str | None = None,
    ) -> None:
        self.instance_id = instance_id
        self.runtime_name = runtime_name
        self.workdir = workdir
        self.endpoint = endpoint

    @abstractmethod
    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Execute a shell string or argv sequence inside the instance."""

    @abstractmethod
    async def put_file(self, rel_path: str, content: bytes) -> None:
        """Write raw bytes to ``rel_path`` relative to the workspace root."""

    @abstractmethod
    async def get_file(self, rel_path: str) -> bytes:
        """Read raw bytes from ``rel_path`` relative to the workspace root."""

    @abstractmethod
    async def health(self) -> bool:
        """Return whether the instance is alive and accepting commands."""

    @abstractmethod
    async def reset(self) -> None:
        """Clear transient episode state so warm recycling never leaks data."""

    async def pause(self) -> None:
        """Suspend CPU/GPU usage while preserving instance state (optional)."""
        raise NotImplementedError(
            f"Runtime {self.runtime_name!r} does not support pause()."
        )

    async def resume(self) -> None:
        """Resume a previously paused instance (optional)."""
        raise NotImplementedError(
            f"Runtime {self.runtime_name!r} does not support resume()."
        )

    @staticmethod
    def validate_rel_path(rel_path: str, *, context: str) -> str:
        """Reject absolute or parent-traversal relative paths for remote/guest I/O."""
        p = Path(rel_path)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"Path {rel_path!r} escapes {context}.")
        return rel_path


class CoWWorkspaceMixin:
    """Reusable copy-on-write workspace helpers (``cp --reflink=auto`` fallback)."""

    @staticmethod
    def resolve_safe_path(workdir: Path, rel_path: str) -> Path:
        """Resolve ``rel_path`` inside ``workdir`` and reject path traversal.

        Raises:
            ValueError: If ``rel_path`` is absolute or escapes ``workdir``.
        """
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise ValueError(f"Expected relative workspace path, got {rel_path!r}.")
        root = workdir.resolve()
        resolved = (root / candidate).resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"Path {rel_path!r} escapes workspace root {str(root)!r}.")
        return resolved

    @staticmethod
    def clear_directory(directory: Path) -> None:
        """Remove every child entry inside ``directory`` while preserving the dir."""
        if not directory.is_dir():
            return
        for entry in directory.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()

    @staticmethod
    def create_workspace(
        *,
        lease_id: str,
        base_workdir: Path | None = None,
        scratch_root: Path | None = None,
        explicit_workdir: Path | None = None,
    ) -> Path:
        """Create an isolated workspace directory, cloning ``base_workdir`` if set."""
        EnvManifest.validate_safe_name(lease_id, field_name="lease_id")
        if explicit_workdir is not None:
            workdir = Path(explicit_workdir)
            workdir.mkdir(parents=True, exist_ok=True)
        else:
            root = (
                Path(scratch_root).resolve()
                if scratch_root is not None
                else (Path(tempfile.gettempdir()) / "rlinf-env-workspaces").resolve()
            )
            root.mkdir(parents=True, exist_ok=True)
            workdir = (root / f"ws-{lease_id}").resolve()
            if root not in workdir.parents:
                raise ValueError(f"Workspace {workdir} escapes scratch root {root}.")
            if workdir.exists():
                shutil.rmtree(workdir)
            workdir.mkdir(parents=True, exist_ok=True)

        if base_workdir is not None:
            CoWWorkspaceMixin.clone_tree(Path(base_workdir), workdir)
        return workdir

    @staticmethod
    def clone_tree(src: Path, dst: Path) -> None:
        """Clone directory contents from ``src`` into ``dst`` using reflinks when available."""
        dst.mkdir(parents=True, exist_ok=True)
        entries = list(src.iterdir())
        if not entries:
            return
        cp_bin = shutil.which("cp")
        if cp_bin is not None:
            proc = subprocess.run(
                [
                    cp_bin,
                    "-a",
                    "--reflink=auto",
                    "-t",
                    str(dst),
                    "--",
                    *(str(e) for e in entries),
                ],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0:
                return
        for entry in entries:
            target = dst / entry.name
            if entry.is_dir() and not entry.is_symlink():
                shutil.copytree(entry, target, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(entry, target, follow_symlinks=False)

    @staticmethod
    def fork_workspace(
        src_workdir: Path,
        *,
        new_lease_id: str,
        scratch_root: Path | None = None,
    ) -> Path:
        """Create a CoW fork of an active workspace directory."""
        return CoWWorkspaceMixin.create_workspace(
            lease_id=new_lease_id,
            base_workdir=src_workdir,
            scratch_root=scratch_root or src_workdir.parent,
        )

    @staticmethod
    def remove_workspace(workdir: Path) -> None:
        """Remove a workspace directory idempotently."""
        if workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)


class ProcessGroupMixin:
    """Helpers for launching and reaping process groups cleanly."""

    @staticmethod
    def terminate_pgid(pgid: int) -> None:
        """Terminate an entire process group directly by ``pgid`` (idempotent)."""
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    @staticmethod
    async def terminate_process(proc: asyncio.subprocess.Process | None) -> None:
        """Kill and reap an asyncio subprocess if still running (idempotent)."""
        if proc is None or proc.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(ProcessLookupError):
            await proc.wait()

    @staticmethod
    async def run_subprocess_exec(
        argv: Sequence[str],
        *,
        cwd: Path,
        env: dict[str, str],
        timeout_s: float,
    ) -> ExecResult:
        """Run ``argv`` in a new session so timeouts and cancellations kill the whole tree."""
        loop = asyncio.get_running_loop()
        start = loop.time()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_s
            )
            exit_code = int(proc.returncode if proc.returncode is not None else -1)
        except asyncio.TimeoutError:
            timed_out = True
            ProcessGroupMixin.terminate_pgid(proc.pid)
            stdout_b, stderr_b = await proc.communicate()
            exit_code = -signal.SIGKILL
        except asyncio.CancelledError:
            ProcessGroupMixin.terminate_pgid(proc.pid)
            await proc.wait()
            raise
        duration_s = loop.time() - start
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_s=duration_s,
        )


class LocalWorkspaceInstance(RuntimeInstance, ProcessGroupMixin):
    """Shared base for local host-workspace runtimes (``venv``, ``nono``, ``bwrap``)."""

    def __init__(
        self,
        *,
        instance_id: str,
        runtime_name: str,
        workdir: Path,
        env_vars: dict[str, str],
        owns_workdir: bool,
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name=runtime_name,
            workdir=workdir,
        )
        self._env_vars = env_vars
        self._owns_workdir = owns_workdir
        self._alive = True

    def _require_alive(self) -> None:
        if not self._alive:
            raise RuntimeError(
                f"Runtime instance {self.instance_id!r} ({self.runtime_name}) is destroyed."
            )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        self._require_alive()
        target = CoWWorkspaceMixin.resolve_safe_path(self.workdir, rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    async def get_file(self, rel_path: str) -> bytes:
        self._require_alive()
        target = CoWWorkspaceMixin.resolve_safe_path(self.workdir, rel_path)
        return target.read_bytes()

    async def health(self) -> bool:
        return self._alive and self.workdir.is_dir()

    async def reset(self) -> None:
        self._require_alive()
        CoWWorkspaceMixin.clear_directory(self.workdir)


class RuntimeDriver(ABC):
    """Four-primitive SPI implemented by every pluggable isolation runtime."""

    name: ClassVar[str]
    SANDBOX_BASE_ENV_KEYS: ClassVar[tuple[str, ...]] = (
        "PATH",
        "LANG",
        "LC_ALL",
        "TERM",
    )
    SAFE_ENV_KEY_RE: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    @classmethod
    def format_shell_env_exports(cls, env: dict[str, str] | None) -> str:
        """Format validated ``export KEY=VAL`` statements for POSIX shells."""
        if not env:
            return ""
        parts: list[str] = []
        for k, v in env.items():
            if not cls.SAFE_ENV_KEY_RE.match(k):
                raise ValueError(f"Invalid environment variable name: {k!r}.")
            parts.append(f"export {k}={shlex.quote(str(v))}")
        return "; ".join(parts)

    @classmethod
    def build_minimal_sandbox_env(
        cls,
        *,
        home_dir: str,
        manifest_env: dict[str, str],
        lease_env: dict[str, str],
    ) -> dict[str, str]:
        """Construct a sanitized environment without leaking host credentials."""
        env = {k: os.environ[k] for k in cls.SANDBOX_BASE_ENV_KEYS if k in os.environ}
        env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
        env["HOME"] = home_dir
        env.update(manifest_env)
        env.update(lease_env)
        return env

    @classmethod
    @abstractmethod
    def probe(cls) -> RuntimeCapabilities:
        """Inspect host OS/hardware capabilities and report availability."""

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        """Optional hook to pull images, build venvs, or prepare snapshots."""
        del manifest, env_dir
        return ArtifactRef()

    @abstractmethod
    async def spawn(
        self,
        manifest: EnvManifest,
        lease: LeaseSpec,
    ) -> RuntimeInstance:
        """Start a new isolated instance for ``lease``."""

    @abstractmethod
    async def destroy(self, instance: RuntimeInstance) -> None:
        """Idempotently terminate ``instance`` and reclaim its resources."""

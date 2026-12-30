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

"""Unified pure-Python Sandbox base class and reusable workspace/process mixins."""

from __future__ import annotations

import asyncio
import contextlib
import faulthandler
import logging
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from ..env import SandboxMode as SandboxMode
from ..manifest import EnvManifest, ResourceSpec


class IsolationLevel(str, Enum):
    """OS/container/VM isolation tier reported by a :class:`Sandbox`."""

    NONE = "none"
    OS = "os"
    CONTAINER = "container"
    VM = "vm"
    REMOTE = "remote"

    def __str__(self) -> str:
        return self.value


_SandboxSelfT = TypeVar("_SandboxSelfT", bound="Sandbox")


@dataclass(frozen=True)
class SandboxCapabilities:
    """Host capability report produced by :meth:`Sandbox.probe`."""

    isolation: IsolationLevel
    supports_pause: bool = False
    supports_env_host: bool = False
    supports_exec: bool = True
    available: bool = True
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.isolation, IsolationLevel):
            object.__setattr__(self, "isolation", IsolationLevel(self.isolation))


@dataclass(frozen=True)
class ArtifactRef:
    """Prepared sandbox artifact returned by :meth:`Sandbox.prepare`."""

    path: Path | None = None
    image: str | None = None
    python_executable: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SandboxSpec:
    """Per-instance launch specification passed to :meth:`Sandbox.start`."""

    instance_id: str
    task: dict[str, Any] = field(default_factory=dict)
    resources: ResourceSpec = field(default_factory=ResourceSpec)
    workdir: Path | None = None
    base_workdir: Path | None = None
    scratch_root: Path | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    network: bool | None = None
    env_dir: Path | None = None
    ports: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def validate_ports(ports: Mapping[str, int] | None) -> dict[str, int]:
        """Validate and normalize a logical ``{port_name: port_number}`` mapping."""
        if ports is None:
            return {}
        if not isinstance(ports, Mapping):
            raise ValueError(
                f"Expected mapping for sandbox ports, got {type(ports).__name__}."
            )
        normalized: dict[str, int] = {}
        for raw_name, raw_port in ports.items():
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError(
                    f"Expected non-empty string port name, got {raw_name!r}."
                )
            name = raw_name.strip()
            EnvManifest.validate_safe_name(name, field_name="ports key")
            if isinstance(raw_port, bool) or not isinstance(raw_port, int):
                raise ValueError(
                    f"Expected integer port for {name!r}, got {raw_port!r}."
                )
            if not (1 <= raw_port <= 65535):
                raise ValueError(
                    f"Expected port in [1, 65535] for {name!r}, got {raw_port}."
                )
            normalized[name] = raw_port
        return normalized

    def __post_init__(self) -> None:
        EnvManifest.validate_safe_name(
            self.instance_id, field_name="SandboxSpec.instance_id"
        )
        self.ports = self.validate_ports(self.ports)


@dataclass(frozen=True)
class ExecResult:
    """Structured result of executing a command inside a sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize command output fields to a plain dictionary."""
        return {
            "exit_code": int(self.exit_code),
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": bool(self.timed_out),
            "duration_s": float(self.duration_s),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecResult:
        """Construct an :class:`ExecResult` from a serialized dictionary."""
        return cls(
            exit_code=int(data.get("exit_code", 0)),
            stdout=str(data.get("stdout", "")),
            stderr=str(data.get("stderr", "")),
            timed_out=bool(data.get("timed_out", False)),
            duration_s=float(data.get("duration_s", 0.0)),
        )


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
    def _make_owner_writable(path: str | Path) -> None:
        """Add owner rwx/rw bits on a non-symlink path so non-root cleanup succeeds."""
        p = str(path)
        if os.path.islink(p):
            return
        with contextlib.suppress(OSError):
            st = os.lstat(p)
            add_bits = 0o700 if stat.S_ISDIR(st.st_mode) else 0o600
            if (st.st_mode & add_bits) != add_bits:
                os.chmod(p, stat.S_IMODE(st.st_mode) | add_bits)

    @classmethod
    def _rmtree_force(cls, path: Path, *, ignore_errors: bool = False) -> None:
        """Remove a directory tree, repairing read-only directories for non-root users."""

        def _on_error(func: Any, target: str, _exc_info: Any) -> None:
            parent = os.path.dirname(target)
            if parent:
                cls._make_owner_writable(parent)
            cls._make_owner_writable(target)
            try:
                func(target)
            except OSError:
                if not ignore_errors:
                    raise

        try:
            shutil.rmtree(path, onerror=_on_error)
        except OSError:
            if not ignore_errors:
                raise

    @classmethod
    def clear_directory(cls, directory: Path) -> None:
        """Remove every child entry inside ``directory`` while preserving the dir."""
        if not directory.is_dir():
            return
        cls._make_owner_writable(directory)
        for entry in directory.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                cls._rmtree_force(entry)
            else:
                try:
                    entry.unlink()
                except PermissionError:
                    cls._make_owner_writable(directory)
                    entry.unlink()

    @staticmethod
    def create_workspace(
        *,
        instance_id: str,
        base_workdir: Path | None = None,
        scratch_root: Path | None = None,
        explicit_workdir: Path | None = None,
    ) -> Path:
        """Create an isolated workspace directory, cloning ``base_workdir`` if set."""
        EnvManifest.validate_safe_name(instance_id, field_name="instance_id")
        if explicit_workdir is not None:
            workdir = Path(explicit_workdir).expanduser().resolve()
            workdir.mkdir(parents=True, exist_ok=True)
        else:
            if scratch_root is not None:
                root = Path(scratch_root).resolve()
                root.mkdir(parents=True, exist_ok=True)
            else:
                root = (
                    Path(tempfile.gettempdir()) / f"rlinf-env-workspaces-{os.getuid()}"
                ).resolve()
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                os.chmod(root, 0o700)
            workdir = (root / f"ws-{instance_id}").resolve()
            if root not in workdir.parents:
                raise ValueError(f"Workspace {workdir} escapes scratch root {root}.")
            if workdir.exists():
                CoWWorkspaceMixin._rmtree_force(workdir)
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

    @classmethod
    def remove_workspace(cls, workdir: Path) -> None:
        """Remove a workspace directory idempotently."""
        if workdir.exists():
            cls._rmtree_force(workdir, ignore_errors=True)


class ProcessGroupMixin:
    """Helpers for launching and reaping process groups cleanly."""

    @staticmethod
    def register_hang_dump_signal_handler() -> None:
        """Enable faulthandler and bind SIGUSR1 so timed-out children dump thread tracebacks."""
        target = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
        with contextlib.suppress(OSError, RuntimeError, ValueError, AttributeError):
            faulthandler.enable(file=target, all_threads=True)
        sigusr1 = getattr(signal, "SIGUSR1", None)
        if sigusr1 is not None:
            with contextlib.suppress(OSError, RuntimeError, ValueError, AttributeError):
                faulthandler.register(
                    sigusr1, file=target, all_threads=True, chain=False
                )

    @staticmethod
    def dump_hung_pid_tracebacks(
        pid: int | None,
        *,
        label: str,
        action: str,
        timeout_s: float | None,
        flush_wait_s: float = 0.2,
    ) -> None:
        """Ask a timed-out child PID to dump all-thread tracebacks via SIGUSR1 before kill."""
        if pid is None:
            return
        log = logging.getLogger(__name__)
        sigusr1 = getattr(signal, "SIGUSR1", None)
        if sigusr1 is None:
            log.warning("%s pid=%s timed out %s.", label, pid, action)
            return
        log.warning(
            "%s pid=%s timed out %s (timeout=%ss); requesting SIGUSR1 traceback dump before kill.",
            label,
            pid,
            action,
            timeout_s,
        )
        try:
            os.kill(pid, sigusr1)
        except OSError:
            return
        if flush_wait_s > 0.0:
            time.sleep(float(flush_wait_s))

    @staticmethod
    def terminate_pgid(pgid: int | None) -> None:
        """Terminate an entire process group directly by ``pgid`` (idempotent)."""
        if pgid is None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, signal.SIGKILL)

    @staticmethod
    def _pid_dead(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        if sys.platform == "linux":
            try:
                stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                if stat_text.rsplit(")", 1)[1].strip().split()[0] in {"Z", "X"}:
                    return True
            except OSError:
                return True
        return False

    @classmethod
    def watch_parent_death(
        cls,
        parent_pid: int,
        *,
        kill_group: bool = False,
        expect_direct_parent: bool = True,
        poll_interval_s: float = 0.2,
    ) -> threading.Event | None:
        """Watch ``parent_pid`` and terminate self (or own process group) if it exits.

        Returns a stop event to set on normal exit, or ``None`` if ``parent_pid``
        is already gone and the caller should exit immediately.
        """
        initial_ppid = os.getppid()

        def _is_parent_dead() -> bool:
            if expect_direct_parent:
                return os.getppid() != parent_pid
            return os.getppid() != initial_ppid or cls._pid_dead(parent_pid)

        if _is_parent_dead():
            return None

        stop_evt = threading.Event()

        def _watchdog() -> None:
            while not stop_evt.wait(poll_interval_s):
                if _is_parent_dead():
                    if kill_group:
                        if os.getpgrp() == os.getpid():
                            cls.terminate_pgid(os.getpid())
                        os._exit(1)
                    with contextlib.suppress(OSError):
                        os.kill(os.getpid(), signal.SIGTERM)
                    return

        threading.Thread(
            target=_watchdog,
            name="rlinf-parent-watch",
            daemon=True,
        ).start()
        return stop_evt

    @staticmethod
    def _pgid_alive(pgid: int) -> bool:
        """Return whether any process owned by this user still belongs to ``pgid``."""
        if os.name != "posix" or pgid <= 0:
            return False
        try:
            os.killpg(pgid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    @staticmethod
    async def run_subprocess_exec(
        argv: Sequence[str],
        *,
        cwd: Path,
        env: dict[str, str],
        timeout_s: float | None = None,
        active_procs: set[asyncio.subprocess.Process] | None = None,
        spawned_pgids: set[int] | None = None,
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
        if active_procs is not None:
            active_procs.add(proc)
        if spawned_pgids is not None and proc.pid:
            spawned_pgids.add(proc.pid)
        timed_out = False
        try:
            if timeout_s is not None:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout_s
                )
            else:
                stdout_b, stderr_b = await proc.communicate()
            exit_code = int(proc.returncode if proc.returncode is not None else -1)
        except asyncio.TimeoutError:
            timed_out = True
            ProcessGroupMixin.terminate_pgid(proc.pid)
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=2.0
                )
            except asyncio.TimeoutError:
                # A detached setsid grandchild may still hold pipe write FDs open;
                # close pipe transports so timeout enforcement never blocks indefinitely.
                transport = getattr(proc, "_transport", None)
                if transport is not None:
                    transport.close()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                stdout_b, stderr_b = b"", b""
            exit_code = -signal.SIGKILL
        except asyncio.CancelledError:
            ProcessGroupMixin.terminate_pgid(proc.pid)
            await proc.wait()
            raise
        finally:
            if active_procs is not None:
                active_procs.discard(proc)
            if spawned_pgids is not None:
                for pgid in list(spawned_pgids):
                    if not ProcessGroupMixin._pgid_alive(pgid):
                        spawned_pgids.discard(pgid)
        duration_s = loop.time() - start
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_s=duration_s,
        )

    @staticmethod
    async def terminate_active_procs(
        active_procs: set[asyncio.subprocess.Process],
        *,
        spawned_pgids: set[int] | None = None,
        wait_timeout_s: float = 5.0,
    ) -> int:
        """Kill all tracked command process groups and await exit; return count signalled."""
        procs = list(active_procs)
        signalled = 0
        killed_pgids: set[int] = set()
        for proc in procs:
            if proc.returncode is None:
                ProcessGroupMixin.terminate_pgid(proc.pid)
                if proc.pid:
                    killed_pgids.add(proc.pid)
                signalled += 1
        if spawned_pgids is not None:
            for pgid in list(spawned_pgids):
                if pgid not in killed_pgids and ProcessGroupMixin._pgid_alive(pgid):
                    ProcessGroupMixin.terminate_pgid(pgid)
                    signalled += 1
            spawned_pgids.clear()
        for proc in procs:
            if proc.returncode is None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=wait_timeout_s)
        return signalled


class Sandbox(ABC):
    """Unified typed sandbox contract serving as both blueprint and live instance.

    Constructing a concrete subclass (e.g. :class:`LocalSandbox`, :class:`NonoSandbox`,
    :class:`BwrapSandbox`, :class:`ContainerSandbox`) creates an unstarted blueprint
    that can be passed directly to :class:`EnvServer` or started standalone via
    ``async with sandbox:``.
    """

    name: ClassVar[str] = ""
    SANDBOX_BASE_ENV_KEYS: ClassVar[tuple[str, ...]] = (
        "PATH",
        "LANG",
        "LC_ALL",
        "TERM",
    )

    def __init__(
        self,
        *,
        cpu: float | None = None,
        memory_mb: int | None = None,
        pids_limit: int | None = None,
        network: bool | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
        ports: Mapping[str, int] | None = None,
    ) -> None:
        if cpu is not None:
            if isinstance(cpu, bool) or not isinstance(cpu, (int, float)) or cpu <= 0:
                raise ValueError(f"Expected cpu > 0, got {cpu!r}.")
        if memory_mb is not None:
            if (
                isinstance(memory_mb, bool)
                or not isinstance(memory_mb, int)
                or memory_mb <= 0
            ):
                raise ValueError(f"Expected integer memory_mb > 0, got {memory_mb!r}.")
        if pids_limit is not None:
            if (
                isinstance(pids_limit, bool)
                or not isinstance(pids_limit, int)
                or pids_limit <= 0
            ):
                raise ValueError(
                    f"Expected integer pids_limit > 0, got {pids_limit!r}."
                )
        if network is not None and not isinstance(network, bool):
            raise ValueError(f"Expected boolean network, got {network!r}.")
        if env_vars is not None and not isinstance(env_vars, Mapping):
            raise ValueError(f"Expected mapping for env_vars, got {env_vars!r}.")
        if warm_size is not None:
            if (
                isinstance(warm_size, bool)
                or not isinstance(warm_size, int)
                or warm_size < 0
            ):
                raise ValueError(f"Expected integer warm_size >= 0, got {warm_size!r}.")

        self.cpu: float | None = float(cpu) if cpu is not None else None
        self.memory_mb: int | None = int(memory_mb) if memory_mb is not None else None
        self.pids_limit: int | None = (
            int(pids_limit) if pids_limit is not None else None
        )
        self.network: bool | None = network
        self.env_vars: dict[str, str] = (
            {str(k): str(v) for k, v in env_vars.items()} if env_vars else {}
        )
        self.warm_size: int | None = int(warm_size) if warm_size is not None else None
        self.ports: dict[str, int] = SandboxSpec.validate_ports(ports)

        self.instance_id: str | None = None
        self.workdir: Path | None = None
        self.endpoints: dict[str, str] = {}
        self._started: bool = False
        self._alive: bool = False

    @property
    def sandbox_name(self) -> str:
        """Registered sandbox type name."""
        return self.name or type(self).__name__

    @property
    def is_started(self) -> bool:
        """Whether this instance has started."""
        return self._started

    @property
    def is_alive(self) -> bool:
        """Whether this instance is currently running."""
        return self._alive

    def _require_alive(self) -> None:
        if not self._alive:
            raise RuntimeError(
                f"Sandbox {self.instance_id!r} ({self.sandbox_name}) is not running."
            )

    def _require_unstarted(self) -> None:
        if self._started:
            raise RuntimeError(
                f"Sandbox {self.instance_id!r} ({self.sandbox_name}) has already been started."
            )

    def _resolve_resources(self, base: ResourceSpec) -> ResourceSpec:
        return ResourceSpec(
            cpu=self.cpu if self.cpu is not None else base.cpu,
            memory_mb=self.memory_mb if self.memory_mb is not None else base.memory_mb,
            pids_limit=(
                self.pids_limit if self.pids_limit is not None else base.pids_limit
            ),
        )

    def _resolve_network(self, manifest: EnvManifest | None, spec: SandboxSpec) -> bool:
        if spec.network is not None:
            return spec.network
        if self.network is not None:
            return self.network
        if manifest is not None:
            return manifest.network
        return False

    def _resolve_spec(
        self, manifest: EnvManifest | None, spec: SandboxSpec | None
    ) -> SandboxSpec:
        base_res = (
            spec.resources
            if spec is not None
            else (manifest.resources if manifest is not None else ResourceSpec())
        )
        merged_res = self._resolve_resources(base_res)
        if spec is None:
            return SandboxSpec(
                instance_id=f"sb-{uuid.uuid4().hex[:10]}",
                resources=merged_res,
                ports=dict(self.ports),
            )
        merged_ports = {**self.ports, **spec.ports}
        return SandboxSpec(
            instance_id=spec.instance_id,
            task=dict(spec.task),
            resources=merged_res,
            workdir=spec.workdir,
            base_workdir=spec.base_workdir,
            scratch_root=spec.scratch_root,
            env_vars=dict(spec.env_vars),
            network=spec.network,
            env_dir=spec.env_dir,
            ports=merged_ports,
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize declared sandbox settings to a plain mapping."""
        data: dict[str, Any] = {"type": self.sandbox_name}
        if self.cpu is not None:
            data["cpu"] = self.cpu
        if self.memory_mb is not None:
            data["memory_mb"] = self.memory_mb
        if self.pids_limit is not None:
            data["pids_limit"] = self.pids_limit
        if self.network is not None:
            data["network"] = self.network
        if self.env_vars:
            data["env_vars"] = dict(self.env_vars)
        if self.warm_size is not None:
            data["warm_size"] = self.warm_size
        if self.ports:
            data["ports"] = dict(self.ports)
        return data

    @classmethod
    def from_config(cls: type[_SandboxSelfT], data: Mapping[str, Any]) -> _SandboxSelfT:
        """Instantiate this sandbox class from a YAML/dict configuration."""
        kwargs = {k: v for k, v in data.items() if k != "type"}
        return cls(**kwargs)

    def clone(self: _SandboxSelfT) -> _SandboxSelfT:
        """Return a fresh unstarted copy with the same configuration."""
        return type(self).from_config(self.to_config())

    @classmethod
    def build_minimal_sandbox_env(
        cls,
        *,
        home_dir: str,
        manifest_env: Mapping[str, str] | None = None,
        sandbox_env: Mapping[str, str] | None = None,
        spec_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Construct a sanitized environment without leaking host credentials."""
        env = {k: os.environ[k] for k in cls.SANDBOX_BASE_ENV_KEYS if k in os.environ}
        env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
        env["HOME"] = home_dir
        if manifest_env:
            env.update(manifest_env)
        if sandbox_env:
            env.update(sandbox_env)
        if spec_env:
            env.update(spec_env)
        return env

    @classmethod
    @abstractmethod
    def probe(cls) -> SandboxCapabilities:
        """Inspect host OS/hardware capabilities and report availability."""

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        """Optional hook to pull images, resolve venvs, or prepare artifacts."""
        del manifest, env_dir
        return ArtifactRef()

    def requires_task_start(self, manifest: EnvManifest | None = None) -> bool:
        """Return whether starting this sandbox depends on per-task spec parameters."""
        del manifest
        return False

    def is_recyclable(self) -> bool:
        """Return whether this running sandbox can be safely recycled across episodes."""
        return True

    @abstractmethod
    async def start(
        self: _SandboxSelfT,
        manifest: EnvManifest | None = None,
        spec: SandboxSpec | None = None,
    ) -> _SandboxSelfT:
        """Start this isolated sandbox and return ``self``."""

    @abstractmethod
    async def close(self) -> None:
        """Idempotently terminate this sandbox and reclaim its resources."""

    async def __aenter__(self: _SandboxSelfT) -> _SandboxSelfT:
        return await self.start()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()

    def host_env(
        self,
        env_fn: Any,
        *,
        manifest: EnvManifest | None = None,
        spec: SandboxSpec | None = None,
        default_num_envs: int = 1,
        cfg: Any = None,
        device: Any = None,
    ) -> Any:
        """Host a Python :class:`Env` or :class:`VectorEnv` inside this sandbox (optional)."""
        del env_fn, manifest, spec, default_num_envs, cfg, device
        raise NotImplementedError(
            f"Sandbox {self.sandbox_name!r} does not support host_env()."
        )

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Execute a shell string or argv sequence inside the sandbox."""
        del command, timeout_s, cwd, env
        raise NotImplementedError(
            f"Sandbox {self.sandbox_name!r} does not support exec()."
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        """Write raw bytes to ``rel_path`` relative to the workspace root."""
        del rel_path, content
        raise NotImplementedError(
            f"Sandbox {self.sandbox_name!r} does not support put_file()."
        )

    async def get_file(self, rel_path: str) -> bytes:
        """Read raw bytes from ``rel_path`` relative to the workspace root."""
        del rel_path
        raise NotImplementedError(
            f"Sandbox {self.sandbox_name!r} does not support get_file()."
        )

    @abstractmethod
    async def health(self) -> bool:
        """Return whether the sandbox is alive and accepting operations."""

    async def terminate_active_execs(self) -> None:
        """Terminate and reap any commands currently running inside this sandbox."""
        return None

    async def reset(self) -> None:
        """Clear transient episode state so warm recycling never leaks data."""
        raise NotImplementedError(
            f"Sandbox {self.sandbox_name!r} does not support reset()."
        )

    async def pause(self) -> None:
        """Suspend CPU/GPU usage while preserving sandbox state (optional)."""
        raise NotImplementedError(
            f"Sandbox {self.sandbox_name!r} does not support pause()."
        )

    async def resume(self) -> None:
        """Resume a previously paused sandbox (optional)."""
        raise NotImplementedError(
            f"Sandbox {self.sandbox_name!r} does not support resume()."
        )


_LocalWorkspaceSelfT = TypeVar("_LocalWorkspaceSelfT", bound="LocalWorkspaceSandbox")


class LocalWorkspaceSandbox(Sandbox, CoWWorkspaceMixin, ProcessGroupMixin):
    """Shared base for local host-workspace sandboxes (``local``, ``nono``, ``bwrap``)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._runtime_env: dict[str, str] = {}
        self._owns_workdir: bool = False
        self._active_procs: set[asyncio.subprocess.Process] = set()
        self._spawned_pgids: set[int] = set()

    async def _exec_tracked(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: dict[str, str],
        timeout_s: float | None = None,
    ) -> ExecResult:
        """Execute ``argv`` while tracking both foreground and lingering session process groups."""
        return await self.run_subprocess_exec(
            argv,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            active_procs=self._active_procs,
            spawned_pgids=self._spawned_pgids,
        )

    async def start(
        self: _LocalWorkspaceSelfT,
        manifest: EnvManifest | None = None,
        spec: SandboxSpec | None = None,
    ) -> _LocalWorkspaceSelfT:
        """Initialize the local workspace directory and mark the sandbox running."""
        self._require_unstarted()
        resolved = self._resolve_spec(manifest, spec)
        workdir = self._init_local_workspace(resolved)
        self._runtime_env = self.build_minimal_sandbox_env(
            home_dir=str(workdir),
            manifest_env=manifest.env_vars if manifest is not None else None,
            sandbox_env=self.env_vars,
            spec_env=resolved.env_vars,
        )
        return self

    def _init_local_workspace(self, spec: SandboxSpec) -> Path:
        workdir = self.create_workspace(
            instance_id=spec.instance_id,
            base_workdir=spec.base_workdir,
            scratch_root=spec.scratch_root,
            explicit_workdir=spec.workdir,
        )
        self.instance_id = spec.instance_id
        self.workdir = workdir
        self.endpoints = {
            name: f"127.0.0.1:{port}" for name, port in spec.ports.items()
        }
        self._owns_workdir = spec.workdir is None
        self._started = True
        self._alive = True
        return workdir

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
        return await self._exec_tracked(
            argv,
            cwd=run_cwd,
            env=merged_env,
            timeout_s=timeout_s,
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        self._require_alive()
        assert self.workdir is not None
        target = CoWWorkspaceMixin.resolve_safe_path(self.workdir, rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    async def get_file(self, rel_path: str) -> bytes:
        self._require_alive()
        assert self.workdir is not None
        target = CoWWorkspaceMixin.resolve_safe_path(self.workdir, rel_path)
        return target.read_bytes()

    async def health(self) -> bool:
        return self._alive and self.workdir is not None and self.workdir.is_dir()

    async def terminate_active_execs(self) -> None:
        await self.terminate_active_procs(
            self._active_procs,
            spawned_pgids=self._spawned_pgids,
        )

    async def reset(self) -> None:
        self._require_alive()
        assert self.workdir is not None
        await self.terminate_active_execs()
        CoWWorkspaceMixin.clear_directory(self.workdir)

    async def close(self) -> None:
        self._alive = False
        self.endpoints = {}
        await self.terminate_active_execs()
        if self._owns_workdir and self.workdir is not None:
            self.remove_workspace(self.workdir)
        self._owns_workdir = False

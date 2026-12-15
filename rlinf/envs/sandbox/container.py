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

"""L2 OCI container sandbox (Docker / Podman) with optional ``rlinf-envd`` mount."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from ..install.manifest import EnvManifest
from .base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    LeaseSpec,
    Sandbox,
    SandboxCapabilities,
)
from .envd import EnvdClient
from .registry import SandboxRegistry


@SandboxRegistry.register("container")
class ContainerSandbox(Sandbox, CoWWorkspaceMixin):
    """L2 OCI container sandbox mounting ``rlinf-envd`` read-only outside ``/workspace``."""

    name = "container"
    DEFAULT_IMAGE: ClassVar[str] = "python:3.11-slim"

    def __init__(
        self,
        *,
        image: str | None = None,
        cpu: float | None = None,
        memory_mb: int | None = None,
        pids_limit: int | None = None,
        network: bool | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(
            cpu=cpu,
            memory_mb=memory_mb,
            pids_limit=pids_limit,
            network=network,
            env_vars=env_vars,
            warm_size=warm_size,
        )
        if image is not None:
            if not isinstance(image, str) or not image.strip():
                raise ValueError(f"Expected non-empty string for image, got {image!r}.")
            image = image.strip()
        self.image: str | None = image
        self.container_id: str | None = None
        self._cli: str = ""
        self._owns_workdir: bool = False
        self._envd: EnvdClient | None = None
        self._sock_dir: Path | None = None
        self._paused: bool = False

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.image is not None:
            data["image"] = self.image
        return data

    @staticmethod
    def _detect_cli() -> tuple[str | None, str | None]:
        reasons: list[str] = []
        for candidate in ("docker", "podman"):
            cli = shutil.which(candidate)
            if cli is None:
                continue
            proc = subprocess.run(
                [cli, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                return cli, None
            reason = (proc.stderr or proc.stdout).strip()
            reasons.append(f"{candidate} daemon unreachable: {reason}")
        if reasons:
            return None, "; ".join(reasons)
        return None, "Neither `docker` nor `podman` found in PATH"

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        cli, reason = cls._detect_cli()
        return SandboxCapabilities(
            isolation="container",
            supports_snapshot=False,
            supports_fork=True,
            supports_pause=True,
            supports_gpu=False,
            supports_vectorized=False,
            uses_envd=True,
            available=cli is not None,
            reason=reason,
        )

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        del env_dir
        image = self.image or manifest.image or self.DEFAULT_IMAGE
        return ArtifactRef(image=image)

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> ContainerSandbox:
        self._require_unstarted()
        cli, reason = self._detect_cli()
        if cli is None:
            raise RuntimeError(f"Container sandbox unavailable: {reason}")

        resolved = self._resolve_lease(manifest, lease)
        image = (
            self.image
            or (manifest.image if manifest is not None else None)
            or self.DEFAULT_IMAGE
        )
        workdir = self.create_workspace(
            lease_id=resolved.lease_id,
            base_workdir=resolved.base_workdir,
            scratch_root=resolved.scratch_root,
            explicit_workdir=resolved.workdir,
        )
        if resolved.workdir is None:
            # Allow non-root OCI image USERs to write inside /workspace.
            with contextlib.suppress(OSError):
                os.chmod(workdir, 0o777)
            if resolved.base_workdir is not None:
                self._make_workspace_world_writable(workdir)
        envd_client: EnvdClient | None = None
        sock_dir: Path | None = None
        uds_path: Path | None = None
        container_id: str | None = None
        container_name = f"rlinf-{uuid.uuid4().hex[:16]}"
        proc: asyncio.subprocess.Process | None = None
        try:
            network = self._resolve_network(manifest, resolved)
            res = resolved.resources

            argv = [
                cli,
                "run",
                "-d",
                "--name",
                container_name,
                "--cpus",
                str(res.cpu),
                "--memory",
                f"{res.memory_mb}m",
                "--pids-limit",
                str(res.pids_limit),
                "-v",
                f"{workdir}:/workspace",
                "-w",
                "/workspace",
            ]
            if not network:
                argv.extend(["--network", "none"])

            merged_env: dict[str, str] = {}
            if manifest is not None:
                merged_env.update(manifest.env_vars)
            merged_env.update(self.env_vars)
            merged_env.update(resolved.env_vars)
            for k, v in merged_env.items():
                argv.extend(["-e", f"{k}={v}"])

            if (
                resolved.envd_binary is not None
                and Path(resolved.envd_binary).is_file()
            ):
                # Keep sock_dir 0o700 so other host users cannot traverse it,
                # while bind-mounting a 0o777 subdir so non-root container USERs
                # can bind /run/rlinf-envd/envd.sock and sun_path stays < 108 B.
                sock_dir = Path(tempfile.mkdtemp(prefix="rlinf-ed-"))
                sock_mount = sock_dir / "s"
                sock_mount.mkdir(mode=0o777)
                os.chmod(sock_mount, 0o777)
                uds_path = sock_mount / "envd.sock"
                argv.extend(
                    [
                        "-v",
                        f"{Path(resolved.envd_binary).resolve()}:/rlinf-envd:ro",
                        "-v",
                        f"{sock_mount}:/run/rlinf-envd",
                        "--entrypoint",
                        "/rlinf-envd",
                        image,
                        "--uds",
                        "/run/rlinf-envd/envd.sock",
                        "--workspace",
                        "/workspace",
                    ]
                )
                envd_client = EnvdClient(uds_path)
            else:
                argv.extend(["--entrypoint", "/bin/sh", image, "-c", "sleep infinity"])

            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to start container ({image}): "
                    f"{stderr_b.decode('utf-8', errors='replace').strip()}"
                )
            container_id = stdout_b.decode("utf-8").strip()

            if envd_client is not None:
                ready = await self._wait_container_envd_ready(
                    cli, container_id, envd_client, uds_path, timeout_s=10.0
                )
                if not ready:
                    logs = await self._container_logs(cli, container_id)
                    detail = f" Container output: {logs}" if logs else ""
                    raise RuntimeError(
                        f"rlinf-envd inside container {container_id} did not become "
                        f"ready at {uds_path}.{detail}"
                    )
        except BaseException:
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()
            try:
                if proc is not None or container_id is not None:
                    with contextlib.suppress(Exception):
                        await self._rm_container(cli, container_id or container_name)
            finally:
                if sock_dir is not None:
                    shutil.rmtree(sock_dir, ignore_errors=True)
                if resolved.workdir is None:
                    self.remove_workspace(workdir)
            raise

        self.instance_id = resolved.lease_id
        self.workdir = workdir
        self.container_id = container_id
        self._cli = cli
        self._owns_workdir = resolved.workdir is None
        self._envd = envd_client
        self._sock_dir = sock_dir
        self._started = True
        self._alive = True
        self._paused = False
        return self

    @staticmethod
    def _make_workspace_world_writable(root: Path) -> None:
        """Grant rw (and +x for dirs/executables) on cloned entries without following symlinks."""
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            for name in dirnames:
                p = dp / name
                if p.is_symlink():
                    continue
                with contextlib.suppress(OSError):
                    mode = stat.S_IMODE(p.lstat().st_mode)
                    os.chmod(p, mode | 0o777)
            for name in filenames:
                p = dp / name
                if p.is_symlink():
                    continue
                with contextlib.suppress(OSError):
                    mode = stat.S_IMODE(p.lstat().st_mode)
                    extra = 0o777 if (mode & 0o111) else 0o666
                    os.chmod(p, mode | extra)

    async def close(self) -> None:
        self._alive = False
        self._paused = False
        container_id = self.container_id
        self.container_id = None
        self._envd = None
        cli = self._cli
        sock_dir = self._sock_dir
        self._sock_dir = None
        owns_workdir = self._owns_workdir
        self._owns_workdir = False
        try:
            if container_id is not None and cli:
                await self._rm_container(cli, container_id)
        finally:
            if sock_dir is not None:
                shutil.rmtree(sock_dir, ignore_errors=True)
            if owns_workdir and self.workdir is not None:
                self.remove_workspace(self.workdir)

    async def _kill_in_container_exec(self, exec_tag: str) -> None:
        assert self.container_id is not None
        kill_cmd = (
            f"for f in /proc/[0-9]*/environ; do "
            f"grep -q 'RLINF_EXEC_ID={exec_tag}' \"$f\" 2>/dev/null && "
            f'kill -9 "$(echo "$f" | cut -d/ -f3)" 2>/dev/null; done; true'
        )
        proc = await asyncio.create_subprocess_exec(
            self._cli,
            "exec",
            self.container_id,
            "/bin/sh",
            "-c",
            kill_cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()

    def _require_running(self) -> None:
        self._require_alive()
        if self._paused:
            raise RuntimeError(
                f"ContainerSandbox {self.instance_id!r} is paused; call resume() first."
            )

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_running()
        assert self.workdir is not None
        assert self.container_id is not None
        if cwd is not None:
            safe = CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
            rel = safe.relative_to(self.workdir.resolve())
            cwd_in_container = (
                f"/workspace/{rel.as_posix()}" if str(rel) != "." else "/workspace"
            )
        else:
            cwd_in_container = "/workspace"

        if self._envd is not None:
            cmd_str = (
                command
                if isinstance(command, str)
                else shlex.join(str(c) for c in command)
            )
            return await self._envd.exec(
                cmd_str, timeout_s=timeout_s, cwd=cwd_in_container, env=env
            )

        exec_tag = uuid.uuid4().hex[:12]
        argv = [
            self._cli,
            "exec",
            "-w",
            cwd_in_container,
            "-e",
            f"RLINF_EXEC_ID={exec_tag}",
        ]
        if env:
            for k, v in env.items():
                argv.extend(["-e", f"{k}={v}"])
        argv.append(self.container_id)
        if isinstance(command, str):
            argv.extend(["/bin/sh", "-c", command])
        else:
            argv.extend(str(c) for c in command)

        loop = asyncio.get_running_loop()
        start = loop.time()
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_s
            )
            exit_code = int(proc.returncode if proc.returncode is not None else -1)
        except asyncio.TimeoutError:
            timed_out = True
            proc.kill()
            stdout_b, stderr_b = await proc.communicate()
            await self._kill_in_container_exec(exec_tag)
            exit_code = -9
        except asyncio.CancelledError:
            proc.kill()
            await proc.wait()
            await self._kill_in_container_exec(exec_tag)
            raise
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_s=loop.time() - start,
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        self._require_running()
        assert self.workdir is not None
        target = CoWWorkspaceMixin.resolve_safe_path(self.workdir, rel_path)
        if self._envd is not None:
            rel = target.relative_to(self.workdir.resolve()).as_posix()
            await self._envd.put_file(f"/workspace/{rel}", content)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    async def get_file(self, rel_path: str) -> bytes:
        self._require_running()
        assert self.workdir is not None
        target = CoWWorkspaceMixin.resolve_safe_path(self.workdir, rel_path)
        if self._envd is not None:
            rel = target.relative_to(self.workdir.resolve()).as_posix()
            return await self._envd.get_file(f"/workspace/{rel}")
        return target.read_bytes()

    async def health(self) -> bool:
        if not self._alive or self.container_id is None or self._paused:
            return False
        if self._envd is not None:
            return await self._envd.health()
        proc = await asyncio.create_subprocess_exec(
            self._cli,
            "inspect",
            "-f",
            "{{.State.Running}} {{.State.Paused}}",
            self.container_id,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, _ = await proc.communicate()
        return proc.returncode == 0 and stdout_b.strip() == b"true false"

    async def reset(self) -> None:
        self._require_running()
        assert self.workdir is not None
        if self._envd is not None:
            await self._envd.reset()
        else:
            CoWWorkspaceMixin.clear_directory(self.workdir)

    async def pause(self) -> None:
        self._require_alive()
        if self._paused:
            return
        assert self.container_id is not None
        proc = await asyncio.create_subprocess_exec(
            self._cli,
            "pause",
            self.container_id,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_b = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed pausing container {self.container_id}: "
                f"{stderr_b.decode('utf-8', errors='replace').strip()}"
            )
        self._paused = True

    async def resume(self) -> None:
        self._require_alive()
        if not self._paused:
            return
        assert self.container_id is not None
        proc = await asyncio.create_subprocess_exec(
            self._cli,
            "unpause",
            self.container_id,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_b = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed unpausing container {self.container_id}: "
                f"{stderr_b.decode('utf-8', errors='replace').strip()}"
            )
        self._paused = False

    @staticmethod
    async def _container_logs(cli: str, container_id: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            cli,
            "logs",
            "--tail",
            "50",
            container_id,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out_b, _ = await proc.communicate()
        return out_b.decode("utf-8", errors="replace").strip()[:1000]

    @classmethod
    async def _wait_container_envd_ready(
        cls,
        cli: str,
        container_id: str,
        envd_client: EnvdClient,
        uds_path: Path,
        *,
        timeout_s: float = 10.0,
    ) -> bool:
        deadline = asyncio.get_running_loop().time() + timeout_s
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            if await envd_client.wait_ready(timeout_s=min(0.25, remaining)):
                return True
            proc = await asyncio.create_subprocess_exec(
                cli,
                "inspect",
                "-f",
                "{{.State.Running}}",
                container_id,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out_b, _ = await proc.communicate()
            if (
                proc.returncode == 0
                and out_b.decode("utf-8", errors="replace").strip().lower() == "false"
            ):
                logs = await cls._container_logs(cli, container_id)
                detail = f" Container output: {logs}" if logs else ""
                raise RuntimeError(
                    f"rlinf-envd container {container_id} exited before becoming "
                    f"ready at {uds_path}.{detail}"
                )

    @staticmethod
    async def _rm_container(cli: str, container_id: str) -> None:
        proc = await asyncio.create_subprocess_exec(
            cli,
            "rm",
            "-f",
            container_id,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()

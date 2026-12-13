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

"""L2 OCI container runtime driver (Docker / Podman) with optional ``rlinf-envd`` mount."""

from __future__ import annotations

import asyncio
import shlex
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

from ..manifest import EnvManifest
from .base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    LeaseSpec,
    RuntimeCapabilities,
    RuntimeDriver,
    RuntimeInstance,
)
from .envd_client import EnvdClient
from .registry import RuntimeRegistry


class ContainerRuntimeInstance(RuntimeInstance):
    """Running OCI container instance managed via ``rlinf-envd`` UDS or ``exec``."""

    def __init__(
        self,
        *,
        instance_id: str,
        container_id: str,
        cli: str,
        workdir: Path,
        owns_workdir: bool,
        envd_client: EnvdClient | None = None,
        sock_dir: Path | None = None,
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name="container",
            workdir=workdir,
        )
        self.container_id = container_id
        self._cli = cli
        self._owns_workdir = owns_workdir
        self._envd = envd_client
        self._sock_dir = sock_dir
        self._alive = True

    def _require_alive(self) -> None:
        if not self._alive:
            raise RuntimeError(
                f"ContainerRuntimeInstance {self.instance_id!r} has been destroyed."
            )

    async def _kill_in_container_exec(self, exec_tag: str) -> None:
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
            cwd_in_container = (
                f"/workspace/{rel.as_posix()}" if str(rel) != "." else "/workspace"
            )
        else:
            cwd_in_container = "/workspace"

        if self._envd is not None and not env:
            cmd_str = (
                command
                if isinstance(command, str)
                else shlex.join(str(c) for c in command)
            )
            return await self._envd.exec(
                cmd_str, timeout_s=timeout_s, cwd=cwd_in_container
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
        self._require_alive()
        target = CoWWorkspaceMixin.resolve_safe_path(self.workdir, rel_path)
        if self._envd is not None:
            rel = target.relative_to(self.workdir.resolve()).as_posix()
            await self._envd.put_file(f"/workspace/{rel}", content)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    async def get_file(self, rel_path: str) -> bytes:
        self._require_alive()
        target = CoWWorkspaceMixin.resolve_safe_path(self.workdir, rel_path)
        if self._envd is not None:
            rel = target.relative_to(self.workdir.resolve()).as_posix()
            return await self._envd.get_file(f"/workspace/{rel}")
        return target.read_bytes()

    async def health(self) -> bool:
        if not self._alive:
            return False
        if self._envd is not None:
            return await self._envd.health()
        proc = await asyncio.create_subprocess_exec(
            self._cli,
            "inspect",
            "-f",
            "{{.State.Running}}",
            self.container_id,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, _ = await proc.communicate()
        return proc.returncode == 0 and stdout_b.strip() == b"true"

    async def reset(self) -> None:
        self._require_alive()
        if self._envd is not None:
            await self._envd.reset()
        else:
            CoWWorkspaceMixin.clear_directory(self.workdir)

    async def pause(self) -> None:
        self._require_alive()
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

    async def resume(self) -> None:
        self._require_alive()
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


@RuntimeRegistry.register("container")
class ContainerRuntime(RuntimeDriver, CoWWorkspaceMixin):
    """L2 container runtime mounting ``rlinf-envd`` read-only outside ``/workspace``."""

    name = "container"
    DEFAULT_IMAGE: ClassVar[str] = "python:3.11-slim"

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
    def probe(cls) -> RuntimeCapabilities:
        cli, reason = cls._detect_cli()
        return RuntimeCapabilities(
            isolation="container",
            supports_snapshot=False,
            supports_fork=True,
            supports_pause=True,
            supports_gpu=False,
            supports_vectorized=False,
            available=cli is not None,
            reason=reason,
        )

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        del env_dir
        image = manifest.image or self.DEFAULT_IMAGE
        return ArtifactRef(image=image)

    async def spawn(
        self,
        manifest: EnvManifest,
        lease: LeaseSpec,
    ) -> ContainerRuntimeInstance:
        cli, reason = self._detect_cli()
        if cli is None:
            raise RuntimeError(f"Container runtime unavailable: {reason}")

        image = manifest.image or self.DEFAULT_IMAGE
        workdir = self.create_workspace(
            lease_id=lease.lease_id,
            base_workdir=lease.base_workdir,
            scratch_root=lease.scratch_root,
            explicit_workdir=lease.workdir,
        )
        network = manifest.network if lease.network is None else lease.network
        res = lease.resources

        container_name = f"rlinf-{uuid.uuid4().hex[:16]}"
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

        merged_env = dict(manifest.env_vars)
        merged_env.update(lease.env_vars)
        for k, v in merged_env.items():
            argv.extend(["-e", f"{k}={v}"])

        envd_client: EnvdClient | None = None
        sock_dir: Path | None = None
        uds_path: Path | None = None
        container_id: str | None = None
        proc: asyncio.subprocess.Process | None = None
        try:
            if lease.envd_binary is not None and Path(lease.envd_binary).is_file():
                # Mount the control socket in a separate short temp directory outside
                # /workspace so untrusted workspace operations and CoW forks never
                # touch or copy the daemon socket and sun_path stays under 108 bytes.
                sock_dir = Path(tempfile.mkdtemp(prefix="rlinf-ed-"))
                uds_path = sock_dir / "envd.sock"
                argv.extend(
                    [
                        "-v",
                        f"{Path(lease.envd_binary).resolve()}:/rlinf-envd:ro",
                        "-v",
                        f"{sock_dir}:/run/rlinf-envd",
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
                argv.extend([image, "/bin/sh", "-c", "sleep infinity"])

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
                await self._rm_container(cli, container_id or container_name)
            finally:
                if sock_dir is not None:
                    shutil.rmtree(sock_dir, ignore_errors=True)
                if lease.workdir is None:
                    self.remove_workspace(workdir)
            raise

        return ContainerRuntimeInstance(
            instance_id=lease.lease_id,
            container_id=container_id,
            cli=cli,
            workdir=workdir,
            owns_workdir=lease.workdir is None,
            envd_client=envd_client,
            sock_dir=sock_dir,
        )

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, ContainerRuntimeInstance):
            instance._alive = False
            try:
                await self._rm_container(instance._cli, instance.container_id)
            finally:
                if instance._sock_dir is not None:
                    shutil.rmtree(instance._sock_dir, ignore_errors=True)
                if instance._owns_workdir:
                    self.remove_workspace(instance.workdir)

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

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

"""Pure-Python L2 OCI container sandbox (Docker / Podman).

Uses native ``docker``/``podman`` commands for process execution, health checks,
and pause/resume while performing file I/O directly on the host bind-mounted
``/workspace`` directory.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import string
import subprocess
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from ..manifest import EnvManifest
from .base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    IsolationLevel,
    ProcessGroupMixin,
    Sandbox,
    SandboxCapabilities,
    SandboxSpec,
)
from .registry import SandboxRegistry


@SandboxRegistry.register("container")
class ContainerSandbox(Sandbox, CoWWorkspaceMixin, ProcessGroupMixin):
    """L2 OCI container sandbox backed by native ``docker`` or ``podman``."""

    name = "container"
    DEFAULT_IMAGE: ClassVar[str] = "python:3.11-slim"
    _KEEPALIVE_CMD: ClassVar[tuple[str, ...]] = (
        "/bin/sh",
        "-c",
        "trap 'exit 0' TERM INT; while :; do sleep 60 & wait $!; done",
    )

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
        ports: Mapping[str, int] | None = None,
        publish_host: str = "127.0.0.1",
    ) -> None:
        super().__init__(
            cpu=cpu,
            memory_mb=memory_mb,
            pids_limit=pids_limit,
            network=network,
            env_vars=env_vars,
            warm_size=warm_size,
            ports=ports,
        )
        if image is not None:
            if not isinstance(image, str) or not image.strip():
                raise ValueError(f"Expected non-empty string for image, got {image!r}.")
            image = image.strip()
        if not isinstance(publish_host, str) or not publish_host.strip():
            raise ValueError(
                f"Expected non-empty string for publish_host, got {publish_host!r}."
            )
        self.image: str | None = image
        self.publish_host: str = publish_host.strip()
        self.container_id: str | None = None
        self._cli: str = ""
        self._owns_workdir: bool = False
        self._paused: bool = False
        self._tainted: bool = False
        self._executed: bool = False
        self._active_procs: set[asyncio.subprocess.Process] = set()

    def is_recyclable(self) -> bool:
        """Executed or paused containers must not be recycled into the warm standby pool."""
        return not self._tainted and not self._executed and not self._paused

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.image is not None:
            data["image"] = self.image
        if self.publish_host != "127.0.0.1":
            data["publish_host"] = self.publish_host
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
            isolation=IsolationLevel.CONTAINER,
            supports_pause=True,
            available=cli is not None,
            reason=reason,
        )

    def _effective_image(self, manifest: EnvManifest | None = None) -> str:
        return (
            self.image
            or (manifest.image if manifest is not None else None)
            or self.DEFAULT_IMAGE
        )

    def requires_task_start(self, manifest: EnvManifest | None = None) -> bool:
        image = self._effective_image(manifest)
        try:
            return any(
                field_name is not None
                for _, field_name, _, _ in string.Formatter().parse(image)
            )
        except ValueError:
            return True

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        del env_dir
        return ArtifactRef(image=self._effective_image(manifest))

    def build_run_command(
        self,
        *,
        cli: str,
        image: str,
        workdir: Path,
        spec: SandboxSpec,
        network: bool,
        env_vars: Mapping[str, str],
        container_name: str | None = None,
        cidfile: Path | None = None,
    ) -> list[str]:
        """Assemble the ``docker``/``podman run`` command for a container instance."""
        resolved_name = container_name or f"rlinf-{spec.instance_id}"
        argv = [
            cli,
            "run",
            "-d",
            "--rm",
            "--name",
            resolved_name,
        ]
        if cidfile is not None:
            argv.extend(["--cidfile", str(cidfile)])
        argv.extend(
            [
                "--cpus",
                f"{spec.resources.cpu:g}",
                "--memory",
                f"{spec.resources.memory_mb}m",
                "--pids-limit",
                str(spec.resources.pids_limit),
                "-v",
                f"{workdir}:/workspace:rw",
                "-w",
                "/workspace",
            ]
        )
        if not network:
            if spec.ports:
                raise ValueError(
                    f"ContainerSandbox cannot expose ports {sorted(spec.ports)} "
                    "with network=False; set network=True."
                )
            argv.extend(["--network", "none"])
        else:
            host_part = (
                f"[{self.publish_host}]"
                if ":" in self.publish_host and not self.publish_host.startswith("[")
                else self.publish_host
            )
            for _name, container_port in sorted(spec.ports.items()):
                argv.extend(["-p", f"{host_part}::{container_port}"])
        for key, value in sorted(env_vars.items()):
            argv.extend(["-e", f"{key}={value}"])
        argv.extend(["--entrypoint", ""])
        argv.append(image)
        argv.extend(self._KEEPALIVE_CMD)
        return argv

    @staticmethod
    def build_exec_command(
        *,
        cli: str,
        container_id: str,
        command: str | Sequence[str],
        cwd_in_container: str = "/workspace",
        env: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Assemble a ``docker``/``podman exec`` argv targeting ``container_id``."""
        inner = (
            ["/bin/sh", "-c", command]
            if isinstance(command, str)
            else [str(arg) for arg in command]
        )
        argv = [cli, "exec", "-w", cwd_in_container]
        if env:
            for key, value in sorted(env.items()):
                argv.extend(["-e", f"{key}={value}"])
        argv.append(container_id)
        argv.extend(inner)
        return argv

    async def _run_cli(self, argv: Sequence[str]) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await proc.communicate()
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
            raise
        return (
            int(proc.returncode if proc.returncode is not None else -1),
            stdout_b.decode("utf-8", errors="replace"),
            stderr_b.decode("utf-8", errors="replace"),
        )

    async def start(
        self,
        manifest: EnvManifest | None = None,
        spec: SandboxSpec | None = None,
    ) -> ContainerSandbox:
        self._require_unstarted()
        cli, reason = await asyncio.to_thread(self._detect_cli)
        if cli is None:
            raise RuntimeError(f"Container sandbox unavailable: {reason}")

        resolved = self._resolve_spec(manifest, spec)
        image = self._effective_image(manifest)
        if "{" in image:
            try:
                image = image.format(**resolved.task)
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"Failed to format container image template {image!r} with task keys "
                    f"{sorted(resolved.task)}: {exc}"
                ) from exc

        workdir = self.create_workspace(
            instance_id=resolved.instance_id,
            base_workdir=resolved.base_workdir,
            scratch_root=resolved.scratch_root,
            explicit_workdir=resolved.workdir,
        )
        owns_workdir = resolved.workdir is None
        container_name = f"rlinf-{resolved.instance_id}-{uuid.uuid4().hex[:8]}"
        cid_path = Path(tempfile.gettempdir()) / f"{container_name}.cid"
        with contextlib.suppress(OSError):
            cid_path.unlink()
        created_id: str | None = None
        run_rc: int | None = None
        try:
            network = self._resolve_network(manifest, resolved)
            merged_env: dict[str, str] = {}
            if manifest is not None:
                merged_env.update(manifest.env_vars)
            merged_env.update(self.env_vars)
            merged_env.update(resolved.env_vars)

            argv = self.build_run_command(
                cli=cli,
                image=image,
                workdir=workdir,
                spec=resolved,
                network=network,
                env_vars=merged_env,
                container_name=container_name,
                cidfile=cid_path,
            )
            rc, stdout, stderr = await self._run_cli(argv)
            run_rc = rc
            if cid_path.is_file():
                created_id = cid_path.read_text(encoding="utf-8").strip() or None
            if rc != 0:
                raise RuntimeError(
                    f"Failed to start container ({image}) via {cli}: "
                    f"{(stderr or stdout).strip()}"
                )
            lines = stdout.strip().splitlines()
            container_id = (lines[-1].strip() if lines else "") or (created_id or "")
            if not container_id:
                raise RuntimeError(
                    f"Container startup via {cli} returned no container ID."
                )
            created_id = container_id
            endpoints: dict[str, str] = {}
            for port_name, container_port in sorted(resolved.ports.items()):
                prc, pout, perr = await self._run_cli(
                    [cli, "port", container_id, f"{container_port}/tcp"]
                )
                if prc != 0 or not pout.strip():
                    raise RuntimeError(
                        f"Failed resolving published port {port_name!r} "
                        f"({container_port}/tcp) for container {container_id}: "
                        f"{(perr or pout).strip()}"
                    )
                endpoints[port_name] = self._parse_published_port_line(
                    pout.strip().splitlines()[0],
                    fallback_host=self.publish_host,
                )
        except BaseException:
            try:
                cleanup_target = created_id or (
                    container_name if run_rc != 125 else None
                )
                if cleanup_target is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(
                            self._run_cli([cli, "rm", "-f", cleanup_target])
                        )
            finally:
                with contextlib.suppress(OSError):
                    cid_path.unlink()
                if owns_workdir:
                    self.remove_workspace(workdir)
            raise
        with contextlib.suppress(OSError):
            cid_path.unlink()

        self._cli = cli
        self.container_id = container_id
        self.instance_id = resolved.instance_id
        self.workdir = workdir
        self.endpoints = endpoints
        self._owns_workdir = owns_workdir
        self._started = True
        self._alive = True
        self._paused = False
        self._tainted = False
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
        assert self.container_id is not None
        if cwd is not None:
            safe = CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
            rel = safe.relative_to(self.workdir.resolve())
            cwd_in_container = (
                f"/workspace/{rel.as_posix()}" if str(rel) != "." else "/workspace"
            )
        else:
            cwd_in_container = "/workspace"
        self._executed = True
        argv = self.build_exec_command(
            cli=self._cli,
            container_id=self.container_id,
            command=command,
            cwd_in_container=cwd_in_container,
            env=env,
        )
        try:
            res = await self.run_subprocess_exec(
                argv,
                cwd=self.workdir,
                env=dict(os.environ),
                timeout_s=timeout_s,
                active_procs=self._active_procs,
            )
        except asyncio.CancelledError:
            self._tainted = True
            raise
        if res.timed_out:
            self._tainted = True
        return res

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
        if (
            not self._alive
            or self._tainted
            or self._paused
            or self.container_id is None
            or not self._cli
        ):
            return False
        rc, stdout, _ = await self._run_cli(
            [
                self._cli,
                "inspect",
                "-f",
                "{{.State.Running}} {{.State.Paused}}",
                self.container_id,
            ]
        )
        return rc == 0 and stdout.strip().lower() == "true false"

    async def terminate_active_execs(self) -> None:
        if await self.terminate_active_procs(self._active_procs) > 0:
            self._tainted = True

    async def reset(self) -> None:
        self._require_alive()
        assert self.workdir is not None
        await self.terminate_active_execs()
        CoWWorkspaceMixin.clear_directory(self.workdir)

    async def pause(self) -> None:
        self._require_alive()
        assert self.container_id is not None
        if self._paused:
            return
        rc, stdout, stderr = await self._run_cli(
            [self._cli, "pause", self.container_id]
        )
        if rc != 0:
            raise RuntimeError(
                f"Failed to pause container {self.container_id}: "
                f"{(stderr or stdout).strip()}"
            )
        self._paused = True

    async def resume(self) -> None:
        self._require_alive()
        assert self.container_id is not None
        if not self._paused:
            return
        rc, stdout, stderr = await self._run_cli(
            [self._cli, "unpause", self.container_id]
        )
        if rc != 0:
            raise RuntimeError(
                f"Failed to resume container {self.container_id}: "
                f"{(stderr or stdout).strip()}"
            )
        self._paused = False

    @staticmethod
    def _parse_published_port_line(line: str, *, fallback_host: str) -> str:
        """Parse ``host:port`` output from ``docker/podman port``."""
        cleaned = line.strip()
        if "->" in cleaned:
            cleaned = cleaned.split("->", 1)[1].strip()
        host, sep, port_str = cleaned.rpartition(":")
        if not sep or not port_str.isdigit():
            raise ValueError(
                f"Expected '<host>:<port>' from container port lookup, got {line!r}."
            )
        host = host.strip()
        if host in ("", "0.0.0.0", "[::]", "::"):
            host = (
                "127.0.0.1"
                if fallback_host in ("0.0.0.0", "::", "[::]", "")
                else fallback_host
            )
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"{host}:{int(port_str)}"

    async def close(self) -> None:
        self._alive = False
        self._paused = False
        self._tainted = False
        self.endpoints = {}
        await self.terminate_active_execs()
        cid = self.container_id
        self.container_id = None
        if cid is not None and self._cli:
            with contextlib.suppress(Exception):
                await self._run_cli([self._cli, "rm", "-f", cid])
        if self._owns_workdir and self.workdir is not None:
            self.remove_workspace(self.workdir)
        self._owns_workdir = False

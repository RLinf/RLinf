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

"""L2 containerized light-desktop (``lite_desktop``) and mobile (``redroid``) sandboxes.

Provide zero-KVM container sandboxes for OSWorld (headless X11/Xvfb desktop)
and AndroidWorld (Android-in-Docker via Redroid) under the unified
:class:`Sandbox` contract with ``rlinf-envd`` UDS control, CoW workspace
forking, and ``pause`` / ``resume`` lifecycle.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import shlex
import shutil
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
    SandboxCapabilities,
)
from .container import ContainerSandbox
from .envd import EnvdClient
from .registry import SandboxRegistry


@SandboxRegistry.register("lite_desktop")
class LiteDesktopSandbox(ContainerSandbox):
    """L2 zero-KVM headless X11 desktop sandbox (OSWorld / browser container)."""

    name = "lite_desktop"
    DEFAULT_IMAGE: ClassVar[str] = "rlinf/lite-desktop:latest"

    def __init__(
        self,
        *,
        image: str | None = None,
        display: str = ":99",
        resolution: str = "1280x720x24",
        shm_size: str = "512m",
        cpu: float | None = None,
        memory_mb: int | None = None,
        pids_limit: int | None = None,
        network: bool | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(
            image=image,
            cpu=cpu,
            memory_mb=memory_mb,
            pids_limit=pids_limit,
            network=network,
            env_vars=env_vars,
            warm_size=warm_size,
        )
        for field_name, val in (
            ("display", display),
            ("resolution", resolution),
            ("shm_size", shm_size),
        ):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"Expected non-empty string for {field_name}, got {val!r}."
                )
        self.display: str = display.strip()
        self.resolution: str = resolution.strip()
        self.shm_size: str = shm_size.strip()

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.display != ":99":
            data["display"] = self.display
        if self.resolution != "1280x720x24":
            data["resolution"] = self.resolution
        if self.shm_size != "512m":
            data["shm_size"] = self.shm_size
        return data

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        del env_dir
        return ArtifactRef(image=self.image or manifest.image or self.DEFAULT_IMAGE)

    @staticmethod
    def build_run_command(
        *,
        cli: str,
        image: str,
        workdir: Path,
        manifest: EnvManifest | None,
        lease: LeaseSpec,
        container_name: str | None = None,
        network: bool | None = None,
        sandbox_env: Mapping[str, str] | None = None,
        envd_binary: Path | None = None,
        sock_dir: Path | None = None,
        shm_size: str = "512m",
        display: str = ":99",
        resolution: str = "1280x720x24",
    ) -> list[str]:
        """Build the OCI ``run`` command for a headless X11 desktop container."""
        effective_network = (
            network
            if network is not None
            else (
                lease.network
                if lease.network is not None
                else (manifest.network if manifest is not None else False)
            )
        )
        res = lease.resources
        argv = [cli, "run", "-d"]
        if container_name is not None:
            argv.extend(["--name", container_name])
        argv.extend(
            [
                "--cpus",
                str(res.cpu),
                "--memory",
                f"{res.memory_mb}m",
                "--pids-limit",
                str(res.pids_limit),
                "--shm-size",
                shm_size,
                "-v",
                f"{workdir}:/workspace",
                "-w",
                "/workspace",
                "-e",
                f"DISPLAY={display}",
                "-e",
                f"RLINF_DESKTOP_RESOLUTION={resolution}",
            ]
        )
        if not effective_network:
            argv.extend(["--network", "none"])

        merged_env: dict[str, str] = {}
        if manifest is not None:
            merged_env.update(manifest.env_vars)
        if sandbox_env:
            merged_env.update(sandbox_env)
        merged_env.update(lease.env_vars)
        for k, v in merged_env.items():
            if k not in ("DISPLAY", "RLINF_DESKTOP_RESOLUTION"):
                argv.extend(["-e", f"{k}={v}"])

        if envd_binary is not None and sock_dir is not None:
            bootstrap = (
                "if command -v Xvfb >/dev/null 2>&1; then "
                'Xvfb "$DISPLAY" -screen 0 "$RLINF_DESKTOP_RESOLUTION" >/tmp/xvfb.log 2>&1 & '
                "fi; "
                "exec /rlinf-envd --uds /run/rlinf-envd/envd.sock --workspace /workspace"
            )
            argv.extend(
                [
                    "-v",
                    f"{envd_binary.resolve()}:/rlinf-envd:ro",
                    "-v",
                    f"{sock_dir}:/run/rlinf-envd",
                    "--entrypoint",
                    "/bin/sh",
                    image,
                    "-c",
                    bootstrap,
                ]
            )
        else:
            argv.extend(
                [
                    image,
                    "/bin/sh",
                    "-c",
                    "if command -v Xvfb >/dev/null 2>&1; then "
                    'Xvfb "$DISPLAY" -screen 0 "$RLINF_DESKTOP_RESOLUTION" >/tmp/xvfb.log 2>&1 & '
                    "fi; sleep infinity",
                ]
            )
        return argv

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> LiteDesktopSandbox:
        self._require_unstarted()
        cli, reason = self._detect_cli()
        if cli is None:
            raise RuntimeError(f"lite_desktop sandbox unavailable: {reason}")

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
        manifest_env = manifest.env_vars if manifest is not None else {}
        display = (
            self.display
            if self.display != ":99"
            else manifest_env.get("DISPLAY", self.display)
        )
        resolution = (
            self.resolution
            if self.resolution != "1280x720x24"
            else manifest_env.get("RLINF_DESKTOP_RESOLUTION", self.resolution)
        )
        shm_size = (
            self.shm_size
            if self.shm_size != "512m"
            else manifest_env.get("RLINF_SHM_SIZE", self.shm_size)
        )

        envd_bin = (
            Path(resolved.envd_binary)
            if resolved.envd_binary is not None and Path(resolved.envd_binary).is_file()
            else None
        )
        sock_dir: Path | None = None
        uds_path: Path | None = None
        envd_client: EnvdClient | None = None
        container_id: str | None = None
        container_name = f"rlinf-{uuid.uuid4().hex[:16]}"
        proc: asyncio.subprocess.Process | None = None
        try:
            if envd_bin is not None:
                sock_dir = Path(tempfile.mkdtemp(prefix="rlinf-dt-"))
                uds_path = sock_dir / "envd.sock"
                envd_client = EnvdClient(uds_path)
            argv = self.build_run_command(
                cli=cli,
                image=image,
                workdir=workdir,
                manifest=manifest,
                lease=resolved,
                container_name=container_name,
                network=self._resolve_network(manifest, resolved),
                sandbox_env=self.env_vars,
                envd_binary=envd_bin,
                sock_dir=sock_dir,
                shm_size=shm_size,
                display=display,
                resolution=resolution,
            )
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to start lite_desktop container ({image}): "
                    f"{stderr_b.decode('utf-8', errors='replace').strip()}"
                )
            container_id = stdout_b.decode("utf-8").strip()
            if envd_client is not None:
                assert uds_path is not None
                ready = await self._wait_container_envd_ready(
                    cli, container_id, envd_client, uds_path, timeout_s=10.0
                )
                if not ready:
                    logs = await self._container_logs(cli, container_id)
                    detail = f" Container output: {logs}" if logs else ""
                    raise RuntimeError(
                        f"rlinf-envd inside lite_desktop {container_id} did not become "
                        f"ready at {uds_path}.{detail}"
                    )
        except BaseException:
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(ProcessLookupError):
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

        self.display = display
        self.resolution = resolution
        self.shm_size = shm_size
        self.instance_id = resolved.lease_id
        self.workdir = workdir
        self.container_id = container_id
        self._cli = cli
        self._owns_workdir = resolved.workdir is None
        self._envd = envd_client
        self._sock_dir = sock_dir
        self._started = True
        self._alive = True
        return self

    async def screenshot(self) -> bytes:
        """Capture the current headless desktop framebuffer as PNG bytes."""
        self._require_alive()
        disp = shlex.quote(self.display)
        res = await self.exec(
            f"DISPLAY={disp} sh -c '"
            "(import -window root png:/tmp/.rlinf_screen.png || scrot -o /tmp/.rlinf_screen.png) "
            "&& (base64 -w0 /tmp/.rlinf_screen.png 2>/dev/null || base64 /tmp/.rlinf_screen.png); "
            "rc=$?; rm -f /tmp/.rlinf_screen.png; exit $rc'"
        )
        if res.exit_code != 0 or not res.stdout.strip():
            raise RuntimeError(
                f"Failed to capture desktop screenshot (rc={res.exit_code}): {res.stderr.strip()}"
            )
        return base64.b64decode(res.stdout.strip())

    async def gui_action(self, action: dict[str, Any]) -> ExecResult:
        """Execute a desktop GUI action (click, move, type, key) via ``xdotool``."""
        self._require_alive()
        kind = str(action.get("type", "")).lower()
        disp = f"DISPLAY={shlex.quote(self.display)}"
        if kind == "click":
            x, y = int(action["x"]), int(action["y"])
            btn = int(action.get("button", 1))
            cmd = f"{disp} xdotool mousemove --sync {x} {y} click {btn}"
        elif kind == "move":
            x, y = int(action["x"]), int(action["y"])
            cmd = f"{disp} xdotool mousemove --sync {x} {y}"
        elif kind == "type":
            text = shlex.quote(str(action["text"]))
            cmd = f"{disp} xdotool type --delay 12 -- {text}"
        elif kind == "key":
            key = shlex.quote(str(action["key"]))
            cmd = f"{disp} xdotool key -- {key}"
        else:
            raise ValueError(
                f"Unsupported lite_desktop GUI action type {kind!r}; "
                "expected one of ('click', 'move', 'type', 'key')."
            )
        return await self.exec(cmd)


@SandboxRegistry.register("redroid")
class RedroidSandbox(ContainerSandbox):
    """L2 containerized Android sandbox using Redroid images."""

    name = "redroid"
    DEFAULT_IMAGE: ClassVar[str] = "redroid/redroid:13.0.0-latest"
    _ANDROID_WORKSPACE: ClassVar[str] = "/data/rlinf_workspace"

    def __init__(
        self,
        *,
        image: str | None = None,
        gpu_mode: str = "guest",
        width: int = 720,
        height: int = 1280,
        cpu: float | None = None,
        memory_mb: int | None = None,
        network: bool | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(
            image=image,
            cpu=cpu,
            memory_mb=memory_mb,
            network=network,
            env_vars=env_vars,
            warm_size=warm_size,
        )
        if not isinstance(gpu_mode, str) or not gpu_mode.strip():
            raise ValueError(
                f"Expected non-empty string for gpu_mode, got {gpu_mode!r}."
            )
        for field_name, val in (("width", width), ("height", height)):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"Expected integer {field_name} > 0, got {val!r}.")
        self.gpu_mode: str = gpu_mode.strip()
        self.width: int = int(width)
        self.height: int = int(height)
        self.adb_serial: str | None = None

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.gpu_mode != "guest":
            data["gpu_mode"] = self.gpu_mode
        if self.width != 720:
            data["width"] = self.width
        if self.height != 1280:
            data["height"] = self.height
        return data

    @staticmethod
    def _has_android_binder() -> tuple[bool, str | None]:
        for candidate in ("/dev/binderfs", "/dev/binder"):
            if Path(candidate).exists():
                return True, None
        return (
            False,
            "Android binder kernel module (/dev/binder or /dev/binderfs) not found",
        )

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        cli, cli_reason = cls._detect_cli()
        binder_ok, binder_reason = cls._has_android_binder()
        available = cli is not None and binder_ok
        reason = cli_reason if cli is None else binder_reason
        return SandboxCapabilities(
            isolation="container",
            supports_snapshot=False,
            supports_fork=True,
            supports_pause=True,
            supports_gpu=False,
            supports_vectorized=False,
            available=available,
            reason=reason,
        )

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        del env_dir
        return ArtifactRef(image=self.image or manifest.image or self.DEFAULT_IMAGE)

    @staticmethod
    def build_run_command(
        *,
        cli: str,
        image: str,
        workdir: Path,
        manifest: EnvManifest | None,
        lease: LeaseSpec,
        container_name: str | None = None,
        network: bool | None = None,
        sandbox_env: Mapping[str, str] | None = None,
        gpu_mode: str = "guest",
        width: int = 720,
        height: int = 1280,
    ) -> list[str]:
        """Build the Redroid Android container launch command."""
        effective_network = (
            network
            if network is not None
            else (
                lease.network
                if lease.network is not None
                else (manifest.network if manifest is not None else False)
            )
        )
        res = lease.resources
        argv = [cli, "run", "-d"]
        if container_name is not None:
            argv.extend(["--name", container_name])
        argv.extend(
            [
                "--privileged",
                "--cpus",
                str(res.cpu),
                "--memory",
                f"{res.memory_mb}m",
                "-v",
                f"{workdir}:/data/rlinf_workspace",
            ]
        )
        if not effective_network:
            argv.extend(["--network", "none"])
        merged_env: dict[str, str] = {}
        if manifest is not None:
            merged_env.update(manifest.env_vars)
        if sandbox_env:
            merged_env.update(sandbox_env)
        merged_env.update(lease.env_vars)
        for k, v in merged_env.items():
            argv.extend(["-e", f"{k}={v}"])
        argv.extend(
            [
                image,
                f"androidboot.redroid_gpu_mode={gpu_mode}",
                f"androidboot.redroid_width={width}",
                f"androidboot.redroid_height={height}",
            ]
        )
        return argv

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> RedroidSandbox:
        self._require_unstarted()
        cli, cli_reason = self._detect_cli()
        if cli is None:
            raise RuntimeError(f"redroid sandbox unavailable: {cli_reason}")
        binder_ok, binder_reason = self._has_android_binder()
        if not binder_ok:
            raise RuntimeError(f"redroid sandbox unavailable: {binder_reason}")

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
        container_name = f"rlinf-{uuid.uuid4().hex[:16]}"
        argv = self.build_run_command(
            cli=cli,
            image=image,
            workdir=workdir,
            manifest=manifest,
            lease=resolved,
            container_name=container_name,
            network=self._resolve_network(manifest, resolved),
            sandbox_env=self.env_vars,
            gpu_mode=self.gpu_mode,
            width=self.width,
            height=self.height,
        )
        proc: asyncio.subprocess.Process | None = None
        container_id: str | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to start redroid container ({image}): "
                    f"{stderr_b.decode('utf-8', errors='replace').strip()}"
                )
            container_id = stdout_b.decode("utf-8").strip()
        except BaseException:
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(ProcessLookupError):
                    await proc.wait()
            try:
                if proc is not None or container_id is not None:
                    with contextlib.suppress(Exception):
                        await self._rm_container(cli, container_id or container_name)
            finally:
                if resolved.workdir is None:
                    self.remove_workspace(workdir)
            raise

        self.instance_id = resolved.lease_id
        self.workdir = workdir
        self.container_id = container_id
        self._cli = cli
        self._owns_workdir = resolved.workdir is None
        self._started = True
        self._alive = True
        return self

    def _build_exec_argv(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        assert self.workdir is not None
        assert self.container_id is not None
        if cwd is not None:
            safe = CoWWorkspaceMixin.resolve_safe_path(self.workdir, cwd)
            rel = safe.relative_to(self.workdir.resolve())
            cwd_in_container = (
                f"{self._ANDROID_WORKSPACE}/{rel.as_posix()}"
                if str(rel) != "."
                else self._ANDROID_WORKSPACE
            )
        else:
            cwd_in_container = self._ANDROID_WORKSPACE
        argv = [self._cli, "exec", "-w", cwd_in_container]
        if env:
            for k, v in env.items():
                argv.extend(["-e", f"{k}={v}"])
        argv.append(self.container_id)
        if isinstance(command, str):
            argv.extend(["/system/bin/sh", "-c", command])
        else:
            argv.extend(str(c) for c in command)
        return argv

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_alive()
        argv = self._build_exec_argv(command, cwd=cwd, env=env)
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
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            stdout_b, stderr_b = await proc.communicate()
            exit_code = -9
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_s=loop.time() - start,
        )

    async def input_tap(self, x: int, y: int) -> ExecResult:
        """Send a touchscreen tap event at ``(x, y)``."""
        return await self.exec(["input", "tap", str(int(x)), str(int(y))])

    async def input_text(self, text: str) -> ExecResult:
        """Type text into the focused Android input field."""
        escaped = text.replace(" ", "%s")
        return await self.exec(["input", "text", escaped])

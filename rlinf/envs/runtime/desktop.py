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

"""L2 containerized light-desktop (``lite_desktop``) and mobile (``redroid``) runtimes.

Provide zero-KVM container fallbacks for OSWorld (headless X11/Xvfb desktop)
and AndroidWorld (Android-in-Docker via Redroid) while keeping the exact same
:class:`RuntimeDriver` contract, ``rlinf-envd`` UDS control plane, CoW workspace
forking, and ``pause`` / ``resume`` lifecycle as L2 containers and L3 VMs.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import shlex
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from ..manifest import EnvManifest
from .base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    LeaseSpec,
    RuntimeCapabilities,
)
from .container import ContainerRuntime, ContainerRuntimeInstance
from .envd_client import EnvdClient
from .registry import RuntimeRegistry


class LiteDesktopInstance(ContainerRuntimeInstance):
    """Headless desktop container exposing X11 screenshot and GUI actions."""

    def __init__(
        self,
        *,
        display: str = ":99",
        resolution: str = "1280x720x24",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.runtime_name = "lite_desktop"
        self.display = display
        self.resolution = resolution

    async def screenshot(self) -> bytes:
        """Capture the current headless desktop framebuffer as PNG bytes without polluting ``/workspace``."""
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


@RuntimeRegistry.register("lite_desktop")
class LiteDesktopRuntime(ContainerRuntime):
    """L2 zero-KVM headless desktop runtime (OSWorld / browser container fallback)."""

    name = "lite_desktop"
    DEFAULT_IMAGE: ClassVar[str] = "rlinf/lite-desktop:latest"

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
        return ArtifactRef(image=manifest.image or self.DEFAULT_IMAGE)

    @staticmethod
    def build_run_command(
        *,
        cli: str,
        image: str,
        workdir: Path,
        manifest: EnvManifest,
        lease: LeaseSpec,
        envd_binary: Path | None = None,
        sock_dir: Path | None = None,
        shm_size: str | None = None,
        display: str | None = None,
        resolution: str | None = None,
    ) -> list[str]:
        """Build the OCI ``run`` command for a headless X11 desktop container."""
        network = manifest.network if lease.network is None else lease.network
        res = lease.resources
        plan = lease.launch_plan
        eff_shm = (
            shm_size
            if shm_size is not None
            else (f"{plan.memory.shm_mb}m" if plan is not None else "512m")
        )
        eff_display = (
            display
            if display is not None
            else (plan.graphics.display if plan is not None else ":99")
        )
        eff_resolution = (
            resolution
            if resolution is not None
            else (plan.graphics.resolution if plan is not None else "1280x720x24")
        )
        argv = [
            cli,
            "run",
            "-d",
            "--cpus",
            str(res.cpu),
            "--memory",
            f"{res.memory_mb}m",
            "--pids-limit",
            str(res.pids_limit),
            "--shm-size",
            eff_shm,
            "-v",
            f"{workdir}:/workspace",
            "-w",
            "/workspace",
            "-e",
            f"DISPLAY={eff_display}",
            "-e",
            f"RLINF_DESKTOP_RESOLUTION={eff_resolution}",
        ]
        if not network:
            argv.extend(["--network", "none"])
        if (
            plan is not None
            and plan.graphics.backend in ("virgl", "egl", "vulkan")
            and plan.graphics.render_node
        ):
            argv.extend(
                [
                    "--device",
                    f"{plan.graphics.render_node}:{plan.graphics.render_node}",
                ]
            )

        merged_env = dict(manifest.env_vars)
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

    async def spawn(
        self, manifest: EnvManifest, lease: LeaseSpec
    ) -> LiteDesktopInstance:
        cli, reason = self._detect_cli()
        if cli is None:
            raise RuntimeError(f"lite_desktop runtime unavailable: {reason}")
        image = manifest.image or self.DEFAULT_IMAGE
        workdir = self.create_workspace(
            lease_id=lease.lease_id,
            base_workdir=lease.base_workdir,
            scratch_root=lease.scratch_root,
            explicit_workdir=lease.workdir,
        )
        plan = lease.launch_plan
        display = (
            plan.graphics.display
            if plan is not None
            else manifest.env_vars.get("DISPLAY", ":99")
        )
        resolution = (
            plan.graphics.resolution
            if plan is not None
            else manifest.env_vars.get("RLINF_DESKTOP_RESOLUTION", "1280x720x24")
        )
        shm_size = (
            f"{plan.memory.shm_mb}m"
            if plan is not None
            else manifest.env_vars.get("RLINF_SHM_SIZE", "512m")
        )

        envd_bin = (
            Path(lease.envd_binary)
            if lease.envd_binary is not None and Path(lease.envd_binary).is_file()
            else None
        )
        sock_dir: Path | None = None
        envd_client: EnvdClient | None = None
        container_id: str | None = None
        proc: asyncio.subprocess.Process | None = None
        try:
            if envd_bin is not None:
                sock_dir = Path(tempfile.mkdtemp(prefix="rlinf-dt-"))
                envd_client = EnvdClient(sock_dir / "envd.sock")
            argv = self.build_run_command(
                cli=cli,
                image=image,
                workdir=workdir,
                manifest=manifest,
                lease=lease,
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
                ready = await envd_client.wait_ready(timeout_s=10.0)
                if not ready:
                    raise RuntimeError(
                        f"rlinf-envd inside lite_desktop {container_id} did not become ready."
                    )
        except BaseException:
            if envd_client is not None:
                with contextlib.suppress(Exception):
                    await envd_client.aclose()
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(ProcessLookupError):
                    await proc.wait()
            if container_id:
                await self._rm_container(cli, container_id)
            if sock_dir is not None:
                shutil.rmtree(sock_dir, ignore_errors=True)
            if lease.workdir is None:
                self.remove_workspace(workdir)
            raise

        return LiteDesktopInstance(
            display=display,
            resolution=resolution,
            instance_id=lease.lease_id,
            container_id=container_id,
            cli=cli,
            workdir=workdir,
            owns_workdir=lease.workdir is None,
            envd_client=envd_client,
            sock_dir=sock_dir,
        )


class RedroidInstance(ContainerRuntimeInstance):
    """Android-in-Docker container instance (AndroidWorld zero-KVM fallback)."""

    _ANDROID_WORKSPACE = "/data/rlinf_workspace"

    def __init__(self, *, adb_serial: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.runtime_name = "redroid"
        self.adb_serial = adb_serial

    def _build_exec_argv(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> list[str]:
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


@RuntimeRegistry.register("redroid")
class RedroidRuntime(ContainerRuntime):
    """L2 containerized Android runtime using Redroid images."""

    name = "redroid"
    DEFAULT_IMAGE: ClassVar[str] = "redroid/redroid:13.0.0-latest"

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
    def probe(cls) -> RuntimeCapabilities:
        cli, cli_reason = cls._detect_cli()
        binder_ok, binder_reason = cls._has_android_binder()
        available = cli is not None and binder_ok
        reason = cli_reason if cli is None else binder_reason
        return RuntimeCapabilities(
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
        return ArtifactRef(image=manifest.image or self.DEFAULT_IMAGE)

    @staticmethod
    def build_run_command(
        *,
        cli: str,
        image: str,
        workdir: Path,
        manifest: EnvManifest,
        lease: LeaseSpec,
        gpu_mode: str = "guest",
    ) -> list[str]:
        """Build the Redroid Android container launch command."""
        res = lease.resources
        argv = [
            cli,
            "run",
            "-d",
            "--privileged",
            "--cpus",
            str(res.cpu),
            "--memory",
            f"{res.memory_mb}m",
            "-v",
            f"{workdir}:/data/rlinf_workspace",
        ]
        if not (manifest.network if lease.network is None else lease.network):
            argv.extend(["--network", "none"])
        argv.extend(
            [
                image,
                f"androidboot.redroid_gpu_mode={gpu_mode}",
                "androidboot.redroid_width=720",
                "androidboot.redroid_height=1280",
            ]
        )
        return argv

    async def spawn(self, manifest: EnvManifest, lease: LeaseSpec) -> RedroidInstance:
        cli, cli_reason = self._detect_cli()
        if cli is None:
            raise RuntimeError(f"redroid runtime unavailable: {cli_reason}")
        binder_ok, binder_reason = self._has_android_binder()
        if not binder_ok:
            raise RuntimeError(f"redroid runtime unavailable: {binder_reason}")
        image = manifest.image or self.DEFAULT_IMAGE
        workdir = self.create_workspace(
            lease_id=lease.lease_id,
            base_workdir=lease.base_workdir,
            scratch_root=lease.scratch_root,
            explicit_workdir=lease.workdir,
        )
        argv = self.build_run_command(
            cli=cli,
            image=image,
            workdir=workdir,
            manifest=manifest,
            lease=lease,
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
            if container_id:
                await self._rm_container(cli, container_id)
            if lease.workdir is None:
                self.remove_workspace(workdir)
            raise
        return RedroidInstance(
            instance_id=lease.lease_id,
            container_id=container_id,
            cli=cli,
            workdir=workdir,
            owns_workdir=lease.workdir is None,
        )

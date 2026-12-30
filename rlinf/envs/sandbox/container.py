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
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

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


def _normalize_str_sequence(
    values: Sequence[str] | None, *, field_name: str
) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValueError(
            f"Expected sequence of non-empty strings for {field_name}, got {values!r}."
        )
    normalized: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"Expected non-empty string item in {field_name}, got {item!r}."
            )
        normalized.append(item.strip())
    return tuple(normalized)


def _normalize_volume_spec(volume: str) -> str:
    """Resolve relative or tilde host bind-mount sources to absolute paths.

    Docker/Podman reject relative ``-v ./foo:/bar`` sources on older releases
    and interpret them relative to the daemon/CLI working directory. Docker
    named volumes (``my_vol:/data``) contain no path separators and are
    preserved verbatim.
    """
    if ":" not in volume:
        return volume
    src, rest = volume.split(":", 1)
    if not src or src.startswith("/"):
        return volume
    if (
        src in {".", ".."}
        or src.startswith(("~", "./", "../"))
        or "/" in src
        or (os.sep != "/" and os.sep in src)
    ):
        return f"{os.path.abspath(os.path.expanduser(src))}:{rest}"
    return volume


def _normalize_volumes(values: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(
        _normalize_volume_spec(item)
        for item in _normalize_str_sequence(values, field_name="volumes")
    )


def _validate_positive_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"Expected positive number for {field_name}, got {value!r}.")
    return float(value)


@dataclass(frozen=True)
class _ReadinessProbe:
    """Validated startup readiness probe configuration for :class:`ContainerSandbox`."""

    _KEYS_BY_TYPE: ClassVar[dict[str, frozenset[str]]] = {
        "tcp": frozenset({"type", "port", "interval_s", "request_timeout_s"}),
        "http": frozenset(
            {
                "type",
                "port",
                "path",
                "expected_status",
                "interval_s",
                "request_timeout_s",
            }
        ),
        "exec": frozenset({"type", "command", "interval_s", "request_timeout_s"}),
    }

    type: Literal["tcp", "http", "exec"]
    port: str | None = None
    path: str = "/"
    expected_status: tuple[int, ...] = (200,)
    command: str | tuple[str, ...] | None = None
    interval_s: float = 0.5
    request_timeout_s: float = 5.0
    _explicit_interval: bool = False
    _explicit_req_timeout: bool = False

    @classmethod
    def from_mapping(
        cls, probe: Mapping[str, Any], *, ports: Mapping[str, int]
    ) -> _ReadinessProbe:
        if not isinstance(probe, Mapping):
            raise ValueError(
                f"Expected mapping for readiness_probe, got {type(probe).__name__}."
            )
        raw_type = probe.get("type")
        if raw_type is None:
            probe_type: str | None = (
                "exec"
                if "command" in probe
                else (
                    "http" if "path" in probe else ("tcp" if "port" in probe else None)
                )
            )
        elif isinstance(raw_type, str):
            probe_type = raw_type.strip().lower()
        else:
            probe_type = None
        if probe_type not in cls._KEYS_BY_TYPE:
            raise ValueError(
                "Expected readiness_probe.type in ('http', 'tcp', 'exec'), "
                f"got {raw_type!r}."
            )
        allowed = cls._KEYS_BY_TYPE[probe_type]
        unknown = sorted(set(probe) - allowed)
        if unknown:
            raise ValueError(
                f"Unexpected field(s) {unknown} for {probe_type!r} readiness_probe; "
                f"allowed: {sorted(allowed)}."
            )

        interval_s = _validate_positive_float(
            probe.get("interval_s", 0.5), field_name="readiness_probe.interval_s"
        )
        req_timeout_s = _validate_positive_float(
            probe.get("request_timeout_s", 5.0),
            field_name="readiness_probe.request_timeout_s",
        )

        if probe_type == "exec":
            raw_cmd = probe.get("command")
            if isinstance(raw_cmd, str) and raw_cmd.strip():
                cmd: str | tuple[str, ...] = raw_cmd.strip()
            elif isinstance(raw_cmd, Sequence) and not isinstance(raw_cmd, bytes):
                cmd = _normalize_str_sequence(
                    raw_cmd, field_name="readiness_probe.command"
                )
                if not cmd:
                    raise ValueError(
                        "Expected non-empty command list for exec readiness_probe."
                    )
            else:
                raise ValueError(
                    f"Expected non-empty str or sequence of str for "
                    f"readiness_probe.command, got {raw_cmd!r}."
                )
            return cls(
                type="exec",
                command=cmd,
                interval_s=interval_s,
                request_timeout_s=req_timeout_s,
                _explicit_interval="interval_s" in probe,
                _explicit_req_timeout="request_timeout_s" in probe,
            )

        raw_port = probe.get("port")
        if not isinstance(raw_port, str) or not raw_port.strip():
            raise ValueError(
                f"readiness_probe (type={probe_type!r}) requires a non-empty 'port' name, "
                f"got {raw_port!r}."
            )
        port_name = raw_port.strip()
        if port_name not in ports:
            raise ValueError(
                f"readiness_probe.port {port_name!r} is not declared in ports "
                f"{sorted(ports)}."
            )
        if probe_type == "tcp":
            return cls(
                type="tcp",
                port=port_name,
                interval_s=interval_s,
                request_timeout_s=req_timeout_s,
                _explicit_interval="interval_s" in probe,
                _explicit_req_timeout="request_timeout_s" in probe,
            )

        raw_path = probe.get("path", "/")
        if not isinstance(raw_path, str) or not raw_path.startswith("/"):
            raise ValueError(
                f"Expected readiness_probe.path starting with '/', got {raw_path!r}."
            )
        raw_status = probe.get("expected_status", 200)
        if isinstance(raw_status, int) and not isinstance(raw_status, bool):
            statuses: tuple[int, ...] = (raw_status,)
        elif isinstance(raw_status, Sequence) and not isinstance(
            raw_status, (str, bytes)
        ):
            if not raw_status or any(
                isinstance(code, bool) or not isinstance(code, int)
                for code in raw_status
            ):
                raise ValueError(
                    "Expected non-empty sequence of int HTTP status codes for "
                    f"readiness_probe.expected_status, got {raw_status!r}."
                )
            statuses = tuple(int(code) for code in raw_status)
        else:
            raise ValueError(
                "Expected int or sequence of ints for readiness_probe.expected_status, "
                f"got {raw_status!r}."
            )
        return cls(
            type="http",
            port=port_name,
            path=raw_path,
            expected_status=statuses,
            interval_s=interval_s,
            request_timeout_s=req_timeout_s,
            _explicit_interval="interval_s" in probe,
            _explicit_req_timeout="request_timeout_s" in probe,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type}
        if self.type in ("tcp", "http"):
            out["port"] = self.port
        if self.type == "http":
            out["path"] = self.path
            out["expected_status"] = list(self.expected_status)
        if self.type == "exec":
            out["command"] = (
                list(self.command) if isinstance(self.command, tuple) else self.command
            )
        if self._explicit_interval:
            out["interval_s"] = self.interval_s
        if self._explicit_req_timeout:
            out["request_timeout_s"] = self.request_timeout_s
        return out


@SandboxRegistry.register("container")
class ContainerSandbox(Sandbox, CoWWorkspaceMixin, ProcessGroupMixin):
    """L2 OCI container sandbox backed by native ``docker`` or ``podman``."""

    name = "container"
    DEFAULT_IMAGE: ClassVar[str] = "python:3.11-slim"
    DEFAULT_START_TIMEOUT_S: ClassVar[float] = 60.0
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
        keep_entrypoint: bool = False,
        devices: Sequence[str] | None = None,
        volumes: Sequence[str] | None = None,
        tmpfs: Sequence[str] | None = None,
        cap_add: Sequence[str] | None = None,
        shm_size: str | None = None,
        enforce_resource_limits: bool = True,
        readiness_probe: Mapping[str, Any] | None = None,
        start_timeout_s: float = DEFAULT_START_TIMEOUT_S,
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
        if not isinstance(keep_entrypoint, bool):
            raise ValueError(
                f"Expected bool for keep_entrypoint, got {keep_entrypoint!r}."
            )
        if not isinstance(enforce_resource_limits, bool):
            raise ValueError(
                "Expected bool for enforce_resource_limits, "
                f"got {enforce_resource_limits!r}."
            )
        if shm_size is not None:
            if not isinstance(shm_size, str) or not shm_size.strip():
                raise ValueError(
                    f"Expected non-empty string for shm_size, got {shm_size!r}."
                )
            shm_size = shm_size.strip()
        self.image: str | None = image
        self.publish_host: str = publish_host.strip()
        self.keep_entrypoint: bool = keep_entrypoint
        self.devices: tuple[str, ...] = _normalize_str_sequence(
            devices, field_name="devices"
        )
        self.volumes: tuple[str, ...] = _normalize_volumes(volumes)
        self.tmpfs: tuple[str, ...] = _normalize_str_sequence(tmpfs, field_name="tmpfs")
        self.cap_add: tuple[str, ...] = _normalize_str_sequence(
            cap_add, field_name="cap_add"
        )
        self.shm_size: str | None = shm_size
        self.enforce_resource_limits: bool = enforce_resource_limits
        self._readiness_probe: _ReadinessProbe | None = (
            _ReadinessProbe.from_mapping(readiness_probe, ports=self.ports)
            if readiness_probe is not None
            else None
        )
        self.readiness_probe: dict[str, Any] | None = (
            self._readiness_probe.to_dict()
            if self._readiness_probe is not None
            else None
        )
        self.start_timeout_s: float = _validate_positive_float(
            start_timeout_s, field_name="start_timeout_s"
        )
        self.container_id: str | None = None
        self._cli: str = ""
        self._owns_workdir: bool = False
        self._paused: bool = False
        self._tainted: bool = False
        self._executed: bool = False
        self._active_procs: set[asyncio.subprocess.Process] = set()

    def is_recyclable(self) -> bool:
        """Executed, paused, or service/port-exposing containers must not be recycled."""
        return (
            not self._tainted
            and not self._executed
            and not self._paused
            and not self.keep_entrypoint
            and not self.ports
            and not self.endpoints
        )

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.image is not None:
            data["image"] = self.image
        if self.publish_host != "127.0.0.1":
            data["publish_host"] = self.publish_host
        if self.keep_entrypoint:
            data["keep_entrypoint"] = True
        if self.devices:
            data["devices"] = list(self.devices)
        if self.volumes:
            data["volumes"] = list(self.volumes)
        if self.tmpfs:
            data["tmpfs"] = list(self.tmpfs)
        if self.cap_add:
            data["cap_add"] = list(self.cap_add)
        if self.shm_size is not None:
            data["shm_size"] = self.shm_size
        if not self.enforce_resource_limits:
            data["enforce_resource_limits"] = False
        if self._readiness_probe is not None:
            data["readiness_probe"] = self._readiness_probe.to_dict()
        if self.start_timeout_s != self.DEFAULT_START_TIMEOUT_S:
            data["start_timeout_s"] = self.start_timeout_s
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
        if self.enforce_resource_limits:
            argv.extend(
                [
                    "--cpus",
                    f"{spec.resources.cpu:g}",
                    "--memory",
                    f"{spec.resources.memory_mb}m",
                    "--pids-limit",
                    str(spec.resources.pids_limit),
                ]
            )
        argv.extend(["-v", f"{workdir}:/workspace:rw"])
        if not self.keep_entrypoint:
            argv.extend(["-w", "/workspace"])
        if self.shm_size is not None:
            argv.extend(["--shm-size", self.shm_size])
        for device in self.devices:
            argv.extend(["--device", device])
        for volume in self.volumes:
            argv.extend(["-v", volume])
        for tmpfs_spec in self.tmpfs:
            argv.extend(["--tmpfs", tmpfs_spec])
        for cap in self.cap_add:
            argv.extend(["--cap-add", cap])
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
        if self.keep_entrypoint:
            argv.append(image)
        else:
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
        run_started = False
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
            run_started = True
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
            if self._readiness_probe is not None:
                await self._wait_for_readiness(
                    cli=cli, container_id=container_id, endpoints=endpoints
                )
        except BaseException:
            try:
                cleanup_target = created_id or (
                    container_name if run_started and run_rc != 125 else None
                )
                if cleanup_target is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(
                            self._run_cli([cli, "rm", "-f", "-v", cleanup_target])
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

    async def _is_container_running(self, cli: str, container_id: str) -> bool:
        rc, stdout, _ = await self._run_cli(
            [cli, "inspect", "--format", "{{.State.Running}}", container_id]
        )
        return rc == 0 and stdout.strip().lower() == "true"

    @staticmethod
    def _http_probe_sync(url: str, timeout_s: float) -> int:
        # Bypass environment HTTP proxies when probing local container endpoints.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(url, method="GET")
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                return int(resp.status)
        except urllib.error.HTTPError as exc:
            try:
                return int(exc.code)
            finally:
                exc.close()

    async def _probe_once(
        self,
        *,
        probe: _ReadinessProbe,
        cli: str,
        container_id: str,
        endpoints: Mapping[str, str],
        timeout_s: float,
    ) -> tuple[bool, str | None]:
        if probe.type in ("tcp", "http"):
            assert probe.port is not None
            endpoint = endpoints.get(probe.port)
            if not endpoint:
                raise ValueError(
                    f"readiness_probe.port {probe.port!r} was not published; "
                    f"available endpoints: {sorted(endpoints)}."
                )
            if probe.type == "tcp":
                parsed = urllib.parse.urlsplit(f"tcp://{endpoint}")
                host = parsed.hostname or self.publish_host
                port = parsed.port
                if port is None:
                    raise ValueError(f"Invalid published endpoint {endpoint!r}.")
                try:
                    _, writer = await asyncio.wait_for(
                        asyncio.open_connection(host, port), timeout=timeout_s
                    )
                    writer.close()
                    with contextlib.suppress(Exception):
                        await writer.wait_closed()
                    return True, None
                except Exception as exc:
                    return False, f"tcp://{endpoint}: {exc}"

            url = f"http://{endpoint}{probe.path}"
            try:
                status = await asyncio.to_thread(self._http_probe_sync, url, timeout_s)
            except Exception as exc:
                return False, f"{url}: {exc}"
            if status in probe.expected_status:
                return True, None
            return (
                False,
                f"{url} returned HTTP {status} (expected {list(probe.expected_status)})",
            )

        assert probe.command is not None
        argv = self.build_exec_command(
            cli=cli, container_id=container_id, command=probe.command
        )
        try:
            rc, stdout, stderr = await asyncio.wait_for(
                self._run_cli(argv), timeout=timeout_s
            )
        except Exception as exc:
            return False, f"exec probe error: {exc}"
        if rc == 0:
            return True, None
        detail = (stderr or stdout).strip()
        return False, f"exec exited with {rc}" + (f": {detail}" if detail else "")

    async def _wait_for_readiness(
        self,
        *,
        cli: str,
        container_id: str,
        endpoints: Mapping[str, str],
    ) -> None:
        """Poll ``self._readiness_probe`` until ready, failing fast on container exit."""
        probe = self._readiness_probe
        assert probe is not None
        deadline = time.monotonic() + self.start_timeout_s
        last_err: str | None = None

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Container {container_id} failed readiness probe within "
                    f"{self.start_timeout_s:g}s"
                    + (f" (last error: {last_err})" if last_err else "")
                    + "."
                )
            ok, last_err = await self._probe_once(
                probe=probe,
                cli=cli,
                container_id=container_id,
                endpoints=endpoints,
                timeout_s=min(probe.request_timeout_s, remaining),
            )
            if ok:
                return
            if not await self._is_container_running(cli, container_id):
                raise RuntimeError(
                    f"Container {container_id} exited before passing readiness probe"
                    + (f" (last error: {last_err})" if last_err else "")
                    + "."
                )
            sleep_s = min(probe.interval_s, max(0.0, deadline - time.monotonic()))
            if sleep_s > 0:
                await asyncio.sleep(sleep_s)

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
                await self._run_cli([self._cli, "rm", "-f", "-v", cid])
        if self._owns_workdir and self.workdir is not None:
            self.remove_workspace(self.workdir)
        self._owns_workdir = False

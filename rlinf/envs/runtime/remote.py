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

"""L4 remote, Kubernetes, cloud sandbox (E2B / Modal), and ADB device-farm drivers."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal
from urllib.parse import quote, urlparse

import aiohttp

from rlinf.scheduler.transport import HTTPTransportClient

from ..manifest import EnvManifest
from .base import (
    ArtifactRef,
    ExecResult,
    LeaseSpec,
    RuntimeCapabilities,
    RuntimeDriver,
    RuntimeInstance,
)
from .envd_client import EnvdClient
from .registry import RuntimeRegistry

# ---------------------------------------------------------------------------
# 1. Generic L4 Remote HTTP Sandbox Driver (RLinf EnvServer / OpenEnv / custom)
# ---------------------------------------------------------------------------


class RemoteRuntimeInstance(RuntimeInstance):
    """Remote HTTP sandbox lease backed by :class:`HTTPTransportClient`."""

    def __init__(
        self,
        *,
        instance_id: str,
        endpoint: str,
        lease_id: str,
        client_id: str,
        client: HTTPTransportClient,
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name="remote",
            workdir=Path("/workspace"),
            endpoint=endpoint,
        )
        self.lease_id = lease_id
        self._client_id = client_id
        self._client = client

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        data = await self._client.post_json(
            "/exec",
            {
                "client_id": self._client_id,
                "lease_id": self.lease_id,
                "command": command if isinstance(command, str) else list(command),
                "timeout_s": timeout_s,
                "cwd": cwd,
                "env": env,
            },
            timeout_s=timeout_s + 10.0,
        )
        return ExecResult(
            exit_code=int(data["exit_code"]),
            stdout=str(data["stdout"]),
            stderr=str(data["stderr"]),
            timed_out=bool(data.get("timed_out", False)),
            duration_s=float(data.get("duration_s", 0.0)),
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        await self._client.post_frame(
            "/put_file",
            {
                "client_id": self._client_id,
                "lease_id": self.lease_id,
                "rel_path": rel_path,
                "content": content,
            },
        )

    async def get_file(self, rel_path: str) -> bytes:
        data = await self._client.post_frame(
            "/get_file",
            {
                "client_id": self._client_id,
                "lease_id": self.lease_id,
                "rel_path": rel_path,
            },
        )
        raw = data["content"]
        return base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)

    async def health(self) -> bool:
        try:
            data = await self._client.get_json("/health", timeout_s=5.0)
            return data.get("status", "ok") == "ok"
        except Exception:
            return False

    async def reset(self) -> None:
        await self._client.post_frame(
            "/reset",
            {"client_id": self._client_id, "lease_id": self.lease_id},
        )


@RuntimeRegistry.register("remote")
class RemoteRuntime(RuntimeDriver):
    """L4 remote HTTP sandbox driver connecting to external EnvServer/sandbox endpoints."""

    name = "remote"

    @staticmethod
    def _same_origin(url_a: str | None, url_b: str | None) -> bool:
        if not url_a or not url_b:
            return False
        pa, pb = urlparse(url_a), urlparse(url_b)
        return bool(
            pa.scheme and pa.netloc and (pa.scheme, pa.netloc) == (pb.scheme, pb.netloc)
        )

    @classmethod
    def probe(cls) -> RuntimeCapabilities:
        return RuntimeCapabilities(
            isolation="remote",
            supports_snapshot=False,
            supports_fork=True,
            supports_pause=False,
            supports_gpu=False,
            supports_vectorized=False,
            available=True,
        )

    @staticmethod
    def _resolve_endpoint_with_source(
        manifest: EnvManifest, lease: LeaseSpec
    ) -> tuple[str, str]:
        task_ep = (lease.task or {}).get("endpoint")
        if task_ep:
            return str(task_ep).rstrip("/"), "task"
        manifest_ep = manifest.env_vars.get("RLINF_REMOTE_ENV_URL") or (
            manifest.image
            if manifest.image and manifest.image.startswith(("http://", "https://"))
            else None
        )
        if manifest_ep:
            return str(manifest_ep).rstrip("/"), "manifest"
        env_ep = os.environ.get("RLINF_REMOTE_ENV_URL")
        if env_ep:
            return str(env_ep).rstrip("/"), "env"
        raise ValueError(
            "RemoteRuntime requires an endpoint via task['endpoint'], "
            "manifest.image ('http(s)://...'), or RLINF_REMOTE_ENV_URL."
        )

    @classmethod
    def _resolve_endpoint(cls, manifest: EnvManifest, lease: LeaseSpec) -> str:
        endpoint, _ = cls._resolve_endpoint_with_source(manifest, lease)
        return endpoint

    async def spawn(
        self, manifest: EnvManifest, lease: LeaseSpec
    ) -> RemoteRuntimeInstance:
        endpoint, source = self._resolve_endpoint_with_source(manifest, lease)
        host_env_url = os.environ.get("RLINF_REMOTE_ENV_URL")
        token: str | None = None
        if source == "env":
            token = os.environ.get("RLINF_REMOTE_ENV_TOKEN")
        elif source == "manifest":
            token = manifest.env_vars.get("RLINF_REMOTE_ENV_TOKEN")
            if not token and self._same_origin(endpoint, host_env_url):
                token = os.environ.get("RLINF_REMOTE_ENV_TOKEN")
        elif self._same_origin(endpoint, host_env_url):
            token = os.environ.get("RLINF_REMOTE_ENV_TOKEN")
        headers = {"Authorization": f"Bearer {token}"} if token else None
        client = HTTPTransportClient(endpoint, headers=headers)
        client_id = f"remote-{lease.lease_id}"
        try:
            resp = await client.post_json(
                "/acquire",
                {
                    "client_id": client_id,
                    "name": manifest.name,
                    "task": lease.task,
                },
            )
            lease_id = str(resp["lease_id"])
        except BaseException:
            await client.aclose()
            raise
        return RemoteRuntimeInstance(
            instance_id=lease.lease_id,
            endpoint=endpoint,
            lease_id=lease_id,
            client_id=client_id,
            client=client,
        )

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, RemoteRuntimeInstance):
            with contextlib.suppress(Exception):
                await instance._client.post_json(
                    "/release",
                    {
                        "client_id": instance._client_id,
                        "lease_id": instance.lease_id,
                    },
                )
            await instance._client.aclose()


# ---------------------------------------------------------------------------
# 2. Kubernetes Agent Sandbox / Pod Provider (k8s)
# ---------------------------------------------------------------------------


class K8sSandboxInstance(RuntimeInstance):
    """Running Kubernetes Pod/Agent-Sandbox managed via ``kubectl``."""

    def __init__(
        self,
        *,
        instance_id: str,
        pod_name: str,
        namespace: str,
        kubectl_bin: str,
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name="k8s",
            workdir=Path("/workspace"),
        )
        self.pod_name = pod_name
        self.namespace = namespace
        self._kubectl = kubectl_bin

    async def _run_kubectl(
        self,
        args: Sequence[str],
        *,
        timeout_s: float = 30.0,
        stdin_data: bytes | None = None,
    ) -> ExecResult:
        loop = asyncio.get_running_loop()
        start = loop.time()
        proc = await asyncio.create_subprocess_exec(
            self._kubectl,
            "-n",
            self.namespace,
            *args,
            stdin=asyncio.subprocess.PIPE if stdin_data is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(stdin_data), timeout=timeout_s
            )
            rc = int(proc.returncode if proc.returncode is not None else -1)
        except asyncio.TimeoutError:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            stdout_b, stderr_b = await proc.communicate()
            rc = -9
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
            raise
        return ExecResult(
            exit_code=rc,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_s=loop.time() - start,
        )

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        cmd_str = (
            command if isinstance(command, str) else shlex.join(str(c) for c in command)
        )
        exports = RuntimeDriver.format_shell_env_exports(env)
        prefix = f"{exports}; " if exports else ""
        if cwd:
            self.validate_rel_path(cwd, context="/workspace")
            target_cwd = f"/workspace/{cwd}"
        else:
            target_cwd = "/workspace"
        wrapped = f"cd {shlex.quote(target_cwd)} && {prefix}{cmd_str}"
        return await self._run_kubectl(
            ["exec", self.pod_name, "--", "/bin/sh", "-c", wrapped],
            timeout_s=timeout_s,
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        self.validate_rel_path(rel_path, context="/workspace")
        full_dst = f"/workspace/{rel_path}"
        parent_dir = str(Path(full_dst).parent)
        res = await self._run_kubectl(
            [
                "exec",
                "-i",
                self.pod_name,
                "--",
                "/bin/sh",
                "-c",
                f"mkdir -p {shlex.quote(parent_dir)} && cat > {shlex.quote(full_dst)}",
            ],
            stdin_data=content,
        )
        if res.exit_code != 0:
            raise RuntimeError(f"k8s put_file failed: {res.stderr.strip()}")

    async def get_file(self, rel_path: str) -> bytes:
        self.validate_rel_path(rel_path, context="/workspace")
        dst = shlex.quote(f"/workspace/{rel_path}")
        res = await self.exec(f"base64 -w0 {dst} 2>/dev/null || base64 {dst}")
        if res.exit_code != 0:
            raise FileNotFoundError(
                f"k8s get_file({rel_path!r}) failed: {res.stderr.strip()}"
            )
        return base64.b64decode(res.stdout.strip())

    async def health(self) -> bool:
        res = await self._run_kubectl(
            ["get", "pod", self.pod_name, "-o", "jsonpath={.status.phase}"],
            timeout_s=5.0,
        )
        return res.exit_code == 0 and res.stdout.strip() == "Running"

    async def reset(self) -> None:
        await self.exec(
            "rm -rf /workspace/* /workspace/.[!.]* /workspace/..?* 2>/dev/null || true"
        )


@dataclass(frozen=True)
class K8sSandboxConfig:
    """Resolved Kubernetes sandbox provider configuration."""

    mode: Literal["pod", "agent_sandbox"] = "pod"
    namespace: str = "default"
    runtime_class: str | None = None
    router_url: str | None = None
    template_name: str | None = None
    warm_pool_name: str | None = None
    api_group: str = "extensions.agents.x-k8s.io"
    api_version: str = "v1alpha1"
    port: int = 8888
    protocol: Literal["auto", "envd", "agent_sandbox_http"] = "auto"
    token: str | None = None
    envd_image: str | None = None
    claim_ready_timeout_s: float = 60.0

    @classmethod
    def from_manifest_and_lease(
        cls,
        manifest: EnvManifest,
        lease: LeaseSpec,
    ) -> K8sSandboxConfig:
        """Build configuration from ``lease.task['k8s']`` and env vars."""
        merged_env = {**manifest.env_vars, **lease.env_vars}
        raw = lease.task.get("k8s") if isinstance(lease.task.get("k8s"), dict) else {}

        mode_raw = str(
            raw.get("mode") or merged_env.get("RLINF_K8S_MODE") or "pod"
        ).strip()
        if mode_raw not in ("pod", "agent_sandbox"):
            raise ValueError(
                f"Expected k8s.mode to be 'pod' or 'agent_sandbox', got {mode_raw!r}."
            )
        protocol_raw = str(
            raw.get("protocol") or merged_env.get("RLINF_K8S_PROTOCOL") or "auto"
        ).strip()
        if protocol_raw not in ("auto", "envd", "agent_sandbox_http"):
            raise ValueError(
                "Expected k8s.protocol to be 'auto', 'envd', or 'agent_sandbox_http', "
                f"got {protocol_raw!r}."
            )

        router_raw = raw.get("router_url") or merged_env.get("RLINF_K8S_ROUTER_URL")
        router_url = str(router_raw).rstrip("/") if router_raw else None
        if router_url is not None:
            parsed = urlparse(router_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(
                    f"Expected HTTP/HTTPS k8s.router_url, got {router_url!r}."
                )

        raw_port = raw.get("port")
        if raw_port is None:
            raw_port = merged_env.get("RLINF_K8S_PORT")
        port = 8888 if raw_port is None else int(raw_port)
        if not (1 <= port <= 65535):
            raise ValueError(f"Expected k8s.port in 1..65535, got {port}.")

        raw_timeout = raw.get("claim_ready_timeout_s")
        if raw_timeout is None:
            raw_timeout = merged_env.get("RLINF_K8S_CLAIM_TIMEOUT_S")
        timeout_s = 60.0 if raw_timeout is None else float(raw_timeout)
        if timeout_s <= 0:
            raise ValueError(
                f"Expected k8s.claim_ready_timeout_s > 0, got {timeout_s}."
            )

        token_raw = raw.get("token") or merged_env.get("RLINF_K8S_TOKEN")
        if token_raw is None:
            token_env = raw.get("token_env") or merged_env.get("RLINF_K8S_TOKEN_ENV")
            if token_env:
                token_raw = os.environ.get(str(token_env))

        return cls(
            mode=mode_raw,  # type: ignore[arg-type]
            namespace=str(
                raw.get("namespace")
                or merged_env.get("RLINF_K8S_NAMESPACE")
                or "default"
            ),
            runtime_class=(
                str(raw["runtime_class"])
                if raw.get("runtime_class")
                else merged_env.get("RLINF_K8S_RUNTIME_CLASS")
            ),
            router_url=router_url,
            template_name=(
                str(raw["template_name"])
                if raw.get("template_name")
                else merged_env.get("RLINF_K8S_TEMPLATE")
            ),
            warm_pool_name=(
                str(raw["warm_pool_name"])
                if raw.get("warm_pool_name")
                else merged_env.get("RLINF_K8S_WARM_POOL")
            ),
            api_group=str(raw.get("api_group") or "extensions.agents.x-k8s.io"),
            api_version=str(raw.get("api_version") or "v1alpha1"),
            port=port,
            protocol=protocol_raw,  # type: ignore[arg-type]
            token=str(token_raw) if token_raw else None,
            envd_image=(
                str(raw["envd_image"])
                if raw.get("envd_image")
                else merged_env.get("RLINF_K8S_ENVD_IMAGE")
            ),
            claim_ready_timeout_s=timeout_s,
        )


class AgentSandboxInstance(RuntimeInstance):
    """Kubernetes Agent Sandbox lease routed via ``sandbox-router`` HTTP headers.

    Routes traffic through ``sandbox-router`` using ``X-Sandbox-ID``,
    ``X-Sandbox-Namespace``, and ``X-Sandbox-Port`` headers. Speaks either
    RLinf's binary ``rlinf-envd`` HTTP framing (``POST /envd``) or standard
    Agent Sandbox HTTP endpoints (``/execute``, ``/upload``, ``/download``,
    ``/health``), selected explicitly or auto-detected via ``X-RLinf-Envd``.
    """

    def __init__(
        self,
        *,
        instance_id: str,
        claim_name: str,
        sandbox_id: str,
        namespace: str,
        router_url: str,
        port: int = 8888,
        protocol: Literal["auto", "envd", "agent_sandbox_http"] = "auto",
        token: str | None = None,
        kubectl_bin: str | None = None,
        api_group: str = "extensions.agents.x-k8s.io",
        api_version: str = "v1alpha1",
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name="k8s",
            workdir=Path("/workspace"),
            endpoint=router_url.rstrip("/"),
        )
        self.claim_name = claim_name
        self.sandbox_id = sandbox_id
        self.namespace = namespace
        self.router_url = router_url.rstrip("/")
        self.port = port
        self._requested_protocol = protocol
        self._resolved_protocol: Literal["envd", "agent_sandbox_http"] | None = (
            None if protocol == "auto" else protocol
        )
        self._token = token
        self._kubectl = kubectl_bin
        self._api_group = api_group
        self._api_version = api_version
        self._session: aiohttp.ClientSession | None = None
        self._envd: EnvdClient | None = None

    @property
    def active_protocol(self) -> str:
        """Negotiated data-plane protocol (``envd``, ``agent_sandbox_http``, or ``auto``)."""
        return self._resolved_protocol or self._requested_protocol

    def routing_headers(self) -> dict[str, str]:
        """Return ``sandbox-router`` routing headers for this sandbox lease."""
        headers = {
            "X-Sandbox-ID": self.sandbox_id,
            "X-Sandbox-Namespace": self.namespace,
            "X-Sandbox-Port": str(self.port),
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(trust_env=False)
        return self._session

    def _ensure_envd(self) -> EnvdClient:
        if self._envd is None:
            self._envd = EnvdClient(
                http_url=self.router_url,
                headers={
                    "X-Sandbox-ID": self.sandbox_id,
                    "X-Sandbox-Namespace": self.namespace,
                    "X-Sandbox-Port": str(self.port),
                },
                token=self._token,
            )
        return self._envd

    async def negotiate_protocol(
        self, *, timeout_s: float = 5.0
    ) -> Literal["envd", "agent_sandbox_http"]:
        """Probe ``sandbox-router`` once to select ``envd`` or ``agent_sandbox_http``.

        Only caches a protocol on a definitive non-5xx response so transient
        startup 502/503 or connection errors never latch the wrong protocol.
        """
        if self._resolved_protocol is not None:
            return self._resolved_protocol
        session = self._ensure_session()
        headers = self.routing_headers()
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with session.get(
            f"{self.router_url}/healthz", headers=headers, timeout=timeout
        ) as resp:
            if resp.status == 200 and resp.headers.get("X-RLinf-Envd") == "1":
                self._resolved_protocol = "envd"
                return "envd"
            if resp.status == 200:
                self._resolved_protocol = "agent_sandbox_http"
                return "agent_sandbox_http"
            if resp.status >= 500:
                raise aiohttp.ClientResponseError(
                    resp.request_info,
                    resp.history,
                    status=resp.status,
                    message=f"transient sandbox-router status {resp.status}",
                )
        async with session.get(
            f"{self.router_url}/health", headers=headers, timeout=timeout
        ) as resp:
            if resp.status == 200 and resp.headers.get("X-RLinf-Envd") == "1":
                self._resolved_protocol = "envd"
                return "envd"
            if resp.status < 500:
                self._resolved_protocol = "agent_sandbox_http"
                return "agent_sandbox_http"
            raise aiohttp.ClientResponseError(
                resp.request_info,
                resp.history,
                status=resp.status,
                message=f"transient sandbox-router status {resp.status}",
            )

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        proto = await self.negotiate_protocol(timeout_s=min(5.0, timeout_s))
        cmd_str = (
            command
            if isinstance(command, str)
            else " ".join(shlex.quote(str(a)) for a in command)
        )
        safe_cwd = (
            self.validate_rel_path(cwd, context="Agent Sandbox cwd")
            if cwd is not None and cwd != ""
            else None
        )
        if proto == "envd":
            return await self._ensure_envd().exec(
                cmd_str, timeout_s=timeout_s, cwd=safe_cwd or "", env=env
            )

        payload: dict[str, Any] = {"command": cmd_str, "timeout": timeout_s}
        if safe_cwd is not None:
            payload["cwd"] = safe_cwd
        if env:
            payload["env"] = dict(env)
        session = self._ensure_session()
        timeout = aiohttp.ClientTimeout(total=timeout_s + 10.0)
        async with session.post(
            f"{self.router_url}/execute",
            json=payload,
            headers=self.routing_headers(),
            timeout=timeout,
        ) as resp:
            if resp.status >= 400:
                detail = await resp.text()
                raise RuntimeError(
                    f"Agent Sandbox /execute failed (HTTP {resp.status}): {detail.strip()}"
                )
            data = await resp.json()
        return ExecResult(
            exit_code=int(data.get("exit_code", data.get("returncode", -1))),
            stdout=str(data.get("stdout", "")),
            stderr=str(data.get("stderr", "")),
            timed_out=bool(data.get("timed_out", False)),
            duration_s=float(data.get("duration_s", 0.0)),
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        safe_path = self.validate_rel_path(rel_path, context="Agent Sandbox put_file")
        proto = await self.negotiate_protocol()
        if proto == "envd":
            await self._ensure_envd().put_file(safe_path, content)
            return
        session = self._ensure_session()
        form = aiohttp.FormData()
        form.add_field(
            "file",
            content,
            filename=Path(safe_path).name,
            content_type="application/octet-stream",
        )
        async with session.post(
            f"{self.router_url}/upload",
            params={"path": safe_path},
            data=form,
            headers=self.routing_headers(),
            timeout=aiohttp.ClientTimeout(total=60.0),
        ) as resp:
            if resp.status >= 400:
                detail = await resp.text()
                raise RuntimeError(
                    f"Agent Sandbox /upload({safe_path!r}) failed (HTTP {resp.status}): {detail.strip()}"
                )

    async def get_file(self, rel_path: str) -> bytes:
        safe_path = self.validate_rel_path(rel_path, context="Agent Sandbox get_file")
        proto = await self.negotiate_protocol()
        if proto == "envd":
            return await self._ensure_envd().get_file(safe_path)
        session = self._ensure_session()
        async with session.get(
            f"{self.router_url}/download/{quote(safe_path, safe='/')}",
            headers=self.routing_headers(),
            timeout=aiohttp.ClientTimeout(total=60.0),
        ) as resp:
            if resp.status == 404:
                raise FileNotFoundError(f"Agent Sandbox file not found: {safe_path!r}.")
            if resp.status >= 400:
                detail = await resp.text()
                raise RuntimeError(
                    f"Agent Sandbox /download({safe_path!r}) failed (HTTP {resp.status}): {detail.strip()}"
                )
            return await resp.read()

    async def health(self) -> bool:
        try:
            proto = await self.negotiate_protocol(timeout_s=5.0)
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            return False
        if proto == "envd":
            return await self._ensure_envd().health()
        session = self._ensure_session()
        headers = self.routing_headers()
        timeout = aiohttp.ClientTimeout(total=5.0)
        for path in ("/health", "/healthz"):
            try:
                async with session.get(
                    f"{self.router_url}{path}", headers=headers, timeout=timeout
                ) as resp:
                    if resp.status == 200:
                        return True
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                continue
        return False

    async def reset(self) -> None:
        proto = await self.negotiate_protocol()
        if proto == "envd":
            await self._ensure_envd().reset()
            return
        await self.exec(
            "rm -rf /workspace/* /workspace/.[!.]* /workspace/..?* 2>/dev/null || true"
        )

    async def aclose(self) -> None:
        """Close underlying HTTP sessions and ``rlinf-envd`` client."""
        if self._envd is not None:
            await self._envd.aclose()
            self._envd = None
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None


@RuntimeRegistry.register("k8s")
class K8sSandboxRuntime(RuntimeDriver):
    """L4 Kubernetes Pod and ``kubernetes-sigs/agent-sandbox`` CRD provider."""

    name = "k8s"
    AGENT_SANDBOX_API_GROUP: ClassVar[str] = "extensions.agents.x-k8s.io"
    AGENT_SANDBOX_API_VERSION: ClassVar[str] = "v1alpha1"
    DEFAULT_ENVD_IMAGE: ClassVar[str] = "ghcr.io/rlinf/rlinf-envd:latest"

    @staticmethod
    def sanitize_name(raw: str) -> str:
        """Convert an arbitrary identifier into a valid DNS-1123 Kubernetes resource name."""
        cleaned = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
        cleaned = cleaned[:63].rstrip("-")
        return cleaned or "rlinf-sandbox"

    @classmethod
    def probe(cls) -> RuntimeCapabilities:
        kubectl = shutil.which("kubectl")
        has_cfg = bool(
            os.environ.get("KUBECONFIG")
            or os.environ.get("KUBERNETES_SERVICE_HOST")
            or (Path.home() / ".kube" / "config").is_file()
        )
        available = kubectl is not None and has_cfg
        reason = None
        if kubectl is None:
            reason = "`kubectl` binary not found in PATH"
        elif not has_cfg:
            reason = "No Kubernetes kubeconfig or in-cluster service account found"
        return RuntimeCapabilities(
            isolation="remote",
            supports_snapshot=False,
            supports_fork=False,
            supports_pause=False,
            supports_gpu=True,
            supports_vectorized=False,
            available=available,
            reason=reason,
        )

    @classmethod
    def build_sandbox_template_manifest(
        cls,
        *,
        template_name: str,
        namespace: str,
        manifest: EnvManifest,
        lease: LeaseSpec,
        runtime_class: str | None = None,
        port: int = 8888,
        inject_envd: bool = True,
        envd_image: str | None = None,
        token_env_name: str | None = None,
        api_group: str = AGENT_SANDBOX_API_GROUP,
        api_version: str = AGENT_SANDBOX_API_VERSION,
    ) -> dict[str, Any]:
        """Build an ``agents.x-k8s.io/v1alpha1`` ``SandboxTemplate`` manifest.

        When ``inject_envd`` is enabled, an ``initContainer`` copies the static
        ``rlinf-envd`` binary into a shared ``emptyDir`` volume so the user's
        task image needs zero manual modification.
        """
        image = manifest.image or "python:3.11-slim"
        res = lease.resources
        cpu_m = f"{max(100, int(res.cpu * 1000))}m"
        mem = f"{res.memory_mb}Mi"
        limits: dict[str, str] = {"cpu": cpu_m, "memory": mem}
        if res.gpu > 0:
            limits["nvidia.com/gpu"] = str(int(max(1, round(res.gpu))))
        env_list = [
            {"name": k, "value": v}
            for k, v in {**manifest.env_vars, **lease.env_vars}.items()
            if not k.startswith("RLINF_K8S_")
        ]
        container: dict[str, Any] = {
            "name": "sandbox",
            "image": image,
            "workingDir": "/workspace",
            "ports": [{"name": "sandbox", "containerPort": port, "protocol": "TCP"}],
            "env": env_list,
            "resources": {"requests": limits, "limits": limits},
            "securityContext": {
                "allowPrivilegeEscalation": False,
                "capabilities": {"drop": ["ALL"]},
            },
        }
        pod_spec: dict[str, Any] = {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "containers": [container],
        }
        if runtime_class:
            pod_spec["runtimeClassName"] = runtime_class

        if inject_envd:
            # Pass auth token via RLINF_ENVD_TOKEN env var (never CLI --token,
            # which would be readable in /proc/1/cmdline by guest processes).
            if token_env_name:
                if not RuntimeDriver.SAFE_ENV_KEY_RE.match(token_env_name):
                    raise ValueError(
                        f"Expected valid POSIX identifier for token_env_name, got {token_env_name!r}."
                    )
                if token_env_name != "RLINF_ENVD_TOKEN":
                    env_list.append(
                        {
                            "name": "RLINF_ENVD_TOKEN",
                            "value": f"$({token_env_name})",
                        }
                    )
            container["command"] = [
                "/opt/rlinf/rlinf-envd",
                "--http",
                f"0.0.0.0:{port}",
                "--workspace",
                "/workspace",
            ]
            container["volumeMounts"] = [
                {"name": "rlinf-envd-bin", "mountPath": "/opt/rlinf", "readOnly": True}
            ]
            container["readinessProbe"] = {
                "httpGet": {"path": "/healthz", "port": port},
                "initialDelaySeconds": 1,
                "periodSeconds": 2,
            }
            pod_spec["initContainers"] = [
                {
                    "name": "inject-rlinf-envd",
                    "image": envd_image or cls.DEFAULT_ENVD_IMAGE,
                    "command": [
                        "/bin/sh",
                        "-c",
                        "cp /rlinf-envd /opt/rlinf/rlinf-envd && chmod 0755 /opt/rlinf/rlinf-envd",
                    ],
                    "volumeMounts": [
                        {"name": "rlinf-envd-bin", "mountPath": "/opt/rlinf"}
                    ],
                }
            ]
            pod_spec["volumes"] = [{"name": "rlinf-envd-bin", "emptyDir": {}}]

        env_label = cls.sanitize_name(manifest.name)
        return {
            "apiVersion": f"{api_group}/{api_version}",
            "kind": "SandboxTemplate",
            "metadata": {
                "name": template_name,
                "namespace": namespace,
                "labels": {
                    "app.kubernetes.io/managed-by": "rlinf",
                    "rlinf.ai/env": env_label,
                },
            },
            "spec": {
                "podTemplate": {
                    "metadata": {
                        "labels": {
                            "app.kubernetes.io/managed-by": "rlinf",
                            "rlinf.ai/env": env_label,
                        }
                    },
                    "spec": pod_spec,
                }
            },
        }

    @classmethod
    def build_warm_pool_manifest(
        cls,
        *,
        pool_name: str,
        template_name: str,
        namespace: str,
        replicas: int,
        api_group: str = AGENT_SANDBOX_API_GROUP,
        api_version: str = AGENT_SANDBOX_API_VERSION,
    ) -> dict[str, Any]:
        """Build an ``agents.x-k8s.io/v1alpha1`` ``SandboxWarmPool`` manifest."""
        if replicas < 0:
            raise ValueError(f"Expected warm pool replicas >= 0, got {replicas}.")
        return {
            "apiVersion": f"{api_group}/{api_version}",
            "kind": "SandboxWarmPool",
            "metadata": {
                "name": pool_name,
                "namespace": namespace,
                "labels": {"app.kubernetes.io/managed-by": "rlinf"},
            },
            "spec": {
                "replicas": replicas,
                "sandboxTemplateRef": {"name": template_name},
            },
        }

    @classmethod
    def build_sandbox_claim_manifest(
        cls,
        *,
        claim_name: str,
        template_name: str,
        namespace: str,
        env_name: str,
        api_group: str = AGENT_SANDBOX_API_GROUP,
        api_version: str = AGENT_SANDBOX_API_VERSION,
    ) -> dict[str, Any]:
        """Build an ``agents.x-k8s.io/v1alpha1`` ``SandboxClaim`` manifest."""
        return {
            "apiVersion": f"{api_group}/{api_version}",
            "kind": "SandboxClaim",
            "metadata": {
                "name": claim_name,
                "namespace": namespace,
                "labels": {
                    "app.kubernetes.io/managed-by": "rlinf",
                    "rlinf.ai/env": cls.sanitize_name(env_name),
                },
            },
            "spec": {
                "sandboxTemplateRef": {"name": template_name},
            },
        }

    @staticmethod
    def build_pod_manifest(
        *,
        pod_name: str,
        namespace: str,
        manifest: EnvManifest,
        lease: LeaseSpec,
        runtime_class: str | None = None,
    ) -> dict[str, Any]:
        """Build a hardened Kubernetes Pod specification for an isolated sandbox."""
        image = manifest.image or "python:3.11-slim"
        res = lease.resources
        cpu_m = f"{max(100, int(res.cpu * 1000))}m"
        mem = f"{res.memory_mb}Mi"
        limits: dict[str, str] = {"cpu": cpu_m, "memory": mem}
        if res.gpu > 0:
            limits["nvidia.com/gpu"] = str(int(max(1, round(res.gpu))))
        env_list = [
            {"name": k, "value": v}
            for k, v in {**manifest.env_vars, **lease.env_vars}.items()
            if not k.startswith("RLINF_K8S_")
        ]
        spec: dict[str, Any] = {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "containers": [
                {
                    "name": "sandbox",
                    "image": image,
                    "command": [
                        "/bin/sh",
                        "-c",
                        "mkdir -p /workspace && sleep infinity",
                    ],
                    "workingDir": "/workspace",
                    "env": env_list,
                    "resources": {"requests": limits, "limits": limits},
                    "securityContext": {
                        "allowPrivilegeEscalation": False,
                        "capabilities": {"drop": ["ALL"]},
                    },
                }
            ],
        }
        if runtime_class:
            spec["runtimeClassName"] = runtime_class
        return {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {
                "name": pod_name,
                "namespace": namespace,
                "labels": {
                    "app.kubernetes.io/managed-by": "rlinf",
                    "rlinf.ai/env": K8sSandboxRuntime.sanitize_name(manifest.name),
                },
            },
            "spec": spec,
        }

    async def _spawn_agent_sandbox(
        self,
        manifest: EnvManifest,
        lease: LeaseSpec,
        cfg: K8sSandboxConfig,
        kubectl: str,
    ) -> AgentSandboxInstance:
        if not cfg.router_url:
            raise ValueError(
                "k8s.mode='agent_sandbox' requires 'router_url' (or RLINF_K8S_ROUTER_URL) "
                "pointing to the Agent Sandbox sandbox-router service."
            )
        template_name = cfg.template_name or self.sanitize_name(
            f"rlinf-{manifest.name}"
        )
        claim_name = self.sanitize_name(f"rlinf-claim-{lease.lease_id}")
        claim_spec = self.build_sandbox_claim_manifest(
            claim_name=claim_name,
            template_name=template_name,
            namespace=cfg.namespace,
            env_name=manifest.name,
            api_group=cfg.api_group,
            api_version=cfg.api_version,
        )

        proc = await asyncio.create_subprocess_exec(
            kubectl,
            "-n",
            cfg.namespace,
            "apply",
            "-f",
            "-",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        inst: AgentSandboxInstance | None = None
        get_proc: asyncio.subprocess.Process | None = None
        try:
            try:
                _, err = await proc.communicate(json.dumps(claim_spec).encode("utf-8"))
            except BaseException:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
                raise
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed creating SandboxClaim {claim_name}: "
                    f"{err.decode('utf-8', errors='replace').strip()}"
                )

            sandbox_id: str | None = None
            deadline = asyncio.get_running_loop().time() + cfg.claim_ready_timeout_s
            while asyncio.get_running_loop().time() < deadline:
                get_proc = await asyncio.create_subprocess_exec(
                    kubectl,
                    "-n",
                    cfg.namespace,
                    "get",
                    f"sandboxclaims.{cfg.api_group}",
                    claim_name,
                    "-o",
                    "json",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, _ = await get_proc.communicate()
                rc = get_proc.returncode
                get_proc = None
                if rc == 0 and out:
                    data = json.loads(out.decode("utf-8"))
                    status = data.get("status") or {}
                    sb = status.get("sandbox") or {}
                    bound = sb.get("name") or sb.get("Name")
                    if bound:
                        sandbox_id = str(bound)
                        break
                await asyncio.sleep(0.25)

            if not sandbox_id:
                raise TimeoutError(
                    f"SandboxClaim {claim_name!r} in namespace {cfg.namespace!r} did not "
                    f"bind a Sandbox within {cfg.claim_ready_timeout_s}s."
                )

            inst = AgentSandboxInstance(
                instance_id=lease.lease_id,
                claim_name=claim_name,
                sandbox_id=sandbox_id,
                namespace=cfg.namespace,
                router_url=cfg.router_url,
                port=cfg.port,
                protocol=cfg.protocol,
                token=cfg.token,
                kubectl_bin=kubectl,
                api_group=cfg.api_group,
                api_version=cfg.api_version,
            )
            while asyncio.get_running_loop().time() < deadline:
                if await inst.health():
                    return inst
                await asyncio.sleep(0.25)
            raise TimeoutError(
                f"Agent Sandbox {sandbox_id!r} via {cfg.router_url} did not pass health "
                f"check within {cfg.claim_ready_timeout_s}s."
            )
        except BaseException:
            if get_proc is not None and get_proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    get_proc.kill()
                with contextlib.suppress(Exception):
                    await get_proc.wait()
            if inst is not None:
                with contextlib.suppress(Exception):
                    await inst.aclose()
            del_proc = await asyncio.create_subprocess_exec(
                kubectl,
                "-n",
                cfg.namespace,
                "delete",
                f"sandboxclaims.{cfg.api_group}",
                claim_name,
                "--ignore-not-found=true",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            with contextlib.suppress(Exception):
                await del_proc.communicate()
            raise

    async def spawn(
        self, manifest: EnvManifest, lease: LeaseSpec
    ) -> K8sSandboxInstance | AgentSandboxInstance:
        kubectl = shutil.which("kubectl")
        if kubectl is None:
            raise RuntimeError("`kubectl` is required for k8s runtime.")
        cfg = K8sSandboxConfig.from_manifest_and_lease(manifest, lease)
        if cfg.mode == "agent_sandbox":
            return await self._spawn_agent_sandbox(manifest, lease, cfg, kubectl)

        namespace = cfg.namespace
        runtime_class = cfg.runtime_class
        pod_name = self.sanitize_name(f"rlinf-{lease.lease_id}")
        pod_spec = self.build_pod_manifest(
            pod_name=pod_name,
            namespace=namespace,
            manifest=manifest,
            lease=lease,
            runtime_class=runtime_class,
        )
        inst = K8sSandboxInstance(
            instance_id=lease.lease_id,
            pod_name=pod_name,
            namespace=namespace,
            kubectl_bin=kubectl,
        )
        proc = await asyncio.create_subprocess_exec(
            kubectl,
            "-n",
            namespace,
            "apply",
            "-f",
            "-",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, err = await proc.communicate(json.dumps(pod_spec).encode("utf-8"))
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
            with contextlib.suppress(Exception):
                await self.destroy(inst)
            raise
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed creating Kubernetes sandbox pod {pod_name}: "
                f"{err.decode('utf-8', errors='replace').strip()}"
            )
        wait_proc = await asyncio.create_subprocess_exec(
            kubectl,
            "-n",
            namespace,
            "wait",
            "--for=condition=Ready",
            f"pod/{pod_name}",
            "--timeout=60s",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, wait_err = await wait_proc.communicate()
            if wait_proc.returncode != 0:
                raise RuntimeError(
                    f"Kubernetes sandbox pod {pod_name} failed to become Ready: "
                    f"{wait_err.decode('utf-8', errors='replace').strip()}"
                )
        except BaseException:
            if wait_proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    wait_proc.kill()
                with contextlib.suppress(Exception):
                    await wait_proc.wait()
            with contextlib.suppress(Exception):
                await self.destroy(inst)
            raise
        return inst

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, AgentSandboxInstance):
            await instance.aclose()
            if instance._kubectl:
                proc = await asyncio.create_subprocess_exec(
                    instance._kubectl,
                    "-n",
                    instance.namespace,
                    "delete",
                    f"sandboxclaims.{instance._api_group}",
                    instance.claim_name,
                    "--ignore-not-found=true",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await proc.communicate()
            return
        if isinstance(instance, K8sSandboxInstance):
            proc = await asyncio.create_subprocess_exec(
                instance._kubectl,
                "-n",
                instance.namespace,
                "delete",
                "pod",
                instance.pod_name,
                "--ignore-not-found=true",
                "--grace-period=0",
                "--force",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()


# ---------------------------------------------------------------------------
# 3. Cloud Sandbox Provider (E2B / Modal)
# ---------------------------------------------------------------------------


class CloudSandboxInstance(RuntimeInstance):
    """Cloud-hosted sandbox lease (E2B REST/SDK or Modal Sandbox)."""

    def __init__(
        self,
        *,
        instance_id: str,
        provider: str,
        sandbox_id: str,
        client: HTTPTransportClient,
        endpoint: str,
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name="cloud",
            workdir=Path("/workspace"),
            endpoint=endpoint,
        )
        self.provider = provider
        self.sandbox_id = sandbox_id
        self._client = client

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        cmd_str = (
            command if isinstance(command, str) else shlex.join(str(c) for c in command)
        )
        if cwd:
            self.validate_rel_path(cwd, context="/workspace")
            target_cwd = f"/workspace/{cwd}"
        else:
            target_cwd = "/workspace"
        data = await self._client.post_json(
            f"/sandboxes/{self.sandbox_id}/exec",
            {
                "cmd": cmd_str,
                "timeout_s": timeout_s,
                "cwd": target_cwd,
                "env": env or {},
            },
            timeout_s=timeout_s + 10.0,
        )
        return ExecResult(
            exit_code=int(data.get("exit_code", 0)),
            stdout=str(data.get("stdout", "")),
            stderr=str(data.get("stderr", "")),
            timed_out=bool(data.get("timed_out", False)),
            duration_s=float(data.get("duration_s", 0.0)),
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        self.validate_rel_path(rel_path, context="/workspace")
        await self._client.post_json(
            f"/sandboxes/{self.sandbox_id}/files",
            {
                "path": f"/workspace/{rel_path}",
                "content_b64": base64.b64encode(content).decode("ascii"),
            },
        )

    async def get_file(self, rel_path: str) -> bytes:
        self.validate_rel_path(rel_path, context="/workspace")
        encoded_path = quote(f"/workspace/{rel_path}", safe="/")
        data = await self._client.get_json(
            f"/sandboxes/{self.sandbox_id}/files?path={encoded_path}"
        )
        return base64.b64decode(str(data["content_b64"]))

    async def health(self) -> bool:
        try:
            data = await self._client.get_json(
                f"/sandboxes/{self.sandbox_id}/health", timeout_s=5.0
            )
            return bool(data.get("alive", True))
        except Exception:
            return False

    async def reset(self) -> None:
        await self.exec(
            "rm -rf /workspace/* /workspace/.[!.]* /workspace/..?* 2>/dev/null || true"
        )


@RuntimeRegistry.register("cloud")
class CloudSandboxRuntime(RuntimeDriver):
    """L4 cloud sandbox provider supporting E2B and Modal HTTP/API gateways."""

    name = "cloud"

    @classmethod
    def _detect_provider(cls) -> tuple[str | None, str | None]:
        if os.environ.get("RLINF_CLOUD_SANDBOX_URL"):
            return "custom", None
        if os.environ.get("E2B_API_KEY"):
            return "e2b", None
        if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
            return "modal", None
        return (
            None,
            "Set RLINF_CLOUD_SANDBOX_URL, E2B_API_KEY, or MODAL_TOKEN_ID+MODAL_TOKEN_SECRET",
        )

    @classmethod
    def probe(cls) -> RuntimeCapabilities:
        provider, reason = cls._detect_provider()
        return RuntimeCapabilities(
            isolation="remote",
            supports_snapshot=False,
            supports_fork=False,
            supports_pause=False,
            supports_gpu=True,
            supports_vectorized=False,
            available=provider is not None,
            reason=reason,
        )

    @staticmethod
    def build_create_payload(
        manifest: EnvManifest, lease: LeaseSpec, *, provider: str
    ) -> dict[str, Any]:
        """Build the provider-agnostic sandbox creation request body."""
        return {
            "provider": provider,
            "template": manifest.image or "base",
            "env_name": manifest.name,
            "resources": lease.resources.to_dict(),
            "env_vars": {**manifest.env_vars, **lease.env_vars},
            "network": manifest.network if lease.network is None else lease.network,
        }

    async def spawn(
        self, manifest: EnvManifest, lease: LeaseSpec
    ) -> CloudSandboxInstance:
        manifest_url = manifest.env_vars.get("RLINF_CLOUD_SANDBOX_URL")
        host_custom_url = os.environ.get("RLINF_CLOUD_SANDBOX_URL")
        headers: dict[str, str] | None = None
        if manifest_url:
            provider = "custom"
            base_url = manifest_url.rstrip("/")
            token = manifest.env_vars.get("RLINF_CLOUD_SANDBOX_TOKEN")
            if not token and RemoteRuntime._same_origin(base_url, host_custom_url):
                token = os.environ.get("RLINF_CLOUD_SANDBOX_TOKEN")
            if token:
                headers = {"Authorization": f"Bearer {token}"}
        else:
            provider, reason = self._detect_provider()
            if provider is None:
                raise RuntimeError(f"Cloud sandbox runtime unavailable: {reason}")
            if provider == "custom":
                assert host_custom_url is not None
                base_url = host_custom_url.rstrip("/")
                token = os.environ.get("RLINF_CLOUD_SANDBOX_TOKEN")
                if token:
                    headers = {"Authorization": f"Bearer {token}"}
            elif provider == "e2b":
                base_url = "https://api.e2b.dev"
                headers = {"X-API-Key": os.environ["E2B_API_KEY"]}
            else:
                base_url = "https://api.modal.com"
                headers = {
                    "Modal-Key": os.environ["MODAL_TOKEN_ID"],
                    "Modal-Secret": os.environ["MODAL_TOKEN_SECRET"],
                }

        client = HTTPTransportClient(base_url, headers=headers)
        try:
            resp = await client.post_json(
                "/sandboxes",
                self.build_create_payload(manifest, lease, provider=provider),
            )
            sandbox_id = str(resp["sandbox_id"])
        except BaseException:
            await client.aclose()
            raise
        return CloudSandboxInstance(
            instance_id=lease.lease_id,
            provider=provider,
            sandbox_id=sandbox_id,
            client=client,
            endpoint=f"{base_url}/sandboxes/{sandbox_id}",
        )

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, CloudSandboxInstance):
            with contextlib.suppress(Exception):
                await instance._client.post_json(
                    f"/sandboxes/{instance.sandbox_id}/kill", {}
                )
            await instance._client.aclose()


# ---------------------------------------------------------------------------
# 4. Physical / Emulator Android Device Farm Provider (adb)
# ---------------------------------------------------------------------------


class ADBDeviceInstance(RuntimeInstance):
    """Exclusive lease over one Android device/emulator in an ADB farm."""

    def __init__(
        self,
        *,
        instance_id: str,
        serial: str,
        adb_bin: str,
        workspace_remote: str = "/data/local/tmp/rlinf_workspace",
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name="adb",
            workdir=Path(workspace_remote),
            endpoint=f"adb://{serial}",
        )
        self.serial = serial
        self._adb = adb_bin
        self._workspace_remote = workspace_remote

    async def _run_adb(
        self, args: Sequence[str], *, timeout_s: float = 30.0
    ) -> ExecResult:
        loop = asyncio.get_running_loop()
        start = loop.time()
        proc = await asyncio.create_subprocess_exec(
            self._adb,
            "-s",
            self.serial,
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_s
            )
            rc = int(proc.returncode if proc.returncode is not None else -1)
        except asyncio.TimeoutError:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            stdout_b, stderr_b = await proc.communicate()
            rc = -9
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
            raise
        return ExecResult(
            exit_code=rc,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            duration_s=loop.time() - start,
        )

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        cmd_str = (
            command if isinstance(command, str) else shlex.join(str(c) for c in command)
        )
        if cwd:
            self.validate_rel_path(cwd, context="ADB workspace")
            target_cwd = f"{self._workspace_remote}/{cwd}"
        else:
            target_cwd = self._workspace_remote
        exports = RuntimeDriver.format_shell_env_exports(env)
        prefix = f"{exports}; " if exports else ""
        return await self._run_adb(
            [
                "shell",
                f"mkdir -p {shlex.quote(target_cwd)} && cd {shlex.quote(target_cwd)} && {prefix}{cmd_str}",
            ],
            timeout_s=timeout_s,
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        self.validate_rel_path(rel_path, context="ADB workspace")
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(content)
            tmp_path = Path(tf.name)
        try:
            remote_dst = f"{self._workspace_remote}/{rel_path}"
            await self._run_adb(
                ["shell", f"mkdir -p {shlex.quote(str(Path(remote_dst).parent))}"]
            )
            res = await self._run_adb(["push", str(tmp_path), remote_dst])
            if res.exit_code != 0:
                raise RuntimeError(f"adb push failed: {res.stderr.strip()}")
        finally:
            tmp_path.unlink(missing_ok=True)

    async def get_file(self, rel_path: str) -> bytes:
        self.validate_rel_path(rel_path, context="ADB workspace")
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            remote_src = f"{self._workspace_remote}/{rel_path}"
            res = await self._run_adb(["pull", remote_src, str(tmp_path)])
            if res.exit_code != 0:
                raise FileNotFoundError(
                    f"adb pull({rel_path!r}) failed: {res.stderr.strip()}"
                )
            return tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)

    async def screenshot(self) -> bytes:
        """Capture PNG screenshot directly from the leased Android device."""
        proc = await asyncio.create_subprocess_exec(
            self._adb,
            "-s",
            self.serial,
            "exec-out",
            "screencap",
            "-p",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=10.0
            )
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
            raise
        if proc.returncode != 0:
            raise RuntimeError(
                f"adb screencap failed: {stderr_b.decode('utf-8', errors='replace').strip()}"
            )
        return stdout_b

    async def health(self) -> bool:
        res = await self._run_adb(["get-state"], timeout_s=5.0)
        return res.exit_code == 0 and res.stdout.strip() == "device"

    async def reset(self) -> None:
        ws = shlex.quote(self._workspace_remote)
        await self._run_adb(
            [
                "shell",
                f"rm -rf {ws}/* {ws}/.[!.]* {ws}/..?* 2>/dev/null || true; input keyevent KEYCODE_HOME",
            ]
        )


@RuntimeRegistry.register("adb")
class ADBFarmRuntime(RuntimeDriver):
    """L4 physical / emulator Android device farm with exclusive serial leasing."""

    name = "adb"
    _leased_serials: set[str] = set()
    _serial_lock: threading.Lock = threading.Lock()

    @staticmethod
    def parse_devices(output: str) -> list[str]:
        """Extract online device serials from ``adb devices`` stdout."""
        serials: list[str] = []
        for line in output.splitlines():
            line = line.strip()
            if not line or line.startswith("List of devices"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                serials.append(parts[0])
        return serials

    @classmethod
    def _discover_serials(cls) -> tuple[str | None, list[str], str | None]:
        adb_bin = shutil.which("adb")
        if adb_bin is None:
            return None, [], "`adb` binary not found in PATH"
        try:
            proc = subprocess.run(
                [adb_bin, "devices"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
        except subprocess.TimeoutExpired:
            return adb_bin, [], "`adb devices` timed out"
        if proc.returncode != 0:
            return adb_bin, [], proc.stderr.strip() or "adb devices failed"
        serials = cls.parse_devices(proc.stdout)
        if not serials:
            return adb_bin, [], "No online Android devices reported by `adb devices`"
        return adb_bin, serials, None

    @classmethod
    def probe(cls) -> RuntimeCapabilities:
        adb_bin, serials, reason = cls._discover_serials()
        return RuntimeCapabilities(
            isolation="remote",
            supports_snapshot=False,
            supports_fork=False,
            supports_pause=False,
            supports_gpu=False,
            supports_vectorized=False,
            available=adb_bin is not None and len(serials) > 0,
            reason=reason,
        )

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        del manifest, env_dir
        _, serials, _ = self._discover_serials()
        return ArtifactRef(metadata={"devices": serials})

    async def spawn(self, manifest: EnvManifest, lease: LeaseSpec) -> ADBDeviceInstance:
        del manifest
        adb_bin, serials, reason = await asyncio.to_thread(self._discover_serials)
        if adb_bin is None or not serials:
            raise RuntimeError(f"ADB device farm unavailable: {reason}")
        requested = (lease.task or {}).get("adb_serial")
        with self._serial_lock:
            if requested:
                if requested not in serials:
                    raise RuntimeError(
                        f"Requested ADB device {requested!r} is not online."
                    )
                if requested in self._leased_serials:
                    raise RuntimeError(
                        f"Requested ADB device {requested!r} is already leased."
                    )
                chosen = str(requested)
            else:
                free = [s for s in serials if s not in self._leased_serials]
                if not free:
                    raise RuntimeError(
                        f"All {len(serials)} ADB farm devices are currently leased."
                    )
                chosen = free[0]
            self._leased_serials.add(chosen)
        inst = ADBDeviceInstance(
            instance_id=lease.lease_id,
            serial=chosen,
            adb_bin=adb_bin,
        )
        try:
            await inst.reset()
        except BaseException:
            with self._serial_lock:
                self._leased_serials.discard(chosen)
            raise
        return inst

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, ADBDeviceInstance):
            with contextlib.suppress(Exception):
                await instance.reset()
            with self._serial_lock:
                self._leased_serials.discard(instance.serial)

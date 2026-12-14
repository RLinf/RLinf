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

"""L4 remote, Kubernetes, cloud sandbox (E2B / Modal), and ADB device-farm sandboxes."""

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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import quote, urlparse

from rlinf.scheduler import BinaryFrameCodec, HTTPClient

from ..install.manifest import EnvManifest
from .base import (
    ArtifactRef,
    ExecResult,
    LeaseSpec,
    Sandbox,
    SandboxCapabilities,
)
from .registry import SandboxRegistry


def _make_remote_codec() -> BinaryFrameCodec:
    from ..pool.session import StepResult

    codec = BinaryFrameCodec()
    codec.register_dataclass(StepResult)
    return codec


# ---------------------------------------------------------------------------
# 1. Generic L4 Remote HTTP Sandbox (RLinf EnvServer / OpenEnv / custom)
# ---------------------------------------------------------------------------


@SandboxRegistry.register("remote")
class RemoteSandbox(Sandbox):
    """L4 remote HTTP sandbox connecting to external EnvServer/sandbox endpoints."""

    name = "remote"

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        token: str | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(env_vars=env_vars, warm_size=warm_size)
        if endpoint is not None:
            if not isinstance(endpoint, str) or not endpoint.strip():
                raise ValueError(
                    f"Expected non-empty string for endpoint, got {endpoint!r}."
                )
            endpoint = endpoint.strip().rstrip("/")
        if token is not None:
            if not isinstance(token, str) or not token.strip():
                raise ValueError(f"Expected non-empty string for token, got {token!r}.")
            token = token.strip()
        self._configured_endpoint: str | None = endpoint
        self._configured_token: str | None = token
        self.endpoint = endpoint

        self.lease_id: str | None = None
        self._client_id: str = ""
        self._client: HTTPClient | None = None

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self._configured_endpoint is not None:
            data["endpoint"] = self._configured_endpoint
        if self._configured_token is not None:
            data["token"] = self._configured_token
        return data

    @staticmethod
    def _same_origin(url_a: str | None, url_b: str | None) -> bool:
        if not url_a or not url_b:
            return False
        pa, pb = urlparse(url_a), urlparse(url_b)
        return bool(
            pa.scheme and pa.netloc and (pa.scheme, pa.netloc) == (pb.scheme, pb.netloc)
        )

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        return SandboxCapabilities(
            isolation="remote",
            supports_snapshot=False,
            supports_fork=True,
            supports_pause=False,
            supports_gpu=False,
            supports_vectorized=False,
            available=True,
        )

    def _resolve_endpoint_with_source(
        self, manifest: EnvManifest | None, lease: LeaseSpec
    ) -> tuple[str, str]:
        task_ep = (lease.task or {}).get("endpoint")
        if task_ep:
            return str(task_ep).rstrip("/"), "task"
        if self._configured_endpoint:
            return self._configured_endpoint, "sandbox"
        if manifest is not None:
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
            "RemoteSandbox requires an endpoint via RemoteSandbox(endpoint=...), "
            "task['endpoint'], manifest.image ('http(s)://...'), or RLINF_REMOTE_ENV_URL."
        )

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> RemoteSandbox:
        self._require_unstarted()
        resolved = self._resolve_lease(manifest, lease)
        endpoint, source = self._resolve_endpoint_with_source(manifest, resolved)
        host_env_url = os.environ.get("RLINF_REMOTE_ENV_URL")
        token: str | None = None
        if source == "env":
            token = os.environ.get("RLINF_REMOTE_ENV_TOKEN")
        elif source == "sandbox":
            token = self._configured_token
            if not token and self._same_origin(endpoint, host_env_url):
                token = os.environ.get("RLINF_REMOTE_ENV_TOKEN")
        elif source == "manifest":
            token = (
                manifest.env_vars.get("RLINF_REMOTE_ENV_TOKEN") if manifest else None
            )
            if not token and self._same_origin(endpoint, host_env_url):
                token = os.environ.get("RLINF_REMOTE_ENV_TOKEN")
        else:
            if self._configured_token and self._same_origin(
                endpoint, self._configured_endpoint
            ):
                token = self._configured_token
            elif self._same_origin(endpoint, host_env_url):
                token = os.environ.get("RLINF_REMOTE_ENV_TOKEN")

        headers = {"Authorization": f"Bearer {token}"} if token else None
        client = HTTPClient(endpoint, codec=_make_remote_codec(), headers=headers)
        client_id = f"remote-{resolved.lease_id}"
        try:
            resp = await client.post_json(
                "/acquire",
                {
                    "client_id": client_id,
                    "name": manifest.name if manifest is not None else None,
                    "task": resolved.task,
                },
            )
            lease_id = str(resp["lease_id"])
        except BaseException:
            await client.close()
            raise

        self.instance_id = resolved.lease_id
        self.workdir = Path("/workspace")
        self.endpoint = endpoint
        self.lease_id = lease_id
        self._client_id = client_id
        self._client = client
        self._started = True
        self._alive = True
        return self

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_alive()
        assert self._client is not None
        assert self.lease_id is not None
        merged_env = dict(self.env_vars)
        if env:
            merged_env.update(env)
        data = await self._client.post_json(
            "/exec",
            {
                "client_id": self._client_id,
                "lease_id": self.lease_id,
                "command": command if isinstance(command, str) else list(command),
                "timeout_s": timeout_s,
                "cwd": cwd,
                "env": merged_env or None,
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
        self._require_alive()
        assert self._client is not None
        assert self.lease_id is not None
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
        self._require_alive()
        assert self._client is not None
        assert self.lease_id is not None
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
        if not self._alive or self._client is None:
            return False
        try:
            data = await self._client.get_json("/health", timeout_s=5.0)
            return data.get("status", "ok") == "ok"
        except Exception:
            return False

    async def reset(self) -> None:
        self._require_alive()
        assert self._client is not None
        assert self.lease_id is not None
        await self._client.post_frame(
            "/reset",
            {"client_id": self._client_id, "lease_id": self.lease_id},
        )

    async def close(self) -> None:
        self._alive = False
        client = self._client
        lease_id = self.lease_id
        client_id = self._client_id
        self._client = None
        self.lease_id = None
        if client is not None:
            try:
                if lease_id is not None:
                    with contextlib.suppress(Exception):
                        await client.post_json(
                            "/release",
                            {"client_id": client_id, "lease_id": lease_id},
                        )
            finally:
                await client.close()


# ---------------------------------------------------------------------------
# 2. Kubernetes Agent Sandbox / Pod Provider (k8s)
# ---------------------------------------------------------------------------


@SandboxRegistry.register("k8s")
class K8sSandbox(Sandbox):
    """L4 Kubernetes Agent Sandbox / Pod provider managed via ``kubectl``."""

    name = "k8s"
    DEFAULT_IMAGE: ClassVar[str] = "python:3.11-slim"

    def __init__(
        self,
        *,
        image: str | None = None,
        namespace: str = "default",
        runtime_class: str | None = None,
        cpu: float | None = None,
        memory_mb: int | None = None,
        gpu: float | None = None,
        network: bool | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(
            cpu=cpu,
            memory_mb=memory_mb,
            gpu=gpu,
            network=network,
            env_vars=env_vars,
            warm_size=warm_size,
        )
        if image is not None:
            if not isinstance(image, str) or not image.strip():
                raise ValueError(f"Expected non-empty string for image, got {image!r}.")
            image = image.strip()
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError(
                f"Expected non-empty string for namespace, got {namespace!r}."
            )
        if runtime_class is not None:
            if not isinstance(runtime_class, str) or not runtime_class.strip():
                raise ValueError(
                    f"Expected non-empty string for runtime_class, got {runtime_class!r}."
                )
            runtime_class = runtime_class.strip()
        self.image: str | None = image
        self.namespace: str = namespace.strip()
        self.runtime_class: str | None = runtime_class

        self.pod_name: str | None = None
        self._kubectl: str = ""

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.image is not None:
            data["image"] = self.image
        if self.namespace != "default":
            data["namespace"] = self.namespace
        if self.runtime_class is not None:
            data["runtime_class"] = self.runtime_class
        return data

    @staticmethod
    def sanitize_name(raw: str) -> str:
        """Convert an arbitrary identifier into a valid DNS-1123 Kubernetes pod name."""
        cleaned = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
        cleaned = cleaned[:63].rstrip("-")
        return cleaned or "rlinf-sandbox"

    @classmethod
    def probe(cls) -> SandboxCapabilities:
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
        return SandboxCapabilities(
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
    def build_pod_manifest(
        cls,
        *,
        pod_name: str,
        namespace: str,
        manifest: EnvManifest | None,
        lease: LeaseSpec,
        image: str | None = None,
        sandbox_env: Mapping[str, str] | None = None,
        runtime_class: str | None = None,
    ) -> dict[str, Any]:
        """Build a hardened Kubernetes Pod specification for an isolated sandbox."""
        resolved_image = (
            image
            or (manifest.image if manifest is not None else None)
            or cls.DEFAULT_IMAGE
        )
        res = lease.resources
        cpu_m = f"{max(100, int(res.cpu * 1000))}m"
        mem = f"{res.memory_mb}Mi"
        limits: dict[str, str] = {"cpu": cpu_m, "memory": mem}
        if res.gpu > 0:
            limits["nvidia.com/gpu"] = str(int(max(1, round(res.gpu))))
        merged_env: dict[str, str] = {}
        if manifest is not None:
            merged_env.update(manifest.env_vars)
        if sandbox_env:
            merged_env.update(sandbox_env)
        merged_env.update(lease.env_vars)
        env_list = [{"name": k, "value": v} for k, v in merged_env.items()]
        spec: dict[str, Any] = {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "containers": [
                {
                    "name": "sandbox",
                    "image": resolved_image,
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
                    "rlinf.ai/env": manifest.name
                    if manifest is not None
                    else "sandbox",
                },
            },
            "spec": spec,
        }

    @staticmethod
    async def _delete_pod(kubectl: str, namespace: str, pod_name: str) -> None:
        proc = await asyncio.create_subprocess_exec(
            kubectl,
            "-n",
            namespace,
            "delete",
            "pod",
            pod_name,
            "--ignore-not-found=true",
            "--grace-period=0",
            "--force",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> K8sSandbox:
        self._require_unstarted()
        kubectl = shutil.which("kubectl")
        if kubectl is None:
            raise RuntimeError("`kubectl` is required for k8s sandbox.")
        resolved = self._resolve_lease(manifest, lease)
        manifest_env = manifest.env_vars if manifest is not None else {}
        namespace = (
            self.namespace
            if self.namespace != "default"
            else manifest_env.get("RLINF_K8S_NAMESPACE", self.namespace)
        )
        runtime_class = self.runtime_class or manifest_env.get(
            "RLINF_K8S_RUNTIME_CLASS"
        )
        pod_name = self.sanitize_name(f"rlinf-{resolved.lease_id}")
        pod_spec = self.build_pod_manifest(
            pod_name=pod_name,
            namespace=namespace,
            manifest=manifest,
            lease=resolved,
            image=self.image,
            sandbox_env=self.env_vars,
            runtime_class=runtime_class,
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
                await self._delete_pod(kubectl, namespace, pod_name)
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
                await self._delete_pod(kubectl, namespace, pod_name)
            raise

        self.instance_id = resolved.lease_id
        self.workdir = Path("/workspace")
        self.pod_name = pod_name
        self.namespace = namespace
        self.runtime_class = runtime_class
        self._kubectl = kubectl
        self._started = True
        self._alive = True
        return self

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
        self._require_alive()
        assert self.pod_name is not None
        cmd_str = (
            command if isinstance(command, str) else shlex.join(str(c) for c in command)
        )
        merged_env = dict(self.env_vars)
        if env:
            merged_env.update(env)
        exports = self.format_shell_env_exports(merged_env)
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
        self._require_alive()
        assert self.pod_name is not None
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
        self._require_alive()
        self.validate_rel_path(rel_path, context="/workspace")
        dst = shlex.quote(f"/workspace/{rel_path}")
        res = await self.exec(f"base64 -w0 {dst} 2>/dev/null || base64 {dst}")
        if res.exit_code != 0:
            raise FileNotFoundError(
                f"k8s get_file({rel_path!r}) failed: {res.stderr.strip()}"
            )
        return base64.b64decode(res.stdout.strip())

    async def health(self) -> bool:
        if not self._alive or self.pod_name is None or not self._kubectl:
            return False
        res = await self._run_kubectl(
            ["get", "pod", self.pod_name, "-o", "jsonpath={.status.phase}"],
            timeout_s=5.0,
        )
        return res.exit_code == 0 and res.stdout.strip() == "Running"

    async def reset(self) -> None:
        self._require_alive()
        await self.exec(
            "rm -rf /workspace/* /workspace/.[!.]* /workspace/..?* 2>/dev/null || true"
        )

    async def close(self) -> None:
        self._alive = False
        pod_name = self.pod_name
        kubectl = self._kubectl
        self.pod_name = None
        if pod_name is not None and kubectl:
            await self._delete_pod(kubectl, self.namespace, pod_name)


# ---------------------------------------------------------------------------
# 3. Cloud Sandbox Provider (E2B / Modal)
# ---------------------------------------------------------------------------


@SandboxRegistry.register("cloud")
class CloudSandbox(Sandbox):
    """L4 cloud sandbox supporting E2B, Modal, and custom HTTP/API gateways."""

    name = "cloud"

    def __init__(
        self,
        *,
        image: str | None = None,
        url: str | None = None,
        token: str | None = None,
        cpu: float | None = None,
        memory_mb: int | None = None,
        gpu: float | None = None,
        network: bool | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(
            cpu=cpu,
            memory_mb=memory_mb,
            gpu=gpu,
            network=network,
            env_vars=env_vars,
            warm_size=warm_size,
        )
        if image is not None:
            if not isinstance(image, str) or not image.strip():
                raise ValueError(f"Expected non-empty string for image, got {image!r}.")
            image = image.strip()
        if url is not None:
            if not isinstance(url, str) or not url.strip():
                raise ValueError(f"Expected non-empty string for url, got {url!r}.")
            url = url.strip().rstrip("/")
        if token is not None:
            if not isinstance(token, str) or not token.strip():
                raise ValueError(f"Expected non-empty string for token, got {token!r}.")
            token = token.strip()
        self.image: str | None = image
        self.url: str | None = url
        self._token: str | None = token

        self.provider: str | None = None
        self.sandbox_id: str | None = None
        self._client: HTTPClient | None = None

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.image is not None:
            data["image"] = self.image
        if self.url is not None:
            data["url"] = self.url
        if self._token is not None:
            data["token"] = self._token
        return data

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
    def probe(cls) -> SandboxCapabilities:
        provider, reason = cls._detect_provider()
        return SandboxCapabilities(
            isolation="remote",
            supports_snapshot=False,
            supports_fork=False,
            supports_pause=False,
            supports_gpu=True,
            supports_vectorized=False,
            available=provider is not None,
            reason=reason,
        )

    def build_create_payload(
        self, manifest: EnvManifest | None, lease: LeaseSpec, *, provider: str
    ) -> dict[str, Any]:
        """Build the provider-agnostic sandbox creation request body."""
        merged_env: dict[str, str] = {}
        if manifest is not None:
            merged_env.update(manifest.env_vars)
        merged_env.update(self.env_vars)
        merged_env.update(lease.env_vars)
        template = (
            self.image or (manifest.image if manifest is not None else None) or "base"
        )
        return {
            "provider": provider,
            "template": template,
            "env_name": manifest.name if manifest is not None else self.sandbox_name,
            "resources": lease.resources.to_dict(),
            "env_vars": merged_env,
            "network": self._resolve_network(manifest, lease),
        }

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> CloudSandbox:
        self._require_unstarted()
        resolved = self._resolve_lease(manifest, lease)
        manifest_url = (
            manifest.env_vars.get("RLINF_CLOUD_SANDBOX_URL")
            if manifest is not None
            else None
        )
        host_custom_url = os.environ.get("RLINF_CLOUD_SANDBOX_URL")
        headers: dict[str, str] | None = None
        if self.url:
            provider = "custom"
            base_url = self.url
            token = self._token
            if not token and RemoteSandbox._same_origin(base_url, host_custom_url):
                token = os.environ.get("RLINF_CLOUD_SANDBOX_TOKEN")
            if token:
                headers = {"Authorization": f"Bearer {token}"}
        elif manifest_url:
            provider = "custom"
            base_url = manifest_url.rstrip("/")
            token = (
                manifest.env_vars.get("RLINF_CLOUD_SANDBOX_TOKEN")
                if manifest is not None
                else None
            )
            if not token and RemoteSandbox._same_origin(base_url, host_custom_url):
                token = os.environ.get("RLINF_CLOUD_SANDBOX_TOKEN")
            if token:
                headers = {"Authorization": f"Bearer {token}"}
        else:
            detected, reason = self._detect_provider()
            if detected is None:
                raise RuntimeError(f"Cloud sandbox unavailable: {reason}")
            provider = detected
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

        client = HTTPClient(base_url, headers=headers)
        try:
            resp = await client.post_json(
                "/sandboxes",
                self.build_create_payload(manifest, resolved, provider=provider),
            )
            sandbox_id = str(resp["sandbox_id"])
        except BaseException:
            await client.close()
            raise

        self.instance_id = resolved.lease_id
        self.workdir = Path("/workspace")
        self.provider = provider
        self.sandbox_id = sandbox_id
        self.endpoint = f"{base_url}/sandboxes/{sandbox_id}"
        self._client = client
        self._started = True
        self._alive = True
        return self

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_alive()
        assert self._client is not None
        assert self.sandbox_id is not None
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
        self._require_alive()
        assert self._client is not None
        assert self.sandbox_id is not None
        self.validate_rel_path(rel_path, context="/workspace")
        await self._client.post_json(
            f"/sandboxes/{self.sandbox_id}/files",
            {
                "path": f"/workspace/{rel_path}",
                "content_b64": base64.b64encode(content).decode("ascii"),
            },
        )

    async def get_file(self, rel_path: str) -> bytes:
        self._require_alive()
        assert self._client is not None
        assert self.sandbox_id is not None
        self.validate_rel_path(rel_path, context="/workspace")
        encoded_path = quote(f"/workspace/{rel_path}", safe="/")
        data = await self._client.get_json(
            f"/sandboxes/{self.sandbox_id}/files?path={encoded_path}"
        )
        return base64.b64decode(str(data["content_b64"]))

    async def health(self) -> bool:
        if not self._alive or self._client is None or self.sandbox_id is None:
            return False
        try:
            data = await self._client.get_json(
                f"/sandboxes/{self.sandbox_id}/health", timeout_s=5.0
            )
            return bool(data.get("alive", True))
        except Exception:
            return False

    async def reset(self) -> None:
        self._require_alive()
        await self.exec(
            "rm -rf /workspace/* /workspace/.[!.]* /workspace/..?* 2>/dev/null || true"
        )

    async def close(self) -> None:
        self._alive = False
        client = self._client
        sandbox_id = self.sandbox_id
        self._client = None
        self.sandbox_id = None
        if client is not None:
            try:
                if sandbox_id is not None:
                    with contextlib.suppress(Exception):
                        await client.post_json(f"/sandboxes/{sandbox_id}/kill", {})
            finally:
                await client.close()


# ---------------------------------------------------------------------------
# 4. Physical / Emulator Android Device Farm Provider (adb)
# ---------------------------------------------------------------------------


@SandboxRegistry.register("adb")
class AdbSandbox(Sandbox):
    """L4 physical / emulator Android device farm with exclusive serial leasing."""

    name = "adb"
    _leased_serials: ClassVar[set[str]] = set()
    _serial_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        *,
        serial: str | None = None,
        workspace_remote: str = "/data/local/tmp/rlinf_workspace",
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(env_vars=env_vars, warm_size=warm_size)
        if serial is not None:
            if not isinstance(serial, str) or not serial.strip():
                raise ValueError(
                    f"Expected non-empty string for serial, got {serial!r}."
                )
            serial = serial.strip()
        if not isinstance(workspace_remote, str) or not workspace_remote.strip():
            raise ValueError(
                f"Expected non-empty string for workspace_remote, got {workspace_remote!r}."
            )
        self._configured_serial: str | None = serial
        self.workspace_remote: str = workspace_remote.strip()
        self.serial: str | None = serial
        self._adb: str = ""
        self._owns_serial: bool = False

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self._configured_serial is not None:
            data["serial"] = self._configured_serial
        if self.workspace_remote != "/data/local/tmp/rlinf_workspace":
            data["workspace_remote"] = self.workspace_remote
        return data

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
    def probe(cls) -> SandboxCapabilities:
        adb_bin, serials, reason = cls._discover_serials()
        return SandboxCapabilities(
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

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> AdbSandbox:
        self._require_unstarted()
        resolved = self._resolve_lease(manifest, lease)
        adb_bin, serials, reason = await asyncio.to_thread(self._discover_serials)
        if adb_bin is None or not serials:
            raise RuntimeError(f"ADB device farm unavailable: {reason}")
        requested = (resolved.task or {}).get("adb_serial") or self._configured_serial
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

        self.serial = chosen
        self._adb = adb_bin
        try:
            await self._reset_device()
        except BaseException:
            self.serial = self._configured_serial
            self._adb = ""
            with self._serial_lock:
                self._leased_serials.discard(chosen)
            raise

        self.instance_id = resolved.lease_id
        self.workdir = Path(self.workspace_remote)
        self.endpoint = f"adb://{chosen}"
        self._owns_serial = True
        self._started = True
        self._alive = True
        return self

    async def _run_adb(
        self, args: Sequence[str], *, timeout_s: float = 30.0
    ) -> ExecResult:
        assert self.serial is not None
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

    async def _reset_device(self) -> None:
        ws = shlex.quote(self.workspace_remote)
        await self._run_adb(
            [
                "shell",
                f"rm -rf {ws}/* {ws}/.[!.]* {ws}/..?* 2>/dev/null || true; input keyevent KEYCODE_HOME",
            ]
        )

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_alive()
        cmd_str = (
            command if isinstance(command, str) else shlex.join(str(c) for c in command)
        )
        if cwd:
            self.validate_rel_path(cwd, context="ADB workspace")
            target_cwd = f"{self.workspace_remote}/{cwd}"
        else:
            target_cwd = self.workspace_remote
        merged_env = dict(self.env_vars)
        if env:
            merged_env.update(env)
        exports = self.format_shell_env_exports(merged_env)
        prefix = f"{exports}; " if exports else ""
        return await self._run_adb(
            [
                "shell",
                f"mkdir -p {shlex.quote(target_cwd)} && cd {shlex.quote(target_cwd)} && {prefix}{cmd_str}",
            ],
            timeout_s=timeout_s,
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        self._require_alive()
        self.validate_rel_path(rel_path, context="ADB workspace")
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(content)
            tmp_path = Path(tf.name)
        try:
            remote_dst = f"{self.workspace_remote}/{rel_path}"
            await self._run_adb(
                ["shell", f"mkdir -p {shlex.quote(str(Path(remote_dst).parent))}"]
            )
            res = await self._run_adb(["push", str(tmp_path), remote_dst])
            if res.exit_code != 0:
                raise RuntimeError(f"adb push failed: {res.stderr.strip()}")
        finally:
            tmp_path.unlink(missing_ok=True)

    async def get_file(self, rel_path: str) -> bytes:
        self._require_alive()
        self.validate_rel_path(rel_path, context="ADB workspace")
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            remote_src = f"{self.workspace_remote}/{rel_path}"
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
        self._require_alive()
        assert self.serial is not None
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
        if not self._alive or self.serial is None or not self._adb:
            return False
        res = await self._run_adb(["get-state"], timeout_s=5.0)
        return res.exit_code == 0 and res.stdout.strip() == "device"

    async def reset(self) -> None:
        self._require_alive()
        await self._reset_device()

    async def close(self) -> None:
        self._alive = False
        serial = self.serial
        owns_serial = self._owns_serial
        self._owns_serial = False
        if owns_serial and serial is not None:
            try:
                if self._adb:
                    with contextlib.suppress(Exception):
                        await self._reset_device()
            finally:
                with self._serial_lock:
                    self._leased_serials.discard(serial)

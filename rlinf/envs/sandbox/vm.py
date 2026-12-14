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

"""L3 KVM virtual-machine sandboxes (``crosvm``, ``qemu``, ``firecracker``) and snapshots.

Each sandbox shares:
* CoW overlay disk creation (``qemu-img -b`` for qcow2 or ``cp --reflink=auto``).
* Conflict-free ``AF_VSOCK`` CID allocation (:class:`VsockCIDAllocator`).
* Golden snapshot storage (:class:`SnapshotStore`) with shared read-only memory
  pages and mandatory post-restore guest wakeup (``OP_WAKEUP`` clock sync +
  ``/dev/urandom`` entropy mixing via ``rlinf-envd``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from ..install.manifest import EnvManifest
from .base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    LeaseSpec,
    ProcessGroupMixin,
    Sandbox,
    SandboxCapabilities,
)
from .envd import EnvdClient
from .registry import SandboxRegistry


class VsockCIDAllocator:
    """Thread-safe allocator assigning unique guest ``AF_VSOCK`` CIDs."""

    _DEFAULT: ClassVar[VsockCIDAllocator | None] = None

    @classmethod
    def default(cls) -> VsockCIDAllocator:
        """Return the process-wide default CID allocator."""
        if cls._DEFAULT is None:
            cls._DEFAULT = cls()
        return cls._DEFAULT

    def __init__(self, start_cid: int = 10, max_cid: int = 65000) -> None:
        self._lock = threading.Lock()
        self._start = start_cid
        self._max = max_cid
        self._next = start_cid
        self._in_use: set[int] = set()

    def allocate(self) -> int:
        """Reserve and return an unused guest CID."""
        with self._lock:
            span = self._max - self._start + 1
            for _ in range(span):
                cid = self._next
                self._next = self._start if cid >= self._max else cid + 1
                if cid not in self._in_use:
                    self._in_use.add(cid)
                    return cid
            raise RuntimeError("Exhausted available AF_VSOCK guest CIDs.")

    def release(self, cid: int) -> None:
        """Return ``cid`` to the free pool (idempotent)."""
        with self._lock:
            self._in_use.discard(cid)


@dataclass(frozen=True)
class SnapshotRef:
    """Metadata describing a persisted VM golden snapshot."""

    snapshot_id: str
    env_name: str
    sandbox: str
    directory: Path
    mem_path: Path | None = None
    state_path: Path | None = None
    disk_path: Path | None = None
    created_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot metadata to a JSON-compatible dictionary."""
        return {
            "snapshot_id": self.snapshot_id,
            "env_name": self.env_name,
            "sandbox": self.sandbox,
            "directory": str(self.directory),
            "mem_path": str(self.mem_path) if self.mem_path else None,
            "state_path": str(self.state_path) if self.state_path else None,
            "disk_path": str(self.disk_path) if self.disk_path else None,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SnapshotRef:
        """Reconstruct a :class:`SnapshotRef` from JSON metadata."""
        return cls(
            snapshot_id=str(data["snapshot_id"]),
            env_name=str(data["env_name"]),
            sandbox=str(data["sandbox"]),
            directory=Path(data["directory"]),
            mem_path=Path(data["mem_path"]) if data.get("mem_path") else None,
            state_path=Path(data["state_path"]) if data.get("state_path") else None,
            disk_path=Path(data["disk_path"]) if data.get("disk_path") else None,
            created_at=float(data.get("created_at", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )


class SnapshotStore:
    """Manage golden VM snapshots under ``<root>/sandboxes/snapshots/``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.snapshots_dir = self.root / "sandboxes" / "snapshots"

    def snapshot_dir(self, env_name: str, snapshot_id: str) -> Path:
        """Return the directory storing ``(env_name, snapshot_id)``."""
        EnvManifest.validate_safe_name(env_name, field_name="env_name")
        EnvManifest.validate_safe_name(snapshot_id, field_name="snapshot_id")
        return self.snapshots_dir / env_name / snapshot_id

    def save(self, ref: SnapshotRef) -> SnapshotRef:
        """Atomically persist ``snapshot.json`` for ``ref``."""
        ref.directory.mkdir(parents=True, exist_ok=True)
        meta_path = ref.directory / "snapshot.json"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".snap-", suffix=".tmp", dir=ref.directory
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                fp.write(json.dumps(ref.to_dict(), indent=2, sort_keys=True) + "\n")
            os.replace(tmp_name, meta_path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return ref

    def get(self, env_name: str, snapshot_id: str) -> SnapshotRef | None:
        """Load snapshot metadata if present, else ``None``."""
        meta_path = self.snapshot_dir(env_name, snapshot_id) / "snapshot.json"
        if not meta_path.is_file():
            return None
        return SnapshotRef.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))

    def list(self, env_name: str | None = None) -> list[SnapshotRef]:
        """List all persisted snapshots, optionally filtered by ``env_name``."""
        if not self.snapshots_dir.is_dir():
            return []
        out: list[SnapshotRef] = []
        env_dirs = (
            [
                self.snapshots_dir
                / EnvManifest.validate_safe_name(env_name, field_name="env_name")
            ]
            if env_name is not None
            else sorted(p for p in self.snapshots_dir.iterdir() if p.is_dir())
        )
        for ed in env_dirs:
            if not ed.is_dir():
                continue
            for sd in sorted(p for p in ed.iterdir() if p.is_dir()):
                meta_path = sd / "snapshot.json"
                if meta_path.is_file():
                    with contextlib.suppress(Exception):
                        out.append(
                            SnapshotRef.from_dict(
                                json.loads(meta_path.read_text(encoding="utf-8"))
                            )
                        )
        return out

    def remove(self, env_name: str, snapshot_id: str) -> bool:
        """Delete a snapshot directory idempotently; returns whether it existed."""
        target = self.snapshot_dir(env_name, snapshot_id)
        if not target.exists():
            return False
        shutil.rmtree(target)
        return True


class QMPClient:
    """Async QEMU Machine Protocol (QMP) client over a Unix domain socket."""

    def __init__(self, qmp_sock: Path) -> None:
        self.qmp_sock = qmp_sock

    async def execute(
        self,
        command: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Send a single QMP command and return its response dictionary."""

        async def _io() -> dict[str, Any]:
            reader, writer = await asyncio.open_unix_connection(str(self.qmp_sock))
            try:
                await reader.readline()  # QMP greeting
                writer.write(b'{"execute":"qmp_capabilities"}\n')
                await writer.drain()
                await reader.readline()
                cmd: dict[str, Any] = {"execute": command}
                if arguments:
                    cmd["arguments"] = arguments
                writer.write((json.dumps(cmd) + "\n").encode("utf-8"))
                await writer.drain()
                while True:
                    raw = await reader.readline()
                    if not raw:
                        raise EOFError("QEMU QMP closed before returning response.")
                    msg = json.loads(raw.decode("utf-8"))
                    if "return" in msg or "error" in msg:
                        if "error" in msg:
                            raise RuntimeError(
                                f"QEMU QMP {command!r} error: {msg['error']}"
                            )
                        return msg
            finally:
                writer.close()
                await writer.wait_closed()

        return await asyncio.wait_for(_io(), timeout=timeout_s)


class UDSHttpClient:
    """Minimal HTTP/1.1 JSON client over a Unix domain socket (Firecracker API)."""

    MAX_BODY_BYTES: ClassVar[int] = 16 * 1024 * 1024

    def __init__(self, uds_path: Path) -> None:
        self.uds_path = uds_path

    async def request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        timeout_s: float = 10.0,
    ) -> tuple[int, str]:
        """Send a JSON HTTP/1.1 request over :attr:`uds_path`."""

        async def _io() -> tuple[int, str]:
            reader, writer = await asyncio.open_unix_connection(str(self.uds_path))
            try:
                payload = json.dumps(body).encode("utf-8") if body is not None else b""
                headers = [
                    f"{method} {path} HTTP/1.1",
                    "Host: localhost",
                    "Accept: application/json",
                    "Connection: close",
                ]
                if body is not None:
                    headers.append("Content-Type: application/json")
                    headers.append(f"Content-Length: {len(payload)}")
                req = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + payload
                writer.write(req)
                await writer.drain()

                head = await reader.readuntil(b"\r\n\r\n")
                header_lines = head.decode("ascii", errors="replace").split("\r\n")
                status_parts = header_lines[0].split()
                status = (
                    int(status_parts[1])
                    if len(status_parts) >= 2 and status_parts[1].isdigit()
                    else 500
                )
                content_length: int | None = None
                for line in header_lines[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        if k.strip().lower() == "content-length":
                            val = v.strip()
                            if val.isdigit():
                                content_length = int(val)
                if status in (204, 304) or content_length == 0:
                    resp_body = b""
                elif content_length is not None:
                    if content_length > self.MAX_BODY_BYTES:
                        raise ValueError(
                            f"UDS HTTP response body {content_length} exceeds limit {self.MAX_BODY_BYTES}."
                        )
                    resp_body = await reader.readexactly(content_length)
                else:
                    resp_body = await reader.read(self.MAX_BODY_BYTES)
            finally:
                writer.close()
                await writer.wait_closed()
            return status, resp_body.decode("utf-8", errors="replace")

        return await asyncio.wait_for(_io(), timeout=timeout_s)


class VMSandboxBase(Sandbox, CoWWorkspaceMixin, ProcessGroupMixin):
    """Shared base for L3 KVM virtual-machine sandboxes controlled via ``rlinf-envd``."""

    DEFAULT_ENVD_VSOCK_PORT: ClassVar[int] = 52026

    def __init__(
        self,
        *,
        image: str | None = None,
        kernel: str | None = None,
        cpu: float | None = None,
        memory_mb: int | None = None,
        disk_mb: int | None = None,
        network: bool | None = None,
        env_vars: Mapping[str, str] | None = None,
        warm_size: int | None = None,
    ) -> None:
        super().__init__(
            cpu=cpu,
            memory_mb=memory_mb,
            disk_mb=disk_mb,
            network=network,
            env_vars=env_vars,
            warm_size=warm_size,
        )
        if image is not None:
            if not isinstance(image, str) or not image.strip():
                raise ValueError(f"Expected non-empty string for image, got {image!r}.")
            image = image.strip()
        if kernel is not None:
            if not isinstance(kernel, str) or not kernel.strip():
                raise ValueError(
                    f"Expected non-empty string for kernel, got {kernel!r}."
                )
            kernel = kernel.strip()
        self.image: str | None = image
        self.kernel: str | None = kernel

        self.process: asyncio.subprocess.Process | None = None
        self.control_sock: Path | None = None
        self.envd: EnvdClient | None = None
        self.cid: int | None = None
        self.overlay_disk: Path | None = None
        self._owns_workdir: bool = False
        self._vmm_binary: str | None = None
        self._paused: bool = False

    def to_config(self) -> dict[str, Any]:
        data = super().to_config()
        if self.image is not None:
            data["image"] = self.image
        if self.kernel is not None:
            data["kernel"] = self.kernel
        return data

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        return ArtifactRef(
            path=env_dir / "sandboxes" / "snapshots" / manifest.name,
            image=self.image or manifest.image,
        )

    @staticmethod
    def create_cow_disk(base_disk: Path, dst_disk: Path) -> Path:
        """Create a CoW overlay disk backed by ``base_disk``.

        Uses ``qemu-img create -f qcow2 -b`` for ``.qcow2`` images when available,
        falling back to ``cp --reflink=auto`` (and finally regular copy) for raw/ext4
        images.
        """
        src = Path(base_disk).resolve()
        dst = Path(dst_disk)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() == ".qcow2":
            qemu_img = shutil.which("qemu-img")
            if qemu_img is not None:
                proc = subprocess.run(
                    [
                        qemu_img,
                        "create",
                        "-f",
                        "qcow2",
                        "-b",
                        str(src),
                        "-F",
                        "qcow2",
                        str(dst),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode == 0:
                    return dst
        cp_bin = shutil.which("cp")
        if cp_bin is not None:
            proc = subprocess.run(
                [cp_bin, "--reflink=auto", str(src), str(dst)],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0:
                return dst
        shutil.copy2(src, dst)
        return dst

    @staticmethod
    def has_kvm_rw() -> tuple[bool, str | None]:
        """Check whether ``/dev/kvm`` exists and is readable/writable."""
        kvm = Path("/dev/kvm")
        if not kvm.exists():
            return False, "/dev/kvm not found (hardware virtualization unavailable)"
        if not os.access(kvm, os.R_OK | os.W_OK):
            return False, "/dev/kvm exists but lacks read/write permission"
        return True, None

    @staticmethod
    def find_vmm_binary(name: str, env_dir: Path | None = None) -> str | None:
        """Locate a VMM executable under ``<env_dir>/sandboxes/bin`` or ``PATH``."""
        if env_dir is not None:
            local = env_dir / "sandboxes" / "bin" / name
            if local.is_file() and os.access(local, os.X_OK):
                return str(local)
        return shutil.which(name)

    def resolve_vm_images(
        self, manifest: EnvManifest | None, lease: LeaseSpec
    ) -> tuple[Path | None, Path | None]:
        """Resolve ``(kernel_path, disk_path)`` from lease, blueprint, and manifest."""
        task = lease.task or {}
        manifest_env = manifest.env_vars if manifest is not None else {}
        kernel_raw = (
            task.get("kernel")
            or self.kernel
            or self.env_vars.get("RLINF_VM_KERNEL")
            or manifest_env.get("RLINF_VM_KERNEL")
        )
        disk_raw = (
            task.get("disk")
            or self.image
            or (manifest.image if manifest is not None else None)
            or self.env_vars.get("RLINF_VM_DISK")
            or manifest_env.get("RLINF_VM_DISK")
        )
        kernel = Path(str(kernel_raw)) if kernel_raw else None
        disk = Path(str(disk_raw)) if disk_raw else None
        return kernel, disk

    def _attach_running_vm(
        self,
        *,
        instance_id: str,
        workdir: Path,
        process: asyncio.subprocess.Process | None,
        control_sock: Path,
        envd_client: EnvdClient,
        cid: int,
        overlay_disk: Path | None = None,
        owns_workdir: bool = True,
        vmm_binary: str | None = None,
    ) -> None:
        self.instance_id = instance_id
        self.workdir = workdir
        self.process = process
        self.control_sock = control_sock
        self.envd = envd_client
        self.cid = cid
        self.overlay_disk = overlay_disk
        self._owns_workdir = owns_workdir
        self._vmm_binary = vmm_binary
        self._paused = False
        self._started = True
        self._alive = True

    async def exec(
        self,
        command: str | Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        self._require_alive()
        assert self.envd is not None
        cmd_str = (
            command if isinstance(command, str) else shlex.join(str(c) for c in command)
        )
        merged_env = dict(self.env_vars)
        if env:
            merged_env.update(env)
        if merged_env:
            cmd_str = f"{self.format_shell_env_exports(merged_env)}; {cmd_str}"
        return await self.envd.exec(cmd_str, timeout_s=timeout_s, cwd=cwd or "")

    async def put_file(self, rel_path: str, content: bytes) -> None:
        self._require_alive()
        assert self.envd is not None
        await self.envd.put_file(rel_path, content)

    async def get_file(self, rel_path: str) -> bytes:
        self._require_alive()
        assert self.envd is not None
        return await self.envd.get_file(rel_path)

    async def health(self) -> bool:
        if not self._alive or self.envd is None:
            return False
        if self.process is not None and self.process.returncode is not None:
            return False
        return await self.envd.health()

    async def reset(self) -> None:
        self._require_alive()
        assert self.envd is not None
        await self.envd.reset()

    async def wakeup(self) -> dict[str, Any]:
        """Run the mandatory post-snapshot clock-sync and RNG-reseed hook."""
        self._require_alive()
        assert self.envd is not None
        return await self.envd.wakeup()

    @abstractmethod
    async def _pause_vm(self) -> None:
        """Pause the hypervisor via its control socket."""

    @abstractmethod
    async def _resume_vm(self) -> None:
        """Resume the hypervisor via its control socket."""

    @abstractmethod
    async def _capture_vm_snapshot(
        self, snap_dir: Path
    ) -> tuple[Path | None, Path | None]:
        """Persist hypervisor state into ``snap_dir`` and return ``(mem_path, state_path)``."""

    @abstractmethod
    async def _shutdown_vm(
        self,
        proc: asyncio.subprocess.Process | None,
        control_sock: Path | None,
        envd: EnvdClient | None,
    ) -> None:
        """Gracefully shut down or terminate the hypervisor process."""

    async def pause(self) -> None:
        self._require_alive()
        if self._paused:
            return
        await self._pause_vm()
        self._paused = True

    async def resume(self) -> None:
        self._require_alive()
        if not self._paused:
            return
        await self._resume_vm()
        self._paused = False

    async def snapshot(
        self,
        store: SnapshotStore,
        *,
        env_name: str,
        snapshot_id: str,
    ) -> SnapshotRef:
        """Capture a golden VM memory + state snapshot into ``store``."""
        self._require_alive()
        snap_dir = store.snapshot_dir(env_name, snapshot_id)
        snap_dir.mkdir(parents=True, exist_ok=True)
        disk_snap: Path | None = None

        was_paused = self._paused
        if not was_paused:
            await self.pause()
        try:
            mem_path, state_path = await self._capture_vm_snapshot(snap_dir)
            if self.overlay_disk is not None and self.overlay_disk.is_file():
                disk_snap = snap_dir / f"disk{self.overlay_disk.suffix or '.img'}"
                await asyncio.to_thread(
                    self.create_cow_disk, self.overlay_disk, disk_snap
                )
        finally:
            if not was_paused:
                await self.resume()

        return store.save(
            SnapshotRef(
                snapshot_id=snapshot_id,
                env_name=env_name,
                sandbox=self.sandbox_name,
                directory=snap_dir,
                mem_path=mem_path,
                state_path=state_path,
                disk_path=disk_snap,
                created_at=time.time(),
            )
        )

    async def close(self) -> None:
        self._alive = False
        self._paused = False
        proc = self.process
        control_sock = self.control_sock
        envd = self.envd
        cid = self.cid
        owns_workdir = self._owns_workdir
        self.process = None
        self.control_sock = None
        self.envd = None
        self.cid = None
        self._owns_workdir = False
        try:
            await self._shutdown_vm(proc, control_sock, envd)
        finally:
            if cid is not None:
                VsockCIDAllocator.default().release(cid)
            if owns_workdir and self.workdir is not None:
                self.remove_workspace(self.workdir)


@SandboxRegistry.register("crosvm")
class CrosvmSandbox(VMSandboxBase):
    """L3 KVM microVM sandbox backed by ``crosvm`` with snapshot/restore support."""

    name = "crosvm"

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        kvm_ok, kvm_reason = cls.has_kvm_rw()
        bin_path = cls.find_vmm_binary("crosvm")
        available = kvm_ok and bin_path is not None
        reason = None
        if not kvm_ok:
            reason = kvm_reason
        elif bin_path is None:
            reason = "`crosvm` binary not found in PATH or <dir>/sandboxes/bin"
        return SandboxCapabilities(
            isolation="vm",
            supports_snapshot=True,
            supports_fork=True,
            supports_pause=True,
            supports_gpu=False,
            supports_vectorized=False,
            available=available,
            reason=reason,
        )

    @staticmethod
    def build_launch_command(
        *,
        crosvm_bin: str,
        control_sock: Path,
        cid: int,
        cpus: int,
        memory_mb: int,
        disk_path: Path,
        kernel_path: Path | None = None,
        restore_snapshot: Path | None = None,
        network: bool = False,
        extra_params: str = "console=ttyS0 root=/dev/vda rw",
    ) -> list[str]:
        """Build a deterministic ``crosvm run`` command line."""
        argv = [
            crosvm_bin,
            "run",
            "--disable-sandbox",
            "--cpus",
            str(max(1, cpus)),
            "--mem",
            str(max(256, memory_mb)),
            "--cid",
            str(cid),
            "--socket",
            str(control_sock),
            "--rwdisk",
            str(disk_path),
        ]
        del network
        if restore_snapshot is not None:
            argv.extend(["--restore", str(restore_snapshot)])
        if kernel_path is not None:
            argv.extend(["--params", extra_params, str(kernel_path)])
        return argv

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> CrosvmSandbox:
        self._require_unstarted()
        kvm_ok, kvm_reason = self.has_kvm_rw()
        if not kvm_ok:
            raise RuntimeError(f"crosvm unavailable: {kvm_reason}")
        resolved = self._resolve_lease(manifest, lease)
        crosvm_bin = self.find_vmm_binary("crosvm", resolved.env_dir)
        if crosvm_bin is None:
            raise RuntimeError("crosvm binary not found.")

        kernel, base_disk = self.resolve_vm_images(manifest, resolved)
        if base_disk is None or not base_disk.is_file():
            raise FileNotFoundError(
                f"crosvm requires a VM disk image (sandbox image, manifest.image, or task['disk']); got {base_disk}."
            )
        workdir = self.create_workspace(
            lease_id=resolved.lease_id,
            base_workdir=resolved.base_workdir,
            scratch_root=resolved.scratch_root,
            explicit_workdir=resolved.workdir,
        )
        cid: int | None = None
        proc: asyncio.subprocess.Process | None = None
        try:
            cid = VsockCIDAllocator.default().allocate()
            control_sock = workdir / "crosvm.sock"
            overlay_disk = await asyncio.to_thread(
                self.create_cow_disk,
                base_disk,
                workdir / f"overlay{base_disk.suffix or '.img'}",
            )
            snap_raw = (resolved.task or {}).get("snapshot_path")
            restore_snap = Path(str(snap_raw)) if snap_raw else None
            argv = self.build_launch_command(
                crosvm_bin=crosvm_bin,
                control_sock=control_sock,
                cid=cid,
                cpus=int(max(1, round(resolved.resources.cpu))),
                memory_mb=resolved.resources.memory_mb,
                disk_path=overlay_disk,
                kernel_path=kernel,
                restore_snapshot=restore_snap,
                network=self._resolve_network(manifest, resolved),
            )
            with open(workdir / "vmm.log", "ab") as log_fp:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=log_fp,
                    stderr=log_fp,
                )
            envd = EnvdClient(vsock_cid=cid, vsock_port=self.DEFAULT_ENVD_VSOCK_PORT)
            ready = await envd.wait_ready(timeout_s=30.0)
            if not ready:
                raise RuntimeError(
                    f"rlinf-envd over vsock CID={cid} did not become ready."
                )
            if restore_snap is not None:
                await envd.wakeup()
        except BaseException:
            await self.terminate_process(proc)
            if cid is not None:
                VsockCIDAllocator.default().release(cid)
            if resolved.workdir is None:
                self.remove_workspace(workdir)
            raise

        self._attach_running_vm(
            instance_id=resolved.lease_id,
            workdir=workdir,
            process=proc,
            control_sock=control_sock,
            envd_client=envd,
            cid=cid,
            overlay_disk=overlay_disk,
            owns_workdir=resolved.workdir is None,
            vmm_binary=crosvm_bin,
        )
        return self

    async def _pause_vm(self) -> None:
        if not self._vmm_binary or self.control_sock is None:
            return
        proc = await asyncio.create_subprocess_exec(
            self._vmm_binary,
            "suspend",
            str(self.control_sock),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, err = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"crosvm suspend failed: {err.decode('utf-8', errors='replace').strip()}"
            )

    async def _resume_vm(self) -> None:
        if not self._vmm_binary or self.control_sock is None:
            return
        proc = await asyncio.create_subprocess_exec(
            self._vmm_binary,
            "resume",
            str(self.control_sock),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, err = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"crosvm resume failed: {err.decode('utf-8', errors='replace').strip()}"
            )

    async def _capture_vm_snapshot(
        self, snap_dir: Path
    ) -> tuple[Path | None, Path | None]:
        if not self._vmm_binary or self.control_sock is None:
            raise RuntimeError(
                "crosvm binary and control socket are required for snapshot."
            )
        state_path = snap_dir / "crosvm.snap"
        proc = await asyncio.create_subprocess_exec(
            self._vmm_binary,
            "snapshot",
            "take",
            str(state_path),
            str(self.control_sock),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, err = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"crosvm snapshot failed: {err.decode('utf-8', errors='replace').strip()}"
            )
        return None, state_path

    async def _shutdown_vm(
        self,
        proc: asyncio.subprocess.Process | None,
        control_sock: Path | None,
        envd: EnvdClient | None,
    ) -> None:
        del control_sock
        if envd is not None:
            with contextlib.suppress(Exception):
                await envd.shutdown()
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                await self.terminate_process(proc)


@SandboxRegistry.register("qemu")
class QemuSandbox(VMSandboxBase):
    """L3 VM sandbox backed by QEMU with QMP control, qcow2 overlays, and vsock."""

    name = "qemu"

    @staticmethod
    def _qemu_binary_name() -> str:
        arch = platform.machine().lower()
        if arch in ("aarch64", "arm64"):
            return "qemu-system-aarch64"
        return "qemu-system-x86_64"

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        bin_name = cls._qemu_binary_name()
        bin_path = shutil.which(bin_name)
        kvm_ok, kvm_reason = cls.has_kvm_rw()
        available = bin_path is not None and kvm_ok
        reason = None
        if bin_path is None:
            reason = f"`{bin_name}` not found in PATH"
        elif not kvm_ok:
            reason = kvm_reason
        return SandboxCapabilities(
            isolation="vm",
            supports_snapshot=True,
            supports_fork=True,
            supports_pause=True,
            supports_gpu=False,
            supports_vectorized=False,
            available=available,
            reason=reason,
        )

    @staticmethod
    def build_launch_command(
        *,
        qemu_bin: str,
        qmp_sock: Path,
        cid: int,
        cpus: int,
        memory_mb: int,
        disk_path: Path,
        enable_kvm: bool = True,
        network: bool = False,
        incoming_state: Path | None = None,
    ) -> list[str]:
        """Build a deterministic ``qemu-system-*`` command line."""
        fmt = "qcow2" if disk_path.suffix.lower() == ".qcow2" else "raw"
        argv = [
            qemu_bin,
            "-display",
            "none",
            "-nographic",
            "-smp",
            str(max(1, cpus)),
            "-m",
            str(max(256, memory_mb)),
            "-qmp",
            f"unix:{qmp_sock},server,nowait",
            "-drive",
            f"file={disk_path},format={fmt},if=virtio",
            "-device",
            f"vhost-vsock-pci,guest-cid={cid}",
            "-device",
            "virtio-rng-pci",
        ]
        if enable_kvm:
            argv.extend(["-enable-kvm", "-cpu", "host"])
        if not network:
            argv.extend(["-nic", "none"])
        if incoming_state is not None:
            argv.extend(["-incoming", f"exec:cat {shlex.quote(str(incoming_state))}"])
        return argv

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> QemuSandbox:
        self._require_unstarted()
        qemu_bin = shutil.which(self._qemu_binary_name())
        if qemu_bin is None:
            raise RuntimeError(f"`{self._qemu_binary_name()}` not found in PATH.")
        resolved = self._resolve_lease(manifest, lease)
        kvm_ok, kvm_reason = self.has_kvm_rw()
        if resolved.resources.kvm and not kvm_ok:
            raise RuntimeError(f"QEMU requires KVM: {kvm_reason}")
        _, base_disk = self.resolve_vm_images(manifest, resolved)
        if base_disk is None or not base_disk.is_file():
            raise FileNotFoundError(
                f"QEMU requires a VM disk image (sandbox image, manifest.image, or task['disk']); got {base_disk}."
            )
        workdir = self.create_workspace(
            lease_id=resolved.lease_id,
            base_workdir=resolved.base_workdir,
            scratch_root=resolved.scratch_root,
            explicit_workdir=resolved.workdir,
        )
        cid: int | None = None
        proc: asyncio.subprocess.Process | None = None
        try:
            cid = VsockCIDAllocator.default().allocate()
            qmp_sock = workdir / "qmp.sock"
            overlay_disk = await asyncio.to_thread(
                self.create_cow_disk,
                base_disk,
                workdir / f"overlay{base_disk.suffix or '.qcow2'}",
            )
            snap_raw = (resolved.task or {}).get("snapshot_path")
            incoming_state = Path(str(snap_raw)) if snap_raw else None
            argv = self.build_launch_command(
                qemu_bin=qemu_bin,
                qmp_sock=qmp_sock,
                cid=cid,
                cpus=int(max(1, round(resolved.resources.cpu))),
                memory_mb=resolved.resources.memory_mb,
                disk_path=overlay_disk,
                enable_kvm=kvm_ok,
                network=self._resolve_network(manifest, resolved),
                incoming_state=incoming_state,
            )
            with open(workdir / "vmm.log", "ab") as log_fp:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=log_fp,
                    stderr=log_fp,
                )
            envd = EnvdClient(vsock_cid=cid, vsock_port=self.DEFAULT_ENVD_VSOCK_PORT)
            ready = await envd.wait_ready(timeout_s=45.0)
            if not ready:
                raise RuntimeError(
                    f"rlinf-envd over QEMU vsock CID={cid} did not become ready."
                )
            if incoming_state is not None:
                await envd.wakeup()
        except BaseException:
            await self.terminate_process(proc)
            if cid is not None:
                VsockCIDAllocator.default().release(cid)
            if resolved.workdir is None:
                self.remove_workspace(workdir)
            raise

        self._attach_running_vm(
            instance_id=resolved.lease_id,
            workdir=workdir,
            process=proc,
            control_sock=qmp_sock,
            envd_client=envd,
            cid=cid,
            overlay_disk=overlay_disk,
            owns_workdir=resolved.workdir is None,
            vmm_binary=qemu_bin,
        )
        return self

    async def _pause_vm(self) -> None:
        assert self.control_sock is not None
        await QMPClient(self.control_sock).execute("stop")

    async def _resume_vm(self) -> None:
        assert self.control_sock is not None
        await QMPClient(self.control_sock).execute("cont")

    async def _capture_vm_snapshot(
        self, snap_dir: Path
    ) -> tuple[Path | None, Path | None]:
        assert self.control_sock is not None
        state_path = snap_dir / "vmstate.bin"
        qmp = QMPClient(self.control_sock)
        await qmp.execute(
            "migrate",
            {"uri": f"exec:cat > {shlex.quote(str(state_path))}"},
        )
        # QMP migrate is asynchronous; wait until migration completes before
        # cloning overlay_disk or resuming the guest.
        deadline = asyncio.get_running_loop().time() + 120.0
        while True:
            status_msg = await qmp.execute("query-migrate")
            mig_status = (status_msg.get("return") or {}).get("status", "")
            if mig_status == "completed":
                break
            if mig_status in ("failed", "cancelled"):
                raise RuntimeError(
                    f"QEMU QMP migrate ended with status {mig_status!r}: {status_msg}"
                )
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(
                    "Timed out waiting for QEMU QMP migrate to complete."
                )
            await asyncio.sleep(0.05)
        return None, state_path

    async def _shutdown_vm(
        self,
        proc: asyncio.subprocess.Process | None,
        control_sock: Path | None,
        envd: EnvdClient | None,
    ) -> None:
        del envd
        if control_sock is not None:
            with contextlib.suppress(Exception):
                await QMPClient(control_sock).execute("quit", timeout_s=2.0)
        await self.terminate_process(proc)


@SandboxRegistry.register("firecracker")
class FirecrackerSandbox(VMSandboxBase):
    """L3 KVM microVM sandbox backed by Firecracker REST-over-UDS API & snapshots."""

    name = "firecracker"

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        kvm_ok, kvm_reason = cls.has_kvm_rw()
        bin_path = cls.find_vmm_binary("firecracker")
        available = kvm_ok and bin_path is not None
        reason = None
        if not kvm_ok:
            reason = kvm_reason
        elif bin_path is None:
            reason = "`firecracker` binary not found in PATH or <dir>/sandboxes/bin"
        return SandboxCapabilities(
            isolation="vm",
            supports_snapshot=True,
            supports_fork=True,
            supports_pause=True,
            supports_gpu=False,
            supports_vectorized=False,
            available=available,
            reason=reason,
        )

    @staticmethod
    def build_boot_requests(
        *,
        cpus: int,
        memory_mb: int,
        kernel_path: Path,
        disk_path: Path,
        vsock_uds: Path,
        cid: int,
        boot_args: str = "console=ttyS0 reboot=k panic=1 pci=off",
    ) -> list[tuple[str, str, dict[str, Any]]]:
        """Build the ordered Firecracker API requests for a cold microVM boot."""
        return [
            (
                "PUT",
                "/machine-config",
                {
                    "vcpu_count": max(1, cpus),
                    "mem_size_mib": max(128, memory_mb),
                    "track_dirty_pages": True,
                },
            ),
            (
                "PUT",
                "/boot-source",
                {
                    "kernel_image_path": str(kernel_path),
                    "boot_args": boot_args,
                },
            ),
            (
                "PUT",
                "/drives/rootfs",
                {
                    "drive_id": "rootfs",
                    "path_on_host": str(disk_path),
                    "is_root_device": True,
                    "is_read_only": False,
                },
            ),
            (
                "PUT",
                "/vsock",
                {
                    "guest_cid": cid,
                    "uds_path": str(vsock_uds),
                },
            ),
            ("PUT", "/actions", {"action_type": "InstanceStart"}),
        ]

    @staticmethod
    def build_restore_requests(
        *,
        state_path: Path,
        mem_path: Path,
        overlay_disk: Path | None = None,
        resume_vm: bool = True,
    ) -> list[tuple[str, str, dict[str, Any]]]:
        """Build Firecracker API requests to restore shared-memory golden snapshots.

        When ``overlay_disk`` is given, loads paused, repoints ``rootfs`` to the
        fresh per-instance CoW overlay disk so concurrent clones never share
        writable storage, then resumes the VM.
        """
        load_resume = resume_vm and overlay_disk is None
        reqs: list[tuple[str, str, dict[str, Any]]] = [
            (
                "PUT",
                "/snapshot/load",
                {
                    "snapshot_path": str(state_path),
                    "mem_backend": {
                        "backend_path": str(mem_path),
                        "backend_type": "File",
                    },
                    "enable_diff_snapshots": True,
                    "resume_vm": load_resume,
                },
            )
        ]
        if overlay_disk is not None:
            reqs.append(
                (
                    "PATCH",
                    "/drives/rootfs",
                    {"drive_id": "rootfs", "path_on_host": str(overlay_disk)},
                )
            )
            if resume_vm:
                reqs.append(("PATCH", "/vm", {"state": "Resumed"}))
        return reqs

    async def start(
        self,
        manifest: EnvManifest | None = None,
        lease: LeaseSpec | None = None,
    ) -> FirecrackerSandbox:
        self._require_unstarted()
        kvm_ok, kvm_reason = self.has_kvm_rw()
        if not kvm_ok:
            raise RuntimeError(f"firecracker unavailable: {kvm_reason}")
        resolved = self._resolve_lease(manifest, lease)
        fc_bin = self.find_vmm_binary("firecracker", resolved.env_dir)
        if fc_bin is None:
            raise RuntimeError("firecracker binary not found.")

        kernel, base_disk = self.resolve_vm_images(manifest, resolved)
        workdir = self.create_workspace(
            lease_id=resolved.lease_id,
            base_workdir=resolved.base_workdir,
            scratch_root=resolved.scratch_root,
            explicit_workdir=resolved.workdir,
        )
        cid: int | None = None
        proc: asyncio.subprocess.Process | None = None
        overlay_disk: Path | None = None
        try:
            cid = VsockCIDAllocator.default().allocate()
            api_sock = workdir / "fc.api.sock"
            vsock_uds = workdir / "fc.vsock.sock"
            with open(workdir / "vmm.log", "ab") as log_fp:
                proc = await asyncio.create_subprocess_exec(
                    fc_bin,
                    "--api-sock",
                    str(api_sock),
                    stdout=log_fp,
                    stderr=log_fp,
                )
            deadline = asyncio.get_running_loop().time() + 5.0
            while not api_sock.exists():
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError(
                        f"Firecracker API socket {api_sock} did not appear."
                    )
                await asyncio.sleep(0.01)

            task = resolved.task or {}
            snap_state = task.get("snapshot_path")
            snap_mem = task.get("mem_path")
            if snap_state and snap_mem:
                if base_disk is not None and base_disk.is_file():
                    overlay_disk = await asyncio.to_thread(
                        self.create_cow_disk,
                        base_disk,
                        workdir / f"rootfs{base_disk.suffix or '.ext4'}",
                    )
                reqs = self.build_restore_requests(
                    state_path=Path(str(snap_state)),
                    mem_path=Path(str(snap_mem)),
                    overlay_disk=overlay_disk,
                    resume_vm=True,
                )
                if task.get("vsock_uds"):
                    vsock_uds = Path(str(task["vsock_uds"]))
            else:
                if kernel is None or base_disk is None:
                    raise FileNotFoundError(
                        "Firecracker cold boot requires both kernel and rootfs disk."
                    )
                overlay_disk = await asyncio.to_thread(
                    self.create_cow_disk,
                    base_disk,
                    workdir / f"rootfs{base_disk.suffix or '.ext4'}",
                )
                reqs = self.build_boot_requests(
                    cpus=int(max(1, round(resolved.resources.cpu))),
                    memory_mb=resolved.resources.memory_mb,
                    kernel_path=kernel,
                    disk_path=overlay_disk,
                    vsock_uds=vsock_uds,
                    cid=cid,
                )
            api_client = UDSHttpClient(api_sock)
            for method, path, body in reqs:
                status, resp = await api_client.request_json(method, path, body)
                if status >= 400:
                    raise RuntimeError(
                        f"Firecracker {method} {path} failed ({status}): {resp}"
                    )

            envd = EnvdClient(
                uds_path=vsock_uds, vsock_port=self.DEFAULT_ENVD_VSOCK_PORT
            )
            ready = await envd.wait_ready(timeout_s=20.0)
            if not ready:
                raise RuntimeError(
                    f"rlinf-envd over Firecracker vsock {vsock_uds} did not become ready."
                )
            if snap_state and snap_mem:
                await envd.wakeup()
        except BaseException:
            await self.terminate_process(proc)
            if cid is not None:
                VsockCIDAllocator.default().release(cid)
            if resolved.workdir is None:
                self.remove_workspace(workdir)
            raise

        self._attach_running_vm(
            instance_id=resolved.lease_id,
            workdir=workdir,
            process=proc,
            control_sock=api_sock,
            envd_client=envd,
            cid=cid,
            overlay_disk=overlay_disk,
            owns_workdir=resolved.workdir is None,
            vmm_binary=fc_bin,
        )
        return self

    async def _pause_vm(self) -> None:
        assert self.control_sock is not None
        status, body = await UDSHttpClient(self.control_sock).request_json(
            "PATCH", "/vm", {"state": "Paused"}
        )
        if status >= 400:
            raise RuntimeError(f"Firecracker pause failed ({status}): {body}")

    async def _resume_vm(self) -> None:
        assert self.control_sock is not None
        status, body = await UDSHttpClient(self.control_sock).request_json(
            "PATCH", "/vm", {"state": "Resumed"}
        )
        if status >= 400:
            raise RuntimeError(f"Firecracker resume failed ({status}): {body}")

    async def _capture_vm_snapshot(
        self, snap_dir: Path
    ) -> tuple[Path | None, Path | None]:
        assert self.control_sock is not None
        mem_path = snap_dir / "mem.bin"
        state_path = snap_dir / "vmstate.bin"
        status, body = await UDSHttpClient(self.control_sock).request_json(
            "PUT",
            "/snapshot/create",
            {
                "snapshot_type": "Full",
                "snapshot_path": str(state_path),
                "mem_file_path": str(mem_path),
            },
        )
        if status >= 400:
            raise RuntimeError(f"Firecracker snapshot failed ({status}): {body}")
        return mem_path, state_path

    async def _shutdown_vm(
        self,
        proc: asyncio.subprocess.Process | None,
        control_sock: Path | None,
        envd: EnvdClient | None,
    ) -> None:
        del control_sock
        if envd is not None:
            with contextlib.suppress(Exception):
                await envd.shutdown()
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                await self.terminate_process(proc)

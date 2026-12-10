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

"""L3 KVM virtual-machine runtimes (``crosvm``, ``qemu``, ``firecracker``) and snapshots.

Each driver shares:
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
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from ..manifest import EnvManifest
from ..tuning import LaunchPlan
from .base import (
    ArtifactRef,
    CoWWorkspaceMixin,
    ExecResult,
    LeaseSpec,
    ProcessGroupMixin,
    RuntimeCapabilities,
    RuntimeDriver,
    RuntimeInstance,
)
from .envd_client import EnvdClient
from .envd_inject import EnvdRuntimeInjector
from .registry import RuntimeRegistry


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
    runtime: str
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
            "runtime": self.runtime,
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
            runtime=str(data["runtime"]),
            directory=Path(data["directory"]),
            mem_path=Path(data["mem_path"]) if data.get("mem_path") else None,
            state_path=Path(data["state_path"]) if data.get("state_path") else None,
            disk_path=Path(data["disk_path"]) if data.get("disk_path") else None,
            created_at=float(data.get("created_at", 0.0)),
            metadata=dict(data.get("metadata") or {}),
        )


class SnapshotStore:
    """Manage golden VM snapshots under ``<root>/runtimes/snapshots/``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.snapshots_dir = self.root / "runtimes" / "snapshots"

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


class VMRuntimeBase(RuntimeDriver, CoWWorkspaceMixin):
    """Shared base for L3 KVM virtual-machine runtime drivers."""

    DEFAULT_ENVD_VSOCK_PORT: ClassVar[int] = 52026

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
        """Locate a VMM executable under ``<env_dir>/runtimes/bin`` or ``PATH``."""
        if env_dir is not None:
            local = env_dir / "runtimes" / "bin" / name
            if local.is_file() and os.access(local, os.X_OK):
                return str(local)
        return shutil.which(name)

    @staticmethod
    def resolve_vm_images(
        manifest: EnvManifest, lease: LeaseSpec
    ) -> tuple[Path | None, Path | None]:
        """Resolve ``(kernel_path, disk_path)`` from manifest/lease metadata."""
        task = lease.task or {}
        kernel_raw = task.get("kernel") or manifest.env_vars.get("RLINF_VM_KERNEL")
        disk_raw = (
            task.get("disk") or manifest.image or manifest.env_vars.get("RLINF_VM_DISK")
        )
        kernel = Path(str(kernel_raw)) if kernel_raw else None
        disk = Path(str(disk_raw)) if disk_raw else None
        return kernel, disk


class VMRuntimeInstance(RuntimeInstance):
    """Live L3 VM instance controlled via VMM control socket + ``rlinf-envd``."""

    def __init__(
        self,
        *,
        instance_id: str,
        runtime_name: str,
        workdir: Path,
        process: asyncio.subprocess.Process | None,
        control_sock: Path,
        envd_client: EnvdClient,
        cid: int,
        overlay_disk: Path | None = None,
        owns_workdir: bool = True,
        vmm_binary: str | None = None,
    ) -> None:
        super().__init__(
            instance_id=instance_id,
            runtime_name=runtime_name,
            workdir=workdir,
        )
        self.process = process
        self.control_sock = control_sock
        self.envd = envd_client
        self.cid = cid
        self.overlay_disk = overlay_disk
        self._owns_workdir = owns_workdir
        self._vmm_binary = vmm_binary
        self._paused = False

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
        return await self.envd.exec(
            cmd_str, timeout_s=timeout_s, cwd=cwd or "", env=env
        )

    async def put_file(self, rel_path: str, content: bytes) -> None:
        await self.envd.put_file(rel_path, content)

    async def get_file(self, rel_path: str) -> bytes:
        return await self.envd.get_file(rel_path)

    async def health(self) -> bool:
        if self.process is not None and self.process.returncode is not None:
            return False
        return await self.envd.health()

    async def reset(self) -> None:
        await self.envd.reset()

    async def wakeup(self) -> dict[str, Any]:
        """Run the mandatory post-snapshot clock-sync and RNG-reseed hook."""
        return await self.envd.wakeup()

    async def pause(self) -> None:
        if self._paused:
            return
        if self.runtime_name == "crosvm" and self._vmm_binary:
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
        elif self.runtime_name == "qemu":
            await QMPClient(self.control_sock).execute("stop")
        elif self.runtime_name == "firecracker":
            status, body = await UDSHttpClient(self.control_sock).request_json(
                "PATCH", "/vm", {"state": "Paused"}
            )
            if status >= 400:
                raise RuntimeError(f"Firecracker pause failed ({status}): {body}")
        self._paused = True

    async def resume(self) -> None:
        if not self._paused:
            return
        if self.runtime_name == "crosvm" and self._vmm_binary:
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
        elif self.runtime_name == "qemu":
            await QMPClient(self.control_sock).execute("cont")
        elif self.runtime_name == "firecracker":
            status, body = await UDSHttpClient(self.control_sock).request_json(
                "PATCH", "/vm", {"state": "Resumed"}
            )
            if status >= 400:
                raise RuntimeError(f"Firecracker resume failed ({status}): {body}")
        self._paused = False

    async def snapshot(
        self,
        store: SnapshotStore,
        *,
        env_name: str,
        snapshot_id: str,
    ) -> SnapshotRef:
        """Capture a golden VM memory + state snapshot into ``store``."""
        snap_dir = store.snapshot_dir(env_name, snapshot_id)
        snap_dir.mkdir(parents=True, exist_ok=True)
        mem_path = snap_dir / "mem.bin"
        state_path = snap_dir / "vmstate.bin"
        disk_snap: Path | None = None

        was_paused = self._paused
        if not was_paused:
            await self.pause()
        try:
            if self.runtime_name == "crosvm" and self._vmm_binary:
                proc = await asyncio.create_subprocess_exec(
                    self._vmm_binary,
                    "snapshot",
                    "take",
                    str(snap_dir / "crosvm.snap"),
                    str(self.control_sock),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, err = await proc.communicate()
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"crosvm snapshot failed: {err.decode('utf-8', errors='replace').strip()}"
                    )
                state_path = snap_dir / "crosvm.snap"
                mem_path = None
            elif self.runtime_name == "qemu":
                qmp = QMPClient(self.control_sock)
                await qmp.execute(
                    "migrate",
                    {"uri": f"exec:cat > {shlex.quote(str(state_path))}"},
                )
                # QMP migrate is asynchronous; wait until migration completes
                # before cloning overlay_disk or resuming the guest.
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
                mem_path = None
            elif self.runtime_name == "firecracker":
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
                    raise RuntimeError(
                        f"Firecracker snapshot failed ({status}): {body}"
                    )
            else:
                raise NotImplementedError(
                    f"Snapshot is not supported for VM runtime {self.runtime_name!r}."
                )

            if self.overlay_disk is not None and self.overlay_disk.is_file():
                disk_snap = snap_dir / f"disk{self.overlay_disk.suffix or '.img'}"
                await asyncio.to_thread(
                    VMRuntimeBase.create_cow_disk, self.overlay_disk, disk_snap
                )
        finally:
            if not was_paused:
                await self.resume()

        return store.save(
            SnapshotRef(
                snapshot_id=snapshot_id,
                env_name=env_name,
                runtime=self.runtime_name,
                directory=snap_dir,
                mem_path=mem_path,
                state_path=state_path,
                disk_path=disk_snap,
                created_at=time.time(),
            )
        )


@RuntimeRegistry.register("crosvm")
class CrosvmRuntime(VMRuntimeBase):
    """L3 KVM microVM driver backed by ``crosvm`` with snapshot/restore support."""

    name = "crosvm"

    @classmethod
    def probe(cls) -> RuntimeCapabilities:
        kvm_ok, kvm_reason = cls.has_kvm_rw()
        bin_path = cls.find_vmm_binary("crosvm")
        available = kvm_ok and bin_path is not None
        reason = None
        if not kvm_ok:
            reason = kvm_reason
        elif bin_path is None:
            reason = "`crosvm` binary not found in PATH or <dir>/runtimes/bin"
        return RuntimeCapabilities(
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
        initrd_path: Path | None = None,
        seed_iso_path: Path | None = None,
        restore_snapshot: Path | None = None,
        network: bool = False,
        extra_params: str = "console=ttyS0 root=/dev/vda rw",
        launch_plan: LaunchPlan | None = None,
    ) -> list[str]:
        """Build a deterministic ``crosvm run`` command line honoring ``launch_plan``."""
        eff_cpus = (
            int(max(1, round(launch_plan.compute.cpu))) if launch_plan else max(1, cpus)
        )
        eff_mem = (
            max(256, launch_plan.memory.memory_mb)
            if launch_plan
            else max(256, memory_mb)
        )
        argv = [
            crosvm_bin,
            "run",
            "--disable-sandbox",
            "--cpus",
            str(eff_cpus),
            "--mem",
            str(eff_mem),
            "--cid",
            str(cid),
            "--socket",
            str(control_sock),
            "--rwdisk",
            str(disk_path),
        ]
        del network
        if launch_plan is not None:
            if launch_plan.memory.balloon == "free_page_reporting":
                argv.append("--balloon-page-reporting")
            if launch_plan.graphics.backend in ("virgl", "egl", "vulkan"):
                argv.extend(["--gpu", "backend=virglrenderer"])
            elif launch_plan.graphics.backend == "software":
                argv.extend(["--gpu", "backend=2d"])
            if launch_plan.boot.cmdline:
                extra_params = launch_plan.boot.cmdline
            if kernel_path is None and launch_plan.boot.kernel:
                kernel_path = Path(launch_plan.boot.kernel)
            if initrd_path is None and launch_plan.boot.initrd:
                initrd_path = Path(launch_plan.boot.initrd)
        if seed_iso_path is not None:
            argv.extend(["--disk", str(seed_iso_path)])
        if initrd_path is not None:
            argv.extend(["--initrd", str(initrd_path)])
        if restore_snapshot is not None:
            argv.extend(["--restore", str(restore_snapshot)])
        if kernel_path is not None:
            argv.extend(["--params", extra_params, str(kernel_path)])
        return argv

    def prepare(self, manifest: EnvManifest, env_dir: Path) -> ArtifactRef:
        return ArtifactRef(
            path=env_dir / "runtimes" / "snapshots" / manifest.name,
            image=manifest.image,
        )

    async def spawn(self, manifest: EnvManifest, lease: LeaseSpec) -> VMRuntimeInstance:
        kvm_ok, kvm_reason = self.has_kvm_rw()
        if not kvm_ok:
            raise RuntimeError(f"crosvm unavailable: {kvm_reason}")
        crosvm_bin = self.find_vmm_binary("crosvm", lease.env_dir)
        if crosvm_bin is None:
            raise RuntimeError("crosvm binary not found.")

        kernel, base_disk = self.resolve_vm_images(manifest, lease)
        if base_disk is None or not base_disk.is_file():
            raise FileNotFoundError(
                f"crosvm requires a VM disk image (manifest.image or task['disk']); got {base_disk}."
            )
        workdir = self.create_workspace(
            lease_id=lease.lease_id,
            base_workdir=lease.base_workdir,
            scratch_root=lease.scratch_root,
            explicit_workdir=lease.workdir,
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
            snap_raw = (lease.task or {}).get("snapshot_path")
            restore_snap = Path(str(snap_raw)) if snap_raw else None
            injected = await asyncio.to_thread(
                EnvdRuntimeInjector.prepare,
                plan=lease.launch_plan,
                workdir=workdir,
                instance_id=lease.lease_id,
                envd_binary=lease.envd_binary,
                vsock_port=self.DEFAULT_ENVD_VSOCK_PORT,
            )
            argv = self.build_launch_command(
                crosvm_bin=crosvm_bin,
                control_sock=control_sock,
                cid=cid,
                cpus=int(max(1, round(lease.resources.cpu))),
                memory_mb=lease.resources.memory_mb,
                disk_path=overlay_disk,
                kernel_path=kernel,
                initrd_path=injected.initrd_path,
                seed_iso_path=injected.seed_iso_path,
                restore_snapshot=restore_snap,
                network=manifest.network if lease.network is None else lease.network,
                launch_plan=lease.launch_plan,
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
            await ProcessGroupMixin.terminate_process(proc)
            if cid is not None:
                VsockCIDAllocator.default().release(cid)
            if lease.workdir is None:
                self.remove_workspace(workdir)
            raise
        return VMRuntimeInstance(
            instance_id=lease.lease_id,
            runtime_name="crosvm",
            workdir=workdir,
            process=proc,
            control_sock=control_sock,
            envd_client=envd,
            cid=cid,
            overlay_disk=overlay_disk,
            owns_workdir=lease.workdir is None,
            vmm_binary=crosvm_bin,
        )

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, VMRuntimeInstance):
            with contextlib.suppress(Exception):
                await instance.envd.shutdown()
            with contextlib.suppress(Exception):
                await instance.envd.aclose()
            if instance.process is not None and instance.process.returncode is None:
                instance.process.terminate()
                try:
                    await asyncio.wait_for(instance.process.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    instance.process.kill()
                    await instance.process.wait()
            VsockCIDAllocator.default().release(instance.cid)
            if instance._owns_workdir:
                self.remove_workspace(instance.workdir)


@RuntimeRegistry.register("qemu")
class QemuRuntime(VMRuntimeBase):
    """L3 VM driver backed by QEMU with QMP control, qcow2 overlays, and vsock."""

    name = "qemu"

    @staticmethod
    def _qemu_binary_name() -> str:
        arch = platform.machine().lower()
        if arch in ("aarch64", "arm64"):
            return "qemu-system-aarch64"
        return "qemu-system-x86_64"

    @classmethod
    def probe(cls) -> RuntimeCapabilities:
        bin_name = cls._qemu_binary_name()
        bin_path = cls.find_vmm_binary(bin_name)
        kvm_ok, kvm_reason = cls.has_kvm_rw()
        available = bin_path is not None and kvm_ok
        reason = None
        if bin_path is None:
            reason = f"`{bin_name}` not found in PATH or <dir>/runtimes/bin"
        elif not kvm_ok:
            reason = kvm_reason
        return RuntimeCapabilities(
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
        kernel_path: Path | None = None,
        initrd_path: Path | None = None,
        seed_iso_path: Path | None = None,
        shared_dir: Path | None = None,
        pasta_sock: Path | None = None,
        virtiofs_sock: Path | None = None,
        launch_plan: LaunchPlan | None = None,
    ) -> list[str]:
        """Build a deterministic ``qemu-system-*`` command line honoring all 6 ``LaunchPlan`` subsystems."""
        eff_cpus = (
            int(max(1, round(launch_plan.compute.cpu))) if launch_plan else max(1, cpus)
        )
        eff_mem = (
            max(256, launch_plan.memory.memory_mb)
            if launch_plan
            else max(256, memory_mb)
        )
        fmt = "qcow2" if disk_path.suffix.lower() == ".qcow2" else "raw"
        is_microvm = launch_plan is not None and launch_plan.boot.machine == "microvm"
        bus_suffix = "device" if is_microvm else "pci"

        # 1. Boot / machine + Memory backing (KSM / hugepages)
        machine_opts: list[str] = []
        if launch_plan is not None:
            machine_opts.append(launch_plan.boot.machine)
            if launch_plan.memory.backing == "ksm":
                machine_opts.append("mem-merge=on")
            elif launch_plan.memory.backing == "standard":
                machine_opts.append("mem-merge=off")
        argv: list[str] = [qemu_bin]
        if machine_opts:
            argv.extend(["-M", ",".join(machine_opts)])

        # 2. Graphics subsystem
        gfx_backend = launch_plan.graphics.backend if launch_plan else "none"
        if gfx_backend in ("virgl", "egl", "vulkan"):
            disp_arg = "egl-headless"
            if launch_plan and launch_plan.graphics.render_node:
                disp_arg = f"egl-headless,rendernode={launch_plan.graphics.render_node}"
            argv.extend(["-display", disp_arg, "-device", "virtio-gpu-gl-pci"])
        elif gfx_backend == "software":
            argv.extend(["-display", "none", "-device", "virtio-gpu-pci"])
        else:
            argv.extend(["-display", "none", "-nographic"])

        # 3. Compute subsystem
        argv.extend(["-smp", str(eff_cpus), "-m", str(eff_mem)])
        if enable_kvm:
            cpu_arg = (
                launch_plan.compute.cpu_model if launch_plan is not None else "host"
            )
            argv.extend(["-enable-kvm", "-cpu", "host" if cpu_arg == "host" else "max"])
        elif launch_plan is not None and launch_plan.compute.cpu_model == "generic":
            argv.extend(["-cpu", "max"])

        # Memory hugepages / shared memfd (also required for virtiofs) / balloon
        has_shared_memfd = False
        if launch_plan is not None:
            if launch_plan.memory.backing == "hugepages":
                argv.extend(
                    [
                        "-object",
                        f"memory-backend-memfd,id=ram0,size={eff_mem}M,hugetlb=on,share=on",
                        "-machine",
                        "memory-backend=ram0",
                    ]
                )
                has_shared_memfd = True
            elif (
                launch_plan.memory.backing == "file_cow"
                or launch_plan.disk.shared_fs == "virtiofs"
            ):
                argv.extend(
                    [
                        "-object",
                        f"memory-backend-memfd,id=ram0,size={eff_mem}M,share=on",
                        "-machine",
                        "memory-backend=ram0",
                    ]
                )
                has_shared_memfd = True
            if launch_plan.memory.balloon == "free_page_reporting":
                argv.extend(
                    [
                        "-device",
                        f"virtio-balloon-{bus_suffix},free-page-reporting=on",
                    ]
                )
        del has_shared_memfd

        # 4. Control socket + vsock + rng
        argv.extend(["-qmp", f"unix:{qmp_sock},server,nowait"])
        if launch_plan is None or launch_plan.network.control_channel == "vsock":
            argv.extend(["-device", f"vhost-vsock-{bus_suffix},guest-cid={cid}"])
        if launch_plan is None or launch_plan.boot.virtio_rng:
            argv.extend(["-device", f"virtio-rng-{bus_suffix}"])

        # 5. Disk & shared-filesystem subsystem
        drive_opts = [f"file={disk_path}", f"format={fmt}"]
        if launch_plan is not None:
            # QEMU requires cache.direct=on (cache=none) for Linux native AIO.
            if launch_plan.disk.io_engine == "native":
                drive_opts.append("cache=none")
            elif launch_plan.disk.durability == "ephemeral":
                drive_opts.append("cache=unsafe")
            else:
                drive_opts.append("cache=writeback")
            drive_opts.append(f"aio={launch_plan.disk.io_engine}")
            if launch_plan.disk.device == "virtio_scsi":
                drive_opts.extend(["if=none", "id=hd0"])
                argv.extend(
                    [
                        "-drive",
                        ",".join(drive_opts),
                        "-device",
                        "virtio-scsi-pci,id=scsi0",
                        "-device",
                        "scsi-hd,drive=hd0",
                    ]
                )
            else:
                drive_opts.append("if=virtio")
                argv.extend(["-drive", ",".join(drive_opts)])
            if launch_plan.disk.shared_fs == "9p" and shared_dir is not None:
                argv.extend(
                    [
                        "-fsdev",
                        f"local,id=fs0,path={shared_dir},security_model=mapped-xattr",
                        "-device",
                        "virtio-9p-pci,fsdev=fs0,mount_tag=workspace",
                    ]
                )
            elif launch_plan.disk.shared_fs == "virtiofs":
                eff_vfs_sock = virtiofs_sock or qmp_sock.with_name("virtiofs.sock")
                argv.extend(
                    [
                        "-chardev",
                        f"socket,id=charfs0,path={eff_vfs_sock}",
                        "-device",
                        "vhost-user-fs-pci,chardev=charfs0,tag=workspace",
                    ]
                )
        else:
            drive_opts.append("if=virtio")
            argv.extend(["-drive", ",".join(drive_opts)])

        # 6. Network subsystem
        net_mode = (
            launch_plan.network.mode
            if launch_plan is not None
            else ("user" if network else "none")
        )
        if net_mode == "none":
            argv.extend(["-nic", "none"])
        elif net_mode == "user":
            argv.extend(
                [
                    "-netdev",
                    "user,id=net0",
                    "-device",
                    f"virtio-net-{bus_suffix},netdev=net0",
                ]
            )
        elif net_mode == "pasta":
            eff_pasta_sock = pasta_sock or qmp_sock.with_name("pasta.sock")
            argv.extend(
                [
                    "-netdev",
                    f"stream,id=net0,server=off,addr.type=unix,addr.path={eff_pasta_sock}",
                    "-device",
                    f"virtio-net-{bus_suffix},netdev=net0",
                ]
            )
        elif net_mode == "tap":
            argv.extend(
                [
                    "-netdev",
                    "tap,id=net0,script=no,downscript=no",
                    "-device",
                    f"virtio-net-{bus_suffix},netdev=net0",
                ]
            )
        elif net_mode == "vhost_net":
            argv.extend(
                [
                    "-netdev",
                    "tap,id=net0,vhost=on,script=no,downscript=no",
                    "-device",
                    f"virtio-net-{bus_suffix},netdev=net0",
                ]
            )

        # 7. Direct kernel boot / initramfs / NoCloud seed ISO / snapshot restore
        eff_kernel = kernel_path or (
            Path(launch_plan.boot.kernel)
            if launch_plan is not None and launch_plan.boot.kernel
            else None
        )
        eff_initrd = initrd_path or (
            Path(launch_plan.boot.initrd)
            if launch_plan is not None and launch_plan.boot.initrd
            else None
        )
        if eff_kernel is not None and (
            launch_plan is None or launch_plan.boot.mode == "direct_kernel"
        ):
            argv.extend(["-kernel", str(eff_kernel)])
            if eff_initrd is not None:
                argv.extend(["-initrd", str(eff_initrd)])
            if launch_plan is not None and launch_plan.boot.cmdline:
                argv.extend(["-append", launch_plan.boot.cmdline])
        if seed_iso_path is not None:
            # Expose NoCloud CIDATA seed image as a read-only raw virtio block
            # device (QEMU rejects media=cdrom with if=virtio).
            argv.extend(
                [
                    "-drive",
                    f"file={seed_iso_path},format=raw,readonly=on,if=virtio",
                ]
            )
        if incoming_state is not None:
            argv.extend(["-incoming", f"exec:cat {shlex.quote(str(incoming_state))}"])
        return argv

    async def spawn(self, manifest: EnvManifest, lease: LeaseSpec) -> VMRuntimeInstance:
        qemu_bin = self.find_vmm_binary(self._qemu_binary_name(), lease.env_dir)
        if qemu_bin is None:
            raise RuntimeError(
                f"`{self._qemu_binary_name()}` not found in PATH or <dir>/runtimes/bin."
            )
        kvm_ok, kvm_reason = self.has_kvm_rw()
        if lease.resources.kvm and not kvm_ok:
            raise RuntimeError(f"QEMU requires KVM: {kvm_reason}")
        kernel, base_disk = self.resolve_vm_images(manifest, lease)
        if base_disk is None or not base_disk.is_file():
            raise FileNotFoundError(
                f"QEMU requires a VM disk image (manifest.image or task['disk']); got {base_disk}."
            )
        workdir = self.create_workspace(
            lease_id=lease.lease_id,
            base_workdir=lease.base_workdir,
            scratch_root=lease.scratch_root,
            explicit_workdir=lease.workdir,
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
            snap_raw = (lease.task or {}).get("snapshot_path")
            incoming_state = Path(str(snap_raw)) if snap_raw else None
            injected = await asyncio.to_thread(
                EnvdRuntimeInjector.prepare,
                plan=lease.launch_plan,
                workdir=workdir,
                instance_id=lease.lease_id,
                envd_binary=lease.envd_binary,
                vsock_port=self.DEFAULT_ENVD_VSOCK_PORT,
            )
            argv = self.build_launch_command(
                qemu_bin=qemu_bin,
                qmp_sock=qmp_sock,
                cid=cid,
                cpus=int(max(1, round(lease.resources.cpu))),
                memory_mb=lease.resources.memory_mb,
                disk_path=overlay_disk,
                enable_kvm=kvm_ok,
                network=manifest.network if lease.network is None else lease.network,
                incoming_state=incoming_state,
                kernel_path=kernel,
                initrd_path=injected.initrd_path,
                seed_iso_path=injected.seed_iso_path,
                shared_dir=workdir,
                launch_plan=lease.launch_plan,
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
            await ProcessGroupMixin.terminate_process(proc)
            if cid is not None:
                VsockCIDAllocator.default().release(cid)
            if lease.workdir is None:
                self.remove_workspace(workdir)
            raise
        return VMRuntimeInstance(
            instance_id=lease.lease_id,
            runtime_name="qemu",
            workdir=workdir,
            process=proc,
            control_sock=qmp_sock,
            envd_client=envd,
            cid=cid,
            overlay_disk=overlay_disk,
            owns_workdir=lease.workdir is None,
            vmm_binary=qemu_bin,
        )

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, VMRuntimeInstance):
            with contextlib.suppress(Exception):
                await QMPClient(instance.control_sock).execute("quit", timeout_s=2.0)
            with contextlib.suppress(Exception):
                await instance.envd.aclose()
            if instance.process is not None and instance.process.returncode is None:
                instance.process.kill()
                await instance.process.wait()
            VsockCIDAllocator.default().release(instance.cid)
            if instance._owns_workdir:
                self.remove_workspace(instance.workdir)


@RuntimeRegistry.register("firecracker")
class FirecrackerRuntime(VMRuntimeBase):
    """L3 KVM microVM driver backed by Firecracker REST-over-UDS API & snapshots."""

    name = "firecracker"

    @classmethod
    def probe(cls) -> RuntimeCapabilities:
        kvm_ok, kvm_reason = cls.has_kvm_rw()
        bin_path = cls.find_vmm_binary("firecracker")
        available = kvm_ok and bin_path is not None
        reason = None
        if not kvm_ok:
            reason = kvm_reason
        elif bin_path is None:
            reason = "`firecracker` binary not found in PATH or <dir>/runtimes/bin"
        return RuntimeCapabilities(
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
        initrd_path: Path | None = None,
        launch_plan: LaunchPlan | None = None,
    ) -> list[tuple[str, str, dict[str, Any]]]:
        """Build the ordered Firecracker API requests for a cold microVM boot."""
        eff_cpus = (
            int(max(1, round(launch_plan.compute.cpu))) if launch_plan else max(1, cpus)
        )
        eff_mem = (
            max(128, launch_plan.memory.memory_mb)
            if launch_plan
            else max(128, memory_mb)
        )
        eff_args = (
            launch_plan.boot.cmdline
            if launch_plan is not None and launch_plan.boot.cmdline
            else boot_args
        )
        boot_source: dict[str, Any] = {
            "kernel_image_path": str(kernel_path),
            "boot_args": eff_args,
        }
        eff_initrd = initrd_path or (
            Path(launch_plan.boot.initrd)
            if launch_plan is not None and launch_plan.boot.initrd
            else None
        )
        if eff_initrd is not None:
            boot_source["initrd_path"] = str(eff_initrd)
        reqs: list[tuple[str, str, dict[str, Any]]] = [
            (
                "PUT",
                "/machine-config",
                {
                    "vcpu_count": eff_cpus,
                    "mem_size_mib": eff_mem,
                    "track_dirty_pages": True,
                },
            ),
            ("PUT", "/boot-source", boot_source),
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
        ]
        if (
            launch_plan is not None
            and launch_plan.memory.balloon == "free_page_reporting"
        ):
            reqs.append(
                (
                    "PUT",
                    "/balloon",
                    {
                        "amount_mib": 0,
                        "deflate_on_oom": True,
                        "stats_polling_interval_s": 0,
                    },
                )
            )
        if launch_plan is not None and launch_plan.boot.virtio_rng:
            reqs.append(("PUT", "/entropy", {}))
        reqs.append(("PUT", "/actions", {"action_type": "InstanceStart"}))
        return reqs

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

    async def spawn(self, manifest: EnvManifest, lease: LeaseSpec) -> VMRuntimeInstance:
        kvm_ok, kvm_reason = self.has_kvm_rw()
        if not kvm_ok:
            raise RuntimeError(f"firecracker unavailable: {kvm_reason}")
        fc_bin = self.find_vmm_binary("firecracker", lease.env_dir)
        if fc_bin is None:
            raise RuntimeError("firecracker binary not found.")

        kernel, base_disk = self.resolve_vm_images(manifest, lease)
        workdir = self.create_workspace(
            lease_id=lease.lease_id,
            base_workdir=lease.base_workdir,
            scratch_root=lease.scratch_root,
            explicit_workdir=lease.workdir,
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

            task = lease.task or {}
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
                injected = await asyncio.to_thread(
                    EnvdRuntimeInjector.prepare,
                    plan=lease.launch_plan,
                    workdir=workdir,
                    instance_id=lease.lease_id,
                    envd_binary=lease.envd_binary,
                    vsock_port=self.DEFAULT_ENVD_VSOCK_PORT,
                )
                reqs = self.build_boot_requests(
                    cpus=int(max(1, round(lease.resources.cpu))),
                    memory_mb=lease.resources.memory_mb,
                    kernel_path=kernel,
                    disk_path=overlay_disk,
                    vsock_uds=vsock_uds,
                    cid=cid,
                    initrd_path=injected.initrd_path,
                    launch_plan=lease.launch_plan,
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
            if "envd" in locals():
                with contextlib.suppress(Exception):
                    await envd.aclose()
            await ProcessGroupMixin.terminate_process(proc)
            if cid is not None:
                VsockCIDAllocator.default().release(cid)
            if lease.workdir is None:
                self.remove_workspace(workdir)
            raise

        return VMRuntimeInstance(
            instance_id=lease.lease_id,
            runtime_name="firecracker",
            workdir=workdir,
            process=proc,
            control_sock=api_sock,
            envd_client=envd,
            cid=cid,
            overlay_disk=overlay_disk,
            owns_workdir=lease.workdir is None,
            vmm_binary=fc_bin,
        )

    async def destroy(self, instance: RuntimeInstance) -> None:
        if isinstance(instance, VMRuntimeInstance):
            with contextlib.suppress(Exception):
                await instance.envd.shutdown()
            with contextlib.suppress(Exception):
                await instance.envd.aclose()
            if instance.process is not None and instance.process.returncode is None:
                instance.process.terminate()
                try:
                    await asyncio.wait_for(instance.process.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    instance.process.kill()
                    await instance.process.wait()
            VsockCIDAllocator.default().release(instance.cid)
            if instance._owns_workdir:
                self.remove_workspace(instance.workdir)

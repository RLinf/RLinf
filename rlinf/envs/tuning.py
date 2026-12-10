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

"""Six-subsystem environment tuning specification, host probing, and LaunchPlan resolution.

Unifies compute, memory, disk, network, graphics, and boot optimization policy
across VM and container runtimes:

* Declarative user YAML exposes flat ``resources`` (``cpu``, ``gpu``,
  ``memory_mb``, ``disk_mb``) plus optional ``tuning`` overrides.
* :class:`TuningResolver` merges ``resources`` + ``tuning`` against real
  :class:`HostCapabilities` into one immutable 6-subsystem :class:`LaunchPlan`.
* Explicit non-``"auto"`` fields that the host cannot satisfy fail fast with
  one aggregated :class:`TuningUnavailableError` listing concrete remediation
  hints; ``"auto"`` fields downgrade gracefully and record a
  :class:`TuningDecision`.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

from .manifest import EnvMode, ResourceSpec

PresetName = Literal["auto", "dense", "low_latency", "compat"]
ResolvedPreset = Literal["dense", "low_latency", "compat"]
CpuModel = Literal["auto", "host", "generic"]
PinningMode = Literal["auto", "none", "numa", "exclusive"]
MemoryBacking = Literal["auto", "standard", "ksm", "hugepages", "file_cow"]
BalloonMode = Literal["auto", "none", "free_page_reporting"]
DiskDevice = Literal["auto", "virtio_blk", "virtio_scsi"]
DiskDurability = Literal["auto", "ephemeral", "persistent"]
DiskIOEngine = Literal["auto", "io_uring", "native", "threads"]
SharedFSMode = Literal["auto", "none", "virtiofs", "9p"]
NetworkMode = Literal["auto", "none", "user", "pasta", "tap", "vhost_net"]
ControlChannel = Literal["auto", "vsock", "uds", "http"]
GraphicsBackend = Literal["auto", "none", "software", "virgl", "vulkan", "egl"]
BootMode = Literal["auto", "direct_kernel", "snapshot", "firmware"]
MachineType = Literal["auto", "microvm", "q35"]
EnvdInjectMode = Literal["auto", "none", "initramfs", "seed_iso", "preinstalled"]


@dataclass(frozen=True)
class TuningIssue:
    """One unsatisfied explicit tuning requirement with actionable remediation hints."""

    subsystem: str
    field_name: str
    requested: str
    reason: str
    hints: tuple[str, ...] = ()

    def format_line(self) -> str:
        """Format this issue and its remediation hints as readable multiline text."""
        lines = [
            f"- {self.subsystem}.{self.field_name}={self.requested!r}: {self.reason}"
        ]
        for hint in self.hints:
            lines.append(f"    hint: {hint}")
        return "\n".join(lines)


class TuningUnavailableError(RuntimeError):
    """Raised when one or more explicit tuning requirements cannot be satisfied."""

    def __init__(self, issues: tuple[TuningIssue, ...]) -> None:
        self.issues = issues
        details = "\n".join(issue.format_line() for issue in issues)
        super().__init__(
            f"Requested environment tuning cannot be satisfied on this host:\n{details}"
        )


@dataclass(frozen=True)
class TuningDecision:
    """Record of an automatic selection or graceful downgrade made during resolution."""

    subsystem: str
    field_name: str
    requested: str
    resolved: str
    reason: str
    hints: tuple[str, ...] = ()

    def format_line(self) -> str:
        """Format this decision for single-line startup logs or ``env doctor``."""
        base = (
            f"{self.subsystem}.{self.field_name}: "
            f"{self.requested} -> {self.resolved} ({self.reason})"
        )
        if self.hints:
            return f"{base}; hint: {self.hints[0]}"
        return base


# ---------------------------------------------------------------------------
# Declarative 6-subsystem TuningSpec (YAML-facing)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputeTuning:
    """Declarative compute tuning overrides."""

    cpu_model: CpuModel = "auto"
    pinning: PinningMode = "auto"

    def __post_init__(self) -> None:
        if self.cpu_model not in ("auto", "host", "generic"):
            raise ValueError(
                "Expected tuning.compute.cpu_model in ('auto', 'host', 'generic'), "
                f"got {self.cpu_model!r}."
            )
        if self.pinning not in ("auto", "none", "numa", "exclusive"):
            raise ValueError(
                "Expected tuning.compute.pinning in ('auto', 'none', 'numa', 'exclusive'), "
                f"got {self.pinning!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {"cpu_model": self.cpu_model, "pinning": self.pinning}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ComputeTuning:
        if not data:
            return cls()
        return cls(
            cpu_model=data.get("cpu_model", "auto"),
            pinning=data.get("pinning", "auto"),
        )


@dataclass(frozen=True)
class MemoryTuning:
    """Declarative memory tuning overrides (all sizes in MiB via ``*_mb``)."""

    shm_mb: int | None = None
    backing: MemoryBacking = "auto"
    balloon: BalloonMode = "auto"

    def __post_init__(self) -> None:
        if self.shm_mb is not None and self.shm_mb <= 0:
            raise ValueError(f"Expected tuning.memory.shm_mb > 0, got {self.shm_mb}.")
        if self.backing not in ("auto", "standard", "ksm", "hugepages", "file_cow"):
            raise ValueError(
                "Expected tuning.memory.backing in ('auto', 'standard', 'ksm', 'hugepages', 'file_cow'), "
                f"got {self.backing!r}."
            )
        if self.balloon not in ("auto", "none", "free_page_reporting"):
            raise ValueError(
                "Expected tuning.memory.balloon in ('auto', 'none', 'free_page_reporting'), "
                f"got {self.balloon!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "shm_mb": self.shm_mb,
            "backing": self.backing,
            "balloon": self.balloon,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> MemoryTuning:
        if not data:
            return cls()
        raw_shm = data.get("shm_mb")
        return cls(
            shm_mb=int(raw_shm) if raw_shm is not None else None,
            backing=data.get("backing", "auto"),
            balloon=data.get("balloon", "auto"),
        )


@dataclass(frozen=True)
class DiskTuning:
    """Declarative disk and shared-filesystem tuning overrides."""

    device: DiskDevice = "auto"
    durability: DiskDurability = "auto"
    io_engine: DiskIOEngine = "auto"
    shared_fs: SharedFSMode = "auto"

    def __post_init__(self) -> None:
        if self.device not in ("auto", "virtio_blk", "virtio_scsi"):
            raise ValueError(
                "Expected tuning.disk.device in ('auto', 'virtio_blk', 'virtio_scsi'), "
                f"got {self.device!r}."
            )
        if self.durability not in ("auto", "ephemeral", "persistent"):
            raise ValueError(
                "Expected tuning.disk.durability in ('auto', 'ephemeral', 'persistent'), "
                f"got {self.durability!r}."
            )
        if self.io_engine not in ("auto", "io_uring", "native", "threads"):
            raise ValueError(
                "Expected tuning.disk.io_engine in ('auto', 'io_uring', 'native', 'threads'), "
                f"got {self.io_engine!r}."
            )
        if self.shared_fs not in ("auto", "none", "virtiofs", "9p"):
            raise ValueError(
                "Expected tuning.disk.shared_fs in ('auto', 'none', 'virtiofs', '9p'), "
                f"got {self.shared_fs!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "durability": self.durability,
            "io_engine": self.io_engine,
            "shared_fs": self.shared_fs,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> DiskTuning:
        if not data:
            return cls()
        return cls(
            device=data.get("device", "auto"),
            durability=data.get("durability", "auto"),
            io_engine=data.get("io_engine", "auto"),
            shared_fs=data.get("shared_fs", "auto"),
        )


@dataclass(frozen=True)
class NetworkTuning:
    """Declarative network dataplane and guest control-channel overrides."""

    mode: NetworkMode = "auto"
    control_channel: ControlChannel = "auto"

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "none", "user", "pasta", "tap", "vhost_net"):
            raise ValueError(
                "Expected tuning.network.mode in ('auto', 'none', 'user', 'pasta', 'tap', 'vhost_net'), "
                f"got {self.mode!r}."
            )
        if self.control_channel not in ("auto", "vsock", "uds", "http"):
            raise ValueError(
                "Expected tuning.network.control_channel in ('auto', 'vsock', 'uds', 'http'), "
                f"got {self.control_channel!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "control_channel": self.control_channel}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> NetworkTuning:
        if not data:
            return cls()
        return cls(
            mode=data.get("mode", "auto"),
            control_channel=data.get("control_channel", "auto"),
        )


@dataclass(frozen=True)
class GraphicsTuning:
    """Declarative display/GPU rendering backend overrides."""

    backend: GraphicsBackend = "auto"
    render_node: str | None = None
    display: str | None = None
    resolution: str | None = None

    def __post_init__(self) -> None:
        if self.backend not in ("auto", "none", "software", "virgl", "vulkan", "egl"):
            raise ValueError(
                "Expected tuning.graphics.backend in ('auto', 'none', 'software', 'virgl', 'vulkan', 'egl'), "
                f"got {self.backend!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "render_node": self.render_node,
            "display": self.display,
            "resolution": self.resolution,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> GraphicsTuning:
        if not data:
            return cls()
        return cls(
            backend=data.get("backend", "auto"),
            render_node=str(data["render_node"])
            if data.get("render_node") is not None
            else None,
            display=str(data["display"]) if data.get("display") is not None else None,
            resolution=str(data["resolution"])
            if data.get("resolution") is not None
            else None,
        )


@dataclass(frozen=True)
class BootTuning:
    """Declarative VM boot and zero-edit guest daemon injection overrides."""

    mode: BootMode = "auto"
    kernel: str | None = None
    initrd: str | None = None
    cmdline: str | None = None
    machine: MachineType = "auto"
    virtio_rng: bool | None = None
    envd_inject: EnvdInjectMode = "auto"

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "direct_kernel", "snapshot", "firmware"):
            raise ValueError(
                "Expected tuning.boot.mode in ('auto', 'direct_kernel', 'snapshot', 'firmware'), "
                f"got {self.mode!r}."
            )
        if self.machine not in ("auto", "microvm", "q35"):
            raise ValueError(
                "Expected tuning.boot.machine in ('auto', 'microvm', 'q35'), "
                f"got {self.machine!r}."
            )
        if self.envd_inject not in (
            "auto",
            "none",
            "initramfs",
            "seed_iso",
            "preinstalled",
        ):
            raise ValueError(
                "Expected tuning.boot.envd_inject in ('auto', 'none', 'initramfs', 'seed_iso', 'preinstalled'), "
                f"got {self.envd_inject!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "kernel": self.kernel,
            "initrd": self.initrd,
            "cmdline": self.cmdline,
            "machine": self.machine,
            "virtio_rng": self.virtio_rng,
            "envd_inject": self.envd_inject,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> BootTuning:
        if not data:
            return cls()
        raw_rng = data.get("virtio_rng")
        return cls(
            mode=data.get("mode", "auto"),
            kernel=str(data["kernel"]) if data.get("kernel") is not None else None,
            initrd=str(data["initrd"]) if data.get("initrd") is not None else None,
            cmdline=str(data["cmdline"]) if data.get("cmdline") is not None else None,
            machine=data.get("machine", "auto"),
            virtio_rng=bool(raw_rng) if raw_rng is not None else None,
            envd_inject=data.get("envd_inject", "auto"),
        )


@dataclass(frozen=True)
class TuningSpec:
    """Declarative 6-subsystem tuning block attached to manifests or YAML configs."""

    preset: PresetName = "auto"
    compute: ComputeTuning = field(default_factory=ComputeTuning)
    memory: MemoryTuning = field(default_factory=MemoryTuning)
    disk: DiskTuning = field(default_factory=DiskTuning)
    network: NetworkTuning = field(default_factory=NetworkTuning)
    graphics: GraphicsTuning = field(default_factory=GraphicsTuning)
    boot: BootTuning = field(default_factory=BootTuning)

    def __post_init__(self) -> None:
        if self.preset not in ("auto", "dense", "low_latency", "compat"):
            raise ValueError(
                "Expected tuning.preset in ('auto', 'dense', 'low_latency', 'compat'), "
                f"got {self.preset!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "compute": self.compute.to_dict(),
            "memory": self.memory.to_dict(),
            "disk": self.disk.to_dict(),
            "network": self.network.to_dict(),
            "graphics": self.graphics.to_dict(),
            "boot": self.boot.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TuningSpec:
        if not data:
            return cls()
        return cls(
            preset=data.get("preset", "auto"),
            compute=ComputeTuning.from_dict(data.get("compute")),
            memory=MemoryTuning.from_dict(data.get("memory")),
            disk=DiskTuning.from_dict(data.get("disk")),
            network=NetworkTuning.from_dict(data.get("network")),
            graphics=GraphicsTuning.from_dict(data.get("graphics")),
            boot=BootTuning.from_dict(data.get("boot")),
        )

    def merge(self, override: TuningSpec | None) -> TuningSpec:
        """Overlay non-default fields from ``override`` onto this specification."""
        if override is None:
            return self
        return TuningSpec(
            preset=override.preset if override.preset != "auto" else self.preset,
            compute=ComputeTuning(
                cpu_model=(
                    override.compute.cpu_model
                    if override.compute.cpu_model != "auto"
                    else self.compute.cpu_model
                ),
                pinning=(
                    override.compute.pinning
                    if override.compute.pinning != "auto"
                    else self.compute.pinning
                ),
            ),
            memory=MemoryTuning(
                shm_mb=(
                    override.memory.shm_mb
                    if override.memory.shm_mb is not None
                    else self.memory.shm_mb
                ),
                backing=(
                    override.memory.backing
                    if override.memory.backing != "auto"
                    else self.memory.backing
                ),
                balloon=(
                    override.memory.balloon
                    if override.memory.balloon != "auto"
                    else self.memory.balloon
                ),
            ),
            disk=DiskTuning(
                device=(
                    override.disk.device
                    if override.disk.device != "auto"
                    else self.disk.device
                ),
                durability=(
                    override.disk.durability
                    if override.disk.durability != "auto"
                    else self.disk.durability
                ),
                io_engine=(
                    override.disk.io_engine
                    if override.disk.io_engine != "auto"
                    else self.disk.io_engine
                ),
                shared_fs=(
                    override.disk.shared_fs
                    if override.disk.shared_fs != "auto"
                    else self.disk.shared_fs
                ),
            ),
            network=NetworkTuning(
                mode=(
                    override.network.mode
                    if override.network.mode != "auto"
                    else self.network.mode
                ),
                control_channel=(
                    override.network.control_channel
                    if override.network.control_channel != "auto"
                    else self.network.control_channel
                ),
            ),
            graphics=GraphicsTuning(
                backend=(
                    override.graphics.backend
                    if override.graphics.backend != "auto"
                    else self.graphics.backend
                ),
                render_node=(
                    override.graphics.render_node
                    if override.graphics.render_node is not None
                    else self.graphics.render_node
                ),
                display=(
                    override.graphics.display
                    if override.graphics.display is not None
                    else self.graphics.display
                ),
                resolution=(
                    override.graphics.resolution
                    if override.graphics.resolution is not None
                    else self.graphics.resolution
                ),
            ),
            boot=BootTuning(
                mode=(
                    override.boot.mode
                    if override.boot.mode != "auto"
                    else self.boot.mode
                ),
                kernel=(
                    override.boot.kernel
                    if override.boot.kernel is not None
                    else self.boot.kernel
                ),
                initrd=(
                    override.boot.initrd
                    if override.boot.initrd is not None
                    else self.boot.initrd
                ),
                cmdline=(
                    override.boot.cmdline
                    if override.boot.cmdline is not None
                    else self.boot.cmdline
                ),
                machine=(
                    override.boot.machine
                    if override.boot.machine != "auto"
                    else self.boot.machine
                ),
                virtio_rng=(
                    override.boot.virtio_rng
                    if override.boot.virtio_rng is not None
                    else self.boot.virtio_rng
                ),
                envd_inject=(
                    override.boot.envd_inject
                    if override.boot.envd_inject != "auto"
                    else self.boot.envd_inject
                ),
            ),
        )


# ---------------------------------------------------------------------------
# Resolved 6-subsystem LaunchPlan (driver-facing)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputePlan:
    """Resolved compute settings for one instance."""

    cpu: float
    gpu: float
    cpu_model: Literal["host", "generic"]
    pinning: Literal["none", "numa", "exclusive"]


@dataclass(frozen=True)
class MemoryPlan:
    """Resolved memory settings (all sizes in MiB)."""

    memory_mb: int
    shm_mb: int
    backing: Literal["standard", "ksm", "hugepages", "file_cow"]
    balloon: Literal["none", "free_page_reporting"]


@dataclass(frozen=True)
class DiskPlan:
    """Resolved storage and shared-filesystem settings."""

    disk_mb: int
    device: Literal["virtio_blk", "virtio_scsi"]
    durability: Literal["ephemeral", "persistent"]
    io_engine: Literal["io_uring", "native", "threads"]
    shared_fs: Literal["none", "virtiofs", "9p"]


@dataclass(frozen=True)
class NetworkPlan:
    """Resolved network dataplane and control-channel settings."""

    mode: Literal["none", "user", "pasta", "tap", "vhost_net"]
    control_channel: Literal["vsock", "uds", "http"]


@dataclass(frozen=True)
class GraphicsPlan:
    """Resolved display/GPU rendering settings."""

    backend: Literal["none", "software", "virgl", "vulkan", "egl"]
    render_node: str | None
    display: str
    resolution: str


@dataclass(frozen=True)
class BootPlan:
    """Resolved boot and zero-edit guest daemon injection settings."""

    mode: Literal["direct_kernel", "snapshot", "firmware"]
    kernel: str | None
    initrd: str | None
    cmdline: str
    machine: Literal["microvm", "q35"]
    virtio_rng: bool
    envd_inject: Literal["none", "initramfs", "seed_iso", "preinstalled"]


@dataclass(frozen=True)
class LaunchPlan:
    """Single resolved 6-subsystem launch contract consumed by runtime drivers."""

    preset: ResolvedPreset
    compute: ComputePlan
    memory: MemoryPlan
    disk: DiskPlan
    network: NetworkPlan
    graphics: GraphicsPlan
    boot: BootPlan
    decisions: tuple[TuningDecision, ...] = ()

    def summary_dict(self) -> dict[str, Any]:
        """Serialize resolved subsystem choices for logs and diagnostics."""
        return {
            "preset": self.preset,
            "compute": {
                "cpu": self.compute.cpu,
                "gpu": self.compute.gpu,
                "cpu_model": self.compute.cpu_model,
                "pinning": self.compute.pinning,
            },
            "memory": {
                "memory_mb": self.memory.memory_mb,
                "shm_mb": self.memory.shm_mb,
                "backing": self.memory.backing,
                "balloon": self.memory.balloon,
            },
            "disk": {
                "disk_mb": self.disk.disk_mb,
                "device": self.disk.device,
                "durability": self.disk.durability,
                "io_engine": self.disk.io_engine,
                "shared_fs": self.disk.shared_fs,
            },
            "network": {
                "mode": self.network.mode,
                "control_channel": self.network.control_channel,
            },
            "graphics": {
                "backend": self.graphics.backend,
                "render_node": self.graphics.render_node,
                "display": self.graphics.display,
                "resolution": self.graphics.resolution,
            },
            "boot": {
                "mode": self.boot.mode,
                "kernel": self.boot.kernel,
                "initrd": self.boot.initrd,
                "cmdline": self.boot.cmdline,
                "machine": self.boot.machine,
                "virtio_rng": self.boot.virtio_rng,
                "envd_inject": self.boot.envd_inject,
            },
            "decisions": [d.format_line() for d in self.decisions],
        }


# ---------------------------------------------------------------------------
# HostCapabilities probing (real QEMU/kernel/tool introspection, cached)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QemuCapabilities:
    """Capabilities parsed from a real ``qemu-system-*`` binary's ``help`` probes."""

    binary: str | None = None
    devices: frozenset[str] = frozenset()
    netdevs: frozenset[str] = frozenset()
    displays: frozenset[str] = frozenset()
    machines: frozenset[str] = frozenset()

    @property
    def has_slirp(self) -> bool:
        return "user" in self.netdevs

    @property
    def has_tap(self) -> bool:
        return "tap" in self.netdevs

    @property
    def has_virgl(self) -> bool:
        return (
            "virtio-gpu-gl-pci" in self.devices
            or "virtio-gpu-gl-device" in self.devices
        )

    @property
    def has_virtio_gpu(self) -> bool:
        return "virtio-gpu-pci" in self.devices or self.has_virgl

    @property
    def has_egl_headless(self) -> bool:
        return "egl-headless" in self.displays

    @property
    def has_vsock(self) -> bool:
        return "vhost-vsock-pci" in self.devices

    @property
    def has_balloon(self) -> bool:
        return "virtio-balloon-pci" in self.devices

    @property
    def has_virtiofs(self) -> bool:
        return "vhost-user-fs-pci" in self.devices

    @property
    def has_9p(self) -> bool:
        return "virtio-9p-pci" in self.devices

    @property
    def has_microvm(self) -> bool:
        return "microvm" in self.machines

    @property
    def has_q35(self) -> bool:
        return "q35" in self.machines

    @classmethod
    def probe(cls, binary: str | None) -> QemuCapabilities:
        """Probe a real QEMU binary's compiled devices, netdevs, displays, and machines."""
        if not binary:
            return cls()
        return cls(
            binary=binary,
            devices=cls._parse_quoted_names(cls._run_help(binary, "-device")),
            netdevs=cls._parse_netdevs(cls._run_help(binary, "-netdev")),
            displays=cls._parse_first_tokens(cls._run_help(binary, "-display")),
            machines=cls._parse_first_tokens(cls._run_help(binary, "-M")),
        )

    @staticmethod
    def _run_help(binary: str, flag: str) -> str:
        try:
            proc = subprocess.run(
                [binary, flag, "help"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            return f"{proc.stdout}\n{proc.stderr}"
        except (OSError, subprocess.TimeoutExpired):
            return ""

    @staticmethod
    def _parse_quoted_names(output: str) -> frozenset[str]:
        found: set[str] = set()
        for line in output.splitlines():
            line = line.strip()
            if line.startswith('name "'):
                end = line.find('"', 6)
                if end > 6:
                    found.add(line[6:end])
        return frozenset(found)

    @staticmethod
    def _parse_netdevs(output: str) -> frozenset[str]:
        found: set[str] = set()
        for line in output.splitlines():
            stripped = line.strip()
            if not stripped or stripped.endswith(":") or " " in stripped:
                continue
            found.add(stripped)
        return frozenset(found)

    @staticmethod
    def _parse_first_tokens(output: str) -> frozenset[str]:
        found: set[str] = set()
        for line in output.splitlines():
            stripped = line.strip()
            if (
                not stripped
                or stripped.endswith(":")
                or stripped.startswith("Available")
            ):
                continue
            token = stripped.split()[0]
            if token:
                found.add(token)
        return frozenset(found)


@dataclass(frozen=True)
class HostCapabilities:
    """Cached host hardware, kernel, and VMM capability snapshot."""

    os_name: str
    arch: str
    kernel: str
    cpu_count: int
    total_memory_mb: int
    numa_nodes: int
    has_kvm_rw: bool
    has_vhost_net: bool
    has_vhost_vsock: bool
    ksm_available: bool
    ksm_enabled: bool
    hugepages_free_mb: int
    render_nodes: tuple[str, ...]
    io_uring_supported: bool
    qemu: QemuCapabilities
    crosvm_bin: str | None
    firecracker_bin: str | None
    pasta_bin: str | None
    virtiofsd_bin: str | None
    musl_target_installed: bool

    _CACHE: ClassVar[dict[str, HostCapabilities]] = {}

    @classmethod
    def clear_cache(cls) -> None:
        """Clear cached host capability probes (useful after installing tools)."""
        cls._CACHE.clear()

    @classmethod
    def probe(
        cls,
        *,
        env_dir: str | Path | None = None,
        use_cache: bool = True,
    ) -> HostCapabilities:
        """Inspect host OS, kernel, memory/DRM/KVM features, and VMM binaries."""
        cache_key = str(Path(env_dir).expanduser().resolve()) if env_dir else ""
        if use_cache and cache_key in cls._CACHE:
            return cls._CACHE[cache_key]

        root = Path(env_dir).expanduser().resolve() if env_dir else None
        os_name = platform.system()
        arch = platform.machine().lower()
        kernel = platform.release()
        cpu_count = os.cpu_count() or 1
        total_memory_mb, hugepages_free_mb = cls._read_meminfo()
        numa_nodes = cls._count_numa_nodes()
        kvm_path = Path("/dev/kvm")
        has_kvm_rw = kvm_path.exists() and os.access(kvm_path, os.R_OK | os.W_OK)
        has_vhost_net = Path("/dev/vhost-net").exists() and os.access(
            "/dev/vhost-net", os.R_OK | os.W_OK
        )
        has_vhost_vsock = Path("/dev/vhost-vsock").exists() and os.access(
            "/dev/vhost-vsock", os.R_OK | os.W_OK
        )
        ksm_available, ksm_enabled = cls._probe_ksm()
        render_nodes = cls._probe_render_nodes()
        io_uring_supported = (
            cls._kernel_at_least(kernel, 5, 10) if os_name == "Linux" else False
        )

        qemu_name = (
            "qemu-system-aarch64"
            if arch in ("aarch64", "arm64")
            else "qemu-system-x86_64"
        )
        qemu_bin = cls._find_bin(qemu_name, root)
        qemu_caps = QemuCapabilities.probe(qemu_bin)
        crosvm_bin = cls._find_bin("crosvm", root)
        firecracker_bin = cls._find_bin("firecracker", root)
        pasta_bin = cls._find_bin("pasta", root) or cls._find_bin("passt", root)
        virtiofsd_bin = cls._find_bin("virtiofsd", root)
        if virtiofsd_bin is None:
            for fallback in ("/usr/libexec/virtiofsd", "/usr/lib/qemu/virtiofsd"):
                if Path(fallback).is_file() and os.access(fallback, os.X_OK):
                    virtiofsd_bin = fallback
                    break
        musl_target_installed = cls._probe_musl_target(arch)

        caps = cls(
            os_name=os_name,
            arch=arch,
            kernel=kernel,
            cpu_count=cpu_count,
            total_memory_mb=total_memory_mb,
            numa_nodes=numa_nodes,
            has_kvm_rw=has_kvm_rw,
            has_vhost_net=has_vhost_net,
            has_vhost_vsock=has_vhost_vsock,
            ksm_available=ksm_available,
            ksm_enabled=ksm_enabled,
            hugepages_free_mb=hugepages_free_mb,
            render_nodes=render_nodes,
            io_uring_supported=io_uring_supported,
            qemu=qemu_caps,
            crosvm_bin=crosvm_bin,
            firecracker_bin=firecracker_bin,
            pasta_bin=pasta_bin,
            virtiofsd_bin=virtiofsd_bin,
            musl_target_installed=musl_target_installed,
        )
        if use_cache:
            cls._CACHE[cache_key] = caps
        return caps

    @staticmethod
    def _find_bin(name: str, env_dir: Path | None) -> str | None:
        if env_dir is not None:
            local = env_dir / "runtimes" / "bin" / name
            if local.is_file() and os.access(local, os.X_OK):
                return str(local)
        return shutil.which(name)

    @staticmethod
    def _read_meminfo() -> tuple[int, int]:
        meminfo = Path("/proc/meminfo")
        if not meminfo.is_file():
            return 16384, 0
        total_kb = 0
        hp_free = 0
        hp_size_kb = 2048
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    total_kb = int(parts[1])
            elif line.startswith("HugePages_Free:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    hp_free = int(parts[1])
            elif line.startswith("Hugepagesize:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    hp_size_kb = int(parts[1])
        return max(1024, total_kb // 1024), (hp_free * hp_size_kb) // 1024

    @staticmethod
    def _count_numa_nodes() -> int:
        node_root = Path("/sys/devices/system/node")
        if not node_root.is_dir():
            return 1
        nodes = [
            p
            for p in node_root.iterdir()
            if p.is_dir() and p.name.startswith("node") and p.name[4:].isdigit()
        ]
        return max(1, len(nodes))

    @staticmethod
    def _probe_ksm() -> tuple[bool, bool]:
        run_file = Path("/sys/kernel/mm/ksm/run")
        if not run_file.is_file():
            return False, False
        try:
            enabled = run_file.read_text(encoding="utf-8").strip() == "1"
        except OSError:
            enabled = False
        return True, enabled

    @staticmethod
    def _probe_render_nodes() -> tuple[str, ...]:
        dri = Path("/dev/dri")
        if not dri.is_dir():
            return ()
        nodes = [
            str(p)
            for p in sorted(dri.glob("renderD*"))
            if os.access(p, os.R_OK | os.W_OK)
        ]
        return tuple(nodes)

    @staticmethod
    def _kernel_at_least(release: str, min_major: int, min_minor: int) -> bool:
        parts = release.split("-", 1)[0].split(".")
        try:
            return (int(parts[0]), int(parts[1])) >= (min_major, min_minor)
        except (IndexError, ValueError):
            return False

    @staticmethod
    def musl_target_triple(arch: str | None = None) -> str:
        """Return the Rust static musl target triple for ``arch``."""
        norm = (arch or platform.machine()).lower()
        if norm in ("aarch64", "arm64"):
            return "aarch64-unknown-linux-musl"
        return "x86_64-unknown-linux-musl"

    @classmethod
    def has_musl_target(cls, arch: str | None = None) -> bool:
        """Return ``True`` if the static Rust musl target is installed in ``rustup``."""
        return cls._probe_musl_target((arch or platform.machine()).lower())

    @classmethod
    def _probe_musl_target(cls, arch: str) -> bool:
        rustup = shutil.which("rustup")
        if rustup is None:
            return False
        triple = cls.musl_target_triple(arch)
        try:
            proc = subprocess.run(
                [rustup, "target", "list", "--installed"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            return proc.returncode == 0 and triple in proc.stdout.splitlines()
        except (OSError, subprocess.TimeoutExpired):
            return False


# ---------------------------------------------------------------------------
# TuningResolver: pure OOP 6-subsystem resolution with strict explicit errors
# ---------------------------------------------------------------------------


class TuningResolver:
    """Resolve ``ResourceSpec`` + ``TuningSpec`` + ``HostCapabilities`` into a ``LaunchPlan``."""

    DENSE_ENV_THRESHOLD: ClassVar[int] = 8
    DENSE_MEMORY_PRESSURE_THRESHOLD: ClassVar[float] = 0.5

    @classmethod
    def resolve_preset(
        cls,
        requested: PresetName,
        *,
        mode: EnvMode,
        num_envs_per_node: int,
        resources: ResourceSpec,
        host: HostCapabilities,
    ) -> tuple[ResolvedPreset, TuningDecision | None]:
        """Select a concrete preset from workload density (decoupled from GPU count)."""
        if requested != "auto":
            return requested, None
        if mode == "vector":
            return "low_latency", TuningDecision(
                subsystem="preset",
                field_name="preset",
                requested="auto",
                resolved="low_latency",
                reason="vectorized simulator workload favors low step latency",
            )
        mem_pressure = (
            num_envs_per_node * resources.memory_mb / max(1, host.total_memory_mb)
        )
        if (
            num_envs_per_node >= cls.DENSE_ENV_THRESHOLD
            or mem_pressure >= cls.DENSE_MEMORY_PRESSURE_THRESHOLD
        ):
            return "dense", TuningDecision(
                subsystem="preset",
                field_name="preset",
                requested="auto",
                resolved="dense",
                reason=(
                    f"session pool density (num_envs_per_node={num_envs_per_node}, "
                    f"mem_pressure={mem_pressure:.2f}) favors memory sharing"
                ),
            )
        return "low_latency", TuningDecision(
            subsystem="preset",
            field_name="preset",
            requested="auto",
            resolved="low_latency",
            reason=(
                f"low concurrency session pool (num_envs_per_node={num_envs_per_node}, "
                f"mem_pressure={mem_pressure:.2f})"
            ),
        )

    @classmethod
    def resolve(
        cls,
        *,
        resources: ResourceSpec,
        tuning: TuningSpec,
        runtime_name: str,
        mode: EnvMode,
        network_enabled: bool,
        num_envs_per_node: int,
        host: HostCapabilities,
        env_dir: Path | None = None,
        has_envd_binary: bool = False,
        has_snapshot: bool | None = False,
        has_kernel: bool | None = False,
        default_shm_mb: int | None = None,
        default_display: str = ":99",
        default_resolution: str = "1280x720x24",
    ) -> LaunchPlan:
        """Build a validated 6-subsystem :class:`LaunchPlan`.

        Raises:
            TuningUnavailableError: When any explicit non-``"auto"`` field is
                not supported by ``host`` or ``runtime_name``.
        """
        issues: list[TuningIssue] = []
        decisions: list[TuningDecision] = []
        bin_dir = (
            str(env_dir / "runtimes" / "bin")
            if env_dir is not None
            else "<dir>/runtimes/bin"
        )

        preset, preset_dec = cls.resolve_preset(
            tuning.preset,
            mode=mode,
            num_envs_per_node=num_envs_per_node,
            resources=resources,
            host=host,
        )
        if preset_dec is not None:
            decisions.append(preset_dec)

        compute = cls._resolve_compute(
            resources,
            tuning.compute,
            preset=preset,
            host=host,
            issues=issues,
            decisions=decisions,
        )
        memory = cls._resolve_memory(
            resources,
            tuning.memory,
            preset=preset,
            runtime_name=runtime_name,
            num_envs_per_node=num_envs_per_node,
            host=host,
            default_shm_mb=default_shm_mb,
            issues=issues,
            decisions=decisions,
        )
        disk = cls._resolve_disk(
            resources,
            tuning.disk,
            preset=preset,
            runtime_name=runtime_name,
            host=host,
            issues=issues,
            decisions=decisions,
        )
        network = cls._resolve_network(
            tuning.network,
            runtime_name=runtime_name,
            network_enabled=network_enabled,
            host=host,
            bin_dir=bin_dir,
            issues=issues,
            decisions=decisions,
        )
        graphics = cls._resolve_graphics(
            resources,
            tuning.graphics,
            runtime_name=runtime_name,
            host=host,
            bin_dir=bin_dir,
            default_display=default_display,
            default_resolution=default_resolution,
            issues=issues,
            decisions=decisions,
        )
        requires_pci = (
            graphics.backend != "none"
            or disk.device == "virtio_scsi"
            or disk.shared_fs in ("9p", "virtiofs")
        )
        eff_has_kernel: bool | None = True if tuning.boot.kernel else has_kernel
        boot = cls._resolve_boot(
            tuning.boot,
            preset=preset,
            runtime_name=runtime_name,
            host=host,
            has_envd_binary=has_envd_binary,
            has_snapshot=has_snapshot,
            has_kernel=eff_has_kernel,
            requires_pci=requires_pci,
            issues=issues,
            decisions=decisions,
        )

        if issues:
            raise TuningUnavailableError(tuple(issues))

        return LaunchPlan(
            preset=preset,
            compute=compute,
            memory=memory,
            disk=disk,
            network=network,
            graphics=graphics,
            boot=boot,
            decisions=tuple(decisions),
        )

    @staticmethod
    def _resolve_compute(
        resources: ResourceSpec,
        spec: ComputeTuning,
        *,
        preset: ResolvedPreset,
        host: HostCapabilities,
        issues: list[TuningIssue],
        decisions: list[TuningDecision],
    ) -> ComputePlan:
        if spec.cpu_model == "auto":
            if preset == "compat":
                cpu_model: Literal["host", "generic"] = "generic"
            elif host.has_kvm_rw:
                cpu_model = "host"
            else:
                cpu_model = "generic"
                decisions.append(
                    TuningDecision(
                        subsystem="compute",
                        field_name="cpu_model",
                        requested="auto",
                        resolved="generic",
                        reason="/dev/kvm unavailable for host CPU passthrough",
                    )
                )
        elif spec.cpu_model == "host":
            if not host.has_kvm_rw:
                issues.append(
                    TuningIssue(
                        subsystem="compute",
                        field_name="cpu_model",
                        requested="host",
                        reason="/dev/kvm is not accessible for host CPU passthrough",
                        hints=(
                            "Enable KVM and grant /dev/kvm rw access (e.g. add user to kvm group).",
                            "Or set tuning.compute.cpu_model: generic (or auto).",
                        ),
                    )
                )
            cpu_model = "host"
        else:
            cpu_model = "generic"

        if spec.pinning == "auto":
            if preset == "low_latency" and host.numa_nodes > 1:
                pinning: Literal["none", "numa", "exclusive"] = "numa"
            else:
                pinning = "none"
        elif spec.pinning == "numa":
            if host.numa_nodes < 2:
                issues.append(
                    TuningIssue(
                        subsystem="compute",
                        field_name="pinning",
                        requested="numa",
                        reason=f"Host exposes only {host.numa_nodes} NUMA node(s)",
                        hints=("Use tuning.compute.pinning: none (or auto).",),
                    )
                )
            pinning = "numa"
        else:
            pinning = spec.pinning

        return ComputePlan(
            cpu=resources.cpu,
            gpu=resources.gpu,
            cpu_model=cpu_model,
            pinning=pinning,
        )

    @staticmethod
    def _resolve_memory(
        resources: ResourceSpec,
        spec: MemoryTuning,
        *,
        preset: ResolvedPreset,
        runtime_name: str,
        num_envs_per_node: int,
        host: HostCapabilities,
        default_shm_mb: int | None = None,
        issues: list[TuningIssue],
        decisions: list[TuningDecision],
    ) -> MemoryPlan:
        fallback_shm = (
            default_shm_mb
            if default_shm_mb is not None
            else (512 if runtime_name == "lite_desktop" else 64)
        )
        shm_mb = spec.shm_mb if spec.shm_mb is not None else fallback_shm
        required_total_mb = resources.memory_mb * max(1, num_envs_per_node)

        if spec.backing == "auto":
            if preset == "dense":
                if host.ksm_enabled:
                    backing: Literal["standard", "ksm", "hugepages", "file_cow"] = "ksm"
                else:
                    backing = "standard"
                    if runtime_name in ("qemu", "crosvm"):
                        decisions.append(
                            TuningDecision(
                                subsystem="memory",
                                field_name="backing",
                                requested="auto",
                                resolved="standard",
                                reason=(
                                    "KSM is disabled (/sys/kernel/mm/ksm/run != 1)"
                                    if host.ksm_available
                                    else "KSM is unavailable on this kernel"
                                ),
                                hints=(
                                    "Enable KSM for dense VM page deduplication: "
                                    "echo 1 | sudo tee /sys/kernel/mm/ksm/run",
                                ),
                            )
                        )
            elif preset == "low_latency" and runtime_name in ("qemu", "crosvm"):
                if host.hugepages_free_mb >= required_total_mb:
                    backing = "hugepages"
                else:
                    backing = "standard"
                    decisions.append(
                        TuningDecision(
                            subsystem="memory",
                            field_name="backing",
                            requested="auto",
                            resolved="standard",
                            reason=(
                                f"free hugepages ({host.hugepages_free_mb} MiB) < "
                                f"pool need ({required_total_mb} MiB)"
                            ),
                            hints=(
                                "Pre-allocate 2 MiB hugepages via "
                                f"`sudo sysctl -w vm.nr_hugepages={max(1, required_total_mb // 2)}`",
                            ),
                        )
                    )
            else:
                backing = "standard"
        elif spec.backing == "ksm":
            if not host.ksm_enabled:
                issues.append(
                    TuningIssue(
                        subsystem="memory",
                        field_name="backing",
                        requested="ksm",
                        reason=(
                            "KSM is present but disabled (/sys/kernel/mm/ksm/run != 1)"
                            if host.ksm_available
                            else "/sys/kernel/mm/ksm/run not found on host kernel"
                        ),
                        hints=(
                            "Enable KSM: `echo 1 | sudo tee /sys/kernel/mm/ksm/run`.",
                            "Or set tuning.memory.backing: auto.",
                        ),
                    )
                )
            backing = "ksm"
        elif spec.backing == "hugepages":
            if host.hugepages_free_mb < resources.memory_mb:
                issues.append(
                    TuningIssue(
                        subsystem="memory",
                        field_name="backing",
                        requested="hugepages",
                        reason=(
                            f"Host has {host.hugepages_free_mb} MiB free hugepages, "
                            f"but instance requires {resources.memory_mb} MiB"
                        ),
                        hints=(
                            f"Allocate hugepages: `sudo sysctl -w vm.nr_hugepages={max(1, required_total_mb // 2)}`.",
                            "Or set tuning.memory.backing: auto.",
                        ),
                    )
                )
            backing = "hugepages"
        else:
            backing = spec.backing

        if spec.balloon == "auto":
            if preset == "dense" and runtime_name == "qemu":
                if host.qemu.binary is None or host.qemu.has_balloon:
                    balloon: Literal["none", "free_page_reporting"] = (
                        "free_page_reporting"
                    )
                else:
                    balloon = "none"
                    decisions.append(
                        TuningDecision(
                            subsystem="memory",
                            field_name="balloon",
                            requested="auto",
                            resolved="none",
                            reason="QEMU binary lacks virtio-balloon-pci device",
                        )
                    )
            else:
                balloon = "none"
        elif spec.balloon == "free_page_reporting":
            if (
                runtime_name == "qemu"
                and host.qemu.binary
                and not host.qemu.has_balloon
            ):
                issues.append(
                    TuningIssue(
                        subsystem="memory",
                        field_name="balloon",
                        requested="free_page_reporting",
                        reason="QEMU binary does not support virtio-balloon-pci",
                        hints=(
                            "Install a QEMU build with virtio-balloon support or set tuning.memory.balloon: none.",
                        ),
                    )
                )
            balloon = "free_page_reporting"
        else:
            balloon = "none"

        return MemoryPlan(
            memory_mb=resources.memory_mb,
            shm_mb=shm_mb,
            backing=backing,
            balloon=balloon,
        )

    @staticmethod
    def _resolve_disk(
        resources: ResourceSpec,
        spec: DiskTuning,
        *,
        preset: ResolvedPreset,
        runtime_name: str,
        host: HostCapabilities,
        issues: list[TuningIssue],
        decisions: list[TuningDecision],
    ) -> DiskPlan:
        device: Literal["virtio_blk", "virtio_scsi"] = (
            "virtio_blk" if spec.device == "auto" else spec.device
        )
        durability: Literal["ephemeral", "persistent"] = (
            "ephemeral" if spec.durability == "auto" else spec.durability
        )

        if spec.io_engine == "auto":
            if preset == "compat":
                io_engine: Literal["io_uring", "native", "threads"] = "threads"
            elif host.io_uring_supported:
                io_engine = "io_uring"
            else:
                io_engine = "threads"
                decisions.append(
                    TuningDecision(
                        subsystem="disk",
                        field_name="io_engine",
                        requested="auto",
                        resolved="threads",
                        reason=f"kernel {host.kernel} lacks io_uring (>= 5.10 required)",
                    )
                )
        elif spec.io_engine == "io_uring":
            if not host.io_uring_supported:
                issues.append(
                    TuningIssue(
                        subsystem="disk",
                        field_name="io_engine",
                        requested="io_uring",
                        reason=f"Host kernel {host.kernel} does not support io_uring (>= 5.10 required)",
                        hints=(
                            "Upgrade to Linux >= 5.10 or set tuning.disk.io_engine: threads (or auto).",
                        ),
                    )
                )
            io_engine = "io_uring"
        else:
            io_engine = spec.io_engine

        if spec.shared_fs == "auto":
            shared_fs: Literal["none", "virtiofs", "9p"] = "none"
        elif spec.shared_fs == "virtiofs":
            if host.virtiofsd_bin is None or (
                runtime_name == "qemu"
                and host.qemu.binary
                and not host.qemu.has_virtiofs
            ):
                issues.append(
                    TuningIssue(
                        subsystem="disk",
                        field_name="shared_fs",
                        requested="virtiofs",
                        reason="virtiofsd binary or QEMU vhost-user-fs-pci support not found",
                        hints=(
                            "Install `virtiofsd` (e.g. `apt install virtiofsd`).",
                            "Or switch to tuning.disk.shared_fs: 9p (or none).",
                        ),
                    )
                )
            shared_fs = "virtiofs"
        elif spec.shared_fs == "9p":
            if runtime_name == "qemu" and host.qemu.binary and not host.qemu.has_9p:
                issues.append(
                    TuningIssue(
                        subsystem="disk",
                        field_name="shared_fs",
                        requested="9p",
                        reason="QEMU binary was built without virtio-9p-pci support",
                        hints=(
                            "Install `virtiofsd` and use tuning.disk.shared_fs: virtiofs, or set shared_fs: none.",
                        ),
                    )
                )
            shared_fs = "9p"
        else:
            shared_fs = "none"

        return DiskPlan(
            disk_mb=resources.disk_mb,
            device=device,
            durability=durability,
            io_engine=io_engine,
            shared_fs=shared_fs,
        )

    @staticmethod
    def _resolve_network(
        spec: NetworkTuning,
        *,
        runtime_name: str,
        network_enabled: bool,
        host: HostCapabilities,
        bin_dir: str,
        issues: list[TuningIssue],
        decisions: list[TuningDecision],
    ) -> NetworkPlan:
        if spec.mode == "auto":
            if not network_enabled:
                net_mode: Literal["none", "user", "pasta", "tap", "vhost_net"] = "none"
            elif runtime_name == "qemu":
                if host.pasta_bin is not None:
                    net_mode = "pasta"
                elif host.qemu.binary is None or host.qemu.has_slirp:
                    net_mode = "user"
                else:
                    net_mode = "none"
                    decisions.append(
                        TuningDecision(
                            subsystem="network",
                            field_name="mode",
                            requested="auto",
                            resolved="none",
                            reason="QEMU lacks SLIRP (`user`) netdev and `pasta` is not installed",
                            hints=(
                                "Install `passt` (`apt install passt`) for rootless VM networking, "
                                f"or place a SLIRP-enabled QEMU build in {bin_dir}.",
                            ),
                        )
                    )
            else:
                net_mode = "user"
        elif spec.mode == "user":
            if runtime_name == "qemu" and host.qemu.binary and not host.qemu.has_slirp:
                issues.append(
                    TuningIssue(
                        subsystem="network",
                        field_name="mode",
                        requested="user",
                        reason="Installed QEMU binary was built without SLIRP (`-netdev user`) support",
                        hints=(
                            "Install `passt` (`apt install passt`) and set tuning.network.mode: pasta.",
                            "Or install distro libslirp/qemu-system-modules-extra.",
                            f"Or place a SLIRP-enabled QEMU binary in {bin_dir}.",
                        ),
                    )
                )
            net_mode = "user"
        elif spec.mode == "pasta":
            if host.pasta_bin is None:
                issues.append(
                    TuningIssue(
                        subsystem="network",
                        field_name="mode",
                        requested="pasta",
                        reason="`pasta` / `passt` binary not found in PATH or <dir>/runtimes/bin",
                        hints=(
                            "Install `passt` (e.g. `apt install passt` or `dnf install passt`).",
                            "Or set tuning.network.mode: user (or none).",
                        ),
                    )
                )
            net_mode = "pasta"
        elif spec.mode == "vhost_net":
            if not host.has_vhost_net:
                issues.append(
                    TuningIssue(
                        subsystem="network",
                        field_name="mode",
                        requested="vhost_net",
                        reason="/dev/vhost-net is missing or not readable/writable",
                        hints=(
                            "Load kernel module `sudo modprobe vhost_net` and grant rw access.",
                            "Or switch to tuning.network.mode: pasta (or user).",
                        ),
                    )
                )
            net_mode = "vhost_net"
        else:
            net_mode = spec.mode

        if spec.control_channel == "auto":
            if runtime_name in ("qemu", "crosvm", "firecracker"):
                channel: Literal["vsock", "uds", "http"] = "vsock"
            elif runtime_name in ("k8s", "remote", "cloud"):
                channel = "http"
            else:
                channel = "uds"
        elif spec.control_channel == "vsock":
            if runtime_name == "qemu" and host.qemu.binary and not host.qemu.has_vsock:
                issues.append(
                    TuningIssue(
                        subsystem="network",
                        field_name="control_channel",
                        requested="vsock",
                        reason="QEMU binary lacks vhost-vsock-pci device",
                        hints=(
                            f"Use a QEMU build with vhost-vsock support in {bin_dir} or switch runtime to firecracker.",
                        ),
                    )
                )
            channel = "vsock"
        else:
            channel = spec.control_channel

        return NetworkPlan(mode=net_mode, control_channel=channel)

    @staticmethod
    def _resolve_graphics(
        resources: ResourceSpec,
        spec: GraphicsTuning,
        *,
        runtime_name: str,
        host: HostCapabilities,
        bin_dir: str,
        default_display: str = ":99",
        default_resolution: str = "1280x720x24",
        issues: list[TuningIssue],
        decisions: list[TuningDecision],
    ) -> GraphicsPlan:
        display = spec.display or default_display
        resolution = spec.resolution or default_resolution
        render_node = spec.render_node or (
            host.render_nodes[0] if host.render_nodes else None
        )

        if spec.backend == "auto":
            if runtime_name == "lite_desktop":
                backend: Literal["none", "software", "virgl", "vulkan", "egl"] = (
                    "software"
                )
            elif runtime_name == "qemu" and resources.gpu > 0:
                if (
                    host.render_nodes
                    and (host.qemu.binary is None or host.qemu.has_virgl)
                    and (host.qemu.binary is None or host.qemu.has_egl_headless)
                ):
                    backend = "virgl"
                else:
                    backend = "software"
                    decisions.append(
                        TuningDecision(
                            subsystem="graphics",
                            field_name="backend",
                            requested="auto",
                            resolved="software",
                            reason="host lacks DRM render node or QEMU virtio-gpu-gl/egl-headless",
                            hints=(
                                "Install `qemu-system-gui` / virglrenderer and expose /dev/dri/renderD*, "
                                f"or place a GL-enabled QEMU build in {bin_dir}.",
                            ),
                        )
                    )
            else:
                backend = "none"
        elif spec.backend in ("virgl", "egl", "vulkan"):
            missing_reasons: list[str] = []
            if spec.render_node is not None:
                has_render_node = spec.render_node in host.render_nodes or (
                    Path(spec.render_node).exists()
                    and os.access(spec.render_node, os.R_OK | os.W_OK)
                )
            else:
                has_render_node = bool(host.render_nodes)
            if not has_render_node:
                missing_reasons.append(
                    "no writable DRM render node (/dev/dri/renderD*)"
                )
            if runtime_name == "qemu" and host.qemu.binary:
                if spec.backend == "virgl" and not host.qemu.has_virgl:
                    missing_reasons.append("QEMU lacks virtio-gpu-gl-pci")
                if not host.qemu.has_egl_headless:
                    missing_reasons.append("QEMU lacks egl-headless display backend")
            if missing_reasons:
                issues.append(
                    TuningIssue(
                        subsystem="graphics",
                        field_name="backend",
                        requested=spec.backend,
                        reason="; ".join(missing_reasons),
                        hints=(
                            "Install distro QEMU GUI/GL module (e.g. `apt install qemu-system-gui libvirglrenderer1`).",
                            "Or fall back to tuning.graphics.backend: software (or runtime: lite_desktop).",
                            f"Or place a virgl/egl-enabled QEMU binary in {bin_dir}.",
                        ),
                    )
                )
            backend = spec.backend
        else:
            backend = spec.backend

        return GraphicsPlan(
            backend=backend,
            render_node=render_node,
            display=display,
            resolution=resolution,
        )

    @staticmethod
    def _resolve_boot(
        spec: BootTuning,
        *,
        preset: ResolvedPreset,
        runtime_name: str,
        host: HostCapabilities,
        has_envd_binary: bool,
        has_snapshot: bool | None,
        has_kernel: bool | None,
        requires_pci: bool = False,
        issues: list[TuningIssue],
        decisions: list[TuningDecision],
    ) -> BootPlan:
        if spec.mode == "auto":
            if has_snapshot is True:
                boot_mode: Literal["direct_kernel", "snapshot", "firmware"] = "snapshot"
            elif has_kernel is True or runtime_name == "firecracker":
                boot_mode = "direct_kernel"
            else:
                boot_mode = "firmware"
        elif spec.mode == "direct_kernel":
            if has_kernel is False:
                issues.append(
                    TuningIssue(
                        subsystem="boot",
                        field_name="mode",
                        requested="direct_kernel",
                        reason="direct_kernel boot requires a kernel path (tuning.boot.kernel or task['kernel'])",
                        hints=(
                            "Set tuning.boot.kernel: /path/to/vmlinux (or bzImage).",
                            "Or set tuning.boot.mode: firmware (or auto).",
                        ),
                    )
                )
            boot_mode = "direct_kernel"
        elif spec.mode == "snapshot":
            if has_snapshot is False:
                issues.append(
                    TuningIssue(
                        subsystem="boot",
                        field_name="mode",
                        requested="snapshot",
                        reason="snapshot boot requested but no snapshot_path was supplied",
                        hints=(
                            "Provide task['snapshot_path'] or create a snapshot first.",
                            "Or set tuning.boot.mode: auto.",
                        ),
                    )
                )
            boot_mode = "snapshot"
        else:
            boot_mode = "firmware"

        if spec.machine == "auto":
            if (
                runtime_name == "qemu"
                and boot_mode == "direct_kernel"
                and not requires_pci
                and preset != "compat"
                and (host.qemu.binary is None or host.qemu.has_microvm)
            ):
                machine: Literal["microvm", "q35"] = "microvm"
            else:
                machine = "q35"
        elif spec.machine == "microvm":
            if (
                runtime_name == "qemu"
                and host.qemu.binary
                and not host.qemu.has_microvm
            ):
                issues.append(
                    TuningIssue(
                        subsystem="boot",
                        field_name="machine",
                        requested="microvm",
                        reason="QEMU binary does not support `-M microvm`",
                        hints=("Use tuning.boot.machine: q35 (or auto).",),
                    )
                )
            elif runtime_name == "qemu" and requires_pci:
                issues.append(
                    TuningIssue(
                        subsystem="boot",
                        field_name="machine",
                        requested="microvm",
                        reason=(
                            "QEMU `-M microvm` has no PCI bus and cannot combine with "
                            "graphics, virtio_scsi, 9p, or virtiofs devices"
                        ),
                        hints=(
                            "Use tuning.boot.machine: q35 (or auto) when graphics or PCI storage/fs devices are enabled.",
                        ),
                    )
                )
            machine = "microvm"
        else:
            machine = "q35"

        if spec.envd_inject == "auto":
            if runtime_name not in ("qemu", "crosvm", "firecracker"):
                envd_inject: Literal[
                    "none", "initramfs", "seed_iso", "preinstalled"
                ] = "none"
            elif not has_envd_binary:
                envd_inject = "preinstalled"
                decisions.append(
                    TuningDecision(
                        subsystem="boot",
                        field_name="envd_inject",
                        requested="auto",
                        resolved="preinstalled",
                        reason="no host rlinf-envd binary found; assuming VM image preinstalls rlinf-envd",
                        hints=(
                            "Run `rlinf env install` with cargo/musl to enable zero-edit VM envd injection.",
                        ),
                    )
                )
            elif boot_mode == "direct_kernel":
                envd_inject = "initramfs"
            else:
                envd_inject = "seed_iso"
        elif spec.envd_inject in ("initramfs", "seed_iso"):
            if not has_envd_binary:
                issues.append(
                    TuningIssue(
                        subsystem="boot",
                        field_name="envd_inject",
                        requested=spec.envd_inject,
                        reason=(
                            f"boot.envd_inject={spec.envd_inject!r} requires a host "
                            "rlinf-envd binary to inject"
                        ),
                        hints=(
                            "Build rlinf-envd via `rlinf env install` or pass envd_binary to EnvPool.",
                            "Or set tuning.boot.envd_inject: preinstalled (or auto).",
                        ),
                    )
                )
            if spec.envd_inject == "initramfs" and boot_mode != "direct_kernel":
                issues.append(
                    TuningIssue(
                        subsystem="boot",
                        field_name="envd_inject",
                        requested="initramfs",
                        reason="initramfs injection requires direct_kernel boot (with a host kernel)",
                        hints=(
                            "Provide tuning.boot.kernel for direct_kernel boot, "
                            "or use tuning.boot.envd_inject: seed_iso for firmware qcow2 images.",
                        ),
                    )
                )
            envd_inject = spec.envd_inject
        else:
            envd_inject = spec.envd_inject

        default_cmdline = (
            "console=ttyS0 root=/dev/vda rw quiet"
            if runtime_name != "firecracker"
            else "console=ttyS0 reboot=k panic=1 pci=off"
        )
        return BootPlan(
            mode=boot_mode,
            kernel=spec.kernel,
            initrd=spec.initrd,
            cmdline=spec.cmdline or default_cmdline,
            machine=machine,
            virtio_rng=True if spec.virtio_rng is None else spec.virtio_rng,
            envd_inject=envd_inject,
        )


__all__ = [
    "BootPlan",
    "BootTuning",
    "ComputePlan",
    "ComputeTuning",
    "DiskPlan",
    "DiskTuning",
    "GraphicsPlan",
    "GraphicsTuning",
    "HostCapabilities",
    "LaunchPlan",
    "MemoryPlan",
    "MemoryTuning",
    "NetworkPlan",
    "NetworkTuning",
    "QemuCapabilities",
    "TuningDecision",
    "TuningIssue",
    "TuningResolver",
    "TuningSpec",
    "TuningUnavailableError",
]

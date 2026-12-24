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

"""Read-only host hardware, NUMA topology, and graphics capability probing."""

from __future__ import annotations

import ctypes.util
import os
import platform
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

# PCI class/subclass prefixes (bits 23..8) for hardware graphics controllers:
# 0x0300 = VGA compatible controller, 0x0302 = 3D controller.
# Compute-only accelerators use 0x0380 (Display: Other, e.g. AMD CDNA) or
# 0x1200 (Processing accelerator, e.g. Ascend NPU) and lack hardware rasterization.
_HARDWARE_GRAPHICS_PCI_SUBCLASSES: frozenset[int] = frozenset({0x0300, 0x0302})

_VULKAN_ICD_DIRS: tuple[Path, ...] = (
    Path("/usr/share/vulkan/icd.d"),
    Path("/etc/vulkan/icd.d"),
)

_OSMESA_FALLBACK_GLOBS: tuple[str, ...] = (
    "/usr/lib/x86_64-linux-gnu/libOSMesa.so*",
    "/usr/lib/aarch64-linux-gnu/libOSMesa.so*",
    "/usr/lib64/libOSMesa.so*",
    "/usr/lib/libOSMesa.so*",
)


@dataclass(frozen=True)
class HostCapabilities:
    """Cached snapshot of local host CPU, NUMA, memory, KVM, and graphics capabilities.

    Collected passively from OS virtual filesystems and device nodes without
    initializing accelerator contexts or spawning helper processes.
    """

    os_name: str
    arch: str
    kernel: str
    cpu_count: int
    available_cpus: tuple[int, ...]
    numa_cpus: tuple[tuple[int, ...], ...]
    total_memory_mb: int
    has_kvm_rw: bool
    render_nodes: tuple[str, ...]
    has_hardware_graphics: bool
    software_vulkan_icd: str | None
    has_osmesa: bool
    default_shader_cache_dir: str

    _CACHE: ClassVar[dict[str, HostCapabilities]] = {}

    @property
    def numa_nodes(self) -> int:
        """Number of NUMA nodes intersecting this process's available CPUs."""
        return max(1, len(self.numa_cpus))

    @classmethod
    def clear_cache(cls) -> None:
        """Clear cached host capability probes."""
        cls._CACHE.clear()

    @classmethod
    def probe(
        cls,
        *,
        env_dir: str | Path | None = None,
        use_cache: bool = True,
    ) -> HostCapabilities:
        """Inspect local OS, CPU affinity, NUMA topology, memory, KVM, and graphics."""
        root = Path(env_dir).expanduser().resolve() if env_dir else None
        cache_key = str(root) if root is not None else ""
        if use_cache and cache_key in cls._CACHE:
            return cls._CACHE[cache_key]

        os_name = platform.system()
        arch = platform.machine().lower()
        kernel = platform.release()
        cpu_count = os.cpu_count() or 1
        available_cpus = cls._read_available_cpus(cpu_count)
        numa_cpus = cls._probe_numa_cpus(available_cpus)
        total_memory_mb = cls._read_total_memory_mb()
        kvm_path = Path("/dev/kvm")
        has_kvm_rw = kvm_path.exists() and os.access(kvm_path, os.R_OK | os.W_OK)
        render_nodes = cls._probe_render_nodes()
        has_hardware_graphics = cls._probe_has_hardware_graphics(os_name, render_nodes)
        software_vulkan_icd = cls._probe_software_vulkan_icd(arch)
        has_osmesa = cls._probe_osmesa()
        default_shader_cache_dir = cls._resolve_shader_cache_dir(root)

        caps = cls(
            os_name=os_name,
            arch=arch,
            kernel=kernel,
            cpu_count=cpu_count,
            available_cpus=available_cpus,
            numa_cpus=numa_cpus,
            total_memory_mb=total_memory_mb,
            has_kvm_rw=has_kvm_rw,
            render_nodes=render_nodes,
            has_hardware_graphics=has_hardware_graphics,
            software_vulkan_icd=software_vulkan_icd,
            has_osmesa=has_osmesa,
            default_shader_cache_dir=default_shader_cache_dir,
        )
        if use_cache:
            cls._CACHE[cache_key] = caps
        return caps

    @staticmethod
    def _read_available_cpus(cpu_count: int) -> tuple[int, ...]:
        get_affinity = getattr(os, "sched_getaffinity", None)
        if callable(get_affinity):
            try:
                cpus = sorted(int(c) for c in get_affinity(0))
                if cpus:
                    return tuple(cpus)
            except OSError:
                pass
        return tuple(range(max(1, cpu_count)))

    @staticmethod
    def parse_cpu_list(text: str) -> tuple[int, ...]:
        """Parse a Linux kernel cpulist string such as ``'0-23,48-71'``."""
        cpus: list[int] = []
        for token in text.strip().split(","):
            part = token.strip()
            if not part:
                continue
            if "-" in part:
                bounds = part.split("-", 1)
                try:
                    start = int(bounds[0])
                    end = int(bounds[1])
                except ValueError:
                    continue
                if end >= start >= 0:
                    cpus.extend(range(start, end + 1))
            else:
                try:
                    idx = int(part)
                except ValueError:
                    continue
                if idx >= 0:
                    cpus.append(idx)
        return tuple(sorted(set(cpus)))

    @classmethod
    def _probe_numa_cpus(
        cls,
        available_cpus: tuple[int, ...],
        *,
        node_root: Path = Path("/sys/devices/system/node"),
    ) -> tuple[tuple[int, ...], ...]:
        if not node_root.is_dir():
            return (available_cpus,)
        avail_set = set(available_cpus)
        node_dirs = sorted(
            (
                (int(p.name[4:]), p)
                for p in node_root.iterdir()
                if p.is_dir() and p.name.startswith("node") and p.name[4:].isdigit()
            ),
            key=lambda item: item[0],
        )
        grouped: list[tuple[int, ...]] = []
        for _, node_dir in node_dirs:
            cpulist_file = node_dir / "cpulist"
            if not cpulist_file.is_file():
                continue
            try:
                raw = cpulist_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            node_cpus = tuple(c for c in cls.parse_cpu_list(raw) if c in avail_set)
            if node_cpus:
                grouped.append(node_cpus)
        return tuple(grouped) if grouped else (available_cpus,)

    @staticmethod
    def _read_total_memory_mb(meminfo: Path = Path("/proc/meminfo")) -> int:
        if not meminfo.is_file():
            return 16384
        total_kb = 0
        try:
            content = meminfo.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return 16384
        for line in content.splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    total_kb = int(parts[1])
                break
        return max(1024, total_kb // 1024)

    @staticmethod
    def _probe_render_nodes(dri: Path = Path("/dev/dri")) -> tuple[str, ...]:
        if not dri.is_dir():
            return ()
        nodes = [
            str(p)
            for p in sorted(dri.glob("renderD*"))
            if os.access(p, os.R_OK | os.W_OK)
        ]
        return tuple(nodes)

    @classmethod
    def _probe_has_hardware_graphics(
        cls,
        os_name: str,
        render_nodes: tuple[str, ...],
        *,
        dev_root: Path = Path("/dev"),
        drm_sys_root: Path = Path("/sys/class/drm"),
    ) -> bool:
        if os_name == "Darwin":
            return True

        # NVIDIA GPU containers with `--gpus all` often mount `/dev/nvidia*`
        # without bind-mounting `/dev/dri/renderD*`, yet support hardware EGL/Vulkan.
        nvidiactl = dev_root / "nvidiactl"
        if nvidiactl.exists() and os.access(nvidiactl, os.R_OK | os.W_OK):
            for dev in dev_root.glob("nvidia[0-9]*"):
                if dev.name[6:].isdigit() and os.access(dev, os.R_OK | os.W_OK):
                    return True

        for node_path in render_nodes:
            node_name = Path(node_path).name
            class_file = drm_sys_root / node_name / "device" / "class"
            if not class_file.is_file():
                continue
            try:
                pci_class = int(class_file.read_text(encoding="utf-8").strip(), 16)
            except (OSError, ValueError):
                continue
            if (pci_class >> 8) in _HARDWARE_GRAPHICS_PCI_SUBCLASSES:
                return True
        return False

    @staticmethod
    def _probe_software_vulkan_icd(
        arch: str,
        *,
        icd_dirs: tuple[Path, ...] = _VULKAN_ICD_DIRS,
    ) -> str | None:
        arch_aliases = (arch,)
        if arch in ("aarch64", "arm64"):
            arch_aliases = ("aarch64", "arm64")
        elif arch in ("x86_64", "amd64"):
            arch_aliases = ("x86_64", "amd64")

        for icd_dir in icd_dirs:
            if not icd_dir.is_dir():
                continue
            for alias in arch_aliases:
                candidate = icd_dir / f"lvp_icd.{alias}.json"
                if candidate.is_file():
                    return str(candidate)
            for candidate in sorted(icd_dir.glob("lvp_icd*.json")):
                if candidate.is_file():
                    return str(candidate)
        return None

    @staticmethod
    def _probe_osmesa() -> bool:
        if ctypes.util.find_library("OSMesa") is not None:
            return True
        for pattern in _OSMESA_FALLBACK_GLOBS:
            parent = Path(pattern).parent
            if parent.is_dir() and any(parent.glob(Path(pattern).name)):
                return True
        return False

    @staticmethod
    def _resolve_shader_cache_dir(env_dir: Path | None) -> str:
        if env_dir is not None:
            return str(env_dir / "cache" / "mesa_shader_cache")
        user_tag = os.environ.get("USER") or (
            str(os.getuid()) if os.name == "posix" else "default"
        )
        return str(Path(tempfile.gettempdir()) / f"rlinf_mesa_shader_cache_{user_tag}")

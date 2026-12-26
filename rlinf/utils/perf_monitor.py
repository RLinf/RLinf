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

"""Lightweight process memory and CPU sampling for performance diagnostics."""

from __future__ import annotations

import os
import time

_PROC_ROOT = "/proc"


def _torch_platform():
    from rlinf.scheduler import Worker

    return Worker.torch_platform


def _read_stat(pid: int) -> tuple[int, int, int, int] | None:
    """Return ``(ppid, rss_pages, utime_ticks, stime_ticks)`` for one pid."""
    try:
        with open(f"{_PROC_ROOT}/{pid}/stat", encoding="ascii") as stat_file:
            stat = stat_file.read()
    except OSError:
        return None
    fields = stat.rsplit(")", 1)
    if len(fields) != 2:
        return None
    parts = fields[1].split()
    if len(parts) < 22:
        return None
    return int(parts[1]), int(parts[21]), int(parts[11]), int(parts[12])


def _process_tree_stats(root_pid: int) -> tuple[int, int]:
    """Return ``(rss_pages, cpu_ticks)`` for ``root_pid`` and its descendants."""
    try:
        entries = os.listdir(_PROC_ROOT)
    except OSError:
        return 0, 0
    children: dict[int, list[int]] = {}
    values: dict[int, tuple[int, int, int]] = {}
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        stat = _read_stat(pid)
        if stat is None:
            continue
        ppid, rss_pages, utime_ticks, stime_ticks = stat
        children.setdefault(ppid, []).append(pid)
        values[pid] = (rss_pages, utime_ticks, stime_ticks)
    selected: set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in selected:
            continue
        selected.add(pid)
        stack.extend(children.get(pid, ()))
    rss_pages = sum(values[pid][0] for pid in selected if pid in values)
    cpu_ticks = sum(
        values[pid][1] + values[pid][2] for pid in selected if pid in values
    )
    return rss_pages, cpu_ticks


def collect_process_tree_rss_gb(root_pid: int | None = None) -> float | None:
    """Return the resident memory of this process tree in GiB.

    Args:
        root_pid: Process to start from; defaults to the current process.
    """
    if not os.path.isdir(_PROC_ROOT):
        return None
    rss_pages, _ = _process_tree_stats(os.getpid() if root_pid is None else root_pid)
    if rss_pages <= 0:
        return None
    return rss_pages * os.sysconf("SC_PAGE_SIZE") / 2**30


def collect_cpu_time_s(include_children: bool = False) -> float:
    """Return CPU seconds consumed by this process.

    Args:
        include_children: Also count descendant processes, whose simulation and
            rendering work belongs to an env worker's step time.
    """
    if not include_children or not os.path.isdir(_PROC_ROOT):
        return time.process_time()
    _, cpu_ticks = _process_tree_stats(os.getpid())
    return cpu_ticks / os.sysconf("SC_CLK_TCK")


def reset_peak_memory_stats() -> None:
    """Reset the accelerator allocator's peak counters for the current device."""
    platform = _torch_platform()
    if platform is None:
        return
    reset = getattr(platform, "reset_peak_memory_stats", None)
    if callable(reset):
        reset()


class ProcessStepMonitor:
    """Measure CPU time, average cores, and memory for one worker step.

    Args:
        cpu_prefix: Prefix applied to the ``cpu_time_s`` and ``cpu_cores`` keys.
        memory_prefix: When set, reset the allocator peak and record memory
            metrics under this prefix.
        include_children: Count descendant processes in CPU time, as needed for
            an env worker's simulator and rendering children.
        include_rss: Record process-tree RSS under ``<cpu_prefix>cpu_rss_gb``.
    """

    def __init__(
        self,
        *,
        cpu_prefix: str = "",
        memory_prefix: str | None = None,
        include_children: bool = False,
        include_rss: bool = False,
    ) -> None:
        if memory_prefix is not None and include_rss:
            raise ValueError(
                "include_rss is redundant when memory_prefix is set: "
                "collect_memory_metrics already records cpu_rss_gb"
            )
        self._cpu_prefix = cpu_prefix
        self._memory_prefix = memory_prefix
        self._include_children = include_children
        self._include_rss = include_rss
        self._cpu_start = 0.0
        self._wall_start = 0.0
        self._started = False
        self._finished = False

    def start(self) -> "ProcessStepMonitor":
        """Capture the starting counters for the step."""
        if self._started:
            raise RuntimeError("ProcessStepMonitor.start() called more than once")
        if self._memory_prefix is not None:
            reset_peak_memory_stats()
        self._cpu_start = collect_cpu_time_s(self._include_children)
        self._wall_start = time.perf_counter()
        self._started = True
        return self

    def finish(self) -> dict[str, float]:
        """Return the metrics collected since :meth:`start`."""
        if not self._started:
            raise RuntimeError("ProcessStepMonitor.finish() called before start()")
        if self._finished:
            raise RuntimeError("ProcessStepMonitor.finish() called more than once")
        self._finished = True
        wall_s = max(time.perf_counter() - self._wall_start, 1e-9)
        cpu_s = collect_cpu_time_s(self._include_children) - self._cpu_start
        metrics = (
            collect_memory_metrics(self._memory_prefix)
            if self._memory_prefix is not None
            else {}
        )
        if self._include_rss:
            rss_gb = collect_process_tree_rss_gb()
            if rss_gb is not None:
                metrics[f"{self._cpu_prefix}cpu_rss_gb"] = rss_gb
        metrics[f"{self._cpu_prefix}cpu_time_s"] = cpu_s
        metrics[f"{self._cpu_prefix}cpu_cores"] = cpu_s / wall_s
        return metrics


def collect_memory_metrics(prefix: str = "") -> dict[str, float]:
    """Return CPU RSS and accelerator allocator memory for the current process.

    Args:
        prefix: Prefix applied to every returned metric key.

    Returns:
        Values in GiB for each quantity the running platform exposes.
    """
    metrics: dict[str, float] = {}
    rss_gb = collect_process_tree_rss_gb()
    if rss_gb is not None:
        metrics[f"{prefix}cpu_rss_gb"] = rss_gb
    platform = _torch_platform()
    if platform is not None:
        for key, attribute in (
            ("allocated_gb", "memory_allocated"),
            ("reserved_gb", "memory_reserved"),
            ("peak_gb", "max_memory_allocated"),
        ):
            getter = getattr(platform, attribute, None)
            if callable(getter):
                metrics[f"{prefix}{key}"] = float(getter()) / 2**30
    return metrics

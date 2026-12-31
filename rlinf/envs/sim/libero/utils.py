# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utils for evaluating policies in LIBERO simulation environments."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Union
from uuid import uuid4

import numpy as np

from rlinf.utils.logging import get_logger

if TYPE_CHECKING:
    from libero.libero.benchmark import Benchmark


def get_libero_type() -> str:
    """
    Returns the type of LIBERO, which can be "standard", "pro", or "plus".
    """
    return os.environ.get("LIBERO_TYPE", "standard").lower()


libero_type = get_libero_type()


def _libero_candidate_base_packages() -> tuple[str, ...]:
    current_type = get_libero_type()
    if current_type in ("pro", "plus"):
        variant = f"libero{current_type}"
        return (f"{variant}.{variant}", "libero.libero")
    return ("libero.libero", "liberopro.liberopro", "liberoplus.liberoplus")


def _atomic_write_libero_config(
    cfg_path: Path,
    installed_root: str,
    *,
    default_paths: dict[str, str] | None = None,
) -> None:
    """Atomically write LIBERO's ``config.yaml`` using a temp file and ``os.replace``."""
    import yaml

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    paths = (
        dict(default_paths)
        if default_paths is not None
        else {
            "benchmark_root": installed_root,
            "bddl_files": os.path.join(installed_root, "bddl_files"),
            "init_states": os.path.join(installed_root, "init_files"),
            "datasets": os.path.join(installed_root, "../datasets"),
            "assets": os.path.join(installed_root, "assets"),
        }
    )
    tmp_path = cfg_path.with_name(
        f".{cfg_path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    )
    try:
        tmp_path.write_text(
            yaml.safe_dump(paths, sort_keys=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, cfg_path)
    except BaseException:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise


def _read_libero_benchmark_root(cfg_path: Path) -> str | None:
    import yaml

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(raw, dict):
        val = raw.get("benchmark_root")
        return str(val) if val is not None else None
    return None


def ensure_libero_config_before_import() -> None:
    """Atomically ensure ``config.yaml`` points at the installed LIBERO before import.

    Upstream ``libero.libero`` writes ``config.yaml`` via non-atomic
    ``open(..., "w")`` at import time if the file is missing, which races when
    multiple ``ProcessSandbox`` workers start concurrently against a fresh or
    stale ``LIBERO_CONFIG_PATH``. Locating the package via ``find_spec`` lets us
    write a complete config atomically before ``libero.libero`` runs.
    """
    cfg_dir = os.environ.get("LIBERO_CONFIG_PATH") or os.path.expanduser("~/.libero")
    cfg_path = Path(cfg_dir) / "config.yaml"
    for package in _libero_candidate_base_packages():
        if package in sys.modules:
            repoint_libero_config(sys.modules[package])
            return
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError, ModuleNotFoundError):
            spec = None
        if spec is None or not spec.origin:
            continue
        installed_root = os.path.dirname(os.path.abspath(spec.origin))
        if _read_libero_benchmark_root(cfg_path) != installed_root:
            _atomic_write_libero_config(cfg_path, installed_root)
        return


def repoint_libero_config(libero_module: ModuleType) -> None:
    """Atomically point LIBERO's cached config at the package that is actually installed.

    LIBERO writes absolute paths into a config file under ``$HOME`` (or
    ``$LIBERO_CONFIG_PATH``) the first time it is imported and afterwards only
    reads it back, so a config left by another venv silently redirects asset and
    init-state lookups. Writing via a temp file + ``os.replace`` prevents
    concurrent worker processes from truncating each other's reads.
    """
    installed_root = os.path.dirname(os.path.abspath(libero_module.__file__))
    try:
        configured_root = libero_module.get_libero_path("benchmark_root")
    except Exception:
        configured_root = None
    if configured_root == installed_root:
        return

    config_file = getattr(libero_module, "config_file", None)
    if isinstance(config_file, (str, os.PathLike)) and str(config_file):
        get_defaults = getattr(libero_module, "get_default_path_dict", None)
        default_paths = (
            dict(get_defaults(installed_root)) if callable(get_defaults) else None
        )
        _atomic_write_libero_config(
            Path(config_file), installed_root, default_paths=default_paths
        )
        return

    libero_module.set_libero_default_path(installed_root)


def import_libero_module(module_name: str) -> ModuleType:
    """Import a LIBERO module using the selected variant's fallback order."""
    if libero_type in ("pro", "plus"):
        variant = f"libero{libero_type}"
        packages = (f"{variant}.{variant}", "libero.libero")
    else:
        packages = ("libero.libero", "liberopro.liberopro", "liberoplus.liberoplus")

    for package in packages:
        try:
            return import_module(f"{package}.{module_name}")
        except ImportError as error:
            if package == packages[-1]:
                raise ImportError(
                    f"Cannot import LIBERO {module_name}; tried {', '.join(packages)}."
                ) from error
            if libero_type in ("pro", "plus"):
                get_logger().warning(
                    f"LIBERO_TYPE={libero_type}: failed to import "
                    f"{package}.{module_name} ({error}); falling back to libero.libero."
                )


def get_libero_image(
    obs: dict[str, np.ndarray], *, is_libero_mem: bool = False
) -> np.ndarray:
    """
    Extracts image from observations and preprocesses it.

    Args:
        obs: Observation dictionary from LIBERO environment
        is_libero_mem: Match LIBERO-Mem's demonstration image orientation.

    Returns:
        Preprocessed image as numpy array
    """
    return _orient_libero_image(obs["agentview_image"], is_libero_mem=is_libero_mem)


def _orient_libero_image(img: np.ndarray, *, is_libero_mem: bool) -> np.ndarray:
    # LIBERO-Mem refinement flips columns before rotating both cameras by 180 degrees.
    return img[::-1] if is_libero_mem else img[::-1, ::-1]


def get_libero_wrist_image(
    obs: dict[str, np.ndarray],
    resize_size: Union[int, tuple[int, int]] = 224,
    *,
    is_libero_mem: bool = False,
) -> np.ndarray:
    """
    Extracts wrist camera image from observations and preprocesses it.

    Args:
        obs: Observation dictionary from LIBERO environment
        resize_size: Target size for resizing
        is_libero_mem: Match LIBERO-Mem's demonstration image orientation.

    Returns:
        Preprocessed wrist camera image as numpy array
    """
    return _orient_libero_image(
        obs["robot0_eye_in_hand_image"], is_libero_mem=is_libero_mem
    )


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55

    Converts quaternion to axis-angle format.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _aggregated_libero_benchmark(
    benchmark, benchmark_cls, name: str, suite_names: tuple[str, ...]
):
    """Build (or reuse cached) LIBERO benchmark keeping each task's source suite."""
    cached = benchmark.BENCHMARK_MAPPING.get(name)
    if cached is not None:
        return cached
    tasks = []
    task_suite_names: list[str] = []
    for suite_name in suite_names:
        for task in benchmark.task_maps.get(suite_name, {}).values():
            tasks.append(task)
            task_suite_names.append(suite_name)

    class AggregatedLibero(benchmark_cls):
        def __init__(self, task_order_index=0):
            super().__init__(task_order_index=task_order_index)
            self.name = name
            self._make_benchmark()

        def _make_benchmark(self):
            self.tasks = list(tasks)
            self.n_tasks = len(self.tasks)
            self.task_suite_names = list(task_suite_names)

    benchmark.BENCHMARK_MAPPING[name] = AggregatedLibero
    return AggregatedLibero


def get_benchmark_overridden(benchmark_name: str) -> type[Benchmark]:
    """
    Return the Benchmark class for a given name.
    For "libero_130": return a dynamically aggregated class covering all 130 tasks across all suites.
    For "libero_gso": return an aggregated class covering the 30 tasks in goal/spatial/object.
    For "libero_all": return an aggregated class covering the 40 tasks in goal/spatial/object/10 (excluding libero_90).
    For others: delegate to the original LIBERO get_benchmark.

    Args:
        benchmark_name: Name of the benchmark to get

    Returns:
        Benchmark class
    """
    benchmark = import_libero_module("benchmark")
    Benchmark = benchmark.Benchmark

    name = str(benchmark_name).lower()
    grouped = {
        "libero_gso": ("libero_goal", "libero_spatial", "libero_object"),
        "libero_all": (
            "libero_goal",
            "libero_spatial",
            "libero_object",
            "libero_10",
        ),
    }
    if name in grouped:
        return _aggregated_libero_benchmark(benchmark, Benchmark, name, grouped[name])
    if name == "libero_mem" and name not in benchmark.BENCHMARK_MAPPING:
        raise ImportError(
            "task_suite_name='libero_mem' requires the LIBERO-Mem fork "
            "installed as libero.libero in the environment's Python environment."
        )
    if name != "libero_130":
        return benchmark.get_benchmark(benchmark_name)

    libero_cls = benchmark.BENCHMARK_MAPPING.get("libero_130", None)
    if libero_cls is not None:
        return libero_cls

    # Build aggregated task map once, preserving order and de-duplicating by task name
    aggregated_task_map: dict[str, benchmark.Task] = {}
    aggregated_suite_names: list[str] = []
    suites = getattr(benchmark, "libero_suites", [])
    for suite_name in suites:
        suite_map = benchmark.task_maps.get(suite_name, {})
        for task_name, task in suite_map.items():
            if task_name not in aggregated_task_map:
                aggregated_task_map[task_name] = task
                aggregated_suite_names.append(suite_name)

    class LIBERO_ALL(Benchmark):
        def __init__(self, task_order_index=0):
            super().__init__(task_order_index=task_order_index)
            self.name = "libero_130"
            self._make_benchmark()

        def _make_benchmark(self):
            self.tasks = list(aggregated_task_map.values())
            self.n_tasks = len(self.tasks)
            self.task_suite_names = list(aggregated_suite_names)

    # Register for discoverability/help
    benchmark.BENCHMARK_MAPPING["libero_130"] = LIBERO_ALL
    return LIBERO_ALL


def build_interleaved_eval_reset_state_ids(
    trial_id_bins: list[int],
    cumsum_trial_id_bins: np.ndarray,
) -> np.ndarray:
    """Order (task0, trial0), (task1, trial0), ... for even parallel coverage."""
    interleaved = []
    num_tasks = len(trial_id_bins)
    max_trials = max(trial_id_bins) if trial_id_bins else 0
    for trial in range(max_trials):
        for task_id in range(num_tasks):
            if trial < trial_id_bins[task_id]:
                start = cumsum_trial_id_bins[task_id - 1] if task_id > 0 else 0
                interleaved.append(start + trial)
    return np.array(interleaved, dtype=np.int64)


def distribute_reset_state_ids_round_robin(
    reset_state_ids: np.ndarray,
    total_num_processes: int,
) -> np.ndarray:
    """Assign each reset state to exactly one rank (round-robin)."""
    n_procs = total_num_processes
    n_states = len(reset_state_ids)
    per_rank_counts = np.bincount(np.arange(n_states) % n_procs, minlength=n_procs)
    max_per_rank = int(per_rank_counts.max())
    distributed = np.full((n_procs, max_per_rank), -1, dtype=np.int64)
    counters = np.zeros(n_procs, dtype=int)
    for i, state_id in enumerate(reset_state_ids):
        rank = int(i % n_procs)
        distributed[rank, counters[rank]] = state_id
        counters[rank] += 1
    return distributed


def record_completed_episode_task_stats(
    env_idx: np.ndarray,
    final_info: dict,
    task_ids: np.ndarray,
    trial_ids: np.ndarray,
    num_envs: int,
    eval_seen_trials: set[tuple[int, int]],
    task_success_stats: dict[int, dict[str, int]],
    logger=None,
    *,
    success_key: str = "success_once",
) -> np.ndarray:
    """Record per-task eval stats and return which envs count toward metrics.

    In eval mode each (task_id, trial_id) is counted at most once. Duplicate
    completions from auto_reset cycling are excluded so aggregated eval metrics
    match the benchmark suite size instead of counting every episode termination.
    """
    logger = logger or get_logger()
    count_mask = np.zeros(num_envs, dtype=bool)

    episode = final_info.get("episode")
    if not episode or success_key not in episode:
        return count_mask

    success = episode[success_key]
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(success, torch_mod.Tensor):
        success = success.detach().cpu().numpy()
    else:
        success = np.asarray(success)

    for eid in env_idx:
        tid = int(task_ids[eid])
        trial_id = int(trial_ids[eid])
        ok = bool(success[eid])
        trial_key = (tid, trial_id)
        if trial_key in eval_seen_trials:
            logger.warning(
                f"[libero eval] duplicate episode skipped: "
                f"task_id={tid}, trial_id={trial_id}"
            )
            continue
        eval_seen_trials.add(trial_key)
        count_mask[eid] = True
        if tid not in task_success_stats:
            task_success_stats[tid] = {"success": 0, "total": 0}
        task_success_stats[tid]["total"] += 1
        task_success_stats[tid]["success"] += int(ok)
        logger.info(f"[libero eval] task_id={tid}, trial_id={trial_id}, success={ok}")
    return count_mask

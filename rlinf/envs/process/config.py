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

"""Process isolation and runtime tuning configuration for environment subprocesses."""

from __future__ import annotations

import contextlib
import contextvars
import math
import operator
import os
import sys
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Literal

if TYPE_CHECKING:
    from ..host import HostCapabilities

RenderAPI = Literal["opengl", "vulkan"]

_STAGE_CONTEXT: contextvars.ContextVar[tuple[int, int] | None] = contextvars.ContextVar(
    "rlinf_env_stage_context", default=None
)


class OffloadMode(str, Enum):
    """Offload strategy for environment subprocesses."""

    NONE = "none"
    PROCESS_RESPAWN = "process_respawn"

    @classmethod
    def parse(cls, value: OffloadMode | str) -> OffloadMode:
        """Coerce a string or enum value into :class:`OffloadMode`."""
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as exc:
            valid = ", ".join(repr(m.value) for m in cls)
            raise ValueError(f"Expected offload in ({valid}), got {value!r}.") from exc


class StartMethod(str, Enum):
    """Multiprocessing start method for environment subprocesses."""

    SPAWN = "spawn"
    FORK = "fork"
    FORKSERVER = "forkserver"

    @classmethod
    def parse(cls, value: StartMethod | str | None) -> StartMethod:
        """Coerce a string, enum, or ``None`` (default ``spawn``) into :class:`StartMethod`."""
        if value is None:
            return cls.SPAWN
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as exc:
            valid = ", ".join(repr(m.value) for m in cls)
            raise ValueError(
                f"Expected start_method in ({valid}), got {value!r}."
            ) from exc


@dataclass(frozen=True)
class ProcessConfig:
    """Subprocess isolation, respawn offload, and OS runtime tuning configuration.

    Shared by :class:`ProcessSandbox`, :class:`BatchVectorEnv`, and YAML
    ``env.<split>.process`` blocks.

    Attributes:
        start_method: Multiprocessing start method (``"spawn"``, ``"fork"``,
            or ``"forkserver"``).
        offload: Offload strategy (``"none"`` or ``"process_respawn"``).
        rpc_timeout_s: Optional per-call RPC timeout in seconds (``None`` disables
            timeouts). Timed-out workers dump thread tracebacks via ``SIGUSR1``.
        num_threads: Optional intra-process CPU thread cap applied to
            ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS``, ``OPENBLAS_NUM_THREADS``,
            ``NUMEXPR_NUM_THREADS``, ``VECLIB_MAXIMUM_THREADS``, and
            ``torch.set_num_threads`` when PyTorch is loaded.
        cpu_affinity: Optional CPU core indices applied via
            ``os.sched_setaffinity`` on platforms that support it.
        env_vars: Extra environment variables set in each child process before
            constructing the hosted environment.
        cwd: Optional working directory applied via ``os.chdir`` in the child
            process before constructing the hosted environment.
        daemon: Whether worker subprocesses are spawned as daemon processes
            (defaults to ``False`` so hosted environments may spawn child workers).
        isolate_device: Whether each child process isolates accelerator visibility
            (such as ``CUDA_VISIBLE_DEVICES`` / ``MUJOCO_EGL_DEVICE_ID``) to its
            assigned device (used by :class:`ProcessSandbox`).
    """

    _THREAD_ENV_KEYS: ClassVar[tuple[str, ...]] = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    _MANAGED_LP_THREADS_ENV: ClassVar[str] = "RLINF_MANAGED_LP_NUM_THREADS"

    start_method: StartMethod = StartMethod.SPAWN
    offload: OffloadMode = OffloadMode.NONE
    rpc_timeout_s: float | None = None
    num_threads: int | None = None
    cpu_affinity: tuple[int, ...] | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    daemon: bool = False
    isolate_device: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_method", StartMethod.parse(self.start_method))
        object.__setattr__(self, "offload", OffloadMode.parse(self.offload))

        if self.rpc_timeout_s is not None:
            if isinstance(self.rpc_timeout_s, bool) or not isinstance(
                self.rpc_timeout_s, (int, float)
            ):
                raise TypeError(
                    f"Expected float > 0 or None for rpc_timeout_s, got {self.rpc_timeout_s!r}."
                )
            timeout_val = float(self.rpc_timeout_s)
            if not math.isfinite(timeout_val) or timeout_val <= 0:
                raise ValueError(
                    f"Expected finite rpc_timeout_s > 0 or None, got {self.rpc_timeout_s!r}."
                )
            object.__setattr__(self, "rpc_timeout_s", timeout_val)

        if self.num_threads is not None:
            if isinstance(self.num_threads, bool) or not isinstance(
                self.num_threads, int
            ):
                raise TypeError(
                    f"Expected int > 0 or None for num_threads, got {self.num_threads!r}."
                )
            if self.num_threads <= 0:
                raise ValueError(f"Expected num_threads > 0, got {self.num_threads!r}.")

        if self.cpu_affinity is not None:
            if isinstance(self.cpu_affinity, (str, bytes, bytearray)) or not isinstance(
                self.cpu_affinity, Sequence
            ):
                raise TypeError(
                    f"Expected sequence of non-negative ints for cpu_affinity, "
                    f"got {type(self.cpu_affinity).__name__}."
                )
            cores: list[int] = []
            for item in self.cpu_affinity:
                if isinstance(item, bool):
                    raise TypeError(
                        f"Expected non-negative int in cpu_affinity, got bool ({item!r})."
                    )
                try:
                    core_id = operator.index(item)
                except TypeError as exc:
                    raise TypeError(
                        f"Expected non-negative int in cpu_affinity, got {item!r}."
                    ) from exc
                if core_id < 0:
                    raise ValueError(
                        f"Expected non-negative CPU core index in cpu_affinity, got {core_id}."
                    )
                if core_id not in cores:
                    cores.append(core_id)
            if not cores:
                raise ValueError("Expected non-empty sequence for cpu_affinity.")
            object.__setattr__(self, "cpu_affinity", tuple(cores))

        if not isinstance(self.env_vars, Mapping):
            raise TypeError(
                f"Expected mapping for env_vars, got {type(self.env_vars).__name__}."
            )
        object.__setattr__(
            self,
            "env_vars",
            {str(k): str(v) for k, v in self.env_vars.items()},
        )
        self._validate_explicit_opengl_backends(self.env_vars)

        if self.cwd is not None:
            if isinstance(self.cwd, os.PathLike):
                cwd_str = os.fspath(self.cwd)
            elif isinstance(self.cwd, str):
                cwd_str = self.cwd
            else:
                raise TypeError(
                    f"Expected str, PathLike, or None for cwd, "
                    f"got {type(self.cwd).__name__} ({self.cwd!r})."
                )
            if not isinstance(cwd_str, str) or not cwd_str.strip():
                raise ValueError(f"Expected non-empty path for cwd, got {self.cwd!r}.")
            object.__setattr__(self, "cwd", cwd_str)

        if not isinstance(self.daemon, bool):
            raise TypeError(
                f"Expected bool for daemon, got {type(self.daemon).__name__} ({self.daemon!r})."
            )
        if not isinstance(self.isolate_device, bool):
            raise TypeError(
                f"Expected bool for isolate_device, got "
                f"{type(self.isolate_device).__name__} ({self.isolate_device!r})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields to a JSON/YAML-compatible mapping."""
        data: dict[str, Any] = {
            "start_method": self.start_method.value,
            "offload": self.offload.value,
            "daemon": self.daemon,
        }
        if self.rpc_timeout_s is not None:
            data["rpc_timeout_s"] = self.rpc_timeout_s
        if self.num_threads is not None:
            data["num_threads"] = self.num_threads
        if self.cpu_affinity is not None:
            data["cpu_affinity"] = list(self.cpu_affinity)
        if self.env_vars:
            data["env_vars"] = dict(self.env_vars)
        if self.cwd is not None:
            data["cwd"] = self.cwd
        if self.isolate_device:
            data["isolate_device"] = True
        return data

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, path: str = "process"
    ) -> ProcessConfig:
        """Construct a :class:`ProcessConfig` from a dict or OmegaConf mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for {path}, got {type(data).__name__}.")
        allowed_keys = frozenset(f.name for f in dataclass_fields(cls))
        unknown = sorted(str(k) for k in data if str(k) not in allowed_keys)
        if unknown:
            raise ValueError(
                f"Unknown field(s) in {path}: {unknown}; allowed: "
                f"{sorted(allowed_keys)}."
            )
        raw_aff: Any = data.get("cpu_affinity")
        raw_env: Any = data.get("env_vars")
        return cls(
            start_method=StartMethod.parse(data.get("start_method")),
            offload=OffloadMode.parse(data.get("offload", OffloadMode.NONE)),
            rpc_timeout_s=data.get("rpc_timeout_s"),
            num_threads=data.get("num_threads"),
            cpu_affinity=raw_aff,
            env_vars={} if raw_env is None else raw_env,
            cwd=data.get("cwd"),
            daemon=data.get("daemon", False),
            isolate_device=data.get("isolate_device", False),
        )

    @classmethod
    def resolve(
        cls,
        process: ProcessConfig | Mapping[str, Any] | bool | None = None,
        *,
        start_method: StartMethod | str | None = None,
        offload: OffloadMode | str | None = None,
        rpc_timeout_s: float | None = None,
        num_threads: int | None = None,
        cpu_affinity: Sequence[int] | None = None,
        env_vars: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        daemon: bool | None = None,
        isolate_device: bool | None = None,
        path: str = "process",
    ) -> ProcessConfig:
        """Resolve an optional base ``process`` config plus explicit keyword overrides."""
        base_cfg = cls.parse(process, path=path) if process is not None else cls()
        assert base_cfg is not None
        overrides: dict[str, Any] = {}
        if start_method is not None:
            overrides["start_method"] = StartMethod.parse(start_method)
        if offload is not None:
            overrides["offload"] = OffloadMode.parse(offload)
        if rpc_timeout_s is not None:
            overrides["rpc_timeout_s"] = rpc_timeout_s
        if num_threads is not None:
            overrides["num_threads"] = num_threads
        if cpu_affinity is not None:
            overrides["cpu_affinity"] = cpu_affinity
        if env_vars is not None:
            if not isinstance(env_vars, Mapping):
                raise TypeError(
                    f"Expected mapping for env_vars, got {type(env_vars).__name__}."
                )
            merged_env = dict(base_cfg.env_vars)
            merged_env.update({str(k): str(v) for k, v in env_vars.items()})
            overrides["env_vars"] = merged_env
        if cwd is not None:
            overrides["cwd"] = cwd
        if daemon is not None:
            overrides["daemon"] = daemon
        if isolate_device is not None:
            overrides["isolate_device"] = isolate_device
        return replace(base_cfg, **overrides) if overrides else base_cfg

    @classmethod
    def parse(
        cls,
        value: ProcessConfig | Mapping[str, Any] | bool | None,
        *,
        path: str = "process",
    ) -> ProcessConfig | None:
        """Normalize ``ProcessConfig | Mapping | True | None`` into ``ProcessConfig | None``."""
        if value is None:
            return None
        if value is False:
            raise ValueError(
                f"Expected a ProcessConfig, mapping, True, or None for {path}; "
                "process=False is invalid."
            )
        if value is True:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls.from_dict(value, path=path)
        raise TypeError(
            f"Expected bool, ProcessConfig, mapping, or None for {path}, "
            f"got {type(value).__name__} ({value!r})."
        )

    @classmethod
    def from_cfg(cls, cfg: Any, *, path: str = "process") -> ProcessConfig | None:
        """Extract and parse an optional ``process`` block from a config mapping or DictConfig."""
        if cfg is None:
            return None
        raw = (
            cfg.get("process", None)
            if isinstance(cfg, Mapping)
            else getattr(cfg, "process", None)
        )
        return cls.parse(raw, path=path)

    @staticmethod
    @contextlib.contextmanager
    def stage_context(*, stage_id: int, stages_per_worker: int) -> Iterator[None]:
        """Bind the active worker stage index and stage count for nested layout calls."""
        token = _STAGE_CONTEXT.set(
            (max(0, int(stage_id)), max(1, int(stages_per_worker)))
        )
        try:
            yield
        finally:
            _STAGE_CONTEXT.reset(token)

    @staticmethod
    def local_worker_layout(
        num_envs: int,
        *,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any = None,
        stages_per_worker: int | None = None,
        stage_id: int | None = None,
    ) -> tuple[int, int]:
        """Compute ``(worker_offset, total_local_workers)`` for this host node.

        In multi-node or heterogeneous Ray runs, uses ``NODE_LOCAL_RANK`` and
        ``NODE_LOCAL_WORLD_SIZE`` together with the active stage context (or
        ``worker_info`` fallback) so core partitioning and thread budgets
        reflect processes sharing the local machine rather than the whole cluster.
        """
        per_proc = max(1, int(num_envs))
        total_procs = max(1, int(total_num_processes))
        offset = max(0, int(seed_offset))

        raw_local_ws = os.environ.get("NODE_LOCAL_WORLD_SIZE")
        raw_local_rank = os.environ.get("NODE_LOCAL_RANK")
        if raw_local_ws is not None and raw_local_rank is not None:
            try:
                local_ws = int(raw_local_ws)
                local_rank = int(raw_local_rank)
            except ValueError:
                local_ws = -1
                local_rank = -1
            if local_ws > 0 and 0 <= local_rank < local_ws:
                ctx_stage = _STAGE_CONTEXT.get()
                if stages_per_worker is not None:
                    n_stages = max(1, int(stages_per_worker))
                elif ctx_stage is not None:
                    n_stages = ctx_stage[1]
                else:
                    group_ws = (
                        int(worker_info.group_world_size)
                        if worker_info is not None
                        else total_procs
                    )
                    n_stages = max(1, total_procs // max(1, group_ws))
                if stage_id is not None:
                    resolved_stage_id = max(0, int(stage_id)) % n_stages
                elif ctx_stage is not None:
                    resolved_stage_id = ctx_stage[0] % n_stages
                else:
                    resolved_stage_id = offset % n_stages
                local_procs = local_ws * n_stages
                local_proc_idx = local_rank * n_stages + resolved_stage_id
                return local_proc_idx * per_proc, local_procs * per_proc

        return offset * per_proc, total_procs * per_proc

    @staticmethod
    def _is_software_render_requested(
        render_api: RenderAPI,
        explicit_env: Mapping[str, str],
        host_env: Mapping[str, str],
    ) -> bool:
        if render_api == "opengl":
            gl_backend = (
                explicit_env.get("MUJOCO_GL") or host_env.get("MUJOCO_GL") or ""
            ).lower()
            pygl = (
                explicit_env.get("PYOPENGL_PLATFORM")
                or host_env.get("PYOPENGL_PLATFORM")
                or ""
            ).lower()
            return gl_backend == "osmesa" or pygl == "osmesa"
        icd = (
            explicit_env.get("VK_ICD_FILENAMES")
            or host_env.get("VK_ICD_FILENAMES")
            or explicit_env.get("VK_DRIVER_FILES")
            or host_env.get("VK_DRIVER_FILES")
            or ""
        )
        return "lvp_icd" in icd

    @classmethod
    def is_software_render_active(
        cls,
        render_api: RenderAPI,
        *,
        host: HostCapabilities | None = None,
        explicit_env: Mapping[str, str] | None = None,
        host_env: Mapping[str, str] | None = None,
    ) -> bool:
        """Return whether software rendering is active for ``render_api``."""
        from ..host import HostCapabilities

        caps = host if host is not None else HostCapabilities.probe()
        user_env = explicit_env or {}
        parent_env = os.environ if host_env is None else host_env
        return (not caps.has_hardware_graphics) or cls._is_software_render_requested(
            render_api, user_env, parent_env
        )

    @staticmethod
    def _validate_explicit_opengl_backends(env_vars: Mapping[str, str]) -> None:
        """Reject contradictory explicit ``MUJOCO_GL`` / ``PYOPENGL_PLATFORM`` pairs."""
        raw_gl = env_vars.get("MUJOCO_GL")
        raw_pygl = env_vars.get("PYOPENGL_PLATFORM")
        if raw_gl is None or raw_pygl is None:
            return
        gl = raw_gl.strip().lower()
        pygl = raw_pygl.strip().lower()
        if gl and pygl and gl != pygl and ({gl, pygl} & {"egl", "osmesa"}):
            raise ValueError(
                "Contradictory OpenGL backends in process.env_vars: "
                f"MUJOCO_GL={raw_gl!r} conflicts with PYOPENGL_PLATFORM={raw_pygl!r}."
            )

    @classmethod
    def resolve_software_render_env(
        cls,
        render_api: RenderAPI,
        *,
        total_local_workers: int | None = 1,
        host: HostCapabilities | None = None,
        explicit_env: Mapping[str, str] | None = None,
        host_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Compute software rendering env vars when hardware graphics are absent.

        Returns an empty mapping on hardware-graphics hosts unless software
        rendering is already active in ``explicit_env`` or ``host_env``. On
        compute-only hosts, overrides stale parent ``egl`` OpenGL defaults or
        non-lavapipe Vulkan ICD paths unless pinned in ``explicit_env``, while
        preserving user-set ``LP_NUM_THREADS`` values.
        """
        from ..host import HostCapabilities

        caps = host if host is not None else HostCapabilities.probe()
        user_env = explicit_env or {}
        if render_api == "opengl":
            cls._validate_explicit_opengl_backends(user_env)
        parent_env = os.environ if host_env is None else host_env
        use_soft = not caps.has_hardware_graphics
        soft_active = use_soft or cls._is_software_render_requested(
            render_api, user_env, parent_env
        )
        if not soft_active:
            return {}

        resolved: dict[str, str] = {}

        def _is_unset(key: str) -> bool:
            return key not in user_env and not parent_env.get(key)

        def _is_lp_threads_unset() -> bool:
            if "LP_NUM_THREADS" in user_env:
                return False
            current = parent_env.get("LP_NUM_THREADS")
            if not current:
                return True
            return current == parent_env.get(cls._MANAGED_LP_THREADS_ENV)

        if use_soft:
            if render_api == "opengl":
                user_gl = (
                    user_env["MUJOCO_GL"].strip().lower()
                    if "MUJOCO_GL" in user_env
                    else None
                )
                user_pygl = (
                    user_env["PYOPENGL_PLATFORM"].strip().lower()
                    if "PYOPENGL_PLATFORM" in user_env
                    else None
                )
                parent_gl = (parent_env.get("MUJOCO_GL") or "").strip().lower()
                parent_pygl = (
                    (parent_env.get("PYOPENGL_PLATFORM") or "").strip().lower()
                )
                if user_gl is not None or user_pygl is not None:
                    # Resolve MUJOCO_GL and PYOPENGL_PLATFORM as one backend
                    # choice: when one side is pinned explicitly, align its
                    # companion instead of injecting a conflicting "osmesa".
                    if user_gl is not None and user_pygl is None:
                        if user_gl in ("egl", "osmesa") and parent_pygl != user_gl:
                            resolved["PYOPENGL_PLATFORM"] = user_gl
                    elif user_pygl is not None and user_gl is None:
                        if user_pygl in ("egl", "osmesa") and parent_gl != user_pygl:
                            resolved["MUJOCO_GL"] = user_pygl
                elif caps.has_osmesa:
                    # Launcher scripts and robosuite default MUJOCO_GL to "egl"
                    # in the parent environment; override stale EGL defaults to
                    # OSMesa on compute-only hosts without clobbering other
                    # explicitly configured OpenGL backends.
                    if parent_gl in ("", "egl", "osmesa") and parent_pygl in (
                        "",
                        "egl",
                        "osmesa",
                    ):
                        if parent_gl != "osmesa":
                            resolved["MUJOCO_GL"] = "osmesa"
                        if parent_pygl != "osmesa":
                            resolved["PYOPENGL_PLATFORM"] = "osmesa"
                if caps.render_nodes and _is_unset("MESA_LOADER_DRIVER_OVERRIDE"):
                    # Compute-only GPUs that still expose /dev/dri/renderD* (such as
                    # AMD CDNA) make Mesa EGL's device-platform loader pick radeonsi
                    # and abort ("can't create a graphics context on a compute chip").
                    # Overriding the DRI loader to kms_swrast routes EGL to llvmpipe.
                    resolved["MESA_LOADER_DRIVER_OVERRIDE"] = "kms_swrast"
            elif render_api == "vulkan" and caps.software_vulkan_icd is not None:
                # ROCm venv activation often points VK_ICD_FILENAMES at radeon_icd,
                # which fails on compute-only GPUs (e.g. AMD CDNA). Prefer lavapipe
                # unless the caller explicitly configured VK_ICD_FILENAMES in process.env_vars.
                if "VK_ICD_FILENAMES" not in user_env and "lvp_icd" not in (
                    parent_env.get("VK_ICD_FILENAMES") or ""
                ):
                    resolved["VK_ICD_FILENAMES"] = caps.software_vulkan_icd
                if "VK_DRIVER_FILES" not in user_env and "lvp_icd" not in (
                    parent_env.get("VK_DRIVER_FILES") or ""
                ):
                    resolved["VK_DRIVER_FILES"] = caps.software_vulkan_icd
            if _is_unset("MESA_SHADER_CACHE_DIR"):
                resolved["MESA_SHADER_CACHE_DIR"] = caps.default_shader_cache_dir

        if total_local_workers is not None and _is_lp_threads_unset():
            workers = max(1, int(total_local_workers))
            cores_per_worker = max(1, len(caps.available_cpus) // workers)
            # Leave 1 core for Python/physics (2 for Vulkan lavapipe's internal queues).
            # Mesa llvmpipe/lavapipe scales up to 8 threads when few workers share a host
            # and stays bounded by cores_per_worker under high worker concurrency.
            reserve = 2 if render_api == "vulkan" else 1
            lp_threads = str(max(1, min(8, cores_per_worker - reserve)))
            resolved["LP_NUM_THREADS"] = lp_threads
            resolved[cls._MANAGED_LP_THREADS_ENV] = lp_threads

        return resolved

    @classmethod
    def apply_software_render_env(
        cls,
        render_api: RenderAPI,
        *,
        total_local_workers: int | None = None,
        host: HostCapabilities | None = None,
        explicit_env: Mapping[str, str] | None = None,
        environ: MutableMapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Resolve and apply software rendering env defaults to ``environ``.

        Updates ``environ`` (defaulting to ``os.environ``), creates
        ``MESA_SHADER_CACHE_DIR`` when set, and returns the applied key-value
        pairs. On compute-only hosts, stale parent ``egl`` OpenGL settings or
        non-lavapipe Vulkan ICD variables are overridden unless pinned via
        ``explicit_env``; user-set ``LP_NUM_THREADS`` values are preserved, and
        RLinf-managed values only tighten downward on a shared ``environ``.
        Leave ``total_local_workers`` unset for pre-import calls so
        ``LP_NUM_THREADS`` is deferred until the worker pool size is known.
        """
        target: MutableMapping[str, str] = os.environ if environ is None else environ
        soft_env = cls.resolve_software_render_env(
            render_api,
            total_local_workers=total_local_workers,
            host=host,
            explicit_env=explicit_env,
            host_env=target,
        )
        if (
            "LP_NUM_THREADS" in soft_env
            and (prev_lp := target.get("LP_NUM_THREADS"))
            and prev_lp == target.get(cls._MANAGED_LP_THREADS_ENV)
        ):
            # Keep an already tightened RLinf-managed LP_NUM_THREADS bounded
            # downward on a shared environ (e.g. a 1-worker eval split after a
            # 64-worker train split in the same process).
            try:
                clamped = str(min(int(prev_lp), int(soft_env["LP_NUM_THREADS"])))
            except ValueError:
                clamped = soft_env["LP_NUM_THREADS"]
            soft_env["LP_NUM_THREADS"] = clamped
            soft_env[cls._MANAGED_LP_THREADS_ENV] = clamped
        if soft_env:
            target.update(soft_env)
            cache_dir = soft_env.get("MESA_SHADER_CACHE_DIR")
            if cache_dir:
                with contextlib.suppress(OSError):
                    os.makedirs(cache_dir, exist_ok=True)
        return soft_env

    @staticmethod
    def _partition_numa_affinity(
        numa_cpus: tuple[tuple[int, ...], ...],
        *,
        worker_offset: int,
        num_workers: int,
        total_local_workers: int,
    ) -> tuple[tuple[int, ...], ...]:
        """Assign NUMA-local CPU spans weighted by each node's available core count.

        Gives each worker a contiguous disjoint span when its NUMA node has at
        least one core per assigned worker, and shares the node's local core set
        when workers outnumber the node's cores.
        """
        weights = [len(cores) for cores in numa_cpus]
        total_cores = sum(weights)
        raw_quotas = [total_local_workers * w / total_cores for w in weights]
        counts = [int(q) for q in raw_quotas]
        remainder = total_local_workers - sum(counts)
        for idx in sorted(
            range(len(numa_cpus)),
            key=lambda i: (raw_quotas[i] - counts[i], weights[i], -i),
            reverse=True,
        )[:remainder]:
            counts[idx] += 1

        worker_slot: list[tuple[int, int, int]] = [(0, 0, 1)] * total_local_workers
        cursor = 0
        for node_idx, count in enumerate(counts):
            for pos in range(count):
                worker_slot[cursor + pos] = (node_idx, pos, count)
            cursor += count

        affinities: list[tuple[int, ...]] = []
        for local_idx in range(num_workers):
            g = (worker_offset + local_idx) % total_local_workers
            node_idx, pos, bucket_size = worker_slot[g]
            node_cores = numa_cpus[node_idx]
            if len(node_cores) < bucket_size:
                affinities.append(node_cores)
            else:
                span, rem = divmod(len(node_cores), bucket_size)
                start = pos * span + min(pos, rem)
                size = span + (1 if pos < rem else 0)
                affinities.append(node_cores[start : start + size])
        return tuple(affinities)

    @classmethod
    def resolve_pool(
        cls,
        process: ProcessConfig | Mapping[str, Any] | bool | None = None,
        *,
        num_workers: int,
        worker_offset: int = 0,
        total_local_workers: int | None = None,
        render_api: RenderAPI | None = None,
        host: HostCapabilities | None = None,
        start_method: StartMethod | str | None = None,
        offload: OffloadMode | str | None = None,
        rpc_timeout_s: float | None = None,
        num_threads: int | None = None,
        cpu_affinity: Sequence[int] | None = None,
        env_vars: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        daemon: bool | None = None,
        path: str = "process",
    ) -> tuple[ProcessConfig, ...]:
        """Resolve per-worker :class:`ProcessConfig` objects from host capabilities."""
        if num_workers <= 0:
            raise ValueError(f"Expected num_workers > 0, got {num_workers}.")
        if worker_offset < 0:
            raise ValueError(f"Expected worker_offset >= 0, got {worker_offset}.")

        from ..host import HostCapabilities

        base_cfg = cls.resolve(
            process,
            start_method=start_method,
            offload=offload,
            rpc_timeout_s=rpc_timeout_s,
            num_threads=num_threads,
            cpu_affinity=cpu_affinity,
            env_vars=env_vars,
            cwd=cwd,
            daemon=daemon,
            path=path,
        )
        total_workers = max(
            num_workers,
            int(total_local_workers)
            if total_local_workers is not None
            else num_workers,
        )
        caps = host if host is not None else HostCapabilities.probe()

        # Cap intra-process numeric/framework thread pools to 1 under multi-worker
        # concurrency so N subprocesses never spawn N * cpu_count competing threads.
        eff_threads = base_cfg.num_threads
        if eff_threads is None and total_workers > 1:
            eff_threads = 1

        eff_env = dict(base_cfg.env_vars)
        if render_api is not None:
            soft_env = cls.resolve_software_render_env(
                render_api,
                total_local_workers=total_workers,
                host=caps,
                explicit_env=base_cfg.env_vars,
            )
            for k, v in soft_env.items():
                eff_env.setdefault(k, v)

        per_worker_affinities: tuple[tuple[int, ...] | None, ...]
        if base_cfg.cpu_affinity is not None:
            per_worker_affinities = tuple(
                base_cfg.cpu_affinity for _ in range(num_workers)
            )
        elif len(caps.numa_cpus) > 1 and total_workers >= len(caps.numa_cpus):
            per_worker_affinities = cls._partition_numa_affinity(
                caps.numa_cpus,
                worker_offset=worker_offset,
                num_workers=num_workers,
                total_local_workers=total_workers,
            )
        else:
            per_worker_affinities = tuple(None for _ in range(num_workers))

        return tuple(
            replace(
                base_cfg,
                num_threads=eff_threads,
                cpu_affinity=worker_aff,
                env_vars=dict(eff_env),
            )
            for worker_aff in per_worker_affinities
        )

    @staticmethod
    def _apply_runtime_blas_thread_limits(num_threads: int) -> None:
        """Cap thread pools of BLAS/OpenMP libraries already loaded in this process."""
        if "threadpoolctl" in sys.modules:
            with contextlib.suppress(Exception):
                sys.modules["threadpoolctl"].threadpool_limits(limits=num_threads)
                return

        if sys.platform != "linux":
            return

        import ctypes

        try:
            with open("/proc/self/maps", encoding="utf-8") as f:
                maps_lines = f.read().splitlines()
        except OSError:
            return

        rtld_noload = getattr(os, "RTLD_NOLOAD", ctypes.DEFAULT_MODE)
        seen_libs: set[str] = set()
        for line in maps_lines:
            parts = line.split(None, 5)
            if len(parts) < 6:
                continue
            path = parts[5].strip()
            if not path.startswith("/") or ".so" not in path or path in seen_libs:
                continue
            lower_name = os.path.basename(path).lower()
            if lower_name.startswith(("libopenblas", "libscipy_openblas")):
                candidates: tuple[str, ...] = (
                    "openblas_set_num_threads64_",
                    "openblas_set_num_threads_64",
                    "openblas_set_num_threads",
                    "scipy_openblas_set_num_threads64_",
                    "scipy_openblas_set_num_threads_64",
                    "scipy_openblas_set_num_threads",
                )
            elif lower_name.startswith(("libmkl_rt", "mkl_rt")):
                # MKL's lowercase mkl_set_num_threads ELF symbol is the
                # Fortran by-pointer ABI; the C by-value ABI is CamelCase.
                candidates = ("MKL_Set_Num_Threads",)
            elif lower_name.startswith("libblas"):
                candidates = (
                    "openblas_set_num_threads64_",
                    "openblas_set_num_threads_64",
                    "openblas_set_num_threads",
                    "MKL_Set_Num_Threads",
                )
            elif lower_name.startswith(("libgomp", "libiomp", "libomp")):
                candidates = ("omp_set_num_threads",)
            else:
                continue
            seen_libs.add(path)
            try:
                handle = ctypes.CDLL(path, mode=rtld_noload)
            except OSError:
                continue
            for fn_name in candidates:
                setter = getattr(handle, fn_name, None)
                if setter is not None:
                    with contextlib.suppress(Exception):
                        setter.argtypes = [ctypes.c_int]
                        setter.restype = None
                        setter(num_threads)
                    break

    def apply_in_child(self, *, before_init: bool) -> None:
        """Apply configured working directory, env vars, thread caps, and CPU affinity in a child."""
        if before_init:
            if self.cwd is not None:
                os.chdir(self.cwd)
            if self.num_threads is not None:
                thread_str = str(self.num_threads)
                for key in self._THREAD_ENV_KEYS:
                    os.environ[key] = thread_str
            if self.env_vars:
                os.environ.update(self.env_vars)
                cache_dir = self.env_vars.get("MESA_SHADER_CACHE_DIR")
                if cache_dir:
                    with contextlib.suppress(OSError):
                        os.makedirs(cache_dir, exist_ok=True)
            if self.cpu_affinity is not None:
                set_aff = getattr(os, "sched_setaffinity", None)
                if callable(set_aff):
                    set_aff(0, set(self.cpu_affinity))
        if self.num_threads is not None:
            self._apply_runtime_blas_thread_limits(self.num_threads)
            if "torch" in sys.modules:
                torch_mod = sys.modules["torch"]
                set_threads = getattr(torch_mod, "set_num_threads", None)
                if callable(set_threads):
                    with contextlib.suppress(Exception):
                        set_threads(self.num_threads)
            if "cv2" in sys.modules:
                cv2_mod = sys.modules["cv2"]
                set_cv2_threads = getattr(cv2_mod, "setNumThreads", None)
                if callable(set_cv2_threads):
                    with contextlib.suppress(Exception):
                        set_cv2_threads(self.num_threads)

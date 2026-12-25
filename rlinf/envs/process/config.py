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
import math
import operator
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from enum import Enum
from typing import Any, ClassVar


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
            if self.cpu_affinity is not None:
                set_aff = getattr(os, "sched_setaffinity", None)
                if callable(set_aff):
                    set_aff(0, set(self.cpu_affinity))
        if self.num_threads is not None and "torch" in sys.modules:
            torch_mod = sys.modules["torch"]
            set_threads = getattr(torch_mod, "set_num_threads", None)
            if callable(set_threads):
                with contextlib.suppress(Exception):
                    set_threads(self.num_threads)

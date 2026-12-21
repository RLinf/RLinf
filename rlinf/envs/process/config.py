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
import operator
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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

    Shared by :class:`ProcessEnv`, :class:`BatchVectorEnv`, :class:`EnvServer`,
    and YAML ``env.<split>.process`` blocks.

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
        daemon: Whether worker subprocesses are spawned as daemon processes.
    """

    _THREAD_ENV_KEYS: ClassVar[tuple[str, ...]] = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    _ALLOWED_DICT_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "start_method",
            "offload",
            "rpc_timeout_s",
            "num_threads",
            "cpu_affinity",
            "env_vars",
            "daemon",
        }
    )

    start_method: StartMethod = StartMethod.SPAWN
    offload: OffloadMode = OffloadMode.NONE
    rpc_timeout_s: float | None = None
    num_threads: int | None = None
    cpu_affinity: tuple[int, ...] | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    daemon: bool = True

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
            if timeout_val <= 0:
                raise ValueError(
                    f"Expected rpc_timeout_s > 0 or None, got {self.rpc_timeout_s!r}."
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

        if not isinstance(self.daemon, bool):
            raise TypeError(
                f"Expected bool for daemon, got {type(self.daemon).__name__} ({self.daemon!r})."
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
        return data

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, path: str = "process"
    ) -> ProcessConfig:
        """Construct a :class:`ProcessConfig` from a dict or OmegaConf mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for {path}, got {type(data).__name__}.")
        unknown = sorted(str(k) for k in data if str(k) not in cls._ALLOWED_DICT_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown field(s) in {path}: {unknown}; allowed: "
                f"{sorted(cls._ALLOWED_DICT_KEYS)}."
            )
        raw_aff = data.get("cpu_affinity")
        affinity = tuple(raw_aff) if raw_aff is not None else None
        raw_env = data.get("env_vars")
        return cls(
            start_method=StartMethod.parse(data.get("start_method")),
            offload=OffloadMode.parse(data.get("offload", OffloadMode.NONE)),
            rpc_timeout_s=data.get("rpc_timeout_s"),
            num_threads=data.get("num_threads"),
            cpu_affinity=affinity,
            env_vars=dict(raw_env) if raw_env is not None else {},
            daemon=bool(data.get("daemon", True))
            if isinstance(data.get("daemon", True), bool)
            else data["daemon"],
        )

    @classmethod
    def parse(
        cls,
        value: ProcessConfig | Mapping[str, Any] | bool | None,
        *,
        path: str = "process",
    ) -> ProcessConfig | None:
        """Normalize ``bool | ProcessConfig | Mapping | None`` into ``ProcessConfig | None``."""
        if value is None or value is False:
            return None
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
        """Apply configured env vars, thread caps, and CPU affinity inside a child process."""
        if before_init:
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

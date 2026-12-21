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

"""Declarative environment manifest shared across embodied and agentic tasks."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import yaml

from ..env import EnvMode
from ..process.config import ProcessConfig


@dataclass(frozen=True)
class LazyEnvLoader:
    """Explicit lazy environment class loader ``(env_cfg) -> env_cls``.

    Accepts either a top-level callable or a ``"module.path:attr"`` import
    string (loaded lazily on first resolution so out-of-tree venv modules are
    not imported on the host before launch).
    """

    resolve: Callable[[Any], type[Any]] | str


EnvLoaderRef = type[Any] | LazyEnvLoader | Callable[..., Any] | str


@dataclass(frozen=True)
class ResourceSpec:
    """Resource requirements for a single environment instance.

    Attributes:
        cpu: CPU core quota.
        memory_mb: Memory limit in MiB.
        gpu: Fractional or whole GPU requirement.
        kvm: Whether hardware virtualization (``/dev/kvm``) is required.
        disk_mb: Ephemeral workspace disk quota in MiB (``0`` means unlimited).
        pids_limit: Maximum process count inside the sandbox.
    """

    cpu: float = 1.0
    memory_mb: int = 1024
    gpu: float = 0.0
    kvm: bool = False
    disk_mb: int = 0
    pids_limit: int = 256

    def __post_init__(self) -> None:
        if self.cpu <= 0:
            raise ValueError(f"Expected resources.cpu > 0, got {self.cpu}.")
        if self.memory_mb <= 0:
            raise ValueError(f"Expected resources.memory_mb > 0, got {self.memory_mb}.")
        if self.gpu < 0:
            raise ValueError(f"Expected resources.gpu >= 0, got {self.gpu}.")
        if self.disk_mb < 0:
            raise ValueError(f"Expected resources.disk_mb >= 0, got {self.disk_mb}.")
        if self.pids_limit <= 0:
            raise ValueError(
                f"Expected resources.pids_limit > 0, got {self.pids_limit}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize resource limits to a plain dictionary."""
        return {
            "cpu": self.cpu,
            "memory_mb": self.memory_mb,
            "gpu": self.gpu,
            "kvm": self.kvm,
            "disk_mb": self.disk_mb,
            "pids_limit": self.pids_limit,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ResourceSpec:
        """Construct a :class:`ResourceSpec` from a dictionary."""
        if not data:
            return cls()
        return cls(
            cpu=float(data.get("cpu", 1.0)),
            memory_mb=int(data.get("memory_mb", 1024)),
            gpu=float(data.get("gpu", 0.0)),
            kvm=bool(data.get("kvm", False)),
            disk_mb=int(data.get("disk_mb", 0)),
            pids_limit=int(data.get("pids_limit", 256)),
        )


@dataclass(frozen=True)
class EnvManifest:
    """Install and runtime manifest for an embodied simulator or agentic sandbox.

    Attributes:
        name: Unique environment name (e.g. ``"maniskill"``, ``"swe_bench"``).
        mode: Native interaction style (:attr:`EnvMode.VECTOR` or :attr:`EnvMode.SESSION`).
        sandbox: Optional per-lease sandbox type name (e.g. ``"local"``,
            ``"nono"``, ``"bwrap"``, ``"container"``), or ``None`` for Python
            environments that do not require command/container sandboxing.
        loader: Python class, :class:`LazyEnvLoader`, callable factory, or
            ``"module.path:Attr"`` import string (when loaded from YAML/JSON on disk).
        physical: Whether this environment controls physical hardware (real robots).
        process: Optional :class:`ProcessConfig` running each hosted instance in
            a dedicated child process (with thread caps, CPU affinity, timeouts,
            and respawn offload).
        manages_subprocesses: Whether the environment implementation already
            owns its own internal subprocesses (such as :class:`BatchVectorEnv`
            or an internal :class:`ProcessEnv`); :class:`EnvServer` forwards
            ``process`` tuning to it rather than wrapping it in another
            :class:`ProcessEnv`.
        image: OCI container image or VM artifact reference.
        command: Optional default command executed inside a sandbox.
        deps: Python dependency specifiers installed into an isolated venv.
        env_vars: Environment variables injected when launching the env.
        network: Whether outbound network access is permitted inside sandboxes.
        resources: Per-instance resource quotas.
        python: Optional Python version pin for isolated venv creation.
        verify_import: Optional Python module imported during install verify.
    """

    _SAFE_NAME_RE: ClassVar[re.Pattern[str]] = re.compile(
        r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
    )

    name: str
    mode: EnvMode = EnvMode.SESSION
    sandbox: str | None = None
    loader: EnvLoaderRef | None = None
    physical: bool = False
    process: ProcessConfig | None = None
    manages_subprocesses: bool = False
    image: str | None = None
    command: tuple[str, ...] = ()
    deps: tuple[str, ...] = ()
    env_vars: dict[str, str] = field(default_factory=dict)
    network: bool = False
    resources: ResourceSpec = field(default_factory=ResourceSpec)
    python: str | None = None
    verify_import: str | None = None

    @classmethod
    def validate_safe_name(cls, value: str, *, field_name: str) -> str:
        """Validate an identifier used in filesystem paths (no traversal or slashes)."""
        if not value or not cls._SAFE_NAME_RE.match(value) or ".." in value:
            raise ValueError(
                f"Invalid {field_name} {value!r}; expected safe identifier matching "
                f"{cls._SAFE_NAME_RE.pattern!r} without '..'."
            )
        return value

    def __post_init__(self) -> None:
        self.validate_safe_name(self.name, field_name="EnvManifest.name")
        try:
            coerced_mode = (
                self.mode if isinstance(self.mode, EnvMode) else EnvMode(self.mode)
            )
        except ValueError as exc:
            raise ValueError(
                f"Expected EnvManifest.mode in ({EnvMode.VECTOR.value!r}, "
                f"{EnvMode.SESSION.value!r}), got {self.mode!r}."
            ) from exc
        object.__setattr__(self, "mode", coerced_mode)
        if self.sandbox is not None and (
            not isinstance(self.sandbox, str) or not self.sandbox.strip()
        ):
            raise ValueError(
                f"EnvManifest.sandbox must be None or a non-empty string, got {self.sandbox!r}."
            )
        parsed_process = ProcessConfig.parse(self.process, path="EnvManifest.process")
        object.__setattr__(self, "process", parsed_process)
        if not isinstance(self.manages_subprocesses, bool):
            raise TypeError(
                f"Expected EnvManifest.manages_subprocesses to be bool, got "
                f"{type(self.manages_subprocesses).__name__} ({self.manages_subprocesses!r})."
            )
        if not isinstance(self.network, bool):
            raise TypeError(
                f"Expected EnvManifest.network to be bool, got "
                f"{type(self.network).__name__} ({self.network!r})."
            )

    @classmethod
    def embodied(
        cls,
        name: str,
        *,
        loader: EnvLoaderRef | None = None,
        physical: bool = False,
        process: ProcessConfig | Mapping[str, Any] | bool | None = None,
        manages_subprocesses: bool = False,
    ) -> EnvManifest:
        """Build a manifest for a vectorized embodied simulator or real-world env."""
        return cls(
            name=name,
            mode=EnvMode.VECTOR,
            sandbox=None,
            loader=loader,
            physical=physical,
            process=ProcessConfig.parse(process, path=f"EnvManifest({name!r}).process"),
            manages_subprocesses=manages_subprocesses,
        )

    @staticmethod
    def _import_target(ref: str, *, field_name: str) -> Any:
        if ":" not in ref:
            raise ValueError(
                f"Expected {field_name} as 'module.path:attr', got {ref!r}."
            )
        module_name, attr_path = ref.split(":", 1)
        obj: Any = importlib.import_module(module_name)
        for part in attr_path.split("."):
            obj = getattr(obj, part)
        return obj

    def resolve_loader(self) -> Any:
        """Return the raw Python class, factory, or :class:`LazyEnvLoader`."""
        if self.loader is None:
            return None
        if isinstance(self.loader, str):
            return self._import_target(self.loader, field_name="EnvManifest.loader")
        return self.loader

    def resolve_env_cls(self, env_cfg: Any = None) -> type[Any] | Callable[..., Any]:
        """Resolve the concrete environment class or instance factory."""
        loaded = self.resolve_loader()
        if loaded is None:
            raise NotImplementedError(
                f"Environment {self.name!r} has no loader configured."
            )
        if isinstance(loaded, LazyEnvLoader):
            resolver = (
                self._import_target(
                    loaded.resolve, field_name="EnvManifest.loader.lazy_resolver"
                )
                if isinstance(loaded.resolve, str)
                else loaded.resolve
            )
            return resolver(env_cfg)
        return loaded

    @staticmethod
    def _importable_ref(target: Any) -> str | None:
        """Return ``'module:qualname'`` when ``target`` is a top-level importable symbol."""
        bound_self = getattr(target, "__self__", None)
        if bound_self is not None and not isinstance(bound_self, type):
            return None
        mod = getattr(target, "__module__", None)
        qual = getattr(target, "__qualname__", None)
        if (
            not isinstance(mod, str)
            or not mod
            or not isinstance(qual, str)
            or not qual
            or not all(part.isidentifier() for part in qual.split("."))
        ):
            return None
        return f"{mod}:{qual}"

    @classmethod
    def serialize_loader(
        cls,
        loader: EnvLoaderRef | None,
        *,
        strict: bool = False,
        context: str = "EnvManifest.to_dict()",
    ) -> str | dict[str, str] | None:
        """Serialize ``loader`` to a declarative JSON/YAML reference when importable."""
        if loader is None or isinstance(loader, str):
            return loader
        if isinstance(loader, LazyEnvLoader):
            if isinstance(loader.resolve, str):
                return {"lazy_resolver": loader.resolve}
            ref = cls._importable_ref(loader.resolve)
            if ref is not None:
                return {"lazy_resolver": ref}
            if strict:
                raise ValueError(
                    f"{context} requires a top-level importable LazyEnvLoader resolver "
                    "(closures, lambdas, and bound instance methods cannot be imported across processes)."
                )
            return None
        if callable(loader):
            ref = cls._importable_ref(loader)
            if ref is not None:
                return ref
            if strict:
                raise ValueError(
                    f"{context} requires a top-level importable Env class/factory "
                    "or registered EnvManifest (closures, lambdas, and bound instance methods cannot be imported across processes)."
                )
            return None
        return None

    def to_dict(
        self,
        *,
        strict_loader: bool = False,
        context: str = "EnvManifest.to_dict()",
    ) -> dict[str, Any]:
        """Serialize declarative fields to a JSON/YAML-compatible dict."""
        data: dict[str, Any] = {
            "name": self.name,
            "mode": self.mode.value,
            "sandbox": self.sandbox,
            "image": self.image,
            "command": list(self.command),
            "deps": list(self.deps),
            "env_vars": dict(self.env_vars),
            "network": self.network,
            "resources": self.resources.to_dict(),
            "python": self.python,
            "verify_import": self.verify_import,
        }
        serialized_loader = self.serialize_loader(
            self.loader, strict=strict_loader, context=context
        )
        if serialized_loader is not None:
            data["loader"] = serialized_loader
        if self.physical:
            data["physical"] = True
        if self.process is not None:
            data["process"] = self.process.to_dict()
        if self.manages_subprocesses:
            data["manages_subprocesses"] = True
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EnvManifest:
        """Build an :class:`EnvManifest` from a dictionary (e.g. parsed YAML)."""
        raw_loader = data.get("loader")
        loader: EnvLoaderRef | None
        if isinstance(raw_loader, Mapping):
            if "lazy_resolver" not in raw_loader:
                raise ValueError(
                    f"Expected EnvManifest.loader mapping to contain 'lazy_resolver', "
                    f"got keys {sorted(raw_loader)}."
                )
            loader = LazyEnvLoader(str(raw_loader["lazy_resolver"]))
        else:
            loader = raw_loader
        raw_sandbox = data.get("sandbox")
        sandbox = (
            str(raw_sandbox).strip()
            if raw_sandbox is not None and str(raw_sandbox).strip()
            else None
        )
        return cls(
            name=str(data["name"]),
            mode=EnvMode(data.get("mode") or EnvMode.SESSION.value),
            sandbox=sandbox,
            loader=loader,
            physical=bool(data.get("physical", False)),
            process=ProcessConfig.parse(
                data.get("process"), path="EnvManifest.process"
            ),
            manages_subprocesses=bool(data.get("manages_subprocesses", False)),
            image=data.get("image"),
            command=tuple(data.get("command", ())),
            deps=tuple(data.get("deps", ())),
            env_vars={str(k): str(v) for k, v in (data.get("env_vars") or {}).items()},
            network=bool(data.get("network", False)),
            resources=ResourceSpec.from_dict(data.get("resources")),
            python=data.get("python"),
            verify_import=data.get("verify_import"),
        )

    @classmethod
    def read_raw_yaml(cls, path: str | Path) -> dict[str, Any]:
        """Parse and validate a ``manifest.yaml`` file as a raw mapping."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(
                f"Expected YAML mapping in {path}, got {type(raw).__name__}."
            )
        return raw

    @classmethod
    def from_yaml(cls, path: str | Path) -> EnvManifest:
        """Load an :class:`EnvManifest` from a ``manifest.yaml`` file."""
        return cls.from_dict(cls.read_raw_yaml(path))

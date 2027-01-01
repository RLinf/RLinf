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

"""Declarative environment manifest and shared pure-Python config helpers."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import yaml


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping or attribute-based config object."""
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def to_plain_data(value: Any) -> Any:
    """Convert OmegaConf containers and Paths into JSON-serializable plain structures."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except ImportError:
        pass
    if isinstance(value, Mapping):
        return {str(k): to_plain_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_data(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def import_target(ref: str, *, field_name: str = "target") -> Any:
    """Import ``'module.path:attr'`` (supporting dotted attributes like ``Cls.from_cfg``)."""
    if ":" not in ref:
        raise ValueError(f"Expected {field_name} as 'module.path:attr', got {ref!r}.")
    module_name, attr_path = ref.split(":", 1)
    obj: Any = importlib.import_module(module_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


@dataclass(frozen=True)
class LazyEnvLoader:
    """Explicit lazy environment class loader ``(env_cfg) -> env_cls``.

    Accepts either a top-level callable or a ``"module.path:attr"`` import
    string (loaded lazily on first resolution so out-of-tree venv modules are
    not imported on the host before launch).
    """

    resolve: Callable[[Any], type[Any]] | str
    explicit_max_clients: bool = True


EnvLoaderRef = type[Any] | LazyEnvLoader | Callable[..., Any] | str


@dataclass(frozen=True)
class ResourceSpec:
    """Enforced per-instance sandbox resource quotas.

    Attributes:
        cpu: CPU core quota.
        memory_mb: Memory limit in MiB.
        pids_limit: Maximum process count inside the sandbox.
    """

    cpu: float = 1.0
    memory_mb: int = 1024
    pids_limit: int = 256

    def __post_init__(self) -> None:
        if self.cpu <= 0:
            raise ValueError(f"Expected resources.cpu > 0, got {self.cpu}.")
        if self.memory_mb <= 0:
            raise ValueError(f"Expected resources.memory_mb > 0, got {self.memory_mb}.")
        if self.pids_limit <= 0:
            raise ValueError(
                f"Expected resources.pids_limit > 0, got {self.pids_limit}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize resource limits to a plain dictionary."""
        return {
            "cpu": self.cpu,
            "memory_mb": self.memory_mb,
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
            pids_limit=int(data.get("pids_limit", 256)),
        )


@dataclass(frozen=True)
class EnvManifest:
    """Install and runtime manifest for an embodied simulator or agentic sandbox.

    Attributes:
        name: Unique environment name (e.g. ``"maniskill"``, ``"shell"``).
        batched: Whether one environment instance natively manages multiple
            parallel environments (such as a :class:`VectorEnv` simulator).
        sandbox: Optional default sandbox type name (e.g. ``"process"``, ``"local"``,
            ``"nono"``, ``"bwrap"``, ``"container"``), named ``{role: sandbox_type}``
            mapping for multi-sandbox :class:`AgentEnv` tasks, or ``None`` for
            unsandboxed in-process execution.
        loader: Python class, :class:`LazyEnvLoader`, callable factory, or
            ``"module.path:Attr"`` import string (when loaded from YAML/JSON on disk).
        physical: Whether this environment controls physical hardware (real robots).
        max_clients: Maximum concurrent clients per hosted instance (``None``
            for shared unlimited concurrency, ``1`` for exclusive single-client
            ownership).
        image: OCI container image reference for container sandboxes.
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
    batched: bool = False
    sandbox: str | dict[str, str] | None = None
    loader: EnvLoaderRef | None = None
    physical: bool = False
    max_clients: int | None = 1
    image: str | None = None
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
        if not isinstance(self.batched, bool):
            raise TypeError(
                f"Expected EnvManifest.batched to be bool, got "
                f"{type(self.batched).__name__} ({self.batched!r})."
            )
        if self.sandbox is not None:
            if isinstance(self.sandbox, str):
                cleaned = self.sandbox.strip()
                if not cleaned:
                    raise ValueError(
                        f"EnvManifest.sandbox must be None, a non-empty string, or a "
                        f"non-empty {{role: type}} mapping, got {self.sandbox!r}."
                    )
                if cleaned != self.sandbox:
                    object.__setattr__(self, "sandbox", cleaned)
            elif isinstance(self.sandbox, Mapping):
                if not self.sandbox:
                    raise ValueError(
                        "EnvManifest.sandbox mapping must be non-empty; use None for unsandboxed."
                    )
                normalized_sbs: dict[str, str] = {}
                for role, sb_type in self.sandbox.items():
                    if not isinstance(role, str) or not role.strip():
                        raise ValueError(
                            f"Expected non-empty sandbox role name in EnvManifest.sandbox, "
                            f"got {role!r}."
                        )
                    role_name = role.strip()
                    self.validate_safe_name(
                        role_name, field_name="EnvManifest.sandbox role"
                    )
                    if not isinstance(sb_type, str) or not sb_type.strip():
                        raise ValueError(
                            f"Expected non-empty sandbox type for EnvManifest.sandbox[{role_name!r}], "
                            f"got {sb_type!r}."
                        )
                    normalized_sbs[role_name] = sb_type.strip()
                object.__setattr__(self, "sandbox", normalized_sbs)
            else:
                raise ValueError(
                    f"EnvManifest.sandbox must be None, a non-empty string, or a "
                    f"{{role: type}} mapping, got {self.sandbox!r}."
                )
        if not isinstance(self.network, bool):
            raise TypeError(
                f"Expected EnvManifest.network to be bool, got "
                f"{type(self.network).__name__} ({self.network!r})."
            )
        if self.max_clients is not None and (
            isinstance(self.max_clients, bool)
            or not isinstance(self.max_clients, int)
            or self.max_clients <= 0
        ):
            raise ValueError(
                f"Expected EnvManifest.max_clients to be None or a positive int, "
                f"got {self.max_clients!r}."
            )
        if self.physical and self.max_clients != 1:
            raise ValueError(
                f"Physical environment {self.name!r} requires max_clients = 1, "
                f"got {self.max_clients!r}."
            )

    def resolve_loader(self) -> Any:
        """Return the raw Python class, factory, or :class:`LazyEnvLoader`."""
        if self.loader is None:
            return None
        if isinstance(self.loader, str):
            return import_target(self.loader, field_name="EnvManifest.loader")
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
                import_target(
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
    ) -> str | dict[str, Any] | None:
        """Serialize ``loader`` to a declarative JSON/YAML reference when importable."""
        if loader is None or isinstance(loader, str):
            return loader
        if isinstance(loader, LazyEnvLoader):
            ref = (
                loader.resolve
                if isinstance(loader.resolve, str)
                else cls._importable_ref(loader.resolve)
            )
            if ref is not None:
                out: dict[str, Any] = {"lazy_resolver": ref}
                if not loader.explicit_max_clients:
                    out["explicit_max_clients"] = False
                return out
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
            "batched": self.batched,
            "sandbox": dict(self.sandbox)
            if isinstance(self.sandbox, dict)
            else self.sandbox,
            "image": self.image,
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
        if self.max_clients != 1:
            data["max_clients"] = self.max_clients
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
            loader = LazyEnvLoader(
                str(raw_loader["lazy_resolver"]),
                explicit_max_clients=bool(raw_loader.get("explicit_max_clients", True)),
            )
        else:
            loader = raw_loader
        raw_sandbox = data.get("sandbox")
        sandbox: Any
        if raw_sandbox is None:
            sandbox = None
        elif isinstance(raw_sandbox, Mapping):
            sandbox = dict(raw_sandbox)
        elif isinstance(raw_sandbox, str):
            sb_str = raw_sandbox.strip()
            sandbox = sb_str if sb_str else None
        else:
            sandbox = raw_sandbox
        raw_batched = data.get("batched", False)
        if raw_batched is None:
            raw_batched = False
        if not isinstance(raw_batched, bool):
            raise TypeError(
                f"Expected EnvManifest.batched to be bool, got "
                f"{type(raw_batched).__name__} ({raw_batched!r})."
            )
        return cls(
            name=str(data["name"]),
            batched=raw_batched,
            sandbox=sandbox,
            loader=loader,
            physical=bool(data.get("physical", False)),
            max_clients=data["max_clients"] if "max_clients" in data else 1,
            image=data.get("image"),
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

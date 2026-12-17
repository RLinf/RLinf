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
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import yaml

EnvMode = Literal["vector", "session"]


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
    def from_dict(cls, data: dict[str, Any] | None) -> ResourceSpec:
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
    """Declarative specification for an embodied simulator or agentic sandbox.

    Attributes:
        name: Unique environment name (e.g. ``"maniskill"``, ``"swe_bench"``).
        mode: Native interaction style (``"vector"`` or ``"session"``).
        sandbox: Default sandbox type name (e.g. ``"venv"``, ``"nono"``, ``"bwrap"``,
            ``"container"``).
        loader: Python class/factory or ``"module.path:Attr"`` import target.
        class_resolver: Optional config-aware resolver ``(env_cfg) -> env_cls``
            (or ``"module.path:fn"``) when the concrete class depends on config.
        action_preparer: Optional callable or ``"module.path:fn"`` formatting policy actions.
        config_hook: Optional config validation/derivation hook or ``"module.path:fn"``.
        supports_offload: Whether ``enable_offload: true`` is supported for this env.
        skip_intermediate_renders_default: Default ``skip_intermediate_renders`` value
            for simulators that support skipping intermediate camera renders, or ``None``.
        physical: Whether this environment controls physical hardware (real robots).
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
    mode: EnvMode = "session"
    sandbox: str = "venv"
    loader: str | Callable[..., Any] | None = None
    class_resolver: str | Callable[[Any], Any] | None = None
    action_preparer: str | Callable[..., Any] | None = None
    config_hook: str | Callable[..., None] | None = None
    supports_offload: bool = True
    skip_intermediate_renders_default: bool | None = None
    physical: bool = False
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
        if self.mode not in ("vector", "session"):
            raise ValueError(
                f"Expected EnvManifest.mode in ('vector', 'session'), got {self.mode!r}."
            )
        if not self.sandbox or not self.sandbox.strip():
            raise ValueError("EnvManifest.sandbox must be a non-empty string.")
        if not isinstance(self.network, bool):
            raise TypeError(
                f"Expected EnvManifest.network to be bool, got "
                f"{type(self.network).__name__} ({self.network!r})."
            )

    def resolve_loader(self) -> Any:
        """Import and return the Python class or factory referenced by ``loader``."""
        return self._resolve_callable_ref(self.loader, field_name="EnvManifest.loader")

    def resolve_env_cls(self, env_cfg: Any = None) -> Any:
        """Resolve the environment class or factory, using ``class_resolver`` if set."""
        if self.class_resolver is not None:
            resolver = self._resolve_callable_ref(
                self.class_resolver, field_name="EnvManifest.class_resolver"
            )
            return resolver(env_cfg)
        if self.loader is not None:
            return self.resolve_loader()
        raise NotImplementedError(
            f"Environment {self.name!r} has neither a loader nor a class_resolver."
        )

    def resolve_action_preparer(self) -> Any:
        """Import and return the callable referenced by ``action_preparer``, if set."""
        return self._resolve_callable_ref(
            self.action_preparer, field_name="EnvManifest.action_preparer"
        )

    def resolve_config_hook(self) -> Any:
        """Import and return the config hook referenced by ``config_hook``, if set."""
        return self._resolve_callable_ref(
            self.config_hook, field_name="EnvManifest.config_hook"
        )

    @classmethod
    def embodied(
        cls,
        name: str,
        *,
        loader: str | Callable[..., Any] | None = None,
        class_resolver: str | Callable[[Any], Any] | None = None,
        action_preparer: str | Callable[..., Any] | None = None,
        config_hook: str | Callable[..., None] | None = None,
        supports_offload: bool = True,
        skip_intermediate_renders_default: bool | None = None,
        physical: bool = False,
    ) -> EnvManifest:
        """Build a manifest for a vectorized embodied simulator or real-world env."""
        return cls(
            name=name,
            mode="vector",
            sandbox="venv",
            loader=loader,
            class_resolver=class_resolver,
            action_preparer=action_preparer,
            config_hook=config_hook,
            supports_offload=supports_offload,
            skip_intermediate_renders_default=skip_intermediate_renders_default,
            physical=physical,
        )

    @staticmethod
    def _resolve_callable_ref(
        ref: str | Callable[..., Any] | None, *, field_name: str
    ) -> Any:
        if ref is None or callable(ref):
            return ref
        if ":" not in ref:
            raise ValueError(
                f"Expected {field_name} as 'module.path:attr', got {ref!r}."
            )
        module_name, attr_path = ref.split(":", 1)
        obj: Any = importlib.import_module(module_name)
        for part in attr_path.split("."):
            obj = getattr(obj, part)
        return obj

    def to_dict(self) -> dict[str, Any]:
        """Serialize declarative fields to a JSON/YAML-compatible dict."""
        data: dict[str, Any] = {
            "name": self.name,
            "mode": self.mode,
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
        if isinstance(self.loader, str):
            data["loader"] = self.loader
        if isinstance(self.class_resolver, str):
            data["class_resolver"] = self.class_resolver
        if isinstance(self.action_preparer, str):
            data["action_preparer"] = self.action_preparer
        if isinstance(self.config_hook, str):
            data["config_hook"] = self.config_hook
        if not self.supports_offload:
            data["supports_offload"] = False
        if self.skip_intermediate_renders_default is not None:
            data["skip_intermediate_renders_default"] = (
                self.skip_intermediate_renders_default
            )
        if self.physical:
            data["physical"] = True
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnvManifest:
        """Build an :class:`EnvManifest` from a dictionary (e.g. parsed YAML)."""
        raw_skip = data.get("skip_intermediate_renders_default")
        return cls(
            name=str(data["name"]),
            mode=data.get("mode", "session"),
            sandbox=str(data.get("sandbox", "venv")),
            loader=data.get("loader"),
            class_resolver=data.get("class_resolver"),
            action_preparer=data.get("action_preparer"),
            config_hook=data.get("config_hook"),
            supports_offload=bool(data.get("supports_offload", True)),
            skip_intermediate_renders_default=(
                bool(raw_skip) if raw_skip is not None else None
            ),
            physical=bool(data.get("physical", False)),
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
    def from_yaml(cls, path: str | Path) -> EnvManifest:
        """Load an :class:`EnvManifest` from a ``manifest.yaml`` file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(
                f"Expected YAML mapping in {path}, got {type(raw).__name__}."
            )
        return cls.from_dict(raw)

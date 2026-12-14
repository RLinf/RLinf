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

"""Unified environment registry supporting in-tree and out-of-tree registration.

External environments can register through any of three zero-fork mechanisms:

1. Python packages exposing ``[project.entry-points."rlinf.envs"]`` (auto-loaded
   on first lookup with no environment variables required).
2. ``RLINF_EXT_MODULE`` pointing to a local Python module with ``register()``
   (shared with ``rlinf.scheduler.cluster.load_user_extension_module`` so
   ``register()`` executes once per process).
3. Declarative ``manifest.yaml`` entries recorded in ``<dir>/registry.json``.
"""

from __future__ import annotations

import importlib.metadata
import json
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from rlinf.scheduler.cluster.utils import load_user_extension_module
from rlinf.utils.logging import get_logger

from .install.manifest import EnvManifest, EnvMode, ResourceSpec

logger = get_logger()


class EnvRegistry:
    """Process-local registry resolving built-in, plugin, and installed envs."""

    ENTRY_POINT_GROUP: ClassVar[str] = "rlinf.envs"

    _LOCK: ClassVar[threading.RLock] = threading.RLock()
    _MANIFESTS: ClassVar[dict[str, EnvManifest]] = {}
    _ENTRY_POINTS_LOADED: ClassVar[bool] = False
    _BUILTINS: ClassVar[dict[str, EnvManifest]] = {
        "python_sandbox": EnvManifest(
            name="python_sandbox",
            mode="session",
            sandbox="nono",
            command=("python3",),
            network=False,
        ),
        "swe_bench": EnvManifest(
            name="swe_bench",
            mode="session",
            sandbox="container",
            network=False,
            resources=ResourceSpec(cpu=2.0, memory_mb=4096, pids_limit=512),
        ),
        "osworld": EnvManifest(
            name="osworld",
            mode="session",
            sandbox="crosvm",
            network=False,
            resources=ResourceSpec(cpu=2.0, memory_mb=4096, kvm=True, disk_mb=8192),
        ),
    }

    @classmethod
    def register(
        cls,
        manifest_or_name: EnvManifest | str,
        *,
        mode: EnvMode = "session",
        sandbox: str = "venv",
        loader: str | Callable[..., Any] | None = None,
        action_preparer: str | Callable[..., Any] | None = None,
        image: str | None = None,
        command: tuple[str, ...] = (),
        deps: tuple[str, ...] = (),
        env_vars: dict[str, str] | None = None,
        network: bool = False,
        resources: ResourceSpec | None = None,
        force: bool = False,
    ) -> Any:
        """Register an environment manifest directly or as a class/factory decorator.

        Args:
            manifest_or_name: Complete :class:`EnvManifest` or an env name string.
                When given a name without ``loader``, ``image``, or ``command``,
                returns a decorator binding the decorated callable as ``loader``.
            mode: Native interaction style (``"vector"`` or ``"session"``).
            sandbox: Default sandbox driver name.
            loader: Class, factory callable, or ``"module:attr"`` path.
            action_preparer: Optional callable or ``"module:attr"`` formatting actions.
            image: Optional container or VM image URI.
            command: Optional default command inside a sandbox.
            deps: Python dependency specifiers for isolated venv installs.
            env_vars: Environment variables injected at launch.
            network: Whether outbound network is allowed.
            resources: Per-instance resource quotas.
            force: Whether to overwrite an existing registration with the same name.

        Returns:
            The registered :class:`EnvManifest`, or a decorator when used as
            ``@EnvRegistry.register("my_env", ...)``.
        """
        if isinstance(manifest_or_name, EnvManifest):
            cls._store(manifest_or_name, force=force)
            return manifest_or_name

        name = manifest_or_name
        if loader is not None or image is not None or command:
            manifest = EnvManifest(
                name=name,
                mode=mode,
                sandbox=sandbox,
                loader=loader,
                action_preparer=action_preparer,
                image=image,
                command=command,
                deps=deps,
                env_vars=dict(env_vars) if env_vars else {},
                network=network,
                resources=resources or ResourceSpec(),
            )
            cls._store(manifest, force=force)
            return manifest

        def _decorator(target: Callable[..., Any]) -> Callable[..., Any]:
            manifest = EnvManifest(
                name=name,
                mode=mode,
                sandbox=sandbox,
                loader=target,
                action_preparer=action_preparer,
                image=image,
                command=command,
                deps=deps,
                env_vars=dict(env_vars) if env_vars else {},
                network=network,
                resources=resources or ResourceSpec(),
            )
            cls._store(manifest, force=force)
            return target

        return _decorator

    @classmethod
    def _store(cls, manifest: EnvManifest, *, force: bool) -> None:
        with cls._LOCK:
            if manifest.name in cls._MANIFESTS and not force:
                raise ValueError(
                    f"Environment {manifest.name!r} is already registered; pass "
                    "force=True to override."
                )
            cls._MANIFESTS[manifest.name] = manifest

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove a registered environment manifest if present."""
        with cls._LOCK:
            cls._MANIFESTS.pop(name, None)

    @classmethod
    def load_external(cls) -> None:
        """Load external environment plugins from entry points and ``RLINF_EXT_MODULE``."""
        with cls._LOCK:
            if not cls._ENTRY_POINTS_LOADED:
                for ep in importlib.metadata.entry_points(group=cls.ENTRY_POINT_GROUP):
                    try:
                        loaded = ep.load()
                        if isinstance(loaded, EnvManifest):
                            cls.register(loaded, force=True)
                        elif callable(loaded):
                            maybe_manifest = loaded()
                            if isinstance(maybe_manifest, EnvManifest):
                                cls.register(maybe_manifest, force=True)
                    except Exception as exc:
                        logger.warning(
                            "Failed loading rlinf.envs entry point %r: %s", ep.name, exc
                        )
                cls._ENTRY_POINTS_LOADED = True

        # Share the scheduler's per-process RLINF_EXT_MODULE loader so register()
        # executes once per module across Worker init, validate_cfg, and EnvRegistry.
        load_user_extension_module(logger=logger)

    @staticmethod
    def _read_dir_entry(name: str, env_dir: str | Path | None) -> dict[str, Any] | None:
        if env_dir is None:
            return None
        registry_file = Path(env_dir).expanduser().resolve() / "registry.json"
        if not registry_file.is_file():
            return None
        data = json.loads(registry_file.read_text(encoding="utf-8"))
        env_entry = (data.get("envs") or {}).get(name)
        return env_entry if isinstance(env_entry, dict) else None

    @classmethod
    def get_installed_sandbox(
        cls, name: str, *, env_dir: str | Path | None = None
    ) -> str | None:
        """Return the sandbox driver recorded when ``name`` was installed in ``env_dir``."""
        entry = cls._read_dir_entry(name, env_dir)
        if entry is None:
            return None
        installed_sb = entry.get("sandbox")
        return str(installed_sb) if installed_sb else None

    @classmethod
    def _load_dir_manifest(
        cls, name: str, env_dir: str | Path | None
    ) -> EnvManifest | None:
        env_entry = cls._read_dir_entry(name, env_dir)
        if not env_entry or "manifest" not in env_entry:
            return None
        manifest = EnvManifest.from_dict(env_entry["manifest"])
        installed_sb = env_entry.get("sandbox")
        if installed_sb and str(installed_sb) != manifest.sandbox:
            manifest = replace(manifest, sandbox=str(installed_sb))
        return manifest

    @classmethod
    def resolve_supported_env_type(
        cls,
        name: str,
        *,
        env_dir: str | Path | None = None,
    ) -> Any:
        """Resolve ``name`` to a built-in :class:`SupportedEnvType` or validate via :class:`EnvRegistry`.

        Returns the :class:`SupportedEnvType` member for built-in environments, or
        ``None`` when ``name`` is an external environment registered in
        :class:`EnvRegistry` (in-process, entry points, ``RLINF_EXT_MODULE``, or
        installed under ``env_dir``). Raises :class:`ValueError` if unknown.
        """
        from . import SupportedEnvType

        try:
            return SupportedEnvType(name)
        except ValueError:
            pass
        try:
            cls.get(name, env_dir=env_dir)
        except KeyError as exc:
            raise ValueError(
                f"{name!r} is not a valid SupportedEnvType or registered EnvRegistry environment."
            ) from exc
        return None

    @staticmethod
    def _builtin_embodied_manifest(name: str) -> EnvManifest | None:
        from . import SupportedEnvType

        try:
            SupportedEnvType(name)
        except ValueError:
            return None
        return EnvManifest(
            name=name,
            mode="vector",
            sandbox="venv",
        )

    @classmethod
    def get(
        cls,
        name: str,
        *,
        env_dir: str | Path | None = None,
    ) -> EnvManifest:
        """Resolve an environment manifest by name across all registration sources.

        Lookup order:
        1. Explicitly registered manifests (in-process, entry points, ``RLINF_EXT_MODULE``).
        2. Installed declarative manifests in ``<env_dir>/registry.json``.
        3. Built-in sandbox manifests and built-in embodied ``SupportedEnvType`` entries.

        Raises:
            KeyError: If no environment matches ``name``.
        """
        cls.load_external()
        with cls._LOCK:
            registered = cls._MANIFESTS.get(name)
        if registered is not None:
            return registered

        from_dir = cls._load_dir_manifest(name, env_dir)
        if from_dir is not None:
            return from_dir

        if name in cls._BUILTINS:
            return cls._BUILTINS[name]

        builtin = cls._builtin_embodied_manifest(name)
        if builtin is not None:
            return builtin

        available = cls.list_envs(env_dir=env_dir)
        raise KeyError(
            f"Unknown environment {name!r}; available environments: {available}."
        )

    @classmethod
    def list_envs(cls, *, env_dir: str | Path | None = None) -> list[str]:
        """Return sorted names of all discoverable environments."""
        cls.load_external()
        with cls._LOCK:
            names = set(cls._MANIFESTS) | set(cls._BUILTINS)
        if env_dir is not None:
            registry_file = Path(env_dir).expanduser() / "registry.json"
            if registry_file.is_file():
                data = json.loads(registry_file.read_text(encoding="utf-8"))
                names.update((data.get("envs") or {}).keys())
        from . import SupportedEnvType

        names.update(member.value for member in SupportedEnvType)
        return sorted(names)

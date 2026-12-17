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

Environments can be passed directly as Python classes to :class:`EnvServer`, or
registered for name/YAML/CLI lookup through any of four zero-fork mechanisms:

1. Direct registration via :func:`register_env` / :meth:`EnvRegistry.register`.
2. Python packages exposing ``[project.entry-points."rlinf.envs"]``.
3. ``RLINF_EXT_MODULE`` pointing to a module with ``register()`` (shared with
   ``rlinf.scheduler.cluster.load_user_extension_module`` when installed).
4. Declarative ``manifest.yaml`` entries recorded in ``<dir>/registry.json``.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from .builtins import BUILTIN_ENV_MANIFESTS, resolve_env_alias
from .env import load_env_extension_modules
from .install.manifest import EnvManifest, EnvMode, ResourceSpec

logger = logging.getLogger(__name__)


class EnvRegistry:
    """Process-local registry resolving built-in, plugin, and installed envs."""

    ENTRY_POINT_GROUP: ClassVar[str] = "rlinf.envs"

    _LOCK: ClassVar[threading.RLock] = threading.RLock()
    _MANIFESTS: ClassVar[dict[str, EnvManifest]] = {}
    _ENTRY_POINTS_LOADED: ClassVar[bool] = False
    _BUILTINS: ClassVar[dict[str, EnvManifest]] = BUILTIN_ENV_MANIFESTS

    @classmethod
    def register(
        cls,
        manifest: EnvManifest,
        *,
        override: bool = False,
    ) -> EnvManifest:
        """Register a declarative :class:`EnvManifest` in the process registry."""
        if not isinstance(manifest, EnvManifest):
            raise TypeError(
                f"Expected EnvManifest in EnvRegistry.register(), got {type(manifest).__name__}; "
                "use @register_env(...) to register an environment class or factory."
            )
        cls._register_manifest(manifest, override=override)
        return manifest

    @classmethod
    def _register_manifest(cls, manifest: EnvManifest, *, override: bool) -> None:
        with cls._LOCK:
            if not override and manifest.name in cls._MANIFESTS:
                raise ValueError(
                    f"Environment {manifest.name!r} is already registered; "
                    "pass override=True to replace it."
                )
            cls._MANIFESTS[manifest.name] = manifest

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove a dynamically registered environment (idempotent)."""
        with cls._LOCK:
            cls._MANIFESTS.pop(name, None)

    @classmethod
    def is_builtin(cls, name: object) -> bool:
        """Return whether ``name`` resolves to a built-in manifest."""
        return resolve_env_alias(name, warn=False) in cls._BUILTINS

    @classmethod
    def is_builtin_manifest(cls, manifest: EnvManifest) -> bool:
        """Return whether ``manifest`` equals the unmodified built-in manifest for its name."""
        canonical = resolve_env_alias(manifest.name, warn=False)
        builtin = cls._BUILTINS.get(canonical)
        return builtin is not None and manifest == builtin

    @classmethod
    def has_registered_override(cls, name: object) -> bool:
        """Return whether ``name`` has an explicit in-process registration."""
        canonical = resolve_env_alias(name, warn=False)
        with cls._LOCK:
            return canonical in cls._MANIFESTS

    @classmethod
    def load_external(cls) -> None:
        """Load ``rlinf.envs`` entry points and ``RLINF_EXT_MODULE`` once per process."""
        with cls._LOCK:
            if not cls._ENTRY_POINTS_LOADED:
                for ep in importlib.metadata.entry_points(group=cls.ENTRY_POINT_GROUP):
                    try:
                        loaded = ep.load()
                        if isinstance(loaded, EnvManifest):
                            cls._MANIFESTS.setdefault(loaded.name, loaded)
                        elif callable(loaded):
                            result = loaded()
                            if isinstance(result, EnvManifest):
                                cls._MANIFESTS.setdefault(result.name, result)
                    except Exception as exc:
                        logger.warning(
                            "Failed loading rlinf.envs entry point %r: %s", ep.name, exc
                        )
                cls._ENTRY_POINTS_LOADED = True

        load_env_extension_modules(logger)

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
        """Return the sandbox type recorded when ``name`` was installed in ``env_dir``."""
        canonical = resolve_env_alias(name, warn=False)
        entry = cls._read_dir_entry(canonical, env_dir)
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
        raw = env_entry["manifest"]
        if not isinstance(raw, dict):
            return None
        manifest = EnvManifest.from_dict(raw)
        builtin = cls._BUILTINS.get(name)
        if (
            builtin is not None
            and not raw.get("loader")
            and not raw.get("class_resolver")
        ):
            # Installed built-in slots may only record install metadata (e.g.
            # deps/sandbox/python) or pre-Phase-2 manifests; inherit omitted
            # built-in runtime hooks unless explicitly overridden in the entry.
            overrides: dict[str, Any] = {}
            for field_name in (
                "mode",
                "loader",
                "class_resolver",
                "action_preparer",
                "config_hook",
                "supports_offload",
                "skip_intermediate_renders_default",
                "physical",
            ):
                if field_name not in raw or raw[field_name] is None:
                    overrides[field_name] = getattr(builtin, field_name)
            if overrides:
                manifest = replace(manifest, **overrides)
        installed_sb = env_entry.get("sandbox")
        if installed_sb and str(installed_sb) != manifest.sandbox:
            manifest = replace(manifest, sandbox=str(installed_sb))
        return manifest

    @classmethod
    def get(
        cls,
        name: object,
        *,
        env_dir: str | Path | None = None,
    ) -> EnvManifest:
        """Resolve an environment manifest by name across all registration sources.

        Lookup order:
        1. Explicitly registered manifests (in-process, entry points, ``RLINF_EXT_MODULE``).
        2. Installed declarative manifests in ``<env_dir>/registry.json``.
        3. Built-in manifests (all embodied simulators, real-world tasks, and sandboxes).

        Raises:
            KeyError: If no environment matches ``name``.
        """
        cls.load_external()
        canonical = resolve_env_alias(name)
        with cls._LOCK:
            registered = cls._MANIFESTS.get(canonical)
        if registered is not None:
            return registered

        from_dir = cls._load_dir_manifest(canonical, env_dir)
        if from_dir is not None:
            return from_dir

        if canonical in cls._BUILTINS:
            return cls._BUILTINS[canonical]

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
        return sorted(names)


def register_env(
    name: str,
    *,
    mode: EnvMode = "session",
    sandbox: str = "venv",
    class_resolver: str | Callable[[Any], Any] | None = None,
    action_preparer: str | Callable[..., Any] | None = None,
    config_hook: str | Callable[..., None] | None = None,
    supports_offload: bool = True,
    skip_intermediate_renders_default: bool | None = None,
    physical: bool = False,
    image: str | None = None,
    command: tuple[str, ...] = (),
    deps: tuple[str, ...] = (),
    env_vars: dict[str, str] | None = None,
    network: bool = False,
    resources: ResourceSpec | None = None,
    python: str | None = None,
    verify_import: str | None = None,
    override: bool = False,
) -> Callable[[Any], Any]:
    """Decorator registering an environment class or factory in :class:`EnvRegistry`."""

    def _decorator(target: Any) -> Any:
        manifest = EnvManifest(
            name=name,
            mode=mode,
            sandbox=sandbox,
            loader=target,
            class_resolver=class_resolver,
            action_preparer=action_preparer,
            config_hook=config_hook,
            supports_offload=supports_offload,
            skip_intermediate_renders_default=skip_intermediate_renders_default,
            physical=physical,
            image=image,
            command=tuple(command),
            deps=tuple(deps),
            env_vars=dict(env_vars or {}),
            network=network,
            resources=resources or ResourceSpec(),
            python=python,
            verify_import=verify_import,
        )
        EnvRegistry.register(manifest, override=override)
        return target

    return _decorator

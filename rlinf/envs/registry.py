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

"""Unified environment registry supporting in-tree and out-of-tree registration."""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
import json
import logging
import pkgutil
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from rlinf.utils.ext_module import load_user_extension_module

from .env import EnvConfigPolicy
from .manifest import EnvManifest, LazyEnvLoader, ResourceSpec

logger = logging.getLogger(__name__)

EnvClsT = TypeVar("EnvClsT", bound=Callable[..., Any])


class EnvRegistry:
    """Process-local registry resolving in-tree, plugin, and installed envs."""

    ENTRY_POINT_GROUP: ClassVar[str] = "rlinf.envs"

    _LOCK: ClassVar[threading.RLock] = threading.RLock()
    _MANIFESTS: ClassVar[dict[str, EnvManifest]] = {}
    _CONFIG_POLICIES: ClassVar[dict[str, EnvConfigPolicy]] = {}
    _DISCOVERED: ClassVar[dict[str, EnvManifest]] = {}
    _DISCOVERED_POLICIES: ClassVar[dict[str, EnvConfigPolicy]] = {}
    _BUILTINS_LOADED: ClassVar[bool] = False
    _ENTRY_POINTS_LOADED: ClassVar[bool] = False
    _DEFAULT_CONFIG_POLICY: ClassVar[EnvConfigPolicy] = EnvConfigPolicy()

    @staticmethod
    def _is_builtin_module(mod_name: str | None) -> bool:
        if not mod_name:
            return False
        return mod_name in (
            "rlinf.envs.shell_env",
            "rlinf.envs.real",
        ) or mod_name.startswith("rlinf.envs.sim.")

    @classmethod
    def register(
        cls,
        manifest: EnvManifest,
        *,
        config_policy: EnvConfigPolicy | None = None,
        override: bool = False,
    ) -> EnvManifest:
        """Register a declarative :class:`EnvManifest` in the process registry."""
        if not isinstance(manifest, EnvManifest):
            raise TypeError(
                f"Expected EnvManifest in EnvRegistry.register(), got {type(manifest).__name__}; "
                "use @register_env(...) to register an environment class or factory."
            )
        cls._register_manifest(
            manifest,
            config_policy=config_policy,
            override=override,
            builtin=False,
        )
        return manifest

    @classmethod
    def _register_manifest(
        cls,
        manifest: EnvManifest,
        *,
        config_policy: EnvConfigPolicy | None,
        override: bool,
        builtin: bool,
    ) -> None:
        with cls._LOCK:
            if builtin:
                if not override and manifest.name in cls._DISCOVERED:
                    raise ValueError(
                        f"Built-in environment {manifest.name!r} is already registered; "
                        "pass override=True to replace it."
                    )
                cls._DISCOVERED[manifest.name] = manifest
                if config_policy is not None:
                    cls._DISCOVERED_POLICIES[manifest.name] = config_policy
                elif override:
                    cls._DISCOVERED_POLICIES.pop(manifest.name, None)
                return

            if not override and manifest.name in cls._MANIFESTS:
                raise ValueError(
                    f"Environment {manifest.name!r} is already registered; "
                    "pass override=True to replace it."
                )
            cls._MANIFESTS[manifest.name] = manifest
            if config_policy is not None:
                cls._CONFIG_POLICIES[manifest.name] = config_policy
            elif override:
                cls._CONFIG_POLICIES.pop(manifest.name, None)

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove a dynamically registered environment (idempotent)."""
        with cls._LOCK:
            cls._MANIFESTS.pop(name, None)
            cls._CONFIG_POLICIES.pop(name, None)

    @classmethod
    def _load_builtins(cls) -> None:
        """Auto-discover in-tree environments under ``rlinf.envs`` once per process."""
        if cls._BUILTINS_LOADED:
            return
        with cls._LOCK:
            if cls._BUILTINS_LOADED:
                return
            import rlinf.envs.sim as sim_pkg

            builtin_modules = [
                "rlinf.envs.shell_env",
                "rlinf.envs.real",
                *(
                    info.name
                    for info in pkgutil.iter_modules(
                        sim_pkg.__path__, prefix=f"{sim_pkg.__name__}."
                    )
                    if info.ispkg and not info.name.rsplit(".", 1)[-1].startswith("_")
                ),
            ]
            for mod_name in builtin_modules:
                importlib.import_module(mod_name)
            cls._BUILTINS_LOADED = True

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

        load_user_extension_module(logger)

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
    def from_raw_manifest(cls, raw: Mapping[str, Any]) -> EnvManifest:
        """Build an :class:`EnvManifest` from raw YAML/JSON, inheriting omitted fields."""
        cls._load_builtins()
        cls.load_external()
        manifest = EnvManifest.from_dict(raw)
        with cls._LOCK:
            base = cls._MANIFESTS.get(manifest.name) or cls._DISCOVERED.get(
                manifest.name
            )
        raw_loader = raw.get("loader")
        same_as_base_loader = (
            base is not None
            and raw_loader is not None
            and raw_loader == EnvManifest.serialize_loader(base.loader)
        )
        if base is not None and (not raw_loader or same_as_base_loader):
            # Minimal or installed manifests for registered environments may only
            # override install metadata (e.g. deps/sandbox/python); inherit omitted
            # fields and keep live in-process loader objects when unchanged.
            overrides: dict[str, Any] = {}
            for field_name in (
                "batched",
                "physical",
                "image",
                "deps",
                "network",
                "resources",
                "python",
                "verify_import",
            ):
                if field_name not in raw or raw[field_name] is None:
                    overrides[field_name] = getattr(base, field_name)
            if not raw_loader or same_as_base_loader:
                overrides["loader"] = base.loader
            if "sandbox" not in raw and base.sandbox is not None:
                overrides["sandbox"] = base.sandbox
            if "env_vars" not in raw or raw["env_vars"] is None:
                overrides["env_vars"] = dict(base.env_vars)
            elif base.env_vars:
                overrides["env_vars"] = {**base.env_vars, **manifest.env_vars}
            if overrides:
                manifest = replace(manifest, **overrides)
        return manifest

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
        manifest = cls.from_raw_manifest(raw)
        installed_sb = env_entry.get("sandbox")
        if (
            "sandbox" not in raw
            and installed_sb
            and str(installed_sb) != manifest.sandbox
        ):
            manifest = replace(manifest, sandbox=str(installed_sb))
        return manifest

    @classmethod
    def get(
        cls,
        name: str,
        *,
        env_dir: str | Path | None = None,
    ) -> EnvManifest:
        """Resolve an environment manifest by name across all registration sources.

        Lookup order:
        1. Installed declarative manifests in ``<env_dir>/registry.json`` (when ``env_dir`` is given).
        2. Explicitly registered manifests (in-process, entry points, ``RLINF_EXT_MODULE``).
        3. Auto-discovered in-tree environments under ``rlinf.envs``.

        Raises:
            KeyError: If no environment matches ``name``.
        """
        cls._load_builtins()
        cls.load_external()
        canonical = str(name)
        from_dir = cls._load_dir_manifest(canonical, env_dir)
        if from_dir is not None:
            return from_dir

        with cls._LOCK:
            registered = cls._MANIFESTS.get(canonical)
        if registered is not None:
            return registered

        with cls._LOCK:
            discovered = cls._DISCOVERED.get(canonical)
        if discovered is not None:
            return discovered

        available = cls.list_envs(env_dir=env_dir)
        raise KeyError(
            f"Unknown environment {name!r}; available environments: {available}."
        )

    @classmethod
    def get_config_policy(cls, name: str) -> EnvConfigPolicy:
        """Return the embodied training-config policy for ``name`` (or defaults)."""
        cls._load_builtins()
        cls.load_external()
        canonical = str(name)
        with cls._LOCK:
            registered = cls._CONFIG_POLICIES.get(canonical)
            if registered is not None:
                return registered
            return cls._DISCOVERED_POLICIES.get(canonical, cls._DEFAULT_CONFIG_POLICY)

    @classmethod
    def list_envs(cls, *, env_dir: str | Path | None = None) -> list[str]:
        """Return sorted names of all discoverable environments."""
        cls._load_builtins()
        cls.load_external()
        with cls._LOCK:
            names = set(cls._MANIFESTS) | set(cls._DISCOVERED)
        if env_dir is not None:
            registry_file = Path(env_dir).expanduser() / "registry.json"
            if registry_file.is_file():
                data = json.loads(registry_file.read_text(encoding="utf-8"))
                names.update((data.get("envs") or {}).keys())
        return sorted(names)


def register_env(
    name: str,
    *,
    batched: bool | None = None,
    lazy: bool = False,
    sandbox: str | None = None,
    physical: bool = False,
    config_policy: EnvConfigPolicy | None = None,
    image: str | None = None,
    deps: tuple[str, ...] = (),
    env_vars: dict[str, str] | None = None,
    network: bool = False,
    resources: ResourceSpec | None = None,
    python: str | None = None,
    verify_import: str | None = None,
    override: bool = False,
) -> Callable[[EnvClsT], EnvClsT]:
    """Decorator registering an environment class, factory, or lazy loader in :class:`EnvRegistry`.

    When decorating a class directly (``lazy=False``) and ``batched`` is omitted,
    ``batched`` is inferred as ``True`` for :class:`VectorEnv` subclasses and
    ``False`` otherwise. Set ``lazy=True`` when decorating a deferred class loader
    ``(env_cfg) -> env_cls`` so optional dependencies load only on instantiation.
    """
    if batched is not None and not isinstance(batched, bool):
        raise TypeError(
            f"Expected register_env(..., batched=...) to be bool or None, got "
            f"{type(batched).__name__} ({batched!r})."
        )

    try:
        caller_module = sys._getframe(1).f_globals.get("__name__")
    except (AttributeError, ValueError):
        caller_module = None
    is_builtin = EnvRegistry._is_builtin_module(
        caller_module if isinstance(caller_module, str) else None
    )

    def _decorator(target: EnvClsT) -> EnvClsT:
        target_obj: Any = target
        target_cls: Any = target
        while isinstance(target_cls, functools.partial):
            target_cls = target_cls.func
        if batched is not None:
            resolved_batched = batched
        elif not lazy and isinstance(target_cls, type):
            from .vector_env import VectorEnv

            resolved_batched = issubclass(target_cls, VectorEnv)
        else:
            resolved_batched = False
        loader: Any = LazyEnvLoader(target_obj) if lazy else target_obj
        resolved_physical = bool(
            physical
            or (
                not lazy
                and isinstance(target_cls, type)
                and getattr(target_cls, "physical", False)
            )
        )
        manifest = EnvManifest(
            name=name,
            batched=resolved_batched,
            sandbox=sandbox,
            loader=loader,
            physical=resolved_physical,
            image=image,
            deps=tuple(deps),
            env_vars=dict(env_vars or {}),
            network=network,
            resources=resources or ResourceSpec(),
            python=python,
            verify_import=verify_import,
        )
        EnvRegistry._register_manifest(
            manifest,
            config_policy=config_policy,
            override=override,
            builtin=is_builtin,
        )
        return target

    return _decorator

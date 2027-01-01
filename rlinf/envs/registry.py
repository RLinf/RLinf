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
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import fields as dataclass_fields
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from rlinf.utils.ext_module import load_user_extension_module

from .env import Env, EnvConfigPolicy
from .manifest import EnvManifest, LazyEnvLoader, ResourceSpec

logger = logging.getLogger(__name__)

EnvClsT = TypeVar("EnvClsT", bound=Callable[..., Any])


class EnvRegistry:
    """Process-local registry resolving in-tree, plugin, and installed envs."""

    ENTRY_POINT_GROUP: ClassVar[str] = "rlinf.envs"

    _LOCK: ClassVar[threading.RLock] = threading.RLock()
    _MANIFESTS: ClassVar[dict[str, EnvManifest]] = {}
    _CONFIG_POLICIES: ClassVar[dict[str, EnvConfigPolicy]] = {}
    _BUILTINS_LOADED: ClassVar[bool] = False
    _BUILTIN_LOADING: ClassVar[bool] = False
    _ENTRY_POINTS_LOADED: ClassVar[bool] = False
    _DEFAULT_CONFIG_POLICY: ClassVar[EnvConfigPolicy] = EnvConfigPolicy()

    @classmethod
    def discover_subpackages(
        cls,
        package_path: Iterable[str],
        package_name: str,
    ) -> None:
        """Import direct public subpackages so their ``@register_env`` decorators run."""
        for info in pkgutil.iter_modules(package_path, prefix=f"{package_name}."):
            if info.ispkg and not info.name.rsplit(".", 1)[-1].startswith("_"):
                importlib.import_module(info.name)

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
        )
        return manifest

    @classmethod
    def _register_manifest(
        cls,
        manifest: EnvManifest,
        *,
        config_policy: EnvConfigPolicy | None,
        override: bool,
    ) -> None:
        with cls._LOCK:
            # Ensure in-tree environments register before external ones so
            # overriding any existing name always requires explicit override=True
            # regardless of import order.
            if not cls._BUILTINS_LOADED and not cls._BUILTIN_LOADING:
                cls._load_builtins()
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
        """Remove a registered environment (idempotent)."""
        with cls._LOCK:
            cls._MANIFESTS.pop(name, None)
            cls._CONFIG_POLICIES.pop(name, None)

    @classmethod
    def _load_builtins(cls) -> None:
        """Auto-discover in-tree environment subpackages under ``rlinf.envs`` once per process."""
        if cls._BUILTINS_LOADED:
            return
        with cls._LOCK:
            if cls._BUILTINS_LOADED or cls._BUILTIN_LOADING:
                return
            cls._BUILTIN_LOADING = True
            try:
                import rlinf.envs as envs_pkg

                cls.discover_subpackages(envs_pkg.__path__, envs_pkg.__name__)
                cls._BUILTINS_LOADED = True
            finally:
                cls._BUILTIN_LOADING = False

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
            base = cls._MANIFESTS.get(manifest.name)
        raw_loader = raw.get("loader")
        base_serialized = (
            EnvManifest.serialize_loader(base.loader) if base is not None else None
        )
        same_as_base_loader = (
            base is not None
            and raw_loader is not None
            and (
                raw_loader == base_serialized
                or (
                    isinstance(raw_loader, Mapping)
                    and isinstance(base_serialized, Mapping)
                    and raw_loader.get("lazy_resolver") is not None
                    and raw_loader.get("lazy_resolver")
                    == base_serialized.get("lazy_resolver")
                )
            )
        )
        if base is not None and (not raw_loader or same_as_base_loader):
            # Minimal or installed manifests for registered environments may only
            # override install metadata (e.g. deps/sandbox/python); inherit omitted
            # fields and keep live in-process loader objects when unchanged.
            overrides: dict[str, Any] = {}
            special_fields = frozenset(
                {"name", "loader", "sandbox", "env_vars", "max_clients"}
            )
            for f in dataclass_fields(EnvManifest):
                if f.name in special_fields:
                    continue
                if f.name not in raw or raw[f.name] is None:
                    overrides[f.name] = getattr(base, f.name)
            if "max_clients" not in raw:
                overrides["max_clients"] = base.max_clients
                overrides["loader"] = base.loader
            elif (
                isinstance(base.loader, LazyEnvLoader)
                and not base.loader.explicit_max_clients
            ):
                overrides["loader"] = replace(base.loader, explicit_max_clients=True)
            else:
                overrides["loader"] = base.loader
            if "sandbox" not in raw and base.sandbox is not None:
                overrides["sandbox"] = (
                    dict(base.sandbox)
                    if isinstance(base.sandbox, dict)
                    else base.sandbox
                )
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
        if "sandbox" not in raw and installed_sb:
            if isinstance(installed_sb, Mapping):
                parsed_sb: str | dict[str, str] = {
                    str(k): str(v) for k, v in installed_sb.items()
                }
            else:
                parsed_sb = str(installed_sb)
            if parsed_sb != manifest.sandbox:
                manifest = replace(manifest, sandbox=parsed_sb)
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
        2. Process registry (auto-discovered in-tree envs, entry points, ``RLINF_EXT_MODULE``, and ``@register_env``).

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
            return cls._CONFIG_POLICIES.get(canonical, cls._DEFAULT_CONFIG_POLICY)

    @classmethod
    def list_envs(cls, *, env_dir: str | Path | None = None) -> list[str]:
        """Return sorted names of all discoverable environments."""
        cls._load_builtins()
        cls.load_external()
        with cls._LOCK:
            names = set(cls._MANIFESTS)
        if env_dir is not None:
            registry_file = Path(env_dir).expanduser() / "registry.json"
            if registry_file.is_file():
                data = json.loads(registry_file.read_text(encoding="utf-8"))
                names.update((data.get("envs") or {}).keys())
        return sorted(names)


_UNSET: Any = object()


def register_env(
    name: str,
    *,
    batched: bool | None = None,
    lazy: bool = False,
    sandbox: str | Mapping[str, str] | None = None,
    physical: bool = False,
    max_clients: int | None = _UNSET,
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
        loader: Any = (
            LazyEnvLoader(target_obj, explicit_max_clients=(max_clients is not _UNSET))
            if lazy
            else target_obj
        )
        resolved_physical = bool(
            physical
            or (
                not lazy
                and isinstance(target_cls, type)
                and getattr(target_cls, "physical", False)
            )
        )
        if max_clients is not _UNSET:
            resolved_max_clients: int | None = max_clients
        elif not lazy and isinstance(target_cls, type) and issubclass(target_cls, Env):
            resolved_max_clients = target_cls.max_clients
        else:
            resolved_max_clients = 1
        manifest = EnvManifest(
            name=name,
            batched=resolved_batched,
            sandbox=dict(sandbox) if isinstance(sandbox, Mapping) else sandbox,
            loader=loader,
            physical=resolved_physical,
            max_clients=resolved_max_clients,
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
        )
        return target

    return _decorator

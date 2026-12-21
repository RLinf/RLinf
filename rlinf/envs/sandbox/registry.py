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

"""Registry and host-capability validation for pluggable Sandbox classes."""

from __future__ import annotations

import importlib.metadata
import logging
import threading
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, TypeVar, overload

from rlinf.utils.ext_module import load_user_extension_module

from ..install.manifest import EnvManifest
from .base import Sandbox, SandboxCapabilities

logger = logging.getLogger(__name__)
_SandboxClsT = TypeVar("_SandboxClsT", bound=type[Sandbox])


class SandboxRegistry:
    """Process-local registry of available :class:`Sandbox` classes."""

    ENTRY_POINT_GROUP: ClassVar[str] = "rlinf.sandboxes"

    _LOCK: ClassVar[threading.RLock] = threading.RLock()
    _SANDBOXES: ClassVar[dict[str, type[Sandbox]]] = {}
    _BUILTINS_LOADED: ClassVar[bool] = False
    _ENTRY_POINTS_LOADED: ClassVar[bool] = False

    @overload
    @classmethod
    def register(
        cls,
        name: str,
        sandbox_cls: None = None,
    ) -> Callable[[_SandboxClsT], _SandboxClsT]: ...

    @overload
    @classmethod
    def register(
        cls,
        name: str,
        sandbox_cls: _SandboxClsT,
    ) -> _SandboxClsT: ...

    @classmethod
    def register(
        cls,
        name: str,
        sandbox_cls: _SandboxClsT | None = None,
    ) -> Callable[[_SandboxClsT], _SandboxClsT] | _SandboxClsT:
        """Register a :class:`Sandbox` subclass under ``name`` (decorator or direct call)."""

        def _apply(target: _SandboxClsT) -> _SandboxClsT:
            if not isinstance(target, type) or not issubclass(target, Sandbox):
                raise TypeError(
                    f"Expected a Sandbox subclass for {name!r}, got {target!r}."
                )
            target.name = name
            with cls._LOCK:
                cls._SANDBOXES[name] = target
            return target

        if sandbox_cls is not None:
            return _apply(sandbox_cls)
        return _apply

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove a sandbox class registration by name (idempotent)."""
        with cls._LOCK:
            cls._SANDBOXES.pop(name, None)

    @classmethod
    def _ensure_loaded(cls) -> None:
        with cls._LOCK:
            if not cls._BUILTINS_LOADED:
                cls._BUILTINS_LOADED = True
                # Built-ins self-register via @SandboxRegistry.register on import.
                from . import bwrap, container, local, nono, process  # noqa: F401

            if not cls._ENTRY_POINTS_LOADED:
                for ep in importlib.metadata.entry_points(group=cls.ENTRY_POINT_GROUP):
                    try:
                        loaded = ep.load()
                        if isinstance(loaded, type) and issubclass(loaded, Sandbox):
                            loaded.name = ep.name
                            cls._SANDBOXES.setdefault(ep.name, loaded)
                    except Exception as exc:
                        logger.warning(
                            "Failed loading rlinf.sandboxes entry point %r: %s",
                            ep.name,
                            exc,
                        )
                cls._ENTRY_POINTS_LOADED = True

        load_user_extension_module(logger)

    @classmethod
    def get(cls, name: str) -> type[Sandbox]:
        """Return the registered :class:`Sandbox` class for ``name``.

        Raises:
            KeyError: If no sandbox class is registered under ``name``.
        """
        cls._ensure_loaded()
        with cls._LOCK:
            sandbox_cls = cls._SANDBOXES.get(name)
            if sandbox_cls is None:
                known = sorted(cls._SANDBOXES)
                raise KeyError(
                    f"Unknown sandbox {name!r}; registered sandboxes: {known}."
                )
            return sandbox_cls

    @classmethod
    def from_config(
        cls, data: Mapping[str, Any], *, path: str = "sandboxes"
    ) -> Sandbox:
        """Instantiate a typed :class:`Sandbox` blueprint from a YAML/dict mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping with 'type' at {path}, got {data!r}.")
        sb_type = data.get("type")
        if not isinstance(sb_type, str) or not sb_type.strip():
            raise ValueError(f"Expected non-empty string {path}.type, got {sb_type!r}.")
        try:
            sandbox_cls = cls.get(sb_type.strip())
        except KeyError as exc:
            raise ValueError(f"Invalid {path}.type: {exc}") from exc
        try:
            return sandbox_cls.from_config(data)
        except TypeError as exc:
            raise ValueError(
                f"Invalid fields for {sandbox_cls.__name__} at {path}: {exc}"
            ) from exc

    @classmethod
    def list_sandboxes(cls) -> list[str]:
        """Return sorted names of all registered sandbox classes."""
        cls._ensure_loaded()
        with cls._LOCK:
            return sorted(cls._SANDBOXES)

    @classmethod
    def probe_all(cls) -> dict[str, SandboxCapabilities]:
        """Run :meth:`Sandbox.probe` across every registered sandbox class."""
        cls._ensure_loaded()
        with cls._LOCK:
            sandboxes = sorted(cls._SANDBOXES.items())
        return {name: sb_cls.probe() for name, sb_cls in sandboxes}

    @classmethod
    def resolve_with_caps(
        cls,
        manifest: EnvManifest,
        *,
        override: Sandbox | None = None,
    ) -> tuple[Sandbox | None, SandboxCapabilities | None]:
        """Validate and return ``(blueprint, capabilities)`` with a single ``probe()`` call.

        Raises:
            TypeError: If ``override`` is not a :class:`Sandbox` instance.
            ValueError: If ``override`` has already been started.
            RuntimeError: If the sandbox class is unregistered or unavailable on this host.
        """
        if override is not None:
            if not isinstance(override, Sandbox):
                raise TypeError(
                    f"Expected Sandbox instance for sandbox override, "
                    f"got {type(override).__name__} ({override!r})."
                )
            if override.is_started:
                raise ValueError(
                    f"Expected an unstarted Sandbox blueprint, got started "
                    f"{type(override).__name__} ({override.instance_id!r})."
                )
            blueprint = override.clone()
            sandbox_cls = type(blueprint)
        elif manifest.sandbox is not None:
            try:
                sandbox_cls = cls.get(manifest.sandbox)
            except KeyError as exc:
                raise RuntimeError(
                    f"Sandbox {manifest.sandbox!r} for environment {manifest.name!r} "
                    f"is unavailable: {exc}"
                ) from exc
            blueprint = sandbox_cls()
        else:
            return None, None

        caps = sandbox_cls.probe()
        if not caps.available:
            reason = caps.reason or "unavailable"
            raise RuntimeError(
                f"Sandbox {blueprint.sandbox_name!r} for environment {manifest.name!r} "
                f"is unavailable: {reason}"
            )
        return blueprint, caps

    @classmethod
    def resolve(
        cls,
        manifest: EnvManifest,
        *,
        override: Sandbox | None = None,
    ) -> Sandbox | None:
        """Validate and return an unstarted :class:`Sandbox` blueprint, or ``None`` if unsandboxed."""
        blueprint, _ = cls.resolve_with_caps(manifest, override=override)
        return blueprint

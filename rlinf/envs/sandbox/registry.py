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
import threading
from collections.abc import Mapping
from typing import Any, Callable, ClassVar, TypeVar

from rlinf.scheduler.cluster.utils import load_user_extension_module
from rlinf.utils.logging import get_logger

from ..install.manifest import EnvManifest
from .base import Sandbox, SandboxCapabilities

logger = get_logger()

_SandboxT = TypeVar("_SandboxT", bound=type[Sandbox])


class SandboxRegistry:
    """Process-local registry and host-capability validator for sandbox classes."""

    ENTRY_POINT_GROUP: ClassVar[str] = "rlinf.sandboxes"

    _LOCK: ClassVar[threading.RLock] = threading.RLock()
    _SANDBOXES: ClassVar[dict[str, type[Sandbox]]] = {}
    _BUILTINS_LOADED: ClassVar[bool] = False
    _ENTRY_POINTS_LOADED: ClassVar[bool] = False

    @classmethod
    def register(
        cls,
        name: str,
        *,
        force: bool = False,
    ) -> Callable[[_SandboxT], _SandboxT]:
        """Register a :class:`Sandbox` subclass under ``name``."""

        def _decorator(sandbox_cls: _SandboxT) -> _SandboxT:
            if not issubclass(sandbox_cls, Sandbox):
                raise TypeError(f"Expected Sandbox subclass, got {sandbox_cls!r}.")
            with cls._LOCK:
                if name in cls._SANDBOXES and not force:
                    raise ValueError(
                        f"Sandbox {name!r} is already registered; pass "
                        "force=True to override."
                    )
                sandbox_cls.name = name
                cls._SANDBOXES[name] = sandbox_cls
            return sandbox_cls

        return _decorator

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove a sandbox registration if present."""
        with cls._LOCK:
            cls._SANDBOXES.pop(name, None)

    @classmethod
    def _ensure_loaded(cls) -> None:
        with cls._LOCK:
            if not cls._BUILTINS_LOADED:
                from . import (  # noqa: F401
                    bwrap,
                    container,
                    desktop,
                    nono,
                    remote,
                    venv,
                    vm,
                )

                cls._BUILTINS_LOADED = True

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

        # Share the scheduler's per-process RLINF_EXT_MODULE loader outside cls._LOCK
        # so @SandboxRegistry.register calls inside the extension module cannot deadlock.
        load_user_extension_module(logger=logger)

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
    def resolve(
        cls,
        manifest: EnvManifest,
        *,
        override: Sandbox | None = None,
    ) -> Sandbox:
        """Validate that the selected sandbox is available and return an unstarted blueprint.

        Args:
            manifest: Target environment manifest declaring its default sandbox type.
            override: Explicit unstarted :class:`Sandbox` instance overriding ``manifest.sandbox``.

        Returns:
            Fresh unstarted :class:`Sandbox` instance ready to clone per lease.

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
        else:
            try:
                sandbox_cls = cls.get(manifest.sandbox)
            except KeyError as exc:
                raise RuntimeError(
                    f"Sandbox {manifest.sandbox!r} for environment {manifest.name!r} "
                    f"is unavailable: {exc}"
                ) from exc
            blueprint = sandbox_cls()

        caps = sandbox_cls.probe()
        if not caps.available:
            reason = caps.reason or "unavailable"
            raise RuntimeError(
                f"Sandbox {blueprint.sandbox_name!r} for environment {manifest.name!r} "
                f"is unavailable: {reason}"
            )
        return blueprint

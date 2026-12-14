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

"""Registry and host-capability validation for pluggable SandboxDriver plugins."""

from __future__ import annotations

import importlib.metadata
import threading
from typing import Callable, ClassVar, TypeVar

from rlinf.utils.logging import get_logger

from ..install.manifest import EnvManifest
from .base import SandboxCapabilities, SandboxDriver

logger = get_logger()

_DriverT = TypeVar("_DriverT", bound=type[SandboxDriver])


class SandboxRegistry:
    """Process-local registry and host-capability validator for sandbox drivers."""

    ENTRY_POINT_GROUP: ClassVar[str] = "rlinf.sandboxes"

    _LOCK: ClassVar[threading.RLock] = threading.RLock()
    _DRIVERS: ClassVar[dict[str, type[SandboxDriver]]] = {}
    _BUILTINS_LOADED: ClassVar[bool] = False
    _ENTRY_POINTS_LOADED: ClassVar[bool] = False

    @classmethod
    def register(
        cls,
        name: str,
        *,
        force: bool = False,
    ) -> Callable[[_DriverT], _DriverT]:
        """Register a :class:`SandboxDriver` subclass under ``name``."""

        def _decorator(driver_cls: _DriverT) -> _DriverT:
            if not issubclass(driver_cls, SandboxDriver):
                raise TypeError(f"Expected SandboxDriver subclass, got {driver_cls!r}.")
            with cls._LOCK:
                if name in cls._DRIVERS and not force:
                    raise ValueError(
                        f"Sandbox driver {name!r} is already registered; pass "
                        "force=True to override."
                    )
                driver_cls.name = name
                cls._DRIVERS[name] = driver_cls
            return driver_cls

        return _decorator

    @classmethod
    def unregister(cls, name: str) -> None:
        """Remove a sandbox driver registration if present."""
        with cls._LOCK:
            cls._DRIVERS.pop(name, None)

    @classmethod
    def _ensure_loaded(cls) -> None:
        with cls._LOCK:
            if not cls._BUILTINS_LOADED:
                from . import bwrap, container, nono, venv  # noqa: F401

                cls._BUILTINS_LOADED = True

            if not cls._ENTRY_POINTS_LOADED:
                for ep in importlib.metadata.entry_points(group=cls.ENTRY_POINT_GROUP):
                    try:
                        loaded = ep.load()
                        if isinstance(loaded, type) and issubclass(
                            loaded, SandboxDriver
                        ):
                            loaded.name = ep.name
                            cls._DRIVERS.setdefault(ep.name, loaded)
                    except Exception as exc:
                        logger.warning(
                            "Failed loading rlinf.sandboxes entry point %r: %s",
                            ep.name,
                            exc,
                        )
                cls._ENTRY_POINTS_LOADED = True

    @classmethod
    def get(cls, name: str) -> type[SandboxDriver]:
        """Return the registered :class:`SandboxDriver` class for ``name``.

        Raises:
            KeyError: If no sandbox driver is registered under ``name``.
        """
        cls._ensure_loaded()
        with cls._LOCK:
            driver = cls._DRIVERS.get(name)
            if driver is None:
                known = sorted(cls._DRIVERS)
                raise KeyError(
                    f"Unknown sandbox driver {name!r}; registered drivers: {known}."
                )
            return driver

    @classmethod
    def list_sandboxes(cls) -> list[str]:
        """Return sorted names of all registered sandbox drivers."""
        cls._ensure_loaded()
        with cls._LOCK:
            return sorted(cls._DRIVERS)

    @classmethod
    def probe_all(cls) -> dict[str, SandboxCapabilities]:
        """Run :meth:`SandboxDriver.probe` across every registered driver."""
        cls._ensure_loaded()
        with cls._LOCK:
            drivers = sorted(cls._DRIVERS.items())
        return {name: drv.probe() for name, drv in drivers}

    @classmethod
    def resolve(
        cls,
        manifest: EnvManifest,
        *,
        override: str | None = None,
    ) -> type[SandboxDriver]:
        """Validate that the explicitly chosen sandbox driver is available on this host.

        Args:
            manifest: Target environment manifest declaring its default sandbox type.
            override: Explicit sandbox type overriding ``manifest.sandbox``.

        Returns:
            Available :class:`SandboxDriver` subclass.

        Raises:
            RuntimeError: If the named sandbox driver is unregistered or unavailable.
        """
        target = override if override is not None else manifest.sandbox
        try:
            driver_cls = cls.get(target)
        except KeyError as exc:
            raise RuntimeError(
                f"Sandbox {target!r} for environment {manifest.name!r} is unavailable: {exc}"
            ) from exc
        caps = driver_cls.probe()
        if not caps.available:
            reason = caps.reason or "unavailable"
            raise RuntimeError(
                f"Sandbox {target!r} for environment {manifest.name!r} is unavailable: {reason}"
            )
        return driver_cls

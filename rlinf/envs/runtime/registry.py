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

"""Registry and host-aware resolution for pluggable RuntimeDriver plugins."""

from __future__ import annotations

import importlib.metadata
from typing import Callable, TypeVar

from rlinf.utils.logging import get_logger

from ..manifest import EnvManifest
from .base import RuntimeCapabilities, RuntimeDriver

logger = get_logger()

RUNTIME_ENTRY_POINT_GROUP = "rlinf.runtimes"

_RUNTIME_REGISTRY: dict[str, type[RuntimeDriver]] = {}
_BUILTINS_LOADED = False
_ENTRY_POINTS_LOADED = False

_DriverT = TypeVar("_DriverT", bound=type[RuntimeDriver])


def register_runtime(
    name: str,
    *,
    force: bool = False,
) -> Callable[[_DriverT], _DriverT]:
    """Register a :class:`RuntimeDriver` subclass under ``name``.

    Args:
        name: Unique runtime identifier (for example ``"nono"``, ``"bwrap"``).
        force: Whether to overwrite an existing driver with the same name.

    Returns:
        Class decorator registering the driver.
    """

    def _decorator(driver_cls: _DriverT) -> _DriverT:
        if not issubclass(driver_cls, RuntimeDriver):
            raise TypeError(f"Expected RuntimeDriver subclass, got {driver_cls!r}.")
        if name in _RUNTIME_REGISTRY and not force:
            raise ValueError(
                f"Runtime driver {name!r} is already registered; pass "
                "force=True to override."
            )
        driver_cls.name = name
        _RUNTIME_REGISTRY[name] = driver_cls
        return driver_cls

    return _decorator


def unregister_runtime(name: str) -> None:
    """Remove a runtime driver registration if present."""
    _RUNTIME_REGISTRY.pop(name, None)


def _ensure_runtimes_loaded() -> None:
    global _BUILTINS_LOADED, _ENTRY_POINTS_LOADED
    if not _BUILTINS_LOADED:
        _BUILTINS_LOADED = True
        from . import bwrap, container, nono, venv  # noqa: F401

    if not _ENTRY_POINTS_LOADED:
        _ENTRY_POINTS_LOADED = True
        for ep in importlib.metadata.entry_points(group=RUNTIME_ENTRY_POINT_GROUP):
            try:
                loaded = ep.load()
                if isinstance(loaded, type) and issubclass(loaded, RuntimeDriver):
                    loaded.name = ep.name
                    _RUNTIME_REGISTRY.setdefault(ep.name, loaded)
            except Exception as exc:
                logger.warning(
                    "Failed loading rlinf.runtimes entry point %r: %s", ep.name, exc
                )


def get_runtime_driver(name: str) -> type[RuntimeDriver]:
    """Return the registered :class:`RuntimeDriver` class for ``name``.

    Raises:
        KeyError: If no runtime driver is registered under ``name``.
    """
    _ensure_runtimes_loaded()
    driver = _RUNTIME_REGISTRY.get(name)
    if driver is None:
        known = sorted(_RUNTIME_REGISTRY)
        raise KeyError(f"Unknown runtime driver {name!r}; registered drivers: {known}.")
    return driver


def list_runtimes() -> list[str]:
    """Return sorted names of all registered runtime drivers."""
    _ensure_runtimes_loaded()
    return sorted(_RUNTIME_REGISTRY)


def probe_all_runtimes() -> dict[str, RuntimeCapabilities]:
    """Run :meth:`RuntimeDriver.probe` across every registered driver."""
    _ensure_runtimes_loaded()
    return {name: cls.probe() for name, cls in sorted(_RUNTIME_REGISTRY.items())}


def resolve_runtime_driver(
    manifest: EnvManifest,
    *,
    override: str | None = None,
) -> type[RuntimeDriver]:
    """Select the first available runtime driver for ``manifest`` on this host.

    Args:
        manifest: Target environment manifest declaring primary and fallback
            runtimes.
        override: Explicit runtime name requested by the caller. When set,
            only this runtime is checked (no silent fallback).

    Returns:
        Available :class:`RuntimeDriver` subclass.

    Raises:
        RuntimeError: If no candidate runtime is available on the host.
    """
    candidates = (
        (override,)
        if override is not None
        else (manifest.runtime, *manifest.fallback_runtimes)
    )
    failures: list[str] = []
    for name in candidates:
        try:
            driver_cls = get_runtime_driver(name)
        except KeyError as exc:
            failures.append(f"{name}: {exc}")
            continue
        caps = driver_cls.probe()
        if caps.available:
            return driver_cls
        failures.append(f"{name}: {caps.reason or 'unavailable'}")

    details = "; ".join(failures)
    raise RuntimeError(
        f"No available runtime for environment {manifest.name!r} "
        f"(tried {list(candidates)}): {details}"
    )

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

"""Shared lazy class registry and extension-module loader utilities."""

import os
import sys
from collections.abc import Mapping
from importlib import import_module
from typing import Any, Callable, Optional, Union

ClassLoader = Callable[[], type]
_RegistryEntry = Union[type, ClassLoader, tuple[str, str]]

_LOADED_EXT_CACHE: Optional[tuple[tuple[str, ...], tuple[Any, ...]]] = None
_MISSING = object()


def load_extension_module() -> None:
    """Load ``RLINF_EXT_MODULE`` once per process when configured.

    Short-circuits without importing ``rlinf.scheduler.cluster`` (or ``ray``)
    when ``RLINF_EXT_MODULE`` is unset or whitespace-only, and reuses a
    zero-lock cache after initial loading completes.
    """
    global _LOADED_EXT_CACHE
    ext_spec = os.environ.get("RLINF_EXT_MODULE", "").strip()
    if not ext_spec:
        return
    module_names = tuple(m.strip() for m in ext_spec.split(",") if m.strip())
    if not module_names:
        return
    cached = _LOADED_EXT_CACHE
    if (
        cached is not None
        and cached[0] == module_names
        and all(
            sys.modules.get(name) is mod for name, mod in zip(module_names, cached[1])
        )
    ):
        return
    from rlinf.scheduler.cluster.utils import (
        _LOADED_EXT_MODULES,
        load_user_extension_module,
    )

    load_user_extension_module()
    loaded_mods = tuple(sys.modules.get(name) for name in module_names)
    if all(mod is not None and mod in _LOADED_EXT_MODULES for mod in loaded_mods):
        _LOADED_EXT_CACHE = (module_names, loaded_mods)


def load_class_by_path(module_name: str, class_name: str) -> type:
    """Import ``module_name`` and return attribute ``class_name``."""
    module = import_module(module_name)
    return getattr(module, class_name)


def _make_lazy_class_loader(module_name: str, class_name: str) -> ClassLoader:
    """Create a zero-argument lazy class loader for ``module_name:class_name``."""

    def _load() -> type:
        return load_class_by_path(module_name, class_name)

    return _load


class LazyClassRegistry(dict):
    """Dictionary-compatible lazy class registry with ``RLINF_EXT_MODULE`` support.

    Entries may be registered as classes, zero-argument loader callables, or
    legacy ``(module_name, class_name)`` tuples. Read methods resolve entries to
    classes while keeping ``keys()``, ``__iter__``, ``__len__``, ``__repr__``,
    and membership checks lazy.
    """

    def __init__(self, *, kind: str, base_cls: Optional[type] = None):
        super().__init__()
        self._kind = kind
        self._base_cls = base_cls

    def _normalize_key(self, key: Any) -> str:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{self._kind} name must be a non-empty string.")
        return key.strip()

    def _validate_resolved_class(self, resolved: Any, key: str) -> type:
        if not isinstance(resolved, type):
            raise TypeError(
                f"{self._kind} loader for {key!r} must return a class, "
                f"got {type(resolved).__name__}."
            )
        if self._base_cls is not None and not issubclass(resolved, self._base_cls):
            raise TypeError(
                f"{self._kind} {key!r} must be a subclass of "
                f"{self._base_cls.__name__}, got {resolved.__name__}."
            )
        return resolved

    def _validate_target(self, target: Any, key: str) -> None:
        if isinstance(target, type):
            self._validate_resolved_class(target, key)
            return
        if (
            isinstance(target, tuple)
            and len(target) == 2
            and all(isinstance(part, str) and part.strip() for part in target)
        ):
            return
        if self._base_cls is not None and isinstance(target, self._base_cls):
            raise TypeError(
                f"{self._kind} {key!r} must be a {self._base_cls.__name__} "
                f"subclass or zero-arg loader callable, got an instance of "
                f"{type(target).__name__}."
            )
        if not callable(target):
            raise TypeError(
                f"{self._kind} {key!r} must be a class or zero-arg loader "
                f"callable, got {type(target).__name__}."
            )

    def _resolve_entry(self, entry: _RegistryEntry, key: str) -> type:
        if isinstance(entry, type):
            return self._validate_resolved_class(entry, key)
        if (
            isinstance(entry, tuple)
            and len(entry) == 2
            and all(isinstance(part, str) and part.strip() for part in entry)
        ):
            return self._validate_resolved_class(
                load_class_by_path(entry[0].strip(), entry[1].strip()), key
            )
        if callable(entry):
            return self._validate_resolved_class(entry(), key)
        raise TypeError(
            f"Invalid {self._kind} registry entry for {key!r}: "
            f"expected a class or loader callable, got {type(entry).__name__}."
        )

    def register(
        self,
        name: str,
        target: Union[type, ClassLoader],
        *,
        force: bool = False,
    ) -> None:
        """Register a class or lazy loader under ``name``."""
        key = self._normalize_key(name)
        self._validate_target(target, key)
        if not force and dict.__contains__(self, key):
            raise ValueError(
                f"{self._kind} {key!r} is already registered. "
                "Set force=True to override it."
            )
        dict.__setitem__(self, key, target)

    def register_lazy(
        self,
        name: str,
        module_name: str,
        class_name: str,
        *,
        force: bool = False,
    ) -> None:
        """Register a lazy ``(module_name, class_name)`` entry under ``name``."""
        self.register(
            name,
            _make_lazy_class_loader(module_name, class_name),
            force=force,
        )

    def resolve(self, name: str) -> type:
        """Load extensions and return the registered class for ``name``."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Unsupported {self._kind} type: {name!r}")
        key = name.strip()
        load_extension_module()
        if not dict.__contains__(self, key):
            raise ValueError(
                f"Unsupported {self._kind} type: {key!r}. "
                f"Available: {sorted(dict.keys(self))}"
            )
        return self._resolve_entry(dict.__getitem__(self, key), key)

    def __setitem__(self, key: str, value: _RegistryEntry) -> None:
        normalized = self._normalize_key(key)
        self._validate_target(value, normalized)
        dict.__setitem__(self, normalized, value)

    def __delitem__(self, key: str) -> None:
        if not isinstance(key, str) or not key.strip():
            raise KeyError(key)
        load_extension_module()
        dict.__delitem__(self, key.strip())

    def update(self, *args: Any, **kwargs: Any) -> None:
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 arguments, got {len(args)}")
        if args:
            other = args[0]
            if hasattr(other, "keys"):
                for k in other.keys():
                    self[k] = other[k]
            else:
                for k, v in other:
                    self[k] = v
        for k, v in kwargs.items():
            self[k] = v

    def __ior__(self, other: Any) -> "LazyClassRegistry":
        if not isinstance(other, Mapping):
            return NotImplemented
        self.update(other)
        return self

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str) or not key.strip():
            return False
        load_extension_module()
        return dict.__contains__(self, key.strip())

    def __getitem__(self, key: str) -> type:
        if not isinstance(key, str) or not key.strip():
            raise KeyError(key)
        normalized = key.strip()
        load_extension_module()
        return self._resolve_entry(dict.__getitem__(self, normalized), normalized)

    def get(self, key: str, default: Any = None) -> Any:
        if not isinstance(key, str) or not key.strip():
            return default
        normalized = key.strip()
        load_extension_module()
        if not dict.__contains__(self, normalized):
            return default
        return self._resolve_entry(dict.__getitem__(self, normalized), normalized)

    def pop(self, key: str, default: Any = _MISSING) -> Any:
        if not isinstance(key, str) or not key.strip():
            if default is _MISSING:
                raise KeyError(key)
            return default
        normalized = key.strip()
        load_extension_module()
        if not dict.__contains__(self, normalized):
            if default is _MISSING:
                raise KeyError(key)
            return default
        resolved = self._resolve_entry(dict.__getitem__(self, normalized), normalized)
        dict.__delitem__(self, normalized)
        return resolved

    def popitem(self) -> tuple[str, type]:
        load_extension_module()
        if not dict.__len__(self):
            raise KeyError("popitem(): dictionary is empty")
        key = next(reversed(dict.keys(self)))
        resolved = self._resolve_entry(dict.__getitem__(self, key), key)
        dict.__delitem__(self, key)
        return key, resolved

    def setdefault(self, key: str, default: Any = None) -> type:
        normalized = self._normalize_key(key)
        load_extension_module()
        if dict.__contains__(self, normalized):
            return self._resolve_entry(dict.__getitem__(self, normalized), normalized)
        self._validate_target(default, normalized)
        dict.__setitem__(self, normalized, default)
        return self._resolve_entry(default, normalized)

    def keys(self):
        load_extension_module()
        return super().keys()

    def __iter__(self):
        load_extension_module()
        return super().__iter__()

    def __len__(self) -> int:
        load_extension_module()
        return super().__len__()

    def values(self) -> list[type]:
        load_extension_module()
        return [
            self._resolve_entry(dict.__getitem__(self, k), k) for k in dict.keys(self)
        ]

    def items(self) -> list[tuple[str, type]]:
        load_extension_module()
        return [
            (k, self._resolve_entry(dict.__getitem__(self, k), k))
            for k in dict.keys(self)
        ]

    def copy(self) -> dict[str, type]:
        return dict(self.items())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mapping):
            return NotImplemented
        load_extension_module()
        other_keys = set(other.keys())
        self_keys = set(dict.keys(self))
        if self_keys != other_keys:
            return False
        return all(
            self._resolve_entry(dict.__getitem__(self, k), k) == other[k]
            for k in self_keys
        )

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return NotImplemented
        return not result

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(kind={self._kind!r}, "
            f"keys={list(dict.keys(self))!r})"
        )


__all__ = [
    "ClassLoader",
    "LazyClassRegistry",
    "load_class_by_path",
    "load_extension_module",
]

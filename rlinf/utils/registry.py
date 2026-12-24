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

"""Shared lazy class registry utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, MutableMapping
from importlib import import_module
from typing import Any, Generic, TypeVar, overload

from rlinf.utils.ext_module import load_user_extension_module

_ClassT = TypeVar("_ClassT")
_ClsT = TypeVar("_ClsT", bound=type)
_DefaultT = TypeVar("_DefaultT")

ClassLoader = Callable[[], type[_ClassT]]


def load_class_by_path(module_name: str, class_name: str) -> type[Any]:
    """Import ``module_name`` and return attribute ``class_name``."""
    module = import_module(module_name)
    return getattr(module, class_name)


def _make_lazy_class_loader(module_name: str, class_name: str) -> ClassLoader[Any]:
    """Create a zero-argument lazy class loader for ``module_name:class_name``."""

    def _load() -> type[Any]:
        return load_class_by_path(module_name, class_name)

    return _load


class LazyClassRegistry(MutableMapping[str, type[_ClassT]], Generic[_ClassT]):
    """Mapping-compatible lazy class registry with ``RLINF_EXT_MODULE`` support.

    Entries may be registered as classes, zero-argument loader callables, or
    legacy ``(module_name, class_name)`` tuples. Read methods resolve entries to
    classes while keeping ``keys()``, ``__iter__``, ``__len__``, ``__repr__``,
    and membership checks lazy.
    """

    def __init__(
        self,
        *,
        kind: str,
        base_cls: type[_ClassT] | None = None,
        case_insensitive: bool = False,
    ) -> None:
        self._kind = kind
        self._base_cls = base_cls
        self._case_insensitive = case_insensitive
        self._entries: dict[str, type[_ClassT] | ClassLoader[_ClassT]] = {}

    def _format_key(self, key: str) -> str:
        normalized = key.strip()
        return normalized.lower() if self._case_insensitive else normalized

    def _normalize_key(self, key: Any) -> str:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{self._kind} name must be a non-empty string.")
        return self._format_key(key)

    def _validate_resolved_class(self, resolved: Any, key: str) -> type[_ClassT]:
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

    def _coerce_target(
        self, target: Any, key: str
    ) -> type[_ClassT] | ClassLoader[_ClassT]:
        if isinstance(target, type):
            return self._validate_resolved_class(target, key)
        if (
            isinstance(target, tuple)
            and len(target) == 2
            and all(isinstance(part, str) and part.strip() for part in target)
        ):
            return _make_lazy_class_loader(target[0].strip(), target[1].strip())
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
        return target

    def _resolve_entry(
        self, entry: type[_ClassT] | ClassLoader[_ClassT], key: str
    ) -> type[_ClassT]:
        if isinstance(entry, type):
            return self._validate_resolved_class(entry, key)
        return self._validate_resolved_class(entry(), key)

    def register(
        self,
        name: str,
        target: type[_ClassT] | ClassLoader[_ClassT] | tuple[str, str],
        *,
        force: bool = False,
    ) -> None:
        """Register a class or lazy loader under ``name``."""
        key = self._normalize_key(name)
        entry = self._coerce_target(target, key)
        if not force and key in self._entries:
            raise ValueError(
                f"{self._kind} {key!r} is already registered. "
                "Set force=True to override it."
            )
        self._entries[key] = entry

    def decorator(
        self,
        name: str,
        *,
        force: bool = False,
    ) -> Callable[[_ClsT], _ClsT]:
        """Return a class decorator that registers the decorated class under ``name``."""
        key = self._normalize_key(name)

        def _register(cls: _ClsT) -> _ClsT:
            if not isinstance(cls, type):
                raise TypeError(
                    f"{self._kind} {key!r} must be a class, got {type(cls).__name__}."
                )
            self.register(key, cls, force=force)
            return cls

        return _register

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

    def resolve(self, name: str) -> type[_ClassT]:
        """Load extensions and return the registered class for ``name``."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Unsupported {self._kind} type: {name!r}")
        key = self._format_key(name)
        load_user_extension_module()
        if key not in self._entries:
            raise ValueError(
                f"Unsupported {self._kind} type: {key!r}. "
                f"Available: {sorted(self._entries)}"
            )
        return self._resolve_entry(self._entries[key], key)

    def clear(self) -> None:
        """Remove all registered entries without resolving lazy loaders."""
        self._entries.clear()

    def __setitem__(
        self,
        key: str,
        value: type[_ClassT] | ClassLoader[_ClassT] | tuple[str, str],
    ) -> None:
        normalized = self._normalize_key(key)
        self._entries[normalized] = self._coerce_target(value, normalized)

    def __delitem__(self, key: str) -> None:
        if not isinstance(key, str) or not key.strip():
            raise KeyError(key)
        load_user_extension_module()
        del self._entries[self._format_key(key)]

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str) or not key.strip():
            return False
        load_user_extension_module()
        return self._format_key(key) in self._entries

    def __getitem__(self, key: str) -> type[_ClassT]:
        if not isinstance(key, str) or not key.strip():
            raise KeyError(key)
        normalized = self._format_key(key)
        load_user_extension_module()
        return self._resolve_entry(self._entries[normalized], normalized)

    def __iter__(self) -> Iterator[str]:
        load_user_extension_module()
        return iter(self._entries)

    def __len__(self) -> int:
        load_user_extension_module()
        return len(self._entries)

    @overload
    def get(self, key: str) -> type[_ClassT] | None: ...

    @overload
    def get(self, key: str, default: _DefaultT) -> type[_ClassT] | _DefaultT: ...

    def get(self, key: str, default: Any = None) -> Any:
        if not isinstance(key, str) or not key.strip():
            return default
        normalized = self._format_key(key)
        load_user_extension_module()
        if normalized not in self._entries:
            return default
        return self._resolve_entry(self._entries[normalized], normalized)

    def popitem(self) -> tuple[str, type[_ClassT]]:
        load_user_extension_module()
        if not self._entries:
            raise KeyError("popitem(): dictionary is empty")
        key = next(reversed(self._entries))
        resolved = self._resolve_entry(self._entries[key], key)
        del self._entries[key]
        return key, resolved

    def setdefault(
        self,
        key: str,
        default: type[_ClassT] | ClassLoader[_ClassT] | tuple[str, str] | None = None,
    ) -> type[_ClassT]:
        normalized = self._normalize_key(key)
        load_user_extension_module()
        if normalized in self._entries:
            return self._resolve_entry(self._entries[normalized], normalized)
        entry = self._coerce_target(default, normalized)
        resolved = self._resolve_entry(entry, normalized)
        self._entries[normalized] = entry
        return resolved

    def copy(self) -> dict[str, type[_ClassT]]:
        """Return a plain dict of resolved classes."""
        return dict(self.items())

    def __ior__(
        self,
        other: Mapping[str, type[_ClassT] | ClassLoader[_ClassT] | tuple[str, str]],
    ) -> LazyClassRegistry[_ClassT]:
        if not isinstance(other, Mapping):
            return NotImplemented
        self.update(other)
        return self

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(kind={self._kind!r}, keys={list(self._entries)!r})"
        )


__all__ = [
    "ClassLoader",
    "LazyClassRegistry",
    "load_class_by_path",
]

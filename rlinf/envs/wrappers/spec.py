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

"""Generic wrapper specification, runtime context, and config composition."""

from __future__ import annotations

import contextlib
import functools
import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, overload

from ..manifest import EnvManifest, cfg_get, import_target, to_plain_data


@dataclass(frozen=True)
class WrapperContext:
    """Per-instance runtime context injected into wrappers declaring ``wrapper_ctx``."""

    num_envs: int = 1
    env_index: int = 0
    rank: int = 0
    seed_offset: int = 0


@dataclass(frozen=True)
class WrapperSpec:
    """Declarative, serializable wrapper specification ``target(env, *args, **kwargs)``.

    ``target`` may be a wrapper class, factory callable, or ``"module.path:Attr"``
    import string. String targets resolve lazily when applied so optional
    dependencies (such as ``torch`` or ``imageio``) load only when used.
    """

    target: type[Any] | Callable[..., Any] | str
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    args: tuple[Any, ...] = ()
    name: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.target, str):
            if not self.target.strip() or ":" not in self.target:
                raise ValueError(
                    f"Expected WrapperSpec.target as 'module.path:attr' or callable, "
                    f"got {self.target!r}."
                )
        elif not callable(self.target):
            raise TypeError(
                f"Expected callable or 'module.path:attr' for WrapperSpec.target, "
                f"got {type(self.target).__name__} ({self.target!r})."
            )
        if not isinstance(self.kwargs, Mapping):
            raise TypeError(
                f"Expected mapping for WrapperSpec.kwargs, got {type(self.kwargs).__name__}."
            )
        if not isinstance(self.args, Sequence) or isinstance(self.args, (str, bytes)):
            raise TypeError(
                f"Expected sequence for WrapperSpec.args, got {type(self.args).__name__}."
            )
        if self.name is not None and (
            not isinstance(self.name, str) or not self.name.strip()
        ):
            raise ValueError(
                f"Expected None or non-empty string for WrapperSpec.name, got {self.name!r}."
            )
        object.__setattr__(self, "kwargs", dict(self.kwargs))
        object.__setattr__(self, "args", tuple(self.args))

    @property
    def display_name(self) -> str:
        """Short human-readable name shown in ``/health``, ``EnvClient.wrappers``, and banners."""
        if self.name is not None:
            return self.name
        if isinstance(self.target, str):
            attr = self.target.rsplit(":", 1)[-1]
            return attr.split(".", 1)[0]
        bound_self = getattr(self.target, "__self__", None)
        if isinstance(bound_self, type):
            return bound_self.__name__
        return getattr(self.target, "__name__", type(self.target).__name__)

    def resolve_target(self) -> Callable[..., Any]:
        """Resolve ``target`` to a Python callable."""
        if isinstance(self.target, str):
            return import_target(self.target, field_name="WrapperSpec.target")
        return self.target

    def resolve_wrapper_class(self) -> type[Any] | None:
        """Return the underlying wrapper class when ``target`` is a class or classmethod."""
        fn = self.resolve_target()
        if isinstance(fn, type):
            return fn
        bound_self = getattr(fn, "__self__", None)
        if isinstance(bound_self, type):
            return bound_self
        return None

    @staticmethod
    def _accepts_wrapper_ctx(fn: Callable[..., Any]) -> bool:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        return "wrapper_ctx" in sig.parameters

    def apply(self, env: Any, ctx: WrapperContext | None = None) -> Any:
        """Wrap ``env`` with ``target(env, *args, **kwargs)``, injecting ``wrapper_ctx`` if declared."""
        fn = self.resolve_target()
        call_kwargs = dict(self.kwargs)
        if (
            ctx is not None
            and "wrapper_ctx" not in call_kwargs
            and self._accepts_wrapper_ctx(fn)
        ):
            call_kwargs["wrapper_ctx"] = ctx
        return fn(env, *self.args, **call_kwargs)

    def to_dict(self, *, context: str = "WrapperSpec.to_dict()") -> dict[str, Any]:
        """Serialize to a JSON-compatible dict for isolated venvs and Ray shards."""
        target_ref = EnvManifest.serialize_loader(
            self.target, strict=True, context=context
        )
        data: dict[str, Any] = {"target": target_ref}
        if self.args:
            data["args"] = [to_plain_data(a) for a in self.args]
        if self.kwargs:
            data["kwargs"] = {str(k): to_plain_data(v) for k, v in self.kwargs.items()}
        if self.name is not None:
            data["name"] = self.name
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WrapperSpec:
        """Build a :class:`WrapperSpec` from a serialized dict or YAML entry."""
        if "target" not in data:
            raise ValueError(
                f"Expected 'target' key in wrapper config, got keys {sorted(data)}."
            )
        raw_kwargs = data.get("kwargs")
        if raw_kwargs is not None and not isinstance(raw_kwargs, Mapping):
            raise TypeError(
                f"Expected mapping for wrapper 'kwargs', got {type(raw_kwargs).__name__}."
            )
        kwargs: dict[str, Any] = dict(raw_kwargs) if raw_kwargs is not None else {}
        for key, val in data.items():
            if key not in ("target", "args", "kwargs", "name"):
                kwargs[str(key)] = val
        raw_args = data.get("args", ())
        if isinstance(raw_args, (str, bytes)) or not isinstance(raw_args, Sequence):
            raise TypeError(
                f"Expected sequence for wrapper 'args', got {type(raw_args).__name__}."
            )
        return cls(
            target=data["target"],
            kwargs=kwargs,
            args=tuple(raw_args),
            name=data.get("name"),
        )

    @classmethod
    def from_value(cls, item: WrapperLike) -> WrapperSpec:
        """Normalize a callable, :func:`functools.partial`, mapping, string, or :class:`WrapperSpec`."""
        if isinstance(item, cls):
            return item
        if isinstance(item, functools.partial):
            return cls(
                target=item.func,
                kwargs=dict(item.keywords or {}),
                args=tuple(item.args),
            )
        if isinstance(item, Mapping):
            return cls.from_dict(item)
        if isinstance(item, str):
            return cls(target=item)
        if callable(item):
            return cls(target=item)
        raise TypeError(
            f"Expected WrapperSpec, callable, mapping, or 'module:attr' string in "
            f"wrappers, got {type(item).__name__} ({item!r})."
        )


WrapperLike = WrapperSpec | Callable[..., Any] | Mapping[str, Any] | str


def normalize_wrappers(
    wrappers: Sequence[WrapperLike] | None,
) -> tuple[WrapperSpec, ...]:
    """Normalize an optional wrapper sequence into immutable :class:`WrapperSpec` entries."""
    if not wrappers:
        return ()
    if isinstance(wrappers, (str, bytes, Mapping)) or not isinstance(
        wrappers, Sequence
    ):
        raise TypeError(
            f"Expected a sequence of wrappers, got {type(wrappers).__name__}."
        )
    return tuple(WrapperSpec.from_value(item) for item in wrappers)


@overload
def apply_wrappers(
    env: Any,
    wrappers: Sequence[WrapperSpec],
    ctx: WrapperContext | None = None,
    *,
    return_layers: Literal[False] = False,
) -> Any: ...


@overload
def apply_wrappers(
    env: Any,
    wrappers: Sequence[WrapperSpec],
    ctx: WrapperContext | None = None,
    *,
    return_layers: Literal[True],
) -> tuple[Any, tuple[Any, ...]]: ...


def apply_wrappers(
    env: Any,
    wrappers: Sequence[WrapperSpec],
    ctx: WrapperContext | None = None,
    *,
    return_layers: bool = False,
) -> Any:
    """Wrap ``env`` through ``wrappers`` in order (innermost first, outermost last)."""
    wrapped = env
    built: list[Any] = []
    try:
        for spec in wrappers:
            wrapped = spec.apply(wrapped, ctx=ctx)
            built.append(wrapped)
    except BaseException:
        for layer in reversed([env, *built]):
            close_fn = getattr(layer, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()
                break
        raise
    if return_layers:
        return wrapped, tuple(reversed([env, *built]))
    return wrapped


def build_wrappers_from_cfg(
    env_cfg: Any,
    *,
    delay_sampler: Any = None,
    video_sub_dir: str | None = None,
    rank: int | None = None,
) -> list[WrapperSpec]:
    """Assemble ordered server-side :class:`WrapperSpec` entries from an env YAML config.

    Supports both standard embodied config blocks (``delay_sampler``,
    ``video_cfg``, ``data_collection``) and generic declarative ``wrappers:``
    entries (``target: "pkg.mod:WrapperClass"`` plus keyword arguments).
    """
    specs: list[WrapperSpec] = []

    if delay_sampler:
        specs.append(
            WrapperSpec(
                target="rlinf.envs.wrappers.insert_delay:InsertDelay.from_cfg",
                kwargs={"delay_cfg": to_plain_data(delay_sampler)},
                name="InsertDelay",
            )
        )

    video_cfg = cfg_get(env_cfg, "video_cfg", None)
    if video_cfg is not None and cfg_get(video_cfg, "save_video", False):
        video_kwargs: dict[str, Any] = {"video_cfg": to_plain_data(video_cfg)}
        if video_sub_dir is not None:
            video_kwargs["video_sub_dir"] = video_sub_dir
        specs.append(
            WrapperSpec(
                target="rlinf.envs.wrappers.record_video:RecordVideo.from_cfg",
                kwargs=video_kwargs,
                name="RecordVideo",
            )
        )

    data_collection = cfg_get(env_cfg, "data_collection", None)
    if data_collection is not None and cfg_get(data_collection, "enabled", False):
        dc_kwargs: dict[str, Any] = {"data_collection": to_plain_data(data_collection)}
        if rank is not None:
            dc_kwargs["rank"] = int(rank)
        specs.append(
            WrapperSpec(
                target="rlinf.envs.wrappers.collect_episode:CollectEpisode.from_cfg",
                kwargs=dc_kwargs,
                name="CollectEpisode",
            )
        )

    raw_wrappers = cfg_get(env_cfg, "wrappers", None)
    if raw_wrappers is not None:
        plain_wrappers = to_plain_data(raw_wrappers)
        if isinstance(plain_wrappers, (str, bytes, Mapping)) or not isinstance(
            plain_wrappers, Sequence
        ):
            raise TypeError(
                f"Expected 'wrappers' config to be a list, got {type(plain_wrappers).__name__}."
            )
        for item in plain_wrappers:
            specs.append(WrapperSpec.from_value(item))

    return specs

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

"""Environment inspection, device normalization, and scoped YAML config loading."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import inspect
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from ..env import Env, SandboxMode
from ..manifest import cfg_get as _spec_cfg_get
from ..manifest import to_plain_data as _spec_to_plain_data
from ..sandbox import Sandbox, SandboxCapabilities
from ..vector_env import VectorEnv

# HTTP status used when a cooperative-stop env raises KeyboardInterrupt so the
# server event loop stays alive and EnvClient can re-raise KeyboardInterrupt.
STOPPED_HTTP_STATUS: int = 499


class _EnvInspector:
    """Stateless helpers for env MRO inspection, wrapping, device normalization, and serialization."""

    @staticmethod
    @functools.lru_cache(maxsize=1)
    def client_reserved_names() -> frozenset[str]:
        """Derive names belonging to ``EnvClient`` / ``SyncEnvClient`` directly from their MROs."""
        from .client import EnvClient, SyncEnvClient

        return frozenset(
            name
            for client_cls in (EnvClient, SyncEnvClient)
            for base in client_cls.__mro__
            if base is not object
            for name in vars(base)
            if not name.startswith("_")
        )

    @staticmethod
    def _loaded_gym_bases() -> tuple[type[Any], ...]:
        """Return currently imported ``gymnasium``/``gym`` base ``Wrapper`` and ``Env`` classes."""
        bases: list[type[Any]] = []
        for mod_name in ("gymnasium", "gym"):
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
            for attr_name in ("Wrapper", "Env"):
                base_cls = getattr(mod, attr_name, None)
                if isinstance(base_cls, type):
                    bases.append(base_cls)
        return tuple(bases)

    @staticmethod
    def _loaded_gym_wrapper_bases() -> tuple[type[Any], ...]:
        """Return currently imported ``gymnasium.Wrapper`` / ``gym.Wrapper`` base classes."""
        bases: list[type[Any]] = []
        for mod_name in ("gymnasium", "gym"):
            mod = sys.modules.get(mod_name)
            wrapper_cls = getattr(mod, "Wrapper", None) if mod is not None else None
            if isinstance(wrapper_cls, type):
                bases.append(wrapper_cls)
        return tuple(bases)

    @staticmethod
    def _is_local_only(attr: Any) -> bool:
        raw = attr.__func__ if isinstance(attr, (classmethod, staticmethod)) else attr
        return bool(getattr(raw, "_rlinf_local_only", False))

    @staticmethod
    def sanitize_env_name(raw: str | None) -> str:
        """Normalize an inferred class or callable name to a valid ``EnvManifest.name``."""
        if not raw:
            return "custom_env"
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).lstrip("._-")
        cleaned = cleaned.replace("..", "_")[:128]
        return cleaned if cleaned and cleaned[0].isalnum() else "custom_env"

    @staticmethod
    def own_attr(obj: Any, name: str) -> tuple[bool, Any]:
        """Look up ``name`` on ``obj`` without invoking ``gym.Wrapper.__getattr__``."""
        try:
            obj_dict = object.__getattribute__(obj, "__dict__")
        except AttributeError:
            obj_dict = {}
        if name in obj_dict:
            return True, obj_dict[name]
        for cls in type(obj).__mro__:
            if cls is object:
                continue
            if name in cls.__dict__:
                attr = cls.__dict__[name]
                if isinstance(attr, property):
                    return True, attr.fget(obj) if attr.fget is not None else None
                return True, attr
        return False, None

    @classmethod
    def _is_wrapper(cls, obj: Any) -> bool:
        """Return True iff ``obj`` is a gymnasium/gym Wrapper delegating to ``.env``."""
        bases = cls._loaded_gym_wrapper_bases()
        return bool(bases) and isinstance(obj, bases)

    @classmethod
    def walk_chain(cls, obj: Any, layers: Sequence[Any] | None = None):
        """Yield ``obj`` followed by each wrapped layer across explicit and gym wrappers."""
        seen: set[int] = set()
        if layers:
            last: Any = None
            for layer in layers:
                if layer is None or id(layer) in seen:
                    continue
                seen.add(id(layer))
                last = layer
                yield layer
            if last is not None and cls._is_wrapper(last):
                found, inner = cls.own_attr(last, "env")
                cur = inner if found else None
            else:
                cur = None
        else:
            cur = obj
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            yield cur
            if not cls._is_wrapper(cur):
                break
            found, inner = cls.own_attr(cur, "env")
            cur = inner if found else None

    @staticmethod
    def normalize_device(device: Any) -> Any:
        """Normalize bare integer accelerator indices to ``<device_type>:<index>``."""
        if device is None:
            return None
        if isinstance(device, int) and not isinstance(device, bool):
            from rlinf.scheduler.worker.worker import Worker

            if (
                Worker.torch_platform is not None
                and Worker.torch_platform.is_available()
                and Worker.torch_device_type
            ):
                return f"{Worker.torch_device_type}:{device}"
            raise ValueError(
                f"Cannot resolve integer device index {device} without an active "
                f"accelerator platform; pass an explicit device string (e.g. 'cpu')."
            )
        return device

    @classmethod
    def normalize_device_list(cls, device: Any) -> list[Any]:
        """Normalize a single device or sequence of devices into a non-empty list."""
        if device is None:
            return [None]
        if isinstance(device, Sequence) and not isinstance(
            device, (str, bytes, bytearray)
        ):
            devices = [cls.normalize_device(item) for item in device]
            if not devices:
                raise ValueError(
                    "Expected non-empty device sequence when passing multiple devices."
                )
            return devices
        return [cls.normalize_device(device)]

    @staticmethod
    def resolve_device_isolation(device: Any) -> tuple[Any, dict[str, str]]:
        """Map a logical indexed accelerator device to child-process isolation env vars.

        Translates logical ``dev_idx`` through ``AcceleratorManager.get_visible_devices``
        when the parent already restricts visible devices, then returns
        ``("<device_type>:0", env_vars)`` so an isolated ``ProcessSandbox`` child
        sees only its assigned physical accelerator and matching EGL index.
        Falls back cleanly without env overrides on CPU or pure-Python hosts.
        """
        if device is None:
            return None, {}
        dev_str = str(device).strip()
        if ":" not in dev_str:
            return device, {}
        dev_type, _, raw_idx = dev_str.partition(":")
        if dev_type == "cpu" or not raw_idx.isdigit():
            return device, {}
        dev_idx = int(raw_idx)
        try:
            from rlinf.scheduler.hardware.accelerators import (
                AcceleratorType,
                AcceleratorUtil,
            )
        except ImportError:
            return device, {}

        raw_accel_type = AcceleratorUtil.get_accelerator_type()
        accel_type = (
            raw_accel_type
            if isinstance(raw_accel_type, AcceleratorType)
            else AcceleratorType(raw_accel_type)
        )
        if accel_type == AcceleratorType.NO_ACCEL:
            return device, {}
        if AcceleratorUtil.get_device_type(accel_type) != dev_type:
            return device, {}

        visible = AcceleratorUtil.get_visible_devices(accel_type)
        if visible:
            if dev_idx < 0 or dev_idx >= len(visible):
                raise ValueError(
                    f"Device {device!r} index {dev_idx} out of range for visible "
                    f"accelerators {visible!r}."
                )
            physical_id = visible[dev_idx]
        else:
            physical_id = dev_idx

        env_vars = dict(
            AcceleratorUtil.get_accelerator_env_var(accel_type, [str(physical_id)])
        )
        env_vars.update(
            AcceleratorUtil.get_worker_local_env_var(accel_type, [physical_id])
        )
        return f"{dev_type}:0", env_vars

    @staticmethod
    def set_thread_device(device: Any) -> None:
        """Bind the current thread to ``device`` when it names an indexed accelerator."""
        if device is None:
            return
        dev_str = str(device).strip()
        if not dev_str or ":" not in dev_str or dev_str.startswith("cpu:"):
            return
        dev_type, _, raw_idx = dev_str.partition(":")
        try:
            dev_index = int(raw_idx)
        except ValueError:
            return
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            if dev_index == 0:
                # PyTorch defaults to device 0 if later imported; avoid eagerly
                # importing torch and initializing a CUDA context for pure
                # MuJoCo/EGL ProcessSandbox(isolate_device=True) workers.
                return
            try:
                import torch as torch_mod
            except ImportError:
                return
        platform = getattr(torch_mod, dev_type, None)
        if platform is None:
            with contextlib.suppress(Exception):
                from rlinf.scheduler.worker.worker import Worker

                if Worker.torch_device_type == dev_type:
                    platform = Worker.torch_platform
        set_dev = getattr(platform, "set_device", None)
        if callable(set_dev):
            with contextlib.suppress(Exception):
                set_dev(dev_index)

    @classmethod
    def collect_public_methods(
        cls,
        obj_or_cls: Any,
        *,
        layers: Sequence[Any] | None = None,
    ) -> set[str]:
        """Collect public callable method names (excluding ``_`` private and ``@local_only``)."""
        gym_bases = cls._loaded_gym_bases()
        methods: set[str] = set()
        targets = (
            (obj_or_cls,)
            if isinstance(obj_or_cls, type)
            else cls.walk_chain(obj_or_cls, layers=layers)
        )
        for target in targets:
            target_cls = target if isinstance(target, type) else type(target)
            local_only_names = {
                name
                for base in target_cls.__mro__
                if base is not object and base not in gym_bases
                for name, attr in vars(base).items()
                if cls._is_local_only(attr)
            }
            for base in target_cls.__mro__:
                if base is object or base in gym_bases:
                    continue
                for name, attr in vars(base).items():
                    if (
                        name.startswith("_")
                        or name in local_only_names
                        or isinstance(attr, property)
                    ):
                        continue
                    raw = (
                        attr.__func__
                        if isinstance(attr, (classmethod, staticmethod))
                        else attr
                    )
                    if callable(raw):
                        methods.add(name)
            if not isinstance(target, type):
                try:
                    target_dict = object.__getattribute__(target, "__dict__")
                except AttributeError:
                    target_dict = {}
                for name, val in target_dict.items():
                    if (
                        name.startswith("_")
                        or name in local_only_names
                        or cls._is_local_only(val)
                    ):
                        continue
                    if callable(val):
                        methods.add(name)
        return methods

    @classmethod
    def collect_class_methods(cls, cls_obj: type[Any]) -> set[str]:
        """Collect public RPC-exportable method names declared on ``cls_obj`` and its bases."""
        return cls.collect_public_methods(cls_obj) - cls.client_reserved_names()

    @classmethod
    def collect_public_attrs(cls, env_obj: Any) -> dict[str, Any]:
        """Snapshot plain scalar and small JSON-like public attributes of ``env_obj``."""
        gym_bases = cls._loaded_gym_bases()
        attrs: dict[str, Any] = {}

        def _is_plain_value(val: Any) -> bool:
            if type(val) in (bool, int, float, str):
                return True
            if isinstance(val, dict) and len(val) <= 32:
                return all(
                    isinstance(k, str)
                    and (
                        v is None
                        or type(v) in (bool, int, float, str)
                        or (
                            isinstance(v, (list, tuple))
                            and len(v) <= 32
                            and all(
                                x is None or type(x) in (bool, int, float, str)
                                for x in v
                            )
                        )
                    )
                    for k, v in val.items()
                )
            return False

        try:
            obj_dict = object.__getattribute__(env_obj, "__dict__")
        except AttributeError:
            obj_dict = {}
        for name, val in obj_dict.items():
            if name.startswith("_") or callable(val):
                continue
            if _is_plain_value(val):
                attrs[name] = copy.deepcopy(val) if isinstance(val, dict) else val

        for base in type(env_obj).__mro__:
            if base is object or base in gym_bases:
                continue
            for name, val in vars(base).items():
                if name in attrs or name.startswith("_"):
                    continue
                if isinstance(val, (property, classmethod, staticmethod)) or callable(
                    val
                ):
                    continue
                if _is_plain_value(val):
                    attrs[name] = copy.deepcopy(val) if isinstance(val, dict) else val
        return attrs

    @staticmethod
    def _is_process_env(obj: Any) -> bool:
        from ..process.host import ProcessEnv

        return isinstance(obj, ProcessEnv)

    @classmethod
    def find_process_env(
        cls, env_obj: Any, *, layers: Sequence[Any] | None = None
    ) -> Any | None:
        """Return the :class:`ProcessEnv` inside ``env_obj``'s wrapper chain, if any."""
        for target in cls.walk_chain(env_obj, layers=layers):
            if cls._is_process_env(target):
                return target
        return None

    @classmethod
    def resolve_sandboxes(
        cls,
        env_name: str,
        factory: Callable[..., Any],
        sandboxes: Mapping[str, Sandbox] | None,
        caps_map: Mapping[str, SandboxCapabilities] | None = None,
    ) -> tuple[dict[str, Sandbox], SandboxMode]:
        """Validate ``factory`` against ``sandboxes`` via its owning :class:`Env` contract."""
        target = cls.unwrap_factory(factory)
        owner = target if isinstance(target, type) and issubclass(target, Env) else Env
        return owner.resolve_sandboxes(sandboxes, caps_map, env_name=env_name)

    @staticmethod
    def unwrap_factory(factory: Any) -> Any:
        """Unwrap nested :func:`functools.partial` layers to the underlying target."""
        target = factory
        while isinstance(target, functools.partial):
            target = target.func
        return target

    @classmethod
    def supports_state_offload(cls, factory: Any) -> bool:
        """Return whether ``factory`` is a class with ``get_state``/``load_state`` and no custom ``offload``."""
        target = cls.unwrap_factory(factory)
        if not isinstance(target, type):
            return False
        if getattr(target, "supports_state_offload", True) is False:
            return False
        return (
            callable(getattr(target, "get_state", None))
            and callable(getattr(target, "load_state", None))
            and not callable(getattr(target, "offload", None))
        )

    @classmethod
    def collect_methods(
        cls, env_obj: Any, *, layers: Sequence[Any] | None = None
    ) -> set[str]:
        """Collect public RPC-exportable method names along ``env_obj`` and its wrapper chain."""
        return (
            cls.collect_public_methods(env_obj, layers=layers)
            - cls.client_reserved_names()
        )

    @classmethod
    def resolve_method(
        cls,
        env_obj: Any,
        method_name: str,
        *,
        layers: Sequence[Any] | None = None,
        include_local_only: bool = False,
    ) -> Callable[..., Any] | None:
        """Resolve the outermost callable ``method_name`` along ``env_obj``'s chain."""
        gym_bases = cls._loaded_gym_bases()
        for target in cls.walk_chain(env_obj, layers=layers):
            target_cls = type(target)
            if not include_local_only and any(
                method_name in vars(base)
                and cls._is_local_only(vars(base)[method_name])
                for base in target_cls.__mro__
                if base is not object and base not in gym_bases
            ):
                continue
            for base in target_cls.__mro__:
                if base is object or base in gym_bases:
                    continue
                if method_name in vars(base):
                    raw_attr = vars(base)[method_name]
                    if isinstance(raw_attr, property):
                        break
                    attr = getattr(target, method_name, None)
                    if callable(attr):
                        return attr
                    break
            try:
                target_dict = object.__getattribute__(target, "__dict__")
            except AttributeError:
                target_dict = {}
            if method_name in target_dict:
                val = target_dict[method_name]
                if callable(val) and (
                    include_local_only or not cls._is_local_only(val)
                ):
                    return val
        return None

    @classmethod
    def is_physical(cls, env_obj: Any, *, layers: Sequence[Any] | None = None) -> bool:
        """Return whether ``env_obj`` or any wrapped layer controls physical hardware."""
        for target in cls.walk_chain(env_obj, layers=layers):
            if isinstance(target, type):
                raw = getattr(target, "physical", False)
                if not isinstance(raw, property) and bool(raw):
                    return True
                continue
            found, val = cls.own_attr(target, "physical")
            if found and bool(val):
                return True
        return False

    @classmethod
    def has_cooperative_stop(
        cls, env_obj: Any, *, layers: Sequence[Any] | None = None
    ) -> bool:
        """Return whether ``env_obj`` (class or instance) declares cooperative stop."""
        for target in cls.walk_chain(env_obj, layers=layers):
            if isinstance(target, type):
                raw = getattr(target, "supports_cooperative_stop", False)
                if not isinstance(raw, property) and bool(raw):
                    return True
                if callable(getattr(target, "request_stop", None)):
                    return True
                continue
            found, val = cls.own_attr(target, "supports_cooperative_stop")
            if found and bool(val):
                return True
            if callable(cls.resolve_method(target, "request_stop", layers=(target,))):
                return True
        return False

    @classmethod
    def has_custom_on_release(
        cls, env_obj: Any, *, layers: Sequence[Any] | None = None
    ) -> bool:
        """Return True iff ``env_obj`` or an outer wrapper defines a non-default ``on_release``."""
        for target in cls.walk_chain(env_obj, layers=layers):
            if cls._is_process_env(target):
                return bool(target.has_on_release)
            release_fn = cls.resolve_method(
                target, "on_release", layers=(target,), include_local_only=True
            )
            if not callable(release_fn):
                continue
            raw_fn = release_fn.__func__ if inspect.ismethod(release_fn) else release_fn
            if raw_fn is not Env.on_release:
                return True
        return False

    @classmethod
    def is_unhealthy_process_env(
        cls, env_obj: Any, *, layers: Sequence[Any] | None = None
    ) -> bool:
        """Return True when ``env_obj`` is backed by a faulted/closed ``ProcessEnv``."""
        proc_env = cls.find_process_env(env_obj, layers=layers)
        return proc_env is not None and not proc_env.is_healthy

    @classmethod
    def extract_factory_spec(cls, factory: Any, env_cfg: Any = None) -> dict[str, Any]:
        """Extract pre-instantiation spec metadata from an environment class or factory."""
        target = cls.unwrap_factory(factory)
        static_spec_fn = getattr(target, "static_spec", None)
        if callable(static_spec_fn):
            raw_fn = getattr(static_spec_fn, "__func__", static_spec_fn)
            if raw_fn not in (
                Env.static_spec.__func__,
                VectorEnv.static_spec.__func__,
            ):
                raw_spec = static_spec_fn(env_cfg)
                if isinstance(raw_spec, Mapping):
                    return copy.deepcopy(dict(raw_spec))
        return {}

    @classmethod
    def extract_static_meta(
        cls,
        env_obj: Any,
        *,
        default_num_envs: int,
        env_cfg: Any = None,
        factory: Any = None,
        layers: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        """Extract read-only metadata cached once on ``GET /health``."""
        proc_env = cls.find_process_env(env_obj, layers=layers)
        if proc_env is not None:
            meta = dict(proc_env.remote_meta)
            meta.setdefault("num_envs", default_num_envs)
            if factory is not None and cls.resolve_method(proc_env, "spec") is None:
                factory_spec = cls.extract_factory_spec(factory, env_cfg)
                if factory_spec:
                    meta["spec"] = factory_spec
            return meta
        meta: dict[str, Any] = {
            "num_envs": default_num_envs,
            "device": None,
            "supports_cooperative_stop": False,
            "spec": {},
        }
        chain = list(cls.walk_chain(env_obj, layers=layers))
        for target in chain:
            found, num_envs_val = cls.own_attr(target, "num_envs")
            if (
                found
                and isinstance(num_envs_val, int)
                and not isinstance(num_envs_val, bool)
            ):
                meta["num_envs"] = num_envs_val
                break
        for target in chain:
            found, dev_val = cls.own_attr(target, "device")
            if found and dev_val is not None and not callable(dev_val):
                meta["device"] = str(dev_val)
                break
        for target in chain:
            found, coop_val = cls.own_attr(target, "supports_cooperative_stop")
            if found and isinstance(coop_val, bool):
                meta["supports_cooperative_stop"] = coop_val
                break
        spec_fn = cls.resolve_method(env_obj, "spec", layers=layers)
        if callable(spec_fn):
            raw_spec = spec_fn()
            if isinstance(raw_spec, Mapping):
                meta["spec"] = copy.deepcopy(dict(raw_spec))
        if not meta["spec"] and chain:
            spec_owner = factory if factory is not None else type(chain[-1])
            meta["spec"] = cls.extract_factory_spec(spec_owner, env_cfg)
        return meta

    @classmethod
    def filter_reset_kwargs(
        cls,
        reset_fn: Callable[..., Any],
        *,
        seed: Any,
        options: Any,
        env_ids: Any,
        extra_kwargs: Mapping[str, Any],
        layers: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        """Filter reset kwargs against ``reset_fn``'s signature (shared by sync/async)."""
        owner = getattr(reset_fn, "__self__", None)
        if owner is not None and cls._is_process_env(owner):
            has_var_kw, accepted = owner.reset_signature_info
        else:
            try:
                sig = inspect.signature(reset_fn)
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                accepted = frozenset(sig.parameters.keys())
            except (TypeError, ValueError):
                has_var_kw = True
                accepted = frozenset()
            if has_var_kw and owner is not None and accepted <= {"args", "kwargs"}:
                proc_env = cls.find_process_env(owner, layers=layers)
                if proc_env is not None:
                    has_var_kw, accepted = proc_env.reset_signature_info
        call_kw: dict[str, Any] = {}
        if seed is not None and (has_var_kw or "seed" in accepted):
            call_kw["seed"] = seed
        if options is not None and (has_var_kw or "options" in accepted):
            call_kw["options"] = options
        if env_ids is not None and (has_var_kw or "env_ids" in accepted):
            call_kw["env_ids"] = env_ids
        for k, v in extra_kwargs.items():
            if has_var_kw or k in accepted:
                call_kw[k] = v
        return call_kw

    @classmethod
    def instantiate(
        cls,
        factory: Callable[..., Any],
        *,
        batched: bool,
        env_cfg: Any,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info: Any,
        sandboxes: Mapping[str, Sandbox] | None = None,
    ) -> Any:
        """Construct one environment instance, forwarding declared context parameters."""
        target = cls.unwrap_factory(factory)
        owner = target if isinstance(target, type) and issubclass(target, Env) else None
        sandbox_kwargs: dict[str, Any] = {}
        if sandboxes:
            if owner is not None:
                sandbox_kwargs = owner.sandbox_init_kwargs(sandboxes)
            elif len(sandboxes) == 1:
                sandbox_kwargs = {"sandbox": next(iter(sandboxes.values()))}
            else:
                sandbox_kwargs = {"sandboxes": dict(sandboxes)}
        try:
            sig = inspect.signature(factory)
        except (TypeError, ValueError):
            return factory(**sandbox_kwargs) if sandbox_kwargs else factory()

        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        all_args: dict[str, Any] = {
            "cfg": env_cfg,
            "num_envs": num_envs,
            "seed_offset": seed_offset,
            "total_num_processes": total_num_processes,
            "worker_info": worker_info,
        }
        var_kw_keys = (
            ("cfg", "num_envs", "seed_offset", "total_num_processes", "worker_info")
            if batched
            else ()
        )
        kwargs: dict[str, Any] = {}
        for key, val in all_args.items():
            if key in params:
                param = params[key]
                if val is not None or (
                    batched and param.default is inspect.Parameter.empty
                ):
                    kwargs[key] = val
            elif has_var_kw and key in var_kw_keys and val is not None:
                kwargs[key] = val
        kwargs.update(sandbox_kwargs)
        return factory(**kwargs)

    cfg_get = staticmethod(_spec_cfg_get)

    @staticmethod
    def to_cfg_obj(value: Any) -> Any:
        """Convert plain dicts into OmegaConf DictConfig when OmegaConf is installed."""
        if not isinstance(value, Mapping):
            return value
        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(value):
                return value
            return OmegaConf.create(dict(value))
        except ImportError:
            return dict(value)

    to_plain_data = staticmethod(_spec_to_plain_data)

    @staticmethod
    def serialize_worker_info(worker_info: Any) -> dict[str, Any] | None:
        if worker_info is None:
            return None
        if isinstance(worker_info, Mapping):
            return dict(worker_info)
        if dataclasses.is_dataclass(worker_info) and not isinstance(worker_info, type):
            out: dict[str, Any] = {}
            for f in dataclasses.fields(worker_info):
                val = getattr(worker_info, f.name)
                if f.name == "hardware_infos":
                    if not val:
                        out[f.name] = []
                        continue
                    from rlinf.scheduler.hardware.hardware import HardwareInfo

                    serialized_hw: list[Any] = []
                    for item in val:
                        if (
                            isinstance(item, HardwareInfo)
                            and type(item) is not HardwareInfo
                        ):
                            raise RuntimeError(
                                f"Isolated subprocess EnvServer cannot serialize "
                                f"{type(item).__name__} in worker_info.hardware_infos; "
                                "run real-world hardware envs in the worker's own Python "
                                "environment or via a resident server."
                            )
                        if dataclasses.is_dataclass(item) and not isinstance(
                            item, type
                        ):
                            serialized_hw.append(dataclasses.asdict(item))
                        elif isinstance(item, Mapping):
                            serialized_hw.append(dict(item))
                        else:
                            raise RuntimeError(
                                f"Isolated subprocess EnvServer cannot serialize "
                                f"{type(item).__name__} in worker_info.hardware_infos."
                            )
                    out[f.name] = serialized_hw
                    continue
                if isinstance(val, (bool, int, float, str, type(None))):
                    out[f.name] = val
                elif isinstance(val, (list, tuple, dict)):
                    try:
                        json.dumps(val)
                        out[f.name] = val
                    except TypeError:
                        pass
            return out
        return None


class _YamlConfigLoader:
    """Scoped Hydra/YAML loader resolving only the slices owned by :class:`EnvServer`."""

    @staticmethod
    @contextlib.contextmanager
    def _repo_path_env(yaml_path: Path):
        """Temporarily populate standard RLinf repo path env vars when unset."""
        from rlinf.cli.catalog import RecipeCatalog

        repo_root: Path | None = None
        for candidate in (yaml_path.parent, None):
            with contextlib.suppress(FileNotFoundError):
                repo_root = RecipeCatalog.find_repo_root(candidate)
                break

        defaults: dict[str, str] = {}
        if repo_root is not None:
            defaults = {
                "REPO_PATH": str(repo_root),
                "EMBODIED_PATH": str(repo_root / "examples" / "embodiment"),
                "EVALUATIONS_PATH": str(repo_root / "evaluations"),
            }
        added: list[str] = []
        for key, value in defaults.items():
            if key not in os.environ:
                os.environ[key] = value
                added.append(key)
        try:
            yield
        finally:
            for key in added:
                os.environ.pop(key, None)

    @classmethod
    def load_slices(
        cls,
        yaml_path: Path,
        *,
        split: str,
        overrides: Sequence[str] | None,
        env_name: str | None = None,
    ) -> dict[str, Any]:
        """Compose ``yaml_path`` and resolve only the env, sandbox, and rollout slices."""
        probe_raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        has_hydra_defaults = isinstance(probe_raw, Mapping) and "defaults" in probe_raw

        with cls._repo_path_env(yaml_path):
            if has_hydra_defaults:
                from hydra import compose, initialize_config_dir
                from hydra.core.global_hydra import GlobalHydra

                if GlobalHydra.instance().is_initialized():
                    GlobalHydra.instance().clear()
                with initialize_config_dir(
                    version_base="1.1",
                    config_dir=str(yaml_path.parent),
                ):
                    cfg = compose(
                        config_name=yaml_path.stem,
                        overrides=list(overrides or ()),
                    )
                return cls._extract_omegaconf_slices(
                    cfg, yaml_path, split, env_name=env_name
                )

            try:
                from omegaconf import OmegaConf

                cfg = OmegaConf.load(yaml_path)
                if overrides:
                    normalized = [item.lstrip("+") for item in overrides]
                    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(normalized))
                return cls._extract_omegaconf_slices(
                    cfg, yaml_path, split, env_name=env_name
                )
            except ImportError:
                return cls._extract_plain_slices(
                    probe_raw,
                    yaml_path,
                    split,
                    overrides=overrides,
                    env_name=env_name,
                )

    @staticmethod
    def _has_component_placement(
        placement_cfg: Any, component_name: str = "env"
    ) -> bool:
        """Return whether ``component_name`` appears in any (possibly comma-joined) placement key."""
        if not isinstance(placement_cfg, Mapping):
            return False
        for key in placement_cfg.keys():
            if component_name in [part.strip() for part in str(key).split(",")]:
                return True
        return False

    @classmethod
    def _resolve_placement_component(
        cls, placement_cfg: Any, env_name: str | None
    ) -> str | None:
        """Resolve per-env ``env_<name>`` placement with fallback to shared ``env``."""
        if env_name is not None and cls._has_component_placement(
            placement_cfg, f"env_{env_name}"
        ):
            return f"env_{env_name}"
        if cls._has_component_placement(placement_cfg, "env"):
            return "env"
        return None

    @staticmethod
    def _resolve_split_slice(
        split_dict: Mapping[Any, Any],
        *,
        source: str | Path,
        split: str,
        env_name: str | None,
    ) -> tuple[dict[str, Any], str]:
        """Select a homogeneous ``env.<split>`` or named ``env.<split>.envs.<env_name>`` dict."""
        envs_map = split_dict.get("envs")
        if env_name is None:
            if envs_map is not None:
                names = (
                    list(envs_map.keys()) if isinstance(envs_map, Mapping) else envs_map
                )
                raise ValueError(
                    f"env.{split} in {source} defines heterogeneous environments under "
                    f"env.{split}.envs ({names}); pass env_name=... to select one."
                )
            return dict(split_dict), f"env.{split}"
        if not isinstance(env_name, str) or not env_name.strip():
            raise ValueError(f"Expected non-empty string env_name, got {env_name!r}.")
        if not isinstance(envs_map, Mapping) or env_name not in envs_map:
            available = list(envs_map.keys()) if isinstance(envs_map, Mapping) else None
            raise ValueError(
                f"Expected 'env.{split}.envs.{env_name}' section in {source}; "
                f"found keys {available}."
            )
        entry = envs_map[env_name]
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"Expected mapping at env.{split}.envs.{env_name} in {source}."
            )
        return dict(entry), f"env.{split}.envs.{env_name}"

    @classmethod
    def extract_slices_from_cfg(
        cls,
        cfg: Any,
        *,
        split: str,
        source: str = "<cfg>",
        env_name: str | None = None,
    ) -> dict[str, Any]:
        """Extract serving slices from an in-memory OmegaConf ``DictConfig`` or plain mapping."""
        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(cfg):
                return cls._extract_omegaconf_slices(
                    cfg, source, split, env_name=env_name
                )
        except ImportError:
            pass
        return cls._extract_plain_slices(cfg, source, split, env_name=env_name)

    @classmethod
    def _extract_omegaconf_slices(
        cls,
        cfg: Any,
        source: str | Path,
        split: str,
        *,
        env_name: str | None = None,
    ) -> dict[str, Any]:
        from omegaconf import OmegaConf

        env_node = OmegaConf.select(cfg, "env", default=None)
        if env_node is None or not OmegaConf.is_dict(env_node):
            raise ValueError(f"Expected 'env.{split}' section in {source}.")
        split_node = OmegaConf.select(cfg, f"env.{split}", default=None)
        if split_node is None or not OmegaConf.is_dict(split_node):
            raise ValueError(
                f"Expected 'env.{split}' section in {source}; found keys "
                f"{list(env_node.keys())}."
            )
        # Select the target node before resolving interpolations so unrelated sibling
        # entries under env.<split>.envs with node-specific ${oc.env:...} stay untouched.
        envs_node = OmegaConf.select(split_node, "envs", default=None)
        if env_name is None:
            if envs_node is not None:
                names = (
                    list(envs_node.keys())
                    if OmegaConf.is_dict(envs_node)
                    else envs_node
                )
                raise ValueError(
                    f"env.{split} in {source} defines heterogeneous environments under "
                    f"env.{split}.envs ({names}); pass env_name=... to select one."
                )
            target_node = split_node
            config_path = f"env.{split}"
        else:
            if not isinstance(env_name, str) or not env_name.strip():
                raise ValueError(
                    f"Expected non-empty string env_name, got {env_name!r}."
                )
            if not OmegaConf.is_dict(envs_node) or env_name not in envs_node:
                available = (
                    list(envs_node.keys()) if OmegaConf.is_dict(envs_node) else None
                )
                raise ValueError(
                    f"Expected 'env.{split}.envs.{env_name}' section in {source}; "
                    f"found keys {available}."
                )
            target_node = envs_node[env_name]
            if not OmegaConf.is_dict(target_node):
                raise ValueError(
                    f"Expected mapping at env.{split}.envs.{env_name} in {source}."
                )
            config_path = f"env.{split}.envs.{env_name}"
        split_dict = OmegaConf.to_container(target_node, resolve=True)
        if not isinstance(split_dict, dict):
            raise ValueError(f"Expected mapping at {config_path} in {source}.")

        sandboxes_node = OmegaConf.select(cfg, "sandboxes", default=None)
        sandboxes = (
            OmegaConf.to_container(sandboxes_node, resolve=True)
            if sandboxes_node is not None
            else None
        )
        delay_node = OmegaConf.select(cfg, "env.delay_sampler", default=None)
        delay_sampler = (
            OmegaConf.to_container(delay_node, resolve=True)
            if delay_node is not None
            else None
        )
        env_dir = OmegaConf.select(cfg, "env.dir", default=None)
        env_python = OmegaConf.select(cfg, "env.python", default=None)
        env_process_node = OmegaConf.select(cfg, "env.process", default=None)
        env_process = (
            OmegaConf.to_container(env_process_node, resolve=True)
            if OmegaConf.is_config(env_process_node)
            else env_process_node
        )
        env_sandbox_node = OmegaConf.select(cfg, "env.sandbox", default=None)
        env_sandbox = (
            OmegaConf.to_container(env_sandbox_node, resolve=True)
            if OmegaConf.is_config(env_sandbox_node)
            else env_sandbox_node
        )
        env_warm_size = OmegaConf.select(cfg, "env.warm_size", default=None)
        env_warm_background = OmegaConf.select(cfg, "env.warm_background", default=None)
        env_warm_concurrency = OmegaConf.select(
            cfg, "env.warm_concurrency", default=None
        )
        env_idle_timeout_s = OmegaConf.select(cfg, "env.idle_timeout_s", default=None)
        env_compression = OmegaConf.select(
            cfg, "env.transport_compression", default=None
        )
        stage_num_raw = OmegaConf.select(cfg, "rollout.pipeline_stage_num", default=1)
        policy_setup = OmegaConf.select(
            cfg, "actor.model.policy_setup", default=None
        ) or OmegaConf.select(cfg, "rollout.model.policy_setup", default=None)
        placement_node = OmegaConf.select(
            cfg, "cluster.component_placement", default=None
        )
        placement_component = (
            cls._resolve_placement_component(placement_node, env_name)
            if OmegaConf.is_dict(placement_node)
            else None
        )
        return {
            "cfg": cfg,
            "config_path": config_path,
            "split_dict": split_dict,
            "sandboxes": sandboxes,
            "env_dir": env_dir,
            "env_python": env_python,
            "env_process": env_process,
            "env_sandbox": env_sandbox,
            "env_warm_size": env_warm_size,
            "env_warm_background": env_warm_background,
            "env_warm_concurrency": env_warm_concurrency,
            "env_idle_timeout_s": env_idle_timeout_s,
            "env_compression": env_compression,
            "delay_sampler": delay_sampler,
            "stage_num": max(1, int(stage_num_raw if stage_num_raw is not None else 1)),
            "policy_setup": policy_setup,
            "placement_component": placement_component,
        }

    @staticmethod
    def _apply_plain_overrides(
        raw_dict: Mapping[str, Any], overrides: Sequence[str]
    ) -> dict[str, Any]:
        """Apply ``key.path=value`` dotlist overrides onto a plain YAML mapping."""
        updated = copy.deepcopy(dict(raw_dict))
        for raw_override in overrides:
            if "=" not in raw_override:
                raise ValueError(
                    f"Expected 'key=value' override when omegaconf is unavailable, "
                    f"got {raw_override!r}."
                )
            key_path, raw_value = raw_override.split("=", 1)
            key_path = key_path.lstrip("+")
            raw_parts = key_path.split(".")
            if not key_path or any(not part for part in raw_parts):
                raise ValueError(f"Invalid override key path {raw_override!r}.")
            value = yaml.safe_load(raw_value)
            cursor: dict[str, Any] = updated
            for part in raw_parts[:-1]:
                nxt = cursor.get(part)
                if nxt is None:
                    nxt = {}
                    cursor[part] = nxt
                elif not isinstance(nxt, dict):
                    raise ValueError(
                        f"Cannot apply override {raw_override!r}: "
                        f"{part!r} is not a mapping."
                    )
                cursor = nxt
            cursor[raw_parts[-1]] = value
        return updated

    @classmethod
    def _extract_plain_slices(
        cls,
        raw_dict: Any,
        source: str | Path,
        split: str,
        *,
        overrides: Sequence[str] | None = None,
        env_name: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(raw_dict, Mapping):
            raise ValueError(f"Expected YAML mapping in {source}.")
        if overrides:
            raw_dict = cls._apply_plain_overrides(raw_dict, overrides)
        env_root = raw_dict.get("env")
        if not isinstance(env_root, Mapping) or split not in env_root:
            raise ValueError(
                f"Expected 'env.{split}' section in {source}; found keys "
                f"{list(env_root.keys()) if isinstance(env_root, Mapping) else None}."
            )
        raw_split = env_root[split]
        if not isinstance(raw_split, Mapping):
            raise ValueError(f"Expected mapping at env.{split} in {source}.")
        split_dict, config_path = cls._resolve_split_slice(
            raw_split, source=source, split=split, env_name=env_name
        )
        rollout_cfg = raw_dict.get("rollout") or {}
        stage_raw = (
            rollout_cfg.get("pipeline_stage_num", 1)
            if isinstance(rollout_cfg, Mapping)
            else 1
        )
        policy_setup = None
        for section in ("actor", "rollout"):
            sec = raw_dict.get(section)
            if isinstance(sec, Mapping) and isinstance(sec.get("model"), Mapping):
                policy_setup = sec["model"].get("policy_setup")
                if policy_setup:
                    break
        cluster_cfg = raw_dict.get("cluster")
        placement_cfg = (
            cluster_cfg.get("component_placement")
            if isinstance(cluster_cfg, Mapping)
            else None
        )
        placement_component = cls._resolve_placement_component(placement_cfg, env_name)
        return {
            "cfg": raw_dict,
            "config_path": config_path,
            "split_dict": split_dict,
            "sandboxes": raw_dict.get("sandboxes"),
            "env_dir": env_root.get("dir"),
            "env_python": env_root.get("python"),
            "env_process": env_root.get("process"),
            "env_sandbox": env_root.get("sandbox"),
            "env_warm_size": env_root.get("warm_size"),
            "env_warm_background": env_root.get("warm_background"),
            "env_warm_concurrency": env_root.get("warm_concurrency"),
            "env_idle_timeout_s": env_root.get("idle_timeout_s"),
            "env_compression": env_root.get("transport_compression"),
            "delay_sampler": env_root.get("delay_sampler"),
            "stage_num": max(1, int(stage_raw if stage_raw is not None else 1)),
            "policy_setup": policy_setup,
            "placement_component": placement_component,
        }

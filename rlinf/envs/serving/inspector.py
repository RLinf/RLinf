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

"""Environment inspection, wrapper assembly, and scoped YAML config loading."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import inspect
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import yaml

from ..env import Env
from ..sandbox import Sandbox, SandboxCapabilities
from ..vector_env import BatchVectorEnv, VectorEnv

# HTTP status used when a cooperative-stop env raises KeyboardInterrupt so the
# server event loop stays alive and EnvClient can re-raise KeyboardInterrupt.
STOPPED_HTTP_STATUS: int = 499

# Names belonging to EnvClient's own control/data contract; never forwarded via /rpc.
RESERVED_CLIENT_NAMES: frozenset[str] = frozenset(
    {
        "async_client",
        "cancel_group",
        "chunk_step",
        "close",
        "close_env",
        "connect",
        "device",
        "endpoints",
        "env_index",
        "envs",
        "evaluate",
        "exec",
        "fork",
        "get_file",
        "health",
        "is_start",
        "launch",
        "lease_id",
        "methods",
        "num_envs",
        "pause",
        "prefetch",
        "prepare_actions",
        "put_file",
        "release",
        "reset",
        "resume",
        "spec",
        "step",
        "stop",
        "supports_cooperative_stop",
        "sync",
        "url",
    }
)

# Gymnasium in-process wrapper introspection methods return or mutate live Python
# objects and must never be exposed over the zero-pickle RPC boundary.
_GYM_WRAPPER_INTROSPECTION_METHODS: frozenset[str] = frozenset(
    {"get_wrapper_attr", "has_wrapper_attr", "set_wrapper_attr"}
)


class _EnvInspector:
    """Stateless helpers for env MRO inspection, wrapping, device normalization, and serialization."""

    EXCLUDED_RPC_METHODS: ClassVar[frozenset[str]] = (
        RESERVED_CLIENT_NAMES
        | _GYM_WRAPPER_INTROSPECTION_METHODS
        | {"on_release", "static_spec"}
    )
    # Local Python scatter/gather helpers on BatchVectorEnv; never exposed over /rpc.
    EXCLUDED_BATCH_METHODS: ClassVar[frozenset[str]] = frozenset(
        {"call", "on", "normalize_indices"}
    )

    @staticmethod
    def sanitize_env_name(raw: str | None) -> str:
        """Normalize an inferred class or callable name to a valid ``EnvManifest.name``."""
        if not raw:
            return "custom_env"
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).lstrip("._-")
        cleaned = cleaned.replace("..", "_")[:128]
        return cleaned if cleaned and cleaned[0].isalnum() else "custom_env"

    @staticmethod
    def _own_attr(obj: Any, name: str) -> tuple[bool, Any]:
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

    @staticmethod
    def _is_wrapper(obj: Any) -> bool:
        """Return True iff ``obj`` is a gymnasium/gym Wrapper delegating to ``.env``."""
        for mod_name in ("gymnasium", "gym"):
            mod = sys.modules.get(mod_name)
            wrapper_cls = getattr(mod, "Wrapper", None) if mod is not None else None
            if isinstance(wrapper_cls, type) and isinstance(obj, wrapper_cls):
                return True
        return False

    @classmethod
    def walk_chain(cls, obj: Any):
        """Yield ``obj`` followed by each wrapped ``.env`` layer across wrapper objects."""
        seen: set[int] = set()
        cur = obj
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            yield cur
            if not cls._is_wrapper(cur):
                break
            found, inner = cls._own_attr(cur, "env")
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

    @staticmethod
    def set_thread_device(device: Any) -> None:
        """Bind the env affinity thread to ``device`` when PyTorch is already loaded."""
        if device is None or "torch" not in sys.modules:
            return
        torch_mod = sys.modules["torch"]
        try:
            dev = torch_mod.device(device)
        except Exception:
            return
        if dev.type == "cpu" or dev.index is None:
            return
        platform = getattr(torch_mod, dev.type, None)
        set_dev = getattr(platform, "set_device", None)
        if callable(set_dev):
            with contextlib.suppress(Exception):
                set_dev(dev.index)

    @classmethod
    def collect_class_methods(cls, cls_obj: type[Any]) -> set[str]:
        """Collect public callable method names declared on ``cls_obj`` and its bases."""
        methods: set[str] = set()
        for base in cls_obj.__mro__:
            if base is object:
                continue
            for name, attr in vars(base).items():
                if name.startswith("_") or name in cls.EXCLUDED_RPC_METHODS:
                    continue
                if isinstance(attr, property):
                    continue
                if isinstance(attr, (classmethod, staticmethod)) or callable(attr):
                    methods.add(name)
        return methods

    @staticmethod
    def _is_process_env(obj: Any) -> bool:
        from ..process.host import ProcessEnv

        return isinstance(obj, ProcessEnv)

    @classmethod
    def find_process_env(cls, env_obj: Any) -> Any | None:
        """Return the :class:`ProcessEnv` inside ``env_obj``'s wrapper chain, if any."""
        for target in cls.walk_chain(env_obj):
            if cls._is_process_env(target):
                return target
        return None

    @staticmethod
    def accepts_sandbox_arg(factory: Callable[..., Any]) -> bool:
        """Return whether ``factory`` explicitly declares a ``sandbox`` parameter."""
        try:
            sig = inspect.signature(factory)
        except (TypeError, ValueError):
            return False
        return "sandbox" in sig.parameters

    @staticmethod
    def requires_sandbox_arg(factory: Callable[..., Any]) -> bool:
        """Return whether ``factory`` declares a required ``sandbox`` parameter."""
        try:
            sig = inspect.signature(factory)
        except (TypeError, ValueError):
            return False
        param = sig.parameters.get("sandbox")
        return param is not None and param.default is inspect.Parameter.empty

    @classmethod
    def resolve_sandbox_mode(
        cls,
        env_name: str,
        factory: Callable[..., Any],
        sandbox: Sandbox | None,
        caps: SandboxCapabilities | None = None,
    ) -> Literal["none", "host", "inject"]:
        """Validate ``factory`` against ``sandbox`` and return ``'none' | 'host' | 'inject'``."""
        if sandbox is None:
            if cls.requires_sandbox_arg(factory):
                raise ValueError(
                    f"Environment {env_name!r} requires an injected sandbox "
                    "(declares a required 'sandbox' parameter); pass sandbox=... "
                    "(e.g. LocalSandbox() or NonoSandbox())."
                )
            return "none"

        resolved_caps = caps or type(sandbox).probe()
        if cls.accepts_sandbox_arg(factory):
            if not resolved_caps.supports_exec:
                raise ValueError(
                    f"Environment {env_name!r} declares a 'sandbox' parameter "
                    f"(injected mode), but sandbox {sandbox.sandbox_name!r} does not support "
                    "command/file execution (supports_exec=False)."
                )
            return "inject"

        if not resolved_caps.supports_env_host:
            raise ValueError(
                f"Environment {env_name!r} does not declare a 'sandbox' "
                f"parameter (hosted mode), and sandbox {sandbox.sandbox_name!r} does not "
                "support host_env() (supports_env_host=False). Accept 'sandbox' in "
                "__init__ for injected mode, or use ProcessSandbox (type: process)."
            )
        return "host"

    @staticmethod
    def supports_state_offload(factory: Any) -> bool:
        """Return whether ``factory`` is a class with ``get_state``/``load_state`` and no custom ``offload``."""
        if not isinstance(factory, type):
            return False
        if getattr(factory, "supports_state_offload", True) is False:
            return False
        return (
            callable(getattr(factory, "get_state", None))
            and callable(getattr(factory, "load_state", None))
            and not callable(getattr(factory, "offload", None))
        )

    @classmethod
    def collect_methods(cls, env_obj: Any) -> set[str]:
        """Collect public callable method names along ``env_obj`` and its wrapper chain."""
        methods: set[str] = set()
        for target in cls.walk_chain(env_obj):
            if cls._is_process_env(target):
                methods.update(target.remote_methods)
                break
            target_methods = cls.collect_class_methods(type(target))
            if isinstance(target, BatchVectorEnv):
                target_methods.difference_update(cls.EXCLUDED_BATCH_METHODS)
                if not target.supports_offload:
                    target_methods.difference_update({"offload", "onload"})
            methods.update(target_methods)
            try:
                target_dict = object.__getattribute__(target, "__dict__")
            except AttributeError:
                target_dict = {}
            for name, val in target_dict.items():
                if name.startswith("_") or name in cls.EXCLUDED_RPC_METHODS:
                    continue
                if callable(val):
                    methods.add(name)
        return methods

    @classmethod
    def resolve_method(
        cls, env_obj: Any, method_name: str
    ) -> Callable[..., Any] | None:
        """Resolve the outermost callable ``method_name`` along ``env_obj``'s chain."""
        for target in cls.walk_chain(env_obj):
            if cls._is_process_env(target):
                if method_name in ("reset", "step", "on_release", "hold", "close"):
                    return getattr(target, method_name)
                if method_name in (
                    "chunk_step",
                    "evaluate",
                    "prepare_actions",
                    "offload",
                    "onload",
                    "get_state",
                    "load_state",
                ):
                    return (
                        getattr(target, method_name)
                        if target.supports_hook(method_name)
                        else None
                    )
                if method_name in target.remote_methods:
                    return getattr(target, method_name)
                return None
            if isinstance(target, BatchVectorEnv):
                if method_name in cls.EXCLUDED_BATCH_METHODS:
                    return None
                if method_name in ("offload", "onload") and not target.supports_offload:
                    return None
            for base in type(target).__mro__:
                if base is object:
                    continue
                if method_name in vars(base):
                    if isinstance(vars(base)[method_name], property):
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
                if callable(val):
                    return val
        return None

    @classmethod
    def has_custom_on_release(cls, env_obj: Any) -> bool:
        """Return True iff ``env_obj`` overrides the default no-op ``on_release`` hook."""
        release_fn = cls.resolve_method(env_obj, "on_release")
        if not callable(release_fn):
            return False
        owner = getattr(release_fn, "__self__", None)
        if owner is not None and cls._is_process_env(owner):
            return bool(owner.has_custom_on_release)
        raw_fn = getattr(release_fn, "__func__", release_fn)
        return raw_fn not in (Env.on_release, VectorEnv.on_release)

    @classmethod
    def extract_factory_spec(cls, factory: Any, env_cfg: Any = None) -> dict[str, Any]:
        """Extract pre-instantiation spec metadata from an environment class or factory."""
        static_spec_fn = getattr(factory, "static_spec", None)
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
    ) -> dict[str, Any]:
        """Extract read-only metadata cached once on ``GET /health``."""
        proc_env = cls.find_process_env(env_obj)
        if proc_env is not None:
            meta = dict(proc_env.remote_meta)
            meta.setdefault("num_envs", default_num_envs)
            if factory is not None and not proc_env.supports_hook("instance_spec"):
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
        chain = list(cls.walk_chain(env_obj))
        for target in chain:
            found, num_envs_val = cls._own_attr(target, "num_envs")
            if (
                found
                and isinstance(num_envs_val, int)
                and not isinstance(num_envs_val, bool)
            ):
                meta["num_envs"] = num_envs_val
                break
        for target in chain:
            found, dev_val = cls._own_attr(target, "device")
            if found and dev_val is not None and not callable(dev_val):
                meta["device"] = str(dev_val)
                break
        for target in chain:
            found, coop_val = cls._own_attr(target, "supports_cooperative_stop")
            if found and isinstance(coop_val, bool):
                meta["supports_cooperative_stop"] = coop_val
                break
        spec_fn = cls.resolve_method(env_obj, "spec")
        if callable(spec_fn):
            raw_spec = spec_fn()
            if isinstance(raw_spec, Mapping):
                meta["spec"] = copy.deepcopy(dict(raw_spec))
        if not meta["spec"]:
            meta["spec"] = cls.extract_factory_spec(type(env_obj), env_cfg)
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
                proc_env = cls.find_process_env(owner)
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

    @staticmethod
    def instantiate(
        factory: Callable[..., Any],
        *,
        is_vector_mode: bool,
        env_cfg: Any,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info: Any,
        sandbox: Sandbox | None,
    ) -> Any:
        """Construct one environment instance, forwarding declared context parameters."""
        try:
            sig = inspect.signature(factory)
        except (TypeError, ValueError):
            return factory()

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
            "sandbox": sandbox,
        }
        var_kw_keys = (
            ("cfg", "num_envs", "seed_offset", "total_num_processes", "worker_info")
            if is_vector_mode
            else ("sandbox",)
        )
        kwargs: dict[str, Any] = {}
        for key, val in all_args.items():
            if key in params:
                param = params[key]
                if val is not None or (
                    is_vector_mode and param.default is inspect.Parameter.empty
                ):
                    kwargs[key] = val
            elif has_var_kw and key in var_kw_keys and val is not None:
                kwargs[key] = val
        return factory(**kwargs)

    @classmethod
    def build_wrapper_cfg(
        cls,
        env_cfg: Any,
        *,
        delay_sampler: Any = None,
        video_sub_dir: str | None = None,
        rank: int | None = None,
    ) -> dict[str, Any] | None:
        """Build the shared server-side wrapper config dict for ``EnvWorker`` and ``EnvServer``."""
        wrapper_cfg: dict[str, Any] = {}
        if delay_sampler:
            wrapper_cfg["delay_sampler"] = delay_sampler
        video_cfg = cls.cfg_get(env_cfg, "video_cfg", None)
        if video_cfg is not None and cls.cfg_get(video_cfg, "save_video", False):
            wrapper_cfg["video_cfg"] = video_cfg
            if video_sub_dir is not None:
                wrapper_cfg["video_sub_dir"] = video_sub_dir
        data_collection = cls.cfg_get(env_cfg, "data_collection", None)
        if data_collection is not None and cls.cfg_get(
            data_collection, "enabled", False
        ):
            wrapper_cfg["data_collection"] = data_collection
            if rank is not None:
                wrapper_cfg["rank"] = rank
        return wrapper_cfg or None

    @classmethod
    def apply_wrappers(
        cls,
        env: Any,
        *,
        wrapper_cfg: Mapping[str, Any] | None,
        num_envs: int,
    ) -> Any:
        """Apply server-side wrappers (``InsertDelay``, ``RecordVideo``, ``CollectEpisode``)."""
        if not wrapper_cfg:
            return env

        delay_sampler = wrapper_cfg.get("delay_sampler")
        if delay_sampler:
            from ..wrappers import InsertDelay

            env = InsertDelay(env, cls.to_cfg_obj(delay_sampler))

        video_cfg = wrapper_cfg.get("video_cfg")
        if video_cfg and cls.cfg_get(video_cfg, "save_video", False):
            from ..wrappers import RecordVideo

            env = RecordVideo(
                env,
                cls.to_cfg_obj(video_cfg),
                video_sub_dir=wrapper_cfg.get("video_sub_dir"),
            )

        data_collection = wrapper_cfg.get("data_collection")
        if data_collection and cls.cfg_get(data_collection, "enabled", False):
            from ..wrappers import CollectEpisode

            dc = cls.to_cfg_obj(data_collection)
            env = CollectEpisode(
                env,
                save_dir=cls.cfg_get(dc, "save_dir"),
                rank=int(wrapper_cfg.get("rank", 0)),
                num_envs=num_envs,
                export_format=cls.cfg_get(dc, "export_format", "pickle_episode"),
                robot_type=cls.cfg_get(dc, "robot_type", "panda"),
                fps=cls.cfg_get(dc, "fps", 10),
                only_success=cls.cfg_get(dc, "only_success", False),
                finalize_interval=cls.cfg_get(dc, "finalize_interval", 100),
                resume=bool(cls.cfg_get(dc, "resume", False)),
                streaming=cls.cfg_get(dc, "streaming", False),
            )
        return env

    @classmethod
    def is_physical(cls, env_obj: Any) -> bool:
        for target in cls.walk_chain(env_obj):
            if cls._is_process_env(target):
                return bool(target.physical)
            if isinstance(target, Env) and target.physical:
                return True
        return False

    @staticmethod
    def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
        if isinstance(cfg, Mapping):
            return cfg.get(key, default)
        return getattr(cfg, key, default)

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

    @classmethod
    def to_plain_data(cls, value: Any) -> Any:
        """Convert OmegaConf containers and Paths into JSON-serializable structures."""
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(value):
                return OmegaConf.to_container(value, resolve=True)
        except ImportError:
            pass
        if isinstance(value, Mapping):
            return {str(k): cls.to_plain_data(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls.to_plain_data(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        return value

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
        for parent in (yaml_path.parent, *yaml_path.parents):
            if (parent / "rlinf").is_dir() and (parent / "examples").is_dir():
                repo_root = parent
                break
        if repo_root is None:
            with contextlib.suppress(FileNotFoundError):
                repo_root = RecipeCatalog.find_repo_root(None)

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
                return cls._extract_omegaconf_slices(cfg, yaml_path, split)

            try:
                from omegaconf import OmegaConf

                cfg = OmegaConf.load(yaml_path)
                if overrides:
                    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
                return cls._extract_omegaconf_slices(cfg, yaml_path, split)
            except ImportError:
                return cls._extract_plain_slices(
                    probe_raw, yaml_path, split, overrides=overrides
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
    def _extract_omegaconf_slices(
        cls, cfg: Any, yaml_path: Path, split: str
    ) -> dict[str, Any]:
        from omegaconf import OmegaConf

        env_node = OmegaConf.select(cfg, "env", default=None)
        if env_node is None or not OmegaConf.is_dict(env_node):
            raise ValueError(f"Expected 'env.{split}' section in {yaml_path}.")
        split_node = OmegaConf.select(cfg, f"env.{split}", default=None)
        if split_node is None or not OmegaConf.is_dict(split_node):
            raise ValueError(
                f"Expected 'env.{split}' section in {yaml_path}; found keys "
                f"{list(env_node.keys())}."
            )
        split_dict = OmegaConf.to_container(split_node, resolve=True)
        if not isinstance(split_dict, dict):
            raise ValueError(f"Expected mapping at env.{split} in {yaml_path}.")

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
        env_sandbox = OmegaConf.select(cfg, "env.sandbox", default=None)
        env_warm_size = OmegaConf.select(cfg, "env.warm_size", default=None)
        stage_num_raw = OmegaConf.select(cfg, "rollout.pipeline_stage_num", default=1)
        policy_setup = OmegaConf.select(
            cfg, "actor.model.policy_setup", default=None
        ) or OmegaConf.select(cfg, "rollout.model.policy_setup", default=None)
        placement_node = OmegaConf.select(
            cfg, "cluster.component_placement", default=None
        )
        has_env_placement = OmegaConf.is_dict(
            placement_node
        ) and cls._has_component_placement(placement_node, "env")
        return {
            "cfg": cfg,
            "split_dict": split_dict,
            "sandboxes": sandboxes,
            "env_dir": env_dir,
            "env_python": env_python,
            "env_process": env_process,
            "env_sandbox": env_sandbox,
            "env_warm_size": env_warm_size,
            "delay_sampler": delay_sampler,
            "stage_num": max(1, int(stage_num_raw if stage_num_raw is not None else 1)),
            "policy_setup": policy_setup,
            "has_env_placement": has_env_placement,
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
        yaml_path: Path,
        split: str,
        *,
        overrides: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(raw_dict, Mapping):
            raise ValueError(f"Expected YAML mapping in {yaml_path}.")
        if overrides:
            raw_dict = cls._apply_plain_overrides(raw_dict, overrides)
        env_root = raw_dict.get("env")
        if not isinstance(env_root, Mapping) or split not in env_root:
            raise ValueError(
                f"Expected 'env.{split}' section in {yaml_path}; found keys "
                f"{list(env_root.keys()) if isinstance(env_root, Mapping) else None}."
            )
        split_dict = env_root[split]
        if not isinstance(split_dict, Mapping):
            raise ValueError(f"Expected mapping at env.{split} in {yaml_path}.")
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
        return {
            "cfg": raw_dict,
            "split_dict": dict(split_dict),
            "sandboxes": raw_dict.get("sandboxes"),
            "env_dir": env_root.get("dir"),
            "env_python": env_root.get("python"),
            "env_process": env_root.get("process"),
            "env_sandbox": env_root.get("sandbox"),
            "env_warm_size": env_root.get("warm_size"),
            "delay_sampler": env_root.get("delay_sampler"),
            "stage_num": max(1, int(stage_raw if stage_raw is not None else 1)),
            "policy_setup": policy_setup,
            "has_env_placement": cls._has_component_placement(placement_cfg, "env"),
        }

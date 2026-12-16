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

"""Unified environment server hosting embodied simulators, Python envs, and sandboxes.

:class:`EnvServer` builds on :class:`rlinf.scheduler.HTTPServer` (zero ``torch``
and zero ``ray`` required for single-node use):

- Pass a Python environment class or zero-arg factory directly
  (``EnvServer(MyEnv, ...)``), or construct from a registry name, YAML file, or
  :class:`EnvManifest` via :meth:`from_name`, :meth:`from_yaml`, and
  :meth:`from_manifest`.
- Hosts ``num_slots`` simulator slots in one process (sharing one CUDA context
  for multi-stage embodied training), spawns isolated ``--dir`` venvs directly
  with zero parent proxying, or fans out across a Ray :class:`Cluster` with
  single-URL head discovery.
- Accounts for all leases under one lock with rollback on failure, applies
  server-side wrappers (``InsertDelay``, ``RecordVideo``, ``CollectEpisode``),
  and exposes a validated public-method whitelist over ``POST /rpc``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import dataclasses
import inspect
import json
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import yaml

from rlinf.cli.launcher import VenvResolver
from rlinf.scheduler.connection.http import HTTPServer, RPCError
from rlinf.scheduler.transport.codec import CompressionCodec

from .env import Env, EnvPhase, EvalResult, ShardConfig, VectorEnv
from .install.manifest import EnvManifest
from .registry import EnvRegistry
from .sandbox import (
    LeaseSpec,
    Sandbox,
    SandboxCapabilities,
    SandboxRegistry,
    VenvSandbox,
)

if TYPE_CHECKING:
    from .client import EnvClient

logger = logging.getLogger(__name__)

# HTTP status used when a cooperative-stop env raises KeyboardInterrupt so the
# server event loop stays alive and EnvClient can re-raise KeyboardInterrupt.
STOPPED_HTTP_STATUS: int = 499
_RELEASING_LEASE_SENTINEL: str = "__releasing__"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish ``payload`` to ``path`` atomically via a sibling temp file + ``os.replace``."""
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(json.dumps(payload))
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


async def _await_or_interrupt(awaitable: Any) -> Any:
    """Await an env coroutine, mapping cooperative-stop KeyboardInterrupt to HTTP 499."""
    try:
        return await awaitable
    except KeyboardInterrupt as exc:
        raise RPCError(
            STOPPED_HTTP_STATUS,
            str(exc) or "Environment operation interrupted by cooperative stop.",
        ) from None


# Names belonging to EnvClient's own control/data contract; never forwarded via /rpc.
RESERVED_CLIENT_NAMES: frozenset[str] = frozenset(
    {
        "async_client",
        "cancel_group",
        "chunk_step",
        "close",
        "close_slot",
        "connect",
        "device",
        "endpoints",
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
        "put_file",
        "release",
        "reset",
        "resume",
        "slot",
        "slot_id",
        "slots",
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
        RESERVED_CLIENT_NAMES | _GYM_WRAPPER_INTROSPECTION_METHODS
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

    @classmethod
    def walk_chain(cls, obj: Any):
        """Yield ``obj`` followed by each wrapped ``.env`` object without cycles."""
        seen: set[int] = set()
        cur = obj
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            yield cur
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
        """Bind the slot affinity thread to ``device`` when PyTorch is already loaded."""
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

    @classmethod
    def collect_methods(cls, env_obj: Any) -> set[str]:
        """Collect public callable method names along ``env_obj`` and its wrapper chain."""
        methods: set[str] = set()
        for target in cls.walk_chain(env_obj):
            methods.update(cls.collect_class_methods(type(target)))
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
    def extract_static_meta(
        cls, env_obj: Any, *, default_num_envs: int
    ) -> dict[str, Any]:
        """Extract read-only metadata cached once on ``GET /health``."""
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
            if found and dev_val is not None:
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
                meta["spec"] = dict(raw_spec)
        return meta

    @staticmethod
    def filter_reset_kwargs(
        reset_fn: Callable[..., Any],
        *,
        seed: Any,
        options: Any,
        env_ids: Any,
        extra_kwargs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Filter reset kwargs against ``reset_fn``'s signature (shared by sync/async)."""
        try:
            sig = inspect.signature(reset_fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            accepted = set(sig.parameters.keys())
        except (TypeError, ValueError):
            has_var_kw = True
            accepted = set()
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
        """Construct one environment instance according to its explicit mode contract."""
        try:
            sig = inspect.signature(factory)
        except (TypeError, ValueError):
            return factory()

        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

        if not is_vector_mode:
            if sandbox is not None and (has_var_kw or "sandbox" in params):
                return factory(sandbox=sandbox)
            return factory()

        vector_args: dict[str, Any] = {
            "cfg": env_cfg,
            "num_envs": num_envs,
            "seed_offset": seed_offset,
            "total_num_processes": total_num_processes,
            "worker_info": worker_info,
        }
        kwargs: dict[str, Any] = {}
        for key, val in vector_args.items():
            if key in params:
                param = params[key]
                if val is not None or param.default is inspect.Parameter.empty:
                    kwargs[key] = val
            elif has_var_kw and val is not None:
                kwargs[key] = val
        return factory(**kwargs)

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
            from .wrappers import InsertDelay

            env = InsertDelay(env, cls.to_cfg_obj(delay_sampler))

        video_cfg = wrapper_cfg.get("video_cfg")
        if video_cfg and cls.cfg_get(video_cfg, "save_video", False):
            from .wrappers import RecordVideo

            env = RecordVideo(
                env,
                cls.to_cfg_obj(video_cfg),
                video_sub_dir=wrapper_cfg.get("video_sub_dir"),
            )

        data_collection = wrapper_cfg.get("data_collection")
        if data_collection and cls.cfg_get(data_collection, "enabled", False):
            from .wrappers import CollectEpisode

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
        return any(
            isinstance(target, Env) and target.physical
            for target in cls.walk_chain(env_obj)
        )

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
                return cls._extract_plain_slices(probe_raw, yaml_path, split)

    @staticmethod
    def _extract_omegaconf_slices(
        cfg: Any, yaml_path: Path, split: str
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
        stage_num_raw = OmegaConf.select(cfg, "rollout.pipeline_stage_num", default=1)
        policy_setup = OmegaConf.select(
            cfg, "actor.model.policy_setup", default=None
        ) or OmegaConf.select(cfg, "rollout.model.policy_setup", default=None)
        has_env_placement = (
            OmegaConf.select(cfg, "cluster.component_placement.env", default=None)
            is not None
        )
        return {
            "cfg": cfg,
            "split_dict": split_dict,
            "sandboxes": sandboxes,
            "env_dir": env_dir,
            "delay_sampler": delay_sampler,
            "stage_num": max(1, int(stage_num_raw if stage_num_raw is not None else 1)),
            "policy_setup": policy_setup,
            "has_env_placement": has_env_placement,
        }

    @staticmethod
    def _extract_plain_slices(
        raw_dict: Any, yaml_path: Path, split: str
    ) -> dict[str, Any]:
        if not isinstance(raw_dict, Mapping):
            raise ValueError(f"Expected YAML mapping in {yaml_path}.")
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
        return {
            "cfg": raw_dict,
            "split_dict": dict(split_dict),
            "sandboxes": raw_dict.get("sandboxes"),
            "env_dir": env_root.get("dir"),
            "delay_sampler": env_root.get("delay_sampler"),
            "stage_num": max(1, int(stage_raw if stage_raw is not None else 1)),
            "policy_setup": policy_setup,
            "has_env_placement": False,
        }


@dataclass
class _SlotState:
    """One isolated execution slot with dedicated thread affinity for simulators."""

    slot_id: int
    seed_offset: int
    total_num_processes: int
    device: Any = None
    env: Any = None
    sandbox: Sandbox | None = None
    executor: ThreadPoolExecutor | None = None
    owner_lease_id: str | None = None
    step_count: int = 0
    last_options: dict[str, Any] | None = None
    is_forked: bool = False

    def ensure_executor(self) -> ThreadPoolExecutor:
        if self.executor is None:
            dev = self.device
            self.executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"rlinf-env-slot-{self.slot_id}",
                initializer=_EnvInspector.set_thread_device,
                initargs=(dev,),
            )
        return self.executor

    async def run_sync(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        executor = self.ensure_executor()
        try:
            return await loop.run_in_executor(executor, lambda: fn(*args, **kwargs))
        except KeyboardInterrupt as exc:
            raise RPCError(
                STOPPED_HTTP_STATUS,
                str(exc) or "Environment operation interrupted by cooperative stop.",
            ) from None

    def shutdown_executor(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None


@dataclass
class _LeaseRecord:
    """Active client lease owning one or more slots under a single ``lease_id``."""

    lease_id: str
    slot_ids: list[int]
    generation: int = 0
    group_id: str | None = None
    is_batch: bool = False
    last_heartbeat: float = field(default_factory=time.monotonic)


class EnvServer:
    """Unified environment server hosting embodied simulators, Python envs, and sandboxes."""

    _OPENENV_DEFAULT_LEASE: ClassVar[str] = "__openenv_default__"

    def __init__(
        self,
        env_cls_or_factory: type[Any] | Callable[..., Any],
        *,
        num_envs: int = 1,
        num_slots: int = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Any = None,
        placement: Any = None,
        compression: CompressionCodec = "none",
        device: Any = None,
        lease_ttl_s: float = 120.0,
        name: str | None = None,
        shard: ShardConfig | None = None,
    ) -> None:
        """Create an :class:`EnvServer` hosting a Python environment class or factory.

        To serve a registered or installed environment by name or YAML config,
        use :meth:`from_name`, :meth:`from_yaml`, or :meth:`from_manifest`.
        """
        if isinstance(env_cls_or_factory, str):
            raise TypeError(
                f"EnvServer() expects an Env class or callable factory, got str "
                f"{env_cls_or_factory!r}. Use EnvServer.from_name({env_cls_or_factory!r}, ...) "
                f"to serve a registered or installed environment by name."
            )
        if not callable(env_cls_or_factory):
            raise TypeError(
                f"Expected callable Env class or factory, got {env_cls_or_factory!r}."
            )
        is_vector = isinstance(env_cls_or_factory, type) and issubclass(
            env_cls_or_factory, VectorEnv
        )
        manifest = EnvManifest(
            name=name
            or _EnvInspector.sanitize_env_name(
                getattr(env_cls_or_factory, "__name__", None)
            ),
            mode="vector" if is_vector else "session",
            sandbox=sandbox.sandbox_name if sandbox is not None else "venv",
            loader=env_cls_or_factory,
        )
        self._init_from_manifest(
            manifest,
            env_factory=env_cls_or_factory,
            num_envs=num_envs,
            num_slots=num_slots,
            host=host,
            port=port,
            sandbox=sandbox,
            dir=dir,
            warm_size=warm_size,
            env_cfg=env_cfg,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            lease_ttl_s=lease_ttl_s,
            shard=shard,
        )

    def _init_from_manifest(
        self,
        manifest: EnvManifest,
        *,
        env_factory: Callable[..., Any] | None,
        num_envs: int,
        num_slots: int,
        host: str,
        port: int,
        sandbox: Sandbox | None,
        dir: str | Path,
        warm_size: int,
        env_cfg: Any,
        cluster: Any,
        placement: Any,
        compression: CompressionCodec,
        device: Any,
        lease_ttl_s: float,
        shard: ShardConfig | None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError(f"Expected num_envs > 0, got {num_envs}.")
        if num_slots <= 0:
            raise ValueError(f"Expected num_slots > 0, got {num_slots}.")
        if warm_size < 0:
            raise ValueError(f"Expected warm_size >= 0, got {warm_size}.")
        if lease_ttl_s <= 0:
            raise ValueError(f"Expected lease_ttl_s > 0, got {lease_ttl_s}.")
        if sandbox is not None:
            if not isinstance(sandbox, Sandbox):
                raise TypeError(
                    f"Expected Sandbox instance, got {type(sandbox).__name__}."
                )
            if sandbox.is_started:
                raise ValueError(
                    f"Expected unstarted Sandbox blueprint, got started {sandbox.sandbox_name!r}."
                )

        shard_cfg = shard if shard is not None else ShardConfig()
        self._manifest = manifest
        self._env_factory: Callable[..., Any] | None = env_factory
        self._env_dir = Path(dir).expanduser().resolve()
        self._host = host
        self._port = int(port)
        self._num_envs = int(num_envs)
        self._num_slots = int(num_slots)
        self._warm_size = int(
            sandbox.warm_size
            if (warm_size == 0 and sandbox is not None and sandbox.warm_size)
            else warm_size
        )
        self._env_cfg = env_cfg
        self._cluster = cluster
        self._placement = placement
        self._compression: CompressionCodec = compression
        self._device = _EnvInspector.normalize_device(device)
        self._lease_ttl_s = float(lease_ttl_s)
        self._seed_offset = shard_cfg.seed_offset
        self._total_num_processes = shard_cfg.total_num_processes
        self._worker_info = shard_cfg.worker_info
        self._wrapper_cfg: dict[str, Any] | None = (
            dict(shard_cfg.wrapper_cfg) if shard_cfg.wrapper_cfg is not None else None
        )

        self._sandbox_blueprint: Sandbox = (
            sandbox.clone()
            if sandbox is not None
            else SandboxRegistry.resolve(manifest)
        )
        caps = type(self._sandbox_blueprint).probe()
        if not caps.available:
            raise RuntimeError(
                f"Sandbox {self._sandbox_blueprint.sandbox_name!r} for "
                f"{manifest.name!r} is unavailable: {caps.reason}"
            )
        self._sandbox_caps: SandboxCapabilities = caps

        self._is_vector_mode = manifest.mode == "vector"
        self._capacity = (
            self._num_slots
            if self._is_vector_mode
            else max(self._num_slots, self._num_envs)
        )

        self._http_server: HTTPServer | None = None
        self._child_proc: subprocess.Popen[bytes] | None = None
        self._child_log_tail: deque[str] = deque(maxlen=64)
        self._external_url: str | None = None
        self._external_slots: list[dict[str, Any]] | None = None
        self._cluster_workers: Any = None
        self._cluster_slots: list[dict[str, Any]] | None = None

        self._slots: list[_SlotState] = []
        self._leases: dict[str, _LeaseRecord] = {}
        self._lease_gen: int = 0
        self._warm_sandboxes: list[Sandbox] = []
        self._allowed_methods: set[str] = set()
        self._meta: dict[str, Any] = {
            "num_envs": self._num_envs,
            "device": str(self._device) if self._device is not None else None,
            "supports_cooperative_stop": False,
            "spec": {},
        }
        self._phase: EnvPhase = EnvPhase.ROLLOUT
        self._lease_lock: asyncio.Lock | None = None
        self._reaper_task: asyncio.Task[None] | None = None
        self._started = False
        self._closed = False

    @classmethod
    def from_manifest(
        cls,
        manifest: EnvManifest,
        *,
        num_envs: int = 1,
        num_slots: int = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Any = None,
        placement: Any = None,
        compression: CompressionCodec = "none",
        device: Any = None,
        lease_ttl_s: float = 120.0,
        shard: ShardConfig | None = None,
    ) -> EnvServer:
        """Create an :class:`EnvServer` directly from an :class:`EnvManifest`."""
        resolved_sb = SandboxRegistry.resolve(manifest, override=sandbox)
        inst = cls.__new__(cls)
        inst._init_from_manifest(
            manifest,
            env_factory=None,
            num_envs=num_envs,
            num_slots=num_slots,
            host=host,
            port=port,
            sandbox=resolved_sb,
            dir=dir,
            warm_size=warm_size,
            env_cfg=env_cfg,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            lease_ttl_s=lease_ttl_s,
            shard=shard,
        )
        return inst

    @classmethod
    def from_name(
        cls,
        name: str,
        *,
        num_envs: int = 1,
        num_slots: int = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Any = None,
        placement: Any = None,
        compression: CompressionCodec = "none",
        device: Any = None,
        lease_ttl_s: float = 120.0,
        shard: ShardConfig | None = None,
    ) -> EnvServer:
        """Create an :class:`EnvServer` by resolving ``name`` from registry or ``--dir``."""
        manifest = EnvRegistry.get(name, env_dir=dir)
        installed_sb = EnvRegistry.get_installed_sandbox(name, env_dir=dir)
        if sandbox is None and installed_sb and installed_sb != manifest.sandbox:
            manifest = replace(manifest, sandbox=installed_sb)
        return cls.from_manifest(
            manifest,
            num_envs=num_envs,
            num_slots=num_slots,
            host=host,
            port=port,
            sandbox=sandbox,
            dir=dir,
            warm_size=warm_size,
            env_cfg=env_cfg,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            lease_ttl_s=lease_ttl_s,
            shard=shard,
        )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        split: str = "train",
        host: str = "127.0.0.1",
        port: int = 0,
        dir: str | Path | None = None,
        cluster: Any = None,
        placement: Any = None,
        compression: CompressionCodec = "none",
        device: Any = None,
        lease_ttl_s: float = 120.0,
        overrides: Sequence[str] | None = None,
    ) -> EnvServer:
        """Build an :class:`EnvServer` from an RLinf training or evaluation YAML file."""
        yaml_path = Path(path).expanduser().resolve()
        if not yaml_path.is_file():
            raise FileNotFoundError(f"YAML config not found: {yaml_path}")

        slices = _YamlConfigLoader.load_slices(
            yaml_path, split=split, overrides=overrides
        )
        split_dict = slices["split_dict"]
        env_name = str(split_dict.get("env_type") or "")
        if not env_name:
            raise ValueError(f"Missing 'env.{split}.env_type' in {yaml_path}.")

        # Derive embodied defaults (such as ManiSkill control_mode) without resolving
        # unrelated actor/runner config keys.
        split_dict_mutable = dict(split_dict)
        try:
            from rlinf.config import resolve_embodied_env_defaults

            minimal_full: dict[str, Any] = {}
            if slices["policy_setup"]:
                minimal_full["actor"] = {
                    "model": {"policy_setup": slices["policy_setup"]}
                }
            resolve_embodied_env_defaults(
                env_name, split_dict_mutable, minimal_full, mode=split
            )
        except ImportError:
            pass

        resolved_dir = (
            dir or split_dict_mutable.get("dir") or slices["env_dir"] or ".rlinf"
        )
        raw_total = split_dict_mutable.get("total_num_envs")
        total_num_envs = int(raw_total) if raw_total is not None else 1
        stage_num = int(slices["stage_num"])

        resolved_placement = placement
        shard_count = 1
        if cluster is not None:
            if resolved_placement is None and slices["has_env_placement"]:
                from rlinf.utils.placement import EmbodiedComponentPlacement

                resolved_placement = EmbodiedComponentPlacement(
                    slices["cfg"], cluster
                ).get_strategy("env")
            if resolved_placement is not None:
                shard_count = max(1, len(resolved_placement.get_placement(cluster)))
            else:
                shard_count = max(1, int(cluster.num_nodes))
        total_slots = shard_count * stage_num
        num_envs_per_slot = max(1, total_num_envs // total_slots)

        sandbox_override: Sandbox | None = None
        sandbox_ref = split_dict_mutable.get("sandbox")
        sandboxes_root = slices["sandboxes"]
        if sandbox_ref is not None:
            if not isinstance(sandbox_ref, str) or not sandbox_ref.strip():
                raise ValueError(
                    f"Expected env.{split}.sandbox to be a sandbox name defined under "
                    f"top-level 'sandboxes:', got {sandbox_ref!r}."
                )
            ref = sandbox_ref.strip()
            if not isinstance(sandboxes_root, Mapping) or ref not in sandboxes_root:
                known = (
                    sorted(sandboxes_root)
                    if isinstance(sandboxes_root, Mapping)
                    else []
                )
                raise ValueError(
                    f"env.{split}.sandbox references unknown sandbox {ref!r}; declare "
                    f"it under top-level 'sandboxes:' (defined: {known})."
                )
            sandbox_override = SandboxRegistry.from_config(
                sandboxes_root[ref], path=f"sandboxes.{ref}"
            )

        raw_warm = split_dict_mutable.get("warm_size")
        warm_size = int(raw_warm) if raw_warm is not None else 0
        wrapper_cfg: dict[str, Any] = {}
        if split == "train" and slices["delay_sampler"]:
            wrapper_cfg["delay_sampler"] = slices["delay_sampler"]
        if split_dict_mutable.get("video_cfg"):
            wrapper_cfg["video_cfg"] = split_dict_mutable["video_cfg"]
            wrapper_cfg["video_sub_dir"] = split
        if split_dict_mutable.get("data_collection"):
            wrapper_cfg["data_collection"] = split_dict_mutable["data_collection"]

        split_env_cfg = _EnvInspector.to_cfg_obj(split_dict_mutable)
        return cls.from_name(
            env_name,
            num_envs=num_envs_per_slot,
            num_slots=stage_num,
            host=host,
            port=port,
            sandbox=sandbox_override,
            dir=resolved_dir,
            warm_size=warm_size,
            env_cfg=split_env_cfg,
            cluster=cluster,
            placement=resolved_placement,
            compression=compression,
            device=device,
            lease_ttl_s=lease_ttl_s,
            shard=ShardConfig(
                seed_offset=0,
                total_num_processes=total_slots,
                wrapper_cfg=wrapper_cfg or None,
            ),
        )

    @property
    def name(self) -> str:
        """Environment name hosted by this server."""
        return self._manifest.name

    @property
    def num_envs(self) -> int:
        """Number of environments per slot (vector) or total slots (session)."""
        return self._num_envs

    @property
    def num_slots(self) -> int:
        """Number of hosted slots on this server."""
        return self._capacity

    @property
    def warm_count(self) -> int:
        """Current number of warm standby sandboxes."""
        return len(self._warm_sandboxes)

    @property
    def url(self) -> str:
        """Bound HTTP URL clients connect to (available after :meth:`start`)."""
        if self._external_url is not None:
            return self._external_url
        if self._http_server is not None:
            return self._http_server.url
        raise RuntimeError("EnvServer has not been started yet.")

    @property
    def is_running(self) -> bool:
        """Return True while the server is started and not closed."""
        return self._started and not self._closed

    @property
    def allowed_methods(self) -> frozenset[str]:
        """Public environment methods whitelisted for ``POST /rpc``."""
        return frozenset(self._allowed_methods)

    @property
    def meta(self) -> dict[str, Any]:
        """Static environment metadata advertised on ``GET /health``."""
        return dict(self._meta)

    @property
    def target_python(self) -> str | None:
        """Isolated venv Python executable if it differs from the current interpreter."""
        if not isinstance(self._sandbox_blueprint, VenvSandbox):
            return None
        artifact = self._sandbox_blueprint.prepare(self._manifest, self._env_dir)
        py_exec = artifact.python_executable
        if not py_exec:
            return None
        if VenvResolver.python_env_identity(
            py_exec
        ) == VenvResolver.python_env_identity(sys.executable):
            return None
        return py_exec

    def slot_descriptors(self) -> list[dict[str, Any]]:
        """Return ordered slot discovery records exposed by this server."""
        if self._cluster_slots is not None:
            return list(self._cluster_slots)
        if self._external_slots is not None:
            return [dict(item) for item in self._external_slots]
        return [
            {
                "slot_id": slot.slot_id,
                "global_slot_id": slot.slot_id,
                "seed_offset": slot.seed_offset,
                "total_num_processes": slot.total_num_processes,
            }
            for slot in self._slots
        ]

    def client(
        self,
        *,
        slot_id: int | None = None,
        transport: Any = "auto",
        timeout_s: float = 120.0,
    ) -> EnvClient[Any]:
        """Return an :class:`EnvClient` connected directly to this server."""
        from .client import EnvClient

        return EnvClient(
            self.url,
            slot_id=slot_id,
            transport=transport,
            compression=self._compression,
            device=self._device,
            timeout_s=timeout_s,
        )

    def _resolve_factory(self) -> Callable[..., Any] | None:
        if self._env_factory is not None:
            return self._env_factory
        if self._manifest.loader is not None:
            self._env_factory = self._manifest.resolve_loader()
            return self._env_factory
        if self._manifest.mode == "vector":
            from . import get_env_cls

            self._env_factory = get_env_cls(self._manifest.name, self._env_cfg)
            return self._env_factory
        return None

    async def _create_sandbox_instance(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
        base_workdir: Path | None = None,
    ) -> Sandbox:
        inst = self._sandbox_blueprint.clone()
        lease_spec = LeaseSpec(
            lease_id=lease_id,
            task=dict(task or {}),
            resources=self._manifest.resources,
            base_workdir=base_workdir,
            env_dir=self._env_dir,
        )
        await inst.start(self._manifest, lease_spec)
        return inst

    async def _acquire_sandbox(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
    ) -> Sandbox:
        if self._warm_sandboxes and not task:
            sb = self._warm_sandboxes.pop()
            if await sb.health():
                return sb
            with contextlib.suppress(Exception):
                await sb.close()
        return await self._create_sandbox_instance(lease_id=lease_id, task=task)

    async def _fill_warm_pool(self, target: int) -> int:
        if self._is_vector_mode or self._resolve_factory() is not None:
            return 0
        created = 0
        while not self._closed:
            if self._lease_lock is not None:
                async with self._lease_lock:
                    if len(self._warm_sandboxes) >= target:
                        break
            elif len(self._warm_sandboxes) >= target:
                break
            sb = await self._create_sandbox_instance(
                lease_id=f"warm-{uuid.uuid4().hex[:10]}"
            )
            kept = False
            if self._lease_lock is not None:
                async with self._lease_lock:
                    if not self._closed and len(self._warm_sandboxes) < target:
                        self._warm_sandboxes.append(sb)
                        kept = True
            elif not self._closed and len(self._warm_sandboxes) < target:
                self._warm_sandboxes.append(sb)
                kept = True
            if kept:
                created += 1
            else:
                with contextlib.suppress(Exception):
                    await sb.close()
                break
        return created

    async def _close_uncommitted_runtime(
        self,
        slot: _SlotState,
        *,
        env_obj: Any | None,
        sandbox: Sandbox | None,
    ) -> None:
        """Close newly constructed env/sandbox objects that were not committed to a slot."""
        if env_obj is not None:
            close_fn = _EnvInspector.resolve_method(env_obj, "close")
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    if inspect.iscoroutinefunction(close_fn):
                        await close_fn()
                    else:
                        await slot.run_sync(close_fn)
        if sandbox is not None:
            with contextlib.suppress(Exception):
                await sandbox.close()

    async def _prepare_slot_runtime(
        self,
        slot: _SlotState,
        *,
        task: dict[str, Any] | None = None,
        existing_env: Any | None = None,
        existing_sandbox: Sandbox | None = None,
    ) -> tuple[Any | None, Sandbox | None, bool, bool]:
        """Construct missing env/sandbox into local values without mutating ``slot``.

        Returns ``(env_obj, sandbox_obj, created_env, created_sandbox)``.
        """
        factory = self._resolve_factory()
        if factory is not None:
            if existing_env is not None:
                return existing_env, existing_sandbox, False, False
            sb: Sandbox | None = existing_sandbox
            created_sb = False
            if sb is None and self._sandbox_blueprint.sandbox_name != "venv":
                sb = await self._acquire_sandbox(
                    lease_id=f"slot-{slot.slot_id}-{uuid.uuid4().hex[:8]}",
                    task=task,
                )
                created_sb = True
            try:

                def _build() -> Any:
                    env = _EnvInspector.instantiate(
                        factory,
                        is_vector_mode=self._is_vector_mode,
                        env_cfg=self._env_cfg,
                        num_envs=self._num_envs,
                        seed_offset=slot.seed_offset,
                        total_num_processes=slot.total_num_processes,
                        worker_info=self._worker_info,
                        sandbox=sb,
                    )
                    return _EnvInspector.apply_wrappers(
                        env,
                        wrapper_cfg=self._wrapper_cfg,
                        num_envs=self._num_envs,
                    )

                env_obj = await slot.run_sync(_build)
            except BaseException:
                if created_sb and sb is not None:
                    with contextlib.suppress(Exception):
                        await sb.close()
                raise
            return env_obj, sb, True, created_sb

        if existing_sandbox is not None:
            return None, existing_sandbox, False, False
        sb = await self._acquire_sandbox(
            lease_id=f"slot-{slot.slot_id}-{uuid.uuid4().hex[:8]}",
            task=task,
        )
        return None, sb, False, True

    async def _ensure_slot_env(
        self,
        slot: _SlotState,
        *,
        task: dict[str, Any] | None = None,
    ) -> None:
        """Create and attach the Python env or sandbox backing ``slot`` (startup path)."""
        try:
            env_obj, sb, created_env, created_sb = await self._prepare_slot_runtime(
                slot,
                task=task,
                existing_env=slot.env,
                existing_sandbox=slot.sandbox,
            )
        except BaseException:
            slot.shutdown_executor()
            raise
        if created_env and env_obj is not None:
            slot.env = env_obj
            self._allowed_methods.update(_EnvInspector.collect_methods(env_obj))
            self._meta = _EnvInspector.extract_static_meta(
                env_obj, default_num_envs=self._num_envs
            )
        if created_sb and sb is not None:
            slot.sandbox = sb

    def _detach_lease_locked(
        self, lease_id: str
    ) -> tuple[
        int, list[tuple[_SlotState, Any | None, Any | None, Sandbox | None, bool]]
    ]:
        """Detach ``lease_id`` and its slot resources synchronously under ``_lease_lock``.

        Slots requiring async teardown (physical ``hold()``, ``close()``, or sandbox
        reset/close) are held with ``_RELEASING_LEASE_SENTINEL`` until
        :meth:`_finalize_detached_slots` completes outside ``_lease_lock``.
        """
        record = self._leases.pop(lease_id, None)
        if record is None:
            return 0, []
        released = 0
        work: list[tuple[_SlotState, Any | None, Any | None, Sandbox | None, bool]] = []
        for sid in record.slot_ids:
            slot = self._slots[sid]
            if slot.owner_lease_id != lease_id:
                continue
            slot.step_count = 0
            slot.last_options = None
            was_forked = slot.is_forked
            slot.is_forked = False
            released += 1

            env_to_hold = (
                slot.env
                if (slot.env is not None and _EnvInspector.is_physical(slot.env))
                else None
            )
            should_close_env = not self._is_vector_mode and (
                slot.sandbox is not None or was_forked
            )
            env_to_close = slot.env if should_close_env else None
            if should_close_env:
                slot.env = None
            sb = slot.sandbox
            slot.sandbox = None

            if env_to_hold is not None or env_to_close is not None or sb is not None:
                slot.owner_lease_id = _RELEASING_LEASE_SENTINEL
                work.append((slot, env_to_hold, env_to_close, sb, was_forked))
            else:
                slot.owner_lease_id = None
        return released, work

    async def _finalize_one_detached_slot(
        self,
        slot: _SlotState,
        env_to_hold: Any | None,
        env_to_close: Any | None,
        sb: Sandbox | None,
        was_forked: bool,
    ) -> None:
        """Run detached slot teardown outside ``_lease_lock``, then clear the sentinel."""
        try:
            if env_to_hold is not None:
                hold_fn = _EnvInspector.resolve_method(env_to_hold, "hold")
                if callable(hold_fn):
                    with contextlib.suppress(Exception):
                        if inspect.iscoroutinefunction(hold_fn):
                            await hold_fn()
                        else:
                            # Run out-of-band so a wedged step()/reset() on slot.executor
                            # never blocks physical hold() or unrelated slots.
                            await asyncio.to_thread(hold_fn)
            if env_to_close is not None:
                close_fn = _EnvInspector.resolve_method(env_to_close, "close")
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        if inspect.iscoroutinefunction(close_fn):
                            await close_fn()
                        else:
                            await slot.run_sync(close_fn)
            if sb is not None:
                recycled = False
                if (
                    not was_forked
                    and not self._closed
                    and len(self._warm_sandboxes) < self._warm_size
                    and await sb.health()
                ):
                    try:
                        await sb.reset()
                        if self._lease_lock is not None:
                            async with self._lease_lock:
                                if (
                                    not self._closed
                                    and len(self._warm_sandboxes) < self._warm_size
                                ):
                                    self._warm_sandboxes.append(sb)
                                    recycled = True
                        elif (
                            not self._closed
                            and len(self._warm_sandboxes) < self._warm_size
                        ):
                            self._warm_sandboxes.append(sb)
                            recycled = True
                    except Exception:
                        recycled = False
                if not recycled:
                    with contextlib.suppress(Exception):
                        await sb.close()
        finally:
            if self._lease_lock is not None:
                async with self._lease_lock:
                    if slot.owner_lease_id == _RELEASING_LEASE_SENTINEL:
                        slot.owner_lease_id = None
            elif slot.owner_lease_id == _RELEASING_LEASE_SENTINEL:
                slot.owner_lease_id = None

    async def _finalize_detached_slots(
        self,
        work: list[tuple[_SlotState, Any | None, Any | None, Sandbox | None, bool]],
    ) -> None:
        """Complete async teardown for all detached slots concurrently outside ``_lease_lock``."""
        if not work:
            return
        await asyncio.gather(
            *(self._finalize_one_detached_slot(*item) for item in work)
        )

    async def _reap_expired_leases_loop(self) -> None:
        interval = max(0.2, min(5.0, self._lease_ttl_s / 3.0))
        while not self._closed:
            await asyncio.sleep(interval)
            if self._lease_lock is None:
                continue
            now = time.monotonic()
            reap_work: list[
                tuple[_SlotState, Any | None, Any | None, Sandbox | None, bool]
            ] = []
            async with self._lease_lock:
                expired = [
                    lid
                    for lid, rec in self._leases.items()
                    if (now - rec.last_heartbeat) > self._lease_ttl_s
                ]
                for lid in expired:
                    logger.warning(
                        "EnvServer(%s) reaping expired lease %r after %.1fs idle",
                        self.name,
                        lid,
                        self._lease_ttl_s,
                    )
                    _, work = self._detach_lease_locked(lid)
                    reap_work.extend(work)
            if reap_work:
                await self._finalize_detached_slots(reap_work)

    def _resolve_owned_lease_locked(
        self, lease_id: str, slot_id: int | None
    ) -> tuple[_LeaseRecord, list[_SlotState]]:
        rec = self._leases.get(lease_id)
        if rec is None:
            if slot_id is not None and 0 <= slot_id < len(self._slots):
                slot = self._slots[slot_id]
                if slot.env is None and slot.sandbox is None:
                    raise RPCError(
                        404,
                        f"Slot {slot_id} is not initialized; call reset() first.",
                    )
                if slot.owner_lease_id is None:
                    self._lease_gen += 1
                    slot.owner_lease_id = lease_id
                    rec = _LeaseRecord(
                        lease_id=lease_id,
                        slot_ids=[slot_id],
                        generation=self._lease_gen,
                    )
                    self._leases[lease_id] = rec
                else:
                    raise RPCError(
                        409,
                        f"Slot {slot_id} is currently owned by another active lease.",
                    )
            else:
                raise RPCError(
                    404,
                    f"Lease {lease_id!r} is not active; call reset() first.",
                )
        rec.last_heartbeat = time.monotonic()
        if slot_id is not None:
            if slot_id not in rec.slot_ids:
                raise RPCError(
                    409,
                    f"Lease {lease_id!r} does not own slot {slot_id}.",
                )
            return rec, [self._slots[slot_id]]
        return rec, [self._slots[sid] for sid in rec.slot_ids]

    def _resolve_owned_slots_locked(
        self, lease_id: str, slot_id: int | None
    ) -> list[_SlotState]:
        _, slots = self._resolve_owned_lease_locked(lease_id, slot_id)
        return slots

    async def _call_slot_reset(
        self,
        slot: _SlotState,
        *,
        seed: Any,
        options: Any,
        env_ids: Any,
        is_start: bool | None,
        extra_kwargs: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        if slot.env is not None:
            reset_fn = slot.env.reset
            call_kw = _EnvInspector.filter_reset_kwargs(
                reset_fn,
                seed=seed,
                options=options,
                env_ids=env_ids,
                extra_kwargs=extra_kwargs,
            )
            if inspect.iscoroutinefunction(reset_fn):
                if is_start is not None:
                    slot.env.is_start = bool(is_start)
                res = await _await_or_interrupt(reset_fn(**call_kw))
            else:

                def _do_reset() -> Any:
                    if is_start is not None:
                        slot.env.is_start = bool(is_start)
                    return reset_fn(**call_kw)

                res = await slot.run_sync(_do_reset)
            slot.step_count = 0
            slot.last_options = dict(options) if isinstance(options, Mapping) else None
            if isinstance(res, tuple) and len(res) == 2:
                return res[0], res[1]
            return res, {}

        if slot.sandbox is None:
            raise RPCError(
                400, f"Slot {slot.slot_id} is not initialized; call reset() first."
            )
        await slot.sandbox.reset()
        slot.step_count = 0
        slot.last_options = dict(options) if isinstance(options, Mapping) else None
        instruction = (
            options.get("instruction")
            if isinstance(options, Mapping) and "instruction" in options
            else None
        )
        return instruction, {"workdir": str(slot.sandbox.workdir or "")}

    async def _call_slot_step(self, slot: _SlotState, action: Any) -> Any:
        if slot.env is not None:
            if inspect.iscoroutinefunction(slot.env.step):
                res = await _await_or_interrupt(slot.env.step(action))
            else:
                res = await slot.run_sync(slot.env.step, action)
            slot.step_count += 1
            return res

        if slot.sandbox is None:
            raise RPCError(
                400, f"Slot {slot.slot_id} is not initialized; call reset() first."
            )
        if isinstance(action, Mapping) and "command" in action:
            cmd = action["command"]
            timeout_s = float(action.get("timeout_s", 30.0))
            exec_res = await slot.sandbox.exec(cmd, timeout_s=timeout_s)
        elif isinstance(action, (str, list, tuple)):
            exec_res = await slot.sandbox.exec(action)
        else:
            raise RPCError(
                400,
                f"Sandbox step() expects a command string, argv list, or "
                f"{{'command': ...}}, got {action!r}.",
            )
        slot.step_count += 1
        return (
            exec_res.stdout,
            0.0,
            False,
            exec_res.timed_out,
            exec_res.to_dict(),
        )

    async def _handle_health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "env_name": self._manifest.name,
            "mode": self._manifest.mode,
            "num_envs": self._num_envs,
            "num_slots": self._capacity,
            "capacity": self._capacity,
            "active_slots": sum(
                1
                for s in self._slots
                if s.owner_lease_id is not None
                and s.owner_lease_id != _RELEASING_LEASE_SENTINEL
            ),
            "warm_count": len(self._warm_sandboxes),
            "slots": self.slot_descriptors(),
            "methods": sorted(self._allowed_methods),
            "meta": dict(self._meta),
            "phase": self._phase.value,
        }

    async def _handle_state(self) -> dict[str, Any]:
        active = next(
            (s for s in self._slots if s.owner_lease_id is not None),
            self._slots[0] if self._slots else None,
        )
        return {
            "episode_id": (active.owner_lease_id or "") if active else "",
            "env_name": self._manifest.name,
            "step_count": active.step_count if active else 0,
            "active_slots": sum(
                1
                for s in self._slots
                if s.owner_lease_id is not None
                and s.owner_lease_id != _RELEASING_LEASE_SENTINEL
            ),
        }

    async def _handle_reset(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        # OpenEnv JSON clients omit lease_id; bind them to the default OpenEnv lease.
        is_openenv = "lease_id" not in body
        lease_id = str(body.get("lease_id") or self._OPENENV_DEFAULT_LEASE)
        slot_id = body.get("slot_id")
        if slot_id is not None:
            slot_id = int(slot_id)
            if slot_id < 0 or slot_id >= len(self._slots):
                raise RPCError(
                    400,
                    f"slot_id {slot_id} out of range [0, {len(self._slots)}).",
                )
        batch_size = body.get("batch_size")
        if batch_size is not None:
            batch_size = int(batch_size)
            if batch_size <= 0 or batch_size > len(self._slots):
                raise RPCError(
                    400,
                    f"Requested batch_size={batch_size} exceeds server capacity {len(self._slots)}.",
                )
            if slot_id is not None and batch_size != 1:
                raise RPCError(
                    400,
                    "Cannot combine explicit slot_id with batch_size > 1.",
                )
        group_id = body.get("group_id")
        seed = body.get("seed")
        options = body.get("options") if "options" in body else body.get("task")
        env_ids = body.get("env_ids")
        is_start = body.get("is_start")
        extra_kwargs = dict(body.get("kwargs") or {})
        task_dict = dict(options) if isinstance(options, Mapping) else None

        assert self._lease_lock is not None
        newly_claimed: list[int] = []
        created_lease = False
        while True:
            resize_work: list[
                tuple[_SlotState, Any | None, Any | None, Sandbox | None, bool]
            ] = []
            async with self._lease_lock:
                existing = self._leases.get(lease_id)
                if existing is not None:
                    if slot_id is not None and existing.slot_ids != [slot_id]:
                        raise RPCError(
                            409,
                            f"Lease {lease_id!r} already owns slots {existing.slot_ids}, "
                            f"cannot switch to slot {slot_id}.",
                        )
                    if batch_size is not None and len(existing.slot_ids) != batch_size:
                        free_ids_now = [
                            s.slot_id for s in self._slots if s.owner_lease_id is None
                        ]
                        if len(free_ids_now) + len(existing.slot_ids) < batch_size:
                            raise RPCError(
                                409,
                                f"Cannot resize lease to {batch_size} slot(s): only "
                                f"{len(free_ids_now) + len(existing.slot_ids)} of "
                                f"{len(self._slots)} would be available.",
                            )
                        _, resize_work = self._detach_lease_locked(lease_id)
                        existing = None
                if not resize_work:
                    if existing is None:
                        if slot_id is not None:
                            target_slot = self._slots[slot_id]
                            if (
                                target_slot.owner_lease_id is not None
                                and target_slot.owner_lease_id != lease_id
                            ):
                                raise RPCError(
                                    409,
                                    f"Slot {slot_id} is already leased by another client.",
                                )
                            chosen_ids = [slot_id]
                        else:
                            needed = batch_size if batch_size is not None else 1
                            free_ids = [
                                s.slot_id
                                for s in self._slots
                                if s.owner_lease_id is None
                            ]
                            if len(free_ids) < needed:
                                raise RPCError(
                                    409,
                                    f"Requested {needed} slot(s) but only {len(free_ids)} of "
                                    f"{len(self._slots)} are free.",
                                )
                            chosen_ids = free_ids[:needed]

                        for sid in chosen_ids:
                            self._slots[sid].owner_lease_id = lease_id
                        newly_claimed = list(chosen_ids)
                        created_lease = True
                        self._lease_gen += 1
                        existing = _LeaseRecord(
                            lease_id=lease_id,
                            slot_ids=chosen_ids,
                            generation=self._lease_gen,
                            group_id=str(group_id) if group_id is not None else None,
                            is_batch=(batch_size is not None),
                        )
                        self._leases[lease_id] = existing
                    else:
                        existing.last_heartbeat = time.monotonic()
                        if group_id is not None:
                            existing.group_id = str(group_id)
                        if batch_size is not None:
                            existing.is_batch = True
                        elif len(existing.slot_ids) == 1:
                            existing.is_batch = False
                    lease_gen = existing.generation
                    target_slots = [self._slots[sid] for sid in existing.slot_ids]
                    is_batch_lease = existing.is_batch
                    slot_snapshots = [(s, s.env, s.sandbox) for s in target_slots]
                    break
            await self._finalize_detached_slots(resize_work)

        try:
            # Construct any missing env/sandbox into local values outside _lease_lock,
            # then verify lease generation and commit atomically under _lease_lock so a
            # concurrent cancel_group() or TTL reap never leaks an attached sandbox.
            for slot, existing_env, existing_sb in slot_snapshots:
                (
                    env_obj,
                    sb_obj,
                    created_env,
                    created_sb,
                ) = await self._prepare_slot_runtime(
                    slot,
                    task=task_dict,
                    existing_env=existing_env,
                    existing_sandbox=existing_sb,
                )
                if created_env or created_sb:
                    async with self._lease_lock:
                        cur = self._leases.get(lease_id)
                        still_valid = (
                            cur is not None
                            and cur.generation == lease_gen
                            and slot.owner_lease_id == lease_id
                        )
                        if still_valid:
                            if created_env and env_obj is not None:
                                slot.env = env_obj
                                self._allowed_methods.update(
                                    _EnvInspector.collect_methods(env_obj)
                                )
                                self._meta = _EnvInspector.extract_static_meta(
                                    env_obj, default_num_envs=self._num_envs
                                )
                            if created_sb and sb_obj is not None:
                                slot.sandbox = sb_obj
                    if not still_valid:
                        await self._close_uncommitted_runtime(
                            slot,
                            env_obj=env_obj if created_env else None,
                            sandbox=sb_obj if created_sb else None,
                        )
                        raise RPCError(
                            409,
                            f"Lease {lease_id!r} was cancelled or expired during reset.",
                        )

            if is_batch_lease or len(target_slots) > 1:
                results = await asyncio.gather(
                    *(
                        self._call_slot_reset(
                            s,
                            seed=(seed + idx if isinstance(seed, int) else seed),
                            options=options,
                            env_ids=env_ids,
                            is_start=is_start,
                            extra_kwargs=extra_kwargs,
                        )
                        for idx, s in enumerate(target_slots)
                    )
                )
                obs = [r[0] for r in results]
                info = [r[1] for r in results]
                endpoints: dict[str, str] = {}
            else:
                obs, info = await self._call_slot_reset(
                    target_slots[0],
                    seed=seed,
                    options=options,
                    env_ids=env_ids,
                    is_start=is_start,
                    extra_kwargs=extra_kwargs,
                )
                endpoints = (
                    dict(target_slots[0].sandbox.endpoints)
                    if target_slots[0].sandbox is not None
                    else {}
                )
        except BaseException:
            if created_lease and newly_claimed:
                rb_work: list[
                    tuple[_SlotState, Any | None, Any | None, Sandbox | None, bool]
                ] = []
                async with self._lease_lock:
                    cur = self._leases.get(lease_id)
                    if cur is not None and cur.generation == lease_gen:
                        _, rb_work = self._detach_lease_locked(lease_id)
                if rb_work:
                    await self._finalize_detached_slots(rb_work)
            raise

        # Re-verify lease ownership in case cancel_group() or TTL reaping revoked
        # this lease while slot initialization or reset was awaiting I/O.
        async with self._lease_lock:
            current = self._leases.get(lease_id)
            if (
                current is None
                or current.generation != lease_gen
                or any(s.owner_lease_id != lease_id for s in target_slots)
            ):
                raise RPCError(
                    409,
                    f"Lease {lease_id!r} was cancelled or expired during reset.",
                )
            current.last_heartbeat = time.monotonic()

        reply: dict[str, Any] = {
            "obs": obs,
            "info": info,
            "lease_id": lease_id,
            "slot_id": target_slots[0].slot_id,
            "slot_ids": [s.slot_id for s in target_slots],
            "endpoints": endpoints,
            "methods": sorted(self._allowed_methods),
            "meta": dict(self._meta),
        }
        if is_openenv:
            reply["observation"] = obs
        return reply

    async def _handle_step(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {"action": payload}
        is_openenv = "lease_id" not in body
        lease_id = str(body.get("lease_id") or self._OPENENV_DEFAULT_LEASE)
        slot_id = body.get("slot_id")
        if slot_id is not None:
            slot_id = int(slot_id)
        action = body["action"] if "action" in body else body

        assert self._lease_lock is not None
        async with self._lease_lock:
            rec, slots = self._resolve_owned_lease_locked(lease_id, slot_id)
            is_batch = rec.is_batch or len(slots) > 1

        if not is_batch:
            result = await self._call_slot_step(slots[0], action)
        else:
            if (
                not isinstance(action, Sequence)
                or isinstance(action, (str, bytes, bytearray))
                or len(action) != len(slots)
            ):
                raise RPCError(
                    400,
                    f"Expected sequence of {len(slots)} actions for batched lease, "
                    f"got {type(action).__name__}.",
                )
            per_slot = await asyncio.gather(
                *(self._call_slot_step(s, act) for s, act in zip(slots, action))
            )
            if all(isinstance(r, tuple) and len(r) == 5 for r in per_slot):
                result = (
                    [r[0] for r in per_slot],
                    [r[1] for r in per_slot],
                    [r[2] for r in per_slot],
                    [r[3] for r in per_slot],
                    [r[4] for r in per_slot],
                )
            else:
                result = list(per_slot)

        if is_openenv and isinstance(result, tuple) and len(result) == 5:
            return {
                "observation": result[0],
                "reward": result[1],
                "done": result[2],
                "terminated": result[2],
                "truncated": result[3],
                "info": result[4],
                "result": result,
            }
        return {"result": result}

    async def _handle_chunk_step(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or self._OPENENV_DEFAULT_LEASE)
        slot_id = body.get("slot_id")
        if slot_id is not None:
            slot_id = int(slot_id)
        actions = body.get("actions")

        assert self._lease_lock is not None
        async with self._lease_lock:
            slots = self._resolve_owned_slots_locked(lease_id, slot_id)
        slot = slots[0]
        if slot.env is None:
            raise RPCError(
                400,
                f"Environment {self.name!r} does not implement chunk_step().",
            )
        chunk_fn = _EnvInspector.resolve_method(slot.env, "chunk_step")
        if not callable(chunk_fn):
            raise RPCError(
                400,
                f"Environment {type(slot.env).__name__} does not implement chunk_step().",
            )
        if inspect.iscoroutinefunction(chunk_fn):
            result = await _await_or_interrupt(chunk_fn(actions))
        else:
            result = await slot.run_sync(chunk_fn, actions)
        slot.step_count += 1
        return {"result": result}

    async def _handle_exec(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        slot_id = body.get("slot_id")
        if slot_id is not None:
            slot_id = int(slot_id)
        command = body.get("command")
        if command is None:
            raise RPCError(400, "Missing 'command' in /exec request.")
        timeout_s = float(body.get("timeout_s", 30.0))
        cwd = body.get("cwd")
        env_vars = body.get("env")

        assert self._lease_lock is not None
        async with self._lease_lock:
            slots = self._resolve_owned_slots_locked(lease_id, slot_id)
        slot = slots[0]
        if slot.sandbox is None:
            raise RPCError(
                400, f"Slot {slot.slot_id} has no attached sandbox for exec()."
            )
        res = await slot.sandbox.exec(
            command,
            timeout_s=timeout_s,
            cwd=cwd,
            env=dict(env_vars) if isinstance(env_vars, Mapping) else None,
        )
        return res.to_dict()

    async def _handle_put_file(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        slot_id = body.get("slot_id")
        if slot_id is not None:
            slot_id = int(slot_id)
        rel_path = str(body.get("path") or "")
        content = body.get("content", b"")
        if isinstance(content, str):
            content = content.encode("utf-8")
        elif isinstance(content, (bytearray, memoryview)):
            content = bytes(content)

        assert self._lease_lock is not None
        async with self._lease_lock:
            slots = self._resolve_owned_slots_locked(lease_id, slot_id)
        slot = slots[0]
        if slot.sandbox is None:
            raise RPCError(
                400, f"Slot {slot.slot_id} has no attached sandbox for put_file()."
            )
        try:
            await slot.sandbox.put_file(rel_path, content)
        except ValueError as exc:
            raise RPCError(400, str(exc)) from exc
        return {"ok": True}

    async def _handle_get_file(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        slot_id = body.get("slot_id")
        if slot_id is not None:
            slot_id = int(slot_id)
        rel_path = str(body.get("path") or "")

        assert self._lease_lock is not None
        async with self._lease_lock:
            slots = self._resolve_owned_slots_locked(lease_id, slot_id)
        slot = slots[0]
        if slot.sandbox is None:
            raise RPCError(
                400, f"Slot {slot.slot_id} has no attached sandbox for get_file()."
            )
        try:
            content = await slot.sandbox.get_file(rel_path)
        except ValueError as exc:
            raise RPCError(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise RPCError(404, str(exc)) from exc
        return {"content": content}

    async def _handle_evaluate(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        slot_id = body.get("slot_id")
        if slot_id is not None:
            slot_id = int(slot_id)
        sample = body.get("sample")

        assert self._lease_lock is not None
        async with self._lease_lock:
            slots = self._resolve_owned_slots_locked(lease_id, slot_id)
        slot = slots[0]
        eval_fn = (
            _EnvInspector.resolve_method(slot.env, "evaluate")
            if slot.env is not None
            else None
        )
        if not callable(eval_fn):
            raise RPCError(
                400,
                f"Environment {self.name!r} does not implement evaluate().",
            )
        effective_sample = sample if sample is not None else slot.last_options
        if inspect.iscoroutinefunction(eval_fn):
            raw = await _await_or_interrupt(
                eval_fn(effective_sample) if effective_sample is not None else eval_fn()
            )
        else:
            raw = await slot.run_sync(
                lambda: (
                    eval_fn(effective_sample)
                    if effective_sample is not None
                    else eval_fn()
                )
            )
        if isinstance(raw, EvalResult):
            return raw.to_dict()
        if isinstance(raw, Mapping):
            return EvalResult.from_dict(dict(raw)).to_dict()
        return EvalResult(reward=float(raw), success=float(raw) > 0.0).to_dict()

    async def _handle_fork(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        slot_id = body.get("slot_id")
        if slot_id is not None:
            slot_id = int(slot_id)
        n = int(body.get("n", 1))
        if n <= 0:
            raise RPCError(400, f"Expected fork n > 0, got {n}.")

        assert self._lease_lock is not None
        branch_specs: list[tuple[str, int, _SlotState]] = []
        async with self._lease_lock:
            parent_rec, parent_slots = self._resolve_owned_lease_locked(
                lease_id, slot_id
            )
            parent_slot = parent_slots[0]
            parent_gen = parent_rec.generation
            parent_env = parent_slot.env
            parent_sb = parent_slot.sandbox
            parent_step_count = parent_slot.step_count
            parent_options = (
                dict(parent_slot.last_options)
                if parent_slot.last_options is not None
                else None
            )
            has_state_api = False
            get_state_fn: Callable[..., Any] | None = None
            if parent_env is not None:
                get_state_fn = _EnvInspector.resolve_method(parent_env, "get_state")
                load_state_fn = _EnvInspector.resolve_method(parent_env, "load_state")
                has_state_api = callable(get_state_fn) and callable(load_state_fn)
                if parent_sb is not None and not has_state_api:
                    raise RPCError(
                        400,
                        f"Cannot fork {self.name!r}: Python Env paired with a Sandbox "
                        "must implement get_state() and load_state().",
                    )
            if parent_sb is not None and parent_sb.workdir is None:
                raise RPCError(
                    400,
                    f"Sandbox {parent_sb.sandbox_name!r} has no forkable workspace.",
                )
            free_ids = [s.slot_id for s in self._slots if s.owner_lease_id is None]
            if len(free_ids) < n:
                raise RPCError(
                    409,
                    f"Cannot fork {n} branches: only {len(free_ids)} of "
                    f"{len(self._slots)} slots are free.",
                )
            for sid in free_ids[:n]:
                b_lease_id = f"fork-{uuid.uuid4().hex[:12]}"
                self._lease_gen += 1
                b_gen = self._lease_gen
                b_slot = self._slots[sid]
                b_slot.owner_lease_id = b_lease_id
                b_slot.is_forked = True
                self._leases[b_lease_id] = _LeaseRecord(
                    lease_id=b_lease_id,
                    slot_ids=[sid],
                    generation=b_gen,
                    group_id=parent_rec.group_id,
                )
                branch_specs.append((b_lease_id, b_gen, b_slot))

        try:
            branches_out: list[dict[str, Any]] = []
            parent_state: Any = None
            if has_state_api and callable(get_state_fn):
                parent_state = await parent_slot.run_sync(get_state_fn)

            for b_lease_id, b_gen, b_slot in branch_specs:
                b_sb: Sandbox | None = None
                b_env: Any | None = None
                b_endpoints: dict[str, str] = {}
                try:
                    if parent_sb is not None:
                        b_sb = await self._create_sandbox_instance(
                            lease_id=b_lease_id,
                            task=parent_options,
                            base_workdir=parent_sb.workdir,
                        )
                        b_endpoints = dict(b_sb.endpoints)

                    if parent_env is not None:
                        if has_state_api:
                            b_env, b_sb, _, _ = await self._prepare_slot_runtime(
                                b_slot,
                                task=parent_options,
                                existing_sandbox=b_sb,
                            )
                            load_fn = _EnvInspector.resolve_method(b_env, "load_state")
                            assert callable(load_fn)
                            await b_slot.run_sync(load_fn, copy.deepcopy(parent_state))
                        else:
                            b_env = await parent_slot.run_sync(
                                copy.deepcopy, parent_env
                            )
                except BaseException:
                    await self._close_uncommitted_runtime(
                        b_slot, env_obj=b_env, sandbox=b_sb
                    )
                    raise

                # Atomically verify both branch and parent leases before committing.
                displaced_env: Any | None = None
                async with self._lease_lock:
                    cur_branch = self._leases.get(b_lease_id)
                    cur_parent = self._leases.get(lease_id)
                    still_valid = (
                        cur_branch is not None
                        and cur_branch.generation == b_gen
                        and b_slot.owner_lease_id == b_lease_id
                        and cur_parent is not None
                        and cur_parent.generation == parent_gen
                    )
                    if still_valid:
                        if b_slot.env is not None and b_slot.env is not b_env:
                            displaced_env = b_slot.env
                        b_slot.sandbox = b_sb
                        b_slot.env = b_env
                        b_slot.step_count = parent_step_count
                        b_slot.last_options = (
                            dict(parent_options) if parent_options is not None else None
                        )
                        if b_env is not None:
                            self._allowed_methods.update(
                                _EnvInspector.collect_methods(b_env)
                            )
                if displaced_env is not None:
                    await self._close_uncommitted_runtime(
                        b_slot, env_obj=displaced_env, sandbox=None
                    )
                if not still_valid:
                    await self._close_uncommitted_runtime(
                        b_slot, env_obj=b_env, sandbox=b_sb
                    )
                    raise RPCError(
                        409,
                        f"Lease {lease_id!r} or branch {b_lease_id!r} was cancelled "
                        "or expired during fork.",
                    )

                branches_out.append(
                    {
                        "lease_id": b_lease_id,
                        "slot_id": b_slot.slot_id,
                        "endpoints": b_endpoints,
                    }
                )
        except BaseException:
            rb_work: list[
                tuple[_SlotState, Any | None, Any | None, Sandbox | None, bool]
            ] = []
            async with self._lease_lock:
                for b_lid, b_gen, _ in branch_specs:
                    cur = self._leases.get(b_lid)
                    if cur is not None and cur.generation == b_gen:
                        _, work = self._detach_lease_locked(b_lid)
                        rb_work.extend(work)
            if rb_work:
                await self._finalize_detached_slots(rb_work)
            raise

        return {"branches": branches_out}

    async def _handle_rpc(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        slot_id = body.get("slot_id")
        if slot_id is not None:
            slot_id = int(slot_id)
        method_name = body.get("method")
        if not isinstance(method_name, str) or not method_name:
            raise RPCError(400, "Missing 'method' in /rpc request.")
        if method_name.startswith("_"):
            raise RPCError(
                403,
                f"Private method {method_name!r} cannot be invoked over EnvServer /rpc.",
            )
        if (
            method_name in _EnvInspector.EXCLUDED_RPC_METHODS
            or method_name not in self._allowed_methods
        ):
            raise RPCError(
                404,
                f"Method {method_name!r} is not an exported public method of {self.name!r}.",
            )
        args = tuple(body.get("args") or ())
        kwargs = dict(body.get("kwargs") or {})

        assert self._lease_lock is not None
        async with self._lease_lock:
            slots = self._resolve_owned_slots_locked(lease_id, slot_id)
        slot = slots[0]
        if slot.env is None:
            raise RPCError(400, f"Slot {slot.slot_id} has no Python env instance.")
        fn = _EnvInspector.resolve_method(slot.env, method_name)
        if not callable(fn):
            raise RPCError(
                404,
                f"Method {method_name!r} not found on slot {slot.slot_id}.",
            )
        if inspect.iscoroutinefunction(fn):
            result = await _await_or_interrupt(fn(*args, **kwargs))
        else:
            result = await slot.run_sync(fn, *args, **kwargs)
            if inspect.isawaitable(result):
                result = await _await_or_interrupt(result)
        return {"result": result}

    def _select_controlled_slots_locked(
        self, lease_id: str, slot_id: int | None
    ) -> list[_SlotState]:
        """Resolve slots for ``/stop`` or ``/close_slot`` while enforcing lease ownership."""
        if slot_id is not None:
            sid = int(slot_id)
            if sid < 0 or sid >= len(self._slots):
                raise RPCError(
                    400,
                    f"slot_id {sid} out of range [0, {len(self._slots)}).",
                )
            slot = self._slots[sid]
            if slot.owner_lease_id is not None and slot.owner_lease_id != lease_id:
                raise RPCError(
                    409,
                    f"Slot {sid} is owned by another active lease.",
                )
            return [slot]
        rec = self._leases.get(lease_id)
        if rec is None:
            return []
        return [self._slots[sid] for sid in rec.slot_ids]

    async def _handle_stop(self, payload: Any) -> dict[str, Any]:
        """Invoke cooperative ``request_stop()`` out-of-band outside the slot executor."""
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        slot_id = body.get("slot_id")
        assert self._lease_lock is not None
        async with self._lease_lock:
            target_slots = self._select_controlled_slots_locked(lease_id, slot_id)

        stopped = 0
        for slot in target_slots:
            if slot.env is None:
                continue
            stop_fn = _EnvInspector.resolve_method(slot.env, "request_stop")
            if callable(stop_fn):
                if inspect.iscoroutinefunction(stop_fn):
                    await stop_fn()
                else:
                    # Run outside slot.executor so blocked reset()/chunk_step() unblocks.
                    await asyncio.to_thread(stop_fn)
                stopped += 1
        return {"stopped": stopped}

    async def _handle_close_slot(self, payload: Any) -> dict[str, Any]:
        """Close the caller's slot env/sandbox atomically, propagating any ``close()`` error."""
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        slot_id = body.get("slot_id")

        assert self._lease_lock is not None
        async with self._lease_lock:
            target_slots = self._select_controlled_slots_locked(lease_id, slot_id)
            rec = self._leases.get(lease_id)
            if rec is not None:
                closed_ids = {s.slot_id for s in target_slots}
                remaining = [sid for sid in rec.slot_ids if sid not in closed_ids]
                if remaining:
                    rec.slot_ids = remaining
                else:
                    self._leases.pop(lease_id, None)
            detached: list[tuple[_SlotState, Any, Sandbox | None]] = []
            for slot in target_slots:
                detached.append((slot, slot.env, slot.sandbox))
                slot.env = None
                slot.sandbox = None
                slot.owner_lease_id = None
                slot.step_count = 0
                slot.last_options = None
                slot.is_forked = False

        first_error: BaseException | None = None
        for slot, env_obj, sb in detached:
            if env_obj is not None:
                close_fn = _EnvInspector.resolve_method(env_obj, "close")
                if callable(close_fn):
                    try:
                        if inspect.iscoroutinefunction(close_fn):
                            await close_fn()
                        else:
                            await slot.run_sync(close_fn)
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
            if sb is not None:
                try:
                    await sb.close()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc

        if first_error is not None:
            raise RPCError(500, f"Slot close failed: {first_error}") from first_error
        return {"closed": len(detached)}

    async def _handle_release(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        assert self._lease_lock is not None
        async with self._lease_lock:
            released, work = self._detach_lease_locked(lease_id)
        if work:
            await self._finalize_detached_slots(work)
        return {"released": released}

    async def _handle_heartbeat(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        assert self._lease_lock is not None
        async with self._lease_lock:
            rec = self._leases.get(lease_id)
            if rec is None:
                return {"ok": False}
            rec.last_heartbeat = time.monotonic()
        return {"ok": True}

    async def _handle_phase(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        try:
            phase = EnvPhase(str(body.get("phase") or ""))
        except ValueError as exc:
            raise RPCError(
                400,
                f"Unsupported phase {body.get('phase')!r}; expected one of "
                f"{[p.value for p in EnvPhase]}.",
            ) from exc
        slot_id = body.get("slot_id")
        if slot_id is not None:
            sid = int(slot_id)
            if sid < 0 or sid >= len(self._slots):
                raise RPCError(
                    400,
                    f"slot_id {sid} out of range [0, {len(self._slots)}).",
                )
            target_slots = [self._slots[sid]]
        else:
            target_slots = list(self._slots)
            self._phase = phase
        offloading = phase in (EnvPhase.ACTOR_UPDATE, EnvPhase.IDLE)
        for slot in target_slots:
            if slot.env is not None:
                hook = _EnvInspector.resolve_method(
                    slot.env, "offload" if offloading else "onload"
                )
                if callable(hook):
                    await slot.run_sync(hook)
            if slot.sandbox is not None and self._sandbox_caps.supports_pause:
                if offloading:
                    await slot.sandbox.pause()
                else:
                    await slot.sandbox.resume()
        return {"phase": phase.value}

    async def _handle_prefetch(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        tasks = body.get("tasks") or []
        count = int(body.get("count", len(tasks) or self._warm_size))
        target = max(self._warm_size, count)
        created = await self._fill_warm_pool(target)
        return {"warm_count": len(self._warm_sandboxes), "created": created}

    async def _handle_cancel_group(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        group_id = str(body.get("group_id") or "")
        assert self._lease_lock is not None
        cancelled = 0
        cancel_work: list[
            tuple[_SlotState, Any | None, Any | None, Sandbox | None, bool]
        ] = []
        async with self._lease_lock:
            matching = [
                lid for lid, rec in self._leases.items() if rec.group_id == group_id
            ]
            for lid in matching:
                rel, work = self._detach_lease_locked(lid)
                cancelled += rel
                cancel_work.extend(work)
        if cancel_work:
            await self._finalize_detached_slots(cancel_work)
        return {"cancelled": cancelled}

    def _register_routes(self, http: HTTPServer) -> None:
        http.get("/health", self._handle_health)
        http.get("/state", self._handle_state)
        http.post("/reset", self._handle_reset)
        http.post("/step", self._handle_step)
        http.post("/chunk_step", self._handle_chunk_step)
        http.post("/exec", self._handle_exec)
        http.post("/put_file", self._handle_put_file)
        http.post("/get_file", self._handle_get_file)
        http.post("/evaluate", self._handle_evaluate)
        http.post("/fork", self._handle_fork)
        http.post("/rpc", self._handle_rpc)
        http.post("/stop", self._handle_stop)
        http.post("/close_slot", self._handle_close_slot)
        http.post("/release", self._handle_release)
        http.post("/heartbeat", self._handle_heartbeat)
        http.post("/phase", self._handle_phase)
        http.post("/prefetch", self._handle_prefetch)
        http.post("/cancel_group", self._handle_cancel_group)

    def _serialize_manifest_for_remote(self, *, context: str) -> dict[str, Any]:
        """Serialize ``self._manifest`` with any callable loader converted to ``module:qualname``."""
        loader_ref = self._manifest.loader
        if callable(loader_ref) and not isinstance(loader_ref, str):
            mod = getattr(loader_ref, "__module__", None)
            qual = getattr(loader_ref, "__qualname__", None)
            if mod and qual and "<locals>" not in qual:
                return replace(self._manifest, loader=f"{mod}:{qual}").to_dict()
            raise ValueError(
                f"{context} requires a top-level importable Env class/factory "
                "or registered EnvManifest (local closures cannot be imported across processes)."
            )
        return self._manifest.to_dict()

    def _drain_child_output(self, stream: Any) -> None:
        """Continuously drain child stdout/stderr so pipe buffers never deadlock."""
        try:
            for raw_line in iter(stream.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    self._child_log_tail.append(line)
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                stream.close()

    def write_launch_spec(
        self,
        spec_path: Path,
        *,
        ready_path: Path | None = None,
        announce_banner: bool = False,
        unlink_spec: bool = False,
    ) -> None:
        """Write a JSON launch specification for ``python -m rlinf.envs.server``."""
        spec_data = {
            "manifest": self._serialize_manifest_for_remote(
                context="Isolated venv EnvServer"
            ),
            "num_envs": self._num_envs,
            "num_slots": self._num_slots,
            "host": self._host,
            "port": self._port,
            "sandbox": self._sandbox_blueprint.to_config(),
            "dir": str(self._env_dir),
            "warm_size": self._warm_size,
            "env_cfg": _EnvInspector.to_plain_data(self._env_cfg),
            "compression": self._compression,
            "device": str(self._device) if self._device is not None else None,
            "lease_ttl_s": self._lease_ttl_s,
            "seed_offset": self._seed_offset,
            "total_num_processes": self._total_num_processes,
            "worker_info": _EnvInspector.serialize_worker_info(self._worker_info),
            "wrapper_cfg": _EnvInspector.to_plain_data(self._wrapper_cfg),
            "ready_file": str(ready_path) if ready_path is not None else None,
            "announce_banner": announce_banner,
            "unlink_spec": unlink_spec,
        }
        spec_path.write_text(json.dumps(spec_data), encoding="utf-8")

    def build_subprocess_env(
        self, target_python: str | Path | None = None
    ) -> dict[str, str]:
        """Build the environment dict for launching this server in an isolated interpreter."""
        py_path = target_python if target_python is not None else self.target_python
        if py_path is not None:
            venv_root = VenvResolver.python_env_identity(py_path)
            if (venv_root / "pyvenv.cfg").is_file():
                child_env = VenvResolver.load_activate_env(venv_root, os.environ)
            else:
                child_env = dict(os.environ)
        else:
            child_env = dict(os.environ)
        repo_root = str(Path(__file__).resolve().parents[2])
        existing_pp = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = (
            f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
        )
        if self._manifest.env_vars:
            child_env.update(self._manifest.env_vars)
        if self._sandbox_blueprint.env_vars:
            child_env.update(self._sandbox_blueprint.env_vars)
        return child_env

    async def _start_isolated_venv_subprocess(self, target_python: str) -> str:
        """Spawn ``<target_python> -m rlinf.envs.server`` and return its bound URL."""
        spec_dir = Path(tempfile.mkdtemp(prefix="rlinf-envsrv-"))
        os.chmod(spec_dir, 0o700)
        spec_path = spec_dir / "spec.json"
        ready_path = spec_dir / "ready.json"
        self.write_launch_spec(spec_path, ready_path=ready_path)
        child_env = self.build_subprocess_env(target_python)

        self._child_log_tail.clear()
        proc = subprocess.Popen(
            [target_python, "-m", "rlinf.envs.server", "--spec-file", str(spec_path)],
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self._child_proc = proc
        drain_thread = threading.Thread(
            target=self._drain_child_output,
            args=(proc.stdout,),
            name=f"rlinf-envsrv-log-{proc.pid}",
            daemon=True,
        )
        drain_thread.start()

        deadline = time.monotonic() + 60.0
        try:
            while time.monotonic() < deadline:
                if ready_path.is_file():
                    raw = ready_path.read_text(encoding="utf-8").strip()
                    if raw:
                        info = json.loads(raw)
                        if "error" in info:
                            raise RuntimeError(
                                f"Isolated EnvServer failed to start: {info['error']}"
                            )
                        if isinstance(info.get("slots"), list):
                            self._external_slots = [dict(s) for s in info["slots"]]
                        if isinstance(info.get("methods"), list):
                            self._allowed_methods.update(
                                str(m) for m in info["methods"]
                            )
                        if isinstance(info.get("meta"), Mapping):
                            self._meta.update(dict(info["meta"]))
                        return str(info["url"])
                if proc.poll() is not None:
                    drain_thread.join(timeout=2.0)
                    tail = "\n".join(self._child_log_tail).strip()
                    raise RuntimeError(
                        f"Isolated EnvServer ({target_python}) exited with code "
                        f"{proc.returncode}: {tail}"
                    )
                await asyncio.sleep(0.05)
            raise TimeoutError(
                f"Timed out waiting for isolated EnvServer ({target_python}) to bind."
            )
        except BaseException:
            self._terminate_child_sync()
            raise
        finally:
            with contextlib.suppress(OSError):
                spec_path.unlink(missing_ok=True)
                ready_path.unlink(missing_ok=True)
                spec_dir.rmdir()

    def _terminate_child_sync(self) -> None:
        proc = self._child_proc
        self._child_proc = None
        if proc is None:
            return
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(Exception):
                    pipe.close()

    async def _start_cluster_shards(self) -> None:
        """Launch one ``EnvServerShardWorker`` per Ray placement slot with head discovery."""
        from rlinf.scheduler import NodePlacementStrategy

        from ._cluster import EnvServerShardWorker

        shard_spec = {
            "manifest": self._serialize_manifest_for_remote(
                context="Cluster EnvServer"
            ),
            "num_envs": self._num_envs,
            "num_slots": self._num_slots,
            "sandbox": self._sandbox_blueprint.to_config(),
            "dir": str(self._env_dir),
            "warm_size": self._warm_size,
            "env_cfg": _EnvInspector.to_plain_data(self._env_cfg),
            "compression": self._compression,
            "device": str(self._device) if self._device is not None else None,
            "lease_ttl_s": self._lease_ttl_s,
            "seed_offset": self._seed_offset,
            "wrapper_cfg": _EnvInspector.to_plain_data(self._wrapper_cfg),
        }
        placement = self._placement or NodePlacementStrategy(
            list(range(self._cluster.num_nodes))
        )
        group_name = f"env_server_{self.name}_{uuid.uuid4().hex[:8]}"
        workers = EnvServerShardWorker.create_group(shard_spec).launch(
            cluster=self._cluster,
            name=group_name,
            placement_strategy=placement,
        )
        self._cluster_workers = workers
        try:
            shard_infos = await asyncio.to_thread(lambda: workers.start_shard().wait())
        except BaseException:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(lambda: workers.stop_shard().wait())
            with contextlib.suppress(Exception):
                await asyncio.to_thread(workers.shutdown)
            self._cluster_workers = None
            raise

        shard_infos.sort(key=lambda item: int(item["rank"]))
        all_slots: list[dict[str, Any]] = []
        shard_urls: list[str] = []
        methods_union: set[str] = set()
        for info in shard_infos:
            all_slots.extend(info["slots"])
            if info["url"] not in shard_urls:
                shard_urls.append(str(info["url"]).rstrip("/"))
            methods_union.update(info["methods"])
            if info.get("meta"):
                self._meta = dict(info["meta"])
        self._cluster_slots = all_slots
        self._allowed_methods = methods_union
        self._capacity = len(all_slots)

        head_http = HTTPServer(
            host=self._host,
            port=self._port,
            compression=self._compression,
            device=None,
        )

        async def _head_health() -> dict[str, Any]:
            import aiohttp

            active_total = 0
            warm_total = 0
            timeout = aiohttp.ClientTimeout(total=2.0)
            async with aiohttp.ClientSession(timeout=timeout) as session:

                async def _query(url: str) -> tuple[int, int]:
                    try:
                        async with session.get(f"{url}/health") as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                return (
                                    int(data.get("active_slots", 0)),
                                    int(data.get("warm_count", 0)),
                                )
                    except Exception:
                        pass
                    return 0, 0

                counts = await asyncio.gather(*(_query(u) for u in shard_urls))
                for active_n, warm_n in counts:
                    active_total += active_n
                    warm_total += warm_n
            return {
                "status": "ok",
                "env_name": self._manifest.name,
                "mode": self._manifest.mode,
                "num_envs": self._num_envs,
                "num_slots": len(all_slots),
                "capacity": len(all_slots),
                "active_slots": active_total,
                "warm_count": warm_total,
                "slots": list(all_slots),
                "methods": sorted(self._allowed_methods),
                "meta": dict(self._meta),
                "phase": self._phase.value,
            }

        head_http.get("/health", _head_health)
        await head_http.start()
        self._http_server = head_http

    async def start(self) -> EnvServer:
        """Start serving environments and bind the HTTP/Connection endpoint."""
        if self._started:
            return self
        if self._closed:
            raise RuntimeError("Cannot restart a closed EnvServer.")

        self._lease_lock = asyncio.Lock()

        if self._cluster is not None:
            await self._start_cluster_shards()
            self._started = True
            return self

        target_py = self.target_python
        if target_py is not None:
            self._external_url = await self._start_isolated_venv_subprocess(target_py)
            self._started = True
            return self

        self._slots = [
            _SlotState(
                slot_id=idx,
                seed_offset=self._seed_offset + idx,
                total_num_processes=self._total_num_processes,
                device=self._device,
            )
            for idx in range(self._capacity)
        ]

        try:
            if self._is_vector_mode:
                for slot in self._slots:
                    await self._ensure_slot_env(slot)
            else:
                factory = self._resolve_factory()
                if factory is not None and isinstance(factory, type):
                    self._allowed_methods.update(
                        _EnvInspector.collect_class_methods(factory)
                    )
                if self._warm_size > 0:
                    await self._fill_warm_pool(self._warm_size)

            http = HTTPServer(
                host=self._host,
                port=self._port,
                compression=self._compression,
                device=self._device,
            )
            self._register_routes(http)
            await http.start()
            self._http_server = http
            self._reaper_task = asyncio.create_task(self._reap_expired_leases_loop())
            self._started = True
            return self
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Idempotently shut down HTTP server, workers, sandboxes, and env slots."""
        if self._closed:
            return
        self._closed = True

        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reaper_task
            self._reaper_task = None

        if self._http_server is not None:
            srv = self._http_server
            self._http_server = None
            with contextlib.suppress(Exception):
                await srv.close()

        if self._child_proc is not None:
            await asyncio.to_thread(self._terminate_child_sync)

        if self._cluster_workers is not None:
            workers = self._cluster_workers
            self._cluster_workers = None
            with contextlib.suppress(Exception):
                await asyncio.to_thread(lambda: workers.stop_shard().wait())
            with contextlib.suppress(Exception):
                await asyncio.to_thread(workers.shutdown)

        for slot in self._slots:
            if slot.env is not None:
                if _EnvInspector.is_physical(slot.env):
                    hold_fn = _EnvInspector.resolve_method(slot.env, "hold")
                    if callable(hold_fn):
                        with contextlib.suppress(Exception):
                            await slot.run_sync(hold_fn)
                close_fn = _EnvInspector.resolve_method(slot.env, "close")
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        await slot.run_sync(close_fn)
                slot.env = None
            if slot.sandbox is not None:
                with contextlib.suppress(Exception):
                    await slot.sandbox.close()
                slot.sandbox = None
            slot.owner_lease_id = None
            slot.shutdown_executor()
        self._slots.clear()
        self._leases.clear()

        for sb in self._warm_sandboxes:
            with contextlib.suppress(Exception):
                await sb.close()
        self._warm_sandboxes.clear()

    async def __aenter__(self) -> EnvServer:
        return await self.start()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()


def _run_subprocess_server(spec_path: Path) -> int:
    """Entry point invoked inside an isolated ``.venv`` by :meth:`EnvServer.start` or CLI."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("unlink_spec"):
        with contextlib.suppress(OSError):
            spec_path.unlink(missing_ok=True)
            spec_path.parent.rmdir()
    ready_file = spec.get("ready_file")
    ready_path = Path(ready_file) if ready_file else None

    async def _main() -> int:
        manifest = EnvManifest.from_dict(spec["manifest"])
        sandbox_cfg = spec.get("sandbox")
        sandbox = (
            SandboxRegistry.from_config(sandbox_cfg)
            if isinstance(sandbox_cfg, Mapping)
            else VenvSandbox()
        )
        # Inside the isolated child venv, sys.executable IS the target python.
        if isinstance(sandbox, VenvSandbox):
            sandbox = VenvSandbox(
                python=sys.executable,
                env_vars=sandbox.env_vars,
                warm_size=sandbox.warm_size,
            )
        raw_env_cfg = spec.get("env_cfg")
        env_cfg = (
            _EnvInspector.to_cfg_obj(raw_env_cfg) if raw_env_cfg is not None else None
        )
        raw_wi = spec.get("worker_info")
        worker_info = (
            argparse.Namespace(**raw_wi) if isinstance(raw_wi, Mapping) else None
        )
        server = EnvServer.from_manifest(
            manifest,
            num_envs=int(spec["num_envs"]),
            num_slots=int(spec["num_slots"]),
            host=str(spec["host"]),
            port=int(spec["port"]),
            sandbox=sandbox,
            dir=spec["dir"],
            warm_size=int(spec["warm_size"]),
            env_cfg=env_cfg,
            compression=spec["compression"],
            device=spec.get("device"),
            lease_ttl_s=float(spec["lease_ttl_s"]),
            shard=ShardConfig(
                seed_offset=int(spec["seed_offset"]),
                total_num_processes=int(spec["total_num_processes"]),
                worker_info=worker_info,
                wrapper_cfg=spec.get("wrapper_cfg"),
            ),
        )
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop_event.set)
        try:
            await server.start()
        except BaseException as exc:
            if ready_path is not None:
                _atomic_write_json(ready_path, {"error": repr(exc)})
            raise
        if ready_path is not None:
            _atomic_write_json(
                ready_path,
                {
                    "url": server.url,
                    "pid": os.getpid(),
                    "slots": server.slot_descriptors(),
                    "methods": sorted(server.allowed_methods),
                    "meta": dict(server.meta),
                },
            )
        if spec.get("announce_banner"):
            sys.stdout.write(
                f"Serving env={server.name} (num_envs={server.num_envs}, "
                f"num_slots={server.num_slots}, warm={server.warm_count}) "
                f"at {server.url}\n"
            )
            sys.stdout.flush()
        try:
            await stop_event.wait()
        finally:
            await server.close()
        return 0

    return asyncio.run(_main())


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RLinf EnvServer process entry point.")
    parser.add_argument(
        "--spec-file",
        required=True,
        help="Path to the JSON launch specification.",
    )
    args = parser.parse_args(argv)
    return _run_subprocess_server(Path(args.spec_file))


if __name__ == "__main__":
    raise SystemExit(_cli_main())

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
- Hosts one or more environment instances in one process (e.g.
  ``num_envs=[32, 32]`` for two 32-env pipeline stages sharing one CUDA context,
  or ``num_envs=4`` for four single-instance session envs), spawns isolated
  ``--dir`` venvs directly with zero parent proxying, or fans out across a Ray
  :class:`Cluster` with single-URL head discovery.
- Delegates hosted-env ownership and expiry to :class:`EnvPool` and runtime
  instantiation, warm-pool management, teardown, and forking to
  :class:`EnvRuntimeManager`.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import math
import os
import signal
import sys
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar, overload

from rlinf.cli.launcher import VenvResolver
from rlinf.scheduler.connection.http import (
    HTTPResponse,
    HTTPServer,
    RPCError,
    TransportMode,
)
from rlinf.scheduler.transport.codec import CompressionCodec

from ..agent_env import ToolArgumentError, ToolResult, ToolSpec
from ..env import Env, EvalResult, ShardConfig
from ..manifest import EnvManifest
from ..mcp import MCPDispatcher
from ..process import OffloadMode
from ..registry import EnvRegistry
from ..sandbox import (
    ProcessSandbox,
    Sandbox,
    SandboxCapabilities,
    SandboxMode,
    SandboxRegistry,
)
from ..vector_env import VectorEnv
from ..wrappers.spec import (
    WrapperLike,
    WrapperSpec,
    build_wrappers_from_cfg,
    normalize_wrappers,
)
from .inspector import _EnvInspector, _YamlConfigLoader
from .pool import (
    EnvPool,
    _EnvOpSnapshot,
    _EnvState,
    _EnvTeardown,
    _HostedEnv,
)
from .process import IsolatedVenvProcess
from .runtime import EnvRuntimeManager
from .topology import _ShardHeadAggregator, merge_env_meta

if TYPE_CHECKING:
    import torch
    from omegaconf import DictConfig

    from rlinf.scheduler.cluster import Cluster
    from rlinf.scheduler.placement import PlacementStrategy

    from .client import EnvClient

EnvT = TypeVar("EnvT")

__all__ = ["EnvServer", "_EnvState"]


class EnvServer(Generic[EnvT]):
    """Unified environment server hosting embodied simulators, Python envs, and sandboxes."""

    @overload
    def __init__(
        self,
        env_cls_or_factory: type[EnvT],
        *,
        batched: bool | None = None,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        warm_background: bool = False,
        warm_concurrency: int | None = None,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        idle_timeout_s: float | None = None,
        name: str | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        env_cls_or_factory: Callable[..., EnvT],
        *,
        batched: bool | None = None,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        warm_background: bool = False,
        warm_concurrency: int | None = None,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        idle_timeout_s: float | None = None,
        name: str | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> None: ...

    def __init__(
        self,
        env_cls_or_factory: type[EnvT] | Callable[..., EnvT],
        *,
        batched: bool | None = None,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        warm_background: bool = False,
        warm_concurrency: int | None = None,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        idle_timeout_s: float | None = None,
        name: str | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> None:
        """Create an :class:`EnvServer` hosting a Python environment class or factory.

        Pass ``batched=True`` for a legacy batched simulator that does not subclass
        :class:`VectorEnv` (when omitted, ``batched`` is inferred via
        ``issubclass(..., VectorEnv)``). Pass an integer ``num_envs`` for a single
        batched instance or ``num_envs`` independent single-instance ``Env``
        handles, or a sequence of positive integers (e.g. ``num_envs=[32, 32]``)
        to host multiple batched instances in one server process.

        To serve a registered or installed environment by name or YAML config,
        use :meth:`from_name`, :meth:`from_yaml`, :meth:`from_cfg`, or :meth:`from_manifest`.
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
        target_cls = _EnvInspector.unwrap_factory(env_cls_or_factory)
        if batched is None:
            is_batched = isinstance(target_cls, type) and issubclass(
                target_cls, VectorEnv
            )
        elif isinstance(batched, bool):
            is_batched = batched
        else:
            raise TypeError(
                f"Expected bool or None for batched, got "
                f"{type(batched).__name__} ({batched!r})."
            )
        is_physical = bool(
            isinstance(target_cls, type) and getattr(target_cls, "physical", False)
        )
        resolved_max_clients: int | None = (
            target_cls.max_clients
            if isinstance(target_cls, type) and issubclass(target_cls, Env)
            else 1
        )
        manifest = EnvManifest(
            name=name
            or _EnvInspector.sanitize_env_name(getattr(target_cls, "__name__", None)),
            batched=is_batched,
            physical=is_physical,
            max_clients=resolved_max_clients,
            sandbox=None,
            loader=env_cls_or_factory,
        )
        self._init_from_manifest(
            manifest,
            env_factory=env_cls_or_factory,
            num_envs=num_envs,
            host=host,
            port=port,
            python=python,
            sandbox=sandbox,
            dir=dir,
            warm_size=warm_size,
            warm_background=warm_background,
            warm_concurrency=warm_concurrency,
            env_cfg=env_cfg,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            idle_timeout_s=idle_timeout_s,
            shard=shard,
            wrappers=wrappers,
            sync_manifest_sandbox=True,
        )

    def _on_env_committed(self, entry: _HostedEnv, entry_meta: dict[str, Any]) -> None:
        """Update server-advertised sizes and static metadata after a local env commits."""
        entry.num_envs = int(entry_meta["num_envs"])
        self._env_sizes = tuple(e.num_envs for e in self._pool.envs)
        self._num_envs = sum(self._env_sizes)
        if len(self._env_devices) > 1:
            device_meta: dict[str, Any] = {
                "device": None,
                "devices": [
                    str(d) if d is not None else None for d in self._env_devices
                ],
            }
        else:
            fallback_device = (
                str(self._device)
                if self._device is not None and HTTPServer.has_torch()
                else None
            )
            # An isolated child only sees its assigned GPU as logical cuda:0,
            # so keep the server's configured device over entry_meta["device"].
            sole_sb = (
                next(iter(entry.sandboxes.values()))
                if len(entry.sandboxes) == 1
                else None
            )
            is_isolated_proc = (
                isinstance(sole_sb, ProcessSandbox) and sole_sb.isolate_device
            )
            device_meta = {
                "device": (
                    fallback_device
                    if (is_isolated_proc and fallback_device is not None)
                    else (entry_meta["device"] or fallback_device)
                ),
            }
        self._meta = {
            **entry_meta,
            "num_envs": self._num_envs,
            "max_clients": self._pool.max_clients,
            **device_meta,
        }

    def _init_from_manifest(
        self,
        manifest: EnvManifest,
        *,
        env_factory: Callable[..., Any] | None,
        num_envs: int | Sequence[int],
        host: str,
        port: int,
        python: str | Path | None,
        sandbox: Sandbox | Mapping[str, Sandbox] | None,
        dir: str | Path,
        warm_size: int,
        warm_background: bool = False,
        warm_concurrency: int | None = None,
        env_cfg: Any,
        cluster: Cluster | None,
        placement: PlacementStrategy | None,
        compression: CompressionCodec,
        device: str | int | torch.device | Sequence[str | int | torch.device] | None,
        idle_timeout_s: float | None,
        shard: ShardConfig | None,
        wrappers: Sequence[WrapperLike] | None = None,
        federated_endpoints: Sequence[str] = (),
        sync_manifest_sandbox: bool = False,
    ) -> None:
        env_sizes = self.normalize_env_sizes(manifest.batched, num_envs)
        if warm_size < 0:
            raise ValueError(f"Expected warm_size >= 0, got {warm_size}.")
        if not isinstance(warm_background, bool):
            raise ValueError(
                f"Expected bool for warm_background, got {warm_background!r}."
            )
        if warm_concurrency is not None and (
            isinstance(warm_concurrency, bool)
            or not isinstance(warm_concurrency, int)
            or warm_concurrency <= 0
        ):
            raise ValueError(
                f"Expected positive int or None for warm_concurrency, got {warm_concurrency!r}."
            )
        validated_idle_timeout = self._validate_idle_timeout_s(idle_timeout_s)
        resolved_python: str | None = None
        if python is not None:
            if not isinstance(python, (str, Path)) or not str(python).strip():
                raise ValueError(
                    f"Expected non-empty path string for python, got {python!r}."
                )
            resolved_python = str(python).strip()

        env_devices = _EnvInspector.normalize_device_list(device)
        shard_cfg = shard if shard is not None else ShardConfig()
        self._manifest = manifest
        self._env_dir = Path(dir).expanduser().resolve()
        self._host = host
        self._port = int(port)
        self._python: str | None = resolved_python
        self._env_sizes: tuple[int, ...] = env_sizes
        self._num_envs: int = sum(env_sizes)
        self._env_cfg = env_cfg
        self._cluster = cluster
        self._placement = placement
        self._compression: CompressionCodec = compression
        self._env_devices: list[Any] = env_devices
        self._device: Any = env_devices[0]
        self._idle_timeout_s: float | None = validated_idle_timeout
        self._seed_offset = shard_cfg.seed_offset
        self._total_num_processes = shard_cfg.total_num_processes
        self._worker_info = shard_cfg.worker_info
        self._rank: int = shard_cfg.rank
        self._wrappers: tuple[WrapperSpec, ...] = normalize_wrappers(wrappers)
        self._federated_endpoints: tuple[str, ...] = tuple(federated_endpoints)

        self._explicit_sandbox_override: bool = sandbox is not None
        if self._cluster is not None or self._federated_endpoints:
            sandbox_blueprints = SandboxRegistry.resolve_blueprints(
                manifest, override=sandbox
            )
            sandbox_caps_map: dict[str, SandboxCapabilities] = {}
        else:
            sandbox_blueprints, sandbox_caps_map = SandboxRegistry.resolve_with_caps(
                manifest, override=sandbox
            )
        self._sandbox_blueprints: dict[str, Sandbox] = sandbox_blueprints
        if sync_manifest_sandbox and sandbox_blueprints:
            manifest = replace(
                manifest,
                sandbox=(
                    sandbox_blueprints["default"].sandbox_name
                    if list(sandbox_blueprints) == ["default"]
                    else {
                        role: bp.sandbox_name for role, bp in sandbox_blueprints.items()
                    }
                ),
            )
            self._manifest = manifest
        if len(self._env_devices) > 1:
            if self._cluster is not None:
                raise ValueError(
                    f"Multiple devices ({self._env_devices!r}) cannot be combined with "
                    "cluster placement; assign per-shard GPUs via placement instead."
                )
            sole_bp = (
                next(iter(sandbox_blueprints.values()))
                if len(sandbox_blueprints) == 1
                else None
            )
            if not isinstance(sole_bp, ProcessSandbox):
                raise ValueError(
                    f"Multiple devices ({self._env_devices!r}) require "
                    "ProcessSandbox (sandbox=ProcessSandbox())."
                )
        blueprint_warm = max(
            (int(bp.warm_size) for bp in sandbox_blueprints.values() if bp.warm_size),
            default=0,
        )
        self._warm_size = int(
            blueprint_warm if (warm_size == 0 and blueprint_warm) else warm_size
        )
        self._warm_background: bool = warm_background
        self._warm_concurrency: int | None = warm_concurrency

        if (
            not self._federated_endpoints
            and env_factory is None
            and manifest.loader is None
        ):
            raise ValueError(
                f"Environment {manifest.name!r} must declare an Env or VectorEnv "
                "loader/factory."
            )

        self._capacity = len(env_sizes)
        self._allowed_methods: set[str] = set()
        self._meta: dict[str, Any] = {
            "num_envs": self._num_envs,
            "device": (
                None
                if len(self._env_devices) > 1
                else (str(self._device) if self._device is not None else None)
            ),
            **(
                {
                    "devices": [
                        str(d) if d is not None else None for d in self._env_devices
                    ]
                }
                if len(self._env_devices) > 1
                else {}
            ),
            "supports_cooperative_stop": False,
            "max_clients": manifest.max_clients,
            "spec": {},
        }

        self._pool = EnvPool(
            name=manifest.name,
            manifest_physical=manifest.physical,
            max_clients=manifest.max_clients,
            idle_timeout_s=self._idle_timeout_s,
        )
        self._runtime = EnvRuntimeManager(
            pool=self._pool,
            manifest=manifest,
            env_factory=env_factory,
            env_dir=self._env_dir,
            env_cfg=env_cfg,
            wrappers=self._wrappers,
            worker_info=self._worker_info,
            rank=self._rank,
            warm_size=self._warm_size,
            warm_concurrency=self._warm_concurrency,
            sandbox_blueprints=sandbox_blueprints,
            sandbox_caps_map=sandbox_caps_map,
            explicit_sandbox_override=self._explicit_sandbox_override,
            allowed_methods=self._allowed_methods,
            on_env_committed=self._on_env_committed,
        )
        if env_factory is not None and self._cluster is None:
            self._runtime.resolve_sandboxes_mode(env_factory)

        self._http_server: HTTPServer | None = None
        self._isolated_proc: IsolatedVenvProcess | None = None
        self._external_url: str | None = None
        self._external_envs: list[dict[str, Any]] | None = None
        self._external_warm_count: int = 0
        self._cluster_manager: Any = None
        self._cluster_envs: list[dict[str, Any]] | None = None
        self._federated_envs: list[dict[str, Any]] | None = None
        self._start_task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._bg_loop: asyncio.AbstractEventLoop | None = None
        self._bg_thread: threading.Thread | None = None
        self._started = False

    @staticmethod
    def _validate_idle_timeout_s(value: Any) -> float | None:
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"Expected finite positive idle_timeout_s or None, got {value!r}."
            )
        return float(value)

    @staticmethod
    def normalize_env_sizes(
        batched: bool, num_envs: int | Sequence[int]
    ) -> tuple[int, ...]:
        """Normalize ``num_envs`` into per-instance environment counts.

        - When ``batched=True``: ``int`` ``n`` produces ``(n,)`` (one batched
          instance of ``n`` envs); a sequence ``[n0, n1, ...]`` produces
          ``(n0, n1, ...)`` (multiple batched instances).
        - When ``batched=False``: ``int`` ``n`` produces ``(1,) * n`` (``n``
          single-env instances); a sequence must contain only ``1`` entries.
        """
        if not isinstance(batched, bool):
            raise TypeError(
                f"Expected bool for batched, got {type(batched).__name__} ({batched!r})."
            )
        if isinstance(num_envs, bool):
            raise TypeError(
                f"Expected int or sequence of positive ints for num_envs, got {num_envs!r}."
            )
        if isinstance(num_envs, int):
            if num_envs <= 0:
                raise ValueError(f"Expected num_envs > 0, got {num_envs}.")
            if batched:
                return (num_envs,)
            return (1,) * num_envs
        if isinstance(num_envs, (str, bytes)) or not isinstance(num_envs, Sequence):
            raise TypeError(
                f"Expected int or sequence of positive ints for num_envs, "
                f"got {type(num_envs).__name__}."
            )
        if len(num_envs) == 0:
            raise ValueError("Expected non-empty sequence for num_envs.")
        sizes: list[int] = []
        for item in num_envs:
            if isinstance(item, bool) or not isinstance(item, int):
                raise TypeError(
                    f"Expected positive int entries in num_envs, got {item!r}."
                )
            if item <= 0:
                raise ValueError(
                    f"Expected positive int entries in num_envs, got {item}."
                )
            if not batched and item != 1:
                raise ValueError(
                    f"Non-batched environments host 1 env per instance; expected all "
                    f"entries == 1 in num_envs, got {list(num_envs)}."
                )
            sizes.append(item)
        return tuple(sizes)

    @classmethod
    def from_manifest(
        cls,
        manifest: EnvManifest,
        *,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        warm_background: bool = False,
        warm_concurrency: int | None = None,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        idle_timeout_s: float | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> EnvServer[Any]:
        """Create an :class:`EnvServer` directly from an :class:`EnvManifest`."""
        inst: EnvServer[Any] = cls.__new__(cls)
        inst._init_from_manifest(
            manifest,
            env_factory=None,
            num_envs=num_envs,
            host=host,
            port=port,
            python=python,
            sandbox=sandbox,
            dir=dir,
            warm_size=warm_size,
            warm_background=warm_background,
            warm_concurrency=warm_concurrency,
            env_cfg=env_cfg,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            idle_timeout_s=idle_timeout_s,
            shard=shard,
            wrappers=wrappers,
        )
        return inst

    @classmethod
    def from_endpoints(
        cls,
        endpoints: Sequence[str],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        compression: CompressionCodec = "none",
        name: str | None = None,
    ) -> EnvServer[Any]:
        """Create a Ray-free head discovery :class:`EnvServer` aggregating remote shards.

        Clients connect to this server's single URL to discover every backend's
        live instance table and send ``reset``/``step``/``rpc`` traffic directly
        to each backend shard without a data-plane proxy hop.
        """
        if isinstance(endpoints, str):
            raise TypeError(
                "EnvServer.from_endpoints() expects a sequence of endpoint URLs, "
                f"got str {endpoints!r}."
            )
        normalized = tuple(
            dict.fromkeys(
                str(u).strip().rstrip("/") for u in endpoints if str(u).strip()
            )
        )
        if not normalized:
            raise ValueError(
                "EnvServer.from_endpoints() requires at least one non-empty HTTP endpoint URL."
            )
        manifest = EnvManifest(
            name=name or "federated_env",
            batched=False,
            sandbox=None,
        )
        inst: EnvServer[Any] = cls.__new__(cls)
        inst._init_from_manifest(
            manifest,
            env_factory=None,
            num_envs=1,
            host=host,
            port=port,
            python=None,
            sandbox=None,
            dir=".rlinf",
            warm_size=0,
            env_cfg=None,
            cluster=None,
            placement=None,
            compression=compression,
            device=None,
            idle_timeout_s=None,
            shard=None,
            wrappers=None,
            federated_endpoints=normalized,
        )
        return inst

    @classmethod
    def from_name(
        cls,
        name: str,
        *,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        sandbox: Sandbox | Mapping[str, Sandbox] | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        warm_background: bool = False,
        warm_concurrency: int | None = None,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        idle_timeout_s: float | None = None,
        shard: ShardConfig | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> EnvServer[Any]:
        """Create an :class:`EnvServer` by resolving ``name`` from registry or ``--dir``."""
        manifest = EnvRegistry.get(name, env_dir=dir)
        return cls.from_manifest(
            manifest,
            num_envs=num_envs,
            host=host,
            port=port,
            python=python,
            sandbox=sandbox,
            dir=dir,
            warm_size=warm_size,
            warm_background=warm_background,
            warm_concurrency=warm_concurrency,
            env_cfg=env_cfg,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            idle_timeout_s=idle_timeout_s,
            shard=shard,
            wrappers=wrappers,
        )

    @classmethod
    def _build_from_slices(
        cls,
        slices: Mapping[str, Any],
        *,
        source: str | Path,
        split: str,
        host: str,
        port: int,
        dir: str | Path | None,
        cluster: Cluster | None,
        placement: PlacementStrategy | None,
        compression: CompressionCodec | None,
        device: str | int | torch.device | Sequence[str | int | torch.device] | None,
        idle_timeout_s: float | None,
        wrappers: Sequence[WrapperLike] | None,
    ) -> EnvServer[Any]:
        split_dict = slices["split_dict"]
        config_path = str(slices.get("config_path") or f"env.{split}")
        env_name = str(split_dict.get("env_type") or "")
        if not env_name:
            raise ValueError(f"Missing '{config_path}.env_type' in {source}.")

        # Derive embodied defaults (such as ManiSkill control_mode) without resolving
        # unrelated actor/runner config keys.
        split_dict_mutable = dict(split_dict)
        resolved_dir = (
            dir or split_dict_mutable.get("dir") or slices["env_dir"] or ".rlinf"
        )
        try:
            from rlinf.config import resolve_embodied_env_defaults

            minimal_full: dict[str, Any] = {}
            if slices["policy_setup"]:
                minimal_full["actor"] = {
                    "model": {"policy_setup": slices["policy_setup"]}
                }
            resolve_embodied_env_defaults(
                env_name,
                split_dict_mutable,
                minimal_full,
                mode=split,
                env_dir=resolved_dir,
            )
        except ImportError:
            pass

        manifest = EnvRegistry.get(env_name, env_dir=resolved_dir)
        raw_total = split_dict_mutable.get("total_num_envs")
        stage_num = int(slices["stage_num"])

        sandboxes = SandboxRegistry.parse_named_configs(slices["sandboxes"])
        sandbox_ref = (
            split_dict_mutable.get("sandbox")
            if split_dict_mutable.get("sandbox") is not None
            else slices.get("env_sandbox")
        )
        sandbox_override = SandboxRegistry.resolve_named_ref(
            sandbox_ref, sandboxes, path=config_path
        )

        resolved_placement = placement
        shard_count = 1
        placement_component = slices.get("placement_component")
        if cluster is not None:
            if resolved_placement is None and placement_component is not None:
                from rlinf.utils.placement import HybridComponentPlacement

                resolved_placement = HybridComponentPlacement(
                    _EnvInspector.to_cfg_obj(slices["cfg"]), cluster
                ).get_strategy(str(placement_component))
            if resolved_placement is not None:
                shard_count = max(1, len(resolved_placement.get_placement(cluster)))
            else:
                shard_count = max(1, int(cluster.num_nodes))

        if raw_total is not None:
            total_num_envs = int(raw_total)
        elif manifest.max_clients != 1:
            total_num_envs = shard_count
        else:
            total_num_envs = 1

        if manifest.batched:
            total_instances = shard_count * stage_num
            if (
                total_num_envs < total_instances
                or total_num_envs % total_instances != 0
            ):
                raise ValueError(
                    f"{config_path}.total_num_envs ({total_num_envs}) must be a positive "
                    f"multiple of shard_count * stage_num "
                    f"({shard_count} * {stage_num} = {total_instances})."
                )
            num_envs_per_stage = total_num_envs // total_instances
            shard_num_envs: int | list[int] = (
                [num_envs_per_stage] * stage_num
                if stage_num > 1
                else num_envs_per_stage
            )
        else:
            if total_num_envs < shard_count or total_num_envs % shard_count != 0:
                raise ValueError(
                    f"{config_path}.total_num_envs ({total_num_envs}) must be a positive "
                    f"multiple of shard_count ({shard_count})."
                )
            envs_per_shard = total_num_envs // shard_count
            if envs_per_shard < stage_num:
                raise ValueError(
                    f"{config_path}.total_num_envs ({total_num_envs}) yields "
                    f"{envs_per_shard} env(s) per shard, which is less than "
                    f"rollout.pipeline_stage_num ({stage_num})."
                )
            shard_num_envs = envs_per_shard
            total_instances = shard_count * envs_per_shard

        # Inherit top-level env.process when the split does not override it.
        if (
            split_dict_mutable.get("process") is None
            and slices.get("env_process") is not None
        ):
            split_dict_mutable["process"] = copy.deepcopy(slices["env_process"])

        raw_warm = split_dict_mutable.get("warm_size")
        if raw_warm is None:
            raw_warm = slices.get("env_warm_size")
        warm_size = int(raw_warm) if raw_warm is not None else 0
        raw_warm_bg = split_dict_mutable.get("warm_background")
        if raw_warm_bg is None:
            raw_warm_bg = slices.get("env_warm_background")
        warm_background = raw_warm_bg if raw_warm_bg is not None else False
        raw_warm_conc = split_dict_mutable.get("warm_concurrency")
        if raw_warm_conc is None:
            raw_warm_conc = slices.get("env_warm_concurrency")
        warm_concurrency = raw_warm_conc
        resolved_wrappers: Sequence[WrapperLike] = (
            wrappers
            if wrappers is not None
            else build_wrappers_from_cfg(
                split_dict_mutable,
                delay_sampler=slices["delay_sampler"] if split == "train" else None,
                video_sub_dir=split,
            )
        )

        python_override = split_dict_mutable.get("python") or slices.get("env_python")
        raw_idle_timeout = (
            idle_timeout_s
            if idle_timeout_s is not None
            else split_dict_mutable.get("idle_timeout_s")
        )
        if raw_idle_timeout is None:
            raw_idle_timeout = slices.get("env_idle_timeout_s")
        effective_idle_timeout = cls._validate_idle_timeout_s(raw_idle_timeout)
        resolved_compression: CompressionCodec = (
            compression
            if compression is not None
            else (
                split_dict_mutable.get("transport_compression")
                or slices.get("env_compression")
                or "none"
            )
        )
        resolved_device = (
            device if device is not None else split_dict_mutable.get("device")
        )
        if resolved_device is None:
            resolved_device = slices.get("env_device")
        split_env_cfg = _EnvInspector.to_cfg_obj(split_dict_mutable)
        return cls.from_name(
            env_name,
            num_envs=shard_num_envs,
            host=host,
            port=port,
            python=python_override,
            sandbox=sandbox_override,
            dir=resolved_dir,
            warm_size=warm_size,
            warm_background=warm_background,
            warm_concurrency=warm_concurrency,
            env_cfg=split_env_cfg,
            cluster=cluster,
            placement=resolved_placement,
            compression=resolved_compression,
            device=resolved_device,
            idle_timeout_s=effective_idle_timeout,
            shard=ShardConfig(
                seed_offset=0,
                total_num_processes=total_instances,
            ),
            wrappers=resolved_wrappers,
        )

    @classmethod
    def from_cfg(
        cls,
        cfg: DictConfig | Mapping[str, Any],
        *,
        split: str = "train",
        env_name: str | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        dir: str | Path | None = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec | None = None,
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        idle_timeout_s: float | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> EnvServer[Any]:
        """Build an :class:`EnvServer` from an in-memory RLinf config (``DictConfig`` or dict).

        Pass ``env_name`` to select one named entry from a heterogeneous
        ``env.<split>.envs.<env_name>`` configuration.
        """
        slices = _YamlConfigLoader.extract_slices_from_cfg(
            cfg, split=split, env_name=env_name
        )
        return cls._build_from_slices(
            slices,
            source="<cfg>",
            split=split,
            host=host,
            port=port,
            dir=dir,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            idle_timeout_s=idle_timeout_s,
            wrappers=wrappers,
        )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        split: str = "train",
        env_name: str | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        dir: str | Path | None = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec | None = None,
        device: str
        | int
        | torch.device
        | Sequence[str | int | torch.device]
        | None = None,
        idle_timeout_s: float | None = None,
        overrides: Sequence[str] | None = None,
        wrappers: Sequence[WrapperLike] | None = None,
    ) -> EnvServer[Any]:
        """Build an :class:`EnvServer` from an RLinf training or evaluation YAML file.

        Pass ``env_name`` to select one named entry from a heterogeneous
        ``env.<split>.envs.<env_name>`` configuration.
        """
        yaml_path = Path(path).expanduser().resolve()
        if not yaml_path.is_file():
            raise FileNotFoundError(f"YAML config not found: {yaml_path}")
        slices = _YamlConfigLoader.load_slices(
            yaml_path, split=split, overrides=overrides, env_name=env_name
        )
        return cls._build_from_slices(
            slices,
            source=yaml_path,
            split=split,
            host=host,
            port=port,
            dir=dir,
            cluster=cluster,
            placement=placement,
            compression=compression,
            device=device,
            idle_timeout_s=idle_timeout_s,
            wrappers=wrappers,
        )

    @property
    def wrappers(self) -> tuple[str, ...]:
        """Ordered server-side wrapper names (innermost to outermost)."""
        return tuple(w.display_name for w in self._wrappers)

    @property
    def compression(self) -> CompressionCodec:
        """Configured binary frame compression codec for this server."""
        return self._compression

    @property
    def name(self) -> str:
        """Environment name hosted by this server."""
        return self._manifest.name

    @property
    def num_envs(self) -> int:
        """Total number of parallel environments hosted by this server."""
        return self._num_envs

    @property
    def env_sizes(self) -> tuple[int, ...]:
        """Per-instance environment counts across all hosted handles."""
        return self._env_sizes

    def __len__(self) -> int:
        """Number of hosted environment instances on this server."""
        return self._capacity

    def format_banner(self) -> str:
        """Format the one-line startup banner printed by CLI and subprocess runners."""
        wrappers_part = (
            f", wrappers=[{', '.join(self.wrappers)}]" if self.wrappers else ""
        )
        return (
            f"Serving env={self.name} (num_envs={self.num_envs}, "
            f"instances={len(self)}, warm={self.warm_count}"
            f"{wrappers_part}) at {self.url}"
        )

    @property
    def warm_count(self) -> int:
        """Current number of warm standby sandboxes."""
        if (
            self._cluster_manager is not None
            or self._isolated_proc is not None
            or bool(self._federated_endpoints)
        ):
            return self._external_warm_count
        return self._runtime.warm_count

    @property
    def url(self) -> str:
        """Bound HTTP URL clients connect to (available after :meth:`start`)."""
        if self._external_url is not None:
            return self._external_url
        if self._http_server is not None:
            return self._http_server.url
        raise RuntimeError("EnvServer has not been started yet.")

    def start_background(self, *, thread_name: str = "rlinf-env-server") -> str:
        """Start this server on a dedicated daemon event-loop thread and return its URL."""
        if self.is_running:
            return self.url
        # Phase 1: spin up the daemon event-loop thread and wait until its loop is active.
        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(target=_run_loop, name=thread_name, daemon=True)
        thread.start()
        ready.wait()
        # Phase 2: drive async startup on that loop; roll back server and thread on error.
        start_fut = asyncio.run_coroutine_threadsafe(self.start(), loop)
        try:
            start_fut.result()
        except BaseException:
            start_fut.cancel()
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(self.close(), loop).result(
                    timeout=15.0
                )
            with contextlib.suppress(Exception):
                loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=3.0)
            if not thread.is_alive() and not loop.is_closed():
                with contextlib.suppress(Exception):
                    loop.close()
            raise
        self._bg_loop = loop
        self._bg_thread = thread
        return self.url

    def stop_background(self, *, timeout_s: float = 30.0) -> None:
        """Idempotently stop a server started via :meth:`start_background`."""
        # Detach loop/thread handles first so repeated calls are idempotent.
        loop = self._bg_loop
        thread = self._bg_thread
        self._bg_loop = None
        self._bg_thread = None
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(self.close(), loop).result(
                    timeout=timeout_s
                )
            with contextlib.suppress(Exception):
                loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.close()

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
        if self._python is not None:
            py_exec = IsolatedVenvProcess.resolve_python(self._python)
        else:
            candidate = self._env_dir / "envs" / self._manifest.name / "bin" / "python"
            if not candidate.is_file():
                return None
            py_exec = str(candidate)
        if VenvResolver.python_env_identity(
            py_exec
        ) == VenvResolver.python_env_identity(sys.executable):
            return None
        return py_exec

    def env_descriptors(self) -> list[dict[str, Any]]:
        """Return ordered environment discovery records exposed by this server."""
        if self._federated_envs is not None:
            return [dict(item) for item in self._federated_envs]
        if self._cluster_envs is not None:
            return list(self._cluster_envs)
        if self._external_envs is not None:
            return [dict(item) for item in self._external_envs]
        return self._pool.env_descriptors()

    def client(
        self,
        *,
        env_index: int | None = None,
        transport: TransportMode = "auto",
        timeout_s: float | None = None,
    ) -> EnvClient[EnvT]:
        """Return an :class:`EnvClient` connected directly to this server."""
        from .client import EnvClient

        client_device = None if len(self._env_devices) > 1 else self._device
        return EnvClient(
            self.url,
            env_index=env_index,
            transport=transport,
            compression=self._compression,
            device=client_device,
            timeout_s=timeout_s,
        )

    @property
    def _closed(self) -> bool:
        return self._pool.closed

    @property
    def _child_proc(self) -> Any:
        return self._isolated_proc.proc if self._isolated_proc is not None else None

    def _entry_runtime_payload(
        self, entry: _HostedEnv, client_id: str
    ) -> dict[str, Any]:
        """Build published sandbox endpoints and MCP tool metadata."""
        exec_sbs = entry.exec_sandboxes
        endpoints = {role: dict(sb.endpoints) for role, sb in exec_sbs.items()}
        if entry.cached_tools is not None:
            tools_list = [dict(spec) for spec in entry.cached_tools]
        elif entry.env is not None:
            layers = self._runtime.tool_layers(entry.env, entry.env_layers)
            tools_list = [
                spec.to_mcp_dict()
                for spec in ToolSpec.collect(entry.env, layers=layers)
            ]
        else:
            tools_list = []
        mcp_path = f"/mcp/{client_id}" if (tools_list and client_id) else None
        return {
            "endpoints": endpoints,
            "tools": tools_list,
            "mcp_path": mcp_path,
        }

    async def _handle_health(self) -> dict[str, Any]:
        counts = self._pool.health_summary()
        return {
            "status": "ok",
            "env_name": self._manifest.name,
            "batched": self._manifest.batched,
            "num_envs": self._num_envs,
            "env_sizes": list(self._env_sizes),
            "capacity": self._capacity,
            "active_envs": counts["active_envs"],
            "free_envs": counts["free_envs"],
            "unhealthy_envs": counts["unhealthy_envs"],
            "warm_count": self._runtime.warm_count,
            "paused_envs": counts["paused_envs"],
            "envs": self.env_descriptors(),
            "methods": sorted(self._allowed_methods),
            "wrappers": list(self.wrappers),
            "meta": dict(self._meta),
            "idle_timeout_s": self._idle_timeout_s,
        }

    async def _handle_allocate(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        group_id = body.get("group_id")
        if "client_ids" in body and body["client_ids"] is not None:
            raw_cids = body["client_ids"]
            if not isinstance(raw_cids, Sequence) or isinstance(raw_cids, (str, bytes)):
                raise RPCError(
                    400, f"Expected sequence for 'client_ids', got {raw_cids!r}."
                )
            source_client_id = (
                str(body["source_client_id"])
                if body.get("source_client_id") is not None
                else None
            )
            raw_src_idx = body.get("source_env_index")
            source_env_index = (
                self._pool.validate_env_index(raw_src_idx)
                if raw_src_idx is not None
                else None
            )
            async with self._pool.lock:
                allocated = self._pool.allocate_batch_locked(
                    [str(cid) for cid in raw_cids],
                    source_client_id=source_client_id,
                    source_env_index=source_env_index,
                    group_id=group_id,
                )
            return {
                "allocations": [
                    {
                        "client_id": alloc.client_id,
                        "env_index": entry.env_index,
                        "global_index": entry.env_index,
                        "num_envs": entry.num_envs,
                        "seed_offset": entry.seed_offset,
                        "total_num_processes": entry.total_num_processes,
                        **(
                            {"device": str(entry.device)}
                            if entry.device is not None
                            else {}
                        ),
                    }
                    for alloc, entry in allocated
                ]
            }

        _, client_id, env_index = self._pool.parse_client_request(body)
        require_initialized = bool(body.get("require_initialized", False))
        async with self._pool.lock:
            alloc, entry = self._pool.allocate_locked(
                client_id,
                env_index,
                group_id=group_id,
                require_initialized=require_initialized,
            )
            runtime_info = (
                self._entry_runtime_payload(entry, alloc.client_id)
                if (entry.env is not None or bool(entry.exec_sandboxes))
                else {}
            )
        return {
            "client_id": alloc.client_id,
            "env_index": entry.env_index,
            "num_envs": entry.num_envs,
            **runtime_info,
        }

    async def _handle_reset(self, payload: Any) -> dict[str, Any]:
        body, client_id, env_index = self._pool.parse_client_request(payload)
        if not client_id:
            raise RPCError(400, "Missing 'client_id' in /reset request.")
        group_id = body.get("group_id")
        seed = body.get("seed")
        options = body.get("options") if "options" in body else body.get("task")
        opt_group_id = options.get("group_id") if isinstance(options, Mapping) else None
        if (
            group_id is not None
            and opt_group_id is not None
            and str(group_id) != str(opt_group_id)
        ):
            raise RPCError(
                400,
                f"Conflicting group_id ({group_id!r}) and options['group_id'] "
                f"({opt_group_id!r}) in /reset.",
            )
        if group_id is None and opt_group_id is not None:
            group_id = opt_group_id
        entry, obs, info, runtime_info = await self._runtime.execute_reset(
            client_id=client_id,
            env_index=env_index,
            group_id=group_id,
            seed=seed,
            options=options,
            env_ids=body.get("env_ids"),
            is_start=body.get("is_start"),
            extra_kwargs=dict(body.get("kwargs") or {}),
            get_spec_meta=lambda: self._meta.get("spec"),
            build_runtime_payload=self._entry_runtime_payload,
        )
        encoded_obs, obs_meta = self._encode_tool_result_obs(obs)
        return {
            "obs": encoded_obs,
            "info": info,
            "client_id": client_id,
            "env_index": entry.env_index,
            "methods": sorted(self._allowed_methods),
            "meta": {
                **self._meta,
                "num_envs": entry.num_envs,
            },
            **obs_meta,
            **runtime_info,
        }

    @staticmethod
    def _encode_tool_result_obs(obs: Any) -> tuple[Any, dict[str, Any]]:
        """Serialize ``ToolResult`` observations so JSON/msgpack codecs preserve them."""
        if isinstance(obs, ToolResult):
            return obs.to_dict(), {"obs_kind": "tool_result"}
        if isinstance(obs, list) and any(isinstance(item, ToolResult) for item in obs):
            indices: list[int] = []
            encoded: list[Any] = []
            for idx, item in enumerate(obs):
                if isinstance(item, ToolResult):
                    indices.append(idx)
                    encoded.append(item.to_dict())
                else:
                    encoded.append(item)
            return encoded, {
                "obs_kind": "tool_result_list",
                "obs_tool_result_indices": indices,
            }
        return obs, {}

    @classmethod
    def _encode_step_reply(cls, result: Any) -> dict[str, Any]:
        """Serialize a ``step`` / ``chunk_step`` tuple, encoding any ``ToolResult`` obs."""
        if not (isinstance(result, tuple) and result):
            return {"result": result}
        encoded_obs, obs_meta = cls._encode_tool_result_obs(result[0])
        if not obs_meta:
            return {"result": result}
        return {"result": (encoded_obs, *result[1:]), **obs_meta}

    async def _handle_step(self, payload: Any) -> dict[str, Any]:
        body, client_id, env_index = self._pool.parse_client_request(payload)
        if "action" not in body:
            raise RPCError(400, "Missing 'action' in /step request.")
        action = body["action"]

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            result = await self._runtime.call_env_step(snap.entry, snap.env, action)
            return self._encode_step_reply(result)

        return await self._runtime.run_env_op(client_id, env_index, _op)

    async def _handle_prepare_actions(self, payload: Any) -> dict[str, Any]:
        body, client_id, env_index = self._pool.parse_client_request(payload)
        raw_actions = body.get("actions")
        raw_context = body.get("action_context")
        if raw_context is None:
            raise RPCError(400, "Missing 'action_context' in /prepare_actions request.")

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            prepared = await self._runtime.prepare_entry_actions(
                snap.entry, snap.env, snap.env_layers, raw_actions, raw_context
            )
            return {"actions": prepared}

        return await self._runtime.run_env_op(client_id, env_index, _op)

    async def _handle_chunk_step(self, payload: Any) -> dict[str, Any]:
        body, client_id, env_index = self._pool.parse_client_request(payload)
        actions = body.get("actions")
        raw_context = body.get("action_context")

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            step_actions = actions
            if snap.env is None:
                raise RPCError(
                    400,
                    f"Environment {self.name!r} does not implement chunk_step().",
                )
            if raw_context is not None:
                if isinstance(step_actions, Mapping) and "raw_actions" in step_actions:
                    prepared = await self._runtime.prepare_entry_actions(
                        snap.entry,
                        snap.env,
                        snap.env_layers,
                        step_actions["raw_actions"],
                        raw_context,
                    )
                    step_actions = {**step_actions, "actions": prepared}
                else:
                    step_actions = await self._runtime.prepare_entry_actions(
                        snap.entry, snap.env, snap.env_layers, step_actions, raw_context
                    )
            chunk_fn = _EnvInspector.resolve_method(
                snap.env, "chunk_step", layers=snap.env_layers
            )
            if not callable(chunk_fn):
                raise RPCError(
                    400,
                    f"Environment {type(snap.env).__name__} does not implement chunk_step().",
                )
            result = await snap.entry.call(chunk_fn, step_actions)
            if self._pool.is_exclusive:
                snap.entry.step_count += 1
                snap.entry.paused = False
            return self._encode_step_reply(result)

        return await self._runtime.run_env_op(client_id, env_index, _op)

    async def _handle_exec(self, payload: Any) -> dict[str, Any]:
        body, client_id, env_index = self._pool.parse_client_request(payload)
        command = body.get("command")
        if command is None:
            raise RPCError(400, "Missing 'command' in /exec request.")
        raw_timeout = body.get("timeout_s")
        timeout_s = float(raw_timeout) if raw_timeout is not None else None
        cwd = body.get("cwd")
        env_vars = body.get("env")
        raw_sandbox = body.get("sandbox")
        sandbox_role = str(raw_sandbox) if raw_sandbox is not None else None

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            target_sb = snap.resolve_exec_sandbox(sandbox_role)
            res = await target_sb.exec(
                command,
                timeout_s=timeout_s,
                cwd=cwd,
                env=dict(env_vars) if isinstance(env_vars, Mapping) else None,
            )
            return res.to_dict()

        return await self._runtime.run_env_op(client_id, env_index, _op)

    async def _handle_put_file(self, payload: Any) -> dict[str, Any]:
        body, client_id, env_index = self._pool.parse_client_request(payload)
        rel_path = str(body.get("path") or "")
        content = body.get("content", b"")
        if isinstance(content, str):
            content = content.encode("utf-8")
        elif isinstance(content, (bytearray, memoryview)):
            content = bytes(content)
        raw_sandbox = body.get("sandbox")
        sandbox_role = str(raw_sandbox) if raw_sandbox is not None else None

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            target_sb = snap.resolve_exec_sandbox(sandbox_role)
            try:
                await target_sb.put_file(rel_path, content)
            except ValueError as exc:
                raise RPCError(400, str(exc)) from exc
            return {"ok": True}

        return await self._runtime.run_env_op(client_id, env_index, _op)

    async def _handle_get_file(self, payload: Any) -> dict[str, Any]:
        body, client_id, env_index = self._pool.parse_client_request(payload)
        rel_path = str(body.get("path") or "")
        raw_sandbox = body.get("sandbox")
        sandbox_role = str(raw_sandbox) if raw_sandbox is not None else None

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            target_sb = snap.resolve_exec_sandbox(sandbox_role)
            try:
                content = await target_sb.get_file(rel_path)
            except ValueError as exc:
                raise RPCError(400, str(exc)) from exc
            except FileNotFoundError as exc:
                raise RPCError(404, str(exc)) from exc
            return {"content": content}

        return await self._runtime.run_env_op(client_id, env_index, _op)

    async def _handle_evaluate(self, payload: Any) -> dict[str, Any]:
        body, client_id, env_index = self._pool.parse_client_request(payload)
        sample = body.get("sample")

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            eval_fn = (
                _EnvInspector.resolve_method(
                    snap.env, "evaluate", layers=snap.env_layers
                )
                if snap.env is not None
                else None
            )
            if not callable(eval_fn):
                raise RPCError(
                    400,
                    f"Environment {self.name!r} does not implement evaluate().",
                )
            effective_sample = (
                sample
                if sample is not None or self._pool.is_shared
                else snap.entry.last_options
            )
            raw = (
                await snap.entry.call(eval_fn, effective_sample)
                if effective_sample is not None
                else await snap.entry.call(eval_fn)
            )
            if isinstance(raw, EvalResult):
                return raw.to_dict()
            if isinstance(raw, Mapping):
                return EvalResult.from_dict(dict(raw)).to_dict()
            return EvalResult(reward=float(raw), success=float(raw) > 0.0).to_dict()

        return await self._runtime.run_env_op(client_id, env_index, _op)

    async def _handle_fork(self, payload: Any) -> dict[str, Any]:
        if self._pool.is_shared:
            raise RPCError(400, f"Cannot fork shared environment {self.name!r}.")
        body, client_id, env_index = self._pool.parse_client_request(payload)
        raw_targets = body.get("target_client_ids")
        if (
            not isinstance(raw_targets, Sequence)
            or isinstance(raw_targets, (str, bytes))
            or not raw_targets
        ):
            raise RPCError(
                400,
                f"Expected non-empty sequence for 'target_client_ids', got {raw_targets!r}.",
            )
        target_client_ids = [str(item) for item in raw_targets]
        result = await self._runtime.execute_fork(
            client_id=client_id,
            env_index=env_index,
            target_client_ids=target_client_ids,
        )
        branches = result.get("branches")
        if isinstance(branches, list):
            async with self._pool.lock:
                for item in branches:
                    b_cid = str(item.get("client_id") or "")
                    alloc = self._pool.allocations.get(b_cid)
                    if alloc is None:
                        continue
                    b_entry = self._pool.envs[alloc.env_index]
                    item.update(self._entry_runtime_payload(b_entry, b_cid))
        return result

    async def _handle_rpc(self, payload: Any) -> dict[str, Any]:
        body, client_id, env_index = self._pool.parse_client_request(payload)
        method_name = body.get("method")
        if not isinstance(method_name, str) or not method_name:
            raise RPCError(400, "Missing 'method' in /rpc request.")
        if method_name.startswith("_"):
            raise RPCError(
                403,
                f"Private method {method_name!r} cannot be invoked over EnvServer /rpc.",
            )
        if (
            method_name in _EnvInspector.client_reserved_names()
            or method_name not in self._allowed_methods
        ):
            raise RPCError(
                404,
                f"Method {method_name!r} is not an exported public method of {self.name!r}.",
            )
        args = tuple(body.get("args") or ())
        kwargs = dict(body.get("kwargs") or {})

        async def _op(snap: _EnvOpSnapshot) -> dict[str, Any]:
            if snap.env is None:
                raise RPCError(
                    400,
                    f"Environment index {snap.entry.env_index} has no Python env instance.",
                )
            fn = _EnvInspector.resolve_method(
                snap.env, method_name, layers=snap.env_layers
            )
            if not callable(fn):
                raise RPCError(
                    404,
                    f"Method {method_name!r} not found on environment index {snap.entry.env_index}.",
                )
            result = await snap.entry.call(fn, *args, **kwargs)
            if method_name == "offload":
                async with self._pool.lock:
                    if not snap.entry.is_releasing and snap.entry.env is snap.env:
                        snap.entry.paused = True
            elif method_name == "onload":
                async with self._pool.lock:
                    if not snap.entry.is_releasing and snap.entry.env is snap.env:
                        snap.entry.paused = False
            return {"result": result}

        return await self._runtime.run_env_op(client_id, env_index, _op)

    async def _handle_stop(self, payload: Any) -> dict[str, Any]:
        """Invoke cooperative ``request_stop()`` out-of-band outside the env executor."""
        _, client_id, env_index = self._pool.parse_client_request(payload)
        async with self._pool.lock:
            target_envs = self._pool.select_controlled_envs_locked(
                client_id, env_index, allow_releasing=True
            )
            env_snapshots = [
                (entry, entry.env, entry.env_layers)
                for entry in target_envs
                if entry.env is not None
            ]

        stopped = 0
        for entry, env_obj, env_layers in env_snapshots:
            stop_fn = _EnvInspector.resolve_method(
                env_obj, "request_stop", layers=env_layers
            )
            if callable(stop_fn):
                # Run outside entry.executor so blocked reset()/chunk_step() unblocks.
                await entry.call(stop_fn, out_of_band=True)
                stopped += 1
        return {"stopped": stopped}

    async def _handle_close_env(self, payload: Any) -> dict[str, Any]:
        """Close the caller's hosted env/sandbox atomically, propagating any ``close()`` error."""
        _, client_id, env_index = self._pool.parse_client_request(payload)
        if self._pool.is_shared:
            async with self._pool.lock:
                self._pool.detach_client_locked(client_id)
            return {"closed": 0}
        async with self._pool.lock:
            target_envs = self._pool.select_controlled_envs_locked(client_id, env_index)
            alloc = self._pool.allocations.get(client_id)
            if alloc is not None and alloc.env_index in {
                e.env_index for e in target_envs
            }:
                self._pool.allocations.pop(client_id, None)
            detached: list[_EnvTeardown] = []
            for entry in target_envs:
                td = self._pool.detach_env_locked(
                    entry,
                    close_env=True,
                    allow_recycle=False,
                )
                if td is not None:
                    detached.append(td)

        errors: list[BaseException] = []
        for td in detached:
            await asyncio.shield(
                self._runtime.spawn_teardown_task(
                    td,
                    collect_errors=errors,
                    wait_for_physical_drain=True,
                )
            )

        if errors:
            raise RPCError(500, f"Environment close failed: {errors[0]}") from errors[0]
        return {"closed": len(target_envs)}

    async def _handle_release(self, payload: Any) -> dict[str, Any]:
        _, client_id, _ = self._pool.parse_client_request(payload)
        async with self._pool.lock:
            released, work = self._pool.detach_client_locked(client_id)
        if work:
            await self._runtime.finalize_detached_envs(work)
        return {"released": released}

    async def _handle_heartbeat(self, payload: Any) -> dict[str, Any]:
        _, client_id, _ = self._pool.parse_client_request(payload)
        async with self._pool.lock:
            ok = self._pool.heartbeat_locked(client_id)
        return {"ok": ok}

    async def _handle_pause(self, payload: Any) -> dict[str, Any]:
        _, client_id, env_index = self._pool.parse_client_request(payload)
        return await self._runtime.set_paused(client_id, env_index, paused=True)

    async def _handle_resume(self, payload: Any) -> dict[str, Any]:
        _, client_id, env_index = self._pool.parse_client_request(payload)
        return await self._runtime.set_paused(client_id, env_index, paused=False)

    async def _handle_prefetch(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        tasks = body.get("tasks") or []
        count = int(body.get("count", len(tasks) or self._warm_size))
        target = max(self._warm_size, count)
        created = await self._runtime.fill_warm_pool(target)
        return {"warm_count": self._runtime.warm_count, "created": created}

    async def _handle_cancel_group(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        raw_gid = body.get("group_id")
        if raw_gid is None or str(raw_gid) == "":
            return {"cancelled": 0}
        async with self._pool.lock:
            cancelled, cancel_work = self._pool.detach_group_locked(str(raw_gid))
        if cancel_work:
            await self._runtime.finalize_detached_envs(cancel_work)
        return {"cancelled": cancelled}

    async def _list_client_tools(
        self,
        client_id: str,
        env_index: int | None,
    ) -> list[dict[str, Any]]:
        """Resolve and cache tool schemas for a hosted environment."""

        async def _list_op(snap: _EnvOpSnapshot) -> list[dict[str, Any]]:
            if snap.env is None:
                raise RPCError(
                    400,
                    f"Environment for client {client_id!r} is not initialized; "
                    "call reset() first.",
                )
            tools = await self._runtime.resolve_entry_tools(
                snap.entry, snap.env, snap.env_layers
            )
            async with self._pool.lock:
                if snap.entry.env is snap.env:
                    snap.entry.cached_tools = tuple(tools)
            return tools

        return await self._runtime.run_env_op(client_id, env_index, _list_op)

    async def _call_client_tool(
        self,
        client_id: str,
        env_index: int | None,
        tool_name: Any,
        arguments: Any,
    ) -> Any:
        """Invoke a tool on a hosted environment, turning dead ProcessEnv faults into RPCError(503)."""

        async def _op(snap: _EnvOpSnapshot) -> Any:
            if snap.env is None:
                raise RPCError(
                    400,
                    f"Environment for client {client_id!r} is not initialized.",
                )
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ToolArgumentError("call_tool requires a non-empty string 'name'.")
            norm_args = ToolSpec.normalize_arguments(arguments, tool_name=tool_name)
            try:
                return await self._runtime.call_entry_tool(
                    snap.entry, snap.env, snap.env_layers, tool_name, norm_args
                )
            except RPCError:
                raise
            except Exception as exc:
                if _EnvInspector.is_unhealthy_process_env(
                    snap.env, layers=snap.env_layers
                ):
                    raise RPCError(503, str(exc)) from exc
                raise

        return await self._runtime.run_env_op(client_id, env_index, _op)

    async def _handle_list_tools(self, payload: Any) -> dict[str, Any]:
        """Return fresh tool schemas for the environment and refresh server cache."""
        _, client_id, env_index = self._pool.parse_client_request(payload)
        tools = await self._list_client_tools(client_id, env_index)
        mcp_path = f"/mcp/{client_id}" if (tools and client_id) else None
        return {
            "tools": tools,
            "mcp_path": mcp_path,
        }

    async def _handle_call_tool(self, payload: Any) -> dict[str, Any]:
        """Invoke a tool on a hosted environment while separating tool errors from infra errors."""
        body, client_id, env_index = self._pool.parse_client_request(payload)
        raw_name = body.get("name")
        try:
            result = await self._call_client_tool(
                client_id,
                env_index,
                raw_name,
                body.get("arguments"),
            )
        except ToolArgumentError as exc:
            msg = str(exc)
            if "error" not in msg.lower():
                msg = f"Error: {msg}"
            return {
                "ok": False,
                "error_kind": "invalid_arguments",
                "error": msg,
            }
        except RPCError:
            raise
        except Exception as exc:
            return {
                "ok": False,
                "error_kind": "execution_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        if isinstance(result, ToolResult):
            return {
                "ok": True,
                "result_kind": "tool_result",
                "result": result.to_dict(),
            }
        return {"ok": True, "result_kind": "value", "result": result}

    async def _dispatch_mcp_post(self, payload: Any, client_id: str) -> HTTPResponse:
        async def _list_tools() -> list[dict[str, Any]]:
            return await self._list_client_tools(client_id, None)

        async def _call_tool(tool_name: str, arguments: dict[str, Any]) -> Any:
            return await self._call_client_tool(client_id, None, tool_name, arguments)

        dispatcher = MCPDispatcher(
            server_name=self.name,
            list_tools=_list_tools,
            call_tool=_call_tool,
        )
        status, body = await dispatcher.handle(payload)
        if body is None:
            return HTTPResponse(status=status, headers={}, body=b"")
        return HTTPResponse(
            status=status,
            headers={"Content-Type": "application/json"},
            body=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        )

    async def _handle_mcp_shared_post(self, payload: Any) -> HTTPResponse:
        """Serve direct unallocated MCP requests on shared environments."""
        if not self._pool.is_shared:
            raise RPCError(
                404,
                "Direct /mcp endpoint is only available on shared environments; "
                "use /mcp/{client_id}.",
            )
        tmp_cid = f"mcp-{uuid.uuid4().hex[:12]}"
        async with self._pool.lock:
            self._pool.allocate_locked(tmp_cid, require_initialized=True)
        try:
            return await self._dispatch_mcp_post(payload, tmp_cid)
        finally:
            async with self._pool.lock:
                self._pool.detach_client_locked(tmp_cid)

    async def _handle_mcp_shared_delete(self) -> HTTPResponse:
        """Acknowledge direct MCP session close on shared environments."""
        if not self._pool.is_shared:
            raise RPCError(
                404,
                "Direct /mcp endpoint is only available on shared environments; "
                "use /mcp/{client_id}.",
            )
        return HTTPResponse(status=204, headers={}, body=b"")

    async def _handle_mcp_post(
        self, payload: Any, params: dict[str, str]
    ) -> HTTPResponse:
        """Serve MCP Streamable HTTP JSON-RPC 2.0 requests bound to ``client_id``."""
        client_id = str(params.get("client_id") or "")
        async with self._pool.lock:
            if client_id not in self._pool.allocations:
                raise RPCError(404, f"Unknown MCP session {client_id!r}.")
        return await self._dispatch_mcp_post(payload, client_id)

    async def _handle_mcp_delete(self, params: dict[str, str]) -> HTTPResponse:
        """Acknowledge MCP session close while leaving EnvClient allocation ownership intact."""
        client_id = str(params.get("client_id") or "")
        async with self._pool.lock:
            exists = client_id in self._pool.allocations
        if not exists:
            raise RPCError(404, f"Unknown MCP session {client_id!r}.")
        return HTTPResponse(status=204, headers={}, body=b"")

    def _register_routes(self, http: HTTPServer) -> None:
        http.get("/health", self._handle_health)
        http.post("/allocate", self._handle_allocate)
        http.post("/reset", self._handle_reset)
        http.post("/step", self._handle_step)
        http.post("/prepare_actions", self._handle_prepare_actions)
        http.post("/chunk_step", self._handle_chunk_step)
        http.post("/exec", self._handle_exec)
        http.post("/put_file", self._handle_put_file)
        http.post("/get_file", self._handle_get_file)
        http.post("/evaluate", self._handle_evaluate)
        http.post("/list_tools", self._handle_list_tools)
        http.post("/call_tool", self._handle_call_tool)
        http.post("/fork", self._handle_fork)
        http.post("/rpc", self._handle_rpc)
        http.post("/stop", self._handle_stop)
        http.post("/close_env", self._handle_close_env)
        http.post("/release", self._handle_release)
        http.post("/heartbeat", self._handle_heartbeat)
        http.post("/pause", self._handle_pause)
        http.post("/resume", self._handle_resume)
        http.post("/prefetch", self._handle_prefetch)
        http.post("/cancel_group", self._handle_cancel_group)
        http.post("/mcp", self._handle_mcp_shared_post)
        http.delete("/mcp", self._handle_mcp_shared_delete)
        http.post("/mcp/{client_id}", self._handle_mcp_post)
        http.delete("/mcp/{client_id}", self._handle_mcp_delete)

    def _is_in_process_local(self) -> bool:
        """Return True when this server hosts environments directly on the caller's event loop."""
        http = self._http_server
        return (
            http is not None
            and not self._closed
            and self._cluster is None
            and self._isolated_proc is None
            and not self._federated_endpoints
            and http.is_on_current_loop()
        )

    async def _dispatch_local(self, method: str, path: str, payload: Any = None) -> Any:
        """Invoke a registered HTTPServer route directly in-process without serialization."""
        http = self._http_server
        if http is None or self._closed:
            raise RPCError(503, "EnvServer is not running.")
        return await http.dispatch_local(method, path, payload)

    def _build_launch_spec(self, *, context: str) -> dict[str, Any]:
        """Build the JSON-serializable launch payload shared by isolated venvs and Ray shards."""
        serialized_sandbox = (
            SandboxRegistry.serialize_blueprints(self._sandbox_blueprints)
            if self._explicit_sandbox_override
            else None
        )
        return {
            "manifest": self._manifest.to_dict(strict_loader=True, context=context),
            "num_envs": list(self._env_sizes),
            "python": self._python,
            "sandbox": serialized_sandbox,
            "dir": str(self._env_dir),
            "warm_size": self._warm_size,
            "warm_background": self._warm_background,
            "warm_concurrency": self._warm_concurrency,
            "env_cfg": _EnvInspector.to_plain_data(self._env_cfg),
            "compression": self._compression,
            "device": (
                [str(d) if d is not None else None for d in self._env_devices]
                if len(self._env_devices) > 1
                else (str(self._device) if self._device is not None else None)
            ),
            "idle_timeout_s": self._idle_timeout_s,
            "seed_offset": self._seed_offset,
            "rank": self._rank,
            "wrappers": [w.to_dict(context=context) for w in self._wrappers],
        }

    def write_launch_spec(
        self,
        spec_path: Path,
        *,
        ready_path: Path | None = None,
        announce_banner: bool = False,
        unlink_spec: bool = False,
        parent_pid: int | None = None,
    ) -> None:
        """Write a JSON launch specification for ``python -m rlinf.envs.serving.process``."""
        spec_data = {
            **self._build_launch_spec(context="Isolated venv EnvServer"),
            "host": self._host,
            "port": self._port,
            "total_num_processes": self._total_num_processes,
            "worker_info": _EnvInspector.serialize_worker_info(self._worker_info),
            "ready_file": str(ready_path) if ready_path is not None else None,
            "announce_banner": announce_banner,
            "unlink_spec": unlink_spec,
            "parent_pid": parent_pid,
        }
        spec_path.write_text(json.dumps(spec_data), encoding="utf-8")

    def build_subprocess_env(
        self, target_python: str | Path | None = None
    ) -> dict[str, str]:
        """Build the environment dict for launching this server in an isolated interpreter."""
        py_path = target_python if target_python is not None else self.target_python
        return IsolatedVenvProcess.build_env(
            py_path,
            manifest_env_vars=self._manifest.env_vars,
        )

    async def _start_isolated_venv_subprocess(self, target_python: str) -> str:
        """Spawn ``<target_python> -m rlinf.envs.serving.process`` and return its bound URL."""
        proc_owner = IsolatedVenvProcess()
        self._isolated_proc = proc_owner
        info = await proc_owner.start(
            target_python,
            write_spec=lambda sp, rp: self.write_launch_spec(
                sp, ready_path=rp, parent_pid=os.getpid()
            ),
            env=self.build_subprocess_env(target_python),
        )
        if isinstance(info.get("envs"), list):
            self._external_envs = [dict(e) for e in info["envs"]]
            self._env_sizes = tuple(
                int(e.get("num_envs", 1)) for e in self._external_envs
            )
            self._num_envs = sum(self._env_sizes)
            self._capacity = len(self._external_envs)
        if isinstance(info.get("methods"), list):
            self._allowed_methods.update(str(m) for m in info["methods"])
        if isinstance(info.get("meta"), Mapping):
            self._meta = merge_env_meta(self._meta, info["meta"])
        self._external_warm_count = int(info.get("warm_count", 0))
        return str(info["url"])

    async def _start_cluster_shards(self) -> None:
        """Launch one ``EnvServerShardWorker`` per Ray placement rank with head discovery."""
        from .cluster import ClusterShardManager

        assert self._cluster is not None
        manager = ClusterShardManager()
        self._cluster_manager = manager
        head_http = await manager.start(
            env_name=self._manifest.name,
            batched=self._manifest.batched,
            wrappers=list(self.wrappers),
            shard_spec=self._build_launch_spec(context="Cluster EnvServer"),
            cluster=self._cluster,
            placement=self._placement,
            host=self._host,
            port=self._port,
            compression=self._compression,
        )
        self._cluster_envs = manager.envs
        self._allowed_methods = set(manager.methods)
        self._meta = dict(manager.meta)
        self._env_sizes = tuple(int(e.get("num_envs", 1)) for e in manager.envs)
        self._num_envs = sum(self._env_sizes)
        self._capacity = len(manager.envs)
        self._external_warm_count = int(manager.warm_count)
        self._http_server = head_http

    async def _start_federated_head(self) -> None:
        """Start a Ray-free head discovery endpoint aggregating remote ``EnvServer`` shards."""
        aggregator = _ShardHeadAggregator(
            self._federated_endpoints,
            env_name=None
            if self._manifest.name == "federated_env"
            else self._manifest.name,
            batched=None,
            probe_timeout_s=5.0,
        )
        initial_payload, healthy_on_start = await aggregator.collect(
            strict_consistency=True
        )
        if healthy_on_start == 0:
            raise RuntimeError(
                f"Expected at least one reachable backend EnvServer among "
                f"{list(self._federated_endpoints)!r}, found none."
            )

        def _sync_snapshot(payload: dict[str, Any]) -> None:
            env_name = str(payload.get("env_name") or self._manifest.name)
            batched = bool(payload.get("batched", self._manifest.batched))
            if self._manifest.name != env_name or self._manifest.batched != batched:
                self._manifest = replace(
                    self._manifest,
                    name=env_name,
                    batched=batched,
                )
            self._federated_envs = [dict(item) for item in payload.get("envs", ())]
            self._allowed_methods = set(payload.get("methods", ()))
            self._meta = dict(payload.get("meta") or {})
            sizes = tuple(int(s) for s in payload.get("env_sizes", ()))
            self._env_sizes = sizes if sizes else (1,)
            self._num_envs = int(payload.get("num_envs", 0))
            self._capacity = int(payload.get("capacity", 0))
            self._external_warm_count = int(payload.get("warm_count", 0))

        _sync_snapshot(initial_payload)

        head_http = HTTPServer(
            host=self._host,
            port=self._port,
            compression=self._compression,
            device=None,
        )

        async def _head_health() -> dict[str, Any]:
            payload, healthy_n = await aggregator.collect(strict_consistency=False)
            if healthy_n > 0:
                _sync_snapshot(payload)
            return payload

        head_http.get("/health", _head_health)
        await head_http.start()
        self._http_server = head_http

    async def _start_impl(self) -> None:
        if self._federated_endpoints:
            await self._start_federated_head()
            if self._closed:
                raise asyncio.CancelledError
            self._started = True
            return

        if self._cluster is not None:
            await self._start_cluster_shards()
            if self._closed:
                raise asyncio.CancelledError
            self._started = True
            return

        target_py = self.target_python
        if target_py is not None:
            self._external_url = await self._start_isolated_venv_subprocess(target_py)
            if self._closed:
                raise asyncio.CancelledError
            self._started = True
            return

        self._pool.init_envs(
            self._env_sizes,
            self._env_devices,
            seed_offset=self._seed_offset,
            total_num_processes=self._total_num_processes,
        )

        if self._manifest.max_clients == 1:
            resolved_factory = self._runtime.resolve_factory()
            resolved_cls = _EnvInspector.unwrap_factory(resolved_factory)
            if (
                isinstance(resolved_cls, type)
                and issubclass(resolved_cls, Env)
                and resolved_cls.max_clients != 1
            ):
                self._manifest = replace(
                    self._manifest, max_clients=resolved_cls.max_clients
                )
                self._runtime.manifest = self._manifest
                self._pool.max_clients = resolved_cls.max_clients
                self._meta["max_clients"] = resolved_cls.max_clients

        if self._manifest.batched or self._pool.is_shared:
            for entry in self._pool.envs:
                if self._closed:
                    raise asyncio.CancelledError
                await self._runtime.ensure_env_instance(entry)
            if self._pool.is_shared:
                self._meta["max_clients"] = self._pool.max_clients
                first_tools = (
                    self._pool.envs[0].cached_tools if self._pool.envs else None
                ) or ()
                self._meta["tools"] = [dict(t) for t in first_tools]
                self._meta["mcp_path"] = "/mcp" if first_tools else None
        else:
            factory = self._runtime.resolve_factory()
            effective_sbs, sb_mode, _ = self._runtime.resolve_sandboxes_mode(factory)
            sole_sb = (
                next(iter(effective_sbs.values())) if len(effective_sbs) == 1 else None
            )
            target_cls = _EnvInspector.unwrap_factory(factory)
            if isinstance(target_cls, type):
                self._allowed_methods.update(
                    _EnvInspector.collect_class_methods(target_cls)
                )
            for spec in self._wrappers:
                wrapper_cls = spec.resolve_wrapper_class()
                if wrapper_cls is not None:
                    self._allowed_methods.update(
                        _EnvInspector.collect_class_methods(wrapper_cls)
                    )
            if (
                sb_mode is SandboxMode.HOST
                and isinstance(sole_sb, ProcessSandbox)
                and sole_sb.offload is OffloadMode.PROCESS_RESPAWN
            ):
                self._allowed_methods.update(("offload", "onload"))
            factory_spec = _EnvInspector.extract_factory_spec(factory, self._env_cfg)
            if factory_spec:
                self._meta["spec"] = factory_spec
            if self._warm_size > 0:
                if self._warm_background:
                    self._runtime.schedule_warm_refill()
                else:
                    await self._runtime.fill_warm_pool(self._warm_size)

        if self._closed:
            raise asyncio.CancelledError

        http_device = (
            self._device
            if (len(self._env_devices) == 1 and HTTPServer.has_torch())
            else None
        )
        if http_device is None and self._device is not None:
            if self._meta.get("device") == str(self._device):
                self._meta["device"] = None
        http = HTTPServer(
            host=self._host,
            port=self._port,
            compression=self._compression,
            device=http_device,
        )
        self._register_routes(http)
        self._http_server = http
        await http.start()
        if self._closed:
            raise asyncio.CancelledError
        self._pool.start_reaper(on_expired=self._runtime.spawn_teardown_task)
        self._started = True

    async def start(self) -> EnvServer[EnvT]:
        """Start serving environments and bind the HTTP/Connection endpoint."""
        if self._closed:
            raise RuntimeError("Cannot restart a closed EnvServer.")
        if self._started:
            return self

        if self._start_task is None:
            self._start_task = asyncio.create_task(self._start_impl())
        task = self._start_task
        try:
            await asyncio.shield(task)
            if self._closed:
                raise RuntimeError("EnvServer was closed during startup.")
            return self
        except asyncio.CancelledError:
            closed_concurrently = self._closed
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            await self.close()
            if closed_concurrently:
                raise RuntimeError("EnvServer was closed during startup.") from None
            raise
        except BaseException:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            await self.close()
            raise
        finally:
            if self._start_task is task and task.done():
                self._start_task = None

    async def close(self) -> None:
        """Idempotently shut down HTTP server, workers, sandboxes, and hosted envs."""
        if self._close_task is None:
            self._pool.closed = True
            self._close_task = asyncio.create_task(self._close_impl())
        await asyncio.shield(self._close_task)

    async def _close_impl(self) -> None:
        start_task = self._start_task
        if start_task is not None and not start_task.done():
            start_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await start_task

        await self._pool.stop_reaper()
        await self._runtime.stop_warm_refill()

        if self._cluster_manager is not None:
            manager = self._cluster_manager
            self._cluster_manager = None
            self._http_server = None
            await manager.close()

        if self._http_server is not None:
            srv = self._http_server
            self._http_server = None
            with contextlib.suppress(Exception):
                await srv.close()

        if self._isolated_proc is not None:
            proc_owner = self._isolated_proc
            self._isolated_proc = None
            await asyncio.to_thread(proc_owner.terminate_sync)

        await self._runtime.close_all()

    async def serve_forever(
        self,
        *,
        on_ready: Callable[[EnvServer[EnvT]], None] | None = None,
        on_start_error: Callable[[BaseException], None] | None = None,
        stop_event: asyncio.Event | None = None,
    ) -> None:
        """Start this server and run until ``SIGINT``/``SIGTERM`` or ``stop_event``.

        Cancels an in-progress :meth:`start` if a termination signal arrives
        before startup finishes, and always runs :meth:`close` on exit.
        """
        stop = stop_event or asyncio.Event()
        loop = asyncio.get_running_loop()
        installed_signals: list[signal.Signals] = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
                installed_signals.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        start_task: asyncio.Task[EnvServer[EnvT]] | None = None
        stop_task: asyncio.Task[bool] | None = None
        try:
            start_task = asyncio.create_task(self.start())
            stop_task = asyncio.create_task(stop.wait())
            done, _ = await asyncio.wait(
                (start_task, stop_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if start_task in done:
                stop_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stop_task
                stop_task = None
                try:
                    await start_task
                except BaseException as exc:
                    if on_start_error is not None:
                        on_start_error(exc)
                    raise
                finally:
                    start_task = None
            else:
                stop_task = None
                start_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await start_task
                start_task = None
                return
            if on_ready is not None:
                on_ready(self)
            await stop.wait()
        finally:
            for pending_task in (start_task, stop_task):
                if pending_task is not None:
                    if not pending_task.done():
                        pending_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await pending_task
            for sig in installed_signals:
                with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                    loop.remove_signal_handler(sig)
            await self.close()

    async def __aenter__(self) -> EnvServer[EnvT]:
        return await self.start()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()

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
- Accounts for all leases under one lock with rollback on failure, applies
  server-side wrappers (``InsertDelay``, ``RecordVideo``, ``CollectEpisode``),
  and exposes a validated public-method whitelist over ``POST /rpc``.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import inspect
import json
import logging
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, overload

from rlinf.cli.launcher import VenvResolver
from rlinf.scheduler.connection.http import HTTPServer, RPCError, TransportMode
from rlinf.scheduler.transport.codec import CompressionCodec

from ..env import ActionContext, EnvMode, EnvPhase, EvalResult, ShardConfig
from ..install.manifest import EnvManifest
from ..process import OffloadMode, ProcessConfig, ProcessEnv
from ..registry import EnvRegistry
from ..sandbox import (
    LeaseSpec,
    Sandbox,
    SandboxCapabilities,
    SandboxRegistry,
)
from ..vector_env import BatchVectorEnv, VectorEnv
from .inspector import (
    STOPPED_HTTP_STATUS,
    _EnvInspector,
    _YamlConfigLoader,
)
from .process import (
    IsolatedVenvProcess,
    build_isolated_subprocess_env,
    resolve_python_executable,
)

if TYPE_CHECKING:
    import torch

    from rlinf.scheduler.cluster import Cluster
    from rlinf.scheduler.placement import PlacementStrategy

    from .client import EnvClient

logger = logging.getLogger(__name__)

EnvT = TypeVar("EnvT")


def _build_hosted_env_instance(
    factory: Callable[..., Any],
    *,
    is_vector_mode: bool,
    env_cfg: Any,
    num_envs: int,
    seed_offset: int,
    total_num_processes: int,
    worker_info: Any,
    sandbox: Sandbox | None,
    process: ProcessConfig | None = None,
) -> Any:
    """Construct one raw hosted environment instance (picklable for ``ProcessEnv``)."""
    return _EnvInspector.instantiate(
        factory,
        is_vector_mode=is_vector_mode,
        env_cfg=env_cfg,
        num_envs=num_envs,
        seed_offset=seed_offset,
        total_num_processes=total_num_processes,
        worker_info=worker_info,
        sandbox=sandbox,
        process=process,
    )


@dataclass
class _HostedEnv:
    """One hosted environment instance with dedicated thread affinity for simulators."""

    env_index: int
    num_envs: int
    seed_offset: int
    total_num_processes: int
    device: Any = None
    env: Any = None
    sandbox: Sandbox | None = None
    executor: ThreadPoolExecutor | None = None
    owner_lease_id: str | None = None
    releasing: bool = False
    inflight_ops: int = 0
    step_count: int = 0
    last_options: dict[str, Any] | None = None
    sandbox_task: dict[str, Any] | None = None
    is_forked: bool = False
    init_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _idle_event: asyncio.Event | None = None

    @property
    def is_free(self) -> bool:
        """Return whether this instance can be claimed by a new lease."""
        return (
            self.owner_lease_id is None
            and not self.releasing
            and self.inflight_ops == 0
        )

    @property
    def is_active(self) -> bool:
        """Return whether this instance is currently leased by a live client."""
        return self.owner_lease_id is not None

    def begin_inflight(self) -> None:
        """Record an active RPC operating on this hosted environment."""
        self.inflight_ops += 1
        if self._idle_event is not None:
            self._idle_event.clear()

    def end_inflight(self) -> None:
        """Release one active RPC reference and notify teardown waiters when idle."""
        self.inflight_ops = max(0, self.inflight_ops - 1)
        if self.inflight_ops == 0 and self._idle_event is not None:
            self._idle_event.set()

    async def wait_inflight_idle(self, timeout_s: float | None = None) -> bool:
        """Wait until all active RPCs on this hosted environment have completed."""
        if self.inflight_ops == 0:
            return True
        if self._idle_event is None:
            self._idle_event = asyncio.Event()
        if self.inflight_ops == 0:
            self._idle_event.set()
            return True
        if timeout_s is None:
            await self._idle_event.wait()
            return True
        try:
            await asyncio.wait_for(self._idle_event.wait(), timeout=timeout_s)
            return True
        except asyncio.TimeoutError:
            return False

    def ensure_executor(self) -> ThreadPoolExecutor:
        if self.executor is None:
            dev = self.device
            self.executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"rlinf-env-{self.env_index}",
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


@dataclass(frozen=True)
class _EnvTeardown:
    """Detached env resources awaiting async teardown outside ``_lease_lock``."""

    entry: _HostedEnv
    env_to_hold: Any | None = None
    env_to_release: Any | None = None
    env_to_close: Any | None = None
    sandbox: Sandbox | None = None
    can_recycle: bool = False


@dataclass
class _LeaseRecord:
    """Active client lease owning one or more hosted env instances under one ``lease_id``."""

    lease_id: str
    env_indices: list[int]
    generation: int = 0
    group_id: str | None = None
    is_batch: bool = False
    last_heartbeat: float = field(default_factory=time.monotonic)


class EnvServer(Generic[EnvT]):
    """Unified environment server hosting embodied simulators, Python envs, and sandboxes."""

    _OPENENV_DEFAULT_LEASE: ClassVar[str] = "__openenv_default__"

    @overload
    def __init__(
        self,
        env_cls_or_factory: type[EnvT],
        *,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        process: ProcessConfig | Mapping[str, Any] | bool | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str | torch.device | None = None,
        lease_ttl_s: float = 120.0,
        name: str | None = None,
        shard: ShardConfig | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        env_cls_or_factory: Callable[..., EnvT],
        *,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        process: ProcessConfig | Mapping[str, Any] | bool | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str | torch.device | None = None,
        lease_ttl_s: float = 120.0,
        name: str | None = None,
        shard: ShardConfig | None = None,
    ) -> None: ...

    def __init__(
        self,
        env_cls_or_factory: type[EnvT] | Callable[..., EnvT],
        *,
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        process: ProcessConfig | Mapping[str, Any] | bool | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str | torch.device | None = None,
        lease_ttl_s: float = 120.0,
        name: str | None = None,
        shard: ShardConfig | None = None,
    ) -> None:
        """Create an :class:`EnvServer` hosting a Python environment class or factory.

        Pass an integer ``num_envs`` for a single batched vector env or ``num_envs``
        independent session envs, or a sequence of positive integers (e.g.
        ``num_envs=[32, 32]``) to host multiple batched vector env instances in one
        server process. Total parallel environments is always ``num_envs`` (or
        ``sum(num_envs)``).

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
        manages_subprocesses = isinstance(env_cls_or_factory, type) and issubclass(
            env_cls_or_factory, BatchVectorEnv
        )
        parsed_process = ProcessConfig.parse(process, path="process")
        manifest = EnvManifest(
            name=name
            or _EnvInspector.sanitize_env_name(
                getattr(env_cls_or_factory, "__name__", None)
            ),
            mode=EnvMode.VECTOR if is_vector else EnvMode.SESSION,
            sandbox=sandbox.sandbox_name if sandbox is not None else None,
            process=parsed_process,
            manages_subprocesses=manages_subprocesses,
            loader=env_cls_or_factory,
        )
        self._init_from_manifest(
            manifest,
            env_factory=env_cls_or_factory,
            num_envs=num_envs,
            host=host,
            port=port,
            python=python,
            process=parsed_process,
            process_explicitly_disabled=process is False,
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
        num_envs: int | Sequence[int],
        host: str,
        port: int,
        python: str | Path | None,
        process: ProcessConfig | None,
        process_explicitly_disabled: bool = False,
        sandbox: Sandbox | None,
        dir: str | Path,
        warm_size: int,
        env_cfg: Any,
        cluster: Cluster | None,
        placement: PlacementStrategy | None,
        compression: CompressionCodec,
        device: str | torch.device | None,
        lease_ttl_s: float,
        shard: ShardConfig | None,
    ) -> None:
        env_sizes = self.normalize_env_sizes(manifest.mode, num_envs)
        if warm_size < 0:
            raise ValueError(f"Expected warm_size >= 0, got {warm_size}.")
        if lease_ttl_s <= 0:
            raise ValueError(f"Expected lease_ttl_s > 0, got {lease_ttl_s}.")
        resolved_python: str | None = None
        if python is not None:
            if not isinstance(python, (str, Path)) or not str(python).strip():
                raise ValueError(
                    f"Expected non-empty path string for python, got {python!r}."
                )
            resolved_python = str(python).strip()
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
        self._python: str | None = resolved_python
        self._process: ProcessConfig | None = process
        self._process_explicitly_disabled: bool = bool(process_explicitly_disabled)
        self._env_sizes: tuple[int, ...] = env_sizes
        self._num_envs: int = sum(env_sizes)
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

        self._sandbox_blueprint: Sandbox | None = (
            sandbox.clone()
            if sandbox is not None
            else SandboxRegistry.resolve(manifest)
        )
        self._sandbox_caps: SandboxCapabilities | None = None
        if self._sandbox_blueprint is not None:
            caps = type(self._sandbox_blueprint).probe()
            if not caps.available:
                raise RuntimeError(
                    f"Sandbox {self._sandbox_blueprint.sandbox_name!r} for "
                    f"{manifest.name!r} is unavailable: {caps.reason}"
                )
            self._sandbox_caps = caps

        if (
            self._process is not None
            and not self._manifest.manages_subprocesses
            and self._sandbox_blueprint is not None
        ):
            raise ValueError(
                f"Cannot combine process={self._process!r} with a per-lease Sandbox "
                f"({self._sandbox_blueprint.sandbox_name!r}) for {manifest.name!r}: "
                "ProcessEnv runs each Python env in a local child process whose boundary "
                "does not forward a live Sandbox handle."
            )
        if (
            env_factory is None
            and manifest.loader is None
            and self._sandbox_blueprint is None
        ):
            raise ValueError(
                f"Environment {manifest.name!r} declares neither a Python "
                "loader/factory nor a Sandbox."
            )

        self._is_vector_mode = manifest.mode is EnvMode.VECTOR
        self._capacity = len(env_sizes)

        self._http_server: HTTPServer | None = None
        self._isolated_proc: IsolatedVenvProcess | None = None
        self._external_url: str | None = None
        self._external_envs: list[dict[str, Any]] | None = None
        self._cluster_workers: Any = None
        self._cluster_envs: list[dict[str, Any]] | None = None

        self._envs: list[_HostedEnv] = []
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
        self._warm_refill_task: asyncio.Task[int] | None = None
        self._pending_teardowns: set[asyncio.Task[None]] = set()
        self._started = False
        self._closed = False

    @staticmethod
    def normalize_env_sizes(
        mode: EnvMode | str, num_envs: int | Sequence[int]
    ) -> tuple[int, ...]:
        """Normalize ``num_envs`` into per-instance environment counts.

        - In :attr:`EnvMode.VECTOR`: ``int`` ``n`` produces ``(n,)`` (one batched
          instance of ``n`` envs); a sequence ``[n0, n1, ...]`` produces
          ``(n0, n1, ...)`` (multiple batched instances).
        - In :attr:`EnvMode.SESSION`: ``int`` ``n`` produces ``(1,) * n`` (``n``
          single-env instances); a sequence must contain only ``1`` entries.
        """
        resolved_mode = mode if isinstance(mode, EnvMode) else EnvMode(mode)
        if isinstance(num_envs, bool):
            raise TypeError(
                f"Expected int or sequence of positive ints for num_envs, got {num_envs!r}."
            )
        if isinstance(num_envs, int):
            if num_envs <= 0:
                raise ValueError(f"Expected num_envs > 0, got {num_envs}.")
            if resolved_mode is EnvMode.VECTOR:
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
            if resolved_mode is EnvMode.SESSION and item != 1:
                raise ValueError(
                    f"Session-mode environments host 1 env per instance; expected all "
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
        process: ProcessConfig | Mapping[str, Any] | bool | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str | torch.device | None = None,
        lease_ttl_s: float = 120.0,
        shard: ShardConfig | None = None,
    ) -> EnvServer[Any]:
        """Create an :class:`EnvServer` directly from an :class:`EnvManifest`."""
        resolved_sb = SandboxRegistry.resolve(manifest, override=sandbox)
        resolved_process = (
            manifest.process
            if process is None
            else ProcessConfig.parse(process, path="process")
        )
        inst: EnvServer[Any] = cls.__new__(cls)
        inst._init_from_manifest(
            manifest,
            env_factory=None,
            num_envs=num_envs,
            host=host,
            port=port,
            python=python,
            process=resolved_process,
            process_explicitly_disabled=process is False,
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
        num_envs: int | Sequence[int] = 1,
        host: str = "127.0.0.1",
        port: int = 0,
        python: str | Path | None = None,
        process: ProcessConfig | Mapping[str, Any] | bool | None = None,
        sandbox: Sandbox | None = None,
        dir: str | Path = ".rlinf",
        warm_size: int = 0,
        env_cfg: Any = None,
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str | torch.device | None = None,
        lease_ttl_s: float = 120.0,
        shard: ShardConfig | None = None,
    ) -> EnvServer[Any]:
        """Create an :class:`EnvServer` by resolving ``name`` from registry or ``--dir``."""
        manifest = EnvRegistry.get(name, env_dir=dir)
        installed_sb = EnvRegistry.get_installed_sandbox(name, env_dir=dir)
        if sandbox is None and installed_sb and installed_sb != manifest.sandbox:
            manifest = replace(manifest, sandbox=installed_sb)
        return cls.from_manifest(
            manifest,
            num_envs=num_envs,
            host=host,
            port=port,
            python=python,
            process=process,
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
        cluster: Cluster | None = None,
        placement: PlacementStrategy | None = None,
        compression: CompressionCodec = "none",
        device: str | torch.device | None = None,
        lease_ttl_s: float = 120.0,
        overrides: Sequence[str] | None = None,
    ) -> EnvServer[Any]:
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
        total_num_envs = int(raw_total) if raw_total is not None else 1
        stage_num = int(slices["stage_num"])

        resolved_placement = placement
        shard_count = 1
        if cluster is not None:
            if resolved_placement is None and slices["has_env_placement"]:
                from rlinf.utils.placement import HybridComponentPlacement

                resolved_placement = HybridComponentPlacement(
                    _EnvInspector.to_cfg_obj(slices["cfg"]), cluster
                ).get_strategy("env")
            if resolved_placement is not None:
                shard_count = max(1, len(resolved_placement.get_placement(cluster)))
            else:
                shard_count = max(1, int(cluster.num_nodes))

        if manifest.mode is EnvMode.VECTOR:
            total_instances = shard_count * stage_num
            num_envs_per_stage = max(1, total_num_envs // total_instances)
            shard_num_envs: int | list[int] = (
                [num_envs_per_stage] * stage_num
                if stage_num > 1
                else num_envs_per_stage
            )
        else:
            envs_per_shard = max(stage_num, total_num_envs // shard_count)
            shard_num_envs = envs_per_shard
            total_instances = shard_count * envs_per_shard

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

        python_override = split_dict_mutable.get("python") or slices.get("env_python")
        raw_process = split_dict_mutable.get("process")
        if raw_process is None:
            raw_process = slices.get("env_process")
        process_override: ProcessConfig | bool | None
        if raw_process is None:
            process_override = None
        elif raw_process is False:
            process_override = False
        else:
            process_override = ProcessConfig.parse(
                raw_process, path=f"env.{split}.process"
            )
        split_env_cfg = _EnvInspector.to_cfg_obj(split_dict_mutable)
        return cls.from_name(
            env_name,
            num_envs=shard_num_envs,
            host=host,
            port=port,
            python=python_override,
            process=process_override,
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
                total_num_processes=total_instances,
                wrapper_cfg=wrapper_cfg or None,
            ),
        )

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
        if self._python is not None:
            py_exec = resolve_python_executable(self._python)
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
        if self._cluster_envs is not None:
            return list(self._cluster_envs)
        if self._external_envs is not None:
            return [dict(item) for item in self._external_envs]
        return [
            {
                "env_index": entry.env_index,
                "global_index": entry.env_index,
                "num_envs": entry.num_envs,
                "seed_offset": entry.seed_offset,
                "total_num_processes": entry.total_num_processes,
            }
            for entry in self._envs
        ]

    def client(
        self,
        *,
        env_index: int | None = None,
        transport: TransportMode = "auto",
        timeout_s: float | None = 120.0,
    ) -> EnvClient[EnvT]:
        """Return an :class:`EnvClient` connected directly to this server."""
        from .client import EnvClient

        return EnvClient(
            self.url,
            env_index=env_index,
            transport=transport,
            compression=self._compression,
            device=self._device,
            timeout_s=timeout_s,
        )

    @property
    def _child_proc(self) -> Any:
        return self._isolated_proc.proc if self._isolated_proc is not None else None

    def _resolve_factory(self) -> Callable[..., Any] | None:
        if self._env_factory is not None:
            return self._env_factory
        if self._manifest.loader is not None:
            self._env_factory = self._manifest.resolve_env_cls(self._env_cfg)
            return self._env_factory
        return None

    async def _create_sandbox_instance(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
        base_workdir: Path | None = None,
    ) -> Sandbox:
        assert self._sandbox_blueprint is not None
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

    @property
    def _sandbox_requires_task_start(self) -> bool:
        return (
            self._sandbox_blueprint is not None
            and self._sandbox_blueprint.requires_task_start(self._manifest)
        )

    async def _acquire_sandbox(
        self,
        *,
        lease_id: str,
        task: dict[str, Any] | None = None,
    ) -> Sandbox:
        if not self._sandbox_requires_task_start:
            while self._warm_sandboxes:
                sb = self._warm_sandboxes.pop()
                if await sb.health():
                    return sb
                with contextlib.suppress(Exception):
                    await sb.close()
        return await self._create_sandbox_instance(lease_id=lease_id, task=task)

    async def _fill_warm_pool(self, target: int) -> int:
        if (
            self._sandbox_blueprint is None
            or self._is_vector_mode
            or self._resolve_factory() is not None
            or self._sandbox_requires_task_start
        ):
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

    def _schedule_warm_refill(self) -> None:
        """Replenish standby warm sandboxes in the background when a non-recyclable one closes."""
        if (
            self._closed
            or self._sandbox_blueprint is None
            or self._warm_size <= 0
            or self._is_vector_mode
            or self._resolve_factory() is not None
            or self._sandbox_requires_task_start
        ):
            return
        if self._warm_refill_task is not None and not self._warm_refill_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._warm_refill_task = loop.create_task(self._fill_warm_pool(self._warm_size))

    @staticmethod
    async def _await_or_interrupt(awaitable: Any) -> Any:
        """Await an env coroutine, mapping cooperative-stop KeyboardInterrupt to HTTP 499."""
        try:
            return await awaitable
        except KeyboardInterrupt as exc:
            raise RPCError(
                STOPPED_HTTP_STATUS,
                str(exc) or "Environment operation interrupted by cooperative stop.",
            ) from None

    @staticmethod
    async def _invoke_env_hook(
        entry: _HostedEnv,
        env_obj: Any,
        method_name: str,
        *args: Any,
        out_of_band: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Invoke a sync or async lifecycle hook on ``env_obj``."""
        fn = _EnvInspector.resolve_method(env_obj, method_name)
        if not callable(fn):
            return None
        if inspect.iscoroutinefunction(fn):
            return await EnvServer._await_or_interrupt(fn(*args, **kwargs))
        if out_of_band:
            return await asyncio.to_thread(fn, *args, **kwargs)
        result = await entry.run_sync(fn, *args, **kwargs)
        if inspect.isawaitable(result):
            return await EnvServer._await_or_interrupt(result)
        return result

    async def _close_uncommitted_runtime(
        self,
        entry: _HostedEnv,
        *,
        env_obj: Any | None,
        sandbox: Sandbox | None,
    ) -> None:
        """Close newly constructed env/sandbox objects not committed to ``entry``."""
        if env_obj is not None:
            with contextlib.suppress(Exception):
                await self._invoke_env_hook(entry, env_obj, "close")
        if sandbox is not None:
            with contextlib.suppress(Exception):
                await sandbox.close()

    def _resolve_effective_process(
        self, factory: Callable[..., Any] | None
    ) -> tuple[ProcessConfig | None, bool]:
        """Resolve ``(process_env_cfg, manages_subprocesses)`` without double-nesting."""
        manages_subprocesses = self._manifest.manages_subprocesses or (
            isinstance(factory, type) and issubclass(factory, BatchVectorEnv)
        )
        if manages_subprocesses:
            return None, True
        effective = self._process
        enable_offload = bool(
            _EnvInspector.cfg_get(self._env_cfg, "enable_offload", False)
        )
        if (
            enable_offload
            and self._sandbox_blueprint is None
            and _EnvInspector.supports_state_offload(factory)
        ):
            if self._process_explicitly_disabled:
                raise ValueError(
                    f"Cannot combine process=False with enable_offload=True for "
                    f"{self._manifest.name!r}: state-snapshot offload requires a "
                    "respawnable ProcessEnv child process."
                )
            if effective is None:
                effective = ProcessConfig(
                    offload=OffloadMode.PROCESS_RESPAWN,
                    rpc_timeout_s=120.0,
                    daemon=False,
                )
            elif effective.offload is OffloadMode.NONE:
                effective = replace(
                    effective,
                    offload=OffloadMode.PROCESS_RESPAWN,
                    rpc_timeout_s=(
                        effective.rpc_timeout_s
                        if effective.rpc_timeout_s is not None
                        else 120.0
                    ),
                    daemon=False,
                )
        return effective, False

    async def _prepare_env_runtime(
        self,
        entry: _HostedEnv,
        *,
        task: dict[str, Any] | None = None,
        existing_env: Any | None = None,
        existing_sandbox: Sandbox | None = None,
    ) -> tuple[Any | None, Sandbox | None, bool, bool]:
        """Construct missing env/sandbox into local values without mutating ``entry``.

        Returns ``(env_obj, sandbox_obj, created_env, created_sandbox)``.
        """
        factory = self._resolve_factory()
        if factory is not None:
            if existing_env is not None:
                return existing_env, existing_sandbox, False, False
            sb: Sandbox | None = existing_sandbox
            created_sb = False
            if sb is None and self._sandbox_blueprint is not None:
                sb = await self._acquire_sandbox(
                    lease_id=f"env-{entry.env_index}-{uuid.uuid4().hex[:8]}",
                    task=task,
                )
                created_sb = True
            try:
                effective_process, manages_subprocesses = (
                    self._resolve_effective_process(factory)
                )
                if manages_subprocesses and self._process is not None:
                    effective_env_cfg = _EnvInspector.with_process_cfg(
                        self._env_cfg, self._process
                    )
                elif manages_subprocesses and self._process_explicitly_disabled:
                    effective_env_cfg = _EnvInspector.with_process_cfg(
                        self._env_cfg, None, strip=True
                    )
                else:
                    effective_env_cfg = self._env_cfg
                raw_build_fn = functools.partial(
                    _build_hosted_env_instance,
                    factory,
                    is_vector_mode=self._is_vector_mode,
                    env_cfg=effective_env_cfg,
                    num_envs=entry.num_envs,
                    seed_offset=entry.seed_offset,
                    total_num_processes=entry.total_num_processes,
                    worker_info=self._worker_info,
                    sandbox=sb,
                    process=self._process if manages_subprocesses else None,
                )
                if effective_process is not None:
                    raw_env: Any = await entry.run_sync(
                        ProcessEnv,
                        raw_build_fn,
                        process=effective_process,
                        default_num_envs=entry.num_envs,
                        cfg=effective_env_cfg,
                    )
                else:
                    raw_env = await entry.run_sync(raw_build_fn)
                # Server-side wrappers (InsertDelay, RecordVideo, CollectEpisode)
                # stay outside ProcessEnv so buffered frames, delays, and episode
                # records survive child offload/respawn cycles.
                try:
                    env_obj = await entry.run_sync(
                        _EnvInspector.apply_wrappers,
                        raw_env,
                        wrapper_cfg=self._wrapper_cfg,
                        num_envs=entry.num_envs,
                    )
                except BaseException:
                    with contextlib.suppress(Exception):
                        await self._invoke_env_hook(entry, raw_env, "close")
                    raise
            except BaseException:
                if created_sb and sb is not None:
                    with contextlib.suppress(Exception):
                        await sb.close()
                raise
            return env_obj, sb, True, created_sb

        if existing_sandbox is not None:
            return None, existing_sandbox, False, False
        sb = await self._acquire_sandbox(
            lease_id=f"env-{entry.env_index}-{uuid.uuid4().hex[:8]}",
            task=task,
        )
        return None, sb, False, True

    def _commit_env_runtime_locked(
        self,
        entry: _HostedEnv,
        *,
        env_obj: Any | None = None,
        set_env: bool = False,
        sandbox: Sandbox | None = None,
        set_sandbox: bool = False,
        sandbox_task: dict[str, Any] | None = None,
        update_meta: bool = True,
    ) -> tuple[Any | None, Sandbox | None]:
        """Atomically swap ``entry``'s env/sandbox under ``_lease_lock`` and return displaced objects."""
        displaced_env: Any | None = None
        displaced_sb: Sandbox | None = None
        if set_env:
            if entry.env is not None and entry.env is not env_obj:
                displaced_env = entry.env
            entry.env = env_obj
            if env_obj is not None:
                self._allowed_methods.update(_EnvInspector.collect_methods(env_obj))
                if update_meta:
                    entry_meta = _EnvInspector.extract_static_meta(
                        env_obj,
                        default_num_envs=entry.num_envs,
                        env_cfg=self._env_cfg,
                        factory=self._resolve_factory(),
                    )
                    entry.num_envs = int(entry_meta["num_envs"])
                    self._env_sizes = tuple(e.num_envs for e in self._envs)
                    self._num_envs = sum(self._env_sizes)
                    self._meta = {
                        **entry_meta,
                        "num_envs": self._num_envs,
                        "device": entry_meta["device"]
                        or (str(self._device) if self._device is not None else None),
                    }
        if set_sandbox:
            if entry.sandbox is not None and entry.sandbox is not sandbox:
                displaced_sb = entry.sandbox
            entry.sandbox = sandbox
            entry.sandbox_task = (
                dict(sandbox_task) if (sandbox is not None and sandbox_task) else None
            )
        return displaced_env, displaced_sb

    async def _ensure_env_instance(
        self,
        entry: _HostedEnv,
        *,
        task: dict[str, Any] | None = None,
    ) -> None:
        """Create and attach the Python env or sandbox backing ``entry`` (startup path)."""
        try:
            env_obj, sb, created_env, created_sb = await self._prepare_env_runtime(
                entry,
                task=task,
                existing_env=entry.env,
                existing_sandbox=entry.sandbox,
            )
        except BaseException:
            entry.shutdown_executor()
            raise
        self._commit_env_runtime_locked(
            entry,
            env_obj=env_obj,
            set_env=created_env and env_obj is not None,
            sandbox=sb,
            set_sandbox=created_sb and sb is not None,
            sandbox_task=task,
        )

    def _detach_env_locked(
        self,
        entry: _HostedEnv,
        *,
        close_env: bool,
        hold_physical: bool,
        allow_recycle: bool,
        release_env: bool = False,
    ) -> _EnvTeardown | None:
        """Detach ``entry`` ownership and resources synchronously under ``_lease_lock``.

        Marks ``entry.releasing = True`` whenever async teardown work is returned so
        no new lease can claim the instance until :meth:`_run_env_teardown` finishes.
        """
        was_forked = entry.is_forked
        entry.owner_lease_id = None
        entry.step_count = 0
        entry.last_options = None
        entry.sandbox_task = None
        entry.is_forked = False

        env_to_hold = (
            entry.env
            if (
                hold_physical
                and entry.env is not None
                and _EnvInspector.is_physical(entry.env)
            )
            else None
        )
        env_to_release = (
            entry.env
            if (
                release_env
                and not close_env
                and entry.env is not None
                and _EnvInspector.has_custom_on_release(entry.env)
            )
            else None
        )
        env_to_close = entry.env if close_env else None
        if close_env:
            entry.env = None
        sb = entry.sandbox
        entry.sandbox = None
        can_recycle = (
            allow_recycle and not was_forked and not self._sandbox_requires_task_start
        )
        if (
            env_to_hold is None
            and env_to_release is None
            and env_to_close is None
            and sb is None
        ):
            return None
        entry.releasing = True
        return _EnvTeardown(
            entry=entry,
            env_to_hold=env_to_hold,
            env_to_release=env_to_release,
            env_to_close=env_to_close,
            sandbox=sb,
            can_recycle=can_recycle,
        )

    def _detach_lease_locked(self, lease_id: str) -> tuple[int, list[_EnvTeardown]]:
        """Detach ``lease_id`` and its hosted env resources synchronously under ``_lease_lock``."""
        record = self._leases.pop(lease_id, None)
        if record is None:
            return 0, []
        released = 0
        work: list[_EnvTeardown] = []
        for idx in record.env_indices:
            entry = self._envs[idx]
            if entry.owner_lease_id != lease_id:
                continue
            released += 1
            should_close_env = not self._is_vector_mode and (
                entry.sandbox is not None or entry.is_forked
            )
            td = self._detach_env_locked(
                entry,
                close_env=should_close_env,
                hold_physical=True,
                allow_recycle=True,
                release_env=not should_close_env,
            )
            if td is not None:
                work.append(td)
        return released, work

    async def _run_env_teardown(
        self,
        td: _EnvTeardown,
        *,
        collect_errors: list[BaseException] | None = None,
    ) -> None:
        """Run detached env teardown outside ``_lease_lock``, then clear ``releasing``."""
        try:
            if td.env_to_hold is not None:
                # Run out-of-band so a wedged step()/reset() on entry.executor
                # never blocks physical hold() or unrelated instances.
                with contextlib.suppress(Exception):
                    await self._invoke_env_hook(
                        td.entry, td.env_to_hold, "hold", out_of_band=True
                    )
            if td.env_to_release is not None:
                # Drain any active RPC on this slot before running warm-slot cleanup.
                await td.entry.wait_inflight_idle()
                if not self._closed:
                    try:
                        await self._invoke_env_hook(
                            td.entry, td.env_to_release, "on_release"
                        )
                    except Exception:
                        logger.warning(
                            "EnvServer(%s) env[%d].on_release() failed",
                            self.name,
                            td.entry.env_index,
                            exc_info=True,
                        )
            if td.env_to_close is not None:
                proc_env = _EnvInspector.find_process_env(td.env_to_close)
                if proc_env is None:
                    await td.entry.wait_inflight_idle(timeout_s=5.0)
                    try:
                        await self._invoke_env_hook(td.entry, td.env_to_close, "close")
                    except BaseException as exc:
                        if collect_errors is not None:
                            collect_errors.append(exc)
                elif td.env_to_close is proc_env:
                    try:
                        await self._invoke_env_hook(
                            td.entry, proc_env, "close", out_of_band=True
                        )
                    except BaseException as exc:
                        if collect_errors is not None:
                            collect_errors.append(exc)
                else:
                    # Outer wrappers (RecordVideo/CollectEpisode) wrap ProcessEnv:
                    # terminate the child out-of-band first to unblock any hung call,
                    # then drain entry.executor before flushing/closing wrappers.
                    try:
                        await self._invoke_env_hook(
                            td.entry, proc_env, "close", out_of_band=True
                        )
                    except BaseException as exc:
                        if collect_errors is not None:
                            collect_errors.append(exc)
                    await td.entry.wait_inflight_idle(timeout_s=5.0)
                    try:
                        await self._invoke_env_hook(td.entry, td.env_to_close, "close")
                    except BaseException as exc:
                        if collect_errors is not None:
                            collect_errors.append(exc)
            if td.sandbox is not None:
                await td.entry.wait_inflight_idle(timeout_s=5.0)
                recycled = False
                if (
                    td.can_recycle
                    and td.sandbox.is_recyclable()
                    and not self._closed
                    and len(self._warm_sandboxes) < self._warm_size
                    and await td.sandbox.health()
                ):
                    try:
                        await td.sandbox.reset()
                        if self._lease_lock is not None:
                            async with self._lease_lock:
                                if (
                                    not self._closed
                                    and len(self._warm_sandboxes) < self._warm_size
                                ):
                                    self._warm_sandboxes.append(td.sandbox)
                                    recycled = True
                        elif (
                            not self._closed
                            and len(self._warm_sandboxes) < self._warm_size
                        ):
                            self._warm_sandboxes.append(td.sandbox)
                            recycled = True
                    except Exception:
                        recycled = False
                if not recycled:
                    try:
                        await td.sandbox.close()
                    except BaseException as exc:
                        if collect_errors is not None:
                            collect_errors.append(exc)
                    if td.can_recycle and not self._closed and self._warm_size > 0:
                        self._schedule_warm_refill()
        finally:
            if self._lease_lock is not None:
                async with self._lease_lock:
                    td.entry.releasing = False
            else:
                td.entry.releasing = False

    def _spawn_teardown_task(
        self,
        td: _EnvTeardown,
        *,
        collect_errors: list[BaseException] | None = None,
    ) -> asyncio.Task[None]:
        """Run ``_run_env_teardown`` in a tracked task shielded from caller cancellation."""
        task: asyncio.Task[None] = asyncio.create_task(
            self._run_env_teardown(td, collect_errors=collect_errors)
        )
        self._pending_teardowns.add(task)
        task.add_done_callback(self._pending_teardowns.discard)
        return task

    async def _finalize_detached_envs(self, work: list[_EnvTeardown]) -> None:
        """Complete async teardown for all detached envs concurrently outside ``_lease_lock``."""
        if not work:
            return
        tasks = [self._spawn_teardown_task(td) for td in work]
        await asyncio.gather(*(asyncio.shield(t) for t in tasks))

    async def _reap_expired_leases_loop(self) -> None:
        interval = max(0.2, min(5.0, self._lease_ttl_s / 3.0))
        while not self._closed:
            await asyncio.sleep(interval)
            if self._lease_lock is None:
                continue
            now = time.monotonic()
            reap_work: list[_EnvTeardown] = []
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
                for td in reap_work:
                    self._spawn_teardown_task(td)

    def _resolve_owned_lease_locked(
        self, lease_id: str, env_index: int | None
    ) -> tuple[_LeaseRecord, list[_HostedEnv]]:
        rec = self._leases.get(lease_id)
        if rec is None:
            if env_index is not None and 0 <= env_index < len(self._envs):
                entry = self._envs[env_index]
                if entry.env is None and entry.sandbox is None:
                    raise RPCError(
                        404,
                        f"Environment index {env_index} is not initialized; call reset() first.",
                    )
                if entry.is_free:
                    self._lease_gen += 1
                    entry.owner_lease_id = lease_id
                    rec = _LeaseRecord(
                        lease_id=lease_id,
                        env_indices=[env_index],
                        generation=self._lease_gen,
                    )
                    self._leases[lease_id] = rec
                else:
                    raise RPCError(
                        409,
                        f"Environment index {env_index} is currently owned by another active lease.",
                    )
            else:
                raise RPCError(
                    404,
                    f"Lease {lease_id!r} is not active; call reset() first.",
                )
        rec.last_heartbeat = time.monotonic()
        if env_index is not None:
            if env_index not in rec.env_indices:
                raise RPCError(
                    409,
                    f"Lease {lease_id!r} does not own environment index {env_index}.",
                )
            return rec, [self._envs[env_index]]
        return rec, [self._envs[idx] for idx in rec.env_indices]

    def _resolve_owned_envs_locked(
        self, lease_id: str, env_index: int | None
    ) -> list[_HostedEnv]:
        _, entries = self._resolve_owned_lease_locked(lease_id, env_index)
        return entries

    def _resolve_and_begin_inflight_locked(
        self, lease_id: str, env_index: int | None
    ) -> tuple[_LeaseRecord, list[_HostedEnv]]:
        """Validate lease ownership and mark all resolved entries in-flight atomically."""
        rec, entries = self._resolve_owned_lease_locked(lease_id, env_index)
        for entry in entries:
            entry.begin_inflight()
        return rec, entries

    async def _call_env_reset(
        self,
        entry: _HostedEnv,
        *,
        seed: Any,
        options: Any,
        env_ids: Any,
        is_start: bool | None,
        extra_kwargs: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        if entry.env is not None:
            reset_fn = entry.env.reset
            call_kw = _EnvInspector.filter_reset_kwargs(
                reset_fn,
                seed=seed,
                options=options,
                env_ids=env_ids,
                extra_kwargs=extra_kwargs,
            )
            if inspect.iscoroutinefunction(reset_fn):
                if is_start is not None:
                    entry.env.is_start = bool(is_start)
                res = await self._await_or_interrupt(reset_fn(**call_kw))
            else:

                def _do_reset() -> Any:
                    if is_start is not None:
                        entry.env.is_start = bool(is_start)
                    return reset_fn(**call_kw)

                res = await entry.run_sync(_do_reset)
            entry.step_count = 0
            entry.last_options = dict(options) if isinstance(options, Mapping) else None
            if isinstance(res, tuple) and len(res) == 2:
                return res[0], res[1]
            return res, {}

        if entry.sandbox is None:
            raise RPCError(
                400,
                f"Environment index {entry.env_index} is not initialized; call reset() first.",
            )
        await entry.sandbox.reset()
        entry.step_count = 0
        entry.last_options = dict(options) if isinstance(options, Mapping) else None
        instruction = (
            options.get("instruction")
            if isinstance(options, Mapping) and "instruction" in options
            else None
        )
        return instruction, {"workdir": str(entry.sandbox.workdir or "")}

    async def _call_env_step(self, entry: _HostedEnv, action: Any) -> Any:
        if entry.env is not None:
            if inspect.iscoroutinefunction(entry.env.step):
                res = await self._await_or_interrupt(entry.env.step(action))
            else:
                res = await entry.run_sync(entry.env.step, action)
            entry.step_count += 1
            return res

        if entry.sandbox is None:
            raise RPCError(
                400,
                f"Environment index {entry.env_index} is not initialized; call reset() first.",
            )
        if isinstance(action, Mapping) and "command" in action:
            cmd = action["command"]
            timeout_s = float(action.get("timeout_s", 30.0))
            exec_res = await entry.sandbox.exec(cmd, timeout_s=timeout_s)
        elif isinstance(action, (str, list, tuple)):
            exec_res = await entry.sandbox.exec(action)
        else:
            raise RPCError(
                400,
                f"Sandbox step() expects a command string, argv list, or "
                f"{{'command': ...}}, got {action!r}.",
            )
        entry.step_count += 1
        return (
            exec_res.stdout,
            0.0,
            False,
            exec_res.timed_out,
            exec_res.to_dict(),
        )

    def _effective_env_cfg(self, env_obj: Any) -> Any:
        if self._env_cfg is not None:
            return self._env_cfg
        for target in _EnvInspector.walk_chain(env_obj):
            found, cfg_val = _EnvInspector._own_attr(target, "cfg")
            if found and cfg_val is not None:
                return cfg_val
        return None

    async def _prepare_entry_actions(
        self,
        entry: _HostedEnv,
        raw_actions: Any,
        raw_context: Mapping[str, Any] | ActionContext,
    ) -> Any:
        """Adapt policy chunk actions using the hosted environment's ``prepare_actions``."""
        if entry.env is None:
            raise RPCError(
                400,
                f"Environment index {entry.env_index} has no Python env instance.",
            )
        ctx = (
            raw_context
            if isinstance(raw_context, ActionContext)
            else ActionContext.from_dict(
                raw_context, env_cfg=self._effective_env_cfg(entry.env)
            )
        )
        if ctx.env_cfg is None:
            effective_cfg = self._effective_env_cfg(entry.env)
            if effective_cfg is not None:
                ctx = replace(ctx, env_cfg=effective_cfg)
        prepare_fn = _EnvInspector.resolve_method(entry.env, "prepare_actions")
        if callable(prepare_fn):
            if inspect.iscoroutinefunction(prepare_fn):
                return await self._await_or_interrupt(prepare_fn(raw_actions, ctx))
            result = await entry.run_sync(prepare_fn, raw_actions, ctx)
            if inspect.isawaitable(result):
                return await self._await_or_interrupt(result)
            return result
        return ActionContext.to_numpy(raw_actions)

    async def _handle_health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "env_name": self._manifest.name,
            "mode": self._manifest.mode.value,
            "num_envs": self._num_envs,
            "env_sizes": list(self._env_sizes),
            "capacity": self._capacity,
            "active_envs": sum(1 for e in self._envs if e.is_active),
            "warm_count": len(self._warm_sandboxes),
            "envs": self.env_descriptors(),
            "methods": sorted(self._allowed_methods),
            "meta": dict(self._meta),
            "phase": self._phase.value,
        }

    async def _handle_state(self) -> dict[str, Any]:
        active = next(
            (e for e in self._envs if e.is_active),
            self._envs[0] if self._envs else None,
        )
        return {
            "episode_id": (active.owner_lease_id or "") if active else "",
            "env_name": self._manifest.name,
            "step_count": active.step_count if active else 0,
            "active_envs": sum(1 for e in self._envs if e.is_active),
        }

    async def _handle_reset(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        # OpenEnv JSON clients omit lease_id; bind them to the default OpenEnv lease.
        is_openenv = "lease_id" not in body
        lease_id = str(body.get("lease_id") or self._OPENENV_DEFAULT_LEASE)
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
            if env_index < 0 or env_index >= len(self._envs):
                raise RPCError(
                    400,
                    f"env_index {env_index} out of range [0, {len(self._envs)}).",
                )
        batch_size = body.get("batch_size")
        if batch_size is not None:
            batch_size = int(batch_size)
            if batch_size <= 0 or batch_size > len(self._envs):
                raise RPCError(
                    400,
                    f"Requested batch_size={batch_size} exceeds server capacity {len(self._envs)}.",
                )
            if env_index is not None and batch_size != 1:
                raise RPCError(
                    400,
                    "Cannot combine explicit env_index with batch_size > 1.",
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
            resize_work: list[_EnvTeardown] = []
            async with self._lease_lock:
                existing = self._leases.get(lease_id)
                if existing is not None:
                    if env_index is not None and existing.env_indices != [env_index]:
                        raise RPCError(
                            409,
                            f"Lease {lease_id!r} already owns environments "
                            f"{existing.env_indices}, cannot switch to {env_index}.",
                        )
                    if (
                        batch_size is not None
                        and len(existing.env_indices) != batch_size
                    ):
                        free_ids_now = [e.env_index for e in self._envs if e.is_free]
                        if len(free_ids_now) + len(existing.env_indices) < batch_size:
                            raise RPCError(
                                409,
                                f"Cannot resize lease to {batch_size} env(s): only "
                                f"{len(free_ids_now) + len(existing.env_indices)} of "
                                f"{len(self._envs)} would be available.",
                            )
                        _, resize_work = self._detach_lease_locked(lease_id)
                        existing = None
                if not resize_work:
                    if existing is None:
                        if env_index is not None:
                            target_entry = self._envs[env_index]
                            if (
                                not target_entry.is_free
                                and target_entry.owner_lease_id != lease_id
                            ):
                                raise RPCError(
                                    409,
                                    f"Environment index {env_index} is already leased by another client.",
                                )
                            chosen_ids = [env_index]
                        else:
                            needed = batch_size if batch_size is not None else 1
                            free_ids = [e.env_index for e in self._envs if e.is_free]
                            if len(free_ids) < needed:
                                raise RPCError(
                                    409,
                                    f"Requested {needed} env(s) but only {len(free_ids)} of "
                                    f"{len(self._envs)} are free.",
                                )
                            chosen_ids = free_ids[:needed]

                        for idx in chosen_ids:
                            self._envs[idx].owner_lease_id = lease_id
                        newly_claimed = list(chosen_ids)
                        created_lease = True
                        self._lease_gen += 1
                        existing = _LeaseRecord(
                            lease_id=lease_id,
                            env_indices=chosen_ids,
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
                        elif len(existing.env_indices) == 1:
                            existing.is_batch = False
                    lease_gen = existing.generation
                    target_envs = [self._envs[idx] for idx in existing.env_indices]
                    is_batch_lease = existing.is_batch
                    for entry in target_envs:
                        entry.begin_inflight()
                    break
            await self._finalize_detached_envs(resize_work)

        inflight_entries = list(target_envs)

        def _release_inflight() -> None:
            while inflight_entries:
                inflight_entries.pop().end_inflight()

        try:
            # Serialize runtime preparation per env instance outside _lease_lock so
            # concurrent reset() calls on the same lease never double-instantiate or
            # leak an env/sandbox, and replace sandboxes when task options change.
            req_task = task_dict or {}
            for entry in target_envs:
                async with entry.init_lock:
                    async with self._lease_lock:
                        cur = self._leases.get(lease_id)
                        if (
                            cur is None
                            or cur.generation != lease_gen
                            or entry.owner_lease_id != lease_id
                        ):
                            raise RPCError(
                                409,
                                f"Lease {lease_id!r} was cancelled or expired during reset.",
                            )
                        existing_env = entry.env
                        existing_sb = entry.sandbox
                        existing_sb_task = entry.sandbox_task

                    replace_sb = existing_sb is not None and (
                        (
                            self._sandbox_requires_task_start
                            and (existing_sb_task or {}) != req_task
                        )
                        or not existing_sb.is_recyclable()
                    )
                    (
                        env_obj,
                        sb_obj,
                        created_env,
                        created_sb,
                    ) = await self._prepare_env_runtime(
                        entry,
                        task=task_dict,
                        existing_env=None if replace_sb else existing_env,
                        existing_sandbox=None if replace_sb else existing_sb,
                    )
                    if created_env or created_sb:
                        displaced_env: Any | None = None
                        displaced_sb: Sandbox | None = None
                        async with self._lease_lock:
                            cur = self._leases.get(lease_id)
                            still_valid = (
                                cur is not None
                                and cur.generation == lease_gen
                                and entry.owner_lease_id == lease_id
                            )
                            if still_valid:
                                displaced_env, displaced_sb = (
                                    self._commit_env_runtime_locked(
                                        entry,
                                        env_obj=env_obj,
                                        set_env=created_env and env_obj is not None,
                                        sandbox=sb_obj,
                                        set_sandbox=created_sb and sb_obj is not None,
                                        sandbox_task=task_dict,
                                    )
                                )
                        if displaced_env is not None or displaced_sb is not None:
                            await self._close_uncommitted_runtime(
                                entry,
                                env_obj=displaced_env,
                                sandbox=displaced_sb,
                            )
                            if (
                                displaced_sb is not None
                                and not self._closed
                                and self._warm_size > 0
                            ):
                                self._schedule_warm_refill()
                        if not still_valid:
                            await self._close_uncommitted_runtime(
                                entry,
                                env_obj=env_obj if created_env else None,
                                sandbox=sb_obj if created_sb else None,
                            )
                            raise RPCError(
                                409,
                                f"Lease {lease_id!r} was cancelled or expired during reset.",
                            )

            if is_batch_lease or len(target_envs) > 1:
                reset_tasks = [
                    asyncio.create_task(
                        self._call_env_reset(
                            e,
                            seed=(seed + idx if isinstance(seed, int) else seed),
                            options=options,
                            env_ids=env_ids,
                            is_start=is_start,
                            extra_kwargs=extra_kwargs,
                        )
                    )
                    for idx, e in enumerate(target_envs)
                ]
                try:
                    results = await asyncio.gather(*reset_tasks)
                except BaseException:
                    for task in reset_tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*reset_tasks, return_exceptions=True)
                    raise
                obs = [r[0] for r in results]
                info = [r[1] for r in results]
                endpoints: dict[str, str] = {}
            else:
                obs, info = await self._call_env_reset(
                    target_envs[0],
                    seed=seed,
                    options=options,
                    env_ids=env_ids,
                    is_start=is_start,
                    extra_kwargs=extra_kwargs,
                )
                endpoints = (
                    dict(target_envs[0].sandbox.endpoints)
                    if target_envs[0].sandbox is not None
                    else {}
                )

            # Re-verify lease ownership while still holding inflight references so
            # any concurrent revocation teardown waits until this reset unwinds.
            async with self._lease_lock:
                current = self._leases.get(lease_id)
                if (
                    current is None
                    or current.generation != lease_gen
                    or any(e.owner_lease_id != lease_id for e in target_envs)
                ):
                    raise RPCError(
                        409,
                        f"Lease {lease_id!r} was cancelled or expired during reset.",
                    )
                current.last_heartbeat = time.monotonic()
        except BaseException:
            # Release inflight counts before rollback teardown awaits wait_inflight_idle().
            _release_inflight()
            if created_lease and newly_claimed:
                rb_work: list[_EnvTeardown] = []
                async with self._lease_lock:
                    cur = self._leases.get(lease_id)
                    if cur is not None and cur.generation == lease_gen:
                        _, rb_work = self._detach_lease_locked(lease_id)
                if rb_work:
                    await self._finalize_detached_envs(rb_work)
            raise
        finally:
            _release_inflight()

        reply_meta = {
            **self._meta,
            "num_envs": sum(e.num_envs for e in target_envs),
        }
        reply: dict[str, Any] = {
            "obs": obs,
            "info": info,
            "lease_id": lease_id,
            "env_index": target_envs[0].env_index,
            "env_indices": [e.env_index for e in target_envs],
            "endpoints": endpoints,
            "methods": sorted(self._allowed_methods),
            "meta": reply_meta,
        }
        if is_openenv:
            reply["observation"] = obs
        return reply

    async def _handle_step(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {"action": payload}
        is_openenv = "lease_id" not in body
        lease_id = str(body.get("lease_id") or self._OPENENV_DEFAULT_LEASE)
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
        action = body["action"] if "action" in body else body

        assert self._lease_lock is not None
        async with self._lease_lock:
            rec, entries = self._resolve_and_begin_inflight_locked(lease_id, env_index)
            is_batch = rec.is_batch or len(entries) > 1

        try:
            if not is_batch:
                result = await self._call_env_step(entries[0], action)
            else:
                if (
                    not isinstance(action, Sequence)
                    or isinstance(action, (str, bytes, bytearray))
                    or len(action) != len(entries)
                ):
                    raise RPCError(
                        400,
                        f"Expected sequence of {len(entries)} actions for batched lease, "
                        f"got {type(action).__name__}.",
                    )
                step_tasks = [
                    asyncio.create_task(self._call_env_step(e, act))
                    for e, act in zip(entries, action)
                ]
                try:
                    per_env = await asyncio.gather(*step_tasks)
                except BaseException:
                    for task in step_tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*step_tasks, return_exceptions=True)
                    raise
                if all(isinstance(r, tuple) and len(r) == 5 for r in per_env):
                    result = (
                        [r[0] for r in per_env],
                        [r[1] for r in per_env],
                        [r[2] for r in per_env],
                        [r[3] for r in per_env],
                        [r[4] for r in per_env],
                    )
                else:
                    result = list(per_env)
        finally:
            for entry in entries:
                entry.end_inflight()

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

    async def _handle_prepare_actions(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or self._OPENENV_DEFAULT_LEASE)
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
        raw_actions = body.get("actions")
        raw_context = body.get("action_context")
        if raw_context is None:
            raise RPCError(400, "Missing 'action_context' in /prepare_actions request.")

        assert self._lease_lock is not None
        async with self._lease_lock:
            _, entries = self._resolve_and_begin_inflight_locked(lease_id, env_index)
        try:
            entry = entries[0]
            prepared = await self._prepare_entry_actions(
                entry, raw_actions, raw_context
            )
            return {"actions": prepared}
        finally:
            for e in entries:
                e.end_inflight()

    async def _handle_chunk_step(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or self._OPENENV_DEFAULT_LEASE)
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
        actions = body.get("actions")
        raw_context = body.get("action_context")

        assert self._lease_lock is not None
        async with self._lease_lock:
            _, entries = self._resolve_and_begin_inflight_locked(lease_id, env_index)
        try:
            entry = entries[0]
            if entry.env is None:
                raise RPCError(
                    400,
                    f"Environment {self.name!r} does not implement chunk_step().",
                )
            if raw_context is not None:
                if isinstance(actions, Mapping) and "raw_actions" in actions:
                    prepared = await self._prepare_entry_actions(
                        entry, actions["raw_actions"], raw_context
                    )
                    actions = {**actions, "actions": prepared}
                else:
                    actions = await self._prepare_entry_actions(
                        entry, actions, raw_context
                    )
            chunk_fn = _EnvInspector.resolve_method(entry.env, "chunk_step")
            if not callable(chunk_fn):
                raise RPCError(
                    400,
                    f"Environment {type(entry.env).__name__} does not implement chunk_step().",
                )
            if inspect.iscoroutinefunction(chunk_fn):
                result = await self._await_or_interrupt(chunk_fn(actions))
            else:
                result = await entry.run_sync(chunk_fn, actions)
            entry.step_count += 1
            return {"result": result}
        finally:
            for e in entries:
                e.end_inflight()

    async def _handle_exec(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
        command = body.get("command")
        if command is None:
            raise RPCError(400, "Missing 'command' in /exec request.")
        timeout_s = float(body.get("timeout_s", 30.0))
        cwd = body.get("cwd")
        env_vars = body.get("env")

        assert self._lease_lock is not None
        async with self._lease_lock:
            _, entries = self._resolve_and_begin_inflight_locked(lease_id, env_index)
        try:
            entry = entries[0]
            if entry.sandbox is None:
                raise RPCError(
                    400,
                    f"Environment index {entry.env_index} has no attached sandbox for exec().",
                )
            res = await entry.sandbox.exec(
                command,
                timeout_s=timeout_s,
                cwd=cwd,
                env=dict(env_vars) if isinstance(env_vars, Mapping) else None,
            )
            return res.to_dict()
        finally:
            for e in entries:
                e.end_inflight()

    async def _handle_put_file(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
        rel_path = str(body.get("path") or "")
        content = body.get("content", b"")
        if isinstance(content, str):
            content = content.encode("utf-8")
        elif isinstance(content, (bytearray, memoryview)):
            content = bytes(content)

        assert self._lease_lock is not None
        async with self._lease_lock:
            _, entries = self._resolve_and_begin_inflight_locked(lease_id, env_index)
        try:
            entry = entries[0]
            if entry.sandbox is None:
                raise RPCError(
                    400,
                    f"Environment index {entry.env_index} has no attached sandbox for put_file().",
                )
            try:
                await entry.sandbox.put_file(rel_path, content)
            except ValueError as exc:
                raise RPCError(400, str(exc)) from exc
            return {"ok": True}
        finally:
            for e in entries:
                e.end_inflight()

    async def _handle_get_file(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
        rel_path = str(body.get("path") or "")

        assert self._lease_lock is not None
        async with self._lease_lock:
            _, entries = self._resolve_and_begin_inflight_locked(lease_id, env_index)
        try:
            entry = entries[0]
            if entry.sandbox is None:
                raise RPCError(
                    400,
                    f"Environment index {entry.env_index} has no attached sandbox for get_file().",
                )
            try:
                content = await entry.sandbox.get_file(rel_path)
            except ValueError as exc:
                raise RPCError(400, str(exc)) from exc
            except FileNotFoundError as exc:
                raise RPCError(404, str(exc)) from exc
            return {"content": content}
        finally:
            for e in entries:
                e.end_inflight()

    async def _handle_evaluate(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
        sample = body.get("sample")

        assert self._lease_lock is not None
        async with self._lease_lock:
            _, entries = self._resolve_and_begin_inflight_locked(lease_id, env_index)
        try:
            entry = entries[0]
            eval_fn = (
                _EnvInspector.resolve_method(entry.env, "evaluate")
                if entry.env is not None
                else None
            )
            if not callable(eval_fn):
                raise RPCError(
                    400,
                    f"Environment {self.name!r} does not implement evaluate().",
                )
            effective_sample = sample if sample is not None else entry.last_options
            if inspect.iscoroutinefunction(eval_fn):
                raw = await self._await_or_interrupt(
                    eval_fn(effective_sample)
                    if effective_sample is not None
                    else eval_fn()
                )
            else:
                raw = await entry.run_sync(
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
        finally:
            for e in entries:
                e.end_inflight()

    async def _handle_fork(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
        n = int(body.get("n", 1))
        if n <= 0:
            raise RPCError(400, f"Expected fork n > 0, got {n}.")

        assert self._lease_lock is not None
        branch_specs: list[tuple[str, int, _HostedEnv]] = []
        async with self._lease_lock:
            parent_rec, parent_entries = self._resolve_owned_lease_locked(
                lease_id, env_index
            )
            parent_entry = parent_entries[0]
            parent_gen = parent_rec.generation
            parent_env = parent_entry.env
            parent_sb = parent_entry.sandbox
            parent_step_count = parent_entry.step_count
            parent_options = (
                dict(parent_entry.last_options)
                if parent_entry.last_options is not None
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
            free_ids = [e.env_index for e in self._envs if e.is_free]
            if len(free_ids) < n:
                raise RPCError(
                    409,
                    f"Cannot fork {n} branches: only {len(free_ids)} of "
                    f"{len(self._envs)} env instances are free.",
                )
            for idx in free_ids[:n]:
                b_lease_id = f"fork-{uuid.uuid4().hex[:12]}"
                self._lease_gen += 1
                b_gen = self._lease_gen
                b_entry = self._envs[idx]
                b_entry.owner_lease_id = b_lease_id
                b_entry.is_forked = True
                self._leases[b_lease_id] = _LeaseRecord(
                    lease_id=b_lease_id,
                    env_indices=[idx],
                    generation=b_gen,
                    group_id=parent_rec.group_id,
                )
                branch_specs.append((b_lease_id, b_gen, b_entry))
            parent_entry.begin_inflight()

        try:
            branches_out: list[dict[str, Any]] = []
            parent_state: Any = None
            if has_state_api and parent_env is not None:
                parent_state = await self._invoke_env_hook(
                    parent_entry, parent_env, "get_state"
                )

            for b_lease_id, b_gen, b_entry in branch_specs:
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
                            b_env, b_sb, _, _ = await self._prepare_env_runtime(
                                b_entry,
                                task=parent_options,
                                existing_sandbox=b_sb,
                            )
                            await self._invoke_env_hook(
                                b_entry,
                                b_env,
                                "load_state",
                                copy.deepcopy(parent_state),
                            )
                        else:
                            b_env = await parent_entry.run_sync(
                                copy.deepcopy, parent_env
                            )
                except BaseException:
                    await self._close_uncommitted_runtime(
                        b_entry, env_obj=b_env, sandbox=b_sb
                    )
                    raise

                # Atomically verify both branch and parent leases before committing.
                displaced_env: Any | None = None
                displaced_sb: Sandbox | None = None
                async with self._lease_lock:
                    cur_branch = self._leases.get(b_lease_id)
                    cur_parent = self._leases.get(lease_id)
                    still_valid = (
                        cur_branch is not None
                        and cur_branch.generation == b_gen
                        and b_entry.owner_lease_id == b_lease_id
                        and cur_parent is not None
                        and cur_parent.generation == parent_gen
                    )
                    if still_valid:
                        displaced_env, displaced_sb = self._commit_env_runtime_locked(
                            b_entry,
                            env_obj=b_env,
                            set_env=True,
                            sandbox=b_sb,
                            set_sandbox=True,
                            sandbox_task=parent_options,
                            update_meta=False,
                        )
                        b_entry.step_count = parent_step_count
                        b_entry.last_options = (
                            dict(parent_options) if parent_options is not None else None
                        )
                if displaced_env is not None or displaced_sb is not None:
                    await self._close_uncommitted_runtime(
                        b_entry, env_obj=displaced_env, sandbox=displaced_sb
                    )
                if not still_valid:
                    await self._close_uncommitted_runtime(
                        b_entry, env_obj=b_env, sandbox=b_sb
                    )
                    raise RPCError(
                        409,
                        f"Lease {lease_id!r} or branch {b_lease_id!r} was cancelled "
                        "or expired during fork.",
                    )

                branches_out.append(
                    {
                        "lease_id": b_lease_id,
                        "env_index": b_entry.env_index,
                        "num_envs": b_entry.num_envs,
                        "endpoints": b_endpoints,
                    }
                )
        except BaseException:
            rb_work: list[_EnvTeardown] = []
            async with self._lease_lock:
                for b_lid, b_gen, _ in branch_specs:
                    cur = self._leases.get(b_lid)
                    if cur is not None and cur.generation == b_gen:
                        _, work = self._detach_lease_locked(b_lid)
                        rb_work.extend(work)
            if rb_work:
                await self._finalize_detached_envs(rb_work)
            raise
        finally:
            parent_entry.end_inflight()

        return {"branches": branches_out}

    async def _handle_rpc(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        env_index = body.get("env_index")
        if env_index is not None:
            env_index = int(env_index)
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
            _, entries = self._resolve_and_begin_inflight_locked(lease_id, env_index)
        try:
            entry = entries[0]
            if entry.env is None:
                raise RPCError(
                    400,
                    f"Environment index {entry.env_index} has no Python env instance.",
                )
            fn = _EnvInspector.resolve_method(entry.env, method_name)
            if not callable(fn):
                raise RPCError(
                    404,
                    f"Method {method_name!r} not found on environment index {entry.env_index}.",
                )
            if inspect.iscoroutinefunction(fn):
                result = await self._await_or_interrupt(fn(*args, **kwargs))
            else:
                result = await entry.run_sync(fn, *args, **kwargs)
                if inspect.isawaitable(result):
                    result = await self._await_or_interrupt(result)
            return {"result": result}
        finally:
            for e in entries:
                e.end_inflight()

    def _select_controlled_envs_locked(
        self,
        lease_id: str,
        env_index: int | None,
        *,
        allow_releasing: bool = False,
    ) -> list[_HostedEnv]:
        """Resolve hosted envs for ``/stop`` or ``/close_env`` while enforcing lease ownership."""
        if env_index is not None:
            idx = int(env_index)
            if idx < 0 or idx >= len(self._envs):
                raise RPCError(
                    400,
                    f"env_index {idx} out of range [0, {len(self._envs)}).",
                )
            entry = self._envs[idx]
            if (not allow_releasing and entry.releasing) or (
                entry.owner_lease_id is not None and entry.owner_lease_id != lease_id
            ):
                raise RPCError(
                    409,
                    f"Environment index {idx} is owned by another active lease.",
                )
            return [entry]
        rec = self._leases.get(lease_id)
        if rec is None:
            return []
        return [self._envs[idx] for idx in rec.env_indices]

    async def _handle_stop(self, payload: Any) -> dict[str, Any]:
        """Invoke cooperative ``request_stop()`` out-of-band outside the env executor."""
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        env_index = body.get("env_index")
        assert self._lease_lock is not None
        async with self._lease_lock:
            target_envs = self._select_controlled_envs_locked(
                lease_id, env_index, allow_releasing=True
            )

        stopped = 0
        for entry in target_envs:
            if entry.env is None:
                continue
            stop_fn = _EnvInspector.resolve_method(entry.env, "request_stop")
            if callable(stop_fn):
                if inspect.iscoroutinefunction(stop_fn):
                    await stop_fn()
                else:
                    # Run outside entry.executor so blocked reset()/chunk_step() unblocks.
                    await asyncio.to_thread(stop_fn)
                stopped += 1
        return {"stopped": stopped}

    async def _handle_close_env(self, payload: Any) -> dict[str, Any]:
        """Close the caller's hosted env/sandbox atomically, propagating any ``close()`` error."""
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        env_index = body.get("env_index")

        assert self._lease_lock is not None
        async with self._lease_lock:
            target_envs = self._select_controlled_envs_locked(lease_id, env_index)
            rec = self._leases.get(lease_id)
            if rec is not None:
                closed_ids = {e.env_index for e in target_envs}
                remaining = [idx for idx in rec.env_indices if idx not in closed_ids]
                if remaining:
                    rec.env_indices = remaining
                else:
                    self._leases.pop(lease_id, None)
            detached: list[_EnvTeardown] = []
            for entry in target_envs:
                td = self._detach_env_locked(
                    entry,
                    close_env=True,
                    hold_physical=False,
                    allow_recycle=False,
                )
                if td is not None:
                    detached.append(td)

        errors: list[BaseException] = []
        for td in detached:
            await asyncio.shield(self._spawn_teardown_task(td, collect_errors=errors))

        if errors:
            raise RPCError(500, f"Environment close failed: {errors[0]}") from errors[0]
        return {"closed": len(target_envs)}

    async def _handle_release(self, payload: Any) -> dict[str, Any]:
        body = dict(payload) if isinstance(payload, Mapping) else {}
        lease_id = str(body.get("lease_id") or "")
        assert self._lease_lock is not None
        async with self._lease_lock:
            released, work = self._detach_lease_locked(lease_id)
        if work:
            await self._finalize_detached_envs(work)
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
        env_index = body.get("env_index")
        lease_id = str(body.get("lease_id") or "")
        assert self._lease_lock is not None
        async with self._lease_lock:
            if env_index is not None or lease_id:
                target_envs = self._select_controlled_envs_locked(lease_id, env_index)
            else:
                target_envs = [e for e in self._envs if not e.releasing]
                self._phase = phase
            for entry in target_envs:
                entry.begin_inflight()
            snapshots = [(e, e.env, e.sandbox) for e in target_envs]
        offloading = phase in (EnvPhase.ACTOR_UPDATE, EnvPhase.IDLE)
        try:
            for entry, env_obj, sb in snapshots:
                if env_obj is not None:
                    await self._invoke_env_hook(
                        entry, env_obj, "offload" if offloading else "onload"
                    )
                if (
                    sb is not None
                    and self._sandbox_caps is not None
                    and self._sandbox_caps.supports_pause
                ):
                    if offloading:
                        await sb.pause()
                    else:
                        await sb.resume()
        finally:
            for entry in target_envs:
                entry.end_inflight()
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
        cancel_work: list[_EnvTeardown] = []
        async with self._lease_lock:
            matching = [
                lid for lid, rec in self._leases.items() if rec.group_id == group_id
            ]
            for lid in matching:
                rel, work = self._detach_lease_locked(lid)
                cancelled += rel
                cancel_work.extend(work)
        if cancel_work:
            await self._finalize_detached_envs(cancel_work)
        return {"cancelled": cancelled}

    def _register_routes(self, http: HTTPServer) -> None:
        http.get("/health", self._handle_health)
        http.get("/state", self._handle_state)
        http.post("/reset", self._handle_reset)
        http.post("/step", self._handle_step)
        http.post("/prepare_actions", self._handle_prepare_actions)
        http.post("/chunk_step", self._handle_chunk_step)
        http.post("/exec", self._handle_exec)
        http.post("/put_file", self._handle_put_file)
        http.post("/get_file", self._handle_get_file)
        http.post("/evaluate", self._handle_evaluate)
        http.post("/fork", self._handle_fork)
        http.post("/rpc", self._handle_rpc)
        http.post("/stop", self._handle_stop)
        http.post("/close_env", self._handle_close_env)
        http.post("/release", self._handle_release)
        http.post("/heartbeat", self._handle_heartbeat)
        http.post("/phase", self._handle_phase)
        http.post("/prefetch", self._handle_prefetch)
        http.post("/cancel_group", self._handle_cancel_group)

    def _is_in_process_local(self) -> bool:
        """Return True when this server hosts environments directly on the caller's event loop."""
        http = self._http_server
        return (
            http is not None
            and not self._closed
            and self._cluster is None
            and self._isolated_proc is None
            and http.is_on_current_loop()
        )

    async def _dispatch_local(self, method: str, path: str, payload: Any = None) -> Any:
        """Invoke a registered HTTPServer route directly in-process without serialization."""
        http = self._http_server
        if http is None or self._closed:
            raise RPCError(503, "EnvServer is not running.")
        return await http.dispatch_local(method, path, payload)

    def _serialized_num_envs(self) -> int | list[int]:
        return list(self._env_sizes) if self._is_vector_mode else self._num_envs

    def _serialized_process(self) -> dict[str, Any] | bool | None:
        if self._process is not None:
            return self._process.to_dict()
        return False if self._process_explicitly_disabled else None

    def write_launch_spec(
        self,
        spec_path: Path,
        *,
        ready_path: Path | None = None,
        announce_banner: bool = False,
        unlink_spec: bool = False,
    ) -> None:
        """Write a JSON launch specification for ``python -m rlinf.envs.serving.process``."""
        spec_data = {
            "manifest": self._manifest.to_dict(
                strict_loader=True, context="Isolated venv EnvServer"
            ),
            "num_envs": self._serialized_num_envs(),
            "host": self._host,
            "port": self._port,
            "python": self._python,
            "process": self._serialized_process(),
            "sandbox": (
                self._sandbox_blueprint.to_config()
                if self._sandbox_blueprint is not None
                else None
            ),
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
        return build_isolated_subprocess_env(
            py_path,
            manifest_env_vars=self._manifest.env_vars,
            sandbox_env_vars=(
                self._sandbox_blueprint.env_vars
                if self._sandbox_blueprint is not None
                else None
            ),
        )

    async def _start_isolated_venv_subprocess(self, target_python: str) -> str:
        """Spawn ``<target_python> -m rlinf.envs.serving.process`` and return its bound URL."""
        proc_owner = IsolatedVenvProcess()
        self._isolated_proc = proc_owner
        info = await proc_owner.start(
            target_python,
            write_spec=lambda sp, rp: self.write_launch_spec(sp, ready_path=rp),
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
            self._meta.update(dict(info["meta"]))
        return str(info["url"])

    async def _start_cluster_shards(self) -> None:
        """Launch one ``EnvServerShardWorker`` per Ray placement rank with head discovery."""
        from rlinf.scheduler import NodePlacementStrategy

        from .cluster import EnvServerShardWorker

        shard_spec = {
            "manifest": self._manifest.to_dict(
                strict_loader=True, context="Cluster EnvServer"
            ),
            "num_envs": self._serialized_num_envs(),
            "python": self._python,
            "process": self._serialized_process(),
            "sandbox": (
                self._sandbox_blueprint.to_config()
                if self._sandbox_blueprint is not None
                else None
            ),
            "dir": str(self._env_dir),
            "warm_size": self._warm_size,
            "env_cfg": _EnvInspector.to_plain_data(self._env_cfg),
            "compression": self._compression,
            "device": str(self._device) if self._device is not None else None,
            "lease_ttl_s": self._lease_ttl_s,
            "seed_offset": self._seed_offset,
            "wrapper_cfg": _EnvInspector.to_plain_data(self._wrapper_cfg),
        }
        assert self._cluster is not None
        placement = self._placement or NodePlacementStrategy(
            list(range(self._cluster.num_nodes))
        )
        group_name = f"env_server_{self.name}_{uuid.uuid4().hex[:8]}"
        workers_cls: Any = EnvServerShardWorker
        workers: Any = workers_cls.create_group(shard_spec).launch(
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
        all_envs: list[dict[str, Any]] = []
        shard_urls: list[str] = []
        methods_union: set[str] = set()
        for info in shard_infos:
            all_envs.extend(info["envs"])
            if info["url"] not in shard_urls:
                shard_urls.append(str(info["url"]).rstrip("/"))
            methods_union.update(info["methods"])
            if info.get("meta"):
                self._meta = dict(info["meta"])
        self._cluster_envs = all_envs
        self._allowed_methods = methods_union
        self._env_sizes = tuple(int(e.get("num_envs", 1)) for e in all_envs)
        self._num_envs = sum(self._env_sizes)
        self._capacity = len(all_envs)
        self._meta["num_envs"] = self._num_envs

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
                                    int(data.get("active_envs", 0)),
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
                "mode": self._manifest.mode.value,
                "num_envs": self._num_envs,
                "env_sizes": list(self._env_sizes),
                "capacity": len(all_envs),
                "active_envs": active_total,
                "warm_count": warm_total,
                "envs": list(all_envs),
                "methods": sorted(self._allowed_methods),
                "meta": dict(self._meta),
                "phase": self._phase.value,
            }

        head_http.get("/health", _head_health)
        await head_http.start()
        self._http_server = head_http

    async def start(self) -> EnvServer[EnvT]:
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

        self._envs = [
            _HostedEnv(
                env_index=idx,
                num_envs=size,
                seed_offset=self._seed_offset + idx,
                total_num_processes=self._total_num_processes,
                device=self._device,
            )
            for idx, size in enumerate(self._env_sizes)
        ]

        try:
            if self._is_vector_mode:
                for entry in self._envs:
                    await self._ensure_env_instance(entry)
            else:
                factory = self._resolve_factory()
                if factory is not None:
                    if isinstance(factory, type):
                        self._allowed_methods.update(
                            _EnvInspector.collect_class_methods(factory)
                        )
                    effective_process, _ = self._resolve_effective_process(factory)
                    if (
                        effective_process is not None
                        and effective_process.offload is OffloadMode.PROCESS_RESPAWN
                    ):
                        self._allowed_methods.update(("offload", "onload"))
                    factory_spec = _EnvInspector.extract_factory_spec(
                        factory, self._env_cfg
                    )
                    if factory_spec:
                        self._meta["spec"] = factory_spec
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
        """Idempotently shut down HTTP server, workers, sandboxes, and hosted envs."""
        if self._closed:
            return
        self._closed = True

        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reaper_task
            self._reaper_task = None

        if self._warm_refill_task is not None:
            # Let any in-flight sandbox creation observe self._closed=True and close cleanly.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._warm_refill_task
            self._warm_refill_task = None

        if self._http_server is not None:
            srv = self._http_server
            self._http_server = None
            with contextlib.suppress(Exception):
                await srv.close()

        if self._isolated_proc is not None:
            proc_owner = self._isolated_proc
            self._isolated_proc = None
            await asyncio.to_thread(proc_owner.terminate_sync)

        if self._cluster_workers is not None:
            workers = self._cluster_workers
            self._cluster_workers = None
            with contextlib.suppress(Exception):
                await asyncio.to_thread(lambda: workers.stop_shard().wait())
            with contextlib.suppress(Exception):
                await asyncio.to_thread(workers.shutdown)

        close_work: list[_EnvTeardown] = []
        for entry in self._envs:
            td = self._detach_env_locked(
                entry,
                close_env=True,
                hold_physical=True,
                allow_recycle=False,
            )
            if td is not None:
                close_work.append(td)
        if close_work:
            await self._finalize_detached_envs(close_work)
        while self._pending_teardowns:
            await asyncio.gather(*list(self._pending_teardowns), return_exceptions=True)
        for entry in self._envs:
            entry.shutdown_executor()
        self._envs.clear()
        self._leases.clear()

        for sb in self._warm_sandboxes:
            with contextlib.suppress(Exception):
                await sb.close()
        self._warm_sandboxes.clear()

    async def __aenter__(self) -> EnvServer[EnvT]:
        return await self.start()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.close()

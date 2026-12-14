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

"""Standalone pre-warmed HTTP EnvServer sharing the training YAML config."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import os
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlparse

import torch
import yaml
from aiohttp import web

from rlinf.scheduler import (
    BinaryFrameCodec,
    CompressionCodec,
    HTTPServer,
    RPCError,
)
from rlinf.utils.logging import get_logger

from ..sandbox import Sandbox
from .pool import EnvPool, MultiEnvPool
from .session import EnvSession, StepResult

logger = get_logger()


@dataclass(frozen=True)
class EnvServeConfig:
    """Env-only config slice extracted from a training or standalone YAML."""

    env_name: str
    num_envs: int = 1
    sandbox: Sandbox | None = None
    dir: str = ".rlinf"
    scratch_dir: str | None = None
    host: str = "0.0.0.0"
    port: int = 9090
    warm_size: int = 0
    shard_index: int = 0
    num_shards: int = 1
    seed_offset: int = 0
    total_num_processes: int = 1
    cluster_slice: dict[str, Any] = field(default_factory=dict)
    env_cfg: dict[str, Any] = field(default_factory=dict)
    sub_envs: dict[str, EnvServeConfig] = field(default_factory=dict)

    _SERVE_ONLY_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "env_type",
            "total_num_envs",
            "sandbox",
            "endpoint",
            "warm_size",
            "dir",
            "scratch_dir",
            "transport_compression",
            "envs",
        }
    )

    _HYDRA_LOCK: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def _load_yaml_or_hydra(
        cls,
        config_path: Path,
        overrides: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Load a standalone YAML or compose a Hydra training YAML when ``defaults`` exist."""
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(
                f"Expected YAML mapping in {config_path}, got {type(raw).__name__}."
            )
        if not raw.get("defaults") and not overrides:
            return raw

        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf import OmegaConf

        resolved_path = config_path.resolve()
        repo_root = Path(__file__).resolve().parents[3]
        with cls._HYDRA_LOCK:
            prev_env: dict[str, str | None] = {}
            defaults_env = {
                "REPO_PATH": str(repo_root),
                "EMBODIED_PATH": str(repo_root / "examples" / "embodiment"),
                "EVALUATIONS_PATH": str(repo_root / "evaluations"),
            }
            for k, v in defaults_env.items():
                if k not in os.environ:
                    prev_env[k] = None
                    os.environ[k] = v

            gh = GlobalHydra.instance()
            prev_hydra = gh.hydra
            try:
                gh.clear()
                with initialize_config_dir(
                    version_base="1.1", config_dir=str(resolved_path.parent)
                ):
                    cfg = compose(
                        config_name=resolved_path.stem,
                        overrides=list(overrides or ()),
                    )
                # Resolve only env/cluster subtrees (plus optional policy_setup hints)
                # so unrelated actor/rollout/model ${oc.env:...} interpolations do not
                # crash env-only hosts. Sub-configs keep their parent root link, so
                # cross-section references used BY env (e.g. ${algorithm.group_size})
                # still resolve cleanly.
                result: dict[str, Any] = {}
                if "sandboxes" in cfg and cfg.sandboxes is not None:
                    result["sandboxes"] = OmegaConf.to_container(
                        cfg.sandboxes, resolve=True
                    )
                if "env" in cfg and cfg.env is not None:
                    result["env"] = OmegaConf.to_container(cfg.env, resolve=True)
                if "cluster" in cfg and cfg.cluster is not None:
                    result["cluster"] = OmegaConf.to_container(
                        cfg.cluster, resolve=True
                    )
                for section in ("actor", "rollout"):
                    policy_setup = OmegaConf.select(
                        cfg, f"{section}.model.policy_setup", default=None
                    )
                    if policy_setup is not None:
                        result.setdefault(section, {})["model"] = {
                            "policy_setup": policy_setup
                        }
                pipeline_stage_num = OmegaConf.select(
                    cfg, "rollout.pipeline_stage_num", default=None
                )
                if pipeline_stage_num is not None:
                    result.setdefault("rollout", {})["pipeline_stage_num"] = int(
                        pipeline_stage_num
                    )
                return result
            finally:
                gh.clear()
                if prev_hydra is not None:
                    gh.initialize(prev_hydra)
                for k, prev in prev_env.items():
                    if prev is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = prev

    @classmethod
    def _infer_placement_world_size(cls, spec: Any) -> int | None:
        """Infer worker count from a static ``component_placement`` entry.

        Uses the scheduler's :func:`parse_rank_config` parser and matches
        :meth:`ComponentPlacement._parse_rank_map` (``resource_ranks:process_ranks``
        and dict ``{"node_group": ..., "placement": ...}`` forms).
        """
        if spec is None:
            return None
        if isinstance(spec, dict):
            spec = spec.get("placement")
            if spec is None:
                return None
        if isinstance(spec, int):
            return 1
        text = str(spec).strip()
        if not text or text.lower() == "all":
            return None

        from rlinf.scheduler.cluster import parse_rank_config

        total = 0
        for raw_token in text.split(","):
            token = raw_token.strip()
            if not token:
                continue
            parts = [p.strip() for p in token.split(":")]
            if not (1 <= len(parts) <= 2):
                return None
            if len(parts) == 2:
                process_str = parts[1]
                if not process_str or process_str.lower() == "all":
                    return None
                try:
                    process_ranks = parse_rank_config(process_str)
                except (AssertionError, ValueError):
                    return None
                if not process_ranks:
                    return None
                total += len(process_ranks)
            else:
                resource_str = parts[0]
                if not resource_str or resource_str.lower() == "all":
                    return None
                try:
                    resource_ranks = parse_rank_config(resource_str)
                except (AssertionError, ValueError):
                    return None
                if not resource_ranks:
                    return None
                total += len(resource_ranks)
        return total if total > 0 else None

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        *,
        mode: str = "train",
        host_override: str | None = None,
        port_override: int | None = None,
        dir_override: str | None = None,
        shard_index: int = 0,
        num_shards: int | None = None,
        overrides: Sequence[str] | None = None,
    ) -> EnvServeConfig:
        """Slice ``env.*`` and env-related ``cluster.*`` from a YAML file.

        Supports both plain standalone YAMLs and Hydra training YAMLs (resolving
        ``defaults:`` and optional CLI ``overrides``). Ignores ``actor``,
        ``rollout``, ``algorithm``, ``data``, and ``runner`` sections so a full
        training YAML can launch ``rlinf env serve`` directly without model
        checkpoints or training dependencies.
        """
        from rlinf.config import (
            parse_sandboxes_cfg,
            resolve_embodied_env_defaults,
            resolve_env_sandbox,
        )

        raw = cls._load_yaml_or_hydra(Path(config_path), overrides=overrides)
        sandboxes = parse_sandboxes_cfg(raw.get("sandboxes"))
        env_block = raw.get("env")
        if not isinstance(env_block, dict):
            raise ValueError(f"Missing 'env' section in {config_path}.")

        mode_block = (
            env_block.get(mode) if isinstance(env_block.get(mode), dict) else env_block
        )

        cluster_raw = raw.get("cluster") if isinstance(raw.get("cluster"), dict) else {}
        cluster_slice: dict[str, Any] = {}
        for key in ("num_nodes", "node_groups"):
            if key in cluster_raw:
                cluster_slice[key] = cluster_raw[key]
        placement = cluster_raw.get("component_placement")
        if isinstance(placement, dict):
            if "env" in placement:
                cluster_slice["env_placement"] = placement["env"]
            else:
                for comp_keys, comp_spec in placement.items():
                    if "env" in [c.strip() for c in str(comp_keys).split(",")]:
                        cluster_slice["env_placement"] = comp_spec
                        break

        endpoint = mode_block.get("endpoint")
        if endpoint is None:
            endpoint = env_block.get("endpoint")
        rollout_raw = raw.get("rollout") if isinstance(raw.get("rollout"), dict) else {}
        stage_num = max(1, int(rollout_raw.get("pipeline_stage_num") or 1))
        inferred_world_size = (
            cls._infer_placement_world_size(cluster_slice.get("env_placement")) or 1
        )
        derived_shards = inferred_world_size * stage_num
        endpoint_count = (
            len(endpoint)
            if isinstance(endpoint, (list, tuple)) and len(endpoint) > 0
            else 1
        )
        if num_shards is not None:
            total_shards = int(num_shards)
            if total_shards <= 0:
                raise ValueError(f"Expected num_shards > 0, got {total_shards}.")
        else:
            total_shards = max(derived_shards, endpoint_count)
        if shard_index < 0 or shard_index >= total_shards:
            raise ValueError(
                f"Expected 0 <= shard_index < num_shards ({total_shards}), "
                f"got shard_index={shard_index}."
            )

        sandbox_obj = resolve_env_sandbox(
            mode_block.get("sandbox"), sandboxes, path=f"env.{mode}"
        )
        if sandbox_obj is None:
            sandbox_obj = resolve_env_sandbox(
                env_block.get("sandbox"), sandboxes, path="env"
            )
        env_dir = (
            str(dir_override)
            if dir_override is not None
            else str(mode_block.get("dir") or env_block.get("dir") or ".rlinf")
        )
        scratch_dir = mode_block.get("scratch_dir")
        if scratch_dir is None:
            scratch_dir = env_block.get("scratch_dir")

        host = "0.0.0.0"
        port = 9090
        if endpoint is not None:
            if isinstance(endpoint, str):
                parsed = urlparse(endpoint)
                if parsed.scheme not in ("http", "https"):
                    raise ValueError(
                        f"Expected HTTP/HTTPS env.endpoint, got {endpoint!r}."
                    )
                if parsed.port is not None:
                    port = parsed.port
                if parsed.hostname:
                    host = parsed.hostname
            elif isinstance(endpoint, (list, tuple)):
                if not endpoint:
                    raise ValueError("Expected non-empty env.endpoint list.")
                for entry in endpoint:
                    parsed = urlparse(str(entry))
                    if parsed.scheme not in ("http", "https"):
                        raise ValueError(
                            f"Expected HTTP/HTTPS env.endpoint entry, got {entry!r}."
                        )
                selected_ep = (
                    endpoint[shard_index]
                    if shard_index < len(endpoint)
                    else endpoint[0]
                )
                selected_parsed = urlparse(str(selected_ep))
                if selected_parsed.port is not None:
                    port = selected_parsed.port
                if selected_parsed.hostname:
                    host = selected_parsed.hostname
            else:
                raise ValueError(f"Expected HTTP/HTTPS env.endpoint, got {endpoint!r}.")
        if host_override is not None:
            host = host_override
        if port_override is not None:
            port = port_override

        raw_sub_envs = mode_block.get("envs")
        if isinstance(raw_sub_envs, dict) and raw_sub_envs:
            sub_configs: dict[str, EnvServeConfig] = {}
            total_num = 0
            total_warm = 0
            for alias, sub_block in raw_sub_envs.items():
                if not isinstance(sub_block, dict):
                    raise ValueError(
                        f"Expected mapping for env.{mode}.envs.{alias} in {config_path}."
                    )
                sub_name = sub_block.get("env_type")
                if not sub_name:
                    raise ValueError(
                        f"Expected 'env.{mode}.envs.{alias}.env_type' in {config_path}."
                    )
                sub_total_val = sub_block.get("total_num_envs")
                if sub_total_val is not None:
                    sub_total = int(sub_total_val)
                    if sub_total % total_shards != 0:
                        raise ValueError(
                            f"env.{mode}.envs.{alias}.total_num_envs ({sub_total}) must be "
                            f"divisible by num_shards ({total_shards})."
                        )
                    sub_num = sub_total // total_shards
                else:
                    sub_num = 1
                sub_sandbox = resolve_env_sandbox(
                    sub_block.get("sandbox"),
                    sandboxes,
                    path=f"env.{mode}.envs.{alias}",
                )
                if sub_sandbox is None and sandbox_obj is not None:
                    sub_sandbox = sandbox_obj.clone()
                raw_sub_warm = sub_block.get("warm_size")
                if raw_sub_warm is None and sub_sandbox is not None:
                    raw_sub_warm = sub_sandbox.warm_size
                sub_warm = sub_num if raw_sub_warm is None else int(raw_sub_warm)
                if sub_warm < 0:
                    raise ValueError(
                        f"Expected warm_size >= 0 for env.{mode}.envs.{alias}, got {sub_warm!r}."
                    )
                sub_dir = (
                    str(dir_override)
                    if dir_override is not None
                    else str(sub_block.get("dir") or env_dir)
                )
                sub_scratch = sub_block.get("scratch_dir")
                if sub_scratch is None:
                    sub_scratch = scratch_dir
                sub_extra = {
                    k: v for k, v in sub_block.items() if k not in cls._SERVE_ONLY_KEYS
                }
                resolve_embodied_env_defaults(str(sub_name), sub_extra, raw, mode=mode)
                sub_configs[str(alias)] = cls(
                    env_name=str(sub_name),
                    num_envs=sub_num,
                    sandbox=sub_sandbox,
                    dir=sub_dir,
                    scratch_dir=str(sub_scratch) if sub_scratch is not None else None,
                    host=host,
                    port=port,
                    warm_size=sub_warm,
                    shard_index=shard_index,
                    num_shards=total_shards,
                    seed_offset=shard_index,
                    total_num_processes=total_shards,
                    cluster_slice=cluster_slice,
                    env_cfg=sub_extra,
                )
                total_num += sub_num
                total_warm += sub_warm
            return cls(
                env_name="multi",
                num_envs=total_num,
                dir=env_dir,
                scratch_dir=str(scratch_dir) if scratch_dir is not None else None,
                host=host,
                port=port,
                warm_size=total_warm,
                shard_index=shard_index,
                num_shards=total_shards,
                seed_offset=shard_index,
                total_num_processes=total_shards,
                cluster_slice=cluster_slice,
                sub_envs=sub_configs,
            )

        env_name = mode_block.get("env_type")
        if not env_name:
            raise ValueError(
                f"Expected 'env.{mode}.env_type' (or 'env.{mode}.envs') in {config_path}."
            )

        total_num_envs_val = mode_block.get("total_num_envs")
        if total_num_envs_val is not None:
            total_num_envs = int(total_num_envs_val)
            if total_num_envs % total_shards != 0:
                raise ValueError(
                    f"env.{mode}.total_num_envs ({total_num_envs}) must be divisible "
                    f"by num_shards ({total_shards})."
                )
            num_envs = total_num_envs // total_shards
        else:
            num_envs = 1

        raw_warm_size = mode_block.get("warm_size")
        if raw_warm_size is None:
            raw_warm_size = env_block.get("warm_size")
        if raw_warm_size is None and sandbox_obj is not None:
            raw_warm_size = sandbox_obj.warm_size
        warm_size = num_envs if raw_warm_size is None else int(raw_warm_size)
        if warm_size < 0:
            raise ValueError(f"Expected warm_size >= 0, got {warm_size!r}.")

        extra_cfg = {
            k: v for k, v in mode_block.items() if k not in cls._SERVE_ONLY_KEYS
        }
        resolve_embodied_env_defaults(str(env_name), extra_cfg, raw, mode=mode)

        return cls(
            env_name=str(env_name),
            num_envs=num_envs,
            sandbox=sandbox_obj,
            dir=env_dir,
            scratch_dir=str(scratch_dir) if scratch_dir is not None else None,
            host=host,
            port=port,
            warm_size=warm_size,
            shard_index=shard_index,
            num_shards=total_shards,
            seed_offset=shard_index,
            total_num_processes=total_shards,
            cluster_slice=cluster_slice,
            env_cfg=extra_cfg,
        )


class EnvServer:
    """Standalone pre-warmed HTTP + Connection binary-frame environment server."""

    def _coerce_vector_actions(
        self, actions: Any, target_pool: EnvPool | MultiEnvPool | None = None
    ) -> Any:
        """Convert plain JSON numeric lists to tensors only for vector pools, preserving dtype."""
        pool = self.pool if target_pool is None else target_pool
        if isinstance(pool, MultiEnvPool):
            if isinstance(actions, dict):
                out: dict[str, Any] = {}
                for k, v in actions.items():
                    try:
                        sub = pool.resolve_pool(str(k))
                    except KeyError:
                        out[k] = v
                    else:
                        out[k] = self._coerce_vector_actions(v, target_pool=sub)
                return out
            return actions
        if not isinstance(actions, list) or not actions:
            return actions
        if pool._vec_env is None and (
            pool._manifest is None or pool._manifest.mode != "vector"
        ):
            return actions
        try:
            tensor = torch.as_tensor(actions)
        except (TypeError, ValueError):
            return actions
        if tensor.is_floating_point():
            return tensor.to(dtype=torch.float32)
        return tensor

    def __init__(
        self,
        pool: EnvPool | MultiEnvPool,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        advertise_url: str | None = None,
        lease_ttl_s: float = 300.0,
        reap_interval_s: float | None = None,
        compression: CompressionCodec = "none",
    ) -> None:
        self.pool: EnvPool | MultiEnvPool = pool
        self.lease_ttl_s = lease_ttl_s
        self._advertise_url = advertise_url.rstrip("/") if advertise_url else None
        self._reap_interval_s = (
            reap_interval_s
            if reap_interval_s is not None
            else max(0.05, min(lease_ttl_s / 2.0, 15.0))
        )
        self._codec = BinaryFrameCodec(compression=compression)
        self._codec.register_dataclass(StepResult)
        self._http = HTTPServer(host=host, port=port, codec=self._codec)
        self._pool_lock = asyncio.Lock()
        self._leases: dict[str, EnvSession] = {}
        self._lease_owner: dict[str, str] = {}
        self._batch_owner: str | None = None
        self._client_last_seen: dict[str, float] = {}
        self._reaper_task: asyncio.Task[None] | None = None
        self._stopping = False
        self._register_routes()

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        *,
        mode: str = "train",
        host: str | None = None,
        port: int | None = None,
        dir_override: str | None = None,
        shard_index: int = 0,
        num_shards: int | None = None,
        advertise_url: str | None = None,
        cluster: Any | None = None,
        lease_ttl_s: float = 300.0,
        reap_interval_s: float | None = None,
        compression: CompressionCodec = "none",
        overrides: Sequence[str] | None = None,
    ) -> EnvServer:
        """Build an :class:`EnvServer` directly from a training or standalone YAML."""
        cfg = EnvServeConfig.from_yaml(
            config_path,
            mode=mode,
            host_override=host,
            port_override=port,
            dir_override=dir_override,
            shard_index=shard_index,
            num_shards=num_shards,
            overrides=overrides,
        )
        placement = (
            cfg.cluster_slice.get("env_placement") if cluster is not None else None
        )
        pool: EnvPool | MultiEnvPool
        if cfg.sub_envs:
            pool = MultiEnvPool(
                {
                    alias: EnvPool(
                        sub.env_name,
                        num_envs=sub.num_envs,
                        sandbox=sub.sandbox,
                        dir=sub.dir,
                        cluster=cluster,
                        placement=placement,
                        scratch_dir=sub.scratch_dir,
                        env_cfg=sub.env_cfg,
                        seed_offset=sub.seed_offset,
                        total_num_processes=sub.total_num_processes,
                        warm_size=sub.warm_size,
                    )
                    for alias, sub in cfg.sub_envs.items()
                }
            )
        else:
            pool = EnvPool(
                cfg.env_name,
                num_envs=cfg.num_envs,
                sandbox=cfg.sandbox,
                dir=cfg.dir,
                cluster=cluster,
                placement=placement,
                scratch_dir=cfg.scratch_dir,
                env_cfg=cfg.env_cfg,
                seed_offset=cfg.seed_offset,
                total_num_processes=cfg.total_num_processes,
                warm_size=cfg.warm_size,
            )
        return cls(
            pool,
            host=cfg.host,
            port=cfg.port,
            advertise_url=advertise_url,
            lease_ttl_s=lease_ttl_s,
            reap_interval_s=reap_interval_s,
            compression=compression,
        )

    @property
    def url(self) -> str:
        """Base HTTP URL once started."""
        return self._http.url

    @property
    def port(self) -> int:
        """Bound TCP port once started."""
        return self._http.port

    def _touch_client(self, client_id: str | None) -> None:
        if client_id:
            self._client_last_seen[client_id] = time.monotonic()

    def _is_client_expired(self, cid: str, now: float | None = None) -> bool:
        ts = self._client_last_seen.get(cid)
        if ts is None:
            return False
        cur = time.monotonic() if now is None else now
        return cur - ts > self.lease_ttl_s

    async def reap_expired_clients(self) -> int:
        """Reclaim leases owned by clients whose heartbeat exceeded ``lease_ttl_s``."""
        now = time.monotonic()
        expired_clients = {
            cid
            for cid, ts in self._client_last_seen.items()
            if now - ts > self.lease_ttl_s
        }
        reclaimed = 0
        for lease_id, owner in list(self._lease_owner.items()):
            if owner in expired_clients and self._is_client_expired(owner):
                sess = self._leases.pop(lease_id, None)
                self._lease_owner.pop(lease_id, None)
                if sess is not None:
                    try:
                        await sess.close()
                        reclaimed += 1
                    except Exception as exc:
                        logger.warning(
                            "Failed reclaiming expired lease %r: %s", lease_id, exc
                        )
        if self._batch_owner is not None and self._is_client_expired(self._batch_owner):
            async with self._pool_lock:
                if self._batch_owner is not None and self._is_client_expired(
                    self._batch_owner
                ):
                    self._batch_owner = None
                    reclaimed += await self.pool.release_batch_sessions()
        post_now = time.monotonic()
        active_owners = set(self._lease_owner.values())
        if self._batch_owner is not None:
            active_owners.add(self._batch_owner)
        for cid in expired_clients:
            if self._is_client_expired(cid, now=post_now) and cid not in active_owners:
                self._client_last_seen.pop(cid, None)
        return reclaimed

    async def _reaper_loop(self) -> None:
        while True:
            await asyncio.sleep(self._reap_interval_s)
            try:
                await self.reap_expired_clients()
            except Exception as exc:
                logger.warning("EnvServer background reaper tick failed: %s", exc)

    def _is_vector_pool(self) -> bool:
        if isinstance(self.pool, MultiEnvPool):
            return False
        return self.pool._vec_env is not None or (
            self.pool._manifest is not None and self.pool._manifest.mode == "vector"
        )

    @staticmethod
    def _normalize_client_id(client_id: Any) -> str:
        return str(client_id) if client_id else "default"

    async def _claim_batch_owner_locked(self, client_id: Any) -> tuple[str, bool]:
        """Claim or verify exclusive batch ownership while holding ``_pool_lock``.

        Returns ``(client_id, newly_claimed)`` where ``newly_claimed`` is True
        when no active owner held the batch prior to this call.
        """
        cid = self._normalize_client_id(client_id)
        if self._batch_owner is not None and self._batch_owner != cid:
            if self._is_client_expired(self._batch_owner):
                self._batch_owner = None
                await self.pool.release_batch_sessions()
            else:
                raise RPCError(
                    409,
                    f"Batch pool for {self.pool.name!r} is owned by client "
                    f"{self._batch_owner!r}; release it before claiming as {cid!r}.",
                )
        if self._is_vector_pool() and self._leases:
            for lid, owner in list(self._lease_owner.items()):
                if owner == cid:
                    continue
                if self._is_client_expired(owner):
                    expired_sess = self._leases.pop(lid, None)
                    self._lease_owner.pop(lid, None)
                    if expired_sess is not None:
                        with contextlib.suppress(Exception):
                            await expired_sess.close()
                else:
                    raise RPCError(
                        409,
                        f"Vector simulator {self.pool.name!r} is leased by client "
                        f"{owner!r}; release lease {lid!r} before batch operations.",
                    )
        newly_claimed = self._batch_owner is None
        self._batch_owner = cid
        self._touch_client(cid)
        return cid, newly_claimed

    async def _run_batch_op_locked(
        self,
        client_id: Any,
        op: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Execute a batch mutation under exclusive ownership with rollback on initial failure."""
        async with self._pool_lock:
            _, newly_claimed = await self._claim_batch_owner_locked(client_id)
            try:
                return await op()
            except BaseException as exc:
                if newly_claimed:
                    self._batch_owner = None
                    with contextlib.suppress(Exception):
                        await self.pool.release_batch_sessions()
                if isinstance(exc, ValueError):
                    raise RPCError(400, str(exc)) from exc
                raise

    def _require_lease_for_client(
        self, lease_id: str, client_id: Any
    ) -> tuple[EnvSession | None, int, str]:
        """Look up ``lease_id`` and reject mutations from a non-owning client."""
        sess = self._leases.get(lease_id)
        if sess is None:
            return None, 404, f"Unknown lease {lease_id!r}"
        owner = self._lease_owner.get(lease_id)
        cid = self._normalize_client_id(client_id)
        if owner is not None and cid != owner:
            return (
                None,
                409,
                f"Lease {lease_id!r} is owned by client {owner!r}, not {cid!r}.",
            )
        return sess, 200, ""

    def _register_routes(self) -> None:
        async def _health(request: web.Request) -> dict[str, Any]:
            del request
            if isinstance(self.pool, MultiEnvPool):
                return {
                    "status": "ok",
                    "env": self.pool.name,
                    "mode": "multi",
                    "num_envs": self.pool.num_envs,
                    "sub_pools": sorted(self.pool.pools),
                    "seed_offset": 0,
                    "total_num_processes": 1,
                    "warm": self.pool.warm_count,
                    "active": len(self._leases),
                    "batch_owner": self._batch_owner,
                    "transport": self._http.transport_capabilities(),
                }
            mode = "vector" if self._is_vector_pool() else "session"
            return {
                "status": "ok",
                "env": self.pool.name,
                "mode": mode,
                "num_envs": self.pool.num_envs,
                "seed_offset": (
                    self.pool._seed_offset
                    if self.pool._seed_offset is not None
                    else int(self.pool.env_cfg.get("seed_offset", 0))
                ),
                "total_num_processes": (
                    self.pool._total_num_processes
                    if self.pool._total_num_processes is not None
                    else int(self.pool.env_cfg.get("total_num_processes", 1))
                ),
                "warm": self.pool.warm_count,
                "active": len(self._leases),
                "batch_owner": self._batch_owner,
                "transport": self._http.transport_capabilities(),
            }

        async def _stats(request: web.Request) -> dict[str, Any]:
            del request
            return self.pool.pool_stats()

        async def _acquire(request: web.Request) -> Any:
            body = await request.json()
            if self._stopping:
                return web.Response(status=503, text="EnvServer is stopping.")
            requested_name = body.get("pool") or body.get("name")
            client_id = self._normalize_client_id(body.get("client_id"))
            group_id = body.get("group_id")
            self._touch_client(client_id)
            if not isinstance(self.pool, MultiEnvPool):
                if requested_name is not None and requested_name != self.pool.name:
                    return web.Response(
                        status=400,
                        text=(
                            f"EnvServer serves {self.pool.name!r}, "
                            f"cannot acquire {requested_name!r}."
                        ),
                    )
            if self._is_vector_pool():
                async with self._pool_lock:
                    if self._batch_owner is not None and self._batch_owner != client_id:
                        if self._is_client_expired(self._batch_owner):
                            self._batch_owner = None
                            await self.pool.release_batch_sessions()
                        else:
                            return web.Response(
                                status=409,
                                text=(
                                    f"Vector simulator {self.pool.name!r} is owned "
                                    f"by batch client {self._batch_owner!r}; release "
                                    f"it before acquiring a lease as {client_id!r}."
                                ),
                            )
            try:
                if isinstance(self.pool, MultiEnvPool):
                    try:
                        sess = await self.pool.acquire(
                            pool=str(requested_name) if requested_name else None,
                            task=body.get("task"),
                            group_id=group_id,
                        )
                    except KeyError as exc:
                        return web.Response(status=400, text=str(exc))
                else:
                    sess = await self.pool.acquire(
                        task=body.get("task"), group_id=group_id
                    )
            except RuntimeError as exc:
                if self._stopping:
                    return web.Response(status=503, text=str(exc))
                raise
            if (
                self._stopping
                or request.transport is None
                or request.transport.is_closing()
            ):
                with contextlib.suppress(Exception):
                    await asyncio.shield(sess.close())
                return web.Response(status=503, text="EnvServer is stopping.")
            if self._is_vector_pool():
                async with self._pool_lock:
                    if (
                        self._batch_owner is not None
                        and self._batch_owner != client_id
                        and not self._is_client_expired(self._batch_owner)
                    ):
                        with contextlib.suppress(Exception):
                            await asyncio.shield(sess.close())
                        return web.Response(
                            status=409,
                            text=(
                                f"Vector simulator {self.pool.name!r} is owned "
                                f"by batch client {self._batch_owner!r}."
                            ),
                        )
            self._touch_client(client_id)
            self._leases[sess.session_id] = sess
            self._lease_owner[sess.session_id] = client_id
            resp = web.json_response(
                {
                    "lease_id": sess.session_id,
                    "sandbox": sess.sandbox_name,
                    "worker_url": self._advertise_url,
                }
            )
            try:
                await resp.prepare(request)
                await resp.write_eof()
            except BaseException:
                self._leases.pop(sess.session_id, None)
                self._lease_owner.pop(sess.session_id, None)
                with contextlib.suppress(Exception):
                    await asyncio.shield(sess.close())
                raise
            return resp

        async def _cancel_group(request: web.Request) -> dict[str, Any]:
            body = await request.json()
            cid = self._normalize_client_id(body.get("client_id"))
            self._touch_client(cid)
            group_id = str(body["group_id"])
            cancelled = 0
            for lid, sess in list(self._leases.items()):
                if sess.group_id == group_id and self._lease_owner.get(lid) == cid:
                    self._leases.pop(lid, None)
                    self._lease_owner.pop(lid, None)
                    with contextlib.suppress(Exception):
                        await sess.close()
                    cancelled += 1
            return {"cancelled": cancelled, "group_id": group_id}

        async def _release(request: web.Request) -> Any:
            body = await request.json()
            cid = self._normalize_client_id(body.get("client_id"))
            if body.get("batch"):
                released = 0
                async with self._pool_lock:
                    if (
                        self._batch_owner is not None
                        and self._batch_owner != cid
                        and not self._is_client_expired(self._batch_owner)
                    ):
                        return web.Response(
                            status=409,
                            text=(
                                f"Batch pool is owned by {self._batch_owner!r}, "
                                f"cannot release as {cid!r}."
                            ),
                        )
                    self._batch_owner = None
                    released = await self.pool.release_batch_sessions()
                return {"released_batch": released}
            lease_id = str(body["lease_id"])
            owner = self._lease_owner.get(lease_id)
            if owner is not None and cid != owner:
                return web.Response(
                    status=409,
                    text=f"Lease {lease_id!r} is owned by client {owner!r}, not {cid!r}.",
                )
            sess = self._leases.pop(lease_id, None)
            self._lease_owner.pop(lease_id, None)
            if sess is not None:
                await sess.close()
            return {"released": lease_id}

        async def _heartbeat(request: web.Request) -> dict[str, Any]:
            body = await request.json()
            client_id = str(body["client_id"])
            self._touch_client(client_id)
            return {"ok": True, "client_id": client_id}

        async def _prefetch(request: web.Request) -> dict[str, Any]:
            body = await request.json()
            self._touch_client(body.get("client_id"))
            await self.pool.prefetch(body.get("tasks") or [])
            return {"warm": self.pool.warm_count}

        async def _phase(request: web.Request) -> Any:
            body = await request.json()
            client_id = body.get("client_id")
            phase = body.get("phase")
            try:
                await self._run_batch_op_locked(
                    client_id, lambda: self.pool.on_phase_change(phase)
                )
            except RPCError as exc:
                return web.Response(status=exc.status, text=exc.message)
            return {"phase": phase}

        async def _exec(request: web.Request) -> Any:
            body = await request.json()
            client_id = body.get("client_id")
            self._touch_client(client_id)
            lease_id = str(body["lease_id"])
            sess, status, err = self._require_lease_for_client(lease_id, client_id)
            if sess is None:
                return web.Response(status=status, text=err)
            res = await sess.exec(
                body["command"],
                timeout_s=float(body.get("timeout_s", 30.0)),
                cwd=body.get("cwd"),
                env=body.get("env"),
            )
            return {
                "exit_code": res.exit_code,
                "stdout": res.stdout,
                "stderr": res.stderr,
                "timed_out": res.timed_out,
                "duration_s": res.duration_s,
            }

        async def _fork(request: web.Request) -> Any:
            body = await request.json()
            client_id = self._normalize_client_id(body.get("client_id"))
            self._touch_client(client_id)
            lease_id = str(body["lease_id"])
            sess, status, err = self._require_lease_for_client(lease_id, client_id)
            if sess is None:
                return web.Response(status=status, text=err)
            children = await sess.fork(int(body["n"]))
            if (
                self._stopping
                or request.transport is None
                or request.transport.is_closing()
            ):
                for child in children:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(child.close())
                return web.Response(status=503, text="EnvServer is stopping.")
            self._touch_client(client_id)
            out = []
            for child in children:
                self._leases[child.session_id] = child
                self._lease_owner[child.session_id] = client_id
                out.append(
                    {
                        "lease_id": child.session_id,
                        "sandbox": child.sandbox_name,
                        "worker_url": self._advertise_url,
                    }
                )
            resp = web.json_response({"leases": out})
            try:
                await resp.prepare(request)
                await resp.write_eof()
            except BaseException:
                for child in children:
                    self._leases.pop(child.session_id, None)
                    self._lease_owner.pop(child.session_id, None)
                    with contextlib.suppress(Exception):
                        await asyncio.shield(child.close())
                raise
            return resp

        async def _reset_frame(payload: dict[str, Any]) -> Any:
            client_id = payload.get("client_id")
            if payload.get("batch"):
                return await self._run_batch_op_locked(
                    client_id,
                    lambda: self.pool.reset(
                        seed=payload.get("seed"),
                        tasks=payload.get("tasks"),
                        batch_size=payload.get("num_envs"),
                    ),
                )
            self._touch_client(client_id)
            lease_id = str(payload["lease_id"])
            sess, status, err = self._require_lease_for_client(lease_id, client_id)
            if sess is None:
                raise RPCError(status, err)
            return await sess.reset(task=payload.get("task"), seed=payload.get("seed"))

        async def _step_frame(payload: dict[str, Any]) -> Any:
            client_id = payload.get("client_id")
            if payload.get("batch"):
                actions = self._coerce_vector_actions(payload["actions"])
                return await self._run_batch_op_locked(
                    client_id,
                    lambda: self.pool.step(actions, batch_size=payload.get("num_envs")),
                )
            self._touch_client(client_id)
            lease_id = str(payload["lease_id"])
            sess, status, err = self._require_lease_for_client(lease_id, client_id)
            if sess is None:
                raise RPCError(status, err)
            return await sess.step(payload["action"])

        async def _chunk_step_frame(payload: dict[str, Any]) -> Any:
            client_id = payload.get("client_id")
            target_pool: EnvPool | MultiEnvPool = self.pool
            if isinstance(target_pool, MultiEnvPool):
                pool_alias = payload.get("pool")
                if not pool_alias:
                    raise RPCError(
                        400, "chunk_step on MultiEnvPool requires 'pool' alias."
                    )
                try:
                    target_pool = target_pool.resolve_pool(str(pool_alias))
                except KeyError as exc:
                    raise RPCError(400, str(exc)) from exc
            actions = self._coerce_vector_actions(
                payload["actions"], target_pool=target_pool
            )
            return await self._run_batch_op_locked(
                client_id, lambda: target_pool.chunk_step(actions)
            )

        async def _update_reset_state_ids(request: web.Request) -> Any:
            body = await request.json()
            client_id = body.get("client_id")
            target_pool: EnvPool | MultiEnvPool = self.pool
            if isinstance(target_pool, MultiEnvPool):
                pool_alias = body.get("pool")
                if not pool_alias:
                    return web.Response(
                        status=400,
                        text="update_reset_state_ids on MultiEnvPool requires 'pool' alias.",
                    )
                try:
                    target_pool = target_pool.resolve_pool(str(pool_alias))
                except KeyError as exc:
                    return web.Response(status=400, text=str(exc))
            try:
                await self._run_batch_op_locked(
                    client_id, target_pool.update_reset_state_ids
                )
            except RPCError as exc:
                return web.Response(status=exc.status, text=exc.message)
            return {"ok": True}

        async def _set_is_start(request: web.Request) -> Any:
            body = await request.json()
            client_id = body.get("client_id")
            value = bool(body.get("value", True))
            target_pool: EnvPool | MultiEnvPool = self.pool
            if isinstance(target_pool, MultiEnvPool):
                pool_alias = body.get("pool")
                if not pool_alias:
                    return web.Response(
                        status=400,
                        text="set_is_start on MultiEnvPool requires 'pool' alias.",
                    )
                try:
                    target_pool = target_pool.resolve_pool(str(pool_alias))
                except KeyError as exc:
                    return web.Response(status=400, text=str(exc))
            try:
                await self._run_batch_op_locked(
                    client_id, lambda: target_pool.set_is_start(value)
                )
            except RPCError as exc:
                return web.Response(status=exc.status, text=exc.message)
            return {"ok": True}

        async def _evaluate(request: web.Request) -> Any:
            body = await request.json()
            client_id = body.get("client_id")
            self._touch_client(client_id)
            lease_id = str(body["lease_id"])
            sess, status, err = self._require_lease_for_client(lease_id, client_id)
            if sess is None:
                return web.Response(status=status, text=err)
            ev = await sess.evaluate()
            return {
                "score": float(ev.score),
                "passed": bool(ev.passed),
                "details": dict(ev.details),
            }

        async def _put_file_frame(payload: dict[str, Any]) -> dict[str, Any]:
            client_id = payload.get("client_id")
            self._touch_client(client_id)
            lease_id = str(payload["lease_id"])
            sess, status, err = self._require_lease_for_client(lease_id, client_id)
            if sess is None:
                raise RPCError(status, err)
            if "content_b64" in payload:
                raw_content = base64.b64decode(str(payload["content_b64"]))
            else:
                content = payload["content"]
                raw_content = (
                    content.encode("utf-8")
                    if isinstance(content, str)
                    else bytes(content)
                )
            await sess.put_file(str(payload["rel_path"]), raw_content)
            return {"ok": True}

        async def _get_file_frame(payload: dict[str, Any]) -> dict[str, Any]:
            client_id = payload.get("client_id")
            self._touch_client(client_id)
            lease_id = str(payload["lease_id"])
            sess, status, err = self._require_lease_for_client(lease_id, client_id)
            if sess is None:
                raise RPCError(status, err)
            content = await sess.get_file(str(payload["rel_path"]))
            return {"content": content}

        self._http.add_json_route("GET", "/health", _health)
        self._http.add_json_route("GET", "/stats", _stats)
        self._http.add_json_route("POST", "/acquire", _acquire)
        self._http.add_json_route("POST", "/release", _release)
        self._http.add_json_route("POST", "/cancel_group", _cancel_group)
        self._http.add_json_route("POST", "/heartbeat", _heartbeat)
        self._http.add_json_route("POST", "/prefetch", _prefetch)
        self._http.add_json_route("POST", "/phase", _phase)
        self._http.add_json_route("POST", "/exec", _exec)
        self._http.add_json_route("POST", "/evaluate", _evaluate)
        self._http.add_json_route("POST", "/fork", _fork)
        self._http.add_json_route(
            "POST", "/update_reset_state_ids", _update_reset_state_ids
        )
        self._http.add_json_route("POST", "/set_is_start", _set_is_start)
        self._http.add_frame_route("/reset", _reset_frame)
        self._http.add_frame_route("/step", _step_frame)
        self._http.add_frame_route("/chunk_step", _chunk_step_frame)
        self._http.add_frame_route("/put_file", _put_file_frame)
        self._http.add_frame_route("/get_file", _get_file_frame)

    async def start(self) -> None:
        """Start and pre-warm the underlying pool, then begin serving HTTP."""
        self._stopping = False
        await self.pool.start()
        try:
            await self._http.start()
        except BaseException:
            await self.pool.close()
            raise
        if self._reaper_task is None:
            self._reaper_task = asyncio.create_task(self._reaper_loop())

    async def stop(self) -> None:
        """Stop serving HTTP and cleanly release all pools and leases."""
        self._stopping = True
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
            self._reaper_task = None
        # Close active leases and the pool BEFORE shutting down aiohttp so any
        # in-flight POST /acquire blocked on _permit_cond wakes immediately
        # instead of stalling HTTPServer.close() until aiohttp's 60s timeout.
        try:
            for lease_id, sess in list(self._leases.items()):
                try:
                    await sess.close()
                except Exception as exc:
                    logger.warning(
                        "Closing lease %r during stop failed: %s", lease_id, exc
                    )
            self._leases.clear()
            self._lease_owner.clear()
            await self.pool.close()
        finally:
            await self._http.close()

    async def __aenter__(self) -> EnvServer:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.stop()

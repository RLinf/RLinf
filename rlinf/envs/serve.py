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
from collections.abc import Sequence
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

from .pool import EnvPool
from .session import EnvSession, StepResult

logger = get_logger()


@dataclass(frozen=True)
class EnvServeConfig:
    """Env-only config slice extracted from a training or standalone YAML."""

    env_name: str
    num_envs: int = 1
    runtime: str | None = None
    dir: str = ".rlinf"
    scratch_dir: str | None = None
    host: str = "0.0.0.0"
    port: int = 9090
    warm_size: int = 0
    cluster_slice: dict[str, Any] = field(default_factory=dict)
    env_cfg: dict[str, Any] = field(default_factory=dict)

    _SERVE_ONLY_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "name",
            "env_type",
            "num_envs",
            "total_num_envs",
            "runtime",
            "endpoint",
            "warm_size",
            "dir",
            "scratch_dir",
            "transport",
            "transport_compression",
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
        repo_root = Path(__file__).resolve().parents[2]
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
                        result[section] = {"model": {"policy_setup": policy_setup}}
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
    def from_yaml(
        cls,
        config_path: str | Path,
        *,
        mode: str = "train",
        host_override: str | None = None,
        port_override: int | None = None,
        dir_override: str | None = None,
        overrides: Sequence[str] | None = None,
    ) -> EnvServeConfig:
        """Slice ``env.*`` and env-related ``cluster.*`` from a YAML file.

        Supports both plain standalone YAMLs and Hydra training YAMLs (resolving
        ``defaults:`` and optional CLI ``overrides``). Ignores ``actor``,
        ``rollout``, ``algorithm``, ``data``, and ``runner`` sections so a full
        training YAML can launch ``rlinf env serve`` directly without model
        checkpoints or training dependencies.
        """
        from rlinf.config import resolve_embodied_env_defaults

        raw = cls._load_yaml_or_hydra(Path(config_path), overrides=overrides)
        env_block = raw.get("env")
        if not isinstance(env_block, dict):
            raise ValueError(f"Missing 'env' section in {config_path}.")

        mode_block = (
            env_block.get(mode) if isinstance(env_block.get(mode), dict) else env_block
        )
        env_name = mode_block.get("name") or mode_block.get("env_type")
        if not env_name:
            raise ValueError(
                f"Expected 'env.{mode}.name' (or 'env_type') in {config_path}."
            )
        num_envs = int(
            mode_block.get("num_envs") or mode_block.get("total_num_envs") or 1
        )
        runtime = mode_block.get("runtime")
        if runtime is None:
            runtime = env_block.get("runtime")
        env_dir = (
            str(dir_override)
            if dir_override is not None
            else str(mode_block.get("dir") or env_block.get("dir") or ".rlinf")
        )
        scratch_dir = mode_block.get("scratch_dir")
        if scratch_dir is None:
            scratch_dir = env_block.get("scratch_dir")
        raw_warm_size = mode_block.get("warm_size")
        if raw_warm_size is None:
            raw_warm_size = env_block.get("warm_size")
        warm_size = num_envs if raw_warm_size is None else int(raw_warm_size)

        host = "0.0.0.0"
        port = 9090
        endpoint = mode_block.get("endpoint")
        if endpoint is None:
            endpoint = env_block.get("endpoint")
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
                first_parsed = urlparse(str(endpoint[0]))
                if first_parsed.port is not None:
                    port = first_parsed.port
                if first_parsed.hostname:
                    host = first_parsed.hostname
            else:
                raise ValueError(f"Expected HTTP/HTTPS env.endpoint, got {endpoint!r}.")
        if host_override is not None:
            host = host_override
        if port_override is not None:
            port = port_override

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

        extra_cfg = {
            k: v for k, v in mode_block.items() if k not in cls._SERVE_ONLY_KEYS
        }
        resolve_embodied_env_defaults(str(env_name), extra_cfg, raw, mode=mode)

        return cls(
            env_name=str(env_name),
            num_envs=num_envs,
            runtime=str(runtime) if runtime is not None else None,
            dir=env_dir,
            scratch_dir=str(scratch_dir) if scratch_dir is not None else None,
            host=host,
            port=port,
            warm_size=warm_size,
            cluster_slice=cluster_slice,
            env_cfg=extra_cfg,
        )


class EnvServer:
    """Standalone pre-warmed HTTP + Connection binary-frame environment server."""

    def _coerce_vector_actions(self, actions: Any) -> Any:
        """Convert plain JSON numeric lists to tensors only for vector pools, preserving dtype."""
        if not isinstance(actions, list) or not actions:
            return actions
        if self.pool._vec_env is None and (
            self.pool._manifest is None or self.pool._manifest.mode != "vector"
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
        pool: EnvPool,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        advertise_url: str | None = None,
        lease_ttl_s: float = 300.0,
        reap_interval_s: float | None = None,
        compression: CompressionCodec = "none",
    ) -> None:
        self.pool = pool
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
            overrides=overrides,
        )
        placement = (
            cfg.cluster_slice.get("env_placement") if cluster is not None else None
        )
        pool = EnvPool(
            cfg.env_name,
            num_envs=cfg.num_envs,
            runtime=cfg.runtime,
            dir=cfg.dir,
            cluster=cluster,
            placement=placement,
            scratch_dir=cfg.scratch_dir,
            env_cfg=cfg.env_cfg,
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

    def _register_routes(self) -> None:
        async def _health(request: web.Request) -> dict[str, Any]:
            del request
            return {
                "status": "ok",
                "env": self.pool.name,
                "num_envs": self.pool.num_envs,
                "warm": self.pool.warm_count,
                "active": len(self._leases),
                "transport": self._http.transport_capabilities(),
            }

        async def _acquire(request: web.Request) -> Any:
            if self._stopping:
                return web.Response(status=503, text="EnvServer is stopping.")
            body = await request.json()
            if self._stopping:
                return web.Response(status=503, text="EnvServer is stopping.")
            requested_name = body.get("name")
            if requested_name is not None and requested_name != self.pool.name:
                return web.Response(
                    status=400,
                    text=(
                        f"EnvServer serves {self.pool.name!r}, "
                        f"cannot acquire {requested_name!r}."
                    ),
                )
            client_id = str(body.get("client_id", "default"))
            self._touch_client(client_id)
            try:
                sess = await self.pool.acquire(task=body.get("task"))
            except RuntimeError as exc:
                if self._stopping:
                    return web.Response(status=503, text=str(exc))
                raise
            if self._stopping:
                with contextlib.suppress(Exception):
                    await sess.close()
                return web.Response(status=503, text="EnvServer is stopping.")
            self._touch_client(client_id)
            self._leases[sess.session_id] = sess
            self._lease_owner[sess.session_id] = client_id
            return {
                "lease_id": sess.session_id,
                "runtime": sess.runtime_name,
                "worker_url": self._advertise_url,
            }

        async def _release(request: web.Request) -> dict[str, Any]:
            body = await request.json()
            if body.get("batch"):
                client_id = body.get("client_id")
                released = 0
                async with self._pool_lock:
                    if client_id is None or self._batch_owner in (None, str(client_id)):
                        self._batch_owner = None
                        released = await self.pool.release_batch_sessions()
                return {"released_batch": released}
            lease_id = str(body["lease_id"])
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

        async def _phase(request: web.Request) -> dict[str, Any]:
            body = await request.json()
            self._touch_client(body.get("client_id"))
            async with self._pool_lock:
                await self.pool.on_phase_change(body["phase"])
            return {"phase": body["phase"]}

        async def _exec(request: web.Request) -> Any:
            body = await request.json()
            self._touch_client(body.get("client_id"))
            lease_id = str(body["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                return web.Response(status=404, text=f"Unknown lease {lease_id!r}")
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
            client_id = str(body.get("client_id", "default"))
            self._touch_client(client_id)
            lease_id = str(body["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                return web.Response(status=404, text=f"Unknown lease {lease_id!r}")
            children = await sess.fork(int(body["n"]))
            self._touch_client(client_id)
            out = []
            for child in children:
                self._leases[child.session_id] = child
                self._lease_owner[child.session_id] = client_id
                out.append(
                    {
                        "lease_id": child.session_id,
                        "runtime": child.runtime_name,
                        "worker_url": self._advertise_url,
                    }
                )
            return {"leases": out}

        async def _reset_frame(payload: dict[str, Any]) -> Any:
            client_id = payload.get("client_id")
            self._touch_client(client_id)
            if payload.get("batch"):
                async with self._pool_lock:
                    if client_id:
                        self._batch_owner = str(client_id)
                    return await self.pool.reset(
                        seed=payload.get("seed"), tasks=payload.get("tasks")
                    )
            lease_id = str(payload["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                raise RPCError(404, f"Unknown lease {lease_id!r}")
            return await sess.reset(task=payload.get("task"), seed=payload.get("seed"))

        async def _step_frame(payload: dict[str, Any]) -> Any:
            client_id = payload.get("client_id")
            self._touch_client(client_id)
            if payload.get("batch"):
                actions = self._coerce_vector_actions(payload["actions"])
                async with self._pool_lock:
                    if client_id:
                        self._batch_owner = str(client_id)
                    return await self.pool.step(actions)
            lease_id = str(payload["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                raise RPCError(404, f"Unknown lease {lease_id!r}")
            return await sess.step(payload["action"])

        async def _chunk_step_frame(payload: dict[str, Any]) -> Any:
            self._touch_client(payload.get("client_id"))
            actions = self._coerce_vector_actions(payload["actions"])
            async with self._pool_lock:
                return await self.pool.chunk_step(actions)

        async def _update_reset_state_ids(request: web.Request) -> dict[str, Any]:
            body = await request.json()
            self._touch_client(body.get("client_id"))
            async with self._pool_lock:
                await self.pool.update_reset_state_ids()
            return {"ok": True}

        async def _set_is_start(request: web.Request) -> dict[str, Any]:
            body = await request.json()
            self._touch_client(body.get("client_id"))
            async with self._pool_lock:
                await self.pool.set_is_start(bool(body.get("value", True)))
            return {"ok": True}

        async def _put_file_frame(payload: dict[str, Any]) -> dict[str, Any]:
            self._touch_client(payload.get("client_id"))
            lease_id = str(payload["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                raise RPCError(404, f"Unknown lease {lease_id!r}")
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
            self._touch_client(payload.get("client_id"))
            lease_id = str(payload["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                raise RPCError(404, f"Unknown lease {lease_id!r}")
            content = await sess.get_file(str(payload["rel_path"]))
            return {"content": content}

        self._http.add_json_route("GET", "/health", _health)
        self._http.add_json_route("POST", "/acquire", _acquire)
        self._http.add_json_route("POST", "/release", _release)
        self._http.add_json_route("POST", "/heartbeat", _heartbeat)
        self._http.add_json_route("POST", "/prefetch", _prefetch)
        self._http.add_json_route("POST", "/phase", _phase)
        self._http.add_json_route("POST", "/exec", _exec)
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

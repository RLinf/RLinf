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
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlparse

import torch
import yaml
from aiohttp import web

from rlinf.scheduler.transport import (
    BinaryFrameCodec,
    BinaryWebSocket,
    CompressionCodec,
    HTTPTransportServer,
)
from rlinf.utils.logging import get_logger

from .pool import EnvPool, MultiEnvPool
from .session import EnvSession, StepResult
from .tuning import TuningSpec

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
    tuning: dict[str, Any] | None = None
    sub_envs: dict[str, EnvServeConfig] = field(default_factory=dict)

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
            "transport_compression",
            "tuning",
            "envs",
        }
    )

    @staticmethod
    def _load_yaml_or_hydra(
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

        try:
            GlobalHydra.instance().clear()
            with initialize_config_dir(
                version_base="1.1", config_dir=str(resolved_path.parent)
            ):
                cfg = compose(
                    config_name=resolved_path.stem,
                    overrides=list(overrides or ()),
                )
            container = OmegaConf.to_container(cfg, resolve=True)
            if not isinstance(container, dict):
                raise ValueError(
                    f"Expected composed Hydra config dict from {config_path}, got {type(container).__name__}."
                )
            return container
        finally:
            GlobalHydra.instance().clear()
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
        overrides: Sequence[str] | None = None,
    ) -> EnvServeConfig:
        """Slice ``env.*`` and env-related ``cluster.*`` from a YAML file.

        Supports both plain standalone YAMLs and Hydra training YAMLs (resolving
        ``defaults:`` and optional CLI ``overrides``), as well as heterogeneous
        ``env.<mode>.envs`` multi-env blocks. Ignores ``actor``, ``rollout``,
        ``algorithm``, ``data``, and ``runner`` sections so a full training YAML
        can launch ``rlinf env serve`` directly without model checkpoints.
        """
        from rlinf.config import resolve_embodied_env_defaults

        raw = cls._load_yaml_or_hydra(Path(config_path), overrides=overrides)
        env_block = raw.get("env")
        if not isinstance(env_block, dict):
            raise ValueError(f"Missing 'env' section in {config_path}.")

        mode_block = (
            env_block.get(mode) if isinstance(env_block.get(mode), dict) else env_block
        )
        env_dir = str(env_block.get("dir", ".rlinf"))
        scratch_dir = env_block.get("scratch_dir")

        host = "0.0.0.0"
        port = 9090
        endpoint = mode_block.get("endpoint") or env_block.get("endpoint")
        if endpoint:
            parsed = urlparse(str(endpoint))
            if parsed.scheme not in ("http", "https"):
                raise ValueError(f"Expected HTTP/HTTPS env.endpoint, got {endpoint!r}.")
            if parsed.port is not None:
                port = parsed.port
            if parsed.hostname:
                host = parsed.hostname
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
        if isinstance(placement, dict) and "env" in placement:
            cluster_slice["env_placement"] = placement["env"]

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
                sub_name = sub_block.get("name") or sub_block.get("env_type") or alias
                sub_num = int(
                    sub_block.get("num_envs") or sub_block.get("total_num_envs") or 1
                )
                sub_warm = int(sub_block.get("warm_size", sub_num))
                sub_extra = {
                    k: v for k, v in sub_block.items() if k not in cls._SERVE_ONLY_KEYS
                }
                resolve_embodied_env_defaults(str(sub_name), sub_extra, raw)
                base_tuning_raw = env_block.get("tuning")
                mode_tuning_raw = mode_block.get("tuning")
                sub_tuning_raw = sub_block.get("tuning")
                merged_tuning: TuningSpec | None = None
                for raw_t in (base_tuning_raw, mode_tuning_raw, sub_tuning_raw):
                    if isinstance(raw_t, dict):
                        spec_t = TuningSpec.from_dict(raw_t)
                        merged_tuning = (
                            spec_t
                            if merged_tuning is None
                            else merged_tuning.merge(spec_t)
                        )
                sub_tuning = (
                    merged_tuning.to_dict() if merged_tuning is not None else None
                )
                sub_configs[str(alias)] = cls(
                    env_name=str(sub_name),
                    num_envs=sub_num,
                    runtime=str(sub_block["runtime"])
                    if sub_block.get("runtime")
                    else None,
                    dir=str(sub_block.get("dir", env_dir)),
                    scratch_dir=str(sub_block["scratch_dir"])
                    if sub_block.get("scratch_dir")
                    else (str(scratch_dir) if scratch_dir else None),
                    host=host,
                    port=port,
                    warm_size=sub_warm,
                    cluster_slice=cluster_slice,
                    env_cfg=sub_extra,
                    tuning=sub_tuning,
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
                cluster_slice=cluster_slice,
                sub_envs=sub_configs,
            )

        env_name = mode_block.get("name") or mode_block.get("env_type")
        if not env_name:
            raise ValueError(
                f"Expected 'env.{mode}.name' (or 'env_type' or 'envs') in {config_path}."
            )
        num_envs = int(
            mode_block.get("num_envs") or mode_block.get("total_num_envs") or 1
        )
        runtime = mode_block.get("runtime")
        warm_size = int(mode_block.get("warm_size", num_envs))
        extra_cfg = {
            k: v for k, v in mode_block.items() if k not in cls._SERVE_ONLY_KEYS
        }
        resolve_embodied_env_defaults(str(env_name), extra_cfg, raw)
        raw_tuning = mode_block.get("tuning") or env_block.get("tuning")
        tuning_dict = dict(raw_tuning) if isinstance(raw_tuning, dict) else None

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
            tuning=tuning_dict,
        )


class EnvServer:
    """Standalone pre-warmed HTTP + WebSocket binary-frame environment server."""

    STEP_RESULT_WIRE_TAG: ClassVar[str] = "__rlinf_step_result__"

    @staticmethod
    def _is_numeric_nested_list(obj: Any) -> bool:
        if isinstance(obj, (int, float)) and not isinstance(obj, bool):
            return True
        if isinstance(obj, list) and obj:
            return EnvServer._is_numeric_nested_list(obj[0])
        return False

    @classmethod
    def _step_result_to_wire(cls, res: Any, *, tag: bool = True) -> Any:
        if isinstance(res, StepResult):
            out: dict[str, Any] = {
                "observation": res.observation,
                "reward": res.reward,
                "done": res.done,
                "truncated": res.truncated,
                "info": res.info,
            }
            if tag:
                out[cls.STEP_RESULT_WIRE_TAG] = True
            return out
        if isinstance(res, list):
            return [cls._step_result_to_wire(item, tag=tag) for item in res]
        if isinstance(res, dict):
            return {k: cls._step_result_to_wire(v, tag=tag) for k, v in res.items()}
        return res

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
        self.pool = pool
        self.lease_ttl_s = lease_ttl_s
        self._advertise_url = advertise_url.rstrip("/") if advertise_url else None
        self._reap_interval_s = (
            reap_interval_s
            if reap_interval_s is not None
            else max(0.05, min(lease_ttl_s / 2.0, 15.0))
        )
        self._codec = BinaryFrameCodec(compression=compression)
        self._http = HTTPTransportServer(host=host, port=port, codec=self._codec)
        self._leases: dict[str, EnvSession] = {}
        self._lease_owner: dict[str, str] = {}
        self._client_last_seen: dict[str, float] = {}
        self._reaper_task: asyncio.Task[None] | None = None
        self._register_routes()

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        *,
        mode: str = "train",
        host: str | None = None,
        port: int | None = None,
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
                        runtime=sub.runtime,
                        dir=sub.dir,
                        cluster=cluster,
                        placement=placement,
                        scratch_dir=sub.scratch_dir,
                        env_cfg=sub.env_cfg,
                        warm_size=sub.warm_size,
                        tuning=sub.tuning,
                    )
                    for alias, sub in cfg.sub_envs.items()
                }
            )
        else:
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
                tuning=cfg.tuning,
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
            if owner in expired_clients:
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
        post_now = time.monotonic()
        active_owners = set(self._lease_owner.values())
        for cid in expired_clients:
            last_seen = self._client_last_seen.get(cid)
            if (
                last_seen is not None
                and post_now - last_seen > self.lease_ttl_s
                and cid not in active_owners
            ):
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

        async def _stats(request: web.Request) -> dict[str, Any]:
            del request
            return self.pool.pool_stats()

        async def _acquire(request: web.Request) -> Any:
            body = await request.json()
            requested_name = body.get("pool") or body.get("name")
            client_id = str(body.get("client_id", "default"))
            group_id = body.get("group_id")
            self._touch_client(client_id)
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
                if requested_name is not None and requested_name != self.pool.name:
                    return web.Response(
                        status=400,
                        text=(
                            f"EnvServer serves {self.pool.name!r}, "
                            f"cannot acquire {requested_name!r}."
                        ),
                    )
                sess = await self.pool.acquire(task=body.get("task"), group_id=group_id)
            self._touch_client(client_id)
            self._leases[sess.session_id] = sess
            self._lease_owner[sess.session_id] = client_id
            return {
                "lease_id": sess.session_id,
                "runtime": sess.runtime_name,
                "worker_url": self._advertise_url,
            }

        async def _cancel_group(request: web.Request) -> dict[str, Any]:
            body = await request.json()
            self._touch_client(body.get("client_id"))
            group_id = str(body["group_id"])
            cancelled = 0
            for lid, sess in list(self._leases.items()):
                if sess.group_id == group_id:
                    self._leases.pop(lid, None)
                    self._lease_owner.pop(lid, None)
                    with contextlib.suppress(Exception):
                        await sess.close()
                    cancelled += 1
            return {"cancelled": cancelled, "group_id": group_id}

        async def _release(request: web.Request) -> dict[str, Any]:
            body = await request.json()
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

        async def _reset_frame(payload: dict[str, Any], request: web.Request) -> Any:
            tag = request.content_type == BinaryFrameCodec.CONTENT_TYPE
            self._touch_client(payload.get("client_id"))
            if payload.get("batch"):
                res = await self.pool.reset(
                    seed=payload.get("seed"), tasks=payload.get("tasks")
                )
                return self._step_result_to_wire(res, tag=tag)
            lease_id = str(payload["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                raise web.HTTPNotFound(text=f"Unknown lease {lease_id!r}")
            res = await sess.reset(task=payload.get("task"), seed=payload.get("seed"))
            return self._step_result_to_wire(res, tag=tag)

        async def _step_frame(payload: dict[str, Any], request: web.Request) -> Any:
            tag = request.content_type == BinaryFrameCodec.CONTENT_TYPE
            self._touch_client(payload.get("client_id"))
            if payload.get("batch"):
                actions = payload["actions"]
                if not tag and self._is_numeric_nested_list(actions):
                    actions = torch.as_tensor(actions, dtype=torch.float32)
                res = await self.pool.step(actions)
                return self._step_result_to_wire(res, tag=tag)
            lease_id = str(payload["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                raise web.HTTPNotFound(text=f"Unknown lease {lease_id!r}")
            res = await sess.step(payload["action"])
            return self._step_result_to_wire(res, tag=tag)

        async def _chunk_step_frame(
            payload: dict[str, Any], request: web.Request
        ) -> Any:
            self._touch_client(payload.get("client_id"))
            actions = payload["actions"]
            if request.content_type != BinaryFrameCodec.CONTENT_TYPE and isinstance(
                actions, list
            ):
                actions = torch.as_tensor(actions, dtype=torch.float32)
            target_pool = self.pool
            if isinstance(target_pool, MultiEnvPool):
                pool_alias = payload.get("pool")
                if not pool_alias:
                    raise web.HTTPBadRequest(
                        text="chunk_step on MultiEnvPool requires 'pool' alias."
                    )
                try:
                    target_pool = target_pool.resolve_pool(str(pool_alias))
                except KeyError as exc:
                    raise web.HTTPBadRequest(text=str(exc)) from exc
            return await target_pool.chunk_step(actions)

        async def _update_reset_state_ids(request: web.Request) -> Any:
            body = await request.json()
            self._touch_client(body.get("client_id"))
            target_pool = self.pool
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
            await target_pool.update_reset_state_ids()
            return {"ok": True}

        async def _set_is_start(request: web.Request) -> Any:
            body = await request.json()
            self._touch_client(body.get("client_id"))
            target_pool = self.pool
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
            await target_pool.set_is_start(bool(body.get("value", True)))
            return {"ok": True}

        async def _put_file_frame(
            payload: dict[str, Any], request: web.Request
        ) -> dict[str, Any]:
            del request
            self._touch_client(payload.get("client_id"))
            lease_id = str(payload["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                raise web.HTTPNotFound(text=f"Unknown lease {lease_id!r}")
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

        async def _get_file_frame(
            payload: dict[str, Any], request: web.Request
        ) -> dict[str, Any]:
            del request
            self._touch_client(payload.get("client_id"))
            lease_id = str(payload["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                raise web.HTTPNotFound(text=f"Unknown lease {lease_id!r}")
            content = await sess.get_file(str(payload["rel_path"]))
            return {"content": content}

        async def _ws_stream(ws: BinaryWebSocket, request: web.Request) -> None:
            del request
            while True:
                try:
                    msg = await ws.recv_frame()
                except EOFError:
                    break
                self._touch_client(msg.get("client_id"))
                op = msg.get("op")
                try:
                    if op == "step":
                        res = await self.pool.step(msg["actions"])
                        await ws.send_frame(self._step_result_to_wire(res))
                    elif op == "reset":
                        res = await self.pool.reset(
                            seed=msg.get("seed"), tasks=msg.get("tasks")
                        )
                        await ws.send_frame(self._step_result_to_wire(res))
                    else:
                        await ws.send_frame({"error": f"unknown op {op!r}"})
                except Exception as exc:
                    await ws.send_frame({"error": str(exc)})

        async def _evaluate(request: web.Request) -> Any:
            body = await request.json()
            self._touch_client(body.get("client_id"))
            lease_id = str(body["lease_id"])
            sess = self._leases.get(lease_id)
            if sess is None:
                return web.Response(status=404, text=f"Unknown lease {lease_id!r}")
            ev = await sess.evaluate()
            return {
                "score": float(ev.score),
                "passed": bool(ev.passed),
                "details": dict(ev.details),
            }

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
        self._http.add_ws_route("/ws", _ws_stream)

    async def start(self) -> None:
        """Start and pre-warm the underlying pool, then begin serving HTTP."""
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
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
            self._reaper_task = None
        try:
            await self._http.stop()
        finally:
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

    async def __aenter__(self) -> EnvServer:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        await self.stop()

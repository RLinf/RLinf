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

"""Multi-environment client router and EnvServer launcher for RUA white-box RL.

Uses RLinf's unified ``EnvServer`` / ``EnvClient`` architecture:

- Each simulator (``robot_use_libero``, ``robot_use_robodojo``, or any future
  registered ``Env``) runs behind its own ``EnvServer`` (either externally via
  ``rlinf env serve`` or launched across Ray cluster nodes by
  :func:`launch_rua_env_servers`).
- :class:`RuaEnvRouter` discovers shard URLs and metadata from each server's
  ``GET /health``, pins ``group_pinned`` environments (such as RoboDojo
  cohorts) deterministically by ``group_id``, and drives every episode over
  direct ``EnvClient`` HTTP / zero-pickle transport.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import random
import threading
import time
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from omegaconf import DictConfig, OmegaConf

from rlinf.envs import EnvClient, EnvServer, SandboxRegistry
from rlinf.scheduler import RPCError

logger = logging.getLogger(__name__)

__all__ = [
    "RuaEnvRouter",
    "RuaEpisodeSession",
    "close_rua_env_servers",
    "launch_rua_env_servers",
    "resolve_rua_envs_cfg",
]

_ENV_TYPE_ALIASES: dict[str, str] = {
    "libero_vlm": "robot_use_libero",
    "robodojo_vlm": "robot_use_robodojo",
}


def _to_plain(cfg: Any) -> dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, DictConfig):
        raw = OmegaConf.to_container(cfg, resolve=True)
        return dict(raw) if isinstance(raw, Mapping) else {}
    if isinstance(cfg, Mapping):
        return dict(cfg)
    return {}


def _canonical_env_type(raw_type: Any, env_name: str) -> str:
    if raw_type is not None and str(raw_type).strip():
        candidate = str(raw_type).strip()
        return _ENV_TYPE_ALIASES.get(candidate.lower(), candidate)
    return f"robot_use_{env_name}"


def _shard_index_for_group(group_id: str | int, num_shards: int) -> int:
    gid_str = str(group_id)
    try:
        return int(gid_str) % num_shards
    except ValueError:
        return zlib.crc32(gid_str.encode("utf-8")) % num_shards


@dataclass(frozen=True)
class _EnvDiscoveryInfo:
    head_url: str
    shard_urls: tuple[str, ...]
    group_pinned: bool
    embodiment: str


class RuaEpisodeSession:
    """One active RUA white-box agent episode backed by an ``EnvClient``."""

    def __init__(
        self,
        *,
        env_name: str,
        embodiment: str,
        client: Any,
        initial_obs: dict[str, Any],
        initial_info: dict[str, Any],
        group_id: int | str,
        group_pinned: bool = False,
    ) -> None:
        self.env_name = env_name
        self.embodiment = embodiment
        self._client = client
        self.initial_obs = dict(initial_obs)
        self.initial_info = dict(initial_info)
        self._group_id = group_id
        self._group_pinned = bool(group_pinned)
        self._closed = False

    async def query(self, query_req: dict[str, Any]) -> dict[str, Any]:
        """Run a zero-step read-only sensor query via ``EnvServer /rpc``."""
        if self._closed:
            return {"error": "episode_closed"}
        return dict(await self._client.query(query_req))

    async def step(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute one motion tool command and normalize the Gym 5-tuple reply."""
        if self._closed:
            return {
                "state": None,
                "feedback": None,
                "image_data": None,
                "done": True,
                "reward": 0.0,
                "success": False,
                "outcome": "already_done",
                "native_steps": 0,
            }
        raw = await self._client.step(action)
        if isinstance(raw, tuple) and len(raw) == 5:
            obs, reward, terminated, truncated, info = raw
            obs_d = dict(obs) if isinstance(obs, Mapping) else {}
            info_d = dict(info) if isinstance(info, Mapping) else {}
            done = bool(info_d.get("done", bool(terminated) or bool(truncated)))
            success = bool(info_d.get("success", float(reward) > 0.0))
            return {
                "state": obs_d.get("state"),
                "image_data": obs_d.get("image_data"),
                "feedback": obs_d.get("feedback", info_d.get("feedback")),
                "budget_left_pct": obs_d.get(
                    "budget_left_pct", info_d.get("budget_left_pct")
                ),
                "cameras": obs_d.get("cameras", info_d.get("cameras")),
                "done": done,
                "reward": float(reward),
                "success": success,
                "outcome": info_d.get("outcome"),
                "native_steps": int(info_d.get("native_steps", 0)),
                "remaining_native_budget": info_d.get("remaining_native_budget"),
                "env_end_reason": info_d.get("env_end_reason"),
                "progress_score": float(info_d.get("progress_score", 0.0)),
                "task_score": float(info_d.get("task_score", 0.0)),
                "timing": info_d.get("timing"),
            }
        if isinstance(raw, Mapping):
            return dict(raw)
        raise TypeError(
            f"Unexpected EnvClient.step() result type: {type(raw).__name__}"
        )

    async def close(self) -> None:
        """Release the server allocation and close the client (idempotent)."""
        if self._closed:
            return
        self._closed = True
        try:
            with contextlib.suppress(Exception):
                await self._client.release()
        finally:
            with contextlib.suppress(Exception):
                await self._client.close()


class RuaEnvRouter:
    """Route RUA white-box episodes across one or more ``EnvServer`` endpoints.

    Discovers shard topology and ``group_pinned`` routing metadata once per
    environment via ``GET /health``:

    - ``group_pinned=True`` (e.g. ``robot_use_robodojo``): pins every trajectory
      of ``group_id`` deterministically to one shard so intra-group cohort
      barriers never split across nodes.
    - ``group_pinned=False`` (e.g. ``robot_use_libero``): lets ``EnvClient``
      distribute allocations across shards with jittered backoff retry on
      transient HTTP 409 capacity responses.
    """

    def __init__(
        self,
        endpoints: Mapping[str, str],
        *,
        timeout_s: float = 600.0,
        retry_interval_s: float = 0.05,
        wait_timeout_s: float = 600.0,
        client_factory: Optional[Callable[[str, float], Any]] = None,
    ) -> None:
        self._endpoints: dict[str, str] = {
            str(name).strip().lower(): str(url).rstrip("/")
            for name, url in endpoints.items()
            if str(url).strip()
        }
        self._timeout_s = float(timeout_s)
        self._retry_interval_s = float(retry_interval_s)
        self._wait_timeout_s = float(wait_timeout_s)
        self._client_factory = client_factory
        self._discovery: dict[str, _EnvDiscoveryInfo] = {}
        self._discovery_lock: Optional[asyncio.Lock] = None

    @property
    def endpoints(self) -> dict[str, str]:
        return dict(self._endpoints)

    def _make_client(self, url: str) -> Any:
        if self._client_factory is not None:
            return self._client_factory(url, self._timeout_s)
        return EnvClient(url, timeout_s=self._timeout_s)

    def _resolve_env_name(self, env_name: str) -> str:
        key = str(env_name).strip().lower()
        if key in self._endpoints:
            return key
        if len(self._endpoints) == 1:
            return next(iter(self._endpoints))
        raise KeyError(
            f"Unknown RUA environment {env_name!r}; configured endpoints: "
            f"{sorted(self._endpoints)}"
        )

    async def _discover(self, env_name: str) -> _EnvDiscoveryInfo:
        key = self._resolve_env_name(env_name)
        cached = self._discovery.get(key)
        if cached is not None:
            return cached
        if self._discovery_lock is None:
            self._discovery_lock = asyncio.Lock()
        async with self._discovery_lock:
            cached = self._discovery.get(key)
            if cached is not None:
                return cached
            head_url = self._endpoints[key]
            probe = self._make_client(head_url)
            try:
                health = await probe.health()
            finally:
                with contextlib.suppress(Exception):
                    await probe.close()
            env_entries = health.get("envs") if isinstance(health, Mapping) else None
            shard_urls_list: list[str] = []
            if isinstance(env_entries, list):
                for entry in env_entries:
                    if isinstance(entry, Mapping) and entry.get("url"):
                        u = str(entry["url"]).rstrip("/")
                        if u not in shard_urls_list:
                            shard_urls_list.append(u)
            if not shard_urls_list:
                shard_urls_list = [head_url]
            spec_meta = (
                health.get("meta", {}).get("spec", {})
                if isinstance(health, Mapping)
                and isinstance(health.get("meta"), Mapping)
                else {}
            )
            info = _EnvDiscoveryInfo(
                head_url=head_url,
                shard_urls=tuple(shard_urls_list),
                group_pinned=bool(spec_meta.get("group_pinned", False)),
                embodiment=str(spec_meta.get("embodiment") or key).strip().lower(),
            )
            self._discovery[key] = info
            return info

    async def cancel_group(self, env_name: str, group_id: int | str) -> int:
        """Cancel all active allocations belonging to ``group_id`` on its owning shard(s)."""
        info = await self._discover(env_name)
        urls = (
            (info.shard_urls[_shard_index_for_group(group_id, len(info.shard_urls))],)
            if info.group_pinned
            else info.shard_urls
        )
        cancelled = 0
        for url in urls:
            client = self._make_client(url)
            try:
                cancelled += int(await client.cancel_group(str(group_id)))
            except Exception:
                pass
            finally:
                with contextlib.suppress(Exception):
                    await client.close()
        return cancelled

    async def open_episode(
        self,
        env_name: str,
        spec: Mapping[str, Any],
        *,
        group_id: int | str,
        group_size: int,
    ) -> RuaEpisodeSession:
        """Allocate an env handle on ``env_name``'s ``EnvServer`` and reset the episode."""
        info = await self._discover(env_name)
        target_url = (
            info.shard_urls[_shard_index_for_group(group_id, len(info.shard_urls))]
            if info.group_pinned
            else info.head_url
        )
        options = {
            **dict(spec),
            "group_id": group_id,
            "group_size": int(group_size),
        }
        deadline = time.monotonic() + self._wait_timeout_s
        backoff = self._retry_interval_s

        while True:
            client = self._make_client(target_url)
            try:
                obs, reset_info = await client.reset(
                    options=options,
                    group_id=str(group_id),
                )
                embodiment = (
                    str(
                        spec.get("embodiment")
                        or (
                            reset_info.get("embodiment")
                            if isinstance(reset_info, Mapping)
                            else None
                        )
                        or info.embodiment
                    )
                    .strip()
                    .lower()
                )
                return RuaEpisodeSession(
                    env_name=env_name,
                    embodiment=embodiment,
                    client=client,
                    initial_obs=dict(obs) if isinstance(obs, Mapping) else {"obs": obs},
                    initial_info=dict(reset_info)
                    if isinstance(reset_info, Mapping)
                    else {},
                    group_id=group_id,
                    group_pinned=info.group_pinned,
                )
            except RPCError as exc:
                msg_lower = str(exc).lower()
                is_cancelled_or_expired = (
                    exc.status == 410
                    or "cancelled" in msg_lower
                    or "expired" in msg_lower
                )
                if (
                    exc.status == 409
                    and not is_cancelled_or_expired
                    and time.monotonic() < deadline
                ):
                    with contextlib.suppress(Exception):
                        await client.close()
                    await asyncio.sleep(backoff * (0.75 + 0.5 * random.random()))
                    backoff = min(backoff * 1.5, 0.5)
                    continue
                try:
                    if info.group_pinned and not is_cancelled_or_expired:
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(
                                client.cancel_group(str(group_id)),
                                timeout=15.0,
                            )
                finally:
                    with contextlib.suppress(Exception):
                        await client.close()
                raise
            except asyncio.CancelledError:
                try:
                    if info.group_pinned:
                        with contextlib.suppress(Exception, asyncio.CancelledError):
                            await asyncio.wait_for(
                                client.cancel_group(str(group_id)),
                                timeout=15.0,
                            )
                finally:
                    with contextlib.suppress(Exception, asyncio.CancelledError):
                        await asyncio.wait_for(client.close(), timeout=5.0)
                raise
            except BaseException:
                try:
                    if info.group_pinned:
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(
                                client.cancel_group(str(group_id)),
                                timeout=15.0,
                            )
                finally:
                    with contextlib.suppress(Exception):
                        await client.close()
                raise


def resolve_rua_envs_cfg(cfg: Any) -> dict[str, dict[str, Any]]:
    """Normalize multi-env ``envs:`` YAML or Stage 1/2 ``tools.embodied_env`` config.

    Returns a mapping ``{env_name: normalized_env_spec_dict}`` where each entry
    contains ``env_type``, ``embodiment``, ``endpoint``, ``node_ranks``,
    ``num_envs``, ``mix_weight``, ``sandbox``, ``python``, ``dir``,
    ``idle_timeout_s``, and ``env_cfg``.
    """
    raw_envs = _to_plain(
        OmegaConf.select(cfg, "envs", default=None)
        if isinstance(cfg, DictConfig)
        else (cfg.get("envs") if isinstance(cfg, Mapping) else None)
    )
    if raw_envs:
        resolved: dict[str, dict[str, Any]] = {}
        for name, entry_raw in raw_envs.items():
            entry = _to_plain(entry_raw)
            if not entry.get("enabled", True):
                continue
            env_name = str(name).strip().lower()
            env_type = _canonical_env_type(entry.get("env_type"), env_name)
            default_emb = (
                "robodojo"
                if "robodojo" in env_type.lower() or env_name == "robodojo"
                else (
                    "libero"
                    if "libero" in env_type.lower() or env_name == "libero"
                    else env_name
                )
            )
            embodiment = str(entry.get("embodiment") or default_emb).strip().lower()
            default_timeout = 600.0 if embodiment == "robodojo" else 300.0
            resolved[env_name] = {
                "env_name": env_name,
                "env_type": env_type,
                "embodiment": embodiment,
                "endpoint": entry.get("endpoint"),
                "node_ranks": entry.get("node_ranks"),
                "num_envs": int(entry.get("num_envs", 128)),
                "mix_weight": float(entry.get("mix_weight", 1.0)),
                "dir": str(entry.get("dir", ".rlinf")),
                "sandbox": entry.get("sandbox"),
                "python": entry.get("python"),
                "idle_timeout_s": float(entry.get("idle_timeout_s", default_timeout)),
                "env_cfg": dict(entry),
            }
        if resolved:
            return resolved

    # Single-env Stage 1/2 fallback from `tools.embodied_env` + `data`.
    data_cfg = _to_plain(
        OmegaConf.select(cfg, "data", default=None)
        if isinstance(cfg, DictConfig)
        else (cfg.get("data") if isinstance(cfg, Mapping) else None)
    )
    tool_cfg = _to_plain(
        OmegaConf.select(cfg, "tools.embodied_env", default=None)
        if isinstance(cfg, DictConfig)
        else (
            (cfg.get("tools") or {}).get("embodied_env")
            if isinstance(cfg, Mapping)
            else None
        )
    )
    model_emb = (
        str(
            OmegaConf.select(cfg, "rollout.model.embodiment", default="libero")
            if isinstance(cfg, DictConfig)
            else ((cfg.get("rollout") or {}).get("model") or {}).get(
                "embodiment", "libero"
            )
        )
        .strip()
        .lower()
    )
    algo_group_size = int(
        OmegaConf.select(cfg, "algorithm.group_size", default=8)
        if isinstance(cfg, DictConfig)
        else (cfg.get("algorithm") or {}).get("group_size", 8)
    )
    max_inflight_groups = int(
        OmegaConf.select(cfg, "rollout_buffer.max_inflight_groups", default=20)
        if isinstance(cfg, DictConfig)
        else (cfg.get("rollout_buffer") or {}).get("max_inflight_groups", 20)
    )

    synthesized: dict[str, dict[str, Any]] = {}
    rd_cfg = _to_plain(tool_cfg.get("robodojo"))
    rd_tasks = rd_cfg.get("tasks") or data_cfg.get("robodojo_tasks")
    has_rd = (
        bool(rd_cfg)
        or model_emb
        in (
            "robodojo",
            "mixed",
            "libero+robodojo",
            "libero_robodojo",
        )
        or rd_tasks is not None
    )
    has_libero = model_emb != "robodojo"

    rd_ratio = data_cfg.get("robodojo_mix_ratio")
    if has_libero and has_rd and rd_ratio is not None:
        ratio = float(rd_ratio)
        if not math.isfinite(ratio) or not (0.0 < ratio < 1.0):
            raise ValueError(
                f"data.robodojo_mix_ratio must be finite in (0, 1), got {rd_ratio!r}"
            )
        lib_weight = 1.0 - ratio
        rd_weight = ratio
    else:
        lib_weight = 1.0
        rd_weight = 1.0

    if has_libero:
        lib_env_cfg = {
            **{k: v for k, v in tool_cfg.items() if k != "robodojo"},
            "task_suite_name": data_cfg.get("task_suite_name", "libero_gso"),
            "task_id_filter": data_cfg.get("task_id_filter"),
            "specific_reset_id": data_cfg.get("specific_reset_id"),
        }
        lib_num_envs = int(
            tool_cfg.get(
                "num_envs",
                max(16, max_inflight_groups * algo_group_size),
            )
        )
        synthesized["libero"] = {
            "env_name": "libero",
            "env_type": "robot_use_libero",
            "embodiment": "libero",
            "endpoint": tool_cfg.get("endpoint"),
            "node_ranks": tool_cfg.get("node_ranks"),
            "num_envs": lib_num_envs,
            "mix_weight": lib_weight,
            "dir": str(tool_cfg.get("dir", ".rlinf")),
            "sandbox": tool_cfg.get("sandbox"),
            "python": tool_cfg.get("python"),
            "idle_timeout_s": float(tool_cfg.get("idle_timeout_s", 300.0)),
            "env_cfg": lib_env_cfg,
        }

    if has_rd:
        rd_env_cfg = {
            **rd_cfg,
            "tasks": rd_tasks or data_cfg.get("task_suite_name"),
            "seeds_path": rd_cfg.get("seeds_path") or data_cfg.get("seeds_path"),
            "num_layouts_per_task": int(
                rd_cfg.get(
                    "num_layouts_per_task",
                    data_cfg.get("num_layouts_per_task", 50),
                )
            ),
            "enable_depth_tools": bool(
                rd_cfg.get(
                    "enable_depth_tools",
                    tool_cfg.get("enable_depth_tools", True),
                )
            ),
            "overlay_coord_ruler": bool(
                rd_cfg.get(
                    "overlay_coord_ruler",
                    tool_cfg.get("overlay_coord_ruler", True),
                )
            ),
            "enable_zoom_crop": bool(
                rd_cfg.get(
                    "enable_zoom_crop",
                    tool_cfg.get("enable_zoom_crop", False),
                )
            ),
            "cohort_size": int(rd_cfg.get("cohort_size", algo_group_size)),
        }
        rd_num_envs = int(
            rd_cfg.get(
                "num_envs",
                max(64, max_inflight_groups * algo_group_size * 2),
            )
        )
        synthesized["robodojo"] = {
            "env_name": "robodojo",
            "env_type": "robot_use_robodojo",
            "embodiment": "robodojo",
            "endpoint": rd_cfg.get("endpoint"),
            "node_ranks": rd_cfg.get("node_ranks"),
            "num_envs": rd_num_envs,
            "mix_weight": rd_weight,
            "dir": str(rd_cfg.get("dir", ".rlinf")),
            "sandbox": rd_cfg.get("sandbox"),
            "python": None,
            "idle_timeout_s": float(rd_cfg.get("idle_timeout_s", 600.0)),
            "env_cfg": rd_env_cfg,
        }

    return synthesized


class _ManagedEnvServerLoop:
    """Background asyncio event loop hosting managed ``EnvServer`` instances."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _run() -> None:
            asyncio.set_event_loop(self._loop)
            ready.set()
            self._loop.run_forever()

        self._thread = threading.Thread(
            target=_run, name="rlinf-rua-env-servers", daemon=True
        )
        self._thread.start()
        ready.wait()
        self.servers: list[EnvServer] = []

    def run(self, coro: Any, *, timeout: float = 300.0) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return fut.result(timeout=timeout)
        except BaseException:
            fut.cancel()
            raise

    def close(self) -> None:
        for srv in reversed(self.servers):
            with contextlib.suppress(Exception):
                self.run(srv.close(), timeout=30.0)
        self.servers.clear()
        with contextlib.suppress(Exception):
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        if not self._thread.is_alive() and not self._loop.is_closed():
            with contextlib.suppress(Exception):
                self._loop.close()


def _resolve_advertised_head_url(raw_url: str, cluster: Any) -> str:
    """Replace wildcard ``0.0.0.0`` host with a cluster-routable head node IP."""
    parsed = urlparse(raw_url)
    if parsed.hostname not in ("0.0.0.0", "::", ""):
        return raw_url.rstrip("/")
    from rlinf.scheduler.transport.cpu_plane import SocketStreamIO

    head_ip = SocketStreamIO.resolve_local_ip(cluster.get_node_info(0).node_ip)
    return f"{parsed.scheme}://{head_ip}:{parsed.port}"


def _build_sandbox(spec: dict[str, Any], cfg: Any) -> Any:
    sb_raw = spec.get("sandbox")
    if isinstance(sb_raw, str):
        sandboxes_cfg = _to_plain(
            OmegaConf.select(cfg, "sandboxes", default=None)
            if isinstance(cfg, DictConfig)
            else (cfg.get("sandboxes") if isinstance(cfg, Mapping) else None)
        )
        sb_cfg = (
            sandboxes_cfg.get(sb_raw) if isinstance(sandboxes_cfg, Mapping) else None
        )
        if isinstance(sb_cfg, Mapping):
            return SandboxRegistry.from_config(sb_cfg)
        return SandboxRegistry.from_config({"type": sb_raw})
    if isinstance(sb_raw, Mapping):
        return SandboxRegistry.from_config(sb_raw)
    return None


def _resolve_server_python(spec: dict[str, Any]) -> Optional[str]:
    """Return the ``EnvServer`` interpreter override, leaving RoboDojo on the host venv.

    ``robot_use_robodojo`` hosts its lightweight ``EnvServer`` inside the caller's
    Python environment and spawns Isaac Sim cohort subprocesses from
    ``env_cfg["cohort_python"]``.
    """
    if str(spec.get("env_type", "")).lower() == "robot_use_robodojo":
        return None
    py_path = spec.get("python")
    return str(py_path) if py_path else None


def launch_rua_env_servers(
    cfg: Any,
    cluster: Any,
    rollout_node_ranks: list[int],
) -> tuple[dict[str, str], Optional[_ManagedEnvServerLoop]]:
    """Start (or attach to) one unified ``EnvServer`` per configured environment.

    Returns ``(env_endpoints, manager_handle)`` where ``env_endpoints`` maps
    each environment name (e.g. ``"libero"``, ``"robodojo"``) to its reachable
    HTTP discovery URL. Call :func:`close_rua_env_servers` in ``finally`` to
    shut down managed servers cleanly.
    """
    from rlinf.scheduler import NodePlacementStrategy

    envs_cfg = resolve_rua_envs_cfg(cfg)
    endpoints: dict[str, str] = {}
    manager: Optional[_ManagedEnvServerLoop] = None

    try:
        for env_name, spec in envs_cfg.items():
            ext_endpoint = spec.get("endpoint")
            if ext_endpoint:
                endpoints[env_name] = str(ext_endpoint).rstrip("/")
                logger.info(
                    "Using external EnvServer endpoint for %r: %s",
                    env_name,
                    endpoints[env_name],
                )
                continue

            if manager is None:
                manager = _ManagedEnvServerLoop()

            raw_nodes = spec.get("node_ranks")
            node_ranks = (
                [int(r) for r in raw_nodes]
                if raw_nodes is not None and len(raw_nodes) > 0
                else list(rollout_node_ranks)
            )
            placement = NodePlacementStrategy(list(dict.fromkeys(node_ranks)))
            sandbox = _build_sandbox(spec, cfg)
            python = _resolve_server_python(spec)

            server = EnvServer.from_name(
                spec["env_type"],
                num_envs=int(spec["num_envs"]),
                host="0.0.0.0",
                port=0,
                python=python,
                sandbox=sandbox,
                dir=spec["dir"],
                env_cfg=spec["env_cfg"],
                cluster=cluster,
                placement=placement,
                idle_timeout_s=float(spec["idle_timeout_s"]),
            )
            manager.servers.append(server)
            manager.run(server.start(), timeout=300.0)
            advertised = _resolve_advertised_head_url(server.url, cluster)
            endpoints[env_name] = advertised
            logger.info(
                "Launched EnvServer(%s -> %s) on nodes %s at %s (num_envs=%d)",
                env_name,
                spec["env_type"],
                node_ranks,
                advertised,
                spec["num_envs"],
            )
    except BaseException:
        if manager is not None:
            manager.close()
        raise

    return endpoints, manager


def close_rua_env_servers(manager: Optional[_ManagedEnvServerLoop]) -> None:
    """Shut down all managed ``EnvServer`` instances launched by the entry script."""
    if manager is not None:
        manager.close()

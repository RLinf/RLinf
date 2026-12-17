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

"""Simulator pool configuration, endpoint leasing, and session transport contract."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, runtime_checkable
from urllib.parse import urlsplit

import httpx
from omegaconf import DictConfig, OmegaConf, open_dict

logger = logging.getLogger(__name__)


class OpenedEpisode(NamedTuple):
    """Lease handle yielded by an :class:`EpisodeSessionPool` for one episode."""

    client: Any
    endpoint: str
    opening: dict[str, Any]
    images: list[bytes]


@runtime_checkable
class EpisodeSessionPool(Protocol):
    """Transport boundary separating ``RPentAgentLoopWorker`` from simulator hosting.

    ``RPentEpisodePool`` implements this contract over external HTTP
    ``rpent-r1 serve`` endpoints; future ``EnvServer`` / ``EnvClient`` hosting
    plugs into the same interface without altering the agent loop or scoring.
    """

    def open_episode(
        self,
        endpoints: str | Sequence[str],
        task: dict[str, Any],
        *,
        group_id: int | None = None,
        **open_options: Any,
    ) -> AbstractAsyncContextManager[OpenedEpisode]: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True)
class RPentSimulatorSpec:
    """Endpoints, data paths, and optional per-environment overrides for one pool."""

    name: str
    endpoints: tuple[str, ...]
    train_data_paths: str | list[str]
    rollout_groups: int | None = None
    sampling_groups: int | None = None
    sampling_episodes: int | None = None
    max_actions_per_call: int | None = None
    max_episode_steps: int | None = None
    image_size: int | None = None

    @property
    def endpoint(self) -> str:
        """Primary endpoint URL (backward-compatible single-endpoint accessor)."""
        return self.endpoints[0]


def validate_rpent_endpoints(services: Mapping[str, Sequence[str]]) -> None:
    """Validate simulator HTTP(S) URLs and reject duplicates across environments."""
    seen: set[tuple[str, str, int, str]] = set()
    for name, endpoints in services.items():
        if (
            not endpoints
            or isinstance(endpoints, str)
            or not isinstance(endpoints, Sequence)
        ):
            raise ValueError(f"{name} requires a non-empty list of simulator endpoints")
        for address in endpoints:
            if (
                not isinstance(address, str)
                or not address
                or any(c.isspace() for c in address)
            ):
                raise ValueError(f"{name} requires valid HTTP(S) simulator endpoints")
            url = urlsplit(address)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
                or url.port == 0
                or url.query
                or url.fragment
            ):
                raise ValueError(
                    f"{name} requires HTTP(S) simulator endpoints without query/fragment: {address!r}"
                )
            port = url.port or (443 if url.scheme == "https" else 80)
            key = (url.scheme, url.hostname, port, url.path.rstrip("/"))
            if key in seen:
                raise ValueError(
                    f"Simulator endpoints must be unique across environments ({name}: {address})"
                )
            seen.add(key)


def parse_rpent_endpoint_list(raw: Any, label: str) -> tuple[str, ...]:
    """Normalize a single URL, comma-separated URL string, or URL sequence."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        items = [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]
    elif isinstance(raw, Sequence):
        items = [str(part).strip().rstrip("/") for part in raw if str(part).strip()]
    else:
        raise ValueError(f"{label} must be a URL string or sequence, got {raw!r}")
    if not items:
        raise ValueError(f"{label} requires at least one HTTP(S) simulator endpoint")
    return tuple(items)


def episode_task(answer: str | list[str] | dict[str, Any]) -> dict[str, Any]:
    """Decode the JSON task manifest carried by one dataset item."""
    if isinstance(answer, dict):
        return dict(answer)
    if isinstance(answer, str):
        return json.loads(answer)
    if len(answer) != 1:
        raise ValueError(f"Expected 1 task manifest in answer, got {len(answer)}")
    return json.loads(answer[0])


def _positive_int(entry: Mapping[str, Any], name: str, key: str) -> int | None:
    value = entry.get(key)
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError(
            f"env.rpent.{name}.{key} must be a positive integer, got {value!r}"
        )
    return value


def parse_rpent_simulators(cfg: DictConfig) -> dict[str, RPentSimulatorSpec]:
    """Parse ``env.rpent`` simulator pools and validate per-env episode quotas."""
    settings = OmegaConf.select(cfg, "env.rpent", default=None)
    if not settings:
        return {}
    group_size = int(cfg.algorithm.group_size)
    rollout_total = int(cfg.data.rollout_batch_size)
    async_mode = bool(OmegaConf.select(cfg, "runner.async_mode", default=False))

    specs: dict[str, RPentSimulatorSpec] = {}
    rollout_ep_sum = 0
    has_rollout_ep = False
    for raw_name, entry in settings.items():
        name = str(raw_name)
        has_single = entry.get("endpoint") is not None
        has_multi = entry.get("endpoints") is not None
        if has_single and has_multi:
            raise ValueError(
                f"env.rpent.{name} cannot set both 'endpoint' and 'endpoints'."
            )
        if not has_single and not has_multi:
            raise ValueError(f"env.rpent.{name} requires 'endpoint' or 'endpoints'.")
        endpoints = parse_rpent_endpoint_list(
            entry["endpoints"] if has_multi else entry["endpoint"],
            f"env.rpent.{name}.{'endpoints' if has_multi else 'endpoint'}",
        )
        raw_paths = entry["train_data_paths"]
        paths: str | list[str] = (
            raw_paths if isinstance(raw_paths, str) else [str(p) for p in raw_paths]
        )

        rollout_ep = entry.get("rollout_episodes")
        rollout_groups: int | None = None
        if rollout_ep is not None:
            has_rollout_ep = True
            if (
                type(rollout_ep) is not int
                or (rollout_ep < 0 if async_mode else rollout_ep <= 0)
                or rollout_ep % group_size
            ):
                raise ValueError(
                    f"env.rpent.{name}.rollout_episodes must be a multiple of "
                    f"group_size={group_size}, got {rollout_ep!r}"
                )
            rollout_ep_sum += rollout_ep
            rollout_groups = rollout_ep // group_size

        sampling_ep = entry.get("sampling_episodes")
        sampling_groups: int | None = None
        if sampling_ep is not None:
            if (
                type(sampling_ep) is not int
                or sampling_ep <= 0
                or sampling_ep % group_size
            ):
                raise ValueError(
                    f"env.rpent.{name}.sampling_episodes must be a positive multiple "
                    f"of group_size={group_size}, got {sampling_ep!r}"
                )
            sampling_groups = sampling_ep // group_size

        specs[name] = RPentSimulatorSpec(
            name=name,
            endpoints=endpoints,
            train_data_paths=paths,
            rollout_groups=rollout_groups,
            sampling_groups=sampling_groups,
            sampling_episodes=sampling_ep,
            max_actions_per_call=_positive_int(entry, name, "max_actions_per_call"),
            max_episode_steps=_positive_int(entry, name, "max_episode_steps"),
            image_size=_positive_int(entry, name, "image_size"),
        )

    validate_rpent_endpoints({name: spec.endpoints for name, spec in specs.items()})

    if has_rollout_ep:
        max_allowed = rollout_total * group_size
        if async_mode and rollout_ep_sum > max_allowed:
            raise ValueError(
                f"sum(env.rpent.*.rollout_episodes) ({rollout_ep_sum}) exceeds "
                f"rollout_batch_size * group_size ({max_allowed})."
            )
        if not async_mode and rollout_ep_sum != max_allowed:
            raise ValueError(
                f"sum(env.rpent.*.rollout_episodes) ({rollout_ep_sum}) must equal "
                f"rollout_batch_size * group_size ({max_allowed}) in sync mode."
            )
    return specs


def apply_rpent_buffer_defaults(
    cfg: DictConfig, simulators: Mapping[str, RPentSimulatorSpec]
) -> None:
    """Populate generic ``rollout_buffer`` per-task caps from ``env.rpent`` when unset."""
    if not simulators or not OmegaConf.select(cfg, "runner.async_mode", default=False):
        return
    with open_dict(cfg):
        if cfg.get("rollout_buffer", None) is None:
            cfg.rollout_buffer = {}
        buf = cfg.rollout_buffer
        if not buf.get("min_groups_per_task") and all(
            spec.rollout_groups is not None for spec in simulators.values()
        ):
            buf.min_groups_per_task = {
                name: int(spec.rollout_groups) for name, spec in simulators.items()
            }
        if not buf.get("max_inflight_episodes_per_task") and any(
            spec.sampling_episodes is not None for spec in simulators.values()
        ):
            buf.max_inflight_episodes_per_task = {
                name: int(spec.sampling_episodes)
                for name, spec in simulators.items()
                if spec.sampling_episodes is not None
            }


def validate_rpent_pool_capacity(
    *,
    simulators: Mapping[str, RPentSimulatorSpec],
    default_endpoints: Sequence[str] = (),
    rollout_episodes: int,
    group_size: int,
    num_agent_workers: int = 1,
    episodes_per_worker: int | None = None,
    max_inflight_episodes: int | None = None,
    max_inflight_episodes_per_task: Mapping[str, int] | None = None,
    fetch_health: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Probe RPent ``/health`` endpoints and verify total healthy capacity >= demand.

    Reads RPent's ``EpisodeService.health()`` contract (``healthy``, ``capacity``,
    ``active_sessions``, optional ``busy`` and ``environment``) directly rather
    than legacy ``workers_total``. Distinguishes insufficient capacity (raises
    ``RuntimeError``) from temporary busyness (logs a warning).
    """
    if fetch_health is None:

        def fetch_health(endpoint: str) -> Mapping[str, Any]:
            resp = httpx.get(f"{endpoint}/health", timeout=15.0, trust_env=False)
            resp.raise_for_status()
            return resp.json()

    demands: list[tuple[str, tuple[str, ...], int]] = []
    if simulators:
        validate_rpent_endpoints(
            {name: spec.endpoints for name, spec in simulators.items()}
        )
        for name, spec in simulators.items():
            if spec.sampling_episodes is not None:
                nominal = spec.sampling_episodes
            elif spec.rollout_groups is not None:
                nominal = max(group_size, spec.rollout_groups * group_size)
            else:
                nominal = rollout_episodes
            cap: int | None = None
            if (
                max_inflight_episodes_per_task
                and name in max_inflight_episodes_per_task
            ):
                cap = int(max_inflight_episodes_per_task[name])
            if max_inflight_episodes is not None:
                cap = (
                    int(max_inflight_episodes)
                    if cap is None
                    else min(cap, int(max_inflight_episodes))
                )
            required = min(nominal, cap) if cap is not None else nominal
            demands.append((name, spec.endpoints, required))
    elif default_endpoints:
        norm_defaults = tuple(str(e).rstrip("/") for e in default_endpoints)
        validate_rpent_endpoints({"default": norm_defaults})
        required = (
            min(rollout_episodes, int(max_inflight_episodes))
            if max_inflight_episodes is not None
            else rollout_episodes
        )
        demands.append(("default", norm_defaults, required))

    if not demands:
        return {}

    total_nominal = sum(req for _, _, req in demands)
    total_required = (
        min(total_nominal, int(max_inflight_episodes))
        if max_inflight_episodes is not None
        else total_nominal
    )
    if episodes_per_worker is not None and episodes_per_worker > 0:
        total_groups = math.ceil(total_required / max(group_size, 1))
        per_worker_required = (
            math.ceil(total_groups / max(num_agent_workers, 1)) * group_size
        )
        if episodes_per_worker < per_worker_required:
            raise RuntimeError(
                f"tools.rpent.episodes_per_worker={episodes_per_worker} throttles "
                f"concurrent sampling (total demand={total_required} episodes across "
                f"{num_agent_workers} agentloop workers needs >= {per_worker_required} "
                f"episodes per worker, or set episodes_per_worker: null)."
            )

    statuses: dict[str, dict[str, Any]] = {}
    for name, endpoints, required in demands:
        total_capacity = 0
        idle_capacity = 0
        unhealthy: list[str] = []
        unreachable: list[str] = []
        endpoint_capacities: dict[str, int] = {}

        for ep in endpoints:
            try:
                health = fetch_health(ep)
            except Exception as exc:
                unreachable.append(f"{ep} ({exc})")
                continue
            reported_env = health.get("environment")
            if (
                name != "default"
                and isinstance(reported_env, str)
                and reported_env
                and reported_env != name
            ):
                raise RuntimeError(
                    f"RPent endpoint {ep}/health serves environment={reported_env!r}, "
                    f"expected {name!r}."
                )
            raw_cap = health.get("capacity")
            if type(raw_cap) is not int or raw_cap < 1:
                raise RuntimeError(
                    f"RPent endpoint {ep}/health must report a positive integer "
                    f"'capacity', got {health!r}."
                )
            if health.get("healthy", True) is False:
                unhealthy.append(ep)
                continue
            active = int(health.get("active_sessions", 0) or 0)
            busy = bool(health.get("busy", False))
            ep_idle = 0 if (busy and raw_cap == 1) else max(0, raw_cap - active)
            total_capacity += raw_cap
            idle_capacity += ep_idle
            endpoint_capacities[ep] = raw_cap

        if not endpoint_capacities and unreachable:
            raise RuntimeError(
                f"RPent simulator pool '{name}' has no reachable healthy endpoints: "
                f"{'; '.join(unreachable)}"
            )
        if total_capacity < required:
            extra = []
            if unhealthy:
                extra.append(f"unhealthy={unhealthy}")
            if unreachable:
                extra.append(f"unreachable={unreachable}")
            suffix = f" ({', '.join(extra)})" if extra else ""
            raise RuntimeError(
                f"RPent simulator pool '{name}' has healthy capacity={total_capacity} "
                f"across {len(endpoints)} endpoint(s), fewer than required={required} "
                f"(group_size={group_size}){suffix}."
            )
        if unhealthy or unreachable:
            logger.warning(
                "RPent simulator pool '%s' has degraded endpoints (healthy_capacity=%d, "
                "required=%d, unhealthy=%s, unreachable=%s)",
                name,
                total_capacity,
                required,
                unhealthy,
                unreachable,
            )
        if idle_capacity < required:
            logger.warning(
                "RPent simulator pool '%s' is temporarily busy: idle=%d < required=%d "
                "(healthy_capacity=%d)",
                name,
                idle_capacity,
                required,
                total_capacity,
            )
        statuses[name] = {
            "endpoints": list(endpoints),
            "required": required,
            "capacity": total_capacity,
            "idle": idle_capacity,
            "unhealthy": unhealthy,
            "endpoint_capacities": endpoint_capacities,
        }
    return statuses


class RPentEpisodePool:
    """Multi-endpoint ``EpisodeClient`` lease pool with 429/503 failover and cooldown.

    - Selects among an environment's endpoints using a rank-staggered round-robin
      cursor and local in-flight load, skipping cooled-down endpoints when
      healthy peers exist.
    - Retries only retryable ``open_session`` failures before any model turn hits
      ``SessionServer``: ``429 env_busy`` immediately rotates to the next
      endpoint without cooling down; ``503`` / transport failures place the
      failing endpoint in short cooldown and fail over to a peer.
    - Never mutates ``task['seed']`` and never replays actions after opening.
    - Always closes ``(chosen_endpoint, session_id)`` under ``asyncio.shield``
      before releasing the local endpoint occupancy slot.
    """

    def __init__(
        self,
        *,
        tool_timeout_s: float = 1800.0,
        open_timeout_s: float | None = 600.0,
        close_timeout_s: float = 120.0,
        episodes_per_worker: int | None = None,
        max_open_retries: int = 3,
        retry_backoff_s: float = 5.0,
        failover_cooldown_s: float = 15.0,
        rank: int = 0,
    ) -> None:
        self._tool_timeout_s = float(tool_timeout_s)
        self._open_timeout_s = None if open_timeout_s is None else float(open_timeout_s)
        self._close_timeout_s = float(close_timeout_s)
        self._sem = (
            asyncio.Semaphore(int(episodes_per_worker))
            if episodes_per_worker is not None and int(episodes_per_worker) > 0
            else None
        )
        self._max_open_retries = max(0, int(max_open_retries))
        self._retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._failover_cooldown_s = max(0.0, float(failover_cooldown_s))
        self._rank = max(0, int(rank))
        self._inflight: dict[str, int] = {}
        self._cooldown_until: dict[str, float] = {}
        self._rr_cursors: dict[tuple[str, ...], int] = {}
        self._http: httpx.AsyncClient | None = None
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from rpent.r1.client import EpisodeClient

            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(self._tool_timeout_s, connect=30.0),
                limits=httpx.Limits(
                    max_connections=256,
                    max_keepalive_connections=128,
                ),
                trust_env=False,
            )
            self._client = EpisodeClient(
                self._http, close_timeout_s=self._close_timeout_s
            )
        return self._client

    def _pick_endpoint(
        self, endpoints: tuple[str, ...], exclude: set[str], now: float
    ) -> str:
        n = len(endpoints)
        cursor = self._rr_cursors.get(endpoints, self._rank % n)
        self._rr_cursors[endpoints] = (cursor + 1) % n
        order = {ep: (idx - cursor) % n for idx, ep in enumerate(endpoints)}
        candidates = [ep for ep in endpoints if ep not in exclude]

        def _key(ep: str) -> tuple[int, int, int]:
            in_cooldown = 1 if now < self._cooldown_until.get(ep, 0.0) else 0
            load = self._inflight.get(ep, 0)
            return (in_cooldown, load, order[ep])

        return min(candidates, key=_key)

    async def aclose(self) -> None:
        http = self._http
        self._http = None
        self._client = None
        if http is not None:
            await http.aclose()

    @asynccontextmanager
    async def open_episode(
        self,
        endpoints: str | Sequence[str],
        task: dict[str, Any],
        *,
        group_id: int | None = None,
        **open_options: Any,
    ) -> AsyncIterator[OpenedEpisode]:
        """Acquire one simulator session across ``endpoints`` and shield its close."""
        from rpent.r1.client import EpisodeError

        if group_id is not None and "cohort_id" not in open_options:
            open_options["cohort_id"] = f"g{group_id}"

        pool_eps = (
            (endpoints.rstrip("/"),)
            if isinstance(endpoints, str)
            else tuple(str(e).rstrip("/") for e in endpoints if str(e).strip())
        )
        if not pool_eps or not pool_eps[0]:
            raise ValueError("open_episode requires at least one simulator endpoint")

        client = self._get_client()
        if self._sem is not None:
            await self._sem.acquire()
        try:
            deadline = (
                time.monotonic() + self._open_timeout_s
                if self._open_timeout_s is not None
                else None
            )
            non_busy_failures = 0
            sweep = 0
            last_exc: EpisodeError | None = None

            while True:
                tried: set[str] = set()
                saw_busy = False
                while len(tried) < len(pool_eps):
                    now = time.monotonic()
                    if deadline is not None:
                        remaining = deadline - now
                        if remaining <= 0:
                            if last_exc is not None:
                                raise last_exc
                            raise EpisodeError(
                                "Timed out waiting for an available simulator endpoint",
                                kind="env_setup",
                                retryable=True,
                            )
                        req_timeout: float | None = max(0.01, remaining)
                    else:
                        req_timeout = None

                    ep = self._pick_endpoint(pool_eps, tried, now)
                    tried.add(ep)
                    self._inflight[ep] = self._inflight.get(ep, 0) + 1
                    try:
                        opening = await client.open_session(
                            ep,
                            task,
                            open_timeout_s=req_timeout,
                            **open_options,
                        )
                    except EpisodeError as exc:
                        self._inflight[ep] = max(0, self._inflight.get(ep, 1) - 1)
                        if not exc.retryable:
                            raise
                        last_exc = exc
                        if exc.kind == "env_busy":
                            saw_busy = True
                            continue
                        non_busy_failures += 1
                        if self._failover_cooldown_s > 0.0:
                            self._cooldown_until[ep] = (
                                time.monotonic() + self._failover_cooldown_s
                            )
                        continue
                    except BaseException:
                        self._inflight[ep] = max(0, self._inflight.get(ep, 1) - 1)
                        raise

                    self._cooldown_until.pop(ep, None)
                    meta, images = opening
                    sid = meta["session_id"]
                    try:
                        yield OpenedEpisode(client, ep, meta, images)
                        return
                    finally:
                        try:
                            close_task = asyncio.create_task(
                                client.close_session(ep, sid)
                            )
                            try:
                                await asyncio.shield(close_task)
                            except asyncio.CancelledError:
                                with suppress(Exception):
                                    await close_task
                                raise
                            except EpisodeError:
                                if self._failover_cooldown_s > 0.0:
                                    self._cooldown_until[ep] = (
                                        time.monotonic() + self._failover_cooldown_s
                                    )
                        finally:
                            self._inflight[ep] = max(0, self._inflight.get(ep, 1) - 1)

                if not saw_busy and non_busy_failures > self._max_open_retries:
                    assert last_exc is not None
                    raise last_exc

                if self._retry_backoff_s <= 0.0:
                    await asyncio.sleep(0)
                else:
                    base = (
                        min(self._retry_backoff_s, 0.5)
                        if saw_busy and non_busy_failures == 0
                        else self._retry_backoff_s
                    )
                    cap = 5.0 if saw_busy and non_busy_failures == 0 else 30.0
                    delay = min(base * (2**sweep), cap) * random.uniform(0.8, 1.2)
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            assert last_exc is not None
                            raise last_exc
                        delay = min(delay, rem)
                    await asyncio.sleep(delay)
                sweep += 1
        finally:
            if self._sem is not None:
                self._sem.release()

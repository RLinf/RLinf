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

"""Shared shard topology aggregation and non-destructive metadata merging."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _as_device_list(value: Any) -> list[str | None] | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [str(item) if item is not None else None for item in value]
    return None


def _as_scalar_device(value: Any) -> str | None:
    if value is None or isinstance(value, (bytes, bytearray)):
        return None
    if isinstance(value, Sequence) and not isinstance(value, str):
        return None
    text = str(value).strip()
    return text or None


def merge_env_meta(
    base: Mapping[str, Any] | None,
    incoming: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge environment ``meta`` dicts without letting uninitialized shards clobber fields.

    - ``spec``: merges non-empty mappings so an uninitialized shard's ``{}`` never
      overwrites populated spec metadata.
    - ``supports_cooperative_stop``: boolean OR across shards.
    - ``device`` / ``devices``: preserves a scalar ``device`` when all known devices
      agree; switches to ``device=None`` with a ``devices`` list when multiple
      devices exist across instances or shards.
    """
    merged: dict[str, Any] = dict(base) if base else {}
    if not incoming:
        return merged

    for key, val in incoming.items():
        if key in ("spec", "supports_cooperative_stop", "device", "devices"):
            continue
        if val is None and merged.get(key) is not None:
            continue
        merged[key] = val

    # 1. spec: non-destructive dict merge.
    if "spec" in merged or "spec" in incoming:
        base_spec = merged.get("spec")
        spec_out: dict[str, Any] = (
            dict(base_spec) if isinstance(base_spec, Mapping) else {}
        )
        inc_spec = incoming.get("spec")
        if isinstance(inc_spec, Mapping) and inc_spec:
            spec_out.update(inc_spec)
        merged["spec"] = spec_out

    # 2. supports_cooperative_stop: boolean OR.
    if "supports_cooperative_stop" in merged or "supports_cooperative_stop" in incoming:
        merged["supports_cooperative_stop"] = bool(
            merged.get("supports_cooperative_stop", False)
        ) or bool(incoming.get("supports_cooperative_stop", False))

    # 3. device / devices: scalar when uniform, None + devices list when multi-device.
    if any(k in merged or k in incoming for k in ("device", "devices")):
        base_list = _as_device_list(merged.get("devices")) or _as_device_list(
            merged.get("device")
        )
        inc_list = _as_device_list(incoming.get("devices")) or _as_device_list(
            incoming.get("device")
        )
        base_scalar = _as_scalar_device(merged.get("device"))
        inc_scalar = _as_scalar_device(incoming.get("device"))

        if base_list is not None or inc_list is not None:
            if base_list is not None and inc_list is not None:
                if inc_list == base_list:
                    combined = list(base_list)
                else:
                    combined = list(base_list)
                    for item in inc_list:
                        if item not in combined:
                            combined.append(item)
            elif base_list is not None:
                combined = list(base_list)
                if inc_scalar is not None and inc_scalar not in combined:
                    combined.append(inc_scalar)
            else:
                assert inc_list is not None
                combined = list(inc_list)
                if base_scalar is not None and base_scalar not in combined:
                    combined.insert(0, base_scalar)
            merged["device"] = None
            merged["devices"] = combined
        else:
            scalars: list[str] = []
            for dev in (base_scalar, inc_scalar):
                if dev is not None and dev not in scalars:
                    scalars.append(dev)
            if len(scalars) > 1:
                merged["device"] = None
                merged["devices"] = scalars
            elif len(scalars) == 1:
                merged["device"] = scalars[0]
                merged.pop("devices", None)
            else:
                merged["device"] = None
                merged.pop("devices", None)

    return merged


def normalize_shard_envs(
    endpoint_url: str, data: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Normalize per-instance env descriptors from one ``GET /health`` response."""
    normalized_url = endpoint_url.rstrip("/")
    raw_envs = data.get("envs")
    out: list[dict[str, Any]] = []
    if isinstance(raw_envs, list) and raw_envs:
        for item in raw_envs:
            if not isinstance(item, Mapping):
                continue
            entry: dict[str, Any] = {
                "url": str(item.get("url") or normalized_url).rstrip("/"),
                "env_index": int(item.get("env_index", 0)),
                "global_index": int(item.get("global_index", len(out))),
                "num_envs": int(item.get("num_envs", 1)),
                "seed_offset": int(item.get("seed_offset", 0)),
                "total_num_processes": int(item.get("total_num_processes", 1)),
            }
            if "device" in item and item["device"] is not None:
                entry["device"] = str(item["device"])
            out.append(entry)
        if out:
            return out

    cap = int(data.get("capacity", 1))
    per_env = max(1, int(data.get("num_envs", 1)) // max(1, cap))
    for idx in range(cap):
        out.append(
            {
                "url": normalized_url,
                "env_index": idx,
                "global_index": idx,
                "num_envs": per_env,
                "seed_offset": idx,
                "total_num_processes": cap,
            }
        )
    return out


@dataclass(frozen=True)
class TopologySnapshot:
    """Aggregated multi-shard topology, health, and metadata snapshot."""

    status: str
    env_name: str
    batched: bool
    num_envs: int
    env_sizes: tuple[int, ...]
    capacity: int
    active_envs: int
    free_envs: int
    unhealthy_envs: int
    warm_count: int
    paused_envs: int
    envs: list[dict[str, Any]]
    shards: list[dict[str, Any]]
    ordered_shard_urls: list[str]
    shard_free_envs: dict[str, int]
    unhealthy_urls: set[str]
    unreachable_shards: list[str]
    methods: frozenset[str]
    wrappers: tuple[str, ...]
    meta: dict[str, Any]
    idle_timeout_s: float | None
    healthy_endpoints: int

    def to_health_payload(self) -> dict[str, Any]:
        """Format this snapshot as a ``GET /health`` JSON payload."""
        payload: dict[str, Any] = {
            "status": self.status,
            "env_name": self.env_name,
            "batched": self.batched,
            "num_envs": self.num_envs,
            "env_sizes": list(self.env_sizes),
            "capacity": self.capacity,
            "active_envs": self.active_envs,
            "free_envs": self.free_envs,
            "unhealthy_envs": self.unhealthy_envs,
            "warm_count": self.warm_count,
            "paused_envs": self.paused_envs,
            "envs": [dict(e) for e in self.envs],
            "shards": [dict(s) for s in self.shards],
            "methods": sorted(self.methods),
            "wrappers": list(self.wrappers),
            "meta": dict(self.meta),
            "idle_timeout_s": self.idle_timeout_s,
        }
        if self.unreachable_shards:
            payload["unreachable_shards"] = list(self.unreachable_shards)
        return payload


class ShardTopologyAggregator:
    """Stateful multi-shard ``GET /health`` aggregator preserving stable env indices.

    Shared by :class:`EnvServer` head discovery (Ray cluster & Ray-free
    :meth:`EnvServer.from_endpoints`) and :class:`EnvClient` topology discovery
    so degraded refreshes keep per-shard env tables and ``global_index`` stable
    and merge ``meta`` non-destructively.
    """

    def __init__(
        self,
        endpoints: Sequence[str],
        *,
        env_name: str | None = None,
        batched: bool | None = None,
        static_envs: Sequence[Mapping[str, Any]] | None = None,
        methods: Sequence[str] = (),
        wrappers: Sequence[str] = (),
        meta: Mapping[str, Any] | None = None,
        idle_timeout_s: float | None = None,
    ) -> None:
        self._endpoints: tuple[str, ...] = tuple(
            str(u).strip().rstrip("/") for u in endpoints if str(u).strip()
        )
        self._env_name: str | None = env_name
        self._batched: bool | None = batched
        self._methods: set[str] = set(methods)
        self._wrappers: list[str] = [str(w) for w in wrappers]
        self._meta: dict[str, Any] = dict(meta) if meta is not None else {}
        self._idle_timeout_s: float | None = (
            float(idle_timeout_s) if idle_timeout_s is not None else None
        )
        self._envs_by_shard: dict[str, list[dict[str, Any]]] = {}
        if static_envs:
            for item in static_envs:
                entry = dict(item)
                url = str(entry.get("url") or "").rstrip("/")
                self._envs_by_shard.setdefault(url, []).append(entry)

    @property
    def endpoints(self) -> tuple[str, ...]:
        """Normalized ordered endpoint URLs tracked by this aggregator."""
        return self._endpoints

    def aggregate(
        self,
        probe_results: Sequence[tuple[str, Mapping[str, Any] | None]],
        *,
        strict_consistency: bool = False,
        strict_batched: bool = False,
        expected_env_name: str | None = None,
        default_env_name: str = "federated_env",
        mismatch_prefix: str = "Expected all federated EnvServer backends to serve",
    ) -> TopologySnapshot:
        """Fold per-endpoint ``/health`` payloads into a stable :class:`TopologySnapshot`."""
        shards_out: list[dict[str, Any]] = []
        ordered_shards: list[str] = []
        shard_free: dict[str, int] = {}
        unhealthy_urls: set[str] = set()
        unreachable_shards: list[str] = []
        methods_union: set[str] = set(self._methods)
        merged_meta: dict[str, Any] = dict(self._meta)
        wrappers: list[str] = list(self._wrappers)
        discovered_name: str | None = self._env_name
        discovered_batched: bool | None = self._batched
        idle_timeout_s: float | None = self._idle_timeout_s
        active_total = 0
        free_total = 0
        unhealthy_total = 0
        warm_total = 0
        paused_total = 0
        healthy_endpoints = 0

        for raw_url, data in probe_results:
            endpoint_url = str(raw_url).strip().rstrip("/")
            if data is None:
                unreachable_shards.append(endpoint_url)
                cached_envs = self._envs_by_shard.get(endpoint_url, ())
                cached_urls = list(
                    dict.fromkeys(str(e["url"]).rstrip("/") for e in cached_envs)
                )
                for u in cached_urls or [endpoint_url]:
                    if u not in ordered_shards:
                        ordered_shards.append(u)
                    unhealthy_urls.add(u)
                    shard_free[u] = 0
                shards_out.append(
                    {
                        "url": endpoint_url,
                        "capacity": 0,
                        "active_envs": 0,
                        "free_envs": 0,
                        "healthy": False,
                    }
                )
                continue

            healthy_endpoints += 1
            raw_name = data.get("env_name")
            if raw_name:
                backend_name = str(raw_name)
                if expected_env_name is not None and backend_name != expected_env_name:
                    raise ValueError(
                        f"Expected environment {expected_env_name!r}, got "
                        f"{backend_name!r} at {endpoint_url}."
                    )
                if discovered_name is None:
                    discovered_name = backend_name
                elif strict_consistency and backend_name != discovered_name:
                    raise ValueError(
                        f"{mismatch_prefix} {discovered_name!r}, got "
                        f"{backend_name!r} at {endpoint_url}."
                    )
            if "batched" in data:
                backend_batched = bool(data["batched"])
                if discovered_batched is None:
                    discovered_batched = backend_batched
                elif strict_batched and backend_batched != discovered_batched:
                    raise ValueError(
                        f"Expected all federated EnvServer backends to agree on "
                        f"batched={discovered_batched!r}, got {backend_batched!r} at {endpoint_url}."
                    )

            if isinstance(data.get("methods"), list):
                methods_union.update(str(m) for m in data["methods"])
            if isinstance(data.get("wrappers"), list) and not wrappers:
                wrappers = [str(w) for w in data["wrappers"]]
            if isinstance(data.get("meta"), Mapping):
                merged_meta = merge_env_meta(merged_meta, data["meta"])
            raw_timeout = data.get("idle_timeout_s")
            if raw_timeout is not None:
                timeout_val = float(raw_timeout)
                idle_timeout_s = (
                    timeout_val
                    if idle_timeout_s is None
                    else min(idle_timeout_s, timeout_val)
                )

            backend_envs = normalize_shard_envs(endpoint_url, data)
            self._envs_by_shard[endpoint_url] = backend_envs

            raw_shards = data.get("shards")
            if isinstance(raw_shards, list) and raw_shards:
                for sh in raw_shards:
                    if not isinstance(sh, Mapping):
                        continue
                    sh_copy = dict(sh)
                    sh_url = str(sh_copy.get("url") or endpoint_url).rstrip("/")
                    sh_copy["url"] = sh_url
                    shards_out.append(sh_copy)
                    if sh_url not in ordered_shards:
                        ordered_shards.append(sh_url)
                    if bool(sh_copy.get("healthy", True)):
                        cap = int(sh_copy.get("capacity", 1))
                        active_n = int(sh_copy.get("active_envs", 0))
                        shard_free[sh_url] = int(
                            sh_copy.get("free_envs", max(0, cap - active_n))
                        )
                    else:
                        unhealthy_urls.add(sh_url)
                        shard_free[sh_url] = 0
            else:
                cap = int(data.get("capacity", len(backend_envs)))
                active_n = int(data.get("active_envs", 0))
                free_n = int(data.get("free_envs", max(0, cap - active_n)))
                shards_out.append(
                    {
                        "url": endpoint_url,
                        "capacity": cap,
                        "active_envs": active_n,
                        "free_envs": free_n,
                        "healthy": True,
                    }
                )
                if endpoint_url not in ordered_shards:
                    ordered_shards.append(endpoint_url)
                shard_free[endpoint_url] = free_n

            if isinstance(data.get("unreachable_shards"), list):
                unreachable_shards.extend(str(u) for u in data["unreachable_shards"])
            elif str(data.get("status") or "ok") != "ok":
                unreachable_shards.append(endpoint_url)

            cap = int(data.get("capacity", len(backend_envs)))
            active_n = int(data.get("active_envs", 0))
            active_total += active_n
            free_total += int(data.get("free_envs", max(0, cap - active_n)))
            unhealthy_total += int(data.get("unhealthy_envs", 0))
            warm_total += int(data.get("warm_count", 0))
            paused_total += int(data.get("paused_envs", 0))

        # Keep stable global_index ordering across all known endpoints so client[i]
        # views and group_pinned shard hashing never shift when one shard flaps.
        all_envs: list[dict[str, Any]] = []
        for endpoint_url in self._endpoints:
            for item in self._envs_by_shard.get(endpoint_url, ()):
                entry = dict(item)
                entry["global_index"] = len(all_envs)
                all_envs.append(entry)

        env_sizes = tuple(int(e.get("num_envs", 1)) for e in all_envs)
        total_num_envs = sum(env_sizes)
        if healthy_endpoints > 0:
            self._env_name = discovered_name
            self._batched = discovered_batched
            self._methods = set(methods_union)
            self._wrappers = list(wrappers)
            merged_meta["num_envs"] = total_num_envs
            self._meta = dict(merged_meta)
            self._idle_timeout_s = idle_timeout_s

        if not unreachable_shards:
            status = "ok"
        elif healthy_endpoints == 0:
            status = "unhealthy"
        else:
            status = "degraded"

        return TopologySnapshot(
            status=status,
            env_name=self._env_name or default_env_name,
            batched=bool(self._batched),
            num_envs=total_num_envs,
            env_sizes=env_sizes,
            capacity=len(all_envs),
            active_envs=active_total,
            free_envs=free_total,
            unhealthy_envs=unhealthy_total,
            warm_count=warm_total,
            paused_envs=paused_total,
            envs=all_envs,
            shards=shards_out,
            ordered_shard_urls=ordered_shards,
            shard_free_envs=shard_free,
            unhealthy_urls=unhealthy_urls,
            unreachable_shards=unreachable_shards,
            methods=frozenset(self._methods),
            wrappers=tuple(self._wrappers),
            meta=dict(self._meta),
            idle_timeout_s=self._idle_timeout_s,
            healthy_endpoints=healthy_endpoints,
        )


class _ShardHeadAggregator:
    """Aggregate ``GET /health`` across remote ``EnvServer`` shards behind one head URL.

    Shared by both Ray-managed :class:`ClusterShardManager` heads and Ray-free
    :meth:`EnvServer.from_endpoints` heads so topology stability, degraded shard
    reporting, and ``free_envs`` / ``shards`` metadata stay identical.
    """

    def __init__(
        self,
        endpoints: Sequence[str],
        *,
        env_name: str | None = None,
        batched: bool | None = None,
        static_envs: Sequence[Mapping[str, Any]] | None = None,
        methods: Sequence[str] = (),
        wrappers: Sequence[str] = (),
        meta: Mapping[str, Any] | None = None,
        idle_timeout_s: float | None = None,
        probe_timeout_s: float = 5.0,
    ) -> None:
        self._topology = ShardTopologyAggregator(
            endpoints,
            env_name=env_name,
            batched=batched,
            static_envs=static_envs,
            methods=methods,
            wrappers=wrappers,
            meta=meta,
            idle_timeout_s=idle_timeout_s,
        )
        self._probe_timeout_s: float = float(probe_timeout_s)

    async def _probe(self, url: str) -> dict[str, Any] | None:
        from rlinf.scheduler.connection.http import HTTPClient

        try:
            async with HTTPClient(
                url, transport="http-json", timeout_s=self._probe_timeout_s
            ) as http:
                data = await http.get("/health", timeout_s=self._probe_timeout_s)
            if (
                isinstance(data, Mapping)
                and str(data.get("status") or "ok") != "unhealthy"
            ):
                return dict(data)
        except Exception:
            pass
        return None

    async def collect(
        self, *, strict_consistency: bool = False
    ) -> tuple[dict[str, Any], int]:
        """Probe all shards concurrently and build the aggregated ``/health`` payload."""
        endpoints = self._topology.endpoints
        responses = await asyncio.gather(*(self._probe(u) for u in endpoints))
        snapshot = self._topology.aggregate(
            list(zip(endpoints, responses)),
            strict_consistency=strict_consistency,
            strict_batched=strict_consistency,
        )
        return snapshot.to_health_payload(), snapshot.healthy_endpoints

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

"""Base worker for RLinf data-plane session servers.

Provides the shared HTTP backend pool (router or direct server URLs),
serving weight-version tracking, forward metrics, and teardown lifecycle
used by both agentic (HTTP-ingress) and embodied (channel-ingress) session
server workers.
"""

from typing import Optional

from omegaconf import DictConfig

from rlinf.scheduler import Worker
from rlinf.utils.http_client import InferenceHTTPClient


class BaseSessionServerWorker(Worker):
    """Base data-plane proxy between rollout callers and SGLang backends.

    Subclasses own request ingress and protocol translation (for example,
    FastAPI routes for agent loops or channel loops plus model adapters for
    embodied environments) and override the extension hooks below as needed:

    - :meth:`_default_metrics`
    - :meth:`_before_drain_metrics`
    - :meth:`_extra_metric_gauges`
    - :meth:`_on_stop`
    """

    _cfg: Optional[DictConfig] = None
    _loaded_versions: tuple[int, ...] | list[int] = ()
    _router_client: Optional[InferenceHTTPClient] = None
    _backend_clients: tuple[InferenceHTTPClient, ...] | list[InferenceHTTPClient] = ()
    _next_backend_index: int = 0
    _global_step: int = 0

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self._cfg = cfg
        self._loaded_versions: list[int] = []
        self._router_client: Optional[InferenceHTTPClient] = None
        self._backend_clients: list[InferenceHTTPClient] = []
        self._next_backend_index = 0
        self._global_step = 0
        self._metrics: dict[str, int | float] = {
            "session_server/forward_count": 0,
            "session_server/forward_time_total_s": 0.0,
            **self._default_metrics(),
        }

    # ------------------------------------------------------------------
    # Extension hooks for subclasses
    # ------------------------------------------------------------------
    def _default_metrics(self) -> dict[str, int | float]:
        """Return subclass-specific per-step counters initialized to zero."""
        return {}

    def _before_drain_metrics(self) -> None:
        """Run optional maintenance before :meth:`get_metrics` drains counters."""

    def _extra_metric_gauges(self) -> dict[str, int | float]:
        """Return instantaneous gauges attached to :meth:`get_metrics` output."""
        return {}

    async def _on_stop(self) -> None:
        """Release subclass-owned resources before backend HTTP clients close."""

    # ------------------------------------------------------------------
    # Backend HTTP endpoint management
    # ------------------------------------------------------------------
    async def set_backend_endpoints(
        self,
        *,
        router_url: Optional[str] = None,
        server_urls: Optional[list[str]] = None,
        keepalive_timeout: float = 4.0,
    ) -> None:
        """Bind this session server to a router URL or direct server URLs."""
        await self._close_backend_clients()
        if router_url:
            self._router_client = InferenceHTTPClient(
                router_url, keepalive_timeout=keepalive_timeout
            )
            return
        if server_urls:
            self._backend_clients = [
                InferenceHTTPClient(url, keepalive_timeout=keepalive_timeout)
                for url in server_urls
            ]
            self._next_backend_index = 0
            return
        raise ValueError(
            f"{type(self).__name__}.set_backend_endpoints requires router_url or "
            "at least one server_url"
        )

    def select_backend_client(
        self, routing_index: Optional[int] = None
    ) -> InferenceHTTPClient:
        """Return the router client when bound, else pick a direct server client."""
        if self._router_client is not None:
            return self._router_client
        if not self._backend_clients:
            raise RuntimeError(
                f"{type(self).__name__} backend endpoints are not configured; "
                "call set_backend_endpoints() before forwarding requests"
            )
        if routing_index is not None:
            return self._backend_clients[routing_index % len(self._backend_clients)]
        index = self._next_backend_index % len(self._backend_clients)
        self._next_backend_index += 1
        return self._backend_clients[index]

    async def _close_backend_clients(self) -> None:
        """Close all backend HTTP clients idempotently."""
        if self._router_client is not None:
            await self._router_client.aclose()
            self._router_client = None
        if self._backend_clients:
            clients = list(self._backend_clients)
            self._backend_clients = []
            for client in clients:
                await client.aclose()

    # ------------------------------------------------------------------
    # Weight version, step, metrics, and shutdown
    # ------------------------------------------------------------------
    async def set_loaded_versions(self, versions: dict[int, int]) -> None:
        """Record the weight versions every serving instance has loaded."""
        self._loaded_versions = [int(version) for version in versions.values()]

    def min_loaded_version(self) -> Optional[int]:
        """Return the lowest loaded weight version across serving instances."""
        return min(self._loaded_versions) if self._loaded_versions else None

    def set_global_step(self, global_step: int) -> None:
        """Record the runner's current training step."""
        self._global_step = int(global_step)

    def record_forward(self, elapsed_s: float, count: int = 1) -> None:
        """Accumulate backend HTTP forward count and wall-clock duration."""
        self._metrics["session_server/forward_count"] = (
            self._metrics.get("session_server/forward_count", 0) + count
        )
        self._metrics["session_server/forward_time_total_s"] = (
            self._metrics.get("session_server/forward_time_total_s", 0.0) + elapsed_s
        )

    async def get_metrics(self) -> dict[str, int | float]:
        """Drain per-step counters and attach instantaneous gauges."""
        self._before_drain_metrics()
        metrics = dict(self._metrics)
        for key, value in self._metrics.items():
            self._metrics[key] = 0.0 if isinstance(value, float) else 0
        metrics.update(self._extra_metric_gauges())
        return metrics

    async def stop(self) -> None:
        """Stop subclass resources and close backend HTTP clients."""
        await self._on_stop()
        await self._close_backend_clients()

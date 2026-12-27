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

"""Unified data-plane session server for agentic and embodied rollouts.

A single :class:`SessionServerWorker` class mediates between callers
(``AgentLoopWorker``, ``EnvWorker``, or external clients) and SGLang backends
(a shared :class:`SGLangRouterWorker` or direct server URLs):

- Transport is selectable per workflow: HTTP via :class:`~rlinf.scheduler.HTTPServer`
  (``http_server.py``) or RLinf channels (:class:`ChannelSessionProxy`).
- Domain/protocol logic is delegated symmetrically to pure-Python plugins:
  :class:`AgenticEntry` (with :class:`ChatCompletions`) for agentic LLM
  workflows and :class:`EmbodiedEntry` for embodied SGLang models.
- All trajectory/payload writes flow through :class:`PayloadWriter` with
  pending-byte backpressure and failure propagation.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional, Sequence

from omegaconf import DictConfig, OmegaConf

from rlinf.config import resolve_session_task_type
from rlinf.scheduler import Channel, Cluster, Worker
from rlinf.scheduler.worker.worker_group import WorkerGroup
from rlinf.utils.http_client import InferenceHTTPClient
from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.session_server.agentic_entry import AgenticEntry
from rlinf.workers.rollout.session_server.embodied_entry import EmbodiedEntry
from rlinf.workers.rollout.session_server.payload import (
    PayloadWriter,
    estimate_payload_bytes,
)
from rlinf.workers.rollout.session_server.payload_disk_store import (
    PayloadDiskOffloadConfig,
    PayloadDiskStore,
)
from rlinf.workers.rollout.session_server.proxy import (
    EmbodiedInferRequest,
    EmbodiedInferResponse,
    SessionEndpointSpec,
    SessionProxy,
    build_session_proxy,
)


class SessionServerGroup(WorkerGroup):
    """WorkerGroup for :class:`SessionServerWorker` exposing :meth:`get_proxy`."""

    def get_proxy(self) -> SessionProxy:
        """Collect endpoint specs from every rank and build a serializable SessionProxy."""
        endpoints = self.get_endpoint_spec().wait()
        return build_session_proxy(endpoints)


class SessionServer:
    """Pure-Python data-plane session server mediating callers, backends, and payloads.

    Supports both:

    - **Agentic mode**: mounts :class:`AgenticEntry` (with optional
      :class:`ChatCompletions`) and serves ``/sessions/*``, ``/groups/*``, and
      OpenAI ``/v1/chat/completions`` over :class:`~rlinf.scheduler.HTTPServer`,
      emitting :class:`PayloadPart` records through :class:`PayloadWriter`.
    - **Embodied mode**: mounts :class:`EmbodiedEntry` + ``SGLangEmbodiedAdapter``
      and serves concurrent :class:`EmbodiedInferRequest` RPCs over channels,
      emitting ``PolicyPart`` and ``EnvPart`` records through
      :class:`PayloadWriter`.
    """

    def __init__(
        self,
        cfg: DictConfig,
        *,
        server_index: int = 0,
        node_rank: int = 0,
        logger: Optional[Any] = None,
    ):
        self._cfg = cfg
        self._server_index = int(server_index)
        self._node_rank = max(0, int(node_rank))
        self._logger = logger if logger is not None else get_logger()
        self.task_type: str = resolve_session_task_type(cfg)

        if self.task_type == "agentic":
            default_transport = "http"
        elif self.task_type == "embodied":
            default_transport = "channel"
        else:
            raise ValueError(
                f"Unsupported session server task_type: {self.task_type!r}"
            )

        def _select_or_default(path: str, default: Any) -> Any:
            val = OmegaConf.select(cfg, path, default=None)
            return default if val is None else val

        self._transport = str(
            _select_or_default("session_server.transport", default_transport)
            or default_transport
        )
        self._host = str(_select_or_default("session_server.host", "0.0.0.0"))
        self._port = (
            int(_select_or_default("session_server.port", 8030)) + self._server_index
        )
        self._payload_put_timeout_s = float(
            _select_or_default("session_server.payload_put_timeout_s", 300.0)
        )
        self._max_pending_payload_bytes = int(
            _select_or_default(
                "session_server.max_pending_payload_bytes",
                512 * 1024 * 1024,
            )
        )
        self._generate_timeout_s = float(
            _select_or_default("session_server.generate_timeout_s", 600.0)
        )
        self._keep_alive_s = int(_select_or_default("session_server.keep_alive_s", 5))

        # Shared backend pool, weight-version tracking, and lifecycle state.
        self._loaded_versions: list[int] = []
        self._router_client: Optional[InferenceHTTPClient] = None
        self._backend_clients: list[InferenceHTTPClient] = []
        self._next_backend_index = 0
        self._payload_writer: Optional[PayloadWriter] = None
        self._disk_offload_config: Optional[PayloadDiskOffloadConfig] = (
            self._parse_disk_offload_config(cfg)
        )
        self._disk_store: Optional[PayloadDiskStore] = None
        self._http_server: Optional[Any] = None
        self._http_server_task: Optional[asyncio.Task] = None
        self._channel_server_task: Optional[asyncio.Task] = None
        self._req_channel: Optional[Channel] = None
        self._resp_channel: Optional[Channel] = None
        self._active_tasks: set[asyncio.Task] = set()
        self._stopping = False
        self._serve_ended = False
        self._serve_error: Optional[BaseException] = None
        self._fatal_error: Optional[RuntimeError] = None
        self._agentic_entry: Optional[AgenticEntry] = None
        self._embodied_entry: Optional[EmbodiedEntry] = None

        self._metrics: dict[str, int | float] = {
            "session_server/forward_count": 0,
            "session_server/forward_time_total_s": 0.0,
        }

        if self.task_type == "embodied":
            raw_task_type = str(
                OmegaConf.select(cfg, "runner.task_type", default="") or ""
            )
            self._only_eval = bool(
                OmegaConf.select(cfg, "runner.only_eval", default=False)
                or raw_task_type == "embodied_eval"
            )
        else:
            self._only_eval = False

    @staticmethod
    def _parse_disk_offload_config(
        cfg: DictConfig,
    ) -> Optional[PayloadDiskOffloadConfig]:
        """Parse optional ``session_server.disk_offload`` settings from ``cfg``."""
        from rlinf.config import normalize_disk_offload_cfg

        raw_offload = OmegaConf.select(cfg, "session_server.disk_offload", default=None)
        normalized = normalize_disk_offload_cfg(raw_offload, validate_ranges=True)
        if normalized["dir"] is None:
            return None
        return PayloadDiskOffloadConfig(
            offload_dir=normalized["dir"],
            shared_storage=normalized["shared_storage"],
            max_memory_bytes=normalized["max_memory_bytes"],
            min_offload_bytes=normalized["min_offload_bytes"],
            max_disk_bytes=normalized["max_disk_bytes"],
            io_threads=normalized["io_threads"],
            compression=normalized["compression"],
        )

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
            self._next_backend_index = self._server_index % len(self._backend_clients)
            return
        raise ValueError(
            "SessionServerWorker.set_backend_endpoints requires router_url or "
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
                "SessionServerWorker backend endpoints are not configured; "
                "call set_backend_endpoints() before forwarding requests"
            )
        if routing_index is not None:
            return self._backend_clients[routing_index % len(self._backend_clients)]
        index = self._next_backend_index % len(self._backend_clients)
        self._next_backend_index += 1
        return self._backend_clients[index]

    async def _close_backend_clients(self) -> None:
        """Close all backend HTTP clients idempotently with per-client error isolation."""
        first_error: Optional[BaseException] = None
        if self._router_client is not None:
            client = self._router_client
            self._router_client = None
            try:
                await client.aclose()
            except BaseException as exc:
                self.log_error(f"Failed to close router HTTP client: {exc!r}")
                first_error = exc
        if self._backend_clients:
            clients = list(self._backend_clients)
            self._backend_clients = []
            for client in clients:
                try:
                    await client.aclose()
                except BaseException as exc:
                    self.log_error(f"Failed to close backend HTTP client: {exc!r}")
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error

    async def set_loaded_versions(self, versions: dict[int, int]) -> None:
        """Record the weight versions every serving instance has loaded."""
        self._loaded_versions = [int(version) for version in versions.values()]

    def min_loaded_version(self) -> Optional[int]:
        """Return the lowest loaded weight version across serving instances."""
        return min(self._loaded_versions) if self._loaded_versions else None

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
        if self._agentic_entry is not None:
            self._agentic_entry.expire_discard_records()
        metrics = dict(self._metrics)
        for key, value in self._metrics.items():
            self._metrics[key] = 0.0 if isinstance(value, float) else 0
        pending = (
            self._payload_writer.pending_bytes
            if self._payload_writer is not None
            else 0
        )
        metrics["session_server/pending_payload_bytes"] = pending
        if self._agentic_entry is not None:
            history_bytes, media_bytes = self._agentic_entry.multimodal_storage_bytes()
            metrics["session_server/retained_history_bytes"] = history_bytes
            metrics["session_server/media_store_bytes"] = media_bytes
        if self._disk_store is not None:
            for key, value in (await self._disk_store.collect_metrics()).items():
                metrics[f"session_server/{key}"] = value
        return metrics

    async def init_worker(self) -> None:
        """Initialize task-specific runtime state before serving."""
        if self.task_type == "agentic":
            self._init_agentic_entry()
        elif self.task_type == "embodied":
            self._init_embodied_entry()
        else:
            raise ValueError(
                f"Unsupported session server task_type: {self.task_type!r}"
            )

    def _init_agentic_entry(self) -> None:
        self._agentic_entry = AgenticEntry(
            self._cfg,
            rank=self._server_index,
            select_backend_client=self.select_backend_client,
            get_min_loaded_version=self.min_loaded_version,
            record_forward=self.record_forward,
            fail_serving=self._fail_serving,
            metrics=self._metrics,
            generate_timeout_s=self._generate_timeout_s,
            payload_put_timeout_s=self._payload_put_timeout_s,
            get_media_base_url=self._get_media_base_url,
        )

    def _init_embodied_entry(self) -> None:
        configured_concurrency = OmegaConf.select(
            self._cfg, "session_server.max_concurrent_requests", default=None
        )
        if configured_concurrency is None:
            from rlinf.utils.placement import EmbodiedComponentPlacement

            placement = EmbodiedComponentPlacement(self._cfg, Cluster())
            max_concurrent_requests = max(
                2,
                placement.get_world_size("rollout") * placement.rollout_dp_size * 2,
            )
        else:
            max_concurrent_requests = int(configured_concurrency)
        default_retries = 5 if self._only_eval else 0
        raw_retries = OmegaConf.select(
            self._cfg, "session_server.http_max_retries", default=None
        )
        http_max_retries = default_retries if raw_retries is None else int(raw_retries)
        raw_backoff = OmegaConf.select(
            self._cfg, "session_server.http_retry_backoff_s", default=None
        )
        http_retry_backoff_s = 1.0 if raw_backoff is None else float(raw_backoff)
        self._embodied_entry = EmbodiedEntry(
            self._cfg,
            rank=self._server_index,
            select_backend_client=self.select_backend_client,
            backend_client_count=lambda: len(self._backend_clients),
            has_router=lambda: self._router_client is not None,
            get_min_loaded_version=self.min_loaded_version,
            record_forward=self.record_forward,
            only_eval=self._only_eval,
            http_timeout_s=self._generate_timeout_s,
            http_max_retries=http_max_retries,
            http_retry_backoff_s=http_retry_backoff_s,
            max_concurrent_requests=max_concurrent_requests,
        )

    def get_required_router_paths(self) -> list[str]:
        """Return HTTP paths the router must expose for the active embodied adapter."""
        if self._embodied_entry is None:
            return []
        return self._embodied_entry.required_router_paths()

    def log_info(self, msg: str) -> None:
        self._logger.info(msg)

    def log_error(self, msg: str) -> None:
        self._logger.error(msg)

    def get_node_rank(self) -> int:
        """Return the cluster node rank hosting this session server."""
        return self._node_rank

    def _client_request_timeout_s(self) -> float:
        """Compute the client-side request timeout advertised in endpoint specs."""
        if self.task_type == "agentic":
            per_task = (
                OmegaConf.select(self._cfg, "session_server.per_task", default=None)
                or {}
            )
            generate_timeouts = [self._generate_timeout_s] + [
                float(settings.generate_timeout_s) for settings in per_task.values()
            ]
            # Cover the longest engine generate plus payload write backpressure
            # plus local server overhead between router response and HTTP return.
            return max(generate_timeouts) + self._payload_put_timeout_s + 30.0
        if self._only_eval:
            if self._embodied_entry is None:
                raise RuntimeError(
                    "EmbodiedEntry is not initialized; call init_worker() before "
                    "get_endpoint_spec()."
                )
            retries = self._embodied_entry.http_max_retries
            backoff = self._embodied_entry.http_retry_backoff_s
            backoff_total = backoff * retries * (retries + 1) / 2.0
            return self._generate_timeout_s * (retries + 1) + backoff_total + 30.0
        return 2.0 * self._generate_timeout_s + self._payload_put_timeout_s + 30.0

    def get_endpoint_spec(self) -> SessionEndpointSpec:
        """Return serializable endpoint metadata for :meth:`SessionServerGroup.get_proxy`."""
        node_rank = self.get_node_rank()
        request_timeout_s = self._client_request_timeout_s()
        if self._transport == "http":
            return SessionEndpointSpec(
                rank=self._server_index,
                node_rank=node_rank,
                transport="http",
                http_url=f"http://{self.get_server_address()}",
                request_timeout_s=request_timeout_s,
                # One second below uvicorn's keep-alive so clients do not reuse
                # a socket the server is closing (an ECONNRESET race).
                keepalive_timeout_s=max(1.0, float(self._keep_alive_s) - 1.0),
            )
        elif self._transport == "channel":
            if self._req_channel is None or self._resp_channel is None:
                raise RuntimeError(
                    "Embodied channel endpoints are not bound; call serve() before "
                    "get_endpoint_spec()."
                )
            req_name = self._req_channel.name
            resp_name = self._resp_channel.name
            if not req_name or not resp_name:
                raise RuntimeError(
                    "Embodied channel endpoints require named distributed channels."
                )
            return SessionEndpointSpec(
                rank=self._server_index,
                node_rank=node_rank,
                transport="channel",
                req_channel_name=req_name,
                resp_channel_name=resp_name,
                request_timeout_s=request_timeout_s,
            )
        else:
            raise ValueError(
                f"Unsupported session_server.transport: {self._transport!r}"
            )

    def _setup_http_routes(self) -> None:
        from rlinf.workers.rollout.session_server.http_server import build_http_server

        if self._agentic_entry is None:
            raise RuntimeError("AgenticEntry is not initialized")
        self._http_server = build_http_server(
            self._agentic_entry,
            server_index=self._server_index,
            host=self._host,
            port=self._port,
            keep_alive_s=self._keep_alive_s,
            disk_store=self._disk_store,
        )

    async def _start_http_server(self) -> None:
        if self._http_server_task is not None:
            raise RuntimeError("HTTP server is already running")
        self._stopping = False
        self._serve_ended = False
        self._serve_error = None
        self._fatal_error = None
        if self._http_server is None:
            self._setup_http_routes()
        http_server = self._http_server
        try:
            await http_server.start()
        except BaseException as exc:
            err = RuntimeError(
                f"session server {self._server_index} failed to start on "
                f"{self._host}:{self._port}: {exc}"
            )
            self._serve_error = err
            self._serve_ended = True
            self._http_server = None
            try:
                await http_server.close()
            except BaseException:
                pass
            raise err from exc
        if http_server.port:
            self._port = http_server.port
        self._http_server_task = asyncio.create_task(self._wait_http_server_loop())
        self.log_info(
            f"Session server {self._server_index} serving on {self._host}:{self._port}"
        )

    def _select_payload_channels(
        self,
        payload_channels: Optional[Sequence[Channel] | Sequence[Sequence[Channel]]],
    ) -> list[Channel]:
        if not payload_channels:
            raise ValueError("Agentic serve() requires at least one payload channel")
        first = payload_channels[0]
        if isinstance(first, (list, tuple)):
            if self._server_index >= len(payload_channels):
                raise ValueError(
                    f"Missing payload channels for session server rank "
                    f"{self._server_index} (got {len(payload_channels)} entries)"
                )
            selected = list(payload_channels[self._server_index])
            if not selected:
                raise ValueError(
                    f"Session server rank {self._server_index} received an empty "
                    "payload channel list"
                )
            return selected
        return list(payload_channels)

    async def serve(
        self,
        router_url: Optional[str] = None,
        agent_output_channel: Optional[Channel] = None,
        payload_channels: Optional[
            Sequence[Channel] | Sequence[Sequence[Channel]]
        ] = None,
        *,
        req_channel: Optional[Channel] = None,
        resp_channel: Optional[Channel] = None,
        actor_channel: Optional[Channel] = None,
    ) -> None:
        """Start serving requests and return once ready to accept traffic.

        Both agentic and embodied workflows follow the same non-blocking
        contract: call :meth:`init_worker`, then :meth:`serve` (which awaits
        readiness and returns), optionally watch :meth:`wait_until_stopped`
        for resident liveness, and finish with :meth:`stop`.
        """
        if self.task_type == "agentic":
            await self._start_agentic_serving(
                router_url=router_url,
                agent_output_channel=agent_output_channel,
                payload_channels=payload_channels,
            )
        elif self.task_type == "embodied":
            await self._start_embodied_serving(
                req_channel=req_channel,
                resp_channel=resp_channel,
                actor_channel=actor_channel,
            )
        else:
            raise ValueError(
                f"Unsupported session server task_type: {self.task_type!r}"
            )

    async def _start_agentic_serving(
        self,
        *,
        router_url: Optional[str] = None,
        agent_output_channel: Optional[Channel] = None,
        payload_channels: Optional[
            Sequence[Channel] | Sequence[Sequence[Channel]]
        ] = None,
    ) -> None:
        if self._agentic_entry is None:
            raise RuntimeError(
                "Call init_worker() before serve() on agentic SessionServerWorker"
            )
        if self._transport != "http":
            raise ValueError(
                f"Agentic SessionServerWorker currently supports transport='http', "
                f"got {self._transport!r}"
            )
        if self._http_server_task is not None:
            raise RuntimeError("HTTP server is already running")
        if (
            router_url is None
            and self._router_client is None
            and not self._backend_clients
        ):
            raise ValueError(
                "Agentic serve() requires router_url or pre-configured backend endpoints"
            )
        my_payload_channels = self._select_payload_channels(payload_channels)
        if router_url is not None:
            await self.set_backend_endpoints(
                router_url=router_url, keepalive_timeout=4.0
            )
        disk_store: Optional[PayloadDiskStore] = None
        if self._disk_offload_config is not None:
            disk_store = PayloadDiskStore(
                self._disk_offload_config,
                server_index=self._server_index,
                get_base_url=self._get_media_base_url,
            )
            self._disk_store = disk_store
        writer = PayloadWriter(
            my_payload_channels,
            max_pending_bytes=self._max_pending_payload_bytes,
            put_timeout_s=self._payload_put_timeout_s,
            on_write_failure=self._agentic_entry.note_write_failure,
            on_peer_failure=lambda exc: self._fail_serving("payload put", exc),
            disk_store=disk_store,
        )
        self._payload_writer = writer
        self._agentic_entry.bind_runtime(
            agent_output_channel=agent_output_channel,
            payload_writer=writer,
        )
        try:
            await self._start_http_server()
        except BaseException:
            self._payload_writer = None
            try:
                await writer.aclose()
            except BaseException:
                pass
            if self._disk_store is not None:
                store = self._disk_store
                self._disk_store = None
                try:
                    await store.aclose()
                except BaseException:
                    pass
            raise

    async def _start_embodied_serving(
        self,
        *,
        req_channel: Optional[Channel] = None,
        resp_channel: Optional[Channel] = None,
        actor_channel: Optional[Channel] = None,
    ) -> None:
        if self._embodied_entry is None:
            raise RuntimeError(
                "Call init_worker() before serve() on embodied SessionServerWorker"
            )
        if self._transport != "channel":
            raise ValueError(
                "Embodied SessionServerWorker requires transport='channel', "
                f"got {self._transport!r}"
            )
        if req_channel is None or resp_channel is None:
            raise ValueError(
                "Embodied channel transport requires req_channel and resp_channel"
            )
        if self._channel_server_task is not None:
            raise RuntimeError("Channel server loop is already running")
        if actor_channel is not None:
            self._payload_writer = PayloadWriter(
                [actor_channel],
                max_pending_bytes=self._max_pending_payload_bytes,
                put_timeout_s=self._payload_put_timeout_s,
                on_write_failure=self._note_embodied_write_failure,
                on_peer_failure=lambda exc: self._fail_serving(
                    "actor payload put", exc
                ),
                size_fn=estimate_payload_bytes,
            )
        self._req_channel = req_channel
        self._resp_channel = resp_channel
        self._stopping = False
        self._serve_error = None
        self._fatal_error = None
        self._channel_server_task = asyncio.create_task(self._run_channel_loop())

    async def wait_until_stopped(self) -> None:
        """Wait until the active serving loop exits and surface any fatal error.

        Designed to be dispatched asynchronously by runners after :meth:`serve`
        returns so liveness monitors (for example ``AsyncAgentRunner._wait_actor``)
        detect session server crashes immediately.
        """
        tasks = [
            task
            for task in (self._http_server_task, self._channel_server_task)
            if task is not None
        ]
        if tasks:
            try:
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                if self._fatal_error is not None:
                    raise self._fatal_error from None
                if not self._stopping:
                    raise
        if self._serve_error is not None:
            raise self._serve_error
        if self._fatal_error is not None:
            raise self._fatal_error

    async def _note_embodied_write_failure(self, write_key: Any) -> None:
        self._fail_serving(
            f"embodied payload write (key={write_key!r})",
            RuntimeError("payload write failed or timed out"),
        )

    async def _run_channel_loop(self) -> None:
        assert self._req_channel is not None
        assert self._resp_channel is not None
        try:
            while not self._stopping:
                request = await self._req_channel.get(
                    key=self._server_index, async_op=True
                ).async_wait()
                if request is None:
                    break
                task = asyncio.create_task(self._handle_channel_request(request))
                self._active_tasks.add(task)
                task.add_done_callback(self._active_tasks.discard)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self._fail_serving("channel request loop", exc)
            raise

    async def _handle_channel_request(self, request: EmbodiedInferRequest) -> None:
        assert self._resp_channel is not None
        try:
            if self._stopping:
                raise RuntimeError("SessionServerWorker is stopping")
            if self._fatal_error is not None:
                raise self._fatal_error
            if request.mode == "train":
                if request.policy_input is None:
                    raise ValueError("Embodied train request is missing policy_input")
                actions = await self._handle_embodied_train(
                    request.policy_input,
                    stage_id=request.stage_id,
                    routing_key=request.routing_key,
                    caller_rank=request.caller_rank,
                )
            elif request.mode == "eval":
                if request.obs is None:
                    raise ValueError("Embodied eval request is missing obs")
                actions = await self._handle_embodied_eval(
                    request.obs,
                    stage_id=request.stage_id,
                    reset=request.reset,
                    routing_key=request.routing_key,
                    caller_rank=request.caller_rank,
                )
            else:
                raise ValueError(f"Unsupported embodied mode: {request.mode!r}")
            response = EmbodiedInferResponse(req_id=request.req_id, actions=actions)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self.log_error(
                f"Embodied request failed (req_id={request.req_id}): "
                f"{type(exc).__name__}: {exc}"
            )
            response = EmbodiedInferResponse(
                req_id=request.req_id,
                error=f"{type(exc).__name__}: {exc}",
            )
        resp_key = request.resp_key or request.req_id
        try:
            await self._resp_channel.put(
                response, key=resp_key, async_op=True
            ).async_wait()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            self._fail_serving(f"response channel put (req_id={request.req_id!r})", exc)
            raise

    async def _handle_embodied_train(
        self,
        policy_input: Any,
        *,
        stage_id: Optional[int] = None,
        routing_key: Optional[int] = None,
        caller_rank: Optional[int] = None,
    ) -> Any:
        if self._embodied_entry is None:
            raise RuntimeError("EmbodiedEntry is not initialized")
        if self._payload_writer is None:
            raise RuntimeError("Embodied train request requires an actor PayloadWriter")
        return await self._embodied_entry.handle_train_request(
            policy_input,
            self._payload_writer,
            stage_id=stage_id,
            routing_key=routing_key,
            caller_rank=caller_rank,
        )

    async def _handle_embodied_eval(
        self,
        obs: dict[str, Any],
        *,
        stage_id: Optional[int] = None,
        reset: bool | list[bool] = False,
        routing_key: Optional[int] = None,
        caller_rank: Optional[int] = None,
    ) -> Any:
        if self._embodied_entry is None:
            raise RuntimeError("EmbodiedEntry is not initialized")
        return await self._embodied_entry.handle_eval_request(
            obs,
            stage_id=stage_id,
            reset=reset,
            routing_key=routing_key,
            caller_rank=caller_rank,
        )

    async def flush(self) -> None:
        """Wait for pending payload writes to settle and surface any fatal error."""
        if self._payload_writer is not None:
            await self._payload_writer.flush()
        if self._fatal_error is not None:
            raise self._fatal_error

    async def _wait_http_server_loop(self) -> None:
        """Stay pending until :meth:`stop` or :meth:`_fail_serving` cancels the server."""
        try:
            await asyncio.Event().wait()
        finally:
            self._serve_ended = True

    async def stop(self) -> None:
        """Stop all serving loops, payload writers, and backend clients with error isolation."""
        self._stopping = True
        first_error: Optional[BaseException] = None

        if self._channel_server_task is not None:
            channel_task = self._channel_server_task
            self._channel_server_task = None
            try:
                channel_task.cancel()
                await asyncio.gather(channel_task, return_exceptions=True)
            except BaseException as exc:
                self.log_error(f"Failed stopping channel loop: {exc!r}")
                first_error = exc

        if self._active_tasks:
            current = asyncio.current_task()
            pending = [
                task
                for task in list(self._active_tasks)
                if not task.done() and task is not current
            ]
            for task in pending:
                task.cancel()
            if pending:
                try:
                    await asyncio.gather(*pending, return_exceptions=True)
                except BaseException as exc:
                    self.log_error(f"Failed draining active tasks: {exc!r}")
                    if first_error is None:
                        first_error = exc
            self._active_tasks.clear()

        if self._http_server_task is not None or self._http_server is not None:
            http_task = self._http_server_task
            http_server = self._http_server
            self._http_server_task = None
            self._http_server = None
            try:
                if http_task is not None and not http_task.done():
                    http_task.cancel()
                    await asyncio.gather(http_task, return_exceptions=True)
                if http_server is not None:
                    await http_server.close()
            except BaseException as exc:
                self.log_error(f"Failed stopping HTTP server: {exc!r}")
                if first_error is None:
                    first_error = exc
            finally:
                self._serve_ended = True

        if self._payload_writer is not None:
            writer = self._payload_writer
            self._payload_writer = None
            try:
                await writer.aclose()
            except BaseException as exc:
                self.log_error(f"Failed closing PayloadWriter: {exc!r}")
                if first_error is None:
                    first_error = exc

        if self._disk_store is not None:
            store = self._disk_store
            self._disk_store = None
            try:
                await store.aclose()
            except BaseException as exc:
                self.log_error(f"Failed closing PayloadDiskStore: {exc!r}")
                if first_error is None:
                    first_error = exc

        try:
            await self._close_backend_clients()
        except BaseException as exc:
            if first_error is None:
                first_error = exc

        if self._agentic_entry is not None:
            self._agentic_entry.clear_media_and_history()

        if first_error is not None:
            raise first_error

    def close_disk_store(self) -> None:
        """Close any remaining disk offload store idempotently."""
        if self._disk_store is not None:
            store = self._disk_store
            self._disk_store = None
            store.close()

    def _resolve_advertised_host(self, *, fallback_loopback: bool = False) -> str:
        host = self._host
        if host in ("0.0.0.0", "::"):
            try:
                import ray.util

                host = ray.util.get_node_ip_address()
            except Exception:
                if not fallback_loopback:
                    raise
                host = "::1" if host == "::" else "127.0.0.1"
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return host

    def get_server_address(self) -> str:
        """Return the ``host:port`` callers reach this server on."""
        return f"{self._resolve_advertised_host()}:{self._port}"

    def _get_media_base_url(self) -> str:
        """Return ``http://host:port`` for content-addressed ``/media/<digest>`` URLs."""
        return f"http://{self._resolve_advertised_host(fallback_loopback=True)}:{self._port}"

    def _fail_serving(self, context: str, exc: BaseException) -> None:
        """Record a fatal serving error and stop the active serving loop.

        For an ``agent_output_channel`` or payload channel that cannot be
        written: quietly leaking admission slots would decay throughput until
        everything stalls, so the run ends instead. The first error is kept;
        :meth:`wait_until_stopped` (or :meth:`flush`) re-raises it once the
        serving task exits, and the runner's liveness monitor terminates the run.
        """
        if self._fatal_error is None:
            self._fatal_error = RuntimeError(f"{context} failed: {exc!r}")
        self.log_error(f"{context} failed ({exc!r}); stopping the session server.")
        if self._http_server_task is not None and not self._http_server_task.done():
            self._http_server_task.cancel()
        if (
            self._channel_server_task is not None
            and not self._channel_server_task.done()
        ):
            self._channel_server_task.cancel()


class SessionServerWorker(Worker):
    """Ray :class:`Worker` wrapper hosting a :class:`SessionServer`."""

    @classmethod
    def create_group(cls, *args, **kwargs) -> SessionServerGroup:
        """Create a :class:`SessionServerGroup` exposing :meth:`get_proxy`."""
        return SessionServerGroup(cls, args, kwargs)

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self._server = SessionServer(
            cfg,
            server_index=self._rank,
            node_rank=max(0, int(self._cluster_node_rank)),
            logger=self._logger,
        )

    @property
    def task_type(self) -> str:
        return self._server.task_type

    async def set_backend_endpoints(
        self,
        *,
        router_url: Optional[str] = None,
        server_urls: Optional[list[str]] = None,
        keepalive_timeout: float = 4.0,
    ) -> None:
        """Bind this session server to a router URL or direct server URLs."""
        await self._server.set_backend_endpoints(
            router_url=router_url,
            server_urls=server_urls,
            keepalive_timeout=keepalive_timeout,
        )

    def select_backend_client(
        self, routing_index: Optional[int] = None
    ) -> InferenceHTTPClient:
        """Return the router client when bound, else pick a direct server client."""
        return self._server.select_backend_client(routing_index=routing_index)

    async def set_loaded_versions(self, versions: dict[int, int]) -> None:
        """Record loaded weight versions across backend ranks."""
        await self._server.set_loaded_versions(versions)

    def min_loaded_version(self) -> Optional[int]:
        """Return the minimum loaded weight version, or None if not set."""
        return self._server.min_loaded_version()

    def record_forward(self, elapsed_s: float, count: int = 1) -> None:
        """Accumulate forward call count and elapsed time."""
        self._server.record_forward(elapsed_s, count=count)

    async def get_metrics(self) -> dict[str, int | float]:
        """Return accumulated forward and adapter metrics."""
        return await self._server.get_metrics()

    async def init_worker(self) -> None:
        """Initialize the domain entry (agentic or embodied)."""
        await self._server.init_worker()

    def get_required_router_paths(self) -> list[str]:
        """Return HTTP paths the router must expose for the active embodied adapter."""
        return self._server.get_required_router_paths()

    def get_node_rank(self) -> int:
        """Return the cluster node rank hosting this session server worker."""
        return self._server.get_node_rank()

    def get_endpoint_spec(self) -> SessionEndpointSpec:
        """Return serializable endpoint metadata for :meth:`SessionServerGroup.get_proxy`."""
        return self._server.get_endpoint_spec()

    async def serve(
        self,
        router_url: Optional[str] = None,
        agent_output_channel: Optional[Channel] = None,
        payload_channels: Optional[
            Sequence[Channel] | Sequence[Sequence[Channel]]
        ] = None,
        *,
        req_channel: Optional[Channel] = None,
        resp_channel: Optional[Channel] = None,
        actor_channel: Optional[Channel] = None,
    ) -> None:
        """Start serving over HTTP (agentic) or RLinf channels (embodied)."""
        await self._server.serve(
            router_url=router_url,
            agent_output_channel=agent_output_channel,
            payload_channels=payload_channels,
            req_channel=req_channel,
            resp_channel=resp_channel,
            actor_channel=actor_channel,
        )

    async def wait_until_stopped(self) -> None:
        """Wait until the active serving loop exits and surface any fatal error."""
        await self._server.wait_until_stopped()

    async def flush(self) -> None:
        """Drain pending payload writes and surface any fatal serving error."""
        await self._server.flush()

    async def stop(self) -> None:
        """Stop serving, drain active tasks, and close backend/payload resources."""
        await self._server.stop()

    def get_server_address(self) -> str:
        """Return the ``host:port`` callers reach this server on."""
        return self._server.get_server_address()

    def _shutdown(self, unregister: bool = True):
        """Close any remaining disk offload store when the worker actor terminates."""
        try:
            self._server.close_disk_store()
        finally:
            super()._shutdown(unregister=unregister)

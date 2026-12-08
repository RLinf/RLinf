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

"""Transport-agnostic caller proxy for :class:`SessionServerWorker`.

Runners call ``session_server.get_proxy()`` once after starting the session
server group and pass the returned :class:`SessionProxy` to callers such as
``EnvWorker``. The proxy hides whether transport goes over RLinf channels
(:class:`ChannelSessionProxy`, zero-pickle tensor transfer) or HTTP
(:class:`HttpSessionProxy`).
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Optional

import torch

from rlinf.data.schema.embodied_types import PolicyInput
from rlinf.scheduler.channel import Channel

__all__ = [
    "SessionEndpointSpec",
    "EmbodiedInferRequest",
    "EmbodiedInferResponse",
    "SessionProxy",
    "ChannelSessionProxy",
    "HttpSessionProxy",
    "build_session_proxy",
]


@dataclass(frozen=True)
class SessionEndpointSpec:
    """Serializable endpoint metadata for one ``SessionServerWorker`` rank."""

    rank: int
    node_rank: int
    transport: Literal["http", "channel"]
    http_url: Optional[str] = None
    req_channel: Optional[Channel] = None
    resp_channel: Optional[Channel] = None
    req_channel_name: Optional[str] = None
    resp_channel_name: Optional[str] = None
    request_timeout_s: float = 600.0
    keepalive_timeout_s: float = 4.0


@dataclass(kw_only=True)
class EmbodiedInferRequest:
    """Channel RPC request carrying an embodied train step or eval obs batch."""

    req_id: str
    mode: Literal["train", "eval"]
    policy_input: Optional[PolicyInput] = None
    obs: Optional[dict[str, Any]] = None
    stage_id: Optional[int] = None
    reset: bool = False
    routing_key: Optional[int] = None
    caller_rank: Optional[int] = None


@dataclass(kw_only=True)
class EmbodiedInferResponse:
    """Channel RPC response carrying action tensors or a remote error message."""

    req_id: str
    actions: Optional[torch.Tensor] = None
    error: Optional[str] = None


class SessionProxy:
    """Serializable client handle routed across one or more session servers."""

    def __init__(self, endpoints: Sequence[SessionEndpointSpec]) -> None:
        if not endpoints:
            raise ValueError("SessionProxy requires at least one SessionEndpointSpec.")
        self.endpoints: tuple[SessionEndpointSpec, ...] = tuple(
            sorted(endpoints, key=lambda spec: spec.rank)
        )
        self._caller_rank: int = 0
        self._caller_node_rank: Optional[int] = None
        self._caller_bound: bool = False

    @property
    def _bound_caller_rank(self) -> Optional[int]:
        return self._caller_rank if self._caller_bound else None

    @property
    def transport(self) -> Literal["http", "channel"]:
        return self.endpoints[0].transport

    @property
    def num_servers(self) -> int:
        return len(self.endpoints)

    def bind_caller(self, *, rank: int, node_rank: Optional[int] = None) -> None:
        """Bind caller topology for local-node routing preference."""
        self._caller_rank = int(rank)
        self._caller_node_rank = None if node_rank is None else int(node_rank)
        self._caller_bound = True

    def select_endpoint(self, routing_key: Optional[int] = None) -> SessionEndpointSpec:
        """Pick the target server endpoint.

        When ``routing_key`` is given, route deterministically by modulo for
        stateful session affinity. Otherwise prefer endpoints sharing the
        caller's ``node_rank`` and spread across them by ``caller_rank``.
        """
        if routing_key is not None:
            return self.endpoints[int(routing_key) % len(self.endpoints)]
        if self._caller_node_rank is not None:
            local = [
                spec
                for spec in self.endpoints
                if spec.node_rank == self._caller_node_rank
            ]
            if local:
                return local[self._caller_rank % len(local)]
        return self.endpoints[self._caller_rank % len(self.endpoints)]

    async def embodied_step(
        self,
        policy_input: PolicyInput,
        *,
        stage_id: Optional[int] = None,
        routing_key: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        raise NotImplementedError

    async def embodied_eval(
        self,
        obs: dict[str, Any],
        *,
        stage_id: Optional[int] = None,
        reset: bool = False,
        routing_key: Optional[int] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release any lazily initialized client resources."""


class ChannelSessionProxy(SessionProxy):
    """Keyed concurrent RPC proxy over an RLinf request/response channel pair."""

    def __init__(self, endpoints: Sequence[SessionEndpointSpec]) -> None:
        super().__init__(endpoints)
        for spec in self.endpoints:
            if spec.transport != "channel":
                raise ValueError(
                    f"ChannelSessionProxy requires transport='channel', got {spec.transport!r}."
                )
            if spec.req_channel is None or spec.resp_channel is None:
                raise ValueError(
                    f"ChannelSessionProxy endpoint rank={spec.rank} is missing channels."
                )

    async def _rpc(self, request: EmbodiedInferRequest) -> EmbodiedInferResponse:
        endpoint = self.select_endpoint(request.routing_key)
        await endpoint.req_channel.put(
            request, key=endpoint.rank, async_op=True
        ).async_wait()
        response = await asyncio.wait_for(
            endpoint.resp_channel.get(key=request.req_id, async_op=True).async_wait(),
            timeout=endpoint.request_timeout_s,
        )
        if not isinstance(response, EmbodiedInferResponse):
            raise TypeError(
                f"Expected EmbodiedInferResponse for req_id={request.req_id!r}, "
                f"got {type(response).__name__}."
            )
        if response.error is not None:
            raise RuntimeError(
                f"Session server request failed (rank={endpoint.rank}): {response.error}"
            )
        return response

    async def embodied_step(
        self,
        policy_input: PolicyInput,
        *,
        stage_id: Optional[int] = None,
        routing_key: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        request = EmbodiedInferRequest(
            req_id=uuid.uuid4().hex,
            mode="train",
            policy_input=policy_input,
            stage_id=stage_id,
            routing_key=routing_key,
            caller_rank=self._bound_caller_rank,
        )
        response = await self._rpc(request)
        return response.actions

    async def embodied_eval(
        self,
        obs: dict[str, Any],
        *,
        stage_id: Optional[int] = None,
        reset: bool = False,
        routing_key: Optional[int] = None,
    ) -> torch.Tensor:
        request = EmbodiedInferRequest(
            req_id=uuid.uuid4().hex,
            mode="eval",
            obs=obs,
            stage_id=stage_id,
            reset=reset,
            routing_key=routing_key,
            caller_rank=self._bound_caller_rank,
        )
        response = await self._rpc(request)
        if response.actions is None:
            raise RuntimeError("Session server returned no actions for eval request.")
        return response.actions


class HttpSessionProxy(SessionProxy):
    """HTTP proxy with lazy per-endpoint ``InferenceHTTPClient`` connections."""

    def __init__(self, endpoints: Sequence[SessionEndpointSpec]) -> None:
        super().__init__(endpoints)
        for spec in self.endpoints:
            if spec.transport != "http":
                raise ValueError(
                    f"HttpSessionProxy requires transport='http', got {spec.transport!r}."
                )
            if not spec.http_url:
                raise ValueError(
                    f"HttpSessionProxy endpoint rank={spec.rank} is missing http_url."
                )
        self._clients: dict[int, Any] = {}

    def __getstate__(self) -> dict[str, Any]:
        # Never pickle live aiohttp client sessions across worker processes.
        return {
            "endpoints": self.endpoints,
            "_caller_rank": self._caller_rank,
            "_caller_node_rank": self._caller_node_rank,
            "_caller_bound": self._caller_bound,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.endpoints = state["endpoints"]
        self._caller_rank = state["_caller_rank"]
        self._caller_node_rank = state["_caller_node_rank"]
        self._caller_bound = bool(state.get("_caller_bound", False))
        self._clients = {}

    def _client_for(self, endpoint: SessionEndpointSpec) -> Any:
        client = self._clients.get(endpoint.rank)
        if client is None:
            from rlinf.utils.http_client import InferenceHTTPClient

            client = InferenceHTTPClient(
                endpoint.http_url,
                keepalive_timeout=endpoint.keepalive_timeout_s,
            )
            self._clients[endpoint.rank] = client
        return client

    async def embodied_step(
        self,
        policy_input: PolicyInput,
        *,
        stage_id: Optional[int] = None,
        routing_key: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        import pickle

        endpoint = self.select_endpoint(routing_key)
        client = self._client_for(endpoint)
        response = await client.async_post(
            "/v1/embodied/step",
            {
                "policy_input": pickle.dumps(
                    policy_input, protocol=pickle.HIGHEST_PROTOCOL
                ),
                "stage_id": stage_id,
                "routing_key": routing_key,
                "caller_rank": self._bound_caller_rank,
            },
            msgpack=True,
            response_msgpack=True,
            timeout_s=endpoint.request_timeout_s,
            max_retries=0,
        )
        if response.get("error") is not None:
            raise RuntimeError(
                f"Session server HTTP step failed (rank={endpoint.rank}): {response['error']}"
            )
        actions_blob = response.get("actions")
        return None if actions_blob is None else pickle.loads(actions_blob)

    async def embodied_eval(
        self,
        obs: dict[str, Any],
        *,
        stage_id: Optional[int] = None,
        reset: bool = False,
        routing_key: Optional[int] = None,
    ) -> torch.Tensor:
        import pickle

        endpoint = self.select_endpoint(routing_key)
        client = self._client_for(endpoint)
        response = await client.async_post(
            "/v1/embodied/eval",
            {
                "obs": pickle.dumps(obs, protocol=pickle.HIGHEST_PROTOCOL),
                "stage_id": stage_id,
                "reset": reset,
                "routing_key": routing_key,
                "caller_rank": self._bound_caller_rank,
            },
            msgpack=True,
            response_msgpack=True,
            timeout_s=endpoint.request_timeout_s,
            max_retries=0,
        )
        if response.get("error") is not None:
            raise RuntimeError(
                f"Session server HTTP eval failed (rank={endpoint.rank}): {response['error']}"
            )
        actions_blob = response.get("actions")
        if actions_blob is None:
            raise RuntimeError(
                "Session server returned no actions for HTTP eval request."
            )
        return pickle.loads(actions_blob)

    async def aclose(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        first_error: Optional[BaseException] = None
        for client in clients:
            try:
                await client.aclose()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


def _resolve_channel_endpoints(
    endpoints: Sequence[SessionEndpointSpec],
) -> list[SessionEndpointSpec]:
    """Connect any name-referenced channels in the current (driver) process.

    ``SessionServerWorker.get_endpoint_spec()`` returns channel names instead of
    live ``Channel`` instances because a worker-bound ``Channel`` holds a
    reference to its actor and cannot be pickled back to the driver.
    """
    from dataclasses import replace

    connected: dict[str, Channel] = {}

    def _connect(name: str) -> Channel:
        if name not in connected:
            connected[name] = Channel.connect(name, None)
        return connected[name]

    resolved: list[SessionEndpointSpec] = []
    for spec in endpoints:
        if spec.transport != "channel":
            resolved.append(spec)
            continue
        req_ch = spec.req_channel
        if req_ch is None and spec.req_channel_name is not None:
            req_ch = _connect(spec.req_channel_name)
        resp_ch = spec.resp_channel
        if resp_ch is None and spec.resp_channel_name is not None:
            resp_ch = _connect(spec.resp_channel_name)
        if req_ch is not spec.req_channel or resp_ch is not spec.resp_channel:
            spec = replace(spec, req_channel=req_ch, resp_channel=resp_ch)
        resolved.append(spec)
    return resolved


def build_session_proxy(endpoints: Sequence[SessionEndpointSpec]) -> SessionProxy:
    """Construct the concrete :class:`SessionProxy` matching ``endpoints``."""
    if not endpoints:
        raise ValueError("build_session_proxy requires at least one endpoint.")
    transports = {spec.transport for spec in endpoints}
    if len(transports) != 1:
        raise ValueError(
            f"All session server endpoints must share one transport, got {sorted(transports)}."
        )
    transport = next(iter(transports))
    if transport == "http":
        return HttpSessionProxy(endpoints)
    elif transport == "channel":
        return ChannelSessionProxy(_resolve_channel_endpoints(endpoints))
    else:
        raise ValueError(f"Unsupported session server transport: {transport!r}")

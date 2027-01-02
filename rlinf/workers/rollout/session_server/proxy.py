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
``AgentLoopWorker`` and ``EnvWorker``. The proxy hides whether transport goes
over RLinf channels (:class:`ChannelSessionProxy`, direct tensor transfer)
or HTTP (:class:`HttpSessionProxy`).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch

from rlinf.scheduler.channel import Channel
from rlinf.utils.logging import get_logger

if TYPE_CHECKING:
    from rlinf.data.schema.embodied_types import PolicyInput

logger = get_logger()

# Status the session server answers for calls on a discarded group.
_DISCARDED_STATUS = 410

# A connection the server had already closed surfaces on the next request as
# a reset; an idempotent lifecycle call resends over a fresh connection.
# Non-idempotent calls (create_session, generate) never retry here.
_CONNECT_RETRY_ATTEMPTS = 3
_CONNECT_RETRY_INTERVAL_S = 0.5

__all__ = [
    "SessionDiscardedError",
    "SessionEndpointSpec",
    "EmbodiedInferRequest",
    "EmbodiedInferResponse",
    "SessionProxy",
    "ChannelSessionProxy",
    "HttpSessionProxy",
    "build_session_proxy",
]


class SessionDiscardedError(RuntimeError):
    """The session server discarded the group this call belongs to.

    Raised from a 410 response so ``AgentLoopWorker`` can convert it into
    ``GroupDiscarded`` without circular imports.
    """

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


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
    resp_key: Optional[str] = None
    policy_input: Optional[PolicyInput] = None
    obs: Optional[dict[str, Any]] = None
    stage_id: Optional[int] = None
    reset: bool | list[bool] = False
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
    def keepalive_timeout_s(self) -> float:
        """Idle connection timeout shorter than the server's keep-alive."""
        return self.endpoints[0].keepalive_timeout_s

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

    def session_base_url(self, group_id: int, session_id: str) -> str:
        """Return the OpenAI-compatible ``.../sessions/{session_id}/v1`` base URL."""
        raise NotImplementedError

    async def create_session(
        self, group_id: int, traj_index: int, group_size: int, task_name: str
    ) -> str:
        """Open the session of one trajectory; returns its session id."""
        raise NotImplementedError

    async def generate(
        self,
        group_id: int,
        session_id: str,
        input_ids: list[int],
        sampling_params: Optional[dict] = None,
        *,
        image_data: Optional[list[str]] = None,
    ) -> dict:
        """Run one agentic generate turn; returns the server's response dict."""
        raise NotImplementedError

    async def generate_multimodal(
        self,
        group_id: int,
        session_id: str,
        *,
        text: str,
        image_data: Optional[list[str]] = None,
        sampling_params: Optional[dict] = None,
        input_ids: Optional[list[int]] = None,
    ) -> dict:
        """Run one multimodal / text generate turn; returns the server's response dict."""
        raise NotImplementedError

    async def register_media(
        self,
        group_id: int,
        session_id: str,
        raw_bytes: bytes,
        *,
        media_type: Optional[str] = None,
    ) -> dict[str, str]:
        """Store raw image bytes on the session server and return ``{digest, url, media_type}``.

        The returned ``url`` is scoped to ``session_id`` and can be referenced
        by subsequent ``/v1/chat/completions``, :meth:`generate`, or
        :meth:`generate_multimodal` calls on the same session.
        """
        raise NotImplementedError

    async def abandon_turns(
        self, group_id: int, session_id: str, *, count: int = 1
    ) -> int:
        """Mark the most recent ``count`` committed turns as non-training."""
        raise NotImplementedError

    async def close(
        self,
        group_id: int,
        session_id: str,
        kept_lens: dict[int, int],
        extra_fields_train: Optional[dict[str, list]] = None,
        verify_result: Optional[dict] = None,
        *,
        is_end: Optional[dict[int, bool]] = None,
        masked_turns: Optional[Sequence[int]] = None,
    ) -> None:
        """Declare a trajectory's verdict; it produces no more tokens."""
        raise NotImplementedError

    async def reward(
        self,
        group_id: int,
        session_id: str,
        reward: float,
        *,
        task_reward: Optional[float] = None,
    ) -> bool:
        """Report a trajectory's score; returns whether the group is complete."""
        raise NotImplementedError

    async def abort(self, group_id: int, reason: str) -> None:
        """Void the whole group; the session server reports the discard."""
        raise NotImplementedError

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
        reset: bool | list[bool] = False,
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
            if spec.req_channel.is_local or spec.resp_channel.is_local:
                raise ValueError(
                    f"ChannelSessionProxy endpoint rank={spec.rank} requires "
                    "distributed Ray channels, not LocalChannel."
                )
        self._free_slots: list[int] = []
        self._next_slot: int = 0
        self._allocated_keys: set[tuple[int, str]] = set()
        self._pending_remove_works: list[Any] = []

    def __getstate__(self) -> dict[str, Any]:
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
        self._caller_bound = bool(state["_caller_bound"])
        self._free_slots = []
        self._next_slot = 0
        self._allocated_keys = set()
        self._pending_remove_works = []

    def _alloc_slot(self) -> int:
        slot = self._next_slot
        self._next_slot += 1
        return slot

    def _record_remove_work(self, work: Any) -> None:
        self._pending_remove_works = [
            pending for pending in self._pending_remove_works if not pending.done()
        ]
        if work is not None:
            self._pending_remove_works.append(work)

    async def _rpc(self, request: EmbodiedInferRequest) -> EmbodiedInferResponse:
        endpoint = self.select_endpoint(request.routing_key)
        slot: Optional[int] = None
        resp_key: Optional[str] = None
        matched = False
        deadline = time.monotonic() + float(endpoint.request_timeout_s)
        try:
            if request.resp_key is None:
                slot = (
                    self._free_slots.pop() if self._free_slots else self._alloc_slot()
                )
                resp_key = f"caller:{self._caller_rank}:{slot}"
                wire_request = replace(request, resp_key=resp_key)
            else:
                resp_key = request.resp_key
                wire_request = request
            self._allocated_keys.add((endpoint.rank, resp_key))
            put_remaining = deadline - time.monotonic()
            if put_remaining <= 0:
                raise asyncio.TimeoutError(
                    f"Timed out sending EmbodiedInferRequest req_id={request.req_id!r}."
                )
            await asyncio.wait_for(
                endpoint.req_channel.put(
                    wire_request, key=endpoint.rank, async_op=True
                ).async_wait(),
                timeout=put_remaining,
            )
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError(
                        f"Timed out waiting for EmbodiedInferResponse "
                        f"req_id={request.req_id!r}."
                    )
                response = await asyncio.wait_for(
                    endpoint.resp_channel.get(key=resp_key, async_op=True).async_wait(),
                    timeout=remaining,
                )
                if not isinstance(response, EmbodiedInferResponse):
                    raise TypeError(
                        f"Expected EmbodiedInferResponse for req_id={request.req_id!r}, "
                        f"got {type(response).__name__}."
                    )
                if response.req_id != request.req_id:
                    continue
                matched = True
                break
        finally:
            if matched:
                if slot is not None:
                    self._free_slots.append(slot)
            elif resp_key is not None:
                # Retire timed-out or cancelled slots instead of returning them
                # to _free_slots so an in-flight remove_key or late reply never
                # collides with a subsequent RPC's response queue.
                try:
                    work = endpoint.resp_channel.remove_key(resp_key, async_op=True)
                    self._record_remove_work(work)
                except BaseException:
                    pass
        if response.error is not None:
            raise RuntimeError(
                f"Session server request failed (rank={endpoint.rank}): {response.error}"
            )
        return response

    async def aclose(self) -> None:
        endpoints_by_rank = {spec.rank: spec for spec in self.endpoints}
        pending_works = list(self._pending_remove_works)
        self._pending_remove_works.clear()
        allocated = list(self._allocated_keys)
        self._allocated_keys.clear()
        self._free_slots.clear()
        for rank, resp_key in allocated:
            spec = endpoints_by_rank.get(rank)
            if spec is not None and spec.resp_channel is not None:
                try:
                    work = spec.resp_channel.remove_key(resp_key, async_op=True)
                    if work is not None:
                        pending_works.append(work)
                except BaseException:
                    pass
        awaitables = [work.async_wait() for work in pending_works]
        if awaitables:
            await asyncio.gather(*awaitables, return_exceptions=True)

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
        reset: bool | list[bool] = False,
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
    """HTTP proxy with lazy per-endpoint :class:`~rlinf.scheduler.HTTPClient` connections."""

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
        self._caller_bound = bool(state["_caller_bound"])
        self._clients = {}

    def _client_for(self, endpoint: SessionEndpointSpec) -> Any:
        client = self._clients.get(endpoint.rank)
        if client is None:
            from rlinf.scheduler import HTTPClient

            client = HTTPClient(
                endpoint.http_url,
                transport="auto",
                timeout_s=endpoint.request_timeout_s,
            )
            self._clients[endpoint.rank] = client
        return client

    def session_base_url(self, group_id: int, session_id: str) -> str:
        """Return the base URL of one session's OpenAI-compatible endpoints."""
        endpoint = self.select_endpoint(group_id)
        assert endpoint.http_url is not None
        return f"{endpoint.http_url.rstrip('/')}/sessions/{session_id}/v1"

    async def create_session(
        self, group_id: int, traj_index: int, group_size: int, task_name: str
    ) -> str:
        resp = await self._checked_post(
            group_id,
            "/sessions",
            {
                "group_id": group_id,
                "traj_index": traj_index,
                "group_size": group_size,
                "task_name": task_name,
            },
        )
        return resp["session_id"]

    async def generate(
        self,
        group_id: int,
        session_id: str,
        input_ids: list[int],
        sampling_params: Optional[dict] = None,
        *,
        image_data: Optional[list[str]] = None,
    ) -> dict:
        endpoint = self.select_endpoint(group_id)
        body: dict[str, Any] = {"input_ids": input_ids}
        if image_data is not None:
            body["image_data"] = list(image_data)
        if sampling_params is not None:
            body["sampling_params"] = dict(sampling_params)
        resp = await self._checked_post(
            group_id,
            f"/sessions/{session_id}/generate",
            body,
            timeout_s=endpoint.request_timeout_s,
        )
        resp.setdefault("logprobs", None)
        return resp

    async def generate_multimodal(
        self,
        group_id: int,
        session_id: str,
        *,
        text: str,
        image_data: Optional[list[str]] = None,
        sampling_params: Optional[dict] = None,
        input_ids: Optional[list[int]] = None,
    ) -> dict:
        """Run one incremental multimodal / text generate call on a session.

        Send only this turn's incremental ``text`` and new ``image_data``. Pass
        the new text's compact ``input_ids`` when available; otherwise the
        session server encodes ``text`` with the model tokenizer so every turn
        runs through the same Token-In-Token-Out (TITO) pipeline without
        re-tokenizing earlier replies.
        """
        endpoint = self.select_endpoint(group_id)
        body: dict[str, Any] = {"text": text}
        if image_data is not None:
            body["image_data"] = image_data
        if sampling_params is not None:
            body["sampling_params"] = sampling_params
        if input_ids is not None:
            body["input_ids"] = input_ids
        resp = await self._checked_post(
            group_id,
            f"/sessions/{session_id}/generate",
            body,
            timeout_s=endpoint.request_timeout_s,
        )
        resp.setdefault("logprobs", None)
        return resp

    async def register_media(
        self,
        group_id: int,
        session_id: str,
        raw_bytes: bytes,
        *,
        media_type: Optional[str] = None,
    ) -> dict[str, str]:
        body: dict[str, Any] = {"data": bytes(raw_bytes)}
        if media_type is not None:
            body["media_type"] = media_type
        return await self._checked_post(
            group_id,
            f"/sessions/{session_id}/media",
            body,
            retry_connect_errors=True,
        )

    async def abandon_turns(
        self, group_id: int, session_id: str, *, count: int = 1
    ) -> int:
        resp = await self._checked_post(
            group_id,
            f"/sessions/{session_id}/abandon_turns",
            {"count": count},
        )
        return int(resp.get("abandoned", 0))

    async def close(
        self,
        group_id: int,
        session_id: str,
        kept_lens: dict[int, int],
        extra_fields_train: Optional[dict[str, list]] = None,
        verify_result: Optional[dict] = None,
        *,
        is_end: Optional[dict[int, bool]] = None,
        masked_turns: Optional[Sequence[int]] = None,
    ) -> None:
        body: dict[str, Any] = {"kept_lens": kept_lens}
        if is_end:
            body["is_end"] = is_end
        if masked_turns:
            body["masked_turns"] = list(masked_turns)
        if extra_fields_train:
            body["verdict"] = {"extra_fields_train": extra_fields_train}
        if verify_result is not None:
            body["verify_result"] = verify_result
        await self._checked_post(
            group_id,
            f"/sessions/{session_id}/close",
            body,
            retry_connect_errors=True,
        )

    async def reward(
        self,
        group_id: int,
        session_id: str,
        reward: float,
        *,
        task_reward: Optional[float] = None,
    ) -> bool:
        body: dict[str, Any] = {"reward": reward}
        if task_reward is not None:
            body["task_reward"] = task_reward
        resp = await self._checked_post(
            group_id,
            f"/sessions/{session_id}/reward",
            body,
            retry_connect_errors=True,
        )
        return bool(resp.get("group_complete", False))

    async def abort(self, group_id: int, reason: str) -> None:
        await self._checked_post(
            group_id,
            f"/groups/{group_id}/abort",
            {"reason": reason},
            retry_connect_errors=True,
        )

    async def _checked_post(
        self,
        group_id: int,
        path: str,
        body: dict,
        timeout_s: Optional[float] = None,
        retry_connect_errors: bool = False,
    ) -> dict:
        """POST to the group's server and turn a 410 into a discard.

        Idempotent calls (register_media, close, reward, abort) retry when a
        previously pooled socket resets; create_session, generate, and
        abandon_turns never retry so they cannot create duplicate sessions,
        sample a turn twice, or abandon additional turns.
        """
        if not retry_connect_errors:
            return await self._post_once(group_id, path, body, timeout_s)
        import aiohttp

        from rlinf.scheduler import TransportError

        connect_errors = (
            aiohttp.ClientOSError,
            aiohttp.ServerDisconnectedError,
            ConnectionResetError,
            TransportError,
        )
        for attempt in range(_CONNECT_RETRY_ATTEMPTS):
            try:
                return await self._post_once(group_id, path, body, timeout_s)
            except connect_errors as exc:
                if isinstance(exc, TransportError) and exc.status is not None:
                    raise
                logger.warning(
                    "POST %s for group %d failed on attempt %d/%d (%r), retrying",
                    path,
                    group_id,
                    attempt + 1,
                    _CONNECT_RETRY_ATTEMPTS + 1,
                    exc,
                )
                await asyncio.sleep(_CONNECT_RETRY_INTERVAL_S * (attempt + 1))
        return await self._post_once(group_id, path, body, timeout_s)

    async def _post_once(
        self,
        group_id: int,
        path: str,
        body: dict,
        timeout_s: Optional[float],
    ) -> dict:
        """One POST, with a 410 turned into a :class:`SessionDiscardedError`."""
        from rlinf.scheduler import RPCError, TransportError

        endpoint = self.select_endpoint(group_id)
        try:
            return await self._client_for(endpoint).post(
                path, body, timeout_s=timeout_s
            )
        except RPCError as exc:
            if exc.status == _DISCARDED_STATUS:
                raise SessionDiscardedError(exc.message) from exc
            raise
        except TransportError as exc:
            if exc.status == _DISCARDED_STATUS:
                raise SessionDiscardedError(self._error_message(exc)) from exc
            raise

    @staticmethod
    def _error_message(exc: Any) -> str:
        """The server's ``error`` field out of a 410 body, best effort."""
        try:
            message = json.loads(exc.body).get("error")
        except (ValueError, AttributeError):
            message = None
        return str(message) if message else str(exc)

    async def aclose(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        first_error: Optional[BaseException] = None
        for client in clients:
            try:
                await client.close()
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

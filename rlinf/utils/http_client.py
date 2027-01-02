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

"""Inference-oriented HTTP client facade over :class:`rlinf.scheduler.HTTPClient`."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from types import TracebackType
from typing import Any, Optional

import aiohttp

from rlinf.scheduler.connection.http import HTTPClient, HTTPResponse, SyncHTTPClient
from rlinf.scheduler.transport.errors import TransportError

_PROXY_ENV_VARS = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "grpc_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "GRPC_PROXY",
)
_RETRYABLE_STATUSES = frozenset({500, 502, 503, 504})
_MSGPACK_SCALARS = frozenset((int, float, str, bytes, bytearray, bool, type(None)))


@contextmanager
def no_proxy_env() -> Iterator[None]:
    """Temporarily unset HTTP and gRPC proxy env vars.

    Removes ``http_proxy`` / ``https_proxy`` / ``all_proxy`` / ``grpc_proxy``
    (both cases) from ``os.environ`` for the duration of the block, and
    restores the original values on exit. Any subprocess spawned (or env
    copied) inside the block inherits the stripped env, preventing child
    clients from tunneling intra-cluster traffic through a user-configured
    proxy.
    """
    saved = {var: os.environ.pop(var, None) for var in _PROXY_ENV_VARS}
    try:
        yield
    finally:
        for var, val in saved.items():
            if val is not None:
                os.environ[var] = val


class HTTPStatusError(TransportError):
    """HTTP error status (400 or above) carrying status code and response body."""

    def __init__(self, message: str, status: int, body: str) -> None:
        super().__init__(message, status=status, body=body)


class InferenceHTTPClient:
    """HTTP client for an SGLang router, SGLang server, or PhyAI Gateway URL.

    Delegates connection pooling, proxy bypass (``trust_env=False``), binary
    ``RLF1`` framing, and sync/async event-loop management to
    :class:`~rlinf.scheduler.HTTPClient`. Use ``with`` / :meth:`close` for
    synchronous callers and ``async with`` / :meth:`aclose` for async callers.

    Example::

        # sync
        with InferenceHTTPClient("http://router:30000") as client:
            out = client.generate(
                prompt="Hello", sampling_params={"max_new_tokens": 16}
            )

        # async
        async with InferenceHTTPClient("http://router:30000") as client:
            out = await client.async_generate(
                prompt="Hello", sampling_params={"max_new_tokens": 16}
            )
    """

    def __init__(
        self,
        base_url: str,
        connect_timeout: float = 10.0,
        max_connections: int = 1024 * 16,
        keepalive_timeout: Optional[float] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.connect_timeout = connect_timeout
        self.max_connections = max_connections
        self.keepalive_timeout = keepalive_timeout
        self._async_http: Optional[HTTPClient] = None
        self._sync_http: Optional[SyncHTTPClient] = None
        self._client_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Sync API
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: Optional[list[str] | str] = None,
        input_ids: Optional[list[list[int]] | list[int]] = None,
        sampling_params: Optional[list[dict] | dict] = None,
        return_logprob: list[bool] | bool = False,
        image_data: Optional[list] = None,
    ) -> dict | list:
        return self.post(
            "/generate",
            self._generate_body(
                prompt, input_ids, sampling_params, return_logprob, image_data
            ),
        )

    def chat_completion(
        self,
        messages: list[dict],
        model: str = "sglang-model",
        **kwargs: Any,
    ) -> dict:
        body = {"model": model, "messages": messages, **kwargs}
        return self.post("/v1/chat/completions", body)

    def health(self) -> bool:
        try:
            resp = self._get_sync_client().request("GET", "/health", timeout_s=5.0)
            return resp.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError, OSError):
            return False

    # ------------------------------------------------------------------
    # Async API
    # ------------------------------------------------------------------
    async def async_generate(
        self,
        prompt: Optional[list[str] | str] = None,
        input_ids: Optional[list[list[int]] | list[int]] = None,
        sampling_params: Optional[list[dict] | dict] = None,
        return_logprob: list[bool] | bool = False,
        image_data: Optional[list] = None,
    ) -> dict | list:
        return await self.async_post(
            "/generate",
            self._generate_body(
                prompt, input_ids, sampling_params, return_logprob, image_data
            ),
        )

    async def async_chat_completion(
        self,
        messages: list[dict],
        model: str,
        **kwargs: Any,
    ) -> dict:
        body = {"model": model, "messages": messages, **kwargs}
        return await self.async_post("/v1/chat/completions", body)

    async def async_health(self) -> bool:
        try:
            resp = await self._get_async_client().request(
                "GET", "/health", timeout_s=5.0
            )
            return resp.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError, OSError):
            return False

    async def async_release_memory_occupation(
        self, tags: Optional[list[str]] = None
    ) -> dict:
        body = {} if tags is None else {"tags": tags}
        return await self.async_post("/release_memory_occupation", body)

    async def async_resume_memory_occupation(
        self, tags: Optional[list[str]] = None
    ) -> dict:
        body = {} if tags is None else {"tags": tags}
        return await self.async_post("/resume_memory_occupation", body)

    async def _async_post_frame(
        self,
        path: str,
        obj: Any,
        *,
        decode_frame: bool = False,
        timeout_s: Optional[float] = None,
    ) -> Any:
        """POST an ``application/x-rlinf-frame`` binary control request."""
        headers = None if decode_frame else {"Accept": "application/json"}
        try:
            return await self._get_async_client().post(
                path,
                obj,
                headers=headers,
                timeout_s=timeout_s,
            )
        except TransportError as exc:
            if exc.status is not None:
                raise HTTPStatusError(
                    f"POST {self.base_url}{path} failed with HTTP {exc.status}: {exc.body}",
                    status=exc.status,
                    body=exc.body,
                ) from exc
            raise

    async def async_run_task_method(self, obj: Any) -> Any:
        """POST a binary ``TaskMethodInput`` frame to ``/rlinf/run_task_method``."""
        return await self._async_post_frame(
            "/rlinf/run_task_method",
            obj,
            decode_frame=True,
        )

    async def async_sync_hf_weight(self, obj: Any = None) -> dict:
        """Trigger an actor-to-rollout weight sync round via binary control frame."""
        return await self._async_post_frame(
            "/rlinf/sync_hf_weight",
            obj,
            decode_frame=False,
        )

    async def async_abort_generation(self, obj: Any = None) -> None:
        """Abort all in-flight generations via binary control frame."""
        await self._async_post_frame(
            "/rlinf/abort_generation",
            obj,
            decode_frame=False,
        )

    async def async_pause_generation(self, mode: str) -> dict:
        """Pause generation via SGLang's native route (in_place / retract)."""
        return await self.async_post("/pause_generation", {"mode": mode})

    async def async_continue_generation(self) -> dict:
        """Continue generation via SGLang's native route."""
        return await self.async_post("/continue_generation", {})

    # ------------------------------------------------------------------
    # Lifecycle management
    # ------------------------------------------------------------------
    def _build_http_client(self) -> HTTPClient:
        return HTTPClient(
            self.base_url,
            transport="http-frame",
            timeout_s=None,
            connect_timeout_s=self.connect_timeout,
            keepalive_timeout_s=self.keepalive_timeout,
            max_connections=self.max_connections,
        )

    def _get_async_client(self) -> HTTPClient:
        with self._client_lock:
            if self._async_http is None or self._async_http.closed:
                self._async_http = self._build_http_client()
            return self._async_http

    def _get_sync_client(self) -> SyncHTTPClient:
        with self._client_lock:
            if self._sync_http is None or self._sync_http.closed:
                self._sync_http = self._build_http_client().sync()
            return self._sync_http

    def close(self) -> None:
        """Close any underlying HTTP clients synchronously."""
        with self._client_lock:
            sync_http = self._sync_http
            async_http = self._async_http
            self._sync_http = None
            self._async_http = None
        try:
            if sync_http is not None:
                sync_http.close()
        finally:
            if async_http is not None:
                async_http.close_sync()

    async def aclose(self) -> None:
        """Close any underlying HTTP clients asynchronously."""
        with self._client_lock:
            sync_http = self._sync_http
            async_http = self._async_http
            self._sync_http = None
            self._async_http = None
        try:
            if async_http is not None:
                await async_http.close()
        finally:
            if sync_http is not None:
                sync_http.close()

    def __enter__(self) -> InferenceHTTPClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.close()

    async def __aenter__(self) -> InferenceHTTPClient:
        self._get_async_client()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        await self.aclose()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _generate_body(
        prompt: Optional[list[str] | str],
        input_ids: Optional[list[list[int]] | list[int]],
        sampling_params: Optional[list[dict] | dict],
        return_logprob: list[bool] | bool,
        image_data: Optional[list] = None,
    ) -> dict:
        body: dict[str, Any] = {"return_logprob": return_logprob}
        if prompt is not None:
            body["text"] = prompt
        if input_ids is not None:
            body["input_ids"] = input_ids
        if sampling_params is not None:
            body["sampling_params"] = sampling_params
        if image_data is not None:
            body["image_data"] = image_data
        return body

    @classmethod
    def _prepare_post_request(
        cls,
        body: dict,
        *,
        headers: Optional[Mapping[str, str]] = None,
        msgpack: bool = False,
    ) -> tuple[dict[str, str], Optional[bytes], Optional[dict]]:
        request_headers = dict(headers) if headers else {}
        if msgpack:
            from rlinf.utils.msgpack_codec import pack_msgpack

            ct = "application/msgpack"
            lower_keys = {k.lower() for k in request_headers}
            if "content-type" not in lower_keys:
                request_headers["Content-Type"] = ct
            if "accept" not in lower_keys:
                request_headers["Accept"] = ct
            return request_headers, pack_msgpack(cls._to_msgpackable(body)), None
        return request_headers, None, body

    @staticmethod
    def _decode_post_response(
        resp: HTTPResponse,
        *,
        msgpack: bool = False,
        response_msgpack: bool = False,
    ) -> Any:
        if msgpack:
            content_type = resp.headers.get("content-type", "").lower()
            if "msgpack" not in content_type:
                raise RuntimeError(
                    "expected a msgpack response, got content-type="
                    f"{resp.headers.get('content-type')!r}"
                )
            from rlinf.utils.msgpack_codec import unpack_msgpack

            return unpack_msgpack(resp.body)
        if response_msgpack:
            content_type = resp.headers.get("content-type", "").lower()
            if "msgpack" not in content_type:
                raise RuntimeError("Expected a msgpack rollout response")
            return resp.msgpack()
        if not resp.body.strip():
            # Some SGLang control endpoints return an empty 200 body.
            return {}
        return resp.json()

    @staticmethod
    def _to_msgpackable(value: Any) -> Any:
        """Recursively convert torch tensors and tianshou Batch to plain types."""
        value_type = type(value)
        if value_type in _MSGPACK_SCALARS:
            return value
        if value_type is dict:
            return {
                k if type(k) is str else str(k): InferenceHTTPClient._to_msgpackable(v)
                for k, v in value.items()
            }
        if value_type is list or value_type is tuple:
            return [InferenceHTTPClient._to_msgpackable(v) for v in value]
        tianshou_mod = sys.modules.get("tianshou.data")
        if tianshou_mod is not None and isinstance(value, tianshou_mod.Batch):
            value = value.__getstate__()
            if type(value) is dict:
                return {
                    k
                    if type(k) is str
                    else str(k): InferenceHTTPClient._to_msgpackable(v)
                    for k, v in value.items()
                }
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and isinstance(value, torch_mod.Tensor):
            return value.detach().cpu().numpy()
        np_mod = sys.modules.get("numpy")
        if np_mod is not None and value_type is np_mod.ndarray:
            return value
        if isinstance(value, Mapping):
            return {
                k if type(k) is str else str(k): InferenceHTTPClient._to_msgpackable(v)
                for k, v in value.items()
            }
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            return [InferenceHTTPClient._to_msgpackable(v) for v in value]
        return value

    def post(
        self,
        path: str,
        body: dict,
        *,
        headers: Optional[Mapping[str, str]] = None,
        msgpack: bool = False,
        response_msgpack: bool = False,
        timeout_s: Optional[float] = None,
        max_retries: int = 0,
        retry_backoff_s: float = 0.0,
    ) -> Any:
        """POST ``body`` synchronously and return the decoded response.

        Sends JSON by default. With ``msgpack=True`` the body (including torch
        tensors and NumPy arrays) is encoded with
        ``rlinf.utils.msgpack_codec`` and the response is decoded with it.
        ``response_msgpack=True`` sends JSON and decodes a plain msgpack
        response, as used by diffusion rollout APIs. Transient 5xx and
        connection errors are retried with linear backoff.
        """
        url = f"{self.base_url}{path}"
        retries = max(0, int(max_retries))
        request_headers, raw_data, json_body = self._prepare_post_request(
            body, headers=headers, msgpack=msgpack
        )
        client = self._get_sync_client()

        last_error: Optional[Exception] = None
        for attempt in range(retries + 1):
            is_last = attempt >= retries
            try:
                resp = client.request(
                    "POST",
                    path,
                    data=raw_data,
                    json=json_body,
                    headers=request_headers or None,
                    timeout_s=timeout_s,
                )
            except (
                aiohttp.ClientError,
                asyncio.TimeoutError,
                TimeoutError,
                OSError,
            ) as exc:
                last_error = exc
                if is_last:
                    raise RuntimeError(
                        f"POST {url} failed after {retries + 1} attempt(s): {exc}"
                    ) from exc
                if retry_backoff_s > 0:
                    time.sleep(retry_backoff_s * float(attempt + 1))
                continue
            if resp.status in _RETRYABLE_STATUSES and not is_last:
                last_error = RuntimeError(
                    f"status={resp.status}, body={resp.text()[:500]}"
                )
                if retry_backoff_s > 0:
                    time.sleep(retry_backoff_s * float(attempt + 1))
                continue
            if resp.status >= 400:
                text = resp.text()
                detail = f"status={resp.status}, body={text[:500]}"
                if last_error is not None:
                    detail += (
                        f" (after {retries + 1} attempt(s); prior error: {last_error})"
                    )
                raise HTTPStatusError(
                    f"POST {url} failed: {detail}",
                    status=resp.status,
                    body=text,
                )
            return self._decode_post_response(
                resp, msgpack=msgpack, response_msgpack=response_msgpack
            )

    async def async_post(
        self,
        path: str,
        body: dict,
        headers: Optional[Mapping[str, str]] = None,
        timeout_s: Optional[float] = None,
        *,
        msgpack: bool = False,
        response_msgpack: bool = False,
        max_retries: int = 0,
        retry_backoff_s: float = 0.0,
    ) -> Any:
        """POST ``body`` asynchronously with custom headers, msgpack, and retries.

        Raises :class:`HTTPStatusError` on HTTP statuses of 400 or above and
        propagates connection/timeout errors after exhausting retries.
        """
        retries = max(0, int(max_retries))
        request_headers, raw_data, json_body = self._prepare_post_request(
            body, headers=headers, msgpack=msgpack
        )
        client = self._get_async_client()

        for attempt in range(retries + 1):
            is_last = attempt >= retries
            try:
                resp = await client.request(
                    "POST",
                    path,
                    data=raw_data,
                    json=json_body,
                    headers=request_headers or None,
                    timeout_s=timeout_s,
                )
            except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError, OSError):
                if is_last:
                    raise
                if retry_backoff_s > 0:
                    await asyncio.sleep(retry_backoff_s * float(attempt + 1))
                continue

            if resp.status in _RETRYABLE_STATUSES and not is_last:
                if retry_backoff_s > 0:
                    await asyncio.sleep(retry_backoff_s * float(attempt + 1))
                continue
            if resp.status >= 400:
                text = resp.text()
                raise HTTPStatusError(
                    f"POST {path} failed with HTTP {resp.status}: {text[:2000]}",
                    status=resp.status,
                    body=text,
                )
            return self._decode_post_response(
                resp, msgpack=msgpack, response_msgpack=response_msgpack
            )

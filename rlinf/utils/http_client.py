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


from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import aiohttp
import requests

from rlinf.scheduler.transport.codec import BinaryFrameCodec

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
_NO_PROXIES = {"http": None, "https": None, "all": None}
_CONTROL_CODEC = BinaryFrameCodec()
_SPLIT_ENVELOPE_KEY = "__rlinf_split_frame__"


def encode_control_frame(obj: Any, *, allow_python_objects: bool = False) -> bytes:
    """Encode an ``/rlinf/*`` control payload into a binary ``RLF1`` frame."""
    try:
        return bytes(_CONTROL_CODEC.encode(obj))
    except TypeError:
        if not allow_python_objects:
            raise
    skeleton, cpu_tensors, accel_tensors = _CONTROL_CODEC.split_payload(
        obj, allow_pickle_leaf=True
    )
    return bytes(
        _CONTROL_CODEC.encode(
            {
                _SPLIT_ENVELOPE_KEY: True,
                "skel": skeleton,
                "cpu": cpu_tensors,
                "accel": accel_tensors,
            }
        )
    )


def decode_control_frame(raw: bytes, *, allow_python_objects: bool = False) -> Any:
    """Decode a binary ``RLF1`` control response."""
    if not raw:
        return None
    decoded = _CONTROL_CODEC.decode(raw)
    if isinstance(decoded, dict) and decoded.get(_SPLIT_ENVELOPE_KEY) is True:
        if not allow_python_objects:
            raise ValueError(
                "Split Python-object control frames are not permitted on this route."
            )
        return _CONTROL_CODEC.reassemble_payload(
            decoded["skel"],
            decoded["cpu"],
            decoded["accel"],
            allow_pickle_leaf=True,
        )
    return decoded


@contextmanager
def no_proxy_env() -> Iterator[None]:
    """Temporarily unset HTTP and gRPC proxy env vars.

    Removes ``http_proxy`` / ``https_proxy`` / ``all_proxy`` / ``grpc_proxy``
    (both cases) from ``os.environ`` for the duration of the block, and
    restores the original values on exit. Any subprocess spawned (or env
    copied) inside the block inherits the stripped env, which is useful when
    the child's HTTP or gRPC client (e.g. sglang-router's Rust reqwest,
    sglang server's tokenizer-manager IPC, or PhyAI Gateway's gRPC backend
    client) would otherwise tunnel intra-cluster traffic through a
    user-configured proxy.
    """
    saved = {var: os.environ.pop(var, None) for var in _PROXY_ENV_VARS}
    try:
        yield
    finally:
        for var, val in saved.items():
            if val is not None:
                os.environ[var] = val


class HTTPStatusError(RuntimeError):
    """An error HTTP status (400 or above) from an async POST.

    Carries the status code and body text so callers can branch on them;
    still a RuntimeError subclass with the same message format the plain
    raise used, for backward compatibility.
    """

    def __init__(self, message: str, status: int, body: str) -> None:
        super().__init__(message)
        self.status = status
        self.body = body

    def __reduce__(self):
        """Reconstruct with every argument.

        The base class pickle only preserves ``args``, which here holds
        the message alone, so without this an unpickle would call the
        constructor with one argument instead of three.
        """
        return (type(self), (self.args[0], self.status, self.body))


class InferenceHTTPClient:
    """Thin HTTP client for an sglang router or server base URL.

    Both sync and async methods are provided. Async methods reuse a
    single lazily-created :class:`aiohttp.ClientSession`, so call
    :meth:`aclose` (or use ``async with``) to release sockets.


    Example::

        # sync
        client = InferenceHTTPClient("http://router:30000")
        out = client.generate(prompt="Hello", sampling_params={"max_new_tokens": 16})

        # async
        async with InferenceHTTPClient("http://router:30000") as c:
            pending = {asyncio.create_task(c.async_generate(prompt=p)) for p in prompts}
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    handle(task.result())
    """

    def __init__(
        self,
        base_url: str,
        connect_timeout: float = 10.0,
        max_connections: int = 1024 * 16,
        keepalive_timeout: Optional[float] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.connect_timeout = connect_timeout
        self.max_connections = max_connections
        self.keepalive_timeout = keepalive_timeout
        self._session: Optional[aiohttp.ClientSession] = None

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
            r = requests.get(
                f"{self.base_url}/health",
                timeout=5,
                proxies=_NO_PROXIES,
            )
            return r.status_code == 200
        except requests.exceptions.RequestException:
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
        session = self._get_or_create_session()
        try:
            async with session.get(
                f"{self.base_url}/health",
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                return resp.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError):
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
        allow_python_objects: bool = False,
        decode_frame: bool = False,
        timeout_s: Optional[float] = None,
    ) -> Any:
        """POST an ``application/x-rlinf-frame`` binary control request."""
        session = self._get_or_create_session()
        url = f"{self.base_url}{path}"
        headers = {"Content-Type": BinaryFrameCodec.CONTENT_TYPE}
        if decode_frame:
            headers["Accept"] = BinaryFrameCodec.CONTENT_TYPE
        body = encode_control_frame(obj, allow_python_objects=allow_python_objects)
        timeout = aiohttp.ClientTimeout(
            total=timeout_s,
            sock_connect=self.connect_timeout,
            sock_read=timeout_s,
        )
        async with session.post(
            url, data=body, headers=headers, timeout=timeout
        ) as resp:
            if resp.status >= 400:
                text = await resp.text()
                raise HTTPStatusError(
                    f"POST {url} failed with HTTP {resp.status}: {text}",
                    status=resp.status,
                    body=text,
                )
            if decode_frame:
                return decode_control_frame(
                    await resp.read(), allow_python_objects=allow_python_objects
                )
            return await resp.json()

    async def async_run_task_method(self, obj: Any) -> Any:
        """POST a binary ``TaskMethodInput`` frame to ``/rlinf/run_task_method``."""
        return await self._async_post_frame(
            "/rlinf/run_task_method",
            obj,
            allow_python_objects=True,
            decode_frame=True,
        )

    async def async_sync_hf_weight(self, obj: Any = None) -> dict:
        """Trigger an actor-to-rollout weight sync round via binary control frame."""
        return await self._async_post_frame(
            "/rlinf/sync_hf_weight",
            obj,
            allow_python_objects=False,
            decode_frame=False,
        )

    async def async_abort_generation(self, obj: Any = None) -> None:
        """Abort all in-flight generations via binary control frame."""
        await self._async_post_frame(
            "/rlinf/abort_generation",
            obj,
            allow_python_objects=False,
            decode_frame=False,
        )

    async def async_pause_generation(self, mode: str) -> dict:
        """Pause generation via sglang's native route (in_place / retract)."""
        return await self.async_post("/pause_generation", {"mode": mode})

    async def async_continue_generation(self) -> dict:
        """Continue generation via sglang's native route."""
        return await self.async_post("/continue_generation", {})

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------
    def _get_or_create_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            # limit         = total in-flight conns across all hosts
            # limit_per_host=0  → no separate per-host ceiling, so `limit` rules
            # enable_cleanup_closed helps reclaim sockets when peers hang up.
            connector_kwargs = {
                "limit": self.max_connections,
                "limit_per_host": 0,
                "enable_cleanup_closed": True,
            }
            if self.keepalive_timeout is not None:
                connector_kwargs["keepalive_timeout"] = self.keepalive_timeout
            connector = aiohttp.TCPConnector(**connector_kwargs)
            self._session = aiohttp.ClientSession(connector=connector)
        return self._session

    async def aclose(self) -> None:
        """Close the underlying aiohttp session, if one was created."""
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def __aenter__(self) -> "InferenceHTTPClient":
        self._get_or_create_session()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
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
        body: dict = {"return_logprob": return_logprob}
        if prompt is not None:
            body["text"] = prompt
        if input_ids is not None:
            body["input_ids"] = input_ids
        if sampling_params is not None:
            body["sampling_params"] = sampling_params
        if image_data is not None:
            body["image_data"] = image_data
        return body

    def post(
        self,
        path: str,
        body: dict,
        *,
        msgpack: bool = False,
        response_msgpack: bool = False,
        timeout_s: Optional[float] = None,
        max_retries: int = 0,
        retry_backoff_s: float = 0.0,
    ) -> dict:
        """POST ``body`` to ``path`` and return the decoded response.

        JSON by default. With ``msgpack=True`` the body (including torch tensors
        / numpy arrays) is serialized with ``rlinf.utils.msgpack_codec`` and the
        response is msgpack-decoded; transient 5xx / connection errors are then
        retried with linear backoff. Proxies are always stripped. Heavy deps
        (msgpack, torch, tianshou) are imported lazily so this module stays
        importable without them. ``response_msgpack=True`` instead sends JSON
        and decodes a plain msgpack response, as used by diffusion rollout APIs.
        """
        url = f"{self.base_url}{path}"
        retries = max(0, int(max_retries))
        retry_statuses = {500, 502, 503, 504}
        if msgpack:
            from rlinf.utils.msgpack_codec import pack_msgpack, unpack_msgpack

            ct = "application/msgpack"
            request_kwargs = {
                "data": pack_msgpack(self._to_msgpackable(body)),
                "headers": {"Content-Type": ct, "Accept": ct},
                "timeout": timeout_s,
            }
        else:
            # (connect, read) tuple: bound the TCP connect phase only.
            request_kwargs = {
                "json": body,
                "timeout": (self.connect_timeout, timeout_s),
            }

        last_error: Optional[Exception] = None
        for attempt in range(retries + 1):
            is_last = attempt >= retries
            try:
                resp = requests.post(url, proxies=_NO_PROXIES, **request_kwargs)
            except requests.exceptions.RequestException as exc:
                last_error = exc
                if is_last:
                    raise RuntimeError(
                        f"POST {url} failed after {retries + 1} attempt(s): {exc}"
                    ) from exc
                self._sleep_before_retry(attempt, retry_backoff_s)
                continue
            if resp.status_code in retry_statuses and not is_last:
                last_error = RuntimeError(
                    f"status={resp.status_code}, body={resp.text[:500]}"
                )
                self._sleep_before_retry(attempt, retry_backoff_s)
                continue
            if not resp.ok:
                detail = f"status={resp.status_code}, body={resp.text[:500]}"
                if last_error is not None:
                    detail += (
                        f" (after {retries + 1} attempt(s); prior error: {last_error})"
                    )
                raise RuntimeError(f"POST {url} failed: {detail}")
            if msgpack:
                if "msgpack" not in resp.headers.get("content-type", "").lower():
                    raise RuntimeError(
                        "expected a msgpack response, got content-type="
                        f"{resp.headers.get('content-type')!r}"
                    )
                return unpack_msgpack(resp.content)
            if response_msgpack:
                if "msgpack" not in resp.headers.get("content-type", "").lower():
                    raise RuntimeError("Expected a msgpack rollout response")
                import msgspec

                return msgspec.msgpack.decode(resp.content)
            if not resp.content.strip():
                # Some SGLang control endpoints return an empty 200 body.
                return {}
            return resp.json()

    @staticmethod
    def _sleep_before_retry(attempt: int, retry_backoff_s: float) -> None:
        if retry_backoff_s > 0:
            time.sleep(retry_backoff_s * float(attempt + 1))

    @staticmethod
    def _to_msgpackable(value: Any) -> Any:
        """Recursively convert torch tensors / tianshou Batch to plain types."""
        import torch

        try:
            from tianshou.data import Batch

            if isinstance(value, Batch):
                value = value.__getstate__()
        except ImportError:
            pass
        if torch.is_tensor(value):
            return value.detach().cpu().numpy()
        if isinstance(value, Mapping):
            return {
                str(k): InferenceHTTPClient._to_msgpackable(v) for k, v in value.items()
            }
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [InferenceHTTPClient._to_msgpackable(v) for v in value]
        return value

    async def async_post(
        self,
        path: str,
        body: dict,
        headers: Optional[dict[str, str]] = None,
        timeout_s: Optional[float] = None,
        *,
        msgpack: bool = False,
        response_msgpack: bool = False,
        max_retries: int = 0,
        retry_backoff_s: float = 0.0,
    ) -> dict:
        """POST ``body`` with custom headers, optional msgpack codec, and retries.

        Errors propagate: ``HTTPStatusError`` on an HTTP status of 400 or
        above, with status and body text.

        Args:
            path: Path appended to the base URL.
            body: Request body dict.
            headers: Extra request headers, e.g. a routing key for a router.
            timeout_s: Total timeout for the request, connect and read
                included; None waits indefinitely.
            msgpack: Serialize the request with ``rlinf.utils.msgpack_codec``
                and decode the msgpack response.
            response_msgpack: Send JSON and decode a plain msgpack response.
            max_retries: Number of retries on connection/5xx failures.
            retry_backoff_s: Linear backoff multiplier between retries.

        Returns:
            The decoded response payload.
        """
        session = self._get_or_create_session()
        request_headers = dict(headers or {})

        request_kwargs: dict[str, Any]
        if msgpack:
            from rlinf.utils.msgpack_codec import pack_msgpack, unpack_msgpack

            ct = "application/msgpack"
            request_headers.setdefault("Content-Type", ct)
            request_headers.setdefault("Accept", ct)
            request_kwargs = {"data": pack_msgpack(self._to_msgpackable(body))}
        else:
            request_kwargs = {"json": body}

        retries = max(0, int(max_retries))
        retry_statuses = {500, 502, 503, 504}
        timeout = aiohttp.ClientTimeout(
            total=timeout_s,
            sock_connect=self.connect_timeout,
            sock_read=timeout_s,
        )

        for attempt in range(retries + 1):
            is_last = attempt >= retries
            should_retry = False
            try:
                async with session.post(
                    f"{self.base_url}{path}",
                    headers=request_headers,
                    timeout=timeout,
                    **request_kwargs,
                ) as resp:
                    if resp.status in retry_statuses and not is_last:
                        await resp.read()
                        should_retry = True
                    else:
                        # ClientResponseError is not picklable and Ray would hide it
                        # behind "can't pickle"; raise HTTPStatusError (a RuntimeError
                        # subclass) with status and body instead.
                        if resp.status >= 400:
                            text = await resp.text()
                            raise HTTPStatusError(
                                f"POST {path} failed with HTTP {resp.status}: {text[:2000]}",
                                status=resp.status,
                                body=text,
                            )
                        if msgpack:
                            content_type = resp.headers.get("content-type", "").lower()
                            if "msgpack" not in content_type:
                                raise RuntimeError(
                                    "expected a msgpack response, got content-type="
                                    f"{resp.headers.get('content-type')!r}"
                                )
                            return unpack_msgpack(await resp.read())
                        if response_msgpack:
                            content_type = resp.headers.get("content-type", "").lower()
                            if "msgpack" not in content_type:
                                raise RuntimeError(
                                    "Expected a msgpack rollout response"
                                )
                            import msgspec

                            return msgspec.msgpack.decode(await resp.read())
                        raw = await resp.read()
                        if not raw.strip():
                            # Some SGLang control endpoints return an empty 200 body.
                            return {}
                        return await resp.json()
            except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError):
                if is_last:
                    raise
                should_retry = True
            if should_retry and retry_backoff_s > 0:
                await asyncio.sleep(retry_backoff_s * float(attempt + 1))

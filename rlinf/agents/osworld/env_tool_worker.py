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

"""Session-based RLinf ToolWorker bridging OSWorld agent loops to an HTTP VM pool."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import aiohttp
from omegaconf import DictConfig

from rlinf.agents.tool_call.schema import ToolChannelRequest, ToolChannelResponse
from rlinf.scheduler import Channel
from rlinf.workers.agent.tool_worker import ToolWorker


class OSWorldEnvToolWorker(ToolWorker):
    """Manage per-trajectory OSWorld VM sessions via a standalone HTTP warm pool.

    Keeps the RLinf training environment completely free of OSWorld/Docker/VM
    dependencies by delegating VM lifecycle, ``SetupController``,
    ``PythonController``, and task evaluation to an external HTTP service.
    """

    TOOL_NAMES = ("osworld_step", "osworld_evaluate")

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self._configure_from_cfg(cfg)

    def _configure_from_cfg(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        osworld_cfg = cfg.tools.osworld
        self.server_urls = self._parse_server_urls(osworld_cfg)
        self.server_url = self.server_urls[0]
        self.start_timeout_s = float(osworld_cfg.get("start_timeout_s", 600.0))
        self.step_timeout_s = float(osworld_cfg.get("step_timeout_s", 60.0))
        self.evaluate_timeout_s = float(osworld_cfg.get("evaluate_timeout_s", 120.0))
        self.close_timeout_s = float(osworld_cfg.get("close_timeout_s", 30.0))
        self.step_pause_s = float(osworld_cfg.get("step_pause_s", 2.0))
        self.max_connections = int(osworld_cfg.get("max_connections", 128))
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._request_processor_task: Optional[asyncio.Task] = None
        self._inflight_tasks: set[asyncio.Task] = set()
        self._session_pool: dict[str, str] = {}
        self._pool_active: dict[str, int] = dict.fromkeys(self.server_urls, 0)
        self._rr_cursor: int = 0

    @staticmethod
    def _parse_server_urls(osworld_cfg: Any) -> list[str]:
        raw = osworld_cfg.get("server_urls", None)
        if raw is None:
            raw = osworld_cfg.get("server_url", None)
        if raw is None:
            urls: list[str] = []
        elif isinstance(raw, str):
            urls = [url.strip().rstrip("/") for url in raw.split(",") if url.strip()]
        else:
            urls = [str(url).strip().rstrip("/") for url in raw if str(url).strip()]
        if not urls:
            raise ValueError(
                "tools.osworld.server_url(s) must specify at least one URL"
            )
        invalid_urls = [
            url for url in urls if not url.startswith(("http://", "https://"))
        ]
        if invalid_urls:
            raise ValueError(
                "tools.osworld.server_url(s) entries must start with 'http://' "
                f"or 'https://', got {invalid_urls!r}."
            )
        return list(dict.fromkeys(urls))

    def _select_pool(self) -> str:
        """Pick the least-loaded Warm Pool URL with round-robin tie-breaking."""
        pool_count = len(self.server_urls)
        if pool_count == 1:
            return self.server_urls[0]
        ordered = [
            self.server_urls[(self._rr_cursor + offset) % pool_count]
            for offset in range(pool_count)
        ]
        chosen = min(ordered, key=lambda pool_url: self._pool_active[pool_url])
        self._rr_cursor = (self.server_urls.index(chosen) + 1) % pool_count
        return chosen

    def init_worker(self, input_channel: Channel, output_channel: Channel) -> None:
        """Bind the tool worker's input and output channels."""
        self.input_channel = input_channel
        self.output_channel = output_channel

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None or self._http_session.closed:
            connector = aiohttp.TCPConnector(limit=self.max_connections)
            self._http_session = aiohttp.ClientSession(
                connector=connector, trust_env=False
            )
        return self._http_session

    def start_server(self) -> None:
        """Start the background request dispatch loop on the worker event loop."""
        loop = asyncio.get_running_loop()
        self._request_processor_task = loop.create_task(self._process_requests())

    async def stop_server(self) -> None:
        """Stop the request loop, cancel in-flight calls, and close HTTP pools."""
        if (
            self._request_processor_task is not None
            and not self._request_processor_task.done()
        ):
            self._request_processor_task.cancel()
            await asyncio.gather(self._request_processor_task, return_exceptions=True)
        for task in list(self._inflight_tasks):
            if not task.done():
                task.cancel()
        if self._inflight_tasks:
            await asyncio.gather(*self._inflight_tasks, return_exceptions=True)
            self._inflight_tasks.clear()
        if self._http_session is not None and not self._http_session.closed:
            await self._http_session.close()
        self._http_session = None

    async def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        timeout_s: float,
        base_url: Optional[str] = None,
    ) -> dict[str, Any]:
        session = self._ensure_http_session()
        url = f"{base_url or self.server_url}{path}"
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with session.post(url, json=payload, timeout=timeout) as resp:
            if resp.status >= 400:
                detail = await resp.text()
                raise RuntimeError(
                    f"OSWorld pool POST {url} failed with HTTP {resp.status}: {detail}"
                )
            data = await resp.json()
            if not isinstance(data, dict):
                raise RuntimeError(
                    f"OSWorld pool POST {url} returned non-object payload: {type(data).__name__}"
                )
            return data

    async def _handle_request(self, request: ToolChannelRequest) -> ToolChannelResponse:
        args = request.tool_args or {}
        try:
            if request.request_type == "session_start":
                pool_url = self._select_pool()
                self._session_pool[request.session_id] = pool_url
                self._pool_active[pool_url] += 1
                payload = {
                    "session_id": request.session_id,
                    "task_config": args["task_config"],
                    "domain": args.get("domain", ""),
                    "task_id": args.get("task_id", ""),
                }
                try:
                    data = await self._post_json(
                        "/sessions/start",
                        payload,
                        self.start_timeout_s,
                        base_url=pool_url,
                    )
                except Exception:
                    self._session_pool.pop(request.session_id, None)
                    self._pool_active[pool_url] = max(
                        0, self._pool_active[pool_url] - 1
                    )
                    raise
                return ToolChannelResponse(success=True, result=data)

            if request.request_type == "session_end":
                pool_url = self._session_pool.pop(request.session_id, None)
                try:
                    data = await self._post_json(
                        f"/sessions/{request.session_id}/close",
                        {},
                        self.close_timeout_s,
                        base_url=pool_url or self.server_url,
                    )
                finally:
                    if pool_url is not None:
                        self._pool_active[pool_url] = max(
                            0, self._pool_active[pool_url] - 1
                        )
                return ToolChannelResponse(success=True, result=data)

            if request.request_type == "execute":
                pool_url = self._session_pool.get(request.session_id, self.server_url)
                if request.tool_name == "osworld_step":
                    payload = {
                        "actions": list(args.get("actions", [])),
                        "pause": float(args.get("pause", self.step_pause_s)),
                    }
                    data = await self._post_json(
                        f"/sessions/{request.session_id}/step",
                        payload,
                        self.step_timeout_s,
                        base_url=pool_url,
                    )
                    return ToolChannelResponse(success=True, result=data)

                if request.tool_name == "osworld_evaluate":
                    data = await self._post_json(
                        f"/sessions/{request.session_id}/evaluate",
                        {},
                        self.evaluate_timeout_s,
                        base_url=pool_url,
                    )
                    return ToolChannelResponse(success=True, result=data)

                raise ValueError(
                    f"Unsupported OSWorld tool_name: {request.tool_name!r}"
                )

            raise ValueError(
                f"Unsupported ToolChannelRequest request_type: {request.request_type!r}"
            )
        except Exception as exc:
            return ToolChannelResponse(
                success=False, result=f"{type(exc).__name__}: {exc}"
            )

    async def _dispatch_one(self, request: ToolChannelRequest) -> None:
        response = await self._handle_request(request)
        await self.output_channel.put(
            response, key=request.session_id, async_op=True
        ).async_wait()

    async def _process_requests(self) -> None:
        while True:
            request: ToolChannelRequest = await self.input_channel.get(
                async_op=True
            ).async_wait()
            task = asyncio.create_task(self._dispatch_one(request))
            self._inflight_tasks.add(task)
            task.add_done_callback(self._inflight_tasks.discard)

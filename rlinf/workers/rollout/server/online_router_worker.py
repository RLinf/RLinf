# Copyright 2025 The RLinf Authors.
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

import asyncio
import copy
import json
import random
import time
import uuid
from typing import Any, Optional

from aiohttp import web
from omegaconf.dictconfig import DictConfig
from pydantic import BaseModel, ValidationError

from rlinf.scheduler import RPCError, Worker
from rlinf.utils.placement import ComponentPlacement
from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker


class CompleteRequest(BaseModel):
    """Complete request model."""

    prompt: str
    model: Optional[str] = None
    max_tokens: Optional[int] = 1024
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 50
    repetition_penalty: Optional[float] = 1.0
    stop: Optional[list[str]] = None
    stream: Optional[bool] = False


class CompleteResponse(BaseModel):
    """Complete response model."""

    id: str
    choices: list[dict[str, Any]]
    model: str
    created: int
    object: str = "text_completion"


class OnlineRouterWorker(Worker):
    """Online router worker exposing OpenAI completion routes over :class:`HTTPServer`."""

    def __init__(self, cfg: DictConfig, placement: ComponentPlacement):
        Worker.__init__(self)

        self._cfg = cfg

        # Configuration
        self._server_host = cfg.rollout_server.online_router.get("host", "0.0.0.0")
        self._server_port = cfg.rollout_server.online_router.get("port", 8081)
        self._rollout_instance_num = placement.rollout_num_model_instances
        # execute_on() takes process ranks; route each instance to its
        # entry process, the only one with an HTTP client.
        self._rollout_entry_ranks = [
            placement.rollout_model_instance_entry_process_rank(i)
            for i in range(self._rollout_instance_num)
        ]
        self._sampling_params = SGLangWorker.get_sampling_param_from_config(
            self._cfg.algorithm.sampling_params
        )
        if "stop" in self._cfg.algorithm.sampling_params:
            self._sampling_params["stop"] = self._cfg.algorithm.sampling_params["stop"]

        # Sync weight state management
        self._sync_model_lock = asyncio.Lock()
        self._sync_model_in_progress = False
        self._pending_requests: list[asyncio.Future] = []

        # Request synchronization state
        self._sync_in_progress = False
        self._old_requests_complete = asyncio.Event()
        self._new_requests_blocked = asyncio.Event()
        self._new_requests_blocked.set()  # Initially allow new requests
        self._blocked_requests: list[asyncio.Future] = []

        # Request tracking
        self._active_requests: dict[str, asyncio.Future] = {}

        self._http_server_name = "online_router"
        self._http_server = None
        self._server_started = False
        self._setup_routes()

    def _setup_routes(self):
        """Register HTTP routes on the worker's :class:`HTTPServer`."""
        server = self.create_http_server(
            self._http_server_name,
            host=self._server_host,
            port=self._server_port,
            register=True,
        )

        @server.post("/v1/completions")
        async def handle_complete(payload: Any):
            try:
                request = CompleteRequest.model_validate(payload or {})
            except ValidationError as exc:
                raise RPCError(422, str(exc)) from exc
            return await self._handle_complete(request)

        self._http_server = server

    async def server_start(self):
        """Start service."""
        if self._server_started:
            raise RuntimeError("OnlineRouterWorker HTTP server is already running.")
        if self._http_server is None:
            self._setup_routes()
        await self._http_server.start()
        self._server_port = self._http_server.port
        self._server_started = True
        self.log_info(f"service started on {self._server_host}:{self._server_port}")

    async def server_stop(self):
        """Stop service."""
        if not self._server_started and self._http_server is None:
            return
        await self.close_http_server(self._http_server_name)
        self._http_server = None
        self._server_started = False
        self.log_info("service stopped")

    async def _handle_complete(self, request: CompleteRequest):
        """Handle complete requests with synchronization support."""
        request_id = str(uuid.uuid4())
        start_time = time.time()

        # Check if sync is in progress
        if self._sync_in_progress:
            # Wait for old requests to complete
            await self._old_requests_complete.wait()
            # Block new requests during sync
            await self._new_requests_blocked.wait()

        # Create future for this request
        future = asyncio.Future()
        self._active_requests[request_id] = future

        try:
            # Forward request to rollout worker
            sglang_instance_id = random.randint(0, self._rollout_instance_num - 1)
            entry_rank = self._rollout_entry_ranks[sglang_instance_id]
            sampling_params = self._sampling_params
            if request.stop is not None:
                sampling_params = copy.deepcopy(self._sampling_params)
                sampling_params["stop"] = request.stop
            generate_result = (
                await self.rollout_worker.execute_on(entry_rank)
                .async_generate(prompt=request.prompt, sampling_params=sampling_params)
                .async_wait()
            )
            generate_result = generate_result[0][0]

            if not request.stream:
                # Create response
                response = CompleteResponse(
                    id=str(request_id),
                    choices=[
                        {
                            "text": generate_result["text"],
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": generate_result["meta_info"][
                                "finish_reason"
                            ]["type"],
                        }
                    ],
                    created=int(start_time),
                    model="test-model",
                    object="text_completion",
                ).model_dump()
            else:
                final_data = {
                    "id": request_id,
                    "object": "text_completion.chunk",
                    "created": int(start_time),
                    "model": "test-model",
                    "choices": [
                        {
                            "text": generate_result["text"],
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": "stop",
                        }
                    ],
                }
                sse_body = f"data: {json.dumps(final_data)}\n\ndata: [DONE]\n\n"
                response = web.Response(
                    text=sse_body,
                    content_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",  # Disable nginx buffering
                    },
                )

            # Set future result
            future.set_result(response)
            return response

        finally:
            # Clean up
            if request_id in self._active_requests:
                del self._active_requests[request_id]

    async def init_worker(self, rollout_worker: SGLangWorker):
        """Initialize the worker."""
        self.rollout_worker = rollout_worker

    async def sync_model_start(self):
        """Start model synchronization. Block new requests and wait for old ones to complete."""
        async with self._sync_model_lock:
            assert not self._sync_in_progress

            self.log_info("Starting model synchronization...")
            self._sync_in_progress = True

            # Clear the event to block new requests
            self._new_requests_blocked.clear()

            # Wait for all existing requests to complete
            if self._active_requests:
                self.log_info(
                    f"Waiting for {len(self._active_requests)} active requests to complete..."
                )
                # Wait for all active requests to finish
                await asyncio.gather(
                    *self._active_requests.values(), return_exceptions=True
                )

            # Set event to indicate old requests are complete
            self._old_requests_complete.set()
            self.log_info("All old requests completed, sync can proceed")

    async def sync_model_end(self):
        """End model synchronization. Resume processing of blocked requests."""
        async with self._sync_model_lock:
            assert self._sync_in_progress

            self.log_info("Ending model synchronization...")

            # Reset sync state
            self._sync_in_progress = False
            self._old_requests_complete.clear()

            # Allow new requests to proceed
            self._new_requests_blocked.set()

            self.log_info("Model synchronization completed, new requests can proceed")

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

"""Synchronous single-server FSDP → vLLM handoff."""

from __future__ import annotations

import threading
import time

from rlinf.scheduler import WorkerGroup
from rlinf.workers.rollout.session_server.server_worker import SessionServerWorker


class CompletionSessionWorker(SessionServerWorker):
    """Forward non-streaming OpenAI completions through the session backend pool."""

    async def complete(self, request: dict) -> tuple[int, dict]:
        """Return the response with its loaded policy version."""
        version = self.min_loaded_version()
        if version is None:
            raise RuntimeError("No policy has been published")
        start = time.monotonic()
        result = await self.select_backend_client().async_post(
            "/v1/completions", request, timeout_s=self._generate_timeout_s
        )
        self.record_forward(time.monotonic() - start)
        return version, result


class VLLMWTERunner:
    """Serialize inference and updates for one actor, server and session.

    Do not issue requests outside this runner. An interrupted update leaves
    inference disabled until the receiver has been restored.
    """

    def __init__(self, actor: WorkerGroup, rollout: WorkerGroup, session: WorkerGroup):
        self.actor = actor
        self.rollout = rollout
        self.session = session
        self._lock = threading.Lock()
        self.version = 0
        self._ready = False

    def init_workers(self) -> str:
        """Start from the same on-disk checkpoint on both sides."""
        with self._lock:
            if self._ready or self.version:
                raise RuntimeError("Create a new runner to restore a checkpoint")
            (url,) = self.rollout.init_worker().wait()
            self.actor.init_worker(url).wait()
            self.session.set_backend_endpoints(server_urls=[url]).wait()
            self.session.set_loaded_versions({0: self.version}).wait()
            self._ready = True
            return url

    def update_weights(self, version: int) -> int:
        """Push a full checkpoint, validate the receiver, then publish it."""
        with self._lock:
            if not self._ready or version <= self.version:
                raise ValueError("Expected a ready server and an increasing version")
            self._ready = False
            self.rollout.pause().wait()
            (count,) = self.actor.push_weights(version).wait()
            (loaded,) = self.rollout.loaded_version().wait()
            if loaded != version:
                raise RuntimeError(f"Expected version {version}, receiver has {loaded}")
            self.session.set_loaded_versions({0: loaded}).wait()
            self.rollout.resume().wait()
            self.version = loaded
            self._ready = True
            return count

    def complete(self, request: dict) -> tuple[int, dict]:
        """Run one synchronous request at a published version."""
        with self._lock:
            if not self._ready:
                raise RuntimeError("Inference unavailable during an incomplete update")
            (result,) = self.session.complete(request).wait()
            return result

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

"""Direct SGLang engine-session lifecycle, group pinning, and history cache.

When ``session_server.engine_session`` is enabled, each group is pinned to a
single SGLang engine worker (least active groups) and each trajectory opens a
non-streaming SGLang session (``/open_session`` without ``streaming=True``,
chaining turns via ``session_params.rid``). This keeps prefix KV and Mamba
recurrent caches warm without holding ``req_to_token_pool`` slots across tool
or simulator steps.

When fallback full-history resend is needed (``engine_session=False`` or
``keep_sessions_on_weight_sync=False``), this manager also tracks each live
trajectory's committed text and base64 images until trajectory close. That
fallback buffer is bounded by active concurrency (``max_inflight_groups``)
rather than a hard per-turn drop cap, so fallback mode should always run with
bounded ``rollout_buffer.max_inflight_groups``.
"""

import asyncio
from typing import Any, Callable, Optional

from rlinf.utils.http_client import InferenceHTTPClient
from rlinf.workers.rollout.session_server.payload import routing_key_for

__all__ = ["EngineSessionManager"]


class EngineSessionManager:
    """Manages direct engine pinning, SGLang engine sessions, and history cache."""

    def __init__(
        self,
        *,
        capacity: int,
        generate_timeout_s: float,
        keep_sessions_on_weight_sync: bool,
        log_warning: Callable[[str], None],
    ) -> None:
        self._capacity = int(capacity)
        self._generate_timeout_s = float(generate_timeout_s)
        self._keep_sessions_on_weight_sync = bool(keep_sessions_on_weight_sync)
        self._log_warning = log_warning

        self._router_client: Optional[InferenceHTTPClient] = None
        self._engine_clients: list[InferenceHTTPClient] = []
        self._engine_urls: list[str] = []
        self._draining_indices: set[int] = set()
        self._group_engine_idx: dict[int, int] = {}
        self._engine_active_groups: list[int] = []
        self._discarded_groups: set[int] = set()
        self._retained_history_bytes: int = 0

    @property
    def retained_history_bytes(self) -> int:
        """Total bytes of fallback text/image history currently held in RAM."""
        return self._retained_history_bytes

    @property
    def engine_clients(self) -> list[InferenceHTTPClient]:
        """Configured direct engine clients (empty on the router-only path)."""
        return self._engine_clients

    def configure(
        self,
        *,
        router_client: Optional[InferenceHTTPClient],
        engine_clients: list[InferenceHTTPClient],
    ) -> None:
        """Bind router and direct engine HTTP clients at server startup."""
        self._router_client = router_client
        self._engine_clients = list(engine_clients)
        self._engine_urls = [
            getattr(client, "base_url", "").rstrip("/")
            for client in self._engine_clients
        ]
        self._draining_indices.clear()
        self._engine_active_groups = [0] * len(self._engine_clients)
        self._group_engine_idx.clear()
        self._discarded_groups.clear()

    def register_engine_url(self, server_url: str) -> bool:
        """Dynamically attach a newly scaled-out SGLang engine URL."""
        norm = server_url.rstrip("/")
        if norm in self._engine_urls:
            idx = self._engine_urls.index(norm)
            if idx in self._draining_indices:
                self._draining_indices.remove(idx)
                return True
            return False
        self._engine_clients.append(InferenceHTTPClient(norm, keepalive_timeout=4.0))
        self._engine_urls.append(norm)
        self._engine_active_groups.append(0)
        return True

    def unregister_engine_url(self, server_url: str) -> bool:
        """Stop pinning new groups to a scaled-in SGLang engine URL."""
        norm = server_url.rstrip("/")
        if norm not in self._engine_urls:
            return False
        idx = self._engine_urls.index(norm)
        self._draining_indices.add(idx)
        return True

    async def aclose(self) -> None:
        """Close all direct engine HTTP clients and clear load-balancing state."""
        if self._engine_clients:
            await asyncio.gather(
                *(client.aclose() for client in self._engine_clients),
                return_exceptions=True,
            )
        self._engine_clients = []
        self._engine_urls = []
        self._draining_indices.clear()
        self._engine_active_groups = []
        self._group_engine_idx.clear()
        self._discarded_groups.clear()
        self._router_client = None

    def mark_group_discarded(self, group_id: int) -> None:
        """Prevent late siblings of a voided group from pinning an engine."""
        self._discarded_groups.add(group_id)

    def clear_group_discarded(self, group_id: int) -> None:
        """Forget a discard guard once its group record expires."""
        self._discarded_groups.discard(group_id)

    def client_for_group(
        self, group_id: int, *, allow_pin: bool = True
    ) -> Optional[InferenceHTTPClient]:
        """Return the direct SGLang engine client pinned to ``group_id``.

        Assigns each new live group to the engine with the fewest active
        groups and keeps it pinned there until released. Discarded groups or
        lookups with ``allow_pin=False`` never create new pins or increment
        active counts. Falls back to ``router_client`` when no direct engine
        clients are configured.
        """
        if self._engine_clients:
            if len(self._engine_active_groups) != len(self._engine_clients):
                self._engine_active_groups = [0] * len(self._engine_clients)
            idx = self._group_engine_idx.get(group_id)
            if idx is not None:
                return self._engine_clients[idx]
            if not allow_pin or group_id in self._discarded_groups:
                return self._router_client
            eligible = [
                i
                for i in range(len(self._engine_clients))
                if i not in self._draining_indices
            ]
            if not eligible:
                return self._router_client
            idx = min(eligible, key=lambda i: self._engine_active_groups[i])
            self._group_engine_idx[group_id] = idx
            self._engine_active_groups[idx] += 1
            return self._engine_clients[idx]
        return self._router_client

    def release_group(self, group_id: int) -> None:
        """Release ``group_id``'s engine pin and active-group load count."""
        idx = self._group_engine_idx.pop(group_id, None)
        if idx is not None and 0 <= idx < len(self._engine_active_groups):
            self._engine_active_groups[idx] = max(
                0, self._engine_active_groups[idx] - 1
            )

    def append_history(
        self,
        session: Any,
        text: str,
        images: Optional[list[str]],
    ) -> None:
        """Record committed text and images for fallback full-history resends."""
        session.committed_text += text
        added = len(text)
        if images:
            session.all_image_data.extend(images)
            added += sum(len(img) for img in images)
        session.history_bytes += added
        self._retained_history_bytes += added

    def clear_history(self, session: Any) -> None:
        """Release any retained text and image history for ``session``."""
        session.committed_text = ""
        session.all_image_data.clear()
        if session.history_bytes:
            self._retained_history_bytes = max(
                0, self._retained_history_bytes - session.history_bytes
            )
            session.history_bytes = 0

    async def open_session(
        self, group_id: int, routing_key: int
    ) -> tuple[str, InferenceHTTPClient]:
        """Open a non-streaming SGLang session pinned to the group's engine worker."""
        client = self.client_for_group(group_id)
        if client is None:
            raise RuntimeError(
                f"No engine client available to open session for group {group_id}"
            )
        headers = {"X-SMG-Routing-Key": str(routing_key)}
        # Omit streaming=True so SGLang returns req_to_token_pool slots between
        # turns instead of deadlocking once concurrent sessions reach
        # max_running_requests. Multi-turn chaining uses session_params.rid.
        opened = await client.async_post(
            "/open_session",
            {"capacity_of_str_len": self._capacity},
            headers=headers,
            timeout_s=self._generate_timeout_s,
        )
        if isinstance(opened, str) and opened:
            return opened, client
        if isinstance(opened, dict):
            session_id = opened.get("session_id") or opened.get("id")
            if session_id:
                return str(session_id), client
        raise RuntimeError(
            f"SGLang /open_session did not return a session_id; got {opened!r}"
        )

    async def close_session(self, session: Any) -> None:
        """Close the engine-side SGLang session of one trajectory, best effort."""
        engine_sid = session.engine_session_id
        client = session.engine_client
        session.engine_session_id = None
        session.engine_client = None
        session.last_engine_rid = None
        session.pending_engine_session_close = False
        if engine_sid is None:
            return
        if client is None:
            client = self.client_for_group(session.group_id, allow_pin=False)
        if client is None:
            return
        headers = {"X-SMG-Routing-Key": str(routing_key_for(session.group_id))}
        try:
            await client.async_post(
                "/close_session",
                {"session_id": engine_sid},
                headers=headers,
                timeout_s=min(self._generate_timeout_s, 30.0),
            )
        except Exception as exc:
            self._log_warning(
                f"Closing engine session {engine_sid} for group "
                f"{session.group_id} failed ({exc!r})."
            )

    async def close_all(self, groups: dict[int, Any], *, force: bool = False) -> None:
        """Close active engine-side sessions, deferring any in-flight request."""
        to_close: list[Any] = []
        for group in groups.values():
            for session in group.sessions.values():
                if session.engine_session_id is None:
                    continue
                if not force and session.inflight:
                    session.pending_engine_session_close = True
                else:
                    to_close.append(session)
        if to_close:
            await asyncio.gather(
                *(self.close_session(s) for s in to_close),
                return_exceptions=True,
            )

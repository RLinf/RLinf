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

"""Default-deny ASGI path whitelist keyed on the TCP peer address."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Callable, MutableMapping

# Loopback values of ``scope["client"][0]``.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})


class PeerWhitelistMiddleware:
    """ASGI middleware enforcing an exact path allowlist for non-local peers.

    HTTP requests whose TCP peer is loopback pass through untouched. For any
    other peer (including scopes without a verifiable client address), only
    paths matching ``allowed_paths`` pass; all other paths receive HTTP 403
    before reaching the inner app. Non-HTTP scopes pass through untouched.
    """

    def __init__(self, app: Any, allowed_paths: Collection[str]) -> None:
        self.app = app
        self._allowed_paths = frozenset(allowed_paths)
        paths = ", ".join(sorted(self._allowed_paths))
        self._forbidden_body = (
            "403 Forbidden: non-local requests are only allowed on the "
            f"permitted paths ({paths})."
        ).encode("utf-8")

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Any],
        send: Callable[[MutableMapping[str, Any]], Any],
    ) -> None:
        if scope["type"] == "http":
            client = scope.get("client")
            peer = client[0] if client else None
            if (
                peer not in _LOOPBACK_HOSTS
                and scope.get("path", "") not in self._allowed_paths
            ):
                await self._send_forbidden(send, self._forbidden_body)
                return
        await self.app(scope, receive, send)

    @staticmethod
    async def _send_forbidden(
        send: Callable[[MutableMapping[str, Any]], Any],
        body: bytes,
    ) -> None:
        """Answer the request with a plain-text 403."""
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

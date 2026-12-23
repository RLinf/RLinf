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

"""Error types for the transport and HTTP layers."""

from __future__ import annotations


def _reconstruct_transport_error(
    cls: type[TransportError],
    message: str,
    status: int | None,
    body: str,
) -> TransportError:
    """Rebuild a pickled :class:`TransportError` with its HTTP metadata."""
    return cls(message, status=status, body=body)


class TransportError(RuntimeError):
    """Unified error raised when a CPU, accelerator, or HTTP transport operation fails."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: str = "",
    ) -> None:
        """Store optional HTTP status code and response body alongside ``message``."""
        super().__init__(message)
        self.status = status
        self.body = body

    def __reduce__(
        self,
    ) -> tuple[
        object,
        tuple[type[TransportError], str, int | None, str],
    ]:
        """Preserve ``status`` and ``body`` when pickled across Ray workers."""
        message = str(self.args[0]) if self.args else ""
        return (
            _reconstruct_transport_error,
            (type(self), message, self.status, self.body),
        )

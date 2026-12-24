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

"""Backend-neutral session adapter contract for agentic LLM rollouts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional

from omegaconf import DictConfig

if TYPE_CHECKING:
    from rlinf.scheduler import Cluster, WorkerGroup
    from rlinf.scheduler.placement import PlacementStrategy
    from rlinf.utils.http_client import InferenceHTTPClient
    from rlinf.utils.placement import ModelParallelComponentPlacement


class AgenticSessionAdapter:
    """Encapsulates backend-specific agentic session server hooks.

    Subclasses own sampling defaults, session validation, discard TTL, turn
    validation, backend generation forwarding, session server launch, and
    endpoint binding so :class:`AgenticEntry` stays backend-neutral.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self._cfg = cfg

    @classmethod
    def validate_server_backend(
        cls, cfg: DictConfig, *, default_task_type: str
    ) -> None:
        """Validate server backend mode and env before task-type dispatch."""
        raise NotImplementedError(
            f"{cls.__name__} must implement validate_server_backend()"
        )

    @classmethod
    def validate_session_config(
        cls,
        cfg: DictConfig,
        *,
        placement_factory: Callable[[], ModelParallelComponentPlacement],
    ) -> None:
        """Validate backend-specific session server configuration."""
        raise NotImplementedError(
            f"{cls.__name__} must implement validate_session_config()"
        )

    @classmethod
    def default_sampling_params(cls, cfg: DictConfig) -> dict[str, Any]:
        """Resolve backend sampling defaults from the run config."""
        raise NotImplementedError(
            f"{cls.__name__} must implement default_sampling_params()"
        )

    def discard_record_ttl_s(self) -> float:
        """Return how long discarded group records stay cached in seconds."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement discard_record_ttl_s()"
        )

    def validate_turn(
        self,
        input_ids: list[int],
        entry: str,
        body_fields: Optional[dict[str, Any]],
        sampling_overrides: Any,
        merged_params: dict[str, Any],
    ) -> Optional[str]:
        """Return a client error string before forwarding a turn, or None."""
        del input_ids, entry, body_fields, sampling_overrides, merged_params
        return None

    async def generate(
        self,
        client: InferenceHTTPClient,
        forwarded: dict[str, Any],
        *,
        routing_key: int,
        version_start: int,
        timeout_s: float,
    ) -> dict[str, Any] | tuple[int, str]:
        """Forward one generation turn to the backend HTTP client."""
        raise NotImplementedError(f"{type(self).__name__} must implement generate()")

    @classmethod
    def launch_session_server(
        cls,
        cfg: DictConfig,
        cluster: Cluster,
        rollout_placement: PlacementStrategy,
    ) -> tuple[Any, Any]:
        """Launch the session server group and optional router group."""
        raise NotImplementedError(
            f"{cls.__name__} must implement launch_session_server()"
        )

    @classmethod
    def connect_endpoints(
        cls,
        session_server: WorkerGroup,
        rollout: WorkerGroup,
        session_router: Optional[WorkerGroup],
        placement: ModelParallelComponentPlacement,
    ) -> Optional[str]:
        """Bind backend endpoints to the session server; return router URL if any."""
        raise NotImplementedError(f"{cls.__name__} must implement connect_endpoints()")

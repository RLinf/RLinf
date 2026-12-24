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

"""Agentic session adapter for router-backed SGLang HTTP servers."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Callable, Optional

from omegaconf import DictConfig, OmegaConf, open_dict

from rlinf.workers.rollout.session_server.agentic_adapter import AgenticSessionAdapter

if TYPE_CHECKING:
    from rlinf.scheduler import Cluster, WorkerGroup
    from rlinf.scheduler.placement import PlacementStrategy
    from rlinf.utils.http_client import InferenceHTTPClient
    from rlinf.utils.placement import ModelParallelComponentPlacement


def _coerce_cfg_int(cfg: DictConfig, key: str, default: int, *, path: str) -> int:
    value = cfg.get(key, None)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path}.{key} must be an integer, found {value!r}.")
    return int(value)


def _coerce_cfg_float(cfg: DictConfig, key: str, default: float, *, path: str) -> float:
    value = cfg.get(key, None)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}.{key} must be a number, found {value!r}.")
    return float(value)


class SGLangAgenticAdapter(AgenticSessionAdapter):
    """Agentic session adapter for router-backed SGLang HTTP servers."""

    @classmethod
    def validate_server_backend(
        cls, cfg: DictConfig, *, default_task_type: str
    ) -> None:
        """Require SGLang server mode and validate session-server env rules."""
        del default_task_type
        backend_type = OmegaConf.select(
            cfg, "rollout.sglang.backend_type", default="engine"
        )
        if backend_type != "server":
            raise ValueError(
                f"session_server.enable requires rollout.sglang.backend_type "
                f"'server', found {backend_type!r}: the session servers forward "
                "generates to the engines' HTTP frontends."
            )
        sglang_cfg = OmegaConf.select(cfg, "rollout.sglang", default=None)
        if sglang_cfg is not None:
            from rlinf.workers.rollout.sglang.server_args import validate_env

            validate_env(
                sglang_cfg.get("env", None),
                backend_type=sglang_cfg.get("backend_type", "engine"),
                session_server_enabled=True,
            )

    @classmethod
    def validate_session_config(
        cls,
        cfg: DictConfig,
        *,
        placement_factory: Callable[[], ModelParallelComponentPlacement],
    ) -> None:
        """Populate and validate SGLang router and session settings."""
        with open_dict(cfg):
            if cfg.rollout.get("router", None) is None:
                cfg.rollout.router = {}
            router_cfg = cfg.rollout.router
            if router_cfg.get("enable", None) is None:
                router_cfg.enable = True
            else:
                router_cfg.enable = bool(router_cfg.enable)
            router_cfg.type = router_cfg.get("type", None) or "sglang"
            router_cfg.policy = router_cfg.get("policy", None) or "manual"
            router_cfg.assignment_mode = (
                router_cfg.get("assignment_mode", None) or "min_load"
            )
            router_cfg.disable_retries = bool(
                True
                if router_cfg.get("disable_retries", None) is None
                else router_cfg.get("disable_retries")
            )
            router_cfg.request_timeout_secs = _coerce_cfg_int(
                router_cfg, "request_timeout_secs", 1800, path="rollout.router"
            )
            # The router CLI's argparse expects an integer for max-idle-secs.
            router_cfg.max_idle_secs = _coerce_cfg_int(
                router_cfg, "max_idle_secs", 600, path="rollout.router"
            )
            router_cfg.disable_health_check = bool(
                True
                if router_cfg.get("disable_health_check", None) is None
                else router_cfg.get("disable_health_check")
            )
            router_cfg.max_concurrent_requests = _coerce_cfg_int(
                router_cfg, "max_concurrent_requests", -1, path="rollout.router"
            )
            router_cfg.log_level = router_cfg.get("log_level", None) or "warn"

        if not cfg.rollout.router.enable:
            raise ValueError(
                "session_server.enable requires rollout.router.enable to be true "
                "for agentic tasks: the session servers forward generates through "
                "a router so a group's requests stay on one engine."
            )
        if cfg.rollout.router.type != "sglang":
            raise ValueError(
                f"session_server.enable requires rollout.router.type 'sglang': "
                f"the session servers forward generates through a router so a "
                f"group's requests stay on one engine; found "
                f"{cfg.rollout.router.type!r}."
            )
        if cfg.rollout.router.policy not in ("manual", "cache_aware"):
            raise ValueError(
                f"rollout.router.policy must be 'manual' or 'cache_aware' when the "
                f"session server is enabled, found {cfg.rollout.router.policy!r}: the "
                "engines' peer-address whitelist covers only the endpoints "
                "these two policies call."
            )
        if not cfg.rollout.router.disable_health_check:
            raise ValueError(
                "rollout.router.disable_health_check must be true when the "
                "session server is enabled: the router's /health probes generate "
                "tokens, and engine liveness is already watched by the rollout "
                "worker."
            )
        generate_timeouts = [
            float(cfg.session_server.generate_timeout_s),
            *(
                float(settings.generate_timeout_s)
                for settings in cfg.session_server.per_task.values()
            ),
        ]
        if max(generate_timeouts) > float(cfg.rollout.router.request_timeout_secs):
            raise ValueError(
                f"rollout.router.request_timeout_secs "
                f"({cfg.rollout.router.request_timeout_secs}) must be >= "
                f"session_server.generate_timeout_s and every "
                f"session_server.per_task.*.generate_timeout_s (largest found: "
                f"{max(generate_timeouts)}): the router drops a request at its "
                "own timeout before the session server's generate timeout "
                "fires."
            )
        if cfg.cluster.get("auto_scheduler", False):
            raise ValueError(
                "rollout.router 'sglang' cannot run with cluster.auto_scheduler: "
                "auto-scheduler migration moves requests between rollout "
                "instances, which breaks the router's per-group worker pinning."
            )
        # sglang-router 0.3.x hardcodes a 50s forwarding pool idle timeout.
        router_pool_idle = _coerce_cfg_float(
            cfg.rollout.router,
            "pool_idle_timeout_secs",
            50.0,
            path="rollout.router",
        )
        if not math.isfinite(router_pool_idle) or router_pool_idle < 0:
            raise ValueError(
                "rollout.router.pool_idle_timeout_secs must be finite and >= 0, "
                f"found {router_pool_idle!r}."
            )
        if cfg.session_server.engine_keep_alive_s <= router_pool_idle:
            raise ValueError(
                f"session_server.engine_keep_alive_s "
                f"({cfg.session_server.engine_keep_alive_s}) must be greater "
                f"than rollout.router.pool_idle_timeout_secs "
                f"({router_pool_idle}): the router's forwarding client would "
                "reuse an idle connection the engine's uvicorn has already "
                "closed (an ECONNRESET race)."
            )
        try:
            import sglang_router  # noqa: F401
        except ImportError:
            raise ValueError(
                "rollout.router.type 'sglang' requires the sglang_router "
                "package; install it in the training environment."
            )
        if cfg.session_server.num_servers < 1 or cfg.session_server.payload_shards < 1:
            raise ValueError(
                f"session_server.num_servers and session_server.payload_shards "
                f"must both be >= 1, found {cfg.session_server.num_servers} and "
                f"{cfg.session_server.payload_shards}."
            )
        component_placement = placement_factory()
        if component_placement.rollout_num_model_instances == 1:
            logging.warning(
                "session_server.enable with a single rollout instance: the "
                "router adds a forwarding hop but no routing; it stays "
                "supported so single-node runs need no separate config."
            )

    @classmethod
    def default_sampling_params(cls, cfg: DictConfig) -> dict[str, Any]:
        """Resolve SGLang sampling defaults from ``cfg``."""
        from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

        return SGLangWorker.get_default_sampling_params(cfg)

    def discard_record_ttl_s(self) -> float:
        """Match the SGLang router's routing-key idle timeout."""
        return float(self._cfg.rollout.router.max_idle_secs)

    async def generate(
        self,
        client: InferenceHTTPClient,
        forwarded: dict[str, Any],
        *,
        routing_key: int,
        version_start: int,
        timeout_s: float,
    ) -> dict[str, Any]:
        """POST one turn to the SGLang router's ``/generate`` endpoint."""
        del version_start
        headers = {"X-SMG-Routing-Key": str(routing_key)}
        return await client.async_post(
            "/generate", forwarded, headers=headers, timeout_s=timeout_s
        )

    @classmethod
    def launch_session_server(
        cls,
        cfg: DictConfig,
        cluster: Cluster,
        rollout_placement: PlacementStrategy,
    ) -> tuple[Any, Any]:
        """Launch the session server group and shared SGLang router."""
        from rlinf.workers.rollout.sglang.launcher import (
            launch_sglang_session_server,
        )

        return launch_sglang_session_server(cfg, cluster, rollout_placement)

    @classmethod
    def connect_endpoints(
        cls,
        session_server: WorkerGroup,
        rollout: WorkerGroup,
        session_router: Optional[WorkerGroup],
        placement: ModelParallelComponentPlacement,
    ) -> str:
        """Register SGLang servers on the router and return its base URL."""
        del session_server, placement
        from rlinf.workers.rollout.sglang import attach_workers_to_router

        return attach_workers_to_router(session_router, rollout, init_router=True)

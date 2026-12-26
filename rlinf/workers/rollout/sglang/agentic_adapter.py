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

"""Agentic session adapter and control-plane backend for SGLang HTTP servers."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

from omegaconf import DictConfig, OmegaConf, open_dict

from rlinf.workers.rollout.session_server.agentic_adapter import (
    AgenticSessionAdapter,
    AgenticSessionBackend,
    AgenticTurnError,
    AgenticTurnRequest,
    AgenticTurnResult,
)
from rlinf.workers.rollout.session_server.payload import extract_topk_logprobs
from rlinf.workers.rollout.sglang.sampling import to_sglang_sampling_params

if TYPE_CHECKING:
    from rlinf.scheduler import Cluster, WorkerGroup
    from rlinf.scheduler.placement import PlacementStrategy
    from rlinf.utils.http_client import InferenceHTTPClient
    from rlinf.utils.placement import ModelParallelComponentPlacement


def _parse_sglang_response(
    raw: dict[str, Any],
    *,
    return_logprobs: bool,
    top_logprobs_k: int,
) -> AgenticTurnResult | AgenticTurnError:
    """Parse an SGLang ``/generate`` JSON response into a backend-neutral turn result."""
    meta_info = raw.get("meta_info") or {}
    output_ids = raw.get("output_ids")
    if not isinstance(output_ids, list):
        return AgenticTurnError(
            500,
            f"the router response has no output_ids; got keys {sorted(raw)}",
        )
    finish_reason = dict(meta_info.get("finish_reason") or {})
    if finish_reason.get("type") == "abort":
        # HTTP 200 with a truncated output is how an engine-side abort
        # surfaces; half a turn must never reach the payload.
        return AgenticTurnError(
            503,
            "the engine aborted this generation; the turn failed and "
            "no payload was written",
        )
    if any(type(token) is not int or token < 0 for token in output_ids):
        return AgenticTurnError(500, "engine output_ids must be non-negative integers")

    raw_version = meta_info.get("weight_version")
    if raw_version == "default":
        return AgenticTurnError(
            500,
            'the engine reported weight_version "default": it has not '
            "been written a version yet; staleness cannot be computed",
        )
    if isinstance(raw_version, bool):
        return AgenticTurnError(
            500,
            f"the engine reported a non-integer weight_version {raw_version!r}",
        )
    try:
        weight_version = int(raw_version)
    except (TypeError, ValueError):
        return AgenticTurnError(
            500,
            f"the engine reported a non-integer weight_version {raw_version!r}",
        )

    token_logprobs: Optional[list[float]] = None
    top_logprob_ids: Optional[list[list[int]]] = None
    top_logprobs: Optional[list[list[float]]] = None
    if return_logprobs or top_logprobs_k > 0:
        try:
            token_lps, top_logprob_ids, top_logprobs = extract_topk_logprobs(
                meta_info, output_ids, top_logprobs_k
            )
        except ValueError as exc:
            return AgenticTurnError(500, f"invalid engine logprobs: {exc}")
        if return_logprobs:
            if len(output_ids) == 0 and token_lps is None:
                token_logprobs = []
            elif token_lps is None:
                return AgenticTurnError(500, "engine omitted output_token_logprobs")
            else:
                token_logprobs = token_lps

    raw_prompt_tokens = meta_info.get("prompt_tokens")
    if isinstance(raw_prompt_tokens, str) and raw_prompt_tokens.isdecimal():
        prompt_tokens: Any = int(raw_prompt_tokens)
    else:
        prompt_tokens = raw_prompt_tokens
    if prompt_tokens is not None and (
        type(prompt_tokens) is not int or prompt_tokens < 0
    ):
        return AgenticTurnError(
            500, "engine prompt_tokens must be a non-negative integer"
        )

    return AgenticTurnResult(
        output_ids=output_ids,
        finish_reason=finish_reason,
        weight_version=weight_version,
        text=raw.get("text"),
        token_logprobs=token_logprobs,
        top_logprob_ids=top_logprob_ids,
        top_logprobs=top_logprobs,
        prompt_tokens=prompt_tokens,
        cached_tokens=meta_info.get("cached_tokens", 0),
    )


class SGLangAgenticAdapter(AgenticSessionAdapter):
    """Data-plane session adapter for router-backed SGLang HTTP servers."""

    @staticmethod
    def has_tokenizer(cfg: DictConfig) -> bool:
        """SGLang skips tokenizer initialization when detokenization is disabled."""
        return bool(OmegaConf.select(cfg, "rollout.detokenize", default=True))

    def discard_record_ttl_s(self) -> float:
        """Match the SGLang router's routing-key idle timeout."""
        return float(self._cfg.rollout.router.max_idle_secs)

    def validate_turn(
        self,
        input_ids: list[int],
        sampling_params: dict[str, Any],
        *,
        entry: Literal["generate", "multimodal", "chat"] = "generate",
        extra_fields: Optional[dict[str, Any]] = None,
        has_images: bool = False,
    ) -> Optional[str]:
        """Reject invalid or tokenizer-dependent sampling params for SGLang."""
        del input_ids, entry, extra_fields, has_images
        if (
            "no_stop_trim" in sampling_params
            and type(sampling_params["no_stop_trim"]) is not bool
        ):
            return "no_stop_trim must be a bool"
        if not self.has_tokenizer(self._cfg):
            if sampling_params.get("stop") or sampling_params.get("stop_regex"):
                return "SGLang string stop sequences require rollout.detokenize=true"
            min_new = sampling_params.get("min_new_tokens")
            if type(min_new) is int and min_new > 0:
                return "SGLang min_new_tokens > 0 requires rollout.detokenize=true"
        return None

    async def generate(
        self,
        client: InferenceHTTPClient,
        request: AgenticTurnRequest,
        *,
        timeout_s: float,
    ) -> AgenticTurnResult | AgenticTurnError:
        """POST one turn to the SGLang router's ``/generate`` endpoint."""
        payload: dict[str, Any] = dict(request.extra_fields)
        if request.request_id is not None:
            payload.setdefault("rid", request.request_id)
        payload["input_ids"] = request.input_ids
        payload["sampling_params"] = to_sglang_sampling_params(request.sampling_params)
        if request.images:
            payload["image_data"] = request.images
        payload["return_logprob"] = (
            request.return_logprobs or request.top_logprobs_k > 0
        )
        if request.top_logprobs_k > 0:
            payload["top_logprobs_num"] = request.top_logprobs_k

        headers = {"X-SMG-Routing-Key": str(request.routing_key)}
        raw = await client.async_post(
            "/generate", payload, headers=headers, timeout_s=timeout_s
        )
        return _parse_sglang_response(
            raw,
            return_logprobs=request.return_logprobs,
            top_logprobs_k=request.top_logprobs_k,
        )


class SGLangSessionBackend(AgenticSessionBackend):
    """Control-plane config validation and lifecycle for SGLang agentic sessions."""

    adapter_cls = SGLangAgenticAdapter

    @classmethod
    def validate_session_config(
        cls,
        cfg: DictConfig,
        *,
        placement_factory: Callable[[], ModelParallelComponentPlacement],
    ) -> None:
        """Require SGLang server mode, validate env, and populate router settings."""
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

        from rlinf.config import coerce_cfg_float, coerce_cfg_int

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
            router_cfg.request_timeout_secs = coerce_cfg_int(
                router_cfg, "request_timeout_secs", 1800, path="rollout.router"
            )
            # The router CLI's argparse expects an integer for max-idle-secs.
            router_cfg.max_idle_secs = coerce_cfg_int(
                router_cfg, "max_idle_secs", 600, path="rollout.router"
            )
            router_cfg.disable_health_check = bool(
                True
                if router_cfg.get("disable_health_check", None) is None
                else router_cfg.get("disable_health_check")
            )
            router_cfg.max_concurrent_requests = coerce_cfg_int(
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
        router_pool_idle = coerce_cfg_float(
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
        defaults = cls.adapter_cls.default_sampling_params(cfg)
        if not cls.adapter_cls.has_tokenizer(cfg) and defaults.get("stop_regex"):
            raise ValueError(
                "SGLang session server requires rollout.detokenize=True "
                "when sampling_params sets stop_regex."
            )
        component_placement = placement_factory()
        if component_placement.rollout_num_model_instances == 1:
            logging.warning(
                "session_server.enable with a single rollout instance: the "
                "router adds a forwarding hop but no routing; it stays "
                "supported so single-node runs need no separate config."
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

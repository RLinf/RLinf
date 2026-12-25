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

"""Agentic session adapter and control-plane backend for vLLM HTTP servers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

from omegaconf import DictConfig, OmegaConf

from rlinf.workers.rollout.session_server.agentic_adapter import (
    AgenticSessionAdapter,
    AgenticSessionBackend,
    AgenticTurnError,
    AgenticTurnRequest,
    AgenticTurnResult,
)
from rlinf.workers.rollout.session_server.payload import parse_token_logprobs

if TYPE_CHECKING:
    from rlinf.scheduler import Cluster, WorkerGroup
    from rlinf.scheduler.placement import PlacementStrategy
    from rlinf.utils.http_client import InferenceHTTPClient
    from rlinf.utils.placement import ModelParallelComponentPlacement


# Session field names map directly to the OpenAI completion request.
_SAMPLING_FIELDS = {
    "temperature": "temperature",
    "top_k": "top_k",
    "top_p": "top_p",
    "min_p": "min_p",
    "repetition_penalty": "repetition_penalty",
    "logit_bias": "logit_bias",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "seed": "seed",
    "stop": "stop",
    "stop_token_ids": "stop_token_ids",
    "ignore_eos": "ignore_eos",
    "skip_special_tokens": "skip_special_tokens",
    "spaces_between_special_tokens": "spaces_between_special_tokens",
    "max_new_tokens": "max_tokens",
    "min_new_tokens": "min_tokens",
    "no_stop_trim": "include_stop_str_in_output",
}

_DEFAULT_DISCARD_TTL_S = 600.0


def _validate_sampling(
    cfg: DictConfig, params: dict[str, Any], *, require_max_tokens: bool
) -> Optional[str]:
    unsupported = params.keys() - _SAMPLING_FIELDS.keys()
    if unsupported:
        return f"Unsupported vLLM sampling parameters: {sorted(unsupported)}"
    if "no_stop_trim" in params and type(params["no_stop_trim"]) is not bool:
        return "vLLM no_stop_trim must be a bool"
    max_tokens = params.get("max_new_tokens")
    min_tokens = params.get("min_new_tokens", 0)
    # An agent can supply the limit per turn instead of setting a default.
    if require_max_tokens or "max_new_tokens" in params:
        if type(max_tokens) is not int or max_tokens <= 0:
            return "vLLM max_new_tokens must be a positive integer"
    if (
        type(min_tokens) is not int
        or min_tokens < 0
        or (max_tokens is not None and min_tokens > max_tokens)
    ):
        return "vLLM min_new_tokens must be an integer in [0, max_new_tokens]"
    # At unit temperature vLLM can return the unmodified model distribution
    # independently of sampling. Otherwise only processed logprobs include
    # temperature, and other transformations would change the PPO denominator.
    sampling_temperature = params.get("temperature")
    if (
        type(sampling_temperature) not in (int, float)
        or not 0 <= sampling_temperature <= 2
    ):
        return "vLLM sampling temperature must be in [0, 2]."
    temperature = cfg.algorithm.sampling_params.temperature
    if temperature == 1 or not cfg.rollout.get("return_logprobs"):
        return None
    if (
        sampling_temperature != temperature
        or params.get("top_k", -1) not in (-1, 0)
        or params.get("top_p", 1) != 1
        or params.get("min_p", 0)
        or params.get("repetition_penalty", 1) != 1
        or params.get("frequency_penalty", 0)
        or params.get("presence_penalty", 0)
        or params.get("logit_bias")
        or params.get("min_new_tokens", 0)
    ):
        return (
            f"FSDP scores the full vocabulary at temperature={temperature}. "
            "Use that temperature without truncation, penalties or token masks "
            "for vLLM rollout logprobs, or use policy temperature=1."
        )
    return None


def _parse_response(
    response: dict[str, Any],
    input_ids: list[int],
    version: int,
    *,
    return_logprobs: bool,
) -> AgenticTurnResult | AgenticTurnError:
    """Parse vLLM's completion reply directly into a backend-neutral turn result."""
    (choice,) = response["choices"]
    reason = choice["finish_reason"]
    if reason == "abort":
        return AgenticTurnError(
            503,
            "the engine aborted this generation; the turn failed and "
            "no payload was written",
        )
    if reason not in ("stop", "length"):
        raise ValueError(f"Unexpected vLLM finish reason {reason!r}")
    if choice.get("prompt_token_ids") != input_ids:
        raise ValueError("vLLM prompt_token_ids differ from the submitted input_ids")
    output_ids = choice["token_ids"]
    if not isinstance(output_ids, list) or any(
        type(token) is not int or token < 0 for token in output_ids
    ):
        raise ValueError("vLLM token_ids must be non-negative integers")

    # A retracted turn can resume under newer weights. Spans must cover
    # the output in order; empty outputs may report an empty span list.
    spans = choice.get("weight_versions")
    if not isinstance(spans, list):
        raise ValueError(f"Missing vLLM weight_versions: {spans!r}")
    end, last_version = 0, version
    if not spans:
        if output_ids:
            raise ValueError(f"Missing vLLM weight_versions: {spans!r}")
    else:
        for span in spans:
            value = span["version"]
            if (
                not isinstance(value, str)
                or not value.isdecimal()
                or int(value) < last_version
                or span["start"] != end
                or type(span["end"]) is not int
                or span["end"] <= end
            ):
                raise ValueError(f"Invalid vLLM weight_versions: {spans!r}")
            end, last_version = span["end"], int(value)
    if end != len(output_ids):
        raise ValueError(
            f"vLLM weight_versions cover {end} of {len(output_ids)} tokens"
        )

    token_logprobs: Optional[list[float]] = None
    if return_logprobs:
        raw_lps = (choice.get("logprobs") or {}).get("token_logprobs")
        token_logprobs = parse_token_logprobs(raw_lps, output_ids)
        if token_logprobs is None:
            if not output_ids:
                token_logprobs = []
            else:
                raise ValueError("vLLM omitted token_logprobs")

    usage = response["usage"]
    prompt_tokens = usage["prompt_tokens"]
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        raise ValueError(
            f"vLLM prompt_tokens must be a non-negative integer, got {prompt_tokens!r}"
        )
    finish_reason: dict[str, Any] = {"type": reason}
    if choice.get("stop_reason") is not None:
        finish_reason["matched"] = choice["stop_reason"]
    return AgenticTurnResult(
        output_ids=output_ids,
        finish_reason=finish_reason,
        weight_version=last_version,
        text=choice["text"],
        token_logprobs=token_logprobs,
        prompt_tokens=prompt_tokens,
        cached_tokens=(usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens", 0
        ),
    )


class VLLMAgenticAdapter(AgenticSessionAdapter):
    """Data-plane session adapter translating token-ID turns to vLLM completions."""

    def discard_record_ttl_s(self) -> float:
        """Keep direct session discard records for ten minutes."""
        return _DEFAULT_DISCARD_TTL_S

    def validate_turn(
        self,
        input_ids: list[int],
        sampling_params: dict[str, Any],
        *,
        entry: Literal["generate", "multimodal", "chat"] = "generate",
        extra_fields: Optional[dict[str, Any]] = None,
        has_images: bool = False,
    ) -> Optional[str]:
        """Return a client error before acquiring media or forwarding."""
        if entry != "generate" or extra_fields or has_images:
            return "vLLM text sessions accept input_ids and sampling_params only"
        if any(type(t) is not int or t < 0 for t in input_ids):
            return "input_ids must contain non-negative integer token IDs"
        return _validate_sampling(self._cfg, sampling_params, require_max_tokens=True)

    async def generate(
        self,
        client: InferenceHTTPClient,
        request: AgenticTurnRequest,
        *,
        timeout_s: float,
    ) -> AgenticTurnResult | AgenticTurnError:
        """Forward a token-ID turn to vLLM ``/v1/completions``."""
        from rlinf.utils.http_client import HTTPStatusError

        vllm_request: dict[str, Any] = {
            _SAMPLING_FIELDS[key]: value
            for key, value in request.sampling_params.items()
        }
        vllm_request.update(
            model=self._cfg.rollout.model.model_path,
            prompt=request.input_ids,
            add_special_tokens=False,
            return_token_ids=True,
            return_weight_versions=True,
        )
        if request.return_logprobs:
            vllm_request["logprobs"] = 0
        try:
            response = await client.async_post(
                "/v1/completions", vllm_request, timeout_s=timeout_s
            )
        except HTTPStatusError as exc:
            if exc.status is not None and 400 <= exc.status < 500:
                return AgenticTurnError(
                    exc.status, "vLLM rejected the completion request"
                )
            raise RuntimeError(
                f"vLLM completion failed with HTTP {exc.status}"
            ) from exc
        return _parse_response(
            response,
            request.input_ids,
            request.version_start,
            return_logprobs=request.return_logprobs,
        )


class VLLMSessionBackend(AgenticSessionBackend):
    """Control-plane config validation and lifecycle for vLLM agentic sessions."""

    adapter_cls = VLLMAgenticAdapter

    @classmethod
    def validate_session_config(
        cls,
        cfg: DictConfig,
        *,
        placement_factory: Callable[[], ModelParallelComponentPlacement],
    ) -> None:
        """Require direct text sessions and the FSDP actor that implements WTE."""
        del placement_factory
        if OmegaConf.select(cfg, "rollout.vllm.backend_type") != "server":
            raise ValueError(
                "session_server.enable requires rollout.vllm.backend_type 'server'."
            )
        if cfg.actor.training_backend != "fsdp":
            raise ValueError(
                "vLLM server training requires actor.training_backend='fsdp'."
            )
        if (
            cfg.algorithm.get("kl_beta") != 0
            or cfg.algorithm.get("reinpp_kl_beta", 0) != 0
        ):
            raise ValueError(
                "vLLM server training requires algorithm.kl_beta=0 and "
                "algorithm.reinpp_kl_beta=0 because async FSDP does not "
                "compute reference policy logprobs for KL penalties."
            )
        if OmegaConf.select(cfg, "rollout.router.enable", default=False):
            raise ValueError(
                "vLLM sessions use direct server URLs and require "
                "rollout.router.enable=false."
            )
        if cfg.session_server.engine_keep_alive_s <= 4:
            raise ValueError(
                "session_server.engine_keep_alive_s must exceed the direct "
                "HTTP client's 4s idle timeout, found "
                f"{cfg.session_server.engine_keep_alive_s}."
            )
        temperature = OmegaConf.select(cfg, "algorithm.sampling_params.temperature")
        if (
            type(temperature) not in (float, int)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError(
                "FSDP requires a finite positive algorithm.sampling_params.temperature."
            )
        if cfg.rollout.get("return_logprobs"):
            # vLLM raises smaller temperatures to 0.01 and rejects values above 2.
            if not 0.01 <= temperature <= 2:
                raise ValueError(
                    "vLLM rollout logprobs require a policy temperature in [0.01, 2]."
                )
        error = _validate_sampling(
            cfg, cls.adapter_cls.default_sampling_params(cfg), require_max_tokens=False
        )
        if error:
            raise ValueError(error)
        if cfg.session_server.topk_log_probs:
            raise ValueError(
                "vLLM text sessions require session_server.topk_log_probs=0, "
                f"found {cfg.session_server.topk_log_probs}."
            )

    @classmethod
    def launch_session_server(
        cls,
        cfg: DictConfig,
        cluster: Cluster,
        rollout_placement: PlacementStrategy,
    ) -> tuple[Any, Any]:
        """Launch direct session servers without an external router."""
        if OmegaConf.select(cfg, "rollout.vllm.backend_type") != "server":
            return None, None
        from rlinf.workers.rollout.session_server.server_worker import (
            launch_session_server_group,
        )

        session_server, _ = launch_session_server_group(cfg, cluster, rollout_placement)
        return session_server, None

    @classmethod
    def connect_endpoints(
        cls,
        session_server: WorkerGroup,
        rollout: WorkerGroup,
        session_router: Optional[WorkerGroup],
        placement: ModelParallelComponentPlacement,
    ) -> Optional[str]:
        """Bind each session server directly to all vLLM server URLs."""
        del session_router
        from rlinf.workers.rollout.vllm.server_worker import connect_session_server

        connect_session_server(
            session_server,
            rollout,
            placement.rollout_num_model_instances,
        )
        return None

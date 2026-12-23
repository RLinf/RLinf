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

"""Translate token-ID turns to vLLM completions and validate version spans."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    from rlinf.utils.http_client import InferenceHTTPClient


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


def validate_session_config(cfg: DictConfig) -> None:
    """Require direct text sessions and the actor that implements WTE."""
    if cfg.actor.training_backend != "fsdp":
        raise ValueError("vLLM server training requires actor.training_backend='fsdp'.")
    if cfg.algorithm.get("kl_beta") != 0:
        raise ValueError(
            "vLLM server training requires algorithm.kl_beta=0 because async FSDP "
            "does not compute reference policy logprobs for the KL penalty."
        )
    if OmegaConf.select(cfg, "rollout.router.enable", default=False):
        raise ValueError(
            "vLLM sessions use direct server URLs and require rollout.router.enable=false."
        )
    if cfg.session_server.engine_keep_alive_s <= 4:
        raise ValueError(
            "session_server.engine_keep_alive_s must exceed the direct HTTP client's "
            f"4s idle timeout, found {cfg.session_server.engine_keep_alive_s}."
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
        # vLLM raises smaller sampling temperatures to 0.01 and rejects values above 2.
        if not 0.01 <= temperature <= 2:
            raise ValueError(
                "vLLM rollout logprobs require a policy temperature in [0.01, 2]."
            )
    error = _validate_sampling(
        cfg, default_sampling_params(cfg), require_max_tokens=False
    )
    if error:
        raise ValueError(error)
    if cfg.session_server.topk_log_probs:
        raise ValueError(
            "vLLM text sessions require session_server.topk_log_probs=0, "
            f"found {cfg.session_server.topk_log_probs}."
        )


def default_sampling_params(cfg: DictConfig) -> dict:
    """Resolve the sampling defaults used by session forwarding and verification."""
    sampling = cfg.rollout.get("sampling_params") or cfg.algorithm.sampling_params
    params = OmegaConf.to_container(sampling, resolve=True)
    if params.pop("do_sample", True):
        params.setdefault("temperature", cfg.algorithm.sampling_params.temperature)
    else:
        params["temperature"] = 0
    return params


def validate_turn(
    cfg: DictConfig,
    input_ids: list[int],
    entry: str,
    body_fields: dict | None,
    sampling_overrides: object,
    params: dict,
) -> str | None:
    """Return a client error before the session acquires media or sends a request."""
    if entry != "generate" or body_fields:
        return "vLLM text sessions accept input_ids and sampling_params only"
    if sampling_overrides is not None and not isinstance(sampling_overrides, dict):
        return "vLLM sampling_params must be an object"
    if any(type(t) is not int or t < 0 for t in input_ids):
        return "input_ids must contain non-negative integer token IDs"
    return _validate_sampling(cfg, params, require_max_tokens=True)


def _validate_sampling(
    cfg: DictConfig, params: dict, *, require_max_tokens: bool
) -> str | None:
    unsupported = params.keys() - _SAMPLING_FIELDS.keys()
    if unsupported:
        return f"Unsupported vLLM sampling parameters: {sorted(unsupported)}"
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


async def generate(
    client: InferenceHTTPClient,
    cfg: DictConfig,
    forwarded: dict,
    version: int,
    timeout_s: float,
) -> dict | tuple[int, str]:
    """Return a token-ID completion or the backend's request rejection status."""
    from rlinf.utils.http_client import HTTPStatusError

    request = {
        _SAMPLING_FIELDS[key]: value
        for key, value in forwarded["sampling_params"].items()
    }
    request.update(
        model=cfg.rollout.model.model_path,
        prompt=forwarded["input_ids"],
        add_special_tokens=False,
        return_token_ids=True,
        return_weight_versions=True,
    )
    if forwarded["return_logprob"]:
        request["logprobs"] = 0
    try:
        response = await client.async_post(
            "/v1/completions", request, timeout_s=timeout_s
        )
    except HTTPStatusError as exc:
        if exc.status is not None and 400 <= exc.status < 500:
            return exc.status, "vLLM rejected the completion request"
        raise RuntimeError(f"vLLM completion failed with HTTP {exc.status}") from exc
    return _parse_response(response, forwarded["input_ids"], version)


def _parse_response(response: dict, input_ids: list[int], version: int) -> dict:
    """Normalize vLLM's single completion for the shared turn and payload checks."""
    (choice,) = response["choices"]
    reason = choice["finish_reason"]
    if reason == "abort":
        return {"output_ids": [], "meta_info": {"finish_reason": {"type": "abort"}}}
    if reason not in ("stop", "length"):
        raise ValueError(f"Unexpected vLLM finish reason {reason!r}")
    if choice.get("prompt_token_ids") != input_ids:
        raise ValueError("vLLM prompt_token_ids differ from the submitted input_ids")
    output_ids = choice["token_ids"]
    # A retracted turn can resume under newer weights. Spans must cover
    # the output in order; the session keeps its admission version separately.
    spans = choice.get("weight_versions")
    end, last_version = 0, version
    if not isinstance(spans, list) or not spans:
        raise ValueError(f"Missing vLLM weight_versions: {spans!r}")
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
    usage = response["usage"]
    finish_reason = {"type": reason}
    if choice.get("stop_reason") is not None:
        finish_reason["matched"] = choice["stop_reason"]
    return {
        "text": choice["text"],
        "output_ids": output_ids,
        "meta_info": {
            "finish_reason": finish_reason,
            "weight_version": str(last_version),
            "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens", 0
            ),
            "output_token_logprobs": (choice.get("logprobs") or {}).get(
                "token_logprobs"
            ),
        },
    }

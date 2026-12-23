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

from omegaconf import DictConfig, OmegaConf


class VLLMRequestAdapter:
    """Use vLLM's token-ID completions API for text sessions."""

    path = "/v1/completions"

    @staticmethod
    def default_sampling_params(cfg: DictConfig) -> dict:
        sampling = cfg.rollout.get("sampling_params") or cfg.algorithm.sampling_params
        params = OmegaConf.to_container(sampling, resolve=True)
        if not params.pop("do_sample"):
            params["temperature"] = 0
        return params

    @staticmethod
    def validate_turn(input_ids, entry, body_fields, sampling_overrides) -> None:
        if entry != "generate" or body_fields:
            raise ValueError(
                "vLLM text sessions accept input_ids and sampling_params only"
            )
        if sampling_overrides is not None and not isinstance(sampling_overrides, dict):
            raise ValueError("vLLM sampling_params must be an object")
        if isinstance(input_ids, list) and any(
            type(t) is not int or t < 0 for t in input_ids
        ):
            raise ValueError("input_ids must contain non-negative integer token IDs")

    @staticmethod
    def build_request(cfg: DictConfig, forwarded: dict) -> dict:
        """Build one non-streaming completion from the agent's exact prompt IDs."""
        params = forwarded["sampling_params"]
        supported = {
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "stop",
            "stop_token_ids",
            "ignore_eos",
            "skip_special_tokens",
            "spaces_between_special_tokens",
            "max_new_tokens",
            "min_new_tokens",
            "no_stop_trim",
        }
        unsupported = params.keys() - supported
        if unsupported:
            raise ValueError(
                f"Unsupported vLLM sampling parameters: {sorted(unsupported)}"
            )
        request = dict(params)
        request["max_tokens"] = request.pop("max_new_tokens")
        request["min_tokens"] = request.pop("min_new_tokens", 0)
        request["include_stop_str_in_output"] = request.pop("no_stop_trim", False)
        request.update(
            model=cfg.rollout.model.model_path,
            prompt=forwarded["input_ids"],
            add_special_tokens=False,
            return_token_ids=True,
            return_weight_versions=True,
        )
        if forwarded["return_logprob"]:
            request["logprobs"] = 0
        return request

    @staticmethod
    def parse_response(response: dict, input_ids: list[int], version: int) -> dict:
        """Normalize vLLM's single completion for the shared turn and payload checks."""
        (choice,) = response["choices"]
        reason = choice["finish_reason"]
        if reason == "abort":
            return {"output_ids": [], "meta_info": {"finish_reason": {"type": "abort"}}}
        if reason not in ("stop", "length"):
            raise ValueError(f"Unexpected vLLM finish reason {reason!r}")
        if choice.get("prompt_token_ids") != input_ids:
            raise ValueError(
                "vLLM prompt_token_ids differ from the submitted input_ids"
            )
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

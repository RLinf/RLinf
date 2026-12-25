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

"""Backend-neutral session turn IR, data-plane adapter, and control-plane backend."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Literal, Optional

from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    from rlinf.scheduler import Cluster, WorkerGroup
    from rlinf.scheduler.placement import PlacementStrategy
    from rlinf.utils.http_client import InferenceHTTPClient
    from rlinf.utils.placement import ModelParallelComponentPlacement


_CORE_STOCHASTIC_KEYS = ("temperature", "top_k", "top_p", "repetition_penalty")
_ZERO_DEFAULT_STOCHASTIC_KEYS = ("min_p", "presence_penalty", "frequency_penalty")
_COMMON_SAMPLING_KEYS = (
    "ignore_eos",
    "skip_special_tokens",
    "spaces_between_special_tokens",
    "logit_bias",
    "seed",
)


@dataclass(frozen=True)
class AgenticTurnRequest:
    """Backend-neutral generation request emitted by :class:`AgenticEntry`."""

    input_ids: list[int]
    sampling_params: dict[str, Any]
    return_logprobs: bool
    top_logprobs_k: int = 0
    images: Optional[list[str]] = None
    extra_fields: dict[str, Any] = field(default_factory=dict)
    entry: Literal["generate", "multimodal", "chat"] = "generate"
    routing_key: int = 0
    version_start: int = 0
    request_id: Optional[str] = None


@dataclass(frozen=True)
class AgenticTurnResult:
    """Backend-neutral generation result consumed by :class:`AgenticEntry`."""

    output_ids: list[int]
    finish_reason: dict[str, Any]
    weight_version: int
    text: Optional[str] = None
    token_logprobs: Optional[list[float]] = None
    top_logprob_ids: Optional[list[list[int]]] = None
    top_logprobs: Optional[list[list[float]]] = None
    prompt_tokens: Optional[int] = None
    cached_tokens: int = 0


@dataclass(frozen=True)
class AgenticTurnError:
    """HTTP error returned by a backend adapter without raising an exception."""

    status_code: int
    message: str


def parse_sampling_params_from_config(
    sampling_cfg: Any,
    *,
    fallback_temperature: Any = None,
    include_tokenizer_controls: bool = True,
) -> dict[str, Any]:
    """Normalize a config ``sampling_params`` mapping into canonical RLinf defaults.

    Args:
        sampling_cfg: Raw mapping or :class:`DictConfig` from
            ``rollout.sampling_params`` or ``algorithm.sampling_params``.
        fallback_temperature: Temperature fallback used when ``do_sample`` is
            enabled and ``sampling_cfg`` omits ``temperature``.
        include_tokenizer_controls: Whether tokenizer-dependent controls
            (string ``stop`` and ``min_new_tokens``) may be forwarded. When
            ``False`` (e.g., SGLang with ``rollout.detokenize=False``),
            ``min_new_tokens`` is omitted and non-empty ``stop`` raises
            :class:`ValueError`.

    Returns:
        A plain dictionary of canonical RLinf sampling parameters.
    """
    if sampling_cfg is None:
        return {}
    raw = (
        OmegaConf.to_container(sampling_cfg, resolve=True)
        if isinstance(sampling_cfg, DictConfig)
        else sampling_cfg
    )
    if not isinstance(raw, Mapping):
        raise TypeError(f"sampling_params must be a mapping, got {type(raw).__name__}.")
    source = dict(raw)
    raw_do_sample = source.pop("do_sample", None)
    if raw_do_sample is None:
        do_sample = True
    elif type(raw_do_sample) is not bool:
        raise ValueError(
            f"sampling_params.do_sample must be a bool or None, got {raw_do_sample!r}."
        )
    else:
        do_sample = raw_do_sample

    raw_use_greedy = source.pop("use_greedy", None)
    if raw_use_greedy is not None:
        if type(raw_use_greedy) is not bool:
            raise ValueError(
                "sampling_params.use_greedy must be a bool or None, "
                f"got {raw_use_greedy!r}."
            )
        if raw_use_greedy:
            do_sample = False

    if not do_sample:
        for key in (*_CORE_STOCHASTIC_KEYS, *_ZERO_DEFAULT_STOCHASTIC_KEYS):
            source.pop(key, None)
        params: dict[str, Any] = {"temperature": 0}
    else:
        params = {}
        temperature = source.pop("temperature", None)
        if temperature is None:
            temperature = fallback_temperature
        if temperature is not None:
            params["temperature"] = temperature
        for key in ("top_k", "top_p", "repetition_penalty"):
            val = source.pop(key, None)
            if val is not None:
                params[key] = val
        for key in _ZERO_DEFAULT_STOCHASTIC_KEYS:
            val = source.pop(key, None)
            if val is not None:
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    if float(val) != 0.0:
                        params[key] = float(val)
                else:
                    params[key] = val

    # Preserve an explicit ``max_new_tokens: null`` so backend validators can
    # distinguish an invalid null from an omitted per-turn limit.
    if "max_new_tokens" in source:
        params["max_new_tokens"] = source.pop("max_new_tokens")

    min_new_tokens = source.pop("min_new_tokens", None)
    if min_new_tokens is not None:
        max_new = params.get("max_new_tokens")
        if (
            type(min_new_tokens) is not int
            or min_new_tokens < 0
            or (type(max_new) is int and min_new_tokens > max_new)
        ):
            raise ValueError(
                "sampling_params.min_new_tokens must be an integer in "
                f"[0, max_new_tokens], got {min_new_tokens!r}."
            )
        if include_tokenizer_controls:
            params["min_new_tokens"] = min_new_tokens

    stop = source.pop("stop", None)
    if stop is not None and stop != [] and stop != "":
        if not include_tokenizer_controls:
            raise ValueError("sampling_params.stop requires rollout.detokenize=True.")
        params["stop"] = stop

    stop_token_ids = source.pop("stop_token_ids", None)
    if stop_token_ids is not None:
        if isinstance(stop_token_ids, (str, bytes, Mapping)) or not isinstance(
            stop_token_ids, Iterable
        ):
            raise TypeError(
                "sampling_params.stop_token_ids must be a sequence of token IDs, "
                f"got {type(stop_token_ids).__name__}."
            )
        parsed_stop_token_ids: list[int] = []
        for tid in stop_token_ids:
            if isinstance(tid, bool) or tid is None:
                raise TypeError(
                    "sampling_params.stop_token_ids entries must be integers, "
                    f"got {tid!r}."
                )
            parsed_stop_token_ids.append(int(tid))
        if parsed_stop_token_ids:
            params["stop_token_ids"] = parsed_stop_token_ids

    no_stop_trim = source.pop("no_stop_trim", None)
    if no_stop_trim is not None:
        if type(no_stop_trim) is not bool:
            raise ValueError(
                "sampling_params.no_stop_trim must be a bool or None, "
                f"got {no_stop_trim!r}."
            )
        params["no_stop_trim"] = no_stop_trim

    for key in _COMMON_SAMPLING_KEYS:
        val = source.pop(key, None)
        if val is not None:
            params[key] = val

    # Preserve unrecognized keys so backend validators reject typos explicitly.
    params.update(source)
    return params


class AgenticSessionAdapter:
    """Data-plane adapter translating turns between :class:`AgenticEntry` and a backend.

    Owns per-turn validation, discard TTL, and HTTP request/response translation
    against :class:`AgenticTurnRequest` / :class:`AgenticTurnResult`. Control-plane
    config validation and cluster lifecycle hooks live on
    :class:`AgenticSessionBackend`.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self._cfg = cfg

    @staticmethod
    def has_tokenizer(cfg: DictConfig) -> bool:
        """Return whether the backend initializes a tokenizer for generation."""
        return True

    @classmethod
    def default_sampling_params(cls, cfg: DictConfig) -> dict[str, Any]:
        """Resolve canonical sampling defaults consistently across backends."""
        sampling_cfg = OmegaConf.select(cfg, "rollout.sampling_params", default=None)
        if sampling_cfg is None:
            sampling_cfg = OmegaConf.select(
                cfg, "algorithm.sampling_params", default=None
            )
        if sampling_cfg is None:
            return {}
        fallback_temp = OmegaConf.select(
            cfg, "algorithm.sampling_params.temperature", default=None
        )
        return parse_sampling_params_from_config(
            sampling_cfg,
            fallback_temperature=fallback_temp,
            include_tokenizer_controls=cls.has_tokenizer(cfg),
        )

    def discard_record_ttl_s(self) -> float:
        """Return how long discarded group records stay cached in seconds."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement discard_record_ttl_s()"
        )

    def validate_turn(
        self,
        input_ids: list[int],
        sampling_params: dict[str, Any],
        *,
        entry: Literal["generate", "multimodal", "chat"] = "generate",
        extra_fields: Optional[dict[str, Any]] = None,
        has_images: bool = False,
    ) -> Optional[str]:
        """Return a client error string before acquiring media or forwarding, or None."""
        del input_ids, sampling_params, entry, extra_fields, has_images
        return None

    async def generate(
        self,
        client: InferenceHTTPClient,
        request: AgenticTurnRequest,
        *,
        timeout_s: float,
    ) -> AgenticTurnResult | AgenticTurnError:
        """Forward one backend-neutral turn request and parse the backend reply."""
        raise NotImplementedError(f"{type(self).__name__} must implement generate()")


class AgenticSessionBackend:
    """Control-plane config validation and cluster lifecycle for agentic sessions."""

    adapter_cls: ClassVar[type[AgenticSessionAdapter]]

    @classmethod
    def validate_session_config(
        cls,
        cfg: DictConfig,
        *,
        placement_factory: Callable[[], ModelParallelComponentPlacement],
    ) -> None:
        """Validate backend-specific agentic session server configuration."""
        raise NotImplementedError(
            f"{cls.__name__} must implement validate_session_config()"
        )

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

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

"""Registry for embodied sglang adapter classes.

An sglang adapter turns an RLinf env observation batch into model action chunks
over a launched ``sglang serve`` HTTP server. It is registered per
``cfg.model_type`` with a *lazy* builder (mirroring
``rlinf.models._register_builtin_models``) so importing this module never
force-imports a model's heavy deps; the builder runs only on lookup.

An adapter whose server cannot batch every env together also defines
``request_groups(env_obs)``; the worker then sends one request per group.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

import numpy as np
import torch

from rlinf.config import SupportedModel
from rlinf.utils.obs_compression import infer_obs_batch_size

if TYPE_CHECKING:
    from rlinf.hybrid_engines.sglang.common.weight_target import (
        SGLangWeightTarget,
        WeightLoader,
    )

_SGLANG_ADAPTER_REGISTRY: dict[str, Callable[[], type]] = {}


@dataclass(frozen=True)
class EndpointSpec:
    """HTTP route path and msgpack framing for one serving mode."""

    path: str
    request_msgpack: bool = False
    response_msgpack: bool = False


@dataclass(frozen=True)
class RequestContext:
    """Explicit per-request routing and deterministic sampling context."""

    mode: Literal["train", "eval"] = "eval"
    shard_id: Optional[int] = None
    stage_id: Optional[int] = None
    reset: bool | list[bool] = False
    routing_key: Optional[int] = None
    caller_rank: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)


class SGLangEmbodiedAdapter:
    """Model-specific HTTP requests and weight loading for embodied serving."""

    eval_endpoint = EndpointSpec(
        path="/v1/actions/generations",
        request_msgpack=True,
        response_msgpack=False,
    )
    train_endpoint = EndpointSpec(
        path="/rollout/generate",
        request_msgpack=False,
        response_msgpack=True,
    )
    # Opt in only if the critic depends on the observation alone.
    can_reuse_observation_value = False
    supports_training = False
    supports_router = True

    @classmethod
    def endpoint_spec(cls, mode: Literal["train", "eval"]) -> EndpointSpec:
        """Return the HTTP endpoint specification for ``mode``."""
        if mode == "eval":
            return cls.eval_endpoint
        if mode == "train":
            if not cls.supports_training:
                raise ValueError(f"{cls.__name__} does not support training rollout")
            return cls.train_endpoint
        raise ValueError(f"Unsupported embodied serving mode: {mode!r}")

    @classmethod
    def validate_training(cls, cfg) -> None:
        if not cls.supports_training:
            raise ValueError(f"{cls.__name__} supports evaluation only")

    @classmethod
    def create_weight_target_from_config(
        cls,
        load_weights: "WeightLoader",
        model_path: str,
        *,
        model_config: Mapping[str, Any],
    ) -> "SGLangWeightTarget":
        """Build the serving target for the rollout model.

        Override this hook when the configuration declares weights absent
        from the checkpoint, such as a critic initialized by the actor.
        """
        return cls.create_weight_target(load_weights, model_path)

    @classmethod
    def create_weight_target(
        cls, load_weights: "WeightLoader", model_path: str
    ) -> "SGLangWeightTarget":
        """Build a serving weight target from the checkpoint directory."""
        raise NotImplementedError(
            f"{cls.__name__} must implement create_weight_target() "
            "to load or synchronize serving weights"
        )

    @staticmethod
    def map_weight_name(name: str) -> str | None:
        """Map an actor key to serving state, or return None to exclude it."""
        raise NotImplementedError("Training adapters must implement map_weight_name()")

    def request_groups(self, env_obs: dict[str, Any]) -> Optional[list[list[int]]]:
        """Return optional index groups to split or batch one observation step."""
        del env_obs
        return None

    def prepare_request_context(
        self, env_obs: dict[str, Any], context: RequestContext
    ) -> RequestContext:
        """Extract deterministic per-group state on the event loop before off-thread encoding."""
        del env_obs
        return context

    def encode_request(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "eval",
        context: Optional[RequestContext] = None,
    ) -> tuple[dict[str, Any], Any]:
        """Encode observations into an HTTP payload and local decode state."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement encode_request()"
        )

    def decode_response(
        self,
        response: Any,
        state: Any,
        mode: Literal["train", "eval"] = "eval",
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Decode a server response into ``(actions, info)``."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement decode_response()"
        )


def select_env_rows(env_obs: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    """Select the envs at ``indices`` from an env observation batch.

    Args:
        env_obs: An env observation batch as passed to ``encode_request``.
        indices: Env indices to keep.

    Returns:
        The observation with per-env tensors and lists indexed; other values kept.
    """
    batch_size = infer_obs_batch_size(env_obs)
    selected: dict[str, Any] = {}
    for key, value in env_obs.items():
        if (
            isinstance(value, torch.Tensor)
            and value.dim() > 0
            and value.shape[0] == batch_size
        ):
            index = torch.as_tensor(indices, dtype=torch.long, device=value.device)
            selected[key] = value.index_select(0, index)
        elif (
            isinstance(value, np.ndarray)
            and value.ndim > 0
            and value.shape[0] == batch_size
        ):
            selected[key] = value[indices]
        elif isinstance(value, list) and len(value) == batch_size:
            selected[key] = [value[i] for i in indices]
        else:
            selected[key] = value
    return selected


def gather_env_rows(parts: list[Any], order: list[int]) -> Any:
    """Concatenate per-group outputs and restore env order.

    Args:
        parts: One tensor, or (nested) dict of tensors, per request group.
        order: The env index of each row of the concatenated parts.

    Returns:
        The concatenated output with row ``i`` belonging to env ``i``.
    """
    first = parts[0]
    if isinstance(first, torch.Tensor):
        inverse = torch.argsort(torch.as_tensor(order, device=first.device))
        return torch.cat(parts, dim=0).index_select(0, inverse)
    if isinstance(first, dict):
        return {key: gather_env_rows([p[key] for p in parts], order) for key in first}
    return first


def register_sglang_adapter(
    model_type: str,
    builder: Callable[[], type],
    force: bool = False,
):
    """Register a lazy sglang adapter builder for ``cfg.model_type``.

    ``builder`` is a zero-arg callable returning the adapter class; keep the
    heavy import inside it so it runs only on lookup. Lookup happens via
    :func:`get_sglang_adapter_cls`.
    """
    if not model_type:
        raise ValueError("model_type must be a non-empty string.")
    key = model_type.lower()
    if not force and key in _SGLANG_ADAPTER_REGISTRY:
        raise ValueError(
            f"SGLang adapter `{key}` is already registered. "
            "Set force=True to override it."
        )
    _SGLANG_ADAPTER_REGISTRY[key] = builder


def _register_builtin_sglang_adapters():
    def _build_dreamzero_sglang_adapter():
        from rlinf.models.embodiment.dreamzero.sglang_adapter import (
            DreamZeroSGLangAdapter,
        )

        return DreamZeroSGLangAdapter

    register_sglang_adapter(
        SupportedModel.DREAMZERO.value,
        _build_dreamzero_sglang_adapter,
        force=True,
    )

    def _build_cosmos3_sglang_adapter():
        from rlinf.models.embodiment.cosmos3.sglang_adapter import (
            Cosmos3SGLangAdapter,
        )

        return Cosmos3SGLangAdapter

    register_sglang_adapter(
        SupportedModel.COSMOS3.value,
        _build_cosmos3_sglang_adapter,
        force=True,
    )

    def _build_gr00t_sglang_adapter():
        from rlinf.models.embodiment.gr00t.sglang_adapter import GR00TSGLangAdapter

        return GR00TSGLangAdapter

    register_sglang_adapter(
        SupportedModel.GR00T.value,
        _build_gr00t_sglang_adapter,
        force=True,
    )


_register_builtin_sglang_adapters()


def get_sglang_adapter_cls(model_type: str):
    """Return the sglang adapter class for ``model_type`` (or ``None``)."""
    builder = _SGLANG_ADAPTER_REGISTRY.get(str(model_type).lower())
    return builder() if builder is not None else None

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

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

import numpy as np
import torch

from rlinf.config import SupportedModel
from rlinf.utils.obs_compression import infer_obs_batch_size

_SGLANG_ADAPTER_REGISTRY: dict[str, Callable[[], type]] = {}
_EMBODIED_ADAPTER_REGISTRY: dict[tuple[str, str], Callable[[], type]] = {}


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
    weight_version: Optional[int] = None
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
    supports_training = False
    supports_router = True
    needs_final_forward_inputs = False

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
    def create_weight_target(cls, load_weights, model_path: str):
        """Return a SGLangWeightTarget using the server-local loading callback."""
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

    def build_terminal_forward_inputs(
        self, next_obs: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        """Optionally build terminal bootstrap forward_inputs on CPU without HTTP."""
        del next_obs
        return None


def _select_value_rows(value: Any, indices: list[int], batch_size: int) -> Any:
    if (
        isinstance(value, torch.Tensor)
        and value.dim() > 0
        and value.shape[0] == batch_size
    ):
        return value.index_select(
            0, torch.as_tensor(indices, dtype=torch.long, device=value.device)
        )
    if (
        isinstance(value, np.ndarray)
        and value.ndim > 0
        and value.shape[0] == batch_size
    ):
        return value[indices]
    if isinstance(value, list) and len(value) == batch_size:
        return [value[i] for i in indices]
    if isinstance(value, dict):
        return {k: _select_value_rows(v, indices, batch_size) for k, v in value.items()}
    return value


def select_env_rows(env_obs: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    """Select the envs at ``indices`` from an env observation batch."""
    batch_size = infer_obs_batch_size(env_obs)
    return {k: _select_value_rows(v, indices, batch_size) for k, v in env_obs.items()}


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


EmbodiedServingAdapter = SGLangEmbodiedAdapter


def register_embodied_adapter(
    backend: str,
    model_type: str,
    builder: Callable[[], type],
    force: bool = False,
) -> None:
    """Register a lazy embodied serving adapter builder for ``(backend, model_type)``."""
    if not backend or not model_type:
        raise ValueError("backend and model_type must be non-empty strings.")
    key = (str(backend).lower(), str(model_type).lower())
    registry = (
        _SGLANG_ADAPTER_REGISTRY if key[0] == "sglang" else _EMBODIED_ADAPTER_REGISTRY
    )
    reg_key: str | tuple[str, str] = key[1] if key[0] == "sglang" else key
    if not force and reg_key in registry:
        raise ValueError(
            f"Embodied adapter `{key[0]}/{key[1]}` is already registered. "
            "Set force=True to override it."
        )
    registry[reg_key] = builder


def get_embodied_adapter_cls(backend: str, model_type: str):
    """Return the embodied serving adapter class for ``(backend, model_type)`` or ``None``."""
    if not backend or not model_type:
        return None
    b, m = str(backend).lower(), str(model_type).lower()
    builder = (
        _SGLANG_ADAPTER_REGISTRY.get(m)
        if b == "sglang"
        else _EMBODIED_ADAPTER_REGISTRY.get((b, m))
    )
    return builder() if builder is not None else None


def register_sglang_adapter(
    model_type: str,
    builder: Callable[[], type],
    force: bool = False,
):
    """Register a lazy sglang adapter builder for ``cfg.model_type``."""
    register_embodied_adapter("sglang", model_type, builder, force=force)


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

    def _build_openpi_vllm_omni_adapter():
        from rlinf.models.embodiment.openpi.vllm_omni_adapter import (
            OpenPIVllmOmniAdapter,
        )

        return OpenPIVllmOmniAdapter

    register_embodied_adapter(
        "vllm_omni",
        SupportedModel.OPENPI.value,
        _build_openpi_vllm_omni_adapter,
        force=True,
    )


_register_builtin_sglang_adapters()


def get_sglang_adapter_cls(model_type: str):
    """Return the sglang adapter class for ``model_type`` (or ``None``)."""
    return get_embodied_adapter_cls("sglang", model_type)

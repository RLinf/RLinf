# Copyright 2025 The RLinf Authors.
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

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial, wraps
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from rlinf.algorithms.utils import (
    calculate_scores,
    postprocess_embodied_advantages_outputs,
    postprocess_loss_metric,
    postprocess_reasoning_advantages_outputs,
    preprocess_embodied_advantages_inputs,
    preprocess_loss_inputs,
    preprocess_reasoning_advantages_inputs,
)
from rlinf.utils.utils import (
    masked_mean,
    seq_mean_token_mean,
    seq_mean_token_sum,
    seq_mean_token_sum_norm,
    validate_positive_norm_constant,
)

if TYPE_CHECKING:
    from rlinf.data.schema.actor_batch import TokenRows


@dataclass(frozen=True)
class AdvantageSpec:
    """Declarative metadata for a registered advantage estimator.

    Attributes:
        fn: Registered advantage callable.
        dynamic: Whether the estimator operates on multi-turn ``TokenRows``
            batches instead of dense ``[batch, sequence]`` tensors.
        requires_critic: Whether the estimator runs on the critic-owned path
            and consumes value estimates.
        requires_group_baseline: Whether the estimator draws a within-group
            baseline and therefore requires ``algorithm.group_size > 1``.
        supports_dense: Optional override indicating whether a ``dynamic=True``
            estimator also accepts dense ``[batch, sequence]`` tensors during
            transitional migration. Defaults to ``not dynamic`` when ``None``.
    """

    fn: Callable
    dynamic: bool = False
    requires_critic: bool = False
    requires_group_baseline: bool = False
    supports_dense: Optional[bool] = None

    @property
    def accepts_dense(self) -> bool:
        """Whether this estimator accepts dense 2D reasoning tensors."""
        return (
            (not self.dynamic) if self.supports_dense is None else self.supports_dense
        )


ADV_REGISTRY: dict[str, Callable] = {}


def register_advantage(
    name: str,
    *,
    dynamic: bool = False,
    requires_critic: bool = False,
    requires_group_baseline: bool = False,
    supports_dense: Optional[bool] = None,
) -> Callable[[Callable], Callable]:
    """Decorator to register an advantage & returns function with metadata.

    Args:
        name: Case-insensitive estimator name matched against ``algorithm.adv_type``.
        dynamic: Whether the estimator operates on multi-turn ``TokenRows`` batches.
        requires_critic: Whether the estimator runs on the critic-owned path and consumes values.
        requires_group_baseline: Whether the estimator requires ``algorithm.group_size > 1``.
        supports_dense: Optional override allowing a dynamic estimator to also accept
            dense 2D reasoning tensors.
    """

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        key = name.lower()
        wrapper._advantage_spec = AdvantageSpec(
            fn=wrapper,
            dynamic=dynamic,
            requires_critic=requires_critic,
            requires_group_baseline=requires_group_baseline,
            supports_dense=supports_dense,
        )
        ADV_REGISTRY[key] = wrapper
        return wrapper

    return decorator


def get_advantage_spec(name: str) -> AdvantageSpec:
    """Retrieve the registered AdvantageSpec by name."""
    key = name.lower()
    if key not in ADV_REGISTRY:
        raise ValueError(
            f"Advantage '{name}' not registered. Available: {list(ADV_REGISTRY.keys())}"
        )
    fn = ADV_REGISTRY[key]
    return getattr(fn, "_advantage_spec", AdvantageSpec(fn=fn))


def get_adv_and_returns(name: str) -> Callable:
    """Retrieve registered advantage function by name."""
    return get_advantage_spec(name).fn


@dataclass(frozen=True)
class PolicyLossSpec:
    """Declarative metadata for a registered policy loss.

    Attributes:
        fn: Registered policy loss callable.
        requires_value_head: Whether the loss requires ``actor.model.add_value_head=True``
            on the actor model.
        supports_importance_sampling_fix: Whether the loss consumes
            ``rollout_logprobs`` and ``importance_sampling_clip`` when
            ``algorithm.importance_sampling_fix=True``.
    """

    fn: Callable
    requires_value_head: bool = False
    supports_importance_sampling_fix: bool = False


LOSS_REGISTRY: dict[str, Callable] = {}


def register_policy_loss(
    name: str,
    *,
    requires_value_head: bool = False,
    supports_importance_sampling_fix: bool = False,
) -> Callable[[Callable], Callable]:
    """Decorator to register a policy loss function with metadata.

    Args:
        name: Case-insensitive loss name matched against ``algorithm.loss_type``.
        requires_value_head: Whether the loss requires ``actor.model.add_value_head=True``.
        supports_importance_sampling_fix: Whether the loss handles
            ``importance_sampling_fix`` inputs inside ``policy_loss()``.
    """

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        wrapper._policy_loss_spec = PolicyLossSpec(
            fn=wrapper,
            requires_value_head=requires_value_head,
            supports_importance_sampling_fix=supports_importance_sampling_fix,
        )
        LOSS_REGISTRY[name.lower()] = wrapper
        return wrapper

    return decorator


def get_policy_loss_spec(name: str) -> PolicyLossSpec:
    """Retrieve the registered PolicyLossSpec by name."""
    key = name.lower()
    if key not in LOSS_REGISTRY:
        raise ValueError(
            f"Loss '{name}' not registered. Available: {list(LOSS_REGISTRY.keys())}"
        )
    fn = LOSS_REGISTRY[key]
    spec = getattr(fn, "_policy_loss_spec", None)
    if isinstance(spec, PolicyLossSpec):
        return spec
    return PolicyLossSpec(fn=fn)


def get_policy_loss(name: str) -> Callable:
    """Retrieve registered policy loss function by name."""
    return get_policy_loss_spec(name).fn


@dataclass(frozen=True)
class LossAggSpec:
    """Declarative metadata for a registered loss aggregation function.

    Attributes:
        fn: Aggregator callable ``(values, mask, *args, **kwargs) -> Tensor``, or
            a factory ``(algorithm_cfg=..., default_norm_constant=...) -> Callable``
            when ``factory=True``.
        factory: Whether ``fn`` builds a configured aggregator from
            ``algorithm_cfg`` and ``default_norm_constant``.
    """

    fn: Callable
    factory: bool = False


LOSS_AGG_REGISTRY: dict[str, LossAggSpec] = {}


def register_loss_agg(
    name: str, *, factory: bool = False
) -> Callable[[Callable], Callable]:
    """Decorator to register a loss aggregation function or factory.

    Args:
        name: Case-insensitive aggregation name matched against
            ``algorithm.loss_agg_func``.
        factory: If False (default), ``fn`` is an aggregator callable
            ``(values, mask) -> Tensor``. If True, ``fn`` is called as
            ``fn(algorithm_cfg=..., default_norm_constant=...)`` (either argument
            may be ``None``) and must return an aggregator callable
            ``(values, mask) -> Tensor``.
    """

    def decorator(fn):
        LOSS_AGG_REGISTRY[name.lower()] = LossAggSpec(fn=fn, factory=factory)
        return fn

    return decorator


def get_loss_agg_func(
    name: str,
    *,
    algorithm_cfg: Optional[Mapping[str, Any]] = None,
    default_norm_constant: Optional[float] = None,
) -> Callable[..., torch.Tensor]:
    """Resolve a registered loss aggregation callable by name."""
    if not isinstance(name, str):
        raise ValueError(
            f"Unsupported loss aggregation method: {name!r}. "
            f"Available: {list(LOSS_AGG_REGISTRY.keys())}"
        )
    key = name.lower()
    if key not in LOSS_AGG_REGISTRY:
        raise ValueError(
            f"Unsupported loss aggregation method: {name!r}. "
            f"Available: {list(LOSS_AGG_REGISTRY.keys())}"
        )
    spec = LOSS_AGG_REGISTRY[key]
    if spec.factory:
        return spec.fn(
            algorithm_cfg=algorithm_cfg,
            default_norm_constant=default_norm_constant,
        )
    return spec.fn


register_loss_agg("token-mean")(masked_mean)
register_loss_agg("seq-mean-token-sum")(seq_mean_token_sum)
register_loss_agg("seq-mean-token-mean")(seq_mean_token_mean)


@register_loss_agg("seq-mean-token-sum-norm", factory=True)
def _build_seq_mean_token_sum_norm(
    algorithm_cfg: Optional[Mapping[str, Any]] = None,
    default_norm_constant: Optional[float] = None,
) -> Callable[..., torch.Tensor]:
    norm_constant = (
        algorithm_cfg.get("loss_agg_norm_constant", None)
        if algorithm_cfg is not None
        else None
    )
    if norm_constant is not None:
        norm_constant = validate_positive_norm_constant(
            norm_constant, "algorithm.loss_agg_norm_constant"
        )
    elif default_norm_constant is not None:
        norm_constant = validate_positive_norm_constant(
            default_norm_constant, "default_norm_constant"
        )
    return partial(seq_mean_token_sum_norm, norm_constant=norm_constant)


def policy_loss(**kwargs) -> tuple[torch.Tensor, dict]:
    """
    Unified actor loss entry.
    """
    loss_type = kwargs["loss_type"]
    loss_fn = get_policy_loss(loss_type)

    task_type = kwargs["task_type"]
    if task_type == "embodied":
        kwargs = preprocess_loss_inputs(**kwargs)

    loss, metrics_data = loss_fn(**kwargs)

    if task_type == "embodied":
        metrics_data = postprocess_loss_metric(metrics_data)
    return loss, metrics_data


def calculate_adv_and_returns(
    **kwargs,
) -> tuple[torch.Tensor | TokenRows, Optional[torch.Tensor | TokenRows]]:
    """
    Unified entry for advantage + return computation.
    Accepts variable keyword arguments, preprocesses them, then dispatches
    to specific algorithm via registry. Dynamic multi-turn algorithms return TokenRows;
    other reasoning algorithms return dense [batch, sequence] tensors.
    """
    adv_type = kwargs["adv_type"]
    spec = get_advantage_spec(adv_type)
    fn = spec.fn

    task_type = kwargs["task_type"]
    if task_type == "embodied":
        if adv_type == "opd":
            advantages, returns = fn(**kwargs)
            res = {"advantages": advantages}
            if returns is not None:
                res["returns"] = returns
        else:
            kwargs = preprocess_embodied_advantages_inputs(**kwargs)
            if adv_type not in ("gae", "grpo_video"):
                kwargs = calculate_scores(**kwargs)
            advantages, returns = fn(**kwargs)
            res = postprocess_embodied_advantages_outputs(
                advantages=advantages, returns=returns, **kwargs
            )
    else:
        # reasoning / agentic tasks
        loss_mask = kwargs.get("loss_mask")
        if isinstance(loss_mask, list):
            if not spec.dynamic:
                raise TypeError(
                    f"Non-dynamic advantage estimator {adv_type!r} expects a "
                    f"dense tensor for loss_mask, got list (TokenRows)."
                )
            # Unified and multi-turn actors pass TokenRows and keep absolute token positions.
            res = fn(**kwargs)
        else:
            if not spec.accepts_dense:
                raise TypeError(
                    f"Dynamic advantage estimator {adv_type!r} expects "
                    f"TokenRows (list of tensors) for loss_mask, got "
                    f"{type(loss_mask).__name__}."
                )
            kwargs = preprocess_reasoning_advantages_inputs(**kwargs)
            advantages, returns = fn(**kwargs)
            res = postprocess_reasoning_advantages_outputs(advantages, returns)
    return res


LOSS_SCALE_REGISTRY: dict[str, Callable] = {}


def register_loss_scale(name: str):
    def decorator(fn):
        LOSS_SCALE_REGISTRY[name.lower()] = fn
        return fn

    return decorator


def get_loss_scales(names: list[str]) -> list[Callable]:
    loss_scales = []
    for name in names:
        key = name.lower()
        if key not in LOSS_SCALE_REGISTRY:
            raise ValueError(f"Loss scale process {name} not registered")
        loss_scales.append(LOSS_SCALE_REGISTRY[key])
    return loss_scales


TOOLCALL_PARSER_REGISTRY: dict[str, Callable] = {}


def register_toolcall_parser(name: str):
    def decorator(cls):
        TOOLCALL_PARSER_REGISTRY[name.lower()] = cls
        return cls

    return decorator


def get_toolcall_parser(name: str) -> Callable:
    if not TOOLCALL_PARSER_REGISTRY:
        from rlinf.agents.tool_call import parsers  # noqa: F401

    key = name.lower()
    if key not in TOOLCALL_PARSER_REGISTRY:
        raise ValueError(f"Toolcall parser {name} not registered")
    cls = TOOLCALL_PARSER_REGISTRY[key]
    return cls()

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

"""Reward shaping and terminal outcome scoring for RPent R1 episodes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

_ROBOPAINT_PASS_THRESHOLD = 0.5

_NORMAL_BUDGET_REASONS = frozenset(
    {
        "success",
        "terminated",
        "environment_step_limit",
        "request_limit",
        "episode_timeout",
        "planner_completed",
    }
)
_PROTOCOL_ERROR_KINDS = frozenset(
    {
        "tool_syntax_malformed",
        "plain_text_early_exit",
        "tool_name",
        "tool_parallel_violation",
        "tool_unseen_view",
        "tool_unknown_mask_id",
        "tool_arguments",
    }
)


def compute_rpent_episode_reward(
    *,
    native_success: bool,
    response_truncated: bool,
    turn_response_lengths: Sequence[int],
    environment: str,
    progress_score: float | None = None,
    process_reward_envs: set[str] | frozenset[str] = frozenset(),
    process_reward_cap: float = 0.5,
    length_penalty_soft_tokens: int = 3072,
    length_penalty_max_tokens: int = 8192,
    length_penalty_coef: float = 0.0,
    truncation_penalty: float | None = None,
    protocol_failed: bool = False,
    protocol_penalty: float | None = None,
    abnormal_termination: bool = False,
) -> dict[str, float]:
    """Compute shaped RL reward ``R_i`` and unpenalized ``R_task_i`` in ``[0, 1]``.

    Preserves exact R1 reward shaping semantics:
    - ``s_i in [0, 1]`` applies only for ``environment in process_reward_envs``
      on normal budget completion (zeroed on truncation, protocol failure, or
      abnormal termination).
    - ``Phi_i = max_t clip((L_{i,t} - L_soft) / (L_max - L_soft), 0, 1)``.
    - ``R_task_i = 1.0`` if ``native_success`` else ``alpha * s_i``.
    - ``R_i = protocol_penalty`` if ``not native_success and protocol_failed``
      (when configured), else ``truncation_penalty`` if ``response_truncated``
      (when configured), else ``1.0 - beta * Phi_i`` if ``native_success``,
      else ``max(0.0, alpha * s_i - beta * Phi_i)``.
    """
    max_turn_tokens = max((int(n) for n in turn_response_lengths), default=0)
    span = int(length_penalty_max_tokens) - int(length_penalty_soft_tokens)
    if float(length_penalty_coef) > 0.0 and span > 0 and turn_response_lengths:
        phi = max(
            min(
                max((float(n) - float(length_penalty_soft_tokens)) / float(span), 0.0),
                1.0,
            )
            for n in turn_response_lengths
        )
    else:
        phi = 0.0

    s_i = 0.0
    if (
        not (
            (response_truncated or protocol_failed or abnormal_termination)
            and not native_success
        )
        and environment in process_reward_envs
        and progress_score is not None
        and math.isfinite(float(progress_score))
    ):
        s_i = min(max(float(progress_score), 0.0), 1.0)

    alpha = float(process_reward_cap)
    beta = float(length_penalty_coef)
    task_reward = 1.0 if native_success else alpha * s_i

    if not native_success and protocol_failed and protocol_penalty is not None:
        reward = float(protocol_penalty)
    elif response_truncated and truncation_penalty is not None:
        reward = float(truncation_penalty)
    elif native_success:
        reward = 1.0 - beta * phi
    else:
        reward = max(0.0, alpha * s_i - beta * phi)

    return {
        "reward": float(reward),
        "task_reward": float(task_reward),
        "progress_score": float(s_i),
        "length_penalty_phi": float(phi),
        "max_turn_tokens": float(max_turn_tokens),
    }


def score_rpent_episode(
    *,
    environment: str,
    reason: str,
    native_success: bool,
    outcome: Mapping[str, Any] | None,
    progress_score: float | None,
    turn_response_lengths: Sequence[int],
    process_reward_envs: set[str] | frozenset[str] = frozenset(),
    process_reward_cap: float = 0.5,
    length_penalty_soft_tokens: int = 3072,
    length_penalty_max_tokens: int = 8192,
    length_penalty_coef: float = 0.0,
    truncation_penalty: float | None = None,
    protocol_penalty: float | None = None,
) -> dict[str, Any]:
    """Score one finished R1 episode, including continuous-reward RoboPaint tasks."""
    response_truncated = (not native_success) and (reason == "response_truncated")
    protocol_failed = (not native_success) and (reason in _PROTOCOL_ERROR_KINDS)
    abnormal_termination = (not native_success) and (
        reason not in _NORMAL_BUDGET_REASONS
    )

    effective_success = bool(native_success)
    paint_reward: float | None = None
    if environment == "robopaint" and outcome and "reward" in outcome:
        raw = outcome["reward"]
        if (
            not isinstance(raw, bool)
            and isinstance(raw, (int, float))
            and math.isfinite(raw)
            and 0.0 <= float(raw) <= 1.0
        ):
            paint_reward = float(raw)
            effective_success = paint_reward >= _ROBOPAINT_PASS_THRESHOLD

    info = compute_rpent_episode_reward(
        native_success=effective_success,
        response_truncated=response_truncated,
        turn_response_lengths=turn_response_lengths,
        environment=environment,
        progress_score=progress_score,
        process_reward_envs=process_reward_envs,
        process_reward_cap=process_reward_cap,
        length_penalty_soft_tokens=length_penalty_soft_tokens,
        length_penalty_max_tokens=length_penalty_max_tokens,
        length_penalty_coef=length_penalty_coef,
        truncation_penalty=truncation_penalty,
        protocol_failed=protocol_failed,
        protocol_penalty=protocol_penalty,
        abnormal_termination=abnormal_termination,
    )

    if environment == "robopaint":
        if protocol_failed:
            info["task_reward"] = 0.0
            info["reward"] = (
                float(protocol_penalty) if protocol_penalty is not None else 0.0
            )
            effective_success = False
        elif response_truncated:
            info["task_reward"] = 0.0
            info["reward"] = (
                float(truncation_penalty) if truncation_penalty is not None else 0.0
            )
            effective_success = False
        elif paint_reward is not None:
            info["task_reward"] = paint_reward
            info["reward"] = max(
                0.0,
                paint_reward - float(length_penalty_coef) * info["length_penalty_phi"],
            )
        sampling_score = (
            1.0 if info["task_reward"] >= _ROBOPAINT_PASS_THRESHOLD else 0.0
        )
    else:
        sampling_score = info["task_reward"]

    return {
        **info,
        "success": effective_success,
        "response_truncated": response_truncated,
        "protocol_failed": protocol_failed,
        "abnormal_termination": abnormal_termination,
        "sampling_score": float(sampling_score),
    }

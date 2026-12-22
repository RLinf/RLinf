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

"""In-process RPent multi-turn agent loop for sync oversampling and async GRPO."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import random
import time
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from omegaconf import DictConfig, OmegaConf
from robots.rl.protocol.sim_client import SimPoolClient, SimPoolClientError
from robots.rl.protocol.validation import classify_empty_tool_calls
from robots.rl.protocol.wire import (
    BINARY_EXECUTE_MEDIA_TYPE as _BINARY_EXECUTE_MEDIA_TYPE,  # noqa: F401
)
from robots.rl.protocol.wire import (
    unpack_execute_response as _unpack_execute_response,  # noqa: F401
)

from rlinf.agents.rpent.cohort import SyncCohortCoordinator
from rlinf.agents.rpent.history import (
    AppendOnlyHistory,
    CompactionConfig,
    EpisodeConversation,
    fold_prefix_turn,
)
from rlinf.agents.rpent.simulators import episode_task, mixed_simulators
from rlinf.agents.tokenization import get_agentic_tokenizer
from rlinf.config import (
    release_image_replay_enabled,
    rollout_aligns_multimodal_inputs,
)
from rlinf.data.schema.reasoning_requests import RolloutRequest
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    apply_group_invalid_tool_mask,
)
from rlinf.scheduler import Channel
from rlinf.utils.http_client import HTTPStatusError
from rlinf.utils.image_replay import cleanup_replay_dirs
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.precision import torch_dtype_from_precision
from rlinf.workers.agent.agent_loop import (
    AgentLoopOutput,
    GroupDiscarded,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
)

_THINK_END = "</think>"
# Emit a zero numerator on unaffected groups so each mean covers all episodes.
_RETRY_KINDS = (
    "env_setup",
    "model_transport",
    "tool_transport",
    "tool_infrastructure",
    "episode_timeout",
    "unity_start",
    "unity_action",
    "unity_close",
    "unity_runtime",
    "scorer_http",
    "scorer_overloaded",
    "scorer_timeout",
    "scorer_transport",
)
_MIN_RETRIED_EPISODES = 3
_PAINT_END_REASONS = frozenset({"submit_painting", "environment_step_limit"})
_PAINT_SUCCESS_THRESHOLD = 0.5
_PROTOCOL_ERROR_KINDS: tuple[str, ...] = (
    "tool_syntax_malformed",
    "plain_text_early_exit",
    "tool_name",
    "tool_parallel_violation",
    "tool_unseen_view",
    "tool_unknown_mask_id",
    "tool_arguments",
)
_NORMAL_BUDGET_REASONS = frozenset(
    {"environment_step_limit", "request_limit", "episode_timeout", "planner_completed"}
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

    - ``s_i in [0, 1]`` is enabled only for ``environment in process_reward_envs``
      on normal budget exhaustion; abnormal termination, truncation, or protocol
      violations force ``s_i = 0.0`` and ``R_task_i = 0.0``.
    - ``Phi_i = max_t clip((L_{i,t} - L_soft) / (L_max - L_soft), 0, 1)``.
    - ``R_task_i = 1.0`` if ``native_success`` else ``alpha * s_i``.
    - ``R_i = protocol_penalty`` if ``protocol_failed`` and ``protocol_penalty is not None``,
      else ``truncation_penalty`` if ``response_truncated`` (when configured),
      else ``1.0 - beta * Phi_i`` if ``native_success``,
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


class RPentEpisodeError(RuntimeError):
    """An episode failure with explicit retry eligibility."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = "episode_error",
        retryable: bool = True,
    ) -> None:
        self._raw_message = message
        super().__init__(f"rpent_{kind}: {message}")
        self.kind = kind
        self.retryable = retryable

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _unpickle_rpent_episode_error,
            (self._raw_message, self.kind, self.retryable),
        )


def _unpickle_rpent_episode_error(
    message: str, kind: str, retryable: bool
) -> RPentEpisodeError:
    return RPentEpisodeError(message, kind=kind, retryable=retryable)


class RPentAgentLoopWorker(MultiAgentLoopWorker):
    """Run RPent embodied episodes directly in-process over SimPoolServer HTTP."""

    def __init__(self, cfg: DictConfig, placement: ModelParallelComponentPlacement):
        super().__init__(cfg, placement)
        self.return_logprobs = (
            cfg.runner.task_type != "reasoning_eval" and cfg.rollout.return_logprobs
        )
        template_kwargs = cfg.agentloop.get("chat_template_kwargs")
        self._thinking_enabled = bool(
            (template_kwargs or {}).get("enable_thinking", True)
        )
        if self.tokenizer.eos_token_id is None:
            raise ValueError("RPent chat tokenizer must define an EOS token")
        self.agentic_tokenizer = get_agentic_tokenizer(
            self.tokenizer,
            cfg.agentloop.agentic_tokenizer,
            OmegaConf.to_container(template_kwargs, resolve=True)
            if template_kwargs
            else None,
        )
        self._compaction = CompactionConfig.from_cfg(
            OmegaConf.to_container(
                cfg.agentloop.get("history_compaction"), resolve=True
            )
            if cfg.agentloop.get("history_compaction") is not None
            else None
        )
        self._simulators = mixed_simulators(cfg)
        self._default_endpoint = (
            str(cfg.tools.rpent.remote_toolkit_endpoint).rstrip("/")
            if cfg.tools.rpent.get("remote_toolkit_endpoint")
            else None
        )
        ep_limit = cfg.tools.rpent.get("episodes_per_worker", None)
        self._episode_sem: asyncio.Semaphore | None = (
            asyncio.Semaphore(int(ep_limit))
            if ep_limit is not None and int(ep_limit) > 0
            else None
        )
        self._http: httpx.AsyncClient | None = None
        self._latest_rollout_version: int = 0
        self._cohort_coord = SyncCohortCoordinator(self)
        self._mm_processor: Any | None = None
        self._mm_pixel_dtype = torch_dtype_from_precision(cfg.rollout.model.precision)
        self._image_cache: dict[str, Any] = {}

        self.extra_keys_turn = [
            "turn_id",
            "turn_ids",
            "tool_names",
            "generate_calls",
            "rollout_weight_versions",
            "invalid_tool_call",
            "invalid_response_mask",
            "invalid_tool_turns",
        ]
        self._mask_truncated_turn = bool(
            cfg.agentloop.get("mask_truncated_turn", False)
        )
        raw_pr_envs = cfg.agentloop.get("process_reward_envs", None)
        if raw_pr_envs is not None:
            raw_pr_envs = OmegaConf.to_container(raw_pr_envs, resolve=True)
        self._process_reward_envs: frozenset[str] = frozenset(
            str(e) for e in (raw_pr_envs or ())
        )
        self._process_reward_cap = float(cfg.agentloop.get("process_reward_cap", 0.5))
        self._length_penalty_soft_tokens = int(
            cfg.agentloop.get("length_penalty_soft_tokens", 3072)
        )
        self._length_penalty_max_tokens = int(
            cfg.agentloop.get(
                "length_penalty_max_tokens",
                cfg.algorithm.sampling_params.get("max_new_tokens", 8192),
            )
        )
        self._length_penalty_coef = float(cfg.agentloop.get("length_penalty_coef", 0.0))
        raw_trunc_pen = cfg.agentloop.get("truncation_penalty", None)
        self._truncation_penalty: float | None = (
            None if raw_trunc_pen is None else float(raw_trunc_pen)
        )
        self._max_output_retries = int(cfg.agentloop.get("max_output_retries", 1))
        raw_proto_pen = cfg.agentloop.get("protocol_penalty", None)
        self._protocol_penalty: float | None = (
            None if raw_proto_pen is None else float(raw_proto_pen)
        )
        self._max_parallel_read_calls = int(
            cfg.tools.rpent.get("max_parallel_read_calls", 1)
        )
        raw_max_turns_per_env = cfg.agentloop.get("max_turns_per_env", None)
        if raw_max_turns_per_env is not None:
            raw_max_turns_per_env = OmegaConf.to_container(
                raw_max_turns_per_env, resolve=True
            )
        self._max_turns_per_env: dict[str, int] = {
            str(k): int(v) for k, v in (raw_max_turns_per_env or {}).items()
        }
        raw_ep_timeout_per_env = cfg.agentloop.get("episode_timeout_s_per_env", None)
        if raw_ep_timeout_per_env is not None:
            raw_ep_timeout_per_env = OmegaConf.to_container(
                raw_ep_timeout_per_env, resolve=True
            )
        self._episode_timeout_s_per_env: dict[str, float] = {
            str(k): float(v) for k, v in (raw_ep_timeout_per_env or {}).items()
        }
        raw_tool_timeout_per_env = cfg.tools.rpent.get("tool_timeout_s_per_env", None)
        if raw_tool_timeout_per_env is not None:
            raw_tool_timeout_per_env = OmegaConf.to_container(
                raw_tool_timeout_per_env, resolve=True
            )
        self._tool_timeout_s_per_env: dict[str, float] = {
            str(k): float(v) for k, v in (raw_tool_timeout_per_env or {}).items()
        }
        self._interrupt_turn_on_timeout = bool(
            cfg.agentloop.get("interrupt_turn_on_timeout", True)
        )
        self.extra_keys_traj = [
            "success",
            "reward",
            "truncated",
            "task",
            "environment",
            "init_state_id",
            "terminal",
            "termination_reason",
            "canvas_sha256",
            "episode_id",
            "elapsed_s",
            "queue_s",
            "open_s",
            "tool_s",
            "gen_s",
            "turns",
            "task_reward",
            "progress_score",
            "response_truncated",
            "length_penalty_phi",
            "max_turn_tokens",
            "invalid_tool_turns",
            "invalid_tool_turns_masked_pos",
            "invalid_tool_turns_kept_neg",
            "protocol_error_kinds",
            "protocol_error_tools",
            "parallel_read_turns",
            "parallel_read_calls_total",
            "infra_retries",
            "infra_retry_errors",
        ]

    def _coordinator(self) -> SyncCohortCoordinator:
        coord = getattr(self, "_cohort_coord", None)
        if coord is None:
            coord = SyncCohortCoordinator(self)
            self._cohort_coord = coord
        return coord

    @property
    def _cohort(self) -> dict[str, Any] | None:
        return self._coordinator().state

    @_cohort.setter
    def _cohort(self, value: dict[str, Any] | None) -> None:
        self._coordinator().state = value

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=30.0, read=None, write=60.0, pool=60.0),
                limits=httpx.Limits(
                    max_connections=512,
                    max_keepalive_connections=128,
                    keepalive_expiry=30.0,
                ),
                trust_env=False,
            )
        return self._http

    def _max_turns_for(self, env_name: str | None) -> int:
        per_env = getattr(self, "_max_turns_per_env", None) or {}
        if env_name and env_name in per_env:
            return per_env[env_name]
        return int(self.cfg.agentloop.max_turns)

    def _episode_timeout_for(self, env_name: str | None) -> float:
        per_env = getattr(self, "_episode_timeout_s_per_env", None) or {}
        if env_name and env_name in per_env:
            return per_env[env_name]
        return float(self.cfg.agentloop.get("episode_timeout_s", 7200))

    def _tool_timeout_for(self, env_name: str | None) -> float:
        per_env = getattr(self, "_tool_timeout_s_per_env", None) or {}
        if env_name and env_name in per_env:
            return per_env[env_name]
        return float(
            self.cfg.tools.rpent.get(
                "tool_timeout_s", self._episode_timeout_for(env_name)
            )
        )

    def _endpoint_for(self, task: dict[str, Any]) -> str:
        env = task.get("environment")
        if env in self._simulators:
            return self._simulators[env].endpoint
        if self._default_endpoint:
            return self._default_endpoint
        raise ValueError(
            f"No SimPoolServer endpoint configured for environment {env!r}"
        )

    def _output_budget(self, prompt_len: int) -> int:
        seq_limit = int(self.cfg.runner.seq_length)
        max_new = int(self.cfg.algorithm.sampling_params.max_new_tokens)
        return min(max_new, seq_limit - prompt_len)

    def _current_sim2real_group_seed(self) -> int | str | None:
        """Return active GRPO ``group_id`` from ``_session_binding`` when available."""
        binding_var = getattr(self, "_session_binding", None)
        binding = binding_var.get() if binding_var is not None else None
        if binding is None:
            return None
        return getattr(binding, "group_id", None)

    @staticmethod
    def _filter_supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Keep only keyword arguments accepted by ``fn`` (preserves legacy mocks/stubs)."""
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return kwargs
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        return {k: v for k, v in kwargs.items() if k in params}

    async def _open_session(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        task: dict[str, Any],
        *,
        open_timeout_s: float | None = None,
        sim2real_group_seed: int | str | None = None,
    ) -> tuple[dict[str, Any], list[bytes]]:
        """Open a simulator session, falling back across ``fallback_seeds`` if needed."""
        rpent = self.cfg.tools.rpent
        spec = self._simulators.get(task.get("environment"))
        image_size = rpent.get("image_size")
        max_episode_steps = int(rpent.get("max_episode_steps", 10000))
        max_actions = rpent.get("max_actions_per_call", 4)
        max_parallel_read = getattr(
            self,
            "_max_parallel_read_calls",
            rpent.get("max_parallel_read_calls", 1),
        )
        if spec is not None:
            if spec.image_size is not None:
                image_size = spec.image_size
            if spec.max_episode_steps is not None:
                max_episode_steps = spec.max_episode_steps
            if spec.max_actions_per_call is not None:
                max_actions = spec.max_actions_per_call
        task_payload = task
        runner_cfg = getattr(self, "cfg", {}).get("runner") or {}
        if (
            task.get("environment") == "robouniverse"
            and "require_rgbd_cartesian" not in task
            and runner_cfg.get("task_type") != "reasoning_eval"
        ):
            task_payload = {
                **task,
                "require_rgbd_cartesian": bool(
                    rpent.get("require_rgbd_cartesian", True)
                ),
            }
        group_seed = (
            self._current_sim2real_group_seed()
            if sim2real_group_seed is None
            else sim2real_group_seed
        )
        sim_client = SimPoolClient(client)
        open_kwargs: dict[str, Any] = {
            "cohort_id": getattr(self, "_generation_cohort_id", None),
            "max_episode_steps": max_episode_steps,
            "image_size": None if image_size is None else int(image_size),
            "max_actions_per_call": (None if max_actions is None else int(max_actions)),
            "max_parallel_read_calls": (
                None if max_parallel_read is None else int(max_parallel_read)
            ),
            "reasoning": self._thinking_enabled,
            "include_jaw_mm": bool(rpent.get("include_jaw_mm", False)),
            "record_artifacts": bool(rpent.get("record_artifacts", False)),
            "output_dir": (
                str(rpent.get("output_dir"))
                if rpent.get("record_artifacts", False) and rpent.get("output_dir")
                else None
            ),
            "max_infra_retries": 0,
            "open_timeout_s": open_timeout_s,
        }
        if group_seed is not None:
            open_kwargs["sim2real_group_seed"] = group_seed
        open_kwargs = self._filter_supported_kwargs(
            sim_client.open_session, open_kwargs
        )
        try:
            return await sim_client.open_session(
                endpoint,
                task_payload,
                **open_kwargs,
            )
        except SimPoolClientError as exc:
            raise RPentEpisodeError(
                str(exc), kind=exc.kind, retryable=exc.retryable
            ) from exc

    async def _close_session(
        self, client: httpx.AsyncClient, endpoint: str, session_id: str
    ) -> None:
        try:
            await asyncio.wait_for(
                SimPoolClient(client).close_session(endpoint, session_id), timeout=120.0
            )
        except (asyncio.TimeoutError, httpx.HTTPError, OSError) as exc:
            self.log_warning(f"Failed closing session {session_id}: {exc!r}")

    @asynccontextmanager
    async def _episode_slot(self, timeout_s: float) -> AsyncIterator[None]:
        sem = self._episode_sem
        if sem is None:
            yield
            return
        try:
            await asyncio.wait_for(sem.acquire(), timeout_s)
        except asyncio.TimeoutError as exc:
            raise RPentEpisodeError(
                f"No local episode slot became available within {timeout_s:g}s",
                kind="env_setup",
            ) from exc
        try:
            yield
        finally:
            sem.release()

    def _maybe_dump_sample_images(
        self,
        *,
        environment: str,
        phase: str,
        images: Sequence[bytes] | None,
        cameras: Sequence[str] | None = None,
    ) -> None:
        tools_cfg = getattr(getattr(self, "cfg", None), "tools", None)
        rpent_cfg = getattr(tools_cfg, "rpent", None)
        dump_root = (
            rpent_cfg.get("sample_image_dump_dir")
            if hasattr(rpent_cfg, "get")
            else getattr(rpent_cfg, "sample_image_dump_dir", None)
        )
        if not dump_root:
            return
        try:
            out_dir = Path(str(dump_root))
            out_dir.mkdir(parents=True, exist_ok=True)
            if phase == "init" and environment == "robolab" and cameras:
                with (out_dir / f"robolab_shoulders_{os.getpid()}.jsonl").open(
                    "a"
                ) as fh:
                    fh.write(json.dumps({"camera": str(cameras[0])}) + "\n")
            if not images:
                return
            for idx, raw_png in enumerate(images):
                cam = (
                    str(cameras[idx]) if cameras and idx < len(cameras) else f"cam{idx}"
                )
                safe_cam = "".join(c if c.isalnum() or c in "_-" else "_" for c in cam)
                for slot in range(2):
                    target = (
                        out_dir / f"{environment}_{phase}_{safe_cam}_sample{slot}.png"
                    )
                    if target.exists():
                        continue
                    try:
                        fd = os.open(
                            str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
                        )
                    except FileExistsError:
                        continue
                    try:
                        os.write(fd, raw_png)
                    finally:
                        os.close(fd)
                    break
        except Exception:
            pass

    @staticmethod
    def _opening_environment(opened: dict[str, Any], task: dict[str, Any]) -> str:
        environment = opened.get("environment")
        requested = task.get("environment")
        if (
            not isinstance(environment, str)
            or not environment
            or (requested is not None and environment != requested)
        ):
            raise RPentEpisodeError(
                f"Expected opening environment {requested!r}, found {environment!r}",
                kind="env_setup",
                retryable=False,
            )
        if opened.get("done") is not False or "reward" in opened:
            raise RPentEpisodeError(
                f"Expected a nonterminal opening without reward for {environment}",
                kind="env_setup",
                retryable=False,
            )
        return environment

    @staticmethod
    def _execution_done(executed: dict[str, Any], *, environment: str) -> bool:
        if error := executed.get("infrastructure_error"):
            if isinstance(error, dict) and isinstance(error.get("retryable"), bool):
                raise RPentEpisodeError(
                    str(error.get("message", error)),
                    kind=str(error.get("kind", "tool_transport")),
                    retryable=error["retryable"],
                )
            raise RPentEpisodeError(
                str(error), kind="tool_transport", retryable=environment != "robopaint"
            )
        done = executed.get("done")
        if not isinstance(done, bool) or (not done and "reward" in executed):
            raise RPentEpisodeError(
                f"Invalid done/reward combination for {environment}: done={done!r}, reward={executed.get('reward')!r}",
                kind="tool_protocol",
                retryable=False,
            )
        return done

    @staticmethod
    def _terminal_outcome(
        executed: dict[str, Any], *, environment: str
    ) -> tuple[float, bool, bool, str]:
        if environment != "robopaint":
            success = bool(executed["success"])
            truncated = bool(executed["truncated"])
            reason = (
                "success"
                if success
                else "environment_step_limit"
                if truncated
                else "terminated"
            )
            return float(success), success, truncated, reason

        reward = executed.get("reward")
        if (
            isinstance(reward, bool)
            or not isinstance(reward, (int, float))
            or not 0.0 <= reward <= 1.0
            or not math.isfinite(reward)
        ):
            raise RPentEpisodeError(
                f"Expected a finite terminal RoboPaint reward in [0, 1], found {reward!r}",
                kind="tool_protocol",
                retryable=False,
            )
        reason = executed.get("termination_reason")
        if not isinstance(reason, str) or reason not in _PAINT_END_REASONS:
            raise RPentEpisodeError(
                f"Expected a native RoboPaint termination reason, found {reason!r}",
                kind="tool_protocol",
                retryable=False,
            )
        return (
            float(reward),
            reward >= _PAINT_SUCCESS_THRESHOLD,
            reason == "environment_step_limit",
            reason,
        )

    async def _parse_response_with_diag(
        self, response_ids: list[int], tools: list[dict] | None, turn_idx: int
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any], str | None]:
        """Decode sampled tokens into text, parsed tool calls, wire dict, and parser diag."""
        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=False)
        answer = response_text.removesuffix(self.tokenizer.eos_token or "")
        reasoning, found, after = answer.partition(_THINK_END)
        thinking_enabled = bool(getattr(self, "_thinking_enabled", True))
        if not thinking_enabled:
            found = ""
        missing_think = bool(thinking_enabled and not found)
        if found:
            answer = after
        else:
            reasoning = ""
        parse_diag: str | None = None
        if missing_think:
            content = answer
            requests = []
            parse_diag = "missing_think_end"
        elif callable(getattr(self.toolcall_parser, "parse_with_diagnostics", None)):
            (
                content,
                requests,
                parse_diag,
            ) = await self.toolcall_parser.parse_with_diagnostics(answer, tools=tools)
        else:
            content, requests = await self.toolcall_parser(answer, tools=tools)
        calls = [
            {
                "id": f"call_{turn_idx}_{idx}",
                "name": item.name,
                "arguments": item.arguments,
            }
            for idx, item in enumerate(requests)
        ]
        tool_calls_wire = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            for call in calls
        ]
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content.strip() or None,
        }
        if found:
            message["reasoning_content"] = reasoning.strip()
        if tool_calls_wire:
            message["tool_calls"] = tool_calls_wire
        return response_text, calls, message, parse_diag

    async def _parse_response(
        self, response_ids: list[int], tools: list[dict] | None, turn_idx: int
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        """Decode sampled tokens into text, parsed tool calls, and assistant wire dict."""
        response_text, calls, message, _ = await self._parse_response_with_diag(
            response_ids, tools, turn_idx
        )
        return response_text, calls, message

    async def _sample_turn(
        self,
        *,
        episode_id: str,
        turn_idx: int,
        conv: EpisodeConversation,
        history: AppendOnlyHistory,
        weight_version: int | None,
        store_dir: str | None = None,
    ) -> tuple[
        AgentLoopOutput | None,
        list[dict[str, Any]],
        dict[str, Any],
        str,
        int | None,
    ]:
        """Render prompt tokens, run SGLang generation with image capture, and parse."""
        max_new = int(self.cfg.algorithm.sampling_params.max_new_tokens)
        seq_limit = int(self.cfg.runner.seq_length)
        use_session_align = (
            self.session_server_client is not None
            and rollout_aligns_multimodal_inputs(self.cfg)
        )
        release_capture = (not use_session_align) and release_image_replay_enabled(
            self.cfg.rollout
        )
        if store_dir is None and not use_session_align:
            store_dir = (
                str(
                    Path(self.cfg.tools.rpent.output_dir)
                    / episode_id
                    / "training_images"
                )
                if self.cfg.tools.rpent.get("store_images_on_disk", False)
                and self.cfg.tools.rpent.get("output_dir")
                else None
            )

        for overflow_attempt in range(2):
            messages = conv.wire_messages()
            conv_images = conv.images()
            with history.request() as commit_history:
                if use_session_align:
                    mm_processor = self._get_mm_processor()
                    rendered = await asyncio.to_thread(
                        history.render_turn,
                        messages,
                        conv.tools,
                        conv_images,
                        processor=mm_processor,
                        pixel_dtype=self._mm_pixel_dtype,
                        image_cache=self._image_cache,
                    )
                else:
                    rendered = await asyncio.to_thread(
                        history.render_turn, messages, conv.tools, conv_images
                    )
                prompt_ids, images = rendered.input_ids, rendered.images
                budget = self._output_budget(len(prompt_ids))
                if budget < max_new:
                    if overflow_attempt == 0 and conv.maybe_compact(
                        current_tokens=seq_limit, force=True
                    ):
                        continue
                    return None, [], {}, "context_length_exceeded", weight_version

                sampling_params = {
                    "max_new_tokens": budget,
                    "stop_token_ids": [self.tokenizer.eos_token_id],
                }
                capture_images = None
                if release_capture and images:
                    capture_images = {
                        "image_spans": rendered.image_spans,
                        "history": history.image_history,
                        "token_budget": (
                            seq_limit,
                            int(self.cfg.algorithm.sampling_params.max_new_tokens),
                        ),
                        "store_dir": store_dir,
                    }
                try:
                    generated = await self.generate(
                        prompt_ids,
                        sampling_params=sampling_params,
                        image_data=images or None,
                        capture_images=capture_images,
                        image_spans=rendered.image_spans
                        if (use_session_align and images)
                        else None,
                    )
                except (RuntimeError, HTTPStatusError) as exc:
                    msg = str(exc)
                    if "synchronous_oversample_drop" in msg:
                        raise asyncio.CancelledError(msg) from exc
                    if (
                        (
                            "context_length_exceeded" in msg
                            or "minimum_output_tokens" in msg
                        )
                        and overflow_attempt == 0
                        and conv.maybe_compact(current_tokens=seq_limit, force=True)
                    ):
                        continue
                    if (
                        "context_length_exceeded" in msg
                        or "minimum_output_tokens" in msg
                    ):
                        return None, [], {}, "context_length_exceeded", weight_version
                    raise RPentEpisodeError(
                        f"Rollout generate failed: {msg}", kind="model_transport"
                    ) from exc

                multimodal = None
                if release_capture and images:
                    multimodal = generated["multimodal_input"]
                    prompt_ids = history.accept_capture(multimodal)
                    history.image_history = generated["image_history"]
                else:
                    generated["prompt_token_ids"] = prompt_ids

                token_versions = generated.get("weight_versions")
                if self.cfg.runner.get("synchronous", True):
                    ver = generated.get("version_start")
                    if ver is None or ver != generated.get("version_end"):
                        raise RuntimeError(
                            "Synchronous RPent requires constant weight version across a turn"
                        )
                    if weight_version is not None and weight_version != ver:
                        raise RuntimeError(
                            f"Policy weight version drifted mid-episode: {weight_version} -> {ver}"
                        )
                    weight_version = ver
                    weight_versions = [ver] * len(generated["output_ids"])
                    turn_version_start = ver
                    turn_version_end = ver
                else:
                    weight_versions = (
                        token_versions
                        if isinstance(token_versions, list)
                        and len(token_versions) == len(generated["output_ids"])
                        else None
                    )
                    if weight_versions:
                        turn_version_start = min(weight_versions)
                        turn_version_end = max(weight_versions)
                    else:
                        turn_version_start = generated.get(
                            "version_start", generated.get("weight_version")
                        )
                        turn_version_end = generated.get(
                            "version_end", generated.get("weight_version")
                        )

                response_ids = generated["output_ids"]
                (
                    response_text,
                    calls,
                    message,
                    parse_diag,
                ) = await self._parse_response_with_diag(
                    response_ids, conv.tools, turn_idx
                )
                history.record(messages, conv.tools, prompt_ids, response_ids, message)
                commit_history()

                raw_finish = generated.get("finish_reason", "stop")
                finish = (
                    str(raw_finish.get("type", "stop"))
                    if isinstance(raw_finish, dict)
                    else str(raw_finish)
                )
                turn_output = AgentLoopOutput(
                    prompt_ids=prompt_ids,
                    response_ids=response_ids,
                    response_text=response_text,
                    response_logprobs=generated.get("logprobs"),
                    response_weight_versions=weight_versions,
                    response_images=multimodal,
                    version_start=turn_version_start,
                    version_end=turn_version_end,
                    is_end=(finish == "stop"),
                    extra_fields={
                        "turn_id": turn_idx,
                        "tool_names": [call["name"] for call in calls],
                        "chain_id": history.chain_id,
                        "generate_calls": 1,
                        "gate_wait_s": max(
                            0.0, float(generated.get("gate_wait_s", 0.0) or 0.0)
                        ),
                        "invalid_tool_call": False,
                        "invalid_response_mask": [0] * len(response_ids),
                        "invalid_tool_turns": 0,
                        **(
                            {"parse_diag": parse_diag} if parse_diag is not None else {}
                        ),
                        **(
                            {"rollout_weight_versions": list(weight_versions)}
                            if weight_versions is not None
                            else {}
                        ),
                    },
                )
                return turn_output, calls, message, finish, weight_version

        return None, [], {}, "context_length_exceeded", weight_version

    async def _run_episode(self, task: dict[str, Any]) -> MultiAgentLoopOutput:
        episode_id = uuid4().hex
        started = time.monotonic()
        endpoint = self._endpoint_for(task)
        client = self._client()
        sim_client = SimPoolClient(client)
        task_env = task.get("environment")
        episode_timeout_s = self._episode_timeout_for(task_env)
        rpent_cfg = self.cfg.tools.rpent
        tool_timeout_s = self._tool_timeout_for(task_env)
        open_timeout_s = float(rpent_cfg.get("open_timeout_s", tool_timeout_s))
        queue_timeout_s = float(rpent_cfg.get("queue_timeout_s", open_timeout_s))
        store_dir = (
            str(Path(rpent_cfg.output_dir) / episode_id / "training_images")
            if self.session_server_client is None
            and rpent_cfg.get("store_images_on_disk", False)
            and rpent_cfg.get("output_dir")
            else None
        )
        output_turns: list[AgentLoopOutput] = []
        turn_response_lengths: list[int] = []
        do_merge_prefix = self.session_server_client is None and bool(
            self.cfg.agentloop.get("merge_prefix_turns", True)
        )
        max_scored = int(
            OmegaConf.select(self.cfg, "agentloop.max_scored_tokens", default=None)
            or OmegaConf.select(
                self.cfg, "algorithm.sampling_params.max_new_tokens", default=32768
            )
        )

        def _record_turn(completed_turn: AgentLoopOutput) -> None:
            turn_response_lengths.append(len(completed_turn.response_ids))
            if do_merge_prefix:
                fold_prefix_turn(output_turns, completed_turn, max_scored)
            else:
                output_turns.append(completed_turn)

        invalid_tool_turns = 0
        protocol_failed = False
        protocol_error_kinds: list[str] = []
        protocol_error_tools: list[str] = []
        parallel_read_turns = 0
        parallel_read_calls_total = 0
        reward = 0.0
        success = truncated = False
        reason = "request_limit"
        canvas_sha256 = None
        progress_score: float | None = None
        gen_s = tool_s = 0.0
        agentloop_cfg = getattr(self.cfg, "agentloop", {}) or {}
        max_retries = int(
            getattr(
                self,
                "_max_output_retries",
                agentloop_cfg.get("max_output_retries", 1),
            )
        )
        max_parallel_read = int(
            getattr(
                self,
                "_max_parallel_read_calls",
                rpent_cfg.get("max_parallel_read_calls", 1),
            )
        )
        _proto_pen_cfg = getattr(
            self,
            "_protocol_penalty",
            agentloop_cfg.get("protocol_penalty", None),
        )
        thinking_enabled = bool(getattr(self, "_thinking_enabled", True))

        async with self._episode_slot(queue_timeout_s):
            open_started = time.monotonic()
            queue_s = open_started - started
            try:
                sim2real_group_seed = self._current_sim2real_group_seed()
                open_call_kwargs: dict[str, Any] = {"open_timeout_s": open_timeout_s}
                if sim2real_group_seed is not None:
                    open_call_kwargs["sim2real_group_seed"] = sim2real_group_seed
                open_call_kwargs = self._filter_supported_kwargs(
                    self._open_session, open_call_kwargs
                )
                opened, initial_images = await asyncio.wait_for(
                    self._open_session(client, endpoint, task, **open_call_kwargs),
                    timeout=open_timeout_s,
                )
            except asyncio.TimeoutError as exc:
                raise RPentEpisodeError(
                    f"Simulator open on {endpoint} exceeded {open_timeout_s:g}s",
                    kind="env_setup",
                ) from exc
            open_ended = time.monotonic()
            open_s = open_ended - open_started
            sid = opened.get("session_id")
            if not isinstance(sid, str) or not sid:
                raise RPentEpisodeError(
                    f"Expected a nonempty simulator session_id, found {sid!r}",
                    kind="env_setup",
                    retryable=False,
                )

            try:
                environment = self._opening_environment(opened, task)
                max_turns = self._max_turns_for(environment)
                episode_timeout_s = self._episode_timeout_for(environment)
                tool_timeout_s = self._tool_timeout_for(environment)
                progress_score = opened.get("progress_score")
                self._maybe_dump_sample_images(
                    environment=environment,
                    phase="init",
                    images=initial_images,
                    cameras=opened.get("image_cameras") or (),
                )
                try:
                    conv = EpisodeConversation(
                        system_prompt=opened["system_prompt"],
                        user_message=opened["user_message"],
                        initial_observation_text=opened["initial_observation"],
                        tools=opened["tools"],
                        environment=environment,
                        compaction=self._compaction,
                        max_output_retries=max_retries,
                        max_parallel_read_calls=max_parallel_read,
                        initial_images=initial_images,
                        initial_image_cameras=opened.get("image_cameras") or (),
                        record_history=False,
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise RPentEpisodeError(
                        f"Invalid opening payload for {environment}: {exc}",
                        kind="env_setup",
                        retryable=False,
                    ) from exc
                history = AppendOnlyHistory(self.agentic_tokenizer)
                weight_version: int | None = None
                est_at_last_record = 0
                active_elapsed_s = 0.0
                last_seen_version: int | None = getattr(
                    self, "_latest_rollout_version", None
                )

                while len(turn_response_lengths) < max_turns:
                    if history.token_length > 0:
                        delta_est = max(0, conv.estimate_tokens() - est_at_last_record)
                        proactive_tokens: int | None = history.token_length + delta_est
                    else:
                        proactive_tokens = None
                    conv.maybe_compact(current_tokens=proactive_tokens)
                    remaining = episode_timeout_s - active_elapsed_s
                    if remaining <= 0.0:
                        if environment == "robopaint":
                            reason = "episode_timeout"
                            break
                        raise RPentEpisodeError(
                            f"Episode {episode_id} exceeded active timeout {episode_timeout_s:.0f}s",
                            kind="episode_timeout",
                        )
                    gen_started = time.monotonic()
                    interrupt_on_timeout = bool(
                        getattr(
                            self,
                            "_interrupt_turn_on_timeout",
                            self.cfg.agentloop.get("interrupt_turn_on_timeout", True),
                        )
                    )
                    sample_coro = self._sample_turn(
                        episode_id=episode_id,
                        turn_idx=len(turn_response_lengths),
                        conv=conv,
                        history=history,
                        weight_version=weight_version,
                        store_dir=store_dir,
                    )
                    try:
                        (
                            turn_output,
                            calls,
                            message,
                            finish,
                            weight_version,
                        ) = (
                            await asyncio.wait_for(sample_coro, timeout=remaining)
                            if interrupt_on_timeout
                            else await sample_coro
                        )
                    except asyncio.TimeoutError:
                        gen_s += max(0.0, time.monotonic() - gen_started)
                        if environment == "robopaint":
                            reason = "episode_timeout"
                            break
                        raise RPentEpisodeError(
                            f"Episode {episode_id} exceeded active timeout {episode_timeout_s:.0f}s",
                            kind="episode_timeout",
                        ) from None
                    sample_dt = max(0.0, time.monotonic() - gen_started)
                    # Exclude collocated training pause time from episode active timeout:
                    # subtract explicit SessionServer gate wait time first (preserving
                    # exact single-version stamps), then cap active charge across clean
                    # or mid-turn weight version bumps so training pauses never trigger
                    # spurious episode_timeout retries.
                    gate_wait_s = (
                        max(
                            0.0,
                            float(
                                turn_output.extra_fields.get("gate_wait_s", 0.0) or 0.0
                            ),
                        )
                        if turn_output is not None and turn_output.extra_fields
                        else 0.0
                    )
                    sample_dt = max(0.0, sample_dt - gate_wait_s)
                    v_start = (
                        turn_output.version_start if turn_output is not None else None
                    )
                    v_end = turn_output.version_end if turn_output is not None else None
                    spanned_weight_bump = (
                        v_start is not None and v_end is not None and v_end > v_start
                    ) or (
                        last_seen_version is not None
                        and v_end is not None
                        and v_end > last_seen_version
                    )
                    if spanned_weight_bump:
                        sample_dt = min(sample_dt, 120.0)
                    gen_s += sample_dt
                    if v_end is not None:
                        last_seen_version = v_end
                        cur_latest = getattr(self, "_latest_rollout_version", 0)
                        if cur_latest is None or v_end > cur_latest:
                            self._latest_rollout_version = v_end
                    active_elapsed_s += sample_dt
                    if turn_output is None:
                        reason = finish
                        break
                    if turn_output.response_mask is None:
                        turn_output.response_mask = [1] * len(turn_output.response_ids)
                    turn_output.extra_fields.setdefault("invalid_tool_call", False)
                    turn_output.extra_fields.setdefault(
                        "invalid_response_mask",
                        [0] * len(turn_output.response_ids),
                    )
                    turn_output.extra_fields.setdefault("invalid_tool_turns", 0)
                    conv.append_assistant(
                        content=message.get("content"),
                        reasoning_content=message.get("reasoning_content"),
                        tool_calls=message.get("tool_calls"),
                    )
                    est_at_last_record = conv.estimate_tokens()
                    if finish == "length":
                        if getattr(self, "_mask_truncated_turn", False):
                            turn_output.response_mask = [0] * len(
                                turn_output.response_ids
                            )
                        _record_turn(turn_output)
                        turn_output = None
                        reason = "response_truncated"
                        break
                    if not calls:
                        if _proto_pen_cfg is None:
                            _record_turn(turn_output)
                            turn_output = None
                            reason = "planner_completed"
                            break
                        err_kind, subtype_detail, err_msg = classify_empty_tool_calls(
                            turn_output.response_text or "",
                            thinking_enabled=thinking_enabled,
                            parse_diag=turn_output.extra_fields.get("parse_diag"),
                        )
                        err_kind, err_msg, _, should_retry = (
                            conv.record_protocol_error_or_retry(err_kind, err_msg)
                        )
                        invalid_tool_turns += 1
                        protocol_error_kinds.append(err_kind)
                        protocol_error_tools.append("__empty__")
                        turn_output.extra_fields["invalid_tool_call"] = True
                        turn_output.extra_fields["invalid_response_mask"] = [1] * len(
                            turn_output.response_ids
                        )
                        turn_output.extra_fields["invalid_tool_turns"] = 1
                        turn_output.extra_fields["protocol_error_kind"] = err_kind
                        turn_output.extra_fields["protocol_error_detail"] = (
                            subtype_detail
                        )
                        _record_turn(turn_output)
                        turn_output = None
                        if should_retry:
                            continue
                        protocol_failed = True
                        progress_score = 0.0
                        reason = err_kind
                        break

                    err_kind, _, args_list, should_retry = conv.validate_or_retry_batch(
                        calls
                    )
                    if err_kind is not None or args_list is None:
                        eff_kind = err_kind or "tool_arguments"
                        invalid_tool_turns += 1
                        protocol_error_kinds.append(eff_kind)
                        for c in calls:
                            protocol_error_tools.append(
                                str(c.get("name") or "__empty__")
                            )
                        turn_output.extra_fields["invalid_tool_call"] = True
                        turn_output.extra_fields["invalid_response_mask"] = [1] * len(
                            turn_output.response_ids
                        )
                        turn_output.extra_fields["invalid_tool_turns"] = 1
                        turn_output.extra_fields["protocol_error_kind"] = eff_kind
                        _record_turn(turn_output)
                        turn_output = None
                        if should_retry:
                            continue
                        protocol_failed = True
                        progress_score = 0.0
                        reason = eff_kind
                        break

                    if len(calls) >= 2:
                        parallel_read_turns += 1
                        parallel_read_calls_total += len(calls)
                    _record_turn(turn_output)
                    turn_output = None

                    call_names = ",".join(c["name"] for c in calls)
                    tool_started = time.monotonic()
                    try:
                        if len(calls) == 1 or not hasattr(sim_client, "execute_batch"):
                            batch_results: list[tuple[dict[str, Any], list[bytes]]] = []
                            for c, a in zip(calls, args_list, strict=True):
                                single = await asyncio.wait_for(
                                    sim_client.execute(endpoint, sid, c["name"], a),
                                    timeout=tool_timeout_s,
                                )
                                batch_results.append(single)
                        else:
                            batch_results = await asyncio.wait_for(
                                sim_client.execute_batch(
                                    endpoint,
                                    sid,
                                    [
                                        (c["name"], a)
                                        for c, a in zip(calls, args_list, strict=True)
                                    ],
                                ),
                                timeout=tool_timeout_s,
                            )
                    except asyncio.TimeoutError as exc:
                        raise RPentEpisodeError(
                            f"Tool {call_names} on {endpoint} exceeded {tool_timeout_s:g}s",
                            kind="tool_transport",
                        ) from exc
                    except SimPoolClientError as exc:
                        kind = (
                            "tool_transport"
                            if exc.kind == "tool_infrastructure"
                            else exc.kind
                        )
                        raise RPentEpisodeError(
                            f"Tool {call_names} failed on {endpoint}: {exc}",
                            kind=kind,
                            retryable=exc.retryable,
                        ) from exc
                    finally:
                        tool_s += time.monotonic() - tool_started

                    episode_done = False
                    for call, (executed, images) in zip(
                        calls, batch_results, strict=True
                    ):
                        done = self._execution_done(executed, environment=environment)
                        if images:
                            self._maybe_dump_sample_images(
                                environment=environment,
                                phase=f"turn{len(turn_response_lengths)}",
                                images=images,
                                cameras=executed.get("image_cameras") or (),
                            )
                        conv.append_tool_result(
                            tool_name=call["name"],
                            tool_call_id=call["id"],
                            text=executed["text"],
                            images=images,
                        )
                        if "progress_score" in executed:
                            progress_score = executed.get("progress_score")
                        if done:
                            reward, success, truncated, reason = self._terminal_outcome(
                                executed, environment=environment
                            )
                            canvas_sha256 = executed.get("canvas_sha256")
                            episode_done = True
                            break
                    if episode_done:
                        break

                finalize_on_exit = (
                    bool(opened.get("finalize_on_exit"))
                    or environment == "robouniverse"
                )
                if (
                    finalize_on_exit
                    and turn_response_lengths
                    and not success
                    and not protocol_failed
                    and reason in {"request_limit", "environment_step_limit"}
                ):
                    fin_started = time.monotonic()
                    try:
                        fin_executed, _ = await asyncio.wait_for(
                            sim_client.execute(
                                endpoint, sid, "finish", {}, finalize=True
                            ),
                            timeout=tool_timeout_s,
                        )
                    except asyncio.TimeoutError as exc:
                        raise RPentEpisodeError(
                            f"Finalize on {endpoint} exceeded {tool_timeout_s:g}s",
                            kind="tool_transport",
                        ) from exc
                    except SimPoolClientError as exc:
                        kind = (
                            "tool_transport"
                            if exc.kind in {"tool_infrastructure", "verify"}
                            else exc.kind
                        )
                        raise RPentEpisodeError(
                            f"Finalize failed on {endpoint}: {exc}",
                            kind=kind,
                            retryable=exc.retryable,
                        ) from exc
                    finally:
                        tool_s += time.monotonic() - fin_started
                    self._execution_done(fin_executed, environment=environment)
                    verdict = fin_executed.get("verdict")
                    if verdict is None:
                        try:
                            fin_body = json.loads(fin_executed.get("text") or "{}")
                            if isinstance(fin_body, dict):
                                verdict = fin_body.get("verdict")
                        except ValueError:
                            verdict = None
                    if verdict == "success" or (
                        verdict is None and bool(fin_executed.get("success"))
                    ):
                        success = True
                        reward = 1.0
                        reason = "success"
                    else:
                        success = False
                        reward = 0.0
                    truncated = bool(fin_executed.get("truncated", truncated))
            except BaseException:
                cleanup_replay_dirs([store_dir])
                raise
            finally:
                cleanup = asyncio.create_task(
                    self._close_session(client, endpoint, sid)
                )
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise

        if not turn_response_lengths:
            cleanup_replay_dirs([store_dir])
            raise RPentEpisodeError(
                f"Episode {episode_id} ended with 0 sampled turns ({reason})",
                kind="env_setup",
            )

        response_truncated = (not success) and (reason == "response_truncated")
        abnormal_termination = (not success) and (reason not in _NORMAL_BUDGET_REASONS)
        if not success and (
            protocol_failed or response_truncated or abnormal_termination
        ):
            progress_score = 0.0
        _trunc_pen = getattr(
            self, "_truncation_penalty", agentloop_cfg.get("truncation_penalty", None)
        )
        if _trunc_pen is not None:
            _trunc_pen = float(_trunc_pen)
        _proto_pen = getattr(
            self,
            "_protocol_penalty",
            agentloop_cfg.get("protocol_penalty", None),
        )
        if _proto_pen is not None:
            _proto_pen = float(_proto_pen)
        reward_info = compute_rpent_episode_reward(
            native_success=success,
            response_truncated=response_truncated,
            turn_response_lengths=turn_response_lengths,
            environment=environment,
            progress_score=progress_score,
            process_reward_envs=getattr(self, "_process_reward_envs", frozenset()),
            process_reward_cap=getattr(self, "_process_reward_cap", 0.5),
            length_penalty_soft_tokens=getattr(
                self, "_length_penalty_soft_tokens", 3072
            ),
            length_penalty_max_tokens=getattr(self, "_length_penalty_max_tokens", 8192),
            length_penalty_coef=getattr(self, "_length_penalty_coef", 0.0),
            truncation_penalty=_trunc_pen,
            protocol_failed=protocol_failed,
            protocol_penalty=_proto_pen,
            abnormal_termination=abnormal_termination,
        )
        if environment == "robopaint":
            if protocol_failed:
                paint_reward = 0.0
                reward_info["task_reward"] = 0.0
                reward = float(_proto_pen) if _proto_pen is not None else 0.0
            elif response_truncated:
                paint_reward = 0.0
                reward_info["task_reward"] = 0.0
                reward = float(_trunc_pen) if _trunc_pen is not None else 0.0
            else:
                paint_reward = float(reward)
                reward_info["task_reward"] = paint_reward
                reward = max(
                    0.0,
                    paint_reward
                    - float(getattr(self, "_length_penalty_coef", 0.0))
                    * reward_info["length_penalty_phi"],
                )
        else:
            reward = reward_info["reward"]
        for turn in output_turns:
            turn.reward_score = reward
        return MultiAgentLoopOutput(
            single_turn_outputs=output_turns,
            extra_fields={
                "success": success,
                "reward": reward,
                "truncated": truncated,
                "task": task,
                "environment": environment,
                "init_state_id": opened.get("init_state_id"),
                "terminal": True,
                "termination_reason": reason,
                "canvas_sha256": canvas_sha256,
                "episode_id": episode_id,
                "elapsed_s": time.monotonic() - started,
                "queue_s": queue_s,
                "open_s": open_s,
                "tool_s": tool_s,
                "gen_s": gen_s,
                "turns": len(turn_response_lengths),
                "task_reward": reward_info["task_reward"],
                "progress_score": reward_info["progress_score"],
                "response_truncated": response_truncated,
                "length_penalty_phi": reward_info["length_penalty_phi"],
                "max_turn_tokens": reward_info["max_turn_tokens"],
                "invalid_tool_turns": invalid_tool_turns,
                "invalid_tool_turns_masked_pos": 0,
                "invalid_tool_turns_kept_neg": 0,
                "protocol_error_kinds": protocol_error_kinds,
                "protocol_error_tools": protocol_error_tools,
                "parallel_read_turns": parallel_read_turns,
                "parallel_read_calls_total": parallel_read_calls_total,
            },
        )

    async def run_one_query(
        self, prompt_ids: list[int], answer: list[str]
    ) -> MultiAgentLoopOutput:
        task = episode_task(answer)
        retries = int(self.cfg.agentloop.get("max_infra_retries", 2))
        base_backoff = max(
            0.0, float(self.cfg.agentloop.get("infra_retry_backoff_s", 5.0))
        )
        errors: list[dict[str, str]] = []
        for attempt in range(retries + 1):
            try:
                result = await self._run_episode(task)
            except RPentEpisodeError as exc:
                is_retryable = exc.retryable or (
                    exc.kind == "scorer_http" and "HTTP 5" in str(exc)
                )
                if not is_retryable:
                    raise
                errors.append(
                    {"type": type(exc).__name__, "kind": exc.kind, "message": str(exc)}
                )
                if attempt == retries:
                    runner_cfg = self.cfg.get("runner", None)
                    is_sync = (
                        True
                        if runner_cfg is None
                        else runner_cfg.get("synchronous", True)
                    )
                    if not is_sync:
                        self.log_warning(
                            f"Discarding async RPent group after {retries + 1} failed attempts "
                            f"({exc.kind}) for task={task.get('task_name') or task.get('suite')}: {exc}"
                        )
                        raise GroupDiscarded(reason=f"rpent_{exc.kind}") from exc
                    if getattr(self, "_logger", None) is not None:
                        self.log_warning(
                            f"RPent infrastructure retries exhausted ({retries + 1} attempts, "
                            f"kind={exc.kind}); propagating error: {exc!r}"
                        )
                    raise
                await self.roll_back_session_turns()
                delay = (
                    min(base_backoff * (2**attempt), 30.0) * random.uniform(0.8, 1.2)
                    if base_backoff > 0.0
                    else 0.0
                )
                self.log_warning(
                    f"Retrying RPent infrastructure failure ({attempt + 1}/{retries}) "
                    f"after {delay:.1f}s: {exc!r}"
                )
                if delay > 0.0:
                    await asyncio.sleep(delay)
                continue
            result.extra_fields["infra_retries"] = attempt
            result.extra_fields["infra_retry_errors"] = errors
            return result
        raise AssertionError("unreachable")

    # ------------------------------------------------------------------
    # Synchronous oversampling orchestration (delegated to SyncCohortCoordinator)
    # ------------------------------------------------------------------

    async def run_agentloop_rollout(
        self, input_channel: Channel, output_channel: Channel
    ):
        request: RolloutRequest = await input_channel.get(async_op=True).async_wait()
        if request.cohort_id is None:
            await input_channel.put(request, async_op=True).async_wait()
            return await super().run_agentloop_rollout(input_channel, output_channel)
        return await self._run_synchronous_candidates(request, output_channel)

    async def _run_synchronous_candidates(
        self, request: RolloutRequest, candidate_channel: Channel
    ) -> dict[str, Any]:
        return await self._coordinator().run_candidates(request, candidate_channel)

    async def cancel_candidate_ids(
        self, cohort_id: str, candidate_ids: list[int]
    ) -> dict[str, Any]:
        """Cancel specific unselected candidate IDs early (e.g. when one simulator meets quota)."""
        return await self._coordinator().cancel_candidate_ids(cohort_id, candidate_ids)

    async def cancel_rollout_candidates(
        self, cohort_id: str, selected_ids: list[int]
    ) -> dict[str, Any]:
        """Cancel unselected candidates and await their simulator cleanup."""
        return await self._coordinator().cancel_candidates(cohort_id, selected_ids)

    async def admit_rollout_candidates(
        self, cohort_id: str, output_channel: Channel | None
    ) -> dict[str, Any]:
        """Emit selected candidate payloads, clean unselected replay dirs, and return metrics."""
        return await self._coordinator().admit_candidates(cohort_id, output_channel)

    # ------------------------------------------------------------------
    # Metrics and training metadata
    # ------------------------------------------------------------------

    def _get_mm_processor(self) -> Any:
        if self._mm_processor is None:
            from transformers import AutoProcessor

            self._mm_processor = AutoProcessor.from_pretrained(
                self.cfg.rollout.model.model_path,
                trust_remote_code=self.cfg.rollout.model.trust_remote_code,
            )
        return self._mm_processor

    def get_session_trajectory_extra_fields(
        self, output: MultiAgentLoopOutput, answer: Any
    ) -> dict | None:
        del answer
        # Trajectories with invalid tool turns must wait for group rewards so
        # continuous advantage-gated masking (Spec v2.0) runs identically to
        # apply_group_invalid_tool_mask.
        if int((output.extra_fields or {}).get("invalid_tool_turns", 0) or 0) > 0:
            return None
        return {"idx_to_sub_traj": [0] * len(output.single_turn_outputs)}

    def prepare_session_group_close(
        self,
        trajectories: list[tuple[Any, MultiAgentLoopOutput | None, dict, float, bool]],
        answer: Any,
    ) -> None:
        del answer
        if len(trajectories) <= 1:
            return
        rewards = [float(r) for _, _, _, r, _ in trajectories]
        mean_r = sum(rewards) / len(rewards)
        is_non_negative_adv = [r >= mean_r - 1e-12 for r in rewards]
        for idx, (binding, output, close_fields, _reward, closed_early) in enumerate(
            trajectories
        ):
            if output is None:
                continue
            active_indices = binding.active_turn_indices()
            outputs = output.single_turn_outputs
            inv_srv_indices: list[int] = []
            inv_turn_count = 0
            for srv_idx, turn_output in zip(active_indices, outputs):
                if bool(turn_output.extra_fields.get("invalid_tool_call", False)):
                    inv_srv_indices.append(srv_idx)
                    inv_turn_count += int(
                        turn_output.extra_fields.get("invalid_tool_turns", 1) or 1
                    )
            if is_non_negative_adv[idx]:
                if inv_srv_indices and not closed_early:
                    existing = set(close_fields.get("masked_turns") or ())
                    existing.update(inv_srv_indices)
                    close_fields["masked_turns"] = sorted(existing)
                output.extra_fields["invalid_tool_turns_masked_pos"] = inv_turn_count
                output.extra_fields["invalid_tool_turns_kept_neg"] = 0
            else:
                output.extra_fields["invalid_tool_turns_masked_pos"] = 0
                output.extra_fields["invalid_tool_turns_kept_neg"] = inv_turn_count

    def gen_extra_fields(self, task_results, answer):
        idx_to_sub_traj = [
            0 for result in task_results for _ in result.single_turn_outputs
        ]
        if self.session_server_client is not None:
            return None, None, None, {"idx_to_sub_traj": idx_to_sub_traj}
        turn, traj, _group, train = super().gen_extra_fields(task_results, answer)
        if turn:
            if "rollout_weight_versions" in turn:
                vals = turn["rollout_weight_versions"]
                if any(v is None for v in vals):
                    turn.pop("rollout_weight_versions", None)
            flat_turns = [
                single
                for result in task_results
                for single in result.single_turn_outputs
            ]
            if "invalid_tool_call" in turn:
                turn["invalid_tool_call"] = [
                    bool(v) if v is not None else False
                    for v in turn["invalid_tool_call"]
                ]
            if "invalid_response_mask" in turn:
                norm_inv_masks: list[list[int]] = []
                for idx, raw_mask in enumerate(turn["invalid_response_mask"]):
                    rlen = len(flat_turns[idx].response_ids)
                    inv_flag = bool(
                        flat_turns[idx].extra_fields.get("invalid_tool_call", False)
                    )
                    norm_inv_masks.append(
                        [int(bool(x)) for x in raw_mask]
                        if raw_mask is not None
                        else [1 if inv_flag else 0] * rlen
                    )
                turn["invalid_response_mask"] = norm_inv_masks
            if "invalid_tool_turns" in turn:
                norm_inv_counts: list[int] = []
                for idx, raw_cnt in enumerate(turn["invalid_tool_turns"]):
                    if raw_cnt is not None:
                        norm_inv_counts.append(int(raw_cnt))
                    else:
                        inv_flag = bool(
                            flat_turns[idx].extra_fields.get("invalid_tool_call", False)
                        )
                        norm_inv_counts.append(1 if inv_flag else 0)
                turn["invalid_tool_turns"] = norm_inv_counts
        if traj:
            if "invalid_tool_turns" in traj:
                traj["invalid_tool_turns"] = [
                    int(v)
                    if v is not None
                    else sum(
                        int(
                            t.extra_fields.get(
                                "invalid_tool_turns",
                                1 if t.extra_fields.get("invalid_tool_call") else 0,
                            )
                        )
                        for t in task_results[i].single_turn_outputs
                    )
                    for i, v in enumerate(traj["invalid_tool_turns"])
                ]
            for key in ("invalid_tool_turns_masked_pos", "invalid_tool_turns_kept_neg"):
                if key in traj:
                    traj[key] = [0 if v is None else int(v) for v in traj[key]]
        group = {"task": episode_task(answer)}
        train["idx_to_sub_traj"] = [
            0 for result in task_results for _ in result.single_turn_outputs
        ]
        return turn, traj, group, train

    def get_rollout_result(
        self,
        task_results: list[MultiAgentLoopOutput],
        extra_fields_turn: dict[str, Any] | None,
        extra_fields_traj: dict[str, Any] | None,
        extra_fields_group: dict[str, Any] | None,
        extra_fields_train: dict[str, Any],
    ) -> DynamicRolloutResult:
        rollout_result = super().get_rollout_result(
            task_results,
            extra_fields_turn,
            extra_fields_traj,
            extra_fields_group,
            extra_fields_train,
        )
        if len(task_results) > 1:
            apply_group_invalid_tool_mask(rollout_result)
        return rollout_result

    def _compute_rpent_metrics(
        self, traj: dict[str, Any], num_sequence: int
    ) -> dict[str, Any]:
        successes = traj["success"]
        rewards = traj["reward"]
        envs = traj["environment"]
        retry_errors = traj["infra_retry_errors"]
        counts = Counter(error["kind"] for errors in retry_errors for error in errors)
        episodes = len(successes)
        metrics: dict[str, Any] = {
            "__mean__/rpent/infra_retry_rate": (sum(map(bool, retry_errors)), episodes),
            "__sum__/rpent/infra_retry_attempts": sum(map(len, retry_errors)),
            "__sum__/rpent/infra_retry_episodes": sum(map(bool, retry_errors)),
            "__mean__/rpent/success_rate": (sum(successes), episodes),
            "__mean__/rpent/mean_reward": (sum(rewards), episodes),
            "__sum__/rpent/episodes": episodes,
            "__mean__/rpent/turns": (sum(traj["turns"]), episodes),
            "__mean__/rpent/rows": (num_sequence, episodes),
        }
        for phase in ("queue_s", "open_s", "tool_s", "gen_s"):
            if phase in traj:
                metrics[f"__mean__/rpent/{phase}"] = (sum(traj[phase]), episodes)
        if "task_reward" in traj:
            metrics["__mean__/rpent/task_reward"] = (sum(traj["task_reward"]), episodes)
        if "progress_score" in traj:
            metrics["__mean__/rpent/progress_score"] = (
                sum(traj["progress_score"]),
                episodes,
            )
        if "response_truncated" in traj:
            metrics["__mean__/rpent/response_truncated_rate"] = (
                sum(map(bool, traj["response_truncated"])),
                episodes,
            )
        if "length_penalty_phi" in traj:
            metrics["__mean__/rpent/length_penalty_phi"] = (
                sum(traj["length_penalty_phi"]),
                episodes,
            )
        if "max_turn_tokens" in traj:
            metrics["__mean__/rpent/max_turn_tokens"] = (
                sum(traj["max_turn_tokens"]),
                episodes,
            )
        if "invalid_tool_turns" in traj:
            inv_turns = [int(t or 0) for t in traj["invalid_tool_turns"]]
            metrics["__sum__/rpent/invalid_tool_turns"] = sum(inv_turns)
            metrics["__mean__/rpent/invalid_tool_turns_per_episode"] = (
                sum(inv_turns),
                episodes,
            )
            metrics["__mean__/rpent/invalid_tool_episode_rate"] = (
                sum(t > 0 for t in inv_turns),
                episodes,
            )
        if "invalid_tool_turns_masked_pos" in traj:
            metrics["__sum__/rpent/invalid_tool_turns_masked_pos"] = sum(
                int(t or 0) for t in traj["invalid_tool_turns_masked_pos"]
            )
        if "invalid_tool_turns_kept_neg" in traj:
            metrics["__sum__/rpent/invalid_tool_turns_kept_neg"] = sum(
                int(t or 0) for t in traj["invalid_tool_turns_kept_neg"]
            )
        proto_kinds_col = traj.get("protocol_error_kinds")
        if proto_kinds_col is not None:
            norm_kinds = [list(k or ()) for k in proto_kinds_col]
            flat_kind_counts = Counter(k for ks in norm_kinds for k in ks)
            all_kinds = list(_PROTOCOL_ERROR_KINDS) + sorted(
                k for k in flat_kind_counts if k not in _PROTOCOL_ERROR_KINDS
            )
            for kind in all_kinds:
                metrics[f"__mean__/rpent/protocol_error_rate/{kind}"] = (
                    sum(1 for ks in norm_kinds if kind in ks),
                    episodes,
                )
                metrics[f"__sum__/rpent/protocol_errors/{kind}"] = int(
                    flat_kind_counts.get(kind, 0)
                )
        proto_tools_col = traj.get("protocol_error_tools")
        if proto_tools_col is not None:
            tool_counts = Counter(
                str(t) for ts in proto_tools_col for t in (ts or ()) if t
            )
            for tool_name, cnt in sorted(tool_counts.items()):
                metrics[f"__sum__/rpent/protocol_errors_by_tool/{tool_name}"] = int(cnt)
        par_turns_col = traj.get("parallel_read_turns")
        if par_turns_col is not None:
            total_par_turns = sum(int(x or 0) for x in par_turns_col)
            total_ep_turns = sum(int(x or 0) for x in traj.get("turns", ()))
            metrics["__mean__/rpent/parallel_read_turn_rate"] = (
                (total_par_turns, total_ep_turns) if total_ep_turns > 0 else (0, 1)
            )
        par_calls_col = traj.get("parallel_read_calls_total")
        if par_calls_col is not None:
            metrics["__mean__/rpent/parallel_read_calls_per_episode"] = (
                sum(int(x or 0) for x in par_calls_col),
                episodes,
            )
        process_reward_envs = getattr(self, "_process_reward_envs", frozenset())
        for env in sorted(set(envs)):
            env_indices = [i for i, e in enumerate(envs) if e == env]
            n_env = len(env_indices)
            metrics[f"__mean__/rpent/{env}/success_rate"] = (
                sum(successes[i] for i in env_indices),
                n_env,
            )
            metrics[f"__mean__/rpent/{env}/mean_reward"] = (
                sum(rewards[i] for i in env_indices),
                n_env,
            )
            if "progress_score" in traj and env in process_reward_envs:
                metrics[f"__mean__/rpent/{env}/progress_score"] = (
                    sum(traj["progress_score"][i] for i in env_indices),
                    n_env,
                )
            if "response_truncated" in traj:
                metrics[f"__mean__/rpent/{env}/response_truncated_rate"] = (
                    sum(bool(traj["response_truncated"][i]) for i in env_indices),
                    n_env,
                )
            if "invalid_tool_turns" in traj:
                metrics[f"__mean__/rpent/{env}/invalid_tool_episode_rate"] = (
                    sum(
                        int(traj["invalid_tool_turns"][i] or 0) > 0 for i in env_indices
                    ),
                    n_env,
                )
            if proto_kinds_col is not None:
                metrics[f"__mean__/rpent/{env}/protocol_error_rate"] = (
                    sum(1 for i in env_indices if proto_kinds_col[i]),
                    n_env,
                )
                metrics[f"__mean__/rpent/{env}/plain_text_early_exit_rate"] = (
                    sum(
                        1
                        for i in env_indices
                        if "plain_text_early_exit" in (proto_kinds_col[i] or ())
                    ),
                    n_env,
                )
                metrics[f"__mean__/rpent/{env}/tool_syntax_malformed_rate"] = (
                    sum(
                        1
                        for i in env_indices
                        if "tool_syntax_malformed" in (proto_kinds_col[i] or ())
                    ),
                    n_env,
                )
        for kind in sorted(set(_RETRY_KINDS) | counts.keys()):
            metrics[f"__mean__/rpent/infra_retries/{kind}"] = (counts[kind], episodes)
        return metrics

    def get_rollout_metrics(self, rollout_result: DynamicRolloutResult):
        return RPentAgentLoopWorker._compute_rpent_metrics(
            self, rollout_result.extra_fields_traj, rollout_result.num_sequence
        )

    def get_session_group_metrics(
        self, task_results: list[MultiAgentLoopOutput], answer: Any
    ) -> dict:
        del answer
        if not task_results:
            return {}
        traj: dict[str, list[Any]] = {}
        keys = set()
        for res in task_results:
            keys.update((res.extra_fields or {}).keys())
        for key in keys:
            traj[key] = [(res.extra_fields or {}).get(key) for res in task_results]
        traj.setdefault("infra_retry_errors", [[] for _ in task_results])
        traj["infra_retry_errors"] = [
            list(errs or ()) for errs in traj["infra_retry_errors"]
        ]
        num_rows = sum(len(res.single_turn_outputs) for res in task_results)
        return RPentAgentLoopWorker._compute_rpent_metrics(self, traj, num_rows)

    def post_process_metric(
        self, agent_metrics_list: list[dict], *, gather_workers: bool = True
    ) -> dict | None:
        metrics = super().post_process_metric(
            agent_metrics_list, gather_workers=gather_workers
        )
        if not metrics:
            return metrics
        threshold = self.cfg.agentloop.get("max_infra_retry_rate", 1.0)
        if metrics.get("rpent/infra_retry_rate", 0.0) > threshold:
            msg = (
                f"RPent infra retry rate {metrics['rpent/infra_retry_rate']:.2%} "
                f"exceeds {threshold:.2%} "
                f"({metrics['rpent/infra_retry_episodes']} episodes retried)"
            )
            if metrics["rpent/infra_retry_episodes"] >= _MIN_RETRIED_EPISODES:
                raise RuntimeError(msg)
            self.log_warning(msg)
        return metrics

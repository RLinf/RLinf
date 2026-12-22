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

"""Thin black-box RPent R1 agent loop running native ``run_r1_session`` on SessionServer."""

from __future__ import annotations

import time
from typing import Any

import httpx
from omegaconf import DictConfig, OmegaConf
from openai import AsyncOpenAI

from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.agent.agent_loop import (
    GroupDiscarded,
    MultiAgentLoopWorker,
    SessionBinding,
)

from .episodes import (
    EpisodeSessionPool,
    RPentEpisodePool,
    episode_task,
    parse_rpent_endpoint_list,
    parse_rpent_simulators,
    validate_rpent_endpoints,
)
from .rewards import score_rpent_episode

_DISCARD_REASONS = frozenset({"infrastructure_error", "error", "content_filter"})
_COMPACTION_FIELDS = frozenset(
    {
        "max_messages",
        "keep_messages",
        "context_window",
        "max_fraction",
        "max_tokens",
        "preserve_first_user_message",
        "keep_recent_images",
        "keep_recent_thinking",
        "preserve_opening_images",
    }
)


def _build_compaction_config(raw: Any):
    """Translate ``agentloop.history_compaction`` into RPent's ``CompactionConfig``."""
    from rpent.r1.compaction import R1_CONTEXT, CompactionConfig

    if raw is None:
        return R1_CONTEXT
    if raw is False:
        return None
    data = (
        OmegaConf.to_container(raw, resolve=True)
        if isinstance(raw, DictConfig)
        else dict(raw)
    )
    if not data:
        return R1_CONTEXT
    unknown = sorted(set(data) - _COMPACTION_FIELDS)
    if unknown:
        raise ValueError(
            f"Unsupported agentloop.history_compaction field(s): {unknown}. "
            f"Expected keys from {sorted(_COMPACTION_FIELDS)}."
        )
    return CompactionConfig(
        max_messages=data.get("max_messages", R1_CONTEXT.max_messages),
        keep_messages=int(data.get("keep_messages", R1_CONTEXT.keep_messages)),
        context_window=data.get("context_window", R1_CONTEXT.context_window),
        max_fraction=data.get("max_fraction", R1_CONTEXT.max_fraction),
        max_tokens=data.get("max_tokens", R1_CONTEXT.max_tokens),
        preserve_first_user_message=bool(
            data.get(
                "preserve_first_user_message", R1_CONTEXT.preserve_first_user_message
            )
        ),
        keep_recent_images=int(
            data.get("keep_recent_images", R1_CONTEXT.keep_recent_images)
        ),
        keep_recent_thinking=int(
            data.get("keep_recent_thinking", R1_CONTEXT.keep_recent_thinking)
        ),
        preserve_opening_images=bool(
            data.get("preserve_opening_images", R1_CONTEXT.preserve_opening_images)
        ),
    )


class RPentAgentLoopWorker(MultiAgentLoopWorker):
    """Run RPent's native ``run_r1_session`` against RLinf's OpenAI SessionServer.

    RPent owns prompt rendering, history compaction, tool validation, the
    streaming OpenAI turn loop, and simulator execution. RLinf owns
    ``SessionServer`` token/logprob/mask assembly, GRPO scheduling, and
    training. Simulator transport is isolated behind :class:`EpisodeSessionPool`
    so external HTTP endpoints can later be swapped for unified ``EnvServer``
    hosting without changing this loop.
    """

    def __init__(self, cfg: DictConfig, placement: ModelParallelComponentPlacement):
        super().__init__(cfg, placement)
        self._configure_rpent(cfg)

    def _configure_rpent(self, cfg: DictConfig) -> None:
        """Initialize RPent simulator pools, protocol options, and reward shaping."""
        agent_cfg = cfg.agentloop
        tools_cfg = OmegaConf.select(cfg, "tools.rpent", default={}) or {}

        self._simulators = parse_rpent_simulators(cfg)
        raw_default_ep = tools_cfg.get("remote_toolkit_endpoint")
        self._default_endpoints = (
            parse_rpent_endpoint_list(
                raw_default_ep, "tools.rpent.remote_toolkit_endpoint"
            )
            if raw_default_ep
            else ()
        )
        if not self._simulators and self._default_endpoints:
            validate_rpent_endpoints({"default": self._default_endpoints})

        template_kwargs = agent_cfg.get("chat_template_kwargs") or {}
        self._thinking_enabled = bool(template_kwargs.get("enable_thinking", True))
        raw_reasoning_effort = agent_cfg.get("reasoning_effort")
        self._reasoning_effort = (
            None if raw_reasoning_effort is None else str(raw_reasoning_effort)
        )
        self._compaction_raw = agent_cfg.get("history_compaction")
        self._compaction = None

        self._max_turns = int(agent_cfg.get("max_turns", 40))
        raw_per_env = agent_cfg.get("max_turns_per_env")
        self._max_turns_per_env: dict[str, int] = {
            str(k): int(v)
            for k, v in (
                OmegaConf.to_container(raw_per_env, resolve=True) if raw_per_env else {}
            ).items()
        }
        self._max_tokens = int(
            OmegaConf.select(
                cfg, "algorithm.sampling_params.max_new_tokens", default=8192
            )
        )
        self._max_output_retries = int(agent_cfg.get("max_output_retries", 1))
        self._max_parallel_read_calls = int(tools_cfg.get("max_parallel_read_calls", 1))
        raw_enforce_views = agent_cfg.get("enforce_seen_views", False)
        self._enforce_seen_views = (
            None if raw_enforce_views is None else bool(raw_enforce_views)
        )
        self._episode_timeout_s = float(agent_cfg.get("episode_timeout_s", 14400.0))
        self._model_timeout_s = float(
            OmegaConf.select(cfg, "session_server.generate_timeout_s", default=3600.0)
        )
        self._mask_truncated_turn = bool(agent_cfg.get("mask_truncated_turn", False))
        self._mask_invalid_tool_turns = bool(
            agent_cfg.get("mask_invalid_tool_turns", True)
        )

        raw_pr_envs = agent_cfg.get("process_reward_envs")
        self._process_reward_envs = frozenset(
            str(e)
            for e in (
                OmegaConf.to_container(raw_pr_envs, resolve=True)
                if raw_pr_envs is not None
                else ()
            )
        )
        self._process_reward_cap = float(agent_cfg.get("process_reward_cap", 0.5))
        self._length_penalty_soft_tokens = int(
            agent_cfg.get("length_penalty_soft_tokens", 3072)
        )
        self._length_penalty_max_tokens = int(
            agent_cfg.get("length_penalty_max_tokens", self._max_tokens)
        )
        self._length_penalty_coef = float(agent_cfg.get("length_penalty_coef", 0.0))
        raw_trunc_pen = agent_cfg.get("truncation_penalty", None)
        self._truncation_penalty = (
            None if raw_trunc_pen is None else float(raw_trunc_pen)
        )
        raw_proto_pen = agent_cfg.get("protocol_penalty", None)
        self._protocol_penalty = None if raw_proto_pen is None else float(raw_proto_pen)

        self._default_max_episode_steps = int(tools_cfg.get("max_episode_steps", 10000))
        self._default_max_actions = tools_cfg.get("max_actions_per_call")
        self._default_image_size = tools_cfg.get("image_size")
        self._include_jaw_mm = bool(tools_cfg.get("include_jaw_mm", False))

        self._pool: EpisodeSessionPool = RPentEpisodePool(
            tool_timeout_s=float(tools_cfg.get("tool_timeout_s", 1800.0)),
            open_timeout_s=tools_cfg.get("open_timeout_s", 600.0),
            episodes_per_worker=tools_cfg.get("episodes_per_worker"),
            max_open_retries=int(agent_cfg.get("max_infra_retries", 3)),
            retry_backoff_s=float(agent_cfg.get("infra_retry_backoff_s", 5.0)),
            failover_cooldown_s=float(tools_cfg.get("failover_cooldown_s", 15.0)),
            rank=int(self._rank),
        )
        self._model_http: httpx.AsyncClient | None = None

    def _get_compaction(self):
        if self._compaction is None and self._compaction_raw is not False:
            self._compaction = _build_compaction_config(self._compaction_raw)
        return self._compaction

    def _get_model_http(self) -> httpx.AsyncClient:
        if self._model_http is None:
            self._model_http = httpx.AsyncClient(
                timeout=httpx.Timeout(self._model_timeout_s, connect=30.0),
                limits=httpx.Limits(
                    max_connections=256,
                    max_keepalive_connections=128,
                ),
                trust_env=False,
            )
        return self._model_http

    def _resolve_simulator(
        self, task: dict[str, Any]
    ) -> tuple[str, tuple[str, ...], dict[str, Any]]:
        environment = str(task.get("environment") or "")
        spec = self._simulators.get(environment)
        if spec is None and not environment and len(self._simulators) == 1:
            spec = next(iter(self._simulators.values()))
            environment = spec.name
        endpoints = spec.endpoints if spec is not None else self._default_endpoints
        if not endpoints:
            raise ValueError(
                f"No RPent simulator endpoint configured for environment={environment!r}"
            )
        open_options: dict[str, Any] = {
            "max_episode_steps": (
                spec.max_episode_steps
                if spec is not None and spec.max_episode_steps is not None
                else self._default_max_episode_steps
            ),
            "max_parallel_read_calls": self._max_parallel_read_calls,
            "reasoning": self._thinking_enabled,
            "include_jaw_mm": self._include_jaw_mm,
        }
        max_actions = (
            spec.max_actions_per_call
            if spec is not None and spec.max_actions_per_call is not None
            else self._default_max_actions
        )
        if max_actions is not None:
            open_options["max_actions_per_call"] = int(max_actions)
        image_size = (
            spec.image_size
            if spec is not None and spec.image_size is not None
            else self._default_image_size
        )
        if image_size is not None:
            open_options["image_size"] = int(image_size)
        return environment, endpoints, open_options

    async def run_agentloop_rollout_continuously(
        self, input_channel, output_channel, agent_metric_channel
    ):
        try:
            return await super().run_agentloop_rollout_continuously(
                input_channel, output_channel, agent_metric_channel
            )
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        await self._pool.aclose()
        http = self._model_http
        self._model_http = None
        if http is not None:
            await http.aclose()

    async def run_session_trajectory(
        self, binding: SessionBinding, input_ids: list[int], answer: str
    ) -> tuple[None, dict[str, Any], float]:
        """Run one RPent episode via ``rpent.r1.agent.run_r1_session``."""
        del input_ids
        from rpent.r1.agent import R1ModelError, run_r1_session
        from rpent.r1.client import EpisodeError
        from rpent.r1.episode import Episode

        task = episode_task(answer)
        environment, endpoints, open_options = self._resolve_simulator(task)
        max_turns = self._max_turns_per_env.get(environment, self._max_turns)
        deadline = time.monotonic() + self._episode_timeout_s

        base_url = self.session_proxy.session_base_url(
            binding.group_id, binding.session_id
        )
        model_client = AsyncOpenAI(
            base_url=base_url,
            api_key="rlinf",
            max_retries=0,
            http_client=self._get_model_http(),
        )

        try:
            async with self._pool.open_episode(
                endpoints,
                task,
                group_id=binding.group_id,
                **open_options,
            ) as opened:
                episode = Episode(
                    opened.client,
                    opened.endpoint,
                    opened.opening,
                    opened.images,
                    compaction=self._get_compaction(),
                    max_output_retries=self._max_output_retries,
                    max_parallel_read_calls=self._max_parallel_read_calls,
                    enforce_seen_views=self._enforce_seen_views,
                )
                result = await run_r1_session(
                    episode=episode,
                    model_client=model_client,
                    max_turns=max_turns,
                    max_tokens=self._max_tokens,
                    reasoning_effort=self._reasoning_effort,
                    preserve_finish_reason=True,
                    budget_exhausted=lambda: time.monotonic() >= deadline,
                )
        except EpisodeError as exc:
            raise GroupDiscarded(reason=f"rpent_{exc.kind}") from exc
        except R1ModelError as exc:
            suffix = f"http_{exc.status_code}" if exc.status_code else "model_error"
            raise GroupDiscarded(reason=f"rpent_{suffix}") from exc

        reason = str(result.stop_reason or episode.reason or "request_limit")
        if episode.turns == 0 or reason in _DISCARD_REASONS:
            raise GroupDiscarded(reason=f"rpent_{reason}")

        stats = result.stats or {}
        turn_lengths = stats.get("response_lengths") or []
        scores = score_rpent_episode(
            environment=environment,
            reason=reason,
            native_success=bool(episode.success),
            outcome=episode.outcome,
            progress_score=episode.progress,
            turn_response_lengths=turn_lengths,
            process_reward_envs=self._process_reward_envs,
            process_reward_cap=self._process_reward_cap,
            length_penalty_soft_tokens=self._length_penalty_soft_tokens,
            length_penalty_max_tokens=self._length_penalty_max_tokens,
            length_penalty_coef=self._length_penalty_coef,
            truncation_penalty=self._truncation_penalty,
            protocol_penalty=self._protocol_penalty,
        )

        last_turn = episode.turns - 1
        kept_lens = (
            {last_turn: 0}
            if self._mask_truncated_turn and scores["response_truncated"]
            else {}
        )
        invalid_turn_indices = [
            int(idx) for idx in stats.get("invalid_turn_indices", ())
        ]
        defer_close = self._mask_invalid_tool_turns and bool(invalid_turn_indices)
        close_fields: dict[str, Any] = {
            "kept_lens": kept_lens,
            "is_end": {last_turn: not scores["response_truncated"]},
            "extra_fields_train": {"idx_to_sub_traj": [0] * episode.turns},
            "sampling_score": scores["sampling_score"],
            "rpent_metrics": {
                "environment": environment,
                "success": scores["success"],
                "reward": scores["reward"],
                "task_reward": scores["task_reward"],
                "progress_score": scores["progress_score"],
                "response_truncated": scores["response_truncated"],
                "protocol_failed": scores["protocol_failed"],
                "length_penalty_phi": scores["length_penalty_phi"],
                "turns": episode.turns,
                "invalid_tool_turns": len(invalid_turn_indices) or len(episode.errors),
                "invalid_tool_turns_masked_pos": 0,
                "invalid_tool_turns_kept_neg": 0,
                "parallel_read_turns": int(stats.get("parallel_read_turns", 0)),
                "parallel_read_calls_total": int(
                    stats.get("parallel_read_calls_total", 0)
                ),
            },
        }
        if defer_close:
            close_fields["defer_close"] = True
            close_fields["rpent_invalid_turn_indices"] = invalid_turn_indices
        return None, close_fields, float(scores["reward"])

    def prepare_session_group_close(
        self,
        trajectories: list[tuple[SessionBinding, Any, dict[str, Any], float, bool]],
        answer: Any,
    ) -> None:
        """Mask invalid tool turns on non-negative-advantage trajectories."""
        del answer
        if not self._mask_invalid_tool_turns or len(trajectories) <= 1:
            return
        rewards = [float(r) for _, _, _, r, _ in trajectories]
        mean_r = sum(rewards) / len(rewards)
        for _, _, close_fields, reward, already_closed in trajectories:
            inv_indices = close_fields.get("rpent_invalid_turn_indices") or ()
            if not inv_indices:
                continue
            metrics = close_fields.get("rpent_metrics")
            if float(reward) >= mean_r - 1e-12:
                if not already_closed:
                    kept_lens = close_fields.setdefault("kept_lens", {})
                    for turn_idx in inv_indices:
                        kept_lens[int(turn_idx)] = 0
                if metrics is not None:
                    metrics["invalid_tool_turns_masked_pos"] = len(inv_indices)
                    metrics["invalid_tool_turns_kept_neg"] = 0
            elif metrics is not None:
                metrics["invalid_tool_turns_masked_pos"] = 0
                metrics["invalid_tool_turns_kept_neg"] = len(inv_indices)

    def get_session_group_metrics(
        self, close_fields: list[dict[str, Any]], rewards: list[float], answer: Any
    ) -> dict[str, Any]:
        """Aggregate global and per-environment RPent episode metrics for logging."""
        del rewards, answer
        records = [cf["rpent_metrics"] for cf in close_fields if "rpent_metrics" in cf]
        if not records:
            return {}
        n = len(records)
        total_turns = sum(int(r["turns"]) for r in records)
        metrics: dict[str, Any] = {
            "__mean__/rpent/success_rate": (
                sum(float(bool(r["success"])) for r in records),
                n,
            ),
            "__mean__/rpent/mean_reward": (
                sum(float(r["reward"]) for r in records),
                n,
            ),
            "__mean__/rpent/task_reward": (
                sum(float(r["task_reward"]) for r in records),
                n,
            ),
            "__mean__/rpent/turns": (total_turns, n),
            "__mean__/rpent/response_truncated_rate": (
                sum(int(bool(r["response_truncated"])) for r in records),
                n,
            ),
            "__mean__/rpent/protocol_error_rate": (
                sum(int(bool(r["protocol_failed"])) for r in records),
                n,
            ),
            "__mean__/rpent/invalid_tool_episode_rate": (
                sum(int(int(r["invalid_tool_turns"]) > 0) for r in records),
                n,
            ),
            "__sum__/rpent/invalid_tool_turns": sum(
                int(r["invalid_tool_turns"]) for r in records
            ),
            "__sum__/rpent/invalid_tool_turns_masked_pos": sum(
                int(r.get("invalid_tool_turns_masked_pos", 0)) for r in records
            ),
            "__sum__/rpent/invalid_tool_turns_kept_neg": sum(
                int(r.get("invalid_tool_turns_kept_neg", 0)) for r in records
            ),
            "__mean__/rpent/length_penalty_phi": (
                sum(float(r["length_penalty_phi"]) for r in records),
                n,
            ),
            "__mean__/rpent/parallel_read_turn_rate": (
                (
                    sum(int(r["parallel_read_turns"]) for r in records),
                    total_turns,
                )
                if total_turns > 0
                else (0, 1)
            ),
            "__mean__/rpent/parallel_read_calls_per_episode": (
                sum(int(r["parallel_read_calls_total"]) for r in records),
                n,
            ),
        }
        envs = sorted({str(r["environment"]) for r in records if r.get("environment")})
        for env in envs:
            env_recs = [r for r in records if r.get("environment") == env]
            n_env = len(env_recs)
            metrics[f"__mean__/rpent/{env}/success_rate"] = (
                sum(float(bool(r["success"])) for r in env_recs),
                n_env,
            )
            metrics[f"__mean__/rpent/{env}/mean_reward"] = (
                sum(float(r["reward"]) for r in env_recs),
                n_env,
            )
            metrics[f"__mean__/rpent/{env}/response_truncated_rate"] = (
                sum(int(bool(r["response_truncated"])) for r in env_recs),
                n_env,
            )
            metrics[f"__mean__/rpent/{env}/protocol_error_rate"] = (
                sum(int(bool(r["protocol_failed"])) for r in env_recs),
                n_env,
            )
            if env in self._process_reward_envs:
                metrics[f"__mean__/rpent/{env}/progress_score"] = (
                    sum(float(r["progress_score"]) for r in env_recs),
                    n_env,
                )
        return metrics

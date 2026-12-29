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

"""Multi-turn RUA white-box agent loop driving SessionServer & EnvServer."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf

from rlinf.agents.rua.env_client import (
    RuaEnvRouter,
    RuaEpisodeSession,
    resolve_rua_envs_cfg,
)
from rlinf.agents.rua.protocol import (
    DEFAULT_REASONING_EFFORT,
    LIBERO_CAMERAS,
    QUERY_TOOLS,
    InvalidAction,
    build_tool_reply_content,
    build_user_content,
    cameras_for_embodiment,
    chat_template_kwargs,
    parse_command,
    system_prompt,
)
from rlinf.data.multimodal_episode import render_incremental_user_delta
from rlinf.scheduler import RPCError, TransportError
from rlinf.utils.http_client import HTTPStatusError
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.agent.agent_loop import (
    GroupDiscarded,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
    SessionBinding,
)
from rlinf.workers.rollout.session_server.proxy import SessionDiscardedError

try:
    from aiohttp import ClientError as _AiohttpClientError
except ImportError:
    _AiohttpClientError = ()  # type: ignore[assignment]


class _EpisodeTimingStats:
    """Rolling per-env wall-clock breakdown of finished RUA episodes.

    Splits each turn into LLM generation, environment step wall time and the
    simulator-reported compute inside it; the remainder of the env step is
    group-barrier wait (slowest sibling trajectory) plus RPC/encode overhead.
    """

    def __init__(self, log_every: int = 16) -> None:
        self._log_every = max(1, int(log_every))
        self._acc: dict[str, dict[str, float]] = {}

    def add(
        self,
        bucket: str,
        *,
        open_s: float,
        gen_s: float,
        env_s: float,
        sim_s: float,
        turns: int,
        success: bool = False,
        progress: float = 0.0,
    ) -> Optional[str]:
        acc = self._acc.setdefault(
            bucket,
            dict.fromkeys(
                ("open_s", "gen_s", "env_s", "sim_s", "turns", "succ", "prog", "n"),
                0.0,
            ),
        )
        acc["open_s"] += open_s
        acc["gen_s"] += gen_s
        acc["env_s"] += env_s
        acc["sim_s"] += sim_s
        acc["turns"] += turns
        acc["succ"] += 1.0 if success else 0.0
        acc["prog"] += float(progress)
        acc["n"] += 1
        if acc["n"] < self._log_every:
            return None
        n, t = acc["n"], max(acc["turns"], 1.0)
        msg = (
            f"[episode_timing] {bucket}: episodes={int(n)} "
            f"succ={acc['succ'] / n:.3f} prog={acc['prog'] / n:.3f} "
            f"turns/ep={acc['turns'] / n:.1f} open/ep={acc['open_s'] / n:.1f}s "
            f"episode={(acc['open_s'] + acc['gen_s'] + acc['env_s']) / n:.0f}s | per turn: "
            f"gen={acc['gen_s'] / t:.2f}s env={acc['env_s'] / t:.2f}s "
            f"sim={acc['sim_s'] / t:.2f}s "
            f"barrier+rpc={(acc['env_s'] - acc['sim_s']) / t:.2f}s"
        )
        self._acc[bucket] = dict.fromkeys(acc, 0.0)
        return msg


def _sum_timing(timing: Any) -> float:
    if not isinstance(timing, dict):
        return 0.0
    if isinstance(timing.get("total_s"), (int, float)):
        total = float(timing["total_s"])
        enc = timing.get("encode_s")
        if isinstance(enc, (int, float)):
            total += float(enc)
        return total
    total = 0.0
    for key, value in timing.items():
        if key != "total_s" and isinstance(value, (int, float)):
            total += float(value)
    return total


_TRANSIENT_GENERATE_ERRORS: tuple[type[BaseException], ...] = (
    (asyncio.TimeoutError, TimeoutError, OSError, _AiohttpClientError)
    if _AiohttpClientError
    else (asyncio.TimeoutError, TimeoutError, OSError)
)


def compute_length_penalized_success_reward(
    gen_tokens: int,
    *,
    alpha: float = 0.0,
    target_tokens: int = 12000,
    cap_tokens: int = 60000,
) -> float:
    """Apply a bounded linear length penalty to a successful episode's reward.

    Failed episodes must never call this function (they stay strictly at ``0.0``
    so all-fail groups keep zero variance for ``reject_equal_reward``).
    """
    eff_alpha = float(alpha)
    if eff_alpha <= 0.0:
        return 1.0
    if eff_alpha >= 1.0:
        raise ValueError(f"length_penalty_alpha must be in [0, 1), got {eff_alpha}")
    span = max(float(cap_tokens) - float(target_tokens), 1.0)
    excess = min(max((float(gen_tokens) - float(target_tokens)) / span, 0.0), 1.0)
    return float(1.0 - eff_alpha * excess)


class RuaAgentLoopWorker(MultiAgentLoopWorker):
    """Async multi-turn RUA white-box agent loop on SessionServer + EnvServer.

    Each trajectory runs independently as an asyncio task:
    1. Acquires a stateful episode allocation directly from the target
       environment's ``EnvServer`` via :class:`RuaEnvRouter` (HTTP /
       zero-pickle ``EnvClient`` transport).
    2. Loops turn-by-turn, sending only incremental delta text, pre-tokenized
       ``input_ids`` (Token-In-Token-Out), and new turn camera frames to
       ``SessionServerWorker``.
    3. Parses the returned JSON tool command and invokes ``ep.query()`` or
       ``ep.step()``.
    4. Always releases the ``EnvClient`` allocation in ``finally`` (including
       on ``GroupDiscarded`` or cancellation) and returns ``(None,
       close_fields, reward)`` to ``MultiAgentLoopWorker._run_session_server_group``.
    """

    # Class-level defaults preserve compatibility with tests using __new__.
    _embodiment: str = "libero"
    _cameras: tuple[str, ...] = LIBERO_CAMERAS
    _group_size: int = 1
    _env_router: Optional[RuaEnvRouter] = None
    _episode_timing: Optional[_EpisodeTimingStats] = None
    _env_tool_options: dict[str, dict[str, bool]] = {}
    _enable_depth_tools: bool = True
    _enable_zoom_crop: bool = False
    _overlay_coord_ruler: bool = True
    _max_query_turns_per_action: int = 3
    _max_query_turns_per_episode: int = 16
    _max_format_errors_per_episode: int = 2
    _length_penalty_alpha: float = 0.0
    _length_target_tokens: int = 12000
    _length_cap_tokens: int = 60000
    _dense_reward_weight: float = 0.0
    _max_seq_length: Optional[int] = None

    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
    ) -> None:
        super().__init__(cfg, placement)
        model_cfg = cfg.rollout.model
        agentloop_cfg = cfg.agentloop

        self._model_path = str(model_cfg.model_path)
        self._trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
        self._embodiment = str(model_cfg.get("embodiment", "libero")).lower()
        self._cameras = cameras_for_embodiment(self._embodiment)
        self._group_size = int(cfg.algorithm.get("group_size", 1))
        self._reasoning_effort = str(
            model_cfg.get("reasoning_effort", DEFAULT_REASONING_EFFORT)
        )
        self._template_kwargs = chat_template_kwargs(self._reasoning_effort)
        self._response_budget = int(
            agentloop_cfg.get(
                "response_budget",
                model_cfg.get(
                    "response_budget",
                    cfg.algorithm.sampling_params.get("max_new_tokens", 160_000),
                ),
            )
        )
        raw_max_turns = agentloop_cfg.get("max_turns", None)
        self._max_turns: Optional[int] = (
            int(raw_max_turns)
            if raw_max_turns is not None and int(raw_max_turns) > 0
            else None
        )
        raw_max_turn_tokens = agentloop_cfg.get("max_turn_new_tokens", None)
        self._max_turn_new_tokens: Optional[int] = (
            int(raw_max_turn_tokens)
            if raw_max_turn_tokens is not None and int(raw_max_turn_tokens) > 0
            else None
        )
        self._tokens_per_image_estimate = int(
            agentloop_cfg.get("tokens_per_image_estimate", 256)
        )
        raw_seq_length = (
            cfg.get("runner", {}).get("seq_length", None)
            if cfg.get("runner", None) is not None
            else None
        )
        self._max_seq_length: Optional[int] = (
            int(raw_seq_length)
            if raw_seq_length is not None and int(raw_seq_length) > 0
            else None
        )

        embodied_cfg = (
            cfg.get("tools", {}).get("embodied_env", {})
            if cfg.get("tools", None) is not None
            else {}
        )
        self._enable_depth_tools = bool(embodied_cfg.get("enable_depth_tools", True))
        self._enable_zoom_crop = bool(embodied_cfg.get("enable_zoom_crop", False))
        self._overlay_coord_ruler = bool(embodied_cfg.get("overlay_coord_ruler", True))

        # Per-environment tool flags and EnvServer endpoints.
        resolved_envs = resolve_rua_envs_cfg(cfg)
        self._env_tool_options = {
            name: {
                "enable_depth_tools": bool(
                    entry["env_cfg"].get("enable_depth_tools", self._enable_depth_tools)
                ),
                "enable_zoom_crop": bool(
                    entry["env_cfg"].get("enable_zoom_crop", self._enable_zoom_crop)
                ),
                "overlay_coord_ruler": bool(
                    entry["env_cfg"].get(
                        "overlay_coord_ruler", self._overlay_coord_ruler
                    )
                ),
            }
            for name, entry in resolved_envs.items()
        }
        raw_endpoints = OmegaConf.select(cfg, "agentloop.env_endpoints", default=None)
        endpoints: dict[str, str] = {}
        if raw_endpoints is not None:
            endpoints.update(
                {
                    str(k): str(v)
                    for k, v in OmegaConf.to_container(
                        raw_endpoints, resolve=True
                    ).items()
                    if v
                }
            )
        for name, entry in resolved_envs.items():
            if name not in endpoints and entry.get("endpoint"):
                endpoints[name] = str(entry["endpoint"])
        env_request_timeout_s = float(agentloop_cfg.get("env_request_timeout_s", 600.0))
        self._episode_timing = _EpisodeTimingStats(
            int(agentloop_cfg.get("episode_timing_log_every", 16))
        )
        self._env_router = RuaEnvRouter(
            endpoints,
            timeout_s=env_request_timeout_s,
            wait_timeout_s=env_request_timeout_s,
        )

        self._max_query_turns_per_action = int(
            agentloop_cfg.get("max_query_turns_per_action", 3)
        )
        self._max_query_turns_per_episode = int(
            agentloop_cfg.get("max_query_turns_per_episode", 16)
        )
        self._max_format_errors_per_episode = int(
            agentloop_cfg.get("max_format_errors_per_episode", 2)
        )
        self._length_penalty_alpha = float(
            agentloop_cfg.get(
                "length_penalty_alpha",
                embodied_cfg.get("length_penalty_alpha", 0.0),
            )
        )
        self._length_target_tokens = int(
            agentloop_cfg.get(
                "length_target_tokens",
                embodied_cfg.get("length_target_tokens", 12000),
            )
        )
        self._length_cap_tokens = int(
            agentloop_cfg.get(
                "length_cap_tokens",
                embodied_cfg.get("length_cap_tokens", 60000),
            )
        )
        self._dense_reward_weight = float(agentloop_cfg.get("dense_reward_weight", 0.0))
        if self._dense_reward_weight < 0.0:
            raise ValueError(
                f"agentloop.dense_reward_weight must be >= 0, got "
                f"{self._dense_reward_weight}"
            )
        max_dense_weight = 1.0 - self._length_penalty_alpha
        if self._dense_reward_weight >= max_dense_weight:
            raise ValueError(
                f"agentloop.dense_reward_weight ({self._dense_reward_weight}) "
                f"must be strictly less than 1 - length_penalty_alpha "
                f"({max_dense_weight:.3f}) so partial progress never outscores "
                "a full episode success."
            )
        self._processor: Any = None

    def _processor_or_load(self) -> Any:
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                self._model_path,
                trust_remote_code=self._trust_remote_code,
            )
        return self._processor

    def _tool_flags_for(self, env_name: str) -> tuple[bool, bool, bool]:
        opts = self._env_tool_options.get(env_name)
        if opts is None:
            return (
                self._enable_depth_tools,
                self._enable_zoom_crop,
                self._overlay_coord_ruler,
            )
        return (
            bool(opts.get("enable_depth_tools", self._enable_depth_tools)),
            bool(opts.get("enable_zoom_crop", self._enable_zoom_crop)),
            bool(opts.get("overlay_coord_ruler", self._overlay_coord_ruler)),
        )

    def _estimate_obs_tokens(self, delta_text: str, num_images: int) -> int:
        token_ids = self.tokenizer.encode(delta_text, add_special_tokens=False)
        return len(token_ids) + num_images * self._tokens_per_image_estimate

    def _encode_turn_delta(self, delta_text: str, *, turn_index: int) -> list[int]:
        """Encode one incremental turn's ``delta_text`` for TITO forwarding."""
        tokenizer = self._processor_or_load().tokenizer or self.tokenizer
        return list(tokenizer.encode(delta_text, add_special_tokens=(turn_index == 0)))

    def _render_turn_delta(
        self,
        *,
        turn_index: int,
        instruction: str,
        state: Optional[dict[str, dict[str, float]]],
        image_data: Optional[list[str]],
        last_output_ended_with_eos: bool,
        feedback: Optional[dict[str, Any]] = None,
        budget_left_pct: Optional[int] = None,
        tool_reply_payload: Optional[dict[str, Any]] = None,
        embodiment: Optional[str] = None,
        cameras: Optional[tuple[str, ...]] = None,
        enable_depth_tools: Optional[bool] = None,
        enable_zoom_crop: Optional[bool] = None,
        overlay_coord_ruler: Optional[bool] = None,
    ) -> str:
        processor = self._processor_or_load()
        eff_embodiment = (
            self._embodiment if embodiment is None else str(embodiment).strip().lower()
        )
        eff_cameras = self._cameras if cameras is None else tuple(cameras)
        eff_depth = (
            self._enable_depth_tools
            if enable_depth_tools is None
            else bool(enable_depth_tools)
        )
        eff_zoom = (
            self._enable_zoom_crop
            if enable_zoom_crop is None
            else bool(enable_zoom_crop)
        )
        eff_ruler = (
            self._overlay_coord_ruler
            if overlay_coord_ruler is None
            else bool(overlay_coord_ruler)
        )
        if tool_reply_payload is not None:
            user_content = build_tool_reply_content(tool_reply_payload, image_data)
        else:
            assert state is not None and image_data is not None
            user_content = build_user_content(
                state,
                image_data,
                eff_cameras,
                feedback=feedback,
                budget_left_pct=budget_left_pct,
            )
        sys_txt = system_prompt(
            instruction,
            enable_depth_tools=eff_depth,
            enable_zoom_crop=eff_zoom,
            overlay_coord_ruler=eff_ruler,
            embodiment=eff_embodiment,
        )

        user_msg = {"role": "user", "content": user_content}
        if turn_index == 0:
            messages = [
                {"role": "system", "content": sys_txt},
                user_msg,
            ]
            return processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **self._template_kwargs,
            )
        delta_full, delta_no_eos = render_incremental_user_delta(
            processor, user_msg, self._template_kwargs
        )
        return delta_no_eos if last_output_ended_with_eos else delta_full

    async def run_one_query(self, prompt_ids: list[int], answer: str) -> Any:
        del prompt_ids, answer
        raise NotImplementedError(
            "RuaAgentLoopWorker requires session_server.enable=True "
            "and runs trajectories through run_session_trajectory()."
        )

    async def run_session_trajectory(
        self, binding: SessionBinding, input_ids: list[int], answer: str
    ) -> tuple[Optional[MultiAgentLoopOutput], dict[str, Any], float]:
        """Run one RUA white-box episode against SessionServer & EnvServer."""
        del input_ids
        assert self.session_proxy is not None, (
            "RuaAgentLoopWorker requires an active session_proxy"
        )
        assert self._env_router is not None, (
            "RuaAgentLoopWorker requires an initialized _env_router"
        )
        spec = json.loads(answer) if isinstance(answer, str) else dict(answer)
        episode_embodiment = (
            str(spec.get("embodiment", self._embodiment)).strip().lower()
        )
        env_name = str(spec.get("env_name") or episode_embodiment).strip().lower()
        enable_depth, enable_zoom, overlay_ruler = self._tool_flags_for(env_name)
        eos_id = self.tokenizer.eos_token_id

        ep: Optional[RuaEpisodeSession] = None
        kept_lens: dict[int, int] = {}
        is_end: dict[int, bool] = {}
        reward = 0.0
        episode_success = False
        best_progress_score = 0.0
        query_turns = 0
        consec_queries = 0
        format_errors = 0
        open_s = gen_s = env_s = sim_s = 0.0
        env_turns = 0

        try:
            try:
                t_open = time.monotonic()
                ep = await self._env_router.open_episode(
                    env_name,
                    spec,
                    group_id=int(binding.group_id),
                    group_size=self._group_size,
                )
                open_s = time.monotonic() - t_open
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                exc_desc = (
                    f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                )
                self.log_warning(
                    f"Discarding {env_name} group {binding.group_id} "
                    f"(traj {binding.traj_index}) during env_session_start: {exc!r}"
                )
                raise GroupDiscarded(f"env_session_start_failed: {exc_desc}") from exc

            obs = ep.initial_obs
            episode_embodiment = ep.embodiment or episode_embodiment
            if obs.get("cameras"):
                episode_cameras = tuple(str(c) for c in obs["cameras"])
            elif "embodiment" in spec:
                episode_cameras = cameras_for_embodiment(episode_embodiment)
            else:
                episode_cameras = self._cameras

            instruction = str(obs.get("instruction") or spec.get("instruction", ""))
            state: Optional[dict[str, dict[str, float]]] = obs["state"]
            image_data: Optional[list[str]] = list(obs["image_data"])
            feedback: Optional[dict[str, Any]] = None
            budget_left_pct: Optional[int] = obs.get("budget_left_pct", 100)
            tool_reply_payload: Optional[dict[str, Any]] = None
            remaining_budget = self._response_budget
            turn0_prompt_tokens: Optional[int] = None
            last_ended_with_eos = False
            turn_index = 0
            done = bool(obs.get("done", False))

            while not done and (
                self._max_turns is None or turn_index < self._max_turns
            ):
                delta_text = self._render_turn_delta(
                    turn_index=turn_index,
                    instruction=instruction,
                    state=state,
                    image_data=image_data,
                    last_output_ended_with_eos=last_ended_with_eos,
                    feedback=feedback,
                    budget_left_pct=budget_left_pct,
                    tool_reply_payload=tool_reply_payload,
                    embodiment=episode_embodiment,
                    cameras=episode_cameras,
                    enable_depth_tools=enable_depth,
                    enable_zoom_crop=enable_zoom,
                    overlay_coord_ruler=overlay_ruler,
                )
                delta_input_ids = self._encode_turn_delta(
                    delta_text, turn_index=turn_index
                )
                num_turn_images = len(image_data) if image_data else 0
                obs_tokens_est = (
                    len(delta_input_ids)
                    + num_turn_images * self._tokens_per_image_estimate
                )
                if turn_index > 0:
                    if obs_tokens_est >= remaining_budget:
                        break
                    remaining_budget -= obs_tokens_est

                if remaining_budget <= 0:
                    break

                turn_max_new_tokens = remaining_budget
                if turn_index == 0 and self._max_seq_length is not None:
                    seq_headroom = self._max_seq_length - obs_tokens_est
                    if seq_headroom <= 0:
                        break
                    turn_max_new_tokens = min(turn_max_new_tokens, seq_headroom)
                if self._max_turn_new_tokens is not None:
                    turn_max_new_tokens = min(
                        turn_max_new_tokens, self._max_turn_new_tokens
                    )

                try:
                    t_gen = time.monotonic()
                    gen_resp = await self.session_proxy.generate_multimodal(
                        binding.group_id,
                        binding.session_id,
                        text=delta_text,
                        image_data=image_data if image_data else None,
                        input_ids=delta_input_ids,
                        sampling_params={
                            "max_new_tokens": turn_max_new_tokens,
                            "skip_special_tokens": False,
                        },
                    )
                except SessionDiscardedError as exc:
                    raise GroupDiscarded(exc.reason) from exc
                except RPCError as exc:
                    if exc.status >= 500:
                        self.log_warning(
                            f"Discarding group {binding.group_id} "
                            f"(traj {binding.traj_index}, turn {turn_index}) after "
                            f"transient generate RPC HTTP {exc.status}: "
                            f"{str(exc)[:200]}"
                        )
                        raise GroupDiscarded(f"generate_http_{exc.status}") from exc
                    raise
                except HTTPStatusError as exc:
                    if exc.status >= 500:
                        self.log_warning(
                            f"Discarding group {binding.group_id} "
                            f"(traj {binding.traj_index}, turn {turn_index}) after "
                            f"transient generate HTTP {exc.status}: "
                            f"{str(exc.body)[:200]}"
                        )
                        raise GroupDiscarded(f"generate_http_{exc.status}") from exc
                    raise
                except TransportError as exc:
                    if exc.status is not None:
                        if exc.status >= 500:
                            self.log_warning(
                                f"Discarding group {binding.group_id} "
                                f"(traj {binding.traj_index}, turn {turn_index}) after "
                                f"transient generate transport HTTP {exc.status}: "
                                f"{str(exc)[:200]}"
                            )
                            raise GroupDiscarded(f"generate_http_{exc.status}") from exc
                        raise
                    self.log_warning(
                        f"Discarding group {binding.group_id} "
                        f"(traj {binding.traj_index}, turn {turn_index}) after "
                        f"transient generate transport error: {str(exc)[:200]}"
                    )
                    raise GroupDiscarded(
                        f"generate_transport_error_{type(exc).__name__}"
                    ) from exc
                except _TRANSIENT_GENERATE_ERRORS as exc:
                    self.log_warning(
                        f"Discarding group {binding.group_id} "
                        f"(traj {binding.traj_index}, turn {turn_index}) after "
                        f"transient generate transport/timeout error: {exc!r}"
                    )
                    raise GroupDiscarded(
                        f"generate_transport_error_{type(exc).__name__}"
                    ) from exc

                output_ids = list(gen_resp["output_ids"])
                gen_s += time.monotonic() - t_gen
                finish_reason = gen_resp.get("finish_reason") or {}
                kept_lens[turn_index] = len(output_ids)
                remaining_budget -= len(output_ids)
                raw_prompt_tokens = gen_resp.get("prompt_tokens")
                if (
                    isinstance(raw_prompt_tokens, (int, float))
                    and raw_prompt_tokens > 0
                ):
                    exact_prompt_tokens = int(raw_prompt_tokens)
                    if turn0_prompt_tokens is None:
                        turn0_prompt_tokens = exact_prompt_tokens
                    exact_total_tokens = exact_prompt_tokens + len(output_ids)
                    exact_since_turn0 = (
                        exact_prompt_tokens - turn0_prompt_tokens
                    ) + len(output_ids)
                    exact_remaining = self._response_budget - exact_since_turn0
                    if self._max_seq_length is not None:
                        exact_remaining = min(
                            exact_remaining,
                            self._max_seq_length - exact_total_tokens,
                        )
                    remaining_budget = exact_remaining
                if isinstance(eos_id, (list, tuple, set)):
                    last_ended_with_eos = bool(output_ids) and output_ids[-1] in eos_id
                else:
                    last_ended_with_eos = (
                        eos_id is not None
                        and bool(output_ids)
                        and output_ids[-1] == eos_id
                    )

                if remaining_budget <= 0 or finish_reason.get("type") == "length":
                    is_end[turn_index] = False
                    reward = 0.0
                    break

                parsed_text = (
                    self.tokenizer.decode(output_ids, skip_special_tokens=False)
                    if output_ids
                    else str(gen_resp.get("text") or "")
                )

                try:
                    cmd = parse_command(
                        parsed_text,
                        enable_depth_tools=enable_depth,
                        enable_zoom_crop=enable_zoom,
                        cameras=episode_cameras,
                        embodiment=episode_embodiment,
                    )
                except InvalidAction as exc:
                    format_errors += 1
                    if format_errors > self._max_format_errors_per_episode:
                        is_end[turn_index] = True
                        best_progress_score = 0.0
                        reward = 0.0
                        break
                    is_end[turn_index] = False
                    turn_index += 1
                    tool_reply_payload = {
                        "error": "invalid_tool_call",
                        "message": str(exc),
                    }
                    image_data = None
                    feedback = None
                    continue

                if cmd["tool"] in QUERY_TOOLS:
                    if (
                        consec_queries >= self._max_query_turns_per_action
                        or query_turns >= self._max_query_turns_per_episode
                    ):
                        tool_reply_payload = {
                            "error": "query_limit_reached",
                            "message": (
                                "Execute a physical action (move_to, move_delta, "
                                "or set_gripper) before querying again."
                            ),
                        }
                        image_data = None
                    else:
                        try:
                            q_res = await ep.query(cmd)
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            exc_desc = (
                                f"{type(exc).__name__}: {exc}"
                                if str(exc)
                                else type(exc).__name__
                            )
                            self.log_warning(
                                f"Discarding {env_name} group {binding.group_id} "
                                f"(traj {binding.traj_index}, turn {turn_index}) "
                                f"after env_query_failed: {exc!r}"
                            )
                            raise GroupDiscarded(
                                f"env_query_failed: {exc_desc}"
                            ) from exc
                        if "error" in q_res:
                            tool_reply_payload = {
                                "error": f"{cmd['tool']}_failed",
                                "message": str(q_res["error"]),
                            }
                            image_data = None
                        else:
                            tool_reply_payload = q_res["payload"]
                            q_imgs = q_res.get("image_data")
                            image_data = list(q_imgs) if q_imgs else None
                        query_turns += 1
                        consec_queries += 1
                    is_end[turn_index] = False
                    turn_index += 1
                    feedback = None
                    continue

                consec_queries = 0
                try:
                    t_env = time.monotonic()
                    step_result = await ep.step(cmd)
                    env_s += time.monotonic() - t_env
                    sim_s += _sum_timing(step_result.get("timing"))
                    env_turns += 1
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    exc_desc = (
                        f"{type(exc).__name__}: {exc}"
                        if str(exc)
                        else type(exc).__name__
                    )
                    self.log_warning(
                        f"Discarding {env_name} group {binding.group_id} "
                        f"(traj {binding.traj_index}, turn {turn_index}) "
                        f"after env_step_failed: {exc!r}"
                    )
                    raise GroupDiscarded(f"env_step_failed: {exc_desc}") from exc

                if step_result.get("env_end_reason") == "unstable":
                    self.log_warning(
                        f"Discarding {env_name} group {binding.group_id} "
                        f"(traj {binding.traj_index}, turn {turn_index}) "
                        "after env_unstable."
                    )
                    raise GroupDiscarded("env_unstable")

                done = bool(step_result["done"])
                episode_success = bool(
                    step_result.get("success", float(step_result["reward"]) > 0.0)
                )
                step_progress = step_result.get("progress_score")
                if step_progress is not None:
                    best_progress_score = max(
                        best_progress_score,
                        min(max(float(step_progress), 0.0), 1.0),
                    )
                reward = float(step_result["reward"])
                is_end[turn_index] = done
                turn_index += 1
                if not done:
                    state = step_result["state"]
                    feedback = step_result.get("feedback")
                    budget_left_pct = step_result.get("budget_left_pct")
                    image_data = list(step_result["image_data"])
                    tool_reply_payload = None
        finally:
            if ep is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(ep.close()), timeout=30.0)
                except Exception as exc:
                    self.log_warning(
                        f"Closing {env_name} episode for session {binding.session_id} "
                        f"failed: {exc!r}"
                    )

        if not kept_lens:
            raise GroupDiscarded("rua_episode_zero_turns")

        timing_bucket = (
            f"{env_name}/{spec['task_name']}"
            if env_name == "robodojo" and spec.get("task_name")
            else env_name
        )
        timing_msg = (
            self._episode_timing.add(
                timing_bucket,
                open_s=open_s,
                gen_s=gen_s,
                env_s=env_s,
                sim_s=sim_s,
                turns=env_turns,
                success=episode_success,
                progress=1.0 if episode_success else float(best_progress_score),
            )
            if self._episode_timing is not None
            else None
        )
        if timing_msg is not None:
            self.log_info(timing_msg)

        gen_tokens = sum(int(v) for v in kept_lens.values())
        close_fields: dict[str, Any] = {"kept_lens": kept_lens, "is_end": is_end}
        is_robodojo = (
            1.0 if str(episode_embodiment).strip().lower() == "robodojo" else 0.0
        )
        extra_fields_train: dict[str, list[float]] = {
            "episode_success": [1.0 if episode_success else 0.0],
            "progress_score": [1.0 if episode_success else float(best_progress_score)],
            "gen_tokens": [float(gen_tokens)],
            "query_turns": [float(query_turns)],
            "format_errors": [float(format_errors)],
            "is_robodojo": [is_robodojo],
        }
        if episode_success:
            reward = compute_length_penalized_success_reward(
                gen_tokens,
                alpha=self._length_penalty_alpha,
                target_tokens=self._length_target_tokens,
                cap_tokens=self._length_cap_tokens,
            )
        elif self._dense_reward_weight > 0.0 and best_progress_score > 0.0:
            reward = float(best_progress_score * self._dense_reward_weight)
        else:
            reward = 0.0
        close_fields["extra_fields_train"] = extra_fields_train

        return None, close_fields, float(reward)

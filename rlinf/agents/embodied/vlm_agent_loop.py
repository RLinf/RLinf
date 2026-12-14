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

"""Multi-turn embodied VLM-as-Policy agent loop driving SessionServer."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional
from uuid import uuid4

from omegaconf import DictConfig

from rlinf.agents.embodied.env_tool_worker import EmbodiedEnvToolWorker
from rlinf.agents.embodied.protocol import (
    DEFAULT_REASONING_EFFORT,
    LIBERO_SCHEMA,
    PROTOCOL_VERSIONS,
    ROBODOJO_SCHEMA,
    V2_QUERY_TOOLS,
    InvalidAction,
    build_user_content,
    build_v2_tool_reply_content,
    build_v2_user_content,
    cameras_for_schema,
    chat_template_kwargs,
    parse_action,
    parse_v2_command,
    system_prompt,
    system_prompt_v2,
)
from rlinf.agents.tool_call.schema import ToolChannelRequest, ToolChannelResponse
from rlinf.data.multimodal_episode import render_incremental_user_delta
from rlinf.envs.sim.libero.milestone_verifier import compute_milestone_episode_reward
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


class EmbodiedVLMAgentLoopWorker(MultiAgentLoopWorker):
    """Async multi-turn VLM-as-Policy agent loop on top of SessionServer.

    Each trajectory runs independently as an asyncio task:
    1. Opens a stateful simulator session on ``EmbodiedEnvToolWorker``.
    2. Loops turn-by-turn, sending only the incremental delta text, its
       pre-tokenized ``input_ids`` (for Token-In-Token-Out stateless forwarding
       without prior-turn re-tokenization), and the new turn's PNG camera
       images (or ``None`` for text-only query tool replies) to
       ``SessionServerWorker``.
    3. Parses the returned action/tool command (PEAR v1 JSON or embodied v2
       unified JSON tool-dispatch) and steps or queries the simulator.
    4. Always closes the simulator session in ``finally`` (including on
       ``GroupDiscarded`` or cancellation) and returns ``(None, close_fields,
       reward)`` so ``MultiAgentLoopWorker._run_session_server_group`` closes
       the session and reports the episode reward.
    """

    # Class-level defaults preserve compatibility with tests using __new__.
    _protocol_version: str = "pear_v1"
    _enable_depth_tools: bool = False
    _enable_zoom_crop: bool = False
    _overlay_coord_ruler: bool = False
    _max_query_turns_per_action: int = 3
    _max_query_turns_per_episode: int = 16
    _max_format_errors_per_episode: int = 2
    _length_penalty_alpha: float = 0.0
    _length_target_tokens: int = 12000
    _length_cap_tokens: int = 60000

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
        self._schema = (
            ROBODOJO_SCHEMA if self._embodiment == "robodojo" else LIBERO_SCHEMA
        )
        self._cameras = cameras_for_schema(self._schema)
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
        embodied_cfg = (
            cfg.get("tools", {}).get("embodied_env", {})
            if cfg.get("tools", None) is not None
            else {}
        )
        self._enable_milestone_verifier = bool(
            embodied_cfg.get("enable_milestone_verifier", False)
        )
        self._grasp_reward = float(embodied_cfg.get("grasp_reward", 0.2))
        self._lift_reward = float(embodied_cfg.get("lift_reward", 0.4))
        self._efficiency_alpha = float(embodied_cfg.get("efficiency_alpha", 0.05))
        self._efficiency_budget_turns = int(
            embodied_cfg.get("efficiency_budget_turns", 64)
        )
        self._protocol_version = str(
            embodied_cfg.get("protocol_version", "pear_v1")
        ).lower()
        if self._protocol_version not in PROTOCOL_VERSIONS:
            raise ValueError(
                f"protocol_version must be one of {PROTOCOL_VERSIONS}, "
                f"got {self._protocol_version!r}"
            )
        is_v2 = self._protocol_version == "embodied_v2"
        self._enable_depth_tools = bool(embodied_cfg.get("enable_depth_tools", is_v2))
        self._enable_zoom_crop = bool(embodied_cfg.get("enable_zoom_crop", False))
        self._overlay_coord_ruler = bool(embodied_cfg.get("overlay_coord_ruler", is_v2))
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
        self._processor: Any = None

    def _processor_or_load(self) -> Any:
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                self._model_path,
                trust_remote_code=self._trust_remote_code,
            )
        return self._processor

    def _env_tool_channel(self):
        worker_name = self.tool_name_map[EmbodiedEnvToolWorker.TOOL_NAME]
        return self.tool_channel_info_map[worker_name].input_channel

    async def _call_env_tool(
        self,
        env_session_id: str,
        request_type: str,
        tool_args: Optional[dict[str, Any]] = None,
        *,
        route_key: Optional[str] = None,
    ) -> ToolChannelResponse:
        input_channel = self._env_tool_channel()
        put_kwargs: dict[str, Any] = {"async_op": True}
        if route_key is not None:
            put_kwargs["key"] = route_key
        await input_channel.put(
            ToolChannelRequest(
                session_id=env_session_id,
                request_type=request_type,
                tool_name=EmbodiedEnvToolWorker.TOOL_NAME
                if request_type == "execute"
                else None,
                tool_args=tool_args,
            ),
            **put_kwargs,
        ).async_wait()
        return await self.tool_worker_output_channel.get(
            env_session_id, async_op=True
        ).async_wait()

    def _estimate_obs_tokens(self, delta_text: str, num_images: int) -> int:
        token_ids = self.tokenizer.encode(delta_text, add_special_tokens=False)
        return len(token_ids) + num_images * self._tokens_per_image_estimate

    def _encode_turn_delta(self, delta_text: str, *, turn_index: int) -> list[int]:
        """Encode one incremental turn's ``delta_text`` for TITO forwarding.

        Matches the read-side HuggingFace processor convention
        (``add_special_tokens=True`` on turn 0, ``False`` on turn 1+) while
        keeping each image represented by its single ``<|image_pad|>`` token ID
        so SGLang expands image tokens directly on ``input_ids`` without ever
        detokenizing or re-tokenizing earlier assistant turns.
        """
        tokenizer = (
            getattr(self._processor_or_load(), "tokenizer", None) or self.tokenizer
        )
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
    ) -> str:
        processor = self._processor_or_load()
        is_v2 = self._protocol_version == "embodied_v2"
        if is_v2:
            if tool_reply_payload is not None:
                user_content = build_v2_tool_reply_content(
                    tool_reply_payload, image_data
                )
            else:
                assert state is not None and image_data is not None
                user_content = build_v2_user_content(
                    state,
                    image_data,
                    self._cameras,
                    feedback=feedback,
                    budget_left_pct=budget_left_pct,
                )
            sys_txt = system_prompt_v2(
                instruction,
                enable_depth_tools=self._enable_depth_tools,
                enable_zoom_crop=self._enable_zoom_crop,
                overlay_coord_ruler=self._overlay_coord_ruler,
            )
        else:
            assert state is not None and image_data is not None
            user_content = build_user_content(state, image_data, self._cameras)
            sys_txt = system_prompt(instruction, self._schema)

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
            "EmbodiedVLMAgentLoopWorker requires session_server.enable=True "
            "and runs trajectories through run_session_trajectory()."
        )

    async def run_session_trajectory(
        self, binding: SessionBinding, input_ids: list[int], answer: str
    ) -> tuple[Optional[MultiAgentLoopOutput], dict[str, Any], float]:
        """Run one embodied VLM episode against SessionServer & EmbodiedEnvToolWorker."""
        del input_ids
        assert self.session_proxy is not None, (
            "EmbodiedVLMAgentLoopWorker requires an active session_proxy"
        )
        spec = json.loads(answer) if isinstance(answer, str) else dict(answer)
        env_session_id = f"{binding.session_id}-{uuid4().hex[:8]}"
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        env_started = False
        env_route_key: Optional[str] = None
        inflight_start_task: Optional[asyncio.Task[ToolChannelResponse]] = None
        inflight_step_task: Optional[asyncio.Task[ToolChannelResponse]] = None
        kept_lens: dict[int, int] = {}
        is_end: dict[int, bool] = {}
        reward = 0.0
        invalid_action = False
        episode_success = False
        episode_grasped = False
        episode_lifted = False
        stagnated = False
        is_v2 = self._protocol_version == "embodied_v2"
        query_turns = 0
        consec_queries = 0
        format_errors = 0

        try:
            inflight_start_task = asyncio.create_task(
                self._call_env_tool(env_session_id, "session_start", spec)
            )
            start_resp = await asyncio.shield(inflight_start_task)
            inflight_start_task = None
            if not start_resp.success:
                raise GroupDiscarded(f"env_session_start_failed: {start_resp.result}")
            env_started = True

            obs = start_resp.result
            env_route_key = obs.get("worker_route_key")
            instruction = str(obs.get("instruction") or spec.get("instruction", ""))
            state: Optional[dict[str, dict[str, float]]] = obs["state"]
            image_data: Optional[list[str]] = list(obs["image_data"])
            feedback: Optional[dict[str, Any]] = None
            budget_left_pct: Optional[int] = obs.get("budget_left_pct", 100)
            tool_reply_payload: Optional[dict[str, Any]] = None
            remaining_budget = self._response_budget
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
                )
                delta_input_ids = self._encode_turn_delta(
                    delta_text, turn_index=turn_index
                )
                num_turn_images = len(image_data) if image_data else 0
                if turn_index > 0:
                    obs_tokens = (
                        len(delta_input_ids)
                        + num_turn_images * self._tokens_per_image_estimate
                    )
                    if obs_tokens >= remaining_budget:
                        break
                    remaining_budget -= obs_tokens

                if remaining_budget <= 0:
                    break

                turn_max_new_tokens = (
                    min(remaining_budget, self._max_turn_new_tokens)
                    if self._max_turn_new_tokens is not None
                    else remaining_budget
                )
                try:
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
                finish_reason = gen_resp.get("finish_reason") or {}
                kept_lens[turn_index] = len(output_ids)
                remaining_budget -= len(output_ids)
                last_ended_with_eos = (
                    eos_id is not None and bool(output_ids) and output_ids[-1] == eos_id
                )

                if remaining_budget <= 0 or finish_reason.get("type") == "length":
                    is_end[turn_index] = False
                    reward = 0.0
                    break

                # Decode token IDs with skip_special_tokens=False so </think>
                # is preserved even if the engine strips special tokens in text.
                parsed_text = (
                    self.tokenizer.decode(output_ids, skip_special_tokens=False)
                    if output_ids
                    else str(gen_resp.get("text") or "")
                )

                if not is_v2:
                    try:
                        action = parse_action(parsed_text, self._schema)
                    except InvalidAction:
                        format_errors += 1
                        is_end[turn_index] = True
                        invalid_action = True
                        reward = 0.0
                        break
                    step_payload: dict[str, Any] = {"action": action}
                else:
                    try:
                        cmd = parse_v2_command(
                            parsed_text,
                            enable_depth_tools=self._enable_depth_tools,
                            enable_zoom_crop=self._enable_zoom_crop,
                            cameras=self._cameras,
                        )
                    except InvalidAction as exc:
                        format_errors += 1
                        if format_errors > self._max_format_errors_per_episode:
                            is_end[turn_index] = True
                            invalid_action = True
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

                    if cmd["tool"] in V2_QUERY_TOOLS:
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
                            inflight_step_task = asyncio.create_task(
                                self._call_env_tool(
                                    env_session_id,
                                    "execute",
                                    {"query": cmd},
                                    route_key=env_route_key,
                                )
                            )
                            q_resp = await asyncio.shield(inflight_step_task)
                            inflight_step_task = None
                            if not q_resp.success:
                                raise GroupDiscarded(
                                    f"env_query_failed: {q_resp.result}"
                                )
                            q_res = q_resp.result or {}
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
                    step_payload = {"action": cmd}

                inflight_step_task = asyncio.create_task(
                    self._call_env_tool(
                        env_session_id,
                        "execute",
                        step_payload,
                        route_key=env_route_key,
                    )
                )
                step_resp = await asyncio.shield(inflight_step_task)
                inflight_step_task = None
                if not step_resp.success:
                    raise GroupDiscarded(f"env_step_failed: {step_resp.result}")

                step_result = step_resp.result
                done = bool(step_result["done"])
                episode_success = bool(
                    step_result.get("success", float(step_result["reward"]) > 0.0)
                )
                episode_grasped = episode_grasped or bool(
                    step_result.get("grasped", episode_success)
                )
                episode_lifted = episode_lifted or bool(
                    step_result.get("lifted", episode_success)
                )
                stagnated = bool(step_result.get("stagnated", False))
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
            if inflight_start_task is not None:
                try:
                    start_resp = await asyncio.wait_for(
                        asyncio.shield(inflight_start_task), timeout=30.0
                    )
                    if start_resp.success:
                        env_started = True
                        if isinstance(start_resp.result, dict):
                            env_route_key = start_resp.result.get("worker_route_key")
                except Exception:
                    inflight_start_task.cancel()
                    inflight_start_task.add_done_callback(
                        lambda t: None if t.cancelled() else t.exception()
                    )
            if inflight_step_task is not None:
                try:
                    await asyncio.wait_for(
                        asyncio.shield(inflight_step_task), timeout=30.0
                    )
                except Exception:
                    inflight_step_task.cancel()
                    inflight_step_task.add_done_callback(
                        lambda t: None if t.cancelled() else t.exception()
                    )
            if env_started:
                try:
                    await asyncio.wait_for(
                        asyncio.shield(
                            self._call_env_tool(
                                env_session_id,
                                "session_end",
                                route_key=env_route_key,
                            )
                        ),
                        timeout=30.0,
                    )
                except Exception as exc:
                    self.log_warning(
                        f"Closing embodied_env session {env_session_id} failed: {exc!r}"
                    )
            out_channel = getattr(self, "tool_worker_output_channel", None)
            if out_channel is not None and hasattr(out_channel, "remove_key"):
                try:
                    await asyncio.wait_for(
                        asyncio.shield(
                            out_channel.remove_key(
                                env_session_id, async_op=True
                            ).async_wait()
                        ),
                        timeout=5.0,
                    )
                except Exception:
                    pass

        if not kept_lens:
            raise GroupDiscarded("embodied_episode_zero_turns")

        num_turns = len(kept_lens)
        gen_tokens = sum(int(v) for v in kept_lens.values())
        close_fields: dict[str, Any] = {"kept_lens": kept_lens, "is_end": is_end}
        extra_fields_train: dict[str, list[float]] = {
            "episode_success": [1.0 if episode_success else 0.0] * num_turns,
        }
        if is_v2 or self._length_penalty_alpha > 0.0:
            extra_fields_train.update(
                {
                    "gen_tokens": [float(gen_tokens)] * num_turns,
                    "query_turns": [float(query_turns)] * num_turns,
                    "format_errors": [float(format_errors)] * num_turns,
                }
            )
        if self._enable_milestone_verifier:
            if invalid_action and not episode_success:
                reward = 0.0
            else:
                reward = compute_milestone_episode_reward(
                    success=episode_success,
                    grasped=episode_grasped,
                    lifted=episode_lifted,
                    num_turns=num_turns,
                    grasp_reward=self._grasp_reward,
                    lift_reward=self._lift_reward,
                    efficiency_alpha=self._efficiency_alpha,
                    efficiency_budget_turns=self._efficiency_budget_turns,
                )
                if episode_success and self._length_penalty_alpha > 0.0:
                    reward = compute_length_penalized_success_reward(
                        gen_tokens,
                        alpha=self._length_penalty_alpha,
                        target_tokens=self._length_target_tokens,
                        cap_tokens=self._length_cap_tokens,
                    )
            # SessionServer validates one value per trained turn at /close and
            # assembly takes values[-1] when merging a multimodal trajectory.
            extra_fields_train.update(
                {
                    "milestone_grasped": [1.0 if episode_grasped else 0.0] * num_turns,
                    "milestone_lifted": [1.0 if episode_lifted else 0.0] * num_turns,
                    "stagnated": [1.0 if stagnated else 0.0] * num_turns,
                }
            )
        elif episode_success:
            reward = compute_length_penalized_success_reward(
                gen_tokens,
                alpha=self._length_penalty_alpha,
                target_tokens=self._length_target_tokens,
                cap_tokens=self._length_cap_tokens,
            )
        else:
            reward = 0.0
        close_fields["extra_fields_train"] = extra_fields_train

        return None, close_fields, float(reward)

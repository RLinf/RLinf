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

"""Unit tests for the RUA white-box agent: protocol, router, loop, and actor extra metrics."""

from __future__ import annotations

import asyncio
import base64
import json
import math
from typing import Any

import pytest
import torch

from rlinf.agents.rua.agent_loop import (
    RuaAgentLoopWorker,
    _EpisodeTimingStats,
    _sum_timing,
    compute_length_penalized_success_reward,
)
from rlinf.agents.rua.env_client import (
    RuaEnvRouter,
    RuaEpisodeSession,
    _resolve_server_python,
    resolve_rua_envs_cfg,
)
from rlinf.agents.rua.protocol import (
    LIBERO_CAMERAS,
    ROBODOJO_CAMERAS,
    InvalidAction,
    build_tool_reply_content,
    build_user_content,
    cameras_for_embodiment,
    chat_template_kwargs,
    parse_command,
    system_prompt,
)
from rlinf.agents.rua.task_dataset import (
    RuaTaskDataset,
    build_multi_env_task_specs,
    build_robodojo_task_specs,
)
from rlinf.scheduler import RPCError, TransportError
from rlinf.utils.http_client import HTTPStatusError
from rlinf.workers.agent.agent_loop import GroupDiscarded, SessionBinding


def test_parse_command_batch_and_single_pixel_to_3d():
    text = (
        "<think>locate bowl and plate</think>\n"
        '```json\n{"tool": "pixel_to_3d", "points": ['
        '{"label": "bowl", "camera": "agentview", "u": 420, "v": 610},'
        '{"label": "plate", "camera": "agentview", "u": 700, "v": 520}'
        "]}\n```"
    )
    cmd = parse_command(text, enable_depth_tools=True, enable_zoom_crop=False)
    assert cmd["tool"] == "pixel_to_3d"
    assert len(cmd["points"]) == 2
    assert cmd["points"][0] == {
        "label": "bowl",
        "camera": "agentview",
        "u": 420.0,
        "v": 610.0,
    }

    single_txt = (
        '```json\n{"tool": "pixel_to_3d", "camera": "wrist", "u": 500, "v": 500}\n```'
    )
    cmd2 = parse_command(single_txt, enable_depth_tools=True)
    assert len(cmd2["points"]) == 1
    assert cmd2["points"][0]["camera"] == "wrist"


def test_parse_command_rejects_disabled_zoom_and_invalid_ranges():
    zoom_txt = '```json\n{"tool": "zoom_crop", "camera": "agentview", "bbox": [100, 100, 500, 500]}\n```'
    with pytest.raises(InvalidAction, match="unsupported tool"):
        parse_command(zoom_txt, enable_depth_tools=True, enable_zoom_crop=False)

    cmd_zoom = parse_command(zoom_txt, enable_depth_tools=True, enable_zoom_crop=True)
    assert cmd_zoom["tool"] == "zoom_crop"

    bad_uv = '```json\n{"tool": "pixel_to_3d", "points": [{"camera": "agentview", "u": 1200, "v": 500}]}\n```'
    with pytest.raises(InvalidAction, match="within \\[0, 1000\\]"):
        parse_command(bad_uv)

    bad_move = '```json\n{"tool": "move_to"}\n```'
    with pytest.raises(InvalidAction, match="at least one axis"):
        parse_command(bad_move)

    bad_grip = '```json\n{"tool": "set_gripper", "state": "half"}\n```'
    with pytest.raises(InvalidAction, match="open.*close"):
        parse_command(bad_grip)


def test_prompt_and_content_builders():
    prompt = system_prompt(
        "put the bowl on the plate",
        enable_depth_tools=True,
        enable_zoom_crop=False,
        overlay_coord_ruler=True,
    )
    assert "pixel_to_3d" in prompt
    assert "zoom_crop" not in prompt
    assert "+z" in prompt
    assert "set_gripper" in prompt

    state = {
        "arm": {"x": 40.0, "y": 0.0, "z": 15.0, "roll": 3.14, "pitch": 0.0, "yaw": 0.0},
        "gripper": {"width": 8.0},
    }
    fb = {
        "outcome": "reached",
        "actual_delta_cm": {"dx": 5.0, "dy": 0.0, "dz": 0.0},
        "gripper_status": "open",
        "budget_left_pct": 90,
    }
    blocks = build_user_content(state, ["b64_a", "b64_w"], feedback=fb)
    assert len(blocks) == 5
    parsed_hdr = json.loads(blocks[0]["text"].split("\n\n")[0])
    assert parsed_hdr["feedback"]["outcome"] == "reached"

    reply_blocks = build_tool_reply_content(
        {"tool_result": "pixel_to_3d", "points": []}
    )
    assert len(reply_blocks) == 1
    assert reply_blocks[0]["type"] == "text"


def test_length_penalized_success_reward():
    assert compute_length_penalized_success_reward(50000, alpha=0.0) == 1.0
    assert (
        compute_length_penalized_success_reward(
            10000, alpha=0.15, target_tokens=12000, cap_tokens=60000
        )
        == 1.0
    )
    mid = compute_length_penalized_success_reward(
        36000, alpha=0.15, target_tokens=12000, cap_tokens=60000
    )
    assert math.isclose(mid, 0.925, abs_tol=1e-6)
    capped = compute_length_penalized_success_reward(
        90000, alpha=0.15, target_tokens=12000, cap_tokens=60000
    )
    assert math.isclose(capped, 0.85, abs_tol=1e-6)


def test_rua_agent_loop_mixed_query_error_and_action_turns():
    """Turn 0 (2 imgs) -> pixel_to_3d (text-only) -> format retry -> move_to -> success."""

    class _DummyTok:
        eos_token = "<|im_end|>"
        eos_token_id = 9999

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [1] * max(len(text) // 4, 1)

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(x) for x in ids if x != self.eos_token_id)

    class _DummyProcessor:
        def __init__(self) -> None:
            self.tokenizer = _DummyTok()

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, **kwargs
        ):
            parts = []
            for m in messages:
                role = m["role"]
                c = m["content"]
                if isinstance(c, list):
                    txt = "".join(
                        "<|image_pad|>"
                        if item.get("type") == "image"
                        else str(item.get("text", ""))
                        for item in c
                    )
                else:
                    txt = str(c)
                parts.append(f"<|im_start|>{role}\n{txt}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n<think>\n")
            return "".join(parts)

    model_outputs = [
        'think</think>\n```json\n{"tool": "pixel_to_3d", "points": [{"label": "bowl", "camera": "agentview", "u": 500, "v": 600}]}\n```',
        'oops</think>\n```json\n{"tool": "move_to"}\n```',
        'move</think>\n```json\n{"tool": "move_to", "x": 45.0, "y": -5.0, "z": 12.0}\n```',
        'close</think>\n```json\n{"tool": "set_gripper", "state": "close"}\n```',
    ]

    recorded_gen_calls: list[dict[str, Any]] = []

    class _FakeProxy:
        async def generate_multimodal(
            self,
            group_id,
            session_id,
            *,
            text,
            image_data=None,
            input_ids=None,
            sampling_params=None,
        ):
            idx = len(recorded_gen_calls)
            recorded_gen_calls.append(
                {"text": text, "image_data": image_data, "input_ids": input_ids}
            )
            out_str = model_outputs[idx]
            out_ids = [ord(c) for c in out_str] + [9999]
            return {
                "output_ids": out_ids,
                "text": out_str,
                "finish_reason": {"type": "stop"},
            }

    env_calls: list[tuple[str, Any]] = []
    base_state = {
        "arm": {"x": 30.0, "y": 0.0, "z": 25.0, "roll": 3.14, "pitch": 0.0, "yaw": 0.0},
        "gripper": {"width": 8.0},
    }

    class _FakeEnvClient:
        async def query(self, req):
            env_calls.append(("query", req))
            return {
                "payload": {
                    "tool_result": "pixel_to_3d",
                    "points": [
                        {
                            "label": "bowl",
                            "pos_cm": {"x": 45.0, "y": -5.0, "z": 6.0},
                        }
                    ],
                },
                "image_data": None,
            }

        async def step(self, cmd):
            env_calls.append(("step", cmd))
            if cmd["tool"] == "move_to":
                return (
                    {
                        "state": base_state,
                        "feedback": {
                            "outcome": "reached",
                            "actual_delta_cm": {"dx": 15.0, "dy": -5.0, "dz": -13.0},
                            "gripper_status": "open",
                            "budget_left_pct": 85,
                        },
                        "image_data": ["img1_a", "img1_w"],
                        "budget_left_pct": 85,
                        "cameras": ["agentview", "wrist"],
                    },
                    0.0,
                    False,
                    False,
                    {"done": False, "success": False, "outcome": "reached"},
                )
            return (
                {
                    "state": base_state,
                    "feedback": {
                        "outcome": "stopped",
                        "actual_delta_cm": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                        "gripper_status": "holding_object",
                        "budget_left_pct": 80,
                    },
                    "image_data": None,
                    "budget_left_pct": 80,
                    "cameras": ["agentview", "wrist"],
                },
                1.0,
                True,
                False,
                {"done": True, "success": True, "outcome": "stopped"},
            )

        async def release(self):
            env_calls.append(("release", None))

        async def close(self):
            env_calls.append(("close", None))

    class _FakeRouter:
        async def open_episode(self, env_name, spec, *, group_id, group_size):
            env_calls.append(("open", (env_name, spec, group_id, group_size)))
            return RuaEpisodeSession(
                env_name="libero",
                embodiment="libero",
                client=_FakeEnvClient(),
                initial_obs={
                    "instruction": "pick up the bowl",
                    "state": base_state,
                    "image_data": ["img0_a", "img0_w"],
                    "budget_left_pct": 100,
                    "cameras": ["agentview", "wrist"],
                },
                initial_info={"embodiment": "libero"},
                group_id=group_id,
            )

    agent = RuaAgentLoopWorker.__new__(RuaAgentLoopWorker)
    agent._processor = _DummyProcessor()
    agent.tokenizer = agent._processor.tokenizer
    agent.session_proxy = _FakeProxy()
    agent._env_router = _FakeRouter()
    agent._cameras = ("agentview", "wrist")
    agent._template_kwargs = {"enable_thinking": True, "reasoning_effort": "xhigh"}
    agent._response_budget = 80000
    agent._max_turns = 20
    agent._max_turn_new_tokens = 8192
    agent._tokens_per_image_estimate = 256
    agent._enable_depth_tools = True
    agent._enable_zoom_crop = False
    agent._overlay_coord_ruler = True
    agent._max_query_turns_per_action = 3
    agent._max_query_turns_per_episode = 16
    agent._max_format_errors_per_episode = 2
    agent._length_penalty_alpha = 0.15
    agent._length_target_tokens = 200
    agent._length_cap_tokens = 1000

    binding = SessionBinding(group_id=1, traj_index=0, session_id="s1")
    _, close_fields, reward = asyncio.run(
        agent.run_session_trajectory(
            binding,
            [],
            json.dumps(
                {"task_suite_name": "libero_spatial", "task_id": 0, "trial_id": 0}
            ),
        )
    )

    assert len(recorded_gen_calls) == 4
    assert recorded_gen_calls[0]["image_data"] == ["img0_a", "img0_w"]
    assert recorded_gen_calls[1]["image_data"] is None
    assert "pixel_to_3d" in recorded_gen_calls[1]["text"]
    assert recorded_gen_calls[2]["image_data"] is None
    assert "invalid_tool_call" in recorded_gen_calls[2]["text"]
    assert recorded_gen_calls[3]["image_data"] == ["img1_a", "img1_w"]
    assert "reached" in recorded_gen_calls[3]["text"]

    total_gen = sum(close_fields["kept_lens"].values())
    expected_r = compute_length_penalized_success_reward(
        total_gen, alpha=0.15, target_tokens=200, cap_tokens=1000
    )
    assert math.isclose(reward, expected_r, abs_tol=1e-6)
    ef = close_fields["extra_fields_train"]
    assert ef["episode_success"] == [1.0]
    assert ef["query_turns"] == [1.0]
    assert ef["format_errors"] == [1.0]
    assert ef["gen_tokens"][-1] == float(total_gen)


def test_rua_agent_loop_converts_transient_5xx_to_group_discarded():
    png_a = base64.b64encode(b"\x89PNG\r\n\x1a\nframe-A").decode("ascii")
    png_b = base64.b64encode(b"\x89PNG\r\n\x1a\nframe-B").decode("ascii")

    class _DummyTokenizer:
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            prefix = [99] if add_special_tokens else []
            return prefix + [ord(ch) for ch in text[:4]]

    recorded_calls: list[dict] = []

    class _DummyProcessor:
        tokenizer = _DummyTokenizer()

        def apply_chat_template(self, messages, **_kwargs):
            return f"PROMPT({len(messages)})"

    def _make_agent(exc: Exception):
        agent = RuaAgentLoopWorker.__new__(RuaAgentLoopWorker)
        agent._cameras = LIBERO_CAMERAS
        agent._reasoning_effort = "medium"
        agent._template_kwargs = chat_template_kwargs("medium")
        agent._response_budget = 1024
        agent._max_turns = 4
        agent._max_turn_new_tokens = 128
        agent._tokens_per_image_estimate = 16
        agent._processor = _DummyProcessor()
        agent.tokenizer = _DummyTokenizer()
        agent.log_warning = lambda _msg: None

        class _NoopClient:
            async def release(self):
                pass

            async def close(self):
                pass

        class _FakeRouter:
            async def open_episode(self, env_name, spec, *, group_id, group_size):
                del env_name, spec, group_size
                return RuaEpisodeSession(
                    env_name="libero",
                    embodiment="libero",
                    client=_NoopClient(),
                    initial_obs={
                        "instruction": "pick bowl",
                        "state": {},
                        "image_data": [png_a, png_b],
                    },
                    initial_info={},
                    group_id=group_id,
                )

        class _FailingClient:
            async def generate_multimodal(self, *args, **kwargs):
                del args
                recorded_calls.append(dict(kwargs))
                raise exc

        agent._env_router = _FakeRouter()
        agent.session_proxy = _FailingClient()
        return agent

    binding = SessionBinding(group_id=12, traj_index=0, session_id="s0")

    for code in (500, 503):
        err = HTTPStatusError(
            f"POST /sessions/s0/generate failed with HTTP {code}",
            code,
            f"upstream {code}",
        )
        with pytest.raises(GroupDiscarded, match=f"generate_http_{code}"):
            asyncio.run(_make_agent(err).run_session_trajectory(binding, [], {}))

    assert recorded_calls
    assert recorded_calls[0]["input_ids"] == [
        99,
        ord("P"),
        ord("R"),
        ord("O"),
        ord("M"),
    ]

    with pytest.raises(HTTPStatusError) as exc_info:
        asyncio.run(
            _make_agent(
                HTTPStatusError(
                    "POST /sessions/s0/generate failed with HTTP 400",
                    400,
                    "upstream 400",
                )
            ).run_session_trajectory(binding, [], {})
        )
    assert exc_info.value.status == 400

    from rlinf.scheduler.transport.errors import TransportError

    with pytest.raises(TransportError) as transport_4xx:
        asyncio.run(
            _make_agent(
                TransportError("bad request", status=400)
            ).run_session_trajectory(binding, [], {})
        )
    assert transport_4xx.value.status == 400

    with pytest.raises(GroupDiscarded, match="generate_http_503"):
        asyncio.run(
            _make_agent(
                TransportError("service unavailable", status=503)
            ).run_session_trajectory(binding, [], {})
        )

    with pytest.raises(GroupDiscarded, match="generate_transport_error_TransportError"):
        asyncio.run(
            _make_agent(TransportError("connection reset")).run_session_trajectory(
                binding, [], {}
            )
        )


def test_rua_agent_loop_cancel_during_session_start_closes_env():
    async def _run():
        start_entered = asyncio.Event()
        events: list[str] = []

        class _BlockingEnvClient:
            async def health(self):
                return {
                    "status": "ok",
                    "envs": [{"url": "http://shard0:8000", "env_index": 0}],
                    "meta": {"spec": {"group_pinned": True, "embodiment": "robodojo"}},
                }

            async def reset(self, *, options=None, group_id=None):
                del options, group_id
                events.append("reset_enter")
                start_entered.set()
                await asyncio.Future()

            async def cancel_group(self, group_id: str):
                events.append(f"cancel_group:{group_id}")
                return 1

            async def close(self):
                events.append("close")

        agent = RuaAgentLoopWorker.__new__(RuaAgentLoopWorker)
        agent.session_proxy = object()
        agent.tokenizer = type("Tok", (), {"eos_token_id": 2})()
        agent._env_router = RuaEnvRouter(
            {"robodojo": "http://head:8000"},
            client_factory=lambda url, timeout: _BlockingEnvClient(),
        )
        agent.log_warning = lambda *_a, **_kw: None

        binding = SessionBinding(
            group_id=1,
            traj_index=0,
            session_id="sess-cancel-1",
        )
        task = asyncio.create_task(
            agent.run_session_trajectory(
                binding,
                [],
                json.dumps({"env_name": "robodojo", "embodiment": "robodojo"}),
            )
        )
        await start_entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert "reset_enter" in events
        assert "cancel_group:1" in events
        assert "close" in events

    asyncio.run(_run())


def test_stage3_robodojo_protocol_dataset_and_env_cfg_resolution():
    assert cameras_for_embodiment("libero") == LIBERO_CAMERAS
    assert cameras_for_embodiment("robodojo") == ROBODOJO_CAMERAS

    rd_prompt = system_prompt("put bottles into dustbin", embodiment="robodojo")
    assert "ARX X5" in rd_prompt
    assert "`head`" in rd_prompt and "`left_wrist`" in rd_prompt
    assert "roll=0.0, pitch=0.0, yaw=1.57" in rd_prompt
    assert "droll=+1.57" in rd_prompt
    assert "pinch along `y`" in rd_prompt and "pinch along `x`" in rd_prompt
    assert "up in the image is `+x`" in rd_prompt and "left is `+y`" in rd_prompt

    c1 = parse_command(
        '```json\n{"tool": "move_delta", "arm": "left", "dz": 5.0}\n```',
        embodiment="robodojo",
    )
    assert c1 == {"tool": "move_delta", "arm": "left", "dz": 5.0}

    c2 = parse_command(
        '```json\n{"tool": "move_to", "left": {"x": 30.0}, "right": {"y": -20.0}}\n```',
        embodiment="robodojo",
    )
    assert c2 == {"tool": "move_to", "left": {"x": 30.0}, "right": {"y": -20.0}}

    c3 = parse_command(
        '```json\n{"tool": "set_gripper", "arm": "both", "state": "close"}\n```',
        embodiment="robodojo",
    )
    assert c3 == {"tool": "set_gripper", "arm": "both", "state": "close"}

    c4 = parse_command(
        '```json\n{"tool": "pixel_to_3d", "points": [{"camera": "head", "u": 500, "v": 400}]}\n```',
        embodiment="robodojo",
    )
    assert c4["points"][0]["camera"] == "head"

    envs_cfg = resolve_rua_envs_cfg(
        {
            "envs": {
                "libero": {
                    "env_type": "libero_vlm",
                    "num_envs": 16,
                    "mix_weight": 0.5,
                    "python": "/opt/venv-libero/bin/python",
                    "specs": [
                        {"task_suite_name": "libero_goal", "task_id": 0, "trial_id": 0},
                        {"task_suite_name": "libero_goal", "task_id": 1, "trial_id": 0},
                    ],
                },
                "robodojo": {
                    "env_type": "robot_use_robodojo",
                    "num_envs": 32,
                    "mix_weight": 0.5,
                    "tasks": ["put_bottles_into_dustbin"],
                    "num_layouts_per_task": 2,
                    "cohort_python": "/opt/venv-robodojo/bin/python",
                },
            }
        }
    )
    assert envs_cfg["libero"]["env_type"] == "robot_use_libero"
    assert envs_cfg["robodojo"]["env_type"] == "robot_use_robodojo"
    assert _resolve_server_python(envs_cfg["libero"]) == "/opt/venv-libero/bin/python"
    assert _resolve_server_python(envs_cfg["robodojo"]) is None

    rd_specs = build_robodojo_task_specs(
        ["put_bottles_into_dustbin"], num_layouts_per_task=3
    )
    assert len(rd_specs) == 3
    assert [s["layout_id"] for s in rd_specs] == [0, 1, 2]

    mixed = build_multi_env_task_specs(envs_cfg)
    assert len(mixed) == 4
    assert sum(1 for s in mixed if s["embodiment"] == "libero") == 2
    assert sum(1 for s in mixed if s["embodiment"] == "robodojo") == 2

    ds = RuaTaskDataset(envs_cfg=envs_cfg, min_size=8)
    assert len(ds) >= 8
    assert ds.robodojo_task_layouts == {"put_bottles_into_dustbin": [0, 1]}


def test_open_episode_timeout_cancels_group_and_410_or_cancelled_409_does_not_retry():
    async def _run():
        events: list[str] = []

        class _TimeoutClient:
            async def health(self):
                return {
                    "status": "ok",
                    "envs": [{"url": "http://shard0:8000", "env_index": 0}],
                    "meta": {"spec": {"group_pinned": True, "embodiment": "robodojo"}},
                }

            async def reset(self, *, options=None, group_id=None):
                del options, group_id
                events.append("timeout_reset")
                raise TimeoutError("reset timed out")

            async def cancel_group(self, group_id: str):
                events.append(f"cancel_group:{group_id}")
                return 8

            async def close(self):
                events.append("close")

        router = RuaEnvRouter(
            {"robodojo": "http://head:8000"},
            client_factory=lambda url, timeout: _TimeoutClient(),
        )
        with pytest.raises(TimeoutError):
            await router.open_episode("robodojo", {}, group_id=7, group_size=8)
        assert events == ["close", "timeout_reset", "cancel_group:7", "close"]

        # Both HTTP 410 (cancelled group on main) and cancelled/expired 409 fail fast.
        for status_code, msg in (
            (410, "Group '9' was cancelled."),
            (409, "Allocation 'abc' was cancelled or expired during reset."),
        ):
            retry_events: list[str] = []

            class _CancelledClient:
                async def health(self):
                    return {
                        "status": "ok",
                        "envs": [{"url": "http://shard0:8000", "env_index": 0}],
                        "meta": {
                            "spec": {"group_pinned": True, "embodiment": "robodojo"}
                        },
                    }

                async def reset(self, *, options=None, group_id=None):
                    del options, group_id
                    retry_events.append("reset")
                    raise RPCError(status_code, msg)

                async def cancel_group(self, group_id: str):
                    retry_events.append(f"cancel_group:{group_id}")
                    return 0

                async def close(self):
                    retry_events.append("close")

            router2 = RuaEnvRouter(
                {"robodojo": "http://head:8000"},
                wait_timeout_s=5.0,
                client_factory=lambda url, timeout: _CancelledClient(),
            )
            with pytest.raises(RPCError):
                await router2.open_episode("robodojo", {}, group_id=9, group_size=8)
            assert retry_events == ["close", "reset", "close"]

    asyncio.run(_run())


def test_rua_agent_loop_discards_rpc_and_transport_5xx_and_tracks_exact_tokens():
    rd_prompt = system_prompt("Stack the three bowls together.", embodiment="robodojo")
    assert "Turn 0" in rd_prompt and "return both arms" in rd_prompt

    png_a = base64.b64encode(b"\x89PNG\r\n\x1a\nframe-A").decode("ascii")

    class _DummyTokenizer:
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            prefix = [99] if add_special_tokens else []
            return prefix + [ord(ch) for ch in text[:4]]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            del ids, skip_special_tokens
            return '```json\n{"tool": "move_to", "arm": "left", "x": 30.0}\n```'

    class _DummyProcessor:
        tokenizer = _DummyTokenizer()

        def apply_chat_template(self, messages, **_kwargs):
            return f"PROMPT({len(messages)})"

    def _make_agent(gen_fn, *, embodiment: str = "robodojo", max_seq_length: int = 200):
        is_rd = embodiment == "robodojo"
        cams = ("head", "left_wrist", "right_wrist") if is_rd else LIBERO_CAMERAS
        imgs = [png_a] * len(cams)

        class _EmbDummyTokenizer(_DummyTokenizer):
            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                del ids, skip_special_tokens
                if is_rd:
                    return '```json\n{"tool": "move_to", "arm": "left", "x": 30.0}\n```'
                return '```json\n{"tool": "move_to", "x": 30.0}\n```'

        class _EmbDummyProcessor(_DummyProcessor):
            tokenizer = _EmbDummyTokenizer()

        agent = RuaAgentLoopWorker.__new__(RuaAgentLoopWorker)
        agent._cameras = cams
        agent._reasoning_effort = "medium"
        agent._template_kwargs = chat_template_kwargs("medium")
        agent._response_budget = 1000
        agent._max_seq_length = max_seq_length
        agent._max_turns = 4
        agent._max_turn_new_tokens = 128
        agent._tokens_per_image_estimate = 16
        agent._processor = _EmbDummyProcessor()
        agent.tokenizer = _EmbDummyTokenizer()
        agent.log_warning = lambda _msg: None

        class _NoopClient:
            async def step(self, action):
                del action
                return (
                    {"state": {}, "image_data": imgs, "feedback": {}},
                    1.0,
                    True,
                    False,
                    {"done": True, "success": True},
                )

            async def release(self):
                pass

            async def close(self):
                pass

        class _FakeRouter:
            async def open_episode(self, env_name, spec, *, group_id, group_size):
                del env_name, spec, group_size
                return RuaEpisodeSession(
                    env_name=embodiment,
                    embodiment=embodiment,
                    client=_NoopClient(),
                    initial_obs={
                        "instruction": "stack bowls",
                        "state": {},
                        "image_data": imgs,
                        "cameras": list(cams),
                    },
                    initial_info={"embodiment": embodiment, "cameras": list(cams)},
                    group_id=group_id,
                )

        class _Proxy:
            async def generate_multimodal(self, *args, **kwargs):
                return await gen_fn(*args, **kwargs)

        agent._env_router = _FakeRouter()
        agent.session_proxy = _Proxy()
        return agent

    async def _run():
        binding = SessionBinding(group_id=1, traj_index=0, session_id="s-0")

        async def _rpc_503(*_a, **_kw):
            raise RPCError(503, "MediaStoreCapacityError")

        with pytest.raises(GroupDiscarded) as exc_503:
            await _make_agent(_rpc_503).run_session_trajectory(
                binding, [], {"env_name": "robodojo"}
            )
        assert "generate_http_503" in str(exc_503.value)

        async def _transport_err(*_a, **_kw):
            raise TransportError("connection reset by peer")

        with pytest.raises(GroupDiscarded) as exc_tr:
            await _make_agent(_transport_err).run_session_trajectory(
                binding, [], {"env_name": "robodojo"}
            )
        assert "TransportError" in str(exc_tr.value)

        async def _rpc_400(*_a, **_kw):
            raise RPCError(400, "bad request")

        with pytest.raises(RPCError):
            await _make_agent(_rpc_400).run_session_trajectory(
                binding, [], {"env_name": "robodojo"}
            )

        seen_max_new: list[int] = []

        async def _gen_near_limit(*_a, **kwargs):
            seen_max_new.append(kwargs["sampling_params"]["max_new_tokens"])
            return {
                "output_ids": [10, 11, 2],
                "finish_reason": {"type": "stop"},
                "prompt_tokens": 197,
            }

        _, close_fields, reward = await _make_agent(
            _gen_near_limit, embodiment="robodojo", max_seq_length=200
        ).run_session_trajectory(binding, [], {"env_name": "robodojo"})
        assert len(seen_max_new) == 1
        assert reward == 0.0
        assert close_fields["extra_fields_train"]["is_robodojo"] == [1.0]

        async def _gen_ok(*_a, **_kw):
            return {
                "output_ids": [10, 11, 2],
                "finish_reason": {"type": "stop"},
                "prompt_tokens": 50,
            }

        _, close_fields_lib, reward_lib = await _make_agent(
            _gen_ok, embodiment="libero", max_seq_length=200
        ).run_session_trajectory(binding, [], {"env_name": "libero"})
        assert reward_lib == 1.0
        assert close_fields_lib["extra_fields_train"]["is_robodojo"] == [0.0]

    asyncio.run(_run())


def test_robodojo_staged_dense_progress_reward_and_strict_dominance():
    """RuaEpisodeSession forwards progress_score and RuaAgentLoopWorker keeps partial rewards below full success."""

    async def _run():
        class _StepClient:
            async def step(self, action):
                del action
                return (
                    {"state": {}, "image_data": []},
                    0.0,
                    False,
                    True,
                    {
                        "done": True,
                        "success": False,
                        "outcome": "stopped",
                        "native_steps": 10,
                        "progress_score": 0.4,
                        "task_score": 40.0,
                    },
                )

            async def release(self):
                return None

            async def close(self):
                return None

        sess = RuaEpisodeSession(
            env_name="robodojo",
            embodiment="robodojo",
            client=_StepClient(),
            initial_obs={},
            initial_info={},
            group_id=1,
        )
        step_res = await sess.step(
            {"tool": "set_gripper", "arm": "both", "state": "open"}
        )
        assert step_res["progress_score"] == pytest.approx(0.4)
        assert step_res["task_score"] == pytest.approx(40.0)
        assert step_res["success"] is False
        assert step_res["reward"] == 0.0
        await sess.close()

        img_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        binding = SessionBinding(
            group_id=11,
            traj_index=0,
            session_id="s-dense",
        )

        def _make_worker(step_seq: list[dict], gen_seq: list[dict]):
            steps = list(step_seq)
            gens = list(gen_seq)

            class _FakeEp:
                embodiment = "robodojo"
                initial_obs = {
                    "instruction": "stack bowls",
                    "state": {
                        "left": {"x": 0.0, "y": 0.0, "z": 0.0, "gripper_open": 1.0},
                        "right": {"x": 0.0, "y": 0.0, "z": 0.0, "gripper_open": 1.0},
                    },
                    "image_data": [img_b64, img_b64, img_b64],
                    "cameras": ["head", "left_wrist", "right_wrist"],
                    "budget_left_pct": 100,
                }

                async def step(self, _cmd):
                    return steps.pop(0)

                async def close(self):
                    return None

            class _FakeRouter:
                async def open_episode(self, *_a, **_kw):
                    return _FakeEp()

            class _FakeProxy:
                async def generate_multimodal(self, *_a, **_kw):
                    return gens.pop(0)

            class _FakeTokenizer:
                eos_token_id = 2

                def decode(self, ids, skip_special_tokens=False):
                    del skip_special_tokens
                    if ids == [99]:
                        return "not valid json"
                    return '```json\n{"tool": "set_gripper", "arm": "both", "state": "open"}\n```'

            w = RuaAgentLoopWorker.__new__(RuaAgentLoopWorker)
            w.session_proxy = _FakeProxy()
            w._env_router = _FakeRouter()
            w._env_tool_options = {}
            w._embodiment = "robodojo"
            w._cameras = ROBODOJO_CAMERAS
            w._group_size = 8
            w._response_budget = 100000
            w._max_turns = 10
            w._max_turn_new_tokens = 100
            w._tokens_per_image_estimate = 16
            w._max_seq_length = 100000
            w._length_penalty_alpha = 0.15
            w._length_target_tokens = 12000
            w._length_cap_tokens = 60000
            w._dense_reward_weight = 0.50
            w._max_format_errors_per_episode = 0
            w.tokenizer = _FakeTokenizer()
            w._render_turn_delta = lambda **_kw: "delta"
            w._encode_turn_delta = lambda *_a, **_kw: [1, 2, 3]
            w.log_warning = lambda *_a, **_kw: None
            return w

        _, cf_partial, r_partial = await _make_worker(
            step_seq=[
                {
                    "done": True,
                    "success": False,
                    "reward": 0.0,
                    "progress_score": 0.25,
                    "state": {},
                    "image_data": [img_b64, img_b64, img_b64],
                }
            ],
            gen_seq=[
                {
                    "output_ids": [1, 2],
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 50,
                }
            ],
        ).run_session_trajectory(binding, [], {"env_name": "robodojo"})
        assert r_partial == pytest.approx(0.125)
        assert cf_partial["extra_fields_train"]["episode_success"] == [0.0]
        assert cf_partial["extra_fields_train"]["progress_score"] == pytest.approx(
            [0.25]
        )

        _, cf_no_origin, r_no_origin = await _make_worker(
            step_seq=[
                {
                    "done": True,
                    "success": False,
                    "reward": 0.0,
                    "progress_score": 1.0,
                    "state": {},
                    "image_data": [img_b64, img_b64, img_b64],
                }
            ],
            gen_seq=[
                {
                    "output_ids": [1, 2],
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 50,
                }
            ],
        ).run_session_trajectory(binding, [], {"env_name": "robodojo"})
        assert r_no_origin == pytest.approx(0.50)
        assert cf_no_origin["extra_fields_train"]["episode_success"] == [0.0]

        _, cf_full, r_full = await _make_worker(
            step_seq=[
                {
                    "done": True,
                    "success": True,
                    "reward": 1.0,
                    "progress_score": 1.0,
                    "state": {},
                    "image_data": [img_b64, img_b64, img_b64],
                }
            ],
            gen_seq=[
                {
                    "output_ids": [1] * 60000,
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 50,
                }
            ],
        ).run_session_trajectory(binding, [], {"env_name": "robodojo"})
        assert r_full == pytest.approx(0.85)
        assert r_full > r_no_origin
        assert cf_full["extra_fields_train"]["episode_success"] == [1.0]
        assert cf_full["extra_fields_train"]["progress_score"] == [1.0]

        _, cf_cut, r_cut = await _make_worker(
            step_seq=[
                {
                    "done": False,
                    "success": False,
                    "reward": 0.0,
                    "progress_score": 0.40,
                    "state": {},
                    "image_data": [img_b64, img_b64, img_b64],
                }
            ],
            gen_seq=[
                {
                    "output_ids": [1, 2],
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 50,
                },
                {
                    "output_ids": [1, 2],
                    "finish_reason": {"type": "length"},
                    "prompt_tokens": 200,
                },
            ],
        ).run_session_trajectory(binding, [], {"env_name": "robodojo"})
        assert r_cut == pytest.approx(0.20)
        assert cf_cut["extra_fields_train"]["episode_success"] == [0.0]

        _, cf_fmt, r_fmt = await _make_worker(
            step_seq=[
                {
                    "done": False,
                    "success": False,
                    "reward": 0.0,
                    "progress_score": 0.40,
                    "state": {},
                    "image_data": [img_b64, img_b64, img_b64],
                }
            ],
            gen_seq=[
                {
                    "output_ids": [1, 2],
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 50,
                },
                {
                    "output_ids": [99],
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 200,
                },
            ],
        ).run_session_trajectory(binding, [], {"env_name": "robodojo"})
        assert r_fmt == 0.0
        assert cf_fmt["extra_fields_train"]["progress_score"] == [0.0]

    asyncio.run(_run())


def test_episode_timing_stats_rolling_breakdown():
    assert _sum_timing({"physx_s": 1.5, "encode_s": 0.5, "tag": "x"}) == 2.0
    assert (
        _sum_timing({"physx_s": 1.0, "ik_s": 0.5, "total_s": 1.5, "encode_s": 0.5})
        == 2.0
    )
    assert _sum_timing(None) == 0.0

    stats = _EpisodeTimingStats(log_every=2)
    assert (
        stats.add(
            "robodojo/align_blocks",
            open_s=10.0,
            gen_s=20.0,
            env_s=30.0,
            sim_s=10.0,
            turns=10,
            success=True,
            progress=1.0,
        )
        is None
    )
    msg = stats.add(
        "robodojo/align_blocks",
        open_s=30.0,
        gen_s=20.0,
        env_s=10.0,
        sim_s=10.0,
        turns=10,
        success=False,
        progress=0.2,
    )
    assert msg is not None
    assert "robodojo/align_blocks:" in msg
    assert "succ=0.500" in msg and "prog=0.600" in msg
    assert "episodes=2" in msg and "turns/ep=10.0" in msg and "open/ep=20.0s" in msg
    assert "gen=2.00s" in msg and "env=2.00s" in msg and "sim=1.00s" in msg
    assert "barrier+rpc=1.00s" in msg
    assert (
        stats.add(
            "robodojo/align_blocks",
            open_s=1.0,
            gen_s=1.0,
            env_s=1.0,
            sim_s=0.0,
            turns=1,
        )
        is None
    )
    assert (
        stats.add("libero", open_s=1.0, gen_s=1.0, env_s=1.0, sim_s=0.0, turns=1)
        is None
    )


def test_ma_fsdp_actor_compute_extra_rollout_metrics():
    """Verify MAFSDPActor aggregates RUA extra:* fields and per-env splits before strip."""
    from types import SimpleNamespace

    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    actor = MAFSDPActor.__new__(MAFSDPActor)
    actor.torch_platform = SimpleNamespace(current_device=lambda: torch.device("cpu"))

    batch = {
        "extra:episode_success": torch.tensor([1.0, 0.0, 1.0, 1.0]),
        "extra:progress_score": torch.tensor([1.0, 0.4, 1.0, 1.0]),
        "extra:gen_tokens": torch.tensor([1000.0, 3000.0, 500.0, 700.0]),
        "extra:query_turns": torch.tensor([2.0, 4.0, 1.0, 1.0]),
        "extra:format_errors": torch.tensor([0.0, 1.0, 0.0, 0.0]),
        "extra:is_robodojo": torch.tensor([1.0, 1.0, 0.0, 0.0]),
    }
    metrics = actor._compute_extra_rollout_metrics(batch, metrics_group=None)
    assert metrics["episode_success"] == pytest.approx(0.75)
    assert metrics["progress_score"] == pytest.approx(0.85)
    assert metrics["gen_tokens"] == pytest.approx(1300.0)
    assert metrics["query_turns"] == pytest.approx(2.0)
    assert metrics["format_errors"] == pytest.approx(0.25)
    assert metrics["robodojo_ratio"] == pytest.approx(0.5)
    assert metrics["robodojo/traj_count"] == pytest.approx(2.0)
    assert metrics["libero/traj_count"] == pytest.approx(2.0)
    assert metrics["robodojo/episode_success"] == pytest.approx(0.5)
    assert metrics["robodojo/gen_tokens"] == pytest.approx(2000.0)
    assert metrics["robodojo/progress_score"] == pytest.approx(0.7)
    assert metrics["libero/episode_success"] == pytest.approx(1.0)
    assert metrics["libero/gen_tokens"] == pytest.approx(600.0)


@pytest.mark.parametrize(
    "recipe_name",
    [
        "libero_gso_grpo_qwen3_8_sglang",
        "libero_gso_grpo_qwen3_8_sglang_b300_8gpu",
        "libero_all_grpo_qwen3_8_sglang_b300_8gpu",
        "libero_robodojo_grpo_qwen3_8_sglang_b300_8gpu",
    ],
)
def test_cli_catalog_resolves_rua_recipes(recipe_name: str):
    """Ensure ``rlinf train <recipe>`` routes all RUA configs to train_rua_agent.py."""
    from pathlib import Path

    from rlinf.cli.catalog import RecipeCatalog, RecipeMode

    repo_root = Path(__file__).resolve().parents[2]
    catalog = RecipeCatalog(repo_root)
    spec = catalog.resolve(recipe_name, RecipeMode.TRAIN)
    assert spec.runner == "embodied/rua"
    assert spec.entry_script.name == "train_rua_agent.py"
    with pytest.raises(ValueError, match="train"):
        catalog.resolve(recipe_name, RecipeMode.EVAL)


def test_resolve_rua_envs_cfg_rejects_invalid_robodojo_mix_ratio():
    """Legacy robodojo_mix_ratio must lie strictly in (0, 1) and reject NaN/inf."""
    for bad_ratio in (0.0, 1.0, 1.5, -0.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="robodojo_mix_ratio"):
            resolve_rua_envs_cfg(
                {
                    "actor": {"model": {"embodiment": "mixed"}},
                    "data": {
                        "task_suite_name": "libero_gso",
                        "robodojo_mix_ratio": bad_ratio,
                    },
                    "tools": {
                        "embodied_env": {"robodojo": {"tasks": ["general_pickup"]}}
                    },
                }
            )


def test_launch_rua_env_servers_closes_server_on_startup_failure(monkeypatch):
    """Startup timeout/failure cancels pending coroutine and still closes the EnvServer."""
    from rlinf.agents.rua import env_client as env_client_mod

    closed: list[str] = []

    class _FailingServer:
        url = "http://127.0.0.1:9999"

        async def start(self) -> None:
            raise RuntimeError("startup boom")

        async def close(self) -> None:
            closed.append("closed")

    monkeypatch.setattr(
        env_client_mod.EnvServer,
        "from_name",
        classmethod(lambda cls, *args, **kwargs: _FailingServer()),
    )

    cfg = {
        "envs": {
            "libero": {
                "env_type": "robot_use_libero",
                "num_envs": 1,
                "idle_timeout_s": 60.0,
            }
        }
    }
    with pytest.raises(RuntimeError, match="startup boom"):
        env_client_mod.launch_rua_env_servers(
            cfg, cluster=object(), rollout_node_ranks=[0]
        )
    assert closed == ["closed"]


@pytest.mark.parametrize(
    "config_name",
    [
        "libero_gso_grpo_qwen3_8_sglang",
        "libero_gso_grpo_qwen3_8_sglang_b300_8gpu",
        "libero_all_grpo_qwen3_8_sglang_b300_8gpu",
        "libero_robodojo_grpo_qwen3_8_sglang_b300_8gpu",
    ],
)
def test_rua_yaml_configs_pass_fsdp_and_env_validation(config_name: str):
    """All Stage 1/2/3 Hydra YAMLs satisfy FSDP2 precision, env resolution, and quota checks."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    from rlinf.config import validate_fsdp_cfg
    from rlinf.utils.precision import normalize_fp32_modules
    from rlinf.workers.rollout_buffer.rollout_buffer_worker import parse_task_quotas

    cfg_dir = Path(__file__).resolve().parents[2] / "examples" / "embodiment" / "config"
    with initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
        cfg = compose(config_name=config_name)

    validate_fsdp_cfg(cfg.actor)
    assert normalize_fp32_modules(
        cfg.rollout.sync_fp32_modules,
        field_name="rollout.sync_fp32_modules",
    ) == ("visual", "A_log")
    assert bool(cfg.actor.use_fp32_head) is True
    assert list(cfg.actor.fsdp_config.mixed_precision.fp32_modules) == ["model.visual"]
    assert cfg.actor.fsdp_config.mixed_precision.fp32_modules_tf32 is True
    assert bool(cfg.actor.fsdp_config.mixed_precision.fp32_residual) is True

    envs_cfg = resolve_rua_envs_cfg(cfg)
    assert "libero" in envs_cfg
    assert envs_cfg["libero"]["env_cfg"]["enable_zoom_crop"] is False
    if "robodojo" in config_name:
        assert "robodojo" in envs_cfg
        assert envs_cfg["robodojo"]["env_cfg"]["enable_zoom_crop"] is False
        quotas = parse_task_quotas(
            cfg.rollout_buffer.task_quotas,
            rollout_batch_size=int(cfg.data.rollout_batch_size),
            max_inflight_groups=int(cfg.rollout_buffer.max_inflight_groups),
            max_buffered_groups=int(cfg.rollout_buffer.max_buffered_groups),
        )
        assert quotas is not None
        assert set(quotas.keys()) == {"libero", "robodojo"}


def test_parse_command_matches_robodojo_validate_tool_command():
    """Every RoboDojo motion command accepted by parse_command passes env-side pre-barrier validation."""
    from rlinf.envs.robot_use.robodojo.tools import validate_tool_command

    valid_samples = [
        '```json\n{"tool": "move_to", "arm": "left", "x": 45.0, "y": 10.0, "z": 18.0}\n```',
        '```json\n{"tool": "move_to", "left": {"x": 40.0}, "right": {"x": 40.0, "yaw": 1.57}}\n```',
        '```json\n{"tool": "move_delta", "arm": "right", "dz": -5.0, "droll": 0.2}\n```',
        '```json\n{"tool": "move_delta", "left": {"dz": 5.0}, "right": {"dz": 5.0}}\n```',
        '```json\n{"tool": "set_gripper", "arm": "both", "state": "open"}\n```',
        '```json\n{"tool": "set_gripper", "left": "close", "right": "open"}\n```',
    ]
    for sample in valid_samples:
        cmd = parse_command(sample, embodiment="robodojo")
        validate_tool_command(cmd)

    # Both parser and env validator reject arm="both" on move_to/move_delta.
    with pytest.raises(InvalidAction):
        parse_command(
            '```json\n{"tool": "move_to", "arm": "both", "x": 40.0}\n```',
            embodiment="robodojo",
        )
    with pytest.raises(ValueError):
        validate_tool_command({"tool": "move_to", "arm": "both", "x": 40.0})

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

"""Unit tests for embodied VLM protocol, depth tools, controller, length penalty, and grpo_std_floor."""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any

import numpy as np
import pytest
import torch

from rlinf.agents.embodied.env_client import (
    EmbodiedEnvRouter,
    EmbodiedEpisodeSession,
    _build_sandbox,
    resolve_embodied_envs_cfg,
)
from rlinf.agents.embodied.protocol import (
    LIBERO_CAMERAS,
    ROBODOJO_CAMERAS,
    InvalidAction,
    build_tool_reply_content,
    build_user_content,
    cameras_for_embodiment,
    draw_coord_ruler,
    parse_command,
    system_prompt,
)
from rlinf.agents.embodied.task_dataset import (
    EmbodiedTaskDataset,
    build_multi_env_task_specs,
    build_robodojo_task_specs,
)
from rlinf.agents.embodied.vlm_agent_loop import (
    EmbodiedVLMAgentLoopWorker,
    compute_length_penalized_success_reward,
)
from rlinf.algorithms.advantages import (
    compute_grpo_dynamic_advantages,
    compute_grpo_turn_advantages,
)
from rlinf.algorithms.utils import build_dynamic_advantage_kwargs
from rlinf.envs.robot_use.geometry import infer_gripper_status
from rlinf.envs.robot_use.libero.controller import execute_command
from rlinf.envs.robot_use.overlay import encode_rgb_to_png_b64
from rlinf.workers.agent.agent_loop import SessionBinding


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

    # Shorthand single-point fallback also accepted.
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


def test_draw_coord_ruler_and_prompt_and_content():
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    ruled = draw_coord_ruler(img)
    assert ruled.shape == (512, 512, 3)
    assert ruled.dtype == np.uint8
    assert int(ruled.sum()) > 0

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


def test_infer_gripper_status_and_execute_command_none():
    assert infer_gripper_status(7.9, "open") == "open"
    assert infer_gripper_status(0.1, "close") == "closed_empty"
    assert infer_gripper_status(3.8, "close") == "holding_object"
    assert infer_gripper_status(7.8, "close") == "closed_empty"

    res = execute_command(None, None, native_budget=100)
    assert res["done"] is True
    assert res["outcome"] == "parse"
    assert res["reward"] == 0.0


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


def test_grpo_std_floor_prevents_all_success_explosion():
    # Group 0: 1/8 cold-start win; Group 1: 8/8 all-success with small length deltas
    rewards = torch.tensor(
        [0.92, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        + [1.0, 0.99, 0.97, 0.96, 0.95, 0.93, 0.90, 0.87],
        dtype=torch.float32,
    )
    idx_to_traj = list(range(16))

    adv_vanilla = compute_grpo_turn_advantages(
        rewards,
        group_size=8,
        idx_to_traj=idx_to_traj,
        advantage_mode="trajectory",
        grpo_std_floor=0.0,
    )
    adv_floored = compute_grpo_turn_advantages(
        rewards,
        group_size=8,
        idx_to_traj=idx_to_traj,
        advantage_mode="trajectory",
        grpo_std_floor=0.25,
    )

    # Cold-start group (std ~0.325 > 0.25) must be identical!
    assert torch.allclose(adv_vanilla[:8], adv_floored[:8], atol=1e-5)
    assert float(adv_floored[0]) > 2.4

    # All-success group (std ~0.044) explodes under vanilla (~1.7) but stays gentle under floor (<=0.35)!
    assert float(adv_vanilla[8:].abs().max()) > 1.5
    assert float(adv_floored[8:].abs().max()) < 0.35
    # Shorter win still has strictly higher advantage than longer win.
    assert float(adv_floored[8]) > float(adv_floored[15])

    # Dynamic wrapper & kwargs forwarding
    loss_mask = [torch.tensor([False, True, True]) for _ in range(16)]
    batch = {
        "rewards": rewards,
        "response_mask": loss_mask,
        "idx_to_traj": idx_to_traj,
    }
    alg_cfg = {
        "adv_type": "grpo_dynamic",
        "group_size": 8,
        "advantage_mode": "trajectory",
        "grpo_std_floor": 0.25,
    }
    kw = build_dynamic_advantage_kwargs(batch, alg_cfg, task_type="reasoning")
    assert kw["grpo_std_floor"] == 0.25
    dyn_adv, _ = compute_grpo_dynamic_advantages(
        rewards=kw["rewards"],
        loss_mask=kw["loss_mask"],
        group_size=kw["group_size"],
        idx_to_traj=kw["idx_to_traj"],
        advantage_mode=kw["advantage_mode"],
        grpo_std_floor=kw["grpo_std_floor"],
    )
    assert math.isclose(float(dyn_adv[8][1]), float(adv_floored[8]), abs_tol=1e-5)


def test_vlm_agent_loop_mixed_query_error_and_action_turns():
    """End-to-end async loop check: Turn 0 (2 imgs) -> pixel_to_3d (text-only) -> format retry -> move_to -> success."""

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
        'oops</think>\n```json\n{"tool": "move_to"}\n```',  # soft format error #1 -> retry!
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
            return EmbodiedEpisodeSession(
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

    agent = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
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
    # Turn 0: 2 images; Turn 1 (pixel_to_3d reply): text-only (None); Turn 2 (format err): text-only (None); Turn 3 (after move_to): 2 images
    assert recorded_gen_calls[0]["image_data"] == ["img0_a", "img0_w"]
    assert recorded_gen_calls[1]["image_data"] is None
    assert "pixel_to_3d" in recorded_gen_calls[1]["text"]
    assert recorded_gen_calls[2]["image_data"] is None
    assert "invalid_tool_call" in recorded_gen_calls[2]["text"]
    assert recorded_gen_calls[3]["image_data"] == ["img1_a", "img1_w"]
    assert "reached" in recorded_gen_calls[3]["text"]

    # Reward has length penalty applied smoothly (strictly in [0.85, 1.0])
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


def test_assemble_multimodal_trajectory_mixed_image_and_text_only_turns():
    """Verify real Qwen3.8 AutoProcessor + read-side assembly on 2-img -> text-only -> 2-img turns."""
    from pathlib import Path

    model_path = Path("/home/ubuntu/guozhen/models/Qwen3.8-27B")
    if not model_path.exists():
        pytest.skip("Qwen3.8-27B processor not present on this host")

    from transformers import AutoProcessor

    from rlinf.data.multimodal_episode import render_incremental_user_delta
    from rlinf.workers.rollout.session_server.multimodal_assembly import (
        assemble_multimodal_trajectory,
    )
    from rlinf.workers.rollout.session_server.payload import PayloadPart

    proc = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    tok = proc.tokenizer
    tkwargs = {"enable_thinking": True, "reasoning_effort": "xhigh"}

    img_a = encode_rgb_to_png_b64(np.full((64, 64, 3), 80, dtype=np.uint8))
    img_b = encode_rgb_to_png_b64(np.full((64, 64, 3), 160, dtype=np.uint8))
    state = {
        "arm": {"x": 30.0, "y": 0.0, "z": 25.0, "roll": 3.14, "pitch": 0.0, "yaw": 0.0},
        "gripper": {"width": 8.0},
    }
    fb = {
        "outcome": "reached",
        "actual_delta_cm": {"dx": 5.0, "dy": 0.0, "dz": 0.0},
        "gripper_status": "open",
        "budget_left_pct": 90,
    }

    u0 = {
        "role": "user",
        "content": build_user_content(state, [img_a, img_b], budget_left_pct=100),
    }
    t0 = proc.apply_chat_template(
        [{"role": "system", "content": system_prompt("pick up the bowl")}, u0],
        tokenize=False,
        add_generation_prompt=True,
        **tkwargs,
    )
    out0_txt = (
        'thinking</think>\n```json\n{"tool": "pixel_to_3d", "points": [{"camera": "agentview", "u": 500, "v": 500}]}\n```'
        + (tok.eos_token or "")
    )
    out0_ids = tok.encode(out0_txt, add_special_tokens=False)

    u1 = {
        "role": "user",
        "content": build_tool_reply_content(
            {
                "tool_result": "pixel_to_3d",
                "points": [{"pos_cm": {"x": 40.0, "y": 0.0, "z": 5.0}}],
            }
        ),
    }
    _, d1 = render_incremental_user_delta(proc, u1, tkwargs)
    out1_txt = (
        'moving</think>\n```json\n{"tool": "move_to", "x": 40.0, "y": 0.0, "z": 15.0}\n```'
        + (tok.eos_token or "")
    )
    out1_ids = tok.encode(out1_txt, add_special_tokens=False)

    u2 = {
        "role": "user",
        "content": build_user_content(state, [img_a, img_b], feedback=fb),
    }
    _, d2 = render_incremental_user_delta(proc, u2, tkwargs)
    out2_txt = (
        'closing</think>\n```json\n{"tool": "set_gripper", "state": "close"}\n```'
        + (tok.eos_token or "")
    )
    out2_ids = tok.encode(out2_txt, add_special_tokens=False)

    parts = [
        PayloadPart(
            group_id=0,
            traj_index=0,
            turn_index=0,
            input_ids=[],
            delta_text=t0,
            image_data=[img_a, img_b],
            output_ids=out0_ids,
            output_text=out0_txt,
            logprobs=[-0.1] * len(out0_ids),
            finish_reason="stop",
            version_start=0,
            weight_version=0,
        ),
        PayloadPart(
            group_id=0,
            traj_index=0,
            turn_index=1,
            input_ids=[],
            delta_text=d1,
            image_data=None,
            output_ids=out1_ids,
            output_text=out1_txt,
            logprobs=[-0.1] * len(out1_ids),
            finish_reason="stop",
            version_start=0,
            weight_version=0,
        ),
        PayloadPart(
            group_id=0,
            traj_index=0,
            turn_index=2,
            input_ids=[],
            delta_text=d2,
            image_data=[img_a, img_b],
            output_ids=out2_ids,
            output_text=out2_txt,
            logprobs=[-0.1] * len(out2_ids),
            finish_reason="stop",
            version_start=0,
            weight_version=0,
        ),
    ]
    seq = assemble_multimodal_trajectory(
        group_id=0,
        traj_index=0,
        trained_turns=parts,
        kept_lens={0: len(out0_ids), 1: len(out1_ids), 2: len(out2_ids)},
        ended={0: False, 1: False, 2: True},
        reward=0.95,
        return_logprobs=True,
        processor=proc,
    )
    assert sum(seq["response_mask"]) == len(out0_ids) + len(out1_ids) + len(out2_ids)
    assert seq["multi_modal_inputs"]["image_grid_thw"].shape[0] == 4
    assert len(seq["rollout_logprobs"]) == seq["response_length"]


def test_vlm_agent_loop_converts_transient_5xx_to_group_discarded():
    import asyncio
    import base64

    from rlinf.agents.embodied.protocol import chat_template_kwargs
    from rlinf.utils.http_client import HTTPStatusError
    from rlinf.workers.agent.agent_loop import GroupDiscarded, SessionBinding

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

    def _make_agent(status_code: int):
        agent = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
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
                return EmbodiedEpisodeSession(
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
                raise HTTPStatusError(
                    f"POST /sessions/s0/generate failed with HTTP {status_code}",
                    status_code,
                    f"upstream {status_code}",
                )

        agent._env_router = _FakeRouter()
        agent.session_proxy = _FailingClient()
        return agent

    binding = SessionBinding(group_id=12, traj_index=0, session_id="s0")

    for code in (500, 503):
        with pytest.raises(GroupDiscarded, match=f"generate_http_{code}"):
            asyncio.run(_make_agent(code).run_session_trajectory(binding, [], {}))

    assert recorded_calls
    assert recorded_calls[0]["input_ids"] == [
        99,
        ord("P"),
        ord("R"),
        ord("O"),
        ord("M"),
    ]

    with pytest.raises(HTTPStatusError) as exc_info:
        asyncio.run(_make_agent(400).run_session_trajectory(binding, [], {}))
    assert exc_info.value.status == 400


def test_vlm_agent_loop_cancel_during_session_start_closes_env():
    async def _run():
        start_entered = asyncio.Event()
        events: list[str] = []

        class _BlockingEnvClient:
            async def health(self):
                return {
                    "status": "ok",
                    "slots": [{"url": "http://shard0:8000", "slot_id": 0}],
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

        agent = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
        agent.session_proxy = object()
        agent.tokenizer = type("Tok", (), {"eos_token_id": 2})()
        agent._env_router = EmbodiedEnvRouter(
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

    # Single-arm, dual-arm, gripper, and pixel_to_3d commands for RoboDojo.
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

    # Multi-env config resolution maps aliases and avoids VenvSandbox double-wrapping for RoboDojo.
    envs_cfg = resolve_embodied_envs_cfg(
        {
            "envs": {
                "libero": {
                    "env_type": "libero_vlm",
                    "num_slots": 16,
                    "mix_weight": 0.5,
                    "specs": [
                        {"task_suite_name": "libero_goal", "task_id": 0, "trial_id": 0},
                        {"task_suite_name": "libero_goal", "task_id": 1, "trial_id": 0},
                    ],
                },
                "robodojo": {
                    "env_type": "robot_use_robodojo",
                    "num_slots": 32,
                    "mix_weight": 0.5,
                    "tasks": ["put_bottles_into_dustbin"],
                    "num_layouts_per_task": 2,
                    "python_interpreter_path": "/opt/venv-robodojo/bin/python",
                },
            }
        }
    )
    assert envs_cfg["libero"]["env_type"] == "robot_use_libero"
    assert envs_cfg["robodojo"]["env_type"] == "robot_use_robodojo"
    assert _build_sandbox(envs_cfg["robodojo"], {}) is None

    rd_specs = build_robodojo_task_specs(
        ["put_bottles_into_dustbin"], num_layouts_per_task=3
    )
    assert len(rd_specs) == 3
    assert [s["layout_id"] for s in rd_specs] == [0, 1, 2]

    mixed = build_multi_env_task_specs(envs_cfg)
    assert len(mixed) == 4
    assert sum(1 for s in mixed if s["embodiment"] == "libero") == 2
    assert sum(1 for s in mixed if s["embodiment"] == "robodojo") == 2

    ds = EmbodiedTaskDataset(envs_cfg=envs_cfg, min_size=8)
    assert len(ds) >= 8
    assert ds.robodojo_task_layouts == {"put_bottles_into_dustbin": [0, 1]}


def test_open_episode_timeout_cancels_group_and_cancelled_409_does_not_retry():
    from rlinf.scheduler.connection.http import RPCError

    async def _run():
        events: list[str] = []

        class _TimeoutClient:
            async def health(self):
                return {
                    "status": "ok",
                    "slots": [{"url": "http://shard0:8000", "slot_id": 0}],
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

        router = EmbodiedEnvRouter(
            {"robodojo": "http://head:8000"},
            client_factory=lambda url, timeout: _TimeoutClient(),
        )
        with pytest.raises(TimeoutError):
            await router.open_episode("robodojo", {}, group_id=7, group_size=8)
        assert events == ["close", "timeout_reset", "cancel_group:7", "close"]

        # Cancelled/expired 409 must fail fast without retrying or calling cancel_group.
        retry_events: list[str] = []

        class _CancelledLeaseClient:
            async def health(self):
                return {
                    "status": "ok",
                    "slots": [{"url": "http://shard0:8000", "slot_id": 0}],
                    "meta": {"spec": {"group_pinned": True, "embodiment": "robodojo"}},
                }

            async def reset(self, *, options=None, group_id=None):
                del options, group_id
                retry_events.append("reset")
                raise RPCError(
                    409, "Lease 'abc' was cancelled or expired during reset."
                )

            async def cancel_group(self, group_id: str):
                retry_events.append(f"cancel_group:{group_id}")
                return 0

            async def close(self):
                retry_events.append("close")

        router2 = EmbodiedEnvRouter(
            {"robodojo": "http://head:8000"},
            slot_wait_timeout_s=5.0,
            client_factory=lambda url, timeout: _CancelledLeaseClient(),
        )
        with pytest.raises(RPCError):
            await router2.open_episode("robodojo", {}, group_id=9, group_size=8)
        assert retry_events == ["close", "reset", "close"]

    asyncio.run(_run())


def test_vlm_agent_loop_discards_rpc_and_transport_5xx_and_tracks_exact_tokens():
    """RPCError/TransportError 5xx from HTTPClient must convert to GroupDiscarded,
    4xx must still propagate, exact prompt_tokens must bound remaining_budget,
    extra_fields_train must tag is_robodojo, and RoboDojo prompt must instruct
    returning both arms to their Turn 0 poses.
    """
    import asyncio
    import base64

    from rlinf.agents.embodied.protocol import chat_template_kwargs, system_prompt
    from rlinf.scheduler.connection.http import RPCError
    from rlinf.scheduler.transport.errors import TransportError
    from rlinf.workers.agent.agent_loop import GroupDiscarded, SessionBinding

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

        agent = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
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
                return EmbodiedEpisodeSession(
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

        # 1. RPCError 503 -> GroupDiscarded
        async def _rpc_503(*_a, **_kw):
            raise RPCError(503, "MediaStoreCapacityError")

        with pytest.raises(GroupDiscarded) as exc_503:
            await _make_agent(_rpc_503).run_session_trajectory(
                binding, [], {"env_name": "robodojo"}
            )
        assert "generate_http_503" in str(exc_503.value)

        # 2. TransportError (no status) -> GroupDiscarded
        async def _transport_err(*_a, **_kw):
            raise TransportError("connection reset by peer")

        with pytest.raises(GroupDiscarded) as exc_tr:
            await _make_agent(_transport_err).run_session_trajectory(
                binding, [], {"env_name": "robodojo"}
            )
        assert "TransportError" in str(exc_tr.value)

        # 3. RPCError 400 -> propagates (not masked as transient)
        async def _rpc_400(*_a, **_kw):
            raise RPCError(400, "bad request")

        with pytest.raises(RPCError):
            await _make_agent(_rpc_400).run_session_trajectory(
                binding, [], {"env_name": "robodojo"}
            )

        # 4. Exact prompt_tokens caps budget against max_seq_length & emits is_robodojo=1.0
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
        # prompt_tokens (197) + output_ids (3) == 200 == max_seq_length -> stops on Turn 0!
        assert len(seen_max_new) == 1
        assert reward == 0.0
        assert close_fields["extra_fields_train"]["is_robodojo"] == [1.0]

        # 5. Normal completion under budget emits reward=1.0 and is_robodojo=0.0 for libero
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
    """RoboDojoCohortProcess reads RewardManager milestone progress cleanly,
    EmbodiedEpisodeSession forwards progress_score, and EmbodiedVLMAgentLoopWorker
    shapes incomplete trajectories strictly below full-success length-penalized reward
    while keeping binary episode_success unpolluted.
    """
    import asyncio
    import base64
    from types import SimpleNamespace

    from rlinf.agents.embodied.env_client import EmbodiedEpisodeSession
    from rlinf.agents.embodied.vlm_agent_loop import EmbodiedVLMAgentLoopWorker
    from rlinf.envs.robot_use.robodojo.process import RoboDojoCohortProcess
    from rlinf.workers.agent.agent_loop import SessionBinding

    # 1. RoboDojoCohortProcess._read_progress_scores reads ungated _score_for_env.
    proc = RoboDojoCohortProcess.__new__(RoboDojoCohortProcess)
    proc._num_envs = 3

    class _FakeRewardManager:
        def _score_for_env(self, idx: int, reward_val: float) -> float:
            assert reward_val == 1.0
            return [0.0, 40.0, 100.0][idx]

    proc.cohort = SimpleNamespace(
        _backend=SimpleNamespace(
            env=SimpleNamespace(reward_manager=_FakeRewardManager())
        )
    )
    assert proc._read_progress_scores() == pytest.approx([0.0, 0.4, 1.0])

    # Fallback to get_score() when _score_for_env is absent.
    proc.cohort = SimpleNamespace(
        _backend=SimpleNamespace(
            env=SimpleNamespace(
                reward_manager=SimpleNamespace(get_score=lambda: [10.0, 25.0, 120.0])
            )
        )
    )
    assert proc._read_progress_scores() == pytest.approx([0.1, 0.25, 1.0])

    # 2. EmbodiedEpisodeSession.step forwards progress_score and task_score.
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

        sess = EmbodiedEpisodeSession(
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

        # 3. EmbodiedVLMAgentLoopWorker shaping across partial / full / format-error / budget-cut cases.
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

            w = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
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

        # 3a. Partial progress (2/4 bottles = 0.25 -> 0.125), binary success stays 0.0.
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

        # 3b. 100% object milestones WITHOUT return-to-origin (progress=1.0, success=False)
        # gives 0.50, strictly below worst-case length-penalized full success (0.85).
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

        # 3c. Full success at cap_tokens (60000) gets 0.85 > 0.50 (strict dominance).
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

        # 3d. Token budget cut after partial step retains best_progress_score.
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

        # 3e. Format error termination resets progress credit to 0.0.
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
    from rlinf.agents.embodied.vlm_agent_loop import _EpisodeTimingStats, _sum_timing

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
    # Window resets after logging; other envs accumulate independently.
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

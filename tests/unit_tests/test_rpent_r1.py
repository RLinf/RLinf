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

"""Unit and live-HTTP end-to-end tests for RLinf's RPent R1 black-box integration."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import io
import json
import socket
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import httpx
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from rlinf.agents.rpent import (
    RPentAgentLoopWorker,
    RPentEpisodePool,
    RPentMultiTaskDataset,
    RPentTaskDataset,
    apply_rpent_buffer_defaults,
    compute_rpent_episode_reward,
    create_rpent_datasets,
    parse_rpent_simulators,
    score_rpent_episode,
    validate_rpent_endpoints,
    validate_rpent_pool_capacity,
)
from rlinf.config import validate_cfg
from rlinf.workers.agent.agent_loop import GroupDiscarded
from rlinf.workers.rollout.session_server.agentic_entry import AgenticEntry
from rlinf.workers.rollout.session_server.assembly import assemble_group_payload
from rlinf.workers.rollout.session_server.chat_completions import ChatCompletions
from rlinf.workers.rollout.session_server.http_server import build_http_server
from rlinf.workers.rollout.session_server.payload import (
    GroupPayload,
    PayloadWriter,
)
from rlinf.workers.rollout.session_server.proxy import (
    HttpSessionProxy,
    SessionEndpointSpec,
)
from rlinf.workers.rollout_buffer.difficulty_sampler import (
    DifficultySampler,
    DifficultySamplerConfig,
)

_CONFIG_DIR = (
    Path(__file__).resolve().parents[2] / "examples" / "agent" / "rpent" / "config"
)


def _async_test(coro_fn):
    """Run an async test via ``asyncio.run`` without requiring pytest-asyncio."""

    @functools.wraps(coro_fn)
    def _wrapper(*args, **kwargs):
        return asyncio.run(coro_fn(*args, **kwargs))

    return _wrapper


def _make_png(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0
    unk_token_id = None
    eos_token = "<|im_end|>"
    is_fast = True
    vision_start_token_id = 10
    image_token_id = 11
    vision_end_token_id = 12
    all_special_ids = [0, 1, 2, 3, 4, 5, 10, 11, 12]

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<|endoftext|>": 3,
            "<think>": 4,
            "</think>": 5,
            "<|vision_start|>": 10,
            "<|image_pad|>": 11,
            "<|vision_end|>": 12,
        }
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self._next_id = 100

    def _tok(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = self._next_id
            self._inv[self._next_id] = piece
            self._next_id += 1
        return self._vocab[piece]

    def convert_tokens_to_ids(self, token: str):
        return self._vocab.get(token, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        specials = (
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
        )
        ids: list[int] = []
        pos = 0
        while pos < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, pos):
                    ids.append(self._vocab[sp])
                    pos += len(sp)
                    matched = True
                    break
            if not matched:
                end = pos + 1
                while end < len(text) and not any(
                    text.startswith(sp, end) for sp in specials
                ):
                    if text[end] in " \n":
                        end += 1
                        break
                    end += 1
                ids.append(self._tok(text[pos:end]))
                pos = end
        return ids

    def decode(
        self, ids: list[int], skip_special_tokens: bool = False, **_kwargs
    ) -> str:
        out = []
        for idx in ids:
            piece = self._inv.get(idx, "")
            if skip_special_tokens and idx in (0, 1, 2, 3):
                continue
            out.append(piece)
        return "".join(out)

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tools=None,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        return_dict: bool = False,
        **kwargs,
    ) -> list[int] | str:
        del return_dict, kwargs
        rendered: list[str] = []
        if tools:
            rendered.append(
                f"<|im_start|>tools\n{json.dumps(tools, sort_keys=True)}<|im_end|>\n"
            )
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                body = "".join(
                    "<|vision_start|><|image_pad|><|vision_end|>"
                    if "image_url" in item or item.get("type") in ("image", "image_url")
                    else str(item.get("text", ""))
                    for item in content
                )
            else:
                body = str(content or "")
            reasoning = msg.get("reasoning_content")
            if reasoning:
                body = f"<think>{reasoning}</think>{body}"
            if msg.get("tool_calls"):
                body = f"{body}{json.dumps(msg['tool_calls'], sort_keys=True)}"
            rendered.append(f"<|im_start|>{msg['role']}\n{body}<|im_end|>\n")
        if add_generation_prompt:
            rendered.append("<|im_start|>assistant\n")
        text = "".join(rendered)
        return self.encode(text) if tokenize else text


class _FakePutWork:
    def async_wait(self):
        async def _done():
            return None

        return _done()


class _FakePayloadChannel:
    name = "payload_0"

    def __init__(self) -> None:
        self.parts: dict[str, list] = {}

    def put(self, item, *, key: str, async_op: bool = True, **_kwargs):
        del async_op
        self.parts.setdefault(key, []).append(item)
        return _FakePutWork()


class _StubImageProcessor:
    def __init__(self, patch_size: int = 16, merge_size: int = 2) -> None:
        self.patch_size = patch_size
        self.merge_size = merge_size
        self.size = {"shortest_edge": 56 * 56, "longest_edge": 16 * 16 * 4 * 12800}

    def __call__(self, images, return_tensors="pt", size=None, device="cpu"):
        del return_tensors, size, device
        img = images[0]
        factor = self.patch_size * self.merge_size
        grid_h = max(1, round(img.height / factor)) * self.merge_size
        grid_w = max(1, round(img.width / factor)) * self.merge_size
        return {
            "pixel_values": torch.zeros((grid_h * grid_w, 8), dtype=torch.float32),
            "image_grid_thw": torch.tensor([[1, grid_h, grid_w]], dtype=torch.long),
        }


def _make_stub_agentic_tokenizer(tokenizer: _FakeTokenizer):
    from rlinf.agents.tokenization.agentic_tokenizer import Qwen35AgenticTokenizer

    agentic = Qwen35AgenticTokenizer.__new__(Qwen35AgenticTokenizer)
    agentic.tokenizer = tokenizer
    agentic.chat_template_kwargs = {}
    agentic.reasoning_start_token_id = 4
    agentic.reasoning_end_token_id = 5
    return agentic


def _make_stub_worker(cfg, proxy: HttpSessionProxy) -> RPentAgentLoopWorker:
    """Instantiate RPentAgentLoopWorker without launching a Ray worker."""
    worker = object.__new__(RPentAgentLoopWorker)
    worker.cfg = cfg
    worker.tokenizer = _FakeTokenizer()
    worker.session_proxy = proxy
    worker._agent_output_channel = None
    worker._early_close_trajectories = bool(
        OmegaConf.select(cfg, "session_server.early_close_trajectories", default=False)
    )
    worker._verify_assembly = False
    worker._session_binding = contextvars.ContextVar("session_binding", default=None)
    worker._rank = 0
    worker._cluster_node_rank = 0
    worker._configure_rpent(cfg)
    worker._episode_timeout_s = float(
        OmegaConf.select(cfg, "agentloop.episode_timeout_s", default=60.0)
    )
    worker._model_timeout_s = 30.0
    worker._pool = RPentEpisodePool(
        tool_timeout_s=float(
            OmegaConf.select(cfg, "tools.rpent.tool_timeout_s", default=15.0)
        ),
        open_timeout_s=OmegaConf.select(
            cfg, "tools.rpent.open_timeout_s", default=15.0
        ),
        episodes_per_worker=OmegaConf.select(
            cfg, "tools.rpent.episodes_per_worker", default=None
        ),
        max_open_retries=int(
            OmegaConf.select(cfg, "agentloop.max_infra_retries", default=2)
        ),
        retry_backoff_s=float(
            OmegaConf.select(cfg, "agentloop.infra_retry_backoff_s", default=0.0)
        ),
        failover_cooldown_s=float(
            OmegaConf.select(cfg, "tools.rpent.failover_cooldown_s", default=15.0)
        ),
        rank=worker._rank,
    )
    return worker


class TestRPentRewardsAndScoring:
    """Verify exact reward, truncation, protocol, and RoboPaint semantics."""

    def test_success_and_length_penalty_phi(self):
        res = compute_rpent_episode_reward(
            native_success=True,
            response_truncated=False,
            turn_response_lengths=[1000, 5632, 2000],
            environment="libero",
            length_penalty_soft_tokens=3072,
            length_penalty_max_tokens=8192,
            length_penalty_coef=0.15,
            truncation_penalty=-0.1,
            protocol_penalty=None,
        )
        expected_phi = (5632 - 3072) / (8192 - 3072)
        assert res["length_penalty_phi"] == pytest.approx(expected_phi)
        assert res["task_reward"] == 1.0
        assert res["reward"] == pytest.approx(1.0 - 0.15 * expected_phi)

    def test_truncation_penalty_and_protocol_penalty_null_vs_value(self):
        trunc = score_rpent_episode(
            environment="robotwin",
            reason="response_truncated",
            native_success=False,
            outcome=None,
            progress_score=0.8,
            turn_response_lengths=[8192],
            process_reward_envs={"robotwin"},
            length_penalty_coef=0.15,
            truncation_penalty=-0.1,
            protocol_penalty=None,
        )
        assert trunc["response_truncated"] is True
        assert trunc["progress_score"] == 0.0
        assert trunc["task_reward"] == 0.0
        assert trunc["reward"] == pytest.approx(-0.1)

        # Normal plain-text finish is NOT a protocol failure and keeps process reward.
        plain = score_rpent_episode(
            environment="robolab",
            reason="planner_completed",
            native_success=False,
            outcome=None,
            progress_score=0.6,
            turn_response_lengths=[500],
            process_reward_envs={"robolab"},
            process_reward_cap=0.5,
            length_penalty_coef=0.15,
            truncation_penalty=-0.1,
            protocol_penalty=None,
        )
        assert plain["protocol_failed"] is False
        assert plain["abnormal_termination"] is False
        assert plain["task_reward"] == pytest.approx(0.3)
        assert plain["reward"] == pytest.approx(0.3)

        # Protocol failure with protocol_penalty=None zeros progress reward, reward=0.0.
        proto_null = score_rpent_episode(
            environment="robolab",
            reason="tool_arguments",
            native_success=False,
            outcome=None,
            progress_score=0.6,
            turn_response_lengths=[500],
            process_reward_envs={"robolab"},
            protocol_penalty=None,
        )
        assert proto_null["protocol_failed"] is True
        assert proto_null["progress_score"] == 0.0
        assert proto_null["reward"] == 0.0

        # Protocol failure with explicit penalty returns protocol_penalty.
        proto_pen = score_rpent_episode(
            environment="robolab",
            reason="tool_name",
            native_success=False,
            outcome=None,
            progress_score=0.6,
            turn_response_lengths=[500],
            protocol_penalty=-0.25,
        )
        assert proto_pen["reward"] == pytest.approx(-0.25)

    def test_robopaint_continuous_reward_and_sampling_score_threshold(self):
        high = score_rpent_episode(
            environment="robopaint",
            reason="submit_painting",
            native_success=False,
            outcome={"reward": 0.72, "termination_reason": "submit_painting"},
            progress_score=None,
            turn_response_lengths=[4096],
            length_penalty_soft_tokens=3072,
            length_penalty_max_tokens=8192,
            length_penalty_coef=0.15,
            truncation_penalty=-0.1,
        )
        expected_phi = (4096 - 3072) / (8192 - 3072)
        assert high["success"] is True
        assert high["task_reward"] == pytest.approx(0.72)
        assert high["reward"] == pytest.approx(0.72 - 0.15 * expected_phi)
        assert high["sampling_score"] == 1.0

        low = score_rpent_episode(
            environment="robopaint",
            reason="submit_painting",
            native_success=False,
            outcome={"reward": 0.35, "termination_reason": "submit_painting"},
            progress_score=None,
            turn_response_lengths=[1000],
            length_penalty_coef=0.15,
            truncation_penalty=-0.1,
        )
        assert low["success"] is False
        assert low["task_reward"] == pytest.approx(0.35)
        assert low["sampling_score"] == 0.0


class TestRPentDatasetsAndConfigs:
    """Verify multi-env dataset wiring, DifficultySampler keys, and Hydra configs."""

    def test_multitask_dataset_and_subtask_keys(self, tmp_path: Path):
        libero_jsonl = tmp_path / "libero.jsonl"
        robotwin_jsonl = tmp_path / "robotwin.jsonl"
        libero_jsonl.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "prompt": "pick cup",
                            "answer": json.dumps(
                                {
                                    "environment": "libero",
                                    "suite": "libero_spatial",
                                    "task": 0,
                                    "seed": 1,
                                }
                            ),
                            "query_id": "libero_spatial-t0-state1",
                        }
                    ),
                    json.dumps(
                        {
                            "prompt": "pick bowl",
                            "answer": json.dumps(
                                {
                                    "environment": "libero",
                                    "suite": "libero_spatial",
                                    "task": 0,
                                    "seed": 2,
                                }
                            ),
                            "query_id": "libero_spatial-t0-state2",
                        }
                    ),
                ]
            )
            + "\n"
        )
        robotwin_jsonl.write_text(
            json.dumps(
                {
                    "prompt": "handover block",
                    "answer": json.dumps(
                        {
                            "environment": "robotwin",
                            "task_name": "handover_block",
                            "seed": 7,
                        }
                    ),
                    "query_id": "handover_block-7",
                }
            )
            + "\n"
        )
        cfg = OmegaConf.create(
            {
                "runner": {"async_mode": True},
                "algorithm": {"group_size": 8},
                "data": {
                    "max_prompt_length": 64,
                    "rollout_batch_size": 4,
                    "prompt_key": "prompt",
                    "answer_key": "answer",
                    "apply_chat_template": False,
                    "val_data_paths": None,
                },
                "env": {
                    "rpent": {
                        "libero": {
                            "endpoint": "http://127.0.0.1:28561",
                            "train_data_paths": str(libero_jsonl),
                            "rollout_episodes": 16,
                            "sampling_episodes": 32,
                        },
                        "robotwin": {
                            "endpoint": "http://127.0.0.1:28562",
                            "train_data_paths": str(robotwin_jsonl),
                            "rollout_episodes": 16,
                            "sampling_episodes": 32,
                        },
                    }
                },
            }
        )
        specs = parse_rpent_simulators(cfg)
        apply_rpent_buffer_defaults(cfg, specs)
        assert dict(cfg.rollout_buffer.min_groups_per_task) == {
            "libero": 2,
            "robotwin": 2,
        }
        assert dict(cfg.rollout_buffer.max_inflight_episodes_per_task) == {
            "libero": 32,
            "robotwin": 32,
        }

        train_ds, val_ds = create_rpent_datasets(cfg, _FakeTokenizer(), specs)
        assert val_ds is None
        assert isinstance(train_ds, RPentMultiTaskDataset)
        assert len(train_ds) == 3
        assert isinstance(train_ds.task_datasets["libero"], RPentTaskDataset)
        assert train_ds.task_datasets["libero"].get_subtask_keys() == [
            "libero_spatial:t0",
            "libero_spatial:t0",
        ]
        assert train_ds.task_datasets["robotwin"].get_subtask_keys() == [
            "handover_block"
        ]

        sampler = DifficultySampler(
            train_ds.task_datasets["libero"],
            DifficultySamplerConfig(enabled=True),
            seed=7,
        )
        idx = sampler.sample_index(current_step=0)
        assert idx in (0, 1)

    @pytest.mark.parametrize(
        "config_name,num_nodes,gpus_per_node",
        [
            ("train_qwen3.5_4b_rpent_libero", 1, 4),
            ("train_qwen3.5_4b_rpent_libero_robotwin", 1, 4),
            ("train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu", 8, 8),
            ("train_qwen3.8_27b_rpent_async_grpo_stage2_7env_128gpu", 16, 8),
        ],
    )
    def test_hydra_configs_validate_cleanly(
        self, config_name: str, num_nodes: int, gpus_per_node: int
    ):
        with initialize_config_dir(version_base="1.1", config_dir=str(_CONFIG_DIR)):
            cfg = compose(config_name=config_name)
        simulators = parse_rpent_simulators(cfg)
        apply_rpent_buffer_defaults(cfg, simulators)

        from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo
        from rlinf.scheduler.hardware import Accelerator, HardwareInfo, HardwareResource

        nodes = [
            NodeInfo(
                node_labels=[],
                node_rank=r,
                ray_id=f"ray-{r}",
                node_ip=f"10.0.0.{r + 1}",
                num_cpus=32,
                python_interpreter_path="/usr/bin/python3",
                default_env_vars={},
                env_vars={},
                hardware_resources=[
                    HardwareResource(
                        type=Accelerator.HW_TYPE,
                        infos=[
                            HardwareInfo(type=Accelerator.HW_TYPE, model="NV_GPU:Mock")
                            for _ in range(gpus_per_node)
                        ],
                    )
                ],
            )
            for r in range(num_nodes)
        ]
        default_group = NodeGroupInfo(
            label=NodeGroupInfo.DEFAULT_GROUP_LABEL,
            nodes=nodes,
            hardware_type=Accelerator.HW_TYPE,
        )
        fake_cluster = SimpleNamespace(
            num_nodes=num_nodes,
            num_accelerators=num_nodes * gpus_per_node,
            num_accelerators_in_cluster=num_nodes * gpus_per_node,
            get_node_info=lambda r: nodes[r],
            get_node_num_accelerators=lambda _r: gpus_per_node,
            get_node_group=lambda _label=None: default_group,
            get_node_id_from_accel_id=lambda a: a // gpus_per_node,
            global_accel_id_to_local_accel_id=lambda a: a % gpus_per_node,
            accelerator_ranks=[
                list(range(r * gpus_per_node, (r + 1) * gpus_per_node))
                for r in range(num_nodes)
            ],
        )

        def _stub_validate_megatron_cfg(actor_cfg):
            from omegaconf import open_dict

            with open_dict(actor_cfg.model):
                actor_cfg.model.setdefault("padded_vocab_size", 248320)
            return actor_cfg

        import sys

        with (
            mock.patch("rlinf.config.Cluster", return_value=fake_cluster),
            mock.patch(
                "rlinf.config.validate_model_cfg_by_hf_config",
                side_effect=lambda c, *a, **k: c,
            ),
            mock.patch(
                "rlinf.config.validate_megatron_cfg",
                side_effect=_stub_validate_megatron_cfg,
            ),
            mock.patch.dict(sys.modules, {"sglang_router": SimpleNamespace()}),
            mock.patch(
                "transformers.AutoConfig.from_pretrained",
                return_value=SimpleNamespace(
                    model_type="qwen3_5",
                    architectures=["Qwen3_5ForConditionalGeneration"],
                ),
            ),
        ):
            validated = validate_cfg(cfg)

        assert validated.runner.async_mode is True
        assert validated.session_server.enable is True
        assert validated.session_server.strict_chat_prefix is True
        assert validated.algorithm.importance_sampling_fix is True
        assert validated.algorithm.importance_sampling_clip == pytest.approx(2.0)
        assert validated.algorithm.importance_sampling_mask_low == pytest.approx(0.2)
        assert validated.algorithm.importance_sampling_mask_high == pytest.approx(5.0)
        assert validated.algorithm.grpo_normalize_std is False
        assert validated.algorithm.n_minibatches == 2
        assert validated.actor.model.load_mtp is False
        assert validated.rollout.sglang.tool_call_parser == "qwen3_coder"
        assert validated.agentloop.history_compaction.max_tokens == 48000
        assert validated.agentloop.history_compaction.keep_messages == 6
        assert validated.agentloop.history_compaction.keep_recent_images == 2
        assert validated.agentloop.history_compaction.keep_recent_thinking == 2
        assert validated.agentloop.history_compaction.preserve_opening_images is True

    def test_bypass_algo_overlay_and_sgl0522_companion_flags(self):
        with initialize_config_dir(version_base="1.1", config_dir=str(_CONFIG_DIR)):
            cfg_bypass = compose(
                config_name="train_qwen3.5_4b_rpent_libero",
                overrides=["rpent_algo=bypass"],
            )
            cfg_sgl = compose(
                config_name="train_qwen3.8_27b_rpent_async_grpo_stage2_7env_128gpu"
            )
        assert cfg_bypass.algorithm.recompute_logprobs is False
        assert cfg_bypass.algorithm.importance_sampling_fix is False
        assert cfg_bypass.algorithm.n_minibatches == 1
        assert cfg_sgl.rollout.sglang.mamba_scheduler_strategy == "extra_buffer"
        assert cfg_sgl.rollout.sglang.speculative_attention_mode == "decode"
        assert cfg_sgl.rollout.sglang.env.SGLANG_MM_PRECOMPUTE_HASH == "1"
        assert cfg_sgl.actor.model.lm_head_chunk_size == 4096


class TestRPentLiveHttpEndToEnd:
    """Live HTTP black-box E2E tests: FastAPI EpisodeService <-> run_r1_session <-> SessionServer."""

    @staticmethod
    def _make_mock_toolkit(
        robot: str, img_open: bytes, img_step: bytes, calls_log: list
    ):
        @dataclass
        class _Obs:
            data: dict
            images: list[bytes]
            execution_uncertain: bool = False

            def to_text(self) -> str:
                return json.dumps(self.data, sort_keys=True)

        class _MockToolkit:
            finalize_on_exit = False
            argument_hints: dict = {}
            image_size: int | None = None
            init_state_id = 0
            truncated = False
            infrastructure_error = None
            sam3_service_errors: list[str] = []

            def __init__(self, task: dict, **options) -> None:
                self._task = task
                self._options = options
                self._solved = False
                self._done = False
                self._step = 0
                calls_log.append(("open", robot, task, options))

            def render_prompts(self, *, max_parallel_read_calls: int = 1):
                return (
                    f"You are an embodied agent for {robot}. Max reads={max_parallel_read_calls}.",
                    f"Task: {self._task.get('prompt', 'solve the task')}",
                )

            def tool_schemas(self) -> list[dict]:
                return [
                    {
                        "type": "function",
                        "function": {
                            "name": "view_env",
                            "description": "Observe camera view.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "camera": {
                                        "type": "string",
                                        "enum": ["agentview"],
                                    }
                                },
                                "required": ["camera"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "execute_actions",
                            "description": "Execute robot action.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "done_now": {"type": "boolean"},
                                },
                                "required": ["done_now"],
                                "additionalProperties": False,
                            },
                        },
                    },
                ]

            def initial_observation(self):
                return _Obs(
                    data={"step": 0, "images": [{"camera": "agentview"}]},
                    images=[img_open],
                )

            def execute_tool(self, name: str, arguments: dict):
                calls_log.append(("tool", robot, name, arguments))
                self._step += 1
                if name == "view_env":
                    return _Obs(
                        data={"step": self._step, "images": [{"camera": "agentview"}]},
                        images=[img_step],
                    )
                if name == "execute_actions":
                    if arguments.get("done_now"):
                        self._solved = True
                        self._done = True
                    return _Obs(
                        data={"step": self._step, "status": "ok"},
                        images=[img_step],
                    )
                raise ValueError(f"Unknown tool {name}")

            def solved(self) -> bool:
                return self._solved

            def progress(self) -> float:
                return 1.0 if self._solved else 0.25

            def completion_result(self):
                if not self._done:
                    return None
                return {
                    "status": "success" if self._solved else "terminated",
                    "success": self._solved,
                    "truncated": False,
                }

        @contextmanager
        def _open_episode(task, *, cache=None, **options):
            del cache
            yield _MockToolkit(task, **options)

        return _open_episode

    @asynccontextmanager
    async def _run_stack(
        self,
        *,
        robot: str,
        scripted_turns: list[dict],
        img_open: bytes,
        img_step: bytes,
        strict_chat_prefix: bool = True,
        max_scored_tokens: int | None = None,
        fail_first_open_429: bool = False,
        group_size: int = 1,
    ):
        pytest.importorskip("rpent.r1.agent")
        import uvicorn
        from rpent.r1.server import create_app

        calls_log: list = []
        open_attempts = {"count": 0}
        raw_open = self._make_mock_toolkit(robot, img_open, img_step, calls_log)

        @contextmanager
        def _maybe_busy_open(task, *, cache=None, **options):
            open_attempts["count"] += 1
            if fail_first_open_429 and open_attempts["count"] == 1:
                from fastapi import HTTPException

                raise HTTPException(429, "Simulator temporarily busy")
            with raw_open(task, cache=cache, **options) as kit:
                yield kit

        app = create_app(robot, _maybe_busy_open, timeout_s=60.0)
        sim_port = _free_port()
        uv_server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=sim_port, log_level="error")
        )
        uv_task = asyncio.create_task(uv_server.serve())
        sim_url = f"http://127.0.0.1:{sim_port}"
        async with httpx.AsyncClient(trust_env=False) as probe:
            for _ in range(100):
                try:
                    r = await probe.get(f"{sim_url}/health")
                    if r.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.02)

        tok = _FakeTokenizer()
        agentic_tok = _make_stub_agentic_tokenizer(tok)
        chat = ChatCompletions(
            agentic_tok,
            "qwen3.5-stub",
            strict_chat_prefix=strict_chat_prefix,
        )

        def _parse_tc(content: str, tools, *, turn_index=None):
            if "<call>" in content and "</call>" in content:
                raw_json = content.split("<call>", 1)[1].split("</call>", 1)[0]
                specs = json.loads(raw_json)
                parsed = [
                    {
                        "id": f"call_{turn_index}_{idx}",
                        "type": "function",
                        "function": {
                            "name": item["name"],
                            "arguments": json.dumps(item["arguments"]),
                        },
                    }
                    for idx, item in enumerate(specs)
                ]
                normal = content.split("<call>", 1)[0]
                return parsed, normal, False
            return None, content, False

        chat._parse_tool_calls = _parse_tc

        class _StubReasoningParser:
            def __init__(self, model_type: str, **_kwargs) -> None:
                del model_type

            def parse_non_stream(self, text: str):
                if "<think>" in text and "</think>" in text:
                    before, rest = text.split("<think>", 1)
                    reasoning, after = rest.split("</think>", 1)
                    return reasoning, before + after
                return "", text

        import sys

        fake_rp_mod = SimpleNamespace(ReasoningParser=_StubReasoningParser)
        fake_sglang_mods = {
            "sglang": SimpleNamespace(),
            "sglang.srt": SimpleNamespace(),
            "sglang.srt.parser": SimpleNamespace(),
            "sglang.srt.parser.reasoning_parser": fake_rp_mod,
        }

        turn_cursor = {"idx": 0}
        forwarded_requests: list[dict] = []

        class _FakeBackendClient:
            async def async_post(
                self,
                path: str,
                body: dict,
                *,
                headers: dict | None = None,
                timeout_s: float | None = None,
            ):
                del path, headers, timeout_s
                idx = turn_cursor["idx"]
                turn_cursor["idx"] += 1
                spec = scripted_turns[idx]
                forwarded_requests.append(dict(body))
                out_text = spec["text"]
                out_ids = tok.encode(out_text) + [tok.eos_token_id]
                lp = [[-0.25, tid] for tid in out_ids]
                raw_ids = body["input_ids"]
                img_tok_id = tok.convert_tokens_to_ids("<|image_pad|>")
                image_data = body.get("image_data") or []
                if image_data:
                    import base64
                    import io

                    from PIL import Image

                    stub_ip = _StubImageProcessor()
                    extra = 0
                    for item in image_data:
                        b64 = (
                            item.split(",", 1)[1]
                            if isinstance(item, str) and "," in item
                            else item
                        )
                        raw_img = (
                            base64.b64decode(b64)
                            if isinstance(b64, str)
                            else bytes(b64)
                        )
                        with Image.open(io.BytesIO(raw_img)) as im:
                            grid = stub_ip([im])["image_grid_thw"][0]
                        n_vis = int(grid[0] * grid[1] * grid[2]) // (
                            stub_ip.merge_size**2
                        )
                        extra += n_vis - 1
                    expanded_prompt_tokens = len(raw_ids) + extra
                else:
                    n_imgs = sum(1 for tid in raw_ids if tid == img_tok_id)
                    expanded_prompt_tokens = len(raw_ids) + n_imgs * 3
                prompt_tokens = int(spec.get("prompt_tokens", expanded_prompt_tokens))
                return {
                    "output_ids": out_ids,
                    "meta_info": {
                        "finish_reason": {"type": spec.get("finish_type", "stop")},
                        "output_token_logprobs": lp,
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": 0,
                        "weight_version": 0,
                    },
                }

        payload_ch = _FakePayloadChannel()
        metrics_store: dict[str, int | float] = {}
        entry_cfg = OmegaConf.create(
            {
                "runner": {"seq_length": 65536},
                "rollout": {
                    "return_logprobs": True,
                    "model": {"model_path": ""},
                    "router": {"max_idle_secs": 600},
                },
                "algorithm": {
                    "group_size": group_size,
                    "sampling_params": {
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "max_new_tokens": 8192,
                    },
                },
                "session_server": {
                    "enable": True,
                    "verify_assembly": False,
                    "strict_chat_prefix": strict_chat_prefix,
                    "minimum_output_tokens": 8192,
                    "max_scored_tokens": max_scored_tokens,
                    "payload_shards": 1,
                    "per_task": {},
                    "chat_template_kwargs": {},
                    "max_media_store_bytes": 64 * 1024 * 1024,
                },
                "agentloop": {
                    "agentic_tokenizer": "qwen35",
                },
            }
        )
        with (
            mock.patch("rlinf.models.tokenization.hf.hf_tokenizer", return_value=tok),
            mock.patch(
                "rlinf.agents.tokenization.agentic_tokenizer.get_agentic_tokenizer",
                return_value=agentic_tok,
            ),
        ):
            entry = AgenticEntry(
                entry_cfg,
                rank=0,
                select_backend_client=lambda _key: _FakeBackendClient(),
                get_min_loaded_version=lambda: 0,
                record_forward=lambda _lat, _tok: None,
                fail_serving=lambda _ctx, exc: (_ for _ in ()).throw(exc),
                metrics=metrics_store,
                generate_timeout_s=30.0,
                sampling_params={
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "max_new_tokens": 8192,
                },
            )
        entry._chat_entry = chat
        entry._payload_writer = PayloadWriter(
            [payload_ch],
            max_pending_bytes=64 * 1024 * 1024,
            put_timeout_s=30.0,
            on_write_failure=lambda *_args: None,
            on_peer_failure=lambda *_args: None,
        )
        delivered: list = []

        class _OutCh:
            def put(self, item, async_op: bool = True):
                del async_op
                delivered.append(item)
                return _FakePutWork()

        entry._agent_output_channel = _OutCh()
        http_srv = build_http_server(
            entry, server_index=0, host="127.0.0.1", port=0, keep_alive_s=15
        )
        session_url = await http_srv.start()
        proxy = HttpSessionProxy(
            [
                SessionEndpointSpec(
                    rank=0,
                    node_rank=0,
                    transport="http",
                    http_url=session_url,
                    request_timeout_s=30.0,
                )
            ]
        )
        proc = SimpleNamespace(
            tokenizer=tok, image_processor=_StubImageProcessor(16, 2)
        )
        try:
            with mock.patch.dict(sys.modules, fake_sglang_mods):
                yield SimpleNamespace(
                    sim_url=sim_url,
                    session_url=session_url,
                    proxy=proxy,
                    entry=entry,
                    payload_ch=payload_ch,
                    delivered=delivered,
                    metrics=metrics_store,
                    calls_log=calls_log,
                    open_attempts=open_attempts,
                    forwarded_requests=forwarded_requests,
                    processor=proc,
                )
        finally:
            await proxy.aclose()
            await http_srv.close()
            uv_server.should_exit = True
            await uv_task

    @_async_test
    async def test_live_http_multiturn_compaction_and_assembly(self):
        """Full live HTTP loop: LIBERO opening + 48k dynamic compaction + success + assembly."""
        img_open = _make_png(64, 64, (200, 30, 30))
        img_step = _make_png(96, 64, (30, 200, 30))
        # Realistic Qwen3.8 SGLang outputs include "\n\n" separator newlines and
        # optional commentary around </think> and <call>; turn 3 exceeds 48000
        # prompt_tokens so RPent compacts history before turn 4.
        scripted = [
            {
                "text": '<think>inspect scene</think>\n\n<call>[{"name": "view_env", "arguments": {"camera": "agentview"}}]</call>',
            },
            {
                "text": '<think>second thought</think>\n\nChecking agentview again.\n\n<call>[{"name": "view_env", "arguments": {"camera": "agentview"}}]</call>',
            },
            {
                "text": '<think>third thought</think>\n\n<call>[{"name": "view_env", "arguments": {"camera": "agentview"}}]</call>',
            },
            {
                "text": '<think>act and finish</think>\n\n<call>[{"name": "execute_actions", "arguments": {"done_now": true}}]</call>',
            },
        ]
        async with self._run_stack(
            robot="libero",
            scripted_turns=scripted,
            img_open=img_open,
            img_step=img_step,
            fail_first_open_429=True,
        ) as env:
            cfg = OmegaConf.create(
                {
                    "runner": {"async_mode": True},
                    "algorithm": {
                        "group_size": 1,
                        "sampling_params": {"max_new_tokens": 8192},
                    },
                    "data": {"rollout_batch_size": 1},
                    "env": {
                        "rpent": {
                            "libero": {
                                "endpoint": env.sim_url,
                                "train_data_paths": "dummy.jsonl",
                            }
                        }
                    },
                    "agentloop": {
                        "max_turns": 10,
                        "max_output_retries": 1,
                        "protocol_penalty": None,
                        "truncation_penalty": -0.1,
                        "length_penalty_coef": 0.15,
                        "history_compaction": {
                            "context_window": 65536,
                            "max_tokens": 165,
                            "keep_messages": 6,
                            "keep_recent_images": 2,
                            "keep_recent_thinking": 2,
                            "preserve_opening_images": True,
                        },
                    },
                    "tools": {
                        "rpent": {
                            "max_parallel_read_calls": 1,
                            "include_jaw_mm": True,
                        }
                    },
                    "session_server": {"early_close_trajectories": True},
                }
            )
            worker = _make_stub_worker(cfg, env.proxy)
            answer = json.dumps(
                {
                    "environment": "libero",
                    "suite": "libero_spatial",
                    "task": 0,
                    "seed": 1,
                }
            )
            try:
                group_metrics = await worker._run_session_server_group(
                    input_ids=[1],
                    answer=answer,
                    group_size=1,
                    group_id=42,
                    task_name="libero",
                )
            finally:
                await worker.aclose()

            # 1. Open retried cleanly after initial 429 before any turn hit SessionServer.
            assert env.open_attempts["count"] == 2
            # 2. include_jaw_mm=True and cohort_id=g42 forwarded cleanly to EpisodeService.
            open_calls = [c for c in env.calls_log if c[0] == "open"]
            assert len(open_calls) == 1
            assert open_calls[0][3]["include_jaw_mm"] is True
            assert isinstance(worker._pool, RPentEpisodePool)
            from rlinf.agents.rpent import EpisodeSessionPool

            assert isinstance(worker._pool, EpisodeSessionPool)
            # Unsupported compaction fields fail fast instead of silently drifting.
            from rlinf.agents.rpent.agent_loop import _build_compaction_config

            with pytest.raises(
                ValueError, match="Unsupported agentloop.history_compaction"
            ):
                _build_compaction_config({"strategy": "dynamic", "max_tokens": 48000})
            # 3. Uncompacted turns 1 & 2 hit 100% TITO prefix reuse despite "\n\n"
            # and commentary; ONLY compacted turn 3 triggers HISTORY_CHANGED!
            assert env.metrics["session_server/chat_reasoning_responses"] == 4
            assert env.metrics["session_server/chat_prefix_initial"] == 1
            assert env.metrics["session_server/chat_prefix_reused"] == 2
            assert env.metrics["session_server/chat_prefix_history_changed"] == 1
            assert env.metrics["session_server/prefix_rewritten"] == 1
            # 4. Group metrics reported cleanly for libero.
            assert group_metrics["__mean__/rpent/success_rate"] == (1.0, 1)
            assert group_metrics["__mean__/rpent/libero/success_rate"] == (1.0, 1)
            assert group_metrics["__mean__/rpent/turns"] == (4, 1)
            # 5. Payload delivered and assembles into EXACTLY 2 segments (pre/post compaction)
            # with exact tokens, masks, logprobs, and deduplicated images!
            assert len(env.delivered) == 1
            meta = env.delivered[0]
            assert meta.rewards == [pytest.approx(1.0)]
            key = meta.payload_ref.key
            raw_parts = env.payload_ch.parts[key]
            blobs: dict[str, bytes] = {}
            for p in raw_parts:
                if p.new_images:
                    blobs.update(p.new_images)
            payload = GroupPayload(group_id=42, parts=raw_parts, image_blobs=blobs)
            result = assemble_group_payload(
                payload,
                return_logprobs=True,
                merge_continuous_turns=True,
                processor=env.processor,
            )
            assert result.num_sequence == 2
            assert result.idx_to_traj == [0, 0]
            assert all(r == pytest.approx(1.0) for r in result.rewards)
            assert len(result.multi_modal_inputs) == 2

    @_async_test
    async def test_live_http_truncation_plain_text_and_protocol_retry(self):
        """Verify preserve_finish_reason truncation, plain-text end, and protocol retry."""
        img = _make_png(64, 64, (10, 10, 200))

        # Case A: truncated tool call -> stops before executing tool, reward=-0.1, is_end=False.
        async with self._run_stack(
            robot="robotwin",
            scripted_turns=[
                {
                    "text": '<think>long</think><call>[{"name": "execute_actions", "arguments": {"done_now": true}}]</call>',
                    "finish_type": "length",
                }
            ],
            img_open=img,
            img_step=img,
        ) as env:
            cfg = OmegaConf.create(
                {
                    "runner": {"async_mode": True},
                    "algorithm": {
                        "group_size": 1,
                        "sampling_params": {"max_new_tokens": 8192},
                    },
                    "data": {"rollout_batch_size": 1},
                    "env": {
                        "rpent": {
                            "robotwin": {
                                "endpoint": env.sim_url,
                                "train_data_paths": "dummy.jsonl",
                            }
                        }
                    },
                    "agentloop": {
                        "max_turns": 5,
                        "max_output_retries": 1,
                        "protocol_penalty": None,
                        "truncation_penalty": -0.1,
                        "mask_truncated_turn": False,
                    },
                    "tools": {
                        "rpent": {
                            "max_parallel_read_calls": 1,
                            "include_jaw_mm": True,
                        }
                    },
                    "session_server": {"early_close_trajectories": True},
                }
            )
            worker = _make_stub_worker(cfg, env.proxy)
            answer = json.dumps({"environment": "robotwin", "task_name": "stack"})
            try:
                metrics = await worker._run_session_server_group(
                    input_ids=[1],
                    answer=answer,
                    group_size=1,
                    group_id=7,
                    task_name="robotwin",
                )
            finally:
                await worker.aclose()
            # Tool was NEVER executed because finish_reason="length" was preserved!
            assert not [c for c in env.calls_log if c[0] == "tool"]
            assert metrics["__mean__/rpent/response_truncated_rate"] == (1, 1)
            assert env.delivered[0].rewards == [pytest.approx(-0.1)]

        # Case B: protocol error on turn 1 -> retry succeeds on turn 2; plain text on turn 3 -> planner_completed.
        async with self._run_stack(
            robot="libero",
            scripted_turns=[
                {
                    "text": '<think>bad tool</think><call>[{"name": "nonexistent_tool", "arguments": {}}]</call>',
                },
                {
                    "text": '<think>recover</think><call>[{"name": "view_env", "arguments": {"camera": "agentview"}}]</call>',
                },
                {
                    "text": "<think>done explaining</think>I am finished.",
                },
            ],
            img_open=img,
            img_step=img,
        ) as env:
            cfg = OmegaConf.create(
                {
                    "runner": {"async_mode": True},
                    "algorithm": {
                        "group_size": 1,
                        "sampling_params": {"max_new_tokens": 8192},
                    },
                    "data": {"rollout_batch_size": 1},
                    "env": {
                        "rpent": {
                            "libero": {
                                "endpoint": env.sim_url,
                                "train_data_paths": "dummy.jsonl",
                            }
                        }
                    },
                    "agentloop": {
                        "max_turns": 5,
                        "max_output_retries": 1,
                        "protocol_penalty": None,
                        "truncation_penalty": -0.1,
                    },
                    "tools": {
                        "rpent": {
                            "max_parallel_read_calls": 1,
                            "include_jaw_mm": True,
                        }
                    },
                    "session_server": {"early_close_trajectories": True},
                }
            )
            worker = _make_stub_worker(cfg, env.proxy)
            answer = json.dumps(
                {"environment": "libero", "suite": "libero_goal", "task": 0}
            )
            try:
                metrics = await worker._run_session_server_group(
                    input_ids=[1],
                    answer=answer,
                    group_size=1,
                    group_id=9,
                    task_name="libero",
                )
            finally:
                await worker.aclose()
            assert metrics["__mean__/rpent/turns"] == (3, 1)
            assert metrics["__mean__/rpent/protocol_error_rate"] == (0, 1)
            assert metrics["__mean__/rpent/invalid_tool_episode_rate"] == (1, 1)
            assert env.delivered[0].rewards == [pytest.approx(0.0)]

    @_async_test
    async def test_real_rpent_group_invalid_tool_mask_assembles_exact_response_mask(
        self,
    ):
        """Real RPent #461 + SessionServer E2E: invalid tool turn is masked via
        kept_lens={turn: 0} ONLY on positive-advantage trajectories, keeping the
        merged multimodal sequence continuous.
        """
        img = _make_png(64, 64, (90, 120, 150))
        bad_turn = '<think>oops</think><call>[{"name": "nonexistent_tool", "arguments": {}}]</call>'
        solve_turn = '<think>solve</think><call>[{"name": "execute_actions", "arguments": {"done_now": true}}]</call>'
        fail_turn = "<think>give up</think>I am done."
        async with self._run_stack(
            robot="libero",
            group_size=2,
            scripted_turns=[
                # Traj 0 (positive advantage): invalid turn 0 -> valid solve turn 1 (reward=1.0).
                {"text": bad_turn},
                {"text": solve_turn},
                # Traj 1 (negative advantage): invalid turn 0 -> plain text exit turn 1 (reward=0.0).
                {"text": bad_turn},
                {"text": fail_turn},
            ],
            img_open=img,
            img_step=img,
        ) as env:
            cfg = OmegaConf.create(
                {
                    "runner": {"async_mode": True},
                    "algorithm": {
                        "group_size": 2,
                        "sampling_params": {"max_new_tokens": 8192},
                    },
                    "data": {"rollout_batch_size": 1},
                    "env": {
                        "rpent": {
                            "libero": {
                                "endpoint": env.sim_url,
                                "train_data_paths": "dummy.jsonl",
                            }
                        }
                    },
                    "agentloop": {
                        "max_turns": 5,
                        "max_output_retries": 1,
                        "protocol_penalty": None,
                        "mask_invalid_tool_turns": True,
                    },
                    "tools": {
                        "rpent": {
                            "max_parallel_read_calls": 1,
                            "episodes_per_worker": 1,
                        }
                    },
                    "session_server": {"early_close_trajectories": True},
                }
            )
            worker = _make_stub_worker(cfg, env.proxy)
            answer = json.dumps(
                {"environment": "libero", "suite": "libero_goal", "task": 0}
            )
            try:
                metrics = await worker._run_session_server_group(
                    input_ids=[1],
                    answer=answer,
                    group_size=2,
                    group_id=11,
                    task_name="libero",
                )
            finally:
                await worker.aclose()

            assert metrics["__sum__/rpent/invalid_tool_turns"] == 2
            assert metrics["__sum__/rpent/invalid_tool_turns_masked_pos"] == 1
            assert metrics["__sum__/rpent/invalid_tool_turns_kept_neg"] == 1
            assert len(env.delivered) == 1
            meta = env.delivered[0]
            raw_parts = env.payload_ch.parts[meta.payload_ref.key]
            blobs: dict[str, bytes] = {}
            for p in raw_parts:
                if p.new_images:
                    blobs.update(p.new_images)
            assembled = assemble_group_payload(
                GroupPayload(group_id=11, parts=raw_parts, image_blobs=blobs),
                return_logprobs=True,
                merge_continuous_turns=True,
                processor=env.processor,
            )
            # Both trajectories stayed continuous (1 merged sequence each).
            assert assembled.num_sequence == 2
            assert assembled.idx_to_traj == [0, 1]
            tok = env.processor.tokenizer
            bad_len = len(tok.encode(bad_turn)) + 1
            solve_len = len(tok.encode(solve_turn)) + 1
            fail_len = len(tok.encode(fail_turn)) + 1
            # Traj 0 (reward=1.0 >= mean 0.5): turn 0 masked, ONLY turn 1 scored.
            assert sum(assembled.response_mask[0]) == solve_len
            # Traj 1 (reward=0.0 < mean 0.5): BOTH turn 0 and turn 1 kept in loss.
            assert sum(assembled.response_mask[1]) == bad_len + fail_len

    @_async_test
    async def test_unreachable_simulator_discards_group_cleanly(self):
        pytest.importorskip("rpent.r1.agent")
        dead_port = _free_port()
        cfg = OmegaConf.create(
            {
                "runner": {"async_mode": True},
                "algorithm": {
                    "group_size": 1,
                    "sampling_params": {"max_new_tokens": 512},
                },
                "data": {"rollout_batch_size": 1},
                "env": {
                    "rpent": {
                        "libero": {
                            "endpoint": f"http://127.0.0.1:{dead_port}",
                            "train_data_paths": "dummy.jsonl",
                        }
                    }
                },
                "agentloop": {
                    "max_turns": 5,
                    "max_infra_retries": 0,
                    "infra_retry_backoff_s": 0.0,
                },
                "tools": {"rpent": {"max_parallel_read_calls": 1}},
                "session_server": {},
            }
        )
        proxy = HttpSessionProxy(
            [
                SessionEndpointSpec(
                    rank=0,
                    node_rank=0,
                    transport="http",
                    http_url="http://127.0.0.1:9",
                )
            ]
        )
        worker = _make_stub_worker(cfg, proxy)
        from rlinf.workers.agent.agent_loop import SessionBinding

        try:
            with pytest.raises(GroupDiscarded, match="rpent_env_setup"):
                await worker.run_session_trajectory(
                    SessionBinding(group_id=1, traj_index=0, session_id="sid-1"),
                    [1],
                    json.dumps({"environment": "libero"}),
                )
        finally:
            await worker.aclose()
            await proxy.aclose()

    @_async_test
    async def test_live_http_400_minimum_output_tokens_triggers_forced_compaction_retry(
        self,
    ):
        """When SessionServer rejects an uncompacted prompt with HTTP 400
        minimum_output_tokens, run_r1_session compacts in-place and retries cleanly
        without recording a phantom turn.
        """
        img_open = _make_png(64, 64, (180, 40, 40))
        img_step = _make_png(64, 64, (40, 180, 40))
        scripted = [
            {
                "text": '<think>{"note":"'
                + ("x" * 240)
                + '"}</think>\n\n<call>[{"name": "view_env", "arguments": {"camera": "agentview"}}]</call>',
            },
            {
                "text": '<think>{"note":"'
                + ("y" * 240)
                + '"}</think>\n\n<call>[{"name": "view_env", "arguments": {"camera": "agentview"}}]</call>',
            },
            {
                "text": '<think>finish</think>\n\n<call>[{"name": "execute_actions", "arguments": {"done_now": true}}]</call>',
            },
        ]
        async with self._run_stack(
            robot="libero",
            scripted_turns=scripted,
            img_open=img_open,
            img_step=img_step,
        ) as env:
            # Measure exact rendered compact token length on turn 1 so we can set
            # seq_length - minimum_output_tokens right below uncompacted turn 2!
            env.entry._max_seq_length = 2000
            env.entry._minimum_output_tokens = 1
            cfg = OmegaConf.create(
                {
                    "runner": {"async_mode": True},
                    "algorithm": {
                        "group_size": 1,
                        "sampling_params": {"max_new_tokens": 512},
                    },
                    "data": {"rollout_batch_size": 1},
                    "env": {
                        "rpent": {
                            "libero": {
                                "endpoint": env.sim_url,
                                "train_data_paths": "dummy.jsonl",
                            }
                        }
                    },
                    "agentloop": {
                        "max_turns": 6,
                        "max_output_retries": 1,
                        "protocol_penalty": None,
                        "history_compaction": {
                            "context_window": 65536,
                            "max_tokens": 48000,
                            "keep_messages": 2,
                            "keep_recent_images": 1,
                            "keep_recent_thinking": 0,
                            "preserve_opening_images": True,
                        },
                    },
                    "tools": {"rpent": {"max_parallel_read_calls": 1}},
                    "session_server": {"early_close_trajectories": True},
                }
            )
            # Tighten minimum_output_tokens dynamically right after turn 1 so turn 2's
            # uncompacted prompt triggers HTTP 400 minimum_output_tokens, while the
            # force-compacted retry (stripping the 240-char thoughts & old image) fits!
            orig_chat = env.entry.chat_completions
            rejected_400 = {"count": 0}

            async def _hooked_chat(session_id: str, body: dict):
                if len(env.forwarded_requests) == 2 and rejected_400["count"] == 0:
                    last_len = len(env.forwarded_requests[-1]["input_ids"])
                    env.entry._max_seq_length = last_len + 100
                    env.entry._minimum_output_tokens = 100
                resp = await orig_chat(session_id, body)
                if resp.status_code == 400:
                    rejected_400["count"] += 1
                    env.entry._minimum_output_tokens = 10
                return resp

            env.entry.chat_completions = _hooked_chat
            worker = _make_stub_worker(cfg, env.proxy)
            answer = json.dumps(
                {"environment": "libero", "suite": "libero_10", "task": 0}
            )
            try:
                metrics = await worker._run_session_server_group(
                    input_ids=[1],
                    answer=answer,
                    group_size=1,
                    group_id=55,
                    task_name="libero",
                )
            finally:
                await worker.aclose()

            assert rejected_400["count"] == 1
            assert metrics["__mean__/rpent/turns"] == (3, 1)
            assert metrics["__mean__/rpent/success_rate"] == (1.0, 1)
            raw_parts = env.payload_ch.parts[env.delivered[0].payload_ref.key]
            blobs: dict[str, bytes] = {}
            for p in raw_parts:
                if p.new_images:
                    blobs.update(p.new_images)
            assembled = assemble_group_payload(
                GroupPayload(group_id=55, parts=raw_parts, image_blobs=blobs),
                return_logprobs=True,
                merge_continuous_turns=True,
                processor=env.processor,
            )
            assert assembled.num_sequence == 2


class TestRPentEndpointsAndMultiEndpointFailover:
    """Verify multi-endpoint validation, /health capacity checks, 429/503 failover, and cancellation."""

    def test_endpoint_parsing_and_uniqueness_validation(self):
        cfg = OmegaConf.create(
            {
                "runner": {"async_mode": True},
                "algorithm": {"group_size": 4},
                "data": {"rollout_batch_size": 2},
                "env": {
                    "rpent": {
                        "libero": {
                            "endpoints": [
                                "http://10.0.0.1:28561/",
                                "http://10.0.0.2:28561",
                            ],
                            "train_data_paths": "a.jsonl",
                            "rollout_episodes": 4,
                            "sampling_episodes": 8,
                        },
                        "robotwin": {
                            "endpoint": "http://10.0.0.1:28562, http://10.0.0.2:28562/",
                            "train_data_paths": "b.jsonl",
                            "rollout_episodes": 4,
                            "sampling_episodes": 8,
                        },
                    }
                },
            }
        )
        specs = parse_rpent_simulators(cfg)
        assert specs["libero"].endpoints == (
            "http://10.0.0.1:28561",
            "http://10.0.0.2:28561",
        )
        assert specs["libero"].endpoint == "http://10.0.0.1:28561"
        assert specs["robotwin"].endpoints == (
            "http://10.0.0.1:28562",
            "http://10.0.0.2:28562",
        )

        # Duplicate endpoint across environments is rejected.
        with pytest.raises(ValueError, match="unique"):
            validate_rpent_endpoints(
                {
                    "libero": ["http://127.0.0.1:28561"],
                    "robotwin": ["http://127.0.0.1:28561/"],
                }
            )

        # Invalid URLs (non-HTTP, whitespace, query, credentials, port 0) are rejected.
        for bad in (
            "ws://127.0.0.1:28561",
            "http://127.0.0.1:28561?x=1",
            "http://user@127.0.0.1:28561",
            "http://127.0.0.1:0",
            "http://127.0.0.1 :28561",
        ):
            with pytest.raises(ValueError):
                validate_rpent_endpoints({"libero": [bad]})

        # Setting both endpoint and endpoints on the same environment is rejected.
        both_cfg = OmegaConf.create(
            {
                "runner": {"async_mode": True},
                "algorithm": {"group_size": 4},
                "data": {"rollout_batch_size": 1},
                "env": {
                    "rpent": {
                        "libero": {
                            "endpoint": "http://127.0.0.1:28561",
                            "endpoints": ["http://127.0.0.1:28562"],
                            "train_data_paths": "a.jsonl",
                        }
                    }
                },
            }
        )
        with pytest.raises(ValueError, match="cannot set both"):
            parse_rpent_simulators(both_cfg)

    def test_pool_capacity_validation_against_rpent_health_contract(self, caplog):
        pytest.importorskip("rpent.r1.server")
        from rpent.r1.server import EpisodeService

        # Real EpisodeService.health() contract returns capacity=1, active_sessions=0, healthy=True
        # (no legacy workers_total field!).
        svc = EpisodeService(
            "libero", lambda *a, **kw: None, timeout_s=60.0, options={}
        )
        real_health = {**svc.health(), "busy": False}
        assert "workers_total" not in real_health
        assert real_health["capacity"] == 1

        cfg = OmegaConf.create(
            {
                "runner": {"async_mode": True},
                "algorithm": {"group_size": 2},
                "data": {"rollout_batch_size": 1},
                "env": {
                    "rpent": {
                        "libero": {
                            "endpoints": ["http://h1:28561", "http://h2:28561"],
                            "train_data_paths": "a.jsonl",
                            "rollout_episodes": 2,
                            "sampling_episodes": 2,
                        }
                    }
                },
            }
        )
        specs = parse_rpent_simulators(cfg)

        # 1. Two healthy single-slot endpoints satisfy required=2.
        statuses = validate_rpent_pool_capacity(
            simulators=specs,
            rollout_episodes=2,
            group_size=2,
            fetch_health=lambda _ep: dict(real_health),
        )
        assert statuses["libero"]["capacity"] == 2
        assert statuses["libero"]["idle"] == 2

        # 2. Temporarily busy (1 active session -> idle=1 < required=2 <= capacity=2) warns without raising.
        with caplog.at_level("WARNING"):
            busy_statuses = validate_rpent_pool_capacity(
                simulators=specs,
                rollout_episodes=2,
                group_size=2,
                fetch_health=lambda ep: (
                    {**real_health, "active_sessions": 1, "busy": True}
                    if ep.endswith("h1:28561")
                    else dict(real_health)
                ),
            )
        assert busy_statuses["libero"]["capacity"] == 2
        assert busy_statuses["libero"]["idle"] == 1
        assert "temporarily busy" in caplog.text

        # 3. Insufficient capacity (1 endpoint unhealthy -> capacity=1 < required=2) fails fast!
        with pytest.raises(RuntimeError, match="healthy capacity=1"):
            validate_rpent_pool_capacity(
                simulators=specs,
                rollout_episodes=2,
                group_size=2,
                fetch_health=lambda ep: (
                    {**real_health, "healthy": False}
                    if ep.endswith("h1:28561")
                    else dict(real_health)
                ),
            )

        # 4. Environment mismatch fails fast.
        with pytest.raises(RuntimeError, match="expected 'libero'"):
            validate_rpent_pool_capacity(
                simulators=specs,
                rollout_episodes=2,
                group_size=2,
                fetch_health=lambda _ep: {**real_health, "environment": "robotwin"},
            )

        # 5. Legacy workers_total-only payload without capacity fails explicitly.
        with pytest.raises(RuntimeError, match="capacity"):
            validate_rpent_pool_capacity(
                simulators=specs,
                rollout_episodes=2,
                group_size=2,
                fetch_health=lambda _ep: {"ok": True, "workers_total": 4},
            )

        # 6. episodes_per_worker throttling fails fast.
        with pytest.raises(RuntimeError, match="episodes_per_worker"):
            validate_rpent_pool_capacity(
                simulators=specs,
                rollout_episodes=2,
                group_size=2,
                num_agent_workers=1,
                episodes_per_worker=1,
                fetch_health=lambda _ep: dict(real_health),
            )

    @_async_test
    async def test_multi_endpoint_429_503_failover_cooldown_sticky_close_and_cancel(
        self,
    ):
        r1 = pytest.importorskip("rpent.r1.client")
        requests_log: list[tuple[str, str, Any]] = []
        mode = {"host-a": 429, "close_500": False}
        hang_open = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            host = f"http://{request.url.host}:{request.url.port}"
            body = json.loads(request.content.decode()) if request.content else {}
            requests_log.append((host, request.url.path, body))
            if request.url.path == "/sessions/open":
                if host == "http://hang:28561":
                    hang_open.set()
                    await asyncio.Future()
                status = mode.get(request.url.host, 200)
                if status == 429:
                    return httpx.Response(429, json={"detail": "Simulator is occupied"})
                if status == 503:
                    return httpx.Response(
                        503, json={"detail": "Simulator needs a restart"}
                    )
                if "max_infra_retries" in body:
                    return httpx.Response(
                        422,
                        json={"detail": [{"loc": ["body", "max_infra_retries"]}]},
                    )
                return httpx.Response(
                    200,
                    json={
                        "session_id": f"sid-{request.url.host}",
                        "environment": "libero",
                        "done": False,
                        "success": False,
                        "truncated": False,
                    },
                )
            if request.url.path.endswith("/execute"):
                return httpx.Response(
                    200,
                    json={
                        "text": '{"step": 1}',
                        "done": False,
                        "success": False,
                        "truncated": False,
                    },
                )
            if request.url.path.endswith("/close"):
                if mode["close_500"]:
                    return httpx.Response(500, text="close failed")
                return httpx.Response(200, json={"closed": True})
            return httpx.Response(404)

        pool = RPentEpisodePool(
            tool_timeout_s=5.0,
            open_timeout_s=1.0,
            max_open_retries=2,
            retry_backoff_s=0.0,
            failover_cooldown_s=30.0,
            rank=0,
        )
        pool._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        pool._client = r1.EpisodeClient(pool._http)
        endpoints = ("http://host-a:28561", "http://host-b:28561")
        task = {"environment": "libero", "seed": 7}

        try:
            # 1. 429 on host-a -> immediately opens on host-b, NO cooldown on host-a,
            # seed stays 7, and execute + close both route strictly to host-b!
            async with pool.open_episode(endpoints, task) as (
                client,
                chosen_ep,
                meta,
                _,
            ):
                assert chosen_ep == "http://host-b:28561"
                assert meta["session_id"] == "sid-host-b"
                assert "http://host-a:28561" not in pool._cooldown_until
                await client.execute(chosen_ep, meta["session_id"], "view_env", {})
            assert [(h, p) for h, p, _ in requests_log] == [
                ("http://host-a:28561", "/sessions/open"),
                ("http://host-b:28561", "/sessions/open"),
                ("http://host-b:28561", "/sessions/sid-host-b/execute"),
                ("http://host-b:28561", "/sessions/sid-host-b/close"),
            ]
            assert all(
                b["task"]["seed"] == 7
                for _, p, b in requests_log
                if p == "/sessions/open"
            )
            assert pool._inflight == {
                "http://host-a:28561": 0,
                "http://host-b:28561": 0,
            }

            # 2. 503 on host-a -> fails over to host-b AND places host-a in cooldown;
            # subsequent open skips host-a completely while in cooldown!
            requests_log.clear()
            pool._rr_cursors.clear()
            mode["host-a"] = 503
            async with pool.open_episode(endpoints, task) as (_, chosen_ep, _, _):
                assert chosen_ep == "http://host-b:28561"
            assert "http://host-a:28561" in pool._cooldown_until
            requests_log.clear()
            async with pool.open_episode(endpoints, task) as (_, chosen_ep2, _, _):
                assert chosen_ep2 == "http://host-b:28561"
            assert [h for h, p, _ in requests_log if p == "/sessions/open"] == [
                "http://host-b:28561"
            ]

            # 3. Non-retryable 422 fails immediately on first attempt without failover.
            requests_log.clear()
            with pytest.raises(r1.EpisodeError) as exc422:
                async with pool.open_episode(endpoints, task, max_infra_retries=0):
                    pass
            assert exc422.value.retryable is False
            assert len(requests_log) == 1

            # 4. Mid-episode cancellation shields close_session; close failure cools down
            # endpoint without masking the cancellation or tool error!
            requests_log.clear()
            mode["close_500"] = True
            with pytest.raises(asyncio.CancelledError):
                async with pool.open_episode(("http://host-b:28561",), task):
                    raise asyncio.CancelledError()
            assert requests_log[-1][1] == "/sessions/sid-host-b/close"
            assert pool._inflight["http://host-b:28561"] == 0
            assert "http://host-b:28561" in pool._cooldown_until
            mode["close_500"] = False
            pool._cooldown_until.clear()

            # 5. Cancellation while open_session is in flight releases _inflight slot.
            async def _opening_coro():
                async with pool.open_episode(("http://hang:28561",), task):
                    pass

            t_open = asyncio.create_task(_opening_coro())
            await asyncio.wait_for(hang_open.wait(), timeout=2.0)
            assert pool._inflight["http://hang:28561"] == 1
            t_open.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_open
            assert pool._inflight["http://hang:28561"] == 0

            # 6. Open deadline expires when all endpoints remain 429 busy.
            pool._open_timeout_s = 0.05
            pool._retry_backoff_s = 0.02
            mode["host-a"] = 429
            mode["host-b"] = 429
            with pytest.raises(r1.EpisodeError) as exc_busy:
                async with pool.open_episode(endpoints, task):
                    pass
            assert exc_busy.value.kind == "env_busy"
            assert pool._inflight["http://host-a:28561"] == 0
            assert pool._inflight["http://host-b:28561"] == 0
        finally:
            await pool.aclose()

    @_async_test
    async def test_cross_group_isolation_cancels_only_failed_group_siblings(self):
        """When one trajectory of group A discards, group A's sibling closes its
        simulator slot immediately while concurrent group B finishes unaffected.
        """
        r1 = pytest.importorskip("rpent.r1.client")
        closed_sids: list[str] = []
        g1_traj0_opened = asyncio.Event()
        g2_traj0_opened = asyncio.Event()
        release_g2 = asyncio.Event()

        cfg = OmegaConf.create(
            {
                "runner": {"async_mode": True},
                "algorithm": {
                    "group_size": 2,
                    "sampling_params": {"max_new_tokens": 512},
                },
                "data": {"rollout_batch_size": 1},
                "env": {
                    "rpent": {
                        "libero": {
                            "endpoints": [
                                "http://ep1:28561",
                                "http://ep2:28561",
                                "http://ep3:28561",
                                "http://ep4:28561",
                            ],
                            "train_data_paths": "dummy.jsonl",
                        }
                    }
                },
                "agentloop": {
                    "max_turns": 5,
                    "max_infra_retries": 0,
                    "infra_retry_backoff_s": 0.0,
                },
                "tools": {"rpent": {"max_parallel_read_calls": 1}},
                "session_server": {"early_close_trajectories": True},
            }
        )

        class _FakeSessionProxy:
            def __init__(self) -> None:
                self.aborted: list[tuple[int, str]] = []
                self.closed: list[tuple[int, str]] = []

            async def create_session(self, group_id, traj_index, group_size, task_name):
                del group_size, task_name
                return f"msid-{group_id}-{traj_index}"

            def session_base_url(self, group_id, session_id):
                return f"http://llm/{group_id}/{session_id}/v1"

            async def close(self, group_id, session_id, *_args, **_kwargs):
                self.closed.append((group_id, session_id))

            async def reward(self, group_id, session_id, reward):
                del group_id, session_id, reward

            async def abort(self, group_id, reason):
                self.aborted.append((group_id, reason))

        proxy = _FakeSessionProxy()
        worker = _make_stub_worker(cfg, proxy)  # type: ignore[arg-type]

        async def sim_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/sessions/open":
                body = json.loads(req.content.decode())
                gid = int(body.get("task", {}).get("seed", 1))
                # Make group 1's second trajectory fail with non-retryable 422 after sibling opened!
                if gid == 1 and g1_traj0_opened.is_set():
                    await asyncio.sleep(0.02)
                    return httpx.Response(422, json={"detail": "bad task"})
                sid = f"sim-{gid}-{len(closed_sids)}-{id(req)}"
                if gid == 1:
                    g1_traj0_opened.set()
                else:
                    g2_traj0_opened.set()
                return httpx.Response(
                    200,
                    json={
                        "session_id": sid,
                        "environment": "libero",
                        "system_prompt": "s",
                        "user_message": "u",
                        "initial_observation": '{"step": 0, "images": []}',
                        "tools": [],
                        "done": False,
                        "success": True,
                        "truncated": False,
                    },
                )
            if req.url.path.endswith("/close"):
                sid = req.url.path.split("/")[-2]
                closed_sids.append(sid)
                return httpx.Response(200, json={"closed": True})
            return httpx.Response(404)

        worker._pool._http = httpx.AsyncClient(
            transport=httpx.MockTransport(sim_handler)
        )
        worker._pool._client = r1.EpisodeClient(worker._pool._http)

        orig_traj = worker.run_session_trajectory

        async def _controlled_traj(binding, input_ids, answer):
            if binding.group_id == 1 and binding.traj_index == 0:
                async with worker._pool.open_episode(
                    worker._simulators["libero"].endpoints,
                    {"environment": "libero", "seed": 1},
                ):
                    await asyncio.Future()  # waits to be cancelled by sibling failure!
            if binding.group_id == 2:
                async with worker._pool.open_episode(
                    worker._simulators["libero"].endpoints,
                    {"environment": "libero", "seed": 2},
                ):
                    await release_g2.wait()
                return (
                    None,
                    {
                        "kept_lens": {},
                        "is_end": {0: True},
                        "extra_fields_train": {"idx_to_sub_traj": [0]},
                        "sampling_score": 1.0,
                        "rpent_metrics": {
                            "environment": "libero",
                            "success": True,
                            "reward": 1.0,
                            "task_reward": 1.0,
                            "progress_score": 0.0,
                            "response_truncated": False,
                            "protocol_failed": False,
                            "length_penalty_phi": 0.0,
                            "turns": 1,
                            "invalid_tool_turns": 0,
                            "parallel_read_turns": 0,
                            "parallel_read_calls_total": 0,
                        },
                    },
                    1.0,
                )
            return await orig_traj(binding, input_ids, answer)

        worker.run_session_trajectory = _controlled_traj  # type: ignore[method-assign]
        try:
            g2_task = asyncio.create_task(
                worker._run_session_server_group(
                    [1], json.dumps({"environment": "libero"}), 2, 2, "libero"
                )
            )
            await asyncio.wait_for(g2_traj0_opened.wait(), timeout=2.0)
            g1_metrics = await worker._run_session_server_group(
                [1], json.dumps({"environment": "libero"}), 2, 1, "libero"
            )
            assert g1_metrics == {}
            assert proxy.aborted == [(1, "rpent_env_setup")]
            # Group 1's sibling session was closed under shield, while group 2 is still running!
            assert any(s.startswith("sim-1-") for s in closed_sids)
            assert not g2_task.done()

            release_g2.set()
            g2_metrics = await asyncio.wait_for(g2_task, timeout=2.0)
            assert g2_metrics["__mean__/rpent/success_rate"] == (2.0, 2)
            assert sum(worker._pool._inflight.values()) == 0
        finally:
            await worker.aclose()

    @_async_test
    async def test_group_invalid_tool_mask_positive_adv_only_and_clean_early_close(
        self,
    ):
        """Offline unit test: clean trajectories still early-close, while invalid-tool
        trajectories defer close and mask invalid turns iff reward >= group mean.
        """
        cfg = OmegaConf.create(
            {
                "runner": {"async_mode": True},
                "algorithm": {
                    "group_size": 3,
                    "sampling_params": {"max_new_tokens": 512},
                },
                "data": {"rollout_batch_size": 1},
                "env": {
                    "rpent": {
                        "libero": {
                            "endpoint": "http://127.0.0.1:1",
                            "train_data_paths": "dummy.jsonl",
                        }
                    }
                },
                "agentloop": {
                    "max_turns": 5,
                    "mask_truncated_turn": True,
                    "mask_invalid_tool_turns": True,
                },
                "tools": {"rpent": {"max_parallel_read_calls": 1}},
                "session_server": {"early_close_trajectories": True},
            }
        )
        events: list[tuple] = []
        release_deferred = asyncio.Event()

        class _Proxy:
            async def create_session(self, group_id, traj_index, group_size, task_name):
                return f"s-{group_id}-{traj_index}"

            async def close(self, group_id, sid, kept_lens, extra, verify, is_end=None):
                del group_id, extra, verify, is_end
                events.append(("close", sid, dict(kept_lens)))

            async def reward(self, group_id, sid, r):
                del group_id
                events.append(("reward", sid, r))

            async def abort(self, group_id, reason):
                events.append(("abort", group_id, reason))

        worker = _make_stub_worker(cfg, _Proxy())  # type: ignore[arg-type]

        async def _fake_traj(binding, input_ids, answer):
            del input_ids, answer
            if binding.traj_index == 0:
                # Clean trajectory: finishes immediately and should early-close.
                return (
                    None,
                    {
                        "kept_lens": {},
                        "is_end": {0: True},
                        "extra_fields_train": {"idx_to_sub_traj": [0]},
                        "sampling_score": 0.0,
                        "rpent_metrics": {
                            "environment": "libero",
                            "success": False,
                            "reward": 0.0,
                            "task_reward": 0.0,
                            "progress_score": 0.0,
                            "response_truncated": False,
                            "protocol_failed": False,
                            "length_penalty_phi": 0.0,
                            "turns": 1,
                            "invalid_tool_turns": 0,
                            "invalid_tool_turns_masked_pos": 0,
                            "invalid_tool_turns_kept_neg": 0,
                            "parallel_read_turns": 0,
                            "parallel_read_calls_total": 0,
                        },
                    },
                    0.0,
                )
            await release_deferred.wait()
            if binding.traj_index == 1:
                # Positive-advantage trajectory with invalid turn 0 -> masked.
                return (
                    None,
                    {
                        "kept_lens": {},
                        "defer_close": True,
                        "rpent_invalid_turn_indices": [0],
                        "is_end": {1: True},
                        "extra_fields_train": {"idx_to_sub_traj": [0, 0]},
                        "sampling_score": 1.0,
                        "rpent_metrics": {
                            "environment": "libero",
                            "success": True,
                            "reward": 1.0,
                            "task_reward": 1.0,
                            "progress_score": 1.0,
                            "response_truncated": False,
                            "protocol_failed": False,
                            "length_penalty_phi": 0.0,
                            "turns": 2,
                            "invalid_tool_turns": 1,
                            "invalid_tool_turns_masked_pos": 0,
                            "invalid_tool_turns_kept_neg": 0,
                            "parallel_read_turns": 0,
                            "parallel_read_calls_total": 0,
                        },
                    },
                    1.0,
                )
            # Negative-advantage trajectory with invalid turn 0 AND truncated turn 1:
            # turn 0 stays unmasked, while existing kept_lens={1: 0} is preserved.
            return (
                None,
                {
                    "kept_lens": {1: 0},
                    "defer_close": True,
                    "rpent_invalid_turn_indices": [0],
                    "is_end": {1: False},
                    "extra_fields_train": {"idx_to_sub_traj": [0, 0]},
                    "sampling_score": 0.0,
                    "rpent_metrics": {
                        "environment": "libero",
                        "success": False,
                        "reward": -0.1,
                        "task_reward": 0.0,
                        "progress_score": 0.0,
                        "response_truncated": True,
                        "protocol_failed": False,
                        "length_penalty_phi": 0.0,
                        "turns": 2,
                        "invalid_tool_turns": 1,
                        "invalid_tool_turns_masked_pos": 0,
                        "invalid_tool_turns_kept_neg": 0,
                        "parallel_read_turns": 0,
                        "parallel_read_calls_total": 0,
                    },
                },
                -0.1,
            )

        worker.run_session_trajectory = _fake_traj  # type: ignore[method-assign]
        try:
            group_task = asyncio.create_task(
                worker._run_session_server_group(
                    [1], json.dumps({"environment": "libero"}), 3, 5, "libero"
                )
            )
            await asyncio.sleep(0.02)
            # Clean traj 0 closed early before traj 1/2 finished.
            assert events == [("close", "s-5-0", {}), ("reward", "s-5-0", 0.0)]
            assert not group_task.done()

            release_deferred.set()
            metrics = await asyncio.wait_for(group_task, timeout=2.0)
            assert events == [
                ("close", "s-5-0", {}),
                ("reward", "s-5-0", 0.0),
                ("close", "s-5-1", {0: 0}),
                ("reward", "s-5-1", 1.0),
                ("close", "s-5-2", {1: 0}),
                ("reward", "s-5-2", -0.1),
            ]
            assert metrics["__sum__/rpent/invalid_tool_turns"] == 2
            assert metrics["__sum__/rpent/invalid_tool_turns_masked_pos"] == 1
            assert metrics["__sum__/rpent/invalid_tool_turns_kept_neg"] == 1
        finally:
            await worker.aclose()

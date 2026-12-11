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

"""CPU unit tests for RLinf's OSWorld dataset, HTTP environment worker, and official agent loop."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import types
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from omegaconf import OmegaConf
from PIL import Image

from rlinf.agents.osworld.env_tool_worker import OSWorldEnvToolWorker
from rlinf.agents.osworld.osworld_agent_loop import (
    OfficialOSWorldAgentFactory,
    OSWorldAgentLoopWorker,
    _ContextLengthExceededError,
    _TransientGenerationError,
)
from rlinf.agents.osworld.task_dataset import OSWorldTaskDataset
from rlinf.agents.tokenization.agentic_tokenizer import get_agentic_tokenizer
from rlinf.agents.tool_call.schema import ToolChannelRequest, ToolChannelResponse
from rlinf.workers.agent.agent_loop import GroupDiscarded
from rlinf.workers.agent.session_server_client import (
    SessionBinding,
    SessionDiscardedError,
)
from rlinf.workers.rollout.session_server.chat_completions import (
    ChatCompletions,
    ChatConversation,
)
from rlinf.workers.rollout.session_server.turns import new_turn_record


def _make_png_bytes(
    width: int = 64, height: int = 64, color: tuple[int, int, int] = (20, 40, 80)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


class _SimpleTokenizer:
    """Minimal byte-level tokenizer for OSWorldTaskDataset unit tests."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [byte + 10 for byte in text.encode("utf-8")]


# ---------------------------------------------------------------------------
# 1. OSWorldTaskDataset tests
# ---------------------------------------------------------------------------


def test_osworld_task_dataset_proxy_and_domain_filtering(tmp_path: Path) -> None:
    examples_dir = tmp_path / "examples"
    (examples_dir / "os").mkdir(parents=True)
    (examples_dir / "chrome").mkdir(parents=True)

    (examples_dir / "os" / "t1.json").write_text(
        json.dumps({"id": "t1", "instruction": "List files", "proxy": False}),
        encoding="utf-8",
    )
    (examples_dir / "os" / "t2.json").write_text(
        json.dumps({"id": "t2", "instruction": "Need internet", "proxy": True}),
        encoding="utf-8",
    )
    (examples_dir / "chrome" / "t3.json").write_text(
        json.dumps({"id": "t3", "instruction": "Open bookmarks", "proxy": False}),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"os": ["t1", "t2"], "chrome": ["t3"]}),
        encoding="utf-8",
    )

    cfg = OmegaConf.create({"data": {"max_prompt_length": 64}})
    tok = _SimpleTokenizer()

    ds_offline = OSWorldTaskDataset(
        manifest_path=str(manifest),
        examples_dir=str(examples_dir),
        config=cfg,
        tokenizer=tok,
        exclude_proxy=True,
    )
    assert len(ds_offline) == 2
    item0 = ds_offline[0]
    assert item0.prompt.shape == (64,)
    assert item0.meta == {"domain": "chrome", "task_id": "t3"}
    spec = json.loads(item0.answer)
    assert spec["task_config"]["id"] == "t3"

    ds_all = OSWorldTaskDataset(
        manifest_path=str(manifest),
        examples_dir=str(examples_dir),
        config=cfg,
        tokenizer=tok,
        exclude_proxy=False,
    )
    assert len(ds_all) == 3

    ds_os_only = OSWorldTaskDataset(
        manifest_path=str(manifest),
        examples_dir=str(examples_dir),
        config=cfg,
        tokenizer=tok,
        exclude_proxy=True,
        domains=["os"],
    )
    assert len(ds_os_only) == 1
    assert ds_os_only[0].meta["task_id"] == "t1"


# ---------------------------------------------------------------------------
# 2. OSWorldEnvToolWorker HTTP client tests
# ---------------------------------------------------------------------------


def test_osworld_env_tool_worker_http_lifecycle() -> None:
    async def _run() -> None:
        events: list[tuple[str, Any]] = []
        shot_b64 = base64.b64encode(_make_png_bytes(64, 64)).decode("ascii")

        async def handle_start(request: web.Request) -> web.Response:
            body = await request.json()
            events.append(("start", body["session_id"]))
            return web.json_response(
                {
                    "session_id": body["session_id"],
                    "screenshot_b64": shot_b64,
                }
            )

        async def handle_step(request: web.Request) -> web.Response:
            sid = request.match_info["session_id"]
            body = await request.json()
            events.append(("step", sid, body["actions"]))
            if body["actions"] == ["BOOM"]:
                return web.Response(status=500, text="vm crashed")
            return web.json_response(
                {
                    "screenshot_b64": shot_b64,
                    "done": body["actions"] == ["DONE"],
                }
            )

        async def handle_eval(request: web.Request) -> web.Response:
            sid = request.match_info["session_id"]
            events.append(("eval", sid))
            return web.json_response({"reward": 1.0})

        async def handle_close(request: web.Request) -> web.Response:
            sid = request.match_info["session_id"]
            events.append(("close", sid))
            return web.json_response({"closed": True})

        app = web.Application()
        app.router.add_post("/sessions/start", handle_start)
        app.router.add_post("/sessions/{session_id}/step", handle_step)
        app.router.add_post("/sessions/{session_id}/evaluate", handle_eval)
        app.router.add_post("/sessions/{session_id}/close", handle_close)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        worker = OSWorldEnvToolWorker.__new__(OSWorldEnvToolWorker)
        worker._configure_from_cfg(
            OmegaConf.create(
                {
                    "tools": {
                        "osworld": {
                            "server_url": f"http://127.0.0.1:{port}",
                            "start_timeout_s": 10.0,
                            "step_timeout_s": 10.0,
                            "evaluate_timeout_s": 10.0,
                            "close_timeout_s": 10.0,
                            "step_pause_s": 0.0,
                            "max_connections": 8,
                        }
                    }
                }
            )
        )

        try:
            r_start = await worker._handle_request(
                ToolChannelRequest(
                    session_id="s1",
                    request_type="session_start",
                    tool_args={
                        "task_config": {"id": "t1"},
                        "domain": "os",
                        "task_id": "t1",
                    },
                )
            )
            assert r_start.success and r_start.result["screenshot_b64"] == shot_b64

            r_step = await worker._handle_request(
                ToolChannelRequest(
                    session_id="s1",
                    request_type="execute",
                    tool_name="osworld_step",
                    tool_args={"actions": ["pyautogui.click(10, 20)"], "pause": 0.0},
                )
            )
            assert r_step.success and r_step.result["done"] is False

            r_err = await worker._handle_request(
                ToolChannelRequest(
                    session_id="s1",
                    request_type="execute",
                    tool_name="osworld_step",
                    tool_args={"actions": ["BOOM"], "pause": 0.0},
                )
            )
            assert not r_err.success and "HTTP 500" in r_err.result

            r_eval = await worker._handle_request(
                ToolChannelRequest(
                    session_id="s1",
                    request_type="execute",
                    tool_name="osworld_evaluate",
                )
            )
            assert r_eval.success and r_eval.result["reward"] == 1.0

            r_close = await worker._handle_request(
                ToolChannelRequest(session_id="s1", request_type="session_end")
            )
            assert r_close.success and r_close.result["closed"] is True
        finally:
            await worker.stop_server()
            await runner.cleanup()

        assert [e[0] for e in events] == ["start", "step", "step", "eval", "close"]

    asyncio.run(_run())


def test_osworld_env_tool_worker_multi_pool_routing() -> None:
    async def _run() -> None:
        pool_events: dict[str, list[tuple[str, str]]] = {"poolA": [], "poolB": []}
        shot_b64 = base64.b64encode(_make_png_bytes(64, 64)).decode("ascii")

        def make_app(tag: str) -> web.Application:
            async def handle_start(request: web.Request) -> web.Response:
                body = await request.json()
                pool_events[tag].append(("start", body["session_id"]))
                return web.json_response(
                    {
                        "session_id": body["session_id"],
                        "screenshot_b64": shot_b64,
                    }
                )

            async def handle_step(request: web.Request) -> web.Response:
                sid = request.match_info["session_id"]
                pool_events[tag].append(("step", sid))
                return web.json_response({"screenshot_b64": shot_b64, "done": False})

            async def handle_close(request: web.Request) -> web.Response:
                sid = request.match_info["session_id"]
                pool_events[tag].append(("close", sid))
                return web.json_response({"closed": True})

            app = web.Application()
            app.router.add_post("/sessions/start", handle_start)
            app.router.add_post("/sessions/{session_id}/step", handle_step)
            app.router.add_post("/sessions/{session_id}/close", handle_close)
            return app

        runner_a = web.AppRunner(make_app("poolA"))
        runner_b = web.AppRunner(make_app("poolB"))
        await runner_a.setup()
        await runner_b.setup()
        site_a = web.TCPSite(runner_a, "127.0.0.1", 0)
        site_b = web.TCPSite(runner_b, "127.0.0.1", 0)
        await site_a.start()
        await site_b.start()
        url_a = f"http://127.0.0.1:{site_a._server.sockets[0].getsockname()[1]}"
        url_b = f"http://127.0.0.1:{site_b._server.sockets[0].getsockname()[1]}"

        cfg = OmegaConf.create(
            {"tools": {"osworld": {"server_url": f"{url_a}, {url_b}"}}}
        )
        worker = OSWorldEnvToolWorker.__new__(OSWorldEnvToolWorker)
        worker._configure_from_cfg(cfg)
        try:
            for sid in ("s1", "s2", "s3", "s4"):
                r = await worker._handle_request(
                    ToolChannelRequest(
                        session_id=sid,
                        request_type="session_start",
                        tool_args={"task_config": {"id": sid}},
                    )
                )
                assert r.success
            # Balanced 2 + 2 across both pools
            assert len(pool_events["poolA"]) == 2
            assert len(pool_events["poolB"]) == 2
            assert worker._pool_active[url_a] == 2
            assert worker._pool_active[url_b] == 2

            # Step & close route to the exact pool that owns each session
            for sid in ("s1", "s2", "s3", "s4"):
                r_step = await worker._handle_request(
                    ToolChannelRequest(
                        session_id=sid,
                        request_type="execute",
                        tool_name="osworld_step",
                        tool_args={"actions": ["WAIT"], "pause": 0.0},
                    )
                )
                assert r_step.success
                r_close = await worker._handle_request(
                    ToolChannelRequest(session_id=sid, request_type="session_end")
                )
                assert r_close.success

            assert worker._pool_active[url_a] == 0
            assert worker._pool_active[url_b] == 0
            for tag in ("poolA", "poolB"):
                started = {sid for op, sid in pool_events[tag] if op == "start"}
                stepped = {sid for op, sid in pool_events[tag] if op == "step"}
                closed = {sid for op, sid in pool_events[tag] if op == "close"}
                assert started == stepped == closed
                assert len(started) == 2
        finally:
            await worker.stop_server()
            await runner_a.cleanup()
            await runner_b.cleanup()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Group 3: OSWorldAgentLoopWorker & Official Agent Factory
# ---------------------------------------------------------------------------


class _StubOfficialAgent:
    """Mimics OSWorld ``mm_agents.qwen.QwenAgent`` without external dependencies."""

    scripted_outputs: list[Any] = []
    reset_calls: int = 0

    def __init__(
        self,
        model: str = "qwen",
        base_url: str = "",
        temperature: float = 0.0,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        image_max: int = 20,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.image_max = image_max
        self.seen_obs: list[bytes] = []
        self._turn = 0

    def reset(self, _logger=None) -> None:
        del _logger
        type(self).reset_calls += 1

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[str]]:
        del instruction
        self.seen_obs.append(obs["screenshot"])
        item = type(self).scripted_outputs[self._turn]
        self._turn += 1
        if isinstance(item, BaseException):
            raise item
        return item


def _sample_task_answer() -> str:
    return json.dumps(
        {
            "domain": "os",
            "task_id": "t-1",
            "task_config": {"id": "t-1", "instruction": "Open terminal"},
        }
    )


class _AgentWithoutPredict:
    """Stub class missing the required ``predict`` method."""


class _AgentWithRequiredArg:
    """Stub class requiring an explicit constructor argument."""

    def __init__(self, required_flag: str) -> None:
        self.required_flag = required_flag

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[str]]:
        del instruction, obs
        return "", ["DONE"]


def _make_osworld_worker(max_turns: int = 5) -> OSWorldAgentLoopWorker:
    worker = OSWorldAgentLoopWorker.__new__(OSWorldAgentLoopWorker)
    worker.cfg = OmegaConf.create({})
    worker.max_turns = max_turns
    worker.max_consecutive_parse_errors = 3
    worker.step_pause_s = 0.0
    worker.tool_worker_name = "osworld"
    worker.agent_factory = OfficialOSWorldAgentFactory(
        agent_class_spec=f"{__name__}:_StubOfficialAgent",
        official_agent_repo=None,
        model_name="Qwen3.5-4B",
        temperature=1.0,
        top_p=0.95,
        max_tokens=2048,
        enable_thinking=False,
        timeout_s=60.0,
        keepalive_timeout_s=5.0,
        default_agent_kwargs={"image_max": 20},
        wrap_call_llm=False,
    )
    worker.session_server_client = types.SimpleNamespace(
        keepalive_timeout_s=5.0,
        session_base_url=lambda gid, sid: f"http://127.0.0.1:18200/sessions/{sid}/v1",
    )
    worker.log_info = lambda *_a, **_kw: None
    worker.log_warning = lambda *_a, **_kw: None
    return worker


def test_official_agent_factory_filters_defaults_and_resets() -> None:
    _StubOfficialAgent.reset_calls = 0
    factory = OfficialOSWorldAgentFactory(
        agent_class_spec=f"{__name__}:_StubOfficialAgent",
        official_agent_repo=None,
        model_name="Qwen3.5-4B",
        temperature=1.0,
        top_p=0.95,
        max_tokens=2048,
        enable_thinking=False,
        timeout_s=30.0,
        keepalive_timeout_s=5.0,
        default_agent_kwargs={"image_max": 12, "history_n": 100},
        wrap_call_llm=False,
    )
    agent, close_fn = factory.create("http://127.0.0.1:18200/sessions/s1/v1")
    assert isinstance(agent, _StubOfficialAgent)
    assert agent.base_url == "http://127.0.0.1:18200/sessions/s1/v1"
    assert agent.temperature == 1.0
    assert agent.image_max == 12
    assert _StubOfficialAgent.reset_calls == 1
    assert close_fn is None


def test_official_agent_factory_fails_fast_on_invalid_config() -> None:
    common_kwargs = {
        "official_agent_repo": None,
        "model_name": "Qwen3.5-4B",
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 2048,
        "enable_thinking": False,
        "timeout_s": 30.0,
        "wrap_call_llm": False,
    }

    with pytest.raises(ValueError, match="module.path:ClassName"):
        OfficialOSWorldAgentFactory(
            agent_class_spec="unknown_alias",
            **common_kwargs,
        )

    with pytest.raises(FileNotFoundError, match="official_agent_repo"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_StubOfficialAgent",
            official_agent_repo="/nonexistent/path/to/OSWorld",
            model_name="Qwen3.5-4B",
            temperature=1.0,
            top_p=0.95,
            max_tokens=2048,
            enable_thinking=False,
            timeout_s=30.0,
            wrap_call_llm=False,
        )

    with pytest.raises(ImportError, match="NoSuchAgent"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:NoSuchAgent",
            **common_kwargs,
        )

    with pytest.raises(TypeError, match="predict"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_AgentWithoutPredict",
            **common_kwargs,
        )

    with pytest.raises(ValueError, match="img_max"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_StubOfficialAgent",
            explicit_agent_kwargs={"img_max": 12},
            **common_kwargs,
        )

    with pytest.raises(ValueError, match="required_flag"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_AgentWithRequiredArg",
            **common_kwargs,
        )


def test_osworld_worker_validate_cfg_fails_fast() -> None:
    def _base_cfg() -> Any:
        return OmegaConf.create(
            {
                "session_server": {"enable": True, "generate_timeout_s": 60.0},
                "agentloop": {
                    "agent_class": f"{__name__}:_StubOfficialAgent",
                    "official_agent_repo": None,
                    "max_turns": 10,
                    "max_consecutive_parse_errors": 3,
                    "enable_thinking": False,
                    "agent_kwargs": {"image_max": 16},
                },
                "tools": {"osworld": {"server_url": "http://127.0.0.1:18080"}},
                "rollout": {"model": {"model_path": "/models/Qwen3.5-4B"}},
                "algorithm": {
                    "sampling_params": {
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "max_new_tokens": 1024,
                    }
                },
            }
        )

    factory = OSWorldAgentLoopWorker.validate_osworld_cfg(_base_cfg())
    assert factory.agent_cls is _StubOfficialAgent

    cfg_no_ss = _base_cfg()
    cfg_no_ss.session_server.enable = False
    with pytest.raises(ValueError, match="session_server.enable=True"):
        OSWorldAgentLoopWorker.validate_osworld_cfg(cfg_no_ss)

    cfg_bad_turns = _base_cfg()
    cfg_bad_turns.agentloop.max_turns = 0
    with pytest.raises(ValueError, match="max_turns"):
        OSWorldAgentLoopWorker.validate_osworld_cfg(cfg_bad_turns)

    cfg_bad_url = _base_cfg()
    cfg_bad_url.tools.osworld.server_url = "127.0.0.1:18080"
    with pytest.raises(ValueError, match="http://"):
        OSWorldAgentLoopWorker.validate_osworld_cfg(cfg_bad_url)


def test_osworld_worker_runs_multi_turn_episode_and_closes_cleanly() -> None:
    async def _run() -> None:
        worker = _make_osworld_worker(max_turns=5)
        shot1 = _make_png_bytes(64, 64, (10, 20, 30))
        shot2 = _make_png_bytes(64, 64, (40, 50, 60))
        _StubOfficialAgent.scripted_outputs = [
            ("Action: click", ["pyautogui.click(10, 20)"]),
            ("Action: done", ["DONE"]),
        ]
        env_calls: list[tuple[str, Any]] = []
        closed_http = []

        async def fake_env(req: ToolChannelRequest) -> ToolChannelResponse:
            env_calls.append((req.request_type, req.tool_name))
            if req.request_type == "session_start":
                return ToolChannelResponse(
                    success=True,
                    result={"screenshot_b64": base64.b64encode(shot1).decode("ascii")},
                )
            if req.tool_name == "osworld_step":
                done = "DONE" in (req.tool_args or {}).get("actions", [])
                return ToolChannelResponse(
                    success=True,
                    result={
                        "screenshot_b64": base64.b64encode(shot2).decode("ascii"),
                        "done": done,
                    },
                )
            if req.tool_name == "osworld_evaluate":
                return ToolChannelResponse(success=True, result={"reward": 1.0})
            return ToolChannelResponse(success=True, result={"closed": True})

        worker._call_env_tool = fake_env
        worker._build_agent = lambda base_url: (
            _StubOfficialAgent(base_url=base_url),
            lambda: closed_http.append(True),
        )

        binding = SessionBinding(group_id=7, traj_index=0, session_id="s-bb-ok")
        out, close_fields, reward = await worker.run_session_trajectory(
            binding, [1], _sample_task_answer()
        )
        assert out is None
        assert reward == 1.0
        assert close_fields == {
            "is_end": {0: False, 1: True},
            "extra_fields_train": {"idx_to_sub_traj": [0, 0]},
        }
        assert closed_http == [True]
        assert env_calls[-1] == ("session_end", None)

    asyncio.run(_run())


def test_osworld_worker_handles_410_500_and_context_length_exceeded() -> None:
    async def _run() -> None:
        shot = _make_png_bytes(64, 64, (1, 2, 3))
        shot_b64 = base64.b64encode(shot).decode("ascii")

        for exc_obj, expected_match in (
            (SessionDiscardedError("group_discarded"), "group_discarded"),
            (_TransientGenerationError("HTTP 500"), "osworld_chat_transient_error"),
            (_ContextLengthExceededError("too long"), "context_length_exceeded"),
        ):
            worker = _make_osworld_worker(max_turns=5)
            _StubOfficialAgent.scripted_outputs = [exc_obj]
            ended: list[str] = []

            async def fake_env(req: ToolChannelRequest) -> ToolChannelResponse:
                if req.request_type == "session_start":
                    return ToolChannelResponse(
                        success=True, result={"screenshot_b64": shot_b64}
                    )
                if req.request_type == "session_end":
                    ended.append(req.session_id)
                    return ToolChannelResponse(success=True, result={"closed": True})
                return ToolChannelResponse(success=True, result={"reward": 0.0})

            worker._call_env_tool = fake_env
            worker._build_agent = lambda base_url: (
                _StubOfficialAgent(base_url=base_url),
                lambda: None,
            )
            binding = SessionBinding(group_id=8, traj_index=0, session_id="s-err")
            with pytest.raises(GroupDiscarded, match=expected_match):
                await worker.run_session_trajectory(binding, [1], _sample_task_answer())
            assert len(ended) == 1

        # context_length_exceeded on turn 2 finishes cleanly and scores turn 1.
        worker = _make_osworld_worker(max_turns=5)
        _StubOfficialAgent.scripted_outputs = [
            ("Action: wait", ["WAIT"]),
            _ContextLengthExceededError("prompt too long"),
        ]

        async def fake_env2(req: ToolChannelRequest) -> ToolChannelResponse:
            if req.request_type == "session_start":
                return ToolChannelResponse(
                    success=True, result={"screenshot_b64": shot_b64}
                )
            if req.tool_name == "osworld_step":
                return ToolChannelResponse(
                    success=True, result={"screenshot_b64": shot_b64, "done": False}
                )
            if req.tool_name == "osworld_evaluate":
                return ToolChannelResponse(success=True, result={"reward": 0.5})
            return ToolChannelResponse(success=True, result={"closed": True})

        worker._call_env_tool = fake_env2
        worker._build_agent = lambda base_url: (
            _StubOfficialAgent(base_url=base_url),
            lambda: None,
        )
        binding = SessionBinding(group_id=9, traj_index=0, session_id="s-ctx2")
        _, close_fields, reward = await worker.run_session_trajectory(
            binding, [1], _sample_task_answer()
        )
        assert reward == 0.5
        assert close_fields == {
            "is_end": {0: True},
            "extra_fields_train": {"idx_to_sub_traj": [0]},
        }

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Group 4: Real Qwen3.5-4B + Official OSWorld QwenAgent TITO & Folding Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_qwen35_official_agent_chat_completions_tito_and_folding(
    enable_thinking: bool,
) -> None:
    """Verify exact token-ID, image_spans, and folding on real Qwen3.5-4B + QwenAgent."""
    model_dir = os.environ.get("RLINF_TEST_QWEN35_MODEL_DIR", "")
    osworld_repo = os.environ.get("RLINF_TEST_OSWORLD_REPO", "")
    if not os.path.isdir(model_dir) or not os.path.isdir(osworld_repo):
        pytest.skip("Local Qwen3.5-4B checkpoint or OSWorld repo not available.")
    try:
        import sglang  # noqa: F401
        from transformers import AutoProcessor
    except ImportError:
        pytest.skip("transformers or sglang not installed in this environment.")

    from rlinf.utils.multimodal_image import estimate_image_num_tokens

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=False)
    tokenizer = processor.tokenizer
    agentic_tok = get_agentic_tokenizer(
        tokenizer,
        "qwen35",
        chat_template_kwargs={"enable_thinking": enable_thinking},
    )
    chat_entry = ChatCompletions(agentic_tok, "Qwen3.5-4B", processor=processor)

    # 4 distinct screenshots with image_max=2, fold_size=1 so:
    # Turn 0: [shot0]
    # Turn 1: [shot0, shot1] (TITO continue)
    # Turn 2: [folded(shot0), shot1, shot2] (fold -> new segment)
    # Turn 3: [folded(shot0), folded(shot1), shot2, shot3] (fold -> new segment)
    shots = [
        _make_png_bytes(320, 192, (255, 0, 0)),
        _make_png_bytes(320, 192, (0, 255, 0)),
        _make_png_bytes(320, 192, (0, 0, 255)),
        _make_png_bytes(320, 192, (255, 255, 0)),
    ]
    if enable_thinking:
        scripted_raw_texts = [
            "Look at screen 1.\n</think>\n\nAction: wait 1\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n1\n</parameter>\n</function>\n</tool_call>",
            "Look at screen 2.\n</think>\n\nAction: wait 2\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n1\n</parameter>\n</function>\n</tool_call>",
            "Look at screen 3.\n</think>\n\nAction: wait 3\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n1\n</parameter>\n</function>\n</tool_call>",
            "Done.\n</think>\n\nAction: finish\n<tool_call>\n<function=computer_use>\n<parameter=action>\nterminate\n</parameter>\n<parameter=status>\nsuccess\n</parameter>\n</function>\n</tool_call>",
        ]
    else:
        scripted_raw_texts = [
            "Action: wait 1\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n1\n</parameter>\n</function>\n</tool_call>",
            "Action: wait 2\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n1\n</parameter>\n</function>\n</tool_call>",
            "Action: wait 3\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n1\n</parameter>\n</function>\n</tool_call>",
            "Action: finish\n<tool_call>\n<function=computer_use>\n<parameter=action>\nterminate\n</parameter>\n<parameter=status>\nsuccess\n</parameter>\n</function>\n</tool_call>",
        ]
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    scripted_output_ids = [
        tokenizer.encode(text, add_special_tokens=False) + [im_end_id]
        for text in scripted_raw_texts
    ]

    factory = OfficialOSWorldAgentFactory(
        agent_class_spec="mm_agents.qwen:QwenAgent",
        official_agent_repo=osworld_repo,
        model_name="Qwen3.5-4B",
        temperature=1.0,
        top_p=0.95,
        max_tokens=2048,
        enable_thinking=enable_thinking,
        timeout_s=30.0,
        keepalive_timeout_s=5.0,
        explicit_agent_kwargs={
            "image_max": 2,
            "fold_size": 1,
            "coordinate_type": "relative",
        },
        wrap_call_llm=False,
    )
    agent, close_fn = factory.create("http://127.0.0.1:18200/sessions/osw-parity/v1")
    records: list[tuple[list[int], list[list[int]], list[bytes]]] = []
    continues: list[Any] = []
    full_fresh_ids: list[list[int]] = []
    conv: ChatConversation | None = None
    last_input: list[int] | None = None
    last_output: list[int] | None = None
    last_hashes: list[str] | None = None
    last_spans: list[list[int]] | None = None

    def fake_call_llm(_self, payload: dict[str, Any], _model: str) -> str:
        nonlocal conv, last_input, last_output, last_hashes, last_spans
        idx = len(records)
        rendered = chat_entry.render(
            conv,
            (last_input or []) + (last_output or []),
            payload["messages"],
            payload.get("tools"),
        )
        fresh = chat_entry.render(None, [], payload["messages"], payload.get("tools"))
        full_fresh_ids.append(list(fresh.input_ids))
        rec = new_turn_record(
            rendered.input_ids,
            last_input,
            last_output,
            None,
            image_hashes=rendered.image_hashes,
            image_spans=rendered.image_spans,
            previous_image_hashes=last_hashes,
            previous_image_spans=last_spans,
        )
        continues.append(rec.continues_prev)
        records.append(
            (
                list(rendered.input_ids),
                list(rendered.image_spans or []),
                list(rendered.image_bytes),
            )
        )
        out_ids = list(scripted_output_ids[idx])
        decoded = chat_entry.decode_output(out_ids, matched_stop=im_end_id)
        parsed = chat_entry.parse(decoded, rendered.input_ids, None, "auto")
        conv = ChatConversation(
            messages=[*rendered.messages, parsed.message],
            tools=None,
            checkpoint=None,
            image_hashes=rendered.image_hashes,
            image_spans=rendered.image_spans,
        )
        last_input = list(rendered.input_ids)
        last_output = out_ids
        last_hashes = rendered.image_hashes
        last_spans = rendered.image_spans
        msg = parsed.message
        reasoning = (msg.get("reasoning_content") or "").strip()
        content = msg.get("content") or ""
        if reasoning:
            return f"<think>\n{reasoning}\n</think>\n\n{content.lstrip()}"
        return content

    agent.call_llm = types.MethodType(fake_call_llm, agent)
    try:
        for shot in shots:
            agent.predict("Open terminal", {"screenshot": shot})
    finally:
        if close_fn is not None:
            close_fn()

    assert len(records) == 4
    # Turn 1 continues Turn 0 (TITO); Turn 2 and Turn 3 fold -> rewrite (False)
    assert continues == [None, None, False, False]
    assert [len(spans) for _, spans, _ in records] == [1, 2, 2, 2]
    # Verify Turn 1 strictly extends Turn 0 + output 0 (TITO prefix invariant)
    turn0_prefix = records[0][0] + scripted_output_ids[0]
    assert records[1][0][: len(turn0_prefix)] == turn0_prefix
    for turn_idx, ((ids, spans, imgs), fresh_ids) in enumerate(
        zip(records, full_fresh_ids)
    ):
        assert ids == fresh_ids, (
            f"enable_thinking={enable_thinking} turn {turn_idx} TITO vs fresh mismatch"
        )
        assert len(spans) == len(imgs)
        for (start, end), raw_img in zip(spans, imgs):
            expected_tokens = estimate_image_num_tokens(raw_img, processor)
            assert end - start == expected_tokens
            assert all(tok == image_pad_id for tok in ids[start:end])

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

"""Integration test of the session server's write and read sides.

A mock sglang server (this directory's ``mock_sglang_server``,
thread-hosted) stands in for the router's backend; the real
``SessionServerWorker`` runs in a scheduler worker and forwards to it,
and the payload channels are real (two shards on this node). Downstream,
the real ``RolloutBufferWorker`` consumes the server's output. This
driver plays the two ends the buffer connects: the agent loop (it takes
the buffer's admitted requests and drives the HTTP protocol for each
group) and the actor's fetch side (it takes the delivered payload refs,
gets the payloads by key, and assembles them).

Covered: a group completing normally end to end — buffered, released as
a payload ref, fetched by key and assembled; a generate response
arriving after an abort leaving no payload; a group whose equal rewards
make the buffer drop it and release its payload; an under-reported
truncation failing loud at close; a failed background payload put voiding
the group; and the finalize part's put failing after all earlier puts
settled — the group is discarded, not delivered. Plus a pure assembly
check: constructed call records (one turn kept shorter than the engine
produced) assemble to exactly what ``get_rollout_result`` produces from
the matching agent outputs.

The scenario classes run in file order, and the buffer issues group ids
0, 1, 2, ... in admission order, so scenario k drives group id k. The two
payload put-failure scenarios use their own stacks with a failing payload
collector, so they inject isolated write failures without taking down a
channel worker or the shared stack.
"""

import asyncio
import contextvars
import importlib.util
import io
import json
import os
import pickle
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Optional

import aiohttp  # noqa: E402
import pytest
import torch

# The session server's HTTP layer, its mock engine, and the SGLang module its
# integration tests drive need fastapi and SGLang. Pure-CPU config, assembly,
# payload, proxy, and EmbodiedEntry tests run everywhere without those extras.
_HAS_SESSION_SERVER_DEPS = all(
    importlib.util.find_spec(name) is not None for name in ("fastapi", "sglang")
)
_requires_session_server_deps = pytest.mark.skipif(
    not _HAS_SESSION_SERVER_DEPS,
    reason="the session server HTTP and mock-engine tests need fastapi and SGLang",
)

import requests  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from ray.exceptions import ActorDiedError  # noqa: E402

if _HAS_SESSION_SERVER_DEPS:
    from mock_sglang_server import (  # noqa: E402
        MockSGLangServer,
        find_available_port,
    )

from rlinf.config import (  # noqa: E402
    validate_reasoning_eval_cfg,
    validate_session_server_cfg,
)
from rlinf.data.schema.embodied_types import (  # noqa: E402
    EnvPart,
    EnvTransition,
    PolicyInput,
    PolicyPart,
    TrajectoryKey,
    TrajectorySource,
)
from rlinf.data.schema.reasoning_results import GroupDelivery  # noqa: E402
from rlinf.models.embodiment.sglang_adapter import (  # noqa: E402
    EndpointSpec,
    RequestContext,
    SGLangEmbodiedAdapter,
)
from rlinf.scheduler import (  # noqa: E402
    Channel,
    Cluster,
    NodePlacementStrategy,
    PeerCommunicationError,
)
from rlinf.scheduler.channel.channel import DEFAULT_KEY  # noqa: E402
from rlinf.utils.http_client import no_proxy_env  # noqa: E402
from rlinf.workers.agent.agent_loop import (  # noqa: E402
    AgentLoopOutput,
    GroupDiscarded,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
)
from rlinf.workers.rollout.session_server.agentic_entry import (  # noqa: E402
    AgenticEntry,
    _GroupState,
    _SessionState,
)
from rlinf.workers.rollout.session_server.assembly import (  # noqa: E402
    assemble_group_payload,
    verify_group_assembly,
)
from rlinf.workers.rollout.session_server.chat_completions import (  # noqa: E402
    ChatConversation,
)
from rlinf.workers.rollout.session_server.embodied_entry import (  # noqa: E402
    EmbodiedEntry,
)
from rlinf.workers.rollout.session_server.payload import (  # noqa: E402
    GroupPayload,
    PayloadCollector,
    PayloadPart,
    PayloadWriter,
    create_payload_channels,
    estimate_payload_bytes,
    payload_channel_for,
)
from rlinf.workers.rollout.session_server.proxy import (  # noqa: E402
    ChannelSessionProxy,
    HttpSessionProxy,
    SessionEndpointSpec,
    build_session_proxy,
)
from rlinf.workers.rollout.session_server.server_worker import (  # noqa: E402
    SessionServerGroup,
    SessionServerWorker,
)
from rlinf.workers.rollout.session_server.turns import (  # noqa: E402
    UnderreportedTruncation,
    classify_turns,
    new_turn_record,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import (  # noqa: E402
    RolloutBufferWorker,
)

TASK_NAME = "searchr1"
GROUP_SIZE = 2
# The training sequence length of the chat test stack, and the sampling
# default the entry caps against it. It has to leave room for the tool block
# the chat template renders into a prompt, which the other chat tests use.
SEQ_LENGTH = 1024
DEFAULT_MAX_NEW_TOKENS = 8
LOADED_VERSION = 3
MOCK_WEIGHT_VERSION = 5
# The tool list the chat tests send, shaped like Search-R1's search tool.
CHAT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search Wikipedia.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
]
# The buffer's dataloader forms batches of rollout_batch_size *
# max_num_gen_batches samples and admits one group per sample; 16 samples
# keep it issuing while the scenarios consume the first ones.
NUM_DATASET_SAMPLES = 16


def fake_dataset():
    """Dataset items shaped for the buffer's reasoning collate."""
    return [
        SimpleNamespace(
            prompt=[100 + sample, 200 + sample, 300 + sample],
            length=3,
            idx=sample,
            answer=f"answer {sample}",
            solution=None,
            image_data=None,
            prompt_text=None,
            meta=None,
            multi_modal_inputs=None,
        )
        for sample in range(NUM_DATASET_SAMPLES)
    ]


@pytest.fixture(scope="module", autouse=True)
def _no_proxy():
    """Keep loopback HTTP calls off any ambient HTTP proxy."""
    with no_proxy_env():
        yield


@pytest.fixture(scope="module")
def cluster():
    c = Cluster(num_nodes=1)
    yield c


_CHAT_FAMILIES = {
    "qwen": ("RLINF_TEST_QWEN25_MODEL_DIR", "qwen"),
    "glm47": ("RLINF_TEST_GLM47_MODEL_DIR", "glm47"),
}


def _chat_model_dir(family="qwen") -> Optional[str]:
    """The local tokenizer directory one chat family renders with.

    None when the family's environment variable is unset, which is the
    usual case off CI. A variable naming no directory fails the test: the
    chat tests would otherwise never run where the variable is set.
    """
    import os

    env_var = _CHAT_FAMILIES[family][0]
    model_dir = os.environ.get(env_var)
    if model_dir and not os.path.isdir(model_dir):
        pytest.fail(f"{env_var} is set to {model_dir!r}, which is not a directory")
    return model_dir


def _build_env(
    cluster,
    verify_assembly,
    suffix,
    chat=False,
    family="qwen",
    reject_equal_reward=True,
    payload_collector=None,
):
    """One session server, one real rollout buffer, two payload shards,
    and a mock sglang server. ``verify_assembly`` picks the session
    server's response mode; ``suffix`` keeps the channel and group names
    of a second stack from colliding with the first; ``chat`` adds the
    tokenizer config the chat entry needs."""
    server_cfg = OmegaConf.create(
        {
            # The chat entry caps a turn at runner.seq_length; a small value
            # keeps both the cap and the rejection reachable.
            "runner": {"task_type": "reasoning", "seq_length": SEQ_LENGTH},
            "algorithm": {
                "group_size": GROUP_SIZE,
                "sampling_params": {"do_sample": False, "max_new_tokens": 8},
            },
            "rollout": {
                "return_logprobs": True,
                "router": {"max_idle_secs": 600.0},
                "model": {"model_path": _chat_model_dir(family)},
            },
            # Only the values this test needs to pick explicitly; the rest
            # of the session_server block is filled by config below, so
            # keys added there reach the worker without this file
            # drifting. Validation runs with enable still false (defaults
            # only), then the flag flips for the worker itself.
            "session_server": {
                "enable": False,
                "host": "127.0.0.1",
                "port": find_available_port(),
                "payload_put_timeout_s": 300.0,
                "max_pending_payload_bytes": 512 * 1024 * 1024,
                "generate_timeout_s": 600.0,
                "per_task": {},
                "verify_assembly": verify_assembly,
            },
        }
    )
    if chat:
        server_cfg.agentloop = {
            "agentic_tokenizer": _CHAT_FAMILIES[family][1],
        }
        server_cfg.session_server.chat_template_kwargs = {}
    server_cfg = validate_session_server_cfg(server_cfg)
    server_cfg.session_server.enable = True
    # The buffer's config: one group per training batch, the dataset
    # under admission, equal-reward rejection on (the normal scenario
    # scores its trajectories differently to survive it), and no actor
    # staleness bound so drops come only from the scenarios themselves.
    buffer_cfg = OmegaConf.create(
        {
            "algorithm": {
                "group_size": GROUP_SIZE,
                "max_num_gen_batches": 8,
                "down_sampling": {
                    "do_down_sampling": True,
                    "down_sampling_config": {
                        "reject_equal_reward": reject_equal_reward
                    },
                },
            },
            "data": {
                "rollout_batch_size": 1,
                "num_workers": 0,
                "shuffle": False,
            },
            "agentloop": {"task_name": TASK_NAME},
            "rollout_buffer": {
                # Every test in the module shares this stack, and a test that
                # leaves its group undelivered keeps that group's in-flight
                # slot, so the limit leaves room for all of them.
                "max_inflight_groups": 32,
                "max_buffered_groups": 16,
                "max_dropped_groups_per_step": 8,
            },
        }
    )

    mock = MockSGLangServer()
    mock.start()

    agent_output = Channel.create(name=f"AgentOutput{suffix}")
    dataloader = Channel.create(name=f"DataLoader{suffix}")
    rollout = Channel.create(name=f"Rollout{suffix}")
    if payload_collector is None:
        payload_channels = create_payload_channels(
            f"Payload{suffix}", num_shards=2, node_rank=0
        )
    else:
        payload_channels = [
            Channel.create(
                name=f"Payload{suffix}_{shard}",
                collector=payload_collector,
                node_rank=0,
            )
            for shard in range(2)
        ]

    server = SessionServerWorker.create_group(server_cfg).launch(
        cluster,
        name=f"SessionServer{suffix}",
        placement_strategy=NodePlacementStrategy([0]),
    )
    server.init_worker().wait()
    server.serve(mock.url, agent_output, payload_channels).wait()
    base_url = f"http://{server.get_server_address().wait()[0]}"
    assert requests.get(f"{base_url}/health", timeout=5).status_code == 200

    server.set_loaded_versions({0: LOADED_VERSION}).wait()

    buffer = RolloutBufferWorker.create_group(buffer_cfg, fake_dataset()).launch(
        cluster,
        name=f"RolloutBuffer{suffix}",
        placement_strategy=NodePlacementStrategy([0]),
    )
    buffer.set_loaded_versions({0: LOADED_VERSION}).wait()
    # Resident like serve(): dispatch and never wait on the handle.
    buffer.run_continuously(agent_output, dataloader, rollout, payload_channels)

    return SimpleNamespace(
        base_url=base_url,
        server=server,
        server_cfg=server_cfg,
        mock=mock,
        buffer=buffer,
        dataloader=dataloader,
        rollout=rollout,
        payload_channels=payload_channels,
    )


def _stop_env(env):
    env.buffer.stop().wait()
    env.server.stop().wait()
    env.mock.stop()


@pytest.fixture(scope="module")
def env(cluster):
    """The default stack, assembly verification off."""
    built = _build_env(cluster, verify_assembly=False, suffix="")
    yield built
    _stop_env(built)


@pytest.fixture(scope="module")
def chat_env(cluster):
    """The same stack with the chat entry configured; skipped when the
    local Qwen tokenizer directory is not available."""
    if not _chat_model_dir("qwen"):
        pytest.skip("set RLINF_TEST_QWEN25_MODEL_DIR to run the chat tests")
    built = _build_env(
        cluster, verify_assembly=False, suffix="Chat", chat=True, family="qwen"
    )
    yield built
    _stop_env(built)


@pytest.fixture(scope="module")
def chat_env_glm(cluster):
    """The chat entry with the GLM family; skipped without its tokenizer."""
    if not _chat_model_dir("glm47"):
        pytest.skip("set RLINF_TEST_GLM47_MODEL_DIR to run the GLM chat tests")
    built = _build_env(
        cluster, verify_assembly=False, suffix="ChatGlm", chat=True, family="glm47"
    )
    yield built
    _stop_env(built)


@pytest.fixture(scope="module")
def verify_env(cluster):
    """The same stack with assembly verification on, so generate
    responses carry logprobs."""
    built = _build_env(cluster, verify_assembly=True, suffix="Verify")
    yield built
    _stop_env(built)


def create_session(env, group_id, traj_index):
    resp = requests.post(
        f"{env.base_url}/sessions",
        json={
            "group_id": group_id,
            "traj_index": traj_index,
            "group_size": GROUP_SIZE,
            "task_name": TASK_NAME,
        },
        timeout=5,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["session_id"]


def generate(env, session_id, input_ids, sampling_params=None, extra=None):
    body = {"input_ids": input_ids}
    if sampling_params is not None:
        body["sampling_params"] = sampling_params
    if extra is not None:
        body.update(extra)
    return requests.post(
        f"{env.base_url}/sessions/{session_id}/generate", json=body, timeout=30
    )


def close(env, session_id, kept_lens=None, extra_fields_train=None):
    body = {} if kept_lens is None else {"kept_lens": kept_lens}
    if extra_fields_train is not None:
        body["verdict"] = {"extra_fields_train": extra_fields_train}
    return requests.post(
        f"{env.base_url}/sessions/{session_id}/close", json=body, timeout=30
    )


def reward(env, session_id, value):
    return requests.post(
        f"{env.base_url}/sessions/{session_id}/reward",
        json={"reward": value},
        timeout=30,
    )


def poll_channel(channel, key=DEFAULT_KEY, timeout_s=5.0):
    """Return the next item for ``key``, or None if nothing arrives in time.

    Polls with non-blocking gets: a blocking get whose wait times out here
    would stay alive inside the channel worker and silently consume
    whatever a later scenario puts for the same key.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            return channel.get_nowait(key=key)
        except asyncio.QueueEmpty:
            time.sleep(0.05)
    return None


def next_request(env, timeout_s=10.0):
    """Pop the next rollout request the buffer admitted."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            return env.dataloader.get_nowait()
        except asyncio.QueueEmpty:
            time.sleep(0.05)
    pytest.fail("the rollout buffer admitted no request in time")


def wait_for_drops(env, reason, timeout_s=15.0):
    """Poll the buffer's step metrics until it counts a drop for ``reason``.

    Each poll drains its own metrics window, but a drop lands in exactly
    one window — the one spanning the moment the buffer processed it — so
    repeated polling cannot miss it. Returns the window that saw it.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        metrics = env.buffer.get_metrics().wait()[0]
        if metrics.get(f"dropped_{reason}", 0) >= 1:
            return metrics
        time.sleep(0.1)
    pytest.fail(f"the buffer did not drop a group for reason {reason!r} in time")


def run_group(env, request, rewards):
    """Drive one admitted group as the agent loop would.

    One session per trajectory; trajectory 0 makes two generate calls
    (the second continues the first and overrides max_new_tokens,
    exercising the sampling-param merge), trajectory 1 one call; then
    close and reward. Returns the group id, the per-turn (prompt, output)
    token pairs in call order, and the session ids.
    """
    group_id = request.group_ids[0]
    prompt = list(request.input_ids[0])
    sids = [create_session(env, group_id, index) for index in range(GROUP_SIZE)]
    # The junk rlinf block must be stripped before forwarding.
    first_output = generate(env, sids[0], prompt, extra={"rlinf": {"junk": 1}}).json()[
        "output_ids"
    ]
    second_input = prompt + first_output
    second_output = generate(
        env, sids[0], second_input, sampling_params={"max_new_tokens": 5}
    ).json()["output_ids"]
    other_output = generate(env, sids[1], [10, 11]).json()["output_ids"]

    assert (
        close(env, sids[0], extra_fields_train={"idx_to_sub_traj": [0, 0]}).status_code
        == 200
    )
    assert (
        close(env, sids[1], extra_fields_train={"idx_to_sub_traj": [0]}).status_code
        == 200
    )
    assert reward(env, sids[0], rewards[0]).json()["group_complete"] is False
    assert reward(env, sids[1], rewards[1]).json()["group_complete"] is True

    turns = [
        (prompt, first_output),
        (second_input, second_output),
        ([10, 11], other_output),
    ]
    return group_id, turns, sids


def payload_group_item(env, group_id, timeout_s=2.0):
    """Poll every payload shard for one group's parts, or return None.

    The session server picks a group's shard, so look in every shard: a
    group's parts are in exactly one of them, and a group whose payload was
    released leaves nothing in any.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for channel in env.payload_channels:
            if channel.qsize(group_id):
                return channel.get_nowait(key=group_id)
        time.sleep(0.05)
    return None


def _make_http_proxy(
    base_urls: list[str],
    *,
    request_timeout_s: float = 30.0,
    keepalive_timeout_s: float = 4.0,
) -> HttpSessionProxy:
    """Build an HttpSessionProxy from URLs for unit tests."""
    return HttpSessionProxy(
        [
            SessionEndpointSpec(
                rank=index,
                node_rank=0,
                transport="http",
                http_url=url,
                request_timeout_s=request_timeout_s,
                keepalive_timeout_s=keepalive_timeout_s,
            )
            for index, url in enumerate(base_urls)
        ]
    )


def _make_worker(worker_cls, verify, base_url):
    """A loop worker built without Worker.__init__, set up against the
    session server at ``base_url``.

    return_logprobs starts as AgentLoopWorker.__init__ sets it, and
    init_worker applies the session server rule: with ``verify`` off, the
    worker must not ask for agent-side logprobs.
    """
    cfg = OmegaConf.create(
        {
            "algorithm": {"group_size": GROUP_SIZE, "recompute_logprobs": False},
            "session_server": {"enable": False, "verify_assembly": verify},
        }
    )
    # Validate with the path disabled: that fills the session_server
    # defaults without the enabled-path checks, which read the runner,
    # actor and rollout config these tests do not build.
    cfg = validate_session_server_cfg(cfg)
    cfg.session_server.enable = True
    worker = worker_cls.__new__(worker_cls)
    worker.print_outputs = False
    worker.cfg = cfg
    worker.return_logprobs = not cfg.algorithm.recompute_logprobs
    worker.extra_keys_turn = None
    worker.extra_keys_traj = None
    worker._rank = 0
    worker._cluster_node_rank = 0
    worker._session_binding = contextvars.ContextVar(
        "rlinf_agent_session_binding", default=None
    )
    worker.init_worker(
        None,
        None,
        None,
        None,
        None,
        session_proxy=_make_http_proxy(
            [base_url],
            request_timeout_s=30.0,
            keepalive_timeout_s=4.0,
        ),
    )
    return worker


class TestSessionServerConfig:
    """The config checks, which build no environment."""

    @staticmethod
    def _session_server_cfg(**session_server):
        return OmegaConf.create({"session_server": {"enable": False, **session_server}})

    @pytest.mark.parametrize("enable", [False, True])
    def test_chat_template_kwargs_must_be_a_mapping(self, enable):
        """A non-mapping chat_template_kwargs is refused by name, with the
        flag off as well: the check runs before the value is converted."""
        cfg = self._session_server_cfg(enable=enable, chat_template_kwargs=123)
        with pytest.raises(ValueError, match="chat_template_kwargs must be a mapping"):
            validate_session_server_cfg(cfg)

    def test_reasoning_eval_rejects_an_enabled_session_server(self):
        """Only the asynchronous training runner drives the session servers:
        an eval run with them enabled would wait for closes no agent sends."""
        cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning_eval"},
                "session_server": {"enable": True},
            }
        )
        with pytest.raises(ValueError, match="is not supported for runner.task_type"):
            validate_reasoning_eval_cfg(cfg)

    @pytest.mark.parametrize(
        ("training_backend", "reward_type"),
        [
            ("megatron", "searchr1"),
            ("fsdp", "searchr1"),
            ("fsdp", "custom_agent"),
            ("fsdp", None),
        ],
    )
    def test_enabled_session_server_accepts_megatron_fsdp_and_any_task(
        self, training_backend, reward_type, monkeypatch
    ):
        """Session server validation accepts both Megatron and FSDP actors
        and does not restrict reward.reward_type to searchr1."""
        import sys

        import rlinf.config as cfg_mod

        placement = SimpleNamespace(rollout_num_model_instances=2)
        monkeypatch.setitem(sys.modules, "sglang_router", SimpleNamespace())
        monkeypatch.setattr(cfg_mod, "Cluster", lambda *a, **kw: None)
        monkeypatch.setattr(
            cfg_mod, "ModelParallelComponentPlacement", lambda *a, **kw: placement
        )
        cfg_dict = {
            "cluster": {},
            "runner": {"task_type": "reasoning", "async_mode": True},
            "actor": {"training_backend": training_backend},
            "rollout": {
                "sglang": {"backend_type": "server"},
                "pause_mode": "retract",
            },
            "session_server": {"enable": True},
        }
        if reward_type is not None:
            cfg_dict["reward"] = {"reward_type": reward_type}
        cfg = validate_session_server_cfg(OmegaConf.create(cfg_dict))
        assert cfg.session_server.enable is True
        assert cfg.rollout.router.enable is True
        assert cfg.rollout.router.policy == "manual"

    def test_agentic_session_server_rejects_channel_transport_and_disabled_router(self):
        """Agentic configs reject non-HTTP transport and explicitly disabled router
        at config validation time instead of failing during worker startup."""
        channel_cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning", "async_mode": True},
                "actor": {"training_backend": "fsdp"},
                "rollout": {
                    "sglang": {"backend_type": "server"},
                    "pause_mode": "retract",
                },
                "session_server": {"enable": True, "transport": "channel"},
            }
        )
        with pytest.raises(ValueError, match="session_server.transport"):
            validate_session_server_cfg(channel_cfg)

        disabled_router_cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning", "async_mode": True},
                "actor": {"training_backend": "fsdp"},
                "rollout": {
                    "sglang": {"backend_type": "server"},
                    "pause_mode": "retract",
                    "router": {"enable": False},
                },
                "session_server": {"enable": True},
            }
        )
        with pytest.raises(ValueError, match="rollout.router.enable"):
            validate_session_server_cfg(disabled_router_cfg)

    def test_enabled_session_server_rejects_unsupported_backend(self):
        """An unsupported actor.training_backend is still rejected."""
        cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning", "async_mode": True},
                "actor": {"training_backend": "unknown_backend"},
                "rollout": {
                    "sglang": {"backend_type": "server"},
                    "pause_mode": "retract",
                },
                "session_server": {"enable": True},
            }
        )
        with pytest.raises(ValueError, match="actor.training_backend"):
            validate_session_server_cfg(cfg)

    def test_agentic_tokenizer_parser_mismatch_rejected_for_non_searchr1_task(
        self, monkeypatch
    ):
        """Non-Search-R1 tasks still validate agentloop.agentic_tokenizer
        against rollout.sglang.tool_call_parser."""
        import sys

        import rlinf.config as cfg_mod

        placement = SimpleNamespace(rollout_num_model_instances=2)
        monkeypatch.setitem(sys.modules, "sglang_router", SimpleNamespace())
        monkeypatch.setattr(cfg_mod, "Cluster", lambda *a, **kw: None)
        monkeypatch.setattr(
            cfg_mod, "ModelParallelComponentPlacement", lambda *a, **kw: placement
        )
        base_cfg = {
            "cluster": {},
            "runner": {"task_type": "reasoning", "async_mode": True},
            "actor": {"training_backend": "fsdp"},
            "reward": {"reward_type": "custom_agent"},
            "agentloop": {"agentic_tokenizer": "glm47"},
            "rollout": {
                "sglang": {"backend_type": "server", "tool_call_parser": "hermes"},
                "pause_mode": "retract",
            },
            "session_server": {"enable": True},
        }
        with pytest.raises(ValueError, match="tool_call_parser='glm47'"):
            validate_session_server_cfg(OmegaConf.create(base_cfg))
        with pytest.raises(ValueError, match="tool_call_parser='glm47'"):
            cfg_mod.validate_searchr1_cfg(OmegaConf.create(base_cfg))

        matched_cfg = OmegaConf.create(base_cfg)
        matched_cfg.rollout.sglang.tool_call_parser = "glm47"
        assert validate_session_server_cfg(matched_cfg).session_server.enable is True
        assert cfg_mod.validate_searchr1_cfg(matched_cfg) is matched_cfg

    def test_validate_async_agent_cfg_scopes_and_checks_actor_backend(self):
        """validate_async_agent_cfg skips non-agentic runners and rejects
        unsupported async actor backends even when session_server is off."""
        import rlinf.config as cfg_mod

        non_agentic = OmegaConf.create(
            {
                "runner": {"task_type": "embodied", "async_mode": True},
                "actor": {"training_backend": "fsdp"},
                "rollout": {"rollout_backend": "huggingface"},
            }
        )
        assert cfg_mod.validate_async_agent_cfg(non_agentic) is non_agentic

        bad_backend = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning", "async_mode": True},
                "actor": {"training_backend": "unknown_backend"},
                "agentloop": {"task_name": "custom_agent"},
                "rollout": {
                    "rollout_backend": "sglang",
                    "sglang": {"backend_type": "server"},
                },
            }
        )
        with pytest.raises(ValueError, match="actor.training_backend"):
            cfg_mod.validate_async_agent_cfg(bad_backend)

        bad_fsdp_is = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning", "async_mode": True},
                "actor": {"training_backend": "fsdp"},
                "algorithm": {"importance_sampling_fix": True},
                "agentloop": {"task_name": "custom_agent"},
                "rollout": {
                    "rollout_backend": "sglang",
                    "sglang": {"backend_type": "server"},
                },
            }
        )
        with pytest.raises(ValueError, match="importance_sampling_fix"):
            cfg_mod.validate_async_agent_cfg(bad_fsdp_is)


class TestAssembly:
    def test_assembled_result_matches_get_rollout_result(self):
        """Constructed call records assemble to the agent loop's result.

        Trajectory 0 has two turns, the first kept shorter than the engine
        produced (the agent truncated at a stop token); trajectory 1 one
        full turn. The parts are handed to the assembly out of order.
        """
        loaded, engine = 3, 5

        traj0_turn0 = PayloadPart(
            group_id=0,
            traj_index=0,
            turn_index=0,
            input_ids=[1, 2, 3],
            output_ids=[10, 11, 12, 13, 14, 15, 16, 17],
            logprobs=[-0.1 * i for i in range(8)],
            version_start=loaded,
            weight_version=engine,
            finish_reason={"type": "stop"},
        )
        # The agent kept 4 tokens and built the next prompt on them; the
        # extra token 99 stands for the appended tool response.
        traj0_turn1 = PayloadPart(
            group_id=0,
            traj_index=0,
            turn_index=1,
            input_ids=[1, 2, 3, 10, 11, 12, 13, 99],
            output_ids=[20, 21, 22, 23, 24],
            logprobs=[-0.2 * i for i in range(5)],
            version_start=loaded,
            weight_version=engine,
            finish_reason={"type": "stop"},
        )
        traj1_turn0 = PayloadPart(
            group_id=0,
            traj_index=1,
            turn_index=0,
            input_ids=[7, 8],
            output_ids=[30, 31, 32, 33, 34, 35, 36, 37],
            logprobs=[-0.3 * i for i in range(8)],
            version_start=loaded,
            weight_version=engine,
            finish_reason={"type": "stop"},
        )
        finalize = PayloadPart(
            group_id=0,
            traj_index=-1,
            turn_index=-1,
            input_ids=[],
            output_ids=[],
            logprobs=None,
            version_start=loaded,
            weight_version=engine,
            finish_reason={},
            last=True,
            rewards=[0.7, 0.4],
            verdicts={
                0: {
                    "kept_lens": {0: 4, 1: 5},
                    "continues_prev": [False, True],
                    "is_end": {0: False, 1: False},
                    "extra_fields_train": {"idx_to_sub_traj": [0, 0]},
                },
                1: {
                    "kept_lens": {0: 8},
                    "continues_prev": [False],
                    "is_end": {0: False},
                    "extra_fields_train": {"idx_to_sub_traj": [0]},
                },
            },
        )

        def agent_output(part, kept, reward_score):
            # The agent view of the same call: the same truncation the
            # verdict declares, versions the engine stamped.
            return AgentLoopOutput(
                prompt_ids=list(part.input_ids),
                response_ids=part.output_ids[:kept],
                response_logprobs=part.logprobs[:kept],
                reward_score=reward_score,
                version_start=part.version_start,
                version_end=part.weight_version,
            )

        task_results = [
            MultiAgentLoopOutput(
                single_turn_outputs=[
                    agent_output(traj0_turn0, 4, 0.7),
                    agent_output(traj0_turn1, 5, 0.7),
                ]
            ),
            MultiAgentLoopOutput(
                single_turn_outputs=[agent_output(traj1_turn0, 8, 0.4)]
            ),
        ]
        # get_rollout_result only reads these two attributes.
        worker = MultiAgentLoopWorker.__new__(MultiAgentLoopWorker)
        worker.print_outputs = False
        worker.return_logprobs = True
        reference = worker.get_rollout_result(
            task_results, None, None, None, {"idx_to_sub_traj": [0, 0, 0]}
        )

        assembled = assemble_group_payload(
            GroupPayload(
                group_id=0,
                parts=[traj0_turn1, finalize, traj1_turn0, traj0_turn0],
            ),
            return_logprobs=True,
        )

        for field in (
            "num_sequence",
            "group_size",
            "idx_to_traj",
            "input_ids",
            "prompt_lengths",
            "response_lengths",
            "rollout_logprobs",
            "is_end",
            "rewards",
            "extra_fields_train",
            "version_start",
            "version_end",
        ):
            assert getattr(assembled, field) == getattr(reference, field), field


@_requires_session_server_deps
class TestNormalCompletion:
    def test_group_is_released_fetched_and_assembled(self, env):
        request = next_request(env)
        assert request.group_ids == [0]
        assert request.task_names == [TASK_NAME]
        assert request.n == GROUP_SIZE
        group_id, turns, sids = run_group(env, request, rewards=(1.0, 0.5))

        # What was forwarded: routing key header, stripped rlinf block,
        # forced return_logprob, merged sampling params.
        generates = [
            record
            for record in env.mock.request_log
            if record["path"] == "/generate"
            and record["headers"]["x-smg-routing-key"] == str(group_id)
        ]
        assert len(generates) == 3
        for record in generates:
            assert "rlinf" not in record["body"]
            assert record["body"]["return_logprob"] is True
        assert generates[0]["body"]["sampling_params"] == {
            "temperature": 0,
            "max_new_tokens": 8,
        }
        assert generates[1]["body"]["sampling_params"] == {
            "temperature": 0,
            "max_new_tokens": 5,
        }

        env.buffer.release_batch(version=0).wait()

        # The buffer delivered the group as a payload ref; the actor side
        # resolves it, fetches by key, and assembles.
        delivery = poll_channel(env.rollout)
        assert isinstance(delivery, GroupDelivery)
        assert delivery.group_id == group_id
        assert delivery.task_name == TASK_NAME
        channel = payload_channel_for(
            delivery.payload_ref.locator, env.payload_channels
        )
        payload = poll_channel(channel, key=delivery.payload_ref.key)
        assert isinstance(payload, GroupPayload)
        result = assemble_group_payload(payload, return_logprobs=True)
        assert result.num_sequence == 3
        assert result.group_size == GROUP_SIZE
        assert result.idx_to_traj == [0, 0, 1]
        assert result.input_ids == [prompt + output for prompt, output in turns]
        assert result.prompt_lengths == [len(prompt) for prompt, _ in turns]
        assert result.response_lengths == [len(output) for _, output in turns]
        assert result.rollout_logprobs is not None
        assert [len(lp) for lp in result.rollout_logprobs] == result.response_lengths
        assert result.rewards == [1.0, 1.0, 0.5]
        assert result.extra_fields_train == {"idx_to_sub_traj": [0, 0, 0]}
        assert result.version_start == [LOADED_VERSION] * 3
        assert result.version_end == [MOCK_WEIGHT_VERSION] * 3

        # The group is taken: nothing is left under its payload key.
        assert poll_channel(channel, key=group_id, timeout_s=1) is None
        # The group is spent: its sessions answer unknown from now on.
        assert generate(env, sids[0], [1]).status_code == 404

    def test_retried_close_and_reward_after_delivery_answer_success(self, env):
        """The client resends a close or reward whose response was lost.

        The group is delivered by then and its sessions are gone, so the
        retried call has nothing left to do; it must still succeed, and it
        must not make the buffer see a second record for the group.
        """
        request = next_request(env)
        group_id, _turns, sids = run_group(env, request, rewards=(1.0, 0.5))
        env.buffer.release_batch(version=0).wait()
        delivery = poll_channel(env.rollout)
        assert isinstance(delivery, GroupDelivery)
        assert delivery.group_id == group_id

        # run_group's reward on the last session completed the group: that
        # is the call whose response the client can lose.
        retried_reward = reward(env, sids[1], 0.5)
        assert retried_reward.status_code == 200, retried_reward.text
        assert retried_reward.json() == {"group_complete": True}
        retried_close = close(env, sids[0])
        assert retried_close.status_code == 200, retried_close.text
        assert retried_close.json() == {}

        # One record for the group, and only one.
        assert poll_channel(env.rollout, timeout_s=1) is None


@_requires_session_server_deps
class TestAgentLoopSessionTransport:
    """The agent loop over the session server, driven end to end.

    With verify_assembly off, the session server keeps logprobs out of its
    responses (training reads them from the payload), so the agent loop
    must not ask for agent-side logprobs.
    """

    @pytest.mark.parametrize("verify", [False, True])
    def test_group_runs_and_delivers_with_logprob_rule(self, request, cluster, verify):
        env = request.getfixturevalue("verify_env" if verify else "env")
        rollout_request = next_request(env)
        group_id = rollout_request.group_ids[0]
        prompt_ids = rollout_request.input_ids[0]

        worker = _make_worker(TwoTurnLogprobLoopWorker, verify, env.base_url)

        asyncio.run(
            worker.run_agentloop_rollout_group(
                prompt_ids,
                rollout_request.answers[0],
                GROUP_SIZE,
                env.rollout,
                group_id,
                TASK_NAME,
            )
        )
        # The session-server rule under test: agent-side logprobs are
        # collected only for the assembly check.
        assert worker.return_logprobs is verify

        env.buffer.release_batch(version=0).wait()
        delivery = poll_channel(env.rollout)
        assert isinstance(delivery, GroupDelivery)
        assert delivery.group_id == group_id
        channel = payload_channel_for(
            delivery.payload_ref.locator, env.payload_channels
        )
        payload = poll_channel(channel, key=delivery.payload_ref.key)
        assert isinstance(payload, GroupPayload)
        result = assemble_group_payload(payload, return_logprobs=True)
        # Every turn of both trajectories carries per-token logprobs.
        assert result.rollout_logprobs is not None
        assert [len(lp) for lp in result.rollout_logprobs] == result.response_lengths
        if verify:
            # This agent marks every turn's answer as ended; the assembled
            # result must carry those flags, not a default.
            assert result.is_end == [True] * result.num_sequence
            verify_record = next(part.verify for part in payload.parts if part.last)
            verify_group_assembly(result, verify_record, env.server_cfg)


@_requires_session_server_deps
class TestHttpSessionProxyRetry:
    """Connection failures on the idempotent lifecycle calls are resent.

    A pooled connection the server has just closed surfaces as a reset on
    the next request; without the resend, one such connection would fail
    the trajectory and, through the agent loop, the whole run.
    """

    class _StubClient:
        """An HTTP client that fails its first ``failures`` calls."""

        def __init__(self, failures, error, response):
            self.calls = 0
            self._failures = failures
            self._error = error
            self._response = response

        async def post(self, path, body=None, *, timeout_s=None):
            self.calls += 1
            if self.calls <= self._failures:
                raise self._error
            return self._response

    @staticmethod
    def _transport(stub):
        transport = _make_http_proxy(
            ["http://127.0.0.1:1"], request_timeout_s=30.0, keepalive_timeout_s=4.0
        )
        # The pool of real clients is unused: every call goes to the stub.
        transport._clients[0] = stub
        return transport

    @pytest.mark.parametrize(
        "error",
        [aiohttp.ClientOSError("reset by peer"), aiohttp.ServerDisconnectedError()],
        ids=["reset", "disconnected"],
    )
    def test_close_is_resent(self, error):
        stub = self._StubClient(failures=1, error=error, response={})
        asyncio.run(self._transport(stub).close(1, "sid", {}))
        assert stub.calls == 2

    def test_reward_and_abort_are_resent(self):
        for path in ("reward", "abort"):
            stub = self._StubClient(
                failures=1, error=aiohttp.ClientOSError("x"), response={}
            )
            transport = self._transport(stub)
            if path == "reward":
                asyncio.run(transport.reward(1, "sid", 1.0))
            else:
                asyncio.run(transport.abort(1, "reason"))
            assert stub.calls == 2

    def test_create_and_generate_are_not_resent(self):
        """A resent create opens a second session and a resent generate
        samples the turn again, so neither may retry."""
        stub = self._StubClient(
            failures=1, error=aiohttp.ClientOSError("x"), response={}
        )
        with pytest.raises(aiohttp.ClientOSError):
            asyncio.run(
                self._transport(stub).create_session(1, 0, GROUP_SIZE, TASK_NAME)
            )
        assert stub.calls == 1

        stub = self._StubClient(
            failures=1, error=aiohttp.ClientOSError("x"), response={}
        )
        with pytest.raises(aiohttp.ClientOSError):
            asyncio.run(self._transport(stub).generate(1, "sid", [1, 2]))
        assert stub.calls == 1


class TwoTurnLogprobLoopWorker(MultiAgentLoopWorker):
    """Two generate turns per trajectory, with the per-token logprob
    check of Search-R1.

    Turn one continues into turn two (the tool response becomes the next
    turn's input); the second generate ends the trajectory. The rewards
    differ per trajectory so the equal-reward rejection lets the group
    through.
    """

    async def pre_process_query(self, prompt_ids, answer):
        return list(prompt_ids), {}

    async def generate_llm_response(
        self, generate_context, trace_prints, problem_prompt_ids, turn_prompt_ids
    ):
        result = await self.generate(turn_prompt_ids)
        response_ids = result["output_ids"]
        logprobs = result.get("logprobs") if self.return_logprobs else None
        if self.return_logprobs and (
            logprobs is None or len(logprobs) != len(response_ids)
        ):
            raise ValueError("one rollout logprob per generated token is required")
        binding = self._session_binding.get()
        output = AgentLoopOutput(
            prompt_ids=turn_prompt_ids,
            response_ids=response_ids,
            response_logprobs=logprobs,
            is_end=True,
            reward_score=1.0 if binding.traj_index == 0 else 0.5,
        )
        generate_context["turns"] = generate_context.get("turns", 0) + 1
        return (
            generate_context["turns"] < 2,
            response_ids,
            "",
            output,
        )

    async def generate_tool_response(
        self,
        generate_context,
        trace_prints,
        problem_prompt_ids,
        turn_prompt_ids,
        llm_response_ids,
        llm_response_text,
    ):
        return True, turn_prompt_ids + llm_response_ids + [77]

    async def post_process_query(self, generate_context, output):
        return output


@_requires_session_server_deps
class TestAbort:
    def test_late_response_after_abort_is_dropped_by_the_buffer(self, env):
        request = next_request(env)
        group_id = request.group_ids[0]
        sid = create_session(env, group_id, 0)

        env.mock.latency_s = 0.5
        outcome = {}

        def slow_generate():
            outcome["response"] = generate(env, sid, [1, 2, 3])

        before = len(env.mock.request_log)
        thread = threading.Thread(target=slow_generate)
        thread.start()
        # Wait until the generate reached the engine: the mock logs a request
        # before it starts its latency, so the request is in flight.
        deadline = time.monotonic() + 10
        while len(env.mock.request_log) == before:
            assert time.monotonic() < deadline, "the generate never reached the engine"
            time.sleep(0.01)
        abort = requests.post(
            f"{env.base_url}/groups/{group_id}/abort",
            json={"reason": "agent_reset"},
            timeout=5,
        )
        thread.join(timeout=30)
        env.mock.latency_s = 0.0

        assert abort.status_code == 200
        # The generate was still in flight when the group was aborted: its
        # late response is rejected and writes nothing.
        assert outcome["response"].status_code == 410
        # Close and reward after the abort are dropped, not errors.
        assert close(env, sid).status_code == 200
        assert reward(env, sid, 0.0).status_code == 200

        # The buffer consumed the discard record: the group is dropped and
        # returns its admission capacity.
        metrics = wait_for_drops(env, "agent_reset")
        assert metrics["dropped_groups"] == 1
        assert payload_group_item(env, group_id) is None
        assert poll_channel(env.rollout, timeout_s=2) is None


@_requires_session_server_deps
class TestEqualRewardDrop:
    def test_equal_reward_group_is_dropped_and_payload_released(self, env):
        request = next_request(env)
        group_id = request.group_ids[0]
        run_group(env, request, rewards=(0.5, 0.5))

        # A group whose trajectories all scored the same carries no group
        # signal: the buffer drops it and releases its payload — the actor
        # would never fetch it, so the queue must not hold it forever.
        metrics = wait_for_drops(env, "equal_reward")
        assert metrics["dropped_groups"] == 1
        assert payload_group_item(env, group_id) is None
        assert poll_channel(env.rollout, timeout_s=2) is None


class TestTurnClassification:
    """The turn-by-turn prefix classification of one trajectory."""

    @staticmethod
    def _turns(third_tail):
        """Three turns: 10 tokens in and 5 out, then 20 in and 10 out.

        ``third_tail`` is what the third turn's input adds after the second
        turn's input, so a test picks whether the third turn kept the whole
        second output or broke inside it.
        """
        first_input = list(range(10))
        first_output = list(range(100, 105))
        second_input = first_input + first_output + list(range(200, 205))
        second_output = list(range(300, 310))
        return [
            new_turn_record(first_input, None, None, None),
            new_turn_record(second_input, first_input, first_output, None),
            new_turn_record(
                second_input + third_tail, second_input, second_output, None
            ),
        ]

    def test_third_turn_that_holds_the_second_output_continues(self):
        """A third turn whose prompt holds the second turn's whole output
        continues the second turn."""
        turns = self._turns(list(range(300, 310)) + list(range(400, 402)))
        continues, counts = classify_turns(turns, [5, 10, 2], set(), None, 0, 0)
        assert continues == [False, True, True]
        assert counts.continuous == 2

    def test_third_turn_that_breaks_inside_the_second_output_is_underreported(self):
        """A third turn that breaks inside the second turn's kept output is
        an under-reported truncation.

        The third prompt holds only 5 of the 10 output tokens that the close
        declares as kept for the second turn. The check compares the third
        turn with the second; compared with the first turn, the same prompt
        would pass as a continuation.
        """
        turns = self._turns(list(range(300, 305)) + list(range(400, 403)))
        with pytest.raises(UnderreportedTruncation):
            classify_turns(turns, [5, 10, 2], set(), None, 0, 0)

    def test_third_turn_that_breaks_inside_the_second_output_rewrites_for_chat(self):
        """For a chat agent the same break counts as a rewritten history.

        A chat agent that shortened the second answer sends such a prompt,
        so the turn starts a new segment instead of failing the close.
        """
        turns = self._turns(list(range(300, 305)) + list(range(400, 403)))
        continues, counts = classify_turns(turns, [5, 10, 2], set(), "chat", 0, 0)
        assert continues == [False, True, False]
        assert counts.rewritten == 1


@_requires_session_server_deps
class TestRewriteMetric:
    """prefix_rewritten counts the turns that are recorded."""

    def test_a_rewrite_whose_forward_fails_is_counted_once(self, env, monkeypatch):
        """A request that rewrites history counts only when its turn is
        recorded: a failed forward writes no turn, and the retry that
        succeeds counts the rewrite once."""
        request = next_request(env)
        sid = create_session(env, request.group_ids[0], 0)
        assert generate(env, sid, [1, 2, 3]).status_code == 200
        env.server.get_metrics().wait()

        # A request that breaks inside the first turn's input is a rewrite.
        abort = {"value": True}
        response_body = env.mock._generate_response

        def response_with_abort(body):
            response = response_body(body)
            if abort["value"]:
                response["meta_info"]["finish_reason"] = {"type": "abort"}
            return response

        monkeypatch.setattr(env.mock, "_generate_response", response_with_abort)
        assert generate(env, sid, [7, 8, 9]).status_code == 503
        metrics = env.server.get_metrics().wait()[0]
        assert metrics.get("session_server/prefix_rewritten", 0) == 0

        abort["value"] = False
        assert generate(env, sid, [7, 8, 9]).status_code == 200
        # The rewrite is counted with the turn it belongs to.
        metrics = env.server.get_metrics().wait()[0]
        assert metrics.get("session_server/prefix_rewritten", 0) == 1
        assert close(env, sid).status_code == 200


@_requires_session_server_deps
class TestUnderreportedTruncation:
    def test_close_fails_loud_on_under_reported_truncation(self, env):
        request = next_request(env)
        group_id = request.group_ids[0]
        sid = create_session(env, group_id, 0)

        first_input = [7, 8, 9]
        first_output = generate(env, sid, first_input).json()["output_ids"]
        assert len(first_output) == 8

        # The agent kept only 4 tokens of the first output but declares the
        # full 8 at close: the break inside the declared kept output must
        # fail loud instead of assembling wrong training data.
        second_input = first_input + first_output[:4] + [424242]
        assert generate(env, sid, second_input).status_code == 200

        resp = close(env, sid, kept_lens={"0": 8})
        assert resp.status_code == 500
        assert "declared" in resp.json()["error"]

        # Nothing left the session server, so the buffer never heard of the
        # group: nothing delivered, nothing dropped.
        assert poll_channel(env.rollout, timeout_s=2) is None
        assert payload_group_item(env, group_id) is None
        metrics = env.buffer.get_metrics().wait()[0]
        assert metrics["dropped_groups"] == 0


@_requires_session_server_deps
class TestVerdictValidation:
    def test_close_rejects_unsupported_verdict_fields(self, env):
        """A verdict the session server does not support fails at close."""
        # A group id outside the buffer worker's sequence: this scenario
        # never finalizes, so it must not shift the ids the drop-path
        # scenarios pin their shard choice on.
        group_id = 4242
        sid = create_session(env, group_id, 0)
        generate(env, sid, [7, 8, 9])

        # An unknown verdict key, a field that does not cover the turn,
        # and a non-scalar value are all rejected; nothing is committed,
        # so the same session still closes cleanly afterwards.
        resp = requests.post(
            f"{env.base_url}/sessions/{sid}/close",
            json={"verdict": {"per_turn_rewards": [0.5]}},
            timeout=30,
        )
        assert resp.status_code == 400
        assert "unsupported verdict fields" in resp.json()["error"]

        resp = close(env, sid, extra_fields_train={"idx_to_sub_traj": [0, 0]})
        assert resp.status_code == 400
        assert "idx_to_sub_traj" in resp.json()["error"]

        resp = close(env, sid, extra_fields_train={"idx_to_sub_traj": ["x"]})
        assert resp.status_code == 400
        assert "idx_to_sub_traj" in resp.json()["error"]

        resp = close(env, sid, extra_fields_train={"idx_to_sub_traj": [0]})
        assert resp.status_code == 200

    def test_close_rejects_a_non_bool_is_end(self, env):
        """is_end must map a turn index to a bool: it becomes each sequence's
        ended flag, so another shape is rejected, and the session still
        closes cleanly afterwards."""
        sid = create_session(env, 4241, 0)
        generate(env, sid, [7, 8, 9])

        resp = requests.post(
            f"{env.base_url}/sessions/{sid}/close",
            json={"is_end": {"0": 1}},
            timeout=30,
        )
        assert resp.status_code == 400
        assert "is_end[0] must be a bool" in resp.json()["error"]

        resp = requests.post(
            f"{env.base_url}/sessions/{sid}/close",
            json={"is_end": [True]},
            timeout=30,
        )
        assert resp.status_code == 400
        assert "is_end must map" in resp.json()["error"]

        assert close(env, sid).status_code == 200


@_requires_session_server_deps
class TestNotTraining:
    def test_dropped_turn_is_assembled_out_and_next_turn_pairs_back(self):
        """A not_training turn stays in the payload but yields no sequence,
        and the turn after it pairs with the last kept turn.

        The flag is set server-side by the chat entry's rollback, never by
        a close verdict; this exercises the assembly contract directly.
        """
        loaded, engine = 3, 5
        first_input = [1, 2, 3]
        first_output = [10, 11]
        retry_output = [40, 41]
        third_output = [20, 21]

        traj0_turn0 = PayloadPart(
            group_id=0,
            traj_index=0,
            turn_index=0,
            input_ids=first_input,
            output_ids=first_output,
            logprobs=[-0.1, -0.2],
            version_start=loaded,
            weight_version=engine,
            finish_reason={"type": "stop"},
        )
        traj0_turn1 = PayloadPart(
            group_id=0,
            traj_index=0,
            turn_index=1,
            input_ids=first_input + first_output,
            output_ids=retry_output,
            logprobs=[-0.3, -0.4],
            version_start=loaded,
            weight_version=engine,
            finish_reason={"type": "stop"},
        )
        # Continues turn 0, not the dropped turn 1.
        traj0_turn2 = PayloadPart(
            group_id=0,
            traj_index=0,
            turn_index=2,
            input_ids=first_input + first_output,
            output_ids=third_output,
            logprobs=[-0.5, -0.6],
            version_start=loaded,
            weight_version=engine,
            finish_reason={"type": "stop"},
        )
        finalize = PayloadPart(
            group_id=0,
            traj_index=-1,
            turn_index=-1,
            input_ids=[],
            output_ids=[],
            logprobs=None,
            version_start=loaded,
            weight_version=engine,
            finish_reason={},
            last=True,
            rewards=[1.0],
            verdicts={
                0: {
                    "kept_lens": {0: 2, 1: 2, 2: 2},
                    "continues_prev": [False, False, True],
                    "not_training": {1: True},
                    "is_end": {0: False, 1: False, 2: False},
                    "extra_fields_train": {},
                },
            },
        )
        payload = GroupPayload(
            group_id=0,
            parts=[traj0_turn2, finalize, traj0_turn0, traj0_turn1],
        )

        result = assemble_group_payload(payload, return_logprobs=True)
        assert result.num_sequence == 2
        assert result.idx_to_traj == [0, 0]
        assert result.input_ids == [
            first_input + first_output,
            first_input + first_output + third_output,
        ]
        assert result.response_lengths == [2, 2]

    def test_extra_fields_follow_the_trained_turns(self):
        """An extra training field covers the trained turns, not the dropped
        one, and rides the payload in turn order.

        Turn 1 (the retry) is dropped, so the two values belong to turns 0
        and 2.
        """
        loaded, engine = 3, 5
        first_input = [1, 2, 3]
        first_output = [10, 11]

        def turn(index, output_ids, input_ids):
            return PayloadPart(
                group_id=0,
                traj_index=0,
                turn_index=index,
                input_ids=input_ids,
                output_ids=output_ids,
                logprobs=[-0.1, -0.2],
                version_start=loaded,
                weight_version=engine,
                finish_reason={"type": "stop"},
            )

        turns = [
            turn(0, first_output, first_input),
            turn(1, [40, 41], first_input + first_output),
            turn(2, [20, 21], first_input + first_output),
        ]
        finalize = PayloadPart(
            group_id=0,
            traj_index=-1,
            turn_index=-1,
            input_ids=[],
            output_ids=[],
            logprobs=None,
            version_start=loaded,
            weight_version=engine,
            finish_reason={},
            last=True,
            rewards=[1.0],
            verdicts={
                0: {
                    "kept_lens": {0: 2, 1: 2, 2: 2},
                    "continues_prev": [False, False, True],
                    "not_training": {1: True},
                    "is_end": {0: False, 1: False, 2: False},
                    "extra_fields_train": {"idx_to_sub_traj": [0, 7]},
                },
            },
        )
        payload = GroupPayload(group_id=0, parts=[*turns, finalize])

        result = assemble_group_payload(payload, return_logprobs=True)
        assert result.num_sequence == 2
        assert result.extra_fields_train["idx_to_sub_traj"] == [0, 7]


@_requires_session_server_deps
class TestChatCompletions:
    """The chat entry: TITO, parsing, errors, concurrency, rollback."""

    @staticmethod
    def _chat(env, sid, body):
        return requests.post(
            f"{env.base_url}/sessions/{sid}/v1/chat/completions",
            json=body,
            timeout=30,
        )

    @staticmethod
    def _chat_in_background(env, sid, body):
        """Start a chat request the mock holds open, and return its thread.

        Returns once the mock has logged the forwarded generate, which means
        the session server holds the session: a second request now sees the
        session busy.
        """
        env.mock.latency_s = 1.0
        responses = []

        def _send():
            responses.append(TestChatCompletions._chat(env, sid, body))

        before = len(env.mock.request_log)
        thread = threading.Thread(target=_send)
        thread.start()
        deadline = time.monotonic() + 10
        while len(env.mock.request_log) == before:
            assert time.monotonic() < deadline, (
                "the chat request never reached the engine"
            )
            time.sleep(0.01)
        return thread, responses

    @staticmethod
    def _messages(question="What is RL?", tool_answer="RL is ..."):
        messages = [
            {"role": "system", "content": "Answer using the search tool."},
            {"role": "user", "content": question},
        ]
        return messages

    def test_two_turns_with_tool_message_continue(self, chat_env):
        env = chat_env
        env.mock.scripted_texts = [
            '<tool_call>\n{"name": "search", "arguments": {"query": "RL"}}\n</tool_call>',
            "Reinforcement learning is a learning paradigm.",
        ]
        request = next_request(env)
        group_id = request.group_ids[0]
        sid = create_session(env, group_id, 0)

        tools = CHAT_TOOLS
        messages = self._messages()
        first = self._chat(env, sid, {"messages": messages, "tools": tools})
        assert first.status_code == 200, first.text
        body = first.json()
        assistant = body["choices"][0]["message"]
        assert body["choices"][0]["finish_reason"] == "tool_calls"
        assert assistant["tool_calls"][0]["function"]["name"] == "search"
        assert body["usage"]["prompt_tokens"] > 0

        tool_messages = [
            *messages,
            assistant,
            {"role": "tool", "name": "search", "content": "RL is a paradigm."},
        ]
        second = self._chat(env, sid, {"messages": tool_messages, "tools": tools})
        assert second.status_code == 200, second.text
        second_message = second.json()["choices"][0]["message"]
        assert second_message["content"].startswith("Reinforcement learning")
        assert "tool_calls" not in second_message

        # Both turns ride the payload, the second continuing the first.
        assert close(env, sid).status_code == 200
        sid1 = create_session(env, group_id, 1)
        generate(env, sid1, [10, 11])
        assert close(env, sid1).status_code == 200
        assert reward(env, sid, 1.0).json()["group_complete"] is False
        assert reward(env, sid1, 0.5).json()["group_complete"] is True
        env.buffer.release_batch(version=0).wait()
        delivery = poll_channel(env.rollout)
        assert isinstance(delivery, GroupDelivery)
        channel = payload_channel_for(
            delivery.payload_ref.locator, env.payload_channels
        )
        payload = poll_channel(channel, key=delivery.payload_ref.key)
        result = assemble_group_payload(payload, return_logprobs=True)
        assert result.num_sequence == 3  # two chat turns + one plain turn
        # The turn classification is counted at close.
        metrics = env.server.get_metrics().wait()[0]
        assert metrics["session_server/prefix_continuous"] >= 1
        assert metrics["session_server/chat_tool_call_responses"] >= 1

    def test_unreadable_tool_call_counts_and_keeps_the_text(self, chat_env):
        """A tool-call block the parser cannot read is a parse failure, and
        the whole text answers as content.

        The parser only warns about the broken block and reports no call;
        the content it returns stops before that block, so keeping its text
        would drop what the model wrote.
        """
        env = chat_env
        broken = (
            '<tool_call>\n{"name": "search", "arguments": {"query": "RL"\n</tool_call>'
        )
        env.mock.scripted_texts = [broken]
        request = next_request(env)
        sid = create_session(env, request.group_ids[0], 0)

        response = self._chat(
            env, sid, {"messages": self._messages(), "tools": CHAT_TOOLS}
        )
        assert response.status_code == 200, response.text
        message = response.json()["choices"][0]["message"]
        assert message["content"] == broken
        assert "tool_calls" not in message
        metrics = env.server.get_metrics().wait()[0]
        assert metrics["session_server/chat_tool_call_parse_failed"] == 1

    def test_two_calls_of_one_tool_get_distinct_ids(self, chat_env):
        env = chat_env
        # Two calls of the same tool: the agent answers both by tool_call_id,
        # so the ids must differ even though the tool is the same.
        call = '<tool_call>\n{"name": "search", "arguments": {"query": "RL"}}\n</tool_call>'
        env.mock.scripted_texts = [call + call]
        request = next_request(env)
        sid = create_session(env, request.group_ids[0], 0)

        response = self._chat(
            env, sid, {"messages": self._messages(), "tools": CHAT_TOOLS}
        )
        assert response.status_code == 200, response.text
        calls = response.json()["choices"][0]["message"]["tool_calls"]
        assert len(calls) == 2
        assert len({call["id"] for call in calls}) == 2

    def test_retry_of_last_request_rolls_back_and_delivers_once(self, chat_env):
        env = chat_env
        env.mock.scripted_texts = ["First answer."]
        request = next_request(env)
        group_id = request.group_ids[0]
        sid = create_session(env, group_id, 0)
        messages = self._messages()

        first = self._chat(env, sid, {"messages": messages})
        assert first.status_code == 200, first.text
        # The same request again: the agent never used the first answer.
        retry = self._chat(env, sid, {"messages": messages})
        assert retry.status_code == 200, retry.text

        # One value per trained turn: the abandoned first turn is not one.
        assert (
            close(env, sid, extra_fields_train={"idx_to_sub_traj": [0]}).status_code
            == 200
        )
        sid1 = create_session(env, group_id, 1)
        generate(env, sid1, [10, 11])
        assert (
            close(env, sid1, extra_fields_train={"idx_to_sub_traj": [0]}).status_code
            == 200
        )
        assert reward(env, sid, 1.0).json()["group_complete"] is False
        assert reward(env, sid1, 0.5).json()["group_complete"] is True
        env.buffer.release_batch(version=0).wait()
        delivery = poll_channel(env.rollout)
        channel = payload_channel_for(
            delivery.payload_ref.locator, env.payload_channels
        )
        payload = poll_channel(channel, key=delivery.payload_ref.key)
        result = assemble_group_payload(payload, return_logprobs=True)
        # Three turns in the payload (first attempt, retry, plain) but the
        # rolled-back one trains nothing.
        assert result.num_sequence == 2
        # One declared value per trained turn, in trajectory order.
        assert result.extra_fields_train["idx_to_sub_traj"] == [0, 0]

    def test_stored_history_keeps_reasoning_the_request_dropped(self, chat_env_glm):
        """What later requests are matched against is the server's own copy
        of the assistant message: a client that drops reasoning_content when
        it replays that message does not erase it, so a later request that
        sends the original message back still continues the conversation
        instead of re-rendering it.
        """
        env = chat_env_glm
        env.mock.scripted_texts = [
            "first thoughts</think>First answer.",
            "second thoughts</think>Second answer.",
            "third thoughts</think>Third answer.",
        ]
        sid = create_session(env, 4321, 0)
        messages = self._messages()

        first = self._chat(env, sid, {"messages": messages})
        assert first.status_code == 200, first.text
        assistant = first.json()["choices"][0]["message"]
        assert assistant["reasoning_content"] == "first thoughts"

        # The client clears the reasoning when it replays the message.
        dropped = {k: v for k, v in assistant.items() if k != "reasoning_content"}
        tool = {"role": "tool", "name": "search", "content": "RL is a paradigm."}
        second = self._chat(env, sid, {"messages": [*messages, dropped, tool]})
        assert second.status_code == 200, second.text
        # Drained here: the close below then counts this session's turns
        # alone.
        env.server.get_metrics().wait()

        # A later request brings the reasoning back, as a client that kept
        # the original message would.
        third = self._chat(
            env,
            sid,
            {
                "messages": [
                    *messages,
                    assistant,
                    tool,
                    second.json()["choices"][0]["message"],
                    {"role": "user", "content": "And which algorithms?"},
                ]
            },
        )
        assert third.status_code == 200, third.text
        assert close(env, sid).status_code == 200
        metrics = env.server.get_metrics().wait()[0]
        assert metrics["session_server/prefix_rewritten"] == 0

    def test_replayed_messages_match_with_empty_content_and_tool_calls(self, chat_env):
        """A replayed assistant message matches whether the client sends an
        empty field or leaves it out: None, missing and "" all mean "no
        content", and a missing tool_calls list means no tool calls.
        """
        env = chat_env
        tool_call = (
            '<tool_call>\n{"name": "search", "arguments": {"query": "RL"}}\n'
            "</tool_call>"
        )
        messages = self._messages()
        tool = {"role": "tool", "name": "search", "content": "RL is a paradigm."}

        def replay(group_id, scripted, mutate):
            env.mock.scripted_texts = list(scripted)
            sid = create_session(env, group_id, 0)
            first = self._chat(env, sid, {"messages": messages, "tools": CHAT_TOOLS})
            assert first.status_code == 200, first.text
            replayed = mutate(first.json()["choices"][0]["message"])
            # Drained here: the close below then counts this session's turns
            # alone.
            env.server.get_metrics().wait()
            second = self._chat(
                env,
                sid,
                {"messages": [*messages, replayed, tool], "tools": CHAT_TOOLS},
            )
            assert second.status_code == 200, second.text
            assert close(env, sid).status_code == 200
            metrics = env.server.get_metrics().wait()[0]
            assert metrics["session_server/prefix_rewritten"] == 0
            assert metrics["session_server/prefix_continuous"] == 1

        # A tool-call answer carries no content: replayed as an explicit
        # null, then with the field left out. One scripted text per case:
        # the mock repeats its last text once a script runs out.
        replay(4322, [tool_call], lambda m: {**m, "content": None})
        replay(
            4323,
            [tool_call],
            lambda m: {k: v for k, v in m.items() if k != "content"},
        )
        # An answer with no tool calls: replayed with an empty list.
        replay(
            4324,
            ["Plain answer."],
            lambda m: {**m, "tool_calls": []},
        )

    def test_changing_the_tools_rerenders_the_conversation(self, chat_env):
        """The stored tokens were rendered under the tool list the session
        started with, so a request that changes that list cannot continue
        them: the conversation is rendered again from its start.
        """
        from rlinf.models.tokenization.hf import hf_tokenizer

        env = chat_env
        env.mock.scripted_texts = ["First answer.", "Second answer."]
        sid = create_session(env, 4325, 0)
        messages = self._messages()
        first = self._chat(env, sid, {"messages": messages, "tools": CHAT_TOOLS})
        assert first.status_code == 200, first.text
        reply = first.json()["choices"][0]["message"]
        follow_up = {"role": "user", "content": "And which algorithms?"}
        extended_tools = [
            *CHAT_TOOLS,
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look a term up.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

        second = self._chat(
            env,
            sid,
            {"messages": [*messages, reply, follow_up], "tools": extended_tools},
        )
        assert second.status_code == 200, second.text

        # What was forwarded is the whole conversation rendered under the
        # new tool list, not the stored tokens plus an increment.
        tokenizer = hf_tokenizer(_chat_model_dir("qwen"), trust_remote_code=False)
        expected = tokenizer.apply_chat_template(
            [*messages, reply, follow_up],
            tools=extended_tools,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        forward = [r for r in env.mock.request_log if r["path"] == "/generate"][-1]
        assert forward["body"]["input_ids"] == list(expected)

        assert close(env, sid).status_code == 200
        metrics = env.server.get_metrics().wait()[0]
        # The re-render starts a new segment instead of pairing with the
        # turn rendered under the old list.
        assert metrics["session_server/prefix_rewritten"] == 1

    def test_a_rolled_back_turn_keeps_the_tools_of_the_restored_tokens(self, chat_env):
        """A rollback restores the tool list the checkpoint's tokens were
        rendered with, so the retried request is rendered under the tools it
        sends, not under the ones those tokens saw.

        Without that, the retry appends its messages to tokens rendered under
        another tool list, and the engine is asked with tool definitions that
        do not match the prompt it continues.
        """
        from rlinf.models.tokenization.hf import hf_tokenizer

        env = chat_env
        env.mock.scripted_texts = ["First answer.", "Second answer."]
        request = next_request(env)
        sid = create_session(env, request.group_ids[0], 0)
        messages = self._messages()
        extended_tools = [
            *CHAT_TOOLS,
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look a term up.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]
        first = self._chat(env, sid, {"messages": messages, "tools": CHAT_TOOLS})
        assert first.status_code == 200, first.text
        reply = first.json()["choices"][0]["message"]
        body = {
            "messages": [
                *messages,
                reply,
                {"role": "user", "content": "And which algorithms?"},
            ],
            "tools": extended_tools,
        }

        second = self._chat(env, sid, body)
        assert second.status_code == 200, second.text
        forwarded = [r for r in env.mock.request_log if r["path"] == "/generate"][-1]
        tokenizer = hf_tokenizer(_chat_model_dir("qwen"), trust_remote_code=False)
        expected = tokenizer.apply_chat_template(
            body["messages"],
            tools=extended_tools,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        # The changed tool list governs this turn: the whole conversation is
        # rendered under it.
        assert forwarded["body"]["input_ids"] == list(expected)

        # The same request again, which the chat entry rolls back: the retry
        # must be rendered exactly as the first attempt was.
        retry = self._chat(env, sid, body)
        assert retry.status_code == 200, retry.text
        retried = [r for r in env.mock.request_log if r["path"] == "/generate"][-1]
        assert retried["body"]["input_ids"] == forwarded["body"]["input_ids"]

    def test_a_consumed_checkpoint_rolls_back_once(self, chat_env, monkeypatch):
        """A rollback consumes the checkpoint, so a request that repeats an
        earlier turn afterwards is a rewrite: no turn is dropped a second
        time."""
        env = chat_env
        env.mock.scripted_texts = [
            "First answer.",
            "Second answer.",
            "Third answer.",
        ]
        sid = create_session(env, 4326, 0)
        messages = self._messages()
        first = self._chat(env, sid, {"messages": messages})
        assert first.status_code == 200, first.text
        turn_one = [
            *messages,
            first.json()["choices"][0]["message"],
            {"role": "user", "content": "And which algorithms?"},
        ]
        second = self._chat(env, sid, {"messages": turn_one})
        assert second.status_code == 200, second.text

        # The retry of the second turn rolls that turn back, and then its
        # forward fails.
        abort = {"value": True}
        response_body = env.mock._generate_response

        def response_with_abort(body):
            response = response_body(body)
            if abort["value"]:
                response["meta_info"]["finish_reason"] = {"type": "abort"}
            return response

        monkeypatch.setattr(env.mock, "_generate_response", response_with_abort)
        retry = self._chat(env, sid, {"messages": turn_one})
        assert retry.status_code == 503, retry.text

        # The opening turn's request again: the checkpoint is gone, so this
        # turn is rendered as a rewrite, and the only dropped turn is still
        # the one the client abandoned.
        abort["value"] = False
        rewrite = self._chat(env, sid, {"messages": messages})
        assert rewrite.status_code == 200, rewrite.text
        # One declared value per trained turn: the two that trained.
        assert (
            close(env, sid, extra_fields_train={"idx_to_sub_traj": [0, 0]}).status_code
            == 200
        )

    def test_a_retry_after_a_failed_retry_continues(self, chat_env, monkeypatch):
        """A failed retry drops its turn; the next request repeats it and
        continues the conversation, so the first and third turns train and
        the abandoned second one does not."""
        env = chat_env
        env.mock.scripted_texts = ["First answer.", "Second answer.", "Third answer."]
        sid = create_session(env, 4327, 0)
        messages = self._messages()
        first = self._chat(env, sid, {"messages": messages})
        assert first.status_code == 200, first.text
        turn_one = [
            *messages,
            first.json()["choices"][0]["message"],
            {"role": "user", "content": "And which algorithms?"},
        ]
        assert self._chat(env, sid, {"messages": turn_one}).status_code == 200

        abort = {"value": True}
        response_body = env.mock._generate_response

        def response_with_abort(body):
            response = response_body(body)
            if abort["value"]:
                response["meta_info"]["finish_reason"] = {"type": "abort"}
            return response

        monkeypatch.setattr(env.mock, "_generate_response", response_with_abort)
        assert self._chat(env, sid, {"messages": turn_one}).status_code == 503

        # The same request again, served this time: the abandoned turn is
        # not retrained, the new one is.
        abort["value"] = False
        env.server.get_metrics().wait()
        again = self._chat(env, sid, {"messages": turn_one})
        assert again.status_code == 200, again.text
        assert (
            close(env, sid, extra_fields_train={"idx_to_sub_traj": [0, 0]}).status_code
            == 200
        )
        metrics = env.server.get_metrics().wait()[0]
        # The new turn continued the first one; the abandoned turn is not
        # part of the chain.
        assert metrics["session_server/prefix_continuous"] == 1
        assert metrics["session_server/prefix_rewritten"] == 0

    def test_rewritten_history_marks_prefix_rewritten(self, chat_env):
        env = chat_env
        env.mock.scripted_texts = [
            "First answer.",
            "Second answer.",
        ]
        request = next_request(env)
        group_id = request.group_ids[0]
        sid = create_session(env, group_id, 0)
        messages = self._messages()

        assert self._chat(env, sid, {"messages": messages}).status_code == 200
        rewritten = [
            {"role": "system", "content": "A different instruction."},
            {"role": "user", "content": "Another question?"},
        ]
        resp = self._chat(env, sid, {"messages": rewritten})
        assert resp.status_code == 200, resp.text

        assert close(env, sid).status_code == 200
        metrics = env.server.get_metrics().wait()[0]
        assert metrics["session_server/prefix_rewritten"] >= 1

    def test_answer_is_capped_to_the_room_the_prompt_leaves(self, chat_env):
        """A turn cannot grow past runner.seq_length: the entry lowers
        max_new_tokens to what the prompt leaves.
        """
        env = chat_env
        env.mock.scripted_texts = ["Answer."]
        request = next_request(env)
        sid = create_session(env, request.group_ids[0], 0)
        # The longest filler that still fits, sized with the tokenizer the
        # server renders with, so the prompt crowds the limit whatever the
        # tokenizer makes of the words.
        from rlinf.models.tokenization.hf import hf_tokenizer

        tokenizer = hf_tokenizer(_chat_model_dir("qwen"), trust_remote_code=False)

        def prompt_len(words: int) -> int:
            return len(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": "word " * words}],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                )
            )

        fits, too_long = 1, SEQ_LENGTH
        while fits < too_long:
            middle = (fits + too_long + 1) // 2
            if prompt_len(middle) < SEQ_LENGTH:
                fits = middle
            else:
                too_long = middle - 1
        filler = "word " * fits

        response = self._chat(
            env, sid, {"messages": [{"role": "user", "content": filler}]}
        )
        assert response.status_code == 200, response.text
        forward = [r for r in env.mock.request_log if r["path"] == "/generate"][-1]
        room = SEQ_LENGTH - len(forward["body"]["input_ids"])
        # The cap is what was asserted: the prompt leaves less than the
        # configured default, and the forwarded limit is exactly the room.
        assert 0 < room < DEFAULT_MAX_NEW_TOKENS
        assert forward["body"]["sampling_params"]["max_new_tokens"] == room

    def test_null_fields_count_as_unset(self, chat_env):
        """A client that serializes every optional parameter as null is
        served the configured sampling instead of a 400 or a 500.

        The group id is outside the buffer worker's sequence, like the
        rejected-request cases below: this scenario admits nothing.
        """
        env = chat_env
        env.mock.scripted_texts = ["Fine."]
        sid = create_session(env, 4311, 0)

        response = self._chat(
            env,
            sid,
            {
                "messages": self._messages(),
                "temperature": None,
                "top_p": None,
                "top_k": None,
                "tool_choice": None,
                "response_format": None,
                "stop": None,
                "max_completion_tokens": None,
                "max_tokens": 4,
            },
        )
        assert response.status_code == 200, response.text
        forward = [r for r in env.mock.request_log if r["path"] == "/generate"][-1]
        # The null max_completion_tokens does not shadow max_tokens, and
        # the null stop adds no stop string.
        assert forward["body"]["sampling_params"]["max_new_tokens"] == 4
        assert "stop" not in forward["body"]["sampling_params"]

    def test_output_ids_without_text_are_decoded(self, chat_env):
        """An engine started without a tokenizer answers ids only.

        The session server decodes them itself, so a tool call parses out of the
        response exactly as it does when the engine sends its own text.
        This scenario admits nothing either; its two sessions share one
        group so both halves compare under the same conditions.
        """
        env = chat_env
        from rlinf.models.tokenization.hf import hf_tokenizer

        text = (
            '<tool_call>\n{"name": "search", "arguments": {"query": "RL"}}\n'
            "</tool_call>"
        )

        env.mock.scripted_texts = [text]
        with_text = self._chat(
            env,
            create_session(env, 4312, 0),
            {"messages": self._messages(), "tools": CHAT_TOOLS},
        )
        assert with_text.status_code == 200, with_text.text

        tokenizer = hf_tokenizer(_chat_model_dir("qwen"), trust_remote_code=False)
        env.mock.scripted_texts = []
        env.mock.scripted_output_ids = tokenizer.encode(text, add_special_tokens=False)
        with_ids = self._chat(
            env,
            create_session(env, 4312, 1),
            {"messages": self._messages(), "tools": CHAT_TOOLS},
        )
        env.mock.scripted_output_ids = []
        assert with_ids.status_code == 200, with_ids.text

        def calls(response):
            message = response.json()["choices"][0]["message"]
            return [
                (call["function"]["name"], call["function"]["arguments"])
                for call in message["tool_calls"]
            ]

        assert with_ids.json()["choices"][0]["finish_reason"] == "tool_calls"
        assert calls(with_ids) == calls(with_text) == [("search", '{"query": "RL"}')]

    def test_prompt_that_does_not_fit_is_rejected(self, chat_env):
        """A prompt that alone exceeds the training length gets a 400 and
        nothing is forwarded or recorded."""
        env = chat_env
        request = next_request(env)
        sid = create_session(env, request.group_ids[0], 0)
        before = len(env.mock.request_log)

        response = self._chat(
            env,
            sid,
            {"messages": [{"role": "user", "content": "word " * (SEQ_LENGTH * 2)}]},
        )
        assert response.status_code == 400, response.text
        error = response.json()["error"]
        assert error["code"] == "context_length_exceeded"
        assert error["type"] == "invalid_request_error"
        # No turn was forwarded, so the group gained no turn.
        assert len(env.mock.request_log) == before

    def test_unclosed_reasoning_marker_keeps_the_whole_answer(self, chat_env):
        """A model without reasoning markers keeps its text whole.

        Qwen2.5 writes ``<think>`` as ordinary text when the prompt asks
        for it; splitting there would put the rest of the turn, tool calls
        included, into reasoning_content and leave the agent an empty
        answer.
        """
        env = chat_env
        tool_call = '<tool_call>\n{"name": "search", "arguments": {"query": "RL"}}\n</tool_call>'
        env.mock.scripted_texts = [f"<think> reasoning without a closer\n{tool_call}"]
        request = next_request(env)
        sid = create_session(env, request.group_ids[0], 0)

        response = self._chat(
            env, sid, {"messages": self._messages(), "tools": CHAT_TOOLS}
        )
        assert response.status_code == 200, response.text
        message = response.json()["choices"][0]["message"]
        assert message["tool_calls"][0]["function"]["name"] == "search"
        assert "reasoning_content" not in message
        assert message["content"].startswith("<think> reasoning without a closer")
        metrics = env.server.get_metrics().wait()[0]
        assert metrics["session_server/chat_reasoning_responses"] == 0

    def test_reasoning_parsed_from_the_engine_text(self, chat_env_glm):
        """GLM's reasoning is split out; a model without reasoning markers
        keeps its text whole (see the unclosed-marker test)."""
        env = chat_env_glm
        # GLM's generation prompt ends with the reasoning opener, so the
        # engine text starts inside the block: the parser must be built
        # with force_reasoning, as the entry does.
        env.mock.scripted_texts = ["thinking out loud</think>The answer."]
        rollout_request = next_request(env)
        group_id = rollout_request.group_ids[0]
        sid = create_session(env, group_id, 0)
        response = self._chat(env, sid, {"messages": self._messages()})
        assert response.status_code == 200, response.text
        message = response.json()["choices"][0]["message"]
        assert message["content"] == "The answer."
        assert message["reasoning_content"] == "thinking out loud"
        metrics = env.server.get_metrics().wait()[0]
        assert metrics["session_server/chat_reasoning_responses"] >= 1

    def test_stream_answers_one_chunk_and_done(self, chat_env):
        env = chat_env
        env.mock.scripted_texts = ["Streamed."]
        request = next_request(env)
        group_id = request.group_ids[0]
        sid = create_session(env, group_id, 0)
        response = self._chat(env, sid, {"messages": self._messages(), "stream": True})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        text = response.text
        assert text.endswith("data: [DONE]\n\n")
        payload = json.loads(text.split("data: ", 1)[1].split("\n", 1)[0])
        assert payload["object"] == "chat.completion.chunk"
        assert payload["choices"][0]["delta"]["content"].startswith("Streamed")

    @pytest.mark.parametrize(
        "group_id,body_patch",
        [
            (4301, {"n": 2}),
            (4302, {"temperature": 0.5}),
            (4303, {"tool_choice": "required"}),
            (4304, {"response_format": {"type": "json_object"}}),
            (4305, {"chat_template_kwargs": {"clear_thinking": True}}),
        ],
    )
    def test_invalid_requests_answer_400(self, chat_env, group_id, body_patch):
        env = chat_env
        # Group ids outside the buffer worker's sequence: this scenario
        # admits nothing, so it neither finalizes nor shifts the ids the
        # delivery scenarios pin.
        sid = create_session(env, group_id, 0)
        body = {"messages": self._messages(), **body_patch}
        response = self._chat(env, sid, body)
        assert response.status_code == 400, response.text
        assert response.json()["error"]["type"] == "invalid_request_error"

    def test_concurrent_request_on_one_session_conflicts(self, chat_env):
        env = chat_env
        env.mock.scripted_texts = ["Slow answer."]
        # Not admitted by the buffer: the scenario leaves no group pending.
        sid = create_session(env, 4310, 0)
        body = {"messages": self._messages()}

        thread, responses = self._chat_in_background(env, sid, body)
        second = self._chat(env, sid, body)
        env.mock.latency_s = 0.0
        thread.join(timeout=30)

        assert responses[0].status_code == 200
        assert second.status_code == 409, second.text


class ChatCompletionsTestLoopWorker(MultiAgentLoopWorker):
    """The minimal agent loop the chat completions endpoint needs.

    It overrides the hook and nothing else: the group runner opens each
    session, calls :meth:`run_session_trajectory`, and closes the session
    with what it returns. Two chat turns: the first gets a tool call from
    the engine, the second its answer.
    """

    _SEARCH_TOOL = {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search Wikipedia for information about a query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
    _MAX_TURNS = 2

    async def run_session_trajectory(self, binding, input_ids, answer):
        """One trajectory: two chat turns, closed with its extra fields."""
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            base_url=self.session_proxy.session_base_url(
                binding.group_id, binding.session_id
            ),
            api_key="EMPTY",
            max_retries=0,  # a retried request is sampled again
            timeout=30.0,
        )
        messages = [
            {"role": "system", "content": "Answer with the search tool."},
            {"role": "user", "content": "Question: what is RL?"},
        ]
        num_responses = 0
        final_text = ""
        try:
            for _ in range(self._MAX_TURNS):
                response = await client.chat.completions.create(
                    model="policy", messages=messages, tools=[self._SEARCH_TOOL]
                )
                num_responses += 1
                message = response.choices[0].message
                messages.append(message.model_dump(exclude_none=True))
                final_text = message.content or final_text
                if not message.tool_calls:
                    break
                for call in message.tool_calls:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": "Reinforcement learning is a paradigm.",
                        }
                    )
        finally:
            await client.close()
        # Different rewards per trajectory: the buffer's equal-reward
        # rejection would otherwise drop the group before delivery.
        reward = 0.5 + 0.25 * binding.traj_index
        close_fields = {
            # One value per response received: one agent per trajectory.
            "extra_fields_train": {"idx_to_sub_traj": [0] * num_responses}
        }
        return None, close_fields, reward


@_requires_session_server_deps
class TestChatCompletionsAgentLoop:
    """The hook drives the chat endpoint; the runner does the rest."""

    def test_two_turns_are_delivered_with_extra_fields(self, chat_env):
        env = chat_env
        # Every conversation opens with a tool call and closes with the
        # answer, whichever order the trajectories interleave in.
        env.mock.scripted_by_turn = (
            '<tool_call>\n{"name": "search", "arguments": {"query": "RL"}}\n</tool_call>',
            "<answer>Reinforcement learning</answer>",
        )
        request = next_request(env)
        group_id = request.group_ids[0]

        worker = ChatCompletionsTestLoopWorker.__new__(ChatCompletionsTestLoopWorker)
        worker.print_outputs = False
        worker.return_logprobs = False
        worker.extra_keys_turn = None
        worker.extra_keys_traj = None
        worker.cfg = validate_session_server_cfg(
            OmegaConf.create(
                {
                    "agentloop": {"max_turns": 2},
                    "session_server": {"enable": False},
                    "data": {"max_prompt_length": 512},
                    "runner": {"seq_length": 1024},
                    "rollout": {"return_logprobs": True},
                }
            )
        )
        worker._rank = 0
        worker._cluster_node_rank = 0
        worker._session_binding = contextvars.ContextVar(
            "rlinf_agent_session_binding", default=None
        )
        worker.init_worker(
            None,
            None,
            {},
            {},
            None,
            session_proxy=_make_http_proxy(
                [env.base_url],
                request_timeout_s=30.0,
                keepalive_timeout_s=4.0,
            ),
        )

        asyncio.run(
            worker.run_agentloop_rollout_group(
                request.input_ids[0],
                request.answers[0],
                GROUP_SIZE,
                env.rollout,
                group_id,
                TASK_NAME,
            )
        )

        env.buffer.release_batch(version=0).wait()
        delivery = poll_channel(env.rollout)
        assert isinstance(delivery, GroupDelivery)
        channel = payload_channel_for(
            delivery.payload_ref.locator, env.payload_channels
        )
        payload = poll_channel(channel, key=delivery.payload_ref.key)
        result = assemble_group_payload(payload, return_logprobs=True)
        # Two trajectories, two chat turns each, and the second turn of each
        # continues the first.
        assert result.num_sequence == 4
        assert sorted(set(result.idx_to_traj)) == [0, 1]
        # The extra field covers the trained turns, one per response.
        assert result.extra_fields_train["idx_to_sub_traj"] == [0] * 4
        metrics = env.server.get_metrics().wait()[0]
        assert metrics["session_server/prefix_continuous"] >= 2


def _minimal_server_cfg(agentic_tokenizer: str):
    """A session server config, with the given agentic tokenizer family."""
    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning", "seq_length": SEQ_LENGTH},
            "algorithm": {
                "group_size": GROUP_SIZE,
                "sampling_params": {"do_sample": False, "max_new_tokens": 8},
            },
            "rollout": {
                "return_logprobs": True,
                "router": {"max_idle_secs": 600.0},
                "model": {"model_path": _chat_model_dir()},
            },
            "session_server": {
                "enable": False,
                "host": "127.0.0.1",
                "port": find_available_port(),
                "payload_put_timeout_s": 300.0,
                "max_pending_payload_bytes": 512 * 1024 * 1024,
                "generate_timeout_s": 600.0,
                "per_task": {},
                "verify_assembly": False,
                "chat_template_kwargs": {},
            },
            "agentloop": {"agentic_tokenizer": agentic_tokenizer},
        }
    )
    cfg = validate_session_server_cfg(cfg)
    cfg.session_server.enable = True
    return cfg


@_requires_session_server_deps
class TestStartupFailure:
    """A server whose chat entry cannot be built fails fast in init_worker()."""

    def test_a_bad_chat_entry_fails_init_worker(self):
        """An unknown agentic tokenizer family fails immediately in init_worker(),
        before serve() binds a port or the runner hands out a SessionProxy."""
        if not _chat_model_dir("qwen"):
            pytest.skip("set RLINF_TEST_QWEN25_MODEL_DIR to run the chat tests")
        server = SessionServerWorker.__new__(SessionServerWorker)
        server._cfg = _minimal_server_cfg("no_such_family")
        server._server_index = 0
        server.task_type = "agentic"
        server._generate_timeout_s = 600.0
        server._payload_put_timeout_s = 300.0
        server._metrics = {
            "session_server/forward_count": 0,
            "session_server/forward_time_total_s": 0.0,
        }
        server._agentic_entry = None
        server._fatal_error = None

        with pytest.raises(ValueError, match="no_such_family"):
            asyncio.run(server.init_worker())

    def test_fatal_serving_error_surfaces_in_wait_until_stopped(self):
        """A fatal serving error recorded while serving wakes wait_until_stopped()
        and re-raises for both HTTP and channel transports."""
        for transport in ("http", "channel"):
            server = SessionServerWorker.__new__(SessionServerWorker)
            server._server_index = 0
            server.task_type = "agentic" if transport == "http" else "embodied"
            server._stopping = False
            server._serve_error = None
            server._fatal_error = None
            server._http_server = None
            server._http_server_task = None
            server._channel_server_task = None
            server.log_error = lambda msg: None

            async def scenario(mode=transport, srv=server):
                exited = asyncio.Event()
                if mode == "http":

                    async def _fake_http_loop():
                        try:
                            await asyncio.Event().wait()
                        finally:
                            exited.set()

                    srv._http_server_task = asyncio.create_task(_fake_http_loop())
                else:

                    async def _fake_channel_loop():
                        try:
                            await asyncio.Event().wait()
                        finally:
                            exited.set()

                    srv._channel_server_task = asyncio.create_task(_fake_channel_loop())

                watcher = asyncio.create_task(srv.wait_until_stopped())
                await asyncio.sleep(0.02)
                assert not watcher.done()
                srv._fail_serving("payload put", RuntimeError("channel dead"))
                await asyncio.wait_for(exited.wait(), timeout=5.0)
                with pytest.raises(RuntimeError, match="payload put failed"):
                    await asyncio.wait_for(watcher, timeout=5.0)

            asyncio.run(scenario())

    def test_http_startup_failure_clears_http_server_task(self):
        """If HTTP startup fails in _start_http_server(), state is cleaned up
        so stop() does not re-raise and serve() is not wedged."""
        closed = False

        class _BoomHttpServer:
            port = 0

            async def start(self):
                raise OSError("address already in use")

            async def close(self):
                nonlocal closed
                closed = True

        server = SessionServerWorker.__new__(SessionServerWorker)
        server._server_index = 0
        server.task_type = "agentic"
        server._host = "127.0.0.1"
        server._port = 1
        server._http_server = _BoomHttpServer()
        server._http_server_task = None
        server._channel_server_task = None
        server._stopping = False
        server._serve_ended = False
        server._serve_error = None
        server._fatal_error = None

        async def scenario():
            with pytest.raises(RuntimeError, match="failed to start"):
                await server._start_http_server()
            assert server._http_server is None
            assert server._http_server_task is None
            assert isinstance(server._serve_error, RuntimeError)
            assert closed is True

        asyncio.run(scenario())


@_requires_session_server_deps
class TestOneRequestAtATime:
    """A session serves one request at a time, on either endpoint."""

    @staticmethod
    def _generate_in_background(env, sid, input_ids):
        """Start a generate that the mock holds open, and return its thread.

        Returns once the mock has logged the request, which means the
        session server holds the session and is forwarding: a second
        request now sees the session busy.
        """
        env.mock.latency_s = 1.0
        responses = []

        def _send():
            responses.append(generate(env, sid, input_ids))

        before = len(env.mock.request_log)
        thread = threading.Thread(target=_send)
        thread.start()
        deadline = time.monotonic() + 10
        while len(env.mock.request_log) == before:
            assert time.monotonic() < deadline, "the generate never reached the engine"
            time.sleep(0.01)
        return thread, responses

    @staticmethod
    def _finish(env, thread):
        env.mock.latency_s = 0.0
        thread.join(timeout=30)

    def test_a_second_generate_conflicts(self, env):
        """A second request on a busy session gets a 409 instead of queueing
        behind the first, which the engine would interleave."""
        request = next_request(env)
        sid = create_session(env, request.group_ids[0], 0)
        thread, responses = self._generate_in_background(env, sid, [1, 2])
        try:
            second = generate(env, sid, [3, 4])
            assert second.status_code == 409
        finally:
            self._finish(env, thread)
        assert responses[0].status_code == 200

    def test_a_close_while_a_generate_runs_conflicts(self, env):
        """A close mid-generation would classify a turn that is still being
        written, so it gets a 409; afterwards it closes and the group
        finishes normally."""
        request = next_request(env)
        group_id = request.group_ids[0]
        sid0 = create_session(env, group_id, 0)
        sid1 = create_session(env, group_id, 1)
        thread, responses = self._generate_in_background(env, sid0, [1, 2])
        try:
            during = close(env, sid0)
            assert during.status_code == 409
        finally:
            self._finish(env, thread)
        assert responses[0].status_code == 200

        assert close(env, sid0).status_code == 200
        assert generate(env, sid1, [3, 4]).status_code == 200
        assert close(env, sid1).status_code == 200
        assert reward(env, sid0, 1.0).json()["group_complete"] is False
        assert reward(env, sid1, 0.5).json()["group_complete"] is True
        env.buffer.release_batch(version=0).wait()
        delivery = poll_channel(env.rollout)
        assert isinstance(delivery, GroupDelivery)
        assert delivery.group_id == group_id

    def test_a_generate_after_close_adds_no_turn(self, env):
        """A closed trajectory takes no more turns: the request gets a 410 and
        the training data keeps only the turns the close classified."""
        request = next_request(env)
        group_id = request.group_ids[0]
        sid0 = create_session(env, group_id, 0)
        sid1 = create_session(env, group_id, 1)
        assert generate(env, sid0, [1, 2]).status_code == 200
        assert close(env, sid0).status_code == 200

        late = generate(env, sid0, [3, 4])
        assert late.status_code == 410

        assert generate(env, sid1, [5, 6]).status_code == 200
        assert close(env, sid1).status_code == 200
        assert reward(env, sid0, 1.0).json()["group_complete"] is False
        assert reward(env, sid1, 0.5).json()["group_complete"] is True
        env.buffer.release_batch(version=0).wait()
        delivery = poll_channel(env.rollout)
        assert isinstance(delivery, GroupDelivery)
        channel = payload_channel_for(
            delivery.payload_ref.locator, env.payload_channels
        )
        payload = poll_channel(channel, key=delivery.payload_ref.key)
        result = assemble_group_payload(payload, return_logprobs=True)
        # One turn per trajectory: the rejected request added none.
        assert result.num_sequence == 2

    def test_a_chat_retry_on_a_closed_trajectory_changes_nothing(self, chat_env):
        """A closed trajectory's training data is frozen for the chat entry
        too: a retry that the chat entry would roll back is refused before it
        touches the session, so the group still assembles.

        The retry repeats the request the server answered last, which the
        chat entry reads as a rollback; the trajectory is closed, so its
        turns are already classified and its declared fields already
        validated.
        """
        env = chat_env
        chat = TestChatCompletions._chat
        messages = TestChatCompletions._messages()
        env.mock.scripted_texts = ["First answer.", "Second answer."]
        request = next_request(env)
        group_id = request.group_ids[0]
        sid0 = create_session(env, group_id, 0)
        body = {"messages": messages}

        assert chat(env, sid0, body).status_code == 200
        assert (
            close(env, sid0, extra_fields_train={"idx_to_sub_traj": [0]}).status_code
            == 200
        )

        # The same request again: the chat entry would roll the closed
        # trajectory's last turn back.
        retry = chat(env, sid0, body)
        assert retry.status_code == 410

        # The group finishes, and the actor assembles both trajectories'
        # turns; the refused retry neither added nor dropped one.
        sid1 = create_session(env, group_id, 1)
        assert chat(env, sid1, body).status_code == 200
        assert (
            close(env, sid1, extra_fields_train={"idx_to_sub_traj": [0]}).status_code
            == 200
        )
        assert reward(env, sid0, 1.0).json()["group_complete"] is False
        assert reward(env, sid1, 0.5).json()["group_complete"] is True
        env.buffer.release_batch(version=0).wait()
        delivery = poll_channel(env.rollout)
        assert isinstance(delivery, GroupDelivery)
        channel = payload_channel_for(
            delivery.payload_ref.locator, env.payload_channels
        )
        payload = poll_channel(channel, key=delivery.payload_ref.key)
        result = assemble_group_payload(payload, return_logprobs=True)
        assert result.num_sequence == 2
        assert result.extra_fields_train["idx_to_sub_traj"] == [0, 0]


@_requires_session_server_deps
class TestNoTrainedTurn:
    """A trajectory without a trained turn cannot be closed."""

    def test_a_close_without_a_turn_is_rejected(self, env):
        """Closing a trajectory the agent never sampled would deliver a group
        with nothing to train on, so it gets a 400."""
        request = next_request(env)
        sid = create_session(env, request.group_ids[0], 0)
        resp = close(env, sid)
        assert resp.status_code == 400
        assert "has no trained turn" in resp.json()["error"]

    def test_a_first_turn_that_cannot_be_sampled_aborts_the_group(
        self, request, cluster
    ):
        """An agent that gives up on its first turn aborts the group, so the
        buffer records a discard and no half-built trajectory is delivered."""
        env = request.getfixturevalue("env")
        rollout_request = next_request(env)
        group_id = rollout_request.group_ids[0]
        prompt_ids = rollout_request.input_ids[0]

        worker = _make_worker(_DiscardingLoopWorker, False, env.base_url)

        asyncio.run(
            worker.run_agentloop_rollout_group(
                prompt_ids,
                rollout_request.answers[0],
                GROUP_SIZE,
                env.rollout,
                group_id,
                TASK_NAME,
            )
        )

        wait_for_drops(env, "context_length_exceeded")
        # Nothing of the group reaches the actor.
        assert poll_channel(env.rollout, timeout_s=2) is None


class _DiscardingLoopWorker(TwoTurnLogprobLoopWorker):
    """A loop whose first turn cannot be sampled: it gives the group up."""

    async def run_session_trajectory(self, binding, input_ids, answer):
        raise GroupDiscarded("context_length_exceeded")


@_requires_session_server_deps
class TestPayloadShards:
    """The payload shards are handed to groups in creation order."""

    def test_groups_take_the_shards_in_turn(self, env):
        """Four groups in a row use both shards twice, whatever the number of
        session servers on the node: a session server only receives the
        groups whose id picks it, so an id-based shard choice leaves shards
        unused."""
        group_ids = []
        for _ in range(4):
            request = next_request(env)
            group_id, _turns, _sids = run_group(env, request, rewards=(1.0, 0.5))
            group_ids.append(group_id)
            env.buffer.release_batch(version=0).wait()

        shards = []
        for group_id in group_ids:
            delivery = poll_channel(env.rollout)
            assert isinstance(delivery, GroupDelivery)
            assert delivery.group_id == group_id
            channel = payload_channel_for(
                delivery.payload_ref.locator, env.payload_channels
            )
            shards.append(env.payload_channels.index(channel))

        # Both shards are used, two groups each.
        assert len(set(shards)) == len(env.payload_channels)
        for shard in set(shards):
            assert shards.count(shard) == 2


class _FailingPayloadCollector(PayloadCollector):
    """A PayloadCollector that raises on either part or finalize writes.

    Runs inside the real ChannelWorker after ``self.recv`` completes, so the
    collective stream stays healthy and the error reaches PayloadWriter as an
    isolated write failure rather than a dead channel peer.
    """

    def __init__(self, *, fail_on_last: bool) -> None:
        super().__init__()
        self._fail_on_last = fail_on_last

    def collect(self, item, key):
        if isinstance(item, PayloadPart) and item.last is self._fail_on_last:
            raise RuntimeError("simulated payload write failure")
        yield from PayloadCollector.collect(self, item, key)


@_requires_session_server_deps
class TestFinalizePutFailure:
    """The finalize part's put fails after every earlier part has settled."""

    def test_finalize_put_failure_discards_not_delivers(self, cluster):
        fail_env = _build_env(
            cluster,
            verify_assembly=False,
            suffix="FinalizeFail",
            payload_collector=_FailingPayloadCollector(fail_on_last=True),
        )
        try:
            request = next_request(fail_env)
            group_id = request.group_ids[0]
            sid0 = create_session(fail_env, group_id, 0)
            sid1 = create_session(fail_env, group_id, 1)
            assert generate(fail_env, sid0, [1, 2]).status_code == 200
            assert generate(fail_env, sid1, [3, 4]).status_code == 200

            # Wait until the background settlements are done; the collector
            # accepts non-last parts and raises only on the finalize part.
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                metrics = fail_env.server.get_metrics().wait()[0]
                if metrics["session_server/pending_payload_bytes"] == 0:
                    break
                time.sleep(0.1)
            else:
                pytest.fail("payload settlements did not drain")

            assert close(fail_env, sid0).status_code == 200
            assert close(fail_env, sid1).status_code == 200
            assert reward(fail_env, sid0, 1.0).json()["group_complete"] is False
            assert reward(fail_env, sid1, 0.5).json()["group_complete"] is False

            # The group is discarded, not delivered: the GroupDelivery would
            # promise a payload the collector can never emit.
            metrics = wait_for_drops(fail_env, "payload_write_failed")
            assert metrics["dropped_groups"] == 1
            assert poll_channel(fail_env.rollout, timeout_s=2) is None

            server_metrics = fail_env.server.get_metrics().wait()[0]
            # get_metrics drains per window: the failure above landed after
            # the last read (the pending-drain poll), so this window's count
            # is the one failure of this scenario alone.
            assert server_metrics["session_server/payload_write_failed"] == 1
        finally:
            _stop_env(fail_env)


@_requires_session_server_deps
class TestPutFailure:
    """A background part put fails while the channel worker stays alive."""

    def test_failed_background_put_voids_group(self, cluster):
        fail_env = _build_env(
            cluster,
            verify_assembly=False,
            suffix="PutFail",
            payload_collector=_FailingPayloadCollector(fail_on_last=False),
        )
        try:
            request = next_request(fail_env)
            group_id = request.group_ids[0]
            sid = create_session(fail_env, group_id, 0)
            assert generate(fail_env, sid, [1, 2]).status_code == 200

            # The failed put voids the group server-side; the buffer consumes
            # the discard record and the server keeps running.
            metrics = wait_for_drops(fail_env, "payload_write_failed")
            assert metrics["dropped_groups"] == 1

            server_metrics = fail_env.server.get_metrics().wait()[0]
            assert server_metrics["session_server/payload_write_failed"] == 1
        finally:
            _stop_env(fail_env)


class TestVoidCleanup:
    """A voided group keeps its record, not the state it had buffered.

    No env stack: the state is the point, and the voiding path is driven
    directly on the worker.
    """

    def test_voiding_clears_the_buffered_state(self):
        """Voiding drops each session's turns, prefix, chat conversation and
        declared verdict state, and the group's verification reference, so a
        discarded group holds no token buffers until its record expires."""
        entry = AgenticEntry.__new__(AgenticEntry)
        recorded = []

        async def record_discard(group_id, reason):
            recorded.append((group_id, reason))

        class _Writer:
            async def put(self, *args, **kwargs):
                return True

            async def abort_group(self, group_id):
                del group_id
                return None

        from rlinf.workers.rollout.session_server.media_store import SessionMediaStore

        entry._groups = {}
        entry._metrics = {}
        entry._media_store = SessionMediaStore()
        entry._retained_history_bytes = 0
        entry._report_discard = record_discard
        entry._payload_writer = _Writer()

        group = _GroupState(group_id=4501, task_name=TASK_NAME, group_size=1)
        session = _SessionState(session_id="sid", group_id=4501, traj_index=0)
        session.turns = [new_turn_record([1, 2, 3], None, None, None)]
        session.last_input = [1, 2]
        session.last_output = [3]
        session.extra_fields_train = {"idx_to_sub_traj": [0]}
        session.not_training_turns = {1}
        session.chat = ChatConversation(
            messages=[{"role": "user", "content": "u0"}],
            tools=None,
            checkpoint=None,
        )
        group.sessions[0] = session
        group.verify_result = {"kept_lens": [3]}
        entry._groups[group.group_id] = group

        asyncio.run(entry._void_group(group.group_id, "context_length_exceeded"))

        assert recorded == [(group.group_id, "context_length_exceeded")]
        assert group.discard_reason == "context_length_exceeded"
        assert session.turns == []
        assert session.last_input is None
        assert session.last_output is None
        assert session.chat is None
        assert session.extra_fields_train == {}
        assert session.not_training_turns == set()
        assert group.verify_result is None


class _FakePutWork:
    """A payload put that settles the way the test asks it to."""

    def __init__(self, error=None, delay_s=0.0):
        self._error = error
        self._delay_s = delay_s

    async def async_wait(self):
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        if self._error is not None:
            raise self._error


class _FakePayloadChannel:
    """A payload channel whose puts settle as the test asks."""

    def __init__(self, work):
        self._work = work

    def put(self, item, **kwargs):
        return self._work


class TestPayloadWriterFailures:
    """How the writer tells the two kinds of put failure apart."""

    @staticmethod
    def _writer(work, **kwargs):
        written, peers = [], []
        writer = PayloadWriter(
            [_FakePayloadChannel(work)],
            max_pending_bytes=1024 * 1024,
            put_timeout_s=kwargs.get("put_timeout_s", 5.0),
            on_write_failure=lambda group_id: _append_async(written, group_id),
            on_peer_failure=peers.append,
        )
        return writer, written, peers

    def test_a_failed_channel_peer_stops_the_caller(self):
        """A put refused because the channel's collective direction failed is
        not one group's failure: the writer reports it to the caller, which
        stops serving, instead of voiding group after group."""
        error = PeerCommunicationError("an earlier send in collective group c failed")
        writer, written, peers = self._writer(_FakePutWork(error=error))

        success = asyncio.run(
            writer.put(0, group_id=7, item="part", await_completion=True)
        )

        assert success is False
        assert peers == [error]
        assert written == []

    def test_a_dead_channel_worker_stops_the_caller(self):
        """A dead payload channel worker cannot accept any later write either,
        so the writer reports it through on_peer_failure instead of voiding
        group after group."""
        error = ActorDiedError()
        writer, written, peers = self._writer(_FakePutWork(error=error))

        success = asyncio.run(
            writer.put(0, group_id=10, item="part", await_completion=True)
        )

        assert success is False
        assert peers == [error]
        assert written == []

    def test_a_timed_out_put_voids_its_group(self):
        """A put that timed out is one group's failure: the group is voided
        and serving continues."""
        writer, written, peers = self._writer(
            _FakePutWork(delay_s=0.2), put_timeout_s=0.05
        )

        success = asyncio.run(
            writer.put(0, group_id=8, item="part", await_completion=True)
        )

        assert success is False
        assert written == [8]
        assert peers == []

    def test_another_failure_voids_its_group(self):
        """Any other put failure voids the group, as it did before."""
        writer, written, peers = self._writer(
            _FakePutWork(error=ValueError("channel down"))
        )

        success = asyncio.run(
            writer.put(0, group_id=9, item="part", await_completion=True)
        )

        assert success is False
        assert written == [9]
        assert peers == []


async def _append_async(target, value):
    """Record a group id the way the writer's callback does."""
    target.append(value)


class _ImmediateWork:
    def __init__(self, coro):
        self._coro = coro
        self._done = False

    def done(self) -> bool:
        return self._done

    async def async_wait(self):
        try:
            return await self._coro
        finally:
            self._done = True


class _MemoryChannel:
    """In-memory keyed asyncio channel matching RLinf Channel.put/get semantics."""

    def __init__(
        self,
        *,
        name: str = "MemoryChannel",
        fail_put: Optional[BaseException] = None,
    ):
        self._queues: dict[Any, asyncio.Queue] = defaultdict(asyncio.Queue)
        self._fail_put = fail_put
        self.is_local: bool = False
        self.name: str = name
        self.items: list[tuple[Any, Any]] = []
        self.removed_keys: list[Any] = []
        self.put_gate: Optional[asyncio.Event] = None

    def put(
        self,
        item: Any,
        *,
        key: Any = "default_queue",
        weight: int = 0,
        async_op: bool = True,
    ):
        del weight
        assert async_op is True

        async def _do_put():
            if self.put_gate is not None:
                await self.put_gate.wait()
            if self._fail_put is not None:
                raise self._fail_put
            self.items.append((key, item))
            await self._queues[key].put(item)

        return _ImmediateWork(_do_put())

    def get(self, *, key: Any = "default_queue", async_op: bool = True):
        assert async_op is True
        return _ImmediateWork(self._queues[key].get())

    def remove_key(self, key: Any = "default_queue", async_op: bool = False):
        queue = self._queues.pop(key, None)
        self.removed_keys.append(key)
        dropped = queue.qsize() if queue is not None else 0
        if async_op:

            async def _async_wait():
                return dropped

            return SimpleNamespace(
                wait=lambda: dropped,
                async_wait=_async_wait,
                done=lambda: True,
            )
        return dropped


class _FakeHTTPClient:
    def __init__(self, server_id: int, delay_s: float = 0.0, fail: bool = False):
        self.server_id = server_id
        self.delay_s = delay_s
        self.fail = fail
        self.calls: list[tuple[str, dict[str, Any], bool, bool]] = []
        self.closed = False

    async def async_post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        msgpack: bool = False,
        response_msgpack: bool = False,
        **kwargs,
    ):
        del kwargs
        self.calls.append((path, payload, msgpack, response_msgpack))
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError(f"backend-{self.server_id} failed")
        ids = payload["ids"]
        return {
            "actions": [[float(i), float(self.server_id)] for i in ids],
            "values": [[float(i) * 0.5] for i in ids],
        }

    async def aclose(self) -> None:
        self.closed = True


class _DemoAdapter(SGLangEmbodiedAdapter):
    supports_training = True
    eval_endpoint = EndpointSpec(
        "/v1/eval", request_msgpack=True, response_msgpack=False
    )
    train_endpoint = EndpointSpec(
        "/v1/train", request_msgpack=False, response_msgpack=True
    )

    def __init__(self) -> None:
        self.seen_contexts: list[RequestContext] = []
        self.seen_obs_keys: list[set[str]] = []

    def encode_request(self, env_obs, mode="eval", context=None):
        self.seen_obs_keys.append(set(env_obs.keys()))
        if context is not None:
            self.seen_contexts.append(context)
        return {"ids": env_obs["ids"].tolist(), "mode": mode}, {"ids": env_obs["ids"]}

    def decode_response(self, response, state, mode="eval"):
        actions = torch.tensor(response["actions"], dtype=torch.float32)
        if mode == "train":
            return actions, {
                "prev_logprobs": torch.zeros(len(state["ids"]), 1),
                "prev_values": torch.tensor(response["values"], dtype=torch.float32),
                "forward_inputs": {"ids": state["ids"]},
            }
        return actions, {}


def test_session_server_imports_cleanly_without_fastapi_uvicorn_or_sglang():
    code = """
import sys
for pkg in ("fastapi", "uvicorn", "sglang", "sglang_router"):
    sys.modules[pkg] = None

from rlinf.workers.rollout.session_server import (
    AgenticEntry,
    ChannelSessionProxy,
    EmbodiedEntry,
    HttpSessionProxy,
    SessionDiscardedError,
    SessionEndpointSpec,
    SessionProxy,
    SessionServerGroup,
    SessionServerWorker,
)
from rlinf.workers.rollout.session_server.http_server import build_http_server
from rlinf.workers.rollout.session_server.payload import (
    PayloadWriter,
    estimate_payload_bytes,
)

assert SessionServerWorker.create_group.__name__ == "create_group"
assert AgenticEntry.__name__ == "AgenticEntry"
assert SessionDiscardedError("x").reason == "x"
assert build_http_server.__name__ == "build_http_server"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_session_proxy_routing_and_pickle_roundtrip():
    req_ch = _MemoryChannel()
    resp_ch = _MemoryChannel()
    specs = [
        SessionEndpointSpec(
            rank=0,
            node_rank=0,
            transport="channel",
            req_channel=req_ch,
            resp_channel=resp_ch,
        ),
        SessionEndpointSpec(
            rank=1,
            node_rank=0,
            transport="channel",
            req_channel=req_ch,
            resp_channel=resp_ch,
        ),
        SessionEndpointSpec(
            rank=2,
            node_rank=1,
            transport="channel",
            req_channel=req_ch,
            resp_channel=resp_ch,
        ),
    ]
    proxy = build_session_proxy(specs)
    assert isinstance(proxy, ChannelSessionProxy)

    # Explicit routing_key uses modulo affinity across all ranks.
    assert proxy.select_endpoint(routing_key=5).rank == 2
    assert proxy.select_endpoint(routing_key=3).rank == 0

    # Without routing_key, prefers same node_rank and balances by caller_rank.
    proxy.bind_caller(rank=1, node_rank=0)
    assert proxy.select_endpoint().rank == 1
    proxy.bind_caller(rank=2, node_rank=0)
    assert proxy.select_endpoint().rank == 0
    proxy.bind_caller(rank=3, node_rank=1)
    assert proxy.select_endpoint().rank == 2
    # Unknown node_rank falls back to global modulo by caller_rank.
    proxy.bind_caller(rank=4, node_rank=99)
    assert proxy.select_endpoint().rank == 1

    # HttpSessionProxy drops live clients on pickle roundtrip.
    http_proxy = build_session_proxy(
        [
            SessionEndpointSpec(
                rank=0, node_rank=0, transport="http", http_url="http://127.0.0.1:8030"
            )
        ]
    )
    assert isinstance(http_proxy, HttpSessionProxy)
    http_proxy._clients[0] = object()
    restored = pickle.loads(pickle.dumps(http_proxy))
    assert restored._clients == {}
    assert restored.endpoints[0].http_url == "http://127.0.0.1:8030"


def test_session_server_group_get_proxy_collects_endpoints():
    req_ch = _MemoryChannel()
    resp_ch = _MemoryChannel()
    specs = [
        SessionEndpointSpec(
            rank=1,
            node_rank=1,
            transport="channel",
            req_channel=req_ch,
            resp_channel=resp_ch,
        ),
        SessionEndpointSpec(
            rank=0,
            node_rank=0,
            transport="channel",
            req_channel=req_ch,
            resp_channel=resp_ch,
        ),
    ]
    group = SessionServerGroup.__new__(SessionServerGroup)
    group.get_endpoint_spec = lambda: SimpleNamespace(wait=lambda: specs)
    proxy = group.get_proxy()
    assert isinstance(proxy, ChannelSessionProxy)
    assert [spec.rank for spec in proxy.endpoints] == [0, 1]


def test_session_server_get_endpoint_spec_returns_channel_names_and_proxy_reconnects(
    monkeypatch,
):
    from rlinf.workers.rollout.session_server import proxy as proxy_mod

    req_stub = SimpleNamespace(name="SessionReq", is_local=False)
    resp_stub = SimpleNamespace(name="SessionResp", is_local=False)
    worker = SessionServerWorker.__new__(SessionServerWorker)
    worker._cfg = OmegaConf.create({})
    worker._server_index = 0
    worker._cluster_node_rank = 0
    worker.task_type = "embodied"
    worker._only_eval = True
    worker._embodied_entry = EmbodiedEntry(
        worker._cfg,
        rank=0,
        select_backend_client=lambda idx=None: _FakeHTTPClient(0),
        backend_client_count=lambda: 1,
        has_router=lambda: False,
        get_min_loaded_version=lambda: 0,
        record_forward=lambda dt: None,
        only_eval=True,
        http_max_retries=5,
        http_retry_backoff_s=1.0,
        adapter=_DemoAdapter(),
    )
    worker._transport = "channel"
    worker._req_channel = req_stub
    worker._resp_channel = resp_stub
    worker._generate_timeout_s = 120.0
    worker._payload_put_timeout_s = 300.0

    spec = worker.get_endpoint_spec()
    assert spec.req_channel is None
    assert spec.resp_channel is None
    assert spec.req_channel_name == "SessionReq"
    assert spec.resp_channel_name == "SessionResp"
    # Eval timeout covers retries (5) + linear backoff (15s) + 30s headroom.
    assert spec.request_timeout_s == pytest.approx(120.0 * 6 + 15.0 + 30.0)
    # Train timeout covers main + terminal inference + payload_put + 30s headroom.
    worker._only_eval = False
    assert worker.get_endpoint_spec().request_timeout_s == pytest.approx(
        2.0 * 120.0 + 300.0 + 30.0
    )
    worker._only_eval = True
    # Pure metadata must pickle without pulling in worker-bound Channel instances.
    assert pickle.loads(pickle.dumps(spec)) == spec

    connected_calls: list[tuple[str, Any]] = []
    mem_channels = {"SessionReq": _MemoryChannel(), "SessionResp": _MemoryChannel()}

    def _fake_connect(name: str, current_worker: Any):
        connected_calls.append((name, current_worker))
        return mem_channels[name]

    monkeypatch.setattr(
        proxy_mod.Channel,
        "connect",
        classmethod(lambda cls, name, cw: _fake_connect(name, cw)),
    )
    built = build_session_proxy([spec])
    assert isinstance(built, ChannelSessionProxy)
    assert built.endpoints[0].req_channel is mem_channels["SessionReq"]
    assert built.endpoints[0].resp_channel is mem_channels["SessionResp"]
    assert connected_calls == [("SessionReq", None), ("SessionResp", None)]


def test_embodied_entry_direct_sharding_uses_explicit_context_and_no_private_obs_keys():
    adapter = _DemoAdapter()
    clients = [_FakeHTTPClient(0), _FakeHTTPClient(1)]
    cfg = OmegaConf.create({"rollout": {}})
    entry = EmbodiedEntry(
        cfg,
        rank=0,
        select_backend_client=lambda idx=None: clients[
            0 if idx is None else idx % len(clients)
        ],
        backend_client_count=lambda: len(clients),
        has_router=lambda: False,
        get_min_loaded_version=lambda: 1,
        record_forward=lambda elapsed, count=1: None,
        only_eval=False,
        max_concurrent_requests=2,
        adapter=adapter,
    )

    obs = {"ids": torch.tensor([10, 20, 30, 40])}
    actions, _ = asyncio.run(entry.predict(obs, mode="eval", stage_id=2, reset=True))
    assert actions[:, 0].tolist() == [10.0, 20.0, 30.0, 40.0]
    assert sorted(ctx.shard_id for ctx in adapter.seen_contexts) == [0, 1]
    assert all(ctx.stage_id == 2 and ctx.reset is True for ctx in adapter.seen_contexts)
    # Never mutates env_obs with private _rlinf_* keys.
    assert all(
        not any(key.startswith("_rlinf_") for key in keys)
        for keys in adapter.seen_obs_keys
    )
    assert clients[0].calls[0][0] == "/v1/eval"
    assert clients[0].calls[0][2:] == (True, False)


def test_embodied_entry_train_emits_parts_and_runs_bootstrap_only_when_required():
    adapter = _DemoAdapter()
    client = _FakeHTTPClient(0)
    actor_channel = _MemoryChannel()
    cfg = OmegaConf.create({"rollout": {"collect_prev_infos": True}})

    async def run():
        failures = []
        writer = PayloadWriter(
            [actor_channel],
            max_pending_bytes=1024 * 1024,
            put_timeout_s=5.0,
            on_write_failure=lambda key: asyncio.sleep(0, failures.append(key)),
            on_peer_failure=lambda exc: failures.append(exc),
            size_fn=estimate_payload_bytes,
        )
        entry = EmbodiedEntry(
            cfg,
            rank=0,
            select_backend_client=lambda idx=None: client,
            backend_client_count=lambda: 1,
            has_router=lambda: False,
            get_min_loaded_version=lambda: 7,
            record_forward=lambda elapsed, count=1: None,
            only_eval=False,
            adapter=adapter,
        )

        # Step 0: normal step with an EnvPart that does NOT require bootstrap inference.
        source0 = TrajectorySource(key=TrajectoryKey(0, 0, 0, 0, 0), size=2)
        env_part_no_boot = EnvPart(
            sources=[source0],
            transition=EnvTransition(rewards=torch.ones(2, 1)),
            requires_inference=False,
        )
        policy_in = PolicyInput(
            obs={"ids": torch.tensor([1, 2])},
            sources=[source0],
            env_parts=[env_part_no_boot],
            request_sizes=[2],
        )
        actions = await entry.handle_train_request(policy_in, writer)
        assert actions.tolist() == [[1.0, 0.0], [2.0, 0.0]]
        assert len(client.calls) == 1
        assert client.calls[0][0] == "/v1/train"
        assert client.calls[0][2:] == (False, True)

        # Final step (is_last=True) with EnvPart requiring bootstrap inference.
        env_part_boot = EnvPart(
            sources=[source0],
            transition=EnvTransition(rewards=torch.ones(2, 1)),
            next_obs={"ids": torch.tensor([8, 10])},
            requires_inference=True,
        )
        final_in = PolicyInput(
            obs={"ids": torch.tensor([1, 2])},
            sources=[source0],
            env_parts=[env_part_boot],
            request_sizes=[2],
            is_last=True,
        )
        final_reply = await entry.handle_train_request(final_in, writer)
        assert final_reply is None
        assert len(client.calls) == 2

        await writer.flush()
        emitted = [item for _, item in actor_channel.items]
        assert isinstance(emitted[0], PolicyPart)
        assert emitted[0].output.versions.unique().tolist() == [7.0]
        assert isinstance(emitted[1], EnvPart)
        assert emitted[1].final_prev_values is None
        assert isinstance(emitted[2], EnvPart)
        assert emitted[2].final_prev_values.tolist() == [[4.0], [5.0]]
        assert emitted[2].bootstrap_values.tolist() == [[4.0], [5.0]]
        assert failures == []
        await writer.aclose()

    asyncio.run(run())


def test_payload_writer_tensor_bytes_backpressure_and_flush_fail_fast():
    import numpy as np

    source = TrajectorySource(key=TrajectoryKey(0, 0, 0, 0, 0), size=2)
    big_tensor = torch.zeros(2, 1024, dtype=torch.float32)  # 8192 bytes
    big_array = np.zeros((2, 1024), dtype=np.float32)  # 8192 bytes
    assert estimate_payload_bytes({"arr": big_array}) >= 8192
    part = PolicyPart(
        sources=[source],
        obs={"img": big_tensor, "arr": big_array},
        external_actions=torch.zeros(2, 1),
    )
    assert estimate_payload_bytes(part) >= 16384

    async def run_backpressure():
        ch = _MemoryChannel()
        ch.put_gate = asyncio.Event()
        writer = PayloadWriter(
            [ch],
            max_pending_bytes=4096,
            put_timeout_s=5.0,
            on_write_failure=lambda key: asyncio.sleep(0),
            on_peer_failure=lambda exc: None,
            size_fn=estimate_payload_bytes,
        )
        emit_task = asyncio.create_task(writer.emit(0, part))
        await asyncio.sleep(0.02)
        # Exceeds 4096 budget, so emit awaits inline until channel unblocks,
        # and concurrent flush() waits for that tracked settlement too.
        assert not emit_task.done()
        flush_task = asyncio.create_task(writer.flush())
        await asyncio.sleep(0.02)
        assert not flush_task.done()
        assert writer.pending_bytes >= 8192
        ch.put_gate.set()
        nbytes, bg_task = await emit_task
        await flush_task
        assert nbytes >= 8192
        assert bg_task is None
        assert writer.pending_bytes == 0
        await writer.aclose()

    asyncio.run(run_backpressure())

    async def run_fail_fast():
        ch = _MemoryChannel(fail_put=RuntimeError("channel write boom"))
        failed_keys = []
        writer = PayloadWriter(
            [ch],
            max_pending_bytes=1024 * 1024,
            put_timeout_s=5.0,
            on_write_failure=lambda key: asyncio.sleep(0, failed_keys.append(key)),
            on_peer_failure=lambda exc: None,
            size_fn=estimate_payload_bytes,
        )
        await writer.emit(0, part)
        with pytest.raises(RuntimeError, match="channel write boom"):
            await writer.flush()
        # Sticky _last_error: subsequent flush() also raises instead of succeeding.
        with pytest.raises(RuntimeError, match="channel write boom"):
            await writer.flush()
        assert len(failed_keys) == 1
        await writer.aclose()

    asyncio.run(run_fail_fast())


def test_channel_session_proxy_concurrent_rpc_and_error_propagation(monkeypatch):
    from rlinf.workers.rollout.session_server import proxy as proxy_mod

    async def run():
        req_ch = _MemoryChannel(name="SessionReq")
        resp_ch = _MemoryChannel(name="SessionResp")
        channels = {"SessionReq": req_ch, "SessionResp": resp_ch}
        monkeypatch.setattr(
            proxy_mod.Channel,
            "connect",
            classmethod(lambda cls, name, cw: channels[name]),
        )
        cfg = OmegaConf.create(
            {
                "runner": {"task_type": "embodied_eval", "only_eval": True},
                "rollout": {},
                "session_server": {"transport": "channel"},
            }
        )
        adapter = _DemoAdapter()
        slow_client = _FakeHTTPClient(0, delay_s=0.05)
        fast_client = _FakeHTTPClient(1, delay_s=0.0)
        clients = [slow_client, fast_client]

        worker = SessionServerWorker.__new__(SessionServerWorker)
        worker.log_error = lambda msg: None
        worker._cfg = cfg
        worker._server_index = 0
        worker._cluster_node_rank = 0
        worker.task_type = "embodied"
        worker._agentic_entry = None
        worker._only_eval = True
        worker._transport = "channel"
        worker._generate_timeout_s = 10.0
        worker._payload_put_timeout_s = 5.0
        worker._max_pending_payload_bytes = 1024 * 1024
        worker._loaded_versions = []
        worker._router_client = None
        worker._backend_clients = clients
        worker._next_backend_index = 0
        worker._payload_writer = None
        worker._disk_store = None
        worker._http_server = None
        worker._http_server_task = None
        worker._channel_server_task = None
        worker._active_tasks = set()
        worker._stopping = False
        worker._fatal_error = None
        worker._metrics = {
            "session_server/forward_count": 0,
            "session_server/forward_time_total_s": 0.0,
        }
        worker._embodied_entry = EmbodiedEntry(
            cfg,
            rank=0,
            select_backend_client=lambda idx=None: clients[
                0 if idx is None else idx % len(clients)
            ],
            backend_client_count=lambda: len(clients),
            has_router=lambda: False,
            get_min_loaded_version=worker.min_loaded_version,
            record_forward=worker.record_forward,
            only_eval=True,
            adapter=adapter,
        )

        await worker.serve(req_channel=req_ch, resp_channel=resp_ch)
        proxy = build_session_proxy([worker.get_endpoint_spec()])
        proxy.bind_caller(rank=0, node_rank=0)

        try:
            # Fire two concurrent requests that finish out of order; verify no mix-up.
            res0, res1 = await asyncio.gather(
                proxy.embodied_eval({"ids": torch.tensor([11])}, routing_key=0),
                proxy.embodied_eval({"ids": torch.tensor([22])}, routing_key=1),
            )
            assert res0.tolist() == [[11.0, 0.0]]
            assert res1.tolist() == [[22.0, 1.0]]

            # Remote failure propagates cleanly to caller.
            fast_client.fail = True
            with pytest.raises(RuntimeError, match="backend-1 failed"):
                await proxy.embodied_eval({"ids": torch.tensor([33])}, routing_key=1)
        finally:
            await worker.stop()

    asyncio.run(run())


def test_session_server_and_runners_isolate_teardown_errors():
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
    from rlinf.runners.embodied_runner import EmbodiedRunner

    async def run_worker_stop():
        events: list[str] = []

        class _BoomWriter:
            async def aclose(self):
                events.append("writer.aclose")
                raise RuntimeError("writer close failed")

        class _Client:
            def __init__(self, name: str):
                self.name = name

            async def aclose(self):
                events.append(f"{self.name}.aclose")

        worker = SessionServerWorker.__new__(SessionServerWorker)
        worker.log_error = lambda msg: None
        worker._agentic_entry = None
        worker._stopping = False
        worker._channel_server_task = None
        worker._active_tasks = set()
        worker._http_server_task = None
        worker._http_server = None
        worker._disk_store = None
        worker._payload_writer = _BoomWriter()
        worker._router_client = _Client("router")
        worker._backend_clients = [_Client("backend0")]

        with pytest.raises(RuntimeError, match="writer close failed"):
            await worker.stop()
        assert events == ["writer.aclose", "router.aclose", "backend0.aclose"]

    asyncio.run(run_worker_stop())

    for runner_cls in (EmbodiedRunner, EmbodiedEvalRunner):
        events: list[str] = []

        class _Done:
            def wait(self):
                return None

        class _Fail:
            def wait(self):
                raise RuntimeError("session server crashed")

        runner = runner_cls.__new__(runner_cls)
        runner._session_stopped = False
        runner._env_stopped = False
        runner._session_serve_handles = []
        runner.logger = SimpleNamespace(warning=lambda msg: None)
        runner.env = SimpleNamespace(
            close_session_proxy=lambda: (
                events.append("env.close_session_proxy") or _Done()
            ),
            shutdown=lambda: events.append("env.shutdown"),
        )
        runner.session_server = SimpleNamespace(
            stop=lambda: events.append("session_server.stop") or _Fail()
        )
        runner.session_router = SimpleNamespace(
            stop=lambda: events.append("session_router.stop") or _Done()
        )
        runner.rollout = SimpleNamespace(
            stop=lambda: events.append("rollout.stop") or _Done()
        )
        runner.metric_logger = SimpleNamespace(
            finish=lambda: events.append("metric_logger.finish")
        )
        if runner_cls is EmbodiedRunner:
            runner._log_stopped = False
            runner.log_queue = SimpleNamespace(
                put=lambda item: events.append("log_queue.put"),
                join=lambda: None,
            )
            runner.log_thread = SimpleNamespace(join=lambda timeout=1.0: None)

        with pytest.raises(RuntimeError, match="session server crashed"):
            runner._finish_run()

        assert "session_router.stop" in events
        assert "rollout.stop" in events
        assert "env.shutdown" in events
        assert "metric_logger.finish" in events


def test_env_worker_proxy_train_eval_and_prefetch():
    import contextlib

    pytest.importorskip("gymnasium")

    from rlinf.data.schema.embodied_types import EnvOutput
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.utils.env_helpers import SmoothInterveneController
    from rlinf.workers.env.env_worker import EnvAssignment, EnvWorker

    class _FakeProxy:
        def __init__(self):
            self.bound = None
            self.step_calls: list[tuple[PolicyInput, int]] = []
            self.eval_calls: list[tuple[dict[str, Any], int, bool]] = []
            self.closed = False

        def bind_caller(self, *, rank: int, node_rank: int) -> None:
            self.bound = (rank, node_rank)

        async def embodied_step(self, policy_input: PolicyInput, *, stage_id: int = 0):
            self.step_calls.append((policy_input, stage_id))
            if policy_input.is_last or not policy_input.requires_inference:
                return None
            return torch.full((2, 4, 7), float(len(self.step_calls)))

        async def embodied_eval(
            self, obs: dict[str, Any], *, stage_id: int = 0, reset: bool = False
        ):
            self.eval_calls.append((obs, stage_id, reset))
            return torch.full((2, 4, 7), float(len(self.eval_calls)))

        async def aclose(self) -> None:
            self.closed = True

    async def run():
        cfg = OmegaConf.create(
            {
                "env": {
                    "train": {
                        "total_num_envs": 2,
                        "max_steps_per_rollout_epoch": 8,
                        "auto_reset": True,
                        "ignore_terminations": False,
                    },
                    "eval": {
                        "total_num_envs": 2,
                        "max_steps_per_rollout_epoch": 8,
                        "auto_reset": True,
                        "early_stop_on_done": False,
                    },
                },
                "rollout": {"group_name": "RolloutGroup", "pipeline_stage_num": 1},
            }
        )
        worker = EnvWorker.__new__(EnvWorker)
        worker.cfg = cfg
        worker._rank = 0
        worker._cluster_node_rank = 1
        worker._world_size = 1
        worker._group_name = "EnvGroup"
        worker._accelerator_type = AcceleratorType.NO_ACCEL
        worker._timer_metrics = {}
        worker.worker_timer = lambda *args, **kwargs: contextlib.nullcontext()
        worker._session_proxy = None
        worker._interact_task = None
        worker._interact_future = None
        worker._eval_future = None
        worker._pending_proxy_tasks = {}
        worker._pending_proxy_commits = []
        worker._active_proxy_eval_tasks = {}
        worker._prefetched_train_bootstrap = None
        worker._trajectory_step = 3
        worker._supplied_actions = {}
        worker.stage_num = 1
        worker.rollout_epoch = 1
        worker.n_train_chunk_steps = 2
        worker.train_num_envs_per_stage = 2
        worker.train_batch_size = 2
        worker.enable_online_lerobot = False
        worker.collect_transitions = False
        worker.collect_prev_infos = True
        worker.collect_final_values = False
        worker.enable_prefix = False
        worker.export_trajectory_infos = False
        worker.env_decoupled_mode = False
        worker.obs_compression_cfg = None
        worker._train_policy_obs_spec = None
        worker._eval_policy_obs_spec = None
        worker.train_assignment = EnvAssignment(
            name=None, cfg=cfg.env.train, rank=0, world_size=1
        )
        worker.eval_assignment = EnvAssignment(
            name=None, cfg=cfg.env.eval, rank=0, world_size=1
        )
        worker.eval_rollout_epoch = 2
        worker.n_eval_chunk_steps = 2
        worker.model_cfg = OmegaConf.create({"num_action_chunks": 4})
        worker.eval_num_envs_per_stage = 2
        worker.eval_batch_size = 2
        worker.eval_enable_offload = False
        worker.eval_prev_done = [torch.zeros(2, dtype=torch.bool)]
        worker.smooth_intervene = SmoothInterveneController(
            stage_num=1,
            num_envs_per_stage=2,
            num_action_chunks=0,
            action_dim=0,
            enabled=False,
        )

        proxy = _FakeProxy()
        worker.set_session_proxy(proxy)
        assert proxy.bound == (0, 1)

        # Prefetch in proxy mode overlaps bootstrap_step() without firing RPC early.
        bootstrap_out = [EnvOutput(obs={"state": torch.zeros(2, 3)})]
        worker.bootstrap_step = lambda: bootstrap_out
        worker.prefetch_train_bootstrap(rollout_channel=None)
        assert worker._prefetched_train_bootstrap is bootstrap_out
        assert proxy.step_calls == []

        # Run interact consuming prefetched bootstrap over 2 chunk steps.
        worker.env_list = [SimpleNamespace()]
        worker._maybe_wait_env_delay = lambda stage_id: asyncio.sleep(0)
        worker._train_policy_obs = lambda env_out, obs: obs
        worker._build_policy_input = lambda env_out: PolicyInput(obs=env_out.obs)
        worker._build_env_transition = lambda *args, **kwargs: EnvTransition()
        worker.env_interact_step = lambda actions, stage_id: (
            EnvOutput(
                obs={"state": torch.ones(2, 3)},
                transition=EnvTransition(dones=torch.zeros(2, dtype=torch.bool)),
            ),
            {"success": torch.ones(2)},
            {},
        )
        worker.store_last_obs_and_intervened_info = lambda outs: None
        worker.finish_rollout = lambda mode="train": None

        metrics = await worker._run_interact_once(
            input_channel=None,
            rollout_channel=None,
            reward_channel=None,
            cooperative_yield=False,
        )
        assert "success" in metrics
        # 1 bootstrap + 1 middle step + 1 final is_last commit = 3 proxy calls.
        assert len(proxy.step_calls) == 3
        assert proxy.step_calls[-1][0].is_last is True
        assert worker._pending_proxy_tasks == {}
        assert worker._pending_proxy_commits == []

        # Eval with auto_reset=True and 2 epochs preserves cross-epoch prefetched task.
        class _FakeEvalEnv:
            def __init__(self):
                self.reset_count = 0

            def reset(self):
                self.reset_count += 1
                return {"state": torch.zeros(2, 3)}, {}

        eval_env = _FakeEvalEnv()
        worker.eval_env_list = [eval_env]
        worker._build_rollout_input_data = lambda batch: batch
        worker.env_evaluate_step = lambda actions, stage_id: (
            EnvOutput(
                obs={"state": torch.ones(2, 3)},
                transition=EnvTransition(dones=torch.zeros(2, dtype=torch.bool)),
            ),
            {"success": torch.ones(2)},
        )

        eval_metrics = await worker.evaluate()
        assert eval_env.reset_count == 1
        # 2 epochs * 2 chunk steps = 4 eval calls total; only the initial reset sets reset=True.
        assert len(proxy.eval_calls) == 4
        assert [reset for _, _, reset in proxy.eval_calls] == [
            True,
            False,
            False,
            False,
        ]
        assert eval_metrics["success"].shape[0] == 8

        # Eval with auto_reset=False across 2 epochs sends reset=True on every epoch reset.
        proxy.eval_calls.clear()
        eval_env.reset_count = 0
        worker.eval_assignment = EnvAssignment(
            name=None,
            cfg=OmegaConf.create({"auto_reset": False, "early_stop_on_done": False}),
            rank=0,
            world_size=1,
        )
        worker.eval_rollout_epoch = 2
        worker.n_eval_chunk_steps = 2
        await worker.evaluate()
        assert eval_env.reset_count == 2
        assert [reset for _, _, reset in proxy.eval_calls] == [True, False, True, False]

        # Eval with auto_reset=False and early_stop_on_done=True stops on step 0 without sentinel.
        proxy.eval_calls.clear()
        worker.eval_assignment = EnvAssignment(
            name=None,
            cfg=OmegaConf.create({"auto_reset": False, "early_stop_on_done": True}),
            rank=0,
            world_size=1,
        )
        worker.eval_rollout_epoch = 1
        worker.n_eval_chunk_steps = 3
        worker.env_evaluate_step = lambda actions, stage_id: (
            EnvOutput(
                obs={"state": torch.ones(2, 3)},
                transition=EnvTransition(dones=torch.ones(2, dtype=torch.bool)),
            ),
            {"success": torch.ones(2)},
        )
        await worker.evaluate()
        assert len(proxy.eval_calls) == 1
        assert proxy.eval_calls[0][2] is True
        assert all("eval_epoch_done" not in obs for obs, _, _ in proxy.eval_calls)

        # Cooperative stop during proxy evaluation cancels in-flight sibling tasks and returns {}.
        stage1_eval_cancelled = False
        stage1_eval_gate = asyncio.Event()

        class _StopProxy(_FakeProxy):
            async def embodied_eval(
                self, obs: dict[str, Any], *, stage_id: int = 0, reset: bool = False
            ):
                nonlocal stage1_eval_cancelled
                assert worker._eval_future is not None
                if stage_id == 0:
                    worker.should_stop = True
                    return torch.zeros((2, 4, 7))
                try:
                    await stage1_eval_gate.wait()
                except asyncio.CancelledError:
                    stage1_eval_cancelled = True
                    raise
                return torch.zeros((2, 4, 7))

        worker.stage_num = 2
        worker.eval_env_list = [_FakeEvalEnv(), _FakeEvalEnv()]
        worker.eval_prev_done = [
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.bool),
        ]
        worker.should_stop = False
        worker.set_session_proxy(_StopProxy())
        stopped_metrics = await worker.evaluate()
        assert stopped_metrics == {}
        assert stage1_eval_cancelled is True
        worker.should_stop = False

        # Error during _run_interact_once cancels sibling in-flight proxy tasks cleanly.
        stage1_train_cancelled = False
        stage1_train_gate = asyncio.Event()

        class _FailingTrainProxy(_FakeProxy):
            async def embodied_step(
                self, policy_input: PolicyInput, *, stage_id: int = 0
            ):
                nonlocal stage1_train_cancelled
                del policy_input
                if stage_id == 0:
                    raise RuntimeError("stage-0 boom")
                try:
                    await stage1_train_gate.wait()
                except asyncio.CancelledError:
                    stage1_train_cancelled = True
                    raise
                return torch.zeros((2, 4, 7))

        worker.env_list = [SimpleNamespace(), SimpleNamespace()]
        worker.bootstrap_step = lambda: [
            EnvOutput(obs={"state": torch.zeros(2, 3)}),
            EnvOutput(obs={"state": torch.zeros(2, 3)}),
        ]
        worker.set_session_proxy(_FailingTrainProxy())
        with pytest.raises(RuntimeError, match="stage-0 boom"):
            await worker._run_interact_once(
                input_channel=None,
                rollout_channel=None,
                reward_channel=None,
                cooperative_yield=False,
            )
        assert stage1_train_cancelled is True
        assert worker._pending_proxy_tasks == {}
        assert worker._pending_proxy_commits == []

        worker.set_session_proxy(proxy)
        await worker.close_session_proxy()
        assert proxy.closed is True
        assert worker._session_proxy is None

    asyncio.run(run())


def test_multi_env_worker_caller_rank_isolates_backend_sharding_and_dreamzero_sessions(
    monkeypatch,
):
    from pathlib import Path

    dz_path = (
        Path(__file__).resolve().parents[2]
        / "rlinf/models/embodiment/dreamzero/sglang_adapter.py"
    )
    dz_spec = importlib.util.spec_from_file_location(
        "rlinf.models.embodiment.dreamzero.sglang_adapter", dz_path
    )
    dz_module = importlib.util.module_from_spec(dz_spec)
    monkeypatch.setitem(
        sys.modules, "rlinf.models.embodiment.dreamzero.sglang_adapter", dz_module
    )
    dz_spec.loader.exec_module(dz_module)
    DreamZeroSGLangAdapter = dz_module.DreamZeroSGLangAdapter

    async def run():
        from rlinf.workers.rollout.session_server import proxy as proxy_mod

        req_ch = _MemoryChannel(name="SessionReq")
        resp_ch = _MemoryChannel(name="SessionResp")
        channels = {"SessionReq": req_ch, "SessionResp": resp_ch}
        monkeypatch.setattr(
            proxy_mod.Channel,
            "connect",
            classmethod(lambda cls, name, cw: channels[name]),
        )
        cfg = OmegaConf.create(
            {
                "runner": {"task_type": "embodied_eval", "only_eval": True},
                "rollout": {},
                "session_server": {"transport": "channel"},
            }
        )
        adapter = _DemoAdapter()
        clients = [_FakeHTTPClient(0), _FakeHTTPClient(1)]

        worker = SessionServerWorker.__new__(SessionServerWorker)
        worker.log_error = lambda msg: None
        worker._cfg = cfg
        worker._server_index = 0
        worker._cluster_node_rank = 0
        worker.task_type = "embodied"
        worker._agentic_entry = None
        worker._only_eval = True
        worker._transport = "channel"
        worker._generate_timeout_s = 10.0
        worker._payload_put_timeout_s = 5.0
        worker._max_pending_payload_bytes = 1024 * 1024
        worker._loaded_versions = []
        worker._router_client = None
        worker._backend_clients = clients
        worker._next_backend_index = 0
        worker._payload_writer = None
        worker._disk_store = None
        worker._http_server = None
        worker._http_server_task = None
        worker._channel_server_task = None
        worker._active_tasks = set()
        worker._stopping = False
        worker._fatal_error = None
        worker._metrics = {
            "session_server/forward_count": 0,
            "session_server/forward_time_total_s": 0.0,
        }
        worker._embodied_entry = EmbodiedEntry(
            cfg,
            rank=0,
            select_backend_client=lambda idx=None: clients[
                0 if idx is None else idx % len(clients)
            ],
            backend_client_count=lambda: len(clients),
            has_router=lambda: False,
            get_min_loaded_version=worker.min_loaded_version,
            record_forward=worker.record_forward,
            only_eval=True,
            adapter=adapter,
        )

        await worker.serve(req_channel=req_ch, resp_channel=resp_ch)
        endpoint = worker.get_endpoint_spec()
        proxy0 = build_session_proxy([endpoint])
        proxy1 = build_session_proxy([endpoint])
        proxy0.bind_caller(rank=0, node_rank=0)
        proxy1.bind_caller(rank=1, node_rank=0)

        try:
            res0, res1 = await asyncio.gather(
                proxy0.embodied_eval({"ids": torch.tensor([11])}),
                proxy1.embodied_eval({"ids": torch.tensor([22])}),
            )
            assert res0.tolist() == [[11.0, 0.0]]
            assert res1.tolist() == [[22.0, 1.0]]
            assert sorted(ctx.caller_rank for ctx in adapter.seen_contexts) == [0, 1]
        finally:
            await worker.stop()

    asyncio.run(run())

    dz_adapter = DreamZeroSGLangAdapter.__new__(DreamZeroSGLangAdapter)
    dz_adapter.rank = 0
    dz_adapter._model = "dreamzero"
    dz_adapter._seed = 1140
    normalized = {
        "state": torch.zeros(1, 7),
        "_dreamzero_prompt_texts": ["pick up block"],
    }
    p0 = dz_adapter._build_payload(
        normalized, RequestContext(caller_rank=0, shard_id=0, stage_id=0, reset=True)
    )
    p1 = dz_adapter._build_payload(
        normalized, RequestContext(caller_rank=1, shard_id=0, stage_id=0, reset=True)
    )
    p_unbound = dz_adapter._build_payload(
        normalized, RequestContext(caller_rank=None, shard_id=0, stage_id=0, reset=True)
    )
    assert p0["parameters"]["session_ids"] == ["rlinf-eval-r0-c0-s0-stage0-slot0"]
    assert p1["parameters"]["session_ids"] == ["rlinf-eval-r0-c1-s0-stage0-slot0"]
    assert p_unbound["parameters"]["session_ids"] == ["rlinf-eval-r0-s0-stage0-slot0"]


def test_validate_session_server_cfg_embodied_single_source(monkeypatch):
    from types import ModuleType

    from rlinf.config import validate_embodied_cfg, validate_refl_cfg

    monkeypatch.setitem(sys.modules, "sglang_router", ModuleType("sglang_router"))

    def _base_cfg(
        *, only_eval: bool = False, extra_ss=None, router=None, backend="sglang"
    ):
        return OmegaConf.create(
            {
                "runner": {
                    "task_type": "embodied_eval" if only_eval else "embodied",
                    "only_eval": only_eval,
                },
                "rollout": {
                    "rollout_backend": backend,
                    "sglang": {"backend_type": "server"},
                    "router": router if router is not None else {"enable": False},
                },
                "session_server": {
                    "enable": True,
                    **(extra_ss or {}),
                },
            }
        )

    # Embodied defaults: transport="channel", num_servers=None, retries=0 (train) / 5 (eval).
    train_cfg = validate_session_server_cfg(_base_cfg(only_eval=False))
    assert train_cfg.session_server.transport == "channel"
    assert train_cfg.session_server.num_servers is None
    assert train_cfg.session_server.http_max_retries == 0

    eval_cfg = validate_session_server_cfg(_base_cfg(only_eval=True))
    assert eval_cfg.session_server.transport == "channel"
    assert eval_cfg.session_server.http_max_retries == 5

    # Explicit null numeric fields fall back to defaults instead of raising TypeError.
    null_cfg = validate_session_server_cfg(
        _base_cfg(
            only_eval=True,
            extra_ss={
                "keep_alive_s": None,
                "generate_timeout_s": None,
                "engine_keep_alive_s": None,
                "http_max_retries": None,
                "http_retry_backoff_s": None,
                "max_concurrent_requests": None,
                "max_pending_payload_bytes": None,
                "payload_put_timeout_s": None,
            },
            router={
                "enable": True,
                "pool_idle_timeout_secs": None,
                "request_timeout_secs": None,
            },
        )
    )
    assert null_cfg.session_server.keep_alive_s == 5
    assert null_cfg.session_server.engine_keep_alive_s == 120
    assert null_cfg.session_server.http_max_retries == 5
    assert null_cfg.rollout.router.request_timeout_secs == 600

    # Non-numeric / boolean values raise ValueError naming the key.
    with pytest.raises(ValueError, match="session_server.keep_alive_s"):
        validate_session_server_cfg(_base_cfg(extra_ss={"keep_alive_s": True}))
    with pytest.raises(ValueError, match="session_server.generate_timeout_s"):
        validate_session_server_cfg(_base_cfg(extra_ss={"generate_timeout_s": "fast"}))

    # Embodied training rejects non-zero http_max_retries and non-channel transport.
    with pytest.raises(ValueError, match="http_max_retries=0"):
        validate_session_server_cfg(_base_cfg(extra_ss={"http_max_retries": 2}))
    with pytest.raises(ValueError, match="transport 'channel'"):
        validate_session_server_cfg(_base_cfg(extra_ss={"transport": "http"}))

    # Router validation runs only when rollout.router.enable is true.
    router_cfg = validate_session_server_cfg(
        _base_cfg(
            extra_ss={"generate_timeout_s": 600},
            router={"enable": True},
        )
    )
    assert router_cfg.session_server.engine_keep_alive_s == 120
    assert router_cfg.rollout.router.policy == "round_robin"
    assert router_cfg.rollout.router.disable_health_check is True
    assert router_cfg.rollout.router.disable_retries is True
    assert router_cfg.rollout.router.request_timeout_secs == 600

    with pytest.raises(ValueError, match="rollout.router.type"):
        validate_session_server_cfg(_base_cfg(router={"enable": True, "type": "other"}))
    with pytest.raises(ValueError, match="rollout.rollout_backend 'sglang'"):
        validate_session_server_cfg(
            _base_cfg(backend="huggingface", router={"enable": True})
        )
    with pytest.raises(ValueError, match="disable_health_check"):
        validate_session_server_cfg(
            _base_cfg(router={"enable": True, "disable_health_check": False})
        )
    with pytest.raises(ValueError, match="engine_keep_alive_s"):
        validate_session_server_cfg(
            _base_cfg(
                extra_ss={"engine_keep_alive_s": 40},
                router={"enable": True, "pool_idle_timeout_secs": 50},
            )
        )
    # Direct mode (router disabled) requires engine_keep_alive_s > 4.
    with pytest.raises(ValueError, match="engine_keep_alive_s"):
        validate_session_server_cfg(
            _base_cfg(
                extra_ss={"engine_keep_alive_s": 4},
                router={"enable": False},
            )
        )
    with pytest.raises(ValueError, match="request_timeout_secs"):
        validate_session_server_cfg(
            _base_cfg(
                extra_ss={"generate_timeout_s": 600},
                router={"enable": True, "request_timeout_secs": 300},
            )
        )
    with pytest.raises(ValueError, match="router.policy"):
        validate_session_server_cfg(
            _base_cfg(router={"enable": True, "policy": "power_of_two"})
        )

    # embodied_eval + huggingface + session_server.enable=true must be rejected.
    bad_eval_hf = OmegaConf.create(
        {
            "runner": {"task_type": "embodied_eval", "only_eval": True},
            "rollout": {
                "rollout_backend": "huggingface",
                "sglang": {"backend_type": "server"},
                "model": {"model_type": "cosmos3"},
            },
            "session_server": {"enable": True},
        }
    )
    with pytest.raises(ValueError, match="rollout.rollout_backend 'sglang'"):
        validate_embodied_cfg(bad_eval_hf)

    # ReFL rejects non-HuggingFace rollout backends.
    with pytest.raises(ValueError, match="rollout_backend='huggingface'"):
        validate_refl_cfg(
            OmegaConf.create(
                {
                    "runner": {"task_type": "embodied", "only_eval": False},
                    "algorithm": {"loss_type": "refl"},
                    "rollout": {"rollout_backend": "sglang"},
                }
            )
        )

    # Missing sglang_router package is rejected when embodied router is enabled.
    monkeypatch.setitem(sys.modules, "sglang_router", None)
    with pytest.raises(ValueError, match="sglang_router"):
        validate_session_server_cfg(_base_cfg(router={"enable": True}))

    # validate_embodied_cfg must not silently bypass session_server/sglang validation.
    with pytest.raises(ValueError, match="rollout.sglang"):
        validate_embodied_cfg(
            OmegaConf.create(
                {
                    "runner": {"task_type": "embodied", "only_eval": False},
                    "rollout": {"rollout_backend": "sglang"},
                }
            )
        )
    with pytest.raises(ValueError, match="session_server.enable=true"):
        validate_embodied_cfg(
            OmegaConf.create(
                {
                    "runner": {"task_type": "embodied", "only_eval": False},
                    "rollout": {
                        "rollout_backend": "sglang",
                        "sglang": {"backend_type": "server"},
                    },
                    "session_server": {"enable": False},
                }
            )
        )


def test_agentic_entry_pure_python_lifecycle_without_fastapi():
    """AgenticEntry runs the full session lifecycle in pure Python without FastAPI."""
    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning", "seq_length": 64},
            "algorithm": {"group_size": 1},
            "rollout": {
                "return_logprobs": True,
                "router": {"max_idle_secs": 600.0},
            },
            "session_server": {
                "enable": True,
                "per_task": {},
                "verify_assembly": False,
                "chat_template_kwargs": {},
            },
        }
    )

    class _FakeBackendClient:
        async def async_post(self, path, body, headers=None, timeout_s=None):
            assert path == "/generate"
            return {
                "text": "ok",
                "output_ids": [10, 11],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "weight_version": 7,
                    "cached_tokens": 1,
                    "output_token_logprobs": [[-0.1, 10], [-0.2, 11]],
                },
            }

    class _FakeOutputChannel:
        def __init__(self):
            self.items = []

        def put(self, item, async_op=False):
            self.items.append(item)
            return _FakePutWork()

    class _FakePayloadChannel:
        name = "SessionPayload-0"

    class _FakePayloadWriter:
        num_shards = 1
        persists_ready_groups = False

        def __init__(self):
            self.parts = []

        async def emit_part(self, shard, part, *, in_flight_inline_bytes=0):
            del in_flight_inline_bytes
            self.parts.append((shard, part))
            return 16, None

        async def put(self, shard, key, part, await_completion=True, weight=0):
            self.parts.append((shard, part))
            return True

        async def seal_group(self, group_id):
            del group_id
            return None

        async def abort_group(self, group_id):
            del group_id
            return None

        def channel_for(self, shard):
            return _FakePayloadChannel()

    metrics = {
        "session_server/forward_count": 0,
        "session_server/forward_time_total_s": 0.0,
    }
    forwards = []
    entry = AgenticEntry(
        cfg,
        rank=0,
        select_backend_client=lambda routing_key=None: _FakeBackendClient(),
        get_min_loaded_version=lambda: 7,
        record_forward=lambda elapsed, count: forwards.append((elapsed, count)),
        fail_serving=lambda ctx, exc: (_ for _ in ()).throw(exc),
        metrics=metrics,
        sampling_params={"max_new_tokens": 8},
    )
    out_ch = _FakeOutputChannel()
    writer = _FakePayloadWriter()
    entry.bind_runtime(agent_output_channel=out_ch, payload_writer=writer)

    async def scenario():
        created = await entry.create_session(
            {"group_id": 42, "traj_index": 0, "group_size": 1, "task_name": "searchr1"}
        )
        assert created.status_code == 200
        sid = created.content["session_id"]

        gen = await entry.generate(sid, {"input_ids": [1, 2, 3]})
        assert gen.status_code == 200
        assert gen.content["output_ids"] == [10, 11]
        assert gen.content["weight_version"] == 7

        closed = await entry.close_session(sid, {"kept_lens": {}})
        assert closed.status_code == 200

        rewarded = await entry.reward(sid, {"reward": 1.0})
        assert rewarded.status_code == 200
        assert rewarded.content == {"group_complete": True}

    asyncio.run(scenario())
    assert len(forwards) == 1
    assert len(writer.parts) == 2
    assert len(out_ch.items) == 1
    assert out_ch.items[0].group_id == 42
    assert out_ch.items[0].payload_ref.locator == "channel://SessionPayload-0"


def test_agentic_session_server_endpoint_spec_payload_sharding_and_http_proxy():
    """Verify endpoint timeout/keepalive/node_rank metadata, per-rank payload
    channel selection, and HttpSessionProxy sticky routing + pickle roundtrip."""
    import pickle

    worker = SessionServerWorker.__new__(SessionServerWorker)
    worker._cfg = OmegaConf.create(
        {
            "session_server": {
                "per_task": {
                    "short": {"generate_timeout_s": 100.0},
                    "long": {"generate_timeout_s": 900.0},
                }
            }
        }
    )
    worker.task_type = "agentic"
    worker._transport = "http"
    worker._server_index = 1
    worker._cluster_node_rank = 3
    worker._host = "127.0.0.1"
    worker._port = 8031
    worker._generate_timeout_s = 600.0
    worker._payload_put_timeout_s = 120.0
    worker._keep_alive_s = 6

    spec = worker.get_endpoint_spec()
    assert spec.rank == 1
    assert spec.node_rank == 3
    assert spec.http_url == "http://127.0.0.1:8031"
    # max(600, 100, 900) + 120 + 30 = 1050.0
    assert spec.request_timeout_s == 1050.0
    assert spec.keepalive_timeout_s == 5.0

    # Per-rank nested channel selection vs flat channel list.
    ch0, ch1, ch2 = object(), object(), object()
    assert worker._select_payload_channels([[ch0], [ch1, ch2]]) == [ch1, ch2]
    assert worker._select_payload_channels([ch0, ch1]) == [ch0, ch1]

    proxy = _make_http_proxy(
        ["http://10.0.0.1:8030", "http://10.0.0.2:8031"],
        request_timeout_s=spec.request_timeout_s,
        keepalive_timeout_s=spec.keepalive_timeout_s,
    )
    restored = pickle.loads(pickle.dumps(proxy))
    assert restored.keepalive_timeout_s == 5.0
    assert restored.session_base_url(0, "s0") == "http://10.0.0.1:8030/sessions/s0/v1"
    assert restored.session_base_url(1, "s1") == "http://10.0.0.2:8031/sessions/s1/v1"
    assert restored.session_base_url(2, "s2") == "http://10.0.0.1:8030/sessions/s2/v1"


def test_embodied_session_server_pure_adapter_dispatch_and_metrics():
    from aiohttp import web

    from rlinf.models.embodiment.sglang_adapter import (
        EndpointSpec,
        SGLangEmbodiedAdapter,
    )

    assert not hasattr(SGLangEmbodiedAdapter, "async_send_request")
    assert not hasattr(SGLangEmbodiedAdapter, "async_request_actions")
    assert not hasattr(SGLangEmbodiedAdapter, "async_build_request")
    assert not hasattr(SessionServerWorker, "set_global_step")

    class _PureAdapter(SGLangEmbodiedAdapter):
        eval_endpoint = EndpointSpec("/v1/actions/generations", False, False)
        train_endpoint = EndpointSpec("/rollout/generate", False, False)
        supports_training = True

        def request_groups(self, env_obs):
            prompts = env_obs["task_descriptions"]
            by_prompt: dict[str, list[int]] = {}
            for idx, prompt in enumerate(prompts):
                by_prompt.setdefault(prompt, []).append(idx)
            return list(by_prompt.values())

        def encode_request(self, env_obs, mode="eval", context=None):
            del context
            return {
                "mode": mode,
                "ids": env_obs["ids"].tolist(),
                "prompts": env_obs["task_descriptions"],
            }, {"ids": env_obs["ids"]}

        def decode_response(self, response, state, mode="eval"):
            if mode == "train":
                return torch.tensor(response["actions"], dtype=torch.float32), {
                    "prev_logprobs": torch.zeros(len(state["ids"]), 1),
                    "forward_inputs": {"ids": state["ids"]},
                }
            return torch.tensor(response["actions"], dtype=torch.float32), {
                "server": torch.tensor(response["server_ids"], dtype=torch.long)
            }

    async def run():
        servers = []
        urls = []
        for server_id in range(2):

            async def _make_handler(request, sid=server_id):
                body = await request.json()
                ids = body["ids"]
                return web.json_response(
                    {
                        "actions": [[float(item), float(sid)] for item in ids],
                        "server_ids": [sid for _ in ids],
                    }
                )

            app = web.Application()
            app.router.add_post("/v1/actions/generations", _make_handler)
            app.router.add_post("/rollout/generate", _make_handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = runner.addresses[0][1]
            servers.append(runner)
            urls.append(f"http://127.0.0.1:{port}")

        cfg = OmegaConf.create(
            {"runner": {"task_type": "embodied", "only_eval": False}, "rollout": {}}
        )
        worker = SessionServerWorker.__new__(SessionServerWorker)
        worker._cfg = cfg
        worker._server_index = 0
        worker.task_type = "embodied"
        worker._agentic_entry = None
        worker._only_eval = False
        worker._loaded_versions = []
        worker._router_client = None
        worker._backend_clients = []
        worker._next_backend_index = 0
        worker._payload_writer = None
        worker._disk_store = None
        worker._http_server = None
        worker._http_server_task = None
        worker._channel_server_task = None
        worker._active_tasks = set()
        worker._stopping = False
        worker._metrics = {
            "session_server/forward_count": 0,
            "session_server/forward_time_total_s": 0.0,
        }
        entry = EmbodiedEntry(
            cfg,
            rank=0,
            select_backend_client=worker.select_backend_client,
            backend_client_count=lambda: len(worker._backend_clients),
            has_router=lambda: worker._router_client is not None,
            get_min_loaded_version=worker.min_loaded_version,
            record_forward=worker.record_forward,
            only_eval=False,
            http_timeout_s=10.0,
            http_max_retries=0,
            http_retry_backoff_s=0.0,
            max_concurrent_requests=4,
            adapter=_PureAdapter(),
        )
        worker._embodied_entry = entry
        try:
            await worker.set_backend_endpoints(server_urls=urls)
            obs = {
                "ids": torch.tensor([10, 20, 30, 40]),
                "task_descriptions": ["a", "b", "a", "b"],
            }
            with pytest.raises(RuntimeError, match="not ready for rollout"):
                await entry.predict(obs, mode="train")

            await worker.set_loaded_versions({0: 3, 1: 2})
            assert worker.min_loaded_version() == 2

            actions, info = await entry.predict(obs, mode="train")
            assert actions[:, 0].tolist() == [10.0, 20.0, 30.0, 40.0]
            assert sorted(set(actions[:, 1].tolist())) == [0.0, 1.0]
            assert info["forward_inputs"]["ids"].tolist() == [10, 20, 30, 40]

            metrics = await worker.get_metrics()
            assert metrics["session_server/forward_count"] == 2
            assert metrics["session_server/forward_time_total_s"] >= 0.0
            drained = await worker.get_metrics()
            assert drained["session_server/forward_count"] == 0
        finally:
            await worker.stop()
            for runner in servers:
                await runner.cleanup()

    asyncio.run(run())


@pytest.mark.parametrize("with_session_server", [True, False])
@pytest.mark.parametrize("bad_reply", [[4, 4], [4, 5], [5], [5, None], []])
def test_embodied_runner_publishes_once_per_sync(with_session_server, bad_reply):
    from rlinf.runners.embodied_runner import EmbodiedRunner

    sent = []
    loaded = []
    replies = iter([[1, 1], [2, 2], [3, 3], [4, 4], bad_reply, [6, 6]])

    class _Actor:
        def sync_model_to_rollout(self, publication_version):
            sent.append(publication_version)
            return SimpleNamespace(wait=lambda: None)

    runner = EmbodiedRunner.__new__(EmbodiedRunner)
    runner.publication_version = 0
    runner.actor = _Actor()
    runner.rollout = SimpleNamespace(
        worker_info_list=[0, 1],
        sync_model_from_actor=lambda: SimpleNamespace(wait=lambda: next(replies)),
    )
    runner.session_server = (
        SimpleNamespace(
            set_loaded_versions=lambda versions: SimpleNamespace(
                wait=lambda: loaded.append(versions)
            )
        )
        if with_session_server
        else None
    )
    for step in (0, 1, 1, 8):
        runner.global_step = step
        runner.update_rollout_weights()
    assert sent == [1, 2, 3, 4]
    if with_session_server:
        assert loaded == [{0: v, 1: v} for v in sent]
    else:
        assert loaded == []

    # A peer may have committed even if another reply is stale or missing.
    with pytest.raises(RuntimeError, match="Expected weight version 5"):
        runner.update_rollout_weights()
    assert len(loaded) == (4 if with_session_server else 0)
    runner.update_rollout_weights()
    assert sent[-2:] == [5, 6]
    if with_session_server:
        assert loaded[-1] == {0: 6, 1: 6}
    else:
        assert loaded == []


def test_embodied_runner_coordinates_session_offload_metrics_and_liveness():
    from rlinf.runners.embodied_runner import EmbodiedRunner

    events: list[tuple] = []

    class _Done:
        def __init__(self, value=None):
            self._value = value

        def done(self):
            return True

        def wait(self):
            return self._value

    class _Rollout:
        worker_info_list = [0, 1]

        def sync_model_from_actor(self):
            events.append(("rollout.sync_model_from_actor",))
            return _Done([1, 1])

        def reload_model(self):
            events.append(("rollout.reload_model",))
            return _Done()

        def offload_model(self):
            events.append(("rollout.offload_model",))
            return _Done()

        def stop(self):
            events.append(("rollout.stop",))
            return _Done()

    class _Actor:
        def sync_model_to_rollout(self, publication_version):
            events.append(("actor.sync_model_to_rollout", publication_version))
            return _Done()

    class _SessionServer:
        def set_loaded_versions(self, versions):
            events.append(("session_server.set_loaded_versions", dict(versions)))
            return _Done()

        def get_metrics(self):
            return _Done(
                [
                    {
                        "session_server/forward_count": 3,
                        "session_server/forward_time_total_s": 1.5,
                    },
                    {
                        "session_server/forward_count": 5,
                        "session_server/forward_time_total_s": 2.5,
                    },
                ]
            )

        def stop(self):
            events.append(("session_server.stop",))
            return _Done()

    class _SessionRouter:
        def stop(self):
            events.append(("session_router.stop",))
            return _Done()

    class _Env:
        def evaluate(self, input_channel, rollout_channel):
            del input_channel, rollout_channel
            events.append(("env.evaluate",))
            return _Done([{"success_once": torch.tensor([1.0])}])

        def execute_on(self, rank):
            del rank
            return self

        def finalize_eval_results(self, env_results, step=None):
            del env_results, step
            return _Done([None])

        def close_session_proxy(self):
            events.append(("env.close_session_proxy",))
            return _Done()

        def shutdown(self):
            events.append(("env.shutdown",))

    logged: list[dict] = []
    runner = EmbodiedRunner.__new__(EmbodiedRunner)
    runner.cfg = OmegaConf.create({"runner": {"only_eval": False}})
    runner.global_step = 0
    runner.max_steps = 1
    runner.actor = _Actor()
    runner.actor.worker_group_name = "ActorGroup"
    runner.rollout = _Rollout()
    runner.publication_version = 0
    runner.session_server = _SessionServer()
    runner.session_server.worker_group_name = "SessionServer"
    runner.session_router = _SessionRouter()
    runner._rollout_data_worker = runner.session_server
    runner._session_rollout_offload = True
    runner._session_stopped = False
    runner._env_stopped = False
    runner._log_stopped = False
    runner._session_serve_handles = []
    runner.env = _Env()
    runner.env.worker_group_name = "EnvGroup"
    runner.reward = None
    runner.env_channel = object()
    runner.rollout_channel = object()
    runner.enable_per_worker_metric_log = False
    runner.timer = SimpleNamespace(consume_durations=lambda: {})
    runner.logger = SimpleNamespace(warning=lambda msg: None)
    runner.metric_logger = SimpleNamespace(
        log=lambda metrics, step: logged.append(dict(metrics)),
        finish=lambda: events.append(("log.finish",)),
    )
    runner.log_queue = SimpleNamespace(
        put=lambda item: events.append(("log_queue.put", item)),
        join=lambda: None,
    )
    runner.log_thread = SimpleNamespace(join=lambda timeout=1.0: None)
    runner.print_metrics_table_async = lambda *args, **kwargs: None

    runner.update_rollout_weights()
    runner.evaluate()

    # Session-server cumulative metrics are summed across ranks, not averaged.
    class _TimedHandle(_Done):
        def consume_durations(self, return_per_rank=False):
            return ({}, []) if return_per_rank else {}

    runner._log_step_metrics(
        step=0,
        start_time=0.0,
        start_step=0,
        env_handle=_TimedHandle([{"success_once": torch.tensor([1.0])}]),
        rollout_handle=None,
        actor_training_handle=_TimedHandle(),
        reward_handle=None,
        actor_rollout_metrics=[{"loss": 1.0}],
        actor_training_metrics=[{"loss": 0.5}],
        eval_metrics={},
    )
    rollout_logged = logged[1]
    assert rollout_logged["rollout/session_server/forward_count"] == 8
    assert rollout_logged[
        "rollout/session_server/forward_time_total_s"
    ] == pytest.approx(4.0)
    assert rollout_logged["rollout/session_server/forward_time_avg_s"] == pytest.approx(
        0.5
    )

    # _wait_with_session_server surfaces a crashed session server immediately.
    class _PendingEnv:
        def done(self):
            return False

        def wait(self):
            raise AssertionError("should not block on env handle after crash")

    class _CrashedServe:
        def done(self):
            return True

        def wait(self):
            raise RuntimeError("session server crashed")

    runner._session_serve_handles = [_CrashedServe()]
    with pytest.raises(RuntimeError, match="session server crashed"):
        runner._wait_with_session_server(_PendingEnv())

    # _finish_run reaps serve handles and never masks an active primary error.
    reaped: list[str] = []

    class _ReapServe:
        def wait(self):
            reaped.append("waited")
            raise RuntimeError("teardown serve error")

    runner._session_serve_handles = [_ReapServe()]
    try:
        try:
            raise ValueError("primary training failure")
        finally:
            runner._finish_run()
    except ValueError as exc:
        assert str(exc) == "primary training failure"
    else:
        raise AssertionError("Primary exception was unexpectedly suppressed")

    # Second _finish_run call is idempotent and does not re-enqueue log sentinel.
    runner._finish_run()
    assert runner._session_serve_handles == []
    assert reaped == ["waited"]

    assert events == [
        ("rollout.sync_model_from_actor",),
        ("actor.sync_model_to_rollout", 1),
        ("session_server.set_loaded_versions", {0: 1, 1: 1}),
        ("rollout.reload_model",),
        ("env.evaluate",),
        ("rollout.offload_model",),
        ("env.close_session_proxy",),
        ("session_server.stop",),
        ("session_router.stop",),
        ("rollout.stop",),
        ("env.shutdown",),
        ("log.finish",),
        ("log_queue.put", None),
        ("log.finish",),
    ]


def test_embodied_runner_skips_unused_env_rollout_channels_for_session_server(
    monkeypatch,
):
    from rlinf.runners import embodied_runner as er_mod
    from rlinf.runners.embodied_runner import EmbodiedRunner

    created_channels: list[str] = []

    class _FakeChannel:
        @staticmethod
        def create(name: str):
            created_channels.append(name)
            return SimpleNamespace(name=name)

    monkeypatch.setattr(er_mod, "Channel", _FakeChannel)
    monkeypatch.setattr(
        er_mod,
        "MetricLogger",
        lambda cfg: SimpleNamespace(finish=lambda: None),
    )

    cfg = OmegaConf.create(
        {
            "cluster": {},
            "env": {},
            "runner": {
                "max_epochs": 1,
                "max_steps": 1,
                "only_eval": False,
                "val_check_interval": -1,
                "save_interval": -1,
                "resume_dir": None,
                "weight_sync_interval": 1,
                "logger": {"log_path": "/tmp/rlinf-test-log"},
            },
            "algorithm": {"rollout_epoch": 1},
            "rollout": {"pipeline_stage_num": 1, "enable_offload": False},
        }
    )
    runner = EmbodiedRunner(
        cfg=cfg,
        actor=SimpleNamespace(worker_group_name="Actor"),
        rollout=SimpleNamespace(worker_group_name="Rollout"),
        env=SimpleNamespace(worker_group_name="Env"),
        session_server=SimpleNamespace(worker_group_name="SessionServer"),
    )
    assert runner.env_channel is None
    assert runner.rollout_channel is None
    assert created_channels == ["SessionReq", "SessionResp"]

    # Early failure before env.set_session_proxy() skips env.close_session_proxy()
    # so rollback never queues behind EnvWorker.init_worker().
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
    from rlinf.workers.rollout.sglang.launcher import start_embodied_session_server

    class _Done:
        def __init__(self, value=None):
            self._value = value

        def wait(self):
            return self._value

    class _Fail:
        def __init__(self, message: str):
            self._message = message

        def wait(self):
            raise RuntimeError(self._message)

    def _forbid_close_proxy():
        raise AssertionError(
            "close_session_proxy must not be called before proxy is bound"
        )

    monkeypatch.setattr(
        "rlinf.workers.rollout.sglang.launcher.connect_embodied_session_server",
        lambda *args, **kwargs: None,
    )

    # (a) EmbodiedRunner.init_workers fails in rollout.init_worker().wait().
    early_events: list[str] = []
    runner.rollout = SimpleNamespace(
        worker_group_name="Rollout",
        init_worker=lambda: _Fail("rollout init boom"),
        stop=lambda: early_events.append("rollout.stop") or _Done(),
    )
    runner.session_server = SimpleNamespace(
        worker_group_name="SessionServer",
        worker_info_list=[object()],
        init_worker=lambda: _Done(),
        stop=lambda: early_events.append("session_server.stop") or _Done(),
    )
    runner.session_router = SimpleNamespace(
        worker_group_name="Router",
        stop=lambda: early_events.append("session_router.stop") or _Done(),
    )
    runner.env = SimpleNamespace(
        worker_group_name="Env",
        init_worker=lambda: _Done(),
        close_session_proxy=_forbid_close_proxy,
        shutdown=lambda: early_events.append("env.shutdown"),
    )
    with pytest.raises(RuntimeError, match="rollout init boom"):
        runner.init_workers()
    assert early_events == [
        "session_server.stop",
        "session_router.stop",
        "rollout.stop",
        "env.shutdown",
    ]
    assert runner._session_stopped is True
    assert runner._log_stopped is True

    # (b) EmbodiedEvalRunner.init_workers fails in env.init_worker().wait() after serve().
    eval_events: list[str] = []
    eval_runner = EmbodiedEvalRunner.__new__(EmbodiedEvalRunner)
    eval_runner.session_req_channel = object()
    eval_runner.session_resp_channel = object()
    eval_runner._session_stopped = False
    eval_runner._env_stopped = False
    eval_runner._session_serve_handles = []
    eval_runner.logger = SimpleNamespace(warning=lambda msg: None)
    eval_runner.metric_logger = SimpleNamespace(finish=lambda: None)
    eval_runner.rollout = SimpleNamespace(
        init_worker=lambda: _Done(),
        stop=lambda: eval_events.append("rollout.stop") or _Done(),
    )
    eval_runner.session_server = SimpleNamespace(
        worker_info_list=[object()],
        init_worker=lambda: _Done(),
        serve=lambda **kwargs: _Done(),
        execute_on=lambda rank: SimpleNamespace(
            wait_until_stopped=lambda: SimpleNamespace(
                wait=lambda: eval_events.append("serve.wait")
            )
        ),
        stop=lambda: eval_events.append("session_server.stop") or _Done(),
    )
    eval_runner.session_router = SimpleNamespace(
        stop=lambda: eval_events.append("session_router.stop") or _Done(),
    )
    eval_runner.env = SimpleNamespace(
        init_worker=lambda: _Fail("env init boom"),
        close_session_proxy=_forbid_close_proxy,
        shutdown=lambda: eval_events.append("env.shutdown"),
    )
    with pytest.raises(RuntimeError, match="env init boom"):
        eval_runner.init_workers()
    assert eval_events == [
        "session_server.stop",
        "serve.wait",
        "session_router.stop",
        "rollout.stop",
        "env.shutdown",
    ]
    assert eval_runner._session_stopped is True

    # (c) Standalone start_embodied_session_server self-rollback skips close_session_proxy
    # when env_init_handle.wait() fails before set_session_proxy().
    standalone_events: list[str] = []
    standalone_rollout = SimpleNamespace(
        stop=lambda: standalone_events.append("rollout.stop") or _Done()
    )
    standalone_server = SimpleNamespace(
        worker_info_list=[object()],
        serve=lambda **kwargs: _Done(),
        execute_on=lambda rank: SimpleNamespace(
            wait_until_stopped=lambda: SimpleNamespace(
                wait=lambda: standalone_events.append("serve.wait")
            )
        ),
        stop=lambda: standalone_events.append("session_server.stop") or _Done(),
    )
    standalone_router = SimpleNamespace(
        stop=lambda: standalone_events.append("session_router.stop") or _Done()
    )
    standalone_env = SimpleNamespace(close_session_proxy=_forbid_close_proxy)
    with pytest.raises(RuntimeError, match="standalone env init boom"):
        start_embodied_session_server(
            session_server=standalone_server,
            rollout_group=standalone_rollout,
            env_group=standalone_env,
            env_init_handle=_Fail("standalone env init boom"),
            req_channel=object(),
            resp_channel=object(),
            session_router=standalone_router,
        )
    assert standalone_events == [
        "session_server.stop",
        "serve.wait",
        "session_router.stop",
        "rollout.stop",
    ]

    # Late failure after env.set_session_proxy() closes the bound env proxy first
    # and tears down session server, router, rollout, and log worker once.
    teardown_events: list[str] = []
    runner._session_stopped = False
    runner._env_stopped = False
    runner._session_serve_handles = []
    runner.rollout = SimpleNamespace(
        worker_group_name="Rollout",
        init_worker=lambda: _Done(),
        get_server_url=lambda: _Done(["http://127.0.0.1:30000"]),
        stop=lambda: teardown_events.append("rollout.stop") or _Done(),
    )
    runner.session_server = SimpleNamespace(
        worker_group_name="SessionServer",
        worker_info_list=[object()],
        init_worker=lambda: _Done(),
        set_backend_endpoints=lambda **kwargs: _Done(),
        serve=lambda **kwargs: _Done(),
        execute_on=lambda rank: SimpleNamespace(
            wait_until_stopped=lambda: SimpleNamespace(
                wait=lambda: teardown_events.append("serve.wait")
            )
        ),
        get_proxy=lambda: object(),
        stop=lambda: teardown_events.append("session_server.stop") or _Done(),
    )
    runner.session_router = SimpleNamespace(
        worker_group_name="Router",
        stop=lambda: teardown_events.append("session_router.stop") or _Done(),
    )
    runner.env = SimpleNamespace(
        worker_group_name="Env",
        init_worker=lambda: _Done(),
        set_session_proxy=lambda proxy: _Done(),
        close_session_proxy=lambda: (
            teardown_events.append("env.close_session_proxy") or _Done()
        ),
        shutdown=lambda: teardown_events.append("env.shutdown"),
    )
    runner.actor = SimpleNamespace(
        worker_group_name="Actor",
        init_worker=lambda: _Fail("actor init boom"),
    )
    with pytest.raises(RuntimeError, match="actor init boom"):
        runner.init_workers()
    assert teardown_events == [
        "env.close_session_proxy",
        "session_server.stop",
        "serve.wait",
        "session_router.stop",
        "rollout.stop",
        "env.shutdown",
    ]
    assert runner._session_stopped is True
    assert runner._log_stopped is True


def test_http_server_has_no_embodied_pickle_routes_and_embodied_rejects_http():
    import pathlib

    http_server_src = (
        pathlib.Path(__file__).resolve().parents[2]
        / "rlinf/workers/rollout/session_server/http_server.py"
    ).read_text(encoding="utf-8")
    assert "/v1/embodied/" not in http_server_src
    assert "pickle" not in http_server_src

    http_proxy = HttpSessionProxy(
        [
            SessionEndpointSpec(
                rank=0,
                node_rank=0,
                transport="http",
                http_url="http://127.0.0.1:8030",
            )
        ]
    )
    with pytest.raises(NotImplementedError):
        asyncio.run(http_proxy.embodied_eval({"ids": torch.tensor([1])}))

    worker = SessionServerWorker.__new__(SessionServerWorker)
    worker.task_type = "embodied"
    worker._transport = "http"
    worker._embodied_entry = object()
    with pytest.raises(ValueError, match="transport='channel'"):
        asyncio.run(worker.serve())


def test_session_http_server_and_proxy_auto_upgrade_and_410():
    """SessionServer HTTPServer serves plain JSON and auto-upgrades HttpSessionProxy."""
    from rlinf.workers.rollout.session_server.agentic_entry import AgenticHttpResponse
    from rlinf.workers.rollout.session_server.http_server import build_http_server
    from rlinf.workers.rollout.session_server.proxy import SessionDiscardedError

    class _StubEntry:
        def __init__(self):
            self.calls: list[tuple[str, Any]] = []

        async def create_session(self, body):
            self.calls.append(("create", body))
            return AgenticHttpResponse(200, {"session_id": "sess-42"})

        async def generate(self, sid, body):
            self.calls.append(("generate", (sid, body)))
            if sid == "gone":
                return AgenticHttpResponse(410, {"error": "group discarded"})
            return AgenticHttpResponse(
                200, {"output_ids": [10, 11], "logprobs": [-0.1, -0.2]}
            )

        async def chat_completions(self, sid, body):
            return AgenticHttpResponse(200, {"id": f"chat-{sid}", "choices": []})

        async def close_session(self, sid, body):
            self.calls.append(("close", (sid, body)))
            return AgenticHttpResponse(200, {"status": "closed"})

        async def reward(self, sid, body):
            self.calls.append(("reward", (sid, body)))
            return AgenticHttpResponse(200, {"group_complete": True})

        async def abort(self, group_id, body):
            self.calls.append(("abort", (group_id, body)))
            return AgenticHttpResponse(200, {"status": "aborted"})

    async def _run():
        entry = _StubEntry()
        server = build_http_server(
            entry,
            server_index=3,
            host="127.0.0.1",
            port=0,
            keep_alive_s=60,
        )
        await server.start()
        proxy = HttpSessionProxy(
            [
                SessionEndpointSpec(
                    rank=0,
                    node_rank=0,
                    transport="http",
                    http_url=server.url,
                )
            ]
        )
        try:
            # Plain external HTTP JSON works on the same server.
            async with aiohttp.ClientSession() as raw_client:
                async with raw_client.get(f"{server.url}/health") as resp:
                    assert resp.status == 200
                    health = await resp.json()
                    assert health == {"status": "healthy", "server_index": 3}

            # HttpSessionProxy auto-upgrades to Connection across templated paths.
            sid = await proxy.create_session(
                group_id=7, traj_index=0, group_size=2, task_name="demo"
            )
            assert sid == "sess-42"
            assert proxy._clients[0].transport == "connection"

            gen = await proxy.generate(group_id=7, session_id=sid, input_ids=[1, 2, 3])
            assert gen["output_ids"] == [10, 11]

            with pytest.raises(SessionDiscardedError, match="group discarded"):
                await proxy.generate(group_id=7, session_id="gone", input_ids=[1])

            await proxy.close(group_id=7, session_id=sid, kept_lens={0: 2})
            assert await proxy.reward(group_id=7, session_id=sid, reward=1.0) is True
            await proxy.abort(group_id=7, reason="timeout")
            assert ("abort", (7, {"reason": "timeout"})) in entry.calls
        finally:
            await proxy.aclose()
            await server.close()

    asyncio.run(_run())


def test_channel_session_proxy_bounded_keys_stale_reply_and_resp_put_failure():
    from rlinf.workers.rollout.session_server.proxy import (
        EmbodiedInferRequest,
        EmbodiedInferResponse,
    )

    # LocalChannel is rejected up front.
    local_stub = SimpleNamespace(is_local=True, name=None)
    with pytest.raises(ValueError, match="LocalChannel"):
        ChannelSessionProxy(
            [
                SessionEndpointSpec(
                    rank=0,
                    node_rank=0,
                    transport="channel",
                    req_channel=local_stub,
                    resp_channel=_MemoryChannel(),
                )
            ]
        )

    async def _run():
        req_ch = _MemoryChannel()
        resp_ch = _MemoryChannel()
        proxy = ChannelSessionProxy(
            [
                SessionEndpointSpec(
                    rank=0,
                    node_rank=0,
                    transport="channel",
                    req_channel=req_ch,
                    resp_channel=resp_ch,
                    request_timeout_s=0.1,
                )
            ]
        )
        proxy.bind_caller(rank=2, node_rank=0)

        # Repeated sequential RPCs reuse one bounded caller key ("caller:2:0").
        seen_keys: list[str] = []

        async def _responder(count: int):
            for _ in range(count):
                req = await req_ch.get(key=0, async_op=True).async_wait()
                seen_keys.append(req.resp_key)
                await resp_ch.put(
                    EmbodiedInferResponse(
                        req_id=req.req_id, actions=torch.zeros((1, 2))
                    ),
                    key=req.resp_key,
                    async_op=True,
                ).async_wait()

        responder = asyncio.create_task(_responder(3))
        for _ in range(3):
            out = await proxy.embodied_eval({"ids": torch.tensor([1])})
            assert out.shape == (1, 2)
        await responder
        assert seen_keys == ["caller:2:0", "caller:2:0", "caller:2:0"]
        assert list(resp_ch._queues.keys()) == ["caller:2:0"]

        # Stale late reply on the reused bounded key is discarded; matching reply wins.
        await resp_ch.put(
            EmbodiedInferResponse(req_id="stale-old-id", actions=torch.ones((1, 2))),
            key="caller:2:0",
            async_op=True,
        ).async_wait()
        responder2 = asyncio.create_task(_responder(1))
        out2 = await proxy.embodied_eval({"ids": torch.tensor([1])})
        await responder2
        assert torch.equal(out2, torch.zeros((1, 2)))

        # Timeout invokes remove_key, retires the timed-out slot (so a delayed
        # async remove_key cannot collide with the next RPC's slot), and isolates
        # cleanup errors without masking TimeoutError.
        delayed_gate = asyncio.Event()
        delayed_awaited: list[str] = []

        def _delayed_remove_key(key="default_queue", async_op=False):
            resp_ch.removed_keys.append(key)
            assert async_op is True

            async def _async_wait():
                await delayed_gate.wait()
                resp_ch._queues.pop(key, None)
                delayed_awaited.append(key)
                return 0

            return SimpleNamespace(
                wait=lambda: 0,
                async_wait=_async_wait,
                done=lambda: delayed_gate.is_set(),
            )

        orig_remove_key = resp_ch.remove_key
        resp_ch.remove_key = _delayed_remove_key
        with pytest.raises(asyncio.TimeoutError):
            await proxy._rpc(
                EmbodiedInferRequest(
                    req_id="req-timeout", mode="eval", obs={"ids": torch.tensor([1])}
                )
            )
        assert resp_ch.removed_keys[-1] == "caller:2:0"
        # Drain the timed-out request from req_ch before running the next RPC.
        stale_req = await req_ch.get(key=0, async_op=True).async_wait()
        assert stale_req.req_id == "req-timeout"

        # Next RPC allocates a fresh slot ("caller:2:1") so releasing the delayed
        # remove_key("caller:2:0") mid-flight does not stall it.
        async def _responder_next():
            req = await req_ch.get(key=0, async_op=True).async_wait()
            seen_keys.append(req.resp_key)
            delayed_gate.set()
            await asyncio.sleep(0)
            await resp_ch.put(
                EmbodiedInferResponse(
                    req_id=req.req_id, actions=torch.full((1, 2), 3.0)
                ),
                key=req.resp_key,
                async_op=True,
            ).async_wait()

        responder_next = asyncio.create_task(_responder_next())
        out_next = await proxy.embodied_eval({"ids": torch.tensor([1])})
        await responder_next
        assert seen_keys[-1] == "caller:2:1"
        assert torch.equal(out_next, torch.full((1, 2), 3.0))

        # Failing remove_key during timeout cleanup does not mask TimeoutError.
        def _failing_remove_key(key="default_queue", async_op=False):
            resp_ch.removed_keys.append(key)
            raise RuntimeError("cleanup boom")

        resp_ch.remove_key = _failing_remove_key
        with pytest.raises(asyncio.TimeoutError):
            await proxy._rpc(
                EmbodiedInferRequest(
                    req_id="req-timeout-2", mode="eval", obs={"ids": torch.tensor([1])}
                )
            )
        assert resp_ch.removed_keys[-1] == "caller:2:1"
        resp_ch.remove_key = orig_remove_key

        # aclose() awaits both pending delayed remove_key handles and final cleanup.
        await proxy.aclose()
        assert "caller:2:0" in delayed_awaited
        assert resp_ch._queues == {}

        # Server-side resp_channel.put failure triggers _fail_serving().
        failing_resp = _MemoryChannel(fail_put=RuntimeError("resp channel dead"))
        worker = SessionServerWorker.__new__(SessionServerWorker)
        worker._server_index = 0
        worker._stopping = False
        worker._fatal_error = None
        worker._http_server = None
        worker._http_server_task = None
        worker._channel_server_task = None
        worker._resp_channel = failing_resp
        worker._embodied_entry = SimpleNamespace(
            handle_eval_request=lambda *a, **k: asyncio.sleep(0, result=torch.zeros(1))
        )
        worker.log_error = lambda msg: None
        with pytest.raises(RuntimeError, match="resp channel dead"):
            await worker._handle_channel_request(
                EmbodiedInferRequest(
                    req_id="r1",
                    resp_key="caller:0:0",
                    mode="eval",
                    obs={"ids": torch.tensor([1])},
                )
            )
        assert worker._fatal_error is not None
        assert "response channel put" in str(worker._fatal_error)

    asyncio.run(_run())


def test_embodied_session_server_stop_drains_inflight_and_eval_runner_shutdown():
    from aiohttp import web

    from rlinf.models.embodiment.sglang_adapter import (
        EndpointSpec,
        SGLangEmbodiedAdapter,
    )
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner

    class _SlowAdapter(SGLangEmbodiedAdapter):
        eval_endpoint = EndpointSpec("/v1/actions/generations", False, False)

        def encode_request(self, env_obs, mode="eval", context=None):
            del mode, context
            return {"ids": env_obs["ids"].tolist()}, {}

        def decode_response(self, response, state, mode="eval"):
            del state, mode
            return torch.tensor(response["actions"], dtype=torch.float32), {}

    async def run():
        request_started = asyncio.Event()
        release_request = asyncio.Event()
        events: list[str] = []

        async def _slow_handler(request):
            await request.json()
            request_started.set()
            await release_request.wait()
            return web.json_response({"actions": [[0.0]]})

        app = web.Application()
        app.router.add_post("/v1/actions/generations", _slow_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]

        cfg = OmegaConf.create(
            {"runner": {"task_type": "embodied_eval", "only_eval": True}, "rollout": {}}
        )
        worker = SessionServerWorker.__new__(SessionServerWorker)
        worker._cfg = cfg
        worker._server_index = 0
        worker.task_type = "embodied"
        worker._agentic_entry = None
        worker._only_eval = True
        worker._loaded_versions = []
        worker._router_client = None
        worker._backend_clients = []
        worker._next_backend_index = 0
        worker._payload_writer = None
        worker._disk_store = None
        worker._http_server = None
        worker._http_server_task = None
        worker._channel_server_task = None
        worker._active_tasks = set()
        worker._stopping = False
        worker._metrics = {
            "session_server/forward_count": 0,
            "session_server/forward_time_total_s": 0.0,
        }
        worker._embodied_entry = EmbodiedEntry(
            cfg,
            rank=0,
            select_backend_client=worker.select_backend_client,
            backend_client_count=lambda: len(worker._backend_clients),
            has_router=lambda: worker._router_client is not None,
            get_min_loaded_version=worker.min_loaded_version,
            record_forward=worker.record_forward,
            only_eval=True,
            http_timeout_s=10.0,
            http_max_retries=0,
            http_retry_backoff_s=0.0,
            max_concurrent_requests=2,
            adapter=_SlowAdapter(),
        )

        try:
            await worker.set_backend_endpoints(server_urls=[f"http://127.0.0.1:{port}"])

            orig_close = worker._close_backend_clients

            async def _recording_close():
                events.append("close_clients")
                await orig_close()

            worker._close_backend_clients = _recording_close

            async def _in_flight():
                try:
                    await worker._handle_embodied_eval({"ids": torch.tensor([1])})
                except asyncio.CancelledError:
                    events.append("predict_cancelled")
                    raise

            predict_task = asyncio.create_task(_in_flight())
            worker._active_tasks.add(predict_task)
            predict_task.add_done_callback(worker._active_tasks.discard)
            await request_started.wait()
            await worker.stop()
            assert predict_task.done()
            assert events == ["predict_cancelled", "close_clients"]
        finally:
            release_request.set()
            await runner.cleanup()

    asyncio.run(run())

    eval_events: list[str] = []

    class _Done:
        def wait(self):
            return None

    def _rec(name: str):
        def _stop():
            eval_events.append(name)
            return _Done()

        return SimpleNamespace(stop=_stop)

    eval_runner = EmbodiedEvalRunner.__new__(EmbodiedEvalRunner)
    eval_runner.env = SimpleNamespace(
        close_session_proxy=lambda: (
            eval_events.append("env.close_session_proxy") or _Done()
        ),
        shutdown=lambda: eval_events.append("env.shutdown"),
    )
    eval_runner.session_server = _rec("session_server.stop")
    eval_runner.session_router = _rec("session_router.stop")
    eval_runner.rollout = _rec("rollout.stop")
    eval_runner._session_stopped = False
    eval_runner._env_stopped = False
    eval_runner._session_serve_handles = []
    eval_runner.logger = SimpleNamespace(warning=lambda msg: None)
    eval_runner.metric_logger = SimpleNamespace(
        finish=lambda: eval_events.append("log.finish")
    )

    class _PendingEnv:
        def done(self):
            return False

        def wait(self):
            raise AssertionError("should not wait after session crash")

    class _CrashedServe:
        def done(self):
            return True

        def wait(self):
            raise RuntimeError("eval session server crashed")

    eval_runner._session_serve_handles = [_CrashedServe()]
    with pytest.raises(RuntimeError, match="eval session server crashed"):
        eval_runner._wait_with_session_server(_PendingEnv())

    eval_runner._session_serve_handles = [_Done()]
    eval_runner._finish_run()
    eval_runner._finish_run()
    assert eval_runner._session_serve_handles == []
    assert eval_events == [
        "env.close_session_proxy",
        "session_server.stop",
        "session_router.stop",
        "rollout.stop",
        "env.shutdown",
        "log.finish",
        "log.finish",
    ]


def test_launch_sglang_session_server_wraps_by_node_group_size(monkeypatch):
    from rlinf.workers.rollout.sglang.launcher import (
        launch_sglang_session_server,
    )

    groups = {
        "actor": SimpleNamespace(label="actor", node_ranks=[0, 1]),
        "rollout": SimpleNamespace(label="rollout", node_ranks=[2, 3]),
    }

    class _FakeCluster:
        def get_node_group(self, label=None):
            return groups.get(label)

        def get_node_info(self, rank):
            del rank
            return SimpleNamespace(
                num_accelerators=4, accelerator_type="NV_GPU", alive=True
            )

    captured: dict = {}

    class _FakeGroupBuilder:
        def launch(self, *, cluster, name, placement_strategy):
            captured["name"] = name
            captured["strategy"] = placement_strategy
            captured["placements"] = placement_strategy.get_placement(cluster)
            return SimpleNamespace(worker_group_name=name)

    monkeypatch.setattr(
        SessionServerWorker,
        "create_group",
        classmethod(lambda cls, cfg: _FakeGroupBuilder()),
    )

    cfg = OmegaConf.create(
        {
            "cluster": {"num_nodes": 4},
            "runner": {"task_type": "embodied"},
            "rollout": {"router": {"enable": False}},
            "session_server": {
                "num_servers": 4,
                "node_group": "rollout",
            },
        }
    )
    rollout_placement = SimpleNamespace(
        get_placement=lambda cluster: [
            SimpleNamespace(cluster_node_rank=2),
            SimpleNamespace(cluster_node_rank=3),
        ]
    )

    session_server, session_router = launch_sglang_session_server(
        cfg, _FakeCluster(), rollout_placement
    )
    assert session_server.worker_group_name == "SessionServer"
    assert session_router is None
    assert [p.cluster_node_rank for p in captured["placements"]] == [2, 2, 3, 3]

    # Unknown session_server.node_group raises ValueError naming the label.
    bad_group_cfg = OmegaConf.merge(
        cfg, {"session_server": {"node_group": "nonexistent_group"}}
    )
    with pytest.raises(ValueError, match="nonexistent_group"):
        launch_sglang_session_server(bad_group_cfg, _FakeCluster(), rollout_placement)


def test_launch_sglang_session_server_agentic_enables_router_by_default(monkeypatch):
    from rlinf.workers.rollout.sglang.launcher import (
        launch_sglang_session_server,
    )
    from rlinf.workers.rollout.sglang.router_worker import SGLangRouterWorker

    class _FakeCluster:
        def get_node_group(self, label=None):
            del label
            return SimpleNamespace(label="node", node_ranks=[0, 1, 2, 3])

        def get_node_info(self, rank):
            del rank
            return SimpleNamespace(
                num_accelerators=4, accelerator_type="NV_GPU", alive=True
            )

    launched: dict = {}

    class _FakeGroupBuilder:
        def __init__(self, kind):
            self._kind = kind

        def launch(self, *, cluster, name, placement_strategy):
            launched[self._kind] = {
                "name": name,
                "placements": placement_strategy.get_placement(cluster),
            }
            return SimpleNamespace(worker_group_name=name)

    monkeypatch.setattr(
        SessionServerWorker,
        "create_group",
        classmethod(lambda cls, cfg: _FakeGroupBuilder("session_server")),
    )
    captured_router_cfg: dict = {}

    def _capture_router_group(cls, config, router_cfg):
        del cls, config
        captured_router_cfg["router_cfg"] = router_cfg
        return _FakeGroupBuilder("router")

    monkeypatch.setattr(
        SGLangRouterWorker,
        "create_group",
        classmethod(_capture_router_group),
    )

    cfg = OmegaConf.create(
        {
            "cluster": {"num_nodes": 4},
            "runner": {"task_type": "reasoning"},
            "rollout": {
                "router": {
                    "policy": "cache_aware",
                    "request_timeout_secs": "${session_server.generate_timeout_s}",
                }
            },
            "session_server": {
                "enable": True,
                "num_servers": 3,
                "generate_timeout_s": 420,
            },
        }
    )
    rollout_placement = SimpleNamespace(
        get_placement=lambda cluster: [
            SimpleNamespace(cluster_node_rank=1),
            SimpleNamespace(cluster_node_rank=2),
        ]
    )

    session_server, session_router = launch_sglang_session_server(
        cfg, _FakeCluster(), rollout_placement
    )
    assert session_server.worker_group_name == "SessionServer"
    assert session_router is not None
    assert session_router.worker_group_name == "SessionServerRouter"
    assert captured_router_cfg["router_cfg"].request_timeout_secs == 420
    assert [p.cluster_node_rank for p in launched["session_server"]["placements"]] == [
        1,
        1,
        2,
    ]
    assert [p.cluster_node_rank for p in launched["router"]["placements"]] == [1]

    # Precondition checks run before mutating worker state, and stop() clears _http_server.
    async def _check_worker_lifecycle_and_http_retry():
        from rlinf.utils.http_client import InferenceHTTPClient

        worker = SessionServerWorker.__new__(SessionServerWorker)
        worker.task_type = "embodied"
        worker._embodied_entry = object()
        worker._agentic_entry = None
        worker._transport = "channel"
        worker._channel_server_task = None
        worker._http_server_task = None
        worker._http_server = None
        worker._payload_writer = None
        worker._disk_store = None
        worker._router_client = None
        worker._backend_clients = []
        worker._active_tasks = set()
        worker._stopping = False
        worker._fatal_error = None
        worker._serve_error = None
        worker._serve_ended = False
        worker.log_error = lambda msg: None
        with pytest.raises(ValueError, match="req_channel and resp_channel"):
            await worker.serve(actor_channel=_MemoryChannel())
        assert worker._payload_writer is None

        closed_http = False

        class _StubHttpServer:
            async def close(self):
                nonlocal closed_http
                closed_http = True

        worker._http_server = _StubHttpServer()
        await worker.stop()
        assert closed_http is True
        assert worker._http_server is None

        # Retryable 503 releases the single pooled connection before sleeping.
        from aiohttp import web

        attempts = 0
        events: list[str] = []
        sleeping = asyncio.Event()
        resume_retry = asyncio.Event()

        async def handle_flaky(request):
            nonlocal attempts
            del request
            attempts += 1
            if attempts == 1:
                events.append("server:503")
                return web.Response(status=503, text="busy")
            events.append("server:200")
            return web.json_response({"ok": True})

        async def handle_probe(request):
            del request
            events.append("server:probe")
            return web.json_response({"probe": True})

        app = web.Application()
        app.router.add_post("/test", handle_flaky)
        app.router.add_post("/probe", handle_probe)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]

        orig_sleep = asyncio.sleep
        retry_task: asyncio.Task | None = None

        async def _pause_retry(delay, result=None):
            if asyncio.current_task() is not retry_task:
                return await orig_sleep(delay, result)
            events.append(f"sleep:{delay}")
            sleeping.set()
            await resume_retry.wait()
            await orig_sleep(0)
            return result

        monkeypatch.setattr(asyncio, "sleep", _pause_retry)
        try:
            async with InferenceHTTPClient(
                f"http://127.0.0.1:{port}", max_connections=1
            ) as client:
                retry_task = asyncio.create_task(
                    client.async_post("/test", {}, max_retries=1, retry_backoff_s=0.1)
                )
                await asyncio.wait_for(sleeping.wait(), timeout=5.0)
                # With max_connections=1, /probe only succeeds if the 503
                # response released its connection before retry backoff sleep.
                probe_result = await asyncio.wait_for(
                    client.async_post("/probe", {}), timeout=5.0
                )
                assert probe_result == {"probe": True}
                resume_retry.set()
                result = await asyncio.wait_for(retry_task, timeout=5.0)
                assert result == {"ok": True}
                assert events == [
                    "server:503",
                    "sleep:0.1",
                    "server:probe",
                    "server:200",
                ]
        finally:
            monkeypatch.setattr(asyncio, "sleep", orig_sleep)
            await runner.cleanup()

    asyncio.run(_check_worker_lifecycle_and_http_retry())


def test_embodied_session_server_single_env_non_grouped_pins_by_rank():
    from aiohttp import web

    from rlinf.models.embodiment.sglang_adapter import (
        EndpointSpec,
        SGLangEmbodiedAdapter,
    )

    class _NonGroupedAdapter(SGLangEmbodiedAdapter):
        eval_endpoint = EndpointSpec("/v1/actions/generations", False, False)

        def encode_request(self, env_obs, mode="eval", context=None):
            del mode, context
            return {"ids": env_obs["ids"].tolist()}, {}

        def decode_response(self, response, state, mode="eval"):
            del state, mode
            return torch.tensor(response["actions"], dtype=torch.float32), {}

    async def run():
        runners = []
        urls = []
        for server_id in range(2):

            async def _handler(request, sid=server_id):
                body = await request.json()
                return web.json_response(
                    {"actions": [[float(item), float(sid)] for item in body["ids"]]}
                )

            app = web.Application()
            app.router.add_post("/v1/actions/generations", _handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            runners.append(runner)
            urls.append(f"http://127.0.0.1:{runner.addresses[0][1]}")

        cfg = OmegaConf.create(
            {"runner": {"task_type": "embodied_eval", "only_eval": True}, "rollout": {}}
        )
        workers = []
        entries = []
        try:
            for rank in range(2):
                worker = SessionServerWorker.__new__(SessionServerWorker)
                worker._cfg = cfg
                worker._server_index = rank
                worker.task_type = "embodied"
                worker._agentic_entry = None
                worker._only_eval = True
                worker._loaded_versions = []
                worker._router_client = None
                worker._backend_clients = []
                worker._next_backend_index = 0
                worker._payload_writer = None
                worker._disk_store = None
                worker._http_server = None
                worker._http_server_task = None
                worker._channel_server_task = None
                worker._active_tasks = set()
                worker._stopping = False
                worker._metrics = {
                    "session_server/forward_count": 0,
                    "session_server/forward_time_total_s": 0.0,
                }
                entry = EmbodiedEntry(
                    cfg,
                    rank=rank,
                    select_backend_client=worker.select_backend_client,
                    backend_client_count=lambda: len(worker._backend_clients),
                    has_router=lambda: worker._router_client is not None,
                    get_min_loaded_version=worker.min_loaded_version,
                    record_forward=worker.record_forward,
                    only_eval=True,
                    http_timeout_s=10.0,
                    http_max_retries=0,
                    http_retry_backoff_s=0.0,
                    max_concurrent_requests=2,
                    adapter=_NonGroupedAdapter(),
                )
                worker._embodied_entry = entry
                await worker.set_backend_endpoints(server_urls=urls)
                workers.append(worker)
                entries.append(entry)

            obs = {"ids": torch.tensor([7])}
            act0, _ = await entries[0].predict(obs, mode="eval")
            act1, _ = await entries[1].predict(obs, mode="eval")
            assert act0.tolist() == [[7.0, 0.0]]
            assert act1.tolist() == [[7.0, 1.0]]
        finally:
            for worker in workers:
                await worker.stop()
            for runner in runners:
                await runner.cleanup()

    asyncio.run(run())


def test_env_worker_cooperative_stop_cancels_inflight_proxy_eval_and_commits():
    import contextlib

    pytest.importorskip("gymnasium")

    from rlinf.data.schema.embodied_types import EnvOutput, PolicyInput
    from rlinf.envs.layout import EnvAssignment
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.workers.env.env_worker import EnvWorker

    async def _run():
        cfg = OmegaConf.create(
            {
                "env": {
                    "eval": {
                        "total_num_envs": 1,
                        "max_steps_per_rollout_epoch": 4,
                        "auto_reset": True,
                        "early_stop_on_done": False,
                    },
                },
                "rollout": {"group_name": "RolloutGroup", "pipeline_stage_num": 1},
            }
        )
        worker = EnvWorker.__new__(EnvWorker)
        worker.cfg = cfg
        worker._rank = 0
        worker._cluster_node_rank = 0
        worker._world_size = 1
        worker._group_name = "EnvGroup"
        worker._accelerator_type = AcceleratorType.NO_ACCEL
        worker._timer_metrics = {}
        worker.worker_timer = lambda *a, **k: contextlib.nullcontext()
        worker.log_info = lambda msg: None
        worker.should_stop = False
        worker._interact_task = None
        worker._interact_future = None
        worker._eval_future = None
        worker._pending_proxy_tasks = {}
        worker._pending_proxy_commits = []
        worker._active_proxy_eval_tasks = {}
        worker.stage_num = 1
        worker.eval_rollout_epoch = 1
        worker.n_eval_chunk_steps = 1
        worker.model_cfg = OmegaConf.create({"num_action_chunks": 4})
        worker.eval_num_envs_per_stage = 1
        worker.eval_enable_offload = False
        worker.eval_prev_done = [torch.zeros(1, dtype=torch.bool)]
        worker.obs_compression_cfg = None
        worker.eval_assignment = EnvAssignment(
            name=None, cfg=cfg.env.eval, rank=0, world_size=1
        )
        worker._build_rollout_input_data = lambda batch: batch

        eval_started = asyncio.Event()
        eval_cancelled = False
        closed_envs: list[str] = []

        class _HangingProxy:
            async def embodied_eval(self, obs, *, stage_id=0, reset=False):
                nonlocal eval_cancelled
                del obs, stage_id, reset
                eval_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    eval_cancelled = True
                    raise

            async def aclose(self):
                return None

        class _CoopEnv:
            supports_cooperative_stop = True

            def reset(self):
                return {"state": torch.zeros(1, 2)}, {}

            def request_stop(self):
                return None

            def close(self):
                closed_envs.append("closed")

        worker._session_proxy = _HangingProxy()
        worker.eval_env_list = [_CoopEnv()]

        eval_task = asyncio.create_task(worker.evaluate())
        await eval_started.wait()
        await worker.close_eval_envs()
        assert await eval_task == {}
        assert eval_cancelled is True
        assert closed_envs == ["closed"]

        # close_session_proxy cancels any running _eval_future.
        stuck = asyncio.create_task(asyncio.sleep(60))
        worker._eval_future = stuck
        await worker.close_session_proxy()
        assert stuck.cancelled()
        assert worker._eval_future is None

        # _run_interact_once cancels sibling commits when one commit raises.
        sibling_cancelled = False
        sibling_started = asyncio.Event()

        async def _sibling_commit():
            nonlocal sibling_cancelled
            sibling_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                sibling_cancelled = True
                raise

        async def _failing_commit():
            await sibling_started.wait()
            raise RuntimeError("commit failed")

        worker._session_proxy = _HangingProxy()
        worker.rollout_epoch = 1
        worker.n_train_chunk_steps = 0
        worker.stage_num = 1
        worker.env_list = [SimpleNamespace()]
        worker.train_assignment = EnvAssignment(
            name=None,
            cfg=OmegaConf.create({"auto_reset": True, "ignore_terminations": False}),
            rank=0,
            world_size=1,
        )
        worker._prefetched_train_bootstrap = [EnvOutput(obs={"state": torch.zeros(1)})]
        worker._train_policy_obs = lambda out, obs: obs
        worker._build_policy_input = lambda out: PolicyInput(obs=out.obs)
        worker._supplied_actions = {}
        worker._trajectory_step = 0
        worker.enable_online_lerobot = False
        worker._send_train_bootstrap = lambda *a, **k: None
        worker.store_last_obs_and_intervened_info = lambda outs: None
        worker.finish_rollout = lambda mode="train": None
        worker._pending_proxy_commits = [
            asyncio.create_task(_sibling_commit()),
            asyncio.create_task(_failing_commit()),
        ]
        with pytest.raises(RuntimeError, match="commit failed"):
            await worker._run_interact_once(None, None, None, cooperative_yield=False)
        assert sibling_cancelled is True
        assert worker._pending_proxy_commits == []

        # _recv_actions keeps stage_num==1 RPC registered in _pending_proxy_tasks
        # until await completes, so close_session_proxy() can cancel it.
        train_rpc_started = asyncio.Event()
        train_rpc_cancelled = False

        async def _hanging_train_rpc():
            nonlocal train_rpc_cancelled
            train_rpc_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                train_rpc_cancelled = True
                raise

        worker._session_proxy = _HangingProxy()
        worker.stage_num = 1
        worker._pending_proxy_tasks = {
            ("train", 0): asyncio.create_task(_hanging_train_rpc())
        }
        recv_task = asyncio.create_task(
            worker._recv_actions(None, stage_id=0, mode="train")
        )
        await train_rpc_started.wait()
        assert ("train", 0) in worker._pending_proxy_tasks
        await worker.close_session_proxy()
        with pytest.raises(asyncio.CancelledError):
            await recv_task
        assert train_rpc_cancelled is True
        assert worker._pending_proxy_tasks == {}

        # _evaluate_with_proxy returns {} on cooperative KeyboardInterrupt (e.g.
        # ARX5StopRequested) and re-checks should_stop after env_evaluate_step.
        class _StopInterrupt(KeyboardInterrupt):
            pass

        class _InterruptResetEnv:
            supports_cooperative_stop = True

            def reset(self):
                worker.should_stop = True
                raise _StopInterrupt("operator stop")

        worker.should_stop = False
        worker.eval_rollout_epoch = 1
        worker.n_eval_chunk_steps = 2
        worker._session_proxy = _HangingProxy()
        worker.eval_env_list = [_InterruptResetEnv()]
        assert await worker.evaluate() == {}

        eval_rpc_calls = 0
        finish_rollout_calls = 0

        class _StepStopProxy:
            async def embodied_eval(self, obs, *, stage_id=0, reset=False):
                nonlocal eval_rpc_calls
                del obs, stage_id, reset
                eval_rpc_calls += 1
                return torch.zeros((1, 4))

            async def aclose(self):
                return None

        class _StepStopEnv:
            supports_cooperative_stop = True

            def reset(self):
                return {"state": torch.zeros(1, 2)}, {}

            def chunk_step(self, actions):
                del actions
                worker.should_stop = True
                return (
                    {"state": torch.zeros(1, 2)},
                    torch.zeros(1),
                    torch.zeros(1, dtype=torch.bool),
                    torch.zeros(1, dtype=torch.bool),
                    {},
                )

        def _step_and_stop(raw_actions, stage_id):
            del raw_actions, stage_id
            worker.should_stop = True
            return (
                EnvOutput(obs={"state": torch.zeros(1, 2)}),
                {},
            )

        def _count_finish_rollout(mode="train"):
            nonlocal finish_rollout_calls
            del mode
            finish_rollout_calls += 1

        worker.should_stop = False
        worker.eval_rollout_epoch = 1
        worker.n_eval_chunk_steps = 2
        worker._session_proxy = _StepStopProxy()
        worker.eval_env_list = [_StepStopEnv()]
        worker.env_evaluate_step = _step_and_stop
        worker.finish_rollout = _count_finish_rollout
        assert await worker.evaluate() == {}
        assert eval_rpc_calls == 1
        assert finish_rollout_calls == 0

        # close_session_proxy cancels an active interact() suspended in a non-RPC
        # await (_maybe_wait_env_delay) before clearing _session_proxy.
        delay_entered = asyncio.Event()
        delay_release = asyncio.Event()

        async def _blocking_delay(stage_id):
            del stage_id
            delay_entered.set()
            await delay_release.wait()

        def _forbid_channel_fallback(*args, **kwargs):
            raise AssertionError("interact() fell back to legacy channel after close")

        worker.rollout_epoch = 1
        worker.n_train_chunk_steps = 1
        worker.stage_num = 1
        worker.train_enable_offload = False
        worker._session_proxy = _HangingProxy()
        worker._prefetched_train_bootstrap = [EnvOutput(obs={"state": torch.zeros(1)})]
        worker._build_env_transition = lambda out: SimpleNamespace()
        worker._maybe_wait_env_delay = _blocking_delay
        worker.recv_from = _forbid_channel_fallback
        worker._publish_step = _forbid_channel_fallback
        worker._send_train_bootstrap = lambda *a, **k: None
        worker._pending_proxy_tasks = {}
        worker._pending_proxy_commits = []

        interact_task = asyncio.create_task(worker.interact(None, None, None))
        await asyncio.wait_for(delay_entered.wait(), timeout=1.0)
        assert worker._interact_future is not None
        await worker.close_session_proxy()
        delay_release.set()
        with pytest.raises(asyncio.CancelledError):
            await interact_task
        assert worker._interact_future is None
        assert worker._session_proxy is None

    asyncio.run(_run())


def test_agentic_session_server_rejects_max_concurrent_requests():
    from omegaconf import OmegaConf

    from rlinf.config import validate_session_server_cfg

    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning", "async_mode": True},
            "actor": {"training_backend": "fsdp"},
            "rollout": {
                "rollout_backend": "sglang",
                "sglang": {"backend_type": "server"},
                "pause_mode": "retract",
            },
            "agentloop": {"agentic_tokenizer": "default"},
            "session_server": {
                "enable": True,
                "max_concurrent_requests": 4,
            },
        }
    )
    with pytest.raises(ValueError, match="only used by embodied SGLang tasks"):
        validate_session_server_cfg(cfg)


def test_embodied_entry_bounds_concurrency_across_concurrent_predict_calls():
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.sglang_adapter import (
        EndpointSpec,
        SGLangEmbodiedAdapter,
    )
    from rlinf.workers.rollout.session_server.embodied_entry import EmbodiedEntry

    class _Adapter(SGLangEmbodiedAdapter):
        eval_endpoint = EndpointSpec(path="/v1/actions/generations")

        def encode_request(self, env_obs, mode="eval", context=None):
            del mode, context
            return {"obs": env_obs["state"].tolist()}, None

        def decode_response(self, response, state, mode="eval"):
            del state, mode
            return torch.tensor(response["actions"], dtype=torch.float32), {}

    active_http = 0
    peak_http = 0

    class _Client:
        async def async_post(self, path, payload, **kwargs):
            nonlocal active_http, peak_http
            del path, kwargs
            active_http += 1
            peak_http = max(peak_http, active_http)
            try:
                await asyncio.sleep(0.02)
                return {"actions": [[0.0] for _ in payload["obs"]]}
            finally:
                active_http -= 1

    client = _Client()
    cfg = OmegaConf.create({"rollout": {}})
    entry = EmbodiedEntry(
        cfg,
        rank=0,
        select_backend_client=lambda _idx: client,
        backend_client_count=lambda: 1,
        has_router=lambda: False,
        get_min_loaded_version=lambda: 1,
        record_forward=lambda _dt, _cnt: None,
        only_eval=True,
        max_concurrent_requests=2,
        adapter=_Adapter(),
    )

    async def _run():
        obs = {"state": torch.zeros(1, 2)}
        await asyncio.gather(*(entry.predict(obs, mode="eval") for _ in range(6)))

    asyncio.run(_run())
    assert peak_http == 2


def test_env_worker_eval_proxy_per_env_reset_and_early_stop_with_auto_reset():
    import contextlib

    pytest.importorskip("gymnasium")

    from omegaconf import OmegaConf

    from rlinf.data.schema.embodied_types import EnvOutput, EnvTransition
    from rlinf.envs.layout import EnvAssignment
    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.workers.env.env_worker import EnvWorker

    async def _run():
        cfg = OmegaConf.create(
            {
                "env": {
                    "group_name": "EnvGroup",
                    "eval": {
                        "total_num_envs": 2,
                        "max_steps_per_rollout_epoch": 8,
                        "auto_reset": True,
                        "early_stop_on_done": True,
                    },
                },
                "rollout": {"group_name": "RolloutGroup", "pipeline_stage_num": 1},
            }
        )
        worker = EnvWorker.__new__(EnvWorker)
        worker.cfg = cfg
        worker._rank = 0
        worker._cluster_node_rank = 0
        worker._world_size = 1
        worker._group_name = "EnvGroup"
        worker._accelerator_type = AcceleratorType.NO_ACCEL
        worker._timer_metrics = {}
        worker.worker_timer = lambda *a, **k: contextlib.nullcontext()
        worker.log_info = lambda msg: None
        worker.should_stop = False
        worker._interact_task = None
        worker._interact_future = None
        worker._eval_future = None
        worker._pending_proxy_tasks = {}
        worker._pending_proxy_commits = []
        worker._active_proxy_eval_tasks = {}
        worker.stage_num = 1
        worker.eval_rollout_epoch = 2
        worker.n_eval_chunk_steps = 2
        worker.model_cfg = OmegaConf.create({"num_action_chunks": 4})
        worker.eval_num_envs_per_stage = 2
        worker.eval_enable_offload = False
        worker.eval_prev_done = [torch.zeros(2, dtype=torch.bool)]
        worker.obs_compression_cfg = None
        worker.eval_assignment = EnvAssignment(
            name=None, cfg=cfg.env.eval, rank=0, world_size=1
        )
        worker._build_rollout_input_data = lambda batch: batch
        worker._consume_action_payload = lambda payload, _env: payload
        worker.finish_rollout = lambda mode="eval": None

        recorded_resets: list[bool | list[bool]] = []
        reset_calls = 0

        class _Proxy:
            async def embodied_eval(self, obs, *, stage_id=0, reset=False):
                del obs, stage_id
                recorded_resets.append(reset)
                return torch.zeros(2, 4, 7)

            async def aclose(self):
                return None

        class _Env:
            supports_cooperative_stop = False

            def reset(self):
                nonlocal reset_calls
                reset_calls += 1
                return {"state": torch.zeros(2, 2)}, {}

        step_idx = 0

        def _eval_step(_actions, _stage_id):
            nonlocal step_idx
            step_idx += 1
            if step_idx == 1:
                # Epoch 0 step 0: env 0 done, env 1 still running -> triggers early_stop_on_done
                dones = torch.tensor([[True], [False]])
                return (
                    EnvOutput(
                        obs={"state": torch.zeros(2, 2)},
                        final_obs={"state": torch.zeros(2, 2)},
                        transition=EnvTransition(dones=dones),
                    ),
                    {},
                )
            if step_idx == 2:
                # Epoch 1 step 0: neither env done -> submits step 1 with [False, False]
                dones = torch.tensor([[False], [False]])
                return (
                    EnvOutput(
                        obs={"state": torch.zeros(2, 2)},
                        transition=EnvTransition(dones=dones),
                    ),
                    {},
                )
            # Epoch 1 step 1: env 1 done
            dones = torch.tensor([[False], [True]])
            return (
                EnvOutput(
                    obs={"state": torch.zeros(2, 2)},
                    final_obs={"state": torch.zeros(2, 2)},
                    transition=EnvTransition(dones=dones),
                ),
                {},
            )

        worker._session_proxy = _Proxy()
        worker.eval_env_list = [_Env()]
        worker.env_evaluate_step = _eval_step

        await worker.evaluate()
        assert reset_calls == 2
        assert recorded_resets == [True, True, False]

        # When early_stop_on_done=False and only one env finishes, emit a per-env mask.
        recorded_resets.clear()
        step_idx = 0
        cfg.env.eval.early_stop_on_done = False
        worker.eval_rollout_epoch = 1
        worker.n_eval_chunk_steps = 2
        await worker.evaluate()
        assert recorded_resets == [True, [True, False]]

    asyncio.run(_run())


def test_session_server_cfg_bounds_decoupled_mode_and_task_types():
    from rlinf.config import resolve_session_task_type, validate_session_server_cfg
    from rlinf.workers.rollout.utils import get_rollout_backend_worker

    assert (
        resolve_session_task_type(
            OmegaConf.create({"runner": {"task_type": "coding_online_rl"}})
        )
        == "agentic"
    )
    with pytest.raises(ValueError, match="Unsupported session server task_type"):
        resolve_session_task_type(
            OmegaConf.create({"runner": {"task_type": "agentic"}})
        )

    base_embodied = {
        "runner": {
            "task_type": "embodied_eval",
            "only_eval": True,
            "enable_decoupled_mode": False,
        },
        "rollout": {
            "rollout_backend": "sglang",
            "sglang": {"serving_mode": "embodied", "backend_type": "server"},
            "router": {"enable": False},
        },
        "session_server": {
            "enable": True,
            "transport": "channel",
            "generate_timeout_s": 60.0,
            "payload_put_timeout_s": 30.0,
            "max_pending_payload_bytes": 1024,
            "http_max_retries": 0,
            "http_retry_backoff_s": 0.0,
            "engine_keep_alive_s": 10,
        },
    }
    validate_session_server_cfg(OmegaConf.create(base_embodied))

    decoupled_cfg = OmegaConf.create(base_embodied)
    decoupled_cfg.runner.enable_decoupled_mode = True
    with pytest.raises(ValueError, match="enable_decoupled_mode=False"):
        validate_session_server_cfg(decoupled_cfg)

    for key, bad_value, match in (
        ("payload_shards", 0, "payload_shards"),
        ("http_max_retries", -1, "http_max_retries"),
        ("http_retry_backoff_s", -0.5, "http_retry_backoff_s"),
        ("generate_timeout_s", 0.0, "generate_timeout_s"),
        ("payload_put_timeout_s", -1.0, "payload_put_timeout_s"),
        ("max_pending_payload_bytes", 0, "max_pending_payload_bytes"),
    ):
        bad_cfg = OmegaConf.create(base_embodied)
        bad_cfg.session_server[key] = bad_value
        with pytest.raises(ValueError, match=match):
            validate_session_server_cfg(bad_cfg)

    # Fractional float in integer field must raise instead of truncating.
    frac_cfg = OmegaConf.create(base_embodied)
    frac_cfg.session_server.http_max_retries = 1.9
    with pytest.raises(ValueError, match="http_max_retries"):
        validate_session_server_cfg(frac_cfg)

    # router pool_idle_timeout_secs must be finite and >= 0.
    for bad_idle in (float("nan"), -5.0):
        router_cfg = OmegaConf.create(base_embodied)
        router_cfg.rollout.router = {
            "enable": True,
            "type": "sglang",
            "request_timeout_secs": 120.0,
            "pool_idle_timeout_secs": bad_idle,
        }
        with pytest.raises(ValueError, match="pool_idle_timeout_secs"):
            validate_session_server_cfg(router_cfg)

    # per_task must be a mapping of mappings and writes back coerced timeout float.
    bad_per_task = OmegaConf.create(base_embodied)
    bad_per_task.session_server.per_task = {"task_a": 123}
    with pytest.raises(ValueError, match="session_server.per_task.task_a"):
        validate_session_server_cfg(bad_per_task)

    good_per_task = OmegaConf.create(base_embodied)
    good_per_task.session_server.per_task = {"task_a": {"generate_timeout_s": "45.5"}}
    validated = validate_session_server_cfg(good_per_task)
    assert validated.session_server.per_task.task_a.generate_timeout_s == 45.5
    assert isinstance(
        validated.session_server.per_task.task_a.generate_timeout_s, float
    )

    # Explicit null subsections must not raise AttributeError.
    worker_cls = get_rollout_backend_worker(
        OmegaConf.create(
            {
                "runner": {"task_type": "embodied_eval", "rtc": None},
                "rollout": {"rollout_backend": "huggingface"},
                "algorithm": None,
            }
        )
    )
    assert worker_cls.__name__ == "MultiStepRolloutWorker"


def test_embodied_entry_direct_sharding_uses_all_backends_on_uneven_batch():
    from rlinf.models.embodiment.sglang_adapter import (
        EndpointSpec,
        SGLangEmbodiedAdapter,
    )

    class _Adapter(SGLangEmbodiedAdapter):
        eval_endpoint = EndpointSpec(path="/v1/actions/generations")

        def __init__(self, cfg, rank):
            del cfg, rank

        def encode_request(self, env_obs, mode="eval", context=None):
            del mode, context
            return {"ids": env_obs["ids"].tolist()}, len(env_obs["ids"])

        def decode_response(self, response, state, mode="eval"):
            del state, mode
            return torch.tensor(response["ids"], dtype=torch.float32).unsqueeze(-1), {}

    class _Client:
        def __init__(self, idx):
            self.idx = idx
            self.batches: list[list[int]] = []

        async def async_post(self, path, payload, **kwargs):
            del path, kwargs
            self.batches.append(list(payload["ids"]))
            return {"ids": payload["ids"]}

    clients = [_Client(i) for i in range(4)]
    recorded_counts: list[int] = []
    cfg = OmegaConf.create(
        {
            "rollout": {
                "model": {"model_type": "demo"},
                "router": {"enable": False},
            },
            "session_server": {
                "generate_timeout_s": 30.0,
                "http_max_retries": 0,
                "http_retry_backoff_s": 0.0,
            },
        }
    )
    entry = EmbodiedEntry(
        cfg,
        rank=0,
        select_backend_client=lambda idx=None: clients[0 if idx is None else idx % 4],
        backend_client_count=lambda: len(clients),
        has_router=lambda: False,
        get_min_loaded_version=lambda: 0,
        record_forward=lambda _elapsed, count: recorded_counts.append(count),
        only_eval=True,
        adapter=_Adapter(cfg, 0),
    )

    actions, _ = asyncio.run(
        entry.predict({"ids": torch.arange(5)}, mode="eval", caller_rank=0)
    )
    assert actions.squeeze(-1).tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert [len(c.batches[0]) for c in clients] == [2, 1, 1, 1]
    assert recorded_counts == [4]


def test_session_server_topk_logprobs_extraction_and_config():
    from rlinf.workers.rollout.session_server.payload import (
        PayloadPart,
        _estimate_part_bytes,
        extract_topk_logprobs,
    )

    # Tuple and dict SGLang formats both parse cleanly and slice to topk.
    meta_tuple = {
        "output_token_logprobs": [(-0.2, 7, "a"), (-0.5, 9, "b")],
        "output_top_logprobs": [
            [(-0.2, 7, "a"), (-1.4, 2, "c"), (-2.5, 3, "d")],
            [(-0.5, 9, "b"), (-1.1, 4, "e"), (-2.9, 5, "f")],
        ],
    }
    lps, tids, tlps = extract_topk_logprobs(meta_tuple, [7, 9], topk=2)
    assert lps == pytest.approx([-0.2, -0.5])
    assert tids == [[7, 2], [9, 4]]
    assert tlps == [pytest.approx([-0.2, -1.4]), pytest.approx([-0.5, -1.1])]

    meta_dict = {
        "output_token_logprobs": [{"logprob": -0.3}],
        "output_top_logprobs": [
            [{"logprob": -0.3, "token_id": 11}, {"logprob": -1.7, "token_id": 12}]
        ],
    }
    lps_d, tids_d, tlps_d = extract_topk_logprobs(meta_dict, [11], topk=2)
    assert lps_d == pytest.approx([-0.3])
    assert tids_d == [[11, 12]]
    assert tlps_d == [pytest.approx([-0.3, -1.7])]

    # topk <= 0 disables top-K extraction; empty output returns empty lists.
    assert extract_topk_logprobs(meta_tuple, [7, 9], topk=0) == (
        pytest.approx([-0.2, -0.5]),
        None,
        None,
    )
    assert extract_topk_logprobs({}, [], topk=2) == (None, [], [])
    assert extract_topk_logprobs({"output_token_logprobs": []}, [], 2) == ([], [], [])
    with pytest.raises(ValueError, match="got 1, expected 0"):
        extract_topk_logprobs({"output_token_logprobs": [(-0.1, 99)]}, [], 0)
    with pytest.raises(ValueError, match="output_token_logprobs.*dict"):
        extract_topk_logprobs({"output_token_logprobs": {}}, [], 0)
    with pytest.raises(ValueError, match="output_token_logprobs"):
        extract_topk_logprobs(meta_tuple, [9, 7], topk=2)

    # Missing, short, or malformed entries raise ValueError.
    with pytest.raises(ValueError, match="output_top_logprobs"):
        extract_topk_logprobs({}, [7], topk=2)
    with pytest.raises(ValueError, match="expected 2"):
        extract_topk_logprobs({"output_top_logprobs": [[(-0.2, 7)]]}, [7], topk=2)
    with pytest.raises(ValueError, match="Malformed"):
        extract_topk_logprobs(
            {"output_top_logprobs": [[(None, 7), (-1.0, 2)]]}, [7], topk=2
        )

    for invalid in (float("nan"), float("inf"), float("-inf"), 0.2, -1e100):
        with pytest.raises(ValueError, match="output_top_logprobs"):
            extract_topk_logprobs({"output_top_logprobs": [[(invalid, 7)]]}, [7], 1)
    with pytest.raises(ValueError, match="output_top_logprobs"):
        extract_topk_logprobs({"output_top_logprobs": [[(-0.2, 7)]]}, [], 1)
    # Masked top-K alternatives can legitimately have zero probability.
    masked = {"output_top_logprobs": [[(-0.1, 7), (float("-inf"), 8)]]}
    assert extract_topk_logprobs(masked, [7], 2)[2] == [[-0.1, float("-inf")]]

    # Byte accounting includes topk_ids and topk_logprobs.
    base_part = PayloadPart(
        group_id=0,
        traj_index=0,
        turn_index=0,
        input_ids=[1, 2],
        output_ids=[7, 9],
        logprobs=None,
        version_start=0,
        weight_version=0,
        finish_reason={"type": "stop"},
    )
    topk_part = PayloadPart(
        group_id=0,
        traj_index=0,
        turn_index=0,
        input_ids=[1, 2],
        output_ids=[7, 9],
        logprobs=None,
        version_start=0,
        weight_version=0,
        finish_reason={"type": "stop"},
        topk_ids=tids,
        topk_logprobs=tlps,
    )
    assert _estimate_part_bytes(topk_part) == _estimate_part_bytes(base_part) + 64

    # validate_session_server_cfg defaults, coerces, and rejects invalid topk_log_probs.
    embodied_cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied"},
            "rollout": {
                "rollout_backend": "sglang",
                "sglang": {"backend_type": "server", "serving_mode": "embodied"},
                "router": {"enable": False},
            },
            "session_server": {"enable": True, "transport": "channel"},
        }
    )
    validated = validate_session_server_cfg(OmegaConf.create(embodied_cfg))
    assert validated.session_server.topk_log_probs == 0

    neg_cfg = OmegaConf.create(embodied_cfg)
    neg_cfg.session_server.topk_log_probs = -1
    with pytest.raises(ValueError, match="topk_log_probs must be >= 0"):
        validate_session_server_cfg(neg_cfg)

    bool_cfg = OmegaConf.create(embodied_cfg)
    bool_cfg.session_server.topk_log_probs = True
    with pytest.raises(ValueError, match="must be an integer"):
        validate_session_server_cfg(bool_cfg)

    embodied_topk_cfg = OmegaConf.create(embodied_cfg)
    embodied_topk_cfg.session_server.topk_log_probs = 4
    with pytest.raises(ValueError, match="only supported for agentic"):
        validate_session_server_cfg(embodied_topk_cfg)


def test_agentic_entry_topk_logprobs_end_to_end_to_score_centering():
    from rlinf.algorithms.losses import compute_reinforce_score_centering_loss
    from rlinf.algorithms.score_centering import (
        build_score_centering_kwargs,
        gather_train_head_logprobs,
    )
    from rlinf.workers.rollout.session_server.assembly import receive_rollout_result
    from rlinf.workers.rollout.session_server.payload import (
        PayloadCollector,
        PayloadPart,
        PayloadWriter,
        payload_locator_for,
    )

    class _FakeWork:
        async def async_wait(self):
            return None

    class _MemPayloadChannel:
        def __init__(self, name: str):
            self.name = name
            self._collector = PayloadCollector()
            self._emitted: dict[Any, Any] = {}

        def put(self, item, weight=0, key=DEFAULT_KEY, async_op=False):
            del weight, async_op
            for out_key, payload in self._collector.collect(item, key):
                self._emitted[out_key] = payload
            return _FakeWork()

        def get(self, key=DEFAULT_KEY):
            return self._emitted[key]

        def remove_key(self, key=DEFAULT_KEY, async_op=False):
            del async_op
            self._emitted.pop(key, None)
            return _FakeWork()

    class _MemMetaChannel:
        def __init__(self):
            self.items: list[Any] = []

        def put(self, item, async_op=False):
            del async_op
            self.items.append(item)
            return _FakeWork()

    class _FakeBackend:
        def __init__(self):
            self.requests: list[dict] = []

        async def async_post(self, path, body, headers=None, timeout_s=None):
            del path, headers, timeout_s
            self.requests.append(dict(body))
            return {
                "text": "abc",
                "output_ids": [5, 6, 7],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "weight_version": 2,
                    "output_token_logprobs": [(-0.2, 5), (-0.4, 6), (-0.3, 7)],
                    "output_top_logprobs": [
                        [(-0.2, 5), (-1.6, 1), (-2.4, 2)],
                        [(-0.4, 6), (-1.2, 3), (-2.1, 4)],
                        [(-0.3, 7), (-1.5, 2), (-2.5, 1)],
                    ],
                },
            }

    async def _run(return_logprobs: bool, kept_turn0: int):
        cfg = OmegaConf.create(
            {
                "runner": {"seq_length": 64},
                "algorithm": {
                    "group_size": 1,
                    "recompute_logprobs": False,
                    "score_centering": True,
                },
                "rollout": {
                    "return_logprobs": return_logprobs,
                    "router": {"max_idle_secs": 60.0},
                },
                "session_server": {
                    "enable": True,
                    "topk_log_probs": 3,
                    "per_task": {},
                    "verify_assembly": False,
                    "chat_template_kwargs": {},
                },
            }
        )
        backend = _FakeBackend()
        payload_ch = _MemPayloadChannel("payload_0")
        meta_ch = _MemMetaChannel()
        metrics: dict[str, int | float] = {}
        entry = AgenticEntry(
            cfg,
            rank=0,
            select_backend_client=lambda _rk: backend,
            get_min_loaded_version=lambda: 1,
            record_forward=lambda _elapsed, _n: None,
            fail_serving=lambda reason, exc: (_ for _ in ()).throw(
                AssertionError(f"unexpected serving failure: {reason}: {exc}")
            ),
            metrics=metrics,
            sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
        )
        writer = PayloadWriter(
            payload_channels=[payload_ch],
            max_pending_bytes=1024 * 1024,
            put_timeout_s=30.0,
            on_write_failure=entry.note_write_failure,
            on_peer_failure=lambda exc: (_ for _ in ()).throw(exc),
        )
        entry.bind_runtime(agent_output_channel=meta_ch, payload_writer=writer)

        created = await entry.create_session(
            {"group_id": 7, "traj_index": 0, "group_size": 1, "task_name": "demo"}
        )
        assert created.status_code == 200
        sid = created.content["session_id"]

        gen = await entry.generate(sid, {"input_ids": [1, 2, 3]})
        assert gen.status_code == 200
        # SGLang always receives return_logprob=True + top_logprobs_num=3 for top-K.
        assert backend.requests[0]["return_logprob"] is True
        assert backend.requests[0]["top_logprobs_num"] == 3

        closed = await entry.close_session(
            sid, {"kept_lens": {"0": kept_turn0}, "is_end": {"0": True}}
        )
        assert closed.status_code == 200
        rewarded = await entry.reward(sid, {"reward": 1.0})
        assert rewarded.status_code == 200
        assert rewarded.content["group_complete"] is True
        assert len(meta_ch.items) == 1
        meta = meta_ch.items[0]

        class _SingleDeliveryChannel:
            def get(self):
                return GroupDelivery(
                    group_id=meta.group_id,
                    task_name=meta.task_name,
                    payload_ref=meta.payload_ref,
                )

        assert meta.payload_ref.locator == payload_locator_for(payload_ch)
        result = receive_rollout_result(_SingleDeliveryChannel(), [payload_ch], cfg)
        return result

    # 1. Logprob-free REINFORCE with truncation (kept=2 < 3 generated tokens)
    #    leaves rollout_logprobs=None while populating sliced rollout_topk_* and
    #    feeding cleanly into gather_train_head_logprobs -> score centering loss.
    res_no_lp = asyncio.run(_run(return_logprobs=False, kept_turn0=2))
    assert res_no_lp.rollout_logprobs is None
    assert res_no_lp.response_lengths == [2]
    assert res_no_lp.rollout_topk_ids == [[[5, 1, 2], [6, 3, 4]]]
    assert res_no_lp.rollout_topk_logprobs == [
        [pytest.approx([-0.2, -1.6, -2.4]), pytest.approx([-0.4, -1.2, -2.1])]
    ]

    actor_batch = res_no_lp.to_actor_batch()
    vocab = 16
    logits = torch.randn(1, 5, vocab, requires_grad=True)
    train_heads = gather_train_head_logprobs(
        logits,
        actor_batch["response_mask"],
        actor_batch["rollout_topk_ids"],
        lengths=[5],
        packed=False,
    )
    next_lps = (
        torch.log_softmax(logits[0, :-1], dim=-1)
        .gather(-1, actor_batch["input_ids"][0][1:].unsqueeze(-1))
        .squeeze(-1)
    )
    token_lps = torch.cat([torch.zeros(1, dtype=torch.float32), next_lps]).unsqueeze(0)
    loss_mask = actor_batch["response_mask"][0].unsqueeze(0)
    sc_kwargs = build_score_centering_kwargs(
        token_lps,
        loss_mask,
        train_heads,
        actor_batch["rollout_topk_logprobs"],
        device=logits.device,
    )
    loss, metrics = compute_reinforce_score_centering_loss(
        logprobs=token_lps,
        advantages=torch.ones_like(token_lps),
        loss_mask=loss_mask,
        **sc_kwargs,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.isfinite(metrics["actor/sc_correction"])

    # 2. With return_logprobs=True and kept=0, both rollout_logprobs and topk
    #    produce valid empty rows that materialize to (0, 0) without crashing.
    res_zero = asyncio.run(_run(return_logprobs=True, kept_turn0=0))
    assert res_zero.rollout_logprobs == [[]]
    assert res_zero.rollout_topk_ids == [[]]
    assert res_zero.rollout_topk_logprobs == [[]]

    # 3. expect_topk=True rejects payloads missing top-K fields.
    missing_payload = GroupPayload(
        group_id=9,
        parts=[
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=0,
                input_ids=[1, 2],
                output_ids=[3, 4],
                logprobs=None,
                version_start=0,
                weight_version=0,
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=0,
                weight_version=0,
                finish_reason={},
                last=True,
                rewards=[1.0],
                verdicts={
                    0: {
                        "kept_lens": {0: 2},
                        "continues_prev": {0: False},
                        "is_end": {0: True},
                    }
                },
            ),
        ],
    )
    with pytest.raises(AssertionError, match="missing topk_ids"):
        assemble_group_payload(missing_payload, return_logprobs=False, expect_topk=True)


# ---------------------------------------------------------------------------
# Multimodal SessionServer, /media/<sha256> cache, TITO, and assembly tests
# ---------------------------------------------------------------------------


_MM_PNG_A = b"\x89PNG\r\n\x1a\n" + b"frame-a-pixels"
_MM_PNG_B = b"\x89PNG\r\n\x1a\n" + b"frame-b-pixels"
_MM_PNG_C = b"\x89PNG\r\n\x1a\n" + b"frame-c-pixels"
_MM_JPEG_A = b"\xff\xd8\xff\xe0" + b"jpeg-frame"
_MM_WEBP_A = b"RIFF\x12\x00\x00\x00WEBP" + b"webp-frame"
_MM_GIF_A = b"GIF89a" + b"gif-frame"


def _mm_b64(raw: bytes) -> str:
    import base64

    return base64.b64encode(raw).decode("ascii")


def _mm_sha256(raw: bytes) -> str:
    import hashlib

    return hashlib.sha256(raw).hexdigest()


def _mm_real_png_b64(color: tuple[int, int, int]) -> str:
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestSessionMediaStore:
    """Content-addressed media store, base64 decoding, and URL hash extraction."""

    def test_decode_mime_sniffing_and_data_uri(self):
        import base64

        from rlinf.workers.rollout.session_server.media_store import (
            decode_base64_image,
        )

        assert decode_base64_image(_mm_b64(_MM_PNG_A)) == (_MM_PNG_A, "image/png")
        assert decode_base64_image(_mm_b64(_MM_JPEG_A)) == (_MM_JPEG_A, "image/jpeg")
        assert decode_base64_image(_mm_b64(_MM_WEBP_A)) == (_MM_WEBP_A, "image/webp")
        assert decode_base64_image(_mm_b64(_MM_GIF_A)) == (_MM_GIF_A, "image/gif")
        assert decode_base64_image(_mm_b64(b"arbitrary")) == (
            b"arbitrary",
            "application/octet-stream",
        )
        data_uri = f"data:image/jpeg;base64,{_mm_b64(b'custom-jpeg')}"
        assert decode_base64_image(data_uri) == (b"custom-jpeg", "image/jpeg")
        # Multiline / ASCII-whitespace-formatted base64 decodes cleanly.
        multiline = base64.encodebytes(_MM_PNG_A).decode("ascii")
        assert "\n" in multiline
        assert decode_base64_image(multiline) == (_MM_PNG_A, "image/png")

    def test_decode_rejects_invalid_inputs(self):
        from rlinf.workers.rollout.session_server.media_store import (
            decode_base64_image,
        )

        with pytest.raises(ValueError):
            decode_base64_image("")
        with pytest.raises(ValueError):
            decode_base64_image("not!valid!base64!!!")
        with pytest.raises(ValueError):
            decode_base64_image("data:image/png;charset=utf-8,abc")
        with pytest.raises(ValueError):
            decode_base64_image("data:image/png;base64")
        with pytest.raises(ValueError, match="http/https URLs"):
            decode_base64_image("http://example.com/a.png")
        with pytest.raises(ValueError, match="http/https URLs"):
            decode_base64_image("https://example.com/a.png")

    def test_dedup_refcounting_atomic_put_capacity_and_rollback(self):
        from rlinf.workers.rollout.session_server.media_store import (
            MediaStoreCapacityError,
            SessionMediaStore,
            decode_and_hash_images,
        )

        store = SessionMediaStore()
        base_url = "http://10.0.0.1:8030/"
        prep_a = decode_and_hash_images([_mm_b64(_MM_PNG_A)])
        prep_b = decode_and_hash_images([_mm_b64(_MM_PNG_B)])
        url0, added0 = store.commit_prepared("7:0", prep_a, base_url=base_url)
        url0_dup, added0_dup = store.commit_prepared("7:0", prep_a, base_url=base_url)
        url1, _ = store.commit_prepared("7:1", prep_a, base_url=base_url)
        dig_a, dig_b = _mm_sha256(_MM_PNG_A), _mm_sha256(_MM_PNG_B)

        assert url0 == url0_dup == url1 == [f"http://10.0.0.1:8030/media/{dig_a}"]
        assert added0 == {dig_a} and added0_dup == set()
        assert store.num_items == 1
        assert store.total_bytes == len(_MM_PNG_A)
        assert store.get(dig_a.upper()) == (_MM_PNG_A, "image/png")

        # Invalid batch input fails before commit, leaving store unchanged.
        with pytest.raises(ValueError):
            decode_and_hash_images([_mm_b64(_MM_PNG_B), "not-valid!!!"])
        with pytest.raises(ValueError, match="http/https URLs"):
            decode_and_hash_images(
                ["https://cdn.example/frame.png", _mm_b64(_MM_PNG_B)]
            )

        # Rollback drops only newly added per-turn digests (tolerating duplicates in iterable).
        prepared = decode_and_hash_images([_mm_b64(_MM_PNG_A), _mm_b64(_MM_PNG_B)])
        urls, added = store.commit_prepared("7:0", prepared, base_url=base_url)
        assert len(urls) == 2 and added == {dig_b}
        assert store.rollback_owner_digests("7:0", [dig_b, dig_b]) == len(_MM_PNG_B)
        assert store.get(dig_b) is None
        assert store.get(dig_a) == (_MM_PNG_A, "image/png")

        store.commit_prepared("7:0", prep_b, base_url=base_url)
        assert store.num_items == 2

        # Releasing owner 7:0 frees PNG_B but keeps shared PNG_A for owner 7:1.
        assert store.release_owner("7:0") == len(_MM_PNG_B)
        assert store.get(dig_b) is None
        assert store.get(dig_a) == (_MM_PNG_A, "image/png")
        assert store.release_owner("7:0") == 0
        assert store.release_owner("7:1") == len(_MM_PNG_A)
        assert store.num_items == 0 and store.total_bytes == 0
        assert store.get("short") is None and store.get("z" * 64) is None

        # Capacity limit rejects overflow atomically with MediaStoreCapacityError.
        capped = SessionMediaStore(max_bytes=len(_MM_PNG_A))
        capped.commit_prepared("1:0", prep_a, base_url=base_url)
        capped.commit_prepared("1:1", prep_a, base_url=base_url)
        with pytest.raises(MediaStoreCapacityError):
            capped.commit_prepared("1:0", prep_b, base_url=base_url)
        assert capped.num_items == 1 and capped.total_bytes == len(_MM_PNG_A)

    def test_extract_content_hash_from_url(self):
        from rlinf.workers.rollout.session_server.media_store import (
            CONTENT_HASH_PREFIX,
            extract_content_hash_from_url,
        )

        dig = _mm_sha256(_MM_PNG_A)
        assert (
            extract_content_hash_from_url(f"http://10.0.0.1:8030/media/{dig}")
            == CONTENT_HASH_PREFIX + dig
        )
        assert (
            extract_content_hash_from_url(
                f"https://[::1]:8030/media/{dig.upper()}.png?v=1"
            )
            == CONTENT_HASH_PREFIX + dig
        )
        assert (
            extract_content_hash_from_url("http://10.0.0.1:8030/other/" + dig) is None
        )
        assert extract_content_hash_from_url("/media/" + dig) is None
        assert extract_content_hash_from_url(_mm_b64(_MM_PNG_A)) is None


class TestMultimodalSessionServer:
    """Stateless multimodal turns, TITO input_ids, /media route, and assembly."""

    @staticmethod
    def _make_entry(
        *,
        router_client,
        group_size: int = 1,
        use_media_urls: bool = True,
        detokenize: bool = True,
        verify_assembly: bool = False,
        max_media_store_bytes: Optional[int] = 8 * 1024**3,
        model=None,
        reports=None,
        seq_length: int = 4096,
        suppress_visual_special_tokens: bool = False,
        agentic_tokenizer: Optional[str] = None,
    ):
        cfg = OmegaConf.create(
            {
                "runner": {"seq_length": seq_length},
                "algorithm": {"group_size": group_size},
                "agentloop": (
                    {"agentic_tokenizer": agentic_tokenizer}
                    if agentic_tokenizer is not None
                    else {}
                ),
                "rollout": {
                    "return_logprobs": True,
                    "detokenize": detokenize,
                    "router": {"max_idle_secs": 600.0},
                    "model": model,
                },
                "session_server": {
                    "per_task": {},
                    "verify_assembly": verify_assembly,
                    "use_media_urls": use_media_urls,
                    "max_media_store_bytes": max_media_store_bytes,
                    "chat_template_kwargs": {},
                    "suppress_visual_special_tokens": suppress_visual_special_tokens,
                },
            }
        )
        metrics: dict[str, int | float] = {
            "session_server/forward_count": 0,
            "session_server/forward_time_total_s": 0.0,
        }
        entry = AgenticEntry(
            cfg,
            rank=0,
            select_backend_client=lambda _routing_key=None: router_client,
            get_min_loaded_version=lambda: 1,
            record_forward=lambda elapsed_s, count=1: (
                metrics.__setitem__(
                    "session_server/forward_count",
                    metrics["session_server/forward_count"] + count,
                ),
                metrics.__setitem__(
                    "session_server/forward_time_total_s",
                    metrics["session_server/forward_time_total_s"] + elapsed_s,
                ),
            ),
            fail_serving=lambda _ctx, _exc: None,
            metrics=metrics,
            generate_timeout_s=60.0,
            payload_put_timeout_s=10.0,
            sampling_params={"temperature": 1.0, "max_new_tokens": 16},
            get_media_base_url=lambda: "http://127.0.0.1:8030",
        )

        emitted_parts: list[PayloadPart] = []

        class _FakeWriter:
            num_shards = 1
            pending_bytes = 0
            persists_ready_groups = False

            async def emit_part(self, shard, part, *, in_flight_inline_bytes=0):
                del shard, in_flight_inline_bytes
                emitted_parts.append(part)
                return 64, None

            async def put(self, shard, group_id, item, await_completion, weight=0):
                del shard, group_id, item, await_completion, weight
                return True

            async def seal_group(self, group_id):
                del group_id
                return None

            async def abort_group(self, group_id):
                del group_id
                return None

            def channel_for(self, shard):
                del shard
                return SimpleNamespace(name="Payload_0")

        class _FakeChannel:
            def put(self, item, async_op=True):
                if reports is not None:
                    reports.append(item)

                class _Work:
                    async def async_wait(self):
                        return None

                return _Work()

        entry.bind_runtime(
            agent_output_channel=_FakeChannel(),
            payload_writer=_FakeWriter(),
        )
        return entry, emitted_parts

    def test_validate_session_server_cfg_media_defaults_and_bounds(self):
        cfg = OmegaConf.create(
            {"session_server": {"enable": False, "use_media_urls": None}}
        )
        validate_session_server_cfg(cfg)
        assert cfg.session_server.use_media_urls is True
        assert cfg.session_server.max_media_store_bytes == 8 * 1024**3

        cfg2 = OmegaConf.create(
            {
                "session_server": {
                    "enable": False,
                    "use_media_urls": False,
                    "max_media_store_bytes": None,
                }
            }
        )
        validate_session_server_cfg(cfg2)
        assert cfg2.session_server.use_media_urls is False
        assert cfg2.session_server.max_media_store_bytes is None

        for bad in (True, "bad"):
            with pytest.raises(ValueError, match="max_media_store_bytes"):
                validate_session_server_cfg(
                    OmegaConf.create(
                        {
                            "session_server": {
                                "enable": False,
                                "max_media_store_bytes": bad,
                            }
                        }
                    )
                )

        # Positive-bound check runs when session_server.enable is True (matching max_pending_payload_bytes).
        for bad in (0, -100):
            with pytest.raises(ValueError, match="max_media_store_bytes"):
                validate_session_server_cfg(
                    OmegaConf.create(
                        {
                            "session_server": {
                                "enable": True,
                                "max_media_store_bytes": bad,
                            }
                        }
                    )
                )

    def test_stateless_multiturn_media_urls_and_cleanup(self):
        calls: list[tuple[str, dict, dict]] = []

        class _FakeRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del timeout_s
                calls.append((path, dict(body), dict(headers or {})))
                turn_no = len(calls)
                return {
                    "text": f"A{turn_no - 1}",
                    "output_ids": [100 + turn_no],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "prompt_tokens": 10 * turn_no,
                        "cached_tokens": 0 if turn_no == 1 else 10,
                        "output_token_logprobs": [(-0.2, 100 + turn_no)],
                    },
                }

        entry, emitted_parts = self._make_entry(
            router_client=_FakeRouter(), group_size=1, use_media_urls=True
        )
        entry._text_tokenizer = SimpleNamespace(
            encode=lambda text, add_special_tokens=False: [ord(ch) for ch in text]
        )
        b64_a, b64_b, b64_c = _mm_b64(_MM_PNG_A), _mm_b64(_MM_PNG_B), _mm_b64(_MM_PNG_C)
        dig_a, dig_b, dig_c = (
            _mm_sha256(_MM_PNG_A),
            _mm_sha256(_MM_PNG_B),
            _mm_sha256(_MM_PNG_C),
        )

        async def _run():
            created = await entry.create_session(
                {
                    "group_id": 5,
                    "traj_index": 0,
                    "group_size": 1,
                    "task_name": "mm_task",
                }
            )
            sid = created.content["session_id"]

            r1 = await entry.generate(
                sid, {"text": "SYS+U0", "image_data": [b64_a, b64_b]}
            )
            assert r1.status_code == 200
            assert r1.content["text"] == "A0"
            assert r1.content["prompt_tokens"] == 10
            ids0 = [ord(ch) for ch in "SYS+U0"]
            assert calls[0][1]["input_ids"] == ids0
            assert "text" not in calls[0][1]
            assert calls[0][1]["image_data"] == [b64_a, b64_b]
            assert entry.get_media(dig_a).status_code == 200
            assert entry.get_media(dig_a).content == _MM_PNG_A

            r2 = await entry.generate(sid, {"text": "+U1", "image_data": [b64_c]})
            assert r2.status_code == 200
            ids1 = [ord(ch) for ch in "+U1"]
            assert calls[1][1]["input_ids"] == [*ids0, 101, *ids1]
            assert "text" not in calls[1][1]
            assert calls[1][1]["image_data"] == [
                f"http://127.0.0.1:8030/media/{dig_a}",
                f"http://127.0.0.1:8030/media/{dig_b}",
                b64_c,
            ]
            assert calls[1][1]["sampling_params"]["no_stop_trim"] is True
            assert calls[1][1]["sampling_params"]["skip_special_tokens"] is False

            # Payload parts store delta input_ids/image_hashes on continuous
            # turns + group-deduped new_images, keeping storage O(L).
            assert emitted_parts[0].prefix_len is None
            assert emitted_parts[0].input_ids == ids0
            assert emitted_parts[0].image_hashes == [dig_a, dig_b]
            assert emitted_parts[0].new_images == {dig_a: _MM_PNG_A, dig_b: _MM_PNG_B}
            assert emitted_parts[1].prefix_len == len(ids0) + 1
            assert emitted_parts[1].input_ids == ids1
            assert emitted_parts[1].image_hashes == [dig_c]
            assert emitted_parts[1].new_images == {dig_c: _MM_PNG_C}
            # Session history keeps only lightweight /media/<sha256> URLs, not
            # raw image bytes (which live deduplicated in SessionMediaStore).
            hist_bytes, media_bytes = entry.multimodal_storage_bytes()
            expected_url_bytes = sum(
                len(f"http://127.0.0.1:8030/media/{d}") for d in (dig_a, dig_b, dig_c)
            )
            assert hist_bytes == expected_url_bytes
            assert media_bytes == len(_MM_PNG_A) + len(_MM_PNG_B) + len(_MM_PNG_C)

            closed = await entry.close_session(
                sid, {"kept_lens": {0: 1, 1: 1}, "is_end": {0: False, 1: True}}
            )
            assert closed.status_code == 200
            assert entry.multimodal_storage_bytes() == (0, 0)
            assert entry.get_media(dig_a).status_code == 404
            assert entry.get_media(dig_c).status_code == 404

        asyncio.run(_run())

    def test_stateless_tito_input_ids_omits_text_and_rejects_mode_mixing(self):
        calls: list[dict] = []

        class _FakeRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                calls.append(dict(body))
                turn_no = len(calls)
                return {
                    "text": f"A{turn_no - 1}",
                    "output_ids": [900 + turn_no, 910 + turn_no],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "prompt_tokens": len(body["input_ids"]),
                        "cached_tokens": 0,
                        "output_token_logprobs": [
                            (-0.1, 900 + turn_no),
                            (-0.2, 910 + turn_no),
                        ],
                    },
                }

        entry, emitted_parts = self._make_entry(
            router_client=_FakeRouter(), group_size=1, use_media_urls=True
        )
        b64_a, b64_b = _mm_b64(_MM_PNG_A), _mm_b64(_MM_PNG_B)
        dig_a, dig_b = _mm_sha256(_MM_PNG_A), _mm_sha256(_MM_PNG_B)

        async def _run():
            sid = (
                await entry.create_session(
                    {
                        "group_id": 9,
                        "traj_index": 0,
                        "group_size": 1,
                        "task_name": "mm_tito",
                    }
                )
            ).content["session_id"]

            r1 = await entry.generate(
                sid,
                {"text": "SYS+U0", "input_ids": [1, 2, 3], "image_data": [b64_a]},
            )
            assert r1.status_code == 200
            assert "text" not in calls[0]
            assert calls[0]["input_ids"] == [1, 2, 3]
            assert calls[0]["image_data"] == [b64_a]
            assert calls[0]["sampling_params"]["no_stop_trim"] is True
            assert calls[0]["sampling_params"]["skip_special_tokens"] is False
            assert calls[0]["sampling_params"]["spaces_between_special_tokens"] is False

            r2 = await entry.generate(
                sid,
                {"text": "+U1", "input_ids": [4, 5], "image_data": [b64_b]},
            )
            assert r2.status_code == 200
            assert "text" not in calls[1]
            assert calls[1]["input_ids"] == [1, 2, 3, 901, 911, 4, 5]
            assert calls[1]["image_data"] == [
                f"http://127.0.0.1:8030/media/{dig_a}",
                b64_b,
            ]

            # Empty delta input_ids=[] on turn 2+ stays continuous.
            r3 = await entry.generate(sid, {"text": "+U2", "input_ids": []})
            assert r3.status_code == 200
            assert calls[2]["input_ids"] == [1, 2, 3, 901, 911, 4, 5, 902, 912]

            # Entry mixing, missing tokenizer for text-only, and malformed inputs -> HTTP 400.
            assert (await entry.generate(sid, {"text": "+U3"})).status_code == 400
            assert (await entry.generate(sid, {"input_ids": [7, 8]})).status_code == 400
            assert (
                await entry.generate(sid, {"text": "+U3", "input_ids": [True, 7]})
            ).status_code == 400
            assert (
                await entry.generate(sid, {"input_ids": [7, 8], "image_data": [b64_a]})
            ).status_code == 400

            # Unified PayloadPart stores O(L) delta input_ids/image_hashes on
            # continuous turns + group-deduped new_images.
            assert [p.prefix_len for p in emitted_parts] == [None, 5, 9]
            assert [p.input_ids for p in emitted_parts] == [
                [1, 2, 3],
                [4, 5],
                [],
            ]
            assert [p.image_hashes for p in emitted_parts] == [
                [dig_a],
                [dig_b],
                None,
            ]
            assert [p.new_images for p in emitted_parts] == [
                {dig_a: _MM_PNG_A},
                {dig_b: _MM_PNG_B},
                None,
            ]

        asyncio.run(_run())

    def test_multimodal_rollback_rid_retry_capacity_detokenize_and_close_validation(
        self,
    ):
        b64_a, b64_b = _mm_b64(_MM_PNG_A), _mm_b64(_MM_PNG_B)
        dig_a, dig_b = _mm_sha256(_MM_PNG_A), _mm_sha256(_MM_PNG_B)

        # 1. Media rollback on failed forward + distinct monotonic rid on retry.
        seen_rids: list[str] = []
        mode = {"step": 0}

        class _FlakyRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                seen_rids.append(body["rid"])
                step = mode["step"]
                mode["step"] += 1
                if step == 0:
                    return {
                        "text": "A0",
                        "output_ids": [10, 11],
                        "meta_info": {
                            "finish_reason": {"type": "stop"},
                            "weight_version": 2,
                            "output_token_logprobs": [(-0.1, 10), (-0.2, 11)],
                        },
                    }
                if step == 1:
                    raise RuntimeError("transient router error")
                if step == 2:
                    return {
                        "text": "A1-default",
                        "output_ids": [12],
                        "meta_info": {
                            "finish_reason": {"type": "stop"},
                            "weight_version": "default",
                            "output_token_logprobs": [(-0.3, 12)],
                        },
                    }
                return {
                    "text": "A1",
                    "output_ids": [12, 13],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "output_token_logprobs": [(-0.3, 12), (-0.4, 13)],
                    },
                }

        entry, _ = self._make_entry(
            router_client=_FlakyRouter(), group_size=1, use_media_urls=True
        )
        entry._text_tokenizer = SimpleNamespace(
            encode=lambda text, add_special_tokens=False: [ord(ch) for ch in text]
        )

        async def _run_flaky():
            sid = (
                await entry.create_session(
                    {"group_id": 20, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            assert (
                await entry.generate(sid, {"text": "U0", "image_data": [b64_a]})
            ).status_code == 200
            assert entry.get_media(dig_a).status_code == 200

            # Turn 1 fails with exception -> dig_b rolled back, dig_a preserved.
            r_err = await entry.generate(sid, {"text": "U1", "image_data": [b64_b]})
            assert r_err.status_code == 500
            assert entry.get_media(dig_b).status_code == 404
            assert entry.get_media(dig_a).status_code == 200

            # Turn 1 retry fails with weight_version="default" -> dig_b rolled back.
            r_def = await entry.generate(sid, {"text": "U1", "image_data": [b64_b]})
            assert r_def.status_code == 500
            assert entry.get_media(dig_b).status_code == 404

            # Turn 1 second retry succeeds -> distinct rid across all attempts.
            r_ok = await entry.generate(sid, {"text": "U1", "image_data": [b64_b]})
            assert r_ok.status_code == 200
            assert entry.get_media(dig_b).status_code == 200
            assert len(seen_rids) == 4
            assert len(set(seen_rids)) == 4

            # Non-final turn truncation is rejected at close with HTTP 400.
            bad_trunc = await entry.close_session(sid, {"kept_lens": {0: 1, 1: 2}})
            assert bad_trunc.status_code == 400
            assert "non-final turn 0" in bad_trunc.content["error"]

            # extra_fields_train on folded multimodal trajectory expects 1 value.
            bad_extra = await entry.close_session(
                sid,
                {
                    "kept_lens": {0: 2, 1: 2},
                    "verdict": {"extra_fields_train": {"tag": [0, 1]}},
                },
            )
            assert bad_extra.status_code == 400

            # Final turn truncation + 1-element extra_fields_train succeeds.
            ok_close = await entry.close_session(
                sid,
                {
                    "kept_lens": {0: 2, 1: 1},
                    "verdict": {"extra_fields_train": {"tag": [7]}},
                },
            )
            assert ok_close.status_code == 200

        asyncio.run(_run_flaky())

        # 2. Capacity cap returns HTTP 503 without leaking.
        class _OkRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                return {
                    "text": None,
                    "output_ids": [1],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "output_token_logprobs": [(-0.1, 1)],
                    },
                }

        capped_entry, _ = self._make_entry(
            router_client=_OkRouter(),
            group_size=1,
            use_media_urls=True,
            max_media_store_bytes=len(_MM_PNG_A) - 1,
        )
        capped_entry._text_tokenizer = SimpleNamespace(
            encode=lambda text, add_special_tokens=False: [ord(ch) for ch in text]
        )

        async def _run_cap_and_detok():
            sid = (
                await capped_entry.create_session(
                    {"group_id": 21, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            over = await capped_entry.generate(
                sid, {"text": "U0", "image_data": [b64_a]}
            )
            assert over.status_code == 503
            assert capped_entry.multimodal_storage_bytes()[1] == 0

            # Validation rejects URLs / empty strings when use_media_urls=False.
            no_url_entry, _ = self._make_entry(
                router_client=_OkRouter(), group_size=1, use_media_urls=False
            )
            no_url_entry._text_tokenizer = SimpleNamespace(
                encode=lambda text, add_special_tokens=False: [ord(ch) for ch in text]
            )
            sid2 = (
                await no_url_entry.create_session(
                    {"group_id": 22, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            assert (
                await no_url_entry.generate(
                    sid2, {"text": "U0", "image_data": ["https://example.com/a.png"]}
                )
            ).status_code == 400
            assert (
                await no_url_entry.generate(sid2, {"text": "U0", "image_data": [""]})
            ).status_code == 400
            # Unified write-side tokenization works even when engine returns text=None.
            ok_no_text = await no_url_entry.generate(sid2, {"text": "U0"})
            assert ok_no_text.status_code == 200
            assert ok_no_text.content["text"] == ""

            # Without input_ids AND without rollout.model.model_path, text-only fails 400;
            # passing input_ids succeeds without a tokenizer.
            no_detok_entry, _ = self._make_entry(
                router_client=_OkRouter(), group_size=1, detokenize=False
            )
            sid3 = (
                await no_detok_entry.create_session(
                    {"group_id": 23, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            rej = await no_detok_entry.generate(sid3, {"text": "U0"})
            assert rej.status_code == 400
            assert "model_path" in rej.content["error"]
            ok_tito = await no_detok_entry.generate(
                sid3, {"text": "U0", "input_ids": [1, 2]}
            )
            assert ok_tito.status_code == 200

        asyncio.run(_run_cap_and_detok())

    def test_visual_placeholder_ids_from_hub_cache(self, tmp_path, monkeypatch):
        from huggingface_hub import constants

        from rlinf.workers.rollout.session_server.agentic_entry import (
            _visual_placeholder_ids,
        )

        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
        repo = tmp_path / "models--rlinf--tiny-qwen"
        revision = "a" * 40
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(revision)
        config = repo / "snapshots" / revision / "config.json"
        config.parent.mkdir(parents=True)
        model = "rlinf/tiny-qwen"
        assert not _visual_placeholder_ids(model)
        config.write_text(json.dumps({"image_token_id": 77, "video_token_id": 78}))
        assert _visual_placeholder_ids(model) == {77, 78}
        config.write_text("{")
        with pytest.raises(json.JSONDecodeError):
            _visual_placeholder_ids(model)

    def test_visual_placeholder_ids_without_checkpoint(self, tmp_path):
        from rlinf.workers.rollout.session_server.agentic_entry import (
            _visual_placeholder_ids,
        )

        assert not _visual_placeholder_ids(None)
        assert not _visual_placeholder_ids(str(tmp_path / "missing"))
        (tmp_path / "config.json").write_text('{"image_token_id": null}')
        assert not _visual_placeholder_ids(str(tmp_path))

    @pytest.mark.parametrize("bad_turn", [0, 1])
    def test_generated_image_pad_discards_only_its_group(self, tmp_path, bad_turn):
        from rlinf.data.schema.reasoning_results import DiscardedGroup

        (tmp_path / "config.json").write_text(json.dumps({"image_token_id": 77}))
        reports = []

        class Router:
            token = 11

            async def async_post(self, path, body, **kwargs):
                return {
                    "output_ids": [self.token],
                    "meta_info": {
                        "weight_version": 1,
                        "output_token_logprobs": [(-0.1, self.token)],
                    },
                }

        router = Router()
        entry, parts = self._make_entry(
            router_client=router,
            model={"model_type": "qwen2_5_vl", "model_path": str(tmp_path)},
            detokenize=False,
            reports=reports,
        )
        image = {"text": "image", "input_ids": [77], "image_data": [_mm_b64(_MM_PNG_A)]}
        followup = {"text": "again", "input_ids": [13]}

        async def run():
            async def open_session(group_id):
                resp = await entry.create_session(
                    {
                        "group_id": group_id,
                        "traj_index": 0,
                        "group_size": 1,
                        "task_name": "t",
                    }
                )
                return resp.content["session_id"]

            sid = await open_session(1)
            if bad_turn:
                assert (await entry.generate(sid, image)).status_code == 200
            router.token = 77
            failed = await entry.generate(sid, followup if bad_turn else image)
            assert failed.status_code == 410
            assert "77" in failed.content["error"]
            assert len(parts) == bad_turn
            assert entry.multimodal_storage_bytes() == (0, 0)
            assert (await entry.generate(sid, followup)).status_code == 410
            assert len(reports) == 1 and isinstance(reports[0], DiscardedGroup)
            assert reports[0].group_id == 1

            router.token = 11
            assert (
                await entry.generate(await open_session(2), image)
            ).status_code == 200
            assert parts[-1].output_ids == [11]
            # On a VLM checkpoint, even a text-only token-ID request voids its
            # group when generating a visual placeholder token (77), so stray
            # visual tokens can never reach downstream VLM forward().
            router.token = 77
            text = await entry.generate(await open_session(3), {"input_ids": [1]})
            assert text.status_code == 410
            assert "77" in text.content["error"]

        asyncio.run(run())

    def test_void_keeps_inflight_sibling_media_and_logprob_mismatch_fails_fast(self):
        release_turn = asyncio.Event()
        entered_forward = asyncio.Event()

        class _SlowRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                entered_forward.set()
                await release_turn.wait()
                return {
                    "text": "ok",
                    "output_ids": [11, 12],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "output_token_logprobs": [(-0.1, 11), (-0.2, 12)],
                    },
                }

        entry, _ = self._make_entry(
            router_client=_SlowRouter(), group_size=2, use_media_urls=True
        )
        b64_a = _mm_b64(_MM_PNG_A)
        dig_a = _mm_sha256(_MM_PNG_A)

        async def _run_void():
            s0 = (
                await entry.create_session(
                    {"group_id": 11, "traj_index": 0, "group_size": 2, "task_name": "t"}
                )
            ).content["session_id"]
            s1 = (
                await entry.create_session(
                    {"group_id": 11, "traj_index": 1, "group_size": 2, "task_name": "t"}
                )
            ).content["session_id"]
            del s1
            task = asyncio.create_task(
                entry.generate(
                    s0, {"text": "U0", "input_ids": [1, 2], "image_data": [b64_a]}
                )
            )
            await entered_forward.wait()
            await entry.abort(11, {"reason": "test_void"})
            # Media stays alive while s0 is still inflight.
            assert entry.get_media(dig_a).status_code == 200
            release_turn.set()
            resp = await task
            assert resp.status_code == 410
            # Released once the inflight handler exits.
            assert entry.multimodal_storage_bytes()[1] == 0
            assert entry.get_media(dig_a).status_code == 404

        asyncio.run(_run_void())

        class _InvalidLogprobsRouter:
            scores = [(-0.1, 11)]

            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                return {
                    "text": "ok",
                    "output_ids": [11, 12],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "output_token_logprobs": self.scores,
                    },
                }

        router = _InvalidLogprobsRouter()
        entry2, parts = self._make_entry(
            router_client=router, group_size=1, use_media_urls=False
        )

        async def _run_bad_lp():
            sid = (
                await entry2.create_session(
                    {"group_id": 12, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            resp = await entry2.generate(sid, {"text": "U0", "input_ids": [1, 2]})
            assert resp.status_code == 500
            assert "output_token_logprobs" in resp.content["error"]
            assert "got 1, expected 2" in resp.content["error"]
            router.scores = [(0.0, 12), (-0.3, 11)]
            resp = await entry2.generate(sid, {"text": "U0", "input_ids": [1, 2]})
            assert resp.status_code == 500
            assert "output_token_logprobs" in resp.content["error"]
            assert not parts
            router.scores = [(0.0, 11), (-0.3, 12)]
            assert (
                await entry2.generate(sid, {"text": "U0", "input_ids": [1, 2]})
            ).status_code == 200
            assert parts[0].logprobs == [0.0, -0.3]

        asyncio.run(_run_bad_lp())

    @pytest.mark.parametrize(
        "output_ids, scores, prompt_tokens",
        [
            ([11], [(float("nan"), 11)], 1),
            ([11], [{"logprob": float("inf"), "token_id": 11}], 1),
            ([11], [float("-inf")], 1),
            ([11], [(0.2, 11)], 1),
            ([11], [(-1e100, 11)], 1),
            ([11], [(False, 11)], 1),
            ([11], [(-0.1, 11.0)], 1),
            (["11"], [(-0.1, "11")], 1),
            ([], [(-0.1, 11)], 1),
            ([11], [-0.1], "bad"),
            ([11], [-0.1], -1),
        ],
    )
    def test_invalid_sample_does_not_commit_image_turn(
        self, output_ids, scores, prompt_tokens
    ):
        replies = iter([(output_ids, scores, prompt_tokens), ([11], [(-0.1, 11)], "1")])

        class Router:
            async def async_post(self, path, body, **kwargs):
                assert body["input_ids"] == [7]
                ids, logprobs, count = next(replies)
                return {
                    "output_ids": ids,
                    "meta_info": {
                        "weight_version": 1,
                        "output_token_logprobs": logprobs,
                        "prompt_tokens": count,
                    },
                }

        async def run():
            entry, parts = self._make_entry(router_client=Router(), detokenize=False)
            session = await entry.create_session(
                {"group_id": 1, "traj_index": 0, "group_size": 1, "task_name": "t"}
            )
            sid = session.content["session_id"]
            request = {
                "text": "A",
                "input_ids": [7],
                "image_data": [_mm_b64(_MM_PNG_A)],
            }
            assert (await entry.generate(sid, request)).status_code == 500
            assert not parts
            assert entry.multimodal_storage_bytes() == (0, 0)

            assert (await entry.generate(sid, request)).status_code == 200
            assert len(parts) == 1 and parts[0].turn_index == 0
            assert parts[0].prompt_tokens == 1

        asyncio.run(run())

    def test_fastapi_media_route_and_proxy_generate_multimodal(self):
        import aiohttp

        from rlinf.workers.rollout.session_server.http_server import build_http_server
        from rlinf.workers.rollout.session_server.media_store import (
            decode_and_hash_images,
        )
        from rlinf.workers.rollout.session_server.proxy import (
            HttpSessionProxy,
            SessionEndpointSpec,
        )

        class _DummyRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                return {
                    "text": "resp",
                    "output_ids": [7],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 1,
                        "output_token_logprobs": [(-0.3, 7)],
                    },
                }

        entry, _ = self._make_entry(router_client=_DummyRouter(), group_size=1)
        dig = _mm_sha256(_MM_PNG_A)
        entry._media_store.commit_prepared(
            "1:0",
            decode_and_hash_images([_mm_b64(_MM_PNG_A)]),
            base_url="http://127.0.0.1:8030",
        )
        server = build_http_server(
            entry, server_index=0, host="127.0.0.1", port=0, keep_alive_s=5
        )

        sent = []
        orig_generate = entry.generate

        async def _capture_generate(sid, body):
            sent.append((f"/sessions/{sid}/generate", dict(body)))
            return entry._json_response({"output_ids": [7], "text": "ok"})

        entry.generate = _capture_generate

        async def _run() -> None:
            async with server:
                async with aiohttp.ClientSession() as client:
                    async with client.get(f"{server.url}/media/{dig}") as ok:
                        assert ok.status == 200
                        assert await ok.read() == _MM_PNG_A
                        assert ok.headers["content-type"].startswith("image/png")
                        assert ok.headers["connection"].lower() == "close"
                    async with client.get(f"{server.url}/media/{'0' * 64}") as miss:
                        assert miss.status == 404

                proxy = HttpSessionProxy(
                    [
                        SessionEndpointSpec(
                            rank=0,
                            node_rank=0,
                            transport="http",
                            http_url=server.url,
                        )
                    ]
                )
                try:
                    res = await proxy.generate_multimodal(
                        1,
                        "sid-1",
                        text="prompt",
                        image_data=[_mm_b64(_MM_PNG_A)],
                        input_ids=[1, 2],
                        sampling_params={"max_new_tokens": 4},
                    )
                    assert res["logprobs"] is None
                    assert sent == [
                        (
                            "/sessions/sid-1/generate",
                            {
                                "text": "prompt",
                                "image_data": [_mm_b64(_MM_PNG_A)],
                                "sampling_params": {"max_new_tokens": 4},
                                "input_ids": [1, 2],
                            },
                        )
                    ]
                finally:
                    await proxy.aclose()

        try:
            asyncio.run(_run())
        finally:
            entry.generate = orig_generate

    def test_assemble_group_payload_multimodal_trajectory(self):
        import base64

        class _FakeImageProcessor:
            merge_size = 2

            def __call__(self, *, images, return_tensors="pt", device=None):
                del return_tensors, device
                return {
                    "pixel_values": torch.ones((len(images), 3), dtype=torch.float32),
                    "image_grid_thw": torch.tensor(
                        [[1, 2, 2]] * len(images), dtype=torch.long
                    ),
                }

        class _FakeProcessor:
            image_token_id = 65
            image_processor = _FakeImageProcessor()

        def _part(group_id, traj, turn, **kw):
            defaults = {
                "input_ids": [],
                "output_ids": [201],
                "logprobs": [-0.5],
                "version_start": 1,
                "weight_version": 1,
                "finish_reason": {"type": "stop"},
            }
            defaults.update(kw)
            return PayloadPart(
                group_id=group_id, traj_index=traj, turn_index=turn, **defaults
            )

        def _finalize(group_id, rewards, verdicts, *, weight_version=1):
            return PayloadPart(
                group_id=group_id,
                traj_index=-1,
                turn_index=-1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=1,
                weight_version=weight_version,
                finish_reason={},
                last=True,
                rewards=rewards,
                verdicts=verdicts,
            )

        def _verdict(
            kept_lens, *, is_end=None, not_training=None, extra=None, fold=True
        ):
            n = len(kept_lens)
            return {
                "kept_lens": kept_lens,
                "continues_prev": [i > 0 for i in range(n)],
                "is_end": is_end or {i: (i == n - 1) for i in range(n)},
                "not_training": not_training or {},
                "extra_fields_train": extra or {},
                "fold_trajectory": fold,
            }

        img0_bytes = base64.b64decode(_mm_real_png_b64((10, 20, 30)))
        img1_bytes = base64.b64decode(_mm_real_png_b64((40, 50, 60)))
        h0, h1 = _mm_sha256(img0_bytes), _mm_sha256(img1_bytes)
        turn0 = _part(
            3,
            0,
            0,
            input_ids=[65, 66],
            output_ids=[201, 202],
            logprobs=[-0.5, -0.25],
            image_hashes=[h0],
            prompt_tokens=2,
        )
        turn1 = _part(
            3,
            0,
            1,
            input_ids=[65, 66, 201, 202, 65, 68],
            output_ids=[203],
            logprobs=[-0.75],
            weight_version=2,
            image_hashes=[h0, h1],
            prompt_tokens=6,
        )
        result = assemble_group_payload(
            GroupPayload(
                group_id=3,
                image_blobs={h0: img0_bytes, h1: img1_bytes},
                parts=[
                    turn0,
                    turn1,
                    _finalize(3, [1.0], {0: _verdict({0: 2, 1: 1})}, weight_version=2),
                ],
            ),
            return_logprobs=True,
            processor=_FakeProcessor(),
            pixel_dtype="bf16",
        )
        assert result.num_sequence == 1
        assert result.prompt_lengths == [2]
        assert result.response_lengths == [5]
        assert result.input_ids == [[65, 66, 201, 202, 65, 68, 203]]
        assert result.response_mask == [[False, False, True, True, False, False, True]]
        assert result.rollout_logprobs == [[-0.5, -0.25, 0.0, 0.0, -0.75]]
        assert result.version_start == [1] and result.version_end == [2]
        assert result.is_end == [True]
        mm = result.multi_modal_inputs[0]
        assert (
            mm["pixel_values"].shape == (2, 3)
            and mm["pixel_values"].dtype == torch.bfloat16
        )
        assert mm["image_grid_thw"].shape == (2, 3)
        assert mm["mm_token_type_ids"].tolist() == [1, 0, 0, 0, 1, 0, 0]

        # Image-free folded multimodal trajectory omits multi_modal_inputs (None) and accepts 1-element extra_fields_train.
        res_text = assemble_group_payload(
            GroupPayload(
                group_id=4,
                parts=[
                    _part(4, 0, 0, input_ids=[66, 67], prompt_tokens=2),
                    _finalize(4, [1.0], {0: _verdict({0: 1}, extra={"tag": [42]})}),
                ],
            ),
            return_logprobs=True,
            processor=_FakeProcessor(),
        )
        assert res_text.multi_modal_inputs is None
        assert res_text.extra_fields_train == {"tag": [42]}

        # Mismatched SGLang prompt_tokens fails loudly on read-side expansion.
        bad_prompt_turn1 = replace(turn1, prompt_tokens=99)
        with pytest.raises(ValueError, match="expected engine prompt_tokens=99"):
            assemble_group_payload(
                GroupPayload(
                    group_id=3,
                    image_blobs={h0: img0_bytes, h1: img1_bytes},
                    parts=[
                        turn0,
                        bad_prompt_turn1,
                        _finalize(
                            3, [1.0], {0: _verdict({0: 2, 1: 1})}, weight_version=2
                        ),
                    ],
                ),
                return_logprobs=True,
                processor=_FakeProcessor(),
            )

        # Mixed group (traj 0 text-only, traj 1 multimodal) assembles each trajectory cleanly.
        mixed_res = assemble_group_payload(
            GroupPayload(
                group_id=5,
                image_blobs={h0: img0_bytes},
                parts=[
                    _part(
                        5,
                        0,
                        0,
                        input_ids=[1, 2],
                        output_ids=[3, 4],
                        logprobs=[-0.1, -0.2],
                    ),
                    _part(
                        5,
                        1,
                        0,
                        input_ids=[65, 66],
                        image_hashes=[h0],
                        prompt_tokens=2,
                    ),
                    _finalize(
                        5,
                        [0.5, 1.0],
                        {0: _verdict({0: 2}, fold=False), 1: _verdict({0: 1})},
                    ),
                ],
            ),
            return_logprobs=True,
            processor=_FakeProcessor(),
        )
        assert mixed_res.num_sequence == 2
        assert mixed_res.response_mask == [
            [False, False, True, True],
            [False, False, True],
        ]
        assert mixed_res.multi_modal_inputs[0] is None
        assert mixed_res.multi_modal_inputs[1]["pixel_values"].shape == (1, 3)

    def test_assemble_multimodal_tito_preserves_and_verifies_input_ids(self):
        """Unified read-side expansion expands image placeholders without re-tokenizing text
        and skips processor loading entirely for image-free trajectories."""
        import base64

        img_tok = 999
        img0_bytes = base64.b64decode(_mm_real_png_b64((15, 25, 35)))
        h0 = _mm_sha256(img0_bytes)
        proc_calls: int = 0

        class _ExpandingImageProcessor:
            merge_size = 2

            def __call__(self, *, images, return_tensors="pt", device=None):
                nonlocal proc_calls
                del return_tensors, device
                proc_calls += 1
                # 1 * 2 * 6 // (2**2) = 3 expanded tokens per image.
                return {
                    "pixel_values": torch.ones((len(images), 3), dtype=torch.float32),
                    "image_grid_thw": torch.tensor(
                        [[1, 2, 6]] * len(images), dtype=torch.long
                    ),
                }

        class _ExpandingProcessor:
            image_token_id = img_tok
            image_processor = _ExpandingImageProcessor()

        def _finalize(group_id, kept_lens):
            n = len(kept_lens)
            return PayloadPart(
                group_id=group_id,
                traj_index=-1,
                turn_index=-1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=1,
                weight_version=1,
                finish_reason={},
                last=True,
                rewards=[1.0],
                verdicts={
                    0: {
                        "kept_lens": kept_lens,
                        "continues_prev": [i > 0 for i in range(n)],
                        "is_end": {i: (i == n - 1) for i in range(n)},
                        "not_training": {},
                        "extra_fields_train": {},
                        "fold_trajectory": True,
                    }
                },
            )

        # 1. Mixed image + image-free turns fold cleanly into one expanded segment.
        t0 = PayloadPart(
            group_id=11,
            traj_index=0,
            turn_index=0,
            input_ids=[ord("A"), img_tok, ord("B")],
            output_ids=[301, 302],
            logprobs=[-0.1, -0.2],
            version_start=1,
            weight_version=1,
            finish_reason={"type": "stop"},
            image_hashes=[h0],
            prompt_tokens=5,
        )
        t1 = PayloadPart(
            group_id=11,
            traj_index=0,
            turn_index=1,
            input_ids=[ord("A"), img_tok, ord("B"), 301, 302, 501, 502],
            output_ids=[303],
            logprobs=[-0.3],
            version_start=1,
            weight_version=1,
            finish_reason={"type": "stop"},
            image_hashes=[h0],
            prompt_tokens=9,
        )
        res = assemble_group_payload(
            GroupPayload(
                group_id=11,
                image_blobs={h0: img0_bytes},
                parts=[t0, t1, _finalize(11, {0: 2, 1: 1})],
            ),
            return_logprobs=True,
            processor=_ExpandingProcessor(),
        )
        assert proc_calls == 1
        assert res.input_ids == [
            [ord("A"), img_tok, img_tok, img_tok, ord("B"), 301, 302, 501, 502, 303]
        ]
        assert res.prompt_lengths == [5]
        assert res.response_lengths == [5]
        assert res.response_mask == [[False] * 5 + [True, True, False, False, True]]
        assert res.rollout_logprobs == [[-0.1, -0.2, 0.0, 0.0, -0.3]]
        assert res.multi_modal_inputs[0]["mm_token_type_ids"].tolist() == [
            0,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
            0,
        ]

        # 2. Image-free trajectory skips processor_factory completely.
        factory_called = False

        def _should_not_load():
            nonlocal factory_called
            factory_called = True
            raise AssertionError("processor_factory should not be called")

        text_only_t0 = PayloadPart(
            group_id=12,
            traj_index=0,
            turn_index=0,
            input_ids=[10, 20, 30],
            output_ids=[40],
            logprobs=[-0.5],
            version_start=1,
            weight_version=1,
            finish_reason={"type": "stop"},
            prompt_tokens=3,
        )
        res_no_img = assemble_group_payload(
            GroupPayload(group_id=12, parts=[text_only_t0, _finalize(12, {0: 1})]),
            return_logprobs=True,
            processor_factory=_should_not_load,
        )
        assert not factory_called
        assert res_no_img.input_ids == [[10, 20, 30, 40]]
        assert res_no_img.multi_modal_inputs is None

        # 3. Placeholder count mismatch fails fast.
        for width in (0, 2, 3):
            bad_turn = replace(t0, input_ids=[ord("A"), *([img_tok] * width), ord("B")])
            with pytest.raises(ValueError, match="placeholder"):
                assemble_group_payload(
                    GroupPayload(
                        group_id=11,
                        image_blobs={h0: img0_bytes},
                        parts=[bad_turn, _finalize(11, {0: 2})],
                    ),
                    return_logprobs=True,
                    processor=_ExpandingProcessor(),
                )

    def test_media_store_bytes_does_not_block_async_payload_writes(self):
        """Persistent media_store_bytes (8 GiB budget) must not trigger synchronous
        backpressure against transient max_pending_payload_bytes (512 MiB default)."""
        from rlinf.workers.rollout.session_server.payload import PayloadWriter

        release_put = asyncio.Event()

        class _SlowChannel:
            name = "Payload_0"

            def put(self, item, weight=0, key=None, async_op=True):
                del item, weight, key, async_op

                class _Work:
                    async def async_wait(self):
                        await release_put.wait()

                return _Work()

        class _OkRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                return {
                    "text": "ok",
                    "output_ids": [1],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 1,
                        "output_token_logprobs": [(-0.1, 1)],
                    },
                }

        entry, _ = self._make_entry(router_client=_OkRouter(), group_size=1)
        # Tiny pending budget still larger than the single small PayloadPart,
        # but much smaller than a cached media blob.
        big_png = b"\x89PNG\r\n\x1a\n" + (b"x" * 4096)

        async def _noop_write_failure(_key):
            return None

        writer = PayloadWriter(
            [_SlowChannel()],
            max_pending_bytes=16384,
            put_timeout_s=10.0,
            on_write_failure=_noop_write_failure,
            on_peer_failure=lambda _e: None,
        )
        entry.bind_runtime(
            agent_output_channel=entry._agent_output_channel, payload_writer=writer
        )

        async def _run():
            # Seed media_store with > max_pending_bytes while writer.pending_bytes == 0.
            from rlinf.workers.rollout.session_server.media_store import (
                decode_and_hash_images,
            )

            for i in range(6):
                blob = b"\x89PNG\r\n\x1a\n" + bytes([i]) * 4096
                entry._media_store.commit_prepared(
                    "other:0",
                    decode_and_hash_images([_mm_b64(blob)]),
                    base_url="http://127.0.0.1:8030",
                )
            assert entry.multimodal_storage_bytes()[1] > writer._max_pending_bytes

            sid = (
                await entry.create_session(
                    {"group_id": 77, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            # Must return promptly without blocking on release_put.
            resp = await asyncio.wait_for(
                entry.generate(
                    sid,
                    {
                        "text": "U0",
                        "input_ids": [1, 2],
                        "image_data": [_mm_b64(big_png)],
                    },
                ),
                timeout=2.0,
            )
            assert resp.status_code == 200
            release_put.set()
            await writer.flush()

        asyncio.run(_run())

    def test_ipv6_wildcard_media_base_url(self, monkeypatch):
        import ray.util

        worker = SessionServerWorker.__new__(SessionServerWorker)
        worker._host = "::"
        worker._port = 8030
        monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "fd00::1")
        assert worker._get_media_base_url() == "http://[fd00::1]:8030"
        assert worker.get_server_address() == "[fd00::1]:8030"

        def _boom():
            raise RuntimeError("ray not initialized")

        monkeypatch.setattr(ray.util, "get_node_ip_address", _boom)
        assert worker._get_media_base_url() == "http://[::1]:8030"

    def test_sglang_content_hash_hook(self):
        pytest.importorskip("sglang.srt.managers.tokenizer_manager")
        from rlinf.hybrid_engines.sglang.common.tokenizer_manager import (
            TokenizerManager,
        )

        dig = _mm_sha256(_MM_PNG_A)
        req = SimpleNamespace(
            image_data=[f"http://127.0.0.1:8030/media/{dig}", _mm_b64(_MM_PNG_B)],
            mm_content_hashes=None,
        )
        TokenizerManager._normalize_mm_content_hashes(req)
        assert req.mm_content_hashes == [f"sha256:{dig}", None]

    def test_multimodal_assembly_with_topk_score_centering(self):
        import base64

        from rlinf.algorithms.score_centering import (
            build_score_centering_kwargs,
            gather_train_head_logprobs,
        )
        from rlinf.workers.rollout.session_server.assembly import assemble_group_payload
        from rlinf.workers.rollout.session_server.payload import (
            GroupPayload,
            PayloadPart,
        )

        class _FakeIP:
            merge_size = 1

            def __call__(self, *, images, return_tensors="pt", device=None):
                del return_tensors, device
                return {
                    "pixel_values": torch.ones((len(images), 3)),
                    "image_grid_thw": torch.tensor([[1, 1, 1]] * len(images)),
                }

        class _FakeProc:
            image_token_id = 1
            image_processor = _FakeIP()

        img0_bytes = base64.b64decode(_mm_real_png_b64((10, 20, 30)))
        h0 = _mm_sha256(img0_bytes)
        parts = [
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=0,
                input_ids=[1, 2],
                output_ids=[4, 5],
                logprobs=[-0.2, -0.3],
                topk_ids=[[4, 1], [5, 2]],
                topk_logprobs=[[-0.2, -1.5], [-0.3, -1.7]],
                version_start=1,
                weight_version=1,
                finish_reason={"type": "stop"},
                image_hashes=[h0],
                prompt_tokens=2,
            ),
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=1,
                input_ids=[1, 2, 4, 5, 3, 8],
                output_ids=[6, 7],
                logprobs=[-0.4, -0.5],
                topk_ids=[[6, 3], [7, 0]],
                topk_logprobs=[[-0.4, -1.6], [-0.5, -1.8]],
                version_start=1,
                weight_version=2,
                finish_reason={"type": "stop"},
                image_hashes=[h0],
                prompt_tokens=6,
            ),
            PayloadPart(
                group_id=9,
                traj_index=-1,
                turn_index=-1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=1,
                weight_version=2,
                finish_reason={},
                last=True,
                rewards=[1.0],
                verdicts={
                    0: {
                        "kept_lens": {0: 2, 1: 1},
                        "continues_prev": [False, True],
                        "is_end": {0: False, 1: True},
                        "not_training": {},
                        "extra_fields_train": {},
                        "fold_trajectory": True,
                    }
                },
            ),
        ]
        result = assemble_group_payload(
            GroupPayload(group_id=9, image_blobs={h0: img0_bytes}, parts=parts),
            return_logprobs=False,
            expect_topk=True,
            processor=_FakeProc(),
        )
        assert result.rollout_logprobs is None
        assert result.response_mask == [[False, False, True, True, False, False, True]]
        assert result.rollout_topk_ids == [[[4, 1], [5, 2], [6, 3]]]
        assert result.rollout_topk_logprobs == [
            [
                pytest.approx([-0.2, -1.5]),
                pytest.approx([-0.3, -1.7]),
                pytest.approx([-0.4, -1.6]),
            ]
        ]

        actor_batch = result.to_actor_batch()
        logits = torch.randn(1, 7, 16, requires_grad=True)
        train_heads = gather_train_head_logprobs(
            logits,
            actor_batch["response_mask"],
            actor_batch["rollout_topk_ids"],
            lengths=[7],
            packed=False,
        )
        assert train_heads[0].shape == (3, 2)
        sc_kwargs = build_score_centering_kwargs(
            torch.zeros(1, 7, dtype=torch.float32),
            actor_batch["response_mask"][0].unsqueeze(0),
            train_heads,
            actor_batch["rollout_topk_logprobs"],
            device=torch.device("cpu"),
        )
        assert sc_kwargs["sc_correction"].shape == (1, 7)

        # Missing top-K on multimodal parts fails fast when expect_topk=True.
        parts[1].topk_ids = None
        parts[1].topk_logprobs = None
        with pytest.raises(AssertionError, match="missing topk_ids"):
            assemble_group_payload(
                GroupPayload(group_id=9, image_blobs={h0: img0_bytes}, parts=parts),
                return_logprobs=False,
                expect_topk=True,
                processor=_FakeProc(),
            )

    def test_multimodal_rejects_verify_assembly(self):
        """session_server.verify_assembly=True fails fast on multimodal turns."""

        class _NeverCalledRouter:
            def __init__(self):
                self.calls = 0

            async def async_post(self, path, payload, **kwargs):
                del path, payload, kwargs
                self.calls += 1
                raise AssertionError("router should not be called")

        router = _NeverCalledRouter()
        entry, _ = self._make_entry(
            router_client=router,
            verify_assembly=True,
        )

        async def _run():
            created = await entry.create_session(
                {"group_id": 1, "traj_index": 0, "group_size": 1, "task_name": "mm"}
            )
            sid = created.content["session_id"]
            resp = await entry.generate(
                sid,
                {"text": "turn 0", "input_ids": [1, 2]},
            )
            assert resp.status_code == 400
            assert "verify_assembly" in resp.content["error"]
            assert router.calls == 0

        asyncio.run(_run())


class TestMultimodalChatAndSegmentFolding:
    """Pure-Python unit tests for multimodal /v1/chat/completions, segment folding,
    write-side validation, and session_server config validation."""

    @staticmethod
    def _make_png(width: int, height: int, color: tuple[int, int, int]) -> bytes:
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def _png_data_url(raw: bytes) -> str:
        return "data:image/png;base64," + _mm_b64(raw)

    @staticmethod
    def _make_part(
        group_id: int,
        turn_index: int,
        input_ids: list[int],
        output_ids: list[int],
        logprobs: Optional[list[float]],
        *,
        version_start: int = 1,
        weight_version: int = 1,
        image_hashes: Optional[list[str]] = None,
        new_images: Optional[dict[str, bytes]] = None,
        last: bool = False,
        rewards: Optional[list[float]] = None,
        verdicts: Optional[dict[int, dict]] = None,
    ) -> PayloadPart:
        return PayloadPart(
            group_id=group_id,
            traj_index=0,
            turn_index=turn_index,
            input_ids=input_ids,
            output_ids=output_ids,
            logprobs=logprobs,
            version_start=0 if last else version_start,
            weight_version=0 if last else weight_version,
            finish_reason={} if last else {"type": "stop"},
            image_hashes=image_hashes,
            new_images=new_images,
            last=last,
            rewards=rewards,
            verdicts=verdicts,
        )

    @staticmethod
    def _make_vision_chat():
        import re

        specials = (
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
            "<|video_pad|>",
            "\n",
        )
        special_re = re.compile("(" + "|".join(re.escape(s) for s in specials) + ")")

        class _StubVisionTokenizer:
            def __init__(self) -> None:
                self._s2i: dict[str, int] = {
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "<|endoftext|>": 3,
                    "<|vision_start|>": 10,
                    "<|image_pad|>": 11,
                    "<|vision_end|>": 12,
                    "<|video_pad|>": 13,
                    "\n": 14,
                }
                self._i2s: dict[int, str] = {v: k for k, v in self._s2i.items()}
                self._next_id = 100
                self.unk_token_id = 0
                self.eos_token_id = 2

            def _intern(self, piece: str) -> int:
                if piece not in self._s2i:
                    self._s2i[piece] = self._next_id
                    self._i2s[self._next_id] = piece
                    self._next_id += 1
                return self._s2i[piece]

            def get_vocab(self) -> dict[str, int]:
                return dict(self._s2i)

            def convert_tokens_to_ids(self, token):
                if isinstance(token, list):
                    return [self._s2i.get(t, self.unk_token_id) for t in token]
                return self._s2i.get(token, self.unk_token_id)

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                ids: list[int] = []
                for seg in special_re.split(text):
                    if not seg:
                        continue
                    if seg in self._s2i:
                        ids.append(self._s2i[seg])
                    else:
                        for piece in re.findall(r"\S+| +", seg):
                            ids.append(self._intern(piece))
                return ids

            def decode(
                self,
                ids: list[int],
                skip_special_tokens: bool = False,
                spaces_between_special_tokens: bool = True,
            ) -> str:
                del spaces_between_special_tokens
                special_ids = {1, 2, 3, 10, 11, 12, 13}
                return "".join(
                    self._i2s.get(tid, "")
                    for tid in ids
                    if not (skip_special_tokens and tid in special_ids)
                )

            def apply_chat_template(
                self,
                messages: list[dict],
                *,
                tools=None,
                add_generation_prompt: bool = False,
                tokenize: bool = True,
                return_dict: bool = False,
                **kwargs,
            ) -> list[int]:
                del tools, return_dict, kwargs
                assert tokenize is True
                rendered: list[str] = []
                for msg in messages:
                    content = msg.get("content")
                    if isinstance(content, list):
                        body = "".join(
                            "<|vision_start|><|image_pad|><|vision_end|>"
                            if "image_url" in item or item.get("type") == "image_url"
                            else str(item.get("text", ""))
                            for item in content
                        )
                    else:
                        body = str(content or "")
                    rendered.append(f"<|im_start|>{msg['role']}\n{body}<|im_end|>\n")
                if add_generation_prompt:
                    rendered.append("<|im_start|>assistant\n")
                return self.encode("".join(rendered))

        class _StubImageProcessor:
            def __init__(self, patch_size: int = 16, merge_size: int = 2) -> None:
                self.patch_size = patch_size
                self.merge_size = merge_size
                self.size = {
                    "shortest_edge": 56 * 56,
                    "longest_edge": 16 * 16 * 4 * 12800,
                }

            def __call__(self, images, return_tensors="pt", size=None, device="cpu"):
                del return_tensors, size, device
                img = images[0]
                factor = self.patch_size * self.merge_size
                grid_h = max(1, round(img.height / factor)) * self.merge_size
                grid_w = max(1, round(img.width / factor)) * self.merge_size
                return {
                    "pixel_values": torch.zeros(
                        (grid_h * grid_w, 8), dtype=torch.float32
                    ),
                    "image_grid_thw": torch.tensor(
                        [[1, grid_h, grid_w]], dtype=torch.long
                    ),
                }

        from rlinf.agents.tokenization.agentic_tokenizer import Qwen35AgenticTokenizer
        from rlinf.workers.rollout.session_server.chat_completions import (
            ChatCompletions,
        )

        tok = _StubVisionTokenizer()
        proc = SimpleNamespace(
            tokenizer=tok, image_processor=_StubImageProcessor(16, 2)
        )
        agentic = Qwen35AgenticTokenizer.__new__(Qwen35AgenticTokenizer)
        agentic.tokenizer = tok
        agentic.chat_template_kwargs = {}
        agentic.reasoning_start_token_id = None
        agentic.reasoning_end_token_id = None
        return ChatCompletions(agentic, "qwen3.5-stub"), proc

    def test_multimodal_chat_three_turns_tito_and_folding_segment_split(self):
        from rlinf.agents.tokenization.agentic_tokenizer import (
            AgenticTokenizer,
            agentic_tokenizer_tool_call_parser,
        )
        from rlinf.workers.rollout.session_server.chat_completions import (
            ChatCheckpoint,
        )

        chat, proc = self._make_vision_chat()
        tok = proc.tokenizer
        assert agentic_tokenizer_tool_call_parser("qwen35") == "qwen3_coder"
        assert chat._tokenizer.stop_token_ids() == [2, 3]
        assert AgenticTokenizer(tok).stop_token_ids() == []

        img1 = self._make_png(64, 64, (255, 0, 0))  # 2x2 = 4 tokens
        img2 = self._make_png(96, 64, (0, 255, 0))  # 3x2 = 6 tokens
        img3 = self._make_png(64, 96, (0, 0, 255))  # 2x3 = 6 tokens
        img4 = self._make_png(128, 64, (255, 255, 0))  # 4x2 = 8 tokens

        msg1 = [
            {"role": "system", "content": [{"type": "text", "text": "sys"}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": self._png_data_url(img1)},
                    },
                    {"type": "text", "text": "task"},
                ],
            },
        ]
        r1 = chat.render(None, [], msg1, tools=None)
        assert r1.rollback is False and r1.image_bytes == [img1]
        pos1 = [i for i, t in enumerate(r1.input_ids) if t == 11]
        assert len(pos1) == 1
        assert r1.input_ids[pos1[0] - 1] == 10 and r1.input_ids[pos1[0] + 1] == 12
        assert "base64" not in json.dumps(r1.messages)

        out1 = tok.encode("Action: click1") + [tok.eos_token_id]
        conv1 = ChatConversation(
            messages=[*r1.messages, {"role": "assistant", "content": "Action: click1"}],
            tools=None,
            checkpoint=ChatCheckpoint([], None, None, None, None),
            image_hashes=r1.image_hashes,
        )

        # Turn 2 echoes assistant content wrapped in <think>\n\n</think>\n\n
        msg2 = [
            *msg1,
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "<think>\n\n</think>\n\nAction: click1"}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<tool_response>\n"},
                    {
                        "type": "image_url",
                        "image_url": {"url": self._png_data_url(img2)},
                    },
                    {"type": "text", "text": "\n</tool_response>"},
                ],
            },
        ]
        r2 = chat.render(conv1, r1.input_ids + out1, msg2, tools=None)
        assert r2.input_ids[: len(r1.input_ids) + len(out1)] == r1.input_ids + out1
        assert r2.image_bytes == [img1, img2]
        pos2 = [i for i, t in enumerate(r2.input_ids) if t == 11]
        assert len(pos2) == 2 and pos2[0] == pos1[0]
        assert r2.input_ids[pos2[1] - 1] == 10 and r2.input_ids[pos2[1] + 1] == 12
        rec2 = new_turn_record(
            r2.input_ids,
            r1.input_ids,
            out1,
            None,
            image_hashes=r2.image_hashes,
            previous_image_hashes=r1.image_hashes,
        )
        assert rec2.continues_prev is None

        out2 = tok.encode("Action: click2") + [tok.eos_token_id]
        conv2 = ChatConversation(
            messages=[*r2.messages, {"role": "assistant", "content": "Action: click2"}],
            tools=None,
            checkpoint=ChatCheckpoint(
                list(conv1.messages),
                list(r1.input_ids),
                list(out1),
                None,
                list(r1.image_hashes or []),
            ),
            image_hashes=r2.image_hashes,
        )
        # Retry of turn 2 rolls back and reproduces exact compact tokens and hashes.
        r2_retry = chat.render(conv2, r2.input_ids + out2, msg2, tools=None)
        assert r2_retry.rollback is True
        assert r2_retry.input_ids == r2.input_ids
        assert r2_retry.image_hashes == r2.image_hashes

        # Turn 3 continues; Turn 4 folds away img1 -> forces full re-render & split.
        msg3 = [
            *msg2,
            {"role": "assistant", "content": "Action: click2"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": self._png_data_url(img3)},
                    }
                ],
            },
        ]
        r3 = chat.render(conv2, r2.input_ids + out2, msg3, tools=None)
        assert r3.input_ids[: len(r2.input_ids) + len(out2)] == r2.input_ids + out2
        out3 = tok.encode("Action: click3") + [tok.eos_token_id]
        conv3 = ChatConversation(
            messages=[*r3.messages, {"role": "assistant", "content": "Action: click3"}],
            tools=None,
            checkpoint=None,
            image_hashes=r3.image_hashes,
        )
        msg4_folded = [
            {"role": "system", "content": [{"type": "text", "text": "sys"}]},
            {"role": "user", "content": [{"type": "text", "text": "task"}]},
            msg2[2],
            msg2[3],
            msg3[4],
            msg3[5],
            {"role": "assistant", "content": "Action: click3"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": self._png_data_url(img4)},
                    }
                ],
            },
        ]
        r4 = chat.render(conv3, r3.input_ids + out3, msg4_folded, tools=None)
        assert r4.image_bytes == [img2, img3, img4]
        assert sum(1 for t in r4.input_ids if t == 11) == 3
        rec4 = new_turn_record(
            r4.input_ids,
            r3.input_ids,
            out3,
            None,
            image_hashes=r4.image_hashes,
            previous_image_hashes=r3.image_hashes,
        )
        assert rec4.continues_prev is False

    def test_multimodal_chat_rejects_literal_visual_tokens_and_bad_urls(self):
        from rlinf.agents.tokenization.agentic_tokenizer import AgenticTokenizer
        from rlinf.workers.rollout.session_server.chat_completions import (
            ChatCompletions,
        )

        chat, _ = self._make_vision_chat()
        img_item = {
            "type": "image_url",
            "image_url": {"url": self._png_data_url(self._make_png(64, 64, (1, 2, 3)))},
        }

        with pytest.raises(ValueError, match="Literal visual special token"):
            chat.render(
                None,
                [],
                [
                    {
                        "role": "user",
                        "content": [
                            img_item,
                            {"type": "text", "text": "spoof <|image_pad|> text"},
                        ],
                    }
                ],
                tools=None,
            )

        # On a VLM tokenizer, even text-only conversations reject literal visual
        # special tokens so stray markers can never reach downstream VLM forward().
        prior_mm_conv = ChatConversation(
            messages=[{"role": "user", "content": "prev"}],
            tools=None,
            checkpoint=None,
            image_hashes=["a" * 64],
        )
        with pytest.raises(ValueError, match="Literal visual special token"):
            chat.render(
                prior_mm_conv,
                [1, 2],
                [{"role": "user", "content": "text-only <|image_pad|> spoof"}],
                tools=None,
            )
        with pytest.raises(ValueError, match="Literal visual special token"):
            chat.render(
                None,
                [],
                [{"role": "user", "content": "literal <|image_pad|> in text-only run"}],
                tools=None,
            )

        with pytest.raises(ValueError, match="http/https URLs are not supported"):
            chat.render(
                None,
                [],
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.com/a.png"},
                            }
                        ],
                    }
                ],
                tools=None,
            )

        class _TextOnlyTokenizer:
            unk_token_id = 0

            def convert_tokens_to_ids(self, _tok):
                return 0

            def apply_chat_template(self, messages, **_kwargs):
                return [1, 2, 3]

        text_only_chat = ChatCompletions(
            AgenticTokenizer(_TextOnlyTokenizer()), "text-only"
        )
        assert (
            text_only_chat.render(
                None,
                [],
                [{"role": "user", "content": "literal <|image_pad|> in text-only run"}],
                tools=None,
            ).image_hashes
            is None
        )
        with pytest.raises(ValueError, match="vision-language tokenizer"):
            text_only_chat.render(
                None,
                [],
                [{"role": "user", "content": [img_item]}],
                tools=None,
            )

    def test_segment_folding_assembly_multimodal_and_text(self):
        _, proc = self._make_vision_chat()
        img1 = self._make_png(64, 64, (10, 20, 30))  # 4 tokens
        img2 = self._make_png(96, 64, (40, 50, 60))  # 6 tokens
        h1, h2 = _mm_sha256(img1), _mm_sha256(img2)

        # Segment 1: turns 0 + 1 continuous; Segment 2: turn 2 folded rewrite.
        in0, out0 = [1, 10, 11, 12, 20], [30, 31]
        in1, out1 = in0 + out0 + [10, 11, 12, 21], [32, 33, 34]
        in2, out2 = [1, 10, 11, 12, 22], [35, 36]
        expanded_in0 = [1, 10, 11, 11, 11, 11, 12, 20]
        expanded_in1 = expanded_in0 + out0 + [10, 11, 11, 11, 11, 11, 11, 12, 21]
        expanded_in2 = [1, 10, 11, 11, 11, 11, 11, 11, 12, 22]

        parts = [
            self._make_part(
                9, 0, in0, out0, [-0.1, -0.2], image_hashes=[h1], new_images={h1: img1}
            ),
            self._make_part(
                9,
                1,
                in1,
                out1,
                [-0.3, -0.4, -0.5],
                weight_version=2,
                image_hashes=[h1, h2],
                new_images={h2: img2},
            ),
            self._make_part(
                9,
                2,
                in2,
                out2,
                [-0.6, -0.7],
                version_start=2,
                weight_version=2,
                image_hashes=[h2],
            ),
            self._make_part(
                9,
                0,
                [],
                [],
                None,
                last=True,
                rewards=[1.0],
                verdicts={
                    0: {
                        "kept_lens": {0: 2, 1: 3, 2: 2},
                        "continues_prev": [False, True, False],
                        "is_end": {0: False, 1: False, 2: True},
                        "extra_fields_train": {"turn_tag": ["seg0", "seg0", "seg1"]},
                    }
                },
            ),
        ]
        collector = PayloadCollector()
        emitted = [item for part in parts for item in collector.collect(part, key=9)]
        assert len(emitted) == 1
        _, group_payload = emitted[0]
        assert set(group_payload.image_blobs) == {h1, h2}
        assert all(p.new_images is None for p in group_payload.parts)

        cache: dict[Any, Any] = {}
        assembled = assemble_group_payload(
            group_payload,
            return_logprobs=True,
            merge_continuous_turns="auto",
            processor=proc,
            image_cache=cache,
        )
        assert assembled.num_sequence == 2
        assert assembled.input_ids == [expanded_in1 + out1, expanded_in2 + out2]
        assert assembled.prompt_lengths == [len(expanded_in0), len(expanded_in2)]
        assert assembled.response_lengths == [
            len(expanded_in1 + out1) - len(expanded_in0),
            len(out2),
        ]
        assert assembled.response_mask is not None
        assert [i for i, m in enumerate(assembled.response_mask[0]) if m] == [
            8,
            9,
            19,
            20,
            21,
        ]
        assert assembled.rollout_logprobs[0][0:2] == [-0.1, -0.2]
        assert assembled.rollout_logprobs[0][
            2 : len(expanded_in1) - len(expanded_in0)
        ] == [0.0] * (len(expanded_in1) - len(expanded_in0) - 2)
        assert assembled.rollout_logprobs[0][-3:] == [-0.3, -0.4, -0.5]
        assert assembled.version_start == [1, 2] and assembled.version_end == [2, 2]
        assert assembled.is_end == [False, True]
        assert assembled.extra_fields_train == {"turn_tag": ["seg0", "seg1"]}
        mm0, mm1 = assembled.multi_modal_inputs
        assert isinstance(mm0["pixel_values"], torch.Tensor)
        assert tuple(mm0["pixel_values"].shape) == (40, 8)
        assert tuple(mm0["image_grid_thw"].shape) == (2, 3)
        assert mm0["mm_token_type_ids"].dtype == torch.long
        assert int(mm0["mm_token_type_ids"].sum().item()) == 10
        assert isinstance(mm1["pixel_values"], torch.Tensor)
        assert tuple(mm1["pixel_values"].shape) == (24, 8)
        assert int(mm1["mm_token_type_ids"].sum().item()) == 6
        assert len(cache) == 2

        # extra_fields_train values that vary within a single merged segment fail loudly.
        bad_extra_fin = PayloadPart(
            group_id=9,
            traj_index=0,
            turn_index=0,
            input_ids=[],
            output_ids=[],
            logprobs=None,
            version_start=0,
            weight_version=0,
            finish_reason={},
            last=True,
            rewards=[1.0],
            verdicts={
                0: {
                    "kept_lens": {0: 2, 1: 3, 2: 2},
                    "continues_prev": [False, True, False],
                    "is_end": {0: False, 1: False, 2: True},
                    "extra_fields_train": {"turn_tag": ["t0", "t1", "t2"]},
                }
            },
        )
        bad_extra_payload = GroupPayload(
            group_id=9,
            parts=[*group_payload.parts[:-1], bad_extra_fin],
            image_blobs=dict(group_payload.image_blobs),
        )
        with pytest.raises(ValueError, match="varies across turns"):
            assemble_group_payload(
                bad_extra_payload,
                return_logprobs=True,
                merge_continuous_turns="auto",
                processor=proc,
                image_cache=cache,
            )

        # Prompt-token parity check verifies expanded visual length against rollout prompt_tokens.
        group_payload.parts[1].prompt_tokens = len(expanded_in1)
        assemble_group_payload(
            group_payload,
            return_logprobs=True,
            merge_continuous_turns="auto",
            processor=proc,
            image_cache=cache,
        )
        group_payload.parts[1].prompt_tokens = len(expanded_in1) + 5
        for merge_mode in ("auto", False):
            with pytest.raises(ValueError, match="prompt_tokens"):
                assemble_group_payload(
                    group_payload,
                    return_logprobs=True,
                    merge_continuous_turns=merge_mode,
                    processor=proc,
                    image_cache=cache,
                )
        group_payload.parts[1].prompt_tokens = None

        # Per-turn mode (merge_continuous_turns=False) also expands compact turns.
        unmerged = assemble_group_payload(
            group_payload,
            return_logprobs=True,
            merge_continuous_turns=False,
            processor=proc,
            image_cache=cache,
        )
        assert unmerged.num_sequence == 3

        # fold_trajectory=True with 1-element extra_fields_train broadcasts cleanly
        # when merge_continuous_turns=False splits per turn.
        folded_single_extra_fin = PayloadPart(
            group_id=9,
            traj_index=0,
            turn_index=0,
            input_ids=[],
            output_ids=[],
            logprobs=None,
            version_start=0,
            weight_version=0,
            finish_reason={},
            last=True,
            rewards=[1.0],
            verdicts={
                0: {
                    "kept_lens": {0: 2, 1: 3, 2: 2},
                    "continues_prev": [False, True, False],
                    "is_end": {0: False, 1: False, 2: True},
                    "fold_trajectory": True,
                    "extra_fields_train": {"idx_to_sub_traj": [0]},
                }
            },
        )
        unmerged_broadcast = assemble_group_payload(
            GroupPayload(
                group_id=9,
                parts=[*group_payload.parts[:-1], folded_single_extra_fin],
                image_blobs=dict(group_payload.image_blobs),
            ),
            return_logprobs=True,
            merge_continuous_turns=False,
            processor=proc,
            image_cache=cache,
        )
        assert unmerged_broadcast.extra_fields_train == {"idx_to_sub_traj": [0, 0, 0]}
        assert unmerged.input_ids == [
            expanded_in0 + out0,
            expanded_in1 + out1,
            expanded_in2 + out2,
        ]
        assert unmerged.prompt_lengths == [
            len(expanded_in0),
            len(expanded_in1),
            len(expanded_in2),
        ]
        assert unmerged.response_lengths == [2, 3, 2]
        assert unmerged.rollout_logprobs == [
            [-0.1, -0.2],
            [-0.3, -0.4, -0.5],
            [-0.6, -0.7],
        ]
        assert [
            int(m["mm_token_type_ids"].sum().item())
            for m in unmerged.multi_modal_inputs
        ] == [4, 10, 6]

        # Continuous-segment folding also aligns top-K ids/logprobs with response_mask.
        parts[0].topk_ids, parts[0].topk_logprobs = (
            [[30, 1], [31, 2]],
            [[-0.1, -1.1], [-0.2, -1.2]],
        )
        parts[1].topk_ids, parts[1].topk_logprobs = (
            [[32, 3], [33, 4], [34, 5]],
            [[-0.3, -1.3], [-0.4, -1.4], [-0.5, -1.5]],
        )
        parts[2].topk_ids, parts[2].topk_logprobs = (
            [[35, 6], [36, 7]],
            [[-0.6, -1.6], [-0.7, -1.7]],
        )
        assembled_topk = assemble_group_payload(
            group_payload,
            return_logprobs=True,
            expect_topk=True,
            merge_continuous_turns="auto",
            processor=proc,
            image_cache=cache,
        )
        assert assembled_topk.rollout_topk_ids == [
            [[30, 1], [31, 2], [32, 3], [33, 4], [34, 5]],
            [[35, 6], [36, 7]],
        ]
        assert assembled_topk.rollout_topk_logprobs == [
            [[-0.1, -1.1], [-0.2, -1.2], [-0.3, -1.3], [-0.4, -1.4], [-0.5, -1.5]],
            [[-0.6, -1.6], [-0.7, -1.7]],
        ]
        assert [len(ids) for ids in assembled_topk.rollout_topk_ids] == [
            sum(mask) for mask in assembled_topk.response_mask
        ]

    def test_agentic_entry_multimodal_chat_dedup_media_urls_and_logit_bias(
        self, tmp_path
    ):
        import copy

        chat, proc = self._make_vision_chat()
        tok = proc.tokenizer
        img1 = self._make_png(64, 64, (11, 22, 33))
        img2 = self._make_png(96, 64, (44, 55, 66))
        h1, h2 = _mm_sha256(img1), _mm_sha256(img2)

        model_dir = tmp_path / "stub_vlm"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "vision_start_token_id": 10,
                    "image_token_id": 11,
                    "vision_end_token_id": 12,
                    "video_token_id": 13,
                }
            ),
            encoding="utf-8",
        )

        forwarded_calls: list[dict] = []

        class _Backend:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                forwarded_calls.append(copy.deepcopy(body))
                reply_ids = tok.encode(f"act{len(forwarded_calls)}") + [
                    tok.eos_token_id
                ]
                return {
                    "output_ids": reply_ids,
                    "meta_info": {
                        "finish_reason": {"type": "stop", "matched": tok.eos_token_id},
                        "weight_version": 1,
                        "output_token_logprobs": [[-0.1, tid] for tid in reply_ids],
                        "cached_tokens": 0,
                    },
                }

        # Default suppress_visual_special_tokens=False must NOT inject logit_bias.
        default_entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_Backend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
        )
        assert default_entry._visual_logit_bias == {}
        assert "logit_bias" not in default_entry._merged_sampling_params(None)

        # Opting in via suppress_visual_special_tokens=True injects logit_bias.
        entry, emitted_parts = TestMultimodalSessionServer._make_entry(
            router_client=_Backend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
            suppress_visual_special_tokens=True,
        )
        entry._chat_entry = chat

        async def _run():
            sid = (
                await entry.create_session(
                    {"group_id": 5, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            msg1 = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": self._png_data_url(img1)},
                        },
                        {"type": "text", "text": "step1"},
                    ],
                }
            ]
            resp1 = await entry.chat_completions(sid, {"messages": msg1})
            assert resp1.status_code == 200
            msg2 = [
                *msg1,
                resp1.content["choices"][0]["message"],
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": self._png_data_url(img2)},
                        }
                    ],
                },
            ]
            resp2 = await entry.chat_completions(sid, {"messages": msg2})
            assert resp2.status_code == 200

        asyncio.run(_run())
        assert len(forwarded_calls) == 2
        for call in forwarded_calls:
            assert "custom_labels" not in call
            assert call["sampling_params"]["stop_token_ids"] == [2, 3]
            for tid in ("10", "11", "13"):
                assert call["sampling_params"]["logit_bias"][tid] == -100.0
        assert sum(1 for t in forwarded_calls[0]["input_ids"] if t == 11) == 1
        assert sum(1 for t in forwarded_calls[1]["input_ids"] if t == 11) == 2
        assert len(forwarded_calls[0]["image_data"]) == 1
        assert not forwarded_calls[0]["image_data"][0].startswith("http://")
        assert (
            forwarded_calls[1]["image_data"][0] == f"http://127.0.0.1:8030/media/{h1}"
        )
        assert not forwarded_calls[1]["image_data"][1].startswith("http://")
        served_resp = entry.get_media(h1)
        assert served_resp.status_code == 200 and served_resp.content == img1
        assert served_resp.media_type == "image/png"
        assert [p.new_images for p in emitted_parts] == [{h1: img1}, {h2: img2}]

    def test_session_server_multimodal_config_validation(self):
        from rlinf.config import (
            validate_score_centering_cfg,
            validate_session_server_cfg,
        )

        validated = validate_session_server_cfg(
            OmegaConf.create({"session_server": {"enable": False}})
        )
        assert validated.session_server.merge_continuous_turns == "auto"
        assert validated.session_server.suppress_visual_special_tokens is False

        invalid_cases = [
            (
                {"merge_continuous_turns": "sometimes"},
                "session_server.merge_continuous_turns",
            ),
            (
                {"suppress_visual_special_tokens": None},
                "session_server.suppress_visual_special_tokens",
            ),
            (
                {"suppress_visual_special_tokens": "true"},
                "session_server.suppress_visual_special_tokens",
            ),
        ]
        for ss_overrides, err_pat in invalid_cases:
            with pytest.raises(ValueError, match=err_pat):
                validate_session_server_cfg(
                    OmegaConf.create(
                        {"session_server": {"enable": False, **ss_overrides}}
                    )
                )

        # suppress_visual_special_tokens=True cannot combine with score_centering=True.
        sc_cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning"},
                "actor": {"training_backend": "fsdp"},
                "agentloop": {"is_dynamic_rollout_batch": True},
                "algorithm": {
                    "score_centering": True,
                    "loss_type": "reinforce",
                    "sampling_params": {
                        "temperature": 1.0,
                        "do_sample": True,
                        "top_p": 1.0,
                        "top_k": -1,
                    },
                },
                "session_server": {
                    "enable": True,
                    "topk_log_probs": 4,
                    "suppress_visual_special_tokens": True,
                },
            }
        )
        with pytest.raises(ValueError, match="suppress_visual_special_tokens"):
            validate_score_centering_cfg(sc_cfg)

    def test_chat_completions_enforces_expanded_visual_length_and_usage(self, tmp_path):
        import copy

        chat, proc = self._make_vision_chat()
        tok = proc.tokenizer
        img = self._make_png(64, 64, (10, 20, 30))

        model_dir = tmp_path / "stub_vlm_len"
        model_dir.mkdir()
        # patch_size=16, merge_size=2 -> factor=32; min_pixels=65536 -> 64x64 expands to 64 visual tokens.
        (model_dir / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": "Qwen2VLImageProcessorFast",
                    "patch_size": 16,
                    "merge_size": 2,
                    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
                }
            ),
            encoding="utf-8",
        )

        forwarded_calls: list[dict] = []

        class _Backend:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                forwarded_calls.append(copy.deepcopy(body))
                reply_ids = [tok.eos_token_id]
                return {
                    "output_ids": reply_ids,
                    "meta_info": {
                        "finish_reason": {"type": "stop", "matched": tok.eos_token_id},
                        "weight_version": 1,
                        "prompt_tokens": 75,
                        "output_token_logprobs": [[-0.1, tok.eos_token_id]],
                        "cached_tokens": 32,
                    },
                }

        msg = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": self._png_data_url(img)},
                    },
                    {"type": "text", "text": "go"},
                ],
            }
        ]
        # 1. Compact length < 50, but expanded visual length (>64) exceeds seq_length=50 -> 400.
        tight_entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_Backend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
            seq_length=50,
        )
        tight_entry._chat_entry = chat

        async def _run_tight():
            sid = (
                await tight_entry.create_session(
                    {"group_id": 1, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            return await tight_entry.chat_completions(sid, {"messages": msg})

        tight_resp = asyncio.run(_run_tight())
        assert tight_resp.status_code == 400
        assert tight_resp.content["error"]["code"] == "context_length_exceeded"
        assert forwarded_calls == []

        # 2. With seq_length=100, max_new_tokens is capped against expanded prompt len and usage reports engine prompt_tokens.
        fit_entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_Backend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
            seq_length=100,
        )
        fit_entry._chat_entry = chat

        async def _run_fit():
            sid = (
                await fit_entry.create_session(
                    {"group_id": 2, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            return await fit_entry.chat_completions(
                sid, {"messages": msg, "max_tokens": 80}
            )

        fit_resp = asyncio.run(_run_fit())
        assert fit_resp.status_code == 200
        assert len(forwarded_calls) == 1
        compact_len = len(forwarded_calls[0]["input_ids"])
        expanded_len = compact_len + 63
        assert (
            forwarded_calls[0]["sampling_params"]["max_new_tokens"]
            == 100 - expanded_len
        )
        assert fit_resp.content["usage"]["prompt_tokens"] == 75
        assert fit_resp.content["usage"]["total_tokens"] == 76

    def test_literal_visual_tokens_rejected_in_untyped_text_reasoning_and_tool_calls(
        self,
    ):
        chat, _ = self._make_vision_chat()
        img = self._make_png(32, 32, (1, 2, 3))
        img_part = {"type": "image_url", "image_url": {"url": self._png_data_url(img)}}

        bad_conversations = [
            # Untyped {"text": ...} block without "type": "text"
            [{"role": "user", "content": [img_part, {"text": "hi <|vision_start|>"}]}],
            # reasoning_content carrying literal visual token
            [
                {"role": "user", "content": [img_part, {"type": "text", "text": "q"}]},
                {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_content": "saw <|image_pad|>",
                },
                {"role": "user", "content": "next"},
            ],
            # tool_calls arguments carrying literal visual token
            [
                {"role": "user", "content": [img_part, {"type": "text", "text": "q"}]},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "click",
                                "arguments": '{"text": "<|vision_start|>"}',
                            },
                        }
                    ],
                },
                {"role": "user", "content": "next"},
            ],
        ]
        for msgs in bad_conversations:
            with pytest.raises(ValueError, match="Literal visual special token"):
                chat.render(None, [], msgs, None)

    def test_image_processor_device_forwarding_actor_cache_and_span_boundaries(
        self, monkeypatch
    ):
        from rlinf.data.schema.reasoning_results import PayloadRef
        from rlinf.utils import multimodal as mm_mod
        from rlinf.workers.rollout.session_server.assembly import (
            receive_rollout_result,
        )

        # build_mm_token_type_ids accepts boundary spans [0, end) and [start, seq_len) with torch.long dtype.
        mm_types = mm_mod.build_mm_token_type_ids(10, [[0, 4], [6, 10]])
        assert mm_types.dtype == torch.long
        assert mm_types.tolist() == [
            1,
            1,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            1,
        ]
        for bad_span in ([-1, 4], [6, 11], [4, 4]):
            with pytest.raises(ValueError, match="within sequence length"):
                mm_mod.build_mm_token_type_ids(10, [bad_span])

        # Verify image_processor_device forwarding and image_cache reuse across deliveries.
        seen_devices: list[Any] = []
        img = self._make_png(64, 64, (7, 8, 9))
        img_hash = _mm_sha256(img)
        _, proc = self._make_vision_chat()

        orig_ip = proc.image_processor

        class _RecordingImageProcessor:
            patch_size = orig_ip.patch_size
            merge_size = orig_ip.merge_size
            size = orig_ip.size

            def __call__(self, images, return_tensors="pt", **kwargs):
                assert "size" not in kwargs
                seen_devices.append(kwargs.get("device", "<omitted>"))
                return orig_ip(images=images, return_tensors=return_tensors)

        proc.image_processor = _RecordingImageProcessor()

        def _make_group_payload(gid: int) -> GroupPayload:
            p0 = PayloadPart(
                group_id=gid,
                traj_index=0,
                turn_index=0,
                input_ids=[1, 10, 11, 12, 2],
                output_ids=[3, 4],
                logprobs=[-0.1, -0.2],
                version_start=1,
                weight_version=1,
                finish_reason={"type": "stop"},
                image_hashes=[img_hash],
            )
            fin = PayloadPart(
                group_id=gid,
                traj_index=0,
                turn_index=1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=1,
                weight_version=1,
                finish_reason={},
                last=True,
                rewards=[1.0],
                verdicts={
                    0: {
                        "kept_lens": {0: 2},
                        "continues_prev": [False],
                        "is_end": {0: True},
                        "not_training": {},
                        "extra_fields_train": {},
                    }
                },
            )
            return GroupPayload(
                group_id=gid, parts=[p0, fin], image_blobs={img_hash: img}
            )

        # Leaving image_processor_device unset omits the device kwarg (preserves processor default).
        assemble_group_payload(
            _make_group_payload(9),
            return_logprobs=True,
            processor=proc,
            image_processor_device=None,
            image_cache={},
        )
        assert seen_devices == ["<omitted>"]
        seen_devices.clear()

        shared_cache: dict[Any, Any] = {}
        for gid in (10, 11):
            assembled = assemble_group_payload(
                _make_group_payload(gid),
                return_logprobs=True,
                processor=proc,
                image_processor_device="cuda:0",
                image_cache=shared_cache,
            )
            assert assembled.multi_modal_inputs is not None
            assert assembled.multi_modal_inputs[0] is not None
        # Both groups shared image_cache -> only preprocessed once, with explicit device="cuda:0".
        assert seen_devices == ["cuda:0"]

        # receive_rollout_result fallback uses load_multimodal_processor when no factory is given.
        load_calls: list[Any] = []
        monkeypatch.setattr(
            mm_mod,
            "load_multimodal_processor",
            lambda cfg: (load_calls.append(cfg), proc)[1],
        )

        class _StubCh:
            def __init__(self, items):
                self._items = items
                self.removed = []

            def get(self, key=None):
                return self._items[key] if key is not None else self._items.pop(0)

            def remove_key(self, key=None, async_op=False):
                self.removed.append((key, async_op))

        seen_devices.clear()
        cfg = OmegaConf.create(
            {
                "algorithm": {"recompute_logprobs": False},
                "data": {"image_processor_device": "cuda:1", "pixel_dtype": 16},
                "session_server": {"merge_continuous_turns": "auto"},
            }
        )
        # Integer data.pixel_dtype (16) resolves to torch.float16 rather than CUDA device ordinal.
        actor_cache: dict[Any, Any] = {}
        for gid in (20, 21):
            in_ch = _StubCh(
                [
                    GroupDelivery(
                        group_id=gid,
                        task_name="vlm",
                        payload_ref=PayloadRef(locator="channel://Payload", key=gid),
                    )
                ]
            )
            pl_ch = _StubCh({gid: _make_group_payload(gid)})
            pl_ch.name = "Payload"
            res = receive_rollout_result(
                in_ch,
                [pl_ch],
                cfg,
                processor_factory=lambda: (
                    load_calls.append("factory"),
                    proc,
                )[1],
                image_cache=actor_cache,
            )
            assert res.multi_modal_inputs is not None
            assert isinstance(res.multi_modal_inputs[0]["pixel_values"], torch.Tensor)
            assert res.multi_modal_inputs[0]["pixel_values"].dtype == torch.float16
            assert res.multi_modal_inputs[0]["pixel_values"].device.type == "cpu"
        assert seen_devices == ["cuda:1"]
        assert all(
            pv.device.type == "cpu" and grid.device.type == "cpu"
            for pv, grid, _ in actor_cache.values()
        )

        # Fallback without processor_factory loads via load_multimodal_processor.
        in_ch = _StubCh(
            [
                GroupDelivery(
                    group_id=22,
                    task_name="vlm",
                    payload_ref=PayloadRef(locator="channel://Payload", key=22),
                )
            ]
        )
        pl_ch = _StubCh({22: _make_group_payload(22)})
        pl_ch.name = "Payload"
        res_fallback = receive_rollout_result(in_ch, [pl_ch], cfg)
        assert res_fallback.multi_modal_inputs is not None
        assert any(call is cfg for call in load_calls)

        # Leaving data.pixel_dtype unset preserves the processor default dtype
        # rather than reading actor.model.precision or rollout.model.precision.
        cfg_no_pixel_dtype = OmegaConf.create(
            {
                "algorithm": {"recompute_logprobs": False},
                "actor": {"model": {"precision": "bf16"}},
                "rollout": {"model": {"precision": "fp16"}},
                "session_server": {"merge_continuous_turns": "auto"},
            }
        )
        in_ch = _StubCh(
            [
                GroupDelivery(
                    group_id=23,
                    task_name="vlm",
                    payload_ref=PayloadRef(locator="channel://Payload", key=23),
                )
            ]
        )
        pl_ch = _StubCh({23: _make_group_payload(23)})
        pl_ch.name = "Payload"
        res_default_dtype = receive_rollout_result(
            in_ch,
            [pl_ch],
            cfg_no_pixel_dtype,
            processor_factory=lambda: proc,
        )
        assert res_default_dtype.multi_modal_inputs is not None
        assert (
            res_default_dtype.multi_modal_inputs[0]["pixel_values"].dtype
            == torch.float32
        )

    def test_hub_cache_pixel_policy_and_generated_visual_token_voids_multimodal_group(
        self, tmp_path, monkeypatch
    ):
        import base64

        from huggingface_hub import constants

        from rlinf.data.schema.reasoning_results import DiscardedGroup
        from rlinf.utils.multimodal import (
            build_image_token_estimator,
            get_image_placeholder_token_id_from_config_file,
            get_visual_special_token_ids_from_config_file,
        )

        # 1. Offline Hub cache fallback for config.json (nested) and preprocessor_config.json.
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
        repo = tmp_path / "models--rlinf--tiny-vlm"
        revision = "b" * 40
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(revision)
        snap = repo / "snapshots" / revision
        snap.mkdir(parents=True)
        (snap / "config.json").write_text(
            json.dumps(
                {
                    "vision_start_token_id": 10,
                    "vision_config": {"image_token_id": 11},
                    "text_config": {"video_token_id": 13},
                }
            ),
            encoding="utf-8",
        )
        (snap / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": "Qwen2VLImageProcessorFast",
                    "patch_size": 16,
                    "merge_size": 2,
                    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
                }
            ),
            encoding="utf-8",
        )
        model_id = "rlinf/tiny-vlm"
        assert get_visual_special_token_ids_from_config_file(model_id) == [10, 11, 13]
        assert get_image_placeholder_token_id_from_config_file(model_id) == 11
        estimator = build_image_token_estimator(model_id)
        assert estimator is not None
        # 64x64 with factor=32, min_pixels=65536 expands to 256x256 -> 64 visual tokens.
        assert estimator(self._make_png(64, 64, (1, 2, 3))) == 64

        # 2. Generating <|image_pad|> or <|vision_start|> in multimodal chat or
        #    token-ID /generate voids the group with HTTP 410 under default config.
        chat, proc = self._make_vision_chat()
        tok = proc.tokenizer
        img = self._make_png(64, 64, (1, 2, 3))
        img_uri = f"data:image/png;base64,{base64.b64encode(img).decode('ascii')}"

        async def _run() -> None:
            for idx, (mode, bad_tok) in enumerate(
                (("chat", 11), ("chat", 10), ("generate", 11), ("generate", 10))
            ):

                class _BadBackend:
                    def __init__(self, bad_id: int) -> None:
                        self._bad_id = bad_id

                    async def async_post(
                        self, path, body, headers=None, timeout_s=None
                    ):
                        del path, body, headers, timeout_s
                        out_ids = [self._bad_id, tok.eos_token_id]
                        return {
                            "output_ids": out_ids,
                            "meta_info": {
                                "finish_reason": {
                                    "type": "stop",
                                    "matched": tok.eos_token_id,
                                },
                                "weight_version": 1,
                                "output_token_logprobs": [[-0.1, t] for t in out_ids],
                                "cached_tokens": 0,
                            },
                        }

                reports: list[Any] = []
                entry, _ = TestMultimodalSessionServer._make_entry(
                    router_client=_BadBackend(bad_tok),
                    detokenize=False,
                    model={"model_path": model_id},
                    reports=reports,
                )
                entry._chat_entry = chat
                gid = 50 + idx
                open_resp = await entry.create_session(
                    {
                        "group_id": gid,
                        "task_name": "vlm",
                        "group_size": 1,
                        "traj_index": 0,
                    }
                )
                sid = open_resp.content["session_id"]
                if mode == "chat":
                    resp = await entry.chat_completions(
                        sid,
                        {
                            "model": "stub-vlm",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "image_url",
                                            "image_url": {"url": img_uri},
                                        },
                                        {"type": "text", "text": "go"},
                                    ],
                                }
                            ],
                        },
                    )
                else:
                    resp = await entry.generate(
                        sid,
                        {
                            "input_ids": [1, 10, 11, 12, 2],
                            "image_data": [img],
                            "sampling_params": {"max_new_tokens": 8},
                        },
                    )
                assert resp.status_code == 410
                msg = (
                    resp.content["error"]["message"]
                    if mode == "chat"
                    else resp.content["error"]
                )
                assert str(bad_tok) in msg
                assert any(
                    isinstance(r, DiscardedGroup) and r.group_id == gid for r in reports
                )

        asyncio.run(_run())

    def test_image_token_estimator_registry_extensibility_and_warning(
        self, tmp_path, monkeypatch, caplog
    ):
        import logging

        from rlinf.utils.multimodal import (
            IMAGE_TOKEN_ESTIMATOR_REGISTRY,
            build_image_token_estimator,
            register_image_token_estimator,
        )

        img = self._make_png(64, 64, (10, 20, 30))

        # 1. Unregistered non-Qwen processors return None and log a registration warning.
        clip_dir = tmp_path / "clip_model"
        clip_dir.mkdir()
        (clip_dir / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": "CLIPImageProcessor",
                    "size": {"shortest_edge": 224},
                }
            ),
            encoding="utf-8",
        )
        with caplog.at_level(logging.WARNING):
            assert build_image_token_estimator(str(clip_dir)) is None
        assert "CLIPImageProcessor" in caplog.text
        assert "register_image_token_estimator" in caplog.text

        # 2. Instantiated HF-style processor exposing .to_dict() resolves seamlessly.
        class _HFStyleQwenProcessor:
            def to_dict(self):
                return {
                    "image_processor_type": "Qwen2VLImageProcessor",
                    "patch_size": 16,
                    "merge_size": 2,
                    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
                }

        hf_est = build_image_token_estimator(_HFStyleQwenProcessor())
        assert hf_est is not None and hf_est(img) == 64

        # 2b. Non-dict SizeDict-like attribute object and Qwen2VLImageProcessorPil work too.
        sizedict_est = build_image_token_estimator(
            {
                "image_processor_type": "Qwen2VLImageProcessorPil",
                "patch_size": 16,
                "merge_size": 2,
                "size": SimpleNamespace(shortest_edge=65536, longest_edge=16777216),
            }
        )
        assert sizedict_est is not None and sizedict_est(img) == 64

        # 2c. Wrapper Processor instance registered by processor_class matches cleanly.
        wrapper_proc_cls_name = "_TestWrapperVLMProcessor"
        monkeypatch.setitem(IMAGE_TOKEN_ESTIMATOR_REGISTRY, wrapper_proc_cls_name, None)

        @register_image_token_estimator(wrapper_proc_cls_name)
        def _build_wrapper_est(_cfg: dict[str, Any]):
            return lambda _image_bytes: 99

        class _TestWrapperVLMProcessor:
            class _InnerImageProc:
                def to_dict(self):
                    return {"image_processor_type": "UnregisteredInnerProc"}

            image_processor = _InnerImageProc()

        wrapper_est = build_image_token_estimator(_TestWrapperVLMProcessor())
        assert wrapper_est is not None and wrapper_est(img) == 99

        # 3. Registered Qwen-VL processor with explicit null fields falls back cleanly.
        qwen_null_dir = tmp_path / "qwen_null"
        qwen_null_dir.mkdir()
        (qwen_null_dir / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": "Qwen3VLImageProcessorFast",
                    "patch_size": None,
                    "merge_size": None,
                    "size": {"shortest_edge": None, "longest_edge": None},
                }
            ),
            encoding="utf-8",
        )
        null_est = build_image_token_estimator(str(qwen_null_dir))
        assert null_est is not None and null_est(img) == 4

        # 4. Out-of-tree / new VLM families plug in via @register_image_token_estimator
        #    and integrate directly into AgenticEntry.chat_completions length checks.
        custom_type = "_TestFixedGridImageProcessor"
        monkeypatch.setitem(IMAGE_TOKEN_ESTIMATOR_REGISTRY, custom_type, None)

        @register_image_token_estimator(custom_type)
        def _build_fixed_grid(cfg: dict[str, Any]):
            tokens = int(cfg["fixed_visual_tokens"])
            return lambda _image_bytes: tokens

        custom_dir = tmp_path / "custom_vlm"
        custom_dir.mkdir()
        (custom_dir / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": custom_type,
                    "fixed_visual_tokens": 256,
                }
            ),
            encoding="utf-8",
        )
        custom_est = build_image_token_estimator(str(custom_dir))
        assert custom_est is not None and custom_est(img) == 256

        chat, _ = self._make_vision_chat()
        calls: list[dict] = []

        class _NoopBackend:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                calls.append(body)
                return {}

        entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_NoopBackend(),
            detokenize=False,
            model={"model_path": str(custom_dir)},
            seq_length=128,
        )
        entry._chat_entry = chat

        async def _run():
            sid = (
                await entry.create_session(
                    {"group_id": 1, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            return await entry.chat_completions(
                sid,
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": self._png_data_url(img)},
                                },
                                {"type": "text", "text": "go"},
                            ],
                        }
                    ]
                },
            )

        resp = asyncio.run(_run())
        assert resp.status_code == 400
        assert resp.content["error"]["code"] == "context_length_exceeded"
        assert calls == []

        with pytest.raises(ValueError, match="non-empty processor type"):
            register_image_token_estimator()

    def test_chat_completions_offloads_render_and_image_prep_off_event_loop(
        self, tmp_path
    ):
        import threading

        chat, proc = self._make_vision_chat()
        tok = proc.tokenizer
        img = self._make_png(64, 64, (1, 2, 3))

        model_dir = tmp_path / "stub_vlm_thread"
        model_dir.mkdir()
        (model_dir / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": "Qwen2VLImageProcessorFast",
                    "patch_size": 16,
                    "merge_size": 2,
                    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
                }
            ),
            encoding="utf-8",
        )

        render_threads: list[int] = []
        orig_render = chat.render

        def _wrapped_render(*args, **kwargs):
            render_threads.append(threading.get_ident())
            return orig_render(*args, **kwargs)

        chat.render = _wrapped_render

        class _Backend:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                return {
                    "output_ids": [tok.eos_token_id],
                    "meta_info": {
                        "finish_reason": {"type": "stop", "matched": tok.eos_token_id},
                        "weight_version": 1,
                        "output_token_logprobs": [[-0.1, tok.eos_token_id]],
                        "cached_tokens": 0,
                    },
                }

        entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_Backend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
        )
        entry._chat_entry = chat

        async def _run():
            loop_tid = threading.get_ident()
            sid = (
                await entry.create_session(
                    {"group_id": 1, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            resp = await entry.chat_completions(
                sid,
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": self._png_data_url(img)},
                                },
                                {"type": "text", "text": "hello"},
                            ],
                        }
                    ]
                },
            )
            assert resp.status_code == 200
            assert len(render_threads) == 1
            assert render_threads[0] != loop_tid

        asyncio.run(_run())

    def test_write_side_image_placeholder_count_validation(self, tmp_path):
        chat, proc = self._make_vision_chat()
        img = self._make_png(64, 64, (9, 8, 7))
        model_dir = tmp_path / "stub_vlm_placeholder"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"image_token_id": 11}),
            encoding="utf-8",
        )

        calls: list[dict] = []

        class _Backend:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                calls.append(body)
                return {
                    "output_ids": [proc.tokenizer.eos_token_id],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 1,
                        "output_token_logprobs": [[-0.1, proc.tokenizer.eos_token_id]],
                        "cached_tokens": 0,
                    },
                }

        entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_Backend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
        )
        entry._chat_entry = chat

        async def _run():
            # 1. Direct token-ID /generate with 1 image but 0 placeholders -> HTTP 400.
            sid_tok = (
                await entry.create_session(
                    {"group_id": 1, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            resp_tok = await entry.generate(
                sid_tok,
                {
                    "input_ids": [1, 100, 101],
                    "image_data": [img],
                    "sampling_params": {"max_new_tokens": 4},
                },
            )
            assert resp_tok.status_code == 400
            assert "image placeholder" in resp_tok.content["error"]

            # 2. Incremental text-only /generate with 1 image but no <|image_pad|> -> HTTP 400.
            sid_txt = (
                await entry.create_session(
                    {"group_id": 2, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            resp_txt = await entry.generate(
                sid_txt,
                {
                    "text": "<|im_start|>user\nno placeholder here<|im_end|>\n",
                    "image_data": [_mm_b64(img)],
                    "sampling_params": {"max_new_tokens": 4},
                },
            )
            assert resp_txt.status_code == 400
            assert "image placeholder" in resp_txt.content["error"]
            assert calls == []

        asyncio.run(_run())

    def test_agentic_entry_real_build_chat_entry_and_lazy_text_tokenizer(
        self, tmp_path, monkeypatch
    ):
        from rlinf.models.tokenization import hf as hf_mod

        _, proc = self._make_vision_chat()
        vision_tok = proc.tokenizer

        class _PlainTextTokenizer:
            unk_token_id = 0
            eos_token_id = 2

            def convert_tokens_to_ids(self, _tok):
                return 0

            def get_vocab(self):
                return {}

            def encode(self, text: str, add_special_tokens: bool = False):
                del add_special_tokens
                return [10 + i for i in range(max(1, len(text.split())))]

        model_dir = tmp_path / "no_image_id_model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")

        class _StubBackend:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                return {
                    "output_ids": [vision_tok.eos_token_id],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 1,
                        "output_token_logprobs": [[-0.1, vision_tok.eos_token_id]],
                        "cached_tokens": 0,
                    },
                }

        # 1. Real _build_chat_entry() with a text-only tokenizer must not raise AttributeError.
        monkeypatch.setattr(
            hf_mod, "hf_tokenizer", lambda *_a, **_kw: _PlainTextTokenizer()
        )
        text_entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_StubBackend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
            agentic_tokenizer="default",
        )
        assert text_entry._chat_entry is not None
        assert text_entry._image_placeholder_id is None

        # 2. Real _build_chat_entry() with a VLM tokenizer resolves image_placeholder_id.
        monkeypatch.setattr(hf_mod, "hf_tokenizer", lambda *_a, **_kw: vision_tok)
        vlm_entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_StubBackend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
            agentic_tokenizer="default",
        )
        assert vlm_entry._chat_entry is not None
        assert vlm_entry._image_placeholder_id == 11

        # 3. _chat_entry=None + config.json without image_token_id lazily resolves
        #    both image_placeholder_id and visual_placeholder_ids via _get_text_tokenizer().
        lazy_entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_StubBackend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
        )
        assert lazy_entry._chat_entry is None
        assert lazy_entry._image_placeholder_id is None
        img = self._make_png(32, 32, (1, 2, 3))

        async def _run_lazy():
            sid = (
                await lazy_entry.create_session(
                    {"group_id": 1, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            resp = await lazy_entry.generate(
                sid,
                {
                    "text": "<|im_start|>user\nmissing placeholder<|im_end|>\n",
                    "image_data": [_mm_b64(img)],
                    "sampling_params": {"max_new_tokens": 4},
                },
            )
            assert resp.status_code == 400
            assert "image placeholder" in resp.content["error"]

        asyncio.run(_run_lazy())
        assert lazy_entry._image_placeholder_id == 11
        assert 11 in lazy_entry._visual_placeholder_ids

    def test_concurrent_abort_during_to_thread_returns_410_without_crash(
        self, tmp_path
    ):
        import threading

        chat, proc = self._make_vision_chat()
        tok = proc.tokenizer
        img = self._make_png(32, 32, (5, 6, 7))
        model_dir = tmp_path / "abort_race_vlm"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"image_token_id": 11}), encoding="utf-8"
        )

        class _Backend:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                out = tok.encode("ok") + [tok.eos_token_id]
                return {
                    "output_ids": out,
                    "meta_info": {
                        "finish_reason": {"type": "stop", "matched": tok.eos_token_id},
                        "weight_version": 1,
                        "output_token_logprobs": [[-0.1, t] for t in out],
                        "cached_tokens": 0,
                    },
                }

        # 1. chat_completions rollback turn aborted by sibling while suspended in to_thread -> 410.
        entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_Backend(),
            group_size=2,
            detokenize=False,
            model={"model_path": str(model_dir)},
        )
        entry._chat_entry = chat
        entered = threading.Event()
        release = threading.Event()
        orig_render = chat.render
        call_num = 0

        def _blocking_on_second_render(*args, **kwargs):
            nonlocal call_num
            call_num += 1
            if call_num == 2:
                entered.set()
                release.wait(timeout=5.0)
            return orig_render(*args, **kwargs)

        chat.render = _blocking_on_second_render
        msg = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": self._png_data_url(img)},
                    },
                    {"type": "text", "text": "go"},
                ],
            }
        ]

        async def _run_chat_abort():
            sid = (
                await entry.create_session(
                    {"group_id": 1, "traj_index": 0, "group_size": 2, "task_name": "t"}
                )
            ).content["session_id"]
            r1 = await entry.chat_completions(sid, {"messages": msg})
            assert r1.status_code == 200
            # Repeat exact same turn to trigger rendered.rollback=True while aborted mid-flight.
            task = asyncio.create_task(entry.chat_completions(sid, {"messages": msg}))
            while not entered.is_set():
                await asyncio.sleep(0.005)
            abort_resp = await entry.abort(1, {"reason": "sibling_aborted"})
            assert abort_resp.status_code == 200
            release.set()
            r2 = await task
            assert r2.status_code == 410
            assert r2.content["error"]["code"] == "group_discarded"

        asyncio.run(_run_chat_abort())

        # 2. Incremental generate_multimodal Turn 1 aborted by sibling mid-to_thread -> 410 (not 400).
        entry2, _ = TestMultimodalSessionServer._make_entry(
            router_client=_Backend(),
            group_size=2,
            detokenize=False,
            model={"model_path": str(model_dir)},
        )
        entry2._chat_entry = chat
        entered2 = threading.Event()
        release2 = threading.Event()
        orig_encode = tok.encode

        def _blocking_encode(text, *args, **kwargs):
            if text == "next turn":
                entered2.set()
                release2.wait(timeout=5.0)
            return orig_encode(text, *args, **kwargs)

        tok.encode = _blocking_encode

        async def _run_inc_abort():
            sid = (
                await entry2.create_session(
                    {"group_id": 2, "traj_index": 0, "group_size": 2, "task_name": "t"}
                )
            ).content["session_id"]
            r0 = await entry2.generate(
                sid,
                {
                    "text": "<|vision_start|><|image_pad|><|vision_end|>hi",
                    "image_data": [_mm_b64(img)],
                    "sampling_params": {"max_new_tokens": 4},
                },
            )
            assert r0.status_code == 200
            task = asyncio.create_task(
                entry2.generate(
                    sid,
                    {
                        "text": "next turn",
                        "sampling_params": {"max_new_tokens": 4},
                    },
                )
            )
            while not entered2.is_set():
                await asyncio.sleep(0.005)
            abort_resp = await entry2.abort(2, {"reason": "sibling_aborted"})
            assert abort_resp.status_code == 200
            release2.set()
            r1 = await task
            assert r1.status_code == 410

        asyncio.run(_run_inc_abort())

    def test_text_only_turn_on_vlm_voids_generated_visual_token_and_strips_empty_image_data(
        self, tmp_path
    ):
        from rlinf.data.schema.reasoning_results import DiscardedGroup

        _, proc = self._make_vision_chat()
        tok = proc.tokenizer
        model_dir = tmp_path / "late_img_vlm"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "vision_start_token_id": 10,
                    "image_token_id": 11,
                    "vision_end_token_id": 12,
                }
            ),
            encoding="utf-8",
        )

        forwarded_bodies: list[dict] = []

        class _Backend:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                forwarded_bodies.append(dict(body))
                out = [11, tok.eos_token_id]
                return {
                    "output_ids": out,
                    "meta_info": {
                        "finish_reason": {"type": "stop", "matched": tok.eos_token_id},
                        "weight_version": 1,
                        "output_token_logprobs": [[-0.1, t] for t in out],
                        "cached_tokens": 0,
                    },
                }

        reports: list[Any] = []
        entry, _ = TestMultimodalSessionServer._make_entry(
            router_client=_Backend(),
            detokenize=False,
            model={"model_path": str(model_dir)},
            reports=reports,
        )

        async def _run():
            sid = (
                await entry.create_session(
                    {"group_id": 77, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            # On a VLM checkpoint, even a text-only turn with empty image_data=[]
            # strips image_data before forwarding AND voids immediately with HTTP 410
            # when the engine generates a stray visual special token.
            r0 = await entry.generate(
                sid,
                {
                    "input_ids": [1, 20, 21],
                    "image_data": [],
                    "sampling_params": {"max_new_tokens": 4},
                },
            )
            assert r0.status_code == 410
            assert "image_data" not in forwarded_bodies[0]
            assert any(
                isinstance(r, DiscardedGroup) and r.group_id == 77 for r in reports
            )

            # On a text-only checkpoint (no visual placeholder IDs), token 11 is
            # an ordinary vocabulary token and is not voided.
            txt_reports: list[Any] = []
            txt_entry, _ = TestMultimodalSessionServer._make_entry(
                router_client=_Backend(),
                detokenize=False,
                model=None,
                reports=txt_reports,
            )
            sid_txt = (
                await txt_entry.create_session(
                    {"group_id": 78, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            r_txt = await txt_entry.generate(
                sid_txt,
                {
                    "input_ids": [1, 20, 21],
                    "sampling_params": {"max_new_tokens": 4},
                },
            )
            assert r_txt.status_code == 200
            assert not txt_reports

        asyncio.run(_run())

    def test_dynamic_chat_template_probe_and_rewriting_tito_and_non_qwen_guards(
        self, caplog
    ):
        import inspect
        import logging
        import re

        from rlinf.agents.tokenization.agentic_tokenizer import (
            AgenticTokenizer,
            Qwen35AgenticTokenizer,
        )
        from rlinf.utils.multimodal import process_single_image
        from rlinf.workers.rollout.session_server.chat_completions import (
            ChatCompletions,
        )
        from rlinf.workers.rollout.session_server.multimodal_assembly import (
            expand_segment_multimodal_inputs,
        )

        # 1. Single source of truth for LRU cache defaults: process_single_image
        #    owns cache_max_items=1024, expand_segment_multimodal_inputs delegates
        #    without re-declaring hardcoded limits.
        assert (
            inspect.signature(process_single_image)
            .parameters["cache_max_items"]
            .default
            == 1024
        )
        sig = inspect.signature(expand_segment_multimodal_inputs)
        assert sig.parameters["cache_max_items"].default is None
        assert sig.parameters["cache_max_bytes"].default is None

        # 2. Non-Qwen image processor without image_grid_thw raises NotImplementedError.
        img_png = self._make_png(64, 64, (11, 22, 33))

        class _FlatImageProcessor:
            def __call__(self, images, return_tensors="pt"):
                del images, return_tensors
                return {"pixel_values": torch.zeros((1, 3, 64, 64))}

        with pytest.raises(NotImplementedError, match="_FlatImageProcessor"):
            process_single_image(img_png, _FlatImageProcessor())

        # 3. Dynamic template probe discovers non-Qwen single-token <image> VLM
        #    whose template only accepts {"type": "image"} (not "image_url").
        class _SingleTokenVLMTokenizer:
            def __init__(self) -> None:
                self._s2i = {"<image>": 50, "<bos>": 1, "<eos>": 2}
                self._i2s = {v: k for k, v in self._s2i.items()}
                self._next = 100
                self.unk_token_id = 0
                self.eos_token_id = 2
                self.all_special_ids = [1, 2, 50]

            def convert_tokens_to_ids(self, tok):
                return self._s2i.get(tok, self.unk_token_id)

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                ids: list[int] = []
                for seg in re.split(r"(<image>|<bos>|<eos>)", text):
                    if not seg:
                        continue
                    if seg in self._s2i:
                        ids.append(self._s2i[seg])
                    else:
                        for piece in re.findall(r"\S+| +", seg):
                            if piece not in self._s2i:
                                self._s2i[piece] = self._next
                                self._i2s[self._next] = piece
                                self._next += 1
                            ids.append(self._s2i[piece])
                return ids

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                return "".join(
                    self._i2s.get(i, "")
                    for i in ids
                    if not (skip_special_tokens and i in self.all_special_ids)
                )

            def apply_chat_template(
                self,
                messages: list[dict],
                *,
                add_generation_prompt: bool = False,
                tokenize: bool = True,
                return_dict: bool = False,
                **_kwargs,
            ):
                del return_dict
                chunks = ["<bos>"]
                for m in messages:
                    c = m.get("content", "")
                    if isinstance(c, list):
                        body = "".join(
                            "<image>"
                            if item.get("type") == "image"
                            else str(item.get("text", ""))
                            for item in c
                        )
                    else:
                        body = str(c)
                    chunks.append(f"{m['role']}:{body}<eos>")
                if add_generation_prompt:
                    chunks.append("assistant:")
                text = "".join(chunks)
                return self.encode(text) if tokenize else text

        single_tok = _SingleTokenVLMTokenizer()
        single_chat = ChatCompletions(AgenticTokenizer(single_tok), "single-vlm")
        assert single_chat.image_placeholder_id == 50
        assert single_chat.visual_special_token_ids == frozenset({50})
        rendered = single_chat.render(
            None,
            [],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": self._png_data_url(img_png)},
                        },
                        {"type": "text", "text": "describe"},
                    ],
                }
            ],
            tools=None,
        )
        assert rendered.input_ids.count(50) == 1
        with pytest.raises(ValueError, match="Literal visual special token"):
            single_chat.render(
                None,
                [],
                [{"role": "user", "content": "spoof <image> text"}],
                tools=None,
            )

        # 4. Qwen3.5-style template (strips <think> before last_query_index +
        #    supports add_vision_id=True) keeps multimodal user-turn TITO intact
        #    with clear_thinking=False and re-renders when clear_thinking=True.
        class _Qwen35RewritingTokenizer:
            def __init__(self) -> None:
                self._s2i = {
                    "<|im_start|>": 1,
                    "<|im_end|>": 2,
                    "<|vision_start|>": 10,
                    "<|image_pad|>": 11,
                    "<|vision_end|>": 12,
                    "<think>": 13,
                    "</think>": 14,
                    "\n": 15,
                }
                self._i2s = {v: k for k, v in self._s2i.items()}
                self._next = 100
                self.unk_token_id = 0
                self.eos_token_id = 2
                self.all_special_ids = [1, 2, 10, 11, 12, 13, 14]
                self._re = re.compile(
                    "(" + "|".join(re.escape(k) for k in self._s2i) + ")"
                )

            def convert_tokens_to_ids(self, tok):
                return self._s2i.get(tok, self.unk_token_id)

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                ids: list[int] = []
                for seg in self._re.split(text):
                    if not seg:
                        continue
                    if seg in self._s2i:
                        ids.append(self._s2i[seg])
                    else:
                        for piece in re.findall(r"\S+| +", seg):
                            if piece not in self._s2i:
                                self._s2i[piece] = self._next
                                self._i2s[self._next] = piece
                                self._next += 1
                            ids.append(self._s2i[piece])
                return ids

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                return "".join(
                    self._i2s.get(i, "")
                    for i in ids
                    if not (skip_special_tokens and i in self.all_special_ids)
                )

            def apply_chat_template(
                self,
                messages: list[dict],
                *,
                add_generation_prompt: bool = False,
                tokenize: bool = True,
                return_dict: bool = False,
                add_vision_id: bool = False,
                **_kwargs,
            ):
                del return_dict
                last_q = len(messages) - 1
                for i in range(len(messages) - 1, -1, -1):
                    if messages[i]["role"] == "user":
                        last_q = i
                        break
                img_idx = 0
                out: list[str] = []
                for idx, msg in enumerate(messages):
                    c = msg.get("content", "")
                    if isinstance(c, list):
                        pieces = []
                        for item in c:
                            if "image" in item or item.get("type") == "image":
                                img_idx += 1
                                prefix = f"Picture {img_idx}: " if add_vision_id else ""
                                pieces.append(
                                    f"{prefix}<|vision_start|><|image_pad|><|vision_end|>"
                                )
                            elif "text" in item:
                                pieces.append(str(item["text"]))
                        body = "".join(pieces)
                    else:
                        body = str(c)
                    if msg["role"] == "assistant":
                        if idx > last_q:
                            out.append(
                                f"<|im_start|>assistant\n<think>\n\n</think>\n\n{body}<|im_end|>\n"
                            )
                        else:
                            out.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
                    else:
                        out.append(f"<|im_start|>{msg['role']}\n{body}<|im_end|>\n")
                if add_generation_prompt:
                    out.append("<|im_start|>assistant\n<think>\n")
                text = "".join(out)
                return self.encode(text) if tokenize else text

        q35_tok = _Qwen35RewritingTokenizer()
        q35_agentic = Qwen35AgenticTokenizer.__new__(Qwen35AgenticTokenizer)
        q35_agentic.tokenizer = q35_tok
        q35_agentic.chat_template_kwargs = {"add_vision_id": True}
        q35_agentic.reasoning_start_token_id = 13
        q35_agentic.reasoning_end_token_id = 14
        q35_chat = ChatCompletions(q35_agentic, "qwen3.5")
        assert q35_chat.image_placeholder_id == 11
        assert q35_chat._image_placeholder_span == (10, 11, 12)

        img2 = self._make_png(96, 64, (44, 55, 66))
        m1 = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": self._png_data_url(img_png)},
                    },
                    {"type": "text", "text": "step 1"},
                ],
            }
        ]
        r1 = q35_chat.render(None, [], m1, tools=None)
        out1 = q35_tok.encode("thought1\n</think>\nclick1<|im_end|>")
        conv1 = ChatConversation(
            messages=[
                *r1.messages,
                {
                    "role": "assistant",
                    "content": "click1",
                    "reasoning_content": "thought1",
                },
            ],
            tools=None,
            checkpoint=None,
            image_hashes=r1.image_hashes,
        )
        m2 = [
            *m1,
            {"role": "assistant", "content": "click1"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": self._png_data_url(img2)},
                    },
                    {"type": "text", "text": "step 2"},
                ],
            },
        ]
        with caplog.at_level(logging.WARNING):
            r2 = q35_chat.render(conv1, r1.input_ids + out1, m2, tools=None)
        assert r2.input_ids[: len(r1.input_ids) + len(out1)] == r1.input_ids + out1
        assert "fell back to full render" not in caplog.text

        # With clear_thinking=True, a new user turn intentionally re-renders.
        q35_agentic.chat_template_kwargs = {"clear_thinking": True}
        r2_clear = q35_chat.render(conv1, r1.input_ids + out1, m2, tools=None)
        assert (
            r2_clear.input_ids[: len(r1.input_ids) + len(out1)] != r1.input_ids + out1
        )

    def test_delta_payload_parts_linear_storage_and_mediastore_dedup(self):
        import base64
        import copy

        _, proc = self._make_vision_chat()
        tok = proc.tokenizer
        img0 = self._make_png(64, 64, (1, 2, 3))
        img1 = self._make_png(96, 64, (4, 5, 6))
        img2 = self._make_png(64, 96, (7, 8, 9))
        img3 = self._make_png(128, 64, (10, 11, 12))
        b64_0 = base64.b64encode(img0).decode("ascii")
        b64_1 = base64.b64encode(img1).decode("ascii")
        b64_2 = base64.b64encode(img2).decode("ascii")
        b64_3 = base64.b64encode(img3).decode("ascii")
        h0, h1, h2 = (
            _mm_sha256(img0),
            _mm_sha256(img1),
            _mm_sha256(img2),
        )

        # 1. Two incremental trajectories sharing reset frame img0 deduplicate
        #    raw bytes in SessionMediaStore (retained_history_bytes holds URLs only)
        #    and enforce max_media_store_bytes strictly.
        class _FakeRouter:
            def __init__(self) -> None:
                self.calls: list[dict] = []

            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                self.calls.append(dict(body))
                idx = len(self.calls)
                out_ids = [500 + idx, 510 + idx]
                return {
                    "text": f"reply_{idx}",
                    "output_ids": out_ids,
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 1,
                        "prompt_tokens": len(body["input_ids"]),
                        "output_token_logprobs": [[-0.1 * idx, t] for t in out_ids],
                        "cached_tokens": 0,
                    },
                }

        router = _FakeRouter()
        cap_bytes = len(img0) + len(img1) + len(img2)
        entry, emitted = TestMultimodalSessionServer._make_entry(
            router_client=router,
            group_size=2,
            max_media_store_bytes=cap_bytes,
        )
        entry._text_tokenizer = tok
        entry._image_placeholder_id = 11

        async def _run_inc():
            s0 = (
                await entry.create_session(
                    {"group_id": 91, "traj_index": 0, "group_size": 2, "task_name": "t"}
                )
            ).content["session_id"]
            s1 = (
                await entry.create_session(
                    {"group_id": 91, "traj_index": 1, "group_size": 2, "task_name": "t"}
                )
            ).content["session_id"]
            assert (
                await entry.generate(
                    s0,
                    {"text": "a", "input_ids": [1, 10, 11, 12], "image_data": [b64_0]},
                )
            ).status_code == 200
            # Trajectory 1 shares img0 -> 0 extra bytes in MediaStore!
            assert (
                await entry.generate(
                    s1,
                    {"text": "a", "input_ids": [1, 10, 11, 12], "image_data": [b64_0]},
                )
            ).status_code == 200
            hist_b, store_b = entry.multimodal_storage_bytes()
            assert store_b == len(img0)
            assert hist_b == 2 * len(f"http://127.0.0.1:8030/media/{h0}")

            # Turn 1 on traj 0 adds img1; turn 2 adds img2 (reaches exact cap).
            assert (
                await entry.generate(
                    s0,
                    {"text": "b", "input_ids": [10, 11, 12, 20], "image_data": [b64_1]},
                )
            ).status_code == 200
            assert (
                await entry.generate(
                    s0,
                    {"text": "c", "input_ids": [10, 11, 12, 21], "image_data": [b64_2]},
                )
            ).status_code == 200
            hist_b2, store_b2 = entry.multimodal_storage_bytes()
            assert store_b2 == cap_bytes
            assert hist_b2 == (
                2 * len(f"http://127.0.0.1:8030/media/{h0}")
                + len(f"http://127.0.0.1:8030/media/{h1}")
                + len(f"http://127.0.0.1:8030/media/{h2}")
            )

            # Adding img3 exceeds max_media_store_bytes -> HTTP 503.
            over = await entry.generate(
                s0, {"text": "d", "input_ids": [10, 11, 12, 22], "image_data": [b64_3]}
            )
            assert over.status_code == 503

            # Verify O(L) delta storage across emitted PayloadParts for traj 0.
            t0_parts = [p for p in emitted if p.traj_index == 0]
            assert len(t0_parts) == 3
            assert t0_parts[0].prefix_len is None
            assert t0_parts[0].input_ids == [1, 10, 11, 12]
            assert t0_parts[0].image_hashes == [h0]
            assert t0_parts[1].prefix_len == 6
            assert t0_parts[1].input_ids == [10, 11, 12, 20]
            assert t0_parts[1].image_hashes == [h1]
            assert t0_parts[2].prefix_len == 12
            assert t0_parts[2].input_ids == [10, 11, 12, 21]
            assert t0_parts[2].image_hashes == [h2]
            assert sum(len(p.input_ids) for p in t0_parts) == 4 + 4 + 4

        asyncio.run(_run_inc())

        # 2. Assemble delta PayloadParts in both do_merge=True and do_merge=False,
        #    covering continuous delta, truncated-output overlap (lcp > prev_in + kept),
        #    not_training rollback drop, and mid-trajectory rewrite + delta split.
        #    Turn 0: in=[1,10,11,12,20], out=[30,31,32], kept=2 (32 truncated!)
        #    Turn 1 (not_training drop): skipped!
        #    Turn 2 (continues Turn 0, suffix starts with 32 so lcp = 5+3 = 8 > 5+2!):
        #            full_in = [1,10,11,12,20,30,31,32,10,11,12,21], out=[33,34], kept=2
        #    Turn 3 (chat split: rewrites over Turn 2 output with lcp=12+1=13 < 12+2):
        #            full_in = [1,10,11,12,20,30,31,32,10,11,12,21,33,99], out=[35], kept=1
        #    Turn 4 (full rewrite): full_in=[1,10,11,12,22], out=[36], kept=1
        delta_parts = [
            PayloadPart(
                group_id=92,
                traj_index=0,
                turn_index=0,
                input_ids=[1, 10, 11, 12, 20],
                output_ids=[30, 31, 32],
                logprobs=[-0.1, -0.2, -0.3],
                version_start=1,
                weight_version=1,
                finish_reason={"type": "stop"},
                image_hashes=[h0],
                new_images={h0: img0},
                prefix_len=None,
            ),
            PayloadPart(
                group_id=92,
                traj_index=0,
                turn_index=1,
                input_ids=[999],
                output_ids=[998],
                logprobs=[-0.9],
                version_start=1,
                weight_version=1,
                finish_reason={"type": "stop"},
                prefix_len=8,
            ),
            PayloadPart(
                group_id=92,
                traj_index=0,
                turn_index=2,
                input_ids=[10, 11, 12, 21],
                output_ids=[33, 34],
                logprobs=[-0.4, -0.5],
                version_start=1,
                weight_version=2,
                finish_reason={"type": "stop"},
                image_hashes=[h1],
                new_images={h1: img1},
                prefix_len=8,
            ),
            PayloadPart(
                group_id=92,
                traj_index=0,
                turn_index=3,
                input_ids=[99],
                output_ids=[35],
                logprobs=[-0.6],
                version_start=2,
                weight_version=2,
                finish_reason={"type": "stop"},
                image_hashes=None,
                prefix_len=13,
            ),
            PayloadPart(
                group_id=92,
                traj_index=0,
                turn_index=4,
                input_ids=[1, 10, 11, 12, 22],
                output_ids=[36],
                logprobs=[-0.7],
                version_start=2,
                weight_version=2,
                finish_reason={"type": "stop"},
                image_hashes=[h2],
                new_images={h2: img2},
                prefix_len=None,
            ),
            PayloadPart(
                group_id=92,
                traj_index=-1,
                turn_index=-1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=1,
                weight_version=2,
                finish_reason={},
                last=True,
                rewards=[1.0],
                verdicts={
                    0: {
                        "kept_lens": {0: 2, 1: 1, 2: 2, 3: 1, 4: 1},
                        "continues_prev": [False, False, True, False, False],
                        "is_end": {0: False, 1: False, 2: False, 3: False, 4: True},
                        "not_training": {1: True},
                        "extra_fields_train": {},
                        "fold_trajectory": False,
                    }
                },
            ),
        ]
        # Build matching full-input legacy payload for exact parity check.
        full_in2 = [1, 10, 11, 12, 20, 30, 31, 32, 10, 11, 12, 21]
        full_in3 = [1, 10, 11, 12, 20, 30, 31, 32, 10, 11, 12, 21, 33, 99]
        legacy_parts = [
            copy.deepcopy(delta_parts[0]),
            copy.deepcopy(delta_parts[1]),
            PayloadPart(
                group_id=92,
                traj_index=0,
                turn_index=2,
                input_ids=full_in2,
                output_ids=[33, 34],
                logprobs=[-0.4, -0.5],
                version_start=1,
                weight_version=2,
                finish_reason={"type": "stop"},
                image_hashes=[h0, h1],
            ),
            PayloadPart(
                group_id=92,
                traj_index=0,
                turn_index=3,
                input_ids=full_in3,
                output_ids=[35],
                logprobs=[-0.6],
                version_start=2,
                weight_version=2,
                finish_reason={"type": "stop"},
                image_hashes=[h0, h1],
            ),
            copy.deepcopy(delta_parts[4]),
            copy.deepcopy(delta_parts[5]),
        ]
        blobs = {h0: img0, h1: img1, h2: img2}
        for merge in (True, False):
            res_delta = assemble_group_payload(
                GroupPayload(group_id=92, parts=delta_parts, image_blobs=blobs),
                return_logprobs=True,
                merge_continuous_turns=merge,
                processor=proc,
            )
            res_legacy = assemble_group_payload(
                GroupPayload(group_id=92, parts=legacy_parts, image_blobs=blobs),
                return_logprobs=True,
                merge_continuous_turns=merge,
                processor=proc,
            )
            assert res_delta.input_ids == res_legacy.input_ids
            assert res_delta.prompt_lengths == res_legacy.prompt_lengths
            assert res_delta.response_lengths == res_legacy.response_lengths
            assert res_delta.response_mask == res_legacy.response_mask
            assert res_delta.rollout_logprobs == res_legacy.rollout_logprobs
            assert len(res_delta.multi_modal_inputs) == len(
                res_legacy.multi_modal_inputs
            )
            for mm_d, mm_l in zip(
                res_delta.multi_modal_inputs, res_legacy.multi_modal_inputs
            ):
                assert torch.equal(mm_d["image_grid_thw"], mm_l["image_grid_thw"])
                assert torch.equal(mm_d["mm_token_type_ids"], mm_l["mm_token_type_ids"])
                assert torch.equal(mm_d["pixel_values"], mm_l["pixel_values"])
            assert res_delta.num_sequence == (3 if merge else 4)

    def test_text_only_qwen_vocab_none_image_url_lazy_bias_and_cache_bytes(
        self, tmp_path, monkeypatch
    ):
        from rlinf.agents.tokenization.agentic_tokenizer import AgenticTokenizer
        from rlinf.config import validate_session_server_cfg
        from rlinf.utils.multimodal import process_single_image
        from rlinf.workers.rollout.session_server.chat_completions import (
            ChatCompletions,
        )

        # 1. Text-only Qwen checkpoint whose vocab contains <|image_pad|> etc.
        #    (just like Qwen2.5-Coder-1.5B) must NOT false-positive as a VLM
        #    in either ChatCompletions or lazy _get_text_tokenizer().
        class _TextOnlyQwenVocabTokenizer:
            unk_token_id = 0
            eos_token_id = 2

            def __init__(self) -> None:
                self._vocab = {
                    "<|vision_start|>": 151652,
                    "<|vision_end|>": 151653,
                    "<|image_pad|>": 151655,
                    "<|video_pad|>": 151656,
                }

            def get_vocab(self):
                return dict(self._vocab)

            def convert_tokens_to_ids(self, tok):
                return self._vocab.get(tok, self.unk_token_id)

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                return [ord(ch) for ch in text]

            def apply_chat_template(self, messages, **_kwargs):
                for m in messages:
                    if isinstance(m.get("content"), list):
                        raise TypeError("text-only template rejects list content")
                return [1, 2, 3]

        qwen_text_dir = tmp_path / "qwen_text_only"
        qwen_text_dir.mkdir()
        (qwen_text_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen2"}), encoding="utf-8"
        )
        qwen_text_tok = _TextOnlyQwenVocabTokenizer()
        monkeypatch.setattr(
            "rlinf.models.tokenization.hf.hf_tokenizer",
            lambda *_a, **_kw: qwen_text_tok,
        )

        class _EmitVisualIdBackend:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                out = [151655, 2]
                return {
                    "output_ids": out,
                    "text": "ok",
                    "meta_info": {
                        "finish_reason": {"type": "stop", "matched": 2},
                        "weight_version": 1,
                        "output_token_logprobs": [[-0.1, t] for t in out],
                        "cached_tokens": 0,
                    },
                }

        # With ChatCompletions initialized (agentic_tokenizer set):
        reports_chat: list[Any] = []
        entry_chat, _ = TestMultimodalSessionServer._make_entry(
            router_client=_EmitVisualIdBackend(),
            model={"model_path": str(qwen_text_dir)},
            agentic_tokenizer="default",
            reports=reports_chat,
        )
        assert entry_chat._visual_placeholder_ids == frozenset()
        assert entry_chat._image_placeholder_id is None

        # Without ChatCompletions (lazy _get_text_tokenizer):
        entry_lazy, _ = TestMultimodalSessionServer._make_entry(
            router_client=_EmitVisualIdBackend(),
            model={"model_path": str(qwen_text_dir)},
        )
        assert entry_lazy._get_text_tokenizer() is qwen_text_tok
        assert entry_lazy._visual_placeholder_ids == frozenset()
        assert entry_lazy._image_placeholder_id is None

        async def _run_text_only() -> None:
            sid = (
                await entry_chat.create_session(
                    {"group_id": 95, "traj_index": 0, "group_size": 1, "task_name": "t"}
                )
            ).content["session_id"]
            resp = await entry_chat.generate(sid, {"input_ids": [1, 2, 3]})
            assert resp.status_code == 200
            assert not reports_chat

        asyncio.run(_run_text_only())

        # 2. Text content parts carrying explicit null image_url / image keys
        #    (OpenAI unified schema without exclude_none=True) are accepted.
        chat, proc = self._make_vision_chat()
        rendered_null_keys = chat.render(
            None,
            [],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello", "image_url": None},
                        {"type": "text", "text": " world", "image": None},
                    ],
                }
            ],
            tools=None,
        )
        assert rendered_null_keys.image_hashes is None
        assert rendered_null_keys.image_bytes is None

        # 3. Lazy _get_text_tokenizer() on a VLM refreshes _visual_logit_bias
        #    when suppress_visual_special_tokens=True.
        vlm_tok = proc.tokenizer
        vlm_tok.image_token_id = 11
        monkeypatch.setattr(
            "rlinf.models.tokenization.hf.hf_tokenizer",
            lambda *_a, **_kw: vlm_tok,
        )
        entry_vlm_lazy, _ = TestMultimodalSessionServer._make_entry(
            router_client=_EmitVisualIdBackend(),
            model={"model_path": str(qwen_text_dir)},
            suppress_visual_special_tokens=True,
        )
        assert entry_vlm_lazy._visual_logit_bias == {}
        assert entry_vlm_lazy._get_text_tokenizer() is vlm_tok
        assert 11 in entry_vlm_lazy._visual_placeholder_ids
        assert entry_vlm_lazy._visual_logit_bias.get("11") == -100.0

        # 4. Config validation: verify_assembly + suppress_visual_special_tokens
        #    rejected; max_image_cache_bytes validated (0, positive, None ok).
        with pytest.raises(ValueError, match="verify_assembly"):
            validate_session_server_cfg(
                OmegaConf.create(
                    {
                        "session_server": {
                            "enable": True,
                            "verify_assembly": True,
                            "suppress_visual_special_tokens": True,
                        }
                    }
                )
            )
        cfg_default = validate_session_server_cfg(
            OmegaConf.create({"session_server": {"enable": False}})
        )
        assert cfg_default.session_server.max_image_cache_bytes == 2 * 1024**3
        assert (
            validate_session_server_cfg(
                OmegaConf.create(
                    {"session_server": {"enable": False, "max_image_cache_bytes": 0}}
                )
            ).session_server.max_image_cache_bytes
            == 0
        )
        assert (
            validate_session_server_cfg(
                OmegaConf.create(
                    {
                        "session_server": {
                            "enable": False,
                            "max_image_cache_bytes": None,
                        }
                    }
                )
            ).session_server.max_image_cache_bytes
            is None
        )
        with pytest.raises(ValueError, match="max_image_cache_bytes"):
            validate_session_server_cfg(
                OmegaConf.create(
                    {"session_server": {"enable": True, "max_image_cache_bytes": -1}}
                )
            )

        # 5. process_single_image enforces cache_max_bytes LRU eviction.
        img_a = self._make_png(64, 64, (1, 0, 0))
        img_b = self._make_png(64, 64, (0, 1, 0))
        img_big = self._make_png(128, 128, (0, 0, 1))
        cache: dict[Any, Any] = {}
        p_a, g_a, _ = process_single_image(img_a, proc, cache=cache)
        one_entry_bytes = p_a.nbytes + g_a.nbytes
        cache.clear()

        # Cap at 1 entry's bytes: inserting B evicts A; oversized big image does
        # not flush B; cap=0 disables caching altogether.
        process_single_image(img_a, proc, cache=cache, cache_max_bytes=one_entry_bytes)
        assert len(cache) == 1
        process_single_image(img_b, proc, cache=cache, cache_max_bytes=one_entry_bytes)
        assert len(cache) == 1
        key_b = next(iter(cache))
        process_single_image(
            img_big, proc, cache=cache, cache_max_bytes=one_entry_bytes
        )
        assert list(cache) == [key_b]

        empty_cache: dict[Any, Any] = {}
        process_single_image(img_a, proc, cache=empty_cache, cache_max_bytes=0)
        assert empty_cache == {}
        assert AgenticTokenizer(qwen_text_tok).tokenizer is qwen_text_tok
        assert (
            ChatCompletions(
                AgenticTokenizer(qwen_text_tok), "qwen"
            ).image_placeholder_id
            is None
        )


class TestTieredPayloadOffload:
    """Unit and integration tests for tiered payload blob offloading."""

    @staticmethod
    def _make_async_payload_channel(name: str):
        """In-process async-compatible payload channel backed by real PayloadCollector."""
        from collections import deque

        class _DoneWork:
            def __init__(self, value: Any = None) -> None:
                self._value = value

            async def async_wait(self) -> Any:
                return self._value

        class _AsyncPayloadChannel:
            def __init__(self, channel_name: str) -> None:
                self.name = channel_name
                self._collector = PayloadCollector()
                self._queues: dict[Any, deque[tuple[Any, int]]] = {}

            def put(
                self,
                item: Any,
                *,
                weight: int = 0,
                key: Any = 0,
                async_op: bool = False,
            ):
                for out_key, out_item in self._collector.collect(item, key):
                    self._queues.setdefault(out_key, deque()).append(
                        (out_item, int(weight))
                    )
                return _DoneWork() if async_op else None

            def get(self, *, key: Any = 0):
                item, _ = self._queues[key].popleft()
                return item

            def remove_key(self, *, key: Any = 0, async_op: bool = False):
                removed = len(self._queues.pop(key, ()))
                return _DoneWork(removed) if async_op else removed

            def queued_summary(self) -> tuple[int, int]:
                items = 0
                total_weight = 0
                for q in self._queues.values():
                    for _, weight in q:
                        items += 1
                        total_weight += weight
                return items, total_weight

        return _AsyncPayloadChannel(name)

    @staticmethod
    def _make_async_simple_channel(name: str):
        """In-process async-compatible unkeyed channel for GroupMetadata / GroupDelivery."""
        from collections import deque

        class _DoneWork:
            async def async_wait(self) -> None:
                return None

        class _SimpleChannel:
            def __init__(self, channel_name: str) -> None:
                self.name = channel_name
                self._q: deque[Any] = deque()

            def put(self, item: Any, async_op: bool = False):
                self._q.append(item)
                return _DoneWork() if async_op else None

            def get(self) -> Any:
                return self._q.popleft()

        return _SimpleChannel(name)

    @staticmethod
    def _make_part(
        group_id: int,
        *,
        traj_index: int = 0,
        turn_index: int = 0,
        input_ids: Optional[list[int]] = None,
        output_ids: Optional[list[int]] = None,
        logprobs: Optional[list[float]] = None,
        new_images: Optional[dict[str, bytes]] = None,
        extra_blobs: Optional[dict[str, Any]] = None,
        topk_ids: Optional[list[list[int]]] = None,
        topk_logprobs: Optional[list[list[float]]] = None,
    ) -> PayloadPart:
        out_ids = [4, 5] if output_ids is None else output_ids
        return PayloadPart(
            group_id=group_id,
            traj_index=traj_index,
            turn_index=turn_index,
            input_ids=[1, 2, 3] if input_ids is None else input_ids,
            output_ids=out_ids,
            logprobs=[-0.1] * len(out_ids) if logprobs is None else logprobs,
            version_start=1,
            weight_version=1,
            finish_reason={"type": "stop"},
            new_images=new_images,
            extra_blobs=extra_blobs,
            topk_ids=topk_ids,
            topk_logprobs=topk_logprobs,
        )

    @staticmethod
    def _make_finalize_part(
        group_id: int,
        *,
        rewards: Optional[list[float]] = None,
        verdicts: Optional[dict[int, Any]] = None,
        blob_locator: Optional[str] = None,
        blob_shared: Optional[bool] = None,
    ) -> PayloadPart:
        return PayloadPart(
            group_id=group_id,
            traj_index=-1,
            turn_index=-1,
            input_ids=[],
            output_ids=[],
            logprobs=None,
            version_start=1,
            weight_version=1,
            finish_reason={},
            last=True,
            rewards=[1.0] if rewards is None else rewards,
            verdicts={} if verdicts is None else verdicts,
            blob_locator=blob_locator,
            blob_shared=blob_shared,
        )

    @staticmethod
    def _make_agentic_entry_cfg():
        return OmegaConf.create(
            {
                "runner": {"seq_length": 128},
                "algorithm": {"group_size": 1, "recompute_logprobs": False},
                "rollout": {
                    "return_logprobs": True,
                    "detokenize": False,
                    "router": {"max_idle_secs": 60.0},
                },
                "session_server": {
                    "per_task": {},
                    "verify_assembly": False,
                    "chat_template_kwargs": {},
                    "use_media_urls": False,
                    "merge_continuous_turns": "auto",
                },
            }
        )

    class _StubBackend:
        def __init__(self, prompt_tokens: int = 2) -> None:
            self._prompt_tokens = prompt_tokens

        async def async_post(self, path, body, headers=None, timeout_s=None):
            del path, body, headers, timeout_s
            return {
                "output_ids": [40, 2],
                "meta_info": {
                    "finish_reason": {"type": "stop", "matched": 2},
                    "weight_version": 1,
                    "prompt_tokens": self._prompt_tokens,
                    "output_token_logprobs": [[-0.1, 40], [-0.2, 2]],
                    "cached_tokens": 0,
                },
            }

    def test_disk_offload_config_defaults_and_validation(self, tmp_path, monkeypatch):
        from rlinf.workers.rollout.session_server.disk_store import (
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
        )
        from rlinf.workers.rollout.session_server.server_worker import (
            SessionServerWorker,
        )

        # Missing offload block gets safe disabled defaults.
        cfg = validate_session_server_cfg(
            OmegaConf.create({"session_server": {"enable": False}})
        )
        assert cfg.session_server.disk_offload.dir is None
        assert cfg.session_server.disk_offload.shared_storage is True
        assert cfg.session_server.disk_offload.max_memory_bytes == 4 * 1024**3
        assert cfg.session_server.disk_offload.min_offload_bytes == 64 * 1024
        assert cfg.session_server.disk_offload.max_disk_bytes == 0
        assert cfg.session_server.disk_offload.io_threads == 4
        assert cfg.session_server.disk_offload.compression == "none"

        # Valid offload configuration normalizes cleanly in both validator and worker.
        ok_cfg = OmegaConf.create(
            {
                "session_server": {
                    "enable": False,
                    "disk_offload": {
                        "dir": f"  {tmp_path}  ",
                        "shared_storage": False,
                        "max_memory_bytes": 0,
                        "min_offload_bytes": 1024,
                        "max_disk_bytes": 10 * 1024**2,
                        "io_threads": 2,
                        "compression": "LZ4",
                    },
                }
            }
        )
        cfg_ok = validate_session_server_cfg(ok_cfg)
        assert cfg_ok.session_server.disk_offload.dir == str(tmp_path)
        assert cfg_ok.session_server.disk_offload.shared_storage is False
        assert cfg_ok.session_server.disk_offload.compression == "lz4"
        parsed = SessionServerWorker._parse_disk_offload_config(ok_cfg)
        assert parsed is not None
        assert parsed.offload_dir == str(tmp_path)
        assert parsed.shared_storage is False
        assert parsed.compression == "lz4"

        # Whitespace-only offload.dir normalizes to disabled (None).
        ws_cfg = OmegaConf.create(
            {"session_server": {"enable": False, "disk_offload": {"dir": "   "}}}
        )
        assert (
            validate_session_server_cfg(ws_cfg).session_server.disk_offload.dir is None
        )
        assert SessionServerWorker._parse_disk_offload_config(ws_cfg) is None

        # Unknown keys and non-int/non-bool values fail identically in both entrypoints.
        for bad_block, pattern in (
            ({"offload_dir": str(tmp_path)}, "Unexpected keys"),
            ({"dir": str(tmp_path), "io_threads": True}, "must be an int"),
            ({"dir": str(tmp_path), "max_disk_bytes": 1.5}, "must be an int"),
            ({"dir": str(tmp_path), "shared_storage": "false"}, "must be a bool"),
        ):
            bad_cfg = OmegaConf.create(
                {"session_server": {"enable": False, "disk_offload": bad_block}}
            )
            with pytest.raises(ValueError, match=pattern):
                validate_session_server_cfg(bad_cfg)
            with pytest.raises(ValueError, match=pattern):
                SessionServerWorker._parse_disk_offload_config(bad_cfg)

        # Range and task-type gating checks.
        bad_cases = [
            ("reasoning", "not_a_mapping", "must be a mapping"),
            ("reasoning", {"max_memory_bytes": -1}, "max_memory_bytes must be >= 0"),
            ("reasoning", {"min_offload_bytes": -1}, "min_offload_bytes must be >= 0"),
            ("reasoning", {"max_disk_bytes": -1}, "max_disk_bytes must be >= 0"),
            ("reasoning", {"io_threads": 0}, "io_threads must be >= 1"),
            ("reasoning", {"compression": "gzip"}, "compression must be"),
            ("embodied", {"dir": str(tmp_path)}, "supported only for agentic"),
        ]
        for task_type, bad_offload, pattern in bad_cases:
            with pytest.raises(ValueError, match=pattern):
                validate_session_server_cfg(
                    OmegaConf.create(
                        {
                            "runner": {"task_type": task_type},
                            "session_server": {
                                "enable": True,
                                "transport": (
                                    "http" if task_type == "reasoning" else "channel"
                                ),
                                "disk_offload": bad_offload,
                            },
                        }
                    )
                )

        # SessionServerWorker._shutdown() closes an ephemeral _disk_store cleanly.
        from rlinf.scheduler import Worker

        super_shutdown_calls: list[bool] = []
        monkeypatch.setattr(
            Worker,
            "_shutdown",
            lambda self, unregister=True: super_shutdown_calls.append(unregister),
        )
        store = PayloadDiskStore(
            PayloadDiskOffloadConfig(
                offload_dir=str(tmp_path / "shutdown_store"), shared_storage=True
            ),
            server_index=0,
        )
        root_dir = store.root_dir
        assert os.path.isdir(root_dir)
        worker = SessionServerWorker.__new__(SessionServerWorker)
        worker._disk_store = store
        worker._shutdown(unregister=False)
        assert worker._disk_store is None
        assert not os.path.exists(root_dir)
        assert super_shutdown_calls == [False]

    def test_shared_storage_end_to_end_bytes_tensors_topk_and_slice_read(
        self, tmp_path
    ):
        import math

        from rlinf.workers.rollout.session_server.disk_store import (
            PayloadBlobClientPool,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
            load_offloaded_blobs,
            parse_file_locator,
        )
        from rlinf.workers.rollout.session_server.payload import payload_key_for

        img_bytes = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 16
        experts = torch.arange(64 * 4 * 2, dtype=torch.uint8).reshape(64, 4, 2)
        bf16_tensor = torch.linspace(-3.0, 3.0, 48, dtype=torch.bfloat16).reshape(6, 8)
        empty_tensor = torch.empty((0, 4), dtype=torch.int32)
        topk_ids = [[4, 10, 11, 2**31 + 7], [5, 20, 21, 22]]
        topk_lps = [[-0.1, -1.0, -2.0, -math.inf], [-0.2, -1.5, -2.5, -3.5]]

        async def _run():
            ch = self._make_async_payload_channel(
                f"test-offload-shared-{uuid.uuid4().hex[:8]}"
            )
            store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path),
                    shared_storage=True,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                    io_threads=2,
                ),
                server_index=0,
            )
            failures: list[Any] = []

            async def _on_fail(k):
                failures.append(k)

            writer = PayloadWriter(
                [ch],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=_on_fail,
                on_peer_failure=failures.append,
                disk_store=store,
            )
            try:
                part0 = self._make_part(
                    10,
                    new_images={"sha_img0": img_bytes},
                    extra_blobs={
                        "routed_experts": experts,
                        "scores_bf16": bf16_tensor,
                        "empty_t": empty_tensor,
                    },
                    topk_ids=topk_ids,
                    topk_logprobs=topk_lps,
                )
                inline_bytes, task = await writer.emit_part(0, part0)
                assert inline_bytes < len(img_bytes)
                if task is not None:
                    await task
                assert part0.topk_ids is None and part0.topk_logprobs is None

                sealed = await writer.seal_group(10)
                assert sealed is not None
                blob_locator = sealed.blob_locator
                blob_shared = sealed.blob_shared
                assert blob_locator is not None
                assert blob_shared is True and blob_locator.startswith("file://")
                blob_path = parse_file_locator(blob_locator)
                assert os.path.isfile(blob_path)

                fin = self._make_finalize_part(
                    10,
                    verdicts={
                        0: {
                            "kept_lens": {0: 2},
                            "continues_prev": [False],
                            "is_end": {0: True},
                            "not_training": {},
                            "extra_fields_train": {},
                            "fold_trajectory": False,
                        }
                    },
                    blob_locator=blob_locator,
                    blob_shared=blob_shared,
                )
                assert await writer.put(
                    0, 10, fin, await_completion=True, weight=inline_bytes
                )
                assert not failures

                gp = ch.get(key=payload_key_for(10))
                assert gp.image_blobs is None
                # Zero-byte tensor stays inline; non-empty blobs + top-K offloaded.
                assert gp.extra_blobs is not None and "empty_t" in gp.extra_blobs
                assert "routed_experts" not in gp.extra_blobs
                assert gp.offloaded_blobs is not None and gp.offloaded_blobs.shared
                assert set(gp.offloaded_blobs.entries.keys()) == {
                    "img:sha_img0",
                    "extra:routed_experts",
                    "extra:scores_bf16",
                    "topk_ids:0:0",
                    "topk_logprobs:0:0",
                }
                assert gp.offloaded_blobs.entries["topk_ids:0:0"].dtype == "i64"
                step0 = await store.collect_metrics()
                assert step0["offloaded_blobs_count"] == 5
                assert step0["offloaded_bytes"] > 0
                assert step0["offloaded_disk_bytes"] == os.path.getsize(blob_path)
                assert step0["offloaded_groups_active"] == 1

                pool = PayloadBlobClientPool()
                try:
                    # Partial CP-style leading-axis slice read without consuming file.
                    sliced = pool.read_manifest(
                        gp.offloaded_blobs,
                        keys=["extra:routed_experts", "img:sha_img0"],
                        slices={
                            "extra:routed_experts": (16, 40),
                            "img:sha_img0": (8, 40),
                        },
                        consume=False,
                    )
                    assert torch.equal(sliced["extra:routed_experts"], experts[16:40])
                    assert sliced["img:sha_img0"] == img_bytes[8:40]
                    assert os.path.isfile(blob_path)

                    # Full hydration restores images, extra tensors, and top-K, then unlinks.
                    loaded = load_offloaded_blobs(gp, client_pool=pool, consume=True)
                    assert loaded.offloaded_blobs is None
                    assert loaded.image_blobs == {"sha_img0": img_bytes}
                    assert torch.equal(loaded.extra_blobs["routed_experts"], experts)
                    assert torch.equal(loaded.extra_blobs["scores_bf16"], bf16_tensor)
                    assert loaded.extra_blobs["empty_t"].shape == (0, 4)
                    turn = next(p for p in loaded.parts if not p.last)
                    assert turn.topk_ids == topk_ids
                    assert turn.topk_logprobs is not None
                    assert turn.topk_logprobs[0][3] == -math.inf
                    assert torch.allclose(
                        torch.tensor(turn.topk_logprobs, dtype=torch.float32),
                        torch.tensor(topk_lps, dtype=torch.float32),
                        equal_nan=False,
                    )
                    assembled = assemble_group_payload(
                        loaded,
                        return_logprobs=True,
                        expect_topk=True,
                        merge_continuous_turns=False,
                    )
                    assert assembled.rollout_topk_ids == [topk_ids]
                    assert assembled.rollout_topk_logprobs is not None
                    assert assembled.rollout_topk_logprobs[0][0][3] == -math.inf
                    assert not os.path.exists(blob_path)
                    step1 = await store.collect_metrics()
                    assert step1["offloaded_blobs_count"] == 0
                    assert step1["offloaded_bytes"] == 0
                    assert step1["offloaded_disk_bytes"] == 0
                    assert step1["offloaded_groups_active"] == 0
                finally:
                    pool.close()
            finally:
                await writer.aclose()
                await store.aclose()

        asyncio.run(_run())

    def test_local_storage_http_transport_slice_read_and_error_isolation(
        self, tmp_path
    ):
        from rlinf.scheduler import HTTPServer
        from rlinf.workers.rollout.session_server.disk_store import (
            PayloadBlobClientPool,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
            load_offloaded_blobs,
        )
        from rlinf.workers.rollout.session_server.http_server import (
            register_blob_routes,
        )
        from rlinf.workers.rollout.session_server.payload import payload_key_for

        img_bytes = b"RAWIMAGE" + os.urandom(32 * 1024)
        experts = torch.randint(0, 64, (128, 4, 2), dtype=torch.uint8)
        bf16_vals = torch.randn((16, 32), dtype=torch.bfloat16)

        async def _run():
            server = HTTPServer(host="127.0.0.1", port=0)
            base_url_holder: list[str] = []
            store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path),
                    shared_storage=False,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                    io_threads=2,
                ),
                server_index=0,
                get_base_url=lambda: base_url_holder[0],
            )
            register_blob_routes(server, store)
            await server.start()
            base_url_holder.append(f"http://127.0.0.1:{server.port}")

            ch = self._make_async_payload_channel(
                f"test-offload-local-{uuid.uuid4().hex[:8]}"
            )
            writer = PayloadWriter(
                [ch],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=lambda k: asyncio.sleep(0),
                on_peer_failure=lambda exc: None,
                disk_store=store,
            )
            pool = PayloadBlobClientPool(timeout_s=30.0)
            try:
                part = self._make_part(
                    21,
                    new_images={"sha_local": img_bytes},
                    extra_blobs={"routed_experts": experts, "bf16": bf16_vals},
                )
                _, task = await writer.emit_part(0, part)
                if task is not None:
                    await task
                sealed = await writer.seal_group(21)
                assert sealed is not None
                locator = sealed.blob_locator
                shared = sealed.blob_shared
                assert locator is not None
                assert shared is False
                assert locator.startswith(
                    f"http://127.0.0.1:{server.port}/payload-blobs/"
                )
                assert str(tmp_path) not in locator
                assert len(os.listdir(store.root_dir)) == 1

                # Bad HTTP queries (400 / 404) leave the local offload file intact.
                async with aiohttp.ClientSession() as sess:
                    for query, expected_status in (
                        ("consume=maybe", 400),
                        ('consume=1&slices={"img:sha_local":[5,2]}', 400),
                        ('consume=1&keys=["img:nope"]', 404),
                        ('consume=1&slices={"img:typo":[0,2]}', 404),
                    ):
                        async with sess.get(f"{locator}?{query}") as r:
                            assert r.status == expected_status
                assert len(os.listdir(store.root_dir)) == 1

                fin = self._make_finalize_part(
                    21, blob_locator=locator, blob_shared=False
                )
                assert await writer.put(0, 21, fin, await_completion=True, weight=128)
                gp = ch.get(key=payload_key_for(21))
                assert gp.offloaded_blobs is not None

                # Run synchronous reader off-loop so the server handles the RPC.
                sliced = await asyncio.to_thread(
                    pool.read_manifest,
                    gp.offloaded_blobs,
                    keys=["extra:routed_experts"],
                    slices={"extra:routed_experts": (32, 96)},
                    consume=False,
                )
                assert torch.equal(sliced["extra:routed_experts"], experts[32:96])
                assert len(os.listdir(store.root_dir)) == 1
                assert pool._clients[base_url_holder[0]].transport == "connection"

                # Full consume=True restores all blobs and unlinks in 1 RTT.
                loaded = await asyncio.to_thread(
                    load_offloaded_blobs, gp, client_pool=pool, consume=True
                )
                assert loaded.offloaded_blobs is None
                assert loaded.image_blobs == {"sha_local": img_bytes}
                assert torch.equal(loaded.extra_blobs["routed_experts"], experts)
                assert torch.equal(loaded.extra_blobs["bf16"], bf16_vals)
                assert os.listdir(store.root_dir) == []
                assert store.stats()["offloaded_disk_bytes"] == 0

                # Deleting an already-consumed token is idempotent.
                await asyncio.to_thread(pool.delete_locator, locator)
            finally:
                await asyncio.to_thread(pool.close)
                await writer.aclose()
                await server.close()
                await store.aclose()

        asyncio.run(_run())

    def test_watermark_mid_group_offload_hot_recovery_and_throttling(self, tmp_path):
        from rlinf.workers.rollout.session_server.disk_store import (
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
            load_offloaded_blobs,
        )
        from rlinf.workers.rollout.session_server.payload import payload_key_for

        async def _run():
            ch = self._make_async_payload_channel(
                f"test-offload-watermark-{uuid.uuid4().hex[:8]}"
            )
            store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path),
                    shared_storage=True,
                    max_memory_bytes=5000,
                    min_offload_bytes=128,
                    io_threads=2,
                ),
                server_index=0,
            )
            writer = PayloadWriter(
                [ch],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=lambda k: asyncio.sleep(0),
                on_peer_failure=lambda exc: None,
                disk_store=store,
            )
            try:
                # Group 1 (2 KiB): below 5000B watermark -> stays hot inline.
                n1, t1 = await writer.emit_part(
                    0,
                    self._make_part(1, new_images={"a": b"A" * 2048}),
                    in_flight_inline_bytes=0,
                )
                if t1 is not None:
                    await t1
                assert await writer.seal_group(1) is None
                assert await writer.put(
                    0, 1, self._make_finalize_part(1), await_completion=True, weight=n1
                )
                assert os.listdir(store.root_dir) == []

                # Group 2 Turn 0 (2 KiB): <= 5000B -> hot inline.
                n2_0, t2_0 = await writer.emit_part(
                    0,
                    self._make_part(2, turn_index=0, new_images={"b": b"B" * 2048}),
                    in_flight_inline_bytes=0,
                )
                if t2_0 is not None:
                    await t2_0

                # Group 2 Turn 1 (2 KiB): crosses 5000B mid-group -> offloads.
                n2_1, t2_1 = await writer.emit_part(
                    0,
                    self._make_part(2, turn_index=1, new_images={"c": b"C" * 2048}),
                    in_flight_inline_bytes=n2_0,
                )
                if t2_1 is not None:
                    await t2_1
                sealed2 = await writer.seal_group(2)
                assert sealed2 is not None
                assert await writer.put(
                    0,
                    2,
                    self._make_finalize_part(
                        2,
                        blob_locator=sealed2.blob_locator,
                        blob_shared=sealed2.blob_shared,
                    ),
                    await_completion=True,
                    weight=n2_0 + n2_1,
                )

                # Consume both groups: Group 2 has Turn 0 inline + Turn 1 offloaded.
                gp1 = ch.get(key=payload_key_for(1))
                ch.remove_key(key=payload_key_for(1))
                assert gp1.offloaded_blobs is None and gp1.image_blobs == {
                    "a": b"A" * 2048
                }

                gp2 = ch.get(key=payload_key_for(2))
                ch.remove_key(key=payload_key_for(2))
                assert gp2.image_blobs == {"b": b"B" * 2048}
                assert gp2.offloaded_blobs is not None
                assert set(gp2.offloaded_blobs.entries.keys()) == {"img:c"}
                loaded2 = load_offloaded_blobs(gp2)
                assert loaded2.image_blobs == {"b": b"B" * 2048, "c": b"C" * 2048}
                assert os.listdir(store.root_dir) == []

                # Drained channel recovers hot inline path immediately.
                _, t3 = await writer.emit_part(
                    0,
                    self._make_part(3, new_images={"d": b"D" * 2048}),
                    in_flight_inline_bytes=0,
                )
                if t3 is not None:
                    await t3
                assert await writer.seal_group(3) is None
                assert os.listdir(store.root_dir) == []

                # Short-circuit & steady-state refresh throttling avoid extra RPCs.
                summary_calls = 0

                def _counting_summary():
                    nonlocal summary_calls
                    summary_calls += 1
                    return 4, 8000

                ch.queued_summary = _counting_summary
                # in_flight + candidate > watermark skips queued_summary altogether.
                assert await writer._should_offload_part(6000, 0) is True
                assert summary_calls == 0

                # Above-watermark steady state throttles queued_summary to 1 RPC/TTL.
                writer._approx_queued_bytes = 8000
                writer._last_queued_refresh_at = 0.0
                for _ in range(5):
                    assert await writer._should_offload_part(100, 0) is True
                assert summary_calls == 1
            finally:
                await writer.aclose()
                await store.aclose()

        asyncio.run(_run())

    def test_concurrent_group_writes_and_abort_cleanup(self, tmp_path):
        from rlinf.workers.rollout.session_server.disk_store import (
            OffloadedBlobManifest,
            PayloadBlobClientPool,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
        )

        shared_img = b"SHARED" * 512
        per_traj_tensors = [torch.full((32, 8), i, dtype=torch.int16) for i in range(8)]

        async def _run():
            store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path),
                    shared_storage=True,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                    io_threads=4,
                ),
                server_index=0,
            )
            try:
                refs_list = await asyncio.gather(
                    *[
                        store.write_blobs(
                            100,
                            {
                                "img:shared": shared_img,
                                f"extra:t{i}": per_traj_tensors[i],
                            },
                        )
                        for i in range(8)
                    ]
                )
                merged: dict[str, Any] = {}
                for refs in refs_list:
                    assert refs is not None
                    merged.update(refs)
                sealed = await store.seal_group(100)
                assert sealed is not None and sealed.blob_locator is not None
                manifest = OffloadedBlobManifest(
                    group_id=100,
                    locator=sealed.blob_locator,
                    shared=True,
                    entries=merged,
                )
                pool = PayloadBlobClientPool()
                try:
                    restored = pool.read_manifest(manifest, consume=True)
                    assert restored["img:shared"] == shared_img
                    for i in range(8):
                        assert torch.equal(restored[f"extra:t{i}"], per_traj_tensors[i])
                finally:
                    pool.close()

                # Abort in-flight group: file deleted and late writes return None.
                assert await store.write_blobs(101, {"img:x": b"X" * 1024}) is not None
                await store.abort_group(101)
                assert store.is_group_aborted(101)
                assert await store.write_blobs(101, {"img:y": b"Y" * 1024}) is None
                assert await store.seal_group(101) is None
                assert os.listdir(store.root_dir) == []

                # Abort after seal also unlinks file.
                assert await store.write_blobs(102, {"img:z": b"Z" * 1024}) is not None
                assert await store.seal_group(102) is not None
                assert len(os.listdir(store.root_dir)) == 1
                await store.abort_group(102)
                assert os.listdir(store.root_dir) == []
            finally:
                await store.aclose()

        asyncio.run(_run())

    def test_rollout_buffer_release_payload_cleans_shared_and_local_blobs(
        self, tmp_path
    ):
        from rlinf.data.schema.reasoning_results import GroupMetadata, PayloadRef
        from rlinf.scheduler import HTTPServer
        from rlinf.workers.rollout.session_server.disk_store import (
            AsyncPayloadBlobCleaner,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
        )
        from rlinf.workers.rollout.session_server.http_server import (
            register_blob_routes,
        )
        from rlinf.workers.rollout.session_server.payload import (
            payload_key_for,
            payload_locator_for,
        )
        from rlinf.workers.rollout_buffer.rollout_buffer_worker import (
            RolloutBufferWorker,
        )

        async def _run():
            ch = self._make_async_payload_channel(
                f"test-rbw-release-{uuid.uuid4().hex[:8]}"
            )
            worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
            worker._payload_channels = [ch]
            worker._blob_cleaner = AsyncPayloadBlobCleaner(timeout_s=10.0)
            worker._disk_coordinator = None

            shared_store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / "shared"),
                    shared_storage=True,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                ),
                server_index=0,
            )
            server = HTTPServer(host="127.0.0.1", port=0)
            base_url_holder: list[str] = []
            local_store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / "local"),
                    shared_storage=False,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                ),
                server_index=1,
                get_base_url=lambda: base_url_holder[0],
            )
            register_blob_routes(server, local_store)
            await server.start()
            base_url_holder.append(f"http://127.0.0.1:{server.port}")

            try:
                for gid, store, key in (
                    (301, shared_store, "img:a"),
                    (302, local_store, "img:b"),
                ):
                    await store.write_blobs(gid, {key: b"S" * 2048})
                    sealed = await store.seal_group(gid)
                    assert sealed is not None and len(os.listdir(store.root_dir)) == 1
                    meta = GroupMetadata(
                        group_id=gid,
                        task_name="t",
                        rewards=[1.0],
                        earliest_version=1,
                        completion_version=1,
                        num_gen_tokens=4,
                        num_generate_calls=1,
                        payload_ref=PayloadRef(
                            locator=payload_locator_for(ch),
                            key=payload_key_for(gid),
                            blob_locator=sealed.blob_locator,
                        ),
                    )
                    await worker._release_payload(meta)
                    assert os.listdir(store.root_dir) == []
                assert local_store.stats()["offloaded_disk_bytes"] == 0

                # Releasing a file:// under an unmounted/missing directory logs a warning.
                from rlinf.workers.rollout.session_server.disk_store import (
                    reader as reader_mod,
                )

                warnings_logged: list[str] = []
                orig_warn = reader_mod.logger.warning
                reader_mod.logger.warning = lambda msg, *a, **kw: (
                    warnings_logged.append(str(msg))
                )
                try:
                    missing_uri = (tmp_path / "unmounted_dir" / "g_999.rblob").as_uri()
                    await worker._blob_cleaner.release_locator(missing_uri)
                finally:
                    reader_mod.logger.warning = orig_warn
                assert any("not visible on this node" in msg for msg in warnings_logged)
            finally:
                await worker._blob_cleaner.aclose()
                await server.close()
                await shared_store.aclose()
                await local_store.aclose()

        asyncio.run(_run())

    def test_disk_quota_enforcement_backpressure_and_concurrency(
        self, tmp_path, monkeypatch
    ):
        from rlinf.workers.rollout.session_server.disk_store import (
            BlobCodec,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
            parse_file_locator,
            unlink_offload_file,
        )

        def _hook_quota_wait(store: PayloadDiskStore) -> threading.Event:
            entered = threading.Event()
            orig_wait = store._quota_cond.wait

            def _signaling_wait(timeout=None):
                entered.set()
                return orig_wait(timeout=timeout)

            store._quota_cond.wait = _signaling_wait  # type: ignore[method-assign]
            return entered

        # 1. Sync quota fail, shared-FS lazy refresh, and transient backpressure wait.
        quota_store = PayloadDiskStore(
            PayloadDiskOffloadConfig(
                offload_dir=str(tmp_path / "quota"),
                shared_storage=True,
                max_memory_bytes=0,
                min_offload_bytes=0,
                max_disk_bytes=5000,
                io_threads=2,
            ),
            server_index=0,
        )
        try:
            assert quota_store.write_blobs_sync(1, {"img:a": b"A" * 4000}) is not None
            sealed1 = quota_store.seal_group_sync(1)
            assert sealed1 is not None
            with pytest.raises(OSError, match="disk offload quota exceeded"):
                quota_store.write_blobs_sync(2, {"img:b": b"B" * 2000})

            # Backpressure wait succeeds once another consumer frees space.
            wait_entered = _hook_quota_wait(quota_store)

            def _free_later() -> None:
                assert wait_entered.wait(timeout=5.0)
                assert sealed1.blob_locator is not None
                unlink_offload_file(parse_file_locator(sealed1.blob_locator))

            freer = threading.Thread(target=_free_later)
            freer.start()
            refs2 = quota_store.write_blobs_sync(
                2, {"img:b": b"B" * 2000}, wait_timeout_s=2.0
            )
            freer.join(timeout=2.0)
            assert refs2 is not None and "img:b" in refs2
            quota_store.abort_group_sync(2)

            # Late oversized write on an already-aborted group returns None (no OSError).
            assert quota_store.write_blobs_sync(2, {"img:huge": b"H" * 10000}) is None
        finally:
            quota_store.close()

        # 2. Oversized write & timeout proactively abort in store and zero pending_bytes.
        async def _run_oversized_writer() -> None:
            store_os = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / "oversized"),
                    shared_storage=False,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                    max_disk_bytes=4096,
                    io_threads=1,
                ),
                server_index=0,
                get_base_url=lambda: "http://127.0.0.1:1",
            )
            ch = self._make_async_payload_channel(
                f"test-oversized-{uuid.uuid4().hex[:8]}"
            )
            failed_keys: list[Any] = []

            async def _on_fail(k):
                failed_keys.append(k)

            writer = PayloadWriter(
                [ch],
                max_pending_bytes=64 * 1024,
                put_timeout_s=0.25,
                on_write_failure=_on_fail,
                on_peer_failure=failed_keys.append,
                disk_store=store_os,
            )
            try:
                _, task = await writer.emit_part(
                    0,
                    self._make_part(99, new_images={"big": b"X" * 8192}),
                    in_flight_inline_bytes=0,
                )
                if task is not None:
                    await task
                assert len(failed_keys) == 1
                assert writer.pending_bytes == 0
                assert store_os.is_group_aborted(99)

                # Fill quota so group 100 times out inside write_blobs; _offload_and_put
                # must proactively abort group 100 even though _on_fail does not.
                assert await store_os.write_blobs(98, {"img:fill": b"F" * 4000})
                _, task_to = await writer.emit_part(
                    0,
                    self._make_part(100, new_images={"wait": b"W" * 1000}),
                    in_flight_inline_bytes=0,
                )
                if task_to is not None:
                    await task_to
                assert len(failed_keys) == 2
                assert writer.pending_bytes == 0
                assert store_os.is_group_aborted(100)
            finally:
                await writer.aclose()
                await store_os.aclose()
            # Closing a local-disk store zeroes live disk bytes cleanly.
            assert store_os.stats()["offloaded_disk_bytes"] == 0
            assert store_os.stats()["offloaded_groups_active"] == 0

        asyncio.run(_run_oversized_writer())

        # 3. Concurrent pwrite_all() + _reserve_disk_quota() accounts in-flight bytes cleanly.
        orig_pwrite = BlobCodec.pwrite_all
        for shared_mode in (False, True):
            wrote_event = threading.Event()
            resume_event = threading.Event()
            paused_once = False

            def _pausing_pwrite(fd, offset, view):
                nonlocal paused_once
                orig_pwrite(fd, offset, view)
                if not paused_once:
                    paused_once = True
                    wrote_event.set()
                    resume_event.wait(timeout=5.0)

            monkeypatch.setattr(BlobCodec, "pwrite_all", _pausing_pwrite)
            store_conc = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / f"conc_{shared_mode}"),
                    shared_storage=shared_mode,
                    max_disk_bytes=5000,
                    io_threads=2,
                ),
                server_index=0,
                get_base_url=lambda: "http://127.0.0.1:1",
            )
            try:
                errors: list[BaseException] = []

                def _thread_a():
                    try:
                        store_conc.write_blobs_sync(1, {"img:a": b"A" * 3000})
                    except BaseException as exc:
                        errors.append(exc)

                t_a = threading.Thread(target=_thread_a)
                t_a.start()
                assert wrote_event.wait(timeout=5.0)

                if shared_mode:
                    assert (
                        store_conc.write_blobs_sync(2, {"img:b": b"B" * 1000})
                        is not None
                    )
                    with pytest.raises(OSError, match="quota exceeded"):
                        store_conc.write_blobs_sync(3, {"img:c": b"C" * 2000})
                else:
                    with pytest.raises(OSError, match="quota exceeded"):
                        store_conc.write_blobs_sync(2, {"img:b": b"B" * 3000})

                resume_event.set()
                t_a.join(timeout=5.0)
                assert not errors
                store_conc.abort_group_sync(1)
                if shared_mode:
                    store_conc.abort_group_sync(2)
                assert store_conc.stats()["offloaded_disk_bytes"] == 0
                assert store_conc.stats()["offloaded_groups_active"] == 0
            finally:
                resume_event.set()
                monkeypatch.setattr(BlobCodec, "pwrite_all", orig_pwrite)
                store_conc.close()

        # 4. Async backpressure must never deadlock HTTP consume/delete, seal,
        #    abort, or collect_metrics even when io_threads=1 is saturated by writers.
        async def _run_pool_isolation_checks() -> None:
            # 4a. Local-disk mode: saturated writer unblocked by handle_http_get
            #     and handle_http_delete on the control pool.
            local_store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / "bp_local"),
                    shared_storage=False,
                    max_disk_bytes=5000,
                    io_threads=1,
                ),
                server_index=0,
                get_base_url=lambda: "http://127.0.0.1:1",
            )
            try:
                assert (
                    await local_store.write_blobs(1, {"img:a": b"A" * 4000}) is not None
                )
                sealed1 = await local_store.seal_group(1)
                assert sealed1 is not None and sealed1.blob_locator is not None
                token1 = sealed1.blob_locator.rsplit("/", 1)[-1]

                w2_entered = _hook_quota_wait(local_store)
                blocked_w2 = asyncio.create_task(
                    local_store.write_blobs(
                        2, {"img:b": b"B" * 2000}, wait_timeout_s=5.0
                    )
                )
                assert await asyncio.to_thread(w2_entered.wait, 5.0)
                assert not blocked_w2.done()
                fetched = await asyncio.wait_for(
                    local_store.handle_http_get(token1, consume=True), timeout=2.0
                )
                assert fetched["group_id"] == 1
                refs2 = await asyncio.wait_for(blocked_w2, timeout=2.0)
                assert refs2 is not None and "img:b" in refs2

                sealed2 = await local_store.seal_group(2)
                assert sealed2 is not None and sealed2.blob_locator is not None
                token2 = sealed2.blob_locator.rsplit("/", 1)[-1]
                w3_entered = _hook_quota_wait(local_store)
                blocked_w3 = asyncio.create_task(
                    local_store.write_blobs(
                        3, {"img:c": b"C" * 4000}, wait_timeout_s=5.0
                    )
                )
                assert await asyncio.to_thread(w3_entered.wait, 5.0)
                assert not blocked_w3.done()
                assert (
                    await asyncio.wait_for(
                        local_store.handle_http_delete(token2), timeout=2.0
                    )
                    is True
                )
                refs3 = await asyncio.wait_for(blocked_w3, timeout=2.0)
                assert refs3 is not None and "img:c" in refs3

                # Aborting a group currently waiting on quota wakes it immediately.
                w4_entered = _hook_quota_wait(local_store)
                blocked_w4 = asyncio.create_task(
                    local_store.write_blobs(
                        4, {"img:d": b"D" * 2000}, wait_timeout_s=5.0
                    )
                )
                assert await asyncio.to_thread(w4_entered.wait, 5.0)
                assert not blocked_w4.done()
                await asyncio.wait_for(local_store.abort_group(4), timeout=2.0)
                assert await asyncio.wait_for(blocked_w4, timeout=2.0) is None
            finally:
                await local_store.aclose()

            # 4b. Shared-storage mode: saturated writer does not starve
            #     seal_group, collect_metrics, or abort_group.
            shared_store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / "bp_shared"),
                    shared_storage=True,
                    max_disk_bytes=5000,
                    io_threads=1,
                ),
                server_index=0,
            )
            try:
                assert (
                    await shared_store.write_blobs(10, {"img:a": b"A" * 4000})
                    is not None
                )
                w11_entered = _hook_quota_wait(shared_store)
                blocked_w11 = asyncio.create_task(
                    shared_store.write_blobs(
                        11, {"img:b": b"B" * 2000}, wait_timeout_s=5.0
                    )
                )
                assert await asyncio.to_thread(w11_entered.wait, 5.0)
                assert not blocked_w11.done()
                sealed10 = await asyncio.wait_for(
                    shared_store.seal_group(10), timeout=2.0
                )
                assert sealed10 is not None
                metrics = await asyncio.wait_for(
                    shared_store.collect_metrics(), timeout=2.0
                )
                assert metrics["offloaded_disk_bytes"] == 4000
                await asyncio.wait_for(shared_store.abort_group(10), timeout=2.0)
                refs11 = await asyncio.wait_for(blocked_w11, timeout=2.0)
                assert refs11 is not None and "img:b" in refs11
            finally:
                await shared_store.aclose()

        asyncio.run(_run_pool_isolation_checks())

        # 5. Concurrent shared-usage reconcile during abort must never
        #    double-subtract _approx_disk_bytes below another live group's bytes.
        store_race = PayloadDiskStore(
            PayloadDiskOffloadConfig(
                offload_dir=str(tmp_path / "double_sub"),
                shared_storage=True,
                max_disk_bytes=5000,
            ),
            server_index=0,
        )
        try:
            assert store_race.write_blobs_sync(1, {"img:a": b"A" * 3000}) is not None
            assert store_race.write_blobs_sync(2, {"img:b": b"B" * 2000}) is not None
            orig_close_unlink = store_race._close_and_unlink_active

            def _reconciling_unlink(state):
                unlinked = orig_close_unlink(state)
                store_race._refresh_shared_usage_sync()
                return unlinked

            store_race._close_and_unlink_active = _reconciling_unlink  # type: ignore[method-assign]
            store_race.abort_group_sync(1)
            assert store_race._approx_disk_bytes == 2000
            with pytest.raises(OSError, match="quota exceeded"):
                store_race.write_blobs_sync(3, {"img:c": b"C" * 3500})

            # Same check for sealed shared_path unlinked while a reconcile runs.
            assert store_race.seal_group_sync(2) is not None
            assert store_race.write_blobs_sync(4, {"img:d": b"D" * 1500}) is not None
            from rlinf.workers.rollout.session_server.disk_store import (
                writer as writer_mod,
            )

            orig_unlink_fn = writer_mod.unlink_offload_file

            def _reconciling_shared_unlink(path):
                res = orig_unlink_fn(path)
                store_race._refresh_shared_usage_sync()
                return res

            monkeypatch.setattr(
                writer_mod, "unlink_offload_file", _reconciling_shared_unlink
            )
            store_race.abort_group_sync(2)
            assert store_race._approx_disk_bytes == 1500
        finally:
            store_race.close()

    def test_compression_codecs_roundtrip_and_slice_read(self, tmp_path):
        from rlinf.scheduler.transport.compression import TensorCodec
        from rlinf.workers.rollout.session_server.disk_store import (
            OffloadedBlobManifest,
            PayloadBlobClientPool,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
        )

        compressible = torch.zeros((256, 32), dtype=torch.uint8)
        compressible[::4] = 7
        incompressible = os.urandom(4096)

        for codec_name in ("lz4", "zstd"):
            try:
                TensorCodec.probe_library(codec_name)
            except RuntimeError:
                continue
            comp_store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / f"comp_{codec_name}"),
                    shared_storage=True,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                    compression=codec_name,
                ),
                server_index=0,
            )
            pool = PayloadBlobClientPool()
            try:
                refs = comp_store.write_blobs_sync(
                    55,
                    {"extra:experts": compressible, "img:random": incompressible},
                )
                assert refs is not None
                assert refs["extra:experts"].codec == codec_name
                assert refs["extra:experts"].nbytes < int(compressible.numel())
                assert refs["extra:experts"].raw_nbytes == int(compressible.numel())
                assert refs["img:random"].codec == "raw"
                assert refs["img:random"].nbytes == len(incompressible)

                sealed = comp_store.seal_group_sync(55)
                assert sealed is not None and sealed.blob_locator is not None
                manifest = OffloadedBlobManifest(
                    group_id=55,
                    locator=sealed.blob_locator,
                    shared=True,
                    entries=refs,
                )
                sliced = pool.read_manifest(
                    manifest,
                    keys=["extra:experts"],
                    slices={"extra:experts": (10, 50)},
                    consume=False,
                )
                assert torch.equal(sliced["extra:experts"], compressible[10:50])

                full = pool.read_manifest(manifest, consume=True)
                assert torch.equal(full["extra:experts"], compressible)
                assert full["img:random"] == incompressible
            finally:
                pool.close()
                comp_store.close()

    def test_agentic_entry_end_to_end_multimodal_offload_and_abort(self, tmp_path):
        from PIL import Image

        from rlinf.data.schema.reasoning_results import (
            DynamicRolloutResult,
            GroupDelivery,
            GroupMetadata,
        )
        from rlinf.workers.rollout.session_server.assembly import (
            receive_rollout_result,
        )
        from rlinf.workers.rollout.session_server.disk_store import (
            PayloadBlobClientPool,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
        )

        png_buf = io.BytesIO()
        Image.new("RGB", (16, 16), color=(20, 120, 220)).save(png_buf, format="PNG")
        img_bytes = png_buf.getvalue()

        class _SimpleTok:
            eos_token_id = 2

            def convert_tokens_to_ids(self, token):
                return 11 if token == "<|image_pad|>" else -1

        class _FakeMMProcessor:
            def __init__(self):
                self.image_token = "<|image_pad|>"
                self.tokenizer = _SimpleTok()

                class _ImgProc:
                    merge_size = 1

                    def __call__(self, images, return_tensors="pt"):
                        del images, return_tensors
                        return {
                            "pixel_values": torch.ones((4, 3), dtype=torch.float32),
                            "image_grid_thw": torch.tensor(
                                [[1, 2, 2]], dtype=torch.long
                            ),
                        }

                self.image_processor = _ImgProc()

            def __call__(self, text=None, images=None, return_tensors=None, **kwargs):
                del text, return_tensors, kwargs
                n = len(images) if images else 0
                return {
                    "pixel_values": torch.ones((n * 4, 3), dtype=torch.float32),
                    "image_grid_thw": torch.tensor([[1, 2, 2]] * n, dtype=torch.long),
                }

        async def _run():
            payload_ch = self._make_async_payload_channel(
                f"test-entry-offload-payload-{uuid.uuid4().hex[:8]}"
            )
            out_ch = self._make_async_simple_channel(
                f"test-entry-offload-out-{uuid.uuid4().hex[:8]}"
            )
            delivery_ch = self._make_async_simple_channel(
                f"test-entry-offload-delivery-{uuid.uuid4().hex[:8]}"
            )
            store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path),
                    shared_storage=True,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                ),
                server_index=0,
            )
            cfg = self._make_agentic_entry_cfg()
            entry = AgenticEntry(
                cfg,
                rank=0,
                select_backend_client=lambda idx: self._StubBackend(prompt_tokens=5),
                get_min_loaded_version=lambda: 1,
                record_forward=lambda dt, n=1: None,
                fail_serving=lambda ctx, exc: None,
                metrics={"session_server/payload_write_failed": 0},
                sampling_params={"max_new_tokens": 8},
            )
            writer = PayloadWriter(
                [payload_ch],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=entry.note_write_failure,
                on_peer_failure=lambda exc: None,
                disk_store=store,
            )
            entry.bind_runtime(agent_output_channel=out_ch, payload_writer=writer)
            pool = PayloadBlobClientPool()
            try:
                # 1. Multimodal group completes, offloads image, and actor loads it.
                sid = (
                    await entry.create_session(
                        {
                            "group_id": 500,
                            "traj_index": 0,
                            "group_size": 1,
                            "task_name": "t",
                        }
                    )
                ).content["session_id"]
                assert (
                    await entry.generate(
                        sid,
                        {
                            "input_ids": [1, 11],
                            "image_data": [img_bytes],
                            "sampling_params": {"max_new_tokens": 8},
                        },
                    )
                ).status_code == 200
                assert (
                    await entry.close_session(sid, {"kept_lens": {"0": 2}})
                ).status_code == 200
                assert (await entry.reward(sid, {"reward": 1.0})).status_code == 200

                meta = out_ch.get()
                assert isinstance(meta, GroupMetadata)
                assert meta.payload_ref.blob_locator is not None
                assert meta.payload_ref.blob_locator.startswith("file://")
                assert len(os.listdir(store.root_dir)) == 1
                assert entry._in_flight_inline_bytes() == 0

                delivery_ch.put(
                    GroupDelivery(
                        group_id=meta.group_id,
                        task_name=meta.task_name,
                        payload_ref=meta.payload_ref,
                    )
                )
                assembled = receive_rollout_result(
                    delivery_ch,
                    [payload_ch],
                    cfg,
                    processor=_FakeMMProcessor(),
                    blob_client_pool=pool,
                )
                assert isinstance(assembled, DynamicRolloutResult)
                assert assembled.multi_modal_inputs is not None
                assert assembled.multi_modal_inputs[0]["pixel_values"].shape == (4, 3)
                assert os.listdir(store.root_dir) == []

                # 2. Aborted multimodal group cleans up its offloaded .rblob file.
                sid2 = (
                    await entry.create_session(
                        {
                            "group_id": 501,
                            "traj_index": 0,
                            "group_size": 1,
                            "task_name": "t",
                        }
                    )
                ).content["session_id"]
                assert (
                    await entry.generate(
                        sid2,
                        {
                            "input_ids": [1, 11],
                            "image_data": [img_bytes],
                            "sampling_params": {"max_new_tokens": 8},
                        },
                    )
                ).status_code == 200
                await writer.flush()
                assert len(os.listdir(store.root_dir)) == 1
                assert (
                    await entry.abort(501, {"reason": "env_error"})
                ).status_code == 200
                assert os.listdir(store.root_dir) == []
                assert entry._in_flight_inline_bytes() == 0
            finally:
                pool.close()
                await writer.aclose()
                await store.aclose()

        asyncio.run(_run())

    def test_watermark_refresh_timeout_and_peer_error_isolation(self, tmp_path):
        from rlinf.scheduler import PeerCommunicationError
        from rlinf.workers.rollout.session_server.disk_store import (
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
        )

        async def _run() -> None:
            # 1. Slow queued_summary() times out without failing writes or leaking tasks.
            store_to = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / "refresh_timeout"),
                    shared_storage=True,
                    max_memory_bytes=100,
                    min_offload_bytes=0,
                ),
                server_index=0,
            )
            ch_slow = self._make_async_payload_channel(
                f"test-slow-summary-{uuid.uuid4().hex[:8]}"
            )
            release_slow = threading.Event()
            ch_slow.queued_summary = lambda: (release_slow.wait(timeout=2.0), (0, 0))[1]
            failures: list[Any] = []

            async def _on_wf(key):
                failures.append(key)

            writer_to = PayloadWriter(
                [ch_slow],
                max_pending_bytes=64 * 1024,
                put_timeout_s=0.05,
                on_write_failure=_on_wf,
                on_peer_failure=failures.append,
                disk_store=store_to,
            )
            writer_to._approx_queued_bytes = 200
            try:
                part = self._make_part(1, new_images={"h1": b"X" * 60})
                _, task = await writer_to.emit_part(0, part, in_flight_inline_bytes=0)
                if task is not None:
                    await task
                assert (
                    part.offloaded_blobs is not None
                    and "img:h1" in part.offloaded_blobs
                )
                assert not failures
            finally:
                release_slow.set()
                await writer_to.aclose()
                assert not writer_to._tasks
                await store_to.aclose()

            # 2. PeerCommunicationError during refresh voids group and returns HTTP 410.
            store_peer = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / "refresh_peer"),
                    shared_storage=True,
                    max_memory_bytes=100,
                    min_offload_bytes=0,
                ),
                server_index=0,
            )
            ch_dead = self._make_async_payload_channel(
                f"test-dead-summary-{uuid.uuid4().hex[:8]}"
            )
            out_ch = self._make_async_simple_channel(
                f"test-dead-out-{uuid.uuid4().hex[:8]}"
            )

            def _boom_summary():
                raise PeerCommunicationError("channel worker died")

            ch_dead.queued_summary = _boom_summary
            peer_errs: list[Any] = []
            entry = AgenticEntry(
                self._make_agentic_entry_cfg(),
                rank=0,
                select_backend_client=lambda idx: self._StubBackend(),
                get_min_loaded_version=lambda: 1,
                record_forward=lambda dt, n=1: None,
                fail_serving=lambda ctx, exc: peer_errs.append((ctx, exc)),
                metrics={"session_server/payload_write_failed": 0},
                sampling_params={"max_new_tokens": 4},
            )
            writer_dead = PayloadWriter(
                [ch_dead],
                max_pending_bytes=64 * 1024,
                put_timeout_s=1.0,
                on_write_failure=entry.note_write_failure,
                on_peer_failure=lambda exc: peer_errs.append(("peer", exc)),
                disk_store=store_peer,
            )
            writer_dead._approx_queued_bytes = 200
            entry.bind_runtime(agent_output_channel=out_ch, payload_writer=writer_dead)
            try:
                sid = (
                    await entry.create_session(
                        {
                            "group_id": 601,
                            "traj_index": 0,
                            "group_size": 1,
                            "task_name": "t",
                        }
                    )
                ).content["session_id"]
                resp = await entry.generate(
                    sid,
                    {
                        "input_ids": [1, 11],
                        "image_data": [b"Z" * 60],
                        "sampling_params": {"max_new_tokens": 4},
                    },
                )
                assert resp.status_code == 410
                assert entry._groups[601].discard_reason == "payload_write_failed"
                assert len(peer_errs) == 1
            finally:
                await writer_dead.aclose()
                await store_peer.aclose()

        asyncio.run(_run())

    def test_disk_offload_locator_encoding_and_blob_edge_cases(self, tmp_path):
        import array

        from rlinf.workers.rollout.session_server.disk_store import (
            OffloadedBlobManifest,
            PayloadBlobClientPool,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
            blob_nbytes,
            parse_file_locator,
        )

        # 1. Special chars in file:// path, non-byte memoryview, duplicate non-img key,
        #    non-destructive bad consume=True read, and empty <run_id> dir cleanup.
        special_dir = tmp_path / "run#1?q=2 dir%20name"
        store_special = PayloadDiskStore(
            PayloadDiskOffloadConfig(offload_dir=str(special_dir), shared_storage=True),
            server_index=0,
        )
        parent_run_dir = os.path.dirname(store_special.root_dir)
        pool = PayloadBlobClientPool()
        try:
            arr = array.array("i", [10, 20, 30, 40])
            mv = memoryview(arr)
            assert blob_nbytes(mv) == 16
            neg_view = torch._neg_view(torch.tensor([1.0, 2.0, 3.0]))
            refs = store_special.write_blobs_sync(
                1, {"extra:ints": mv, "extra:neg": neg_view, "img:sha": b"TAIL"}
            )
            assert refs is not None
            assert refs["extra:ints"].nbytes == 16

            with pytest.raises(ValueError, match="Duplicate offloaded blob key"):
                store_special.write_blobs_sync(1, {"extra:ints": b"dup"})

            sealed = store_special.seal_group_sync(1)
            assert sealed is not None and sealed.blob_locator is not None
            locator = sealed.blob_locator
            shared = sealed.blob_shared
            assert shared is True and parse_file_locator(locator).endswith(".rblob")
            with pytest.raises(ValueError, match="local"):
                parse_file_locator("file://remote-host/etc/passwd")

            manifest = OffloadedBlobManifest(
                group_id=1, locator=locator, shared=True, entries=refs
            )
            with pytest.raises(KeyError):
                pool.read_manifest(manifest, keys=["img:missing"], consume=True)
            with pytest.raises(KeyError, match="Slice key"):
                pool.read_manifest(
                    manifest,
                    keys=["extra:neg"],
                    slices={"extra:typo": (0, 1)},
                    consume=False,
                )
            with pytest.raises(KeyError, match="Slice key"):
                pool.read_manifest(
                    manifest,
                    keys=[],
                    slices={"extra:typo": (0, 1)},
                    consume=True,
                )
            assert os.path.isfile(parse_file_locator(locator))

            restored = pool.read_manifest(manifest, consume=True)
            assert restored["extra:ints"] == arr.tobytes()
            assert torch.equal(restored["extra:neg"], torch.tensor([-1.0, -2.0, -3.0]))
            assert restored["img:sha"] == b"TAIL"
            assert not os.path.exists(parse_file_locator(locator))

            # Empty-key consume=True still deletes the backing file cleanly.
            refs_empty = store_special.write_blobs_sync(2, {"img:e": b"EMPTY"})
            sealed_empty = store_special.seal_group_sync(2)
            assert (
                refs_empty is not None
                and sealed_empty is not None
                and sealed_empty.blob_locator is not None
            )
            empty_manifest = OffloadedBlobManifest(
                group_id=2,
                locator=sealed_empty.blob_locator,
                shared=True,
                entries=refs_empty,
            )
            assert pool.read_manifest(empty_manifest, keys=[], consume=True) == {}
            assert not os.path.exists(parse_file_locator(sealed_empty.blob_locator))
        finally:
            pool.close()
            store_special.close()
        assert not os.path.exists(parent_run_dir)

        # 2. Partial multi-blob dtype error accounts written bytes both before and after abort.
        store_err = PayloadDiskStore(
            PayloadDiskOffloadConfig(
                offload_dir=str(tmp_path / "err"), shared_storage=False
            ),
            server_index=0,
            get_base_url=lambda: "http://127.0.0.1:1",
        )
        try:
            assert store_err.write_blobs_sync(10, {"img:a": b"A" * 1000}) is not None
            with pytest.raises(ValueError, match="Unsupported torch.dtype"):
                store_err.write_blobs_sync(
                    11,
                    {
                        "img:ok": b"B" * 2000,
                        "extra:bad": torch.empty(2, dtype=torch.uint16),
                    },
                )
            assert store_err.stats()["offloaded_disk_bytes"] == 3000
            store_err.abort_group_sync(11)
            assert store_err.stats()["offloaded_disk_bytes"] == 1000
        finally:
            store_err.close()

        # 3. Finalizing groups stay counted in _in_flight_inline_bytes() until
        #    finalize_part settles on the payload channel.
        async def _run_finalizing_bytes_check() -> None:
            cfg = OmegaConf.create(
                {
                    "runner": {"seq_length": 128},
                    "algorithm": {"group_size": 1, "recompute_logprobs": False},
                    "rollout": {
                        "return_logprobs": True,
                        "detokenize": False,
                        "router": {"max_idle_secs": 60.0},
                    },
                    "session_server": {
                        "per_task": {},
                        "verify_assembly": False,
                        "chat_template_kwargs": {},
                        "use_media_urls": False,
                        "merge_continuous_turns": "auto",
                    },
                }
            )

            class _SimpleBackend:
                async def async_post(self, path, body, headers=None, timeout_s=None):
                    del path, body, headers, timeout_s
                    return {
                        "output_ids": [40, 2],
                        "meta_info": {
                            "finish_reason": {"type": "stop", "matched": 2},
                            "weight_version": 1,
                            "prompt_tokens": 2,
                            "output_token_logprobs": [[-0.1, 40], [-0.2, 2]],
                            "cached_tokens": 0,
                        },
                    }

            entry = AgenticEntry(
                cfg,
                rank=0,
                select_backend_client=lambda idx: _SimpleBackend(),
                get_min_loaded_version=lambda: 1,
                record_forward=lambda dt, n=1: None,
                fail_serving=lambda ctx, exc: None,
                metrics={"session_server/payload_write_failed": 0},
                sampling_params={"max_new_tokens": 4},
            )
            ch_pl = self._make_async_payload_channel(
                f"test-fin-pl-{uuid.uuid4().hex[:8]}"
            )
            ch_out = self._make_async_simple_channel(
                f"test-fin-out-{uuid.uuid4().hex[:8]}"
            )
            writer = PayloadWriter(
                [ch_pl],
                max_pending_bytes=64 * 1024,
                put_timeout_s=5.0,
                on_write_failure=entry.note_write_failure,
                on_peer_failure=lambda exc: None,
            )
            entry.bind_runtime(agent_output_channel=ch_out, payload_writer=writer)
            seen_in_flight_during_seal: list[int] = []
            seen_in_flight_after_put: list[int] = []
            orig_seal = writer.seal_group
            orig_put = writer.put

            async def _spy_seal(gid):
                seen_in_flight_during_seal.append(entry._in_flight_inline_bytes())
                return await orig_seal(gid)

            async def _spy_put(*args, **kwargs):
                res = await orig_put(*args, **kwargs)
                seen_in_flight_after_put.append(entry._in_flight_inline_bytes())
                return res

            writer.seal_group = _spy_seal
            writer.put = _spy_put
            try:
                sid = (
                    await entry.create_session(
                        {
                            "group_id": 701,
                            "traj_index": 0,
                            "group_size": 1,
                            "task_name": "t",
                        }
                    )
                ).content["session_id"]
                assert (
                    await entry.generate(
                        sid,
                        {
                            "input_ids": [1, 2],
                            "sampling_params": {"max_new_tokens": 4},
                        },
                    )
                ).status_code == 200
                expected_bytes = entry._groups[701].payload_bytes
                assert expected_bytes > 0
                assert (
                    await entry.close_session(sid, {"kept_lens": {"0": 2}})
                ).status_code == 200
                assert (await entry.reward(sid, {"reward": 1.0})).status_code == 200
                assert seen_in_flight_during_seal == [expected_bytes]
                assert seen_in_flight_after_put == [expected_bytes]
                assert entry._in_flight_inline_bytes() == 0
            finally:
                await writer.aclose()

        asyncio.run(_run_finalizing_bytes_check())

        # 4. collect_metrics() handles control executor shutdown race cleanly.
        async def _run_collect_race() -> None:
            store_race = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=str(tmp_path / "collect_race"),
                    shared_storage=True,
                ),
                server_index=0,
            )
            store_race.write_blobs_sync(1, {"img:r": b"R" * 128})
            store_race._ctrl_executor.shutdown(wait=True)
            loop = asyncio.get_running_loop()
            orig_run_in_exec = loop.run_in_executor

            def _closing_run_in_exec(executor, fn, *args):
                store_race._closed = True
                return orig_run_in_exec(executor, fn, *args)

            loop.run_in_executor = _closing_run_in_exec
            try:
                metrics = await store_race.collect_metrics()
            finally:
                loop.run_in_executor = orig_run_in_exec
            assert metrics["offloaded_bytes"] == 128
            assert metrics["offloaded_blobs_count"] == 1
            assert metrics["offloaded_disk_bytes"] == 0
            assert metrics["offloaded_groups_active"] == 0
            store_race._closed = False
            store_race.close()

        asyncio.run(_run_collect_race())

    def test_async_agent_runner_teardown_on_abnormal_and_normal_exit(self):
        """AsyncAgentRunner.run() cleans up rollouts on failure without double-stopping."""
        pytest.importorskip("pandas", exc_type=ImportError)
        import contextlib
        from collections import defaultdict
        from types import SimpleNamespace

        from rlinf.runners.async_agent_runner import AsyncAgentRunner
        from rlinf.utils.runner_utils import CheckpointManager

        class _NoopTimer:
            def __call__(self, _name):
                return contextlib.nullcontext()

            def consume_durations(self):
                return {}

        for fail_in_stop_rollouts in (False, True):
            events: list[str] = []
            runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
            runner._checkpoint_manager = CheckpointManager()
            runner._persist_completed_groups = False
            runner._run_id = "test-run"
            runner._auto_resume_requested = False
            runner._resumed_from_checkpoint = False
            runner._pending_cleanup_handles = []
            runner.global_steps = 0
            runner.max_steps = 1
            runner.run_timer = SimpleNamespace(
                start_time=lambda: None, is_finished=lambda: False
            )
            runner.timer = _NoopTimer()
            runner._rollout_loaded_versions = {0: 0}
            runner._session_server = None
            runner._session_payload_channels = []
            runner.solid_rollouts = {}
            runner.tool_workers = []
            runner.generate_input_channel = None
            runner.generate_output_channel = None
            runner.dataloader_channel = None
            runner.agent_output_channel = None
            runner.agent_metric_channel = None
            runner.rollout_channel = None
            runner.metric_logger = SimpleNamespace(
                log=lambda *a, **kw: None, finish=lambda: None
            )
            runner._sync_weights_for_instances = lambda **kw: None
            runner._push_loaded_versions_to_session_servers = lambda: None
            runner.rollout = SimpleNamespace(
                rollout_serverless=lambda *a, **kw: "rollout_h"
            )
            runner._stop_resident_workers = lambda a, b: events.append("stop_residents")

            def _stop_rollouts_spy(raise_err=fail_in_stop_rollouts, log=events):
                log.append("stop_rollouts")
                if raise_err:
                    raise RuntimeError("teardown_err")

            runner._stop_rollouts = _stop_rollouts_spy

            if fail_in_stop_rollouts:
                runner.cfg = OmegaConf.create(
                    {
                        "runner": {"val_check_interval": -1, "save_interval": -1},
                        "algorithm": {"n_minibatches": 1},
                    }
                )
                runner.rollout_buffer = SimpleNamespace(
                    set_loaded_versions=lambda v: SimpleNamespace(wait=lambda: None),
                    run_continuously=lambda **kw: "buf_h",
                    release_batch=lambda version: SimpleNamespace(wait=lambda: None),
                    get_metrics=lambda: SimpleNamespace(
                        wait=lambda: [defaultdict(int)]
                    ),
                )
                runner.actor = SimpleNamespace(
                    run_training=lambda **kw: SimpleNamespace(
                        consume_duration=lambda: 0.0
                    )
                )
                runner._wait_actor = lambda *a, **kw: [({}, [{}])]
                runner.agent_loop = SimpleNamespace(
                    run_agentloop_rollout_continuously=lambda **kw: "agent_h",
                    pop_idle_stats=lambda: SimpleNamespace(wait=lambda: []),
                    num_inflight_groups=lambda: SimpleNamespace(wait=lambda: [0]),
                )
                runner.get_agent_metrics = lambda: {}
                with pytest.raises(RuntimeError, match="teardown_err"):
                    runner.run()
                assert events == ["stop_residents", "stop_rollouts"]
            else:
                runner.rollout_buffer = SimpleNamespace(
                    set_loaded_versions=lambda v: SimpleNamespace(wait=lambda: None),
                    run_continuously=lambda **kw: "buf_h",
                    release_batch=lambda version: (_ for _ in ()).throw(
                        RuntimeError("boom")
                    ),
                )
                runner.agent_loop = SimpleNamespace(
                    run_agentloop_rollout_continuously=lambda **kw: "agent_h"
                )
                with pytest.raises(RuntimeError, match="boom"):
                    runner.run()
                assert events == ["stop_residents", "stop_rollouts"]

    def test_persist_completed_groups_config_validation(self, tmp_path, monkeypatch):
        import rlinf.config as cfg_mod
        from rlinf.config import validate_session_server_cfg

        placement = SimpleNamespace(rollout_num_model_instances=2)
        monkeypatch.setitem(sys.modules, "sglang_router", SimpleNamespace())
        monkeypatch.setattr(cfg_mod, "Cluster", lambda *a, **kw: None)
        monkeypatch.setattr(
            cfg_mod, "ModelParallelComponentPlacement", lambda *a, **kw: placement
        )
        rollout_block = {
            "rollout_backend": "sglang",
            "sglang": {"backend_type": "server"},
            "pause_mode": "retract",
        }
        actor_block = {"training_backend": "fsdp"}
        # Default is False even when disk_offload block is omitted.
        base_cfg = OmegaConf.create(
            {
                "runner": {
                    "task_type": "reasoning",
                    "async_mode": True,
                    "enable_per_step_save": False,
                },
                "cluster": {"num_nodes": 1},
                "actor": actor_block,
                "rollout": rollout_block,
                "session_server": {"enable": True},
            }
        )
        validated = validate_session_server_cfg(base_cfg)
        assert validated.session_server.disk_offload.persist_completed_groups is False

        # Non-boolean value rejected.
        with pytest.raises(ValueError, match="persist_completed_groups must be a bool"):
            validate_session_server_cfg(
                OmegaConf.create(
                    {
                        "runner": {"task_type": "reasoning"},
                        "rollout": rollout_block,
                        "session_server": {
                            "enable": False,
                            "disk_offload": {"persist_completed_groups": "yes"},
                        },
                    }
                )
            )

        # Requires session_server.enable=True.
        with pytest.raises(ValueError, match="requires session_server.enable=True"):
            validate_session_server_cfg(
                OmegaConf.create(
                    {
                        "runner": {
                            "task_type": "reasoning",
                            "enable_per_step_save": True,
                        },
                        "rollout": rollout_block,
                        "session_server": {
                            "enable": False,
                            "disk_offload": {
                                "dir": str(tmp_path),
                                "persist_completed_groups": True,
                            },
                        },
                    }
                )
            )

        # Requires non-empty disk_offload.dir.
        with pytest.raises(ValueError, match="requires a non-empty"):
            validate_session_server_cfg(
                OmegaConf.create(
                    {
                        "runner": {
                            "task_type": "reasoning",
                            "enable_per_step_save": True,
                        },
                        "rollout": rollout_block,
                        "session_server": {
                            "enable": True,
                            "disk_offload": {"persist_completed_groups": True},
                        },
                    }
                )
            )

        # Requires runner.enable_per_step_save=True or runner.save_interval=1.
        with pytest.raises(ValueError, match="enable_per_step_save=True"):
            validate_session_server_cfg(
                OmegaConf.create(
                    {
                        "runner": {
                            "task_type": "reasoning",
                            "enable_per_step_save": False,
                            "save_interval": 10,
                        },
                        "cluster": {"num_nodes": 1},
                        "rollout": rollout_block,
                        "session_server": {
                            "enable": True,
                            "disk_offload": {
                                "dir": str(tmp_path),
                                "persist_completed_groups": True,
                            },
                        },
                    }
                )
            )

        # Valid with enable_per_step_save=True or save_interval=1.
        for runner_block in (
            {
                "task_type": "reasoning",
                "async_mode": True,
                "enable_per_step_save": True,
                "save_interval": 10,
            },
            {
                "task_type": "reasoning",
                "async_mode": True,
                "enable_per_step_save": False,
                "save_interval": 1,
            },
        ):
            ok_cfg = validate_session_server_cfg(
                OmegaConf.create(
                    {
                        "runner": runner_block,
                        "cluster": {"num_nodes": 1},
                        "actor": actor_block,
                        "rollout": rollout_block,
                        "session_server": {
                            "enable": True,
                            "disk_offload": {
                                "dir": str(tmp_path),
                                "shared_storage": False,
                                "persist_completed_groups": True,
                            },
                        },
                    }
                )
            )
            assert ok_cfg.session_server.disk_offload.persist_completed_groups is True

        # Multi-node with shared_storage=False fails fast.
        with pytest.raises(ValueError, match="shared_storage=True"):
            validate_session_server_cfg(
                OmegaConf.create(
                    {
                        "runner": {
                            "task_type": "reasoning",
                            "enable_per_step_save": True,
                        },
                        "cluster": {"num_nodes": 2},
                        "rollout": rollout_block,
                        "session_server": {
                            "enable": True,
                            "disk_offload": {
                                "dir": str(tmp_path),
                                "shared_storage": False,
                                "persist_completed_groups": True,
                            },
                        },
                    }
                )
            )

    def test_skeleton_codec_roundtrip_and_corruption_handling(self, tmp_path):
        from rlinf.workers.rollout.session_server.disk_store import (
            BlobRef,
            PersistedGroupHeader,
            SkeletonCodec,
        )

        # Reject un-detached bulk fields before encoding.
        dirty = self._make_part(1, new_images={"h": b"abc"})
        with pytest.raises(ValueError, match="bulk fields to be detached"):
            SkeletonCodec.encode_part_frame(dirty)

        ref_img = BlobRef(
            key="img:deadbeef",
            offset=0,
            nbytes=512,
            kind="bytes",
            codec="raw",
        )
        ref_r3 = BlobRef(
            key="extra:routed_experts",
            offset=512,
            nbytes=256,
            kind="tensor",
            dtype="i32",
            shape=(8, 8),
            codec="raw",
        )
        part0 = PayloadPart(
            group_id=7,
            traj_index=0,
            turn_index=0,
            input_ids=[1, 2, 3],
            output_ids=[4, 5],
            logprobs=[-0.1, -0.2],
            version_start=2,
            weight_version=2,
            finish_reason={"type": "stop"},
            image_hashes=["deadbeef"],
            prompt_tokens=10,
            offloaded_blobs={"img:deadbeef": ref_img, "extra:routed_experts": ref_r3},
        )
        part1 = PayloadPart(
            group_id=7,
            traj_index=0,
            turn_index=1,
            input_ids=[6],
            output_ids=[7, 8],
            logprobs=[-0.3, -0.4],
            version_start=2,
            weight_version=3,
            finish_reason={"type": "stop"},
            prefix_len=5,
        )
        finalize = self._make_finalize_part(
            7,
            rewards=[1.0],
            verdicts={
                0: {
                    "kept_lens": {0: 2, 1: 2},
                    "continues_prev": [False, True],
                    "is_end": {0: False, 1: True},
                    "not_training": {},
                    "extra_fields_train": {"score": [0.5, 1.0]},
                    "fold_trajectory": False,
                }
            },
        )
        header = PersistedGroupHeader(
            format_version=SkeletonCodec.FORMAT_VERSION,
            group_id=7,
            task_name="osworld",
            group_size=1,
            earliest_version=2,
            completion_version=3,
            rewards=[1.0],
            num_gen_tokens=4,
            num_generate_calls=2,
            blob_filename="g_7_test.rblob",
            blob_nbytes=768,
            num_parts=3,
        )
        skel_path = str(tmp_path / "g_7_test.rskel")
        SkeletonCodec.write_skeleton_file(skel_path, [part0, part1, finalize], header)

        assert SkeletonCodec.read_header(skel_path) == header
        decoded_header, decoded_parts = SkeletonCodec.read_parts(skel_path)
        assert decoded_header == header
        assert len(decoded_parts) == 3
        assert decoded_parts[0].offloaded_blobs == part0.offloaded_blobs
        assert decoded_parts[1].prefix_len == 5
        # Verify int dict keys inside verdicts survive zero-pickle roundtrip.
        assert 0 in decoded_parts[2].verdicts
        assert 0 in decoded_parts[2].verdicts[0]["kept_lens"]
        assert decoded_parts[2].verdicts[0]["kept_lens"][1] == 2
        assert decoded_parts[2].verdicts[0]["is_end"][1] is True

        # Corrupt magic and truncated file raise ValueError without unlinking.
        bad_magic = tmp_path / "bad_magic.rskel"
        raw = bytearray(open(skel_path, "rb").read())
        raw[-24:-16] = b"BADMAGIC"
        bad_magic.write_bytes(raw)
        with pytest.raises(ValueError, match="Invalid .rskel footer magic"):
            SkeletonCodec.read_header(str(bad_magic))
        assert bad_magic.is_file()

        truncated = tmp_path / "truncated.rskel"
        truncated.write_bytes(b"short")
        with pytest.raises(ValueError, match="Truncated .rskel"):
            SkeletonCodec.read_parts(str(truncated))
        assert truncated.is_file()

    def test_disk_offload_coordinator_locks_ownership_and_recovery_filters(
        self, tmp_path
    ):
        from rlinf.workers.rollout.session_server.disk_store import (
            DiskOffloadCoordinator,
            PersistedGroupHeader,
            SkeletonCodec,
        )

        offload_dir = str(tmp_path / "exp_store")

        # 1. Active lock blocks concurrent second writer; close releases it.
        store_a = DiskOffloadCoordinator(offload_dir, run_id="run_a")
        store_a.acquire("exp_1", "task_a", is_resume=False)
        try:
            store_b = DiskOffloadCoordinator(offload_dir, run_id="run_b")
            with pytest.raises(RuntimeError, match="already locked"):
                store_b.acquire("exp_1", "task_a", is_resume=True)

            # Create a set of committed groups covering every filter & priority case.
            server_dir = os.path.join(store_a.committed_dir, "server_0")
            os.makedirs(server_dir, exist_ok=True)
            stale_inflight = os.path.join(
                store_a.inflight_dir, "old_crash_run", "server_0"
            )
            os.makedirs(stale_inflight, exist_ok=True)
            (
                tmp_path
                / "exp_store"
                / "inflight"
                / "old_crash_run"
                / "server_0"
                / "half.rskel.tmp"
            ).write_bytes(b"tmp")

            def _emit_committed(
                gid: int,
                *,
                task_name: str = "task_a",
                group_size: int = 2,
                earliest: int = 4,
                completion: int = 5,
                rewards: list[float] | None = None,
                blob_bytes: bytes | None = None,
                corrupt_skel: bool = False,
                missing_blob: bool = False,
                wrong_blob_size: bool = False,
                sample_idx: int = 0,
                fetch_seq: int = 0,
                consumed_step: int | None = None,
                release_order: int | None = None,
            ) -> None:
                rewards_val = [1.0, 0.0] if rewards is None else rewards
                blob_name = f"g_{gid}.rblob" if blob_bytes is not None else None
                blob_rel = f"server_0/{blob_name}" if blob_name is not None else None
                if blob_bytes is not None and not missing_blob:
                    actual = blob_bytes[:-4] if wrong_blob_size else blob_bytes
                    open(os.path.join(server_dir, blob_name), "wb").write(actual)
                skel_name = f"g_{gid}.rskel"
                skel_path = os.path.join(server_dir, skel_name)
                if corrupt_skel:
                    open(skel_path, "wb").write(b"corrupt")
                else:
                    part = self._make_part(gid, traj_index=0, turn_index=0)
                    fin = self._make_finalize_part(gid, rewards=rewards_val)
                    header = PersistedGroupHeader(
                        format_version=SkeletonCodec.FORMAT_VERSION,
                        group_id=gid,
                        task_name=task_name,
                        group_size=group_size,
                        earliest_version=earliest,
                        completion_version=completion,
                        rewards=rewards_val,
                        num_gen_tokens=4,
                        num_generate_calls=1,
                        blob_filename=blob_name,
                        blob_nbytes=len(blob_bytes) if blob_bytes is not None else 0,
                        num_parts=2,
                    )
                    SkeletonCodec.write_skeleton_file(skel_path, [part, fin], header)
                store_a.record_buffered(
                    gid,
                    sample_idx=sample_idx,
                    fetch_seq=fetch_seq,
                    issue_version=earliest,
                    skeleton_relative_path=f"server_0/{skel_name}",
                    blob_relative_path=blob_rel,
                )
                if consumed_step is not None:
                    # Preserve release_order via mark_released on ordered batches below.
                    pass

            # Valid unreleased buffered group (lower gid=10, consumed_step=None).
            _emit_committed(
                10,
                earliest=4,
                completion=5,
                blob_bytes=b"B" * 64,
                sample_idx=10,
                fetch_seq=10,
            )
            # Valid interrupted step K+1=6 batch (higher gids=12, 11 released in order [12, 11]).
            _emit_committed(11, earliest=5, completion=5, sample_idx=11, fetch_seq=11)
            _emit_committed(
                12,
                earliest=5,
                completion=5,
                blob_bytes=b"C" * 32,
                sample_idx=12,
                fetch_seq=12,
            )
            store_a.mark_released([12, 11], consumed_step=6)
            # Already committed step <= K=5 -> must be GC'd on scan.
            _emit_committed(13, earliest=3, completion=4, sample_idx=13, fetch_seq=13)
            store_a.mark_released([13], consumed_step=5)
            # Future version (completion_version=6 > K=5) -> must be rejected & deleted!
            _emit_committed(14, earliest=5, completion=6, sample_idx=14, fetch_seq=14)
            # Too stale (K - earliest = 5 - 1 = 4 > max_staleness=2) -> deleted.
            _emit_committed(15, earliest=1, completion=2, sample_idx=15, fetch_seq=15)
            # Equal reward when reject_equal_reward=True -> deleted.
            _emit_committed(
                16,
                earliest=4,
                completion=5,
                rewards=[1.0, 1.0],
                sample_idx=16,
                fetch_seq=16,
            )
            # Wrong group_size -> deleted.
            _emit_committed(
                17, earliest=4, completion=5, group_size=4, sample_idx=17, fetch_seq=17
            )
            # Wrong task_name -> deleted.
            _emit_committed(
                18,
                earliest=4,
                completion=5,
                task_name="other_task",
                sample_idx=18,
                fetch_seq=18,
            )
            # Corrupt skeleton, missing blob, size-mismatched blob -> all deleted.
            _emit_committed(19, corrupt_skel=True, sample_idx=19, fetch_seq=19)
            _emit_committed(
                20, blob_bytes=b"M" * 32, missing_blob=True, sample_idx=20, fetch_seq=20
            )
            _emit_committed(
                21,
                blob_bytes=b"S" * 32,
                wrong_blob_size=True,
                sample_idx=21,
                fetch_seq=21,
            )
            # Orphan file not in buffer_state.json -> swept.
            orphan = os.path.join(server_dir, "g_999_orphan.rskel")
            open(orphan, "wb").write(b"orphan")
        finally:
            store_a.close()

        # 2. Different experiment_name or fresh run on non-empty committed dir fails fast.
        wrong_exp = DiskOffloadCoordinator(offload_dir, run_id="run_wrong_exp")
        with pytest.raises(ValueError, match="belongs to experiment 'exp_1'"):
            wrong_exp.acquire("exp_2", "task_a", is_resume=True)

        fresh_run = DiskOffloadCoordinator(offload_dir, run_id="run_fresh")
        with pytest.raises(ValueError, match="Fresh run cannot start with non-empty"):
            fresh_run.acquire("exp_1", "task_a", is_resume=False)

        # 3. Valid resume cleans stale inflight/, filters strictly, and prioritizes step K+1.
        resumed = DiskOffloadCoordinator(offload_dir, run_id="run_resume")
        resumed.acquire("exp_1", "task_a", is_resume=True)
        try:
            assert not os.path.exists(
                os.path.join(resumed.inflight_dir, "old_crash_run")
            )
            entries = resumed.scan_recoverable_groups(
                resume_step=5,
                expected_task_name="task_a",
                expected_group_size=2,
                max_actor_accept_staleness=2,
                reject_equal_reward=True,
            )
            # Step K+1 interrupted batch [12, 11] comes first in release order, then buffered [10].
            assert [e.group_id for e in entries] == [12, 11, 10]
            assert entries[0].blob_nbytes == 32
            assert entries[1].blob_path is None
            assert entries[2].blob_nbytes == 64
            # Rejected, corrupt, committed, and orphan files are all removed.
            remaining = sorted(
                os.listdir(os.path.join(resumed.committed_dir, "server_0"))
            )
            assert remaining == [
                "g_10.rblob",
                "g_10.rskel",
                "g_11.rskel",
                "g_12.rblob",
                "g_12.rskel",
            ]
        finally:
            resumed.close()

    def test_hot_ram_and_offload_async_persist_and_split_field_restore_shared(
        self, tmp_path, monkeypatch
    ):
        from rlinf.data.schema.reasoning_results import GroupDelivery, PayloadRef
        from rlinf.workers.rollout.session_server.assembly import receive_rollout_result
        from rlinf.workers.rollout.session_server.disk_store import (
            DiskOffloadCoordinator,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
        )
        from rlinf.workers.rollout.session_server.payload import (
            payload_key_for,
            payload_locator_for,
        )
        from rlinf.workers.rollout.session_server.server_worker import (
            SessionServerWorker,
        )

        offload_dir = str(tmp_path / "shared_persist")
        img_hot = b"HOT_IMAGE_BYTES_" * 64
        r3_hot = torch.arange(64, dtype=torch.int32).reshape(8, 8)
        img_cold = b"COLD_IMAGE_BYTES" * 128
        r3_cold = torch.linspace(0, 1, 64, dtype=torch.bfloat16).reshape(8, 8)

        async def _run():
            # Phase 1: Live run produces a hot-RAM group (gid=10) AND a high-watermark group (gid=11).
            ch1 = self._make_async_payload_channel(f"persist-p1-{uuid.uuid4().hex[:8]}")
            store1 = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=offload_dir,
                    shared_storage=True,
                    max_memory_bytes=10 * 1024**2,
                    min_offload_bytes=128,
                    max_disk_bytes=10 * 1024**2,
                    io_threads=2,
                    persist_completed_groups=True,
                ),
                server_index=0,
                run_id="run1",
            )
            writer1 = PayloadWriter(
                [ch1],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=lambda k: asyncio.sleep(0),
                on_peer_failure=lambda exc: None,
                disk_store=store1,
            )
            ready_store = DiskOffloadCoordinator(offload_dir, run_id="run1")
            ready_store.acquire("exp_shared", "math", is_resume=False)

            verdict_single = {
                0: {
                    "kept_lens": {0: 2},
                    "continues_prev": [False],
                    "is_end": {0: True},
                    "not_training": {},
                    "extra_fields_train": {},
                    "fold_trajectory": False,
                }
            }
            try:
                # Group 10: below watermark -> stays hot in RAM, async backup writes .rskel + .rblob.
                part10 = PayloadPart(
                    group_id=10,
                    traj_index=0,
                    turn_index=0,
                    input_ids=[10, 11],
                    output_ids=[12, 13],
                    logprobs=[-0.1, -0.2],
                    version_start=1,
                    weight_version=1,
                    finish_reason={"type": "stop"},
                    new_images={"h_hot": img_hot},
                    extra_blobs={"routed_experts": r3_hot},
                    topk_ids=[[12, 99], [13, 98]],
                    topk_logprobs=[[-0.1, -2.0], [-0.2, -3.0]],
                )
                n10, t10 = await writer1.emit_part(0, part10, in_flight_inline_bytes=0)
                if t10 is not None:
                    await t10
                fin10 = self._make_finalize_part(
                    10, rewards=[1.0], verdicts=verdict_single
                )
                sealed10 = await writer1.seal_group(
                    10,
                    finalize_part=fin10,
                    task_name="math",
                    group_size=1,
                    num_gen_tokens=2,
                    num_generate_calls=1,
                )
                # Hot RAM group must NOT expose blob_locator on the hot path!
                assert sealed10 is not None
                assert sealed10.blob_locator is None
                assert sealed10.blob_shared is False
                files10 = sealed10.persisted_files
                assert files10 is not None and files10.blob_relative_path is not None
                assert await writer1.put(
                    0, 10, fin10, await_completion=True, weight=n10
                )
                ready_store.record_buffered(
                    10,
                    sample_idx=100,
                    fetch_seq=0,
                    issue_version=1,
                    skeleton_relative_path=files10.skeleton_relative_path,
                    blob_relative_path=files10.blob_relative_path,
                )

                # Verify hot RAM delivery needs ZERO disk reads.
                gp10_hot = ch1.get(key=payload_key_for(10))
                assert gp10_hot.offloaded_blobs is None
                assert gp10_hot.image_blobs == {"h_hot": img_hot}
                assert torch.equal(gp10_hot.extra_blobs["routed_experts"], r3_hot)

                # Group 11: force high-watermark offload -> reuses .rblob with ZERO duplicate blob writes!
                blobs_before_11 = store1.stats()["offloaded_blobs_count"]
                part11 = PayloadPart(
                    group_id=11,
                    traj_index=0,
                    turn_index=0,
                    input_ids=[20, 21],
                    output_ids=[22, 23],
                    logprobs=[-0.3, -0.4],
                    version_start=1,
                    weight_version=1,
                    finish_reason={"type": "stop"},
                    new_images={"h_cold": img_cold},
                    extra_blobs={"routed_experts": r3_cold},
                    topk_ids=[[22, 88], [23, 87]],
                    topk_logprobs=[[-0.3, -1.5], [-0.4, -1.6]],
                )
                n11, t11 = await writer1.emit_part(
                    0, part11, in_flight_inline_bytes=20 * 1024**2
                )
                if t11 is not None:
                    await t11
                fin11 = self._make_finalize_part(
                    11, rewards=[0.5], verdicts=verdict_single
                )
                sealed11 = await writer1.seal_group(
                    11,
                    finalize_part=fin11,
                    task_name="math",
                    group_size=1,
                    num_gen_tokens=2,
                    num_generate_calls=1,
                )
                assert sealed11 is not None and sealed11.blob_shared is True
                assert sealed11.blob_locator is not None
                files11 = sealed11.persisted_files
                assert files11 is not None and files11.blob_relative_path is not None
                fin11.blob_locator = sealed11.blob_locator
                fin11.blob_shared = sealed11.blob_shared
                assert await writer1.put(
                    0, 11, fin11, await_completion=True, weight=n11
                )
                # Exactly 4 blobs (img + extra + topk_ids + topk_logprobs), zero duplicate writes!
                assert store1.stats()["offloaded_blobs_count"] - blobs_before_11 == 4
                ready_store.record_buffered(
                    11,
                    sample_idx=101,
                    fetch_seq=1,
                    issue_version=1,
                    skeleton_relative_path=files11.skeleton_relative_path,
                    blob_relative_path=files11.blob_relative_path,
                )
                ready_store.mark_released([11], consumed_step=2)
            finally:
                await writer1.aclose()
                await store1.aclose()
                ready_store.close()

            # Closing store1 cleaned inflight/run1 but preserved committed/!
            assert not os.path.exists(os.path.join(offload_dir, "inflight", "run1"))
            assert os.path.isdir(os.path.join(offload_dir, "committed", "server_0"))

            # Phase 2: Crash & resume on a brand-new SessionServer rank (server_index=1!).
            ready_store2 = DiskOffloadCoordinator(offload_dir, run_id="run2")
            ready_store2.acquire("exp_shared", "math", is_resume=True)
            entries = ready_store2.scan_recoverable_groups(
                resume_step=1,
                expected_task_name="math",
                expected_group_size=1,
                max_actor_accept_staleness=2,
                reject_equal_reward=False,
            )
            assert [e.group_id for e in entries] == [11, 10]

            ch2 = self._make_async_payload_channel(f"persist-p2-{uuid.uuid4().hex[:8]}")
            store2 = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=offload_dir,
                    shared_storage=True,
                    max_memory_bytes=10 * 1024**2,
                    min_offload_bytes=128,
                    max_disk_bytes=10 * 1024**2,
                    io_threads=2,
                    persist_completed_groups=True,
                ),
                server_index=1,
                run_id="run2",
            )
            writer2 = PayloadWriter(
                [ch2],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=lambda k: asyncio.sleep(0),
                on_peer_failure=lambda exc: None,
                disk_store=store2,
            )
            server = SessionServerWorker.__new__(SessionServerWorker)
            server._payload_writer = writer2
            server._disk_store = store2
            server._agentic_entry = SimpleNamespace(take_payload_shard=lambda: 0)

            try:
                # Guard os.open to PROVE .rblob files are NEVER opened during restore!
                real_os_open = os.open

                def _forbid_rblob_open(path, *args, **kwargs):
                    if str(path).endswith(".rblob"):
                        raise AssertionError(
                            f"Restore must not read .rblob file {path!r} into RAM!"
                        )
                    return real_os_open(path, *args, **kwargs)

                monkeypatch.setattr(os, "open", _forbid_rblob_open)
                try:
                    restored_refs = await server.restore_persisted_groups(entries)
                finally:
                    monkeypatch.setattr(os, "open", real_os_open)

                assert set(restored_refs) == {10, 11}
                # Disk quota reflects restored .rblob bytes on server 1!
                expected_disk = sum(e.blob_nbytes for e in entries)
                assert store2.stats()["offloaded_disk_bytes"] == expected_disk

                # Verify split-field restore in PayloadChannel: heavy blobs are NOT in RAM.
                cfg_actor = OmegaConf.create(
                    {
                        "rollout": {"return_logprobs": True},
                        "algorithm": {"recompute_logprobs": False},
                        "data": {"pixel_dtype": None, "image_processor_device": None},
                        "session_server": {
                            "topk_log_probs": 2,
                            "merge_continuous_turns": False,
                            "disk_offload": {"persist_completed_groups": True},
                        },
                    }
                )
                for gid, expected_img, expected_r3, expected_topk in (
                    (10, img_hot, r3_hot, [[[12, 99], [13, 98]]]),
                    (11, img_cold, r3_cold, [[[22, 88], [23, 87]]]),
                ):
                    gp_peek = ch2._queues[payload_key_for(gid)][0][0]
                    assert gp_peek.image_blobs is None
                    assert gp_peek.extra_blobs is None
                    assert gp_peek.offloaded_blobs is not None
                    assert gp_peek.offloaded_blobs.shared is True
                    saved_manifest = gp_peek.offloaded_blobs

                    # Actor receive_rollout_result with persist_completed_groups=True
                    # reads with consume=False so .rblob survives repeated crashes!
                    delivery = GroupDelivery(
                        group_id=gid,
                        task_name="math",
                        payload_ref=PayloadRef(
                            locator=payload_locator_for(ch2),
                            key=payload_key_for(gid),
                            blob_locator=restored_refs[gid].blob_locator,
                        ),
                    )
                    delivery_ch = SimpleNamespace(get=lambda d=delivery: d)
                    result = receive_rollout_result(
                        delivery_ch, [ch2], cfg_actor, processor=object()
                    )
                    assert result.group_id == gid
                    assert result.rollout_topk_ids == expected_topk
                    # Re-reading the same .rblob directly proves consume=False kept it intact.
                    entry_obj = next(e for e in entries if e.group_id == gid)
                    assert entry_obj.blob_path is not None
                    assert os.path.isfile(entry_obj.blob_path)
                    from rlinf.workers.rollout.session_server.disk_store import (
                        PayloadBlobClientPool,
                    )

                    pool = PayloadBlobClientPool()
                    try:
                        raw_blobs = pool.read_manifest(saved_manifest, consume=False)
                    finally:
                        pool.close()
                    img_key = next(k for k in raw_blobs if k.startswith("img:"))
                    assert raw_blobs[img_key] == expected_img
                    assert torch.equal(raw_blobs["extra:routed_experts"], expected_r3)
            finally:
                await writer2.aclose()
                await store2.aclose()
                ready_store2.close()

        asyncio.run(_run())

    def test_single_node_nvme_restore_port_change_and_http_cleanup(self, tmp_path):
        from rlinf.scheduler import HTTPServer
        from rlinf.workers.rollout.session_server.disk_store import (
            AsyncPayloadBlobCleaner,
            DiskOffloadCoordinator,
            PayloadBlobClientPool,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
            load_offloaded_blobs,
        )
        from rlinf.workers.rollout.session_server.http_server import (
            register_blob_routes,
        )
        from rlinf.workers.rollout.session_server.payload import payload_key_for
        from rlinf.workers.rollout.session_server.server_worker import (
            SessionServerWorker,
        )

        offload_dir = str(tmp_path / "nvme_persist")
        img_bytes = b"NVME_IMG" * 128
        r3_tensor = torch.arange(32, dtype=torch.int32).reshape(4, 8)

        async def _run():
            # Server A on port A writes and commits a group on local NVMe (shared_storage=False).
            url_a = [""]
            store_a = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=offload_dir,
                    shared_storage=False,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                    max_disk_bytes=10 * 1024**2,
                    io_threads=2,
                    persist_completed_groups=True,
                ),
                server_index=0,
                run_id="nvme_run_a",
                get_base_url=lambda: url_a[0],
            )
            http_a = HTTPServer(host="127.0.0.1", port=0)
            register_blob_routes(http_a, store_a)
            await http_a.start()
            port_a = http_a.port
            url_a[0] = f"http://127.0.0.1:{port_a}"

            ch_a = self._make_async_payload_channel(f"nvme-a-{uuid.uuid4().hex[:8]}")
            writer_a = PayloadWriter(
                [ch_a],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=lambda k: asyncio.sleep(0),
                on_peer_failure=lambda exc: None,
                disk_store=store_a,
            )
            ready_a = DiskOffloadCoordinator(offload_dir, run_id="nvme_run_a")
            ready_a.acquire("exp_nvme", "osworld", is_resume=False)
            try:
                part = self._make_part(
                    42,
                    new_images={"nvme_h": img_bytes},
                    extra_blobs={"r3": r3_tensor},
                )
                n, task = await writer_a.emit_part(0, part, in_flight_inline_bytes=0)
                if task is not None:
                    await task
                fin = self._make_finalize_part(42, rewards=[1.0])
                sealed = await writer_a.seal_group(
                    42,
                    finalize_part=fin,
                    task_name="osworld",
                    group_size=1,
                    num_gen_tokens=2,
                    num_generate_calls=1,
                )
                assert sealed is not None and sealed.blob_shared is False
                assert sealed.blob_locator is not None
                assert f":{port_a}/payload-blobs/" in sealed.blob_locator
                files = sealed.persisted_files
                assert files is not None and files.blob_relative_path is not None
                fin.blob_locator = sealed.blob_locator
                fin.blob_shared = False
                assert await writer_a.put(0, 42, fin, await_completion=True, weight=n)
                ready_a.record_buffered(
                    42,
                    sample_idx=7,
                    fetch_seq=0,
                    issue_version=1,
                    skeleton_relative_path=files.skeleton_relative_path,
                    blob_relative_path=files.blob_relative_path,
                )
            finally:
                await writer_a.aclose()
                await http_a.close()
                await store_a.aclose()
                ready_a.close()

            # Server B restarts on a new port B and re-registers the committed .rblob!
            url_b = [""]
            store_b = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=offload_dir,
                    shared_storage=False,
                    max_memory_bytes=0,
                    min_offload_bytes=0,
                    max_disk_bytes=10 * 1024**2,
                    io_threads=2,
                    persist_completed_groups=True,
                ),
                server_index=0,
                run_id="nvme_run_b",
                get_base_url=lambda: url_b[0],
            )
            http_b = HTTPServer(host="127.0.0.1", port=0)
            register_blob_routes(http_b, store_b)
            await http_b.start()
            port_b = http_b.port
            url_b[0] = f"http://127.0.0.1:{port_b}"

            ch_b = self._make_async_payload_channel(f"nvme-b-{uuid.uuid4().hex[:8]}")
            writer_b = PayloadWriter(
                [ch_b],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=lambda k: asyncio.sleep(0),
                on_peer_failure=lambda exc: None,
                disk_store=store_b,
            )
            ready_b = DiskOffloadCoordinator(offload_dir, run_id="nvme_run_b")
            ready_b.acquire("exp_nvme", "osworld", is_resume=True)
            pool = PayloadBlobClientPool()
            cleaner = AsyncPayloadBlobCleaner()
            try:
                entries = ready_b.scan_recoverable_groups(
                    resume_step=1,
                    expected_task_name="osworld",
                    expected_group_size=1,
                    max_actor_accept_staleness=None,
                    reject_equal_reward=False,
                )
                assert [e.group_id for e in entries] == [42]

                server_b = SessionServerWorker.__new__(SessionServerWorker)
                server_b._payload_writer = writer_b
                server_b._disk_store = store_b
                server_b._agentic_entry = SimpleNamespace(take_payload_shard=lambda: 0)

                refs = await server_b.restore_persisted_groups(entries)
                new_locator = refs[42].blob_locator
                assert new_locator is not None
                assert f":{port_b}/payload-blobs/" in new_locator
                assert store_b.stats()["offloaded_disk_bytes"] == entries[0].blob_nbytes

                # Actor reads with consume=False twice (idempotent across repeated crash!).
                gp_b = ch_b.get(key=payload_key_for(42))
                assert gp_b.offloaded_blobs is not None
                assert gp_b.offloaded_blobs.shared is False
                manifest = gp_b.offloaded_blobs
                first_load = await asyncio.to_thread(
                    pool.read_manifest, manifest, consume=False
                )
                assert first_load["img:nvme_h"] == img_bytes
                assert torch.equal(first_load["extra:r3"], r3_tensor)
                second_load = await asyncio.to_thread(
                    load_offloaded_blobs, gp_b, client_pool=pool, consume=False
                )
                assert second_load.image_blobs == {"nvme_h": img_bytes}
                assert torch.equal(second_load.extra_blobs["r3"], r3_tensor)
                assert os.path.isfile(entries[0].blob_path)

                # Commit-gated cleanup deletes via HTTP DELETE + unlinks .rskel and frees quota.
                await cleaner.release_locator(new_locator)
                ready_b.unlink_group_files(
                    entries[0].skeleton_relative_path,
                    entries[0].blob_relative_path,
                    skip_blob=True,
                )
                assert not os.path.exists(entries[0].blob_path)
                assert not os.path.exists(entries[0].skeleton_path)
                assert store_b.stats()["offloaded_disk_bytes"] == 0
            finally:
                await cleaner.aclose()
                await asyncio.to_thread(pool.close)
                await writer_b.aclose()
                await http_b.close()
                await store_b.aclose()
                ready_b.close()

        asyncio.run(_run())

    def test_agentic_entry_emits_persisted_payload_ref_and_runner_handshake(
        self, tmp_path
    ):
        """AgenticEntry publishes .rskel with PayloadRef relative paths and AsyncAgentRunner wires restore + cleanup."""
        from rlinf.data.schema.reasoning_results import GroupMetadata, PayloadRef
        from rlinf.utils.runner_utils import CheckpointManager
        from rlinf.workers.rollout.session_server.disk_store import (
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
            RestorableGroupEntry,
            SkeletonCodec,
        )

        offload_dir = str(tmp_path / "entry_persist")

        async def _run():
            ch = self._make_async_payload_channel(f"entry-p-{uuid.uuid4().hex[:8]}")
            out_ch = self._make_async_simple_channel(
                f"entry-out-{uuid.uuid4().hex[:8]}"
            )
            store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=offload_dir,
                    shared_storage=True,
                    max_memory_bytes=10 * 1024**2,
                    min_offload_bytes=128,
                    io_threads=2,
                    persist_completed_groups=True,
                ),
                server_index=0,
                run_id="entry_run",
            )
            entry = AgenticEntry(
                self._make_agentic_entry_cfg(),
                rank=0,
                select_backend_client=lambda _idx=None: self._StubBackend(),
                get_min_loaded_version=lambda: 1,
                record_forward=lambda _elapsed, _count=1: None,
                fail_serving=lambda _ctx, exc: (_ for _ in ()).throw(exc),
                metrics={
                    "session_server/prefix_continuous": 0,
                    "session_server/prefix_rewritten": 0,
                    "session_server/prefix_underreported": 0,
                    "session_server/payload_write_failed": 0,
                },
                generate_timeout_s=10.0,
                payload_put_timeout_s=10.0,
                sampling_params={"max_new_tokens": 4},
            )
            writer = PayloadWriter(
                [ch],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=entry.note_write_failure,
                on_peer_failure=lambda exc: (_ for _ in ()).throw(exc),
                disk_store=store,
            )
            entry.bind_runtime(agent_output_channel=out_ch, payload_writer=writer)
            try:
                sid = (
                    await entry.create_session(
                        {
                            "group_id": 88,
                            "traj_index": 0,
                            "group_size": 1,
                            "task_name": "math",
                        }
                    )
                ).content["session_id"]
                assert (
                    await entry.generate(
                        sid,
                        {
                            "input_ids": [1, 2],
                            "sampling_params": {"max_new_tokens": 4},
                        },
                    )
                ).status_code == 200
                assert (
                    await entry.close_session(sid, {"kept_lens": {"0": 2}})
                ).status_code == 200
                assert (await entry.reward(sid, {"reward": 1.0})).status_code == 200

                meta = out_ch.get()
                assert isinstance(meta, GroupMetadata)
                assert meta.group_id == 88
                assert meta.payload_ref is not None
                assert meta.payload_ref.blob_locator is None
                assert meta.payload_ref.skeleton_relative_path is not None
                assert meta.payload_ref.blob_relative_path is None
                skel_abs = os.path.join(
                    offload_dir, "committed", meta.payload_ref.skeleton_relative_path
                )
                assert os.path.isfile(skel_abs)
                header, parts = SkeletonCodec.read_parts(skel_abs)
                assert header.group_id == 88
                assert header.task_name == "math"
                assert header.rewards == [1.0]
                assert len(parts) == 2 and parts[-1].last is True
            finally:
                await writer.aclose()
                await store.aclose()

        asyncio.run(_run())

        # Verify AsyncAgentRunner._restore_persisted_groups and commit-gated cleanup wiring.
        pytest.importorskip("pandas", exc_type=ImportError)
        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
        runner._persist_completed_groups = True
        runner._auto_resume_requested = False
        runner._resumed_from_checkpoint = True
        runner._run_id = "runner_test"
        runner._pending_cleanup_handles = []
        runner.global_steps = 3
        runner.cfg = OmegaConf.create({"runner": {"experiment_name": "exp_r"}})
        runner._session_payload_channels = [["ch0"], ["ch1"]]

        dummy_entry = RestorableGroupEntry(
            group_id=5,
            task_name="math",
            group_size=1,
            sample_idx=0,
            fetch_seq=0,
            issue_version=2,
            earliest_version=2,
            completion_version=3,
            rewards=[1.0],
            num_gen_tokens=2,
            num_generate_calls=1,
            skeleton_path=str(tmp_path / "g_5.rskel"),
            blob_path=None,
            blob_nbytes=0,
            skeleton_relative_path="server_0/g_5.rskel",
            blob_relative_path=None,
            priority_rank=(0, 0, 5),
        )
        restored_ref = PayloadRef(
            locator="channel://SessionPayload-1",
            key=5,
            skeleton_relative_path="server_0/g_5.rskel",
        )
        cleanup_calls: list[int] = []
        applied_refs: list[dict[int, PayloadRef]] = []

        runner.rollout_buffer = SimpleNamespace(
            initialize_persisted_store=lambda **kw: SimpleNamespace(
                wait=lambda: [[[], [dummy_entry]]]
            ),
            apply_restored_groups=lambda refs: (
                applied_refs.append(refs) or SimpleNamespace(wait=lambda: [len(refs)])
            ),
            on_checkpoint_committed=lambda step: (
                cleanup_calls.append(step)
                or SimpleNamespace(done=lambda: True, wait=lambda: [1])
            ),
        )
        rank_calls: list[tuple[int, list[RestorableGroupEntry]]] = []
        runner._session_server = SimpleNamespace(
            execute_on=lambda rank: SimpleNamespace(
                restore_persisted_groups=lambda entries: (
                    rank_calls.append((rank, entries))
                    or SimpleNamespace(wait=lambda: [{5: restored_ref}])
                )
            )
        )
        assert runner._restore_persisted_groups() == 1
        assert rank_calls == [(1, [dummy_entry])]
        assert applied_refs == [{5: restored_ref}]

        # Verify CheckpointManager sync commit invokes _on_checkpoint_committed.
        ckpt_mgr = CheckpointManager(on_commit=runner._on_checkpoint_committed)
        ckpt_dir = str(tmp_path / "ckpts" / "global_step_4")
        fake_actor = SimpleNamespace(
            save_checkpoint=lambda *a, **kw: SimpleNamespace(wait=lambda: [False])
        )
        with ckpt_mgr.begin_save(ckpt_dir, 4, is_temporary=True) as txn:
            txn.save_worker(fake_actor, "actor")
        runner._drain_cleanup_handles()
        assert cleanup_calls == [4]

    def test_persist_shadow_failure_voids_group_without_self_deadlock(self, tmp_path):
        """A background persist write failure voids the group and emits DiscardedGroup cleanly."""
        from rlinf.data.schema.reasoning_results import DiscardedGroup
        from rlinf.workers.rollout.session_server.disk_store import (
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
        )

        offload_dir = str(tmp_path / "shadow_fail")

        async def _run():
            ch = self._make_async_payload_channel(f"sfail-p-{uuid.uuid4().hex[:8]}")
            out_ch = self._make_async_simple_channel(
                f"sfail-out-{uuid.uuid4().hex[:8]}"
            )
            store = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=offload_dir,
                    shared_storage=True,
                    max_memory_bytes=10 * 1024**2,
                    min_offload_bytes=128,
                    io_threads=2,
                    persist_completed_groups=True,
                ),
                server_index=0,
                run_id="sfail_run",
            )
            entry = AgenticEntry(
                self._make_agentic_entry_cfg(),
                rank=0,
                select_backend_client=lambda _idx=None: self._StubBackend(),
                get_min_loaded_version=lambda: 1,
                record_forward=lambda _elapsed, _count=1: None,
                fail_serving=lambda _ctx, exc: (_ for _ in ()).throw(exc),
                metrics={
                    "session_server/prefix_continuous": 0,
                    "session_server/prefix_rewritten": 0,
                    "session_server/prefix_underreported": 0,
                    "session_server/payload_write_failed": 0,
                },
                generate_timeout_s=10.0,
                payload_put_timeout_s=10.0,
                sampling_params={"max_new_tokens": 4},
            )
            writer = PayloadWriter(
                [ch],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=entry.note_write_failure,
                on_peer_failure=lambda exc: (_ for _ in ()).throw(exc),
                disk_store=store,
            )
            entry.bind_runtime(agent_output_channel=out_ch, payload_writer=writer)

            def _failing_append(*args, **kwargs):
                del args, kwargs
                raise OSError("simulated disk full")

            store.append_persisted_part_sync = _failing_append
            try:
                sid = (
                    await entry.create_session(
                        {
                            "group_id": 77,
                            "traj_index": 0,
                            "group_size": 1,
                            "task_name": "math",
                        }
                    )
                ).content["session_id"]
                assert (
                    await entry.generate(
                        sid,
                        {
                            "input_ids": [1, 2],
                            "sampling_params": {"max_new_tokens": 4},
                        },
                    )
                ).status_code == 200
                # Drain background persist task; must void group cleanly without RecursionError.
                await writer._drain_group_persist_tasks(77)
                discard = out_ch.get()
                assert isinstance(discard, DiscardedGroup)
                assert discard.group_id == 77
                assert entry._metrics["session_server/payload_write_failed"] == 1
            finally:
                await writer.aclose()
                await store.aclose()

        asyncio.run(_run())

    def test_empty_output_topk_zero_tensor_and_corrupt_body_recovery(self, tmp_path):
        """0-output topk turns and 0-element tensors survive restore; corrupt part bodies are pruned."""
        from rlinf.workers.rollout.session_server.assembly import assemble_group_payload
        from rlinf.workers.rollout.session_server.disk_store import (
            DiskOffloadCoordinator,
            PayloadDiskOffloadConfig,
            PayloadDiskStore,
            load_offloaded_blobs,
        )
        from rlinf.workers.rollout.session_server.payload import payload_key_for
        from rlinf.workers.rollout.session_server.server_worker import (
            SessionServerWorker,
        )

        offload_dir = str(tmp_path / "edge_restore")

        async def _run():
            ch1 = self._make_async_payload_channel(f"edge1-{uuid.uuid4().hex[:8]}")
            store1 = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=offload_dir,
                    shared_storage=True,
                    max_memory_bytes=10 * 1024**2,
                    min_offload_bytes=64,
                    io_threads=2,
                    persist_completed_groups=True,
                ),
                server_index=0,
                run_id="edge_run1",
            )
            writer1 = PayloadWriter(
                [ch1],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=lambda k: asyncio.sleep(0),
                on_peer_failure=lambda exc: None,
                disk_store=store1,
            )
            ready1 = DiskOffloadCoordinator(offload_dir, run_id="edge_run1")
            ready1.acquire("exp_edge", "math", is_resume=False)
            verdicts = {
                0: {
                    "kept_lens": {0: 0},
                    "continues_prev": [False],
                    "is_end": {0: True},
                    "not_training": {},
                    "extra_fields_train": {},
                    "fold_trajectory": False,
                }
            }
            try:
                empty_tensor = torch.empty((0, 4), dtype=torch.int32)
                part_empty = PayloadPart(
                    group_id=50,
                    traj_index=0,
                    turn_index=0,
                    input_ids=[1, 2, 3],
                    output_ids=[],
                    logprobs=[],
                    version_start=1,
                    weight_version=1,
                    finish_reason={"type": "stop"},
                    topk_ids=[],
                    topk_logprobs=[],
                    extra_blobs={"empty_r3": empty_tensor},
                )
                n50, t50 = await writer1.emit_part(0, part_empty)
                if t50 is not None:
                    await t50
                with pytest.raises(ValueError, match="requires finalize_part"):
                    await writer1.seal_group(50)
                fin50 = self._make_finalize_part(50, rewards=[1.0], verdicts=verdicts)
                sealed50 = await writer1.seal_group(
                    50,
                    finalize_part=fin50,
                    task_name="math",
                    group_size=1,
                    num_gen_tokens=0,
                    num_generate_calls=1,
                )
                assert sealed50 is not None and sealed50.blob_locator is None
                files50 = sealed50.persisted_files
                assert files50 is not None and files50.blob_relative_path is not None
                assert await writer1.put(
                    0, 50, fin50, await_completion=True, weight=n50
                )
                ready1.record_buffered(
                    50,
                    sample_idx=0,
                    fetch_seq=0,
                    issue_version=1,
                    skeleton_relative_path=files50.skeleton_relative_path,
                    blob_relative_path=files50.blob_relative_path,
                )

                # Group 51: valid header/footer, then corrupt its first part frame body.
                part51 = self._make_part(51)
                n51, t51 = await writer1.emit_part(0, part51)
                if t51 is not None:
                    await t51
                fin51 = self._make_finalize_part(51, rewards=[0.0], verdicts=verdicts)
                sealed51 = await writer1.seal_group(
                    51,
                    finalize_part=fin51,
                    task_name="math",
                    group_size=1,
                    num_gen_tokens=1,
                    num_generate_calls=1,
                )
                assert sealed51 is not None and sealed51.persisted_files is not None
                files51 = sealed51.persisted_files
                await writer1.put(0, 51, fin51, await_completion=True, weight=n51)
                skel51_path = os.path.join(
                    ready1.committed_dir, files51.skeleton_relative_path
                )
                raw51 = bytearray(open(skel51_path, "rb").read())
                raw51[8:16] = (
                    b"\xff" * 8
                )  # Corrupt part frame magic while header/footer stay valid.
                open(skel51_path, "wb").write(raw51)
                ready1.record_buffered(
                    51,
                    sample_idx=1,
                    fetch_seq=1,
                    issue_version=1,
                    skeleton_relative_path=files51.skeleton_relative_path,
                    blob_relative_path=files51.blob_relative_path,
                )

                # Group 52: active unsealed inflight files are cleaned up on close()
                # without touching committed/ groups.
                part52 = self._make_part(52, new_images={"orphan": b"O" * 256})
                _, t52 = await writer1.emit_part(0, part52)
                if t52 is not None:
                    await t52
                await writer1._drain_group_persist_tasks(52)
            finally:
                await writer1.aclose()
                await store1.aclose()
                ready1.close()

            # Verify Group 52's inflight files were cleaned up on close() and never leaked to committed/.
            assert not os.path.exists(
                os.path.join(offload_dir, "inflight", "edge_run1")
            )
            committed_names = os.listdir(
                os.path.join(offload_dir, "committed", "server_0")
            )
            assert not any(name.startswith("g_52_") for name in committed_names)

            # Resume: Group 50 restores cleanly; Group 51 is skipped cleanly (no crash-loop).
            ready2 = DiskOffloadCoordinator(offload_dir, run_id="edge_run2")
            ready2.acquire("exp_edge", "math", is_resume=True)
            entries = ready2.scan_recoverable_groups(
                resume_step=1,
                expected_task_name="math",
                expected_group_size=1,
                max_actor_accept_staleness=None,
                reject_equal_reward=False,
            )
            assert [e.group_id for e in entries] == [50, 51]

            ch2 = self._make_async_payload_channel(f"edge2-{uuid.uuid4().hex[:8]}")
            store2 = PayloadDiskStore(
                PayloadDiskOffloadConfig(
                    offload_dir=offload_dir,
                    shared_storage=True,
                    io_threads=2,
                    persist_completed_groups=True,
                ),
                server_index=0,
                run_id="edge_run2",
            )
            writer2 = PayloadWriter(
                [ch2],
                max_pending_bytes=64 * 1024**2,
                put_timeout_s=10.0,
                on_write_failure=lambda k: asyncio.sleep(0),
                on_peer_failure=lambda exc: None,
                disk_store=store2,
            )
            warnings_logged: list[str] = []
            server = SessionServerWorker.__new__(SessionServerWorker)
            server._payload_writer = writer2
            server._disk_store = store2
            server._agentic_entry = SimpleNamespace(take_payload_shard=lambda: 0)
            server.log_warning = warnings_logged.append
            try:
                refs = await server.restore_persisted_groups(entries)
                assert list(refs.keys()) == [50]
                assert any(
                    "Skipping corrupt persisted group 51" in msg
                    for msg in warnings_logged
                )

                gp50 = ch2.get(key=payload_key_for(50))
                loaded50 = load_offloaded_blobs(gp50, consume=False)
                assert loaded50.extra_blobs is not None
                assert loaded50.extra_blobs["empty_r3"].shape == (0, 4)
                assert loaded50.extra_blobs["empty_r3"].dtype == torch.int32
                assembled = assemble_group_payload(
                    loaded50,
                    return_logprobs=True,
                    expect_topk=True,
                    merge_continuous_turns=False,
                )
                assert assembled.rollout_topk_ids == [[]]
                assert assembled.rollout_topk_logprobs == [[]]
            finally:
                await writer2.aclose()
                await store2.aclose()
                ready2.close()

        asyncio.run(_run())

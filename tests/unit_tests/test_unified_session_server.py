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

"""CPU unit tests for unified SessionServerWorker, SessionProxy, EmbodiedEntry, and PayloadWriter.

Runs without Ray, GPUs, FastAPI, uvicorn, or SGLang so CI embodied-only jobs
always execute every test cleanly with exit code 0.
"""

from __future__ import annotations

import asyncio
import pickle
import subprocess
import sys
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.data.schema.embodied_types import (
    EnvPart,
    EnvTransition,
    PolicyInput,
    PolicyPart,
    TrajectoryKey,
    TrajectorySource,
)
from rlinf.models.embodiment.sglang_adapter import (
    EndpointSpec,
    RequestContext,
    SGLangEmbodiedAdapter,
)
from rlinf.workers.rollout.session_server.embodied_entry import EmbodiedEntry
from rlinf.workers.rollout.session_server.payload import (
    PayloadWriter,
    estimate_payload_bytes,
)
from rlinf.workers.rollout.session_server.proxy import (
    ChannelSessionProxy,
    HttpSessionProxy,
    SessionEndpointSpec,
    build_session_proxy,
)
from rlinf.workers.rollout.session_server.server_worker import (
    SessionServerGroup,
    SessionServerWorker,
)


class _ImmediateWork:
    def __init__(self, coro):
        self._coro = coro

    async def async_wait(self):
        return await self._coro


class _MemoryChannel:
    """In-memory keyed asyncio channel matching RLinf Channel.put/get semantics."""

    def __init__(self, *, fail_put: BaseException | None = None):
        self._queues: dict[Any, asyncio.Queue] = defaultdict(asyncio.Queue)
        self._fail_put = fail_put
        self.items: list[tuple[Any, Any]] = []
        self.put_gate: asyncio.Event | None = None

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
    ChannelSessionProxy,
    EmbodiedEntry,
    HttpSessionProxy,
    SessionEndpointSpec,
    SessionProxy,
    SessionServerGroup,
    SessionServerWorker,
)
from rlinf.workers.rollout.session_server.payload import (
    PayloadWriter,
    estimate_payload_bytes,
)

assert SessionServerWorker.create_group.__name__ == "create_group"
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
    group.get_endpoint = lambda: SimpleNamespace(wait=lambda: specs)
    proxy = group.get_proxy()
    assert isinstance(proxy, ChannelSessionProxy)
    assert [spec.rank for spec in proxy.endpoints] == [0, 1]


def test_session_server_get_endpoint_returns_channel_names_and_proxy_reconnects(
    monkeypatch,
):
    from rlinf.workers.rollout.session_server import proxy as proxy_mod

    req_stub = SimpleNamespace(_channel_name="SessionReq")
    resp_stub = SimpleNamespace(_channel_name="SessionResp")
    worker = SessionServerWorker.__new__(SessionServerWorker)
    worker._server_index = 0
    worker._node_rank = 0
    worker._transport = "channel"
    worker._req_channel = req_stub
    worker._resp_channel = resp_stub
    worker._generate_timeout_s = 120.0

    spec = worker.get_endpoint()
    assert spec.req_channel is None
    assert spec.resp_channel is None
    assert spec.req_channel_name == "SessionReq"
    assert spec.resp_channel_name == "SessionResp"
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
    source = TrajectorySource(key=TrajectoryKey(0, 0, 0, 0, 0), size=2)
    big_tensor = torch.zeros(2, 1024, dtype=torch.float32)  # 8192 bytes
    part = PolicyPart(
        sources=[source],
        obs={"img": big_tensor},
        external_actions=torch.zeros(2, 1),
    )
    assert estimate_payload_bytes(part) >= 8192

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
        # Exceeds 4096 budget, so emit awaits inline until channel unblocks.
        assert not emit_task.done()
        assert writer.pending_bytes >= 8192
        ch.put_gate.set()
        nbytes, bg_task = await emit_task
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
        assert len(failed_keys) == 1
        await writer.aclose()

    asyncio.run(run_fail_fast())


def test_channel_session_proxy_concurrent_rpc_and_error_propagation():
    async def run():
        req_ch = _MemoryChannel()
        resp_ch = _MemoryChannel()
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
        worker._node_rank = 0
        worker._is_embodied = True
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
        proxy = build_session_proxy([worker.get_endpoint()])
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
        worker._stopping = False
        worker._channel_server_task = None
        worker._active_tasks = set()
        worker._http_server_task = None
        worker._http_server = None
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
        runner.logger = SimpleNamespace(warning=lambda msg: None)
        runner.env = SimpleNamespace(
            close_session_proxy=lambda: (
                events.append("env.close_session_proxy") or _Done()
            )
        )
        runner.session_server = SimpleNamespace(
            stop=lambda: (events.append("session_server.stop") or _Fail())
        )
        runner.session_router = SimpleNamespace(
            stop=lambda: (events.append("session_router.stop") or _Done())
        )
        runner.rollout = SimpleNamespace(
            stop=lambda: (events.append("rollout.stop") or _Done())
        )
        runner.metric_logger = SimpleNamespace(
            finish=lambda: events.append("metric_logger.finish")
        )
        if runner_cls is EmbodiedRunner:
            runner.log_queue = SimpleNamespace(
                put=lambda item: events.append("log_queue.put"),
                join=lambda: None,
            )
            runner.log_thread = SimpleNamespace(join=lambda timeout=1.0: None)

        with pytest.raises(RuntimeError, match="session server crashed"):
            runner._finish_run()

        assert "session_router.stop" in events
        assert "rollout.stop" in events
        assert "metric_logger.finish" in events


def test_env_worker_proxy_train_eval_and_prefetch():
    import contextlib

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
        worker._node_rank = 1
        worker._world_size = 1
        worker._group_name = "EnvGroup"
        worker._accelerator_type = AcceleratorType.NO_ACCEL
        worker._timer_metrics = {}
        worker.worker_timer = lambda *args, **kwargs: contextlib.nullcontext()
        worker._session_proxy = None
        worker._pending_proxy_tasks = {}
        worker._pending_proxy_commits = []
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
        # 2 epochs * 2 chunk steps = 4 eval calls total.
        assert len(proxy.eval_calls) == 4
        assert eval_metrics["success"].shape[0] == 8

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
        assert all("eval_epoch_done" not in obs for obs, _, _ in proxy.eval_calls)

        await worker.close_session_proxy()
        assert proxy.closed is True
        assert worker._session_proxy is None

    asyncio.run(run())


def test_validate_session_server_cfg_embodied_single_source():
    from rlinf.config import validate_session_server_cfg

    def _base_cfg(*, only_eval: bool = False, extra_ss=None, router=None):
        return OmegaConf.create(
            {
                "runner": {
                    "task_type": "embodied_eval" if only_eval else "embodied",
                    "only_eval": only_eval,
                },
                "rollout": {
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

    # Embodied training rejects non-zero http_max_retries.
    with pytest.raises(ValueError, match="http_max_retries=0"):
        validate_session_server_cfg(_base_cfg(extra_ss={"http_max_retries": 2}))

    # transport="http" enforces keep_alive_s > 1; channel mode does not.
    with pytest.raises(ValueError, match="keep_alive_s must be > 1"):
        validate_session_server_cfg(
            _base_cfg(extra_ss={"transport": "http", "keep_alive_s": 1})
        )
    channel_ka1 = validate_session_server_cfg(
        _base_cfg(extra_ss={"transport": "channel", "keep_alive_s": 1})
    )
    assert channel_ka1.session_server.keep_alive_s == 1

    # Router validation runs only when rollout.router.enable is true.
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
    router_ok = validate_session_server_cfg(
        _base_cfg(
            extra_ss={"engine_keep_alive_s": 120},
            router={"enable": True, "pool_idle_timeout_secs": 50},
        )
    )
    assert router_ok.rollout.router.policy == "round_robin"
    assert router_ok.rollout.router.disable_health_check is True

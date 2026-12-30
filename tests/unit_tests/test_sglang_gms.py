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

"""GPU integration test for actor IPC, split restore and rollout worker recovery."""

import asyncio
import os
import signal
import time
from pathlib import Path
from urllib.parse import urlsplit

import psutil
import pytest
import ray
from omegaconf import OmegaConf

from rlinf.scheduler import Cluster, Worker, WorkerGroup
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker


class _Actor(Worker):
    def publish(self, checkpoint: str, zero_embeddings: bool) -> None:
        from safetensors.torch import load_file
        from torch.multiprocessing.reductions import reduce_tensor

        # Keep the exporting storage alive until the scheduler finishes loading.
        self.weights = load_file(
            str(Path(checkpoint) / "model.safetensors"), device="cuda:0"
        )
        if zero_embeddings:
            self.weights["model.embed_tokens.weight"].zero_()
        self.send(
            {name: reduce_tensor(tensor) for name, tensor in self.weights.items()},
            "GMSRollout",
            [0, self._rank],
        )


class _Rollout(SGLangWorker):
    async def decode(self, length: int = 12) -> list[int]:
        result, _ = await self.async_generate(
            input_ids=[151644, 8948, 198, 9707, 151645, 198, 151644, 77091, 198],
            sampling_params={
                "temperature": 0,
                "max_new_tokens": length,
                "ignore_eos": True,
            },
            return_logprob=False,
            image_data=None,
        )
        return result["output_ids"]

    async def interrupt_decode(
        self, attempt: int, kill_server: bool
    ) -> tuple[int, int, int, list[list[int]]]:
        pending = asyncio.gather(self.decode(256), self.decode(256))
        if self.restart_count == attempt:
            async with asyncio.timeout(150):
                while (await self.check_running_state()).num_running_reqs < 2:
                    if pending.done():
                        raise AssertionError(
                            "Both requests finished before fault injection"
                        )
                    await asyncio.sleep(0.005)
                if kill_server:
                    port = urlsplit(self.get_server_url()).port
                    (primary,) = [
                        child
                        for child in psutil.Process().children()
                        if any(
                            conn.status == psutil.CONN_LISTEN
                            and conn.laddr.port == port
                            for conn in child.net_connections(kind="tcp")
                        )
                    ]
                    primary.send_signal(signal.SIGKILL)
                else:
                    os.kill(os.getpid(), signal.SIGKILL)
        tokens = await pending
        assert self.restart_info is not None
        assert any(
            call.func_name == "interrupt_decode"
            for call in self.restart_info.pending_calls
        )
        return os.getpid(), self.restart_count, self._weight_version, tokens


@pytest.mark.placement
def test_sglang_standby_preserves_weights_and_reconnects_actor():
    """Set RLINF_GMS_TEST_MODEL to a local Qwen2.5-0.5B-Instruct checkpoint."""
    checkpoint = os.environ.get("RLINF_GMS_TEST_MODEL")
    if not checkpoint:
        pytest.skip(
            "Requires SGLang 0.5.22, Dynamo GMS, an NVIDIA GPU and RLINF_GMS_TEST_MODEL"
        )
    tp = int(os.environ.get("RLINF_GMS_TEST_TP", "1"))
    cluster = Cluster(num_nodes=1)
    cfg = OmegaConf.create(
        {
            "cluster": {
                "component_placement": {
                    "actor,rollout,reward": "0" if tp == 1 else f"0-{tp - 1}"
                }
            },
            "actor": {
                "group_name": "GMSActor",
                "training_backend": "fsdp",
                "model": {},
            },
            "rollout": {
                "tensor_parallel_size": tp,
                "gpu_memory_utilization": 0.35,
                "max_running_requests": 8,
                "cuda_graph_max_bs": 4,
                "validate_weight": False,
                "return_logprobs": False,
                "detokenize": False,
                "sampling_params": {"do_sample": False, "max_new_tokens": 12},
                "enforce_eager": False,
                "sync_mtp": False,
                "model": {
                    "model_type": "qwen2.5",
                    "model_path": checkpoint,
                    "precision": "bf16",
                    "trust_remote_code": False,
                },
                "sglang": {
                    "backend_type": "server",
                    "memory_backend": "gms",
                    "standby": True,
                    "use_torch_compile": False,
                    "torch_compile_max_bs": 4,
                    "max_total_tokens": 4096,
                    "context_length": 2048,
                    "attention_backend": "triton",
                    "sampling_backend": "pytorch",
                },
            },
            "runner": {"resume_dir": None},
        }
    )
    placement = ModelParallelComponentPlacement(cfg, cluster)
    rollout = _Rollout.create_group(cfg, placement).launch(
        cluster,
        name="GMSRollout",
        placement_strategy=placement.get_strategy("rollout"),
        failover=False,
    )
    assert type(rollout) is WorkerGroup
    actor = _Actor.create_group().launch(
        cluster, name="GMSActor", placement_strategy=placement.get_strategy("actor")
    )

    def sync(zero_embeddings=False):
        pending = actor.publish(checkpoint, zero_embeddings)
        rollout.sync_model_from_actor(version=17).wait()
        pending.wait()

    try:
        rollout.init_worker().wait()
        service_name = "gms-GMSRollout:0"
        service = ray.get_actor(service_name, namespace=Cluster.NAMESPACE)
        sync()
        rollout.onload_kv_cudagraph().wait()
        expected = rollout.decode().wait()
        rollout.offload_engine().wait()
        sync()
        rollout.onload_kv_cudagraph().wait()
        assert rollout.decode().wait() == expected
        # Each failure must consume the scheduler's standby and replay the RPC.
        for attempt, kill_server in enumerate((False, True, False)):
            prepared = cluster.wait_standbys(["GMSRollout:0"], timeout=120)[
                "GMSRollout:0"
            ]
            # The same SRT and TP processes must survive the handoff.
            children = psutil.Process(prepared).children()
            (server,) = [child for child in children if len(child.children()) >= tp]
            schedulers = server.children()
            assert len(schedulers) >= tp
            ((pid, count, version, replayed),) = rollout.interrupt_decode(
                attempt, kill_server
            ).wait()
            assert ray.get_actor(service_name, namespace=Cluster.NAMESPACE) == service
            assert pid == prepared
            assert server.is_running()
            assert all(child.is_running() for child in schedulers)
            assert count == attempt + 1
            assert version == 17
            for tokens in replayed:
                assert len(tokens) == 256
                assert tokens[:12] == expected[0]
            assert rollout.decode().wait() == expected
        sync(zero_embeddings=True)
        assert rollout.decode().wait() != expected
        rollout.offload_engine().wait()
        sync()
        rollout.onload_kv_cudagraph().wait()
        assert rollout.decode().wait() == expected
    finally:
        try:
            rollout.stop().wait()
        finally:
            rollout.shutdown()
            actor.shutdown()

    # The detached service should retire with the rank even on a live cluster.
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            ray.get_actor(service_name, namespace=Cluster.NAMESPACE)
        except ValueError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("Detached GMS service survived permanent rank removal")


@pytest.mark.parametrize("acknowledged", [False, True])
def test_gms_restart_fences_incomplete_sync(monkeypatch, acknowledged):
    """A replacement must never adopt a partial update or a stale acknowledgement."""
    from unittest.mock import AsyncMock, Mock

    from rlinf.hybrid_engines.sglang.common.gms_server import GMSServers, GMSState
    from rlinf.scheduler import WorkerAddress
    from rlinf.workers.rollout.backend import RlinfContext
    from rlinf.workers.rollout.sglang.backends import SGLangServerBackend, make_backend

    owner = GMSServers()
    # Exercise the state handoff without creating any GPU daemons.
    devices = range(0)
    backend = make_backend(
        "server",
        {"tp_size": 1},
        RlinfContext(WorkerAddress("rollout", 0), "sync", None, OmegaConf.create(), 0),
        acquire_free_port=Mock(),
        memory_backend="gms_shadow",
    )
    backend._owner = Mock()
    backend._owner.record.remote = AsyncMock(side_effect=owner.record)
    backend._generation = 1

    async def sync(self, pause_mode):
        if not acknowledged:
            raise ConnectionError("lost sync acknowledgement")
        return {}

    monkeypatch.setattr(SGLangServerBackend, "sync_weights", sync)

    async def check():
        directory, state = await owner.acquire(devices, 1)
        assert state is None
        owner.record(1, GMSState(ready=True))
        if acknowledged:
            await backend.sync_weights(version=7)
        else:
            with pytest.raises(ConnectionError):
                await backend.sync_weights(version=7)
        restored_directory, state = await owner.acquire(devices, 2)
        assert restored_directory == directory
        assert state.ready is acknowledged
        assert state.version == (7 if acknowledged else 0)
        with pytest.raises(RuntimeError, match="Stale GMS generation"):
            owner.record(1, GMSState(ready=True, version=8))
        with pytest.raises(RuntimeError, match="Stale GMS generation"):
            await owner.acquire(devices, 1)
        with pytest.raises(RuntimeError, match="device change"):
            await owner.acquire(range(1), 3)

    try:
        asyncio.run(check())
    finally:
        owner.close()
    assert not Path(owner.directory).exists()

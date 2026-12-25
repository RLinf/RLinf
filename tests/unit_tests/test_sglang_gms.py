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

"""GPU integration test for actor IPC, split restore and warm SRT failover."""

import asyncio
import os
import signal
from pathlib import Path
from urllib.parse import urlsplit

import psutil
import pytest
from omegaconf import OmegaConf

from rlinf.scheduler import Cluster, Worker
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

    async def interrupt_decode(self, wait_for_spare: bool) -> list[list[int]]:
        if wait_for_spare:
            await self._backend._standby.wait()
        spare = self._backend._standby.process
        assert spare is not None
        port = urlsplit(self.get_server_url()).port
        (primary,) = [
            child
            for child in psutil.Process().children()
            if any(
                conn.status == psutil.CONN_LISTEN and conn.laddr.port == port
                for conn in child.net_connections(kind="tcp")
            )
        ]
        # Kill only the server listening on this rollout's endpoint, once
        # the scheduler has actually started decoding both requests.
        pending = asyncio.gather(self.decode(256), self.decode(256))
        try:
            async with asyncio.timeout(150):
                while (await self.check_running_state()).num_running_reqs < 2:
                    if pending.done():
                        raise AssertionError(
                            "Both requests finished before fault injection"
                        )
                    await asyncio.sleep(0.005)
                primary.send_signal(signal.SIGKILL)
                tokens = await pending
                assert self._backend._incarnation == spare.uid
                return tokens
        finally:
            pending.cancel()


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
        cluster, name="GMSRollout", placement_strategy=placement.get_strategy("rollout")
    )
    actor = _Actor.create_group().launch(
        cluster, name="GMSActor", placement_strategy=placement.get_strategy("actor")
    )

    def sync(zero_embeddings=False):
        pending = actor.publish(checkpoint, zero_embeddings)
        rollout.sync_model_from_actor().wait()
        pending.wait()

    try:
        rollout.init_worker().wait()
        sync()
        rollout.onload_kv_cudagraph().wait()
        expected = rollout.decode().wait()
        rollout.offload_engine().wait()
        sync()
        rollout.onload_kv_cudagraph().wait()
        assert rollout.decode().wait() == expected
        # Fail again during refill, then after a full background warmup.
        for wait_for_spare in (True, False, True):
            (replayed,) = rollout.interrupt_decode(wait_for_spare).wait()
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
        rollout.stop().wait()
        rollout.shutdown()
        actor.shutdown()


@pytest.mark.parametrize("acknowledged", [False, True])
def test_concurrent_promotion_fences_incomplete_sync(monkeypatch, acknowledged):
    """Only a completed sync can be adopted by the single promoted server."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from rlinf.scheduler import WorkerAddress
    from rlinf.scheduler.manager import WorkerManager
    from rlinf.workers.rollout.sglang.backends import SGLangServerBackend, make_backend
    from rlinf.workers.rollout.sglang.gms_backend import _StandbyServer

    parent = WorkerAddress("rollout", 0)
    backend = make_backend(
        "server",
        {"tp_size": 2},
        SimpleNamespace(parent_address=parent),
        acquire_free_port=Mock(),
        memory_backend="gms_shadow",
    )
    assert backend._with_standby
    manager = Mock()
    manager.unregister_workers.return_value = {}
    monkeypatch.setattr(WorkerManager, "get_proxy", lambda: manager)
    primary, spare = Mock(), Mock()
    primary.is_child_alive.return_value = True
    backend._process = primary
    backend._standby.prepare(_StandbyServer("replacement", spare))
    original_id = backend._incarnation
    sync = AsyncMock(return_value={})
    if not acknowledged:
        sync.side_effect = ConnectionError("lost sync acknowledgement")
    monkeypatch.setattr(SGLangServerBackend, "sync_weights", sync)
    onload = AsyncMock()
    monkeypatch.setattr(SGLangServerBackend, "onload", onload)
    client = Mock(aclose=AsyncMock())
    backend._services = Mock()
    next_spare = _StandbyServer("second", Mock())
    backend._spawn_standby = Mock(return_value=next_spare)
    parked = asyncio.Event()

    async def park(candidate):
        await parked.wait()

    backend._park_standby = park

    async def initialize(**kwargs):
        await asyncio.sleep(0)
        backend._client = client

    backend._initialize_entry_frontend = AsyncMock(side_effect=initialize)

    async def check():
        if acknowledged:
            await backend.sync_weights()
        else:
            with pytest.raises(ConnectionError):
                await backend.sync_weights()
        primary.is_child_alive.return_value = False
        results = await asyncio.gather(
            backend._generation_client(),
            backend._generation_client(),
            return_exceptions=True,
        )
        if acknowledged:
            assert results == [client, client]
        else:
            assert all(isinstance(result, RuntimeError) for result in results)
            sync.side_effect = None
            await backend.sync_weights()
            assert await backend._generation_client() is client
        assert backend._process is spare
        backend._initialize_entry_frontend.assert_awaited_once_with(
            adopt_weights=acknowledged
        )
        onload.assert_awaited_once_with(["cuda_graph", "kv_cache", "weights"])
        manager.unregister_workers.assert_called_once_with(
            [(parent.get_child_address(i), original_id, None) for i in range(2)],
            return_notify_request=True,
        )

        # A live server can generate during refill. If it dies before the
        # spare is parked, both callers must wait for the same warmup.
        backend._spawn_standby.assert_called_once()
        assert await backend._generation_client() is client
        spare.is_child_alive.return_value = False
        pending = asyncio.gather(
            backend._generation_client(), backend._generation_client()
        )
        await asyncio.sleep(0)
        assert not pending.done()
        backend._spawn_standby.assert_called_once()
        backend._spawn_standby.return_value = _StandbyServer("third", Mock())
        parked.set()
        assert await pending == [client, client]
        assert backend._process is next_spare.process
        assert backend._incarnation == "second"
        assert manager.unregister_workers.call_count == 2
        manager.unregister_workers.assert_called_with(
            [(parent.get_child_address(i), "replacement", None) for i in range(2)],
            return_notify_request=True,
        )
        await backend._standby.wait()
        assert backend._spawn_standby.call_count == 2
        await backend.async_shutdown()
        backend._spawn_standby.return_value.process.terminate.assert_called_once()
        next_spare.process.terminate.assert_called_once()

    asyncio.run(check())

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

"""Exercise RLinf Worker placement and version handoff with a real vLLM server."""

import asyncio
import math
import os
from contextlib import ExitStack
from pathlib import Path

import pytest
import requests
from omegaconf import OmegaConf
from tiny_llama import TOKENS, checkpoint, make_model

from rlinf.config import SupportedModel, validate_cfg
from rlinf.runners.async_agent_runner import AsyncAgentRunner
from rlinf.scheduler import Cluster, NodePlacementStrategy
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor
from rlinf.workers.agent.agent_loop import MultiAgentLoopWorker
from rlinf.workers.rollout.utils import (
    get_rollout_backend_worker,
    launch_session_server,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker


async def _generate(proxy, version, group_size):
    try:
        sid = await proxy.create_session(version, 0, group_size, "tiny")
        output = await proxy.generate(
            version, sid, [4, 5, 6], {"max_new_tokens": 1, "temperature": 0.0}
        )
        # This test has no reward or training consumer.
        await proxy.abort(version, reason="finished generation probe")
        return output
    finally:
        await proxy.aclose()


def test_rollout(tmp_path: Path, monkeypatch):
    """Verify each FSDP update on the engine and through a live agent session."""
    if not os.environ.get("WTE_SERVER_BIN"):
        pytest.skip("Set WTE_SERVER_BIN to the isolated vLLM executable")
    model_path = tmp_path / "model"
    make_model(model_path)
    cfg = OmegaConf.load(
        os.environ.get("WTE_TEST_CONFIG", Path(__file__).with_name("tiny_llama.yaml"))
    )
    monkeypatch.setattr(SupportedModel, "models", SupportedModel.models.copy())
    SupportedModel.register("tiny_llama")
    cfg.runner.logger.log_path = str(tmp_path)
    cfg.rollout.model.model_path = str(model_path)
    cfg.rollout.vllm.update(
        {
            "server_bin": str(Path(os.environ["WTE_SERVER_BIN"]).absolute()),
            "log_path": str(tmp_path / "vllm.log"),
            "env": {"PYTHONPATH": str(Path(__file__).resolve().parent)},
        }
    )
    cfg = validate_cfg(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ModelParallelComponentPlacement(cfg, cluster)
    with ExitStack() as stack:

        def launch(cls, name, strategy, *args):
            group = cls.create_group(cfg, *args).launch(
                cluster=cluster, placement_strategy=strategy, name=name
            )
            stack.callback(group.shutdown)
            return group

        strategy = placement.get_strategy("rollout")
        rollout = launch(
            get_rollout_backend_worker(cfg), cfg.rollout.group_name, strategy, placement
        )
        actor = launch(
            MAFSDPActor,
            cfg.actor.group_name,
            placement.get_strategy("actor"),
            placement,
        )
        session, router = launch_session_server(cfg, cluster, strategy)
        stack.callback(session.shutdown)
        assert router is None
        agent_loop = launch(
            MultiAgentLoopWorker,
            cfg.agentloop.group_name,
            NodePlacementStrategy([0]),
            placement,
        )
        dataset = range(cfg.data.rollout_batch_size)
        buffer = launch(
            RolloutBufferWorker,
            cfg.rollout_buffer.group_name,
            NodePlacementStrategy([0]),
            dataset,
        )
        runner = AsyncAgentRunner(
            cfg,
            placement,
            train_dataset=dataset,
            val_dataset=None,
            rollout=rollout,
            inference=None,
            actor=actor,
            reward=None,
            agent_loop=agent_loop,
            rollout_buffer=buffer,
            session_server=session,
        )
        runner.init_workers()
        stack.callback(runner._stop_rollouts)
        urls = rollout.get_server_url().wait()
        assert len(urls) == placement.actor_world_size
        for version, target in enumerate(TOKENS):
            if version:
                # Replace only the optimizer step with a deterministic checkpoint.
                actor.load_model_with_state_dict(
                    checkpoint(version), cpu_offload=False, full_state_dict=True
                ).wait()
            runner._sync_weights_for_instances(version=version)
            runner.timer.consume_durations()
            assert rollout.get_weight_version().wait() == [version] * len(urls)
            assert session.min_loaded_version().wait() == [version]
            devices = set()
            for url in urls:
                proof = requests.post(
                    url + "/collective_rpc",
                    json={"method": "verify_wte_shards", "args": [str(version)]},
                    timeout=30,
                )
                proof.raise_for_status()
                (verification,) = proof.json()["results"]
                assert verification["parameters_matched"] == 9
                devices.add(verification["gpu_uuid"])
                print(f"version={version} verification={verification}")
            assert len(devices) == len(urls)
            output = asyncio.run(
                _generate(session.get_proxy(), version, cfg.algorithm.group_size)
            )
            assert int(output["weight_version"]) == version
            assert output["output_ids"] == [target]
            (logprob,) = output["logprobs"]
            assert math.isfinite(logprob)
            print(f"version={version} token={target} logprob={logprob}")

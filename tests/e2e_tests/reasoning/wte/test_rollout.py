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
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path

import requests
from omegaconf import OmegaConf
from tiny_llama import HIDDEN, TOKENS, VOCAB, checkpoint, make_model

from rlinf.config import SupportedModel, validate_cfg
from rlinf.data.schema.reasoning_results import DiscardedGroup, GroupDelivery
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


async def _generate(proxy, group_id, group_size):
    try:
        sid = await proxy.create_session(group_id, 0, group_size, "tiny")
        output = await proxy.generate(group_id, sid, [4, 5, 6], {"max_new_tokens": 1})
        # Discard this single-trajectory probe before issuing the training group.
        await proxy.abort(group_id, reason="finished generation probe")
        return output
    finally:
        await proxy.aclose()


def _sync_during_decode(url, model, seq_length, sync):
    """Wait for a real token before pausing, then check the terminal spans."""
    prompt = [4, 5, 6]
    request = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": min(256, seq_length - len(prompt)),
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "return_weight_versions": True,
    }
    tokens = []
    spans = None
    with requests.post(
        url + "/v1/completions", json=request, stream=True, timeout=120
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line or line == b"data: [DONE]":
                continue
            (choice,) = json.loads(line.removeprefix(b"data: "))["choices"]
            delta = choice["token_ids"]
            if not tokens and delta:
                sync(2)
            tokens.extend(delta)
            if choice["finish_reason"] is not None:
                assert choice["finish_reason"] == "length"
                spans = choice["weight_versions"]
    assert len(tokens) == request["max_tokens"]
    before, after = spans
    split = before["end"]
    assert 0 < split < len(tokens)
    assert before == {"version": "1", "start": 0, "end": split}
    assert after == {"version": "2", "start": split, "end": len(tokens)}
    assert tokens == [TOKENS[1]] * split + [TOKENS[2]] * (len(tokens) - split)


async def _training_group(proxy, group_id):
    """Supply distinct actions with raw policy scores for a two-sample GRPO step."""
    prompt = [4, 5, 6]
    params = [{}, {"logit_bias": {str(TOKENS[1]): 100}}]
    logprobs = []
    try:
        for i, overrides in enumerate(params):
            sid = await proxy.create_session(group_id, i, 2, "tiny")
            output = await proxy.generate(group_id, sid, prompt, overrides)
            assert output["output_ids"] == [TOKENS[i]]
            logprobs.append(output["logprobs"])
            verify = None
            if i == 1:
                verify = {
                    "result": {
                        "num_sequence": 2,
                        "group_size": 2,
                        "idx_to_traj": [0, 1],
                        "input_ids": [prompt + [token] for token in TOKENS[:2]],
                        "prompt_lengths": [3, 3],
                        "response_lengths": [1, 1],
                        "rollout_logprobs": logprobs,
                        "rewards": [0.0, 1.0],
                        "is_end": [True, True],
                        "extra_fields_train": {},
                    },
                    "caller_sampling_params": {j: [p] for j, p in enumerate(params)},
                }
            await proxy.close(
                group_id, sid, {0: 1}, verify_result=verify, is_end={0: True}
            )
            assert await proxy.reward(group_id, sid, float(i)) == (i == 1)
    finally:
        await proxy.aclose()


def test_rollout(tmp_path: Path, monkeypatch):
    """Verify each FSDP update on the engine and through a live agent session."""
    model_path = tmp_path / "model"
    make_model(model_path)
    cfg = OmegaConf.load(
        os.environ.get("WTE_TEST_CONFIG", Path(__file__).with_name("tiny_llama.yaml"))
    )
    if os.environ.get("WTE_TEST_TRANSPORT") == "nccl":
        cfg.cluster.component_placement = {"actor,reward": "0", "rollout": "1"}
        cfg.rollout.pause_mode = "in_place"
    monkeypatch.setattr(SupportedModel, "models", SupportedModel.models.copy())
    SupportedModel.register("tiny_llama")
    cfg.runner.logger.log_path = str(tmp_path)
    cfg.rollout.model.model_path = str(model_path)
    if cfg.cluster.component_placement.get("rollout") is not None:
        # Exercise the processed policy distribution and omitted request defaults.
        cfg.algorithm.sampling_params.temperature = 0.75
        cfg.rollout.sampling_params = {"do_sample": True, "max_new_tokens": 1}
    temperature = cfg.algorithm.sampling_params.temperature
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
            get_rollout_backend_worker(cfg),
            cfg.rollout.group_name,
            strategy,
            placement,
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
        assert len(urls) == placement.rollout_num_model_instances

        def sync(version):
            runner._sync_weights_for_instances(version=version)
            runner.rollout_buffer.set_loaded_versions(
                runner._rollout_loaded_versions
            ).wait()
            runner._push_loaded_versions_to_session_servers()
            runner.timer.consume_durations()
            assert rollout.get_weight_version().wait() == [version] * len(urls)
            assert session.min_loaded_version().wait() == [version]

        for version, target in enumerate(TOKENS):
            if version:
                # Replace only the optimizer step with a deterministic checkpoint.
                actor.load_model_with_state_dict(
                    checkpoint(version), cpu_offload=False, full_state_dict=True
                ).wait()
            if version == 2:
                _sync_during_decode(
                    urls[0], str(model_path), cfg.runner.seq_length, sync
                )
            else:
                sync(version)
            devices = set()
            for url in urls:
                proof = requests.post(
                    url + "/collective_rpc",
                    json={"method": "verify_wte_shards", "args": [str(version)]},
                    timeout=30,
                )
                proof.raise_for_status()
                workers = proof.json()["results"]
                assert len(workers) == cfg.rollout.tensor_parallel_size
                for verification in workers:
                    assert verification["parameters_matched"] == 9
                    devices.add(verification["gpu_uuid"])
                    print(f"version={version} verification={verification}")
            assert len(devices) == len(urls) * cfg.rollout.tensor_parallel_size
            output = asyncio.run(
                _generate(session.get_proxy(), version, cfg.algorithm.group_size)
            )
            discarded = runner.agent_output_channel.get()
            assert (
                isinstance(discarded, DiscardedGroup) and discarded.group_id == version
            )
            assert int(output["weight_version"]) == version
            (token,) = output["output_ids"]
            (logprob,) = output["logprobs"]
            if temperature == 1:
                assert token == target
            # The first checkpoint has one nonzero logit. Check the score of
            # the sampled token, regardless of which token the RNG selected.
            if version == 0:
                target_logit = 0.5 * math.sqrt(HIDDEN) / temperature
                normalizer = math.log(math.exp(target_logit) + VOCAB - 1)
                expected = (target_logit if token == target else 0) - normalizer
                assert math.isclose(logprob, expected, abs_tol=0.02)
            assert math.isfinite(logprob)
            print(f"version={version} token={token} logprob={logprob}")

        # The single-GPU case uses raw policy logprobs even with a sampling bias.
        if placement.is_collocated and placement.actor_world_size == 1:
            actor.load_model_with_state_dict(
                checkpoint(0), cpu_offload=False, full_state_dict=True
            ).wait()
            sync(3)
            asyncio.run(_training_group(session.get_proxy(), 3))
            metadata = runner.agent_output_channel.get()
            assert metadata.earliest_version == metadata.completion_version == 3
            runner.rollout_channel.put(
                GroupDelivery(
                    group_id=metadata.group_id,
                    task_name=metadata.task_name,
                    payload_ref=metadata.payload_ref,
                )
            )
            ((_, steps),) = actor.run_training(
                input_channel=runner.rollout_channel,
                version=3,
                payload_channels=runner._session_payload_channels[0],
            ).wait()
            (step,) = steps
            assert 0 < step["actor/grad_norm"] < math.inf
            assert step["actor/lr"] > 0
            sync(4)
            proof = requests.post(
                urls[0] + "/collective_rpc",
                json={"method": "trained_head_weight"},
                timeout=30,
            )
            proof.raise_for_status()
            (weight,) = proof.json()["results"]
            assert 0 < float(weight) < math.inf

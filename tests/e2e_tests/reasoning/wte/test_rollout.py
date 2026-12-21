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

import json
import os
from contextlib import ExitStack
from pathlib import Path

import pytest
import requests
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from tiny_llama import TOKENS, checkpoint, make_model
from torch.distributed.fsdp import fully_shard
from transformers import LlamaForCausalLM

from rlinf.runners.vllm_wte_runner import CompletionSessionWorker, VLLMWTERunner
from rlinf.scheduler import (
    Cluster,
    FlexiblePlacementStrategy,
    NodePlacementStrategy,
    Worker,
)
from rlinf.workers.actor.fsdp_wte import push_fsdp_weights
from rlinf.workers.rollout.vllm.server_worker import VLLMRolloutWorker
from rlinf.workers.rollout.vllm.wte.client import WteHttpClient


class TinyActor(Worker):
    """Use deterministic FSDP parameter changes in place of optimizer steps."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.client = None

    def init_worker(self, url: str):
        dist.init_process_group("nccl")
        model = LlamaForCausalLM.from_pretrained(
            self.cfg.rollout.vllm.model, dtype=torch.bfloat16
        ).cuda()
        self.model = fully_shard(model)
        self.client = WteHttpClient(url)

    @torch.no_grad()
    def push_weights(self, version: int) -> int:
        reference = checkpoint(version)
        for name, param in self.model.named_parameters():
            param.to_local().copy_(reference[name])
        return push_fsdp_weights(
            self.client,
            self.model.named_parameters(),
            version,
            bucket_size=self.cfg.actor.bucket_size,
        )

    def stop(self):
        if self.client is not None:
            self.client.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_rollout(tmp_path: Path):
    """Exercise a trusted local WTE service with a deterministic policy."""
    if not os.environ.get("WTE_SERVER_BIN"):
        pytest.skip("Set WTE_SERVER_BIN to the isolated vLLM executable")
    server_bin = Path(os.environ["WTE_SERVER_BIN"]).absolute()
    work_dir = tmp_path
    model_path = work_dir / "model"
    make_model(model_path)
    cfg = OmegaConf.load(
        os.environ.get("WTE_TEST_CONFIG", Path(__file__).with_name("tiny_llama.yaml"))
    )
    cfg.rollout.vllm.update(
        {
            "server_bin": str(server_bin),
            "model": str(model_path),
            "log_path": str(work_dir / "vllm.log"),
            "env": {"PYTHONPATH": str(Path(__file__).resolve().parent)},
        }
    )
    cluster = Cluster(num_nodes=1)
    with ExitStack() as stack:

        def launch(cls, placement):
            group = cls.create_group(cfg).launch(
                cluster=cluster, placement_strategy=placement, name=cls.__name__
            )
            stack.callback(group.shutdown)
            stack.callback(lambda: group.stop().wait())
            return group

        rollout = launch(VLLMRolloutWorker, FlexiblePlacementStrategy([[0]]))
        actor = launch(TinyActor, FlexiblePlacementStrategy([[0]]))
        session = launch(CompletionSessionWorker, NodePlacementStrategy([0]))
        runner = VLLMWTERunner(actor, rollout, session)
        url = runner.init_workers()
        for version, target in enumerate(TOKENS):
            buckets = runner.update_weights(version) if version else 0
            assert not version or buckets > 1
            proof = requests.post(
                url + "/collective_rpc",
                json={"method": "verify_wte_shards", "args": [str(version)]},
                timeout=30,
            )
            proof.raise_for_status()
            (verification,) = proof.json()["results"]
            assert verification["parameters_matched"] == 9
            assert int(verification["version"]) == version
            loaded, output = runner.complete(OmegaConf.to_container(cfg.request))
            token = output["choices"][0]["text"].strip()
            assert (loaded, token) == (version, f"t{target}")
            print(
                json.dumps(
                    {
                        "version": loaded,
                        "token": token,
                        "buckets": buckets,
                        "proof": proof.json(),
                    }
                )
            )

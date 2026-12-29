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


import copy
import io
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.algorithms.qam import adjoint_targets, qam_update
from rlinf.models import get_model


def small_config():
    return OmegaConf.create(
        {
            "model_type": "qam_policy",
            "precision": "fp32",
            "is_lora": False,
            "load_to_device": False,
            "obs_dim": 3,
            "action_dim": 2,
            "num_action_chunks": 1,
            "flow_steps": 3,
            "actor_hidden_dims": [8, 8],
            "value_hidden_dims": [8, 8],
            "actor_layer_norm": False,
            "value_layer_norm": True,
            "num_qs": 2,
            "inv_temp": 10.0,
            "best_of_n": 1,
            "rho": 0.5,
            "tau": 0.005,
        }
    )


def sample_batch():
    return {
        "observations": torch.randn(4, 3),
        "actions": torch.randn(4, 1, 2),
        "next_observations": torch.randn(4, 1, 3),
        "rewards": torch.randn(4, 1),
        "masks": torch.tensor([[1.0], [0.0], [1.0], [1.0]]),
        "valid": torch.ones(4, 1),
    }


def test_detached_targets_old_parameter_ema_and_resume():
    torch.manual_seed(7)
    model = get_model(small_config())
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=3e-4
    )
    generator = torch.Generator().manual_seed(17)
    batch = sample_batch()
    old = copy.deepcopy(model.state_dict())
    targets = adjoint_targets(
        model, batch["observations"], torch.randn(4, 2), torch.randn(3, 4, 2)
    )
    assert all(not x.requires_grad for x in targets)
    info = qam_update(
        model, optimizer, batch, generator, gamma=0.95, max_grad_norm=0.25
    )
    grad_norm = torch.linalg.vector_norm(
        torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])
    )
    assert info["grad_norm"] > 0.25
    torch.testing.assert_close(grad_norm, torch.tensor(0.25))
    assert all(torch.isfinite(v) for v in info.values())
    assert any(
        not torch.equal(v, old[k])
        for k, v in model.state_dict().items()
        if k.startswith("actor_fast")
    )
    for name, target in (
        ("critic", "target_critic"),
        ("actor_slow", "target_actor_slow"),
    ):
        for k, v in getattr(model, target).state_dict().items():
            expected = old[f"{target}.{k}"] * 0.995 + old[f"{name}.{k}"] * 0.005
            torch.testing.assert_close(v, expected)
    assert all(p.grad is None for p in model.target_critic.parameters())
    assert all(p.grad is None for p in model.target_actor_slow.parameters())
    stream = io.BytesIO()
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": generator.get_state(),
        },
        stream,
    )
    qam_update(model, optimizer, batch, generator, gamma=0.95)
    expected = copy.deepcopy(model.state_dict())
    stream.seek(0)
    state = torch.load(stream, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    generator.set_state(state["rng"])
    qam_update(model, optimizer, batch, generator, gamma=0.95)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, expected[k], rtol=0, atol=0)


def _check_target_ema_shards(rank, rendezvous):
    from torch.distributed import destroy_process_group, init_process_group
    from torch.distributed.device_mesh import DeviceMesh

    from rlinf.hybrid_engines.fsdp.utils import gradient_reduction_group
    from rlinf.workers.actor.qam_policy_worker import _TargetEMA

    init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = DeviceMesh("cpu", [[0, 1]], mesh_dim_names=("ddp", "fsdp"))
        pairs = []
        expected = []
        # Different split points, an empty source shard, and matching shards.
        for i, (source_split, target_split) in enumerate(((2, 5), (0, 7), (4, 4))):
            online = torch.arange(8, dtype=torch.float32) + 10 * i
            frozen = -online - 1
            source_slice = (
                slice(None, source_split) if rank == 0 else slice(source_split, None)
            )
            target_slice = (
                slice(None, target_split) if rank == 0 else slice(target_split, None)
            )
            pairs.append((online[source_slice].clone(), frozen[target_slice].clone()))
            expected.append((0.75 * frozen + 0.25 * online)[target_slice])
        _TargetEMA(pairs, gradient_reduction_group(mesh), "cpu").update(0.25)
        for (_, target), reference in zip(pairs, expected, strict=True):
            torch.testing.assert_close(target, reference, rtol=0, atol=0)
    finally:
        destroy_process_group()


def test_target_ema_with_different_source_and_target_shards(tmp_path):
    torch.multiprocessing.spawn(
        _check_target_ema_shards,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
    )


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("saved_world_size", [1, 2])
def test_fsdp_checkpoint_validates_actor_world_size(tmp_path, legacy, saved_world_size):
    from rlinf.data.datasets.ogbench import OGBenchDataset
    from rlinf.workers.actor.qam_policy_worker import QAMPolicyWorker

    worker = object.__new__(QAMPolicyWorker)
    worker._use_fsdp_wrap = True
    worker._rank = 0
    worker._world_size = 1
    worker.seed = 19
    worker.global_step = 0
    worker.generator = torch.Generator().manual_seed(worker.seed)
    worker.dataset = OGBenchDataset({key: [0.0] for key in OGBenchDataset.keys})
    worker.model = torch.nn.Linear(1, 1)
    worker.optimizer = torch.optim.Adam(worker.model.parameters())
    worker._strategy = Mock()

    shard_dir = tmp_path / "qam_model" / "local_shard_checkpoint"
    shard_dir.mkdir(parents=True)
    for rank in range(saved_world_size):
        state = {
            "step": 4,
            "seed": worker.seed,
            "rank": rank,
            "generator": worker.generator.get_state(),
            "replay": worker.dataset.state_dict(),
        }
        if not legacy:
            state["world_size"] = saved_world_size
        torch.save(state, tmp_path / f"state_rank_{rank}.pt")
        (shard_dir / f"checkpoint_rank_{rank}.pt").touch()

    if saved_world_size != worker._world_size:
        with pytest.raises(
            RuntimeError, match="actor world size|legacy FSDP checkpoint"
        ):
            worker.load_checkpoint(tmp_path)
        worker._strategy.load_checkpoint.assert_not_called()
        assert worker.global_step == 0
    else:
        assert worker.load_checkpoint(tmp_path) == 4
        worker._strategy.load_checkpoint.assert_called_once()
        assert worker.get_rollout_policy_step() == 4

# Copyright 2025 The RLinf Authors.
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

import os
import sys
from unittest import mock
from unittest.mock import MagicMock

import pytest
from omegaconf import DictConfig, OmegaConf, open_dict

from rlinf.scheduler import (
    FlexiblePlacementStrategy,
    NodePlacementStrategy,
    PackedPlacementStrategy,
)
from rlinf.scheduler.cluster.config import NodeGroupEnvConfig
from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo
from rlinf.scheduler.hardware import Accelerator, HardwareInfo, HardwareResource
from rlinf.utils.placement import (
    EmbodiedComponentPlacement,
    HybridComponentPlacement,
    ModelParallelComponentPlacement,
    PlacementMode,
)

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../toolkits/auto_placement")
)
from auto_placement_worker import AutoPlacementWorker, get_workflow_graph  # noqa: E402
from node import ComponentNode, MegatronNode, RolloutNode, SccNode  # noqa: E402
from placement import ScheduleMode, ScheduleResult  # noqa: E402
from util import init_global_config  # noqa: E402
from workflow import Workflow, traverse_st_cuts  # noqa: E402


class FakeCluster:
    """Minimal Cluster stub exposing just the APIs placement strategies rely on."""

    def __init__(self, nodes: list[NodeInfo], node_groups: dict[str, NodeGroupInfo]):
        self._nodes = nodes
        self._node_groups = node_groups

    def get_node_group(
        self, label: str | None = NodeGroupInfo.DEFAULT_GROUP_LABEL
    ) -> NodeGroupInfo:
        resolved = NodeGroupInfo.DEFAULT_GROUP_LABEL if label is None else str(label)
        assert resolved in self._node_groups, (
            f"Node group '{resolved}' not found. Available groups: {list(self._node_groups.keys())}."
        )
        return self._node_groups[resolved]

    def get_node_info(self, node_rank: int) -> NodeInfo:
        return self._nodes[node_rank]

    def get_node_num_accelerators(self, node_rank: int) -> int:
        return self._nodes[node_rank].num_accelerators

    def get_node_id_from_accel_id(self, accel_id: int) -> int:
        node_info = self.get_node_group().get_node_by_hardware_rank(accel_id)
        assert node_info is not None, (
            f"Accelerator rank {accel_id} does not belong to any node in the default group."
        )
        return node_info.node_rank

    def global_accel_id_to_local_accel_id(self, accel_id: int) -> int:
        local_rank = self.get_node_group().get_local_hardware_rank(accel_id)
        assert local_rank is not None, (
            f"Accelerator rank {accel_id} does not map to a local rank in the default group."
        )
        return local_rank

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    @property
    def accelerator_ranks(self) -> list[list[int]]:
        # Mirrors Cluster.accelerator_ranks: per-node global hardware ranks.
        node_start_accel_rank = 0
        node_accel_ranks = []
        for node in self._nodes:
            node_accel_ranks.append(
                list(
                    range(
                        node_start_accel_rank,
                        node_start_accel_rank + node.num_accelerators,
                    )
                )
            )
            node_start_accel_rank += node.num_accelerators
        return node_accel_ranks

    @property
    def num_accelerators(self) -> int:
        return sum(node.num_accelerators for node in self._nodes)

    @property
    def num_accelerators_in_cluster(self) -> int:
        return self.num_accelerators


def _make_node_info(node_rank: int, num_accelerators: int) -> NodeInfo:
    resources: list[HardwareResource] = []
    if num_accelerators > 0:
        resources.append(
            HardwareResource(
                type=Accelerator.HW_TYPE,
                infos=[
                    HardwareInfo(type=Accelerator.HW_TYPE, model="NV_GPU:Mock")
                    for _ in range(num_accelerators)
                ],
            )
        )
    return NodeInfo(
        node_labels=[],
        node_rank=node_rank,
        ray_id=f"ray-node-{node_rank}",
        node_ip=f"10.0.0.{node_rank + 1}",
        num_cpus=32,
        python_interpreter_path="/usr/bin/python3",
        default_env_vars={},
        env_vars={},
        hardware_resources=resources,
    )


def create_fake_cluster(
    num_nodes: int,
    accelerators_per_node: int | list[int],
    extra_group_mapping: dict[str, list[int]] | None = None,
) -> FakeCluster:
    if isinstance(accelerators_per_node, int):
        accel_counts = [accelerators_per_node] * num_nodes
    else:
        accel_counts = list(accelerators_per_node)
        assert len(accel_counts) == num_nodes, (
            "Length of accelerators_per_node list must match num_nodes."
        )

    nodes = [_make_node_info(i, accel_counts[i]) for i in range(num_nodes)]
    node_groups: dict[str, NodeGroupInfo] = {}

    default_group = NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=nodes)
    if default_group.hardware_type is None and any(
        node.num_accelerators for node in nodes
    ):
        default_group.hardware_type = Accelerator.HW_TYPE
    node_groups[default_group.label] = default_group

    node_only_group = NodeGroupInfo(
        label=NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL,
        nodes=nodes,
    )
    node_only_group.hardware_type = None
    node_groups[node_only_group.label] = node_only_group

    if extra_group_mapping:
        for label, node_indices in extra_group_mapping.items():
            group_nodes = [nodes[idx] for idx in node_indices]
            group = NodeGroupInfo(label=label, nodes=group_nodes)
            if group.hardware_type is None and any(
                node.num_accelerators for node in group_nodes
            ):
                group.hardware_type = Accelerator.HW_TYPE
            node_groups[label] = group

    return FakeCluster(nodes, node_groups)


def mock_cluster(
    num_nodes: int, num_accelerators_per_node: int | list[int]
) -> FakeCluster:
    return create_fake_cluster(num_nodes, num_accelerators_per_node)


class TestPackedPlacementStrategy:
    def test_spans_requested_hardware(self):
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        strategy = PackedPlacementStrategy(0, 3)

        placements = strategy.get_placement(cluster, isolate_accelerator=True)
        placements = sorted(placements, key=lambda p: p.rank)

        assert len(placements) == 4
        for idx, placement in enumerate(placements):
            assert placement.cluster_node_rank == 0
            assert placement.local_accelerator_rank == idx
            assert placement.visible_accelerators == [str(idx)]
            assert placement.isolate_accelerator is True
        assert {placement.local_world_size for placement in placements} == {4}

    def test_chunked_allocation(self):
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        strategy = PackedPlacementStrategy(
            start_hardware_rank=0,
            end_hardware_rank=3,
            num_hardware_per_process=2,
        )

        placements = strategy.get_placement(cluster, isolate_accelerator=True)
        placements = sorted(placements, key=lambda p: p.rank)

        assert len(placements) == 2
        assert placements[0].visible_accelerators == ["0", "1"]
        assert placements[1].visible_accelerators == ["2", "3"]
        assert {placement.local_world_size for placement in placements} == {2}

    def test_strided_allocation(self):
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=8)
        strategy = PackedPlacementStrategy(
            start_hardware_rank=0,
            end_hardware_rank=7,
            stride=2,
            num_hardware_per_process=2,
        )

        placements = strategy.get_placement(cluster, isolate_accelerator=True)
        placements = sorted(placements, key=lambda p: p.rank)

        assert len(placements) == 4
        expected = [["0", "2"], ["1", "3"], ["4", "6"], ["5", "7"]]
        assert [placement.visible_accelerators for placement in placements] == expected

    def test_invalid_stride_raises(self):
        with pytest.raises(AssertionError):
            PackedPlacementStrategy(0, 3, stride=5)

    def test_invalid_num_hardware_per_process_raises(self):
        with pytest.raises(AssertionError):
            PackedPlacementStrategy(0, 2, num_hardware_per_process=4)

    def test_invalid_master_gpu_range(self):
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        strategy = PackedPlacementStrategy(4, 7)
        with pytest.raises(AssertionError):
            strategy.get_placement(cluster, isolate_accelerator=True)


class TestFlexiblePlacementStrategy:
    def test_single_process_single_gpu(self):
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        strategy = FlexiblePlacementStrategy([[0]])

        placements = strategy.get_placement(cluster)
        assert len(placements) == 1
        placement = placements[0]
        assert placement.cluster_node_rank == 0
        assert placement.local_accelerator_rank == 0
        assert placement.visible_accelerators == ["0"]
        assert placement.local_world_size == 1

    def test_single_process_multiple_gpus_sorted(self):
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        strategy = FlexiblePlacementStrategy([[2, 1, 3]])

        placements = strategy.get_placement(cluster)
        assert placements[0].visible_accelerators == ["1", "2", "3"]
        assert placements[0].local_accelerator_rank == 1

    def test_multiple_processes_same_node(self):
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        strategy = FlexiblePlacementStrategy([[0], [1], [2]])

        placements = strategy.get_placement(cluster)
        assert len(placements) == 3
        assert [p.local_rank for p in placements] == [0, 1, 2]
        assert {p.local_world_size for p in placements} == {3}

    def test_multiple_nodes(self):
        cluster = create_fake_cluster(num_nodes=3, accelerators_per_node=4)
        strategy = FlexiblePlacementStrategy([[0], [4], [8]])

        placements = strategy.get_placement(cluster)
        assert [p.cluster_node_rank for p in placements] == [0, 1, 2]
        assert {p.local_world_size for p in placements} == {1}

    def test_cross_node_gpu_ids_raises(self):
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        strategy = FlexiblePlacementStrategy([[0, 4]])
        with pytest.raises(AssertionError, match="same node"):
            strategy.get_placement(cluster)

    def test_out_of_range_gpu_id_raises(self):
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        strategy = FlexiblePlacementStrategy([[0], [8]])
        with pytest.raises(AssertionError, match="out of range"):
            strategy.get_placement(cluster)

    def test_duplicate_gpu_ids_in_process_raises(self):
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        strategy = FlexiblePlacementStrategy([[0, 0]])
        with pytest.raises(AssertionError, match="must be unique"):
            strategy.get_placement(cluster)

    def test_empty_gpu_ids_raises(self):
        with pytest.raises(AssertionError, match="must not be empty"):
            FlexiblePlacementStrategy([])


class TestNodePlacementStrategy:
    def test_single_node_multiple_processes(self):
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=[2, 2])
        strategy = NodePlacementStrategy(
            [0, 0], NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL
        )

        placements = strategy.get_placement(cluster)
        assert len(placements) == 2
        assert [p.cluster_node_rank for p in placements] == [0, 0]
        assert [p.local_rank for p in placements] == [0, 1]
        assert {p.local_world_size for p in placements} == {2}

    def test_multiple_nodes(self):
        cluster = create_fake_cluster(num_nodes=3, accelerators_per_node=1)
        strategy = NodePlacementStrategy(
            [0, 1, 1, 2], NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL
        )

        placements = strategy.get_placement(cluster)
        assert [p.cluster_node_rank for p in placements] == [0, 1, 1, 2]
        assert [p.local_rank for p in placements] == [0, 0, 1, 0]
        assert [p.local_world_size for p in placements] == [1, 2, 2, 1]

    def test_no_accelerators(self):
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=0)
        strategy = NodePlacementStrategy([0], NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL)

        placements = strategy.get_placement(cluster)
        assert placements[0].local_accelerator_rank == -1
        assert placements[0].visible_accelerators == []

    def test_isolate_accelerator_false(self):
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=2)
        strategy = NodePlacementStrategy([0], NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL)

        placements = strategy.get_placement(cluster, isolate_accelerator=False)
        assert placements[0].isolate_accelerator is False
        assert placements[0].visible_accelerators == ["0", "1"]

    def test_invalid_node_rank_raises(self):
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=1)
        strategy = NodePlacementStrategy(
            [0, 2], NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL
        )
        with pytest.raises(IndexError):
            strategy.get_placement(cluster)


class TestEmbodiedComponentPlacement:
    @pytest.mark.parametrize(
        "dp,tp,sp,cfg",
        [
            (1, 1, 1, 1),
            (1, 2, 1, 1),
            (1, 1, 1, 2),
            (2, 1, 1, 1),
            (2, 2, 1, 1),
            (2, 1, 2, 1),
            (2, 1, 1, 2),
        ],
    )
    def test_server_groups_and_weight_receivers(self, dp, tp, sp, cfg):
        from rlinf.workers.rollout.utils import DisaggRankMapper

        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        config = OmegaConf.create(
            {
                "cluster": {"component_placement": {"actor,env,rollout": "0-7"}},
                "runner": {"only_eval": cfg > 1},
                "rollout": {
                    "rollout_backend": "sglang",
                    "sglang": {
                        "server": {
                            "dp_size": dp,
                            "tp_size": tp,
                            "sp_degree": sp,
                            "cfg_parallel_degree": cfg,
                        }
                    },
                },
            }
        )
        placement = EmbodiedComponentPlacement(config, cluster)
        width = dp * tp * sp * cfg
        workers = placement.get_strategy("rollout").get_placement(cluster)
        assert len(workers) == placement.get_world_size("rollout") == 8 // width
        assert placement.is_collocated is False
        assert placement.is_disaggregated is False
        assert placement.is_auto is False
        assert placement.is_pipeline is False
        assert placement.rollout_nnodes_per_model_instance == 1
        assert placement.rollout_num_model_instances == len(workers)
        assert placement.rollout_num_worker_processes == len(workers)
        for rank in range(len(workers)):
            assert placement.rollout_model_instance_id(rank) == rank
            assert placement.rollout_node_rank_in_model_instance(rank) == 0
            assert placement.rollout_model_instance_entry_process_rank(rank) == rank
        assert [p.visible_accelerators for p in workers] == [
            [str(gpu) for gpu in range(start, start + width)]
            for _ in range(2)
            for start in range(0, 4, width)
        ]
        assert placement.get_world_size("actor") == placement.get_world_size("env") == 8
        if cfg > 1:
            return  # CFG parallelism is evaluation-only; no actor synchronization.
        args = {
            "actor_tp_size": 1,
            "actor_pp_size": 1,
            "actor_world_size": 4,
            "rollout_tp_size": tp,
            "rollout_sp_degree": sp,
            "rollout_dp_size": dp,
            "rollout_world_size": placement.rollout_world_size,
        }
        send = DisaggRankMapper.get_actor_rank_to_rollout_rank_map(**args)
        receive = DisaggRankMapper.get_rollout_rank_to_actor_rank_map(**args)
        targets = [target for group in send.values() for target in group]
        assert len(targets) == len(set(targets)) == 8
        assert set(targets) == {
            (server, rank) for server in range(len(workers)) for rank in range(width)
        }
        assert all(
            receive[target] == actor
            for actor, group in send.items()
            for target in group
        )

    @pytest.mark.parametrize(
        "server",
        [
            {"dp_size": 0},
            {"dp_size": -1},
            {"dp_size": 3},
            {"dp_size": 2, "num_gpus": 1},
            {"dp_size": 2, "cfg_parallel_degree": 2},
            {"dp_size": 2, "nnodes": 2},
        ],
    )
    def test_invalid_server_layout_rejected(self, server):
        config = OmegaConf.create(
            {
                "cluster": {"component_placement": {"actor,env,rollout": "0-3"}},
                "runner": {"only_eval": False},
                "rollout": {"rollout_backend": "sglang", "sglang": {"server": server}},
            }
        )
        with pytest.raises(ValueError):
            EmbodiedComponentPlacement(config, create_fake_cluster(1, 4))


class TestHybridComponentPlacement:
    def test_parses_gpu_and_node_groups(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 2,
                    "component_placement": {
                        "actor": {"node_group": "train", "placement": "0-3"},
                        "env": {
                            "node_group": NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL,
                            "placement": "0-1:0-3",
                        },
                        "reward": {"node_group": "train", "placement": "0-1"},
                    },
                },
            }
        )

        cluster = create_fake_cluster(
            num_nodes=2,
            accelerators_per_node=4,
            extra_group_mapping={"train": [0, 1]},
        )
        placement = HybridComponentPlacement(config, cluster)

        actor_strategy = placement.get_strategy("actor")
        actor_ranks = placement.get_hardware_ranks("actor")
        assert actor_ranks == [0, 1, 2, 3]
        actor_placements = actor_strategy.get_placement(cluster)
        assert len(actor_placements) == 4

        env_strategy = placement.get_strategy("env")
        assert isinstance(env_strategy, NodePlacementStrategy)
        env_placements = env_strategy.get_placement(cluster)
        assert len(env_placements) == 4
        assert [p.cluster_node_rank for p in env_placements] == [0, 0, 1, 1]

    def test_all_keyword_expands_to_all_gpus(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {"actor,reward": "all"},
                },
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        placement = HybridComponentPlacement(config, cluster)

        actor_strategy = placement.get_strategy("actor")
        placements = actor_strategy.get_placement(cluster)
        assert len(placements) == 4
        assert sorted(p.local_accelerator_rank for p in placements) == [0, 1, 2, 3]

    def test_gpu_ranges_are_respected(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-2,5,7",
                        "inference": "3-4",
                        "reward": "0-2",
                    },
                },
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=8)
        placement = HybridComponentPlacement(config, cluster)

        actor_strategy = placement.get_strategy("actor")
        actor_placements = actor_strategy.get_placement(cluster)
        assert sorted(p.local_accelerator_rank for p in actor_placements) == [
            0,
            1,
            2,
            5,
            7,
        ]

        inference_strategy = placement.get_strategy("inference")
        inference_placements = inference_strategy.get_placement(cluster)
        assert sorted(p.local_accelerator_rank for p in inference_placements) == [3, 4]

    def test_component_grouping_shares_strategy(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor,inference": "0-1",
                    },
                },
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=2)
        placement = HybridComponentPlacement(config, cluster)

        actor_strategy = placement.get_strategy("actor")
        assert actor_strategy is placement.get_strategy("inference")
        actor_placements = actor_strategy.get_placement(cluster)
        assert len(actor_placements) == 2

    def test_invalid_duplicate_resource_ranks(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-1,1-2",
                    },
                },
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        with pytest.raises(AssertionError, match="Resource ranks must be unique"):
            HybridComponentPlacement(config, cluster)

    def test_invalid_non_continuous_process_ranks(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-0:0,1-1:2",
                    },
                },
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=2)
        with pytest.raises(
            AssertionError, match="Process ranks must be in ascending order"
        ):
            HybridComponentPlacement(config, cluster)

    def test_node_group_specific_allocations(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 2,
                    "component_placement": {
                        "actor": {
                            "node_group": "train",
                            "placement": "0-1",
                        },
                        "rollout": {
                            "node_group": "infer",
                            "placement": "0",
                        },
                    },
                },
            }
        )

        cluster = create_fake_cluster(
            num_nodes=2,
            accelerators_per_node=4,
            extra_group_mapping={"train": [0], "infer": [1]},
        )
        placement = HybridComponentPlacement(config, cluster)

        actor_placements = placement.get_strategy("actor").get_placement(cluster)
        assert {p.cluster_node_rank for p in actor_placements} == {0}

        rollout_placements = placement.get_strategy("rollout").get_placement(cluster)
        assert [p.cluster_node_rank for p in rollout_placements] == [1]


class TestModelParallelComponentPlacement:
    def test_collocated_mode(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor,rollout,reward": "0-3",
                    },
                },
                "actor": {
                    "model": {
                        "tensor_model_parallel_size": 4,
                        "context_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "rollout": {
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                },
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        placement = ModelParallelComponentPlacement(config, cluster)

        assert placement.is_collocated
        assert placement.get_hardware_ranks("actor") == [0, 1, 2, 3]
        assert placement.get_hardware_ranks("rollout") == [0, 1, 2, 3]
        assert placement.has_dedicated_inference is False
        assert placement.actor_world_size == 4
        assert placement.rollout_world_size == 4

        actor_strategy = placement.get_strategy("actor")
        rollout_strategy = placement.get_strategy("rollout")
        assert isinstance(actor_strategy, PackedPlacementStrategy)
        assert isinstance(rollout_strategy, PackedPlacementStrategy)

    def test_disaggregated_mode(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-1",
                        "rollout": "2-5",
                        "inference": "6-7",
                        "reward": "2-5",
                    },
                },
                "actor": {
                    "model": {
                        "tensor_model_parallel_size": 2,
                        "context_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "rollout": {
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                },
                "inference": {
                    "model": {
                        "tensor_model_parallel_size": 2,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "algorithm": {"recompute_logprobs": True},
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=8)
        placement = ModelParallelComponentPlacement(config, cluster)

        assert placement.is_disaggregated
        assert placement.get_hardware_ranks("actor") == [0, 1]
        assert placement.get_hardware_ranks("rollout") == [2, 3, 4, 5]
        assert placement.get_hardware_ranks("inference") == [6, 7]
        assert placement.has_dedicated_inference is True

    def test_missing_actor_gpus_raises(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "rollout,reward": "0-3",
                    },
                },
                "rollout": {
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                },
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        with pytest.raises(AssertionError, match="Actor GPUs"):
            ModelParallelComponentPlacement(config, cluster)

    def test_inference_tp_size_constraint(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-1",
                        "rollout": "2-5",
                        "inference": "6-7",
                        "reward": "2-5",
                    },
                },
                "actor": {
                    "model": {
                        "tensor_model_parallel_size": 2,
                        "context_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "rollout": {
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                },
                "inference": {
                    "model": {
                        "tensor_model_parallel_size": 4,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "algorithm": {"recompute_logprobs": True},
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=8)
        with pytest.raises(AssertionError, match="Inference TP size"):
            ModelParallelComponentPlacement(config, cluster)

    def test_recompute_logprobs_false_with_inference_raises(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-1",
                        "rollout": "2-5",
                        "inference": "6-7",
                        "reward": "2-5",
                    },
                },
                "actor": {
                    "model": {
                        "tensor_model_parallel_size": 2,
                        "context_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "rollout": {
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                },
                "inference": {
                    "model": {
                        "tensor_model_parallel_size": 2,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "algorithm": {"recompute_logprobs": False},
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=8)
        with pytest.raises(AssertionError, match="recompute_logprobs"):
            ModelParallelComponentPlacement(config, cluster)

    def test_reward_required_raises(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-1",
                        "rollout": "2-3",
                    },
                },
                "actor": {
                    "model": {
                        "tensor_model_parallel_size": 2,
                        "context_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "rollout": {
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                },
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=4)
        with pytest.raises(AssertionError, match="Reward GPUs"):
            ModelParallelComponentPlacement(config, cluster)

    def test_auto_mode_actor_expands_to_all_gpus(self):
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "auto_scheduler": True,
                    "component_placement": {
                        "actor": "0-3",
                        "rollout": "4-7",
                        "inference": "8-9",
                        "reward": "4-7",
                    },
                },
                "actor": {
                    "model": {
                        "tensor_model_parallel_size": 4,
                        "context_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "rollout": {
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                },
                "inference": {
                    "model": {
                        "tensor_model_parallel_size": 2,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "algorithm": {"recompute_logprobs": True},
            }
        )

        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=10)
        placement = ModelParallelComponentPlacement(config, cluster)

        assert placement.is_auto
        assert placement.has_dedicated_inference
        actor_strategy = placement.get_strategy("actor")
        actor_placements = actor_strategy.get_placement(cluster)
        assert len(actor_placements) == cluster.num_accelerators
        assert actor_placements[0].visible_accelerators == ["0"]
        rollout_strategy = placement.get_strategy("rollout")
        rollout_placements = rollout_strategy.get_placement(cluster)
        # Each rollout process must see tp*pp GPUs (visible_accelerators,
        # not local_world_size, which counts processes on the node).
        assert all(
            len(p.visible_accelerators) == placement.rollout_gpus_per_process
            for p in rollout_placements
        )

    def test_auto_mode_rejects_cross_node_rollout(self):
        # Auto-scheduler + cross-node must fail at construction. 2-GPU
        # nodes, rollout 4-9 at tp=6: one instance across 3 nodes.
        config = DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "auto_scheduler": True,
                    "component_placement": {
                        "actor": "0-3",
                        "rollout": "4-9",
                        "reward": "4-9",
                    },
                },
                "actor": {
                    "model": {
                        "tensor_model_parallel_size": 4,
                        "context_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "rollout": {
                    "tensor_parallel_size": 6,
                    "pipeline_parallel_size": 1,
                },
            }
        )

        cluster = create_fake_cluster(num_nodes=5, accelerators_per_node=2)
        with pytest.raises(AssertionError, match="Auto scheduler does not support"):
            ModelParallelComponentPlacement(config, cluster)


class TestDisaggregatedMultiAgentPlacement:
    """Disaggregated layout for the multi-agent (searchr1) actor:
    2x8, actor 0-7 / rollout 8-15, rollout tp1."""

    def _make_config(self):
        return DictConfig(
            {
                "cluster": {
                    "num_nodes": 2,
                    "component_placement": {
                        "actor": "0-7",
                        "rollout": "8-15",
                        "reward": "8-15",
                    },
                },
                "actor": {
                    "model": {
                        "tensor_model_parallel_size": 1,
                        "context_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "rollout": {
                    "tensor_parallel_size": 1,
                    "pipeline_parallel_size": 1,
                },
            }
        )

    def test_disaggregated_2x8_layout(self):
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=8)
        placement = ModelParallelComponentPlacement(self._make_config(), cluster)

        assert placement.is_disaggregated
        assert placement.actor_world_size == 8
        assert placement.rollout_world_size == 8
        assert placement.rollout_num_model_instances == 8

    def test_actor_to_rollout_push_targets(self):
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=8)
        placement = ModelParallelComponentPlacement(self._make_config(), cluster)

        # Disaggregated mode: each actor rank all-gathers its TP group and
        # slices for its target rollout ranks. With actor_tp=1 / rollout_tp=1
        # and equal world sizes, actor rank r pushes to rollout rank r.
        from rlinf.workers.rollout.utils import RankMapper

        rank_map = RankMapper.get_actor_rank_to_rollout_rank_map(placement)
        assert len(rank_map) == 8
        for actor_rank in range(8):
            assert rank_map[actor_rank] == [(actor_rank, 0)]

    @pytest.mark.parametrize(
        "tp,pp,senders",
        [(4, 2, [0]), (2, 2, [0, 1]), (2, 1, [0, 0, 1, 2])],
    )
    def test_rollout_instance_senders(self, tp, pp, senders):
        from rlinf.workers.rollout.utils import RankMapper

        cfg = self._make_config()
        cfg.cluster.component_placement.actor = "0-2"
        cfg.rollout.tensor_parallel_size = tp
        cfg.rollout.pipeline_parallel_size = pp
        placement = ModelParallelComponentPlacement(cfg, create_fake_cluster(2, 8))
        assert RankMapper.get_rollout_instance_to_actor_rank_map(placement) == dict(
            enumerate(senders)
        )


class TestSearchr1DisaggregatedValidation:
    """validate_searchr1_cfg: Megatron and FSDP MA actors may run disaggregated,
    while unsupported training backends are rejected."""

    @staticmethod
    def _make_cfg(training_backend):
        return DictConfig(
            {
                "runner": {"task_type": "reasoning"},
                "cluster": {
                    "num_nodes": 2,
                    "component_placement": {
                        "actor": "0-7",
                        "rollout": "8-15",
                        "reward": "8-15",
                    },
                },
                "actor": {
                    "training_backend": training_backend,
                    "enable_dp_load_balance": True,
                },
                "agentloop": {
                    "is_dynamic_rollout_batch": True,
                    "agentic_tokenizer": "default",
                },
                "algorithm": {"recompute_logprobs": False, "adv_type": "grpo_dynamic"},
                "rollout": {
                    "return_logprobs": True,
                    "sglang": {"tool_call_parser": None},
                },
                "reward": {"reward_type": "searchr1"},
                "critic": {"use_critic_model": False},
                "data": {},
            }
        )

    @pytest.mark.parametrize("backend", ["megatron", "fsdp"])
    def test_supported_backends_allow_disaggregated(self, backend):
        import rlinf.config as cfg_mod

        placement = MagicMock()
        placement.is_collocated = False
        with (
            mock.patch.object(cfg_mod, "Cluster"),
            mock.patch.object(
                cfg_mod, "ModelParallelComponentPlacement", return_value=placement
            ),
        ):
            cfg_mod.validate_searchr1_cfg(self._make_cfg(backend))

    def test_unknown_backend_rejects_disaggregated(self):
        import rlinf.config as cfg_mod

        placement = MagicMock()
        placement.is_collocated = False
        with (
            mock.patch.object(cfg_mod, "Cluster"),
            mock.patch.object(
                cfg_mod, "ModelParallelComponentPlacement", return_value=placement
            ),
        ):
            with pytest.raises(ValueError, match="collocated"):
                cfg_mod.validate_searchr1_cfg(self._make_cfg("unknown_backend"))


class TestSearchr1AsyncPauseModeDefaults:
    """validate_async_agent_cfg: async runs default to pause_mode=retract and
    warn when in_place is selected."""

    @staticmethod
    def _make_cfg(pause_mode):
        cfg = DictConfig(
            {
                "runner": {"task_type": "reasoning", "async_mode": True},
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-3",
                        "rollout": "4-7",
                        "reward": "4-7",
                    },
                },
                "actor": {
                    "training_backend": "megatron",
                    "enable_dp_load_balance": True,
                },
                "agentloop": {
                    "is_dynamic_rollout_batch": True,
                    "agentic_tokenizer": "default",
                    "task_name": "searchr1",
                },
                "algorithm": {
                    "recompute_logprobs": False,
                    "adv_type": "grpo_dynamic",
                    "group_size": 2,
                },
                "rollout": {
                    "return_logprobs": True,
                    "rollout_backend": "sglang",
                    "sglang": {"tool_call_parser": None, "backend_type": "server"},
                    "max_running_requests": 128,
                },
                "reward": {"reward_type": "searchr1"},
                "critic": {"use_critic_model": False},
                "data": {},
            }
        )
        with open_dict(cfg):
            cfg.data.rollout_batch_size = 4
        if pause_mode is not None:
            cfg.rollout.pause_mode = pause_mode
        return cfg

    def _validate(self, cfg):
        import rlinf.config as cfg_mod

        placement = MagicMock()
        placement.is_collocated = False
        placement.is_disaggregated = True
        placement.rollout_num_model_instances = 1
        placement.actor_dp_size = 4
        with (
            mock.patch.object(cfg_mod, "Cluster"),
            mock.patch.object(
                cfg_mod, "ModelParallelComponentPlacement", return_value=placement
            ),
        ):
            return cfg_mod.validate_async_agent_cfg(cfg)

    def test_pause_mode_defaults_to_retract(self):
        cfg = self._validate(self._make_cfg(pause_mode=None))
        assert cfg.rollout.pause_mode == "retract"

    def test_in_place_emits_warning(self, caplog):
        import logging as std_logging

        with caplog.at_level(std_logging.WARNING, logger="root"):
            cfg = self._validate(self._make_cfg(pause_mode="in_place"))
        assert cfg.rollout.pause_mode == "in_place"
        assert any(
            "in_place keeps the prefix cache" in r.message
            for r in caplog.records
            if r.name == "root"
        )


class TestSearchr1AsyncBatchDivisibility:
    """validate_async_agent_cfg: async runs need rollout_batch_size divisible
    by the actor data-parallel size, or per-DP-rank takes leave groups
    behind in rollout_channel."""

    @staticmethod
    def _make_cfg(rollout_batch_size):
        cfg = DictConfig(
            {
                "runner": {"task_type": "reasoning", "async_mode": True},
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-3",
                        "rollout": "4-7",
                        "reward": "4-7",
                    },
                },
                "actor": {
                    "training_backend": "megatron",
                    "enable_dp_load_balance": True,
                },
                "agentloop": {
                    "is_dynamic_rollout_batch": True,
                    "agentic_tokenizer": "default",
                    "task_name": "searchr1",
                },
                "algorithm": {
                    "recompute_logprobs": False,
                    "adv_type": "grpo_dynamic",
                    "group_size": 2,
                },
                "rollout": {
                    "return_logprobs": True,
                    "rollout_backend": "sglang",
                    "sglang": {"tool_call_parser": None, "backend_type": "server"},
                    "max_running_requests": 128,
                },
                "reward": {"reward_type": "searchr1"},
                "critic": {"use_critic_model": False},
                "data": {"rollout_batch_size": rollout_batch_size},
            }
        )
        return cfg

    def _validate(self, cfg, actor_dp_size):
        import rlinf.config as cfg_mod

        placement = MagicMock()
        placement.is_collocated = False
        placement.is_disaggregated = True
        placement.rollout_num_model_instances = 1
        placement.actor_dp_size = actor_dp_size
        with (
            mock.patch.object(cfg_mod, "Cluster"),
            mock.patch.object(
                cfg_mod, "ModelParallelComponentPlacement", return_value=placement
            ),
        ):
            return cfg_mod.validate_async_agent_cfg(cfg)

    def test_indivisible_batch_size_is_rejected(self):
        cfg = self._make_cfg(rollout_batch_size=6)
        with pytest.raises(ValueError, match="divisible"):
            self._validate(cfg, actor_dp_size=4)

    def test_divisible_batch_size_passes(self):
        cfg = self._validate(self._make_cfg(rollout_batch_size=8), actor_dp_size=4)
        assert cfg.data.rollout_batch_size == 8


class TestSearchr1AsyncDiscardConfig:
    """validate_async_agent_cfg: discard-related validation of async runs."""

    @staticmethod
    def _make_cfg(rollout_batch_size=8, algorithm_extra=None, runner_extra=None):
        algorithm = {
            "recompute_logprobs": False,
            "group_size": 2,
            "adv_type": "grpo_dynamic",
        }
        if algorithm_extra:
            algorithm.update(algorithm_extra)
        runner = {"task_type": "reasoning", "async_mode": True}
        if runner_extra:
            runner.update(runner_extra)
        return DictConfig(
            {
                "runner": runner,
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": {
                        "actor": "0-3",
                        "rollout": "4-7",
                        "reward": "4-7",
                    },
                },
                "actor": {
                    "training_backend": "megatron",
                    "enable_dp_load_balance": True,
                },
                "agentloop": {
                    "is_dynamic_rollout_batch": True,
                    "agentic_tokenizer": "default",
                    "task_name": "searchr1",
                },
                "algorithm": algorithm,
                "rollout": {
                    "return_logprobs": True,
                    "rollout_backend": "sglang",
                    "sglang": {"tool_call_parser": None, "backend_type": "server"},
                    "max_running_requests": 128,
                },
                "reward": {"reward_type": "searchr1"},
                "critic": {"use_critic_model": False},
                "data": {"rollout_batch_size": rollout_batch_size},
            }
        )

    def _validate(self, cfg, actor_dp_size=4):
        import rlinf.config as cfg_mod

        placement = MagicMock()
        placement.is_collocated = False
        placement.is_disaggregated = True
        placement.actor_dp_size = actor_dp_size
        placement.rollout_num_model_instances = 1
        with (
            mock.patch.object(cfg_mod, "Cluster"),
            mock.patch.object(
                cfg_mod, "ModelParallelComponentPlacement", return_value=placement
            ),
        ):
            return cfg_mod.validate_async_agent_cfg(cfg)

    def test_drop_limit_defaults_to_ten_batches(self):
        cfg = self._validate(self._make_cfg(rollout_batch_size=8))
        assert cfg.rollout_buffer.max_dropped_groups_per_step == 80

    def test_drop_limit_below_one_is_rejected(self):
        cfg = self._make_cfg(rollout_batch_size=8)
        with open_dict(cfg):
            cfg.rollout_buffer = {"max_dropped_groups_per_step": 0}
        with pytest.raises(ValueError, match="max_dropped_groups_per_step"):
            self._validate(cfg)

    def test_within_group_down_sampling_is_rejected(self):
        cfg = self._make_cfg(
            algorithm_extra={
                "down_sampling": {
                    "do_down_sampling": True,
                    "down_sampling_config": {
                        "reject_equal_reward": False,
                        "down_sample_to_n": 4,
                    },
                }
            }
        )
        with pytest.raises(ValueError, match="reject_equal_reward"):
            self._validate(cfg)

    def test_extra_down_sampling_options_are_rejected(self):
        cfg = self._make_cfg(
            algorithm_extra={
                "down_sampling": {
                    "do_down_sampling": True,
                    "down_sampling_config": {
                        "reject_equal_reward": True,
                        "roc_error_ratio": True,
                    },
                }
            },
            runner_extra={"max_steps": 100},
        )
        with pytest.raises(ValueError, match="roc_error_ratio"):
            self._validate(cfg)

    def test_reject_equal_reward_without_max_steps_is_rejected(self):
        cfg = self._make_cfg(
            algorithm_extra={
                "down_sampling": {
                    "do_down_sampling": True,
                    "down_sampling_config": {"reject_equal_reward": True},
                }
            }
        )
        with pytest.raises(ValueError, match="runner.max_steps"):
            self._validate(cfg)

    def test_reject_equal_reward_with_max_steps_passes(self):
        cfg = self._make_cfg(
            algorithm_extra={
                "down_sampling": {
                    "do_down_sampling": True,
                    "down_sampling_config": {"reject_equal_reward": True},
                }
            },
            runner_extra={"max_steps": 100},
        )
        cfg = self._validate(cfg)
        assert cfg.rollout_buffer.max_dropped_groups_per_step == 80


class TestRolloutModelInstanceLayout:
    """Cross-node rollout layout.

    Single-node configs must keep every layout property at its
    single-node value (degenerate equalities); cross-node layouts are
    exercised with multi-node fake clusters.
    """

    def _make_config(
        self, component_placement, rollout_tp, rollout_pp=1, **rollout_extra
    ):
        # Default to the sglang server backend so cross-node layouts are
        # legal here (backend whitelist); negative tests override via
        # rollout_extra.
        rollout = {
            "rollout_backend": "sglang",
            "sglang": {"backend_type": "server"},
            "tensor_parallel_size": rollout_tp,
            "pipeline_parallel_size": rollout_pp,
        }
        rollout.update(rollout_extra)
        return DictConfig(
            {
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": component_placement,
                },
                "actor": {
                    "model": {
                        "tensor_model_parallel_size": 2,
                        "context_parallel_size": 1,
                        "pipeline_model_parallel_size": 1,
                    }
                },
                "rollout": rollout,
            }
        )

    def test_cross_node_engine_backend_rejected(self):
        # Only the sglang server backend implements the
        # multi-node path; Engine would start tp*pp per process on a
        # single node's visible GPUs and fail deep inside the backend.
        config = self._make_config(
            {"actor,rollout,reward": "0-7"},
            rollout_tp=8,
            sglang={"backend_type": "engine"},
        )
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        with pytest.raises(
            AssertionError, match="only supported by the sglang server backend"
        ):
            ModelParallelComponentPlacement(config, cluster)

    def test_cross_node_vllm_backend_rejected(self):
        # Same whitelist, vLLM side.
        config = self._make_config(
            {"actor,rollout,reward": "0-7"}, rollout_tp=8, rollout_backend="vllm"
        )
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        with pytest.raises(
            AssertionError, match="only supported by the sglang server backend"
        ):
            ModelParallelComponentPlacement(config, cluster)

    def test_cross_node_dp_without_dp_attention_rejected(self):
        # sglang rejects a multi-node instance with dp_size>1 but DP
        # attention disabled only deep inside server startup; placement
        # catches it up front.
        config = self._make_config(
            {"actor,rollout,reward": "0-7"},
            rollout_tp=8,
            sglang={"backend_type": "server", "dp_size": 2},
        )
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        with pytest.raises(AssertionError, match="require DP attention"):
            ModelParallelComponentPlacement(config, cluster)

    def test_cross_node_dp_with_dp_attention_ok(self):
        config = self._make_config(
            {"actor,rollout,reward": "0-7"},
            rollout_tp=8,
            sglang={
                "backend_type": "server",
                "dp_size": 2,
                "enable_dp_attention": True,
            },
        )
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        placement = ModelParallelComponentPlacement(config, cluster)
        assert placement.rollout_nnodes_per_model_instance == 2

    def test_single_node_degenerate_equivalence(self):
        config = self._make_config({"actor,rollout,reward": "0-7"}, rollout_tp=4)
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=8)
        placement = ModelParallelComponentPlacement(config, cluster)

        # Degenerate equalities: with one node per model instance every
        # layout property falls back to its single-node value.
        assert placement.rollout_nnodes_per_model_instance == 1
        assert placement.rollout_gpus_per_process == placement.rollout_tp_size
        assert placement.rollout_num_worker_processes == (
            placement.rollout_num_model_instances
        )
        assert placement.rollout_num_model_instances == 2
        for rank in range(placement.rollout_num_worker_processes):
            assert placement.rollout_model_instance_id(rank) == rank
            assert placement.rollout_node_rank_in_model_instance(rank) == 0
        for mi_id in range(placement.rollout_num_model_instances):
            assert placement.rollout_model_instance_entry_process_rank(mi_id) == mi_id

        rollout_placements = placement.get_strategy("rollout").get_placement(cluster)
        assert len(rollout_placements) == placement.rollout_num_worker_processes
        # local_world_size counts processes on the node, not GPUs; the
        # GPUs-per-process check is on visible_accelerators.
        assert all(len(p.visible_accelerators) == 4 for p in rollout_placements)
        assert all(p.local_world_size == 2 for p in rollout_placements)

    def test_cross_node_two_processes_per_instance(self):
        # 4 nodes x 8 GPUs, rollout tp=16: each instance spans 2 nodes,
        # 2 instances in total => 4 rollout worker processes, 1 per node.
        config = self._make_config({"actor,rollout,reward": "0-31"}, rollout_tp=16)
        cluster = create_fake_cluster(num_nodes=4, accelerators_per_node=8)
        placement = ModelParallelComponentPlacement(config, cluster)

        assert placement.rollout_gpus_per_node == 8
        assert placement.rollout_nnodes_per_model_instance == 2
        assert placement.rollout_gpus_per_process == 8
        assert placement.rollout_num_model_instances == 2
        assert placement.rollout_num_worker_processes == 4
        assert placement.rollout_model_instance_id(2) == 1
        assert placement.rollout_node_rank_in_model_instance(2) == 0
        assert placement.rollout_node_rank_in_model_instance(3) == 1
        assert placement.rollout_model_instance_entry_process_rank(1) == 2

        rollout_placements = placement.get_strategy("rollout").get_placement(cluster)
        assert len(rollout_placements) == 4
        assert all(len(p.visible_accelerators) == 8 for p in rollout_placements)
        assert all(p.local_world_size == 1 for p in rollout_placements)

    def test_two_nodes_single_instance(self):
        # Two 4-GPU nodes: tp=8 rollout => one instance, 2 processes.
        config = self._make_config({"actor,rollout,reward": "0-7"}, rollout_tp=8)
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        placement = ModelParallelComponentPlacement(config, cluster)

        assert placement.rollout_gpus_per_node == 4
        assert placement.rollout_nnodes_per_model_instance == 2
        assert placement.rollout_gpus_per_process == 4
        assert placement.rollout_num_model_instances == 1
        assert placement.rollout_num_worker_processes == 2
        assert placement.rollout_model_instance_id(1) == 0
        assert placement.rollout_node_rank_in_model_instance(1) == 1
        assert placement.rollout_model_instance_entry_process_rank(0) == 0

        rollout_placements = placement.get_strategy("rollout").get_placement(cluster)
        assert len(rollout_placements) == 2
        assert all(len(p.visible_accelerators) == 4 for p in rollout_placements)
        # One rollout process per node, so each is alone on its node.
        assert all(p.local_world_size == 1 for p in rollout_placements)

    def test_discontinuous_rollout_uses_flexible_placement(self):
        # Disaggregated rollout may be discontinuous: actor
        # 0-1, rollout 2-3,6-7 across two 4-GPU nodes
        # => one tp=4 instance, 2 processes, one per node.
        config = self._make_config(
            {"actor": "0-1", "rollout": "2-3,6-7", "reward": "4"},
            rollout_tp=4,
        )
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)
        placement = ModelParallelComponentPlacement(config, cluster)

        assert placement.rollout_gpus_per_node == 2
        assert placement.rollout_nnodes_per_model_instance == 2
        assert placement.rollout_gpus_per_process == 2
        assert placement.rollout_num_model_instances == 1
        assert placement.rollout_num_worker_processes == 2
        assert placement.rollout_model_instance_id(1) == 0
        assert placement.rollout_node_rank_in_model_instance(1) == 1

        rollout_placements = placement.get_strategy("rollout").get_placement(cluster)
        # visible_accelerators are node-local ids, so both nodes hand the
        # process its local GPUs 2 and 3.
        assert [p.visible_accelerators for p in rollout_placements] == [
            ["2", "3"],
            ["2", "3"],
        ]
        assert all(p.local_world_size == 1 for p in rollout_placements)

    def test_cross_node_unequal_node_share_raises(self):
        # 3 nodes x 8 GPUs; rollout 4-19 puts 4 GPUs on node 0 and 8 on the
        # others => unequal per-node share rejected at placement time.
        config = self._make_config(
            {
                "actor": "0-3",
                "rollout": "4-19",
                "reward": "4-19",
            },
            rollout_tp=16,
        )
        cluster = create_fake_cluster(num_nodes=3, accelerators_per_node=8)

        with pytest.raises(AssertionError, match="equal GPU share"):
            ModelParallelComponentPlacement(config, cluster)

    def test_discontinuous_rollout_unequal_node_share_raises(self):
        # Discontinuous rollout 2-3,5-7 across two 4-GPU nodes:
        # node 0 carries 2 rollout GPUs, node 1 carries 3.
        config = self._make_config(
            {"actor": "0-1", "rollout": "2-3,5-7", "reward": "4"},
            rollout_tp=4,
        )
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=4)

        with pytest.raises(AssertionError, match="equal GPU share"):
            ModelParallelComponentPlacement(config, cluster)

    def test_cross_node_tp_pp_not_divisible_raises(self):
        # 2 nodes x 6 GPUs; per-node share 6 does not divide tp*pp=8, so
        # sglang's equal per-node TP split is impossible.
        config = self._make_config({"actor,rollout,reward": "0-11"}, rollout_tp=8)
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=6)

        with pytest.raises(AssertionError, match="divisible by the per-node GPU share"):
            ModelParallelComponentPlacement(config, cluster)

    def test_cross_node_total_gpu_count_not_divisible_raises(self):
        # 3 nodes x 8 GPUs with rollout 0-23 and tp*pp=16: equal shares of
        # 8 are legal, but the total 24 is not a multiple of 16, so some
        # instance would end up with a partial GPU set.
        config = self._make_config({"actor,rollout,reward": "0-23"}, rollout_tp=16)
        cluster = create_fake_cluster(num_nodes=3, accelerators_per_node=8)

        with pytest.raises(
            AssertionError,
            match="Rollout GPU count \\(24\\).*tp\\*pp \\(16\\).*\\[8, 8, 8\\]",
        ):
            ModelParallelComponentPlacement(config, cluster)

    def test_unequal_node_share_single_node_instances_ok(self):
        # Shares 2 and 8 with tp=2: every share is a multiple of tp*pp, so
        # 5 single-node instances and no equal-share requirement.
        config = self._make_config(
            {"actor": "0-5", "rollout": "6-15", "reward": "6-15"},
            rollout_tp=2,
        )
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=8)
        placement = ModelParallelComponentPlacement(config, cluster)

        assert placement.rollout_nnodes_per_model_instance == 1
        assert placement.rollout_num_model_instances == 5
        assert placement.rollout_num_worker_processes == 5
        assert placement.rollout_gpus_per_process == 2
        for rank in range(5):
            assert placement.rollout_model_instance_id(rank) == rank
            assert placement.rollout_node_rank_in_model_instance(rank) == 0
            assert placement.rollout_model_instance_entry_process_rank(rank) == rank

        # gpus_per_node is undefined when instances do not span nodes.
        with pytest.raises(RuntimeError, match="only defined"):
            placement.rollout_gpus_per_node

        # Packed over the contiguous 6-15 interval, 2 GPUs per process: 5
        # processes, the first on node 0 (local GPUs 6-7), the rest on
        # node 1 (local GPUs 0-7). visible_accelerators are node-local ids.
        rollout_placements = placement.get_strategy("rollout").get_placement(cluster)
        assert len(rollout_placements) == 5
        assert [p.visible_accelerators for p in rollout_placements] == [
            ["6", "7"],
            ["0", "1"],
            ["2", "3"],
            ["4", "5"],
            ["6", "7"],
        ]
        assert [p.cluster_node_rank for p in rollout_placements] == [0, 1, 1, 1, 1]

    def test_unequal_share_not_multiple_of_tp_pp_raises(self):
        # Shares 4 and 6 with tp=4: neither all multiples of tp*pp nor
        # equal, so the error must name both fixes.
        config = self._make_config({"actor,rollout,reward": "4-13"}, rollout_tp=4)
        cluster = create_fake_cluster(num_nodes=2, accelerators_per_node=8)

        with pytest.raises(AssertionError, match="whole multiple"):
            ModelParallelComponentPlacement(config, cluster)

    def test_actor_weight_dst_address_cross_node(self):
        # Send addresses use the entry process rank, not the instance id.
        # 4 nodes of 2 GPUs, rollout 0-7, tp=4: entries 0 and 2.
        from rlinf.workers.rollout.utils import (
            CollocateRankMapper,
            instance_ids_to_entry_process_ranks,
        )

        config = self._make_config({"actor,rollout,reward": "0-7"}, rollout_tp=4)
        cluster = create_fake_cluster(num_nodes=4, accelerators_per_node=2)
        placement = ModelParallelComponentPlacement(config, cluster)

        assert placement.rollout_nnodes_per_model_instance == 2
        assert placement.rollout_num_model_instances == 2

        rank_map = CollocateRankMapper.get_actor_rank_to_rollout_rank_map(
            actor_tp_size=4,
            actor_pp_size=1,
            actor_world_size=8,
            rollout_tp_size=4,
            rollout_world_size=8,
        )
        for raw_dst in rank_map.values():
            dst = instance_ids_to_entry_process_ranks(raw_dst, placement)
            engine_id, rank_in_engine = raw_dst
            # Scheduler child workers of instance i register under
            # [i * nnodes, tp_rank]: entry rank 0 for instance 0, rank 2
            # for instance 1.
            expected = (
                placement.rollout_model_instance_entry_process_rank(engine_id),
                rank_in_engine,
            )
            assert dst == expected
            assert dst[0] == engine_id * 2

        # Disaggregated list form converts element-wise.
        assert instance_ids_to_entry_process_ranks([(1, 3), (0, 2)], placement) == [
            (2, 3),
            (0, 2),
        ]

    def test_actor_weight_dst_address_single_node_degenerates(self):
        # Single-node: entry process rank == instance id, so the conversion
        # is the identity (degenerate case).
        from rlinf.workers.rollout.utils import instance_ids_to_entry_process_ranks

        config = self._make_config({"actor,rollout,reward": "0-7"}, rollout_tp=4)
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=8)
        placement = ModelParallelComponentPlacement(config, cluster)

        assert placement.rollout_nnodes_per_model_instance == 1
        assert instance_ids_to_entry_process_ranks((1, 2), placement) == (1, 2)
        assert instance_ids_to_entry_process_ranks([(0, 0), (1, 3)], placement) == [
            (0, 0),
            (1, 3),
        ]


class TestHeteroMultiNodeGroupPlacement:
    def test_flexible_placement_across_hetero_node_groups(self):
        # Fake cluster with one node exposing both GPU and Franka hardware plus per-group env/interpreter.
        nodes = [
            NodeInfo(
                node_labels=[],
                node_rank=0,
                ray_id="ray-node-0",
                node_ip="10.0.0.1",
                num_cpus=32,
                python_interpreter_path="/usr/bin/python3",
                default_env_vars={},
                env_vars={},
                hardware_resources=[
                    HardwareResource(
                        type=Accelerator.HW_TYPE,
                        infos=[
                            HardwareInfo(type=Accelerator.HW_TYPE, model="GPU:MockGPU")
                        ],
                    ),
                    HardwareResource(
                        type="Franka",
                        infos=[HardwareInfo(type="Franka", model="Franka")],
                    ),
                ],
            )
        ]

        gpu_group = NodeGroupInfo(
            label="gpu",
            nodes=nodes,
            env_configs=[
                NodeGroupEnvConfig(
                    node_ranks=[0],
                    env_vars=OmegaConf.create([{"GPU_ENV": "1"}]),
                    python_interpreter_path="/opt/gpu/python",
                )
            ],
        )
        franka_group = NodeGroupInfo(
            label="franka",
            nodes=nodes,
            hardware_type="Franka",
            env_configs=[
                NodeGroupEnvConfig(
                    node_ranks=[0],
                    env_vars=OmegaConf.create([{"FRANKA_ENV": "1"}]),
                    python_interpreter_path="/opt/franka/python",
                )
            ],
        )
        node_groups = {
            gpu_group.label: gpu_group,
            franka_group.label: franka_group,
            NodeGroupInfo.DEFAULT_GROUP_LABEL: NodeGroupInfo(
                label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=nodes
            ),
        }
        cluster = FakeCluster(nodes, node_groups)

        strategy = FlexiblePlacementStrategy(
            hardware_ranks_list=[[0], [1]],
            node_group_label=["gpu", "franka"],
        )
        placements = strategy.get_placement(cluster, isolate_accelerator=True)

        assert len(placements) == 2
        gpu_placement, franka_placement = placements

        assert gpu_placement.node_group_label == "gpu"
        assert gpu_placement.local_hardware_ranks == [0]
        assert gpu_placement.visible_accelerators == ["0"]

        assert franka_placement.node_group_label == "franka"
        assert franka_placement.local_hardware_ranks == [0]
        assert franka_placement.visible_accelerators == ["0"]

        assert gpu_group.get_node_env_vars(0) == {"GPU_ENV": "1"}
        assert franka_group.get_node_env_vars(0) == {"FRANKA_ENV": "1"}
        assert gpu_group.get_node_python_interpreter_path(0) == "/opt/gpu/python"
        assert franka_group.get_node_python_interpreter_path(0) == "/opt/franka/python"

    def test_packed_placement_across_hetero_node_groups(self):
        nodes = [
            NodeInfo(
                node_labels=[],
                node_rank=0,
                ray_id="ray-node-0",
                node_ip="10.0.0.1",
                num_cpus=32,
                python_interpreter_path="/usr/bin/python3",
                default_env_vars={},
                env_vars={},
                hardware_resources=[
                    HardwareResource(
                        type=Accelerator.HW_TYPE,
                        infos=[
                            HardwareInfo(type=Accelerator.HW_TYPE, model="GPU:MockGPU")
                        ],
                    ),
                    HardwareResource(
                        type="Franka",
                        infos=[HardwareInfo(type="Franka", model="Franka")],
                    ),
                ],
            )
        ]

        gpu_group = NodeGroupInfo(
            label="gpu",
            nodes=nodes,
            env_configs=[
                NodeGroupEnvConfig(
                    node_ranks=[0],
                    env_vars=OmegaConf.create([{"GPU_ENV": "1"}]),
                    python_interpreter_path="/opt/gpu/python",
                )
            ],
        )
        franka_group = NodeGroupInfo(
            label="franka",
            nodes=nodes,
            hardware_type="Franka",
            env_configs=[
                NodeGroupEnvConfig(
                    node_ranks=[0],
                    env_vars=OmegaConf.create([{"FRANKA_ENV": "1"}]),
                    python_interpreter_path="/opt/franka/python",
                )
            ],
        )
        node_groups = {
            gpu_group.label: gpu_group,
            franka_group.label: franka_group,
            NodeGroupInfo.DEFAULT_GROUP_LABEL: NodeGroupInfo(
                label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=nodes
            ),
        }
        cluster = FakeCluster(nodes, node_groups)

        strategy = PackedPlacementStrategy(
            start_hardware_rank=0, end_hardware_rank=1, node_group=["gpu", "franka"]
        )
        placements = strategy.get_placement(cluster, isolate_accelerator=True)
        assert len(placements) == 2
        p0, p1 = placements

        assert p0.node_group_label == "gpu"
        assert p0.local_hardware_ranks == [0]
        assert p0.visible_accelerators == ["0"]

        assert p1.node_group_label == "franka"
        assert p1.local_hardware_ranks == [0]
        # Franka is non-accelerator; visible accelerators remain the node's GPUs
        assert p1.visible_accelerators == ["0"]

        assert gpu_group.get_node_env_vars(0) == {"GPU_ENV": "1"}
        assert franka_group.get_node_env_vars(0) == {"FRANKA_ENV": "1"}
        assert gpu_group.get_node_python_interpreter_path(0) == "/opt/gpu/python"
        assert franka_group.get_node_python_interpreter_path(0) == "/opt/franka/python"

    def test_node_placement_multi_node_groups(self):
        nodes = [
            _make_node_info(0, 1),
            _make_node_info(1, 2),
        ]
        group_a = NodeGroupInfo(
            label="a",
            nodes=[nodes[0]],
            env_configs=[
                NodeGroupEnvConfig(
                    node_ranks=[0],
                    env_vars=OmegaConf.create([{"A_ENV": "1"}]),
                    python_interpreter_path="/opt/a/python",
                )
            ],
        )
        group_b = NodeGroupInfo(
            label="b",
            nodes=[nodes[1]],
            env_configs=[
                NodeGroupEnvConfig(
                    node_ranks=[1],
                    env_vars=OmegaConf.create([{"B_ENV": "1"}]),
                    python_interpreter_path="/opt/b/python",
                )
            ],
        )
        node_groups = {
            group_a.label: group_a,
            group_b.label: group_b,
            NodeGroupInfo.DEFAULT_GROUP_LABEL: NodeGroupInfo(
                label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=nodes
            ),
        }
        cluster = FakeCluster(nodes, node_groups)

        strategy = NodePlacementStrategy([0, 1], node_group_label=["a", "b"])
        placements = strategy.get_placement(cluster, isolate_accelerator=False)
        assert len(placements) == 2
        p0, p1 = placements
        assert p0.node_group_label == "a"
        assert p0.cluster_node_rank == 0
        assert p0.visible_accelerators == ["0"]

        assert p1.node_group_label == "b"
        assert p1.cluster_node_rank == 1
        assert p1.visible_accelerators == ["0", "1"]

        assert group_a.get_node_env_vars(0) == {"A_ENV": "1"}
        assert group_b.get_node_env_vars(1) == {"B_ENV": "1"}
        assert group_a.get_node_python_interpreter_path(0) == "/opt/a/python"
        assert group_b.get_node_python_interpreter_path(1) == "/opt/b/python"

    def test_same_node_different_node_groups_env_and_interpreter_isolated(self):
        nodes = [
            NodeInfo(
                node_labels=[],
                node_rank=0,
                ray_id="ray-node-0",
                node_ip="10.0.0.1",
                num_cpus=32,
                python_interpreter_path="/usr/bin/python3",
                default_env_vars={},
                env_vars={},
                hardware_resources=[
                    HardwareResource(
                        type=Accelerator.HW_TYPE,
                        infos=[
                            HardwareInfo(
                                type=Accelerator.HW_TYPE, model="NV_GPU:MockGPU"
                            )
                        ],
                    ),
                    HardwareResource(
                        type="Franka",
                        infos=[HardwareInfo(type="Franka", model="Franka")],
                    ),
                ],
            )
        ]

        gpu_group = NodeGroupInfo(
            label="gpu",
            nodes=nodes,
            env_configs=[
                NodeGroupEnvConfig(
                    node_ranks=[0],
                    env_vars=OmegaConf.create([{"GPU_ENV": "1"}]),
                    python_interpreter_path="/opt/gpu/python",
                )
            ],
        )
        franka_group = NodeGroupInfo(
            label="franka",
            nodes=nodes,
            hardware_type="Franka",
            env_configs=[
                NodeGroupEnvConfig(
                    node_ranks=[0],
                    env_vars=OmegaConf.create([{"FRANKA_ENV": "1"}]),
                    python_interpreter_path="/opt/franka/python",
                )
            ],
        )
        node_groups = {
            gpu_group.label: gpu_group,
            franka_group.label: franka_group,
            NodeGroupInfo.DEFAULT_GROUP_LABEL: NodeGroupInfo(
                label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=nodes
            ),
        }
        cluster = FakeCluster(nodes, node_groups)

        strategy = FlexiblePlacementStrategy(
            hardware_ranks_list=[[0], [1]],
            node_group_label=["gpu", "franka"],
        )
        placements = strategy.get_placement(cluster, isolate_accelerator=True)
        assert len(placements) == 2
        assert placements[0].node_group_label == "gpu"
        assert placements[1].node_group_label == "franka"

        assert gpu_group.get_node_env_vars(0) == {"GPU_ENV": "1"}
        assert franka_group.get_node_env_vars(0) == {"FRANKA_ENV": "1"}
        assert gpu_group.get_node_python_interpreter_path(0) == "/opt/gpu/python"
        assert franka_group.get_node_python_interpreter_path(0) == "/opt/franka/python"

    def test_single_process_mixed_node_groups_raises(self):
        # One process cannot span different hardware/node groups
        nodes = [
            NodeInfo(
                node_labels=[],
                node_rank=0,
                ray_id="ray-node-0",
                node_ip="10.0.0.1",
                num_cpus=32,
                python_interpreter_path="/usr/bin/python3",
                default_env_vars={},
                env_vars={},
                hardware_resources=[
                    HardwareResource(
                        type=Accelerator.HW_TYPE,
                        infos=[
                            HardwareInfo(
                                type=Accelerator.HW_TYPE, model="NV_GPU:MockGPU"
                            )
                        ],
                    ),
                    HardwareResource(
                        type="Franka",
                        infos=[HardwareInfo(type="Franka", model="Franka")],
                    ),
                ],
            )
        ]
        node_groups = {
            "gpu": NodeGroupInfo(label="gpu", nodes=nodes),
            "franka": NodeGroupInfo(
                label="franka", nodes=nodes, hardware_type="Franka"
            ),
            NodeGroupInfo.DEFAULT_GROUP_LABEL: NodeGroupInfo(
                label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=nodes
            ),
        }
        cluster = FakeCluster(nodes, node_groups)

        strategy = FlexiblePlacementStrategy(
            hardware_ranks_list=[[0, 1]],
            node_group_label=["gpu", "franka"],
        )
        with pytest.raises(AssertionError):
            strategy.get_placement(cluster, isolate_accelerator=True)


if __name__ == "__main__":
    pytest.main(["-v", __file__])


def get_mock_config_reasoning():
    mock_cfg = MagicMock()
    mock_cfg.runner.task_type = "reasoning"

    # get_workflow_graph
    mock_cfg.algorithm.recompute_logprobs = True

    # Batch size
    mock_cfg.algorithm.group_size = 16
    mock_cfg.algorithm.n_minibatches = 4
    mock_cfg.data.rollout_batch_size = 512
    mock_cfg.runner.seq_length = 28 * 1024

    # Rollout config
    mock_cfg.rollout.max_running_requests = 128
    mock_cfg.rollout.gpu_memory_utilization = 0.55

    # Profile data
    mock_cfg.profile_data.actor_cost = 101
    mock_cfg.profile_data.rollout_cost = 224
    mock_cfg.profile_data.inference_cost = 10

    # Model size
    mock_component_placement = MagicMock()
    mock_component_placement._cluster_num_gpus = 16 * 8
    mock_component_placement._components = [
        "actor",
        "rollout",
        "inference",
    ]
    world_size = 16 * 8
    mock_component_placement.actor_dp_size = world_size // 2
    mock_component_placement.actor_world_size = world_size
    mock_component_placement.rollout_num_model_instances = world_size
    mock_component_placement.rollout_world_size = world_size
    mock_component_placement.inference_dp_size = world_size // 2
    mock_component_placement.inference_world_size = world_size

    # cluster
    mock_cluster = MagicMock()
    mock_cluster.num_accelerators = 16 * 8

    return mock_cfg, mock_component_placement, mock_cluster


def get_mock_config_embodiment(env_type: str):
    mock_cfg = MagicMock()
    mock_cfg.runner.task_type = "embodied"

    mock_cfg.data.rollout_batch_size = 1024
    if env_type == "libero":
        mock_cfg.data.env_num = 64
        mock_cfg.profile_data.env_profile_data = {
            4: 0.61,
            8: 1.23,
            16: 2.46,
            32: 4.66,
            64: 18.5,
        }
        mock_cfg.profile_data.rollout_profile_data = {
            4: 0.6,
            8: 1.01,
            16: 2.12,
            32: 3.72,
            64: 15.3,
        }
    elif env_type == "maniskill":
        mock_cfg.data.env_num = 40
        mock_cfg.profile_data.env_profile_data = {
            10: 0.8,
            20: 0.8,
            30: 0.85,
            40: 0.85,
        }
        mock_cfg.profile_data.rollout_profile_data = {
            10: 0.4,
            20: 0.6,
            30: 0.85,
            40: 1.15,
        }

    # Model size
    mock_component_placement = MagicMock()
    mock_component_placement._components = ["env", "rollout", "actor"]
    mock_component_placement.get_world_size.side_effect = lambda component: {
        "env": 4,
        "rollout": 4,
        "actor": 4,
    }[component]
    mock_cfg.algorithm.group_size = 1
    mock_cfg.profile_data.actor_cost = 100

    # cluster
    mock_cluster = MagicMock()
    mock_cluster.num_accelerators = 4

    return mock_cfg, mock_component_placement, mock_cluster


init_global_config(*get_mock_config_reasoning())


class TestNode:
    """Tests for node class."""

    def test_node_creation(self):
        """Test basic node creation and methods."""
        actor_node = MegatronNode("actor")
        inference_node = MegatronNode("inference")
        rollout_node = RolloutNode()

        assert actor_node.role == "actor"
        assert inference_node.role == "inference"
        assert rollout_node.role == "rollout"

    def test_node_validation(self):
        """Test node validation."""
        valid_gpu_nums = [1, 2, 4, 8]
        actor_node = MegatronNode(role="actor", valid_gpu_nums=valid_gpu_nums)

        for gpu_num in range(10):
            if gpu_num in valid_gpu_nums:
                assert actor_node._validate_gpu_num(gpu_num)
            else:
                assert not actor_node._validate_gpu_num(gpu_num)


class TestWorkflow:
    """Tests for the Workflow class."""

    _name_to_node_dict = {
        "rollout": RolloutNode(),
        "inference": MegatronNode("inference"),
        "actor": MegatronNode("actor"),
    }

    def get_node(self, name: str) -> ComponentNode:
        return self._name_to_node_dict[name]

    def test_workflow_graph(self):
        """Test workflow creation and basic properties."""
        cfg = MagicMock()
        cfg.runner.task_type = "reasoning"
        cfg.algorithm.recompute_logprobs = True
        workflow_graph = get_workflow_graph(cfg)
        assert workflow_graph == {
            "rollout": ["inference"],
            "inference": ["actor"],
            "actor": [],
        }

        cfg.algorithm.recompute_logprobs = False
        workflow_graph = get_workflow_graph(cfg)
        assert workflow_graph == {
            "rollout": ["actor"],
            "actor": [],
        }

    def test_workflow_creation(self):
        """Test workflow creation."""
        graph = {
            "rollout": ["inference"],
            "inference": ["actor"],
            "actor": [],
        }

        workflow_graph = {}
        for node, neighbors in graph.items():
            workflow_graph[self.get_node(node)] = [
                self.get_node(neighbor) for neighbor in neighbors
            ]
        workflow = Workflow(workflow_graph)
        assert set(workflow.nodes) == {
            self.get_node("rollout"),
            self.get_node("inference"),
            self.get_node("actor"),
        }
        assert workflow.topological_order == [
            self.get_node("rollout"),
            self.get_node("inference"),
            self.get_node("actor"),
        ]

    def test_traverse_st_cuts(self):
        """Test traverse st cuts of workflow."""
        graph = {
            "rollout": ["inference"],
            "inference": ["actor"],
            "actor": [],
        }
        workflow = Workflow(graph)
        cuts = traverse_st_cuts(workflow)
        assert len(cuts) == 2
        assert cuts[0][0].is_node() and cuts[0][0].nodes[0] == "rollout"
        assert cuts[1][1].is_node() and cuts[1][1].nodes[0] == "actor"

        cuts = traverse_st_cuts(cuts[0][1])
        assert len(cuts) == 1
        assert cuts[0][0].is_node() and cuts[0][0].nodes[0] == "inference"
        assert cuts[0][1].is_node() and cuts[0][1].nodes[0] == "actor"

    def test_compress_sccs(self):
        """Test SCC compression."""
        graph = {
            self.get_node("inference"): [self.get_node("rollout")],
            self.get_node("rollout"): [
                self.get_node("inference"),
                self.get_node("actor"),
            ],
            self.get_node("actor"): [],
        }
        workflow = Workflow(graph)
        compressed_workflow = workflow.compress_sccs()

        assert len(workflow.nodes) == 3 and len(compressed_workflow.nodes) == 2

        topological_order = compressed_workflow.topological_order
        assert isinstance(topological_order[0], SccNode)
        assert topological_order[0].role in [
            "inference - rollout",
            "rollout - inference",
        ]


class TestAutoPlacementWorkerForReasoning:
    """Tests for the SchedulerTask class."""

    def test_auto_placement_worker(self):
        """Test SchedulerTask initialization."""
        # Create a mock config
        mock_cfg, mock_component_placement, mock_cluster = get_mock_config_reasoning()

        graph = {
            "rollout": ["inference"],
            "inference": ["actor"],
            "actor": [],
        }

        init_global_config(mock_cfg, mock_component_placement, mock_cluster)

        auto_placement_worker = AutoPlacementWorker(
            mock_cfg, mock_component_placement, graph
        )
        res = auto_placement_worker.run()
        assert isinstance(res, ScheduleResult)
        assert res.total_gpu_num == mock_cluster.num_accelerators
        assert res.mode == ScheduleMode.DISAGGREGATED

        assert len(res.placement[auto_placement_worker.get_node("rollout")]) == 80, (
            f"{res.placement_str}"
        )
        assert len(res.placement[auto_placement_worker.get_node("inference")]) == 16, (
            f"{res}"
        )
        assert len(res.placement[auto_placement_worker.get_node("actor")]) == 32


class TestAutoPlacementWorkerForEmbodiment:
    """Tests for the SchedulerTask class."""

    def test_libero_embodiment(self):
        """Test SchedulerTask initialization."""
        # Create a mock config
        mock_cfg, mock_component_placement, mock_cluster = get_mock_config_embodiment(
            env_type="libero"
        )

        init_global_config(mock_cfg, mock_component_placement, mock_cluster)

        graph = {
            "env": ["env_rollout"],
            "env_rollout": ["actor"],
            "actor": [],
        }

        auto_placement_worker = AutoPlacementWorker(
            mock_cfg, mock_component_placement, graph
        )
        res = auto_placement_worker.run()
        assert res.total_gpu_num == mock_cluster.num_accelerators
        assert isinstance(res, ScheduleResult)
        assert res.mode == ScheduleMode.COLLOCATED

    def test_maniskill_embodiment(self):
        mock_cfg, mock_component_placement, mock_cluster = get_mock_config_embodiment(
            env_type="maniskill"
        )

        init_global_config(mock_cfg, mock_component_placement, mock_cluster)

        graph = {
            "env": ["env_rollout"],
            "env_rollout": ["actor"],
            "actor": [],
        }
        auto_placement_worker = AutoPlacementWorker(
            mock_cfg, mock_component_placement, graph
        )
        res = auto_placement_worker.run()
        assert res.total_gpu_num == mock_cluster.num_accelerators
        assert res.placement[auto_placement_worker.get_node("actor")] == range(4)
        assert res.placement[auto_placement_worker.get_node("env")] == range(0, 1)
        assert res.placement[auto_placement_worker.get_node("env_rollout")] == range(
            1, 4
        )


if __name__ == "__main__":
    pytest.main(["-v", __file__])


class TestSearchr1AsyncAdmissionCfg:
    """validate_async_agent_cfg: async admission config (disaggregated
    placement, rollout_buffer, agentloop.task_name) and the rejection of
    algorithm.staleness_threshold."""

    @staticmethod
    def _make_cfg(**overrides):
        cfg = DictConfig(
            {
                "runner": {"task_type": "reasoning", "async_mode": True},
                "cluster": {
                    "num_nodes": 1,
                    "component_placement": "0-1",
                },
                "actor": {
                    "training_backend": "megatron",
                    "enable_dp_load_balance": True,
                },
                "agentloop": {
                    "is_dynamic_rollout_batch": True,
                    "agentic_tokenizer": "default",
                    "task_name": "searchr1",
                },
                "algorithm": {
                    "recompute_logprobs": False,
                    "adv_type": "grpo_dynamic",
                    "group_size": 4,
                },
                "rollout": {
                    "return_logprobs": True,
                    "rollout_backend": "sglang",
                    "sglang": {"tool_call_parser": None, "backend_type": "server"},
                    "max_running_requests": 128,
                    "pause_mode": "retract",
                },
                "reward": {"reward_type": "searchr1"},
                "critic": {"use_critic_model": False},
                "data": {"rollout_batch_size": 64},
            }
        )
        with open_dict(cfg):
            for path, value in overrides.items():
                keys = path.split(".")
                node = cfg
                for key in keys[:-1]:
                    if node.get(key, None) is None:
                        node[key] = {}
                    node = node[key]
                node[keys[-1]] = value
        return cfg

    @staticmethod
    def _validate(cfg):
        import rlinf.config as cfg_mod

        placement = MagicMock()
        placement.is_collocated = False
        placement.is_disaggregated = True
        placement.actor_dp_size = 4
        placement.rollout_num_model_instances = 2
        with (
            mock.patch.object(cfg_mod, "Cluster"),
            mock.patch.object(
                cfg_mod, "ModelParallelComponentPlacement", return_value=placement
            ),
        ):
            return cfg_mod.validate_async_agent_cfg(cfg)

    def test_collocated_placement_is_rejected(self):
        """Async training requires the actor and rollout on separate GPUs."""
        import rlinf.config as cfg_mod

        placement = MagicMock()
        placement.is_collocated = True
        placement.is_disaggregated = False
        placement.placement_mode = PlacementMode.COLLOCATED
        with (
            mock.patch.object(cfg_mod, "Cluster"),
            mock.patch.object(
                cfg_mod, "ModelParallelComponentPlacement", return_value=placement
            ),
        ):
            with pytest.raises(ValueError, match="disaggregated placement.*COLLOCATED"):
                cfg_mod.validate_async_agent_cfg(self._make_cfg())

    def test_non_searchr1_async_task_fills_rollout_buffer_defaults(self):
        """Generic async validation runs regardless of reward.reward_type."""
        cfg = self._make_cfg(
            **{
                "reward.reward_type": "custom_agent",
                "agentloop.task_name": "custom_agent",
                "actor.training_backend": "fsdp",
            }
        )
        cfg = self._validate(cfg)
        assert cfg.rollout_buffer.max_inflight_groups == 77
        assert cfg.rollout_buffer.max_buffered_groups == 128
        assert cfg.rollout_buffer.max_dropped_groups_per_step == 640

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("rollout.sglang.backend_type", "engine"),
            ("rollout.rollout_backend", "vllm"),
        ],
    )
    def test_engine_backends_are_rejected(self, key, value):
        """An async runner needs a server to pause and resume generation."""
        with pytest.raises(ValueError, match="requires an SGLang or vLLM server"):
            self._validate(self._make_cfg(**{key: value}))

    @classmethod
    def _vllm_config(cls):
        cfg = cls._make_cfg(
            **{
                "cluster.component_placement": {"actor,rollout,reward": "0-1"},
                "actor.training_backend": "fsdp",
                "actor.model": {},
                "rollout.model": {"model_type": "qwen2.5", "model_path": "/model"},
                "rollout.rollout_backend": "vllm",
                "rollout.vllm": {"backend_type": "server"},
                "algorithm.kl_beta": 0.0,
                "algorithm.sampling_params": {"do_sample": True, "temperature": 1.0},
                "session_server.enable": True,
            }
        )
        del cfg.rollout.sglang
        del cfg.rollout.pause_mode
        return cfg

    @staticmethod
    def _validate_vllm(cfg):
        import rlinf.config as cfg_mod

        cluster = create_fake_cluster(
            num_nodes=cfg.cluster.num_nodes, accelerators_per_node=4
        )
        with mock.patch.object(cfg_mod, "Cluster", return_value=cluster):
            cfg_mod.validate_rollout_cfg(cfg.rollout, cfg.algorithm, cfg.actor)
            cfg_mod.validate_async_agent_cfg(cfg)
            cfg_mod.validate_session_server_cfg(cfg)

    def test_vllm_server_uses_colocated_workers_without_router(self):
        from rlinf.workers.rollout.session_server.server_worker import (
            SessionServerWorker,
        )
        from rlinf.workers.rollout.utils import (
            get_rollout_backend_worker,
            launch_session_server,
        )
        from rlinf.workers.rollout.vllm.server_worker import VLLMServerWorker

        cfg = self._vllm_config()
        self._validate_vllm(cfg)
        assert cfg.rollout.pause_mode == "retract"
        assert "router" not in cfg.rollout
        assert get_rollout_backend_worker(cfg) is VLLMServerWorker
        cluster = create_fake_cluster(num_nodes=1, accelerators_per_node=2)
        placement = ModelParallelComponentPlacement(cfg, cluster)
        with mock.patch.object(SessionServerWorker, "create_group") as create:
            session, router = launch_session_server(
                cfg, cluster, placement.get_strategy("rollout")
            )
        assert router is None
        assert session is create.return_value.launch.return_value
        strategy = create.return_value.launch.call_args.kwargs["placement_strategy"]
        assert isinstance(strategy, NodePlacementStrategy)
        assert len(strategy.get_placement(cluster)) == 1

    @pytest.mark.parametrize(
        ("key", "value", "error"),
        [
            ("cluster.num_nodes", 2, "one node"),
            ("rollout.tensor_parallel_size", 2, "one server per actor rank"),
            ("rollout.pause_mode", "drain", "pause_mode"),
            ("rollout.vllm.backend_type", "unknown", "backend_type"),
            ("actor.training_backend", "megatron", "fsdp"),
            ("algorithm.kl_beta", 0.001, "kl_beta=0.*reference policy"),
            ("algorithm.kl_beta", None, "kl_beta=0"),
            ("session_server.enable", False, "session_server.enable"),
            ("session_server.topk_log_probs", 3, "topk_log_probs"),
            ("session_server.engine_keep_alive_s", 4, "engine_keep_alive_s"),
            ("agentloop.agentic_tokenizer", "qwen", "agentic_tokenizer"),
            ("algorithm.reinpp_kl_beta", 0.01, "reinpp_kl_beta"),
            ("rollout.router.enable", True, "rollout.router.enable"),
            ("actor.enable_offload", True, "enable_offload=false"),
            ("runner.async_mode", False, "async_mode"),
        ],
    )
    def test_vllm_server_rejects_unsupported_layout(self, key, value, error):
        cfg = self._vllm_config()
        OmegaConf.update(cfg, key, value, merge=False)
        with pytest.raises(ValueError, match=error):
            self._validate_vllm(cfg)

    def test_vllm_server_requires_explicit_zero_kl_beta(self):
        cfg = self._vllm_config()
        del cfg.algorithm.kl_beta
        with pytest.raises(ValueError, match="kl_beta=0"):
            self._validate_vllm(cfg)

    @pytest.mark.parametrize(
        "temperature", [None, 0, 0.001, 2.1, float("nan"), float("inf")]
    )
    def test_vllm_rejects_invalid_policy_temperature(self, temperature):
        cfg = self._vllm_config()
        cfg.rollout.return_logprobs = True
        cfg.algorithm.sampling_params.temperature = temperature
        with pytest.raises(ValueError, match="temperature"):
            self._validate_vllm(cfg)

    @pytest.mark.parametrize(
        ("params", "error"),
        [
            ({"unknown": 1}, "Unsupported vLLM sampling"),
            ({"max_new_tokens": 0}, "max_new_tokens"),
            ({"max_new_tokens": None}, "max_new_tokens"),
            ({"max_new_tokens": True}, "max_new_tokens"),
            ({"min_new_tokens": -1}, "min_new_tokens"),
            ({"min_new_tokens": 1.5}, "min_new_tokens"),
            ({"min_new_tokens": 3, "max_new_tokens": 2}, "min_new_tokens"),
        ],
    )
    def test_vllm_rejects_invalid_sampling_defaults(self, params, error):
        cfg = self._vllm_config()
        cfg.algorithm.sampling_params.update(params)
        with pytest.raises(ValueError, match=error):
            self._validate_vllm(cfg)

    def test_vllm_rollout_defaults_allow_per_turn_limit(self):
        cfg = self._vllm_config()
        cfg.algorithm.sampling_params.max_new_tokens = 0
        cfg.rollout.sampling_params = {"min_new_tokens": 2}
        self._validate_vllm(cfg)

    def test_vllm_checks_sampling_temperature_without_rollout_logprobs(self):
        cfg = self._vllm_config()
        cfg.rollout.return_logprobs = False
        cfg.algorithm.sampling_params.temperature = 3.0
        with pytest.raises(ValueError, match="sampling temperature"):
            self._validate_vllm(cfg)
        cfg.algorithm.sampling_params.do_sample = False
        self._validate_vllm(cfg)

    def test_vllm_policy_logprobs_require_matching_temperature(self):
        cfg = self._vllm_config()
        cfg.rollout.return_logprobs = True
        cfg.algorithm.sampling_params = {
            "temperature": 0.7,
            "do_sample": True,
            "top_k": 1,
        }
        with pytest.raises(ValueError, match="full vocabulary"):
            self._validate_vllm(cfg)
        cfg.algorithm.sampling_params.top_k = -1
        self._validate_vllm(cfg)

    def test_vllm_async_validation_uses_agentloop_for_other_task_types(self):
        # Check the shared validator in isolation from task-specific actor constraints.
        cfg = self._vllm_config()
        cfg.runner.task_type = "coding_online_rl"
        self._validate(cfg)
        assert cfg.rollout_buffer.max_inflight_groups > 0

    def test_vllm_server_rejects_sync_without_sessions(self):
        cfg = self._vllm_config()
        cfg.runner.async_mode = False
        del cfg.session_server
        with pytest.raises(ValueError, match="session_server.enable"):
            self._validate_vllm(cfg)

    def test_vllm_server_requires_fsdp_even_without_agentloop(self):
        cfg = self._vllm_config()
        cfg.runner.task_type = "coding_online_rl"
        cfg.actor.training_backend = "megatron"
        del cfg.agentloop
        with pytest.raises(ValueError, match="fsdp"):
            self._validate_vllm(cfg)

    def test_vllm_disaggregated_placement_uses_server(self):
        cfg = self._vllm_config()
        cfg.cluster.component_placement = {"actor": "0-1", "rollout,reward": "2-3"}
        self._validate_vllm(cfg)
        assert cfg.rollout.pause_mode == "retract"

    @pytest.mark.parametrize("collocated", [True, False])
    def test_vllm_in_place_warns_about_inflight_kv(self, collocated, caplog):
        cfg = self._vllm_config()
        if not collocated:
            cfg.cluster.component_placement = {"actor": "0-1", "rollout,reward": "2-3"}
        cfg.rollout.pause_mode = "in_place"
        cfg.rollout.vllm.enable_prefix_caching = False
        self._validate_vllm(cfg)
        assert any(
            record.levelname == "WARNING"
            and "rollout.pause_mode=in_place" in record.message
            and "in-flight requests" in record.message
            and "KV" in record.message
            and "older weights" in record.message
            for record in caplog.records
        )

    def test_vllm_defaults_to_native_engine(self):
        from rlinf.config import validate_rollout_cfg

        cfg = self._vllm_config()
        cfg.rollout.vllm = {}
        validate_rollout_cfg(cfg.rollout, cfg.algorithm, cfg.actor)
        assert "backend_type" not in cfg.rollout.vllm
        assert cfg.rollout.vllm.enable_chunked_prefill

    def test_defaults_are_derived(self):
        """Unset caps derive from engine capacity and batch size."""
        cfg = self._validate(self._make_cfg())
        # ceil(128 per-instance x 2 instances x 1.2 / group_size 4)
        assert cfg.rollout_buffer.max_inflight_groups == 77
        assert cfg.rollout_buffer.max_buffered_groups == 128
        assert cfg.rollout_buffer.max_dropped_groups_per_step == 640

    def test_default_inflight_sums_over_instances_and_rounds_up(self):
        """The derivation sums instances and rounds up to whole groups."""
        cfg = self._make_cfg()
        cfg.rollout.max_running_requests = 7
        cfg = self._validate(cfg)
        # ceil(7 x 2 x 1.2 / 4) = ceil(4.2) = 5
        assert cfg.rollout_buffer.max_inflight_groups == 5

    def test_user_set_values_are_kept(self):
        """Values the user set are never overwritten."""
        cfg = self._validate(
            self._make_cfg(**{"rollout_buffer.max_inflight_groups": 3})
        )
        assert cfg.rollout_buffer.max_inflight_groups == 3

    def test_staleness_threshold_errors(self):
        """algorithm.staleness_threshold, an embodied async setting, is
        rejected with the async agent admission settings."""
        with pytest.raises(ValueError, match="is not used by async agent training"):
            self._validate(self._make_cfg(**{"algorithm.staleness_threshold": 2}))

    def test_missing_task_name_errors(self):
        """Async training requires agentloop.task_name."""
        cfg = self._make_cfg()
        del cfg.agentloop.task_name
        with pytest.raises(ValueError, match="agentloop.task_name is required"):
            self._validate(cfg)

    def test_buffered_groups_below_batch_size_errors(self):
        """A buffer that cannot hold a batch is rejected."""
        with pytest.raises(ValueError, match="max_buffered_groups"):
            self._validate(self._make_cfg(**{"rollout_buffer.max_buffered_groups": 32}))

    def test_sync_mode_does_not_require_the_new_fields(self):
        """Synchronous training needs none of the async admission config."""
        cfg = self._make_cfg()
        cfg.runner.async_mode = False
        del cfg.agentloop.task_name
        cfg = self._validate(cfg)
        assert "rollout_buffer" not in cfg

    def test_missing_max_running_requests_without_inflight_errors(self):
        """The in-flight cap cannot be derived without engine capacity."""
        cfg = self._make_cfg()
        del cfg.rollout.max_running_requests
        with pytest.raises(ValueError, match="max_inflight_groups is not set"):
            self._validate(cfg)

    def test_explicit_inflight_covers_missing_max_running_requests(self):
        """A user-set in-flight cap needs no engine capacity to derive."""
        cfg = self._make_cfg(**{"rollout_buffer.max_inflight_groups": 3})
        del cfg.rollout.max_running_requests
        cfg = self._validate(cfg)
        assert cfg.rollout_buffer.max_inflight_groups == 3

    def test_negative_max_actor_accept_staleness_errors(self):
        """A negative staleness cap would drop every group as stale."""
        with pytest.raises(ValueError, match="max_actor_accept_staleness must be >= 0"):
            self._validate(
                self._make_cfg(**{"agentloop.max_actor_accept_staleness": -1})
            )

    def test_staleness_cap_below_buffer_depth_warns(self, caplog):
        """A cap tighter than the buffer's depth in steps warns."""
        import logging as std_logging

        # batch 64, buffered default 128: the oldest buffered group has
        # waited about 2 steps when training is the bottleneck.
        with caplog.at_level(std_logging.WARNING, logger="root"):
            self._validate(
                self._make_cfg(**{"agentloop.max_actor_accept_staleness": 1})
            )
        assert any(
            "below the buffer's depth in steps" in r.message
            for r in caplog.records
            if r.name == "root"
        )

    def test_staleness_cap_at_buffer_depth_does_not_warn(self, caplog):
        """A cap covering the buffer's depth in steps stays silent."""
        import logging as std_logging

        with caplog.at_level(std_logging.WARNING, logger="root"):
            self._validate(
                self._make_cfg(**{"agentloop.max_actor_accept_staleness": 2})
            )
        assert not any(
            "below the buffer's depth in steps" in r.message
            for r in caplog.records
            if r.name == "root"
        )

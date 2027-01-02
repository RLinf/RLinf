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


from typing import TYPE_CHECKING, Optional, Sequence

from ..cluster import Cluster, NodeGroupInfo
from ..hardware import Accelerator
from .placement import MultiNodeGroupResolver, Placement, PlacementStrategy

if TYPE_CHECKING:
    from ..cluster import NodeInfo
    from ..hardware import AcceleratorType


class FlexiblePlacementStrategy(PlacementStrategy):
    """This placement strategy allows processes to be placed on any hardware (accelerators, robots, etc.) by specifying a list of *global* hardware ranks for each process.

    .. note::
            The global hardware rank means the hardware rank across the entire cluster or a node group if node_group_label is given. For example, if a cluster has 2 nodes, each with 8 GPUs, then the global GPU ranks are 0~7 for node 0 and 8~15 for node 1.

    The following example shows how to use the placement strategy.

    Example::

        >>> from rlinf.scheduler import (
        ...     Cluster,
        ...     Worker,
        ...     FlexiblePlacementStrategy,
        ... )
        >>>
        >>> class MyWorker(Worker):
        ...     def __init__(self, msg: str = "Hello, World!"):
        ...         super().__init__()
        ...         self._msg = msg
        ...
        ...     def hello(self):
        ...         return self._rank
        ...
        ...     def available_gpus(self):
        ...         import torch
        ...         available_gpus = torch.cuda.device_count()
        ...         gpu_ids = [
        ...             torch.cuda.get_device_properties(i) for i in range(available_gpus)
        ...         ]
        ...         return available_gpus
        >>>
        >>> cluster = Cluster(num_nodes=1)
        >>>
        >>> # `FlexiblePlacementStrategy` allows you to specify the *global* accelerator/GPU ranks for each process.
        >>> placement = FlexiblePlacementStrategy([[0, 1], [2], [3]])
        >>> my_worker = MyWorker.create_group().launch(
        ...     cluster=cluster, name="flexible_placement", placement_strategy=placement
        ... )
        >>> # This will run 3 processes on the first node's GPU 0, 1, 2, 3, where the first process uses GPUs 0 and 1, the second process uses GPU 2, and the third process uses GPU 3.
        >>> my_worker.available_gpus().wait()
        [2, 1, 1]

    """

    def __init__(
        self,
        hardware_ranks_list: list[list[int]],
        node_group_label: Optional[str | Sequence[str]] = None,
    ):
        """Initialize the FlexiblePlacementStrategy.

        .. note::
            The hardware ranks in each inner list must be on the same node and must be unique.

        .. note::
            The hardware ranks will be sorted in ascending order both within each process and across processes (based on the first rank).

        Args:
            hardware_ranks_list (List[List[int]]): A list of lists, where each inner list contains the hardware (e.g., GPU) ranks to allocate for a specific process.
            node_group_label (Optional[str | Sequence[str]]): The label or list of labels of the node groups to which the accelerator ranks belong. If specified, the accelerator ranks mean local ranks within the selected node groups. Otherwise, accelerator ranks are global ranks.

        """
        super().__init__()
        assert len(hardware_ranks_list) > 0, (
            "The hardware_ranks_list must not be empty."
        )
        assert all(len(hw_ranks) > 0 for hw_ranks in hardware_ranks_list), (
            "Each process in hardware_ranks_list must have at least one hardware rank."
        )

        if node_group_label is None:
            self._node_group_labels = None
        elif isinstance(node_group_label, str):
            self._node_group_labels = [node_group_label]
        elif isinstance(node_group_label, Sequence):
            self._node_group_labels = [str(label) for label in node_group_label]
        else:
            self._node_group_labels = [str(node_group_label)]
        self._hardware_ranks_list = hardware_ranks_list
        all_hardware_ranks = sorted(
            [hw_rank for hw_ranks in hardware_ranks_list for hw_rank in hw_ranks]
        )
        self._start_rank = all_hardware_ranks[0]
        self._end_rank = all_hardware_ranks[-1]
        assert self._start_rank >= 0, (
            f"The start hardware rank {self._start_rank} must be non-negative."
        )
        assert self._end_rank >= 0, (
            f"The end hardware rank {self._end_rank} must be non-negative."
        )
        assert self._end_rank >= self._start_rank, (
            f"The end hardware rank {self._end_rank} must be greater than or equal to the start hardware rank {self._start_rank}."
        )

        self._placement_strategy = "FLEXIBLE"

    def _resolve_node_groups(self, cluster: Cluster) -> list[NodeGroupInfo]:
        """Resolve user-specified node groups against the cluster."""
        if not self._node_group_labels:
            return [cluster.get_node_group()]

        node_groups: list[NodeGroupInfo] = []
        for label in self._node_group_labels:
            node_group = cluster.get_node_group(label)
            assert node_group is not None, (
                f"Node group with label {label} not found in the cluster."
            )
            node_groups.append(node_group)
        return node_groups

    def _verify_hw_ranks_for_process(
        self,
        hw_ranks: list[int],
        resolver: MultiNodeGroupResolver,
    ):
        """Verify that the accelerator ranks for a process are valid."""
        total_hw = resolver.hardware_resource_count
        for hw_rank in hw_ranks:
            # Check that all hardware ranks are within the global range
            assert 0 <= hw_rank < total_hw, (
                f"Hardware rank {hw_rank} is out of range. Must be between 0 and {total_hw - 1} across selected node groups {self._node_group_labels}."
            )

        # Check that all hardware ranks of a process are on the same node
        node_ranks = {
            resolver.get_node_by_hardware_rank(hw_rank).node_rank
            for hw_rank in hw_ranks
        }
        assert len(node_ranks) == 1, (
            f"All hardware ranks {hw_ranks} for a process must be on the same node. Instead, the hardware exist across node ranks {node_ranks}"
        )

        # Check that all hardware ranks of a process are unique
        assert len(hw_ranks) == len(set(hw_ranks)), (
            f"All hardware ranks {hw_ranks} for a process must be unique."
        )

        hw_types = {
            resolver.get_hardware_type_for_rank(hw_rank) for hw_rank in hw_ranks
        }
        if None not in hw_types:
            assert len(hw_types) == 1, (
                f"All hardware ranks {hw_ranks} for a process must use the same hardware type, but got {hw_types}."
            )

    def get_placement(
        self,
        cluster: Cluster,
        isolate_accelerator: bool = True,
        worker_group_name: Optional[str] = None,
    ) -> list[Placement]:
        """Generate a list of placements based on the flexible strategy.

        Args:
            cluster (Cluster): The cluster object containing information about the nodes and accelerators.
            isolate_accelerator (bool): Whether accelerators not allocated to a worker will *not* be visible to the worker (by settings envs like CUDA_VISIBLE_DEVICES). Defaults to True.
            worker_group_name (Optional[str]): Worker-group name used for placement logging.

        Returns:
            List[Placement]: A list of Placement objects representing the placements of processes on accelerators.

        """
        node_groups = self._resolve_node_groups(cluster)
        resolver = MultiNodeGroupResolver(node_groups)
        log_prefix = self._format_worker_group_prefix(worker_group_name)

        self._logger.info("")
        self._logger.info(
            f"{log_prefix}Using flexible placement with hardware ranks: {self._hardware_ranks_list}, "
            f"node groups: {self._node_group_labels or [NodeGroupInfo.DEFAULT_GROUP_LABEL]}."
        )
        assert resolver.hardware_resource_count > 0, (
            "No available hardware resources found in the selected node groups."
        )
        # Verify and sort the hardware ranks for each process without mutating caller inputs
        sorted_ranks_list: list[list[int]] = []
        for hw_ranks in self._hardware_ranks_list:
            self._verify_hw_ranks_for_process(hw_ranks, resolver)
            sorted_ranks_list.append(sorted(hw_ranks))
        # Sort the list of hardware ranks for processes based on the first hardware rank in each list
        sorted_ranks_list.sort(key=lambda x: x[0])

        node_info_cache: dict[int, tuple[NodeInfo, int, AcceleratorType]] = {}
        placements: list[Placement] = []
        for rank, hw_ranks in enumerate(sorted_ranks_list):
            first_rank = hw_ranks[0]
            node_group_label = resolver.get_node_group_label(first_rank)
            hardware_type = resolver.get_hardware_type_for_rank(first_rank)
            cluster_node_rank = resolver.get_node_by_hardware_rank(first_rank).node_rank
            cached = node_info_cache.get(cluster_node_rank)
            if cached is None:
                target_node = cluster.get_node_info(cluster_node_rank)
                cached = (
                    target_node,
                    target_node.num_accelerators,
                    target_node.accelerator_type,
                )
                node_info_cache[cluster_node_rank] = cached
            target_node, num_accelerators, accel_type = cached
            if not target_node.alive:
                raise RuntimeError(
                    f"Cannot place worker rank {rank} on dead node {cluster_node_rank} "
                    f"(requested hardware ranks {hw_ranks})."
                )
            local_hw_ranks = [
                resolver.get_local_hardware_rank(hw_rank) for hw_rank in hw_ranks
            ]
            if isolate_accelerator and hardware_type == Accelerator.HW_TYPE:
                visible_accelerators = [
                    str(accel_rank) for accel_rank in local_hw_ranks
                ]
                local_accel_rank = local_hw_ranks[0]
            else:
                visible_accelerators = [
                    str(accel_rank) for accel_rank in range(num_accelerators)
                ]
                local_accel_rank = 0 if num_accelerators > 0 else -1
            placements.append(
                Placement(
                    rank=rank,
                    cluster_node_rank=cluster_node_rank,
                    placement_node_rank=-1,
                    accelerator_type=accel_type,
                    local_accelerator_rank=local_accel_rank,
                    local_rank=-1,
                    local_world_size=0,
                    visible_accelerators=visible_accelerators,
                    isolate_accelerator=isolate_accelerator,
                    local_hardware_ranks=local_hw_ranks,
                    node_group_label=node_group_label,
                )
            )

        node_rank = 0
        local_rank = 0
        local_world_size = 0
        current_node_id = placements[0].cluster_node_rank
        node_local_world_size: dict[int, int] = {}
        for placement in placements:
            if placement.cluster_node_rank != current_node_id:
                assert placement.cluster_node_rank > current_node_id, (
                    "Placements must be sorted by node_id."
                )
                node_local_world_size[current_node_id] = local_world_size
                current_node_id = placement.cluster_node_rank
                node_rank += 1
                local_rank = 0
                local_world_size = 0
            placement.placement_node_rank = node_rank
            placement.local_rank = local_rank
            local_rank += 1
            local_world_size += 1
        # For the last node
        node_local_world_size[current_node_id] = local_world_size

        for placement in placements:
            placement.local_world_size = node_local_world_size[
                placement.cluster_node_rank
            ]

        self._logger.info(
            f"{log_prefix}Generated {len(placements)} placements: {placements}."
        )

        return placements

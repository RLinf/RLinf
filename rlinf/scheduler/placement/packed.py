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

from typing import Optional, Sequence

from ..cluster import Cluster, NodeGroupInfo
from ..hardware import Accelerator
from .placement import MultiNodeGroupResolver, Placement, PlacementStrategy


class PackedPlacementStrategy(PlacementStrategy):
    """Placement strategy that allows processes to be placed on hardware (e.g., GPUs) in a close-packed manner. One process can have one or multiple hardware.

    The following example shows how to use the placement strategy.

    Example::

        >>> from rlinf.scheduler import (
        ...     Cluster,
        ...     Worker,
        ...     PackedPlacementStrategy,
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
        >>> # `PackedPlacementStrategy` will fill up nodes with workers before moving to the next node.
        >>> placement = PackedPlacementStrategy(start_hardware_rank=0, end_hardware_rank=3)
        >>> my_worker = MyWorker.create_group().launch(
        ...     cluster=cluster, name="packed_placement", placement_strategy=placement
        ... )
        >>> my_worker.available_gpus().wait() # This will run 4 processes on the first node's GPU 0, 1, 2, 3, each using 1 GPU.
        [1, 1, 1, 1]
        >>>
        >>>
        >>> # `num_hardware_per_process` allows for one process to hold multiple accelerators/GPUs.
        >>> # For example, if you want a process to hold 4 GPUs, you can set the `num_hardware_per_process` to 4.
        >>> placement_chunked = PackedPlacementStrategy(
        ...     start_hardware_rank=0, end_hardware_rank=3, num_hardware_per_process=2
        ... )
        >>> my_worker_chunked = MyWorker.create_group().launch(
        ...     cluster=cluster,
        ...     name="chunked_placement",
        ...     placement_strategy=placement_chunked,
        ... )
        >>> my_worker_chunked.available_gpus().wait()  # This will run 2 processes, each using 2 GPUs (0-1 and 2-3) of the first node.
        [2, 2]
        >>>
        >>>
        >>> # `stride` allows for strided placement of workers across GPUs.
        >>> # For example, if you want to place workers on every second GPU, you can set the stride to 2.
        >>> placement_strided = PackedPlacementStrategy(
        ...     start_hardware_rank=0, end_hardware_rank=3, stride=2, num_hardware_per_process=2
        ... )
        >>> my_worker_strided = MyWorker.create_group().launch(
        ...     cluster=cluster,
        ...     name="strided_placement",
        ...     placement_strategy=placement_strided,
        ... )
        >>> # This will run 2 processes, each using 2 GPUs (0,2 1,3) of the first node.
        >>> my_worker_strided.available_gpus().wait()
        [2, 2]

    """

    def __init__(
        self,
        start_hardware_rank: int,
        end_hardware_rank: int,
        num_hardware_per_process: int = 1,
        stride: int = 1,
        node_group: Optional[str | Sequence[str]] = None,
    ):
        """Initialize the PackedPlacementStrategy.

        Args:
            start_hardware_rank (int): The global rank of the starting hardware in the cluster or node group for the placement.
            end_hardware_rank (int): The global rank of the end hardware in the cluster or node group for the placement.
            num_hardware_per_process (int): The number of hardware resources to allocate for each process.
            stride (int): The stride to use when allocating hardware. This allows one process to have multiple hardware in a strided manner, e.g., GPU 0, 2, 4 (stride 2) or GPU 0, 3, 6 (stride 3).
            node_group (Optional[str | Sequence[str]]): The label(s) of the node group(s) to use for placement. Provide a list to span multiple node groups. If None, the entire cluster is considered.

        """
        super().__init__()

        self._start_hw_rank = start_hardware_rank
        self._end_hw_rank = end_hardware_rank
        if node_group is None:
            self._node_group_labels = None
        elif isinstance(node_group, str):
            self._node_group_labels = [node_group]
        elif isinstance(node_group, Sequence):
            self._node_group_labels = [str(label) for label in node_group]
        else:
            self._node_group_labels = [str(node_group)]
        assert self._start_hw_rank >= 0, (
            f"The start hardware rank {self._start_hw_rank} must be non-negative."
        )
        assert self._end_hw_rank >= 0, (
            f"The end hardware rank {self._end_hw_rank} must be non-negative."
        )
        assert self._end_hw_rank >= self._start_hw_rank, (
            f"The end hardware rank {self._end_hw_rank} must be greater than or equal to the start hardware rank {self._start_hw_rank}."
        )
        self._num_hardware = self._end_hw_rank - self._start_hw_rank + 1

        self._placement_strategy = "PACKED"
        self._num_hardware_per_process = num_hardware_per_process
        self._stride = stride

        assert self._num_hardware_per_process > 0, (
            f"The number of hardware per process {self._num_hardware_per_process} must be positive."
        )
        assert self._stride > 0, f"The stride {self._stride} must be positive."
        assert (
            self._num_hardware % (self._num_hardware_per_process * self._stride) == 0
        ), (
            f"The number of hardware {self._num_hardware} must be divisible by num_hardware_per_process * stride ({self._num_hardware_per_process * self._stride})."
        )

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

    def get_placement(
        self,
        cluster: Cluster,
        isolate_accelerator: bool = True,
        worker_group_name: Optional[str] = None,
    ) -> list[Placement]:
        """Generate a list of placements based on the packed strategy.

        Args:
            cluster (Cluster): The cluster object containing information about the nodes and accelerators.
            isolate_accelerator (bool): Whether accelerators not allocated to a worker will *not* be visible to the worker (by settings envs like CUDA_VISIBLE_DEVICES). Defaults to True.
            worker_group_name (Optional[str]): Worker-group name used for placement logging.

        Returns:
            list[Placement]: A list of Placement objects representing the placements of processes on accelerators.

        """
        rank = 0
        placements: list[Placement] = []
        node_groups = self._resolve_node_groups(cluster)
        resolver = MultiNodeGroupResolver(node_groups)
        log_prefix = self._format_worker_group_prefix(worker_group_name)

        self._logger.info("")
        self._logger.info(
            f"{log_prefix}Using packed placement starting from hardware {self._start_hw_rank}, ending at hardware {self._end_hw_rank}, "
            f"with {self._num_hardware_per_process} hardware per process and stride {self._stride}, "
            f"node groups: {self._node_group_labels or [NodeGroupInfo.DEFAULT_GROUP_LABEL]}."
        )

        total_hw = resolver.hardware_resource_count
        assert self._start_hw_rank < total_hw and self._end_hw_rank < total_hw, (
            f"Hardware ranks [{self._start_hw_rank}, {self._end_hw_rank}] exceed available resources ({total_hw}) across selected node groups."
        )

        hw_types = resolver.hardware_types
        assert hw_types is not None, (
            "Packed placement requires hardware resources, but at least one selected node group does not expose hardware."
        )

        start_node = resolver.get_node_by_hardware_rank(self._start_hw_rank)
        assert start_node is not None, (
            f"The start hardware rank {self._start_hw_rank} cannot be found in the selected node groups."
        )

        group_node_rank_sets = {
            id(node_group): set(node_group.node_ranks) for node_group in node_groups
        }

        num_hw_per_proc = self._num_hardware_per_process
        stride = self._stride
        block_size = num_hw_per_proc * stride
        num_blocks = self._num_hardware // block_size
        total_placements = num_blocks * stride

        node_rank = 0
        prev_cluster_node_rank = -1
        node_start_idx = 0
        local_rank = 0
        cached_node_rank = -1
        cached_node_info = None
        cached_node_hw_count = 0
        cached_node_num_accels = 0
        cached_node_accel_type = None

        for rank in range(total_placements):
            block_idx, stride_offset = divmod(rank, stride)
            start_hw_rank = self._start_hw_rank + block_idx * block_size + stride_offset
            current_node_group, resolved_node, local_hw_rank, current_hw_type = (
                resolver.get_rank_binding(start_hw_rank)
            )
            if resolved_node is None:
                cluster_node_rank = start_node.node_rank
                if cluster_node_rank != cached_node_rank:
                    cached_node_info = cluster.get_node_info(cluster_node_rank)
                    cached_node_rank = cluster_node_rank
                    cached_node_hw_count = 0
                    cached_node_num_accels = cached_node_info.num_accelerators
                    cached_node_accel_type = cached_node_info.accelerator_type
                current_node_info = cached_node_info
            else:
                cluster_node_rank = resolved_node.node_rank
                if cluster_node_rank != cached_node_rank:
                    cached_node_info = cluster.get_node_info(cluster_node_rank)
                    cached_node_rank = cluster_node_rank
                    cached_node_hw_count = cached_node_info.get_hw_resource_count(
                        current_hw_type
                    )
                    cached_node_num_accels = cached_node_info.num_accelerators
                    cached_node_accel_type = cached_node_info.accelerator_type
                current_node_info = cached_node_info

            if rank > 0 and cluster_node_rank != prev_cluster_node_rank:
                local_world_size = local_rank
                for i in range(node_start_idx, len(placements)):
                    placements[i].local_world_size = local_world_size
                node_start_idx = len(placements)
                node_rank += 1
                local_rank = 0
                next_group_ranks = group_node_rank_sets[id(current_node_group)]
                assert cluster_node_rank in next_group_ranks, (
                    f"Not enough nodes {current_node_group.node_ranks} in the node group {current_node_group.label} to generate the placement."
                )

            if not current_node_info.alive:
                raise RuntimeError(
                    f"Cannot place worker rank {rank} on dead node {cluster_node_rank}."
                )
            assert current_hw_type is not None, (
                f"Packed placement requires hardware resources, but node group {current_node_group.label} has no hardware_type."
            )

            # Generate the placement for one process
            assert (
                local_hw_rank + (num_hw_per_proc - 1) * stride < cached_node_hw_count
            ), (
                f"Trouble finding placement for Rank {rank} which starts at hardware {local_hw_rank} in node {cluster_node_rank} and node group {current_node_group.label}, with {num_hw_per_proc} hardware and stride {stride}. But only {cached_node_hw_count} hardware available in the node. As a result, this process will spread across multiple nodes, which is impossible."
            )

            # Validate if all hardware types are the same
            if num_hw_per_proc > 1:
                for hw_rank in range(
                    start_hw_rank,
                    start_hw_rank + block_size,
                    stride,
                ):
                    hw_type = resolver.get_hardware_type_for_rank(hw_rank)
                    assert hw_type == current_hw_type, (
                        f"Hardware assigned to Rank {hw_rank} is not of the same type. "
                        f"Expected {current_hw_type}, but got {hw_type}."
                    )

            local_hw_ranks = list(
                range(
                    local_hw_rank,
                    local_hw_rank + block_size,
                    stride,
                )
            )

            if isolate_accelerator and current_hw_type == Accelerator.HW_TYPE:
                visible_accelerators = [
                    str(accel_rank) for accel_rank in local_hw_ranks
                ]
                local_accel_rank = local_hw_ranks[0]
            else:
                visible_accelerators = [
                    str(accel_rank) for accel_rank in range(cached_node_num_accels)
                ]
                local_accel_rank = 0 if cached_node_num_accels > 0 else -1

            placements.append(
                Placement(
                    rank=rank,
                    cluster_node_rank=cluster_node_rank,
                    placement_node_rank=node_rank,
                    accelerator_type=cached_node_accel_type,
                    local_accelerator_rank=local_accel_rank,
                    local_rank=local_rank,
                    local_world_size=0,
                    visible_accelerators=visible_accelerators,
                    isolate_accelerator=isolate_accelerator,
                    local_hardware_ranks=local_hw_ranks,
                    node_group_label=current_node_group.label,
                )
            )

            prev_cluster_node_rank = cluster_node_rank
            local_rank += 1

        if placements:
            local_world_size = local_rank
            for i in range(node_start_idx, len(placements)):
                placements[i].local_world_size = local_world_size

        self._logger.info(
            f"{log_prefix}Generated {len(placements)} placements: {placements}."
        )

        return placements

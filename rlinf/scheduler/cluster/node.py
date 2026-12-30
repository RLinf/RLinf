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

import copy
import importlib
import os
import sys
import warnings
from dataclasses import asdict, dataclass, field
from typing import ClassVar, Optional

import ray
import ray.actor
import ray.util.scheduling_strategies
import yaml

from ..hardware import (
    Accelerator,
    AcceleratorType,
    AcceleratorUtil,
    Hardware,
    HardwareInfo,
    HardwareResource,
)
from ..trace import emit_scheduler_trace
from .config import ClusterConfig, NodeGroupEnvConfig


@dataclass
class NodeInfo:
    """Information about a node in the cluster."""

    node_labels: list[str]
    """Labels of the node, corresponding to the node group label in the cluster configuration."""

    node_rank: int
    """Rank of the node in the cluster."""

    ray_id: str
    """Ray's unique identifier for the node."""

    node_ip: str
    """IP address of the node."""

    num_cpus: int
    """Number of CPUs available on the node."""

    python_interpreter_path: str
    """Path to the Python interpreter to be used on the node."""

    default_env_vars: dict[str, str]
    """Default environment variables on the node, which are the env vars set before ray start."""

    env_vars: dict[str, str]
    """Environment variables set on the node by the scheduler."""

    alive: bool = True
    """Whether the node is currently alive in the Ray cluster."""

    hardware_resources: list[HardwareResource] = field(default_factory=list)
    """List of hardware resources available on the node."""

    profiler_backends: list[str] = field(default_factory=list)
    """Profiling backends whose required tools are available on this node (e.g. ``["nsight"]``)."""

    accelerator_env_vars: dict[str, str] = field(default_factory=dict)
    """Environment variables the node's accelerator needs in every worker, resolved on the node. They are the lowest layer of a worker's launch environment."""

    @property
    def num_accelerators(self) -> int:
        """Get the number of accelerators on the node."""
        return self.get_hw_resource_count(Accelerator.HW_TYPE)

    @property
    def accelerator_type(self) -> str:
        """Get the type of accelerators on the node."""
        for resource in self.hardware_resources:
            if resource.type == Accelerator.HW_TYPE and resource.count > 0:
                return Accelerator.get_accelerator_type_from_model(
                    resource.infos[0].model
                )
        return AcceleratorType.NO_ACCEL.value

    @property
    def accelerator_model(self) -> str:
        """Get the model of accelerators on the node."""
        for resource in self.hardware_resources:
            if resource.type == Accelerator.HW_TYPE and resource.count > 0:
                return resource.infos[0].model
        return ""

    def get_hw_resource_count(self, hw_type: Optional[str]) -> int:
        """Get the count of a specific hardware resource type."""
        if hw_type is None:
            return 0
        for resource in self.hardware_resources:
            if resource.type == hw_type:
                return resource.count
        return 0

    def __str__(self) -> str:
        """String representation of the NodeInfo."""
        node_dict = asdict(self)
        node_dict.pop("default_env_vars", None)
        node_dict.pop("env_vars", None)
        return yaml.dump(node_dict, sort_keys=False)


@dataclass
class NodeGroupInfo:
    """Information about a group of nodes in the cluster."""

    label: str
    """Label of the node group."""

    nodes: list[NodeInfo]
    """List of nodes in the node group."""

    hardware_type: Optional[str] = None
    """Type of hardware of the node group. Can only contain one type of hardware."""

    ignore_hardware: bool = False
    """Whether to ignore hardware detection on the nodes in this group. If set to True, the nodes will be treated as CPU-only nodes."""

    env_configs: Optional[list[NodeGroupEnvConfig]] = None
    """Environment configurations for the node group."""

    DEFAULT_GROUP_LABEL: ClassVar[str] = "cluster"

    NODE_PLACEMENT_GROUP_LABEL: ClassVar[str] = "node"

    RESERVED_LABELS: ClassVar[list[str]] = ["cluster", "node"]

    @property
    def node_ranks(self) -> list[int]:
        """Get the list of node ranks in the node group."""
        return [node.node_rank for node in self.nodes]

    @property
    def hardware_resource_count(self) -> int:
        """Get the total count of the hardware resource type on the node group."""
        if self.hardware_type is None:
            # If hardware_type is not specified, the node itself is the hardware resource
            return len(self.nodes)
        total_count = 0
        for node in self.nodes:
            total_count += node.get_hw_resource_count(self.hardware_type)
        return total_count

    def get_hardware_infos(self, node_rank: int) -> list[HardwareInfo]:
        """Get the hardware infos for a node in the group."""
        infos: list[HardwareInfo] = []
        for node in self.nodes:
            if node.node_rank != node_rank:
                continue
            for resource in node.hardware_resources:
                if resource.type == self.hardware_type:
                    infos.extend(resource.infos)
        return infos

    @property
    def local_hardware_ranks(self) -> list[list[int]]:
        """Get the hardware ranks for each node in the group."""
        start_rank = 0
        hardware_ranks = []
        for node in self.nodes:
            hardware_count = node.get_hw_resource_count(self.hardware_type)
            hardware_ranks.append(list(range(start_rank, start_rank + hardware_count)))
            start_rank += hardware_count
        return hardware_ranks

    def group_ranks_to_global_ranks(self, group_ranks: list[int]):
        """Group-local ranks to global node ranks."""
        try:
            return [self.nodes[rank].node_rank for rank in group_ranks]
        except IndexError:
            raise IndexError(
                f"Group rank out of range. Node group '{self.label}' has {len(self.nodes)} nodes, but got group ranks: {group_ranks}"
            )

    def get_node_by_hardware_rank(self, hardware_rank: int):
        """Acquire node with the hardware rank in the node group.

        Args:
            hardware_rank (int): The hardware rank in the node group.

        Returns:
            NodeInfo: The node information that contains the hardware with the specified rank.
        """
        for i, node_hardware_ranks in enumerate(self.local_hardware_ranks):
            if hardware_rank in node_hardware_ranks:
                return self.nodes[i]

    def get_local_hardware_rank(self, hardware_rank: int):
        """Convert a global hardware rank in the node group to the local rank in its node.

        Args:
            hardware_rank (int): The global hardware rank in the node group.

        Returns:
            int: The local hardware rank in the node.
        """
        for node_hardware_ranks in self.local_hardware_ranks:
            if hardware_rank in node_hardware_ranks:
                return node_hardware_ranks.index(hardware_rank)

    def get_node_env_vars(self, node_rank: int) -> dict[str, str]:
        """Get the environment variables for a specific node in the group.

        Args:
            node_rank (int): The rank of the node.

        Returns:
            dict[str, str]: The environment variables for the node.
        """
        env_vars = {}
        node_env_keys = []
        for env_config in self.env_configs or []:
            if node_rank in env_config.node_ranks and env_config.env_vars is not None:
                for env_var_dict in env_config.env_vars:
                    env_vars.update(env_var_dict)
                    assert set(env_var_dict.keys()).isdisjoint(node_env_keys), (
                        f"Environment variables {set(env_var_dict.keys()).intersection(set(node_env_keys))} in cluster configuration for node group '{self.label}' have been set in other env_configs of the same node group. Please ensure that environment variables are not duplicated across env_configs."
                    )
                    node_env_keys.extend(env_var_dict.keys())
                return env_vars
        return {}

    def get_node_python_interpreter_path(self, node_rank: int) -> Optional[str]:
        """Get the Python interpreter path for a specific node in the group.

        Args:
            node_rank (int): The rank of the node.

        Returns:
            Optional[str]: The Python interpreter path for the node. None if not specified.
        """
        paths = []
        for env_config in self.env_configs or []:
            if (
                node_rank in env_config.node_ranks
                and env_config.python_interpreter_path is not None
            ):
                paths.append(env_config.python_interpreter_path)
        if len(paths) == 0:
            return None
        if len(set(paths)) > 1:
            raise ValueError(
                f"Conflicting Python interpreter paths {paths} found for node rank {node_rank} in node group '{self.label}'. Please ensure that only one Python interpreter path is specified for each node."
            )
        return paths[0]

    def __post_init__(self):
        """Post-initialization to validate the node group information."""
        # If hardware_type is not specified, set it to the default hardware type if available
        # Otherwise, leave it as None
        if self.hardware_type is None and not self.ignore_hardware:
            hw_resources: list[HardwareResource] = []
            for node in self.nodes:
                hw_resources.extend(node.hardware_resources)
            hw_types = {resource.type for resource in hw_resources}

            assert Hardware.DEFAULT_HW_TYPE is not None, (
                "Default hardware type is not set in HardwareEnumerationPolicy."
            )
            if Hardware.DEFAULT_HW_TYPE in hw_types:
                self.hardware_type = Hardware.DEFAULT_HW_TYPE

    def __str__(self) -> str:
        """String representation of the NodeGroupInfo."""
        group_dict = asdict(self)
        group_dict["nodes"] = ",".join([str(node.node_rank) for node in self.nodes])
        return yaml.dump(group_dict, sort_keys=False)


class NodeProbe:
    """Remote probe to get node hardware and environment information.

    This class launches one _RemoteNodeProbe actor on each node in the Ray cluster to collect hardware and environment information.
    """

    def __init__(
        self,
        cluster_num_nodes: int,
        cluster_cfg: Optional[ClusterConfig],
        existing_nodes: Optional[list[NodeInfo]] = None,
        ignored_node_ids: Optional[set[str]] = None,
        head_env_vars: Optional[dict[str, str]] = None,
    ):
        """Launch the HardwareEnumerator on the specified nodes."""
        from .cluster import Cluster

        assert ray.is_initialized(), (
            "Ray must be initialized before creating HardwareEnumerator."
        )

        self._probes: list[ray.actor.ActorHandle] = []
        self._nodes: list[NodeInfo] = []
        self._cluster_cfg = cluster_cfg

        ignored = ignored_node_ids or set()
        node_infos = [
            node_info
            for node_info in Cluster.get_alive_nodes()
            if node_info["NodeID"] not in ignored
        ]
        num_nodes = len(node_infos)
        hardware_policy_modules = list(
            dict.fromkeys(policy.__module__ for policy in Hardware.policy_registry)
        )
        for node_info in node_infos:
            node_ray_id = node_info["NodeID"]
            try:
                probe = _RemoteNodeProbe.options(
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_ray_id, soft=False
                    ),
                ).remote(
                    node_info,
                    num_nodes,
                    cluster_cfg,
                    sys.executable,
                    hardware_policy_modules,
                )
            except ValueError:
                raise Cluster.NamespaceConflictError
            self._probes.append(probe)

        try:
            handles = []
            for probe in self._probes:
                handles.append(probe.get_node_info.remote())
            self._nodes = ray.get(handles, timeout=30.0)
        finally:
            for probe in self._probes:
                ray.kill(probe, no_restart=True)

        if head_env_vars is not None:
            # NodeProbe was invoked from a Manager actor whose runtime_env
            # injects Manager.ENV_LIST (e.g. CLUSTER_NAMESPACE, RAY_ADDRESS)
            # into child _RemoteNodeProbe actors. Strip those inherited keys
            # from default_env_vars so Cluster.allocate does not mistakenly
            # assume the target node's native raylet env already provides them.
            from ..manager.manager import Manager

            for node in self._nodes:
                for key in Manager.ENV_LIST:
                    node.default_env_vars.pop(key, None)

        has_explicit_node_ranks = all(
            node_info.node_rank != -1 for node_info in self._nodes
        )
        self._sort_nodes(cluster_num_nodes)
        self._configure_node_envs(head_env_vars=head_env_vars)
        if existing_nodes is not None:
            # Merge into stable node ranks FIRST (preserving dead node slots
            # with alive=False), then build node groups from the merged nodes
            # so hardware ranks and node ranks never shift when a node dies.
            self._nodes, _ = self.merge_node_snapshots(
                copy.deepcopy(existing_nodes),
                self._nodes,
                [],
                match_by_rank=has_explicit_node_ranks,
            )
            self._node_groups = self._build_node_groups()
        else:
            self._node_groups = self._build_node_groups()

        assert len({group.label for group in self._node_groups}) == len(
            self._node_groups
        ), (
            f"Node group labels must be unique, but got: {[group.label for group in self._node_groups]}"
        )

    @property
    def nodes(self):
        """Get the list of node information.

        Returns:
            list[NodeInfo]: List of node information.
        """
        return self._nodes

    @property
    def node_groups(self):
        """Get the list of node groups.

        Returns:
            list[NodeGroupInfo]: List of node groups.
        """
        return self._node_groups

    @property
    def head_node(self):
        """Get the head node information, which is the node that initializes the cluster.

        Returns:
            NodeInfo: Head node information.
        """
        current_id = ray.get_runtime_context().get_node_id()
        head_node = next(
            (node for node in self._nodes if node.ray_id == current_id), None
        )
        assert head_node is not None, (
            f"Head node with Ray ID {current_id} not found in the cluster nodes: {[node.ray_id for node in self._nodes]}"
        )
        return head_node

    def _build_node_groups(self) -> list[NodeGroupInfo]:
        """Build node groups from the current probed node snapshot."""
        node_groups: list[NodeGroupInfo] = []
        if self._cluster_cfg is not None and self._cluster_cfg.node_groups is not None:
            for node_group_cfg in self._cluster_cfg.node_groups:
                group_nodes = [
                    node
                    for node in self._nodes
                    if node.node_rank in node_group_cfg.node_ranks
                ]
                if len(group_nodes) > 0:
                    node_groups.append(
                        NodeGroupInfo(
                            label=node_group_cfg.label,
                            nodes=group_nodes,
                            hardware_type=node_group_cfg.hardware_type,
                            env_configs=node_group_cfg.env_configs,
                            ignore_hardware=node_group_cfg.ignore_hardware,
                        )
                    )

        node_groups.append(
            NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=self._nodes)
        )
        node_groups.append(
            NodeGroupInfo(
                label=NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL,
                nodes=self._nodes,
                ignore_hardware=True,
            )
        )
        NodeProbe._emit_topology_snapshot(node_groups)
        return node_groups

    @staticmethod
    def _emit_topology_snapshot(node_groups: list[NodeGroupInfo]) -> None:
        cluster_group = next(
            (g for g in node_groups if g.label == NodeGroupInfo.DEFAULT_GROUP_LABEL),
            None,
        )
        if cluster_group is None:
            return
        emit_scheduler_trace(
            "topology_snapshot",
            nodes=[
                {
                    "ray_id": node.ray_id,
                    "node_rank": node.node_rank,
                    "alive": node.alive,
                    "local_hardware_ranks": list(
                        cluster_group.local_hardware_ranks[idx]
                    )
                    if idx < len(cluster_group.local_hardware_ranks)
                    else [],
                }
                for idx, node in enumerate(cluster_group.nodes)
            ],
        )

    @staticmethod
    def merge_node_snapshots(
        previous_nodes: list[NodeInfo],
        refreshed_nodes: list[NodeInfo],
        refreshed_node_groups: list[NodeGroupInfo],
        match_by_rank: bool = False,
    ) -> tuple[list[NodeInfo], list[NodeGroupInfo]]:
        """Merge the latest live probe into a stable node-rank snapshot."""
        merged_nodes_by_rank: dict[int, NodeInfo] = {}
        previous_by_ray_id = {node.ray_id: node for node in previous_nodes}
        previous_by_rank = {node.node_rank: node for node in previous_nodes}
        previous_by_ip: dict[str, list[NodeInfo]] = {}
        for node in previous_nodes:
            previous_by_ip.setdefault(node.node_ip, []).append(node)
        matched_previous_ranks: set[int] = set()
        next_rank = max((node.node_rank for node in previous_nodes), default=-1) + 1

        # Pass 1: preserve ranks of still-alive Ray nodes by exact ray_id so
        # nodes sharing an IP never steal each other's ranks.
        unmatched_nodes: list[NodeInfo] = []
        for node in refreshed_nodes:
            matched_previous = previous_by_ray_id.get(node.ray_id)
            if matched_previous is not None:
                stable_rank = matched_previous.node_rank
                matched_previous_ranks.add(stable_rank)
                node.node_rank = stable_rank
                node.alive = True
                merged_nodes_by_rank[stable_rank] = node
            else:
                unmatched_nodes.append(node)

        # Pass 2: assign ranks to newly joined or restarted Ray nodes.
        for node in unmatched_nodes:
            matched_previous = None
            if (
                match_by_rank
                and node.node_rank != -1
                and node.node_rank in previous_by_rank
                and node.node_rank not in matched_previous_ranks
            ):
                matched_previous = previous_by_rank[node.node_rank]
            if matched_previous is None:
                ip_candidates = [
                    prev
                    for prev in previous_by_ip.get(node.node_ip, [])
                    if prev.node_rank not in matched_previous_ranks
                ]
                if len(ip_candidates) == 1:
                    matched_previous = ip_candidates[0]

            if matched_previous is not None:
                stable_rank = matched_previous.node_rank
                matched_previous_ranks.add(stable_rank)
            elif (
                match_by_rank
                and node.node_rank >= 0
                and node.node_rank not in merged_nodes_by_rank
                and node.node_rank not in previous_by_rank
            ):
                stable_rank = node.node_rank
                next_rank = max(next_rank, stable_rank + 1)
            else:
                while (
                    next_rank in merged_nodes_by_rank or next_rank in previous_by_rank
                ):
                    next_rank += 1
                stable_rank = next_rank
                next_rank += 1

            node.node_rank = stable_rank
            node.alive = True
            merged_nodes_by_rank[stable_rank] = node

        for node in previous_nodes:
            if node.node_rank in merged_nodes_by_rank:
                continue
            node.alive = False
            merged_nodes_by_rank[node.node_rank] = node

        merged_nodes = [
            merged_nodes_by_rank[node_rank]
            for node_rank in sorted(merged_nodes_by_rank.keys())
        ]
        merged_node_groups = NodeProbe._remap_node_groups(
            refreshed_node_groups,
            merged_nodes_by_rank,
        )
        return merged_nodes, merged_node_groups

    @staticmethod
    def _remap_node_groups(
        refreshed_node_groups: list[NodeGroupInfo],
        merged_nodes_by_rank: dict[int, NodeInfo],
    ) -> list[NodeGroupInfo]:
        """Rebuild node groups using the merged node objects while preserving dead slots."""
        merged_node_groups: list[NodeGroupInfo] = []
        all_merged_nodes = [
            merged_nodes_by_rank[rank] for rank in sorted(merged_nodes_by_rank.keys())
        ]
        for group in refreshed_node_groups:
            if group.label in (
                NodeGroupInfo.DEFAULT_GROUP_LABEL,
                NodeGroupInfo.NODE_PLACEMENT_GROUP_LABEL,
            ):
                group_nodes = list(all_merged_nodes)
            else:
                seen_ranks = {
                    node.node_rank
                    for node in group.nodes
                    if node.node_rank in merged_nodes_by_rank
                }
                group_nodes = [
                    merged_nodes_by_rank[rank] for rank in sorted(seen_ranks)
                ]
            merged_node_groups.append(
                NodeGroupInfo(
                    label=group.label,
                    nodes=group_nodes,
                    hardware_type=group.hardware_type,
                    ignore_hardware=group.ignore_hardware,
                    env_configs=group.env_configs,
                )
            )
        NodeProbe._emit_topology_snapshot(merged_node_groups)
        return merged_node_groups

    def _configure_node_envs(self, head_env_vars: Optional[dict[str, str]] = None):
        """Configure each node's environments based on the cluster configuration.

        The environment variables follow the following precedence, with the later ones overriding the previous ones if set:
        1. Environment variables the node's accelerator needs in every worker (``NodeInfo.accelerator_env_vars``). This is set in Cluster.allocate.
        2. Default environment variables on the node (set before ray start).
        3. Environment variables set between ray start and RLinf initialization on the head node (usually via bash scripts). These env vars are likely set by users intended to configure all nodes in the cluster.
        4. Scheduler environment variables managed by RLinf.
        5. The env_vars field in the ClusterConfig, which are set in yaml config files to configure each node in the cluster. This is set in Cluster.allocate.
        """
        from .cluster import Cluster, ClusterEnvVar

        # Overwrite the the head node's python interpreter path as the current interpreter unless specified in the cluster config
        self.head_node.python_interpreter_path = sys.executable

        # First find env vars set between ray start and RLinf initialization on the head node
        head_node_default_env_vars = self.head_node.default_env_vars
        current_env_vars = head_env_vars if head_env_vars is not None else os.environ
        modified_env_vars = {}
        for key, value in current_env_vars.items():
            if (
                key not in head_node_default_env_vars
                or head_node_default_env_vars[key] != value
            ):
                modified_env_vars[key] = value

        for node in self._nodes:
            # Start with default env vars on the node
            node.env_vars = node.default_env_vars.copy()

            # Update with modified env vars on the head node
            node.env_vars = Cluster.merge_worker_env_vars(
                base_env_vars=node.env_vars,
                incoming_env_vars=modified_env_vars,
                mode=Cluster.get_path_env_merge_mode(node.env_vars),
            )

            # Add scheduler env vars if they are not already set.
            for env_var in ClusterEnvVar:
                env_var_name = Cluster.get_full_env_var_name(env_var)
                if env_var_name not in node.env_vars:
                    default_value = Cluster.DEFAULT_SYS_ENV_VAR[env_var]
                    if env_var_name in os.environ:
                        node.env_vars[env_var_name] = os.environ[env_var_name]
                    elif default_value is not None:
                        node.env_vars[env_var_name] = default_value

    def _sort_nodes(self, cluster_num_nodes: int):
        """Sort the node info list by node rank if available, otherwise by accelerator type and IP."""
        from .cluster import Cluster, ClusterEnvVar

        # Sort the node info list by node rank if available
        if all(node_info.node_rank != -1 for node_info in self._nodes):
            # NODE_RANK should be larger than 0
            assert all(node_info.node_rank >= 0 for node_info in self._nodes), (
                f"{Cluster.get_full_env_var_name(ClusterEnvVar.NODE_RANK)} should not be smaller than 0, but got: {[node_info.node_rank for node_info in self._nodes if node_info.node_rank < 0]}"
            )

            self._nodes.sort(key=lambda x: x.node_rank)
            # Handle num_nodes configuration mismatch with actual node number
            if cluster_num_nodes > 0 and len(self._nodes) > cluster_num_nodes:
                assert self.head_node.node_rank < cluster_num_nodes, (
                    f"The cluster is initialized with {cluster_num_nodes} nodes, but detected {len(self._nodes)} nodes have joined the ray cluster. The head node where you run the main process has node rank {self.head_node.node_rank}, which is not within the configured number of nodes. Please check your cluster configuration."
                )

        else:
            # Either all nodes set NODE_RANK, or none of them should have.
            assert all(node_info.node_rank == -1 for node_info in self._nodes), (
                f"Either all nodes set {Cluster.get_full_env_var_name(ClusterEnvVar.NODE_RANK)}, or none of them should have. But got: {[node_info.node_rank for node_info in self._nodes if node_info.node_rank != -1]}"
            )

            # NODE_RANK not set, sort first by accelerator type, then by IP
            nodes_group_by_accel: dict[str, list[NodeInfo]] = {}
            for node in self._nodes:
                accel_name = node.accelerator_type
                nodes_group_by_accel.setdefault(accel_name, [])
                nodes_group_by_accel[accel_name].append(node)
            for accel_name in nodes_group_by_accel.keys():
                nodes_group_by_accel[accel_name].sort(key=lambda x: x.node_ip)
            self._nodes = [
                node for nodes in nodes_group_by_accel.values() for node in nodes
            ]
            # Move head node to the front
            head_node = self.head_node
            self._nodes.remove(head_node)
            self._nodes.insert(0, head_node)

            node_rank = 0
            for node in self._nodes:
                node.node_rank = node_rank
                node_rank += 1

        # Handle num_nodes configuration mismatch with actual node number
        if cluster_num_nodes > 0 and len(self._nodes) > cluster_num_nodes:
            warnings.warn(
                f"The cluster is initialized with {cluster_num_nodes} nodes, but detected {len(self._nodes)} nodes have joined the ray cluster. So only the first {cluster_num_nodes} nodes are used."
            )
            self._nodes = [
                node for node in self._nodes if node.node_rank < cluster_num_nodes
            ]

        # Node ranks should be unique.
        node_ranks = [node_info.node_rank for node_info in self._nodes]
        assert len(set(node_ranks)) == len(node_ranks), (
            f"{Cluster.get_full_env_var_name(ClusterEnvVar.NODE_RANK)} should be unique, but got: {node_ranks}"
        )


@ray.remote
class _RemoteNodeProbe:
    """Remote Ray actor that collect information on a node."""

    def __init__(
        self,
        node_info: dict[str, str],
        num_nodes: int,
        cluster_cfg: Optional[ClusterConfig],
        head_python_interpreter: str,
        hardware_policy_modules: list[str],
    ):
        from .cluster import Cluster, ClusterEnvVar

        # Node rank
        try:
            node_rank = int(Cluster.get_sys_env_var(ClusterEnvVar.NODE_RANK, -1))
        except ValueError:
            raise ValueError(
                f"Invalid NODE_RANK value: {Cluster.get_sys_env_var(ClusterEnvVar.NODE_RANK)}. Must be an integer."
            )
        if num_nodes == 1 and node_rank == -1:
            node_rank = 0

        # Node label
        node_labels = []
        if cluster_cfg is not None and cluster_cfg.node_groups is not None:
            assert node_rank != -1, (
                f"{Cluster.get_full_env_var_name(ClusterEnvVar.NODE_RANK)} must be set when there are more than one nodes are connected in Ray and cluster's nodes configuration is provided."
            )
            node_labels = cluster_cfg.get_node_labels_by_rank(node_rank)

        # Import the same registered policies on each node without coupling the
        # scheduler to extension packages such as rlinf.robotics.
        for module_name in hardware_policy_modules:
            importlib.import_module(module_name)

        # Node hardware resources
        node_hw_configs = []
        if cluster_cfg is not None:
            node_hw_configs = cluster_cfg.get_node_hw_configs_by_rank(node_rank)
        hardware_resources: list[HardwareResource] = []
        for policy in Hardware.policy_registry:
            hw_resource = policy.enumerate(node_rank, node_hw_configs)
            if hw_resource is not None and hw_resource.count > 0:
                hardware_resources.append(hw_resource)

        # Python interpreter path
        if sys.executable != head_python_interpreter:
            warnings.warn(
                f"Python interpreter used to launch Ray on node with IP {node_info['NodeManagerAddress']} is different from that on the head node {head_python_interpreter}. Keep using the current interpreter {sys.executable} on this node."
            )
        python_interpreter_path = sys.executable
        if cluster_cfg is not None:
            cfg_python_interpreter_paths = (
                cluster_cfg.get_node_python_interpreter_path_by_rank(node_rank)
            )
            for path in cfg_python_interpreter_paths:
                assert os.path.exists(path), (
                    f"Python interpreter path {path} does not exist on node with node rank {node_rank}. Please check your cluster configuration."
                )

        # Discover which profiling backends have their required tools available on this node.
        from ..hardware.accelerators.accelerator import AcceleratorManager

        profiler_backends = [
            backend_name
            for backend_name, backend_cls in AcceleratorManager.profile_backend_register.items()
            if backend_cls().check()
        ]

        self._node_info = NodeInfo(
            node_labels=node_labels,
            node_rank=node_rank,
            ray_id=node_info["NodeID"],
            node_ip=node_info["NodeManagerAddress"],
            num_cpus=int(node_info["Resources"].get("CPU", 0)),
            python_interpreter_path=python_interpreter_path,
            default_env_vars=os.environ.copy(),
            env_vars=os.environ.copy(),
            alive=True,
            hardware_resources=hardware_resources,
            profiler_backends=profiler_backends,
        )
        # Resolved here because it depends on this node's driver and runtime.
        self._node_info.accelerator_env_vars = AcceleratorUtil.get_node_env_var(
            self._node_info.accelerator_type
        )

    def get_node_info(self):
        """Get the node information.

        Returns:
            NodeInfo: The node information.
        """
        return self._node_info

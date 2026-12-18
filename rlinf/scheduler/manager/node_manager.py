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

import atexit
import logging
import threading
from typing import Optional

import ray

from ..cluster import Cluster, ClusterConfig, NodeGroupInfo, NodeInfo
from ..cluster.node import NodeProbe
from .manager import Manager


class NodeManager(Manager):
    """Global manager of node metadata information."""

    MANAGER_NAME = "NodeManager"
    POLL_INTERVAL_S = 1.0

    def __init__(
        self,
        nodes: list[NodeInfo],
        node_groups: list[NodeGroupInfo],
        cluster_cfg: Optional[ClusterConfig],
        requested_num_nodes: int,
    ):
        """Initialize the NodeManager.

        Args:
            nodes (list[NodeInfo]): List of NodeInfo objects representing the nodes in the cluster
            node_groups (list[NodeGroupInfo]): List of NodeGroupInfo objects representing the node groups in the cluster
            cluster_cfg (Optional[ClusterConfig]): Configuration of the cluster.
            requested_num_nodes (int): Configured node count. ``0`` means use all alive nodes.

        """
        super().__init__()
        self._logger = logging.getLogger(f"{Cluster.SYS_NAME}.{self.MANAGER_NAME}")
        self._state_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._requested_num_nodes = requested_num_nodes
        self._nodes = nodes
        self._node_groups = node_groups
        self._cluster_cfg = cluster_cfg
        self._device_lock_manager = None
        self._alive_node_ids = {node.ray_id for node in nodes if node.alive}
        self._ignored_startup_node_ids = {
            node["NodeID"] for node in Cluster.get_alive_nodes() if node["Alive"]
        } - self._alive_node_ids
        self._start_monitor_thread()

    def get_nodes(self):
        """Get the list of nodes in the cluster."""
        with self._state_lock:
            return self._nodes, self._node_groups, self._cluster_cfg

    def update_nodes(
        self,
        nodes: list[NodeInfo],
        node_groups: list[NodeGroupInfo],
        cluster_cfg: Optional[ClusterConfig],
        alive_node_ids: Optional[set[str]] = None,
    ) -> None:
        """Update the cluster node metadata snapshot."""
        with self._state_lock:
            self._nodes = nodes
            self._node_groups = node_groups
            self._cluster_cfg = cluster_cfg
            self._alive_node_ids = (
                alive_node_ids
                if alive_node_ids is not None
                else {node.ray_id for node in nodes if node.alive}
            )

    def refresh_nodes(self) -> list[NodeInfo]:
        """Synchronously refresh node metadata from Ray and return newly alive nodes."""
        with self._state_lock:
            previous_alive_ids = {node.ray_id for node in self._nodes if node.alive}
        self._refresh_nodes_if_needed()
        with self._state_lock:
            return [
                node
                for node in self._nodes
                if node.alive and node.ray_id not in previous_alive_ids
            ]

    def _start_monitor_thread(self) -> None:
        """Start the background node monitoring thread."""
        if self._monitor_thread is not None:
            return
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="node-manager-monitor",
            daemon=True,
        )
        self._monitor_thread.start()
        atexit.register(self._stop_monitor_thread)

    def _stop_monitor_thread(self) -> None:
        """Stop the background node monitoring thread."""
        self._stop_event.set()
        if (
            self._monitor_thread is not None
            and self._monitor_thread.is_alive()
            and threading.current_thread() is not self._monitor_thread
        ):
            self._monitor_thread.join(timeout=2.0)
        self._monitor_thread = None

    def _monitor_loop(self) -> None:
        """Continuously refresh node metadata from Ray."""
        while not self._stop_event.is_set():
            if not ray.is_initialized():
                return
            try:
                self._refresh_nodes_if_needed()
            except Exception as e:
                self._logger.warning(f"NodeManager monitor iteration failed: {e}")
            self._stop_event.wait(self.POLL_INTERVAL_S)

    def _refresh_nodes_if_needed(self) -> None:
        """Refresh node metadata when Ray membership changes."""
        current_alive_nodes = Cluster.get_alive_nodes()
        current_alive_node_ids = {
            node["NodeID"]
            for node in current_alive_nodes
            if node["Alive"] and node["NodeID"] not in self._ignored_startup_node_ids
        }
        with self._state_lock:
            if current_alive_node_ids == self._alive_node_ids:
                return
            cluster_cfg = self._cluster_cfg
            previous_nodes = list(self._nodes)
        nodes, node_groups = self._refresh_nodes_from_ray(cluster_cfg)
        self.update_nodes(
            nodes,
            node_groups,
            cluster_cfg,
            alive_node_ids=current_alive_node_ids,
        )
        self.on_node_changes(previous_nodes, nodes)
        self._logger.info(
            "Updated cluster node metadata after Ray node membership changed."
        )

    def on_node_changes(
        self,
        previous_nodes: list[NodeInfo],
        current_nodes: list[NodeInfo],
    ) -> None:
        """Handle side effects triggered by node membership changes."""
        previous_capacity = sum(node.num_accelerators for node in previous_nodes)
        current_capacity = sum(node.num_accelerators for node in current_nodes)
        if current_capacity <= previous_capacity:
            return

        if self._device_lock_manager is None:
            from .lock_manager import DeviceLockManager

            try:
                self._device_lock_manager = DeviceLockManager.get_proxy(no_wait=True)
            except ValueError:
                return

        self._device_lock_manager.ensure_capacity(current_capacity)

    def _refresh_nodes_from_ray(
        self,
        cluster_cfg: Optional[ClusterConfig],
    ) -> tuple[list[NodeInfo], list[NodeGroupInfo]]:
        """Refresh node metadata directly from Ray."""
        with self._state_lock:
            previous_nodes = list(self._nodes)
        head_ray_id = ray.get_runtime_context().get_node_id()
        prev_head = next(
            (node for node in previous_nodes if node.ray_id == head_ray_id),
            None,
        )
        head_env_vars = prev_head.env_vars if prev_head is not None else None
        # Pass cluster_num_nodes=0 so dynamically joined nodes beyond the
        # initial cluster.num_nodes are discovered rather than truncated.
        node_probe = NodeProbe(
            0,
            cluster_cfg,
            existing_nodes=previous_nodes,
            ignored_node_ids=self._ignored_startup_node_ids,
            head_env_vars=head_env_vars,
        )
        return node_probe.nodes, node_probe.node_groups

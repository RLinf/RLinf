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

import logging
import os
import random
import re
import signal
import socket
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import ray
import ray.util.scheduling_strategies
from omegaconf import DictConfig, OmegaConf
from packaging import version as vs
from ray._private import ray_logging
from ray.actor import ActorHandle

from ..hardware.accelerators.accelerator import ProfileConfig
from .config import ClusterConfig, CollectiveConfig
from .node import NodeGroupInfo, NodeInfo, NodeProbe
from .utils import DistributedRayLogCollector

ray_version = version("ray")
assert vs.parse(ray_version) >= vs.parse("2.47.0"), (
    "Ray version 2.47.0 or higher is required. Run pip install ray[default]==2.47.0"
)

if TYPE_CHECKING:
    from ..manager import Manager
    from ..worker import Worker


class ClusterEnvVar(str, Enum):
    """Scheduler environment variables. All env vars are prefixed with {Cluster.SYS_NAME}_ in usage."""

    CATCH_FAILURE = "CATCH_FAILURE"
    """Whether to catch failures in workers to avoid exiting the main process."""

    LOG_LEVEL = "LOG_LEVEL"
    """Logging level for the cluster and workers."""

    TIMEOUT = "TIMEOUT"
    """Timeout for the all inter-worker communications."""

    NODE_RANK = "NODE_RANK"
    """Rank of each node in the cluster."""

    COMM_NET_DEVICES = "COMM_NET_DEVICES"
    """Network devices to use for inter-node communication."""

    EXT_MODULE = "EXT_MODULE"
    """Load extension modules specified via EXT_MODULE environment variable.

    This allows users to register custom environments, models, or other extensions
    without patching.
    The extension module should have a `register()` function that performs the necessary registrations.

    Example usage:
        export RLINF_EXT_MODULE=rlinf_ext
        # or with full path:
        export RLINF_EXT_MODULE=workflows.scripts.rlinf_ext
    """

    NET_EMULATION = "NET_EMULATION"
    """Whether ``cluster.net_emulation`` is enabled for this run.

    Set to ``1`` by the driver when the net emulation manager is launched, so that
    workers know to wait for it instead of silently sending undelayed.
    """

    PATH_ENV_MERGE_MODE = "PATH_ENV_MERGE_MODE"
    """How to merge path-like env vars when allocating workers.

    Supported modes:
        - append: keep both new and existing path entries (default)
        - override: replace existing value with the new value
    """

    CODE_WORKING_DIR = "CODE_WORKING_DIR"
    """Enable shipping the ``rlinf`` Python package to workers via Ray ``runtime_env`` (``py_modules``).

    Only the ``rlinf/`` subdirectory of the checkout is packaged (not ``examples/``, ``docs/``, etc.).

    Values (``RLINF_CODE_WORKING_DIR``):
        - Unset / ``0`` / ``false`` / ``off`` / ``no``: disabled (same as legacy behavior: no Ray code sync).
        - ``auto``: infer checkout root from the installed ``rlinf`` package / ``pyproject.toml``.
        - Absolute path: repository root containing ``pyproject.toml`` and ``rlinf/``, or the ``rlinf`` package dir.

    Set explicitly when workers do not share a filesystem with the launch node.
    """

    SCHEDULER_TRACE_PATH = "SCHEDULER_TRACE_PATH"
    """Optional JSONL file path for scheduler runtime-verification event tracing.

    When unset (default), scheduler tracing is disabled with zero I/O overhead.
    When set before ``Cluster`` initializes, the driver, scheduler managers, and
    workers append atomic state-transition records to this path. On multi-node
    clusters, the path must reside on a filesystem shared across all nodes.
    """


class PathEnvMergeMode(str, Enum):
    """Merge mode for path-like worker env vars."""

    APPEND = "append"
    OVERRIDE = "override"


@dataclass(frozen=True)
class _StandbySpec:
    """A replacement's import inputs and the node-local pool that owns it."""

    pool: ActorHandle
    modules: list[str]
    environment: dict[str, str]
    interpreter: str


class Cluster:
    """A singleton class that manages the cluster resources for Ray workers."""

    _cluster_cfg: Optional[DictConfig] = None

    SYS_NAME = "RLinf"
    NAMESPACE = SYS_NAME
    LOGGING_LEVEL = os.getenv(
        f"{SYS_NAME.upper()}_{ClusterEnvVar.LOG_LEVEL.value}", "INFO"
    ).upper()
    TIMEOUT_WARN_TIME = 3600000
    COLLECTIVE_RETRY_WARN_INTERVAL_S = 5.0
    MANAGER_CALL_TIMEOUT_S = 10.0
    DEFAULT_SYS_ENV_VAR = {
        ClusterEnvVar.CATCH_FAILURE: "0",
        ClusterEnvVar.LOG_LEVEL: "INFO",
        ClusterEnvVar.TIMEOUT: "180",
        ClusterEnvVar.NODE_RANK: None,
        ClusterEnvVar.COMM_NET_DEVICES: None,
        ClusterEnvVar.EXT_MODULE: None,
        ClusterEnvVar.NET_EMULATION: "0",
        ClusterEnvVar.PATH_ENV_MERGE_MODE: PathEnvMergeMode.APPEND.value,
        ClusterEnvVar.CODE_WORKING_DIR: "0",
        ClusterEnvVar.SCHEDULER_TRACE_PATH: None,
    }
    PATH_LIKE_ENV_VARS = {
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "PATH",
        "LIBRARY_PATH",
        "CMAKE_PREFIX_PATH",
        "PKG_CONFIG_PATH",
        "CPATH",
    }
    PORT_MIN: int = 20000
    PORT_MAX: int = 65000
    EPHEMERAL_PORT_RANGE_PATH: str = "/proc/sys/net/ipv4/ip_local_port_range"
    DEFAULT_EPHEMERAL_PORT_RANGE: tuple[int, int] = (32768, 60999)
    RESERVED_PORTS: frozenset[int] = frozenset({30000})
    _PORT_RNG: random.SystemRandom = random.SystemRandom()

    class NamespaceConflictError(Exception):
        """Raised when there is a namespace conflict in Ray initialization."""

    @classmethod
    def _get_ephemeral_port_range(cls) -> tuple[int, int]:
        """Return the OS ephemeral TCP port range ``(low, high)``."""
        if sys.platform == "linux":
            try:
                raw = Path(cls.EPHEMERAL_PORT_RANGE_PATH).read_text().split()
                if len(raw) == 2:
                    lo, hi = int(raw[0]), int(raw[1])
                    if 0 < lo <= hi <= 65535:
                        return lo, hi
            except (OSError, ValueError):
                pass
        return cls.DEFAULT_EPHEMERAL_PORT_RANGE

    @classmethod
    def _candidate_port_ranges(
        cls, max_port_num: Optional[int] = None
    ) -> list[tuple[int, int]]:
        """Return non-ephemeral inclusive port ranges bounded by ``max_port_num``."""
        upper = (
            cls.PORT_MAX
            if max_port_num is None
            else min(cls.PORT_MAX, int(max_port_num))
        )
        if upper < 1024:
            raise ValueError(f"Expected max_port_num >= 1024, got {max_port_num!r}.")
        lower = cls.PORT_MIN if upper >= cls.PORT_MIN else 1024
        eph_lo, eph_hi = cls._get_ephemeral_port_range()

        ranges: list[tuple[int, int]] = []
        low_end = min(upper, eph_lo - 1)
        if lower <= low_end:
            ranges.append((lower, low_end))
        high_start = max(lower, eph_hi + 1)
        if high_start <= upper:
            ranges.append((high_start, upper))
        return ranges

    @classmethod
    def find_free_port(cls, max_port_num: Optional[int] = None) -> int:
        """Find a free TCP port on the node outside the OS ephemeral port range.

        Sampling outside ``ip_local_port_range`` prevents the kernel from
        reassigning a reserved port to unrelated outbound ``connect()`` or
        ``bind(0)`` sockets before the caller binds it.

        Args:
            max_port_num (Optional[int]): Largest acceptable port. Use it for servers that
                derive a second port from this one and would overflow past 65535.
        """
        ranges = cls._candidate_port_ranges(max_port_num)
        total = sum(hi - lo + 1 for lo, hi in ranges)
        if total > 0:
            for _ in range(1000):
                offset = cls._PORT_RNG.randrange(total)
                port = ranges[0][0]
                for lo, hi in ranges:
                    span = hi - lo + 1
                    if offset < span:
                        port = lo + offset
                        break
                    offset -= span
                if port in cls.RESERVED_PORTS:
                    continue
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    try:
                        s.bind(("", port))
                        return port
                    except OSError:
                        continue

        for _ in range(1000):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("", 0))
                port = s.getsockname()[1]
            if port not in cls.RESERVED_PORTS and (
                max_port_num is None or port <= max_port_num
            ):
                return port
        raise RuntimeError(f"Failed to find a free port at most {max_port_num}.")

    @classmethod
    def has_initialized(cls):
        """Check if the cluster has been initialized."""
        return hasattr(cls, "_instance") and cls._instance is not None

    def __new__(cls, *args, **kwargs):  # noqa D417
        """Create a singleton class that manages the cluster resources for Ray workers."""
        if not hasattr(cls, "_instance"):
            cls._instance = super().__new__(cls)
            cls._instance._has_initialized = False
        return cls._instance

    def __init__(
        self,
        num_nodes: Optional[int] = None,
        cluster_cfg: Optional[DictConfig] = None,
        distributed_log_dir: Optional[str] = None,
    ):
        """Initialize the cluster.

        Args:
            num_nodes (int): The number of nodes in the cluster. When you wish to acquire the cluster instance in a processes other than the main driver process, do not pass this argument. Instead, use the `Cluster()` constructor without arguments. If num_nodes is 0, it will initialize the cluster with all ray-connected nodes.
            cluster_cfg (Optional[DictConfig]): The cluster's configuration dictionary. If set, num_nodes will be ignored and inferred from the config.
            distributed_log_dir (Optional[str]): Output directory for split logs. This must be provided when ``distributed_logging`` is True.
        """
        if self._has_initialized:
            return
        self._setup_logger()
        self._requested_num_nodes = 0
        self._distributed_log_collector: Optional[DistributedRayLogCollector] = None
        self._standby_pools: dict[tuple[int, str], ActorHandle] = {}
        self._standby_specs: dict[str, _StandbySpec] = {}
        self._ray_code_sync_fragment: Optional[dict[str, Any]] = None
        self._runtime_code_sync_strip_roots: tuple[str, ...] = ()
        if num_nodes is not None or cluster_cfg is not None:
            self._ray_instance_count = 0
            while True:
                try:
                    self._init_and_launch_managers(
                        num_nodes,
                        cluster_cfg,
                        distributed_log_dir,
                    )
                    break
                except Cluster.NamespaceConflictError:
                    # Switch the namespace when multiple ray instances are created in the same node
                    self._ray_instance_count += 1
                    self._logger.info(
                        f"Ray namespace conflict detected. Retrying to initialize Cluster with a new namespace (attempt {self._ray_instance_count})."
                    )
                    Cluster.NAMESPACE = f"{Cluster.SYS_NAME}_{self._ray_instance_count}"
        else:
            try:
                self._init_from_existing_managers()
            except ConnectionError:
                self._logger.warning(
                    "Could not connect to an existing Ray cluster. Initializing a new cluster with all connected nodes."
                )
                return self.__init__(
                    num_nodes=0,
                    distributed_log_dir=distributed_log_dir,
                )

        self._has_initialized = True

    def __getstate__(self) -> dict:
        """Return a Ray/pickle-safe state."""
        return self.__dict__.copy()

    def __setstate__(self, state: dict) -> None:
        """Restore cluster state after unpickling."""
        self.__dict__.update(state)

    def _setup_logger(self):
        # Add logger
        self._logger = logging.getLogger(Cluster.SYS_NAME)
        self._logger.setLevel(Cluster.LOGGING_LEVEL)
        self._logger.propagate = False
        for handler in self._logger.handlers:
            self._logger.removeHandler(handler)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="[%(levelname)s %(asctime)s %(name)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        self._logger.addHandler(handler)

    @staticmethod
    def _get_manager_node(nodes: list[NodeInfo]) -> NodeInfo:
        """Return the alive node that hosts all global manager actors."""
        manager_node = next(
            (node for node in nodes if node.node_rank == 0 and node.alive),
            None,
        )
        assert manager_node is not None, (
            "All managers must be launched on alive node rank 0, "
            "but node rank 0 is unavailable."
        )
        return manager_node

    def _launch_manager_actor(
        self,
        manager_cls: type["Manager"],
        manager_node: NodeInfo,
        runtime_env: dict[str, Any],
        *args,
    ) -> ActorHandle:
        """Launch a global manager actor pinned to cluster node rank 0."""
        combined_runtime_env = Cluster._combine_ray_runtime_env(
            Cluster._job_code_sync_fragment_for_child_runtime_env(
                self._ray_code_sync_fragment
            ),
            runtime_env,
        )
        return (
            ray.remote(manager_cls)
            .options(
                name=manager_cls.MANAGER_NAME,
                runtime_env=combined_runtime_env,
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=manager_node.ray_id,
                    soft=False,
                ),
            )
            .remote(*args)
        )

    def _init_and_launch_managers(
        self,
        num_nodes: int,
        cluster_cfg: Optional[DictConfig],
        distributed_log_dir: Optional[str],
    ):
        if ray.is_initialized():
            if self._ray_instance_count > 0:
                # For reinit Ray to switch namespace
                ray.shutdown()
            else:
                # Initializing Ray before us interferes with the namespace and logging level settings.
                raise RuntimeError(
                    "You have initialized Ray before creating the Cluster instance. This may be due to calling ray.init or creating certain Ray objects like Ray Queue before instantiating the Cluster class. Please ensure that the Cluster class is instantiated before Ray is initialized because it will interfere with our Ray namespace and logging settings."
                )

        # NOTE: Add os.environ variables to the worker environment.
        # When ray cluster has been started via `ray start` before running the Python script, ray will only capture the environment variables exported before `ray start` and ignore all subsequently exported environment variables.
        # To handle this, we need to manually pass the environment variables to Ray when initializing the cluster.
        # Any env vars conflicting with Worker env vars will be overwritten by Worker.
        if "RAY_DEDUP_LOGS" not in os.environ:
            # Default disabling deduplication of logs to ensure all logs are printed.
            ray_logging.RAY_DEDUP_LOGS = 0
        if "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO" not in os.environ:
            os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"

        # Cluster configurations
        self._cluster_cfg = (
            ClusterConfig.from_dict_cfg(cluster_cfg) if cluster_cfg else None
        )
        if (
            self._cluster_cfg is not None
            and num_nodes is not None
            and self._cluster_cfg.num_nodes != num_nodes
        ):
            raise ValueError(
                f"num_nodes ({num_nodes}) passed in Cluster init does not match the number of nodes in configuration ({self._cluster_cfg.num_nodes}). Please ensure they are consistent."
            )
        self._requested_num_nodes = (
            self._cluster_cfg.num_nodes if self._cluster_cfg is not None else num_nodes
        )
        assert self._requested_num_nodes >= 0, (
            "num_nodes must be greater than or equal to 0."
        )
        cluster_target_nodes = self._requested_num_nodes

        self._ray_code_sync_fragment, self._runtime_code_sync_strip_roots = (
            Cluster._prepare_ray_code_sync_runtime_env_fragment()
        )

        try:
            # First try to connect to an existing Ray cluster
            ray_init_kwargs: dict[str, Any] = {
                "address": "auto",
                "logging_level": Cluster.LOGGING_LEVEL,
                "namespace": Cluster.NAMESPACE,
            }
            if self._ray_code_sync_fragment is not None:
                ray_init_kwargs["runtime_env"] = dict(self._ray_code_sync_fragment)
                py_mods = ray_init_kwargs["runtime_env"].get("py_modules") or ()
                self._logger.info(
                    "%s Ray code sync is enabled (py_modules=%r); workers receive "
                    "only the rlinf package from the launch node. Disable with %s=0.",
                    Cluster.SYS_NAME,
                    tuple(py_mods),
                    Cluster.get_full_env_var_name(ClusterEnvVar.CODE_WORKING_DIR),
                )
            ray.init(**ray_init_kwargs)
        except ConnectionError:
            ray_init_kwargs = {
                "logging_level": Cluster.LOGGING_LEVEL,
                "namespace": Cluster.NAMESPACE,
            }
            if self._ray_code_sync_fragment is not None:
                ray_init_kwargs["runtime_env"] = dict(self._ray_code_sync_fragment)
            self._start_local_ray(ray_init_kwargs)

        # Ray log collector
        if distributed_log_dir is not None:
            self._distributed_log_collector = DistributedRayLogCollector(
                logger=self._logger,
                output_dir=distributed_log_dir,
                namespace=Cluster.NAMESPACE,
            )
            self._distributed_log_collector.start()

        # If num_nodes is 0, infer the number of nodes from the connected Ray cluster
        if cluster_target_nodes == 0:
            cluster_target_nodes = len(Cluster.get_alive_nodes())

        # Wait for the cluster to be ready
        while len(Cluster.get_alive_nodes()) < cluster_target_nodes:
            self._logger.warning(
                f"Waiting for {cluster_target_nodes} nodes to be ready, currently {len(Cluster.get_alive_nodes())} nodes available."
            )
            time.sleep(1)

        # Get node info (NodeManager does not exist yet; probe runs locally here)
        node_probe = NodeProbe(cluster_target_nodes, self._cluster_cfg)
        initial_nodes = node_probe.nodes
        initial_node_groups = node_probe.node_groups
        init_num_accelerators = sum(
            node.num_accelerators for node in initial_nodes if node.alive
        )

        self._logger.info(
            f"{Cluster.SYS_NAME} is running on a cluster with {len(initial_nodes)} node{'s' if len(initial_nodes) > 1 else ''} and {init_num_accelerators} accelerator{'s' if init_num_accelerators > 1 else ''}. The nodes' details are: "
            + "\n"
            + "\n".join(str(node) for node in initial_nodes)
            + "\n"
            + "Node groups' details are: \n"
            + "\n".join(str(group) for group in initial_node_groups)
        )

        # Resolve net emulation before the env vars are pushed to the nodes, so that
        # workers can tell an unlaunched manager from a disabled one.
        net_emu_cfg = cluster_cfg.get("net_emulation", None) if cluster_cfg else None
        if net_emu_cfg is not None and net_emu_cfg.get("enabled", False):
            # Resolve to a plain dict so the actor does not need the config schema.
            if isinstance(net_emu_cfg, DictConfig):
                net_emu_cfg = OmegaConf.to_container(net_emu_cfg, resolve=True)
            os.environ[Cluster.get_full_env_var_name(ClusterEnvVar.NET_EMULATION)] = "1"
        else:
            net_emu_cfg = None

        # Launch managers
        from ..manager import (
            CommandManager,
            ConnectionManager,
            DeviceLockManager,
            Manager,
            NetEmulationManager,
            NodeManager,
            Tracer,
            WorkerManager,
        )

        try:
            runtime_env = {"env_vars": Manager.get_runtime_env_vars()}
            manager_node = self._get_manager_node(initial_nodes)
            self._worker_manager_actor = self._launch_manager_actor(
                WorkerManager, manager_node, runtime_env
            )
            self._command_manager_actor = self._launch_manager_actor(
                CommandManager, manager_node, runtime_env
            )
            self._conn_manager_actor = self._launch_manager_actor(
                ConnectionManager, manager_node, runtime_env
            )
            self._node_manager_actor = self._launch_manager_actor(
                NodeManager,
                manager_node,
                runtime_env,
                initial_nodes,
                initial_node_groups,
                self._cluster_cfg,
                self._requested_num_nodes,
            )
            self._device_lock_manager_actor = self._launch_manager_actor(
                DeviceLockManager, manager_node, runtime_env
            )
            # Optional tracer manager, launched only when tracing is enabled
            tracer_cfg = cluster_cfg.get("tracer", None) if cluster_cfg else None
            if tracer_cfg is not None and tracer_cfg.get("enable", False):
                self._tracer = self._launch_manager_actor(
                    Tracer, manager_node, runtime_env, tracer_cfg.get("output_file")
                )
            # Optional net emulation manager, launched only when emulation is enabled
            if net_emu_cfg is not None:
                self._net_emulation_manager = self._launch_manager_actor(
                    NetEmulationManager, manager_node, runtime_env, net_emu_cfg
                )
        except ValueError:
            raise Cluster.NamespaceConflictError

        self._node_manager = NodeManager.get_proxy()

        def signal_handler(sig, frame):
            # Exit the main process if SIGUSR1 is received, which is sent by the worker group when an exception occurs.
            sys.stdout.flush()
            sys.stderr.flush()
            if self._distributed_log_collector is not None:
                self._distributed_log_collector.stop()

            if ray.is_initialized():
                # Mimic ray's sleep before shutdown to ensure log messages are flushed
                time.sleep(0.5)
                ray.shutdown(_exiting_interpreter=True)
            print("Exiting main process due to a failure upon worker execution.")
            exit(-1)

        signal.signal(signal.SIGUSR1, signal_handler)

    def _start_local_ray(self, ray_init_kwargs: dict[str, Any]):
        """Start a local Ray instance, retrying once if the node fails to come up.

        Ray kills the raylet when a starting node misses its fixed 15s dashboard
        agent deadline, which a loaded machine can hit.
        """
        try:
            ray.init(**ray_init_kwargs)
        except Exception as first_failure:
            self._logger.warning(
                f"{Cluster.SYS_NAME} could not start a local Ray instance ({first_failure}). Starting it again."
            )
            ray.shutdown()
            ray.init(**ray_init_kwargs)

    def _init_from_existing_managers(self):
        if not ray.is_initialized():
            ray.init(
                address="auto",
                namespace=Cluster.NAMESPACE,
                logging_level=Cluster.LOGGING_LEVEL,
            )

        from ..manager.node_manager import NodeManager

        try:
            self._node_manager = NodeManager.get_proxy(no_wait=True)
        except ValueError:
            ray.shutdown()
            raise ConnectionError
        nodes, node_groups, cluster_cfg = self._node_manager.get_nodes()
        # Workers reach Cluster() with no arguments and land here; the
        # collective_config/profiling properties read this.
        self._cluster_cfg = cluster_cfg
        self._requested_num_nodes = sum(1 for node in nodes if node.alive)

    def _try_reconnect_node_manager(self) -> bool:
        """Reconnect NodeManager proxy if the previous actor handle is stale."""
        from ..manager.node_manager import NodeManager

        try:
            NodeManager.proxy = None
            self._node_manager = NodeManager.get_proxy(no_wait=True)
            return True
        except Exception as e:
            self._logger.warning(f"Failed to reconnect NodeManager proxy: {e}")
            return False

    def _get_node_state_from_manager(
        self,
    ) -> tuple[list[NodeInfo], list[NodeGroupInfo], Optional[ClusterConfig]]:
        """Fetch the current node snapshot from :class:`NodeManager`.

        Node-derived cluster state is read through this path (including
        :attr:`_nodes`) so the driver process stays consistent with the
        authoritative manager.
        """
        if not hasattr(self, "_node_manager") or self._node_manager is None:
            raise RuntimeError(
                "Cluster node manager is not initialized; cannot read node state."
            )
        try:
            nodes, node_groups, cluster_cfg = self._node_manager.get_nodes()
        except Exception as e:
            # Manager proxies cache actor handles. If NodeManager actor restarts,
            # the cached handle becomes stale and must be reacquired by name.
            message = str(e)
            if "Can't find actor" in message or "ActorDiedError" in message:
                if not self._try_reconnect_node_manager():
                    raise
                nodes, node_groups, cluster_cfg = self._node_manager.get_nodes()
            else:
                raise
        return nodes, node_groups, cluster_cfg

    @property
    def _nodes(self) -> list[NodeInfo]:
        """Node list from :class:`NodeManager` (fresh on each access)."""
        return self._get_node_state_from_manager()[0]

    @staticmethod
    def get_full_env_var_name(var: ClusterEnvVar) -> str:
        """Get the full environment variable name with system prefix."""
        return f"{Cluster.SYS_NAME.upper()}_{var.value}"

    @staticmethod
    def get_sys_env_var(
        env_var: ClusterEnvVar, default: Optional[str] = None
    ) -> Optional[str]:
        """Get the system environment variable for the cluster."""
        return os.environ.get(Cluster.get_full_env_var_name(env_var), default)

    @staticmethod
    def get_collective_timeout() -> timedelta:
        """Get the timeout applied to every collective RLinf creates.

        This covers the inter-worker process groups as well as the process group
        the training backends collect over, so that one setting governs all of
        them.

        Returns:
            timedelta: The value of ``RLINF_TIMEOUT`` interpreted as minutes.

        Raises:
            ValueError: If ``RLINF_TIMEOUT`` is not a positive integer.
        """
        timeout = Cluster.get_sys_env_var(
            ClusterEnvVar.TIMEOUT, Cluster.DEFAULT_SYS_ENV_VAR[ClusterEnvVar.TIMEOUT]
        )
        try:
            minutes = int(timeout)
        except ValueError:
            raise ValueError(
                "Invalid TIMEOUT value. It should be an integer representing minutes."
            )
        if minutes <= 0:
            raise ValueError(
                f"Invalid TIMEOUT value {minutes}. It should be a positive number of minutes."
            )
        return timedelta(minutes=minutes)

    @property
    def num_alive_nodes(self):
        """Get the number of alive nodes in the cluster."""
        nodes, _, _ = self._get_node_state_from_manager()
        return sum(1 for node in nodes if node.alive)

    @property
    def alive_node_ranks(self) -> list[int]:
        """Get sorted global node ranks of currently alive nodes."""
        nodes, _, _ = self._get_node_state_from_manager()
        return sorted(node.node_rank for node in nodes if node.alive)

    @property
    def num_nodes(self):
        """Get the number of nodes in the cluster. Alive and dead."""
        return len(self._nodes)

    @property
    def collective_config(self) -> Optional["CollectiveConfig"]:
        """Get the job-wide collective configuration, if one was provided.

        The configuration is validated once on the driver and reaches every
        Worker with the rest of the :class:`ClusterConfig`, so both ends of a
        collective agree on it by construction.
        """
        return self._cluster_cfg.collective if self._cluster_cfg is not None else None

    @property
    def num_accelerators(self):
        """Get the number of accelerators in the cluster."""
        return sum(node.num_accelerators for node in self._nodes if node.alive)

    @property
    def accelerator_capacity(self) -> int:
        """Get the total accelerator slots reserved by stable node ranks."""
        return sum(node.num_accelerators for node in self._nodes)

    @property
    def accelerator_ranks(self) -> list[list[int]]:
        """Get the global accelerator ranks for each node in the cluster."""
        nodes = list(self._nodes)
        if not nodes:
            return []
        node_start_accel_rank = 0
        max_node_rank = max(node.node_rank for node in nodes)
        node_accel_ranks = [[] for _ in range(max_node_rank + 1)]
        for node in nodes:
            node_accel_ranks[node.node_rank] = list(
                range(
                    node_start_accel_rank,
                    node_start_accel_rank + node.num_accelerators,
                )
            )
            node_start_accel_rank += node.num_accelerators
        return node_accel_ranks

    def get_node_accelerator_ranks(self, node_rank: int) -> list[int]:
        """Get the stable global accelerator ranks for one node rank."""
        return self.accelerator_ranks[node_rank]

    @staticmethod
    def get_alive_nodes():
        """Get the list of alive nodes in the Ray cluster."""
        return [node for node in ray.nodes() if node["Alive"]]

    def get_node_group(
        self, label: Optional[str] = NodeGroupInfo.DEFAULT_GROUP_LABEL
    ) -> Optional[NodeGroupInfo]:
        """Get the node group information by label.

        Args:
            label (Optional[str]): The label of the node group.

        Returns:
            Optional[NodeGroupInfo]: The node group information.
        """
        if label is None:
            label = NodeGroupInfo.DEFAULT_GROUP_LABEL
        label = str(label)
        _, node_groups, _ = self._get_node_state_from_manager()
        return next((ng for ng in node_groups if ng.label == label), None)

    def get_node_info(self, node_rank: int):
        """Get the NodeInfo of a specific node rank."""
        nodes_by_rank = {node.node_rank: node for node in self._nodes}
        if node_rank not in nodes_by_rank:
            raise ValueError(
                f"Invalid node_id: {node_rank}. Available node ranks are: {sorted(nodes_by_rank.keys())}."
            )
        return nodes_by_rank[node_rank]

    def get_node_ip(self, node_rank: int) -> str:
        """Get the IP address of a specific node by its rank."""
        return self.get_node_info(node_rank).node_ip

    @staticmethod
    def _sanitize_worker_name_for_path(worker_name: str) -> str:
        """Sanitize worker names for use in output filenames."""
        return re.sub(r"[^A-Za-z0-9._-]", "_", worker_name)

    @classmethod
    def _get_default_profiling_output_prefix(
        cls,
        worker_name: str,
        output_dir: str,
    ) -> str:
        safe_worker_name = cls._sanitize_worker_name_for_path(worker_name)
        return os.path.join(output_dir, f"rlinf_profile_{safe_worker_name}_%p")

    @classmethod
    def modify_profile_context(
        cls,
        python_interpreter_path: str,
        worker_name: str,
        profiling_cfg: Optional[ProfileConfig],
    ) -> str:
        """Wrap ``py_executable`` with a profiler command if profiling is configured.

        Dispatches to the accelerator manager that owns the profiling config type,
        so all profiler-specific CLI construction stays in the hardware layer.
        """
        if profiling_cfg is None:
            return python_interpreter_path

        from ..hardware.accelerators.accelerator import AcceleratorManager
        from ..manager import WorkerAddress

        worker_group_name = WorkerAddress.from_name(worker_name).root_group_name
        if not profiling_cfg.profiles_worker_group(worker_group_name):
            return python_interpreter_path

        # Resolve the accelerator manager registered for this profiling config class.
        manager = None
        for accel_type, cfg_cls in AcceleratorManager.profiling_config_register.items():
            if isinstance(profiling_cfg, cfg_cls):
                manager = AcceleratorManager.manager_register.get(accel_type)
                break

        if manager is None:
            return python_interpreter_path

        if profiling_cfg.output_dir is None:
            output_dir = tempfile.gettempdir()
            logging.getLogger(cls.SYS_NAME).warning(
                f"Profiling is enabled for worker group '{worker_group_name}' but no "
                f"output directory is configured. Reports will be saved to: {output_dir}."
            )
        else:
            output_dir = profiling_cfg.output_dir
        os.makedirs(output_dir, exist_ok=True)
        output_prefix = cls._get_default_profiling_output_prefix(
            worker_name,
            output_dir=output_dir,
        )

        return manager.modify_profiling_context(
            python_interpreter_path, profiling_cfg, output_prefix
        )

    @classmethod
    def get_profiling_env_vars_for_worker(
        cls,
        worker_name: str,
        profiling_cfg: Optional[ProfileConfig],
    ) -> dict[str, str]:
        """Return backend-specific env vars to inject when profiling is active.

        Called alongside :meth:`modify_profile_context`; the
        returned dict is merged into the worker's environment so that backends
        relying on env-var configuration (e.g. ``ROCPROFSYS_OUTPUT_PATH``) work
        without requiring manual ``node_groups.env_configs`` entries.

        Returns an empty dict when profiling is disabled or no env vars are needed.
        """
        if profiling_cfg is None:
            return {}

        from ..hardware.accelerators.accelerator import AcceleratorManager
        from ..manager import WorkerAddress

        worker_group_name = WorkerAddress.from_name(worker_name).root_group_name
        if not profiling_cfg.profiles_worker_group(worker_group_name):
            return {}

        manager = None
        for accel_type, cfg_cls in AcceleratorManager.profiling_config_register.items():
            if isinstance(profiling_cfg, cfg_cls):
                manager = AcceleratorManager.manager_register.get(accel_type)
                break

        if manager is None:
            return {}

        output_dir = profiling_cfg.output_dir or tempfile.gettempdir()
        os.makedirs(output_dir, exist_ok=True)
        output_prefix = cls._get_default_profiling_output_prefix(
            worker_name, output_dir=output_dir
        )
        return manager.get_profiling_env_vars(profiling_cfg, output_prefix)

    def allocate(
        self,
        cls: type["Worker"],
        worker_name: str,
        worker_rank: int,
        node_rank: int,
        max_concurrency: int,
        env_vars: dict,
        node_group_label: str,
        disable_distributed_log: bool,
        cls_args: tuple,
        cls_kwargs: dict,
        python_interpreter_path: str | None = None,
        standby: bool = False,
    ) -> ActorHandle:
        """Allocate a ray remote class instance on a specific node and local rank.

        Args:
            cls (Type[Worker]): The class to allocate.
            worker_name (str): The name of the worker.
            worker_rank (int): The rank of the worker in the worker group.
            node_rank (int): The rank of the node to allocate on.
            max_concurrency (Optional[int]): The maximum concurrency for the worker's underlying ray actor.
            env_vars (dict): Environment variables to set for the worker.
            node_group_label (str): The label of the node group to allocate on.
            disable_distributed_log (bool): Whether to disable distributed log for the worker.
            cls_args (tuple): Positional arguments to pass to the class constructor.
            cls_kwargs (dict): Keyword arguments to pass to the class constructor.
            standby (bool): Prepare an imported process for the next replacement.
            python_interpreter_path (str | None): Interpreter for this worker. ``None`` uses the node interpreter.

        Returns:
            ray.ObjectRef: A reference to the allocated remote class instance.

        """
        nodes, node_groups, _ = self._get_node_state_from_manager()
        nodes_by_rank = {node.node_rank: node for node in nodes}
        if node_rank not in nodes_by_rank:
            raise ValueError(
                f"Invalid node_id: {node_rank}. Available node ranks are: {sorted(nodes_by_rank.keys())}."
            )

        node = nodes_by_rank[node_rank]
        assert node.alive, f"Cannot allocate worker on dead node rank {node_rank}."
        node_group = next(
            (ng for ng in node_groups if ng.label == node_group_label), None
        )
        assert node_group is not None, (
            f"Node group '{node_group_label}' not found in the cluster."
        )
        remote_cls = ray.remote(cls)

        merged_env_vars = node.env_vars.copy()
        path_env_merge_mode = self.get_path_env_merge_mode(merged_env_vars)
        # Update with user-specified env vars in node group configs
        cfg_node_env_vars = node_group.get_node_env_vars(node_rank)
        merged_env_vars = self.merge_worker_env_vars(
            merged_env_vars,
            cfg_node_env_vars,
            path_env_merge_mode,
        )
        # Finally, update with worker-specified env vars
        merged_env_vars = self.merge_worker_env_vars(
            merged_env_vars,
            env_vars,
            path_env_merge_mode,
        )

        # A worker may name its own interpreter. Otherwise use the node's.
        interpreter_override = python_interpreter_path
        python_interpreter_path = node.python_interpreter_path
        cfg_python_path = node_group.get_node_python_interpreter_path(node_rank)
        if cfg_python_path is not None:
            python_interpreter_path = cfg_python_path
        if interpreter_override is not None:
            if len(nodes) == 1:
                interpreter_override = os.path.abspath(interpreter_override)
                if not os.path.isfile(interpreter_override):
                    raise FileNotFoundError(
                        f"python_interpreter_path {interpreter_override} for worker "
                        f"{worker_name} does not exist."
                    )
            python_interpreter_path = interpreter_override

        _profiling_cfg = (
            self._cluster_cfg.profiling if self._cluster_cfg is not None else None
        )
        if _profiling_cfg is not None:
            from ..manager import WorkerAddress

            worker_group_name = WorkerAddress.from_name(worker_name).root_group_name
            if (
                _profiling_cfg.profiles_worker_group(worker_group_name)
                and _profiling_cfg.backend not in node.profiler_backends
            ):
                raise RuntimeError(
                    f"Profiling backend '{_profiling_cfg.backend}' is enabled for worker "
                    f"group '{worker_group_name}' but is not available on node "
                    f"{node.node_rank} ({node.node_ip}). "
                    f"Available backends: {node.profiler_backends}. "
                    f"Please install the required tools before running with profiling enabled."
                )
        standby_interpreter = python_interpreter_path
        python_interpreter_path = self.modify_profile_context(
            python_interpreter_path=python_interpreter_path,
            worker_name=worker_name,
            profiling_cfg=_profiling_cfg,
        )
        profiling_env_vars = self.get_profiling_env_vars_for_worker(
            worker_name=worker_name,
            profiling_cfg=_profiling_cfg,
        )
        if profiling_env_vars:
            merged_env_vars = self.merge_worker_env_vars(
                merged_env_vars,
                profiling_env_vars,
                path_env_merge_mode,
            )

        if self._runtime_code_sync_strip_roots:
            merged_env_vars = Cluster._strip_sync_roots_from_pythonpath(
                merged_env_vars,
                self._runtime_code_sync_strip_roots,
            )
        explicit_env_keys = set(env_vars.keys()) | set(cfg_node_env_vars.keys())
        runtime_env_vars = {
            key: value
            for key, value in merged_env_vars.items()
            if key in explicit_env_keys or node.default_env_vars.get(key) != value
        }
        runtime_env_worker = Cluster._combine_ray_runtime_env(
            Cluster._job_code_sync_fragment_for_child_runtime_env(
                self._ray_code_sync_fragment
            ),
            {
                "py_executable": python_interpreter_path,
                "env_vars": runtime_env_vars,
            },
        )

        options = {
            "runtime_env": runtime_env_worker,
            "name": worker_name,
            "scheduling_strategy": ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=node.ray_id,
                soft=False,
            ),
        }
        if max_concurrency is not None:
            assert 1 <= max_concurrency <= 2**31 - 1, (
                f"Invalid max_concurrency: {max_concurrency}. Must be between 1 and {2**31 - 1} (max int32) due to Ray's native layer limitation."
            )
            options["max_concurrency"] = max_concurrency

        if standby:
            if python_interpreter_path != standby_interpreter:
                self._logger.warning(
                    "Standby disabled for %s: a profiling/interpreter wrapper is active.",
                    worker_name,
                )
            else:
                self._configure_standby(
                    cls,
                    worker_name,
                    node_rank,
                    python_interpreter_path,
                    merged_env_vars,
                    runtime_env_worker,
                    options["scheduling_strategy"],
                )
        actor = remote_cls.options(**options).remote(*cls_args, **cls_kwargs)
        if self._distributed_log_collector is not None and not disable_distributed_log:
            self._distributed_log_collector.register_worker(
                worker_name=worker_name,
                rank=worker_rank,
                actor_handle=actor,
            )
        return actor

    def _configure_standby(
        self,
        cls: type,
        worker_name: str,
        node_rank: int,
        python_interpreter_path: str,
        merged_env_vars: dict[str, str],
        runtime_env_worker: dict[str, Any],
        scheduling_strategy: Any,
    ) -> None:
        """Claim a compatible spare and record inputs for its successor."""
        from ..standby import StandbyPool

        # NodeProbe observes these after Ray connects. Make the target
        # actor's import environment explicit before Python starts;
        # shell bookkeeping is replaced by the launcher, not an input
        # to application imports.
        standby_environment = {
            key: value
            for key, value in merged_env_vars.items()
            # Ray supplies a fresh actor identity at activation.
            if key not in {"PS1", "SHLVL", "_", "WORKER_UNIQUE_ID"}
        }
        import_environment = {
            "RAY_JOB_ID": ray.get_runtime_context().get_job_id(),
            "OMP_NUM_THREADS": merged_env_vars.get("OMP_NUM_THREADS", "1"),
        }
        standby_environment.update(import_environment)
        runtime_env_worker["env_vars"].update(import_environment)
        pool_key = (node_rank, python_interpreter_path)
        pool = self._standby_pools.get(pool_key)
        if pool is None:
            pool = (
                ray.remote(StandbyPool)
                .options(
                    num_cpus=0,
                    scheduling_strategy=scheduling_strategy,
                    runtime_env=Cluster._combine_ray_runtime_env(
                        Cluster._job_code_sync_fragment_for_child_runtime_env(
                            self._ray_code_sync_fragment
                        ),
                        {"py_executable": python_interpreter_path},
                    ),
                )
                .remote()
            )
            self._standby_pools[pool_key] = pool
        if int(merged_env_vars.get("WORKER_RESTART_COUNT", "0")) > 0:
            try:
                command = ray.get(
                    pool.take.remote(worker_name, standby_environment),
                    timeout=self.MANAGER_CALL_TIMEOUT_S,
                )
                if command is not None:
                    runtime_env_worker["py_executable"] = command
            except ray.exceptions.RayError as error:
                self._standby_pools.pop(pool_key, None)
                self._logger.warning(
                    "Standby unavailable for %s: %s", worker_name, error
                )
        modules = list(
            dict.fromkeys(
                base.__module__
                for base in cls.__mro__
                if base.__module__ not in {"builtins", "__main__"}
            )
        )
        modules.extend(cls.standby_initializers)
        next_environment = dict(standby_environment)
        next_environment["WORKER_RESTART_COUNT"] = str(
            int(merged_env_vars.get("WORKER_RESTART_COUNT", "0")) + 1
        )
        self._standby_specs[worker_name] = _StandbySpec(
            pool,
            modules,
            next_environment,
            python_interpreter_path,
        )

    def prepare_standbys(
        self, worker_names: list[str], *, world_size: int, master_addr: str
    ) -> None:
        """Import replacement dependencies asynchronously after workers are ready."""
        refs = []
        for name in worker_names:
            spec = self._standby_specs.get(name)
            if spec is not None:
                refs.append(
                    spec.pool.prepare.remote(
                        name,
                        spec.modules,
                        dict(
                            spec.environment,
                            WORLD_SIZE=str(world_size),
                            MASTER_ADDR=master_addr,
                        ),
                        spec.interpreter,
                    )
                )
        if refs:
            try:
                # Await creation, not imports. Cleanup must not race an
                # unobserved prepare request that creates children afterward.
                ray.get(refs, timeout=self.MANAGER_CALL_TIMEOUT_S)
            except ray.exceptions.RayError as error:
                self._logger.warning(
                    "Standby preparation failed; using cold startup: %s", error
                )
                self.close_standbys(worker_names)

    def close_standbys(self, worker_names: list[str]) -> None:
        """Retire a group's unused standbys; activated actors remain Ray-owned."""
        pools: dict[ActorHandle, list[str]] = {}
        for name in worker_names:
            spec = self._standby_specs.pop(name, None)
            if spec is not None:
                pools.setdefault(spec.pool, []).append(name)
        if pools:
            try:
                ray.get(
                    [pool.close.remote(names) for pool, names in pools.items()],
                    timeout=self.MANAGER_CALL_TIMEOUT_S,
                )
            except ray.exceptions.RayError as error:
                self._logger.warning("Standby cleanup failed: %s", error)

    def wait_standbys(
        self, worker_names: list[str], timeout: float = 60.0
    ) -> dict[str, int]:
        """Wait for requested replacements and return their node-local PIDs.

        This is optional: recovery falls back to cold startup if imports have
        not finished. Missing names raise KeyError rather than claiming readiness.
        """
        refs = [
            self._standby_specs[name].pool.wait.remote(name, timeout)
            for name in worker_names
        ]
        return dict(zip(worker_names, ray.get(refs, timeout=timeout), strict=True))

    @classmethod
    def get_path_env_merge_mode(cls, env_vars: dict[str, str]) -> PathEnvMergeMode:
        """Resolve the path-like env merge mode from environment variables."""
        env_key = cls.get_full_env_var_name(ClusterEnvVar.PATH_ENV_MERGE_MODE)
        mode_str = env_vars.get(
            env_key, cls.DEFAULT_SYS_ENV_VAR[ClusterEnvVar.PATH_ENV_MERGE_MODE]
        )
        mode_str = str(mode_str).lower()
        try:
            return PathEnvMergeMode(mode_str)
        except ValueError:
            logging.error(
                f"Invalid {env_key}={mode_str}. "
                f"Expected one of {[mode.value for mode in PathEnvMergeMode]}. "
                "Falling back to append."
            )
            return PathEnvMergeMode.APPEND

    @classmethod
    def merge_worker_env_vars(
        cls,
        base_env_vars: dict[str, str],
        incoming_env_vars: dict[str, str],
        mode: PathEnvMergeMode,
    ) -> dict[str, str]:
        """Merge worker env vars with special handling for path-like variables."""
        merged = base_env_vars.copy()
        for key, value in incoming_env_vars.items():
            if (
                key in Cluster.PATH_LIKE_ENV_VARS
                and key in merged
                and mode == PathEnvMergeMode.APPEND
            ):
                merged[key] = cls._merge_path_like_env_value(
                    env_var_name=key,
                    existing_value=merged[key],
                    incoming_value=value,
                )
            else:
                merged[key] = value
        return merged

    @staticmethod
    def _split_path_entries(path_value: Optional[str]) -> list[str]:
        if path_value is None:
            return []
        return [entry for entry in str(path_value).split(os.pathsep) if entry]

    @staticmethod
    def _dedupe_path_entries(entries: list[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for entry in entries:
            if entry not in seen:
                deduped.append(entry)
                seen.add(entry)
        return deduped

    @staticmethod
    def _merge_path_like_env_value(
        env_var_name: str,
        existing_value: str,
        incoming_value: str,
    ) -> str:
        """Merge path-like env values with append semantics."""
        if env_var_name not in Cluster.PATH_LIKE_ENV_VARS:
            # Safety guard: never apply path-like merge semantics to non-whitelisted vars.
            return incoming_value
        existing_entries = Cluster._split_path_entries(existing_value)
        incoming_entries = Cluster._split_path_entries(incoming_value)
        merged_entries = Cluster._dedupe_path_entries(
            incoming_entries + existing_entries
        )
        return os.pathsep.join(merged_entries)

    @staticmethod
    def _combine_ray_runtime_env(
        fragment: Optional[dict[str, Any]],
        overlay: dict[str, Any],
    ) -> dict[str, Any]:
        """Merge Ray ``runtime_env`` dicts without dropping ``fragment`` extras (``py_modules``, ``working_dir``, …)."""
        merged: dict[str, Any] = dict(fragment or {})
        overlay_copy = dict(overlay)
        overlay_vars = overlay_copy.pop("env_vars", None)
        merged_vars = dict(merged.pop("env_vars", None) or {})
        merged.update(overlay_copy)
        if overlay_vars:
            merged_vars.update(overlay_vars)
        if merged_vars:
            merged["env_vars"] = merged_vars
        return merged

    @staticmethod
    def _job_code_sync_fragment_for_child_runtime_env(
        job_fragment: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        """Return a copy of the job-level code-sync fragment safe for actor/task ``runtime_env``.

        Ray only accepts local ``py_modules`` / ``working_dir`` on ``ray.init``; packaging then applies
        to the whole job. Passing the same local paths on ``.options(runtime_env=...)`` raises
        ``ValueError: ... is not a valid URI`` (see Ray ``_validate_no_local_paths``).
        Child actors inherit the driver's job runtime environment, so these keys must be omitted.
        """
        if not job_fragment:
            return None
        stripped = {
            k: v
            for k, v in job_fragment.items()
            if k not in ("py_modules", "working_dir")
        }
        return stripped or None

    @classmethod
    def _infer_rlinf_repo_root_for_ray_working_dir(cls) -> str:
        """Find the RLinf checkout root (directory containing ``pyproject.toml``)."""
        import rlinf

        cur = Path(rlinf.__file__).resolve().parent
        for _ in range(12):
            if (cur / "pyproject.toml").is_file():
                return str(cur)
            if cur.parent == cur:
                break
            cur = cur.parent
        cwd = Path.cwd()
        if (cwd / "pyproject.toml").is_file() and (cwd / "rlinf").is_dir():
            return str(cwd.resolve())
        raise RuntimeError(
            f"{cls.SYS_NAME} could not infer the repo root for "
            f"{cls.get_full_env_var_name(ClusterEnvVar.CODE_WORKING_DIR)}=auto "
            "(no pyproject.toml parent of `rlinf` and current directory is not "
            "an RLinf checkout). Set RLINF_CODE_WORKING_DIR to an absolute "
            "path of the repo on the launch node."
        )

    @staticmethod
    def _paths_equivalent_for_code_sync(left: str, right_canonical: str) -> bool:
        """Whether ``left`` resolves to the same directory as launch-node repo root."""
        try:
            l_c = os.path.normcase(os.path.realpath(os.path.expanduser(left)))
            r_c = os.path.normcase(os.path.realpath(right_canonical))
            return l_c == r_c
        except OSError:
            return os.path.normcase(
                os.path.abspath(os.path.expanduser(left))
            ) == os.path.normcase(os.path.abspath(right_canonical))

    @classmethod
    def _resolve_explicit_abs_path_to_repo_and_rlinf(
        cls,
        abs_path: Path,
        env_var_key: str,
    ) -> tuple[Path, Path]:
        resolved = abs_path.expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(
                f"{env_var_key} points to a non-directory path: {resolved}"
            )
        if (resolved / "pyproject.toml").is_file() and (
            resolved / "rlinf" / "__init__.py"
        ).is_file():
            return resolved, resolved / "rlinf"
        if resolved.name == "rlinf" and (resolved / "__init__.py").is_file():
            return resolved.parent, resolved
        raise RuntimeError(
            f"{env_var_key}={resolved}: expected a repository root with "
            "pyproject.toml and rlinf/__init__.py, or an absolute path to "
            "the rlinf package directory."
        )

    @classmethod
    def _strip_sync_roots_from_pythonpath(
        cls,
        env_vars: dict[str, str],
        strip_roots: tuple[str, ...],
    ) -> dict[str, str]:
        """Drop PYTHONPATH segments that duplicate shipped paths (Ray injects ``py_modules``)."""
        if not strip_roots:
            return env_vars
        out = dict(env_vars)
        k = "PYTHONPATH"
        if k not in out:
            return out
        kept = [
            e
            for e in Cluster._split_path_entries(out[k])
            if not any(cls._paths_equivalent_for_code_sync(e, r) for r in strip_roots)
        ]
        if kept:
            out[k] = os.pathsep.join(kept)
        else:
            del out[k]
        return out

    @classmethod
    def _prepare_ray_code_sync_runtime_env_fragment(
        cls,
    ) -> tuple[Optional[dict[str, Any]], tuple[str, ...]]:
        """Build Ray ``runtime_env`` with ``py_modules`` for the ``rlinf`` package only."""
        env_key = cls.get_full_env_var_name(ClusterEnvVar.CODE_WORKING_DIR)
        raw = (os.environ.get(env_key) or "").strip()

        lowered = raw.lower()
        if lowered in {"0", "false", "no", "off"}:
            return None, ()

        if raw == "":
            return None, ()
        if lowered == "auto":
            repo_root = Path(cls._infer_rlinf_repo_root_for_ray_working_dir())
        else:
            path_obj = Path(raw).expanduser()
            if not path_obj.is_absolute():
                raise RuntimeError(
                    f"{env_key} must be 'auto', an absolute path, or unset/0/off for no sync; "
                    f"got {raw!r}."
                )
            repo_root, rlinf_pkg = cls._resolve_explicit_abs_path_to_repo_and_rlinf(
                path_obj, env_key
            )
            if not (rlinf_pkg / "__init__.py").is_file():
                raise FileNotFoundError(
                    f"rlinf package missing or invalid at {rlinf_pkg}."
                )
            py_mod_path = rlinf_pkg.resolve()
            fragment: dict[str, Any] = {"py_modules": [str(py_mod_path)]}
            strip_roots = {
                os.path.realpath(str(repo_root)),
                os.path.realpath(str(rlinf_pkg)),
                os.path.realpath(str(py_mod_path)),
            }
            return fragment, tuple(sorted(strip_roots))

        rlinf_pkg = repo_root / "rlinf"
        if not (rlinf_pkg / "__init__.py").is_file():
            raise FileNotFoundError(
                f"rlinf package missing or invalid at {rlinf_pkg} (repo root {repo_root})."
            )
        py_mod_path = rlinf_pkg.resolve()
        fragment = {"py_modules": [str(py_mod_path)]}
        strip_roots = {
            os.path.realpath(str(repo_root)),
            os.path.realpath(str(rlinf_pkg)),
            os.path.realpath(str(py_mod_path)),
        }
        return fragment, tuple(sorted(strip_roots))

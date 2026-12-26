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

import asyncio
import collections
import ctypes
import functools
import inspect
import logging
import math
import os
import signal
import sys
import threading
import time
import traceback
import uuid
import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Coroutine,
    Literal,
    Optional,
    TypeVar,
    overload,
)

import ray
import ray.util.state
import torch

from ..cluster import (
    Cluster,
    ClusterEnvVar,
    load_user_extension_module,
    without_http_proxies,
)
from ..hardware import AcceleratorType, AcceleratorUtil, HardwareInfo
from ..manager import WorkerAddress
from .hardware_monitor import HardwareMonitor
from .routing import split_channel_message

if TYPE_CHECKING:
    from ..channel.channel import Channel
    from ..connection import (
        AsyncFuncWork,
        ClusterRendezvous,
        Connection,
        ConnectionOptions,
        HTTPClient,
        HTTPServer,
        TransportMode,
    )
    from ..manager import CommandManager, WorkerInfo
    from ..transport.codec import CompressionCodec
    from ..transport.compression import TensorCodecProvider
    from .worker_group import WorkerGroup

WorkerClsType = TypeVar("WorkerClsType")
_T = TypeVar("_T")

# Upper bound on buffered hardware samples per worker between logging steps.
class _TrackedRLock:
    """Reentrant lock that tracks whether the calling thread currently owns it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._local = threading.local()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        """Acquire the underlying reentrant lock and track per-thread nesting depth."""
        acquired = (
            self._lock.acquire(blocking)
            if timeout == -1
            else self._lock.acquire(blocking, timeout)
        )
        if acquired:
            self._local.depth = getattr(self._local, "depth", 0) + 1
        return acquired

    def release(self) -> None:
        """Release the underlying reentrant lock and decrement per-thread depth."""
        self._lock.release()
        self._local.depth = max(0, getattr(self._local, "depth", 1) - 1)

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    def held_by_current_thread(self) -> bool:
        """Return whether the calling thread currently holds this lock."""
        return getattr(self._local, "depth", 0) > 0


class WorkerCMDType(str, Enum):
    """Supported command types for side-channel worker command dispatch."""

    INVOKE = "invoke"
    SHUTDOWN = "shutdown"


@dataclass
class WorkerCMD:
    """A side-channel command."""

    id: str
    function_name: str = ""
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    type: WorkerCMDType = WorkerCMDType.INVOKE
    no_return: bool = False
    target_unique_id: Optional[str] = None
    target_generation: Optional[int] = None


@dataclass
class WorkerCMDResponse:
    """The result of executing a registered worker command on side-channel."""

    id: str
    worker_address: str
    rank: int
    function_name: str
    success: bool
    result: Any = None
    error: Optional[str] = None


class WorkerMeta(type):
    """Metaclass to capture failures in worker classes."""

    def __new__(cls, name: str, bases: tuple[type], attrs: dict[str, Any]):
        """Wrap the function to catch SystemExit exceptions."""
        for attr_name, attr_value in attrs.items():
            if callable(attr_value):
                attrs[attr_name] = cls._catch_failure_for_cls_func(
                    name, attr_name, attr_value
                )
        step_methods = set(attrs.get("_process_step_methods", ()))
        for base in bases:
            for ancestor in base.__mro__:
                methods = ancestor.__dict__.get("_process_step_methods")
                if methods is not None:
                    step_methods.update(methods)
                    break
        for method_name in step_methods:
            method = attrs.get(method_name)
            if callable(method):
                attrs[method_name] = cls._wrap_step_method(method)
        return super().__new__(cls, name, bases, attrs)

    @classmethod
    def _catch_failure_for_cls_func(cls, cls_name, func_name: str, func: Callable):
        """Wrap a try...except SystemExit block around the class function calls."""
        # Get all callable methods of the WorkerGroup class and the Worker class
        if func_name.startswith("_") and func_name != "__init__":
            return func

        # staticmethod is callable on Python 3.10+, and wrapping it into a plain
        # function would let the class rebind self onto its first argument.
        if isinstance(func, staticmethod):
            return staticmethod(
                cls._catch_failure_for_cls_func(cls_name, func_name, func.__func__)
            )

        def func_wrapper(func: Callable):
            @functools.wraps(func)
            def sync_func(*args, **kwargs):
                try:
                    return func(*args, **kwargs)
                except SystemExit:
                    # Catch SystemExit and log the error
                    raise RuntimeError(
                        f"SystemExit caught in {cls_name}'s function {func.__name__}, traceback is below: {traceback.format_exc()}"
                    )

            @functools.wraps(func)
            async def async_func(*args, **kwargs):
                try:
                    return await func(*args, **kwargs)
                except SystemExit:
                    # Catch SystemExit and log the error
                    raise RuntimeError(
                        f"SystemExit caught in {cls_name}'s function {func.__name__}, traceback is below: {traceback.format_exc()}"
                    )

            if inspect.iscoroutinefunction(func):
                return async_func
            elif inspect.isasyncgenfunction(func):
                raise NotImplementedError(
                    f"Async generator function {func.__name__} is not supported when CATCH_FAILURE is enabled."
                )
            else:
                return sync_func

        return func_wrapper(func)

    @classmethod
    def _wrap_step_method(cls, func: Callable):
        """Run a declared worker step method inside its step-monitoring scope."""

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(self, *args, **kwargs):
                with self._step_scope() as result_box:
                    result = await func(self, *args, **kwargs)
                    result_box["result"] = result
                return result

            return async_wrapper

        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            with self._step_scope() as result_box:
                result = func(self, *args, **kwargs)
                result_box["result"] = result
            return result

        return wrapper


class Worker(metaclass=WorkerMeta):
    """Class representing a remote process or worker.

    Inheriting `Worker` will grant your worker or processor class the ability to run remotely and communicate with other workers in the cluster.
    Also, essential environment variables like MASTER_ADDR, MASTER_PORT, RANK, LOCAL_RANK, WORLD_SIZE will be set automatically.
    This allows easy creation of torch process groups and distributed training.

    The following example shows how to use the Worker class to create a simple distributed worker that can run on multiple GPUs and nodes.

    Example::

        >>> import torch
        >>> from rlinf.scheduler import Cluster, Worker
        >>>
        >>> class MyWorker(Worker):
        ...     def __init__(self):
        ...         super().__init__()
        ...
        ...     def initialize(self):
        ...         torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        ...         if not torch.distributed.is_initialized():
        ...             torch.distributed.init_process_group(backend="nccl")
        ...
        ...         test_tensor = torch.ones(
        ...             size=(1, 1), dtype=torch.float32, device=torch.cuda.current_device()
        ...         )
        ...         torch.distributed.all_reduce(test_tensor)
        ...         return test_tensor
        ...
        ...     def hello(self):
        ...         return self._rank
        >>>
        >>> cluster = Cluster(num_nodes=1)
        >>> my_worker_group = MyWorker.create_group().launch(cluster=cluster, name="my_worker_group")
        >>> my_worker_group.initialize().wait()[0]
        tensor([[4.]], device='cuda:0')
        >>> # This will execute the hello method only on ranks 0 and 1.
        >>> my_worker_group.execute_on(0, 3).hello().wait()
        [0, 3]

    The following example shows the communication capabilities of the Worker class.

    Example::

        >>> import asyncio
        >>> import torch
        >>> from rlinf.scheduler import Cluster, Worker
        >>> SEND_GROUP_NAME = "send_worker_group"
        >>> RECV_GROUP_NAME = "recv_worker_group"
        >>>
        >>> class SendWorker(Worker):
        ...     def __init__(self):
        ...         super().__init__()
        ...
        ...     def hello_recv(self):
        ...         # 1. Send a message (string or any serializable object) to the RecvWorker group with the same rank as this SendWorker worker.
        ...         msg = f"Hello from SendWorker Rank {self._rank}!"
        ...         self.send(msg, dst_group_name=RECV_GROUP_NAME, dst_rank=self._rank)
        ...
        ...         # 2. Receive a reply from the RecvWorker group with the same rank.
        ...         reply = self.recv(
        ...             src_group_name=RECV_GROUP_NAME, src_rank=self._rank
        ...         )
        ...
        ...         # 3. The send/recv APIs can also handle tensor, list of tensors and dict of tensors.
        ...         torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        ...         dst_rank = (
        ...             self._rank + 1
        ...         ) % self._world_size  # Send to the next rank in the group
        ...         tensor = torch.ones(
        ...             size=(1, 1),
        ...             dtype=torch.float32,
        ...             device=torch.cuda.current_device(),
        ...         )
        ...         self.send(tensor, dst_group_name=RECV_GROUP_NAME, dst_rank=dst_rank)
        ...
        ...         tensor_list = [
        ...             torch.tensor(
        ...                 1.0, dtype=torch.float32, device=torch.cuda.current_device()
        ...             )
        ...             for _ in range(4)
        ...         ]
        ...         self.send(
        ...             tensor_list, dst_group_name=RECV_GROUP_NAME, dst_rank=dst_rank
        ...         )
        ...
        ...         tensor_dict = {
        ...             "tensor1": torch.tensor(
        ...                 2.0, dtype=torch.float32, device=torch.cuda.current_device()
        ...             ),
        ...             "tensor2": torch.tensor(
        ...                 3.0, dtype=torch.float32, device=torch.cuda.current_device()
        ...             ),
        ...         }
        ...         self.send(
        ...             tensor_dict, dst_group_name=RECV_GROUP_NAME, dst_rank=dst_rank
        ...         )
        ...
        ...         # 4. Send tensor directly without metadata overhead if you already know the tensor shape and dtype at the recv side
        ...         tensor = torch.ones(
        ...             size=(2, 1),
        ...             dtype=torch.float32,
        ...             device=torch.cuda.current_device(),
        ...         )
        ...         self.send_tensor(
        ...             tensor, dst_group_name=RECV_GROUP_NAME, dst_rank=dst_rank
        ...         )
        ...
        ...     def hello_recv_async(self):
        ...         # 1. Send a tensor asynchronously to the RecvWorker group with the next rank.
        ...         dst_rank = (self._rank + 1) % self._world_size
        ...         tensor = torch.ones(
        ...             size=(3, 1),
        ...             dtype=torch.float32,
        ...             device=torch.cuda.current_device(),
        ...         )
        ...         async_send_work = self.send(
        ...             tensor,
        ...             dst_group_name=RECV_GROUP_NAME,
        ...             dst_rank=dst_rank,
        ...             async_op=True,
        ...         )
        ...         async_send_work.wait()  # Wait for the async send to complete
        ...
        ...         # 2. Send a tensor asynchronously and use asyncio to wait for the operation to complete.
        ...         async def send_tensor_async():
        ...             dst_rank = (self._rank + 1) % self._world_size
        ...             tensor = torch.ones(
        ...                 size=(4, 1),
        ...                 dtype=torch.float32,
        ...                 device=torch.cuda.current_device(),
        ...             )
        ...             async_send_work = self.send(
        ...                 tensor,
        ...                 dst_group_name=RECV_GROUP_NAME,
        ...                 dst_rank=dst_rank,
        ...                 async_op=True,
        ...             )
        ...             await async_send_work.async_wait()
        ...
        ...         asyncio.run(send_tensor_async())
        >>>
        >>> class RecvWorker(Worker):
        ...     def __init__(self):
        ...         super().__init__()
        ...
        ...     def hello_recv(self):
        ...         # 1. Receive a message from the SendWorker worker group with the same rank.
        ...         msg = self.recv(src_group_name=SEND_GROUP_NAME, src_rank=self._rank)
        ...
        ...         # 2. Send a reply back to the SendWorker worker group with the same rank.
        ...         reply = f"Hello from RecvWorker Rank {self._rank}!"
        ...         self.send(
        ...             reply, dst_group_name=SEND_GROUP_NAME, dst_rank=self._rank
        ...         )
        ...
        ...         # 3. Receive a tensor, tensor list and tensor dict from the SendWorker worker group with the same rank.
        ...         torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        ...         src_rank = (
        ...             self._rank - 1
        ...         ) % self._world_size  # Receive from the previous rank in the group
        ...         tensor = self.recv(
        ...             src_group_name=SEND_GROUP_NAME, src_rank=src_rank
        ...         )
        ...         tensor_list = self.recv(
        ...             src_group_name=SEND_GROUP_NAME, src_rank=src_rank
        ...         )
        ...         tensor_dict = self.recv(
        ...             src_group_name=SEND_GROUP_NAME, src_rank=src_rank
        ...         )
        ...
        ...         # 4. In-place receive tensor directly without metadata overhead
        ...         tensor = torch.empty(
        ...             size=(2, 1),
        ...             dtype=torch.float32,
        ...             device=torch.cuda.current_device(),
        ...         )
        ...         self.recv_tensor(
        ...             tensor, src_group_name=SEND_GROUP_NAME, src_rank=src_rank
        ...         )
        ...
        ...     def hello_recv_async(self):
        ...         # 1. Receive a tensor asynchronously from the SendWorker group with the next rank.
        ...         src_rank = (self._rank - 1) % self._world_size
        ...         async_recv_work = self.recv(
        ...             src_group_name=SEND_GROUP_NAME, src_rank=src_rank, async_op=True
        ...         )
        ...         tensor = async_recv_work.wait()
        ...
        ...         # 2. Receive a tensor asynchronously and use asyncio to wait for the operation to complete.
        ...         async def recv_tensor_async():
        ...             src_rank = (self._rank - 1) % self._world_size
        ...             async_recv_work = self.recv(
        ...                 src_group_name=SEND_GROUP_NAME,
        ...                 src_rank=src_rank,
        ...                 async_op=True,
        ...             )
        ...             tensor = await async_recv_work.async_wait()
        ...
        ...         asyncio.run(recv_tensor_async())
        >>>
        >>> cluster = Cluster(num_nodes=1)
        >>> send_group = SendWorker.create_group().launch(cluster=cluster, name=SEND_GROUP_NAME)
        >>> recv_group = RecvWorker.create_group().launch(cluster=cluster, name=RECV_GROUP_NAME)
        >>> res = send_group.hello_recv()
        >>> res = recv_group.hello_recv().wait()
        >>> res = send_group.hello_recv_async()
        >>> res = recv_group.hello_recv_async().wait()

    """

    PID = None
    cfg: Any = None
    perf_monitor: bool | None = None
    _process_step_methods: tuple[str, ...] = ("run_training",)
    _process_monitor_kwargs: dict[str, Any] = {
        "memory_prefix": "mem_",
        "cpu_prefix": "",
    }
    _step_scope_depth: int = 0
    current_worker = None
    logging.basicConfig()
    logger = logging.getLogger(Cluster.SYS_NAME)
    logger.setLevel(Cluster.LOGGING_LEVEL)
    accelerator_type = AcceleratorUtil.get_accelerator_type()
    torch_platform = AcceleratorUtil.get_torch_platform(accelerator_type)
    torch_device_type = AcceleratorUtil.get_device_type(accelerator_type)

    def __new__(cls, *args, **kwargs):
        """Create a new instance of the Worker class."""
        instance = super().__new__(cls)

        cluster_node_rank = os.environ.get("CLUSTER_NODE_RANK", None)

        # ray.remote initializes the class with the ActorClass wrapper locally first (not in a remote process),
        # which doesn't have the environment variables set.
        if cluster_node_rank is not None and "ActorClass(" not in cls.__name__:
            instance._env_setup_before_init()
            # Handle OS signals for better debuggability
            # Ray new the class in main thread but call __init__ in worker thread if it's an Actor with async functions
            # Since signal handlers must be registered in main thread, we call the registration in __new__
            instance._register_signal_handlers()
            instance._enable_ptrace()

        return instance

    def _env_setup_before_init(self):
        """Set up distributed Worker environments."""
        # These are required env_vars necessary for both Ray Worker and non-Ray Worker
        # For non-ray workers, these are reset in the __init__ method
        self._rank = int(os.environ.get("RANK", "-1"))
        self._worker_name = os.environ.get("WORKER_NAME", None)
        self._world_size = int(os.environ.get("WORLD_SIZE", "-1"))
        if self._worker_name is not None:
            self._worker_address = WorkerAddress.from_name(self._worker_name)

        # These are not required env_vars, but are set by Ray Worker for convenience
        self._cluster_node_rank = int(os.environ.get("CLUSTER_NODE_RANK", -1))
        self._accelerator_type = AcceleratorType(
            os.environ.get("ACCELERATOR_TYPE", str(AcceleratorType.NO_ACCEL.value))
        )
        self._accelerator_model = os.environ.get("ACCELERATOR_MODEL", "")
        self._local_accelerator_rank = int(os.environ.get("LOCAL_ACCELERATOR_RANK", -1))
        self._node_local_rank = int(os.environ.get("NODE_LOCAL_RANK", -1))
        self._node_local_world_size = int(os.environ.get("NODE_LOCAL_WORLD_SIZE", -1))
        Worker.accelerator_type = self._accelerator_type
        Worker.torch_device_type = AcceleratorUtil.get_device_type(
            self._accelerator_type
        )
        Worker.torch_platform = AcceleratorUtil.get_torch_platform(
            self._accelerator_type
        )
        self.accelerator_type = Worker.accelerator_type
        self.torch_device_type = Worker.torch_device_type
        self.torch_platform = Worker.torch_platform
        AcceleratorUtil.setup_worker_torch(self._accelerator_type)

        self._actor = None
        self._has_initialized = False
        self._timer_metrics: dict[str, float] = {}

        # Load user-provided extension modules (e.g., for registering custom envs/models)
        self._load_user_extensions()

    def _load_user_extensions(self):
        """Load extension modules specified via EXT_MODULE environment variable.

        This allows users to register custom environments, models, or other extensions
        without patching.
        The extension module should have a `register()` function that performs the necessary registrations.

        The module's register() function will be called once per Worker process.
        """
        load_user_extension_module(logger=Worker.logger)

    def __init__(
        self,
        parent_address: Optional[WorkerAddress] = None,
        world_size: Optional[int] = None,
        rank: Optional[int] = None,
        auto_recovery: Optional[bool] = None,
    ):
        """Initialize the Worker with the given parent address and world size.

        Only non-Ray workers should provide parent_address, world_size and rank. For example, when a Worker is created via multiprocessing by another Worker, the parent address, world size and rank should be provided.

        Args:
            parent_address (Optional[WorkerAddress]): The address of the parent worker. This is used to set up the WorkerAddress for this worker.
            world_size (Optional[int]): The total number of workers in the group. If not provided, it will be set to the environment variable WORLD_SIZE.
            rank (Optional[int]): The rank of this worker in the group. If not provided, it will be set to the environment variable RANK.
            auto_recovery (Optional[bool]): Whether the worker owner automatically restarts crashed ranks. Defaults to the ``AUTO_RECOVERY`` worker environment variable.

        """
        # Unique incarnation ID – distinguishes this actor from a previous
        # actor spawned at the same WorkerAddress after scale-down/up.
        self._unique_id = os.environ.get("WORKER_UNIQUE_ID") or uuid.uuid4().hex[:8]
        # Monotonic per-address slot generation assigned by WorkerManager.
        self._generation: int = 0
        self._auto_recovery = (
            bool(auto_recovery)
            if auto_recovery is not None
            else os.environ.get("AUTO_RECOVERY", "0") == "1"
        )

        if rank is not None and parent_address is not None and world_size is not None:
            # The Worker is not a Ray actor
            self._rank = rank
            self._worker_address = parent_address.get_child_address(rank)
            self._world_size = world_size
            self._worker_name = self._worker_address.get_name()
            # Forked process might inherit the environment variable RAY_ACTOR, but it is not a Ray actor.
            self._is_ray_actor = False
        else:
            self._is_ray_actor = True

        if self._is_ray_actor and not hasattr(self, "_local_accelerator_rank"):
            raise RuntimeError(
                "You may have mistakenly initialized the Worker class directly without `create_group` and `launch`. Please ensure a worker class is not instantiated on the main process directly like `Worker()`, but `Worker.create_group().launch()`."
            )

        Worker.PID = os.getpid()
        self._thread = threading.current_thread()
        self._stacklevel = 4 if self._is_ray_actor else 3

        # Reset Cluster.NAMESPACE for this Worker process according to the environment variable
        namespace = os.environ.get("CLUSTER_NAMESPACE", None)
        assert namespace is not None, (
            "CLUSTER_NAMESPACE environment variable must be set before initializing Worker."
        )
        Cluster.NAMESPACE = namespace

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init(
                address="auto",
                namespace=Cluster.NAMESPACE,
                logging_level=Cluster.LOGGING_LEVEL,
            )

        if self._is_ray_actor and parent_address is not None:
            # The Worker is a Ray actor launched inside a Worker
            self._worker_address = parent_address.get_child_address(self._rank)
            self._worker_name = self._worker_address.get_name()
            os.environ["WORKER_NAME"] = self._worker_name
        self._group_name = self._worker_address.get_parent_address().get_name()

        # Initialize global locks
        from .lock import DeviceLock, PortLock

        self._device_lock = DeviceLock(self)
        self._port_lock = PortLock(self)

        # Setup local rank and world size
        self._setup_local_rank_world_size()

        # Setup accelerator ID
        self._setup_accelerator_info()

        # Configure logging
        self._setup_logging()

        # Setup node group and hardware ranks
        self._setup_hardware()

        # Setup worker info
        self._node_port: Optional[int] = None
        self._setup_worker_info()

        # Init ray and managers
        self._worker_manager = None
        self._rendezvous: Optional[ClusterRendezvous] = None
        self._http_servers: dict[str, HTTPServer] = {}
        self._registered_http_servers: dict[str, str] = {}
        self._http_clients: dict[str, HTTPClient] = {}
        self._setup_managers()

        # Setup MASTER_ADDR and MASTER_PORT
        self._setup_master_address_and_port()

        # Setup communication envs
        self._setup_comm_envs()
        self._setup_collective_resources()

        self._lock = threading.Lock()
        self._comm_lock = _TrackedRLock()
        self._death_handler_lock = threading.Lock()
        self._pending_death_peers: dict[WorkerAddress, int] = {}
        # Local cmd queue for self-dispatched peer-liveness checks; deduplicated per group_name.
        self._self_dispatch_lock = threading.Lock()
        self._self_dispatched_groups: set[str] = set()
        self._self_cmd_queue: "collections.deque[WorkerCMD]" = collections.deque()

        # Records handled (peer, incarnation) pairs so duplicate death notifications are no-ops.
        self._handled_dead_unique_ids: dict[WorkerAddress, set[str]] = {}

        # Worker Command Dispatcher
        self._cmd_manager: "CommandManager" = None
        self._cmd_dispatcher_lock = threading.Lock()
        self._cmd_dispatcher_stop_event = threading.Event()
        self._cmd_dispatcher_thread: Optional[threading.Thread] = None

        # Hardware-stats sampler, started on demand by the runner via group RPC.
        # Captured on the caller's thread before the sampler starts because
        # current_device() is thread-local; a later sampler thread would see 0.
        self._hardware_sample_device: Optional[int] = None
        self._hardware_monitor = HardwareMonitor(
            sample_fn=lambda: self._sample_hardware_once(),
            log_warning=self.log_warning,
            name=f"{self._worker_name}-hw-monitor",
        )
        self._step_scope_depth = 0
        self._process_metrics_lock = threading.Lock()
        self._process_metrics: collections.deque[dict[str, float]] = collections.deque(
            maxlen=4096
        )

        Worker.current_worker = self
        self._start_cmd_dispatcher()
        self._has_initialized = True

    @property
    def has_accelerator(self) -> bool:
        """Whether the worker has been allocated with accelerators."""
        return self._accelerator_type != AcceleratorType.NO_ACCEL

    @property
    def worker_address(self) -> WorkerAddress:
        """Get the WorkerAddress of the worker.

        This is used to identify the worker in the WorkerGroup.
        """
        return self._worker_address

    @property
    def worker_info(self) -> "WorkerInfo":
        """Get the WorkerInfo of the worker."""
        return self._worker_info

    @property
    def generation(self) -> int:
        """Return the monotonic slot generation assigned to this worker."""
        return self._generation

    @property
    def manager_proxy(self):
        """Get the WorkerManager proxy.

        This is used to interact with the WorkerManager and register the worker.
        """
        return self._worker_manager

    @property
    def device_lock(self):
        """Get the DeviceLock instance for this worker."""
        return self._device_lock

    @property
    def hardware_type(self) -> str:
        """Get the hardware type of the current worker.

        Returns:
            str: The hardware type of the current worker.
        """
        return self._node_group.hardware_type

    @property
    def hardware_infos(self) -> list[HardwareInfo]:
        """Get the hardware information of the current worker.

        Returns:
            list[HardwareInfo]: The list hardware information assigned to the current worker.
        """
        infos = []
        for local_hw_rank in self._local_hardware_ranks:
            infos.append(
                self._node_group.get_hardware_infos(self._cluster_node_rank)[
                    local_hw_rank
                ]
            )
        return infos

    @classmethod
    def create_group(
        cls: type[WorkerClsType], *args, **kwargs
    ) -> "WorkerGroup[WorkerClsType] | WorkerClsType":
        """Create a worker group with the class arguments.

        Args:
            args: The positional arguments of the class.
            kwargs: The keyword arguments of the class.
        """
        from .worker_group import WorkerGroup

        return WorkerGroup(cls, args, kwargs)

    @classmethod
    def get_public_worker_methods(cls) -> dict[str, str]:
        """Return public callable methods reachable on the worker class, including base Worker methods."""
        methods: dict[str, str] = {}
        for klass in cls.__mro__:
            if klass is object:
                continue
            for method_name, attr_value in vars(klass).items():
                if method_name in methods:
                    continue
                if method_name.startswith("_") or not callable(attr_value):
                    continue
                methods[method_name] = method_name
        return methods

    @classmethod
    def python_interpreter_for_rank(
        cls, rank: int, world_size: int, /, *args, **kwargs
    ) -> str | None:
        """Return the interpreter for one worker, or ``None`` for the node's.

        Subclasses may override this hook to select a custom ``py_executable``
        per Ray actor rank.
        """
        del rank, world_size, args, kwargs
        return None

    @overload
    def send(
        self,
        object: torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor] | Any,
        dst_group_name: str,
        dst_rank: int | list[int],
        async_op: Literal[True],
        options: Optional["ConnectionOptions"] = None,
        piggyback_payload: Optional[Any] = None,
    ) -> "AsyncFuncWork": ...

    @overload
    def send(
        self,
        object: torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor] | Any,
        dst_group_name: str,
        dst_rank: int | list[int],
        async_op: Literal[False] = False,
        options: Optional["ConnectionOptions"] = None,
        piggyback_payload: Optional[Any] = None,
    ) -> None: ...

    @overload
    def send(
        self,
        object: torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor] | Any,
        dst_group_name: str,
        dst_rank: int | list[int],
        async_op: bool,
        options: Optional["ConnectionOptions"] = None,
        piggyback_payload: Optional[Any] = None,
    ) -> Optional["AsyncFuncWork"]: ...

    def send(
        self,
        object: torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor] | Any,
        dst_group_name: str,
        dst_rank: int | list[int],
        async_op: bool = False,
        options: Optional["ConnectionOptions"] = None,
        piggyback_payload: Optional[Any] = None,
    ) -> Optional["AsyncFuncWork"]:
        """Send an object to a specific worker address.

        Supports bare tensors, tensor containers, dataclasses, and arbitrary
        nested structures mixing CPU tensors, accelerator tensors, NumPy arrays,
        and scalars. CPU payloads transfer over the CPU plane and accelerator
        tensors transfer over the accelerator plane (CUDA IPC or CCL).

        .. note::
            Do not mix send with recv_tensor

        .. note::
            When transferring GPU objects, the first send needs to be paired with a recv at the other end. Calling async send or recv first at both ends will result in communication hang, because CCL communicators are established lazily on first use.

        .. note::
            This method is not thread safe.

        Args:
            object (torch.Tensor | List[torch.Tensor] | Dict[str, torch.Tensor] | Any): The object to send.
            dst_group_name (str): The name of the destination worker group.
            dst_rank (int | List[int]): The rank or list of ranks in the destination worker group to send the object to.
            async_op (bool): Whether to perform the operation asynchronously.
            options (Optional[ConnectionOptions]): Optional transport options applied when the connection is first initialized. Must match the recv side.
            piggyback_payload (Optional[Any]): Optional payload piggybacked on the send operation.

        Returns:
            Optional[AsyncWork]: An AsyncWork object if async_op is True, otherwise None.

        """
        dst_addr = WorkerAddress(dst_group_name, ranks=dst_rank)
        return self._run_connection_op_with_retry(
            worker_addresses=[self._worker_address, dst_addr],
            operation=lambda: self._get_peer_connection(dst_addr).send(
                object=object,
                async_op=async_op,
                options=options,
                piggyback_payload=piggyback_payload,
            ),
            retry_on_peer_death=bool(
                options is not None and options.retry_on_peer_death
            ),
        )

    @overload
    def recv(
        self,
        src_group_name: str,
        src_rank: int | list[int],
        async_op: Literal[True],
        options: Optional["ConnectionOptions"] = None,
    ) -> "AsyncFuncWork": ...

    @overload
    def recv(
        self,
        src_group_name: str,
        src_rank: int | list[int],
        async_op: Literal[False] = False,
        options: Optional["ConnectionOptions"] = None,
    ) -> Any: ...

    @overload
    def recv(
        self,
        src_group_name: str,
        src_rank: int | list[int],
        async_op: bool,
        options: Optional["ConnectionOptions"] = None,
    ) -> Any: ...

    def recv(
        self,
        src_group_name: str,
        src_rank: int | list[int],
        async_op: bool = False,
        options: Optional["ConnectionOptions"] = None,
    ) -> Any:
        """Out-of-place receive of an object from a specific worker address.

        .. note::
            Do not mix recv with send_tensor

        .. note::
            When transferring GPU objects, the first send needs to be paired with a recv at the other end. Calling async send or recv first at both ends will result in communication hang, because CCL communicators are established lazily on first use.

        .. note::
            This method is not thread safe.

        Args:
            src_group_name (str): The name of the source worker group.
            src_rank (int | List[int]): The rank or list of ranks in the source worker group to receive the object from.
            async_op (bool): Whether to perform the operation asynchronously.
            options (Optional[ConnectionOptions]): Optional transport options applied when the connection is first initialized. Must match the send side.

        Returns:
            AsyncWork | torch.Tensor | List[torch.Tensor] | Dict[str, torch.Tensor] | Any: An AsyncWork object if async_op is True, otherwise the received object (or ``(object, piggyback_payload)`` when piggybacked).
        """
        src_addr = WorkerAddress(src_group_name, ranks=src_rank)
        return self._run_connection_op_with_retry(
            worker_addresses=[self._worker_address, src_addr],
            operation=lambda: self._get_peer_connection(src_addr).recv(
                async_op=async_op, options=options
            ),
            retry_on_peer_death=bool(
                options is not None and options.retry_on_peer_death
            ),
        )

    @overload
    def send_tensor(
        self,
        tensor: torch.Tensor,
        dst_group_name: str,
        dst_rank: int | list[int],
        async_op: Literal[True],
        options: Optional["ConnectionOptions"] = None,
    ) -> "AsyncFuncWork": ...

    @overload
    def send_tensor(
        self,
        tensor: torch.Tensor,
        dst_group_name: str,
        dst_rank: int | list[int],
        async_op: Literal[False] = False,
        options: Optional["ConnectionOptions"] = None,
    ) -> None: ...

    @overload
    def send_tensor(
        self,
        tensor: torch.Tensor,
        dst_group_name: str,
        dst_rank: int | list[int],
        async_op: bool,
        options: Optional["ConnectionOptions"] = None,
    ) -> Optional["AsyncFuncWork"]: ...

    def send_tensor(
        self,
        tensor: torch.Tensor,
        dst_group_name: str,
        dst_rank: int | list[int],
        async_op: bool = False,
        options: Optional["ConnectionOptions"] = None,
    ) -> Optional["AsyncFuncWork"]:
        """Send a single contiguous tensor directly without metadata overhead.

        .. note::
            Do not mix send_tensor with recv

        .. note::
            This method is not thread safe.

        Args:
            tensor (torch.Tensor): The tensor to send.
            dst_group_name (str): The name of the destination worker group.
            dst_rank (int | List[int]): The rank or list of ranks in the destination worker group to send the tensor to.
            async_op (bool): Whether to perform the operation asynchronously.
            options (Optional[ConnectionOptions]): Optional transport options applied when the connection is first initialized. Must match the recv side.

        Returns:
            Optional[AsyncWork]: An AsyncWork object if async_op is True, otherwise None.

        """
        dst_addr = WorkerAddress(dst_group_name, ranks=dst_rank)
        return self._run_connection_op_with_retry(
            worker_addresses=[self._worker_address, dst_addr],
            operation=lambda: self._get_peer_connection(dst_addr).send_tensor(
                tensor=tensor, async_op=async_op, options=options
            ),
            retry_on_peer_death=bool(
                options is not None and options.retry_on_peer_death
            ),
        )

    @overload
    def recv_tensor(
        self,
        tensor: torch.Tensor,
        src_group_name: str,
        src_rank: int | list[int],
        async_op: Literal[True],
        options: Optional["ConnectionOptions"] = None,
    ) -> "AsyncFuncWork": ...

    @overload
    def recv_tensor(
        self,
        tensor: torch.Tensor,
        src_group_name: str,
        src_rank: int | list[int],
        async_op: Literal[False] = False,
        options: Optional["ConnectionOptions"] = None,
    ) -> None: ...

    @overload
    def recv_tensor(
        self,
        tensor: torch.Tensor,
        src_group_name: str,
        src_rank: int | list[int],
        async_op: bool,
        options: Optional["ConnectionOptions"] = None,
    ) -> Optional["AsyncFuncWork"]: ...

    def recv_tensor(
        self,
        tensor: torch.Tensor,
        src_group_name: str,
        src_rank: int | list[int],
        async_op: bool = False,
        options: Optional["ConnectionOptions"] = None,
    ) -> Optional["AsyncFuncWork"]:
        """In-place receive of a single preallocated contiguous tensor.

        .. note::
            Do not mix recv_tensor with send

        .. note::
            This method is not thread safe.

        Args:
            tensor (torch.Tensor): Preallocated destination tensor with matching shape and dtype.
            src_group_name (str): The name of the source worker group.
            src_rank (int | List[int]): The rank or list of ranks in the source worker group to receive the tensor from.
            async_op (bool): Whether to perform the operation asynchronously.
            options (Optional[ConnectionOptions]): Optional transport options applied when the connection is first initialized. Must match the send side.

        Returns:
            Optional[AsyncWork]: An AsyncWork object if async_op is True, otherwise None.

        """
        src_addr = WorkerAddress(src_group_name, ranks=src_rank)
        return self._run_connection_op_with_retry(
            worker_addresses=[self._worker_address, src_addr],
            operation=lambda: self._get_peer_connection(src_addr).recv_tensor(
                tensor=tensor, async_op=async_op, options=options
            ),
            retry_on_peer_death=bool(
                options is not None and options.retry_on_peer_death
            ),
        )

    @overload
    def broadcast(
        self,
        object: Optional[Any] = None,
        groups: Optional[
            list[tuple[str, list[int] | list[tuple[int]] | tuple[int] | int]]
        ] = None,
        src: Optional[tuple[str, tuple[int] | int]] = None,
        async_op: Literal[False] = False,
        options: Optional["ConnectionOptions"] = None,
    ) -> Any: ...

    @overload
    def broadcast(
        self,
        object: Optional[Any] = None,
        groups: Optional[
            list[tuple[str, list[int] | list[tuple[int]] | tuple[int] | int]]
        ] = None,
        src: Optional[tuple[str, tuple[int] | int]] = None,
        *,
        async_op: Literal[True],
        options: Optional["ConnectionOptions"] = None,
    ) -> "AsyncFuncWork": ...

    @overload
    def broadcast(
        self,
        object: Optional[Any],
        groups: Optional[
            list[tuple[str, list[int] | list[tuple[int]] | tuple[int] | int]]
        ],
        src: Optional[tuple[str, tuple[int] | int]],
        async_op: Literal[True],
        options: Optional["ConnectionOptions"] = None,
    ) -> "AsyncFuncWork": ...

    @overload
    def broadcast(
        self,
        object: Optional[Any] = None,
        groups: Optional[
            list[tuple[str, list[int] | list[tuple[int]] | tuple[int] | int]]
        ] = None,
        src: Optional[tuple[str, tuple[int] | int]] = None,
        async_op: bool = False,
        options: Optional["ConnectionOptions"] = None,
    ) -> Any: ...

    def broadcast(
        self,
        object: Optional[Any] = None,
        groups: Optional[
            list[tuple[str, list[int] | list[tuple[int]] | tuple[int] | int]]
        ] = None,
        src: Optional[tuple[str, tuple[int] | int]] = None,
        async_op: bool = False,
        options: Optional["ConnectionOptions"] = None,
    ) -> Any:
        """Broadcast an object across workers in one or more groups.

        The source is the first worker address in the expanded group list.
        The index in the expanded list is the rank in the communication group.
        All participating workers must call this method with identical arguments.

        Args:
            object (Any): The object to broadcast on the source worker. For non-src ranks, this is typically None.
            groups: The participating groups with ranks. Each element must be a (group_name, ranks) tuple where ranks is either a single int (one worker of the rank), a list of ints (multiple workers of the same group), a tuple of ints (one worker of the rank path), or a list of tuples of ints (multiple workers of the rank paths of the same group).
            src: The source group and rank. If not provided, the source will be the first worker address in the expanded group list.
            async_op (bool): Whether to perform the operation asynchronously.
            options (Optional[ConnectionOptions]): Optional connection transport options.

        Returns:
            AsyncWork | Any: An AsyncWork object if async_op is True, otherwise the
            broadcast object.
        """
        if groups is None:
            raise ValueError("groups must be provided with explicit ranks.")
        if not isinstance(groups, list):
            raise TypeError("groups must be a list of (group_name, rank) tuples.")
        if len(groups) == 0:
            raise ValueError("groups must contain at least one entry.")

        worker_addresses: list[WorkerAddress] = []
        for entry in groups:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError(
                    "Each groups entry must be a (group_name, ranks) tuple."
                )
            group_name, ranks = entry
            if not isinstance(group_name, str):
                raise TypeError(
                    f"group_name must be a string. But got {type(group_name)}."
                )
            if isinstance(ranks, list):
                if len(ranks) == 0:
                    raise ValueError("ranks list must not be empty.")
                if not all(
                    isinstance(rank, int) or isinstance(rank, tuple) for rank in ranks
                ):
                    raise TypeError(
                        f"All ranks must be integers or tuples. But got {type(ranks)}."
                    )
                for rank in ranks:
                    worker_addresses.append(WorkerAddress(group_name, ranks=rank))
            elif isinstance(ranks, int) or isinstance(ranks, tuple):
                worker_addresses.append(WorkerAddress(group_name, ranks=ranks))
            else:
                raise TypeError(
                    f"ranks must be an int, tuple, list[int], list[tuple[int]]. But got {type(ranks)}."
                )

        if not worker_addresses:
            return object

        if self._worker_address not in worker_addresses:
            raise ValueError(
                f"Worker {self._worker_address.get_name()} is not part of the broadcast group."
            )

        # Get the src addr before sorting
        if src is not None:
            src_group_name, src_ranks = src
            if not isinstance(src_group_name, str):
                raise TypeError(
                    f"src_group_name must be a string. But got {type(src_group_name)}."
                )
            if not isinstance(src_ranks, int) and not isinstance(src_ranks, tuple):
                raise TypeError(
                    f"src_ranks must be an int or tuple. But got {type(src_ranks)}."
                )
            src_addr = WorkerAddress(src_group_name, ranks=src_ranks)
        else:
            src_addr = worker_addresses[0]
        with self._lock:
            worker_addresses.sort()
        return self._run_connection_op_with_retry(
            worker_addresses=worker_addresses,
            operation=lambda: self._get_or_create_connection(
                worker_addresses
            ).broadcast(
                object=object,
                src_addr=src_addr,
                async_op=async_op,
                options=options,
            ),
            retry_on_peer_death=bool(
                options is not None and options.retry_on_peer_death
            ),
            conn_name=self._rendezvous.default_name(worker_addresses),
        )

    def create_channel(
        self,
        channel_name: str,
        maxsize: int = 0,
        distributed: bool = False,
        node_rank: Optional[int] = None,
        local: bool = False,
        auto_recovery: bool = False,
    ):
        """Create a new channel with the specified placement rank and maximum size.

        Args:
            channel_name (str): The name of the channel.
            maxsize (int): The maximum size of the channel queue. Defaults to 0 (unbounded).
            distributed (bool): Whether the channel should be distributed. A distributed channel creates a distributed worker on each node, and routes communications to the channel worker on the same node as the current worker, benefitting from the locality of the data. The routing is based on the key of the put/get APIs. So if you expect the key to be randomly distributed, you should set this to False to avoid unnecessary routing overhead.
            node_rank (int): The node to place the channel on. Only valid when distributed is False. Defaults to None, which places the channel on the creating worker's node.
            local (bool): Create the channel for intra-process communication. A local channel cannot be connected by other workers, and its data cannot be shared among different processes.
            auto_recovery (bool): Whether to monitor and recreate crashed channel actors automatically. Defaults to False.

        Returns:
            Channel: A new instance of the Channel class.

        """
        from ..channel.channel import Channel

        return Channel.create(
            name=channel_name,
            maxsize=maxsize,
            distributed=distributed,
            node_rank=node_rank,
            local=local,
            auto_recovery=auto_recovery,
        )

    def connect_channel(self, channel_name: str) -> "Channel":
        """Connect to an existing channel.

        Args:
            channel_name (str): The name of the channel to connect to.

        Returns:
            Channel: An instance of the Channel class connected to the specified channel.

        """
        from ..channel.channel import Channel

        return Channel.connect(name=channel_name, current_worker=self)

    def _resolve_http_local_device(self) -> torch.device:
        if (
            not self.has_accelerator
            or self.torch_platform is None
            or not self.torch_platform.is_available()
        ):
            return torch.device("cpu")
        is_init_fn = getattr(self.torch_platform, "is_initialized", None)
        if callable(is_init_fn) and is_init_fn():
            idx = int(self.torch_platform.current_device())
        elif self._local_rank >= 0:
            idx = int(self._local_rank)
        else:
            idx = 0
        return torch.device(f"{self.torch_device_type}:{idx}")

    def create_http_server(
        self,
        name: str,
        *,
        host: Optional[str] = None,
        port: int = 0,
        compression: "CompressionCodec" = "none",
        timeout_s: float = 60.0,
        register: bool = False,
    ) -> "HTTPServer":
        """Create a worker-owned :class:`HTTPServer` bound to this worker's node and device.

        When ``register`` is ``True``, the server URL is automatically registered
        in :class:`ConnectionManager` on :meth:`HTTPServer.start` and unregistered
        on :meth:`HTTPServer.close`, allowing peer workers to connect by ``name``
        via :meth:`connect_http_server`.

        Args:
            name: Logical server name unique within this worker (and cluster-wide when ``register=True``).
            host: Optional bind host; defaults to this worker's ``node_ip``.
            port: Bind port; ``0`` chooses an ephemeral port.
            compression: Payload compression codec (``"none"``, ``"lz4"``, or ``"zstd"``).
            timeout_s: Timeout in seconds for upgraded 2-rank connection I/O.
            register: Register the bound URL in :class:`ConnectionManager` when started.

        Returns:
            The created :class:`HTTPServer` ready for route registration and ``await server.start()``.
        """
        from ..connection import HTTPServer

        self._setup_managers()
        if name in self._http_servers:
            raise ValueError(
                f"Worker {self._worker_name} already owns an HTTPServer named {name!r}."
            )
        bind_host = host if host is not None else self._worker_info.node_ip
        local_device = self._resolve_http_local_device()
        on_start = None
        on_close = None
        if register:
            assert self._rendezvous is not None
            conn_mgr = self._rendezvous.connection_manager

            async def _on_start(url: str) -> None:
                advertised_url = url
                if bind_host in ("0.0.0.0", "", "::"):
                    node_ip = self._worker_info.node_ip
                    display_ip = (
                        f"[{node_ip}]"
                        if ":" in node_ip and not node_ip.startswith("[")
                        else node_ip
                    )
                    advertised_url = f"http://{display_ip}:{server.port}"
                self._registered_http_servers[name] = advertised_url
                try:
                    await asyncio.to_thread(
                        conn_mgr.register_http_endpoint, name, advertised_url
                    )
                except BaseException:
                    self._registered_http_servers.pop(name, None)
                    raise

            async def _on_close() -> None:
                self._http_servers.pop(name, None)
                registered_url = self._registered_http_servers.pop(name, None)
                if registered_url is not None:
                    await asyncio.to_thread(
                        conn_mgr.unregister_http_endpoint,
                        name,
                        expected_url=registered_url,
                    )

            on_start = _on_start
            on_close = _on_close
        else:

            def _on_close_local() -> None:
                self._http_servers.pop(name, None)

            on_close = _on_close_local

        server = HTTPServer(
            host=bind_host,
            port=port,
            compression=compression,
            device=local_device,
            timeout_s=timeout_s,
        )
        server._set_lifecycle_hooks(on_start=on_start, on_close=on_close)
        self._http_servers[name] = server
        return server

    def close_http_server(self, name: str) -> Coroutine[Any, Any, None]:
        """Return a coroutine that closes and removes a worker-owned :class:`HTTPServer`.

        Defined as a regular method returning a coroutine (rather than ``async def``)
        so Ray does not force synchronous ``Worker`` subclasses into asyncio actors.
        """
        server = self._http_servers.pop(name, None)

        async def _close() -> None:
            if server is not None:
                await server.close()

        return _close()

    def connect_http_server(
        self,
        url_or_name: str,
        *,
        name: Optional[str] = None,
        transport: "TransportMode" = "auto",
        compression: "CompressionCodec" = "none",
        timeout_s: float = 60.0,
        headers: Optional[dict[str, str]] = None,
    ) -> "HTTPClient":
        """Create a worker-owned :class:`HTTPClient` for a URL or registered service name.

        Args:
            url_or_name: Full HTTP URL (e.g. ``"http://10.0.0.1:8080"``) or a
                service name registered in :class:`ConnectionManager`.
            name: Optional tracking key for :meth:`close_http_client`; defaults to ``url_or_name``.
            transport: Transport mode (``"auto"``, ``"connection"``, ``"ws-stream"``, ``"http-frame"``, ``"http-json"``).
            compression: Payload compression codec (``"none"``, ``"lz4"``, or ``"zstd"``).
            timeout_s: Request and handshake timeout in seconds.
            headers: Optional default HTTP headers.

        Returns:
            A tracked :class:`HTTPClient` bound to this worker's accelerator when available.
        """
        from ..connection import HTTPClient

        self._setup_managers()
        if "://" in url_or_name:
            resolved_url = url_or_name
        else:
            assert self._rendezvous is not None
            resolved_url = self._rendezvous.connection_manager.get_http_endpoint(
                url_or_name
            )
            if resolved_url is None:
                raise KeyError(
                    f"No HTTP server endpoint named {url_or_name!r} is registered in ConnectionManager."
                )

        key = name or url_or_name
        previous_client = self._http_clients.pop(key, None)
        if previous_client is not None:
            try:
                previous_client.close_sync()
            except Exception:
                self.log_warning(
                    f"Failed to close replaced HTTPClient {key!r}:\n{traceback.format_exc()}"
                )
        local_device = self._resolve_http_local_device()
        client = HTTPClient(
            resolved_url,
            transport=transport,
            compression=compression,
            device=local_device,
            timeout_s=timeout_s,
            headers=headers,
        )
        self._http_clients[key] = client
        return client

    def close_http_client(self, name: str) -> Coroutine[Any, Any, None]:
        """Return a coroutine that closes and removes a worker-owned :class:`HTTPClient`."""
        client = self._http_clients.pop(name, None)

        async def _close() -> None:
            if client is not None:
                await client.close()

        return _close()

    def close_all_http(self) -> Coroutine[Any, Any, None]:
        """Return a coroutine that closes all worker-owned HTTP clients and servers."""
        clients = list(self._http_clients.values())
        self._http_clients.clear()
        servers = list(self._http_servers.values())
        self._http_servers.clear()

        async def _close_all() -> None:
            for client in clients:
                await client.close()
            for server in servers:
                await server.close()

        return _close_all()

    @classmethod
    def get_cmd_manager(cls) -> "CommandManager":
        """Return the global command manager used for worker commands."""
        from ..manager import CommandManager

        return CommandManager.get_proxy()

    @classmethod
    def dispatch_worker_cmd(
        cls,
        function_name: str,
        worker_addresses: list[WorkerAddress],
        args: tuple[Any, ...] = (),
        kwargs: Optional[dict[str, Any]] = None,
        request_id: Optional[str] = None,
        no_return: bool = False,
        target_unique_ids: Optional[dict[WorkerAddress, str | None]] = None,
        target_generations: Optional[dict[WorkerAddress, int | None]] = None,
        wait_timeout_s: Optional[float] = None,
    ) -> list[WorkerCMDResponse]:
        """Send a worker command through the global command manager."""
        kwargs = kwargs or {}
        request_id = request_id or uuid.uuid4().hex

        current_worker = Worker.current_worker
        requester_address = (
            current_worker.worker_address if current_worker is not None else None
        )
        if current_worker is not None:
            invalid_addresses = [
                worker_address
                for worker_address in worker_addresses
                if worker_address == current_worker.worker_address
            ]
            if invalid_addresses:
                raise ValueError(
                    "dispatch_worker_cmd does not support targeting the current worker. "
                    f"Use the local method directly instead of command dispatch for {invalid_addresses[0].get_name()}."
                )

        command_manager = None
        if len(worker_addresses) > 0:
            command_manager = cls.get_cmd_manager()
            for worker_address in worker_addresses:
                target_uid = (
                    target_unique_ids.get(worker_address)
                    if target_unique_ids is not None
                    else None
                )
                target_gen = (
                    target_generations.get(worker_address)
                    if target_generations is not None
                    else None
                )
                request_message = WorkerCMD(
                    id=request_id,
                    function_name=function_name,
                    args=tuple(args),
                    kwargs=kwargs,
                    type=WorkerCMDType.INVOKE,
                    no_return=no_return,
                    target_unique_id=target_uid,
                    target_generation=target_gen,
                )
                command_manager.put_command(
                    worker_address,
                    request_message,
                    requester_address=requester_address,
                )

        if not no_return:
            return cls.wait_for_cmd_responses(
                request_id, len(worker_addresses), timeout_s=wait_timeout_s
            )
        return None

    def call_worker_func(
        self,
        function_name: str,
        *args,
        ranks: Optional[int | list[int]] = None,
        group_name: Optional[str] = None,
        wait_timeout_s: Optional[float] = None,
        **kwargs,
    ) -> list[WorkerCMDResponse]:
        """Call a worker command on one or more workers.

        Args:
            function_name (str): Public worker method name defined on the
                target worker class.
            *args: Positional arguments passed to the target worker method.
            ranks (Optional[int | list[int]]): Target rank(s) within
                ``group_name``. If ``None``, dispatches to all active ranks in
                the target group.
            group_name (Optional[str]): Target worker group root name. If
                ``None``, uses the current worker's root group.
            wait_timeout_s (Optional[float]): Maximum seconds to wait for
                workers in the target group to become active before raising
                ``ValueError``. If ``None``, wait indefinitely.
            **kwargs: Keyword arguments passed to the target worker method.

        Returns:
            list[WorkerCMDResponse]: One response per targeted worker. Each
            item contains ``success``, ``result`` (on success), or ``error``
            (on failure). Responses are ordered by the requested target order.

        Raises:
            ValueError: If the target group has no active workers or if any
                requested rank is not active in the target group.
        """
        target_group_name = group_name or self._group_name

        requested_ranks: Optional[list[int]] = None
        if ranks is not None:
            if isinstance(ranks, int):
                requested_ranks = [ranks]
            else:
                requested_ranks = list(ranks)

        def _targets_ready(active_rank_list: list[int]) -> bool:
            if not active_rank_list:
                return False
            if requested_ranks is None:
                return True
            active_rank_set = set(active_rank_list)
            return all(rank in active_rank_set for rank in requested_ranks)

        deadline = (
            None
            if wait_timeout_s is None
            else time.monotonic() + max(wait_timeout_s, 0.0)
        )
        active_ranks = self._worker_manager.get_group_ranks(target_group_name)
        while (not _targets_ready(active_ranks)) and (
            deadline is None or time.monotonic() < deadline
        ):
            time.sleep(0.01)
            active_ranks = self._worker_manager.get_group_ranks(target_group_name)
        if not active_ranks:
            raise ValueError(f"No active workers found in group '{target_group_name}'.")

        if requested_ranks is None:
            target_ranks = active_ranks
        else:
            target_ranks = requested_ranks

            invalid_ranks = [
                rank for rank in target_ranks if rank not in set(active_ranks)
            ]
            if invalid_ranks:
                raise ValueError(
                    f"Invalid rank(s) specified for group '{target_group_name}': {invalid_ranks}. Active ranks: {active_ranks}"
                )

        target_addresses = [
            WorkerAddress(target_group_name, rank) for rank in target_ranks
        ]
        target_unique_ids: dict[WorkerAddress, str | None] = {}
        target_generations: dict[WorkerAddress, int | None] = {}
        for addr in target_addresses:
            info = self._worker_manager.get_worker_info(addr)
            if info is not None:
                target_unique_ids[addr] = info.unique_id
                target_generations[addr] = (
                    info.generation if info.generation > 0 else None
                )

        return self.dispatch_worker_cmd(
            function_name=function_name,
            worker_addresses=target_addresses,
            args=tuple(args),
            kwargs=kwargs,
            target_unique_ids=target_unique_ids or None,
            target_generations=target_generations or None,
        )

    def _resolve_routing_groups(
        self, peer_group_name: str
    ) -> tuple[list[int] | None, list[int] | None, int, int]:
        """Resolve active ranks and effective world sizes for local and peer groups."""
        from .routing import get_group_active_ranks, get_group_world_size

        peer_world_size = get_group_world_size(self._worker_manager, peer_group_name)
        local_active_ranks = get_group_active_ranks(
            self._worker_manager, self.worker_address.root_group_name
        )
        peer_active_ranks = get_group_active_ranks(
            self._worker_manager, peer_group_name
        )
        effective_local_active = (
            local_active_ranks if self._rank in local_active_ranks else None
        )
        effective_peer_active = peer_active_ranks or None
        effective_local_ws = (
            len(effective_local_active)
            if effective_local_active is not None
            else self._world_size
        )
        effective_peer_ws = (
            len(effective_peer_active)
            if effective_peer_active is not None
            else peer_world_size
        )
        return (
            effective_local_active,
            effective_peer_active,
            effective_local_ws,
            effective_peer_ws,
        )

    def send_to(
        self,
        group_name: str,
        channel: Any | None,
        data: Any,
        *,
        route_key: Any = None,
        mode: str | None = None,
        tag: str | None = None,
        async_op: bool = False,
        batch_size: int | None = None,
        split_fn: Optional[Callable[[Any, list[int]], list[Any]]] = None,
        enable_p2p: bool = False,
        options: Optional["ConnectionOptions"] = None,
        decoupled_mode: bool = False,
        send_queue_size: int = 0,
        peer_ranks: Optional[Collection[int]] = None,
    ):
        """Send a payload to another worker group according to a routing plan.

        The payload is split into shards based on the generated send plan. Each shard
        is then sent either through ``channel.put`` or, when ``enable_p2p`` is True,
        through the collective ``send`` API.

        In normal mode, the routing plan is built from the current worker rank and the
        destination group size. In decoupled mode, each shard is wrapped with route
        metadata:

            {
                "batch_index": <route metadata>,
                "batch": <payload shard>,
            }

        When ``tag`` exists in ``self.batch_router``, the stored batch indices are used
        to route the response back to the workers that originally sent the batches.
        Those stored routes are cleared after the send plan is built. Otherwise, the
        current worker rank is encoded in the generated ``batch_index`` so a later
        receiver can return results to this worker.

        Args:
            group_name: Destination worker group name.
            channel: Channel used for routed transfer. Required unless ``enable_p2p``
                is True.
            data: Payload to split and send.
            route_key: Optional key used to separate independent routed streams.
            mode: Optional phase name used only in decoupled routing. It is encoded in
            ``batch_index`` so the response path can distinguish streams that share the
            same base ``tag``. For example, ``mode="train"`` and
            ``tag="rollout_results"`` make the return message use
            ``"train_rollout_results"``.
            tag: Optional routing tag used to build channel keys and decoupled
                batch indices.
            async_op: If True, return an ``AsyncRouteWork`` wrapping async send/put
                operations.
            batch_size: Total logical batch size to route. If omitted, it is inferred
                from ``data`` and multiplied by the current worker group size.
            split_fn: Optional custom function for splitting ``data`` by planned shard
                sizes. If omitted, ``split_batch`` is used.
            enable_p2p: If True, send shards with collective ``send`` instead of
                ``channel.put``. Not supported with ``decoupled_mode``.
            options: Optional collective options forwarded to ``send``.
            decoupled_mode: If True, use decoupled routing and wrap each shard
                with ``batch_index`` metadata.
            send_queue_size: Number of send queue entries used when building the
                decoupled send plan.
            peer_ranks: Optional destination ranks to send to, a subset of the
                planned destinations. ``data`` then holds only their shards, in
                planned order. Not supported with ``decoupled_mode``.

        Returns:
            ``AsyncRouteWork`` if ``async_op`` is True; otherwise ``None``.
        """
        from ..connection import AsyncRouteWork
        from .routing import (
            build_send_plan,
            decoupled_build_send_plan,
            infer_batch_size,
            split_batch,
        )

        if decoupled_mode:
            assert not enable_p2p, (
                "Now, enable_p2p dpn't support when decoupled_mode is True."
            )
            assert getattr(self, "batch_router", None) is not None, (
                "batch_router must be provided when decoupled_mode is True."
            )
            assert peer_ranks is None, (
                "send_to takes peer_ranks only with fixed routes, but "
                "decoupled_mode is True."
            )

        if not enable_p2p and channel is None:
            raise ValueError("send_to requires ``channel`` when enable_p2p is False.")

        (
            effective_src_active_ranks,
            effective_dst_active_ranks,
            effective_src_world_size,
            effective_dst_world_size,
        ) = self._resolve_routing_groups(group_name)
        if batch_size is None:
            batch_size = infer_batch_size(data) * effective_src_world_size

        if not decoupled_mode:
            plan = build_send_plan(
                src_group_name=self.worker_address.root_group_name,
                dst_group_name=group_name,
                src_rank=self._rank,
                src_world_size=effective_src_world_size,
                dst_world_size=effective_dst_world_size,
                src_active_ranks=effective_src_active_ranks,
                dst_active_ranks=effective_dst_active_ranks,
                tag=tag if mode is None else f"{mode}_{tag}",
                route_key=route_key,
                batch_size=batch_size,
            )
            if peer_ranks is not None:
                plan = plan.with_peers(peer_ranks)
        else:
            if tag in self.batch_router:
                # if the batch_router has this tag
                # The sending and receiving logic of batch_router is as follows:
                # recv_from the worker -> Save the data's batch_index to batch_router[tag] ->
                # Use the batch_router[tag] to get the batch_index to create the send plan ->
                # Send data to the worker that originally sent it.
                # the src_rank get from the batch_router[tag]
                tag_batch_router = self.batch_router[tag]
                src_rank = None
            else:
                # if the batch_router does not have this tag
                # The sending and receiving logic is as follows:
                # Save the send_rank in batch_index -> send the data and batch_index to channel ->
                # Any workers can recv the data and save the batch_index -> handle the data in the worker ->
                # Send the data to the worker that originally sent it by the batch_index.
                # the src_rank is the current worker's rank
                tag_batch_router = None
                src_rank = self._rank

            plan = decoupled_build_send_plan(
                src_group_name=self.worker_address.root_group_name,
                dst_group_name=group_name,
                src_rank=src_rank,
                src_world_size=effective_src_world_size,
                dst_world_size=effective_dst_world_size,
                tag=tag,
                route_key=route_key,
                batch_size=batch_size,
                tag_batch_router=tag_batch_router,
                send_queue_size=send_queue_size,
                mode=mode,
            )
            if tag_batch_router is not None:
                # delete the used batch_router item to avoid duplicate sending
                self.batch_router[tag] = []

        split_sizes = [entry.batch_size for entry in plan.entries]
        payloads = (
            split_fn(data, split_sizes)
            if split_fn is not None
            else split_batch(data, split_sizes)
        )

        works = []
        for entry, payload in zip(plan.entries, payloads):
            if decoupled_mode:
                # After enabling decoupled_mode, the data sending format is as follows:
                # {
                #     "batch_index": batch_index,
                #     "batch": batch,
                # }
                # The batch_index is the index of the batch in the data.
                # The batch is the data to send.
                # batch_index: {send_rank}_{batch_idx}_{mode}_{tag}
                # The send_rank is the rank of the worker that originally sent the data.
                # The batch_idx is the index of the batch in the data.
                # The tag is the tag of the data.
                senditem = {
                    "batch_index": entry.batch_index,
                    "batch": payload,
                }
                work = channel.put(
                    item=senditem,
                    key=entry.key,
                    async_op=async_op,
                )
            elif enable_p2p:
                work = self.send(
                    payload,
                    dst_group_name=group_name,
                    dst_rank=entry.peer_rank,
                    async_op=async_op,
                    options=options,
                )
            else:
                work = channel.put(
                    item=payload,
                    key=entry.key,
                    async_op=async_op,
                )
            if async_op and work is not None:
                works.append(work)

        if async_op:
            return AsyncRouteWork(works, lambda _: None)
        return None

    def recv_from(
        self,
        group_name: str,
        channel: Any | None,
        *,
        route_key: Any = None,
        tag: str | None = None,
        async_op: bool = False,
        batch_size: int | None = None,
        merge_fn: Optional[Callable[[list[Any]], Any]] = None,
        infer_batch_size_fn: Optional[Callable[[Any], int]] = None,
        enable_p2p: bool = False,
        options: Optional["ConnectionOptions"] = None,
        decoupled_mode: bool = False,
        recv_queue_size: int = 0,
        peer_ranks: Optional[Collection[int]] = None,
    ):
        """Receive routed payload shards from another worker group.

        This method builds a receive plan, receives one or more shards, validates their
        batch sizes, and returns either a single payload or a merged payload. Shards can
        be received through ``channel.get`` or, when ``enable_p2p`` is True, through the
        collective ``recv`` API.

        In decoupled mode, each channel item is expected to have the form:

            {
                "batch_index": <route metadata>,
                "batch": <payload shard>,
            }

        When ``tag`` exists in ``self.batch_router``, the received ``batch_index`` values
        are recorded in ``self.batch_router[tag]`` so a later ``send_to`` call can route
        responses back to the original source workers. Otherwise, received shards are
        sorted by the batch index encoded in ``batch_index`` before being merged.

        Args:
            group_name: Source worker group name.
            channel: Channel used for routed transfer. Required unless ``enable_p2p``
                is True.
            route_key: Optional key used to separate independent routed streams.
            tag: Optional routing tag used to build channel keys and decoupled
                batch indices.
            async_op: If True, return an ``AsyncRouteWork`` that finalizes the received
                shards after all async receive operations complete.
            batch_size: Expected local batch size after routing.
            merge_fn: Optional custom function for merging received shards. If omitted,
                ``merge_batches`` is used when more than one shard is received.
            infer_batch_size_fn: Optional function used to infer shard batch size during
                validation.
            enable_p2p: If True, receive shards with collective ``recv`` instead of
                ``channel.get``. Not supported with ``decoupled_mode``.
            options: Optional collective options forwarded to ``recv``.
            decoupled_mode: If True, use decoupled routing and unwrap
                ``batch_index`` metadata from channel items.
            recv_queue_size: Number of receive queue entries used when building the
                decoupled receive plan.
            peer_ranks: Optional source ranks to receive from, a subset of the
                planned sources. Shards arrive in planned order. Not supported with
                ``decoupled_mode``.

        Returns:
            If ``async_op`` is True, an ``AsyncRouteWork``. Otherwise, returns ``None``
            when no items are received, a single payload when one shard is received, or
            the merged payload when multiple shards are received.
        """
        if decoupled_mode:
            assert not enable_p2p, (
                "Now, enable_p2p dpn't support when decoupled_mode is True."
            )
            assert getattr(self, "batch_router", None) is not None, (
                "batch_router must be provided when decoupled_mode is True."
            )
            assert peer_ranks is None, (
                "recv_from takes peer_ranks only with fixed routes, but "
                "decoupled_mode is True."
            )

        from ..connection import AsyncRouteWork
        from .routing import (
            build_recv_plan,
            decoupled_build_recv_plan,
            merge_batches,
            validate_batch_size,
        )

        if not enable_p2p and channel is None:
            raise ValueError("recv_from requires ``channel`` when enable_p2p is False.")

        (
            effective_dst_active_ranks,
            effective_src_active_ranks,
            effective_dst_world_size,
            effective_src_world_size,
        ) = self._resolve_routing_groups(group_name)

        if not decoupled_mode:
            plan = build_recv_plan(
                src_group_name=group_name,
                dst_group_name=self.worker_address.root_group_name,
                dst_rank=self._rank,
                src_world_size=effective_src_world_size,
                dst_world_size=effective_dst_world_size,
                src_active_ranks=effective_src_active_ranks,
                dst_active_ranks=effective_dst_active_ranks,
                tag=tag,
                route_key=route_key,
                batch_size=batch_size,
            )
            if peer_ranks is not None:
                plan = plan.with_peers(peer_ranks)
        else:
            if tag in self.batch_router:
                # if the batch_router has this tag
                # The sending and receiving logic of batch_router is as follows:
                # recv_from the worker -> Save the data's batch_index to batch_router[tag] ->
                # Use the batch_router[tag] to get the batch_index to create the send plan ->
                # Send data to the worker that originally sent it.
                # The recv_rank don't need to be provided
                # The current worker will directly and arbitrarily fetch any data from the channel.
                recv_rank = None
            else:
                # if the batch_router does not have this tag
                # The sending and receiving logic is as follows:
                # Save the send_rank in batch_index -> send the data and batch_index to channel ->
                # Any workers can recv the data and save the batch_index -> handle the data in the worker ->
                # Send the data to the worker that originally sent it by the batch_index.
                # In this recv_from, the processed data will be received, so recv_rank needs to be set to the current worker rank
                recv_rank = self._rank
            plan = decoupled_build_recv_plan(
                src_group_name=group_name,
                dst_group_name=self.worker_address.root_group_name,
                recv_rank=recv_rank,
                src_world_size=effective_dst_world_size,
                dst_world_size=effective_src_world_size,
                tag=tag,
                route_key=route_key,
                batch_size=batch_size,
                recv_queue_size=recv_queue_size,
            )

        def _finalize(received_items: list[Any]):
            if not received_items:
                return None
            if decoupled_mode:
                # get the tag from the received_items
                _, _, _, tag = split_channel_message(received_items[0]["batch_index"])
                if tag in self.batch_router:
                    # If the batch_router is provided,
                    # Save the batch_index to the batch_router.
                    list_received_items = []
                    for item in received_items:
                        batch_index = item["batch_index"]
                        received_item = item["batch"]
                        list_received_items.append(received_item)
                        # Save the batch_index to the batch_router.
                        self.batch_router[tag].append(batch_index)
                    received_items = list_received_items
                else:
                    # Otherwise, the worker get the batch_index from the channel.
                    # Sort the works by the batch_index.
                    sorted_received_items = []
                    for item in received_items:
                        batch_index = item["batch_index"]
                        received_item = item["batch"]
                        # divide the batch_index into send_rank, batch_idx and tag
                        # batch_index: {send_rank}_{batch_idx}_{mode}_{tag}
                        _, batch_idx, _, _ = split_channel_message(batch_index)
                        sorted_received_items.append((batch_idx, received_item))
                    sorted_received_items.sort(key=lambda x: x[0])
                    received_items = [x[1] for x in sorted_received_items]

            for item, entry in zip(received_items, plan.entries):
                validate_batch_size(
                    data=item,
                    expected_batch_size=entry.batch_size,
                    infer_batch_size_fn=infer_batch_size_fn,
                )
            if merge_fn is not None:
                return merge_fn(received_items)
            if len(received_items) == 1:
                return received_items[0]
            return merge_batches(received_items)

        if async_op:
            if enable_p2p:
                works = [
                    self.recv(
                        src_group_name=group_name,
                        src_rank=entry.peer_rank,
                        async_op=True,
                        options=options,
                    )
                    for entry in plan.entries
                ]
            else:
                works = [
                    channel.get(key=entry.key, async_op=True) for entry in plan.entries
                ]
            return AsyncRouteWork(works, _finalize)

        if enable_p2p:
            received_items = [
                self.recv(
                    src_group_name=group_name,
                    src_rank=entry.peer_rank,
                    async_op=False,
                    options=options,
                )
                for entry in plan.entries
            ]
        else:
            received_items = [channel.get(key=entry.key) for entry in plan.entries]
        return _finalize(received_items)

    def get_send_plan_key(
        self,
        group_name: str,
        *,
        tag: str | None = None,
        route_key: Any = None,
        batch_size: int,
    ) -> list[str]:
        """Return the channel keys this worker sends to for a routed stream.

        These mirror the keys ``send_to`` would use, letting a caller inspect or
        clear the exact per-rank queues without duplicating the routing logic.

        Args:
            group_name: Destination worker group name.
            tag: Optional routing tag used to build channel keys.
            route_key: Optional key used to separate independent routed streams.
            batch_size: Total logical batch size routed to ``group_name``.

        Returns:
            The channel keys for every shard in this rank's send plan.
        """
        from .routing import build_send_plan

        (
            effective_src_active_ranks,
            effective_dst_active_ranks,
            effective_src_world_size,
            effective_dst_world_size,
        ) = self._resolve_routing_groups(group_name)
        plan = build_send_plan(
            src_group_name=self.worker_address.root_group_name,
            dst_group_name=group_name,
            src_rank=self._rank,
            src_world_size=effective_src_world_size,
            dst_world_size=effective_dst_world_size,
            src_active_ranks=effective_src_active_ranks,
            dst_active_ranks=effective_dst_active_ranks,
            tag=tag,
            route_key=route_key,
            batch_size=batch_size,
        )
        return [entry.key for entry in plan.entries]

    def get_recv_plan_key(
        self,
        group_name: str,
        *,
        tag: str | None = None,
        route_key: Any = None,
        batch_size: int,
        decoupled_mode: bool = False,
        recv_queue_size: int = 0,
    ) -> list[str]:
        """Return the channel keys this worker receives from for a routed stream.

        These mirror the keys ``recv_from`` would use, letting a caller inspect or
        clear the exact per-rank queues without duplicating the routing logic. The
        keys are pinned to this worker's rank (``dst_rank``) in both normal and
        decoupled routing, so clearing them only affects this worker's inbound queue.

        Args:
            group_name: Source worker group name.
            tag: Optional routing tag used to build channel keys.
            route_key: Optional key used to separate independent routed streams.
            batch_size: Expected local batch size after routing.
            decoupled_mode: If True, build the decoupled receive plan instead of the
                fixed rank-paired one.
            recv_queue_size: Number of receive queue entries used when building the
                decoupled receive plan.

        Returns:
            The channel keys for every shard in this rank's receive plan.
        """
        from .routing import build_recv_plan, decoupled_build_recv_plan

        (
            effective_dst_active_ranks,
            effective_src_active_ranks,
            effective_dst_world_size,
            effective_src_world_size,
        ) = self._resolve_routing_groups(group_name)
        if decoupled_mode:
            plan = decoupled_build_recv_plan(
                src_group_name=group_name,
                dst_group_name=self.worker_address.root_group_name,
                recv_rank=self._rank,
                src_world_size=effective_dst_world_size,
                dst_world_size=effective_src_world_size,
                tag=tag,
                route_key=route_key,
                batch_size=batch_size,
                recv_queue_size=recv_queue_size,
            )
        else:
            plan = build_recv_plan(
                src_group_name=group_name,
                dst_group_name=self.worker_address.root_group_name,
                dst_rank=self._rank,
                src_world_size=effective_src_world_size,
                dst_world_size=effective_dst_world_size,
                src_active_ranks=effective_src_active_ranks,
                dst_active_ranks=effective_dst_active_ranks,
                tag=tag,
                route_key=route_key,
                batch_size=batch_size,
            )
        return [entry.key for entry in plan.entries]

    def get_name(self) -> str:
        """Convert the WorkerAddress to a string representation.

        Returns:
            str: The string representation of the worker name.

        """
        return self._worker_address.get_name()

    def get_actor_name(self) -> str:
        """Return the immutable Ray actor registration name for this worker."""
        return self._worker_info.actor_name

    def get_unique_id(self) -> str:
        """Return the unique incarnation ID for this worker."""
        return self._unique_id

    def get_generation(self) -> int:
        """Return the monotonic per-address slot generation for this worker."""
        return self._generation

    def get_parent_rank(self) -> int:
        """Get the rank of the parent worker in the WorkerAddress.

        Returns:
            int: The rank of the parent worker, or 0 if this is the root worker.

        """
        return self._worker_address.get_parent_rank()

    def acquire_free_port(self, max_port_num: Optional[int] = None):
        """Safely acquire a free port on the current node without causing conflicts within the node.

        Args:
            max_port_num (Optional[int]): Largest acceptable port. Use it for servers that
                derive a second port from this one and would overflow past 65535.
        """
        max_tries = 10000  # Retry up to 10000 times to find a free port
        for _ in range(max_tries):
            port = Cluster.find_free_port(max_port_num)
            success = self._port_lock.acquire(port)
            if success:
                return port
        raise RuntimeError(f"Failed to acquire a free port after {max_tries} attempts.")

    def log_on_first_rank(self, msg):
        """Log a message only on the first rank of the worker group."""
        if self._rank == 0:
            self._logger.info(msg, stacklevel=self._stacklevel)

    def log_on_last_rank(self, msg):
        """Log a message only on the last rank of the worker group."""
        if self._rank == self._world_size - 1:
            self._logger.info(msg, stacklevel=self._stacklevel)

    def log_debug(self, msg):
        """Log at the debug level."""
        self._logger.debug(msg, stacklevel=self._stacklevel)

    def log_info(self, msg):
        """Log at the info level."""
        self._logger.info(msg, stacklevel=self._stacklevel)

    def log_warning(self, msg):
        """Log at the warning level."""
        self._logger.warning(msg, stacklevel=self._stacklevel)

    def log_error(self, msg):
        """Log at the error level."""
        self._logger.error(msg, stacklevel=self._stacklevel)

    def pop_execution_time(self, tag: str):
        """Retrieve the execution time of a function.

        Args:
            tag (str): The name of the timer to retrieve the execution time for.
        """
        if tag not in self._timer_metrics:
            raise ValueError(f"Timer '{tag}' has not been recorded.")
        return self._timer_metrics.pop(tag)

    def pop_execution_times(self) -> dict[str, float]:
        """Retrieve and clear all execution times."""
        metrics = dict(self._timer_metrics)
        self._timer_metrics.clear()
        return metrics

    @property
    def _trace_category(self) -> str:
        """The trace event category of this worker, i.e., its root group name."""
        if getattr(self, "_worker_address", None) is not None:
            return self._worker_address.root_group_name
        return "worker"

    @contextmanager
    def worker_timer(self, tag: Optional[str] = None, trace: bool = True):
        """Context manager to time the execution of a worker function.

        Args:
            tag (str): The name of the timer to record the execution time for. Default is the current function name.
            trace (bool): Whether to also emit a trace event; no-op if the tracer is not initialized.
        """
        if tag is None:
            frame_num = 2
            frame = inspect.stack()[frame_num]
            tag = frame.function
        assert tag is not None, "Timer tag must be provided."
        if trace:
            # Lazy import to avoid a circular import (Tracer lives under ..manager).
            from ..manager import Tracer
        else:
            Tracer = None
        if Tracer is not None:
            Tracer.trace_begin(tag, cat=self._trace_category)
        try:
            start_time = time.perf_counter()
            yield
        finally:
            duration = time.perf_counter() - start_time
            self._timer_metrics[tag] = self._timer_metrics.get(tag, 0.0) + duration
            if Tracer is not None:
                Tracer.trace_end(tag, cat=self._trace_category)

    def _step_profiler_context(self):
        """Return a context manager that opens the profiler window for a step."""
        return nullcontext()

    def _process_monitoring_enabled(self) -> bool:
        """Return whether this worker should collect process metrics per step."""
        if self.perf_monitor is not None:
            return bool(self.perf_monitor)
        if self.cfg is None:
            return False
        runner_cfg = self.cfg.get("runner")
        return bool(runner_cfg.get("perf_monitor", False)) if runner_cfg else False

    def _create_process_step_monitor(self):
        """Return a started process monitor for one step, or ``None``."""
        if not self._process_monitoring_enabled():
            return None
        from ...utils.perf_monitor import ProcessStepMonitor

        return ProcessStepMonitor(**self._process_monitor_kwargs).start()

    def _record_process_metrics(self, metrics: dict[str, float]) -> None:
        """Buffer one step's local process metrics for the runner to drain."""
        if not metrics:
            return
        with self._process_metrics_lock:
            self._process_metrics.append(metrics)

    def pop_process_metrics(self) -> list[dict[str, float]]:
        """Drain one process-metrics sample per buffered worker step."""
        with self._process_metrics_lock:
            samples = list(self._process_metrics)
            self._process_metrics.clear()
        return samples

    @contextmanager
    def _step_scope(self):
        """Wrap one worker step with profiler and process monitoring."""
        if self._step_scope_depth:
            yield {}
            return
        self._step_scope_depth = 1
        try:
            with self._step_profiler_context():
                monitor = self._create_process_step_monitor()
                result_box: dict[str, Any] = {}
                yield result_box
                if monitor is not None:
                    self._record_process_metrics(monitor.finish())
        finally:
            self._step_scope_depth = 0

    @staticmethod
    def timer(tag: Optional[str] = None, trace: bool = True):
        """Decorator to time a worker function, emitting a profiling annotation and optionally a trace event."""

        def decorator(func):
            label = tag or func.__name__
            if inspect.iscoroutinefunction(func):

                @functools.wraps(func)
                async def wrapper(self, *args, **kwargs):
                    with self.worker_timer(label, trace=trace):
                        with AcceleratorUtil.profiling_range(
                            self._accelerator_type, label
                        ):
                            return await func(self, *args, **kwargs)

                return wrapper

            @functools.wraps(func)
            def wrapper(self, *args, **kwargs):
                with self.worker_timer(label, trace=trace):
                    with AcceleratorUtil.profiling_range(self._accelerator_type, label):
                        return func(self, *args, **kwargs)

            return wrapper

        return decorator

    def start_profile(self, step_idx: int) -> None:
        """Open a profiling capture window for the given step on this worker."""
        AcceleratorUtil.start_profiling(self._accelerator_type, step_idx)

    def stop_profile(self) -> None:
        """Close the current profiling capture window on this worker."""
        AcceleratorUtil.stop_profiling(self._accelerator_type)

    def _hw_local_device(self) -> int:
        """Return the process-local logical device index for sampling."""
        try:
            if self.torch_platform is not None:
                return int(self.torch_platform.current_device())
        except Exception:  # noqa: BLE001 - fall back to the Ray rank
            pass
        rank = self._local_accelerator_rank
        return rank if rank >= 0 else 0

    def _sample_hardware_once(self) -> dict[str, float]:
        """Collect one device sample from the vendor hook and torch memory APIs."""
        device = self._hardware_sample_device
        if device is None:
            device = self._hw_local_device()
        sample: dict[str, float] = {}
        if self.has_accelerator:
            vendor = AcceleratorUtil.get_hardware_stats(
                self._accelerator_type, device
            )
            sample.update({key: float(value) for key, value in vendor.items()})
        try:
            platform = self.torch_platform
            if platform is not None:
                free, total = platform.mem_get_info(device)
                if total:
                    sample["mem"] = (float(total) - float(free)) / float(total) * 100.0
                if AcceleratorUtil.supports_background_memory_stats(
                    self._accelerator_type
                ):
                    allocated = getattr(platform, "memory_allocated", None)
                    reserved = getattr(platform, "memory_reserved", None)
                    if callable(allocated):
                        sample["mem_allocated_gib"] = float(allocated(device)) / 2**30
                    if callable(reserved):
                        sample["mem_reserved_gib"] = float(reserved(device)) / 2**30
        except Exception:  # noqa: BLE001 - memory APIs may be absent
            pass
        return {key: value for key, value in sample.items() if math.isfinite(value)}

    def start_hardware_monitor(self, interval: float = 1.0) -> None:
        """Start sampling this worker's device in a background thread.

        Idempotent: a second call while the thread is alive is a no-op. Workers
        without an accelerator return immediately.
        """
        if not self.has_accelerator:
            return
        if self._hardware_monitor.running:
            return
        self._hardware_sample_device = self._hw_local_device()
        self._hardware_monitor.start(interval)

    def stop_hardware_monitor(self) -> None:
        """Stop the hardware monitor thread if it is running."""
        self._hardware_monitor.stop()

    def pop_hardware_metrics(self) -> dict[str, float]:
        """Drain and aggregate the samples buffered since the last call."""
        return self._hardware_monitor.pop()

    @staticmethod
    def _check_worker_alive_via_gcs(worker_name: str) -> bool:
        """Check actor liveness directly via GCS named-actor lookup and state table."""
        # ray.get_actor() still returns a handle for a SIGKILLed actor while
        # its owner holds a reference, so check the GCS actor state table.
        try:
            handle = ray.get_actor(name=worker_name, namespace=Cluster.NAMESPACE)
        except ValueError:
            return False
        except ray.exceptions.RayError:
            return True
        actor_id_obj = getattr(handle, "_actor_id", None)
        if actor_id_obj is not None and hasattr(actor_id_obj, "hex"):
            try:
                actor_id_hex = actor_id_obj.hex()
                if isinstance(actor_id_hex, str) and actor_id_hex:
                    import ray._private.state as ray_state

                    actor_info = ray_state.actors(actor_id=actor_id_hex)
                    if isinstance(actor_info, dict) and "State" in actor_info:
                        return actor_info["State"] != "DEAD"
            except (ray.exceptions.RayError, RuntimeError, OSError, ImportError):
                pass
        return True

    @staticmethod
    def list_alive_worker_names(limit: int = 10000) -> set[str] | None:
        """Return names of ``ALIVE`` Ray actors in this cluster's namespace.

        Uses exact-equality filters (``STATE = ALIVE`` and ``RAY_NAMESPACE``) so
        Ray GCS pushes both filters down before applying data-source limits,
        preventing historical ``DEAD`` actors from silently truncating live ones
        and avoiding cross-namespace name collisions.

        Callers must still confirm any *missing* actor via ``check_worker_alive``
        before acting on death (e.g. for transiently ``RESTARTING`` actors or
        clusters exceeding ``limit`` live actors).

        Args:
            limit (int): Maximum number of ``ALIVE`` actor records to request.

        Returns:
            set[str] | None: Set of ``ALIVE`` actor names in ``Cluster.NAMESPACE``,
            or ``None`` if the Ray State API is unavailable.
        """
        filters: list[tuple[str, str, str]] = [("STATE", "=", "ALIVE")]
        if Cluster.NAMESPACE:
            filters.append(("RAY_NAMESPACE", "=", Cluster.NAMESPACE))
        try:
            with without_http_proxies():
                actors = ray.util.state.list_actors(
                    filters=filters,
                    limit=limit,
                )
            alive_names: set[str] = set()
            for actor in actors:
                name = (
                    actor.get("name")
                    if isinstance(actor, dict)
                    else getattr(actor, "name", None)
                )
                if name:
                    alive_names.add(name)
            return alive_names
        except Exception:
            return None

    @classmethod
    def _is_default_check_worker_alive(cls) -> bool:
        """Return True if ``check_worker_alive`` has not been overridden/patched."""
        return cls.check_worker_alive is _DEFAULT_CHECK_WORKER_ALIVE

    @staticmethod
    def check_worker_alive(worker_name: str) -> bool:
        """Check if a worker is alive directly via Ray GCS.

        Queries the GCS named-actor table and actor state table rather than the
        Ray dashboard HTTP API so latency-sensitive paths such as rendezvous
        polling do not stall behind dashboard load.

        Args:
            worker_name (str): The name of the worker to check.

        Returns:
            bool: True if the worker is alive, False otherwise.
        """
        return Worker._check_worker_alive_via_gcs(worker_name)

    def _check_initialized(self):
        """Check if the Worker has been initialized.

        This is used to ensure that the Worker is ready to be used.
        """
        if not self._has_initialized:
            raise RuntimeError(
                "Worker has not been initialized. Please call Worker.__init__(self) in your class's __init__ method."
            )

    def update_state(
        self,
        world_size: int,
    ):
        """Refresh worker state after membership/rank changes."""
        self._world_size = world_size
        os.environ["WORLD_SIZE"] = str(world_size)

        self._setup_accelerator_info()
        self._setup_master_address_and_port()
        self._setup_worker_info()

        self._worker_manager.update_worker_info(self._worker_address, self._worker_info)

    @classmethod
    def wait_for_cmd_responses(
        cls,
        request_id: str,
        count: int,
        timeout_s: Optional[float] = None,
    ) -> list[WorkerCMDResponse]:
        """Wait for up to ``count`` responses for ``request_id`` and clean up."""
        responses: list[WorkerCMDResponse] = []
        if count <= 0:
            return responses
        command_manager = cls.get_cmd_manager()
        deadline = time.monotonic() + timeout_s if timeout_s is not None else None
        try:
            for _ in range(count):
                remaining = (
                    max(0.0, deadline - time.monotonic())
                    if deadline is not None
                    else None
                )
                responses.append(
                    cls._wait_for_cmd_response(request_id, timeout_s=remaining)
                )
        except TimeoutError:
            pass
        finally:
            try:
                command_manager.cleanup_request(request_id)
            except (ray.exceptions.RayError, ValueError, RuntimeError) as exc:
                cls.logger.debug(
                    f"Failed to clean up command request {request_id}: {exc}"
                )
        return sorted(responses, key=lambda response: response.rank)

    @classmethod
    def _wait_for_cmd_response(
        cls, request_id: str, timeout_s: Optional[float] = None
    ) -> WorkerCMDResponse:
        """Poll the command manager until one response is available."""
        command_manager = cls.get_cmd_manager()
        deadline = time.monotonic() + timeout_s if timeout_s is not None else None
        while True:
            try:
                return command_manager.get_response(request_id, nowait=True)
            except asyncio.QueueEmpty:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for command response {request_id} after {timeout_s}s."
                    )
                time.sleep(0.01)

    def _run_cmd_dispatcher(self):
        """Continuously serve worker commands from the command manager."""

        async def _dispatch_cmd(cmd: WorkerCMD) -> Optional[WorkerCMDResponse]:
            """Execute a side-channel command and return its result."""
            if cmd.type == WorkerCMDType.SHUTDOWN:
                return None

            if (
                cmd.target_unique_id is not None
                and cmd.target_unique_id != self._unique_id
            ) or (
                cmd.target_generation is not None
                and self._generation > 0
                and cmd.target_generation != self._generation
            ):
                if cmd.no_return:
                    return None
                return WorkerCMDResponse(
                    id=cmd.id,
                    worker_address=self._worker_address.get_name(),
                    rank=self._rank,
                    function_name=cmd.function_name,
                    success=False,
                    error=(
                        f"Command '{cmd.function_name}' targeted incarnation "
                        f"({cmd.target_unique_id}, gen={cmd.target_generation}), "
                        f"but active incarnation is "
                        f"({self._unique_id}, gen={self._generation})."
                    ),
                )

            try:
                public_methods = self.get_public_worker_methods()
                if cmd.function_name not in public_methods:
                    raise ValueError(
                        f"Function '{cmd.function_name}' is not a public method on {self.__class__.__name__}."
                    )

                method_name = public_methods[cmd.function_name]
                method = getattr(self, method_name)
                result = method(*cmd.args, **cmd.kwargs)
                if inspect.isawaitable(result):
                    result = await result
                return WorkerCMDResponse(
                    id=cmd.id,
                    worker_address=self._worker_address.get_name(),
                    rank=self._rank,
                    function_name=cmd.function_name,
                    success=True,
                    result=result,
                )
            except Exception:
                return WorkerCMDResponse(
                    id=cmd.id,
                    worker_address=self._worker_address.get_name(),
                    rank=self._rank,
                    function_name=cmd.function_name,
                    success=False,
                    error=traceback.format_exc(),
                )

        while not self._cmd_dispatcher_stop_event.is_set():
            request: Optional[WorkerCMD] = None
            try:
                request = self._self_cmd_queue.popleft()
            except IndexError:
                pass

            if request is None:
                try:
                    request = self._cmd_manager.get_command(
                        self._worker_address, timeout=0.25
                    )
                except asyncio.QueueEmpty:
                    time.sleep(0.01)
                    continue
                except Exception:
                    self.log_error(
                        f"Worker command dispatcher failed to fetch requests:\n{traceback.format_exc()}"
                    )
                    self._cmd_dispatcher_stop_event.wait(0.1)
                    continue
                if request is None:
                    continue

            if request.type == WorkerCMDType.SHUTDOWN:
                break

            response = asyncio.run(_dispatch_cmd(request))
            if response is None:
                continue
            if request.no_return:
                continue

            try:
                self._cmd_manager.put_response(request.id, response)
            except Exception:
                self.log_error(
                    f"Worker command dispatcher failed to send response:\n{traceback.format_exc()}"
                )

    def _start_cmd_dispatcher(self):
        """Start the background dispatcher thread serving worker commands."""
        with self._cmd_dispatcher_lock:
            if (
                self._cmd_dispatcher_thread is not None
                and self._cmd_dispatcher_thread.is_alive()
            ):
                return

            self._cmd_manager = self.get_cmd_manager()
            self._cmd_dispatcher_stop_event.clear()
            self._cmd_dispatcher_thread = threading.Thread(
                target=self._run_cmd_dispatcher,
                name=f"{self._worker_name}-cmd-dispatcher",
                daemon=True,
            )
            self._cmd_dispatcher_thread.start()

    def _stop_cmd_dispatcher(self):
        """Stop the background dispatcher thread."""
        thread = None
        with self._cmd_dispatcher_lock:
            self._cmd_dispatcher_stop_event.set()
            thread = self._cmd_dispatcher_thread

        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
            if thread.is_alive():
                self.log_warning(
                    f"Worker command dispatcher thread for {self._worker_name} did not exit within timeout."
                )

        with self._cmd_dispatcher_lock:
            self._cmd_dispatcher_thread = None
            self._cmd_manager = None

    def _shutdown(self, unregister: bool = True):
        """Release worker-side resources before actor termination.

        Args:
            unregister: Whether to unregister this worker from ``WorkerManager``
                during shutdown. ``WorkerGroup._shutdown_worker`` passes False so
                it can perform synchronized unregistration with watcher wait.
        """
        if unregister and self._worker_manager is not None:
            try:
                self._worker_manager.unregister_worker(
                    self._worker_address, unique_id=self._unique_id
                )
            except Exception:
                self.log_warning(
                    f"Failed to unregister worker during shutdown:\n{traceback.format_exc()}"
                )

        try:
            self._stop_cmd_dispatcher()
        except Exception:
            self.log_warning(
                f"Failed to stop command dispatcher during shutdown:\n{traceback.format_exc()}"
            )

        try:
            self.stop_hardware_monitor()
        except Exception:
            self.log_warning(
                f"Failed to stop hardware monitor during shutdown:\n{traceback.format_exc()}"
            )

        for client_name, client in list(self._http_clients.items()):
            self._http_clients.pop(client_name, None)
            try:
                client.close_sync()
            except Exception:
                self.log_warning(
                    f"Failed to close HTTPClient {client_name!r} during shutdown:\n{traceback.format_exc()}"
                )

        owned_servers = list(self._http_servers.items())
        self._http_servers.clear()
        for server_name, server in owned_servers:
            try:
                server.close_sync()
            except Exception:
                self.log_warning(
                    f"Failed to close HTTPServer {server_name!r} during shutdown:\n{traceback.format_exc()}"
                )
            registered_url = self._registered_http_servers.pop(server_name, None)
            if registered_url is not None and self._rendezvous is not None:
                try:
                    self._rendezvous.connection_manager.unregister_http_endpoint(
                        server_name, expected_url=registered_url
                    )
                except Exception:
                    pass
        remaining_registered = list(self._registered_http_servers.items())
        self._registered_http_servers.clear()
        if self._rendezvous is not None:
            for server_name, registered_url in remaining_registered:
                try:
                    self._rendezvous.connection_manager.unregister_http_endpoint(
                        server_name, expected_url=registered_url
                    )
                except Exception:
                    pass

        if self._rendezvous is not None:
            try:
                # Permanently close local connections (without respawning work
                # queues or replaying work on a dying actor) and abort NCCL
                # communicators/sockets so teardown never blocks on peers.
                self._rendezvous.close_all_local_connections(peer_dead=True)
            except Exception:
                self.log_warning(
                    f"Failed to close connections during shutdown:\n{traceback.format_exc()}"
                )

    def _setup_managers(self):
        """When the Worker is not a Ray actor, we need to initialize Ray if it is not already initialized."""
        from ..connection import ClusterRendezvous
        from ..manager import WorkerManager

        if (
            self._worker_manager is None
            or self._rendezvous is None
            or Worker.PID != os.getpid()
        ):
            self._worker_manager = WorkerManager.get_proxy()
            assigned_generation = self._worker_manager.register_worker(
                self._worker_address, self._worker_info
            )
            if isinstance(assigned_generation, int):
                self._generation = assigned_generation
                self._worker_info.generation = assigned_generation
            self._rendezvous = ClusterRendezvous(self)

            Worker.PID = os.getpid()

    def _setup_local_rank_world_size(self):
        if self._is_ray_actor:
            if os.environ.get("ISOLATE_ACCELERATOR", "0") == "1":
                # Ray limits the number of accelerators per worker to 1, so when calling torch.cuda.set_device(), we must ensure that 0 is passed as the local rank.
                os.environ["LOCAL_RANK"] = "0"
                os.environ["LOCAL_WORLD_SIZE"] = "1"
                self._isolate_gpu = True
            else:
                os.environ["LOCAL_RANK"] = str(
                    self._local_accelerator_rank
                )  # Must use the actual device ID
                os.environ["LOCAL_WORLD_SIZE"] = str(self._node_local_world_size)
                self._isolate_gpu = False

            self._local_rank = int(os.environ["LOCAL_RANK"])
            self._local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
        else:
            # These are not set for non-Ray workers
            self._local_rank = -1
            self._local_world_size = -1

    def _setup_master_address_and_port(self):
        # Executed after _init_ray_and_proxies
        from ..manager import WorkerInfo

        if self._is_ray_actor:
            group_name = self._worker_address.root_group_name
            worker_info: WorkerInfo | None = None
            count = 0
            while worker_info is None:
                worker_info = self._worker_manager.get_master_worker_of_group(
                    group_name
                )
                time.sleep(0.001)
                count += 1
                if count % Cluster.TIMEOUT_WARN_TIME == 0:
                    self._logger.warning(
                        f"Waiting for master worker of group {group_name} to be up for {count // 1000} seconds"
                    )
            self._master_address = worker_info.node_ip
            self._master_port = worker_info.node_port
            os.environ["MASTER_ADDR"] = self._master_address
            os.environ["MASTER_PORT"] = str(self._master_port)

    def _setup_accelerator_info(self) -> int:
        cluster = Cluster()
        visible_devices = AcceleratorUtil.get_visible_devices(self._accelerator_type)
        if self._is_ray_actor:
            # Resolved here rather than by the driver: these depend on the
            # hardware layout of the node this worker runs on. A value the user
            # set explicitly is kept.
            for key, value in AcceleratorUtil.get_worker_local_env_var(
                self._accelerator_type, visible_devices
            ).items():
                os.environ.setdefault(key, value)
        node_accelerator_ranks = cluster.get_node_accelerator_ranks(
            self._cluster_node_rank
        )
        self.global_accelerator_ids = [
            node_accelerator_ranks[local_id] for local_id in visible_devices
        ]

        if not self._is_ray_actor:
            if len(visible_devices) > 0:
                self._local_accelerator_rank = visible_devices[0]
            else:
                self._local_accelerator_rank = -1

    def _setup_hardware(self):
        cluster = Cluster()
        hardware_ranks_str = os.environ.get("LOCAL_HARDWARE_RANKS", "")
        if hardware_ranks_str == "":
            self._local_hardware_ranks = []
        else:
            self._local_hardware_ranks = list(
                map(int, hardware_ranks_str.strip().split(","))
            )
        node_group_label = os.environ.get("NODE_GROUP_LABEL", None)
        self._node_group = cluster.get_node_group(node_group_label)
        assert self._node_group is not None, (
            f"Node group {node_group_label} not found in cluster. Available node groups: {[node_group.label for node_group in cluster._get_node_state_from_manager()[1]]}"
        )

    def _setup_comm_envs(self):
        # Communication devices
        self._comm_devices = Cluster.get_sys_env_var(
            ClusterEnvVar.COMM_NET_DEVICES, None
        )
        if self._comm_devices is not None:
            self.log_info(
                f"Using communication devices for worker {self._worker_name}: {self._comm_devices}"
            )
            # Validate the format of comm devices
            if os.getenv("GLOO_SOCKET_IFNAME") is None:
                os.environ["GLOO_SOCKET_IFNAME"] = self._comm_devices
            elif self._comm_devices != os.environ["GLOO_SOCKET_IFNAME"]:
                self.log_warning(
                    f"GLOO_SOCKET_IFNAME is already set to {os.environ['GLOO_SOCKET_IFNAME']}, ignoring {Cluster.get_full_env_var_name(ClusterEnvVar.COMM_NET_DEVICES)}={self._comm_devices}"
                )

            ccl_socket_env_var = AcceleratorUtil.get_ccl_socket_ifname_env_var(
                self._accelerator_type
            )
            if os.environ.get(ccl_socket_env_var) is None:
                os.environ[ccl_socket_env_var] = self._comm_devices
            elif self._comm_devices != os.environ[ccl_socket_env_var]:
                self.log_warning(
                    f"{ccl_socket_env_var} is already set to {os.environ[ccl_socket_env_var]}, ignoring {Cluster.get_full_env_var_name(ClusterEnvVar.COMM_NET_DEVICES)}={self._comm_devices}"
                )

    def _setup_collective_resources(self) -> None:
        """Initialize Worker-wide collective resources.

        The collective configuration was validated once on the driver and
        travels with the ``ClusterConfig``, so every Worker in the job resolves
        the same settings and both ends of a transfer agree by construction.
        """
        from ..cluster.config import TensorBufferPoolConfig
        from ..transport.buffer_pool import TensorBufferPool
        from ..transport.compression import TensorCodec

        collective_config = Cluster().collective_config
        self._tensor_compression_config = (
            collective_config.tensor_compression
            if collective_config is not None
            else None
        )
        self._tensor_buffer_pool = TensorBufferPool(
            collective_config.tensor_buffer_pool
            if collective_config is not None
            else TensorBufferPoolConfig()
        )
        self._tensor_codec_provider = None
        self._tensor_codec_provider_lock = threading.Lock()

        if (
            self._tensor_compression_config is not None
            and self._tensor_compression_config.enabled
        ):
            TensorCodec.probe_library(self._tensor_compression_config.codec)

    def _get_tensor_codec_provider(self) -> "TensorCodecProvider":
        """Return the lazily initialized Worker-wide codec provider."""
        if self._tensor_codec_provider is not None:
            return self._tensor_codec_provider

        config = self._tensor_compression_config
        if config is None or not config.enabled:
            raise ValueError("Tensor compression is not enabled for this Worker.")

        with self._tensor_codec_provider_lock:
            if self._tensor_codec_provider is None:
                self._tensor_codec_provider = config.create_codec_provider()
        return self._tensor_codec_provider

    def _setup_logging(self):
        self._logger = logging.getLogger(self._worker_name)
        logging_level = Cluster.get_sys_env_var(ClusterEnvVar.LOG_LEVEL, "INFO").upper()
        if logging_level == "DEBUG":
            self._logging_level = logging.DEBUG
        elif logging_level == "INFO":
            self._logging_level = logging.INFO
        elif logging_level == "WARNING":
            self._logging_level = logging.WARNING
        elif logging_level == "ERROR":
            self._logging_level = logging.ERROR
        self._logger.setLevel(self._logging_level)

        self._logger.propagate = False
        for handler in self._logger.handlers:
            self._logger.removeHandler(handler)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt=f"[%(levelname)s %(asctime)s {self._worker_address.get_parent_address().get_name()}-Rank-{self._rank}][%(filename)s:%(lineno)d] %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        self._logger.addHandler(handler)
        Worker.logger = self._logger

    def _register_signal_handlers(self):
        """Register signal handlers for this worker process for more informative debugging."""

        def signal_handler(signum, frame):
            self._logger.error(
                f"Received signal {signum} ({signal.strsignal(signum)}) in worker {self._worker_address}, traceback is below:"
            )
            traceback.print_stack(frame)

            if self._thread is not threading.main_thread():
                # If the Worker is running in a worker thread (e.g., Worker with async functions), print the stack trace of the worker thread
                self._logger.error("Worker thread traceback is below:")
                traceback.print_stack(sys._current_frames()[self._thread.ident])
            os.kill(os.getpid(), signal.SIGKILL)

        should_catch_system_failure = os.environ.get("CATCH_SYSTEM_FAILURE", "0") == "1"
        if not should_catch_system_failure:
            # If the environment variable CATCH_SYSTEM_FAILURE is "0", do not register signal handlers
            return

        try:
            # Register signal handlers for common signals
            signal.signal(signal.SIGINT, signal_handler)  # Handle Ctrl+C
            signal.signal(signal.SIGTERM, signal_handler)  # Handle termination signal
            signal.signal(signal.SIGSEGV, signal_handler)  # Handle segmentation fault
            signal.signal(signal.SIGABRT, signal_handler)  # Handle abort signal
            signal.signal(signal.SIGQUIT, signal_handler)  # Handle quit signal
            signal.signal(
                signal.SIGUSR1, signal_handler
            )  # Handle user-defined signal 1
            signal.signal(
                signal.SIGUSR2, signal_handler
            )  # Handle user-defined signal 2
        except ValueError:
            self._logger.warning(
                "Failed to register signal handlers. This may happen if the Worker is not running in the main thread."
            )

    def _enable_ptrace(self):
        """Enable ptrace from any same-UID process. Used for enable CUDAIPC when PTRACE is disabled.

        https://gist.github.com/youkaichao/8f87555bdeaaf68f4492b0dc96fbd206
        """
        # https://github.com/torvalds/linux/blob/24d479d26b25bce5faea3ddd9fa8f3a6c3129ea7/include/uapi/linux/prctl.h#L155
        PR_SET_PTRACER = 0x59616D61
        PR_SET_PTRACER_ANY = -1

        try:
            libc = ctypes.CDLL("libc.so.6")

            result = libc.prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0)
            if result != 0:
                warnings.warn("prctl(PR_SET_PTRACER, ANY) failed!")
        except Exception as e:
            warnings.warn(f"Failed to enable ptrace from any same-UID process: {e}")

    def _has_non_recoverable_dead_peer(
        self, worker_addresses: list[WorkerAddress]
    ) -> bool:
        """Return True if any peer in ``worker_addresses`` is dead and does not have auto-recovery enabled."""
        worker_manager = self._worker_manager
        if worker_manager is None:
            return False
        for address in worker_addresses:
            if address == self._worker_address:
                continue
            try:
                info = worker_manager.get_worker_info(address)
            except (ray.exceptions.RayError, ValueError, RuntimeError):
                continue
            if info is None:
                continue
            if info.auto_recovery:
                continue
            if not info.alive:
                return True
            if info.actor_name:
                try:
                    if not Worker.check_worker_alive(info.actor_name):
                        return True
                except (ray.exceptions.RayError, RuntimeError):
                    pass
        return False

    def _has_pending_death_handler(self, worker_addresses: list[WorkerAddress]) -> bool:
        """Return whether a death notification for any address in ``worker_addresses`` is pending."""
        with self._death_handler_lock:
            return any(
                self._pending_death_peers.get(addr, 0) > 0 for addr in worker_addresses
            )

    def _run_connection_op_with_retry(
        self,
        worker_addresses: list[WorkerAddress],
        operation: Callable[[], _T],
        retry_on_peer_death: bool = False,
        conn_name: Optional[str] = None,
    ) -> _T:
        """Run a connection op, retrying only while peers are recoverable or alive.

        When a peer dies and does not have auto-recovery enabled (and
        ``retry_on_peer_death`` is False), cleans up local connection state and
        fails fast by re-raising ``TransportError`` instead of retrying
        indefinitely.
        """
        from ..connection import ClusterRendezvous
        from ..transport import TransportError

        if conn_name is None:
            sorted_addresses = sorted(worker_addresses)
            conn_name = ClusterRendezvous.default_name(sorted_addresses)
        retry_count = 0
        next_warn_after_s = Cluster.COLLECTIVE_RETRY_WARN_INTERVAL_S
        start_time = time.monotonic()
        while True:
            if not self._comm_lock.held_by_current_thread():
                while self._has_pending_death_handler(worker_addresses):
                    time.sleep(0.002)
            try:
                with self._comm_lock:
                    result = operation()
                return result
            except TransportError as error:
                retry_count += 1
                elapsed_s = time.monotonic() - start_time
                if not retry_on_peer_death and self._has_non_recoverable_dead_peer(
                    worker_addresses
                ):
                    self.log_warning(
                        f"Connection communication failed on {conn_name} because a peer is dead "
                        f"without auto-recovery; failing fast: {error}"
                    )
                    self._self_dispatch_dead_peer_check(conn_name)
                    raise
                if retry_count == 1 or elapsed_s >= next_warn_after_s:
                    self.log_warning(
                        f"Connection communication failed on {conn_name} with error {error}; retrying until recovery "
                        f"({retry_count} retries over {elapsed_s:.2f}s)."
                    )
                    while elapsed_s >= next_warn_after_s:
                        next_warn_after_s += Cluster.COLLECTIVE_RETRY_WARN_INTERVAL_S
                self._self_dispatch_dead_peer_check(conn_name)
                time.sleep(0.01)

    def _self_dispatch_dead_peer_check(self, conn_name: str) -> None:
        """Enqueue a deduplicated local liveness check for ``conn_name`` without a Ray RPC round-trip."""
        if getattr(self, "_cmd_manager", None) is None:
            return
        with self._self_dispatch_lock:
            if conn_name in self._self_dispatched_groups:
                return
            self._self_dispatched_groups.add(conn_name)
            self._self_cmd_queue.append(
                WorkerCMD(
                    id=uuid.uuid4().hex,
                    function_name="check_connection_liveness",
                    args=(),
                    kwargs={"conn_name": conn_name},
                    type=WorkerCMDType.INVOKE,
                    no_return=True,
                )
            )

    def check_connection_liveness(self, conn_name: str) -> dict[str, Any]:
        """Check peers in a local connection and invoke ``on_concerned_worker_death`` for dead ones."""
        # Clear dedup flag first so a new failure burst can re-enqueue a fresh check.
        with self._self_dispatch_lock:
            self._self_dispatched_groups.discard(conn_name)

        if self._rendezvous is None:
            return {"conn_name": conn_name, "dead_peers": []}

        conn = self._rendezvous.get_local_connection(conn_name)
        spec = conn._spec if conn is not None else None
        if conn is None or spec is None:
            # Connection already reset; calling on_concerned_worker_death with no
            # unique_id would tear down rebuilt state.
            return {"conn_name": conn_name, "dead_peers": []}

        peer_entries = [
            (peer.address, peer.unique_id, peer.generation)
            for peer in spec.peers
            if peer.address is not None and peer.address != self._worker_address
        ]

        dead_peers: list[str] = []
        for peer_address, recorded_unique_id, recorded_generation in peer_entries:
            try:
                current_info = self._worker_manager.get_worker_info(peer_address)
            except (ray.exceptions.RayError, ValueError, RuntimeError):
                continue

            actor_alive = True
            if current_info is not None and current_info.actor_name:
                try:
                    actor_alive = Worker.check_worker_alive(current_info.actor_name)
                except (ray.exceptions.RayError, RuntimeError):
                    actor_alive = True

            peer_is_dead = (
                current_info is None
                or not current_info.alive
                or not actor_alive
                or (
                    recorded_unique_id is not None
                    and current_info.unique_id is not None
                    and current_info.unique_id != recorded_unique_id
                )
            )
            if not peer_is_dead:
                continue

            dead_peers.append(peer_address.get_name())
            try:
                self.on_concerned_worker_death(
                    dead_worker_address=peer_address,
                    dead_unique_id=recorded_unique_id,
                    dead_generation=recorded_generation or None,
                )
            except Exception:
                self.log_warning(
                    f"Self-dispatched on_concerned_worker_death failed for "
                    f"{peer_address.get_name()}:\n{traceback.format_exc()}"
                )

        # A surviving peer may have reset and advanced the connection epoch, or
        # our own transport may have been aborted/broken while the peer remained
        # alive; reset locally (and advance epoch if needed) so both sides resync.
        initialized_epoch = conn._initialized_epoch
        if not dead_peers and initialized_epoch is not None:
            try:
                current_epoch = (
                    self._rendezvous.connection_manager.get_connection_epoch(conn_name)
                )
            except (ray.exceptions.RayError, ValueError, RuntimeError):
                current_epoch = initialized_epoch
            transport_broken = conn.is_transport_broken()
            if current_epoch != initialized_epoch or transport_broken:
                # Phase A (out-of-band, without _comm_lock): abort the local
                # connection first so a caller blocked inside with _comm_lock
                # unblocks promptly before Phase B acquires _comm_lock.
                conn.abort_local(
                    reason=(
                        f"liveness check detected stale epoch "
                        f"({initialized_epoch} != {current_epoch}) or broken transport"
                    ),
                    expected_epoch=initialized_epoch,
                )
                with self._comm_lock:
                    current_conn = self._rendezvous.get_local_connection(conn_name)
                    if (
                        current_conn is conn
                        and current_conn._initialized_epoch == initialized_epoch
                    ):
                        if current_epoch == initialized_epoch and transport_broken:
                            self._rendezvous.advance_epoch(
                                conn_name, expected_epoch=initialized_epoch
                            )
                        current_conn.reset_on_failure(peer_dead=True)

        return {"conn_name": conn_name, "dead_peers": dead_peers}

    def _is_death_already_handled(
        self, dead_worker_address: WorkerAddress, dead_unique_id: str | None
    ) -> bool:
        """Return True when this incarnation's death was handled and no connection pins it."""
        if dead_unique_id is None or self._rendezvous is None:
            return False
        already_handled = self._handled_dead_unique_ids.get(dead_worker_address)
        if already_handled is None or dead_unique_id not in already_handled:
            return False
        still_pinned = any(
            (spec := conn._spec) is not None
            and any(
                peer.address == dead_worker_address and peer.unique_id == dead_unique_id
                for peer in spec.peers
            )
            for _, conn in self._rendezvous.snapshot_local_connections()
        )
        return not still_pinned

    def on_concerned_worker_death(
        self,
        dead_worker_address: WorkerAddress,
        dead_unique_id: str | None = None,
        dead_generation: int | None = None,
    ) -> dict[str, Any]:
        """Handle notifications when a concerned worker has died."""
        del dead_generation
        # Fast-path duplicate skip before Phase A when no local connection still
        # pins the dead incarnation.
        if self._is_death_already_handled(dead_worker_address, dead_unique_id):
            return {
                "dead_worker_address": dead_worker_address.get_name(),
                "removed_groups": [],
            }

        # Phase A (out-of-band, without _comm_lock): abort any dead-peer
        # transport and wake blocked rendezvous waits before taking _comm_lock
        # so a thread holding _comm_lock unblocks promptly.
        with self._death_handler_lock:
            self._pending_death_peers[dead_worker_address] = (
                self._pending_death_peers.get(dead_worker_address, 0) + 1
            )
        released_pending_flag = False
        try:
            aborted_conn_names: list[str] = []
            rendezvous = self._rendezvous
            if rendezvous is not None:
                already_handled_phase_a = (
                    self._handled_dead_unique_ids.get(dead_worker_address)
                    if dead_unique_id is not None
                    else None
                )
                for _, conn in rendezvous.snapshot_local_connections():
                    if not any(
                        worker == dead_worker_address
                        for worker in conn._worker_addresses
                    ):
                        continue
                    spec = conn._spec
                    if (
                        already_handled_phase_a is not None
                        and dead_unique_id in already_handled_phase_a
                    ):
                        pinned = spec is not None and any(
                            peer.address == dead_worker_address
                            and peer.unique_id == dead_unique_id
                            for peer in spec.peers
                        )
                        if not pinned:
                            continue
                    try:
                        aborted = conn.abort_for_dead_peer(
                            dead_worker_address=dead_worker_address,
                            dead_unique_id=dead_unique_id,
                        )
                    except Exception:
                        continue
                    if isinstance(aborted, list):
                        for aborted_conn in aborted:
                            aborted_conn_names.append(aborted_conn.name)
            with self._comm_lock:
                with self._death_handler_lock:
                    remaining = (
                        self._pending_death_peers.get(dead_worker_address, 0) - 1
                    )
                    if remaining <= 0:
                        self._pending_death_peers.pop(dead_worker_address, None)
                    else:
                        self._pending_death_peers[dead_worker_address] = remaining
                    released_pending_flag = True
                return self._handle_concerned_worker_death_locked(
                    dead_worker_address=dead_worker_address,
                    dead_unique_id=dead_unique_id,
                    aborted_conn_names=aborted_conn_names,
                )
        finally:
            if not released_pending_flag:
                with self._death_handler_lock:
                    remaining = (
                        self._pending_death_peers.get(dead_worker_address, 0) - 1
                    )
                    if remaining <= 0:
                        self._pending_death_peers.pop(dead_worker_address, None)
                    else:
                        self._pending_death_peers[dead_worker_address] = remaining

    def _handle_concerned_worker_death_locked(
        self,
        dead_worker_address: WorkerAddress,
        dead_unique_id: str | None,
        aborted_conn_names: list[str],
    ) -> dict[str, Any]:
        """Phase B of peer-death cleanup, invoked while holding ``self._comm_lock``."""
        if self._rendezvous is None:
            return {
                "dead_worker_address": dead_worker_address.get_name(),
                "removed_groups": [],
            }
        local_conns = dict(self._rendezvous.snapshot_local_connections())

        # Skip duplicate notifications for the same (peer, incarnation).
        if dead_unique_id is not None:
            already_handled = self._handled_dead_unique_ids.get(dead_worker_address)
            if already_handled is not None and dead_unique_id in already_handled:
                still_pinned = any(
                    conn._spec is not None
                    and any(
                        peer.address == dead_worker_address
                        and peer.unique_id == dead_unique_id
                        for peer in conn._spec.peers
                    )
                    for conn in local_conns.values()
                )
                if not still_pinned:
                    if aborted_conn_names:
                        from ..manager import ConnectionManager

                        conn_manager = ConnectionManager.get_proxy()
                        unique_aborted = [
                            name
                            for name in dict.fromkeys(aborted_conn_names)
                            if name in local_conns
                        ]
                        for aborted_name in unique_aborted:
                            conn = local_conns[aborted_name]
                            if any(
                                worker == dead_worker_address
                                for worker in conn._worker_addresses
                            ):
                                conn_manager.unregister_connection_if_stale(
                                    aborted_name, dead_worker_address, dead_unique_id
                                )
                            else:
                                with conn._lock:
                                    sub_epoch = conn._initialized_epoch
                                if sub_epoch is not None:
                                    conn_manager.unregister_connection(
                                        aborted_name, expected_epoch=sub_epoch
                                    )
                        for aborted_name in unique_aborted:
                            self._rendezvous.reset_local_connection(
                                aborted_name, peer_dead=True
                            )
                    return {
                        "dead_worker_address": dead_worker_address.get_name(),
                        "removed_groups": [],
                    }

        related_conn_names: list[str] = []
        for conn_name, conn in list(local_conns.items()):
            if any(worker == dead_worker_address for worker in conn._worker_addresses):
                if dead_unique_id is not None and conn._spec is not None:
                    matched_peer = next(
                        (
                            peer
                            for peer in conn._spec.peers
                            if peer.address == dead_worker_address
                        ),
                        None,
                    )
                    if (
                        matched_peer is not None
                        and matched_peer.unique_id
                        and matched_peer.unique_id != dead_unique_id
                    ):
                        continue
                related_conn_names.append(conn_name)

        related_set = set(related_conn_names)
        # Collect active child broadcast sub-connections of matched parents
        # BEFORE resetting parents (parent reset clears its sub-connection caches).
        child_sub_conn_epochs: dict[str, Optional[int]] = {}
        pending_parents = [
            local_conns[name] for name in related_conn_names if name in local_conns
        ]
        while pending_parents:
            parent_conn = pending_parents.pop()
            for sub_conn in parent_conn.get_child_sub_groups():
                sub_name = sub_conn.name
                if (
                    sub_name in related_set
                    or sub_name in child_sub_conn_epochs
                    or sub_name not in local_conns
                ):
                    continue
                with sub_conn._lock:
                    sub_epoch = sub_conn._initialized_epoch
                child_sub_conn_epochs[sub_name] = sub_epoch
                pending_parents.append(sub_conn)
        for name in aborted_conn_names:
            if (
                name not in related_set
                and name not in child_sub_conn_epochs
                and name in local_conns
            ):
                sub_conn = local_conns[name]
                with sub_conn._lock:
                    sub_epoch = sub_conn._initialized_epoch
                child_sub_conn_epochs[name] = sub_epoch

        if not related_conn_names and not child_sub_conn_epochs:
            return {
                "dead_worker_address": dead_worker_address.get_name(),
                "removed_groups": [],
            }

        self.log_debug(
            f"Worker {dead_worker_address.get_name()} died, resetting related connections: {related_conn_names}"
        )

        # Unregister stale connections and CAS-unregister surviving child
        # sub-connections BEFORE resetting local state so surviving peers close
        # sockets together and non-masters wait for re-registration on the next epoch.
        from ..manager import ConnectionManager

        conn_manager = ConnectionManager.get_proxy()
        for conn_name in related_conn_names:
            if dead_unique_id is not None:
                conn_manager.unregister_connection_if_stale(
                    conn_name, dead_worker_address, dead_unique_id
                )
            else:
                conn_manager.unregister_connection(conn_name)
        for sub_name, sub_epoch in child_sub_conn_epochs.items():
            if sub_epoch is not None:
                conn_manager.unregister_connection(sub_name, expected_epoch=sub_epoch)

        for conn_name in related_conn_names:
            self._rendezvous.reset_local_connection(conn_name, peer_dead=True)
        for sub_name in child_sub_conn_epochs:
            self._rendezvous.reset_local_connection(sub_name, peer_dead=True)

        # Recorded after reset completes so a mid-reset exception still allows a retry.
        if dead_unique_id is not None:
            self._handled_dead_unique_ids.setdefault(dead_worker_address, set()).add(
                dead_unique_id
            )

        return {
            "dead_worker_address": dead_worker_address.get_name(),
            "removed_groups": related_conn_names,
        }

    def _get_or_create_connection(
        self,
        worker_addresses: list[WorkerAddress],
        conn_name: Optional[str] = None,
        force_recreate: bool = False,
    ) -> "Connection":
        """Return (creating lazily if needed) a cluster :class:`Connection`."""
        self._setup_managers()
        assert self._rendezvous is not None
        with self._lock:
            return self._rendezvous.create_connection(
                worker_addresses, name=conn_name, force_recreate=force_recreate
            )

    def abort_peer_connection(self, peer_addr: WorkerAddress, reason: str) -> None:
        """Abort the local 2-rank peer connection with ``peer_addr`` if one exists."""
        rendezvous = self._rendezvous
        if rendezvous is None:
            return
        workers = sorted([self._worker_address, peer_addr])
        conn_name = rendezvous.default_name(workers)
        conn = rendezvous.get_local_connection(conn_name)
        if conn is not None:
            conn.abort_local(reason=reason)

    def _get_peer_connection(
        self, peer_addr: WorkerAddress, force_recreate: bool = False
    ) -> "Connection":
        """Get a 2-rank :class:`Connection` for communication with a peer worker."""
        workers = sorted([self._worker_address, peer_addr])
        return self._get_or_create_connection(workers, force_recreate=force_recreate)

    def _setup_worker_info(self):
        """Get the worker information for local access.

        This method is used to retrieve the worker properties without calling remote functions.
        """
        if self._actor is None and self._is_ray_actor:
            self._actor = ray.get_actor(self._worker_name, namespace=Cluster.NAMESPACE)

        node_ip = ray.util.get_node_ip_address()
        if self._node_port is None:
            self._node_port = self.acquire_free_port()
        node_port = self._node_port

        from ..manager import WorkerInfo

        self._worker_info = WorkerInfo(
            address=self._worker_address,
            actor_name=self._worker_name if self._is_ray_actor else "",
            rank=self._rank,
            group_world_size=self._world_size,
            cluster_node_rank=self._cluster_node_rank,
            accelerator_type=self._accelerator_type,
            accelerator_model=self._accelerator_model,
            accelerator_rank=self._local_accelerator_rank,
            node_ip=node_ip,
            node_port=node_port,
            available_accelerators=self.global_accelerator_ids,
            hardware_infos=self.hardware_infos,
            unique_id=self._unique_id,
            auto_recovery=self._auto_recovery,
            generation=self._generation,
        )

    def _is_ready(self):
        """Check if the worker is ready."""
        return self._has_initialized

    def __repr__(self):
        """Return a string representation of the Worker."""
        group_name = getattr(self, "_group_name", self.__class__.__name__)
        rank = getattr(self, "_rank", "?")
        return f"{group_name}(rank={rank})"


_DEFAULT_CHECK_WORKER_ALIVE = Worker.check_worker_alive

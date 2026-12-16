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
import itertools
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from threading import Lock
from typing import Any, Union

import torch
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils._pytree import tree_map_with_path

from rlinf.hybrid_engines.fsdp import FSDP, DTensor, FSDPModule
from rlinf.hybrid_engines.fsdp.optim import (
    StreamedAdamW,
    collect_composite_optimizers,
    unwrap_optimizers,
)
from rlinf.hybrid_engines.fsdp.utils import FSDPVersion, to_local_if_dtensor
from rlinf.scheduler import Cluster, Worker
from rlinf.utils.checkpoint import CheckpointTask
from rlinf.utils.logging import get_logger
from rlinf.utils.utils import get_rng_state, set_rng_state

try:
    from torch.distributed._shard.sharded_tensor import ShardedTensor
except ImportError:  # pragma: no cover - optional in newer/CPU builds
    ShardedTensor = None  # type: ignore[assignment]


@torch.no_grad()
def stage_checkpoint_state(
    state: dict[str, Any], *, pin_memory: bool, streamed_adamw: bool = False
) -> dict[str, Any]:
    """Snapshot training state, borrowing only StreamedAdamW's host FP32 tensors."""
    pending_copy = False

    def copy_tensor(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal pending_copy
        if tensor.device.type == "cpu":
            return tensor.detach().clone()
        pin = pin_memory and tensor.numel() * tensor.element_size() >= 4096
        buf = torch.empty(
            tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=pin
        )
        pending_copy |= pin
        return buf.copy_(tensor, non_blocking=pin)

    def snapshot(path, value):
        if not isinstance(value, torch.Tensor):
            return copy.deepcopy(value)
        if ShardedTensor is not None and isinstance(value, ShardedTensor):
            cpu = value.cpu()
            return cpu.clone() if cpu is value else cpu
        local = to_local_if_dtensor(value)
        if (
            streamed_adamw
            and local.device.type == "cpu"
            and len(path) == 4
            and path[0].key == "optimizers"
            and path[1].key == "state"
            and path[3].key in StreamedAdamW.HOST_FP32_STATE_KEYS
        ):
            return value
        buf = copy_tensor(local)
        if isinstance(value, DTensor):
            return DTensor(buf, value._spec, requires_grad=False)
        return buf

    try:
        return tree_map_with_path(snapshot, state)
    finally:
        if pending_copy:
            Worker.torch_platform.synchronize()


class FSDPCheckpointTask(CheckpointTask):
    """Serialize background writes on one thread and a separate Gloo group."""

    def __init__(self, *, pin_memory: bool = True, thread_count: int = 1) -> None:
        super().__init__()
        self.pin_memory = pin_memory
        self.thread_count = thread_count
        self.group = None
        self._executor: ThreadPoolExecutor | None = None
        self._futures: list[Future] = []
        self._finish_lock = Lock()

    def _finish(self, blocking: bool) -> bool:
        # Polling must not report an empty queue while a step is draining it.
        if not self._finish_lock.acquire(blocking=blocking):
            return False
        try:
            return super()._finish(blocking)
        finally:
            self._finish_lock.release()

    def start(self) -> None:
        """Initialize the group on all ranks before any rank-specific writes."""
        if self.group is None and torch.distributed.is_initialized():
            self.group = torch.distributed.new_group(
                backend="gloo", timeout=Cluster.get_collective_timeout()
            )
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="FSDPAsyncSaveIO"
            )

    def submit(self, write: Callable[[], None]) -> None:
        """Enqueue a write with its own immutable snapshot."""
        if self._executor is None:
            raise RuntimeError("Start the checkpoint task before submitting writes.")
        self._futures.append(self._executor.submit(write))
        self.pending = True

    def _drain(self, blocking: bool) -> bool:
        if not blocking and not all(future.done() for future in self._futures):
            return False
        futures, self._futures = self._futures, []
        first_error = None
        for future in futures:
            try:
                future.result()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
        return True

    def abort(self) -> None:
        """Drain submitted writes before releasing their buffers and process group."""
        self._release()
        self._futures.clear()
        self.pending = False

    def _release(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if self.group is not None and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group(self.group)
        self.group = None

    @contextmanager
    def stage_shards(self) -> Iterator[Future[bool] | None]:
        """Require every rank to finish staging before any rank starts DCP."""
        if (
            not torch.distributed.is_initialized()
            or torch.distributed.get_world_size() == 1
        ):
            yield
            return
        # The background Gloo group may still be writing a preceding component.
        device = (
            "cpu"
            if torch.distributed.get_backend() == "gloo"
            else Worker.torch_device_type
        )
        ready = torch.zeros(1, dtype=torch.int32, device=device)
        gate = Future()
        try:
            try:
                yield gate
                ready.fill_(1)
            finally:
                torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN)
            if not ready.item():
                raise RuntimeError("Another rank failed to stage the FSDP checkpoint.")
        except BaseException:
            gate.set_result(False)
            raise
        gate.set_result(True)


def save_dcp(
    state: Stateful,
    path: str,
    key: str,
    async_task: FSDPCheckpointTask | None,
) -> None:
    """Capture shards on every rank before starting any background collective."""
    from torch.distributed import checkpoint as dcp

    if async_task is None:
        dcp.save({key: state}, checkpoint_id=path)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        return

    async_task.start()
    with async_task.stage_shards() as gate:
        snapshot = stage_checkpoint_state(
            state.state_dict(),
            pin_memory=async_task.pin_memory,
            streamed_adamw=isinstance(state, Checkpoint)
            and isinstance(state.optimizers, StreamedAdamW),
        )
        writer = dcp.FileSystemWriter(
            path, thread_count=async_task.thread_count, per_thread_copy_ahead=0
        )

        @torch.no_grad()
        def write() -> None:
            if gate is None or gate.result():
                dcp.save(
                    {key: snapshot},
                    storage_writer=writer,
                    process_group=async_task.group,
                )

        async_task.submit(write)


def save_full_weights(
    model: torch.nn.Module,
    path: str,
    npu_save: Callable[[Any, str], None],
    async_task: FSDPCheckpointTask | None,
) -> None:
    """Gather full weights on rank zero and isolate live CPU views before writing."""
    # FSDP1 can keep shards on the host while unsharding on an accelerator.
    # Only CPU execution must avoid offloading the gathered storage to itself.
    on_cpu = isinstance(model, FSDP) and model.compute_device.type == "cpu"
    state = get_model_state_dict(
        model,
        options=StateDictOptions(full_state_dict=True, cpu_offload=not on_cpu),
    )
    distributed = torch.distributed.is_initialized()
    if not distributed or torch.distributed.get_rank() == 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save = npu_save if Worker.torch_device_type == "npu" else torch.save
        if async_task is None:
            save(state, path)
        else:
            # Gathered tensors own their storage unless they alias live CPU state.
            live = {
                to_local_if_dtensor(t).untyped_storage().data_ptr()
                for t in itertools.chain(model.parameters(), model.buffers())
                if t.device.type == "cpu"
            }
            independent = {
                id(t): t
                for t in state.values()
                if torch.is_tensor(t) and t.untyped_storage().data_ptr() not in live
            }
            snapshot = copy.deepcopy(state, independent)
            async_task.submit(lambda: save(snapshot, path))
    if async_task is None and distributed:
        torch.distributed.barrier()


class Checkpoint(Stateful):
    """Training state; DCP state dictionaries must be built on every rank."""

    def __init__(
        self,
        model: Union[FSDP, FSDPModule],
        optimizers: Union[Optimizer, Iterable[Optimizer]],
        lr_schedulers: Union[LRScheduler, Iterable[LRScheduler]],
        opts: StateDictOptions,
        fsdp_version: FSDPVersion,
        checkpoint_format: str = "dcp",
    ):
        if checkpoint_format not in ("dcp", "local_shard"):
            raise ValueError(f"Expected dcp or local_shard, got {checkpoint_format!r}.")
        self.model = model
        is_single_optimizer = isinstance(optimizers, Optimizer)
        raw_optimizers = (optimizers,) if is_single_optimizer else tuple(optimizers)
        self._composite_optimizers = collect_composite_optimizers(raw_optimizers)
        unwrapped = unwrap_optimizers(raw_optimizers)
        self.optimizers = (
            unwrapped[0] if is_single_optimizer and len(unwrapped) == 1 else unwrapped
        )
        self.lr_schedulers = (
            (lr_schedulers,)
            if isinstance(lr_schedulers, LRScheduler)
            else tuple(lr_schedulers)
        )
        self.opts = opts
        self.fsdp_version = fsdp_version
        self.checkpoint_format = checkpoint_format
        self.legacy_rng_state = False

    def _get_local_optim_state_dicts(self):
        if isinstance(self.optimizers, Optimizer):
            return self.optimizers.state_dict()
        return [opt.state_dict() for opt in self.optimizers]

    def _load_local_optim_state_dicts(self, optim_state_dicts):
        if isinstance(self.optimizers, Optimizer):
            self.optimizers.load_state_dict(optim_state_dicts)
        else:
            if not isinstance(optim_state_dicts, (list, tuple)):
                raise ValueError(
                    f"Expected a sequence of {len(self.optimizers)} optimizer "
                    f"state_dicts, got {type(optim_state_dicts).__name__}."
                )
            if len(self.optimizers) != len(optim_state_dicts):
                raise ValueError(
                    f"Expected {len(self.optimizers)} optimizer state_dicts, "
                    f"got {len(optim_state_dicts)}."
                )
            for opt, opt_sd in zip(self.optimizers, optim_state_dicts, strict=True):
                opt.load_state_dict(opt_sd)

    def _has_dtensor(self) -> bool:
        """Return whether any parameter or buffer is a DTensor.

        FSDP1 ``state_dict()`` gathers the full parameter set onto rank 0.
        The live parameters and buffers already answer this question, so a
        model with only local tensors can skip that gather.
        """
        if any(isinstance(tensor, DTensor) for tensor in self.model.parameters()):
            return True
        return any(isinstance(tensor, DTensor) for tensor in self.model.buffers())

    def state_dict(self):
        if self.checkpoint_format == "local_shard":
            model_sd = self.model.state_dict()
            model_sd = {
                key: to_local_if_dtensor(value).cpu()
                if isinstance(value, torch.Tensor)
                else value
                for key, value in model_sd.items()
            }
            optim_sd = self._get_local_optim_state_dicts()

            lr_sched_sd = [lr.state_dict() for lr in self.lr_schedulers]

            out = {
                "model": model_sd,
                "optimizers": optim_sd,
                "lr_schedulers": lr_sched_sd,
                "fsdp_version": self.fsdp_version.value,
                "rng": get_rng_state(),
            }
        else:
            model_sd, optim_sd = get_state_dict(
                model=self.model,
                optimizers=self.optimizers,
                options=self.opts,
            )

            lr_sched_sd = [lr.state_dict() for lr in self.lr_schedulers]

            rng_state = get_rng_state()
            if not self.legacy_rng_state:
                all_rng_states = [rng_state]
                if torch.distributed.is_initialized():
                    all_rng_states = [None] * torch.distributed.get_world_size()
                    torch.distributed.all_gather_object(all_rng_states, rng_state)
                # DCP deduplicates replicated values. Give every rank the same
                # complete set. Tuples are serialized as one DCP value, keeping
                # the saved world size intact when loading with a new topology.
                rng_state = tuple(all_rng_states)

            out = {
                "model": model_sd,
                "optimizers": optim_sd,
                "lr_schedulers": lr_sched_sd,
                "fsdp_version": self.fsdp_version.value,
                "rng": rng_state,
            }
        return out

    def load_state_dict(self, state):
        rng_state = state.get("rng")
        if isinstance(rng_state, tuple):
            distributed = torch.distributed.is_initialized()
            world_size = torch.distributed.get_world_size() if distributed else 1
            rank = torch.distributed.get_rank() if distributed else 0
            if len(rng_state) != world_size and rank == 0:
                get_logger().warning(
                    f"RNG world size mismatch: checkpoint has {len(rng_state)} ranks, "
                    f"current job has {world_size}. Existing ranks restore their saved "
                    "RNG states; new ranks keep their initialized RNG states. "
                    "Training is not exactly reproducible across world size changes."
                )
            rng_state = rng_state[rank] if rank < len(rng_state) else get_rng_state()

        assert "fsdp_version" in state, "Checkpoint is missing FSDP version info."
        ckpt_fsdp_version = FSDPVersion(state["fsdp_version"])
        if ckpt_fsdp_version != self.fsdp_version:
            raise ValueError(
                f"FSDP version mismatch: {ckpt_fsdp_version} != {self.fsdp_version}"
            )

        if self.checkpoint_format == "local_shard":
            model_sd = state["model"]
            if self._has_dtensor():
                model_sd = model_sd.copy()
                for key, target in self.model.state_dict().items():
                    if isinstance(target, DTensor) and key in model_sd:
                        local_tensor = model_sd[key]
                        if local_tensor.shape != target.to_local().shape:
                            raise ValueError(
                                f"Local shard shape mismatch for {key}: "
                                f"{local_tensor.shape} != {target.to_local().shape}. "
                                "local_shard checkpoints require the same model and "
                                "distributed topology used when saving."
                            )
                        # The file stores local tensors, while load_state_dict
                        # expects the global DTensor shape, including for uneven
                        # shards.
                        model_sd[key] = DTensor.from_local(
                            local_tensor.to(target.device),
                            device_mesh=target.device_mesh,
                            placements=target.placements,
                            shape=target.shape,
                            stride=target.stride(),
                        )
            self.model.load_state_dict(model_sd)

            self._load_local_optim_state_dicts(state["optimizers"])

        else:
            set_state_dict(
                model=self.model,
                optimizers=self.optimizers,
                model_state_dict=state["model"],
                optim_state_dict=state.get("optimizers", state.get("optim")),
                options=self.opts,
            )

        # Rebind composite optimizer param_groups after sub-optimizer loads so
        # restored LR schedulers mutate the active group dictionaries.
        for composite in self._composite_optimizers:
            composite.sync_param_groups()

        # lr schedulers
        if "lr_schedulers" in state:
            for lr, lr_sd in zip(self.lr_schedulers, state["lr_schedulers"]):
                lr.load_state_dict(lr_sd)

        if rng_state is not None:
            set_rng_state(rng_state)

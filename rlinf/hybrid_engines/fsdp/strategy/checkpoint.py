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
from contextlib import contextmanager, nullcontext
from threading import Lock
from typing import Any, Literal, Optional, Union
from weakref import WeakKeyDictionary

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
from torch.utils._pytree import tree_iter
from torch.utils.hooks import RemovableHandle

from rlinf.hybrid_engines.fsdp import FSDP, DTensor, FSDPModule
from rlinf.hybrid_engines.fsdp.optim import (
    collect_composite_optimizers,
    unwrap_optimizers,
)
from rlinf.hybrid_engines.fsdp.utils import FSDPVersion, to_local_if_dtensor
from rlinf.scheduler import Cluster, Worker
from rlinf.utils.checkpoint import CheckpointTask
from rlinf.utils.logging import get_logger
from rlinf.utils.utils import get_rng_state, set_rng_state

try:
    from torch.distributed._shard.sharded_tensor import Shard, ShardedTensor
except ImportError:  # pragma: no cover - optional in newer/CPU builds
    Shard = None  # type: ignore[assignment]
    ShardedTensor = None  # type: ignore[assignment]


class FSDPAsyncStagingPool:
    """Reusable CPU staging buffers for FSDP asynchronous checkpoint saving.

    Callers must invoke ``wait_checkpoint()`` before
    staging a new checkpoint so cached buffers are never overwritten while a
    background write is still reading them.
    """

    def __init__(
        self,
        *,
        pin_memory: bool = True,
        pin_memory_min_bytes: int = 4096,
    ) -> None:
        self._buffers: dict[tuple[Any, ...], torch.Tensor] = {}
        self._pin_memory = bool(pin_memory)
        self._pin_memory_min_bytes = int(pin_memory_min_bytes)

    def _should_pin(self, nbytes: int) -> bool:
        return (
            self._pin_memory
            and nbytes >= self._pin_memory_min_bytes
            and Worker.torch_platform is not None
            and Worker.torch_platform.is_available()
            and Worker.torch_device_type != "cpu"
        )

    def _copy_to_buffer(
        self,
        key: tuple[Any, ...],
        tensor: torch.Tensor,
        *,
        pin_memory: Optional[bool] = None,
    ) -> tuple[torch.Tensor, bool]:
        src = tensor.detach()
        is_device = src.device.type != "cpu"
        nbytes = src.numel() * src.element_size()
        want_pin = self._should_pin(nbytes) if pin_memory is None else bool(pin_memory)
        buf = self._buffers.get(key)
        if (
            buf is None
            or buf.shape != src.shape
            or buf.dtype != src.dtype
            or buf.is_pinned() != want_pin
        ):
            buf = torch.empty(
                src.shape,
                dtype=src.dtype,
                pin_memory=want_pin,
                device="cpu",
            )
            self._buffers[key] = buf
        buf.copy_(src, non_blocking=is_device)
        return buf, is_device

    @staticmethod
    def _normalize_key(key: Any) -> Any:
        if isinstance(key, (str, int, float, bool, bytes, tuple)):
            return key
        return id(key)

    def _stage_value(
        self,
        val: Any,
        key_path: tuple[Any, ...],
        *,
        zero_copy_cpu: bool | set[int],
    ) -> tuple[Any, bool]:
        if isinstance(val, torch.Tensor) and isinstance(zero_copy_cpu, set):
            zero_copy_cpu = id(val) in zero_copy_cpu

        if isinstance(val, DTensor):
            local = val.to_local()
            if local.device.type == "cpu" and zero_copy_cpu:
                return val, False
            buf, copied = self._copy_to_buffer(key_path, local)
            staged = DTensor(buf, val._spec, requires_grad=False)
            return staged, copied

        if ShardedTensor is not None and isinstance(val, ShardedTensor):
            local_shards = val.local_shards()
            if zero_copy_cpu and all(
                shard.tensor.device.type == "cpu" for shard in local_shards
            ):
                return val, False
            cpu_device = torch.device("cpu")
            pin = (
                bool(local_shards)
                and all(shard.tensor.numel() > 0 for shard in local_shards)
                and self._should_pin(
                    min(
                        shard.tensor.numel() * shard.tensor.element_size()
                        for shard in local_shards
                    )
                )
            )
            new_shards = []
            copied_any = False
            for idx, shard in enumerate(local_shards):
                buf, copied = self._copy_to_buffer(
                    key_path + (idx,), shard.tensor, pin_memory=pin
                )
                copied_any |= copied
                metadata = copy.deepcopy(shard.metadata)
                if metadata.placement is not None:
                    metadata.placement._device = cpu_device
                new_shards.append(Shard(buf, metadata))
            st_meta = copy.deepcopy(val.metadata())
            st_meta.tensor_properties.requires_grad = False
            st_meta.tensor_properties.pin_memory = bool(
                new_shards and new_shards[0].tensor.is_pinned()
            )
            for meta in st_meta.shards_metadata:
                if meta.placement is not None:
                    meta.placement._device = cpu_device
            staged = ShardedTensor._init_from_local_shards_and_global_metadata(
                new_shards,
                sharded_tensor_metadata=st_meta,
                process_group=val._process_group,
                init_rrefs=val._init_rrefs,
            )
            return staged, copied_any

        if isinstance(val, torch.Tensor):
            if val.device.type == "cpu" and zero_copy_cpu:
                return val, False
            return self._copy_to_buffer(key_path, val)

        if isinstance(val, dict):
            staged_dict: dict[Any, Any] = {}
            copied_any = False
            for k, v in val.items():
                staged_v, copied = self._stage_value(
                    v,
                    key_path + (self._normalize_key(k),),
                    zero_copy_cpu=zero_copy_cpu,
                )
                staged_dict[k] = staged_v
                copied_any |= copied
            return staged_dict, copied_any

        if isinstance(val, list):
            staged_list = []
            copied_any = False
            for idx, item in enumerate(val):
                staged_item, copied = self._stage_value(
                    item,
                    key_path + (idx,),
                    zero_copy_cpu=zero_copy_cpu,
                )
                staged_list.append(staged_item)
                copied_any |= copied
            return staged_list, copied_any

        if isinstance(val, tuple):
            staged_items = []
            copied_any = False
            for idx, item in enumerate(val):
                staged_item, copied = self._stage_value(
                    item,
                    key_path + (idx,),
                    zero_copy_cpu=zero_copy_cpu,
                )
                staged_items.append(staged_item)
                copied_any |= copied
            return tuple(staged_items), copied_any

        if val is None or isinstance(val, (bool, int, float, str, bytes)):
            return val, False

        return copy.deepcopy(val), False

    @torch.no_grad()
    def stage_checkpoint_state(
        self,
        state_dict: dict[str, Any],
        *,
        namespace: str = "main",
        zero_copy_cpu_weights: bool = False,
        guarded_optimizer_tensor_ids: set[int] | None = None,
    ) -> dict[str, Any]:
        """Copy training state except offloaded weights and step-protected CPU tensors."""
        staged: dict[str, Any] = {}
        copied_from_device = False
        for key, value in state_dict.items():
            if key == "model":
                zero_copy = zero_copy_cpu_weights
            elif key in ("optimizers", "optim"):
                zero_copy = guarded_optimizer_tensor_ids or False
            else:
                zero_copy = False
            staged_val, copied = self._stage_value(
                value,
                (namespace, self._normalize_key(key)),
                zero_copy_cpu=zero_copy,
            )
            staged[key] = staged_val
            copied_from_device |= copied

        if copied_from_device:
            Worker.torch_platform.synchronize()
        return staged

    @torch.no_grad()
    def stage_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        namespace: str = "default",
        zero_copy_cpu: bool = False,
    ) -> dict[str, Any]:
        """Stage an arbitrary state dictionary into isolated CPU memory."""
        staged, copied_from_device = self._stage_value(
            state_dict,
            (namespace,),
            zero_copy_cpu=zero_copy_cpu,
        )
        if copied_from_device:
            Worker.torch_platform.synchronize()
        return staged

    def clear(self) -> None:
        """Release all cached CPU staging buffers."""
        self._buffers.clear()


class FSDPCheckpointTask(CheckpointTask):
    """Serialize DCP collectives on a dedicated group and retain reusable CPU buffers."""

    def __init__(self, *, pin_memory: bool, thread_count: int) -> None:
        super().__init__()
        self.pool = FSDPAsyncStagingPool(pin_memory=pin_memory)
        self.thread_count = thread_count
        self.group = None
        self._executor: ThreadPoolExecutor | None = None
        self._futures: list[Future] = []
        self._finish_lock = Lock()
        self._step_hooks: WeakKeyDictionary[Optimizer, RemovableHandle] = (
            WeakKeyDictionary()
        )

    def _remove_step_hooks(self) -> None:
        for handle in self._step_hooks.values():
            handle.remove()
        self._step_hooks.clear()

    @staticmethod
    def _cpu_state_tensors(optimizer: Optimizer) -> Iterator[torch.Tensor]:
        # Copy scalar counters so GPU optimizers with a CPU step never stall.
        for tensor in tree_iter(optimizer.state):
            if (
                isinstance(tensor, torch.Tensor)
                and tensor.device.type == "cpu"
                and tensor.ndim > 0
            ):
                yield tensor

    def _before_step(self, optimizer: Optimizer, args: tuple, kwargs: dict) -> None:
        # Onload may have replaced all borrowed CPU tensors with device copies.
        if self.pending and next(self._cpu_state_tensors(optimizer), None) is None:
            return
        self.wait()

    def _finish(self, blocking: bool) -> bool:
        # Polling must not report an empty queue while a step is draining it.
        if not self._finish_lock.acquire(blocking=blocking):
            return False
        try:
            return super()._finish(blocking)
        finally:
            self._finish_lock.release()

    def guard_optimizer_state(
        self, optimizers: Optimizer | Iterable[Optimizer]
    ) -> set[int]:
        """Return identities of CPU tensors whose next update waits for this save."""
        guarded = set()
        for optimizer in unwrap_optimizers(optimizers):
            tensors = {id(tensor) for tensor in self._cpu_state_tensors(optimizer)}
            if tensors and optimizer not in self._step_hooks:
                self._step_hooks[optimizer] = optimizer.register_step_pre_hook(
                    self._before_step
                )
            guarded.update(tensors)
        return guarded

    def start(self) -> None:
        """Initialize the group on all ranks before any rank-specific writes."""
        # Draining can run inside a pre-hook, while PyTorch iterates its hooks.
        self._remove_step_hooks()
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
        self._remove_step_hooks()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self.pool.clear()
        if self.group is not None and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group(self.group)
        self.group = None


class CheckpointWriter:
    """Write one checkpoint. Relative output paths identify independent staging buffers."""

    def __init__(
        self,
        root: str,
        task: FSDPCheckpointTask | None = None,
        *,
        save_full_model_weights: bool = True,
        zero_copy_weights: bool = False,
        zero_copy_optimizer: bool = False,
    ) -> None:
        self.root = os.path.abspath(root)
        self.save_full_model_weights = save_full_model_weights
        self.task = task
        self._paths: set[str] = set()
        self._zero_copy_weights = zero_copy_weights
        self._zero_copy_optimizer = zero_copy_optimizer
        self.sharded_options = StateDictOptions(
            full_state_dict=False, cpu_offload=task is None
        )
        self.distributed = torch.distributed.is_initialized()
        self.rank = torch.distributed.get_rank() if self.distributed else 0

    @property
    def pending(self) -> bool:
        """Return whether this save has outstanding writes."""
        return self.task is not None and self.task.pending

    def _reserve(self, path: str) -> str:
        key = os.path.relpath(path, self.root)
        if key in (".", "..") or key.startswith(".." + os.sep) or key in self._paths:
            raise ValueError(
                f"Expected a unique checkpoint path under {self.root}, got {path!r}."
            )
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._paths.add(key)
        return key

    @contextmanager
    def _stage_shards(self) -> Iterator[Future[bool] | None]:
        """Require every rank to finish staging before any rank starts DCP."""
        if not self.distributed or torch.distributed.get_world_size() == 1:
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

    def write_state(
        self,
        state: Stateful,
        directory: str,
        *,
        key: Literal["fsdp_checkpoint", "ema_checkpoint"],
        local_shard: bool = False,
    ) -> None:
        """Save a training or EMA state using DCP or a rank-local file."""
        from torch.distributed import checkpoint as dcp

        task = self.task
        primary = key == "fsdp_checkpoint" and os.path.abspath(directory) == self.root
        if local_shard:
            path = os.path.join(
                directory, "local_shard_checkpoint", f"checkpoint_rank_{self.rank}.pt"
            )
        else:
            path = os.path.join(
                directory, "dcp_checkpoint" if key == "fsdp_checkpoint" else key
            )
        if task is None:
            self._reserve(path)
            if local_shard:
                torch.save(state.state_dict(), path)
            else:
                dcp.save({key: state}, checkpoint_id=path)
            if self.distributed:
                torch.distributed.barrier()
            return

        with nullcontext() if local_shard else self._stage_shards() as gate:
            state_dict = state.state_dict()
            namespace = self._reserve(path)
            guarded = None
            if self._zero_copy_optimizer and isinstance(state, Checkpoint):
                guarded = task.guard_optimizer_state(state.optimizers)
            snapshot = task.pool.stage_checkpoint_state(
                state_dict,
                namespace=namespace,
                zero_copy_cpu_weights=primary and self._zero_copy_weights,
                guarded_optimizer_tensor_ids=guarded,
            )

            # Even submitting to the executor can fail on just one rank.
            if not local_shard:
                writer = dcp.FileSystemWriter(
                    path, thread_count=task.thread_count, per_thread_copy_ahead=0
                )

            @torch.no_grad()
            def write() -> None:
                if local_shard:
                    torch.save(snapshot, path)
                elif gate is None or gate.result():
                    dcp.save(
                        {key: snapshot}, storage_writer=writer, process_group=task.group
                    )

            task.submit(write)

    def write_extra(self, state: dict[str, Any], path: str) -> None:
        """Snapshot an auxiliary tensor dictionary under its own relative file name."""
        namespace = self._reserve(path)
        if self.task is None:
            torch.save(state, path)
        else:
            snapshot = self.task.pool.stage_state_dict(state, namespace=namespace)
            self.task.submit(lambda: torch.save(snapshot, path))

    def write_full(
        self, model: torch.nn.Module, path: str, npu_save: Callable[[Any, str], None]
    ) -> None:
        """Gather full weights and publish an independent CPU export on rank zero."""
        # FSDP1 can keep shards on the host while unsharding on an accelerator.
        # Only CPU execution must avoid offloading the gathered storage to itself.
        on_cpu = isinstance(model, FSDP) and model.compute_device.type == "cpu"
        state = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=not on_cpu),
        )
        if self.rank == 0:
            self._reserve(path)
            save = npu_save if Worker.torch_device_type == "npu" else torch.save
            if self.task is None:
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
                self.task.submit(lambda: save(snapshot, path))
        if self.task is None and self.distributed:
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

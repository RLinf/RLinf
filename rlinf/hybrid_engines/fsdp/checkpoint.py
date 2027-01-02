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
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any, TypedDict

import torch
from torch.distributed import checkpoint as dcp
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
from rlinf.utils.utils import clear_memory, get_rng_state, set_rng_state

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


def save_model_state_dict(state_dict: dict, weights_path: Path | str) -> None:
    """Save a full model state dict to disk, moving NPU tensors to CPU first."""
    if Worker.torch_device_type == "npu":
        state_dict = {
            key: value.cpu()
            if isinstance(value, torch.Tensor) and value.device.type == "npu"
            else value
            for key, value in state_dict.items()
        }
        torch.save(state_dict, weights_path, _use_new_zipfile_serialization=True)
    else:
        torch.save(state_dict, weights_path)


class OptimizerProgress(TypedDict):
    """Update count and configured warmup length for the saved optimizer."""

    optimizer_steps: int
    critic_warmup_steps: int


class _TrainingState(Stateful):
    """Training state; DCP state dictionaries must be built on every rank."""

    def __init__(
        self,
        model: FSDP | FSDPModule,
        optimizers: Optimizer | Iterable[Optimizer],
        lr_schedulers: LRScheduler | Iterable[LRScheduler],
        opts: StateDictOptions,
        fsdp_version: FSDPVersion,
        checkpoint_format: str = "dcp",
        optimizer_progress: OptimizerProgress | None = None,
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
        self.optimizer_progress = optimizer_progress
        self._load_metadata: dict | None = None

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
            if self._load_metadata is not None:
                # Older checkpoints or mismatched warmup groups may omit
                # optional param-group role tags in DCP metadata.
                for idx, group in enumerate(optim_sd.get("param_groups", ())):
                    if (
                        "role" in group
                        and f"fsdp_checkpoint.optimizers.param_groups.{idx}.role"
                        not in self._load_metadata
                    ):
                        group.pop("role")

            lr_sched_sd = [lr.state_dict() for lr in self.lr_schedulers]

            rng_state = get_rng_state()
            legacy_rng = (
                self._load_metadata is not None
                and "fsdp_checkpoint.rng" not in self._load_metadata
            )
            if not legacy_rng:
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
        if self.optimizer_progress is not None:
            out["optimizer_progress"] = self.optimizer_progress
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


class Checkpoint:
    """Save and load training state for one checkpoint path on all ranks."""

    def __init__(
        self,
        path: str,
        fsdp_version: FSDPVersion,
        *,
        checkpoint_format: str = "dcp",
    ) -> None:
        self._path = Path(path)
        self._format = checkpoint_format
        self._fsdp_version = fsdp_version
        # Reuse the same source when inspecting progress before loading.
        self._source: dict | tuple[dcp.FileSystemReader, dict] | None = None

    def _open(self) -> dict | tuple[dcp.FileSystemReader, dict]:
        if self._source is not None:
            return self._source

        path = self._path
        rank = torch.distributed.get_rank()
        if self._format == "local_shard":
            shard = path / "local_shard_checkpoint" / f"checkpoint_rank_{rank}.pt"
            if rank == 0:
                get_logger().info(f"Loading local shard checkpoint from {shard.parent}")
            self._source = torch.load(shard, weights_only=False)
        else:
            dcp_dir = path / "dcp_checkpoint"
            if dcp_dir.is_dir():
                path = dcp_dir
            if rank == 0:
                get_logger().info(f"Loading DCP checkpoint from {path}")
            reader = dcp.FileSystemReader(path)
            self._source = (reader, reader.read_metadata().state_dict_metadata)
        return self._source

    def read_optimizer_progress(self) -> OptimizerProgress | None:
        """Read the saved optimizer progress before constructing parameter groups."""
        source = self._open()
        if isinstance(source, dict):
            return source.get("optimizer_progress")
        reader, metadata = source
        if "fsdp_checkpoint.optimizer_progress.optimizer_steps" not in metadata:
            return None

        progress = OptimizerProgress(optimizer_steps=0, critic_warmup_steps=0)
        dcp.load(
            {"fsdp_checkpoint": {"optimizer_progress": progress}},
            storage_reader=reader,
        )
        return progress

    def load(
        self,
        model: FSDP | FSDPModule,
        optimizers: Optimizer | Iterable[Optimizer],
        lr_schedulers: LRScheduler | Iterable[LRScheduler],
    ) -> None:
        """Restore into the supplied model, optimizers, and schedulers on every rank."""
        source = self._open()
        self._source = None
        training_state = _TrainingState(
            model=model,
            optimizers=optimizers,
            lr_schedulers=lr_schedulers,
            opts=StateDictOptions(full_state_dict=False, cpu_offload=True),
            fsdp_version=self._fsdp_version,
            checkpoint_format=self._format,
        )
        if isinstance(source, dict):
            training_state.load_state_dict(source)
        else:
            reader, metadata = source
            training_state._load_metadata = metadata
            dcp.load(
                {"fsdp_checkpoint": training_state},
                storage_reader=reader,
            )

        torch.distributed.barrier()

    def save(
        self,
        model: FSDP | FSDPModule,
        optimizers: Optimizer | Iterable[Optimizer],
        lr_schedulers: LRScheduler | Iterable[LRScheduler],
        *,
        save_full_model_weights: bool = True,
        optimizer_progress: OptimizerProgress | None = None,
        async_task: FSDPCheckpointTask | None = None,
    ) -> None:
        """Export full weights if requested, then save the training state shards.

        All ranks must call this function with initialized optimizer state.
        When ``async_task`` is provided, DCP shards are staged to CPU and written
        in the background after any synchronous full-weight export completes.
        """
        if async_task is not None and self._format != "dcp":
            raise ValueError(f"Async FSDP saves require dcp, got {self._format!r}.")
        self._source = None
        clear_memory()
        torch.distributed.barrier()
        rank = torch.distributed.get_rank()

        if save_full_model_weights:
            opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
            model_state = get_model_state_dict(model=model, options=opts)
            if rank == 0:
                weights_dir = self._path / "model_state_dict"
                weights_dir.mkdir(parents=True, exist_ok=True)
                save_model_state_dict(model_state, weights_dir / "full_weights.pt")
            del model_state
            torch.distributed.barrier()

        training_state = _TrainingState(
            model,
            optimizers,
            lr_schedulers,
            StateDictOptions(full_state_dict=False, cpu_offload=async_task is None),
            fsdp_version=self._fsdp_version,
            checkpoint_format=self._format,
            optimizer_progress=optimizer_progress,
        )
        if self._format == "local_shard":
            shard_dir = self._path / "local_shard_checkpoint"
            shard_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                training_state.state_dict(), shard_dir / f"checkpoint_rank_{rank}.pt"
            )
            torch.distributed.barrier()
            return

        dcp_dir = self._path / "dcp_checkpoint"
        if async_task is None:
            dcp.save({"fsdp_checkpoint": training_state}, checkpoint_id=dcp_dir)
            torch.distributed.barrier()
            return

        async_task.start()
        with async_task.stage_shards() as gate:
            snapshot = stage_checkpoint_state(
                training_state.state_dict(),
                pin_memory=async_task.pin_memory,
                streamed_adamw=isinstance(training_state.optimizers, StreamedAdamW),
            )
            writer = dcp.FileSystemWriter(
                str(dcp_dir),
                thread_count=async_task.thread_count,
                per_thread_copy_ahead=0,
            )

            @torch.no_grad()
            def write() -> None:
                if gate is None or gate.result():
                    dcp.save(
                        {"fsdp_checkpoint": snapshot},
                        storage_writer=writer,
                        process_group=async_task.group,
                    )

            async_task.submit(write)

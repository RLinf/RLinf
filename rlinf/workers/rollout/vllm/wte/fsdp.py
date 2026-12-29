# Copyright 2026 The RLinf Authors.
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

"""Stream sharded FSDP checkpoints to vLLM over colocated IPC or packed NCCL."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from rlinf.hybrid_engines.weight_syncer import BucketWeightSyncer
from rlinf.scheduler import Worker, WorkerAddress
from rlinf.scheduler.manager import ConnectionManager
from rlinf.utils.logging import get_logger
from rlinf.utils.precision import torch_dtype_from_precision
from rlinf.workers.rollout.utils import RankMapper
from rlinf.workers.rollout.vllm.wte.client import WteHttpClient
from rlinf.workers.rollout.vllm.wte.cuda_ipc import validate_cuda_device
from rlinf.workers.rollout.vllm.wte.nccl_sender import NcclWteSender

if TYPE_CHECKING:
    from rlinf.utils.placement import ModelParallelComponentPlacement


class WteWeightSyncer:
    """Own persistent WTE HTTP/NCCL transport handles for one FSDP actor rank."""

    def __init__(
        self,
        group_name: str,
        placement: ModelParallelComponentPlacement,
        *,
        rank: int,
        device: int,
        bucket_size: int,
        sync_precision: int | str | None,
        param_names: list[str],
    ) -> None:
        validate_cuda_device(device)
        self._param_names = list(param_names)
        self._syncer = BucketWeightSyncer(
            bucket_size=bucket_size,
            bucket_dtype=torch_dtype_from_precision(sync_precision),
            bucket_device=torch.device(Worker.torch_device_type, device),
        )
        if placement.is_disaggregated:
            senders = RankMapper.get_rollout_instance_to_actor_rank_map(placement)
            instances = tuple(
                instance for instance, actor in senders.items() if actor == rank
            )
        else:
            instances = (rank,)

        manager = ConnectionManager.get_proxy()
        with ExitStack() as resources:
            clients: list[WteHttpClient] = []
            for instance in instances:
                receiver = placement.rollout_model_instance_entry_process_rank(instance)
                name = WorkerAddress(group_name, receiver).get_name()
                url = manager.get_http_endpoint(name)
                if not url:
                    raise RuntimeError(f"No vLLM endpoint registered for {name}")
                client = WteHttpClient(url, device_index=device)
                resources.callback(client.close)
                clients.append(client)
            # The CUDA allocator can reuse packed buffers across updates on the same stream.
            self._transfer_stream = (
                Worker.torch_platform.Stream(device=self._syncer.bucket_device)
                if clients and self._syncer.bucket_device.type == "cuda"
                else None
            )
            broadcast: Callable[[dict[str, torch.Tensor]], None] | None = None
            if placement.is_disaggregated and clients:
                sender = NcclWteSender(device_index=device)
                # On normal exit RLinf stops the server processes before actors.
                # After a failed collective, peer shutdown is best effort.
                # A receiver with an open update requires server shutdown.
                resources.callback(sender.destroy, shutdown_receivers=False)
                sender.init_group(clients, placement.rollout_gpus_per_process)
                broadcast = sender.broadcast_tensors
            elif clients:
                clients[0].init_weight_transfer_engine()
            self._clients = clients
            self._broadcast = broadcast
            self._resources = resources.pop_all()

    def sync(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        version: int | None = None,
    ) -> None:
        """Stream one sharded FSDP checkpoint to the bound vLLM instances."""
        if version is None:
            raise ValueError("Expected the target rollout version")
        asyncio.run(
            sync_fsdp_buckets(
                self._clients,
                self._syncer,
                state_dict,
                self._param_names,
                version,
                transfer_stream=self._transfer_stream,
                broadcast=self._broadcast,
            )
        )

    def close(self) -> None:
        """Release all bound WTE HTTP clients and NCCL communicators."""
        self._resources.close()


def _check_bucket_plan(
    state_dict: dict[str, torch.Tensor],
    names: list[str],
    syncer: BucketWeightSyncer,
    version: int,
) -> None:
    # Every rank must enter full_tensor() collectives and bucket boundaries in order.
    layout = []
    missing = []
    for name in names:
        value = state_dict.get(name)
        if not isinstance(value, torch.Tensor):
            missing.append(name)
            continue
        placements = value.placements if isinstance(value, DTensor) else None
        layout.append((name, value.shape, value.dtype, placements))
    if dist.get_world_size() > 1:
        # Exchange fixed-size fingerprints before gathering tensors. A changed
        # shape or missing key on any rank must still stop every sender.
        plan = (version, syncer.bucket_size, syncer.bucket_dtype, layout, missing)
        digest = hashlib.sha256(repr(plan).encode()).digest()
        local = torch.tensor(
            list(digest), dtype=torch.uint8, device=syncer.bucket_device
        )
        plans = local.new_empty((dist.get_world_size(), local.numel()))
        dist.all_gather_into_tensor(plans.view(-1), local)
        if not torch.equal(plans, local.expand_as(plans)):
            raise ValueError("FSDP ranks disagree on the vLLM weight bucket plan")
    if missing:
        raise ValueError(f"Missing FSDP tensors for vLLM: {missing!r}")


async def sync_fsdp_buckets(
    clients: list[WteHttpClient],
    syncer: BucketWeightSyncer,
    state_dict: dict[str, torch.Tensor],
    param_names: list[str],
    version: int,
    *,
    transfer_stream: torch.Stream | None,
    broadcast: Callable[[dict[str, torch.Tensor]], None] | None = None,
) -> None:
    """Gather in lockstep and commit only after all ranks finish streaming."""
    names = (
        syncer.param_names_need_sync
        if syncer.sender_initialized()
        else sorted(param_names)
    )
    _check_bucket_plan(state_dict, names, syncer, version)
    loop = asyncio.get_running_loop()
    pending: asyncio.Future[None] | None = None
    error: Exception | None = None

    # Ranks without receivers follow the same schedule as the broadcasters.
    overlap_ipc = broadcast is None and bool(clients)
    transmit = clients[0].update_weights if overlap_ipc else broadcast

    @contextmanager
    def capture_setup_error() -> Iterator[None]:
        # A sender can fail before it has a future. Report this at the same
        # collective as an executor failure so every rank stops together.
        nonlocal error
        try:
            yield
        except Exception as exc:
            error = exc

    async def wait_for_send() -> None:
        nonlocal pending, error
        if pending is not None:
            try:
                # Cancelling the coroutine cannot stop the executor thread.
                await asyncio.shield(pending)
            except Exception as exc:
                error = exc
            pending = None

        # Stop together at the bucket boundary if sending failed.
        if dist.get_world_size() > 1:
            local_error = error is not None
            failed = torch.tensor(int(local_error), device=syncer.bucket_device)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if failed.item() and not local_error:
                raise RuntimeError("Another FSDP rank failed to send vLLM weights")
        if error is not None:
            raise error

    def submit_bucket(bucket: dict[str, torch.Tensor]) -> None:
        nonlocal pending
        if transmit is None:
            return
        syncer.strip_metadata(bucket)
        if transfer_stream is None:
            pending = loop.run_in_executor(None, transmit, bucket)
            return

        # Record readiness on the producer before it queues the next gather.
        ready = Worker.torch_platform.current_stream(
            syncer.bucket_device
        ).record_event()

        def transfer() -> None:
            # Stream selection is thread-local. Both IPC and packed NCCL use
            # the current stream in this executor thread.
            with Worker.torch_platform.stream(transfer_stream):
                transfer_stream.wait_event(ready)
                for tensor in bucket.values():
                    tensor.record_stream(transfer_stream)
                transmit(bucket)

        pending = loop.run_in_executor(None, transfer)

    first_bucket = True

    async def send(bucket: dict[str, torch.Tensor]) -> None:
        nonlocal first_bucket
        if first_bucket or overlap_ipc:
            await wait_for_send()
            first_bucket = False
        with capture_setup_error():
            submit_bucket(bucket)
        if not overlap_ipc:
            # NCCL forbids concurrent launches from the broadcast thread
            # and the next FSDP gather on the same device.
            await wait_for_send()

    if not syncer.sender_initialized():
        await syncer.init_sender(state_dict, param_names_need_sync=names, send=send)

    def start() -> None:
        for client in clients:
            client.start_weight_update()

    def finish() -> None:
        for client in clients:
            client.finish_weight_update(weight_version=str(version))

    # Overlap startup with the first gather. Every rank checks the result before
    # sending its first bucket, including ranks with no local receiver.
    if clients:
        with capture_setup_error():
            pending = loop.run_in_executor(None, start)
    try:
        # AsyncAgentRunner uses the learner's global step as the rollout version.
        await syncer.sync(
            state_dict,
            send=send,
            policy_step=version,
            version=version,
            discard_output=transmit is None,
        )
        if overlap_ipc:
            await wait_for_send()

        # A failed commit must also fail ranks with no local receiver.
        if clients:
            with capture_setup_error():
                pending = loop.run_in_executor(None, finish)
        await wait_for_send()
    except BaseException:
        # A local staging failure can interrupt a bucket between two gathers.
        # Drain only our outstanding send and let the worker report the failure.
        # A new collective here could race the next full_tensor() on other ranks.
        if pending is not None:
            try:
                await pending
            except Exception:
                get_logger().exception("Failed to drain the pending vLLM weight send")
        raise

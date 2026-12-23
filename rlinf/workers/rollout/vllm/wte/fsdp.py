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
from collections.abc import Callable
from contextlib import ExitStack
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from rlinf.hybrid_engines.weight_syncer import BucketWeightSyncer
from rlinf.scheduler import WorkerAddress
from rlinf.scheduler.manager import ConnectionManager
from rlinf.utils.logging import get_logger
from rlinf.utils.precision import torch_dtype_from_precision
from rlinf.workers.rollout.vllm.wte.client import WteHttpClient
from rlinf.workers.rollout.vllm.wte.cuda_ipc import validate_cuda_device
from rlinf.workers.rollout.vllm.wte.nccl_sender import NcclWteSender

if TYPE_CHECKING:
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor


def bind_weight_sync(
    actor: FSDPActor,
) -> tuple[Callable[..., None], Callable[[], None]]:
    """Keep the WTE group alive across steps and close it when the actor exits."""
    placement = actor._component_placement
    device = actor.device
    validate_cuda_device(device)
    syncer = BucketWeightSyncer(
        bucket_size=actor.bucket_capacity,
        bucket_dtype=torch_dtype_from_precision(actor._cfg.get("sync_precision")),
        bucket_device=torch.device(actor.torch_device_type, device),
        is_agent=True,
    )
    # Every FSDP rank gathers. Only rank zero joins the disaggregated WTE group.
    if placement.is_disaggregated:
        ranks = (
            [
                placement.rollout_model_instance_entry_process_rank(i)
                for i in range(placement.rollout_num_model_instances)
            ]
            if actor._rank == 0
            else []
        )
    else:
        ranks = [actor._weight_dst_rank_in_rollout[0]]

    manager = ConnectionManager.get_proxy()
    with ExitStack() as resources:
        clients = []
        for receiver in ranks:
            name = WorkerAddress(actor._rollout_group_name, receiver).get_name()
            url = manager.get_http_endpoint(name)
            if not url:
                raise RuntimeError(f"No vLLM endpoint registered for {name}")
            client = WteHttpClient(
                url,
                device_index=device,
            )
            resources.callback(client.close)
            clients.append(client)
        broadcast = None
        if placement.is_disaggregated and clients:
            sender = NcclWteSender(device_index=device)
            # On normal exit RLinf stops the server processes before actors.
            # Failed collectives abort both ends immediately in the sender.
            resources.callback(sender.destroy, shutdown_receivers=False)
            sender.init_group(clients, placement.rollout_gpus_per_process)
            broadcast = sender.broadcast_tensors
        elif clients:
            clients[0].init_weight_transfer_engine()

        def sync(state_dict: dict, *, version: int) -> None:
            if version is None:
                raise ValueError("Expected the target rollout version")
            asyncio.run(
                sync_fsdp_buckets(
                    clients,
                    syncer,
                    state_dict,
                    actor.param_names_need_sync,
                    version,
                    broadcast=broadcast,
                )
            )

        return sync, resources.pop_all().close


def _check_bucket_plan(
    state_dict: dict[str, torch.Tensor],
    names: list[str],
    syncer: BucketWeightSyncer,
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
        plan = (syncer.bucket_size, syncer.bucket_dtype, layout, missing)
        plans = [None] * dist.get_world_size()
        dist.all_gather_object(plans, plan)
        if any(other != plan for other in plans):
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
    broadcast: Callable | None = None,
) -> None:
    """Gather in lockstep and commit only after all ranks finish streaming."""
    names = (
        syncer.param_names_need_sync
        if syncer.sender_initialized()
        else sorted(param_names)
    )
    _check_bucket_plan(state_dict, names, syncer)
    loop = asyncio.get_running_loop()
    pending = None

    def transmit(bucket: dict) -> None:
        if broadcast is not None:
            broadcast(bucket)
        elif clients:
            clients[0].update_weights(bucket)

    async def wait_for_send() -> None:
        nonlocal pending
        previous, pending = pending, None
        error = None
        try:
            await previous
        except Exception as exc:
            error = exc

        # Stop together at the bucket boundary if sending failed.
        if dist.get_world_size() > 1:
            local_error = error is not None
            failed = torch.tensor(int(local_error), device=syncer.bucket_device)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if failed.item() and not local_error:
                raise RuntimeError("Another FSDP rank failed to send vLLM weights")
        if error is not None:
            raise error

    async def send(bucket: dict[str, torch.Tensor]) -> None:
        nonlocal pending
        bucket.pop(BucketWeightSyncer._TOTAL_BUCKETS_KEY, None)
        bucket.pop(BucketWeightSyncer._SYNCER_VERSION_KEY, None)
        await wait_for_send()
        # Submit immediately so the next gather overlaps this HTTP request. The
        # executor and IPC encoder keep the tensors live through the response.
        pending = loop.run_in_executor(None, transmit, bucket)

    if not syncer.sender_initialized():
        await syncer.init_sender(state_dict, param_names_need_sync=names, send=send)

    def start() -> None:
        for client in clients:
            client.start_weight_update()

    # Overlap startup with the first gather. Every rank checks the result before
    # sending its first bucket, including ranks with no local receiver.
    pending = loop.run_in_executor(None, start)
    try:
        await syncer.sync(state_dict, send=send, version=version)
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
    await wait_for_send()
    for client in clients:
        client.finish_weight_update(weight_version=str(version))

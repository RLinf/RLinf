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

"""Stream sharded FSDP checkpoints to an initialized, colocated vLLM server."""

from __future__ import annotations

import asyncio

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from rlinf.hybrid_engines.weight_syncer import BucketWeightSyncer
from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.vllm.wte.client import WteHttpClient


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
    client: WteHttpClient,
    syncer: BucketWeightSyncer,
    state_dict: dict[str, torch.Tensor],
    param_names: list[str],
    version: int,
) -> None:
    """Gather and send one checkpoint while the server worker owns the update.

    Args:
        client: Actor's IPC connection to its colocated receiver.
        syncer: Bucket sender reused across training steps.
        state_dict: Sharded checkpoint with Hugging Face parameter names.
        param_names: Parameters and persistent buffers selected before wrapping.
        version: Local bucket metadata, independent of the published version.
    """
    names = (
        syncer.param_names_need_sync
        if syncer.sender_initialized()
        else sorted(param_names)
    )
    _check_bucket_plan(state_dict, names, syncer)
    loop = asyncio.get_running_loop()
    pending = None

    async def wait_for_send(*, gather_failed: bool = False) -> None:
        nonlocal pending
        if pending is None:
            return
        previous, pending = pending, None
        error = None
        try:
            await previous
        except Exception as exc:
            error = exc

        # Stop together at the bucket boundary if gathering or sending failed.
        if dist.get_world_size() > 1:
            local_error = gather_failed or error is not None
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
        pending = loop.run_in_executor(None, client.update_weights, bucket)

    if not syncer.sender_initialized():
        await syncer.init_sender(state_dict, param_names_need_sync=names, send=send)
    try:
        await syncer.sync(state_dict, send=send, version=version)
    except BaseException:
        # A gather failure can leave the previous bucket in flight.
        if pending is not None:
            try:
                await wait_for_send(gather_failed=True)
            except Exception:
                get_logger().exception("Failed to drain the pending vLLM weight send")
        raise
    await wait_for_send()

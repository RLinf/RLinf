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

"""Direct, bucketed transfer from an FSDP actor to a colocated receiver."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch

from rlinf.hybrid_engines.weight_syncer.bucket_syncer import (
    BucketWeightSyncer,
    iter_named_tensor_buckets,
)
from rlinf.workers.rollout.vllm.wte.client import WteHttpClient


def push_fsdp_weights(
    client: WteHttpClient,
    items: Iterable[tuple[str, torch.Tensor]],
    version: int,
    *,
    bucket_size: int,
    convert: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
) -> int:
    """Stream a full update. Each FSDP rank must traverse the same keys in order.

    Use one colocated receiver per participating rank. Only selected tensors
    should be passed in. Conversion runs after gathering each bucket.
    """
    if bucket_size <= 0:
        raise ValueError("bucket_size must be positive")
    sent = 0

    def buckets():
        nonlocal sent
        for bucket in iter_named_tensor_buckets(
            items,
            version,
            bucket_size=bucket_size,
            bucket_device=torch.device("cuda", client.device_index),
        ):
            bucket.pop(BucketWeightSyncer._TOTAL_BUCKETS_KEY, None)
            bucket.pop(BucketWeightSyncer._SYNCER_VERSION_KEY, None)
            yield convert(bucket) if convert else bucket
            del bucket
            sent += 1

    client.sync_buckets(buckets(), str(version))
    return sent

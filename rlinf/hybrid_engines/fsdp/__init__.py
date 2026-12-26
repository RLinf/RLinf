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


import torch
from packaging import version

try:
    from torch.distributed.tensor import DTensor, Replicate, Shard
except ImportError:
    from torch.distributed._tensor import DTensor, Replicate, Shard  # noqa: F401


def to_local_if_dtensor(tensor: torch.Tensor | DTensor) -> torch.Tensor:
    """Return the local shard of ``tensor`` if it is a ``DTensor``.

    Taken and modified from: https://github.com/NVIDIA/Megatron-LM/blob/605f618f237cda8fa80132bc2ccff933512d5a0d/megatron/core/utils.py#L746
    """
    with torch.no_grad():
        return tensor.to_local() if isinstance(tensor, DTensor) else tensor


if version.parse(torch.__version__) >= version.parse("2.6.0"):
    from torch.distributed.fsdp import (
        BackwardPrefetch,
        CPUOffload,
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        OffloadPolicy,
        ShardingStrategy,
        fully_shard,
    )
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

elif version.parse(torch.__version__) >= version.parse("2.4.0"):
    from torch.distributed._composable.fsdp import (  # noqa: F401
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        OffloadPolicy,
        fully_shard,
    )
    from torch.distributed.fsdp import (  # noqa: F401
        BackwardPrefetch,
        CPUOffload,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.fully_sharded_data_parallel import (
        FullyShardedDataParallel as FSDP,  # noqa: F401
    )
else:
    raise ImportError(f"Unsupported torch version: {version.parse(torch.__version__)}")

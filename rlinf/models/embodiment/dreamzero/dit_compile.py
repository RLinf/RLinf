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

"""Whole-block ``torch.compile`` for the DreamZero DiT."""

import os

import torch._inductor.config as inductor_config
import torch.nn as nn

from rlinf.utils.logging import get_logger

# Inductor's mixed-order reduction kernels for these blocks need more shared
# memory per block than sm_120 provides (99 KB).
_MIX_ORDER_REDUCTION_MIN_SHARED_MEMORY = 128 * 1024
_MIX_ORDER_REDUCTION_ENV = "TORCHINDUCTOR_MIX_ORDER_REDUCTION"


def configure_inductor_for_dit_blocks(shared_memory_per_block: int) -> None:
    """Disable Inductor mixed-order reduction when its kernels cannot fit.

    Args:
        shared_memory_per_block: Opt-in shared memory per thread block of the
            training GPU, in bytes. A ``TORCHINDUCTOR_MIX_ORDER_REDUCTION`` set
            by the user takes precedence.
    """
    if (
        shared_memory_per_block < _MIX_ORDER_REDUCTION_MIN_SHARED_MEMORY
        and _MIX_ORDER_REDUCTION_ENV not in os.environ
    ):
        inductor_config.triton.mix_order_reduction = False
        get_logger().info(
            "[DreamZero] %d bytes of shared memory per block: disabled Inductor "
            "mixed-order reduction for DiT block compilation",
            shared_memory_per_block,
        )


def compile_dit_blocks(blocks: nn.ModuleList) -> None:
    """Compile every DiT block in place with ``torch.compile(mode="default")``.

    ``nn.Module.compile`` keeps each block and its state-dict keys, so
    checkpoints, FSDP wrapping, and gradient checkpointing see the same modules.
    """
    for block in blocks:
        block.compile(mode="default")
    get_logger().info("[DreamZero] compiled %d DiT blocks", len(blocks))

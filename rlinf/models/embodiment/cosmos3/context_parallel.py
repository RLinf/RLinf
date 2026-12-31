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


"""Context parallelism for native Cosmos3 SFT under RLinf FSDP2."""

from collections.abc import Callable

import torch
import torch.distributed as dist
from omegaconf import DictConfig
from torch import nn


def _scale_sharded_gradients(
    module: nn.Module, inputs: tuple, output: tuple, *, size: int
) -> None:
    # Native DTensor Shard -> Replicate slices the gradient on backward.
    # Compensate FSDP's mean only upstream of the gather, leaving decoders alone.
    pack, _ = output
    for key in ("causal_seq", "full_only_seq"):
        shard = pack[key]
        if shard.requires_grad:
            shard.register_hook(lambda grad: grad * size)


def build_context_parallel_model(model: DictConfig, device_type: str) -> nn.Module:
    """Build native CP meshes on the worker device while materializing weights on CPU."""
    from functools import partial

    from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel
    from cosmos_framework.utils.generator.parallelism import ParallelDims

    size = model.config.parallelism.context_parallel_shard_degree

    class _SftOmni(OmniMoTModel):
        def set_up_parallelism(self) -> None:
            # Native inference mode suppresses a second FSDP wrap, but keeps CP.
            self.parallel_dims = ParallelDims(
                enable_inference_mode=True,
                world_size=dist.get_world_size(),
                dp_shard=1,
                cfgp=1,
                cp=size,
            )
            self.parallel_dims.build_meshes(device_type=device_type)

    omni = _SftOmni(config=model.config)
    omni.net.language_model.register_forward_hook(
        partial(_scale_sharded_gradients, size=size)
    )
    return omni


class ContextParallelPacks:
    """Rotate the native rank-partitioned CPU packs through each CP group."""

    def __init__(self, size: int) -> None:
        world = dist.get_world_size()
        if size < 2 or world % size:
            raise ValueError(
                f"Expected CP size >= 2 dividing world size {world}, got {size}"
            )
        # Match ParallelDims' contiguous CP axis without staging CPU video on the accelerator.
        self.group, _ = dist.new_subgroups(group_size=size, backend="gloo")
        self.size = size

    def next_pack(self, index: int, read: Callable[[], dict]) -> dict:
        """Read one source's pack per microstep, visiting every source per update."""
        source = index % self.size
        payload: list[dict | str | None] = [None]
        if dist.get_rank(self.group) == source:
            try:
                payload[0] = read()
            except Exception as exc:
                payload[0] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(
            payload, group=self.group, group_src=source, device=torch.device("cpu")
        )
        pack = payload[0]
        if not isinstance(pack, dict):
            raise RuntimeError(
                f"Expected a Cosmos3 pack from CP rank {source}, got {pack}"
            )
        return pack

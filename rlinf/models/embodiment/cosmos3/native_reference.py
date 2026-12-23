# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load replicated native-adapter EMA into an FSDP reference without base copies."""

import torch
from torch.distributed.tensor import DTensor, distribute_tensor

from .weight_mapping import strip_wrapper_prefixes


@torch.no_grad()
def load_native_reference_state(model, state):
    targets = {}
    for name, value in model.state_dict().items():
        normalized = strip_wrapper_prefixes(name)
        if normalized in targets:
            raise ValueError(f"Duplicate reference state name: {normalized}")
        targets[normalized] = value
    prepared = []
    for name, value in state.items():
        normalized = strip_wrapper_prefixes(name)
        if normalized not in targets:
            raise ValueError(f"Unknown reference state name: {normalized}")
        target = targets[normalized]
        if not torch.is_tensor(value) or value.shape != target.shape:
            raise ValueError(f"Invalid reference state shape for {normalized}")
        prepared.append((target, value))
    for target, value in prepared:
        if isinstance(target, DTensor):
            local = target.to_local()
            full = value.detach().to(device=local.device, dtype=local.dtype)
            # Every actor already owns the same full EMA. Local distribution
            # preserves the shard layout without broadcasting a frozen base.
            shard = distribute_tensor(
                full,
                device_mesh=target.device_mesh,
                placements=target.placements,
                src_data_rank=None,
            )
            local.copy_(shard.to_local())
        else:
            target.copy_(value.detach().to(device=target.device, dtype=target.dtype))

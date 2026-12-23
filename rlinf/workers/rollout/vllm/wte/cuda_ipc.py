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

"""NVIDIA transport checks and CUDA IPC serialization for WTE."""

import base64
import pickle
from typing import Any, Optional

import torch

from rlinf.scheduler import AcceleratorType, Worker


def validate_cuda_device(device_index: int) -> None:
    """Reject unsupported trainers before opening a remote update session."""
    if (
        Worker.accelerator_type != AcceleratorType.NV_GPU
        or not Worker.torch_platform.is_available()
    ):
        raise RuntimeError("WTE IPC and NCCL require an available NVIDIA CUDA device")
    count = Worker.torch_platform.device_count()
    if not 0 <= device_index < count:
        raise ValueError(
            f"Expected a CUDA device index in [0, {count}), got {device_index}"
        )


def _encode_cuda_ipc_handles(
    tensors: dict[str, torch.Tensor],
    device_index: Optional[int] = None,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Serialize CUDA tensors into a vLLM ``IPCWeightTransferEngine`` payload.

    Returns ``(payload, live_tensors)``; callers must keep ``live_tensors`` alive
    until the HTTP ``/update_weights`` request completes so CUDA IPC handles stay valid.
    """
    from torch.multiprocessing.reductions import reduce_tensor

    target_device = (
        torch.device(f"cuda:{device_index}") if device_index is not None else None
    )
    names: list[str] = []
    dtype_names: list[str] = []
    shapes: list[list[int]] = []
    handle_dicts: list[dict[str, tuple]] = []
    live_tensors: list[torch.Tensor] = []

    for name, tensor in tensors.items():
        t = tensor.detach()
        if target_device is not None:
            t = t.to(device=target_device)
        elif not t.is_cuda:
            t = t.to(Worker.torch_platform.current_device())
        t = t.contiguous()
        live_tensors.append(t)
        dev_uuid = str(Worker.torch_platform.get_device_properties(t.device).uuid)
        _, args = reduce_tensor(t)
        names.append(name)
        dtype_names.append(str(t.dtype).replace("torch.", ""))
        shapes.append(list(t.shape))
        handle_dicts.append({dev_uuid: args})

    Worker.torch_platform.synchronize(target_device)
    payload = {
        "names": names,
        "dtype_names": dtype_names,
        "shapes": shapes,
        "ipc_handles_pickled": base64.b64encode(pickle.dumps(handle_dicts)).decode(
            "ascii"
        ),
    }
    return payload, live_tensors

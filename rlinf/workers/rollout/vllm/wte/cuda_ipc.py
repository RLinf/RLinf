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
from typing import Any

import torch

from rlinf.scheduler import AcceleratorType, Worker
from rlinf.utils.logging import get_logger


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
    device_index: int,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Serialize CUDA tensors into a vLLM ``IPCWeightTransferEngine`` payload.

    Returns ``(payload, live_tensors)``; callers must keep ``live_tensors`` alive
    until the HTTP ``/update_weights`` request completes so CUDA IPC handles stay valid.
    """
    from torch.multiprocessing.reductions import reduce_tensor

    target_device = torch.device(f"cuda:{device_index}")
    names: list[str] = []
    dtype_names: list[str] = []
    shapes: list[list[int]] = []
    handle_dicts: list[dict[str, tuple]] = []
    live_tensors: list[torch.Tensor] = []

    try:
        for name, tensor in tensors.items():
            t = tensor.detach().to(device=target_device).contiguous()
            live_tensors.append(t)
            dev_uuid = str(Worker.torch_platform.get_device_properties(t.device).uuid)
            names.append(name)
            dtype_names.append(str(t.dtype).replace("torch.", ""))
            shapes.append(list(t.shape))
            _, args = reduce_tensor(t)
            handle_dicts.append({dev_uuid: args})

        # Publish IPC handles once this bucket's copies are visible to the receiver.
        Worker.torch_platform.current_stream(target_device).synchronize()
        payload = {
            "names": names,
            "dtype_names": dtype_names,
            "shapes": shapes,
            "ipc_handles_pickled": base64.b64encode(pickle.dumps(handle_dicts)).decode(
                "ascii"
            ),
        }
        return payload, live_tensors
    except BaseException:
        # No request has been dispatched. Each export owns a counter, even
        # when several tensors share the same storage.
        for by_device in handle_dicts:
            (args,) = by_device.values()
            try:
                # Match torch.multiprocessing.reductions.rebuild_cuda_tensor.
                storage_cls, device = args[4], args[6]
                handle, offset = args[11:13]
                if handle is not None:
                    storage_cls._release_ipc_counter(handle, offset, device=device)
            except Exception:
                get_logger().exception("Failed to release a CUDA IPC counter")
        raise

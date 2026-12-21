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


"""Exercise CUDA IPC and NCCL device selection on NVIDIA GPUs."""

import base64
import multiprocessing
import os
import pickle
import time
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor

from rlinf.workers.rollout.nccl_wte_sender import NcclWteSender
from rlinf.workers.rollout.wte_cuda import _encode_cuda_ipc_handles


def _send(connection, gpu_uuid, pair, senders_ready):
    os.environ["CUDA_VISIBLE_DEVICES"] = f"GPU-{gpu_uuid}"
    for version in (1, 2):
        base = pair * 32 + version
        weights = {
            "weight": torch.arange(12, dtype=torch.float32).reshape(3, 4).T + base,
            "bias": torch.full((4,), base + 3, dtype=torch.bfloat16),
        }
        payload, keepalive = _encode_cuda_ipc_handles(weights, device_index=0)
        senders_ready.wait(timeout=60)
        connection.send(payload)
        assert connection.recv() == version
        del keepalive
    connection.close()


def _receive(connection, gpu_uuid, pair):
    os.environ["CUDA_VISIBLE_DEVICES"] = f"GPU-{gpu_uuid}"
    assert str(torch.cuda.get_device_properties(0).uuid) == gpu_uuid
    for version in (1, 2):
        payload = connection.recv()
        # All pickle bytes come from the paired sender over its private pipe.
        handles = pickle.loads(base64.b64decode(payload["ipc_handles_pickled"]))
        received = {}
        for name, by_gpu, shape, dtype in zip(
            payload["names"],
            handles,
            payload["shapes"],
            payload["dtype_names"],
            strict=True,
        ):
            (actual_gpu,) = by_gpu
            assert actual_gpu == gpu_uuid
            args = list(by_gpu[gpu_uuid])
            args[6] = 0
            tensor = rebuild_cuda_tensor(*args)
            assert list(tensor.shape) == shape and str(tensor.dtype) == f"torch.{dtype}"
            received[name] = tensor.clone()
            del tensor
        base = pair * 32 + version
        expected = (
            torch.arange(12, device="cuda", dtype=torch.float32).reshape(3, 4).T + base
        )
        assert torch.equal(received["weight"], expected)
        assert torch.equal(
            received["bias"],
            torch.full((4,), base + 3, dtype=torch.bfloat16, device="cuda"),
        )
        x = torch.tensor([2.0, 4.0, 1.0], device="cuda")
        torch.testing.assert_close(
            received["weight"] @ x + received["bias"], expected @ x + base + 3
        )
        connection.send(version)
    connection.close()


@pytest.mark.parametrize("pairs", [1, 2], ids=["one-pair", "two-independent-pairs"])
def test_cuda_ipc_rank_pairs(pairs):
    if not torch.version.cuda or torch.cuda.device_count() < pairs:
        pytest.skip(f"CUDA IPC requires {pairs} visible NVIDIA GPU(s)")
    context = multiprocessing.get_context("spawn")
    senders_ready = context.Barrier(pairs)
    processes = []
    with ExitStack() as resources:
        for pair in range(pairs):
            uuid = str(torch.cuda.get_device_properties(pair).uuid)
            sender, receiver = context.Pipe()
            resources.callback(sender.close)
            resources.callback(receiver.close)
            for fn, args in (
                (_send, (sender, uuid, pair, senders_ready)),
                (_receive, (receiver, uuid, pair)),
            ):
                process = context.Process(target=fn, args=args)
                process.start()
                resources.callback(_stop_process, process)
                processes.append(process)
        deadline = time.monotonic() + 120
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
            assert process.exitcode == 0, (
                f"IPC child {process.pid}: {process.exitcode=}"
            )


def _stop_process(process):
    if process.is_alive():
        process.kill()
    process.join()
    process.close()


def test_nccl_init_failure_restores_trainer_device():
    if not torch.version.cuda or torch.cuda.device_count() < 2:
        pytest.skip("Device restoration requires two visible NVIDIA GPUs")
    original = torch.cuda.current_device()
    target = (original + 1) % torch.cuda.device_count()

    def fail_on_sender_device(uid):
        assert torch.cuda.current_device() == target
        raise RuntimeError("injected NCCL initialization failure")

    with patch("ctypes.CDLL") as library:
        library.return_value.ncclGetUniqueId.side_effect = fail_on_sender_device
        sender = NcclWteSender(device_index=target)
        with pytest.raises(RuntimeError, match="injected NCCL"):
            sender.init_group([object()])
    assert torch.cuda.current_device() == original

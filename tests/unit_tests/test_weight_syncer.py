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

import asyncio
import copy
import inspect
import logging
import unittest
from collections import OrderedDict
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.distributed.tensor.placement_types import Partial, Replicate, Shard

from rlinf.config import validate_weight_sync_overlap_cfg
from rlinf.data.schema.embodied_types import EnvOutput, EnvTransition
from rlinf.envs.layout import EnvAssignment
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.hybrid_engines.sglang.common.weight_target import (
    SGLangWeightTarget,
    receive_hf_weights,
)
from rlinf.hybrid_engines.weight_syncer import (
    BucketWeightSyncer,
    PatchWeightSyncer,
    WeightSyncer,
)
from rlinf.hybrid_engines.weight_syncer.bucket_syncer import (
    iter_named_tensor_buckets,
)
from rlinf.hybrid_engines.weight_syncer.patch_syncer import (
    CPUSnapshotPatchBuilder,
    EmptyWeightPatch,
    GPUSnapshotPatchBuilder,
    WeightPatch,
    _dtensor_requires_collective,
    _init_sync_requires_sender_lockstep,
    as_coo_2d_view,
    downscale_nonnegative_indices,
)
from rlinf.runners.async_embodied_runner import AsyncEmbodiedRunner
from rlinf.runners.async_ppo_embodied_runner import AsyncPPOEmbodiedRunner
from rlinf.runners.async_weight_sync_mixin import AsyncWeightSyncMixin
from rlinf.runners.offline_runner import OfflineRunner
from rlinf.scheduler import AcceleratorType, Worker
from rlinf.utils.env_helpers import SmoothInterveneController  # noqa: E402
from rlinf.utils.utils import collect_param_names_need_sync
from rlinf.workers.rollout.hf.async_huggingface_worker import (
    AsyncMultiStepRolloutWorker,
)


class _TinyWeightSyncModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)
        self.tensor3d = torch.nn.Parameter(
            torch.arange(24, dtype=torch.float32).view(2, 3, 4).clone()
        )
        self.register_buffer("scalar_buf", torch.tensor(1.5, dtype=torch.float32))
        self.register_buffer(
            "vector_buf", torch.tensor([2.0, 4.0, 8.0], dtype=torch.float32)
        )


class _MixedDtypeWeightSyncModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fp32_param = torch.nn.Parameter(
            torch.full((2, 3), 1.0, dtype=torch.float32)
        )
        self.bf16_param = torch.nn.Parameter(
            torch.arange(6, dtype=torch.bfloat16).view(2, 3).clone()
        )


class _BucketDtypeWeightSyncModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fp32_param = torch.nn.Parameter(
            torch.arange(6, dtype=torch.float32).view(2, 3).clone()
        )
        self.bf16_param = torch.nn.Parameter(
            torch.arange(6, dtype=torch.bfloat16).view(2, 3).clone()
        )
        self.register_buffer(
            "int64_buf",
            torch.tensor([2**40 + 123, -(2**39 + 17)], dtype=torch.int64),
        )
        self.register_buffer("bool_buf", torch.tensor([True, False, True]))


class _ValueHeadWeightSyncModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(4, 4)
        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(4, 3),
            torch.nn.ReLU(),
            torch.nn.Linear(3, 1),
        )


class _TiedParamWeightSyncModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        shared = torch.nn.Parameter(torch.arange(4, dtype=torch.float32))
        self.embed = shared
        self.lm_head = shared
        self.frozen = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
        self.frozen.requires_grad = False
        shared_buffer = torch.tensor([1.0], dtype=torch.float32)
        self.register_buffer("persistent_buf", shared_buffer)
        self.register_buffer("persistent_buf_alias", shared_buffer)
        self.register_buffer(
            "non_persistent_buf",
            torch.tensor([2.0], dtype=torch.float32),
            persistent=False,
        )


class _InMemoryTransport:
    def __init__(self):
        self._queue: list[object] = []

    async def send(self, data):
        self._queue.append(data)

    async def recv(self):
        assert self._queue, "Transport queue is empty"
        return self._queue.pop(0)


class _InMemoryDuplexTransport:
    def __init__(self):
        self._sender_to_receiver: asyncio.Queue[object] = asyncio.Queue()
        self._receiver_to_sender: asyncio.Queue[object] = asyncio.Queue()

    async def sender_send(self, data):
        await self._sender_to_receiver.put(data)

    async def sender_recv(self):
        return await self._receiver_to_sender.get()

    async def receiver_send(self, data):
        await self._receiver_to_sender.put(data)

    async def receiver_recv(self):
        return await self._sender_to_receiver.get()


def _clone_state_dict(model: torch.nn.Module) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (key, value.detach().clone()) for key, value in model.state_dict().items()
    )


def _make_model(device: torch.device | str = "cpu") -> _TinyWeightSyncModel:
    return _TinyWeightSyncModel().to(device)


def _make_mixed_dtype_model(
    device: torch.device | str = "cpu",
) -> _MixedDtypeWeightSyncModel:
    return _MixedDtypeWeightSyncModel().to(device)


def _make_bucket_dtype_model(
    device: torch.device | str = "cpu",
) -> _BucketDtypeWeightSyncModel:
    return _BucketDtypeWeightSyncModel().to(device)


def _make_value_head_model(
    device: torch.device | str = "cpu",
) -> _ValueHeadWeightSyncModel:
    return _ValueHeadWeightSyncModel().to(device)


def _get_cuda_device() -> torch.device:
    if (
        Worker.torch_platform is None
        or not hasattr(Worker.torch_platform, "is_available")
        or not Worker.torch_platform.is_available()
    ):
        pytest.skip("Accelerator tests require at least 1 accelerator.")
    return torch.device(f"{Worker.torch_device_type}:0")


def _assert_state_dict_equal(
    lhs: OrderedDict[str, torch.Tensor], rhs: OrderedDict[str, torch.Tensor]
) -> None:
    assert list(lhs.keys()) == list(rhs.keys())
    for key in lhs.keys():
        torch.testing.assert_close(lhs[key], rhs[key], msg=f"Mismatch at key={key}")


def _assert_state_dict_equal_on_cpu(
    lhs: OrderedDict[str, torch.Tensor], rhs: OrderedDict[str, torch.Tensor]
) -> None:
    assert list(lhs.keys()) == list(rhs.keys())
    for key in lhs.keys():
        torch.testing.assert_close(
            lhs[key].cpu(), rhs[key].cpu(), msg=f"Mismatch at key={key}"
        )


def _assert_patch_equal(
    lhs: EmptyWeightPatch | WeightPatch, rhs: EmptyWeightPatch | WeightPatch
) -> None:
    assert type(lhs) is type(rhs)
    for field_name, lhs_value in vars(lhs).items():
        rhs_value = getattr(rhs, field_name)
        torch.testing.assert_close(
            lhs_value.cpu(),
            rhs_value.cpu(),
            msg=f"Mismatch at patch field={field_name}",
        )


def _stress_cuda_allocator(device: torch.device, num_tensors: int = 128) -> None:
    streams = [Worker.torch_platform.Stream(device=device) for _ in range(2)]
    tensors: list[torch.Tensor] = []
    for stream in streams:
        with Worker.torch_platform.stream(stream):
            for _ in range(num_tensors):
                tensors.append(
                    torch.empty((256, 256), device=device, dtype=torch.float32)
                )
    for stream in streams:
        stream.synchronize()
    del tensors


def _get_param_names_need_sync(model: torch.nn.Module) -> list[str]:
    return collect_param_names_need_sync(model)


def test_collect_param_names_need_sync_keeps_tied_aliases_and_persistent_buffers():
    model = _TiedParamWeightSyncModel()

    param_names_need_sync = collect_param_names_need_sync(model)

    assert param_names_need_sync == [
        "embed",
        "lm_head",
        "persistent_buf",
        "persistent_buf_alias",
    ]


def test_collect_param_names_need_sync_removes_compile_and_checkpoint_wrappers():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    model = torch.nn.Module()
    layer = torch.nn.Linear(2, 1)
    layer.bias.requires_grad_(False)
    layer.register_buffer("scale", torch.ones(1))
    model.block = checkpoint_wrapper(torch.compile(layer, backend="eager"))
    assert collect_param_names_need_sync(model) == ["block.weight", "block.scale"]


async def _init_patch_syncers(
    sender_syncer: PatchWeightSyncer,
    receiver_syncer: PatchWeightSyncer,
    sender_model: torch.nn.Module,
    receiver_model: torch.nn.Module,
    transport: _InMemoryDuplexTransport,
) -> None:
    await asyncio.gather(
        sender_syncer.init_sender(
            sender_model.state_dict(),
            _get_param_names_need_sync(sender_model),
            transport.sender_send,
            transport.sender_recv,
        ),
        receiver_syncer.init_receiver(
            receiver_model.state_dict(),
            transport.receiver_recv,
            transport.receiver_send,
        ),
    )


async def _init_bucket_syncer(
    syncer: BucketWeightSyncer,
    sender_model: torch.nn.Module,
    *,
    param_names_need_sync: list[str] | None = None,
) -> None:
    async def _unused_send(_data):
        return None

    await syncer.init_sender(
        sender_model.state_dict(),
        (
            _get_param_names_need_sync(sender_model)
            if param_names_need_sync is None
            else param_names_need_sync
        ),
        _unused_send,
    )


def test_as_coo_2d_view_for_supported_ranks():
    scalar = torch.tensor(3.0)
    scalar_view, scalar_shape = as_coo_2d_view(scalar)
    assert scalar_view.shape == (1, 1)
    assert scalar_shape == torch.Size([])

    vector = torch.arange(5, dtype=torch.float32)
    vector_view, vector_shape = as_coo_2d_view(vector)
    assert vector_view.shape == (1, 5)
    assert vector_shape == torch.Size([5])

    matrix = torch.arange(6, dtype=torch.float32).view(2, 3)
    matrix_view, matrix_shape = as_coo_2d_view(matrix)
    assert matrix_view.shape == (2, 3)
    assert matrix_shape == torch.Size([2, 3])

    tensor3d = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
    tensor3d_view, tensor3d_shape = as_coo_2d_view(tensor3d)
    assert tensor3d_view.shape == (2, 12)
    assert tensor3d_shape == torch.Size([2, 3, 4])


def test_as_coo_2d_view_raises_for_nonviewable_high_rank_tensor():
    tensor = torch.arange(24, dtype=torch.float32).view(2, 3, 4).transpose(1, 2)
    with pytest.raises(ValueError, match="can be flattened as a view"):
        as_coo_2d_view(tensor)


def test_downscale_nonnegative_indices_selects_expected_dtype():
    empty = downscale_nonnegative_indices(torch.empty(0, dtype=torch.int64))
    assert empty.dtype == torch.uint8

    small = downscale_nonnegative_indices(torch.tensor([0, 7, 255], dtype=torch.int64))
    assert small.dtype == torch.uint8

    medium = downscale_nonnegative_indices(
        torch.tensor([0, 256, 1024], dtype=torch.int64)
    )
    assert medium.dtype == torch.int32

    large = downscale_nonnegative_indices(
        torch.tensor([0, torch.iinfo(torch.int32).max + 1], dtype=torch.int64)
    )
    assert large.dtype == torch.int64


def test_patch_weight_syncer_roundtrip_delta_enabled():
    device = _get_cuda_device()
    sender_model = _make_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )

        with torch.no_grad():
            sender_model.linear.weight[0, 0] += 3.0
            sender_model.linear.bias[2] -= 1.25
            sender_model.tensor3d[1, 2, 3] = -99.0
            sender_model.scalar_buf.add_(4.0)
            sender_model.vector_buf[1] = 123.0

        await sender_syncer.sync(
            sender_model.state_dict(),
            transport.sender_send,
            policy_step=11,
            version=11,
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 11
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_patch_weight_syncer_inactive_sender_returns_empty_patch():
    device = _get_cuda_device()
    sender_model = _make_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )

    async def _run() -> None:
        await asyncio.gather(
            sender_syncer.init_sender(
                sender_model.state_dict(),
                _get_param_names_need_sync(sender_model),
                transport.sender_send,
                transport.sender_recv,
                is_sender=False,
            ),
            receiver_syncer.init_receiver(
                receiver_model.state_dict(),
                transport.receiver_recv,
                transport.receiver_send,
            ),
        )

        assert sender_syncer.sender_initialized()
        assert sender_syncer.snapshot is None
        assert sender_syncer.patch_builder is not None
        assert sender_syncer.patch_builder.snapshot is None

        patch = sender_syncer.create_patch(
            sender_model.state_dict(), policy_step=11, version=11
        )
        assert isinstance(patch, EmptyWeightPatch)
        assert int(patch.version.item()) == 11

        async def _unused_send(_data):
            return None

        await sender_syncer.sync(
            sender_model.state_dict(), _unused_send, policy_step=12, version=12
        )

    asyncio.run(_run())


def test_patch_weight_syncer_roundtrip_delta_disabled():
    device = _get_cuda_device()
    sender_model = _make_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=False,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=False,
        compression_algorithm="none",
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )

        with torch.no_grad():
            sender_model.linear.weight[1, 3] = 77.0
            sender_model.tensor3d[0, 1, 2] += 5.0
            sender_model.vector_buf[0] = -5.0

        await sender_syncer.sync(
            sender_model.state_dict(), transport.sender_send, policy_step=3, version=3
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 3
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_patch_weight_syncer_roundtrip_cuda_delta_enabled():
    device = _get_cuda_device()
    sender_model = _make_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device=device,
        transport_device=device,
        delta_encoding=True,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device=device,
        transport_device=device,
        delta_encoding=True,
        compression_algorithm="none",
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )

        with torch.no_grad():
            sender_model.linear.weight[0, 0] += 1.0
            sender_model.linear.bias[1] = -7.0
            sender_model.tensor3d[1, 1, 2] += 9.0
            sender_model.scalar_buf.mul_(3.0)
            sender_model.vector_buf[2] = -11.0

        await sender_syncer.sync(
            sender_model.state_dict(),
            transport.sender_send,
            policy_step=23,
            version=23,
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 23
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_patch_weight_syncer_roundtrip_cuda_delta_disabled():
    device = _get_cuda_device()
    sender_model = _make_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device=device,
        transport_device=device,
        delta_encoding=False,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device=device,
        transport_device=device,
        delta_encoding=False,
        compression_algorithm="none",
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )

        with torch.no_grad():
            sender_model.linear.weight[2, 3] = 55.0
            sender_model.tensor3d[0, 0, 1] = -3.5
            sender_model.vector_buf[0] += 10.0

        await sender_syncer.sync(
            sender_model.state_dict(),
            transport.sender_send,
            policy_step=29,
            version=29,
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 29
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_patch_weight_syncer_cpu_snapshot_cuda_state_roundtrip():
    device = _get_cuda_device()
    sender_model = _make_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )

        with torch.no_grad():
            sender_model.linear.weight[0, 2] = 123.0
            sender_model.linear.bias[0] -= 6.0
            sender_model.tensor3d[1, 0, 3] += 13.0
            sender_model.scalar_buf.add_(2.5)
            sender_model.vector_buf[1] = -42.0

        await sender_syncer.sync(
            sender_model.state_dict(),
            transport.sender_send,
            policy_step=37,
            version=37,
        )
        first_applied_version = await receiver_syncer.apply(
            receiver_model, transport.receiver_recv
        )

        await sender_syncer.sync(
            sender_model.state_dict(),
            transport.sender_send,
            policy_step=38,
            version=38,
        )
        second_applied_version = await receiver_syncer.apply(
            receiver_model, transport.receiver_recv
        )
        return first_applied_version, second_applied_version

    first_applied_version, second_applied_version = asyncio.run(_run())

    assert first_applied_version == 37
    assert second_applied_version == 38
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_cpu_snapshot_patch_builder_matches_gpu_snapshot_under_allocator_pressure():
    device = _get_cuda_device()
    model = _make_model(device)
    state_dict = model.state_dict()
    ordered_keys = list(state_dict.keys())
    param_names_need_sync = _get_param_names_need_sync(model)
    original_shapes = {
        key: as_coo_2d_view(value)[1] for key, value in state_dict.items()
    }

    cpu_snapshot = {
        key: as_coo_2d_view(value.detach())[0].cpu().pin_memory()
        for key, value in state_dict.items()
        if key in param_names_need_sync
    }
    gpu_snapshot = {
        key: as_coo_2d_view(value.detach())[0].clone()
        for key, value in state_dict.items()
        if key in param_names_need_sync
    }
    cpu_builder = CPUSnapshotPatchBuilder(
        cpu_snapshot,
        ordered_keys,
        param_names_need_sync,
        original_shapes,
        torch.device("cpu"),
        delta_encoding=True,
    )
    gpu_builder = GPUSnapshotPatchBuilder(
        gpu_snapshot,
        ordered_keys,
        param_names_need_sync,
        original_shapes,
        torch.device("cpu"),
        delta_encoding=True,
    )

    for step in range(1, 25):
        with torch.no_grad():
            for key in param_names_need_sync:
                value_2dview, _ = as_coo_2d_view(state_dict[key])
                row = step % value_2dview.shape[0]
                col = (step * 7 + len(key)) % value_2dview.shape[1]
                value_2dview[row, col] += (step % 5 + 1) * 0.125
                if value_2dview.numel() > 1:
                    row2 = (row + 1) % value_2dview.shape[0]
                    col2 = (col + 3) % value_2dview.shape[1]
                    value_2dview[row2, col2] -= (step % 3 + 1) * 0.25

        cpu_patch = cpu_builder.create_patch(state_dict, policy_step=step, version=step)
        assert all(tensor.device.type == "cpu" for tensor in cpu_patch.tensors())
        _stress_cuda_allocator(device)
        gpu_patch = gpu_builder.create_patch(state_dict, policy_step=step, version=step)
        assert all(tensor.device.type == "cpu" for tensor in gpu_patch.tensors())

        _assert_patch_equal(cpu_patch, gpu_patch)
        for key in param_names_need_sync:
            torch.testing.assert_close(
                cpu_snapshot[key],
                gpu_snapshot[key].cpu(),
                msg=f"Mismatch at snapshot key={key}, step={step}",
            )


def test_patch_weight_syncer_uses_receiver_dtypes_for_snapshot():
    device = _get_cuda_device()
    sender_model = _make_mixed_dtype_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )
        assert sender_syncer.snapshot is not None
        assert sender_syncer.snapshot["fp32_param"].dtype == torch.float32
        assert sender_syncer.snapshot["bf16_param"].dtype == torch.bfloat16

        with torch.no_grad():
            sender_model.fp32_param[0, 0] += 1e-4
            sender_model.bf16_param[1, 2] += torch.tensor(
                2.0, dtype=torch.bfloat16, device=device
            )

        await sender_syncer.sync(
            sender_model.state_dict(),
            transport.sender_send,
            policy_step=41,
            version=41,
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 41
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_patch_weight_syncer_init_sync_bootstraps_selected_prefixes():
    device = _get_cuda_device()
    torch.manual_seed(0)
    sender_model = _make_value_head_model(device)
    torch.manual_seed(1)
    receiver_model = _make_value_head_model(device)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
        init_sync_enabled=True,
        init_sync_prefixes=["value_head"],
        init_sync_bucket_size=32,
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
        init_sync_enabled=True,
        init_sync_prefixes=["value_head"],
        init_sync_bucket_size=32,
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )
        await sender_syncer.sync(
            sender_model.state_dict(), transport.sender_send, policy_step=5, version=5
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 5
    torch.testing.assert_close(
        sender_model.value_head[0].weight, receiver_model.value_head[0].weight
    )
    torch.testing.assert_close(
        sender_model.value_head[2].weight, receiver_model.value_head[2].weight
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            sender_model.backbone.weight, receiver_model.backbone.weight
        )


class _FakeDTensor:
    """Stand-in for ``DTensor`` so placement checks stay CPU-only."""

    def __init__(self, placements):
        self.placements = placements


def test_dtensor_requires_collective_placements(monkeypatch):
    monkeypatch.setattr(
        "rlinf.hybrid_engines.weight_syncer.patch_syncer.DTensor",
        _FakeDTensor,
    )
    assert not _dtensor_requires_collective(torch.zeros(2))
    assert not _dtensor_requires_collective(_FakeDTensor((Replicate(),)))
    assert not _dtensor_requires_collective(_FakeDTensor((Replicate(), Replicate())))
    assert _dtensor_requires_collective(_FakeDTensor((Shard(0),)))
    assert _dtensor_requires_collective(_FakeDTensor((Partial(),)))
    assert _dtensor_requires_collective(_FakeDTensor((Shard(0), Replicate())))
    assert _dtensor_requires_collective(_FakeDTensor((Replicate(), Partial())))


def test_init_sync_requires_sender_lockstep_decision(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    assert not _init_sync_requires_sender_lockstep([torch.zeros(1)])
    assert not _dtensor_requires_collective(torch.zeros(2))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(
        "rlinf.hybrid_engines.weight_syncer.patch_syncer.DTensor",
        _FakeDTensor,
    )
    sharded = _FakeDTensor((Shard(0),))
    assert not _init_sync_requires_sender_lockstep([sharded])

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    assert _init_sync_requires_sender_lockstep([sharded])
    assert _init_sync_requires_sender_lockstep([torch.zeros(1), sharded])
    assert not _init_sync_requires_sender_lockstep(
        [torch.zeros(1), _FakeDTensor((Replicate(),))]
    )


def _run_init_sync_with_lockstep(
    monkeypatch,
    *,
    lockstep: bool,
    active_sender: bool,
    torch_device_type: str,
) -> tuple[list[str], list[object], object]:
    model = _make_value_head_model(torch.device("cpu"))
    syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
        init_sync_enabled=True,
        init_sync_prefixes=["value_head"],
        init_sync_bucket_size=32,
    )
    syncer._active_sender = active_sender
    cpu_group = object()
    events: list[str] = []
    barrier_groups: list[object] = []

    async def _send(_bucket):
        events.append("send")

    def _barrier(group=None):
        events.append("barrier")
        barrier_groups.append(group)

    monkeypatch.setattr(
        "rlinf.hybrid_engines.weight_syncer.patch_syncer._init_sync_requires_sender_lockstep",
        lambda _values: lockstep,
    )
    monkeypatch.setattr(
        PatchWeightSyncer, "_ensure_sender_cpu_group", lambda _self: cpu_group
    )
    monkeypatch.setattr(torch.distributed, "barrier", _barrier)
    monkeypatch.setattr(Worker, "torch_device_type", torch_device_type, raising=False)
    stream = MagicMock()
    stream.synchronize.side_effect = lambda: events.append("drain")
    platform = MagicMock()
    platform.current_stream.return_value = stream
    monkeypatch.setattr(Worker, "torch_platform", platform, raising=False)

    state_dict = model.state_dict()
    receiver_dtypes = {key: value.dtype for key, value in state_dict.items()}
    asyncio.run(syncer._sync_init_weights(state_dict, receiver_dtypes, _send))
    return events, barrier_groups, cpu_group


def test_patch_weight_syncer_init_sync_skips_lockstep_for_dense_tensors(monkeypatch):
    events, barrier_groups, _cpu_group = _run_init_sync_with_lockstep(
        monkeypatch,
        lockstep=False,
        active_sender=True,
        torch_device_type="cpu",
    )
    assert events.count("send") > 1
    assert "barrier" not in events
    assert "drain" not in events
    assert barrier_groups == []


def test_patch_weight_syncer_init_sync_skips_lockstep_when_state_dict_is_dense(
    monkeypatch,
):
    # no_shard / dense tensors must not create a Gloo group or hit a GPU barrier.
    # This is the MUSA 2-rank collocated CI path.
    model = _make_value_head_model(torch.device("cpu"))
    syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
        init_sync_enabled=True,
        init_sync_prefixes=["value_head"],
        init_sync_bucket_size=32,
    )
    events: list[str] = []

    async def _send(_bucket):
        events.append("send")

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda **_kwargs: events.append("barrier")
    )
    monkeypatch.setattr(
        torch.distributed,
        "new_group",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("new_group")),
    )

    state_dict = model.state_dict()
    receiver_dtypes = {key: value.dtype for key, value in state_dict.items()}
    asyncio.run(syncer._sync_init_weights(state_dict, receiver_dtypes, _send))

    assert events.count("send") > 1
    assert "barrier" not in events


def test_patch_weight_syncer_init_sync_lockstep_uses_full_state_dict(monkeypatch):
    # Prefix init-sync may select only dense tensors. Snapshot build after the
    # loop still materializes the unselected sharded parameters, so lockstep
    # must look at the whole state_dict.
    model = _make_value_head_model(torch.device("cpu"))
    syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
        init_sync_enabled=True,
        init_sync_prefixes=["value_head"],
        init_sync_bucket_size=32,
    )
    cpu_group = object()
    events: list[str] = []
    barrier_groups: list[object] = []

    async def _send(_bucket):
        events.append("send")

    def _barrier(group=None):
        events.append("barrier")
        barrier_groups.append(group)

    monkeypatch.setattr(
        "rlinf.hybrid_engines.weight_syncer.patch_syncer.DTensor",
        _FakeDTensor,
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(
        PatchWeightSyncer, "_ensure_sender_cpu_group", lambda _self: cpu_group
    )
    monkeypatch.setattr(torch.distributed, "barrier", _barrier)
    monkeypatch.setattr(Worker, "torch_device_type", "musa", raising=False)

    state_dict = model.state_dict()
    state_dict["backbone.weight"] = _FakeDTensor((Shard(0),))
    receiver_dtypes = {
        key: value.dtype
        for key, value in state_dict.items()
        if not isinstance(value, _FakeDTensor)
    }
    asyncio.run(syncer._sync_init_weights(state_dict, receiver_dtypes, _send))

    assert events.count("send") > 1
    assert events == ["barrier", "send", "barrier"] * events.count("send")
    assert barrier_groups == [cpu_group] * (2 * events.count("send"))


def test_patch_weight_syncer_ensure_sender_cpu_group_uses_gloo(monkeypatch):
    created = {}

    def _new_group(**kwargs):
        created.update(kwargs)
        return object()

    monkeypatch.setattr(torch.distributed, "new_group", _new_group)
    monkeypatch.setattr(
        "rlinf.hybrid_engines.weight_syncer.patch_syncer.Cluster.get_collective_timeout",
        lambda: "timeout",
    )
    syncer = PatchWeightSyncer(snapshot_device="cpu", transport_device="cpu")
    group = syncer._ensure_sender_cpu_group()
    assert created["backend"] == "gloo"
    assert created["timeout"] == "timeout"
    assert syncer._ensure_sender_cpu_group() is group


def test_patch_weight_syncer_init_sync_cpu_lockstep_after_every_bucket(monkeypatch):
    events, barrier_groups, cpu_group = _run_init_sync_with_lockstep(
        monkeypatch,
        lockstep=True,
        active_sender=True,
        # Transport stays CPU, so sender ranks must not drain an accelerator stream.
        torch_device_type="musa",
    )
    # The wait itself must still be a Gloo group, not the default NCCL/MCCL/HCCL group.
    assert events.count("send") > 1
    assert events == ["barrier", "send", "barrier"] * events.count("send")
    assert barrier_groups == [cpu_group] * (2 * events.count("send"))


def test_patch_weight_syncer_init_sync_drains_when_transport_matches_device(
    monkeypatch,
):
    events, barrier_groups, cpu_group = _run_init_sync_with_lockstep(
        monkeypatch,
        lockstep=True,
        active_sender=True,
        torch_device_type="cpu",
    )
    assert events.count("send") > 1
    assert events == ["drain", "barrier", "send", "drain", "barrier"] * events.count(
        "send"
    )
    assert barrier_groups == [cpu_group] * (2 * events.count("send"))


def test_patch_weight_syncer_init_sync_drains_pre_send_only_on_inactive_sender(
    monkeypatch,
):
    events, barrier_groups, cpu_group = _run_init_sync_with_lockstep(
        monkeypatch,
        lockstep=True,
        active_sender=False,
        torch_device_type="cpu",
    )
    assert events.count("send") > 1
    assert events == ["drain", "barrier", "send", "barrier"] * events.count("send")
    assert barrier_groups == [cpu_group] * (2 * events.count("send"))


def test_patch_weight_syncer_sync_uses_symmetric_sender_lockstep(monkeypatch):
    """PatchWeightSyncer.sync drains and barriers on cpu_group before and after send."""
    model = _make_value_head_model(torch.device("cpu"))
    dense_state = model.state_dict()
    state_dict = {**dense_state, "sharded_untracked.weight": _FakeDTensor((Shard(0),))}
    cpu_group = object()

    for active_sender, expected_events in (
        (True, ["create_patch", "drain", "barrier", "send", "drain", "barrier"]),
        (False, ["create_patch", "drain", "barrier", "send", "barrier"]),
    ):
        syncer = PatchWeightSyncer(
            snapshot_device="cpu",
            transport_device="cpu",
            delta_encoding=True,
            compression_algorithm="none",
            init_sync_enabled=False,
        )
        syncer._active_sender = active_sender
        events: list[str] = []
        barrier_groups: list[object] = []

        def _create_patch(_self, _state_dict, policy_step, version):
            events.append("create_patch")
            return EmptyWeightPatch(
                policy_step=torch.as_tensor(policy_step, dtype=torch.int64),
                version=torch.as_tensor(version, dtype=torch.int64),
            )

        async def _send(_payload):
            events.append("send")

        def _barrier(group=None):
            events.append("barrier")
            barrier_groups.append(group)

        monkeypatch.setattr(
            "rlinf.hybrid_engines.weight_syncer.patch_syncer.DTensor",
            _FakeDTensor,
        )
        monkeypatch.setattr(PatchWeightSyncer, "create_patch", _create_patch)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
        monkeypatch.setattr(torch.distributed, "new_group", lambda **_kwargs: cpu_group)
        monkeypatch.setattr(torch.distributed, "barrier", _barrier)
        monkeypatch.setattr(Worker, "torch_device_type", "cpu", raising=False)
        stream = MagicMock()
        stream.synchronize.side_effect = lambda: events.append("drain")
        platform = MagicMock()
        platform.current_stream.return_value = stream
        monkeypatch.setattr(Worker, "torch_platform", platform, raising=False)

        asyncio.run(syncer.sync(state_dict, _send, policy_step=1, version=1))
        assert events == expected_events
        assert barrier_groups == [cpu_group, cpu_group]


def test_patch_weight_syncer_init_sync_bootstraps_full_state_dict():
    device = _get_cuda_device()
    sender_model = _make_bucket_dtype_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    with torch.no_grad():
        receiver_model.fp32_param[0, 0] = -17.5
        receiver_model.bf16_param[1, 1] += torch.tensor(
            9.0, dtype=torch.bfloat16, device=device
        )
        receiver_model.int64_buf[0] = -(2**41 + 3)
        receiver_model.bool_buf.logical_not_()

    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
        init_sync_enabled=True,
        init_sync_prefixes=None,
        init_sync_bucket_size=32,
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
        init_sync_enabled=True,
        init_sync_prefixes=None,
        init_sync_bucket_size=32,
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )
        await sender_syncer.sync(
            sender_model.state_dict(), transport.sender_send, policy_step=7, version=7
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 7
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_patch_weight_syncer_preserves_nonfloating_buffers():
    device = _get_cuda_device()
    sender_model = _make_bucket_dtype_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )

        with torch.no_grad():
            sender_model.fp32_param[0, 0] = 123.25
            sender_model.bf16_param[1, 2] += torch.tensor(
                3.0, dtype=torch.bfloat16, device=device
            )
            sender_model.int64_buf[0] = 2**42 + 999
            sender_model.bool_buf.logical_not_()

        await sender_syncer.sync(
            sender_model.state_dict(),
            transport.sender_send,
            policy_step=43,
            version=43,
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 43
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_patch_weight_syncer_roundtrip_cuda_nvcomp():
    if Worker.accelerator_type != AcceleratorType.NV_GPU:
        pytest.skip("CUDA nvcomp tests require NV_GPU.")
    device = _get_cuda_device()
    pytest.importorskip("nvidia.nvcomp")

    sender_model = _make_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device=device,
        transport_device=device,
        delta_encoding=True,
        compression_algorithm="nvcomp_lz4",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device=device,
        transport_device=device,
        delta_encoding=True,
        compression_algorithm="nvcomp_lz4",
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )

        with torch.no_grad():
            sender_model.linear.weight[1, 2] -= 4.0
            sender_model.linear.bias[0] += 2.25
            sender_model.tensor3d[1, 2, 0] = 101.0
            sender_model.scalar_buf -= 0.75
            sender_model.vector_buf[1] = 88.0

        await sender_syncer.sync(
            sender_model.state_dict(),
            transport.sender_send,
            policy_step=31,
            version=31,
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 31
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_patch_weight_syncer_empty_patch_still_applies_version():
    device = _get_cuda_device()
    sender_model = _make_model(device)
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryDuplexTransport()

    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )

    async def _run() -> int:
        await _init_patch_syncers(
            sender_syncer,
            receiver_syncer,
            sender_model,
            receiver_model,
            transport,
        )
        await sender_syncer.sync(
            sender_model.state_dict(),
            transport.sender_send,
            policy_step=19,
            version=19,
        )
        return await receiver_syncer.apply(receiver_model, transport.receiver_recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 19
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_patch_weight_syncer_uses_receiver_key_order():
    device = _get_cuda_device()
    model = _make_model(device)
    syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
    )
    receiver_model = copy.deepcopy(model)
    transport = _InMemoryDuplexTransport()

    async def _init() -> None:
        await _init_patch_syncers(
            syncer,
            receiver_syncer,
            model,
            receiver_model,
            transport,
        )

    asyncio.run(_init())

    reversed_state_dict = OrderedDict(reversed(list(_clone_state_dict(model).items())))
    syncer.create_patch(reversed_state_dict, policy_step=1, version=1)

    mismatched_state_dict = _clone_state_dict(model)
    mismatched_state_dict.pop(next(iter(mismatched_state_dict)))
    with pytest.raises(ValueError, match="State dict keys do not match snapshot keys"):
        syncer.create_patch(mismatched_state_dict, policy_step=1, version=1)


def test_bucket_weight_syncer_roundtrip_load_instant_true():
    sender_model = _TinyWeightSyncModel()
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryTransport()
    syncer = BucketWeightSyncer(
        bucket_size=32,
        bucket_dtype=torch.float32,
        bucket_device="cpu",
        load_instant=True,
    )

    with torch.no_grad():
        sender_model.linear.weight[0, 1] = 42.0
        sender_model.tensor3d[1, 0, 0] = -17.0
        sender_model.scalar_buf.mul_(2.0)

    async def _run() -> int:
        await _init_bucket_syncer(syncer, sender_model)
        await syncer.sync(
            sender_model.state_dict(), transport.send, policy_step=5, version=5
        )
        return await syncer.apply(receiver_model, transport.recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 5
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_bucket_weight_syncer_roundtrip_load_instant_false():
    sender_model = _TinyWeightSyncModel()
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryTransport()
    syncer = BucketWeightSyncer(
        bucket_size=32,
        bucket_dtype=torch.float32,
        bucket_device="cpu",
        load_instant=False,
    )

    with torch.no_grad():
        sender_model.linear.bias[1] = 8.5
        sender_model.tensor3d[0, 2, 1] -= 3.0
        sender_model.vector_buf[2] = 256.0

    async def _run() -> int:
        await _init_bucket_syncer(syncer, sender_model)
        await syncer.sync(
            sender_model.state_dict(), transport.send, policy_step=9, version=9
        )
        return await syncer.apply(receiver_model, transport.recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 9
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_bucket_weight_syncer_preserves_original_dtypes_when_bucket_dtype_none():
    sender_model = _make_bucket_dtype_model()
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryTransport()
    syncer = BucketWeightSyncer(
        bucket_size=32,
        bucket_dtype=None,
        bucket_device="cpu",
        load_instant=False,
    )

    with torch.no_grad():
        sender_model.fp32_param[0, 0] = 123.25
        sender_model.bf16_param[1, 2] += torch.tensor(3.0, dtype=torch.bfloat16)
        sender_model.int64_buf[0] = 2**42 + 999
        sender_model.bool_buf.logical_not_()

    asyncio.run(_init_bucket_syncer(syncer, sender_model))
    buckets = list(
        syncer.iter_buckets(sender_model.state_dict(), policy_step=11, version=11)
    )
    payload = {
        key: value
        for bucket in buckets
        for key, value in bucket.items()
        if key not in {"total_buckets", "syncer_policy_step", "syncer_version"}
    }
    assert payload["fp32_param"].dtype == torch.float32
    assert payload["bf16_param"].dtype == torch.bfloat16
    assert payload["int64_buf"].dtype == torch.int64
    assert payload["bool_buf"].dtype == torch.bool

    async def _run() -> int:
        await _init_bucket_syncer(syncer, sender_model)
        await syncer.sync(
            sender_model.state_dict(), transport.send, policy_step=11, version=11
        )
        return await syncer.apply(receiver_model, transport.recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 11
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(receiver_model)
    )


def test_iter_named_tensor_buckets_supports_custom_dtype_resolver():
    model = _make_bucket_dtype_model()
    buckets = list(
        iter_named_tensor_buckets(
            model.state_dict().items(),
            policy_step=17,
            version=17,
            bucket_size=32,
            bucket_device="cpu",
            dtype_resolver=lambda key, dtype: (
                torch.float16 if key == "fp32_param" else dtype
            ),
        )
    )
    payload = {
        key: value
        for bucket in buckets
        for key, value in bucket.items()
        if key not in {"total_buckets", "syncer_policy_step", "syncer_version"}
    }

    assert payload["fp32_param"].dtype == torch.float16
    assert payload["bf16_param"].dtype == torch.bfloat16
    assert payload["int64_buf"].dtype == torch.int64
    assert payload["bool_buf"].dtype == torch.bool
    assert buckets[0]["total_buckets"].dtype == torch.int32
    assert buckets[0]["syncer_policy_step"].dtype == torch.int32
    assert buckets[0]["syncer_version"].dtype == torch.int32


def test_bucket_weight_syncer_preserves_nonfloating_dtypes_when_bucket_dtype_set():
    model = _make_bucket_dtype_model()
    syncer = BucketWeightSyncer(
        bucket_size=32,
        bucket_dtype=torch.bfloat16,
        bucket_device="cpu",
        load_instant=True,
    )

    asyncio.run(_init_bucket_syncer(syncer, model))
    buckets = list(syncer.iter_buckets(model.state_dict(), policy_step=12, version=12))
    payload = {
        key: value
        for bucket in buckets
        for key, value in bucket.items()
        if key not in {"total_buckets", "syncer_policy_step", "syncer_version"}
    }

    assert payload["fp32_param"].dtype == torch.bfloat16
    assert payload["bf16_param"].dtype == torch.bfloat16
    assert payload["int64_buf"].dtype == torch.int64
    assert payload["bool_buf"].dtype == torch.bool


def test_bucket_weight_syncer_loads_across_model_and_bucket_devices():
    device = _get_cuda_device()

    async def _run_case(
        model_device: torch.device | str,
        bucket_device: torch.device | str,
        version: int,
    ) -> tuple[int, torch.nn.Module, torch.nn.Module]:
        sender_model = _make_bucket_dtype_model(model_device)
        receiver_model = copy.deepcopy(sender_model)
        transport = _InMemoryTransport()
        syncer = BucketWeightSyncer(
            bucket_size=32,
            bucket_dtype=None,
            bucket_device=bucket_device,
            load_instant=True,
        )

        with torch.no_grad():
            sender_model.fp32_param[0, 1] = 99.0
            sender_model.bf16_param[0, 2] += torch.tensor(
                2.0, dtype=torch.bfloat16, device=model_device
            )
            sender_model.int64_buf[1] = -(2**41 + 7)
            sender_model.bool_buf[1] = True

        await _init_bucket_syncer(syncer, sender_model)
        await syncer.sync(
            sender_model.state_dict(),
            transport.send,
            policy_step=version,
            version=version,
        )
        applied_version = await syncer.apply(receiver_model, transport.recv)
        return applied_version, sender_model, receiver_model

    cpu_bucket_version, cuda_sender, cuda_receiver = asyncio.run(
        _run_case(device, "cpu", version=21)
    )
    assert cpu_bucket_version == 21
    _assert_state_dict_equal_on_cpu(
        _clone_state_dict(cuda_sender), _clone_state_dict(cuda_receiver)
    )

    cuda_bucket_version, cpu_sender, cpu_receiver = asyncio.run(
        _run_case("cpu", device, version=22)
    )
    assert cuda_bucket_version == 22
    _assert_state_dict_equal_on_cpu(
        _clone_state_dict(cpu_sender), _clone_state_dict(cpu_receiver)
    )


def test_bucket_weight_syncer_rejects_metadata_key_collision():
    model = _TinyWeightSyncModel()
    syncer = BucketWeightSyncer(
        bucket_size=32,
        bucket_dtype=None,
        bucket_device="cpu",
        load_instant=True,
    )
    state_dict = _clone_state_dict(model)
    state_dict["total_buckets"] = torch.tensor(1)
    asyncio.run(
        _init_bucket_syncer(
            syncer,
            model,
            param_names_need_sync=list(state_dict.keys()),
        )
    )

    with pytest.raises(ValueError, match="conflicts with metadata key"):
        list(syncer.iter_buckets(state_dict, policy_step=1, version=1))


def test_bucket_weight_syncer_metadata_dtypes_are_nccl_safe():
    model = _TinyWeightSyncModel()
    syncer = BucketWeightSyncer(
        bucket_size=32,
        bucket_dtype=torch.bfloat16,
        bucket_device="cpu",
        load_instant=True,
    )

    asyncio.run(_init_bucket_syncer(syncer, model))
    buckets = list(syncer.iter_buckets(model.state_dict(), policy_step=13, version=13))

    assert buckets
    assert buckets[0]["total_buckets"].dtype == torch.int32
    assert buckets[0]["syncer_policy_step"].dtype == torch.int32
    assert buckets[0]["syncer_version"].dtype == torch.int32


def test_bucket_weight_syncer_skips_frozen_params_but_syncs_persistent_buffers():
    sender_model = _make_model()
    receiver_model = copy.deepcopy(sender_model)
    transport = _InMemoryTransport()
    syncer = BucketWeightSyncer(
        bucket_size=32,
        bucket_dtype=torch.float32,
        bucket_device="cpu",
        load_instant=True,
    )

    sender_model.linear.weight.requires_grad_(False)

    async def _run() -> int:
        await _init_bucket_syncer(syncer, sender_model)

        with torch.no_grad():
            sender_model.linear.weight.fill_(77.0)
            sender_model.linear.bias.add_(5.0)
            sender_model.scalar_buf.mul_(3.0)

        await syncer.sync(
            sender_model.state_dict(), transport.send, policy_step=15, version=15
        )
        return await syncer.apply(receiver_model, transport.recv)

    applied_version = asyncio.run(_run())

    assert applied_version == 15
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            sender_model.linear.weight, receiver_model.linear.weight
        )
    torch.testing.assert_close(sender_model.linear.bias, receiver_model.linear.bias)
    torch.testing.assert_close(sender_model.scalar_buf, receiver_model.scalar_buf)


def test_bucket_weight_syncer_fast_copy_and_custom_load_state_dict_fallback():
    # 1. Standard models (including tied aliases and persistent buffers) qualify for fast copy.
    tied_model = _TiedParamWeightSyncModel()
    fast_targets = BucketWeightSyncer._build_fast_copy_targets(tied_model)
    assert fast_targets is not None
    assert set(fast_targets.keys()) == {
        "embed",
        "lm_head",
        "frozen",
        "persistent_buf",
        "persistent_buf_alias",
    }
    assert "non_persistent_buf" not in fast_targets

    # 2. Custom load_state_dict, submodule _load_from_state_dict (BatchNorm), and hooks fall back.
    class _CustomLoadModel(_TinyWeightSyncModel):
        def __init__(self):
            super().__init__()
            self.custom_load_calls = 0

        def load_state_dict(self, state_dict, strict=True, assign=False):
            self.custom_load_calls += 1
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

    custom_model = _CustomLoadModel()
    assert BucketWeightSyncer._build_fast_copy_targets(custom_model) is None

    bn_model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
    assert BucketWeightSyncer._build_fast_copy_targets(bn_model) is None

    pre_hook_model = _TinyWeightSyncModel()
    pre_hook_model.register_load_state_dict_pre_hook(lambda *args: None)
    assert BucketWeightSyncer._build_fast_copy_targets(pre_hook_model) is None

    post_hook_model = _TinyWeightSyncModel()
    post_hook_model.register_load_state_dict_post_hook(lambda *args: None)
    assert BucketWeightSyncer._build_fast_copy_targets(post_hook_model) is None

    # 3. Standard model apply() copies without invoking model.load_state_dict;
    #    custom model apply() still invokes its custom load_state_dict override.
    sender_model = _TinyWeightSyncModel()
    fast_receiver = copy.deepcopy(sender_model)
    custom_receiver = _CustomLoadModel()
    with torch.no_grad():
        sender_model.linear.weight.fill_(11.25)
        sender_model.linear.bias.fill_(-3.5)
        sender_model.tensor3d.fill_(9.0)
        sender_model.scalar_buf.fill_(7.5)
        sender_model.vector_buf.fill_(19.0)

    def _forbid_load_state_dict(*_args, **_kwargs):
        raise AssertionError("fast-copy apply() should bypass model.load_state_dict")

    fast_receiver.load_state_dict = _forbid_load_state_dict  # type: ignore[method-assign]

    syncer = BucketWeightSyncer(
        bucket_size=32,
        bucket_dtype=torch.float32,
        bucket_device="cpu",
        load_instant=True,
    )

    async def _run_both() -> tuple[int, int]:
        await _init_bucket_syncer(syncer, sender_model)
        t_fast = _InMemoryTransport()
        t_custom = _InMemoryTransport()
        await syncer.sync(
            sender_model.state_dict(), t_fast.send, policy_step=31, version=31
        )
        await syncer.sync(
            sender_model.state_dict(), t_custom.send, policy_step=32, version=32
        )
        v1 = await syncer.apply(fast_receiver, t_fast.recv)
        v2 = await syncer.apply(custom_receiver, t_custom.recv)
        return v1, v2

    v1, v2 = asyncio.run(_run_both())
    assert v1 == 31 and v2 == 32
    assert custom_receiver.custom_load_calls > 0
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(fast_receiver)
    )
    _assert_state_dict_equal(
        _clone_state_dict(sender_model), _clone_state_dict(custom_receiver)
    )

    # 4. Tied-weight deduplication preserves load_state_dict last-write-wins semantics.
    tied_dst = _TiedParamWeightSyncModel()
    tied_dst.load_state_dict = _forbid_load_state_dict  # type: ignore[method-assign]
    tied_bucket = {
        BucketWeightSyncer._TOTAL_BUCKETS_KEY: torch.tensor(1, dtype=torch.int32),
        BucketWeightSyncer._SYNCER_POLICY_STEP_KEY: torch.tensor(34, dtype=torch.int32),
        BucketWeightSyncer._SYNCER_VERSION_KEY: torch.tensor(34, dtype=torch.int32),
        "embed": torch.full_like(tied_dst.embed, 2.0),
        "lm_head": torch.full_like(tied_dst.lm_head, 5.5),
    }

    async def _run_tied() -> int:
        t_tied = _InMemoryTransport()
        await t_tied.send(tied_bucket)
        return await syncer.apply(tied_dst, t_tied.recv)

    assert asyncio.run(_run_tied()) == 34
    assert torch.all(tied_dst.embed == 5.5)

    # 5. Pinned CPU bucket -> accelerator target uses non_blocking H2D, deduplicates
    #    tied GPU params in _foreach_copy_, and drains streams even when recv() fails mid-sync.
    if (
        Worker.torch_platform is not None
        and hasattr(Worker.torch_platform, "is_available")
        and Worker.torch_platform.is_available()
    ):
        dev = torch.device(f"{Worker.torch_device_type}:0")
        gpu_receiver = _TinyWeightSyncModel().to(dev)
        gpu_receiver.load_state_dict = _forbid_load_state_dict  # type: ignore[method-assign]

        async def _run_pinned_h2d() -> int:
            t_pin = _InMemoryTransport()
            for b in syncer.iter_buckets(
                sender_model.state_dict(), policy_step=33, version=33
            ):
                pinned_b = {
                    k: (v.pin_memory() if v.device.type == "cpu" else v)
                    for k, v in b.items()
                }
                await t_pin.send(pinned_b)
            return await syncer.apply(gpu_receiver, t_pin.recv)

        assert asyncio.run(_run_pinned_h2d()) == 33
        _assert_state_dict_equal_on_cpu(
            _clone_state_dict(sender_model), _clone_state_dict(gpu_receiver)
        )

        # Tied GPU weights in one bucket: last key wins without aliased _foreach_copy_.
        tied_gpu = _TiedParamWeightSyncModel().to(dev)
        tied_gpu.load_state_dict = _forbid_load_state_dict  # type: ignore[method-assign]
        tied_gpu_bucket = {
            BucketWeightSyncer._TOTAL_BUCKETS_KEY: torch.tensor(
                1, dtype=torch.int32, device=dev
            ),
            BucketWeightSyncer._SYNCER_POLICY_STEP_KEY: torch.tensor(
                35, dtype=torch.int32, device=dev
            ),
            BucketWeightSyncer._SYNCER_VERSION_KEY: torch.tensor(
                35, dtype=torch.int32, device=dev
            ),
            "embed": torch.full_like(tied_gpu.embed, 1.25),
            "lm_head": torch.full_like(tied_gpu.lm_head, 6.75),
        }

        async def _run_tied_gpu() -> int:
            t_tg = _InMemoryTransport()
            await t_tg.send(tied_gpu_bucket)
            return await syncer.apply(tied_gpu, t_tg.recv)

        assert asyncio.run(_run_tied_gpu()) == 35
        assert torch.all(tied_gpu.embed.cpu() == 6.75)

        # Mid-apply recv failure must still synchronize in-flight H2D before unwinding.
        failing_receiver = _TinyWeightSyncModel().to(dev)
        failing_receiver.load_state_dict = _forbid_load_state_dict  # type: ignore[method-assign]
        buckets = [
            {k: (v.pin_memory() if v.device.type == "cpu" else v) for k, v in b.items()}
            for b in syncer.iter_buckets(
                sender_model.state_dict(), policy_step=36, version=36
            )
        ]
        assert len(buckets) >= 2
        call_idx = 0

        async def _failing_recv():
            nonlocal call_idx
            idx = call_idx
            call_idx += 1
            if idx == 0:
                return buckets[0]
            raise RuntimeError("simulated peer drop mid-sync")

        with pytest.raises(RuntimeError, match="simulated peer drop mid-sync"):
            asyncio.run(syncer.apply(failing_receiver, _failing_recv))


def test_weight_syncer_factory_builds_patch_and_bucket():
    patch_cfg = OmegaConf.create(
        {
            "type": "patch",
            "patch": {
                "snapshot_device": "cpu",
                "transport_device": "cpu",
                "delta_encoding": True,
                "compression": "none",
                "init_sync": {
                    "enabled": True,
                    "prefixes": ["value_head"],
                    "bucket_size": 4096,
                },
            },
        }
    )
    patch_syncer = WeightSyncer.create(patch_cfg)
    assert isinstance(patch_syncer, PatchWeightSyncer)
    assert patch_syncer.comm_options is None
    assert patch_syncer.init_sync_enabled is True
    assert patch_syncer.init_sync_prefixes == ["value_head"]
    assert patch_syncer.init_sync_bucket_size == 4096

    bucket_cfg = OmegaConf.create(
        {
            "type": "bucket",
            "bucket": {
                "bucket_size": 128,
                "bucket_dtype": "fp32",
                "bucket_device": "cpu",
                "is_agent": False,
                "load_instant": True,
            },
        }
    )
    bucket_syncer = WeightSyncer.create(bucket_cfg)
    assert isinstance(bucket_syncer, BucketWeightSyncer)
    assert bucket_syncer.comm_options is None


def test_weight_syncer_factory_builds_shared_comm_options():
    base_patch_cfg = {
        "type": "patch",
        "patch": {
            "snapshot_device": "cpu",
            "transport_device": "cpu",
            "delta_encoding": True,
            "compression": "none",
        },
    }
    base_bucket_cfg = {
        "type": "bucket",
        "bucket": {
            "bucket_size": 128,
            "bucket_dtype": None,
            "bucket_device": "cpu",
        },
    }
    shared_options = {
        "use_ring_sync": True,
        "nccl_max_ctas": 8,
        "nccl_min_ctas": 2,
    }

    for base_cfg in (base_patch_cfg, base_bucket_cfg):
        cfg = OmegaConf.create({**base_cfg, **shared_options})

        syncer = WeightSyncer.create(cfg)

        comm_options = syncer.comm_options
        assert comm_options is not None
        assert comm_options.use_ring_broadcast is True
        assert comm_options.accel_max_ctas == 8
        assert comm_options.accel_min_ctas == 2


def test_weight_syncer_factory_rejects_unknown_type():
    cfg = OmegaConf.create({"type": "unknown"})
    with pytest.raises(ValueError, match="Unsupported weight syncer type"):
        WeightSyncer.create(cfg)


# Both async runners must pick the overlap up from the mixin, not from their own
# copy of it.
RUNNER_CLASSES = (AsyncEmbodiedRunner, AsyncPPOEmbodiedRunner)


class _Handle:
    def __init__(self, done: bool = False, result: object = None) -> None:
        self.is_done = done
        self.wait_calls = 0
        self.result = result

    def done(self) -> bool:
        return self.is_done

    def wait(self) -> object:
        self.wait_calls += 1
        self.is_done = True
        return self.result


class _Actor:
    def __init__(self, handles: list[_Handle]) -> None:
        self.handles = handles
        self.sync_calls = 0
        self.published_versions: list[int] = []

    def sync_model_to_rollout(self, publication_version: int) -> _Handle:
        handle = self.handles[self.sync_calls]
        self.sync_calls += 1
        self.published_versions.append(publication_version)
        return handle


class _Rollout:
    def __init__(
        self,
        blocking_handles: list[_Handle],
        background_handles: list[_Handle],
    ) -> None:
        self.blocking_handles = blocking_handles
        self.background_handles = background_handles
        self.blocking_calls = 0
        self.background_calls = 0
        self.worker_info_list = [0]
        self._runner = None

    def sync_model_from_actor(self) -> _Handle:
        handle = self.blocking_handles[self.blocking_calls]
        self.blocking_calls += 1
        if handle.result is None and self._runner is not None:
            handle.result = [self._runner.publication_version]
        return handle

    def request_actor_sync_model(self) -> _Handle:
        handle = self.background_handles[self.background_calls]
        self.background_calls += 1
        return handle


def _make_runner(runner_cls, actor: _Actor, rollout: _Rollout, no_wait: bool = False):
    """Build a runner with only the attributes the weight-sync path touches."""
    runner = object.__new__(runner_cls)
    runner.actor = actor
    runner.rollout = rollout
    rollout._runner = runner
    runner.logger = logging.getLogger("test_async_weight_sync")
    runner.sync_weight_no_wait = no_wait
    runner.session_server = None
    runner.publication_version = 0
    runner._session_rollout_offload = False
    runner._pending_rollout_weight_sync = None
    runner._weight_sync_request_total = 0
    runner._weight_sync_coalesced_total = 0
    return runner


class _LifecycleWorker:
    """Worker-group stub for a zero-step runner lifecycle."""

    def set_global_step(self, global_step: int) -> _Handle:
        return _Handle()

    def interact(self, **kwargs) -> _Handle:
        return _Handle()

    def generate(self, **kwargs) -> _Handle:
        return _Handle()

    def recv_rollout_trajectories(self, **kwargs) -> _Handle:
        return _Handle()

    def stop(self) -> _Handle:
        return _Handle()


def _make_async_rollout_worker(
    apply_gates: list[asyncio.Event],
) -> tuple[AsyncMultiStepRolloutWorker, list[asyncio.Event]]:
    """Build only the rollout-side background-sync state machine."""
    worker = object.__new__(AsyncMultiStepRolloutWorker)
    worker._background_weight_sync_active = True
    worker._weight_sync_requested = False
    worker._weight_sync_work = None
    worker._weight_sync_apply_total = 0
    worker._weight_sync_coalesced_total = 0
    worker._weight_sync_request_total = 0
    worker.version = 0
    apply_started = [asyncio.Event() for _ in apply_gates]

    async def recv_and_apply(worker_self) -> int:
        apply_index = worker_self.version
        apply_started[apply_index].set()
        await apply_gates[apply_index].wait()
        worker_self.version += 1
        return worker_self.version

    worker._recv_and_apply_actor_sync = MethodType(recv_and_apply, worker)
    return worker, apply_started


async def _request_actor_sync_model(worker: AsyncMultiStepRolloutWorker) -> int:
    """Call the undecorated worker method without constructing a Ray worker."""
    request = inspect.unwrap(AsyncMultiStepRolloutWorker.request_actor_sync_model)
    return await request(worker)


def _weight_sync_cfg(no_wait: bool, syncer_type: str) -> OmegaConf:
    return OmegaConf.create(
        {
            "actor": {"sync_weight_no_wait": no_wait},
            "weight_syncer": {"type": syncer_type},
        }
    )


@pytest.mark.parametrize("syncer_type", ["patch", "bucket"])
def test_mixin_reads_the_flag_for_either_syncer(syncer_type) -> None:
    """The mixin only reads the flag; the config layer rejects bad combos."""
    runner = object.__new__(AsyncWeightSyncMixin)
    runner.cfg = _weight_sync_cfg(no_wait=True, syncer_type=syncer_type)

    runner.init_weight_sync_state()

    assert runner.sync_weight_no_wait
    assert runner._pending_rollout_weight_sync is None


def test_nonblocking_weight_sync_requires_patch_syncer() -> None:
    with pytest.raises(AssertionError, match="weight_syncer.type=patch"):
        validate_weight_sync_overlap_cfg(
            _weight_sync_cfg(no_wait=True, syncer_type="bucket")
        )


def test_nonblocking_weight_sync_accepts_patch_syncer() -> None:
    validate_weight_sync_overlap_cfg(
        _weight_sync_cfg(no_wait=True, syncer_type="patch")
    )


def test_blocking_weight_sync_allows_bucket_syncer() -> None:
    validate_weight_sync_overlap_cfg(
        _weight_sync_cfg(no_wait=False, syncer_type="bucket")
    )


def test_async_embodied_runner_startup_sync_is_blocking() -> None:
    runner = object.__new__(AsyncEmbodiedRunner)
    runner.global_step = 0
    runner.max_steps = 0
    runner.session_server = None
    runner._session_stopped = False
    runner._env_stopped = False
    runner._log_stopped = True
    runner.logger = MagicMock()
    runner.metric_logger = MagicMock()
    runner.actor = _LifecycleWorker()
    runner.rollout = _LifecycleWorker()
    runner.env = _LifecycleWorker()
    runner.env.shutdown = MagicMock()
    runner.reward = None
    runner.env_channel = None
    runner.rollout_channel = None
    runner.reward_channel = None
    runner.actor_channel = None
    runner.env_metric_channel = None
    runner.rollout_metric_channel = None
    runner.update_rollout_weights = MagicMock()
    runner.drain_pending_rollout_weight_sync = MagicMock()

    runner.run()

    runner.update_rollout_weights.assert_called_once_with()
    runner.drain_pending_rollout_weight_sync.assert_called_once_with()


def test_rollout_request_completes_only_after_weights_are_applied() -> None:
    async def run_test() -> None:
        apply_gate = asyncio.Event()
        worker, apply_started = _make_async_rollout_worker([apply_gate])

        request_task = asyncio.create_task(_request_actor_sync_model(worker))
        await asyncio.wait_for(apply_started[0].wait(), timeout=5.0)
        await asyncio.sleep(0)

        assert not request_task.done()
        assert worker._weight_sync_apply_total == 0
        assert worker.version == 0

        apply_gate.set()

        assert await asyncio.wait_for(request_task, timeout=5.0) == 1
        assert worker._weight_sync_apply_total == 1
        assert worker._weight_sync_work is None
        assert worker.version == 1

    asyncio.run(run_test())


def test_rollout_request_retries_after_failed_receive() -> None:
    async def run_test() -> None:
        worker, _ = _make_async_rollout_worker([])
        attempts = 0

        async def recv_and_apply() -> int:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("receive failed")
            worker.version = 2
            return worker.version

        worker._recv_and_apply_actor_sync = recv_and_apply
        with pytest.raises(RuntimeError, match="receive failed"):
            await _request_actor_sync_model(worker)
        assert worker._weight_sync_apply_total == 0
        assert worker._weight_sync_work is None

        assert await _request_actor_sync_model(worker) == 2
        assert attempts == 2
        assert worker._weight_sync_apply_total == 1
        assert worker._weight_sync_work is None

    asyncio.run(run_test())


def test_rollout_requests_coalesce_without_reordering_apply() -> None:
    async def run_test() -> None:
        first_apply_gate = asyncio.Event()
        second_apply_gate = asyncio.Event()
        worker, apply_started = _make_async_rollout_worker(
            [first_apply_gate, second_apply_gate]
        )

        first_request = asyncio.create_task(_request_actor_sync_model(worker))
        await asyncio.wait_for(apply_started[0].wait(), timeout=5.0)
        second_request = asyncio.create_task(_request_actor_sync_model(worker))
        await asyncio.sleep(0)

        assert worker._weight_sync_coalesced_total == 1
        assert not first_request.done()
        assert not second_request.done()

        first_apply_gate.set()
        assert await asyncio.wait_for(first_request, timeout=5.0) == 1
        await asyncio.wait_for(apply_started[1].wait(), timeout=5.0)
        assert not second_request.done()
        assert worker.version == 1

        second_apply_gate.set()
        assert await asyncio.wait_for(second_request, timeout=5.0) == 2
        assert worker._weight_sync_apply_total == 2
        assert worker._weight_sync_work is None
        assert worker.version == 2

    asyncio.run(run_test())


@pytest.mark.parametrize("runner_cls", RUNNER_CLASSES)
def test_runner_inherits_the_shared_mixin(runner_cls) -> None:
    assert issubclass(runner_cls, AsyncWeightSyncMixin)
    # The overlap must resolve to the mixin, i.e. no runner-local reimplementation.
    assert (
        runner_cls.update_rollout_weights is AsyncWeightSyncMixin.update_rollout_weights
    )


@pytest.mark.parametrize("runner_cls", RUNNER_CLASSES)
def test_blocking_weight_sync_waits_for_both_sides(runner_cls) -> None:
    actor_handle = _Handle()
    rollout_handle = _Handle()
    actor = _Actor([actor_handle])
    rollout = _Rollout([rollout_handle], [])
    runner = _make_runner(runner_cls, actor, rollout)

    runner.update_rollout_weights()

    assert actor.sync_calls == 1
    assert actor.published_versions == [1]
    assert rollout.blocking_calls == 1
    assert rollout.background_calls == 0
    assert actor_handle.wait_calls == 1
    assert rollout_handle.wait_calls == 1
    assert runner._pending_rollout_weight_sync is None


@pytest.mark.parametrize("runner_cls", RUNNER_CLASSES)
@pytest.mark.parametrize("failure", ["version", "rollout", "actor"])
@pytest.mark.parametrize("drain", [False, True])
def test_nonblocking_weight_sync_retries_after_failure(runner_cls, failure, drain):
    # Only the failed side finishes when its peer is stuck in send or recv.
    first_rollout = _Handle(
        done=failure != "actor", result=[1, 0] if failure == "version" else [1, 1]
    )
    first_actor = _Handle(done=failure != "rollout")
    error = "Expected weight version 1 from all 2"
    if failure != "version":
        handle = first_rollout if failure == "rollout" else first_actor
        error = f"{failure} failed"
        handle.wait = MagicMock(side_effect=RuntimeError(error))

    rollout = _Rollout([], [first_rollout, _Handle(done=True, result=[2, 2])])
    rollout.worker_info_list = [0, 1]
    actor = _Actor([first_actor, _Handle(done=True)])
    runner = _make_runner(runner_cls, actor, rollout, no_wait=True)

    runner.update_rollout_weights(no_wait=True)
    with pytest.raises(RuntimeError, match=error):
        if drain:
            runner.drain_pending_rollout_weight_sync()
        else:
            runner.update_rollout_weights(no_wait=True)
    if failure != "version":
        peer = first_actor if failure == "rollout" else first_rollout
        assert peer.wait_calls == 0
    assert actor.published_versions == [1]
    runner.drain_pending_rollout_weight_sync()

    runner.update_rollout_weights(no_wait=True)
    runner.drain_pending_rollout_weight_sync()
    assert actor.published_versions == [1, 2]


@pytest.mark.parametrize("bad_reply", [[1], [True, 1], [1, 1, 1]])
def test_offline_weight_sync_requires_all_workers(bad_reply):
    rollout = _Rollout([_Handle(result=bad_reply), _Handle(result=[2, 2])], [])
    rollout.worker_info_list = [0, 1]
    actor = _Actor([_Handle(), _Handle()])
    runner = _make_runner(OfflineRunner, actor, rollout)
    with pytest.raises(RuntimeError, match="Expected weight version 1 from all 2"):
        runner.update_rollout_weights()
    runner.update_rollout_weights()
    assert actor.published_versions == [1, 2]


@pytest.mark.parametrize("runner_cls", RUNNER_CLASSES)
def test_nonblocking_weight_sync_does_not_wait(runner_cls) -> None:
    actor_handle = _Handle()
    rollout_handle = _Handle(result=[1])
    actor = _Actor([actor_handle])
    rollout = _Rollout([], [rollout_handle])
    runner = _make_runner(runner_cls, actor, rollout, no_wait=True)

    runner.update_rollout_weights(no_wait=True)

    assert rollout.background_calls == 1
    assert actor.sync_calls == 1
    assert actor.published_versions == [1]
    assert actor_handle.wait_calls == 0
    assert rollout_handle.wait_calls == 0
    actor_handle.is_done = rollout_handle.is_done = True
    runner.drain_pending_rollout_weight_sync()
    assert actor_handle.wait_calls == rollout_handle.wait_calls == 1


@pytest.mark.parametrize("runner_cls", RUNNER_CLASSES)
@pytest.mark.parametrize("actor_first", [False, True])
def test_nonblocking_weight_sync_coalesces_until_previous_sync_finishes(
    runner_cls, actor_first
) -> None:
    first_actor_handle = _Handle(done=actor_first)
    first_rollout_handle = _Handle(done=not actor_first, result=[1])
    second_actor_handle = _Handle(done=True)
    second_rollout_handle = _Handle(done=True, result=[2])
    actor = _Actor([first_actor_handle, second_actor_handle])
    rollout = _Rollout([], [first_rollout_handle, second_rollout_handle])
    runner = _make_runner(runner_cls, actor, rollout, no_wait=True)

    runner.update_rollout_weights(no_wait=True)
    runner.update_rollout_weights(no_wait=True)

    # The second request is dropped, not queued: still one sync in flight.
    assert actor.sync_calls == 1
    assert actor.published_versions == [1]
    assert rollout.background_calls == 1
    assert first_actor_handle.wait_calls == int(actor_first)
    assert first_rollout_handle.wait_calls == int(not actor_first)
    assert runner._weight_sync_coalesced_total == 1
    assert runner._weight_sync_request_total == 2

    first_actor_handle.is_done = first_rollout_handle.is_done = True
    runner.update_rollout_weights(no_wait=True)

    assert first_actor_handle.wait_calls == 1
    assert first_rollout_handle.wait_calls == 1
    assert actor.sync_calls == 2
    assert actor.published_versions == [1, 2]
    assert rollout.background_calls == 2
    assert runner._weight_sync_coalesced_total == 1
    assert runner._weight_sync_request_total == 3
    runner.drain_pending_rollout_weight_sync()
    assert second_rollout_handle.wait_calls == second_actor_handle.wait_calls == 1


@pytest.mark.parametrize("runner_cls", RUNNER_CLASSES)
def test_blocking_weight_sync_drains_an_inflight_background_sync(runner_cls) -> None:
    pending_actor_handle = _Handle(done=True)
    pending_rollout_handle = _Handle(done=True, result=[1])
    blocking_actor_handle = _Handle()
    blocking_rollout_handle = _Handle()
    actor = _Actor([pending_actor_handle, blocking_actor_handle])
    rollout = _Rollout([blocking_rollout_handle], [pending_rollout_handle])
    runner = _make_runner(runner_cls, actor, rollout)
    runner.update_rollout_weights(no_wait=True)

    runner.update_rollout_weights(no_wait=False)

    assert pending_actor_handle.wait_calls == 1
    assert pending_rollout_handle.wait_calls == 1
    assert blocking_actor_handle.wait_calls == 1
    assert blocking_rollout_handle.wait_calls == 1
    assert runner._pending_rollout_weight_sync is None


@pytest.mark.parametrize("runner_cls", RUNNER_CLASSES)
def test_teardown_drains_an_inflight_background_sync(runner_cls) -> None:
    actor_handle = _Handle(done=True)
    rollout_handle = _Handle(result=[1])
    rollout_handle.done = MagicMock(side_effect=[False, True])
    runner = _make_runner(
        runner_cls, _Actor([actor_handle]), _Rollout([], [rollout_handle])
    )
    runner.update_rollout_weights(no_wait=True)

    runner.drain_pending_rollout_weight_sync()

    assert actor_handle.wait_calls == 1
    assert rollout_handle.wait_calls == 1
    assert runner._pending_rollout_weight_sync is None


@pytest.mark.parametrize("runner_cls", RUNNER_CLASSES)
def test_teardown_is_a_noop_without_a_pending_sync(runner_cls) -> None:
    runner = _make_runner(runner_cls, _Actor([]), _Rollout([], []))

    runner.drain_pending_rollout_weight_sync()

    assert runner._pending_rollout_weight_sync is None


class TestOverlapEnvBootstrap(unittest.TestCase):
    def setUp(self):
        from rlinf.workers.env.env_worker import EnvWorker

        self.cfg = OmegaConf.create(
            {
                "env": {
                    "train": {
                        "total_num_envs": 2,
                        "max_steps_per_rollout_epoch": 8,
                        "env_type": "dummy",
                        "auto_reset": True,
                        "video_cfg": {"save_video": False},
                        "max_episode_steps": 10,
                    },
                    "eval": {
                        "total_num_envs": 2,
                        "max_steps_per_rollout_epoch": 8,
                        "env_type": "dummy",
                        "video_cfg": {"save_video": False},
                        "max_episode_steps": 10,
                    },
                },
                "actor": {
                    "model": {
                        "model_type": "dummy",
                        "num_action_chunks": 4,
                        "action_dim": 7,
                    }
                },
                "rollout": {
                    "group_name": "RolloutGroup",
                    "pipeline_stage_num": 1,
                    "collect_transitions": False,
                },
                "runner": {
                    "val_check_interval": -1,
                },
                "algorithm": {
                    "rollout_epoch": 1,
                },
                "cluster": {},
            }
        )

        # Create EnvWorker instance without calling __init__
        self.worker = object.__new__(EnvWorker)

        # Manually set required attributes
        self.worker.cfg = self.cfg
        self.worker._session_proxy = None
        self.worker._pending_proxy_tasks = {}
        self.worker._pending_proxy_commits = []
        self.worker.train_assignment = EnvAssignment(
            name=None, cfg=self.cfg.env.train, rank=0, world_size=1
        )
        self.worker._rank = 0
        self.worker._world_size = 1
        self.worker._group_name = "EnvGroup"
        self.worker._timer_metrics = {}
        self.worker.stage_num = 1
        self.worker.train_num_envs_per_stage = 2
        self.worker.n_train_chunk_steps = 2
        self.worker.rollout_epoch = 1
        self.worker.enable_online_lerobot = False
        self.worker.enable_offload = False
        self.worker.train_enable_offload = False
        self.worker.use_training_pipeline = False
        self.worker.collect_transitions = False
        self.worker.enable_prefix = False
        self.worker.export_trajectory_infos = False
        self.worker.collect_prev_infos = True
        self.worker.reward_mode = self.cfg.get("reward", {}).get(
            "reward_mode", "per_step"
        )
        self.worker.history_reward_assign = self.cfg.get("reward", {}).get(
            "history_reward_assign", True
        )
        self.worker._accelerator_type = AcceleratorType.NO_ACCEL
        self.worker._prefetched_train_bootstrap = None
        self.worker._trajectory_step = 0
        self.worker._supplied_actions = {}
        # The controller now also carries the action geometry it needs to build
        # hold actions; disabled here, so zeros match what from_cfg defaults to.
        self.worker.smooth_intervene = SmoothInterveneController(
            stage_num=self.worker.stage_num,
            num_envs_per_stage=self.worker.train_num_envs_per_stage,
            num_action_chunks=0,
            action_dim=0,
            enabled=False,
        )

        # Mock env_list
        mock_env = MagicMock(
            wait_delay=AsyncMock(),
            insert_delay_metrics=MagicMock(return_value=torch.empty(0)),
        )
        self.worker.env_list = [mock_env]

        # Initialize last_obs_list for auto_reset=True
        self.worker.last_obs_list = [{"main_images": torch.zeros(2, 3, 224, 224)}]
        self.worker.last_intervened_info_list = [(None, None)]
        self.worker.only_eval = False
        self.worker.model_cfg = self.cfg.actor.model
        self.worker.train_batch_size = (
            self.cfg.env.train.total_num_envs // self.worker.stage_num
        )
        self.worker.env_decoupled_mode = False
        self.worker.send_to = MagicMock()

    def test_prefetch_consumption(self):
        """Test that prefetched bootstrap is correctly consumed in interact()."""
        rollout_channel = MagicMock()
        input_channel = MagicMock()

        # Mock recv_from to return a dummy PolicyOutput
        mock_policy_output = MagicMock()
        mock_policy_output.actions = torch.zeros(2, 28)
        mock_policy_output.bootstrap_values = None
        mock_policy_output.forward_inputs = {"action": torch.zeros(2, 28)}
        mock_policy_output.versions = torch.zeros(2, 1)
        mock_policy_output.intervene_flags = None

        # Patch methods on the instance
        self.worker.recv_from = MagicMock(
            return_value=MagicMock(
                async_wait=AsyncMock(return_value=mock_policy_output)
            )
        )
        self.worker.env_interact_step = MagicMock(
            return_value=(
                EnvOutput(
                    obs={"main_images": torch.zeros(2, 3, 224, 224)},
                    transition=EnvTransition(
                        dones=torch.zeros(2, 4, dtype=torch.bool),
                        truncations=torch.zeros(2, 4, dtype=torch.bool),
                        terminations=torch.zeros(2, 4, dtype=torch.bool),
                    ),
                ),
                {},
                {},
            )
        )
        self.worker.send_env_batch = MagicMock()
        self.worker.store_last_obs_and_intervened_info = MagicMock()
        self.worker.finish_rollout = MagicMock()
        self.worker.compute_bootstrap_rewards = MagicMock(
            return_value=torch.zeros(2, 4)
        )
        self.worker.record_env_metrics = MagicMock()

        # 1. Prefetch
        # We need to mock _bootstrap_and_send_train as it's called by prefetch_train_bootstrap
        dummy_bootstrap = [
            EnvOutput(
                obs={"m": torch.zeros(1)},
                transition=EnvTransition(dones=torch.zeros(1, 4)),
            )
        ]
        self.worker._bootstrap_and_send_train = MagicMock(return_value=dummy_bootstrap)

        self.worker.prefetch_train_bootstrap(rollout_channel)
        self.assertEqual(self.worker._prefetched_train_bootstrap, dummy_bootstrap)

        # 2. Interact (should consume the prefetch)
        import asyncio

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            # Mock send_rollout_trajectories as it's awaited
            self.worker.send_rollout_trajectories = MagicMock(
                return_value=asyncio.Future()
            )
            self.worker.send_rollout_trajectories.return_value.set_result(None)

            loop.run_until_complete(
                self.worker.interact(input_channel, rollout_channel, None)
            )
        finally:
            asyncio.set_event_loop(None)
            loop.close()

        self.assertIsNone(self.worker._prefetched_train_bootstrap)
        # Verify that _bootstrap_and_send_train was NOT called during interact
        # (it was only called once during prefetch)
        self.worker._bootstrap_and_send_train.assert_called_once()
        self.assertEqual(self.worker.record_env_metrics.call_count, 2)

    def test_duplicate_prefetch_protection(self):
        """Test that multiple prefetch calls raise RuntimeError."""
        rollout_channel = MagicMock()
        self.worker._bootstrap_and_send_train = MagicMock()

        # First prefetch
        self.worker.prefetch_train_bootstrap(rollout_channel)

        # Second prefetch should raise RuntimeError
        with self.assertRaises(RuntimeError) as cm:
            self.worker.prefetch_train_bootstrap(rollout_channel)

        self.assertIn("A prefetched train bootstrap already exists", str(cm.exception))

    def test_record_env_metrics_appends_values(self):
        """record_env_metrics should append env info tensors as-is."""
        env_metrics = {}

        self.worker.record_env_metrics(
            env_metrics, {"episode_len": torch.tensor([5, 6])}
        )
        self.worker.record_env_metrics(
            env_metrics, {"episode_len": torch.tensor([7, 8])}
        )

        self.assertEqual(len(env_metrics["episode_len"]), 2)
        self.assertTrue(
            torch.equal(env_metrics["episode_len"][0], torch.tensor([5, 6]))
        )
        self.assertTrue(
            torch.equal(env_metrics["episode_len"][1], torch.tensor([7, 8]))
        )

    def test_interact_records_metrics_only_on_final_chunk_when_not_auto_reset(self):
        """Non-auto-reset training should record episode metrics only once per rollout epoch."""
        self.worker.cfg.env.train.auto_reset = False
        self.worker.cfg.env.train.ignore_terminations = False
        self.worker.env_list[0].reset.return_value = (
            {"main_images": torch.zeros(2, 3, 224, 224)},
            {},
        )
        self.worker.record_env_metrics = MagicMock()

        rollout_channel = MagicMock()
        input_channel = MagicMock()

        mock_policy_output = MagicMock()
        mock_policy_output.actions = torch.zeros(2, 28)
        mock_policy_output.bootstrap_values = None
        mock_policy_output.forward_inputs = {"action": torch.zeros(2, 28)}
        mock_policy_output.versions = torch.zeros(2, 1)
        mock_policy_output.intervene_flags = None

        self.worker.recv_from = MagicMock(
            return_value=MagicMock(
                async_wait=AsyncMock(return_value=mock_policy_output)
            )
        )
        self.worker.env_interact_step = MagicMock(
            return_value=(
                EnvOutput(
                    obs={"main_images": torch.zeros(2, 3, 224, 224)},
                    transition=EnvTransition(
                        dones=torch.zeros(2, 4, dtype=torch.bool),
                        truncations=torch.zeros(2, 4, dtype=torch.bool),
                        terminations=torch.zeros(2, 4, dtype=torch.bool),
                    ),
                ),
                {"episode_len": torch.tensor([1, 2])},
                {},
            )
        )
        self.worker.send_env_batch = MagicMock()
        self.worker.store_last_obs_and_intervened_info = MagicMock()
        self.worker.finish_rollout = MagicMock()
        self.worker.compute_bootstrap_rewards = MagicMock(
            return_value=torch.zeros(2, 4)
        )
        self.worker._bootstrap_and_send_train = MagicMock(
            return_value=[
                EnvOutput(
                    obs={"m": torch.zeros(1)},
                    transition=EnvTransition(dones=torch.zeros(1, 4)),
                )
            ]
        )
        self.worker.send_rollout_trajectories = MagicMock(
            return_value=MagicMock(wait=MagicMock(return_value=None))
        )

        import asyncio

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                self.worker.interact(input_channel, rollout_channel, None)
            )
        finally:
            asyncio.set_event_loop(None)
            loop.close()

        self.assertEqual(self.worker.record_env_metrics.call_count, 1)


class _SGLangWeightLoader:
    """SGLang loading callback backed by a tiny serving state."""

    def __init__(self, target_module, state):
        self.target_module = target_module
        self.state = {name: torch.zeros_like(value) for name, value in state.items()}
        self.requests = []
        self.success = True

    def load_weights(self, module, named_tensors):
        assert module == self.target_module
        self.requests.append(named_tensors)
        if not self.success:
            raise RuntimeError("serving weight load failed")
        for name, value in named_tensors:
            assert value.device.type == "cpu"
            assert value.shape == self.state[name].shape
            self.state[name] = value.clone()


class _WeightBucketTransport(FSDPModelManager):
    """Run the actor bucket protocol with an in-memory process transport."""

    def __init__(self):
        self.bucket_capacity = 32
        self.buckets = []

    def send(self, bucket, dst_group_name, dst_rank, *, async_op):
        assert (dst_group_name, dst_rank, async_op) == ("RolloutGroup", [0, 0], True)
        self.buckets.append(bucket)
        return _PendingWeightBucket(None)

    def recv(self, *, src_group_name, src_rank, async_op=False):
        assert (src_group_name, src_rank) == ("ActorGroup", 0)
        bucket = self.buckets.pop(0)
        if async_op:
            return _PendingWeightBucket(bucket)
        return bucket


class _PendingWeightBucket:
    def __init__(self, bucket):
        self.bucket = bucket

    def wait(self):
        return self.bucket


def _receive_test_cuda_weight_buckets(connection):
    """Rebuild IPC handles in a separate CUDA context and return CPU copies."""
    from torch.multiprocessing.reductions import rebuild_cuda_tensor

    Worker.torch_platform.set_device(0)
    while (bucket := connection.recv()) is not None:
        received = {}
        for name, handle in bucket.items():
            rebuild, args = handle
            assert rebuild is rebuild_cuda_tensor
            value = rebuild(*args)
            assert value.is_cuda and value.dtype == torch.bfloat16
            received[name] = value.cpu().tolist()
            del value
        connection.send(received)
    connection.close()


@pytest.mark.parametrize(
    "num_nodes,rollout_tp,actor_rank,expected_dst",
    [(1, 2, 0, (0, 0)), (1, 2, 3, (1, 1)), (4, 4, 7, (2, 3))],
)
def test_actor_weight_dst_mapping_is_a_tuple_sent_as_a_list(
    num_nodes, rollout_tp, actor_rank, expected_dst
):
    from test_placement import create_fake_cluster

    from rlinf.utils.placement import ModelParallelComponentPlacement
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    cfg = OmegaConf.create(
        {
            "cluster": {
                "num_nodes": num_nodes,
                "component_placement": {"actor,rollout,reward": "0-7"},
            },
            "actor": {"model": {}, "sync_precision": "bf16"},
            "rollout": {
                "rollout_backend": "sglang",
                "sglang": {"backend_type": "server"},
                "tensor_parallel_size": rollout_tp,
            },
        }
    )
    placement = ModelParallelComponentPlacement(
        cfg, create_fake_cluster(num_nodes, accelerators_per_node=8 // num_nodes)
    )
    assert not placement.is_disaggregated

    class LocalActor(FSDPActor):
        def __init__(self):
            self._component_placement = placement
            self._rank = actor_rank
            self._logger = logging.getLogger(__name__)
            self._stacklevel = 1

    actor = LocalActor()
    actor._setup_rollout_weight_dst_ranks()
    assert actor._weight_dst_rank_in_rollout == expected_dst

    sent = []

    class Transport(FSDPModelManager):
        def __init__(self):
            self.bucket_capacity = 32

        def send(self, bucket, dst_group_name, dst_rank, *, async_op):
            sent.append(dst_rank)
            return _PendingWeightBucket(None)

    Transport().send_hf_weights(
        _TinyWeightSyncModel().state_dict(),
        "RolloutGroup",
        [actor._weight_dst_rank_in_rollout],
        cpu_offload=True,
    )
    assert sent and all(dst == list(expected_dst) for dst in sent)


@pytest.mark.skipif(
    Worker.accelerator_type != AcceleratorType.NV_GPU
    or not Worker.torch_platform.is_available(),
    reason="Requires CUDA IPC tensor handles",
)
def test_fsdp_llm_actor_cuda_ipc_weight_sync():
    from types import SimpleNamespace

    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    sent = []
    events = []
    received = {}
    ctx = torch.multiprocessing.get_context("spawn")
    sender, receiver = ctx.Pipe()
    process = ctx.Process(target=_receive_test_cuda_weight_buckets, args=(receiver,))

    class LocalActor(FSDPActor):
        """Exercise actor synchronization with a pipe to the IPC receiver."""

        def __init__(self):
            self._cfg = OmegaConf.create({"model": {}, "sync_precision": "bf16"})
            self._component_placement = None
            self._rank = 0
            self._rollout_group_name = "RolloutGroup"
            self._logger = logging.getLogger(__name__)
            self._stacklevel = 1
            self.is_pipeline = False
            self.is_disaggregated = False
            self.enable_offload = False
            self.device = Worker.torch_platform.current_device()
            self.model = _TinyWeightSyncModel().to(self.device)
            self.bucket_capacity = 32
            self._weight_dst_rank_in_rollout = (0, 0)

        def get_model_state_dict(self, cpu_offload, full_state_dict):
            assert not cpu_offload and not full_state_dict
            return self.model.state_dict()

        def send(self, bucket, dst_group_name, dst_rank, *, async_op):
            assert (dst_group_name, dst_rank, async_op) == (
                "RolloutGroup",
                [0, 0],
                True,
            )
            sent.append(bucket)
            sender.send({k: v for k, v in bucket.items() if k != "bucket_length"})
            events.append("send")

            def wait():
                assert sender.poll(60), "IPC receiver did not return weights"
                received.update(sender.recv())
                events.append("wait")

            return SimpleNamespace(wait=wait)

    actor = LocalActor()
    process.start()
    receiver.close()
    try:
        inspect.unwrap(FSDPActor.sync_model_to_rollout)(actor)
        sender.send(None)
        process.join(timeout=30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        sender.close()

    # Each bucket handle is waited on before the next bucket is sent.
    assert len(sent) > 1
    assert sent[0]["bucket_length"].item() == len(sent)
    assert events == ["send", "wait"] * len(sent)
    assert received.keys() == actor.model.state_dict().keys()
    for name, tensor in actor.model.state_dict().items():
        torch.testing.assert_close(
            torch.tensor(received[name], dtype=torch.bfloat16),
            tensor.to(dtype=torch.bfloat16, device="cpu"),
        )


def _make_sglang_weight_target(tmp_path, prefix="policy.", target_module="transformer"):
    from safetensors.torch import save_file

    model = _TinyWeightSyncModel()
    model.linear.weight.requires_grad_(False)
    serving_state = {
        "served_" + name: value for name, value in model.state_dict().items()
    }
    save_file(serving_state, str(tmp_path / "model.safetensors"))
    loader = _SGLangWeightLoader(target_module, serving_state)

    def map_name(name):
        return (
            "served_" + name.removeprefix(prefix) if name.startswith(prefix) else None
        )

    target = SGLangWeightTarget(
        loader.load_weights,
        checkpoint_dir=tmp_path,
        target_module=target_module,
        name_mapper=map_name,
    )
    state = {prefix + name: value.clone() for name, value in model.state_dict().items()}
    return model, state, loader, target


@pytest.mark.parametrize(
    "prefix,target_module",
    [("policy.", "transformer"), ("action_head.", "action_model")],
)
def test_sglang_weight_target_training_sync_loads_full_state_each_version(
    tmp_path, prefix, target_module
):
    _, state, loader, target = _make_sglang_weight_target(
        tmp_path, prefix, target_module
    )
    for version in (0, 1, 2):
        loader.requests.clear()
        state[prefix + "linear.weight"].add_(3)
        state[prefix + "linear.bias"].add_(1)
        state[prefix + "scalar_buf"].add_(2)
        worker = _WeightBucketTransport()
        worker.send_hf_weights(
            state, "RolloutGroup", [(0, 0)], cpu_offload=True, version=version
        )
        assert len(worker.buckets) > 1
        target.begin_sync(full=True)
        assert (
            receive_hf_weights(worker, "ActorGroup", 0, target.load_state_dict)
            == version
        )
        target.finish_sync()
        assert not worker.buckets
        sent_names = [name for request in loader.requests for name, _ in request]
        assert sorted(sent_names) == sorted(loader.state)
        for name, tensor in state.items():
            torch.testing.assert_close(loader.state[target.name_mapper(name)], tensor)


def _ensure_embodied_sglang_stubs(monkeypatch):
    """Ensure fastapi and sglang.multimodal_gen modules are importable on CPU CI.

    Uses the real installed modules when present; installs minimal contract
    stubs only for missing packages so embodied SGLang tests run without a GPU
    or SGLang installation.
    """
    import importlib
    import importlib.util
    import re
    import sys
    import types

    def _has_module(name: str) -> bool:
        before = set(sys.modules)
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ModuleNotFoundError, ValueError, KeyError):
            found = False
        if not found:
            for loaded in set(sys.modules) - before:
                if loaded == "sglang.multimodal_gen" or loaded.startswith(
                    "sglang.multimodal_gen."
                ):
                    sys.modules.pop(loaded, None)
        return found

    installed_stub = False

    if _has_module("fastapi"):
        fastapi = importlib.import_module("fastapi")
    else:
        fastapi = types.ModuleType("fastapi")

        class _HTTPException(Exception):
            def __init__(self, status_code: int, detail: str = ""):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        class _Response:
            def __init__(self, content=b"", media_type=None, status_code=200):
                self.content = content
                self.media_type = media_type
                self.status_code = status_code

        fastapi.HTTPException = _HTTPException
        fastapi.Request = object
        fastapi.Response = _Response
        monkeypatch.setitem(sys.modules, "fastapi", fastapi)
        installed_stub = True

    if not _has_module("pydantic"):
        pydantic = types.ModuleType("pydantic")

        class _BaseModel:
            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)

        pydantic.BaseModel = _BaseModel
        monkeypatch.setitem(sys.modules, "pydantic", pydantic)
        installed_stub = True

    def _ensure_pkg(name: str):
        if name == "sglang":
            mod = sys.modules.get(name)
            if mod is not None:
                return mod
        mod = types.ModuleType(name)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
        if "." in name:
            parent_name, attr = name.rsplit(".", 1)
            parent = sys.modules.get(parent_name) or _ensure_pkg(parent_name)
            monkeypatch.setattr(parent, attr, mod, raising=False)
        return mod

    use_real_multimodal = False
    before_modules = set(sys.modules)
    had_mm_attr = hasattr(sys.modules.get("sglang"), "multimodal_gen")
    if _has_module("sglang.multimodal_gen.runtime.managers.scheduler"):
        try:
            client_module = importlib.import_module(
                "sglang.multimodal_gen.runtime.scheduler_client"
            )
            distributed = importlib.import_module(
                "sglang.multimodal_gen.runtime.distributed"
            )
            launch_mod = importlib.import_module(
                "sglang.multimodal_gen.runtime.launch_server"
            )
            http_server = importlib.import_module(
                "sglang.multimodal_gen.runtime.entrypoints.http_server"
            )
            importlib.import_module("sglang.multimodal_gen.runtime.managers.scheduler")
            importlib.import_module(
                "sglang.multimodal_gen.runtime.pipelines_core.schedule_batch"
            )
            importlib.import_module("sglang.multimodal_gen.runtime.loader.utils")
            use_real_multimodal = True
        except ModuleNotFoundError:
            pass
    if not use_real_multimodal:
        # Base SGLang wheels (e.g. 0.5.22) bundle sglang.multimodal_gen
        # source files whose imports require optional diffusion extras
        # (such as addict); pop only newly added partial modules directly
        # so monkeypatch teardown does not restore broken entries.
        for loaded in list(sys.modules):
            if loaded not in before_modules and (
                loaded == "sglang.multimodal_gen"
                or loaded.startswith("sglang.multimodal_gen.")
            ):
                sys.modules.pop(loaded, None)
        if not had_mm_attr:
            sglang_mod = sys.modules.get("sglang")
            if sglang_mod is not None and hasattr(sglang_mod, "multimodal_gen"):
                delattr(sglang_mod, "multimodal_gen")
        installed_stub = True
        for pkg in (
            "sglang",
            "sglang.multimodal_gen",
            "sglang.multimodal_gen.runtime",
            "sglang.multimodal_gen.runtime.managers",
            "sglang.multimodal_gen.runtime.pipelines_core",
            "sglang.multimodal_gen.runtime.loader",
            "sglang.multimodal_gen.runtime.entrypoints",
        ):
            _ensure_pkg(pkg)

        sched_mod = types.ModuleType("sglang.multimodal_gen.runtime.managers.scheduler")

        class _BaseScheduler:
            def __init__(self, *args, **kwargs):
                self.request_handlers = {}

            def _handle_generation(self, batch):
                return batch

        sched_mod.Scheduler = _BaseScheduler
        monkeypatch.setitem(sys.modules, sched_mod.__name__, sched_mod)
        monkeypatch.setattr(
            sys.modules["sglang.multimodal_gen.runtime.managers"],
            "scheduler",
            sched_mod,
            raising=False,
        )

        batch_mod = types.ModuleType(
            "sglang.multimodal_gen.runtime.pipelines_core.schedule_batch"
        )

        class _OutputBatch:
            def __init__(self, output=None, error=None):
                self.output = output
                self.error = error

        batch_mod.OutputBatch = _OutputBatch
        monkeypatch.setitem(sys.modules, batch_mod.__name__, batch_mod)

        client_module = types.ModuleType(
            "sglang.multimodal_gen.runtime.scheduler_client"
        )
        client_module.async_scheduler_client = None
        monkeypatch.setitem(sys.modules, client_module.__name__, client_module)

        distributed = types.ModuleType("sglang.multimodal_gen.runtime.distributed")
        distributed.get_world_group = lambda: None
        monkeypatch.setitem(sys.modules, distributed.__name__, distributed)

        loader_utils = types.ModuleType("sglang.multimodal_gen.runtime.loader.utils")

        def _get_param_names_mapping(mapping):
            compiled = [
                (re.compile(pattern), target) for pattern, target in mapping.items()
            ]

            def _map(name: str):
                for regex, target in compiled:
                    if regex.match(name):
                        if isinstance(target, tuple):
                            mapped, merge_idx, split_idx = target
                            return regex.sub(mapped, name), merge_idx, split_idx
                        return regex.sub(target, name), None, None
                return name, None, None

            return _map

        loader_utils.get_param_names_mapping = _get_param_names_mapping
        monkeypatch.setitem(sys.modules, loader_utils.__name__, loader_utils)

        launch_mod = types.ModuleType("sglang.multimodal_gen.runtime.launch_server")
        launch_mod.dispatch_launch = None
        monkeypatch.setitem(sys.modules, launch_mod.__name__, launch_mod)

        http_server = types.ModuleType(
            "sglang.multimodal_gen.runtime.entrypoints.http_server"
        )
        http_server.create_app = None
        monkeypatch.setitem(sys.modules, http_server.__name__, http_server)

    if installed_stub:
        monkeypatch.delitem(
            sys.modules,
            "rlinf.hybrid_engines.sglang.common.embodied_scheduler",
            raising=False,
        )
        monkeypatch.delitem(
            sys.modules,
            "rlinf.hybrid_engines.sglang.common.http_routes",
            raising=False,
        )

    return types.SimpleNamespace(
        fastapi=fastapi,
        client_module=client_module,
        distributed=distributed,
        launch_mod=launch_mod,
        http_server=http_server,
    )


@pytest.mark.parametrize("dp", [1, 2, 4])
@pytest.mark.parametrize("request_type", ["init", "sync"])
@pytest.mark.parametrize("failure", [None, "response", "transport"])
def test_embodied_control_reaches_all_dp_replicas(
    monkeypatch, dp, request_type, failure
):
    from types import SimpleNamespace

    stubs = _ensure_embodied_sglang_stubs(monkeypatch)
    HTTPException = stubs.fastapi.HTTPException
    client_module = stubs.client_module
    from rlinf.hybrid_engines.sglang.common.embodied_scheduler import _SchedulerManager
    from rlinf.hybrid_engines.sglang.common.io_struct import (
        SyncHFWeightInput,
        TaskMethodInput,
    )

    request = (
        TaskMethodInput(method_name="init_rlinf_worker")
        if request_type == "init"
        else SyncHFWeightInput()
    )

    async def exercise():
        endpoints = list(range(dp))
        arrived, finished = set(), set()
        all_arrived = asyncio.Event()

        async def forward_one(endpoint, obj, timeout):
            assert obj is request
            arrived.add(endpoint)
            if len(arrived) == dp:
                all_arrived.set()
            # Models the collective in initialization and weight reception.
            await all_arrived.wait()
            finished.add(endpoint)
            if endpoint == dp - 1 and failure == "transport":
                raise RuntimeError("replica disconnected")
            return SimpleNamespace(
                error="replica load failed"
                if endpoint == dp - 1 and failure == "response"
                else None,
                output={"version": 3},
            )

        async def forward(obj):
            assert dp == 1, "DP control must bypass native single-replica dispatch"
            return await forward_one(0, obj, None)

        monkeypatch.setattr(
            client_module,
            "async_scheduler_client",
            SimpleNamespace(
                server_args=SimpleNamespace(dp_size=dp, scheduler_endpoints=endpoints),
                _forward_one=forward_one,
                forward=forward,
            ),
        )
        manager = _SchedulerManager()
        call = (
            manager.run_task_method
            if request_type == "init"
            else manager.sync_hf_weight
        )
        if failure:
            with pytest.raises(HTTPException):
                await asyncio.wait_for(call(request, None), timeout=2)
        else:
            assert await asyncio.wait_for(call(request, None), timeout=2) == {
                "version": 3
            }
        assert arrived == finished == set(endpoints)

    asyncio.run(exercise())


@pytest.mark.parametrize("peer_result", [(3, None), (2, None), (None, "load failed")])
def test_embodied_weight_sync_checks_all_server_ranks(
    tmp_path, monkeypatch, peer_result
):
    from types import SimpleNamespace

    distributed = _ensure_embodied_sglang_stubs(monkeypatch).distributed
    from rlinf.hybrid_engines.sglang.common.embodied_scheduler import Scheduler
    from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightInput

    _, state, loader, target = _make_sglang_weight_target(tmp_path)
    transport = _WeightBucketTransport()
    transport.send_hf_weights(
        state, "RolloutGroup", [(0, 0)], cpu_offload=True, version=3
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._rlinf_worker = transport
    scheduler._actor_group_name = "ActorGroup"
    scheduler.actor_weight_rank = 0
    scheduler.worker = SimpleNamespace(rank=0)
    scheduler.weight_target = target
    scheduler.weight_syncer = None
    scheduler._sync_failed = False
    scheduler._weights_ready = True
    scheduler._offloaded_modules = {}
    scheduler._is_offloaded = False
    world = SimpleNamespace(world_size=2, cpu_group=object())
    monkeypatch.setattr(distributed, "get_world_group", lambda: world)

    def gather(results, local, *, group):
        assert group is world.cpu_group
        assert local == (3, None)
        assert len(results) == 2
        results[:] = [local, peer_result]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if peer_result == (3, None):
        assert scheduler.sync_hf_weight([SyncHFWeightInput()]).output == {"version": 3}
        assert scheduler._weights_ready
        for name, tensor in state.items():
            torch.testing.assert_close(loader.state[target.name_mapper(name)], tensor)
    else:
        with pytest.raises(RuntimeError, match="server weight sync failed"):
            scheduler.sync_hf_weight([SyncHFWeightInput()])
        assert not scheduler._weights_ready
        assert scheduler._sync_failed
        with pytest.raises(RuntimeError, match="Serving weights are unavailable"):
            scheduler._handle_generation([])


def test_sglang_weight_target_load_checkpoint_includes_frozen_weights_and_buffers(
    tmp_path,
):
    _, state, loader, target = _make_sglang_weight_target(tmp_path)
    state["policy.linear.weight"].fill_(71)
    state["vae.unserved"] = torch.ones(2)
    checkpoint = tmp_path / "actor.pt"
    torch.save(state, checkpoint)
    target.load_checkpoint(str(checkpoint), bucket_size=32)
    assert len(loader.requests) > 1
    for name, tensor in state.items():
        if name.startswith("policy."):
            torch.testing.assert_close(loader.state[target.name_mapper(name)], tensor)


def test_sglang_weight_target_rejects_incomplete_checkpoint_before_updates(tmp_path):
    _, state, loader, target = _make_sglang_weight_target(tmp_path)
    del state["policy.linear.weight"]
    checkpoint = tmp_path / "actor.pt"
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="complete transformer serving state"):
        target.load_checkpoint(str(checkpoint))
    assert not loader.requests


@pytest.mark.parametrize(
    "bucket,error",
    [
        ({"vae.unserved": torch.ones(2)}, "no serving counterpart"),
        ({"policy.unknown": torch.ones(2)}, "no serving counterpart"),
        ({"policy.linear.bias": torch.ones(99)}, "shape mismatch"),
        ({}, "empty serving weight bucket"),
    ],
)
def test_sglang_weight_target_rejects_invalid_buckets_before_updates(
    tmp_path, bucket, error
):
    _, _, loader, target = _make_sglang_weight_target(tmp_path)
    with pytest.raises(ValueError, match=error):
        target.load_state_dict(bucket)
    assert not loader.requests


def test_sglang_weight_target_initial_sync_requires_complete_coverage(tmp_path):
    _, state, _, target = _make_sglang_weight_target(tmp_path)
    target.begin_sync(full=True)
    target.load_state_dict({"policy.linear.bias": state["policy.linear.bias"]})
    with pytest.raises(ValueError, match="missing .* weights"):
        target.finish_sync()
    with pytest.raises(ValueError, match="Duplicate serving tensor"):
        target.load_state_dict({"policy.linear.bias": state["policy.linear.bias"]})


def test_sglang_weight_target_propagates_serving_weight_update_failure(tmp_path):
    _, state, loader, target = _make_sglang_weight_target(tmp_path)
    loader.success = False
    target.begin_sync(full=True)
    with pytest.raises(RuntimeError, match="serving weight load failed"):
        target.load_state_dict(state)
    with pytest.raises(ValueError, match="missing .* weights"):
        target.finish_sync()


def test_receive_hf_weights_drains_remaining_buckets_on_error():
    from rlinf.hybrid_engines.sglang.common.weight_target import receive_hf_weights

    buckets = [
        {"bucket_length": 3, "weight_version": 5, "w0": torch.ones(2)},
        {"w1": torch.ones(2)},
        {"w2": torch.ones(2)},
    ]
    log: list[str] = []

    class _Handle:
        def __init__(self, idx, payload):
            self._idx = idx
            self._payload = payload

        def wait(self):
            log.append(f"wait:{self._idx}")
            return self._payload

    class _FakeWorker:
        def __init__(self):
            self._index = 0

        def recv(self, *, src_group_name, src_rank, async_op=False):
            del src_group_name, src_rank
            idx = self._index
            self._index += 1
            log.append(f"recv:{idx}:async={async_op}")
            payload = buckets[idx]
            return _Handle(idx, payload) if async_op else payload

    loaded: list[dict] = []

    def fail_on_first(bucket):
        loaded.append(bucket)
        raise RuntimeError("boom on bucket 0")

    with pytest.raises(RuntimeError, match="boom on bucket 0"):
        receive_hf_weights(_FakeWorker(), "ActorGroup", 0, fail_on_first)
    assert len(loaded) == 1
    assert log == [
        "recv:0:async=False",
        "recv:1:async=True",
        "wait:1",
        "recv:2:async=True",
        "wait:2",
    ]


def test_sglang_weight_target_bind_patch_model_edge_cases(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    _ensure_embodied_sglang_stubs(monkeypatch)
    from rlinf.hybrid_engines.sglang.common.weight_target import SGLangWeightTarget

    class _TopFused(torch.nn.Module):
        param_names_mapping = {
            r"^q\.weight$": ("w", 0, None),
            r"^k\.weight$": ("w", 1, None),
        }

        def __init__(self):
            super().__init__()
            self.output_sizes = [2, 3]
            self.w = torch.nn.Parameter(torch.zeros(5, 4))
            self.w.output_dim = 0

    ckpt_dir = tmp_path / "top_fused"
    ckpt_dir.mkdir()
    save_file(
        {"q.weight": torch.ones(2, 4), "k.weight": torch.ones(3, 4)},
        ckpt_dir / "model.safetensors",
    )
    target = SGLangWeightTarget(
        lambda m, t: None,
        checkpoint_dir=ckpt_dir,
        target_module="transformer",
        name_mapper=lambda n: n,
    )
    mod = _TopFused()
    target.bind_patch_model(mod)
    views = target.state_dict()
    assert views["q.weight"].shape == (2, 4)
    assert views["k.weight"].shape == (3, 4)
    views["k.weight"].fill_(7.0)
    torch.testing.assert_close(mod.w[2:], torch.full((3, 4), 7.0))

    class _BoolShard(torch.nn.Module):
        param_names_mapping = {
            r"^q\.weight$": ("w", True, None),
            r"^k\.weight$": ("w", 1, None),
        }

        def __init__(self):
            super().__init__()
            self.output_sizes = [2, 3]
            self.w = torch.nn.Parameter(torch.zeros(5, 4))
            self.w.output_dim = 0

    with pytest.raises(ValueError, match="Unsupported fused patch parameter"):
        target.bind_patch_model(_BoolShard())

    class _AliasedShard(torch.nn.Module):
        param_names_mapping = {
            r"^q\.weight$": ("w", 0, None),
            r"^k\.weight$": ("w", 0, None),
        }

        def __init__(self):
            super().__init__()
            self.output_sizes = [2, 2]
            self.w = torch.nn.Parameter(torch.zeros(4, 4))
            self.w.output_dim = 0

    alias_dir = tmp_path / "alias"
    alias_dir.mkdir()
    save_file(
        {"q.weight": torch.ones(2, 4), "k.weight": torch.ones(2, 4)},
        alias_dir / "model.safetensors",
    )
    alias_target = SGLangWeightTarget(
        lambda m, t: None,
        checkpoint_dir=alias_dir,
        target_module="transformer",
        name_mapper=lambda n: n,
    )
    with pytest.raises(ValueError, match="Overlapping fused patch slices"):
        alias_target.bind_patch_model(_AliasedShard())


@pytest.mark.parametrize("backend", ["sglang", "huggingface"])
def test_embodied_actor_sync_version(backend):
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

    actor = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
    actor.cfg = OmegaConf.create(
        {"actor": {}, "rollout": {"model": {"model_type": "cosmos3"}}}
    )
    actor.enable_offload = False
    actor.rollout_backend = backend
    actor.version = 18
    actor.get_rollout_state_dict = lambda: {"omni.net.weight": torch.ones(2, 2)}
    sync = inspect.unwrap(EmbodiedFSDPActor.sync_model_to_rollout)

    with pytest.raises(TypeError):
        asyncio.run(sync(actor))

    if backend == "sglang":
        transport = _WeightBucketTransport()
        actor._rollout_group_name = "RolloutGroup"
        actor._sglang_weight_targets = [(0, 0)]
        actor.send_hf_weights = transport.send_hf_weights
        actor.weight_syncer = None
        asyncio.run(sync(actor, publication_version=3))
        loaded = {}
        assert receive_hf_weights(transport, "ActorGroup", 0, loaded.update) == 3
        torch.testing.assert_close(loaded["omni.net.weight"], torch.ones(2, 2))
        actor._sglang_patch_keys = ["weight"]
        actor._sglang_patch_shapes = {"weight": (2, 2)}

    actor.weight_syncer = SimpleNamespace(
        sender_initialized=lambda: True, sync=AsyncMock()
    )
    asyncio.run(sync(actor, publication_version=3))
    assert actor.weight_syncer.sync.await_args.kwargs["policy_step"] == 18
    assert actor.weight_syncer.sync.await_args.kwargs["version"] == 3
    assert actor.version == 18


def test_iql_weight_sync_uses_global_step():
    from rlinf.workers.actor.fsdp_iql_policy_worker import EmbodiedIQLFSDPPolicy

    actor = EmbodiedIQLFSDPPolicy.__new__(EmbodiedIQLFSDPPolicy)
    actor.version = 0
    actor.set_global_step(37)
    actor.enable_offload = False
    actor._use_fsdp_wrap = False
    actor.model = torch.nn.Linear(2, 1, bias=False)
    actor._is_weight_sender = True
    actor._group_name = "actor"
    actor._rollout_group_name = "rollout"
    actor._rollout_all_ranks = [0]
    actor._sync_weight_comm_options = None
    actor.param_names_need_sync = ["weight"]
    actor.weight_syncer = BucketWeightSyncer(128, None, "cpu")
    transport = _InMemoryTransport()
    actor.broadcast = lambda data, **kwargs: SimpleNamespace(
        async_wait=lambda: transport.send(data)
    )

    sync = inspect.unwrap(EmbodiedIQLFSDPPolicy.sync_model_to_rollout)
    asyncio.run(sync(actor, publication_version=4))
    receiver = BucketWeightSyncer(128, None, "cpu")
    model = torch.nn.Linear(2, 1, bias=False)
    assert asyncio.run(receiver.apply(model, transport.recv)) == 4
    assert receiver.last_policy_step == 37
    torch.testing.assert_close(model.weight, actor.model.weight)


def test_bucket_weight_sync_preserves_policy_step_on_failure():
    receiver = BucketWeightSyncer(128, None, "cpu")
    model = torch.nn.Linear(2, 1, bias=False)

    async def apply(step, weight):
        async def recv():
            return {
                "total_buckets": torch.tensor(1),
                "syncer_version": torch.tensor(step + 1),
                "syncer_policy_step": torch.tensor(step),
                "weight": weight,
            }

        return await receiver.apply(model, recv)

    with pytest.raises(RuntimeError):
        asyncio.run(apply(9, torch.ones(2, 3)))
    with pytest.raises(RuntimeError, match="unavailable before apply"):
        _ = receiver.last_policy_step
    asyncio.run(apply(10, torch.ones(1, 2)))
    with pytest.raises(RuntimeError):
        asyncio.run(apply(11, torch.ones(2, 3)))
    assert receiver.last_policy_step == 10
    asyncio.run(apply(12, torch.zeros(1, 2)))
    assert receiver.last_policy_step == 12


def test_weight_syncer_transports_version_and_policy_step_independently():
    sender_model = _make_model("cpu")
    receiver_model = _make_model("cpu")
    transport = _InMemoryTransport()

    bucket_sender = BucketWeightSyncer(
        bucket_size=1024, bucket_dtype=None, bucket_device="cpu"
    )
    bucket_receiver = BucketWeightSyncer(
        bucket_size=1024, bucket_dtype=None, bucket_device="cpu"
    )

    async def _run_bucket() -> None:
        await bucket_sender.init_sender(
            sender_model.state_dict(),
            _get_param_names_need_sync(sender_model),
            transport.send,
        )
        await bucket_receiver.init_receiver(receiver_model.state_dict(), transport.recv)
        with pytest.raises(RuntimeError, match="unavailable before apply"):
            _ = bucket_receiver.last_policy_step
        await bucket_sender.sync(
            sender_model.state_dict(), transport.send, policy_step=103, version=2
        )
        assert await bucket_receiver.apply(receiver_model, transport.recv) == 2
        assert bucket_receiver.last_policy_step == 103

    asyncio.run(_run_bucket())

    patch_receiver = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=False,
        compression_algorithm="none",
    )
    duplex = _InMemoryDuplexTransport()
    patch_model = _make_model("cpu")

    async def _run_patch() -> None:
        await patch_receiver.init_receiver(
            patch_model.state_dict(),
            duplex.receiver_recv,
            duplex.receiver_send,
        )
        _ = await duplex.sender_recv()

        empty_patch = EmptyWeightPatch(
            policy_step=torch.tensor(42, dtype=torch.int64),
            version=torch.tensor(5, dtype=torch.int64),
        )
        assert len(empty_patch.tensors()) == 2
        await duplex.sender_send(empty_patch.to("cpu"))
        assert await patch_receiver.apply(patch_model, duplex.receiver_recv) == 5
        assert patch_receiver.last_policy_step == 42

        weight_patch = WeightPatch(
            policy_step=torch.tensor(55, dtype=torch.int64),
            version=torch.tensor(6, dtype=torch.int64),
            ordinals=torch.tensor(
                [patch_receiver.ordered_keys.index("linear.weight")], dtype=torch.int32
            ),
            nnz_per_tensor=torch.tensor([1], dtype=torch.int32),
            rows=torch.tensor([0], dtype=torch.int64),
            cols=torch.tensor([0], dtype=torch.int64),
            values=torch.tensor([9.5], dtype=torch.float32).view(torch.uint8),
        )
        invalid_patch = copy.deepcopy(weight_patch)
        invalid_patch.nnz_per_tensor[0] = 2
        await duplex.sender_send(invalid_patch)
        with pytest.raises(AssertionError, match="Patch payload size"):
            await patch_receiver.apply(patch_model, duplex.receiver_recv)
        assert patch_receiver.last_policy_step == 42

        assert len(weight_patch.tensors()) == 7
        await duplex.sender_send(weight_patch.to("cpu"))
        assert await patch_receiver.apply(patch_model, duplex.receiver_recv) == 6
        assert patch_receiver.last_policy_step == 55
        assert float(patch_model.linear.weight[0, 0].item()) == pytest.approx(9.5)

    asyncio.run(_run_patch())


def test_rollout_decouples_publication_version_from_policy_step_and_staleness():
    from rlinf.workers.actor.fsdp_prefix_off_policy_worker import (
        PrefixOffPolicyRuntime,
    )
    from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    # Off-policy schedules expose update_step via policy_step without polluting version.
    prefix_actor = object.__new__(PrefixOffPolicyRuntime)
    prefix_actor.version = 4
    prefix_actor.update_step = 37
    prefix_actor.update_schedule = SimpleNamespace(
        rollout_version=lambda *, model_version, update_step: update_step
    )
    assert prefix_actor.get_rollout_policy_step() == 37

    rlt_actor = object.__new__(RLTACLossMixin)
    rlt_actor.version = 4
    rlt_actor.update_step = 29
    rlt_actor.use_rlt_schedule = True
    assert rlt_actor.get_rollout_policy_step() == 29

    # Async rollout worker tracks publication version (1, 2) independently of
    # resumed/coalesced policy_step (100 -> 103) for capacity and PolicyOutput.
    steps_seen: list[int] = []
    worker = object.__new__(AsyncMultiStepRolloutWorker)
    worker.actor_group_name = "ActorGroup"
    worker.actor_weight_src_rank = 0
    worker._group_name = "RolloutGroup"
    worker._weight_sync_rollout_ranks = [0]
    worker._weight_sync_is_sender = False
    worker._sync_weight_comm_options = None
    worker.gc_after_weight_sync = False
    worker.prefix_runtime = None
    worker.rlt_feature_model = None
    worker.collect_prev_infos = True
    worker.enable_dagger = False
    worker.model_cfg = SimpleNamespace(num_action_chunks=1)
    worker.global_step = 100
    worker.finished_episodes = None
    worker.train_trajectories_per_step = 4
    worker.staleness_threshold = 1
    worker.hf_model = SimpleNamespace(
        set_global_step=lambda step: steps_seen.append(step)
    )

    syncs = iter([(1, 100), (2, 103)])

    class _FakeSyncer:
        last_policy_step: int | None = None

        def receiver_initialized(self) -> bool:
            return True

        async def apply(self, model, recv) -> int:
            del model, recv
            version, policy_step = next(syncs)
            self.last_policy_step = policy_step
            return version

    worker.weight_syncer = _FakeSyncer()
    sync_fn = inspect.unwrap(MultiStepRolloutWorker.sync_model_from_actor)

    async def _run() -> None:
        assert await sync_fn(worker) == 1
        assert worker.version == 1
        assert worker.policy_step == 100
        assert worker.finished_episodes == 400
        assert steps_seen == [100]

        policy_result = {
            "prev_logprobs": torch.zeros(1, 1),
            "prev_values": torch.zeros(1, 1),
            "forward_inputs": {},
        }

        # At resumed policy_step=100, staleness_threshold=1 gives capacity for 2 steps.
        worker.finished_episodes = 404
        await asyncio.wait_for(worker.wait_if_stale(), timeout=1.0)
        assert (
            float(
                worker._build_policy_output(
                    torch.zeros(1, 1), policy_result
                ).versions.item()
            )
            == 100.0
        )

        # A coalesced sync publishes version=2 carrying policy_step=103.
        assert await sync_fn(worker) == 2
        assert worker.version == 2
        assert worker.policy_step == 103
        assert steps_seen == [100, 103]
        worker.finished_episodes = 416
        await asyncio.wait_for(worker.wait_if_stale(), timeout=1.0)
        assert (
            float(
                worker._build_policy_output(
                    torch.zeros(1, 1), policy_result
                ).versions.item()
            )
            == 103.0
        )

    asyncio.run(_run())


def test_prepare_sglang_patch_state_reshapes_promoted_scalars():
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

    actor = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
    actor._sglang_patch_keys = ["scale", "weight"]
    actor._sglang_patch_shapes = {"scale": (), "weight": (2, 2)}
    prepared = actor._prepare_sglang_patch_state(
        {"scale": torch.tensor([3.0]), "weight": torch.ones(2, 2)}
    )
    assert prepared["scale"].shape == ()
    assert prepared["scale"].item() == 3.0
    assert prepared["weight"].shape == (2, 2)


def test_sglang_server_process_health_uses_control_url():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from types import SimpleNamespace

    from rlinf.workers.rollout.sglang import process as process_mod

    seen_requests: list[tuple[str, str]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen_requests.append((self.client_address[0], self.path))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        proc = process_mod.SGLangServerProcess(
            server_args_kwargs={},
            acquire_free_port=lambda *_: 0,
            server_type="embodied",
            bind_host="127.0.0.1",
            advertise_host="10.0.0.5",
            apply_rlinf_patch=False,
        )
        proc._server_proc = SimpleNamespace(is_alive=lambda: True)
        proc._server_port = server.server_port
        assert proc.get_control_url() == f"http://127.0.0.1:{server.server_port}"
        assert proc.is_healthy()
        assert seen_requests == [("127.0.0.1", "/health")]
    finally:
        server.shutdown()
        server.server_close()


def test_validate_embodied_sglang_weight_sync_cfg():
    from rlinf.config import validate_embodied_sglang_weight_sync_cfg

    valid_cfg = OmegaConf.create(
        {
            "rollout": {
                "rollout_backend": "sglang",
                "sglang": {"server": {"tp_size": 1}},
            },
            "weight_syncer": {
                "type": "patch",
                "patch": {"init_sync": {"enabled": True, "prefixes": None}},
            },
        }
    )
    validate_embodied_sglang_weight_sync_cfg(valid_cfg)

    bad_tp = OmegaConf.merge(
        valid_cfg, {"rollout": {"sglang": {"server": {"tp_size": 2}}}}
    )
    with pytest.raises(ValueError, match="tp_size=1"):
        validate_embodied_sglang_weight_sync_cfg(bad_tp)

    bad_quant = OmegaConf.merge(
        valid_cfg, {"rollout": {"sglang": {"server": {"quantization": "fp8"}}}}
    )
    with pytest.raises(ValueError, match="unquantized"):
        validate_embodied_sglang_weight_sync_cfg(bad_quant)


def test_sglang_server_sync_forwards_pause_mode():
    from types import SimpleNamespace

    pytest.importorskip("sglang.srt.managers.io_struct")
    from rlinf.workers.rollout.sglang.backends import SGLangServerBackend

    backend = SGLangServerBackend(
        {}, None, acquire_free_port=None, log_info=None, log_error=None
    )
    client = SimpleNamespace(
        async_sync_hf_weight=AsyncMock(return_value={"version": 7})
    )
    backend._client = client
    assert asyncio.run(backend.sync_weights(pause_mode="retract")) == {"version": 7}
    assert client.async_sync_hf_weight.call_args.kwargs["obj"].pause_mode == "retract"


@pytest.mark.parametrize("pause_mode", [None, "in_place", "retract"])
def test_sglang_srt_sync_waits_before_load_and_handles_cache(monkeypatch, pause_mode):
    from types import SimpleNamespace

    pytest.importorskip("sglang.srt.managers.scheduler")
    from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightInput
    from rlinf.hybrid_engines.sglang.common.sgl_scheduler import Scheduler
    from rlinf.utils.placement import RolloutSyncMode

    events = []
    model = torch.nn.Linear(2, 2, bias=False)
    weights = torch.full_like(model.weight, 3)

    def load_weights(named_weights):
        events.append("load")
        model.load_state_dict(dict(named_weights))

    def recv(**kwargs):
        assert kwargs == {"src_group_name": "ActorGroup", "src_rank": 0}
        events.append("receive")
        return {"weight": weights}

    def flush_cache():
        assert scheduler.waiting_queue == []
        events.append("flush")
        return True

    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(synchronize=lambda: events.append("synchronize")),
    )
    model.load_weights = load_weights
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.weight_reload = "sync"
    scheduler.cfg = OmegaConf.create({"rollout": {"enforce_eager": False}})
    scheduler.is_weight_offloaded = False
    scheduler.weight_norm_dict = None
    scheduler._draft_model = None
    scheduler._sync_draft_model = None
    scheduler.rollout_sync_mode = RolloutSyncMode.DISAGGREGATED
    scheduler._rlinf_worker = SimpleNamespace(recv=recv)
    scheduler._actor_group_name = "ActorGroup"
    scheduler.actor_weight_rank = 0
    scheduler.tp_worker = SimpleNamespace(
        worker=SimpleNamespace(model_runner=SimpleNamespace(model=model))
    )
    scheduler.running_batch = SimpleNamespace(is_empty=lambda: True)
    scheduler.model_config = SimpleNamespace(is_multimodal=False)
    scheduler.chunked_req = None
    scheduler.enable_overlap = True
    scheduler.result_queue = []
    waiting_queue = [object()] if pause_mode in ("retract", "in_place") else []
    scheduler.waiting_queue = waiting_queue
    scheduler.flush_cache = flush_cache

    scheduler.sync_hf_weight(SyncHFWeightInput(pause_mode=pause_mode))

    expected = ["synchronize", "receive", "load"]
    if pause_mode != "in_place":
        expected.append("flush")
    assert events == expected
    assert scheduler.waiting_queue is waiting_queue
    torch.testing.assert_close(model.weight, weights)


@pytest.mark.parametrize(
    "installed_version,server_type,apply_rlinf_patch,error",
    [
        (None, "srt", True, "sglang is not installed"),
        ("0.5.5", "srt", True, "requires sglang > 0.5.5"),
        ("0.5.6", "srt", True, None),
        ("0.5.5", "srt", False, None),
        ("0.5.5", "embodied", False, None),
    ],
)
def test_sglang_server_patch_version_checked_before_launch(
    monkeypatch, installed_version, server_type, apply_rlinf_patch, error
):
    import importlib.metadata

    from rlinf.workers.rollout.sglang.process import SGLangServerProcess

    def version(package):
        assert package == "sglang"
        if installed_version is None:
            raise importlib.metadata.PackageNotFoundError(package)
        return installed_version

    monkeypatch.setattr(importlib.metadata, "version", version)
    kwargs = {
        "server_args_kwargs": {},
        "acquire_free_port": None,
        "server_type": server_type,
        "apply_rlinf_patch": apply_rlinf_patch,
    }
    if error is None:
        SGLangServerProcess(**kwargs)
    else:
        with pytest.raises((RuntimeError, AssertionError), match=error):
            SGLangServerProcess(**kwargs)


@pytest.mark.parametrize("has_hooks", [False, True])
def test_embodied_sglang_patch_hooks_checked_before_launch(monkeypatch, has_hooks):
    launch_mod = _ensure_embodied_sglang_stubs(monkeypatch).launch_mod
    from rlinf.workers.rollout.sglang.process import SGLangServerProcess

    def fake_dispatch_with_hooks(
        server_args, *, run_scheduler_process_func=None, app_factory=None
    ):
        del server_args, run_scheduler_process_func, app_factory

    def fake_dispatch_without_hooks(server_args):
        del server_args

    monkeypatch.setattr(
        launch_mod,
        "dispatch_launch",
        fake_dispatch_with_hooks if has_hooks else fake_dispatch_without_hooks,
    )
    kwargs = {
        "server_args_kwargs": {},
        "acquire_free_port": None,
        "server_type": "embodied",
        "apply_rlinf_patch": True,
    }
    if has_hooks:
        SGLangServerProcess(**kwargs)
    else:
        with pytest.raises(RuntimeError, match="dispatch_launch"):
            SGLangServerProcess(**kwargs)


def test_sglang_router_verify_routes_and_embodied_paths():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from rlinf.models.embodiment.sglang_adapter import (
        EndpointSpec,
        SGLangEmbodiedAdapter,
    )
    from rlinf.workers.rollout.session_server.embodied_entry import EmbodiedEntry
    from rlinf.workers.rollout.session_server.server_worker import SessionServerWorker
    from rlinf.workers.rollout.sglang.launcher import attach_workers_to_router
    from rlinf.workers.rollout.sglang.router_worker import SGLangRouterWorker

    registered_routes = {"/v1/actions/generations", "/rollout/generate"}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            code = 405 if self.path in registered_routes else 404
            self.send_response(code)
            self.end_headers()

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        router = SGLangRouterWorker.__new__(SGLangRouterWorker)
        router._proc = None
        router._http_client = None
        router._router_url = f"http://127.0.0.1:{server.server_port}"
        try:
            router.verify_routes(["/v1/actions/generations", "/rollout/generate"])

            with pytest.raises(RuntimeError, match=r"/missing_route.*HTTP 404"):
                router.verify_routes(["/v1/actions/generations", "/missing_route"])
        finally:
            router.stop()
    finally:
        server.shutdown()
        server.server_close()

    class _DualModeAdapter(SGLangEmbodiedAdapter):
        supports_training = True
        eval_endpoint = EndpointSpec("/v1/actions/generations")
        train_endpoint = EndpointSpec("/rollout/generate")

    worker = SessionServerWorker.__new__(SessionServerWorker)
    worker._embodied_entry = EmbodiedEntry(
        OmegaConf.create({"rollout": {}}),
        rank=0,
        select_backend_client=lambda idx=None: None,
        backend_client_count=lambda: 0,
        has_router=lambda: False,
        get_min_loaded_version=lambda: None,
        record_forward=lambda elapsed, count=1: None,
        only_eval=True,
        adapter=_DualModeAdapter(),
    )
    assert worker.get_required_router_paths() == ["/v1/actions/generations"]
    worker._embodied_entry._only_eval = False
    assert worker.get_required_router_paths() == [
        "/v1/actions/generations",
        "/rollout/generate",
    ]

    events: list[tuple] = []

    class _Done:
        def __init__(self, value=None):
            self._value = value

        def wait(self):
            return self._value

    class _FakeRouterGroup:
        def init_router(self):
            events.append(("init_router",))
            return _Done()

        def verify_routes(self, paths):
            events.append(("verify_routes", list(paths)))
            raise RuntimeError("missing embodied route")

        def register_server(self, url):
            events.append(("register_server", url))
            return _Done()

    class _FakeWorkerGroup:
        def get_server_url(self):
            events.append(("get_server_url",))
            return _Done(["http://127.0.0.1:9000"])

    with pytest.raises(RuntimeError, match="missing embodied route"):
        attach_workers_to_router(
            _FakeRouterGroup(),
            _FakeWorkerGroup(),
            init_router=True,
            required_routes=["/v1/actions/generations"],
        )
    assert events == [
        ("init_router",),
        ("verify_routes", ["/v1/actions/generations"]),
    ]


@pytest.mark.parametrize("operation", ["release", "resume"])
@pytest.mark.parametrize("fail", [False, True])
def test_embodied_offload_tracks_completed_moves_and_blocks_generation(
    monkeypatch, operation, fail
):
    from types import SimpleNamespace

    _ensure_embodied_sglang_stubs(monkeypatch)
    from rlinf.hybrid_engines.sglang.common.embodied_scheduler import Scheduler

    class MovableModule(torch.nn.Module):
        # Meta tensors exercise device migration without requiring an accelerator.
        def __init__(self, fail=False):
            super().__init__()
            self.register_buffer("weight", torch.empty(2, device="meta"))
            self.fail = fail

        def to(self, device):
            self.to_empty(device=device)
            if self.fail:
                raise RuntimeError("partial device move failed")
            return self

    sync_calls = []
    empty_cache_calls = []
    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(
            current_stream=lambda: SimpleNamespace(
                synchronize=lambda: sync_calls.append("sync")
            ),
            empty_cache=lambda: empty_cache_calls.append("cache"),
        ),
    )
    first, second = MovableModule(), MovableModule()
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.worker = SimpleNamespace(
        pipeline=SimpleNamespace(modules={"first": first, "second": second})
    )
    scheduler._rlinf_worker = object()
    scheduler._offloaded_modules = {}
    scheduler._is_offloaded = False
    scheduler._weights_ready = True
    scheduler._sync_failed = False
    if operation == "resume":
        scheduler.release_memory_occupation()
        assert first.weight.device.type == second.weight.device.type == "cpu"
    sync_calls.clear()
    empty_cache_calls.clear()
    second.fail = fail
    move = (
        scheduler.release_memory_occupation
        if operation == "release"
        else scheduler.resume_memory_occupation
    )
    if fail:
        with pytest.raises(RuntimeError, match="partial device move failed"):
            move()
        expected = {"first"} if operation == "release" else {"second"}
        assert set(scheduler._offloaded_modules) == expected
        assert scheduler._is_offloaded
        assert scheduler._sync_failed and not scheduler._weights_ready
        assert sync_calls == ["sync"]
        assert empty_cache_calls == (["cache"] if operation == "release" else [])
        with pytest.raises(
            RuntimeError, match="Serving weights are unavailable; restart the server"
        ):
            scheduler._handle_generation([])
        with pytest.raises(RuntimeError, match="Restart the server"):
            scheduler.sync_hf_weight([])
        with pytest.raises(RuntimeError, match="Restart the server"):
            scheduler.release_memory_occupation()
        with pytest.raises(RuntimeError, match="Restart the server"):
            scheduler.resume_memory_occupation()
    else:
        move()
        expected = {"first", "second"} if operation == "release" else set()
        assert set(scheduler._offloaded_modules) == expected
        assert scheduler._is_offloaded == bool(expected)
        assert scheduler._weights_ready and not scheduler._sync_failed
        if operation == "release":
            with pytest.raises(RuntimeError, match="Serving weights are offloaded"):
                scheduler._handle_generation([])
            scheduler.resume_memory_occupation()
            with pytest.raises(ValueError, match="Unknown embodied offload tag"):
                scheduler.release_memory_occupation(tags=["missing"])
            with pytest.raises(ValueError, match="non-empty"):
                scheduler.release_memory_occupation(tags=[])
            with pytest.raises(ValueError, match="Unknown embodied offload tag"):
                scheduler.resume_memory_occupation(tags=["missing"])
            with pytest.raises(ValueError, match="non-empty"):
                scheduler.resume_memory_occupation(tags=[])
            scheduler.release_memory_occupation(tags=["first"])
            with pytest.raises(ValueError, match="Unknown embodied offload tag"):
                scheduler.resume_memory_occupation(tags=["missing"])
            with pytest.raises(ValueError, match="non-empty"):
                scheduler.resume_memory_occupation(tags=[])
            scheduler.resume_memory_occupation(tags=["first"])
            assert scheduler._weights_ready and not scheduler._sync_failed
        assert not scheduler._is_offloaded
        assert first.weight.device.type == second.weight.device.type == "meta"


@pytest.mark.parametrize(
    ("server_type", "session_enabled", "expose_to_router", "expected_bind"),
    [
        ("embodied", False, False, "127.0.0.1"),
        ("embodied", True, False, "127.0.0.1"),
        ("embodied", True, True, "0.0.0.0"),
        ("srt", True, False, "0.0.0.0"),
    ],
)
def test_embodied_sglang_backend_sets_keep_alive_for_router(
    monkeypatch, server_type, session_enabled, expose_to_router, expected_bind
):
    from types import SimpleNamespace

    from rlinf.workers.rollout.sglang import backends as backends_mod

    captured: dict = {}

    class _FakeProcess:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def start(self):
            return None

    monkeypatch.setattr(backends_mod, "SGLangServerProcess", _FakeProcess)
    monkeypatch.delenv("REQUEST_TIMEOUT", raising=False)
    monkeypatch.delenv("SGLANG_MM_AVOID_RETOKENIZE", raising=False)

    cfg = OmegaConf.create(
        {
            "session_server": {
                "enable": session_enabled,
                "engine_keep_alive_s": 120,
            }
        }
    )
    backend = backends_mod.SGLangServerBackend(
        {},
        SimpleNamespace(cfg=cfg),
        acquire_free_port=lambda: 30000,
        log_info=lambda msg: None,
        log_error=lambda msg: None,
        server_type=server_type,
        expose_to_router=expose_to_router,
        apply_rlinf_patch=False,
    )
    monkeypatch.setattr(backend, "_initialize_entry_frontend", AsyncMock())

    asyncio.run(backend.initialize())

    if session_enabled:
        expected = {"SGLANG_TIMEOUT_KEEP_ALIVE": "120"}
        if server_type == "srt":
            expected["REQUEST_TIMEOUT"] = "30"
            expected["SGLANG_MM_AVOID_RETOKENIZE"] = "1"
    else:
        expected = None
    assert captured["extra_env"] == expected
    assert captured["bind_host"] == expected_bind
    expected_adv = None if expected_bind == "0.0.0.0" else "127.0.0.1"
    assert captured["advertise_host"] == expected_adv


def test_embodied_keep_alive_env_forwards_to_uvicorn_config(monkeypatch):
    uvicorn = pytest.importorskip("uvicorn")

    from rlinf.workers.rollout.sglang.process import (
        _apply_embodied_keep_alive_from_env,
    )

    def _fake_run(self):
        self.started = True
        captured.append(self.config.timeout_keep_alive)

    captured: list[int] = []
    monkeypatch.setenv("SGLANG_TIMEOUT_KEEP_ALIVE", "120")
    monkeypatch.setattr(uvicorn, "run", uvicorn.run)
    monkeypatch.setattr(uvicorn.Server, "run", _fake_run)

    _apply_embodied_keep_alive_from_env()
    uvicorn.run(lambda scope, receive, send: None, host="127.0.0.1", port=0)
    uvicorn.run(
        lambda scope, receive, send: None,
        host="127.0.0.1",
        port=0,
        timeout_keep_alive=45,
    )

    assert captured == [120, 45]

    # Non-integer env values are ignored safely without raising.
    monkeypatch.setenv("SGLANG_TIMEOUT_KEEP_ALIVE", "not-an-int")
    _apply_embodied_keep_alive_from_env()


def test_embodied_sglang_process_reports_child_error_and_closes_ready_pipe(monkeypatch):
    import sys
    from types import ModuleType

    from rlinf.workers.rollout.sglang import process as proc_mod

    sent: list[str] = []

    class _FakePipe:
        def __init__(self):
            self.closed = False

        def send(self, value: str) -> None:
            sent.append(value)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(proc_mod.os, "setpgrp", lambda: None)

    class _NoopThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            return None

    monkeypatch.setattr(proc_mod.threading, "Thread", _NoopThread)

    def _boom(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("embodied launch failed")

    fake_launch = ModuleType("sglang.multimodal_gen.runtime.launch_server")
    fake_launch.dispatch_launch = _boom
    fake_server_args = ModuleType("sglang.multimodal_gen.runtime.server_args")

    class _FakeServerArgs:
        @classmethod
        def from_kwargs(cls, **kwargs):
            inst = cls()
            for k, v in kwargs.items():
                setattr(inst, k, v)
            return inst

    fake_server_args.ServerArgs = _FakeServerArgs
    fake_server_args.set_global_server_args = lambda args: None

    monkeypatch.setitem(sys.modules, "sglang", ModuleType("sglang"))
    monkeypatch.setitem(
        sys.modules, "sglang.multimodal_gen", ModuleType("sglang.multimodal_gen")
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.multimodal_gen.runtime",
        ModuleType("sglang.multimodal_gen.runtime"),
    )
    monkeypatch.setitem(
        sys.modules, "sglang.multimodal_gen.runtime.launch_server", fake_launch
    )
    monkeypatch.setitem(
        sys.modules, "sglang.multimodal_gen.runtime.server_args", fake_server_args
    )

    pipe = _FakePipe()
    with pytest.raises(RuntimeError, match="embodied launch failed"):
        proc_mod._run_sglang_server(
            "embodied",
            {"scheduler_ports": [30001]},
            30002,
            pipe,
            apply_rlinf_patch=False,
            parent_pid=12345,
        )
    assert sent == ["RuntimeError('embodied launch failed')"]

    # terminate() closes and clears _ready_pipe even when _server_proc is None.
    sp = proc_mod.SGLangServerProcess(
        server_args_kwargs={},
        acquire_free_port=lambda max_port_num=None: 30000,
        server_type="embodied",
        apply_rlinf_patch=False,
    )
    sp._ready_pipe = pipe
    sp.terminate()
    assert pipe.closed is True
    assert sp._ready_pipe is None

    # async_shutdown terminates subprocess even when HTTP client aclose raises.
    from rlinf.workers.rollout.sglang.backends import SGLangServerBackend

    terminated: list[str] = []

    class _FailingClient:
        async def aclose(self):
            raise RuntimeError("close failed")

    class _RecordingProc:
        def terminate(self):
            terminated.append("terminated")

    backend = SGLangServerBackend.__new__(SGLangServerBackend)
    backend._client = _FailingClient()
    backend._process = _RecordingProc()
    with pytest.raises(RuntimeError, match="close failed"):
        asyncio.run(backend.async_shutdown())
    assert terminated == ["terminated"]
    assert backend._process is None

    # SGLangServerProcess.start closes both pipe ends when proc.start() fails.
    import rlinf.workers.rollout.sglang.process as proc_mod

    closed_pipes: list[str] = []

    class _PipeEnd:
        def __init__(self, name: str):
            self.name = name

        def close(self):
            closed_pipes.append(self.name)

    class _FailingProc:
        def start(self):
            raise OSError("spawn failed")

    class _FakeCtx:
        def Pipe(self, duplex=False):
            del duplex
            return _PipeEnd("parent"), _PipeEnd("child")

        def Process(self, *args, **kwargs):
            del args, kwargs
            return _FailingProc()

    import contextlib

    from packaging.version import parse as parse_version

    import rlinf.workers.rollout.sglang as sglang_pkg

    monkeypatch.setattr(sglang_pkg, "package_version", parse_version("0.5.19"))
    monkeypatch.setattr(proc_mod.mp, "get_context", lambda method: _FakeCtx())
    monkeypatch.setattr(proc_mod, "_pin_bundled_cudart", contextlib.nullcontext)
    monkeypatch.setattr(
        proc_mod,
        "_assert_embodied_sglang_supports_rlinf_patch",
        lambda: None,
    )
    failing_sp = proc_mod.SGLangServerProcess(
        server_args_kwargs={"model_path": "/tmp/m", "num_gpus": 1},
        acquire_free_port=lambda max_port_num=None: 30001,
        server_type="embodied",
        apply_rlinf_patch=False,
    )
    with pytest.raises(OSError, match="spawn failed"):
        failing_sp.start()
    assert set(closed_pipes) == {"parent", "child"}
    assert failing_sp._ready_pipe is None

    # SGLangEngineBackend.shutdown clears _engine and is idempotent.
    from rlinf.workers.rollout.sglang.backends import SGLangEngineBackend

    shutdown_calls: list[str] = []
    eng_backend = SGLangEngineBackend.__new__(SGLangEngineBackend)
    eng_backend._engine = SimpleNamespace(
        shutdown=lambda: shutdown_calls.append("shutdown")
    )
    eng_backend.shutdown()
    eng_backend.shutdown()
    assert shutdown_calls == ["shutdown"]
    assert eng_backend._engine is None


def test_sglang_worker_partial_tag_offload_and_non_entry_guard():
    import contextlib

    from rlinf.scheduler.hardware import AcceleratorType
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    calls: list[tuple[str, object]] = []
    offloaded_set: set[str] = set()

    class _TagBackend:
        def __init__(self):
            self.fail_offload = False
            self.fail_onload = False
            self.async_shutdown_called = False

        async def offload(self, tags=None):
            calls.append(("offload", tags))
            if self.fail_offload:
                raise RuntimeError("offload failed mid-way")
            if tags is None or "weights" in tags:
                offloaded_set.update({"transformer", "vae"})
            else:
                offloaded_set.update(tags)
            return {"offloaded": sorted(offloaded_set)}

        async def onload(self, tags=None):
            calls.append(("onload", tags))
            if self.fail_onload:
                raise RuntimeError("onload failed mid-way")
            if tags is None or "weights" in tags:
                resumed = sorted(offloaded_set)
                offloaded_set.clear()
            else:
                resumed = sorted(tag for tag in tags if tag in offloaded_set)
                offloaded_set.difference_update(tags)
            return {"resumed": resumed, "offloaded": sorted(offloaded_set)}

        async def sync_weights(self, pause_mode=None):
            calls.append(("sync_weights", pause_mode))
            return {"version": 9}

        async def async_shutdown(self):
            self.async_shutdown_called = True

    worker = SGLangWorker.__new__(SGLangWorker)
    worker._is_model_instance_entry = True
    worker._server_type = "srt"
    worker._cfg = OmegaConf.create({})
    backend = _TagBackend()
    worker._backend = backend
    worker._is_offloaded = False
    worker._fully_offloaded = False
    worker.enable_offload = False
    worker.weight_reload = "sync"
    worker._pause_mode = None
    worker._weight_version = 0
    worker._session_server_enabled = True
    worker._accelerator_type = AcceleratorType.NO_ACCEL
    worker._timer_metrics = {}
    worker.worker_timer = lambda *a, **k: contextlib.nullcontext()
    worker.log_warning = lambda msg: None

    async def _run():
        await worker.offload_model(tags=["transformer"])
        assert worker._is_offloaded is True and worker._fully_offloaded is False
        await worker.offload_model(tags=["vae"])
        await worker.offload_model()
        assert worker._is_offloaded is True and worker._fully_offloaded is True
        # Partial resume of an already-resident module keeps _fully_offloaded=True.
        await worker.reload_model(tags=["cpu_only"])
        assert worker._is_offloaded is True and worker._fully_offloaded is True
        # Full offload is still idempotent.
        await worker.offload_model()
        # Mid-reload failure clears _fully_offloaded so subsequent offload is not skipped.
        backend.fail_onload = True
        with pytest.raises(RuntimeError, match="onload failed mid-way"):
            await worker.reload_model()
        assert worker._is_offloaded is True and worker._fully_offloaded is False
        backend.fail_onload = False
        await worker.offload_model()
        assert worker._fully_offloaded is True
        await worker.reload_model(tags=["transformer"])
        assert worker._is_offloaded is True and worker._fully_offloaded is False
        await worker.reload_model(tags=["vae"])
        assert worker._is_offloaded is False and worker._fully_offloaded is False
        # Full reload is now idempotent.
        await worker.reload_model()

        # Mid-offload failure latches _is_offloaded=True and sync reloads even with enable_offload=False.
        backend.fail_offload = True
        with pytest.raises(RuntimeError, match="offload failed mid-way"):
            await worker.offload_model()
        assert worker._is_offloaded is True and worker._fully_offloaded is False
        backend.fail_offload = False
        assert await worker.sync_model_from_actor() == 9
        assert worker._is_offloaded is False

        # Non-entry ranks never invoke backend offload/onload.
        worker._is_model_instance_entry = False
        await worker.offload_model()
        worker._is_offloaded = True
        await worker.reload_model()

        # _shutdown_backend_quietly awaits async_shutdown and clears _backend.
        await worker._shutdown_backend_quietly()
        assert backend.async_shutdown_called is True
        assert worker._backend is None

    asyncio.run(_run())
    assert calls == [
        ("offload", ["transformer"]),
        ("offload", ["vae"]),
        ("offload", None),
        ("onload", ["cpu_only"]),
        ("onload", None),
        ("offload", None),
        ("onload", ["transformer"]),
        ("onload", ["vae"]),
        ("offload", None),
        ("onload", None),
        ("sync_weights", None),
    ]


def test_get_rollout_backend_worker_returns_sglang_worker_for_embodied():
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker
    from rlinf.workers.rollout.utils import get_rollout_backend_worker

    for task_type in ("embodied", "embodied_eval"):
        for serving_mode in (None, "embodied"):
            cfg = OmegaConf.create(
                {
                    "runner": {"task_type": task_type},
                    "rollout": {
                        "rollout_backend": "sglang",
                        "sglang": {"serving_mode": serving_mode},
                    },
                }
            )
            assert get_rollout_backend_worker(cfg) is SGLangWorker

    bad_cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied"},
            "rollout": {
                "rollout_backend": "sglang",
                "sglang": {"serving_mode": "worker_http"},
            },
        }
    )
    with pytest.raises(ValueError, match="serving_mode"):
        get_rollout_backend_worker(bad_cfg)


@pytest.mark.parametrize(
    "reply",
    [
        None,
        {"status": "ok"},
        {"version": None},
        {"version": True},
        {"version": 2.9},
        {"version": "2"},
    ],
)
def test_embodied_sglang_requires_fresh_integer_version(reply):
    from rlinf.runners.embodied_runner import EmbodiedRunner
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    worker = SGLangWorker.__new__(SGLangWorker)
    worker.weight_reload = "sync"
    worker._server_type = "embodied"
    worker._is_model_instance_entry = True
    worker._pause_mode = None
    worker._weight_version = 0
    worker._backend = SimpleNamespace(
        sync_weights=AsyncMock(side_effect=[{"version": 2}, reply, {"version": 3}])
    )
    sync = inspect.unwrap(SGLangWorker.sync_model_from_actor)

    runner = EmbodiedRunner.__new__(EmbodiedRunner)
    runner.publication_version = 0
    runner.actor = MagicMock()
    runner.session_server = MagicMock()
    runner.rollout = SimpleNamespace(
        worker_info_list=[0],
        sync_model_from_actor=lambda: SimpleNamespace(
            wait=lambda: [asyncio.run(sync(worker))]
        ),
    )

    # A mismatched first reply leaves the next expected version in the worker cache.
    with pytest.raises(RuntimeError, match="Expected weight version 1"):
        runner.update_rollout_weights()
    with pytest.raises(RuntimeError, match="integer weight version"):
        runner.update_rollout_weights()
    runner.session_server.set_loaded_versions.assert_not_called()
    assert worker._weight_version == 2

    runner.update_rollout_weights()
    runner.session_server.set_loaded_versions.assert_called_once_with({0: 3})


def test_sglang_worker_embodied_train_and_eval_lifecycle(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from test_placement import create_fake_cluster

    from rlinf.models.embodiment.sglang_adapter import (
        _SGLANG_ADAPTER_REGISTRY,
        SGLangEmbodiedAdapter,
        register_sglang_adapter,
    )
    from rlinf.scheduler import Worker, WorkerAddress
    from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil
    from rlinf.utils.placement import EmbodiedComponentPlacement
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    adapter_key = "test_unified_sglang_embodied"

    class _FakeAdapter(SGLangEmbodiedAdapter):
        supports_training = True
        supports_router = True

        def __init__(self, cfg, rank):
            raise AssertionError(
                "SGLangWorker control plane must not instantiate the data-plane adapter"
            )

        @classmethod
        def validate_training(cls, cfg) -> None:
            del cfg

    class _StatefulAdapter(_FakeAdapter):
        supports_router = False

    def _fake_worker_init(self, *args, **kwargs):
        del args, kwargs
        self._rank = 0
        self._accelerator_type = AcceleratorType.NV_GPU
        self._worker_address = WorkerAddress("RolloutGroup", [0])
        self._timer_metrics = {}
        self._logger = SimpleNamespace(
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        )
        self._stacklevel = 3

    monkeypatch.setattr(Worker, "__init__", _fake_worker_init)
    monkeypatch.setattr(
        AcceleratorUtil,
        "get_visible_devices",
        classmethod(lambda cls, acc_type: ["0", "1"]),
    )

    events: list[tuple] = []
    captured_backend_calls: list[dict] = []

    class _FakeBackend:
        def __init__(self, url: str):
            self.server_url = url

        async def initialize(self) -> None:
            events.append(("initialize",))

        async def offload(self, tags=None) -> None:
            events.append(("offload", tags))

        async def onload(self, tags=None) -> None:
            events.append(("onload", tags))

        async def sync_weights(self, pause_mode=None) -> dict:
            events.append(("sync_weights", pause_mode))
            return {"version": 7}

        async def async_shutdown(self) -> None:
            events.append(("shutdown",))

    def _fake_make_backend(backend_type, server_args, rlinf_ctx, **kwargs):
        captured_backend_calls.append(
            {
                "backend_type": backend_type,
                "server_args": dict(server_args),
                "weight_reload": rlinf_ctx.weight_reload,
                "model_instance_id": rlinf_ctx.model_instance_id,
                **kwargs,
            }
        )
        return _FakeBackend("http://127.0.0.1:31000")

    fake_backends_mod = ModuleType("rlinf.workers.rollout.sglang.backends")
    fake_backends_mod.make_backend = _fake_make_backend
    monkeypatch.setitem(
        sys.modules, "rlinf.workers.rollout.sglang.backends", fake_backends_mod
    )

    def _make_cfg(*, only_eval: bool, enable_offload: bool, launch_router: bool):
        return OmegaConf.create(
            {
                "cluster": {
                    "num_nodes": 1,
                    "node_groups": None,
                    "component_placement": {"actor,env,rollout": "0-1"},
                },
                "runner": {
                    "task_type": "embodied_eval" if only_eval else "embodied",
                    "only_eval": only_eval,
                    "ckpt_path": None,
                },
                "rollout": {
                    "rollout_backend": "sglang",
                    "enable_offload": enable_offload,
                    "enable_cuda_graph": False,
                    "model": {
                        "model_type": adapter_key,
                        "model_path": "/nonexistent/diffusers-model",
                    },
                    "router": {"enable": launch_router},
                    "sglang": {
                        "serving_mode": "embodied",
                        "launch_server": True,
                        "server": {"dp_size": 1, "tp_size": 2},
                    },
                },
            }
        )

    register_sglang_adapter(adapter_key, lambda: _FakeAdapter, force=True)
    try:
        # Training mode: placement is required, CUDA graph rejected, initial offload, auto-reload on sync.
        bad_graph_cfg = _make_cfg(
            only_eval=False, enable_offload=False, launch_router=False
        )
        with pytest.raises(TypeError):
            SGLangWorker(bad_graph_cfg)
        bad_graph_cfg.rollout.enable_cuda_graph = True
        with pytest.raises(ValueError, match="CUDA graphs disabled"):
            SGLangWorker(
                bad_graph_cfg,
                EmbodiedComponentPlacement(bad_graph_cfg, create_fake_cluster(1, 2)),
            )

        train_cfg = _make_cfg(only_eval=False, enable_offload=True, launch_router=False)
        train_worker = SGLangWorker(
            train_cfg,
            EmbodiedComponentPlacement(train_cfg, create_fake_cluster(1, 2)),
        )
        assert train_worker._server_type == "embodied"
        assert train_worker._tokenizer is None
        with pytest.raises(RuntimeError, match="Initialize the SGLang server"):
            train_worker.get_server_url()

        async def _run_train():
            await train_worker.init_worker()
            assert train_worker.get_server_url() == "http://127.0.0.1:31000"
            # Idempotent offload/reload.
            await train_worker.offload_model()
            await train_worker.reload_model()
            await train_worker.reload_model()
            await train_worker.offload_model()
            version = await train_worker.sync_model_from_actor()
            assert version == 7
            await train_worker.stop()
            with pytest.raises(RuntimeError, match="Initialize the SGLang server"):
                train_worker.get_server_url()

        asyncio.run(_run_train())
        assert captured_backend_calls[-1]["backend_type"] == "server"
        assert captured_backend_calls[-1]["server_type"] == "embodied"
        assert captured_backend_calls[-1]["server_args"]["num_gpus"] == 2
        assert captured_backend_calls[-1]["apply_rlinf_patch"] is True
        assert captured_backend_calls[-1]["weight_reload"] == "sync"
        assert events == [
            ("initialize",),
            ("offload", None),
            ("onload", None),
            ("offload", None),
            ("sync_weights", None),
            ("shutdown",),
        ]

        # Eval mode: no RLinf patch needed without ckpt_path/offload; sync rejected.
        eval_cfg = _make_cfg(only_eval=True, enable_offload=False, launch_router=False)
        eval_worker = SGLangWorker(
            eval_cfg,
            EmbodiedComponentPlacement(eval_cfg, create_fake_cluster(1, 2)),
        )
        assert eval_worker.weight_reload is None

        async def _run_eval():
            await eval_worker.init_worker()
            assert eval_worker.get_server_url() == "http://127.0.0.1:31000"
            with pytest.raises(RuntimeError, match="Standalone evaluation"):
                await eval_worker.sync_model_from_actor()
            await eval_worker.stop()

        asyncio.run(_run_eval())
        assert captured_backend_calls[-1]["apply_rlinf_patch"] is False
        assert captured_backend_calls[-1]["weight_reload"] is None

        # Router rejection when adapter maintains per-server session state.
        register_sglang_adapter(adapter_key, lambda: _StatefulAdapter, force=True)
        router_cfg = _make_cfg(only_eval=True, enable_offload=False, launch_router=True)
        router_worker = SGLangWorker(
            router_cfg,
            EmbodiedComponentPlacement(router_cfg, create_fake_cluster(1, 2)),
        )
        with pytest.raises(ValueError, match="rollout.router.enable=true"):
            asyncio.run(router_worker.init_worker())
    finally:
        _SGLANG_ADAPTER_REGISTRY.pop(adapter_key, None)


def _assert_tensor_bits_equal(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.detach().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().contiguous().reshape(-1).view(torch.uint8),
    )


@pytest.fixture
def sglang_args_worker(monkeypatch):
    native = pytest.importorskip("sglang.srt.server_args")
    from omegaconf import OmegaConf

    from rlinf.config import validate_megatron_cfg, validate_rollout_cfg
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    # ServerArgs initialization probes hardware and reads the checkpoint.
    monkeypatch.setattr(native.ServerArgs, "__post_init__", lambda self: None)

    def make(
        model_type="qwen3_5",
        training_backend="megatron",
        load_mtp=True,
        sglang_options=None,
        weight_reload="sync",
        is_collocated=True,
        is_auto=False,
    ):
        worker = object.__new__(SGLangWorker)
        worker._logger = logging.getLogger("sglang-args-test")
        worker._stacklevel = 1
        worker._rank = 1
        # The port-lock service normally lives in the scheduler process.
        worker._port_lock = SimpleNamespace(acquire=lambda port: True)
        worker._placement = SimpleNamespace(
            is_collocated=is_collocated,
            is_auto=is_auto,
        )
        worker.weight_reload = weight_reload
        worker._cfg = OmegaConf.create(
            {
                "actor": {
                    "training_backend": training_backend,
                    "model": {
                        "model_type": model_type,
                        "load_mtp": load_mtp,
                        "precision": "bf16",
                        "activation": "swiglu",
                        "normalization": "rmsnorm",
                    },
                    "megatron": {"mbridge": True, "use_hf_ckpt": True},
                    "optim": {},
                    "lr_sched": {},
                },
                "runner": {"resume_dir": None},
                "rollout": {
                    "model": {
                        "model_type": model_type,
                        "model_path": "/unused/checkpoint",
                        "precision": "bf16",
                    },
                    "sglang": sglang_options or {},
                    "enforce_eager": False,
                    "tensor_parallel_size": 4,
                    "return_logprobs": True,
                    "validate_weight": False,
                    "cuda_graph_max_bs": 8,
                    "max_running_requests": 8,
                },
            }
        )
        if training_backend == "megatron":
            pytest.importorskip("megatron.training")
            validate_megatron_cfg(worker._cfg.actor)
        if training_backend is None:
            del worker._cfg.actor
        worker._cfg_rollout = validate_rollout_cfg(
            worker._cfg.rollout, OmegaConf.create({}), worker._cfg.get("actor")
        )
        return worker

    return make


@pytest.fixture
def weight_sync_receiver(monkeypatch):
    native = pytest.importorskip("sglang.srt.managers.scheduler")
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    from rlinf.hybrid_engines.sglang.common.sgl_scheduler import Scheduler
    from rlinf.scheduler import Worker
    from rlinf.utils.placement import RolloutSyncMode

    def make(expected, buckets, *, multimodal=False, header=True):
        model = torch.nn.Module()
        for name, value in expected.items():
            model.register_parameter(name, torch.nn.Parameter(torch.zeros_like(value)))
        events, replies = [], []

        def load_weights(weights):
            for name, value in weights:
                if name.startswith("mtp."):
                    continue
                events.append(("load", name))
                default_weight_loader(model.get_parameter(name), value)

        model.load_weights = load_weights
        messages = []
        for index, bucket in enumerate(buckets):
            payload = dict(bucket)
            if index == 0 and header:
                payload["bucket_length"] = torch.tensor([len(buckets)])
            messages.append(payload)
        pending = iter(messages)

        def recv(*args, async_op=False, **kwargs):
            payload = next(pending)
            events.append(("recv", async_op))
            if async_op:
                return SimpleNamespace(wait=lambda: payload)
            return payload

        def flush_cache(self):
            events.append(("flush", tuple(self.waiting_queue)))
            return False

        scheduler = object.__new__(Scheduler)
        scheduler.tp_worker = SimpleNamespace(
            worker=SimpleNamespace(model_runner=SimpleNamespace(model=model))
        )
        scheduler._rlinf_worker = SimpleNamespace(
            recv=recv,
            send=lambda message, *args: replies.append(message),
            get_parent_rank=lambda: 0,
            log_info=lambda message: events.append(("info", message)),
        )
        scheduler._actor_group_name = "actor"
        scheduler.actor_weight_rank = 0
        scheduler.cfg = SimpleNamespace(rollout=SimpleNamespace(enforce_eager=False))
        scheduler.server_args = SimpleNamespace(speculative_algorithm=None)
        scheduler.model_config = SimpleNamespace(is_multimodal=multimodal)
        scheduler.rollout_sync_mode = RolloutSyncMode.DISAGGREGATED
        scheduler.weight_reload = "sync"
        scheduler.is_weight_offloaded = False
        scheduler.weight_norm_dict = None
        scheduler.running_batch = SimpleNamespace(reqs=[], is_empty=lambda: True)
        scheduler.waiting_queue = []
        scheduler.chunked_req = None
        scheduler.enable_overlap = False
        scheduler._draft_model = None
        scheduler._sync_draft_model = None
        scheduler._draft_shared_embed_head = (False, False)
        monkeypatch.setattr(native.Scheduler, "flush_cache", flush_cache)
        monkeypatch.setattr(
            Worker,
            "torch_platform",
            SimpleNamespace(synchronize=lambda: events.append(("sync", None))),
        )
        return scheduler, model, events, replies

    return make


def _inference_sync_model(config, model_type, iteration):
    """Construct CPU parameter trees using Megatron's actual stage ownership."""
    import zlib

    from megatron.core import parallel_state as ps
    from megatron.core.transformer.transformer_block import get_num_layers_to_build
    from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

    tp, rank = config.tensor_model_parallel_size, ps.get_tensor_model_parallel_rank()
    expert_tp, expert_rank = (
        ps.get_expert_tensor_parallel_world_size(),
        ps.get_expert_tensor_parallel_rank(),
    )
    prefix = "language_model." if model_type == "qwen3_5" else ""
    models = []
    for vp in range(config.virtual_pipeline_model_parallel_size or 1):
        offset = get_transformer_layer_offset(config, vp_stage=vp)
        count = get_num_layers_to_build(config, vp_stage=vp)
        entries = []
        for index in range(count):
            local = f"{prefix}decoder.layers.{index}."
            global_key = f"{prefix}decoder.layers.{offset + index}."
            entries.extend(
                [
                    (
                        local + "self_attention.linear_qkv.layer_norm_weight",
                        global_key + "norm",
                        (8,),
                        None,
                        None,
                        False,
                    ),
                    (
                        local + "mlp.linear_fc1.weight",
                        global_key + "fc1",
                        (32, 8),
                        0,
                        (16, 16),
                        False,
                    ),
                    (
                        local + "mlp.linear_fc2.weight",
                        global_key + "fc2",
                        (8, 16),
                        1,
                        None,
                        False,
                    ),
                ]
                if model_type != "deepseek_v3"
                else [
                    (
                        local + "input_layernorm.weight",
                        global_key + "norm",
                        (8,),
                        None,
                        None,
                        False,
                    ),
                    (
                        local + "mlp.linear_fc1.weight",
                        global_key + "fc1",
                        (32, 8),
                        0,
                        (16, 16),
                        False,
                    ),
                    (
                        local + "mlp.linear_fc2.weight",
                        global_key + "fc2",
                        (8, 16),
                        1,
                        None,
                        False,
                    ),
                ]
            )
            if model_type == "qwen3_5":
                if (offset + index) % 4 == 3:
                    entries.append(
                        (
                            local + "self_attention.linear_qkv.weight",
                            global_key + "qkv",
                            (48, 8),
                            0,
                            None,
                            False,
                        )
                    )
                else:
                    entries.extend(
                        [
                            (
                                local + "self_attention.in_proj.weight",
                                global_key + "in_proj",
                                (64, 8),
                                0,
                                (8, 8, 16, 16, 8, 8),
                                False,
                            ),
                            (
                                local + "self_attention.conv1d.weight",
                                global_key + "conv",
                                (32, 1, 4),
                                0,
                                (8, 8, 16),
                                False,
                            ),
                        ]
                    )
            if config.num_moe_experts:
                local_experts = (
                    config.num_moe_experts // ps.get_expert_model_parallel_world_size()
                )
                for expert in range(local_experts):
                    global_expert = (
                        ps.get_expert_model_parallel_rank() * local_experts + expert
                    )
                    entries.extend(
                        [
                            (
                                local + f"mlp.experts.linear_fc1.weight{expert}",
                                global_key + f"expert{global_expert}.fc1",
                                (32, 8),
                                0,
                                (16, 16),
                                True,
                            ),
                            (
                                local + f"mlp.experts.linear_fc2.weight{expert}",
                                global_key + f"expert{global_expert}.fc2",
                                (8, 16),
                                1,
                                None,
                                True,
                            ),
                        ]
                    )
        if ps.get_pipeline_model_parallel_rank() == 0 and vp == 0:
            entries.append(
                (
                    prefix + "embedding.word_embeddings.weight",
                    "embedding",
                    (32, 8),
                    0,
                    None,
                    False,
                )
            )
            if model_type == "qwen3_5":
                entries.extend(
                    [
                        (
                            "vision_model.pos_embed.weight",
                            "vision.pos",
                            (16, 8),
                            None,
                            None,
                            False,
                        ),
                        (
                            "vision_model.decoder.layers.0.mlp.linear_fc1.weight",
                            "vision.fc1",
                            (16, 8),
                            0,
                            None,
                            False,
                        ),
                        (
                            "vision_model.merger.linear_fc2.weight",
                            "vision.merger",
                            (8, 16),
                            1,
                            None,
                            False,
                        ),
                    ]
                )
        if (
            ps.get_pipeline_model_parallel_rank()
            == config.pipeline_model_parallel_size - 1
            and vp == (config.virtual_pipeline_model_parallel_size or 1) - 1
        ):
            entries.append(
                (
                    prefix + "output_layer.weight",
                    "embedding"
                    if config.share_embeddings_and_output_weights
                    else "output",
                    (32, 8),
                    0,
                    None,
                    False,
                )
            )
            if model_type == "qwen3_5":
                entries.extend(
                    [
                        (
                            prefix + "mtp.layers.0.eh_proj.weight",
                            "mtp.fc",
                            (8, 16),
                            0,
                            None,
                            False,
                        ),
                        (
                            prefix
                            + "mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight",
                            "mtp.ffn",
                            (32, 8),
                            0,
                            (16, 16),
                            False,
                        ),
                    ]
                )
        model = torch.nn.Module()
        for name, global_key, shape, dim, segments, expert in entries:
            if (
                config.share_embeddings_and_output_weights
                and config.pipeline_model_parallel_size == 1
                and name.endswith("output_layer.weight")
            ):
                continue
            value = (
                (
                    (torch.arange(np.prod(shape)) % 257) / 32
                    + (zlib.crc32(global_key.encode()) % 317) / 4
                    + iteration * 16
                )
                .to(torch.bfloat16)
                .reshape(shape)
            )
            value.reshape(-1)[0] = -0.0
            size, local_rank = (expert_tp, expert_rank) if expert else (tp, rank)
            if dim is not None:
                if segments:
                    value = torch.cat(
                        [
                            part.chunk(size, dim)[local_rank]
                            for part in value.split(segments, dim)
                        ],
                        dim,
                    )
                else:
                    value = value.chunk(size, dim)[local_rank]
            module = model
            parts = name.split(".")
            for part in parts[:-1]:
                if part not in module._modules:
                    module.add_module(part, torch.nn.Module())
                module = module._modules[part]
            module.register_parameter(
                parts[-1], torch.nn.Parameter(value.clone().contiguous())
            )
        language = getattr(model, "language_model", model)
        language.share_embeddings_and_output_weights = (
            config.share_embeddings_and_output_weights
        )
        models.append(model)
    return models


def _inference_sync_rank(process_rank, cases, queues, barrier, directory):
    import logging
    import pickle
    from contextlib import nullcontext
    from datetime import timedelta
    from pathlib import Path

    from megatron.core import parallel_state as ps
    from megatron.core.transformer import TransformerConfig
    from omegaconf import OmegaConf

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronCheckpointTask,
        _CpuOffloadStaging,
    )
    from rlinf.utils.resharding.mcore_weight_reshard import MegatronCoreWeightReshard
    from rlinf.utils.resharding.reshard_config import ReshardConfig
    from rlinf.workers.inference.megatron_inference_worker import MegatronActorInference
    from rlinf.workers.megatron_worker import MegatronWorker

    torch.set_num_threads(1)
    for case_index, (model_type, source, target, tied) in enumerate(cases):
        source_world, target_world = source[0], target[0]
        active = process_rank < source_world + target_world
        if active:
            sending = process_rank < source_world
            settings = source if sending else target
            world, tp, pp, vp, cp, ep, etp, first = settings
            rank = process_rank if sending else process_rank - source_world
            role = "actor" if sending else "inference"
            torch.distributed.init_process_group(
                "gloo",
                init_method=(Path(directory) / f"{case_index}_{role}").as_uri(),
                rank=rank,
                world_size=world,
                timeout=timedelta(seconds=120),
            )
            ps.initialize_model_parallel(
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                virtual_pipeline_model_parallel_size=vp,
                context_parallel_size=cp,
                expert_model_parallel_size=ep,
                expert_tensor_parallel_size=etp,
            )
            config = TransformerConfig(
                num_layers=8,
                bf16=True,
                pipeline_dtype=torch.bfloat16,
                add_bias_linear=False,
                hidden_size=8,
                num_attention_heads=8,
                num_query_groups=4,
                kv_channels=2,
                ffn_hidden_size=16,
                tensor_model_parallel_size=tp,
                pipeline_model_parallel_size=pp,
                virtual_pipeline_model_parallel_size=vp,
                context_parallel_size=cp,
                expert_model_parallel_size=ep,
                expert_tensor_parallel_size=etp,
                num_moe_experts=4 if model_type == "deepseek_v3" else None,
                num_layers_in_first_pipeline_stage=first,
            )
            config.linear_key_head_dim = config.linear_value_head_dim = 2
            config.linear_num_key_heads, config.linear_num_value_heads = 4, 8
            config.share_embeddings_and_output_weights = tied
            worker = object.__new__(
                MegatronWorker if sending else MegatronActorInference
            )
            worker._rank, worker._world_size = rank, world
            worker._logger, worker._stacklevel = (
                logging.getLogger("inference-sync-test"),
                1,
            )
            worker._device_lock = nullcontext()
            worker.is_running = True
            worker.is_weight_offloaded = worker.is_grad_offloaded = False
            worker._cpu_staging = _CpuOffloadStaging()
            worker._checkpoint_task = MegatronCheckpointTask()
            worker.mbridge = False
            worker.transformer_config = config
            worker._worker_manager = SimpleNamespace(
                get_worker_info=lambda address: SimpleNamespace(
                    group_world_size=target_world if sending else source_world,
                    alive=True,
                )
            )
            worker.model = _inference_sync_model(config, model_type, 0)
            if sending:
                worker.inference_cfg = OmegaConf.create({"group_name": "inference"})
                worker.inference_weights_reshard = MegatronCoreWeightReshard(
                    ReshardConfig(
                        model_type=model_type,
                        model_config=config,
                        reshard_weights_format="mcore",
                        reshard_tp_size=target[1],
                        reshard_pp_size=target[2],
                        moe_grouped_gemm="te" if config.num_moe_experts else None,
                        bucket_capacity=700,
                    )
                )
                worker.send = lambda data, group, destination: queues[destination][
                    0
                ].put(pickle.dumps(data))
                worker.recv = lambda group, source_rank: pickle.loads(
                    queues[source_rank][1].get(timeout=120)
                )
                worker._setup_inference_weight_dst_ranks()
            else:
                worker._train_group_name = "actor"
                worker._weight_sync_train_src_rank = rank % source_world
                worker._weight_layout_sent = False
                worker.send = lambda data, group, destination: queues[rank][1].put(
                    pickle.dumps(data)
                )
                worker.recv = lambda group, source_rank: pickle.loads(
                    queues[rank][0].get(timeout=120)
                )
            for iteration in range(2):
                expected = _inference_sync_model(config, model_type, iteration)
                for model, reference in zip(worker.model, expected, strict=True):
                    if sending:
                        model.load_state_dict(reference.state_dict())
                    else:
                        for parameter in model.parameters():
                            parameter.data.fill_(float("nan"))
                if sending:
                    worker.sync_model_to_inference()
                else:
                    worker.sync_model_from_actor()
                    for model, reference in zip(worker.model, expected, strict=True):
                        actual = model.state_dict()
                        assert actual.keys() == reference.state_dict().keys()
                        for key, value in reference.state_dict().items():
                            _assert_tensor_bits_equal(actual[key], value)
                torch.distributed.barrier()
            ps.destroy_model_parallel()
            torch.distributed.destroy_process_group()
            assert not torch.cuda.is_initialized()
        barrier.wait(timeout=180)


class TestMegatronSGLangWeightSync:
    @pytest.mark.parametrize("vision_dp", [None, False, True])
    @pytest.mark.parametrize("load_mtp", [False, True])
    def test_qwen35_server_args_preserve_vision_dp(
        self, vision_dp, load_mtp, sglang_args_worker
    ):
        from sglang.srt.server_args import ServerArgs

        worker = sglang_args_worker(
            load_mtp=load_mtp,
            sglang_options={}
            if vision_dp is None
            else {"mm_enable_dp_encoder": vision_dp},
        )
        args = worker._build_server_args()
        actual = ServerArgs(**args)
        assert actual.mm_enable_dp_encoder is (vision_dp is True)
        assert actual.speculative_algorithm == ("NEXTN" if load_mtp else None)
        assert actual.speculative_draft_model_path == (
            "/unused/checkpoint" if load_mtp else None
        )

    @pytest.mark.parametrize("legacy_fields", [False, True])
    @pytest.mark.parametrize("model_type", ["qwen3_5", "deepseek_v3", "glm4_moe_lite"])
    @pytest.mark.parametrize(
        "training_backend,weight_reload",
        [("megatron", "sync"), ("fsdp", "sync"), (None, None)],
    )
    def test_sglang_options_reach_all_model_backends(
        self,
        model_type,
        training_backend,
        weight_reload,
        sglang_args_worker,
        monkeypatch,
        legacy_fields,
    ):
        import re

        from sglang.srt.server_args import ServerArgs

        from rlinf.workers.rollout.sglang import sglang_worker
        from rlinf.workers.rollout.sglang.server_args import get_server_args_fields

        all_fields = get_server_args_fields(ServerArgs)
        mamba_strategy_key = (
            "mamba_radix_cache_strategy"
            if "mamba_radix_cache_strategy" in all_fields
            else "mamba_scheduler_strategy"
        )
        candidate_options = {
            "mm_enable_dp_encoder": True,
            "disable_radix_cache": False,
            mamba_strategy_key: "extra_buffer",
            "mamba_track_interval": 128,
            "speculative_algorithm": "EAGLE",
            "speculative_draft_model_path": "/explicit/draft",
            "speculative_draft_model_revision": "draft-revision",
            "speculative_num_steps": 3,
            "speculative_num_draft_tokens": 8,
            "speculative_eagle_topk": 2,
        }
        if model_type == "qwen3_5" and training_backend == "megatron":
            candidate_options["speculative_draft_model_path"] = "/unused/checkpoint"
        options = {
            name: value
            for name, value in candidate_options.items()
            if name in all_fields
        }
        assert options

        dropped_fields: list[str] = []
        if legacy_fields:
            dropped_fields = [
                name
                for name in ("mm_enable_dp_encoder", mamba_strategy_key)
                if name in options
            ]
            for fallback in ("disable_radix_cache", "speculative_num_steps"):
                if len(dropped_fields) >= 2:
                    break
                if fallback in options and fallback not in dropped_fields:
                    dropped_fields.append(fallback)
            dropped_fields.sort()
            reduced_fields = set(all_fields) - set(dropped_fields)
            monkeypatch.setattr(
                sglang_worker,
                "get_server_args_fields",
                lambda _cls: reduced_fields,
            )

        worker = sglang_args_worker(
            model_type,
            training_backend,
            sglang_options=options,
            weight_reload=weight_reload,
            is_collocated="enable_draft_weights_cpu_backup" in all_fields,
        )
        if legacy_fields:
            assert dropped_fields
            expected_pattern = r"Unknown SGLang ServerArgs field\(s\).*" + r".*".join(
                re.escape(name) for name in dropped_fields
            )
            with pytest.raises(ValueError, match=expected_pattern):
                worker._build_server_args()
            return
        args = worker._build_server_args()
        for name, value in options.items():
            assert args[name] == value
        actual = ServerArgs(**args)
        for name, value in options.items():
            assert getattr(actual, name) == value

    @pytest.mark.parametrize("load_mtp", [False, True])
    @pytest.mark.parametrize(
        "weight_reload,validate,first,resume,expected",
        [
            ("sync", False, False, None, "dummy"),
            ("sync", False, True, None, "auto"),
            ("sync", True, False, None, "auto"),
            ("sync", False, True, "/resume", "dummy"),
            ("sync", True, True, "/resume", "auto"),
            ("cpu", False, False, None, "auto"),
            (None, False, False, None, "auto"),
        ],
    )
    def test_qwen35_uses_common_initial_load_format(
        self,
        load_mtp,
        weight_reload,
        validate,
        first,
        resume,
        expected,
        sglang_args_worker,
    ):
        worker = sglang_args_worker(load_mtp=load_mtp, weight_reload=weight_reload)
        worker._cfg_rollout.validate_weight = validate
        worker._cfg_rollout.validate_weight_first_sync = first
        worker._cfg.runner.resume_dir = resume
        assert worker._build_server_args()["load_format"] == expected

    @pytest.mark.parametrize(
        "multimodal,bucket_count,header",
        [(False, 1, False)]
        + [(mm, count, True) for mm in (False, True) for count in (1, 2, 4)],
    )
    @pytest.mark.parametrize("pause_mode", [None, "drain", "in_place", "retract"])
    def test_sglang_weight_sync_common_bucket_lifecycle(
        self,
        multimodal,
        bucket_count,
        header,
        pause_mode,
        weight_sync_receiver,
        monkeypatch,
    ):
        from sglang.srt.managers import mm_utils

        from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightInput

        expected = {
            f"weight_{index}": torch.tensor([[-0.0, index + 1.0], [2.0, 3.0]])
            for index in range(bucket_count)
        }
        scheduler, model, events, replies = weight_sync_receiver(
            expected,
            [{name: value} for name, value in expected.items()],
            multimodal=multimodal,
            header=header,
        )
        embedding_cache = {"image": object()}
        if hasattr(mm_utils, "embedding_cache"):
            monkeypatch.setattr(mm_utils, "embedding_cache", embedding_cache)
        else:
            from sglang.srt.managers import mm_schedule

            monkeypatch.setattr(mm_schedule, "embedding_cache", embedding_cache)
        if pause_mode in ("in_place", "retract"):
            scheduler.waiting_queue.append(object())
        waiting_queue = scheduler.waiting_queue
        waiting_requests = list(waiting_queue)
        scheduler.sync_hf_weight(SyncHFWeightInput(pause_mode=pause_mode))
        for name, value in expected.items():
            _assert_tensor_bits_equal(model.get_parameter(name), value)
        assert events[0] == ("sync", None)
        flush_events = [event for event in events if event[0] == "flush"]
        if pause_mode == "in_place":
            assert flush_events == []
        else:
            assert flush_events == [("flush", ())]
            assert events.index(("flush", ())) > max(
                i for i, event in enumerate(events) if event[0] == "load"
            )
        assert scheduler.waiting_queue is waiting_queue
        assert scheduler.waiting_queue == waiting_requests
        assert bool(embedding_cache) is (not multimodal)
        assert replies == []
        assert [event[1] for event in events if event[0] == "recv"] == [False] + [
            True
        ] * (bucket_count - 1)

    def test_sglang_weight_sync_propagates_loading_failures(self, weight_sync_receiver):
        from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightInput

        expected = {"weight": torch.tensor([[-0.0, 1.0], [2.0, 3.0]])}
        bucket = {"weight": torch.ones(3, 2)}
        scheduler, _, events, replies = weight_sync_receiver(
            expected, [bucket], multimodal=True
        )
        with pytest.raises(AssertionError):
            scheduler.sync_hf_weight(SyncHFWeightInput())
        assert replies == []
        assert not any(event[0] == "flush" for event in events)

    def test_sglang_sync_hf_weight_reuses_name_renamer_across_buckets(
        self, weight_sync_receiver, monkeypatch
    ):
        from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightInput

        expected = {
            f"weight_{i}": torch.tensor([[float(i), float(i + 1)]]) for i in range(3)
        }
        scheduler, model, _, _ = weight_sync_receiver(
            expected,
            [{name: value} for name, value in expected.items()],
            multimodal=False,
            header=True,
        )
        orig_renamer = scheduler._hf_to_sglang_name
        rename_calls = 0

        def _counting_renamer(m):
            nonlocal rename_calls
            rename_calls += 1
            return orig_renamer(m)

        monkeypatch.setattr(scheduler, "_hf_to_sglang_name", _counting_renamer)
        scheduler.sync_hf_weight(SyncHFWeightInput())
        assert rename_calls == 1
        for name, value in expected.items():
            _assert_tensor_bits_equal(model.get_parameter(name), value)

        # Direct batch_load_hf_weight(bucket) with rename=None still builds a renamer.
        updated = torch.tensor([[9.0, 10.0]])
        scheduler.batch_load_hf_weight({"weight_0": updated})
        assert rename_calls == 2
        _assert_tensor_bits_equal(model.get_parameter("weight_0"), updated)

    @pytest.mark.parametrize(
        "load_mtp,corrupt",
        [
            (False, None),
            (False, "target"),
            (True, None),
            (True, "target"),
            (True, "draft"),
        ],
    )
    def test_sglang_first_sync_validation_checks_target_and_draft(
        self, load_mtp, corrupt, weight_sync_receiver
    ):
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightInput
        from rlinf.hybrid_engines.sglang.common.sgl_scheduler import (
            validate_weight_init,
        )

        expected = {
            "embedding": torch.tensor([1.0, 2.0]),
            "head": torch.tensor([3.0, 4.0]),
        }
        bucket = {name: value.clone() for name, value in expected.items()}
        if corrupt == "target":
            bucket["head"].add_(10)
        mtp = torch.tensor([5.0, 6.0])
        if load_mtp:
            bucket["mtp.fc"] = mtp + (10 if corrupt == "draft" else 0)
        scheduler, target, events, _ = weight_sync_receiver(expected, [bucket])
        scheduler.model_instance_id = 0
        with torch.no_grad():
            for name, value in expected.items():
                target.get_parameter(name).copy_(value)
        scheduler.weight_norm_dict = {"target": validate_weight_init(target)}
        target.get_embed_and_head = lambda: (target.embedding, target.head)
        if load_mtp:
            draft = torch.nn.Module()
            draft.fc = torch.nn.Parameter(mtp.clone())
            draft.embedding = torch.nn.Parameter(target.embedding.detach().clone())
            draft.head = torch.nn.Parameter(target.head.detach().clone())
            draft.get_embed_and_head = lambda: (draft.embedding, draft.head)

            def load_weights(weights):
                for name, value in weights:
                    default_weight_loader(
                        draft.get_parameter(name.removeprefix("mtp.")), value
                    )

            draft.load_weights = load_weights
            scheduler._draft_model = draft
            scheduler._sync_draft_model = draft
            scheduler.weight_norm_dict["draft"] = validate_weight_init(draft)
            with torch.no_grad():
                for value in draft.parameters():
                    value.fill_(float("nan"))
        if corrupt:
            with pytest.raises(RuntimeError, match=rf"{corrupt}\."):
                scheduler.sync_hf_weight(SyncHFWeightInput())
            assert not any(event[0] == "info" for event in events)
        else:
            scheduler.sync_hf_weight(SyncHFWeightInput())
            assert scheduler.weight_norm_dict is None
            for name, value in expected.items():
                _assert_tensor_bits_equal(target.get_parameter(name), value)
            if load_mtp:
                _assert_tensor_bits_equal(draft.fc, mtp)
                _assert_tensor_bits_equal(draft.embedding, expected["embedding"])
                _assert_tensor_bits_equal(draft.head, expected["head"])

    @pytest.mark.parametrize("shared_storage", [False, True])
    def test_sglang_weight_sync_loads_mtp_and_refreshes_shared_weights(
        self, shared_storage, weight_sync_receiver
    ):
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightInput

        expected = {
            "embedding": torch.tensor([[-0.0, 1.0], [2.0, 3.0]]),
            "head": torch.tensor([[4.0, 5.0], [6.0, 7.0]]),
        }
        mtp_weight = torch.tensor([[8.0, 9.0], [10.0, 11.0]])
        scheduler, target, events, replies = weight_sync_receiver(
            expected, [{"mtp.fc": mtp_weight}, expected], multimodal=True
        )
        draft = torch.nn.Module()
        draft.fc = torch.nn.Parameter(torch.zeros_like(mtp_weight))
        for name in expected:
            source = target.get_parameter(name)
            draft.register_parameter(
                name,
                source
                if shared_storage
                else torch.nn.Parameter(torch.zeros_like(source)),
            )

        def load_draft_weights(weights):
            for name, value in weights:
                events.append(("draft_load", name))
                default_weight_loader(
                    draft.get_parameter(name.removeprefix("mtp.")), value
                )

        target.get_embed_and_head = lambda: (target.embedding, target.head)
        draft.get_embed_and_head = lambda: (draft.embedding, draft.head)
        draft.load_weights = load_draft_weights
        scheduler._draft_model = draft
        scheduler._sync_draft_model = draft
        scheduler.sync_hf_weight(SyncHFWeightInput())

        for model in (target, draft):
            for name, value in expected.items():
                _assert_tensor_bits_equal(model.get_parameter(name), value)
        _assert_tensor_bits_equal(draft.fc, mtp_weight)
        assert [event for event in events if event[0] == "draft_load"] == [
            ("draft_load", "mtp.fc")
        ]
        assert replies == []

    @pytest.mark.parametrize(
        "shared_embed,shared_head",
        [
            (True, True),  # e.g. Qwen3.5 NEXTN / EAGLE sharing embed + lm_head
            (True, False),  # e.g. full-vocab EAGLE3 / Gemma4 MTP with own lm_head
            (False, False),  # e.g. STANDALONE / Step3.5 MTP with own embed + lm_head
        ],
    )
    def test_sglang_weight_sync_frozen_draft_embed_head_guard(
        self, weight_sync_receiver, shared_embed, shared_head
    ):
        from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightInput

        expected = {
            "embedding": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
            "head": torch.arange(12, 24, dtype=torch.bfloat16).reshape(3, 4),
        }
        scheduler, target, _events, replies = weight_sync_receiver(
            expected,
            [{name: value.clone() for name, value in expected.items()}],
        )
        draft = torch.nn.Module()
        draft.embedding = (
            target.embedding
            if shared_embed
            else torch.nn.Parameter(torch.full_like(expected["embedding"], -7.0))
        )
        draft.head = (
            target.head
            if shared_head
            else torch.nn.Parameter(torch.full_like(expected["head"], -7.0))
        )
        target.get_embed_and_head = lambda: (target.embedding, target.head)
        draft.get_embed_and_head = lambda: (draft.embedding, draft.head)
        draft.load_weights = lambda _weights: (_ for _ in ()).throw(
            AssertionError("frozen draft should not receive load_weights")
        )
        scheduler._draft_model = draft
        scheduler._sync_draft_model = None
        # Detect init-time aliasing just as init_rlinf_worker does, then simulate
        # separate storage after offload/reload before weight sync.
        scheduler._draft_shared_embed_head = (
            scheduler._detect_shared_draft_embed_and_head(target, draft)
        )
        assert scheduler._draft_shared_embed_head == (shared_embed, shared_head)
        if shared_embed:
            draft.embedding = torch.nn.Parameter(
                torch.full_like(expected["embedding"], -7.0)
            )
        if shared_head:
            draft.head = torch.nn.Parameter(torch.full_like(expected["head"], -7.0))
        scheduler.sync_hf_weight(SyncHFWeightInput())

        for (name, value), is_shared in zip(
            expected.items(), (shared_embed, shared_head), strict=True
        ):
            _assert_tensor_bits_equal(target.get_parameter(name), value)
            expected_draft = value if is_shared else torch.full_like(value, -7.0)
            _assert_tensor_bits_equal(draft.get_parameter(name), expected_draft)
        assert replies == []

    @pytest.mark.parametrize(
        "model_type,backend,load_mtp,algorithm",
        [
            ("qwen3_5", "fsdp", False, "NEXTN"),
            ("deepseek_v3", "megatron", False, "NEXTN"),
            ("glm4_moe_lite", "megatron", False, "NEXTN"),
        ],
    )
    @pytest.mark.parametrize("resume", [None, "/resumed/actor"])
    @pytest.mark.parametrize("has_draft_load_format", [True, False])
    def test_independent_draft_loads_checkpoint(
        self,
        model_type,
        backend,
        load_mtp,
        algorithm,
        resume,
        has_draft_load_format,
        sglang_args_worker,
        monkeypatch,
    ):
        from sglang.srt.server_args import ServerArgs

        from rlinf.workers.rollout.sglang import sglang_worker
        from rlinf.workers.rollout.sglang.server_args import get_server_args_fields

        fields = set(get_server_args_fields(ServerArgs)) | {
            "enable_draft_weights_cpu_backup",
        }
        if has_draft_load_format:
            fields.add("speculative_draft_load_format")
        else:
            fields.discard("speculative_draft_load_format")
        monkeypatch.setattr(
            sglang_worker, "get_server_args_fields", lambda _cls: fields
        )

        worker = sglang_args_worker(
            model_type=model_type,
            training_backend=backend,
            load_mtp=load_mtp,
            sglang_options={
                "speculative_algorithm": algorithm,
                "speculative_draft_model_path": "/external/draft",
            },
        )
        worker._cfg.runner.resume_dir = resume
        args = worker._build_server_args()
        if has_draft_load_format:
            assert args["load_format"] == "dummy"
            assert args["speculative_draft_load_format"] == "auto"
        else:
            assert args["load_format"] == "auto"
        assert args["enable_draft_weights_cpu_backup"] is True

        if model_type == "qwen3_5" and resume is None and has_draft_load_format:
            # Verify worker will_offload wiring (AUTO offloads, disaggregated
            # does not) and real ServerArgs instantiation for stripped "NONE".
            auto_args = sglang_args_worker(
                model_type="qwen3_5",
                training_backend="fsdp",
                load_mtp=False,
                is_collocated=False,
                is_auto=True,
                sglang_options={"speculative_algorithm": "NEXTN"},
            )._build_server_args()
            assert auto_args["enable_draft_weights_cpu_backup"] is True

            disagg_args = sglang_args_worker(
                model_type="qwen3_5",
                training_backend="fsdp",
                load_mtp=False,
                is_collocated=False,
                sglang_options={"speculative_algorithm": "NEXTN"},
            )._build_server_args()
            assert "enable_draft_weights_cpu_backup" not in disagg_args

            disabled_args = sglang_args_worker(
                model_type="qwen3_5",
                training_backend="fsdp",
                load_mtp=False,
                sglang_options={"speculative_algorithm": "NONE"},
            )._build_server_args()
            assert "speculative_algorithm" not in disabled_args
            assert ServerArgs(**disabled_args).speculative_algorithm is None

    def test_megatron_inference_sync_across_parallel_layouts(self, tmp_path):
        pytest.importorskip("megatron.training")
        # world, TP, PP, VP, CP, EP, expert TP, first-stage layers
        cases = [
            ("qwen3_5", (4, 2, 1, None, 1, 1, 2, None), (4, 4, 1, None, 1, 1, 4, None)),
            ("qwen3_5", (4, 4, 1, None, 1, 1, 4, None), (4, 2, 1, None, 1, 1, 2, None)),
            ("qwen3_5", (1, 1, 1, None, 1, 1, 1, None), (2, 1, 2, None, 1, 1, 1, 2)),
            ("qwen3_5", (2, 1, 2, 2, 1, 1, 1, None), (2, 2, 1, None, 1, 1, 2, None)),
            ("qwen3_5", (4, 2, 2, 2, 1, 1, 2, None), (4, 1, 2, 2, 1, 1, 1, 2)),
            ("qwen2.5", (4, 2, 2, None, 1, 1, 2, 2), (2, 1, 2, 2, 1, 1, 1, None)),
            ("qwen3", (1, 1, 1, None, 1, 1, 1, None), (2, 2, 1, None, 1, 1, 2, None)),
            (
                "deepseek_v3",
                (4, 1, 2, None, 1, 2, 1, None),
                (2, 2, 1, None, 1, 1, 2, None),
            ),
            ("qwen3_5", (4, 1, 2, None, 2, 1, 1, None), (1, 1, 1, None, 1, 1, 1, None)),
            ("qwen3_5", (2, 1, 2, 2, 1, 1, 1, None), (2, 1, 2, 2, 1, 1, 1, None)),
        ]
        cases = [
            (model_type, source, target, False) for model_type, source, target in cases
        ]
        cases += [
            (
                "qwen3_5",
                (1, 1, 1, None, 1, 1, 1, None),
                (2, 1, 2, 2, 1, 1, 1, None),
                True,
            ),
            (
                "qwen3_5",
                (2, 2, 1, None, 1, 1, 2, None),
                (2, 1, 2, 2, 1, 1, 1, None),
                True,
            ),
            (
                "qwen3_5",
                (2, 1, 2, 2, 1, 1, 1, None),
                (1, 1, 1, None, 1, 1, 1, None),
                True,
            ),
            (
                "qwen2.5",
                (1, 1, 1, None, 1, 1, 1, None),
                (2, 1, 2, 2, 1, 1, 1, None),
                True,
            ),
        ]
        processes = max(source[0] + target[0] for _, source, target, _ in cases)
        ctx = torch.multiprocessing.get_context("spawn")
        with ctx.Manager() as manager:
            queues = [(manager.Queue(), manager.Queue()) for _ in range(4)]
            barrier = manager.Barrier(processes)
            torch.multiprocessing.spawn(
                _inference_sync_rank,
                args=(cases, queues, barrier, str(tmp_path)),
                nprocs=processes,
                join=True,
            )

    def test_inference_config_preserves_explicit_layout_overrides(
        self,
    ):
        pytest.importorskip("megatron.training")
        from omegaconf import OmegaConf

        from rlinf.workers.inference.megatron_inference_worker import (
            MegatronActorInference,
        )

        worker = object.__new__(MegatronActorInference)
        worker.role = "inference"
        worker.trainer_role_cfg = OmegaConf.create(
            {
                "group_name": "actor",
                "model": {
                    "tensor_model_parallel_size": 2,
                    "pipeline_model_parallel_size": 2,
                    "virtual_pipeline_model_parallel_size": 2,
                    "context_parallel_size": 1,
                    "hidden_size": 8,
                },
            }
        )
        worker.cfg = OmegaConf.create(
            {
                "inference": {
                    "group_name": "inference",
                    "load_from_actor": True,
                    "model": {
                        "tensor_model_parallel_size": 1,
                        "pipeline_model_parallel_size": 3,
                        "virtual_pipeline_model_parallel_size": None,
                        "context_parallel_size": 2,
                        "decoder_first_pipeline_num_layers": 1,
                    },
                }
            }
        )
        OmegaConf.set_struct(worker.trainer_role_cfg, True)
        OmegaConf.set_struct(worker.cfg, True)
        worker._build_inference_cfg()
        assert worker.cfg.inference.model.hidden_size == 8
        assert worker.cfg.inference.model.pipeline_model_parallel_size == 3
        assert worker.cfg.inference.model.virtual_pipeline_model_parallel_size is None
        assert worker.cfg.inference.model.context_parallel_size == 2
        assert worker.cfg.inference.model.decoder_first_pipeline_num_layers == 1
        assert worker.trainer_role_cfg.model.virtual_pipeline_model_parallel_size == 2

    @pytest.mark.parametrize("load_mtp", [False, True])
    def test_sglang_null_options_preserve_native_defaults(
        self, sglang_args_worker, load_mtp
    ):
        from sglang.srt.server_args import ServerArgs

        from rlinf.workers.rollout.sglang.server_args import get_server_args_fields

        valid_fields = get_server_args_fields(ServerArgs)
        mamba_strategy_key = (
            "mamba_radix_cache_strategy"
            if "mamba_radix_cache_strategy" in valid_fields
            else "mamba_scheduler_strategy"
        )
        options = dict.fromkeys(
            (
                mamba_strategy_key,
                "mamba_full_memory_ratio",
                "mm_enable_dp_encoder",
                "disable_radix_cache",
                "speculative_algorithm",
                "speculative_num_steps",
            )
        )
        if not load_mtp:
            options.update(
                {
                    "kv_cache_dtype": "fp8_e4m3",
                    "log_level": "warning",
                    "torch_compile_max_bs": 256,
                    "attention_backend": None,
                    "enable_ep_moe": True,
                }
            )
        worker = sglang_args_worker(load_mtp=load_mtp, sglang_options=options)
        if not load_mtp:
            worker._cfg_rollout.max_running_requests = 64
        args = worker._build_server_args()
        actual = ServerArgs(**args)
        defaults = ServerArgs(model_path="/unused/checkpoint")
        for name in (
            mamba_strategy_key,
            "mamba_full_memory_ratio",
            "mm_enable_dp_encoder",
        ):
            assert getattr(actual, name) == getattr(defaults, name)
        assert actual.disable_radix_cache is load_mtp
        if load_mtp:
            assert actual.speculative_algorithm == "NEXTN"
            assert actual.speculative_num_steps == 1
        else:
            assert actual.speculative_algorithm is None
            assert args["kv_cache_dtype"] == "fp8_e4m3"
            assert args["log_level"] == "warning"
            assert args["torch_compile_max_bs"] == 64
            assert args["ep_size"] == 4
            assert "attention_backend" not in args
            assert "moe_a2a_backend" not in args
            if "moe_a2a_backend" in valid_fields:
                assert actual.moe_a2a_backend == defaults.moe_a2a_backend
            assert actual.attention_backend == defaults.attention_backend

    def test_sglang_preserves_explicit_false_and_zero(self, sglang_args_worker):
        options = {
            "mamba_full_memory_ratio": 0.0,
            "mm_enable_dp_encoder": False,
            "disable_radix_cache": False,
        }
        args = sglang_args_worker(sglang_options=options)._build_server_args()
        for name, value in options.items():
            assert args[name] == value

    def test_sglang_server_backend_forwards_worker_rollout_env(self, monkeypatch):
        from omegaconf import OmegaConf

        from rlinf.workers.rollout.backend import RlinfContext
        from rlinf.workers.rollout.sglang import backends as backends_mod
        from rlinf.workers.rollout.sglang import sglang_worker as worker_mod

        captured: dict[str, object] = {}

        class _FakeProcess:
            def __init__(self, **kwargs):
                captured["process_kwargs"] = kwargs

            def start(self):
                pass

            def terminate(self):
                pass

            def get_control_url(self):
                return "http://127.0.0.1:30000"

            def get_server_url(self):
                return "http://127.0.0.1:30000"

        monkeypatch.setattr(backends_mod, "SGLangServerProcess", _FakeProcess)

        async def _fake_frontend(self):
            return None

        monkeypatch.setattr(
            backends_mod.SGLangServerBackend,
            "_initialize_entry_frontend",
            _fake_frontend,
        )

        # Secondary rollout group has its own env distinct from root cfg.rollout.sglang.
        root_cfg = OmegaConf.create(
            {
                "rollout": {
                    "sglang": {
                        "backend_type": "server",
                        "env": {"ROOT_ONLY": "root"},
                    }
                },
            }
        )
        worker = object.__new__(worker_mod.SGLangWorker)
        worker._cfg = root_cfg
        worker._cfg_rollout = OmegaConf.create(
            {
                "sglang": {
                    "backend_type": "server",
                    "env": {"JUDGE_FLAG": "1"},
                }
            }
        )
        worker._server_type = "srt"
        worker._backend_type = None
        worker._session_server_enabled = False
        worker._rank = 0
        worker._use_auto_scheduler = False
        worker.weight_reload = None
        worker._worker_address = "addr-0"
        worker._placement = SimpleNamespace(
            rollout_model_instance_id=lambda _rank: 0,
            rollout_nnodes_per_model_instance=1,
            is_collocated=False,
        )
        worker._build_server_args = lambda: {
            "model_path": "/unused",
            "dtype": "bfloat16",
        }
        worker.acquire_free_port = lambda _p=None: 30000
        worker.log_info = lambda _msg: None
        worker.log_error = lambda _msg: None

        asyncio.run(worker.init_worker())
        assert captured["process_kwargs"]["extra_env"] == {"JUDGE_FLAG": "1"}
        assert isinstance(worker._backend._rlinf_ctx, RlinfContext)

        # Secondary rollout group without env must not inherit root cfg.rollout.sglang.env.
        worker._cfg_rollout = OmegaConf.create({"sglang": {"backend_type": "server"}})
        asyncio.run(worker.init_worker())
        assert captured["process_kwargs"]["extra_env"] is None

        # Secondary rollout group on engine mode must reject non-empty env.
        worker._cfg_rollout = OmegaConf.create(
            {"sglang": {"backend_type": "engine", "env": {"JUDGE_FLAG": "1"}}}
        )
        with pytest.raises(ValueError, match="backend_type='server'"):
            asyncio.run(worker.init_worker())


def test_fsdp_actor_sync_model_to_rollout_uses_is_disaggregated(monkeypatch):
    """Disaggregated non-pipeline actors (e.g. MAFSDPActor) must pass flat target
    ranks and disable CUDA IPC when syncing weights to rollout."""
    import inspect

    import rlinf.workers.actor.fsdp_actor_worker as fsdp_actor_mod

    monkeypatch.setattr(fsdp_actor_mod, "clear_memory", lambda sync=False: None)
    FSDPActor = fsdp_actor_mod.FSDPActor

    captured: dict = {}
    worker = FSDPActor.__new__(FSDPActor)
    worker._cfg = OmegaConf.create({})
    worker._rollout_group_name = "RolloutGroup"
    worker.enable_offload = False
    worker.is_disaggregated = True
    worker.is_pipeline = False
    worker._weight_dst_rank_in_rollout = [(0, 0), (1, 0)]
    worker.get_model_state_dict = lambda **kwargs: {"w": torch.zeros(2)}
    worker.send_hf_weights = lambda state_dict, group_name, targets, **kwargs: (
        captured.update(
            {
                "group_name": group_name,
                "targets": targets,
                "use_cuda_ipc": kwargs["use_cuda_ipc"],
                "dtype": kwargs["dtype"],
            }
        )
    )

    inspect.unwrap(FSDPActor.sync_model_to_rollout)(worker)
    assert captured == {
        "group_name": "RolloutGroup",
        "targets": [(0, 0), (1, 0)],
        "use_cuda_ipc": False,
        "dtype": None,
    }

    captured.clear()
    worker.is_disaggregated = False
    worker._weight_dst_rank_in_rollout = (0, 0)
    inspect.unwrap(FSDPActor.sync_model_to_rollout)(worker)
    assert captured == {
        "group_name": "RolloutGroup",
        "targets": [(0, 0)],
        "use_cuda_ipc": True,
        "dtype": None,
    }


def test_embodied_weight_sync_drains_buckets_on_resume_failure_and_polls_handles(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    distributed = _ensure_embodied_sglang_stubs(monkeypatch).distributed
    from rlinf.hybrid_engines.sglang.common.embodied_scheduler import Scheduler
    from rlinf.hybrid_engines.sglang.common.io_struct import SyncHFWeightInput
    from rlinf.runners.embodied_runner import EmbodiedRunner

    _, state, _, target = _make_sglang_weight_target(tmp_path)
    buckets = [
        {"bucket_length": 2, "weight_version": 4, "w0": torch.ones(2)},
        {"w1": torch.ones(2)},
    ]
    recv_log: list[str] = []

    class _Handle:
        def __init__(self, idx, payload):
            self._idx = idx
            self._payload = payload

        def wait(self):
            recv_log.append(f"wait:{self._idx}")
            return self._payload

    class _FakeWorker:
        def __init__(self):
            self._index = 0

        def recv(self, *, src_group_name, src_rank, async_op=False):
            del src_group_name, src_rank
            idx = self._index
            self._index += 1
            recv_log.append(f"recv:{idx}:async={async_op}")
            payload = buckets[idx]
            return _Handle(idx, payload) if async_op else payload

    scheduler = Scheduler.__new__(Scheduler)
    scheduler._rlinf_worker = _FakeWorker()
    scheduler._actor_group_name = "ActorGroup"
    scheduler.actor_weight_rank = 0
    scheduler.worker = SimpleNamespace(rank=0)
    scheduler.weight_target = target
    scheduler.weight_syncer = None
    scheduler._sync_failed = False
    scheduler._weights_ready = True
    scheduler._offloaded_modules = {"transformer": torch.device("meta")}
    scheduler._is_offloaded = True
    monkeypatch.setattr(
        scheduler,
        "resume_memory_occupation",
        lambda: (_ for _ in ()).throw(RuntimeError("resume OOM")),
    )
    monkeypatch.setattr(
        distributed,
        "get_world_group",
        lambda: SimpleNamespace(world_size=1, cpu_group=object()),
    )

    def _gather(results, local, *, group):
        del group
        results[:] = [local]

    monkeypatch.setattr(torch.distributed, "all_gather_object", _gather)

    with pytest.raises(RuntimeError, match="resume OOM"):
        scheduler.sync_hf_weight([SyncHFWeightInput()])
    assert recv_log == ["recv:0:async=False", "recv:1:async=True", "wait:1"]
    assert scheduler._sync_failed and not scheduler._weights_ready

    # Runner should surface an early rollout or actor failure without deadlocking on the peer.
    class _DoneHandle:
        def __init__(self, *, done: bool, err: Exception | None = None):
            self._done = done
            self._err = err

        def done(self):
            return self._done

        def wait(self):
            if self._err is not None:
                raise self._err

    runner = EmbodiedRunner.__new__(EmbodiedRunner)
    runner.publication_version = 0
    runner._session_rollout_offload = True
    runner.session_server = None
    runner.rollout = SimpleNamespace(
        worker_info_list=[0],
        reload_model=lambda: (_ for _ in ()).throw(
            AssertionError("update_rollout_weights must not call reload_model eagerly")
        ),
        sync_model_from_actor=lambda: _DoneHandle(
            done=True, err=RuntimeError("rollout sync boom")
        ),
    )
    runner.actor = SimpleNamespace(
        sync_model_to_rollout=lambda publication_version: _DoneHandle(
            done=False,
            err=AssertionError("actor.wait must not block before rollout error"),
        )
    )
    with pytest.raises(RuntimeError, match="rollout sync boom"):
        runner.update_rollout_weights()

    runner.rollout = SimpleNamespace(
        worker_info_list=[0],
        sync_model_from_actor=lambda: _DoneHandle(
            done=False,
            err=AssertionError("rollout.wait must not block before actor error"),
        ),
    )
    runner.actor = SimpleNamespace(
        sync_model_to_rollout=lambda publication_version: _DoneHandle(
            done=True, err=RuntimeError("actor sync boom")
        )
    )
    with pytest.raises(RuntimeError, match="actor sync boom"):
        runner.update_rollout_weights()

    # Multi-rank patch sync propagates peer resume failure before entering _sync_patch_weights.
    patch_called = False
    peer_scheduler = Scheduler.__new__(Scheduler)
    peer_scheduler._rlinf_worker = object()
    peer_scheduler.worker = SimpleNamespace(rank=0)
    peer_scheduler.weight_syncer = object()
    peer_scheduler._sync_failed = False
    peer_scheduler._weights_ready = True
    peer_scheduler._offloaded_modules = {}
    peer_scheduler._is_offloaded = False

    async def _fail_if_called():
        nonlocal patch_called
        patch_called = True
        return 1

    peer_scheduler._sync_patch_weights = _fail_if_called
    monkeypatch.setattr(
        distributed,
        "get_world_group",
        lambda: SimpleNamespace(world_size=2, cpu_group=object()),
    )
    gather_calls = 0

    def _gather_peer_resume_fail(results, local, *, group):
        nonlocal gather_calls
        del group
        gather_calls += 1
        if gather_calls == 1:
            assert local is None
            results[:] = [None, "rank 1: RuntimeError: peer resume OOM"]
        else:
            results[:] = [local, (None, "rank 1: RuntimeError: peer resume OOM")]

    monkeypatch.setattr(
        torch.distributed, "all_gather_object", _gather_peer_resume_fail
    )
    with pytest.raises(RuntimeError, match="peer resume OOM"):
        peer_scheduler.sync_hf_weight([SyncHFWeightInput()])
    assert not patch_called
    assert peer_scheduler._sync_failed and not peer_scheduler._weights_ready


def test_send_hf_weights_gates_vlm_key_rewrite(monkeypatch):
    from types import SimpleNamespace

    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    sent_buckets: list[dict] = []

    class _DummyManager(FSDPModelManager):
        def __init__(self):
            self._cfg = OmegaConf.create(
                {
                    "actor": {"model": {"model_type": "cosmos3"}},
                    "rollout": {"model": {"precision": "bf16"}},
                }
            )
            self._world_size = 1
            self._rank = 0
            self.device = torch.device("cpu")
            self.use_cuda_ipc = False
            self.bucket_capacity = 1024 * 1024

        def send(self, obj, dst_group_name, dst_rank, async_op=False):
            sent_buckets.append(dict(obj))
            return SimpleNamespace(wait=lambda: None)

    mgr = _DummyManager()
    state = {
        "model.visual.patch_embed.weight": torch.ones(2, 2),
        "model.language_model.layers.0.weight": torch.ones(2, 2),
    }

    mgr.send_hf_weights(
        state,
        "RolloutGroup",
        [(0, 0)],
        use_cuda_ipc=False,
        rename_vlm_keys=False,
    )
    assert "model.language_model.layers.0.weight" in sent_buckets[-1]
    assert "model.layers.0.weight" not in sent_buckets[-1]

    sent_buckets.clear()
    mgr.send_hf_weights(
        state,
        "RolloutGroup",
        [(0, 0)],
        use_cuda_ipc=False,
        rename_vlm_keys=True,
    )
    assert "model.layers.0.weight" in sent_buckets[-1]
    assert "model.language_model.layers.0.weight" not in sent_buckets[-1]


def test_embodied_offload_preserves_cpu_resident_buffers(monkeypatch):
    from types import SimpleNamespace

    _ensure_embodied_sglang_stubs(monkeypatch)
    from rlinf.hybrid_engines.sglang.common.embodied_scheduler import Scheduler
    from rlinf.utils.pinned_offload import pinned_offload_context

    class _FakeAccelTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data, fake_dev="cuda:0"):
            tensor = torch.Tensor._make_subclass(cls, data.clone(), data.requires_grad)
            tensor._fake_dev = torch.device(fake_dev)
            return tensor

        @property
        def device(self):
            return self._fake_dev

        def to(self, device, *args, **kwargs):
            del args, kwargs
            return _FakeAccelTensor(
                self.as_subclass(torch.Tensor), torch.device(device)
            )

    class _MixedModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            shared = _FakeAccelTensor(torch.tensor([3.0, 4.0]), "cuda:0")
            self.child_a = torch.nn.Module()
            self.child_b = torch.nn.Module()
            self.child_a.register_buffer("shared", shared)
            self.child_b.register_buffer("shared", shared)
            self.register_buffer("cpu_lut", torch.tensor([1.0, 2.0], device="cpu"))
            self.register_buffer("meta_buf", torch.empty(2, device="meta"))

    class _AllMetaModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("placeholder", torch.empty(2, device="meta"))

    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(
            current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
            empty_cache=lambda: None,
        ),
    )
    mixed = _MixedModule()
    all_meta = _AllMetaModule()
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.worker = SimpleNamespace(
        pipeline=SimpleNamespace(modules={"mixed": mixed, "all_meta": all_meta})
    )
    scheduler._rlinf_worker = object()
    scheduler._offloaded_modules = {}
    scheduler._is_offloaded = False
    scheduler._weights_ready = True
    scheduler._sync_failed = False

    scheduler.release_memory_occupation()
    assert "all_meta" not in scheduler._offloaded_modules
    assert all_meta.placeholder.device.type == "meta"
    assert mixed.meta_buf.device.type == "meta"
    assert mixed.child_a.shared.device.type == "cpu"
    assert mixed.child_b.shared.device.type == "cpu"
    assert mixed.child_a.shared is mixed.child_b.shared
    assert mixed.cpu_lut.device.type == "cpu"
    torch.testing.assert_close(mixed.cpu_lut, torch.tensor([1.0, 2.0]))

    scheduler.resume_memory_occupation()
    assert mixed.child_a.shared.device == torch.device("cuda:0")
    assert mixed.child_b.shared.device == torch.device("cuda:0")
    assert mixed.child_a.shared is mixed.child_b.shared
    assert mixed.child_a.shared.as_subclass(torch.Tensor).tolist() == [3.0, 4.0]
    assert mixed.cpu_lut.device.type == "cpu"
    assert mixed.meta_buf.device.type == "meta"
    torch.testing.assert_close(mixed.cpu_lut, torch.tensor([1.0, 2.0]))

    # pinned_offload_context must not invoke pin_memory + copy_ on meta tensors.
    meta_t = torch.empty(2, device="meta")
    with pinned_offload_context():
        with pytest.raises(NotImplementedError, match="Cannot copy out of meta tensor"):
            meta_t.to("cpu")


def test_embodied_create_app_merges_custom_adapter_allowed_paths(monkeypatch):
    from types import SimpleNamespace

    stubs = _ensure_embodied_sglang_stubs(monkeypatch)
    from rlinf.hybrid_engines.sglang.common import embodied_scheduler

    recorded: dict = {}

    class _FakeApp:
        def __init__(self):
            self.state = SimpleNamespace()
            self.middlewares: list[tuple] = []
            self.routes: list[str] = []

        def add_api_route(self, path, endpoint, methods=None):
            del endpoint, methods
            self.routes.append(path)

        def add_middleware(self, cls, **kwargs):
            self.middlewares.append((cls, kwargs))

    def _fake_native_create_app(server_args):
        recorded["server_args"] = server_args
        return _FakeApp()

    monkeypatch.setattr(stubs.http_server, "create_app", _fake_native_create_app)

    app = embodied_scheduler.create_app(
        server_args="dummy-args",
        allowed_paths=["/v1/custom/eval", "/v1/custom/train"],
    )
    assert recorded["server_args"] == "dummy-args"
    assert len(app.middlewares) == 1
    _, mw_kwargs = app.middlewares[0]
    allowed = mw_kwargs["allowed_paths"]
    assert "/v1/custom/eval" in allowed
    assert "/v1/custom/train" in allowed
    assert "/health" in allowed


def test_embodied_sglang_stubs_survive_partial_namespace_package(tmp_path, monkeypatch):
    import sys

    (tmp_path / "sglang" / "multimodal_gen" / "runtime").mkdir(parents=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    for key in list(sys.modules):
        if key == "sglang.multimodal_gen" or key.startswith("sglang.multimodal_gen."):
            monkeypatch.delitem(sys.modules, key, raising=False)

    for _ in range(2):
        with monkeypatch.context() as scoped:
            stubs = _ensure_embodied_sglang_stubs(scoped)
            assert stubs.distributed is not None
        assert not any(
            key == "sglang.multimodal_gen" or key.startswith("sglang.multimodal_gen.")
            for key in sys.modules
        )


class TestSGLang0522Compatibility:
    """Unit tests for SGLang 0.5.19-0.5.22 runtime compatibility."""

    @staticmethod
    def _load_isolated_io_struct(monkeypatch, mod_name: str, *, use_msgspec: bool):
        import importlib.util
        import pickle
        import sys
        import types
        from pathlib import Path
        from typing import Optional

        fake_mod = types.ModuleType("sglang.srt.managers.io_struct")
        hooked: list[type] = []
        wrapper_cls = None
        if use_msgspec:
            msgspec = pytest.importorskip("msgspec")

            class _FakeBaseReq(msgspec.Struct, tag=True, kw_only=True, array_like=True):
                rid: Optional[str] = None
                http_worker_ipc: Optional[str] = None

            class _FakePickleWrapper(msgspec.Struct, tag=True, array_like=True):
                data: bytes

            _FakeBaseReq.__module__ = "sglang.srt.managers.io_struct"
            _FakeBaseReq.__qualname__ = "BaseReq"
            _FakePickleWrapper.__module__ = "sglang.srt.managers.io_struct"
            _FakePickleWrapper.__qualname__ = "PickleWrapper"
            wrapper_cls = _FakePickleWrapper
            fake_mod.BaseReq = _FakeBaseReq
            fake_mod.PickleWrapper = _FakePickleWrapper
            fake_mod.hook_custom_types = lambda *types_: hooked.extend(types_)
            fake_mod.wrap_as_pickle = (
                lambda v: None if v is None else _FakePickleWrapper(pickle.dumps(v))
            )
            fake_mod.unwrap_from_pickle = (
                lambda v: None
                if v is None
                else (pickle.loads(v.data) if isinstance(v, _FakePickleWrapper) else v)
            )

        fake_mgrs = types.ModuleType("sglang.srt.managers")
        fake_mgrs.io_struct = fake_mod
        monkeypatch.setitem(sys.modules, "sglang.srt.managers", fake_mgrs)
        monkeypatch.setitem(sys.modules, "sglang.srt.managers.io_struct", fake_mod)

        io_path = (
            Path(__file__).resolve().parents[2]
            / "rlinf/hybrid_engines/sglang/common/io_struct.py"
        )
        spec = importlib.util.spec_from_file_location(mod_name, io_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        spec.loader.exec_module(mod)
        return mod, hooked, wrapper_cls

    @staticmethod
    def _io_struct_cases(io_mod):
        return [
            io_mod.AbortGenerationInput(),
            io_mod.AbortGenerationOutput(),
            io_mod.AbortGenerationOutput(waiting_reqs=["w1"], running_reqs=["r1"]),
            io_mod.TaskMethodInput(method_name="noop", args=None, kwargs=None),
            io_mod.TaskMethodInput(
                method_name="init_rlinf_worker",
                args=("addr", "sync"),
                kwargs={"flag": 7},
            ),
            io_mod.TaskMethodOutput(method_name="zero", result=0),
            io_mod.TaskMethodOutput(method_name="false", result=False),
            io_mod.TaskMethodOutput(method_name="none", result=None),
            io_mod.TaskMethodOutput(method_name="ok", result={"v": 3}),
            io_mod.SyncHFWeightInput(pause_mode="retract"),
            io_mod.SyncHFWeightOutput(),
        ]

    @staticmethod
    def _assert_io_equal(io_mod, orig, restored):
        assert type(restored) is type(orig)
        if isinstance(orig, io_mod.TaskMethodInput):
            assert restored.method_name == orig.method_name
            assert restored.unpacked_args() == orig.unpacked_args()
        elif isinstance(orig, io_mod.TaskMethodOutput):
            assert restored.method_name == orig.method_name
            assert restored.unpacked_result() == orig.unpacked_result()
            assert type(restored.unpacked_result()) is type(orig.unpacked_result())
        else:
            assert restored == orig

    def test_io_struct_msgspec_and_dataclass_fallback(self, monkeypatch):
        import pickle
        from typing import Union

        for use_msgspec, mod_name in (
            (False, "_test_rlinf_io_struct_legacy"),
            (True, "_test_rlinf_io_struct_modern"),
        ):
            io_mod, hooked, wrapper_cls = self._load_isolated_io_struct(
                monkeypatch, mod_name, use_msgspec=use_msgspec
            )
            assert io_mod._USE_MSGSPEC is use_msgspec
            with pytest.raises(TypeError):
                io_mod.TaskMethodInput("ping")

            cases = self._io_struct_cases(io_mod)
            assert cases[1].waiting_reqs == [] and cases[1].running_reqs == []
            assert cases[2].waiting_reqs == ["w1"] and cases[2].running_reqs == ["r1"]
            assert cases[3].unpacked_args() == ([], {})
            assert cases[4].unpacked_args() == (["addr", "sync"], {"flag": 7})
            assert (
                cases[5].unpacked_result() == 0
                and type(cases[5].unpacked_result()) is int
            )
            assert cases[6].unpacked_result() is False
            assert cases[7].unpacked_result() is None

            decoders = []
            if use_msgspec:
                import msgspec

                expected_types = (
                    io_mod.AbortGenerationInput,
                    io_mod.AbortGenerationOutput,
                    io_mod.TaskMethodInput,
                    io_mod.TaskMethodOutput,
                    io_mod.SyncHFWeightInput,
                    io_mod.SyncHFWeightOutput,
                )
                assert tuple(hooked) == expected_types
                assert isinstance(cases[4].args, wrapper_cls)
                assert isinstance(cases[8].result, wrapper_cls)
                enc = msgspec.msgpack.Encoder()
                dec = msgspec.msgpack.Decoder(Union[expected_types])
                decoders.append(lambda obj, _e=enc, _d=dec: _d.decode(_e.encode(obj)))

            for obj in cases:
                self._assert_io_equal(io_mod, obj, pickle.loads(pickle.dumps(obj)))
                for roundtrip in decoders:
                    self._assert_io_equal(io_mod, obj, roundtrip(obj))

    def test_io_struct_real_sglang_ipc_and_pickle_roundtrip(self, monkeypatch):
        import pickle

        sgl_io = pytest.importorskip("sglang.srt.managers.io_struct")
        from rlinf.hybrid_engines.sglang.common import io_struct

        if io_struct._USE_MSGSPEC and hasattr(sgl_io, "_USE_PICKLE_IPC"):
            monkeypatch.setattr(sgl_io, "_USE_PICKLE_IPC", False)
        for obj in self._io_struct_cases(io_struct):
            self._assert_io_equal(io_struct, obj, pickle.loads(pickle.dumps(obj)))
            if (
                io_struct._USE_MSGSPEC
                and hasattr(sgl_io, "msgpack_encode")
                and hasattr(sgl_io, "msgpack_decode")
            ):
                self._assert_io_equal(
                    io_struct, obj, sgl_io.msgpack_decode(sgl_io.msgpack_encode(obj))
                )

    def test_scheduler_compat_tp_world_static_state_abort_and_dispatch(
        self, monkeypatch
    ):
        import sys
        import threading
        import types

        pytest.importorskip("sglang.srt.managers.scheduler")
        from sglang.srt.managers.io_struct import (
            ReleaseMemoryOccupationReqInput,
            ResumeMemoryOccupationReqInput,
        )

        from rlinf.hybrid_engines.sglang.common import io_struct
        from rlinf.hybrid_engines.sglang.common.sgl_scheduler import (
            Scheduler,
            _resolve_static_state_helpers,
        )

        # 1. _tp_world across 0.5.19 (ps), legacy attrs, and 0.5.22 (get_parallel).
        sched = object.__new__(Scheduler)
        sched.ps = SimpleNamespace(tp_size=4, tp_rank=2)
        assert sched._tp_world() == (4, 2)

        sched_legacy = object.__new__(Scheduler)
        sched_legacy.tp_size, sched_legacy.tp_rank = 2, 1
        assert sched_legacy._tp_world() == (2, 1)

        fake_rc = types.ModuleType("sglang.srt.runtime_context")
        monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", fake_rc)
        sched_modern = object.__new__(Scheduler)
        sched_modern.server_args = SimpleNamespace(tp_size=8)
        fake_rc.get_parallel = lambda: SimpleNamespace(tp_size=4, tp_rank=3)
        assert sched_modern._tp_world() == (4, 3)
        fake_rc.get_parallel = lambda: SimpleNamespace(tp_rank=3)
        assert sched_modern._tp_world() == (8, 3)

        # 2. Static state helpers: modern weight_updater -> legacy mixin fallback.
        events: list[tuple] = []
        for mod_path, tag, block_modern in (
            (
                "sglang.srt.managers.scheduler_components.weight_updater",
                "modern",
                False,
            ),
            ("sglang.srt.managers.scheduler_update_weights_mixin", "legacy", True),
        ):
            events.clear()
            fake_mod = types.ModuleType(mod_path)
            fake_mod._export_static_state = lambda m, _t=tag: (
                events.append((_t, "export", m)) or f"{_t}-state"
            )
            fake_mod._import_static_state = lambda m, s, _t=tag: events.append(
                (_t, "import", m, s)
            )
            if block_modern:
                monkeypatch.setitem(
                    sys.modules,
                    "sglang.srt.managers.scheduler_components.weight_updater",
                    None,
                )
            monkeypatch.setitem(sys.modules, mod_path, fake_mod)
            assert _resolve_static_state_helpers() == (
                fake_mod._export_static_state,
                fake_mod._import_static_state,
            )

            s = object.__new__(Scheduler)
            s.offloaded_tags = {
                "weights": False,
                "kv_cache": False,
                "cuda_graph": False,
            }
            s.is_weight_offloaded = False
            s.weight_reload = "sync"
            s._draft_model = "draft"
            s._sync_draft_model = "draft"
            s._draft_static_state = None
            s.weight_updater = SimpleNamespace(
                release_memory_occupation=lambda req: "rel-ok",
                resume_memory_occupation=lambda req: "res-ok",
            )
            assert (
                s.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=["weights"])
                )
                == "rel-ok"
            )
            assert s._draft_static_state == f"{tag}-state"
            assert (
                s.resume_memory_occupation(
                    ResumeMemoryOccupationReqInput(tags=["weights"])
                )
                == "res-ok"
            )
            assert s._draft_static_state is None
            assert events == [
                (tag, "export", "draft"),
                (tag, "import", "draft", f"{tag}-state"),
            ]

        # 3. Request handler binding (dict + list), run_task_method, and string-rid abort.
        s2 = object.__new__(Scheduler)
        s2._request_dispatcher = SimpleNamespace(_mapping={int: "old"})
        s2._bind_request_handler(int, "new")
        assert s2._request_dispatcher._mapping[int] == "new"
        s2._request_dispatcher = SimpleNamespace(_mapping=[(int, "old"), (str, "s")])
        s2._bind_request_handler(int, "new")
        assert s2._request_dispatcher._mapping == [(int, "new"), (str, "s")]
        s2.sample_method = (
            lambda x, async_op=False: SimpleNamespace(wait=lambda: x + 1)
            if async_op
            else x
        )
        out = s2.run_task_method(
            io_struct.TaskMethodInput(
                method_name="sample_method", args=[5], kwargs={"async_op": True}
            )
        )
        assert out.unpacked_result() == 6

        s2.waiting_queue = [SimpleNamespace(rid="w1", lock=threading.Lock())]
        s2.running_batch = SimpleNamespace(
            reqs=[SimpleNamespace(rid="r1", lock=threading.Lock())]
        )
        aborted = []
        s2.abort_request = aborted.append
        res = s2.abort_generation(io_struct.AbortGenerationInput())
        assert len(aborted) == 1 and aborted[0].abort_all is True
        assert res.waiting_reqs == ["w1"] and res.running_reqs == ["r1"]
        s2.patch_return_output_ids = False
        # Simulate Patcher.apply(), which rewrites module-level _Scheduler to
        # Scheduler itself: stream_output_generation must still delegate via
        # super() without hitting RecursionError on SGLang 0.5.0-0.5.12.
        import rlinf.hybrid_engines.sglang.common.sgl_scheduler as sgl_sched_mod

        base_cls = Scheduler.__bases__[0]
        stream_calls: list[tuple] = []
        with monkeypatch.context() as scoped:
            scoped.setattr(sgl_sched_mod, "_Scheduler", Scheduler)
            scoped.setattr(
                base_cls,
                "stream_output_generation",
                lambda self, reqs, return_logprob, skip_req=None, **kw: (
                    stream_calls.append((reqs, return_logprob, skip_req, kw))
                    or "parent-streamed"
                ),
                raising=False,
            )
            assert s2.stream_output_generation(["r1"], True, skip_req="s", x=1) == (
                "parent-streamed"
            )
            assert stream_calls == [(["r1"], True, "s", {"x": 1})]
        for cls in base_cls.__mro__:
            if "stream_output_generation" in cls.__dict__:
                monkeypatch.delattr(cls, "stream_output_generation")
        assert s2.stream_output_generation([], False) is None

    def test_sglang_worker_server_args_helpers_support_msgspec_struct(self):
        import dataclasses

        msgspec = pytest.importorskip("msgspec")
        from rlinf.workers.rollout.sglang.server_args import get_server_args_fields

        @dataclasses.dataclass
        class _LegacyArgs:
            model_path: str
            cuda_graph_max_bs: int = 8

        class _ModernArgs(msgspec.Struct):
            model_path: str
            cuda_graph_max_bs_decode: int = 16

        assert get_server_args_fields(_LegacyArgs) == {
            "model_path",
            "cuda_graph_max_bs",
        }
        assert get_server_args_fields(_ModernArgs) == {
            "model_path",
            "cuda_graph_max_bs_decode",
        }
        with pytest.raises(TypeError, match="Unsupported ServerArgs type"):
            get_server_args_fields(object)

    @pytest.mark.parametrize("server_args_kind", ["dataclass", "struct"])
    def test_sglang_worker_server_args_passthrough_and_trust_mm_hashes(
        self, monkeypatch, server_args_kind
    ):
        import dataclasses
        import sys
        import types
        from typing import Any, Optional

        from omegaconf import OmegaConf

        from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

        @dataclasses.dataclass
        class _FakeDataclassServerArgs:
            model_path: str
            disable_cuda_graph: bool = False
            tp_size: int = 1
            ep_size: int = 1
            dp_size: int = 1
            enable_dp_attention: bool = False
            enable_dp_lm_head: bool = False
            moe_dense_tp_size: Optional[int] = None
            mem_fraction_static: float = 0.8
            enable_memory_saver: bool = True
            enable_torch_compile: bool = False
            torch_compile_max_bs: int = 8
            load_format: str = "auto"
            dtype: Any = None
            skip_tokenizer_init: bool = False
            decode_log_interval: int = 40
            attention_backend: str = "flashinfer"
            log_level: str = "info"
            max_running_requests: int = 8
            dist_init_addr: str = "127.0.0.1:0"
            tool_call_parser: Optional[str] = None
            trust_remote_code: bool = False
            cuda_graph_max_bs_decode: int = 8
            mm_preprocess_cache_size_mb: Optional[int] = None
            trust_mm_content_hashes: bool = False
            disable_fast_image_processor: bool = False
            max_mamba_cache_size: Optional[int] = None
            mamba_radix_cache_strategy: Optional[str] = None
            skip_server_warmup: bool = False

        class _FakeStructServerArgs:
            __struct_fields__ = tuple(
                f.name for f in dataclasses.fields(_FakeDataclassServerArgs)
            )
            _defaults = {
                f.name: f.default
                for f in dataclasses.fields(_FakeDataclassServerArgs)
                if f.default is not dataclasses.MISSING
            }

            def __init__(self, **kwargs):
                for name in self.__struct_fields__:
                    setattr(self, name, kwargs.get(name, self._defaults.get(name)))

        fake_sa_mod = types.ModuleType("sglang.srt.server_args")
        fake_sa_mod.ServerArgs = (
            _FakeDataclassServerArgs
            if server_args_kind == "dataclass"
            else _FakeStructServerArgs
        )
        monkeypatch.setitem(sys.modules, "sglang.srt.server_args", fake_sa_mod)

        def _build(*, session_server: dict, sglang_extra: dict):
            worker = object.__new__(SGLangWorker)
            worker.weight_reload = None
            worker._placement = SimpleNamespace(is_collocated=True, is_auto=False)
            worker.acquire_free_port = lambda: 18888
            worker.log_on_first_rank = lambda _msg: None
            worker.log_warning = lambda _msg: None
            worker._cfg = OmegaConf.create(
                {
                    "runner": {"resume_dir": None},
                    "session_server": session_server,
                    "rollout": {
                        "enforce_eager": False,
                        "tensor_parallel_size": 1,
                        "cuda_graph_max_bs": 8,
                        "max_running_requests": 8,
                        "gpu_memory_utilization": 0.7,
                        "detokenize": True,
                        "model": {
                            "model_path": "/unused",
                            "precision": "bf16",
                            "trust_remote_code": False,
                        },
                        "sglang": {
                            "backend_type": "server",
                            "use_torch_compile": False,
                            "torch_compile_max_bs": 8,
                            "decode_log_interval": 40,
                            "attention_backend": "flashinfer",
                            **sglang_extra,
                        },
                    },
                }
            )
            worker._cfg_rollout = worker._cfg.rollout
            return worker._build_server_args()

        # Positive mm_preprocess_cache_size_mb auto-enables trust_mm_content_hashes;
        # SGLang 0.5.22 Mamba & image-processor knobs are forwarded cleanly.
        built = _build(
            session_server={"enable": True, "use_media_urls": True},
            sglang_extra={
                "mm_preprocess_cache_size_mb": 4096,
                "disable_fast_image_processor": True,
                "max_mamba_cache_size": 512,
                "mamba_radix_cache_strategy": "extra_buffer",
            },
        )
        assert built["cuda_graph_max_bs_decode"] == 8
        assert built["mm_preprocess_cache_size_mb"] == 4096
        assert built["trust_mm_content_hashes"] is True
        assert built["disable_fast_image_processor"] is True
        assert built["max_mamba_cache_size"] == 512
        assert built["mamba_radix_cache_strategy"] == "extra_buffer"
        actual = fake_sa_mod.ServerArgs(**built)
        assert actual.cuda_graph_max_bs_decode == 8
        assert actual.trust_mm_content_hashes is True

        # Unset (None), disabled (0), use_media_urls=False, or explicit False keeps it False.
        for ss, extra in (
            ({"enable": True, "use_media_urls": True}, {}),
            (
                {"enable": True, "use_media_urls": True},
                {"mm_preprocess_cache_size_mb": 0},
            ),
            (
                {"enable": True, "use_media_urls": False},
                {"mm_preprocess_cache_size_mb": 4096},
            ),
            (
                {"enable": True, "use_media_urls": True},
                {"mm_preprocess_cache_size_mb": 4096, "trust_mm_content_hashes": False},
            ),
        ):
            case_args = _build(session_server=ss, sglang_extra=extra)
            assert fake_sa_mod.ServerArgs(**case_args).trust_mm_content_hashes is False
            if "trust_mm_content_hashes" in extra:
                assert case_args["trust_mm_content_hashes"] is False
            else:
                assert "trust_mm_content_hashes" not in case_args

    def test_sglang_config_env_and_mamba_radix_cache_strategy(self):
        from omegaconf import OmegaConf

        from rlinf.config import validate_rollout_cfg, validate_session_server_cfg

        base_rollout = {
            "rollout_backend": "sglang",
            "return_logprobs": True,
            "model": {"model_path": "/m", "model_type": "qwen3_5"},
            "sglang": {
                "backend_type": "server",
                "mamba_radix_cache_strategy": "extra_buffer",
                "env": {"SGLANG_MM_PRECOMPUTE_HASH": "1", "NCCL_NVLS_ENABLE": "0"},
            },
        }
        actor_cfg = OmegaConf.create(
            {
                "training_backend": "megatron",
                "model": {"model_type": "qwen3_5", "load_mtp": True},
            }
        )
        cfg = validate_rollout_cfg(
            OmegaConf.create(base_rollout), OmegaConf.create({}), actor_cfg
        )
        # mamba_radix_cache_strategy='extra_buffer' keeps radix cache enabled.
        assert cfg.sglang.disable_radix_cache is False

        # Inference-only NEXTN MTP is allowed when actor.model.load_mtp=False
        # (sync_mtp stays False; external draft checkpoints remain rejected).
        inf_mtp_rollout = OmegaConf.merge(
            base_rollout,
            {
                "sglang": {
                    "speculative_algorithm": "NEXTN",
                    "speculative_num_steps": 3,
                    "speculative_eagle_topk": 1,
                    "speculative_num_draft_tokens": 4,
                }
            },
        )
        actor_no_mtp = OmegaConf.create(
            {
                "training_backend": "megatron",
                "model": {"model_type": "qwen3_5", "load_mtp": False},
            }
        )
        cfg_inf_mtp = validate_rollout_cfg(
            inf_mtp_rollout, OmegaConf.create({}), actor_no_mtp
        )
        assert cfg_inf_mtp.sync_mtp is False
        assert cfg_inf_mtp.sglang.speculative_algorithm == "NEXTN"
        assert cfg_inf_mtp.sglang.speculative_draft_model_path == "/m"
        assert cfg_inf_mtp.sglang.disable_radix_cache is False

        # Inference-only EAGLE without draft path or mamba strategy gets safe defaults.
        inf_eagle_rollout = OmegaConf.create(
            {
                "rollout_backend": "sglang",
                "return_logprobs": True,
                "model": {"model_path": "/m", "model_type": "qwen3_5"},
                "sglang": {"speculative_algorithm": "EAGLE"},
            }
        )
        cfg_inf_eagle = validate_rollout_cfg(
            inf_eagle_rollout, OmegaConf.create({}), actor_no_mtp
        )
        assert cfg_inf_eagle.sync_mtp is False
        assert cfg_inf_eagle.sglang.speculative_draft_model_path == "/m"
        assert cfg_inf_eagle.sglang.speculative_num_steps == 1
        assert cfg_inf_eagle.sglang.speculative_num_draft_tokens == 2
        assert cfg_inf_eagle.sglang.speculative_eagle_topk == 1
        assert cfg_inf_eagle.sglang.disable_radix_cache is True

        bad_draft = OmegaConf.merge(
            inf_mtp_rollout, {"sglang": {"speculative_draft_model_path": "/other"}}
        )
        with pytest.raises(AssertionError, match="external draft checkpoint"):
            validate_rollout_cfg(bad_draft, OmegaConf.create({}), actor_no_mtp)

        for bad_val_algo in ("STANDALONE", 123):
            bad_algo = OmegaConf.merge(
                inf_mtp_rollout, {"sglang": {"speculative_algorithm": bad_val_algo}}
            )
            with pytest.raises(AssertionError, match="NEXTN or its EAGLE alias"):
                validate_rollout_cfg(bad_algo, OmegaConf.create({}), actor_no_mtp)

        # Non-string env value or env under backend_type='engine' is rejected.
        bad_val = OmegaConf.create(base_rollout)
        bad_val.sglang.env = {"SGLANG_MM_PRECOMPUTE_HASH": 1}
        with pytest.raises(ValueError, match="must be a string"):
            validate_rollout_cfg(bad_val, OmegaConf.create({}))

        bad_engine = OmegaConf.create(base_rollout)
        bad_engine.sglang.backend_type = "engine"
        with pytest.raises(ValueError, match="backend_type='server'"):
            validate_rollout_cfg(bad_engine, OmegaConf.create({}))

        # SGLANG_TIMEOUT_KEEP_ALIVE is owned by session_server.engine_keep_alive_s.
        with pytest.raises(ValueError, match="SGLANG_TIMEOUT_KEEP_ALIVE"):
            validate_session_server_cfg(
                OmegaConf.create(
                    {
                        "session_server": {"enable": True},
                        "rollout": {
                            "rollout_backend": "sglang",
                            "sglang": {
                                "backend_type": "server",
                                "env": {"SGLANG_TIMEOUT_KEEP_ALIVE": "99"},
                            },
                        },
                    }
                )
            )

    def test_sglang_backends_env_and_lazy_io_struct(self, monkeypatch):
        import importlib
        import sys

        from omegaconf import OmegaConf

        from rlinf.workers.rollout.backend import RlinfContext
        from rlinf.workers.rollout.sglang import backends as backends_mod

        # Importing backends.py does not pull sglang.srt or io_struct.
        with monkeypatch.context() as scoped:
            for key in list(sys.modules):
                if key in (
                    "sglang",
                    "rlinf.workers.rollout.sglang.backends",
                    "rlinf.hybrid_engines.sglang.common.io_struct",
                ) or key.startswith("sglang."):
                    scoped.delitem(sys.modules, key, raising=False)
            scoped.setitem(sys.modules, "sglang", None)
            importlib.import_module("rlinf.workers.rollout.sglang.backends")
            assert "rlinf.hybrid_engines.sglang.common.io_struct" not in sys.modules

        captured_env: list[dict] = []

        class _FakeProcess:
            def __init__(self, *, extra_env=None, **kwargs):
                del kwargs
                captured_env.append(dict(extra_env or {}))

            def start(self):
                return None

            def get_control_url(self):
                return "http://127.0.0.1:19999"

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                del args, kwargs

            async def async_run_task_method(self, *args, **kwargs):
                del args, kwargs
                return None

        monkeypatch.setattr(backends_mod, "SGLangServerProcess", _FakeProcess)
        monkeypatch.setattr(backends_mod, "InferenceHTTPClient", _FakeClient)

        def _init_with(cfg_dict: dict):
            captured_env.clear()
            backend = backends_mod.SGLangServerBackend(
                server_args={"model_path": "/unused"},
                rlinf_ctx=RlinfContext(
                    parent_address="addr",
                    weight_reload=None,
                    placement=None,
                    cfg=OmegaConf.create(cfg_dict),
                    model_instance_id=0,
                ),
                acquire_free_port=lambda: 19999,
                log_info=lambda _msg: None,
                log_error=lambda _msg: None,
                server_type="srt",
                apply_rlinf_patch=False,
            )
            asyncio.run(backend.initialize())
            return captured_env[0]

        assert _init_with(
            {
                "session_server": {
                    "enable": True,
                    "engine_keep_alive_s": 120,
                    "use_media_urls": True,
                },
                "rollout": {
                    "sglang": {
                        "env": {
                            "SGLANG_MM_PRECOMPUTE_HASH": "1",
                            "REQUEST_TIMEOUT": "90",
                        }
                    }
                },
            }
        ) == {
            "SGLANG_MM_PRECOMPUTE_HASH": "1",
            "REQUEST_TIMEOUT": "90",
            "SGLANG_TIMEOUT_KEEP_ALIVE": "120",
            "SGLANG_MM_AVOID_RETOKENIZE": "1",
        }
        assert _init_with(
            {
                "session_server": {
                    "enable": True,
                    "engine_keep_alive_s": 120,
                    "use_media_urls": False,
                }
            }
        ) == {
            "SGLANG_TIMEOUT_KEEP_ALIVE": "120",
            "SGLANG_MM_AVOID_RETOKENIZE": "1",
        }

    def test_reward_video_processor_delegates_unknown_attributes(self):
        from rlinf.workers.rollout.sglang.video_processor import RewardVideoProcessor

        wrapped = RewardVideoProcessor(SimpleNamespace(image_token_id=42))
        assert wrapped.image_token_id == 42
        with pytest.raises(AttributeError):
            _ = RewardVideoProcessor.__new__(RewardVideoProcessor).image_token_id

    def test_http_client_empty_and_whitespace_200_sync_and_async(self, monkeypatch):
        import json
        import sys
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        import msgpack

        from rlinf.utils.http_client import InferenceHTTPClient

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path in ("/empty", "/release_memory_occupation", "/bin"):
                    body = b""
                    content_type = "text/plain"
                elif self.path == "/whitespace":
                    body = b"  \r\n\t "
                    content_type = "text/plain"
                elif self.path == "/msgpack":
                    body = msgpack.packb([{"ok": True}], use_bin_type=True)
                    content_type = "application/msgpack"
                else:
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    content_type = "application/json"
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        try:
            # Plain msgpack decoding works without optional msgspec installed.
            monkeypatch.setitem(sys.modules, "msgspec", None)
            with InferenceHTTPClient(base_url) as sync_client:
                assert sync_client.post("/empty", {}) == {}
                assert sync_client.post("/whitespace", {}) == {}
                assert sync_client.post("/release_memory_occupation", {}) == {}
                assert sync_client.post("/json", {}) == {"status": "ok"}
                assert sync_client.post("/msgpack", {}, response_msgpack=True) == [
                    {"ok": True}
                ]
                with pytest.raises(RuntimeError, match="expected a msgpack response"):
                    sync_client.post("/bin", {}, msgpack=True)
                with pytest.raises(
                    RuntimeError, match="Expected a msgpack rollout response"
                ):
                    sync_client.post("/bin", {}, response_msgpack=True)

            async def _run_async():
                async with InferenceHTTPClient(base_url) as client:
                    assert await client.async_post("/empty", {}) == {}
                    assert await client.async_post("/whitespace", {}) == {}
                    assert await client.async_release_memory_occupation() == {}
                    assert await client.async_post("/json", {}) == {"status": "ok"}
                    assert await client.async_post(
                        "/msgpack", {}, response_msgpack=True
                    ) == [{"ok": True}]
                    with pytest.raises(
                        RuntimeError, match="expected a msgpack response"
                    ):
                        await client.async_post("/empty", {}, msgpack=True)
                    with pytest.raises(
                        RuntimeError, match="Expected a msgpack rollout response"
                    ):
                        await client.async_post("/empty", {}, response_msgpack=True)

            asyncio.run(_run_async())
        finally:
            server.shutdown()
            server.server_close()

    def test_embodied_scheduler_run_task_method_unpacks_io_struct(self, monkeypatch):
        stubs = _ensure_embodied_sglang_stubs(monkeypatch)
        from rlinf.hybrid_engines.sglang.common import embodied_scheduler, io_struct

        def _assert_roundtrip(io_mod):
            monkeypatch.setattr(
                embodied_scheduler, "TaskMethodOutput", io_mod.TaskMethodOutput
            )
            sched = embodied_scheduler.Scheduler.__new__(embodied_scheduler.Scheduler)
            sched.echo = lambda a, b=0: {"sum": a + b}
            sched.falsy = lambda val=None: val
            for req, expected in (
                (
                    io_mod.TaskMethodInput(
                        method_name="echo", args=[3], kwargs={"b": 4}
                    ),
                    {"sum": 7},
                ),
                (
                    io_mod.TaskMethodInput(method_name="falsy", args=None, kwargs=None),
                    None,
                ),
                (io_mod.TaskMethodInput(method_name="falsy", args=[0]), 0),
                (io_mod.TaskMethodInput(method_name="falsy", args=[False]), False),
            ):
                batch = sched.run_task_method([req])
                assert batch.output.unpacked_result() == expected
                assert type(batch.output.unpacked_result()) is type(expected)

                async def _fake_forward(obj, _req=req, _batch=batch):
                    assert obj is _req
                    return _batch

                stubs.client_module.async_scheduler_client = SimpleNamespace(
                    server_args=SimpleNamespace(dp_size=1),
                    forward=_fake_forward,
                )
                actual = asyncio.run(
                    embodied_scheduler._SchedulerManager().run_task_method(req, None)
                )
                assert actual == expected and type(actual) is type(expected)

        _assert_roundtrip(io_struct)
        modern_io, _, _ = self._load_isolated_io_struct(
            monkeypatch, "_test_embodied_io_struct_msgspec", use_msgspec=True
        )
        assert modern_io._USE_MSGSPEC is True
        _assert_roundtrip(modern_io)

    def test_pin_bundled_cudart_supports_namespace_package(self, monkeypatch, tmp_path):
        import os
        import sys
        import types

        import rlinf.workers.rollout.sglang.process as proc_mod

        cu12_root = tmp_path / "nvidia" / "cuda_runtime"
        cu12_lib = cu12_root / "lib"
        cu12_lib.mkdir(parents=True)

        cu13_root = tmp_path / "nvidia" / "cu13"
        cu13_lib = cu13_root / "lib"
        cu13_lib.mkdir(parents=True)

        fake_nvidia = types.ModuleType("nvidia")
        fake_nvidia.__path__ = [str(tmp_path / "nvidia")]
        fake_cudart = types.ModuleType("nvidia.cuda_runtime")
        fake_cudart.__file__ = None
        fake_cudart.__path__ = [str(cu12_root)]
        fake_cu13 = types.ModuleType("nvidia.cu13")
        fake_cu13.__file__ = None
        fake_cu13.__path__ = [str(cu13_root)]
        fake_nvidia.cuda_runtime = fake_cudart
        fake_nvidia.cu13 = fake_cu13

        monkeypatch.setitem(sys.modules, "nvidia", fake_nvidia)
        monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")

        # CUDA 12.9+ PEP 420 namespace package (nvidia.cuda_runtime without __file__).
        with monkeypatch.context() as scoped:
            scoped.setitem(
                sys.modules,
                "torch",
                SimpleNamespace(version=SimpleNamespace(cuda="12.9")),
            )
            scoped.setitem(sys.modules, "nvidia.cuda_runtime", fake_cudart)
            scoped.setitem(sys.modules, "nvidia.cu13", None)
            with proc_mod._pin_bundled_cudart():
                assert (
                    os.environ["LD_LIBRARY_PATH"]
                    == f"{cu12_lib}{os.pathsep}/existing/lib"
                )
        assert os.environ["LD_LIBRARY_PATH"] == "/existing/lib"

        # Clean CUDA 13 wheel layout (nvidia/cu13/lib only; nvidia.cuda_runtime absent).
        with monkeypatch.context() as scoped:
            scoped.setitem(
                sys.modules,
                "torch",
                SimpleNamespace(version=SimpleNamespace(cuda="13.0")),
            )
            scoped.setitem(sys.modules, "nvidia.cu13", fake_cu13)
            scoped.setitem(sys.modules, "nvidia.cuda_runtime", None)
            with proc_mod._pin_bundled_cudart():
                assert (
                    os.environ["LD_LIBRARY_PATH"]
                    == f"{cu13_lib}{os.pathsep}/existing/lib"
                )
        assert os.environ["LD_LIBRARY_PATH"] == "/existing/lib"

        # CUDA 13 prefers nvidia.cu13 even when a stale CUDA 12 nvidia.cuda_runtime coexists.
        with monkeypatch.context() as scoped:
            scoped.setitem(
                sys.modules,
                "torch",
                SimpleNamespace(version=SimpleNamespace(cuda="13.0")),
            )
            scoped.setitem(sys.modules, "nvidia.cu13", fake_cu13)
            scoped.setitem(sys.modules, "nvidia.cuda_runtime", fake_cudart)
            with proc_mod._pin_bundled_cudart():
                assert (
                    os.environ["LD_LIBRARY_PATH"]
                    == f"{cu13_lib}{os.pathsep}/existing/lib"
                )
        assert os.environ["LD_LIBRARY_PATH"] == "/existing/lib"

    def test_sglang_sampling_params_passthrough_presence_penalty_and_stop_token_ids(
        self,
    ):
        from omegaconf import OmegaConf

        from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

        cfg = OmegaConf.create(
            {
                "do_sample": True,
                "temperature": 1.0,
                "top_k": 20,
                "top_p": 0.95,
                "repetition_penalty": 1.0,
                "max_new_tokens": 1024,
                "presence_penalty": 1.5,
                "stop_token_ids": [151645, "151643"],
            }
        )
        params = SGLangWorker.get_sampling_param_from_config(cfg)
        assert params["presence_penalty"] == 1.5
        assert params["stop_token_ids"] == [151645, 151643]

        cfg_empty = OmegaConf.create(
            {
                "do_sample": True,
                "temperature": 1.0,
                "top_k": 20,
                "top_p": 0.95,
                "repetition_penalty": 1.0,
                "max_new_tokens": 1024,
                "presence_penalty": 0.0,
                "stop_token_ids": [],
            }
        )
        params_empty = SGLangWorker.get_sampling_param_from_config(cfg_empty)
        assert "presence_penalty" not in params_empty
        assert "stop_token_ids" not in params_empty

        # Greedy decoding must not inherit presence_penalty, while still honoring stop_token_ids.
        cfg_greedy = OmegaConf.create(
            {
                "do_sample": False,
                "max_new_tokens": 512,
                "presence_penalty": 1.5,
                "stop_token_ids": [151645],
            }
        )
        params_greedy = SGLangWorker.get_sampling_param_from_config(cfg_greedy)
        assert "presence_penalty" not in params_greedy
        assert params_greedy["stop_token_ids"] == [151645]

        cfg_zero = OmegaConf.create(
            {
                "do_sample": False,
                "max_new_tokens": 512,
                "presence_penalty": 0.0,
                "stop_token_ids": None,
            }
        )
        params_zero = SGLangWorker.get_sampling_param_from_config(cfg_zero)
        assert "presence_penalty" not in params_zero
        assert "stop_token_ids" not in params_zero

        for invalid_stop_ids in ("151645", 151645, {"id": 1}, [151645, None], [True]):
            cfg_bad = OmegaConf.create(
                {
                    "do_sample": False,
                    "max_new_tokens": 512,
                    "stop_token_ids": invalid_stop_ids,
                }
            )
            with pytest.raises(TypeError):
                SGLangWorker.get_sampling_param_from_config(cfg_bad)

    def test_frozen_draft_scheduler_preservation(self, monkeypatch):
        import importlib.util
        import sys
        import types

        from omegaconf import OmegaConf

        # Scheduler tracks frozen draft model separately from _sync_draft_model.
        sched_mod_name = "rlinf.hybrid_engines.sglang.common.sgl_scheduler"
        prev_sched_mod = sys.modules.get(sched_mod_name)
        try:
            use_stubs = (
                importlib.util.find_spec("sglang.srt.managers.scheduler") is None
            )
        except ModuleNotFoundError:
            use_stubs = True
        try:
            with monkeypatch.context() as scoped:
                if use_stubs:
                    for name in (
                        "sglang",
                        "sglang.srt",
                        "sglang.srt.managers",
                        "sglang.srt.managers.io_struct",
                        "sglang.srt.managers.scheduler",
                    ):
                        scoped.setitem(sys.modules, name, types.ModuleType(name))

                    class _Req:
                        def __init__(self, tags=None):
                            self.tags = tags

                    sys.modules[
                        "sglang.srt.managers.io_struct"
                    ].ReleaseMemoryOccupationReqInput = _Req
                    sys.modules[
                        "sglang.srt.managers.io_struct"
                    ].ResumeMemoryOccupationReqInput = _Req
                    sys.modules["sglang.srt.managers.scheduler"].Scheduler = object
                    sys.modules[
                        "sglang.srt.managers.scheduler"
                    ].logger = logging.getLogger("test-sgl-sched")
                    sys.modules[
                        "sglang.srt.managers.scheduler"
                    ].run_scheduler_process = lambda *a, **kw: None
                    sys.modules.pop(sched_mod_name, None)

                from rlinf.hybrid_engines.sglang.common.sgl_scheduler import Scheduler

                m = object()
                assert (
                    Scheduler._resolve_draft_model(
                        SimpleNamespace(draft_runner=SimpleNamespace(model=m))
                    )
                    is m
                )
                assert (
                    Scheduler._resolve_draft_model(
                        SimpleNamespace(draft_model_runner=SimpleNamespace(model=m))
                    )
                    is m
                )
                assert (
                    Scheduler._resolve_draft_model(
                        SimpleNamespace(
                            draft_worker=SimpleNamespace(
                                draft_runner=SimpleNamespace(model=m)
                            )
                        )
                    )
                    is m
                )
                assert Scheduler._resolve_draft_model(SimpleNamespace()) is None

                events: list[tuple] = []
                fake_wu = types.ModuleType(
                    "sglang.srt.managers.scheduler_components.weight_updater"
                )
                fake_wu._export_static_state = lambda mod: (
                    events.append(("export", mod)) or "saved-static"
                )
                fake_wu._import_static_state = lambda mod, state: events.append(
                    ("import", mod, state)
                )
                scoped.setitem(
                    sys.modules,
                    "sglang.srt.managers.scheduler_components.weight_updater",
                    fake_wu,
                )

                target_emb = torch.tensor([1.0, 2.0])
                target_head = torch.tensor([3.0, 4.0])
                draft_emb = torch.zeros(2)
                draft_head = torch.zeros(2)

                target_model = SimpleNamespace(
                    get_embed_and_head=lambda: (target_emb, target_head),
                    state_dict=lambda: {"w": torch.ones(2)},
                )
                draft_model = SimpleNamespace(
                    get_embed_and_head=lambda: (draft_emb, draft_head)
                )

                sched = object.__new__(Scheduler)
                sched.offloaded_tags = {
                    "weights": False,
                    "kv_cache": False,
                    "cuda_graph": False,
                }
                sched.is_weight_offloaded = False
                sched.weight_reload = "sync"
                sched.server_args = SimpleNamespace(speculative_algorithm="NEXTN")
                sched._draft_model = draft_model
                sched._sync_draft_model = None
                sched._draft_shared_embed_head = (True, True)
                sched._draft_static_state = None
                sched.tp_worker = SimpleNamespace(
                    worker=SimpleNamespace(
                        model_runner=SimpleNamespace(model=target_model)
                    )
                )
                sched.weight_updater = SimpleNamespace(
                    release_memory_occupation=lambda req: "rel",
                    resume_memory_occupation=lambda req: "res",
                )

                sched.release_memory_occupation(SimpleNamespace(tags=["weights"]))
                assert sched._draft_static_state == "saved-static"
                sched.resume_memory_occupation(SimpleNamespace(tags=["weights"]))
                assert sched._draft_static_state is None
                assert events == [
                    ("export", draft_model),
                    ("import", draft_model, "saved-static"),
                ]

                # Shared embed+head (e.g. NEXTN / EAGLE) refreshes both decoupled copies.
                assert Scheduler._detect_shared_draft_embed_and_head(
                    target_model,
                    SimpleNamespace(
                        get_embed_and_head=lambda: (target_emb, target_head)
                    ),
                ) == (True, True)
                sched._sync_draft_embed_and_head()
                torch.testing.assert_close(draft_emb, target_emb)
                torch.testing.assert_close(draft_head, target_head)

                # Unshared draft (e.g. STANDALONE / Step3.5 MTP) never copies embed/head.
                standalone_emb = torch.full((2,), -9.0)
                standalone_head = torch.full((2,), -8.0)
                standalone_draft = SimpleNamespace(
                    get_embed_and_head=lambda: (standalone_emb, standalone_head)
                )
                sched._draft_shared_embed_head = (
                    Scheduler._detect_shared_draft_embed_and_head(
                        target_model, standalone_draft
                    )
                )
                assert sched._draft_shared_embed_head == (False, False)
                sched._draft_model = standalone_draft
                sched._sync_draft_embed_and_head()
                torch.testing.assert_close(standalone_emb, torch.full((2,), -9.0))
                torch.testing.assert_close(standalone_head, torch.full((2,), -8.0))

                # Embed-only sharing (e.g. full-vocab EAGLE3 / Gemma4 MTP) refreshes
                # decoupled embed while preserving an independent same-shape lm_head.
                eagle3_emb = torch.zeros(2)
                eagle3_head = torch.full((2,), -5.0)
                assert Scheduler._detect_shared_draft_embed_and_head(
                    target_model,
                    SimpleNamespace(
                        get_embed_and_head=lambda: (target_emb, eagle3_head)
                    ),
                ) == (True, False)
                sched._draft_shared_embed_head = (True, False)
                sched._draft_model = SimpleNamespace(
                    get_embed_and_head=lambda: (eagle3_emb, eagle3_head)
                )
                sched._sync_draft_embed_and_head()
                torch.testing.assert_close(eagle3_emb, target_emb)
                torch.testing.assert_close(eagle3_head, torch.full((2,), -5.0))

                # Pipeline-parallel None entries are skipped cleanly.
                pp_head = torch.zeros(2)
                sched._draft_shared_embed_head = (False, True)
                sched._draft_model = SimpleNamespace(
                    get_embed_and_head=lambda: (None, pp_head)
                )
                sched._sync_draft_embed_and_head()
                torch.testing.assert_close(pp_head, target_head)

                # init_rlinf_worker resolves _draft_model under weight_reload='cpu'.
                import rlinf.hybrid_engines.sglang.common.sgl_scheduler as sched_mod

                cpu_sched = object.__new__(Scheduler)
                cpu_sched._draft_model = None
                cpu_sched._sync_draft_model = None
                cpu_sched._tp_world = lambda: (1, 0)
                cpu_sched.server_args = SimpleNamespace(speculative_algorithm="NEXTN")
                cpu_sched.draft_worker = SimpleNamespace(
                    draft_runner=SimpleNamespace(model=draft_model)
                )
                cpu_sched.tp_worker = SimpleNamespace(
                    worker=SimpleNamespace(
                        model_runner=SimpleNamespace(model=target_model)
                    )
                )

                class _FakeWorker:
                    torch_platform = SimpleNamespace(synchronize=lambda: None)

                    def __init__(self, *a, **kw):
                        pass

                    def get_parent_rank(self):
                        return 0

                    def log_info(self, _msg):
                        pass

                scoped.setattr(sched_mod, "Worker", _FakeWorker)
                cpu_sched.init_rlinf_worker(
                    parent_address=None,
                    weight_reload="cpu",
                    placement=None,
                    config=OmegaConf.create({"rollout": {"sglang": {}}}),
                    model_instance_id=0,
                )
                assert cpu_sched._draft_model is draft_model
                assert cpu_sched._sync_draft_model is None

                # Under weight_reload='cpu', draft requirements come from THIS
                # scheduler's server_args, not root cfg.rollout (e.g. a non-speculative
                # rollout_judge alongside an MTP policy rollout must not crash, while
                # a speculative solid rollout missing its draft model must fail fast).
                for (
                    server_alg,
                    root_alg,
                    root_sync_mtp,
                    draft_w,
                    should_raise,
                ) in (
                    (None, "NEXTN", True, None, False),
                    ("NGRAM", "NEXTN", True, SimpleNamespace(), False),
                    ("NEXTN", None, False, SimpleNamespace(), True),
                    ("NEXTN", None, False, None, True),
                ):
                    fresh_sched = object.__new__(Scheduler)
                    fresh_sched._draft_model = None
                    fresh_sched._sync_draft_model = None
                    fresh_sched._tp_world = lambda: (1, 0)
                    fresh_sched.server_args = SimpleNamespace(
                        speculative_algorithm=server_alg
                    )
                    fresh_sched.draft_worker = draft_w
                    fresh_sched.tp_worker = SimpleNamespace(
                        worker=SimpleNamespace(
                            model_runner=SimpleNamespace(model=target_model)
                        )
                    )
                    cfg_alg = OmegaConf.create(
                        {
                            "rollout": {
                                "sync_mtp": root_sync_mtp,
                                "sglang": {"speculative_algorithm": root_alg},
                            }
                        }
                    )
                    if should_raise:
                        with pytest.raises(
                            AttributeError, match="Unable to locate draft model"
                        ):
                            fresh_sched.init_rlinf_worker(
                                parent_address=None,
                                weight_reload="cpu",
                                placement=None,
                                config=cfg_alg,
                                model_instance_id=0,
                            )
                    else:
                        fresh_sched.init_rlinf_worker(
                            parent_address=None,
                            weight_reload="cpu",
                            placement=None,
                            config=cfg_alg,
                            model_instance_id=0,
                        )
                        assert fresh_sched._draft_model is None

                # sync_mtp=True requires a draft model even if server_args lacks spec alg.
                sync_sched = object.__new__(Scheduler)
                sync_sched.server_args = SimpleNamespace(speculative_algorithm=None)
                sync_sched.draft_worker = None
                with pytest.raises(
                    AttributeError, match="Unable to locate draft model"
                ):
                    sync_sched._resolve_required_draft_model(require=True)
        finally:
            if use_stubs:
                if prev_sched_mod is None:
                    sys.modules.pop(sched_mod_name, None)
                else:
                    sys.modules[sched_mod_name] = prev_sched_mod


def _materialize_tensors_gloo_worker(rank: int, world_size: int, store_path: str):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Partial, Replicate, Shard, distribute_tensor

    from rlinf.utils.utils import materialize_tensors

    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    try:
        mesh_1d = init_device_mesh("cpu", (world_size,))
        mesh_no_shard = init_device_mesh("cpu", (world_size, 1))

        torch.manual_seed(42)
        src_even_d0 = torch.randn(6, 4, dtype=torch.float32)
        src_uneven_d0 = torch.randn(5, 3, dtype=torch.float32)
        src_tiny_d0 = torch.randn(2, 5, dtype=torch.float32)  # N < world_size=3
        src_even_d1 = torch.randn(4, 6, dtype=torch.float32)
        src_uneven_d1 = torch.randn(2, 5, dtype=torch.float32)
        src_int_d0 = torch.arange(15, dtype=torch.int64).reshape(5, 3)
        src_repl = torch.randn(4, 4, dtype=torch.float32)
        src_no_shard = torch.randn(4, 3, dtype=torch.float32)
        src_zero = torch.empty(0, 4, dtype=torch.float32)
        src_plain = torch.randn(3, 3, dtype=torch.float32)
        src_partial_local = torch.full((3, 3), float(rank + 1), dtype=torch.float32)

        dt_even_d0 = distribute_tensor(src_even_d0, mesh_1d, [Shard(0)])
        dt_uneven_d0 = distribute_tensor(src_uneven_d0, mesh_1d, [Shard(0)])
        dt_tiny_d0 = distribute_tensor(src_tiny_d0, mesh_1d, [Shard(0)])
        dt_even_d1 = distribute_tensor(src_even_d1, mesh_1d, [Shard(1)])
        dt_uneven_d1 = distribute_tensor(src_uneven_d1, mesh_1d, [Shard(1)])
        dt_int_d0 = distribute_tensor(src_int_d0, mesh_1d, [Shard(0)])
        dt_repl = distribute_tensor(src_repl, mesh_1d, [Replicate()])
        dt_no_shard = distribute_tensor(
            src_no_shard, mesh_no_shard, [Replicate(), Shard(0)]
        )
        dt_zero = distribute_tensor(src_zero, mesh_1d, [Shard(0)])
        dt_partial = torch.distributed.tensor.DTensor.from_local(
            src_partial_local, mesh_1d, [Partial()]
        )

        inputs = [
            dt_even_d0,
            dt_uneven_d0,
            dt_tiny_d0,
            dt_even_d1,
            dt_uneven_d1,
            dt_int_d0,
            dt_repl,
            dt_no_shard,
            dt_zero,
            src_plain,
            dt_partial,
        ]
        target_dtypes = [torch.float16] * len(inputs)

        # Count coalesced all_gather_into_tensor invocations: all 6 single-dim
        # Shard tensors on mesh_1d must coalesce into one collective call.
        orig_all_gather = dist.all_gather_into_tensor
        gather_calls = 0

        def _counting_all_gather(*args, **kwargs):
            nonlocal gather_calls
            gather_calls += 1
            assert args[0].dtype == torch.uint8 and args[1].dtype == torch.uint8, (
                f"Expected raw uint8 views for all_gather_into_tensor, got "
                f"{args[0].dtype} and {args[1].dtype}"
            )
            return orig_all_gather(*args, **kwargs)

        dist.all_gather_into_tensor = _counting_all_gather
        try:
            outputs = materialize_tensors(inputs, dtypes=target_dtypes)
        finally:
            dist.all_gather_into_tensor = orig_all_gather

        assert gather_calls == 1, f"Expected 1 coalesced all_gather, got {gather_calls}"

        expected = [
            src_even_d0.to(torch.float16),
            src_uneven_d0.to(torch.float16),
            src_tiny_d0.to(torch.float16),
            src_even_d1.to(torch.float16),
            src_uneven_d1.to(torch.float16),
            src_int_d0,  # non-floating keeps int64
            src_repl.to(torch.float16),
            src_no_shard.to(torch.float16),
            src_zero.to(torch.float16),
            src_plain.to(torch.float16),
            torch.full(
                (3, 3), float(sum(range(1, world_size + 1))), dtype=torch.float16
            ),
        ]
        assert len(outputs) == len(expected)
        for idx, (got, exp) in enumerate(zip(outputs, expected)):
            assert got.dtype == exp.dtype, f"Index {idx}: {got.dtype} != {exp.dtype}"
            assert got.shape == exp.shape, f"Index {idx}: {got.shape} != {exp.shape}"
            assert torch.equal(got, exp), f"Index {idx}: values differ"

        # Non-sender discard_output=True must still complete collectives and return None entries.
        discarded = materialize_tensors(
            inputs, dtypes=target_dtypes, discard_output=True
        )
        assert discarded == [None] * len(inputs)

        # Verify divide_model_to_bucket uses global target-dtype bytes without world_size overcounting.
        from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

        mgr = FSDPModelManager.__new__(FSDPModelManager)
        # 2 tensors x (6*4 elems * 2 bytes fp16 = 48 B) = 96 B -> fits in one 100 B bucket
        # (old buggy formula counted 6*4*4*3 = 288 B per tensor -> 2 buckets).
        mgr.bucket_capacity = 100
        sd = {"w0": dt_even_d0, "w1": dt_even_d0}
        buckets = mgr.divide_model_to_bucket(sd, dtype=torch.float16)
        assert len(buckets) == 1, (
            f"Expected 1 bucket at 100B capacity, got {len(buckets)}"
        )
        assert set(buckets[0].keys()) == {"w0", "w1"}

        # Verify flush-before-overflow isolates an oversized tensor into its own bucket.
        src_huge = torch.randn(25, 4, dtype=torch.float32)  # 200 B in fp16
        dt_huge = distribute_tensor(src_huge, mesh_1d, [Shard(0)])
        isolated = mgr.divide_model_to_bucket(
            {"small0": dt_even_d0, "huge": dt_huge, "small1": dt_even_d0},
            dtype=torch.float16,
        )
        assert [list(b.keys()) for b in isolated] == [
            ["small0"],
            ["huge"],
            ["small1"],
        ]

        # Verify large Shard(0) direct path (even + uneven) and bounded recv_buf sub-chunking.
        import rlinf.utils.utils as utils_mod

        orig_direct = utils_mod._COALESCE_DIRECT_BYTES
        orig_max_recv = utils_mod._COALESCE_MAX_RECV_BYTES
        # 48 B threshold: dt_even_d0 (48 B), dt_huge (200 B, uneven 25/3), and dt_fp8 (48 B)
        # take direct path (gathering via raw uint8 views); remaining Shard tensors split across
        # bounded 48 B recv_buf sub-batches.
        src_fp8 = torch.randn(12, 4, dtype=torch.float32).to(torch.float8_e4m3fn)
        # Construct via from_local because Gloo scatter itself rejects float8_e4m3fn;
        # materialize_tensors succeeds because Phase 2a gathers raw uint8 views.
        dt_fp8 = torch.distributed.tensor.DTensor.from_local(
            src_fp8.chunk(world_size, dim=0)[rank].contiguous(),
            mesh_1d,
            [Shard(0)],
            shape=src_fp8.shape,
            stride=src_fp8.stride(),
        )
        utils_mod._COALESCE_DIRECT_BYTES = 48
        utils_mod._COALESCE_MAX_RECV_BYTES = 48
        gather_calls = 0
        dist.all_gather_into_tensor = _counting_all_gather
        try:
            mixed_inputs = [
                dt_even_d0,
                dt_huge,
                dt_fp8,
                dt_uneven_d0,
                dt_tiny_d0,
                dt_even_d1,
            ]
            mixed_dtypes = [
                torch.float16,
                torch.float16,
                None,
                torch.float16,
                torch.float16,
                torch.float16,
            ]
            mixed_out = materialize_tensors(mixed_inputs, dtypes=mixed_dtypes)
            mixed_discard = materialize_tensors(
                mixed_inputs, dtypes=mixed_dtypes, discard_output=True
            )
        finally:
            dist.all_gather_into_tensor = orig_all_gather
            utils_mod._COALESCE_DIRECT_BYTES = orig_direct
            utils_mod._COALESCE_MAX_RECV_BYTES = orig_max_recv

        # 3 direct gathers + >=2 bounded coalesced sub-batches (x2 for discard_output=True).
        assert gather_calls >= 10, (
            f"Expected direct + sub-batched gathers >= 10, got {gather_calls}"
        )
        assert mixed_discard == [None] * len(mixed_inputs)
        for idx, (got, exp) in enumerate(
            zip(
                mixed_out,
                [
                    src_even_d0.to(torch.float16),
                    src_huge.to(torch.float16),
                    src_fp8,
                    src_uneven_d0.to(torch.float16),
                    src_tiny_d0.to(torch.float16),
                    src_even_d1.to(torch.float16),
                ],
            )
        ):
            assert got.is_contiguous(), f"Direct/sub-batch output {idx} not contiguous"
            assert got.shape == exp.shape and got.dtype == exp.dtype
            assert torch.equal(got.view(torch.uint8), exp.view(torch.uint8)), (
                f"Direct/sub-batch mismatch at index {idx}"
            )

        # Exercise BucketWeightSyncer's iter_named_tensor_buckets with real DTensors
        # including flush-before-overflow bucket isolation.
        bucketed = {}
        dt_items = [
            ("even_d0", dt_even_d0),
            ("huge", dt_huge),
            ("uneven_d0", dt_uneven_d0),
            ("even_d1", dt_even_d1),
            ("int_d0", dt_int_d0),
            ("repl", dt_repl),
        ]
        yielded_key_groups = []
        for b in iter_named_tensor_buckets(
            dt_items,
            policy_step=3,
            version=7,
            bucket_size=100,
            bucket_device="cpu",
            dtype_resolver=lambda _k, dt: (
                torch.float16 if dt.is_floating_point else dt
            ),
        ):
            payload_keys = [
                k
                for k in b
                if k
                not in (
                    BucketWeightSyncer._TOTAL_BUCKETS_KEY,
                    BucketWeightSyncer._SYNCER_POLICY_STEP_KEY,
                    BucketWeightSyncer._SYNCER_VERSION_KEY,
                )
            ]
            yielded_key_groups.append(payload_keys)
            for k in payload_keys:
                bucketed[k] = b[k]
        assert yielded_key_groups[0] == ["even_d0"]
        assert yielded_key_groups[1] == ["huge"]
        assert torch.equal(bucketed["even_d0"], src_even_d0.to(torch.float16))
        assert torch.equal(bucketed["huge"], src_huge.to(torch.float16))
        assert torch.equal(bucketed["uneven_d0"], src_uneven_d0.to(torch.float16))
        assert torch.equal(bucketed["even_d1"], src_even_d1.to(torch.float16))
        assert torch.equal(bucketed["int_d0"], src_int_d0)
        assert torch.equal(bucketed["repl"], src_repl.to(torch.float16))

        # Verify requires_grad=True inputs return detached tensors across all 3 phases.
        grad_plain_same = torch.randn(3, 3, dtype=torch.float32, requires_grad=True)
        grad_plain_cast = torch.randn(3, 3, dtype=torch.float32, requires_grad=True)
        grad_repl = torch.nn.Parameter(dt_repl.detach().clone(), requires_grad=True)
        grad_shard = torch.nn.Parameter(dt_even_d0.detach().clone(), requires_grad=True)
        grad_partial = torch.nn.Parameter(
            dt_partial.detach().clone(), requires_grad=True
        )
        grad_outputs = materialize_tensors(
            [grad_plain_same, grad_plain_cast, grad_repl, grad_shard, grad_partial],
            dtypes=[None, torch.float16, torch.float16, torch.float16, torch.float16],
        )
        for idx, out in enumerate(grad_outputs):
            assert not out.requires_grad and out.grad_fn is None, (
                f"Expected detached output at index {idx}, got requires_grad={out.requires_grad}, grad_fn={out.grad_fn}"
            )

        # Non-tensor input raises TypeError before accessing tensor attributes.
        with pytest.raises(TypeError, match="Expected torch.Tensor or DTensor"):
            materialize_tensors([None])  # type: ignore[list-item]

        # Mismatched local shard shape fails fast with ValueError instead of silent asymmetric fallback.
        bad_dt = torch.distributed.tensor.DTensor.from_local(
            torch.zeros(1, 4), mesh_1d, [Shard(0)], shape=(6, 4), stride=(4, 1)
        )
        with pytest.raises(ValueError, match="Sharded DTensor at index 0"):
            materialize_tensors([bad_dt])
    finally:
        dist.destroy_process_group()


def test_materialize_tensors_coalesced_dtensor_and_bucket_sizing(tmp_path):
    """Real 3-rank Gloo DTensor test for coalesced all-gather and bucket byte sizing."""
    import multiprocessing as mp

    store_path = str(tmp_path / "filestore")
    ctx = mp.get_context("spawn")
    world_size = 3
    procs = [
        ctx.Process(
            target=_materialize_tensors_gloo_worker,
            args=(rank, world_size, store_path),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0, f"Worker failed with exitcode={proc.exitcode}"


def test_fsdp_actor_sync_model_to_rollout_clear_memory_policy(monkeypatch):
    """Disaggregated non-offload and offload paths must skip redundant clear_memory."""
    import inspect

    import rlinf.workers.actor.fsdp_actor_worker as fsdp_actor_mod

    clear_calls: list[bool] = []
    offload_calls: list[int] = []
    monkeypatch.setattr(
        fsdp_actor_mod, "clear_memory", lambda sync=True: clear_calls.append(sync)
    )
    FSDPActor = fsdp_actor_mod.FSDPActor

    def _make_worker(*, is_disaggregated: bool, enable_offload: bool):
        worker = FSDPActor.__new__(FSDPActor)
        worker._cfg = OmegaConf.create({})
        worker._rollout_group_name = "RolloutGroup"
        worker.enable_offload = enable_offload
        worker.is_disaggregated = is_disaggregated
        worker.is_optimizer_offloaded = True
        worker.is_weight_offloaded = False
        worker._weight_dst_rank_in_rollout = [(0, 0)] if is_disaggregated else (0, 0)
        worker.get_model_state_dict = lambda **kwargs: {"w": torch.zeros(2)}
        worker.send_hf_weights = lambda *args, **kwargs: None
        worker.offload_param_and_grad = lambda: offload_calls.append(1)
        return worker

    # Disaggregated without offload: no clear_memory needed.
    inspect.unwrap(FSDPActor.sync_model_to_rollout)(
        _make_worker(is_disaggregated=True, enable_offload=False)
    )
    assert clear_calls == []
    assert offload_calls == []

    # Offload enabled: offload_param_and_grad owns cleanup; no duplicate clear_memory.
    inspect.unwrap(FSDPActor.sync_model_to_rollout)(
        _make_worker(is_disaggregated=False, enable_offload=True)
    )
    assert offload_calls == [1]
    assert clear_calls == []

    # Collocated without offload: still reclaims IPC handles and cached GPU blocks.
    inspect.unwrap(FSDPActor.sync_model_to_rollout)(
        _make_worker(is_disaggregated=False, enable_offload=False)
    )
    assert clear_calls == [False]


def test_iter_named_tensor_buckets_releases_materialized_tensors_before_yield():
    """iter_named_tensor_buckets must not retain gathered tensors across yield."""
    import gc
    import weakref

    w1 = torch.randn(64, 64, dtype=torch.float32)
    w2 = torch.randn(64, 64, dtype=torch.float32)
    gen = iter_named_tensor_buckets(
        [("w1", w1), ("w2", w2)],
        policy_step=0,
        version=1,
        bucket_size=1024,
        bucket_device="cpu",
        dtype_resolver=lambda _k, _dt: torch.float16,
    )
    bucket0 = next(gen)
    ref_w1 = weakref.ref(bucket0["w1"])
    del bucket0
    gc.collect()
    assert ref_w1() is None, (
        "iter_named_tensor_buckets retained materialized tensor across yield"
    )
    gen.close()


def test_copy_tensors_batched_groups_by_dtype_pair(monkeypatch):
    """_copy_tensors_batched must group mixed (dst, src) dtypes into homogeneous launches."""
    from rlinf.utils.utils import _copy_tensors_batched

    seen_dtype_pairs: list[set[tuple[torch.dtype, torch.dtype]]] = []
    orig_foreach_copy = torch._foreach_copy_

    def _recording_foreach_copy(dsts, srcs):
        seen_dtype_pairs.append({(d.dtype, s.dtype) for d, s in zip(dsts, srcs)})
        return orig_foreach_copy(dsts, srcs)

    monkeypatch.setattr(torch, "_foreach_copy_", _recording_foreach_copy)

    srcs = [
        torch.randn(8, dtype=torch.float32),
        torch.randn(8, dtype=torch.bfloat16),
        torch.randn(12, dtype=torch.float32),
        torch.arange(6, dtype=torch.int64),
    ]
    dsts = [
        torch.empty(8, dtype=torch.float16),
        torch.empty(8, dtype=torch.float16),
        torch.empty(12, dtype=torch.float16),
        torch.empty(6, dtype=torch.int64),
    ]
    _copy_tensors_batched(dsts, srcs)

    # Only the 2-element (float16, float32) group launches _foreach_copy_; singletons copy directly.
    assert seen_dtype_pairs == [{(torch.float16, torch.float32)}]
    for dst, src in zip(dsts, srcs):
        assert torch.equal(dst, src.to(dst.dtype))


if __name__ == "__main__":
    unittest.main()


def test_prefix_expo_ft_patch_sync_publishes_online_editor_and_target_critics():
    from rlinf.algorithms.prefix_off_policy.base import rollout_actor_target_critic
    from rlinf.models.embodiment.mlp_policy.prefix_mlp_policy import PrefixPolicy

    device = _get_cuda_device()
    online = PrefixPolicy(
        prefix_dim=2,
        proprio_dim=1,
        action_dim=2,
        num_action_chunks=1,
        ref_num_action_chunks=1,
        actor_head_cfg={"name": "residual_mlp", "hidden_dims": [4], "edit_scale": 0.02},
        critic_head_cfg={"name": "multi_q_mlp", "hidden_dims": [4], "num_q_heads": 2},
    ).to(device)
    target, receiver = copy.deepcopy(online), copy.deepcopy(online)
    transport = _InMemoryDuplexTransport()
    sender_syncer, receiver_syncer = [
        PatchWeightSyncer(
            snapshot_device="cpu",
            transport_device="cpu",
            delta_encoding=True,
            compression_algorithm="none",
        )
        for _ in range(2)
    ]

    async def run():
        await _init_patch_syncers(
            sender_syncer, receiver_syncer, online, receiver, transport
        )
        with torch.no_grad():
            for parameter in online.parameters():
                parameter.add_(2)
            for parameter in target.parameters():
                parameter.sub_(3)
        state = rollout_actor_target_critic(online.state_dict(), target.state_dict())
        await sender_syncer.sync(
            state,
            transport.sender_send,
            policy_step=12,
            version=12,
        )
        assert await receiver_syncer.apply(receiver, transport.receiver_recv) == 12
        for name, value in receiver.state_dict().items():
            torch.testing.assert_close(value, state[name])

    asyncio.run(run())


def test_patch_weight_syncer_reuses_full_init_buckets_and_coalesces_create_patch(
    monkeypatch,
):
    """Full init_sync reuses bucket tensors and create_patch coalesces materialize_tensors."""
    import gc
    import weakref

    from rlinf.hybrid_engines.weight_syncer import patch_syncer as patch_syncer_mod

    device = _get_cuda_device()
    materialize_batches: list[int] = []
    uncoalesced_sender_calls: list[int] = []
    sender_model = _make_value_head_model(device)
    receiver_model = _make_value_head_model(device)
    sender_state = sender_model.state_dict()
    sender_tensor_ids = {id(t) for t in sender_state.values()}
    orig_materialize_tensors = patch_syncer_mod.materialize_tensors
    orig_materialize_tensor = patch_syncer_mod.materialize_tensor

    def _recording_materialize_tensors(tensors, **kwargs):
        materialize_batches.append(len(tensors))
        return orig_materialize_tensors(tensors, **kwargs)

    def _recording_materialize_tensor(tensor):
        if id(tensor) in sender_tensor_ids:
            uncoalesced_sender_calls.append(id(tensor))
        return orig_materialize_tensor(tensor)

    monkeypatch.setattr(
        patch_syncer_mod, "materialize_tensors", _recording_materialize_tensors
    )
    monkeypatch.setattr(
        patch_syncer_mod, "materialize_tensor", _recording_materialize_tensor
    )

    transport = _InMemoryDuplexTransport()
    sender_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        init_sync_enabled=True,
        init_sync_prefixes=None,
    )
    receiver_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        init_sync_enabled=True,
        init_sync_prefixes=None,
    )

    async def _run() -> None:
        await asyncio.gather(
            sender_syncer.init_sender(
                sender_state,
                list(sender_state.keys()),
                transport.sender_send,
                transport.sender_recv,
            ),
            receiver_syncer.init_receiver(
                receiver_model.state_dict(),
                transport.receiver_recv,
                transport.receiver_send,
            ),
        )
        assert materialize_batches == []
        assert uncoalesced_sender_calls == []
        for k, v in sender_state.items():
            torch.testing.assert_close(receiver_model.state_dict()[k], v)

        with torch.no_grad():
            for p in sender_model.parameters():
                p.add_(1.5)
        await sender_syncer.sync(
            sender_state, transport.sender_send, policy_step=3, version=3
        )
        assert await receiver_syncer.apply(receiver_model, transport.receiver_recv) == 3
        assert materialize_batches == [len(sender_state)]
        assert uncoalesced_sender_calls == []
        for k, v in sender_state.items():
            torch.testing.assert_close(receiver_model.state_dict()[k], v)

    asyncio.run(_run())

    # Suspended _iter_materialized_chunks must not retain gathered tensors across yield.
    assert sender_syncer.patch_builder is not None
    clone_state = {k: v.clone() for k, v in sender_state.items()}
    gen = sender_syncer.patch_builder._iter_materialized_chunks(clone_state)
    chunk = next(gen)
    ref0 = weakref.ref(chunk[0][2])
    del clone_state[chunk[0][1]]
    chunk[0] = (0, "", None)
    gc.collect()
    assert ref0() is None
    gen.close()


def test_patch_weight_syncer_partial_init_prefixes_coalesce_remaining_keys(monkeypatch):
    """Partial init_sync_prefixes reuses synced keys and coalesces only remaining keys."""
    from rlinf.hybrid_engines.weight_syncer import patch_syncer as patch_syncer_mod

    device = _get_cuda_device()
    materialize_batches: list[int] = []
    uncoalesced_sender_calls: list[int] = []
    sender_model = _make_value_head_model(device)
    receiver_model = copy.deepcopy(sender_model)
    sender_state = sender_model.state_dict()
    sender_tensor_ids = {id(t) for t in sender_state.values()}
    orig_materialize_tensors = patch_syncer_mod.materialize_tensors
    orig_materialize_tensor = patch_syncer_mod.materialize_tensor

    def _recording_materialize_tensors(tensors, **kwargs):
        materialize_batches.append(len(tensors))
        return orig_materialize_tensors(tensors, **kwargs)

    def _recording_materialize_tensor(tensor):
        if id(tensor) in sender_tensor_ids:
            uncoalesced_sender_calls.append(id(tensor))
        return orig_materialize_tensor(tensor)

    monkeypatch.setattr(
        patch_syncer_mod, "materialize_tensors", _recording_materialize_tensors
    )
    monkeypatch.setattr(
        patch_syncer_mod, "materialize_tensor", _recording_materialize_tensor
    )

    transport = _InMemoryDuplexTransport()
    sender_partial = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        init_sync_enabled=True,
        init_sync_prefixes=["value_head"],
    )
    receiver_partial = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        init_sync_enabled=True,
        init_sync_prefixes=["value_head"],
    )

    async def _run() -> None:
        await asyncio.gather(
            sender_partial.init_sender(
                sender_state,
                list(sender_state.keys()),
                transport.sender_send,
                transport.sender_recv,
            ),
            receiver_partial.init_receiver(
                receiver_model.state_dict(),
                transport.receiver_recv,
                transport.receiver_send,
            ),
        )
        expected_remaining = sum(
            1
            for k in sender_state
            if not (k == "value_head" or k.startswith("value_head."))
        )
        assert materialize_batches == [expected_remaining]
        assert uncoalesced_sender_calls == []

    asyncio.run(_run())

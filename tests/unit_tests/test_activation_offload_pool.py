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

import gc
import time

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from rlinf.hybrid_engines.fsdp.utils import (
    _PinnedActivationPool,
    activation_cpu_offload_context,
    clear_pinned_activation_pool,
)


def _cpu_slab_allocator(num_bytes: int) -> torch.Tensor:
    return torch.empty(num_bytes, dtype=torch.uint8, device="cpu")


def test_pinned_pool_reuses_slabs_under_variable_sizes():
    slab_bytes = 4 * 1024 * 1024  # 4 MiB
    max_pool_bytes = 8 * 1024 * 1024  # 8 MiB (at most 2 slabs)
    pool = _PinnedActivationPool(
        max_pool_bytes=max_pool_bytes,
        slab_bytes=slab_bytes,
        slab_allocator=_cpu_slab_allocator,
    )

    # Simulate 30 micro-batches with distinct odd/variable tensor sizes.
    for step in range(30):
        live = []
        for layer in range(4):
            # Unique size per (step, layer) in [0.9 MiB, 1.8 MiB]
            rows = 450 + ((step * 17 + layer * 31) % 450)
            shape = torch.Size([rows, 1024])
            alloc = pool.try_allocate(shape, torch.bfloat16)
            assert alloc is not None
            slab, view = alloc
            assert view.shape == shape
            assert view.dtype == torch.bfloat16
            view.fill_(float(step + layer))
            live.append((slab, view, float(step + layer)))

        # Verify no slab aliasing corrupted earlier views in the same batch.
        for _, view, expected in live:
            assert float(view[0, 0]) == expected
            assert float(view[-1, -1]) == expected

        # Release all leases from this micro-batch.
        for slab, _, _ in live:
            pool.release_slab_lease(slab)

        assert pool.allocated_bytes <= max_pool_bytes

    assert pool.allocated_slabs == 2
    assert pool.slab_reuses > 20
    assert pool.alloc_fallbacks == 0
    # One slab stays as _current_slab (offset=0, active_leases=0) and one is in _free_slabs.
    assert pool.free_slab_count == 1
    assert pool._current_slab is not None
    assert pool._current_slab.active_leases == 0
    assert pool._current_slab.offset == 0


def test_pinned_pool_handles_oversized_and_exhaustion_fallbacks():
    slab_bytes = 2 * 1024 * 1024  # 2 MiB
    max_pool_bytes = 4 * 1024 * 1024  # 4 MiB (2 slabs)
    pool = _PinnedActivationPool(
        max_pool_bytes=max_pool_bytes,
        slab_bytes=slab_bytes,
        slab_allocator=_cpu_slab_allocator,
    )

    # Oversized tensor (> 2 MiB) cleanly falls back (returns None).
    assert pool.try_allocate(torch.Size([1024, 1024]), torch.float32) is None
    assert pool.alloc_fallbacks == 1

    # Exhaust both slabs simultaneously (3 x 1.5 MiB: first 2 fit in 2 slabs, 3rd spills).
    a1 = pool.try_allocate(torch.Size([768, 1024]), torch.bfloat16)
    a2 = pool.try_allocate(torch.Size([768, 1024]), torch.bfloat16)
    a3 = pool.try_allocate(torch.Size([768, 1024]), torch.bfloat16)
    assert a1 is not None
    assert a2 is not None
    assert a3 is None
    assert pool.allocated_bytes == max_pool_bytes
    assert pool.alloc_fallbacks == 2

    # Releasing a1 & a2 makes both slabs reusable again.
    pool.release_slab_lease(a1[0])
    pool.release_slab_lease(a2[0])

    a4 = pool.try_allocate(torch.Size([768, 1024]), torch.bfloat16)
    assert a4 is not None
    assert pool.allocated_bytes == max_pool_bytes
    pool.release_slab_lease(a4[0])


def test_pinned_pool_supports_multiple_dtypes():
    pool = _PinnedActivationPool(
        max_pool_bytes=4 * 1024 * 1024,
        slab_bytes=2 * 1024 * 1024,
        slab_allocator=_cpu_slab_allocator,
    )
    dtypes = [
        torch.float32,
        torch.bfloat16,
        torch.float16,
        torch.int64,
        torch.int32,
        torch.bool,
    ]
    leases = []
    for dt in dtypes:
        alloc = pool.try_allocate(torch.Size([64, 128]), dt)
        assert alloc is not None
        slab, view = alloc
        assert view.dtype == dt
        assert view.shape == torch.Size([64, 128])
        leases.append(slab)
    for slab in leases:
        pool.release_slab_lease(slab)


class _ToyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exercise non-contiguous transpose as well as standard activations.
        h = torch.relu(self.fc1(x))
        h_t = h.transpose(0, 1)
        out = self.fc2(h_t.transpose(0, 1))
        return x + out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_activation_offload_exact_gradients_and_bounded_memory():
    clear_pinned_activation_pool()
    device = torch.device("cuda:0")
    dim = 1024
    num_layers = 6

    torch.manual_seed(123)
    ref_blocks = nn.ModuleList([_ToyBlock(dim) for _ in range(num_layers)]).to(
        device=device, dtype=torch.bfloat16
    )
    pool_blocks = nn.ModuleList([_ToyBlock(dim) for _ in range(num_layers)]).to(
        device=device, dtype=torch.bfloat16
    )
    pool_blocks.load_state_dict(ref_blocks.state_dict())

    # 32 MiB pool with 8 MiB slabs; tensors are ~2-4 MiB each so slabs pack & recycle.
    pool = _PinnedActivationPool(
        max_pool_bytes=32 * 1024 * 1024,
        slab_bytes=8 * 1024 * 1024,
    )

    seq_lens = [1024, 1317, 1599, 1877, 1111, 2048, 1433, 1721]
    for seq_len in seq_lens:
        x_ref = torch.randn(
            seq_len, dim, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        x_pool = x_ref.detach().clone().requires_grad_(True)

        # Reference (no offload)
        h_ref = x_ref
        for blk in ref_blocks:
            h_ref = checkpoint(blk, h_ref, use_reentrant=False)
        loss_ref = h_ref.float().pow(2).mean()
        loss_ref.backward()

        # Reusable pinned offload pool
        with activation_cpu_offload_context(
            enabled=True,
            pin_memory=True,
            min_bytes=1024 * 1024,
            gpu_memory_threshold_bytes=0,
            pinned_pool=pool,
        ):
            h_pool = x_pool
            for blk in pool_blocks:
                h_pool = checkpoint(blk, h_pool, use_reentrant=False)
        loss_pool = h_pool.float().pow(2).mean()
        loss_pool.backward()

        torch.cuda.synchronize(device)
        gc.collect()

        assert torch.equal(loss_ref.detach(), loss_pool.detach())
        assert torch.equal(x_ref.grad, x_pool.grad)
        for p_ref, p_pool in zip(ref_blocks.parameters(), pool_blocks.parameters()):
            assert torch.equal(p_ref.grad, p_pool.grad)
            p_ref.grad = None
            p_pool.grad = None

        assert pool.allocated_bytes <= 32 * 1024 * 1024

    assert pool.alloc_hits > 0
    assert pool.slab_reuses > 0
    pool.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_activation_offload_retain_graph_and_fallback_exactness():
    device = torch.device("cuda:0")
    dim = 1024
    # Deliberately tiny pool (4 MiB) so later layers spill to pageable fallback.
    pool = _PinnedActivationPool(
        max_pool_bytes=4 * 1024 * 1024,
        slab_bytes=4 * 1024 * 1024,
    )
    blocks = nn.ModuleList([_ToyBlock(dim) for _ in range(4)]).to(
        device=device, dtype=torch.float32
    )
    x = torch.randn(512, dim, device=device, dtype=torch.float32, requires_grad=True)

    with activation_cpu_offload_context(
        enabled=True,
        pin_memory=True,
        min_bytes=512 * 1024,
        gpu_memory_threshold_bytes=0,
        pinned_pool=pool,
    ):
        h = x
        for blk in blocks:
            h = checkpoint(blk, h, use_reentrant=False)
    loss = h.pow(2).mean()
    # First backward with retain_graph=True, second backward releases handles.
    loss.backward(retain_graph=True)
    g1 = x.grad.detach().clone()
    x.grad = None
    loss.backward()
    g2 = x.grad.detach().clone()

    torch.cuda.synchronize(device)
    assert torch.equal(g1, g2)
    assert pool.alloc_hits > 0
    assert pool.alloc_fallbacks > 0
    pool.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_pinned_pool_faster_than_pageable():
    device = torch.device("cuda:0")
    # 256 MiB pool, 64 MiB slabs; transfer 16 MiB tensors x 6 layers x 6 iters.
    pool = _PinnedActivationPool(
        max_pool_bytes=256 * 1024 * 1024,
        slab_bytes=64 * 1024 * 1024,
    )

    def _run(pin_memory: bool) -> float:
        # Warm up
        for _ in range(2):
            x = torch.randn(
                4096, 2048, device=device, dtype=torch.bfloat16, requires_grad=True
            )
            with activation_cpu_offload_context(
                enabled=True,
                pin_memory=pin_memory,
                min_bytes=1024 * 1024,
                gpu_memory_threshold_bytes=0,
                pinned_pool=pool if pin_memory else None,
            ):
                y = x
                for _ in range(6):
                    # Elementwise product saves both operands for backward.
                    y = (y * 0.5) * (y * 0.5 + 0.01)
            y.sum().backward()
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for step in range(6):
            rows = 4096 + step * 37
            x = torch.randn(
                rows, 2048, device=device, dtype=torch.bfloat16, requires_grad=True
            )
            with activation_cpu_offload_context(
                enabled=True,
                pin_memory=pin_memory,
                min_bytes=1024 * 1024,
                gpu_memory_threshold_bytes=0,
                pinned_pool=pool if pin_memory else None,
            ):
                y = x
                for _ in range(6):
                    y = (y * 0.5) * (y * 0.5 + 0.01)
            y.sum().backward()
            torch.cuda.synchronize(device)
        return time.perf_counter() - t0

    t_pageable = _run(pin_memory=False)
    t_pinned = _run(pin_memory=True)
    assert pool.alloc_hits >= 36
    assert pool.alloc_fallbacks == 0
    assert pool.allocated_bytes <= 256 * 1024 * 1024
    pool.clear()
    print(
        f"\n[offload benchmark] pageable={t_pageable:.3f}s, pinned_pool={t_pinned:.3f}s, speedup={t_pageable / t_pinned:.2f}x"
    )
    # Pinned pool with async DMA should be meaningfully faster than pageable offload.
    assert t_pinned < t_pageable, (
        f"Expected pinned pool ({t_pinned:.3f}s) to beat pageable ({t_pageable:.3f}s)"
    )

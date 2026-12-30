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

"""Tests for FSDP meshes, wrapping, precision policies, and optimizer dtypes."""

import copy
import gc
import logging
import os
import socket
import sys
import time
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from threading import Event

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch import nn
from torch.distributed.fsdp import (
    FSDPModule,
    MixedPrecision,
    MixedPrecisionPolicy,
    OffloadPolicy,
)
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

from rlinf.config import validate_fsdp_cfg
from rlinf.hybrid_engines.fsdp.compat import apply_buffer_dtype_compatibility
from rlinf.hybrid_engines.fsdp.mixed_precision import (
    build_mixed_precision,
    get_mixed_precision_wrap_policy,
)
from rlinf.hybrid_engines.fsdp.strategy.checkpoint import FSDPCheckpointTask
from rlinf.hybrid_engines.fsdp.utils import (
    apply_fsdp2_to_model,
    clip_grad_by_total_norm_,
    create_device_mesh,
)
from rlinf.scheduler import Worker
from rlinf.scheduler.cluster import Cluster

# The timeout a bare init_process_group() installs is backend-specific -- 30
# minutes for NCCL and Gloo, 3636 seconds for HCCL on Ascend -- so no test here
# may hardcode it. What every backend has in common is that the value is not the
# one RLINF_TIMEOUT asked for, and that it is below RLinf's own 180-minute
# default. CONFIGURED_TIMEOUT is an arbitrary value distinguishable from all of
# them.
CONFIGURED_TIMEOUT = timedelta(minutes=97)
RLINF_DEFAULT_TIMEOUT = timedelta(minutes=180)


def free_port() -> str:
    """Reserve an ephemeral port for the rendezvous.

    A fixed port would collide with anything else on a shared CI runner and turn
    every test in this file into an unrelated bind error.

    Returns:
        str: A port that was free a moment ago.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return str(probe.getsockname()[1])


def _run_spawn_target(rank: int, fn, args) -> None:
    """Invoke a spawned worker target and guard against NPU/Ray exit deadlocks."""
    fn(rank, *args)
    if "torch_npu" in sys.modules and "ray._raylet" in sys.modules:
        ray_mod = sys.modules.get("ray")
        if (
            ray_mod is not None
            and hasattr(ray_mod, "is_initialized")
            and ray_mod.is_initialized()
        ):
            ray_mod.shutdown(_exiting_interpreter=True)
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _spawn_with_timeout(
    fn, *, args=(), nprocs: int = 1, timeout_s: float = 120.0
) -> None:
    """Run ``torch.multiprocessing.spawn`` with a bounded wall-clock deadline."""
    ctx = torch.multiprocessing.spawn(
        _run_spawn_target, args=(fn, args), nprocs=nprocs, join=False
    )
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            alive = [
                (i, p.pid, p.exitcode)
                for i, p in enumerate(ctx.processes)
                if p.is_alive()
            ]
            for p in ctx.processes:
                if p.is_alive():
                    p.terminate()
            for p in ctx.processes:
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=5)
            raise TimeoutError(
                f"Spawned worker {fn.__name__} timed out after {timeout_s:.0f}s "
                f"(still alive: {alive})."
            )
        if ctx.join(timeout=min(remaining, 1.0)):
            return


@pytest.fixture
def single_rank_env(monkeypatch):
    """Give a lone pytest process enough of a rendezvous to build a 1-D mesh.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture used to scope the environment
            variables and the device type to this test.

    Yields:
        None: Control returns to the test with the environment in place.
    """
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", free_port())
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    # Worker.torch_device_type is only populated inside a live Worker; the mesh
    # itself does not care which device type it is built over.
    monkeypatch.setattr(Worker, "torch_device_type", "cpu", raising=False)
    try:
        yield
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def group_timeout(group: dist.ProcessGroup) -> timedelta:
    """Read the watchdog timeout a process group was created with.

    Args:
        group (dist.ProcessGroup): The group to inspect.

    Returns:
        timedelta: The timeout carried by the group's backend options. This is
            the same ``_timeout`` attribute ``DeviceMesh`` reads when it forwards
            a timeout to its sub-groups.

    Raises:
        AssertionError: If no backend exposes a timeout. This fails rather than
            skipping, because a skip would leave every assertion in this file
            green on a platform where the timeout cannot be read at all, which
            is exactly when they stop covering anything.
    """
    for device_type in group._device_types:
        options = getattr(group._get_backend(device_type), "options", None)
        timeout = getattr(options, "_timeout", None)
        if timeout is not None:
            return timeout
    raise AssertionError(
        f"no backend of {group} over {list(group._device_types)} exposes a timeout"
    )


def test_mesh_group_uses_the_configured_timeout(single_rank_env, monkeypatch):
    """The mesh's process group carries RLINF_TIMEOUT, not the backend default."""
    monkeypatch.setenv(
        "RLINF_TIMEOUT", str(int(CONFIGURED_TIMEOUT.total_seconds() // 60))
    )

    mesh = create_device_mesh(1)

    assert group_timeout(mesh["fsdp"].get_group()) == CONFIGURED_TIMEOUT


def test_mesh_group_defaults_above_the_torch_watchdog(single_rank_env, monkeypatch):
    """With RLINF_TIMEOUT unset the mesh still gets RLinf's 180-minute default."""
    monkeypatch.delenv("RLINF_TIMEOUT", raising=False)

    mesh = create_device_mesh(1)

    assert group_timeout(mesh["fsdp"].get_group()) == RLINF_DEFAULT_TIMEOUT


def test_existing_process_group_is_left_alone(single_rank_env, monkeypatch, caplog):
    """A default group built by another component keeps its own timeout.

    RLINF_TIMEOUT cannot be applied retroactively, so the only thing left to do
    is say so — otherwise someone who followed the FAQ raises the variable and
    still dies on the backend watchdog with no clue why.
    """
    monkeypatch.setenv(
        "RLINF_TIMEOUT", str(int(CONFIGURED_TIMEOUT.total_seconds() // 60))
    )
    dist.init_process_group(timeout=timedelta(minutes=11))

    with caplog.at_level(logging.WARNING):
        mesh = create_device_mesh(1)

    assert group_timeout(mesh["fsdp"].get_group()) == timedelta(minutes=11)
    assert "RLINF_TIMEOUT" in caplog.text


def test_collective_timeout_matches_the_scheduler_default(monkeypatch):
    """``RLINF_TIMEOUT`` is read with the default the scheduler ships."""
    monkeypatch.delenv("RLINF_TIMEOUT", raising=False)
    assert Cluster.get_collective_timeout() == timedelta(minutes=180)

    monkeypatch.setenv("RLINF_TIMEOUT", "5")
    assert Cluster.get_collective_timeout() == timedelta(minutes=5)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("30m", "integer representing minutes"),
        ("0", "positive number of minutes"),
        ("-5", "positive number of minutes"),
    ],
)
def test_collective_timeout_rejects_unusable_values(monkeypatch, value, message):
    """Bad values fail loudly rather than installing a watchdog nobody wants.

    ``0`` and negatives parse as integers but abort the very first collective,
    so they have to be rejected alongside outright malformed input.
    """
    monkeypatch.setenv("RLINF_TIMEOUT", value)
    with pytest.raises(ValueError, match=message):
        Cluster.get_collective_timeout()


def test_torch_still_installs_the_short_timeout_on_its_own(single_rank_env):
    """Pin the upstream behaviour that makes ``create_device_mesh`` necessary.

    Letting ``init_device_mesh`` build the group leaves it on the backend's own
    watchdog, whatever that happens to be, and ``RLINF_TIMEOUT`` is ignored. The
    assertion is deliberately about what the timeout is *not*: the concrete value
    differs per backend (1800s on NCCL/Gloo, 3636s on Ascend HCCL), so pinning a
    number here would fail on some accelerator without anything being wrong.

    If PyTorch ever starts honouring a longer timeout for the implicitly created
    default group, this test fails and the workaround can be reconsidered.
    """
    assert not dist.is_initialized()
    os.environ["RLINF_TIMEOUT"] = str(int(CONFIGURED_TIMEOUT.total_seconds() // 60))
    try:
        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cpu", mesh_shape=(1,), mesh_dim_names=["fsdp"])
    finally:
        os.environ.pop("RLINF_TIMEOUT", None)

    group = mesh["fsdp"].get_group()
    assert group is dist.distributed_c10d._get_default_group()
    timeout = group_timeout(group)
    assert timeout != CONFIGURED_TIMEOUT
    assert timeout < RLINF_DEFAULT_TIMEOUT


def test_mesh_dimension_reuses_the_default_group(single_rank_env):
    """The ``fsdp`` dimension is the default group, which is why the fix works.

    ``DeviceMesh`` only hands a mesh dimension its own sub-group when the
    dimension is narrower than the world. For the 1-D mesh RLinf builds, the
    dimension *is* the default group, so setting that group's timeout is enough.
    """
    mesh = create_device_mesh(1)
    assert mesh["fsdp"].get_group() is dist.distributed_c10d._get_default_group()


def test_gradients_reduce_over_the_sharding_dimension(single_rank_env):
    """The norm's process group is the one gradients are sharded over.

    FSDP leaves each rank only its slice of every gradient, so the group has to
    span the sharding dimension. Reducing over nothing reports one rank's shard
    norm rather than the gradient's, and gradient clipping then loosens as the
    job grows; reducing over a replicated dimension counts each shard once per
    replica. Both are silent, so the lookup fails loudly instead of falling back
    when no sharding dimension is present.
    """
    from torch.distributed.device_mesh import init_device_mesh

    from rlinf.hybrid_engines.fsdp.utils import gradient_reduction_group

    sharded = create_device_mesh(1)
    assert gradient_reduction_group(sharded) is sharded["fsdp"].get_group()

    hybrid = init_device_mesh("cpu", (1, 1), mesh_dim_names=["ddp", "fsdp"])
    assert gradient_reduction_group(hybrid) is hybrid["fsdp"].get_group()

    replicated_only = init_device_mesh("cpu", (1,), mesh_dim_names=["ddp"])
    with pytest.raises(KeyError):
        gradient_reduction_group(replicated_only)


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
def test_clip_grad_scales_gradients_in_place_in_their_own_dtype(grad_dtype):
    """The clip scales ``p.grad`` itself, not a cast of it.

    Megatron clips fp32 main grads, so its pre-clip cast was free; here grads
    stay in the mixed-precision reduce dtype, and casting before ``mul_`` would
    scale a temporary and leave every gradient unclipped.
    """
    # Keep the parameter in the grad dtype: torch requires ``p.grad`` to match
    # ``p.dtype``, and under FSDP2 mixed precision both carry the low dtype.
    weight = nn.Linear(2, 2, dtype=grad_dtype).weight
    weight.grad = torch.full((2, 2), 2.0, dtype=grad_dtype)

    clip_grad_by_total_norm_(weight, max_grad_norm=1.0, total_norm=4.0)

    assert weight.grad.dtype is grad_dtype
    torch.testing.assert_close(weight.grad, torch.full((2, 2), 0.5, dtype=grad_dtype))


def test_clip_grad_leaves_gradients_untouched_below_the_max_norm():
    weight = nn.Linear(2, 2).weight
    weight.grad = torch.full((2, 2), 2.0)

    clip_grad_by_total_norm_(weight, max_grad_norm=4.0, total_norm=3.0)

    torch.testing.assert_close(weight.grad, torch.full((2, 2), 2.0))


def test_clip_grad_scales_dtensor_shards_in_place(single_rank_env):
    """FSDP2 gradients are DTensors, so scaling the local shard must reach ``p.grad``."""
    from torch.distributed.tensor import DTensor, Shard

    mesh = create_device_mesh(1)
    weight = nn.Linear(2, 2, dtype=torch.bfloat16).weight
    weight.grad = DTensor.from_local(
        torch.full((2, 2), 2.0, dtype=torch.bfloat16), mesh, [Shard(0)]
    )

    clip_grad_by_total_norm_(weight, max_grad_norm=1.0, total_norm=4.0)

    torch.testing.assert_close(
        weight.grad.to_local(), torch.full((2, 2), 0.5, dtype=torch.bfloat16)
    )


def test_fp32_master_adamw_accumulates_bf16_dtensor_updates(single_rank_env):
    from torch.distributed.tensor import DTensor, Shard

    from rlinf.hybrid_engines.fsdp.optim import build_adamw

    mesh = create_device_mesh(1)
    initial = torch.full((2, 2), 0.02, dtype=torch.bfloat16)
    weight = nn.Parameter(DTensor.from_local(initial.clone(), mesh, [Shard(0)]))
    reference = nn.Parameter(initial.float())
    optimizer = build_adamw(
        [{"params": [weight], "lr": 1e-6, "betas": (0.9, 0.99)}],
        eps=1e-8,
        weight_decay=0.01,
        use_fp32_master_params=True,
    )
    reference_optimizer = torch.optim.AdamW(
        [reference],
        lr=1e-6,
        betas=(0.9, 0.99),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )
    for _ in range(180):
        weight.grad = torch.full_like(weight, 0.01)
        reference.grad = torch.full_like(initial, 0.01).float()
        optimizer.step()
        reference_optimizer.step()
    torch.testing.assert_close(
        weight.to_local(), reference.detach().bfloat16(), rtol=0, atol=0
    )
    assert torch.all(weight.to_local() != initial)
    for key in ("fp32_master_param", "exp_avg", "exp_avg_sq"):
        state = optimizer.state[weight][key]
        assert isinstance(state, DTensor)
        assert state.dtype == torch.float32
        assert state.placements == weight.placements
        expected = (
            reference.detach()
            if key == "fp32_master_param"
            else reference_optimizer.state[reference][key]
        )
        torch.testing.assert_close(state.to_local(), expected, rtol=0, atol=0)


def _check_fp32_master_fsdp2_checkpoint(
    rank, rendezvous, checkpoint_dir, reshard_after_forward
):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_state_dict,
        set_state_dict,
    )
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor, Replicate, Shard

    from rlinf.hybrid_engines.fsdp.optim import build_adamw, warmup_optimizer_state

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        mesh = init_device_mesh("cpu", (2,))

        def build():
            model = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
            nn.init.constant_(model.weight, 0.02)
            fully_shard(
                model,
                mesh=mesh,
                reshard_after_forward=reshard_after_forward,
                mp_policy=MixedPrecisionPolicy(
                    param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
                ),
            )
            optimizer = build_adamw(
                [{"params": list(model.parameters()), "lr": 1e-4}],
                eps=1e-8,
                weight_decay=0.01,
                use_fp32_master_params=True,
            )
            warmup_optimizer_state(optimizer)
            return model, optimizer

        def step(target_model, target_optimizer, step_idx):
            # Populate sharded DTensor gradients directly instead of running CPU
            # FSDP2 forward/backward hooks: PyTorch 2.6 CPU Stream lacks
            # record_event (Ascend CI) and torch_musa FSDP2 hooks assume MUSA streams.
            target_optimizer.zero_grad()
            gen = torch.Generator().manual_seed(42 + step_idx)
            full_grad = torch.randn(
                target_model.weight.shape,
                dtype=target_model.weight.dtype,
                generator=gen,
            )
            target_model.weight.grad = DTensor.from_local(
                full_grad,
                device_mesh=target_model.weight.device_mesh,
                placements=(Replicate(),) * target_model.weight.device_mesh.ndim,
                run_check=False,
            ).redistribute(
                device_mesh=target_model.weight.device_mesh,
                placements=target_model.weight.placements,
            )
            assert isinstance(target_model.weight.grad, DTensor)
            target_optimizer.step()

        model, optimizer = build()
        for idx in range(3):
            step(model, optimizer, idx)
        options = StateDictOptions(full_state_dict=False, cpu_offload=True)
        model_state, optimizer_state = get_state_dict(model, optimizer, options=options)
        dcp.save(
            {"model": model_state, "optimizer": optimizer_state},
            checkpoint_id=checkpoint_dir,
        )

        resumed_model, resumed_optimizer = build()
        resumed_state, resumed_opt_state = get_state_dict(
            resumed_model, resumed_optimizer, options=options
        )
        dcp.load(
            {"model": resumed_state, "optimizer": resumed_opt_state},
            checkpoint_id=checkpoint_dir,
        )
        set_state_dict(
            resumed_model,
            resumed_optimizer,
            model_state_dict=resumed_state,
            optim_state_dict=resumed_opt_state,
            options=options,
        )
        step(model, optimizer, 3)
        step(resumed_model, resumed_optimizer, 3)
        torch.testing.assert_close(
            model.weight.full_tensor(),
            resumed_model.weight.full_tensor(),
            rtol=0,
            atol=0,
        )
        for key in ("fp32_master_param", "exp_avg", "exp_avg_sq"):
            current = optimizer.state[model.weight][key]
            resumed = resumed_optimizer.state[resumed_model.weight][key]
            for state in (current, resumed):
                assert isinstance(state, DTensor)
                assert state.dtype == torch.float32
                assert state.placements == (Shard(0),)
                assert state.to_local().shape == (2, 4)
            torch.testing.assert_close(
                current.to_local(), resumed.to_local(), rtol=0, atol=0
            )
        torch.testing.assert_close(
            optimizer.state[model.weight]["step"],
            resumed_optimizer.state[resumed_model.weight]["step"],
            rtol=0,
            atol=0,
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("reshard_after_forward", [True, False])
def test_fp32_master_adamw_fsdp2_checkpoint_on_two_cpu_ranks(
    tmp_path, reshard_after_forward
):
    _spawn_with_timeout(
        _check_fp32_master_fsdp2_checkpoint,
        args=(
            str(tmp_path / "rendezvous"),
            str(tmp_path / "checkpoint"),
            reshard_after_forward,
        ),
        nprocs=2,
    )


class _DomainTable(torch.nn.Module):
    """Reads its embedding weights directly, like cosmos ``DomainAwareLinear``."""

    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(4, 3)

    def forward(self, x):
        return x @ self.table.weight.T


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = _DomainTable()

    def forward(self, x):
        return self.head(x)


class _Policy(torch.nn.Module):
    _no_split_modules = ["_Block"]

    def __init__(self):
        super().__init__()
        self.block = _Block()

    def forward(self, x):
        return self.block(x)


def _shard(policy: torch.nn.Module) -> torch.nn.Module:
    return apply_fsdp2_to_model(
        policy,
        {},
        create_device_mesh(1),
        MixedPrecisionPolicy(),
        OffloadPolicy(),
        reshard_after_forward=True,
    )


def test_embeddings_are_sharded_as_their_own_units_by_default(single_rank_env):
    policy = _shard(_Policy())

    assert isinstance(policy.block.head.table, FSDPModule)


def test_a_model_can_keep_its_embeddings_in_the_enclosing_unit(single_rank_env):
    policy = _Policy()
    policy._fsdp_wrap_embeddings = False
    policy = _shard(policy)

    assert not isinstance(policy.block.head.table, FSDPModule)


@pytest.mark.parametrize("model_type", ["qwen2.5", "openpi"])
@pytest.mark.parametrize("root_cast", [True, False])
@pytest.mark.parametrize("sharding", ["no_shard", "shard_grad_op", "full_shard"])
def test_strategy_passes_wrapper_overrides_and_root_cast_options(
    monkeypatch, root_cast, model_type, sharding
):
    from rlinf.hybrid_engines.fsdp.strategy import fsdp as strategy_module

    fsdp_cfg = config(
        mixed_precision={
            "param_dtype": "bf16",
            "reduce_dtype": "fp32",
            "buffer_dtype": "fp32",
            "cast_root_forward_inputs": root_cast,
        },
        wrap_policy={"module_classes_to_wrap": ["Linear"]},
        sharding_strategy=sharding,
        use_orig_params=True,
    )
    actor = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "fsdp_config": fsdp_cfg,
                "model": {"model_type": model_type, "is_lora": False},
            }
        )
    )
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(strategy_module, "FSDP", lambda **kwargs: kwargs)
    compatibility_targets = []
    monkeypatch.setattr(
        strategy_module,
        "apply_buffer_dtype_compatibility",
        compatibility_targets.append,
    )
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    kwargs = strategy_module.FSDPStrategy(actor, 1).wrap_model(model, object())
    assert compatibility_targets == [kwargs]
    assert kwargs["sharding_strategy"].name.lower() == sharding
    assert kwargs["mixed_precision"].cast_root_forward_inputs is root_cast
    assert kwargs["mixed_precision"].cast_forward_inputs
    plan = kwargs["auto_wrap_policy"]._run_policy(model, set(), kwargs)
    assert plan[model[0]]["mixed_precision"].param_dtype == torch.bfloat16
    assert plan[model[1]]["mixed_precision"].param_dtype == torch.float32


def config(selector="module_names", targets=None, wrap_mode="individual", **kwargs):
    return OmegaConf.create(
        {
            "mixed_precision_policies": {
                "sensitive": {
                    "param_dtype": "fp32",
                    "reduce_dtype": "fp32",
                    "buffer_dtype": "fp32",
                    "cast_forward_inputs": True,
                }
            },
            "wrappers": {
                "sensitive": {selector: targets or ["1"], "wrap_mode": wrap_mode}
            },
            "mixed_precision_rules": {"sensitive": "sensitive"},
            **kwargs,
        }
    )


@pytest.mark.parametrize("sharding", ["shard_grad_op", "full_shard"])
def test_openpi_sharded_training_requires_fsdp1(sharding):
    actor = OmegaConf.create(
        {
            "model": {"model_type": "openpi"},
            "fsdp_config": {"strategy": "fsdp2", "sharding_strategy": sharding},
        }
    )
    with pytest.raises(AssertionError, match="openpi sharded training requires"):
        validate_fsdp_cfg(actor)


@pytest.mark.parametrize(
    ("selector", "targets"),
    [
        ("module_names", ["1"]),
        ("module_classes", ["torch.nn.modules.linear.Linear"]),
        ("wrap_names", ["sensitive"]),
    ],
)
def test_selectors_create_wrapper_overrides(selector, targets):
    model = nn.Sequential(nn.ReLU(), nn.Linear(2, 2))
    model[1]._fsdp_wrap_name = "sensitive"
    default = MixedPrecision(param_dtype=torch.bfloat16)
    policy = get_mixed_precision_wrap_policy(
        model, config(selector, targets), None, default
    )
    resolved = policy._run_policy(model, set(), {"mixed_precision": default})
    assert set(resolved) == {model[1]}
    assert resolved[model[1]]["mixed_precision"].param_dtype == torch.float32
    assert resolved[model[1]]["mixed_precision"].cast_forward_inputs


def test_nested_wrappers_do_not_inherit_parent_override():
    model = nn.Sequential(nn.Sequential(nn.Linear(2, 2)))
    default = MixedPrecision(param_dtype=torch.bfloat16)

    def base_policy(module, recurse, nonwrapped_numel):
        return lambda_auto_wrap_policy(
            module, recurse, nonwrapped_numel, lambda m: isinstance(m, nn.Linear)
        )

    policy = get_mixed_precision_wrap_policy(
        model, config(targets=["0"]), base_policy, default
    )
    resolved = policy._run_policy(model, set(), {"mixed_precision": default})
    assert resolved[model[0]]["mixed_precision"].param_dtype == torch.float32
    assert resolved[model[0][0]]["mixed_precision"] is default


def test_no_rules_preserves_original_policy():
    sentinel = object()
    assert (
        get_mixed_precision_wrap_policy(
            nn.Linear(2, 2), OmegaConf.create({}), sentinel, MixedPrecision()
        )
        is sentinel
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"wrappers": {"sensitive": {"module_names": ["absent"]}}},
            "matched no",
        ),
        (
            {"mixed_precision_rules": {"sensitive": "typo"}},
            "unknown policy",
        ),
        ({"strategy": "fsdp2"}, "FSDP1"),
        ({"disable": True}, "disable=true"),
        ({"amp_autocast": {"enabled": True}}, "amp_autocast"),
    ],
)
def test_invalid_rules_fail_before_wrapping(changes, message):
    with pytest.raises(ValueError, match=message):
        get_mixed_precision_wrap_policy(
            nn.Sequential(nn.ReLU(), nn.Linear(2, 2)),
            config(**changes),
            None,
            MixedPrecision(),
        )


def test_overlapping_rules_are_rejected():
    cfg = config()
    cfg.wrappers.overlap = {"module_names": ["*"]}
    with pytest.raises(ValueError, match="Multiple"):
        get_mixed_precision_wrap_policy(
            nn.Sequential(nn.ReLU(), nn.Linear(2, 2)), cfg, None, MixedPrecision()
        )


def test_batchnorm_override_cannot_silently_lose_to_pytorch():
    with pytest.raises(ValueError, match="BatchNorm"):
        get_mixed_precision_wrap_policy(
            nn.Sequential(nn.ReLU(), nn.BatchNorm1d(2)),
            config(),
            None,
            MixedPrecision(),
        )


def test_tied_parameters_cannot_cross_wrapper_boundaries():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    model[1].weight = model[0].weight
    with pytest.raises(ValueError, match="Shared parameter"):
        get_mixed_precision_wrap_policy(model, config(), None, MixedPrecision())


def test_explicit_null_keeps_original_dtype_and_torch_defaults():
    mp = build_mixed_precision(OmegaConf.create({"param_dtype": None}))
    assert mp.param_dtype is None
    assert mp.cast_forward_inputs


def test_unknown_runtime_options_are_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        build_mixed_precision(OmegaConf.create({"output_dtype": "fp32"}))


def test_yaml_validation_rejects_fsdp2_overrides():
    cfg = config(strategy="fsdp2", mixed_precision={})
    with pytest.raises(ValueError, match="FSDP1"):
        validate_fsdp_cfg(OmegaConf.create({"fsdp_config": cfg}))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"mixed_precision_policies": {"sensitive": {"param_dtype": "fp32"}}},
            "missing dtype",
        ),
        (
            {"wrappers": {"sensitive": {"module_names": "1"}}},
            "string list",
        ),
        (
            {
                "wrappers": {
                    "sensitive": {"module_names": ["1"], "wrap_names": ["sensitive"]}
                }
            },
            "exactly one",
        ),
        (
            {
                "mixed_precision_policies": {
                    "sensitive": {
                        "param_dtype": "fp32",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                        "output_dtype": "fp32",
                    }
                }
            },
            "Unsupported",
        ),
    ],
)
def test_invalid_policy_schema_fails_during_yaml_validation(changes, message):
    cfg = config(mixed_precision={}, **changes)
    with pytest.raises(ValueError, match=message):
        validate_fsdp_cfg(OmegaConf.create({"fsdp_config": cfg}))


@pytest.mark.parametrize("full_precision_eval", [False, True])
def test_actual_fsdp_wrappers_forward_backward_and_buffers(
    tmp_path, monkeypatch, full_precision_eval
):
    """Exercise native FSDP1 hooks rather than only inspecting policy kwargs."""
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if dist.is_initialized():
        pytest.skip("Test requires its own single-rank process group")
    monkeypatch.setenv("FSDP_USE_FULL_PREC_IN_EVAL", str(int(full_precision_eval)))
    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )

    class LinearWithBuffer(nn.Linear):
        def __init__(self):
            super().__init__(2, 2)
            self.register_buffer("offset", torch.ones(2))
            self.seen_dtype = None

        def forward(self, x):
            self.seen_dtype = (x.dtype, self.weight.dtype, self.offset.dtype)
            return super().forward(x) + self.offset

    class RootWithBuffer(nn.Sequential):
        def __init__(self):
            super().__init__(LinearWithBuffer(), LinearWithBuffer())
            self.register_buffer("offset", torch.ones(2))

        def forward(self, x):
            return super().forward(x) + self.offset

    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1
    )
    try:
        default = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
            cast_forward_inputs=True,
        )
        cfg = config()

        def base(module, recurse, nonwrapped_numel):
            return recurse or isinstance(module, LinearWithBuffer)

        def wrap_model():
            model = RootWithBuffer().to(device)
            policy = get_mixed_precision_wrap_policy(model, cfg, base, default)
            wrapped = FSDP(
                model,
                auto_wrap_policy=policy,
                mixed_precision=default,
                device_id=device,
            )
            apply_buffer_dtype_compatibility(wrapped)
            return wrapped

        wrapped = wrap_model()
        assert wrapped._handle is None
        inputs = torch.randn(2, 2, device=device)
        for training in (True, False, True):
            wrapped.train(training)
            wrapped.zero_grad(set_to_none=True)
            wrapped(inputs).sum().backward()
            dtype = (
                torch.float32
                if not training and full_precision_eval
                else torch.bfloat16
            )
            assert wrapped[0].module.seen_dtype == (dtype,) * 3
            assert wrapped[1].module.seen_dtype == (torch.float32,) * 3
            assert wrapped.module.offset.dtype == dtype
            assert all(p.grad.dtype == torch.float32 for p in wrapped.parameters())

        with FSDP.summon_full_params(wrapped):
            assert wrapped[0].module.weight.dtype == torch.float32
            assert wrapped[0].module.offset.dtype == torch.bfloat16

        expected = wrapped(inputs).detach()
        state = wrapped.state_dict()
        assert state["0.offset"].dtype == torch.float32
        assert state["1.offset"].dtype == torch.float32
        assert state["offset"].dtype == torch.float32
        restored = wrap_model()
        restored.load_state_dict(state)
        assert torch.equal(restored(inputs), expected)
        assert restored[0].module.seen_dtype == (torch.bfloat16,) * 3
        assert restored[1].module.seen_dtype == (torch.float32,) * 3
    finally:
        dist.destroy_process_group()


def linear_policy(module, recurse, nonwrapped_numel):
    return recurse or isinstance(module, nn.Linear)


@pytest.mark.parametrize("targets", [["0.0", "0.1"], ["0.*"], ["0"]])
def test_group_creates_one_boundary_and_suppresses_inner_wrappers(targets):
    model = nn.Sequential(
        nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)), nn.Linear(2, 2)
    )
    default = MixedPrecision(param_dtype=torch.bfloat16)
    policy = get_mixed_precision_wrap_policy(
        model, config(targets=targets, wrap_mode="combined"), linear_policy, default
    )
    plan = policy._run_policy(model, set(), {"mixed_precision": default})
    assert set(plan) == {model[0], model[1]}
    assert plan[model[0]]["mixed_precision"].param_dtype == torch.float32
    assert plan[model[1]]["mixed_precision"] is default


def test_selector_without_group_keeps_separate_wrappers():
    model = nn.Sequential(nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)))
    policy = get_mixed_precision_wrap_policy(
        model, config(targets=["0.*"]), None, MixedPrecision()
    )
    assert set(policy._run_policy(model, set(), {})) == {model[0][0], model[0][1]}


@pytest.mark.parametrize(
    "kind, message",
    [
        ("coverage", "unselected states"),
        ("dtype", "uniform original"),
        ("grad", "requires_grad"),
        ("nested", "inner wrappers"),
        ("root", "model root"),
    ],
)
def test_invalid_groups_fail_before_wrapping(kind, message):
    model = nn.Sequential(
        nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2)),
        nn.Linear(2, 2),
    )
    cfg = config(targets=["0.*"], wrap_mode="combined")
    if kind == "coverage":
        cfg.wrappers.sensitive.module_names = ["0.0", "0.1"]
    elif kind == "dtype":
        model[0][1].bfloat16()
    elif kind == "grad":
        model[0][1].requires_grad_(False)
    elif kind == "nested":
        cfg.wrappers.inner = {"module_names": ["0.0"]}
    else:
        cfg.wrappers.sensitive.module_names = ["0", "1"]
    with pytest.raises(ValueError, match=message):
        get_mixed_precision_wrap_policy(model, cfg, linear_policy, MixedPrecision())


def test_group_allows_mixed_requires_grad_with_orig_params():
    model = nn.Sequential(nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)))
    model[0][0].requires_grad_(False)
    policy = get_mixed_precision_wrap_policy(
        model,
        config(targets=["0.*"], wrap_mode="combined", use_orig_params=True),
        linear_policy,
        MixedPrecision(),
    )
    assert set(policy._run_policy(model, set(), {})) == {model[0]}


def test_unbound_wrapper_uses_default_precision():
    model = nn.Sequential(nn.Linear(2, 2))
    default = MixedPrecision(param_dtype=torch.bfloat16)
    cfg = config(targets=["0"], mixed_precision_rules={})
    policy = get_mixed_precision_wrap_policy(model, cfg, None, default)
    assert (
        policy._run_policy(model, set(), {"mixed_precision": default})[model[0]][
            "mixed_precision"
        ]
        is default
    )


def test_every_selector_must_match():
    with pytest.raises(ValueError, match="matched no"):
        get_mixed_precision_wrap_policy(
            nn.Sequential(nn.Linear(2, 2)),
            config(targets=["0", "typo.*"]),
            None,
            MixedPrecision(),
        )


@pytest.mark.parametrize("wrap_mode", ["combined", "subtree"])
def test_actual_group_owns_multiple_modules(tmp_path, wrap_mode):
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if dist.is_initialized():
        pytest.skip("Requires its own process group")
    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'group-init'}", rank=0, world_size=1
    )
    try:
        model = nn.Sequential(
            nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)),
            nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)),
            nn.Linear(2, 2),
        ).to(device)
        seen = []
        for child in list(model[0]) + list(model[1]):
            child.register_forward_pre_hook(
                lambda module, args: seen.append((args[0].dtype, module.weight.dtype))
            )
        default = MixedPrecision(param_dtype=torch.bfloat16, cast_forward_inputs=True)
        policy = get_mixed_precision_wrap_policy(
            model,
            config(
                targets=["0.*"] if wrap_mode == "combined" else ["[01]"],
                wrap_mode=wrap_mode,
            ),
            linear_policy,
            default,
        )
        wrapped = FSDP(
            model, auto_wrap_policy=policy, mixed_precision=default, device_id=device
        )
        assert isinstance(wrapped[0], FSDP)
        assert all(isinstance(child, nn.Linear) for child in wrapped[0].module)
        assert wrapped[0]._flat_param.numel() == 12
        if wrap_mode == "subtree":
            assert isinstance(wrapped[1], FSDP)
            assert all(isinstance(child, nn.Linear) for child in wrapped[1].module)
            assert wrapped[1]._flat_param.numel() == 12
        output = wrapped(torch.randn(2, 2, device=device))
        output.float().square().sum().backward()
        second_dtype = torch.float32 if wrap_mode == "subtree" else torch.bfloat16
        assert (
            seen
            == [(torch.float32, torch.float32)] * 2 + [(second_dtype, second_dtype)] * 2
        )
        assert output.dtype == torch.bfloat16
        assert all(p.grad is not None for p in wrapped.parameters())
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("container", [nn.ModuleList, nn.ModuleDict])
def test_group_requires_executable_parent(container):
    children = [nn.Linear(2, 2), nn.Linear(2, 2)]
    block = container(
        children if container is nn.ModuleList else dict(zip(["a", "b"], children))
    )
    model = nn.Sequential(block)
    with pytest.raises(ValueError, match="forward execution boundary"):
        get_mixed_precision_wrap_policy(
            model, config(targets=["0.*"], wrap_mode="combined"), None, MixedPrecision()
        )


def test_unknown_wrapper_binding_fails_validation():
    with pytest.raises(ValueError, match="Unknown wrapper"):
        validate_fsdp_cfg(
            OmegaConf.create(
                {
                    "fsdp_config": config(
                        mixed_precision={}, mixed_precision_rules={"typo": "sensitive"}
                    )
                }
            )
        )


@pytest.mark.parametrize("select_parent", [False, True])
def test_pruned_policy_cannot_hide_explicit_child_wrapper(select_parent):
    model = nn.Sequential(nn.Sequential(nn.Linear(2, 2)))
    cfg = config(targets=["0.0"])
    if select_parent:
        cfg.wrappers.parent = {"module_names": ["0"]}

    def base(module, recurse, nonwrapped_numel):
        return module is model

    with pytest.raises(ValueError, match="non-recursing policy"):
        get_mixed_precision_wrap_policy(model, cfg, base, MixedPrecision())


@pytest.mark.parametrize(
    "field", ["wrappers", "mixed_precision_policies", "mixed_precision_rules"]
)
def test_empty_invalid_config_mapping_is_rejected(field):
    cfg = config(mixed_precision={}, **{field: []})
    with pytest.raises(ValueError, match="must be a mapping"):
        validate_fsdp_cfg(OmegaConf.create({"fsdp_config": cfg}))


@pytest.mark.parametrize("wrap_mode", ["individual", "subtree"])
@pytest.mark.parametrize("wrap_child", [False, True])
def test_wrapper_dtype_validation_excludes_separately_wrapped_children(
    wrap_child, wrap_mode
):
    class MixedDtypeModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = nn.Parameter(torch.ones(2))
            self.child = nn.Linear(2, 2).bfloat16()

        def forward(self, x):
            return self.child(x) + self.offset

    model = nn.Sequential(MixedDtypeModule())
    cfg = config(targets=["0"], wrap_mode=wrap_mode)
    base = linear_policy if wrap_child else None
    if not wrap_child or wrap_mode == "subtree":
        with pytest.raises(ValueError, match="uniform original parameter dtype"):
            get_mixed_precision_wrap_policy(model, cfg, base, MixedPrecision())
    else:
        policy = get_mixed_precision_wrap_policy(model, cfg, base, MixedPrecision())
        plan = policy._run_policy(model, set(), {})
        assert set(plan) == {model[0], model[0].child}


@pytest.mark.parametrize(
    "selector, targets",
    [
        ("module_names", ["[01]"]),
        ("module_classes", ["torch.nn.modules.container.Sequential"]),
        ("wrap_names", ["mlp"]),
    ],
)
def test_subtree_creates_one_complete_wrapper_per_match(selector, targets):
    model = nn.Sequential(
        nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)),
        nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)),
        nn.Linear(2, 2),
    )
    model[0]._fsdp_wrap_name = model[1]._fsdp_wrap_name = "mlp"
    default = MixedPrecision(param_dtype=torch.bfloat16)
    cfg = config(selector, targets, wrap_mode="subtree")
    policy = get_mixed_precision_wrap_policy(model, cfg, linear_policy, default)
    plan = policy._run_policy(model, set(), {"mixed_precision": default})
    assert set(plan) == {model[0], model[1], model[2]}
    assert plan[model[0]]["mixed_precision"].param_dtype == torch.float32
    assert plan[model[1]]["mixed_precision"].param_dtype == torch.float32
    assert plan[model[2]]["mixed_precision"] is default


@pytest.mark.parametrize("mode", [True, False, None, "each"])
def test_invalid_wrap_modes_fail_config_validation(mode):
    with pytest.raises(ValueError, match="wrap_mode must be"):
        validate_fsdp_cfg(
            OmegaConf.create(
                {"fsdp_config": config(wrap_mode=mode, mixed_precision={})}
            )
        )


def test_old_group_option_is_rejected():
    cfg = config(mixed_precision={})
    cfg.wrappers.sensitive.group = True
    with pytest.raises(ValueError, match="unsupported options.*group"):
        validate_fsdp_cfg(OmegaConf.create({"fsdp_config": cfg}))


def test_subtree_cannot_select_nested_boundaries():
    model = nn.Sequential(nn.Sequential(nn.Linear(2, 2)))
    with pytest.raises(ValueError, match="inner wrappers"):
        get_mixed_precision_wrap_policy(
            model,
            config(targets=["0", "0.0"], wrap_mode="subtree"),
            linear_policy,
            MixedPrecision(),
        )


@pytest.mark.parametrize("root_keep,child_keep", [(True, False), (False, True)])
def test_adamw_rejects_incompatible_root_or_child_policy(
    tmp_path, root_keep, child_keep
):
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from rlinf.hybrid_engines.fsdp.optim import validate_adam_mixed_precision

    if dist.is_initialized():
        pytest.skip("Test requires its own single-rank process group")
    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1
    )
    try:
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)).to(device)

        def policy(keep):
            return MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16 if keep else torch.float32,
                keep_low_precision_grads=keep,
                cast_forward_inputs=True,
            )

        model[1] = FSDP(
            model[1],
            device_id=device,
            use_orig_params=True,
            mixed_precision=policy(child_keep),
        )
        wrapped = FSDP(
            model,
            device_id=device,
            use_orig_params=True,
            mixed_precision=policy(root_keep),
        )
        with pytest.raises(ValueError, match="actor.optim.use_fp32_master_params"):
            validate_adam_mixed_precision(wrapped, use_fp32_master_params=False)
    finally:
        dist.destroy_process_group()


def _check_sharded_retained_gradients(rank, init_file):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardingStrategy

    from rlinf.hybrid_engines.fsdp.optim import validate_adam_mixed_precision

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        model = FSDP(
            nn.Linear(4, 4).cuda(rank),
            device_id=rank,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            use_orig_params=True,
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                keep_low_precision_grads=True,
            ),
        )
        with pytest.raises(ValueError, match="prepares torch.bfloat16 gradients"):
            validate_adam_mixed_precision(model)
        # Exercise native hooks to verify the dtype this check predicts.
        model(torch.ones(2, 4, device=rank)).float().sum().backward()
        assert {p.grad.dtype for p in model.parameters() if p.grad is not None} == {
            torch.bfloat16
        }
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA GPUs")
def test_sharded_retained_gradient_dtype(tmp_path):
    _spawn_with_timeout(
        _check_sharded_retained_gradients,
        args=(str(tmp_path / "init"),),
        nprocs=2,
    )


@pytest.mark.parametrize("embed_precision", [None, "bf16"])
def test_openpi_factory_separates_parameter_and_activation_dtypes(
    tmp_path, monkeypatch, embed_precision
):
    from rlinf.models import get_model
    from rlinf.models.embodiment.openpi.modules import gemma, siglip, utils
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 32)
    monkeypatch.setattr(utils, "_torch_compile_enabled", False)
    monkeypatch.setattr(
        siglip,
        "_decode_variant",
        lambda variant: {
            "width": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_dim": 64,
            "patch_size": (14, 14),
        },
    )
    source = Pi0(
        Pi0Config(
            pi05=True,
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            action_horizon=2,
            max_token_len=4,
        )
    )
    torch.save(source.state_dict(), tmp_path / "full_weights.pt")
    cfg = OmegaConf.create(
        {
            "model_type": "openpi",
            "model_path": str(tmp_path),
            "precision": "fp32",
            "is_lora": False,
            "load_to_device": False,
            "action_dim": 32,
            "num_action_chunks": 2,
            "num_steps": 1,
            "openpi": {
                "task": "sft",
                "torch_compile": False,
                "model_action_dim": 32,
                "action_horizon": 2,
                "paligemma_variant": "dummy",
                "action_expert_variant": "dummy",
                "max_token_len": 4,
            },
        }
    )
    if embed_precision is not None:
        cfg.openpi.embed_dtype = embed_precision

    model = get_model(cfg)

    expected = torch.bfloat16 if embed_precision == "bf16" else torch.float32
    assert model.embed_dtype == model.llm.embed_dtype == model.img.dtype_mm == expected
    assert {param.dtype for param in model.parameters()} == {torch.float32}
    torch.testing.assert_close(model.img.stem.weight, source.img.stem.weight)


def test_openpi_sft_uses_activation_checkpointing(monkeypatch):
    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.openpi.modules import gemma, siglip, utils
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 32)
    monkeypatch.setattr(utils, "_torch_compile_enabled", False)
    monkeypatch.setattr(
        siglip,
        "_decode_variant",
        lambda variant: {
            "width": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_dim": 64,
            "patch_size": (14, 14),
        },
    )
    cfg = Pi0Config(
        dtype="float32",
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_horizon=2,
        max_token_len=4,
    )
    model = Pi0(cfg).train()
    model.gradient_checkpointing_enable({"use_reentrant": False})
    observation = cfg.fake_obs()
    checkpoint = torch.utils.checkpoint.checkpoint
    calls = []

    def record_checkpoint(function, *args, **kwargs):
        calls.append(function)
        return checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", record_checkpoint)
    loss = model(forward_type=ForwardType.SFT, data=(observation, cfg.fake_act()))
    loss.backward()

    assert calls
    assert model.img.stem.weight.grad is not None
    assert model.llm.layers[0].attn.q_proj[0].weight.grad is not None
    assert model.action_out_proj.weight.grad is not None


class _MixedBlock(torch.nn.Module):
    """A frozen bf16 layer and a trainable fp32 layer in one FSDP unit."""

    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(8, 8).to(torch.bfloat16).requires_grad_(False)
        self.head = torch.nn.Linear(8, 8)

    def forward(self, x):
        return self.head(self.backbone(x))


class _MixedPolicy(torch.nn.Module):
    _no_split_modules = ["_MixedBlock"]

    def __init__(self):
        super().__init__()
        self.block = _MixedBlock()

    def forward(self, x):
        return self.block(x)


def test_fp32_trainable_weights_beside_frozen_bf16_keep_small_updates(
    single_rank_env,
):
    """A step far below bf16 resolution still lands on fp32 trainable shards.

    LingBot-VLA V2 trains its action expert this way next to a frozen bf16
    backbone; with bf16 storage, AdamW steps this small round back to the old
    weights.
    """
    from packaging.version import Version

    if Version(torch.__version__) < Version("2.8.0"):
        pytest.skip(
            "FSDP2 mixed frozen/trainable parameter dtypes require PyTorch >= 2.8"
        )

    torch.manual_seed(0)
    policy = _MixedPolicy()
    before = policy.block.head.weight.detach().clone()
    policy = apply_fsdp2_to_model(
        policy,
        {},
        create_device_mesh(1),
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        OffloadPolicy(),
        reshard_after_forward=True,
    )
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=1e-6
    )

    output = policy(torch.randn(4, 8, dtype=torch.bfloat16))
    output.float().square().mean().backward()
    optimizer.step()

    after = policy.block.head.weight.full_tensor()
    assert output.dtype == torch.bfloat16
    assert after.dtype == torch.float32
    assert (after != before).all()


# --- OpenWAM SFT worker reuse ----------------------------------------------


@pytest.mark.parametrize("param_dtype", ["bf16", None])
def test_openwam_sft_model_provider_preserves_config_references(
    monkeypatch, param_dtype
):
    """The shared SFT worker keeps root references and accepts null mixed precision."""
    from pathlib import Path

    import hydra

    import rlinf.models as models
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    config_dir = Path(__file__).resolve().parents[2] / "examples/sft/config"
    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        cfg = hydra.compose(config_name="libero_sft_openwam")
    cfg.actor.model.model_path = "${runner.logger.log_path}/model"
    if param_dtype is None:
        cfg.actor.fsdp_config.mixed_precision = None
    else:
        cfg.actor.fsdp_config.mixed_precision.param_dtype = param_dtype

    def build_model(model_cfg, torch_dtype):
        assert model_cfg.model_path == cfg.runner.logger.log_path + "/model"
        assert model_cfg.runtime_dtype == param_dtype
        assert torch_dtype == torch.float32
        return torch.nn.Linear(1, 1)

    monkeypatch.setitem(models._MODEL_REGISTRY, "openwam", build_model)
    worker = object.__new__(FSDPVlaSftWorker)
    worker.cfg = cfg
    assert isinstance(worker.model_provider_func(), torch.nn.Linear)


def test_openwam_sft_resume_forwards_the_epoch_via_shared_vla_worker(
    tmp_path, monkeypatch
):
    """FSDPVlaSftWorker restores OpenWAM mixture epochs through forward_set_epoch."""
    import sys
    from types import ModuleType

    pytest.importorskip("torchdata")
    from rlinf.data.datasets.common.epoch import forward_set_epoch
    from rlinf.utils.utils import get_rng_state
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    class _FakeMixture(torch.utils.data.Dataset):
        def __init__(self):
            self.epochs = []

        def __len__(self):
            return 6

        def __getitem__(self, index):
            return {"index": index, "epoch": self.epochs[-1] if self.epochs else 0}

        def set_epoch(self, epoch):
            self.epochs.append(int(epoch))

    built = []

    def fake_build_dataset(dl_cfg, split):
        built.append(_FakeMixture())
        return built[-1]

    registry = ModuleType("openwam.dataloader.registry")
    registry.build_dataset = fake_build_dataset
    monkeypatch.setitem(sys.modules, "openwam", ModuleType("openwam"))
    monkeypatch.setitem(
        sys.modules, "openwam.dataloader", ModuleType("openwam.dataloader")
    )
    monkeypatch.setitem(sys.modules, "openwam.dataloader.registry", registry)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)

    ckpt_src = tmp_path / "src_ckpt"
    ckpt_src.mkdir()
    (ckpt_src / "config.yaml").write_text(
        "dataloader:\n"
        "  type: mixture\n"
        "  datasets:\n"
        "    libero: {enabled: true, dataset_dir: /train-host/libero}\n"
    )
    cfg = OmegaConf.create(
        {
            "actor": {
                "model": {"model_type": "openwam", "model_path": str(ckpt_src)},
                "micro_batch_size": 2,
                "seed": 3,
            },
            "data": {"num_workers": 0},
        }
    )

    worker = object.__new__(FSDPVlaSftWorker)
    worker.cfg = cfg
    worker._rank, worker._world_size, worker._data_epoch = 0, 1, 0
    source, _ = worker.build_dataloader("/root")
    forward_set_epoch(source, 2)
    iterator = iter(source)
    next(iterator)

    ckpt = tmp_path / "global_step_1" / "actor"
    ckpt.mkdir(parents=True)
    state = source.state_dict()
    state["_rlinf_data_epoch"] = 2
    torch.save([state], ckpt / "data.pt")
    torch.save([get_rng_state()], ckpt / "rng.pt")

    resumed_worker = object.__new__(FSDPVlaSftWorker)
    resumed_worker.cfg = cfg
    resumed_worker._rank, resumed_worker._world_size, resumed_worker._data_epoch = (
        0,
        1,
        0,
    )
    resumed_worker.data_loader, _ = resumed_worker.build_dataloader("/root")
    resumed_worker.data_iter = None
    resumed_worker._load_data_checkpoint(str(ckpt))
    assert resumed_worker._data_epoch == 2
    assert built[-1].epochs[-1] == 2
    remaining = [sample for batch in resumed_worker.data_iter for sample in batch]
    assert len(remaining) == 4
    assert {sample["epoch"] for sample in remaining} == {2}


def _setup_worker_torch():
    """Run the local accelerator's Worker torch setup for actors built via ``object.__new__``."""
    from rlinf.scheduler.hardware import AcceleratorUtil

    AcceleratorUtil.setup_worker_torch(AcceleratorUtil.get_accelerator_type())


def _embodied_actor(mode_cfg, *, mix_envs=True, rank=0, world_size=1, actor_cls=None):
    """An embodied FSDP actor holding only the state its batch planning reads."""
    from rlinf.data.schema.embodied_trajectory import RolloutGeometry
    from rlinf.envs.layout import EnvLayout
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

    cfg = OmegaConf.create(
        {
            "actor": {
                "seed": 3,
                "global_batch_size": 4 * world_size,
                "micro_batch_size": 2,
                "model": {},
            },
            "algorithm": {"loss_type": "actor_critic", "reward_type": "action_level"},
            "env": {"train": mode_cfg},
        }
    )
    cfg.actor.mix_envs = mix_envs
    layout = EnvLayout(cfg.env.train, len(mode_cfg.get("envs", {})) or 1, "p")
    actor = object.__new__(actor_cls or EmbodiedFSDPActor)
    actor.cfg = cfg
    actor._rank, actor._world_size = rank, world_size
    actor._training_round = 0
    actor._rollout_geometry = RolloutGeometry(
        layout=layout, stage_num=1, num_action_chunks=1, actor_world_size=world_size
    )
    actor._env_algorithm_cfgs = {
        spec.name: spec.algorithm_cfg(cfg.algorithm) for spec in layout.specs
    }
    return actor


def _embodied_env(steps, **fields):
    return {
        "env_type": "maniskill",
        "total_num_envs": 2,
        "rollout_epoch": 1,
        "max_steps_per_rollout_epoch": steps,
        "max_episode_steps": steps,
        "auto_reset": False,
        "ignore_terminations": False,
        **fields,
    }


def _embodied_batch(steps, trajectories, marker=0.0, done_at=None):
    dones = torch.zeros(steps + 1, trajectories, 1, dtype=torch.bool)
    if done_at is not None:
        dones[done_at, 0] = True
    return {
        "prev_logprobs": torch.randn(steps, trajectories, 1),
        "advantages": torch.full((steps, trajectories, 1), marker),
        "rewards": torch.ones(steps, trajectories, 1),
        "dones": dones,
    }


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="masked_normalization runs on CUDA"
)
@pytest.mark.parametrize("scope", ["env", "all"])
def test_async_ppo_normalizes_advantages_over_the_configured_scope(scope):
    from rlinf.workers.actor.async_ppo_fsdp_worker import AsyncPPOEmbodiedFSDPActor

    # Both envs send one observation format, so their rows share a pool.
    actor = _embodied_actor(
        OmegaConf.create({"envs": {"a": _embodied_env(2), "b": _embodied_env(2)}}),
        actor_cls=AsyncPPOEmbodiedFSDPActor,
    )
    actor.cfg.algorithm.adv_norm_scope = scope
    actor.env_batches = {"a": _embodied_batch(2, 2), "b": _embodied_batch(2, 2)}
    actor.env_batches["a"]["advantages"] = torch.arange(4.0).reshape(2, 2, 1)
    actor.env_batches["b"]["advantages"] = 10 * torch.arange(1.0, 5.0).reshape(2, 2, 1)
    actor.rollout_batches = actor._merge_env_batches()
    _setup_worker_torch()

    actor._normalize_advantages_across_ranks()

    [pool] = actor.rollout_batches
    # The PPO loss takes float32 advantages.
    assert pool["advantages"].dtype == torch.float32
    # Rows keep env order until the training batch is shuffled.
    a, b = pool["advantages"][:4], pool["advantages"][4:]
    groups = [a, b] if scope == "env" else [torch.cat([a, b])]
    for values in groups:
        assert abs(values.mean().item()) < 1e-4
        assert abs(values.std(unbiased=False).item() - 1) < 1e-4
    if scope == "all":
        assert a.mean() < 0 < b.mean()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="masked_normalization runs on CUDA"
)
def test_async_ppo_returns_zero_advantages_for_fully_masked_env_group():
    from rlinf.workers.actor.async_ppo_fsdp_worker import AsyncPPOEmbodiedFSDPActor

    actor = _embodied_actor(
        OmegaConf.create(
            {"envs": {"empty": _embodied_env(2), "valid": _embodied_env(2)}}
        ),
        actor_cls=AsyncPPOEmbodiedFSDPActor,
    )
    actor.cfg.algorithm.adv_norm_scope = "env"
    actor.env_batches = {
        "empty": _embodied_batch(2, 2),
        "valid": _embodied_batch(2, 2),
    }
    actor.env_batches["empty"]["loss_mask"] = torch.zeros(2, 2, 1, dtype=torch.bool)
    actor.env_batches["valid"]["loss_mask"] = torch.ones(2, 2, 1, dtype=torch.bool)
    actor.env_batches["empty"]["advantages"] = torch.tensor(
        [[[1.0], [2.0]], [[3.0], [4.0]]]
    )
    actor.env_batches["valid"]["advantages"] = torch.tensor(
        [[[10.0], [20.0]], [[30.0], [40.0]]]
    )
    actor.rollout_batches = actor._merge_env_batches()
    _setup_worker_torch()

    actor._normalize_advantages_across_ranks()

    [pool] = actor.rollout_batches
    empty_adv, valid_adv = pool["advantages"][:4], pool["advantages"][4:]
    assert torch.isfinite(empty_adv).all()
    assert torch.allclose(empty_adv, torch.zeros_like(empty_adv))
    assert abs(valid_adv.mean().item()) < 1e-4
    assert abs(valid_adv.std(unbiased=False).item() - 1.0) < 1e-4


def test_multi_format_global_batch_plan_distributes_uneven_remainders():
    actor = _embodied_actor(
        OmegaConf.create({"envs": {"a": _embodied_env(2), "b": _embodied_env(2)}})
    )
    actor.cfg.actor.global_batch_size = 4
    actor.cfg.actor.mix_envs = True
    actor.rollout_batches = [
        {"prev_logprobs": torch.zeros(6, 1)},
        {"prev_logprobs": torch.zeros(10, 1)},
    ]

    actor._order_training_batch()

    assert len(actor._global_batch_plan) == 4
    assert all(sum(takes) == 4 for takes in actor._global_batch_plan)
    assert [sum(col) for col in zip(*actor._global_batch_plan)] == [6, 10]


@pytest.mark.parametrize(
    ("normalize_cfg", "expect_normalized"),
    [(True, True), (False, False), (None, False)],
)
def test_raw_advantages_honor_normalize_advantages_under_env_scope(
    monkeypatch, normalize_cfg, expect_normalized
):
    from rlinf.workers.actor import embodied_fsdp_actor_worker as actor_mod

    metrics_calls = []
    monkeypatch.setattr(
        actor_mod,
        "compute_rollout_metric_stats",
        lambda batch: metrics_calls.append(batch) or {},
    )
    actor = _embodied_actor(OmegaConf.create(_embodied_env(2)))
    actor.cfg.runner = {"task_type": "embodied"}
    actor.cfg.actor.model = {"num_action_chunks": 1}
    actor.cfg.algorithm.adv_type = "raw"
    actor.cfg.algorithm.reward_type = "chunk_level"
    actor.cfg.algorithm.group_size = 1
    actor.cfg.algorithm.adv_norm_scope = "env"
    if normalize_cfg is not None:
        actor.cfg.algorithm.normalize_advantages = normalize_cfg
    actor._env_algorithm_cfgs = {
        spec.name: spec.algorithm_cfg(actor.cfg.algorithm)
        for spec in actor._rollout_geometry.layout.specs
    }
    batch = _embodied_batch(2, 2)
    batch["rewards"] = torch.tensor([[[1.0], [3.0]], [[0.0], [0.0]]])
    batch["loss_mask"] = torch.ones(2, 2, 1, dtype=torch.bool)
    actor.env_batches = {None: batch}
    actor._group_success_metrics = {}
    actor._timer_metrics = {}
    actor._accelerator_type = None

    actor.compute_advantages_and_returns()

    assert len(metrics_calls) == 1
    [pool] = actor.rollout_batches
    advantages = pool["advantages"]
    if expect_normalized:
        assert abs(advantages.mean().item()) < 1e-4
        assert abs(advantages.std().item() - 1.0) < 1e-3
    else:
        assert torch.allclose(
            advantages.reshape(-1), torch.tensor([1.0, 3.0, 1.0, 3.0])
        )


def test_off_policy_targets_discount_each_sample_with_its_envs_gamma():
    actor = _embodied_actor(
        OmegaConf.create({"envs": {"a": _embodied_env(2), "b": _embodied_env(2)}})
    )
    actor.cfg.algorithm.gamma = 0.99
    layout = actor._rollout_geometry.layout

    def env_values(env_index):
        actor._env_algorithm_cfgs = {
            spec.name: spec.algorithm_cfg(actor.cfg.algorithm) for spec in layout.specs
        }
        return actor._env_values("gamma", env_index, torch.float32)

    # Envs that share algorithm.gamma keep the float SAC and RLT used before.
    assert env_values(torch.tensor([1, 0])) == 0.99
    actor.cfg.algorithm.envs = {"b": {"gamma": 0.9}}
    # Index -1 is a demo sample, which takes algorithm.gamma.
    assert torch.allclose(
        env_values(torch.tensor([1, 0, -1])), torch.tensor([[0.9], [0.99], [0.99]])
    )


def test_off_policy_bf16_gamma_exponentiates_in_fp32_before_casting():
    from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin

    actor = _embodied_actor(
        OmegaConf.create({"envs": {"a": _embodied_env(2), "b": _embodied_env(2)}})
    )
    actor.cfg.algorithm.gamma = 0.999
    actor.cfg.algorithm.envs = {"b": {"gamma": 0.99}}
    actor.torch_dtype = torch.bfloat16
    actor._env_algorithm_cfgs = {
        spec.name: spec.algorithm_cfg(actor.cfg.algorithm)
        for spec in actor._rollout_geometry.layout.specs
    }

    gamma = actor._env_values("gamma", torch.tensor([0, 1]), torch.float32)
    assert gamma.dtype == torch.float32
    discount = (gamma**8).to(torch.bfloat16)
    expected_a = (torch.tensor(0.999, dtype=torch.float32) ** 8).to(torch.bfloat16)
    assert discount[0].item() == pytest.approx(expected_a.item())
    assert discount[0].item() < 1.0

    rlt = object.__new__(RLTACLossMixin)
    rlt.torch_dtype = torch.bfloat16
    rewards = torch.ones((2, 8), dtype=torch.bfloat16)
    discounted = rlt._discounted_chunk_rewards(rewards, gamma)
    expected_r0 = sum(0.999**k for k in range(8))
    assert discounted.dtype == torch.bfloat16
    assert abs(discounted[0].item() - expected_r0) < 0.05
    assert discounted[0].item() < 8.0


def test_multi_env_pooled_rollout_metrics_merge_per_env_stats_without_extra_reduction(
    tmp_path, monkeypatch
):
    from rlinf.utils.metric_utils import (
        compute_rollout_metric_stats,
        compute_rollout_metrics,
    )
    from rlinf.workers.actor import embodied_fsdp_actor_worker as actor_mod

    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)
    calls = []

    def _spy(batch):
        calls.append(batch)
        return compute_rollout_metric_stats(batch)

    monkeypatch.setattr(actor_mod, "compute_rollout_metric_stats", _spy)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1
    )
    try:
        actor = _embodied_actor(
            OmegaConf.create({"envs": {"a": _embodied_env(2), "b": _embodied_env(2)}})
        )
        actor.cfg.runner = {"task_type": "embodied"}
        actor.cfg.actor.model = {"num_action_chunks": 1}
        actor.cfg.algorithm.adv_type = "raw"
        actor.cfg.algorithm.reward_type = "chunk_level"
        actor.cfg.algorithm.group_size = 1
        actor.cfg.algorithm.adv_norm_scope = "env"
        actor.cfg.algorithm.normalize_advantages = False
        actor._env_algorithm_cfgs = {
            spec.name: spec.algorithm_cfg(actor.cfg.algorithm)
            for spec in actor._rollout_geometry.layout.specs
        }
        batch_a = _embodied_batch(2, 2)
        batch_a["rewards"] = torch.tensor([[[1.0], [5.0]], [[3.0], [7.0]]])
        batch_a["loss_mask"] = torch.tensor([[[True], [False]], [[True], [True]]])
        batch_b = _embodied_batch(2, 2)
        batch_b["rewards"] = torch.tensor([[[10.0], [20.0]], [[30.0], [40.0]]])
        batch_b["loss_mask"] = torch.zeros(2, 2, 1, dtype=torch.bool)
        actor.env_batches = {"a": batch_a, "b": batch_b}
        actor._group_success_metrics = {}
        actor._timer_metrics = {}
        actor._accelerator_type = None

        metrics = actor.compute_advantages_and_returns()

        assert len(calls) == 2
        expected_pooled = compute_rollout_metrics(
            {
                "rewards": torch.cat(
                    [batch_a["rewards"].reshape(-1), batch_b["rewards"].reshape(-1)]
                ),
                "advantages": torch.cat(
                    [
                        batch_a["advantages"].reshape(-1),
                        batch_b["advantages"].reshape(-1),
                    ]
                ),
                "loss_mask": torch.cat(
                    [batch_a["loss_mask"].reshape(-1), batch_b["loss_mask"].reshape(-1)]
                ),
            }
        )
        for key, value in expected_pooled.items():
            assert metrics[key] == pytest.approx(value), key
    finally:
        dist.destroy_process_group()


def test_one_env_trains_on_the_same_batch_and_loss_weights_as_before():
    from rlinf.utils.nested_dict_process import process_nested_dict_for_train
    from rlinf.utils.utils import compute_trajectory_loss_mask

    actor = _embodied_actor(OmegaConf.create(_embodied_env(4)), rank=1)
    batch = _embodied_batch(4, 2, done_at=2)
    batch["loss_mask"], batch["loss_mask_sum"] = compute_trajectory_loss_mask(
        batch["dones"], "action_level"
    )
    expected = dict(batch)
    expected["loss_mask_ratio"] = batch["loss_mask_sum"] * 1.0 / 4
    shuffle_id = torch.randperm(8, generator=torch.Generator().manual_seed(3 + 1))
    expected = process_nested_dict_for_train(expected, shuffle_id)

    actor.env_batches = {None: dict(batch)}
    actor.rollout_batches = actor._merge_env_batches()
    actor._order_training_batch()

    [pool] = actor.rollout_batches
    assert pool.keys() == expected.keys()
    for key, value in expected.items():
        assert torch.equal(pool[key], value), key
    assert actor._global_batch_plan == [[4], [4]]


def test_every_trajectory_weighs_the_same_whatever_its_env_horizon():
    actor = _embodied_actor(
        OmegaConf.create(
            {
                "envs": {
                    "short": _embodied_env(2, ignore_terminations=True),
                    "long": _embodied_env(4, ignore_terminations=True),
                }
            }
        )
    )
    actor.env_batches = {
        "short": _embodied_batch(2, 2, marker=1.0),
        "long": _embodied_batch(4, 2, marker=2.0),
    }

    [merged] = actor._merge_env_batches()

    weights = 1.0 / merged["loss_mask_ratio"].squeeze(-1)
    short = weights[merged["advantages"].squeeze(-1) == 1.0]
    long = weights[merged["advantages"].squeeze(-1) == 2.0]
    # Each env holds 2 trajectories, so one trajectory's steps sum to half.
    assert torch.allclose(short.sum() / 2, long.sum() / 2)
    assert merged["loss_mask"].all()


def test_unmixed_global_batches_hold_one_env_in_an_order_all_ranks_share():
    mode_cfg = OmegaConf.create(
        {"envs": {"short": _embodied_env(2), "long": _embodied_env(4)}}
    )
    env_orders = []
    for rank in (0, 1):
        actor = _embodied_actor(mode_cfg, mix_envs=False, rank=rank, world_size=2)
        actor.env_batches = {
            "short": _embodied_batch(2, 2, marker=1.0),
            "long": _embodied_batch(4, 2, marker=2.0),
        }
        actor.rollout_batches = actor._merge_env_batches()
        actor._order_training_batch()

        markers = [
            torch.cat([batch["advantages"] for _, batch in micro_batches]).unique()
            for micro_batches in actor._global_batch_entries()
        ]
        assert all(len(marker) == 1 for marker in markers)
        env_orders.append([marker.item() for marker in markers])

    assert env_orders[0] == env_orders[1]
    assert sorted(env_orders[0]) == [1.0, 2.0, 2.0]


def test_envs_with_different_policy_inputs_train_in_separate_micro_batches():
    actor = _embodied_actor(
        OmegaConf.create(
            {"envs": {"one_view": _embodied_env(2), "two_views": _embodied_env(2)}}
        )
    )
    one_view = _embodied_batch(2, 2, marker=1.0)
    one_view["forward_inputs"] = {"pixel_values": torch.zeros(2, 2, 1, 8)}
    two_views = _embodied_batch(2, 2, marker=2.0)
    two_views["forward_inputs"] = {"pixel_values": torch.zeros(2, 2, 2, 8)}
    actor.env_batches = {"one_view": one_view, "two_views": two_views}

    actor.rollout_batches = actor._merge_env_batches()
    actor._order_training_batch()
    global_batches = [
        [batch for _, batch in entries] for entries in actor._global_batch_entries()
    ]

    assert len(actor.rollout_batches) == 2
    # 8 samples make 2 global batches of 4, each taking 2 samples of each format.
    assert actor._global_batch_plan == [[2, 2], [2, 2]]
    for micro_batches in global_batches:
        assert sorted(
            batch["advantages"].unique().item() for batch in micro_batches
        ) == [
            1.0,
            2.0,
        ]
        for batch in micro_batches:
            views = batch["forward_inputs"]["pixel_values"].shape[1]
            assert views == batch["advantages"].unique().item()


def test_envs_with_model_env_profiles_stay_in_separate_pools_even_with_same_shape():
    actor = _embodied_actor(
        OmegaConf.create(
            {"envs": {"env_a": _embodied_env(2), "env_b": _embodied_env(2)}}
        )
    )
    actor.cfg.actor.model = OmegaConf.create(
        {
            "model_type": "openpi",
            "envs": {
                "env_a": {"config_name": "pi05_libero", "action_dim": 7},
                "env_b": {"config_name": "pi05_droid_robolab", "action_dim": 8},
            },
        }
    )
    # Identical tensor keys and shapes on purpose: model.envs profiles alone
    # must keep them in separate pools and pass env_name to each micro-batch.
    batch_a = _embodied_batch(2, 2, marker=1.0)
    batch_a["forward_inputs"] = {"state": torch.zeros(2, 2, 8)}
    batch_b = _embodied_batch(2, 2, marker=2.0)
    batch_b["forward_inputs"] = {"state": torch.zeros(2, 2, 8)}
    actor.env_batches = {"env_a": batch_a, "env_b": batch_b}

    actor.rollout_batches = actor._merge_env_batches()
    actor._order_training_batch()
    entries = list(actor._global_batch_entries())

    assert len(actor.rollout_batches) == 2
    assert actor._pool_env_names == ["env_a", "env_b"]
    for global_entries in entries:
        seen = {
            env_name: batch["advantages"].unique().item()
            for env_name, batch in global_entries
        }
        assert seen == {"env_a": 1.0, "env_b": 2.0}


def test_merge_env_batches_unifies_partial_valid_action_mask_across_envs():
    actor = _embodied_actor(
        OmegaConf.create(
            {"envs": {"masked_env": _embodied_env(2), "plain_env": _embodied_env(2)}}
        )
    )
    masked_batch = _embodied_batch(2, 2, marker=1.0)
    masked_batch["valid_action_mask"] = torch.tensor(
        [[[True], [False]], [[True], [True]]], dtype=torch.bool
    )
    plain_batch = _embodied_batch(2, 2, marker=2.0)
    actor.env_batches = {"masked_env": masked_batch, "plain_env": plain_batch}

    pools = actor._merge_env_batches()

    assert len(pools) == 1
    expected_mask = torch.cat(
        [
            torch.tensor([[True], [False], [True], [True]], dtype=torch.bool),
            torch.ones((4, 1), dtype=torch.bool),
        ],
        dim=0,
    )
    assert torch.equal(pools[0]["valid_action_mask"], expected_mask)

    # When no env emits valid_action_mask, _merge_env_batches does not fabricate one.
    plain_actor = _embodied_actor(
        OmegaConf.create(
            {"envs": {"env_a": _embodied_env(2), "env_b": _embodied_env(2)}}
        )
    )
    plain_actor.env_batches = {
        "env_a": _embodied_batch(2, 2, marker=1.0),
        "env_b": _embodied_batch(2, 2, marker=2.0),
    }
    [plain_pool] = plain_actor._merge_env_batches()
    assert "valid_action_mask" not in plain_pool

    # _normalize_advantages_jointly keeps masked-out slots at exact 0.0.
    norm_actor = _embodied_actor(
        OmegaConf.create(
            {"envs": {"env_a": _embodied_env(2), "env_b": _embodied_env(2)}}
        )
    )
    batch_a = _embodied_batch(2, 2, marker=1.0)
    batch_a["advantages"] = torch.tensor([[[1.0], [3.0]], [[5.0], [99.0]]])
    batch_a["loss_mask"] = torch.tensor(
        [[[True], [True]], [[True], [False]]], dtype=torch.bool
    )
    batch_b = _embodied_batch(2, 2, marker=2.0)
    batch_b["advantages"] = torch.tensor([[[2.0], [4.0]], [[6.0], [-50.0]]])
    batch_b["loss_mask"] = torch.tensor(
        [[[True], [True]], [[True], [False]]], dtype=torch.bool
    )
    norm_actor.env_batches = {"env_a": batch_a, "env_b": batch_b}
    norm_actor._normalize_advantages_jointly()
    assert norm_actor.env_batches["env_a"]["advantages"][1, 1, 0].item() == 0.0
    assert norm_actor.env_batches["env_b"]["advantages"][1, 1, 0].item() == 0.0


def _check_dagger_lerobot_ranks(rank, root):
    import asyncio
    import threading
    from types import SimpleNamespace

    from rlinf.data.datasets.dagger import RollingLeRobotDataset
    from rlinf.workers.actor import fsdp_dagger_policy_worker as dagger
    from rlinf.workers.actor.async_fsdp_dagger_policy_worker import (
        AsyncEmbodiedDAGGERFSDPPolicy,
    )

    Worker.torch_platform = torch.cpu
    actor = _embodied_actor(
        _embodied_env(1),
        rank=rank,
        world_size=2,
        actor_cls=AsyncEmbodiedDAGGERFSDPPolicy,
    )
    actor._logger = logging.getLogger(__name__)
    actor._stacklevel = 1
    actor._lerobot_recv_error = actor._lerobot_loader = None
    actor.enable_online_lerobot = True
    actor.dataset = RollingLeRobotDataset(root_dir=root, in_memory_mode=True)
    actor._lerobot_resume_done = True
    actor._lerobot_resume_error = actor._lerobot_resume_thread = None
    actor._lerobot_archive_error = OSError("write failed") if rank == 1 else None
    actor.device = "cpu"
    actor.is_weight_offloaded = actor.is_optimizer_offloaded = False
    actor._accelerator_type = None
    actor._timer_metrics = {}
    actor._pending_archive_lock = threading.RLock()
    actor._pending_archive_episodes = []
    dist.init_process_group(
        "gloo", init_method=f"file://{root}/group", rank=rank, world_size=2
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(dagger, "time", SimpleNamespace(monotonic=lambda: 100.0))
            for timestamps, expected_age in (
                ((None, None), -1),
                ((None, 94.0), 6),
                ((98.0, 94.0), 4),
            ):
                actor._last_lerobot_episode_time = timestamps[rank]
                metrics = actor.process_train_metrics(
                    {"dagger/actor_loss": [2 * rank, 2 * rank + 2]}
                )
                assert metrics["dagger/actor_loss"] == 2
                assert (
                    metrics["lerobot_dataset/recv/last_episode_age_s"] == expected_age
                )
                assert metrics["lerobot_dataset/archive/errors"] == 1
        with pytest.raises(RuntimeError, match="archive or resume failed") as error:
            actor._skip_lerobot_training()
        assert error.value.__cause__ is actor._lerobot_archive_error
        with pytest.raises(RuntimeError, match="archive or resume failed") as error:
            actor.save_checkpoint(str(root / "ckpt"), step=1)
        assert error.value.__cause__ is actor._lerobot_archive_error
        assert not (root / "ckpt").exists()
        actor._lerobot_archive_error = None
        if rank == 1:

            def disconnect():
                raise ConnectionError("channel disconnected")

            asyncio.run(
                actor.recv_rollout_trajectories(SimpleNamespace(get_nowait=disconnect))
            )
            actor._recv_lerobot_thread.join(timeout=5)
        with pytest.raises(RuntimeError, match="LeRobot") as error:
            actor._skip_lerobot_training()
        if rank == 1:
            assert isinstance(error.value.__cause__, ConnectionError)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
def test_dagger_lerobot_distributed_metrics_and_checkpoint_failure(tmp_path):
    _spawn_with_timeout(_check_dagger_lerobot_ranks, args=(tmp_path,), nprocs=2)


def test_preprocess_loss_inputs_reads_trailing_action_dim_for_3d_logprobs():
    from rlinf.algorithms.utils import preprocess_loss_inputs

    for env_action_dim in (7, 8, 14):
        logprobs = torch.randn(2, 5, env_action_dim)
        old_logprobs = torch.randn(2, 5, env_action_dim)
        advantages = torch.randn(2, 1)
        out = preprocess_loss_inputs(
            logprobs=logprobs,
            old_logprobs=old_logprobs,
            advantages=advantages,
            logprob_type="chunk_level",
            reward_type="chunk_level",
            single_action_dim=14,
        )
        assert out["logprobs"].shape == (2,)
        torch.testing.assert_close(out["logprobs"], logprobs.sum(dim=(1, 2)))


@pytest.mark.parametrize("all_inactive", [False, True])
def test_art_metrics_weight_active_samples_across_microbatches(
    tmp_path, monkeypatch, all_inactive
):
    from rlinf.algorithms.diffusion.art import compute_art_loss
    from rlinf.utils.metric_utils import append_to_dict
    from rlinf.workers.actor.fsdp_art_policy_worker import EmbodiedARTFSDPPolicy

    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1
    )
    try:
        current = torch.tensor(
            [[-0.25, -0.25], [0.5, 0.5], [0.25, 0.25], [0.5, 0.5]]
        ).repeat(2, 1)
        magnitude = (
            torch.zeros(8)
            if all_inactive
            else torch.tensor([1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0])
        )
        config = OmegaConf.create(
            {"art_mask_metric": "fixed_mse", "art_mask_threshold": 0.01}
        )
        results = []
        for micro_batch_size in (1, 2, 4, 8):
            metrics = {}
            for start in range(0, 8, micro_batch_size):
                velocity = current[start : start + micro_batch_size]
                _, step_metrics = compute_art_loss(
                    velocity,
                    torch.zeros_like(velocity),
                    torch.full((micro_batch_size,), 0.5),
                    torch.full((micro_batch_size,), 0.25),
                    torch.ones_like(velocity),
                    magnitude[start : start + micro_batch_size],
                    config=config,
                )
                append_to_dict(metrics, step_metrics)
            results.append(EmbodiedARTFSDPPolicy._reduce_training_metrics(metrics))
        assert results[0] == pytest.approx(results[1])
        assert results[0] == pytest.approx(results[2])
        assert results[0] == pytest.approx(results[3])
        assert results[0]["actor/mask_frac"] == (0.0 if all_inactive else 0.5)
        assert "actor/active_count" not in results[0]
    finally:
        dist.destroy_process_group()


class _CausalLanguageModel(nn.Module):
    """Small causal model with sequence boundaries supplied by position IDs."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 8)
        self.projection = nn.Linear(8, 32)

    def forward(self, input_ids, position_ids, attention_mask=None, **kwargs):
        from types import SimpleNamespace

        hidden = self.embedding(input_ids)
        segments = (position_ids == 0).cumsum(dim=-1)
        allowed = (segments.unsqueeze(2) == segments.unsqueeze(1)) & (
            position_ids.unsqueeze(2) >= position_ids.unsqueeze(1)
        )
        if attention_mask is not None:
            allowed = allowed & attention_mask.unsqueeze(1)
        attended = torch.nn.functional.scaled_dot_product_attention(
            hidden.unsqueeze(1),
            hidden.unsqueeze(1),
            hidden.unsqueeze(1),
            attn_mask=allowed.unsqueeze(1),
        ).squeeze(1)
        return SimpleNamespace(logits=self.projection(attended))


def _multi_turn_actor(dynamic):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    actor = object.__new__(MAFSDPActor)
    actor._payload_channels = None
    actor._mm_image_cache = {}
    actor._blob_client_pool = None
    actor.torch_platform = torch.cpu
    actor.reinpp_kl_beta = 0.0
    actor.enable_dynamic_batch_size = dynamic
    actor.max_tokens_per_mbs = 20
    actor.tokenizer = SimpleNamespace(eos_token_id=0)
    actor.amp_context = nullcontext()
    actor.entropy_op_type = "torch"
    actor.cfg = OmegaConf.create(
        {
            "algorithm": {
                "sampling_params": {"temperature": 0.8},
                "logprob_forward_micro_batch_size": 3,
            },
            "actor": {"model": {"encoder_seq_length": 32}},
        }
    )
    torch.manual_seed(42)
    actor.model = _CausalLanguageModel()
    return actor


def _multi_turn_batch():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    lengths = (1, 5, 9, 14)
    return DynamicRolloutResult(
        num_sequence=4,
        group_size=2,
        idx_to_traj=[0, 0, 1, 1],
        input_ids=[(torch.arange(n) % 29 + 1).tolist() for n in lengths],
        prompt_lengths=[1, 3, 4, 5],
        response_lengths=[0, 2, 5, 9],
        is_end=[False, False, True, True],
        rewards=[1.0, 1.0, 0.0, 0.0],
    ).to_actor_batch()


@pytest.mark.parametrize("dynamic", [False, True])
def test_multi_turn_fsdp_forward_matches_individual_sequences_and_gradients(dynamic):
    import copy

    from rlinf.utils.utils import compute_entropy_from_logits

    actor = _multi_turn_actor(dynamic)
    batch = _multi_turn_batch()
    baseline = copy.deepcopy(actor.model)
    actual_probs, actual_entropy = actor.forward_batch(batch, True)
    expected_probs, expected_entropy = [], []
    for row, positions in zip(batch["input_ids"], batch["position_ids"]):
        logits = baseline(row.unsqueeze(0), positions.unsqueeze(0)).logits / 0.8
        values = actor.compute_logprobs(logits[:, :-1], row[1:].unsqueeze(0))[0]
        expected_probs.append(torch.cat((values.new_zeros(1), values)))
        values = compute_entropy_from_logits(logits[:, :-1])[0]
        expected_entropy.append(torch.cat((values.new_zeros(1), values)))
    for actual, expected in zip(
        actual_probs + actual_entropy, expected_probs + expected_entropy, strict=True
    ):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    actual_loss = sum(
        (prob[mask] - 0.03 * entropy[mask]).sum()
        for prob, entropy, mask in zip(
            actual_probs, actual_entropy, batch["response_mask"]
        )
    )
    expected_loss = sum(
        (prob[mask] - 0.03 * entropy[mask]).sum()
        for prob, entropy, mask in zip(
            expected_probs, expected_entropy, batch["response_mask"]
        )
    )
    actual_loss.backward()
    expected_loss.backward()
    for actual, expected in zip(
        actor.model.parameters(), baseline.parameters(), strict=True
    ):
        torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(
    ("lengths", "micro_batch_size", "expected_batch_sizes"),
    [((1, 5, 9, 14), 3, [2, 2]), ((7, 3, 9, 5, 11), 2, [2, 2, 1])],
)
def test_multi_turn_fsdp_inference_keeps_order_and_tail(
    tmp_path, dynamic, lengths, micro_batch_size, expected_batch_sizes
):
    actor = _multi_turn_actor(dynamic)
    actor.cfg.algorithm.logprob_forward_micro_batch_size = micro_batch_size
    batch = {
        "input_ids": [torch.arange(n) % 29 + 1 for n in lengths],
        "position_ids": [torch.arange(n) for n in lengths],
    }
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1
    )
    try:
        with torch.no_grad():
            expected = actor.forward_batch(batch)
            batch_sizes = []
            hook = actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: batch_sizes.append(
                    kwargs["input_ids"].size(0)
                ),
                with_kwargs=True,
            )
            try:
                actual, reference = actor.inference_step(batch, False)
            finally:
                hook.remove()
        assert reference is None
        assert [len(row) for row in actual] == list(lengths)
        if not dynamic:
            assert batch_sizes == expected_batch_sizes
        for row, expected_row in zip(actual, expected, strict=True):
            assert row.device.type == "cpu" and not row.requires_grad
            torch.testing.assert_close(row, expected_row)
    finally:
        dist.destroy_process_group()


def _multi_turn_fsdp_uneven_inference(rank, dynamic, rendezvous):
    from torch.nn.parallel import DistributedDataParallel

    actor = _multi_turn_actor(dynamic)
    count = (1, 7)[rank]
    batch = {
        "input_ids": [torch.arange(n + 2) % 29 + 1 for n in range(count)],
        "position_ids": [torch.arange(n + 2) for n in range(count)],
    }
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        actor.model.register_buffer("inference_calls", torch.zeros(1))
        actor.model = DistributedDataParallel(actor.model)
        calls = []
        actor.model.register_forward_hook(lambda *_: calls.append(1))
        with torch.no_grad():
            expected = actor.forward_batch(batch)
            calls.clear()
            actual, reference = actor.inference_step(batch, False)
        assert reference is None
        assert len(calls) == (2 if dynamic else 3)
        assert len(batch["input_ids"]) == len(actual) == count
        for row, expected_row in zip(actual, expected, strict=True):
            torch.testing.assert_close(row, expected_row)
        dist.barrier()
    finally:
        # Release DDP's strong reference to ProcessGroupGloo before destroying the
        # group so Gloo tears down synchronously while both ranks are still alive.
        actor.model = None
        gc.collect()
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("dynamic", [False, True])
def test_multi_turn_fsdp_inference_aligns_uneven_dp_forwards(tmp_path, dynamic):
    _spawn_with_timeout(
        _multi_turn_fsdp_uneven_inference,
        args=(dynamic, str(tmp_path / "rendezvous")),
        nprocs=2,
    )


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(
    "aggregation", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum"]
)
@pytest.mark.parametrize("auxiliary_losses", [False, True])
def test_multi_turn_fsdp_actor_backward_matches_real_rows(
    dynamic, aggregation, auxiliary_losses
):
    import copy

    from rlinf.algorithms.losses import compute_ppo_actor_loss
    from rlinf.algorithms.utils import kl_penalty
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
    from rlinf.utils.utils import get_loss_agg_func

    actor = _multi_turn_actor(dynamic)
    actor.task_type = "reasoning"
    actor.gradient_accumulation = 1
    actor.calculate_entropy = actor.calculate_entropy_loss = auxiliary_losses
    actor.kl_beta = 0.1 if auxiliary_losses else 0.0
    actor.kl_penalty_type = "low_var_kl"
    actor.loss_agg_func = get_loss_agg_func(aggregation)
    actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
    actor._strategy = FSDPStrategy(
        OmegaConf.create({"fsdp_config": {"enable_gradient_accumulation": False}}), 1
    )
    actor.cfg.algorithm.ratio_clip_eps = 0.2
    actor.cfg.algorithm.loss_type = "actor"
    actor.cfg.algorithm.entropy_bonus = 0.03 if auxiliary_losses else 0.0
    batch = _multi_turn_batch()
    with torch.no_grad():
        old = actor.forward_batch(batch)
    batch["recomputed_logprobs"] = old
    batch["ref_logprobs"] = [row - 0.1 for row in old]
    batch["advantages"] = [mask.float() for mask in batch["response_mask"]]
    batch["loss_scales"] = [mask.float() * 0.5 for mask in batch["response_mask"]]
    baseline_model = copy.deepcopy(actor.model)
    actor.model = baseline_model
    probabilities, entropy = actor.forward_batch(batch, True)
    expected = DynamicRolloutResult.materialize_actor_batch(
        {
            **batch,
            "logprobs": probabilities,
            "entropy": entropy,
        },
        32,
        0,
    )
    real_rows = expected["response_mask"].any(dim=-1)
    expected = {
        key: expected[key][real_rows]
        for key in (
            "logprobs",
            "recomputed_logprobs",
            "ref_logprobs",
            "advantages",
            "loss_scales",
            "entropy",
            "response_mask",
        )
    }
    mask = expected["response_mask"]
    loss, _ = compute_ppo_actor_loss(
        logprobs=expected["logprobs"],
        old_logprobs=expected["recomputed_logprobs"],
        advantages=expected["advantages"] * expected["loss_scales"],
        loss_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        loss_agg_func=actor.loss_agg_func,
        fast_path_zero_loss_mask=False,
    )
    if auxiliary_losses:
        loss = loss - 0.03 * actor.loss_agg_func(expected["entropy"], mask)
        loss = loss + 0.1 * actor.loss_agg_func(
            kl_penalty(expected["logprobs"], expected["ref_logprobs"], "low_var_kl")
            * expected["loss_scales"],
            mask,
        )
    loss.backward()
    expected_grads = [
        parameter.grad.clone() for parameter in baseline_model.parameters()
    ]
    assert any(gradient.count_nonzero() for gradient in expected_grads)
    baseline_model.zero_grad()
    actual_metrics = actor.forward_backward_batch(0, batch, 1)
    torch.testing.assert_close(actual_metrics["actor/final_loss"], loss.detach())
    for parameter, gradient in zip(
        actor.model.parameters(), expected_grads, strict=True
    ):
        torch.testing.assert_close(parameter.grad, gradient)
    assert all(
        isinstance(row, torch.Tensor) and row.ndim == 1 for row in batch["input_ids"]
    )


def test_multi_turn_fsdp_dense_splitter_keeps_existing_layout(tmp_path):
    from rlinf.utils.torch_functionals import batch_pad_to_fixed_len
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    rows = _multi_turn_batch()
    dense = {
        key: batch_pad_to_fixed_len(value, 32, 0)
        if isinstance(value, list) and key != "idx_to_traj"
        else value
        for key, value in rows.items()
    }
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1
    )
    try:
        row_iter, row_count, row_indices = _multi_turn_actor(
            True
        )._split_to_micro_batch(rows, True, max_tokens_per_mbs=20, split_num=2)
        dense_iter, dense_count, dense_indices = FSDPActor._split_to_micro_batch(
            dense, True, max_tokens_per_mbs=20, split_num=2
        )
        assert row_count == dense_count and row_indices == dense_indices
        for row_batch, dense_batch in zip(row_iter, dense_iter, strict=True):
            assert dense_batch["input_ids"].ndim == 2
            for row, padded in zip(
                row_batch["input_ids"], dense_batch["input_ids"], strict=True
            ):
                torch.testing.assert_close(row, padded[: len(row)])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("local", "load_balance"), [(True, False), (False, False), (False, True)]
)
def test_multi_turn_fsdp_receive_and_advantages_use_shared_rows(
    tmp_path, local, load_balance
):
    from queue import Queue

    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.scheduler import Channel
    from rlinf.scheduler.channel.channel_worker import LocalChannel

    actor = _multi_turn_actor(False)
    actor.enable_dp_load_balance = load_balance
    actor.cfg.data = {"rollout_batch_size": 2}
    actor.cfg.algorithm.group_size = 2
    actor.cfg.algorithm.adv_type = "grpo_dynamic"
    actor.cfg.algorithm.advantage_mode = "trajectory"
    actor.task_type, actor.reinpp_kl_beta, actor.kl_penalty_type = (
        "reasoning",
        0.0,
        "low_var_kl",
    )
    actor._timer_metrics = {}
    if local:
        channel = Channel()
        channel._initialize(
            "actor-batch", None, None, None, local_channel=LocalChannel()
        )
    else:
        # An in-memory receive endpoint exercises the nonlocal actor boundary.
        channel = Queue()
        channel.is_local = False
    results = []
    for offset in (0, 3):
        result = DynamicRolloutResult(
            num_sequence=2,
            group_size=2,
            idx_to_traj=[0, 1],
            input_ids=[list(range(3 + offset)), list(range(5 + offset))],
            prompt_lengths=[1, 1],
            response_lengths=[2 + offset, 4 + offset],
            rewards=[1.0, 0.0],
            is_end=[True, True],
            rollout_logprobs=[[-0.5] * (2 + offset), [-0.25] * (4 + offset)],
        )
        results.append(result)
        channel.put(result)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1
    )
    try:
        batch, received = actor.get_step_batch(channel)
        assert received == results and channel.empty()
        if not local:
            assert batch["extra:source_dp"].tolist() == [0, 0, 0, 0]
        assert batch["idx_to_traj"] == [0, 1, 2, 3]
        assert [len(row) for row in batch["input_ids"]] == [3, 5, 6, 8]
        batch = actor.compute_advantages_and_returns(batch)
        for row, mask, sign in zip(
            batch["advantages"], batch["response_mask"], (1, -1, 1, -1), strict=True
        ):
            assert row.device.type == "cpu" and row.shape == mask.shape
            torch.testing.assert_close(row, mask.float() * sign / (2**0.5))
    finally:
        dist.destroy_process_group()


def test_multi_turn_fsdp_forwards_extra_fields_and_algorithm_cfg():
    from rlinf.algorithms.registry import ADV_REGISTRY, register_advantage
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    captured = {}

    @register_advantage("test_fsdp_custom_dynamic", dynamic=True)
    def _custom_adv(
        rewards,
        loss_mask,
        extra_fields,
        prompt_lengths,
        is_end,
        algorithm_cfg,
        **kwargs,
    ):
        captured["anchor_state_id"] = extra_fields["anchor_state_id"].cpu()
        captured["prompt_lengths"] = prompt_lengths.cpu()
        captured["is_end"] = is_end.cpu()
        captured["step_advantage_w"] = algorithm_cfg["step_advantage_w"]
        weight = algorithm_cfg["step_advantage_w"]
        anchors = extra_fields["anchor_state_id"].to(rewards.dtype)
        return [
            mask.to(rewards.dtype) * (reward + weight * anchor)
            for mask, reward, anchor in zip(loss_mask, rewards, anchors)
        ], None

    actor = _multi_turn_actor(False)
    actor.cfg.algorithm.adv_type = "test_fsdp_custom_dynamic"
    actor.cfg.algorithm.group_size = 2
    actor.cfg.algorithm.step_advantage_w = 0.25
    actor.task_type, actor.reinpp_kl_beta, actor.kl_penalty_type = (
        "reasoning",
        0.0,
        "low_var_kl",
    )
    actor._timer_metrics = {}
    result = DynamicRolloutResult(
        num_sequence=2,
        group_size=2,
        idx_to_traj=[0, 1],
        input_ids=[[1, 2, 3], [1, 2, 3, 4]],
        prompt_lengths=[1, 2],
        response_lengths=[2, 2],
        rewards=[1.0, 2.0],
        is_end=[False, True],
        rollout_logprobs=[[-0.5, -0.5], [-0.25, -0.25]],
        extra_fields_train={"anchor_state_id": [4, 8]},
    )
    try:
        batch = actor.compute_advantages_and_returns(result.to_actor_batch())
        torch.testing.assert_close(
            captured["anchor_state_id"], torch.tensor([4, 8], dtype=torch.int64)
        )
        torch.testing.assert_close(
            captured["prompt_lengths"], torch.tensor([1, 2], dtype=torch.int32)
        )
        torch.testing.assert_close(captured["is_end"], torch.tensor([False, True]))
        assert captured["step_advantage_w"] == 0.25
        torch.testing.assert_close(
            batch["advantages"][0], torch.tensor([0.0, 2.0, 2.0])
        )
        torch.testing.assert_close(
            batch["advantages"][1], torch.tensor([0.0, 0.0, 4.0, 4.0])
        )
    finally:
        ADV_REGISTRY.pop("test_fsdp_custom_dynamic", None)


def test_single_turn_fsdp_forwards_algorithm_cfg_to_custom_advantage(monkeypatch):
    from contextlib import nullcontext

    from rlinf.algorithms.registry import ADV_REGISTRY, register_advantage
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    captured = {}

    @register_advantage("test_fsdp_single_turn_custom", requires_group_baseline=True)
    def _custom_single_turn(
        rewards: torch.Tensor,
        loss_mask: torch.Tensor,
        group_size: int,
        algorithm_cfg,
        **kwargs,
    ):
        captured["rewards_shape"] = tuple(rewards.shape)
        captured["mask_shape"] = tuple(loss_mask.shape)
        captured["scale"] = algorithm_cfg["custom_scale"]
        grouped = rewards.reshape(-1, group_size)
        centered = (grouped - grouped.mean(dim=-1, keepdim=True)).reshape(-1)
        return (
            (centered * algorithm_cfg["custom_scale"]).unsqueeze(0).expand_as(loss_mask)
            * loss_mask.to(rewards.dtype),
            None,
        )

    actor = object.__new__(FSDPActor)
    actor.cfg = OmegaConf.create(
        {
            "algorithm": {
                "adv_type": "test_fsdp_single_turn_custom",
                "group_size": 2,
                "custom_scale": 1.5,
            }
        }
    )
    actor.task_type = "reasoning"
    actor.response_len = 3
    actor.reinpp_kl_beta = 0.0
    actor.kl_penalty_type = "low_var_kl"
    actor._accelerator_type = None
    actor._timer_metrics = {}
    actor.worker_timer = lambda *_args, **_kwargs: nullcontext()
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")

    batch = {
        "rewards": torch.tensor([1.0, 3.0]),
        "response_mask": torch.tensor(
            [[False, True, True, False], [False, True, True, True]]
        ),
        "rollout_logprobs": torch.zeros((2, 3)),
    }
    try:
        out = actor.compute_advantages_and_returns(batch)
        assert captured["rewards_shape"] == (2,)
        assert captured["mask_shape"] == (3, 2)
        assert captured["scale"] == 1.5
        expected = torch.tensor([[-1.5, -1.5, 0.0], [1.5, 1.5, 1.5]])
        torch.testing.assert_close(out["advantages"], expected)
    finally:
        ADV_REGISTRY.pop("test_fsdp_single_turn_custom", None)


def test_embodied_fsdp_forwards_algorithm_cfg_to_custom_advantage(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from rlinf.algorithms.registry import ADV_REGISTRY, register_advantage
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(current_device=lambda: torch.device("cpu")),
    )

    captured = {}

    @register_advantage("test_embodied_custom_adv")
    def _custom_embodied_adv(rewards, algorithm_cfg, **kwargs):
        captured["scale"] = algorithm_cfg["custom_scale"]
        return rewards * algorithm_cfg["custom_scale"], None

    actor = object.__new__(EmbodiedFSDPActor)
    algo_cfg = OmegaConf.create(
        {
            "adv_type": "test_embodied_custom_adv",
            "loss_type": "actor",
            "reward_type": "chunk_level",
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "group_size": 1,
            "custom_scale": 3.0,
        }
    )
    actor.cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied"},
            "actor": {"model": {"num_action_chunks": 1}},
            "algorithm": algo_cfg,
        }
    )
    actor._rollout_geometry = SimpleNamespace(
        layout=SimpleNamespace(
            specs=[SimpleNamespace(name="default", scoped=lambda _metrics: {})],
            reference_lengths=lambda _weighting: {"default": 1},
        )
    )
    actor._env_algorithm_cfgs = {"default": algo_cfg}
    actor._accelerator_type = None
    actor._timer_metrics = {}
    actor._group_success_metrics = {}
    actor.env_batches = {
        "default": {
            "rewards": torch.tensor([[[1.0], [2.0]]]),
            "dones": torch.zeros((2, 2, 1), dtype=torch.bool),
            "loss_mask": torch.ones((1, 2, 1), dtype=torch.bool),
            "prev_logprobs": torch.zeros((1, 2, 1)),
        }
    }
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1
    )
    try:
        actor.compute_advantages_and_returns()
        assert captured["scale"] == 3.0
        torch.testing.assert_close(
            actor.rollout_batches[0]["advantages"],
            torch.tensor([[3.0], [6.0]]),
        )
    finally:
        dist.destroy_process_group()
        ADV_REGISTRY.pop("test_embodied_custom_adv", None)


@pytest.mark.parametrize("dense", [False, True])
def test_multi_turn_fsdp_logprob_gap_uses_only_response_tokens(dense):
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.workers.actor.fsdp_actor_worker import compute_rollout_train_kl

    batch = _multi_turn_batch()
    batch["rollout_logprobs"] = [
        torch.full_like(row, -1, dtype=torch.float32) for row in batch["input_ids"]
    ]
    batch["recomputed_logprobs"] = [
        row + 0.1 * (i + 1) for i, row in enumerate(batch["rollout_logprobs"])
    ]
    if dense:
        batch = DynamicRolloutResult.materialize_actor_batch(batch, 32, 0)
    gap = compute_rollout_train_kl(batch, batch["response_mask"])
    torch.testing.assert_close(gap, torch.tensor((2 * 0.2 + 5 * 0.3 + 9 * 0.4) / 16))


def _prefix_async_uneven_replay(rank, rendezvous):
    import queue
    from types import SimpleNamespace
    from unittest.mock import patch

    from rlinf.algorithms.prefix_off_policy.replay import PrefixReplayService
    from rlinf.algorithms.prefix_off_policy.schedule import PrefixUpdateSchedule
    from rlinf.data.schema.embodied_types import Trajectory
    from rlinf.data.storage.replay import TrajectoryReplayBuffer
    from rlinf.workers.actor.fsdp_prefix_off_policy_worker import (
        AsyncPrefixOffPolicyFSDPPolicy,
    )

    cfg = OmegaConf.create({"algorithm": {}, "env": {"train": {}}})
    worker = object.__new__(AsyncPrefixOffPolicyFSDPPolicy)
    worker.replay_service = PrefixReplayService(cfg)
    worker.replay_service.bind_buffers(TrajectoryReplayBuffer(), None)
    worker.update_schedule = PrefixUpdateSchedule(cfg)
    worker._recv_queue = queue.Queue()
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        with patch.object(
            Worker, "torch_platform", SimpleNamespace(current_device=lambda: "cpu")
        ):
            for source_rank in (0, 1):
                if rank == source_rank:
                    worker._recv_queue.put(
                        Trajectory(
                            actions=torch.zeros(1, 1, 2),
                            rewards=torch.ones(1, 1, 1),
                            forward_inputs={
                                "actor_switch": torch.ones(1, 1, 1, dtype=torch.bool)
                            },
                        )
                    )
                worker._drain_received_trajectories()
                dist.barrier()
                metrics = worker.replay_service.collect_metrics()
                assert metrics["replay/actor_switch_rate"] == 1.0
        dist.barrier()
    finally:
        dist.destroy_process_group()
        worker.replay_service.replay_buffer.close()


@pytest.mark.cpu_only
def test_prefix_async_replay_drains_without_rank_collectives(tmp_path):
    _spawn_with_timeout(
        _prefix_async_uneven_replay,
        args=(str(tmp_path / "prefix-replay"),),
        nprocs=2,
    )


@pytest.mark.parametrize(
    "option,value",
    [
        ("async_save", "false"),
        ("async_save_pinned_memory", 1),
        ("async_save_thread_count", True),
        ("async_save_thread_count", 0),
    ],
)
def test_fsdp_rejects_invalid_async_checkpoint_options(option, value):
    cfg = OmegaConf.create({"fsdp_config": {"mixed_precision": {}, option: value}})
    with pytest.raises(ValueError, match=option):
        validate_fsdp_cfg(cfg)


@pytest.mark.parametrize("temporary", [False, True])
def test_async_checkpoint_restores_state_at_submission(
    tmp_path, single_rank_env, monkeypatch, temporary
):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    dist.init_process_group("gloo")
    cfg = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"precision": "fp32"},
                "fsdp_config": {
                    "strategy": "fsdp2",
                    "mixed_precision": {},
                    "async_save": True,
                },
            }
        )
    )
    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)
    manager = FSDPModelManager(cfg, world_size=1, rank=0)
    # Keep accelerator RNG state out of the CPU checkpoint on GPU runners.
    monkeypatch.setattr(Worker, "torch_platform", None)
    monkeypatch.setattr(
        "rlinf.hybrid_engines.fsdp.strategy.base.clear_memory", lambda: None
    )
    model = manager.model = nn.Linear(2, 1, bias=False)
    fully_shard(model, mesh=init_device_mesh("cpu", (1,)))
    optimizer = manager.optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = manager.lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    scheduler.step()
    expected_weight = model.weight.full_tensor().detach().clone()
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    expected_scheduler = copy.deepcopy(scheduler.state_dict())
    expected_rng = torch.get_rng_state()

    # Hold disk I/O until the next update has modified the live tensors.
    write_allowed = Event()
    save = dcp.save

    def delayed_save(*args, **kwargs):
        assert write_allowed.wait(timeout=30)
        return save(*args, **kwargs)

    monkeypatch.setattr(dcp, "save", delayed_save)
    try:
        assert manager.save_checkpoint(str(tmp_path), step=1, is_temporary=temporary)
        assert not manager.poll_checkpoint()
        full_weights = tmp_path / "model_state_dict" / "full_weights.pt"
        if temporary:
            assert not full_weights.exists()
        else:
            exported = torch.load(full_weights, weights_only=True)
            torch.testing.assert_close(exported["weight"], expected_weight)
        model.weight.grad.fill_(torch.rand(()).item())
        optimizer.step()
        scheduler.step()
        assert not torch.equal(model.weight.full_tensor(), expected_weight)
    finally:
        write_allowed.set()
        manager.close_checkpoint()

    manager.load_checkpoint(str(tmp_path))
    torch.testing.assert_close(
        model.weight.full_tensor(), expected_weight, rtol=0, atol=0
    )
    torch.testing.assert_close(
        optimizer.state_dict(), expected_optimizer, rtol=0, atol=0
    )
    assert scheduler.state_dict() == expected_scheduler
    assert torch.equal(torch.get_rng_state(), expected_rng)


def test_async_checkpoint_write_failure_reaches_every_waiter():
    def fail_write():
        raise OSError("disk full")

    task = FSDPCheckpointTask()
    task.start()
    task.submit(fail_write)
    try:
        for finish in (task.wait, task.poll, task.close):
            with pytest.raises(OSError, match="disk full"):
                finish()
    finally:
        task.abort()


def _make_ema_model_manager(
    model: torch.nn.Module,
    *,
    ema_decay: float | None = 0.9,
    ema_device: str = "auto",
    save_full_model_weights: bool = True,
):
    from unittest.mock import MagicMock

    from rlinf.hybrid_engines.fsdp.ema import FSDPEMA
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy

    cfg = OmegaConf.create(
        {
            "optim": {
                "ema_decay": ema_decay,
                "ema_device": ema_device,
            },
            "fsdp_config": {
                "save_full_model_weights": save_full_model_weights,
            },
        }
    )
    mgr = object.__new__(FSDPModelManager)
    mgr._cfg = cfg
    mgr._logger = MagicMock()
    mgr.device = torch.device("cpu")
    mgr.model = model
    mgr.optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.1
    )
    mgr.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(mgr.optimizer, lambda _: 1.0)
    mgr.grad_scaler = torch.amp.GradScaler(enabled=False)
    mgr.optimizer_steps = 0
    mgr.critic_warmup_steps = 0
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr.ema = FSDPEMA.from_config(model, cfg.optim, logger=mgr._logger)
    mgr._checkpoint_task = FSDPCheckpointTask()

    strategy = FSDP2Strategy(cfg, world_size=1)
    strategy.clip_grad_norm_ = MagicMock()
    strategy.offload_param_and_grad = MagicMock()
    strategy.onload_param_and_grad = MagicMock()
    strategy.load_checkpoint = MagicMock()
    mgr._strategy = strategy
    return mgr


def test_fsdp_ema_update_offload_and_checkpoint(tmp_path, monkeypatch, single_rank_env):
    from unittest.mock import MagicMock

    from rlinf.hybrid_engines.fsdp.ema import FSDPEMA

    dist.init_process_group("gloo")
    monkeypatch.setattr(
        "rlinf.hybrid_engines.fsdp.strategy.base.clear_memory", lambda: None
    )
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    model[1].bias.requires_grad_(False)

    # Validation errors on invalid ema_decay / ema_device.
    with pytest.raises(ValueError, match="ema_decay"):
        FSDPEMA(model, decay=1.0)
    with pytest.raises(ValueError, match="ema_device"):
        FSDPEMA(model, decay=0.9, device_mode="tpu")

    mgr = _make_ema_model_manager(model, ema_decay=0.9, ema_device="cpu")
    assert mgr.ema is not None
    assert "1.bias" not in mgr.ema.params
    assert all(t.device.type == "cpu" for t in mgr.ema.params.values())

    # optimizer_step updates EMA on finite grad_norm and skips on non-finite.
    initial_w0 = model[0].weight.detach().clone()
    model[0].weight.grad = torch.ones_like(model[0].weight)
    mgr._strategy.clip_grad_norm_.return_value = torch.tensor(float("nan"))
    mgr.optimizer_step()
    torch.testing.assert_close(mgr.ema.params["0.weight"], initial_w0)

    mgr._strategy.clip_grad_norm_.return_value = torch.tensor(1.0)
    mgr.optimizer_step()
    live_w0 = model[0].weight.detach().clone()
    expected_ema_w0 = 0.9 * initial_w0 + 0.1 * live_w0
    torch.testing.assert_close(mgr.ema.params["0.weight"], expected_ema_w0)

    # save_checkpoint handles offload state cleanly and exports EMA full_weights.pt
    # while preserving raw weights in raw_full_weights.pt.
    ckpt_dir = tmp_path / "ckpt_step_1"
    mgr.is_weight_offloaded = True
    mgr._cfg.fsdp_config.async_save = True
    assert mgr.save_checkpoint(str(ckpt_dir)) is False

    assert mgr.is_weight_offloaded is True
    torch.testing.assert_close(model[0].weight, live_w0)
    assert (ckpt_dir / "ema_checkpoint").is_dir()
    assert list((ckpt_dir / "ema_checkpoint").glob("*.distcp"))
    sd_dir = ckpt_dir / "model_state_dict"
    assert (sd_dir / "raw_full_weights.pt").is_file()
    saved_ema_full = torch.load(sd_dir / "full_weights.pt", weights_only=True)
    saved_raw_full = torch.load(sd_dir / "raw_full_weights.pt", weights_only=True)
    torch.testing.assert_close(saved_ema_full["0.weight"], expected_ema_w0)
    torch.testing.assert_close(saved_raw_full["0.weight"], live_w0)

    # NPU path delegates full_weights save to strategy.save_npu_weight.
    npu_ckpt = tmp_path / "ckpt_npu"
    monkeypatch.setattr(Worker, "torch_device_type", "npu")
    npu_save = MagicMock(side_effect=torch.save)
    monkeypatch.setattr(type(mgr._strategy), "save_npu_weight", npu_save)
    mgr.save_checkpoint(str(npu_ckpt))
    full_path = npu_ckpt / "model_state_dict" / "full_weights.pt"
    assert [call.args[1] for call in npu_save.call_args_list] == [str(full_path)] * 2

    # load_checkpoint restores exact EMA weights without mutating live weights.
    with torch.no_grad():
        model[0].weight.fill_(99.0)
        mgr.ema.params["0.weight"].zero_()
    mgr.is_weight_offloaded = False
    mgr.load_checkpoint(str(ckpt_dir))
    torch.testing.assert_close(model[0].weight, torch.full_like(model[0].weight, 99.0))
    torch.testing.assert_close(mgr.ema.params["0.weight"], expected_ema_w0)

    # Missing EMA dir falls back cleanly to re-initializing from live model.
    mgr.load_checkpoint(str(tmp_path / "no_ema_here"))
    torch.testing.assert_close(
        mgr.ema.params["0.weight"], torch.full_like(model[0].weight, 99.0)
    )


def _ema_reshard_worker(rank, world_size, rendezvous, ckpt_dir, mode, expected_w0):
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )
    from torch.distributed.device_mesh import init_device_mesh

    from rlinf.hybrid_engines.fsdp.ema import FSDPEMA

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(0)
        base = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
        base._no_split_modules = ["Linear"]
        model = apply_fsdp2_to_model(
            base,
            {},
            init_device_mesh("cpu", (world_size,)),
            MixedPrecisionPolicy(),
            OffloadPolicy(),
            reshard_after_forward=True,
        )
        ema = FSDPEMA(model, decay=0.5, device_mode="auto")

        if mode == "save":
            # Set distinct EMA vs live weights.
            with torch.no_grad():
                for name, tensor in ema.params.items():
                    if name == "0.weight":
                        tensor.fill_(expected_w0)
            ema.save_checkpoint(
                model,
                strategy=None,
                save_path=ckpt_dir,
                save_full_model_weights=False,
            )
        elif mode == "load":
            with torch.no_grad():
                for tensor in ema.params.values():
                    tensor.zero_()
            live_before = {
                k: v.detach().cpu().clone()
                for k, v in get_model_state_dict(
                    model=model,
                    options=StateDictOptions(full_state_dict=True, cpu_offload=True),
                ).items()
            }
            ema.load_checkpoint(model, ckpt_dir)
            # Live weights must remain unchanged after EMA DCP load.
            live_after = get_model_state_dict(
                model=model,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )
            if rank == 0:
                torch.testing.assert_close(
                    live_after["0.weight"], live_before["0.weight"]
                )
            # Swap restored EMA into model and verify full resharded EMA tensor.
            with ema.swap_weights(model):
                ema_full = {
                    k: v.detach().cpu().clone()
                    for k, v in get_model_state_dict(
                        model=model,
                        options=StateDictOptions(
                            full_state_dict=True, cpu_offload=True
                        ),
                    ).items()
                }
            if rank == 0:
                torch.testing.assert_close(
                    ema_full["0.weight"],
                    torch.full_like(ema_full["0.weight"], expected_w0),
                )
        elif mode == "missing":
            # Must not deadlock when ema_checkpoint/ is absent on multi-rank resume.
            ema.load_checkpoint(model, ckpt_dir)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
def test_fsdp_ema_checkpoint_reshard_across_world_sizes(tmp_path):
    ckpt_2_to_1 = str(tmp_path / "ema_reshard_2_to_1")
    # Save on 2 ranks (FSDP2 sharded DTensor), load on 1 rank (scale-down reshard).
    _spawn_with_timeout(
        _ema_reshard_worker,
        args=(2, str(tmp_path / "r_save_2"), ckpt_2_to_1, "save", 3.25),
        nprocs=2,
    )
    _spawn_with_timeout(
        _ema_reshard_worker,
        args=(1, str(tmp_path / "r_load_1"), ckpt_2_to_1, "load", 3.25),
        nprocs=1,
    )
    # Save on 1 rank, load on 2 ranks (scale-up reshard).
    ckpt_1_to_2 = str(tmp_path / "ema_reshard_1_to_2")
    _spawn_with_timeout(
        _ema_reshard_worker,
        args=(1, str(tmp_path / "r_save_1"), ckpt_1_to_2, "save", -1.75),
        nprocs=1,
    )
    _spawn_with_timeout(
        _ema_reshard_worker,
        args=(2, str(tmp_path / "r_load_2"), ckpt_1_to_2, "load", -1.75),
        nprocs=2,
    )
    # Missing-EMA multi-rank resume must not deadlock.
    _spawn_with_timeout(
        _ema_reshard_worker,
        args=(2, str(tmp_path / "r_missing"), str(tmp_path / "absent"), "missing", 0.0),
        nprocs=2,
    )


def test_build_lr_scheduler_ignores_legacy_warmup_style_with_warning():
    from unittest.mock import MagicMock

    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    mgr = object.__new__(FSDPModelManager)
    mgr._logger = MagicMock()
    param = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([param], lr=1e-3)
    optim_cfg = OmegaConf.create(
        {
            "warmup_style": "cosine",
            "lr_warmup_steps": 0,
            "total_training_steps": 10,
        }
    )

    scheduler = mgr.build_lr_scheduler(optimizer=optimizer, optim_config=optim_cfg)
    assert mgr._logger.warning.called
    for _ in range(10):
        optimizer.step()
        scheduler.step()
    # Must stay constant (1e-3) instead of silently decaying via cosine.
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)


def _has_accelerator() -> bool:
    return (
        Worker.torch_platform is not None
        and Worker.torch_device_type is not None
        and Worker.torch_platform.is_available()
    )


def _test_device() -> torch.device:
    if _has_accelerator():
        return torch.device(f"{Worker.torch_device_type}:0")
    return torch.device("cpu")


class _TinyMixedPrecisionModel(nn.Module):
    _no_split_modules = ["Linear"]

    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.backbone(x))


def _make_fsdp1_mixed_precision_actor_cfg() -> OmegaConf:
    return OmegaConf.create(
        {
            "model": {"model_type": "openpi", "is_lora": False},
            "fsdp_config": {
                "use_orig_params": True,
                "mixed_precision": {
                    "param_dtype": "bf16",
                    "reduce_dtype": "fp32",
                    "buffer_dtype": "fp32",
                    "cast_forward_inputs": False,
                    "cast_root_forward_inputs": False,
                },
                "wrappers": {"head": {"module_names": ["head"]}},
                "mixed_precision_policies": {
                    "fp32": {
                        "param_dtype": "fp32",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                    }
                },
                "mixed_precision_rules": {"head": "fp32"},
            },
        }
    )


def _assert_synced_mixed_precision_weights(
    rollout: _TinyMixedPrecisionModel, actor: _TinyMixedPrecisionModel
) -> None:
    assert rollout.backbone.weight.dtype == torch.bfloat16
    assert rollout.head.weight.dtype == torch.float32
    torch.testing.assert_close(
        rollout.backbone.weight,
        actor.backbone.weight.to(torch.bfloat16),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(rollout.head.weight, actor.head.weight, rtol=0, atol=0)


def _single_rank_fsdp1(tmp_path, init_name: str, model: nn.Module, actor_cfg, device):
    from contextlib import contextmanager

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from rlinf.hybrid_engines.fsdp.mixed_precision import resolve_mixed_precision

    @contextmanager
    def _ctx():
        if dist.is_initialized():
            pytest.skip("Test requires its own single-rank process group")
        dist.init_process_group(
            "gloo",
            init_method=f"file://{tmp_path / init_name}",
            rank=0,
            world_size=1,
        )
        try:
            default_mp, wrap_policy = resolve_mixed_precision(model, actor_cfg)
            fsdp_actor = FSDP(
                model,
                auto_wrap_policy=wrap_policy,
                mixed_precision=default_mp,
                device_id=device,
                use_orig_params=True,
            )
            apply_buffer_dtype_compatibility(fsdp_actor)
            fsdp_actor.eval()
            yield fsdp_actor
        finally:
            dist.destroy_process_group()

    return _ctx()


def test_apply_mixed_precision_mirrors_fsdp1_named_wrappers(tmp_path):
    """Verify unsharded rollout mirroring matches real single-rank FSDP1."""
    import copy

    from torch.distributed.fsdp._common_utils import _MODULE_TO_INP_DTYPE

    from rlinf.hybrid_engines.fsdp.mixed_precision import apply_mixed_precision

    device = _test_device()

    class KwargProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 4))
            self.bias = nn.Parameter(torch.randn(4))
            self.seen = None

        def forward(self, x, *, bias_in):
            self.seen = (x.dtype, bias_in.dtype, self.weight.dtype)
            return torch.nn.functional.linear(x, self.weight, self.bias) + bias_in

    class NormLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(4))
            self.register_buffer("shift", torch.zeros(4))
            self.seen = None

        def forward(self, x):
            self.seen = (x.dtype, self.scale.dtype, self.shift.dtype)
            return x.to(self.scale.dtype) * self.scale + self.shift

    class GroupedBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(4, 4)
            self.seen = None

        def forward(self, x):
            self.seen = (x.dtype, self.inner.weight.dtype)
            return self.inner(x)

    class OuterContainer(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = nn.Linear(4, 4)
            self.seen_input = None

        def forward(self, x):
            self.seen_input = x.dtype
            return self.child(x)

    class ToyModel(nn.Module):
        _no_split_modules = ["Linear"]

        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(4, 4)
            self.bn = nn.BatchNorm1d(4)
            self.norm_like = NormLike()
            self.outer = OuterContainer()
            self.grouped = GroupedBlock()
            self.proj = KwargProj()

        def forward(self, x, extra):
            h = self.backbone(x.to(torch.bfloat16))
            h = self.bn(h)
            bn_out_dtype = h.dtype
            h = self.norm_like(h)
            h = self.outer(h.to(torch.bfloat16))
            h = self.grouped(h)
            out = self.proj(h, bias_in=extra)
            return out, bn_out_dtype

    actor_cfg = OmegaConf.create(
        {
            "model": {"model_type": "openpi", "is_lora": False},
            "fsdp_config": {
                "use_orig_params": True,
                "mixed_precision": {
                    "param_dtype": "bf16",
                    "reduce_dtype": "fp32",
                    "buffer_dtype": "bf16",
                    "cast_forward_inputs": False,
                    "cast_root_forward_inputs": False,
                },
                "wrappers": {
                    "proj": {"module_names": ["proj"]},
                    "norm_like": {"module_names": ["norm_like"]},
                    "outer": {"module_names": ["outer"]},
                    "grouped": {"module_names": ["grouped"], "wrap_mode": "subtree"},
                },
                "mixed_precision_policies": {
                    "fp32": {
                        "param_dtype": "fp32",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                    },
                    "fp32_preserve": {
                        "param_dtype": "fp32",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                        "cast_forward_inputs": False,
                    },
                },
                "mixed_precision_rules": {
                    "proj": "fp32",
                    "norm_like": "fp32_preserve",
                    "outer": "fp32",
                    "grouped": "fp32",
                },
            },
        }
    )

    torch.manual_seed(0)
    actor_base = ToyModel().to(device).eval()
    rollout = copy.deepcopy(actor_base).eval()

    before_global_bn_entries = len(_MODULE_TO_INP_DTYPE)
    apply_mixed_precision(rollout, actor_cfg)
    assert len(_MODULE_TO_INP_DTYPE) == before_global_bn_entries

    with _single_rank_fsdp1(
        tmp_path, "init", actor_base, actor_cfg, device
    ) as fsdp_actor:
        x = torch.randn(3, 4, device=device, dtype=torch.float32)
        extra = torch.randn(3, 4, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            expected_out, expected_bn_dtype = fsdp_actor(x, extra)
            actual_out, actual_bn_dtype = rollout(x, extra)

        torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
        assert actual_bn_dtype == expected_bn_dtype == torch.bfloat16
        assert rollout.bn.weight.dtype == torch.float32
        assert rollout.bn.running_mean.dtype == torch.float32
        assert rollout.backbone.weight.dtype == torch.bfloat16
        assert rollout.norm_like.seen == (torch.bfloat16, torch.float32, torch.float32)
        assert rollout.outer.seen_input == torch.bfloat16
        assert rollout.outer.child.weight.dtype == torch.bfloat16
        assert rollout.grouped.seen == (torch.float32, torch.float32)
        assert rollout.proj.seen == (torch.float32, torch.float32, torch.float32)


def test_apply_mixed_precision_callable_disabled_idempotent_and_ignored_hooks():
    import dataclasses

    from rlinf.hybrid_engines.fsdp.mixed_precision import (
        _register_ignored_class_hooks,
        apply_mixed_precision,
    )

    class PlainModel(nn.Module):
        _no_split_modules = ["Linear"]

        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)
            self.bn = nn.BatchNorm1d(4)
            self.register_buffer("buf", torch.ones(4))

        def forward(self, x):
            return self.bn(self.lin(x)) + self.buf

    plain_cfg = OmegaConf.create(
        {
            "model": {"model_type": "openpi"},
            "fsdp_config": {
                "mixed_precision": {
                    "param_dtype": "bf16",
                    "reduce_dtype": "fp32",
                    "buffer_dtype": "bf16",
                    "cast_forward_inputs": False,
                    "cast_root_forward_inputs": False,
                },
            },
        }
    )
    model_plain = PlainModel().eval()
    apply_mixed_precision(model_plain, plain_cfg)
    # Repeated calls replace prior hooks instead of accumulating duplicates.
    apply_mixed_precision(model_plain, plain_cfg)
    assert len(model_plain.bn._forward_pre_hooks) == 1
    assert len(model_plain.bn._forward_hooks) == 1
    assert model_plain.lin.weight.dtype == torch.bfloat16
    assert model_plain.buf.dtype == torch.bfloat16
    assert model_plain.bn.weight.dtype == torch.float32
    with torch.no_grad():
        out = model_plain(torch.randn(2, 4, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16

    # Minimal config omitting mixed_precision and is_lora works cleanly.
    apply_mixed_precision(
        PlainModel().eval(),
        OmegaConf.create({"model": {"model_type": "openpi"}, "fsdp_config": {}}),
    )

    disabled_cfg = OmegaConf.merge(plain_cfg, {"fsdp_config": {"disable": True}})
    model_disabled = PlainModel().eval()
    apply_mixed_precision(model_disabled, disabled_cfg)
    assert model_disabled.lin.weight.dtype == torch.bfloat16
    assert model_disabled.bn.weight.dtype == torch.bfloat16

    with pytest.raises(
        ValueError,
        match="only supports actor.fsdp_config.strategy='fsdp'",
    ):
        apply_mixed_precision(
            PlainModel(),
            OmegaConf.merge(plain_cfg, {"fsdp_config": {"strategy": "fsdp2"}}),
        )

    # Ignored-class hooks handle dataclass containers and mixed (fp32, bf16) inputs.
    @dataclasses.dataclass
    class _Pair:
        a: torch.Tensor
        b: torch.Tensor

    class _ContainerIgnored(nn.Module):
        def forward(self, pair: _Pair):
            assert pair.a.dtype == torch.float32
            assert pair.b.dtype == torch.float32
            return pair.a + pair.b

    mod = _ContainerIgnored()
    _register_ignored_class_hooks(mod)
    out_mixed = mod(
        _Pair(torch.ones(2, dtype=torch.float32), torch.ones(2, dtype=torch.bfloat16))
    )
    assert out_mixed.dtype == torch.bfloat16
    out_fp32 = mod(
        _Pair(torch.ones(2, dtype=torch.float32), torch.ones(2, dtype=torch.float32))
    )
    assert out_fp32.dtype == torch.float32


def test_apply_mixed_precision_bucket_weight_sync_roundtrip():
    import asyncio

    from rlinf.hybrid_engines.fsdp.mixed_precision import apply_mixed_precision
    from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer

    actor_cfg = _make_fsdp1_mixed_precision_actor_cfg()
    device = _test_device()

    torch.manual_seed(7)
    actor = _TinyMixedPrecisionModel().to(device)
    rollout_bucket = _TinyMixedPrecisionModel().to(device)
    apply_mixed_precision(rollout_bucket, actor_cfg)
    assert rollout_bucket.backbone.weight.dtype == torch.bfloat16
    assert rollout_bucket.head.weight.dtype == torch.float32

    param_names = [name for name, _ in actor.named_parameters()]

    async def _run_bucket_sync():
        b_queue: asyncio.Queue = asyncio.Queue()

        async def _noop_send(_data):
            return None

        bucket_syncer = BucketWeightSyncer(
            bucket_size=1024 * 1024,
            bucket_dtype=None,
            bucket_device=str(device),
            load_instant=True,
        )
        await bucket_syncer.init_sender(actor.state_dict(), param_names, _noop_send)
        await bucket_syncer.sync(
            actor.state_dict(), b_queue.put, policy_step=0, version=1
        )
        await bucket_syncer.apply(rollout_bucket, b_queue.get)

    asyncio.run(_run_bucket_sync())
    _assert_synced_mixed_precision_weights(rollout_bucket, actor)


def test_apply_mixed_precision_patch_weight_sync_roundtrip():
    import asyncio

    from rlinf.hybrid_engines.fsdp.mixed_precision import apply_mixed_precision
    from rlinf.hybrid_engines.weight_syncer.patch_syncer import PatchWeightSyncer

    if not _has_accelerator():
        pytest.skip("PatchWeightSyncer requires an accelerator device")

    actor_cfg = _make_fsdp1_mixed_precision_actor_cfg()
    accel_device = _test_device()

    torch.manual_seed(7)
    actor = _TinyMixedPrecisionModel().to(accel_device)
    rollout_patch = _TinyMixedPrecisionModel().to(accel_device)
    apply_mixed_precision(rollout_patch, actor_cfg)
    param_names = [name for name, _ in actor.named_parameters()]

    async def _run_patch_sync():
        s2r: asyncio.Queue = asyncio.Queue()
        r2s: asyncio.Queue = asyncio.Queue()
        sender_patch = PatchWeightSyncer(
            snapshot_device="cpu", delta_encoding=True, init_sync_enabled=True
        )
        receiver_patch = PatchWeightSyncer(
            snapshot_device="cpu", delta_encoding=True, init_sync_enabled=True
        )
        await asyncio.gather(
            sender_patch.init_sender(actor.state_dict(), param_names, s2r.put, r2s.get),
            receiver_patch.init_receiver(rollout_patch.state_dict(), s2r.get, r2s.put),
        )
        with torch.no_grad():
            actor.backbone.weight.add_(0.25)
            actor.head.weight.add_(-0.125)
        await asyncio.gather(
            sender_patch.sync(actor.state_dict(), s2r.put, policy_step=0, version=1),
            receiver_patch.apply(rollout_patch, s2r.get),
        )

    asyncio.run(_run_patch_sync())
    _assert_synced_mixed_precision_weights(rollout_patch, actor)


@pytest.mark.parametrize("match_actor_precision", [True, False])
def test_multi_step_rollout_worker_init_worker_match_actor_precision(
    monkeypatch, match_actor_precision
):
    import rlinf.hybrid_engines.fsdp.mixed_precision as mp_mod
    from rlinf.workers.rollout.hf import huggingface_worker as hf_mod
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    apply_calls = 0
    orig_apply_mixed_precision = mp_mod.apply_mixed_precision

    def spy_apply_mixed_precision(model, actor_cfg):
        nonlocal apply_calls
        apply_calls += 1
        return orig_apply_mixed_precision(model, actor_cfg)

    monkeypatch.setattr(mp_mod, "apply_mixed_precision", spy_apply_mixed_precision)
    monkeypatch.setattr(hf_mod, "get_model", lambda _cfg: _TinyMixedPrecisionModel())
    monkeypatch.setattr(
        hf_mod.PrefixRolloutRuntime, "build", staticmethod(lambda *a, **kw: None)
    )

    worker = object.__new__(MultiStepRolloutWorker)
    worker._rank = 0
    worker.model_cfg = OmegaConf.create({"model_type": "openpi"})
    worker.cfg = OmegaConf.create(
        {
            "rollout": {
                "match_actor_precision": match_actor_precision,
                "model": {"model_type": "openpi"},
                "enable_torch_compile": False,
            },
            "actor": _make_fsdp1_mixed_precision_actor_cfg(),
            "runner": {},
        }
    )
    for attr, val in (
        ("value_only_bootstrap", False),
        ("enable_opd", False),
        ("enable_cuda_graph", False),
        ("enable_offload", False),
        ("enable_prefix", False),
        ("prefix_runtime", None),
        ("rlt_feature_model", None),
        ("enable_rlt", False),
        ("torch_device_type", "cpu"),
        ("device", 0),
        ("expert_model", None),
        ("setup_sample_params", lambda: None),
    ):
        setattr(worker, attr, val)

    worker.init_worker()

    assert apply_calls == (1 if match_actor_precision else 0)
    expected_backbone = torch.bfloat16 if match_actor_precision else torch.float32
    assert worker.hf_model.backbone.weight.dtype == expected_backbone
    assert worker.hf_model.head.weight.dtype == torch.float32
    with torch.no_grad():
        out = worker.hf_model(torch.randn(2, 4, dtype=expected_backbone))
    assert out.dtype == torch.float32


def test_resolve_openpi_embed_dtype():
    from rlinf.models.embodiment.openpi import resolve_openpi_embed_dtype

    assert resolve_openpi_embed_dtype(None, None) == torch.bfloat16
    assert resolve_openpi_embed_dtype(None, "fp32") == torch.float32
    assert resolve_openpi_embed_dtype(None, torch.float32) == torch.float32
    assert resolve_openpi_embed_dtype("bf16", "fp32") == torch.bfloat16
    assert resolve_openpi_embed_dtype("null", "fp32") == torch.bfloat16
    assert resolve_openpi_embed_dtype(torch.float16, "fp32") == torch.float16


def test_validate_rollout_match_actor_precision_config(monkeypatch):
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    import rlinf.config as config_mod
    from rlinf.config import (
        SupportedModel,
        _validate_rollout_precision_cfg,
        validate_cfg,
        validate_embodied_cfg,
    )

    def make_cfg(**overrides):
        base = {
            "runner": {
                "task_type": "embodied",
                "only_eval": False,
                "val_check_interval": -1,
            },
            "env": {"train": {}, "eval": {}},
            "algorithm": {},
            "rollout": {
                "rollout_backend": "huggingface",
                "match_actor_precision": True,
                "model": {"precision": "fp32"},
            },
            "actor": {
                "training_backend": "fsdp",
                "model": {
                    "model_type": "openpi",
                    "precision": "fp32",
                    "openpi": {"embed_dtype": "bf16"},
                },
                "fsdp_config": {
                    "strategy": "fsdp",
                    "sharding_strategy": "full_shard",
                    "use_orig_params": True,
                    "amp_autocast": {"enabled": False},
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                        "cast_forward_inputs": False,
                        "cast_root_forward_inputs": False,
                    },
                    "wrappers": {"projections": {"module_names": ["action_*proj"]}},
                    "mixed_precision_policies": {
                        "fp32": {
                            "param_dtype": "fp32",
                            "reduce_dtype": "fp32",
                            "buffer_dtype": "fp32",
                        }
                    },
                    "mixed_precision_rules": {"projections": "fp32"},
                },
            },
            "weight_syncer": {"type": "patch"},
        }
        return OmegaConf.merge(OmegaConf.create(base), OmegaConf.create(overrides))

    valid_openpi_cfg = make_cfg()
    validate_fsdp_cfg(valid_openpi_cfg.actor)
    _validate_rollout_precision_cfg(
        valid_openpi_cfg, SupportedModel.OPENPI, only_eval=False
    )

    class _StubPlacement:
        def __init__(self, *_args, **_kwargs):
            pass

        def get_world_size(self, _role: str) -> int:
            return 1

    monkeypatch.setattr(config_mod, "Cluster", lambda *args, **kwargs: None)
    monkeypatch.setattr(config_mod, "EmbodiedComponentPlacement", _StubPlacement)
    monkeypatch.setattr(config_mod, "HybridComponentPlacement", _StubPlacement)

    config_dir = Path(__file__).resolve().parents[2] / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        embodied_cfg = compose(
            config_name="libero_spatial_ppo_openpi_quickstart",
            overrides=[
                "+hybrid_engines@actor.fsdp_config=openpi_fsdp",
                "rollout.match_actor_precision=true",
                "rollout.model.precision=fp32",
                "actor.model.precision=fp32",
                "+actor.model.openpi.embed_dtype=bf16",
                "actor.fsdp_config.use_orig_params=true",
                "actor.fsdp_config.mixed_precision.param_dtype=bf16",
                "actor.fsdp_config.mixed_precision.reduce_dtype=fp32",
                "actor.fsdp_config.mixed_precision.buffer_dtype=fp32",
            ],
        )
    validate_fsdp_cfg(embodied_cfg.actor)
    validate_embodied_cfg(embodied_cfg)

    with pytest.raises(ValueError, match="rollout.model.precision"):
        validate_embodied_cfg(
            OmegaConf.merge(embodied_cfg, {"rollout": {"model": {"precision": "bf16"}}})
        )
    full_eval_rollout_model = OmegaConf.to_container(
        embodied_cfg.actor.model, resolve=True
    )
    embodied_plain = OmegaConf.create(
        OmegaConf.to_container(embodied_cfg, resolve=True)
    )
    for task_type, fn in (
        ("embodied", validate_embodied_cfg),
        ("embodied_eval", validate_cfg),
    ):
        with pytest.raises(ValueError, match="not supported when only_eval=True"):
            fn(
                OmegaConf.merge(
                    embodied_plain,
                    {
                        "runner": {"task_type": task_type, "only_eval": True},
                        "rollout": {"model": full_eval_rollout_model},
                    },
                )
            )

    minimal_cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied", "only_eval": False},
            "rollout": {"match_actor_precision": True},
            "actor": {
                "training_backend": "fsdp",
                "model": {"model_type": "openpi", "precision": None},
                "fsdp_config": {},
            },
        }
    )
    _validate_rollout_precision_cfg(minimal_cfg, SupportedModel.OPENPI, only_eval=False)
    _validate_rollout_precision_cfg(
        OmegaConf.merge(
            minimal_cfg,
            {"rollout": {"model": {"openpi": {"embed_dtype": "bf16"}}}},
        ),
        SupportedModel.OPENPI,
        only_eval=False,
    )
    _validate_rollout_precision_cfg(
        make_cfg(rollout={"match_actor_precision": False}),
        SupportedModel.OPENVLA_OFT,
        only_eval=False,
    )
    for valid_bucket_dtype in (None, "fp32", "FP32", "float32"):
        _validate_rollout_precision_cfg(
            make_cfg(
                weight_syncer={
                    "type": "bucket",
                    "bucket": {"bucket_dtype": valid_bucket_dtype},
                }
            ),
            SupportedModel.OPENPI,
            only_eval=False,
        )

    with pytest.raises(ValueError, match="not supported when only_eval=True"):
        _validate_rollout_precision_cfg(
            make_cfg(), SupportedModel.OPENPI, only_eval=True
        )
    with pytest.raises(ValueError, match="currently only supports openpi"):
        _validate_rollout_precision_cfg(
            make_cfg(), SupportedModel.OPENVLA_OFT, only_eval=False
        )

    invalid_overrides = [
        (
            {"rollout": {"match_actor_precision": "true"}},
            "Expected a boolean for rollout.match_actor_precision",
        ),
        (
            {"rollout": {"rollout_backend": "phyai"}},
            "rollout.rollout_backend='huggingface'",
        ),
        ({"actor": {"training_backend": "megatron"}}, "actor.training_backend='fsdp'"),
        *(
            (
                {"actor": {"fsdp_config": {"strategy": bad_strategy}}},
                "currently only supports actor.fsdp_config.strategy='fsdp'",
            )
            for bad_strategy in ("unknown", "fsdp2", " fsdp ")
        ),
        (
            {"actor": {"fsdp_config": {"amp_autocast": {"enabled": True}}}},
            "amp_autocast.enabled=False",
        ),
        *(
            (
                {"actor": {"fsdp_config": {"mixed_precision": {flag_key: bad_flag}}}},
                "cast_root_forward_inputs=False and cast_forward_inputs=False",
            )
            for flag_key in ("cast_forward_inputs", "cast_root_forward_inputs")
            for bad_flag in (True, None, 0)
        ),
        *(
            (
                {
                    "weight_syncer": {
                        "type": "bucket",
                        "bucket": {"bucket_dtype": bad_dtype},
                    }
                },
                "bucket_dtype to be null or fp32",
            )
            for bad_dtype in (32, "32", "32-true", "bf16", "bfloat16")
        ),
        ({"rollout": {"model": {"precision": None}}}, "rollout.model.precision"),
        *(
            (
                {"rollout": {"model": {"openpi": {"embed_dtype": bad_embed}}}},
                "rollout.model.openpi.embed_dtype",
            )
            for bad_embed in ("fp32", None)
        ),
    ]
    for overrides, pattern in invalid_overrides:
        with pytest.raises(ValueError, match=pattern):
            _validate_rollout_precision_cfg(
                make_cfg(**overrides), SupportedModel.OPENPI, only_eval=False
            )


def test_validate_cfg_and_offline_rollout_match_actor_precision(monkeypatch):
    import rlinf.config as config_mod
    from rlinf.config import validate_cfg, validate_offline_cfg

    def make_offline_cfg(**overrides):
        base = {
            "runner": {
                "task_type": "offline",
                "only_eval": False,
                "local_update_steps": 1,
                "max_steps": 10,
                "val_check_interval": -1,
            },
            "algorithm": {"gamma": 0.99},
            "rollout": {
                "rollout_backend": "huggingface",
                "match_actor_precision": False,
                "model": {"precision": "fp32"},
            },
            "actor": {
                "training_backend": "fsdp",
                "global_batch_size": 8,
                "micro_batch_size": 4,
                "seed": 42,
                "model": {"model_type": "mlp_policy", "precision": "fp32"},
                "fsdp_config": {
                    "strategy": "fsdp",
                    "amp_autocast": {"enabled": False},
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                        "cast_forward_inputs": False,
                        "cast_root_forward_inputs": False,
                    },
                },
            },
            "weight_syncer": {"type": "patch"},
        }
        return OmegaConf.merge(OmegaConf.create(base), OmegaConf.create(overrides))

    validate_offline_cfg(make_offline_cfg())
    validate_offline_cfg(
        make_offline_cfg(actor={"model": {"model_type": "custom_offline_policy"}})
    )
    valid_openpi_offline_cfg = make_offline_cfg(
        rollout={"match_actor_precision": True},
        actor={
            "model": {"model_type": "openpi"},
            "fsdp_config": {
                "sharding_strategy": "full_shard",
                "use_orig_params": True,
                "wrappers": {"projections": {"module_names": ["action_*proj"]}},
                "mixed_precision_policies": {
                    "fp32": {
                        "param_dtype": "fp32",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                    }
                },
                "mixed_precision_rules": {"projections": "fp32"},
            },
        },
    )
    validate_offline_cfg(valid_openpi_offline_cfg)
    validate_fsdp_cfg(valid_openpi_offline_cfg.actor)

    offline_invalid_cases = [
        (
            {
                "rollout": {"match_actor_precision": True},
                "actor": {
                    "model": {"model_type": "openpi"},
                    "fsdp_config": {"strategy": "fsdp2"},
                },
            },
            "currently only supports actor.fsdp_config.strategy='fsdp'",
        ),
        (
            {"rollout": {"match_actor_precision": "false"}},
            "Expected a boolean for rollout.match_actor_precision",
        ),
        (
            {"rollout": {"match_actor_precision": True}},
            "currently only supports openpi",
        ),
        (
            {
                "rollout": {"match_actor_precision": True},
                "actor": {"model": {"model_type": "custom_offline_policy"}},
            },
            "currently only supports openpi, got model_type='custom_offline_policy'",
        ),
        (
            {
                "runner": {"only_eval": True},
                "rollout": {"match_actor_precision": True},
                "actor": {"model": {"model_type": "custom_offline_policy"}},
            },
            "not supported when only_eval=True",
        ),
        (
            {
                "runner": {"only_eval": True},
                "rollout": {"match_actor_precision": True},
                "actor": {"model": {"model_type": "openpi"}},
            },
            "not supported when only_eval=True",
        ),
        (
            {
                "rollout": {"match_actor_precision": True},
                "actor": {"model": {"model_type": "openpi"}},
                "weight_syncer": {
                    "type": "bucket",
                    "bucket": {"bucket_dtype": "bfloat16"},
                },
            },
            "bucket_dtype to be null or fp32",
        ),
    ]
    for overrides, pattern in offline_invalid_cases:
        with pytest.raises(ValueError, match=pattern):
            validate_offline_cfg(make_offline_cfg(**overrides))

    monkeypatch.setattr(config_mod, "Cluster", lambda *args, **kwargs: None)
    for task_type in ("reasoning", "reasoning_eval", "coding_online_rl", "sft"):
        for bad_val, pattern in (
            (True, f"got task_type='{task_type}'"),
            ("false", "Expected a boolean for rollout.match_actor_precision"),
        ):
            cfg = OmegaConf.create(
                {
                    "cluster": {"num_nodes": 1, "component_placement": {}},
                    "runner": {"task_type": task_type},
                    "rollout": {"match_actor_precision": bad_val},
                }
            )
            with pytest.raises(ValueError, match=pattern):
                validate_cfg(cfg)

    offline_via_validate_cfg = OmegaConf.merge(
        make_offline_cfg(rollout={"match_actor_precision": True}),
        {"cluster": {"num_nodes": 1, "component_placement": {}}},
    )
    with pytest.raises(ValueError, match="currently only supports openpi"):
        validate_cfg(offline_via_validate_cfg)


def test_apply_mixed_precision_shared_buffer_parity(tmp_path):
    """Verify shared-buffer ownership matches FSDP1 reversed pre-order."""
    import copy

    from rlinf.hybrid_engines.fsdp.mixed_precision import apply_mixed_precision

    device = _test_device()

    class UnwrappedSibling(nn.Module):
        def __init__(self, shared_buf: torch.Tensor):
            super().__init__()
            self.register_buffer("buf", shared_buf)

        def forward(self, x):
            return x + self.buf.to(x.dtype)

    class WrappedChild(nn.Module):
        def __init__(self, shared_buf: torch.Tensor):
            super().__init__()
            self.lin = nn.Linear(4, 4)
            self.register_buffer("buf", shared_buf)

        def forward(self, x):
            return self.lin(x) + self.buf.to(self.lin.weight.dtype)

    class SharedBufModel(nn.Module):
        _no_split_modules = ["Linear"]

        def __init__(self):
            super().__init__()
            unwrapped_shared = torch.full((4,), 0.25, dtype=torch.float32)
            sibling_shared_a = torch.full((4,), 0.5, dtype=torch.float32)
            sibling_shared_b = torch.full((4,), -0.25, dtype=torch.float32)
            self.earlier = UnwrappedSibling(unwrapped_shared)
            self.later = WrappedChild(unwrapped_shared)
            self.sib_bf16 = WrappedChild(sibling_shared_a)
            self.sib_fp32 = WrappedChild(sibling_shared_a)
            self.rev_fp32 = WrappedChild(sibling_shared_b)
            self.rev_bf16 = WrappedChild(sibling_shared_b)

        def forward(self, x):
            h = self.earlier(x)
            h = self.later(h)
            h = self.sib_bf16(h.to(torch.bfloat16))
            h = self.sib_fp32(h)
            h = self.rev_fp32(h)
            out = self.rev_bf16(h.to(torch.bfloat16))
            return out, (
                self.earlier.buf.dtype,
                self.later.buf.dtype,
                self.sib_bf16.buf.dtype,
                self.sib_fp32.buf.dtype,
                self.rev_fp32.buf.dtype,
                self.rev_bf16.buf.dtype,
            )

    actor_cfg = OmegaConf.create(
        {
            "model": {"model_type": "openpi", "is_lora": False},
            "fsdp_config": {
                "use_orig_params": True,
                "mixed_precision": {
                    "param_dtype": "bf16",
                    "reduce_dtype": "fp32",
                    "buffer_dtype": "bf16",
                    "cast_forward_inputs": False,
                    "cast_root_forward_inputs": False,
                },
                "wrappers": {
                    name: {"module_names": [name], "wrap_mode": "subtree"}
                    for name in (
                        "later",
                        "sib_bf16",
                        "sib_fp32",
                        "rev_fp32",
                        "rev_bf16",
                    )
                },
                "mixed_precision_policies": {
                    "fp32": {
                        "param_dtype": "fp32",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                    },
                    "bf16": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "bf16",
                    },
                },
                "mixed_precision_rules": {
                    "later": "fp32",
                    "sib_bf16": "bf16",
                    "sib_fp32": "fp32",
                    "rev_fp32": "fp32",
                    "rev_bf16": "bf16",
                },
            },
        }
    )

    torch.manual_seed(17)
    actor_base = SharedBufModel().to(device).eval()
    actor_base.later.register_buffer("buf", actor_base.earlier.buf)
    actor_base.sib_fp32.register_buffer("buf", actor_base.sib_bf16.buf)
    actor_base.rev_bf16.register_buffer("buf", actor_base.rev_fp32.buf)
    rollout = copy.deepcopy(actor_base).eval()
    apply_mixed_precision(rollout, actor_cfg)
    expected_buffer_dtypes = (
        torch.float32,
        torch.float32,
        torch.float32,
        torch.float32,
        torch.bfloat16,
        torch.bfloat16,
    )
    assert (
        rollout.earlier.buf.dtype,
        rollout.later.buf.dtype,
        rollout.sib_bf16.buf.dtype,
        rollout.sib_fp32.buf.dtype,
        rollout.rev_fp32.buf.dtype,
        rollout.rev_bf16.buf.dtype,
    ) == expected_buffer_dtypes

    with _single_rank_fsdp1(
        tmp_path, "init_shared_buf", actor_base, actor_cfg, device
    ) as fsdp_actor:
        x = torch.randn(2, 4, device=device, dtype=torch.float32)
        with torch.no_grad():
            expected_out, expected_dtypes = fsdp_actor(x)
            actual_out, actual_dtypes = rollout(x)

        assert expected_dtypes == expected_buffer_dtypes
        assert actual_dtypes == expected_buffer_dtypes
        torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)


def test_fsdp_actors_forward_algorithm_cfg_and_seq_mean_token_sum_norm(monkeypatch):
    from rlinf.algorithms.registry import (
        LOSS_REGISTRY,
        get_loss_agg_func,
        register_policy_loss,
    )
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
    from rlinf.scheduler import Worker
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)

    captured: list[float] = []

    @register_policy_loss("test_fsdp_custom_cfg_loss")
    def _custom_loss(
        logprobs,
        advantages,
        loss_mask,
        loss_agg_func,
        algorithm_cfg,
        **kwargs,
    ):
        weight = float(algorithm_cfg["custom_weight"])
        captured.append(weight)
        loss = loss_agg_func(-logprobs * advantages * weight, loss_mask)
        return loss, {"actor/policy_loss": loss.detach()}

    try:
        # 1. Multi-turn MAFSDPActor
        ma_actor = _multi_turn_actor(dynamic=False)
        ma_actor.task_type = "reasoning"
        ma_actor.gradient_accumulation = 1
        ma_actor.calculate_entropy = ma_actor.calculate_entropy_loss = False
        ma_actor.kl_beta = 0.0
        ma_actor.kl_penalty_type = "low_var_kl"
        ma_actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
        ma_actor._strategy = FSDPStrategy(
            OmegaConf.create({"fsdp_config": {"enable_gradient_accumulation": False}}),
            1,
        )
        ma_actor.cfg.algorithm.update(
            {
                "loss_type": "test_fsdp_custom_cfg_loss",
                "loss_agg_func": "seq-mean-token-sum-norm",
                "loss_agg_norm_constant": 16.0,
                "ratio_clip_eps": 0.2,
                "custom_weight": 1.75,
            }
        )
        ma_actor.loss_agg_func = get_loss_agg_func(
            ma_actor.cfg.algorithm.loss_agg_func,
            algorithm_cfg=ma_actor.cfg.algorithm,
            default_norm_constant=32,
        )
        ma_batch = _multi_turn_batch()
        with torch.no_grad():
            old = ma_actor.forward_batch(ma_batch)
        ma_batch["recomputed_logprobs"] = old
        ma_batch["advantages"] = [mask.float() for mask in ma_batch["response_mask"]]
        ma_batch["loss_scales"] = [mask.float() for mask in ma_batch["response_mask"]]
        ma_metrics = ma_actor.forward_backward_batch(0, ma_batch, 1)
        assert captured[-1] == 1.75
        assert "actor/policy_loss" in ma_metrics
        assert any(
            p.grad is not None and p.grad.count_nonzero()
            for p in ma_actor.model.parameters()
        )

        # 2. Single-turn FSDPActor
        from contextlib import nullcontext

        st_actor = object.__new__(FSDPActor)
        st_actor.torch_platform = torch.cpu
        st_actor.amp_context = nullcontext()
        st_actor.entropy_op_type = "torch"
        st_actor.cfg = OmegaConf.create(
            {
                "algorithm": {
                    "loss_type": "test_fsdp_custom_cfg_loss",
                    "loss_agg_func": "seq-mean-token-sum-norm",
                    "loss_agg_norm_constant": 8.0,
                    "ratio_clip_eps": 0.2,
                    "custom_weight": 0.5,
                    "sampling_params": {"temperature": 1.0},
                },
                "runner": {"seq_length": 12},
            }
        )
        st_actor.task_type = "reasoning"
        st_actor.response_len = 6
        st_actor.gradient_accumulation = 1
        st_actor.calculate_entropy = st_actor.calculate_entropy_loss = False
        st_actor.kl_beta = 0.0
        st_actor.kl_penalty_type = "low_var_kl"
        st_actor.max_tokens_per_mbs = 64
        st_actor.enable_dynamic_batch_size = False
        st_actor.variable_seq_lengths = False
        st_actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
        st_actor._strategy = FSDPStrategy(
            OmegaConf.create({"fsdp_config": {"enable_gradient_accumulation": False}}),
            1,
        )
        st_actor.loss_agg_func = get_loss_agg_func(
            st_actor.cfg.algorithm.loss_agg_func,
            algorithm_cfg=st_actor.cfg.algorithm,
            default_norm_constant=st_actor.response_len,
        )
        torch.manual_seed(42)
        st_actor.model = _CausalLanguageModel()
        st_actor.model.train()
        st_batch = {
            "input_ids": torch.tensor(
                [[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]]
            ),
            "attention_mask": torch.ones((2, 8), dtype=torch.bool),
            "position_ids": torch.arange(8).unsqueeze(0).expand(2, 8).clone(),
            "response_mask": torch.tensor(
                [
                    [False, False, True, True, True, False, False, False],
                    [False, False, True, True, False, False, False, False],
                ]
            ),
            "advantages": torch.full((2, 6), 1.0),
            "recomputed_logprobs": torch.zeros((2, 6)),
        }
        st_metrics = st_actor.forward_backward_batch(0, st_batch, 1)
        assert captured[-1] == 0.5
        assert "actor/policy_loss" in st_metrics
        assert any(
            p.grad is not None and p.grad.count_nonzero()
            for p in st_actor.model.parameters()
        )
    finally:
        LOSS_REGISTRY.pop("test_fsdp_custom_cfg_loss", None)


def test_embodied_fsdp_actor_forwards_algorithm_cfg_to_policy_loss(monkeypatch):
    from contextlib import nullcontext

    from rlinf.algorithms.registry import LOSS_REGISTRY, register_policy_loss
    from rlinf.scheduler import Worker
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)

    captured: list[dict] = []

    @register_policy_loss("test_embodied_custom_cfg_loss")
    def _embodied_loss(
        logprobs,
        advantages,
        loss_mask,
        algorithm_cfg,
        importance_sampling_fix=None,
        importance_sampling_clip=None,
        **kwargs,
    ):
        weight = float(algorithm_cfg["custom_embodied_weight"])
        captured.append(
            {
                "weight": weight,
                "importance_sampling_fix": importance_sampling_fix,
                "importance_sampling_clip": importance_sampling_clip,
            }
        )
        loss = (-logprobs * advantages * weight).mean()
        return loss, {"actor/policy_loss": loss.detach()}

    class _TinyEmbodiedPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((2, 1, 2)))

        def forward(self, **kwargs):
            return {"logprobs": self.w}

    actor = object.__new__(EmbodiedFSDPActor)
    actor.device = torch.device("cpu")
    actor.amp_context = nullcontext()
    actor.before_micro_batch = lambda *_args, **_kwargs: nullcontext()
    actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
    actor.gradient_accumulation = 1
    actor.optimizer_steps = 0
    actor.critic_warmup_steps = 0
    actor.enable_sft_co_train = False
    actor.model = _TinyEmbodiedPolicy()
    actor.cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied"},
            "actor": {"model": {"model_type": "mlp_policy", "action_dim": 2}},
            "algorithm": {
                "adv_type": "grpo",
                "loss_type": "test_embodied_custom_cfg_loss",
                "logprob_type": "chunk_level",
                "reward_type": "chunk_level",
                "clip_ratio_high": 0.2,
                "clip_ratio_low": 0.2,
                "entropy_bonus": 0.0,
                "custom_embodied_weight": 3.5,
            },
        }
    )
    micro_batch = {
        "prev_logprobs": torch.zeros((2, 1, 2)),
        "advantages": torch.ones((2,)),
        "loss_mask": torch.ones((2,), dtype=torch.bool),
        "loss_mask_ratio": torch.ones((2,)),
        "forward_inputs": {},
    }
    try:
        metrics: dict[str, list[float]] = {}
        actor.train_micro_batch(micro_batch, metrics, is_last=True, global_batch_rows=2)
        assert captured == [
            {
                "weight": 3.5,
                "importance_sampling_fix": False,
                "importance_sampling_clip": None,
            }
        ]
        assert "actor/policy_loss" in metrics
        assert actor.model.w.grad is not None and actor.model.w.grad.abs().sum() > 0
    finally:
        LOSS_REGISTRY.pop("test_embodied_custom_cfg_loss", None)


def test_fsdp_actors_forward_ref_rollout_logprobs_and_handle_is_fix(monkeypatch):
    from contextlib import nullcontext

    from rlinf.algorithms.registry import (
        LOSS_REGISTRY,
        get_loss_agg_func,
        register_policy_loss,
    )
    from rlinf.algorithms.utils import apply_importance_sampling_correction
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
    from rlinf.scheduler import Worker
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)

    seen: list[dict] = []

    @register_policy_loss("test_fsdp_stage2_capture")
    def _capture_loss(
        logprobs,
        old_logprobs,
        advantages,
        loss_mask,
        loss_agg_func,
        ref_logprobs=None,
        rollout_logprobs=None,
        importance_sampling_fix=False,
        **kwargs,
    ):
        seen.append(
            {
                "ref_logprobs": ref_logprobs,
                "rollout_logprobs": rollout_logprobs,
                "importance_sampling_fix": importance_sampling_fix,
            }
        )
        loss = loss_agg_func(-logprobs * advantages, loss_mask)
        return loss, {"actor/policy_loss": loss.detach()}

    try:
        # 1. Single-turn FSDPActor
        st_actor = object.__new__(FSDPActor)
        st_actor.torch_platform = torch.cpu
        st_actor.amp_context = nullcontext()
        st_actor.entropy_op_type = "torch"
        st_actor.cfg = OmegaConf.create(
            {
                "algorithm": {
                    "loss_type": "test_fsdp_stage2_capture",
                    "loss_agg_func": "token-mean",
                    "clip_ratio_low": 0.2,
                    "clip_ratio_high": 0.2,
                    "clip_ratio_c": None,
                    "entropy_bonus": 0.0,
                    "importance_sampling_fix": False,
                    "importance_sampling_clip": 2.0,
                    "sampling_params": {"temperature": 1.0},
                },
                "runner": {"seq_length": 12},
            }
        )
        st_actor.task_type = "reasoning"
        st_actor.response_len = 6
        st_actor.gradient_accumulation = 1
        st_actor.calculate_entropy = st_actor.calculate_entropy_loss = False
        st_actor.kl_beta = 0.0
        st_actor.kl_penalty_type = "low_var_kl"
        st_actor.max_tokens_per_mbs = 64
        st_actor.enable_dynamic_batch_size = False
        st_actor.variable_seq_lengths = False
        st_actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
        st_actor._strategy = FSDPStrategy(
            OmegaConf.create({"fsdp_config": {"enable_gradient_accumulation": False}}),
            1,
        )
        st_actor.loss_agg_func = get_loss_agg_func("token-mean")
        torch.manual_seed(42)
        st_actor.model = _CausalLanguageModel()
        st_actor.model.train()
        base_state = {k: v.clone() for k, v in st_actor.model.state_dict().items()}

        st_batch = {
            "input_ids": torch.tensor(
                [[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]]
            ),
            "attention_mask": torch.ones((2, 8), dtype=torch.bool),
            "position_ids": torch.arange(8).unsqueeze(0).expand(2, 8).clone(),
            "response_mask": torch.tensor(
                [
                    [False, False, True, True, True, False, False, False],
                    [False, False, True, True, False, False, False, False],
                ]
            ),
            "advantages": torch.full((2, 6), 1.0),
            "recomputed_logprobs": torch.full((2, 6), -0.4),
            "rollout_logprobs": torch.full((2, 6), -1.0),
            "ref_logprobs": torch.full((2, 6), -0.7),
        }
        st_actor.forward_backward_batch(0, dict(st_batch), 1)
        assert torch.equal(seen[-1]["ref_logprobs"], st_batch["ref_logprobs"])
        assert torch.equal(seen[-1]["rollout_logprobs"], st_batch["rollout_logprobs"])
        assert seen[-1]["importance_sampling_fix"] is False

        # Built-in actor loss: importance_sampling_fix=False skips IS even with rollout_logprobs.
        st_actor.cfg.algorithm.loss_type = "actor"
        st_actor.model.load_state_dict(base_state)
        st_actor.model.zero_grad()
        metrics_off = st_actor.forward_backward_batch(0, dict(st_batch), 1)
        assert "actor/importance_sampling_weight" not in metrics_off

        # Built-in actor loss: importance_sampling_fix=True applies IS inside policy_loss
        # and matches explicit apply_importance_sampling_correction.
        st_actor.cfg.algorithm.importance_sampling_fix = True
        st_actor.model.load_state_dict(base_state)
        st_actor.model.zero_grad()
        metrics_on = st_actor.forward_backward_batch(0, dict(st_batch), 1)
        assert "actor/importance_sampling_weight" in metrics_on
        assert "actor/behav_approx_kl" in metrics_on

        corrected_adv, _, _ = apply_importance_sampling_correction(
            st_batch["advantages"],
            st_batch["recomputed_logprobs"],
            st_batch["rollout_logprobs"],
            2.0,
        )
        st_actor.cfg.algorithm.importance_sampling_fix = False
        st_actor.model.load_state_dict(base_state)
        st_actor.model.zero_grad()
        manual_batch = dict(st_batch)
        manual_batch["advantages"] = corrected_adv
        metrics_manual = st_actor.forward_backward_batch(0, manual_batch, 1)
        torch.testing.assert_close(
            metrics_on["actor/policy_loss"], metrics_manual["actor/policy_loss"]
        )

        # Missing rollout_logprobs fails clearly when importance_sampling_fix=True.
        st_actor.cfg.algorithm.importance_sampling_fix = True
        missing_batch = dict(st_batch)
        del missing_batch["rollout_logprobs"]
        with pytest.raises(
            ValueError, match="requires both rollout_logprobs and recomputed_logprobs"
        ):
            st_actor.forward_backward_batch(0, missing_batch, 1)

        # Positional-only custom loss_agg_func works with calculate_entropy=True.
        st_actor.cfg.algorithm.loss_type = "test_fsdp_stage2_capture"
        st_actor.cfg.algorithm.importance_sampling_fix = False
        st_actor.calculate_entropy = True
        st_actor.calculate_entropy_loss = True
        st_actor.cfg.algorithm.entropy_bonus = 0.01
        st_actor.loss_agg_func = lambda vals, m: (vals * m).sum() / m.sum().clamp_min(1)
        st_actor.model.load_state_dict(base_state)
        st_actor.model.zero_grad()
        entropy_metrics = st_actor.forward_backward_batch(0, dict(st_batch), 1)
        assert "actor/entropy_loss" in entropy_metrics

        # 2. Multi-turn MAFSDPActor forwards ref_logprobs and rollout_logprobs.
        ma_actor = _multi_turn_actor(dynamic=False)
        ma_actor.task_type = "reasoning"
        ma_actor.gradient_accumulation = 1
        ma_actor.calculate_entropy = ma_actor.calculate_entropy_loss = False
        ma_actor.kl_beta = 0.0
        ma_actor.kl_penalty_type = "low_var_kl"
        ma_actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
        ma_actor._strategy = FSDPStrategy(
            OmegaConf.create({"fsdp_config": {"enable_gradient_accumulation": False}}),
            1,
        )
        ma_actor.cfg.algorithm.update(
            {
                "loss_type": "test_fsdp_stage2_capture",
                "loss_agg_func": "token-mean",
                "importance_sampling_fix": False,
            }
        )
        ma_actor.loss_agg_func = get_loss_agg_func("token-mean")
        ma_batch = _multi_turn_batch()
        with torch.no_grad():
            old = ma_actor.forward_batch(ma_batch)
        ma_batch["recomputed_logprobs"] = old
        ma_batch["rollout_logprobs"] = [torch.full_like(t, -0.9) for t in old]
        ma_batch["ref_logprobs"] = [torch.full_like(t, -0.5) for t in old]
        ma_batch["advantages"] = [mask.float() for mask in ma_batch["response_mask"]]
        ma_batch["loss_scales"] = [mask.float() for mask in ma_batch["response_mask"]]
        ma_actor.forward_backward_batch(0, ma_batch, 1)
        assert seen[-1]["ref_logprobs"] is not None
        assert seen[-1]["rollout_logprobs"] is not None
        assert seen[-1]["importance_sampling_fix"] is False
    finally:
        LOSS_REGISTRY.pop("test_fsdp_stage2_capture", None)


def test_embodied_and_fsdp_actors_unify_clip_ratio_c_without_model_allowlist(
    monkeypatch,
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import rlinf.workers.actor.async_ppo_fsdp_worker as async_ppo_mod
    from rlinf.algorithms.registry import (
        LOSS_REGISTRY,
        get_loss_agg_func,
        register_policy_loss,
    )
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
    from rlinf.scheduler import Worker
    from rlinf.workers.actor.async_ppo_fsdp_worker import AsyncPPOEmbodiedFSDPActor
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)

    seen: list[dict] = []

    @register_policy_loss("test_unified_clip_ratio_c_capture")
    def _capture_loss(
        logprobs,
        advantages,
        loss_mask,
        clip_ratio_low=None,
        clip_ratio_high=None,
        clip_ratio_c=None,
        clip_log_ratio_min=None,
        clip_log_ratio_max=None,
        **kwargs,
    ):
        seen.append(
            {
                "clip_ratio_low": clip_ratio_low,
                "clip_ratio_high": clip_ratio_high,
                "clip_ratio_c": clip_ratio_c,
                "clip_log_ratio_min": clip_log_ratio_min,
                "clip_log_ratio_max": clip_log_ratio_max,
            }
        )
        loss = (-logprobs * advantages).mean()
        return loss, {"actor/policy_loss": loss.detach()}

    class _TinyEmbodiedPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((2, 1, 2)))

        def forward(self, **kwargs):
            return {"logprobs": self.w, "prev_logprobs": torch.zeros((2, 1, 2))}

    try:
        # 1. EmbodiedFSDPActor honors clip_ratio_c, log-ratio clip, and
        # ratio_clip_eps fallback uniformly across all model types.
        for model_type, alg_overrides, expected in (
            (
                "mlp_policy",
                {"clip_ratio_low": 0.2, "clip_ratio_high": 0.2},
                (0.2, 0.2, None, None, None),
            ),
            (
                "mlp_policy",
                {"ratio_clip_eps": 0.15},
                (0.15, 0.15, None, None, None),
            ),
            (
                "openpi",
                {
                    "clip_ratio_low": 0.2,
                    "clip_ratio_high": 0.2,
                    "clip_ratio_c": 3.0,
                    "clip_log_ratio_min": -20.0,
                    "clip_log_ratio_max": 20.0,
                },
                (0.2, 0.2, 3.0, -20.0, 20.0),
            ),
            (
                "gr00t_n1d6",
                {
                    "clip_ratio_low": 0.2,
                    "clip_ratio_high": 0.2,
                    "clip_ratio_c": None,
                },
                (0.2, 0.2, None, None, None),
            ),
            (
                "gr00t_n1d6",
                {
                    "clip_ratio_low": 0.2,
                    "clip_ratio_high": 0.2,
                    "clip_ratio_c": 2.5,
                },
                (0.2, 0.2, 2.5, None, None),
            ),
        ):
            actor = object.__new__(EmbodiedFSDPActor)
            actor.device = torch.device("cpu")
            actor.amp_context = nullcontext()
            actor.before_micro_batch = lambda *_args, **_kwargs: nullcontext()
            actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
            actor.gradient_accumulation = 1
            actor.optimizer_steps = 0
            actor.critic_warmup_steps = 0
            actor.enable_sft_co_train = False
            actor.model = _TinyEmbodiedPolicy()
            actor.cfg = OmegaConf.create(
                {
                    "runner": {"task_type": "embodied"},
                    "actor": {"model": {"model_type": model_type, "action_dim": 2}},
                    "algorithm": {
                        "adv_type": "grpo",
                        "loss_type": "test_unified_clip_ratio_c_capture",
                        "logprob_type": "chunk_level",
                        "reward_type": "chunk_level",
                        "entropy_bonus": 0.0,
                        **alg_overrides,
                    },
                }
            )
            micro_batch = {
                "prev_logprobs": torch.zeros((2, 1, 2)),
                "advantages": torch.ones((2,)),
                "loss_mask": torch.ones((2,), dtype=torch.bool),
                "loss_mask_ratio": torch.ones((2,)),
                "forward_inputs": {},
            }
            actor.train_micro_batch(micro_batch, {}, is_last=True, global_batch_rows=2)
            assert seen[-1] == {
                "clip_ratio_low": expected[0],
                "clip_ratio_high": expected[1],
                "clip_ratio_c": expected[2],
                "clip_log_ratio_min": expected[3],
                "clip_log_ratio_max": expected[4],
            }

        # 2. FSDPActor and MAFSDPActor default omitted clip_ratio_c to None
        # instead of silently defaulting to 3.0.
        st_actor = object.__new__(FSDPActor)
        st_actor.torch_platform = torch.cpu
        st_actor.amp_context = nullcontext()
        st_actor.entropy_op_type = "torch"
        st_actor.cfg = OmegaConf.create(
            {
                "algorithm": {
                    "loss_type": "test_unified_clip_ratio_c_capture",
                    "loss_agg_func": "token-mean",
                    "clip_ratio_low": 0.2,
                    "clip_ratio_high": 0.2,
                    "sampling_params": {"temperature": 1.0},
                },
                "runner": {"seq_length": 12},
            }
        )
        st_actor.task_type = "reasoning"
        st_actor.response_len = 6
        st_actor.gradient_accumulation = 1
        st_actor.calculate_entropy = st_actor.calculate_entropy_loss = False
        st_actor.kl_beta = 0.0
        st_actor.kl_penalty_type = "low_var_kl"
        st_actor.max_tokens_per_mbs = 64
        st_actor.enable_dynamic_batch_size = False
        st_actor.variable_seq_lengths = False
        st_actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
        st_actor._strategy = FSDPStrategy(
            OmegaConf.create({"fsdp_config": {"enable_gradient_accumulation": False}}),
            1,
        )
        st_actor.loss_agg_func = get_loss_agg_func("token-mean")
        st_actor.model = _CausalLanguageModel()
        st_actor.model.train()
        st_batch = {
            "input_ids": torch.tensor(
                [[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]]
            ),
            "attention_mask": torch.ones((2, 8), dtype=torch.bool),
            "position_ids": torch.arange(8).unsqueeze(0).expand(2, 8).clone(),
            "response_mask": torch.tensor(
                [
                    [False, False, True, True, True, False, False, False],
                    [False, False, True, True, False, False, False, False],
                ]
            ),
            "advantages": torch.ones((2, 6)),
            "recomputed_logprobs": torch.zeros((2, 6)),
        }
        st_actor.forward_backward_batch(0, dict(st_batch), 1)
        assert seen[-1]["clip_ratio_c"] is None

        st_actor.cfg.algorithm.clip_ratio_c = 3.0
        st_actor.forward_backward_batch(0, dict(st_batch), 1)
        assert seen[-1]["clip_ratio_c"] == 3.0

        ma_actor = _multi_turn_actor(dynamic=False)
        ma_actor.task_type = "reasoning"
        ma_actor.gradient_accumulation = 1
        ma_actor.calculate_entropy = ma_actor.calculate_entropy_loss = False
        ma_actor.kl_beta = 0.0
        ma_actor.kl_penalty_type = "low_var_kl"
        ma_actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
        ma_actor._strategy = FSDPStrategy(
            OmegaConf.create({"fsdp_config": {"enable_gradient_accumulation": False}}),
            1,
        )
        ma_actor.cfg.algorithm.update(
            {
                "loss_type": "test_unified_clip_ratio_c_capture",
                "loss_agg_func": "token-mean",
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.2,
            }
        )
        ma_actor.loss_agg_func = get_loss_agg_func("token-mean")
        ma_batch = _multi_turn_batch()
        with torch.no_grad():
            old = ma_actor.forward_batch(ma_batch)
        ma_batch["recomputed_logprobs"] = old
        ma_batch["advantages"] = [mask.float() for mask in ma_batch["response_mask"]]
        ma_batch["loss_scales"] = [mask.float() for mask in ma_batch["response_mask"]]
        ma_actor.forward_backward_batch(0, ma_batch, 1)
        assert seen[-1]["clip_ratio_c"] is None

        # 3. AsyncPPOEmbodiedFSDPActor delegates PPO clipping kwargs through
        # build_policy_loss_kwargs (including ratio_clip_eps fallback).
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setattr(async_ppo_mod, "put_tensor_device", lambda data, _dev: data)
        monkeypatch.setattr(async_ppo_mod, "clear_memory", lambda: None)
        monkeypatch.setattr(async_ppo_mod, "all_reduce_dict", lambda d, **_kwargs: d)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

        async_micro_batch = {
            "prev_logprobs": torch.zeros((2, 1, 2)),
            "advantages": torch.ones((2,)),
            "loss_mask": torch.ones((2,), dtype=torch.bool),
            "loss_mask_ratio": torch.ones((2,)),
            "forward_inputs": {},
        }
        for model_type, alg_overrides, expected in (
            (
                "mlp_policy",
                {"ratio_clip_eps": 0.15},
                (0.15, 0.15, None, None, None),
            ),
            (
                "openpi",
                {
                    "clip_ratio_low": 0.1,
                    "clip_ratio_high": 0.2,
                    "clip_ratio_c": 3.0,
                    "clip_log_ratio_min": -20.0,
                    "clip_log_ratio_max": 20.0,
                },
                (0.1, 0.2, 3.0, -20.0, 20.0),
            ),
        ):
            async_actor = object.__new__(AsyncPPOEmbodiedFSDPActor)
            async_actor.is_weight_offloaded = False
            async_actor.is_optimizer_offloaded = False
            async_actor.amp_context = nullcontext()
            async_actor.before_micro_batch = lambda *_args, **_kwargs: nullcontext()
            async_actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
            async_actor.optimizer = SimpleNamespace(zero_grad=lambda: None)
            async_actor.lr_scheduler = SimpleNamespace(step=lambda: None)
            async_actor.optimizer_step = lambda: (0.0, [1e-4])
            async_actor._order_training_batch = lambda: None
            async_actor._global_batch_entries = lambda: [
                [(None, dict(async_micro_batch))]
            ]
            async_actor.optimizer_steps = 0
            async_actor.critic_warmup_steps = 0
            async_actor.version = 0
            async_actor.model = _TinyEmbodiedPolicy()
            async_actor.cfg = OmegaConf.create(
                {
                    "runner": {"task_type": "embodied"},
                    "actor": {"model": {"model_type": model_type, "action_dim": 2}},
                    "algorithm": {
                        "adv_type": "grpo",
                        "loss_type": "test_unified_clip_ratio_c_capture",
                        "logprob_type": "chunk_level",
                        "reward_type": "chunk_level",
                        "normalize_advantages": False,
                        "entropy_bonus": 0.0,
                        **alg_overrides,
                    },
                }
            )
            async_actor.run_training()
            assert seen[-1] == {
                "clip_ratio_low": expected[0],
                "clip_ratio_high": expected[1],
                "clip_ratio_c": expected[2],
                "clip_log_ratio_min": expected[3],
                "clip_log_ratio_max": expected[4],
            }
    finally:
        LOSS_REGISTRY.pop("test_unified_clip_ratio_c_capture", None)


def test_composite_optimizer_shares_param_groups_and_checkpoint_roundtrip(monkeypatch):
    from types import SimpleNamespace

    from torch.distributed.checkpoint.state_dict import StateDictOptions

    from rlinf.hybrid_engines.fsdp.muon import Muon
    from rlinf.hybrid_engines.fsdp.optim import (
        CompositeOptimizer,
        unwrap_optimizers,
        warmup_optimizer_state,
    )
    from rlinf.hybrid_engines.fsdp.strategy.checkpoint import Checkpoint
    from rlinf.hybrid_engines.fsdp.utils import FSDPVersion, get_lr_scheduler

    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(
            is_available=lambda: False,
            synchronize=lambda: None,
            ipc_collect=lambda: None,
            empty_cache=lambda: None,
        ),
    )

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=True),
        torch.nn.LayerNorm(4),
    )
    muon_opt = Muon([model[0].weight], lr=1e-2, weight_decay=0.01)
    adam_opt = torch.optim.AdamW(
        [model[0].bias, model[1].weight, model[1].bias], lr=1e-2
    )
    composite = CompositeOptimizer([muon_opt, adam_opt])

    assert unwrap_optimizers(composite) == [muon_opt, adam_opt]
    assert unwrap_optimizers(adam_opt) == [adam_opt]
    with pytest.raises(NotImplementedError, match="add_param_group"):
        composite.add_param_group({"params": [torch.nn.Parameter(torch.zeros(2))]})

    hook_calls: list[int] = []
    composite.register_step_pre_hook(lambda opt, args, kwargs: hook_calls.append(1))

    # Warmup unwraps sub-optimizers so AdamW step counters reset to 0 and outer
    # step_pre_hooks do not fire before real training steps.
    warmup_optimizer_state(composite)
    assert hook_calls == []
    assert "momentum_buffer" in muon_opt.state[model[0].weight]
    assert adam_opt.state[model[0].bias]["step"].item() == 0

    # Verify HF cosine scheduler reading optimizer.defaults["lr"] works.
    cosine_sched = get_lr_scheduler(
        "cosine", composite, num_warmup_steps=1, num_training_steps=4, min_lr=1e-3
    )
    assert cosine_sched is not None
    # Reset group LRs after probing cosine_sched creation (which sets step 0 LR).
    for group in composite.param_groups:
        group["lr"] = 1e-2
    scheduler = torch.optim.lr_scheduler.LambdaLR(composite, lambda step: 0.5**step)
    loss = model(torch.ones(2, 4)).sum()
    loss.backward()
    composite.step()
    assert hook_calls == [1]
    assert adam_opt.state[model[0].bias]["step"].item() == 1

    scheduler.step()
    assert muon_opt.param_groups[0]["lr"] == pytest.approx(5e-3)
    assert adam_opt.param_groups[0]["lr"] == pytest.approx(5e-3)

    opts = StateDictOptions(full_state_dict=False, cpu_offload=True)
    # Verify Checkpoint also materializes generator iterables without exhausting them.
    gen_ckpt = Checkpoint(
        model=model,
        optimizers=(opt for opt in (muon_opt, adam_opt)),
        lr_schedulers=scheduler,
        opts=opts,
        fsdp_version=FSDPVersion.FSDP2,
        checkpoint_format="local_shard",
    )
    assert gen_ckpt.optimizers == [muon_opt, adam_opt]

    ckpt = Checkpoint(
        model=model,
        optimizers=composite,
        lr_schedulers=scheduler,
        opts=opts,
        fsdp_version=FSDPVersion.FSDP2,
        checkpoint_format="local_shard",
    )
    saved = ckpt.state_dict()
    assert isinstance(saved["optimizers"], list) and len(saved["optimizers"]) == 2

    ckpt.load_state_dict(saved)
    scheduler.step()
    assert muon_opt.param_groups[0]["lr"] == pytest.approx(2.5e-3)
    assert adam_opt.param_groups[0]["lr"] == pytest.approx(2.5e-3)

    bad_saved = dict(saved)
    bad_saved["optimizers"] = saved["optimizers"][:1]
    with pytest.raises(ValueError, match="Expected 2 optimizer state_dicts"):
        ckpt.load_state_dict(bad_saved)

    # A single-optimizer state_dict is a dict of length 2 ("state", "param_groups");
    # loading it into a 2-optimizer composite must raise ValueError instead of
    # iterating dict keys.
    single_dict_saved = dict(saved)
    single_dict_saved["optimizers"] = adam_opt.state_dict()
    with pytest.raises(ValueError, match="Expected a sequence of 2 optimizer"):
        ckpt.load_state_dict(single_dict_saved)

    from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy

    strategy = FSDP2Strategy(
        cfg=OmegaConf.create({"fsdp_config": {"strategy": "fsdp2"}}), world_size=1
    )
    strategy.onload_optimizer(composite, torch.device("meta"))
    assert muon_opt.state[model[0].weight]["momentum_buffer"].device.type == "meta"
    assert adam_opt.state[model[0].bias]["exp_avg"].device.type == "meta"


def test_muon_optimizer_orthogonalizes_2d_and_3d_and_partitions_parameters():
    from rlinf.hybrid_engines.fsdp.muon import (
        Muon,
        build_muon,
        zeropower_via_newtonschulz5,
    )
    from rlinf.hybrid_engines.fsdp.optim import CompositeOptimizer

    torch.manual_seed(0)
    tall = torch.randn(8, 4)
    ortho_tall = zeropower_via_newtonschulz5(tall, steps=5).float()
    assert ortho_tall.shape == (8, 4)
    tall_sv = torch.linalg.svdvals(ortho_tall)
    assert tall_sv.min() > 0.5 and tall_sv.max() < 1.3
    assert (ortho_tall * tall).sum() > 0

    batched = torch.randn(3, 4, 8)
    ortho_batched = zeropower_via_newtonschulz5(batched, steps=5)
    assert ortho_batched.shape == (3, 4, 8)
    ref_batched = torch.stack(
        [zeropower_via_newtonschulz5(batched[i], steps=5) for i in range(3)]
    )
    torch.testing.assert_close(ortho_batched, ref_batched, rtol=0.0, atol=0.0)
    batched_sv = torch.linalg.svdvals(ortho_batched.float())
    assert batched_sv.min() > 0.5 and batched_sv.max() < 1.3

    # Match PyTorch native Muon on 2D weights when available.
    if hasattr(torch.optim, "Muon"):
        w_rlinf = torch.nn.Parameter(torch.randn(8, 16))
        w_torch = torch.nn.Parameter(w_rlinf.detach().clone())
        opt_rlinf = Muon(
            [w_rlinf],
            lr=1e-2,
            weight_decay=0.01,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            eps=1e-7,
            adjust_lr_fn="match_rms_adamw",
        )
        opt_torch = torch.optim.Muon(
            [w_torch],
            lr=1e-2,
            weight_decay=0.01,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            eps=1e-7,
            adjust_lr_fn="match_rms_adamw",
        )
        for _ in range(3):
            g = torch.randn_like(w_rlinf)
            w_rlinf.grad = g.clone()
            w_torch.grad = g.clone()
            opt_rlinf.step()
            opt_torch.step()
        torch.testing.assert_close(w_rlinf, w_torch, atol=1e-5, rtol=1e-5)

    # lr=0 accumulates momentum without mutating weights.
    w_zero_lr = torch.nn.Parameter(torch.randn(4, 4))
    w_zero_orig = w_zero_lr.detach().clone()
    opt_zero = Muon([w_zero_lr], lr=0.0, weight_decay=0.1)
    w_zero_lr.grad = torch.ones_like(w_zero_lr)
    opt_zero.step()
    torch.testing.assert_close(w_zero_lr, w_zero_orig, atol=0.0, rtol=0.0)
    assert opt_zero.state[w_zero_lr]["momentum_buffer"].abs().sum() > 0

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(16, 4)
            self.block = torch.nn.Linear(4, 4, bias=True)
            self.experts = torch.nn.Parameter(torch.randn(2, 4, 4))
            self.norm = torch.nn.LayerNorm(4)
            self.lm_head = torch.nn.Linear(4, 16, bias=False)

    model = ToyModel()
    opt = build_muon(
        list(model.named_parameters()),
        lr=1e-2,
        weight_decay=0.0,
        include_3d_params=True,
    )
    assert isinstance(opt, CompositeOptimizer)
    muon_opt, adam_opt = opt.optimizers
    assert isinstance(muon_opt, Muon)
    muon_params = {p for g in muon_opt.param_groups for p in g["params"]}
    adam_params = {p for g in adam_opt.param_groups for p in g["params"]}
    assert muon_params == {model.block.weight, model.experts}
    assert adam_params == {
        model.embed_tokens.weight,
        model.block.bias,
        model.norm.weight,
        model.norm.bias,
        model.lm_head.weight,
    }

    before_block = model.block.weight.detach().clone()
    before_experts = model.experts.detach().clone()
    x = model.embed_tokens(torch.tensor([1, 2]))
    y = model.lm_head(
        model.norm(model.block(x) + x @ model.experts[0].T + x @ model.experts[1].T)
    )
    y.pow(2).mean().backward()
    opt.step()
    assert not torch.equal(model.block.weight, before_block)
    assert not torch.equal(model.experts, before_experts)

    # Rejects parameter sets with no eligible matrix parameters instead of
    # silently falling back to AdamW.
    with pytest.raises(ValueError, match="matched no trainable matrix parameters"):
        build_muon(
            [("norm.weight", torch.nn.Parameter(torch.ones(4)))],
            lr=1e-2,
            weight_decay=0.0,
        )


def test_fsdp_model_manager_build_optimizer_dispatch_and_validation():
    from unittest.mock import MagicMock

    from rlinf.config import validate_fsdp_cfg
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.muon import Muon
    from rlinf.hybrid_engines.fsdp.optim import CompositeOptimizer

    class SmallPolicy(torch.nn.Module):
        lr_multipliers = {"special_proj": 0.5}

        def __init__(self):
            super().__init__()
            self.hidden = torch.nn.Linear(4, 4, bias=True)
            self.special_proj = torch.nn.Linear(4, 4, bias=False)
            self.value_head = torch.nn.Linear(4, 1, bias=True)
            self.hook_registrations = 0
            self.hook_steps = 0

        def register_optimizer_hooks(self, optimizer):
            self.hook_registrations += 1
            optimizer.register_step_pre_hook(
                lambda opt, args, kwargs: setattr(
                    self, "hook_steps", self.hook_steps + 1
                )
            )

    def make_mgr(optim_cfg, fsdp_cfg):
        mgr = object.__new__(FSDPModelManager)
        mgr._logger = MagicMock()
        mgr.store_requires_grad_param_name = []
        mgr._cfg = OmegaConf.create({"optim": optim_cfg, "fsdp_config": fsdp_cfg})
        return mgr

    # Existing configs setting optimizer: adam, adamw, null, or omitted all build AdamW.
    for opt_name in ("adam", "adamw", None):
        model = SmallPolicy()
        mgr = make_mgr(
            {"optimizer": opt_name, "lr": 1e-3, "value_lr": 2e-3},
            {"strategy": "fsdp", "sharding_strategy": "full_shard"},
        )
        opt = mgr.build_optimizer(model)
        assert isinstance(opt, torch.optim.AdamW)
        assert [g["lr"] for g in opt.param_groups] == [5e-4, 1e-3, 2e-3]
        assert opt.param_groups[-1]["role"] == "critic"
        assert mgr.build_optimizer_step_metrics(
            0.5, [g["lr"] for g in opt.param_groups]
        ) == {
            "actor/grad_norm": 0.5,
            "actor/lr": 5e-4,
            "critic/lr": 2e-3,
        }
        assert model.hook_registrations == 1
        assert model.hook_steps == 0

    # Muon on FSDP2 partitions actor matrices and supports critic warmup + rebuild.
    model = SmallPolicy()
    mgr = make_mgr(
        {
            "optimizer": "muon",
            "lr": 1e-3,
            "value_lr": 2e-3,
            "weight_decay": 0.01,
            "muon_exclude_patterns": ["bias", "special_proj"],
        },
        {"strategy": "fsdp2", "sharding_strategy": "full_shard"},
    )
    critic_opt = mgr.build_optimizer(model, enable_critic_warmup=True)
    assert isinstance(critic_opt, torch.optim.AdamW)
    # Critic-only warmup must not register actor optimizer hooks or log critic/lr.
    assert model.hook_registrations == 0
    assert mgr.build_optimizer_step_metrics(1.0, [0.0]) == {
        "actor/grad_norm": 1.0,
        "actor/lr": 0.0,
    }

    full_opt = mgr.build_optimizer(model, enable_critic_warmup=False)
    assert isinstance(full_opt, CompositeOptimizer)
    assert model.hook_registrations == 1
    assert model.hook_steps == 0
    muon_opt, adam_opt = full_opt.optimizers
    assert isinstance(muon_opt, Muon)
    muon_params = {p for g in muon_opt.param_groups for p in g["params"]}
    adam_params = {p for g in adam_opt.param_groups for p in g["params"]}
    assert muon_params == {model.hidden.weight}
    assert adam_params == {
        model.hidden.bias,
        model.special_proj.weight,
        model.value_head.weight,
        model.value_head.bias,
    }
    assert full_opt.param_groups[-1]["role"] == "critic"
    full_lrs = [g["lr"] for g in full_opt.param_groups]
    assert len(full_lrs) == 4
    assert mgr.build_optimizer_step_metrics(0.5, full_lrs) == {
        "actor/grad_norm": 0.5,
        "actor/lr": 1e-3,
        "critic/lr": 2e-3,
    }

    # Actor-only Muon has >=2 param groups ([Muon, AdamW]) and must not log critic/lr.
    actor_only = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=True))
    actor_only_mgr = make_mgr(
        {"optimizer": "muon", "lr": 1e-3},
        {"strategy": "fsdp2", "sharding_strategy": "full_shard"},
    )
    actor_only_opt = actor_only_mgr.build_optimizer(actor_only)
    assert isinstance(actor_only_opt, CompositeOptimizer)
    actor_only_lrs = [g["lr"] for g in actor_only_opt.param_groups]
    assert len(actor_only_lrs) == 2
    assert actor_only_mgr.build_optimizer_step_metrics(0.25, actor_only_lrs) == {
        "actor/grad_norm": 0.25,
        "actor/lr": 1e-3,
    }

    (
        model.hidden(torch.ones(2, 4))
        + model.special_proj(torch.ones(2, 4))
        + model.value_head(torch.ones(2, 4))
    ).sum().backward()
    full_opt.step()
    assert model.hook_steps == 1

    # Config boundary validation rejects FSDP1, use_fp32_master_params, cpu_offload,
    # bare-string/non-string muon_exclude_patterns, and unknown optimizer names.
    for optim_override, fsdp_override, match in (
        ({}, {"strategy": "fsdp"}, "strategy='fsdp2'"),
        (
            {"use_fp32_master_params": True},
            {"strategy": "fsdp2"},
            "does not support use_fp32_master_params",
        ),
        ({}, {"strategy": "fsdp2", "cpu_offload": True}, "cpu_offload"),
        (
            {"muon_exclude_patterns": "embed"},
            {"strategy": "fsdp2"},
            "muon_exclude_patterns must be a sequence of strings",
        ),
        (
            {"muon_exclude_patterns": [123]},
            {"strategy": "fsdp2"},
            "muon_exclude_patterns entries must be strings",
        ),
        (
            {"optimizer": "unknown_opt"},
            {"strategy": "fsdp2"},
            "Unsupported optim.optimizer",
        ),
    ):
        full_cfg = OmegaConf.create(
            {
                "optim": {"optimizer": "muon", **optim_override},
                "fsdp_config": {
                    "sharding_strategy": "full_shard",
                    "mixed_precision": {
                        "param_dtype": None,
                        "reduce_dtype": None,
                        "buffer_dtype": None,
                    },
                    **fsdp_override,
                },
            }
        )
        with pytest.raises(ValueError, match=match):
            validate_fsdp_cfg(full_cfg)

    bad_exclude_mgr = make_mgr(
        {"optimizer": "muon", "lr": 1e-3, "muon_exclude_patterns": "embed"},
        {"strategy": "fsdp2", "sharding_strategy": "full_shard"},
    )
    with pytest.raises(ValueError, match="exclude_patterns must be a sequence"):
        bad_exclude_mgr.build_optimizer(actor_only)

    unknown_mgr = make_mgr(
        {"optimizer": "unknown_opt", "lr": 1e-3, "value_lr": 2e-3},
        {"strategy": "fsdp2", "sharding_strategy": "full_shard"},
    )
    with pytest.raises(ValueError, match="Unsupported optim.optimizer"):
        unknown_mgr.build_optimizer(SmallPolicy())


def _fsdp2_muon_dcp_worker(rank, world_size, rendezvous, ckpt_dir, mode):
    from datetime import timedelta
    from types import SimpleNamespace

    from torch.distributed.device_mesh import init_device_mesh

    from rlinf.hybrid_engines.fsdp import (
        DTensor,
        MixedPrecisionPolicy,
        OffloadPolicy,
        Replicate,
    )
    from rlinf.hybrid_engines.fsdp.muon import Muon, build_muon
    from rlinf.hybrid_engines.fsdp.optim import warmup_optimizer_state
    from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy
    from rlinf.hybrid_engines.fsdp.utils import apply_fsdp2_to_model

    assert Replicate is not None
    Worker.torch_platform = SimpleNamespace(
        is_available=lambda: False,
        synchronize=lambda: None,
        ipc_collect=lambda: None,
        empty_cache=lambda: None,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))

        def make_base_model():
            torch.manual_seed(7)
            base = torch.nn.Sequential(
                torch.nn.Linear(8, 8, bias=True),
                torch.nn.LayerNorm(8),
                torch.nn.Linear(8, 4, bias=False),
            )
            base._no_split_modules = ["Linear"]
            return base

        def build_model_and_opt():
            model = apply_fsdp2_to_model(
                make_base_model(),
                {},
                mesh,
                MixedPrecisionPolicy(),
                OffloadPolicy(),
                reshard_after_forward=True,
            )
            opt = build_muon(list(model.named_parameters()), lr=1e-2, weight_decay=0.01)
            warmup_optimizer_state(opt)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.5**step)
            return model, opt, sched

        def step_with_sharded_grads(target_model, target_opt, target_sched, step_idx):
            # Populate sharded DTensor gradients directly instead of running CPU
            # FSDP2 forward/backward: PyTorch 2.6's CPU Stream lacks record_event
            # (Ascend CI), and vendor FSDP2 patches (e.g. torch_musa) assume
            # accelerator streams during forward/backward hooks.
            target_opt.zero_grad()
            gen = torch.Generator().manual_seed(100 + step_idx)
            for param in target_model.parameters():
                full_grad = torch.randn(param.shape, dtype=param.dtype, generator=gen)
                if isinstance(param, DTensor):
                    param.grad = DTensor.from_local(
                        full_grad,
                        device_mesh=param.device_mesh,
                        placements=(Replicate(),) * param.device_mesh.ndim,
                        run_check=False,
                    ).redistribute(
                        device_mesh=param.device_mesh,
                        placements=param.placements,
                    )
                else:
                    param.grad = full_grad
            target_opt.step()
            target_sched.step()

        cfg = OmegaConf.create({"fsdp_config": {"strategy": "fsdp2"}})
        strategy = FSDP2Strategy(cfg=cfg, world_size=world_size)

        if mode == "save_and_resume":
            model, opt, sched = build_model_and_opt()
            muon_sub = opt.optimizers[0]
            assert isinstance(muon_sub, Muon)
            muon_weights = [p for g in muon_sub.param_groups for p in g["params"]]
            assert all(isinstance(p, DTensor) for p in muon_weights)
            for p in muon_weights:
                buf = muon_sub.state[p]["momentum_buffer"]
                assert isinstance(buf, DTensor)
                assert buf.placements == p.placements

            for step in range(2):
                step_with_sharded_grads(model, opt, sched, step)

            # Exercise composite optimizer onload/offload on real FSDP2 states.
            strategy.offload_optimizer(opt)
            strategy.onload_optimizer(opt, torch.device("cpu"))

            strategy.save_checkpoint(
                model, opt, sched, ckpt_dir, save_full_model_weights=False
            )

            resumed_model, resumed_opt, resumed_sched = build_model_and_opt()
            strategy.load_checkpoint(
                resumed_model, resumed_opt, resumed_sched, ckpt_dir
            )

            for step in range(2, 4):
                step_with_sharded_grads(model, opt, sched, step)
                step_with_sharded_grads(resumed_model, resumed_opt, resumed_sched, step)

            sd_live = strategy.get_model_state_dict(
                model, cpu_offload=True, full_state_dict=True
            )
            sd_resumed = strategy.get_model_state_dict(
                resumed_model, cpu_offload=True, full_state_dict=True
            )
            if rank == 0:
                ref_model = make_base_model()
                ref_opt = build_muon(
                    list(ref_model.named_parameters()), lr=1e-2, weight_decay=0.01
                )
                warmup_optimizer_state(ref_opt)
                ref_sched = torch.optim.lr_scheduler.LambdaLR(
                    ref_opt, lambda step: 0.5**step
                )
                for step in range(4):
                    step_with_sharded_grads(ref_model, ref_opt, ref_sched, step)
                sd_ref = ref_model.state_dict()
                for key in sd_live:
                    torch.testing.assert_close(
                        sd_resumed[key], sd_live[key], atol=0.0, rtol=0.0
                    )
                    torch.testing.assert_close(
                        sd_live[key], sd_ref[key], atol=1e-6, rtol=1e-6
                    )
                assert resumed_opt.param_groups[0]["lr"] == pytest.approx(
                    opt.param_groups[0]["lr"]
                )
        elif mode == "reshard_load":
            model, opt, sched = build_model_and_opt()
            strategy.load_checkpoint(model, opt, sched, ckpt_dir)
            muon_sub = opt.optimizers[0]
            w0 = muon_sub.param_groups[0]["params"][0]
            assert muon_sub.state[w0]["momentum_buffer"].full_tensor().norm() > 0
            assert opt.param_groups[0]["lr"] == pytest.approx(2.5e-3)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
def test_fsdp2_muon_dcp_checkpoint_reshard_and_offload_multi_rank(tmp_path):
    ckpt_dir = str(tmp_path / "muon_dcp_ckpt")
    _spawn_with_timeout(
        _fsdp2_muon_dcp_worker,
        args=(2, str(tmp_path / "r_2"), ckpt_dir, "save_and_resume"),
        nprocs=2,
    )
    # Cross-world-size reshard: load 2-rank Muon DCP checkpoint on 1 rank.
    _spawn_with_timeout(
        _fsdp2_muon_dcp_worker,
        args=(1, str(tmp_path / "r_1"), ckpt_dir, "reshard_load"),
        nprocs=1,
    )


def _cpu_slab_allocator(num_bytes: int) -> torch.Tensor:
    return torch.empty(num_bytes, dtype=torch.uint8, device="cpu")


def test_pinned_pool_reuses_slabs_under_variable_sizes():
    from rlinf.hybrid_engines.fsdp.activation_offload import PinnedActivationPool

    slab_bytes = 4 * 1024 * 1024  # 4 MiB
    max_pool_bytes = 8 * 1024 * 1024  # 8 MiB (at most 2 slabs)
    pool = PinnedActivationPool(
        max_pool_bytes=max_pool_bytes,
        slab_bytes=slab_bytes,
        slab_allocator=_cpu_slab_allocator,
    )

    for step in range(30):
        live = []
        for layer in range(4):
            rows = 450 + ((step * 17 + layer * 31) % 450)
            shape = torch.Size([rows, 1024])
            alloc = pool.try_allocate(shape, torch.bfloat16)
            assert alloc is not None
            slab, view = alloc
            assert view.shape == shape
            assert view.dtype == torch.bfloat16
            view.fill_(float(step + layer))
            live.append((slab, view, float(step + layer)))

        for _, view, expected in live:
            assert float(view[0, 0]) == expected
            assert float(view[-1, -1]) == expected

        for slab, _, _ in live:
            pool.release_slab_lease(slab)

        assert pool.allocated_bytes <= max_pool_bytes

    assert pool.allocated_slabs == 2
    assert pool.slab_reuses > 20
    assert pool.alloc_fallbacks == 0
    assert pool.free_slab_count == 1
    assert pool._current_slab is not None
    assert pool._current_slab.active_leases == 0
    assert pool._current_slab.offset == 0


def test_pinned_pool_handles_oversized_and_exhaustion_fallbacks():
    from rlinf.hybrid_engines.fsdp.activation_offload import PinnedActivationPool

    slab_bytes = 2 * 1024 * 1024  # 2 MiB
    max_pool_bytes = 4 * 1024 * 1024  # 4 MiB (2 slabs)
    pool = PinnedActivationPool(
        max_pool_bytes=max_pool_bytes,
        slab_bytes=slab_bytes,
        slab_allocator=_cpu_slab_allocator,
    )

    assert pool.try_allocate(torch.Size([1024, 1024]), torch.float32) is None
    assert pool.alloc_fallbacks == 1

    a1 = pool.try_allocate(torch.Size([768, 1024]), torch.bfloat16)
    a2 = pool.try_allocate(torch.Size([768, 1024]), torch.bfloat16)
    a3 = pool.try_allocate(torch.Size([768, 1024]), torch.bfloat16)
    assert a1 is not None
    assert a2 is not None
    assert a3 is None
    assert pool.allocated_bytes == max_pool_bytes
    assert pool.alloc_fallbacks == 2

    pool.release_slab_lease(a1[0])
    pool.release_slab_lease(a2[0])

    a4 = pool.try_allocate(torch.Size([768, 1024]), torch.bfloat16)
    assert a4 is not None
    assert pool.allocated_bytes == max_pool_bytes
    pool.release_slab_lease(a4[0])


def test_pinned_pool_supports_multiple_dtypes():
    from rlinf.hybrid_engines.fsdp.activation_offload import PinnedActivationPool

    pool = PinnedActivationPool(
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


def test_pinned_slab_tracks_all_pack_and_cross_stream_read_events(monkeypatch):
    from unittest.mock import MagicMock

    from rlinf.hybrid_engines.fsdp.activation_offload import _PinnedSlab
    from rlinf.scheduler import Worker

    created_events: list[MagicMock] = []
    current_stream_holder = ["stream_1"]

    class _FakePlatform:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_stream(_device):
            return current_stream_holder[0]

        @staticmethod
        def Event():
            ev = MagicMock()
            created_events.append(ev)
            return ev

    monkeypatch.setattr(Worker, "torch_platform", _FakePlatform)

    slab = _PinnedSlab(torch.empty(1024, dtype=torch.uint8))
    fake_device = torch.device("cuda", 0)

    # Handle A unpacks on stream_1.
    slab.mark_device_read(fake_device)
    # Handle B unpacks on stream_2.
    current_stream_holder[0] = "stream_2"
    slab.mark_device_read(fake_device)
    # Handle C is freed without unpack while its D2H pack_event is still pending.
    pack_event = MagicMock()
    slab.mark_event(pack_event)

    assert len(created_events) == 2
    created_events[0].record.assert_called_once_with("stream_1")
    created_events[1].record.assert_called_once_with("stream_2")

    slab.wait_ready()
    created_events[0].synchronize.assert_called_once()
    created_events[1].synchronize.assert_called_once()
    pack_event.synchronize.assert_called_once()
    assert not slab.stream_read_events
    assert not slab.pending_events


def test_pinned_pool_default_cap_prefers_node_local_world_size(monkeypatch):
    from rlinf.hybrid_engines.fsdp import activation_offload
    from rlinf.hybrid_engines.fsdp.activation_offload import PinnedActivationPool

    fake_ram = 1000 * (1024**3)  # 1000 GiB
    monkeypatch.setattr(activation_offload, "_detect_host_ram_bytes", lambda: fake_ram)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("NODE_LOCAL_WORLD_SIZE", "8")

    pool = PinnedActivationPool(slab_allocator=_cpu_slab_allocator)
    expected = int((fake_ram * 0.35) // 8)
    assert pool.max_pool_bytes == expected


def test_pinned_pool_clear_preserves_leased_slab_accounting_and_syncs_free_slabs():
    from unittest.mock import MagicMock

    from rlinf.hybrid_engines.fsdp.activation_offload import PinnedActivationPool

    slab_bytes = 1024 * 1024  # 1 MiB
    max_pool_bytes = 4 * 1024 * 1024  # 4 slabs max
    pool = PinnedActivationPool(
        max_pool_bytes=max_pool_bytes,
        slab_bytes=slab_bytes,
        slab_allocator=_cpu_slab_allocator,
    )

    # Allocate 3 x 768 KiB -> 3 distinct slabs (2 non-current + 1 current), all leased.
    leases = []
    for _ in range(3):
        alloc = pool.try_allocate(torch.Size([384, 1024]), torch.bfloat16)
        assert alloc is not None
        leases.append(alloc[0])
    # Allocate and release a 4th slab with a pending DMA event so it sits idle in _free_slabs.
    alloc4 = pool.try_allocate(torch.Size([384, 1024]), torch.bfloat16)
    assert alloc4 is not None
    pending_ev = MagicMock()
    pool.release_slab_lease(alloc4[0], event=pending_ev)

    assert pool.allocated_slabs == 4
    pool.clear()
    # Idle slab's pending event must have been synchronized before dropping; 3 leased slabs remain counted.
    pending_ev.synchronize.assert_called_once()
    assert pool.allocated_slabs == 3

    # Releasing the 3 leased slabs returns them to the pool without exceeding max_pool_bytes.
    for slab in leases:
        pool.release_slab_lease(slab)
    assert pool.allocated_slabs == 3

    # Attempting to simultaneously allocate 5 slabs must fail on the 5th (cap is 4).
    live = [
        pool.try_allocate(torch.Size([384, 1024]), torch.bfloat16) for _ in range(5)
    ]
    assert sum(1 for x in live if x is not None) == 4
    assert live[4] is None
    assert pool.allocated_slabs == 4
    for item in live:
        if item is not None:
            pool.release_slab_lease(item[0])


def test_activation_offload_skips_meta_and_parameter_views_and_releases_on_error(
    monkeypatch,
):
    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        activation_cpu_offload_context,
    )
    from rlinf.scheduler import Worker

    # 1. Meta tensors must be skipped without consuming slab leases (even with NO_ACCEL or CUDA).
    pool = PinnedActivationPool(
        max_pool_bytes=2 * 1024 * 1024,
        slab_bytes=2 * 1024 * 1024,
        slab_allocator=_cpu_slab_allocator,
    )
    with activation_cpu_offload_context(
        enabled=True, pin_memory=True, min_bytes=0, pinned_pool=pool
    ):
        x_meta = torch.empty(512, 512, device="meta", requires_grad=True)
        _ = (x_meta * 2.0) * (x_meta + 1.0)
    assert pool.alloc_hits == 0

    # 2. On CPU-only NO_ACCEL (Worker.torch_platform is None), entering context must not crash.
    monkeypatch.setattr(Worker, "torch_platform", None)
    monkeypatch.setattr(Worker, "torch_device_type", None)
    with activation_cpu_offload_context(
        enabled=True, pin_memory=True, min_bytes=0, pinned_pool=pool
    ):
        x_cpu = torch.randn(32, 32, requires_grad=True)
        (x_cpu * x_cpu).sum().backward()
    assert pool.alloc_hits == 0

    # 3. If D2H stream/copy setup raises after try_allocate, slab lease must be released.
    class _FailingPlatform:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_stream(_device):
            raise RuntimeError("injected stream failure")

    monkeypatch.setattr(Worker, "torch_platform", _FailingPlatform)
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    with pytest.raises(RuntimeError, match="injected stream failure"):
        with activation_cpu_offload_context(
            enabled=True, pin_memory=True, min_bytes=0, pinned_pool=pool
        ):
            x_fail = torch.randn(128, 128, requires_grad=True)
            _ = (x_fail * 2.0) * (x_fail + 1.0)
    # Slab lease was released on error, so full 2 MiB allocation still succeeds.
    alloc = pool.try_allocate(torch.Size([512, 1024]), torch.float32)
    assert alloc is not None
    pool.release_slab_lease(alloc[0])


def test_pinned_pool_resolve_slab_bytes_boundaries():
    from rlinf.hybrid_engines.fsdp.activation_offload import PinnedActivationPool

    assert PinnedActivationPool.resolve_slab_bytes(0, None) == 0
    assert PinnedActivationPool.resolve_slab_bytes(0, 1024) == 0
    assert PinnedActivationPool.resolve_slab_bytes(-128, 1024) == 0
    assert PinnedActivationPool.resolve_slab_bytes(500, 1024) == 256
    assert PinnedActivationPool.resolve_slab_bytes(100, 1024) == 0
    assert PinnedActivationPool.resolve_slab_bytes(100, None) == 0
    assert PinnedActivationPool.resolve_slab_bytes(1024, 500) == 256
    assert PinnedActivationPool.resolve_slab_bytes(1024, -10) == 0

    zero_pool = PinnedActivationPool(
        max_pool_bytes=0,
        slab_bytes=1024,
        slab_allocator=_cpu_slab_allocator,
    )
    assert zero_pool.slab_bytes == 0
    assert zero_pool.try_allocate(torch.Size([16]), torch.float32) is None

    small_pool = PinnedActivationPool(
        max_pool_bytes=500,
        slab_bytes=1024,
        slab_allocator=_cpu_slab_allocator,
    )
    assert small_pool.slab_bytes == 256
    assert small_pool.slab_bytes % PinnedActivationPool.SLAB_ALIGNMENT == 0


def test_pinned_pool_gc_reentrancy_and_clear_detachment():
    import gc

    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        _PinnedActivationHandle,
    )

    slab_bytes = 1024 * 1024  # 1 MiB
    trigger_gc = [False]

    def _gc_triggering_allocator(num_bytes: int) -> torch.Tensor:
        if trigger_gc[0]:
            gc.collect()
        return _cpu_slab_allocator(num_bytes)

    pool = PinnedActivationPool(
        max_pool_bytes=3 * slab_bytes,
        slab_bytes=slab_bytes,
        slab_allocator=_gc_triggering_allocator,
    )

    # Allocate a handle on slab 1 and trap it in an unreachable reference cycle.
    alloc1 = pool.try_allocate(torch.Size([384, 1024]), torch.bfloat16)
    assert alloc1 is not None
    slab1, view1 = alloc1
    handle = _PinnedActivationHandle(
        pool=pool,
        slab=slab1,
        cpu_view=view1,
        device=torch.device("cpu"),
    )
    cycle = [handle]
    cycle.append(cycle)
    del handle, cycle, alloc1, view1

    # Allocating slab 2 invokes cyclic GC while try_allocate() holds pool._lock.
    # RLock prevents self-deadlock and lets slab 1 release back to _free_slabs.
    trigger_gc[0] = True
    alloc2 = pool.try_allocate(torch.Size([384, 1024]), torch.bfloat16)
    assert alloc2 is not None
    slab2, _ = alloc2
    assert pool.allocated_slabs == 2
    assert pool.free_slab_count == 1
    assert slab1.active_leases == 0

    # Allocate slab 3 (reuses slab1) and slab 4 (new 3rd physical slab), leaving
    # slab2 as a leased non-current slab while slab1 is freed with an event that
    # releases slab2 during clear()'s wait_ready().
    trigger_gc[0] = False
    alloc3 = pool.try_allocate(torch.Size([384, 1024]), torch.bfloat16)
    assert alloc3 is not None and alloc3[0] is slab1
    alloc4 = pool.try_allocate(torch.Size([384, 1024]), torch.bfloat16)
    assert alloc4 is not None
    slab3 = alloc4[0]
    assert pool.allocated_slabs == 3

    class _ReleasingEvent:
        def __init__(self):
            self.synced = False

        def synchronize(self):
            self.synced = True
            pool.release_slab_lease(slab2)

    ev = _ReleasingEvent()
    pool.release_slab_lease(slab1, event=ev)
    assert pool.free_slab_count == 1

    pool.clear()
    assert ev.synced
    assert pool.allocated_slabs == 2
    assert pool.free_slab_count == 1
    assert slab2.active_leases == 0

    pool.release_slab_lease(slab3)
    pool.clear()
    assert pool.allocated_slabs == 0
    assert pool.free_slab_count == 0


def test_activation_offload_pin_memory_false_and_conflicting_pool_args(monkeypatch):
    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        activation_cpu_offload_context,
    )
    from rlinf.scheduler import Worker

    class _CpuTestPlatform:
        @staticmethod
        def is_available():
            return False

    monkeypatch.setattr(Worker, "torch_platform", _CpuTestPlatform)
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")

    pool = PinnedActivationPool(
        max_pool_bytes=2 * 1024 * 1024,
        slab_bytes=2 * 1024 * 1024,
        slab_allocator=_cpu_slab_allocator,
    )

    # pin_memory=False must ignore pinned_pool and use pageable CPU memory with
    # synchronous H2D unpack (non_blocking=False).
    x_ref = torch.randn(64, 64, requires_grad=True)
    x_off = x_ref.detach().clone().requires_grad_(True)
    ((x_ref * 2.0) * (x_ref + 1.0)).sum().backward()
    with activation_cpu_offload_context(
        enabled=True,
        pin_memory=False,
        min_bytes=0,
        pinned_pool=pool,
    ):
        loss = ((x_off * 2.0) * (x_off + 1.0)).sum()

    orig_to = torch.Tensor.to
    non_blocking_calls: list[bool] = []

    def _spy_to(self, *args, **kwargs):
        if "non_blocking" in kwargs:
            non_blocking_calls.append(kwargs["non_blocking"])
        return orig_to(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "to", _spy_to)
        loss.backward()

    assert pool.alloc_hits == 0
    assert pool.alloc_fallbacks == 0
    assert non_blocking_calls
    assert all(nb is False for nb in non_blocking_calls)
    assert torch.equal(x_ref.grad, x_off.grad)

    with pytest.raises(ValueError, match="pinned_pool"):
        activation_cpu_offload_context(
            enabled=True,
            pin_memory=True,
            pinned_pool=pool,
            pinned_pool_max_bytes=1024 * 1024,
        )
    with pytest.raises(ValueError, match="pinned_pool"):
        activation_cpu_offload_context(
            enabled=True,
            pin_memory=True,
            pinned_pool=pool,
            pinned_slab_bytes=1024 * 1024,
        )


def test_activation_offload_skips_expanded_subclasses_sparse_and_empty(monkeypatch):
    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        activation_cpu_offload_context,
    )
    from rlinf.scheduler import Worker

    class _CpuTestPlatform:
        @staticmethod
        def is_available():
            return False

    monkeypatch.setattr(Worker, "torch_platform", _CpuTestPlatform)
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")

    class _CustomTensor(torch.Tensor):
        pass

    saved_records: list[tuple[type, tuple[int, ...]]] = []

    class _SaveTensorFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, to_save_holder):
            ctx.save_for_backward(to_save_holder[0])
            return x * 2.0

        @staticmethod
        def backward(ctx, grad_output):
            (saved,) = ctx.saved_tensors
            saved_records.append(
                (
                    type(saved),
                    tuple(saved.stride())
                    if saved.layout == torch.strided and not saved.is_nested
                    else (),
                )
            )
            return grad_output * 2.0, None

    pool = PinnedActivationPool(
        max_pool_bytes=4 * 1024 * 1024,
        slab_bytes=2 * 1024 * 1024,
        slab_allocator=_cpu_slab_allocator,
    )

    def _run_save(to_save: torch.Tensor, *, min_bytes: int = 1024) -> None:
        x = torch.randn(4, 4, requires_grad=True)
        with activation_cpu_offload_context(
            enabled=True,
            pin_memory=True,
            min_bytes=min_bytes,
            pinned_pool=pool,
        ):
            # Wrap to_save in a tuple so Function.apply() does not query
            # .sizes() on ragged C++ nested tensors before save_for_backward().
            out = _SaveTensorFn.apply(x, (to_save,))
        out.sum().backward()

    # Broadcast/expanded zero-stride views (both small and large backing storage).
    expanded_small = torch.ones(1, 256).expand(1024, 256)
    _run_save(expanded_small)
    assert saved_records[-1] == (torch.Tensor, (0, 1))

    expanded_large_storage = torch.ones(1024, 256)[:1].expand(1024, 256)
    _run_save(expanded_large_storage)
    assert saved_records[-1] == (torch.Tensor, (0, 1))

    # Overlapping view whose backing storage is smaller than logical nbytes.
    overlapping = torch.ones(512).as_strided((256, 256), (1, 1))
    _run_save(overlapping)
    assert saved_records[-1] == (torch.Tensor, (1, 1))

    # Non-plain Tensor subclass and Parameter view (weight.t()).
    custom = torch.randn(64, 64).as_subclass(_CustomTensor)
    _run_save(custom)
    assert saved_records[-1][0] is _CustomTensor

    param_view = torch.nn.Parameter(torch.randn(64, 64)).t()
    _run_save(param_view)
    assert saved_records[-1] == (torch.Tensor, (1, 64))

    # Non-strided (sparse), strided C++ nested, quantized, and zero-size tensors.
    sparse = torch.zeros(64, 64).to_sparse()
    _run_save(sparse, min_bytes=0)
    assert saved_records[-1] == (torch.Tensor, ())

    nested = torch.nested.nested_tensor(
        [torch.randn(32, 32), torch.randn(16, 32)], layout=torch.strided
    )
    _run_save(nested, min_bytes=0)
    assert saved_records[-1] == (torch.Tensor, ())

    quantized = torch.quantize_per_tensor(torch.randn(64, 64), 0.1, 0, torch.quint8)
    _run_save(quantized, min_bytes=0)
    assert saved_records[-1] == (torch.Tensor, (64, 1))

    empty = torch.empty(0, 256)
    _run_save(empty, min_bytes=0)
    assert saved_records[-1][0] is torch.Tensor

    assert pool.alloc_hits == 0
    assert pool.alloc_fallbacks == 0

    # Plain strided tensor and size-1 dim with stride 0 still offload cleanly.
    _run_save(torch.randn(64, 64))
    _run_save(torch.randn(64, 64).expand(1, 64, 64))
    assert pool.alloc_hits == 2
    assert pool.alloc_fallbacks == 0


def test_pinned_handle_locks_read_event_and_skips_redundant_pack_event(monkeypatch):
    import threading
    from unittest.mock import MagicMock

    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        _PinnedActivationHandle,
    )
    from rlinf.scheduler import Worker

    created_events: list[MagicMock] = []
    lock_held_on_read: list[bool] = []

    pool = PinnedActivationPool(
        max_pool_bytes=2 * 1024 * 1024,
        slab_bytes=2 * 1024 * 1024,
        slab_allocator=_cpu_slab_allocator,
    )

    class _FakePlatform:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_stream(_device):
            acquired_other_thread: list[bool] = []

            def _probe():
                got = pool._lock.acquire(blocking=False)
                if got:
                    pool._lock.release()
                acquired_other_thread.append(got)

            t = threading.Thread(target=_probe)
            t.start()
            t.join()
            lock_held_on_read.append(not acquired_other_thread[0])
            return "stream_1"

        @staticmethod
        def Event():
            ev = MagicMock()
            created_events.append(ev)
            return ev

    monkeypatch.setattr(Worker, "torch_platform", _FakePlatform)

    class _FakeOffloadView:
        def __init__(self, data: torch.Tensor, *, fail: bool = False):
            self._data = data
            self._fail = fail

        def to(self, _device, non_blocking=False):
            if self._fail:
                raise RuntimeError("injected H2D failure")
            return self._data

    alloc1 = pool.try_allocate(torch.Size([64, 64]), torch.float32)
    alloc2 = pool.try_allocate(torch.Size([64, 64]), torch.float32)
    alloc3 = pool.try_allocate(torch.Size([64, 64]), torch.float32)
    assert alloc1 is not None and alloc2 is not None and alloc3 is not None
    slab = alloc1[0]
    assert alloc2[0] is slab and alloc3[0] is slab

    fake_device = torch.device("cuda", 0)
    pack_ev_unpacked = MagicMock()
    pack_ev_skipped = MagicMock()
    pack_ev_failed_unpack = MagicMock()

    h_unpacked = _PinnedActivationHandle(
        pool=pool,
        slab=slab,
        cpu_view=_FakeOffloadView(alloc1[1]),
        device=fake_device,
        pack_stream="stream_1",
        pack_event=pack_ev_unpacked,
    )
    h_skipped = _PinnedActivationHandle(
        pool=pool,
        slab=slab,
        cpu_view=_FakeOffloadView(alloc2[1]),
        device=fake_device,
        pack_stream="stream_1",
        pack_event=pack_ev_skipped,
    )
    h_failed = _PinnedActivationHandle(
        pool=pool,
        slab=slab,
        cpu_view=_FakeOffloadView(alloc3[1], fail=True),
        device=fake_device,
        pack_stream="stream_1",
        pack_event=pack_ev_failed_unpack,
    )

    # Normal unpack records stream read event under pool._lock, so release()
    # omits the now-redundant pack_event from slab.pending_events.
    lock_held_on_read.clear()
    _ = h_unpacked.unpack()
    assert lock_held_on_read == [False, True]
    h_unpacked.release()
    assert not slab.pending_events

    # Failed unpack leaves _unpacked=False so release() retains pack_event.
    with pytest.raises(RuntimeError, match="injected H2D failure"):
        h_failed.unpack()
    h_failed.release()
    assert slab.pending_events == [pack_ev_failed_unpack]

    # Handle freed without unpacking retains pack_event on slab.
    h_skipped.release()
    assert slab.pending_events == [pack_ev_failed_unpack, pack_ev_skipped]

    slab.wait_ready()
    assert len(created_events) == 1
    created_events[0].synchronize.assert_called_once()
    pack_ev_unpacked.synchronize.assert_not_called()
    pack_ev_failed_unpack.synchronize.assert_called_once()
    pack_ev_skipped.synchronize.assert_called_once()


def test_activation_offload_pack_exception_releases_lease_cleanly(monkeypatch):
    from unittest.mock import MagicMock

    from rlinf.hybrid_engines.fsdp import activation_offload
    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        activation_cpu_offload_context,
    )
    from rlinf.scheduler import Worker

    pool = PinnedActivationPool(
        max_pool_bytes=2 * 1024 * 1024,
        slab_bytes=2 * 1024 * 1024,
        slab_allocator=_cpu_slab_allocator,
    )

    # 1. Event() allocated before copy_() fails cleanly without calling
    #    stream.synchronize() and releases the slab lease.
    fake_stream = MagicMock()

    class _EventAllocFailPlatform:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_stream(_device):
            return fake_stream

        @staticmethod
        def Event():
            raise RuntimeError("injected event alloc failure")

    monkeypatch.setattr(Worker, "torch_platform", _EventAllocFailPlatform)
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")

    with pytest.raises(RuntimeError, match="injected event alloc failure"):
        with activation_cpu_offload_context(
            enabled=True, pin_memory=True, min_bytes=0, pinned_pool=pool
        ):
            x = torch.randn(64, 64, requires_grad=True)
            _ = (x * 2.0) * (x + 1.0)
    fake_stream.synchronize.assert_not_called()
    alloc = pool.try_allocate(torch.Size([512, 1024]), torch.float32)
    assert alloc is not None
    pool.release_slab_lease(alloc[0])

    # 2. Failure during _PinnedActivationHandle construction inside try:
    #    must still release the slab lease rather than leaking it.
    class _CpuTestPlatform:
        @staticmethod
        def is_available():
            return False

    monkeypatch.setattr(Worker, "torch_platform", _CpuTestPlatform)

    def _failing_handle(*_args, **_kwargs):
        raise RuntimeError("injected handle construction failure")

    with monkeypatch.context() as mp:
        mp.setattr(activation_offload, "_PinnedActivationHandle", _failing_handle)
        with pytest.raises(RuntimeError, match="injected handle construction failure"):
            with activation_cpu_offload_context(
                enabled=True, pin_memory=True, min_bytes=0, pinned_pool=pool
            ):
                x = torch.randn(64, 64, requires_grad=True)
                _ = (x * 2.0) * (x + 1.0)
    alloc2 = pool.try_allocate(torch.Size([512, 1024]), torch.float32)
    assert alloc2 is not None
    pool.release_slab_lease(alloc2[0])


def test_activation_offload_deduplicates_shared_tensors_per_context(monkeypatch):
    import gc

    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        activation_cpu_offload_context,
    )
    from rlinf.scheduler import Worker

    class _CpuTestPlatform:
        @staticmethod
        def is_available():
            return False

    monkeypatch.setattr(Worker, "torch_platform", _CpuTestPlatform)
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")

    pool = PinnedActivationPool(
        max_pool_bytes=4 * 1024 * 1024,
        slab_bytes=2 * 1024 * 1024,
        slab_allocator=_cpu_slab_allocator,
    )

    # 1. Shared input across Q/K/V-like projections offloads once with exact grads.
    q_proj = nn.Linear(128, 128, bias=False)
    k_proj = nn.Linear(128, 128, bias=False)
    v_proj = nn.Linear(128, 128, bias=False)

    h_ref = torch.randn(64, 128, requires_grad=True)
    h_off = h_ref.detach().clone().requires_grad_(True)
    (q_proj(h_ref) + k_proj(h_ref) + v_proj(h_ref)).pow(2).sum().backward()
    ref_grads = (
        h_ref.grad.clone(),
        q_proj.weight.grad.clone(),
        k_proj.weight.grad.clone(),
        v_proj.weight.grad.clone(),
    )
    for p in (q_proj.weight, k_proj.weight, v_proj.weight):
        p.grad = None

    with activation_cpu_offload_context(
        enabled=True,
        pin_memory=True,
        min_bytes=1024,
        pinned_pool=pool,
    ):
        out = q_proj(h_off) + k_proj(h_off) + v_proj(h_off)
    assert pool.alloc_hits == 1
    out.pow(2).sum().backward()
    gc.collect()

    assert torch.equal(ref_grads[0], h_off.grad)
    assert torch.equal(ref_grads[1], q_proj.weight.grad)
    assert torch.equal(ref_grads[2], k_proj.weight.grad)
    assert torch.equal(ref_grads[3], v_proj.weight.grad)
    assert pool._current_slab is not None
    assert pool._current_slab.active_leases == 0

    # 2. Different strides (h vs h.t()) and in-place _version bumps do not collide.
    saved_values: list[torch.Tensor] = []

    class _SaveCloneFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, to_save):
            ctx.save_for_backward(to_save)
            return x * 2.0

        @staticmethod
        def backward(ctx, grad_output):
            (saved,) = ctx.saved_tensors
            saved_values.append(saved.clone())
            return grad_output * 2.0, None

    hits_before = pool.alloc_hits
    base = torch.ones(64, 64)
    x1 = torch.randn(4, 4, requires_grad=True)
    x2 = torch.randn(4, 4, requires_grad=True)
    x3 = torch.randn(4, 4, requires_grad=True)
    with activation_cpu_offload_context(
        enabled=True,
        pin_memory=True,
        min_bytes=1024,
        pinned_pool=pool,
    ):
        y1 = _SaveCloneFn.apply(x1, base)
        y2 = _SaveCloneFn.apply(x2, base.t())
        base.add_(5.0)
        y3 = _SaveCloneFn.apply(x3, base)
    assert pool.alloc_hits - hits_before == 3
    y3.sum().backward()
    assert torch.equal(saved_values[-1], torch.full((64, 64), 6.0))
    del y1, y2, y3
    gc.collect()

    # 3. Dedup cache holds only weak refs so backward inside the same context
    #    frees slab leases immediately, and the context object is re-enterable.
    small_pool = PinnedActivationPool(
        max_pool_bytes=256 * 1024,
        slab_bytes=256 * 1024,
        slab_allocator=_cpu_slab_allocator,
    )
    ctx = activation_cpu_offload_context(
        enabled=True,
        pin_memory=True,
        min_bytes=1024,
        pinned_pool=small_pool,
    )
    with ctx:
        a = torch.full((256, 192), 2.0)  # 192 KiB > half of 256 KiB slab
        xa = torch.randn(4, 4, requires_grad=True)
        ya = _SaveCloneFn.apply(xa, a) + _SaveCloneFn.apply(xa, a)
        assert small_pool.alloc_hits == 1
        ya.sum().backward()
        del ya, a
        gc.collect()
        assert small_pool._current_slab is not None
        assert small_pool._current_slab.active_leases == 0

        b = torch.full((256, 192), 3.0)
        xb = torch.randn(4, 4, requires_grad=True)
        yb = _SaveCloneFn.apply(xb, b)
        yb.sum().backward()
        assert torch.equal(saved_values[-1], torch.full((256, 192), 3.0))
        del yb, b
        gc.collect()
    assert small_pool.alloc_fallbacks == 0

    # Re-entering the same context object starts with a clean cache.
    with ctx:
        c = torch.full((64, 64), 7.0)
        xc = torch.randn(4, 4, requires_grad=True)
        yc = _SaveCloneFn.apply(xc, c) + _SaveCloneFn.apply(xc, c)
    yc.sum().backward()
    assert torch.equal(saved_values[-1], torch.full((64, 64), 7.0))
    assert small_pool.alloc_hits == 3
    assert small_pool.alloc_fallbacks == 0


class _ActivationOffloadToyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        h_t = h.transpose(0, 1)
        out = self.fc2(h_t.transpose(0, 1))
        return x + out


def test_activation_offload_exact_gradients_and_bounded_memory():
    import gc

    from torch.utils.checkpoint import checkpoint

    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        activation_cpu_offload_context,
    )
    from rlinf.scheduler import Worker

    if Worker.torch_platform is None or not Worker.torch_platform.is_available():
        pytest.skip("Accelerator required for device activation offload test")

    device = torch.device(Worker.torch_device_type, 0)
    dim = 1024
    num_layers = 6

    torch.manual_seed(123)
    ref_blocks = nn.ModuleList(
        [_ActivationOffloadToyBlock(dim) for _ in range(num_layers)]
    ).to(device=device, dtype=torch.bfloat16)
    pool_blocks = nn.ModuleList(
        [_ActivationOffloadToyBlock(dim) for _ in range(num_layers)]
    ).to(device=device, dtype=torch.bfloat16)
    pool_blocks.load_state_dict(ref_blocks.state_dict())

    pool = PinnedActivationPool(
        max_pool_bytes=32 * 1024 * 1024,
        slab_bytes=8 * 1024 * 1024,
    )

    # Also verify nn.Linear weight.t() parameter views are skipped by _pack().
    lin = nn.Linear(dim, dim, bias=False).to(device=device, dtype=torch.bfloat16)
    x_small = torch.randn(2, dim, device=device, dtype=torch.bfloat16)
    with activation_cpu_offload_context(
        enabled=True, pin_memory=True, min_bytes=1024 * 1024, pinned_pool=pool
    ):
        _ = lin(x_small).sum()
    assert pool.alloc_hits == 0

    seq_lens = [1024, 1317, 1599, 1877, 1111, 2048, 1433, 1721]
    for seq_len in seq_lens:
        x_ref = torch.randn(
            seq_len, dim, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        x_pool = x_ref.detach().clone().requires_grad_(True)

        h_ref = x_ref
        for blk in ref_blocks:
            h_ref = checkpoint(blk, h_ref, use_reentrant=False)
        loss_ref = h_ref.float().pow(2).mean()
        loss_ref.backward()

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

        Worker.torch_platform.synchronize(device)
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
    assert pool.alloc_fallbacks == 0
    pool.clear()


def test_activation_offload_retain_graph_and_fallback_exactness():
    from torch.utils.checkpoint import checkpoint

    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        activation_cpu_offload_context,
    )
    from rlinf.scheduler import Worker

    if Worker.torch_platform is None or not Worker.torch_platform.is_available():
        pytest.skip("Accelerator required for device activation offload test")

    device = torch.device(Worker.torch_device_type, 0)
    dim = 1024
    pool = PinnedActivationPool(
        max_pool_bytes=4 * 1024 * 1024,
        slab_bytes=4 * 1024 * 1024,
    )
    blocks = nn.ModuleList([_ActivationOffloadToyBlock(dim) for _ in range(4)]).to(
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
    loss.backward(retain_graph=True)
    g1 = x.grad.detach().clone()
    x.grad = None
    loss.backward()
    g2 = x.grad.detach().clone()

    Worker.torch_platform.synchronize(device)
    assert torch.equal(g1, g2)
    assert pool.alloc_hits > 0
    assert pool.alloc_fallbacks > 0
    pool.clear()


def test_activation_offload_post_copy_record_error_syncs_and_releases(monkeypatch):
    from rlinf.hybrid_engines.fsdp.activation_offload import (
        PinnedActivationPool,
        activation_cpu_offload_context,
    )
    from rlinf.scheduler import Worker

    if Worker.torch_platform is None or not Worker.torch_platform.is_available():
        pytest.skip("Accelerator required for device activation offload test")

    real_platform = Worker.torch_platform
    device = torch.device(Worker.torch_device_type, 0)

    class _FailingRecordEvent:
        def record(self, _stream):
            raise RuntimeError("injected event record failure")

    class _FailingRecordPlatform:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_stream(dev):
            return real_platform.current_stream(dev)

        @staticmethod
        def Event():
            return _FailingRecordEvent()

    pool = PinnedActivationPool(
        max_pool_bytes=2 * 1024 * 1024,
        slab_bytes=2 * 1024 * 1024,
    )
    monkeypatch.setattr(Worker, "torch_platform", _FailingRecordPlatform)

    with pytest.raises(RuntimeError, match="injected event record failure"):
        with activation_cpu_offload_context(
            enabled=True, pin_memory=True, min_bytes=0, pinned_pool=pool
        ):
            x = torch.randn(64, 64, device=device, requires_grad=True)
            _ = (x * 2.0) * (x + 1.0)

    # Stream was synchronized and slab lease released without recording a broken event.
    alloc = pool.try_allocate(torch.Size([512, 1024]), torch.float32)
    assert alloc is not None
    assert not alloc[0].pending_events
    pool.release_slab_lease(alloc[0])
    pool.clear()


def test_fsdp2_strategy_wrap_model_delegates_to_model_apply_fsdp2_hook(monkeypatch):
    from rlinf.hybrid_engines.fsdp import FSDPModule
    from rlinf.hybrid_engines.fsdp.strategy import fsdp2 as fsdp2_mod
    from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy

    cfg = OmegaConf.create(
        {
            "fsdp_config": {
                "strategy": "fsdp2",
                "cpu_offload": False,
                "reshard_after_forward": True,
                "mixed_precision": {
                    "param_dtype": None,
                    "reduce_dtype": None,
                },
            }
        }
    )
    strategy = FSDP2Strategy(cfg=cfg, world_size=1)
    sentinel_mesh = object()

    class FakeFSDPModel(torch.nn.Module, FSDPModule):
        def __new__(cls, *args, **kwargs):
            return torch.nn.Module.__new__(cls)

        def __init__(self, return_mode: str):
            super().__init__()
            self.return_mode = return_mode
            self.seen_args = None

        def apply_fsdp2(self, device_mesh, fsdp_config):
            self.seen_args = (device_mesh, fsdp_config)
            if self.return_mode == "fsdp":
                return self
            if self.return_mode == "plain":
                return torch.nn.Linear(2, 2)
            return None

    fallback_calls = []

    def fake_apply_fsdp2(module, **kwargs):
        fallback_calls.append(module)
        return module

    monkeypatch.setattr(fsdp2_mod, "apply_fsdp2_to_model", fake_apply_fsdp2)

    custom = FakeFSDPModel(return_mode="fsdp")
    assert strategy.wrap_model(custom, sentinel_mesh) is custom
    assert custom.seen_args == (sentinel_mesh, cfg.fsdp_config)
    assert fallback_calls == []

    passthrough = FakeFSDPModel(return_mode="none")
    assert strategy.wrap_model(passthrough, sentinel_mesh) is passthrough
    assert passthrough.seen_args == (sentinel_mesh, cfg.fsdp_config)
    assert fallback_calls == [passthrough]

    invalid = FakeFSDPModel(return_mode="plain")
    with pytest.raises(TypeError, match="FSDPModule or None"):
        strategy.wrap_model(invalid, sentinel_mesh)


def _has_test_accelerator() -> bool:
    from rlinf.scheduler import Worker

    return Worker.torch_platform is not None and bool(
        Worker.torch_platform.is_available()
    )


def test_streamed_adamw_load_state_dict_keeps_cpu_fp32_precision_and_numeric_step():
    from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW, build_adamw
    from rlinf.scheduler import Worker

    accel_avail = _has_test_accelerator()
    device = torch.device(Worker.torch_device_type if accel_avail else "cpu")
    p = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16, device=device))
    p_other = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16, device=device))
    opt = build_adamw([p], eps=1e-8, weight_decay=0.01, streamed_adamw=True)
    opt_other = torch.optim.AdamW([p_other], lr=1e-6, fused=False, foreach=True)
    assert isinstance(opt, StreamedAdamW)

    orig_policy = torch.optim.Optimizer._process_value_according_to_param_policy

    # Values with FP32 precision that BF16 truncation would destroy, plus Python int step.
    expected_m = torch.full((16,), 1.0 + 1e-6, dtype=torch.float32)
    expected_v = torch.full((16,), 1e-7, dtype=torch.float32)
    expected_master = torch.full((16,), 2.0 + 1e-6, dtype=torch.float32)
    sd = {
        "state": {
            0: {
                "step": 8,
                "exp_avg": expected_m.clone(),
                "exp_avg_sq": expected_v.clone(),
                "fp32_master_param": expected_master.clone(),
            }
        },
        "param_groups": opt.state_dict()["param_groups"],
    }

    opt.load_state_dict(sd)

    # Global Optimizer policy must never be mutated.
    assert torch.optim.Optimizer._process_value_according_to_param_policy is orig_policy

    # Unrelated optimizer still uses PyTorch's default policy.
    opt_other.load_state_dict(
        {
            "state": {
                0: {
                    "step": torch.tensor(3.0, dtype=torch.float32),
                    "exp_avg": torch.ones(16, dtype=torch.float32),
                    "exp_avg_sq": torch.ones(16, dtype=torch.float32),
                }
            },
            "param_groups": opt_other.state_dict()["param_groups"],
        }
    )
    assert opt_other.state[p_other]["exp_avg"].dtype == torch.bfloat16

    state = opt.state[p]
    assert isinstance(state["step"], torch.Tensor)
    assert state["step"].device.type == "cpu"
    assert state["step"].dtype == torch.float32
    assert float(state["step"].item()) == 8.0

    for key, expected in (
        ("exp_avg", expected_m),
        ("exp_avg_sq", expected_v),
        ("fp32_master_param", expected_master),
    ):
        tensor = state[key]
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.float32
        if accel_avail:
            assert tensor.is_pinned()
        assert torch.equal(tensor, expected)

    p.grad = torch.ones_like(p)
    opt.step()
    assert float(opt.state[p]["step"].item()) == 9.0


def test_streamed_adamw_load_state_dict_normalizes_backend_flags_and_validates_groups():
    from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW
    from rlinf.scheduler import Worker

    accel_avail = _has_test_accelerator()
    device = torch.device(Worker.torch_device_type if accel_avail else "cpu")
    p = torch.nn.Parameter(torch.randn(8, dtype=torch.bfloat16, device=device))
    opt = StreamedAdamW([p], lr=1e-3, eps=1e-8, weight_decay=0.01)

    # Resuming a checkpoint saved by native AdamW with fused=True / foreach=False
    # must normalize execution-backend flags so the subsequent step() succeeds.
    native_opt = torch.optim.AdamW([p], lr=1e-3, fused=False, foreach=False)
    sd = native_opt.state_dict()
    sd["param_groups"][0]["fused"] = True
    sd["param_groups"][0]["foreach"] = False
    sd["state"] = {
        0: {
            "step": torch.tensor(4.0, dtype=torch.float32),
            "exp_avg": torch.zeros(8, dtype=torch.bfloat16, device=device),
            "exp_avg_sq": torch.zeros(8, dtype=torch.bfloat16, device=device),
        }
    }
    opt.load_state_dict(sd)
    assert opt.param_groups[0]["fused"] is False
    assert opt.param_groups[0]["foreach"] is None
    p.grad = torch.ones_like(p)
    opt.step()
    assert float(opt.state[p]["step"].item()) == 5.0

    # Unsupported algorithmic/execution flags must be rejected during load_state_dict
    # without mutating existing optimizer state.
    for flag in ("amsgrad", "capturable", "differentiable"):
        bad_sd = opt.state_dict()
        bad_sd["param_groups"][0][flag] = True
        with pytest.raises(ValueError, match=flag):
            opt.load_state_dict(bad_sd)
        assert float(opt.state[p]["step"].item()) == 5.0


def test_streamed_adamw_load_state_dict_ignores_fp32_master_for_fp32_param():
    from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW
    from rlinf.scheduler import Worker

    accel_avail = _has_test_accelerator()
    device = torch.device(Worker.torch_device_type if accel_avail else "cpu")
    p = torch.nn.Parameter(torch.full((8,), 5.0, dtype=torch.float32, device=device))
    opt = StreamedAdamW([p], lr=1e-3, eps=1e-8, weight_decay=0.0)

    sd = {
        "state": {
            0: {
                "step": torch.tensor(2.0, dtype=torch.float32),
                "exp_avg": torch.zeros(8, dtype=torch.float32),
                "exp_avg_sq": torch.zeros(8, dtype=torch.float32),
                "fp32_master_param": torch.full((8,), 99.0, dtype=torch.float32),
            }
        },
        "param_groups": opt.state_dict()["param_groups"],
    }
    opt.load_state_dict(sd)
    assert "fp32_master_param" not in opt.state[p]

    p.grad = torch.zeros_like(p)
    opt.step()
    torch.testing.assert_close(p.detach(), torch.full_like(p, 5.0), atol=0.0, rtol=0.0)

    # Even if injected manually after load, step() must drop stale fp32_master_param.
    opt.state[p]["fp32_master_param"] = torch.full((8,), 99.0, dtype=torch.float32)
    opt.step()
    assert "fp32_master_param" not in opt.state[p]
    torch.testing.assert_close(p.detach(), torch.full_like(p, 5.0), atol=0.0, rtol=0.0)


def test_streamed_adamw_restore_host_state_handles_missing_step_and_device_bf16():
    from rlinf.hybrid_engines.fsdp.optim import build_adamw
    from rlinf.scheduler import Worker

    accel_avail = _has_test_accelerator()
    device = torch.device(Worker.torch_device_type if accel_avail else "cpu")
    p = torch.nn.Parameter(torch.randn(8, dtype=torch.bfloat16, device=device))
    opt = build_adamw([p], eps=1e-8, weight_decay=0.01, streamed_adamw=True)

    opt.state[p] = {
        "exp_avg": torch.ones(8, device=device, dtype=torch.bfloat16),
        "exp_avg_sq": torch.ones(8, device=device, dtype=torch.bfloat16),
    }

    opt.restore_host_state()

    state = opt.state[p]
    assert isinstance(state["step"], torch.Tensor)
    assert state["step"].device.type == "cpu"
    assert float(state["step"].item()) == 0.0
    for key in ("exp_avg", "exp_avg_sq", "fp32_master_param"):
        assert key in state
        assert state[key].device.type == "cpu"
        assert state[key].dtype == torch.float32
        if accel_avail:
            assert state[key].is_pinned()

    # Stepping with unpinned CPU FP32 state must also pin it when an accelerator exists.
    opt.state[p]["exp_avg"] = torch.ones(8, dtype=torch.float32)
    p.grad = torch.ones_like(p)
    opt.step()
    assert float(opt.state[p]["step"].item()) == 1.0
    if accel_avail:
        assert opt.state[p]["exp_avg"].is_pinned()


def test_streamed_adamw_validation_and_chunk_budget():
    from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW, warmup_optimizer_state

    assert StreamedAdamW.DEFAULT_CHUNK_BYTES == 256 << 20
    p = torch.nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
    for bad_chunk_bytes in (0, -128, True, False):
        with pytest.raises(ValueError, match="chunk_bytes"):
            StreamedAdamW([p], chunk_bytes=bad_chunk_bytes)
    for flag in ("amsgrad", "capturable", "differentiable"):
        with pytest.raises(ValueError, match=flag):
            StreamedAdamW([p], **{flag: True})
        with pytest.raises(ValueError, match=flag):
            StreamedAdamW([{"params": [p], flag: True}])
    with pytest.raises(ValueError, match="multi-tensor"):
        StreamedAdamW([p], fused=True)
    with pytest.raises(ValueError, match="multi-tensor"):
        StreamedAdamW([p], foreach=False)

    # warmup_optimizer_state must preserve StreamedAdamW's pre-initialized host state without stepping.
    opt_warmup = StreamedAdamW([p])
    warmup_optimizer_state(opt_warmup)
    assert float(opt_warmup.state[p]["step"].item()) == 0.0
    assert opt_warmup.state[p]["exp_avg"].device.type == "cpu"

    # Non-contiguous parameters must produce contiguous host master copies.
    p_transposed = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16).t())
    assert not p_transposed.is_contiguous()
    opt_transposed = StreamedAdamW([p_transposed])
    assert opt_transposed.state[p_transposed]["fp32_master_param"].is_contiguous()

    # Empty (0-element) shards must hit the host-state fast path even when pinning is enabled.
    p_empty = torch.nn.Parameter(torch.empty((0,), dtype=torch.bfloat16))
    opt_empty = StreamedAdamW([p_empty])
    orig_exp_avg = opt_empty.state[p_empty]["exp_avg"]
    opt_empty._ensure_param_host_state(p_empty, need_pin=True)
    assert opt_empty.state[p_empty]["exp_avg"] is orig_exp_avg

    # 3 BF16 params, each needing 3 * 32 * 4 = 384 bytes; chunk_bytes=512 must pack 1 per chunk
    # (pre-append flush prevents packing 2 params = 768 bytes into one chunk).
    params = [
        torch.nn.Parameter(torch.randn(32, dtype=torch.bfloat16)) for _ in range(3)
    ]
    opt = StreamedAdamW(params, chunk_bytes=512)
    assert opt.chunk_bytes == 512
    chunks = opt._partition_chunks(params)
    assert [len(c) for c in chunks] == [1, 1, 1]
    p_extra = torch.nn.Parameter(torch.randn(4, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="capturable"):
        opt.add_param_group({"params": [p_extra], "capturable": True})
    with pytest.raises(ValueError, match="differentiable"):
        opt.add_param_group({"params": [p_extra], "differentiable": True})


def test_streamed_adamw_step_accel_synchronizes_streams_on_exception(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import MagicMock, call

    from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW
    from rlinf.scheduler import Worker

    params = [
        torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16)) for _ in range(3)
    ]
    for p in params:
        p.grad = torch.ones_like(p)

    opt = StreamedAdamW(params, chunk_bytes=256)
    fake_h2d = MagicMock()
    fake_d2h = MagicMock()
    fake_platform = MagicMock()
    fake_platform.Stream.side_effect = [fake_h2d, fake_d2h]
    fake_platform.stream.side_effect = lambda _stream: nullcontext()
    fake_platform.current_stream.return_value = MagicMock()
    fake_platform.Event.side_effect = lambda: MagicMock()
    monkeypatch.setattr(Worker, "torch_platform", fake_platform)

    calls = 0

    def _failing_multi_tensor_adam(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated OOM during update")

    with (
        pytest.raises(RuntimeError, match="simulated OOM"),
        torch.no_grad(),
    ):
        opt._step_accel_group(opt.param_groups[0], params, _failing_multi_tensor_adam)

    assert calls == 2
    assert fake_platform.Stream.call_args_list == [
        call(device=params[0].device),
        call(device=params[0].device),
    ]
    fake_h2d.synchronize.assert_called_once()
    fake_d2h.synchronize.assert_called_once()


def test_streamed_adamw_oversized_chunk_does_not_inflate_staging_slots(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW
    from rlinf.scheduler import Worker

    # 4 normal BF16 params (192 B each <= 256 B) + 1 oversized BF16 param (1536 B > 256 B).
    params = [
        torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16)) for _ in range(4)
    ] + [torch.nn.Parameter(torch.randn(128, dtype=torch.bfloat16))]
    for p in params:
        p.grad = torch.ones_like(p)

    opt = StreamedAdamW(params, chunk_bytes=256)
    fake_platform = MagicMock()
    fake_platform.Stream.side_effect = lambda device=None: MagicMock()
    fake_platform.stream.side_effect = lambda _stream: nullcontext()
    fake_platform.current_stream.return_value = MagicMock()
    fake_platform.Event.side_effect = lambda: MagicMock()
    monkeypatch.setattr(Worker, "torch_platform", fake_platform)

    orig_empty = torch.empty
    staging_lengths: list[int] = []

    def _spy_empty(*args, **kwargs):
        if (
            len(args) == 1
            and isinstance(args[0], int)
            and kwargs.get("dtype") == torch.float32
        ):
            staging_lengths.append(args[0])
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _spy_empty)

    with torch.no_grad():
        opt._step_accel_group(
            opt.param_groups[0], params, lambda *_args, **_kwargs: None
        )

    # Normal chunks allocate 3 slots of 48 floats (192 B); oversized param allocates 1 slot of 384 floats (1536 B).
    assert staging_lengths == [48, 48, 48, 384]


def test_streamed_adamw_step_cpu_fallback_late_trainable_and_scheduler():
    import warnings

    from rlinf.hybrid_engines.fsdp.optim import build_adamw

    torch.manual_seed(0)
    p_bf16 = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p_fp32 = torch.nn.Parameter(torch.randn(12, dtype=torch.float32))
    # Frozen at init, unfrozen before step() to verify lazy host-state init.
    p_late = torch.nn.Parameter(
        torch.randn(8, dtype=torch.bfloat16), requires_grad=False
    )
    ref_bf16 = torch.nn.Parameter(p_bf16.detach().float().clone())
    ref_fp32 = torch.nn.Parameter(p_fp32.detach().clone())
    ref_late = torch.nn.Parameter(p_late.detach().float().clone())

    opt = build_adamw(
        [{"params": [p_bf16, p_fp32, p_late], "lr": 1e-3, "betas": (0.9, 0.999)}],
        eps=1e-8,
        weight_decay=0.01,
        streamed_adamw=True,
    )
    assert p_late not in opt.state
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: 1.0)
    ref_opt = torch.optim.AdamW(
        [{"params": [ref_bf16, ref_fp32, ref_late], "lr": 1e-3, "betas": (0.9, 0.999)}],
        eps=1e-8,
        weight_decay=0.01,
        fused=False,
        foreach=True,
    )

    p_late.requires_grad_(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            g_bf16 = torch.randn(16, dtype=torch.bfloat16)
            g_fp32 = torch.randn(12, dtype=torch.float32)
            g_late = torch.randn(8, dtype=torch.bfloat16)
            p_bf16.grad = g_bf16.clone()
            p_fp32.grad = g_fp32.clone()
            p_late.grad = g_late.clone()
            ref_bf16.grad = g_bf16.float().clone()
            ref_fp32.grad = g_fp32.clone()
            ref_late.grad = g_late.float().clone()

            opt.step()
            scheduler.step()
            ref_opt.step()

    assert not any("lr_scheduler.step()" in str(w.message) for w in caught)
    torch.testing.assert_close(
        opt.state[p_bf16]["fp32_master_param"], ref_bf16.detach(), atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        p_bf16.detach(), ref_bf16.detach().to(torch.bfloat16), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        opt.state[p_late]["fp32_master_param"], ref_late.detach(), atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(p_fp32.detach(), ref_fp32.detach(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        opt.state[p_bf16]["exp_avg"],
        ref_opt.state[ref_bf16]["exp_avg"],
        atol=1e-6,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        opt.state[p_bf16]["exp_avg_sq"],
        ref_opt.state[ref_bf16]["exp_avg_sq"],
        atol=1e-6,
        rtol=1e-5,
    )
    assert float(opt.state[p_bf16]["step"].item()) == 3.0


def test_streamed_adamw_step_accel_multi_chunk_matches_fp32_adamw():
    from rlinf.hybrid_engines.fsdp.optim import build_adamw
    from rlinf.scheduler import Worker

    if not _has_test_accelerator():
        pytest.skip("Accelerator required to test _step_accel_group multi-chunk path")

    device = torch.device(Worker.torch_device_type)
    torch.manual_seed(42)
    # 5 normal chunks (<= 512 B, > SLOTS=3) + 1 oversized chunk (768 B > 512 B).
    params = (
        [
            torch.nn.Parameter(torch.randn(32, dtype=torch.bfloat16, device=device))
            for _ in range(4)
        ]
        + [torch.nn.Parameter(torch.randn(32, dtype=torch.float32, device=device))]
        + [torch.nn.Parameter(torch.randn(64, dtype=torch.bfloat16, device=device))]
    )
    ref_params = [torch.nn.Parameter(p.detach().float().clone()) for p in params]

    opt = build_adamw(
        [{"params": params, "lr": 5e-4, "betas": (0.9, 0.95)}],
        eps=1e-8,
        weight_decay=0.02,
        streamed_adamw=True,
        streamed_adamw_chunk_bytes=512,
    )
    assert len(opt._partition_chunks(params)) > opt.STAGING_SLOTS

    ref_opt = torch.optim.AdamW(
        [{"params": ref_params, "lr": 5e-4, "betas": (0.9, 0.95)}],
        eps=1e-8,
        weight_decay=0.02,
        fused=False,
        foreach=True,
    )

    for _ in range(3):
        for p, rp in zip(params, ref_params, strict=True):
            g = torch.randn_like(p)
            p.grad = g.clone()
            rp.grad = g.float().clone()
        opt.step()
        ref_opt.step()

    for p, rp in zip(params, ref_params, strict=True):
        if p.dtype == torch.bfloat16:
            torch.testing.assert_close(
                opt.state[p]["fp32_master_param"],
                rp.detach().cpu(),
                atol=1e-5,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                p.detach(), rp.detach().to(torch.bfloat16), atol=0.0, rtol=0.0
            )
        else:
            torch.testing.assert_close(p.detach(), rp.detach(), atol=1e-5, rtol=1e-5)
        assert opt.state[p]["exp_avg"].device.type == "cpu"
        assert opt.state[p]["exp_avg"].is_pinned()
        torch.testing.assert_close(
            opt.state[p]["exp_avg"],
            ref_opt.state[rp]["exp_avg"].cpu(),
            atol=1e-5,
            rtol=1e-5,
        )


def test_streamed_adamw_step_mixed_cpu_and_accel_param_group():
    from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW
    from rlinf.scheduler import Worker

    if not _has_test_accelerator():
        pytest.skip("Accelerator required to test mixed CPU/accelerator param groups")

    device = torch.device(Worker.torch_device_type)
    torch.manual_seed(7)
    for accel_first in (True, False):
        p_accel = torch.nn.Parameter(
            torch.randn(16, dtype=torch.bfloat16, device=device)
        )
        p_cpu = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
        ref_accel = torch.nn.Parameter(p_accel.detach().float().clone())
        ref_cpu = torch.nn.Parameter(p_cpu.detach().float().clone())

        group_params = [p_accel, p_cpu] if accel_first else [p_cpu, p_accel]
        opt = StreamedAdamW(
            group_params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
        )
        ref_accel_opt = torch.optim.AdamW(
            [ref_accel], lr=1e-3, eps=1e-8, weight_decay=0.01, fused=False, foreach=True
        )
        ref_cpu_opt = torch.optim.AdamW(
            [ref_cpu], lr=1e-3, eps=1e-8, weight_decay=0.01, fused=False, foreach=True
        )

        g_accel = torch.randn_like(p_accel)
        g_cpu = torch.randn_like(p_cpu)
        p_accel.grad = g_accel.clone()
        p_cpu.grad = g_cpu.clone()
        ref_accel.grad = g_accel.float().clone()
        ref_cpu.grad = g_cpu.float().clone()

        opt.step()
        ref_accel_opt.step()
        ref_cpu_opt.step()

        torch.testing.assert_close(
            opt.state[p_accel]["fp32_master_param"],
            ref_accel.detach().cpu(),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            opt.state[p_cpu]["fp32_master_param"],
            ref_cpu.detach(),
            atol=1e-5,
            rtol=1e-5,
        )


def test_fsdp_model_manager_load_checkpoint_preserves_streamed_adamw(monkeypatch):
    from unittest.mock import MagicMock

    pytest.importorskip("transformers")
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.optim import build_adamw
    from rlinf.scheduler import Worker

    accel_avail = _has_test_accelerator()
    device = torch.device(Worker.torch_device_type if accel_avail else "cpu")
    p = torch.nn.Parameter(torch.randn(8, dtype=torch.bfloat16, device=device))
    opt = build_adamw([p], eps=1e-8, weight_decay=0.01, streamed_adamw=True)

    mgr = FSDPModelManager.__new__(FSDPModelManager)
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr.model = torch.nn.Module()
    mgr.optimizer = opt
    mgr._checkpoint_task = FSDPCheckpointTask()
    mgr.lr_scheduler = MagicMock()
    mgr.ema = None

    fake_platform = MagicMock()
    fake_platform.is_available.return_value = True
    monkeypatch.setattr(Worker, "torch_platform", fake_platform)
    if not accel_avail:
        monkeypatch.setattr(type(opt), "_has_accelerator", staticmethod(lambda: False))

    expected_m = torch.full((8,), 1.0 + 1e-6, dtype=torch.float32)
    sd = {
        "state": {
            0: {
                "step": torch.tensor(8.0, dtype=torch.float32),
                "exp_avg": expected_m.clone(),
                "exp_avg_sq": torch.full((8,), 2e-6, dtype=torch.float32),
                "fp32_master_param": torch.full((8,), 3.0 + 1e-6, dtype=torch.float32),
            }
        },
        "param_groups": opt.state_dict()["param_groups"],
    }

    mgr._strategy = MagicMock()
    mgr._strategy.load_checkpoint.side_effect = lambda m, o, s, path: o.load_state_dict(
        sd
    )

    mgr.load_checkpoint("/tmp/fake_ckpt")

    assert opt.state[p]["exp_avg"].device.type == "cpu"
    assert opt.state[p]["exp_avg"].dtype == torch.float32
    assert torch.equal(opt.state[p]["exp_avg"], expected_m)
    fake_platform.empty_cache.assert_called_once()


def test_fsdp_model_manager_streamed_adamw_ema_and_critic_warmup():
    from unittest.mock import MagicMock

    pytest.importorskip("transformers")
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.optim import StreamedAdamW, build_adamw

    model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    opt = build_adamw(
        [{"params": list(model.parameters()), "lr": 1e-3, "betas": (0.9, 0.999)}],
        eps=1e-8,
        weight_decay=0.0,
        streamed_adamw=True,
    )
    for p in model.parameters():
        p.grad = torch.ones_like(p)

    mgr = FSDPModelManager.__new__(FSDPModelManager)
    mgr._cfg = OmegaConf.create(
        {
            "optim": {
                "lr": 1e-3,
                "value_lr": 1e-3,
                "adam_beta1": 0.9,
                "adam_beta2": 0.999,
                "adam_eps": 1e-8,
                "weight_decay": 0.0,
                "streamed_adamw": True,
                "lr_scheduler": "constant",
                "total_training_steps": 10,
            },
            "fsdp_config": {
                "sharding_strategy": "full_shard",
                "grad_scaler": {"enabled": False},
            },
        }
    )
    mgr._logger = MagicMock()
    mgr.model = model
    mgr.optimizer = opt
    mgr.store_requires_grad_param_name = []
    mgr.optimizer_steps = 0
    mgr.critic_warmup_steps = 1
    mgr._checkpoint_task = FSDPCheckpointTask()
    mgr.ema = MagicMock()
    mgr._strategy = MagicMock()
    mgr._strategy.clip_grad_norm_.return_value = 0.5
    mgr.grad_scaler = torch.amp.GradScaler(enabled=False)

    mgr.optimizer_step()

    # Step and EMA must both run through the standard grad_scaler -> StreamedAdamW.step() path.
    assert float(opt.state[model.weight]["step"].item()) == 1.0
    mgr.ema.update.assert_called_once_with(model)
    # Finishing critic_warmup_steps must rebuild a fresh StreamedAdamW optimizer.
    assert mgr.critic_warmup_steps == 0
    assert mgr.optimizer is not opt
    assert isinstance(mgr.optimizer, StreamedAdamW)


def test_fsdp_streamed_adamw_rejects_conflicting_configs():
    from rlinf.config import validate_fsdp_cfg
    from rlinf.hybrid_engines.fsdp.optim import build_adamw

    def _make_cfg(
        *,
        strategy: str = "fsdp2",
        use_orig_params: bool = False,
        grad_scaler_enabled: bool = False,
        extra_optim: dict | None = None,
    ):
        return OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "precision": "bf16"},
                "optim": {
                    "lr": 1e-3,
                    "adam_beta1": 0.9,
                    "adam_beta2": 0.999,
                    "streamed_adamw": True,
                    **(extra_optim or {}),
                },
                "fsdp_config": {
                    "strategy": strategy,
                    "sharding_strategy": "full_shard",
                    "use_orig_params": use_orig_params,
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                    },
                    "amp_autocast": {"enabled": False, "precision": "bf16"},
                    "grad_scaler": {"enabled": grad_scaler_enabled},
                },
            }
        )

    for extra_optim, grad_scaler_enabled in (
        ({"use_fp32_master_params": True}, False),
        ({"use_fp32_master_params": False}, True),
        ({"optimizer": "muon"}, False),
    ):
        cfg = _make_cfg(
            grad_scaler_enabled=grad_scaler_enabled, extra_optim=extra_optim
        )
        with pytest.raises(ValueError, match="streamed_adamw"):
            validate_fsdp_cfg(cfg)

    # FSDP1 requires use_orig_params=True so DCP save_checkpoint does not crash on pinned host state.
    with pytest.raises(ValueError, match="use_orig_params"):
        validate_fsdp_cfg(_make_cfg(strategy="fsdp", use_orig_params=False))
    validate_fsdp_cfg(_make_cfg(strategy="fsdp", use_orig_params=True))
    validate_fsdp_cfg(_make_cfg(strategy="fsdp2", use_orig_params=False))

    # Boolean and non-positive chunk_bytes must be rejected in config validation.
    for bad_chunk_bytes in (0, -1, True, False):
        with pytest.raises(ValueError, match="streamed_adamw_chunk_bytes"):
            validate_fsdp_cfg(
                _make_cfg(extra_optim={"streamed_adamw_chunk_bytes": bad_chunk_bytes})
            )

    # Direct build_adamw callers still reject conflicting master-weight flags.
    param = torch.nn.Parameter(torch.randn(4, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="streamed_adamw"):
        build_adamw(
            [param],
            eps=1e-8,
            weight_decay=0.01,
            use_fp32_master_params=True,
            streamed_adamw=True,
        )


_FSDP_CORE_METRIC_KEYS = (
    "actor/final_loss",
    "actor/policy_loss",
    "actor/policy_loss_abs",
    "actor/kl_loss",
    "actor/entropy_loss",
    "actor/ratio",
    "actor/ratio_abs",
    "actor/approx_kl",
    "actor/clip_fraction",
)


@contextmanager
def _cpu_gloo_pg(tmp_path, name: str, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(Worker, "torch_device_type", "cpu")
        monkeypatch.setattr(Worker, "torch_platform", torch.cpu)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / name}", rank=0, world_size=1
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


def _assert_fsdp_parity(
    actual_m, expected_m, actual_g, expected_g, keys, *, scale: float = 1.0
):
    for key in keys:
        torch.testing.assert_close(
            actual_m[key], expected_m[key] * scale, atol=1e-5, rtol=1e-5
        )
    for g_act, g_exp in zip(actual_g, expected_g, strict=True):
        torch.testing.assert_close(g_act, g_exp * scale, atol=1e-5, rtol=1e-5)


def _finalize_fsdp_actor(
    actor,
    state_dict: dict,
    *,
    aggregation: str,
    calculate_entropy: bool,
    kl_beta: float,
    wrap_ddp: bool,
    algo_cfg_for_agg: dict,
    default_norm_constant: int | None = None,
):
    from torch.nn.parallel import DistributedDataParallel

    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
    from rlinf.utils.utils import get_loss_agg_func

    actor._timer_metrics, actor._accelerator_type = {}, None
    actor.model.load_state_dict(state_dict)
    if wrap_ddp:
        actor.model = DistributedDataParallel(actor.model)
    actor.task_type = "reasoning"
    actor.calculate_entropy = actor.calculate_entropy_loss = calculate_entropy
    actor.kl_beta, actor.kl_penalty_type = kl_beta, "low_var_kl"
    actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
    actor._strategy = FSDPStrategy(
        OmegaConf.create({"fsdp_config": {"enable_gradient_accumulation": wrap_ddp}}),
        1,
    )
    actor.loss_agg_func = get_loss_agg_func(
        aggregation,
        algorithm_cfg=algo_cfg_for_agg,
        default_norm_constant=default_norm_constant,
    )
    actor.optimizer = torch.optim.SGD(actor.model.parameters(), lr=0.0)
    actor.lr_sched_sync_with_optim = False
    captured_grads = []

    def _capture_step():
        captured_grads.extend(p.grad.detach().clone() for p in actor.model.parameters())
        return 0.0, [0.0]

    actor.optimizer_step = _capture_step
    return actor, captured_grads


def _make_ma_fsdp_actor(
    dynamic: bool,
    state_dict: dict,
    *,
    mbs: int = 1,
    aggregation: str = "token-mean",
    use_valid_token_scale: bool = False,
    loss_scales: list[str] | None = None,
    pack_traj: bool = True,
    calculate_entropy: bool = True,
    kl_beta: float = 0.1,
    max_tokens_per_mbs: int = 18,
    wrap_ddp: bool = False,
):
    from rlinf.algorithms.registry import get_loss_scales

    actor = _multi_turn_actor(dynamic)
    actor.micro_batch_size, actor.max_tokens_per_mbs = mbs, max_tokens_per_mbs
    actor.cfg.actor.pack_traj = actor.pack_traj = pack_traj
    scales = list(loss_scales or ())
    actor.loss_scale_fns = get_loss_scales(scales)
    actor.cfg.algorithm.update(
        {
            "ratio_clip_eps": 0.2,
            "loss_type": "actor",
            "loss_agg_func": aggregation,
            "entropy_bonus": 0.03 if calculate_entropy else 0.0,
            "use_valid_token_scale": use_valid_token_scale,
            "loss_scales": scales,
        }
    )
    return _finalize_fsdp_actor(
        actor,
        state_dict,
        aggregation=aggregation,
        calculate_entropy=calculate_entropy,
        kl_beta=kl_beta,
        wrap_ddp=wrap_ddp,
        algo_cfg_for_agg={"loss_agg_norm_constant": 16.0},
    )


def _seed_ma_fsdp_batch(
    raw: dict,
    base_actor,
    *,
    adv_vals: list[float],
    row_shifts: list[float],
    ref_shifts: list[float] | None = None,
    apply_scales: bool = False,
    strip_extra: bool = True,
    rollout_gap: bool = False,
):
    from rlinf.algorithms.loss_scales import agent_scale, group_scale, turn_scale

    raw["advantages"] = [m.float() * v for m, v in zip(raw["response_mask"], adv_vals)]
    raw["loss_scales"] = [m.float() for m in raw["response_mask"]]
    if apply_scales:
        raw["extra:idx_to_sub_traj"] = torch.tensor([0, 0, 0, 1])
        ctx = {
            "folding_scale": [],
            "enable_scale_of_group": False,
            "actor_global_batch_size": 2,
            "data_parallel_world_size": 1,
        }
        for fn in (group_scale, agent_scale, turn_scale):
            raw = fn(ctx, raw)
    if strip_extra:
        for k in [k for k in raw if k == "idx_to_traj" or k.startswith("extra:")]:
            raw.pop(k)
    with torch.no_grad():
        old = base_actor.forward_batch(raw)
    raw["recomputed_logprobs"] = [r + s for r, s in zip(old, row_shifts)]
    raw["rollout_logprobs"] = [
        r + s + (0.10 + 0.05 * i if rollout_gap else 0.0)
        for i, (r, s) in enumerate(zip(old, row_shifts))
    ]
    if ref_shifts is not None:
        raw["ref_logprobs"] = [r - s for r, s in zip(old, ref_shifts)]
    return raw


def _build_folded_ma_fsdp_batch(base_actor):
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    folded = DynamicRolloutResult(
        num_sequence=3,
        group_size=2,
        idx_to_traj=[0, 0, 1],
        input_ids=[
            [1, 2, 3, 4],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            [2, 3, 4, 5],
        ],
        prompt_lengths=[2, 6, 2],
        response_lengths=[2, 6, 2],
        is_end=[False, True, True],
        rewards=[1.0, 1.0, 0.0],
    ).to_actor_batch()
    return _seed_ma_fsdp_batch(
        folded,
        base_actor,
        adv_vals=[1.0, 1.0, -0.8],
        row_shifts=[-0.35, 0.05, 0.08],
        strip_extra=False,
    )


@pytest.mark.parametrize(
    "aggregation",
    [
        "token-mean",
        "seq-mean-token-mean",
        "seq-mean-token-sum",
        "seq-mean-token-sum-norm",
    ],
)
def test_ma_fsdp_dynamic_batch_training_step_matches_mbs1(
    tmp_path, monkeypatch, aggregation
):
    base_actor = _multi_turn_actor(False)
    base_state = copy.deepcopy(base_actor.model.state_dict())
    # _multi_turn_batch() (lengths 1, 5, 9, 14) packs into 2 uneven MBs.
    raw = _seed_ma_fsdp_batch(
        _multi_turn_batch(),
        base_actor,
        adv_vals=[0.0, 0.8, -0.5, -0.5],
        row_shifts=[0.0, -0.35, 0.04, -0.12],
        ref_shifts=[0.0, 0.12, 0.06, 0.15],
        apply_scales=True,
    )
    scales = ["group_level", "agent_level", "turn_level"]
    with _cpu_gloo_pg(tmp_path, "ma_dyn_pg", monkeypatch):
        ref_actor, ref_grads = _make_ma_fsdp_actor(
            False, base_state, aggregation=aggregation, loss_scales=scales
        )
        mbs2_actor, mbs2_grads = _make_ma_fsdp_actor(
            False, base_state, mbs=2, aggregation=aggregation, loss_scales=scales
        )
        dyn_actor, dyn_grads = _make_ma_fsdp_actor(
            True, base_state, aggregation=aggregation, loss_scales=scales
        )
        ref_m = ref_actor.training_step(copy.deepcopy(raw))
        mbs2_m = mbs2_actor.training_step(copy.deepcopy(raw))
        dyn_m = dyn_actor.training_step(copy.deepcopy(raw))
        assert ref_actor.gradient_accumulation == 4
        assert mbs2_actor.gradient_accumulation == 2
        assert dyn_actor.gradient_accumulation == 2
        assert dyn_m["actor/clip_fraction"] == pytest.approx(2.0 / 16.0, abs=1e-5)
        _assert_fsdp_parity(
            mbs2_m, ref_m, mbs2_grads, ref_grads, _FSDP_CORE_METRIC_KEYS
        )
        _assert_fsdp_parity(dyn_m, ref_m, dyn_grads, ref_grads, _FSDP_CORE_METRIC_KEYS)


def test_ma_fsdp_use_valid_token_scale_dynamic_batch(tmp_path, monkeypatch):
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult

    base_actor = _multi_turn_actor(False)
    base_state = copy.deepcopy(base_actor.model.state_dict())
    raw = _seed_ma_fsdp_batch(
        _multi_turn_batch(),
        base_actor,
        adv_vals=[0.0, 1.0, -0.5, -1.0],
        row_shifts=[0.0, -0.35, 0.04, -0.12],
        ref_shifts=[0.0, 0.12, 0.06, 0.15],
    )

    with _cpu_gloo_pg(tmp_path, "ma_vts_pg", monkeypatch):

        def _run(dynamic: bool, batch_data: dict, **kw):
            actor, grads = _make_ma_fsdp_actor(dynamic, base_state, **kw)
            return (
                actor.training_step(copy.deepcopy(batch_data)),
                grads,
                actor.gradient_accumulation,
            )

        ref_m, ref_grads, ref_ga = _run(False, raw, use_valid_token_scale=True)
        dyn_vts_m, dyn_vts_g, vts_ga = _run(True, raw, use_valid_token_scale=True)
        # Without loss_scales and pack_traj, token-mean uses exact token-mean.
        dyn_tok_m, dyn_tok_g, tok_ga = _run(True, raw, loss_scales=[], pack_traj=False)
        row_m, _, _ = _run(True, raw, loss_scales=["group_level"])

        assert ref_ga == 4 and vts_ga == tok_ga == 2
        assert dyn_vts_m["actor/clip_fraction"] == pytest.approx(2.0 / 16.0, abs=1e-5)
        for dyn_m, dyn_g in ((dyn_vts_m, dyn_vts_g), (dyn_tok_m, dyn_tok_g)):
            _assert_fsdp_parity(dyn_m, ref_m, dyn_g, ref_grads, _FSDP_CORE_METRIC_KEYS)
        assert abs(dyn_vts_m["actor/final_loss"] - row_m["actor/final_loss"]) > 1e-2

        # With pack_traj=True and empty loss_scales, pack_traj_batch weights cancel
        # only under packed_row_sum (matching mbs=1).
        packed = DynamicRolloutResult.pack_traj_batch(
            {"folding_scale": [], "enable_scale_of_group": False},
            _build_folded_ma_fsdp_batch(base_actor),
        )
        for k in [k for k in packed if k == "idx_to_traj" or k.startswith("extra:")]:
            packed.pop(k)
        assert len(packed["input_ids"]) == 2
        kw = {
            "loss_scales": [],
            "pack_traj": True,
            "calculate_entropy": False,
            "kl_beta": 0.0,
        }
        ref_pm, ref_pg, _ = _run(False, packed, **kw)
        dyn_pm, dyn_pg, p_ga = _run(True, packed, **kw)
        assert p_ga == 1
        _assert_fsdp_parity(dyn_pm, ref_pm, dyn_pg, ref_pg, ("actor/final_loss",))


def test_ma_fsdp_run_training_pack_traj_valid_token_scale_reset(tmp_path, monkeypatch):
    from types import SimpleNamespace

    base_actor = _multi_turn_actor(False)
    base_state = copy.deepcopy(base_actor.model.state_dict())
    folded = _build_folded_ma_fsdp_batch(base_actor)

    with _cpu_gloo_pg(tmp_path, "ma_rt_pg", monkeypatch):

        def _run(pack_traj: bool, loss_scales: list[str]):
            actor, grads = _make_ma_fsdp_actor(
                True,
                base_state,
                use_valid_token_scale=True,
                loss_scales=loss_scales,
                pack_traj=pack_traj,
                calculate_entropy=False,
                kl_beta=0.0,
            )
            actor.cfg.data = OmegaConf.create({"rollout_batch_size": 1})
            actor.cfg.actor.update({"micro_batch_size": 1, "seed": 0})
            actor.cfg.algorithm.update(
                {
                    "group_size": 2,
                    "n_minibatches": 1,
                    "normalize_advantages": False,
                    "shuffle_rollout": False,
                }
            )
            actor.lr_scheduler = SimpleNamespace(step=lambda: None)
            actor.worker_timer = lambda *a, **kw: nullcontext()

            def _noop(*a, **kw):
                return None

            actor._load_weight_and_optimizer = _noop
            actor.get_rollout_metrics_group = _noop
            actor.get_step_batch = lambda ch: (copy.deepcopy(folded), [])
            seen_scales = []
            orig_step = actor.training_step

            def _capture(batch):
                seen_scales.extend(row.clone() for row in batch["loss_scales"])
                return orig_step(batch)

            actor.training_step = _capture
            _, metrics_list = actor.run_training(input_channel=None)
            return metrics_list[0], grads, seen_scales

        unpacked_m, unpacked_g, _ = _run(False, [])
        packed_m, packed_g, packed_scales = _run(True, [])

        # Post-pack reset makes pack_traj=True match pack_traj=False under VTS.
        expected_masks = [
            torch.tensor([0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.float32),
            torch.tensor([0, 0, 1, 1], dtype=torch.float32),
        ]
        for scale_row, mask_row in zip(packed_scales, expected_masks, strict=True):
            torch.testing.assert_close(scale_row, mask_row)
        _assert_fsdp_parity(
            packed_m, unpacked_m, packed_g, unpacked_g, ("actor/final_loss",)
        )
        with pytest.raises(ValueError, match="loss_scales"):
            _run(True, ["group_level"])


def _make_single_turn_fsdp_actor(
    dynamic: bool,
    mbs: int,
    aggregation: str,
    valid_token_scale: bool,
    state_dict: dict,
    *,
    max_tokens_per_mbs: int = 20,
    calculate_entropy: bool = True,
    entropy_bonus: float = 0.05,
    kl_beta: float = 0.05,
    log_logprob_diagnostics: bool = False,
    wrap_ddp: bool = False,
):
    from types import SimpleNamespace

    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    actor = object.__new__(FSDPActor)
    actor.torch_platform = torch.cpu
    actor.enable_dynamic_batch_size, actor.variable_seq_lengths = dynamic, False
    actor.max_tokens_per_mbs, actor.micro_batch_size = max_tokens_per_mbs, mbs
    actor.response_len = 6
    actor.tokenizer = SimpleNamespace(eos_token_id=0)
    actor.amp_context, actor.entropy_op_type = nullcontext(), "torch"
    actor.cfg = OmegaConf.create(
        {
            "algorithm": {
                "sampling_params": {"temperature": 0.8},
                "ratio_clip_eps": 0.2,
                "loss_type": "actor",
                "loss_agg_func": aggregation,
                "entropy_bonus": entropy_bonus if calculate_entropy else 0.0,
                "use_valid_token_scale": valid_token_scale,
                "log_logprob_diagnostics": log_logprob_diagnostics,
            },
            "actor": {"model": {"encoder_seq_length": 12}},
            "data": {"max_prompt_length": 6},
            "runner": {"seq_length": 12},
        }
    )
    torch.manual_seed(42)
    actor.model = _CausalLanguageModel()
    actor.model.train()
    return _finalize_fsdp_actor(
        actor,
        state_dict,
        aggregation=aggregation,
        calculate_entropy=calculate_entropy,
        kl_beta=kl_beta,
        wrap_ddp=wrap_ddp,
        algo_cfg_for_agg=actor.cfg.algorithm,
        default_norm_constant=actor.response_len,
    )


def _build_single_turn_fsdp_batch(
    attn_lens: list[int],
    resp_lens: list[int],
    adv_vals: list[float],
    row_shifts: list[float],
    ref_shifts: list[float],
    base_state: dict,
):
    n = len(attn_lens)
    input_ids = torch.zeros((n, 12), dtype=torch.long)
    attention_mask = torch.zeros((n, 12), dtype=torch.bool)
    response_mask = torch.zeros((n, 12), dtype=torch.bool)
    for i, (alen, rlen) in enumerate(zip(attn_lens, resp_lens)):
        start = 6 - (alen - rlen)
        input_ids[i, start : 6 + rlen] = (torch.arange(alen) + i) % 29 + 1
        attention_mask[i, start : 6 + rlen] = True
        response_mask[i, 6 : 6 + rlen] = True
    position_ids = torch.cumsum(attention_mask.long(), dim=-1) - 1
    position_ids.masked_fill_(~attention_mask, 0)
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "response_mask": response_mask,
        "advantages": response_mask[:, -6:].float() * torch.tensor(adv_vals)[:, None],
        "prompt_lengths": torch.tensor([a - r for a, r in zip(attn_lens, resp_lens)]),
        "response_lengths": torch.tensor(resp_lens),
    }
    seed_actor, _ = _make_single_turn_fsdp_actor(
        False, n, "token-mean", False, base_state, calculate_entropy=False
    )
    with torch.no_grad():
        old_lp = seed_actor.forward_batch(batch, False)
    shift_col = torch.tensor(row_shifts, dtype=old_lp.dtype)[:, None]
    gap = torch.tensor([0.10 + 0.05 * i for i in range(n)], dtype=old_lp.dtype)[:, None]
    batch.update(
        {
            "recomputed_logprobs": old_lp + shift_col,
            "rollout_logprobs": old_lp + shift_col + gap,
            "ref_logprobs": old_lp
            - torch.tensor(ref_shifts, dtype=old_lp.dtype)[:, None],
        }
    )
    return batch


def _default_st_fsdp_case():
    torch.manual_seed(42)
    base_state = copy.deepcopy(_CausalLanguageModel().state_dict())
    # Uneven response lengths (1, 1, 2, 6): rows 0, 1 clip (2/10 = 0.2).
    batch = _build_single_turn_fsdp_batch(
        [4, 7, 8, 12],
        [1, 1, 2, 6],
        [1.0, -0.8, 0.4, -1.0],
        [-0.35, 0.35, 0.05, -0.10],
        [0.12, 0.06, 0.10, 0.08],
        base_state,
    )
    return base_state, batch


@pytest.mark.parametrize(
    ("aggregation", "micro_batch_size", "use_valid_token_scale"),
    [
        ("seq-mean-token-mean", 1, False),
        ("token-mean", 1, True),
        ("token-mean", 1, False),
        ("token-mean", 2, False),
    ],
)
def test_fsdp_actor_dynamic_batch_normalization(
    tmp_path, monkeypatch, aggregation, micro_batch_size, use_valid_token_scale
):
    base_state, batch = _default_st_fsdp_case()
    with _cpu_gloo_pg(tmp_path, "st_dyn_pg", monkeypatch):
        # Static mbs=1 matches dynamic batching across all aggregators (orthogonal).
        ref_actor, ref_grads = _make_single_turn_fsdp_actor(
            False, 1, aggregation, use_valid_token_scale, base_state
        )
        dyn_actor, dyn_grads = _make_single_turn_fsdp_actor(
            True, micro_batch_size, aggregation, use_valid_token_scale, base_state
        )
        ref_m = ref_actor.training_step(copy.deepcopy(batch))
        dyn_m = dyn_actor.training_step(copy.deepcopy(batch))
        assert dyn_actor.gradient_accumulation < 4
        assert dyn_m["actor/clip_fraction"] == pytest.approx(0.2, abs=1e-5)
        assert ref_m["actor/rollout_train_kl"] > 0.0
        st_keys = (*_FSDP_CORE_METRIC_KEYS, "actor/rollout_train_kl")
        _assert_fsdp_parity(dyn_m, ref_m, dyn_grads, ref_grads, st_keys)
        if (
            aggregation == "token-mean"
            and micro_batch_size == 1
            and not use_valid_token_scale
        ):
            full_actor, full_grads = _make_single_turn_fsdp_actor(
                False, 4, aggregation, False, base_state
            )
            full_m = full_actor.training_step(copy.deepcopy(batch))
            _assert_fsdp_parity(ref_m, full_m, ref_grads, full_grads, st_keys)
            # Single-DP dynamic batch packing into 1 MB must stay token-mean.
            dyn1_actor, dyn1_grads = _make_single_turn_fsdp_actor(
                True, 1, aggregation, False, base_state, max_tokens_per_mbs=100
            )
            dyn1_m = dyn1_actor.training_step(copy.deepcopy(batch))
            assert dyn1_actor.gradient_accumulation == 1
            _assert_fsdp_parity(dyn1_m, full_m, dyn1_grads, full_grads, st_keys)
        if aggregation == "seq-mean-token-mean":
            # Static mbs=2 with a padded empty row must match static mbs=1.
            padded_batch = copy.deepcopy(batch)
            padded_batch["response_mask"][3] = False
            pad_ref_actor, pad_ref_grads = _make_single_turn_fsdp_actor(
                False, 1, aggregation, False, base_state
            )
            pad_mbs2_actor, pad_mbs2_grads = _make_single_turn_fsdp_actor(
                False, 2, aggregation, False, base_state
            )
            pad_ref_m = pad_ref_actor.training_step(copy.deepcopy(padded_batch))
            pad_mbs2_m = pad_mbs2_actor.training_step(copy.deepcopy(padded_batch))
            assert pad_mbs2_actor.gradient_accumulation == 2
            _assert_fsdp_parity(
                pad_mbs2_m, pad_ref_m, pad_mbs2_grads, pad_ref_grads, st_keys
            )


def test_fsdp_actor_pipeline_iterator_loss_ctx(tmp_path, monkeypatch):
    base_state, batch = _default_st_fsdp_case()
    micros = [{k: v[i : i + 1].clone() for k, v in batch.items()} for i in range(4)]

    # VTS=False pipeline uses passthrough (matching mbs=1 seq-mean-token-mean);
    # VTS=True DP budget is verified in the cross-DP test.
    with _cpu_gloo_pg(tmp_path, "pipe_pg", monkeypatch):
        dict_actor, dict_grads = _make_single_turn_fsdp_actor(
            False, 1, "seq-mean-token-mean", False, base_state
        )
        pipe_actor, pipe_grads = _make_single_turn_fsdp_actor(
            False, 1, "token-mean", False, base_state
        )
        pipe_actor.total_batch_size_per_dp, pipe_actor.n_mini_batches = 4, 1
        dict_m = dict_actor.training_step(copy.deepcopy(batch))
        pipe_m = pipe_actor.training_step(iter(copy.deepcopy(micros)))
        assert pipe_m["actor/clip_fraction"] == pytest.approx(0.2, abs=1e-5)
        _assert_fsdp_parity(
            pipe_m,
            dict_m,
            pipe_grads,
            dict_grads,
            (*_FSDP_CORE_METRIC_KEYS, "actor/rollout_train_kl"),
        )


def _check_fsdp_cross_dp_dynamic_batch_parity(rank: int, init_file: str, ref_path: str):
    payload = torch.load(ref_path, weights_only=False)
    base_state = payload["base_state"]
    ref_m, ref_g = payload["ref_metrics"], payload["ref_grads"]
    shard = slice(0, 4) if rank == 0 else slice(4, 8)
    local_batch = {k: v[shard].clone() for k, v in payload["full_batch"].items()}
    ma_local = {
        k: ([t.clone() for t in v[shard]] if isinstance(v, list) else v[shard].clone())
        for k, v in payload["ma_full_batch"].items()
    }
    st_keys = (*_FSDP_CORE_METRIC_KEYS, "actor/rollout_train_kl")
    ma_keys = (
        "actor/final_loss",
        "actor/policy_loss",
        "actor/kl_loss",
        "actor/clip_fraction",
        "actor/rollout_train_kl",
    )

    with pytest.MonkeyPatch.context() as mp_ctx:
        mp_ctx.setattr(Worker, "torch_device_type", "cpu")
        mp_ctx.setattr(Worker, "torch_platform", torch.cpu)
        dist.init_process_group(
            "gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=60),
        )
        try:
            # 1) FSDPActor DP=2 under real DDP for VTS=False and True (3 vs 2 -> 3 MBs).
            for use_vts in (False, True):
                actor, dp_grads = _make_single_turn_fsdp_actor(
                    True,
                    2,
                    "token-mean",
                    use_vts,
                    base_state,
                    max_tokens_per_mbs=15,
                    wrap_ddp=True,
                )
                m = actor.training_step({k: v.clone() for k, v in local_batch.items()})
                assert actor.gradient_accumulation == 3
                assert m["actor/clip_fraction"] == pytest.approx(2.0 / 14.0, abs=1e-5)
                _assert_fsdp_parity(m, ref_m, dp_grads, ref_g, st_keys)

            # 2) MAFSDPActor DP=2 ragged dynamic-batch parity (3 vs 2 -> 3 MBs).
            ma_actor, ma_grads = _make_ma_fsdp_actor(
                True,
                base_state,
                use_valid_token_scale=True,
                loss_scales=[],
                pack_traj=False,
                calculate_entropy=False,
                kl_beta=0.05,
                max_tokens_per_mbs=15,
                wrap_ddp=True,
            )
            ma_m = ma_actor.training_step(ma_local)
            assert ma_actor.gradient_accumulation == 3
            _assert_fsdp_parity(
                ma_m,
                payload["ma_ref_metrics"],
                ma_grads,
                payload["ma_ref_grads"],
                ma_keys,
            )

            # 3) Gloo token-count all_reduce stays on CPU without torch_platform.
            actor.torch_platform = None
            ctx = actor._build_microbatch_loss_context(local_batch, num_microbatches=3)
            assert ctx.global_valid_tokens.device.type == "cpu"
            assert ctx.global_valid_tokens.item() == pytest.approx(14.0)

            # 4) Pipeline mode at DP=2 includes dp_world_size in token budget (48.0).
            pipe_actor, pipe_grads = _make_single_turn_fsdp_actor(
                False, 1, "token-mean", True, base_state, wrap_ddp=True
            )
            pipe_actor.total_batch_size_per_dp, pipe_actor.n_mini_batches = 4, 1
            pipe_ctx = pipe_actor._build_microbatch_loss_context(None, 4)
            assert pipe_ctx.global_valid_tokens == pytest.approx(48.0)
            micros = [
                {k: v[i : i + 1].clone() for k, v in local_batch.items()}
                for i in range(4)
            ]
            pipe_m = pipe_actor.training_step(iter(micros))
            _assert_fsdp_parity(
                pipe_m,
                ref_m,
                pipe_grads,
                ref_g,
                (
                    "actor/final_loss",
                    "actor/policy_loss",
                    "actor/entropy_loss",
                    "actor/kl_loss",
                ),
                scale=14.0 / 48.0,
            )
            for key in ("actor/clip_fraction", "actor/rollout_train_kl"):
                torch.testing.assert_close(
                    pipe_m[key], ref_m[key], atol=1e-5, rtol=1e-5
                )

            # 5) Isolated all-masked last MB on rank 1 stays finite under DDP.
            iso_local = {k: v.clone() for k, v in local_batch.items()}
            if rank == 1:
                iso_local["response_mask"][2:] = False
            iso_actor, iso_grads = _make_single_turn_fsdp_actor(
                False, 2, "token-mean", True, base_state, wrap_ddp=True
            )
            iso_m = iso_actor.training_step(iso_local)
            assert all(torch.isfinite(g).all() for g in iso_grads)
            torch.testing.assert_close(
                iso_m["actor/rollout_train_kl"],
                payload["iso_dp_rollout_train_kl"],
                atol=1e-5,
                rtol=1e-5,
            )
            dist.barrier()
        finally:
            dist.destroy_process_group()


@pytest.mark.cpu_only
def test_fsdp_actor_dynamic_batch_cross_dp_rank_parity(tmp_path, monkeypatch):
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.workers.actor.fsdp_actor_worker import compute_rollout_train_kl

    torch.manual_seed(42)
    base_state = copy.deepcopy(_CausalLanguageModel().state_dict())
    attn_lens = [4, 7, 8, 12, 4, 5, 6, 7]
    resp_lens = [1, 1, 2, 6, 1, 1, 1, 1]
    adv_vals = [1.0, -0.8, 0.4, -1.0, -0.6, 0.5, -0.4, 0.7]
    row_shifts = [-0.35, 0.35, 0.05, -0.10, 0.05, -0.05, 0.08, -0.08]
    ref_shifts = [0.12, 0.06, 0.10, 0.08, 0.05, 0.09, 0.04, 0.11]
    full_batch = _build_single_turn_fsdp_batch(
        attn_lens, resp_lens, adv_vals, row_shifts, ref_shifts, base_state
    )
    iso_dp_mask = full_batch["response_mask"][:, -6:].clone()
    iso_dp_mask[6:] = False
    iso_dp_rollout_train_kl = compute_rollout_train_kl(full_batch, iso_dp_mask).item()

    ma_seed = _multi_turn_actor(False)
    ma_seed.model.load_state_dict(base_state)
    ma_ids = [
        ((torch.arange(a) + i) % 29 + 1).tolist() for i, a in enumerate(attn_lens)
    ]
    ma_full_batch = _seed_ma_fsdp_batch(
        DynamicRolloutResult(
            num_sequence=8,
            group_size=2,
            idx_to_traj=list(range(8)),
            input_ids=ma_ids,
            prompt_lengths=[a - r for a, r in zip(attn_lens, resp_lens)],
            response_lengths=resp_lens,
            is_end=[True] * 8,
            rewards=[1.0] * 8,
        ).to_actor_batch(),
        ma_seed,
        adv_vals=adv_vals,
        row_shifts=row_shifts,
        ref_shifts=ref_shifts,
        rollout_gap=True,
    )

    with _cpu_gloo_pg(tmp_path, "dp_ref_pg", monkeypatch):
        ref_actor, ref_grads = _make_single_turn_fsdp_actor(
            False, 8, "token-mean", False, base_state
        )
        ref_metrics = ref_actor.training_step(copy.deepcopy(full_batch))
        ma_ref_actor, ma_ref_grads = _make_ma_fsdp_actor(
            False,
            base_state,
            use_valid_token_scale=True,
            loss_scales=[],
            pack_traj=False,
            calculate_entropy=False,
            kl_beta=0.05,
        )
        ma_ref_metrics = ma_ref_actor.training_step(copy.deepcopy(ma_full_batch))

    ref_path = str(tmp_path / "fsdp_dp_ref.pt")
    torch.save(
        {
            "base_state": base_state,
            "full_batch": full_batch,
            "ref_metrics": ref_metrics,
            "ref_grads": ref_grads,
            "iso_dp_rollout_train_kl": iso_dp_rollout_train_kl,
            "ma_full_batch": ma_full_batch,
            "ma_ref_metrics": ma_ref_metrics,
            "ma_ref_grads": ma_ref_grads,
        },
        ref_path,
    )
    _spawn_with_timeout(
        _check_fsdp_cross_dp_dynamic_batch_parity,
        args=(str(tmp_path / "fsdp_dp2"), ref_path),
        nprocs=2,
    )


def test_fsdp_actor_all_masked_microbatch_and_minibatch(tmp_path, monkeypatch):
    base_state, batch = _default_st_fsdp_case()
    isolated = {k: v.clone() for k, v in batch.items()}
    isolated["response_mask"][2:] = False
    all_masked = {k: v.clone() for k, v in batch.items()}
    all_masked["response_mask"][:] = False
    diag_keys = (
        "actor/final_loss",
        "actor/policy_loss",
        "actor/entropy_loss",
        "actor/kl_loss",
        "actor/clip_fraction",
        "actor/approx_kl",
        "actor/rollout_train_kl",
        "actor/logprob_delta_mean",
        "actor/logprob_delta_abs",
        "actor/logprob_new_mean",
        "actor/logprob_old_mean",
    )

    def _run(b):
        actor, grads = _make_single_turn_fsdp_actor(
            False,
            2,
            "token-mean",
            True,
            base_state,
            log_logprob_diagnostics=True,
            wrap_ddp=True,
        )
        return actor.training_step(b), grads

    with _cpu_gloo_pg(tmp_path, "empty_fsdp_pg", monkeypatch):
        iso_m, iso_g = _run(isolated)
        ref_m, ref_g = _run({k: v[:2].clone() for k, v in batch.items()})
        assert iso_m["actor/logprob_finite_fraction"] == pytest.approx(1.0)
        assert ref_m["actor/rollout_train_kl"] > 0.0
        _assert_fsdp_parity(iso_m, ref_m, iso_g, ref_g, diag_keys)

        empty_m, empty_g = _run(all_masked)
        assert empty_m["actor/logprob_finite_fraction"] == pytest.approx(1.0)
        assert empty_m["actor/final_loss"] == pytest.approx(0.0)
        assert empty_m["actor/rollout_train_kl"] == pytest.approx(0.0)
        for g in empty_g:
            assert torch.isfinite(g).all() and g.abs().max().item() == 0.0


def test_validate_fsdp_cfg_gradient_checkpointing_ratio(caplog):
    import logging

    from rlinf.config import validate_fsdp_cfg

    def _make_cfg(**extra_fsdp):
        return OmegaConf.create(
            {
                "fsdp_config": {
                    "strategy": "fsdp2",
                    "sharding_strategy": "full_shard",
                    "gradient_checkpointing": True,
                    "mixed_precision": {},
                    "amp_autocast": {"enabled": False, "precision": "bf16"},
                    "grad_scaler": {"enabled": False},
                    **extra_fsdp,
                }
            }
        )

    assert validate_fsdp_cfg(
        _make_cfg()
    ).fsdp_config.gradient_checkpointing_ratio == pytest.approx(1.0)
    assert validate_fsdp_cfg(
        _make_cfg(gradient_checkpointing_ratio=None)
    ).fsdp_config.gradient_checkpointing_ratio == pytest.approx(1.0)
    assert validate_fsdp_cfg(
        _make_cfg(gradient_checkpointing_ratio=1)
    ).fsdp_config.gradient_checkpointing_ratio == pytest.approx(1.0)
    assert validate_fsdp_cfg(
        _make_cfg(gradient_checkpointing_ratio=0.5)
    ).fsdp_config.gradient_checkpointing_ratio == pytest.approx(0.5)

    with caplog.at_level(logging.WARNING):
        cfg_disabled = validate_fsdp_cfg(
            _make_cfg(gradient_checkpointing=False, gradient_checkpointing_ratio=0.5)
        )
    assert cfg_disabled.fsdp_config.gradient_checkpointing_ratio == pytest.approx(0.5)
    assert any("has no effect" in rec.message for rec in caplog.records)

    for bad_ratio in (0.0, -0.25, 1.25, float("nan"), float("inf"), True, False, "0.5"):
        with pytest.raises(ValueError, match="gradient_checkpointing_ratio"):
            validate_fsdp_cfg(_make_cfg(gradient_checkpointing_ratio=bad_ratio))


def test_selective_gradient_checkpointing_ratios_and_safety():
    from unittest.mock import MagicMock

    import torch.utils.checkpoint as torch_ckpt

    modeling_layers = pytest.importorskip("transformers.modeling_layers")
    GradientCheckpointingLayer = modeling_layers.GradientCheckpointingLayer

    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    class _RealCkptLayer(GradientCheckpointingLayer):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    class _CompositeModel(nn.Module):
        def __init__(self, num_enabled: int, num_skipped: int = 0) -> None:
            super().__init__()
            self.gradient_checkpointing = False
            self.layers = nn.ModuleList([_RealCkptLayer() for _ in range(num_enabled)])
            self.skipped_layers = nn.ModuleList(
                [_RealCkptLayer() for _ in range(num_skipped)]
            )
            self.enable_calls: list[dict] = []

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            self.enable_calls.append({"kwargs": gradient_checkpointing_kwargs})
            self.gradient_checkpointing = True
            use_reentrant = (gradient_checkpointing_kwargs or {}).get(
                "use_reentrant", True
            )
            for layer in self.layers:
                layer.gradient_checkpointing = True
                layer._gradient_checkpointing_func = (
                    lambda fn, *args, ur=use_reentrant: (
                        torch_ckpt.checkpoint(fn, *args, use_reentrant=ur)
                    )
                )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            for layer in self.skipped_layers:
                x = layer(x)
            return x

    # 1. Uniform interleaving across 64 layers (0.75, 0.5) and full (1.0).
    model_75 = _CompositeModel(64)
    model_75.gradient_checkpointing_enable()
    num_ckpt, total = FSDPModelManager._apply_selective_gradient_checkpointing(
        model_75, 0.75
    )
    assert (num_ckpt, total) == (48, 64)
    assert model_75.gradient_checkpointing is True
    flags_75 = [layer.gradient_checkpointing for layer in model_75.layers]
    assert flags_75[0] is True
    for start in range(0, 64, 4):
        assert sum(flags_75[start : start + 4]) == 3

    model_50 = _CompositeModel(64)
    model_50.gradient_checkpointing_enable()
    num_ckpt, total = FSDPModelManager._apply_selective_gradient_checkpointing(
        model_50, 0.5
    )
    assert (num_ckpt, total) == (32, 64)
    flags_50 = [layer.gradient_checkpointing for layer in model_50.layers]
    for start in range(0, 64, 2):
        assert sum(flags_50[start : start + 2]) == 1

    model_100 = _CompositeModel(16)
    model_100.gradient_checkpointing_enable()
    assert FSDPModelManager._apply_selective_gradient_checkpointing(model_100, 1.0) == (
        16,
        16,
    )
    assert all(layer.gradient_checkpointing for layer in model_100.layers)

    # 2. Small ratios (< 1/N) and 1-layer models always keep at least 1 layer checkpointed.
    model_small = _CompositeModel(16)
    model_small.gradient_checkpointing_enable()
    assert FSDPModelManager._apply_selective_gradient_checkpointing(
        model_small, 0.01
    ) == (1, 16)
    assert model_small.layers[0].gradient_checkpointing is True

    model_one = _CompositeModel(1)
    model_one.gradient_checkpointing_enable()
    assert FSDPModelManager._apply_selective_gradient_checkpointing(model_one, 0.5) == (
        1,
        1,
    )
    assert model_one.layers[0].gradient_checkpointing is True

    # 3. Skipped submodules (gradient_checkpointing=False, no _gradient_checkpointing_func)
    # are never flipped to True and forward/backward runs cleanly via _configure_gradient_checkpointing.
    mgr = object.__new__(FSDPModelManager)
    mgr._logger = MagicMock()
    mgr._cfg = OmegaConf.create(
        {
            "fsdp_config": {
                "gradient_checkpointing": True,
                "gradient_checkpointing_use_reentrant": False,
                "gradient_checkpointing_ratio": 0.5,
            }
        }
    )
    composite = _CompositeModel(num_enabled=8, num_skipped=2)
    mgr._configure_gradient_checkpointing(composite)
    assert composite.enable_calls == [{"kwargs": {"use_reentrant": False}}]
    assert sum(layer.gradient_checkpointing for layer in composite.layers) == 4
    assert all(
        layer.gradient_checkpointing is False for layer in composite.skipped_layers
    )
    x = torch.randn(2, 4, requires_grad=True)
    composite(x).sum().backward()
    assert x.grad is not None

    # 4. Whole-backbone / multi-tower models without GradientCheckpointingLayer keep
    # full gradient checkpointing intact (never silently disabled) and log a warning.
    class _WholeBackboneModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.llm = nn.Linear(4, 4)
            self.img = nn.Linear(4, 4)
            self.llm.gradient_checkpointing = False
            self.img.gradient_checkpointing = False

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            self.llm.gradient_checkpointing = True
            self.img.gradient_checkpointing = True

    whole = _WholeBackboneModel()
    mgr._logger.reset_mock()
    mgr._configure_gradient_checkpointing(whole)
    assert whole.llm.gradient_checkpointing is True
    assert whole.img.gradient_checkpointing is True
    assert mgr._logger.warning.called


def test_ma_fsdp_actor_reinforce_score_centering_and_valid_token_scale(monkeypatch):
    import math
    from unittest.mock import MagicMock

    from rlinf.algorithms.registry import get_loss_agg_func
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
    from rlinf.scheduler import Worker
    from rlinf.utils.metric_utils import (
        append_to_dict,
        finalize_token_weighted_metrics,
        pop_token_weighted_metrics,
    )
    from rlinf.utils.placement import PlacementMode
    from rlinf.utils.utils import masked_mean
    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)

    def _build_actor(
        *,
        dynamic: bool,
        grad_accum: int,
        loss_type: str = "reinforce",
        score_centering: bool = True,
    ):
        actor = _multi_turn_actor(dynamic=dynamic)
        actor.task_type = "reasoning"
        actor.gradient_accumulation = grad_accum
        actor.calculate_entropy = actor.calculate_entropy_loss = False
        actor.kl_beta = 0.0
        actor.kl_penalty_type = "low_var_kl"
        actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
        actor._strategy = FSDPStrategy(
            OmegaConf.create({"fsdp_config": {"enable_gradient_accumulation": False}}),
            1,
        )
        actor.loss_scale_fns = []
        actor.pack_traj = False
        actor._score_centering = score_centering
        actor.cfg.algorithm.update(
            {
                "loss_type": loss_type,
                "loss_agg_func": "token-mean",
                "score_centering": score_centering,
                "use_valid_token_scale": True,
                "loss_scales": [],
                "ratio_clip_eps": 0.2,
            }
        )
        actor.loss_agg_func = get_loss_agg_func("token-mean")
        return actor

    def _make_batch(seq_specs, *, include_rollout_lps: bool = False):
        result = DynamicRolloutResult(
            num_sequence=len(seq_specs),
            group_size=1,
            idx_to_traj=list(range(len(seq_specs))),
            input_ids=[spec["ids"] for spec in seq_specs],
            prompt_lengths=[spec["prompt_len"] for spec in seq_specs],
            response_lengths=[
                len(spec["ids"]) - spec["prompt_len"] for spec in seq_specs
            ],
            is_end=[True] * len(seq_specs),
            rewards=[spec["adv"] for spec in seq_specs],
            rollout_logprobs=(
                [[-0.5] * (len(spec["ids"]) - spec["prompt_len"]) for spec in seq_specs]
                if include_rollout_lps
                else None
            ),
            rollout_topk_ids=[spec["topk_ids"] for spec in seq_specs],
            rollout_topk_logprobs=[spec["topk_lps"] for spec in seq_specs],
        )
        batch = result.to_actor_batch()
        batch["advantages"] = [
            torch.full((len(spec["ids"]),), spec["adv"], dtype=torch.float32)
            for spec in seq_specs
        ]
        batch["loss_scales"] = [
            torch.ones(len(spec["ids"]), dtype=torch.float32) for spec in seq_specs
        ]
        return batch

    specs = [
        {
            "ids": [1, 3, 5, 7, 9, 11],
            "prompt_len": 3,
            "adv": 1.2,
            "topk_ids": [[7, 2, 4], [9, 6, 8], [11, 1, 3]],
            "topk_lps": [[-0.4, -1.3, -2.0], [-0.5, -1.1, -1.9], [-0.3, -1.4, -2.2]],
        },
        {
            "ids": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
            "prompt_len": 3,
            "adv": -0.7,
            "topk_ids": [
                [8, 1, 2],
                [10, 3, 4],
                [12, 5, 6],
                [14, 7, 8],
                [16, 9, 10],
                [18, 11, 12],
                [20, 13, 14],
            ],
            "topk_lps": [
                [-0.6, -1.2, -1.8],
                [-0.5, -1.4, -2.1],
                [-0.4, -1.3, -2.0],
                [-0.7, -1.1, -1.7],
                [-0.3, -1.5, -2.3],
                [-0.5, -1.2, -1.9],
                [-0.4, -1.6, -2.2],
            ],
        },
    ]
    empty_spec = {
        "ids": [1, 2],
        "prompt_len": 2,
        "adv": 0.0,
        "topk_ids": [],
        "topk_lps": [],
    }

    full_batch = _make_batch(specs)
    mb0 = _make_batch([specs[0]])
    mb1 = _make_batch([specs[1]])
    mb_empty = _make_batch([empty_spec])

    # 1. Two unequal-length micro-batches + an all-empty padded micro-batch match a
    # single combined pass under use_valid_token_scale=True (REINFORCE + score centering).
    actor_ref = _build_actor(dynamic=False, grad_accum=1)
    loss_ctx_ref = actor_ref._build_microbatch_loss_context(full_batch, 1)
    assert loss_ctx_ref.mode == "token_mean"
    assert float(loss_ctx_ref.global_valid_tokens) == pytest.approx(10.0)
    metrics_ref = actor_ref.forward_backward_batch(
        0, full_batch, 1, loss_ctx=loss_ctx_ref
    )

    actor_split = _build_actor(dynamic=False, grad_accum=3)
    loss_ctx_split = actor_split._build_microbatch_loss_context(full_batch, 3)
    m0 = actor_split.forward_backward_batch(0, mb0, 3, loss_ctx=loss_ctx_split)
    m1 = actor_split.forward_backward_batch(1, mb1, 3, loss_ctx=loss_ctx_split)
    m2 = actor_split.forward_backward_batch(2, mb_empty, 3, loss_ctx=loss_ctx_split)

    for (name, p_ref), (_, p_split) in zip(
        actor_ref.model.named_parameters(), actor_split.model.named_parameters()
    ):
        assert torch.allclose(p_split.grad, p_ref.grad, atol=1e-5, rtol=1e-5), (
            f"use_valid_token_scale gradient mismatch on {name}"
        )

    avg_policy_loss = (
        m0["actor/policy_loss"].item()
        + m1["actor/policy_loss"].item()
        + m2["actor/policy_loss"].item()
    ) / 3.0
    assert avg_policy_loss == pytest.approx(
        metrics_ref["actor/policy_loss"].item(), rel=1e-5, abs=1e-5
    )

    ref_mbs_list: dict = {}
    append_to_dict(ref_mbs_list, dict(metrics_ref))
    ref_weighted = finalize_token_weighted_metrics(
        pop_token_weighted_metrics(ref_mbs_list)
    )
    split_mbs_list: dict = {}
    for m_item in (m0, m1, m2):
        append_to_dict(split_mbs_list, dict(m_item))
    split_weighted = finalize_token_weighted_metrics(
        pop_token_weighted_metrics(split_mbs_list)
    )
    for key in (
        "actor/sc_correction",
        "actor/sc_sampler_head_mass",
        "actor/sc_train_head_mass",
    ):
        assert key in ref_weighted
        assert math.isfinite(ref_weighted[key])
        assert split_weighted[key] == pytest.approx(
            ref_weighted[key], rel=1e-5, abs=1e-5
        )

    # 2. use_valid_token_scale=True also matches global token-mean for PPO/GRPO ("actor").
    ppo_full = _make_batch(specs, include_rollout_lps=True)
    ppo_mb0 = _make_batch([specs[0]], include_rollout_lps=True)
    ppo_mb1 = _make_batch([specs[1]], include_rollout_lps=True)
    ppo_ref = _build_actor(
        dynamic=False, grad_accum=1, loss_type="actor", score_centering=False
    )
    ppo_ctx_ref = ppo_ref._build_microbatch_loss_context(ppo_full, 1)
    ppo_metrics_ref = ppo_ref.forward_backward_batch(
        0, ppo_full, 1, loss_ctx=ppo_ctx_ref
    )

    ppo_split = _build_actor(
        dynamic=False, grad_accum=2, loss_type="actor", score_centering=False
    )
    ppo_ctx_split = ppo_split._build_microbatch_loss_context(ppo_full, 2)
    pm0 = ppo_split.forward_backward_batch(0, ppo_mb0, 2, loss_ctx=ppo_ctx_split)
    pm1 = ppo_split.forward_backward_batch(1, ppo_mb1, 2, loss_ctx=ppo_ctx_split)
    for (name, p_ref), (_, p_split) in zip(
        ppo_ref.model.named_parameters(), ppo_split.model.named_parameters()
    ):
        assert torch.allclose(p_split.grad, p_ref.grad, atol=1e-5, rtol=1e-5), (
            f"PPO use_valid_token_scale gradient mismatch on {name}"
        )
    assert 0.5 * (
        pm0["actor/policy_loss"].item() + pm1["actor/policy_loss"].item()
    ) == pytest.approx(ppo_metrics_ref["actor/policy_loss"].item(), rel=1e-5, abs=1e-5)

    # 3. Packed dynamic_batch_size=True matches padded gradients and loss (with 0-resp row).
    mixed_batch = _make_batch([empty_spec, *specs])
    actor_packed = _build_actor(dynamic=True, grad_accum=1)
    loss_ctx_packed = actor_packed._build_microbatch_loss_context(mixed_batch, 1)
    metrics_packed = actor_packed.forward_backward_batch(
        0, mixed_batch, 1, loss_ctx=loss_ctx_packed
    )
    assert metrics_packed["actor/policy_loss"].item() == pytest.approx(
        metrics_ref["actor/policy_loss"].item(), rel=1e-5, abs=1e-5
    )
    for (name, p_ref), (_, p_packed) in zip(
        actor_ref.model.named_parameters(), actor_packed.model.named_parameters()
    ):
        assert torch.allclose(p_packed.grad, p_ref.grad, atol=1e-5, rtol=1e-5), (
            f"packed vs padded score-centering gradient mismatch on {name}"
        )

    # 4. Multi-rank DP scaling reduces global valid tokens over the default WORLD group.
    seen_groups = []

    def _fake_all_reduce(tensor, op=None, group=None):
        seen_groups.append(group)
        tensor.mul_(2.0)

    actor_dp = _build_actor(dynamic=False, grad_accum=1)
    with monkeypatch.context() as mp:
        mp.setattr(
            torch.distributed,
            "get_world_size",
            lambda group=None: 2 if group is None else 1,
        )
        mp.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
        mp.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
        dp_ctx = actor_dp._build_microbatch_loss_context(full_batch, 1)
        assert float(dp_ctx.global_valid_tokens) == pytest.approx(20.0)
        assert seen_groups == [None]
        dp_metrics = actor_dp.forward_backward_batch(0, full_batch, 1, loss_ctx=dp_ctx)
        # On 2 identical ranks (10 tokens each, 20 global), valid_token_scale = 10/20 * 2 * 1 = 1.0.
        assert dp_metrics["actor/policy_loss"].item() == pytest.approx(
            metrics_ref["actor/policy_loss"].item(), rel=1e-5, abs=1e-5
        )

    # 5. Missing rollout_topk_ids fails fast when score_centering=True.
    missing_batch = {
        k: v
        for k, v in full_batch.items()
        if k not in ("rollout_topk_ids", "rollout_topk_logprobs")
    }
    actor_fail = _build_actor(dynamic=False, grad_accum=1)
    with pytest.raises(RuntimeError, match="rollout_topk_ids"):
        actor_fail.forward_backward_batch(0, missing_batch, 1)

    # 6. MAFSDPActor.__init__ accepts configs omitting algorithm.loss_type and
    # case-insensitive token-mean, while MicrobatchLossContext rejects invalid
    # use_valid_token_scale + loss_agg_func combinations.
    with monkeypatch.context() as mp:
        mp.setattr(Worker, "__init__", lambda self: None)
        mp.setattr(FSDPModelManager, "__init__", lambda self, *a, **kw: None)
        placement = MagicMock()
        placement.is_disaggregated = True
        placement.has_dedicated_actor_inference = False
        placement.placement_mode = PlacementMode.DISAGGREGATED

        def _init_cfg(**alg_overrides):
            return OmegaConf.create(
                {
                    "runner": {
                        "task_type": "reasoning",
                        "enable_dynamic_batch_size": False,
                        "max_tokens_per_mbs": 1024,
                    },
                    "data": {"max_prompt_length": 64, "rollout_batch_size": 2},
                    "algorithm": {
                        "group_size": 1,
                        "n_minibatches": 1,
                        "calculate_entropy": False,
                        "entropy_bonus": 0.0,
                        "kl_beta": 0.0,
                        "kl_penalty_type": "low_var_kl",
                        "loss_agg_func": "token-mean",
                        "loss_scales": [],
                        **alg_overrides,
                    },
                    "agentloop": {"is_dynamic_rollout_batch": True},
                    "rollout": {"group_name": "RolloutGroup"},
                    "actor": {
                        "micro_batch_size": 1,
                        "enable_dp_load_balance": False,
                        "enable_offload": False,
                        "model": {"encoder_seq_length": 128},
                    },
                }
            )

        actor_no_loss_type = MAFSDPActor.__new__(MAFSDPActor)
        actor_no_loss_type._world_size = 1
        actor_no_loss_type._rank = 0
        MAFSDPActor.__init__(actor_no_loss_type, _init_cfg(), placement)
        assert actor_no_loss_type._score_centering is False

        actor_upper_agg = MAFSDPActor.__new__(MAFSDPActor)
        actor_upper_agg._world_size = 1
        actor_upper_agg._rank = 0
        MAFSDPActor.__init__(
            actor_upper_agg,
            _init_cfg(use_valid_token_scale=True, loss_agg_func="TOKEN-MEAN"),
            placement,
        )
        assert actor_upper_agg.loss_agg_func is masked_mean

        actor_bad_agg = MAFSDPActor.__new__(MAFSDPActor)
        actor_bad_agg._world_size = 1
        actor_bad_agg._rank = 0
        MAFSDPActor.__init__(
            actor_bad_agg,
            _init_cfg(
                use_valid_token_scale=True,
                loss_agg_func="seq-mean-token-mean",
            ),
            placement,
        )
        with pytest.raises(ValueError, match="loss_agg_func='token-mean'"):
            actor_bad_agg._build_microbatch_loss_context(full_batch, 1)


@pytest.mark.parametrize("dynamic", [False, True])
def test_ma_fsdp_forward_batch_multimodal_none_rows_and_mm_token_type_ids(dynamic):
    """MAFSDPActor.forward_batch handles None multi_modal_inputs rows (mixed or
    DP-padded) and aligns/pads mm_token_type_ids with input_ids in both modes."""
    actor = _multi_turn_actor(dynamic)
    captured_kwargs: list[dict] = []
    orig_model = actor.model

    class _CapturingModel(nn.Module):
        def forward(
            self,
            input_ids,
            position_ids,
            attention_mask=None,
            mm_token_type_ids=None,
            **kwargs,
        ):
            captured = dict(kwargs)
            if mm_token_type_ids is not None:
                captured["mm_token_type_ids"] = mm_token_type_ids
            captured_kwargs.append(
                {
                    "input_ids_shape": tuple(input_ids.shape),
                    "kwargs": captured,
                }
            )
            return orig_model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
            )

    actor.model = _CapturingModel()

    # Row 0 is None (text-only / DP-padded), Row 1 has vision tensors + mm_token_type_ids,
    # Row 2 is None (DP-padded dummy of length 1).
    batch = {
        "input_ids": [
            torch.tensor([1, 2, 3], dtype=torch.long),
            torch.tensor([4, 5, 6, 7, 8], dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
        ],
        "position_ids": [
            torch.arange(3, dtype=torch.long),
            torch.arange(5, dtype=torch.long),
            torch.arange(1, dtype=torch.long),
        ],
        "multi_modal_inputs": [
            None,
            {
                "pixel_values": torch.ones((2, 4), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
                "mm_token_type_ids": torch.tensor([1, 1, 0, 0, 0], dtype=torch.long),
            },
            None,
        ],
    }
    logprobs = actor.forward_batch(batch)
    assert [len(row) for row in logprobs] == [3, 5, 1]
    seen = captured_kwargs[-1]
    mm_kw = seen["kwargs"]
    assert mm_kw["pixel_values"].shape == (2, 4)
    assert mm_kw["image_grid_thw"].shape == (1, 3)
    assert tuple(mm_kw["mm_token_type_ids"].shape) == seen["input_ids_shape"]
    if dynamic:
        assert mm_kw["mm_token_type_ids"].tolist() == [[0, 0, 0, 1, 1, 0, 0, 0, 0]]
    else:
        assert mm_kw["mm_token_type_ids"].tolist() == [
            [0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]

    # All-None multi_modal_inputs passes no multimodal kwargs to the model.
    all_none_batch = {
        "input_ids": [torch.tensor([1, 2], dtype=torch.long)],
        "position_ids": [torch.arange(2, dtype=torch.long)],
        "multi_modal_inputs": [None],
    }
    actor.forward_batch(all_none_batch)
    assert captured_kwargs[-1]["kwargs"] == {"use_cache": False}


@pytest.mark.parametrize("image_device", [None, "cuda"])
def test_ma_fsdp_receive_rollout_result_lazy_loads_processor(monkeypatch, image_device):
    """MAFSDPActor._receive_rollout_result skips AutoProcessor on text payloads
    and lazily loads it once when a multimodal GroupDelivery arrives."""
    import hashlib
    import io

    from PIL import Image

    from rlinf.data.schema.reasoning_results import GroupDelivery, PayloadRef
    from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart

    load_calls: list[tuple[str, bool]] = []

    class _FakeImageProcessor:
        merge_size = 2

        def __call__(self, *, images, return_tensors="pt", device=None):
            del return_tensors
            assert device == image_device
            return {
                "pixel_values": torch.ones((len(images), 3), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 2, 2]] * len(images)),
            }

    class _FakeProcessor:
        image_token_id = 65
        image_processor = _FakeImageProcessor()

    fake_proc = _FakeProcessor()
    import transformers

    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        classmethod(
            lambda cls, path, trust_remote_code=True: (
                load_calls.append((path, trust_remote_code)) or fake_proc
            )
        ),
    )

    actor = _multi_turn_actor(False)
    actor._mm_processor = None
    actor._mm_image_cache = {}
    actor._blob_client_pool = None
    actor.cfg = OmegaConf.create(
        {
            "algorithm": {"recompute_logprobs": False},
            "data": {"pixel_dtype": "bf16"},
            "actor": {
                "model": {
                    "model_path": "/fake/vlm",
                    "trust_remote_code": True,
                }
            },
        }
    )

    class _PayloadCh:
        name = "Payload"

        def __init__(self, items):
            self._items = dict(items)

        def get(self, key):
            return self._items[key]

        def remove_key(self, key, async_op=False):
            del async_op
            self._items.pop(key, None)

    class _InCh:
        def __init__(self, item):
            self._item = item

        def get(self):
            return self._item

    def _make_group(group_id: int, *, image_blobs=None, **turn_kwargs) -> GroupPayload:
        return GroupPayload(
            group_id=group_id,
            image_blobs=image_blobs,
            parts=[
                PayloadPart(
                    group_id=group_id,
                    traj_index=0,
                    turn_index=0,
                    version_start=1,
                    weight_version=1,
                    finish_reason={"type": "stop"},
                    **turn_kwargs,
                ),
                PayloadPart(
                    group_id=group_id,
                    traj_index=-1,
                    turn_index=-1,
                    input_ids=[],
                    output_ids=[],
                    logprobs=None,
                    version_start=1,
                    weight_version=1,
                    finish_reason={},
                    last=True,
                    rewards=[1.0],
                    verdicts={
                        0: {
                            "kept_lens": {0: 1},
                            "continues_prev": [False],
                            "is_end": {0: True},
                            "not_training": {},
                            "extra_fields_train": {},
                        }
                    },
                ),
            ],
        )

    if image_device is not None:
        actor.cfg.data.image_processor_device = image_device

    # 1. Token-ID GroupDelivery does NOT trigger AutoProcessor loading.
    actor._payload_channels = [
        _PayloadCh(
            {1: _make_group(1, input_ids=[1, 2], output_ids=[3], logprobs=[-0.1])}
        )
    ]
    text_res = actor._receive_rollout_result(
        _InCh(
            GroupDelivery(
                group_id=1,
                task_name="text",
                payload_ref=PayloadRef(locator="channel://Payload", key=1),
            )
        )
    )
    assert text_res.input_ids == [[1, 2, 3]]
    assert load_calls == []

    # 2. Multimodal GroupDelivery lazily loads AutoProcessor once and applies cfg.data.pixel_dtype.
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(1, 2, 3)).save(buf, format="PNG")
    img_bytes = buf.getvalue()
    img_hash = hashlib.sha256(img_bytes).hexdigest()
    mm_payload = _make_group(
        2,
        image_blobs={img_hash: img_bytes},
        input_ids=[65, 66],
        output_ids=[99],
        logprobs=[-0.2],
        image_hashes=[img_hash],
        prompt_tokens=2,
    )
    actor._payload_channels = [_PayloadCh({2: mm_payload})]
    mm_res = actor._receive_rollout_result(
        _InCh(
            GroupDelivery(
                group_id=2,
                task_name="vlm",
                payload_ref=PayloadRef(locator="channel://Payload", key=2),
            )
        )
    )
    assert load_calls == [("/fake/vlm", True)]
    assert mm_res.multi_modal_inputs is not None
    assert mm_res.multi_modal_inputs[0]["pixel_values"].shape == (1, 3)
    assert mm_res.multi_modal_inputs[0]["pixel_values"].dtype == torch.bfloat16


def _build_tiny_qwen3_vl():
    try:
        import transformers
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    except ImportError:
        pytest.skip("transformers without Qwen3VL support")

    text_cfg = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 200,
    }
    if int(transformers.__version__.split(".")[0]) >= 5:
        text_cfg["rope_parameters"] = {
            "rope_theta": 10000.0,
            "mrope_section": [2, 3, 3],
        }
    else:
        text_cfg["rope_theta"] = 10000.0
        text_cfg["rope_scaling"] = {
            "rope_type": "default",
            "mrope_section": [2, 3, 3],
        }

    cfg = Qwen3VLConfig(
        text_config=text_cfg,
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "deepstack_visual_indexes": [0],
        },
        image_token_id=150,
        video_token_id=151,
        vision_start_token_id=152,
        vision_end_token_id=153,
    )
    torch.manual_seed(0)
    return Qwen3VLForConditionalGeneration(cfg)


@pytest.mark.parametrize("dynamic", [False, True])
def test_ma_fsdp_forward_batch_qwen_vl_mrope_position_ids(dynamic):
    """MAFSDPActor.forward_batch preserves true 3D M-RoPE on Qwen-VL models
    instead of bypassing compute_3d_position_ids with 2D sequential positions."""
    pytest.importorskip("transformers")
    model = _build_tiny_qwen3_vl().eval()
    actor = _multi_turn_actor(dynamic)
    actor.model = model
    actor.cfg.algorithm.sampling_params.temperature = 1.0
    use_mm_types = actor._accepts_mm_token_type_ids()

    img_ids = torch.tensor([1, 152, 150, 150, 150, 150, 153, 2, 3], dtype=torch.long)
    txt_ids = torch.tensor([1, 5, 6, 7], dtype=torch.long)
    mm_types = torch.tensor([0, 0, 1, 1, 1, 1, 0, 0, 0], dtype=torch.long)
    torch.manual_seed(42)
    pix = torch.randn(16, 96)
    grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
    mm_type_kw = {"mm_token_type_ids": mm_types.unsqueeze(0)} if use_mm_types else {}

    with torch.no_grad():
        ref_img_logits = model(
            input_ids=img_ids.unsqueeze(0),
            attention_mask=torch.ones((1, img_ids.numel()), dtype=torch.bool),
            position_ids=None,
            pixel_values=pix,
            image_grid_thw=grid,
            use_cache=False,
            **mm_type_kw,
        ).logits
        ref_img_lps = torch.cat(
            (
                torch.zeros(1),
                actor.compute_logprobs(
                    ref_img_logits[:, :-1, :], img_ids.unsqueeze(0)[:, 1:]
                )[0],
            )
        )
        # Confirm naive 2D position_ids actually diverges on this model.
        naive_2d_logits = model(
            input_ids=img_ids.unsqueeze(0),
            attention_mask=torch.ones((1, img_ids.numel()), dtype=torch.bool),
            position_ids=torch.arange(img_ids.numel()).unsqueeze(0),
            pixel_values=pix,
            image_grid_thw=grid,
            use_cache=False,
            **mm_type_kw,
        ).logits
        assert (ref_img_logits - naive_2d_logits).abs().max().item() > 1e-2

        img_mm = {"pixel_values": pix, "image_grid_thw": grid}
        if use_mm_types:
            img_mm["mm_token_type_ids"] = mm_types
        batch = {
            "input_ids": [img_ids, txt_ids],
            "position_ids": [
                torch.arange(img_ids.numel(), dtype=torch.long),
                torch.arange(txt_ids.numel(), dtype=torch.long),
            ],
            "multi_modal_inputs": [img_mm, None],
        }
        actual = actor.forward_batch(batch)
        torch.testing.assert_close(actual[0], ref_img_lps, atol=1e-5, rtol=1e-5)
        if not dynamic:
            ref_txt_logits = model(
                input_ids=txt_ids.unsqueeze(0),
                attention_mask=torch.ones((1, txt_ids.numel()), dtype=torch.bool),
                position_ids=None,
                use_cache=False,
            ).logits
            ref_txt_lps = torch.cat(
                (
                    torch.zeros(1),
                    actor.compute_logprobs(
                        ref_txt_logits[:, :-1, :], txt_ids.unsqueeze(0)[:, 1:]
                    )[0],
                )
            )
            torch.testing.assert_close(actual[1], ref_txt_lps, atol=1e-5, rtol=1e-5)


def _require_cpu_fsdp2_qwen3_vl():
    import importlib.util

    from packaging.version import Version

    pytest.importorskip("transformers")
    pytest.importorskip("torch.distributed.fsdp")
    if Version(torch.__version__.split("+")[0]) < Version("2.9.0"):
        pytest.skip(
            "CPU FSDP2 Gloo forward/backward tests require PyTorch >= 2.9 "
            "(2.6 lacks CPU Stream.record_event; <=2.8 Gloo ReduceOp.AVG sums)"
        )
    if importlib.util.find_spec("torch_musa") is not None:
        pytest.skip("torch_musa FSDP2 forward/backward hooks assume MUSA streams")
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        from transformers import Qwen3VLConfig
    except ImportError:
        pytest.skip("requires FSDP2 fully_shard, init_device_mesh, and Qwen3VLConfig")
    del fully_shard, init_device_mesh, Qwen3VLConfig


def _ma_fsdp2_multimodal_visual_sync_worker(rank, dynamic, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        # Compute single-rank unsharded reference grads (divided by world_size=2
        # because FSDP2 averages grads across ranks and rank 1's loss is 0).
        ref_model = _build_tiny_qwen3_vl()
        ref_actor = _multi_turn_actor(dynamic)
        ref_actor.model = ref_model
        ref_actor.cfg.algorithm.sampling_params.temperature = 1.0
        img_ids = torch.tensor(
            [1, 152, 150, 150, 150, 150, 153, 2, 3], dtype=torch.long
        )
        mm_types = torch.tensor([0, 0, 1, 1, 1, 1, 0, 0, 0], dtype=torch.long)
        torch.manual_seed(7)
        pix = torch.randn(16, 96)
        grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
        img_mm = {"pixel_values": pix, "image_grid_thw": grid}
        if ref_actor._accepts_mm_token_type_ids():
            img_mm["mm_token_type_ids"] = mm_types
        img_batch = {
            "input_ids": [img_ids],
            "position_ids": [torch.arange(img_ids.numel(), dtype=torch.long)],
            "multi_modal_inputs": [img_mm],
        }
        ref_actor._dummy_visual_modalities = lambda *args, **kwargs: ()
        ref_lps = ref_actor.forward_batch(img_batch)
        ref_lps[0][7:].sum().backward()
        ref_grads = {
            name: (p.grad.detach().clone() / 2.0 if p.grad is not None else None)
            for name, p in ref_model.named_parameters()
        }

        mesh = init_device_mesh("cpu", (2,))
        model = _build_tiny_qwen3_vl()
        for blk in model.model.visual.blocks:
            fully_shard(blk, mesh=mesh)
        for layer in model.model.language_model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        actor = _multi_turn_actor(dynamic)
        actor.model = model
        actor.cfg.algorithm.sampling_params.temperature = 1.0

        if rank == 0:
            batch = img_batch
        else:
            # DP-padded dummy 1-token row with None multi_modal_inputs.
            batch = {
                "input_ids": [torch.tensor([0], dtype=torch.long)],
                "position_ids": [torch.tensor([0], dtype=torch.long)],
                "multi_modal_inputs": [None],
            }

        # 1. Inference (no_grad) forward across ranks must not deadlock.
        with torch.no_grad():
            inf_lps = actor.forward_batch(batch)
        assert len(inf_lps) == 1 and len(inf_lps[0]) == len(batch["input_ids"][0])

        # 2. Training forward + backward must synchronize sharded visual tower
        #    with zero gradient distortion from the dummy visual row.
        lps = actor.forward_batch(batch)
        loss = lps[0][7:].sum() if rank == 0 else lps[0].sum() * 0.0
        loss.backward()
        checked_visual = 0
        for name, p in model.named_parameters():
            expected = ref_grads[name]
            if expected is None:
                continue
            assert p.grad is not None, f"missing grad for {name}"
            actual = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            if ".visual." in name:
                checked_visual += 1
        assert checked_visual > 0
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("dynamic", [False, True])
def test_ma_fsdp2_multimodal_visual_sync_no_deadlock(tmp_path, dynamic):
    """Multi-rank FSDP2 VLM forward+backward succeeds when rank 0 runs an image
    micro-batch and rank 1 runs a DP-padded all-None micro-batch."""
    _require_cpu_fsdp2_qwen3_vl()
    _spawn_with_timeout(
        _ma_fsdp2_multimodal_visual_sync_worker,
        args=(dynamic, str(tmp_path / "rendezvous")),
        nprocs=2,
    )


@pytest.mark.parametrize("dynamic", [False, True])
def test_ma_fsdp_multimodal_transformers_4x_without_mm_token_type_ids(dynamic):
    """Transformers 4.x Qwen-VL models (without mm_token_type_ids) keep 3D M-RoPE
    and build compatible dummy visual rows without passing unsupported kwargs."""
    from types import SimpleNamespace

    rope_calls: list[dict] = []
    forward_calls: list[dict] = []

    class _LegacyInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Linear(1, 1)

        def get_rope_index(
            self,
            input_ids,
            image_grid_thw=None,
            video_grid_thw=None,
            attention_mask=None,
        ):
            rope_calls.append(
                {
                    "input_ids": input_ids.clone(),
                    "image_grid_thw": image_grid_thw,
                    "video_grid_thw": video_grid_thw,
                    "attention_mask": attention_mask,
                }
            )
            seq_len = input_ids.shape[1]
            # Distinct non-trivial 3D M-RoPE indices to distinguish from 1D positions.
            base = torch.arange(seq_len, dtype=torch.long).view(1, 1, seq_len)
            rope = torch.cat([base, base + 10, base + 20], dim=0)
            return rope, torch.zeros((1, 1), dtype=torch.long)

    class _LegacyQwenVL(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _LegacyInner()
            self.proj = torch.nn.Linear(1, 200)
            self.config = SimpleNamespace(
                image_token_id=150,
                video_token_id=151,
                vision_start_token_id=152,
                vision_end_token_id=153,
                vision_config=SimpleNamespace(
                    spatial_merge_size=2,
                    patch_size=4,
                    temporal_patch_size=2,
                    in_channels=3,
                ),
            )

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            use_cache=False,
            pixel_values=None,
            image_grid_thw=None,
        ):
            forward_calls.append(
                {
                    "input_ids": input_ids.clone(),
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                    "pixel_values": pixel_values,
                    "image_grid_thw": image_grid_thw,
                }
            )
            bsz, seq_len = input_ids.shape
            logits = self.proj(torch.ones((bsz, seq_len, 1)))
            return SimpleNamespace(logits=logits)

    actor = _multi_turn_actor(dynamic)
    actor.model = _LegacyQwenVL()
    actor.cfg.algorithm.sampling_params.temperature = 1.0

    # 1. Real 4.x batch without mm_token_type_ids still resolves 3D M-RoPE.
    img_ids = torch.tensor([1, 152, 150, 153, 2], dtype=torch.long)
    txt_ids = torch.tensor([1, 5, 6], dtype=torch.long)
    batch = {
        "input_ids": [img_ids, txt_ids],
        "position_ids": [
            torch.arange(img_ids.numel(), dtype=torch.long),
            torch.arange(txt_ids.numel(), dtype=torch.long),
        ],
        "multi_modal_inputs": [
            {
                "pixel_values": torch.zeros((4, 96)),
                "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
            },
            None,
        ],
    }
    with torch.no_grad():
        out = actor.forward_batch(batch)
    assert [len(row) for row in out] == [len(img_ids), len(txt_ids)]
    if dynamic:
        pos = forward_calls[-1]["position_ids"]
        assert pos is not None and pos.shape == (4, 1, len(img_ids) + len(txt_ids))
        assert len(rope_calls) == 1
        assert torch.equal(pos[1:, 0, : len(img_ids)][1], torch.arange(5) + 10)
    else:
        assert forward_calls[-1]["position_ids"] is None

    # 1b. Read-side assembled rows carrying mm_token_type_ids (for example from
    # expand_segment_multimodal_inputs) drop mm_token_type_ids before calling a
    # Transformers 4.x model that does not accept it.
    batch_with_mm_types = {
        "input_ids": [img_ids, txt_ids],
        "position_ids": [
            torch.arange(img_ids.numel(), dtype=torch.long),
            torch.arange(txt_ids.numel(), dtype=torch.long),
        ],
        "multi_modal_inputs": [
            {
                "pixel_values": torch.zeros((4, 96)),
                "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
                "mm_token_type_ids": torch.tensor([0, 0, 1, 0, 0], dtype=torch.long),
            },
            None,
        ],
    }
    with torch.no_grad():
        out_with_types = actor.forward_batch(batch_with_mm_types)
    assert [len(row) for row in out_with_types] == [len(img_ids), len(txt_ids)]
    assert forward_calls[-1]["pixel_values"].shape == (4, 96)

    # 2. Dummy visual row omits mm_token_type_ids and includes vision_start_token_id.
    actor._dummy_visual_modalities = lambda *args, **kwargs: ("image",)
    dummy_ids, dummy_pos, dummy_mm = actor._build_dummy_visual_row(("image",))
    assert "mm_token_type_ids" not in dummy_mm
    assert dummy_ids.tolist() == [152, 150]
    assert dummy_pos.tolist() == [0, 1]

    text_only_batch = {
        "input_ids": [torch.tensor([1, 5, 6], dtype=torch.long)],
        "position_ids": [torch.arange(3, dtype=torch.long)],
        "multi_modal_inputs": [None],
    }
    lps = actor.forward_batch(text_only_batch)
    assert len(lps) == 1 and len(lps[0]) == 3


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("with_types", [(False,), (False, False), (False, True)])
def test_ma_fsdp_multimodal_missing_mm_token_type_ids_raises(dynamic, with_types):
    """Reject missing visual token types even when no row supplies them."""

    class _InnerWithMmTypes(torch.nn.Module):
        def get_rope_index(
            self,
            input_ids,
            mm_token_type_ids,
            image_grid_thw=None,
            video_grid_thw=None,
            attention_mask=None,
        ):
            del mm_token_type_ids, image_grid_thw, video_grid_thw, attention_mask
            seq_len = input_ids.shape[1]
            pos = torch.arange(seq_len, dtype=torch.long).view(1, 1, seq_len)
            return pos.expand(3, 1, seq_len), torch.zeros((1, 1), dtype=torch.long)

    class _ModelRequiringMmTypes(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _InnerWithMmTypes()

        def forward(self, *args, **kwargs):
            raise AssertionError("forward should not be reached on invalid visual rows")

    actor = _multi_turn_actor(dynamic)
    actor.model = _ModelRequiringMmTypes()
    actor.cfg.algorithm.sampling_params.temperature = 1.0

    img_ids = torch.tensor([1, 152, 150, 150, 150, 150, 153, 2, 3], dtype=torch.long)
    mm_types = torch.tensor([0, 0, 1, 1, 1, 1, 0, 0, 0], dtype=torch.long)
    pix = torch.randn(16, 96)
    grid = torch.tensor([[1, 4, 4]], dtype=torch.long)

    rows = []
    for include_types in with_types:
        row = {"pixel_values": pix, "image_grid_thw": grid}
        if include_types:
            row["mm_token_type_ids"] = mm_types
        rows.append(row)
    batch = {
        "input_ids": [img_ids] * len(rows),
        "position_ids": [torch.arange(img_ids.numel())] * len(rows),
        "multi_modal_inputs": rows,
    }
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        actor.forward_batch(batch)


def test_ma_fsdp_padded_dummy_visual_ignores_masked_padding_logits():
    """In padded mode, dummy_zero sums only the valid dummy tokens so non-finite
    logits on right-padded dummy positions cannot poison real logprobs with NaN."""
    from types import SimpleNamespace

    class _InfPadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Linear(1, 1)
            self.head = torch.nn.Linear(1, 8)
            self.config = SimpleNamespace(
                image_token_id=150,
                video_token_id=151,
                vision_start_token_id=152,
                vision_config=SimpleNamespace(
                    spatial_merge_size=2,
                    patch_size=4,
                    temporal_patch_size=2,
                    in_channels=3,
                ),
            )

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, **kw):
            del attention_mask, position_ids, kw
            bsz, seq_len = input_ids.shape
            base = self.head(torch.ones((bsz, seq_len, 1)))
            # Poison right-padded positions of the appended dummy row (index >= 2)
            # with +inf; valid dummy tokens are at positions 0..1.
            pad_mask = torch.zeros_like(base, dtype=torch.bool)
            pad_mask[1, 2:, :] = True
            logits = torch.where(pad_mask, torch.full_like(base, float("inf")), base)
            return SimpleNamespace(logits=logits)

    actor = _multi_turn_actor(dynamic=False)
    actor.model = _InfPadModel()
    actor.cfg.algorithm.sampling_params.temperature = 1.0
    actor._dummy_visual_modalities = lambda *args, **kwargs: ("image",)

    batch = {
        "input_ids": [torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)],
        "position_ids": [torch.arange(6, dtype=torch.long)],
        "multi_modal_inputs": [None],
    }
    lps = actor.forward_batch(batch)
    assert len(lps) == 1 and len(lps[0]) == 6
    assert torch.isfinite(lps[0]).all()
    lps[0].sum().backward()
    assert actor.model.head.weight.grad is not None
    assert torch.isfinite(actor.model.head.weight.grad).all()


def _ma_fsdp2_mixed_image_video_sync_worker(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        model = _build_tiny_qwen3_vl()
        for blk in model.model.visual.blocks:
            fully_shard(blk, mesh=mesh)
        for layer in model.model.language_model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        actor = _multi_turn_actor(dynamic=True)
        actor.model = model
        actor.cfg.algorithm.sampling_params.temperature = 1.0

        use_mm_types = actor._accepts_mm_token_type_ids()
        torch.manual_seed(11)
        pix_img = torch.randn(16, 96)
        pix_vid = torch.randn(16, 96)
        grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
        if rank == 0:
            # Rank 0 runs BOTH image and video (2 visual tower calls).
            ids = torch.tensor(
                [1, 152, 150, 150, 150, 150, 153, 152, 151, 151, 151, 151, 153, 2],
                dtype=torch.long,
            )
            mm_types = torch.tensor(
                [0, 0, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0], dtype=torch.long
            )
            mm_entry = {
                "pixel_values": pix_img,
                "image_grid_thw": grid,
                "pixel_values_videos": pix_vid,
                "video_grid_thw": grid,
            }
            if use_mm_types:
                mm_entry["mm_token_type_ids"] = mm_types
            batch = {
                "input_ids": [ids],
                "position_ids": [torch.arange(ids.numel(), dtype=torch.long)],
                "multi_modal_inputs": [mm_entry],
            }
        else:
            # Rank 1 runs image-only (1 visual tower call -> needs dummy video).
            ids = torch.tensor([1, 152, 150, 150, 150, 150, 153, 2], dtype=torch.long)
            mm_types = torch.tensor([0, 0, 1, 1, 1, 1, 0, 0], dtype=torch.long)
            mm_entry = {
                "pixel_values": pix_img,
                "image_grid_thw": grid,
            }
            if use_mm_types:
                mm_entry["mm_token_type_ids"] = mm_types
            batch = {
                "input_ids": [ids],
                "position_ids": [torch.arange(ids.numel(), dtype=torch.long)],
                "multi_modal_inputs": [mm_entry],
            }

        lps = actor.forward_batch(batch)
        assert len(lps) == 1 and len(lps[0]) == len(batch["input_ids"][0])
        (lps[0][-1] if rank == 0 else lps[0].sum() * 0.0).backward()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
def test_ma_fsdp2_multimodal_mixed_image_video_sync_no_deadlock(tmp_path):
    """FSDP2 visual sync matches collective counts when rank 0 has both image
    and video (2 visual calls) while rank 1 has image-only (1 visual call)."""
    _require_cpu_fsdp2_qwen3_vl()
    _spawn_with_timeout(
        _ma_fsdp2_mixed_image_video_sync_worker,
        args=(str(tmp_path / "rendezvous"),),
        nprocs=2,
    )


@pytest.mark.cpu_only
def test_fp32_head_logprobs_entropy_mixed_dtype_and_needs_input_grad():
    from rlinf.hybrid_engines.fsdp.fp32_head import Fp32HeadLogProbs

    torch.manual_seed(7)
    num_tokens, hidden_dim, vocab = 10, 12, 23
    temperature = 1.25
    ids = torch.randint(0, vocab, (num_tokens, 3))

    # 1. Entropy-only backward (grad_log_probs is None).
    h_ref = torch.randn(num_tokens, hidden_dim, requires_grad=True)
    w_ref = torch.randn(vocab, hidden_dim, requires_grad=True)
    h_chunk = h_ref.detach().clone().requires_grad_(True)
    w_chunk = w_ref.detach().clone().requires_grad_(True)

    ref_logits = (h_ref @ w_ref.t()) / temperature
    ref_log_p = torch.log_softmax(ref_logits, dim=-1)
    ref_entropy = -(ref_log_p.exp() * ref_log_p).sum(-1)
    ref_entropy.sum().backward()

    _, chunk_entropy = Fp32HeadLogProbs.apply(h_chunk, w_chunk, ids, temperature)
    assert torch.allclose(chunk_entropy, ref_entropy, atol=1e-5, rtol=1e-5)
    chunk_entropy.sum().backward()

    assert torch.allclose(h_chunk.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_chunk.grad, w_ref.grad, atol=1e-5, rtol=1e-5)

    # 2. Combined log_probs + entropy backward.
    h_ref2 = h_ref.detach().clone().requires_grad_(True)
    w_ref2 = w_ref.detach().clone().requires_grad_(True)
    h_chunk2 = h_ref.detach().clone().requires_grad_(True)
    w_chunk2 = w_ref.detach().clone().requires_grad_(True)

    ref_logits2 = (h_ref2 @ w_ref2.t()) / temperature
    ref_log_p2 = torch.log_softmax(ref_logits2, dim=-1)
    ref_gathered = ref_log_p2.gather(1, ids)
    ref_ent2 = -(ref_log_p2.exp() * ref_log_p2).sum(-1)
    (ref_gathered.sum() * 0.7 + ref_ent2.sum() * 0.3).backward()

    chunk_lp2, chunk_ent2 = Fp32HeadLogProbs.apply(h_chunk2, w_chunk2, ids, temperature)
    assert torch.allclose(chunk_lp2, ref_gathered, atol=1e-5, rtol=1e-5)
    (chunk_lp2.sum() * 0.7 + chunk_ent2.sum() * 0.3).backward()

    assert torch.allclose(h_chunk2.grad, h_ref2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_chunk2.grad, w_ref2.grad, atol=1e-5, rtol=1e-5)

    # 3. Mixed dtypes (bf16 hidden_states, fp32 weight) + frozen weight.
    h_bf16 = h_ref.detach().to(torch.bfloat16).requires_grad_(True)
    w_fp32_frozen = w_ref.detach().clone().requires_grad_(False)
    lp_mix, _ = Fp32HeadLogProbs.apply(h_bf16, w_fp32_frozen, ids, 1.0)
    lp_mix.sum().backward()
    assert h_bf16.grad is not None and h_bf16.grad.dtype == torch.bfloat16
    assert w_fp32_frozen.grad is None

    # 4. Both grad_log_probs and grad_entropy None returns all None without error.
    assert Fp32HeadLogProbs.backward(None, None, None) == (None, None, None, None)


@pytest.mark.cpu_only
def test_fsdp_model_manager_owns_and_reuses_activation_offload_pool(monkeypatch):
    from contextlib import nullcontext

    from rlinf.hybrid_engines.fsdp import fsdp_model_manager
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor
    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    created_pools = []
    seen_kwargs = []

    class _FakePool:
        def __init__(self, max_pool_bytes=None):
            self.max_pool_bytes = max_pool_bytes
            created_pools.append(self)

    def _fake_offload_ctx(**kwargs):
        seen_kwargs.append(kwargs)
        return nullcontext()

    monkeypatch.setattr(fsdp_model_manager, "PinnedActivationPool", _FakePool)
    monkeypatch.setattr(
        fsdp_model_manager, "activation_cpu_offload_context", _fake_offload_ctx
    )

    for actor_cls in (FSDPActor, MAFSDPActor):
        created_pools.clear()
        seen_kwargs.clear()
        actor = actor_cls.__new__(actor_cls)
        actor._activation_cpu_offload = True
        actor._activation_cpu_offload_pin_memory = True
        actor._activation_cpu_offload_gpu_limit_bytes = 0
        actor._activation_cpu_offload_pinned_pool_bytes = 4 * (1024**3)
        actor._activation_offload_pool = None

        with actor._activation_offload_context():
            pass
        with actor._activation_offload_context():
            pass

        assert len(created_pools) == 1
        assert created_pools[0].max_pool_bytes == 4 * (1024**3)
        assert seen_kwargs[0]["pinned_pool"] is created_pools[0]
        assert seen_kwargs[1]["pinned_pool"] is created_pools[0]
        assert seen_kwargs[0]["enabled"] is True

        with torch.no_grad():
            with actor._activation_offload_context():
                pass
        assert seen_kwargs[2]["enabled"] is False
        assert seen_kwargs[2]["pinned_pool"] is None

    mgr = object.__new__(fsdp_model_manager.FSDPModelManager)
    mgr._cfg = OmegaConf.create({"sync_fp32_modules": ["actor_mod"]})
    # Only rollout.sync_fp32_modules is consulted (matching SGLang scheduler).
    assert mgr._resolve_sync_fp32_modules(None) == ()
    assert mgr._resolve_sync_fp32_modules(OmegaConf.create({})) == ()
    assert mgr._resolve_sync_fp32_modules(
        OmegaConf.create({"sync_fp32_modules": ["visual"]})
    ) == ("visual",)
    with pytest.raises(ValueError, match="sequence"):
        mgr._resolve_sync_fp32_modules(
            OmegaConf.create({"sync_fp32_modules": "visual"})
        )
    with pytest.raises(ValueError, match="non-empty strings"):
        mgr._resolve_sync_fp32_modules(OmegaConf.create({"sync_fp32_modules": [""]}))


@pytest.mark.cpu_only
@pytest.mark.parametrize("dynamic", [False, True])
def test_fp32_head_fsdp_actor_padded_packed_and_inference(dynamic):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    class _PosBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int, max_pos: int) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.pos_embed = nn.Embedding(max_pos, hidden)

        def forward(self, input_ids, position_ids=None):
            h = self.embed(input_ids)
            if position_ids is not None:
                h = h + self.pos_embed(position_ids)
            return (h,)

    class _RecordingHead(nn.Linear):
        def __init__(self, in_features: int, out_features: int) -> None:
            super().__init__(in_features, out_features, bias=False)
            self.seen_seq_lens: list[int] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.seen_seq_lens.append(int(x.shape[1]))
            return super().forward(x)

    class _ToyCausalLM(nn.Module):
        def __init__(self, vocab: int = 19, hidden: int = 8, max_pos: int = 32) -> None:
            super().__init__()
            self.model = _PosBackbone(vocab, hidden, max_pos)
            self.lm_head = _RecordingHead(hidden, vocab)
            self.forward_calls = 0

        def get_output_embeddings(self):
            return self.lm_head

        def forward(
            self,
            input_ids,
            attention_mask=None,
            position_ids=None,
            use_cache=False,
            **_kwargs,
        ):
            self.forward_calls += 1
            hidden = self.model(input_ids, position_ids=position_ids)[0]
            logits = self.lm_head(hidden)
            return SimpleNamespace(logits=logits)

    torch.manual_seed(17)
    ref_model = _ToyCausalLM()
    chunk_model = _ToyCausalLM()
    chunk_model.load_state_dict(ref_model.state_dict())

    max_prompt_len = 4
    response_len = 4
    encoder_seq_length = max_prompt_len + response_len
    cfg = OmegaConf.create(
        {
            "actor": {"model": {"encoder_seq_length": encoder_seq_length}},
            "data": {"max_prompt_length": max_prompt_len},
            "algorithm": {"sampling_params": {"temperature": 1.2}},
        }
    )

    def _make_actor(model: nn.Module, use_fp32_head: bool) -> FSDPActor:
        actor = FSDPActor.__new__(FSDPActor)
        actor.cfg = cfg
        actor.model = model
        actor.amp_context = nullcontext()
        actor.response_len = response_len
        actor.enable_dynamic_batch_size = dynamic
        actor.variable_seq_lengths = False
        actor.max_tokens_per_mbs = 16
        actor.entropy_op_type = "torch"
        actor.tokenizer = SimpleNamespace(eos_token_id=0)
        actor._use_fp32_head = use_fp32_head
        return actor

    ref_actor = _make_actor(ref_model, False)
    chunk_actor = _make_actor(chunk_model, True)

    # Left-aligned [pad | prompt | response | pad], batch size 2.
    input_ids = torch.tensor(
        [
            [0, 3, 5, 7, 11, 13, 15, 0],
            [2, 4, 6, 8, 9, 10, 12, 14],
        ],
        dtype=torch.long,
    )
    position_ids = torch.tensor(
        [
            [0, 0, 1, 2, 3, 4, 5, 0],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [0, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    response_mask = torch.tensor(
        [
            [0, 0, 0, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    batch = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
        "prompt_lengths": torch.tensor([3, 4], dtype=torch.long),
        "response_lengths": torch.tensor([3, 4], dtype=torch.long),
    }

    ref_lp, ref_ent = ref_actor.forward_batch(batch, calculate_entropy=True)
    chunk_lp, chunk_ent = chunk_actor.forward_batch(batch, calculate_entropy=True)

    assert chunk_model.forward_calls == 1
    assert chunk_model.lm_head.seen_seq_lens == [0]
    mask = response_mask[:, -response_len:]
    assert torch.allclose(chunk_lp[mask], ref_lp[mask], atol=1e-5, rtol=1e-5)
    assert torch.allclose(chunk_ent[mask], ref_ent[mask], atol=1e-5, rtol=1e-5)

    # Backward parity on backbone and lm_head weights.
    (ref_lp[mask].sum() * 0.7 + ref_ent[mask].sum() * 0.3).backward()
    (chunk_lp[mask].sum() * 0.7 + chunk_ent[mask].sum() * 0.3).backward()
    for (name, p_ref), (_, p_chunk) in zip(
        ref_model.named_parameters(), chunk_model.named_parameters(), strict=True
    ):
        assert p_chunk.grad is not None, f"missing grad for {name}"
        assert torch.allclose(p_chunk.grad, p_ref.grad, atol=1e-5, rtol=1e-5), name

    # Inference path (torch.no_grad(), calculate_entropy=False) matches training bit-for-bit.
    with torch.no_grad():
        inf_lp = chunk_actor.forward_batch(batch, calculate_entropy=False)
    assert chunk_model.lm_head.seen_seq_lens[-1] == 0
    assert torch.equal(inf_lp[mask], chunk_lp.detach()[mask])

    # Zero-response-mask batch preserves zero gradients on both backbone and lm_head.
    chunk_model.zero_grad()
    zero_batch = dict(batch, response_mask=torch.zeros_like(response_mask))
    zero_lp, zero_ent = chunk_actor.forward_batch(zero_batch, calculate_entropy=True)
    assert zero_lp.requires_grad is True
    assert zero_ent.shape == (2, response_len)
    zero_lp.sum().backward()
    for p in chunk_model.parameters():
        assert p.grad is not None and p.grad.abs().max().item() == 0.0

    # Unsupported model (missing output embeddings or biased lm_head) raises upfront.
    class _NoHeadModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)

    bad_actor = _make_actor(_NoHeadModel(), True)
    with pytest.raises(ValueError, match="use_fp32_head"):
        bad_actor.forward_batch(batch)

    biased_model = _ToyCausalLM()
    biased_model.lm_head = nn.Linear(8, 19, bias=True)
    biased_actor = _make_actor(biased_model, True)
    with pytest.raises(ValueError, match="bias"):
        biased_actor.forward_batch(batch)


@pytest.mark.cpu_only
@pytest.mark.parametrize("dynamic", [False, True])
def test_fp32_head_ma_actor_batched_packed_position_ids_heads_and_inference(dynamic):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    class _PosBackbone(nn.Module):
        def __init__(self, vocab: int, hidden: int, max_pos: int) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.pos_embed = nn.Embedding(max_pos, hidden)

        def forward(self, input_ids, position_ids=None):
            h = self.embed(input_ids)
            if position_ids is not None:
                h = h + self.pos_embed(position_ids)
            return (h,)

    class _RecordingHead(nn.Linear):
        def __init__(self, in_features: int, out_features: int) -> None:
            super().__init__(in_features, out_features, bias=False)
            self.seen_seq_lens: list[int] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.seen_seq_lens.append(int(x.shape[1]))
            return super().forward(x)

    class _ToyCausalLM(nn.Module):
        def __init__(self, vocab: int = 19, hidden: int = 8, max_pos: int = 32) -> None:
            super().__init__()
            self.model = _PosBackbone(vocab, hidden, max_pos)
            self.lm_head = _RecordingHead(hidden, vocab)
            self.forward_calls = 0

        def get_output_embeddings(self):
            return self.lm_head

        def forward(
            self,
            input_ids,
            attention_mask=None,
            position_ids=None,
            use_cache=False,
            **_kwargs,
        ):
            self.forward_calls += 1
            hidden = self.model(input_ids, position_ids=position_ids)[0]
            logits = self.lm_head(hidden)
            return SimpleNamespace(logits=logits)

    torch.manual_seed(23)
    ref_model = _ToyCausalLM()
    chunk_model = _ToyCausalLM()
    chunk_model.load_state_dict(ref_model.state_dict())

    cfg = OmegaConf.create(
        {
            "actor": {"model": {"encoder_seq_length": 16}},
            "algorithm": {"sampling_params": {"temperature": 0.9}},
        }
    )
    cpu_platform = SimpleNamespace(current_device=lambda: torch.device("cpu"))

    def _make_ma_actor(model: nn.Module, use_fp32_head: bool) -> MAFSDPActor:
        actor = MAFSDPActor.__new__(MAFSDPActor)
        actor.cfg = cfg
        actor.model = model
        actor.amp_context = nullcontext()
        actor.torch_platform = cpu_platform
        actor.enable_dynamic_batch_size = dynamic
        actor.max_tokens_per_mbs = 32
        actor.entropy_op_type = "torch"
        actor.tokenizer = SimpleNamespace(eos_token_id=0)
        actor._use_fp32_head = use_fp32_head
        return actor

    ref_actor = _make_ma_actor(ref_model, False)
    chunk_actor = _make_ma_actor(chunk_model, True)

    # Batch size 2 with non-trivial custom position_ids (detects dropped position_ids).
    batch = {
        "input_ids": [
            torch.tensor([1, 4, 7, 10, 12], dtype=torch.long),
            torch.tensor([2, 5, 8, 11], dtype=torch.long),
        ],
        "position_ids": [
            torch.tensor([3, 4, 5, 6, 7], dtype=torch.long),
            torch.tensor([10, 11, 12, 13], dtype=torch.long),
        ],
        "response_mask": [
            torch.tensor([False, False, True, True, True], dtype=torch.bool),
            torch.tensor([False, True, True, True], dtype=torch.bool),
        ],
        "rollout_topk_ids": [
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.long),
            torch.tensor([[2, 4, 6], [3, 5, 7], [8, 9, 10]], dtype=torch.long),
        ],
    }

    ref_lp, ref_ent, ref_heads = ref_actor.forward_batch(
        batch, calculate_entropy=True, collect_heads=True
    )
    chunk_lp, chunk_ent, chunk_heads = chunk_actor.forward_batch(
        batch, calculate_entropy=True, collect_heads=True
    )

    # Single batched/packed forward call (never a per-sample loop) and zero full logits.
    assert chunk_model.forward_calls == 1
    assert chunk_model.lm_head.seen_seq_lens == [0]
    assert ref_heads is not None and chunk_heads is not None

    ref_loss = torch.tensor(0.0)
    chunk_loss = torch.tensor(0.0)
    for row_idx, mask_row in enumerate(batch["response_mask"]):
        assert torch.allclose(
            chunk_lp[row_idx][mask_row], ref_lp[row_idx][mask_row], atol=1e-5, rtol=1e-5
        )
        assert torch.allclose(
            chunk_ent[row_idx][mask_row],
            ref_ent[row_idx][mask_row],
            atol=1e-5,
            rtol=1e-5,
        )
        assert torch.allclose(
            chunk_heads[row_idx], ref_heads[row_idx], atol=1e-5, rtol=1e-5
        )
        ref_loss = (
            ref_loss
            + ref_lp[row_idx][mask_row].sum() * 0.5
            + ref_ent[row_idx][mask_row].sum() * 0.2
            + ref_heads[row_idx].sum() * 0.3
        )
        chunk_loss = (
            chunk_loss
            + chunk_lp[row_idx][mask_row].sum() * 0.5
            + chunk_ent[row_idx][mask_row].sum() * 0.2
            + chunk_heads[row_idx].sum() * 0.3
        )

    ref_loss.backward()
    chunk_loss.backward()
    for (name, p_ref), (_, p_chunk) in zip(
        ref_model.named_parameters(), chunk_model.named_parameters(), strict=True
    ):
        assert p_chunk.grad is not None, f"missing grad for {name}"
        assert torch.allclose(p_chunk.grad, p_ref.grad, atol=1e-5, rtol=1e-5), name

    # Inference (recompute / ref logprobs) runs chunked FP32 head without logits.
    with torch.no_grad():
        inf_lp = chunk_actor.forward_batch(batch, calculate_entropy=False)
    assert chunk_model.forward_calls == 2
    assert chunk_model.lm_head.seen_seq_lens == [0, 0]
    for row_idx, mask_row in enumerate(batch["response_mask"]):
        assert torch.equal(
            inf_lp[row_idx][mask_row], chunk_lp[row_idx].detach()[mask_row]
        )

    # Zero-response batch still produces exact zero grads on backbone and lm_head.
    chunk_model.zero_grad()
    empty_batch = {
        "input_ids": [torch.tensor([1, 2], dtype=torch.long)],
        "position_ids": [torch.tensor([0, 1], dtype=torch.long)],
        "response_mask": [torch.tensor([False, False], dtype=torch.bool)],
        "rollout_topk_ids": [torch.zeros((0, 3), dtype=torch.long)],
    }
    lp_rows, ent_rows, head_rows = chunk_actor.forward_batch(
        empty_batch, calculate_entropy=True, collect_heads=True
    )
    assert lp_rows[0].shape == (2,)
    assert lp_rows[0].requires_grad is True
    assert ent_rows[0].shape == (2,)
    assert head_rows is not None and head_rows[0].shape == (0, 3)
    lp_rows[0].sum().backward()
    for p in chunk_model.parameters():
        assert p.grad is not None and p.grad.abs().max().item() == 0.0


@pytest.mark.cpu_only
def test_fp32_modules_sync_and_embodied_actor_forwarding():
    import asyncio
    from types import SimpleNamespace

    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

    # send_hf_weights keeps non-floating buffers untouched and matches dotted module paths.
    sent_buffers: list[dict] = []

    class _DummyHandle:
        def wait(self):
            return None

    mgr = object.__new__(FSDPModelManager)
    mgr.device = torch.device("cpu")
    mgr.bucket_capacity = 1024 * 1024
    mgr.send = lambda buf, *_a, **_kw: (sent_buffers.append(buf), _DummyHandle())[1]
    mgr.send_hf_weights(
        {
            "model.visual.weight": torch.ones(2, 2, dtype=torch.bfloat16),
            "model.visual.pos_idx": torch.tensor([0, 1], dtype=torch.int64),
            "model.visual_other.weight": torch.ones(2, 2, dtype=torch.float32),
            "model.layers.0.weight": torch.ones(2, 2, dtype=torch.float32),
        },
        dst_group_name="RolloutGroup",
        dst_ranks=[(0, 0)],
        dtype=torch.bfloat16,
        cpu_offload=True,
        fp32_modules=("visual",),
    )
    assert len(sent_buffers) == 1
    assert sent_buffers[0]["model.visual.weight"].dtype == torch.float32
    assert sent_buffers[0]["model.visual.pos_idx"].dtype == torch.int64
    assert sent_buffers[0]["model.visual_other.weight"].dtype == torch.bfloat16
    assert sent_buffers[0]["model.layers.0.weight"].dtype == torch.bfloat16

    # EmbodiedFSDPActor forwards sync_fp32_modules into send_hf_weights.
    recorded_kwargs: list[dict] = []
    embodied = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
    embodied._timer_metrics = {}
    embodied._accelerator_type = None
    embodied.enable_offload = False
    embodied.rollout_backend = "sglang"
    embodied.weight_syncer = None
    embodied._rollout_group_name = "RolloutGroup"
    embodied._sglang_weight_targets = [(0, 0)]
    embodied._cfg = OmegaConf.create({})
    embodied.cfg = OmegaConf.create(
        {
            "actor": {
                "sync_precision": "bf16",
                "fsdp_config": {"mixed_precision": {"param_dtype": "bf16"}},
            },
            "rollout": {
                "model": {"model_type": "fake_adapter"},
                "sync_fp32_modules": ["visual"],
            },
        }
    )
    embodied.get_rollout_state_dict = lambda: {
        "model.visual.weight": torch.ones(2, 2, dtype=torch.float32)
    }
    embodied.send_hf_weights = lambda *_a, **kw: recorded_kwargs.append(kw)

    import rlinf.models.embodiment.sglang_adapter as sglang_adapter

    orig_getter = sglang_adapter.get_sglang_adapter_cls
    sglang_adapter.get_sglang_adapter_cls = lambda _mt: SimpleNamespace(
        map_weight_name=lambda n: n
    )
    try:
        asyncio.run(embodied.sync_model_to_rollout(publication_version=1))
    finally:
        sglang_adapter.get_sglang_adapter_cls = orig_getter

    assert len(recorded_kwargs) == 1
    assert recorded_kwargs[0]["fp32_modules"] == ("visual",)


@pytest.mark.cpu_only
def test_fp32_residual_instance_scoped_rotary_and_validation(monkeypatch):
    import logging

    from rlinf.config import validate_fsdp_cfg
    from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy
    from rlinf.hybrid_engines.fsdp.utils import (
        apply_fsdp2_to_model,
        install_fp32_residual_stream,
    )

    class _ToyRotary(nn.Module):
        def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
            cos = torch.ones_like(x)
            sin = torch.zeros_like(x)
            return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    class _ToyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(4)
            self.post_attention_layernorm = nn.LayerNorm(4)

    class _ToyVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = nn.Module()
            self.visual.rotary_pos_emb = _ToyRotary()
            self.language_model = nn.Module()
            self.language_model.embed_tokens = nn.Embedding(8, 4)
            self.language_model.layers = nn.ModuleList([_ToyLayer()])
            self.language_model.norm = nn.LayerNorm(4)
            self.language_model.rotary_emb = _ToyRotary()

        def get_input_embeddings(self):
            return self.language_model.embed_tokens

    model_a = _ToyVLM()
    model_b = _ToyVLM()
    install_fp32_residual_stream(model_a, compute_dtype=torch.bfloat16)

    toks = torch.tensor([[1, 2]], dtype=torch.long)
    pos = torch.tensor([[0, 1]], dtype=torch.long)
    emb_a = model_a.get_input_embeddings()(toks)
    assert emb_a.dtype == torch.float32
    assert (
        model_a.language_model.layers[0].input_layernorm(emb_a).dtype == torch.bfloat16
    )
    assert model_a.language_model.norm(emb_a).dtype == torch.bfloat16

    # Text rotary_emb on model_a casts to compute_dtype; visual rotary & sibling model_b stay untouched.
    cos_a, sin_a = model_a.language_model.rotary_emb(emb_a, pos)
    assert cos_a.dtype == torch.bfloat16 and sin_a.dtype == torch.bfloat16
    vis_cos_a, vis_sin_a = model_a.visual.rotary_pos_emb(emb_a, pos)
    assert vis_cos_a.dtype == torch.float32 and vis_sin_a.dtype == torch.float32
    cos_b, sin_b = model_b.language_model.rotary_emb(emb_a, pos)
    assert cos_b.dtype == torch.float32 and sin_b.dtype == torch.float32

    # Unsupported architecture (no layer/final norms) fails fast and cleans up embed hook.
    class _UnsupportedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(8, 4)

        def get_input_embeddings(self):
            return self.embed

    bad_model = _UnsupportedModel()
    with pytest.raises(ValueError, match="not supported"):
        install_fp32_residual_stream(bad_model, compute_dtype=torch.bfloat16)
    assert len(bad_model.embed._forward_hooks) == 0

    # apply_fsdp2_to_model rejects unmatched fp32_modules entries upfront.
    with pytest.raises(ValueError, match="did not match any submodule"):
        apply_fsdp2_to_model(
            module=model_b,
            config={"wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyLayer"]}},
            device_mesh=None,
            mp_policy=None,
            offload_policy=None,
            reshard_after_forward=True,
            fp32_modules=("nonexistent_tower",),
            fp32_mp_policy=None,
        )

    # validate_fsdp_cfg rejects FSDP1 with fp32_modules / fp32_residual and invalid types.
    def _base_fsdp_cfg(**mp_overrides):
        return OmegaConf.create(
            {
                "fsdp_config": {
                    "strategy": "fsdp",
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "bf16",
                        **mp_overrides,
                    },
                }
            }
        )

    with pytest.raises(ValueError, match="strategy='fsdp2'"):
        validate_fsdp_cfg(_base_fsdp_cfg(fp32_modules=["visual"]))
    with pytest.raises(ValueError, match="strategy='fsdp2'"):
        validate_fsdp_cfg(_base_fsdp_cfg(fp32_residual=True))

    bad_str_cfg = _base_fsdp_cfg(fp32_modules="visual")
    bad_str_cfg.fsdp_config.strategy = "fsdp2"
    with pytest.raises(ValueError, match="sequence"):
        validate_fsdp_cfg(bad_str_cfg)

    for bad_entries in ([""], ["   "], [123]):
        bad_entry_cfg = _base_fsdp_cfg(fp32_modules=bad_entries)
        bad_entry_cfg.fsdp_config.strategy = "fsdp2"
        with pytest.raises(ValueError, match="non-empty strings"):
            validate_fsdp_cfg(bad_entry_cfg)

    from rlinf.config import validate_rollout_cfg

    bad_rollout_cfg = OmegaConf.create(
        {
            "model": {"model_type": "qwen2.5", "model_path": "/tmp/m"},
            "rollout_backend": "sglang",
            "sync_fp32_modules": "visual",
            "sglang": {},
        }
    )
    with pytest.raises(ValueError, match="sequence"):
        validate_rollout_cfg(bad_rollout_cfg, OmegaConf.create({}))

    bad_tf32_cfg = _base_fsdp_cfg(fp32_modules_tf32="false")
    bad_tf32_cfg.fsdp_config.strategy = "fsdp2"
    with pytest.raises(ValueError, match="boolean or None"):
        validate_fsdp_cfg(bad_tf32_cfg)

    valid_cfg = _base_fsdp_cfg(
        fp32_modules=["visual"], fp32_residual=True, fp32_modules_tf32=None
    )
    valid_cfg.fsdp_config.strategy = "fsdp2"
    validate_fsdp_cfg(valid_cfg)

    # FSDP2Strategy leaves global allow_tf32 untouched when fp32_modules_tf32 is None,
    # and updates it only when explicitly configured.
    import rlinf.hybrid_engines.fsdp.strategy.fsdp2 as fsdp2_mod

    monkeypatch.setattr(fsdp2_mod, "apply_fsdp2_to_model", lambda **kw: kw["module"])
    orig_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        strat_cfg = OmegaConf.create(
            {
                "fsdp_config": {
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "fp32_modules": ["visual"],
                    },
                    "cpu_offload": False,
                    "offload_pin_memory": False,
                    "reshard_after_forward": True,
                }
            }
        )
        strat_default = FSDP2Strategy(
            cfg=strat_cfg,
            world_size=1,
            logger=logging.getLogger("test_fsdp2_tf32"),
        )
        strat_default.wrap_model(model_b, device_mesh=None)
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

        strat_cfg.fsdp_config.mixed_precision.fp32_modules_tf32 = False
        strat_default.wrap_model(model_b, device_mesh=None)
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False

        # Also works when FSDP2Strategy has logger=None (the default).
        strat_no_logger = FSDP2Strategy(cfg=strat_cfg, world_size=1, logger=None)
        strat_no_logger.wrap_model(model_b, device_mesh=None)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32


@pytest.mark.cpu_only
def test_grpo_dynamic_advantages_std_floor():
    from rlinf.algorithms.advantages import compute_grpo_dynamic_advantages
    from rlinf.algorithms.utils import build_dynamic_advantage_kwargs

    rewards = torch.tensor([0.0, 0.01, 0.0, 0.0], dtype=torch.float32)
    loss_mask = [torch.tensor([False, True, True], dtype=torch.bool) for _ in range(4)]
    idx_to_traj = [0, 1, 2, 3]

    unfloored, _ = compute_grpo_dynamic_advantages(
        rewards=rewards,
        loss_mask=loss_mask,
        group_size=4,
        idx_to_traj=idx_to_traj,
        advantage_mode="trajectory",
        grpo_std_floor=0.0,
    )
    floored, _ = compute_grpo_dynamic_advantages(
        rewards=rewards,
        loss_mask=loss_mask,
        group_size=4,
        idx_to_traj=idx_to_traj,
        advantage_mode="trajectory",
        grpo_std_floor=0.25,
    )
    assert abs(floored[1][1].item()) < abs(unfloored[1][1].item()) * 0.1
    assert floored[1][1].item() == pytest.approx(
        (0.01 - 0.0025) / (0.25 + 1e-6), rel=1e-4
    )

    kwargs = build_dynamic_advantage_kwargs(
        {
            "rewards": rewards,
            "response_mask": loss_mask,
            "idx_to_traj": idx_to_traj,
        },
        {"adv_type": "grpo_dynamic", "group_size": 4, "grpo_std_floor": 0.25},
        task_type="reasoning",
    )
    assert kwargs["grpo_std_floor"] == pytest.approx(0.25)

    with pytest.raises(ValueError, match="non-negative"):
        compute_grpo_dynamic_advantages(
            rewards=rewards,
            loss_mask=loss_mask,
            group_size=4,
            idx_to_traj=idx_to_traj,
            grpo_std_floor=-0.1,
        )

    # build_dynamic_advantage_kwargs tolerates explicit grpo_std_floor: None.
    kwargs_none = build_dynamic_advantage_kwargs(
        {
            "rewards": rewards,
            "response_mask": loss_mask,
            "idx_to_traj": idx_to_traj,
        },
        {"adv_type": "grpo", "group_size": 4, "grpo_std_floor": None},
        task_type="reasoning",
    )
    assert "grpo_std_floor" not in kwargs_none

    # adv_type="grpo" respects grpo_std_floor on both dynamic TokenRows and dense tensors.
    from rlinf.algorithms.registry import calculate_adv_and_returns

    grpo_dyn_unfloored, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=rewards,
        loss_mask=loss_mask,
        group_size=4,
        idx_to_traj=idx_to_traj,
        advantage_mode="trajectory",
        grpo_std_floor=0.0,
    )
    grpo_dyn_floored, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=rewards,
        loss_mask=loss_mask,
        group_size=4,
        idx_to_traj=idx_to_traj,
        advantage_mode="trajectory",
        grpo_std_floor=0.25,
    )
    assert (
        abs(grpo_dyn_floored[1][1].item()) < abs(grpo_dyn_unfloored[1][1].item()) * 0.1
    )
    assert grpo_dyn_floored[1][1].item() == pytest.approx(
        (0.01 - 0.0025) / (0.25 + 1e-6), rel=1e-4
    )

    dense_mask = torch.ones((4, 2), dtype=torch.float32)
    grpo_dense_unfloored, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=rewards,
        loss_mask=dense_mask,
        group_size=4,
        grpo_std_floor=0.0,
    )
    grpo_dense_floored, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=rewards,
        loss_mask=dense_mask,
        group_size=4,
        grpo_std_floor=0.25,
    )
    assert (
        abs(grpo_dense_floored[1, 0].item())
        < abs(grpo_dense_unfloored[1, 0].item()) * 0.1
    )
    assert grpo_dense_floored[1, 0].item() == pytest.approx(
        (0.01 - 0.0025) / (0.25 + 1e-6), rel=1e-4
    )

    # Dense single-turn callers (e.g. fsdp_actor_worker) pass grpo_std_floor via algorithm_cfg.
    grpo_dense_cfg_floored, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=rewards,
        loss_mask=dense_mask,
        group_size=4,
        algorithm_cfg={"grpo_std_floor": 0.25},
    )
    assert torch.allclose(grpo_dense_cfg_floored, grpo_dense_floored)


@pytest.mark.cpu_only
def test_fp32_head_handles_2d_flattened_lm_head_input():
    from contextlib import nullcontext
    from types import SimpleNamespace

    from rlinf.hybrid_engines.fsdp.fp32_head import forward_chunked_fp32_head

    class _FlatHeadLM(nn.Module):
        def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
            super().__init__()
            self.model = nn.Embedding(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self.seen_shapes: list[tuple[int, ...]] = []

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, use_cache=False):
            h = self.model(input_ids)
            flat = h.reshape(-1, h.shape[-1])
            self.seen_shapes.append(tuple(flat.shape))
            out = self.lm_head(flat)
            return SimpleNamespace(logits=out)

    torch.manual_seed(7)
    model = _FlatHeadLM()
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
    b_idx = torch.tensor([0, 0, 1], dtype=torch.long)
    p_idx = torch.tensor([0, 2, 1], dtype=torch.long)
    tgt = torch.tensor([2, 4, 7], dtype=torch.long)

    ref_h = model.model(input_ids)
    ref_logits = model.lm_head(ref_h[b_idx, p_idx]).float()
    ref_lp = (
        torch.log_softmax(ref_logits, dim=-1).gather(1, tgt.unsqueeze(-1)).squeeze(-1)
    )

    sel_lp, sel_ent, _ = forward_chunked_fp32_head(
        model,
        {"input_ids": input_ids},
        batch_indices=b_idx,
        predict_positions=p_idx,
        target_ids=tgt,
        temperature=1.0,
        amp_context=nullcontext(),
        calculate_entropy=True,
    )
    assert sel_ent is not None
    assert torch.allclose(sel_lp, ref_lp, atol=1e-5, rtol=1e-5)
    sel_lp.sum().backward()
    assert model.lm_head.weight.grad is not None


def _fsdp2_fp32_head_and_residual_norm_worker(
    rank: int, world_size: int, store_path: str
):
    import warnings
    from contextlib import nullcontext
    from datetime import timedelta
    from types import SimpleNamespace

    from torch.distributed.device_mesh import init_device_mesh

    from rlinf.hybrid_engines.fsdp import (
        FSDPModule,
        MixedPrecisionPolicy,
        OffloadPolicy,
    )
    from rlinf.hybrid_engines.fsdp.fp32_head import forward_chunked_fp32_head
    from rlinf.hybrid_engines.fsdp.utils import (
        apply_fsdp2_to_model,
        install_fp32_residual_stream,
    )

    class _ToyRotary(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            cos = torch.ones_like(x)
            sin = torch.zeros_like(x)
            return cos, sin

    class _ToyBlock(nn.Module):
        def __init__(self, hidden: int, norm_cls: type[nn.Module]) -> None:
            super().__init__()
            self.input_layernorm = norm_cls(hidden)
            self.rotary_emb = _ToyRotary()
            self.proj = nn.Linear(hidden, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.input_layernorm(x)
            cos, _sin = self.rotary_emb(h)
            assert cos.dtype == h.dtype, f"rotary {cos.dtype} != norm {h.dtype}"
            return x + self.proj(h * cos).to(dtype=x.dtype)

    class _ToyBackbone(nn.Module):
        def __init__(
            self,
            vocab: int,
            hidden: int,
            norm_cls: type[nn.Module],
            num_layers: int = 1,
        ) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList(
                [_ToyBlock(hidden, norm_cls) for _ in range(num_layers)]
            )
            self.norm = norm_cls(hidden)

        def get_input_embeddings(self):
            return self.embed_tokens

        def forward(self, input_ids: torch.Tensor):
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return (self.norm(h),)

    class _ToyFSDP2LM(nn.Module):
        def __init__(
            self,
            norm_cls: type[nn.Module],
            vocab: int = 16,
            hidden: int = 8,
            num_layers: int = 1,
        ) -> None:
            super().__init__()
            self.model = _ToyBackbone(vocab, hidden, norm_cls, num_layers=num_layers)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = self.model(input_ids)[0]
            return SimpleNamespace(logits=self.lm_head(h))

    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("fsdp",))
        input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
        b_idx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        p_idx = torch.tensor([0, 2, 1, 2], dtype=torch.long)
        tgt = torch.tensor([2, 4, 7, 8], dtype=torch.long)

        # Case 1: lm_head itself is an FSDPModule (e.g. fp32_modules=("lm_head",))
        # with reshard_after_forward=True — forward and backward succeed without DTensor mismatch.
        torch.manual_seed(11)
        m_head = _ToyFSDP2LM(nn.LayerNorm)
        mp_bf16 = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=True,
        )
        mp_fp32 = MixedPrecisionPolicy(
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            cast_forward_inputs=True,
        )
        apply_fsdp2_to_model(
            module=m_head,
            config={"wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyBlock"]}},
            device_mesh=mesh,
            mp_policy=mp_bf16,
            offload_policy=OffloadPolicy(),
            reshard_after_forward=True,
            fp32_modules=("lm_head",),
            fp32_mp_policy=mp_fp32,
        )
        assert isinstance(m_head.lm_head, FSDPModule)
        sel_lp, sel_ent, _ = forward_chunked_fp32_head(
            m_head,
            {"input_ids": input_ids},
            batch_indices=b_idx,
            predict_positions=p_idx,
            target_ids=tgt,
            temperature=1.0,
            amp_context=nullcontext(),
            calculate_entropy=True,
        )
        assert sel_lp.shape == (4,) and sel_ent is not None
        (sel_lp.sum() + sel_ent.sum()).backward()
        assert m_head.lm_head.weight.grad is not None
        assert torch.isfinite(m_head.lm_head.weight.grad.to_local()).all()

        # Case 2: install_fp32_residual_stream under FSDP2 (param_dtype=bf16,
        # cast_forward_inputs=False) works cleanly for both nn.LayerNorm and nn.RMSNorm
        # without mixed-dtype crashes or RMSNorm fused-kernel fallback warnings.
        for norm_cls in (nn.LayerNorm, nn.RMSNorm):
            torch.manual_seed(19)
            m_res = _ToyFSDP2LM(norm_cls)
            res_norms = install_fp32_residual_stream(
                m_res, compute_dtype=torch.bfloat16
            )
            mp_res = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                cast_forward_inputs=False,
            )
            apply_fsdp2_to_model(
                module=m_res,
                config={
                    "wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyBlock"]}
                },
                device_mesh=mesh,
                mp_policy=mp_res,
                offload_policy=OffloadPolicy(),
                reshard_after_forward=True,
                residual_fp32_norms=res_norms,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                lp, ent, _ = forward_chunked_fp32_head(
                    m_res,
                    {"input_ids": input_ids},
                    batch_indices=b_idx,
                    predict_positions=p_idx,
                    target_ids=tgt,
                    temperature=1.0,
                    amp_context=nullcontext(),
                    calculate_entropy=True,
                )
                (lp.sum() + ent.sum()).backward()
            mismatch_warns = [
                str(w.message)
                for w in caught
                if "Mismatch dtype between input and weight" in str(w.message)
            ]
            assert not mismatch_warns, mismatch_warns
            assert m_res.model.layers[0].input_layernorm.weight.grad is not None
            assert torch.isfinite(
                m_res.model.layers[0].input_layernorm.weight.grad.to_local()
            ).all()

        # Case 3 (F9): fp32_residual=True combined with text-backbone fp32_modules
        # skips compute_dtype downcast hooks on norms/rotary inside matched subtrees
        # so FP32 layers and BF16 layers coexist cleanly under FSDP2.
        torch.manual_seed(29)
        m_mix = _ToyFSDP2LM(nn.RMSNorm, num_layers=2)
        mix_norms = install_fp32_residual_stream(
            m_mix,
            compute_dtype=torch.bfloat16,
            fp32_modules=("layers.0",),
        )
        assert not getattr(
            m_mix.model.layers[0].input_layernorm,
            "_rlinf_fp32_residual_norm_hooked",
            False,
        )
        assert not getattr(
            m_mix.model.layers[0].rotary_emb,
            "_rlinf_fp32_residual_rotary_hooked",
            False,
        )
        assert getattr(
            m_mix.model.layers[1].input_layernorm,
            "_rlinf_fp32_residual_norm_hooked",
            False,
        )
        assert m_mix.model.layers[0].input_layernorm not in mix_norms
        assert m_mix.model.layers[1].input_layernorm in mix_norms
        mp_res = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=False,
        )
        apply_fsdp2_to_model(
            module=m_mix,
            config={"wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyBlock"]}},
            device_mesh=mesh,
            mp_policy=mp_res,
            offload_policy=OffloadPolicy(),
            reshard_after_forward=True,
            fp32_modules=("layers.0",),
            fp32_mp_policy=mp_fp32,
            residual_fp32_norms=mix_norms,
        )
        lp_mix, ent_mix, _ = forward_chunked_fp32_head(
            m_mix,
            {"input_ids": input_ids},
            batch_indices=b_idx,
            predict_positions=p_idx,
            target_ids=tgt,
            temperature=1.0,
            amp_context=torch.amp.autocast("cpu", dtype=torch.bfloat16),
            calculate_entropy=True,
        )
        assert lp_mix.dtype == torch.float32 and ent_mix is not None
        (lp_mix.sum() + ent_mix.sum()).backward()
        for layer_idx in (0, 1):
            grad = m_mix.model.layers[layer_idx].proj.weight.grad
            assert grad is not None
            assert torch.isfinite(grad.to_local()).all()

        # Skipping all layers via fp32_modules=("layers",) should not falsely
        # report an unsupported architecture.
        m_all_fp32 = _ToyFSDP2LM(nn.LayerNorm, num_layers=1)
        install_fp32_residual_stream(
            m_all_fp32,
            compute_dtype=torch.bfloat16,
            fp32_modules=("layers",),
        )
        assert not getattr(
            m_all_fp32.model.layers[0].input_layernorm,
            "_rlinf_fp32_residual_norm_hooked",
            False,
        )

        # Case 4 (F13): fp32_residual=True must keep cast_forward_inputs=True on
        # non-text VLM vision towers (BF16) while keeping text_backbone uncast.
        from omegaconf import OmegaConf

        from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy

        class _ToyVisionBlock(nn.Module):
            def __init__(self, hidden: int) -> None:
                super().__init__()
                self.norm1 = nn.LayerNorm(hidden)
                self.proj = nn.Linear(hidden, hidden, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.proj(self.norm1(x))

        class _ToyVisionTower(nn.Module):
            def __init__(self, hidden: int) -> None:
                super().__init__()
                self.patch_embed = nn.Linear(hidden, hidden, bias=False)
                self.blocks = nn.ModuleList([_ToyVisionBlock(hidden)])

            def forward(self, pv: torch.Tensor) -> torch.Tensor:
                # Simulate Qwen3VL fast_pos_embed_interpolate promoting to FP32.
                h = self.patch_embed(pv).float()
                for blk in self.blocks:
                    h = blk(h)
                return h

        class _ToyVLM(nn.Module):
            def __init__(
                self,
                vocab: int = 16,
                hidden: int = 8,
                *,
                expect_fp32_residual: bool = True,
            ) -> None:
                super().__init__()
                self._expect_fp32_residual = expect_fp32_residual
                self.visual = _ToyVisionTower(hidden)
                self.language_model = _ToyBackbone(vocab, hidden, nn.RMSNorm)
                self.lm_head = nn.Linear(hidden, vocab, bias=False)

            def get_input_embeddings(self):
                return self.language_model.embed_tokens

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids: torch.Tensor, pixel_values: torch.Tensor):
                vis = self.visual(pixel_values)
                h = self.language_model.embed_tokens(input_ids)
                expected_h_dtype = (
                    torch.float32 if self._expect_fp32_residual else torch.bfloat16
                )
                assert h.dtype == expected_h_dtype
                h = h + vis.to(dtype=h.dtype)
                for layer in self.language_model.layers:
                    h = layer(h)
                h = self.language_model.norm(h)
                return SimpleNamespace(logits=self.lm_head(h))

        torch.manual_seed(31)
        m_vlm = _ToyVLM()
        vlm_cfg = OmegaConf.create(
            {
                "fsdp_config": {
                    "cpu_offload": False,
                    "offload_pin_memory": False,
                    "reshard_after_forward": True,
                    "wrap_policy": {
                        "transformer_layer_cls_to_wrap": [
                            "_ToyVisionBlock",
                            "_ToyBlock",
                        ]
                    },
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "fp32_residual": True,
                    },
                }
            }
        )
        vlm_strategy = FSDP2Strategy(cfg=vlm_cfg, world_size=world_size, dp_group=None)
        vlm_strategy.wrap_model(m_vlm, device_mesh=mesh)
        for pv_dtype in (torch.float32, torch.bfloat16):
            m_vlm.zero_grad()
            pv = torch.randn(2, 4, 8, dtype=pv_dtype)
            out_vlm = m_vlm(input_ids=input_ids, pixel_values=pv)
            out_vlm.logits.sum().backward()
            assert m_vlm.visual.blocks[0].norm1.weight.grad is not None
            assert m_vlm.language_model.layers[0].proj.weight.grad is not None

        # Case 5 (F14): Intra-layer fp32_modules=("layers.0.self_attn",) under
        # fp32_residual=False must cast output back to BF16 for sibling BF16 mlp.
        class _ToySelfAttn(nn.Module):
            def __init__(self, hidden: int) -> None:
                super().__init__()
                self.q_proj = nn.Linear(hidden, hidden, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                assert x.dtype == torch.float32
                return self.q_proj(x)

        class _ToyDecoderLayer(nn.Module):
            def __init__(self, hidden: int) -> None:
                super().__init__()
                self.input_layernorm = nn.RMSNorm(hidden)
                self.self_attn = _ToySelfAttn(hidden)
                self.post_attention_layernorm = nn.RMSNorm(hidden)
                self.mlp = nn.Linear(hidden, hidden, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = x + self.self_attn(self.input_layernorm(x))
                return x + self.mlp(self.post_attention_layernorm(x))

        class _ToyIntraLayerLM(nn.Module):
            def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, hidden)
                self.layers = nn.ModuleList([_ToyDecoderLayer(hidden)])
                self.norm = nn.RMSNorm(hidden)
                self.lm_head = nn.Linear(hidden, vocab, bias=False)

            def get_input_embeddings(self):
                return self.embed_tokens

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids: torch.Tensor):
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return SimpleNamespace(logits=self.lm_head(self.norm(h)))

        torch.manual_seed(37)
        m_intra = _ToyIntraLayerLM()
        intra_cfg = OmegaConf.create(
            {
                "fsdp_config": {
                    "cpu_offload": False,
                    "offload_pin_memory": False,
                    "reshard_after_forward": True,
                    "wrap_policy": {
                        "transformer_layer_cls_to_wrap": ["_ToyDecoderLayer"]
                    },
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "fp32_residual": False,
                        "fp32_modules": ["layers.0.self_attn"],
                    },
                }
            }
        )
        intra_strategy = FSDP2Strategy(
            cfg=intra_cfg, world_size=world_size, dp_group=None
        )
        intra_strategy.wrap_model(m_intra, device_mesh=mesh)
        out_intra = m_intra(input_ids)
        out_intra.logits.sum().backward()
        assert m_intra.layers[0].self_attn.q_proj.weight.grad is not None
        assert m_intra.layers[0].mlp.weight.grad is not None

        # Case 6 (F15): fp32_residual=True + fp32_modules=("norm",) (lm_head stays BF16)
        # works cleanly for both standard forward (use_fp32_head=False) and chunked fp32 head.
        torch.manual_seed(41)
        m_norm = _ToyFSDP2LM(nn.RMSNorm)
        norm_cfg = OmegaConf.create(
            {
                "fsdp_config": {
                    "cpu_offload": False,
                    "offload_pin_memory": False,
                    "reshard_after_forward": True,
                    "wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyBlock"]},
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "fp32_residual": True,
                        "fp32_modules": ["norm"],
                    },
                }
            }
        )
        norm_strategy = FSDP2Strategy(
            cfg=norm_cfg, world_size=world_size, dp_group=None
        )
        norm_strategy.wrap_model(m_norm, device_mesh=mesh)
        m_norm(input_ids).logits.sum().backward()
        m_norm.zero_grad()
        lp_norm, ent_norm, _ = forward_chunked_fp32_head(
            m_norm,
            {"input_ids": input_ids},
            batch_indices=b_idx,
            predict_positions=p_idx,
            target_ids=tgt,
            temperature=1.0,
            amp_context=nullcontext(),
            calculate_entropy=True,
        )
        assert lp_norm.dtype == torch.float32 and ent_norm is not None
        lp_norm.sum().backward()
        assert m_norm.lm_head.weight.grad is not None

        # Case 7 (F18): fp32_modules=("layers",) targeting an nn.ModuleList container
        # under real 2-rank FSDP2 must expand to callable children (never wrapping
        # ModuleList itself) for both fp32_residual=False and fp32_residual=True.
        for use_res in (False, True):
            torch.manual_seed(43)
            m_ml = _ToyFSDP2LM(nn.RMSNorm, num_layers=2)
            ml_cfg = OmegaConf.create(
                {
                    "fsdp_config": {
                        "cpu_offload": False,
                        "offload_pin_memory": False,
                        "reshard_after_forward": True,
                        "wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyBlock"]},
                        "mixed_precision": {
                            "param_dtype": "bf16",
                            "reduce_dtype": "fp32",
                            "fp32_residual": use_res,
                            "fp32_modules": ["layers"],
                        },
                    }
                }
            )
            ml_strategy = FSDP2Strategy(
                cfg=ml_cfg, world_size=world_size, dp_group=None
            )
            ml_strategy.wrap_model(m_ml, device_mesh=mesh)
            assert not isinstance(m_ml.model.layers, FSDPModule)
            assert isinstance(m_ml.model.layers[0], FSDPModule)
            assert isinstance(m_ml.model.layers[1], FSDPModule)
            seen_layer_dtypes: list[torch.dtype] = []
            inter_layer_outputs: list[torch.Tensor] = []
            h0 = m_ml.model.layers[0].proj.register_forward_pre_hook(
                lambda _m, args: seen_layer_dtypes.append(args[0].dtype)
            )
            h_out0 = m_ml.model.layers[0].register_forward_hook(
                lambda _m, _args, out: inter_layer_outputs.append(out.detach().clone())
            )
            try:
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    out_ml = m_ml(input_ids)
                out_ml.logits.sum().backward()
            finally:
                h0.remove()
                h_out0.remove()
            assert seen_layer_dtypes == [torch.float32]
            # C3: consecutive FP32 ModuleList layers keep pure FP32 between
            # layers[0] and layers[1] even when fp32_residual=False.
            assert len(inter_layer_outputs) == 1
            assert inter_layer_outputs[0].dtype == torch.float32
            assert m_ml.model.layers[0].proj.weight.grad is not None
            assert m_ml.model.layers[1].proj.weight.grad is not None
            assert m_ml.lm_head.weight.grad is not None

        # Case 8 (F19): Real 2-rank FSDP2 VLM with fp32_modules=("visual",) preserves
        # exact FP32 pixel_values at visual.patch_embed (no root BF16 truncation), AND
        # with fp32_modules=("layers.0",) keeps non-FP32 BF16 visual casting FP32 inputs.
        pv_exact = torch.full((2, 4, 8), 1.0001234, dtype=torch.float32)
        for use_res in (False, True):
            torch.manual_seed(47)
            m_vlm_fp32 = _ToyVLM(expect_fp32_residual=use_res)
            vlm_fp32_cfg = OmegaConf.create(
                {
                    "fsdp_config": {
                        "cpu_offload": False,
                        "offload_pin_memory": False,
                        "reshard_after_forward": True,
                        "wrap_policy": {
                            "transformer_layer_cls_to_wrap": [
                                "_ToyVisionBlock",
                                "_ToyBlock",
                            ]
                        },
                        "mixed_precision": {
                            "param_dtype": "bf16",
                            "reduce_dtype": "fp32",
                            "fp32_residual": use_res,
                            "fp32_modules": ["visual"],
                        },
                    }
                }
            )
            vlm_fp32_strategy = FSDP2Strategy(
                cfg=vlm_fp32_cfg, world_size=world_size, dp_group=None
            )
            vlm_fp32_strategy.wrap_model(m_vlm_fp32, device_mesh=mesh)
            captured_pv: list[torch.Tensor] = []
            h_pv = m_vlm_fp32.visual.patch_embed.register_forward_pre_hook(
                lambda _m, args: captured_pv.append(args[0].detach().clone())
            )
            try:
                out_vlm_fp32 = m_vlm_fp32(input_ids=input_ids, pixel_values=pv_exact)
                out_vlm_fp32.logits.sum().backward()
            finally:
                h_pv.remove()
            assert len(captured_pv) == 1
            assert captured_pv[0].dtype == torch.float32
            assert torch.equal(captured_pv[0], pv_exact)
            assert m_vlm_fp32.visual.patch_embed.weight.grad is not None
            assert m_vlm_fp32.language_model.layers[0].proj.weight.grad is not None

        torch.manual_seed(53)
        m_vlm_bf16_vis = _ToyVLM(expect_fp32_residual=False)
        vlm_bf16_vis_cfg = OmegaConf.create(
            {
                "fsdp_config": {
                    "cpu_offload": False,
                    "offload_pin_memory": False,
                    "reshard_after_forward": True,
                    "wrap_policy": {
                        "transformer_layer_cls_to_wrap": [
                            "_ToyVisionBlock",
                            "_ToyBlock",
                        ]
                    },
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "fp32_residual": False,
                        "fp32_modules": ["layers.0"],
                    },
                }
            }
        )
        FSDP2Strategy(
            cfg=vlm_bf16_vis_cfg, world_size=world_size, dp_group=None
        ).wrap_model(m_vlm_bf16_vis, device_mesh=mesh)
        assert isinstance(m_vlm_bf16_vis.visual, FSDPModule)
        out_vlm_bf16 = m_vlm_bf16_vis(input_ids=input_ids, pixel_values=pv_exact)
        out_vlm_bf16.logits.sum().backward()
        assert m_vlm_bf16_vis.visual.patch_embed.weight.grad is not None
        assert m_vlm_bf16_vis.language_model.layers[0].proj.weight.grad is not None

        # Case 9 (F20): fp32_residual=True + fp32_modules=("input_layernorm",) or
        # fp32_modules=("rotary_emb",) (shared backbone-level rotary_emb) must keep
        # compute_dtype downcast hooks when the enclosing/consuming BF16 layer is NOT
        # in fp32_modules, avoiding mixed-dtype crashes in BF16 linear/attention ops.
        class _SharedRotary(nn.Module):
            def __init__(self, hidden: int) -> None:
                super().__init__()
                self.register_buffer(
                    "inv_freq", torch.ones(hidden, dtype=torch.float32)
                )

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                cos = torch.ones_like(x) * self.inv_freq
                sin = torch.zeros_like(x) * self.inv_freq
                return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

        class _RotaryDecoderLayer(nn.Module):
            def __init__(self, hidden: int) -> None:
                super().__init__()
                self.input_layernorm = nn.RMSNorm(hidden)
                self.q_proj = nn.Linear(hidden, hidden, bias=False)
                self.o_proj = nn.Linear(hidden, hidden, bias=False)

            def forward(
                self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
            ) -> torch.Tensor:
                normed = self.input_layernorm(x)
                q = self.q_proj(normed)
                # Mirrors apply_rotary_pos_emb: BF16 q * FP32 cos would promote to
                # FP32 and crash BF16 o_proj unless rotary_emb downcasts to BF16.
                q_rot = q * cos + q * sin
                return x + self.o_proj(q_rot)

        class _SharedRotaryBackbone(nn.Module):
            def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, hidden)
                self.rotary_emb = _SharedRotary(hidden)
                self.layers = nn.ModuleList(
                    [_RotaryDecoderLayer(hidden), _RotaryDecoderLayer(hidden)]
                )
                self.norm = nn.RMSNorm(hidden)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.embed_tokens(input_ids)
                cos, sin = self.rotary_emb(h)
                for layer in self.layers:
                    h = layer(h, cos, sin)
                return self.norm(h)

        class _SharedRotaryLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = _SharedRotaryBackbone()
                self.lm_head = nn.Linear(8, 16, bias=False)

            def get_input_embeddings(self):
                return self.model.embed_tokens

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids: torch.Tensor):
                return SimpleNamespace(logits=self.lm_head(self.model(input_ids)))

        for target_mod in ("input_layernorm", "rotary_emb"):
            torch.manual_seed(59)
            m_f20 = _SharedRotaryLM()
            f20_cfg = OmegaConf.create(
                {
                    "fsdp_config": {
                        "cpu_offload": False,
                        "offload_pin_memory": False,
                        "reshard_after_forward": True,
                        "wrap_policy": {
                            "transformer_layer_cls_to_wrap": ["_RotaryDecoderLayer"]
                        },
                        "mixed_precision": {
                            "param_dtype": "bf16",
                            "reduce_dtype": "fp32",
                            "fp32_residual": True,
                            "fp32_modules": [target_mod],
                        },
                    }
                }
            )
            FSDP2Strategy(cfg=f20_cfg, world_size=world_size, dp_group=None).wrap_model(
                m_f20, device_mesh=mesh
            )
            out_f20 = m_f20(input_ids)
            out_f20.logits.sum().backward()
            assert m_f20.model.layers[0].input_layernorm.weight.grad is not None
            assert m_f20.model.layers[0].o_proj.weight.grad is not None
            assert m_f20.lm_head.weight.grad is not None

        # Case 10 (C1 + M3): fp32_residual=True + sub-layer FP32 targets inside
        # BF16 layers (Qwen3.5-style linear_attn.norm matched by fp32_modules=("norm",),
        # and q_proj) AND aliased rotary_emb shared across BF16 layer 0 & FP32 layer 1.
        class _GdnLikeAttn(nn.Module):
            def __init__(self, hidden: int, rotary: nn.Module) -> None:
                super().__init__()
                self.rotary_emb = rotary
                self.q_proj = nn.Linear(hidden, hidden, bias=False)
                self.norm = nn.RMSNorm(hidden)
                self.out_proj = nn.Linear(hidden, hidden, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                q = self.q_proj(x)
                cos, sin = self.rotary_emb(x)
                q = q * cos + q * sin
                return self.out_proj(self.norm(q))

        class _GdnDecoderLayer(nn.Module):
            def __init__(self, hidden: int, rotary: nn.Module) -> None:
                super().__init__()
                self.input_layernorm = nn.RMSNorm(hidden)
                self.linear_attn = _GdnLikeAttn(hidden, rotary)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.linear_attn(self.input_layernorm(x))

        class _GdnBackbone(nn.Module):
            def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, hidden)
                shared_rotary = _SharedRotary(hidden)
                self.layers = nn.ModuleList(
                    [
                        _GdnDecoderLayer(hidden, shared_rotary),
                        _GdnDecoderLayer(hidden, shared_rotary),
                    ]
                )
                self.norm = nn.RMSNorm(hidden)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return self.norm(h)

        class _GdnLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = _GdnBackbone()
                self.lm_head = nn.Linear(8, 16, bias=False)

            def get_input_embeddings(self):
                return self.model.embed_tokens

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids: torch.Tensor):
                return SimpleNamespace(logits=self.lm_head(self.model(input_ids)))

        for fp32_mods in (["norm"], ["q_proj"], ["layers.1"]):
            torch.manual_seed(61)
            m_gdn = _GdnLM()
            gdn_cfg = OmegaConf.create(
                {
                    "fsdp_config": {
                        "cpu_offload": False,
                        "offload_pin_memory": False,
                        "reshard_after_forward": True,
                        "wrap_policy": {
                            "transformer_layer_cls_to_wrap": ["_GdnDecoderLayer"]
                        },
                        "mixed_precision": {
                            "param_dtype": "bf16",
                            "reduce_dtype": "fp32",
                            "fp32_residual": True,
                            "fp32_modules": fp32_mods,
                        },
                    }
                }
            )
            FSDP2Strategy(cfg=gdn_cfg, world_size=world_size, dp_group=None).wrap_model(
                m_gdn, device_mesh=mesh
            )
            out_gdn = m_gdn(input_ids)
            out_gdn.logits.sum().backward()
            assert m_gdn.model.layers[0].linear_attn.out_proj.weight.grad is not None
            assert m_gdn.model.layers[1].linear_attn.out_proj.weight.grad is not None
            assert m_gdn.lm_head.weight.grad is not None
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.cpu_only
def test_fsdp2_2rank_sharded_lm_head_and_fp32_residual_builtin_norms(tmp_path):
    store_path = str(tmp_path / "fsdp2_fp32_store")
    torch.multiprocessing.spawn(
        _fsdp2_fp32_head_and_residual_norm_worker,
        args=(2, store_path),
        nprocs=2,
        join=True,
    )


@pytest.mark.cpu_only
def test_fp32_head_disables_autocast_and_handles_not_implemented_out_dtype(monkeypatch):
    from types import SimpleNamespace

    from rlinf.hybrid_engines.fsdp import fp32_head as fp32_head_mod
    from rlinf.hybrid_engines.fsdp.fp32_head import (
        Fp32HeadLogProbs,
        _chunked_fp32_logprobs_no_grad,
        _fp32_addmm,
        _fp32_mm,
        forward_chunked_fp32_head,
    )

    torch.manual_seed(3)
    h = torch.randn(8, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, 32, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(0, 256, (8, 1), dtype=torch.long)

    ref_h = h.detach().clone().requires_grad_(True)
    ref_w = w.detach().clone().requires_grad_(True)
    ref_logits = ref_h.float() @ ref_w.float().t()
    ref_log_p = torch.log_softmax(ref_logits, dim=-1)
    ref_lp = ref_log_p.gather(1, ids)
    ref_ent = -(ref_log_p.exp() * ref_log_p).sum(-1)
    (ref_lp.sum() + 0.5 * ref_ent.sum()).backward()

    # Under active CPU BF16 autocast, fallback GEMMs must stay FP32 in both
    # forward (grad & no_grad) and backward.
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        mm_out = _fp32_mm(h.detach(), w.detach().t())
        assert mm_out.dtype == torch.float32
        assert torch.allclose(mm_out, ref_logits, atol=1e-5, rtol=1e-5)

        acc = torch.zeros(256, 32, dtype=torch.float32)
        _fp32_addmm(acc, torch.ones(256, 8, dtype=torch.bfloat16), h.detach())
        assert acc.dtype == torch.float32

        lp, ent = Fp32HeadLogProbs.apply(h, w, ids, 1.0)
        assert lp.dtype == torch.float32 and ent.dtype == torch.float32
        assert torch.allclose(lp, ref_lp, atol=1e-5, rtol=1e-5)
        assert torch.allclose(ent, ref_ent, atol=1e-5, rtol=1e-5)
        (lp.sum() + 0.5 * ent.sum()).backward()

        lp_ng = _chunked_fp32_logprobs_no_grad(h.detach(), w.detach(), ids, 1.0)
        assert lp_ng.dtype == torch.float32
        assert torch.allclose(lp_ng, ref_lp, atol=1e-5, rtol=1e-5)

    assert h.grad is not None and w.grad is not None
    assert torch.allclose(h.grad.float(), ref_h.grad.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(w.grad.float(), ref_w.grad.float(), atol=2e-2, rtol=2e-2)

    # Also verify forward_chunked_fp32_head stays FP32 with an active autocast amp_context.
    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Embedding(256, 32)
            self.lm_head = nn.Linear(32, 256, bias=False)

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, use_cache=False):
            # Mirror HF CausalLM forwards (e.g. Qwen2/Llama) that call .float() on lm_head output.
            return SimpleNamespace(logits=self.lm_head(self.model(input_ids)).float())

    torch.manual_seed(5)
    mini = _MiniLM().float()
    inp = torch.randint(0, 256, (2, 6), dtype=torch.long)
    b_idx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    p_idx = torch.tensor([0, 2, 1, 4], dtype=torch.long)
    tgt = torch.tensor([3, 7, 11, 15], dtype=torch.long)
    with torch.no_grad():
        ref_mini_h = mini.model(inp)[b_idx, p_idx].float()
        ref_mini_logits = ref_mini_h @ mini.lm_head.weight.float().t()
        ref_mini_lp = (
            torch.log_softmax(ref_mini_logits, dim=-1)
            .gather(1, tgt.unsqueeze(-1))
            .squeeze(-1)
        )
        ref_mini_ent = -(
            torch.softmax(ref_mini_logits, dim=-1)
            * torch.log_softmax(ref_mini_logits, dim=-1)
        ).sum(-1)

    sel_lp, sel_ent, _ = forward_chunked_fp32_head(
        mini,
        {"input_ids": inp},
        batch_indices=b_idx,
        predict_positions=p_idx,
        target_ids=tgt,
        temperature=1.0,
        amp_context=torch.amp.autocast("cpu", dtype=torch.bfloat16),
        calculate_entropy=True,
    )
    assert sel_ent is not None
    assert torch.allclose(sel_lp, ref_mini_lp, atol=1e-5, rtol=1e-5)
    assert torch.allclose(sel_ent, ref_mini_ent, atol=1e-5, rtol=1e-5)

    # Verify NotImplementedError from out_dtype kernels triggers the FP32 fallback cleanly.
    orig_mm = torch.mm
    orig_addmm = torch.addmm

    def _raise_ni_mm(*args, **kwargs):
        if "out_dtype" in kwargs:
            raise NotImplementedError("aten::mm.dtype unsupported")
        return orig_mm(*args, **kwargs)

    def _raise_ni_addmm(*args, **kwargs):
        if "out_dtype" in kwargs:
            raise NotImplementedError("aten::addmm.dtype unsupported")
        return orig_addmm(*args, **kwargs)

    monkeypatch.setattr(fp32_head_mod, "_supports_fp32_out_dtype", lambda _t: True)
    monkeypatch.setattr(torch, "mm", _raise_ni_mm)
    monkeypatch.setattr(torch, "addmm", _raise_ni_addmm)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        fb_mm = _fp32_mm(h.detach(), w.detach().t())
        assert fb_mm.dtype == torch.float32
        assert torch.allclose(fb_mm, ref_logits, atol=1e-5, rtol=1e-5)
        fb_acc = torch.zeros(256, 32, dtype=torch.float32)
        _fp32_addmm(fb_acc, torch.ones(256, 8, dtype=torch.bfloat16), h.detach())
        assert fb_acc.dtype == torch.float32


@pytest.mark.cpu_only
def test_send_hf_weights_and_bucketing_match_pre_rename_vlm_fp32_keys():
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    sent_buffers: list[dict[str, object]] = []

    class _RecordingManager(FSDPModelManager):
        def __init__(self, bucket_capacity: int) -> None:
            self.bucket_capacity = bucket_capacity
            self.device = torch.device("cpu")

        def send(self, buffer, dst_group_name, dst_rank, async_op=True):
            sent_buffers.append(buffer)

            class _Handle:
                def wait(self) -> None:
                    return None

            return _Handle()

    sd = {
        "model.visual.patch_embed.weight": torch.randn(4, 4, dtype=torch.float32),
        "model.language_model.layers.0.linear_attn.A_log": torch.randn(
            16, dtype=torch.float32
        ),
        "model.language_model.layers.1.linear_attn.dt_bias": torch.randn(
            16, dtype=torch.float32
        ),
        "model.language_model.layers.0.mlp.weight": torch.randn(
            4, 4, dtype=torch.float32
        ),
    }
    fp32_modules = (
        "model.visual",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.layers.1.linear_attn.dt_bias",
    )

    mgr = _RecordingManager(bucket_capacity=1024 * 1024)
    mgr.send_hf_weights(
        sd,
        dst_group_name="rollout",
        dst_ranks=[(0, 0)],
        dtype=torch.bfloat16,
        rename_vlm_keys=True,
        fp32_modules=fp32_modules,
    )
    assert len(sent_buffers) == 1
    buf = sent_buffers[0]
    assert buf["model.visual.patch_embed.weight"].dtype == torch.float32
    assert buf["model.layers.0.linear_attn.A_log"].dtype == torch.float32
    assert buf["model.layers.1.linear_attn.dt_bias"].dtype == torch.float32
    assert buf["model.layers.0.mlp.weight"].dtype == torch.bfloat16

    # Bucket sizing must also account for FP32 (4 bytes/elem) on pre-rename keys:
    # A_log (16 * 4 = 64B) + dt_bias (16 * 4 = 64B) > 96B -> must split into separate buckets,
    # whereas bf16 sizing (32B + 32B = 64B <= 96B) would have merged them into one.
    small_mgr = _RecordingManager(bucket_capacity=96)
    buckets = small_mgr.divide_model_to_bucket(
        {
            "model.visual.dummy": torch.zeros(1, dtype=torch.float32),
            "model.language_model.layers.0.linear_attn.A_log": torch.zeros(
                16, dtype=torch.float32
            ),
            "model.language_model.layers.1.linear_attn.dt_bias": torch.zeros(
                16, dtype=torch.float32
            ),
        },
        agent_and_has_visual=True,
        dtype=torch.bfloat16,
        fp32_modules=fp32_modules,
    )
    assert len(buckets) >= 2


@pytest.mark.cpu_only
def test_fp32_modules_sdpa_isolation_and_tied_weight_guard(monkeypatch):
    from types import SimpleNamespace

    from rlinf.hybrid_engines.fsdp import utils as fsdp_utils
    from rlinf.hybrid_engines.fsdp.utils import apply_fsdp2_to_model

    class _ToyAttn(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.config = cfg
            self.q = nn.Linear(8, 8, bias=False)

    class _ToyLayer(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.self_attn = _ToyAttn(cfg)

    class _ToyVLM(nn.Module):
        def __init__(self, *, tie_weights: bool = False) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                _attn_implementation="flash_attention_2",
                tie_word_embeddings=tie_weights,
            )
            self.visual = nn.Module()
            self.visual.config = SimpleNamespace(
                _attn_implementation="flash_attention_2"
            )
            self.visual.proj = nn.Linear(8, 8, bias=False)
            self.embed_tokens = nn.Embedding(16, 8)
            self.layers = nn.ModuleList(
                [_ToyLayer(self.config), _ToyLayer(self.config)]
            )
            self.lm_head = nn.Linear(8, 16, bias=False)
            if tie_weights:
                self.lm_head.weight = self.embed_tokens.weight

    sharded: list[tuple[nn.Module, object]] = []
    monkeypatch.setattr(
        fsdp_utils,
        "fully_shard",
        lambda mod, **kwargs: (sharded.append((mod, kwargs.get("mp_policy"))), mod)[1],
    )
    mp_bf16 = fsdp_utils.MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )
    mp_fp32 = fsdp_utils.MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )

    # Targeting whole decoder layer ("layers.0") must set child self_attn to SDPA
    # on a shallow copy without mutating shared model.config or layers.1.self_attn.
    m_layer = _ToyVLM(tie_weights=False)
    apply_fsdp2_to_model(
        module=m_layer,
        config={"wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyLayer"]}},
        device_mesh=None,
        mp_policy=mp_bf16,
        offload_policy=None,
        reshard_after_forward=True,
        fp32_modules=("layers.0",),
        fp32_mp_policy=mp_fp32,
    )
    assert m_layer.layers[0].self_attn.config._attn_implementation == "sdpa"
    assert m_layer.layers[0].self_attn.config is not m_layer.config
    assert m_layer.config._attn_implementation == "flash_attention_2"
    assert (
        m_layer.layers[1].self_attn.config._attn_implementation == "flash_attention_2"
    )

    # Targeting attention leaf directly ("layers.0.self_attn") must also isolate copy.
    m_attn = _ToyVLM(tie_weights=False)
    apply_fsdp2_to_model(
        module=m_attn,
        config={"wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyLayer"]}},
        device_mesh=None,
        mp_policy=mp_bf16,
        offload_policy=None,
        reshard_after_forward=True,
        fp32_modules=("layers.0.self_attn",),
        fp32_mp_policy=mp_fp32,
    )
    assert m_attn.layers[0].self_attn.config._attn_implementation == "sdpa"
    assert m_attn.config._attn_implementation == "flash_attention_2"
    assert m_attn.layers[1].self_attn.config._attn_implementation == "flash_attention_2"

    # Dedicated visual.config is not shared with non-FP32 modules -> updated cleanly.
    m_vis = _ToyVLM(tie_weights=False)
    apply_fsdp2_to_model(
        module=m_vis,
        config={"wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyLayer"]}},
        device_mesh=None,
        mp_policy=mp_bf16,
        offload_policy=None,
        reshard_after_forward=True,
        fp32_modules=("visual",),
        fp32_mp_policy=mp_fp32,
    )
    assert m_vis.visual.config._attn_implementation == "sdpa"
    assert m_vis.config._attn_implementation == "flash_attention_2"

    # Tied embeddings + fp32_modules=("lm_head",) must fail fast instead of splitting
    # a shared parameter across child/root FSDP2 units.
    m_tied = _ToyVLM(tie_weights=True)
    with pytest.raises(ValueError, match="tied parameters"):
        apply_fsdp2_to_model(
            module=m_tied,
            config={"wrap_policy": {"transformer_layer_cls_to_wrap": ["_ToyLayer"]}},
            device_mesh=None,
            mp_policy=mp_bf16,
            offload_policy=None,
            reshard_after_forward=True,
            fp32_modules=("lm_head",),
            fp32_mp_policy=mp_fp32,
        )


@pytest.mark.cpu_only
def test_fsdp2_strategy_fp32_residual_infers_compute_dtype_when_param_dtype_none(
    monkeypatch,
):
    from omegaconf import OmegaConf

    from rlinf.hybrid_engines.fsdp.strategy import fsdp2 as fsdp2_mod
    from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy

    seen_dtypes: list[torch.dtype] = []
    seen_norms: list[object] = []

    def _fake_install(model, *, compute_dtype, fp32_modules=None):
        del model, fp32_modules
        seen_dtypes.append(compute_dtype)
        return set()

    def _fake_apply(**kwargs):
        seen_norms.append(kwargs.get("residual_fp32_norms"))
        return kwargs["module"]

    monkeypatch.setattr(fsdp2_mod, "install_fp32_residual_stream", _fake_install)
    monkeypatch.setattr(fsdp2_mod, "apply_fsdp2_to_model", _fake_apply)

    for model_dtype, amp_cfg, expected_dtype in [
        (torch.float16, {"enabled": False, "precision": "bf16"}, torch.float16),
        (torch.float32, {"enabled": False, "precision": "bf16"}, torch.float32),
        (torch.float32, {"enabled": True, "precision": "fp16"}, torch.float16),
    ]:
        cfg = OmegaConf.create(
            {
                "fsdp_config": {
                    "cpu_offload": False,
                    "offload_pin_memory": False,
                    "reshard_after_forward": True,
                    "amp_autocast": amp_cfg,
                    "mixed_precision": {
                        "param_dtype": None,
                        "reduce_dtype": "fp32",
                        "fp32_residual": True,
                    },
                }
            }
        )
        strategy = FSDP2Strategy(cfg=cfg, world_size=1, dp_group=None)
        model = nn.Linear(4, 4, dtype=model_dtype)
        strategy.wrap_model(model, device_mesh=None)
        assert seen_dtypes[-1] == expected_dtype
        assert seen_norms[-1] == set()


@pytest.mark.cpu_only
def test_fp32_head_4hook_peft_non_dot_model_and_config_validation():
    from contextlib import nullcontext
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from rlinf.config import validate_fsdp_cfg
    from rlinf.hybrid_engines.fsdp.fp32_head import (
        forward_chunked_fp32_head,
        validate_fp32_head_model,
    )

    # Non-.model backbone (.transformer) + post-head logits.float().view(...) works
    # without needing a .model attribute and without leaking packed outputs to HF post-ops.
    class _TransformerLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace()
            self.transformer = nn.Embedding(17, 8)
            self.lm_head = nn.Linear(8, 17, bias=False)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(self, input_ids, **_kwargs):
            h = self.transformer(input_ids)
            logits = self.lm_head(h)
            # Exercise post-lm_head ops that would corrupt packed tensors if not intercepted.
            logits = logits.float().view(input_ids.shape[0], -1, 17)
            return SimpleNamespace(logits=logits)

    # PeftModel-like wrapper where `.model` is the outer adapter whose forward calls
    # lm_head before returning.
    class _PeftLikeWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.config = inner.config
            self.model = inner

        def get_output_embeddings(self) -> nn.Module:
            return self.model.get_output_embeddings()

        def forward(self, **kwargs):
            return self.model(**kwargs)

    torch.manual_seed(11)
    base_lm = _TransformerLM()
    peft_lm = _PeftLikeWrapper(base_lm)
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
    b_idx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    p_idx = torch.tensor([0, 2, 1, 2], dtype=torch.long)
    tgt = torch.tensor([2, 4, 7, 8], dtype=torch.long)

    ref_logits = base_lm(input_ids=input_ids).logits[b_idx, p_idx] / 1.5
    ref_log_p = torch.log_softmax(ref_logits, dim=-1)
    ref_lp = ref_log_p.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    ref_ent = -(ref_log_p.exp() * ref_log_p).sum(-1)

    for candidate in (base_lm, peft_lm):
        candidate.zero_grad()
        lp, ent, _ = forward_chunked_fp32_head(
            candidate,
            {"input_ids": input_ids},
            batch_indices=b_idx,
            predict_positions=p_idx,
            target_ids=tgt,
            temperature=1.5,
            amp_context=nullcontext(),
            calculate_entropy=True,
        )
        assert torch.allclose(lp, ref_lp, atol=1e-5, rtol=1e-5)
        assert ent is not None and torch.allclose(ent, ref_ent, atol=1e-5, rtol=1e-5)
        (lp.sum() + ent.sum()).backward()
        assert base_lm.lm_head.weight.grad is not None
        assert base_lm.transformer.weight.grad is not None

    # Rejects Gemma softcapping, Cohere logit_scale, and LoRA-wrapped lm_head.
    softcap_lm = _TransformerLM()
    softcap_lm.config = SimpleNamespace(final_logit_softcapping=30.0)
    with pytest.raises(ValueError, match="final_logit_softcapping"):
        validate_fp32_head_model(softcap_lm)

    scale_lm = _TransformerLM()
    scale_lm.config = SimpleNamespace(text_config=SimpleNamespace(logit_scale=0.5))
    with pytest.raises(ValueError, match="logit_scale"):
        validate_fp32_head_model(scale_lm)

    lora_head_lm = _TransformerLM()
    lora_head_lm.lm_head.base_layer = nn.Linear(8, 17, bias=False)
    with pytest.raises(ValueError, match="LoRA"):
        validate_fp32_head_model(lora_head_lm)

    # validate_fsdp_cfg validates use_fp32_head type and FSDP2 strategy.
    def _actor_cfg(strategy: str, use_fp32_head: object):
        return OmegaConf.create(
            {
                "use_fp32_head": use_fp32_head,
                "fsdp_config": {
                    "strategy": strategy,
                    "mixed_precision": {"param_dtype": "bf16"},
                },
            }
        )

    with pytest.raises(ValueError, match="use_fp32_head must be a boolean"):
        validate_fsdp_cfg(_actor_cfg("fsdp2", "false"))
    with pytest.raises(ValueError, match="use_fp32_head=True requires"):
        validate_fsdp_cfg(_actor_cfg("fsdp", True))
    validated = validate_fsdp_cfg(_actor_cfg("fsdp2", True))
    assert validated.use_fp32_head is True


@pytest.mark.cpu_only
def test_wrap_fp32_disable_autocast_resolves_active_device_and_meta(monkeypatch):
    from rlinf.hybrid_engines.fsdp.utils import _wrap_fp32_disable_autocast
    from rlinf.scheduler import Worker

    # On GPU hosts (Worker.torch_device_type == "cuda"), CPU inputs under CPU
    # BF16 autocast must still disable CPU autocast and preserve FP32 output.
    monkeypatch.setattr(Worker, "torch_device_type", "cuda")
    lin = nn.Linear(4, 4, dtype=torch.float32)
    _wrap_fp32_disable_autocast(lin)
    x_fp32 = torch.randn(2, 4, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = lin(x_fp32)
        assert out.dtype == torch.float32

    # Keyword-argument tensor inputs resolve device_type identically.
    class _KwModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, dtype=torch.float32)

        def forward(self, *, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    kw_mod = _KwModule()
    _wrap_fp32_disable_autocast(kw_mod)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_kw = kw_mod(x=x_fp32)
        assert out_kw.dtype == torch.float32

    # Meta tensors / meta modules must use nullcontext() instead of crashing in autocast("meta").
    monkeypatch.setattr(Worker, "torch_device_type", None)
    meta_lin = nn.Linear(4, 4, device="meta", dtype=torch.float32)
    _wrap_fp32_disable_autocast(meta_lin)
    meta_out = meta_lin(torch.empty(2, 4, device="meta", dtype=torch.float32))
    assert meta_out.device.type == "meta" and meta_out.dtype == torch.float32


@pytest.mark.cpu_only
def test_fp32_head_skips_entropy_backward_and_aligns_empty_input_dtype(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from rlinf.hybrid_engines.fsdp.fp32_head import (
        Fp32HeadLogProbs,
        forward_chunked_fp32_head,
    )

    class _MixedDtypeHeadLM(nn.Module):
        def __init__(self, *, head_dtype: torch.dtype) -> None:
            super().__init__()
            self.embed = nn.Embedding(16, 8, dtype=torch.float32)
            self.lm_head = nn.Linear(8, 16, bias=False, dtype=head_dtype)
            self.config = SimpleNamespace()

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            use_cache: bool = False,
        ):
            del attention_mask, position_ids, use_cache
            # Backbone emits FP32 hidden states even when lm_head is BF16.
            return SimpleNamespace(logits=self.lm_head(self.embed(input_ids)))

    torch.manual_seed(0)
    model = _MixedDtypeHeadLM(head_dtype=torch.float32)
    input_ids = torch.randint(0, 16, (2, 5))
    b_idx = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    p_idx = torch.tensor([1, 2, 1, 3], dtype=torch.long)
    tgt = input_ids[b_idx, p_idx + 1]

    seen_grad_entropy_is_none: list[bool] = []
    orig_backward = Fp32HeadLogProbs.backward

    def _spy_backward(ctx, grad_log_probs, grad_entropy):
        seen_grad_entropy_is_none.append(grad_entropy is None)
        return orig_backward(ctx, grad_log_probs, grad_entropy)

    monkeypatch.setattr(Fp32HeadLogProbs, "backward", staticmethod(_spy_backward))

    # 1. calculate_entropy=False -> grad_entropy is None.
    model.zero_grad()
    lp0, ent0, _ = forward_chunked_fp32_head(
        model,
        {"input_ids": input_ids},
        batch_indices=b_idx,
        predict_positions=p_idx,
        target_ids=tgt,
        temperature=1.0,
        amp_context=nullcontext(),
        calculate_entropy=False,
    )
    assert ent0 is None
    lp0.sum().backward()
    assert seen_grad_entropy_is_none == [True]

    # 2. calculate_entropy=True, entropy_requires_grad=False -> entropy value is
    #    computed for logging, while grad_entropy remains None (no full-vocab entropy backward).
    model.zero_grad()
    lp1, ent1, _ = forward_chunked_fp32_head(
        model,
        {"input_ids": input_ids},
        batch_indices=b_idx,
        predict_positions=p_idx,
        target_ids=tgt,
        temperature=1.0,
        amp_context=nullcontext(),
        calculate_entropy=True,
        entropy_requires_grad=False,
    )
    assert ent1 is not None and not ent1.requires_grad
    lp1.sum().backward()
    assert seen_grad_entropy_is_none == [True, True]

    # 3. calculate_entropy=True, entropy_requires_grad=True -> entropy gradients flow.
    model.zero_grad()
    lp2, ent2, _ = forward_chunked_fp32_head(
        model,
        {"input_ids": input_ids},
        batch_indices=b_idx,
        predict_positions=p_idx,
        target_ids=tgt,
        temperature=1.0,
        amp_context=nullcontext(),
        calculate_entropy=True,
        entropy_requires_grad=True,
    )
    assert ent2 is not None and ent2.requires_grad
    assert torch.allclose(ent1, ent2.detach(), atol=1e-6, rtol=1e-6)
    (lp2.sum() - 0.1 * ent2.sum()).backward()
    assert seen_grad_entropy_is_none == [True, True, False]

    # 4. FP32 backbone output + BF16 lm_head.weight with amp_context=nullcontext()
    #    must not fail with mixed-dtype error on the 0-element dummy lm_head call.
    bf16_model = _MixedDtypeHeadLM(head_dtype=torch.bfloat16)
    lp_bf16, ent_bf16, _ = forward_chunked_fp32_head(
        bf16_model,
        {"input_ids": input_ids},
        batch_indices=b_idx,
        predict_positions=p_idx,
        target_ids=tgt,
        temperature=1.0,
        amp_context=nullcontext(),
        calculate_entropy=True,
        entropy_requires_grad=False,
    )
    assert lp_bf16.dtype == torch.float32
    assert ent_bf16 is not None and ent_bf16.dtype == torch.float32
    lp_bf16.sum().backward()
    assert bf16_model.lm_head.weight.grad is not None
    assert bf16_model.embed.weight.grad is not None


@pytest.mark.cpu_only
def test_fp32_modules_modulelist_disables_autocast_on_children(monkeypatch):
    from rlinf.hybrid_engines.fsdp import utils as fsdp_utils

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert not torch.is_autocast_enabled("cpu")
            return self.lin(x)

    class _ContainerModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block(), _Block()])
            self.head = nn.Linear(4, 4, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return self.head(x)

    monkeypatch.setattr(fsdp_utils, "fully_shard", lambda mod, **_kw: mod)
    model = _ContainerModel()
    fsdp_utils.apply_fsdp2_to_model(
        model,
        config={"wrap_policy": {"transformer_layer_cls_to_wrap": ["_Block"]}},
        device_mesh=None,
        mp_policy=None,
        offload_policy=None,
        reshard_after_forward=True,
        fp32_modules=("layers",),
        fp32_mp_policy=fsdp_utils.MixedPrecisionPolicy(
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            cast_forward_inputs=True,
        ),
    )
    x = torch.randn(2, 4, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(x)
    # layers ran in FP32 with autocast disabled; unpatched head ran under BF16 autocast.
    assert out.dtype == torch.bfloat16


@pytest.mark.cpu_only
def test_f16_config_boundary_validation():
    from omegaconf import OmegaConf

    from rlinf.config import (
        _validate_grpo_std_floor,
        _validate_sync_fp32_modules_cfg,
        validate_fsdp_cfg,
    )

    # sync_fp32_modules is rejected for non-sglang rollout backends and Megatron actors.
    _validate_sync_fp32_modules_cfg(
        OmegaConf.create(
            {"rollout_backend": "sglang", "sync_fp32_modules": ["visual", "A_log"]}
        ),
        OmegaConf.create({"training_backend": "fsdp"}),
    )
    for bad_backend in ("vllm", "huggingface"):
        with pytest.raises(ValueError, match="rollout_backend='sglang'"):
            _validate_sync_fp32_modules_cfg(
                OmegaConf.create(
                    {"rollout_backend": bad_backend, "sync_fp32_modules": ["visual"]}
                ),
                OmegaConf.create({"training_backend": "fsdp"}),
            )
    with pytest.raises(ValueError, match="training_backend='fsdp'"):
        _validate_sync_fp32_modules_cfg(
            OmegaConf.create(
                {"rollout_backend": "sglang", "sync_fp32_modules": ["visual"]}
            ),
            OmegaConf.create({"training_backend": "megatron"}),
        )

    # use_fp32_head=True is rejected when allow_fp32_head=False (critic/embodied/sft/offline).
    with pytest.raises(ValueError, match="reasoning/agentic actor"):
        validate_fsdp_cfg(
            OmegaConf.create(
                {
                    "use_fp32_head": True,
                    "fsdp_config": {
                        "strategy": "fsdp2",
                        "mixed_precision": {"param_dtype": "bf16"},
                    },
                }
            ),
            allow_fp32_head=False,
        )

    # algorithm.grpo_std_floor validates finite non-negative numbers or None at config load.
    for ok_val in (None, 0, 0.0, 0.1):
        _validate_grpo_std_floor(OmegaConf.create({"grpo_std_floor": ok_val}))
    for bad_val in (-0.1, True, False, float("nan"), float("inf"), "0.1"):
        with pytest.raises(ValueError, match="grpo_std_floor"):
            _validate_grpo_std_floor(OmegaConf.create({"grpo_std_floor": bad_val}))


@pytest.mark.cpu_only
def test_f21_precision_plan_is_atomic_on_validation_error_and_rejects_param_containers():
    from types import SimpleNamespace

    from rlinf.hybrid_engines.fsdp import MixedPrecisionPolicy
    from rlinf.hybrid_engines.fsdp.fp32_precision import build_fsdp2_precision_plan

    class _Block(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.config = cfg
            self.lin = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class _CompositeCfg:
        def __init__(self, impl: str) -> None:
            self.sub_cfg = SimpleNamespace(_attn_implementation=impl)
            self._impl = impl

        @property
        def _attn_implementation(self) -> str:
            return self._impl

        @_attn_implementation.setter
        def _attn_implementation(self, value: str) -> None:
            self._impl = value
            self.sub_cfg._attn_implementation = value

    class _FrozenTower(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _CompositeCfg("flash_attention_2")
            self.visual = _Block(_CompositeCfg("flash_attention_2"))
            self.frozen = _FrozenTower()
            self.layers = nn.ModuleList([_Block(self.config), _Block(self.config)])
            self.empty_list = nn.ModuleList()
            self.plist = nn.ParameterList([nn.Parameter(torch.zeros(4))])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    mp_bf16 = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )
    mp_fp32 = MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )

    # M2: Validation failure on a second unmatched fp32_modules target must not
    # mutate visual.config (or shared composite sub_cfg) or patch visual.forward.
    m = _Model()
    with pytest.raises(ValueError, match="did not match any submodule"):
        build_fsdp2_precision_plan(
            m,
            transformer_cls_names={"_Block"},
            custom_module_classes=(),
            no_split_name_set=set(),
            wrap_embeddings=False,
            mp_policy=mp_bf16,
            fp32_modules=("layers.0", "nonexistent_tower"),
            fp32_mp_policy=mp_fp32,
        )
    assert m.config._attn_implementation == "flash_attention_2"
    assert m.config.sub_cfg._attn_implementation == "flash_attention_2"
    assert not getattr(m.layers[0], "_rlinf_fp32_autocast_disabled", False)

    # ParameterList/ParameterDict cannot be sharded standalone under FSDP2.
    with pytest.raises(ValueError, match="ParameterList container without forward"):
        build_fsdp2_precision_plan(
            m,
            transformer_cls_names={"_Block"},
            custom_module_classes=(),
            no_split_name_set=set(),
            wrap_embeddings=False,
            mp_policy=mp_bf16,
            fp32_modules=("plist",),
            fp32_mp_policy=mp_fp32,
        )

    # M4: Empty ModuleList/ModuleDict in fp32_modules fails fast instead of silently no-oping.
    with pytest.raises(ValueError, match="empty ModuleList container"):
        build_fsdp2_precision_plan(
            m,
            transformer_cls_names={"_Block"},
            custom_module_classes=(),
            no_split_name_set=set(),
            wrap_embeddings=False,
            mp_policy=mp_bf16,
            fp32_modules=("empty_list",),
            fp32_mp_policy=mp_fp32,
        )

    # C2 + C3 + M1 + M2: Valid ModuleList plan expands to callable children without
    # including layers or plist, respects ignored_params, keeps pure FP32 between
    # layers.0 -> layers.1, and deep-copies shared composite configs on apply.
    plan = build_fsdp2_precision_plan(
        m,
        transformer_cls_names={"_Block"},
        custom_module_classes=(),
        no_split_name_set=set(),
        wrap_embeddings=False,
        mp_policy=mp_bf16,
        fp32_modules=("layers",),
        fp32_mp_policy=mp_fp32,
        ignored_params=set(m.frozen.parameters()),
    )
    unit_by_name = {u.name: u for u in plan.shard_units}
    unit_names = [u.name for u in plan.shard_units]
    assert "layers" not in unit_names
    assert "plist" not in unit_names
    assert "frozen" not in unit_names
    assert unit_names.count("layers.0") == 1
    assert unit_names.count("layers.1") == 1
    assert unit_by_name["layers.0"].mp_policy.output_dtype is None
    assert unit_by_name["layers.1"].mp_policy.output_dtype == torch.bfloat16
    assert plan.root_mp_policy is not None
    assert plan.root_mp_policy.cast_forward_inputs is False

    # Applying a plan for layers.0 alone deep-copies shared composite config without
    # leaking SDPA into m.config.sub_cfg or layers.1.config.
    from rlinf.hybrid_engines.fsdp.fp32_precision import apply_fsdp2_precision_plan

    plan_l0 = build_fsdp2_precision_plan(
        m,
        transformer_cls_names={"_Block"},
        custom_module_classes=(),
        no_split_name_set=set(),
        wrap_embeddings=False,
        mp_policy=mp_bf16,
        fp32_modules=("layers.0",),
        fp32_mp_policy=mp_fp32,
        ignored_params=set(m.frozen.parameters()),
    )
    assert m.config.sub_cfg._attn_implementation == "flash_attention_2"
    apply_fsdp2_precision_plan(
        plan_l0,
        device_mesh=None,
        offload_policy=None,
        reshard_after_forward=True,
        shard_fn=lambda mod, **_kw: mod,
    )
    assert m.layers[0].config._attn_implementation == "sdpa"
    assert m.layers[0].config.sub_cfg._attn_implementation == "sdpa"
    assert m.config._attn_implementation == "flash_attention_2"
    assert m.config.sub_cfg._attn_implementation == "flash_attention_2"
    assert m.layers[1].config._attn_implementation == "flash_attention_2"

    # m1: mp_policy with param_dtype=None does not trigger root_drops_input_cast.
    plan_none_dt = build_fsdp2_precision_plan(
        _Model(),
        transformer_cls_names={"_Block"},
        custom_module_classes=(),
        no_split_name_set=set(),
        wrap_embeddings=False,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=None, reduce_dtype=torch.float32, cast_forward_inputs=True
        ),
        fp32_modules=("layers.0",),
        fp32_mp_policy=mp_fp32,
    )
    assert plan_none_dt.root_mp_policy.cast_forward_inputs is True
    assert "frozen" not in [u.name for u in plan_none_dt.shard_units]

    # m2: FSDP2Strategy.wrap_model rolls back residual hooks and leaves global
    # allow_tf32 unchanged when fp32_modules validation raises.
    from omegaconf import OmegaConf

    from rlinf.hybrid_engines.fsdp.strategy.fsdp2 import FSDP2Strategy

    class _MiniResidualBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(4)
            self.proj = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.proj(self.input_layernorm(x))

    class _MiniResidualModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 4)
            self.layers = nn.ModuleList([_MiniResidualBlock()])
            self.norm = nn.RMSNorm(4)
            self.lm_head = nn.Linear(4, 8, bias=False)

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    prev_tf32 = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    orig_allow_tf32 = getattr(prev_tf32, "allow_tf32", None)
    m_fail = _MiniResidualModel()
    bad_cfg = OmegaConf.create(
        {
            "fsdp_config": {
                "cpu_offload": False,
                "offload_pin_memory": False,
                "reshard_after_forward": True,
                "wrap_policy": {
                    "transformer_layer_cls_to_wrap": ["_MiniResidualBlock"]
                },
                "mixed_precision": {
                    "param_dtype": "bf16",
                    "reduce_dtype": "fp32",
                    "fp32_residual": True,
                    "fp32_modules": ["does_not_exist"],
                    "fp32_modules_tf32": (
                        not orig_allow_tf32 if orig_allow_tf32 is not None else False
                    ),
                },
            }
        }
    )
    with pytest.raises(ValueError, match="did not match any submodule"):
        FSDP2Strategy(cfg=bad_cfg, world_size=1, dp_group=None).wrap_model(
            m_fail, device_mesh=None
        )
    assert not getattr(m_fail, "_rlinf_fp32_residual_installed", False)
    assert not getattr(
        m_fail.layers[0].input_layernorm, "_rlinf_fp32_residual_norm_hooked", False
    )
    if orig_allow_tf32 is not None:
        assert torch.backends.cuda.matmul.allow_tf32 == orig_allow_tf32

    # Installing fp32_residual on a flat model (where text_backbone is root)
    # must not register _rlinf_fp32_residual_text_backbone in _modules or state_dict.
    from rlinf.hybrid_engines.fsdp.fp32_precision import (
        get_fp32_residual_text_modules,
        install_fp32_residual_stream,
    )

    m_flat = _MiniResidualModel()
    install_fp32_residual_stream(m_flat, compute_dtype=torch.bfloat16)
    assert "_rlinf_fp32_residual_text_backbone" not in m_flat._modules
    assert all("_rlinf_fp32_residual" not in k for k in m_flat.state_dict().keys())
    # named_modules(remove_duplicate=False) must terminate cleanly without RecursionError.
    assert any(
        sub is m_flat.layers[0]
        for _, sub in m_flat.named_modules(remove_duplicate=False)
    )
    assert m_flat.layers[0] in get_fp32_residual_text_modules(m_flat)

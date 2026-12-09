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

import logging
import os
import socket
from datetime import timedelta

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


@pytest.fixture
def single_rank_cpu_mesh(single_rank_env, tmp_path):
    """Build a single-rank CPU DeviceMesh backed by Gloo on both CPU and GPU hosts."""
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group(
        "gloo",
        init_method=f"file://{tmp_path / 'rendezvous'}",
        rank=0,
        world_size=1,
    )
    return init_device_mesh("cpu", mesh_shape=(1,), mesh_dim_names=("fsdp",))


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
    torch.multiprocessing.spawn(
        _check_sharded_retained_gradients,
        args=(str(tmp_path / "init"),),
        nprocs=2,
        join=True,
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


class _ToyDecoderLayer(nn.Module):
    def __init__(self, adapter_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.adapter_dtype = adapter_dtype
        self.base_proj = nn.Linear(8, 8, bias=False).to(torch.bfloat16)
        self.base_proj.weight.requires_grad_(False)
        self.lora_a = nn.Linear(8, 2, bias=False).to(adapter_dtype)
        self.lora_b = nn.Linear(2, 8, bias=False).to(adapter_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lora_out = self.lora_b(self.lora_a(x.to(self.adapter_dtype)))
        return self.base_proj(x) + lora_out.to(x.dtype)


class _ToyVisionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False).to(torch.bfloat16)
        self.proj.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _ToyVLAModel(nn.Module):
    def __init__(self, adapter_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model._no_split_modules = ("_ToyDecoderLayer",)
        self.language_model.layers = nn.ModuleList(
            [_ToyDecoderLayer(adapter_dtype) for _ in range(2)]
        )
        self.visual = nn.Module()
        self.visual._no_split_modules = ("_ToyVisionBlock",)
        self.visual.blocks = nn.ModuleList([_ToyVisionBlock()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.visual.blocks[0](x)
        for layer in self.language_model.layers:
            x = layer(x)
        return x


class _ToyPeftWrapper(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base_model = base

    def get_base_model(self) -> nn.Module:
        return self.base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x)


class _FrozenBackboneModel(nn.Module):
    _no_split_modules = ("_ToyVisionBlock",)

    def __init__(self):
        super().__init__()
        self.frozen = _ToyVisionBlock()
        self.head = nn.Linear(8, 8, bias=False).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.frozen(x))


@pytest.mark.parametrize(
    ("model_cfg", "fsdp_overrides", "expected_orig_params"),
    [
        ({"model_type": "qwen2.5", "is_lora": True}, {}, False),
        ({"model_type": "openvla", "is_lora": True}, {}, False),
        ({"model_type": "openvla", "is_lora": True}, {"use_orig_params": True}, True),
        ({"model_type": "pi0_fast", "is_lora": False}, {}, False),
        ({"model_type": "pi0_fast", "is_lora": False}, {"use_orig_params": True}, True),
        ({"model_type": "qwen2.5", "is_lora": False}, {}, False),
    ],
)
def test_validate_fsdp_cfg_keeps_use_orig_params_opt_in_for_lora_and_pi0_fast(
    model_cfg, fsdp_overrides, expected_orig_params
):
    validated = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": model_cfg,
                "fsdp_config": {"mixed_precision": {}, **fsdp_overrides},
            }
        )
    )
    assert validated.fsdp_config.use_orig_params is expected_orig_params
    assert validated.fsdp_config.limit_all_gathers is True
    assert validated.fsdp_config.forward_prefetch is False
    assert validated.fsdp_config.backward_prefetch is None


def test_lora_wrap_policy_unwraps_peft_base_and_wraps_coarse_layers(
    single_rank_cpu_mesh,
):
    from rlinf.hybrid_engines.fsdp import FSDP
    from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy

    mesh = single_rank_cpu_mesh
    device = torch.device("cpu")

    for use_orig_params in (False, True):
        uniform_peft = _ToyPeftWrapper(_ToyVLAModel(adapter_dtype=torch.bfloat16))
        policy = get_fsdp_wrap_policy(
            module=uniform_peft,
            config=OmegaConf.create({"use_orig_params": use_orig_params}),
            is_lora=True,
            model_type="qwen2.5",
        )
        assert policy is not None
        wrapped = FSDP(
            uniform_peft,
            auto_wrap_policy=policy,
            device_id=device,
            device_mesh=mesh,
            use_orig_params=use_orig_params,
        )
        layer0 = wrapped.base_model.language_model.layers[0]
        vis0 = wrapped.base_model.visual.blocks[0]
        assert isinstance(layer0, FSDP)
        assert isinstance(vis0, FSDP)
        assert isinstance(layer0.lora_a, FSDP)
        assert not isinstance(layer0.base_proj, FSDP)
        assert not layer0._handle.flat_param.requires_grad

        out = wrapped(torch.randn(2, 8, dtype=torch.bfloat16))
        out.float().sum().backward()
        assert layer0.lora_a._handle.flat_param.grad is not None
        assert layer0._handle.flat_param.grad is None
        assert vis0._handle.flat_param.grad is None

    mixed_peft = _ToyPeftWrapper(_ToyVLAModel(adapter_dtype=torch.float32))
    mixed_policy = get_fsdp_wrap_policy(
        module=mixed_peft,
        config=OmegaConf.create({"use_orig_params": True}),
        is_lora=True,
        model_type="qwen2.5",
    )
    assert mixed_policy is not None
    wrapped_mixed = FSDP(
        mixed_peft,
        auto_wrap_policy=mixed_policy,
        device_id=device,
        device_mesh=mesh,
        use_orig_params=True,
    )
    mixed_layer0 = wrapped_mixed.base_model.language_model.layers[0]
    mixed_vis0 = wrapped_mixed.base_model.visual.blocks[0]
    assert isinstance(mixed_layer0, FSDP)
    assert isinstance(mixed_vis0, FSDP)
    assert isinstance(mixed_layer0.lora_a, FSDP)
    assert not isinstance(mixed_layer0.base_proj, FSDP)
    wrapped_mixed(torch.randn(2, 8, dtype=torch.bfloat16)).float().sum().backward()
    assert mixed_layer0.lora_a.weight.grad is not None
    assert mixed_layer0._handle.flat_param.grad is None
    assert mixed_vis0._handle.flat_param.grad is None

    class _ToyRoleLoraModel(_ToyDecoderLayer):
        def __init__(self):
            super().__init__(adapter_dtype=torch.bfloat16)
            self.extra = nn.Linear(8, 8, bias=False).to(torch.bfloat16)
            self.extra.weight.requires_grad_(False)
            self.extra._fsdp_wrap_role = "independent_component"

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(self.extra(x))

    role_model = _ToyRoleLoraModel()
    role_policy = get_fsdp_wrap_policy(
        module=role_model,
        config=OmegaConf.create({"use_orig_params": True}),
        is_lora=True,
    )
    assert role_policy is not None
    wrapped_role = FSDP(
        role_model,
        auto_wrap_policy=role_policy,
        device_id=device,
        device_mesh=mesh,
        use_orig_params=True,
    )
    assert isinstance(wrapped_role.extra, FSDP)
    assert isinstance(wrapped_role.lora_a, FSDP)
    assert not isinstance(wrapped_role.base_proj, FSDP)
    wrapped_role(torch.randn(2, 8, dtype=torch.bfloat16)).float().sum().backward()
    assert wrapped_role.lora_a.weight.grad is not None
    assert wrapped_role.extra._handle.flat_param.grad is None
    assert wrapped_role._handle.flat_param.grad is None


def test_pi0_fast_wrap_policy_groups_uniform_dtype_blocks_and_preserves_tied_weights(
    single_rank_cpu_mesh,
):
    from rlinf.hybrid_engines.fsdp import FSDP
    from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy

    class _MixedPi0Fast(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8).to(torch.bfloat16)
            self.lm_head = nn.Linear(8, 16, bias=False).to(torch.bfloat16)
            self.lm_head.weight = self.embed.weight
            self.projector = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)).float()
            self.layers = nn.ModuleList([_ToyVisionBlock(), _ToyVisionBlock()])

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            x = self.embed(ids)
            for layer in self.layers:
                x = layer(x)
            x = self.projector(x.float()).to(torch.bfloat16)
            return self.lm_head(x)

    mesh = single_rank_cpu_mesh
    model = _MixedPi0Fast()
    policy = get_fsdp_wrap_policy(
        module=model,
        config=OmegaConf.create({"use_orig_params": True}),
        is_lora=False,
        model_type="pi0_fast",
    )
    assert policy is not None
    wrapped = FSDP(
        model,
        auto_wrap_policy=policy,
        device_id=torch.device("cpu"),
        device_mesh=mesh,
        use_orig_params=True,
    )
    assert isinstance(wrapped.projector, FSDP)
    assert not any(isinstance(child, FSDP) for child in wrapped.projector.module)
    assert not isinstance(wrapped.layers, FSDP)
    assert isinstance(wrapped.layers[0], FSDP)
    assert isinstance(wrapped.layers[1], FSDP)
    assert not isinstance(wrapped.embed, FSDP)
    assert not isinstance(wrapped.lm_head, FSDP)
    assert wrapped.embed.weight is wrapped.lm_head.weight

    out = wrapped(torch.tensor([[1, 2, 3]], dtype=torch.long))
    assert out.shape == (1, 3, 16)
    out.float().sum().backward()
    assert wrapped.embed.weight.grad is not None
    assert all(p.grad is not None for p in wrapped.projector.parameters())
    assert all(p.grad is None for p in wrapped.layers[0].parameters())

    mixed_grad_model = _MixedPi0Fast()
    mixed_grad_model.projector[0].weight.requires_grad_(False)
    mixed_grad_model.projector[0].bias.requires_grad_(False)
    default_policy = get_fsdp_wrap_policy(
        module=mixed_grad_model,
        config=OmegaConf.create({"use_orig_params": False}),
        is_lora=False,
        model_type="pi0_fast",
    )
    wrapped_default = FSDP(
        mixed_grad_model,
        auto_wrap_policy=default_policy,
        device_id=torch.device("cpu"),
        device_mesh=mesh,
        use_orig_params=False,
    )
    assert not isinstance(wrapped_default.projector, FSDP)
    assert isinstance(wrapped_default.projector[0], FSDP)
    assert isinstance(wrapped_default.projector[1], FSDP)
    wrapped_default(
        torch.tensor([[1, 2, 3]], dtype=torch.long)
    ).float().sum().backward()
    assert wrapped_default.projector[0]._handle.flat_param.grad is None
    assert wrapped_default.projector[1]._handle.flat_param.grad is not None

    peft_pi0_fast = _ToyPeftWrapper(_MixedPi0Fast())
    for param in peft_pi0_fast.parameters():
        param.requires_grad_(False)
    peft_pi0_fast.base_model.projector[1].weight.requires_grad_(True)
    peft_pi0_fast.base_model.projector[1].bias.requires_grad_(True)
    lora_pi0_policy = get_fsdp_wrap_policy(
        module=peft_pi0_fast,
        config=OmegaConf.create({"use_orig_params": False}),
        is_lora=True,
        model_type="pi0_fast",
    )
    wrapped_lora_pi0 = FSDP(
        peft_pi0_fast,
        auto_wrap_policy=lora_pi0_policy,
        device_id=torch.device("cpu"),
        device_mesh=mesh,
        use_orig_params=False,
    )
    assert isinstance(wrapped_lora_pi0.base_model.projector[1], FSDP)
    wrapped_lora_pi0(
        torch.tensor([[1, 2, 3]], dtype=torch.long)
    ).float().sum().backward()
    assert wrapped_lora_pi0.base_model.projector[1]._handle.flat_param.grad is not None
    assert wrapped_lora_pi0.base_model.projector[0].weight.grad is None


def test_no_shard_uses_single_root_unit_and_ignores_frozen_backbone(
    single_rank_cpu_mesh, monkeypatch
):
    from rlinf.hybrid_engines.fsdp import FSDP
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy

    monkeypatch.setattr(Worker, "torch_platform", None)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    mesh = single_rank_cpu_mesh
    dp_group = mesh["fsdp"].get_group()

    no_shard_actor = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "is_lora": False},
                "fsdp_config": {
                    "sharding_strategy": "no_shard",
                    "use_orig_params": True,
                    "mixed_precision": {"param_dtype": None},
                },
            }
        )
    )
    wrapped_no_shard = FSDPStrategy(no_shard_actor, 1, dp_group=dp_group).wrap_model(
        _FrozenBackboneModel(), mesh
    )
    assert isinstance(wrapped_no_shard, FSDP)
    assert not isinstance(wrapped_no_shard.frozen, FSDP)
    assert wrapped_no_shard._handle.flat_param.numel() == 64
    wrapped_no_shard(torch.randn(2, 8, dtype=torch.bfloat16)).float().sum().backward()
    assert wrapped_no_shard.head.weight.grad is not None
    assert wrapped_no_shard.frozen.proj.weight.grad is None

    # All-trainable multi-unit models (zero frozen weights) keep child wrappers.
    all_trainable = _FrozenBackboneModel()
    all_trainable.frozen.proj.weight.requires_grad_(True)
    wrapped_all_trainable = FSDPStrategy(
        no_shard_actor, 1, dp_group=dp_group
    ).wrap_model(all_trainable, mesh)
    assert isinstance(wrapped_all_trainable.frozen, FSDP)
    wrapped_all_trainable(
        torch.randn(2, 8, dtype=torch.bfloat16)
    ).float().sum().backward()
    assert wrapped_all_trainable.frozen.proj.weight.grad is not None
    assert wrapped_all_trainable.head.weight.grad is not None

    # Low-precision param_dtype keeps child wrappers and handles so models that
    # cast uint8 -> fp32 inside forward() still get child cast_forward_inputs.
    class _Uint8PreprocessModel(_FrozenBackboneModel):
        def forward(self, raw: torch.Tensor) -> torch.Tensor:
            fp32_features = raw.float() / 255.0
            return self.head(self.frozen(fp32_features))

    for use_orig_params in (False, True):
        bf16_mp_actor = validate_fsdp_cfg(
            OmegaConf.create(
                {
                    "model": {"model_type": "qwen2.5", "is_lora": False},
                    "fsdp_config": {
                        "sharding_strategy": "no_shard",
                        "use_orig_params": use_orig_params,
                        "mixed_precision": {"param_dtype": "bf16"},
                    },
                }
            )
        )
        wrapped_bf16_mp = FSDPStrategy(bf16_mp_actor, 1, dp_group=dp_group).wrap_model(
            _Uint8PreprocessModel(), mesh
        )
        assert isinstance(wrapped_bf16_mp.frozen, FSDP)
        assert wrapped_bf16_mp.frozen._handle is not None
        raw = torch.randint(0, 255, (2, 8), dtype=torch.uint8)
        wrapped_bf16_mp(raw).float().sum().backward()
        assert wrapped_bf16_mp.frozen._handle.flat_param.grad is None

    # fp32 param_dtype with default cast_forward_inputs=True also needs child
    # wrappers so internal bf16 activations are cast to fp32 at child boundaries.
    class _InternalBf16Child(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False).to(torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    class _InternalBf16Model(nn.Module):
        _no_split_modules = ("_InternalBf16Child",)

        def __init__(self):
            super().__init__()
            self.frozen = nn.Linear(8, 8, bias=False)
            self.frozen.weight.requires_grad_(False)
            self.child = _InternalBf16Child()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.child(self.frozen(x).to(torch.bfloat16))

    fp32_cast_actor = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "is_lora": False},
                "fsdp_config": {
                    "sharding_strategy": "no_shard",
                    "use_orig_params": True,
                    "mixed_precision": {"param_dtype": "fp32"},
                },
            }
        )
    )
    wrapped_fp32_cast = FSDPStrategy(fp32_cast_actor, 1, dp_group=dp_group).wrap_model(
        _InternalBf16Model(), mesh
    )
    assert isinstance(wrapped_fp32_cast.child, FSDP)
    wrapped_fp32_cast(torch.randn(2, 8)).sum().backward()
    assert wrapped_fp32_cast.child.proj.weight.grad is not None
    assert wrapped_fp32_cast.frozen.weight.grad is None

    # Disabling cast_forward_inputs under fp32 param_dtype permits single-root NO_SHARD.
    fp32_nocast_actor = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "is_lora": False},
                "fsdp_config": {
                    "sharding_strategy": "no_shard",
                    "use_orig_params": True,
                    "mixed_precision": {
                        "param_dtype": "fp32",
                        "cast_forward_inputs": False,
                    },
                },
            }
        )
    )
    wrapped_fp32_nocast = FSDPStrategy(
        fp32_nocast_actor, 1, dp_group=dp_group
    ).wrap_model(_FrozenBackboneModel().to(torch.float32), mesh)
    assert not isinstance(wrapped_fp32_nocast.frozen, FSDP)
    assert wrapped_fp32_nocast._handle.flat_param.numel() == 64

    full_shard_actor = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "is_lora": False},
                "fsdp_config": {
                    "sharding_strategy": "full_shard",
                    "use_orig_params": True,
                    "mixed_precision": {"param_dtype": "bf16"},
                },
            }
        )
    )
    wrapped_full = FSDPStrategy(full_shard_actor, 1, dp_group=dp_group).wrap_model(
        _FrozenBackboneModel(), mesh
    )
    assert isinstance(wrapped_full.frozen, FSDP)
    assert wrapped_full.frozen._handle.flat_param.numel() == 64
    wrapped_full(torch.randn(2, 8, dtype=torch.bfloat16)).float().sum().backward()
    assert wrapped_full.head.weight.grad is not None
    assert wrapped_full.frozen._handle.flat_param.grad is None

    # cpu_offload=True skips single-root NO_SHARD collapsing and keeps child wrappers.
    cpu_offload_actor = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "is_lora": False},
                "fsdp_config": {
                    "sharding_strategy": "no_shard",
                    "cpu_offload": True,
                    "use_orig_params": True,
                    "mixed_precision": {"param_dtype": None},
                },
            }
        )
    )
    wrapped_offload = FSDPStrategy(cpu_offload_actor, 1, dp_group=dp_group).wrap_model(
        _FrozenBackboneModel(), mesh
    )
    assert isinstance(wrapped_offload.frozen, FSDP)

    # Explicit wrap_policy or disable=True opts out of single-root NO_SHARD collapsing.
    explicit_wrap_actor = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "is_lora": False},
                "fsdp_config": {
                    "sharding_strategy": "no_shard",
                    "use_orig_params": True,
                    "mixed_precision": {"param_dtype": None},
                    "wrap_policy": {
                        "transformer_layer_cls_to_wrap": ["_ToyVisionBlock"]
                    },
                },
            }
        )
    )
    wrapped_explicit = FSDPStrategy(
        explicit_wrap_actor, 1, dp_group=dp_group
    ).wrap_model(_FrozenBackboneModel(), mesh)
    assert isinstance(wrapped_explicit.frozen, FSDP)

    disabled_wrap_actor = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "is_lora": False},
                "fsdp_config": {
                    "sharding_strategy": "no_shard",
                    "disable": True,
                    "use_orig_params": True,
                    "mixed_precision": {"param_dtype": None},
                },
            }
        )
    )
    wrapped_disabled = FSDPStrategy(
        disabled_wrap_actor, 1, dp_group=dp_group
    ).wrap_model(_FrozenBackboneModel(), mesh)
    assert not isinstance(wrapped_disabled.frozen, FSDP)
    # disable=True must not exclude frozen weights via ignored_states.
    assert wrapped_disabled._handle.flat_param.numel() == 128

    # Mixed trainable dtypes prevent single-root collapse, and frozen params whose
    # dtype differs from param_dtype stay managed instead of excluded.
    class _MixedTrainableModel(nn.Module):
        _no_split_modules = ("_ToyVisionBlock",)

        def __init__(self):
            super().__init__()
            self.frozen = _ToyVisionBlock().to(torch.float32)
            self.frozen.proj.weight.requires_grad_(False)
            self.bf16_block = _ToyVisionBlock().to(torch.bfloat16)
            self.bf16_block.proj.weight.requires_grad_(True)
            self.fp32_head = nn.Linear(8, 8, bias=False, dtype=torch.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fp32_head(
                self.bf16_block(self.frozen(x).to(torch.bfloat16)).float()
            )

    wrapped_mixed_trainable = FSDPStrategy(
        no_shard_actor, 1, dp_group=dp_group
    ).wrap_model(_MixedTrainableModel(), mesh)
    assert isinstance(wrapped_mixed_trainable.bf16_block, FSDP)

    mismatched_frozen = _FrozenBackboneModel()  # frozen.proj.weight is bf16
    mismatched_frozen.head.to(torch.float32)
    wrapped_mismatched_frozen = FSDPStrategy(
        fp32_nocast_actor, 1, dp_group=dp_group
    ).wrap_model(mismatched_frozen, mesh)
    assert isinstance(wrapped_mismatched_frozen.frozen, FSDP)

    # BatchNorm under mixed precision stays isolated in FP32 even when
    # get_fsdp_wrap_policy() has no other wrap rules (e.g. model_type="resnet").
    class _BatchNormVisionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.conv.weight.requires_grad_(False)
            self.bn = nn.BatchNorm2d(4)
            self.head = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.bn(self.conv(x)).mean(dim=(-2, -1)))

    for strat_name in ("full_shard", "no_shard"):
        bn_actor = validate_fsdp_cfg(
            OmegaConf.create(
                {
                    "model": {"model_type": "resnet", "is_lora": False},
                    "fsdp_config": {
                        "sharding_strategy": strat_name,
                        "use_orig_params": True,
                        "mixed_precision": {
                            "param_dtype": "bf16",
                            "reduce_dtype": "fp32",
                            "buffer_dtype": "bf16",
                        },
                    },
                }
            )
        )
        wrapped_bn = FSDPStrategy(bn_actor, 1, dp_group=dp_group).wrap_model(
            _BatchNormVisionModel(), mesh
        )
        assert isinstance(wrapped_bn._fsdp_wrapped_module.bn, FSDP)
        seen_dtypes: dict[str, torch.dtype] = {}

        def _record_bn_dtypes(mod, _inp, _out, _seen=seen_dtypes):
            _seen["weight"] = mod.weight.dtype
            _seen["running_mean"] = mod.running_mean.dtype

        wrapped_bn._fsdp_wrapped_module.bn.register_forward_hook(_record_bn_dtypes)
        wrapped_bn(torch.randn(2, 3, 4, 4)).sum().backward()
        assert seen_dtypes == {
            "weight": torch.float32,
            "running_mean": torch.float32,
        }


def test_no_shard_keeps_child_wrappers_when_use_orig_params_is_false(
    single_rank_cpu_mesh, monkeypatch
):
    from rlinf.hybrid_engines.fsdp import FSDP
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
    from rlinf.models.embodiment.modules.value_head import ValueHead

    class _ActorCriticModel(nn.Module):
        def __init__(self, freeze_backbone: bool = False):
            super().__init__()
            self.backbone = nn.Linear(8, 8, bias=False)
            if freeze_backbone:
                self.backbone.weight.requires_grad_(False)
            self.value_head = ValueHead(8, hidden_sizes=(8,), activation="relu")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.value_head(self.backbone(x))

    monkeypatch.setattr(Worker, "torch_platform", None)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    mesh = single_rank_cpu_mesh
    dp_group = mesh["fsdp"].get_group()

    no_shard_flat_actor = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "mlp_policy", "is_lora": False},
                "fsdp_config": {
                    "sharding_strategy": "no_shard",
                    "use_orig_params": False,
                    "mixed_precision": {"param_dtype": None},
                },
            }
        )
    )
    wrapped_trainable = FSDPStrategy(
        no_shard_flat_actor, 1, dp_group=dp_group
    ).wrap_model(_ActorCriticModel(freeze_backbone=False), mesh)
    assert isinstance(wrapped_trainable.value_head, FSDP)
    assert not isinstance(wrapped_trainable.backbone, FSDP)
    assert wrapped_trainable._handle.flat_param.numel() == 64
    assert wrapped_trainable.value_head._handle.flat_param.numel() == 80
    wrapped_trainable(torch.randn(2, 8)).sum().backward()
    assert wrapped_trainable._handle.flat_param.grad is not None
    assert wrapped_trainable.value_head._handle.flat_param.grad is not None

    wrapped_frozen = FSDPStrategy(no_shard_flat_actor, 1, dp_group=dp_group).wrap_model(
        _ActorCriticModel(freeze_backbone=True), mesh
    )
    assert isinstance(wrapped_frozen.value_head, FSDP)
    assert wrapped_frozen._handle is None
    wrapped_frozen(torch.randn(2, 8)).sum().backward()
    assert wrapped_frozen.value_head._handle.flat_param.grad is not None
    assert wrapped_frozen.backbone.weight.grad is None


def _no_shard_multirank_worker(
    rank: int, rendezvous: str, use_meta_on_nonzero_rank: bool
) -> None:
    from unittest.mock import patch

    from torch.distributed.device_mesh import init_device_mesh

    from rlinf.hybrid_engines.fsdp import FSDP
    from rlinf.hybrid_engines.fsdp.mixed_precision import build_mixed_precision
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",))
        dp_group = mesh["fsdp"].get_group()
        actor_cfg = validate_fsdp_cfg(
            OmegaConf.create(
                {
                    "model": {"model_type": "qwen2.5", "is_lora": False},
                    "optim": {"clip_grad": 1.0},
                    "fsdp_config": {
                        "sharding_strategy": "no_shard",
                        "use_orig_params": True,
                        "mixed_precision": {"param_dtype": None},
                    },
                }
            )
        )
        with (
            patch.object(Worker, "torch_platform", None),
            patch.object(Worker, "torch_device_type", None),
        ):
            strategy = FSDPStrategy(actor_cfg, world_size=2, dp_group=dp_group)
            if use_meta_on_nonzero_rank:
                # Non-zero rank on meta tensors must make _prepare_no_shard_states
                # return (None, False) symmetrically across all ranks so neither
                # rank broadcasts meta tensors or drops auto_wrap_policy.
                if rank != 0:
                    with torch.device("meta"):
                        model = _FrozenBackboneModel().to(torch.float32)
                else:
                    model = _FrozenBackboneModel().to(torch.float32)
                mp = build_mixed_precision({"param_dtype": None})
                ignored_states, can_use_single_root = strategy._prepare_no_shard_states(
                    model, mp, rank, mesh
                )
                assert ignored_states is None
                assert can_use_single_root is False
                return

            model = _FrozenBackboneModel().to(torch.float32)
            sign = 1.0 if rank == 0 else -1.0
            expected_frozen = torch.arange(64, dtype=torch.float32).reshape(8, 8).t()
            model.frozen.proj.weight = nn.Parameter(
                (sign * torch.arange(64, dtype=torch.float32)).reshape(8, 8).t(),
                requires_grad=False,
            )
            assert not model.frozen.proj.weight.is_contiguous()

            wrapped = strategy.wrap_model(model, mesh)
            assert not isinstance(wrapped.frozen, FSDP)
            assert wrapped._handle.flat_param.numel() == 64

            torch.testing.assert_close(
                wrapped.frozen.proj.weight.detach(),
                expected_frozen,
            )
            wrapped(torch.ones(2, 8)).sum().backward()
            assert wrapped.head.weight.grad is not None
            assert wrapped.frozen.proj.weight.grad is None
            grad_norm = strategy.clip_grad_norm_(wrapped)
            assert grad_norm > 0.0
    finally:
        dist.destroy_process_group()


def _no_shard_subgroup_mesh_worker(rank: int, rendezvous: str) -> None:
    from unittest.mock import patch

    from torch.distributed.device_mesh import init_device_mesh

    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        # 2x2 mesh splits fsdp subgroups into [0, 1] (src=0) and [2, 3] (src=2).
        mesh2d = init_device_mesh("cpu", (2, 2), mesh_dim_names=("ddp", "fsdp"))
        fsdp_mesh = mesh2d["fsdp"]
        actor_cfg = validate_fsdp_cfg(
            OmegaConf.create(
                {
                    "model": {"model_type": "qwen2.5", "is_lora": False},
                    "optim": {"clip_grad": 1.0},
                    "fsdp_config": {
                        "sharding_strategy": "no_shard",
                        "use_orig_params": True,
                        "mixed_precision": {"param_dtype": None},
                    },
                }
            )
        )
        with (
            patch.object(Worker, "torch_platform", None),
            patch.object(Worker, "torch_device_type", None),
        ):
            strategy = FSDPStrategy(
                actor_cfg, world_size=2, dp_group=fsdp_mesh.get_group()
            )
            model = _FrozenBackboneModel().to(torch.float32)
            with torch.no_grad():
                model.frozen.proj.weight.fill_(float(rank + 1))
            wrapped = strategy.wrap_model(model, fsdp_mesh)
            expected = 1.0 if rank < 2 else 3.0
            torch.testing.assert_close(
                wrapped.frozen.proj.weight.detach(),
                torch.full((8, 8), expected),
            )
    finally:
        dist.destroy_process_group()


def test_no_shard_broadcasts_ignored_states_over_subgroup_mesh_without_rank0(tmp_path):
    torch.multiprocessing.spawn(
        _no_shard_subgroup_mesh_worker,
        args=(str(tmp_path / "rendezvous_subgroup"),),
        nprocs=4,
        join=True,
    )


@pytest.mark.parametrize("use_meta_on_nonzero_rank", [False, True])
def test_no_shard_broadcasts_ignored_states_and_handles_meta_init_across_ranks(
    tmp_path, use_meta_on_nonzero_rank
):
    torch.multiprocessing.spawn(
        _no_shard_multirank_worker,
        args=(
            str(tmp_path / f"no-shard-{use_meta_on_nonzero_rank}"),
            use_meta_on_nonzero_rank,
        ),
        nprocs=2,
        join=True,
    )


def test_apply_fsdp2_to_model_unwraps_peft_base_modules(single_rank_cpu_mesh):
    mesh = single_rank_cpu_mesh

    wrapped_vla = apply_fsdp2_to_model(
        _ToyPeftWrapper(_ToyVLAModel()),
        {},
        mesh,
        MixedPrecisionPolicy(),
        OffloadPolicy(),
        reshard_after_forward=True,
    )
    assert isinstance(wrapped_vla, FSDPModule)
    assert isinstance(wrapped_vla.base_model.visual.blocks[0], FSDPModule)
    assert all(
        isinstance(layer, FSDPModule)
        for layer in wrapped_vla.base_model.language_model.layers
    )
    wrapped_vla(torch.randn(2, 8, dtype=torch.bfloat16)).float().sum().backward()
    assert (
        wrapped_vla.base_model.language_model.layers[0].lora_a.weight.grad is not None
    )
    assert wrapped_vla.base_model.language_model.layers[0].base_proj.weight.grad is None

    base_policy = _Policy()
    base_policy._fsdp_wrap_embeddings = False
    wrapped_std = apply_fsdp2_to_model(
        _ToyPeftWrapper(base_policy),
        {},
        mesh,
        MixedPrecisionPolicy(),
        OffloadPolicy(),
        reshard_after_forward=True,
    )
    assert isinstance(wrapped_std, FSDPModule)
    assert isinstance(wrapped_std.base_model.block, FSDPModule)
    assert not isinstance(wrapped_std.base_model.block.head.table, FSDPModule)
    wrapped_std(torch.randn(2, 3)).sum().backward()
    assert wrapped_std.base_model.block.head.table.weight.grad is not None


def test_can_use_fused_adam_checks_config_device_and_dtensor_uniformity(monkeypatch):
    from types import SimpleNamespace

    from torch.distributed.tensor import DTensor

    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    class _CudaPlainTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, dtype: torch.dtype = torch.float32):
            return torch.Tensor._make_wrapper_subclass(cls, (2, 2), dtype=dtype)

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            raise NotImplementedError

        @property
        def is_cuda(self) -> bool:
            return True

    class _CudaDTensor(DTensor):
        @staticmethod
        def __new__(cls):
            return torch.Tensor._make_wrapper_subclass(cls, (2, 2))

        def __init__(self):
            pass

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            raise NotImplementedError

        def __repr__(self) -> str:
            return "_CudaDTensor()"

        @property
        def is_cuda(self) -> bool:
            return True

    def _make_manager(**fsdp_overrides) -> FSDPModelManager:
        manager = object.__new__(FSDPModelManager)
        manager._cfg = OmegaConf.create(
            {
                "fsdp_config": {
                    "grad_scaler": {"enabled": False},
                    "cpu_offload": False,
                    **fsdp_overrides,
                }
            }
        )
        return manager

    cuda_plain = _CudaPlainTensor()
    cuda_int = _CudaPlainTensor(dtype=torch.int64)
    cuda_dtensor = _CudaDTensor()
    cpu_plain = torch.ones(2, 2)
    assert not isinstance(cuda_plain, DTensor)
    assert isinstance(cuda_dtensor, DTensor)

    monkeypatch.setattr(Worker, "torch_device_type", "cuda", raising=False)
    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(is_available=lambda: True),
        raising=False,
    )

    manager = _make_manager()
    assert manager._can_use_fused_adam([]) is False
    assert manager._can_use_fused_adam([cuda_plain]) is True
    assert manager._can_use_fused_adam([cuda_int]) is False
    assert manager._can_use_fused_adam([cuda_dtensor]) is True
    assert manager._can_use_fused_adam([cuda_dtensor, cuda_plain]) is False
    assert manager._can_use_fused_adam([cpu_plain]) is False
    assert (
        _make_manager(grad_scaler={"enabled": True})._can_use_fused_adam([cuda_plain])
        is False
    )
    assert _make_manager(cpu_offload=True)._can_use_fused_adam([cuda_plain]) is False

    monkeypatch.setattr(Worker, "torch_device_type", "cpu", raising=False)
    assert manager._can_use_fused_adam([cuda_plain]) is False


@pytest.mark.parametrize(
    ("is_lora", "use_reentrant"),
    [(True, True), (False, True), (True, False)],
)
def test_setup_model_and_optimizer_enables_input_require_grads_for_lora_checkpointing(
    single_rank_cpu_mesh, monkeypatch, is_lora, use_reentrant
):
    import torch.utils.checkpoint

    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy

    class _ToyCheckpointedLoraModel(nn.Module):
        def __init__(self, fail_input_grads: bool = False):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.embed.weight.requires_grad_(False)
            self.lora = nn.Linear(8, 8, bias=False)
            self.fail_input_grads = fail_input_grads
            self.input_require_grads_enabled = False
            self.gc_enabled = False
            self.gc_use_reentrant = True

        def enable_input_require_grads(self) -> None:
            if self.fail_input_grads:
                raise NotImplementedError("get_input_embeddings is not implemented")
            self.input_require_grads_enabled = True
            self.embed.register_forward_hook(
                lambda _mod, _inp, output: output.requires_grad_(True)
            )

        def gradient_checkpointing_enable(
            self, gradient_checkpointing_kwargs=None
        ) -> None:
            self.gc_enabled = True
            if gradient_checkpointing_kwargs is not None:
                self.gc_use_reentrant = gradient_checkpointing_kwargs.get(
                    "use_reentrant", True
                )

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            hidden = self.embed(ids)
            if self.gc_enabled:
                return torch.utils.checkpoint.checkpoint(
                    self.lora, hidden, use_reentrant=self.gc_use_reentrant
                )
            return self.lora(hidden)

    monkeypatch.setattr(Worker, "torch_platform", None)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    mesh = single_rank_cpu_mesh
    dp_group = mesh["fsdp"].get_group()
    cfg = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "is_lora": is_lora},
                "optim": {"lr": 1e-3, "adam_beta1": 0.9, "adam_beta2": 0.95},
                "fsdp_config": {
                    "strategy": "fsdp",
                    "sharding_strategy": "no_shard",
                    "use_orig_params": True,
                    "gradient_checkpointing": True,
                    "gradient_checkpointing_use_reentrant": use_reentrant,
                    "mixed_precision": {},
                },
            }
        )
    )
    model = _ToyCheckpointedLoraModel()
    manager = object.__new__(FSDPModelManager)
    manager._cfg = cfg
    manager._logger = logging.getLogger(__name__)
    manager._device_mesh = mesh
    manager._dp_group = dp_group
    manager._strategy = FSDPStrategy(cfg, world_size=1, dp_group=dp_group)
    manager.critic_warmup_steps = 0
    manager.store_requires_grad_param_name = []
    manager.model_provider_func = lambda: model

    manager.setup_model_and_optimizer()

    expect_hook = is_lora and use_reentrant
    assert model.gc_enabled is True
    assert model.input_require_grads_enabled is expect_hook
    out = manager.model(torch.tensor([[1, 2, 3]], dtype=torch.long))
    if is_lora:
        out.sum().backward()
        assert manager.model.lora.weight.grad is not None
        assert manager.model.lora.weight.grad.abs().sum() > 0

    if is_lora and use_reentrant:
        no_embed_model = _ToyCheckpointedLoraModel(fail_input_grads=True)
        manager.model_provider_func = lambda: no_embed_model
        manager.setup_model_and_optimizer()
        assert no_embed_model.gc_enabled is True
        assert no_embed_model.input_require_grads_enabled is False


def test_build_adam_and_adamw_fall_back_when_fused_is_unsupported(monkeypatch, caplog):
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.fsdp.optim import build_adam, build_adamw

    weight = nn.Parameter(torch.ones(4))
    adam = build_adam([{"params": [weight], "lr": 0.1}], fused=False)
    assert isinstance(adam, torch.optim.Adam)
    weight.grad = torch.ones_like(weight)
    adam.step()
    assert torch.all(weight < 1.0)

    orig_adam = torch.optim.Adam
    orig_adamw = torch.optim.AdamW
    for attr in ("Adam", "AdamW"):
        orig_cls = getattr(torch.optim, attr)

        def _reject_fused(*args, _orig=orig_cls, **kwargs):
            if kwargs.get("fused"):
                for item in list(args[0]):
                    if isinstance(item, dict):
                        if "params" in item and not isinstance(
                            item["params"], torch.Tensor
                        ):
                            list(item["params"])
                        item.setdefault("fused", True)
                raise RuntimeError("fused not supported")
            return _orig(*args, **kwargs)

        monkeypatch.setattr(torch.optim, attr, _reject_fused)

    adam_fallback = build_adam(
        nn.Linear(4, 2).parameters(), fused=True, capturable=True
    )
    adam_group_fallback = build_adam(
        [{"params": nn.Linear(4, 2).parameters(), "lr": 1e-3}], fused=True
    )
    single_tensor_param = nn.Parameter(torch.ones(4, 2))
    adam_tensor_group = build_adam(
        [{"params": single_tensor_param, "lr": 1e-3}], fused=True
    )
    adamw_fallback = build_adamw(
        nn.Linear(4, 2).parameters(), eps=1e-8, weight_decay=0.01, fused=True
    )
    assert isinstance(adam_fallback, orig_adam)
    assert isinstance(adamw_fallback, orig_adamw)
    assert not adam_fallback.defaults.get("fused", False)
    assert adam_fallback.defaults.get("capturable", False) is True
    assert len(adam_group_fallback.param_groups[0]["params"]) == 2
    assert all(not g.get("fused", False) for g in adam_group_fallback.param_groups)
    assert adam_tensor_group.param_groups[0]["params"] == [single_tensor_param]
    assert not adamw_fallback.defaults.get("fused", False)

    non_fused_calls = 0

    def _fail_non_fused(*args, **kwargs):
        nonlocal non_fused_calls
        non_fused_calls += 1
        raise RuntimeError("non-fused failure")

    monkeypatch.setattr(torch.optim, "Adam", _fail_non_fused)
    with pytest.raises(RuntimeError, match="non-fused failure"):
        build_adam(nn.Linear(4, 2).parameters(), fused=False)
    assert non_fused_calls == 1

    oom_adam_calls = 0

    def _oom_fused_adam(*args, **kwargs):
        nonlocal oom_adam_calls
        oom_adam_calls += 1
        raise torch.OutOfMemoryError("simulated init OOM")

    monkeypatch.setattr(torch.optim, "Adam", _oom_fused_adam)
    with pytest.raises(torch.OutOfMemoryError, match="simulated init OOM"):
        build_adam(nn.Linear(4, 2).parameters(), fused=True)
    assert oom_adam_calls == 1

    monkeypatch.setattr(torch.optim, "Adam", orig_adam)
    monkeypatch.setattr(torch.optim, "AdamW", orig_adamw)

    manager = object.__new__(FSDPModelManager)
    manager._cfg = validate_fsdp_cfg(
        OmegaConf.create(
            {
                "model": {"model_type": "qwen2.5", "is_lora": False},
                "optim": {
                    "lr": 1e-3,
                    "adam_beta1": 0.9,
                    "adam_beta2": 0.95,
                    "weight_decay": 0.01,
                },
                "fsdp_config": {"sharding_strategy": "no_shard", "mixed_precision": {}},
            }
        )
    )
    manager._logger = logging.getLogger(__name__)
    manager.store_requires_grad_param_name = []

    monkeypatch.setattr(Worker, "torch_device_type", "cpu", raising=False)
    monkeypatch.setattr(manager, "_can_use_fused_adam", lambda params: False)
    single_non_cuda = manager._build_single_optimizer(
        list(nn.Linear(4, 2).parameters()),
        OmegaConf.create({"lr": 5e-4, "fused": True, "capturable": True}),
    )
    assert all(not g.get("fused", False) for g in single_non_cuda.param_groups)
    assert single_non_cuda.defaults.get("capturable") is True

    monkeypatch.setattr(manager, "_can_use_fused_adam", lambda params: True)
    single_fused = manager._build_single_optimizer(
        list(nn.Linear(4, 2).parameters()),
        OmegaConf.create({"lr": 5e-4}),
    )
    assert single_fused.defaults.get("fused") is True
    assert all(g.get("fused") is True for g in single_fused.param_groups)

    single_explicit_unfused = manager._build_single_optimizer(
        list(nn.Linear(4, 2).parameters()),
        OmegaConf.create({"lr": 5e-4, "fused": False}),
    )
    assert not single_explicit_unfused.defaults.get("fused", False)
    assert all(not g.get("fused", False) for g in single_explicit_unfused.param_groups)

    orig_step = orig_adamw.step
    fused_step_failures = 0

    def _fail_fused_step(self, *args, **kwargs):
        nonlocal fused_step_failures
        if any(group.get("fused") for group in self.param_groups):
            fused_step_failures += 1
            raise RuntimeError("step kernel unsupported")
        return orig_step(self, *args, **kwargs)

    monkeypatch.setattr(orig_adamw, "step", _fail_fused_step)
    linear = nn.Linear(4, 4)
    with caplog.at_level(logging.WARNING, logger=__name__):
        built = manager.build_optimizer(linear)
    assert fused_step_failures == 1
    assert any("retrying with fused=False" in rec.message for rec in caplog.records)
    assert not built.defaults.get("fused", False)
    assert all(not group.get("fused", False) for group in built.param_groups)
    assert built.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert all(param.grad is None for param in linear.parameters())
    assert all("exp_avg" in built.state[param] for param in linear.parameters())

    # OutOfMemoryError during warmup must propagate immediately without retrying.
    oom_step_calls = 0

    def _oom_step(self, *args, **kwargs):
        nonlocal oom_step_calls
        oom_step_calls += 1
        raise torch.OutOfMemoryError("simulated warmup OOM")

    monkeypatch.setattr(orig_adamw, "step", _oom_step)
    oom_linear = nn.Linear(4, 4)
    with pytest.raises(torch.OutOfMemoryError, match="simulated warmup OOM"):
        manager.build_optimizer(oom_linear)
    assert oom_step_calls == 1
    assert all(param.grad is None for param in oom_linear.parameters())

    # If build_adamw already fell back to unfused AdamW, a warmup RuntimeError
    # must propagate without rebuilding/warming up a second unfused optimizer.
    unfused_build_calls = 0
    unfused_step_calls = 0

    def _reject_fused_adamw(*args, **kwargs):
        nonlocal unfused_build_calls
        if kwargs.get("fused"):
            raise RuntimeError("fused init unsupported")
        unfused_build_calls += 1
        return orig_adamw(*args, **kwargs)

    def _fail_unfused_step(self, *args, **kwargs):
        nonlocal unfused_step_calls
        unfused_step_calls += 1
        raise RuntimeError("unfused step failure")

    monkeypatch.setattr(torch.optim, "AdamW", _reject_fused_adamw)
    monkeypatch.setattr(orig_adamw, "step", _fail_unfused_step)
    unfused_linear = nn.Linear(4, 4)
    with pytest.raises(RuntimeError, match="unfused step failure"):
        manager.build_optimizer(unfused_linear)
    assert unfused_build_calls == 1
    assert unfused_step_calls == 1
    monkeypatch.setattr(torch.optim, "AdamW", orig_adamw)
    monkeypatch.setattr(orig_adamw, "step", orig_step)

    # If warmup_optimizer_state fails mid-loop while allocating grads, lrs and
    # earlier grads must still be restored.
    from rlinf.utils.utils import warmup_optimizer_state

    class _FailingZeroGradParam(nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is torch.zeros_like:
                raise RuntimeError("simulated warmup grad OOM")
            return super().__torch_function__(func, types, args, kwargs or {})

        def detach(self):
            return self

        def new_zeros(self, *args, **kwargs):
            raise RuntimeError("simulated warmup grad OOM")

    p1 = nn.Parameter(torch.ones(4))
    p2 = _FailingZeroGradParam(torch.ones(4))
    p3 = nn.Parameter(torch.ones(4))
    p3.grad = torch.full((4,), 2.0)
    warmup_opt = orig_adamw(
        [{"params": [p1, p2], "lr": 1e-3}, {"params": [p3], "lr": 2e-3}]
    )
    with pytest.raises(RuntimeError, match="simulated warmup grad OOM"):
        warmup_optimizer_state(warmup_opt)
    assert warmup_opt.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert warmup_opt.param_groups[1]["lr"] == pytest.approx(2e-3)
    assert p1.grad is None
    assert p2.grad is None
    assert torch.equal(p3.grad, torch.full((4,), 2.0))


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
    actor.torch_platform = torch.cpu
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
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("dynamic", [False, True])
def test_multi_turn_fsdp_inference_aligns_uneven_dp_forwards(tmp_path, dynamic):
    torch.multiprocessing.spawn(
        _multi_turn_fsdp_uneven_inference,
        args=(dynamic, str(tmp_path / "rendezvous")),
        nprocs=2,
        join=True,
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
    finally:
        dist.destroy_process_group()
        worker.replay_service.replay_buffer.close()


def test_prefix_async_replay_drains_without_rank_collectives(tmp_path):
    torch.multiprocessing.spawn(
        _prefix_async_uneven_replay,
        args=(str(tmp_path / "prefix-replay"),),
        nprocs=2,
        join=True,
    )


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
    mgr.lr_scheduler = MagicMock()
    mgr.grad_scaler = torch.amp.GradScaler(enabled=False)
    mgr.optimizer_steps = 0
    mgr.critic_warmup_steps = 0
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr.ema = FSDPEMA.from_config(model, cfg.optim, logger=mgr._logger)

    strategy = MagicMock()
    strategy.offload_param_and_grad.side_effect = lambda m, offload_grad=False: None
    strategy.onload_param_and_grad.side_effect = lambda m, device, onload_grad=False: (
        None
    )
    strategy.offload_optimizer.side_effect = lambda opt: None
    strategy.onload_optimizer.side_effect = lambda opt, device: None
    strategy.get_model_state_dict.side_effect = (
        lambda m, cpu_offload, full_state_dict: {
            k: v.detach().cpu().clone() for k, v in m.state_dict().items()
        }
    )
    strategy.save_npu_weight.side_effect = lambda obj, path: torch.save(obj, path)

    def _fake_save_checkpoint(
        m, opt, sched, save_path, save_full_model_weights=True, **kwargs
    ):
        if save_full_model_weights:
            sd_dir = os.path.join(save_path, "model_state_dict")
            os.makedirs(sd_dir, exist_ok=True)
            torch.save(m.state_dict(), os.path.join(sd_dir, "full_weights.pt"))

    strategy.save_checkpoint.side_effect = _fake_save_checkpoint
    strategy.load_checkpoint.side_effect = lambda *args, **kwargs: None
    mgr._strategy = strategy
    return mgr


def test_fsdp_ema_update_offload_and_checkpoint(tmp_path, monkeypatch):
    from rlinf.hybrid_engines.fsdp.ema import FSDPEMA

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
    mgr.save_checkpoint(str(ckpt_dir))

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
    mgr.save_checkpoint(str(npu_ckpt))
    assert mgr._strategy.save_npu_weight.called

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
    finally:
        dist.destroy_process_group()


def test_fsdp_ema_checkpoint_reshard_across_world_sizes(tmp_path):
    ckpt_2_to_1 = str(tmp_path / "ema_reshard_2_to_1")
    # Save on 2 ranks (FSDP2 sharded DTensor), load on 1 rank (scale-down reshard).
    torch.multiprocessing.spawn(
        _ema_reshard_worker,
        args=(2, str(tmp_path / "r_save_2"), ckpt_2_to_1, "save", 3.25),
        nprocs=2,
        join=True,
    )
    torch.multiprocessing.spawn(
        _ema_reshard_worker,
        args=(1, str(tmp_path / "r_load_1"), ckpt_2_to_1, "load", 3.25),
        nprocs=1,
        join=True,
    )
    # Save on 1 rank, load on 2 ranks (scale-up reshard).
    ckpt_1_to_2 = str(tmp_path / "ema_reshard_1_to_2")
    torch.multiprocessing.spawn(
        _ema_reshard_worker,
        args=(1, str(tmp_path / "r_save_1"), ckpt_1_to_2, "save", -1.75),
        nprocs=1,
        join=True,
    )
    torch.multiprocessing.spawn(
        _ema_reshard_worker,
        args=(2, str(tmp_path / "r_load_2"), ckpt_1_to_2, "load", -1.75),
        nprocs=2,
        join=True,
    )
    # Missing-EMA multi-rank resume must not deadlock.
    torch.multiprocessing.spawn(
        _ema_reshard_worker,
        args=(2, str(tmp_path / "r_missing"), str(tmp_path / "absent"), "missing", 0.0),
        nprocs=2,
        join=True,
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

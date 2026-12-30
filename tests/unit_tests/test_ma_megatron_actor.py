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

"""Multi-turn actor helpers, packing, chunked LM head, and weight-version bookkeeping.

Megatron-dependent cases skip when `megatron.core` is absent, while pure-PyTorch
actor-helper, chunked LM head, and config-validation cases always run. No Ray or
GPUs are launched.
"""

from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupDelivery,
    PayloadRef,
)
from rlinf.utils.distributed import receive_balanced_groups
from rlinf.utils.metric_utils import (
    compute_dp_staleness_metrics,
    extract_versioned_trajectory_records,
)
from rlinf.workers.rollout.session_server.assembly import receive_rollout_result
from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart


class TestExtractVersionedTrajectoryRecords:
    """Record extraction from DynamicRolloutResult objects."""

    @staticmethod
    def _dynamic_result(
        num_sequence: int = 2,
        group_size: int = 1,
        version_start: list[int] | None = None,
        version_end: list[int] | None = None,
    ):
        return DynamicRolloutResult(
            num_sequence=num_sequence,
            group_size=group_size,
            idx_to_traj=list(range(num_sequence)),
            input_ids=[[1, 2, 3] for _ in range(num_sequence)],
            prompt_lengths=[2] * num_sequence,
            response_lengths=[1] * num_sequence,
            is_end=[True] * num_sequence,
            rewards=[0.0] * num_sequence,
            version_start=version_start,
            version_end=version_end,
        )

    def test_extracts_per_trajectory_records(self):
        # One result = one group (result_index 0); its trajectories are
        # trajectory 0 (two turns) and trajectory 1 (one turn).
        result = DynamicRolloutResult(
            num_sequence=3,
            group_size=2,
            idx_to_traj=[0, 0, 1],
            input_ids=[[1] * 4, [1] * 4, [1] * 4],
            prompt_lengths=[1, 1, 1],
            response_lengths=[10, 30, 20],
            is_end=[True, True, True],
            rewards=[0.0, 1.0, 2.0],
            version_start=[5, 6, 7],
            version_end=[6, 6, 7],
        )
        records = extract_versioned_trajectory_records([result])
        assert len(records) == 2
        first, second = records
        # Every trajectory of one result shares the result's group index.
        assert first.group_index == 0 and second.group_index == 0
        assert first.earliest_version == 5
        assert first.completion_version == 6
        assert first.generated_tokens == 40
        assert first.call_count == 2
        assert first.cross_version_calls == 1
        assert first.reward == 0.5
        assert first.token_weighted_version_start_sum == 5 * 10 + 6 * 30
        assert second.earliest_version == 7
        assert second.generated_tokens == 20
        assert second.reward == 2.0

    def test_returns_none_without_versions(self):
        result = self._dynamic_result()
        assert extract_versioned_trajectory_records([result]) is None

    def test_returns_none_if_any_result_lacks_versions(self):
        versioned = self._dynamic_result(version_start=[1, 2], version_end=[1, 2])
        assert (
            extract_versioned_trajectory_records([versioned, self._dynamic_result()])
            is None
        )


class _LocalDeliveryChannel:
    """A local input channel that returns one item per get."""

    is_local = True

    def __init__(self, item):
        self._item = item
        self.get_count = 0

    def get(self):
        self.get_count += 1
        return self._item


class _StubPayloadChannel:
    """In-memory stand-in for one payload channel shard."""

    def __init__(self, name: str, items: dict):
        self.name = name
        self._items = dict(items)
        self.removed_keys: list[tuple] = []

    def get(self, key):
        return self._items[key]

    def remove_key(self, key, async_op: bool = False):
        self.removed_keys.append((key, async_op))
        self._items.pop(key, None)


def _sample_group_payload(group_id: int = 7) -> GroupPayload:
    turn = PayloadPart(
        group_id=group_id,
        traj_index=0,
        turn_index=0,
        input_ids=[1, 2],
        output_ids=[3, 4],
        logprobs=[-0.1, -0.2],
        version_start=2,
        weight_version=2,
        finish_reason={"type": "stop"},
    )
    finalize = PayloadPart(
        group_id=group_id,
        traj_index=0,
        turn_index=0,
        input_ids=[],
        output_ids=[],
        logprobs=None,
        version_start=None,
        weight_version=None,
        finish_reason={},
        last=True,
        verdicts={
            0: {
                "kept_lens": {0: 2},
                "continues_prev": {0: False},
                "is_end": {0: True},
                "not_training": {},
            }
        },
        rewards=[1.0],
    )
    return GroupPayload(group_id=group_id, parts=[turn, finalize])


def test_receive_rollout_result_passes_through_and_assembles_delivery():
    """receive_rollout_result returns inline results untouched, assembles
    GroupDelivery payloads and removes their keys, and asserts when payload
    channels are missing."""
    cfg = OmegaConf.create({"algorithm": {"recompute_logprobs": False}})
    inline = _versioned_group(0)
    assert receive_rollout_result(_LocalDeliveryChannel(inline), None, cfg) is inline

    delivery = GroupDelivery(
        group_id=7,
        task_name="searchr1",
        payload_ref=PayloadRef(locator="channel://Payload", key=7),
    )
    with pytest.raises(AssertionError, match="payload channels"):
        receive_rollout_result(_LocalDeliveryChannel(delivery), None, cfg)

    payload_channel = _StubPayloadChannel("Payload", {7: _sample_group_payload(7)})
    assembled = receive_rollout_result(
        _LocalDeliveryChannel(delivery), [payload_channel], cfg
    )
    assert isinstance(assembled, DynamicRolloutResult)
    assert assembled.group_id == 7
    assert assembled.task_name == "searchr1"
    assert assembled.input_ids == [[1, 2, 3, 4]]
    assert assembled.rollout_logprobs == [[-0.1, -0.2]]
    assert payload_channel.removed_keys == [(7, True)]


def test_receive_balanced_groups_tags_and_times_balance(monkeypatch):
    """receive_balanced_groups skips tagging/balancing for local channels and
    tags source_dp + wraps balance_rollout_groups in group_dp_balance otherwise."""
    import rlinf.utils.distributed as dist_mod

    local_group = _versioned_group(0)
    local_results = receive_balanced_groups(
        lambda: local_group,
        1,
        is_local=True,
        source_rank=None,
        dp_group=None,
        balance=True,
    )
    assert local_results == [local_group]
    assert "source_dp" not in local_group.extra_fields_train

    remote_group = _versioned_group(1)
    timers = []
    balance_calls = []

    @contextmanager
    def _timer(name):
        timers.append(name)
        yield

    monkeypatch.setattr(
        dist_mod,
        "balance_rollout_groups",
        lambda results, dp_group: balance_calls.append((results, dp_group)) or results,
    )
    sentinel_group = object()
    remote_results = receive_balanced_groups(
        lambda: remote_group,
        1,
        is_local=False,
        source_rank=3,
        dp_group=sentinel_group,
        balance=True,
        timer_ctx=_timer,
    )
    assert remote_results == [remote_group]
    assert remote_group.extra_fields_train["source_dp"] == [3, 3]
    assert timers == ["group_dp_balance"]
    assert balance_calls == [([remote_group], sentinel_group)]


def test_compute_dp_staleness_metrics_handles_empty_group_offset(monkeypatch):
    """Empty groups on an earlier rank do not cause group_index collisions on
    later ranks when gathering staleness records."""
    import rlinf.utils.metric_utils as metric_mod

    empty_group = DynamicRolloutResult(
        num_sequence=0,
        group_size=0,
        idx_to_traj=[],
        input_ids=[],
        prompt_lengths=[],
        response_lengths=[],
        is_end=[],
        rewards=[],
        version_start=[],
        version_end=[],
    )
    rank0_results = [empty_group, _versioned_group(1)]
    rank1_results = [_versioned_group(2)]
    rank0_records = extract_versioned_trajectory_records(rank0_results)
    rank1_records = extract_versioned_trajectory_records(rank1_results)

    captured_records = []
    real_compute = metric_mod.compute_staleness_metrics

    def _spy(records, version):
        captured_records.extend(records)
        return real_compute(records, version)

    monkeypatch.setattr(metric_mod, "compute_staleness_metrics", _spy)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

    calls = {"n": 0}

    def _fake_all_gather_object(out_list, obj, group=None):
        calls["n"] += 1
        if calls["n"] == 1:
            out_list[:] = [True, True]
        else:
            out_list[:] = [rank0_records, rank1_records]

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_object)
    metrics = compute_dp_staleness_metrics(rank0_results, version=5, dp_group=object())
    assert metrics is not None
    rank0_group_ids = {r.group_index for r in captured_records[: len(rank0_records)]}
    rank1_group_ids = {r.group_index for r in captured_records[len(rank0_records) :]}
    assert rank0_group_ids.isdisjoint(rank1_group_ids)


def test_ma_fsdp_actor_get_step_batch_assembles_delivered_groups(monkeypatch):
    """MAFSDPActor.get_step_batch assembles a GroupDelivery through the shared
    read-side helpers."""
    from testing_workers import build_local_ma_fsdp_actor

    actor = build_local_ma_fsdp_actor(
        OmegaConf.create(
            {
                "data": {"rollout_batch_size": 1},
                "algorithm": {"group_size": 1, "recompute_logprobs": False},
                "actor": {"enable_dp_load_balance": False},
            }
        )
    )
    payload_channel = _StubPayloadChannel("Payload", {7: _sample_group_payload(7)})
    actor._payload_channels = [payload_channel]
    delivery = GroupDelivery(
        group_id=7,
        task_name="searchr1",
        payload_ref=PayloadRef(locator="channel://Payload", key=7),
    )
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    channel = _LocalDeliveryChannel(delivery)

    _batch, results = actor.get_step_batch(channel)

    assert len(results) == 1
    assert results[0].group_id == 7
    assert results[0].task_name == "searchr1"
    assert payload_channel.removed_keys == [(7, True)]
    assert channel.get_count == 1


def test_fsdp_streaming_pipeline_decoupled_from_disaggregated_placement(monkeypatch):
    """Base FSDPActor enables streaming pipeline under disaggregated placement,
    while MAFSDPActor keeps is_disaggregated=True and is_pipeline=False so
    DP load balance, dynamic batching, and disaggregated run_inference work."""
    from types import SimpleNamespace

    from testing_workers import build_local_fsdp_actor, build_local_ma_fsdp_actor

    from rlinf.utils.placement import PlacementMode

    def _make_cfg(*, dp_balance: bool, dynamic_bs: bool):
        return OmegaConf.create(
            {
                "runner": {
                    "task_type": "reasoning",
                    "enable_dynamic_batch_size": dynamic_bs,
                    "max_tokens_per_mbs": 4096,
                },
                "data": {"max_prompt_length": 512, "rollout_batch_size": 4},
                "algorithm": {
                    "group_size": 2,
                    "n_minibatches": 1,
                    "calculate_entropy": False,
                    "entropy_bonus": 0.0,
                    "kl_beta": 0.0,
                    "kl_penalty_type": "low_var_kl",
                    "loss_agg_func": "token-mean",
                    "loss_scales": [],
                },
                "agentloop": {"is_dynamic_rollout_batch": True},
                "rollout": {"group_name": "RolloutGroup"},
                "actor": {
                    "micro_batch_size": 1,
                    "enable_dp_load_balance": dp_balance,
                    "enable_offload": True,
                    "model": {"encoder_seq_length": 1024},
                },
            }
        )

    placement = MagicMock()
    placement.is_disaggregated = True
    placement.has_dedicated_actor_inference = False
    placement.placement_mode = PlacementMode.DISAGGREGATED

    # Base FSDPActor still rejects DP load balance and dynamic batching in pipeline mode.
    with pytest.raises(AssertionError, match="DP load balance"):
        build_local_fsdp_actor(
            _make_cfg(dp_balance=True, dynamic_bs=False),
            placement,
        )

    with pytest.raises(AssertionError, match="Dynamic batch size"):
        build_local_fsdp_actor(
            _make_cfg(dp_balance=False, dynamic_bs=True),
            placement,
        )

    # MAFSDPActor is disaggregated without streaming pipeline: offload is disabled,
    # cfg.inference is not required, and both DP balance & dynamic batching are allowed.
    actor = build_local_ma_fsdp_actor(
        _make_cfg(dp_balance=True, dynamic_bs=True),
        placement,
    )

    assert actor.is_disaggregated is True
    assert actor.is_pipeline is False
    assert actor.enable_offload is False
    assert actor._inference_group_name is None
    assert actor._inference_world_size == 0
    assert actor._payload_channels is None

    # Disaggregated MAFSDPActor.run_inference succeeds (e.g. synchronous disaggregated
    # runs with recompute_logprobs=True and no dedicated inference group).
    group = _versioned_group(0)
    out_items = []

    class _OutChannel:
        def put(self, item):
            out_items.append(item)

    actor.get_step_batch = lambda ch: (group.to_actor_batch(), [group])
    actor._load_weight_and_optimizer = lambda: None
    actor.model = SimpleNamespace(eval=lambda: None)
    actor.inference_step = lambda batch, compute_ref: (
        [torch.zeros(len(r)) for r in batch["input_ids"]],
        None,
    )
    actor.run_inference(None, _OutChannel(), compute_ref_logprobs=False)

    assert len(out_items) == 1
    assert out_items[0].recomputed_logprobs is not None
    assert len(out_items[0].recomputed_logprobs) == group.num_sequence


def _versioned_group(identity):
    lengths = [3 + identity, 5 + identity]
    return DynamicRolloutResult(
        num_sequence=2,
        group_size=2,
        idx_to_traj=[0, 1],
        input_ids=[[identity] * n for n in lengths],
        prompt_lengths=[1, 1],
        response_lengths=[n - 1 for n in lengths],
        is_end=[True, True],
        rewards=[0.0, 1.0],
        group_id=identity,
        task_name="searchr1",
        version_start=[5 + identity, 5 + identity],
        version_end=[5 + identity, 6 + identity],
    )


def _distributed_staleness_process(rank, counts, balance, missing, init_file):
    from rlinf.utils.distributed import balance_rollout_groups

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=len(counts),
        timeout=timedelta(seconds=90),
    )
    try:
        first = sum(counts[:rank])
        results = [_versioned_group(i) for i in range(first, first + counts[rank])]
        if missing and rank == 1:
            results[0].version_start = results[0].version_end = None
        if balance:
            results = balance_rollout_groups(results, dist.group.WORLD)
        metrics = compute_dp_staleness_metrics(results, 10, dist.group.WORLD)
        assert compute_dp_staleness_metrics(results, None, dist.group.WORLD) is None
        if missing:
            assert metrics is None
            return
        assert metrics["data_staleness/mean"] == 3.5
        assert metrics["data_staleness/max"] == 5
        assert metrics["queue_steps/mean"] == 2.5
        weighted_versions = sum((5 + i) * (6 + 2 * i) for i in range(4))
        tokens = sum(6 + 2 * i for i in range(4))
        assert metrics["data_staleness/token_mean"] == pytest.approx(
            10 - weighted_versions / tokens
        )
        for i in range(4):
            assert metrics[f"data_staleness_{5 - i}/ratio"] == 0.25
        for result in results:
            assert result.task_name == "searchr1"
            assert result.version_start == [5 + result.group_id] * 2
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "counts,balance,missing",
    [
        ((1, 3), False, False),
        ((1, 3), True, False),
        ((0, 4), False, False),
        ((0, 4), True, False),
        ((1, 3), True, True),
    ],
)
def test_staleness_survives_ragged_dp_redistribution(
    tmp_path, counts, balance, missing
):
    mp.spawn(
        _distributed_staleness_process,
        args=(counts, balance, missing, str(tmp_path / "versions")),
        nprocs=len(counts),
        join=True,
    )


def _packing_process(rank, tp_size, cp_size, init_file):
    from megatron.core import parallel_state

    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.hybrid_engines.megatron.utils import (
        postprocess_packed_seqs,
        postprocess_ragged_seqs,
        preprocess_packed_seqs,
        preprocess_ragged_seqs,
    )

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=tp_size * cp_size,
        timeout=timedelta(seconds=60),
    )
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
    )
    try:
        lengths = [101, 201, 301]
        rows = [torch.arange(n).float() for n in lengths]
        dense = torch.stack(
            [torch.nn.functional.pad(row, (0, 8192 - len(row))) for row in rows]
        )
        mask = torch.arange(8192)[None, :] < torch.tensor(lengths)[:, None]
        packed, params = preprocess_ragged_seqs(rows)
        reference, reference_params = preprocess_packed_seqs(dense, mask)
        torch.testing.assert_close(packed, reference)
        torch.testing.assert_close(params.cu_seqlens_q, reference_params.cu_seqlens_q)
        labels = dense.roll(-1, dims=1)
        label_mask = mask.roll(-1, dims=1)
        label_mask[:, -1] = False
        reference_labels, _ = preprocess_packed_seqs(labels, mask)
        reference_label_mask, _ = preprocess_packed_seqs(label_mask, mask)
        new_labels, _ = preprocess_ragged_seqs(
            [torch.cat((row[1:], row.new_zeros(1))) for row in rows]
        )
        new_label_mask, _ = preprocess_ragged_seqs(
            [torch.arange(n) < n - 1 for n in lengths]
        )
        torch.testing.assert_close(new_label_mask, reference_label_mask)
        torch.testing.assert_close(
            new_labels[new_label_mask], reference_labels[reference_label_mask]
        )
        current = packed.clone().requires_grad_()
        restored = postprocess_ragged_seqs(current, params, lengths)
        output = DynamicRolloutResult.materialize_actor_batch(
            {"log_probs": restored}, 8192, 0, current.device
        )["log_probs"]
        torch.testing.assert_close(output, dense)
        output.square().sum().backward()
        previous = reference.clone().requires_grad_()
        padded = postprocess_packed_seqs(previous, reference_params, mask, 3, 8192)
        padded.square().sum().backward()
        torch.testing.assert_close(current.grad, previous.grad)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize(("tp_size", "cp_size"), [(1, 1), (4, 1), (1, 2)])
def test_ragged_packing_matches_dense_and_gradients(tmp_path, tp_size, cp_size):
    pytest.importorskip("megatron.core")
    mp.spawn(
        _packing_process,
        args=(tp_size, cp_size, str(tmp_path / "rendezvous")),
        nprocs=tp_size * cp_size,
        join=True,
    )


@pytest.mark.parametrize("layout", ["prepacked", "packed", "padded"])
@pytest.mark.parametrize("last_stage", [False, True])
def test_pipeline_temperature_only_scales_logits(monkeypatch, layout, last_stage):
    parallel_state = pytest.importorskip("megatron.core.parallel_state")
    from megatron.core.packed_seq_params import PackedSeqParams

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )

    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(parallel_state, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_context_parallel_rank", lambda: 0)

    class Stage(torch.nn.Module):
        pre_process = not last_stage
        post_process = last_stage

        def forward(self, input_ids, **kwargs):
            return input_ids.float().unsqueeze(-1)

    ids = torch.tensor([[1, 2]])
    output = MegatronModelManager.custom_forward(
        Stage(),
        input_ids=ids,
        attention_mask=torch.ones_like(ids, dtype=torch.bool),
        position_ids=None,
        sequence_parallel=False,
        pack_seqs=layout != "padded",
        packed_seq_params=PackedSeqParams() if layout == "prepacked" else None,
        temperature=0.5,
    )
    expected = ids.float().unsqueeze(-1)
    torch.testing.assert_close(output, expected / 0.5 if last_stage else expected)


def _check_tp_entropy_gradient(rank, init_file):
    from megatron.core import parallel_state

    from rlinf.utils.distributed import vocab_parallel_entropy_and_log_probs

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=2)
        torch.manual_seed(101)
        logits = (torch.randn(2, 5, 8) + 37).requires_grad_()
        labels = torch.arange(10).reshape(2, 5) % 8
        reference = logits.log_softmax(-1)
        expected_lp = reference.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        expected_h = -(reference.exp() * reference).sum(-1)
        shard = logits.detach().chunk(2, dim=-1)[rank].contiguous().requires_grad_()
        entropy, log_probs = vocab_parallel_entropy_and_log_probs(
            shard, labels, calculate_entropy_loss=True
        )
        torch.testing.assert_close(entropy, expected_h)
        torch.testing.assert_close(log_probs, expected_lp)
        (grad,) = torch.autograd.grad((log_probs + 0.1 * entropy).sum(), shard)
        (ref_grad,) = torch.autograd.grad(
            (expected_lp + 0.1 * expected_h).sum(), logits
        )
        torch.testing.assert_close(grad, ref_grad.chunk(2, dim=-1)[rank])
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def test_tp_entropy_and_log_probs_match_dense_gradient(tmp_path):
    pytest.importorskip("megatron.core")
    mp.spawn(_check_tp_entropy_gradient, args=(str(tmp_path / "tp"),), nprocs=2)


def _parallel_groups(monkeypatch, tp, cp, rank):
    pytest.importorskip("megatron.core")
    from megatron.core import parallel_state

    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: tp
    )
    monkeypatch.setattr(parallel_state, "get_context_parallel_world_size", lambda: cp)
    monkeypatch.setattr(parallel_state, "get_context_parallel_rank", lambda: rank)
    return SimpleNamespace(
        tp=SimpleNamespace(size=lambda: tp),
        cp=SimpleNamespace(size=lambda: cp, rank=lambda: rank),
    )


def _batch():
    ids = torch.arange(1, 49).reshape(3, 16)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[0] = True
    mask[1, 3:12] = True
    mask[2, :5] = True
    return ids, mask


def _expected_shard(ids, mask, tp, cp, rank):
    parts = []
    alignment = tp * cp * 2 if cp > 1 else tp
    for row, valid in zip(ids, mask):
        values = row[valid].tolist()
        values += [0] * (-len(values) % alignment)
        if cp > 1:
            size = len(values) // (2 * cp)
            values = (
                values[rank * size : (rank + 1) * size]
                + values[(2 * cp - rank - 1) * size : (2 * cp - rank) * size]
            )
        parts.extend(values)
    return torch.tensor([parts], dtype=ids.dtype)


@pytest.mark.parametrize("tp,cp", [(1, 1), (2, 1), (1, 2), (2, 2), (2, 4)])
@pytest.mark.parametrize("padding", [None, 16, 32])
def test_model_owned_packing_matches_local_labels(monkeypatch, tp, cp, padding):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
        preprocess_packed_seqs as bridge_pack,
    )

    from rlinf.hybrid_engines.megatron.utils import (
        prepare_full_model_inputs,
        preprocess_packed_seqs,
    )

    ids, mask = _batch()
    for rank in range(cp):
        groups = _parallel_groups(monkeypatch, tp, cp, rank)
        tokens, model_mask, params = prepare_full_model_inputs(ids, mask, padding)
        for i, length in enumerate(mask.sum(-1)):
            assert torch.equal(tokens[i, :length], ids[i, mask[i]])
            assert not tokens[i, length:].any()
        actual, internal_params = bridge_pack(tokens, model_mask, pg_collection=groups)
        expected = _expected_shard(ids, mask, tp, cp, rank)
        if padding is not None:
            expected = torch.nn.functional.pad(
                expected, (0, padding * 3 // cp - expected.shape[1])
            )
        assert torch.equal(actual, expected)
        assert torch.equal(params.cu_seqlens_q, internal_params.cu_seqlens_q)
        assert actual.shape[1] * cp == params.cu_seqlens_q[-1]
        labels, _ = preprocess_packed_seqs(ids, mask, padding_seqlen=padding)
        assert torch.equal(actual, labels)


@pytest.mark.parametrize("cp,padding", [(1, None), (1, 32), (2, None), (2, 32)])
@pytest.mark.parametrize("post_process", [False, True])
@pytest.mark.parametrize("send_labels", [False, True])
def test_custom_forward_mtp_labels(monkeypatch, cp, padding, post_process, send_labels):
    pytest.importorskip("megatron.bridge")
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )
    from rlinf.hybrid_engines.megatron.utils import preprocess_packed_seqs

    ids, mask = _batch()
    response = mask.clone()
    response[:, :8] = False
    for rank in range(cp):
        _parallel_groups(monkeypatch, 1, cp, rank)
        expected, _ = preprocess_packed_seqs(ids, mask, padding_seqlen=padding)
        expected_mask, _ = preprocess_packed_seqs(
            response, mask, padding_seqlen=padding
        )

        class Backend(torch.nn.Module):
            pre_process = True

            def __init__(self):
                super().__init__()
                self.post_process = post_process
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, input_ids, **kwargs):
                if post_process and send_labels:
                    assert torch.equal(kwargs["labels"], expected)
                    assert torch.equal(kwargs["loss_mask"], expected_mask.float())
                    assert kwargs["loss_mask"].dtype == torch.float32
                else:
                    assert "labels" not in kwargs
                    assert "loss_mask" not in kwargs
                return input_ids.float().unsqueeze(-1) * self.weight

        # Output restoration gathers CP ranks; stop at the vendor forward contract.
        class Checked(Exception):
            pass

        class CheckingBackend(Backend):
            def forward(self, *args, **kwargs):
                super().forward(*args, **kwargs)
                raise Checked

        with pytest.raises(Checked):
            MegatronModelManager.custom_forward(
                CheckingBackend(),
                ids,
                mask,
                torch.zeros_like(ids),
                False,
                padding_seqlen=padding,
                mtp_labels=ids if send_labels else None,
                mtp_loss_mask=response if send_labels else None,
            )


@pytest.mark.parametrize("send_labels", [False, True])
def test_unpacked_forward_mtp_labels(monkeypatch, send_labels):
    pytest.importorskip("megatron.bridge")
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )
    from rlinf.hybrid_engines.megatron.utils import tensor_rm_left_padding

    _parallel_groups(monkeypatch, 1, 1, 0)
    ids, mask = _batch()

    class Backend(torch.nn.Module):
        pre_process = post_process = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, input_ids, **kwargs):
            if send_labels:
                assert torch.equal(kwargs["labels"], tensor_rm_left_padding(ids, mask))
                assert torch.equal(
                    kwargs["loss_mask"], tensor_rm_left_padding(mask, mask).float()
                )
            else:
                assert "labels" not in kwargs
            return input_ids.float().unsqueeze(-1) * self.weight

    output = MegatronModelManager.custom_forward(
        Backend(),
        ids,
        mask,
        torch.zeros_like(ids),
        False,
        pack_seqs=False,
        mtp_labels=ids if send_labels else None,
        mtp_loss_mask=mask if send_labels else None,
    )
    assert torch.equal(output[..., 0][mask], ids[mask].float())


def _mtp_metric_pipeline_rank(rank, world_size, init_file):
    from megatron.core import parallel_state
    from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

    from rlinf.hybrid_engines.megatron.utils import collect_mtp_loss

    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    # Only the last pipeline stage owns MTP losses; every stage reports the metric.
    parallel_state._PIPELINE_MODEL_PARALLEL_GROUP = torch.distributed.group.WORLD
    try:
        for scale in (1, 3):
            MTPLossLoggingHelper.tracker = (
                {"values": torch.tensor([4.0, 8.0]) * scale}
                if rank == world_size - 1
                else {}
            )
            loss = collect_mtp_loss(2, 2, torch.device("cpu"))
            assert loss.item() == 3 * scale
            if rank == world_size - 1:
                assert not MTPLossLoggingHelper.tracker["values"].any()
            assert collect_mtp_loss(2, 2, torch.device("cpu")).item() == 0
    finally:
        parallel_state._PIPELINE_MODEL_PARALLEL_GROUP = None
        MTPLossLoggingHelper.tracker = {}
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("pp", [1, 2])
def test_mtp_loss_metric_reaches_all_stages_and_clears_tracker(tmp_path, pp):
    pytest.importorskip("megatron.core")
    import torch.multiprocessing as mp

    mp.spawn(
        _mtp_metric_pipeline_rank,
        args=(pp, str(tmp_path / "gloo")),
        nprocs=pp,
        join=True,
    )


@pytest.mark.parametrize("packed", [False, True])
def test_bf16_model_mtp_mask_counts_response_tokens_in_fp32(monkeypatch, packed):
    pytest.importorskip("megatron.core")
    from megatron.core.transformer.multi_token_prediction import roll_tensor

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )

    _parallel_groups(monkeypatch, 1, 1, 0)
    ids = torch.arange(1003).reshape(1, -1)
    mask = torch.ones_like(ids, dtype=torch.bool)
    response = mask.clone()
    response[:, -1] = False

    class Backend(torch.nn.Module):
        pre_process = post_process = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.bfloat16))

        def forward(self, input_ids, loss_mask, **kwargs):
            assert loss_mask.dtype == torch.float32
            _, count = roll_tensor(
                loss_mask, packed_seq_params=kwargs.get("packed_seq_params")
            )
            assert count.item() == 1001
            return input_ids.float().unsqueeze(-1) * self.weight

    result = MegatronModelManager.custom_forward(
        Backend(),
        ids,
        mask,
        torch.zeros_like(ids),
        False,
        pack_seqs=packed,
        mtp_labels=ids,
        mtp_loss_mask=response,
    )
    assert torch.equal(result[..., 0], ids.float())


def _shared_embeddings_gloo_worker(rank, rendezvous):
    import itertools
    from datetime import timedelta

    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        _bridge_shared_embeddings,
    )

    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=3,
        timeout=timedelta(seconds=90),
    )
    try:
        end_group = torch.distributed.new_group([0, 2], backend="gloo")
        # Bridge's model-specific policy is independent of the broadcast mechanism.
        bridge = SimpleNamespace(
            _share_embeddings_and_output_weights=lambda config: (
                config.share_embeddings_and_output_weights
            )
        )
        for vp, wrapped, mtp, dtype in itertools.product(
            (1, 2, 3), (False, True), (False, True), (torch.float32, torch.bfloat16)
        ):
            group = torch.distributed.group.WORLD if mtp else end_group
            config = SimpleNamespace(
                pipeline_model_parallel_size=3,
                share_embeddings_and_output_weights=True,
            )
            chunks = []
            copies = []
            expected = torch.arange(12, dtype=dtype).reshape(4, 3)
            for index in range(vp):
                chunk = torch.nn.Module()
                chunk.config = config
                chunk.pg_collection = SimpleNamespace(embd=group)
                owns_input = rank == 0 and index == 0
                owns_output = rank == 2 and index == vp - 1
                owns_mtp = mtp and rank in (1, 2) and index == vp - 1
                if owns_input or owns_mtp:
                    chunk.embedding = torch.nn.Module()
                    chunk.embedding.word_embeddings = torch.nn.Embedding(
                        4, 3, dtype=dtype
                    )
                    weight = chunk.embedding.word_embeddings.weight
                    with torch.no_grad():
                        weight.copy_(
                            expected
                            if owns_input
                            else torch.full_like(expected, float("nan"))
                        )
                    copies.append(weight)
                if owns_output:
                    chunk.output_layer = torch.nn.Linear(3, 4, bias=False, dtype=dtype)
                    with torch.no_grad():
                        chunk.output_layer.weight.fill_(float("nan"))
                    copies.append(chunk.output_layer.weight)
                if wrapped:
                    wrapper = torch.nn.Module()
                    wrapper.config = config
                    wrapper.language_model = chunk
                    chunk = wrapper
                chunks.append(chunk)
            pointers = [p.data_ptr() for p in copies]
            with _bridge_shared_embeddings():
                MegatronModelBridge._broadcast_shared_embeddings(bridge, chunks)
            for weight in copies:
                assert torch.equal(
                    weight.detach().view(torch.uint8), expected.view(torch.uint8)
                )
            assert [p.data_ptr() for p in copies] == pointers
            torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


def test_bridge_shared_embeddings_across_virtual_stages(tmp_path):
    """CPU collectives cover later output chunks, MTP copies and nonmember ranks."""
    pytest.importorskip("megatron.bridge")
    torch.multiprocessing.spawn(
        _shared_embeddings_gloo_worker,
        args=(f"file://{tmp_path / 'shared-embeddings'}",),
        nprocs=3,
        join=True,
    )


@pytest.mark.parametrize("tied,pp", [(False, 1), (False, 2), (True, 1)])
def test_bridge_shared_embeddings_no_broadcast_when_unneeded(tied, pp):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        _bridge_shared_embeddings,
    )

    chunk = torch.nn.Linear(3, 4, bias=False)
    chunk.config = SimpleNamespace(
        pipeline_model_parallel_size=pp, share_embeddings_and_output_weights=tied
    )
    before = chunk.weight.detach().clone()
    bridge = SimpleNamespace(
        _share_embeddings_and_output_weights=lambda config: (
            config.share_embeddings_and_output_weights
        )
    )
    with _bridge_shared_embeddings():
        MegatronModelBridge._broadcast_shared_embeddings(bridge, [chunk])
    assert torch.equal(chunk.weight, before)


def test_bridge_shared_embeddings_restores_loader_after_error():
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        _bridge_shared_embeddings,
    )

    original = MegatronModelBridge._broadcast_shared_embeddings
    with pytest.raises(RuntimeError, match="load failed"):
        with _bridge_shared_embeddings():
            raise RuntimeError("load failed")
    assert MegatronModelBridge._broadcast_shared_embeddings is original


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("tp,cp", [(1, 1), (2, 1), (1, 2), (2, 2), (2, 4)])
@pytest.mark.parametrize(
    "pre_process,post_process",
    [(True, True), (True, False), (False, True), (False, False)],
)
@pytest.mark.parametrize("mtp", [False, True])
def test_ragged_forward_preserves_packing_and_mtp_contract(
    monkeypatch, internal, tp, cp, pre_process, post_process, mtp
):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
        preprocess_packed_seqs as bridge_pack,
    )

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )
    from rlinf.hybrid_engines.megatron.utils import (
        prepare_ragged_model_inputs,
        preprocess_ragged_seqs,
    )

    rows = [torch.tensor([11]), torch.arange(21, 28), torch.arange(31, 44)]
    labels = [torch.cat((row[1:], row.new_zeros(1))) for row in rows]
    masks = [
        torch.zeros(1),
        torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
        torch.zeros(13),
    ]
    for rank in range(cp):
        groups = _parallel_groups(monkeypatch, tp, cp, rank)
        local, params = preprocess_ragged_seqs(rows)
        local_labels, _ = preprocess_ragged_seqs(labels)
        local_mask, _ = preprocess_ragged_seqs(masks)

        class Backend(Qwen3VLModel if internal else torch.nn.Module):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.pre_process = pre_process
                self.post_process = post_process
                self.weight = torch.nn.Parameter(torch.tensor(2.0))

            def forward(
                self,
                input_ids,
                attention_mask,
                packed_seq_params,
                position_ids,
                **kwargs,
            ):
                assert packed_seq_params is prepared_params
                if internal:
                    assert position_ids is None
                else:
                    assert position_ids.shape == input_ids.shape
                if internal:
                    for i, row in enumerate(rows):
                        assert torch.equal(input_ids[i, : len(row)], row)
                    input_ids, _ = bridge_pack(
                        input_ids, attention_mask, pg_collection=groups
                    )
                else:
                    assert attention_mask is None
                assert torch.equal(input_ids, local)
                assert torch.equal(
                    packed_seq_params.cu_seqlens_q_padded, params.cu_seqlens_q_padded
                )
                if post_process and mtp:
                    assert torch.equal(kwargs["labels"], local_labels)
                    assert torch.equal(kwargs["loss_mask"], local_mask)
                    assert kwargs["loss_mask"].dtype == torch.float32
                else:
                    assert "labels" not in kwargs and "loss_mask" not in kwargs
                return input_ids.float().unsqueeze(-1) * self.weight

        model = Backend()
        tokens, mask, positions, prepared_params = prepare_ragged_model_inputs(
            rows, model
        )
        output = MegatronModelManager.custom_forward(
            model,
            tokens,
            mask,
            positions,
            sequence_parallel=False,
            packed_seq_params=prepared_params,
            mtp_labels=local_labels if mtp else None,
            mtp_loss_mask=local_mask.to(torch.bfloat16) if mtp else None,
        )
        assert torch.equal(output[..., 0], local.float() * 2)
        output.sum().backward()
        assert model.weight.grad.item() == local.sum().item()


@pytest.mark.parametrize(
    "task_type,backend,chunk_size,entropy_bonus,critic_chunk_size,message",
    [
        ("reasoning", "fsdp", 16, 0.0, 0, "Megatron RL"),
        ("sft", "megatron", 16, 0.0, 0, "Megatron RL"),
        ("embodied", "megatron", 16, 0.0, 0, "Megatron RL"),
        ("offline", "megatron", 16, 0.0, 0, "Megatron RL"),
        ("reasoning", "megatron", -1, 0.0, 0, "nonnegative integer"),
        ("reasoning", "megatron", True, 0.0, 0, "nonnegative integer"),
        ("reasoning", "megatron", False, 0.0, 0, "nonnegative integer"),
        ("reasoning", "megatron", 16, 0.01, 0, "logging only"),
        ("reasoning", "megatron", 0, 0.0, 16, "critic models"),
    ],
)
def test_chunked_lm_head_rejects_unsupported_actor(
    task_type, backend, chunk_size, entropy_bonus, critic_chunk_size, message
):
    from rlinf.config import _validate_lm_head_chunk_size

    cfg = OmegaConf.create(
        {
            "runner": {"task_type": task_type},
            "actor": {
                "training_backend": backend,
                "model": {
                    "context_parallel_size": 2,
                    "lm_head_chunk_size": chunk_size,
                },
            },
            "critic": {"model": {"lm_head_chunk_size": critic_chunk_size}},
            "algorithm": {"entropy_bonus": entropy_bonus},
        }
    )
    with pytest.raises(ValueError, match=message):
        _validate_lm_head_chunk_size(cfg)


@pytest.mark.parametrize(
    "task_type,dynamic",
    [
        ("reasoning", False),
        ("reasoning", True),
        ("coding_online_rl", False),
    ],
)
def test_chunked_lm_head_accepts_megatron_rl_tasks(task_type, dynamic):
    from rlinf.config import _validate_lm_head_chunk_size

    cfg = OmegaConf.create(
        {
            "runner": {"task_type": task_type},
            "actor": {
                "training_backend": "megatron",
                "model": {"lm_head_chunk_size": 256},
            },
            "algorithm": {"entropy_bonus": 0.0},
            "agentloop": {"is_dynamic_rollout_batch": dynamic},
        }
    )
    _validate_lm_head_chunk_size(cfg)


@pytest.mark.parametrize(
    "chunk_size,temperature,dtype,entropy",
    [
        (1, 0.7, torch.float32, False),
        (4, 1.3, torch.float32, True),
        (3, 1.0, torch.bfloat16, False),
        (32, 1.0, torch.float16, False),
    ],
)
def test_chunked_lm_head_matches_dense_values_and_gradients(
    chunk_size, temperature, dtype, entropy, monkeypatch
):
    from rlinf.hybrid_engines.megatron.lm_head import chunked_vocab_parallel_log_probs

    torch.manual_seed(81)
    hidden = torch.randn(2, 7, 5, dtype=dtype, requires_grad=True)
    weight = torch.randn(19, 5, dtype=dtype, requires_grad=True)
    bias = torch.randn(19, dtype=dtype, requires_grad=True)
    labels = torch.randint(19, (2, 7))
    mask = torch.rand(2, 7) > 0.3
    # Out-of-bounds labels at masked positions must be ignored without nonzero sync.
    masked_labels = labels.masked_fill(~mask, -100)
    scale = torch.randn(2, 7)
    dense = torch.nn.functional.linear(hidden, weight, bias).float() / temperature
    dense_log_probs = dense.log_softmax(-1)
    expected = (
        dense_log_probs.gather(-1, labels.unsqueeze(-1))
        .squeeze(-1)
        .masked_fill(~mask, 0)
    )
    reference_grads = torch.autograd.grad(
        (expected * scale).sum(), (hidden, weight, bias)
    )

    def _forbid_nonzero(*args, **kwargs):
        raise AssertionError("chunked_vocab_parallel_log_probs must not call nonzero()")

    monkeypatch.setattr(torch.Tensor, "nonzero", _forbid_nonzero)
    actual = chunked_vocab_parallel_log_probs(
        hidden,
        weight,
        masked_labels,
        mask,
        chunk_size=chunk_size,
        temperature=temperature,
        bias=bias,
        calculate_entropy=entropy,
    )
    torch.testing.assert_close(actual["log_probs"], expected, atol=2e-6, rtol=2e-6)
    actual_grads = torch.autograd.grad(
        (actual["log_probs"] * scale).sum(), (hidden, weight, bias)
    )
    tolerance = 0.02 if dtype in (torch.bfloat16, torch.float16) else 2e-6
    for got, want in zip(actual_grads, reference_grads):
        torch.testing.assert_close(got, want, atol=tolerance, rtol=tolerance)
    if entropy:
        assert not actual["entropy"].requires_grad
        torch.testing.assert_close(
            actual["entropy"], -(dense_log_probs.exp() * dense_log_probs).sum(-1)
        )


@pytest.mark.parametrize(
    "fusion,need_dummy_grad",
    [(True, True), (False, False), (False, True)],
)
def test_chunked_lm_head_accumulates_main_grad_without_double_add(
    fusion, need_dummy_grad
):
    from rlinf.hybrid_engines.megatron.lm_head import chunked_vocab_parallel_log_probs

    torch.manual_seed(93)
    weight = torch.nn.Parameter(torch.randn(17, 5, dtype=torch.bfloat16))
    weight.main_grad = torch.ones(17, 5, dtype=torch.float32)
    weight.grad_added_to_main_grad = False
    expected = weight.main_grad.clone()
    for _ in range(2):
        hidden = torch.randn(7, 5, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(17, (7,))
        dense = torch.nn.functional.linear(hidden, weight).float().log_softmax(-1)
        expected += torch.autograd.grad(dense.gather(1, labels[:, None]).sum(), weight)[
            0
        ].float()
        result = chunked_vocab_parallel_log_probs(
            hidden,
            weight,
            labels,
            torch.ones(7, dtype=torch.bool),
            chunk_size=3,
            gradient_accumulation_fusion=fusion,
            need_dummy_grad=need_dummy_grad,
        )
        result["log_probs"].sum().backward()
    torch.testing.assert_close(weight.main_grad, expected, atol=0.02, rtol=0.02)
    assert weight.grad_added_to_main_grad
    if need_dummy_grad:
        torch.testing.assert_close(weight.grad, torch.zeros_like(weight))
    else:
        assert weight.grad is None


def test_chunked_lm_head_skips_fsdp_and_empty_main_grad():
    from rlinf.hybrid_engines.megatron.lm_head import chunked_vocab_parallel_log_probs

    for make_unusable in ("fsdp", "empty"):
        torch.manual_seed(94)
        weight = torch.nn.Parameter(torch.randn(11, 4, dtype=torch.bfloat16))
        weight.main_grad = torch.zeros(11, 4, dtype=torch.float32)
        if make_unusable == "fsdp":
            weight.__fsdp_param__ = True
        else:
            weight.main_grad.untyped_storage().resize_(0)
        hidden = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(11, (5,))
        dense = torch.nn.functional.linear(hidden, weight).float().log_softmax(-1)
        (expected_grad,) = torch.autograd.grad(
            dense.gather(1, labels[:, None]).sum(), weight
        )
        result = chunked_vocab_parallel_log_probs(
            hidden,
            weight,
            labels,
            torch.ones(5, dtype=torch.bool),
            chunk_size=2,
            need_dummy_grad=False,
        )
        result["log_probs"].sum().backward()
        assert weight.grad is not None and weight.grad.dtype == torch.bfloat16
        torch.testing.assert_close(weight.grad, expected_grad, atol=0.02, rtol=0.02)
        if make_unusable == "fsdp":
            torch.testing.assert_close(
                weight.main_grad, torch.zeros_like(weight.main_grad)
            )


def _chunked_lm_head_tp_reference(rank, rendezvous):
    from rlinf.hybrid_engines.megatron.lm_head import chunked_vocab_parallel_log_probs

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(17)
        hidden = torch.randn(9, 5, requires_grad=True)
        full_weight = torch.randn(22, 5, requires_grad=True)
        labels = torch.tensor([0, 10, 11, 21, 3, 16, 7, 18, 20])
        mask = torch.tensor([True, False, True, True, True, True, False, True, True])
        scales = torch.randn(9)
        reference = (hidden @ full_weight.t() / 0.7).log_softmax(-1)
        reference = (
            reference.gather(1, labels[:, None]).squeeze(1).masked_fill(~mask, 0)
        )
        dh, dw = torch.autograd.grad((reference * scales).sum(), (hidden, full_weight))
        shard = full_weight.detach().chunk(2)[rank].clone().requires_grad_()
        actual = chunked_vocab_parallel_log_probs(
            hidden,
            shard,
            labels,
            mask,
            chunk_size=3,
            temperature=0.7,
            tp_group=dist.group.WORLD,
        )
        (actual["log_probs"] * scales).sum().backward()
        dist.all_reduce(hidden.grad)
        torch.testing.assert_close(actual["log_probs"], reference, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(hidden.grad, dh, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(shard.grad, dw.chunk(2)[rank], atol=3e-6, rtol=3e-6)
    finally:
        dist.destroy_process_group()


def test_chunked_lm_head_two_rank_vocab_shards(tmp_path):
    if not dist.is_gloo_available():
        pytest.skip("The TP reference test requires Gloo")
    mp.spawn(
        _chunked_lm_head_tp_reference, args=((tmp_path / "tp-init").as_uri(),), nprocs=2
    )


def test_chunked_lm_head_accumulates_bias_gradient_across_chunks():
    from rlinf.hybrid_engines.megatron.lm_head import chunked_vocab_parallel_log_probs

    # Equal logits give a bias gradient of (+0.5, -0.5) for each target zero.
    hidden = torch.zeros(1024, 1, dtype=torch.bfloat16)
    weight = hidden.new_zeros(2, 1)
    bias = hidden.new_zeros(2, requires_grad=True)
    labels = torch.zeros(1024, dtype=torch.long)
    scores = chunked_vocab_parallel_log_probs(
        hidden, weight, labels, labels == 0, bias=bias, chunk_size=2
    )
    scores["log_probs"].sum().backward()
    torch.testing.assert_close(bias.grad, bias.new_tensor([512, -512]), rtol=0, atol=0)


def test_chunked_lm_head_accumulates_bf16_weight_gradient_across_chunks():
    from rlinf.hybrid_engines.megatron.lm_head import chunked_vocab_parallel_log_probs

    # Constant hidden=1 with equal logits gives (+0.5, -0.5) per token, which
    # saturates at 256 if accumulated in BF16 across 2-token chunks.
    hidden = torch.ones(4096, 1, dtype=torch.bfloat16)
    weight = hidden.new_zeros(2, 1, requires_grad=True)
    labels = torch.zeros(4096, dtype=torch.long)
    scores = chunked_vocab_parallel_log_probs(
        hidden, weight, labels, labels == 0, chunk_size=2
    )
    scores["log_probs"].sum().backward()
    torch.testing.assert_close(
        weight.grad, weight.new_tensor([[2048.0], [-2048.0]]), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "dtype,tokens,chunk_size,need_dummy_grad",
    [
        (torch.bfloat16, 131_072, 256, False),
        (torch.float16, 8_192, 2, True),
    ],
)
def test_chunked_lm_head_accumulates_low_precision_main_grad_in_fp32(
    dtype, tokens, chunk_size, need_dummy_grad
):
    from rlinf.hybrid_engines.megatron.lm_head import chunked_vocab_parallel_log_probs

    # Accumulating each chunk directly into a BF16/FP16 main_grad saturates at
    # +/-0.25 once per-chunk mean updates fall below half a ULP; FP32 tiled
    # accumulation flushed once per microbatch matches dense backward (+/-0.5).
    hidden = torch.ones(tokens, 1, dtype=dtype)
    labels = torch.zeros(tokens, dtype=torch.long)
    mask = torch.ones(tokens, dtype=torch.bool)
    weight = torch.nn.Parameter(torch.zeros(2, 1, dtype=dtype))
    weight.main_grad = torch.zeros_like(weight)

    for step in (1, 2):
        weight.grad = None
        weight.grad_added_to_main_grad = False
        scores = chunked_vocab_parallel_log_probs(
            hidden,
            weight,
            labels,
            mask,
            chunk_size=chunk_size,
            gradient_accumulation_fusion=True,
            need_dummy_grad=need_dummy_grad,
        )
        scores["log_probs"].mean().backward()
        torch.testing.assert_close(
            weight.main_grad,
            weight.new_tensor([[0.5 * step], [-0.5 * step]]),
            rtol=0,
            atol=0,
        )
        assert weight.grad_added_to_main_grad
        if need_dummy_grad:
            torch.testing.assert_close(weight.grad, torch.zeros_like(weight))
        else:
            assert weight.grad is None


_MG_ACTOR_METRIC_KEYS = (
    "actor/final_loss",
    "actor/policy_loss",
    "actor/policy_loss_abs",
    "actor/kl_loss",
    "actor/entropy_loss",
    "actor/ratio",
    "actor/approx_kl",
    "actor/clip_fraction",
)
_MG_CRITIC_METRIC_KEYS = (
    "critic/final_value_loss",
    "critic/value_loss",
    "critic/value_clip_ratio",
    "critic/explained_variance",
)


def test_build_transformer_config_validates_mcore_customization_and_attention_backend(
    monkeypatch,
):
    """mcore_customization_config converts attention_backend and preserves provider fields."""
    pytest.importorskip("megatron.core")
    from megatron.core.transformer.enums import AttnBackend

    from rlinf.config import build_transformer_config

    monkeypatch.setattr("megatron.training.global_vars.get_timers", lambda: None)

    base_cfg = OmegaConf.create(
        {
            "num_layers": 2,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "ffn_hidden_size": 128,
            "precision": "bf16",
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "virtual_pipeline_model_parallel_size": None,
            "sequence_parallel": False,
            "context_parallel_size": 1,
            "expert_model_parallel_size": 1,
            "expert_tensor_parallel_size": 1,
            "use_cpu_initialization": False,
            "gradient_accumulation_fusion": False,
            "bias_activation_fusion": False,
            "bias_dropout_fusion": False,
            "masked_softmax_fusion": False,
            "persist_layer_norm": False,
            "apply_rope_fusion": False,
            "recompute_granularity": None,
            "recompute_method": None,
            "recompute_num_layers": None,
        }
    )

    # Top-level model.attention_backend is rejected in favor of mcore_customization_config.
    with pytest.raises(
        ValueError, match="model.mcore_customization_config.attention_backend"
    ):
        build_transformer_config(
            OmegaConf.merge(base_cfg, {"attention_backend": "flash"})
        )

    cfg_custom = OmegaConf.merge(
        base_cfg,
        {
            "mcore_customization_config": {
                "attention_backend": "fused",
                "provider_specific_flag": True,
            }
        },
    )
    tc_custom = build_transformer_config(cfg_custom)
    assert tc_custom.attention_backend == AttnBackend.fused
    assert tc_custom.provider_specific_flag is True

    with pytest.raises(ValueError, match="Unknown Megatron attention backend"):
        build_transformer_config(
            OmegaConf.merge(
                base_cfg,
                {"mcore_customization_config": {"attention_backend": "not_a_backend"}},
            )
        )

    with pytest.raises(
        ValueError, match="mcore_customization_config must be a mapping"
    ):
        build_transformer_config(
            OmegaConf.merge(base_cfg, {"mcore_customization_config": ["flash"]})
        )


def test_patch_mcore_cpu_offload_checkpoint_load():
    """CPU-offload checkpoint helper handles native fp32 params and HDO state keys."""
    pytest.importorskip("megatron.core")
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import (
        HybridDeviceOptimizer,
    )
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        _patch_mcore_cpu_offload_checkpoint_load,
    )

    orig_hdo_update = HybridDeviceOptimizer._update_fp32_params_by_new_state
    orig_dist_set = DistributedOptimizer._set_main_param_and_optimizer_states

    with _patch_mcore_cpu_offload_checkpoint_load(False):
        assert HybridDeviceOptimizer._update_fp32_params_by_new_state is orig_hdo_update
        assert (
            DistributedOptimizer._set_main_param_and_optimizer_states is orig_dist_set
        )

    with _patch_mcore_cpu_offload_checkpoint_load(True):
        # Native fp32 param missing from param_to_fp32_param falls back to inner param.
        native_fp32 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        inner_copy = torch.zeros(4, dtype=torch.float32)
        hdo_stub = SimpleNamespace(
            param_update_in_fp32=True,
            state={native_fp32: {"master_param": torch.full((4,), 3.5)}},
            param_to_fp32_param={},
            param_to_inner_param={native_fp32: inner_copy},
        )
        HybridDeviceOptimizer._update_fp32_params_by_new_state(hdo_stub)
        torch.testing.assert_close(inner_copy, torch.full((4,), 3.5))

        # DistributedOptimizer skips step, copies master_param from param, and syncs inner
        # even when main_param / master_param are requires_grad=True native-fp32 views.
        model_param = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        backing = torch.zeros(8, dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            main_param = backing[2:6]
            master_param = backing[2:6]
        assert main_param.requires_grad and torch.is_grad_enabled()
        inner_main = torch.zeros(4, dtype=torch.float32)
        exp_avg = torch.zeros(4, dtype=torch.float32)
        exp_avg_sq = torch.zeros(4, dtype=torch.float32)
        step_tensor = torch.tensor(7.0)
        dist_opt_stub = SimpleNamespace(
            ddp_config=SimpleNamespace(use_custom_fsdp=False),
            config=SimpleNamespace(
                use_precision_aware_optimizer_no_fp8_or_ds_fp8=False
            ),
            model_param_group_index_map={model_param: (0, 0)},
            optimizer=SimpleNamespace(
                param_groups=[{"params": [main_param]}],
                state={
                    main_param: {
                        "exp_avg": exp_avg,
                        "exp_avg_sq": exp_avg_sq,
                        "master_param": master_param,
                        "step": step_tensor,
                    }
                },
                param_to_inner_param={main_param: inner_main},
            ),
        )
        DistributedOptimizer._set_main_param_and_optimizer_states(
            dist_opt_stub,
            model_param,
            {
                "param": torch.full((4,), 1.25),
                "exp_avg": torch.full((4,), 0.5),
                "exp_avg_sq": torch.full((4,), 0.25),
            },
        )
        torch.testing.assert_close(main_param, torch.full((4,), 1.25))
        torch.testing.assert_close(inner_main, torch.full((4,), 1.25))
        torch.testing.assert_close(master_param, torch.full((4,), 1.25))
        torch.testing.assert_close(exp_avg, torch.full((4,), 0.5))
        torch.testing.assert_close(exp_avg_sq, torch.full((4,), 0.25))
        torch.testing.assert_close(step_tensor, torch.tensor(7.0))

        # Missing required optimizer state tensor raises loudly instead of silently skipping.
        with pytest.raises(KeyError, match="exp_avg"):
            DistributedOptimizer._set_main_param_and_optimizer_states(
                dist_opt_stub,
                model_param,
                {
                    "param": torch.full((4,), 1.25),
                    "exp_avg_sq": torch.full((4,), 0.25),
                },
            )

        # Custom-FSDP optimizers delegate back to Megatron's original implementation.
        delegated: list[bool] = []
        orig_method = DistributedOptimizer._set_main_param_and_optimizer_states
        DistributedOptimizer._set_main_param_and_optimizer_states = (
            lambda self, param, tensors: delegated.append(True)
        )
        with _patch_mcore_cpu_offload_checkpoint_load(True):
            fsdp_opt_stub = SimpleNamespace(
                ddp_config=SimpleNamespace(use_custom_fsdp=True),
                config=SimpleNamespace(
                    use_precision_aware_optimizer_no_fp8_or_ds_fp8=False
                ),
            )
            DistributedOptimizer._set_main_param_and_optimizer_states(
                fsdp_opt_stub, model_param, {}
            )
        DistributedOptimizer._set_main_param_and_optimizer_states = orig_method
        assert delegated == [True]

    assert HybridDeviceOptimizer._update_fp32_params_by_new_state is orig_hdo_update
    assert DistributedOptimizer._set_main_param_and_optimizer_states is orig_dist_set


@pytest.mark.parametrize(
    ("tp", "cp", "padding"),
    [(1, 1, None), (2, 1, 16), (2, 2, 16)],
)
def test_preprocess_ragged_seqs_padding_seqlen_matches_dense_and_roundtrips(
    monkeypatch, tp, cp, padding
):
    pytest.importorskip("megatron.core")
    from rlinf.hybrid_engines.megatron.utils import (
        postprocess_ragged_seqs,
        preprocess_packed_seqs,
        preprocess_ragged_seqs,
    )

    rows = [
        torch.arange(1, 6, dtype=torch.long),
        torch.arange(10, 19, dtype=torch.long),
        torch.arange(20, 24, dtype=torch.long),
    ]
    raw_lengths = [len(row) for row in rows]
    max_len = max(raw_lengths)
    dense_ids = torch.zeros((len(rows), max_len), dtype=torch.long)
    dense_mask = torch.zeros((len(rows), max_len), dtype=torch.bool)
    for i, row in enumerate(rows):
        dense_ids[i, : len(row)] = row
        dense_mask[i, : len(row)] = True

    shards = []
    params = None
    for cp_rank in range(cp):
        _parallel_groups(monkeypatch, tp, cp, cp_rank)
        ragged_packed, ragged_params = preprocess_ragged_seqs(
            rows, padding_seqlen=padding
        )
        dense_packed, dense_params = preprocess_packed_seqs(
            dense_ids, dense_mask, padding_seqlen=padding
        )
        assert torch.equal(ragged_packed, dense_packed)
        assert torch.equal(ragged_params.cu_seqlens_q, dense_params.cu_seqlens_q)
        assert ragged_params.max_seqlen_q == dense_params.max_seqlen_q
        if padding is not None:
            assert ragged_packed.shape == (1, padding * len(rows) // cp)
        shards.append(ragged_packed)
        params = ragged_params

    # Round-trip recovery ignores trailing zero padding.
    _parallel_groups(monkeypatch, tp, cp, 0)
    if cp > 1:
        from megatron.core import parallel_state

        monkeypatch.setattr(parallel_state, "get_context_parallel_group", lambda: None)
        monkeypatch.setattr(
            torch.distributed,
            "all_gather",
            lambda out_list, tensor, group=None: [
                out.copy_(shard) for out, shard in zip(out_list, shards)
            ],
        )
    restored = postprocess_ragged_seqs(shards[0], params, raw_lengths)
    for got, expected in zip(restored, rows):
        assert torch.equal(got, expected)

    if padding is not None:
        from rlinf.hybrid_engines.megatron import utils as mg_utils

        with pytest.raises(ValueError, match="smaller than aligned packed token count"):
            preprocess_ragged_seqs(rows, padding_seqlen=1)
        alignment = tp * cp * 2 if cp > 1 else tp
        if alignment > 1:
            misaligned = (
                12 if (tp == 2 and cp == 2) else 15
            )  # 12 % (tp*cp) == 0 but 12 % (tp*cp*2) != 0
            with pytest.raises(ValueError, match="must be divisible by alignment"):
                preprocess_ragged_seqs(rows, padding_seqlen=misaligned)

        # Model-owned packing path (prepare_ragged_model_inputs -> prepare_full_model_inputs)
        # must enforce identical padding_seqlen bounds and alignment checks.
        monkeypatch.setattr(mg_utils, "model_packs_inputs", lambda _model: True)
        dummy_model = object()
        full_tokens, full_mask, full_positions, full_params = (
            mg_utils.prepare_ragged_model_inputs(
                rows, dummy_model, padding_seqlen=padding
            )
        )
        assert full_positions is None
        assert full_tokens.shape == full_mask.shape
        assert full_params.cu_seqlens_q[-1].item() == padding * len(rows)
        with pytest.raises(ValueError, match="smaller than aligned packed token count"):
            mg_utils.prepare_ragged_model_inputs(rows, dummy_model, padding_seqlen=1)
        if alignment > 1:
            misaligned = 12 if (tp == 2 and cp == 2) else 15
            with pytest.raises(ValueError, match="must be divisible by alignment"):
                mg_utils.prepare_ragged_model_inputs(
                    rows, dummy_model, padding_seqlen=misaligned
                )


def _make_bridge_qwen3_vl(qwen3_vl_cls, **attrs):
    """Instantiate a real ``Qwen3VLModel`` subclass without loading vision/LM weights."""

    class _LocalBridgeQwen3VL(qwen3_vl_cls):
        def __init__(self, **kw):
            torch.nn.Module.__init__(self)
            for key, value in kw.items():
                setattr(self, key, value)

    return _LocalBridgeQwen3VL(**attrs)


def _make_local_gpt(gpt_cls, **attrs):
    """Instantiate a real ``GPTModel`` subclass without initializing Megatron layers."""

    class _LocalGPT(gpt_cls):
        def __init__(self, **kw):
            torch.nn.Module.__init__(self)
            for key, value in kw.items():
                setattr(self, key, value)

    return _LocalGPT(**attrs)


def _build_local_megatron_worker(
    worker_cls,
    monkeypatch,
    *,
    cfg_overrides=None,
    role: str = "actor",
    rank: int = 0,
):
    """Construct a real Megatron worker on CPU without Ray or NCCL."""
    from megatron.core import parallel_state
    from megatron.training import global_vars
    from testing_workers import CpuTorchPlatform, local_worker_env

    from rlinf.hybrid_engines.megatron import megatron_model_manager as mmm_mod
    from rlinf.utils.placement import PlacementMode, RolloutSyncMode

    role_cfg = {
        "tokenizer": {"tokenizer_model": "/unused"},
        "mcore_gpt": True,
        "spec_name": "local_gpt",
        "offload_optimizer": False,
        "offload_weight": False,
        "offload_grad": False,
        "enable_dp_load_balance": True,
        "pack_traj": True,
        "global_batch_size": 1,
        "micro_batch_size": 1,
        "megatron": {
            "mbridge": True,
            "use_hf_ckpt": False,
            "use_profiler": False,
            "load": "/unused",
        },
        "optim": {
            "use_distributed_optimizer": False,
            "overlap_grad_reduce": False,
        },
        "model": {
            "model_type": "qwen3_vl",
            "model_path": "/tmp/fake-vlm",
            "trust_remote_code": False,
            "encoder_seq_length": 16,
            "variable_seq_lengths": True,
            "moe_token_dispatcher_type": "alltoall",
            "num_layers": 4,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_query_groups": 4,
            "ffn_hidden_size": 128,
            "padded_vocab_size": 128,
            "precision": "bf16",
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "virtual_pipeline_model_parallel_size": None,
            "sequence_parallel": False,
            "context_parallel_size": 1,
            "expert_model_parallel_size": 1,
            "expert_tensor_parallel_size": 1,
            "use_cpu_initialization": False,
            "gradient_accumulation_fusion": False,
            "bias_activation_fusion": False,
            "bias_dropout_fusion": False,
            "masked_softmax_fusion": False,
            "persist_layer_norm": False,
            "apply_rope_fusion": False,
            "recompute_granularity": None,
            "recompute_method": None,
            "recompute_num_layers": None,
        },
    }
    base_cfg = OmegaConf.create(
        {
            "cluster": {"num_nodes": 1, "component_placement": {"actor": "0"}},
            "data": {
                "max_prompt_length": 10,
                "rollout_batch_size": 2,
                "train_data_paths": "/unused",
            },
            "runner": {
                "task_type": "reasoning",
                "enable_dynamic_batch_size": False,
                "max_tokens_per_mbs": 64,
            },
            "rollout": {"group_name": "RolloutGroup"},
            "agentloop": {"is_dynamic_rollout_batch": True},
            "algorithm": {
                "group_size": 1,
                "n_minibatches": 1,
                "logprob_forward_micro_batch_size": 1,
                "kl_beta": 0.0,
                "kl_penalty_type": "low_var_kl",
                "loss_agg_func": "token-mean",
                "calculate_entropy": False,
                "entropy_bonus": 0.0,
                "ratio_clip_eps": 0.2,
                "value_cliprange": 0.2,
                "loss_scales": [],
                "recompute_logprobs": False,
                "sampling_params": {"temperature": 1.0},
            },
            "actor": role_cfg,
            "critic": role_cfg,
        }
    )
    full_cfg = OmegaConf.merge(base_cfg, cfg_overrides or {})

    monkeypatch.setattr(
        mmm_mod, "hf_tokenizer", lambda *_a, **_kw: SimpleNamespace(eos_token_id=0)
    )
    monkeypatch.setattr(mmm_mod, "initialize_megatron", lambda *_a, **_kw: None)
    monkeypatch.setattr(global_vars, "get_timers", lambda: None)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_data_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda: 0)
    if not dist.is_initialized():
        monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)

    placement = SimpleNamespace(
        _placement_mode=PlacementMode.COLLOCATED,
        _rollout_sync_mode=RolloutSyncMode.COLLOCATED,
        is_pipeline=False,
        is_collocated=True,
    )
    with local_worker_env(
        group_name=f"{role.capitalize()}Group", rank=rank, world_size=1, cpu_torch=True
    ):
        if getattr(worker_cls, "__name__", "") == "MegatronVlmSftWorker":
            from test_placement import create_fake_cluster

            from rlinf.workers.sft import megatron_vlm_sft_worker as sft_mod

            monkeypatch.setattr(sft_mod, "Cluster", lambda: create_fake_cluster(1, 1))
            monkeypatch.setattr(sft_mod, "configure_batch_sizes", lambda **kwargs: None)
            monkeypatch.setattr(sft_mod, "get_num_microbatches", lambda: 1)
            monkeypatch.setattr(
                worker_cls, "build_dataloader", lambda self, *a, **kw: ([object()], {})
            )
            worker = worker_cls(full_cfg)
        elif role == "critic":
            worker = worker_cls(full_cfg, placement, role="critic")
        else:
            worker = worker_cls(full_cfg, placement)

    worker._port_lock.close()
    worker.torch_device_type = "cpu"
    worker.torch_platform = CpuTorchPlatform()
    return worker


@pytest.mark.parametrize("abort", [False, True])
def test_megatron_async_checkpoint_finalizes_only_on_success(
    monkeypatch, tmp_path, abort
):
    """MegatronCheckpointTask finalizes queued saves on close and discards them on abort."""
    pytest.importorskip("megatron.core")
    from megatron.core.dist_checkpointing.strategies.async_utils import (
        AsyncCallsQueue,
        AsyncRequest,
    )
    from megatron.training import async_utils, global_vars

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronCheckpointTask,
    )

    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "async-ckpt").as_uri(),
        rank=0,
        world_size=1,
    )
    prev_args = getattr(global_vars, "_GLOBAL_ARGS", None)
    prev_queue = async_utils._async_calls_queue
    global_vars._GLOBAL_ARGS = SimpleNamespace(async_save=True, async_strategy="mcore")
    async_utils._async_calls_queue = AsyncCallsQueue()
    try:
        # A rank with no local shards still participates in distributed finalization.
        tracker = tmp_path / "latest_checkpointed_iteration.txt"
        async_utils.schedule_async_save(AsyncRequest(None, (), [tracker.touch]))
        task = MegatronCheckpointTask()
        task.pending = True
        assert not tracker.exists()
        if abort:
            task.abort()
        else:
            task.close()

        assert async_utils.is_empty_async_queue()
        assert tracker.exists() is not abort
    finally:
        async_utils._async_calls_queue = prev_queue
        global_vars._GLOBAL_ARGS = prev_args
        dist.destroy_process_group()


@pytest.mark.parametrize("cp,padding", [(1, None), (1, 32), (2, None), (2, 32)])
@pytest.mark.parametrize("prepacked", [False, True])
def test_bridge_multimodal_forward_splits_once_on_cpu(
    monkeypatch, cp, padding, prepacked
):
    """Bridge Qwen3VLModel splits packed sequences once across CP ranks and propagates gradients."""
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel

    from rlinf.hybrid_engines.megatron.utils import prepare_full_model_inputs

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda *args: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    ids, mask = _batch()

    class LanguageBackend(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))
            self.rotary_pos_emb = SimpleNamespace(is_thd_format=False)

        def embedding(self, input_ids, position_ids):
            return input_ids.float().T.unsqueeze(-1) * self.weight

        def forward(self, decoder_input, **kwargs):
            self.positions = kwargs["position_ids"]
            return decoder_input.transpose(0, 1)

    for rank in range(cp):
        groups = _parallel_groups(monkeypatch, 2, cp, rank)
        model = _make_bridge_qwen3_vl(
            Qwen3VLModel,
            pg_collection=groups,
            config=SimpleNamespace(sequence_parallel=False, spatial_merge_size=2),
            pre_process=True,
            use_dist_train=False,
            image_token_id=1000,
            video_token_id=1001,
            vision_start_token_id=1002,
            square_merge_size=4,
            language_model=LanguageBackend(),
        )
        tokens, model_mask, params = prepare_full_model_inputs(ids, mask, padding)
        if prepacked:
            from rlinf.hybrid_engines.megatron.megatron_model_manager import (
                MegatronModelManager,
            )

            model.post_process = True
            output = MegatronModelManager.custom_forward(
                model,
                tokens,
                model_mask,
                torch.zeros_like(tokens),
                sequence_parallel=False,
                packed_seq_params=params,
            )
        else:
            output = model(
                input_ids=tokens, attention_mask=model_mask, packed_seq_params=params
            )
        expected = _expected_shard(ids, mask, 2, cp, rank)
        if padding is not None:
            expected = torch.nn.functional.pad(
                expected, (0, padding * 3 // cp - expected.shape[1])
            )
        positions = torch.arange(tokens.shape[1]).expand_as(tokens)
        expected_positions = _expected_shard(positions, model_mask, 2, cp, rank)
        assert torch.equal(model.language_model.positions[0], expected_positions)
        assert torch.equal(output[..., 0], expected.float() * 2)
        output.sum().backward()
        assert model.language_model.weight.grad.item() == expected.sum().item()


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_model_input_ownership_follows_unwrapped_class(internal, wrapped):
    """model_packs_inputs inspects the unwrapped class through Float16Module."""
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.core.transformer.module import Float16Module

    from rlinf.hybrid_engines.megatron.utils import model_packs_inputs

    model = _make_bridge_qwen3_vl(Qwen3VLModel) if internal else torch.nn.Linear(2, 2)
    if wrapped:
        model = Float16Module(
            SimpleNamespace(
                fp16=False, bf16=True, virtual_pipeline_model_parallel_size=None
            ),
            model,
        )
    assert model_packs_inputs(model) is internal


@pytest.mark.parametrize("wrapped_vlm", [False, True])
@pytest.mark.parametrize("loss_scale", [0.0, 0.1, 0.3])
@pytest.mark.parametrize("send_labels", [False, True])
def test_mtp_postprocess_returns_logits_and_auxiliary_gradients(
    monkeypatch, loss_scale, send_labels, wrapped_vlm
):
    """_install_mtp_logits_processor preserves logits output and attaches scaled MTP gradients."""
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.core import parallel_state
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.transformer.multi_token_prediction import (
        MTPLossAutoScaler,
        MTPLossLoggingHelper,
    )

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        _install_mtp_logits_processor,
    )

    monkeypatch.setattr(
        parallel_state, "get_data_parallel_group", lambda **kwargs: None
    )
    monkeypatch.setattr(MTPLossLoggingHelper, "tracker", {"values": torch.zeros(1)})
    monkeypatch.setattr(
        MTPLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0)
    )

    class Head(torch.nn.Linear):
        def forward(self, states, **kwargs):
            return super().forward(states), None

    class LanguageBackend(GPTModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.mtp_process = self.post_process = True
            self.share_embeddings_and_output_weights = False
            self.config = SimpleNamespace(
                mtp_num_layers=1,
                mtp_loss_scaling_factor=loss_scale,
                calculate_per_token_loss=False,
                use_mup=False,
            )
            self.pg_collection = SimpleNamespace(cp=None)
            self.output_layer = Head(2, 3, bias=False)

        def compute_language_model_loss(self, labels, logits):
            return torch.nn.functional.cross_entropy(
                logits.transpose(0, 1).transpose(1, 2), labels, reduction="none"
            )

    model = _make_bridge_qwen3_vl(Qwen3VLModel, language_model=LanguageBackend())
    _install_mtp_logits_processor([model if wrapped_vlm else model.language_model])
    language = model.language_model
    torch.nn.init.constant_(language.output_layer.weight, 0.2)
    with torch.no_grad():
        language.output_layer.weight[0] = torch.tensor([0.1, 0.5])
    backbone = torch.tensor(
        [[[0.2, 0.3]], [[0.4, 0.1]], [[0.5, 0.8]], [[0.2, 0.6]]], requires_grad=True
    )
    mtp = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.eye_(mtp.weight)
    hidden = torch.cat([backbone, mtp(backbone)], dim=0)
    labels = torch.tensor([[0, 1, 2, 1]])
    loss_mask = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    output = language._postprocess(
        hidden,
        None,
        None,
        labels if send_labels else None,
        None,
        None,
        None,
        loss_mask=loss_mask,
    )
    expected = language.output_layer(backbone)[0].transpose(0, 1).contiguous()
    assert torch.equal(output, expected)
    # Isolate the native MTP auxiliary gradient from the main policy loss.
    (output.sum() * 0).backward()
    has_gradient = send_labels and loss_scale > 0
    assert bool(mtp.weight.grad.abs().sum()) is has_gradient
    assert bool(backbone.grad.abs().sum()) is has_gradient
    if send_labels:
        shifted = torch.tensor([[1, 2, 1, 0]])
        shifted_mask = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
        expected_loss = (
            language.compute_language_model_loss(
                shifted, language.output_layer(mtp(backbone))[0]
            )
            * shifted_mask
        ).sum() / 2
        assert torch.allclose(MTPLossLoggingHelper.tracker["values"][0], expected_loss)
        expected_mtp_grad, expected_backbone_grad = torch.autograd.grad(
            expected_loss * loss_scale, (mtp.weight, backbone)
        )
        assert torch.allclose(mtp.weight.grad, expected_mtp_grad)
        assert torch.allclose(backbone.grad, expected_backbone_grad)


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("cp", [1, 2])
@pytest.mark.parametrize("multi_turn", [False, True])
@pytest.mark.parametrize("training,mtp_layers", [(False, 1), (True, 0), (True, 1)])
def test_actor_passes_response_only_mtp_targets(
    monkeypatch, internal, cp, multi_turn, training, mtp_layers
):
    """Single-turn and multi-turn Megatron actors pass shifted response-only MTP targets."""
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel

    from rlinf.hybrid_engines.megatron.utils import preprocess_packed_seqs
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    actor_cls = MAMegatronActor if multi_turn else MegatronActor
    actor = _build_local_megatron_worker(actor_cls, monkeypatch)
    _parallel_groups(monkeypatch, 1, cp, cp - 1)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor)
    ids, mask = _batch()
    response = torch.zeros_like(mask)
    response[0, 10:16] = True
    response[1, 10:12] = True
    actor.return_loss = training
    actor.provider = SimpleNamespace(mtp_num_layers=mtp_layers)
    actor.trains_mtp = bool(mtp_layers)
    expected_mask = torch.zeros_like(mask)
    expected_mask[:, :-1] = response[:, 1:]
    expected_mask, _ = preprocess_packed_seqs(expected_mask, mask)
    expected_labels = torch.zeros_like(ids)
    expected_labels[:, :-1] = ids[:, 1:]
    expected_labels, _ = preprocess_packed_seqs(expected_labels, mask)

    class Checked(Exception):
        pass

    class Backend(Qwen3VLModel if internal else torch.nn.Module):
        pre_process = post_process = True

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, **kwargs):
            if internal:
                for i, (row, valid) in enumerate(zip(ids, mask)):
                    assert torch.equal(
                        kwargs["input_ids"][i, : valid.sum()], row[valid]
                    )
            else:
                expected_ids, _ = preprocess_packed_seqs(ids, mask)
                assert torch.equal(kwargs["input_ids"], expected_ids)
            if training and mtp_layers:
                assert torch.equal(kwargs["loss_mask"], expected_mask.float())
                valid = expected_mask.bool()
                assert torch.equal(kwargs["labels"][valid], expected_labels[valid])
            else:
                assert "labels" not in kwargs
                assert "loss_mask" not in kwargs
            raise Checked

    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "response_mask": response,
        "position_ids": torch.zeros_like(ids),
    }
    if multi_turn:
        from rlinf.data.schema.actor_batch import DynamicActorBatch

        batch = DynamicActorBatch(
            input_ids=[row[valid] for row, valid in zip(ids, mask)],
            response_mask=[row[valid] for row, valid in zip(response, mask)],
        )
    with pytest.raises(Checked):
        actor.get_forward_step_func()(iter([batch]), Backend())


@pytest.mark.parametrize("encoder_only", [False, True])
def test_mtp_processor_preserves_chunks_without_mtp(encoder_only):
    """_install_mtp_logits_processor leaves encoder-only and non-MTP chunks untouched."""
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.core.models.gpt.gpt_model import GPTModel

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        _install_mtp_logits_processor,
    )

    language_model = (
        None if encoder_only else _make_local_gpt(GPTModel, mtp_process=False)
    )
    model = _make_bridge_qwen3_vl(Qwen3VLModel, language_model=language_model)
    _install_mtp_logits_processor([model])
    if not encoder_only:
        assert model.language_model._postprocess.__func__ is GPTModel._postprocess


@pytest.fixture(
    params=[
        ("qwen3_5", False, 0.1),
        ("qwen3_5", True, 0.1),
        ("qwen3_5", False, 0.25),
        ("qwen3_5", True, 0.25),
        ("glm4_moe_lite", False, 0.1),
        ("glm4_moe_lite", True, 0.1),
        ("deepseek_v3", False, 0.1),
        ("deepseek_v3", True, 0.1),
    ]
)
def mtp_configured_actor(request, tmp_path, monkeypatch):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.model_provider import ModelProviderMixin
    from transformers import DeepseekV3Config, Glm4MoeLiteConfig, Qwen3_5Config

    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    model_type, load_mtp, loss_scale = request.param
    if model_type == "qwen3_5":
        config = Qwen3_5Config(architectures=["Qwen3_5ForConditionalGeneration"])
        config.text_config.mtp_num_hidden_layers = 1
        config.text_config.mtp_use_dedicated_embeddings = False
    elif model_type == "glm4_moe_lite":
        config = Glm4MoeLiteConfig(
            architectures=["Glm4MoeLiteForCausalLM"], num_nextn_predict_layers=1
        )
    else:
        config = DeepseekV3Config(
            architectures=["DeepseekV3ForCausalLM"], num_nextn_predict_layers=1
        )
    config.save_pretrained(tmp_path)
    actor = _build_local_megatron_worker(
        MegatronActor,
        monkeypatch,
        rank=1,
        cfg_overrides={
            "actor": {
                "megatron": {"load": str(tmp_path)},
                "model": {
                    "model_type": model_type,
                    "load_mtp": load_mtp,
                    "mtp_loss_scaling_factor": loss_scale,
                    "pipeline_model_parallel_size": 2,
                    "virtual_pipeline_model_parallel_size": 2,
                },
            }
        },
    )

    class ProviderReady(Exception):
        pass

    def stop_before_allocating_model(provider, **kwargs):
        raise ProviderReady

    monkeypatch.setattr(
        ModelProviderMixin, "provide_distributed_model", stop_before_allocating_model
    )
    with pytest.raises(ProviderReady):
        actor.setup_mbridge_model_and_optimizer()
    expected = model_type == "qwen3_5" and load_mtp
    assert actor.trains_mtp is expected
    assert actor.provider.mtp_num_layers == (
        int(load_mtp) if model_type == "qwen3_5" else 1
    )
    assert actor.provider.pipeline_model_parallel_size == 2
    assert actor.provider.virtual_pipeline_model_parallel_size == 2
    if expected:
        assert actor.provider.mtp_loss_scaling_factor == loss_scale
    actor.expected_mtp_training = expected
    return actor


@pytest.mark.parametrize("multi_turn", [False, True])
def test_actor_mtp_opt_in_is_independent_of_checkpoint_layers(
    mtp_configured_actor, monkeypatch, multi_turn
):
    """MTP targets are passed only when the actor opted into MTP training, not merely checkpoint layers."""
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    actor = mtp_configured_actor
    if multi_turn:
        ma_actor = _build_local_megatron_worker(MAMegatronActor, monkeypatch)
        ma_actor.trains_mtp = actor.trains_mtp
        ma_actor.provider = actor.provider
        ma_actor.expected_mtp_training = actor.expected_mtp_training
        actor = ma_actor
    _parallel_groups(monkeypatch, 1, 1, 0)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor)
    actor.return_loss = True

    class Checked(Exception):
        pass

    class Backend(torch.nn.Module):
        pre_process = post_process = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, **kwargs):
            assert ("labels" in kwargs) is actor.expected_mtp_training
            assert ("loss_mask" in kwargs) is actor.expected_mtp_training
            raise Checked

    ids, mask = _batch()
    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "response_mask": mask,
        "position_ids": torch.zeros_like(ids),
    }
    if multi_turn:
        from rlinf.data.schema.actor_batch import DynamicActorBatch

        batch = DynamicActorBatch(
            input_ids=[row[valid] for row, valid in zip(ids, mask)],
            response_mask=[row[valid] for row, valid in zip(mask, mask)],
        )
    with pytest.raises(Checked):
        actor.get_forward_step_func()(iter([batch]), Backend())


def test_training_step_mtp_metric_requires_opt_in(
    mtp_configured_actor, monkeypatch, tmp_path
):
    """MegatronWorker.training_step reports and clears actor/mtp_loss only when MTP training is enabled."""
    from megatron.core import parallel_state
    from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

    import rlinf.workers.megatron_worker as worker_module
    from rlinf.scheduler import Worker

    actor = mtp_configured_actor
    actor.lr_scheduler = SimpleNamespace(step=lambda **kwargs: None)

    class Backend(torch.nn.Linear):
        def __init__(self):
            super().__init__(2, 2)
            self.config = SimpleNamespace()

        def zero_grad_buffer(self):
            self.zero_grad()

    class Optimizer(torch.optim.SGD):
        def scale_loss(self, loss):
            return loss

        def step(self):
            super().step()
            return True, 0.0, 0

    actor.model = [Backend()]
    actor.optimizer = Optimizer(actor.model[0].parameters(), lr=0.01)
    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(
            synchronize=lambda: None, ipc_collect=lambda: None, empty_cache=lambda: None
        ),
    )
    monkeypatch.setattr(worker_module, "get_num_microbatches", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_data_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        parallel_state, "get_pipeline_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(
        worker_module,
        "get_forward_backward_func",
        lambda: lambda **kwargs: [{"policy_loss": torch.tensor(0.0)}],
    )
    monkeypatch.setattr(
        MTPLossLoggingHelper, "tracker", {"values": torch.tensor([2.0])}
    )
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'metrics'}", rank=0, world_size=1
    )
    try:
        metrics = actor.training_step({"input_ids": torch.ones(1, 4, dtype=torch.long)})
        assert ("actor/mtp_loss" in metrics) is actor.expected_mtp_training
        if actor.expected_mtp_training:
            assert metrics["actor/mtp_loss"] == 2.0
            assert not MTPLossLoggingHelper.tracker["values"].any()
        else:
            assert MTPLossLoggingHelper.tracker["values"].item() == 2.0
    finally:
        torch.distributed.destroy_process_group()


def test_mtp_postprocess_installation_requires_training(
    mtp_configured_actor, monkeypatch
):
    """setup_mbridge_model_and_optimizer installs the MTP logits processor only when training MTP."""
    from functools import partial

    import megatron.training.global_vars as global_vars
    import megatron.training.training as training
    from megatron.bridge.models.model_provider import ModelProviderMixin
    from megatron.core.models.gpt.gpt_model import GPTModel

    actor = mtp_configured_actor
    model = _make_local_gpt(GPTModel, mtp_process=bool(actor.provider.mtp_num_layers))
    original = model._postprocess
    monkeypatch.setattr(
        ModelProviderMixin, "provide_distributed_model", lambda *a, **kw: [model]
    )

    class ModelReady(Exception):
        pass

    def stop_before_optimizer(args):
        raise ModelReady

    monkeypatch.setattr(
        training, "get_megatron_optimizer_config", stop_before_optimizer
    )
    prev_args = getattr(global_vars, "_GLOBAL_ARGS", None)
    global_vars._GLOBAL_ARGS = SimpleNamespace()
    try:
        with pytest.raises(ModelReady):
            actor.setup_mbridge_model_and_optimizer()
    finally:
        global_vars._GLOBAL_ARGS = prev_args
    if actor.expected_mtp_training:
        assert isinstance(model._postprocess, partial)
        assert model._postprocess.func == original
    else:
        assert model._postprocess == original


def _make_mm_group_payload(
    *,
    group_id: int,
    image_blobs: dict[str, bytes],
    image_hash: str,
    input_ids: list[int],
    output_ids: list[int],
    logprobs: list[float],
) -> GroupPayload:
    return GroupPayload(
        group_id=group_id,
        image_blobs=image_blobs,
        parts=[
            PayloadPart(
                group_id=group_id,
                traj_index=0,
                turn_index=0,
                input_ids=input_ids,
                output_ids=output_ids,
                logprobs=logprobs,
                version_start=1,
                weight_version=1,
                finish_reason={"type": "stop"},
                image_hashes=[image_hash],
                prompt_tokens=len(input_ids),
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
                        "kept_lens": {0: len(output_ids)},
                        "continues_prev": [False],
                        "is_end": {0: True},
                        "not_training": {},
                        "extra_fields_train": {},
                    }
                },
            ),
        ],
    )


def test_ma_megatron_actor_rejects_multimodal_payloads_and_forwards_inputs(
    monkeypatch,
):
    """Non-Bridge Megatron actors fail fast on multimodal payloads and forward ragged inputs."""
    pytest.importorskip("megatron.core")
    from megatron.core.packed_seq_params import PackedSeqParams
    from transformers import AutoProcessor

    from rlinf.hybrid_engines.megatron.multimodal_inputs import (
        build_ragged_model_inputs,
    )
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
    from rlinf.workers.critic.ma_megatron_critic_worker import MAMegatronCritic

    load_called = False

    def _fail_if_loaded(*args, **kwargs):
        nonlocal load_called
        load_called = True
        raise AssertionError("AutoProcessor must not be loaded for non-Bridge actors")

    monkeypatch.setattr(AutoProcessor, "from_pretrained", _fail_if_loaded)

    mm_payload = _make_mm_group_payload(
        group_id=9,
        image_blobs={"h0": b"img"},
        image_hash="h0",
        input_ids=[99, 2],
        output_ids=[3],
        logprobs=[-0.1],
    )
    delivery = GroupDelivery(
        group_id=9,
        task_name="mm",
        payload_ref=PayloadRef(locator="channel://Payload", key=9),
    )
    inline_mm = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        input_ids=[[1, 2, 3]],
        prompt_lengths=[2],
        response_lengths=[1],
        is_end=[True],
        rewards=[1.0],
        multi_modal_inputs=[{"pixel_values": torch.ones(1, 3)}],
    )

    plain_model = torch.nn.Linear(2, 2)
    plain_model.post_process = False
    for mbridge_flag, model_list in ((False, None), (True, [plain_model])):
        actor = _build_local_megatron_worker(
            MAMegatronActor,
            monkeypatch,
            cfg_overrides={"actor": {"megatron": {"mbridge": mbridge_flag}}},
        )
        actor.model = model_list
        actor._payload_channels = [_StubPayloadChannel("Payload", {9: mm_payload})]
        with pytest.raises(NotImplementedError, match="Megatron-Bridge Qwen3VLModel"):
            actor._receive_rollout_result(_LocalDeliveryChannel(delivery))
        with pytest.raises(NotImplementedError, match="Megatron-Bridge Qwen3VLModel"):
            actor._receive_rollout_result(_LocalDeliveryChannel(inline_mm))
    assert not load_called

    # Real TP=2, CP=2 text-only ragged packing and non-Bridge multimodal rejection.
    _parallel_groups(monkeypatch, tp=2, cp=2, rank=0)
    text_rows = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
    text_inputs = build_ragged_model_inputs(
        {"input_ids": text_rows}, plain_model, text_rows
    )
    assert isinstance(text_inputs["packed_seq_params"], PackedSeqParams)
    assert text_inputs["position_ids"] is not None
    assert "pixel_values" not in text_inputs

    with pytest.raises(ValueError, match="Megatron-Bridge Qwen3VLModel"):
        build_ragged_model_inputs(
            {
                "input_ids": text_rows,
                "multi_modal_inputs": [
                    {"mm_token_type_ids": torch.zeros(3, dtype=torch.uint8)},
                    None,
                ],
            },
            plain_model,
            text_rows,
        )

    actor_calls: list[dict] = []
    actor = _build_local_megatron_worker(MAMegatronActor, monkeypatch)
    _parallel_groups(monkeypatch, tp=2, cp=2, rank=0)
    actor.return_loss = False
    actor.custom_forward = lambda model, **kw: actor_calls.append(kw) or {
        "log_probs": None
    }
    actor.get_forward_step_func()(iter([{"input_ids": text_rows}]), plain_model)
    assert len(actor_calls) == 1
    assert isinstance(actor_calls[0]["packed_seq_params"], PackedSeqParams)
    assert torch.equal(actor_calls[0]["input_ids"], text_inputs["input_ids"])

    critic_calls: list[dict] = []
    critic = _build_local_megatron_worker(MAMegatronCritic, monkeypatch, role="critic")
    _parallel_groups(monkeypatch, tp=2, cp=2, rank=0)
    critic.return_loss = False
    critic.custom_forward = lambda model, **kw: critic_calls.append(kw) or torch.zeros(
        1
    )
    critic.get_forward_step_func()(iter([{"input_ids": text_rows}]), plain_model)
    assert len(critic_calls) == 1
    assert isinstance(critic_calls[0]["packed_seq_params"], PackedSeqParams)
    assert torch.equal(critic_calls[0]["input_ids"], text_inputs["input_ids"])


def test_ma_megatron_actor_bridge_multimodal_receive_and_cache(monkeypatch):
    """Bridge VLM actor assembles multimodal deliveries and caches its HF processor."""
    pytest.importorskip("megatron.bridge")
    import hashlib
    import io

    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from PIL import Image
    from transformers import AutoProcessor

    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    fake_vlm = _make_bridge_qwen3_vl(
        Qwen3VLModel,
        image_token_id=99,
        video_token_id=97,
        vision_start_token_id=98,
    )

    class _FakeImageProcessor:
        merge_size = 2

        def __call__(self, *, images, return_tensors="pt", device=None):
            del return_tensors, device
            return {
                "pixel_values": torch.ones((len(images), 3), dtype=torch.float32),
                "image_grid_thw": torch.tensor(
                    [[1, 2, 2]] * len(images), dtype=torch.long
                ),
            }

    class _FakeProcessor:
        image_token_id = 65
        image_processor = _FakeImageProcessor()

    load_calls: list[tuple[str, bool]] = []
    fake_processor = _FakeProcessor()

    def _fake_from_pretrained(path, *, trust_remote_code=True):
        load_calls.append((path, trust_remote_code))
        return fake_processor

    monkeypatch.setattr(AutoProcessor, "from_pretrained", _fake_from_pretrained)

    buf = io.BytesIO()
    Image.new("RGB", (2, 2), color=(10, 20, 30)).save(buf, format="PNG")
    img_bytes = buf.getvalue()
    img_hash = hashlib.sha256(img_bytes).hexdigest()

    mm_payload = _make_mm_group_payload(
        group_id=9,
        image_blobs={img_hash: img_bytes},
        image_hash=img_hash,
        input_ids=[65, 66],
        output_ids=[201, 202],
        logprobs=[-0.5, -0.25],
    )
    payload_channel = _StubPayloadChannel("Payload", {9: mm_payload})
    delivery = GroupDelivery(
        group_id=9,
        task_name="osworld",
        payload_ref=PayloadRef(locator="channel://Payload", key=9),
    )

    actor = _build_local_megatron_worker(MAMegatronActor, monkeypatch)
    actor.model = [fake_vlm]
    actor._payload_channels = [payload_channel]

    assembled = actor._receive_rollout_result(_LocalDeliveryChannel(delivery))
    assert isinstance(assembled, DynamicRolloutResult)
    assert assembled.input_ids == [[65, 66, 201, 202]]
    assert assembled.multi_modal_inputs is not None
    assert assembled.multi_modal_inputs[0]["pixel_values"].shape == (1, 3)
    assert assembled.multi_modal_inputs[0]["image_grid_thw"].tolist() == [[1, 2, 2]]
    assert assembled.multi_modal_inputs[0]["mm_token_type_ids"].tolist() == [1, 0, 0, 0]
    assert payload_channel.removed_keys == [(9, True)]
    assert load_calls == [("/tmp/fake-vlm", False)]
    assert actor._get_mm_processor() is fake_processor
    assert len(load_calls) == 1


def test_ma_megatron_bridge_ragged_multimodal_dispatch(monkeypatch):
    """build_ragged_model_inputs packs mixed image/video/text microbatches under TP/CP."""
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.core.packed_seq_params import PackedSeqParams

    from rlinf.hybrid_engines.megatron.multimodal_inputs import (
        build_ragged_model_inputs,
    )

    fake_vlm = _make_bridge_qwen3_vl(
        Qwen3VLModel,
        image_token_id=99,
        video_token_id=97,
        vision_start_token_id=98,
    )
    _parallel_groups(monkeypatch, tp=2, cp=2, rank=0)

    mm_rows = [
        torch.tensor([1, 98, 99, 99, 2]),
        torch.tensor([3, 4, 5]),
        torch.tensor([6, 7]),
    ]
    mm_batch = {
        "input_ids": mm_rows,
        "multi_modal_inputs": [
            {
                "pixel_values": torch.ones(2, 4),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                "mm_token_type_ids": torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.uint8),
            },
            {"mm_token_type_ids": torch.tensor([0, 0, 0], dtype=torch.uint8)},
            None,
        ],
    }
    mm_inputs = build_ragged_model_inputs(mm_batch, fake_vlm, mm_rows)
    assert isinstance(mm_inputs["packed_seq_params"], PackedSeqParams)
    assert mm_inputs["input_ids"].shape == (3, 8)
    assert mm_inputs["attention_mask"].shape == (3, 8)
    assert mm_inputs["pixel_values"].shape == (2, 4)
    assert mm_inputs["image_grid_thw"].shape == (1, 3)
    assert "mm_token_type_ids" not in mm_inputs
    assert mm_inputs["packed_seq_params"].cu_seqlens_q.tolist() == [0, 8, 16, 24]

    text_mm_rows = [torch.tensor([10, 11, 12])]
    text_mm_inputs = build_ragged_model_inputs(
        {
            "input_ids": text_mm_rows,
            "multi_modal_inputs": [
                {"mm_token_type_ids": torch.tensor([0, 0, 0], dtype=torch.uint8)}
            ],
        },
        fake_vlm,
        text_mm_rows,
    )
    assert "pixel_values" not in text_mm_inputs
    assert text_mm_inputs["input_ids"].shape == (1, 8)

    vid_rows = [torch.tensor([1, 98, 97, 97, 2]), torch.tensor([3, 98, 99, 4])]
    vid_only_inputs = build_ragged_model_inputs(
        {
            "input_ids": vid_rows,
            "multi_modal_inputs": [
                {
                    "pixel_values_videos": torch.full((2, 4), 2.0),
                    "video_grid_thw": torch.tensor([[2, 2, 2]]),
                    "mm_token_type_ids": torch.tensor(
                        [0, 0, 2, 2, 0], dtype=torch.uint8
                    ),
                },
                None,
            ],
        },
        fake_vlm,
        [vid_rows[0], torch.tensor([3, 4, 5])],
    )
    assert vid_only_inputs["pixel_values_videos"].shape == (2, 4)
    assert vid_only_inputs["video_grid_thw"].tolist() == [[2, 2, 2]]


def test_ma_megatron_bridge_ragged_multimodal_validation(monkeypatch):
    """build_ragged_model_inputs validates CP image+video mixing, row counts, and stray visual tokens."""
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel

    from rlinf.hybrid_engines.megatron.multimodal_inputs import (
        build_ragged_model_inputs,
    )

    fake_vlm = _make_bridge_qwen3_vl(
        Qwen3VLModel,
        image_token_id=99,
        video_token_id=97,
        vision_start_token_id=98,
    )
    _parallel_groups(monkeypatch, tp=2, cp=2, rank=0)

    vid_rows = [torch.tensor([1, 98, 97, 97, 2]), torch.tensor([3, 98, 99, 4])]
    mixed_img_vid_batch = {
        "input_ids": vid_rows,
        "multi_modal_inputs": [
            {
                "pixel_values_videos": torch.full((2, 4), 2.0),
                "video_grid_thw": torch.tensor([[2, 2, 2]]),
                "mm_token_type_ids": torch.tensor([0, 0, 2, 2, 0], dtype=torch.uint8),
            },
            {
                "pixel_values": torch.ones(1, 4),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                "mm_token_type_ids": torch.tensor([0, 0, 1, 0], dtype=torch.uint8),
            },
        ],
    }
    with pytest.raises(
        ValueError,
        match="Mixed image and video inputs in the same microbatch are not supported with context_parallel_size > 1",
    ):
        build_ragged_model_inputs(mixed_img_vid_batch, fake_vlm, vid_rows)

    _parallel_groups(monkeypatch, tp=2, cp=1, rank=0)
    vid_inputs = build_ragged_model_inputs(mixed_img_vid_batch, fake_vlm, vid_rows)
    assert vid_inputs["pixel_values"].shape == (1, 4)
    assert vid_inputs["image_grid_thw"].tolist() == [[1, 2, 2]]
    assert vid_inputs["pixel_values_videos"].shape == (2, 4)
    assert vid_inputs["video_grid_thw"].tolist() == [[2, 2, 2]]
    _parallel_groups(monkeypatch, tp=2, cp=2, rank=0)

    text_mm_rows = [torch.tensor([10, 11, 12])]
    no_start_vlm = _make_bridge_qwen3_vl(
        Qwen3VLModel,
        image_token_id=99,
        video_token_id=97,
        vision_start_token_id=None,
    )
    build_ragged_model_inputs(
        {
            "input_ids": text_mm_rows,
            "multi_modal_inputs": [
                {"mm_token_type_ids": torch.tensor([0, 0, 0], dtype=torch.uint8)}
            ],
        },
        no_start_vlm,
        text_mm_rows,
    )

    with pytest.raises(ValueError, match="expected 1 rows, got 2"):
        build_ragged_model_inputs(
            {
                "input_ids": text_mm_rows,
                "multi_modal_inputs": [
                    {"mm_token_type_ids": torch.zeros(3, dtype=torch.uint8)},
                    None,
                ],
            },
            fake_vlm,
            text_mm_rows,
        )
    with pytest.raises(ValueError, match="must match input_ids length"):
        build_ragged_model_inputs(
            {
                "input_ids": text_mm_rows,
                "multi_modal_inputs": [
                    {"mm_token_type_ids": torch.zeros(2, dtype=torch.uint8)}
                ],
            },
            fake_vlm,
            text_mm_rows,
        )
    for stray_tokens in ([1, 99, 2], [1, 97, 2], [1, 98, 2]):
        bad_rows = [torch.tensor(stray_tokens)]
        bad_batch = {
            "input_ids": bad_rows,
            "multi_modal_inputs": [
                {"mm_token_type_ids": torch.tensor([0, 0, 0], dtype=torch.uint8)}
            ],
        }
        with pytest.raises(ValueError, match="literal visual special token"):
            build_ragged_model_inputs(bad_batch, fake_vlm, bad_rows)


def test_mbridge_vlm_rejects_overlap_grad_reduce_when_vision_unfrozen(monkeypatch):
    """Dynamic Megatron-Bridge VLM RL setup rejects overlap_grad_reduce=True before model allocation, while SFT and frozen vision return (model, optimizer, lr_scheduler)."""
    pytest.importorskip("megatron.bridge")
    from dataclasses import dataclass, field

    from megatron.bridge import AutoBridge
    from megatron.training import training as megatron_training

    from rlinf.hybrid_engines.megatron import megatron_model_manager as mmm_mod
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
    from rlinf.workers.critic.ma_megatron_critic_worker import MAMegatronCritic
    from rlinf.workers.sft.megatron_vlm_sft_worker import MegatronVlmSftWorker

    provide_calls = 0

    @dataclass
    class _FakeVLMProvider:
        vision_config: SimpleNamespace = field(default_factory=SimpleNamespace)
        mrope_section: list[int] = field(default_factory=lambda: [16, 24, 24])
        position_embedding_type: str = "mrope"
        freeze_language_model: bool = False
        freeze_vision_model: bool = False
        freeze_vision_projection: bool = False

        def finalize(self):
            return None

        def provide_distributed_model(self, ddp_config):
            nonlocal provide_calls
            provide_calls += 1
            return ["fake_model"]

    fake_bridge = SimpleNamespace(
        to_megatron_provider=lambda load_weights=True: _FakeVLMProvider()
    )
    monkeypatch.setattr(
        AutoBridge,
        "from_hf_pretrained",
        classmethod(lambda cls, path, trust_remote_code=True: fake_bridge),
    )
    monkeypatch.setattr(mmm_mod, "resolve_attn_implementation", lambda: "sdpa")
    monkeypatch.setattr(
        mmm_mod,
        "get_args",
        lambda: SimpleNamespace(enable_gloo_process_groups=False),
    )
    monkeypatch.setattr(
        megatron_training,
        "get_megatron_optimizer_config",
        lambda args: ("opt_cfg", {}),
    )
    monkeypatch.setattr(
        mmm_mod, "get_megatron_optimizer", lambda *args, **kwargs: "fake_opt"
    )
    monkeypatch.setattr(
        mmm_mod, "get_optimizer_param_scheduler", lambda opt: "fake_sched"
    )

    def _make_worker(cls, freeze_vm: bool, freeze_vp: bool):
        role = "critic" if cls is MAMegatronCritic else "actor"
        return _build_local_megatron_worker(
            cls,
            monkeypatch,
            role=role,
            rank=1,
            cfg_overrides={
                role: {
                    "megatron": {"load": "/tmp/fake-vlm"},
                    "model": {
                        "model_type": "qwen3_vl",
                        "freeze_vision_model": freeze_vm,
                        "freeze_vision_projection": freeze_vp,
                    },
                    "optim": {
                        "use_distributed_optimizer": True,
                        "overlap_grad_reduce": True,
                    },
                }
            },
        )

    for cls in (MAMegatronActor, MAMegatronCritic):
        for freeze_vm, freeze_vp in ((False, False), (True, False), (False, True)):
            with pytest.raises(ValueError, match="overlap_grad_reduce=True"):
                _make_worker(
                    cls, freeze_vm, freeze_vp
                ).setup_mbridge_model_and_optimizer()
    assert provide_calls == 0

    for cls, freeze_vm, freeze_vp in (
        (MAMegatronActor, True, True),
        (MAMegatronCritic, True, True),
        (MegatronVlmSftWorker, False, False),
    ):
        model, optimizer, lr_scheduler = _make_worker(
            cls, freeze_vm, freeze_vp
        ).setup_mbridge_model_and_optimizer()
        assert (model, optimizer, lr_scheduler) == (
            ["fake_model"],
            "fake_opt",
            "fake_sched",
        )
    assert provide_calls == 3

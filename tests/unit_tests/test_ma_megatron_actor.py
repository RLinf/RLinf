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

import copy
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


def test_get_step_batch_assembles_delivered_groups(monkeypatch):
    """MAMegatronActor.get_step_batch assembles a GroupDelivery through
    receive_rollout_result."""
    pytest.importorskip("megatron.core")
    from megatron.core import parallel_state

    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    actor = MAMegatronActor.__new__(MAMegatronActor)
    actor.cfg = OmegaConf.create(
        {
            "data": {"rollout_batch_size": 1},
            "algorithm": {"group_size": 1, "recompute_logprobs": False},
        }
    )
    actor.enable_dp_load_balance = False
    payload_channel = _StubPayloadChannel("Payload", {7: _sample_group_payload(7)})
    actor._payload_channels = [payload_channel]
    delivery = GroupDelivery(
        group_id=7,
        task_name="searchr1",
        payload_ref=PayloadRef(locator="channel://Payload", key=7),
    )
    monkeypatch.setattr(parallel_state, "get_data_parallel_world_size", lambda: 1)
    channel = _LocalDeliveryChannel(delivery)

    _batch, results = actor.get_step_batch(channel)

    assert len(results) == 1
    assert results[0].group_id == 7
    assert results[0].task_name == "searchr1"
    assert payload_channel.removed_keys == [(7, True)]
    assert channel.get_count == 1


def test_ma_fsdp_actor_get_step_batch_assembles_delivered_groups(monkeypatch):
    """MAFSDPActor.get_step_batch assembles a GroupDelivery through the shared
    read-side helpers."""
    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    actor = MAFSDPActor.__new__(MAFSDPActor)
    actor.cfg = OmegaConf.create(
        {
            "data": {"rollout_batch_size": 1},
            "algorithm": {"group_size": 1, "recompute_logprobs": False},
        }
    )
    actor.enable_dp_load_balance = False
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
    from contextlib import nullcontext
    from types import SimpleNamespace

    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.scheduler import Worker
    from rlinf.utils.placement import PlacementMode
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor
    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

    monkeypatch.setattr(Worker, "__init__", lambda self: None)
    monkeypatch.setattr(FSDPModelManager, "__init__", lambda self, *a, **kw: None)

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
    base = FSDPActor.__new__(FSDPActor)
    base._world_size = 4
    base._rank = 0
    with pytest.raises(AssertionError, match="DP load balance"):
        FSDPActor.__init__(
            base, _make_cfg(dp_balance=True, dynamic_bs=False), placement
        )

    base2 = FSDPActor.__new__(FSDPActor)
    base2._world_size = 4
    base2._rank = 0
    with pytest.raises(AssertionError, match="Dynamic batch size"):
        FSDPActor.__init__(
            base2, _make_cfg(dp_balance=False, dynamic_bs=True), placement
        )

    # MAFSDPActor is disaggregated without streaming pipeline: offload is disabled,
    # cfg.inference is not required, and both DP balance & dynamic batching are allowed.
    actor = MAFSDPActor.__new__(MAFSDPActor)
    actor._world_size = 4
    actor._rank = 0
    MAFSDPActor.__init__(actor, _make_cfg(dp_balance=True, dynamic_bs=True), placement)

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
    actor.worker_timer = lambda: nullcontext()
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


def test_chunked_actor_scores_ragged_rows_without_crossing_boundaries(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("megatron.training")
    from rlinf.hybrid_engines.megatron import utils
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    for name, value in (
        ("get_tensor_model_parallel_world_size", 2),
        ("get_context_parallel_world_size", 1),
        ("get_context_parallel_rank", 0),
    ):
        monkeypatch.setattr(utils.parallel_state, name, lambda value=value: value)

    def fake_custom_forward(
        model,
        input_ids,
        attention_mask,
        position_ids,
        *,
        sequence_parallel,
        logits_processor,
        logits_processor_args,
        mtp_labels=None,
        mtp_loss_mask=None,
        temperature=1.0,
        packed_seq_params=None,
        lm_head_chunk_size=0,
        calculate_entropy=False,
    ):
        assert attention_mask is None
        assert mtp_labels is None and mtp_loss_mask is None
        assert lm_head_chunk_size == 0 and not calculate_entropy
        assert packed_seq_params.cu_seqlens_q.tolist() == [0, 4, 6, 8]
        label = logits_processor_args["label"]
        label_mask = logits_processor_args["label_mask"]
        assert label.tolist() == [[2, 3, 0, 0, 0, 0, 6, 0]]
        assert label_mask.nonzero(as_tuple=True)[1].tolist() == [0, 1, 6]
        return {"log_probs": label.float().masked_fill(~label_mask, 0)}

    actor = MAMegatronActor.__new__(MAMegatronActor)
    actor.torch_platform = SimpleNamespace(current_device=lambda: "cpu")
    actor.transformer_config = SimpleNamespace(sequence_parallel=False)
    actor.cfg = SimpleNamespace(
        algorithm=SimpleNamespace(sampling_params=SimpleNamespace(temperature=1.0))
    )
    actor.lm_head_chunk_size = 0
    actor.custom_forward = fake_custom_forward
    actor.return_loss = False
    model = torch.nn.Module()
    model.post_process = True
    batch = {
        "input_ids": [torch.tensor(ids) for ids in ([1, 2, 3], [4], [5, 6])],
    }
    packed, collect = MAMegatronActor.get_forward_step_func(actor)(iter([batch]), model)
    assert [row.tolist() for row in collect(packed)] == [[0, 2, 3], [0], [0, 6]]


@pytest.mark.parametrize(
    ("count", "micro_batch_size"),
    [(1, 4), (4, 2), (5, 2), (5, 1), (10, 4), (14, 4)],
)
def test_ragged_fixed_inference_microbatches(count, micro_batch_size):
    pytest.importorskip("megatron.core")
    from rlinf.utils.data_iter_utils import get_iterator_k_split
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    batch = {
        "input_ids": [torch.arange(101 + i * 100) for i in range(count)],
        "prompt_lengths": torch.arange(count),
    }
    actor = object.__new__(MAMegatronActor)
    actor.logprob_forward_micro_batch_size = micro_batch_size
    num_microbatches = actor._get_num_microbatches(batch, True)
    chunks = list(
        get_iterator_k_split(batch, num_microbatches, enforce_divisible_batch=False)
    )
    assert num_microbatches == (count + micro_batch_size - 1) // micro_batch_size
    assert all(0 < len(chunk["input_ids"]) <= micro_batch_size for chunk in chunks)
    torch.testing.assert_close(
        torch.cat([chunk["prompt_lengths"] for chunk in chunks]),
        batch["prompt_lengths"],
    )
    for actual, expected in zip(
        [row for chunk in chunks for row in chunk["input_ids"]],
        batch["input_ids"],
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)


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


def _pipeline_probabilities_process(rank, pp_size, dp_size, init_file):
    from megatron.core import parallel_state

    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=pp_size * dp_size,
        timeout=timedelta(seconds=90),
    )
    parallel_state.initialize_model_parallel(pipeline_model_parallel_size=pp_size)
    try:
        actor = object.__new__(MAMegatronActor)
        actor.dbs_indices = [[2, 0], [1]]
        dp_rank = parallel_state.get_data_parallel_rank()
        for dtype in (torch.float32, torch.float64):
            rows = [
                torch.linspace(-0.5, -0.1, n, dtype=dtype) - dp_rank
                for n in (101, 201, 301)
            ]
            for dynamic in (False, True):
                actor.enable_dynamic_batch_size = dynamic
                outputs = (
                    [[rows[2], rows[0]], [rows[1]]] if dynamic else [rows[:2], rows[2:]]
                )
                if not parallel_state.is_pipeline_last_stage():
                    outputs = []
                restored = actor._process_fwd_bwd_outputs(outputs, True)
                assert len(restored) == len(rows)
                for actual, expected in zip(restored, rows, strict=True):
                    assert actual.device.type == "cpu"
                    torch.testing.assert_close(actual, expected)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize(("pp_size", "dp_size"), [(1, 1), (2, 1), (2, 2)])
def test_ragged_probabilities_reach_all_pipeline_stages(tmp_path, pp_size, dp_size):
    pytest.importorskip("megatron.core")
    mp.spawn(
        _pipeline_probabilities_process,
        args=(pp_size, dp_size, str(tmp_path / "rendezvous")),
        nprocs=pp_size * dp_size,
        join=True,
    )


def _training_rows_process(rank, counts, micro_batch_size, target, init_file):
    from megatron.core import parallel_state

    from rlinf.utils.data_iter_utils import get_iterator_k_split
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    parallel_state.initialize_model_parallel()
    try:
        actor = object.__new__(MAMegatronActor)
        actor.torch_platform = torch.cpu
        actor.num_train_steps = 4
        actor.cfg = OmegaConf.create({"actor": {"micro_batch_size": micro_batch_size}})
        actor.role_cfg = actor.cfg.actor
        count = counts[rank]
        rows = [torch.arange(i + 1) + rank * 1000 for i in range(count)]
        batch = {
            "input_ids": rows,
            "attention_mask": [torch.ones_like(row, dtype=torch.bool) for row in rows],
            "response_mask": [torch.ones_like(row, dtype=torch.bool) for row in rows],
            "recomputed_logprobs": [row.float() for row in rows],
            "advantages": [torch.ones_like(row, dtype=torch.float32) for row in rows],
            "rewards": torch.arange(count).float(),
            "idx_to_traj": list(range(count)),
        }
        original = copy.deepcopy(batch)
        padded = actor._pad_ragged_rows(batch)
        assert all(len(column) == count for column in batch.values())
        assert all(len(column) == target for column in padded.values())
        for key, value in original.items():
            if isinstance(value, list):
                for actual, expected in zip(padded[key][:count], value, strict=True):
                    torch.testing.assert_close(actual, expected)
            else:
                torch.testing.assert_close(padded[key][:count], value)
        for row in padded["attention_mask"][count:]:
            assert row.tolist() == [True]
        for key in ("response_mask", "advantages", "recomputed_logprobs"):
            assert all(not row.any() for row in padded[key][count:])
        chunks = list(get_iterator_k_split(padded, actor.num_train_steps))
        assert len(chunks) == actor.num_train_steps
        for chunk in chunks:
            assert all(len(column) == target // 4 for column in chunk.values())
            assert len(chunk["input_ids"]) % micro_batch_size == 0
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("counts", "micro_batch_size", "target"),
    [((5, 10), 1, 12), ((10, 14), 1, 16), ((10, 12), 2, 16)],
)
def test_ragged_training_rows_match_schedule(
    tmp_path, counts, micro_batch_size, target
):
    pytest.importorskip("megatron.core")
    mp.spawn(
        _training_rows_process,
        args=(counts, micro_batch_size, target, str(tmp_path / "rendezvous")),
        nprocs=2,
        join=True,
    )


class _DecoderStage(torch.nn.Module):
    pre_process = post_process = True

    def __init__(self, chunked=False):
        super().__init__()
        from megatron.core import ModelParallelConfig
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear

        self.output_layer = ColumnParallelLinear(
            3,
            3,
            config=ModelParallelConfig(use_cpu_initialization=True),
            init_method=torch.nn.init.zeros_,
            bias=False,
        )
        with torch.no_grad():
            self.output_layer.weight.copy_(torch.diag(torch.tensor([1.0, 2.0, 3.0])))
        if chunked:
            from rlinf.hybrid_engines.megatron.output_projection import (
                install_chunked_projection,
            )

            install_chunked_projection(self)

    def forward(self, input_ids, attention_mask, position_ids, packed_seq_params):
        hidden = torch.nn.functional.one_hot(input_ids.T, 3).to(
            self.output_layer.weight
        )
        output, _ = self.output_layer(hidden)
        return output.transpose(0, 1).contiguous()


@pytest.fixture
def scoring_actor(tmp_path, monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("megatron.training")
    import torch.distributed as dist
    from megatron.core import parallel_state
    from omegaconf import OmegaConf

    from rlinf.utils.utils import masked_mean
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    actor = MAMegatronActor.__new__(MAMegatronActor)
    actor.cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning"},
            "actor": {"model": {"encoder_seq_length": 4}},
            "algorithm": {
                "sampling_params": {"temperature": 0.5},
                "loss_type": "actor",
                "use_valid_token_scale": False,
                "early_stop_imp_ratio": None,
            },
        }
    )
    actor.transformer_config = SimpleNamespace(sequence_parallel=False)
    actor.trains_mtp = False
    actor.tokenizer = SimpleNamespace(eos_token_id=0)
    actor.clip_ratio_c, actor.clip_ratio_low, actor.clip_ratio_high = 3.0, 0.2, 0.2
    actor.lm_head_chunk_size = 0
    actor.kl_beta = 0.0
    actor.loss_agg_func = masked_mean
    actor.torch_platform = SimpleNamespace(current_device=lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    ids = torch.tensor([[0, 1, 2, 1]])
    batch = {
        "input_ids": ids,
        "response_mask": torch.tensor([[False, True, False, True]]),
        "advantages": torch.ones_like(ids, dtype=torch.float),
        "loss_scales": torch.ones_like(ids, dtype=torch.float),
        "rollout_logprobs": torch.zeros_like(ids, dtype=torch.float),
    }
    batch = {key: list(value.unbind()) for key, value in batch.items()}
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "pg").as_uri(), rank=0, world_size=1
    )
    try:
        for name in (
            "_TENSOR_MODEL_PARALLEL_GROUP",
            "_DATA_PARALLEL_GROUP",
            "_CONTEXT_PARALLEL_GROUP",
        ):
            monkeypatch.setattr(parallel_state, name, dist.group.WORLD)
        yield actor, batch
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("chunk_size", "entropy_bonus"), [(0, 0.0), (0, 0.1), (1, 0.0)]
)
def test_actor_entropy_uses_response_predictors(
    scoring_actor, chunk_size, entropy_bonus
):
    actor, batch = scoring_actor
    actor.lm_head_chunk_size = chunk_size
    actor.cfg.algorithm.entropy_bonus = entropy_bonus
    actor.calculate_entropy = actor.return_loss = True
    actor.calculate_entropy_loss = entropy_bonus > 0
    model = _DecoderStage(chunked=chunk_size > 0)
    # Responses at 1 and 3 are predicted from tokens 0 and 2.
    logits = (
        model.output_layer.weight.T[[0, 2]]
        / actor.cfg.algorithm.sampling_params.temperature
    )
    logp = logits.log_softmax(-1)
    selected = logp[:, 1]
    old = selected.detach()
    batch["rollout_logprobs"][0][[1, 3]] = old
    scores, loss_fn = actor.get_forward_step_func()(iter([batch]), model)
    loss, metrics = loss_fn(scores)
    expected_entropy = -(logp.exp() * logp).sum(-1).mean()
    expected_loss = (
        -(selected - old).exp().mean()
        - actor.cfg.algorithm.entropy_bonus * expected_entropy
    )
    torch.testing.assert_close(
        metrics["actor/entropy_loss"].squeeze(), expected_entropy
    )
    torch.testing.assert_close(loss, expected_loss)
    weight = model.output_layer.weight
    torch.testing.assert_close(
        torch.autograd.grad(loss, weight)[0],
        torch.autograd.grad(expected_loss, weight)[0],
    )


def test_run_inference_uses_packed_scoring_for_ref_logprobs(scoring_actor, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.scheduler import Worker

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(
        Worker, "torch_platform", SimpleNamespace(synchronize=lambda: None)
    )

    actor, _ = scoring_actor
    actor.lm_head_chunk_size = 1
    actor.calculate_entropy = False
    actor.cfg.actor.model.encoder_seq_length = 6

    model = _DecoderStage(chunked=True)
    actor_weight = model.output_layer.weight.detach().clone()
    ref_weight = torch.diag(torch.tensor([3.0, 1.0, 2.0]))
    actor.model = [model]
    actor.ref_policy_state_dict = {"output_layer.weight": ref_weight.clone()}

    result = DynamicRolloutResult(
        num_sequence=2,
        group_size=1,
        idx_to_traj=[0, 0],
        input_ids=[[0, 1, 2, 1], [0, 1, 2, 1, 0, 2]],
        prompt_lengths=[2, 4],
        response_lengths=[2, 2],
        is_end=[False, True],
        rewards=[1.0, 1.0],
    )
    step_batch = result.to_actor_batch()
    emitted = []

    def run_single_inference(batch):
        actor.return_loss = False
        packed, collect = actor.get_forward_step_func()(iter([batch]), actor.model[0])
        return collect(packed)

    def forbid_dense(*args, **kwargs):
        raise AssertionError("Dense ColumnParallelLinear.forward should not be called")

    monkeypatch.setattr(ColumnParallelLinear, "forward", forbid_dense)
    actor.get_step_batch = lambda _channel: (step_batch, [result])
    actor._load_weight_and_optimizer = lambda: None
    actor.worker_timer = nullcontext
    actor.inference_step = run_single_inference
    actor.put_result = lambda item, out: out.append(item)
    actor.scheduler_offload_sync = lambda: None

    actor.run_inference(None, emitted, compute_ref_logprobs=True)

    assert len(emitted) == 1
    torch.testing.assert_close(model.output_layer.weight, actor_weight)

    temperature = actor.cfg.algorithm.sampling_params.temperature

    def expected_row(weight, token_ids):
        ids = torch.tensor(token_ids)
        logits = weight.T[ids[:-1]] / temperature
        logp = logits.log_softmax(-1).gather(-1, ids[1:, None]).squeeze(-1)
        return torch.cat((logp.new_zeros(1), logp))

    for idx, ids in enumerate(result.input_ids):
        torch.testing.assert_close(
            emitted[0].recomputed_logprobs[idx], expected_row(actor_weight, ids)
        )
        torch.testing.assert_close(
            emitted[0].ref_logprobs[idx], expected_row(ref_weight, ids)
        )

    packed_batch = DynamicRolloutResult.pack_traj_batch({}, emitted[0].to_actor_batch())
    combined_mask = torch.tensor([False, False, True, True, True, True])
    torch.testing.assert_close(packed_batch["response_mask"][0], combined_mask)
    torch.testing.assert_close(
        packed_batch["recomputed_logprobs"][0],
        expected_row(actor_weight, result.input_ids[1]).masked_fill(
            ~combined_mask, 0.0
        ),
    )
    torch.testing.assert_close(
        packed_batch["ref_logprobs"][0],
        expected_row(ref_weight, result.input_ids[1]).masked_fill(~combined_mask, 0.0),
    )


def test_pipeline_output_projection(tmp_path):
    pytest.importorskip("megatron.core")
    torch.multiprocessing.spawn(
        _pipeline_output_projection, args=((tmp_path / "pg").as_uri(),), nprocs=2
    )


def _pipeline_output_projection(rank, rendezvous):
    import torch.distributed as dist
    from megatron.core import ModelParallelConfig, parallel_state
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    from rlinf.hybrid_engines.megatron.output_projection import (
        chunked_scoring,
        install_chunked_projection,
    )
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        groups = [dist.new_group([i], backend="gloo") for i in range(2)]
        with pytest.MonkeyPatch.context() as mp:
            for name in ("_TENSOR_MODEL_PARALLEL_GROUP", "_DATA_PARALLEL_GROUP"):
                mp.setattr(parallel_state, name, groups[rank])
            model = torch.nn.Module()
            model.post_process = rank == 1
            if rank == 0:
                install_chunked_projection(model)
                hidden = torch.randn(5, 1, 4)
                dist.send(hidden, 1)
                grad = torch.empty_like(hidden)
                dist.recv(grad, 1)
                assert torch.isfinite(grad).all() and grad.abs().sum() > 0
                return
            model.output_layer = ColumnParallelLinear(
                4,
                8,
                config=ModelParallelConfig(use_cpu_initialization=True),
                init_method=torch.nn.init.xavier_uniform_,
                bias=True,
                skip_bias_add=True,
            )
            with pytest.raises(ValueError, match="separate bias"):
                install_chunked_projection(model)
            model.output_layer.skip_bias_add = False
            model.output_layer.gather_output = True
            with pytest.raises(ValueError, match="parallel_output"):
                install_chunked_projection(model)
            model.output_layer.gather_output = False
            model.output_layer.config.logit_softcapping = 30.0
            with pytest.raises(ValueError, match="logit_softcapping"):
                install_chunked_projection(model)
            model.output_layer.config.logit_softcapping = None
            with torch.no_grad():
                model.output_layer.bias.copy_(torch.arange(8))
            hidden = torch.empty(5, 1, 4)
            dist.recv(hidden, 0)
            hidden.requires_grad_()
            labels = torch.arange(5).unsqueeze(0)
            dense, _ = model.output_layer(hidden)
            keys = list(model.state_dict())
            params = {k: id(v) for k, v in model.named_parameters()}
            layer = model.output_layer
            hooks = (dict(layer._forward_pre_hooks), dict(layer._forward_hooks))
            import rlinf.hybrid_engines.megatron.megatron_model_manager as mm_mod

            actor = MAMegatronActor.__new__(MAMegatronActor)
            actor.mcore_gpt = True
            actor.is_dedicated_critic_model = False
            actor.transformer_config = None
            actor.spec_name = None
            actor._cfg = OmegaConf.create(
                {
                    "model": {
                        "padded_vocab_size": 8,
                        "max_position_embeddings": 16,
                        "share_embeddings_and_output_weights": False,
                        "position_embedding_type": "rope",
                        "rotary_percentage": 1.0,
                        "seq_len_interpolation_factor": None,
                        "rotary_base": 10000,
                    }
                }
            )
            mp.setattr(mm_mod, "get_specs", lambda *args, **kwargs: None)
            mp.setattr(mm_mod, "MCoreGPTModel", lambda *args, **kwargs: model)
            for size in (0, 2):
                actor.lm_head_chunk_size = size
                assert actor.model_provider_func(False, True) is model
                assert (type(layer) is ColumnParallelLinear) == (size == 0)
                assert hooks == (layer._forward_pre_hooks, layer._forward_hooks)
                assert list(model.state_dict()) == keys
                assert {k: id(v) for k, v in model.named_parameters()} == params

            all_reduce_calls = 0
            orig_all_reduce = dist.all_reduce

            def _count_all_reduce(*args, **kwargs):
                nonlocal all_reduce_calls
                all_reduce_calls += 1
                return orig_all_reduce(*args, **kwargs)

            with (
                pytest.MonkeyPatch.context() as count_mp,
                chunked_scoring(
                    model,
                    labels=labels,
                    label_mask=torch.ones_like(labels, dtype=torch.bool),
                    chunk_size=2,
                    calculate_entropy=True,
                ) as captured,
            ):
                count_mp.setattr(dist, "all_reduce", _count_all_reduce)
                with pytest.raises(ValueError, match="runtime_gather_output"):
                    model.output_layer(hidden, runtime_gather_output=True)
                scores, _ = model.output_layer(hidden)
            assert all_reduce_calls == 0
            assert scores.shape == (5, 1, 1)
            dense_lp = dense.transpose(0, 1).log_softmax(-1)
            expected = dense_lp.gather(-1, labels[..., None])
            expected_entropy = -(dense_lp.exp() * dense_lp).sum(-1)
            torch.testing.assert_close(scores.transpose(0, 1), expected)
            torch.testing.assert_close(captured["entropy"], expected_entropy)
            assert not captured["entropy"].requires_grad
            grads = torch.autograd.grad(
                scores.sum(), (hidden, model.output_layer.weight)
            )
            reference = torch.autograd.grad(
                expected.sum(), (hidden, model.output_layer.weight)
            )
            torch.testing.assert_close(grads, reference)
            dist.send(grads[0].contiguous(), 0)
            assert torch.equal(model.output_layer(hidden)[0], dense)
    finally:
        dist.destroy_process_group()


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


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("padding", [None, 16, 32])
@pytest.mark.parametrize("pre_process", [False, True])
def test_custom_forward_preserves_tokens_labels_and_gradients(
    monkeypatch, internal, padding, pre_process
):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
        preprocess_packed_seqs as bridge_pack,
    )

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )

    groups = _parallel_groups(monkeypatch, 2, 1, 0)
    ids, mask = _batch()
    # A CPU backend implements the vendor input/output contract; RLinf's
    # preparation, label packing and output restoration all run unchanged.

    class Backend(Qwen3VLModel if internal else torch.nn.Module):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.pre_process = pre_process if internal else True
            self.post_process = True
            self.weight = torch.nn.Parameter(torch.tensor(2.0))

        def forward(
            self, input_ids, attention_mask, position_ids, packed_seq_params, **kwargs
        ):
            if internal:
                for i, length in enumerate(mask.sum(-1)):
                    assert torch.equal(input_ids[i, :length], ids[i, mask[i]])
                assert kwargs["image_grid_thw"] is grid
                input_ids, _ = bridge_pack(
                    input_ids, attention_mask, pg_collection=groups
                )
            else:
                assert attention_mask is None
            return input_ids.float().unsqueeze(-1) * self.weight

    grid = torch.tensor([[1, 2, 2]])
    model = Backend()
    manager = MegatronModelManager.__new__(MegatronModelManager)

    def process(logits, labels):
        assert torch.equal(logits[..., 0].detach(), labels.float() * 2)
        return {"scores": logits[..., 0]}

    result = manager.custom_forward(
        model,
        ids,
        mask,
        torch.zeros_like(ids),
        sequence_parallel=False,
        logits_processor=process,
        logits_processor_args={"labels": ids},
        padding_seqlen=padding,
        image_grid_thw=grid,
    )["scores"]
    assert torch.equal(result[mask], ids[mask].float() * 2)
    assert torch.equal(result[~mask], torch.zeros_like(result[~mask]))
    result.sum().backward()
    assert model.weight.grad.item() == ids[mask].sum().item()


@pytest.mark.parametrize("cp", [1, 2, 4])
@pytest.mark.parametrize("padding", [None, 16, 32])
@pytest.mark.parametrize("prepacked", [False, True])
def test_bridge_multimodal_forward_splits_once_on_cpu(
    monkeypatch, cp, padding, prepacked
):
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
        model = Qwen3VLModel.__new__(Qwen3VLModel)
        torch.nn.Module.__init__(model)
        model.pg_collection = groups
        model.config = SimpleNamespace(sequence_parallel=False, spatial_merge_size=2)
        model.pre_process = True
        model.use_dist_train = False
        model.image_token_id = 1000
        model.video_token_id = 1001
        model.vision_start_token_id = 1002
        model.square_merge_size = 4
        model.language_model = LanguageBackend()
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


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_model_input_ownership_follows_unwrapped_class(internal, wrapped):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.core.transformer.module import Float16Module

    from rlinf.hybrid_engines.megatron.utils import model_packs_inputs

    if internal:
        model = Qwen3VLModel.__new__(Qwen3VLModel)
        torch.nn.Module.__init__(model)
    else:
        model = torch.nn.Linear(2, 2)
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

    model = Qwen3VLModel.__new__(Qwen3VLModel)
    torch.nn.Module.__init__(model)
    model.language_model = LanguageBackend()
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
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from omegaconf import OmegaConf

    from rlinf.hybrid_engines.megatron.utils import preprocess_packed_seqs
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    _parallel_groups(monkeypatch, 1, cp, cp - 1)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor)
    ids, mask = _batch()
    response = torch.zeros_like(mask)
    response[0, 10:16] = True
    response[1, 10:12] = True
    actor = (MAMegatronActor if multi_turn else MegatronActor).__new__(
        MAMegatronActor if multi_turn else MegatronActor
    )
    actor.torch_platform = SimpleNamespace(current_device=lambda: torch.device("cpu"))
    actor.return_loss = training
    actor.mbridge = True
    actor.provider = SimpleNamespace(mtp_num_layers=mtp_layers)
    actor.trains_mtp = bool(mtp_layers)
    actor.lm_head_chunk_size = 0
    actor.variable_seq_lengths = True
    actor.response_len = 6
    actor.transformer_config = SimpleNamespace(sequence_parallel=False)
    actor.cfg = OmegaConf.create(
        {"algorithm": {"sampling_params": {"temperature": 1.0}}}
    )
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


@pytest.mark.parametrize("encoder_only", [False, True])
def test_mtp_processor_preserves_chunks_without_mtp(encoder_only):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.core.models.gpt.gpt_model import GPTModel

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        _install_mtp_logits_processor,
    )

    model = Qwen3VLModel.__new__(Qwen3VLModel)
    torch.nn.Module.__init__(model)
    if encoder_only:
        model.language_model = None
    else:
        model.language_model = GPTModel.__new__(GPTModel)
        torch.nn.Module.__init__(model.language_model)
        model.language_model.mtp_process = False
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
    from omegaconf import OmegaConf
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
    actor = MegatronActor.__new__(MegatronActor)
    actor._cfg = OmegaConf.create(
        {
            "megatron": {"load": str(tmp_path)},
            "model": {
                "model_type": model_type,
                "load_mtp": load_mtp,
                "mtp_loss_scaling_factor": loss_scale,
            },
            "optim": {"use_distributed_optimizer": False},
        }
    )
    actor.transformer_config = SimpleNamespace(
        sequence_parallel=False,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
    )
    actor._rank = 1
    actor.mbridge = True
    actor.is_dedicated_critic_model = False
    actor.lm_head_chunk_size = 0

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
    from omegaconf import OmegaConf

    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    actor = mtp_configured_actor
    _parallel_groups(monkeypatch, 1, 1, 0)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor)
    actor.torch_platform = SimpleNamespace(current_device=lambda: torch.device("cpu"))
    actor.return_loss = True
    actor.variable_seq_lengths = True
    actor.response_len = 6
    actor.cfg = OmegaConf.create(
        {"algorithm": {"sampling_params": {"temperature": 1.0}}}
    )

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
    actor_cls = MAMegatronActor if multi_turn else MegatronActor
    with pytest.raises(Checked):
        actor_cls.get_forward_step_func(actor)(iter([batch]), Backend())


def test_training_step_mtp_metric_requires_opt_in(
    mtp_configured_actor, monkeypatch, tmp_path
):
    from megatron.core import parallel_state
    from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
    from omegaconf import OmegaConf

    import rlinf.workers.megatron_worker as worker_module
    from rlinf.scheduler import Worker
    from rlinf.utils.logging import get_logger
    from rlinf.utils.utils import masked_mean

    actor = mtp_configured_actor
    actor.role = "actor"
    actor.cfg = OmegaConf.create({"algorithm": {"n_minibatches": 1}})
    actor.enable_dynamic_batch_size = False
    actor.loss_agg_func = masked_mean
    actor.use_profiler = False
    actor.total_batch_size_per_dp = 1
    actor._logger = get_logger()
    actor._stacklevel = 1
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
    # Replace the vendor GPU schedule, retaining RLinf's training-step and metric paths.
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


def test_mtp_postprocess_installation_requires_training(
    mtp_configured_actor, monkeypatch
):
    from functools import partial

    import megatron.training.global_vars as global_vars
    import megatron.training.training as training
    from megatron.bridge.models.model_provider import ModelProviderMixin
    from megatron.core.models.gpt.gpt_model import GPTModel

    actor = mtp_configured_actor
    model = GPTModel.__new__(GPTModel)
    torch.nn.Module.__init__(model)
    model.mtp_process = bool(actor.provider.mtp_num_layers)
    original = model._postprocess
    monkeypatch.setattr(
        ModelProviderMixin, "provide_distributed_model", lambda *a, **kw: [model]
    )
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", SimpleNamespace())

    class ModelReady(Exception):
        pass

    def stop_before_optimizer(args):
        raise ModelReady

    monkeypatch.setattr(
        training, "get_megatron_optimizer_config", stop_before_optimizer
    )
    with pytest.raises(ModelReady):
        actor.setup_mbridge_model_and_optimizer()
    if actor.expected_mtp_training:
        assert isinstance(model._postprocess, partial)
        assert model._postprocess.func == original
    else:
        assert model._postprocess == original


@pytest.mark.parametrize("role", ["actor", "critic"])
@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("tp,cp", [(1, 1), (2, 1), (1, 2), (2, 4)])
def test_ragged_actor_and_critic_model_input_contract(
    monkeypatch, role, internal, tp, cp
):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
        preprocess_packed_seqs as bridge_pack,
    )

    from rlinf.data.schema.actor_batch import DynamicActorBatch
    from rlinf.hybrid_engines.megatron.utils import preprocess_ragged_seqs
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
    from rlinf.workers.critic.ma_megatron_critic_worker import MAMegatronCritic

    groups = _parallel_groups(monkeypatch, tp, cp, cp - 1)
    rows = [torch.tensor([11]), torch.arange(21, 28), torch.arange(31, 44)]
    expected, expected_params = preprocess_ragged_seqs(rows)
    cls = MAMegatronActor if role == "actor" else MAMegatronCritic
    worker = cls.__new__(cls)
    worker.torch_platform = SimpleNamespace(current_device=lambda: torch.device("cpu"))
    worker.torch_device_type = "cpu"
    worker.return_loss = False
    worker.trains_mtp = False
    worker.lm_head_chunk_size = 0
    worker.transformer_config = SimpleNamespace(sequence_parallel=False)
    worker.cfg = OmegaConf.create(
        {"algorithm": {"sampling_params": {"temperature": 1.0}}}
    )

    class Backend(Qwen3VLModel if internal else torch.nn.Module):
        pre_process = True
        post_process = False

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(torch.tensor(2.0))

        def forward(
            self, input_ids, attention_mask, position_ids, packed_seq_params, **kwargs
        ):
            if internal:
                assert attention_mask.shape == input_ids.shape
                assert position_ids is None
                for i, row in enumerate(rows):
                    assert torch.equal(input_ids[i, : len(row)], row)
                tokens, internal_params = bridge_pack(
                    input_ids, attention_mask, pg_collection=groups
                )
                assert torch.equal(
                    internal_params.cu_seqlens_q_padded,
                    packed_seq_params.cu_seqlens_q_padded,
                )
            else:
                assert attention_mask is None
                assert position_ids.shape == input_ids.shape
                tokens = input_ids
            assert torch.equal(tokens, expected)
            assert torch.equal(
                packed_seq_params.cu_seqlens_q_padded,
                expected_params.cu_seqlens_q_padded,
            )
            return tokens.float().unsqueeze(-1) * self.weight

    model = Backend()
    batch = DynamicActorBatch(
        input_ids=rows,
        response_mask=[torch.ones_like(row, dtype=torch.bool) for row in rows],
    )
    output, collect = worker.get_forward_step_func()(iter([batch]), model)
    assert torch.equal(collect(output)[..., 0], expected.float() * 2)
    output.sum().backward()
    assert model.weight.grad.item() == expected.sum().item()


def _check_tp_cp_chunked_actor(rank, init_file):
    from types import SimpleNamespace

    from megatron.core import ModelParallelConfig, parallel_state
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    from rlinf.hybrid_engines.megatron.output_projection import (
        install_chunked_projection,
    )
    from rlinf.utils.utils import masked_mean
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=2, context_parallel_size=2
        )
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        torch.manual_seed(31)
        full_embed = torch.randn(12, 6)
        full_head = torch.randn(12, 6)
        full_bias = torch.randn(12)
        rows = [
            torch.tensor([1, 4, 7, 2, 9, 0, 5, 11, 3, 8, 6]),
            torch.tensor([2, 10, 5, 1, 8, 3, 9, 4, 11, 0, 7, 6, 2, 5, 1, 9, 4, 3, 8]),
        ]
        masks = [
            torch.tensor([0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1], dtype=torch.bool),
            torch.tensor(
                [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
                dtype=torch.bool,
            ),
        ]

        class _TPCPStage(torch.nn.Module):
            pre_process = post_process = True

            def __init__(self, chunked: bool, sequence_parallel: bool):
                super().__init__()
                self.embed = torch.nn.Parameter(full_embed.clone())
                self.sequence_parallel = sequence_parallel
                cfg = ModelParallelConfig(
                    use_cpu_initialization=True,
                    tensor_model_parallel_size=2,
                    context_parallel_size=2,
                    sequence_parallel=sequence_parallel,
                )
                self.output_layer = ColumnParallelLinear(
                    6,
                    12,
                    config=cfg,
                    init_method=torch.nn.init.zeros_,
                    bias=True,
                    gather_output=False,
                )
                with torch.no_grad():
                    self.output_layer.weight.copy_(full_head.chunk(2, dim=0)[tp_rank])
                    self.output_layer.bias.copy_(full_bias.chunk(2, dim=0)[tp_rank])
                if chunked:
                    install_chunked_projection(self)

            def forward(
                self, input_ids, attention_mask, position_ids, packed_seq_params
            ):
                hidden = self.embed[input_ids.T]
                if self.sequence_parallel:
                    hidden = hidden.chunk(2, dim=0)[tp_rank].contiguous()
                out, _ = self.output_layer(hidden)
                return out.transpose(0, 1).contiguous()

        def run_actor_pass(chunk_size: int, sequence_parallel: bool):
            actor = MAMegatronActor.__new__(MAMegatronActor)
            actor.cfg = OmegaConf.create(
                {
                    "runner": {"task_type": "reasoning"},
                    "actor": {"model": {"encoder_seq_length": 24}},
                    "algorithm": {
                        "sampling_params": {"temperature": 0.8},
                        "loss_type": "actor",
                        "entropy_bonus": 0.0,
                        "use_valid_token_scale": False,
                        "early_stop_imp_ratio": None,
                    },
                }
            )
            actor.transformer_config = SimpleNamespace(
                sequence_parallel=sequence_parallel
            )
            actor.trains_mtp = False
            actor.tokenizer = SimpleNamespace(eos_token_id=0)
            actor.clip_ratio_c, actor.clip_ratio_low, actor.clip_ratio_high = (
                None,
                0.2,
                0.2,
            )
            actor.lm_head_chunk_size = chunk_size
            actor.calculate_entropy = True
            actor.calculate_entropy_loss = False
            actor.kl_beta = 0.05
            actor.kl_penalty_type = "low_var_kl"
            actor.loss_agg_func = masked_mean
            actor.torch_platform = SimpleNamespace(current_device=lambda: "cpu")

            model = _TPCPStage(
                chunked=chunk_size > 0, sequence_parallel=sequence_parallel
            )
            actor.return_loss = False
            infer_batch = {"input_ids": [r.clone() for r in rows]}
            with torch.no_grad():
                packed_lp, collect = actor.get_forward_step_func()(
                    iter([infer_batch]), model
                )
                recomputed = collect(packed_lp)

            actor.return_loss = True
            train_batch = {
                "input_ids": [r.clone() for r in rows],
                "response_mask": [m.clone() for m in masks],
                "advantages": [m.float() * 0.7 for m in masks],
                "loss_scales": [m.float() for m in masks],
                "recomputed_logprobs": [lp - 0.03 for lp in recomputed],
                "ref_logprobs": [lp + 0.02 for lp in recomputed],
            }
            scores, loss_fn = actor.get_forward_step_func()(iter([train_batch]), model)
            loss, metrics = loss_fn(scores)
            loss.backward()
            assert model.embed.grad is not None and model.embed.grad.abs().sum() > 0
            return (
                recomputed,
                loss.detach(),
                metrics["actor/entropy_loss"].detach(),
                metrics["actor/kl_loss"].detach(),
                model.embed.grad.detach().clone(),
                model.output_layer.weight.grad.detach().clone(),
                model.output_layer.bias.grad.detach().clone(),
            )

        with pytest.MonkeyPatch.context() as mpatch:
            mpatch.setattr(torch.cuda, "current_device", lambda: "cpu")
            for sequence_parallel in (True, False):
                dense_res = run_actor_pass(0, sequence_parallel)
                chunk_res = run_actor_pass(3, sequence_parallel)
                for got_lp, want_lp in zip(chunk_res[0], dense_res[0], strict=True):
                    torch.testing.assert_close(got_lp, want_lp, atol=2e-6, rtol=2e-6)
                for got, want in zip(chunk_res[1:], dense_res[1:], strict=True):
                    torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-6)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def test_chunked_actor_scores_and_backpropagates_under_tp_and_cp(tmp_path):
    pytest.importorskip("megatron.training")
    mp.spawn(_check_tp_cp_chunked_actor, args=(str(tmp_path / "tpcp"),), nprocs=4)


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


def test_single_turn_megatron_actor_chunked_matches_dense(scoring_actor, monkeypatch):
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    actor_fixture, _ = scoring_actor
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor)

    ids = torch.tensor([[0, 1, 2, 1, 0, 2], [2, 0, 1, 2, 1, 0]])
    attention_mask = torch.tensor(
        [
            [True, True, True, True, True, True],
            [True, True, True, True, False, False],
        ]
    )
    response_mask = torch.tensor(
        [
            [False, False, True, True, True, True],
            [False, False, True, True, False, False],
        ]
    )
    position_ids = torch.arange(6).unsqueeze(0).expand_as(ids).clone()

    def run_single_turn(chunk_size: int):
        actor = MegatronActor.__new__(MegatronActor)
        actor.cfg = OmegaConf.create(
            {
                "runner": {"task_type": "reasoning"},
                "algorithm": {
                    "sampling_params": {"temperature": 0.7},
                    "loss_type": "actor",
                    "entropy_bonus": 0.0,
                    "use_valid_token_scale": False,
                    "early_stop_imp_ratio": None,
                },
            }
        )
        actor.transformer_config = SimpleNamespace(sequence_parallel=False)
        actor.trains_mtp = False
        actor.variable_seq_lengths = True
        actor.response_len = 4
        actor.clip_ratio_c, actor.clip_ratio_low, actor.clip_ratio_high = (
            None,
            0.2,
            0.2,
        )
        actor.lm_head_chunk_size = chunk_size
        actor.calculate_entropy = True
        actor.calculate_entropy_loss = False
        actor.kl_beta = 0.05
        actor.kl_penalty_type = "low_var_kl"
        actor.loss_agg_func = actor_fixture.loss_agg_func

        model = _DecoderStage(chunked=chunk_size > 0)
        base_batch = {
            "input_ids": ids.clone(),
            "attention_mask": attention_mask.clone(),
            "position_ids": position_ids.clone(),
            "response_mask": response_mask.clone(),
        }
        actor.return_loss = False
        with torch.no_grad():
            infer_out, _ = actor.get_forward_step_func()(iter([base_batch]), model)

        actor.return_loss = True
        train_batch = {
            **base_batch,
            "advantages": response_mask[:, -4:].float() * 0.6,
            "recomputed_logprobs": infer_out - 0.02,
            "ref_logprobs": infer_out + 0.03,
        }
        scores, loss_fn = actor.get_forward_step_func()(iter([train_batch]), model)
        loss, metrics = loss_fn(scores)
        loss.backward()
        return (
            infer_out,
            loss.detach(),
            metrics["actor/entropy_loss"].detach(),
            metrics["actor/kl_loss"].detach(),
            model.output_layer.weight.grad.detach().clone(),
        )

    dense = run_single_turn(0)
    chunked = run_single_turn(2)
    for got, want in zip(chunked, dense, strict=True):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-6)

    with pytest.raises(ValueError, match="pack_seqs=True"):
        MegatronModelManager.custom_forward(
            _DecoderStage(chunked=True),
            ids,
            attention_mask,
            position_ids,
            sequence_parallel=False,
            pack_seqs=False,
            lm_head_chunk_size=2,
        )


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


def _fake_fwd_bwd(
    forward_step_func,
    data_iterator,
    model,
    num_microbatches,
    forward_only,
    seq_length,
    micro_batch_size,
    collect_non_loss_data,
):
    outputs = []
    for _ in range(num_microbatches):
        out, loss_fn = forward_step_func(data_iterator, model[0])
        loss, metrics = loss_fn(out)
        (loss / num_microbatches).backward()
        outputs.append(metrics)
    return outputs


class _ValueStage(torch.nn.Module):
    pre_process = post_process = True

    def __init__(self, init_w: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(init_w.clone())

    def forward(self, input_ids, attention_mask, position_ids, packed_seq_params):
        hidden = torch.nn.functional.one_hot(input_ids, 3).float()
        return hidden @ self.weight


def _build_single_turn_megatron_tokens(
    attn_lens: list[int],
    resp_lens: list[int],
):
    n = len(attn_lens)
    input_ids = torch.zeros((n, 10), dtype=torch.long)
    attention_mask = torch.zeros((n, 10), dtype=torch.bool)
    response_mask = torch.zeros((n, 10), dtype=torch.bool)
    for i, (alen, rlen) in enumerate(zip(attn_lens, resp_lens)):
        start = 5 - (alen - rlen)
        input_ids[i, start : 5 + rlen] = (torch.arange(alen) + i) % 3
        attention_mask[i, start : 5 + rlen] = True
        response_mask[i, 5 : 5 + rlen] = True
    position_ids = torch.cumsum(attention_mask.long(), dim=-1) - 1
    position_ids.masked_fill_(~attention_mask, 0)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "response_mask": response_mask,
    }


def _build_single_turn_megatron_batch(
    base_weight: torch.Tensor,
    attn_lens: list[int],
    resp_lens: list[int],
    adv_vals: list[float],
    row_shifts: list[float],
    ref_shifts: list[float] | None = None,
):
    batch = _build_single_turn_megatron_tokens(attn_lens, resp_lens)
    input_ids = batch["input_ids"]
    response_mask = batch["response_mask"]
    advantages = response_mask[:, -5:].float() * torch.tensor(adv_vals)[:, None]
    with torch.no_grad():
        logits = base_weight.T[input_ids[:, -6:-1]] / 0.8
        base_lp = (
            logits.log_softmax(-1)
            .gather(-1, input_ids[:, -5:].unsqueeze(-1))
            .squeeze(-1)
        )
        old_lp = torch.where(
            response_mask[:, -5:],
            base_lp + torch.tensor(row_shifts)[:, None],
            0.0,
        )
    batch.update(
        {
            "advantages": advantages,
            "recomputed_logprobs": old_lp,
            "rollout_logprobs": old_lp,
        }
    )
    if ref_shifts is not None:
        batch["ref_logprobs"] = torch.where(
            response_mask[:, -5:],
            base_lp - torch.tensor(ref_shifts)[:, None],
            0.0,
        )
    return batch


def _seed_ragged_logprobs(
    batch: dict,
    logits_fn,
    temperature: float,
    row_shifts,
    ref_shifts=None,
):
    batch["rollout_logprobs"] = []
    if ref_shifts is not None:
        batch["ref_logprobs"] = []
    ref_iter = ref_shifts if ref_shifts is not None else [None] * len(row_shifts)
    with torch.no_grad():
        for row, mask, r_shift, ref_shift in zip(
            batch["input_ids"], batch["response_mask"], row_shifts, ref_iter
        ):
            lp = torch.zeros(len(row), dtype=torch.float)
            if len(row) > 1:
                logits = logits_fn(row[:-1]) / temperature
                lp[1:] = (
                    logits.log_softmax(-1).gather(-1, row[1:].unsqueeze(-1)).squeeze(-1)
                )
            batch["rollout_logprobs"].append(
                torch.where(mask, lp + r_shift, torch.zeros_like(lp))
            )
            if ref_shift is not None:
                batch["ref_logprobs"].append(
                    torch.where(mask, lp - ref_shift, torch.zeros_like(lp))
                )


def _build_folded_ma_megatron_batch(base_weight: torch.Tensor, temperature: float):
    folded = DynamicRolloutResult(
        num_sequence=3,
        group_size=2,
        idx_to_traj=[0, 0, 1],
        input_ids=[
            [0, 1, 2, 1],
            [0, 1, 2, 1, 0, 2, 1, 2, 0, 1, 2, 0],
            [1, 2, 0, 1],
        ],
        prompt_lengths=[2, 6, 2],
        response_lengths=[2, 6, 2],
        is_end=[False, True, True],
        rewards=[1.0, 1.0, 0.0],
    ).to_actor_batch()
    folded["advantages"] = [
        m.float() * v for m, v in zip(folded["response_mask"], [1.0, 1.0, -0.8])
    ]
    folded["loss_scales"] = [m.float() for m in folded["response_mask"]]
    _seed_ragged_logprobs(
        folded, lambda ids: base_weight.T[ids], temperature, (-0.35, 0.05, 0.08)
    )
    return folded


def _make_ma_megatron_actor(
    *,
    dynamic: bool,
    encoder_seq_length: int = 24,
    max_tokens_per_mbs: int = 12,
    use_valid_token_scale: bool = False,
    loss_scales: list[str] | None = None,
    pack_traj: bool = True,
    calculate_entropy: bool = True,
    kl_beta: float = 0.1,
    model=None,
    torch_platform=None,
):
    from rlinf.algorithms.registry import get_loss_scales
    from rlinf.utils.utils import masked_mean
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    actor = MAMegatronActor.__new__(MAMegatronActor)
    actor.cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning"},
            "actor": {
                "pack_traj": pack_traj,
                "model": {"encoder_seq_length": encoder_seq_length},
            },
            "algorithm": {
                "sampling_params": {"temperature": 0.8},
                "loss_type": "actor",
                "entropy_bonus": 0.03 if calculate_entropy else 0.0,
                "use_valid_token_scale": use_valid_token_scale,
                "early_stop_imp_ratio": None,
                "loss_scales": list(loss_scales or ()),
            },
        }
    )
    actor.pack_traj = pack_traj
    actor.loss_scale_fns = get_loss_scales(list(loss_scales or ()))
    actor.transformer_config = SimpleNamespace(
        sequence_parallel=False, microbatch_group_size_per_vp_stage=1
    )
    actor.trains_mtp = False
    actor.tokenizer = SimpleNamespace(eos_token_id=0)
    actor.clip_ratio_c = 3.0
    actor.clip_ratio_low = actor.clip_ratio_high = 0.2
    actor.lm_head_chunk_size = 0
    actor.calculate_entropy = actor.calculate_entropy_loss = calculate_entropy
    actor.kl_beta = kl_beta
    actor.kl_penalty_type = "low_var_kl"
    actor.loss_agg_func = masked_mean
    actor.torch_platform = torch_platform
    actor.use_profiler = False
    actor.max_tokens_per_mbs = max_tokens_per_mbs
    actor.enable_dynamic_batch_size = dynamic
    actor.log_debug = lambda *args, **kwargs: None
    actor._get_num_microbatches = lambda b, fo: len(b["input_ids"])
    actor.make_data_iterator_list = lambda it: it
    if model is not None:
        actor.model = [model]
    return actor


def _make_megatron_critic(
    init_vw: torch.Tensor,
    *,
    multi_agent: bool = False,
    agg_name: str = "token-mean",
    dynamic: bool = False,
    mbs: int = 1,
    use_valid_token_scale: bool = False,
    max_tokens_per_mbs: int = 18,
    encoder_seq_length: int = 10,
    num_microbatches_fn=None,
):
    from rlinf.utils.utils import get_loss_agg_func
    from rlinf.workers.critic.ma_megatron_critic_worker import MAMegatronCritic
    from rlinf.workers.critic.megatron_critic_worker import MegatronCritic

    cls = MAMegatronCritic if multi_agent else MegatronCritic
    critic = cls.__new__(cls)
    critic_cfg = (
        {"model": {"encoder_seq_length": encoder_seq_length}}
        if multi_agent
        else {"micro_batch_size": mbs}
    )
    critic.cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning"},
            "critic": critic_cfg,
            "algorithm": {
                "loss_agg_func": agg_name,
                "use_valid_token_scale": use_valid_token_scale,
                "value_cliprange": 0.2,
            },
        }
    )
    critic.role_cfg = critic.cfg.critic
    if not multi_agent:
        critic.response_len = 5
    else:
        critic.torch_device_type = "cpu"
    critic.value_clip = 0.2
    critic.transformer_config = SimpleNamespace(
        sequence_parallel=False, microbatch_group_size_per_vp_stage=1
    )
    critic.loss_agg_func = get_loss_agg_func(agg_name)
    critic.torch_platform = SimpleNamespace(current_device=lambda: "cpu")
    critic.use_profiler = False
    critic.max_tokens_per_mbs = max_tokens_per_mbs
    critic.enable_dynamic_batch_size = dynamic
    critic.log_debug = lambda *args, **kwargs: None
    critic._get_num_microbatches = num_microbatches_fn or (
        (lambda b, fo: len(b["input_ids"]))
        if multi_agent
        else (lambda b, fo: len(b["input_ids"]) // mbs)
    )
    critic.make_data_iterator_list = lambda it: it
    model = _ValueStage(init_vw)
    critic.model = [model]
    return critic, model


def _make_single_turn_megatron_actor(
    base_weight: torch.Tensor,
    agg_name: str,
    dynamic: bool,
    mbs: int,
    *,
    use_valid_token_scale: bool = False,
    max_tokens_per_mbs: int = 18,
    calculate_entropy: bool = False,
    kl_beta: float = 0.0,
    log_logprob_diagnostics: bool = False,
):
    from omegaconf import OmegaConf

    from rlinf.utils.utils import get_loss_agg_func
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    actor = MegatronActor.__new__(MegatronActor)
    actor.cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning"},
            "actor": {"micro_batch_size": mbs},
            "algorithm": {
                "sampling_params": {"temperature": 0.8},
                "loss_type": "actor",
                "loss_agg_func": agg_name,
                "entropy_bonus": 0.03 if calculate_entropy else 0.0,
                "use_valid_token_scale": use_valid_token_scale,
                "early_stop_imp_ratio": None,
                "log_logprob_diagnostics": log_logprob_diagnostics,
            },
        }
    )
    actor.role_cfg = actor.cfg.actor
    actor.response_len = 5
    actor.average_response_len = 5
    actor.encoder_seq_length = 10
    actor.variable_seq_lengths = True
    actor.transformer_config = SimpleNamespace(
        sequence_parallel=False, microbatch_group_size_per_vp_stage=1
    )
    actor.trains_mtp = False
    actor.clip_ratio_c = 3.0
    actor.clip_ratio_low = actor.clip_ratio_high = 0.2
    actor.lm_head_chunk_size = 0
    actor.calculate_entropy = actor.calculate_entropy_loss = calculate_entropy
    actor.kl_beta = kl_beta
    actor.kl_penalty_type = "low_var_kl"
    actor.loss_agg_func = get_loss_agg_func(agg_name)
    actor.torch_platform = SimpleNamespace(current_device=lambda: "cpu")
    actor.use_profiler = False
    actor.max_tokens_per_mbs = max_tokens_per_mbs
    actor.enable_dynamic_batch_size = dynamic
    actor.log_debug = lambda *args, **kwargs: None
    actor._get_num_microbatches = lambda b, fo: len(b["input_ids"]) // mbs
    actor.make_data_iterator_list = lambda it: it
    model = _DecoderStage(chunked=False)
    with torch.no_grad():
        model.output_layer.weight.copy_(base_weight)
    actor.model = [model]
    return actor, model


def _setup_local_ma_megatron_actor(actor, monkeypatch, *, max_tokens_per_mbs: int):
    from rlinf.algorithms.registry import get_loss_scales
    from rlinf.workers import megatron_worker as mg_worker

    actor.pack_traj = actor.cfg.actor.get("pack_traj", True)
    actor.loss_scale_fns = get_loss_scales(actor.cfg.algorithm.get("loss_scales", []))
    actor.transformer_config = SimpleNamespace(
        sequence_parallel=False, microbatch_group_size_per_vp_stage=1
    )
    actor.use_profiler = False
    actor.max_tokens_per_mbs = max_tokens_per_mbs
    actor.log_debug = lambda *args, **kwargs: None
    monkeypatch.setattr(mg_worker, "clear_memory", lambda: None)
    monkeypatch.setattr(mg_worker, "get_forward_backward_func", lambda: _fake_fwd_bwd)
    monkeypatch.setattr(
        mg_worker, "average_losses_across_data_parallel_group", lambda vals: vals[0]
    )
    monkeypatch.setattr(
        actor,
        "_get_num_microbatches",
        lambda batch, forward_only: len(batch["input_ids"]),
    )
    monkeypatch.setattr(actor, "make_data_iterator_list", lambda it: it)


@pytest.mark.parametrize(
    "aggregation",
    [
        "token-mean",
        "seq-mean-token-mean",
        "seq-mean-token-sum",
        "seq-mean-token-sum-norm",
    ],
)
def test_ma_megatron_dynamic_batch_loss_matches_mbs1(
    scoring_actor, monkeypatch, aggregation
):
    from rlinf.algorithms.loss_scales import agent_scale, group_scale, turn_scale
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.utils.utils import get_loss_agg_func

    actor, _ = scoring_actor
    actor.cfg.actor.model.encoder_seq_length = 12
    actor.cfg.algorithm.update(
        {
            "entropy_bonus": 0.03,
            "loss_agg_func": aggregation,
            "use_valid_token_scale": False,
            "loss_scales": ["group_level", "agent_level", "turn_level"],
        }
    )
    actor.calculate_entropy = actor.calculate_entropy_loss = True
    actor.kl_beta = 0.1
    actor.kl_penalty_type = "low_var_kl"
    actor.loss_agg_func = get_loss_agg_func(
        aggregation,
        algorithm_cfg={"loss_agg_norm_constant": 12.0},
    )
    actor.role_cfg = SimpleNamespace(micro_batch_size=1)
    _setup_local_ma_megatron_actor(actor, monkeypatch, max_tokens_per_mbs=14)

    # 4 rows: 1 zero-mask dummy + 3 real rows of different lengths.
    # max_tokens_per_mbs=14 packs them into 2 uneven microbatches ([10], [1, 4, 7]).
    raw = DynamicRolloutResult(
        num_sequence=4,
        group_size=2,
        idx_to_traj=[0, 0, 1, 1],
        input_ids=[
            [0],
            [0, 1, 2, 1],
            [0, 1, 2, 1, 0, 2, 1],
            [0, 2, 1, 0, 1, 2, 0, 1, 2, 1],
        ],
        prompt_lengths=[1, 2, 2, 2],
        response_lengths=[0, 2, 5, 8],
        is_end=[False, False, True, True],
        rewards=[1.0, 1.0, 0.0, 0.0],
    ).to_actor_batch()
    raw["extra:idx_to_sub_traj"] = torch.tensor([0, 0, 0, 1])
    raw["advantages"] = [
        m.float() * val for m, val in zip(raw["response_mask"], [0.0, 0.9, -0.6, -0.6])
    ]
    raw["loss_scales"] = [m.float() for m in raw["response_mask"]]
    ctx = {
        "folding_scale": [],
        "enable_scale_of_group": False,
        "actor_global_batch_size": 2,
        "data_parallel_world_size": 1,
    }
    for fn in (group_scale, agent_scale, turn_scale):
        raw = fn(ctx, raw)
    for k in list(raw.keys()):
        if k == "idx_to_traj" or k.startswith("extra:"):
            raw.pop(k)

    # Seed rollout/ref logprobs with per-row shifts so row 1 (2 tokens, adv>0)
    # clips while rows 2 and 3 stay unclipped with distinct ratios and KLs.
    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    _seed_ragged_logprobs(
        raw,
        lambda ids: base_weight.T[ids],
        actor.cfg.algorithm.sampling_params.temperature,
        [0.0, -0.35, 0.04, -0.12],
        ref_shifts=[0.0, 0.12, 0.06, 0.15],
    )

    def _run(dynamic: bool):
        model = _DecoderStage(chunked=False)
        with torch.no_grad():
            model.output_layer.weight.copy_(base_weight)
        actor.model = [model]
        actor.enable_dynamic_batch_size = dynamic
        batch_copy = {
            k: ([t.clone() for t in v] if isinstance(v, list) else v.clone())
            for k, v in raw.items()
        }
        metrics = actor.run_forward_backward(batch_copy, forward_only=False)
        grad = model.output_layer.weight.grad.detach().clone()
        return metrics, grad, actor.num_microbatches

    ref_metrics, ref_grad, ref_mbs = _run(False)
    dyn_metrics, dyn_grad, dyn_mbs = _run(True)

    assert ref_mbs == 4
    assert dyn_mbs == 2
    assert dyn_metrics["actor/clip_fraction"] == pytest.approx(2.0 / 15.0, abs=1e-5)
    for key in (
        "actor/final_loss",
        "actor/policy_loss",
        "actor/policy_loss_abs",
        "actor/kl_loss",
        "actor/entropy_loss",
        "actor/ratio",
        "actor/ratio_abs",
        "actor/approx_kl",
        "actor/clip_fraction",
    ):
        torch.testing.assert_close(
            dyn_metrics[key], ref_metrics[key], atol=1e-5, rtol=1e-5
        )
    torch.testing.assert_close(dyn_grad, ref_grad, atol=1e-5, rtol=1e-5)


def test_ma_megatron_use_valid_token_scale_bypasses_packed_row_sum(
    scoring_actor, monkeypatch
):
    actor, _ = scoring_actor
    actor.cfg.actor.model.encoder_seq_length = 6
    actor.cfg.actor.pack_traj = True
    actor.cfg.algorithm.update(
        {
            "entropy_bonus": 0.0,
            "use_valid_token_scale": True,
            "loss_scales": [],
        }
    )
    actor.calculate_entropy = actor.calculate_entropy_loss = False
    actor.kl_beta = 0.0
    _setup_local_ma_megatron_actor(actor, monkeypatch, max_tokens_per_mbs=12)

    # Two rows with 1 vs 3 active response tokens and opposite advantages so
    # token-weighted aggregation differs sharply from row-weighted aggregation.
    two_row_batch = {
        "input_ids": [torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2, 1, 2])],
        "response_mask": [
            torch.tensor([False, True, False]),
            torch.tensor([False, True, True, True, False]),
        ],
        "advantages": [torch.ones(3), -torch.ones(5)],
        "loss_scales": [torch.ones(3), torch.ones(5)],
        "prompt_lengths": torch.tensor([1, 1]),
        "response_lengths": torch.tensor([2, 4]),
    }
    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    _seed_ragged_logprobs(
        two_row_batch,
        lambda ids: base_weight.T[ids],
        actor.cfg.algorithm.sampling_params.temperature,
        (-0.35, 0.05),
    )

    seen_modes = []
    orig_get_fwd = actor.get_forward_step_func

    def _capture_get_fwd(loss_ctx=None):
        seen_modes.append(loss_ctx.mode if loss_ctx is not None else None)
        return orig_get_fwd(loss_ctx)

    monkeypatch.setattr(actor, "get_forward_step_func", _capture_get_fwd)

    def _run(dynamic: bool, use_valid_token_scale: bool):
        model = _DecoderStage(chunked=False)
        with torch.no_grad():
            model.output_layer.weight.copy_(base_weight)
        actor.model = [model]
        actor.enable_dynamic_batch_size = dynamic
        actor.cfg.algorithm.use_valid_token_scale = use_valid_token_scale
        batch_copy = {
            k: ([t.clone() for t in v] if isinstance(v, list) else v.clone())
            for k, v in two_row_batch.items()
        }
        metrics = actor.run_forward_backward(batch_copy, forward_only=False)
        grad = model.output_layer.weight.grad.detach().clone()
        return metrics, grad

    ref_metrics, ref_grad = _run(dynamic=False, use_valid_token_scale=True)
    seen_modes.clear()
    dyn_metrics, dyn_grad = _run(dynamic=True, use_valid_token_scale=True)
    row_metrics, _ = _run(dynamic=True, use_valid_token_scale=False)

    assert seen_modes == ["token_mean", "packed_row_sum"]
    assert dyn_metrics["actor/clip_fraction"] == pytest.approx(0.25, abs=1e-5)
    for key in (
        "actor/final_loss",
        "actor/policy_loss",
        "actor/policy_loss_abs",
        "actor/ratio",
        "actor/approx_kl",
        "actor/clip_fraction",
    ):
        torch.testing.assert_close(
            dyn_metrics[key], ref_metrics[key], atol=1e-5, rtol=1e-5
        )
    torch.testing.assert_close(dyn_grad, ref_grad, atol=1e-5, rtol=1e-5)
    assert abs(dyn_metrics["actor/final_loss"] - row_metrics["actor/final_loss"]) > 1e-2

    # use_valid_token_scale=True with non-empty loss_scales fails fast at runtime.
    actor.cfg.algorithm.loss_scales = ["group_level"]
    with pytest.raises(ValueError, match="loss_scales"):
        _run(dynamic=True, use_valid_token_scale=True)


def _check_cp2_dynamic_batch_parity(rank: int, init_file: str):
    from datetime import timedelta

    import torch.distributed as dist
    from megatron.core import ModelParallelConfig, parallel_state
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    from rlinf.algorithms.loss_scales import agent_scale, group_scale, turn_scale
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.workers import megatron_worker as mg_worker

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, context_parallel_size=2
        )
        torch.manual_seed(17)
        base_embed = torch.randn(8, 4)
        base_head = torch.randn(8, 4)

        class _CPStage(torch.nn.Module):
            pre_process = post_process = True

            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Parameter(base_embed.clone())
                self.output_layer = ColumnParallelLinear(
                    4,
                    8,
                    config=ModelParallelConfig(
                        use_cpu_initialization=True,
                        tensor_model_parallel_size=1,
                        context_parallel_size=2,
                    ),
                    init_method=torch.nn.init.zeros_,
                    bias=False,
                    gather_output=False,
                )
                with torch.no_grad():
                    self.output_layer.weight.copy_(base_head)

            def forward(
                self, input_ids, attention_mask, position_ids, packed_seq_params
            ):
                hidden = self.embed[input_ids.T]
                out, _ = self.output_layer(hidden)
                return out.transpose(0, 1).contiguous()

        raw = DynamicRolloutResult(
            num_sequence=4,
            group_size=2,
            idx_to_traj=[0, 0, 1, 1],
            input_ids=[(torch.arange(n) % 7 + 1).tolist() for n in (4, 8, 12, 20)],
            prompt_lengths=[2, 4, 4, 6],
            response_lengths=[2, 4, 8, 14],
            is_end=[False, True, False, True],
            rewards=[1.0, 1.0, 0.0, 0.0],
        ).to_actor_batch()
        raw["extra:idx_to_sub_traj"] = torch.tensor([0, 0, 0, 1])
        raw["advantages"] = [
            m.float() * val
            for m, val in zip(raw["response_mask"], [0.9, 0.9, -0.6, -0.6])
        ]
        raw["loss_scales"] = [m.float() for m in raw["response_mask"]]
        ctx = {
            "folding_scale": [],
            "enable_scale_of_group": False,
            "actor_global_batch_size": 2,
            "data_parallel_world_size": 1,
        }
        for fn in (group_scale, agent_scale, turn_scale):
            raw = fn(ctx, raw)
        for k in list(raw.keys()):
            if k == "idx_to_traj" or k.startswith("extra:"):
                raw.pop(k)

        _seed_ragged_logprobs(
            raw,
            lambda ids: base_embed[ids] @ base_head.T,
            0.8,
            (-0.35, 0.05, 0.04, -0.12),
            ref_shifts=(0.12, 0.08, 0.06, 0.15),
        )

        with pytest.MonkeyPatch.context() as mp_ctx:
            mp_ctx.setattr(torch.cuda, "current_device", lambda: "cpu")
            mp_ctx.setattr(mg_worker, "clear_memory", lambda: None)
            mp_ctx.setattr(
                mg_worker, "get_forward_backward_func", lambda: _fake_fwd_bwd
            )
            mp_ctx.setattr(
                mg_worker,
                "average_losses_across_data_parallel_group",
                lambda vals: vals[0],
            )
            mp_ctx.setattr(mg_worker, "get_last_rank", lambda: 0)

            def _run(dynamic: bool):
                model = _CPStage()
                actor = _make_ma_megatron_actor(
                    dynamic=dynamic,
                    encoder_seq_length=24,
                    max_tokens_per_mbs=12,
                    use_valid_token_scale=False,
                    loss_scales=["group_level", "agent_level", "turn_level"],
                    calculate_entropy=True,
                    kl_beta=0.1,
                    model=model,
                    torch_platform=SimpleNamespace(current_device=lambda: "cpu"),
                )
                batch_copy = {
                    k: ([t.clone() for t in v] if isinstance(v, list) else v.clone())
                    for k, v in raw.items()
                }
                metrics = actor.run_forward_backward(batch_copy, forward_only=False)
                # Megatron DDP reduces gradients across the CP+DP group.
                embed_grad = model.embed.grad.detach().clone()
                head_grad = model.output_layer.weight.grad.detach().clone()
                cp_group = parallel_state.get_context_parallel_group()
                cp_world_size = dist.get_world_size(cp_group)
                dist.all_reduce(embed_grad, op=dist.ReduceOp.SUM, group=cp_group)
                dist.all_reduce(head_grad, op=dist.ReduceOp.SUM, group=cp_group)
                embed_grad /= cp_world_size
                head_grad /= cp_world_size
                return metrics, embed_grad, head_grad, actor.num_microbatches

            ref_m, ref_eg, ref_hg, ref_mbs = _run(False)
            dyn_m, dyn_eg, dyn_hg, dyn_mbs = _run(True)
            assert ref_mbs == 4
            assert dyn_mbs == 2
            assert dyn_m["actor/clip_fraction"] == pytest.approx(2.0 / 28.0, abs=1e-5)
            for key in (
                "actor/final_loss",
                "actor/policy_loss",
                "actor/kl_loss",
                "actor/entropy_loss",
                "actor/ratio",
                "actor/approx_kl",
                "actor/clip_fraction",
            ):
                torch.testing.assert_close(dyn_m[key], ref_m[key], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(dyn_eg, ref_eg, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(dyn_hg, ref_hg, atol=1e-5, rtol=1e-5)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def test_ma_megatron_dynamic_batch_matches_mbs1_under_cp2(tmp_path):
    pytest.importorskip("megatron.training")
    mp.spawn(
        _check_cp2_dynamic_batch_parity,
        args=(str(tmp_path / "cp2_dynbs"),),
        nprocs=2,
        join=True,
    )


@contextmanager
def _megatron_single_rank_env(tmp_path, name: str):
    import torch.distributed as dist
    from megatron.core import parallel_state

    from rlinf.workers import megatron_worker as mg_worker

    with pytest.MonkeyPatch.context() as env_mp:
        env_mp.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
        env_mp.setattr(torch.cuda, "current_device", lambda: "cpu")
        dist.init_process_group(
            "gloo", init_method=(tmp_path / name).as_uri(), rank=0, world_size=1
        )
        try:
            for group_attr in (
                "_TENSOR_MODEL_PARALLEL_GROUP",
                "_DATA_PARALLEL_GROUP",
                "_CONTEXT_PARALLEL_GROUP",
            ):
                env_mp.setattr(parallel_state, group_attr, dist.group.WORLD)
            env_mp.setattr(mg_worker, "clear_memory", lambda: None)
            env_mp.setattr(
                mg_worker, "get_forward_backward_func", lambda: _fake_fwd_bwd
            )
            env_mp.setattr(
                mg_worker,
                "average_losses_across_data_parallel_group",
                lambda vals: vals[0],
            )
            env_mp.setattr(mg_worker, "get_last_rank", lambda: 0)
            yield env_mp
        finally:
            dist.destroy_process_group()


@pytest.mark.parametrize(
    ("agg_name", "dyn_mbs", "use_valid_token_scale"),
    [
        ("seq-mean-token-mean", 1, False),
        ("token-mean", 1, False),
        ("token-mean", 2, False),
        ("token-mean", 1, True),
    ],
)
def test_megatron_single_turn_actor_dynamic_batch(
    tmp_path, agg_name, dyn_mbs, use_valid_token_scale
):
    pytest.importorskip("megatron.training")
    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    st_batch = _build_single_turn_megatron_batch(
        base_weight,
        attn_lens=[4, 6, 7, 10],
        resp_lens=[1, 1, 2, 5],
        adv_vals=[1.0, -0.8, 0.5, -1.0],
        row_shifts=[-0.35, 0.35, 0.05, -0.10],
        ref_shifts=[0.12, 0.06, 0.10, 0.08],
    )
    with _megatron_single_rank_env(tmp_path, "st_actor_pg"):
        # Reference: mbs=1 for seq-mean-*; full batch (mbs=4) for token-mean
        # regardless of dyn_mbs (no micro_batch_size==1 objective cliff).
        ref_mbs = 1 if agg_name != "token-mean" else 4
        ref_actor, ref_model = _make_single_turn_megatron_actor(
            base_weight,
            agg_name,
            dynamic=False,
            mbs=ref_mbs,
            use_valid_token_scale=use_valid_token_scale,
            calculate_entropy=True,
            kl_beta=0.1,
        )
        dyn_actor, dyn_model = _make_single_turn_megatron_actor(
            base_weight,
            agg_name,
            dynamic=True,
            mbs=dyn_mbs,
            use_valid_token_scale=use_valid_token_scale,
            calculate_entropy=True,
            kl_beta=0.1,
        )
        ref_m = ref_actor.run_forward_backward(
            {k: v.clone() for k, v in st_batch.items()}, forward_only=False
        )
        dyn_m = dyn_actor.run_forward_backward(
            {k: v.clone() for k, v in st_batch.items()}, forward_only=False
        )
        assert dyn_actor.num_microbatches == 2
        assert dyn_m["actor/clip_fraction"] == pytest.approx(2.0 / 9.0, abs=1e-5)
        for key in (
            "actor/final_loss",
            "actor/policy_loss",
            "actor/policy_loss_abs",
            "actor/kl_loss",
            "actor/entropy_loss",
            "actor/ratio",
            "actor/approx_kl",
            "actor/clip_fraction",
        ):
            torch.testing.assert_close(dyn_m[key], ref_m[key], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            dyn_model.output_layer.weight.grad,
            ref_model.output_layer.weight.grad,
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize(
    ("agg_name", "dyn_mbs", "use_valid_token_scale"),
    [
        ("seq-mean-token-mean", 1, False),
        ("token-mean", 1, False),
        ("token-mean", 2, False),
        ("token-mean", 1, True),
    ],
)
def test_megatron_single_turn_critic_dynamic_batch(
    tmp_path, agg_name, dyn_mbs, use_valid_token_scale
):
    pytest.importorskip("megatron.training")
    init_vw = torch.tensor([[0.3], [-0.5], [0.8]])
    st_critic_batch = _build_single_turn_megatron_tokens([4, 6, 7, 10], [1, 1, 2, 5])
    pred_vals = init_vw[st_critic_batch["input_ids"][:, -6:-1], 0]
    st_critic_batch["values"] = pred_vals - torch.tensor(
        [[0.35], [0.35], [0.05], [-0.05]]
    )
    st_critic_batch["returns"] = pred_vals + torch.tensor(
        [[0.8], [-0.6], [0.4], [-0.9]]
    )

    def _run_st_critic(dynamic: bool, mbs: int):
        critic, model = _make_megatron_critic(
            init_vw,
            multi_agent=False,
            agg_name=agg_name,
            dynamic=dynamic,
            mbs=mbs,
            use_valid_token_scale=use_valid_token_scale,
            max_tokens_per_mbs=18,
        )
        metrics = critic.run_forward_backward(
            {k: v.clone() for k, v in st_critic_batch.items()}, forward_only=False
        )
        return metrics, model.weight.grad.detach().clone(), critic.num_microbatches

    with _megatron_single_rank_env(tmp_path, "st_critic_pg"):
        ref_mbs = 1 if agg_name != "token-mean" else 4
        ref_m, ref_g, _ = _run_st_critic(False, ref_mbs)
        dyn_m, dyn_g, dyn_mb_cnt = _run_st_critic(True, dyn_mbs)
        assert dyn_mb_cnt == 2
        assert dyn_m["critic/value_clip_ratio"] == pytest.approx(2.0 / 9.0, abs=1e-5)
        for key in (
            "critic/final_value_loss",
            "critic/value_loss",
            "critic/value_clip_ratio",
            "critic/explained_variance",
        ):
            torch.testing.assert_close(dyn_m[key], ref_m[key], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dyn_g, ref_g, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("agg_name", "use_valid_token_scale"),
    [
        ("seq-mean-token-mean", False),
        ("token-mean", False),
        ("token-mean", True),
    ],
)
def test_ma_megatron_critic_dynamic_batch(tmp_path, agg_name, use_valid_token_scale):
    pytest.importorskip("megatron.training")
    init_vw = torch.tensor([[0.3], [-0.5], [0.8]])
    critic_batch = {
        "input_ids": [
            torch.tensor([0, 1, 2]),
            torch.tensor([1, 2, 0, 1]),
            torch.tensor([2, 0, 1, 2, 0, 1]),
            torch.tensor([0, 2, 1, 0, 2, 1, 0, 2]),
        ],
        "response_mask": [
            torch.tensor([False, True, False]),
            torch.tensor([False, True, True, False]),
            torch.tensor([False, False, True, True, True, True]),
            torch.tensor([False, False, True, True, True, True, True, True]),
        ],
        "values": [
            torch.zeros(3),
            torch.full((4,), 0.1),
            torch.full((6,), -0.2),
            torch.full((8,), 0.2),
        ],
        "returns": [
            torch.full((3,), 1.0),
            torch.full((4,), -0.5),
            torch.full((6,), 0.4),
            torch.full((8,), -0.8),
        ],
        "prompt_lengths": torch.tensor([1, 1, 2, 2]),
        "response_lengths": torch.tensor([2, 3, 4, 6]),
    }

    def _run_ma_critic(dynamic: bool, ref_full_batch: bool = False):
        critic, model = _make_megatron_critic(
            init_vw,
            multi_agent=True,
            agg_name=agg_name,
            dynamic=dynamic,
            use_valid_token_scale=use_valid_token_scale,
            max_tokens_per_mbs=13,
            encoder_seq_length=8,
            num_microbatches_fn=(lambda b, fo: 1) if ref_full_batch else None,
        )
        batch_copy = {
            k: ([t.clone() for t in v] if isinstance(v, list) else v.clone())
            for k, v in critic_batch.items()
        }
        metrics = critic.run_forward_backward(batch_copy, forward_only=False)
        return metrics, model.weight.grad.detach().clone(), critic.num_microbatches

    with _megatron_single_rank_env(tmp_path, "ma_critic_pg"):
        # MAMegatronCritic has no loss_scales, so token-mean matches full-batch
        # token-mean (aligning with MegatronCritic) while seq-mean-* matches mbs=1.
        ref_m, ref_g, _ = _run_ma_critic(
            dynamic=False, ref_full_batch=(agg_name == "token-mean")
        )
        dyn_m, dyn_g, dyn_mbs = _run_ma_critic(dynamic=True)
        assert dyn_mbs == 2
        assert 0.0 < dyn_m["critic/value_clip_ratio"] < 1.0
        for key in (
            "critic/final_value_loss",
            "critic/value_loss",
            "critic/value_clip_ratio",
            "critic/explained_variance",
        ):
            torch.testing.assert_close(dyn_m[key], ref_m[key], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dyn_g, ref_g, atol=1e-5, rtol=1e-5)


class _FakePipeIterator:
    def __init__(self, batches):
        self._batches = batches
        self._idx = 0

    def prefetch_one_batch(self):
        return self._batches[0]

    def __iter__(self):
        return self

    def __next__(self):
        item = self._batches[self._idx]
        self._idx += 1
        return item


def test_ma_megatron_pack_traj_empty_loss_scales_preserves_mbs1(
    scoring_actor, monkeypatch
):
    from rlinf.algorithms.registry import get_loss_scales

    actor, _ = scoring_actor
    actor.cfg.actor.model.encoder_seq_length = 14
    actor.cfg.actor.pack_traj = True
    actor.cfg.algorithm.update(
        {
            "entropy_bonus": 0.0,
            "use_valid_token_scale": False,
            "loss_scales": [],
        }
    )
    actor.calculate_entropy = actor.calculate_entropy_loss = False
    actor.kl_beta = 0.0
    _setup_local_ma_megatron_actor(actor, monkeypatch, max_tokens_per_mbs=20)

    # Default pack_traj=True without critic keeps per-row normalization so
    # pack_traj_batch's masked_count_all / masked_counts[i] factor cancels.
    assert actor._preserve_row_mean_under_dynamic_batch() is True
    actor.cfg.critic = OmegaConf.create({"use_critic_model": True})
    assert actor._preserve_row_mean_under_dynamic_batch() is False
    # Non-empty loss_scale_fns always preserves per-row normalization even when
    # use_critic_model=True (matching run_training, which also rejects the combo).
    actor.loss_scale_fns = get_loss_scales(["group_level"])
    assert actor._preserve_row_mean_under_dynamic_batch() is True
    actor.loss_scale_fns = []
    # critic: null must not raise AttributeError and respects self.pack_traj.
    orig_cfg = actor.cfg
    actor.cfg = OmegaConf.create({"critic": None, "algorithm": {}, "actor": {}})
    assert actor._preserve_row_mean_under_dynamic_batch() is True
    actor.pack_traj = False
    assert actor._preserve_row_mean_under_dynamic_batch() is False
    actor.cfg = orig_cfg
    actor.pack_traj = True
    actor.cfg.critic.use_critic_model = False

    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    folded = _build_folded_ma_megatron_batch(
        base_weight, actor.cfg.algorithm.sampling_params.temperature
    )
    packed = DynamicRolloutResult.pack_traj_batch(
        {"folding_scale": [], "enable_scale_of_group": False}, folded
    )
    for k in list(packed.keys()):
        if k == "idx_to_traj" or k.startswith("extra:"):
            packed.pop(k)
    assert len(packed["input_ids"]) == 2

    def _run(dynamic: bool):
        model = _DecoderStage(chunked=False)
        with torch.no_grad():
            model.output_layer.weight.copy_(base_weight)
        actor.model = [model]
        actor.enable_dynamic_batch_size = dynamic
        metrics = actor.run_forward_backward(
            {
                k: ([t.clone() for t in v] if isinstance(v, list) else v.clone())
                for k, v in packed.items()
            },
            forward_only=False,
        )
        return metrics, model.output_layer.weight.grad.detach().clone()

    ref_m, ref_g = _run(False)
    dyn_m, dyn_g = _run(True)
    assert actor.num_microbatches == 1
    torch.testing.assert_close(
        dyn_m["actor/final_loss"], ref_m["actor/final_loss"], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(dyn_g, ref_g, atol=1e-5, rtol=1e-5)


def test_ma_megatron_run_training_pack_traj_valid_token_scale_reset(
    scoring_actor, monkeypatch
):
    from contextlib import nullcontext

    from rlinf.algorithms.registry import get_loss_scales
    from rlinf.workers.actor import ma_megatron_actor_worker as ma_mg_mod

    actor, _ = scoring_actor
    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    folded = _build_folded_ma_megatron_batch(
        base_weight, actor.cfg.algorithm.sampling_params.temperature
    )
    folded.pop("loss_scales")

    _setup_local_ma_megatron_actor(actor, monkeypatch, max_tokens_per_mbs=20)
    monkeypatch.setattr(ma_mg_mod, "configure_batch_sizes", lambda **kwargs: None)

    def _run(
        pack_traj: bool,
        loss_scales: list[str],
        *,
        use_valid_token_scale: bool = True,
        critic_cfg: dict | None = None,
    ):
        actor.cfg.data = OmegaConf.create({"rollout_batch_size": 1})
        actor.cfg.critic = None if critic_cfg is None else OmegaConf.create(critic_cfg)
        actor.cfg.actor.update(
            {
                "micro_batch_size": 1,
                "seed": 0,
                "pack_traj": pack_traj,
                "model": {"encoder_seq_length": 14},
            }
        )
        actor.cfg.algorithm.update(
            {
                "group_size": 2,
                "n_minibatches": 1,
                "normalize_advantages": False,
                "shuffle_rollout": False,
                "entropy_bonus": 0.0,
                "use_valid_token_scale": use_valid_token_scale,
                "loss_scales": loss_scales,
            }
        )
        actor.role_cfg = actor.cfg.actor
        actor.pack_traj = pack_traj
        actor.loss_scale_fns = get_loss_scales(loss_scales)
        actor.num_train_steps = 1
        actor.calculate_entropy = actor.calculate_entropy_loss = False
        actor.kl_beta = 0.0
        actor.enable_dynamic_batch_size = True
        actor.worker_timer = lambda *args, **kwargs: nullcontext()
        actor._load_weight_and_optimizer = lambda: None
        actor._training_setup = lambda: None
        actor._gather_weights_among_dp = lambda: None
        actor._pad_ragged_rows = lambda b: b
        actor.get_rollout_metrics_group = lambda b: None
        actor._compute_rollout_metrics = lambda b, g: None
        actor.get_step_batch = lambda ch: (copy.deepcopy(folded), [])

        model = _DecoderStage(chunked=False)
        with torch.no_grad():
            model.output_layer.weight.copy_(base_weight)
        actor.model = [model]

        seen_scales = []
        monkeypatch.setattr(
            ma_mg_mod,
            "get_num_microbatches",
            lambda: 2 if pack_traj else 3,
        )

        def _train_step(mb):
            seen_scales.extend(row.clone() for row in mb["loss_scales"])
            return actor.run_forward_backward(mb, forward_only=False)

        actor.training_step = _train_step
        _, metrics_list = actor.run_training(input_channel=None)
        return (
            metrics_list[0],
            model.output_layer.weight.grad.detach().clone(),
            seen_scales,
        )

    # critic: null works cleanly without AttributeError.
    unpacked_m, unpacked_g, _ = _run(pack_traj=False, loss_scales=[], critic_cfg=None)
    packed_m, packed_g, packed_scales = _run(
        pack_traj=True, loss_scales=[], critic_cfg={"use_critic_model": False}
    )

    assert len(packed_scales) == 2
    torch.testing.assert_close(
        packed_m["actor/final_loss"],
        unpacked_m["actor/final_loss"],
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(packed_g, unpacked_g, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="loss_scales"):
        _run(
            pack_traj=True,
            loss_scales=["group_level"],
            critic_cfg={"use_critic_model": False},
        )
    with pytest.raises(ValueError, match="use_critic_model"):
        _run(
            pack_traj=False,
            loss_scales=["group_level"],
            use_valid_token_scale=False,
            critic_cfg={"use_critic_model": True},
        )


def test_megatron_pipeline_iterator_uses_loss_ctx(tmp_path):
    pytest.importorskip("megatron.training")
    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    st_batch = _build_single_turn_megatron_batch(
        base_weight,
        attn_lens=[4, 6, 7, 10],
        resp_lens=[1, 1, 2, 5],
        adv_vals=[1.0, -0.8, 0.5, -1.0],
        row_shifts=[-0.35, 0.35, 0.05, -0.10],
        ref_shifts=[0.12, 0.06, 0.10, 0.08],
    )

    with _megatron_single_rank_env(tmp_path, "mg_pipe_pg"):
        # 1) use_valid_token_scale=False: matches static mbs=1 loss, grads, and metrics.
        ref_actor, ref_model = _make_single_turn_megatron_actor(
            base_weight,
            "token-mean",
            dynamic=False,
            mbs=1,
            use_valid_token_scale=False,
            calculate_entropy=True,
            kl_beta=0.1,
        )
        pipe_actor, pipe_model = _make_single_turn_megatron_actor(
            base_weight,
            "token-mean",
            dynamic=False,
            mbs=1,
            use_valid_token_scale=False,
            calculate_entropy=True,
            kl_beta=0.1,
        )
        pipe_actor._get_num_microbatches = lambda b, fo: 4
        micros = [
            {k: v[i : i + 1].clone() for k, v in st_batch.items()} for i in range(4)
        ]
        ref_m = ref_actor.run_forward_backward(
            {k: v.clone() for k, v in st_batch.items()}, forward_only=False
        )
        pipe_m = pipe_actor.run_forward_backward_iterator(
            _FakePipeIterator(micros), forward_only=False
        )
        assert pipe_m["actor/clip_fraction"] == pytest.approx(2.0 / 9.0, abs=1e-5)
        for key in (
            "actor/final_loss",
            "actor/policy_loss",
            "actor/kl_loss",
            "actor/entropy_loss",
            "actor/ratio",
            "actor/approx_kl",
            "actor/clip_fraction",
        ):
            torch.testing.assert_close(pipe_m[key], ref_m[key], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            pipe_model.output_layer.weight.grad,
            ref_model.output_layer.weight.grad,
            atol=1e-5,
            rtol=1e-5,
        )

        # 2) use_valid_token_scale=True: pipeline scales by mask.sum() / (avg_resp_len * mbs),
        #    matching full-batch token-mean * (total_tokens / (4 * avg_resp_len)).
        full_actor, full_model = _make_single_turn_megatron_actor(
            base_weight,
            "token-mean",
            dynamic=False,
            mbs=4,
            use_valid_token_scale=False,
            calculate_entropy=True,
            kl_beta=0.1,
        )
        vts_pipe, vts_pipe_model = _make_single_turn_megatron_actor(
            base_weight,
            "token-mean",
            dynamic=False,
            mbs=1,
            use_valid_token_scale=True,
            calculate_entropy=True,
            kl_beta=0.1,
        )
        vts_pipe._get_num_microbatches = lambda b, fo: 4
        full_m = full_actor.run_forward_backward(
            {k: v.clone() for k, v in st_batch.items()}, forward_only=False
        )
        vts_micros = [
            {k: v[i : i + 1].clone() for k, v in st_batch.items()} for i in range(4)
        ]
        vts_pipe_m = vts_pipe.run_forward_backward_iterator(
            _FakePipeIterator(vts_micros),
            forward_only=False,
        )
        budget_ratio = 9.0 / (4.0 * vts_pipe.average_response_len)
        for key in (
            "actor/final_loss",
            "actor/policy_loss",
            "actor/kl_loss",
            "actor/entropy_loss",
        ):
            torch.testing.assert_close(
                vts_pipe_m[key], full_m[key] * budget_ratio, atol=1e-5, rtol=1e-5
            )
        torch.testing.assert_close(
            vts_pipe_m["actor/clip_fraction"],
            full_m["actor/clip_fraction"],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            vts_pipe_model.output_layer.weight.grad,
            full_model.output_layer.weight.grad * budget_ratio,
            atol=1e-5,
            rtol=1e-5,
        )


def _check_megatron_cross_dp_dynamic_batch_parity(
    rank: int, init_file: str, ref_path: str
):
    from datetime import timedelta

    import torch.distributed as dist
    from megatron.core import parallel_state

    from rlinf.workers import megatron_worker as mg_worker

    payload = torch.load(ref_path, weights_only=False)
    base_weight = payload["base_weight"]
    full_batch = payload["full_batch"]
    ref_metrics = payload["ref_metrics"]
    ref_grad = payload["ref_grad"]
    shard = slice(0, 4) if rank == 0 else slice(4, 8)
    local_batch = {k: v[shard].clone() for k, v in full_batch.items()}

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        with pytest.MonkeyPatch.context() as mp_ctx:
            mp_ctx.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
            mp_ctx.setattr(torch.cuda, "current_device", lambda: "cpu")
            mp_ctx.setattr(mg_worker, "clear_memory", lambda: None)
            mp_ctx.setattr(
                mg_worker, "get_forward_backward_func", lambda: _fake_fwd_bwd
            )
            dp_group = parallel_state.get_data_parallel_group()

            # 1) MegatronActor DP=2 with uneven local microbatch counts (rank 0 needs
            #    3 MBs, rank 1 needs 2 -> synced to 3) under both VTS=False and True.
            for use_vts in (False, True):
                actor, model = _make_single_turn_megatron_actor(
                    base_weight,
                    "token-mean",
                    dynamic=True,
                    mbs=2,
                    use_valid_token_scale=use_vts,
                    max_tokens_per_mbs=14,
                )
                metrics = actor.run_forward_backward(
                    {k: v.clone() for k, v in local_batch.items()}, forward_only=False
                )
                assert actor.num_microbatches == 3
                grad = model.output_layer.weight.grad.detach().clone()
                dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=dp_group)
                grad /= dist.get_world_size(dp_group)
                assert metrics["actor/clip_fraction"] == pytest.approx(
                    3.0 / 15.0, abs=1e-5
                )
                for key in (
                    "actor/final_loss",
                    "actor/policy_loss",
                    "actor/ratio",
                    "actor/approx_kl",
                    "actor/clip_fraction",
                ):
                    torch.testing.assert_close(
                        metrics[key], ref_metrics[key], atol=1e-5, rtol=1e-5
                    )
                torch.testing.assert_close(grad, ref_grad, atol=1e-5, rtol=1e-5)

            # 2) Stateless MAMegatronActor token reduction across DP=2 on CPU under
            #    Gloo without querying torch_platform.
            ma_actor = _make_ma_megatron_actor(
                dynamic=True,
                use_valid_token_scale=True,
                loss_scales=[],
                pack_traj=False,
                torch_platform=None,
            )
            ragged_masks = [row[-5:] for row in local_batch["response_mask"]]
            ma_ctx = ma_actor._build_microbatch_loss_context(
                {"input_ids": ragged_masks, "response_mask": ragged_masks},
                num_microbatches=3,
                forward_only=False,
            )
            assert ma_ctx.mode == "token_mean"
            assert ma_ctx.global_valid_tokens.device.type == "cpu"
            assert ma_ctx.global_valid_tokens.item() == pytest.approx(15.0)

            # 3) Megatron pipeline mode at DP=2 includes dp_world_size in the
            #    token budget so loss, loss metrics, and grads stay DP-invariant.
            pipe_actor, pipe_model = _make_single_turn_megatron_actor(
                base_weight,
                "token-mean",
                dynamic=False,
                mbs=1,
                use_valid_token_scale=True,
            )
            pipe_actor._get_num_microbatches = lambda b, fo: 4
            pipe_ctx = pipe_actor._build_microbatch_loss_context(
                None, num_microbatches=4, forward_only=False
            )
            assert pipe_ctx.global_valid_tokens == pytest.approx(40.0)
            micros = [
                {k: v[i : i + 1].clone() for k, v in local_batch.items()}
                for i in range(4)
            ]
            pipe_m = pipe_actor.run_forward_backward_iterator(
                _FakePipeIterator(micros), forward_only=False
            )
            pipe_grad = pipe_model.output_layer.weight.grad.detach().clone()
            dist.all_reduce(pipe_grad, op=dist.ReduceOp.SUM, group=dp_group)
            pipe_grad /= dist.get_world_size(dp_group)
            budget_ratio = 15.0 / (2.0 * 4.0 * 1.0 * pipe_actor.average_response_len)
            for key in ("actor/final_loss", "actor/policy_loss"):
                torch.testing.assert_close(
                    pipe_m[key], ref_metrics[key] * budget_ratio, atol=1e-5, rtol=1e-5
                )
            torch.testing.assert_close(
                pipe_m["actor/clip_fraction"],
                ref_metrics["actor/clip_fraction"],
                atol=1e-5,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                pipe_grad, ref_grad * budget_ratio, atol=1e-5, rtol=1e-5
            )

            # 4) MegatronCritic & MAMegatronCritic DP=2 parity: simultaneous
            #    CRITIC_EXPLAINED_VARIANCE_STAT_KEYS + TOKEN_WEIGHTED_METRIC_KEYS
            #    DP sum reduction under uneven local microbatches (3 vs 2 -> 3).
            init_vw = payload["init_vw"]
            st_critic_local = {
                k: v[shard].clone() for k, v in payload["st_critic_full"].items()
            }
            st_critic, st_cmodel = _make_megatron_critic(
                init_vw,
                multi_agent=False,
                dynamic=True,
                mbs=2,
                use_valid_token_scale=False,
                max_tokens_per_mbs=14,
            )
            st_cm = st_critic.run_forward_backward(st_critic_local, forward_only=False)
            assert st_critic.num_microbatches == 3
            st_cg = st_cmodel.weight.grad.detach().clone()
            dist.all_reduce(st_cg, op=dist.ReduceOp.SUM, group=dp_group)
            st_cg /= dist.get_world_size(dp_group)
            for key in (
                "critic/final_value_loss",
                "critic/value_loss",
                "critic/value_clip_ratio",
                "critic/explained_variance",
            ):
                torch.testing.assert_close(
                    st_cm[key], payload["st_critic_ref_m"][key], atol=1e-5, rtol=1e-5
                )
            torch.testing.assert_close(
                st_cg, payload["st_critic_ref_g"], atol=1e-5, rtol=1e-5
            )

            ma_critic_local = {
                k: (
                    [t.clone() for t in v[shard]]
                    if isinstance(v, list)
                    else v[shard].clone()
                )
                for k, v in payload["ma_critic_full"].items()
            }
            ma_critic, ma_cmodel = _make_megatron_critic(
                init_vw,
                multi_agent=True,
                dynamic=True,
                use_valid_token_scale=True,
                max_tokens_per_mbs=14,
                encoder_seq_length=10,
            )
            ma_cm = ma_critic.run_forward_backward(ma_critic_local, forward_only=False)
            assert ma_critic.num_microbatches == 3
            ma_cg = ma_cmodel.weight.grad.detach().clone()
            dist.all_reduce(ma_cg, op=dist.ReduceOp.SUM, group=dp_group)
            ma_cg /= dist.get_world_size(dp_group)
            for key in (
                "critic/final_value_loss",
                "critic/value_loss",
                "critic/value_clip_ratio",
                "critic/explained_variance",
            ):
                torch.testing.assert_close(
                    ma_cm[key], payload["ma_critic_ref_m"][key], atol=1e-5, rtol=1e-5
                )
            torch.testing.assert_close(
                ma_cg, payload["ma_critic_ref_g"], atol=1e-5, rtol=1e-5
            )

            # _apply_early_stop_imp_ratio weights actor/ratio by valid tokens across
            # DP ranks so an all-masked rank cannot dilute ratio below threshold.
            es_actor, _ = _make_single_turn_megatron_actor(
                base_weight, "token-mean", dynamic=False, mbs=1
            )
            es_actor.cfg.algorithm.early_stop_imp_ratio = 2.0
            es_actor.log_warning = lambda *args, **kwargs: None
            es_mask = (
                torch.ones(2, 5, dtype=torch.bool)
                if rank == 0
                else torch.zeros(2, 5, dtype=torch.bool)
            )
            es_ratio = torch.tensor(3.0 if rank == 0 else 0.0)
            out_loss = es_actor._apply_early_stop_imp_ratio(
                torch.tensor(1.5), {"actor/ratio": es_ratio}, es_mask
            )
            assert out_loss.item() == 0.0
            # Both ranks all-masked with NaN ratio must stay finite and un-zeroed.
            nan_loss = es_actor._apply_early_stop_imp_ratio(
                torch.tensor(1.5),
                {"actor/ratio": torch.tensor(float("nan"))},
                torch.zeros(2, 5, dtype=torch.bool),
            )
            assert nan_loss.item() == pytest.approx(1.5)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def test_megatron_dynamic_batch_cross_dp_rank_parity(tmp_path):
    pytest.importorskip("megatron.training")
    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    init_vw = torch.tensor([[0.3], [-0.5], [0.8]])
    attn_lens = [4, 7, 8, 10, 3, 4, 5, 6]
    resp_lens = [1, 2, 3, 5, 1, 1, 1, 1]
    # Rank 0 (rows 0..3): 11 valid tokens (3 clipped), locally 3 MBs at cap=14.
    # Rank 1 (rows 4..7): 4 valid tokens (0 clipped), locally 2 MBs -> synced to 3.
    full_batch = _build_single_turn_megatron_batch(
        base_weight,
        attn_lens=attn_lens,
        resp_lens=resp_lens,
        adv_vals=[1.0, -0.8, 0.5, -1.0, -0.6, 0.5, -0.4, 0.7],
        row_shifts=[-0.35, 0.35, 0.05, -0.10, 0.05, -0.05, 0.08, -0.08],
    )
    pred_vals = init_vw[full_batch["input_ids"][:, -6:-1], 0]
    val_offsets = torch.tensor(
        [[0.35], [0.35], [0.05], [-0.05], [0.02], [-0.04], [0.03], [-0.02]]
    )
    ret_offsets = torch.tensor(
        [[0.8], [-0.6], [0.4], [-0.9], [0.5], [-0.4], [0.6], [-0.3]]
    )
    st_critic_full = {
        "input_ids": full_batch["input_ids"],
        "attention_mask": full_batch["attention_mask"],
        "position_ids": full_batch["position_ids"],
        "response_mask": full_batch["response_mask"],
        "values": pred_vals - val_offsets,
        "returns": pred_vals + ret_offsets,
    }
    ma_critic_full = {
        "input_ids": [(torch.arange(a) + i) % 3 for i, a in enumerate(attn_lens)],
        "response_mask": [
            torch.cat(
                [torch.zeros(a - r, dtype=torch.bool), torch.ones(r, dtype=torch.bool)]
            )
            for a, r in zip(attn_lens, resp_lens)
        ],
        "prompt_lengths": torch.tensor([a - r for a, r in zip(attn_lens, resp_lens)]),
        "response_lengths": torch.tensor(resp_lens),
    }
    ma_critic_full["values"] = [
        torch.zeros(a) + (0.35 if i < 2 else 0.05) for i, a in enumerate(attn_lens)
    ]
    ma_critic_full["returns"] = [
        torch.full((a,), 0.8 if i % 2 == 0 else -0.6) for i, a in enumerate(attn_lens)
    ]

    with _megatron_single_rank_env(tmp_path, "mg_dp_ref_pg"):
        ref_actor, ref_model = _make_single_turn_megatron_actor(
            base_weight,
            "token-mean",
            dynamic=False,
            mbs=8,
            max_tokens_per_mbs=100,
        )
        ref_metrics = ref_actor.run_forward_backward(
            {k: v.clone() for k, v in full_batch.items()}, forward_only=False
        )
        ref_grad = ref_model.output_layer.weight.grad.detach().clone()

        st_critic, st_cmodel = _make_megatron_critic(
            init_vw,
            multi_agent=False,
            dynamic=False,
            mbs=8,
            max_tokens_per_mbs=100,
            num_microbatches_fn=lambda b, fo: 1,
        )
        st_critic_ref_m = st_critic.run_forward_backward(
            {k: v.clone() for k, v in st_critic_full.items()}, forward_only=False
        )
        st_critic_ref_g = st_cmodel.weight.grad.detach().clone()

        ma_critic, ma_cmodel = _make_megatron_critic(
            init_vw,
            multi_agent=True,
            dynamic=False,
            max_tokens_per_mbs=100,
            encoder_seq_length=10,
            num_microbatches_fn=lambda b, fo: 1,
        )
        ma_critic_ref_m = ma_critic.run_forward_backward(
            {
                k: ([t.clone() for t in v] if isinstance(v, list) else v.clone())
                for k, v in ma_critic_full.items()
            },
            forward_only=False,
        )
        ma_critic_ref_g = ma_cmodel.weight.grad.detach().clone()

    ref_path = str(tmp_path / "mg_dp_ref.pt")
    torch.save(
        {
            "base_weight": base_weight,
            "init_vw": init_vw,
            "full_batch": full_batch,
            "ref_metrics": ref_metrics,
            "ref_grad": ref_grad,
            "st_critic_full": st_critic_full,
            "st_critic_ref_m": st_critic_ref_m,
            "st_critic_ref_g": st_critic_ref_g,
            "ma_critic_full": ma_critic_full,
            "ma_critic_ref_m": ma_critic_ref_m,
            "ma_critic_ref_g": ma_critic_ref_g,
        },
        ref_path,
    )
    mp.spawn(
        _check_megatron_cross_dp_dynamic_batch_parity,
        args=(str(tmp_path / "mg_dp2"), ref_path),
        nprocs=2,
        join=True,
    )


def test_megatron_all_masked_microbatch_and_minibatch(tmp_path):
    pytest.importorskip("megatron.training")
    import math

    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    st_batch = _build_single_turn_megatron_batch(
        base_weight,
        attn_lens=[4, 6, 5, 6],
        resp_lens=[1, 2, 1, 1],
        adv_vals=[1.0, -0.8, 0.5, -0.5],
        row_shifts=[-0.35, 0.05, 0.0, 0.0],
        ref_shifts=[0.12, 0.06, 0.10, 0.08],
    )
    isolated_batch = {k: v.clone() for k, v in st_batch.items()}
    isolated_batch["response_mask"][2:] = False
    valid_only_batch = {k: v[:2].clone() for k, v in st_batch.items()}
    all_masked_batch = {k: v.clone() for k, v in st_batch.items()}
    all_masked_batch["response_mask"][:] = False

    with _megatron_single_rank_env(tmp_path, "mg_empty_pg"):
        # 1) Isolated all-masked MB1 matches valid-only MB0 with VTS + diagnostics.
        iso_actor, iso_model = _make_single_turn_megatron_actor(
            base_weight,
            "token-mean",
            dynamic=False,
            mbs=2,
            use_valid_token_scale=True,
            kl_beta=0.1,
            log_logprob_diagnostics=True,
        )
        ref_actor, ref_model = _make_single_turn_megatron_actor(
            base_weight,
            "token-mean",
            dynamic=False,
            mbs=2,
            use_valid_token_scale=True,
            kl_beta=0.1,
            log_logprob_diagnostics=True,
        )
        iso_m = iso_actor.run_forward_backward(isolated_batch, forward_only=False)
        ref_m = ref_actor.run_forward_backward(valid_only_batch, forward_only=False)
        assert iso_m["actor/logprob_finite_fraction"] == pytest.approx(1.0)
        for key in (
            "actor/final_loss",
            "actor/policy_loss",
            "actor/kl_loss",
            "actor/clip_fraction",
            "actor/approx_kl",
            "actor/logprob_delta_mean",
            "actor/logprob_delta_abs",
            "actor/logprob_new_mean",
            "actor/logprob_old_mean",
        ):
            torch.testing.assert_close(iso_m[key], ref_m[key], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            iso_model.output_layer.weight.grad,
            ref_model.output_layer.weight.grad,
            atol=1e-5,
            rtol=1e-5,
        )

        # 2) All-zero-token minibatch preserves actor/logprob_finite_fraction == 1.0.
        empty_actor, empty_model = _make_single_turn_megatron_actor(
            base_weight,
            "token-mean",
            dynamic=False,
            mbs=2,
            use_valid_token_scale=True,
            kl_beta=0.1,
            log_logprob_diagnostics=True,
        )
        empty_m = empty_actor.run_forward_backward(all_masked_batch, forward_only=False)
        assert empty_m["actor/logprob_finite_fraction"] == pytest.approx(1.0)
        assert empty_m["actor/final_loss"] == pytest.approx(0.0)
        assert torch.isfinite(empty_model.output_layer.weight.grad).all()
        assert empty_model.output_layer.weight.grad.abs().max().item() == 0.0

        # 3) All-zero-token minibatch on MegatronCritic returns finite 0 loss & NaN EV.
        init_vw = torch.tensor([[0.3], [-0.5], [0.8]])
        empty_critic_batch = {
            "input_ids": all_masked_batch["input_ids"],
            "attention_mask": all_masked_batch["attention_mask"],
            "position_ids": all_masked_batch["position_ids"],
            "response_mask": all_masked_batch["response_mask"],
            "values": torch.zeros(4, 5),
            "returns": torch.ones(4, 5),
        }
        critic, cmodel = _make_megatron_critic(
            init_vw,
            multi_agent=False,
            dynamic=False,
            mbs=2,
            use_valid_token_scale=True,
            max_tokens_per_mbs=20,
        )
        cm = critic.run_forward_backward(empty_critic_batch, forward_only=False)
        assert cm["critic/final_value_loss"] == pytest.approx(0.0)
        assert math.isnan(cm["critic/explained_variance"])
        assert torch.isfinite(cmodel.weight.grad).all()
        assert cmodel.weight.grad.abs().max().item() == 0.0


def _check_pp2_process_fwd_bwd_outputs(rank: int, init_file: str):
    from datetime import timedelta

    import torch.distributed as dist
    from megatron.core import parallel_state

    from rlinf.utils.metric_utils import (
        TOKEN_METRIC_WEIGHT_KEY,
        attach_token_weighted_metrics,
        compute_critic_explained_variance_stats,
    )
    from rlinf.workers.megatron_worker import MegatronWorker

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=2
        )
        worker = MegatronWorker.__new__(MegatronWorker)
        if parallel_state.is_pipeline_last_stage():
            # Last PP stage holds microbatches with uneven valid tokens [2, 7, 0]
            # plus a NaN metric on the all-masked MB2.
            mb0 = {
                "actor/final_loss": torch.tensor(0.9),
                "actor/clip_fraction": torch.tensor(1.0),
                "actor/behav_approx_kl": torch.tensor(0.5),
                **compute_critic_explained_variance_stats(
                    torch.tensor([1.0, 3.0]), torch.tensor([1.0, 2.0])
                ),
            }
            mb1 = {
                "actor/final_loss": torch.tensor(0.3),
                "actor/clip_fraction": torch.tensor(0.0),
                "actor/behav_approx_kl": torch.tensor(0.1),
                **compute_critic_explained_variance_stats(
                    torch.tensor([5.0, 7.0]), torch.tensor([5.0, 7.0])
                ),
            }
            mb2 = {
                "actor/final_loss": torch.tensor(0.0),
                "actor/clip_fraction": torch.tensor(0.0),
                "actor/behav_approx_kl": torch.tensor(float("nan")),
                **compute_critic_explained_variance_stats(
                    torch.tensor([0.0]),
                    torch.tensor([0.0]),
                    loss_mask=torch.tensor([False]),
                ),
            }
            attach_token_weighted_metrics(mb0, torch.ones(2, dtype=torch.bool))
            attach_token_weighted_metrics(mb1, torch.ones(7, dtype=torch.bool))
            attach_token_weighted_metrics(mb2, torch.zeros(3, dtype=torch.bool))
            forward_outputs = [mb0, mb1, mb2]
        else:
            # Non-last PP stage receives empty forward_outputs and must get the
            # finalized token-weighted metrics via broadcast_object_list.
            forward_outputs = []

        outputs = worker._process_fwd_bwd_outputs(forward_outputs, forward_only=False)
        assert TOKEN_METRIC_WEIGHT_KEY not in outputs
        assert outputs["actor/final_loss"] == pytest.approx(0.4, abs=1e-5)
        assert outputs["actor/clip_fraction"] == pytest.approx(2.0 / 9.0, abs=1e-5)
        assert outputs["actor/behav_approx_kl"] == pytest.approx(
            (2.0 * 0.5 + 7.0 * 0.1) / 9.0, abs=1e-5
        )
        assert outputs["critic/explained_variance"] == pytest.approx(
            1.0 - 0.75 / 20.0, abs=1e-5
        )
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def test_megatron_pp2_process_fwd_bwd_outputs_broadcasts_token_weighted_metrics(
    tmp_path,
):
    pytest.importorskip("megatron.training")
    mp.spawn(
        _check_pp2_process_fwd_bwd_outputs,
        args=(str(tmp_path / "mg_pp2"),),
        nprocs=2,
        join=True,
    )

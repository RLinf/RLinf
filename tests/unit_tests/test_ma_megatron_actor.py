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
    actor._mm_image_cache = {}
    actor._blob_client_pool = None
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
    actor._mm_image_cache = {}
    actor._blob_client_pool = None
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
        actor.transformer_config = SimpleNamespace(sequence_parallel=False)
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

    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronCheckpointTask,
        _CpuOffloadStaging,
    )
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
    actor._cpu_staging = _CpuOffloadStaging()
    actor._checkpoint_task = MegatronCheckpointTask()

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


def _clone_batch(batch: dict) -> dict:
    return {
        k: ([t.clone() for t in v] if isinstance(v, list) else v.clone())
        for k, v in batch.items()
    }


def _all_reduce_mean(tensor: torch.Tensor, group) -> torch.Tensor:
    out = tensor.detach().clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
    return out / dist.get_world_size(group)


def _assert_mg_parity(
    actual_m, expected_m, actual_g, expected_g, keys, *, scale: float = 1.0
):
    for key in keys:
        torch.testing.assert_close(
            actual_m[key], expected_m[key] * scale, atol=1e-5, rtol=1e-5
        )
    if actual_g is not None:
        torch.testing.assert_close(actual_g, expected_g * scale, atol=1e-5, rtol=1e-5)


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
        return torch.nn.functional.one_hot(input_ids, 3).float() @ self.weight


class _FakePipeIterator:
    def __init__(self, batches):
        self._batches, self._idx = batches, 0

    def prefetch_one_batch(self):
        return self._batches[0]

    def __iter__(self):
        return self

    def __next__(self):
        item = self._batches[self._idx]
        self._idx += 1
        return item


def _patch_megatron_local_fwd(
    mp_ctx, *, avg_dp: bool = True, set_last_rank: bool = True, cuda_to_cpu: bool = True
):
    from rlinf.workers import megatron_worker as mg_worker

    if cuda_to_cpu:
        mp_ctx.setattr(torch.Tensor, "cuda", lambda self, *a, **kw: self)
    mp_ctx.setattr(torch.cuda, "current_device", lambda: "cpu")
    mp_ctx.setattr(mg_worker, "clear_memory", lambda: None)
    mp_ctx.setattr(mg_worker, "get_forward_backward_func", lambda: _fake_fwd_bwd)
    if avg_dp:
        mp_ctx.setattr(
            mg_worker, "average_losses_across_data_parallel_group", lambda vals: vals[0]
        )
    if set_last_rank:
        mp_ctx.setattr(mg_worker, "get_last_rank", lambda: 0)


def _build_single_turn_megatron_batch(
    attn_lens: list[int],
    resp_lens: list[int],
    base_weight: torch.Tensor | None = None,
    adv_vals: list[float] | None = None,
    row_shifts: list[float] | None = None,
    ref_shifts: list[float] | None = None,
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
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "response_mask": response_mask,
    }
    if base_weight is None:
        return batch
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
            "advantages": response_mask[:, -5:].float()
            * torch.tensor(adv_vals)[:, None],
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
    batch: dict, logits_fn, temperature: float, row_shifts, ref_shifts=None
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


def _build_scaled_ma_megatron_batch(
    *,
    input_ids,
    prompt_lengths,
    response_lengths,
    is_end,
    rewards,
    adv_vals,
    logits_fn,
    temperature: float,
    row_shifts,
    ref_shifts,
):
    from rlinf.algorithms.loss_scales import agent_scale, group_scale, turn_scale

    raw = DynamicRolloutResult(
        num_sequence=len(input_ids),
        group_size=2,
        idx_to_traj=[0, 0, 1, 1],
        input_ids=input_ids,
        prompt_lengths=prompt_lengths,
        response_lengths=response_lengths,
        is_end=is_end,
        rewards=rewards,
    ).to_actor_batch()
    raw["extra:idx_to_sub_traj"] = torch.tensor([0, 0, 0, 1])
    raw["advantages"] = [m.float() * v for m, v in zip(raw["response_mask"], adv_vals)]
    raw["loss_scales"] = [m.float() for m in raw["response_mask"]]
    ctx = {
        "folding_scale": [],
        "enable_scale_of_group": False,
        "actor_global_batch_size": 2,
        "data_parallel_world_size": 1,
    }
    for fn in (group_scale, agent_scale, turn_scale):
        raw = fn(ctx, raw)
    for k in [k for k in raw if k == "idx_to_traj" or k.startswith("extra:")]:
        raw.pop(k)
    _seed_ragged_logprobs(
        raw, logits_fn, temperature, row_shifts, ref_shifts=ref_shifts
    )
    return raw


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


def _init_megatron_worker_common(
    worker,
    *,
    dynamic: bool,
    max_tokens_per_mbs: int,
    loss_agg_func,
    torch_platform,
    num_microbatches_fn,
):
    worker.transformer_config = SimpleNamespace(
        sequence_parallel=False, microbatch_group_size_per_vp_stage=1
    )
    worker.loss_agg_func = loss_agg_func
    worker.torch_platform = torch_platform
    worker.use_profiler = False
    worker.max_tokens_per_mbs = max_tokens_per_mbs
    worker.enable_dynamic_batch_size = dynamic
    worker.log_debug = lambda *a, **kw: None
    worker._get_num_microbatches = num_microbatches_fn
    worker.make_data_iterator_list = lambda it: it


def _make_megatron_actor(
    *,
    multi_agent: bool,
    dynamic: bool,
    agg_name: str = "token-mean",
    norm_constant: float | None = None,
    mbs: int = 1,
    encoder_seq_length: int = 24,
    max_tokens_per_mbs: int = 12,
    use_valid_token_scale: bool = False,
    loss_scales: list[str] | None = None,
    pack_traj: bool = True,
    calculate_entropy: bool = True,
    kl_beta: float = 0.1,
    log_logprob_diagnostics: bool = False,
    base_weight: torch.Tensor | None = None,
    model=None,
    torch_platform="cpu",
):
    from rlinf.algorithms.registry import get_loss_scales
    from rlinf.utils.utils import get_loss_agg_func
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    cls = MAMegatronActor if multi_agent else MegatronActor
    actor = cls.__new__(cls)
    scales = list(loss_scales or ())
    actor.cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning"},
            "actor": (
                {
                    "micro_batch_size": mbs,
                    "pack_traj": pack_traj,
                    "model": {"encoder_seq_length": encoder_seq_length},
                }
                if multi_agent
                else {"micro_batch_size": mbs}
            ),
            "algorithm": {
                "sampling_params": {"temperature": 0.8},
                "loss_type": "actor",
                "loss_agg_func": agg_name,
                "entropy_bonus": 0.03 if calculate_entropy else 0.0,
                "use_valid_token_scale": use_valid_token_scale,
                "early_stop_imp_ratio": None,
                "loss_scales": scales,
                "log_logprob_diagnostics": log_logprob_diagnostics,
            },
        }
    )
    actor.role_cfg = actor.cfg.actor
    if multi_agent:
        actor.pack_traj = pack_traj
        actor.loss_scale_fns = get_loss_scales(scales)
        actor.tokenizer = SimpleNamespace(eos_token_id=0)
    else:
        actor.response_len = actor.average_response_len = 5
        actor.encoder_seq_length, actor.variable_seq_lengths = 10, True
    actor.trains_mtp = False
    actor.clip_ratio_c = 3.0
    actor.clip_ratio_low = actor.clip_ratio_high = 0.2
    actor.lm_head_chunk_size = 0
    actor.calculate_entropy = actor.calculate_entropy_loss = calculate_entropy
    actor.kl_beta, actor.kl_penalty_type = kl_beta, "low_var_kl"
    agg_cfg = (
        {"loss_agg_norm_constant": norm_constant} if norm_constant is not None else None
    )
    plat = (
        SimpleNamespace(current_device=lambda: "cpu")
        if torch_platform == "cpu"
        else torch_platform
    )
    _init_megatron_worker_common(
        actor,
        dynamic=dynamic,
        max_tokens_per_mbs=max_tokens_per_mbs,
        loss_agg_func=get_loss_agg_func(agg_name, algorithm_cfg=agg_cfg),
        torch_platform=plat,
        num_microbatches_fn=lambda b, fo: len(b["input_ids"]) // mbs,
    )
    if model is not None:
        actor.model = [model]
    elif base_weight is not None:
        model = _DecoderStage(chunked=False)
        with torch.no_grad():
            model.output_layer.weight.copy_(base_weight)
        actor.model = [model]
        return actor, model
    return actor


def _make_ma_megatron_actor(**kw):
    return _make_megatron_actor(multi_agent=True, **kw)


def _make_single_turn_megatron_actor(
    base_weight: torch.Tensor,
    agg_name: str,
    dynamic: bool,
    mbs: int,
    **kw,
):
    kw.setdefault("max_tokens_per_mbs", 18)
    kw.setdefault("calculate_entropy", False)
    kw.setdefault("kl_beta", 0.0)
    return _make_megatron_actor(
        multi_agent=False,
        dynamic=dynamic,
        agg_name=agg_name,
        mbs=mbs,
        base_weight=base_weight,
        **kw,
    )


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
    critic.cfg = OmegaConf.create(
        {
            "runner": {"task_type": "reasoning"},
            "critic": (
                {"model": {"encoder_seq_length": encoder_seq_length}}
                if multi_agent
                else {"micro_batch_size": mbs}
            ),
            "algorithm": {
                "loss_agg_func": agg_name,
                "use_valid_token_scale": use_valid_token_scale,
                "value_cliprange": 0.2,
            },
        }
    )
    critic.role_cfg, critic.value_clip = critic.cfg.critic, 0.2
    if multi_agent:
        critic.torch_device_type = "cpu"
    else:
        critic.response_len = 5
    _init_megatron_worker_common(
        critic,
        dynamic=dynamic,
        max_tokens_per_mbs=max_tokens_per_mbs,
        loss_agg_func=get_loss_agg_func(agg_name),
        torch_platform=SimpleNamespace(current_device=lambda: "cpu"),
        num_microbatches_fn=num_microbatches_fn
        or (
            (lambda b, fo: len(b["input_ids"]))
            if multi_agent
            else (lambda b, fo: len(b["input_ids"]) // mbs)
        ),
    )
    model = _ValueStage(init_vw)
    critic.model = [model]
    return critic, model


def _run_ma_decoder(actor, base_weight: torch.Tensor, batch: dict, *, dynamic: bool):
    model = _DecoderStage(chunked=False)
    with torch.no_grad():
        model.output_layer.weight.copy_(base_weight)
    actor.model = [model]
    actor.enable_dynamic_batch_size = dynamic
    metrics = actor.run_forward_backward(_clone_batch(batch), forward_only=False)
    return (
        metrics,
        model.output_layer.weight.grad.detach().clone(),
        actor.num_microbatches,
    )


@contextmanager
def _megatron_single_rank_env(tmp_path, name: str):
    from megatron.core import parallel_state

    with pytest.MonkeyPatch.context() as env_mp:
        dist.init_process_group(
            "gloo", init_method=(tmp_path / name).as_uri(), rank=0, world_size=1
        )
        try:
            for attr in (
                "_TENSOR_MODEL_PARALLEL_GROUP",
                "_DATA_PARALLEL_GROUP",
                "_CONTEXT_PARALLEL_GROUP",
            ):
                env_mp.setattr(parallel_state, attr, dist.group.WORLD)
            _patch_megatron_local_fwd(env_mp)
            yield env_mp
        finally:
            dist.destroy_process_group()


def _default_st_megatron_case():
    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    st_batch = _build_single_turn_megatron_batch(
        [4, 6, 7, 10],
        [1, 1, 2, 5],
        base_weight,
        [1.0, -0.8, 0.5, -1.0],
        [-0.35, 0.35, 0.05, -0.10],
        ref_shifts=[0.12, 0.06, 0.10, 0.08],
    )
    return base_weight, st_batch


@pytest.mark.parametrize(
    "aggregation",
    [
        "token-mean",
        "seq-mean-token-mean",
        "seq-mean-token-sum",
        "seq-mean-token-sum-norm",
    ],
)
def test_ma_megatron_dynamic_batch_loss_matches_mbs1(tmp_path, aggregation):
    pytest.importorskip("megatron.training")
    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    # 1 zero-mask dummy + 3 real rows pack into 2 uneven MBs ([10], [1, 4, 7]).
    raw = _build_scaled_ma_megatron_batch(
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
        adv_vals=[0.0, 0.9, -0.6, -0.6],
        logits_fn=lambda ids: base_weight.T[ids],
        temperature=0.8,
        row_shifts=[0.0, -0.35, 0.04, -0.12],
        ref_shifts=[0.0, 0.12, 0.06, 0.15],
    )
    with _megatron_single_rank_env(tmp_path, "ma_dyn_pg"):
        actor = _make_ma_megatron_actor(
            dynamic=False,
            agg_name=aggregation,
            norm_constant=12.0,
            encoder_seq_length=12,
            max_tokens_per_mbs=14,
            loss_scales=["group_level", "agent_level", "turn_level"],
        )
        mbs2_actor = _make_ma_megatron_actor(
            dynamic=False,
            mbs=2,
            agg_name=aggregation,
            norm_constant=12.0,
            encoder_seq_length=12,
            max_tokens_per_mbs=14,
            loss_scales=["group_level", "agent_level", "turn_level"],
        )
        ref_m, ref_g, ref_mbs = _run_ma_decoder(actor, base_weight, raw, dynamic=False)
        mbs2_m, mbs2_g, mbs2_mbs = _run_ma_decoder(
            mbs2_actor, base_weight, raw, dynamic=False
        )
        dyn_m, dyn_g, dyn_mbs = _run_ma_decoder(actor, base_weight, raw, dynamic=True)
        assert ref_mbs == 4 and mbs2_mbs == 2 and dyn_mbs == 2
        assert dyn_m["actor/clip_fraction"] == pytest.approx(2.0 / 15.0, abs=1e-5)
        keys = (*_MG_ACTOR_METRIC_KEYS, "actor/ratio_abs")
        _assert_mg_parity(mbs2_m, ref_m, mbs2_g, ref_g, keys)
        _assert_mg_parity(dyn_m, ref_m, dyn_g, ref_g, keys)


def test_ma_megatron_pack_traj_and_valid_token_scale_modes(tmp_path):
    pytest.importorskip("megatron.training")
    from rlinf.algorithms.registry import get_loss_scales

    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    folded = _build_folded_ma_megatron_batch(base_weight, 0.8)
    packed = DynamicRolloutResult.pack_traj_batch(
        {"folding_scale": [], "enable_scale_of_group": False}, folded
    )
    for k in [k for k in packed if k == "idx_to_traj" or k.startswith("extra:")]:
        packed.pop(k)
    assert len(packed["input_ids"]) == 2  # 8 active tokens (+1.0) vs 2 tokens (-0.8)

    with _megatron_single_rank_env(tmp_path, "ma_modes_pg") as env_mp:
        actor = _make_ma_megatron_actor(
            dynamic=False,
            encoder_seq_length=14,
            max_tokens_per_mbs=20,
            calculate_entropy=False,
            kl_beta=0.0,
        )
        # 1) _preserve_row_mean branch matrix (incl. critic: null).
        assert actor._preserve_row_mean() is True
        actor.cfg.critic = OmegaConf.create({"use_critic_model": True})
        assert actor._preserve_row_mean() is False
        actor.loss_scale_fns = get_loss_scales(["group_level"])
        assert actor._preserve_row_mean() is True
        actor.loss_scale_fns = []
        orig_cfg = actor.cfg
        actor.cfg = OmegaConf.create({"critic": None, "algorithm": {}, "actor": {}})
        assert actor._preserve_row_mean() is True
        actor.pack_traj = False
        assert actor._preserve_row_mean() is False
        actor.cfg, actor.pack_traj = orig_cfg, True
        actor.cfg.critic.use_critic_model = False

        # 2) pack_traj=True, empty loss_scales, VTS=False matches mbs=1 via packed_row_sum.
        ref_p, ref_pg, _ = _run_ma_decoder(actor, base_weight, packed, dynamic=False)
        dyn_p, dyn_pg, p_mbs = _run_ma_decoder(actor, base_weight, packed, dynamic=True)
        assert p_mbs == 1
        _assert_mg_parity(dyn_p, ref_p, dyn_pg, ref_pg, ("actor/final_loss",))

        # 3) VTS=True switches to token_mean, matches mbs=1 VTS, diverges from row-mean.
        uniform = _clone_batch(packed)
        uniform["loss_scales"] = [m.float() for m in uniform["response_mask"]]
        seen_modes = []
        orig_get_fwd = actor.get_forward_step_func

        def _capture(loss_ctx=None):
            seen_modes.append(loss_ctx.mode if loss_ctx is not None else None)
            return orig_get_fwd(loss_ctx)

        env_mp.setattr(actor, "get_forward_step_func", _capture)
        actor.cfg.algorithm.use_valid_token_scale = True
        ref_v, ref_vg, _ = _run_ma_decoder(actor, base_weight, uniform, dynamic=False)
        seen_modes.clear()
        dyn_v, dyn_vg, _ = _run_ma_decoder(actor, base_weight, uniform, dynamic=True)
        actor.cfg.algorithm.use_valid_token_scale = False
        row_v, _, _ = _run_ma_decoder(actor, base_weight, uniform, dynamic=True)

        assert seen_modes == ["token_mean", "packed_row_sum"]
        assert dyn_v["actor/clip_fraction"] == pytest.approx(2.0 / 10.0, abs=1e-5)
        vts_keys = (
            "actor/final_loss",
            "actor/policy_loss",
            "actor/policy_loss_abs",
            "actor/ratio",
            "actor/approx_kl",
            "actor/clip_fraction",
        )
        _assert_mg_parity(dyn_v, ref_v, dyn_vg, ref_vg, vts_keys)
        assert abs(dyn_v["actor/final_loss"] - row_v["actor/final_loss"]) > 1e-2


def _check_cp2_dynamic_batch_parity(rank: int, init_file: str):
    from megatron.core import ModelParallelConfig, parallel_state
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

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
        base_embed, base_head = torch.randn(8, 4), torch.randn(8, 4)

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
                out, _ = self.output_layer(self.embed[input_ids.T])
                return out.transpose(0, 1).contiguous()

        raw = _build_scaled_ma_megatron_batch(
            input_ids=[(torch.arange(n) % 7 + 1).tolist() for n in (4, 8, 12, 20)],
            prompt_lengths=[2, 4, 4, 6],
            response_lengths=[2, 4, 8, 14],
            is_end=[False, True, False, True],
            rewards=[1.0, 1.0, 0.0, 0.0],
            adv_vals=[0.9, 0.9, -0.6, -0.6],
            logits_fn=lambda ids: base_embed[ids] @ base_head.T,
            temperature=0.8,
            row_shifts=(-0.35, 0.05, 0.04, -0.12),
            ref_shifts=(0.12, 0.08, 0.06, 0.15),
        )

        with pytest.MonkeyPatch.context() as mp_ctx:
            _patch_megatron_local_fwd(mp_ctx, cuda_to_cpu=False)
            cp_group = parallel_state.get_context_parallel_group()

            def _run(dynamic: bool):
                model = _CPStage()
                actor = _make_ma_megatron_actor(
                    dynamic=dynamic,
                    loss_scales=["group_level", "agent_level", "turn_level"],
                    model=model,
                )
                metrics = actor.run_forward_backward(
                    _clone_batch(raw), forward_only=False
                )
                return (
                    metrics,
                    _all_reduce_mean(model.embed.grad, cp_group),
                    _all_reduce_mean(model.output_layer.weight.grad, cp_group),
                    actor.num_microbatches,
                )

            ref_m, ref_eg, ref_hg, ref_mbs = _run(False)
            dyn_m, dyn_eg, dyn_hg, dyn_mbs = _run(True)
            assert ref_mbs == 4 and dyn_mbs == 2
            assert dyn_m["actor/clip_fraction"] == pytest.approx(2.0 / 28.0, abs=1e-5)
            cp_keys = tuple(
                k for k in _MG_ACTOR_METRIC_KEYS if k != "actor/policy_loss_abs"
            )
            _assert_mg_parity(dyn_m, ref_m, dyn_eg, ref_eg, cp_keys)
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
    base_weight, st_batch = _default_st_megatron_case()

    def _run(
        dynamic: bool,
        mbs: int,
        *,
        batch_data: dict = st_batch,
        max_tokens_per_mbs: int = 18,
    ):
        actor, model = _make_single_turn_megatron_actor(
            base_weight,
            agg_name,
            dynamic,
            mbs,
            max_tokens_per_mbs=max_tokens_per_mbs,
            use_valid_token_scale=use_valid_token_scale,
            calculate_entropy=True,
            kl_beta=0.1,
        )
        m = actor.run_forward_backward(_clone_batch(batch_data), forward_only=False)
        return m, model.output_layer.weight.grad, actor.num_microbatches

    with _megatron_single_rank_env(tmp_path, "st_actor_pg"):
        # Static mbs=1 matches dynamic batching across all aggregators (orthogonal).
        ref_m, ref_g, _ = _run(False, 1)
        dyn_m, dyn_g, dyn_mbs_cnt = _run(True, dyn_mbs)
        assert dyn_mbs_cnt == 2
        assert dyn_m["actor/clip_fraction"] == pytest.approx(2.0 / 9.0, abs=1e-5)
        _assert_mg_parity(dyn_m, ref_m, dyn_g, ref_g, _MG_ACTOR_METRIC_KEYS)
        if agg_name == "token-mean" and dyn_mbs == 1 and not use_valid_token_scale:
            full_m, full_g, _ = _run(False, 4)
            _assert_mg_parity(ref_m, full_m, ref_g, full_g, _MG_ACTOR_METRIC_KEYS)
            # Single-DP dynamic batch packing into 1 MB must stay token-mean.
            dyn1_m, dyn1_g, dyn1_cnt = _run(True, 1, max_tokens_per_mbs=100)
            assert dyn1_cnt == 1
            _assert_mg_parity(dyn1_m, full_m, dyn1_g, full_g, _MG_ACTOR_METRIC_KEYS)
        if agg_name == "seq-mean-token-mean":
            # Static mbs=2 with a padded empty row must match static mbs=1.
            padded_batch = _clone_batch(st_batch)
            padded_batch["response_mask"][3] = False
            pad_ref_m, pad_ref_g, _ = _run(False, 1, batch_data=padded_batch)
            pad_mbs2_m, pad_mbs2_g, pad_mbs2_cnt = _run(
                False, 2, batch_data=padded_batch
            )
            assert pad_mbs2_cnt == 2
            _assert_mg_parity(
                pad_mbs2_m, pad_ref_m, pad_mbs2_g, pad_ref_g, _MG_ACTOR_METRIC_KEYS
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
    batch = _build_single_turn_megatron_batch([4, 6, 7, 10], [1, 1, 2, 5])
    pred = init_vw[batch["input_ids"][:, -6:-1], 0]
    batch["values"] = pred - torch.tensor([[0.35], [0.35], [0.05], [-0.05]])
    batch["returns"] = pred + torch.tensor([[0.8], [-0.6], [0.4], [-0.9]])

    def _run(dynamic: bool, mbs: int):
        critic, model = _make_megatron_critic(
            init_vw,
            agg_name=agg_name,
            dynamic=dynamic,
            mbs=mbs,
            use_valid_token_scale=use_valid_token_scale,
        )
        m = critic.run_forward_backward(_clone_batch(batch), forward_only=False)
        return m, model.weight.grad.detach().clone(), critic.num_microbatches

    with _megatron_single_rank_env(tmp_path, "st_critic_pg"):
        ref_m, ref_g, _ = _run(False, 1)
        dyn_m, dyn_g, dyn_mbs_cnt = _run(True, dyn_mbs)
        assert dyn_mbs_cnt == 2
        assert dyn_m["critic/value_clip_ratio"] == pytest.approx(2.0 / 9.0, abs=1e-5)
        _assert_mg_parity(dyn_m, ref_m, dyn_g, ref_g, _MG_CRITIC_METRIC_KEYS)
        if agg_name == "token-mean" and dyn_mbs == 1 and not use_valid_token_scale:
            full_m, full_g, _ = _run(False, 4)
            _assert_mg_parity(ref_m, full_m, ref_g, full_g, _MG_CRITIC_METRIC_KEYS)


@pytest.mark.parametrize(
    ("agg_name", "use_valid_token_scale"),
    [("seq-mean-token-mean", False), ("token-mean", False), ("token-mean", True)],
)
def test_ma_megatron_critic_dynamic_batch(tmp_path, agg_name, use_valid_token_scale):
    pytest.importorskip("megatron.training")
    init_vw = torch.tensor([[0.3], [-0.5], [0.8]])
    specs = (
        ([0, 1, 2], [0, 1, 0], 0.0, 1.0, 1, 2),
        ([1, 2, 0, 1], [0, 1, 1, 0], 0.1, -0.5, 1, 3),
        ([2, 0, 1, 2, 0, 1], [0, 0, 1, 1, 1, 1], -0.2, 0.4, 2, 4),
        ([0, 2, 1, 0, 2, 1, 0, 2], [0, 0, 1, 1, 1, 1, 1, 1], 0.2, -0.8, 2, 6),
    )
    critic_batch = {
        "input_ids": [torch.tensor(ids) for ids, *_ in specs],
        "response_mask": [torch.tensor(m, dtype=torch.bool) for _, m, *_ in specs],
        "values": [torch.full((len(ids),), v) for ids, _, v, *_ in specs],
        "returns": [torch.full((len(ids),), r) for ids, _, _, r, *_ in specs],
        "prompt_lengths": torch.tensor([p for *_, p, _ in specs]),
        "response_lengths": torch.tensor([r for *_, r in specs]),
    }

    def _run(dynamic: bool, ref_full: bool = False):
        critic, model = _make_megatron_critic(
            init_vw,
            multi_agent=True,
            agg_name=agg_name,
            dynamic=dynamic,
            use_valid_token_scale=use_valid_token_scale,
            max_tokens_per_mbs=13,
            encoder_seq_length=8,
            num_microbatches_fn=(lambda b, fo: 1) if ref_full else None,
        )
        m = critic.run_forward_backward(_clone_batch(critic_batch), forward_only=False)
        return m, model.weight.grad.detach().clone(), critic.num_microbatches

    with _megatron_single_rank_env(tmp_path, "ma_critic_pg"):
        ref_m, ref_g, _ = _run(False)
        dyn_m, dyn_g, dyn_mbs = _run(True)
        assert dyn_mbs == 2 and 0.0 < dyn_m["critic/value_clip_ratio"] < 1.0
        _assert_mg_parity(dyn_m, ref_m, dyn_g, ref_g, _MG_CRITIC_METRIC_KEYS)
        if agg_name == "token-mean" and not use_valid_token_scale:
            full_m, full_g, _ = _run(False, ref_full=True)
            _assert_mg_parity(ref_m, full_m, ref_g, full_g, _MG_CRITIC_METRIC_KEYS)


def test_ma_megatron_run_training_pack_traj_valid_token_scale_reset(tmp_path):
    pytest.importorskip("megatron.training")
    from contextlib import nullcontext

    from rlinf.workers.actor import ma_megatron_actor_worker as ma_mg_mod

    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    folded = _build_folded_ma_megatron_batch(base_weight, 0.8)
    folded.pop("loss_scales")

    with _megatron_single_rank_env(tmp_path, "ma_rt_pg") as env_mp:
        env_mp.setattr(ma_mg_mod, "configure_batch_sizes", lambda **kw: None)

        def _run(
            pack_traj: bool,
            loss_scales: list[str],
            *,
            use_vts: bool = True,
            critic_cfg: dict | None = None,
        ):
            actor, model = _make_ma_megatron_actor(
                dynamic=True,
                encoder_seq_length=14,
                max_tokens_per_mbs=20,
                use_valid_token_scale=use_vts,
                loss_scales=loss_scales,
                pack_traj=pack_traj,
                calculate_entropy=False,
                kl_beta=0.0,
                base_weight=base_weight,
            )
            actor.cfg.data = OmegaConf.create({"rollout_batch_size": 1})
            actor.cfg.critic = (
                None if critic_cfg is None else OmegaConf.create(critic_cfg)
            )
            actor.cfg.actor.seed = 0
            actor.cfg.algorithm.update(
                {
                    "group_size": 2,
                    "n_minibatches": 1,
                    "normalize_advantages": False,
                    "shuffle_rollout": False,
                }
            )
            actor.num_train_steps = 1
            actor.worker_timer = lambda *a, **kw: nullcontext()

            def _noop(*a, **kw):
                return None

            for attr in (
                "_load_weight_and_optimizer",
                "_training_setup",
                "_gather_weights_among_dp",
                "get_rollout_metrics_group",
            ):
                setattr(actor, attr, _noop)
            actor._pad_ragged_rows = lambda b: b
            actor.get_step_batch = lambda ch: (copy.deepcopy(folded), [])
            seen_scales = []
            env_mp.setattr(
                ma_mg_mod, "get_num_microbatches", lambda: 2 if pack_traj else 3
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

        unpacked_m, unpacked_g, _ = _run(False, [], critic_cfg=None)
        packed_m, packed_g, packed_scales = _run(
            True, [], critic_cfg={"use_critic_model": False}
        )
        assert len(packed_scales) == 2
        _assert_mg_parity(
            packed_m, unpacked_m, packed_g, unpacked_g, ("actor/final_loss",)
        )
        with pytest.raises(ValueError, match="loss_scales"):
            _run(True, ["group_level"], critic_cfg={"use_critic_model": False})
        with pytest.raises(ValueError, match="use_critic_model"):
            _run(
                False,
                ["group_level"],
                use_vts=False,
                critic_cfg={"use_critic_model": True},
            )


def test_megatron_pipeline_iterator_uses_loss_ctx(tmp_path):
    pytest.importorskip("megatron.training")
    base_weight, st_batch = _default_st_megatron_case()
    micros = [{k: v[i : i + 1].clone() for k, v in st_batch.items()} for i in range(4)]
    pipe_keys = tuple(k for k in _MG_ACTOR_METRIC_KEYS if k != "actor/policy_loss_abs")

    def _run(
        mbs: int, *, agg: str = "token-mean", vts: bool = False, pipe: bool = False
    ):
        actor, model = _make_single_turn_megatron_actor(
            base_weight,
            agg,
            False,
            mbs,
            use_valid_token_scale=vts,
            calculate_entropy=True,
            kl_beta=0.1,
        )
        if pipe:
            actor._get_num_microbatches = lambda b, fo: 4
            m = actor.run_forward_backward_iterator(
                _FakePipeIterator(copy.deepcopy(micros)), False
            )
        else:
            m = actor.run_forward_backward(_clone_batch(st_batch), False)
        return m, model.output_layer.weight.grad, actor.average_response_len

    with _megatron_single_rank_env(tmp_path, "mg_pipe_pg"):
        # 1) VTS=False pipeline uses passthrough (matching mbs=1 seq-mean-token-mean).
        ref_m, ref_g, _ = _run(1, agg="seq-mean-token-mean")
        pipe_m, pipe_g, _ = _run(1, pipe=True)
        assert pipe_m["actor/clip_fraction"] == pytest.approx(2.0 / 9.0, abs=1e-5)
        _assert_mg_parity(pipe_m, ref_m, pipe_g, ref_g, pipe_keys)

        # 2) VTS=True: scales by mask.sum() / (avg_resp_len * mbs) vs full-batch token-mean.
        full_m, full_g, _ = _run(4)
        vts_m, vts_g, avg_resp = _run(1, vts=True, pipe=True)
        _assert_mg_parity(
            vts_m,
            full_m,
            vts_g,
            full_g,
            (
                "actor/final_loss",
                "actor/policy_loss",
                "actor/kl_loss",
                "actor/entropy_loss",
            ),
            scale=9.0 / (4.0 * avg_resp),
        )
        torch.testing.assert_close(
            vts_m["actor/clip_fraction"],
            full_m["actor/clip_fraction"],
            atol=1e-5,
            rtol=1e-5,
        )


def _check_megatron_cross_dp_dynamic_batch_parity(
    rank: int, init_file: str, ref_path: str
):
    from megatron.core import parallel_state

    payload = torch.load(ref_path, weights_only=False)
    base_weight = payload["base_weight"]
    ref_m, ref_g = payload["ref_metrics"], payload["ref_grad"]
    shard = slice(0, 4) if rank == 0 else slice(4, 8)
    local_batch = {k: v[shard].clone() for k, v in payload["full_batch"].items()}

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
            _patch_megatron_local_fwd(mp_ctx, avg_dp=False, set_last_rank=False)
            dp_group = parallel_state.get_data_parallel_group()

            # 1) MegatronActor DP=2 uneven local MB counts (3 vs 2 -> synced to 3).
            actor_keys = (
                "actor/final_loss",
                "actor/policy_loss",
                "actor/ratio",
                "actor/approx_kl",
                "actor/clip_fraction",
            )
            for use_vts in (False, True):
                actor, model = _make_single_turn_megatron_actor(
                    base_weight,
                    "token-mean",
                    True,
                    2,
                    use_valid_token_scale=use_vts,
                    max_tokens_per_mbs=14,
                )
                metrics = actor.run_forward_backward(
                    _clone_batch(local_batch), forward_only=False
                )
                assert actor.num_microbatches == 3
                assert metrics["actor/clip_fraction"] == pytest.approx(
                    3.0 / 15.0, abs=1e-5
                )
                _assert_mg_parity(
                    metrics,
                    ref_m,
                    _all_reduce_mean(model.output_layer.weight.grad, dp_group),
                    ref_g,
                    actor_keys,
                )

            # 2) Stateless MAMegatronActor token reduction across DP=2 (NO_ACCEL).
            ma_actor = _make_ma_megatron_actor(
                dynamic=True,
                use_valid_token_scale=True,
                loss_scales=[],
                pack_traj=False,
                torch_platform=None,
            )
            ragged_masks = [row[-5:] for row in local_batch["response_mask"]]
            ma_ctx = ma_actor._build_microbatch_loss_context(
                {"input_ids": ragged_masks, "response_mask": ragged_masks}, 3, False
            )
            assert ma_ctx.mode == "token_mean"
            assert ma_ctx.global_valid_tokens.device.type == "cpu"
            assert ma_ctx.global_valid_tokens.item() == pytest.approx(15.0)

            # 3) Megatron pipeline mode at DP=2 includes dp_world_size in budget (40.0).
            pipe_actor, pipe_model = _make_single_turn_megatron_actor(
                base_weight, "token-mean", False, 1, use_valid_token_scale=True
            )
            pipe_actor._get_num_microbatches = lambda b, fo: 4
            assert pipe_actor._build_microbatch_loss_context(
                None, 4, False
            ).global_valid_tokens == pytest.approx(40.0)
            micros = [
                {k: v[i : i + 1].clone() for k, v in local_batch.items()}
                for i in range(4)
            ]
            pipe_m = pipe_actor.run_forward_backward_iterator(
                _FakePipeIterator(micros), forward_only=False
            )
            _assert_mg_parity(
                pipe_m,
                ref_m,
                _all_reduce_mean(pipe_model.output_layer.weight.grad, dp_group),
                ref_g,
                ("actor/final_loss", "actor/policy_loss"),
                scale=15.0 / 40.0,
            )
            torch.testing.assert_close(
                pipe_m["actor/clip_fraction"],
                ref_m["actor/clip_fraction"],
                atol=1e-5,
                rtol=1e-5,
            )

            # 4) MAMegatronCritic DP=2 parity: simultaneous EV stats + token-weighted
            #    metrics DP sum reduction over ragged dynamic microbatches (3 vs 2 -> 3).
            ma_critic_local = _clone_batch(
                {k: v[shard] for k, v in payload["ma_critic_full"].items()}
            )
            critic, cmodel = _make_megatron_critic(
                payload["init_vw"],
                multi_agent=True,
                dynamic=True,
                use_valid_token_scale=True,
                max_tokens_per_mbs=14,
                encoder_seq_length=10,
            )
            cm = critic.run_forward_backward(ma_critic_local, forward_only=False)
            assert critic.num_microbatches == 3
            _assert_mg_parity(
                cm,
                payload["ma_critic_ref_m"],
                _all_reduce_mean(cmodel.weight.grad, dp_group),
                payload["ma_critic_ref_g"],
                _MG_CRITIC_METRIC_KEYS,
            )

            # 5) _apply_early_stop_imp_ratio weights actor/ratio by valid tokens across DP.
            es_actor, _ = _make_single_turn_megatron_actor(
                base_weight, "token-mean", False, 1
            )
            es_actor.cfg.algorithm.early_stop_imp_ratio = 2.0
            es_actor.log_warning = lambda *a, **kw: None
            es_mask = (
                torch.ones(2, 5, dtype=torch.bool)
                if rank == 0
                else torch.zeros(2, 5, dtype=torch.bool)
            )
            assert (
                es_actor._apply_early_stop_imp_ratio(
                    torch.tensor(1.5),
                    {"actor/ratio": torch.tensor(3.0 if rank == 0 else 0.0)},
                    es_mask,
                ).item()
                == 0.0
            )
            assert es_actor._apply_early_stop_imp_ratio(
                torch.tensor(1.5),
                {"actor/ratio": torch.tensor(float("nan"))},
                torch.zeros(2, 5, dtype=torch.bool),
            ).item() == pytest.approx(1.5)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


def test_megatron_dynamic_batch_cross_dp_rank_parity(tmp_path):
    pytest.importorskip("megatron.training")
    base_weight = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    init_vw = torch.tensor([[0.3], [-0.5], [0.8]])
    attn_lens = [4, 7, 8, 10, 3, 4, 5, 6]
    resp_lens = [1, 2, 3, 5, 1, 1, 1, 1]
    full_batch = _build_single_turn_megatron_batch(
        attn_lens,
        resp_lens,
        base_weight,
        [1.0, -0.8, 0.5, -1.0, -0.6, 0.5, -0.4, 0.7],
        [-0.35, 0.35, 0.05, -0.10, 0.05, -0.05, 0.08, -0.08],
    )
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
        "values": [
            torch.full((a,), 0.35 if i < 2 else 0.05) for i, a in enumerate(attn_lens)
        ],
        "returns": [
            torch.full((a,), 0.8 if i % 2 == 0 else -0.6)
            for i, a in enumerate(attn_lens)
        ],
    }

    with _megatron_single_rank_env(tmp_path, "mg_dp_ref_pg"):
        ref_actor, ref_model = _make_single_turn_megatron_actor(
            base_weight, "token-mean", False, 8, max_tokens_per_mbs=100
        )
        ref_metrics = ref_actor.run_forward_backward(
            _clone_batch(full_batch), forward_only=False
        )
        ref_grad = ref_model.output_layer.weight.grad.detach().clone()

        ma_critic, ma_cmodel = _make_megatron_critic(
            init_vw,
            multi_agent=True,
            dynamic=False,
            max_tokens_per_mbs=100,
            encoder_seq_length=10,
            num_microbatches_fn=lambda b, fo: 1,
        )
        ma_critic_ref_m = ma_critic.run_forward_backward(
            _clone_batch(ma_critic_full), forward_only=False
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

    base_weight, st_batch = _default_st_megatron_case()
    isolated_batch = _clone_batch(st_batch)
    isolated_batch["response_mask"][2:] = False
    valid_only_batch = {k: v[:2].clone() for k, v in st_batch.items()}
    all_masked_batch = _clone_batch(st_batch)
    all_masked_batch["response_mask"][:] = False
    diag_keys = (
        "actor/final_loss",
        "actor/policy_loss",
        "actor/kl_loss",
        "actor/clip_fraction",
        "actor/approx_kl",
        "actor/logprob_delta_mean",
        "actor/logprob_delta_abs",
        "actor/logprob_new_mean",
        "actor/logprob_old_mean",
    )

    with _megatron_single_rank_env(tmp_path, "mg_empty_pg"):

        def _run_st(b):
            actor, model = _make_single_turn_megatron_actor(
                base_weight,
                "token-mean",
                False,
                2,
                use_valid_token_scale=True,
                kl_beta=0.1,
                log_logprob_diagnostics=True,
            )
            return (
                actor.run_forward_backward(b, forward_only=False),
                model.output_layer.weight.grad,
            )

        # 1) Isolated all-masked MB1 matches valid-only MB0 with VTS + diagnostics.
        iso_m, iso_g = _run_st(isolated_batch)
        ref_m, ref_g = _run_st(valid_only_batch)
        assert iso_m["actor/logprob_finite_fraction"] == pytest.approx(1.0)
        _assert_mg_parity(iso_m, ref_m, iso_g, ref_g, diag_keys)

        # 2) All-zero-token minibatch preserves actor/logprob_finite_fraction == 1.0.
        empty_m, eg = _run_st(all_masked_batch)
        assert empty_m["actor/logprob_finite_fraction"] == pytest.approx(1.0)
        assert empty_m["actor/final_loss"] == pytest.approx(0.0)
        assert torch.isfinite(eg).all() and eg.abs().max().item() == 0.0

        # 3) All-zero-token minibatch on MegatronCritic returns 0 loss & NaN EV.
        critic, cmodel = _make_megatron_critic(
            torch.tensor([[0.3], [-0.5], [0.8]]),
            mbs=2,
            use_valid_token_scale=True,
            max_tokens_per_mbs=20,
        )
        tok_keys = ("input_ids", "attention_mask", "position_ids", "response_mask")
        empty_c = {
            **{k: all_masked_batch[k] for k in tok_keys},
            "values": torch.zeros(4, 5),
            "returns": torch.ones(4, 5),
        }
        cm = critic.run_forward_backward(empty_c, forward_only=False)
        assert cm["critic/final_value_loss"] == pytest.approx(0.0)
        assert math.isnan(cm["critic/explained_variance"])
        cg = cmodel.weight.grad
        assert torch.isfinite(cg).all() and cg.abs().max().item() == 0.0


def _check_pp2_process_fwd_bwd_outputs(rank: int, init_file: str):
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
            # Last PP stage: uneven valid tokens [2, 7, 0] + NaN on all-masked MB2.
            ev0 = torch.tensor([False])
            specs = [
                (0.9, 1.0, 0.5, [1.0, 3.0], [1.0, 2.0], None, torch.ones(2)),
                (0.3, 0.0, 0.1, [5.0, 7.0], [5.0, 7.0], None, torch.ones(7)),
                (0.0, 0.0, float("nan"), [0.0], [0.0], ev0, torch.zeros(3)),
            ]
            forward_outputs = []
            for loss_v, clip_v, kl_v, ret, val, ev_mask, tok_mask in specs:
                mb = {
                    "actor/final_loss": torch.tensor(loss_v),
                    "actor/clip_fraction": torch.tensor(clip_v),
                    "actor/behav_approx_kl": torch.tensor(kl_v),
                    **compute_critic_explained_variance_stats(
                        torch.tensor(ret), torch.tensor(val), loss_mask=ev_mask
                    ),
                }
                attach_token_weighted_metrics(mb, tok_mask.bool())
                forward_outputs.append(mb)
        else:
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

    mm_payload = GroupPayload(
        group_id=9,
        image_blobs={"h0": b"img"},
        parts=[
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=0,
                input_ids=[99, 2],
                output_ids=[3],
                logprobs=[-0.1],
                version_start=1,
                weight_version=1,
                finish_reason={"type": "stop"},
                image_hashes=["h0"],
                prompt_tokens=2,
            ),
            PayloadPart(
                group_id=9,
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
        actor = MAMegatronActor.__new__(MAMegatronActor)
        actor.cfg = OmegaConf.create({"algorithm": {"recompute_logprobs": False}})
        actor.mbridge = mbridge_flag
        actor.model = model_list
        actor._mm_processor = None
        actor._mm_image_cache = {}
        actor._blob_client_pool = None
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

    # Actor and Critic get_forward_step_func() forward **model_inputs into custom_forward.
    actor_calls: list[dict] = []
    actor = MAMegatronActor.__new__(MAMegatronActor)
    actor.cfg = OmegaConf.create(
        {"algorithm": {"sampling_params": {"temperature": 1.0}}}
    )
    actor.torch_platform = SimpleNamespace(current_device=lambda: torch.device("cpu"))
    actor.transformer_config = SimpleNamespace(sequence_parallel=False)
    actor.return_loss = False
    actor.trains_mtp = False
    actor.lm_head_chunk_size = None
    actor.calculate_entropy = False
    actor.custom_forward = lambda model, **kw: actor_calls.append(kw) or {
        "log_probs": None
    }
    actor_step = actor.get_forward_step_func()
    actor_step(iter([{"input_ids": text_rows}]), plain_model)
    assert len(actor_calls) == 1
    assert isinstance(actor_calls[0]["packed_seq_params"], PackedSeqParams)
    assert torch.equal(actor_calls[0]["input_ids"], text_inputs["input_ids"])

    critic_calls: list[dict] = []
    critic = MAMegatronCritic.__new__(MAMegatronCritic)
    critic.torch_device_type = "cpu"
    critic.transformer_config = SimpleNamespace(sequence_parallel=False)
    critic.return_loss = False
    critic.custom_forward = lambda model, **kw: critic_calls.append(kw) or torch.zeros(
        1
    )
    critic_step = critic.get_forward_step_func()
    critic_step(iter([{"input_ids": text_rows}]), plain_model)
    assert len(critic_calls) == 1
    assert isinstance(critic_calls[0]["packed_seq_params"], PackedSeqParams)
    assert torch.equal(critic_calls[0]["input_ids"], text_inputs["input_ids"])


def test_ma_megatron_actor_bridge_multimodal_receive_and_ragged_dispatch(monkeypatch):
    """Bridge VLM actor assembles multimodal deliveries and runs real ragged packing."""
    pytest.importorskip("megatron.bridge")
    import hashlib
    import io

    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.core.packed_seq_params import PackedSeqParams
    from PIL import Image
    from transformers import AutoProcessor

    from rlinf.hybrid_engines.megatron.multimodal_inputs import (
        build_ragged_model_inputs,
    )
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    class _FakeBridgeVLM(Qwen3VLModel):
        image_token_id = 99
        video_token_id = 97
        vision_start_token_id = 98

    fake_vlm = _FakeBridgeVLM.__new__(_FakeBridgeVLM)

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

    mm_payload = GroupPayload(
        group_id=9,
        image_blobs={img_hash: img_bytes},
        parts=[
            PayloadPart(
                group_id=9,
                traj_index=0,
                turn_index=0,
                input_ids=[65, 66],
                output_ids=[201, 202],
                logprobs=[-0.5, -0.25],
                version_start=1,
                weight_version=1,
                finish_reason={"type": "stop"},
                image_hashes=[img_hash],
                prompt_tokens=2,
            ),
            PayloadPart(
                group_id=9,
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
                        "kept_lens": {0: 2},
                        "continues_prev": [False],
                        "is_end": {0: True},
                        "not_training": {},
                        "extra_fields_train": {},
                    }
                },
            ),
        ],
    )
    payload_channel = _StubPayloadChannel("Payload", {9: mm_payload})
    delivery = GroupDelivery(
        group_id=9,
        task_name="osworld",
        payload_ref=PayloadRef(locator="channel://Payload", key=9),
    )

    actor = MAMegatronActor.__new__(MAMegatronActor)
    actor.cfg = OmegaConf.create(
        {
            "algorithm": {"recompute_logprobs": False},
            "actor": {
                "model": {
                    "model_path": "/tmp/fake-vlm",
                    "precision": "bf16",
                    "trust_remote_code": False,
                }
            },
        }
    )
    actor.mbridge = True
    actor.model = [fake_vlm]
    actor._payload_channels = [payload_channel]
    actor._mm_processor = None
    actor._mm_image_cache = {}
    actor._blob_client_pool = None

    assembled = actor._receive_rollout_result(_LocalDeliveryChannel(delivery))
    assert isinstance(assembled, DynamicRolloutResult)
    assert assembled.input_ids == [[65, 66, 201, 202]]
    assert assembled.multi_modal_inputs is not None
    assert assembled.multi_modal_inputs[0]["pixel_values"].shape == (1, 3)
    assert assembled.multi_modal_inputs[0]["image_grid_thw"].tolist() == [[1, 2, 2]]
    assert assembled.multi_modal_inputs[0]["mm_token_type_ids"].tolist() == [1, 0, 0, 0]
    assert payload_channel.removed_keys == [(9, True)]
    assert load_calls == [("/tmp/fake-vlm", False)]
    # Repeated access reuses the cached processor.
    assert actor._get_mm_processor() is fake_processor
    assert len(load_calls) == 1

    # Real TP=2, CP=2 packing alignment (alignment = tp * cp * 2 = 8).
    _parallel_groups(monkeypatch, tp=2, cp=2, rank=0)

    # Mixed image + text-only mm_token_type_ids + None microbatch with TP/CP alignment.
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
            {
                "mm_token_type_ids": torch.tensor([0, 0, 0], dtype=torch.uint8),
            },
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

    # Text-only microbatch carrying mm_token_type_ids (no vision tensors) succeeds.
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

    # Video-only microbatch under CP > 1 succeeds, while mixed image+video fails fast.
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

    # Under CP=1, mixed image + video microbatch succeeds and preserves both grids.
    _parallel_groups(monkeypatch, tp=2, cp=1, rank=0)
    vid_inputs = build_ragged_model_inputs(mixed_img_vid_batch, fake_vlm, vid_rows)
    assert vid_inputs["pixel_values"].shape == (1, 4)
    assert vid_inputs["image_grid_thw"].tolist() == [[1, 2, 2]]
    assert vid_inputs["pixel_values_videos"].shape == (2, 4)
    assert vid_inputs["video_grid_thw"].tolist() == [[2, 2, 2]]
    _parallel_groups(monkeypatch, tp=2, cp=2, rank=0)

    # Model with vision_start_token_id=None validates image tokens without TypeError.
    no_start_vlm = _FakeBridgeVLM.__new__(_FakeBridgeVLM)
    no_start_vlm.vision_start_token_id = None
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

    # Alignment validation failures and literal visual special token rejection.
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


def test_ensure_onloaded_and_then_offload_respects_config():
    pytest.importorskip("megatron.core")
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )

    def _make_mgr(
        *,
        is_w=False,
        is_g=False,
        is_o=False,
        offload_w=False,
        offload_g=False,
        offload_o=False,
    ):
        events = []
        mgr = MegatronModelManager.__new__(MegatronModelManager)
        mgr.is_weight_offloaded = is_w
        mgr.is_grad_offloaded = is_g
        mgr.is_optimizer_offloaded = is_o
        mgr.offload_weight = offload_w
        mgr.offload_grad = offload_g
        mgr.offload_optimizer = offload_o
        mgr.onload_model_weights_and_grad = lambda load_grad=True: events.append(
            ("onload_w", load_grad)
        )
        mgr.onload_megatron_optimizer = lambda: events.append(("onload_opt",))
        mgr.offload_model_weights_and_grad = (
            lambda offload_grad=True, offload_weight=True: events.append(
                ("offload_w", offload_grad, offload_weight)
            )
        )
        mgr.offload_megatron_optimizer = lambda: events.append(("offload_opt",))
        return mgr, events

    # Disaggregated mode (all offload flags False): never offload on exit.
    mgr, events = _make_mgr()
    with mgr.ensure_onloaded_and_then_offload():
        events.append(("body",))
    assert events == [("body",)]

    # Collocated PPO with critic (entered on GPU after do_offload=False): must
    # still offload configured buffers on exit so critic checkpointing fits.
    mgr, events = _make_mgr(offload_w=True, offload_g=True, offload_o=True)
    with mgr.ensure_onloaded_and_then_offload():
        events.append(("body",))
    assert events == [
        ("body",),
        ("offload_w", True, True),
        ("offload_opt",),
    ]

    # Collocated mixed config (weight + optimizer offloaded, offload_grad=False):
    # onload weights without touching grad, re-offload only weight + optimizer.
    mgr, events = _make_mgr(
        is_w=True, is_o=True, offload_w=True, offload_g=False, offload_o=True
    )
    with mgr.ensure_onloaded_and_then_offload():
        events.append(("body",))
    assert events == [
        ("onload_w", False),
        ("onload_opt",),
        ("body",),
        ("offload_w", False, True),
        ("offload_opt",),
    ]


def test_offload_megatron_optimizer_skips_ddp_aliased_master_param(monkeypatch):
    """Native-fp32 master_param aliasing DDP param_data is skipped on optimizer offload/onload."""
    pytest.importorskip("megatron.core")
    from megatron.core.distributed import DistributedDataParallel as DDP

    from rlinf.hybrid_engines.megatron import megatron_model_manager as mmm_mod
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )

    class _FakeDDP(DDP):
        pass

    ddp_chunk = _FakeDDP.__new__(_FakeDDP)
    ddp_buf = torch.arange(16, dtype=torch.float32)
    # Include a param_data=None buffer as produced when use_distributed_optimizer=False.
    ddp_chunk.buffers = [
        SimpleNamespace(param_data=None),
        SimpleNamespace(param_data=ddp_buf),
    ]
    ddp_chunk.expert_parallel_buffers = []

    aliased_master = ddp_buf[4:12]
    standalone_master = torch.full((4,), 5.0, dtype=torch.float32)
    exp_avg = torch.full((4,), 1.0, dtype=torch.float32)

    # Simulate offload_model_weights_and_grad() freeing DDP param_data storage first.
    ddp_buf.untyped_storage().resize_(0)
    assert aliased_master.untyped_storage().size() == 0

    mgr = MegatronModelManager.__new__(MegatronModelManager)
    mgr.model = [ddp_chunk]
    mgr._cpu_staging = mmm_mod._CpuOffloadStaging()
    mgr._checkpoint_task = mmm_mod.MegatronCheckpointTask()
    mgr.is_optimizer_offloaded = False
    mgr.offload_megatron_copy_params = lambda opt: None
    mgr.load_megatron_copy_params = lambda opt: None
    mgr.optimizer = SimpleNamespace(
        optimizer=SimpleNamespace(
            state={
                "p_fp32": {"master_param": aliased_master, "exp_avg": exp_avg},
                "p_bf16": {"master_param": standalone_master},
            }
        )
    )
    monkeypatch.setattr(mmm_mod, "clear_memory", lambda: None)

    storage_ids = mgr._ddp_param_storage_ids()
    assert aliased_master.untyped_storage()._cdata in storage_ids
    assert standalone_master.untyped_storage()._cdata not in storage_ids

    # Offload skips aliased_master (even with 0-byte storage) and preserves its alias.
    mgr.offload_megatron_optimizer()
    assert mgr.is_optimizer_offloaded is True
    assert not hasattr(aliased_master, "cpu_data")
    assert aliased_master.untyped_storage()._cdata == ddp_buf.untyped_storage()._cdata

    # Restore DDP storage and onload optimizer: aliased_master keeps DDP storage intact.
    ddp_buf.untyped_storage().resize_(16 * 4)
    ddp_buf.copy_(torch.arange(16, dtype=torch.float32))
    monkeypatch.setattr(
        mmm_mod.Worker.torch_platform, "current_device", lambda: torch.device("cpu")
    )
    mgr.onload_megatron_optimizer()
    assert mgr.is_optimizer_offloaded is False
    assert aliased_master.untyped_storage()._cdata == ddp_buf.untyped_storage()._cdata
    torch.testing.assert_close(aliased_master, torch.arange(4, 12, dtype=torch.float32))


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
        worker = cls.__new__(cls)
        worker._rank = 1
        worker.transformer_config = SimpleNamespace()
        worker.lm_head_chunk_size = 0
        worker.is_dedicated_critic_model = False
        worker._cfg = OmegaConf.create(
            {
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
        )
        return worker

    for cls in (MAMegatronActor, MAMegatronCritic):
        for freeze_vm, freeze_vp in ((False, False), (True, False), (False, True)):
            with pytest.raises(ValueError, match="overlap_grad_reduce=True"):
                _make_worker(
                    cls, freeze_vm, freeze_vp
                ).setup_mbridge_model_and_optimizer()
    # Validation must fail fast before provide_distributed_model() allocates the model.
    assert provide_calls == 0

    # Frozen vision on dynamic RL workers and unfrozen vision on SFT all return
    # the full (model, optimizer, lr_scheduler) tuple for setup_model_and_optimizer().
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


class TestMegatronOffPolicyTisAndGroupMinibatches:
    """Tests for 3-policy TIS, IcePop [0.2, 5.0], Dr.GRPO, group minibatches, and LR override."""

    def test_three_policy_tis_icepop_formula_parity(self):
        """Loss, metrics, and gradients match the 3-policy TIS + IcePop pre-filter denominator formula."""
        from rlinf.algorithms.losses import compute_ppo_actor_loss
        from rlinf.utils.utils import (
            MicrobatchLossContext,
            get_packed_row_sum_agg_func,
            seq_mean_token_mean,
        )

        # Row 0 has 4 valid tokens spanning:
        #   t0: w = exp(-2.5) ~ 0.082 < 0.2   -> IcePop low-masked
        #   t1: w = exp(0.2)  ~ 1.221 in band -> unclipped
        #   t2: w = exp(1.1)  ~ 3.004 in band -> TIS-clipped to 2.0
        #   t3: w = exp(2.2)  ~ 9.025 > 5.0   -> IcePop high-masked
        # Row 1 has 2 valid tokens both inside [0.2, 5.0] + 2 pad tokens.
        # Tests both MB0 (curr == recomp) and MB1 (curr != recomp).
        rollout_lp = torch.tensor(
            [[-1.0, -1.0, -1.0, -1.0], [-0.8, -1.2, 0.0, 0.0]], dtype=torch.float32
        )
        recomp_lp = torch.tensor(
            [[-3.5, -0.8, 0.1, 1.2], [-0.6, -1.5, 0.0, 0.0]], dtype=torch.float32
        )
        curr_lp_base = torch.tensor(
            [[-3.4, -0.7, 0.25, 1.3], [-0.5, -1.65, 0.0, 0.0]], dtype=torch.float32
        )
        raw_mask = torch.tensor(
            [[True, True, True, True], [True, True, False, False]], dtype=torch.bool
        )
        advantages = torch.tensor(
            [[0.6, 0.6, 0.6, 0.6], [-0.4, -0.4, 0.0, 0.0]], dtype=torch.float32
        )
        loss_scales = torch.tensor(
            [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32
        )

        # 1. Reference formula (per-row mean with pre-filter raw_mask denom).
        curr_ref = curr_lp_base.clone().detach().requires_grad_(True)
        log_w = torch.clamp(recomp_lp - rollout_lp, min=-20.0, max=20.0)
        w_unclipped = torch.where(raw_mask, log_w.exp(), torch.zeros_like(log_w))
        in_band = (w_unclipped >= 0.2) & (w_unclipped <= 5.0)
        eff_mask = raw_mask & in_band
        w_tis = torch.clamp(w_unclipped, max=2.0).detach()
        adv_ref = advantages * loss_scales * w_tis
        ratio_ref = torch.where(eff_mask, (curr_ref - recomp_lp).exp(), 0.0)
        clipped_ref = torch.clamp(ratio_ref, 0.8, 1.2)
        pl_ref = torch.max(-adv_ref * ratio_ref, -adv_ref * clipped_ref)
        pl_ref = torch.where(eff_mask, pl_ref, 0.0)
        # Per-row pre-filter denom mean, then mean across rows (matches mbs=1 / packed_row_sum).
        row_denoms = raw_mask.float().sum(dim=-1).clamp_min(1.0)
        ref_loss = (pl_ref.sum(dim=-1) / row_denoms).mean()
        ref_loss.backward()

        # 2. compute_ppo_actor_loss under MicrobatchLossContext(packed_row_sum).
        curr_new = curr_lp_base.clone().detach().requires_grad_(True)
        ctx = MicrobatchLossContext(
            agg_func=get_packed_row_sum_agg_func(seq_mean_token_mean),
            mode="packed_row_sum",
            num_microbatches=1,
            num_rows=2,
        )
        loss_new, metrics = compute_ppo_actor_loss(
            logprobs=curr_new,
            old_logprobs=recomp_lp,
            rollout_logprobs=rollout_lp,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            advantages=advantages * loss_scales,
            loss_mask=raw_mask,
            loss_agg_func=ctx.agg_func,
            importance_sampling_fix=True,
            importance_sampling_clip=2.0,
            importance_sampling_mask_low=0.2,
            importance_sampling_mask_high=5.0,
        )
        scaled_loss = ctx.scale_loss_and_metrics(loss_new, metrics, raw_mask)
        scaled_loss.backward()

        torch.testing.assert_close(scaled_loss, ref_loss, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(curr_new.grad, curr_ref.grad, atol=1e-6, rtol=1e-6)
        # IcePop-masked tokens (row 0, t0 & t3) must receive EXACT zero gradient!
        assert curr_new.grad[0, 0].item() == 0.0
        assert curr_new.grad[0, 3].item() == 0.0
        # 2 of 6 valid tokens were masked out -> masked_fraction == 2/6.
        assert metrics[
            "actor/importance_sampling_masked_fraction"
        ].item() == pytest.approx(2.0 / 6.0, abs=1e-6)
        # 2 of 6 valid tokens had w > 2.0 (t2 and t3) -> clip_fraction == 2/6.
        assert metrics[
            "actor/importance_sampling_clip_fraction"
        ].item() == pytest.approx(2.0 / 6.0, abs=1e-6)
        # Dynamic batching invariance: splitting into 2 microbatches of 1 row each
        # must yield identical gradient to the single 2-row packed microbatch.
        grad_split = torch.zeros_like(curr_lp_base)
        for row_idx in range(2):
            c_row = (
                curr_lp_base[row_idx : row_idx + 1]
                .clone()
                .detach()
                .requires_grad_(True)
            )
            ctx_row = MicrobatchLossContext(
                agg_func=get_packed_row_sum_agg_func(seq_mean_token_mean),
                mode="packed_row_sum",
                num_microbatches=2,
                num_rows=2,
            )
            l_row, m_row = compute_ppo_actor_loss(
                logprobs=c_row,
                old_logprobs=recomp_lp[row_idx : row_idx + 1],
                rollout_logprobs=rollout_lp[row_idx : row_idx + 1],
                clip_ratio_low=0.2,
                clip_ratio_high=0.2,
                advantages=(advantages * loss_scales)[row_idx : row_idx + 1],
                loss_mask=raw_mask[row_idx : row_idx + 1],
                loss_agg_func=ctx_row.agg_func,
                importance_sampling_fix=True,
                importance_sampling_clip=2.0,
                importance_sampling_mask_low=0.2,
                importance_sampling_mask_high=5.0,
            )
            # Megatron divides accumulated gradients across microbatches by num_microbatches.
            (
                ctx_row.scale_loss_and_metrics(
                    l_row, m_row, raw_mask[row_idx : row_idx + 1]
                )
                / 2.0
            ).backward()
            grad_split[row_idx] = c_row.grad[0]
        torch.testing.assert_close(grad_split, curr_ref.grad, atol=1e-6, rtol=1e-6)

    def test_importance_sampling_clamps_extreme_log_ratios_without_nan(self):
        from rlinf.algorithms.utils import apply_importance_sampling_correction

        adv = torch.tensor([1.0, -1.0, 0.5], dtype=torch.float32)
        recomp = torch.tensor([100.0, -100.0, 0.0], dtype=torch.float32)
        rollout = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        corrected, weights, log_ratio = apply_importance_sampling_correction(
            adv, recomp, rollout, clip=2.0
        )
        assert torch.isfinite(corrected).all()
        assert torch.isfinite(weights).all()
        assert corrected[0].item() == pytest.approx(2.0)
        assert abs(corrected[1].item()) < 1e-6
        assert log_ratio[0].item() == pytest.approx(100.0)

    def test_dr_grpo_skips_std_normalization_in_dynamic_advantages(self):
        from rlinf.algorithms.advantages import compute_grpo_dynamic_advantages
        from rlinf.algorithms.utils import build_dynamic_advantage_kwargs

        rewards = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        loss_mask = [torch.tensor([False, True, True]) for _ in range(4)]
        idx_to_traj = [0, 1, 2, 3]

        adv_dr, _ = compute_grpo_dynamic_advantages(
            rewards=rewards,
            loss_mask=loss_mask,
            group_size=4,
            idx_to_traj=idx_to_traj,
            advantage_mode="trajectory",
            grpo_normalize_std=False,
        )
        # Mean = 0.25 -> Dr.GRPO advantages = [+0.75, -0.25, -0.25, -0.25].
        assert adv_dr[0][1].item() == pytest.approx(0.75)
        assert adv_dr[1][1].item() == pytest.approx(-0.25)

        adv_std, _ = compute_grpo_dynamic_advantages(
            rewards=rewards,
            loss_mask=loss_mask,
            group_size=4,
            idx_to_traj=idx_to_traj,
            advantage_mode="trajectory",
            grpo_normalize_std=True,
        )
        assert adv_std[0][1].item() == pytest.approx(
            0.75 / (rewards.std().item() + 1e-6)
        )

        # Unified compute_grpo_advantages supports grpo_normalize_std for both
        # TokenRows and dense tensors (explicit kwarg and algorithm_cfg fallback).
        from rlinf.algorithms.advantages import compute_grpo_advantages
        from rlinf.algorithms.registry import calculate_adv_and_returns

        adv_unified_ragged, _ = compute_grpo_advantages(
            rewards=rewards,
            loss_mask=loss_mask,
            group_size=4,
            idx_to_traj=idx_to_traj,
            advantage_mode="trajectory",
            grpo_normalize_std=False,
        )
        assert adv_unified_ragged[0][1].item() == pytest.approx(0.75)
        assert adv_unified_ragged[1][1].item() == pytest.approx(-0.25)

        dense_mask = torch.stack(loss_mask)  # [4, 3]
        adv_dense_dr, _ = calculate_adv_and_returns(
            task_type="reasoning",
            adv_type="grpo",
            rewards=rewards,
            loss_mask=dense_mask,
            group_size=4,
            algorithm_cfg={"grpo_normalize_std": False},
        )
        assert adv_dense_dr[0, 1].item() == pytest.approx(0.75)
        assert adv_dense_dr[1, 1].item() == pytest.approx(-0.25)
        assert adv_dense_dr[0, 0].item() == 0.0

        adv_dense_std, _ = calculate_adv_and_returns(
            task_type="reasoning",
            adv_type="grpo",
            rewards=rewards,
            loss_mask=dense_mask,
            group_size=4,
            algorithm_cfg={"grpo_normalize_std": True},
        )
        assert adv_dense_std[0, 1].item() == pytest.approx(
            0.75 / (rewards.std().item() + 1e-6)
        )

        kw = build_dynamic_advantage_kwargs(
            {
                "rewards": rewards,
                "response_mask": loss_mask,
                "idx_to_traj": idx_to_traj,
                "rollout_logprobs": [torch.zeros(3) for _ in range(4)],
            },
            {
                "adv_type": "grpo_dynamic",
                "group_size": 4,
                "advantage_mode": "trajectory",
                "grpo_normalize_std": False,
            },
            task_type="reasoning",
        )
        assert kw["grpo_normalize_std"] is False

    def test_group_minibatches_align_scale_and_cp_safe_dummy_rows(self):
        from rlinf.algorithms.loss_scales import (
            agent_scale,
            align_finalized_minibatch_scale,
            group_scale,
            turn_scale,
        )
        from rlinf.data.schema.actor_batch import partition_group_minibatches

        # 2 GRPO groups (group_size=2 -> 4 logical trajectories).
        # Group 0 has a compaction split (traj 0 split into 2 rows) -> 3 rows.
        # Group 1 has 2 single-row trajectories -> 2 rows.
        idx_to_traj = [0, 0, 1, 2, 3]
        batch = {
            "input_ids": [torch.ones(6, dtype=torch.long) for _ in range(5)],
            "attention_mask": [torch.ones(6, dtype=torch.bool) for _ in range(5)],
            "position_ids": [torch.arange(6) for _ in range(5)],
            "response_mask": [
                torch.tensor([False, False, True, True, False, False]),
                torch.tensor([False, False, True, True, True, True]),
                torch.tensor(
                    [False, False, False, False, False, False]
                ),  # zero-mask guard
                torch.tensor([False, False, True, True, False, False]),
                torch.tensor([False, False, True, True, False, False]),
            ],
            "advantages": [
                torch.full((6,), v, dtype=torch.float32)
                for v in (0.5, 0.5, -0.5, 0.25, -0.25)
            ],
            "loss_scales": [torch.ones(6, dtype=torch.float32) for _ in range(5)],
            "idx_to_traj": list(idx_to_traj),
            "extra:idx_to_sub_traj": torch.zeros(5, dtype=torch.long),
            "multi_modal_inputs": [None] * 5,
        }
        ctx = {
            "folding_scale": [],
            "actor_global_batch_size": 2,
            "data_parallel_world_size": 1,
        }
        group_scale(ctx, batch)
        agent_scale(ctx, batch)
        turn_scale(ctx, batch)
        # Zero-mask trajectory (row 2) must not produce NaN.
        assert all(torch.isfinite(row).all() for row in batch["loss_scales"])

        mbs_tight, traj_counts_tight = partition_group_minibatches(
            batch,
            idx_to_traj=idx_to_traj,
            group_size=2,
            num_splits=2,
            shuffle=False,
            micro_batch_size=1,
            dp_group=None,
            min_row_len=16,
            return_traj_counts=True,
        )
        # Per-minibatch padding does not over-pad lighter minibatches to heavier ones.
        assert [len(mb["input_ids"]) for mb in mbs_tight] == [3, 2]
        assert traj_counts_tight == [2, 2]

        # With micro_batch_size=2, bucket 0 (3 rows) pads to 4 with a dummy row of length 16.
        mbs, traj_counts = partition_group_minibatches(
            batch,
            idx_to_traj=idx_to_traj,
            group_size=2,
            num_splits=2,
            shuffle=False,
            micro_batch_size=2,
            dp_group=None,
            min_row_len=16,  # simulates TP=4, CP=2 -> tp*cp*2=16
            return_traj_counts=True,
        )
        assert len(mbs) == 2
        assert traj_counts == [2, 2]
        assert [len(mb["input_ids"]) for mb in mbs] == [4, 2]
        assert len(mbs[0]["input_ids"][-1]) == 16
        assert mbs[0]["attention_mask"][-1].all()
        assert not mbs[0]["response_mask"][-1].any()
        # Group 0's two rows for traj 0 stayed together in the 3 real rows of minibatch 0.
        assert sum(1 for t in mbs[0]["idx_to_traj"][:3] if t == 0) == 2

        pre_align_ls = [[row.clone() for row in mb["loss_scales"]] for mb in mbs]
        aligned = [
            align_finalized_minibatch_scale(
                mb,
                real_local_trajs=cnt,
                scale_context=ctx,
                dp_group=None,
                device="cpu",
            )
            for mb, cnt in zip(mbs, traj_counts, strict=True)
        ]
        # loss_scales stay invariant to n_minibatches so kl_loss is unaffected.
        for mb, expected_ls in zip(aligned, pre_align_ls, strict=True):
            for actual_row, expected_row in zip(
                mb["loss_scales"], expected_ls, strict=True
            ):
                torch.testing.assert_close(actual_row, expected_row)

        # Effective per-trajectory policy contribution after Megatron's /M_k is EXACTLY
        # raw_adv / G_k (= raw_adv / 2), invariant to dummy padding (M_0=4, M_1=2) and splits:
        # traj 0 (raw_adv=0.5, split 2+4 tokens across rows 0 & 1): (adv*ls sum) / 4 == 0.5 / 2.
        eff_traj0 = (
            aligned[0]["advantages"][0][2].item()
            * aligned[0]["loss_scales"][0][2].item()
            + aligned[0]["advantages"][1][2].item()
            * aligned[0]["loss_scales"][1][2].item()
        ) / 4.0
        eff_traj2 = (
            aligned[1]["advantages"][0][2].item()
            * aligned[1]["loss_scales"][0][2].item()
        ) / 2.0
        assert eff_traj0 == pytest.approx(0.5 / 2.0, abs=1e-6)
        assert eff_traj2 == pytest.approx(0.25 / 2.0, abs=1e-6)

        # Single-split path with return_traj_counts=False must return a list cleanly.
        single_split = partition_group_minibatches(
            batch,
            idx_to_traj=idx_to_traj,
            group_size=2,
            num_splits=1,
            shuffle=False,
            micro_batch_size=1,
            dp_group=None,
            return_traj_counts=False,
        )
        assert isinstance(single_split, list) and len(single_split) == 1

        # Partial groups (e.g. a group split across DP ranks under load balance)
        # must count actual distinct trajectories instead of group_count * group_size.
        partial_idx = [
            0,
            0,
            4,
        ]  # group 0 has 1 traj (2 rows), group 2 has 1 traj (1 row)
        partial_batch = {
            "input_ids": [torch.ones(4, dtype=torch.long) for _ in range(3)],
            "attention_mask": [torch.ones(4, dtype=torch.bool) for _ in range(3)],
            "response_mask": [torch.ones(4, dtype=torch.bool) for _ in range(3)],
        }
        _, partial_counts = partition_group_minibatches(
            partial_batch,
            idx_to_traj=partial_idx,
            group_size=4,
            num_splits=2,
            shuffle=False,
            micro_batch_size=1,
            dp_group=None,
            return_traj_counts=True,
        )
        assert partial_counts == [1, 1]

        from rlinf.utils.metric_utils import TOKEN_WEIGHTED_METRIC_KEYS

        assert "actor/importance_sampling_masked_fraction" in TOKEN_WEIGHTED_METRIC_KEYS

    def test_sync_overridden_lr_scheduler_param_groups(self):
        pytest.importorskip("megatron.core")
        from rlinf.hybrid_engines.megatron.megatron_model_manager import (
            sync_overridden_lr_scheduler_param_groups,
        )

        stepped: list[int] = []
        synced_hdo: list[bool] = []
        pg_main = {"lr": 0.0, "min_lr": 0.0, "max_lr": 5e-6, "lr_mult": 1.0}
        pg_scaled = {"lr": 0.0, "min_lr": 0.0, "max_lr": 1e-5, "lr_mult": 0.5}
        sub_opt = SimpleNamespace(param_groups=[pg_scaled])
        outer_opt = SimpleNamespace(
            param_groups=[pg_main],
            sub_optimizers=[sub_opt],
            _sync_hdo_param_groups_to_sub_optimizers=lambda: synced_hdo.append(True),
        )
        sched = SimpleNamespace(
            min_lr=1e-6,
            max_lr=2e-6,
            step=lambda increment=0: stepped.append(increment),
        )

        sync_overridden_lr_scheduler_param_groups(outer_opt, sched)

        assert pg_main["min_lr"] == pytest.approx(1e-6)
        assert pg_main["max_lr"] == pytest.approx(2e-6)
        assert pg_scaled["min_lr"] == pytest.approx(0.5e-6)
        assert pg_scaled["max_lr"] == pytest.approx(1.0e-6)
        assert stepped == [0]
        assert synced_hdo == [True]

    @pytest.mark.parametrize(
        ("optim_overrides", "expected_grads", "expected_params"),
        [
            ({}, False, False),
            ({"optimizer_enable_pin": False}, False, False),
            ({"optimizer_enable_pin": True}, True, True),
            (
                {
                    "optimizer_enable_pin": True,
                    "pin_cpu_grads": None,
                    "pin_cpu_params": None,
                },
                True,
                True,
            ),
            ({"optimizer_enable_pin": False, "pin_cpu_params": True}, False, True),
        ],
    )
    def test_validate_megatron_cfg_propagates_optimizer_enable_pin(
        self, monkeypatch, optim_overrides, expected_grads, expected_params
    ):
        import importlib.util
        import sys

        from rlinf.config import validate_megatron_cfg

        try:
            has_megatron_core = importlib.util.find_spec("megatron.core") is not None
        except ModuleNotFoundError:
            has_megatron_core = False
        if not has_megatron_core:
            monkeypatch.setitem(
                sys.modules,
                "rlinf.hybrid_engines.megatron.megatron_model_manager",
                SimpleNamespace(HAVE_FUSCO=False),
            )

        cfg = OmegaConf.create(
            {
                "model": {
                    "model_type": "qwen3_5",
                    "precision": "bf16",
                    "activation": "swiglu",
                    "normalization": "rmsnorm",
                },
                "megatron": {"mbridge": True, "use_hf_ckpt": True},
                "optim": dict(optim_overrides),
                "lr_sched": {},
            }
        )
        validate_megatron_cfg(cfg)
        assert cfg.optim.pin_cpu_grads is expected_grads
        assert cfg.optim.pin_cpu_params is expected_params

    def test_set_megatron_args_resolves_precision_aware_dtype_strings(
        self, monkeypatch
    ):
        pytest.importorskip("megatron.training")
        from megatron.training import global_vars

        import rlinf.utils.omega_resolver  # noqa: F401
        from rlinf.utils.initialize import set_megatron_args

        monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", SimpleNamespace())

        cfg = OmegaConf.create(
            {
                "model": {"precision": "bf16"},
                "optim": {
                    "main_params_dtype": "float32",
                    "main_grads_dtype": "bfloat16",
                    "exp_avg_dtype": "fp8",
                    "exp_avg_sq_dtype": "auto",
                },
                "lr_sched": {},
                "megatron": {},
            }
        )
        args = set_megatron_args(cfg)
        assert args.main_params_dtype == torch.float32
        assert args.main_grads_dtype == torch.bfloat16
        assert args.exp_avg_dtype == torch.uint8
        assert "exp_avg_sq_dtype" not in args

        null_cfg = OmegaConf.create(
            {
                "model": {"precision": "bf16"},
                "optim": {
                    "main_params_dtype": "null",
                    "main_grads_dtype": None,
                },
                "lr_sched": {},
                "megatron": {},
            }
        )
        null_args = set_megatron_args(null_cfg)
        assert "main_params_dtype" not in null_args
        assert "main_grads_dtype" not in null_args

        bad_cfg = OmegaConf.create(
            {
                "model": {"precision": "bf16"},
                "optim": {"exp_avg_dtype": "int4"},
                "lr_sched": {},
                "megatron": {},
            }
        )
        with pytest.raises(ValueError, match="exp_avg_dtype"):
            set_megatron_args(bad_cfg)

    def test_async_agent_runner_allows_megatron_inplace_recompute(self, monkeypatch):
        from rlinf.runners.async_agent_runner import AsyncAgentRunner

        placement = SimpleNamespace(is_disaggregated=True)
        # FSDP or dedicated inference=object() with recompute_logprobs stays rejected.
        for backend, inf in (("fsdp", None), ("megatron", object())):
            cfg = OmegaConf.create(
                {
                    "actor": {"training_backend": backend},
                    "algorithm": {"recompute_logprobs": True},
                }
            )
            with pytest.raises(AssertionError, match="recompute_logprobs"):
                AsyncAgentRunner(
                    cfg,
                    placement,
                    train_dataset=None,
                    val_dataset=None,
                    rollout=None,
                    inference=inf,
                    actor=None,
                    reward=None,
                    agent_loop=None,
                    rollout_buffer=object(),
                )

        # Megatron actor with inference=None passes without depending on
        # agentloop.is_dynamic_rollout_batch.
        called = []

        def _fake_parent_init(self, *a, **kw):
            called.append(True)
            self.component_placement = SimpleNamespace(rollout_num_model_instances=1)
            self.global_steps = 0

        monkeypatch.setattr(
            "rlinf.runners.async_agent_runner.AgentRunner.__init__",
            _fake_parent_init,
        )
        monkeypatch.setattr(
            "rlinf.runners.async_agent_runner.Channel.create",
            lambda name, **kw: name,
        )
        cfg_ok = OmegaConf.create(
            {
                "actor": {"training_backend": "megatron"},
                "algorithm": {"recompute_logprobs": True},
                "rollout": {"pause_mode": "in_place"},
            }
        )
        AsyncAgentRunner(
            cfg_ok,
            placement,
            train_dataset=None,
            val_dataset=None,
            rollout=None,
            inference=None,
            actor=None,
            reward=None,
            agent_loop=None,
            rollout_buffer=object(),
        )
        assert called == [True]

    def test_megatron_worker_forward_only_logprob_cap_and_inplace_recompute(
        self, monkeypatch
    ):
        pytest.importorskip("megatron.core")
        from contextlib import nullcontext

        from rlinf.workers import megatron_worker as mw_mod
        from rlinf.workers.actor import ma_megatron_actor_worker as ma_mod

        # 1. _max_tokens_per_mbs selects logprob_max_tokens_per_mbs only for forward_only=True.
        worker = object.__new__(mw_mod.MegatronWorker)
        worker.max_tokens_per_mbs = 8192
        worker.logprob_max_tokens_per_mbs = 32768
        assert worker._max_tokens_per_mbs(True) == 32768
        assert worker._max_tokens_per_mbs(False) == 8192

        # DynamicMegatronBatchMixin.run_forward_backward passes _max_tokens_per_mbs(forward_only)
        # directly into actor_batch_ops.split_ragged_microbatches.
        from rlinf.workers import megatron_worker as mg_mod

        seen_caps: list[tuple[bool, int]] = []

        def _fake_split(batch, **kw):
            seen_caps.append(
                (kw["enable_dynamic_batch_size"], kw["max_tokens_per_mbs"])
            )
            return iter([batch]), 4, 1, [[0]]

        dyn_worker = object.__new__(ma_mod.MAMegatronActor)
        dyn_worker.enable_dynamic_batch_size = True
        dyn_worker.max_tokens_per_mbs = 8192
        dyn_worker.logprob_max_tokens_per_mbs = 32768
        dyn_worker.transformer_config = SimpleNamespace(
            microbatch_group_size_per_vp_stage=1, sequence_parallel=False
        )
        dyn_worker.torch_platform = SimpleNamespace(current_device=lambda: "cpu")
        dyn_worker.use_profiler = False
        dyn_worker.model = [object()]
        dyn_worker._build_microbatch_loss_context = lambda *a, **kw: None
        dyn_worker.log_debug = lambda *a, **kw: None
        dyn_worker.get_forward_step_func = lambda *a, **kw: (lambda *x: None)
        dyn_worker.make_data_iterator_list = lambda it: [it]
        dyn_worker._process_fwd_bwd_outputs = lambda out, fo: out
        with monkeypatch.context() as mp:
            mp.setattr(mg_mod, "clear_memory", lambda: None)
            mp.setattr(mg_mod, "pad_actor_batch_rows", lambda b, *a, **kw: b)
            mp.setattr(mg_mod, "split_ragged_microbatches", _fake_split)
            mp.setattr(
                mg_mod,
                "get_forward_backward_func",
                lambda: (lambda **kw: [torch.zeros(4)]),
            )
            mp.setattr(
                mg_mod.parallel_state,
                "get_virtual_pipeline_model_parallel_world_size",
                lambda: 1,
            )
            mp.setattr(mg_mod.parallel_state, "get_data_parallel_group", lambda: None)
            mp.setattr(
                mg_mod.parallel_state, "get_context_parallel_world_size", lambda: 1
            )
            mp.setattr(
                mg_mod.parallel_state, "get_tensor_model_parallel_world_size", lambda: 1
            )
            tiny_batch = {"input_ids": [torch.tensor([1, 2, 3, 4])]}
            dyn_worker.run_forward_backward(tiny_batch, forward_only=True)
            dyn_worker.run_forward_backward(tiny_batch, forward_only=False)
        assert seen_caps == [(True, 32768), (True, 8192)]

        worker.logprob_max_tokens_per_mbs = None
        assert worker._max_tokens_per_mbs(True) == 8192

        # 2. MAMegatronActor.run_training performs in-place weights-only recompute
        # (including ref_logprobs when kl_beta > 0) before training_step, and
        # computes ref_logprobs even when recompute_logprobs=False.
        for recompute_enabled in (True, False):
            actor = object.__new__(ma_mod.MAMegatronActor)
            actor.cfg = OmegaConf.create(
                {
                    "runner": {"task_type": "reasoning"},
                    "data": {"rollout_batch_size": 2},
                    "actor": {
                        "seed": 7,
                        "micro_batch_size": 1,
                        "model": {"encoder_seq_length": 16},
                    },
                    "algorithm": {
                        "recompute_logprobs": recompute_enabled,
                        "group_size": 2,
                        "n_minibatches": 2,
                        "normalize_advantages": False,
                        "shuffle_rollout": False,
                        "loss_agg_func": "token-mean",
                        "kl_beta": 0.01,
                        "adv_type": "grpo_dynamic",
                    },
                }
            )
            actor.role_cfg = actor.cfg.actor
            actor.is_running = True
            actor._device_lock = nullcontext()
            actor.kl_beta = 0.01
            actor.kl_penalty_type = "kl"
            actor.pack_traj = False
            actor.num_train_steps = 2
            actor.use_profiler = False
            actor.loss_scale_fns = []
            actor._train_step_counter = 0
            actor.model = [object()]
            actor.ref_policy_state_dict = {"w": torch.ones(1)}
            actor.offload_model_buffer = {}
            actor.torch_platform = SimpleNamespace(current_device=lambda: "cpu")

            events: list[str] = []
            timer_names: list[str] = []
            raw_batch = {
                "input_ids": [torch.tensor([1, 2, 3, 4]) for _ in range(4)],
                "attention_mask": [torch.ones(4, dtype=torch.bool) for _ in range(4)],
                "position_ids": [torch.arange(4) for _ in range(4)],
                "response_mask": [
                    torch.tensor([False, False, True, True]) for _ in range(4)
                ],
                "rewards": torch.tensor([1.0, 0.0, 1.0, 0.0]),
                "rollout_logprobs": [torch.full((4,), -0.5) for _ in range(4)],
                "idx_to_traj": [0, 1, 2, 3],
            }
            actor.get_step_batch = lambda _ch, b=raw_batch: (dict(b), [])
            actor.onload_model_weights_and_grad = (
                lambda load_grad=True, ev=events: ev.append(f"onload:{load_grad}")
            )
            actor.worker_timer = lambda name, tn=timer_names: (
                tn.append(name) or nullcontext()
            )
            infer_calls = []

            def _fake_infer(infer_batch, calls=infer_calls):
                calls.append(sorted(infer_batch.keys()))
                val = -0.25 if len(calls) == 1 else -0.75
                return [torch.full((4,), val) for _ in range(4)]

            actor.inference_step = _fake_infer
            actor._uses_critic_model = lambda: False
            actor.get_rollout_metrics_group = lambda _b: None
            actor._load_weight_and_optimizer = lambda ev=events: ev.append("load_opt")
            actor._training_setup = lambda ev=events: ev.append("train_setup")
            actor._dummy_row_len = lambda: 4
            actor._gather_weights_among_dp = lambda ev=events: ev.append("gather")
            trained_batches = []
            actor.training_step = lambda gb, tb=trained_batches: (
                tb.append(gb) or {"actor/loss": 0.0}
            )

            def _fake_swap(
                _m, _sd, buf, expected_buf=actor.offload_model_buffer, ev=events
            ):
                assert buf is expected_buf
                ev.append("ref_swap")
                return nullcontext()

            monkeypatch.setattr(ma_mod, "cpu_weight_swap", _fake_swap)
            monkeypatch.setattr(ma_mod, "clear_memory", lambda: None)
            monkeypatch.setattr(
                ma_mod.parallel_state, "get_data_parallel_world_size", lambda: 1
            )
            monkeypatch.setattr(
                ma_mod.parallel_state, "get_data_parallel_group", lambda: None
            )
            monkeypatch.setattr(
                ma_mod.parallel_state, "get_data_parallel_rank", lambda: 0
            )
            monkeypatch.setattr(ma_mod.torch.distributed, "get_rank", lambda: 0)
            monkeypatch.setattr(ma_mod, "configure_batch_sizes", lambda **kw: None)
            monkeypatch.setattr(ma_mod, "get_num_microbatches", lambda: 2)

            _, train_metrics = actor.run_training(input_channel=None)
            assert len(train_metrics) == 2
            assert len(infer_calls) == (2 if recompute_enabled else 1)
            assert timer_names == [
                "run_training",
                "compute_advantages_and_returns",
                "run_training",
            ]
            assert events[:4] == ["onload:False", "ref_swap", "load_opt", "train_setup"]
            for gb in trained_batches:
                assert "ref_logprobs" in gb
                assert ("recomputed_logprobs" in gb) is recompute_enabled

    def test_align_finalized_minibatch_scale_cancels_pack_traj_loss_scale(self):
        from rlinf.algorithms.loss_scales import (
            align_finalized_minibatch_scale,
            group_scale,
        )
        from rlinf.data.schema.reasoning_results import DynamicRolloutResult

        # 4 unpacked turns belonging to 2 trajectories (group_size=2) folded to 2 rows.
        scale_context = {
            "folding_scale": [],
            "actor_global_batch_size": 2,
            "data_parallel_world_size": 1,
        }
        batch = {
            "input_ids": [
                torch.tensor([1, 2, 3]),
                torch.tensor([1, 2, 3, 4, 5]),
                torch.tensor([6, 7, 8]),
                torch.tensor([6, 7, 8, 9, 10]),
            ],
            "attention_mask": [
                torch.ones(3, dtype=torch.bool),
                torch.ones(5, dtype=torch.bool),
                torch.ones(3, dtype=torch.bool),
                torch.ones(5, dtype=torch.bool),
            ],
            "response_mask": [
                torch.tensor([False, False, True]),
                torch.tensor([False, False, False, True, True]),
                torch.tensor([False, False, True]),
                torch.tensor([False, False, False, True, True]),
            ],
            "prompt_lengths": torch.tensor([2, 3, 2, 3]),
            "response_lengths": torch.tensor([1, 2, 1, 2]),
            "rewards": torch.tensor([1.0, 1.0, 0.0, 0.0]),
            "advantages": [
                torch.ones(3),
                torch.ones(5),
                torch.ones(3),
                torch.ones(5),
            ],
            "loss_scales": [
                torch.tensor([0.0, 0.0, 1.0]),
                torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0]),
                torch.tensor([0.0, 0.0, 1.0]),
                torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0]),
            ],
            "idx_to_traj": [0, 0, 1, 1],
        }
        batch = group_scale(scale_context, batch)
        packed = DynamicRolloutResult.pack_traj_batch(scale_context, batch)
        assert len(packed["input_ids"]) == 2
        assert scale_context["applied_loss_scale"] == pytest.approx(0.5)

        # Minibatch padded to M_k = 4 rows (2 real trajectories, D = 1 -> gamma_k = 4 / 2 = 2).
        padded = {
            "input_ids": packed["input_ids"] + [torch.zeros(1, dtype=torch.long)] * 2,
            "advantages": packed["advantages"] + [torch.zeros(1)] * 2,
            "loss_scales": packed["loss_scales"] + [torch.zeros(1)] * 2,
        }
        aligned = align_finalized_minibatch_scale(
            padded,
            real_local_trajs=2,
            scale_context=scale_context,
            dp_group=None,
            device="cpu",
        )
        # Combined advantages * loss_scales on packed response tokens must equal gamma_k = 2.0
        # so dividing by D * M_k = 4 yields exact 1 / G_k = 1 / 2 per trajectory.
        for row_idx in range(2):
            prod = aligned["advantages"][row_idx] * aligned["loss_scales"][row_idx]
            active = prod[prod > 0]
            assert active.numel() > 0
            # Verify applied_adv_scale * applied_loss_scale cancelled cleanly to gamma_k.
            expected_before_pack_ratio = packed["loss_scales"][row_idx] / 0.5
            torch.testing.assert_close(prod, expected_before_pack_ratio * 2.0)

    def test_icepop_mask_bounds_reject_inverted_range(self):
        from rlinf.algorithms.losses import compute_ppo_actor_loss

        lp = torch.tensor([[-1.0, -1.0]])
        adv = torch.tensor([[1.0, 1.0]])
        mask = torch.ones((1, 2), dtype=torch.bool)
        with pytest.raises(ValueError, match="importance_sampling_mask_low"):
            compute_ppo_actor_loss(
                logprobs=lp,
                old_logprobs=lp,
                advantages=adv,
                loss_mask=mask,
                clip_ratio_low=0.2,
                clip_ratio_high=0.2,
                loss_agg_func=lambda vals, m: (vals * m).sum() / m.sum().clamp(min=1),
                rollout_logprobs=lp,
                importance_sampling_fix=True,
                importance_sampling_clip=2.0,
                importance_sampling_mask_low=5.0,
                importance_sampling_mask_high=0.2,
            )

    def test_icepop_effective_token_weighted_metrics_and_kwargs_forwarding(self):
        from rlinf.algorithms.losses import compute_ppo_actor_loss
        from rlinf.algorithms.utils import build_policy_loss_kwargs
        from rlinf.utils.metric_utils import (
            EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY,
            attach_token_weighted_metrics,
            finalize_token_weighted_metrics,
            pop_token_weighted_metrics,
        )

        # 1. build_policy_loss_kwargs forwards IcePop bounds from algorithm_cfg.
        algo_cfg = OmegaConf.create(
            {
                "loss_type": "actor",
                "importance_sampling_fix": True,
                "importance_sampling_clip": 2.0,
                "importance_sampling_mask_low": 0.5,
                "importance_sampling_mask_high": 2.0,
            }
        )
        kwargs = build_policy_loss_kwargs(
            task_type="reasoning",
            algorithm_cfg=algo_cfg,
            loss_agg_func=lambda vals, m: (vals * m).sum() / m.sum().clamp(min=1),
            logprobs=torch.zeros((1, 4)),
            old_logprobs=torch.zeros((1, 4)),
            advantages=torch.ones((1, 4)),
            loss_mask=torch.ones((1, 4), dtype=torch.bool),
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            rollout_logprobs=torch.zeros((1, 4)),
        )
        assert kwargs["importance_sampling_mask_low"] == 0.5
        assert kwargs["importance_sampling_mask_high"] == 2.0

        # 2. Cross-microbatch aggregation weights post-IcePop means by effective_mask
        # while keeping pre-filter metrics (masked_fraction) weighted by raw_mask.
        mask = torch.ones((1, 4), dtype=torch.bool)
        adv = torch.ones((1, 4))

        def agg(vals, m):
            return (vals * m).sum() / m.sum().clamp(min=1)

        # MB0: 100% masked out by IcePop (exp(-2) ~= 0.135 < 0.5).
        _, m0 = compute_ppo_actor_loss(
            logprobs=torch.full((1, 4), -3.0),
            old_logprobs=torch.full((1, 4), -3.0),
            advantages=adv.clone(),
            loss_mask=mask,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            loss_agg_func=agg,
            rollout_logprobs=torch.full((1, 4), -1.0),
            importance_sampling_fix=True,
            importance_sampling_clip=2.0,
            importance_sampling_mask_low=0.5,
            importance_sampling_mask_high=2.0,
        )
        # MB1: 100% in-band (w = 1.0, ratio = 1.0).
        _, m1 = compute_ppo_actor_loss(
            logprobs=torch.full((1, 4), -1.0),
            old_logprobs=torch.full((1, 4), -1.0),
            advantages=adv.clone(),
            loss_mask=mask,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
            loss_agg_func=agg,
            rollout_logprobs=torch.full((1, 4), -1.0),
            importance_sampling_fix=True,
            importance_sampling_clip=2.0,
            importance_sampling_mask_low=0.5,
            importance_sampling_mask_high=2.0,
        )
        assert EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY in m0
        assert EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY in m1

        # Static-batch tensor path (mask=None) weights only post-IcePop keys and strips
        # the hidden weight key without leaking it into unweighted averages.
        static_m0 = {k: v.clone() for k, v in m0.items()}
        static_m1 = {k: v.clone() for k, v in m1.items()}
        attach_token_weighted_metrics(static_m0)
        attach_token_weighted_metrics(static_m1)
        static_combined = {k: [static_m0[k], static_m1[k]] for k in static_m0}
        static_popped = pop_token_weighted_metrics(static_combined)
        assert EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY not in static_combined
        assert "actor/importance_sampling_masked_fraction" in static_combined
        static_final = finalize_token_weighted_metrics(static_popped)
        assert static_final["actor/importance_sampling_weight"] == pytest.approx(1.0)
        assert static_final["actor/ratio"] == pytest.approx(1.0)
        assert static_final["actor/clipped_ratio"] == pytest.approx(1.0)

        # Embodied FSDP float path (postprocess_loss_metric -> attach_token_weighted_metrics
        # -> append_to_dict -> pop_token_weighted_metrics -> finalize_token_weighted_metrics)
        # aggregates post-IcePop metrics by effective count without leaking the weight key.
        from rlinf.algorithms.registry import policy_loss as registry_policy_loss
        from rlinf.utils.metric_utils import append_to_dict

        emb_cfg = OmegaConf.create(
            {
                "loss_type": "actor",
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.2,
                "importance_sampling_fix": True,
                "importance_sampling_clip": 2.0,
                "importance_sampling_mask_low": 0.5,
                "importance_sampling_mask_high": 2.0,
            }
        )
        emb_metrics: dict[str, list[float]] = {}
        emb_adv = torch.ones((2,), dtype=torch.float32)
        emb_mask = torch.ones((2,), dtype=torch.bool)
        for old_lp in (torch.full((2, 2, 1), -3.0), torch.full((2, 2, 1), -1.0)):
            _, emb_m = registry_policy_loss(
                **build_policy_loss_kwargs(
                    task_type="embodied",
                    algorithm_cfg=emb_cfg,
                    logprobs=old_lp.clone(),
                    old_logprobs=old_lp.clone(),
                    advantages=emb_adv.clone(),
                    loss_mask=emb_mask,
                    rollout_logprobs=torch.full((2, 2, 1), -1.0),
                    logprob_type="token_level",
                    reward_type="chunk_level",
                    single_action_dim=1,
                )
            )
            attach_token_weighted_metrics(emb_m)
            append_to_dict(emb_metrics, emb_m)
        emb_popped = pop_token_weighted_metrics(emb_metrics)
        assert EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY not in emb_metrics
        emb_final = finalize_token_weighted_metrics(emb_popped)
        assert emb_final["actor/importance_sampling_weight"] == pytest.approx(1.0)
        assert emb_final["actor/ratio"] == pytest.approx(1.0)
        assert emb_final["actor/clipped_ratio"] == pytest.approx(1.0)

        attach_token_weighted_metrics(m0, mask)
        attach_token_weighted_metrics(m1, mask)
        combined = {k: [m0[k], m1[k]] for k in m0}
        popped = pop_token_weighted_metrics(combined)
        assert EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY not in combined
        final = finalize_token_weighted_metrics(popped)
        assert final["actor/importance_sampling_weight"] == pytest.approx(1.0)
        assert final["actor/ratio"] == pytest.approx(1.0)
        assert final["actor/clipped_ratio"] == pytest.approx(1.0)
        assert final["actor/importance_sampling_masked_fraction"] == pytest.approx(0.5)

        # All-masked batch produces clean zero defaults without NaN.
        all_masked = {k: [m0[k]] for k in m0}
        final_empty = finalize_token_weighted_metrics(
            pop_token_weighted_metrics(all_masked)
        )
        assert final_empty["actor/importance_sampling_weight"] == 0.0
        assert final_empty["actor/ratio"] == 0.0
        assert final_empty[
            "actor/importance_sampling_masked_fraction"
        ] == pytest.approx(1.0)

        from rlinf.utils.metric_utils import is_token_weighted_metric_key

        assert is_token_weighted_metric_key(
            EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY,
            has_token_weight=False,
            has_eff_weight=True,
        )
        assert is_token_weighted_metric_key(
            "actor/ratio", has_token_weight=False, has_eff_weight=True
        )
        assert not is_token_weighted_metric_key(
            "actor/importance_sampling_masked_fraction",
            has_token_weight=False,
            has_eff_weight=True,
        )
        assert is_token_weighted_metric_key(
            "actor/importance_sampling_masked_fraction",
            has_token_weight=True,
            has_eff_weight=True,
        )

    def test_megatron_worker_reduces_icepop_effective_token_metrics_across_dp(
        self, tmp_path
    ):
        pytest.importorskip("megatron.training")
        mp.spawn(
            _check_dp2_icepop_microbatch_metrics,
            args=(str(tmp_path / "gloo_dp2_icepop_metrics"),),
            nprocs=2,
            join=True,
        )

    def test_multi_dp_group_minibatches_and_scale_alignment(self, tmp_path):
        mp.spawn(
            _multi_dp_group_minibatch_process,
            args=(str(tmp_path / "gloo_rendezvous"),),
            nprocs=2,
            join=True,
        )

    def test_early_stop_imp_ratio_uses_icepop_effective_weight(self, tmp_path):
        pytest.importorskip("megatron.core")
        mp.spawn(
            _early_stop_imp_ratio_icepop_dp_process,
            args=(str(tmp_path / "gloo_early_stop_icepop"),),
            nprocs=2,
            join=True,
        )

    def test_dummy_row_len_respects_tp_cp_and_sequence_parallel(self, monkeypatch):
        pytest.importorskip("megatron.core")
        from rlinf.workers import megatron_worker as mw_mod

        worker = object.__new__(mw_mod.MegatronWorker)
        monkeypatch.setattr(mw_mod.torch.distributed, "is_initialized", lambda: True)
        for tp, cp, sp, expected in (
            (4, 2, True, 16),
            (4, 2, False, 16),
            (4, 1, True, 4),
            (4, 1, False, 1),
        ):
            worker.transformer_config = SimpleNamespace(sequence_parallel=sp)
            monkeypatch.setattr(
                mw_mod.parallel_state,
                "get_tensor_model_parallel_world_size",
                lambda _tp=tp: _tp,
            )
            monkeypatch.setattr(
                mw_mod.parallel_state,
                "get_context_parallel_world_size",
                lambda _cp=cp: _cp,
            )
            assert worker._dummy_row_len() == expected


def _multi_dp_group_minibatch_process(rank: int, init_file: str) -> None:
    from rlinf.algorithms.loss_scales import (
        align_finalized_minibatch_scale,
        group_scale,
    )
    from rlinf.data.schema.actor_batch import partition_group_minibatches

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        dp_group = dist.group.WORLD
        # Rank 0 has 2 groups (4 trajs, 5 rows with 1 compacted multi-row traj);
        # Rank 1 has 1 group (2 trajs, 2 rows), so one minibatch on rank 1 is empty.
        if rank == 0:
            idx_to_traj = [0, 0, 1, 2, 3]
        else:
            idx_to_traj = [0, 1]
        n = len(idx_to_traj)
        batch = {
            "input_ids": [torch.arange(1, 5) for _ in range(n)],
            "attention_mask": [torch.ones(4, dtype=torch.bool) for _ in range(n)],
            "response_mask": [
                torch.tensor([False, False, True, True]) for _ in range(n)
            ],
            "advantages": [torch.ones(4, dtype=torch.float32) for _ in range(n)],
            "loss_scales": [
                torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32)
                for _ in range(n)
            ],
            "idx_to_traj": list(idx_to_traj),
        }
        scale_context = {
            "folding_scale": [],
            "actor_global_batch_size": 3,
            "data_parallel_world_size": 2,
        }
        batch = group_scale(scale_context, batch)
        mbs, traj_counts = partition_group_minibatches(
            batch,
            idx_to_traj=idx_to_traj,
            group_size=2,
            num_splits=2,
            shuffle=False,
            micro_batch_size=1,
            dp_group=dp_group,
            device="cpu",
            min_row_len=8,
            return_traj_counts=True,
        )
        assert len(mbs) == 2
        if rank == 1:
            assert sorted(traj_counts) == [0, 2]
            empty_idx = traj_counts.index(0)
            # Empty bucket is padded from template_batch with CP-safe min_row_len=8 dummy rows.
            assert len(mbs[empty_idx]["input_ids"]) >= 1
            for row in mbs[empty_idx]["attention_mask"]:
                assert row.shape == (8,)
                assert row.all()
            for row in mbs[empty_idx]["response_mask"]:
                assert row.shape == (8,)
                assert not row.any()

        # Both ranks participate in all_reduce(SUM) even when rank 1 has real_local_trajs == 0.
        for mb, local_trajs in zip(mbs, traj_counts, strict=True):
            aligned = align_finalized_minibatch_scale(
                mb,
                real_local_trajs=local_trajs,
                scale_context=scale_context,
                dp_group=dp_group,
                device="cpu",
            )
            m_k = len(aligned["input_ids"])
            t = torch.tensor(float(local_trajs), dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.SUM, group=dp_group)
            g_k = float(t.item())
            if local_trajs > 0:
                expected_gamma = (2.0 * m_k) / g_k
                torch.testing.assert_close(
                    aligned["advantages"][0],
                    torch.full((4,), expected_gamma, dtype=torch.float32),
                )
    finally:
        dist.destroy_process_group()


def _early_stop_imp_ratio_icepop_dp_process(rank: int, init_file: str) -> None:
    from rlinf.algorithms.losses import compute_ppo_actor_loss
    from rlinf.workers.actor import megatron_actor_worker as maw_mod

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    orig_get_dp = maw_mod.parallel_state.get_data_parallel_group
    try:
        dp_group = dist.group.WORLD
        maw_mod.parallel_state.get_data_parallel_group = lambda: dp_group
        actor = object.__new__(maw_mod.MegatronActor)
        actor.cfg = OmegaConf.create(
            {"algorithm": {"loss_type": "actor", "early_stop_imp_ratio": 2.0}}
        )
        warnings: list[str] = []
        actor.log_warning = warnings.append

        mask = torch.ones((1, 4), dtype=torch.bool)
        adv = torch.ones((1, 4), dtype=torch.float32)

        def agg(vals, m):
            return (vals * m).sum() / m.sum().clamp(min=1)

        if rank == 0:
            # All 4 tokens masked out by IcePop (exp(-2) ~= 0.135 < 0.5).
            _, metrics_data = compute_ppo_actor_loss(
                logprobs=torch.full((1, 4), -3.0),
                old_logprobs=torch.full((1, 4), -3.0),
                advantages=adv,
                loss_mask=mask,
                clip_ratio_low=0.2,
                clip_ratio_high=0.2,
                loss_agg_func=agg,
                rollout_logprobs=torch.full((1, 4), -1.0),
                importance_sampling_fix=True,
                importance_sampling_clip=2.0,
                importance_sampling_mask_low=0.5,
                importance_sampling_mask_high=2.0,
            )
        else:
            # All 4 tokens in-band with actor/ratio = exp(1.1) ~= 3.004 > 2.0.
            _, metrics_data = compute_ppo_actor_loss(
                logprobs=torch.full((1, 4), 0.1),
                old_logprobs=torch.full((1, 4), -1.0),
                advantages=adv,
                loss_mask=mask,
                clip_ratio_low=0.2,
                clip_ratio_high=0.2,
                loss_agg_func=agg,
                rollout_logprobs=torch.full((1, 4), -1.0),
                importance_sampling_fix=True,
                importance_sampling_clip=2.0,
                importance_sampling_mask_low=0.5,
                importance_sampling_mask_high=2.0,
            )

        out_loss = actor._apply_early_stop_imp_ratio(
            torch.tensor(1.0), metrics_data, mask
        )
        # Effective-token DP ratio is 3.004 > 2.0 (raw-mask dilution would be 1.502 <= 2.0).
        assert out_loss.item() == 0.0
        assert len(warnings) == 1
    finally:
        maw_mod.parallel_state.get_data_parallel_group = orig_get_dp
        dist.destroy_process_group()


def _check_dp2_icepop_microbatch_metrics(rank: int, init_file: str) -> None:
    import math

    from megatron.core import parallel_state

    from rlinf.algorithms.losses import compute_ppo_actor_loss
    from rlinf.utils.metric_utils import (
        EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY,
        TOKEN_METRIC_WEIGHT_KEY,
    )
    from rlinf.workers.megatron_worker import MegatronWorker

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        worker = MegatronWorker.__new__(MegatronWorker)
        adv = torch.ones((1, 4), dtype=torch.float32)

        def agg(vals, m):
            return (vals * m).sum() / m.sum().clamp(min=1)

        # Rank 0: MB0 all-masked (4 valid, 0 eff), MB1 2 valid/2 eff (w=1.0, ratio=exp(0.2)).
        # Rank 1: MB0 4 valid/4 eff (w=exp(0.5), ratio=1.0), MB1 all-masked (1 valid, 0 eff).
        if rank == 0:
            mb_specs = [
                (
                    torch.full((1, 4), -3.0),
                    torch.full((1, 4), -3.0),
                    torch.full((1, 4), -1.0),
                    torch.tensor([[True, True, True, True]]),
                ),
                (
                    torch.full((1, 4), -0.8),
                    torch.full((1, 4), -1.0),
                    torch.full((1, 4), -1.0),
                    torch.tensor([[True, True, False, False]]),
                ),
            ]
        else:
            mb_specs = [
                (
                    torch.full((1, 4), -0.5),
                    torch.full((1, 4), -0.5),
                    torch.full((1, 4), -1.0),
                    torch.tensor([[True, True, True, True]]),
                ),
                (
                    torch.full((1, 4), 1.0),
                    torch.full((1, 4), 1.0),
                    torch.full((1, 4), -1.0),
                    torch.tensor([[True, False, False, False]]),
                ),
            ]

        expected_ratio = (2.0 * math.exp(0.2) + 4.0 * 1.0) / 6.0
        expected_is_weight = (2.0 * 1.0 + 4.0 * math.exp(0.5)) / 6.0

        for loss_ctx, expected_masked_frac in (
            (None, 0.5),
            (SimpleNamespace(weight_token_metrics=True), 5.0 / 11.0),
        ):
            forward_outputs = []
            for curr_lp, old_lp, roll_lp, mask in mb_specs:
                _, metrics_data = compute_ppo_actor_loss(
                    logprobs=curr_lp,
                    old_logprobs=old_lp,
                    advantages=adv,
                    loss_mask=mask,
                    clip_ratio_low=0.2,
                    clip_ratio_high=0.2,
                    loss_agg_func=agg,
                    rollout_logprobs=roll_lp,
                    importance_sampling_fix=True,
                    importance_sampling_clip=2.0,
                    importance_sampling_mask_low=0.5,
                    importance_sampling_mask_high=2.0,
                )
                worker._reduce_microbatch_metrics(metrics_data, mask, loss_ctx)
                forward_outputs.append(metrics_data)

            outputs = worker._process_fwd_bwd_outputs(
                forward_outputs, forward_only=False
            )
            assert TOKEN_METRIC_WEIGHT_KEY not in outputs
            assert EFFECTIVE_TOKEN_METRIC_WEIGHT_KEY not in outputs
            assert outputs["actor/ratio"] == pytest.approx(expected_ratio, abs=1e-5)
            assert outputs["actor/importance_sampling_weight"] == pytest.approx(
                expected_is_weight, abs=1e-5
            )
            assert outputs[
                "actor/importance_sampling_masked_fraction"
            ] == pytest.approx(expected_masked_frac, abs=1e-5)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()

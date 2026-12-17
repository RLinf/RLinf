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

"""Assembly of one group's payload into a training result, on the read side.

The payload carries the engine view (what was sent and generated, per
call); the finalize part carries the agent's verdicts (kept lengths,
per-trajectory rewards, continuity). This module turns the two into one
:class:`DynamicRolloutResult` in the layout every turn's generate call
produces one sequence — the layout the agent loop's
``get_rollout_result`` produced on the channel path.
"""

from typing import Any, Callable, Optional

from omegaconf import DictConfig, OmegaConf

from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupDelivery,
    RolloutResult,
)
from rlinf.scheduler import Channel
from rlinf.workers.rollout.session_server.multimodal_assembly import (
    assemble_multimodal_trajectory,
)
from rlinf.workers.rollout.session_server.payload import (
    GroupPayload,
    PayloadPart,
    payload_channel_for,
)

__all__ = [
    "assemble_group_payload",
    "receive_rollout_result",
    "verify_group_assembly",
]

# Compared against the agent-side reference, field by field. The version
# fields stay out: the reference carries None for them (the agent never saw
# per-sequence versions), so comparing them would only test the None.
_COMPARED_FIELDS = (
    "num_sequence",
    "group_size",
    "idx_to_traj",
    "input_ids",
    "prompt_lengths",
    "response_lengths",
    "rollout_logprobs",
    "rewards",
    "is_end",
    "extra_fields_train",
)


def assemble_group_payload(
    payload: GroupPayload,
    return_logprobs: bool,
    *,
    expect_topk: bool = False,
    processor: Any = None,
    processor_factory: Optional[Callable[[], Any]] = None,
    response_budget: Optional[int] = None,
    pixel_dtype: Optional[str] = None,
    image_processor_device: Optional[str] = None,
) -> DynamicRolloutResult:
    """Assemble one group's parts into a `DynamicRolloutResult`.

    For token-ID payloads, produces one sequence per generate call: the
    sequence's input is the call's input ids followed by the kept part of its
    output, its logprobs and length fields sliced the same way, its reward the
    trajectory's reward from the finalize part, and its weight versions the
    call's ``version_start`` and ``weight_version``.

    When a group carries multimodal / text-mode ``delta_text`` parts,
    delegates per-trajectory folding to
    :func:`~rlinf.workers.rollout.session_server.multimodal_assembly.assemble_multimodal_trajectory`
    to produce one episode sequence per trajectory with a multi-turn
    ``response_mask``, concatenated ``multi_modal_inputs``, and aligned
    ``rollout_logprobs``.

    Args:
        payload: The group's emitted container: the per-turn parts and the
            finalize part.
        return_logprobs: Whether the result must carry per-token logprobs;
            the parts must then have recorded them.
        expect_topk: Whether the result must carry per-token top-K candidate
            ids and logprobs; when False, top-K fields are still assembled if
            recorded consistently across all trained turns.
        processor: HuggingFace multimodal processor used to tokenize
            incremental ``delta_text`` / ``image_data`` turns on read-side
            assembly.
        response_budget: Optional episode token budget forwarded to
            ``IncrementalEpisodeTokens`` when assembling multimodal turns
            (``None`` keeps replay unbounded).
        pixel_dtype: Optional target dtype precision for assembled
            ``pixel_values`` tensors.
        image_processor_device: Device for image preprocessing during replay.
            Leave unset to keep the processor default.

    Returns:
        The assembled result, without group identity — the caller sets it
        from the delivery it fetched the payload for.
    """
    finalize_parts = [part for part in payload.parts if part.last]
    assert len(finalize_parts) == 1, (
        f"a group payload must hold exactly one finalize part, group "
        f"{payload.group_id} has {len(finalize_parts)}"
    )
    finalize = finalize_parts[0]
    verdicts = finalize.verdicts
    assert verdicts is not None, (
        f"the finalize part of group {payload.group_id} carries no verdicts"
    )
    assert finalize.rewards is not None, (
        f"the finalize part of group {payload.group_id} carries no rewards"
    )

    parts = sorted(
        (part for part in payload.parts if not part.last),
        key=lambda part: (part.traj_index, part.turn_index),
    )
    turns_by_traj: dict[int, list[PayloadPart]] = {}
    for part in parts:
        turns_by_traj.setdefault(part.traj_index, []).append(part)

    any_multimodal = any(part.delta_text is not None for part in parts)

    idx_to_traj: list[int] = []
    prompt_lengths: list[int] = []
    response_lengths: list[int] = []
    input_ids: list[list[int]] = []
    rollout_logprobs = [] if return_logprobs else None
    rollout_topk_ids: Optional[list[list[list[int]]]] = [] if expect_topk else None
    rollout_topk_logprobs: Optional[list[list[list[float]]]] = (
        [] if expect_topk else None
    )
    response_mask: Optional[list[list[bool]]] = [] if any_multimodal else None
    multi_modal_inputs: list[Optional[dict[str, Any]]] = []
    is_end: list[bool] = []
    rewards: list[Any] = []
    version_start: list[int] = []
    version_end: list[int] = []

    extra_fields_train: dict[str, list] = {}
    declared_fields = None
    for traj_index in sorted(verdicts):
        verdict = verdicts[traj_index]
        traj_parts = turns_by_traj.get(traj_index, [])
        assert [part.turn_index for part in traj_parts] == list(
            range(len(traj_parts))
        ), (
            f"trajectory {traj_index} of group {payload.group_id} has turn "
            f"indexes {[part.turn_index for part in traj_parts]}, expected "
            f"consecutive from 0"
        )
        kept_lens = verdict["kept_lens"]
        continues_prev = verdict["continues_prev"]
        ended = verdict["is_end"]
        dropped = verdict.get("not_training") or {}
        traj_fields = verdict.get("extra_fields_train", {})
        names = set(traj_fields)
        if declared_fields is None:
            declared_fields = names
        assert names == declared_fields, (
            f"the trajectories of group {payload.group_id} declare different "
            f"extra_fields_train names: {sorted(names)} vs "
            f"{sorted(declared_fields)}"
        )
        traj_is_multimodal = any(part.delta_text is not None for part in traj_parts)
        trained_turns = [part for part in traj_parts if part.turn_index not in dropped]
        if traj_is_multimodal:
            if any(part.delta_text is None for part in traj_parts):
                raise ValueError(
                    f"trajectory {traj_index} of group {payload.group_id} mixes "
                    "multimodal delta_text turns with token-ID turns"
                )
            for dropped_index in sorted(dropped):
                if int(dropped_index) < len(traj_parts) - 1:
                    raise ValueError(
                        f"trajectory {traj_index} of group {payload.group_id} "
                        f"dropped non-final turn {dropped_index} in stateless "
                        "multimodal mode"
                    )
            if not trained_turns:
                continue
            is_tito_traj = bool(trained_turns[0].input_ids)
            needs_processor = (not is_tito_traj) or any(
                bool(part.image_data) for part in trained_turns
            )
            if needs_processor and processor is None and processor_factory is not None:
                processor = processor_factory()
            seq = assemble_multimodal_trajectory(
                payload.group_id,
                traj_index,
                trained_turns,
                kept_lens,
                ended,
                finalize.rewards[traj_index],
                return_logprobs,
                processor,
                response_budget=response_budget,
                pixel_dtype=pixel_dtype,
                image_processor_device=image_processor_device,
                expect_topk=rollout_topk_ids is not None,
            )
            for name, values in traj_fields.items():
                assert len(values) == 1, (
                    f"extra_fields_train {name!r} of multimodal trajectory "
                    f"{traj_index} in group {payload.group_id} covers "
                    f"{len(values)} sequences, expected 1"
                )
                extra_fields_train.setdefault(name, []).append(values[0])
            idx_to_traj.append(traj_index)
            input_ids.append(seq["input_ids"])
            prompt_lengths.append(seq["prompt_length"])
            response_lengths.append(seq["response_length"])
            assert response_mask is not None
            response_mask.append(seq["response_mask"])
            if return_logprobs:
                assert rollout_logprobs is not None
                rollout_logprobs.append(seq["rollout_logprobs"])
            if seq["rollout_topk_ids"] is not None:
                if rollout_topk_ids is None:
                    assert len(idx_to_traj) == 1, (
                        f"group {payload.group_id} has inconsistent topk_ids "
                        "presence across trajectories"
                    )
                    rollout_topk_ids = []
                    rollout_topk_logprobs = []
                assert rollout_topk_logprobs is not None
                rollout_topk_ids.append(seq["rollout_topk_ids"])
                rollout_topk_logprobs.append(seq["rollout_topk_logprobs"])
            elif rollout_topk_ids is not None:
                raise AssertionError(
                    f"trajectory {traj_index} of group {payload.group_id} is "
                    "missing topk_ids / topk_logprobs"
                )
            multi_modal_inputs.append(seq["multi_modal_inputs"])
            is_end.append(seq["is_end"])
            rewards.append(seq["reward"])
            version_start.append(seq["version_start"])
            version_end.append(seq["version_end"])
            continue
        for name, values in traj_fields.items():
            assert len(values) == len(trained_turns), (
                f"extra_fields_train {name!r} of trajectory {traj_index} in "
                f"group {payload.group_id} covers {len(values)} turns, the "
                f"payload holds {len(trained_turns)} non-dropped turns"
            )
            extra_fields_train.setdefault(name, []).extend(values)
        previous: PayloadPart | None = None
        previous_kept: int | None = None
        for part in trained_turns:
            kept = kept_lens.get(part.turn_index)
            assert kept is not None, (
                f"trajectory {traj_index} turn {part.turn_index} of group "
                f"{payload.group_id} has no declared kept length"
            )
            if previous is not None and continues_prev[part.turn_index]:
                # Cheap re-check of the write side's classification: a turn
                # declared continuous must start with the previous call's
                # input followed by its kept output.
                expected_prefix = (
                    previous.input_ids + previous.output_ids[:previous_kept]
                )
                assert part.input_ids[: len(expected_prefix)] == expected_prefix, (
                    f"trajectory {traj_index} turn {part.turn_index} of group "
                    f"{payload.group_id} is declared continuous but does not "
                    f"start with the previous call's input plus its kept "
                    f"output: starts with {part.input_ids[: len(expected_prefix)]!r}, "
                    f"expected {expected_prefix!r}"
                )
            previous = part
            previous_kept = kept

            response_ids = part.output_ids[:kept]
            idx_to_traj.append(traj_index)
            input_ids.append(part.input_ids + response_ids)
            prompt_lengths.append(len(part.input_ids))
            response_lengths.append(kept)
            if response_mask is not None:
                response_mask.append([False] * len(part.input_ids) + [True] * kept)
            multi_modal_inputs.append(None)
            if return_logprobs:
                assert part.logprobs is not None, (
                    f"trajectory {traj_index} turn {part.turn_index} of group "
                    f"{payload.group_id} has no logprobs but the result must "
                    f"carry them"
                )
                rollout_logprobs.append(part.logprobs[:kept])
            has_part_topk = part.topk_ids is not None and part.topk_logprobs is not None
            assert (part.topk_ids is None) == (part.topk_logprobs is None), (
                f"trajectory {traj_index} turn {part.turn_index} of group "
                f"{payload.group_id} has mismatched topk_ids / topk_logprobs presence"
            )
            if has_part_topk:
                assert len(part.topk_ids) >= kept and len(part.topk_logprobs) >= kept, (
                    f"trajectory {traj_index} turn {part.turn_index} of group "
                    f"{payload.group_id} has top-K length "
                    f"{len(part.topk_ids)}/{len(part.topk_logprobs)} < kept {kept}"
                )
                if rollout_topk_ids is None:
                    assert len(idx_to_traj) == 1, (
                        f"group {payload.group_id} has inconsistent topk_ids "
                        "presence across turns"
                    )
                    rollout_topk_ids = []
                    rollout_topk_logprobs = []
                assert rollout_topk_logprobs is not None
                rollout_topk_ids.append(part.topk_ids[:kept])
                rollout_topk_logprobs.append(part.topk_logprobs[:kept])
            elif rollout_topk_ids is not None:
                raise AssertionError(
                    f"trajectory {traj_index} turn {part.turn_index} of group "
                    f"{payload.group_id} is missing topk_ids / topk_logprobs"
                )
            is_end.append(ended[part.turn_index])
            rewards.append(finalize.rewards[traj_index])
            version_start.append(part.version_start)
            version_end.append(part.weight_version)

    for name, values in extra_fields_train.items():
        assert len(values) == len(idx_to_traj), (
            f"extra_fields_train {name!r} of group {payload.group_id} covers "
            f"{len(values)} sequences, the payload holds {len(idx_to_traj)}"
        )
    resolved_mm_inputs = (
        multi_modal_inputs
        if any(item is not None for item in multi_modal_inputs)
        else None
    )
    return DynamicRolloutResult(
        num_sequence=len(idx_to_traj),
        group_size=len(verdicts),
        idx_to_traj=idx_to_traj,
        prompt_lengths=prompt_lengths,
        response_lengths=response_lengths,
        input_ids=input_ids,
        rollout_logprobs=rollout_logprobs,
        rollout_topk_ids=rollout_topk_ids,
        rollout_topk_logprobs=rollout_topk_logprobs,
        is_end=is_end,
        rewards=rewards,
        version_start=version_start or None,
        version_end=version_end or None,
        extra_fields_train=extra_fields_train,
        response_mask=response_mask,
        multi_modal_inputs=resolved_mm_inputs,
    )


def verify_group_assembly(result: DynamicRolloutResult, verify: dict, cfg) -> None:
    """Compare an assembled result against the agent-side reference.

    The reference rode with the group's last close; the finalize part
    carried it together with the sampling params the server forwarded.
    Every compared field must match exactly, and each forwarded param set
    must equal the config defaults merged with the caller's per-turn
    override — a mismatch means the two paths would train on different
    data or sample from different distributions. A disagreement fails an
    assert naming the field or the call.

    Args:
        result: The payload-assembled result.
        verify: The finalize part's verify record: ``result`` (the
            reference fields), ``caller_sampling_params`` and
            ``merged_sampling_params``, each mapping trajectory to the
            per-turn param dicts.
        cfg: The run config; its sampling-params block, resolved the same
            way a rollout worker resolves it, is merged over the caller's
            overrides to build the expectation.
    """
    reference = verify["result"]
    for field in _COMPARED_FIELDS:
        expected = reference[field]
        actual = getattr(result, field)
        assert actual == expected, (
            f"assembled {field} disagrees with the agent reference: "
            f"assembled {actual!r}, reference {expected!r}"
        )
    # Imported here: the sglang worker module is only importable where the
    # rollout stack is installed, and this check never runs without it.
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    defaults = SGLangWorker.get_default_sampling_params(cfg)
    caller = {
        int(traj): turns for traj, turns in verify["caller_sampling_params"].items()
    }
    forwarded = {
        int(traj): turns for traj, turns in verify["merged_sampling_params"].items()
    }
    assert set(caller) == set(forwarded), (
        f"the verify record's caller and forwarded sampling params cover "
        f"different trajectories: caller {sorted(caller)}, forwarded "
        f"{sorted(forwarded)}"
    )
    for traj, caller_turns in caller.items():
        forwarded_turns = forwarded[traj]
        assert len(caller_turns) == len(forwarded_turns), (
            f"trajectory {traj} declared {len(caller_turns)} generate calls "
            f"but the server forwarded {len(forwarded_turns)}"
        )
        for turn_index, (asked, got) in enumerate(zip(caller_turns, forwarded_turns)):
            expected = dict(defaults)
            if asked is not None:
                expected.update(asked)
            assert got == expected, (
                f"sampling params forwarded for trajectory {traj} turn "
                f"{turn_index} disagree with the config defaults merged "
                f"with the caller's override: forwarded {got!r}, expected "
                f"{expected!r}"
            )


def receive_rollout_result(
    channel: Channel,
    payload_channels: Optional[list[Channel]],
    cfg: DictConfig,
    *,
    processor: Any = None,
    processor_factory: Optional[Callable[[], Any]] = None,
    response_budget: Optional[int] = None,
    pixel_dtype: Optional[str] = None,
) -> RolloutResult | DynamicRolloutResult:
    """Fetch one rollout result from ``channel``, assembling a GroupDelivery if needed.

    Inline results pass through unchanged. For a :class:`GroupDelivery`, the
    payload is fetched from its payload channel, removed from that key,
    assembled into a :class:`DynamicRolloutResult`, and verified when the
    finalize part carries a verify record.
    """
    result = channel.get()
    if not isinstance(result, GroupDelivery):
        return result
    assert payload_channels is not None, (
        "a group arrived as a GroupDelivery but no payload channels were "
        "passed to run_training: run_training must receive them when the "
        "session server is enabled."
    )
    payload_channel = payload_channel_for(result.payload_ref.locator, payload_channels)
    payload = payload_channel.get(key=result.payload_ref.key)
    # Remove the now-empty keyed queue; the synchronous get above has already
    # consumed the single delivery for this group.
    payload_channel.remove_key(key=result.payload_ref.key, async_op=True)
    rollout_cfg = cfg.get("rollout", None)
    return_logprobs = (
        bool(rollout_cfg.return_logprobs)
        if rollout_cfg is not None
        and rollout_cfg.get("return_logprobs", None) is not None
        else not cfg.algorithm.recompute_logprobs
    )
    expect_topk = bool(
        int(OmegaConf.select(cfg, "session_server.topk_log_probs", default=0) or 0) > 0
        or OmegaConf.select(cfg, "algorithm.score_centering", default=False)
    )
    if pixel_dtype is None:
        pixel_dtype = OmegaConf.select(cfg, "data.pixel_dtype", default=None)
    assembled = assemble_group_payload(
        payload,
        return_logprobs,
        expect_topk=expect_topk,
        processor=processor,
        processor_factory=processor_factory,
        response_budget=response_budget,
        pixel_dtype=pixel_dtype,
        image_processor_device=OmegaConf.select(cfg, "data.image_processor_device"),
    )
    assembled.group_id = result.group_id
    assembled.task_name = result.task_name
    verify = next(part.verify for part in payload.parts if part.last)
    if verify is not None:
        verify_group_assembly(assembled, verify, cfg)
    return assembled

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
:class:`DynamicRolloutResult`, either one sequence per turn or merged into
continuous segments split wherever ``continues_prev`` is False (shared by
text and multimodal rollouts).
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
    expand_segment_multimodal_inputs,
)
from rlinf.workers.rollout.session_server.payload import (
    GroupPayload,
    PayloadPart,
    load_group_payload,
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


def _payload_has_chat_images(payload: GroupPayload) -> bool:
    """Return True when the group payload carries token-ID multimodal image blobs or hashes."""
    if payload.image_blobs:
        return True
    return any(not part.last and bool(part.image_hashes) for part in payload.parts)


def _check_turn_continuity(
    previous: PayloadPart,
    previous_kept: int,
    part: PayloadPart,
    traj_index: int,
    group_id: int,
) -> None:
    """Re-verify token and multimodal prefix continuity for a continuous turn."""
    expected_prefix = previous.input_ids + previous.output_ids[:previous_kept]
    assert part.input_ids[: len(expected_prefix)] == expected_prefix, (
        f"trajectory {traj_index} turn {part.turn_index} of group "
        f"{group_id} is declared continuous but does not "
        f"start with the previous call's input plus its kept "
        f"output: starts with {part.input_ids[: len(expected_prefix)]!r}, "
        f"expected {expected_prefix!r}"
    )
    prev_hashes = previous.image_hashes or []
    cur_hashes = part.image_hashes or []
    if prev_hashes or cur_hashes:
        assert (
            len(cur_hashes) >= len(prev_hashes)
            and cur_hashes[: len(prev_hashes)] == prev_hashes
        ), (
            f"trajectory {traj_index} turn {part.turn_index} of group "
            f"{group_id} is declared continuous but its image prefix "
            f"disagrees with the previous turn"
        )


def _split_continuous_segments(
    trained_turns: list[tuple[PayloadPart, int]],
    continues_prev: list[bool],
) -> list[list[tuple[PayloadPart, int]]]:
    """Partition a trajectory's trained turns into maximal continuous segments."""
    segments: list[list[tuple[PayloadPart, int]]] = []
    for part, kept in trained_turns:
        if not segments or not continues_prev[part.turn_index]:
            segments.append([(part, kept)])
        else:
            segments[-1].append((part, kept))
    return segments


def _extract_part_topk(
    part: PayloadPart,
    kept: int,
    traj_index: int,
    group_id: int,
) -> Optional[tuple[list[list[int]], list[list[float]]]]:
    """Validate and slice one turn's optional top-K candidate ids and logprobs."""
    assert (part.topk_ids is None) == (part.topk_logprobs is None), (
        f"trajectory {traj_index} turn {part.turn_index} of group "
        f"{group_id} has mismatched topk_ids / topk_logprobs presence"
    )
    if part.topk_ids is None or part.topk_logprobs is None:
        return None
    assert len(part.topk_ids) >= kept and len(part.topk_logprobs) >= kept, (
        f"trajectory {traj_index} turn {part.turn_index} of group "
        f"{group_id} has top-K length "
        f"{len(part.topk_ids)}/{len(part.topk_logprobs)} < kept {kept}"
    )
    return part.topk_ids[:kept], part.topk_logprobs[:kept]


def assemble_group_payload(
    payload: GroupPayload,
    return_logprobs: bool,
    *,
    expect_topk: bool = False,
    merge_continuous_turns: str | bool = "auto",
    processor: Any = None,
    processor_factory: Optional[Callable[[], Any]] = None,
    response_budget: Optional[int] = None,
    pixel_dtype: Any = None,
    image_processor_device: Optional[str] = None,
    image_cache: Any = None,
) -> DynamicRolloutResult:
    """Assemble one group's parts into a `DynamicRolloutResult`.

    For token-ID payloads, when ``merge_continuous_turns`` resolves to False
    (default for pure text and always forced when a ``verify`` record is
    present), each generate call produces one sequence. When it resolves to
    True (default for span-aligned multimodal groups, or opt-in for pure text),
    consecutive turns with ``continues_prev=True`` are merged into one
    continuous segment with an exact interleaved ``response_mask``, aligned
    ``rollout_logprobs``, and reconstructed ``multi_modal_inputs``.

    When a group carries multimodal / text-mode ``delta_text`` parts,
    delegates per-trajectory folding to
    :func:`~rlinf.workers.rollout.session_server.multimodal_assembly.assemble_multimodal_trajectory`.

    Args:
        payload: The group's emitted container: the per-turn parts, the
            finalize part, and optional deduplicated ``image_blobs``.
        return_logprobs: Whether the result must carry per-token logprobs;
            the parts must then have recorded them.
        expect_topk: Whether the result must carry per-token top-K candidate
            ids and logprobs; when False, top-K fields are still assembled if
            recorded consistently across all trained turns.
        merge_continuous_turns: ``"auto"`` (merge span-aligned multimodal
            groups, keep text per-turn), ``True`` (merge continuous segments
            for both text and multimodal), or ``False`` (one sequence per turn).
        processor: HuggingFace multimodal processor used for multimodal
            read-side assembly.
        processor_factory: Optional lazy factory for loading ``processor``
            only when a group actually contains images.
        response_budget: Optional episode token budget forwarded to
            ``IncrementalEpisodeTokens`` when assembling ``delta_text`` turns.
        pixel_dtype: Optional target dtype (or precision string) for assembled
            ``pixel_values`` tensors.
        image_processor_device: Device for image preprocessing during replay.
            Leave unset to keep the processor default.
        image_cache: Optional LRU cache for CPU image preprocessing.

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

    any_delta_multimodal = any(part.delta_text is not None for part in parts)
    has_chat_images = _payload_has_chat_images(payload)
    image_blobs = payload.image_blobs or {}
    if has_chat_images and image_cache is None:
        image_cache = {}
    if finalize.verify is not None:
        do_merge = False
    elif merge_continuous_turns == "auto":
        do_merge = has_chat_images
    else:
        do_merge = bool(merge_continuous_turns)

    idx_to_traj: list[int] = []
    prompt_lengths: list[int] = []
    response_lengths: list[int] = []
    input_ids: list[list[int]] = []
    rollout_logprobs = [] if return_logprobs else None
    rollout_topk_ids: Optional[list[list[list[int]]]] = [] if expect_topk else None
    rollout_topk_logprobs: Optional[list[list[list[float]]]] = (
        [] if expect_topk else None
    )
    response_mask: Optional[list[list[bool]]] = (
        [] if (any_delta_multimodal or do_merge) else None
    )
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
        trained_parts = [part for part in traj_parts if part.turn_index not in dropped]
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
            if not trained_parts:
                continue
            is_tito_traj = bool(trained_parts[0].input_ids)
            needs_processor = (not is_tito_traj) or any(
                bool(part.image_data) for part in trained_parts
            )
            if needs_processor and processor is None and processor_factory is not None:
                processor = processor_factory()
            seq = assemble_multimodal_trajectory(
                payload.group_id,
                traj_index,
                trained_parts,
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
            assert len(values) == len(trained_parts), (
                f"extra_fields_train {name!r} of trajectory {traj_index} in "
                f"group {payload.group_id} covers {len(values)} turns, the "
                f"payload holds {len(trained_parts)} non-dropped turns"
            )

        trained_turns: list[tuple[PayloadPart, int]] = []
        previous: PayloadPart | None = None
        previous_kept: int | None = None
        for part in trained_parts:
            kept = kept_lens.get(part.turn_index)
            assert kept is not None, (
                f"trajectory {traj_index} turn {part.turn_index} of group "
                f"{payload.group_id} has no declared kept length"
            )
            if previous is not None and continues_prev[part.turn_index]:
                assert previous_kept is not None
                _check_turn_continuity(
                    previous, previous_kept, part, traj_index, payload.group_id
                )
            previous = part
            previous_kept = kept
            trained_turns.append((part, kept))

        if (
            has_chat_images
            and processor is None
            and processor_factory is not None
            and any(part.image_hashes for part, _ in trained_turns)
        ):
            processor = processor_factory()

        if not do_merge:
            for name, values in traj_fields.items():
                extra_fields_train.setdefault(name, []).extend(values)
            for part, kept in trained_turns:
                response_ids = part.output_ids[:kept]
                seq_ids = part.input_ids + response_ids
                turn_prompt_len = len(part.input_ids)
                turn_mask = (
                    [False] * turn_prompt_len + [True] * kept
                    if response_mask is not None
                    else None
                )
                turn_logprobs: Optional[list[float]] = None
                if return_logprobs:
                    assert part.logprobs is not None, (
                        f"trajectory {traj_index} turn {part.turn_index} of group "
                        f"{payload.group_id} has no logprobs but the result must "
                        f"carry them"
                    )
                    turn_logprobs = list(part.logprobs[:kept])
                mm_inputs: Optional[dict[str, Any]] = None
                if has_chat_images:
                    (
                        seq_ids,
                        turn_prompt_len,
                        turn_mask,
                        turn_logprobs,
                        mm_inputs,
                    ) = expand_segment_multimodal_inputs(
                        seq_ids,
                        turn_prompt_len,
                        turn_mask,
                        turn_logprobs,
                        part,
                        image_blobs,
                        processor,
                        pixel_dtype=pixel_dtype,
                        image_processor_device=image_processor_device,
                        image_cache=image_cache,
                    )
                idx_to_traj.append(traj_index)
                input_ids.append(seq_ids)
                prompt_lengths.append(turn_prompt_len)
                response_lengths.append(len(seq_ids) - turn_prompt_len)
                if response_mask is not None:
                    assert turn_mask is not None
                    response_mask.append(turn_mask)
                multi_modal_inputs.append(mm_inputs)
                if return_logprobs:
                    assert turn_logprobs is not None
                    rollout_logprobs.append(turn_logprobs)
                part_topk = _extract_part_topk(part, kept, traj_index, payload.group_id)
                if part_topk is not None:
                    if rollout_topk_ids is None:
                        assert len(idx_to_traj) == 1, (
                            f"group {payload.group_id} has inconsistent topk_ids "
                            "presence across turns"
                        )
                        rollout_topk_ids = []
                        rollout_topk_logprobs = []
                    assert rollout_topk_logprobs is not None
                    rollout_topk_ids.append(part_topk[0])
                    rollout_topk_logprobs.append(part_topk[1])
                elif rollout_topk_ids is not None:
                    raise AssertionError(
                        f"trajectory {traj_index} turn {part.turn_index} of group "
                        f"{payload.group_id} is missing topk_ids / topk_logprobs"
                    )
                is_end.append(ended[part.turn_index])
                rewards.append(finalize.rewards[traj_index])
                version_start.append(part.version_start)
                version_end.append(part.weight_version)
            continue

        # Unified continuous-segment assembly (shared by text and multimodal).
        segments = _split_continuous_segments(trained_turns, continues_prev)
        turn_cursor = 0
        for segment in segments:
            first_part, _ = segment[0]
            last_part, last_kept = segment[-1]
            seq_ids = last_part.input_ids + last_part.output_ids[:last_kept]
            seq_len = len(seq_ids)
            seg_prompt_len = len(first_part.input_ids)
            seg_response_len = seq_len - seg_prompt_len
            seg_mask = [False] * seq_len
            seg_logprobs = [0.0] * seg_response_len if return_logprobs else None
            seg_topk_ids: Optional[list[list[int]]] = (
                [] if rollout_topk_ids is not None else None
            )
            seg_topk_logprobs: Optional[list[list[float]]] = (
                [] if rollout_topk_ids is not None else None
            )

            for seg_pos, (part, kept) in enumerate(segment):
                resp_start = len(part.input_ids)
                resp_end = resp_start + kept
                assert resp_end <= seq_len, (
                    f"segment response span [{resp_start}, {resp_end}) exceeds "
                    f"sequence length {seq_len} in group {payload.group_id}"
                )
                assert seq_ids[resp_start:resp_end] == part.output_ids[:kept], (
                    f"segment tokens at [{resp_start}, {resp_end}) disagree with "
                    f"turn {part.turn_index} output in group {payload.group_id}"
                )
                assert not any(seg_mask[resp_start:resp_end]), (
                    f"overlapping response spans at turn {part.turn_index} "
                    f"in group {payload.group_id}"
                )
                for pos in range(resp_start, resp_end):
                    seg_mask[pos] = True
                if return_logprobs:
                    assert part.logprobs is not None, (
                        f"trajectory {traj_index} turn {part.turn_index} of group "
                        f"{payload.group_id} has no logprobs but the result must "
                        f"carry them"
                    )
                    assert len(part.logprobs) >= kept, (
                        f"trajectory {traj_index} turn {part.turn_index} has "
                        f"{len(part.logprobs)} logprobs, expected at least {kept}"
                    )
                    rel_start = resp_start - seg_prompt_len
                    seg_logprobs[rel_start : rel_start + kept] = part.logprobs[:kept]
                part_topk = _extract_part_topk(part, kept, traj_index, payload.group_id)
                if part_topk is not None:
                    if seg_topk_ids is None:
                        assert seg_pos == 0, (
                            f"trajectory {traj_index} of group {payload.group_id} "
                            "has inconsistent topk_ids presence across turns"
                        )
                        seg_topk_ids = []
                        seg_topk_logprobs = []
                    assert seg_topk_logprobs is not None
                    seg_topk_ids.extend(part_topk[0])
                    seg_topk_logprobs.extend(part_topk[1])
                elif seg_topk_ids is not None:
                    raise AssertionError(
                        f"trajectory {traj_index} turn {part.turn_index} of group "
                        f"{payload.group_id} is missing topk_ids / topk_logprobs"
                    )

            seg_mm_inputs: Optional[dict[str, Any]] = None
            if has_chat_images:
                (
                    seq_ids,
                    seg_prompt_len,
                    expanded_seg_mask,
                    seg_logprobs,
                    seg_mm_inputs,
                ) = expand_segment_multimodal_inputs(
                    seq_ids,
                    seg_prompt_len,
                    seg_mask,
                    seg_logprobs,
                    last_part,
                    image_blobs,
                    processor,
                    pixel_dtype=pixel_dtype,
                    image_processor_device=image_processor_device,
                    image_cache=image_cache,
                )
                assert expanded_seg_mask is not None
                seg_mask = expanded_seg_mask
                seg_response_len = len(seq_ids) - seg_prompt_len
            idx_to_traj.append(traj_index)
            input_ids.append(seq_ids)
            prompt_lengths.append(seg_prompt_len)
            response_lengths.append(seg_response_len)
            assert response_mask is not None
            response_mask.append(seg_mask)
            if return_logprobs:
                assert seg_logprobs is not None
                rollout_logprobs.append(seg_logprobs)
            if seg_topk_ids is not None:
                if rollout_topk_ids is None:
                    assert len(idx_to_traj) == 1, (
                        f"group {payload.group_id} has inconsistent topk_ids "
                        "presence across segments"
                    )
                    rollout_topk_ids = []
                    rollout_topk_logprobs = []
                assert rollout_topk_logprobs is not None
                assert seg_topk_logprobs is not None
                rollout_topk_ids.append(seg_topk_ids)
                rollout_topk_logprobs.append(seg_topk_logprobs)
            elif rollout_topk_ids is not None:
                raise AssertionError(
                    f"trajectory {traj_index} of group {payload.group_id} is "
                    "missing topk_ids / topk_logprobs"
                )
            multi_modal_inputs.append(seg_mm_inputs)
            is_end.append(bool(ended[last_part.turn_index]))
            rewards.append(finalize.rewards[traj_index])
            version_start.append(min(p.version_start for p, _ in segment))
            version_end.append(max(p.weight_version for p, _ in segment))
            last_turn_pos = turn_cursor + len(segment) - 1
            for name, values in traj_fields.items():
                extra_fields_train.setdefault(name, []).append(values[last_turn_pos])
            turn_cursor += len(segment)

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
    processor_cache: Optional[dict[str, Any]] = None,
    response_budget: Optional[int] = None,
    pixel_dtype: Any = None,
    image_cache: Any = None,
) -> RolloutResult | DynamicRolloutResult:
    """Fetch one rollout result from ``channel``, assembling a GroupDelivery if needed.

    Inline results pass through unchanged. For a :class:`GroupDelivery`, the
    payload is fetched from its payload channel (materializing and unlinking
    any offloaded file), removed from that key, assembled into a
    :class:`DynamicRolloutResult`, and verified when the finalize part carries
    a verify record.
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
    raw_payload = payload_channel.get(key=result.payload_ref.key)
    # Remove the now-empty keyed queue; the synchronous get above has already
    # consumed the single delivery for this group.
    payload_channel.remove_key(key=result.payload_ref.key, async_op=True)
    payload = load_group_payload(raw_payload)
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
    if _payload_has_chat_images(payload):
        if processor is None and processor_factory is None:
            if processor_cache is not None and "processor" in processor_cache:
                processor = processor_cache["processor"]
            else:
                from rlinf.utils.multimodal import load_multimodal_processor

                processor = load_multimodal_processor(cfg)
                if processor_cache is not None:
                    processor_cache["processor"] = processor
            if image_cache is None and processor_cache is not None:
                image_cache = processor_cache.setdefault("image_cache", {})
        if pixel_dtype is None:
            pixel_dtype = OmegaConf.select(cfg, "actor.model.precision", default=None)
            if pixel_dtype is None:
                pixel_dtype = OmegaConf.select(
                    cfg, "rollout.model.precision", default=None
                )
    merge_setting = OmegaConf.select(
        cfg, "session_server.merge_continuous_turns", default="auto"
    )
    assembled = assemble_group_payload(
        payload,
        return_logprobs,
        expect_topk=expect_topk,
        merge_continuous_turns=merge_setting,
        processor=processor,
        processor_factory=processor_factory,
        response_budget=response_budget,
        pixel_dtype=pixel_dtype,
        image_processor_device=OmegaConf.select(cfg, "data.image_processor_device"),
        image_cache=image_cache,
    )
    assembled.group_id = result.group_id
    assembled.task_name = result.task_name
    verify = next(part.verify for part in payload.parts if part.last)
    if verify is not None:
        verify_group_assembly(assembled, verify, cfg)
    return assembled

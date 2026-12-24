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
    expand_segment_multimodal_inputs,
)
from rlinf.workers.rollout.session_server.payload import (
    GroupPayload,
    PayloadPart,
    payload_channel_for,
)
from rlinf.workers.rollout.session_server.payload_disk_store import (
    PayloadBlobClientPool,
    load_offloaded_blobs,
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


def _payload_has_images(payload: GroupPayload) -> bool:
    """Return True when the group payload carries multimodal image blobs or hashes."""
    if payload.image_blobs:
        return True
    return any(not part.last and bool(part.image_hashes) for part in payload.parts)


def _check_full_turn_continuity(
    prev_full_input: list[int],
    prev_output: list[int],
    prev_kept: int,
    prev_hashes: list[str],
    cur_full_input: list[int],
    cur_hashes: list[str],
    turn_index: int,
    traj_index: int,
    group_id: int,
) -> None:
    """Re-verify token and multimodal prefix continuity for a full-input turn."""
    expected_prefix = prev_full_input + prev_output[:prev_kept]
    assert cur_full_input[: len(expected_prefix)] == expected_prefix, (
        f"trajectory {traj_index} turn {turn_index} of group "
        f"{group_id} is declared continuous but does not "
        f"start with the previous call's input plus its kept "
        f"output: starts with {cur_full_input[: len(expected_prefix)]!r}, "
        f"expected {expected_prefix!r}"
    )
    if prev_hashes or cur_hashes:
        assert (
            len(cur_hashes) >= len(prev_hashes)
            and cur_hashes[: len(prev_hashes)] == prev_hashes
        ), (
            f"trajectory {traj_index} turn {turn_index} of group "
            f"{group_id} is declared continuous but its image prefix "
            f"disagrees with the previous turn"
        )


def _resolve_delta_metadata(
    traj_parts: list[PayloadPart],
    dropped: dict[int, Any],
    traj_index: int,
    group_id: int,
) -> tuple[list[Optional[int]], list[int], list[int]]:
    """Resolve O(T) delta parent links, prompt lengths, and image counts without copying tokens."""
    base_indices: list[Optional[int]] = []
    prompt_lens: list[int] = []
    image_counts: list[int] = []
    last_trained_idx: Optional[int] = None
    for part in traj_parts:
        if part.prefix_len is not None:
            if part.prefix_turn_index is not None:
                base_idx = part.prefix_turn_index
                assert 0 <= base_idx < part.turn_index, (
                    f"trajectory {traj_index} turn {part.turn_index} of group "
                    f"{group_id} has invalid prefix_turn_index={base_idx}"
                )
            elif last_trained_idx is not None:
                base_idx = last_trained_idx
            else:
                assert part.turn_index > 0, (
                    f"trajectory {traj_index} turn {part.turn_index} of group "
                    f"{group_id} carries delta prefix_len="
                    f"{part.prefix_len} without a preceding turn"
                )
                base_idx = part.turn_index - 1
            base_prompt_len = prompt_lens[base_idx]
            base_out_len = len(traj_parts[base_idx].output_ids)
            assert (
                base_prompt_len <= part.prefix_len <= base_prompt_len + base_out_len
            ), (
                f"trajectory {traj_index} turn {part.turn_index} of group "
                f"{group_id} has out-of-range delta prefix_len="
                f"{part.prefix_len} for base turn {base_idx} input "
                f"{base_prompt_len} + output {base_out_len}"
            )
            base_indices.append(base_idx)
            prompt_lens.append(part.prefix_len + len(part.input_ids))
            image_counts.append(image_counts[base_idx] + len(part.image_hashes or ()))
        else:
            base_indices.append(None)
            prompt_lens.append(len(part.input_ids))
            image_counts.append(len(part.image_hashes or ()))
        if part.turn_index not in dropped:
            last_trained_idx = part.turn_index
    return base_indices, prompt_lens, image_counts


def _materialize_turn_prompt(
    turn_idx: int,
    traj_parts: list[PayloadPart],
    base_indices: list[Optional[int]],
    prompt_lens: list[int],
) -> tuple[list[int], list[str]]:
    """Flatten one turn's delta chain into a single prompt and image-hash list in O(L)."""
    chain: list[int] = []
    cur: Optional[int] = turn_idx
    while cur is not None:
        chain.append(cur)
        cur = base_indices[cur]
    chain.reverse()

    root = traj_parts[chain[0]]
    full_input = list(root.input_ids)
    full_hashes = list(root.image_hashes or ())
    for prev_idx, cur_idx in zip(chain, chain[1:]):
        prev_part = traj_parts[prev_idx]
        cur_part = traj_parts[cur_idx]
        assert cur_part.prefix_len is not None
        prev_out_take = cur_part.prefix_len - prompt_lens[prev_idx]
        full_input.extend(prev_part.output_ids[:prev_out_take])
        full_input.extend(cur_part.input_ids)
        if cur_part.image_hashes:
            full_hashes.extend(cur_part.image_hashes)
    return full_input, full_hashes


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
    pixel_dtype: Any = None,
    image_processor_device: Optional[str] = None,
    image_cache: Any = None,
    image_cache_max_bytes: Optional[int] = None,
) -> DynamicRolloutResult:
    """Assemble one group's parts into a `DynamicRolloutResult`.

    When ``merge_continuous_turns`` resolves to False (default for pure text
    and always forced when a ``verify`` record is present), each generate call
    produces one sequence. When it resolves to True (default for multimodal
    groups and folded trajectories, or opt-in for pure text), consecutive turns
    with ``continues_prev=True`` are merged into one continuous segment with an
    exact interleaved ``response_mask``, aligned ``rollout_logprobs``, and
    reconstructed ``multi_modal_inputs``.

    Args:
        payload: The group's emitted container: the per-turn parts, the
            finalize part, and optional deduplicated ``image_blobs``.
        return_logprobs: Whether the result must carry per-token logprobs;
            the parts must then have recorded them.
        expect_topk: Whether the result must carry per-token top-K candidate
            ids and logprobs; when False, top-K fields are still assembled if
            recorded consistently across all trained turns.
        merge_continuous_turns: ``"auto"`` (merge multimodal / folded groups,
            keep plain text per-turn), ``True`` (merge continuous segments for
            both text and multimodal), or ``False`` (one sequence per turn).
        processor: HuggingFace multimodal processor used for multimodal
            read-side placeholder expansion.
        processor_factory: Optional lazy factory for loading ``processor``
            only when a group actually contains images.
        pixel_dtype: Optional target dtype (or precision string/int) for
            assembled ``pixel_values`` tensors.
        image_processor_device: Device for image preprocessing during replay.
            Leave unset to keep the processor default.
        image_cache: Optional CPU LRU cache for image preprocessing.
        image_cache_max_bytes: Byte cap for ``image_cache`` (``0`` disables
            caching, ``None`` removes the byte cap).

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

    has_images = _payload_has_images(payload)
    any_folded = any(
        bool(verdict.get("fold_trajectory")) for verdict in verdicts.values()
    )
    image_blobs = payload.image_blobs or {}
    if has_images and image_cache is None:
        image_cache = {}
    if finalize.verify is not None:
        do_merge = False
    elif merge_continuous_turns == "auto":
        do_merge = has_images or any_folded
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
    response_mask: Optional[list[list[bool]]] = [] if do_merge else None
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
        # Resolve delta parent links and lengths in O(T) without materializing
        # intermediate turns; segment starts and masked-base hops expand on demand.
        base_indices, prompt_lens, image_counts = _resolve_delta_metadata(
            traj_parts, dropped, traj_index, payload.group_id
        )

        trained_parts = [part for part in traj_parts if part.turn_index not in dropped]
        if not trained_parts:
            continue

        trained_turns: list[tuple[PayloadPart, int]] = []
        for part in trained_parts:
            kept = kept_lens.get(part.turn_index)
            assert kept is not None, (
                f"trajectory {traj_index} turn {part.turn_index} of group "
                f"{payload.group_id} has no declared kept length"
            )
            trained_turns.append((part, kept))

        if (
            has_images
            and processor is None
            and processor_factory is not None
            and any(image_counts[part.turn_index] > 0 for part, _ in trained_turns)
        ):
            processor = processor_factory()

        if not do_merge:
            for name, values in traj_fields.items():
                if (
                    verdict.get("fold_trajectory")
                    and len(values) == 1
                    and len(trained_parts) > 1
                ):
                    values = [values[0]] * len(trained_parts)
                assert len(values) == len(trained_parts), (
                    f"extra_fields_train {name!r} of trajectory {traj_index} in "
                    f"group {payload.group_id} covers {len(values)} turns, the "
                    f"payload holds {len(trained_parts)} non-dropped turns"
                )
                extra_fields_train.setdefault(name, []).extend(values)
            prev_turn_index: Optional[int] = None
            prev_full_input: Optional[list[int]] = None
            prev_output: Optional[list[int]] = None
            prev_kept_val: Optional[int] = None
            prev_hashes: list[str] = []
            for part, kept in trained_turns:
                if (
                    part.prefix_len is not None
                    and base_indices[part.turn_index] == prev_turn_index
                ):
                    assert prev_full_input is not None and prev_output is not None
                    if continues_prev[part.turn_index]:
                        assert prev_kept_val is not None
                        expected_boundary = len(prev_full_input) + prev_kept_val
                        assert part.prefix_len >= expected_boundary, (
                            f"trajectory {traj_index} turn {part.turn_index} of group "
                            f"{payload.group_id} is declared continuous but delta "
                            f"prefix_len={part.prefix_len} < previous boundary "
                            f"{expected_boundary}"
                        )
                    prev_out_take = part.prefix_len - len(prev_full_input)
                    full_input = (
                        prev_full_input
                        + prev_output[:prev_out_take]
                        + list(part.input_ids)
                    )
                    full_hashes = prev_hashes + list(part.image_hashes or ())
                else:
                    if part.prefix_len is not None:
                        full_input, full_hashes = _materialize_turn_prompt(
                            part.turn_index, traj_parts, base_indices, prompt_lens
                        )
                    else:
                        full_input = list(part.input_ids)
                        full_hashes = list(part.image_hashes or ())
                    if prev_full_input is not None and continues_prev[part.turn_index]:
                        assert prev_output is not None and prev_kept_val is not None
                        _check_full_turn_continuity(
                            prev_full_input,
                            prev_output,
                            prev_kept_val,
                            prev_hashes,
                            full_input,
                            full_hashes,
                            part.turn_index,
                            traj_index,
                            payload.group_id,
                        )
                prev_turn_index = part.turn_index
                prev_full_input = full_input
                prev_output = part.output_ids
                prev_kept_val = kept
                prev_hashes = full_hashes

                response_ids = part.output_ids[:kept]
                seq_ids = full_input + response_ids
                turn_prompt_len = len(full_input)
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
                if has_images:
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
                        cache_max_bytes=image_cache_max_bytes,
                        segment_image_hashes=full_hashes,
                        last_prompt_len=turn_prompt_len,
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

        # Unified O(L) continuous-segment assembly (shared by text and multimodal).
        segments = _split_continuous_segments(trained_turns, continues_prev)
        normalized_traj_fields: dict[str, list] = {}
        for name, values in traj_fields.items():
            if (
                verdict.get("fold_trajectory")
                and len(values) == 1
                and len(segments) > 1
            ):
                values = [values[0]] * len(segments)
            assert len(values) in (len(segments), len(trained_parts)), (
                f"extra_fields_train {name!r} of trajectory {traj_index} in "
                f"group {payload.group_id} covers {len(values)} entries, "
                f"expected {len(segments)} segment(s) or {len(trained_parts)} turn(s)"
            )
            normalized_traj_fields[name] = values
        turn_cursor = 0
        for seg_idx, segment in enumerate(segments):
            first_part, _ = segment[0]
            last_part, _ = segment[-1]
            seq_ids, seg_hashes = _materialize_turn_prompt(
                first_part.turn_index, traj_parts, base_indices, prompt_lens
            )

            seg_prompt_len = len(seq_ids)
            seg_mask = [False] * seg_prompt_len
            seg_logprobs: Optional[list[float]] = [] if return_logprobs else None
            seg_topk_ids: Optional[list[list[int]]] = (
                [] if rollout_topk_ids is not None else None
            )
            seg_topk_logprobs: Optional[list[list[float]]] = (
                [] if rollout_topk_ids is not None else None
            )

            cur_last_prompt_len = 0
            cur_last_kept = 0
            cur_last_part = first_part
            for seg_pos, (part, kept) in enumerate(segment):
                if seg_pos > 0:
                    prev_boundary = cur_last_prompt_len + cur_last_kept
                    if (
                        part.prefix_len is not None
                        and base_indices[part.turn_index] == cur_last_part.turn_index
                    ):
                        # O(delta) fast path for continuous delta-encoded turns.
                        assert (
                            prev_boundary
                            <= part.prefix_len
                            <= cur_last_prompt_len + len(cur_last_part.output_ids)
                        ), (
                            f"trajectory {traj_index} turn {part.turn_index} of group "
                            f"{payload.group_id} is declared continuous but delta "
                            f"prefix_len={part.prefix_len} disagrees with previous "
                            f"boundary {prev_boundary}..{cur_last_prompt_len + len(cur_last_part.output_ids)}"
                        )
                        extra_prev_out = cur_last_part.output_ids[
                            cur_last_kept : part.prefix_len - cur_last_prompt_len
                        ]
                        prompt_delta = list(extra_prev_out) + list(part.input_ids)
                        seq_ids.extend(prompt_delta)
                        if part.image_hashes:
                            seg_hashes.extend(part.image_hashes)
                    else:
                        if part.prefix_len is not None:
                            cur_full_input, cur_hashes = _materialize_turn_prompt(
                                part.turn_index, traj_parts, base_indices, prompt_lens
                            )
                        else:
                            cur_full_input = part.input_ids
                            cur_hashes = list(part.image_hashes or ())
                        assert cur_full_input[: len(seq_ids)] == seq_ids, (
                            f"trajectory {traj_index} turn {part.turn_index} of group "
                            f"{payload.group_id} is declared continuous but does not "
                            f"start with the previous call's input plus its kept "
                            f"output: starts with {cur_full_input[: len(seq_ids)]!r}, "
                            f"expected {seq_ids!r}"
                        )
                        if seg_hashes or cur_hashes:
                            assert (
                                len(cur_hashes) >= len(seg_hashes)
                                and cur_hashes[: len(seg_hashes)] == seg_hashes
                            ), (
                                f"trajectory {traj_index} turn {part.turn_index} of "
                                f"group {payload.group_id} is declared continuous but "
                                "its image prefix disagrees with the previous turn"
                            )
                        prompt_delta = cur_full_input[len(seq_ids) :]
                        seq_ids.extend(prompt_delta)
                        seg_hashes = list(cur_hashes)
                    delta_len = len(prompt_delta)
                    seg_mask.extend([False] * delta_len)
                    if seg_logprobs is not None:
                        seg_logprobs.extend([0.0] * delta_len)

                cur_last_prompt_len = len(seq_ids)
                cur_last_kept = kept
                cur_last_part = part
                seq_ids.extend(part.output_ids[:kept])
                seg_mask.extend([True] * kept)
                if seg_logprobs is not None:
                    assert part.logprobs is not None, (
                        f"trajectory {traj_index} turn {part.turn_index} of group "
                        f"{payload.group_id} has no logprobs but the result must "
                        f"carry them"
                    )
                    assert len(part.logprobs) >= kept, (
                        f"trajectory {traj_index} turn {part.turn_index} has "
                        f"{len(part.logprobs)} logprobs, expected at least {kept}"
                    )
                    seg_logprobs.extend(part.logprobs[:kept])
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

            seg_response_len = len(seq_ids) - seg_prompt_len

            seg_mm_inputs: Optional[dict[str, Any]] = None
            if has_images:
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
                    cache_max_bytes=image_cache_max_bytes,
                    segment_image_hashes=seg_hashes,
                    last_prompt_len=cur_last_prompt_len,
                )
                assert expanded_seg_mask is not None
                seg_mask = expanded_seg_mask
                seg_response_len = len(seq_ids) - seg_prompt_len
            elif (
                any_folded
                and last_part.prompt_tokens is not None
                and last_part.prompt_tokens > 0
                and cur_last_prompt_len != last_part.prompt_tokens
            ):
                raise ValueError(
                    f"Group {last_part.group_id} traj {last_part.traj_index} turn "
                    f"{last_part.turn_index}: prompt length "
                    f"{cur_last_prompt_len} disagrees with engine "
                    f"prompt_tokens={last_part.prompt_tokens}."
                )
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
            for name, values in normalized_traj_fields.items():
                if len(values) == len(segments):
                    seg_val = values[seg_idx]
                else:
                    seg_vals = values[turn_cursor : turn_cursor + len(segment)]
                    seg_val = seg_vals[0]
                    if any(val != seg_val for val in seg_vals[1:]):
                        raise ValueError(
                            f"extra_fields_train {name!r} varies across turns "
                            f"folded into one continuous segment of trajectory "
                            f"{traj_index} in group {payload.group_id}: {seg_vals!r}"
                        )
                extra_fields_train.setdefault(name, []).append(seg_val)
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
    pixel_dtype: Any = None,
    image_cache: Any = None,
    blob_client_pool: Optional[PayloadBlobClientPool] = None,
) -> RolloutResult | DynamicRolloutResult:
    """Fetch one rollout result from ``channel``, assembling a GroupDelivery if needed.

    Inline results pass through unchanged. For a :class:`GroupDelivery`, the
    payload is fetched from its payload channel, removed from that key,
    restored from disk if any blobs were offloaded, assembled into a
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
    payload = payload_channel.get(key=result.payload_ref.key)
    # Remove the now-empty keyed queue; the synchronous get above has already
    # consumed the single delivery for this group.
    payload_channel.remove_key(key=result.payload_ref.key, async_op=True)
    payload = load_offloaded_blobs(payload, client_pool=blob_client_pool)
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
    if _payload_has_images(payload) and processor is None and processor_factory is None:
        from rlinf.utils.multimodal import load_multimodal_processor

        processor = load_multimodal_processor(cfg)
    merge_setting = OmegaConf.select(
        cfg, "session_server.merge_continuous_turns", default="auto"
    )
    image_cache_max_bytes = OmegaConf.select(
        cfg, "session_server.max_image_cache_bytes", default=None
    )
    assembled = assemble_group_payload(
        payload,
        return_logprobs,
        expect_topk=expect_topk,
        merge_continuous_turns=merge_setting,
        processor=processor,
        processor_factory=processor_factory,
        pixel_dtype=pixel_dtype,
        image_processor_device=OmegaConf.select(cfg, "data.image_processor_device"),
        image_cache=image_cache,
        image_cache_max_bytes=image_cache_max_bytes,
    )
    assembled.group_id = result.group_id
    assembled.task_name = result.task_name
    verify = next(part.verify for part in payload.parts if part.last)
    if verify is not None:
        verify_group_assembly(assembled, verify, cfg)
    return assembled

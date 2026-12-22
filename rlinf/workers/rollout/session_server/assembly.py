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

from dataclasses import replace
from typing import Any, Optional, Sequence

from omegaconf import DictConfig, OmegaConf

from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupDelivery,
    RolloutResult,
)
from rlinf.scheduler import Channel
from rlinf.workers.rollout.session_server.payload import (
    GroupPayload,
    PayloadPart,
    payload_channel_for,
)

__all__ = [
    "assemble_deliveries",
    "assemble_delivery",
    "assemble_group_payload",
    "fold_continuous_turns",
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
    payload: GroupPayload, return_logprobs: bool
) -> DynamicRolloutResult:
    """Assemble one group's parts into a `DynamicRolloutResult`.

    One sequence per generate call: the sequence's input is the call's
    input ids followed by the kept part of its output, its logprobs and
    length fields sliced the same way, its reward the trajectory's reward
    from the finalize part, and its weight versions the call's
    `version_start` and `weight_version`. A turn the agent declared
    continuous with its predecessor stays its own sequence; continuity is
    only re-checked, not merged. A structurally inconsistent payload fails
    an assert instead of assembling wrong training data.

    Args:
        payload: The group's emitted container: the per-turn parts and the
            finalize part.
        return_logprobs: Whether the result must carry per-token logprobs;
            the parts must then have recorded them.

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
    group_images: dict[str, tuple[Any, Any]] = {}
    for part in parts:
        turns_by_traj.setdefault(part.traj_index, []).append(part)
        if part.image_input and "new_images" in part.image_input:
            group_images.update(part.image_input["new_images"])

    image_inputs = []
    token_versions = []
    masked_rows: list[list[bool]] = []
    has_masked_turns = False
    idx_to_traj: list[int] = []
    prompt_lengths: list[int] = []
    response_lengths: list[int] = []
    input_ids: list[list[int]] = []
    rollout_logprobs = None
    if return_logprobs:
        rollout_logprobs = []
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
        masked = verdict.get("masked_turns") or {}
        traj_fields = verdict.get("extra_fields_train", {})
        names = set(traj_fields)
        if declared_fields is None:
            declared_fields = names
        assert names == declared_fields, (
            f"the trajectories of group {payload.group_id} declare different "
            f"extra_fields_train names: {sorted(names)} vs "
            f"{sorted(declared_fields)}"
        )
        trained_turns = [part for part in traj_parts if part.turn_index not in dropped]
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
            if part.image_input is not None:
                import torch

                from rlinf.utils.multimodal import build_mm_token_type_ids

                digests = part.image_input["digests"]
                spans = part.image_input["image_spans"]
                missing = [d for d in digests if d not in group_images]
                if missing:
                    raise ValueError(
                        f"Missing deduplicated image payload for group {payload.group_id}: {missing}"
                    )
                image_entry = {
                    "pixel_values": [group_images[d][0] for d in digests],
                    "image_grid_thw": torch.cat(
                        [group_images[d][1] for d in digests], dim=0
                    ),
                    "mm_token_type_ids": build_mm_token_type_ids(
                        len(part.input_ids) + kept, spans
                    ),
                }
            else:
                image_entry = None
            image_inputs.append(image_entry)
            token_versions.append(
                part.token_weight_versions[:kept]
                if part.token_weight_versions is not None
                else None
            )
            idx_to_traj.append(traj_index)
            input_ids.append(part.input_ids + response_ids)
            prompt_lengths.append(len(part.input_ids))
            response_lengths.append(kept)
            if return_logprobs:
                assert part.logprobs is not None, (
                    f"trajectory {traj_index} turn {part.turn_index} of group "
                    f"{payload.group_id} has no logprobs but the result must "
                    f"carry them"
                )
                rollout_logprobs.append(part.logprobs[:kept])
            is_end.append(ended[part.turn_index])
            rewards.append(finalize.rewards[traj_index])
            version_start.append(part.version_start)
            version_end.append(part.weight_version)
            if isinstance(masked, dict):
                is_masked_turn = bool(
                    masked.get(part.turn_index, masked.get(str(part.turn_index), False))
                )
            else:
                is_masked_turn = part.turn_index in (masked or ())
            if is_masked_turn:
                has_masked_turns = True
            masked_rows.append([not is_masked_turn] * kept)

    for name, values in extra_fields_train.items():
        assert len(values) == len(idx_to_traj), (
            f"extra_fields_train {name!r} of group {payload.group_id} covers "
            f"{len(values)} sequences, the payload holds {len(idx_to_traj)}"
        )
    extra_turn = None
    if any(row is not None for row in token_versions):
        if any(row is None for row in token_versions):
            raise ValueError("Missing sampled token versions on one or more turns")
        extra_turn = {"rollout_weight_versions": token_versions}
    return DynamicRolloutResult(
        extra_fields_turn=extra_turn,
        multi_modal_inputs=image_inputs
        if any(x is not None for x in image_inputs)
        else None,
        num_sequence=len(idx_to_traj),
        group_size=len(verdicts),
        idx_to_traj=idx_to_traj,
        prompt_lengths=prompt_lengths,
        response_lengths=response_lengths,
        response_mask=masked_rows if has_masked_turns else None,
        input_ids=input_ids,
        rollout_logprobs=rollout_logprobs,
        is_end=is_end,
        rewards=rewards,
        version_start=version_start or None,
        version_end=version_end or None,
        extra_fields_train=extra_fields_train,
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


def _mm_prefix_continuous(prev_image: Any, cur_image: Any, prev_len: int) -> bool:
    """Return whether ``cur_image`` preserves ``prev_image`` across ``prev_len`` tokens."""
    if cur_image is None:
        return prev_image is None
    if prev_image is None:
        cur_types = cur_image.get("mm_token_type_ids")
        return (
            cur_types is not None
            and len(cur_types) >= prev_len
            and not bool(cur_types[:prev_len].any())
        )

    import torch

    from rlinf.utils.multimodal import _normalize_tensor_list

    prev_types = prev_image.get("mm_token_type_ids")
    cur_types = cur_image.get("mm_token_type_ids")
    if (
        prev_types is None
        or cur_types is None
        or len(cur_types) < prev_len
        or not torch.equal(prev_types[:prev_len], cur_types[:prev_len])
    ):
        return False
    prev_grid = prev_image.get("image_grid_thw")
    cur_grid = cur_image.get("image_grid_thw")
    if (
        prev_grid is None
        or cur_grid is None
        or cur_grid.shape[0] < prev_grid.shape[0]
        or not torch.equal(prev_grid, cur_grid[: prev_grid.shape[0]])
    ):
        return False
    prev_pixels = _normalize_tensor_list(prev_image["pixel_values"])
    cur_pixels = _normalize_tensor_list(cur_image["pixel_values"])
    if len(cur_pixels) < len(prev_pixels):
        return False
    return all(a is b or torch.equal(a, b) for a, b in zip(prev_pixels, cur_pixels))


def fold_continuous_turns(
    result: DynamicRolloutResult,
    max_seq_length: Optional[int] = None,
    *,
    max_scored_tokens: Optional[int] = None,
) -> DynamicRolloutResult:
    """Fold continuous turns when token prefix and image history match.

    Matches the Channel path's ``fold_prefix_turn`` semantics:
    - Continuous turns may span policy weight updates because per-token
      ``rollout_weight_versions`` (and exact per-call ``cross_version_calls``)
      are preserved on the folded sequence.
    - ``max_seq_length`` bounds the folded total sequence length
      (``len(result.input_ids[i])``, matching ``runner.seq_length``).
    - ``max_scored_tokens`` bounds the cumulative number of scored (unmasked)
      assistant response tokens per folded sequence (matching
      ``agentloop.max_scored_tokens``).
    """
    if max_seq_length is not None and max_seq_length <= 0:
        raise ValueError(f"max_seq_length must be positive, got {max_seq_length}")
    if max_scored_tokens is not None and max_scored_tokens <= 0:
        raise ValueError(f"max_scored_tokens must be positive, got {max_scored_tokens}")
    sub_trajs = (result.extra_fields_train or {}).get("idx_to_sub_traj")
    groups: list[list[int]] = []
    scored_per_turn: list[int] = []
    group_scored = 0
    for i, resp_len in enumerate(result.response_lengths):
        turn_scored = (
            sum(1 for v in result.response_mask[i] if v)
            if result.response_mask is not None
            else resp_len
        )
        scored_per_turn.append(turn_scored)
        image = result.multi_modal_inputs[i] if result.multi_modal_inputs else None
        prev_image = (
            result.multi_modal_inputs[i - 1]
            if (i and result.multi_modal_inputs is not None)
            else None
        )
        prev = result.input_ids[i - 1] if i else []
        image_continuous = i > 0 and _mm_prefix_continuous(prev_image, image, len(prev))
        same_sub_traj = sub_trajs is None or (
            i > 0 and sub_trajs[i] == sub_trajs[i - 1]
        )
        if (
            i
            and result.idx_to_traj[i] == result.idx_to_traj[i - 1]
            and same_sub_traj
            and image_continuous
            and len(prev) <= result.prompt_lengths[i]
            and result.input_ids[i][: len(prev)] == prev
            and (max_seq_length is None or len(result.input_ids[i]) <= max_seq_length)
            and (
                max_scored_tokens is None
                or group_scored + turn_scored <= max_scored_tokens
            )
        ):
            groups[-1].append(i)
            group_scored += turn_scored
        else:
            groups.append([i])
            group_scored = turn_scored
    if len(groups) == result.num_sequence:
        return result

    token_versions = (result.extra_fields_turn or {}).get("rollout_weight_versions")
    masks, logprobs, versions = [], [], []
    for group in groups:
        start = result.prompt_lengths[group[0]]
        mask = [False] * (len(result.input_ids[group[-1]]) - start)
        scores = [0.0] * len(mask)
        sampled = []
        for i in group:
            offset = result.prompt_lengths[i] - start
            end = offset + result.response_lengths[i]
            turn_mask = (
                [bool(v) for v in result.response_mask[i]]
                if result.response_mask is not None
                else [True] * result.response_lengths[i]
            )
            mask[offset:end] = turn_mask
            if result.rollout_logprobs is not None:
                scores[offset:end] = result.rollout_logprobs[i]
            if token_versions is not None:
                sampled.extend(
                    version
                    for version, valid in zip(token_versions[i], turn_mask, strict=True)
                    if valid
                )
        masks.append(mask)
        logprobs.append(scores)
        versions.append(sampled)

    def last(rows):
        return [rows[group[-1]] for group in groups]

    has_versions = result.version_start is not None and result.version_end is not None
    extra_turn: dict[str, Any] = {
        **({"rollout_weight_versions": versions} if token_versions is not None else {}),
        "generate_calls": [len(g) for g in groups],
    }
    if has_versions:
        # The minimum version of a folded row is only for group staleness.
        # Preserve each call's contribution when token versions are unavailable.
        extra_turn["token_weighted_version_start_sum"] = [
            sum(result.version_start[i] * scored_per_turn[i] for i in group)
            for group in groups
        ]
        extra_turn["cross_version_calls"] = [
            sum(
                int(result.version_start[idx] != result.version_end[idx])
                for idx in group
            )
            for group in groups
        ]

    return replace(
        result,
        num_sequence=len(groups),
        idx_to_traj=last(result.idx_to_traj),
        input_ids=last(result.input_ids),
        prompt_lengths=[result.prompt_lengths[g[0]] for g in groups],
        response_lengths=[len(mask) for mask in masks],
        response_mask=masks,
        rollout_logprobs=logprobs if result.rollout_logprobs is not None else None,
        multi_modal_inputs=(
            last(result.multi_modal_inputs)
            if result.multi_modal_inputs is not None
            else None
        ),
        rewards=last(result.rewards) if result.rewards is not None else None,
        is_end=last(result.is_end),
        version_start=(
            [min(result.version_start[idx] for idx in g) for g in groups]
            if result.version_start is not None
            else None
        ),
        version_end=(
            [max(result.version_end[idx] for idx in g) for g in groups]
            if result.version_end is not None
            else None
        ),
        extra_fields_turn=extra_turn,
        extra_fields_train={
            key: last(rows) for key, rows in result.extra_fields_train.items()
        },
    )


def _finalize_fetched_delivery(
    delivery: GroupDelivery,
    payload: GroupPayload,
    cfg: DictConfig,
) -> DynamicRolloutResult:
    """Assemble and optionally verify/fold a fetched group payload."""
    rollout_cfg = cfg.get("rollout", None)
    want_rollout_logprobs = (
        bool(rollout_cfg.get("return_logprobs", not cfg.algorithm.recompute_logprobs))
        if rollout_cfg is not None
        else (not cfg.algorithm.recompute_logprobs)
    )
    assembled = assemble_group_payload(payload, want_rollout_logprobs)
    assembled.group_id = delivery.group_id
    assembled.task_name = delivery.task_name
    verify = next(part.verify for part in payload.parts if part.last)
    if verify is not None:
        verify_group_assembly(assembled, verify, cfg)
    elif OmegaConf.select(cfg, "session_server.fold_continuous_turns", default=False):
        raw_seq_len = OmegaConf.select(cfg, "runner.seq_length", default=None)
        raw_scored = OmegaConf.select(cfg, "agentloop.max_scored_tokens", default=None)
        assembled = fold_continuous_turns(
            assembled,
            max_seq_length=int(raw_seq_len) if raw_seq_len is not None else None,
            max_scored_tokens=int(raw_scored) if raw_scored is not None else None,
        )
    return assembled


def assemble_delivery(
    delivery: GroupDelivery,
    payload_channels: Optional[list[Channel]],
    cfg: DictConfig,
) -> DynamicRolloutResult:
    """Fetch, assemble, and optionally verify/fold one delivered group.

    Reads the group's payload from its payload channel, removes that keyed
    queue, assembles it with ``rollout.return_logprobs`` (falling back to
    ``not algorithm.recompute_logprobs``), and either verifies against the
    agent-side reference or folds continuous turns up to
    ``agentloop.max_scored_tokens`` (falling back to ``runner.seq_length``).
    """
    assert payload_channels is not None, (
        "a group arrived as a GroupDelivery but no payload channels were "
        "passed to run_training: run_training must receive them when the "
        "session server is enabled."
    )
    payload_channel = payload_channel_for(
        delivery.payload_ref.locator, payload_channels
    )
    payload = payload_channel.get(key=delivery.payload_ref.key)
    # Remove the now-empty keyed queue; the synchronous get above has already
    # consumed the single delivery for this group.
    payload_channel.remove_key(
        key=delivery.payload_ref.key,
        async_op=not getattr(payload_channel, "is_local", False),
    )
    return _finalize_fetched_delivery(delivery, payload, cfg)


def assemble_deliveries(
    deliveries: Sequence[GroupDelivery],
    payload_channels: Optional[list[Channel]],
    cfg: DictConfig,
) -> list[DynamicRolloutResult]:
    """Fetch and assemble a batch of delivered groups with async payload prefetch.

    Issues non-blocking ``payload_channel.get(key=..., async_op=True)`` calls up
    front so payload transfers across shards overlap with local CPU assembly of
    earlier groups while preserving exact delivery order.
    """
    if len(deliveries) <= 1:
        return [assemble_delivery(d, payload_channels, cfg) for d in deliveries]
    assert payload_channels is not None, (
        "a group arrived as a GroupDelivery but no payload channels were "
        "passed to run_training: run_training must receive them when the "
        "session server is enabled."
    )
    channels = [
        payload_channel_for(delivery.payload_ref.locator, payload_channels)
        for delivery in deliveries
    ]
    if any(getattr(ch, "is_local", False) for ch in channels):
        return [assemble_delivery(d, payload_channels, cfg) for d in deliveries]

    pending = []
    for delivery, payload_channel in zip(deliveries, channels, strict=True):
        work = payload_channel.get(key=delivery.payload_ref.key, async_op=True)
        pending.append((delivery, payload_channel, work))

    results: list[DynamicRolloutResult] = []
    for delivery, payload_channel, work in pending:
        payload = work.wait()
        payload_channel.remove_key(key=delivery.payload_ref.key, async_op=True)
        results.append(_finalize_fetched_delivery(delivery, payload, cfg))
    return results


def receive_rollout_result(
    channel: Channel,
    payload_channels: Optional[list[Channel]],
    cfg: DictConfig,
) -> RolloutResult | DynamicRolloutResult:
    """Fetch one rollout result from ``channel``, assembling a GroupDelivery if needed.

    Inline results pass through unchanged. For a :class:`GroupDelivery`, the
    payload is fetched from its payload channel, removed from that key,
    assembled into a :class:`DynamicRolloutResult`, and verified when the
    finalize part carries a verify record (or folded when
    ``session_server.fold_continuous_turns`` is enabled).
    """
    result = channel.get()
    if not isinstance(result, GroupDelivery):
        return result
    return assemble_delivery(result, payload_channels, cfg)

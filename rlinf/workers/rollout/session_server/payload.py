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

"""Payload data, collector, and channel placement for the session server.

A session server writes each generate response into a payload channel as a
:class:`PayloadPart` under the group's payload key. The channel's collector
(:class:`PayloadCollector`) accumulates the parts and emits one
:class:`GroupPayload` per finished group; assembly from parts into training
sequences stays on the read side. A voided group is erased from the collector
by a :class:`PayloadDiscard` on the same key. :class:`PayloadWriter` holds
the writing side: the puts, their settlements, and the pending-byte budget.
"""

import asyncio
import atexit
import math
import os
import pickle
import shutil
import uuid
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Awaitable, Callable, Iterator, Optional

import numpy as np
import torch
from ray.exceptions import RayActorError

from rlinf.scheduler import (
    Channel,
    Collector,
    PeerCommunicationError,
    register_collector,
)
from rlinf.scheduler.channel import ChannelContext
from rlinf.scheduler.channel.channel import DEFAULT_KEY
from rlinf.utils.logging import get_logger

logger = get_logger()

# Rough per-element byte cost of a serialized part's token and logprob lists;
# used for the pending-bytes backpressure, which needs an estimate, not an
# exact size.
_BYTES_PER_LIST_ELEMENT = 8
_MIN_LOGPROB = torch.finfo(torch.float32).min
_PART_OVERHEAD_BYTES = 256

__all__ = [
    "PayloadPart",
    "PayloadDiscard",
    "GroupPayload",
    "OffloadedGroupPayload",
    "PayloadCollector",
    "PayloadWriter",
    "load_group_payload",
    "estimate_payload_bytes",
    "extract_topk_logprobs",
    "routing_key_for",
    "payload_key_for",
    "create_payload_channels",
    "payload_locator_for",
    "payload_channel_for",
]


@dataclass
class PayloadPart:
    """One generate call's engine view, or the finalize record of a group.

    The engine-view fields (``input_ids``, ``output_ids``, ``logprobs``,
    ``version_start``, ``weight_version``, ``finish_reason``) record what the
    engine saw and produced; trimming them to what the agent actually used
    happens on the read side, from the declared verdicts. The finalize part of
    a group carries ``last=True`` together with the group's ``rewards`` and
    ``verdicts``; every other part has ``last=False`` and leaves the three
    verdict fields empty.

    Attributes:
        group_id: Group this part belongs to.
        traj_index: Trajectory within the group.
        turn_index: Generate call within the trajectory, 0-based.
        input_ids: Token ids sent to the engine (full turn prompt in token-ID
            mode, caller-supplied per-turn delta token ids in TITO multimodal
            mode, or ``[]`` in text-only multimodal mode).
        output_ids: Token ids the engine produced.
        logprobs: Per-token logprobs of ``output_ids``, engine view, or None
            when the response carried none.
        version_start: Lower bound on the weight versions that may have
            produced this output.
        weight_version: Weight version the engine reported for this response
            ("default" is the pre-write sentinel; the session server rejects
            it before building a part).
        finish_reason: The engine's finish reason, e.g. ``{"type": "stop"}``.
        prev_kept_len: Kept length the agent declared for the previous turn
            when it declares per turn, else None.
        last: True only on the finalize part.
        rewards: Group rewards, on the finalize part only.
        verdicts: Verdicts indexed by traj_index, on the finalize part only:
            kept lengths, continuity flags, the agent's per-turn is_end flags,
            and each
            trajectory's slice of the training extra fields.
        verify: Assembly-verification record, on the finalize part only and
            only in verify mode: the reference result fields the agent
            reported at close, both sides' per-turn sampling params.
        topk_ids: Optional per-token top-K candidate token ids from the
            sampler (``[num_output_tokens][K]``), collected when
            ``session_server.topk_log_probs > 0``.
        topk_logprobs: Optional per-token top-K logprobs from the sampler
            (``[num_output_tokens][K]``), collected alongside ``topk_ids``.
        delta_text: Incremental prompt text for this turn when using
            multimodal or text streaming sessions, else None.
        image_data: Base64-encoded images introduced on this turn only,
            else None.
        output_text: Decoded text returned by the engine for this turn,
            stored when ``delta_text`` is set.
        prompt_tokens: Engine-reported prompt token count for this turn, when
            available. Used on the read side to verify multimodal
            re-tokenization alignment.
    """

    group_id: int
    traj_index: int
    turn_index: int
    input_ids: list
    output_ids: list
    logprobs: Optional[list]
    version_start: Any
    weight_version: Any
    finish_reason: dict
    prev_kept_len: Optional[int] = None
    last: bool = False
    rewards: Optional[list] = None
    verdicts: Optional[dict] = None
    verify: Optional[dict] = None
    topk_ids: Optional[list[list[int]]] = None
    topk_logprobs: Optional[list[list[float]]] = None
    delta_text: Optional[str] = None
    image_data: Optional[list[str]] = None
    output_text: Optional[str] = None
    prompt_tokens: Optional[int] = None
    image_hashes: Optional[list[str]] = None
    new_images: Optional[dict[str, bytes]] = None


@dataclass
class PayloadDiscard:
    """Marker that voids a group's accumulated payload parts.

    A session server puts it on the group's payload key when the group is
    discarded. It carries no data: reaching the collector, it drops that key's
    accumulated parts without emitting anything, so a half-finished group
    leaves no payload behind.
    """

    group_id: int


@dataclass
class GroupPayload:
    """All parts of one group, emitted once its finalize part lands.

    A light container: it holds the parts in the order they were put and does
    no merging, counting, or task-level interpretation -- assembly is the read
    side's job. Deduplicated image blobs for the group live in ``image_blobs``.
    """

    group_id: int
    parts: list[PayloadPart]
    image_blobs: Optional[dict[str, bytes]] = None


@dataclass
class OffloadedGroupPayload:
    """Reference to a :class:`GroupPayload` offloaded to disk above the memory threshold.

    When ``shared`` is True, the consumer loads and unlinks ``path`` directly;
    when ``shared`` is False, :meth:`PayloadCollector.on_get` materializes and
    unlinks the file on the channel worker before sending it across nodes.
    """

    group_id: int
    path: str
    nbytes: int
    shared: bool = True


def _unlink_quietly(path: str) -> None:
    """Remove an offloaded payload file if it still exists."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def load_group_payload(raw: GroupPayload | OffloadedGroupPayload) -> GroupPayload:
    """Materialize a fetched payload item, unlinking offloaded files on read.

    Args:
        raw: Either an in-memory :class:`GroupPayload` or an
            :class:`OffloadedGroupPayload` pointing to an offloaded file.

    Returns:
        The deserialized :class:`GroupPayload`.
    """
    if isinstance(raw, GroupPayload):
        return raw
    if not isinstance(raw, OffloadedGroupPayload):
        raise TypeError(
            f"Expected GroupPayload or OffloadedGroupPayload, got {type(raw).__name__}."
        )
    try:
        with open(raw.path, "rb") as handle:
            payload = pickle.load(handle)
    finally:
        _unlink_quietly(raw.path)
    if not isinstance(payload, GroupPayload):
        raise TypeError(
            f"Offloaded payload file {raw.path!r} held {type(payload).__name__}, "
            "expected GroupPayload."
        )
    return payload


@register_collector("payload")
class PayloadCollector(Collector):
    """Accumulate a group's parts on the payload channel with optional disk offload.

    Parts are accumulated per key and held until the finalize part (``last``)
    arrives, at which point the group's parts (and hoisted deduplicated
    ``image_blobs``) are emitted as one :class:`GroupPayload` (or an
    :class:`OffloadedGroupPayload` once queued in-memory bytes exceed the
    configured threshold) and the key's pending state is dropped. A
    :class:`PayloadDiscard` drops the key's pending state and emits nothing.
    """

    DEFAULT_OFFLOAD_THRESHOLD_BYTES = 8 * 1024**3

    def __init__(self) -> None:
        """Initialize with no pending groups and disk offload disabled."""
        self._pending: dict[Any, list[PayloadPart]] = {}
        self._pending_bytes: dict[Any, int] = {}
        self._queued_mem_bytes: dict[Any, list[int]] = {}
        self._total_queued_mem_bytes: int = 0
        self._run_offload_dir: Optional[str] = None
        self._offload_threshold_bytes: int = self.DEFAULT_OFFLOAD_THRESHOLD_BYTES
        self._offload_shared_fs: bool = True

    def setup(self, ctx: ChannelContext) -> None:
        """Configure optional threshold-based disk offload from ``ctx.options``."""
        options = ctx.options or {}
        offload_dir = options.get("payload_offload_dir")
        threshold = options.get(
            "payload_offload_threshold_bytes",
            self.DEFAULT_OFFLOAD_THRESHOLD_BYTES,
        )
        self._offload_threshold_bytes = int(threshold)
        self._offload_shared_fs = bool(options.get("payload_offload_shared_fs", True))
        if offload_dir:
            run_id = str(options.get("payload_offload_run_id") or uuid.uuid4().hex[:12])
            safe_name = str(ctx.name).replace(os.sep, "_")
            self._run_offload_dir = os.path.join(str(offload_dir), run_id, safe_name)
            os.makedirs(self._run_offload_dir, exist_ok=True)
            atexit.register(self._cleanup_offload_dir)

    def _cleanup_offload_dir(self) -> None:
        """Remove this shard's run-scoped offload directory on process exit."""
        if self._run_offload_dir is not None:
            shutil.rmtree(self._run_offload_dir, ignore_errors=True)
            parent = os.path.dirname(self._run_offload_dir)
            try:
                os.rmdir(parent)
            except OSError:
                pass

    def _offload_payload(
        self, group_payload: GroupPayload, nbytes: int
    ) -> OffloadedGroupPayload:
        """Atomically write ``group_payload`` to the shard offload directory."""
        assert self._run_offload_dir is not None
        os.makedirs(self._run_offload_dir, exist_ok=True)
        filename = f"group_{group_payload.group_id}_{uuid.uuid4().hex[:8]}.pkl"
        final_path = os.path.join(self._run_offload_dir, filename)
        tmp_path = f"{final_path}.tmp"
        try:
            with open(tmp_path, "wb") as handle:
                pickle.dump(group_payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, final_path)
        except BaseException:
            _unlink_quietly(tmp_path)
            raise
        return OffloadedGroupPayload(
            group_id=group_payload.group_id,
            path=final_path,
            nbytes=nbytes,
            shared=self._offload_shared_fs,
        )

    def collect(self, item: Any, key: Any) -> Iterator[tuple[Any, Any]]:
        """Fold one part into its key's state.

        Args:
            item: A :class:`PayloadPart`, or a :class:`PayloadDiscard` to
                void the key.
            key: The key the item was put under.

        Yields:
            ``(key, GroupPayload | OffloadedGroupPayload)`` when the item
            finalizes the group; nothing otherwise.

        Raises:
            TypeError: If the item is neither a PayloadPart nor a
                PayloadDiscard.
        """
        if isinstance(item, PayloadDiscard):
            self._pending.pop(key, None)
            self._pending_bytes.pop(key, None)
            return
        if not isinstance(item, PayloadPart):
            raise TypeError(
                f"PayloadCollector accepts PayloadPart or PayloadDiscard, "
                f"got {type(item).__name__} under key {key!r}."
            )
        parts = self._pending.setdefault(key, [])
        parts.append(item)
        self._pending_bytes[key] = self._pending_bytes.get(
            key, 0
        ) + _estimate_part_bytes(item)
        if item.last:
            del self._pending[key]
            group_bytes = self._pending_bytes.pop(key, 0)
            image_blobs: dict[str, bytes] = {}
            for part in parts:
                if part.new_images:
                    image_blobs.update(part.new_images)
                    part.new_images = None
            group_payload = GroupPayload(
                group_id=item.group_id,
                parts=parts,
                image_blobs=image_blobs or None,
            )
            if (
                self._run_offload_dir is not None
                and self._total_queued_mem_bytes + group_bytes
                > self._offload_threshold_bytes
            ):
                yield key, self._offload_payload(group_payload, group_bytes)
            else:
                self._queued_mem_bytes.setdefault(key, []).append(group_bytes)
                self._total_queued_mem_bytes += group_bytes
                yield key, group_payload

    def on_get(self, item: Any, key: Any) -> Any:
        """Update in-memory byte accounting and materialize non-shared offloads."""
        if isinstance(item, GroupPayload):
            sizes = self._queued_mem_bytes.get(key)
            if sizes:
                removed = sizes.pop(0)
                self._total_queued_mem_bytes = max(
                    0, self._total_queued_mem_bytes - removed
                )
                if not sizes:
                    del self._queued_mem_bytes[key]
            return item
        if isinstance(item, OffloadedGroupPayload) and not item.shared:
            return load_group_payload(item)
        return item

    def on_remove_key(self, key: Any, dropped_items: list[Any]) -> None:
        """Release accounting and unlink any offloaded files dropped with ``key``."""
        self._pending.pop(key, None)
        self._pending_bytes.pop(key, None)
        sizes = self._queued_mem_bytes.pop(key, None)
        if sizes:
            self._total_queued_mem_bytes = max(
                0, self._total_queued_mem_bytes - sum(sizes)
            )
        for item in dropped_items:
            if isinstance(item, OffloadedGroupPayload):
                _unlink_quietly(item.path)

    def on_clear(self) -> None:
        """Reset pending and queued byte accounting on full channel clear."""
        self._pending.clear()
        self._pending_bytes.clear()
        self._queued_mem_bytes.clear()
        self._total_queued_mem_bytes = 0


class PayloadWriter:
    """Writes the parts of every group to the payload channels.

    Owns the writes, their settlements, and the pending-byte budget. The
    caller keeps the group state: a failed settlement is reported through
    the ``on_write_failure`` callback, which voids the group and reports
    the discard. The caller also keeps the per-group settlement tasks it
    waits for at finalize; this class tracks them only to cancel them at
    shutdown.
    """

    def __init__(
        self,
        payload_channels: list[Channel],
        max_pending_bytes: int,
        put_timeout_s: float,
        on_write_failure: Callable[[Any], Awaitable[None]],
        on_peer_failure: Callable[[BaseException], None],
        size_fn: Optional[Callable[[Any], int]] = None,
    ):
        """
        Args:
            payload_channels: The same-node payload channels, one per shard.
                Every write names the shard it goes to, so a group's parts
                stay in one channel process.
            max_pending_bytes: Budget for bytes still being written. Past it,
                each response waits for its own write instead of queueing
                more, which slows the writers but bounds memory.
            put_timeout_s: Limit on one write's settlement. A write that
                times out may still land in the channel later, so the failure
                it reports is never cleared again.
            on_write_failure: Called with the write key when a write fails or
                times out.
            on_peer_failure: Called with the error when a write failed because
                the payload channel worker died or its collective direction
                failed. That channel carries nothing more, so the caller stops
                serving instead of failing group after group.
            size_fn: Optional estimator returning approximate serialized bytes
                for an emitted item. Defaults to :func:`estimate_payload_bytes`.
        """
        self._channels = list(payload_channels)
        self._max_pending_bytes = max_pending_bytes
        self._put_timeout_s = put_timeout_s
        self._on_write_failure = on_write_failure
        self._on_peer_failure = on_peer_failure
        self._size_fn = size_fn or estimate_payload_bytes
        self._pending_bytes = 0
        self._tasks: set[asyncio.Task] = set()
        self._last_error: Optional[BaseException] = None

    @property
    def num_shards(self) -> int:
        """Number of payload channels this writer writes to."""
        return len(self._channels)

    @property
    def pending_bytes(self) -> int:
        """Bytes put but not yet known to have landed."""
        return self._pending_bytes

    def channel_for(self, shard: int) -> Channel:
        """The payload channel of one shard."""
        return self._channels[shard]

    async def emit(
        self,
        shard: int,
        item: Any,
        *,
        key: Any = DEFAULT_KEY,
        nbytes: Optional[int] = None,
        await_completion: bool = False,
        weight: int = 0,
    ) -> tuple[int, Optional[asyncio.Task]]:
        """Put an arbitrary payload item with pending-byte backpressure.

        Args:
            shard: Target channel shard index.
            item: Payload object to put into the channel.
            key: Channel queue key (``DEFAULT_KEY`` for unkeyed channels such
                as embodied ``actor_channel``, or a group key for keyed
                channels).
            nbytes: Optional pre-computed byte estimate. When omitted, uses
                ``size_fn(item)``.
            await_completion: When True, wait inline for the put to settle.
            weight: Optional queue weight passed to ``Channel.put``.

        Returns:
            ``(nbytes, settlement_task)``. ``settlement_task`` is ``None`` when
            awaited inline due to ``await_completion`` or backpressure.
        """
        estimated_bytes = self._size_fn(item) if nbytes is None else int(nbytes)
        work = self.channel_for(shard).put(item, weight=weight, key=key, async_op=True)
        self._pending_bytes += estimated_bytes
        task = asyncio.create_task(self._settle_put(key, estimated_bytes, work))
        self._track(task)
        if await_completion or self._pending_bytes > self._max_pending_bytes:
            await task
            return estimated_bytes, None
        return estimated_bytes, task

    async def emit_part(
        self, shard: int, part: PayloadPart
    ) -> tuple[int, Optional[asyncio.Task]]:
        """Put one agentic :class:`PayloadPart` in the background, with backpressure."""
        return await self.emit(
            shard,
            part,
            key=payload_key_for(part.group_id),
            nbytes=_estimate_part_bytes(part),
        )

    async def flush(self) -> None:
        """Wait for all in-flight settlements to finish and surface any failure."""
        while self._tasks:
            pending = list(self._tasks)
            await asyncio.gather(*pending)
        if self._last_error is not None:
            error = self._last_error
            raise RuntimeError(
                f"PayloadWriter failed to deliver payload: {error!r}"
            ) from error

    async def put(
        self,
        shard: int,
        group_id: int,
        item: Any,
        await_completion: bool,
        weight: int = 0,
    ) -> bool:
        """Put a payload-channel item under the group's key.

        Args:
            shard: The payload channel the item goes to.
            group_id: Group whose key the item is put under.
            item: A :class:`PayloadPart` (the finalize part, awaited) or a
                :class:`PayloadDiscard` marker (background).
            await_completion: True to await the put's settlement and return
                its success; False to monitor it in the background and
                return True.
            weight: Weight handed to the put; the finalize part carries the
                group's byte estimate so the runner's payload_queued_bytes
                gauge sums it.

        Returns:
            The settlement result when awaited, True when backgrounded.
        """
        work = self.channel_for(shard).put(
            item, weight=weight, key=payload_key_for(group_id), async_op=True
        )
        task = asyncio.create_task(self._settle_put(group_id, 0, work))
        self._track(task)
        if await_completion:
            return await task
        return True

    async def remove_key(self, shard: int, group_id: int) -> None:
        """Drop the group's payload queue, after everything already issued.

        Chains on the same key as the puts (AsyncChannelWork order), so this
        runs after the finalize part and discard marker already queued. It
        matters when a finalize part landed although its settlement timed
        out: the collector emitted a container no one will fetch.
        """
        try:
            work = self.channel_for(shard).remove_key(
                key=payload_key_for(group_id), async_op=True
            )
            await asyncio.wait_for(work.async_wait(), timeout=self._put_timeout_s)
        except BaseException as exc:
            logger.warning(
                f"remove_key for group {group_id} failed ({exc!r}); its "
                f"payload queue may hold an unfetched container."
            )

    async def aclose(self) -> None:
        """Cancel the settlements still running."""
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    def _track(self, task: asyncio.Task) -> None:
        """Track a settlement task so shutdown can cancel it."""
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _settle_put(self, write_key: Any, nbytes: int, work: Any) -> bool:
        """Wait for one payload put to settle.

        Returns:
            True if the put completed successfully, False if it failed or
            timed out. A timed-out put may still land in the channel later,
            so the failure this reports is never cleared again.
        """
        success = True
        peer_failure = None
        write_error = None
        try:
            await asyncio.wait_for(work.async_wait(), timeout=self._put_timeout_s)
        except asyncio.CancelledError:
            raise
        except (PeerCommunicationError, RayActorError) as exc:
            # The channel worker died or its collective direction failed, so
            # this is not one group's bad luck: every later put fails the
            # same way.
            success = False
            peer_failure = exc
            write_error = exc
            logger.error(
                f"Payload put reached a failed channel peer for key "
                f"{write_key!r} ({exc!r})."
            )
        except BaseException as exc:
            success = False
            write_error = exc
            logger.error(f"Payload put failed for key {write_key!r} ({exc!r}).")
        finally:
            self._pending_bytes -= nbytes
        if write_error is not None and self._last_error is None:
            self._last_error = write_error
        if peer_failure is not None:
            self._on_peer_failure(peer_failure)
        elif not success:
            await self._on_write_failure(write_key)
        return success


def _parse_logprob(entry: Any, *, topk: bool) -> tuple[float, Optional[int]]:
    """Only unselected top-K alternatives may have zero probability."""
    token_id = None
    if isinstance(entry, (list, tuple)) and entry:
        value = entry[0]
        if len(entry) > 1:
            token_id = entry[1]
    elif isinstance(entry, dict):
        value = entry.get("logprob")
        token_id = entry.get("token_id")
    else:
        value = entry

    field = "output_top_logprobs" if topk else "output_token_logprobs"
    if token_id is not None and (type(token_id) is not int or token_id < 0):
        raise ValueError(f"Invalid {field} token ID: {token_id!r}.")
    try:
        lp = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Malformed {field} entry: {entry!r}.") from exc
    if isinstance(value, bool) or not (
        _MIN_LOGPROB <= lp <= 0 or (topk and lp == -math.inf)
    ):
        raise ValueError(f"Invalid {field} logprob: {value!r}.")
    return lp, token_id


def extract_topk_logprobs(
    meta_info: dict[str, Any],
    output_ids: list[int],
    topk: int,
) -> tuple[
    Optional[list[float]], Optional[list[list[int]]], Optional[list[list[float]]]
]:
    """Extract per-token logprobs and top-K heads from SGLang ``meta_info``.

    Supports SGLang ``output_top_logprobs`` where each token entry is a list of
    ``(logprob, token_id[, text])`` tuples or dicts with
    ``logprob``/``token_id`` keys.
    """
    raw_token_lps = meta_info.get("output_token_logprobs")
    token_logprobs: Optional[list[float]] = None
    if raw_token_lps is not None:
        if not isinstance(raw_token_lps, list):
            raise ValueError(
                "output_token_logprobs must be a list, "
                f"got {type(raw_token_lps).__name__}."
            )
        if len(raw_token_lps) != len(output_ids):
            raise ValueError(
                "output_token_logprobs length mismatch "
                f"(got {len(raw_token_lps)}, expected {len(output_ids)})."
            )
        token_logprobs = []
        for pos, entry in enumerate(raw_token_lps):
            lp, token_id = _parse_logprob(entry, topk=False)
            token_logprobs.append(lp)
            if token_id is not None and token_id != output_ids[pos]:
                raise ValueError(
                    f"output_token_logprobs[{pos}] belongs to token {token_id}, "
                    f"expected output_ids[{pos}]={output_ids[pos]}."
                )

    if topk <= 0:
        return token_logprobs, None, None

    raw_topk = meta_info.get("output_top_logprobs")
    if not output_ids and raw_topk is None:
        return token_logprobs, [], []

    if not isinstance(raw_topk, list) or len(raw_topk) != len(output_ids):
        got_len = len(raw_topk) if isinstance(raw_topk, list) else None
        raise ValueError(
            f"Expected {len(output_ids)} output_top_logprobs entries for "
            f"topk={topk}, got {type(raw_topk).__name__} (len={got_len})."
        )

    topk_ids: list[list[int]] = []
    topk_lps: list[list[float]] = []
    for step_idx, step_entries in enumerate(raw_topk):
        step_ids: list[int] = []
        step_lps: list[float] = []
        if isinstance(step_entries, list):
            for entry in step_entries[:topk]:
                lp, tid = _parse_logprob(entry, topk=True)
                if tid is None or (lp == -math.inf and tid == output_ids[step_idx]):
                    raise ValueError(
                        f"Invalid output_top_logprobs entry at token {step_idx}: {entry!r}."
                    )
                step_ids.append(tid)
                step_lps.append(lp)
        if len(step_ids) < topk:
            raise ValueError(
                f"Token {step_idx} returned {len(step_ids)} output_top_logprobs "
                f"entries, expected {topk}."
            )
        topk_ids.append(step_ids)
        topk_lps.append(step_lps)
    return token_logprobs, topk_ids, topk_lps


def _estimate_part_bytes(part: PayloadPart) -> int:
    """Rough byte cost of a part's serialized token, image, and logprob payloads."""
    nbytes = (len(part.input_ids) + len(part.output_ids)) * _BYTES_PER_LIST_ELEMENT
    if part.logprobs is not None:
        nbytes += len(part.logprobs) * _BYTES_PER_LIST_ELEMENT
    if part.topk_ids is not None:
        nbytes += sum(len(row) for row in part.topk_ids) * _BYTES_PER_LIST_ELEMENT
    if part.topk_logprobs is not None:
        nbytes += sum(len(row) for row in part.topk_logprobs) * _BYTES_PER_LIST_ELEMENT
    if part.delta_text is not None:
        nbytes += len(part.delta_text)
    if part.output_text is not None:
        nbytes += len(part.output_text)
    if part.image_data is not None:
        nbytes += sum(len(img) for img in part.image_data)
    if part.new_images is not None:
        nbytes += sum(len(blob) for blob in part.new_images.values())
    return nbytes + _PART_OVERHEAD_BYTES


def estimate_payload_bytes(item: Any) -> int:
    """Recursively estimate serialized byte cost including ``torch.Tensor`` leaves."""
    if isinstance(item, PayloadPart):
        return _estimate_part_bytes(item)

    seen: set[int] = set()

    def _walk(value: Any) -> int:
        if value is None or isinstance(value, (bool, int, float)):
            return _BYTES_PER_LIST_ELEMENT
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, (np.ndarray, np.generic)):
            return int(value.nbytes)
        if isinstance(value, (bytes, bytearray, memoryview)):
            return len(value)
        if isinstance(value, str):
            return len(value)
        obj_id = id(value)
        if obj_id in seen:
            return 0
        seen.add(obj_id)
        if isinstance(value, dict):
            return sum(_walk(val) for val in value.values())
        if isinstance(value, (list, tuple)):
            if not value:
                return 0
            if isinstance(value[0], (int, float, bool)):
                return len(value) * _BYTES_PER_LIST_ELEMENT
            return sum(_walk(elem) for elem in value)
        if is_dataclass(value) and not isinstance(value, type):
            return sum(_walk(getattr(value, f.name)) for f in fields(value))
        return _BYTES_PER_LIST_ELEMENT

    return _walk(item) + _PART_OVERHEAD_BYTES


def routing_key_for(group_id: int) -> int:
    """Return the key that pins a group's requests to one engine instance.

    The granularity is the group, so all generates of a group stay on one
    server and share the first-turn prefix. Changing the routing granularity
    means changing this function only.
    """
    return group_id


def payload_key_for(group_id: int) -> int:
    """Return the key a group's payload parts are put under.

    The granularity is the group, so one keyed queue holds the whole group
    and one keyed get delivers it. Changing the payload granularity means
    changing this function only.
    """
    return group_id


def create_payload_channels(
    name: str,
    num_shards: int = 1,
    producer: Any = None,
    node_rank: Optional[int] = None,
    *,
    offload_dir: Optional[str] = None,
    offload_threshold_bytes: Optional[int] = None,
    offload_shared_fs: bool = True,
    offload_run_id: Optional[str] = None,
) -> list[Channel]:
    """Create the payload channels that sit beside one session server.

    Every channel is non-distributed and placed on the session server's node:
    the node is derived from ``producer`` (the session server's worker group
    or group name) unless ``node_rank`` pins it explicitly. With
    ``num_shards > 1`` the node runs one channel process per shard and each
    group maps to one shard, splitting the collector's CPU work across
    processes without splitting a group.

    Args:
        name: Base channel name. A single shard keeps it; shard ``i`` of a
            sharded set is named ``<name>_<i>``.
        num_shards: Number of channel processes to create on the node.
        producer: The session server's worker group or group name, used to
            resolve the node when ``node_rank`` is None.
        node_rank: Explicit node for the channels; takes precedence over
            ``producer``.
        offload_dir: Optional root directory for threshold-based disk offload.
        offload_threshold_bytes: Per-shard in-memory byte threshold above which
            finished groups are offloaded to ``offload_dir``.
        offload_shared_fs: When True, pass file references over the channel and
            let the consumer read and unlink directly; when False, load and
            unlink on the channel worker during ``on_get``.
        offload_run_id: Run-scoped subdirectory name under ``offload_dir``.

    Returns:
        The channels indexed by shard.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}.")
    hook_options: dict[str, Any] = {}
    if offload_dir is not None:
        hook_options["payload_offload_dir"] = offload_dir
        hook_options["payload_offload_shared_fs"] = offload_shared_fs
        hook_options["payload_offload_run_id"] = offload_run_id or uuid.uuid4().hex[:12]
        if offload_threshold_bytes is not None:
            hook_options["payload_offload_threshold_bytes"] = offload_threshold_bytes
    channels = []
    for shard in range(num_shards):
        shard_name = name if num_shards == 1 else f"{name}_{shard}"
        channels.append(
            Channel.create(
                name=shard_name,
                collector=PayloadCollector,
                producers=None if producer is None else [producer],
                node_rank=node_rank,
                hook_options=hook_options or None,
            )
        )
    return channels


def payload_locator_for(channel: Channel) -> str:
    """Return the locator string naming ``channel`` for a PayloadRef.

    The format is ``channel://<name>``; resolving it back is
    :func:`payload_channel_for`.
    """
    return f"channel://{channel.name}"


def payload_channel_for(locator: str, channels: Any) -> Channel:
    """Return the channel of ``channels`` that a payload locator names.

    Args:
        locator: A ``channel://<name>`` string from a PayloadRef.
        channels: Payload channels to search, in any iterable order.

    Returns:
        The channel whose name matches the locator.

    Raises:
        ValueError: If the locator is malformed or no channel matches it.
    """
    prefix = "channel://"
    if not isinstance(locator, str) or not locator.startswith(prefix):
        raise ValueError(
            f"payload locator must be a '{prefix}<name>' string, got {locator!r}."
        )
    name = locator[len(prefix) :]
    for channel in channels:
        if channel.name == name:
            return channel
    raise ValueError(f"no payload channel named {name!r} for locator {locator!r}.")

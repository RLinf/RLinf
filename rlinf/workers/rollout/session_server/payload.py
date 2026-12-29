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
import math
import time
from dataclasses import fields, is_dataclass
from typing import Any, Awaitable, Callable, ClassVar, Iterator, Optional

import numpy as np
import torch
from ray.exceptions import RayActorError

from rlinf.scheduler import (
    Channel,
    Collector,
    PeerCommunicationError,
    register_collector,
)
from rlinf.scheduler.channel.channel import DEFAULT_KEY
from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.session_server.disk_store import (
    PayloadDiskStore,
    SealedGroupResult,
    blob_nbytes,
)
from rlinf.workers.rollout.session_server.payload_schema import (
    BlobRef,
    GroupPayload,
    OffloadedBlobManifest,
    PayloadDiscard,
    PayloadPart,
)

logger = get_logger()

# Rough per-element byte cost of a serialized part's token and logprob lists;
# used for the pending-bytes backpressure, which needs an estimate, not an
# exact size.
_BYTES_PER_LIST_ELEMENT = 8
_MIN_LOGPROB = torch.finfo(torch.float32).min
_PART_OVERHEAD_BYTES = 256

__all__ = [
    "BlobRef",
    "OffloadedBlobManifest",
    "PayloadPart",
    "PayloadDiscard",
    "GroupPayload",
    "PayloadCollector",
    "PayloadWriter",
    "estimate_payload_bytes",
    "extract_topk_logprobs",
    "routing_key_for",
    "payload_key_for",
    "create_payload_channels",
    "payload_locator_for",
    "payload_channel_for",
]


@register_collector("payload")
class PayloadCollector(Collector):
    """Accumulate a group's parts on the payload channel.

    Parts are accumulated per key and held until the finalize part (``last``)
    arrives, at which point the group's parts (and hoisted deduplicated
    ``image_blobs``) are emitted as one :class:`GroupPayload` and the key's
    pending state is dropped. A :class:`PayloadDiscard` drops the key's
    pending state and emits nothing.
    """

    def __init__(self) -> None:
        """Initialize with no pending groups."""
        self._pending: dict[Any, list[PayloadPart]] = {}

    def collect(self, item: Any, key: Any) -> Iterator[tuple[Any, Any]]:
        """Fold one part into its key's state.

        Args:
            item: A :class:`PayloadPart`, or a :class:`PayloadDiscard` to
                void the key.
            key: The key the item was put under.

        Yields:
            ``(key, GroupPayload)`` when the item finalizes the group; nothing
            otherwise.

        Raises:
            TypeError: If the item is neither a PayloadPart nor a
                PayloadDiscard.
        """
        if isinstance(item, PayloadDiscard):
            self._pending.pop(key, None)
            return
        if not isinstance(item, PayloadPart):
            raise TypeError(
                f"PayloadCollector accepts PayloadPart or PayloadDiscard, "
                f"got {type(item).__name__} under key {key!r}."
            )
        parts = self._pending.setdefault(key, [])
        parts.append(item)
        if item.last:
            del self._pending[key]
            image_blobs: dict[str, bytes] = {}
            extra_blobs: dict[str, bytes | torch.Tensor] = {}
            offloaded_entries: dict[str, BlobRef] = {}
            for part in parts:
                if part.new_images:
                    image_blobs.update(part.new_images)
                    part.new_images = None
                if part.extra_blobs:
                    extra_blobs.update(part.extra_blobs)
                    part.extra_blobs = None
                if part.offloaded_blobs:
                    offloaded_entries.update(part.offloaded_blobs)
                    part.offloaded_blobs = None
            manifest: Optional[OffloadedBlobManifest] = None
            if offloaded_entries:
                if not item.blob_locator:
                    raise ValueError(
                        f"Group {item.group_id} finalized with {len(offloaded_entries)} "
                        "offloaded blob(s) but finalize part omitted blob_locator."
                    )
                manifest = OffloadedBlobManifest(
                    group_id=item.group_id,
                    locator=item.blob_locator,
                    shared=bool(item.blob_shared),
                    entries=offloaded_entries,
                )
            yield (
                key,
                GroupPayload(
                    group_id=item.group_id,
                    parts=parts,
                    image_blobs=image_blobs or None,
                    extra_blobs=extra_blobs or None,
                    offloaded_blobs=manifest,
                ),
            )


class PayloadWriter:
    """Writes the parts of every group to the payload channels.

    Owns the writes, their settlements, and the pending-byte budget. The
    caller keeps the group state: a failed settlement is reported through
    the ``on_write_failure`` callback, which voids the group and reports
    the discard. The caller also keeps the per-group settlement tasks it
    waits for at finalize; this class tracks them only to cancel them at
    shutdown.
    """

    _TOPK_STORAGE_BYTES_PER_ELEMENT: ClassVar[int] = 4
    _INT32_MAX: ClassVar[int] = 2**31 - 1
    _QUEUED_REFRESH_MIN_INTERVAL_S: ClassVar[float] = 0.5

    def __init__(
        self,
        payload_channels: list[Channel],
        max_pending_bytes: int,
        put_timeout_s: float,
        on_write_failure: Callable[[Any], Awaitable[None]],
        on_peer_failure: Callable[[BaseException], None],
        size_fn: Optional[Callable[[Any], int]] = None,
        disk_store: Optional[PayloadDiskStore] = None,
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
            disk_store: Optional :class:`PayloadDiskStore` for tiered
                off-loop disk offloading when inline channel memory crosses
                ``disk_store.config.max_memory_bytes``.
        """
        self._channels = list(payload_channels)
        self._max_pending_bytes = max_pending_bytes
        self._put_timeout_s = put_timeout_s
        self._on_write_failure = on_write_failure
        self._on_peer_failure = on_peer_failure
        self._size_fn = size_fn or estimate_payload_bytes
        self._disk_store = disk_store
        self._approx_queued_bytes = 0
        self._last_refreshed_queued_bytes = 0
        self._last_queued_refresh_at = -math.inf
        self._queued_refresh_task: Optional[
            asyncio.Task[tuple[Optional[int], Optional[BaseException]]]
        ] = None
        self._pending_bytes = 0
        self._tasks: set[asyncio.Task] = set()
        self._group_persist_tasks: dict[int, set[asyncio.Task]] = {}
        self._last_error: Optional[BaseException] = None

    @property
    def disk_store(self) -> Optional[PayloadDiskStore]:
        """Return the attached :class:`PayloadDiskStore`, if configured."""
        return self._disk_store

    @property
    def persist_enabled(self) -> bool:
        """Return True when async completed-group persistence is active."""
        return (
            self._disk_store is not None
            and self._disk_store.config.persist_completed_groups
        )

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

    async def _refresh_queued_bytes(
        self,
    ) -> tuple[Optional[int], Optional[BaseException]]:
        """Query exact live queued inline bytes across all payload channel shards.

        Returns ``(queued_bytes, None)`` on success or ``(None, exc)`` on a
        timeout or channel error without raising into ``emit_part()``.
        """
        existing = self._queued_refresh_task
        if existing is not None and not existing.done():
            return await asyncio.shield(existing)

        def _sum_shards() -> int:
            total = 0
            for channel in self._channels:
                _, weight = channel.queued_summary()
                total += int(weight)
            return total

        async def _run() -> tuple[Optional[int], Optional[BaseException]]:
            try:
                queued_bytes = await asyncio.wait_for(
                    asyncio.to_thread(_sum_shards),
                    timeout=self._put_timeout_s,
                )
            except asyncio.CancelledError:
                raise
            except (PeerCommunicationError, RayActorError) as exc:
                if self._last_error is None:
                    self._last_error = exc
                logger.error(
                    f"Payload queued_summary reached a failed channel peer ({exc!r})."
                )
                self._on_peer_failure(exc)
                return None, exc
            except TimeoutError as exc:
                logger.warning(
                    "Payload queued_summary timed out after "
                    f"{self._put_timeout_s}s; offloading conservatively."
                )
                return None, exc
            except BaseException as exc:
                if self._last_error is None:
                    self._last_error = exc
                logger.error(f"Payload queued_summary failed ({exc!r}).")
                return None, exc
            self._approx_queued_bytes = queued_bytes
            self._last_refreshed_queued_bytes = queued_bytes
            self._last_queued_refresh_at = time.monotonic()
            return queued_bytes, None

        task: asyncio.Task[tuple[Optional[int], Optional[BaseException]]] = (
            asyncio.create_task(_run())
        )
        self._queued_refresh_task = task
        self._track(task)

        def _clear_refresh(
            done: asyncio.Task[tuple[Optional[int], Optional[BaseException]]],
        ) -> None:
            if self._queued_refresh_task is done:
                self._queued_refresh_task = None

        task.add_done_callback(_clear_refresh)
        return await asyncio.shield(task)

    @staticmethod
    def _topk_keys_for(part: PayloadPart) -> tuple[str, str]:
        return (
            f"topk_ids:{part.traj_index}:{part.turn_index}",
            f"topk_logprobs:{part.traj_index}:{part.turn_index}",
        )

    @classmethod
    def _convert_topk_tables_to_tensors(
        cls,
        pending_topk: dict[str, tuple[bool, list[list[int]] | list[list[float]]]],
    ) -> dict[str, torch.Tensor]:
        """Convert offloaded top-K Python nested lists into compact CPU tensors off-loop."""
        converted: dict[str, torch.Tensor] = {}
        for key, (is_ids, rows) in pending_topk.items():
            if is_ids:
                max_id = max((max(row) for row in rows if row), default=0)
                dtype = torch.int32 if max_id <= cls._INT32_MAX else torch.int64
                converted[key] = torch.tensor(rows, dtype=dtype)
            else:
                converted[key] = torch.tensor(rows, dtype=torch.float32)
        return converted

    @classmethod
    def _extract_offload_candidates(
        cls,
        part: PayloadPart,
        min_offload_bytes: int,
        *,
        include_empty: bool = False,
    ) -> tuple[
        dict[str, bytes | torch.Tensor],
        dict[str, tuple[bool, list[list[int]] | list[list[float]]]],
        int,
    ]:
        """Collect eligible bulk blobs and top-K tables from ``part`` without mutating ``part``."""
        candidates: dict[str, bytes | torch.Tensor] = {}
        pending_topk: dict[str, tuple[bool, list[list[int]] | list[list[float]]]] = {}
        candidate_bytes = 0
        if part.new_images:
            for digest, raw_bytes in part.new_images.items():
                size = len(raw_bytes)
                if size > 0 and size >= min_offload_bytes:
                    candidates[f"img:{digest}"] = raw_bytes
                    candidate_bytes += size
        if part.extra_blobs:
            for name, value in part.extra_blobs.items():
                size = blob_nbytes(value)
                if (size > 0 or include_empty) and size >= min_offload_bytes:
                    candidates[f"extra:{name}"] = value
                    candidate_bytes += size
        if part.topk_ids and part.topk_logprobs:
            ids_elems = sum(len(row) for row in part.topk_ids)
            lps_elems = sum(len(row) for row in part.topk_logprobs)
            ids_bytes = ids_elems * cls._TOPK_STORAGE_BYTES_PER_ELEMENT
            lps_bytes = lps_elems * cls._TOPK_STORAGE_BYTES_PER_ELEMENT
            if (
                ids_bytes > 0
                and lps_bytes > 0
                and max(ids_bytes, lps_bytes) >= min_offload_bytes
            ):
                ids_key, lps_key = cls._topk_keys_for(part)
                pending_topk[ids_key] = (True, part.topk_ids)
                pending_topk[lps_key] = (False, part.topk_logprobs)
                candidate_bytes += ids_bytes + lps_bytes
        return candidates, pending_topk, candidate_bytes

    @classmethod
    def _detach_offloaded_fields(
        cls, part: PayloadPart, candidate_keys: set[str]
    ) -> None:
        """Strip offloaded blobs and top-K tables from ``part`` in place before channel transport."""
        if part.new_images:
            remaining_images = {
                digest: raw_bytes
                for digest, raw_bytes in part.new_images.items()
                if f"img:{digest}" not in candidate_keys
            }
            part.new_images = remaining_images or None
        if part.extra_blobs:
            remaining_extra = {
                name: value
                for name, value in part.extra_blobs.items()
                if f"extra:{name}" not in candidate_keys
            }
            part.extra_blobs = remaining_extra or None
        ids_key, lps_key = cls._topk_keys_for(part)
        if ids_key in candidate_keys:
            part.topk_ids = None
        if lps_key in candidate_keys:
            part.topk_logprobs = None

    async def _should_offload_part(
        self, candidate_bytes: int, in_flight_inline_bytes: int
    ) -> Optional[bool]:
        """Decide whether to offload ``candidate_bytes`` using lazy watermark refresh.

        Returns ``True`` to offload, ``False`` to keep inline, or ``None`` when
        refreshing queued bytes hit a non-timeout channel error and the caller
        must void the group without emitting.
        """
        store = self._disk_store
        if store is None or candidate_bytes <= 0:
            return False
        watermark = store.config.max_memory_bytes
        if watermark == 0:
            return True
        if in_flight_inline_bytes + candidate_bytes > watermark:
            return True
        if (
            in_flight_inline_bytes + self._approx_queued_bytes + candidate_bytes
            <= watermark
        ):
            return False
        # Throttle steady-state shard polling when a recent refresh already
        # confirmed queued inline bytes alone keep this turn above the watermark.
        if (
            time.monotonic() - self._last_queued_refresh_at
            < self._QUEUED_REFRESH_MIN_INTERVAL_S
            and in_flight_inline_bytes
            + self._last_refreshed_queued_bytes
            + candidate_bytes
            > watermark
        ):
            return True
        live_queued, refresh_error = await self._refresh_queued_bytes()
        if refresh_error is not None:
            if isinstance(refresh_error, TimeoutError):
                return True
            return None
        assert live_queued is not None
        return (in_flight_inline_bytes + live_queued + candidate_bytes) > watermark

    def _quota_wait_timeout_s(self) -> float:
        """Bound disk-quota backpressure inside ``_put_timeout_s``."""
        return max(0.0, self._put_timeout_s * 0.8)

    @staticmethod
    def _make_slim_part_copy(
        part: PayloadPart,
        offloaded_blobs: Optional[dict[str, BlobRef]],
    ) -> PayloadPart:
        """Create a shallow :class:`PayloadPart` copy with bulk fields stripped."""
        return PayloadPart(
            group_id=part.group_id,
            traj_index=part.traj_index,
            turn_index=part.turn_index,
            input_ids=part.input_ids,
            output_ids=part.output_ids,
            logprobs=part.logprobs,
            version_start=part.version_start,
            weight_version=part.weight_version,
            finish_reason=part.finish_reason,
            prev_kept_len=part.prev_kept_len,
            last=part.last,
            rewards=part.rewards,
            verdicts=part.verdicts,
            verify=part.verify,
            topk_ids=[] if part.topk_ids == [] else None,
            topk_logprobs=[] if part.topk_logprobs == [] else None,
            prompt_tokens=part.prompt_tokens,
            image_hashes=part.image_hashes,
            prefix_len=part.prefix_len,
            offloaded_blobs=dict(offloaded_blobs) if offloaded_blobs else None,
            blob_locator=None,
            blob_shared=False,
        )

    def _track_group_persist_task(self, group_id: int, task: asyncio.Task) -> None:
        self._track(task)
        group_tasks = self._group_persist_tasks.setdefault(group_id, set())
        group_tasks.add(task)

        def _cleanup(done: asyncio.Task) -> None:
            tasks = self._group_persist_tasks.get(group_id)
            if tasks is not None:
                tasks.discard(done)
                if not tasks:
                    self._group_persist_tasks.pop(group_id, None)

        task.add_done_callback(_cleanup)

    async def _persist_part_shadow(
        self,
        group_id: int,
        slim_part: PayloadPart,
        extra_candidates: dict[str, bytes | torch.Tensor],
        extra_topk: dict[str, tuple[bool, list[list[int]] | list[list[float]]]],
        extra_bytes: int,
        *,
        pre_reserved_bytes: int = 0,
    ) -> bool:
        """Asynchronously shadow one turn's ``.rblob`` backup and ``.rskel`` frame."""
        store = self._disk_store
        assert store is not None
        channel_key = payload_key_for(group_id)
        if pre_reserved_bytes > 0:
            reserved_bytes = pre_reserved_bytes
        else:
            reserved_bytes = extra_bytes
            if reserved_bytes > 0:
                self._pending_bytes += reserved_bytes
        persist_error: Optional[BaseException] = None

        async def _prepare_and_append() -> bool:
            all_blobs: dict[str, bytes | torch.Tensor] = dict(extra_candidates)
            if extra_topk:
                converted_topk = await asyncio.to_thread(
                    self._convert_topk_tables_to_tensors, extra_topk
                )
                all_blobs.update(converted_topk)
            return await store.append_persisted_part(
                group_id,
                slim_part,
                extra_blobs=all_blobs or None,
                wait_timeout_s=self._quota_wait_timeout_s(),
            )

        try:
            written = await asyncio.wait_for(
                _prepare_and_append(),
                timeout=self._put_timeout_s,
            )
            return written
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            persist_error = exc
            logger.error(
                f"Background group persistence failed for group {group_id} ({exc!r})."
            )
        finally:
            if reserved_bytes > 0:
                self._pending_bytes -= reserved_bytes

        if persist_error is not None:
            if self._last_error is None:
                self._last_error = persist_error
            # Detach current task from _group_persist_tasks before invoking
            # _on_write_failure -> _void_group -> abort_group so abort_group
            # never cancels or awaits the currently running task itself.
            current = asyncio.current_task()
            group_tasks = self._group_persist_tasks.get(group_id)
            if group_tasks is not None and current is not None:
                group_tasks.discard(current)
                if not group_tasks:
                    self._group_persist_tasks.pop(group_id, None)
            await store.abort_group(group_id)
            await self._on_write_failure(channel_key)
        return False

    async def _drain_group_persist_tasks(self, group_id: int) -> None:
        """Await all in-flight background persist tasks for ``group_id``."""
        while True:
            tasks = list(self._group_persist_tasks.get(group_id, ()))
            if not tasks:
                return
            await asyncio.gather(*tasks)

    async def _offload_and_put(
        self,
        shard: int,
        part: PayloadPart,
        candidates: dict[str, bytes | torch.Tensor],
        pending_topk: dict[str, tuple[bool, list[list[int]] | list[list[float]]]],
        candidate_bytes: int,
        inline_bytes: int,
    ) -> bool:
        """Write offloaded blobs off-loop, attach refs, then put the slim part."""
        store = self._disk_store
        assert store is not None
        group_id = part.group_id
        channel_key = payload_key_for(group_id)
        refs: Optional[dict[str, BlobRef]] = None
        offload_error: Optional[BaseException] = None

        async def _prepare_and_write() -> Optional[dict[str, BlobRef]]:
            all_blobs = dict(candidates)
            if pending_topk:
                converted_topk = await asyncio.to_thread(
                    self._convert_topk_tables_to_tensors, pending_topk
                )
                all_blobs.update(converted_topk)
            return await store.write_blobs(
                group_id,
                all_blobs,
                wait_timeout_s=self._quota_wait_timeout_s(),
                hot_offload=True,
            )

        try:
            refs = await asyncio.wait_for(
                _prepare_and_write(),
                timeout=self._put_timeout_s,
            )
        except asyncio.CancelledError:
            self._pending_bytes -= candidate_bytes + inline_bytes
            raise
        except BaseException as exc:
            offload_error = exc
            logger.error(
                f"Payload disk offload write failed for group {group_id} ({exc!r})."
            )

        if offload_error is not None:
            self._pending_bytes -= candidate_bytes + inline_bytes
            if self._last_error is None:
                self._last_error = offload_error
            await store.abort_group(group_id)
            await self._on_write_failure(channel_key)
            return False

        if refs is None or store.is_group_aborted(group_id):
            self._pending_bytes -= candidate_bytes + inline_bytes
            return False

        if refs:
            part.offloaded_blobs = refs
        # Snapshot any remaining sub-threshold inline blobs before channel
        # transport so background persistence reuses ``refs`` with zero
        # duplicate blob writes.
        if self.persist_enabled:
            rem_candidates, rem_topk, rem_bytes = self._extract_offload_candidates(
                part, 0, include_empty=True
            )
            slim_copy = self._make_slim_part_copy(part, refs)
            persist_task = asyncio.create_task(
                self._persist_part_shadow(
                    group_id, slim_copy, rem_candidates, rem_topk, rem_bytes
                )
            )
            self._track_group_persist_task(group_id, persist_task)
        # Disk write succeeded; release the transient offloaded-blob RAM budget
        # while the lightweight channel put settles.
        self._pending_bytes -= candidate_bytes
        try:
            work = self.channel_for(shard).put(
                part, weight=0, key=channel_key, async_op=True
            )
        except (PeerCommunicationError, RayActorError) as exc:
            self._pending_bytes -= inline_bytes
            if self._last_error is None:
                self._last_error = exc
            self._on_peer_failure(exc)
            return False
        except BaseException as exc:
            self._pending_bytes -= inline_bytes
            if self._last_error is None:
                self._last_error = exc
            await self._on_write_failure(channel_key)
            return False
        return await self._settle_put(channel_key, inline_bytes, work)

    async def emit_part(
        self,
        shard: int,
        part: PayloadPart,
        *,
        in_flight_inline_bytes: int = 0,
    ) -> tuple[int, Optional[asyncio.Task]]:
        """Put one agentic :class:`PayloadPart` in the background, with disk offload & backpressure."""
        store = self._disk_store
        if store is not None:
            candidates, pending_topk, candidate_bytes = (
                self._extract_offload_candidates(part, store.config.min_offload_bytes)
            )
            all_keys = set(candidates.keys()) | set(pending_topk.keys())
            if all_keys:
                should_offload = await self._should_offload_part(
                    candidate_bytes, in_flight_inline_bytes
                )
                if should_offload is None:
                    await self._on_write_failure(payload_key_for(part.group_id))
                    return 0, None
                if should_offload:
                    if store.is_group_aborted(part.group_id):
                        return 0, None
                    self._detach_offloaded_fields(part, all_keys)
                    inline_bytes = _estimate_part_bytes(part) + len(all_keys) * 192
                    total_transient = candidate_bytes + inline_bytes
                    self._pending_bytes += total_transient
                    task = asyncio.create_task(
                        self._offload_and_put(
                            shard,
                            part,
                            candidates,
                            pending_topk,
                            candidate_bytes,
                            inline_bytes,
                        )
                    )
                    self._track(task)
                    if self._pending_bytes > self._max_pending_bytes:
                        await task
                        return inline_bytes, None
                    return inline_bytes, task
            if store.is_group_aborted(part.group_id):
                return 0, None

        # Low-watermark hot path: take a shallow snapshot of bulk fields before
        # emitting to the channel so an in-process collector cannot clear them
        # before the background persistence task runs.
        persist_snapshot: Optional[
            tuple[
                PayloadPart,
                dict[str, bytes | torch.Tensor],
                dict[str, tuple[bool, list[list[int]] | list[list[float]]]],
                int,
            ]
        ] = None
        if self.persist_enabled:
            p_candidates, p_topk, p_bytes = self._extract_offload_candidates(
                part, 0, include_empty=True
            )
            slim_copy = self._make_slim_part_copy(part, part.offloaded_blobs)
            persist_snapshot = (slim_copy, p_candidates, p_topk, p_bytes)

        nbytes, hot_task = await self.emit(
            shard,
            part,
            key=payload_key_for(part.group_id),
            nbytes=_estimate_part_bytes(part),
        )
        if persist_snapshot is not None:
            slim_copy, p_candidates, p_topk, p_bytes = persist_snapshot
            if p_bytes > 0:
                self._pending_bytes += p_bytes
            persist_task = asyncio.create_task(
                self._persist_part_shadow(
                    part.group_id,
                    slim_copy,
                    p_candidates,
                    p_topk,
                    p_bytes,
                    pre_reserved_bytes=p_bytes,
                )
            )
            self._track_group_persist_task(part.group_id, persist_task)
            if self._pending_bytes > self._max_pending_bytes:
                await persist_task
        return nbytes, hot_task

    async def seal_group(
        self,
        group_id: int,
        *,
        finalize_part: Optional[PayloadPart] = None,
        task_name: Optional[str] = None,
        group_size: int = 0,
        num_gen_tokens: int = 0,
        num_generate_calls: int = 0,
    ) -> Optional[SealedGroupResult]:
        """Drain background persist tasks and seal ``group_id``'s on-disk files."""
        if self._disk_store is None:
            return None
        await self._drain_group_persist_tasks(group_id)
        return await self._disk_store.seal_group(
            group_id,
            finalize_part=finalize_part,
            task_name=task_name,
            group_size=group_size,
            num_gen_tokens=num_gen_tokens,
            num_generate_calls=num_generate_calls,
        )

    async def abort_group(self, group_id: int) -> None:
        """Cancel persist tasks, abort ``group_id`` in the disk store, and unlink files."""
        current = asyncio.current_task()
        pending_persist = [
            task
            for task in self._group_persist_tasks.pop(group_id, ())
            if task is not current
        ]
        for task in pending_persist:
            if not task.done():
                task.cancel()
        if pending_persist:
            await asyncio.gather(*pending_persist, return_exceptions=True)
        if self._disk_store is None:
            return
        await self._disk_store.abort_group(group_id)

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
            settled = await task
            if settled and weight > 0:
                self._approx_queued_bytes += int(weight)
            return settled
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
    if part.new_images is not None:
        nbytes += sum(len(blob) for blob in part.new_images.values())
    if part.extra_blobs is not None:
        nbytes += sum(blob_nbytes(value) for value in part.extra_blobs.values())
    if part.offloaded_blobs is not None:
        nbytes += len(part.offloaded_blobs) * 192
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

    Returns:
        The channels indexed by shard.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}.")
    channels = []
    for shard in range(num_shards):
        shard_name = name if num_shards == 1 else f"{name}_{shard}"
        channels.append(
            Channel.create(
                name=shard_name,
                collector=PayloadCollector,
                producers=None if producer is None else [producer],
                node_rank=node_rank,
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

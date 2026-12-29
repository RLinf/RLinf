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

"""Pure payload data structures shared between the session server and disk_store.

Keeping these dataclasses in a leaf module with zero dependencies on
:mod:`rlinf.workers.rollout.session_server.payload` or
:mod:`rlinf.workers.rollout.session_server.disk_store` guarantees a strictly
acyclic dependency graph: ``payload_schema`` <- ``disk_store`` <- ``payload``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional

if TYPE_CHECKING:
    import torch

__all__ = [
    "BlobRef",
    "GroupPayload",
    "OffloadedBlobManifest",
    "PayloadDiscard",
    "PayloadPart",
]


@dataclass(frozen=True)
class BlobRef:
    """Descriptor for one binary or tensor blob inside a group's ``.rblob`` file.

    Attributes:
        key: Canonical blob key (``"img:<sha256>"``, ``"topk_ids:<traj>:<turn>"``,
            ``"topk_logprobs:<traj>:<turn>"``, or ``"extra:<name>"``).
        offset: Byte offset inside the group's binary file.
        nbytes: Stored byte count on disk (compressed length when compressed).
        kind: Payload representation, either ``"bytes"`` or ``"tensor"``.
        dtype: Wire dtype name from :class:`BinaryFrameCodec` (e.g. ``"u8"``,
            ``"bf16"``) for tensors.
        shape: Tensor shape tuple for tensors, else ``None``.
        codec: Storage codec (``"raw"``, ``"lz4"``, or ``"zstd"``).
        raw_nbytes: Uncompressed byte count when ``codec != "raw"``, else ``None``.
    """

    key: str
    offset: int
    nbytes: int
    kind: Literal["bytes", "tensor"]
    dtype: Optional[str] = None
    shape: Optional[tuple[int, ...]] = None
    codec: str = "raw"
    raw_nbytes: Optional[int] = None


@dataclass(frozen=True)
class OffloadedBlobManifest:
    """Group-level manifest locating all offloaded blobs of one :class:`GroupPayload`.

    Attributes:
        group_id: Group owning the offloaded blobs.
        locator: ``file://<abs_path>`` on shared storage or
            ``http://<host>:<port>/payload-blobs/<token>`` on rollout-local disk.
        shared: True when ``locator`` is a shared filesystem ``file://`` URI.
        entries: Mapping from canonical blob key to :class:`BlobRef`.
    """

    group_id: int
    locator: str
    shared: bool
    entries: dict[str, BlobRef]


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
        input_ids: Compact token ids sent to the engine for this turn. When
            ``prefix_len`` is set, holds only the delta tokens appended after
            ``(prev_input_ids + prev_output_ids)[:prefix_len]``.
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
            and each trajectory's slice of the training extra fields.
        verify: Assembly-verification record, on the finalize part only and
            only in verify mode: the reference result fields the agent
            reported at close, both sides' per-turn sampling params.
        topk_ids: Optional per-token top-K candidate token ids from the
            sampler (``[num_output_tokens][K]``), collected when
            ``session_server.topk_log_probs > 0``.
        topk_logprobs: Optional per-token top-K logprobs from the sampler
            (``[num_output_tokens][K]``), collected alongside ``topk_ids``.
        prompt_tokens: Engine-reported expanded prompt token count for this
            turn, when available. Used on the read side to verify multimodal
            placeholder expansion parity.
        image_hashes: Ordered SHA-256 hex digests of images referenced by this
            turn's prompt (or only newly appended digests when ``prefix_len``
            is set), else None.
        new_images: Raw image bytes first seen on this turn within the group,
            hoisted into :attr:`GroupPayload.image_blobs` by the collector.
        prefix_len: When not None, number of leading tokens shared with the
            previous trained turn's ``input_ids + output_ids``; read-side
            assembly reconstructs this turn's full prompt from that prefix
            plus ``input_ids`` in O(L) total storage.
        extra_blobs: Optional named bulk binary or CPU tensor blobs attached to
            this turn (for example MoE routed-expert tensors), hoisted into
            :attr:`GroupPayload.extra_blobs` or offloaded to disk when above the
            inline memory watermark.
        offloaded_blobs: Mapping of canonical blob keys to :class:`BlobRef`
            descriptors for blobs offloaded off this part by :class:`PayloadWriter`.
        blob_locator: Locator for the group's offloaded blob file, populated on
            the finalize part only when at least one blob of the group offloaded.
        blob_shared: True when ``blob_locator`` points to a shared filesystem
            ``file://`` path, populated on the finalize part only.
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
    prompt_tokens: Optional[int] = None
    image_hashes: Optional[list[str]] = None
    new_images: Optional[dict[str, bytes]] = None
    prefix_len: Optional[int] = None
    extra_blobs: Optional[dict[str, bytes | torch.Tensor]] = None
    offloaded_blobs: Optional[dict[str, BlobRef]] = None
    blob_locator: Optional[str] = None
    blob_shared: bool = False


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
    side's job. Deduplicated image blobs for the group live in ``image_blobs``,
    generic bulk blobs live in ``extra_blobs``, and any blobs offloaded to disk
    are indexed by ``offloaded_blobs``.
    """

    group_id: int
    parts: list[PayloadPart]
    image_blobs: Optional[dict[str, bytes]] = None
    extra_blobs: Optional[dict[str, bytes | torch.Tensor]] = None
    offloaded_blobs: Optional[OffloadedBlobManifest] = None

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

"""Pure-Python agentic session state machine for :class:`SessionServerWorker`.

Mirrors :class:`~rlinf.workers.rollout.session_server.embodied_entry.EmbodiedEntry`
for agentic LLM rollouts: owns per-session and per-group state, enforces
single-inflight turns, forwards ``/generate`` and OpenAI ``/v1/chat/completions``
requests through the session server's backend pool, writes per-turn
:class:`PayloadPart` records through :class:`PayloadWriter`, and reports
:class:`GroupMetadata` / :class:`DiscardedGroup` records to the buffer worker.

This module intentionally has no FastAPI or uvicorn imports so that all
agentic session logic can be tested in pure Python without HTTP server extras.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from omegaconf import DictConfig

from rlinf.data.schema.reasoning_results import (
    DiscardedGroup,
    GroupMetadata,
    PayloadRef,
)
from rlinf.scheduler import Channel
from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.session_server.chat_completions import (
    ChatCheckpoint,
    ChatCompletions,
    ChatConversation,
    probe_visual_template,
)
from rlinf.workers.rollout.session_server.media_store import (
    DEFAULT_MAX_MEDIA_STORE_BYTES,
    MediaStoreCapacityError,
    SessionMediaStore,
    decode_base64_image,
    decode_image_payload,
    sniff_media_type,
)
from rlinf.workers.rollout.session_server.payload import (
    PayloadDiscard,
    PayloadPart,
    PayloadWriter,
    extract_topk_logprobs,
    payload_key_for,
    payload_locator_for,
    routing_key_for,
)
from rlinf.workers.rollout.session_server.turns import (
    TurnRecord,
    UnderreportedTruncation,
    classify_turns,
    kept_len,
    new_turn_record,
)

logger = get_logger()

_WRITE_FAILED = "payload_write_failed"
# A session serves one request at a time; a second request, or a close,
# sent while one runs gets this answer.
_SESSION_BUSY = (
    "a request of this session is still running; wait for it or abort the group"
)

# Bounded history of groups whose completion metadata was sent; guards a
# straggler abort from producing a second record for the buffer worker.
_REPORTED_HISTORY_LIMIT = 4096


def _visual_placeholder_ids(model_path: Optional[str]) -> frozenset[int]:
    """Read visual special token IDs from a local checkpoint or offline Hub cache."""
    if not model_path:
        return frozenset()
    from rlinf.utils.multimodal import get_visual_special_token_ids_from_config_file

    return frozenset(get_visual_special_token_ids_from_config_file(str(model_path)))


@dataclass(frozen=True)
class AgenticHttpResponse:
    """Pure-Python HTTP response returned by :class:`AgenticEntry`.

    ``http_server.py`` converts this into an ``aiohttp.web`` response or
    structured payload for :class:`HTTPServer`.
    """

    status_code: int
    content: Any
    media_type: Optional[str] = None
    headers: Optional[dict[str, str]] = None
    is_raw: bool = False


@dataclass
class _PreparedTurnImages:
    """Pre-decoded turn image metadata ready for engine forwarding and payload emission."""

    # Full ordered SHA-256 digests of every image in this turn's prompt.
    image_hashes: list[str]
    # Lightweight refs (/media/<digest> URL or base64) for prior committed turns.
    prior_image_data: list[str]
    # Current turn's decoded (digest, raw_bytes, media_type, b64_or_none) entries.
    current_images: list[tuple[str, bytes, str, Optional[str]]]


@dataclass
class _SessionState:
    """Per-trajectory state: the turn records and the last engine I/O.

    The last input and output token ids are kept only for the next turn's
    prefix check; logprobs never live here. ``extra_fields_train`` is the
    trajectory's slice of the training extra fields, declared at close and
    moved into the finalize part's verdicts. ``not_training_turns`` holds
    turn indexes a close dropped from the training data (a rolled-back
    retry); those turns stay in the payload but produce no sequence.
    """

    session_id: Optional[str]
    group_id: int
    traj_index: int
    turns: list[TurnRecord] = field(default_factory=list)
    last_input: Optional[list[int]] = None
    last_output: Optional[list[int]] = None
    last_image_hashes: Optional[list[str]] = None
    last_turn_index: Optional[int] = None
    sent_image_hashes: set[str] = field(default_factory=set)
    extra_fields_train: dict = field(default_factory=dict)
    not_training_turns: set = field(default_factory=set)
    # Entry mode pinned on the first committed turn ("chat", "generate", or
    # "multimodal"); mixing entry modes within one session is rejected.
    entry: Optional[str] = None
    # The chat entry's server-side conversation.
    chat: Optional[ChatConversation] = None
    # Set while a request of this session is being served, by either
    # endpoint: a session handles one request at a time.
    inflight: bool = False
    # Monotonic per-session attempt counter appended to forwarded multimodal
    # rids so retries after a failed turn never collide in SGLang rid_to_state.
    generate_attempts: int = 0
    # Cumulative lightweight image refs (digest, /media/<digest> URL when
    # use_media_urls is enabled, else base64 string) retained for incremental
    # generate_multimodal turns so raw bytes live only in SessionMediaStore.
    committed_image_refs: list[tuple[str, str]] = field(default_factory=list)
    history_bytes: int = 0


@dataclass
class _GroupState:
    """Per-group state; the completion condition reads the two sets.

    ``discard_reason`` doubles as the invalidation record: once set, late
    generate responses, closes, and rewards are dropped. A group is discarded
    by an abort (the agent's reason) or by a failed payload write
    (``payload_write_failed``). ``write_failed`` is the payload-failure flag
    finalize consults; it is recorded whatever the group's state, because a
    settlement can fail while finalize is already waiting. ``finalized``
    marks finalize as started (one-shot guard), ``reported`` as completion
    metadata actually sent; the state is dropped once reported, a discarded
    group keeps its record — without the token buffers — until its TTL
    (``rollout.router.max_idle_secs``) expires. ``payload_bytes`` counts the
    bytes this group has written to the payload channel, accumulated over
    the per-turn parts only (the finalize part is small and not counted);
    it rides on the finalize put's weight for the payload_queued_bytes
    gauge. ``verify_result`` is the agent's assembly-verification
    reference, arriving with a close.
    """

    group_id: int
    task_name: str
    group_size: int
    # Payload channel this group writes to, taken in creation order. It is
    # recorded here so every part of the group lands in one channel process,
    # and so ``payload_ref`` can name that channel.
    payload_shard: int = 0
    sessions: dict[int, _SessionState] = field(default_factory=dict)
    closed: set[int] = field(default_factory=set)
    rewarded: set[int] = field(default_factory=set)
    rewards: list[Optional[float]] = field(default_factory=list)
    task_rewards: list[Optional[float]] = field(default_factory=list)
    discard_reason: Optional[str] = None
    discarded_at: Optional[float] = None
    earliest_version: Optional[int] = None
    completion_version: Optional[int] = None
    num_gen_tokens: int = 0
    num_generate_calls: int = 0
    payload_bytes: int = 0
    verify_result: Optional[dict] = None
    finalized: bool = False
    reported: bool = False
    write_failed: bool = False
    pending_settles: list[asyncio.Task] = field(default_factory=list)
    seen_image_hashes: set[str] = field(default_factory=set)


class AgenticEntry:
    """Plugin runtime executing agentic LLM session requests on CPU."""

    @staticmethod
    def _prepare_token_id_images(
        raw_image_data: Optional[list[Any]],
        predecoded_images: Optional[list[tuple[str, bytes, str]]],
        sent_image_hashes: set[str],
        use_media_urls: bool,
        media_lookup: Optional[Callable[[str], Optional[tuple[bytes, str]]]] = None,
    ) -> _PreparedTurnImages:
        """Prepare token-ID, incremental, or chat multimodal images off the event loop.

        Reuses pre-decoded ``(digest, raw_bytes, media_type)`` tuples from
        ``ChatCompletions.render`` without re-hashing, resolves owner-scoped
        ``/media/<sha256>`` references from :meth:`register_media`, sniffs MIME
        types for raw bytes, and skips base64 encoding for images already sent
        on earlier turns when ``use_media_urls`` is enabled.
        """
        image_hashes: list[str] = []
        current_images: list[tuple[str, bytes, str, Optional[str]]] = []

        if predecoded_images is not None:
            for digest, blob, media_type in predecoded_images:
                image_hashes.append(digest)
                b64_str: Optional[str] = (
                    None
                    if (use_media_urls and digest in sent_image_hashes)
                    else base64.b64encode(blob).decode("ascii")
                )
                current_images.append((digest, blob, media_type, b64_str))
            return _PreparedTurnImages(
                image_hashes=image_hashes,
                prior_image_data=[],
                current_images=current_images,
            )

        for item in raw_image_data or ():
            blob, media_type, verified_digest = decode_image_payload(
                item, media_lookup=media_lookup
            )
            digest = (
                verified_digest
                if verified_digest is not None
                else hashlib.sha256(blob).hexdigest()
            )
            if use_media_urls and digest in sent_image_hashes:
                b64_str = None
            elif verified_digest is None and isinstance(item, str):
                b64_str = item
            else:
                b64_str = base64.b64encode(blob).decode("ascii")
            image_hashes.append(digest)
            current_images.append((digest, blob, media_type, b64_str))
        return _PreparedTurnImages(
            image_hashes=image_hashes,
            prior_image_data=[],
            current_images=current_images,
        )

    def __init__(
        self,
        cfg: DictConfig,
        *,
        rank: int,
        select_backend_client: Callable[[Optional[int]], Any],
        get_min_loaded_version: Callable[[], Optional[int]],
        record_forward: Callable[[float, int], None],
        fail_serving: Callable[[str, BaseException], None],
        metrics: dict[str, int | float],
        generate_timeout_s: float = 600.0,
        payload_put_timeout_s: float = 300.0,
        sampling_params: Optional[dict] = None,
        get_media_base_url: Optional[Callable[[], str]] = None,
    ) -> None:
        self._cfg = cfg
        self._rank = rank
        self._select_backend_client = select_backend_client
        self._get_min_loaded_version = get_min_loaded_version
        self._record_forward = record_forward
        self._fail_serving = fail_serving
        self._metrics = metrics
        self._generate_timeout_s = float(generate_timeout_s)
        self._payload_put_timeout_s = float(payload_put_timeout_s)

        session_server_cfg = cfg.session_server
        self._max_seq_length = int(cfg.runner.seq_length)
        self._per_task_generate_timeout_s = {
            str(task_name): float(settings.generate_timeout_s)
            for task_name, settings in session_server_cfg.per_task.items()
        }
        self._expected_group_size = int(cfg.algorithm.group_size)
        if sampling_params is not None:
            self._sampling_params = copy.deepcopy(sampling_params)
        else:
            from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

            self._sampling_params = SGLangWorker.get_default_sampling_params(cfg)
        self._return_logprob = bool(cfg.rollout.return_logprobs)
        self._topk_log_probs = int(session_server_cfg.get("topk_log_probs", 0))
        self._detokenize = bool(cfg.rollout.get("detokenize", True))
        model = cfg.rollout.get("model")
        self._visual_placeholder_ids = _visual_placeholder_ids(
            model.get("model_path") if model else None
        )
        self._discard_record_ttl_s = float(cfg.rollout.router.max_idle_secs)
        self._verify_assembly = bool(session_server_cfg.verify_assembly)
        self._use_media_urls = bool(session_server_cfg.get("use_media_urls", True))
        max_media_store_bytes = (
            session_server_cfg.max_media_store_bytes
            if "max_media_store_bytes" in session_server_cfg
            else DEFAULT_MAX_MEDIA_STORE_BYTES
        )
        self._chat_template_kwargs = dict(session_server_cfg.chat_template_kwargs)
        self._suppress_visual_special_tokens = bool(
            session_server_cfg.get("suppress_visual_special_tokens", False)
        )
        self._visual_logit_bias: dict[str, float] = {}
        from rlinf.utils.multimodal import (
            ImageTokenEstimator,
            build_image_token_estimator,
            get_image_placeholder_token_id_from_config_file,
        )

        model_path = model.get("model_path") if model else None
        self._image_placeholder_id: Optional[int] = (
            get_image_placeholder_token_id_from_config_file(str(model_path))
            if model_path
            else None
        )
        self._image_token_estimator: Optional[ImageTokenEstimator] = (
            build_image_token_estimator(str(model_path)) if model_path else None
        )
        self._image_token_count_cache: dict[str, int] = {}
        self._image_token_count_cache_limit = 4096
        self._image_token_count_lock = threading.Lock()
        self._text_tokenizer: Any = None
        self._text_tokenizer_lock = threading.Lock()

        self._groups: dict[int, _GroupState] = {}
        self._sessions: dict[str, _SessionState] = {}
        self._media_store = SessionMediaStore(max_bytes=max_media_store_bytes)
        self._get_media_base_url_fn = get_media_base_url
        self._media_base_url: Optional[str] = None
        self._retained_history_bytes = 0
        self._agent_output_channel: Optional[Channel] = None
        self._payload_writer: Optional[PayloadWriter] = None
        self._next_payload_shard = 0
        self._reported_groups: dict[int, tuple[str, ...]] = {}
        self._reported_sessions: dict[str, int] = {}

        for key in (
            "session_server/chat_tool_call_parse_failed",
            "session_server/chat_tool_call_responses",
            "session_server/chat_reasoning_responses",
            "session_server/prefix_continuous",
            "session_server/prefix_underreported",
            "session_server/prefix_rewritten",
            "session_server/payload_write_failed",
        ):
            self._metrics.setdefault(key, 0)

        self._chat_entry: Optional[ChatCompletions] = self._build_chat_entry()
        if self._chat_entry is not None:
            self._text_tokenizer = self._chat_entry._tokenizer.tokenizer
            self._visual_placeholder_ids |= self._chat_entry.visual_special_token_ids
            if (
                self._image_placeholder_id is None
                and self._chat_entry.image_placeholder_id is not None
            ):
                self._image_placeholder_id = self._chat_entry.image_placeholder_id
        self._setup_visual_logit_bias()

    def _get_text_tokenizer(self) -> Any:
        """Lazily load the model tokenizer for text-only incremental generate calls."""
        if self._text_tokenizer is not None:
            return self._text_tokenizer
        if self._chat_entry is not None:
            return self._chat_entry._tokenizer.tokenizer
        with self._text_tokenizer_lock:
            if self._text_tokenizer is not None:
                return self._text_tokenizer
            rollout_model = self._cfg.rollout.get("model", None)
            model_path = (
                rollout_model.get("model_path", None)
                if rollout_model is not None
                else None
            )
            if not model_path:
                raise ValueError(
                    "incremental text-only multimodal generate requires input_ids "
                    "or rollout.model.model_path to load the model tokenizer"
                )
            from rlinf.models.tokenization.hf import hf_tokenizer

            trust_remote_code = bool(
                rollout_model.get("trust_remote_code", False)
                if rollout_model is not None
                else False
            )
            tokenizer = hf_tokenizer(model_path, trust_remote_code=trust_remote_code)
            prev_visual_ids = self._visual_placeholder_ids
            _, _, probed_image_id, _, probed_visual_ids = probe_visual_template(
                tokenizer, chat_template_kwargs=self._chat_template_kwargs
            )
            discovered_visual: set[int] = set(_visual_placeholder_ids(str(model_path)))
            discovered_visual.update(probed_visual_ids)
            if self._image_placeholder_id is None and probed_image_id is not None:
                self._image_placeholder_id = probed_image_id
            if (
                self._visual_placeholder_ids
                or discovered_visual
                or self._image_token_estimator is not None
            ):
                from rlinf.utils.multimodal import (
                    get_visual_special_token_ids,
                    resolve_image_token_id,
                )

                discovered_visual.update(get_visual_special_token_ids(tokenizer))
                if self._image_placeholder_id is None:
                    try:
                        self._image_placeholder_id = resolve_image_token_id(tokenizer)
                    except ValueError:
                        pass
            if discovered_visual:
                self._visual_placeholder_ids = self._visual_placeholder_ids | frozenset(
                    discovered_visual
                )
            if self._visual_placeholder_ids != prev_visual_ids:
                self._setup_visual_logit_bias()
            self._text_tokenizer = tokenizer
            return tokenizer

    def _validate_image_placeholders(
        self, token_ids: list[int], image_count: int, *, context: str
    ) -> Optional[str]:
        """Fail fast when image placeholder count disagrees with image_data count."""
        if self._image_placeholder_id is None:
            return None
        found = token_ids.count(self._image_placeholder_id)
        if found != image_count:
            return (
                f"{context}: expected {image_count} image placeholder token(s) "
                f"(id={self._image_placeholder_id}), found {found}"
            )
        return None

    def _build_chat_entry(self) -> Optional[ChatCompletions]:
        """Build the chat route's format converter at worker initialization.

        A wrong model path or chat template fails in ``init_worker()`` instead
        of on the first chat request. A config without
        ``agentloop.agentic_tokenizer`` serves the generate entry only; chat
        requests then fail with 500.
        """
        agentloop_cfg = self._cfg.get("agentloop", None)
        family = (
            agentloop_cfg.get("agentic_tokenizer", None)
            if agentloop_cfg is not None
            else None
        )
        if family is None:
            return None
        from rlinf.agents.tokenization.agentic_tokenizer import get_agentic_tokenizer
        from rlinf.models.tokenization.hf import hf_tokenizer

        model_path = self._cfg.rollout.model.model_path
        trust_remote_code = self._cfg.rollout.model.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(
            model_path,
            trust_remote_code=trust_remote_code,
        )
        chat_entry = ChatCompletions(
            get_agentic_tokenizer(
                tokenizer,
                tokenizer_type=family,
                chat_template_kwargs=dict(self._chat_template_kwargs),
            ),
            os.path.basename(str(model_path)),
        )
        logger.info(
            "Session server %d chat entry ready (family %s)",
            self._rank,
            family,
        )
        return chat_entry

    def _setup_visual_logit_bias(self) -> None:
        """Build visual-token logit bias when suppression is opted in."""
        self._visual_logit_bias = {}
        if not self._suppress_visual_special_tokens:
            return
        token_ids = sorted(self._visual_placeholder_ids)
        self._visual_logit_bias = {str(token_id): -100.0 for token_id in token_ids}
        if self._visual_logit_bias:
            logger.info(
                "Session server %d suppressing visual special token IDs via logit_bias: %s",
                self._rank,
                token_ids,
            )

    def bind_runtime(
        self,
        *,
        agent_output_channel: Optional[Channel],
        payload_writer: PayloadWriter,
    ) -> None:
        """Bind the per-serve output channel and payload writer."""
        self._agent_output_channel = agent_output_channel
        self._payload_writer = payload_writer
        self._media_base_url = None

    def _get_media_base_url(self) -> str:
        """Return the cached ``http://host:port`` base URL for ``/media/<digest>``."""
        if self._media_base_url is not None:
            return self._media_base_url
        if self._get_media_base_url_fn is None:
            raise RuntimeError(
                "AgenticEntry requires get_media_base_url when use_media_urls is enabled"
            )
        self._media_base_url = self._get_media_base_url_fn()
        return self._media_base_url

    @staticmethod
    def _media_owner_key(session: _SessionState) -> str:
        return f"{session.group_id}:{session.traj_index}"

    def _release_session_media(self, session: _SessionState) -> None:
        self._media_store.release_owner(self._media_owner_key(session))

    def _maybe_release_discarded_group_media(self, group_id: int) -> None:
        """Release a voided group's media entries for non-inflight sessions."""
        group = self._groups.get(group_id)
        if group is None or group.discard_reason is None:
            return
        for session in group.sessions.values():
            if not session.inflight:
                self._release_session_media(session)

    def _append_history(
        self,
        session: _SessionState,
        appended_refs: list[tuple[str, str]],
    ) -> None:
        """Record committed turn image refs for incremental multimodal resend on turn 2+."""
        if not appended_refs:
            return
        added = sum(len(ref) for _, ref in appended_refs)
        session.committed_image_refs.extend(appended_refs)
        session.history_bytes += added
        self._retained_history_bytes += added

    def _clear_history(self, session: _SessionState) -> None:
        """Drop retained incremental multimodal history buffers for ``session``."""
        if session.history_bytes:
            self._retained_history_bytes = max(
                0, self._retained_history_bytes - session.history_bytes
            )
            session.history_bytes = 0
        session.committed_image_refs.clear()

    def clear_media_and_history(self) -> None:
        """Clear cached media blobs and retained stateless turn history."""
        for group in self._groups.values():
            for session in group.sessions.values():
                self._clear_history(session)
        self._media_store.clear()
        self._retained_history_bytes = 0

    def multimodal_storage_bytes(self) -> tuple[int, int]:
        """Return ``(retained_history_bytes, media_store_bytes)`` gauges."""
        return self._retained_history_bytes, self._media_store.total_bytes

    def get_media(self, digest: str) -> AgenticHttpResponse:
        """Serve raw image bytes for a content-addressed ``/media/<digest>`` URL."""
        blob = self._media_store.get(digest)
        if blob is None:
            return self._error(404, f"unknown media digest {digest}")
        raw_bytes, media_type = blob
        return self._raw_response(
            raw_bytes,
            status_code=200,
            media_type=media_type,
            headers={
                "Cache-Control": "public, max-age=3600, immutable",
                # Avoid stale keep-alive races between SGLang's pooled
                # requests.Session and uvicorn's short timeout_keep_alive.
                "Connection": "close",
            },
        )

    def expire_discard_records(self) -> None:
        """Drop discard records older than their TTL.

        The sweep piggybacks on the runner's metrics polling. The TTL matches
        the router's routing-key idle timeout: past it the group's prefix
        affinity is gone anyway, and any straggler still holding the group is
        older than any request the run will ever send for it.
        """
        now = time.monotonic()
        expired = [
            group_id
            for group_id, group in self._groups.items()
            if group.discarded_at is not None
            and now - group.discarded_at > self._discard_record_ttl_s
        ]
        for group_id in expired:
            group = self._groups.pop(group_id)
            for session in group.sessions.values():
                self._clear_history(session)
                self._release_session_media(session)
                if session.session_id is not None:
                    self._sessions.pop(session.session_id, None)

    async def create_session(self, body: dict) -> AgenticHttpResponse:
        try:
            group_id = self._int_field(body, "group_id")
            traj_index = self._int_field(body, "traj_index")
            group_size = self._int_field(body, "group_size")
        except ValueError as exc:
            return self._error(400, str(exc))
        task_name = body.get("task_name")
        if not isinstance(task_name, str) or not task_name:
            return self._error(400, "task_name must be a non-empty string")

        if group_size != self._expected_group_size:
            return self._error(
                400,
                f"group_size {group_size} does not match the configured "
                f"algorithm.group_size {self._expected_group_size}",
            )

        group = self._groups.get(group_id)
        if group is None:
            group = _GroupState(
                group_id=group_id,
                task_name=task_name,
                group_size=group_size,
                payload_shard=self._take_payload_shard(),
                rewards=[None] * group_size,
                task_rewards=[None] * group_size,
            )
            self._groups[group_id] = group
        elif group.discard_reason is not None:
            return self._error(
                410,
                f"group {group_id} was discarded ({group.discard_reason}); "
                f"issue the group again with a new group_id",
            )
        elif group.task_name != task_name or group.group_size != group_size:
            return self._error(
                400,
                f"group {group_id} exists with task_name={group.task_name}, "
                f"group_size={group.group_size}; got task_name={task_name}, "
                f"group_size={group_size}",
            )
        if traj_index in group.sessions:
            return self._error(
                400,
                f"group {group_id} already has a session for traj_index {traj_index}",
            )
        if traj_index < 0 or traj_index >= group_size:
            return self._error(
                400,
                f"traj_index {traj_index} is outside group_size {group_size}",
            )

        session = _SessionState(
            session_id=None, group_id=group_id, traj_index=traj_index
        )
        session_id = uuid.uuid4().hex[:12]
        session.session_id = session_id
        self._sessions[session_id] = session
        group.sessions[traj_index] = session
        return self._json_response({"session_id": session_id})

    def _session(
        self, sid: str
    ) -> tuple[Optional[_SessionState], Optional[tuple[int, str]]]:
        """The session of this id, or the status and message to answer with."""
        session = self._sessions.get(sid)
        if session is None:
            return None, (404, f"unknown session {sid}")
        return session, None

    def _live_group(
        self, session: _SessionState
    ) -> tuple[Optional[_GroupState], Optional[tuple[int, str]]]:
        """The group of a session, or the status and message to answer with.

        A group discarded by an abort drops everything that arrives late; one
        discarded by a failed payload write answers generate and close with
        an error so the caller learns its trajectory was not recorded. The
        abort case carries a status below 400: the caller answers its entry's
        success shape instead of an error — the agent's own abort asked for
        the group to go away, so the refusal needs no message.
        """
        group = self._groups.get(session.group_id)
        if group is None:
            return None, (
                404,
                f"group {session.group_id} is unknown or already finished",
            )
        if group.discard_reason is not None:
            if group.discard_reason == _WRITE_FAILED:
                return None, (
                    410,
                    f"group {session.group_id} was discarded ({_WRITE_FAILED})",
                )
            return None, (200, "")
        return group, None

    def _turn_refusal(self, session: _SessionState) -> Optional[tuple[int, str]]:
        """The status and message that refuse a new turn of this session, or
        None when the trajectory may take one.

        Both entries call this before they change any session state, so a
        request refused here leaves the session as it was: a trajectory
        closed since the last request keeps the turns, the not-training
        turns and the extra fields that its close already classified.
        """
        group, error = self._live_group(session)
        if error is not None:
            # An abort-discarded group answers 410 so the agent fails its
            # turn; other failures pass through.
            status, message = error
            if status < 400:
                status, message = 410, f"group {session.group_id} was discarded"
            return status, message
        if group.finalized or session.traj_index in group.closed:
            # A closed trajectory takes no more turns: its turns are already
            # classified, so another one would reach the payload without a
            # place in the training data. A close cannot arrive while a
            # request runs (a session serves one request at a time), so the
            # check holds until the request's turn is recorded.
            return (
                410,
                f"trajectory {session.traj_index} of group {session.group_id} "
                f"is already closed",
            )
        return None

    async def generate(self, sid: str, body: dict) -> AgenticHttpResponse:
        session, error = self._session(sid)
        if error is not None:
            return self._error(*error)
        if session.inflight:
            return self._error(409, _SESSION_BUSY)
        session.inflight = True
        try:
            error = self._turn_refusal(session)
            if error is not None:
                return self._error(*error)
            rlinf_block = body.get("rlinf") or {}
            prev_kept_len = rlinf_block.get("prev_kept_len")
            has_text_field = "text" in body and body["text"] is not None
            if has_text_field:
                delta_text = body.get("text")
                if not isinstance(delta_text, str) or not delta_text:
                    return self._error(
                        400, "text must be a non-empty string when provided"
                    )
                if self._verify_assembly:
                    return self._error(
                        400,
                        "verify_assembly is enabled: the multimodal entry cannot "
                        "provide a token-ID reference result",
                    )
                if session.entry is not None and session.entry != "multimodal":
                    return self._error(
                        400,
                        f"session is already using {session.entry!r} entry; "
                        "cannot mix with 'multimodal'",
                    )
                raw_input_ids = body.get("input_ids")
                if raw_input_ids is not None:
                    if not isinstance(raw_input_ids, list) or any(
                        not isinstance(tok, int) or isinstance(tok, bool)
                        for tok in raw_input_ids
                    ):
                        return self._error(
                            400, "input_ids must be a list of ints when provided"
                        )
                    if session.last_input is None and not raw_input_ids:
                        return self._error(
                            400, "first multimodal turn requires non-empty input_ids"
                        )
                raw_image_data = body.get("image_data")
                if raw_image_data is not None and (
                    not isinstance(raw_image_data, list)
                    or any(not isinstance(item, str) for item in raw_image_data)
                ):
                    return self._error(
                        400,
                        "image_data must be a list of base64 strings or session /media URLs",
                    )
                if prev_kept_len is not None and (
                    not isinstance(prev_kept_len, int) or prev_kept_len < 0
                ):
                    return self._error(
                        400, "rlinf.prev_kept_len must be a non-negative int"
                    )
                if (
                    session.turns
                    and prev_kept_len is not None
                    and prev_kept_len < session.turns[-1].output_len
                ):
                    return self._error(
                        400,
                        f"stateless multimodal session cannot truncate non-final "
                        f"turn {len(session.turns) - 1} "
                        f"(prev_kept_len={prev_kept_len} < "
                        f"output_len={session.turns[-1].output_len})",
                    )
                turn_images = list(raw_image_data) if raw_image_data is not None else []
                prior_refs = list(session.committed_image_refs)
                prior_hashes = [digest for digest, _ in prior_refs]
                prior_data = [ref for _, ref in prior_refs]
                sent_snapshot = set(session.sent_image_hashes)
                owner_media = self._media_store.snapshot_owner(
                    self._media_owner_key(session)
                )
                use_media = (
                    self._use_media_urls and self._get_media_base_url_fn is not None
                )

                def _prepare_incremental() -> tuple[
                    list[int],
                    int,
                    Optional[_PreparedTurnImages],
                ]:
                    if raw_input_ids is not None:
                        delta_ids = list(raw_input_ids)
                    else:
                        tok = self._get_text_tokenizer()
                        delta_ids = [
                            int(t)
                            for t in tok.encode(delta_text, add_special_tokens=False)
                        ]
                    prepared_new = (
                        self._prepare_token_id_images(
                            turn_images,
                            None,
                            sent_snapshot,
                            use_media,
                            owner_media.get,
                        )
                        if turn_images
                        else None
                    )
                    current_images = (
                        prepared_new.current_images if prepared_new is not None else []
                    )
                    all_hashes = prior_hashes + (
                        prepared_new.image_hashes if prepared_new is not None else []
                    )
                    prepared = (
                        _PreparedTurnImages(
                            image_hashes=all_hashes,
                            prior_image_data=prior_data,
                            current_images=current_images,
                        )
                        if all_hashes
                        else None
                    )
                    return delta_ids, len(current_images), prepared

                try:
                    (
                        delta_ids,
                        new_image_count,
                        prepared_images,
                    ) = await asyncio.to_thread(_prepare_incremental)
                except ValueError as exc:
                    return self._error(
                        400, f"invalid incremental multimodal request: {exc}"
                    )
                error = self._turn_refusal(session)
                if error is not None:
                    return self._error(*error)
                if session.last_input is None and not delta_ids:
                    return self._error(
                        400, "first multimodal turn requires non-empty prompt tokens"
                    )
                placeholder_err = self._validate_image_placeholders(
                    delta_ids,
                    new_image_count,
                    context="incremental multimodal turn",
                )
                if placeholder_err is not None:
                    return self._error(400, placeholder_err)
                prev_ids = (session.last_input or []) + (session.last_output or [])
                full_input_ids = prev_ids + delta_ids
                excluded = (
                    "rlinf",
                    "input_ids",
                    "sampling_params",
                    "text",
                    "image_data",
                )
                passthrough = {
                    key: value for key, value in body.items() if key not in excluded
                }
                session.generate_attempts += 1
                passthrough.setdefault(
                    "rid",
                    f"ss{self._rank}-g{session.group_id}"
                    f"-t{session.traj_index}-k{len(session.turns)}"
                    f"-a{session.generate_attempts}",
                )
                sampling_overrides = dict(body.get("sampling_params") or {})
                sampling_overrides.setdefault("no_stop_trim", True)
                sampling_overrides.setdefault("skip_special_tokens", False)
                sampling_overrides.setdefault("spaces_between_special_tokens", False)
                result, error = await self._generate_core(
                    session,
                    full_input_ids,
                    sampling_overrides,
                    prev_kept_len,
                    passthrough,
                    prepared_images=prepared_images,
                    entry="multimodal",
                )
                if error is not None:
                    return self._error(*error)
                content: dict[str, Any] = {
                    "output_ids": list(result["output_ids"]),
                    "finish_reason": dict(result["finish_reason"]),
                    "weight_version": result["weight_version"],
                    "cached_tokens": result["cached_tokens"],
                    "text": result.get("text") or "",
                    "prompt_tokens": result.get("prompt_tokens", 0),
                }
                return self._json_response(content)

            excluded = ("rlinf", "input_ids", "sampling_params", "text")
            # Every other body field rides through to the engine unchanged:
            # the request is sglang's /generate shape apart from the rlinf
            # block.
            passthrough = {
                key: value for key, value in body.items() if key not in excluded
            }
            result, error = await self._generate_core(
                session,
                body.get("input_ids"),
                body.get("sampling_params"),
                prev_kept_len,
                passthrough,
                entry="generate",
            )
            if error is not None:
                return self._error(*error)
            content = {
                "output_ids": list(result["output_ids"]),
                "finish_reason": dict(result["finish_reason"]),
                "weight_version": result["weight_version"],
                "cached_tokens": result["cached_tokens"],
            }
            if self._verify_assembly:
                # Only the verification needs the agent-side logprobs; normal
                # responses keep them out of the data plane.
                content["logprobs"] = result["logprobs"]
            return self._json_response(content)
        finally:
            session.inflight = False
            self._maybe_release_discarded_group_media(session.group_id)

    async def _generate_core(
        self,
        session: _SessionState,
        input_ids: Any,
        sampling_overrides: Any,
        prev_kept_len: Optional[int],
        body_fields: Optional[dict] = None,
        *,
        prepared_images: Optional[_PreparedTurnImages] = None,
        entry: str = "generate",
    ) -> tuple[Optional[dict], Optional[tuple[int, str]]]:
        """Run one generation turn for ``session``; all entries share it.

        Validates the inputs, records the prefix bookkeeping, forwards to
        the router (serving multimodal turn images via content-addressed
        ``/media/<digest>`` URLs when enabled), checks the abort /
        weight-version contracts, writes the payload part, and updates the
        metrics and versions. The caller has already checked with
        :meth:`_turn_refusal` that the trajectory may take a turn, before
        changing any session state.
        """
        if session.entry is not None and session.entry != entry:
            return None, (
                400,
                f"session is already using {session.entry!r} entry; "
                f"cannot mix with {entry!r}",
            )
        if not isinstance(input_ids, list) or not input_ids:
            return None, (400, "input_ids must be a non-empty list")
        if prev_kept_len is not None and (
            not isinstance(prev_kept_len, int) or prev_kept_len < 0
        ):
            return None, (400, "rlinf.prev_kept_len must be a non-negative int")
        version_start = self._get_min_loaded_version()
        if version_start is None:
            return None, (
                500,
                "no loaded weight versions were recorded; the runner must "
                "call set_loaded_versions before the first generate",
            )

        group = self._groups[session.group_id]
        forwarded = dict(body_fields or {})
        forwarded["sampling_params"] = self._merged_sampling_params(sampling_overrides)
        routing_key = routing_key_for(session.group_id)
        owner = self._media_owner_key(session)
        added_digests: set[str] = set()
        image_hashes: Optional[list[str]] = None
        prior_image_data: list[str] = []
        current_images: list[tuple[str, bytes, str, Optional[str]]] = []

        use_media = self._use_media_urls and self._get_media_base_url_fn is not None
        if prepared_images is not None:
            if prepared_images.image_hashes:
                image_hashes = list(prepared_images.image_hashes)
                prior_image_data = list(prepared_images.prior_image_data)
                current_images = list(prepared_images.current_images)
        else:
            raw_image_data = forwarded.get("image_data")
            if raw_image_data is not None:
                if not isinstance(raw_image_data, list):
                    return None, (400, "image_data must be a list when provided")
                owner_media = self._media_store.snapshot_owner(owner)
                try:
                    prepared_tok = await asyncio.to_thread(
                        self._prepare_token_id_images,
                        raw_image_data,
                        None,
                        set(session.sent_image_hashes),
                        use_media,
                        owner_media.get,
                    )
                except ValueError as exc:
                    return None, (400, str(exc))
                if prepared_tok.image_hashes:
                    image_hashes = prepared_tok.image_hashes
                    prior_image_data = prepared_tok.prior_image_data
                    current_images = prepared_tok.current_images
                else:
                    forwarded.pop("image_data", None)

        group = self._groups.get(session.group_id)
        if group is None or group.discard_reason is not None:
            return None, (410, f"group {session.group_id} was discarded")

        if image_hashes is not None:
            placeholder_err = self._validate_image_placeholders(
                input_ids,
                len(image_hashes),
                context=f"group {session.group_id} traj {session.traj_index} turn {len(session.turns)}",
            )
            if placeholder_err is not None:
                return None, (400, placeholder_err)

        turn = new_turn_record(
            input_ids,
            session.last_input,
            session.last_output,
            prev_kept_len,
            image_hashes=image_hashes,
            previous_image_hashes=session.last_image_hashes,
            previous_turn_index=session.last_turn_index,
        )

        committed_turn_refs: list[tuple[str, str]] = []
        forwarded["input_ids"] = input_ids
        if image_hashes is not None:
            if use_media and current_images:
                try:
                    media_urls, added_digests = self._media_store.commit_prepared(
                        owner,
                        [(d, raw, mt) for d, raw, mt, _ in current_images],
                        base_url=self._get_media_base_url(),
                    )
                except MediaStoreCapacityError as exc:
                    return None, (503, str(exc))
                current_data: list[str] = []
                for (img_hash, raw, _mt, b64), url in zip(current_images, media_urls):
                    if img_hash in session.sent_image_hashes:
                        current_data.append(url)
                    else:
                        current_data.append(
                            b64
                            if b64 is not None
                            else base64.b64encode(raw).decode("ascii")
                        )
                    committed_turn_refs.append((img_hash, url))
                forwarded["image_data"] = prior_image_data + current_data
            elif current_images:
                current_data = [
                    b64 if b64 is not None else base64.b64encode(raw).decode("ascii")
                    for _d, raw, _mt, b64 in current_images
                ]
                committed_turn_refs = [
                    (img_hash, b64_str)
                    for (img_hash, _raw, _mt, _b64), b64_str in zip(
                        current_images, current_data
                    )
                ]
                forwarded["image_data"] = prior_image_data + current_data
            else:
                forwarded["image_data"] = list(prior_image_data)
        topk_num = self._topk_log_probs
        need_topk = topk_num > 0
        forwarded["return_logprob"] = self._return_logprob or need_topk
        if need_topk:
            forwarded["top_logprobs_num"] = topk_num

        turn_committed = False
        try:
            if group.discard_reason is not None:
                return None, (410, f"group {session.group_id} was discarded")
            try:
                result = await self._forward_generate(
                    forwarded, routing_key, group.task_name
                )
            except Exception as exc:
                logger.error(
                    "Session server generate forward failed (group %d, traj %d): %r",
                    session.group_id,
                    session.traj_index,
                    exc,
                )
                return None, (500, f"forwarding to the router failed: {exc!r}")

            meta_info = result.get("meta_info") or {}
            output_ids = result.get("output_ids")
            if not isinstance(output_ids, list):
                return None, (
                    500,
                    f"the router response has no output_ids; got keys {sorted(result)}",
                )
            finish_reason = meta_info.get("finish_reason") or {}
            if finish_reason.get("type") == "abort":
                # HTTP 200 with a truncated output is how an engine-side abort
                # surfaces; half a turn must never reach the payload.
                return None, (
                    503,
                    "the engine aborted this generation; the turn failed and "
                    "no payload was written",
                )
            if any(type(token) is not int or token < 0 for token in output_ids):
                return None, (500, "engine output_ids must be non-negative integers")
            weight_version = meta_info.get("weight_version")
            if weight_version == "default":
                return None, (
                    500,
                    'the engine reported weight_version "default": it has not '
                    "been written a version yet; staleness cannot be computed",
                )
            try:
                weight_version = int(weight_version)
            except (TypeError, ValueError):
                return None, (
                    500,
                    f"the engine reported a non-integer weight_version {weight_version!r}",
                )

            # The group may have been discarded while this request was in
            # flight; a late response writes neither payload nor state.
            group = self._groups.get(session.group_id)
            if group is None or group.discard_reason is not None:
                logger.warning(
                    "Dropping a generate response for discarded group %d (traj %d).",
                    session.group_id,
                    session.traj_index,
                )
                return None, (410, f"group {session.group_id} was discarded")

            # HF counts every image/video pad as a feature slot, and Megatron
            # rejects stray visual special tokens outside real image spans.
            # On any VLM checkpoint (visual placeholder IDs present), void the
            # group immediately even for text-only turns so stray visual tokens
            # can never crash downstream actor forward passes.
            if self._visual_placeholder_ids:
                unexpected = self._visual_placeholder_ids.intersection(output_ids)
                if unexpected:
                    reason = (
                        f"group {session.group_id} trajectory {session.traj_index} "
                        f"turn {len(session.turns)} generated visual placeholder "
                        f"IDs {sorted(unexpected)}"
                    )
                    await self._void_group(session.group_id, reason)
                    return None, (410, reason)

            logprobs = None
            topk_ids = None
            topk_logprobs = None
            if need_topk or self._return_logprob:
                try:
                    token_lps, topk_ids, topk_logprobs = extract_topk_logprobs(
                        meta_info, output_ids, topk_num
                    )
                except ValueError as exc:
                    return None, (500, f"invalid engine logprobs: {exc}")
                if self._return_logprob:
                    if len(output_ids) == 0 and token_lps is None:
                        logprobs = []
                    elif token_lps is None:
                        return None, (500, "engine omitted output_token_logprobs")
                    else:
                        logprobs = token_lps

            output_text = result.get("text")
            prompt_tokens = meta_info.get("prompt_tokens")
            if isinstance(prompt_tokens, str) and prompt_tokens.isdecimal():
                prompt_tokens = int(prompt_tokens)
            if prompt_tokens is not None and (
                type(prompt_tokens) is not int or prompt_tokens < 0
            ):
                return None, (
                    500,
                    "engine prompt_tokens must be a non-negative integer",
                )
            turn.output_len = len(output_ids)
            new_images: dict[str, bytes] = {}
            for img_hash, img_bytes, _, _ in current_images:
                if img_hash not in group.seen_image_hashes:
                    group.seen_image_hashes.add(img_hash)
                    new_images[img_hash] = img_bytes
            use_delta = (
                session.last_input is not None
                and turn.continues_prev is not False
                and turn.lcp is not None
                and turn.lcp >= len(session.last_input)
            )
            if use_delta:
                assert turn.lcp is not None
                part_prefix_len: Optional[int] = turn.lcp
                part_prefix_turn_index: Optional[int] = session.last_turn_index
                part_input_ids = list(input_ids[turn.lcp :])
                prev_img_count = len(session.last_image_hashes or ())
                part_image_hashes: Optional[list[str]] = (
                    list(image_hashes[prev_img_count:]) or None
                    if image_hashes is not None
                    else None
                )
            else:
                part_prefix_len = None
                part_prefix_turn_index = None
                part_input_ids = list(input_ids)
                part_image_hashes = (
                    list(image_hashes) if image_hashes is not None else None
                )
            turn_index = len(session.turns)
            part = PayloadPart(
                group_id=session.group_id,
                traj_index=session.traj_index,
                turn_index=turn_index,
                input_ids=part_input_ids,
                output_ids=list(output_ids),
                logprobs=logprobs,
                version_start=version_start,
                weight_version=weight_version,
                finish_reason=dict(finish_reason),
                prev_kept_len=prev_kept_len,
                topk_ids=topk_ids,
                topk_logprobs=topk_logprobs,
                prompt_tokens=prompt_tokens,
                image_hashes=part_image_hashes,
                new_images=new_images or None,
                prefix_len=part_prefix_len,
                prefix_turn_index=part_prefix_turn_index,
            )
            await self._emit_part(session, part)
            if group.discard_reason is not None:
                # The settlement of this turn's put (inline backpressure) or of
                # an earlier one (a background task that ran during the await)
                # failed and voided the group: the turn is not recorded, so the
                # response is rejected like any other post-discard request.
                return None, (410, f"group {session.group_id} was discarded")
            if session.entry is None:
                session.entry = entry
            session.turns.append(turn)
            if turn.continues_prev is False:
                # The arrival-time classification found a break inside the
                # previous input, which is a history rewrite. Counted here: a
                # turn a failed forward never records is no rewrite either.
                self._metrics["session_server/prefix_rewritten"] += 1
            session.last_input = list(input_ids)
            session.last_image_hashes = list(image_hashes) if image_hashes else None
            session.last_turn_index = turn_index
            if image_hashes:
                session.sent_image_hashes.update(image_hashes)
            if entry == "multimodal" and committed_turn_refs:
                self._append_history(session, committed_turn_refs)
            session.last_output = list(output_ids)
            if self._verify_assembly:
                turn.merged_sampling_params = forwarded["sampling_params"]
            group.num_gen_tokens += len(output_ids)
            group.num_generate_calls += 1
            self._apply_version(group, version_start)
            self._apply_version(group, weight_version)
            turn_committed = True

            return (
                {
                    "text": output_text,
                    "output_ids": list(output_ids),
                    "finish_reason": dict(finish_reason),
                    "weight_version": weight_version,
                    "cached_tokens": meta_info.get("cached_tokens", 0),
                    "prompt_tokens": prompt_tokens or 0,
                    "logprobs": logprobs if self._verify_assembly else None,
                },
                None,
            )
        finally:
            if added_digests and not turn_committed:
                self._media_store.rollback_owner_digests(owner, added_digests)

    def _merged_sampling_params(self, overrides: Any) -> dict:
        """Config defaults merged with this call's overrides, in the order
        the rollout worker would have applied them."""
        params = copy.deepcopy(self._sampling_params)
        if isinstance(overrides, dict):
            params.update(overrides)
        if self._visual_logit_bias:
            merged_bias = dict(self._visual_logit_bias)
            caller_bias = params.get("logit_bias")
            if isinstance(caller_bias, dict):
                merged_bias.update(caller_bias)
            params["logit_bias"] = merged_bias
        return params

    async def _forward_generate(
        self, body: dict, routing_key: int, task_name: str
    ) -> dict:
        """POST to the router's /generate; connect failures are retried.

        Only ``ClientConnectorError`` is retried: the connection was never
        established, so the request was never sent and resending draws no new
        sample. Timeouts and every other error raise without a retry — a
        read timeout means the request may already have been sampled, so
        resending would re-roll the turn, and the failure goes back to the
        agent instead.
        """
        import aiohttp

        timeout_s = self._per_task_generate_timeout_s.get(
            task_name, self._generate_timeout_s
        )
        headers = {"X-SMG-Routing-Key": str(routing_key)}
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return await self._post_generate(body, headers, routing_key, timeout_s)
            except aiohttp.ClientConnectorError as exc:
                logger.warning(
                    "Router connection error on generate attempt %d/%d (%s: %s), retrying",
                    attempt + 1,
                    max_retries + 1,
                    type(exc).__name__,
                    exc,
                )
                await asyncio.sleep(0.5 * (attempt + 1))
        return await self._post_generate(body, headers, routing_key, timeout_s)

    async def _post_generate(
        self,
        body: dict,
        headers: dict[str, str],
        routing_key: int,
        timeout_s: float,
    ) -> dict:
        """One /generate POST, with the forward-time metrics accounted."""
        started = asyncio.get_running_loop().time()
        client = self._select_backend_client(routing_key)
        result = await client.async_post(
            "/generate", body, headers=headers, timeout_s=timeout_s
        )
        elapsed = asyncio.get_running_loop().time() - started
        self._record_forward(elapsed, 1)
        return result

    async def chat_completions(self, sid: str, body: dict) -> AgenticHttpResponse:
        """One POST /sessions/{sid}/v1/chat/completions.

        The chat entry is the one that answers an OpenAI client, so its
        errors and its response body use the OpenAI shapes; between those
        two ends it renders the request, forwards it through the same
        generate core, and parses the engine's answer back into a message.
        """
        session, error = self._session(sid)
        if error is not None:
            return self._openai_error(*error, "unknown_session")
        if self._verify_assembly:
            # The assembly check compares against a reference the agent side
            # assembles from token ids; a chat client holds no tokens.
            return self._openai_error(
                400,
                "verify_assembly is enabled: the chat completions entry "
                "cannot provide a reference result",
                "verify_assembly_enabled",
            )
        if self._chat_entry is None:
            return self._openai_error(
                500,
                "this session server has no agentic tokenizer configured "
                "(agentloop.agentic_tokenizer); the chat entry needs one",
                "no_agentic_tokenizer",
            )
        reason = self._chat_entry.check_request(
            body, self._merged_sampling_params(None)
        )
        if reason is not None:
            return self._openai_error(400, reason, "invalid_request")
        if session.inflight:
            return self._openai_error(409, _SESSION_BUSY, "session_busy")
        session.inflight = True
        try:
            error = self._turn_refusal(session)
            if error is not None:
                return self._openai_error(*error, "generation_failed")
            if session.entry is not None and session.entry != "chat":
                return self._openai_error(
                    400,
                    f"session is already using {session.entry!r} entry; "
                    "cannot mix with 'chat'",
                    "invalid_request",
                )
            messages = body["messages"]
            tools = body.get("tools")
            prior_chat = session.chat
            prior_tokens = (session.last_input or []) + (session.last_output or [])
            sent_snapshot = set(session.sent_image_hashes)
            owner_media = self._media_store.snapshot_owner(
                self._media_owner_key(session)
            )
            use_media = self._use_media_urls and self._get_media_base_url_fn is not None

            def _render_and_prepare() -> tuple[
                Any,
                int,
                Optional[_PreparedTurnImages],
            ]:
                rendered_out = self._chat_entry.render(
                    prior_chat,
                    prior_tokens,
                    messages,
                    tools,
                    media_lookup=owner_media.get,
                )
                est_prompt_len = self._estimate_chat_prompt_tokens(rendered_out)
                prepared_out = None
                if rendered_out.image_bytes and rendered_out.image_hashes:
                    media_types = rendered_out.image_media_types or [
                        sniff_media_type(blob) for blob in rendered_out.image_bytes
                    ]
                    predecoded = list(
                        zip(
                            rendered_out.image_hashes,
                            rendered_out.image_bytes,
                            media_types,
                        )
                    )
                    prepared_out = self._prepare_token_id_images(
                        None, predecoded, sent_snapshot, use_media
                    )
                return rendered_out, est_prompt_len, prepared_out

            try:
                rendered, prompt_len, prepared_images = await asyncio.to_thread(
                    _render_and_prepare
                )
            except ValueError as exc:
                return self._openai_error(400, str(exc), "invalid_request")
            error = self._turn_refusal(session)
            if error is not None:
                return self._openai_error(
                    error[0],
                    error[1],
                    "group_discarded" if error[0] == 410 else "invalid_request",
                )
            # A turn's prompt and answer together have to fit in the length
            # the actor trains on. A chat client cannot know that limit, so
            # the entry holds it: the answer gets whatever room the prompt
            # leaves, and a prompt that does not fit is refused before
            # anything is recorded.
            max_len = self._session_max_len(session)
            if prompt_len >= max_len:
                return self._openai_error(
                    400,
                    f"the prompt has {prompt_len} tokens and the "
                    f"training sequence length is {max_len}",
                    "context_length_exceeded",
                )
            overrides = self._chat_entry.sampling_overrides(body)
            merged_params = self._merged_sampling_params(overrides)
            overrides["max_new_tokens"] = min(
                int(merged_params["max_new_tokens"]),
                max_len - prompt_len,
            )
            if not self._detokenize and not merged_params.get("stop_token_ids"):
                default_stop_ids = self._chat_entry.default_stop_token_ids()
                if default_stop_ids:
                    overrides["stop_token_ids"] = list(default_stop_ids)
            if rendered.rollback:
                self._roll_back_last_turn(session)
            # Captured before the forward: this is where a later retry of
            # this request rolls back to.
            checkpoint = ChatCheckpoint(
                messages=(
                    list(session.chat.messages) if session.chat is not None else []
                ),
                last_input=session.last_input,
                last_output=session.last_output,
                tools=session.chat.tools if session.chat is not None else tools,
                last_image_hashes=(
                    list(session.last_image_hashes)
                    if session.last_image_hashes
                    else None
                ),
                last_turn_index=session.last_turn_index,
            )
            result, error = await self._generate_core(
                session,
                list(rendered.input_ids),
                overrides,
                None,
                None,
                prepared_images=prepared_images,
                entry="chat",
            )
            if error is not None:
                return self._openai_error(*error, "generation_failed")
            text = result.get("text")
            if text is None:
                # The engines were started without a tokenizer
                # (rollout.detokenize off), so the response has no text to
                # parse: decode the ids here instead.
                text = self._chat_entry.decode_output(
                    result["output_ids"],
                    (result.get("finish_reason") or {}).get("matched"),
                )
            parsed = self._chat_entry.parse(
                text,
                rendered.input_ids,
                tools,
                body.get("tool_choice") or "auto",
            )
            if parsed.has_reasoning:
                self._metrics["session_server/chat_reasoning_responses"] += 1
            if parsed.has_tool_calls:
                self._metrics["session_server/chat_tool_call_responses"] += 1
            if parsed.tool_call_parse_failed:
                self._metrics["session_server/chat_tool_call_parse_failed"] += 1
            session.chat = ChatConversation(
                messages=[*rendered.messages, parsed.message],
                tools=tools,
                checkpoint=checkpoint,
                image_hashes=(
                    list(rendered.image_hashes) if rendered.image_hashes else None
                ),
            )
            response = self._chat_entry.response_body(
                body, parsed, result, rendered.input_ids
            )
            if body.get("stream"):
                return self._raw_response(
                    self._chat_entry.stream_body(response),
                    status_code=200,
                    media_type="text/event-stream",
                    headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
                )
            return self._json_response(response)
        finally:
            session.inflight = False
            self._maybe_release_discarded_group_media(session.group_id)

    def _estimate_chat_prompt_tokens(self, rendered: Any) -> int:
        """Return expanded prompt token count for a rendered chat request."""
        compact_len = len(rendered.input_ids)
        if (
            not rendered.image_bytes
            or not rendered.image_hashes
            or self._image_token_estimator is None
        ):
            return compact_len
        extra_tokens = 0
        for img_hash, blob in zip(rendered.image_hashes, rendered.image_bytes):
            with self._image_token_count_lock:
                cached = self._image_token_count_cache.get(img_hash)
                if cached is not None:
                    self._image_token_count_cache[img_hash] = (
                        self._image_token_count_cache.pop(img_hash)
                    )
            if cached is not None:
                num_tokens = cached
            else:
                try:
                    num_tokens = self._image_token_estimator(blob)
                except Exception as exc:
                    raise ValueError(f"invalid image payload: {exc}") from exc
                with self._image_token_count_lock:
                    self._image_token_count_cache.pop(img_hash, None)
                    while (
                        len(self._image_token_count_cache)
                        >= self._image_token_count_cache_limit
                    ):
                        self._image_token_count_cache.pop(
                            next(iter(self._image_token_count_cache))
                        )
                    self._image_token_count_cache[img_hash] = num_tokens
            extra_tokens += max(0, num_tokens - 1)
        return compact_len + extra_tokens

    def _session_max_len(self, session: _SessionState) -> int:
        """The longest sequence this session's turns may produce.

        The one place a length limit is decided, so a task that needs its
        own (a per-task key beside the generate timeout, for example) is
        added here alone. Today every session gets the length the actor
        trains on.
        """
        return self._max_seq_length

    def _roll_back_last_turn(self, session: _SessionState) -> None:
        """Drop the session's last turn from the training data.

        The rollback happens before the forward, and a failure of the
        retried request does not undo it: the request repeating the previous
        one means the agent never used that turn's answer, so that turn must
        not train whatever the retry does. The conversation and
        ``last_input`` / ``last_output`` are restored from the checkpoint
        here because the generate core derives the new turn's prefix match
        from them, and the match must be taken against the kept turn, not
        the abandoned one. The checkpoint is consumed: restoring it again
        would roll back the same turn twice, and a request that needs to go
        back further re-renders the whole conversation. The abandoned turn
        keeps its payload: the engine already sampled it.
        """
        checkpoint = session.chat.checkpoint
        session.not_training_turns.add(len(session.turns) - 1)
        session.chat = ChatConversation(
            messages=list(checkpoint.messages),
            tools=checkpoint.tools,
            checkpoint=None,
            image_hashes=(
                list(checkpoint.last_image_hashes)
                if checkpoint.last_image_hashes
                else None
            ),
        )
        session.last_input = (
            None if checkpoint.last_input is None else list(checkpoint.last_input)
        )
        session.last_output = (
            None if checkpoint.last_output is None else list(checkpoint.last_output)
        )
        session.last_image_hashes = (
            None
            if checkpoint.last_image_hashes is None
            else list(checkpoint.last_image_hashes)
        )
        session.last_turn_index = checkpoint.last_turn_index

    @staticmethod
    def _prepare_registered_media(
        raw_data: Any, explicit_media_type: Any
    ) -> tuple[str, bytes, str]:
        """Decode and hash one registered image off the event loop."""
        if isinstance(raw_data, (bytes, bytearray)):
            if not raw_data:
                raise ValueError("register_media image payload must be non-empty.")
            raw_bytes = bytes(raw_data)
            media_type = str(explicit_media_type or sniff_media_type(raw_bytes))
        elif isinstance(raw_data, str) and raw_data:
            raw_bytes, detected_mt = decode_base64_image(raw_data)
            media_type = str(explicit_media_type or detected_mt)
        else:
            raise ValueError(
                "register_media requires non-empty 'data' bytes or base64."
            )
        digest = hashlib.sha256(raw_bytes).hexdigest()
        return digest, raw_bytes, media_type

    async def register_media(self, sid: str, body: dict) -> AgenticHttpResponse:
        """Store raw image bytes in ``SessionMediaStore`` and return a ``/media/<sha256>`` URL.

        The returned URL is scoped to this session and can be passed in
        subsequent ``/v1/chat/completions``, token-ID ``/generate``, or
        incremental multimodal ``/generate`` requests for the same session.
        """
        session, error = self._session(sid)
        if error is not None:
            return self._error(*error)
        refusal = self._turn_refusal(session)
        if refusal is not None:
            return self._error(*refusal)
        raw_data = body.get("data")
        explicit_media_type = body.get("media_type")
        try:
            digest, raw_bytes, media_type = await asyncio.to_thread(
                self._prepare_registered_media, raw_data, explicit_media_type
            )
        except ValueError as exc:
            return self._error(400, str(exc))
        # Re-check after thread hop in case a sibling aborted or closed the session.
        refusal = self._turn_refusal(session)
        if refusal is not None:
            return self._error(*refusal)
        base_url = (
            self._get_media_base_url()
            if self._get_media_base_url_fn is not None
            else ""
        )
        owner = self._media_owner_key(session)
        try:
            urls, _ = self._media_store.commit_prepared(
                owner,
                [(digest, raw_bytes, media_type)],
                base_url=base_url,
            )
        except MediaStoreCapacityError as exc:
            return self._error(503, str(exc))
        return self._json_response(
            {"digest": digest, "url": urls[0], "media_type": media_type}
        )

    async def abandon_turns(self, sid: str, body: dict) -> AgenticHttpResponse:
        """Mark the most recent ``count`` committed turns as non-training."""
        session, error = self._session(sid)
        if error is not None:
            return self._error(*error)
        if session.inflight:
            return self._error(409, _SESSION_BUSY)
        refusal = self._turn_refusal(session)
        if refusal is not None:
            return self._error(*refusal)
        if session.entry == "multimodal":
            return self._error(
                400,
                "abandon_turns is not supported for incremental 'multimodal' "
                "sessions; pass masked_turns to close_session instead",
            )
        raw_count = body.get("count", 1)
        if (
            isinstance(raw_count, bool)
            or not isinstance(raw_count, int)
            or raw_count < 0
        ):
            return self._error(
                400, f"Expected non-negative int 'count', got {raw_count!r}."
            )
        if raw_count == 0 or not session.turns:
            return self._json_response({"abandoned": 0})
        if (
            raw_count == 1
            and session.chat is not None
            and session.chat.checkpoint is not None
            and (len(session.turns) - 1) not in session.not_training_turns
        ):
            self._roll_back_last_turn(session)
            return self._json_response({"abandoned": 1})
        abandoned = 0
        for turn_idx in range(len(session.turns) - 1, -1, -1):
            if abandoned >= raw_count:
                break
            if turn_idx not in session.not_training_turns:
                session.not_training_turns.add(turn_idx)
                abandoned += 1
        if abandoned > 0:
            # Clear stale prefix pointers so the next turn re-renders cleanly
            # instead of emitting a delta against an abandoned turn.
            session.last_input = None
            session.last_output = None
            session.last_image_hashes = None
            session.last_turn_index = None
            session.chat = None
        return self._json_response({"abandoned": abandoned})

    def _in_flight_inline_bytes(self) -> int:
        """Sum inline payload bytes across active groups not yet settled on the channel."""
        return sum(
            group.payload_bytes
            for group in self._groups.values()
            if group.discard_reason is None and not group.reported
        )

    async def _emit_part(self, session: _SessionState, part: PayloadPart) -> None:
        """Emit one turn's part and register its settlement on the group.

        The write itself is the payload writer's; the group's byte count and
        the task finalize waits for are the session's state, so they are
        recorded here.
        """
        group = self._groups.get(part.group_id)
        if group is None:
            return
        nbytes, task = await self._payload_writer.emit_part(
            group.payload_shard,
            part,
            in_flight_inline_bytes=self._in_flight_inline_bytes(),
        )
        group.payload_bytes += nbytes
        if task is not None and not group.finalized:
            group.pending_settles.append(task)
            task.add_done_callback(group.pending_settles.remove)

    async def note_write_failure(self, group_id: int) -> None:
        """Flag a group's payload as not fully written, voiding it if live.

        The flag is recorded whatever the group's state: a settlement can
        fail while finalize is already waiting, and finalize must see the
        failure. Only a group whose completion metadata was already sent is
        left alone — its settlements were all confirmed before reporting, so
        this is defensive only.
        """
        group = self._groups.get(group_id)
        if group is None:
            return
        group.write_failed = True
        if group.reported:
            logger.warning(
                "Group %d was reported complete but a payload write failed afterwards.",
                group_id,
            )
            return
        if group.discard_reason is not None:
            return
        await self._void_group(group_id, _WRITE_FAILED)

    async def close_session(self, sid: str, body: dict) -> AgenticHttpResponse:
        if sid in self._reported_sessions:
            # A close resent after its response was lost: the group it
            # belonged to is already delivered, so nothing is left to close.
            return self._json_response({})
        session, error = self._session(sid)
        if error is not None:
            return self._error(*error)
        group, error = self._live_group(session)
        if group is None:
            status, message = error
            if status < 400:
                return self._json_response({})
            return self._error(status, message)

        if session.inflight:
            return self._error(409, _SESSION_BUSY)
        if session.traj_index in group.closed:
            # A close retried after its response was lost, or sent twice: the
            # trajectory is already closed, so there is nothing to classify.
            return self._json_response({})

        turns = session.turns
        close_masked: set[int] = set()
        raw_masked = body.get("masked_turns")
        if raw_masked is not None:
            if not isinstance(raw_masked, list) or any(
                isinstance(t, bool) or not isinstance(t, int) for t in raw_masked
            ):
                return self._error(
                    400,
                    f"masked_turns must be a list of int turn indices, got {raw_masked!r}",
                )
            for t_idx in raw_masked:
                if t_idx < 0 or t_idx >= len(turns):
                    return self._error(
                        400,
                        f"masked_turns index {t_idx} out of range [0, {len(turns)}) "
                        f"for trajectory {session.traj_index} of group {session.group_id}",
                    )
                close_masked.add(t_idx)
        effective_not_training = session.not_training_turns | close_masked
        verdict = body.get("verdict") or {}
        if not isinstance(verdict, dict):
            return self._error(400, f"verdict must be an object, got {verdict!r}")
        unsupported = sorted(set(verdict) - {"extra_fields_train"})
        if unsupported:
            return self._error(
                400,
                f"unsupported verdict fields {unsupported!r}: only "
                f"extra_fields_train is supported; kept lengths are "
                f"declared via kept_lens",
            )
        extra_fields_train = verdict.get("extra_fields_train") or {}
        if not isinstance(extra_fields_train, dict):
            return self._error(
                400,
                f"verdict extra_fields_train must map a field name to a list, "
                f"got {extra_fields_train!r}",
            )
        trained_turn_count = len(turns) - len(effective_not_training)
        if trained_turn_count == 0:
            return self._error(
                400,
                f"trajectory {session.traj_index} of group {session.group_id} "
                f"has no trained turn; abort the group instead of closing it",
            )
        expected_extra_len = 1 if session.entry == "multimodal" else trained_turn_count
        for name, values in extra_fields_train.items():
            if (
                not isinstance(values, list)
                or len(values) != expected_extra_len
                or any(not isinstance(value, (bool, int, float)) for value in values)
            ):
                unit = (
                    "folded multimodal trajectory"
                    if session.entry == "multimodal"
                    else "trained turn of this trajectory"
                )
                return self._error(
                    400,
                    f"unsupported verdict extra_fields_train {name!r}: each field "
                    f"must be a list of int / float / bool, {expected_extra_len} "
                    f"value(s) per {unit}, got {values!r}",
                )
        kept_lens = body.get("kept_lens") or {}
        if not isinstance(kept_lens, dict):
            return self._error(400, "kept_lens must map turn_index to a kept length")
        is_end = body.get("is_end") or {}
        if not isinstance(is_end, dict):
            return self._error(400, "is_end must map turn_index to a bool")
        for turn_index, value in is_end.items():
            if not isinstance(value, bool):
                return self._error(
                    400, f"is_end[{turn_index}] must be a bool, got {value!r}"
                )
        verify_result = body.get("verify_result")
        if verify_result is not None:
            if not isinstance(verify_result, dict) or not isinstance(
                verify_result.get("result"), dict
            ):
                return self._error(
                    400,
                    "verify_result must be an object with a 'result' object; "
                    f"got {verify_result!r}",
                )
            # Expected with the last close of the group; kept until finalize.
            group.verify_result = verify_result

        try:
            kept = [kept_len(i, turns, kept_lens) for i in range(len(turns))]
        except ValueError as exc:
            return self._error(500, str(exc))

        if session.entry == "multimodal":
            for turn_index in range(len(turns) - 1):
                if kept[turn_index] < turns[turn_index].output_len:
                    return self._error(
                        400,
                        f"stateless multimodal session cannot truncate non-final "
                        f"turn {turn_index} (kept_len={kept[turn_index]} < "
                        f"output_len={turns[turn_index].output_len}): later turns "
                        f"already conditioned on the full output",
                    )

        try:
            continues, counts = classify_turns(
                turns,
                kept,
                effective_not_training,
                session.entry,
                session.traj_index,
                session.group_id,
            )
        except UnderreportedTruncation as exc:
            self._metrics["session_server/prefix_underreported"] += 1
            # Nothing is committed: a retried close re-runs the full check
            # instead of skipping over half-classified state.
            return self._error(500, str(exc))
        except ValueError as exc:
            return self._error(500, str(exc))
        # Counted once the classification has committed: a close rejected by
        # the checks above is retried and re-runs the full pass.
        self._metrics["session_server/prefix_continuous"] += counts.continuous
        self._metrics["session_server/prefix_rewritten"] += counts.rewritten
        session.not_training_turns.update(close_masked)
        for turn_index, turn in enumerate(turns):
            turn.kept_len = kept[turn_index]
            turn.continues_prev = continues[turn_index]
            # JSON keys arrive as strings, so look up both forms, as kept_len
            # does; a turn the agent declares nothing about did not end.
            turn.is_end = is_end.get(turn_index, is_end.get(str(turn_index), False))
        session.extra_fields_train = extra_fields_train
        self._clear_history(session)
        self._release_session_media(session)

        group.closed.add(session.traj_index)
        await self._maybe_finalize(group)
        return self._json_response({})

    async def reward(self, sid: str, body: dict) -> AgenticHttpResponse:
        if sid in self._reported_sessions:
            # A reward resent after its response was lost: the group is
            # already delivered, so nothing is left to record.
            return self._json_response({"group_complete": True})
        session, error = self._session(sid)
        if error is not None:
            return self._error(*error)
        group, error = self._live_group(session)
        if group is None:
            status, message = error
            if status < 400:
                return self._json_response({})
            return self._error(status, message)

        reward = body.get("reward")
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            return self._error(400, "reward must be a number")
        raw_task_reward = body.get("task_reward")
        if raw_task_reward is not None and (
            isinstance(raw_task_reward, bool)
            or not isinstance(raw_task_reward, (int, float))
        ):
            return self._error(400, "task_reward must be a number when provided")
        group.rewarded.add(session.traj_index)
        group.rewards[session.traj_index] = float(reward)
        if raw_task_reward is not None:
            group.task_rewards[session.traj_index] = float(raw_task_reward)
        group_complete = await self._maybe_finalize(group)
        return self._json_response({"group_complete": group_complete})

    async def abort(self, group_id: int, body: dict) -> AgenticHttpResponse:
        reason = body.get("reason")
        if not isinstance(reason, str) or not reason:
            return self._error(400, "reason must be a non-empty string")
        group = self._groups.get(group_id)
        if group is None:
            if group_id in self._reported_groups:
                # Already reported complete; a second record would make the
                # buffer worker fail the run.
                return self._json_response({})
            # The buffer worker admitted the group, so an abort can arrive
            # before any session does (a failed preprocess, say). It still
            # gets a discard record — a 404 here would leak the admission
            # slot until the run ends.
            group = _GroupState(
                group_id=group_id,
                task_name="",
                group_size=0,
                payload_shard=self._take_payload_shard(),
                finalized=True,
            )
            group.discard_reason = reason
            group.discarded_at = time.monotonic()
            self._groups[group_id] = group
            await self._report_discard(group_id, reason)
            return self._json_response({})
        if group.reported or group.finalized or group.discard_reason is not None:
            # First discard wins: a second discard record would make the
            # buffer worker fail the run, and an already-finalized group has
            # nothing left to discard.
            return self._json_response({})
        await self._void_group(group_id, reason)
        return self._json_response({})

    def _complete(self, group: _GroupState) -> bool:
        return (
            not group.finalized
            and group.discard_reason is None
            and group.closed == set(group.sessions)
            and group.rewarded == set(group.sessions)
            and len(group.sessions) == group.group_size
        )

    async def _maybe_finalize(self, group: _GroupState) -> bool:
        """Finalize the group when close and reward both cover it, and report.

        Every put the group has issued is awaited first, and the group's
        write-failure flag consulted, so the metadata is sent only for a
        payload that is complete and confirmed written — a finalize part
        whose put settled tells nothing about the success of the puts
        before it. The finalize part is then sent and awaited; on any
        failure the group is voided and any container the part produced is
        dropped. On success the group's state is dropped: the group is
        finished, and its sessions answer unknown from here on.
        """
        if not self._complete(group):
            return False
        group.finalized = True
        group_id = group.group_id
        # Wait for every put this group has issued. Same-key channel work is
        # serial, so this costs no reordering — but the last one's completion
        # only means the earlier ones ended, not that they succeeded, so the
        # per-group failure flag is checked afterwards.
        pending = [t for t in group.pending_settles if not t.done()]
        if pending:
            await asyncio.gather(*pending)
        if group.write_failed:
            await self._void_group(group_id, _WRITE_FAILED)
            return False
        verify = None
        if self._verify_assembly:
            if group.verify_result is None:
                raise RuntimeError(
                    f"verify_assembly is enabled but no close carried a "
                    f"verify_result for group {group_id}"
                )
            verify = dict(group.verify_result)
            verify["merged_sampling_params"] = {
                traj_index: [turn.merged_sampling_params for turn in session.turns]
                for traj_index, session in group.sessions.items()
            }
        verdicts = {
            traj_index: {
                "kept_lens": {
                    turn_index: turn.kept_len
                    for turn_index, turn in enumerate(session.turns)
                },
                "continues_prev": [
                    turn.continues_prev is True for turn in session.turns
                ],
                "is_end": {
                    turn_index: turn.is_end
                    for turn_index, turn in enumerate(session.turns)
                },
                "not_training": dict.fromkeys(session.not_training_turns, True),
                "extra_fields_train": dict(session.extra_fields_train),
                "fold_trajectory": session.entry == "multimodal",
            }
            for traj_index, session in group.sessions.items()
        }
        try:
            sealed_offload = await self._payload_writer.seal_group(group_id)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            logger.error(
                f"Failed to seal offloaded blobs for group {group_id} ({exc!r})."
            )
            group.write_failed = True
            await self._void_group(group_id, _WRITE_FAILED)
            return False
        blob_locator = sealed_offload[0] if sealed_offload is not None else None
        blob_shared = sealed_offload[1] if sealed_offload is not None else False
        finalize_part = PayloadPart(
            group_id=group_id,
            traj_index=-1,
            turn_index=-1,
            input_ids=[],
            output_ids=[],
            logprobs=None,
            version_start=group.earliest_version,
            weight_version=group.completion_version,
            finish_reason={},
            last=True,
            rewards=list(group.rewards),
            verdicts=verdicts,
            verify=verify,
            blob_locator=blob_locator,
            blob_shared=blob_shared,
        )
        if not await self._payload_writer.put(
            group.payload_shard,
            group_id,
            finalize_part,
            await_completion=True,
            weight=group.payload_bytes,
        ):
            # The writer already reported the failure, which voided the group
            # and removed any container the part produced.
            await self._payload_writer.abort_group(group_id)
            return False
        # The group's inline weight is now counted in the payload channel's
        # queued summary and PayloadWriter._approx_queued_bytes.
        group.payload_bytes = 0
        payload_channel = self._payload_writer.channel_for(group.payload_shard)
        has_task_rewards = any(r is not None for r in group.task_rewards)
        metadata = GroupMetadata(
            group_id=group_id,
            task_name=group.task_name,
            rewards=list(group.rewards),
            task_rewards=list(group.task_rewards) if has_task_rewards else None,
            earliest_version=group.earliest_version,
            completion_version=group.completion_version,
            num_gen_tokens=group.num_gen_tokens,
            num_generate_calls=group.num_generate_calls,
            payload_ref=PayloadRef(
                locator=payload_locator_for(payload_channel),
                key=payload_key_for(group_id),
                blob_locator=blob_locator,
            ),
        )
        try:
            work = self._agent_output_channel.put(metadata, async_op=True)
            await asyncio.wait_for(
                work.async_wait(), timeout=self._payload_put_timeout_s
            )
        except BaseException as exc:
            # The payload container exists but its consumer will never be
            # told. Drop the container; the dead agent_output_channel makes
            # every future result equally undeliverable, so the run fails
            # instead of leaking admission slot after slot.
            await self._payload_writer.abort_group(group_id)
            await self._payload_writer.remove_key(group.payload_shard, group_id)
            self._fail_serving(f"GroupMetadata put for group {group_id}", exc)
            return False
        group.reported = True
        session_ids = tuple(
            session.session_id
            for session in group.sessions.values()
            if session.session_id is not None
        )
        self._remember_reported(group_id, session_ids)
        for sid in session_ids:
            self._sessions.pop(sid, None)
        for session in group.sessions.values():
            self._clear_history(session)
            self._release_session_media(session)
        self._groups.pop(group_id, None)
        return True

    async def _void_group(self, group_id: int, reason: str) -> None:
        """Mark a group voided, report it, and strip it to the bare record.

        The record — group identity, reason, timestamp — stays so late
        traffic for the group is answered (410 for write failures, drop for
        aborts) and a straggler abort cannot produce a second record; the
        token buffers and the declared turn state go. The record itself
        expires after its TTL (see ``expire_discard_records``). First
        voiding only.
        """
        group = self._groups.get(group_id)
        if group is None or group.reported or group.discard_reason is not None:
            return
        group.discard_reason = reason
        group.discarded_at = time.monotonic()
        group.payload_bytes = 0
        group.closed.clear()
        group.rewarded.clear()
        group.rewards = []
        group.task_rewards = []
        for session in group.sessions.values():
            session.turns.clear()
            session.last_input = None
            session.last_output = None
            session.last_image_hashes = None
            session.last_turn_index = None
            session.sent_image_hashes.clear()
            session.chat = None
            self._clear_history(session)
            session.extra_fields_train.clear()
            session.not_training_turns.clear()
        group.seen_image_hashes.clear()
        self._maybe_release_discarded_group_media(group_id)
        group.verify_result = None
        if reason == _WRITE_FAILED:
            self._metrics["session_server/payload_write_failed"] += 1
        await self._payload_writer.abort_group(group_id)
        await self._report_discard(group_id, reason)
        await self._payload_writer.put(
            group.payload_shard,
            group_id,
            PayloadDiscard(group_id=group_id),
            await_completion=False,
        )
        if reason == _WRITE_FAILED:
            # A part can land although its settlement failed or timed out;
            # with the finalize part, the collector will then have emitted a
            # container no one will fetch. remove_key chains after all puts
            # already issued for the key and drops the whole queue.
            await self._payload_writer.remove_key(group.payload_shard, group_id)

    async def _report_discard(self, group_id: int, reason: str) -> None:
        """Report a discard record to the buffer worker, awaited."""
        try:
            work = self._agent_output_channel.put(
                DiscardedGroup(group_id=group_id, reason=reason), async_op=True
            )
            await asyncio.wait_for(
                work.async_wait(), timeout=self._payload_put_timeout_s
            )
        except BaseException as exc:
            # The admission slot this record would have released leaks, and
            # so will every later group's: the agent_output_channel is dead.
            self._fail_serving(f"DiscardedGroup put for group {group_id}", exc)

    def _take_payload_shard(self) -> int:
        """The shard for the next group, taken in creation order."""
        shard = self._next_payload_shard
        self._next_payload_shard = (shard + 1) % self._payload_writer.num_shards
        return shard

    def _remember_reported(self, group_id: int, session_ids: tuple[str, ...]) -> None:
        """Track recently reported groups and their sessions, bounded.

        The group state is gone once it is delivered, so this history is the
        only memory of it: a straggler abort for one of them must not produce
        a second record, which would make the buffer worker fail the run, and
        a close or reward whose success response was lost is resent by the
        client, so it must still be answered with success. Groups are dropped
        oldest first, together with their session ids.
        """
        self._reported_groups[group_id] = session_ids
        for sid in session_ids:
            self._reported_sessions[sid] = group_id
        while len(self._reported_groups) > _REPORTED_HISTORY_LIMIT:
            evicted = next(iter(self._reported_groups))
            for sid in self._reported_groups.pop(evicted):
                self._reported_sessions.pop(sid, None)

    @staticmethod
    def _apply_version(group: _GroupState, version: Optional[int]) -> None:
        if version is None:
            return
        if group.earliest_version is None or version < group.earliest_version:
            group.earliest_version = version
        if group.completion_version is None or version > group.completion_version:
            group.completion_version = version

    @staticmethod
    def _int_field(body: dict, name: str) -> int:
        value = body.get(name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an int, got {value!r}")
        return value

    @staticmethod
    def _json_response(content: Any, *, status_code: int = 200) -> AgenticHttpResponse:
        return AgenticHttpResponse(status_code=status_code, content=content)

    @staticmethod
    def _raw_response(
        content: Any,
        *,
        status_code: int = 200,
        media_type: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> AgenticHttpResponse:
        return AgenticHttpResponse(
            status_code=status_code,
            content=content,
            media_type=media_type,
            headers=headers,
            is_raw=True,
        )

    @staticmethod
    def _error(status_code: int, message: str) -> AgenticHttpResponse:
        return AgenticEntry._json_response({"error": message}, status_code=status_code)

    @staticmethod
    def _openai_error(status_code: int, message: str, code: str) -> AgenticHttpResponse:
        """An error body of the OpenAI shape, for the chat entry."""
        error_type = "invalid_request_error" if status_code < 500 else "server_error"
        return AgenticEntry._json_response(
            {"error": {"message": message, "type": error_type, "code": code}},
            status_code=status_code,
        )

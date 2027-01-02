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

"""Content-addressed media store for stateless multimodal session serving.

When ``SessionServerWorker`` routes multimodal turns through ``SGLangRouterWorker``,
resending full base64 history on every turn grows O(T^2) in payload size and
CPU decode cost. Instead, ``SessionMediaStore`` decodes each turn's new images
once into raw bytes keyed by their SHA-256 digest and serves them from the
session server's existing FastAPI server at ``GET /media/<64-hex>``.

The URL path embeds the exact SHA-256 content digest that SGLang's multimodal
preprocess cache uses (``sha256:<64-hex>``). Combined with
``TokenizerManager._normalize_mm_content_hashes`` and SGLang's
``trust_mm_content_hashes=True`` + ``mm_preprocess_cache_size_mb > 0``, turns
2..T resolve all previously seen images in O(1) directly from SGLang's
preprocess cache without re-fetching over HTTP or re-decoding. On an LRU cache
miss, SGLang transparently fetches the raw bytes from ``GET /media/<digest>``
and verifies the SHA-256 digest.

Kept free of third-party imports so SGLang worker subprocesses and CPU-only unit
tests can import URL hash extraction without pulling in FastAPI or Ray.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Optional
from urllib.parse import urlparse

__all__ = [
    "CONTENT_HASH_PREFIX",
    "DEFAULT_MAX_MEDIA_STORE_BYTES",
    "MediaStoreCapacityError",
    "SessionMediaStore",
    "decode_and_hash_images",
    "decode_base64_image",
    "decode_image_payload",
    "extract_content_hash_from_url",
    "extract_media_digest",
    "sniff_media_type",
]

CONTENT_HASH_PREFIX = "sha256:"
DEFAULT_MAX_MEDIA_STORE_BYTES = 8 * 1024**3
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_MEDIA_PATH_RE = re.compile(r"^/media/([0-9a-fA-F]{64})(?:\.[A-Za-z0-9]+)?$")
_ASCII_WHITESPACE_TABLE = str.maketrans("", "", " \t\r\n\f\v")


class MediaStoreCapacityError(RuntimeError):
    """Raised when storing new images would exceed ``max_media_store_bytes``."""


def sniff_media_type(raw: bytes) -> str:
    """Infer an image MIME type from magic bytes."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "application/octet-stream"


def decode_base64_image(encoded: str) -> tuple[bytes, str]:
    """Decode a raw base64 string or ``data:<mime>;base64,...`` URI to bytes.

    Args:
        encoded: Raw base64 payload or base64 data URI string.

    Returns:
        Tuple of ``(raw_bytes, media_type)``.

    Raises:
        ValueError: If ``encoded`` is empty, an HTTP(S) URL, uses a non-base64
            data URI, or contains invalid base64 data.
    """
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("image payload must be a non-empty string")
    if encoded.startswith(("http://", "https://")):
        raise ValueError(
            "image_data must be base64-encoded; http/https URLs are not supported"
        )
    declared_mime: Optional[str] = None
    payload = encoded
    if encoded.startswith("data:"):
        if "," not in encoded:
            raise ValueError("malformed data URI: missing ',' separator")
        header, payload = encoded.split(",", 1)
        header_body = header[len("data:") :]
        parts = [part.strip() for part in header_body.split(";") if part.strip()]
        if not any(part.lower() == "base64" for part in parts):
            raise ValueError("data URI image_data must be base64-encoded")
        if parts and parts[0].lower() != "base64":
            declared_mime = parts[0]
    cleaned = payload.translate(_ASCII_WHITESPACE_TABLE)
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 image payload: {exc}") from exc
    if not raw:
        raise ValueError("decoded image payload is empty")
    media_type = declared_mime or sniff_media_type(raw)
    return raw, media_type


def decode_and_hash_images(
    images: Sequence[str],
) -> list[tuple[str, bytes, str]]:
    """Decode and SHA-256 hash a batch of base64 image strings.

    Pure CPU helper intended to run inside ``asyncio.to_thread`` so the session
    server event loop stays responsive to concurrent ``GET /media/<sha256>``
    callbacks.
    """
    prepared: list[tuple[str, bytes, str]] = []
    for item in images:
        raw, media_type = decode_base64_image(item)
        digest = hashlib.sha256(raw).hexdigest()
        prepared.append((digest, raw, media_type))
    return prepared


def extract_media_digest(url: str) -> Optional[str]:
    """Extract the 64-hex SHA-256 digest from a ``/media/<digest>`` path or URL.

    Accepts relative ``/media/<64-hex>[.<ext>]`` paths and
    ``http(s)://<host>/media/<64-hex>[.<ext>]`` URLs (ignoring query/fragment).
    Paths with extra leading segments return None.
    """
    if not isinstance(url, str):
        return None
    if not url.startswith(("/", "http://", "https://")):
        return None
    parsed = urlparse(url)
    match = _MEDIA_PATH_RE.match(parsed.path)
    if match is None:
        return None
    return match.group(1).lower()


def decode_image_payload(
    raw_value: Any,
    *,
    media_lookup: Optional[Callable[[str], Optional[tuple[bytes, str]]]] = None,
) -> tuple[bytes, str, Optional[str]]:
    """Decode raw bytes, an owner-scoped ``/media/<sha256>`` ref, or base64.

    Args:
        raw_value: Incoming image payload as raw ``bytes``/``bytearray``, a
            base64 or data-URI string, or (when ``media_lookup`` is provided)
            a ``/media/<64-hex>`` path or URL previously registered on this
            session.
        media_lookup: Optional owner-scoped digest lookup returning
            ``(raw_bytes, media_type)`` or ``None``.

    Returns:
        Tuple of ``(raw_bytes, media_type, verified_digest)`` where
        ``verified_digest`` is the 64-char SHA-256 hex digest when resolved
        through ``media_lookup``, or ``None`` otherwise.

    Raises:
        ValueError: If ``raw_value`` is empty, references an unknown session
            media digest, is an unsupported external HTTP(S) URL, or is not
            valid base64.
    """
    if isinstance(raw_value, (bytes, bytearray)):
        if not raw_value:
            raise ValueError("Image payload bytes must be non-empty.")
        raw_bytes = bytes(raw_value)
        return raw_bytes, sniff_media_type(raw_bytes), None
    if isinstance(raw_value, str) and media_lookup is not None:
        digest = extract_media_digest(raw_value.strip())
        if digest is not None:
            blob = media_lookup(digest)
            if blob is None:
                raise ValueError(
                    f"Unknown session media digest {digest!r} referenced in image payload."
                )
            return blob[0], blob[1], digest
    raw_bytes, media_type = decode_base64_image(raw_value)
    return raw_bytes, media_type, None


def extract_content_hash_from_url(url: str) -> Optional[str]:
    """Extract ``sha256:<64-hex>`` from an RLinf ``/media/<digest>`` URL.

    Args:
        url: Candidate image URL string.

    Returns:
        Normalized ``"sha256:<64-lowercase-hex>"`` digest if ``url`` is an
        HTTP(S) URL whose path matches ``/media/<64-hex>[.<ext>]``, else None.
    """
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return None
    digest = extract_media_digest(url)
    if digest is None:
        return None
    return CONTENT_HASH_PREFIX + digest


class SessionMediaStore:
    """Instance-owned, reference-counted store for content-addressed images.

    Each unique SHA-256 digest is stored once in RAM regardless of how many
    trajectories or turns reference it (for example, all trajectories in a GRPO
    group share the initial reset frame). Callers track ownership per
    trajectory via ``owner`` keys and release them deterministically on session
    close, group finalization, turn rollback, or void/discard cleanup.
    """

    def __init__(
        self, *, max_bytes: Optional[int] = DEFAULT_MAX_MEDIA_STORE_BYTES
    ) -> None:
        if max_bytes is not None and (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ValueError(
                f"max_bytes must be a positive int or None, got {max_bytes!r}."
            )
        self._max_bytes: Optional[int] = max_bytes
        self._blobs: dict[str, tuple[bytes, str]] = {}
        self._refcounts: dict[str, int] = {}
        self._owner_digests: dict[str, set[str]] = {}
        self._total_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        """Total raw image bytes currently retained across all live owners."""
        return self._total_bytes

    @property
    def num_items(self) -> int:
        """Number of unique content-addressed blobs currently retained."""
        return len(self._blobs)

    def commit_prepared(
        self,
        owner: str,
        prepared: Sequence[tuple[str, bytes, str]],
        *,
        base_url: str,
    ) -> tuple[list[str], set[str]]:
        """Commit pre-decoded ``(digest, raw_bytes, media_type)`` entries atomically.

        Returns:
            Tuple of ``(media_urls, newly_added_owner_digests)`` where
            ``newly_added_owner_digests`` lists digests that ``owner`` did not
            previously hold, suitable for passing to
            :meth:`rollback_owner_digests` if the turn fails before commit.

        Raises:
            MediaStoreCapacityError: If storing the new unique blobs would
                exceed ``max_bytes``. Store state is left unchanged.
        """
        if self._max_bytes is not None:
            new_blob_bytes = 0
            seen_new: set[str] = set()
            for digest, raw, _ in prepared:
                if digest not in self._blobs and digest not in seen_new:
                    seen_new.add(digest)
                    new_blob_bytes += len(raw)
            if self._total_bytes + new_blob_bytes > self._max_bytes:
                raise MediaStoreCapacityError(
                    f"session media store capacity exceeded: "
                    f"{self._total_bytes + new_blob_bytes} bytes > "
                    f"max_media_store_bytes={self._max_bytes}"
                )

        prefix = base_url.rstrip("/")
        urls: list[str] = []
        newly_added: set[str] = set()
        owner_set: Optional[set[str]] = None
        for digest, raw, media_type in prepared:
            if owner_set is None:
                owner_set = self._owner_digests.setdefault(owner, set())
            if digest not in owner_set:
                owner_set.add(digest)
                newly_added.add(digest)
                if digest not in self._blobs:
                    self._blobs[digest] = (raw, media_type)
                    self._refcounts[digest] = 1
                    self._total_bytes += len(raw)
                else:
                    self._refcounts[digest] += 1
            urls.append(f"{prefix}/media/{digest}")
        return urls, newly_added

    def _decrement_digests(self, digests: Iterable[str]) -> int:
        freed_bytes = 0
        for digest in digests:
            remaining = self._refcounts.get(digest, 0) - 1
            if remaining <= 0:
                self._refcounts.pop(digest, None)
                blob = self._blobs.pop(digest, None)
                if blob is not None:
                    nbytes = len(blob[0])
                    self._total_bytes = max(0, self._total_bytes - nbytes)
                    freed_bytes += nbytes
            else:
                self._refcounts[digest] = remaining
        return freed_bytes

    def rollback_owner_digests(self, owner: str, digests: Iterable[str]) -> int:
        """Release a subset of digests held by ``owner``; return bytes freed."""
        owner_set = self._owner_digests.get(owner)
        if not owner_set:
            return 0
        removed: list[str] = []
        for digest in digests:
            if digest in owner_set:
                owner_set.remove(digest)
                removed.append(digest)
        freed_bytes = self._decrement_digests(removed)
        if not owner_set:
            self._owner_digests.pop(owner, None)
        return freed_bytes

    def get(self, digest: str) -> Optional[tuple[bytes, str]]:
        """Look up ``(raw_bytes, media_type)`` by 64-char hex SHA-256 digest."""
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            return None
        return self._blobs.get(digest.lower())

    def snapshot_owner(self, owner: str) -> dict[str, tuple[bytes, str]]:
        """Return a shallow ``{digest: (raw_bytes, media_type)}`` snapshot for ``owner``.

        Called on the event loop before offloading rendering to a worker thread
        so each session can resolve only its own media without cross-thread
        dict mutation races.
        """
        digests = self._owner_digests.get(owner)
        if not digests:
            return {}
        return {
            digest: self._blobs[digest] for digest in digests if digest in self._blobs
        }

    def release_owner(self, owner: str) -> int:
        """Release all media references held by ``owner``; return bytes freed."""
        digests = self._owner_digests.pop(owner, None)
        if not digests:
            return 0
        return self._decrement_digests(digests)

    def clear(self) -> None:
        """Drop every retained blob and reference count."""
        self._blobs.clear()
        self._refcounts.clear()
        self._owner_digests.clear()
        self._total_bytes = 0

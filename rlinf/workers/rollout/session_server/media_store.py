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
from collections.abc import Sequence
from typing import Optional
from urllib.parse import urlparse

__all__ = [
    "CONTENT_HASH_PREFIX",
    "SessionMediaStore",
    "decode_base64_image",
    "extract_content_hash_from_url",
]

CONTENT_HASH_PREFIX = "sha256:"
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_MEDIA_PATH_RE = re.compile(r"^/media/([0-9a-fA-F]{64})(?:\.[A-Za-z0-9]+)?$")


def _sniff_media_type(raw: bytes) -> str:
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
        ValueError: If ``encoded`` is empty, uses a non-base64 data URI, or
            contains invalid base64 data.
    """
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("image payload must be a non-empty string")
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
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 image payload: {exc}") from exc
    if not raw:
        raise ValueError("decoded image payload is empty")
    media_type = declared_mime or _sniff_media_type(raw)
    return raw, media_type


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
    parsed = urlparse(url)
    match = _MEDIA_PATH_RE.match(parsed.path)
    if match is None:
        return None
    return CONTENT_HASH_PREFIX + match.group(1).lower()


class SessionMediaStore:
    """Instance-owned, reference-counted store for content-addressed images.

    Each unique SHA-256 digest is stored once in RAM regardless of how many
    trajectories or turns reference it (for example, all trajectories in a GRPO
    group share the initial reset frame). Callers track ownership per
    trajectory via ``owner`` keys and release them deterministically on session
    close, group finalization, or void/discard cleanup.
    """

    def __init__(self) -> None:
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

    def put_image(self, owner: str, image: str, *, base_url: str) -> str:
        """Store one image for ``owner`` and return its ``/media/<digest>`` URL.

        Existing ``http://`` or ``https://`` URLs pass through unchanged.
        """
        return self.put_images(owner, [image], base_url=base_url)[0]

    def put_images(
        self, owner: str, images: Sequence[str], *, base_url: str
    ) -> list[str]:
        """Atomically decode and store a batch of images for ``owner``.

        All entries are validated and decoded before mutating store state, so a
        malformed entry leaves reference counts and stored blobs unchanged.
        """
        prepared: list[tuple[Optional[str], Optional[bytes], Optional[str], str]] = []
        prefix = base_url.rstrip("/")
        for item in images:
            if isinstance(item, str) and item.startswith(("http://", "https://")):
                prepared.append((None, None, None, item))
                continue
            raw, media_type = decode_base64_image(item)
            digest = hashlib.sha256(raw).hexdigest()
            prepared.append((digest, raw, media_type, f"{prefix}/media/{digest}"))

        urls: list[str] = []
        owner_set: Optional[set[str]] = None
        for digest, raw, media_type, url in prepared:
            if digest is not None:
                if owner_set is None:
                    owner_set = self._owner_digests.setdefault(owner, set())
                if digest not in owner_set:
                    owner_set.add(digest)
                    if digest not in self._blobs:
                        assert raw is not None and media_type is not None
                        self._blobs[digest] = (raw, media_type)
                        self._refcounts[digest] = 1
                        self._total_bytes += len(raw)
                    else:
                        self._refcounts[digest] += 1
            urls.append(url)
        return urls

    def get(self, digest: str) -> Optional[tuple[bytes, str]]:
        """Look up ``(raw_bytes, media_type)`` by 64-char hex SHA-256 digest."""
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            return None
        return self._blobs.get(digest.lower())

    def release_owner(self, owner: str) -> int:
        """Release all media references held by ``owner``; return bytes freed."""
        digests = self._owner_digests.pop(owner, None)
        if not digests:
            return 0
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

    def clear(self) -> None:
        """Drop every retained blob and reference count."""
        self._blobs.clear()
        self._refcounts.clear()
        self._owner_digests.clear()
        self._total_bytes = 0

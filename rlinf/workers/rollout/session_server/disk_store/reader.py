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

"""Actor-side offloaded blob readers and async buffer cleanup clients."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from typing import TYPE_CHECKING, Any, Optional

import torch

from rlinf.utils.logging import get_logger
from rlinf.workers.rollout.session_server.disk_store.format import (
    BlobCodec,
    OffloadedBlobManifest,
    parse_file_locator,
    split_http_locator,
    unlink_offload_file,
)
from rlinf.workers.rollout.session_server.payload_schema import GroupPayload

if TYPE_CHECKING:
    from rlinf.scheduler.connection.http import HTTPClient, SyncHTTPClient
    from rlinf.scheduler.transport.compression import TensorCodecProvider

logger = get_logger()

__all__ = [
    "AsyncPayloadBlobCleaner",
    "PayloadBlobClientPool",
    "load_offloaded_blobs",
]


class PayloadBlobClientPool:
    """Actor-side synchronous reader and pooled HTTP client for offloaded blobs."""

    def __init__(self, *, timeout_s: float = 120.0) -> None:
        self._timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._clients: dict[str, SyncHTTPClient] = {}
        self._codec_cache: dict[str, TensorCodecProvider] = {}
        self._codec_cache_lock = threading.Lock()

    def _get_client(self, base_url: str) -> SyncHTTPClient:
        with self._lock:
            client = self._clients.get(base_url)
            if client is None:
                from rlinf.scheduler.connection.http import HTTPClient

                client = HTTPClient(
                    base_url,
                    transport="auto",
                    timeout_s=self._timeout_s,
                ).sync()
                self._clients[base_url] = client
            return client

    def read_manifest(
        self,
        manifest: OffloadedBlobManifest,
        *,
        keys: Optional[list[str]] = None,
        slices: Optional[dict[str, tuple[int, int]]] = None,
        consume: bool = True,
        timeout_s: Optional[float] = None,
    ) -> dict[str, bytes | torch.Tensor]:
        """Read all (or selected/sliced) blobs described by ``manifest``."""
        selected_keys = list(manifest.entries.keys()) if keys is None else list(keys)
        BlobCodec.validate_read_request(
            manifest.entries, selected_keys, slices, group_id=manifest.group_id
        )
        if not selected_keys:
            if consume:
                self.delete_locator(manifest.locator, timeout_s=timeout_s)
            return {}

        if manifest.shared:
            return self._read_shared_manifest(
                manifest, selected_keys=selected_keys, slices=slices, consume=consume
            )
        return self._read_http_manifest(
            manifest,
            selected_keys=selected_keys,
            explicit_keys=keys is not None,
            slices=slices,
            consume=consume,
            timeout_s=timeout_s,
        )

    def _read_shared_manifest(
        self,
        manifest: OffloadedBlobManifest,
        *,
        selected_keys: list[str],
        slices: Optional[dict[str, tuple[int, int]]],
        consume: bool,
    ) -> dict[str, bytes | torch.Tensor]:
        path = parse_file_locator(manifest.locator)
        restored: dict[str, bytes | torch.Tensor] = {}
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                for key in selected_keys:
                    ref = manifest.entries[key]
                    item_slice = slices.get(key) if slices else None
                    tensor = BlobCodec.read_ref_as_tensor(
                        fd,
                        ref,
                        item_slice=item_slice,
                        codec_cache=self._codec_cache,
                        codec_cache_lock=self._codec_cache_lock,
                    )
                    if ref.kind == "bytes":
                        restored[key] = (
                            tensor.numpy().tobytes() if tensor.numel() > 0 else b""
                        )
                    else:
                        restored[key] = tensor
            finally:
                os.close(fd)
        finally:
            if consume:
                unlink_offload_file(path)
        return restored

    def _read_http_manifest(
        self,
        manifest: OffloadedBlobManifest,
        *,
        selected_keys: list[str],
        explicit_keys: bool,
        slices: Optional[dict[str, tuple[int, int]]],
        consume: bool,
        timeout_s: Optional[float],
    ) -> dict[str, bytes | torch.Tensor]:
        base_url, path = split_http_locator(manifest.locator)
        params: dict[str, str] = {"consume": "1" if consume else "0"}
        if explicit_keys or selected_keys:
            params["keys"] = json.dumps(selected_keys)
        if slices:
            params["slices"] = json.dumps(
                {k: [int(v[0]), int(v[1])] for k, v in slices.items()}
            )
        client = self._get_client(base_url)
        response = client.get(
            path,
            params=params,
            timeout_s=self._timeout_s if timeout_s is None else float(timeout_s),
        )
        raw_blobs = response["blobs"]
        restored: dict[str, bytes | torch.Tensor] = {}
        for key in selected_keys:
            ref = manifest.entries[key]
            value = raw_blobs[key]
            if ref.kind == "bytes":
                if isinstance(value, torch.Tensor):
                    restored[key] = (
                        value.numpy().tobytes() if value.numel() > 0 else b""
                    )
                else:
                    restored[key] = bytes(value)
            else:
                if not isinstance(value, torch.Tensor):
                    raise TypeError(
                        f"Expected torch.Tensor for offloaded key {key!r}, "
                        f"got {type(value).__name__}."
                    )
                restored[key] = value
        return restored

    def delete_locator(
        self, locator: Optional[str], *, timeout_s: Optional[float] = None
    ) -> None:
        """Delete an offloaded group file via ``file://`` or ``http://``."""
        if not locator:
            return
        if locator.startswith("file://"):
            unlink_offload_file(parse_file_locator(locator))
            return
        base_url, path = split_http_locator(locator)
        client = self._get_client(base_url)
        client.delete(
            path,
            timeout_s=self._timeout_s if timeout_s is None else float(timeout_s),
        )

    def close(self) -> None:
        """Close all cached HTTP clients."""
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            try:
                client.close()
            except Exception as exc:
                logger.warning(f"Failed to close payload blob HTTP client: {exc!r}")


class AsyncPayloadBlobCleaner:
    """Async cleanup pool used by :class:`RolloutBufferWorker` on dropped or committed groups."""

    def __init__(self, *, timeout_s: float = 30.0) -> None:
        self._timeout_s = float(timeout_s)
        self._clients: dict[str, HTTPClient] = {}

    def _get_client(self, base_url: str) -> HTTPClient:
        client = self._clients.get(base_url)
        if client is None:
            from rlinf.scheduler.connection.http import HTTPClient

            client = HTTPClient(
                base_url,
                transport="http-json",
                timeout_s=self._timeout_s,
            )
            self._clients[base_url] = client
        return client

    async def release_locator(
        self, blob_locator: Optional[str], *, timeout_s: Optional[float] = None
    ) -> None:
        """Release a group's offloaded file without blocking the event loop."""
        if not blob_locator:
            return
        if blob_locator.startswith("file://"):
            path = parse_file_locator(blob_locator)

            def _unlink_with_visibility_check() -> None:
                removed = unlink_offload_file(path)
                if not removed and not os.path.isdir(os.path.dirname(path)):
                    logger.warning(
                        f"Shared offload directory {os.path.dirname(path)!r} is not "
                        f"visible on this node while releasing {blob_locator!r}; "
                        "mount session_server.disk_offload.dir on the buffer worker "
                        "node as well as rollout and actor nodes."
                    )

            await asyncio.to_thread(_unlink_with_visibility_check)
            return
        base_url, path = split_http_locator(blob_locator)
        client = self._get_client(base_url)
        await client.delete(
            path,
            timeout_s=self._timeout_s if timeout_s is None else float(timeout_s),
        )

    async def aclose(self) -> None:
        """Close all cached async HTTP clients."""
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            try:
                await client.close()
            except Exception as exc:
                logger.warning(
                    f"Failed to close async payload blob cleaner client: {exc!r}"
                )


def _apply_restored_blobs(
    payload: GroupPayload,
    restored: dict[str, bytes | torch.Tensor],
) -> GroupPayload:
    """Attach restored blob values back onto ``payload`` and its ``PayloadPart``s."""
    image_blobs = dict(payload.image_blobs) if payload.image_blobs else {}
    extra_blobs = dict(payload.extra_blobs) if payload.extra_blobs else {}
    parts_by_pos: Optional[dict[tuple[int, int], Any]] = None
    for key, value in restored.items():
        if key.startswith("img:"):
            if not isinstance(value, bytes):
                raise TypeError(
                    f"Expected bytes for offloaded image {key!r}, "
                    f"got {type(value).__name__}."
                )
            image_blobs[key[len("img:") :]] = value
        elif key.startswith("topk_ids:") or key.startswith("topk_logprobs:"):
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"Expected torch.Tensor for offloaded top-K table {key!r}, "
                    f"got {type(value).__name__}."
                )
            field_name, pos_spec = key.split(":", 1)
            traj_str, turn_str = pos_spec.split(":", 1)
            pos = (int(traj_str), int(turn_str))
            if parts_by_pos is None:
                parts_by_pos = {
                    (part.traj_index, part.turn_index): part
                    for part in payload.parts
                    if not part.last
                }
            target_part = parts_by_pos.get(pos)
            if target_part is None:
                raise KeyError(
                    f"Offloaded {field_name} for trajectory {pos[0]} turn {pos[1]} "
                    f"has no matching PayloadPart in group {payload.group_id}."
                )
            if field_name == "topk_ids":
                target_part.topk_ids = value.tolist()
            else:
                target_part.topk_logprobs = value.tolist()
        elif key.startswith("extra:"):
            extra_blobs[key[len("extra:") :]] = value
        else:
            extra_blobs[key] = value

    payload.image_blobs = image_blobs or None
    payload.extra_blobs = extra_blobs or None
    payload.offloaded_blobs = None
    return payload


def load_offloaded_blobs(
    payload: GroupPayload,
    *,
    client_pool: Optional[PayloadBlobClientPool] = None,
    consume: bool = True,
) -> GroupPayload:
    """Restore any offloaded blobs in ``payload`` back into ``image_blobs``, ``extra_blobs``, and top-K tables.

    Hot payloads (``payload.offloaded_blobs is None``) return immediately with
    zero overhead.
    """
    manifest = payload.offloaded_blobs
    if manifest is None:
        return payload

    owned_pool: Optional[PayloadBlobClientPool] = None
    pool = client_pool
    if pool is None:
        owned_pool = PayloadBlobClientPool()
        pool = owned_pool
    try:
        restored = pool.read_manifest(manifest, consume=consume)
    finally:
        if owned_pool is not None:
            owned_pool.close()

    return _apply_restored_blobs(payload, restored)

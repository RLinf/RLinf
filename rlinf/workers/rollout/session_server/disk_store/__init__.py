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

"""Unified session-server disk storage subsystem.

Splits disk offload and completed-group persistence into four clear layers over
one shared directory layout:

- :mod:`.format`: directory layout, descriptors, ``.rblob`` and ``.rskel`` codecs.
- :mod:`.writer`: :class:`PayloadDiskStore` (per-server data-plane writer & HTTP server).
- :mod:`.reader`: :class:`PayloadBlobClientPool`, :class:`AsyncPayloadBlobCleaner`,
  and :func:`load_offloaded_blobs` (actor read & async cleanup clients).
- :mod:`.coordinator`: :class:`DiskOffloadCoordinator` (singleton control-plane
  lease, durable index, recovery scan, and commit-gated cleanup).
"""

from rlinf.workers.rollout.session_server.disk_store.coordinator import (
    DiskOffloadCoordinator,
)
from rlinf.workers.rollout.session_server.disk_store.format import (
    BlobCodec,
    DiskOffloadLayout,
    PayloadDiskOffloadConfig,
    PersistedGroupFiles,
    PersistedGroupHeader,
    PersistedGroupRecord,
    RestorableGroupEntry,
    SealedGroupResult,
    SkeletonCodec,
    blob_nbytes,
    parse_file_locator,
    split_http_locator,
    unlink_offload_file,
)
from rlinf.workers.rollout.session_server.disk_store.reader import (
    AsyncPayloadBlobCleaner,
    PayloadBlobClientPool,
    load_offloaded_blobs,
)
from rlinf.workers.rollout.session_server.disk_store.writer import PayloadDiskStore
from rlinf.workers.rollout.session_server.payload_schema import (
    BlobRef,
    OffloadedBlobManifest,
)

__all__ = [
    "AsyncPayloadBlobCleaner",
    "BlobCodec",
    "BlobRef",
    "DiskOffloadCoordinator",
    "DiskOffloadLayout",
    "OffloadedBlobManifest",
    "PayloadBlobClientPool",
    "PayloadDiskOffloadConfig",
    "PayloadDiskStore",
    "PersistedGroupFiles",
    "PersistedGroupHeader",
    "PersistedGroupRecord",
    "RestorableGroupEntry",
    "SealedGroupResult",
    "SkeletonCodec",
    "blob_nbytes",
    "load_offloaded_blobs",
    "parse_file_locator",
    "split_http_locator",
    "unlink_offload_file",
]

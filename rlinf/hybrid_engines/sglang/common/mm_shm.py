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

"""Enable SGLang POSIX /dev/shm multimodal transport under ``skip_tokenizer_init=True``.

RLinf launches SGLang with ``skip_tokenizer_init=True`` (``rollout.detokenize=False``)
while still sending multimodal ``image_data`` requests. Upstream SGLang's
``wrap_shm_features`` / ``unwrap_shm_features`` short-circuit whenever
``skip_tokenizer_init`` is True, forcing every ``pixel_values`` tensor to be pickled
inline through ZMQ and re-broadcast over CPU Gloo TCP across TP ranks. On TP=4 multi-turn
VLM rollouts this stalls all 4 GPUs on TP0 serialization/broadcast.

On single-node instances (``not mm_utils._get_is_default_transport()``), SGLang's
``ShmPointerMMData`` + ``SchedulerRequestReceiver._finalize_shm_features`` already
implements zero-copy ``mmap.ACCESS_COPY`` materialization and TP-barrier unlinking.
These wrappers preserve the ``_get_is_default_transport()`` guard (multi-node TP still
uses inline transport) while removing only the ``skip_tokenizer_init`` bypass.
"""

from __future__ import annotations

import os


def _shm_patch_disabled() -> bool:
    return os.environ.get("RLINF_DISABLE_SGLANG_MM_SHM", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def supports_mm_shm_patch() -> bool:
    """Return True when the installed SGLang exposes SHM multimodal transport helpers."""
    if _shm_patch_disabled():
        return False
    try:
        from sglang.srt.managers import mm_utils
    except ImportError:
        return False
    return all(
        hasattr(mm_utils, attr)
        for attr in (
            "wrap_shm_features",
            "unwrap_shm_features",
            "_get_is_default_transport",
            "_wrap_tensor_or_list",
            "_unwrap_tensor_or_list",
        )
    )


def wrap_shm_features(obj):
    """Wrap multimodal CPU tensors in ``ShmPointerMMData`` even with ``skip_tokenizer_init=True``."""
    from sglang.srt.managers import mm_utils

    if _shm_patch_disabled() or mm_utils._get_is_default_transport():
        return obj

    mm_inputs = getattr(obj, "mm_inputs", None)
    if mm_inputs:
        for item in getattr(mm_inputs, "mm_items", None) or ():
            item_hash = getattr(item, "hash", None)
            if getattr(item, "feature", None) is not None:
                item.feature = mm_utils._wrap_tensor_or_list(
                    item.feature, precomputed_hash=item_hash
                )
            if getattr(item, "precomputed_embeddings", None) is not None:
                item.precomputed_embeddings = mm_utils._wrap_tensor_or_list(
                    item.precomputed_embeddings, precomputed_hash=item_hash
                )
    return obj


def unwrap_shm_features(obj):
    """Materialize ``ShmPointerMMData`` back to CPU tensors even with ``skip_tokenizer_init=True``."""
    from sglang.srt.managers import io_struct, mm_utils, schedule_batch

    if _shm_patch_disabled() or mm_utils._get_is_default_transport():
        return obj

    base_batch_req = getattr(io_struct, "BaseBatchReq", ())
    if base_batch_req and isinstance(obj, base_batch_req):
        for sub_obj in obj.batch:
            unwrap_shm_features(sub_obj)
        return obj

    req_types = tuple(
        t
        for t in (
            getattr(io_struct, "TokenizedGenerateReqInput", None),
            getattr(io_struct, "TokenizedEmbeddingReqInput", None),
        )
        if t is not None
    )
    mm_types = tuple(
        t
        for t in (
            getattr(schedule_batch, "MultimodalProcessorOutput", None),
            getattr(schedule_batch, "MultimodalInputs", None),
        )
        if t is not None
    )
    if (
        req_types
        and mm_types
        and isinstance(obj, req_types)
        and isinstance(obj.mm_inputs, mm_types)
    ):
        for item in obj.mm_inputs.mm_items:
            if getattr(item, "feature", None) is not None:
                item.feature = mm_utils._unwrap_tensor_or_list(item.feature)
            if getattr(item, "precomputed_embeddings", None) is not None:
                item.precomputed_embeddings = mm_utils._unwrap_tensor_or_list(
                    item.precomputed_embeddings
                )
    return obj

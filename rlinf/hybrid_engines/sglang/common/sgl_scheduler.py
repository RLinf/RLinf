# Copyright 2025 The RLinf Authors.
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

import logging
from dataclasses import fields
from functools import wraps
from importlib.metadata import version
from typing import Any, Callable, Literal, Optional

import torch
from omegaconf import DictConfig
from packaging.version import parse

try:
    from sglang.srt.constants import GPU_MEMORY_ALL_TYPES
except ImportError:
    # sglang 0.5.2/0.5.4 lack this symbol; these values are stable across versions.
    GPU_MEMORY_ALL_TYPES = ["weights", "kv_cache", "cuda_graph"]
from sglang.srt.managers.io_struct import (
    AbortReq,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
)
from sglang.srt.managers.scheduler import Scheduler as _Scheduler
from sglang.srt.managers.scheduler import logger

# Keep the ``ORIG__`` prefix so ``Patcher.apply()`` does not recursively rewrite this target.
from sglang.srt.managers.scheduler import (
    run_scheduler_process as ORIG__run_scheduler_process,
)

from rlinf.scheduler import Worker, WorkerAddress
from rlinf.utils.distributed import unpack_collocated_ipc_state_dict
from rlinf.utils.placement import (
    ModelParallelComponentPlacement,
    RolloutSyncMode,
)
from rlinf.workers.rollout.utils import (
    RankMapper,
)

from .io_struct import (
    AbortGenerationInput,
    AbortGenerationOutput,
    SyncHFWeightInput,
    SyncHFWeightOutput,
    TaskMethodInput,
    TaskMethodOutput,
)

logger.setLevel(logging.WARNING)


def patch_glm4_moe_lite_shared_expert_tp1():
    """Backport the sglang fix for GLM-4.7-Flash's MoE block.

    Up to 0.5.12.post1, Glm4MoeLiteSparseMoeBlock calls nn.Module.__init__ instead
    of DeepseekV2MoE.__init__, so the inherited forward reads an unset
    _shared_expert_tp1 and cuda graph capture fails. sglang main sets it to False.
    """
    try:
        from sglang.srt.models.glm4_moe_lite import Glm4MoeLiteSparseMoeBlock
    except ImportError:
        return
    if not hasattr(Glm4MoeLiteSparseMoeBlock, "_shared_expert_tp1"):
        Glm4MoeLiteSparseMoeBlock._shared_expert_tp1 = False


def patch_sglang_presharded_weights(model: torch.nn.Module) -> None:
    """Adapt unquantized Qwen3.5 shards to SGLang's native parameter loaders.

    Full-checkpoint loads retain their original behavior. The adapters only
    handle the packed inputs and local tensors missing from 0.5.12.post1.
    """
    from sglang.srt.layers.linear import QKVParallelLinear
    from sglang.srt.model_loader.weight_utils import default_weight_loader
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    def packed_loader(module, original):
        @wraps(original)
        def load(param, weight, shard_id=None):
            if module.use_presharded_weights and isinstance(shard_id, tuple):
                tp_size = getattr(module, "tp_size", None) or (
                    module.output_size // module.output_size_per_partition
                )
                sizes = [module.output_sizes[i] // tp_size for i in shard_id]
                dim = param.output_dim
                for index, chunk in zip(
                    shard_id, weight.split(sizes, dim), strict=True
                ):
                    original(param, chunk, index)
            else:
                original(param, weight, shard_id)

        return load

    def local_loader(module, original):
        @wraps(original)
        def load(param, weight):
            if module.use_presharded_weights:
                default_weight_loader(param, weight)
            else:
                original(param, weight)

        return load

    def qkv_loader(module, original):
        @wraps(original)
        def load(param, weight, shard_id=None):
            if module.use_presharded_weights and shard_id is None:
                sizes = (
                    module.num_heads * module.head_size,
                    module.num_kv_heads * module.head_size,
                    module.num_kv_heads * module.v_head_size,
                )
                dim = param.output_dim
                for index, chunk in zip("qkv", weight.split(sizes, dim), strict=True):
                    original(param, chunk, index)
            else:
                original(param, weight, shard_id)

        return load

    for module in model.modules():
        if getattr(module, "_rlinf_presharded_loader_patched", False):
            continue
        if isinstance(module, Qwen3_5GatedDeltaNet):
            projection = module.in_proj_qkvz
            projection.weight.weight_loader = packed_loader(
                projection, projection.weight.weight_loader
            )
            for param in (module.A_log, module.dt_bias, module.conv1d.weight):
                param.weight_loader = local_loader(projection, param.weight_loader)
        elif isinstance(module, QKVParallelLinear):
            for param in (module.weight, module.bias):
                if param is not None:
                    param.weight_loader = qkv_loader(module, param.weight_loader)
        else:
            continue
        module._rlinf_presharded_loader_patched = True


class Scheduler(_Scheduler):
    """
    Overridden class of SGLang's TP worker class _Scheduler.
    A Scheduler is a Task that manages the TP worker, and performs necessary weight synchronization with actor and weight offloading.
    """

    def __init__(self, server_args, *args, **kwargs):
        self._rlinf_weight_version = None
        self._rlinf_generated_tokens = 0
        # Must run before super().__init__, which builds the model.
        patch_glm4_moe_lite_shared_expert_tp1()
        if server_args.device in ("cuda", "hip"):
            from triton.runtime import driver

            # Driver discovery must finish before model setup captures CUDA graphs.
            _ = driver.active
        super().__init__(server_args, *args, **kwargs)
        self._parked_requests: dict | None = None
        if not hasattr(self, "tp_rank"):
            from sglang.srt.runtime_context import get_parallel

            self.tp_rank = get_parallel().tp_rank
        # `TpModelWorkerClient` is used when ServerArgs.enable_overlap=True, and it has 'worker' attribute.
        # But in early SGLang version, `TpModelWorker` doesn't have 'worker' attribute.
        if not hasattr(self.tp_worker, "worker"):
            self.tp_worker.worker = self.tp_worker

        # In sglang 0.4.x `_mapping` was a list; in 0.5.x it's an OrderedDict
        _extra_req_mapping = [
            (TaskMethodInput, self.run_task_method),
            (SyncHFWeightInput, self.sync_hf_weight),
            (AbortGenerationInput, self.abort_generation),
        ]
        if isinstance(self._request_dispatcher._mapping, dict):
            for _ty, _fn in _extra_req_mapping:
                self._request_dispatcher._mapping[_ty] = _fn
        else:
            self._request_dispatcher._mapping.extend(_extra_req_mapping)
        # 0.5.19+ routes release/resume to SchedulerWeightUpdaterManager, so the
        # overrides below are skipped unless the dispatcher is pointed back here.
        self._bind_request_handler(
            ReleaseMemoryOccupationReqInput, self.release_memory_occupation
        )
        self._bind_request_handler(
            ResumeMemoryOccupationReqInput, self.resume_memory_occupation
        )

        self.is_weight_offloaded = False
        # Per-tag offload state: tag -> True when currently offloaded. A single
        # boolean cannot express the partial state that the OOM-safe split
        # resume needs, where weights are onloaded but kv and cuda_graph are
        # not. is_weight_offloaded above still gates the sync path.
        self.offloaded_tags: dict = dict.fromkeys(GPU_MEMORY_ALL_TYPES, False)
        self.weight_norm_dict = None
        self._sync_draft_model = None
        self._draft_static_state = None

        try:
            sglang_version = parse(version("sglang"))
        except Exception as e:
            raise ValueError(f"sglang version not supported: {e}")
        self.patch_return_output_ids = sglang_version < parse("0.5.0")

    def _bind_request_handler(self, req_type, handler) -> None:
        mapping = self._request_dispatcher._mapping
        if isinstance(mapping, dict):
            if req_type in mapping:
                mapping[req_type] = handler
            return
        for index, (registered, _) in enumerate(mapping):
            if registered is req_type:
                mapping[index] = (req_type, handler)
                return

    def _invoke_memory_occupation(self, op: str, recv_req):
        """Call the 0.5.19+ weight updater, or Scheduler's own method before that move."""
        updater = getattr(self, "weight_updater", None)
        method = getattr(updater, op, None) if updater is not None else None
        if method is not None:
            return method(recv_req)
        return getattr(super(), op)(recv_req)

    @staticmethod
    def _load_static_state_helpers():
        try:
            from sglang.srt.managers.scheduler_components.weight_updater import (
                _export_static_state,
                _import_static_state,
            )
        except ImportError:
            from sglang.srt.managers.scheduler_update_weights_mixin import (
                _export_static_state,
                _import_static_state,
            )
        return _export_static_state, _import_static_state

    @staticmethod
    def _resolve_draft_model(draft_worker):
        """Locate the draft torch.nn.Module across SGLang Spec V1/V2 & overlap modes."""
        for path in (
            ("draft_runner", "model"),
            ("draft_model_runner", "model"),
            ("draft_worker", "draft_runner", "model"),
            ("draft_worker", "model_runner", "model"),
            ("model_runner", "model"),
        ):
            cur = draft_worker
            for attr in path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    break
            if cur is not None:
                return cur
        raise AttributeError(
            f"Unable to locate draft model on {type(draft_worker).__name__}"
        )

    def _tp_world(self) -> tuple[int, int]:
        """Return (tp_size, tp_rank) across SGLang 0.5.12..0.5.22+."""
        ps = getattr(self, "ps", None)
        if ps is not None and hasattr(ps, "tp_size"):
            return ps.tp_size, ps.tp_rank
        if hasattr(self, "tp_rank") and hasattr(self, "tp_size"):
            return self.tp_size, self.tp_rank
        try:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            tp_size = getattr(self, "tp_size", None) or int(self.server_args.tp_size)
            return tp_size, parallel.tp_rank
        except ImportError:
            return self.tp_size, self.tp_rank

    def cuda_info(self, text: str = ""):
        free_gpu_memory, total_gpu_memory = Worker.torch_platform.mem_get_info()
        free_gpu_memory /= 2**30
        total_gpu_memory /= 2**30

        memory_allocated = Worker.torch_platform.memory_allocated() / 2**30
        memory_reserved = Worker.torch_platform.memory_reserved() / 2**30

        _, tp_rank = self._tp_world()
        self._rlinf_worker.log_info(
            f"[dp {self._rlinf_worker.get_parent_rank()}-"
            f"mi {self.model_instance_id}-tp {tp_rank}] {text} "
            f"{memory_allocated=:.2f} GiB, {memory_reserved=:.2f} GiB, "
            f"{free_gpu_memory=:.2f} GiB, {total_gpu_memory=:.2f} GiB"
        )

    @staticmethod
    def _park_multimodal_state(req) -> None:
        """Keep parked multimodal tensors on CPU and prevent multi-retract M-RoPE growth."""
        mm = getattr(req, "multimodal_inputs", None)
        if mm is None:
            return
        mrope = getattr(mm, "mrope_positions", None)
        if isinstance(mrope, torch.Tensor):
            prompt_len = len(req.origin_input_ids)
            if mrope.ndim >= 2 and mrope.shape[1] > prompt_len:
                mrope = mrope[:, :prompt_len]
            if mrope.is_cuda:
                mrope = mrope.cpu()
            mm.mrope_positions = mrope
        for item in getattr(mm, "mm_items", None) or ():
            for attr in ("feature", "precomputed_embeddings", "image_grid_thw"):
                val = getattr(item, attr, None)
                if isinstance(val, torch.Tensor) and val.is_cuda:
                    setattr(item, attr, val.cpu())
        for attr in ("vision_position_ids", "visible_frame_counts"):
            val = getattr(mm, attr, None)
            if isinstance(val, torch.Tensor) and val.is_cuda:
                setattr(mm, attr, val.cpu())

    def _clear_mm_embedding_cache(self) -> None:
        if getattr(getattr(self, "model_config", None), "is_multimodal", False):
            from sglang.srt.managers import mm_utils

            embedding_cache = getattr(mm_utils, "embedding_cache", None)
            if embedding_cache is not None:
                embedding_cache.clear()

    def _add_request_to_queue(self, req, is_retracted=False):
        if self._parked_requests is not None:
            self._park_multimodal_state(req)
            self._parked_requests[req.rid] = req
        elif is_retracted:
            super()._add_request_to_queue(req, is_retracted=True)
        else:
            super()._add_request_to_queue(req)

    def _park_requests(self) -> None:
        """Park unfinished requests and acknowledge an idle engine before offload."""
        from sglang.srt.managers.io_struct import PauseGenerationReqInput

        if self._parked_requests is not None:
            return
        pre_chunked_req = getattr(self, "chunked_req", None)
        self._parked_requests = {}
        super().pause_generation(PauseGenerationReqInput(mode="retract"))
        if self.enable_overlap:
            while self.result_queue:
                batch, result = self.result_queue.popleft()
                self.process_batch_result(batch, result)
        for req in self.waiting_queue:
            if not req.finished():
                self._parked_requests[req.rid] = req
        for chunked in (self.chunked_req, pre_chunked_req):
            if chunked is not None and not chunked.finished():
                self._parked_requests[chunked.rid] = chunked
        for req in self._parked_requests.values():
            kv_info = getattr(req, "kv", None)
            kv_allocated = (
                kv_info.kv_allocated_len
                if kv_info is not None
                else getattr(req, "kv_allocated_len", 0)
            )
            if not req.is_retracted or kv_allocated:
                if kv_info is not None and kv_info.holds_kv:
                    kv_info.req_pool_idx = None
                    kv_info.mark_kv_released()
                req.reset_for_retract()
            if kv_info is not None:
                kv_info.req_pool_idx = None
            else:
                req.req_pool_idx = None
            if req.logprob_start_len >= len(req.origin_input_ids):
                # Retained output logprobs must not be recomputed during re-prefill.
                req.logprob_start_len = -1
            self._park_multimodal_state(req)
        self.waiting_queue.clear()
        self.running_batch.filter_batch(keep_indices=[])
        self.last_batch = self.cur_batch = self.chunked_req = None
        if hasattr(self, "cur_batch_for_debug"):
            self.cur_batch_for_debug = None
        self._chunked_req_scheduled_last_iter = False
        self._clear_mm_embedding_cache()
        self._rlinf_worker.torch_platform.synchronize()
        if not self.flush_cache():
            raise RuntimeError(
                "Retraction left active GPU state; refusing memory offload."
            )

    def _restore_requests(self) -> None:
        """Restore parked requests after weights, KV memory, and graphs are ready."""
        if self._parked_requests is not None:
            requests = list(self._parked_requests.values())
            self._parked_requests = None
            for req in requests:
                self._add_request_to_queue(req, is_retracted=True)

    def resolve_memory_tags(self, recv_req):
        """Resolve a release/resume request's tags to a concrete set.

        sglang treats tags=None/[] as "all GPU memory types".
        """
        if recv_req.tags is None or len(recv_req.tags) == 0:
            return set(GPU_MEMORY_ALL_TYPES)
        return set(recv_req.tags)

    def release_memory_occupation(self, recv_req: ReleaseMemoryOccupationReqInput):
        if getattr(self, "_engine_paused", False):
            if not self.is_fully_idle():
                self._park_requests()
            elif self._parked_requests is None:
                self._parked_requests = {}
                self._clear_mm_embedding_cache()
        requested_tags = self.resolve_memory_tags(recv_req)
        already_offloaded = {
            tag for tag in requested_tags if self.offloaded_tags.get(tag, False)
        }
        assert not already_offloaded, (
            f"Cannot offload tags {sorted(requested_tags)}: "
            f"{sorted(already_offloaded)} already offloaded. "
            f"offload_state={self.offloaded_tags}"
        )
        sync_draft = getattr(self, "_sync_draft_model", None)
        if sync_draft is not None and "weights" in requested_tags:
            _export_static_state, _ = self._load_static_state_helpers()
            self._draft_static_state = _export_static_state(sync_draft)
        result = self._invoke_memory_occupation("release_memory_occupation", recv_req)
        for tag in requested_tags:
            self.offloaded_tags[tag] = True
        self.is_weight_offloaded = self.offloaded_tags.get("weights", False)
        return result

    def resume_memory_occupation(self, recv_req: ResumeMemoryOccupationReqInput):
        requested_tags = self.resolve_memory_tags(recv_req)
        not_offloaded = {
            tag for tag in requested_tags if not self.offloaded_tags.get(tag, False)
        }
        assert not not_offloaded, (
            f"Cannot onload tags {sorted(requested_tags)}: "
            f"{sorted(not_offloaded)} are not offloaded (already onloaded). "
            f"offload_state={self.offloaded_tags}"
        )
        result = self._invoke_memory_occupation("resume_memory_occupation", recv_req)
        for tag in requested_tags:
            self.offloaded_tags[tag] = False
        self.is_weight_offloaded = self.offloaded_tags.get("weights", False)
        sync_draft = getattr(self, "_sync_draft_model", None)
        if sync_draft is not None and "weights" in requested_tags:
            _, _import_static_state = self._load_static_state_helpers()
            _import_static_state(sync_draft, self._draft_static_state)
            self._draft_static_state = None
        if self.weight_reload == "cpu":
            model = self.tp_worker.worker.model_runner.model
            model.load_state_dict(self.cpu_state_dict)

        if not any(self.offloaded_tags.values()):
            self._restore_requests()
        return result

    @staticmethod
    def _hf_to_sglang_name(model) -> Callable[[str], str]:
        """Build a renamer from HuggingFace parameter names to sglang's.

        transformers 5 nests a multimodal model's submodules under the wrapper --
        ``model.visual.*`` and ``model.language_model.*`` -- where transformers 4
        and sglang keep ``visual.*`` and ``model.*``. Feeding the new names to
        sglang's ``load_weights`` fails deep inside it: its stacked-params mapping
        rewrites ``gate_proj`` to ``gate_up_proj`` first, so the error surfaces as
        ``KeyError: model.visual.blocks.0.mlp.gate_up_proj.weight`` for a
        parameter that does exist, just one prefix over.

        The rename is decided from the loaded sglang model, so a version whose
        tree already matches the sender is left alone.

        Args:
            model: The sglang model to load weights into.

        Returns:
            A function mapping one HF parameter name to sglang's name for it.
        """
        param_names = dict(model.named_parameters()).keys()
        renames = []
        if any(name.startswith("visual.") for name in param_names):
            renames.append(("model.visual.", "visual."))
        if any(name.startswith("model.layers.") for name in param_names):
            renames.append(("model.language_model.", "model."))

        def rename(name: str) -> str:
            for src, dst in renames:
                if name.startswith(src):
                    return dst + name[len(src) :]
            return name

        return rename

    def batch_load_hf_weight(self, state_dict: dict[str, Any]) -> Any:
        assert self.weight_reload == "sync", (
            "only sglang with 'sync' can run 'batch_load_hf_weight'"
        )
        model = self.tp_worker.worker.model_runner.model
        rename = self._hf_to_sglang_name(model)
        rollout_sync_mode_collocated = (
            self.rollout_sync_mode == RolloutSyncMode.COLLOCATED
        )
        batch_weight = []
        ipc_owners = []
        if rollout_sync_mode_collocated:
            unpacked, ipc_owners = unpack_collocated_ipc_state_dict(
                state_dict, Worker.torch_platform.current_device()
            )
            batch_weight = [(rename(name), weight) for name, weight in unpacked]
        else:
            # disaggregate mode, recv tensor directly
            for name, tensor in state_dict.items():
                batch_weight.append((rename(name), tensor))

        model.load_weights(batch_weight)
        if self._sync_draft_model is not None:
            self._sync_draft_model.load_weights(
                [
                    (name, weight)
                    for name, weight in batch_weight
                    if name.startswith("mtp.")
                ]
            )

        batch_weight.clear()
        ipc_owners.clear()

    @torch.no_grad()
    def _sync_draft_embed_and_head(self) -> None:
        """Refresh the draft's copies of target embeddings and output weights."""
        target = self.tp_worker.worker.model_runner.model
        draft = self._sync_draft_model
        for source, dest in zip(
            target.get_embed_and_head(), draft.get_embed_and_head(), strict=True
        ):
            if source.data_ptr() != dest.data_ptr():
                dest.copy_(source)

    def sync_hf_weight(self, recv_req: SyncHFWeightInput):
        assert self.weight_reload == "sync", (
            "only sglang with 'sync' can run 'sync_hf_weight'"
        )
        # Under overlap scheduling an already-launched batch may still be on
        # the GPU when a pause leaves it unprocessed; wait before load_weights.
        Worker.torch_platform.synchronize()

        state_dict = self._rlinf_worker.recv(
            src_group_name=self._actor_group_name,
            src_rank=self.actor_weight_rank,
        )

        bucket_length = state_dict.get("bucket_length", None)
        if bucket_length is None:
            # recv from the Sglang backend
            # fsdp just send a bucket and don't have the key bucket_length
            bucket_length = 1
        else:
            # recv from the Megatron backend
            # Megatron use weight bucket to sync weight, the bucket length in dict of bucket 0, bucket_length
            state_dict.pop("bucket_length")
            if isinstance(bucket_length, torch.Tensor):
                bucket_length = bucket_length.item()
            assert bucket_length > 0, f"bucket_length {bucket_length} is invalid"

        if self.is_weight_offloaded:
            # Resume model weights only. KV cache and cuda graph are deferred
            # to onload_kv_cudagraph() in the runner, which runs after the
            # actor offloads its model, so the two models are never both
            # resident. Large MoE models OOM otherwise.
            self.resume_memory_occupation(
                ResumeMemoryOccupationReqInput(tags=["weights"])
            )

        self.batch_load_hf_weight(state_dict)
        if bucket_length > 1:
            recv_handle = self._rlinf_worker.recv(
                src_group_name=self._actor_group_name,
                src_rank=self.actor_weight_rank,
                async_op=True,
            )
            for _ in range(bucket_length - 2):
                next_recv_handle = self._rlinf_worker.recv(
                    src_group_name=self._actor_group_name,
                    src_rank=self.actor_weight_rank,
                    async_op=True,
                )
                state_dict = recv_handle.wait()
                self.batch_load_hf_weight(state_dict)
                recv_handle = next_recv_handle

            state_dict = recv_handle.wait()
            self.batch_load_hf_weight(state_dict)
        state_dict = None
        if self._sync_draft_model is not None:
            self._sync_draft_embed_and_head()

        if self.weight_norm_dict is not None:
            # validate the weight norm dict between load model and first sync.
            model = self.tp_worker.worker.model_runner.model
            sync_models = {"target": model}
            if self._sync_draft_model is not None:
                sync_models["draft"] = self._sync_draft_model
            diff_keys = [
                f"{branch}.{key}"
                for branch, sync_model in sync_models.items()
                for key in validate_weight_diff(
                    sync_model, self.weight_norm_dict[branch]
                )
            ]
            if len(diff_keys) != 0:
                raise RuntimeError(
                    f"sglang: validate_weight failed in first sync. diff_keys = {diff_keys}"
                )
            else:
                self._rlinf_worker.log_info(
                    f"sglang: validate_weight success at dp rank "
                    f"{self._rlinf_worker.get_parent_rank()}, "
                    f"model instance id {self.model_instance_id}"
                )
            self.weight_norm_dict = None

        if self.model_config.is_multimodal:
            from sglang.srt.managers import mm_utils

            embedding_cache = getattr(mm_utils, "embedding_cache", None)
            if embedding_cache is not None:
                embedding_cache.clear()
        self._handle_cache_after_sync(recv_req.pause_mode)
        if recv_req.weight_version is not None:
            self._rlinf_weight_version = recv_req.weight_version
        return SyncHFWeightOutput(
            weight_version=getattr(self, "_rlinf_weight_version", None)
        )

    def maybe_collect_customized_info(self, i, req, logits_output):
        super().maybe_collect_customized_info(i, req, logits_output)
        self._stamp_generated_weight_versions(req)

    def init_batch_result_processor(self) -> None:
        """Install the token-version hook on component-based SGLang schedulers."""
        super().init_batch_result_processor()
        processor = self.batch_result_processor
        stamp_versions = self._stamp_generated_weight_versions

        class VersionedBatchResultProcessor(type(processor)):
            def _maybe_collect_customized_info(self, i, req, logits_output):
                super()._maybe_collect_customized_info(i, req, logits_output)
                stamp_versions(req)

        self.batch_result_processor = VersionedBatchResultProcessor(
            **{
                field.name: getattr(processor, field.name)
                for field in fields(processor)
                if field.init
            }
        )

    def _stamp_generated_weight_versions(self, req) -> None:
        if self._rlinf_weight_version is not None:
            if req.customized_info is None:
                req.customized_info = {}
            versions = req.customized_info.setdefault("rollout_weight_versions", [])
            count = len(req.output_ids) - len(versions)
            if count < 0:
                raise RuntimeError("Generated token prefixes must survive retraction.")
            versions.extend([self._rlinf_weight_version] * count)
            self._rlinf_generated_tokens += count

    def _handle_cache_after_sync(self, pause_mode: Optional[str]):
        """Handle prefix tree / KV caches at the end of `sync_hf_weight`.

        Not paused (synchronous training) or "drain": the engine is fully
        idle, a normal flush must succeed. "in_place": in-flight requests
        still need their KV, skip the flush. "retract": retracted requests
        sit in the waiting queue holding no KV, so a forced flush is safe -
        take the queue out so the idle check passes, flush, put it back.
        """
        if pause_mode in (None, "drain"):
            success = self.flush_cache()
            if success is False:
                logger.warning(
                    f"flush_cache after weight sync did not fully flush "
                    f"(running={len(self.running_batch.reqs)}, "
                    f"waiting={len(self.waiting_queue)}); "
                    f"pause_mode={pause_mode!r}"
                )
            return

        if pause_mode == "in_place":
            return

        # pause_mode == "retract": forced flush only when safe to do so.
        preconditions = (
            self.running_batch.is_empty(),
            self.chunked_req is None,
            not self.enable_overlap or len(self.result_queue) == 0,
        )
        if not all(preconditions):
            reason = (
                "running_batch not empty"
                if not preconditions[0]
                else "chunked_req pending"
                if not preconditions[1]
                else "overlap result queue not empty"
            )
            logger.warning(
                f"retract forced flush skipped: {reason}; "
                f"running={len(self.running_batch.reqs)}, "
                f"waiting={len(self.waiting_queue)}"
            )
            return

        saved_queue = self.waiting_queue
        self.waiting_queue = []
        try:
            # Reuse sglang's own flush so the prefix tree and the KV
            # allocator are cleared together; resetting only the tree would
            # leak KV slots.
            success = self.flush_cache()
        finally:
            self.waiting_queue = saved_queue
        if success is False:
            logger.warning(
                f"retract forced flush after weight sync did not fully flush; "
                f"running={len(self.running_batch.reqs)}, "
                f"waiting={len(self.waiting_queue)}"
            )

    def run_task_method(self, obj: TaskMethodInput):
        """
        Run a CommTask method with the given name and arguments.
        NOTE: will call wait() if async_op is True.
        """
        args, kwargs = obj.unpacked_args()
        result = getattr(self, obj.method_name)(*args, **kwargs)
        if kwargs.get("async_op"):
            result = result.wait()
        return TaskMethodOutput(method_name=obj.method_name, result=result)

    def abort_generation(self, recv_req: AbortGenerationInput):
        """Cancel through the native scheduler and acknowledge only request IDs."""
        waiting_ids = [req.rid for req in self.waiting_queue]
        running = (
            list(self.running_batch.reqs) if self.running_batch is not None else []
        )
        current = getattr(self, "cur_batch", None)
        if current is not None and current is not self.running_batch:
            running.extend(current.reqs)
        running_ids = list(dict.fromkeys(req.rid for req in running))
        # Native abort handles queued, chunked-prefill and running requests,
        # including their KV/Mamba release and tokenizer notifications.
        self.abort_request(AbortReq(abort_all=True))
        # Req contains process-local locks in recent SGLang versions. Sending
        # it through the scheduler's ZMQ response crashes the model server.
        return AbortGenerationOutput(waiting_reqs=waiting_ids, running_reqs=running_ids)

    def init_rlinf_worker(
        self,
        parent_address: WorkerAddress,
        weight_reload: Literal["sync", "cpu", None] = "sync",
        placement: ModelParallelComponentPlacement = None,
        config: DictConfig = None,
        model_instance_id: int | None = None,
    ):
        # WARNNING(wyq): Is world_size == tp_size when we enable EP in MoE?
        tp_size, tp_rank = self._tp_world()
        self._rlinf_worker = Worker(
            parent_address=parent_address, world_size=tp_size, rank=tp_rank
        )
        # Explicit rather than get_parent_rank(): the parent is the entry
        # process, whose rank differs from the instance id once an instance
        # spans nodes. Both values are logged.
        self.model_instance_id = model_instance_id
        self.weight_reload = weight_reload
        if weight_reload == "sync":
            self.cfg = config
            self._actor_group_name = self.cfg.actor.group_name
            self.placement_mode = placement.placement_mode
            self.rollout_sync_mode = placement._rollout_sync_mode
            rollout_rank_map = RankMapper.get_rollout_rank_to_actor_rank_map(placement)
            # Rollout's transmission coordinates are (model_instance_id,
            # rank_in_instance), independent of sglang's internal attention
            # sharding coordinates. Each tp rank receives from its source actor
            # rank directly.
            rollout_key = (
                self.model_instance_id,
                self._rlinf_worker._rank,
            )
            self.actor_weight_rank = rollout_rank_map[rollout_key]

            use_presharded_weights = (
                False if self.cfg.actor.training_backend == "fsdp" else True
            )
            model = self.tp_worker.worker.model_runner.model
            if (
                self.cfg.rollout.model.model_type == "qwen3_5"
                and self.cfg.actor.training_backend == "megatron"
            ):
                patch_sglang_presharded_weights(model)
            if self.cfg.rollout.sync_mtp:
                self._sync_draft_model = self._resolve_draft_model(self.draft_worker)
                patch_sglang_presharded_weights(self._sync_draft_model)
            # it's important to use load_weight to load resharded weight from megatron
            sync_models = (
                (model,)
                if self._sync_draft_model is None
                else (model, self._sync_draft_model)
            )
            for sync_model in sync_models:
                for module in sync_model.modules():
                    if hasattr(module, "use_presharded_weights"):
                        module.use_presharded_weights = use_presharded_weights

            validate_weight_first_sync = self.cfg.rollout.get(
                "validate_weight_first_sync", False
            )
            if self.cfg.runner.resume_dir is not None:
                # validate_weight_first_sync compare hf weights with megatron weights,
                # and if resume_dir is enabled, hf weights can't equal to megatron's.
                validate_weight_first_sync = False
            if validate_weight_first_sync:
                self.weight_norm_dict = {"target": validate_weight_init(model)}
                if self._sync_draft_model is not None:
                    self.weight_norm_dict["draft"] = validate_weight_init(
                        self._sync_draft_model
                    )

            self._rlinf_worker.log_info(
                f"Running Scheduler dp rank {self._rlinf_worker.get_parent_rank()}, "
                f"model instance id {self.model_instance_id}, tp rank {tp_rank}, "
                f"corresponding actor weight rank = {self.actor_weight_rank}"
            )
        elif weight_reload == "cpu":
            # save state dict to cpu
            model = self.tp_worker.worker.model_runner.model
            cpu_state_dict = {}
            for key, value in model.state_dict().items():
                cpu_state_dict[key] = value.to("cpu", non_blocking=True)
            self.cpu_state_dict = cpu_state_dict
            Worker.torch_platform.synchronize()

            self._rlinf_worker.log_info(
                f"Running Scheduler dp rank {self._rlinf_worker.get_parent_rank()}, "
                f"model instance id {self.model_instance_id}, tp rank {tp_rank}, "
                f"load weight from cpu"
            )
        elif weight_reload is None:
            # save state dict to cpu
            self._rlinf_worker.log_info(
                f"Running Scheduler dp rank {self._rlinf_worker.get_parent_rank()}, "
                f"model instance id {self.model_instance_id}, tp rank {tp_rank}, "
                f"no sync weight"
            )

    def get_scheduler_running_state(self):
        capacity = self.max_total_num_tokens
        get_pool_stats = getattr(self, "get_pool_stats", None)
        observer = getattr(self, "pool_stats_observer", None)
        if observer is not None:
            stats = observer.get_pool_stats()
            num_used = stats.full_num_used
            if stats.full_capacity is not None:
                capacity = stats.full_capacity
            token_usage = stats.full_token_usage
        elif get_pool_stats is not None:
            # Hybrid caches account for full KV tokens and recurrent slots separately.
            num_used = get_pool_stats().full_num_used
            token_usage = num_used / capacity
        else:
            num_used = capacity - (
                self.token_to_kv_pool_allocator.available_size()
                + self.tree_cache.evictable_size()
            )
            token_usage = num_used / capacity
        num_running_reqs = len(self.running_batch.reqs)
        return {
            "num_running_reqs": num_running_reqs,
            "max_running_reqs": self.max_running_requests,
            "num_used_tokens": num_used,
            "max_total_num_tokens": capacity,
            "token_usage": token_usage,
            "num_queue_reqs": len(self.waiting_queue),
        }

    # to return output_ids and response_text simaltaneously in sglang 0.4.x.
    # copied from srt/managers/scheduler.py (0.4.6) and only delete the condition outside the assignment of "output_ids"
    def stream_output_generation(self, reqs, return_logprob, skip_req=None, **kwargs):
        # for sglang 0.5.0 and later, we use the original _handle_batch_output.
        # Extra arguments differ by sglang version (0.5.12 adds is_idle_batch),
        # so forward whatever arrives instead of naming them.
        if not self.patch_return_output_ids:
            # 0.5.19+ moved this onto SchedulerOutputStreamer and no longer
            # has Scheduler.stream_output_generation. Use super() rather than
            # the module-level _Scheduler binding, which RLinf's Patcher
            # rewrites to Scheduler itself.
            parent = getattr(super(), "stream_output_generation", None)
            if parent is None:
                return None
            return parent(reqs, return_logprob, skip_req, **kwargs)

        from sglang.srt.managers.scheduler_output_processor_mixin import (
            DEFAULT_FORCE_STREAM_INTERVAL,
            BaseFinishReason,
            BatchTokenIDOut,
            DisaggregationMode,
        )

        rids = []
        finished_reasons: list[BaseFinishReason] = []

        decoded_texts = []
        decode_ids_list = []
        read_offsets = []
        output_ids = []

        skip_special_tokens = []
        spaces_between_special_tokens = []
        no_stop_trim = []
        prompt_tokens = []
        completion_tokens = []
        cached_tokens = []
        spec_verify_ct = []
        output_hidden_states = None

        if return_logprob:
            input_token_logprobs_val = []
            input_token_logprobs_idx = []
            output_token_logprobs_val = []
            output_token_logprobs_idx = []
            input_top_logprobs_val = []
            input_top_logprobs_idx = []
            output_top_logprobs_val = []
            output_top_logprobs_idx = []
            input_token_ids_logprobs_val = []
            input_token_ids_logprobs_idx = []
            output_token_ids_logprobs_val = []
            output_token_ids_logprobs_idx = []
        else:
            input_token_logprobs_val = input_token_logprobs_idx = (
                output_token_logprobs_val
            ) = output_token_logprobs_idx = input_top_logprobs_val = (
                input_top_logprobs_idx
            ) = output_top_logprobs_val = output_top_logprobs_idx = (
                input_token_ids_logprobs_val
            ) = input_token_ids_logprobs_idx = output_token_ids_logprobs_val = (
                output_token_ids_logprobs_idx
            ) = None

        for req in reqs:
            if req is skip_req:
                continue

            # Multimodal partial stream chunks break the detokenizer, so drop aborted requests here.
            if self.model_config.is_multimodal_gen and req.to_abort:
                continue

            if req.finished():
                if req.finished_output:
                    # With the overlap schedule, a request will try to output twice and hit this line twice
                    # because of the one additional delayed token. This "continue" prevented the dummy output.
                    continue
                req.finished_output = True
                should_output = True
            else:
                if req.stream:
                    stream_interval = (
                        req.sampling_params.stream_interval or self.stream_interval
                    )
                    should_output = len(req.output_ids) % stream_interval == 0
                else:
                    should_output = (
                        len(req.output_ids) % DEFAULT_FORCE_STREAM_INTERVAL == 0
                        and not self.model_config.is_multimodal_gen
                    )

            if should_output:
                send_token_offset = req.send_token_offset
                send_output_token_logprobs_offset = (
                    req.send_output_token_logprobs_offset
                )
                rids.append(req.rid)
                finished_reasons.append(
                    req.finished_reason.to_json() if req.finished_reason else None
                )
                decoded_texts.append(req.decoded_text)
                decode_ids, read_offset = req.init_incremental_detokenize()

                if self.model_config.is_multimodal_gen:
                    decode_ids_list.append(decode_ids)
                else:
                    decode_ids_list.append(decode_ids[req.send_decode_id_offset :])

                req.send_decode_id_offset = len(decode_ids)
                read_offsets.append(read_offset)
                # ----- patched code start -----
                output_ids.append(req.output_ids[send_token_offset:])
                # -----  patched code end  -----
                req.send_token_offset = len(req.output_ids)
                skip_special_tokens.append(req.sampling_params.skip_special_tokens)
                spaces_between_special_tokens.append(
                    req.sampling_params.spaces_between_special_tokens
                )
                no_stop_trim.append(req.sampling_params.no_stop_trim)
                prompt_tokens.append(len(req.origin_input_ids))
                completion_tokens.append(len(req.output_ids))
                cached_tokens.append(req.cached_tokens)

                if not self.spec_algorithm.is_none():
                    spec_verify_ct.append(req.spec_verify_ct)

                if return_logprob:
                    if (
                        req.return_logprob
                        and not req.input_logprob_sent
                        # Decode server does not send input logprobs
                        and self.disaggregation_mode != DisaggregationMode.DECODE
                    ):
                        input_token_logprobs_val.append(req.input_token_logprobs_val)
                        input_token_logprobs_idx.append(req.input_token_logprobs_idx)
                        input_top_logprobs_val.append(req.input_top_logprobs_val)
                        input_top_logprobs_idx.append(req.input_top_logprobs_idx)
                        input_token_ids_logprobs_val.append(
                            req.input_token_ids_logprobs_val
                        )
                        input_token_ids_logprobs_idx.append(
                            req.input_token_ids_logprobs_idx
                        )
                        req.input_logprob_sent = True
                    else:
                        input_token_logprobs_val.append([])
                        input_token_logprobs_idx.append([])
                        input_top_logprobs_val.append([])
                        input_top_logprobs_idx.append([])
                        input_token_ids_logprobs_val.append([])
                        input_token_ids_logprobs_idx.append([])

                    if req.return_logprob:
                        output_token_logprobs_val.append(
                            req.output_token_logprobs_val[
                                send_output_token_logprobs_offset:
                            ]
                        )
                        output_token_logprobs_idx.append(
                            req.output_token_logprobs_idx[
                                send_output_token_logprobs_offset:
                            ]
                        )
                        output_top_logprobs_val.append(
                            req.output_top_logprobs_val[
                                send_output_token_logprobs_offset:
                            ]
                        )
                        output_top_logprobs_idx.append(
                            req.output_top_logprobs_idx[
                                send_output_token_logprobs_offset:
                            ]
                        )
                        output_token_ids_logprobs_val.append(
                            req.output_token_ids_logprobs_val[
                                send_output_token_logprobs_offset:
                            ]
                        )
                        output_token_ids_logprobs_idx.append(
                            req.output_token_ids_logprobs_idx[
                                send_output_token_logprobs_offset:
                            ]
                        )
                        req.send_output_token_logprobs_offset = len(
                            req.output_token_logprobs_val
                        )
                    else:
                        output_token_logprobs_val.append([])
                        output_token_logprobs_idx.append([])
                        output_top_logprobs_val.append([])
                        output_top_logprobs_idx.append([])
                        output_token_ids_logprobs_val.append([])
                        output_token_ids_logprobs_idx.append([])

                if req.return_hidden_states:
                    if output_hidden_states is None:
                        output_hidden_states = []
                    output_hidden_states.append(req.hidden_states)

            if (
                req.finished()
                and self._tp_world()[1] == 0
                and self.server_args.enable_request_time_stats_logging
            ):
                req.log_time_stats()

        # Send to detokenizer
        if rids:
            if self.model_config.is_multimodal_gen:
                return

            self.send_to_detokenizer.send_pyobj(
                BatchTokenIDOut(
                    rids,
                    finished_reasons,
                    decoded_texts,
                    decode_ids_list,
                    read_offsets,
                    output_ids,
                    skip_special_tokens,
                    spaces_between_special_tokens,
                    no_stop_trim,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    spec_verify_ct,
                    input_token_logprobs_val,
                    input_token_logprobs_idx,
                    output_token_logprobs_val,
                    output_token_logprobs_idx,
                    input_top_logprobs_val,
                    input_top_logprobs_idx,
                    output_top_logprobs_val,
                    output_top_logprobs_idx,
                    input_token_ids_logprobs_val,
                    input_token_ids_logprobs_idx,
                    output_token_ids_logprobs_val,
                    output_token_ids_logprobs_idx,
                    output_hidden_states,
                )
            )


def posi_norm(tensor: torch.Tensor):
    # use a position-aware norm to do validate. otherwise the misalignment cannot be detect.
    posi_tensor = (
        torch.arange(tensor.numel(), dtype=tensor.dtype, device=tensor.device).view_as(
            tensor
        )
        / tensor.numel()
        - 0.5
    )
    return (tensor - posi_tensor).norm()


def validate_weight_init(model):
    weight_norm_dict = {}

    for key, value in model.state_dict().items():
        weight_norm_dict[key] = posi_norm(value)

    # avoid release memory before norm kernel launch (gpu is async from cpu)
    Worker.torch_platform.synchronize()
    return weight_norm_dict


def validate_weight_diff(model, weight_norm_dict):
    weight_norm_dict_sync = {}
    diff_keys = []

    for name, value in model.state_dict().items():
        weight_norm_dict_sync[name] = posi_norm(value)

    for k in weight_norm_dict_sync.keys():
        if not torch.allclose(
            weight_norm_dict_sync[k],
            weight_norm_dict[k],
            rtol=1e-3,
            atol=1e-4,
        ):
            diff_keys.append(k)

    return diff_keys


def run_scheduler_process(*args, **kwargs):
    from rlinf.utils.patcher import Patcher

    from .mm_shm import supports_mm_shm_patch

    Patcher.clear()
    Patcher.add_patch(
        "sglang.srt.managers.scheduler.Scheduler",
        "rlinf.hybrid_engines.sglang.common.sgl_scheduler.Scheduler",
    )
    if supports_mm_shm_patch():
        Patcher.add_patch(
            "sglang.srt.managers.mm_utils.wrap_shm_features",
            "rlinf.hybrid_engines.sglang.common.mm_shm.wrap_shm_features",
        )
        Patcher.add_patch(
            "sglang.srt.managers.mm_utils.unwrap_shm_features",
            "rlinf.hybrid_engines.sglang.common.mm_shm.unwrap_shm_features",
        )
    Patcher.apply()
    ORIG__run_scheduler_process(*args, **kwargs)

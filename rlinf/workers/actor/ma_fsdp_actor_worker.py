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

import inspect
import os
from typing import Any, Optional

import torch
from omegaconf import DictConfig

import rlinf.algorithms  # noqa: F401
from rlinf.algorithms.registry import (
    calculate_adv_and_returns,
    get_loss_scales,
    policy_loss,
)
from rlinf.algorithms.score_centering import (
    build_score_centering_kwargs,
    gather_train_head_logprobs,
)
from rlinf.algorithms.utils import (
    build_dynamic_advantage_kwargs,
    build_policy_loss_kwargs,
    kl_penalty,
)
from rlinf.data.schema.actor_batch import (
    DynamicActorBatch,
    TokenRows,
    pad_actor_batch_rows,
)
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    RolloutResult,
)
from rlinf.hybrid_engines.fsdp.fp32_head import forward_chunked_fp32_head
from rlinf.hybrid_engines.fsdp.utils import (
    pack_fsdp_input,
    unpack_fsdp_logprobs,
    unpack_sequences,
)
from rlinf.scheduler import Channel, Worker
from rlinf.utils.actor_batch_ops import (
    prepare_actor_step_batch,
    receive_step_groups,
    restore_ragged_order,
    split_ragged_microbatches,
)
from rlinf.utils.data_iter_utils import get_iterator_k_split
from rlinf.utils.multimodal import collate_vision_tensors, load_multimodal_processor
from rlinf.utils.placement import (
    ModelParallelComponentPlacement,
    PlacementMode,
)
from rlinf.utils.torch_functionals import batch_pad_to_fixed_len
from rlinf.utils.utils import (
    MicrobatchLossContext,
    compute_entropy_from_logits,
    cpu_weight_swap,
)
from rlinf.workers.actor.fsdp_actor_worker import (
    FSDPActor,
)
from rlinf.workers.rollout.session_server.assembly import receive_rollout_result
from rlinf.workers.rollout.session_server.payload_disk_store import (
    PayloadBlobClientPool,
)


def _maybe_enable_expandable_segments() -> bool:
    """Enable CUDA expandable segments in disaggregated actor workers to curb fragmentation.

    Variable-length multimodal rollouts can otherwise trap large amounts of VRAM
    in PyTorch's caching allocator as reserved-but-unallocated segments. Scoping
    this to disaggregated actor processes avoids affecting collocated CUDA IPC
    or SGLang's torch_memory_saver workers.
    """
    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get(
        "PYTORCH_ALLOC_CONF"
    ):
        return False
    if (
        Worker.torch_device_type != "cuda"
        or Worker.torch_platform is None
        or not Worker.torch_platform.is_available()
    ):
        return False
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if setter is None:
        memory_mod = getattr(Worker.torch_platform, "memory", None)
        setter = getattr(memory_mod, "_set_allocator_settings", None)
    if setter is None:
        return False
    try:
        setter("expandable_segments:True")
        return True
    except (RuntimeError, ValueError):
        return False


class MAFSDPActor(FSDPActor):
    """FSDP actor for multi-agent dynamic rollouts."""

    _score_centering: bool = False
    _dummy_visual_rows: Optional[
        dict[
            tuple[str, ...],
            tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]],
        ]
    ] = None

    @staticmethod
    def _is_reinforce_loss(algorithm_cfg: Any) -> bool:
        loss_type = algorithm_cfg.get("loss_type", None)
        return isinstance(loss_type, str) and loss_type.lower() == "reinforce"

    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        cfg_fsdp: Optional[DictConfig] = None,
    ) -> None:
        expandable_enabled = (
            placement.placement_mode == PlacementMode.DISAGGREGATED
            and _maybe_enable_expandable_segments()
        )
        super().__init__(cfg, placement, cfg_fsdp)
        if expandable_enabled:
            self.log_info(
                "Enabled PyTorch allocator expandable_segments:True for disaggregated MAFSDPActor."
            )
        # Set by run_training for the duration of get_step_batch and read by
        # _receive_rollout_result.
        self._payload_channels: Optional[list[Channel]] = None
        self._mm_processor = None
        self._mm_image_cache: dict[Any, Any] = {}
        self._blob_client_pool = PayloadBlobClientPool()
        self._dummy_visual_rows = None
        self.is_dynamic_rollout_batch = self.cfg.agentloop.is_dynamic_rollout_batch
        assert self.is_dynamic_rollout_batch, (
            "MAFSDPActor requires agentloop.is_dynamic_rollout_batch=True"
        )
        self.placement = placement
        assert self.placement.placement_mode in (
            PlacementMode.COLLOCATED,
            PlacementMode.DISAGGREGATED,
        ), (
            "Multi-agent FSDP actor supports only collocated or disaggregated "
            f"placement, got {self.placement.placement_mode}"
        )
        if self.cfg.algorithm.get("importance_sampling_fix", False):
            raise ValueError(
                "importance_sampling_fix is not supported for dynamic rollout batch"
            )
        loss_scales = self.cfg.algorithm.get("loss_scales", [])
        self.loss_scale_fns = get_loss_scales(loss_scales)
        self.pack_traj = self.cfg.actor.get("pack_traj", True)
        self._score_centering = bool(self.cfg.algorithm.get("score_centering", False))

    def _use_streaming_pipeline(self) -> bool:
        """MAFSDPActor gathers the full step batch instead of streaming chunks."""
        return False

    def _shutdown(self, unregister: bool = True):
        try:
            self._blob_client_pool.close()
        finally:
            super()._shutdown(unregister=unregister)

    def _preserve_row_mean(self) -> bool:
        """Keep per-row normalization when row-level or pack-traj scaling is active.

        ``pack_traj_batch`` injects per-turn ``masked_count_all / masked_counts[i]``
        factors intended for per-row ``masked_mean`` (matching static ``mbs=1``).
        Enabling ``use_valid_token_scale=True`` resets folded ``loss_scales`` to
        uniform action-token weights instead.
        """
        return bool(self.loss_scale_fns) or bool(self.pack_traj)

    def _get_mm_processor(self) -> Any:
        """Lazily load the HuggingFace processor when a multimodal payload arrives."""
        if self._mm_processor is None:
            self._mm_processor = load_multimodal_processor(self.cfg)
        return self._mm_processor

    def _receive_rollout_result(
        self, channel: Channel
    ) -> RolloutResult | DynamicRolloutResult:
        """Fetch one rollout result, assembling delivered groups when needed."""
        return receive_rollout_result(
            channel,
            self._payload_channels,
            self.cfg,
            processor_factory=self._get_mm_processor,
            image_cache=self._mm_image_cache,
            blob_client_pool=self._blob_client_pool,
        )

    def _get_num_rollout_results_per_dp(self) -> int:
        """Count question groups; each group can contain a different turn count."""
        return self.cfg.data.rollout_batch_size // torch.distributed.get_world_size()

    def get_rollout_metrics_group(
        self, batch: DynamicActorBatch
    ) -> torch.distributed.ProcessGroup:
        """Return the process group used to aggregate rollout metrics."""
        return torch.distributed.group.WORLD

    def get_step_batch(
        self, channel: Channel
    ) -> tuple[DynamicActorBatch, list[DynamicRolloutResult]]:
        """Receive this data-parallel rank's groups for one step, balance them
        once, and keep real-length rows.

        Unlike get_batch, which receives one rollout result, this receives
        all of the step's groups and returns them as a list.
        """
        results = receive_step_groups(
            channel,
            self._get_num_rollout_results_per_dp(),
            receive_fn=lambda: self._receive_rollout_result(channel),
            dp_group=(None if channel.is_local else torch.distributed.group.WORLD),
            dp_rank=(None if channel.is_local else torch.distributed.get_rank()),
            dp_balance_mode=("group" if self.enable_dp_load_balance else "none"),
            timer_ctx=self.worker_timer,
        )
        batch = DynamicRolloutResult.merge_batches(
            [result.to_actor_batch() for result in results],
            self.cfg.algorithm.group_size,
        )
        return batch, results

    @staticmethod
    def _split_to_micro_batch(
        batch: DynamicActorBatch,
        enable_dynamic_batch_size: bool,
        *,
        max_tokens_per_mbs: Optional[int] = None,
        split_num: int,
    ):
        iterator, _, count, indices = split_ragged_microbatches(
            batch,
            enable_dynamic_batch_size=enable_dynamic_batch_size,
            max_tokens_per_mbs=max_tokens_per_mbs,
            split_num=split_num,
        )
        return iterator, count, indices

    def _collate_multi_modal_inputs(
        self,
        mm_list: Optional[list[Optional[dict[str, Any]]]],
        *,
        lengths: list[int],
        width: Optional[int],
        device: torch.device | str,
    ) -> dict[str, torch.Tensor]:
        """Collate per-row multimodal tensors for packed or padded FSDP forward.

        Rows with ``None`` (text-only or DP-padded rows) contribute no vision
        tensors and zero-filled ``mm_token_type_ids`` aligned with ``input_ids``.
        """
        if not mm_list:
            return {}
        assert len(mm_list) == len(lengths), (
            f"multi_modal_inputs length ({len(mm_list)}) must match "
            f"input_ids batch size ({len(lengths)})"
        )
        if not any(inputs is not None for inputs in mm_list):
            return {}

        collated = collate_vision_tensors(mm_list, device)
        if self._accepts_mm_token_type_ids() and any(
            inputs is not None and "mm_token_type_ids" in inputs for inputs in mm_list
        ):
            type_rows: list[torch.Tensor] = []
            for inputs, seq_len in zip(mm_list, lengths):
                if inputs is not None and "mm_token_type_ids" in inputs:
                    row = (
                        inputs["mm_token_type_ids"]
                        .reshape(-1)
                        .to(device=device, dtype=torch.long)
                    )
                    if row.numel() != seq_len:
                        raise ValueError(
                            "mm_token_type_ids length must match input_ids "
                            f"length, got {row.numel()} vs {seq_len}."
                        )
                else:
                    row = torch.zeros(seq_len, dtype=torch.long, device=device)
                type_rows.append(row)
            if self.enable_dynamic_batch_size:
                collated["mm_token_type_ids"] = torch.cat(type_rows, dim=0).unsqueeze(0)
            else:
                assert width is not None
                collated["mm_token_type_ids"] = batch_pad_to_fixed_len(
                    type_rows, width, 0
                )
        return collated

    def _unwrap_hf_model(self) -> Any:
        """Return the underlying HuggingFace module across FSDP1 and FSDP2."""
        return getattr(self.model, "module", self.model)

    def _get_rope_index_fn(self) -> Optional[Any]:
        """Return the model's ``get_rope_index`` callable when present."""
        base = self._unwrap_hf_model()
        rope_owner = getattr(base, "model", base)
        fn = getattr(rope_owner, "get_rope_index", None)
        return fn if callable(fn) else None

    @staticmethod
    def _callable_accepts_param(fn: Any, name: str) -> bool:
        if not callable(fn):
            return False
        try:
            return name in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False

    def _accepts_mm_token_type_ids(self) -> bool:
        """Return True when the model's M-RoPE / forward contract uses ``mm_token_type_ids``."""
        get_rope_index = self._get_rope_index_fn()
        if get_rope_index is not None:
            return self._callable_accepts_param(get_rope_index, "mm_token_type_ids")
        base = self._unwrap_hf_model()
        return self._callable_accepts_param(
            getattr(base, "forward", None), "mm_token_type_ids"
        )

    def _dummy_visual_modalities(
        self,
        mm_list: Optional[list[Optional[dict[str, Any]]]],
        device: torch.device | str,
    ) -> tuple[str, ...]:
        """Return dummy visual modalities needed so FSDP visual collectives match across DP ranks."""
        if (
            not torch.distributed.is_initialized()
            or torch.distributed.get_world_size() <= 1
        ):
            return ()
        base = self._unwrap_hf_model()
        if not (
            hasattr(base, "visual") or hasattr(getattr(base, "model", None), "visual")
        ):
            return ()
        local_has_image = int(
            bool(mm_list)
            and any(
                inputs is not None and "pixel_values" in inputs for inputs in mm_list
            )
        )
        local_has_video = int(
            bool(mm_list)
            and any(
                inputs is not None and "pixel_values_videos" in inputs
                for inputs in mm_list
            )
        )
        local_calls = local_has_image + local_has_video
        max_calls = torch.tensor(local_calls, dtype=torch.int32, device=device)
        torch.distributed.all_reduce(
            max_calls,
            op=torch.distributed.ReduceOp.MAX,
            group=torch.distributed.group.WORLD,
        )
        target_calls = int(max_calls.item())
        if target_calls == 0 or local_calls >= target_calls:
            return ()
        if target_calls == 1:
            return ("image",)
        missing: list[str] = []
        if not local_has_image:
            missing.append("image")
        if not local_has_video:
            missing.append("video")
        return tuple(missing)

    def _build_dummy_visual_row(
        self,
        modalities: tuple[str, ...] = ("image",),
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Build one minimal CPU visual row so FSDP visual collectives match."""
        base = self._unwrap_hf_model()
        config = getattr(base, "config", None)
        vcfg = getattr(config, "vision_config", None)
        if (
            vcfg is None
            or not hasattr(vcfg, "spatial_merge_size")
            or not hasattr(vcfg, "patch_size")
        ):
            raise RuntimeError(
                "Cannot synthesize a dummy visual row for FSDP collective alignment: "
                "model config lacks Qwen-VL vision_config patch parameters."
            )
        merge = int(vcfg.spatial_merge_size)
        patch_size = int(vcfg.patch_size)
        t_patch = int(getattr(vcfg, "temporal_patch_size", 2))
        in_ch = int(getattr(vcfg, "in_channels", getattr(vcfg, "in_chans", 3)))
        num_patches = merge * merge
        patch_dim = in_ch * t_patch * patch_size * patch_size
        vision_start_id = getattr(config, "vision_start_token_id", None)
        has_vision_start = isinstance(vision_start_id, int) and not isinstance(
            vision_start_id, bool
        )

        token_ids: list[int] = []
        mm_types: list[int] = []
        dummy_mm: dict[str, torch.Tensor] = {}
        for modality in modalities:
            if modality == "image":
                token_attr = "image_token_id"
                pix_key, grid_key, type_id = "pixel_values", "image_grid_thw", 1
            elif modality == "video":
                token_attr = "video_token_id"
                pix_key, grid_key, type_id = "pixel_values_videos", "video_grid_thw", 2
            else:
                raise ValueError(f"Unsupported dummy visual modality: {modality!r}")
            media_token_id = getattr(config, token_attr, None)
            if not isinstance(media_token_id, int) or isinstance(media_token_id, bool):
                raise RuntimeError(
                    "Cannot synthesize a dummy visual row for FSDP collective alignment: "
                    f"model config lacks integer {token_attr}."
                )
            if has_vision_start:
                token_ids.append(vision_start_id)
                mm_types.append(0)
            token_ids.append(media_token_id)
            mm_types.append(type_id)
            dummy_mm[pix_key] = torch.zeros(
                (num_patches, patch_dim), dtype=torch.float32
            )
            dummy_mm[grid_key] = torch.tensor([[1, merge, merge]], dtype=torch.long)

        if self._accepts_mm_token_type_ids():
            dummy_mm["mm_token_type_ids"] = torch.tensor(mm_types, dtype=torch.long)
        dummy_ids = torch.tensor(token_ids, dtype=torch.long)
        dummy_pos = torch.arange(len(token_ids), dtype=torch.long)
        return dummy_ids, dummy_pos, dummy_mm

    def _get_dummy_visual_row(
        self,
        device: torch.device | str,
        modalities: tuple[str, ...] = ("image",),
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Return a cached minimal visual row moved to ``device``."""
        cache = self._dummy_visual_rows
        if cache is None:
            cache = {}
            self._dummy_visual_rows = cache
        cached = cache.get(modalities)
        if cached is None:
            cached = self._build_dummy_visual_row(modalities)
            cache[modalities] = cached
        ids, pos, mm = cached
        return (
            ids.to(device),
            pos.to(device),
            {key: value.to(device) for key, value in mm.items()},
        )

    def _resolve_multimodal_position_ids(
        self,
        *,
        rows: list[torch.Tensor],
        positions: list[torch.Tensor],
        mm_list: Optional[list[Optional[dict[str, Any]]]],
        position_ids: torch.Tensor,
        multi_modal_inputs: dict[str, torch.Tensor],
        device: torch.device | str,
    ) -> Optional[torch.Tensor]:
        """Resolve M-RoPE ``position_ids`` for multimodal batches.

        Qwen2.5-VL / Qwen3-VL / Qwen3.5 skip ``compute_3d_position_ids`` when
        2D ``position_ids`` is passed explicitly. In padded mode, returning
        ``None`` lets the model compute exact 3D M-RoPE from ``image_grid_thw``
        (and ``mm_token_type_ids`` on ``transformers`` 5.x). In packed mode
        (``enable_dynamic_batch_size``), stack packed 1D ``text_position_ids``
        ahead of per-row 3D M-RoPE indices as shape ``(4, 1, total_len)`` so
        FlashAttention sequence boundaries and spatial-temporal M-RoPE both stay
        exact.
        """
        if not multi_modal_inputs or (
            "image_grid_thw" not in multi_modal_inputs
            and "video_grid_thw" not in multi_modal_inputs
        ):
            return position_ids
        get_rope_index = self._get_rope_index_fn()
        if get_rope_index is None:
            return position_ids
        rope_params = inspect.signature(get_rope_index).parameters
        has_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in rope_params.values()
        )
        accepts_mm_types = "mm_token_type_ids" in rope_params
        if accepts_mm_types and mm_list is not None:
            for row_mm in mm_list:
                if (
                    row_mm is not None
                    and ("image_grid_thw" in row_mm or "video_grid_thw" in row_mm)
                    and "mm_token_type_ids" not in row_mm
                ):
                    raise ValueError(
                        "Multimodal row carries image/video grid metadata without "
                        "mm_token_type_ids required by get_rope_index()."
                    )
        if not self.enable_dynamic_batch_size:
            return None

        assert mm_list is not None
        rope_chunks: list[torch.Tensor] = []
        for row_ids, row_pos, row_mm in zip(rows, positions, mm_list):
            if row_mm is not None and (
                "image_grid_thw" in row_mm or "video_grid_thw" in row_mm
            ):
                rope_kwargs = {
                    key: row_mm[key].to(device)
                    for key in (
                        "image_grid_thw",
                        "video_grid_thw",
                        "second_per_grid_ts",
                    )
                    if key in row_mm and (has_var_kw or key in rope_params)
                }
                if accepts_mm_types:
                    rope_kwargs["mm_token_type_ids"] = (
                        row_mm["mm_token_type_ids"]
                        .reshape(1, -1)
                        .to(device=device, dtype=torch.long)
                    )
                row_rope, _ = get_rope_index(row_ids.unsqueeze(0), **rope_kwargs)
                rope_chunks.append(row_rope.to(device=device, dtype=torch.long))
            else:
                rope_chunks.append(row_pos.view(1, 1, -1).expand(3, 1, -1))
        return torch.cat(
            [position_ids.unsqueeze(0), torch.cat(rope_chunks, dim=-1)], dim=0
        )

    def forward_batch(
        self,
        m_batch: DynamicActorBatch,
        calculate_entropy: bool = False,
        *,
        collect_heads: bool = False,
    ) -> (
        TokenRows
        | tuple[TokenRows, TokenRows]
        | tuple[TokenRows, Optional[list[torch.Tensor]]]
        | tuple[TokenRows, TokenRows, Optional[list[torch.Tensor]]]
    ):
        """Return probabilities and optional entropy aligned with each token row."""
        device = self.torch_platform.current_device()
        rows = [row.to(device) for row in m_batch["input_ids"]]
        positions = [row.to(device) for row in m_batch["position_ids"]]
        lengths = list(map(len, rows))
        idx_starts, idx_ends = [0] * len(rows), lengths
        raw_mm_list = m_batch.get("multi_modal_inputs")
        dummy_modalities = self._dummy_visual_modalities(raw_mm_list, device)
        dummy_len = 0
        if dummy_modalities:
            dummy_ids, dummy_pos, dummy_mm = self._get_dummy_visual_row(
                device, dummy_modalities
            )
            dummy_len = len(dummy_ids)
            model_rows = [*rows, dummy_ids]
            model_positions = [*positions, dummy_pos]
            model_mm_list: Optional[list[Optional[dict[str, Any]]]] = [
                *(raw_mm_list if raw_mm_list is not None else [None] * len(rows)),
                dummy_mm,
            ]
        else:
            model_rows = rows
            model_positions = positions
            model_mm_list = raw_mm_list
        model_lengths = list(map(len, model_rows))
        model_idx_starts, model_idx_ends = [0] * len(model_rows), model_lengths
        if self.enable_dynamic_batch_size:
            input_ids, position_ids, attention_mask = pack_fsdp_input(
                model_rows,
                model_positions,
                idx_starts=model_idx_starts,
                idx_ends=model_idx_ends,
                max_seq_len_pack=self.max_tokens_per_mbs,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            width = None
        else:
            width = max(model_lengths)
            input_ids = batch_pad_to_fixed_len(
                model_rows, width, self.tokenizer.eos_token_id
            )
            position_ids = batch_pad_to_fixed_len(model_positions, width, 0)
            attention_mask = batch_pad_to_fixed_len(
                [torch.ones_like(row, dtype=torch.bool) for row in model_rows],
                width,
                0,
            )
        multi_modal_inputs = self._collate_multi_modal_inputs(
            model_mm_list,
            lengths=model_lengths,
            width=width,
            device=device,
        )
        model_position_ids = self._resolve_multimodal_position_ids(
            rows=model_rows,
            positions=model_positions,
            mm_list=model_mm_list,
            position_ids=position_ids,
            multi_modal_inputs=multi_modal_inputs,
            device=device,
        )
        if self._use_fp32_head:
            return self._forward_ma_batch_fp32_head(
                m_batch=m_batch,
                rows=rows,
                lengths=lengths,
                input_ids=input_ids,
                attention_mask=attention_mask,
                model_position_ids=model_position_ids,
                multi_modal_inputs=multi_modal_inputs,
                dummy_len=dummy_len,
                calculate_entropy=calculate_entropy,
                collect_heads=collect_heads,
                device=device,
            )
        with self.amp_context, self._activation_offload_context():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=model_position_ids,
                use_cache=False,
                **multi_modal_inputs,
            )
        logits = outputs.logits
        dummy_zero: Optional[torch.Tensor] = None
        if dummy_modalities:
            if self.enable_dynamic_batch_size:
                real_tokens = sum(lengths)
                dummy_logits = logits[:, real_tokens:, :]
                logits = logits[:, :real_tokens, :]
                input_ids = input_ids[:, :real_tokens]
            else:
                real_width = max(lengths)
                dummy_logits = logits[len(rows) :, :dummy_len, :]
                logits = logits[: len(rows), :real_width, :]
                input_ids = input_ids[: len(rows), :real_width]
            if torch.is_grad_enabled():
                dummy_zero = dummy_logits.sum() * 0.0
        logits = logits / self.cfg.algorithm.sampling_params.temperature
        if self.enable_dynamic_batch_size:
            probabilities = unpack_fsdp_logprobs(
                logits,
                input_ids,
                idx_starts=idx_starts,
                idx_ends=idx_ends,
                max_seq_len_unpack=None,
                eos_token_id=self.tokenizer.eos_token_id,
                compute_logprobs_fn=self.compute_logprobs,
            )
            logprobs = [torch.cat((row.new_zeros(1), row[1:])) for row in probabilities]
            if calculate_entropy:
                values = unpack_sequences(
                    compute_entropy_from_logits(logits),
                    idx_starts,
                    idx_ends,
                    None,
                    pad_val=0,
                )
                entropy = [torch.cat((row.new_zeros(1), row[:-1])) for row in values]
        else:
            values = self.compute_logprobs(logits[:, :-1, :], input_ids[:, 1:])
            logprobs = [
                torch.cat((row.new_zeros(1), row[: n - 1]))
                for row, n in zip(values, lengths)
            ]
            if calculate_entropy:
                values = compute_entropy_from_logits(logits[:, :-1, :])
                entropy = [
                    torch.cat((row.new_zeros(1), row[: n - 1]))
                    for row, n in zip(values, lengths)
                ]
        if dummy_zero is not None and logprobs:
            logprobs[0] = logprobs[0] + dummy_zero.to(dtype=logprobs[0].dtype)
        if collect_heads:
            train_head_rows = (
                gather_train_head_logprobs(
                    logits,
                    m_batch["response_mask"],
                    m_batch["rollout_topk_ids"],
                    lengths=lengths,
                    packed=self.enable_dynamic_batch_size,
                )
                if "rollout_topk_ids" in m_batch
                else None
            )
            return (
                (logprobs, entropy, train_head_rows)
                if calculate_entropy
                else (logprobs, train_head_rows)
            )
        return (logprobs, entropy) if calculate_entropy else logprobs

    def _forward_ma_batch_fp32_head(
        self,
        *,
        m_batch: DynamicActorBatch,
        rows: list[torch.Tensor],
        lengths: list[int],
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        model_position_ids: Optional[torch.Tensor],
        multi_modal_inputs: dict[str, torch.Tensor],
        dummy_len: int,
        calculate_entropy: bool,
        collect_heads: bool,
        device: torch.device | str,
    ) -> (
        TokenRows
        | tuple[TokenRows, TokenRows]
        | tuple[TokenRows, Optional[list[torch.Tensor]]]
        | tuple[TokenRows, TokenRows, Optional[list[torch.Tensor]]]
    ):
        """Run batched or packed ``MAFSDPActor.forward_batch`` with chunked FP32 head."""
        response_masks = m_batch.get("response_mask")
        topk_ids_list = (
            m_batch.get("rollout_topk_ids")
            if collect_heads and "rollout_topk_ids" in m_batch
            else None
        )
        if topk_ids_list is not None and len(topk_ids_list) != len(rows):
            raise ValueError(
                "Score centering row count mismatch: "
                f"lengths={len(rows)}, rollout_topk_ids={len(topk_ids_list)}."
            )

        row_specs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        row_head_ks: list[int] = []
        batch_idx_chunks: list[torch.Tensor] = []
        predict_pos_chunks: list[torch.Tensor] = []
        target_id_chunks: list[torch.Tensor] = []
        head_id_chunks: list[torch.Tensor] = []
        active_k: Optional[int] = None
        offset = 0

        for row_idx, (row_ids, length) in enumerate(zip(rows, lengths)):
            if response_masks is not None:
                resp_pos = (
                    response_masks[row_idx][:length]
                    .to(device=device, dtype=torch.bool)
                    .nonzero(as_tuple=False)
                    .flatten()
                )
            else:
                resp_pos = torch.arange(1, length, device=device, dtype=torch.long)
            valid = resp_pos > 0
            valid_pos = resp_pos[valid]
            row_specs.append((length, resp_pos, valid, valid_pos))

            if valid_pos.numel() > 0:
                if self.enable_dynamic_batch_size:
                    batch_idx_chunks.append(torch.zeros_like(valid_pos))
                    predict_pos_chunks.append(offset + valid_pos - 1)
                else:
                    batch_idx_chunks.append(torch.full_like(valid_pos, row_idx))
                    predict_pos_chunks.append(valid_pos - 1)
                target_id_chunks.append(row_ids[valid_pos].to(dtype=torch.long))

            if topk_ids_list is not None:
                head_ids_row = topk_ids_list[row_idx].to(
                    device=device, dtype=torch.long
                )
                if resp_pos.numel() == 0:
                    if head_ids_row.ndim not in (1, 2) or head_ids_row.shape[0] != 0:
                        raise ValueError(
                            f"Score centering rollout_topk_ids shape mismatch on row {row_idx}: "
                            f"got {tuple(head_ids_row.shape)}, expected (0, K)."
                        )
                    row_k = int(head_ids_row.shape[-1]) if head_ids_row.ndim == 2 else 0
                else:
                    if (
                        head_ids_row.ndim != 2
                        or head_ids_row.shape[0] != resp_pos.numel()
                    ):
                        raise ValueError(
                            f"Score centering rollout_topk_ids shape mismatch on row {row_idx}: "
                            f"got {tuple(head_ids_row.shape)}, expected ({resp_pos.numel()}, K)."
                        )
                    row_k = int(head_ids_row.shape[-1])
                row_head_ks.append(row_k)
                if valid_pos.numel() > 0:
                    if active_k is not None and row_k != active_k:
                        raise ValueError(
                            "Score centering rollout_topk_ids K mismatch across rows: "
                            f"expected {active_k}, got {row_k} on row {row_idx}."
                        )
                    active_k = row_k
                    head_id_chunks.append(head_ids_row[valid])

            offset += length

        if batch_idx_chunks:
            batch_indices = torch.cat(batch_idx_chunks)
            predict_positions = torch.cat(predict_pos_chunks)
            target_ids = torch.cat(target_id_chunks)
            combined_head_ids = (
                torch.cat(head_id_chunks, dim=0) if head_id_chunks else None
            )
        else:
            empty = torch.empty((0,), device=device, dtype=torch.long)
            batch_indices = predict_positions = target_ids = empty
            combined_head_ids = None

        dummy_hidden_slice: Optional[tuple[slice, slice]] = None
        if dummy_len > 0:
            if self.enable_dynamic_batch_size:
                real_tokens = sum(lengths)
                dummy_hidden_slice = (
                    slice(None),
                    slice(real_tokens, real_tokens + dummy_len),
                )
            else:
                dummy_hidden_slice = (slice(len(rows), None), slice(0, dummy_len))

        model_inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": model_position_ids,
            "use_cache": False,
            **multi_modal_inputs,
        }
        sel_lp, sel_ent, sel_heads = forward_chunked_fp32_head(
            self.model,
            model_inputs,
            batch_indices=batch_indices,
            predict_positions=predict_positions,
            target_ids=target_ids,
            temperature=float(self.cfg.algorithm.sampling_params.temperature),
            amp_context=self.amp_context,
            activation_offload_context=self._activation_offload_context(),
            calculate_entropy=calculate_entropy,
            head_ids=combined_head_ids,
            dummy_hidden_slice=dummy_hidden_slice,
        )

        logprobs: TokenRows = []
        entropy: TokenRows = []
        train_head_rows: Optional[list[torch.Tensor]] = (
            [] if topk_ids_list is not None else None
        )
        cursor = 0
        for row_idx, (length, resp_pos, valid, valid_pos) in enumerate(row_specs):
            n_valid = int(valid_pos.numel())
            row_lp = sel_lp.new_zeros(length, dtype=torch.float32)
            if n_valid > 0:
                row_lp[valid_pos] = sel_lp[cursor : cursor + n_valid]
            logprobs.append(row_lp)

            if calculate_entropy:
                assert sel_ent is not None
                row_ent = sel_ent.new_zeros(length, dtype=torch.float32)
                if n_valid > 0:
                    row_ent[valid_pos] = sel_ent[cursor : cursor + n_valid]
                entropy.append(row_ent)

            if train_head_rows is not None:
                row_k = row_head_ks[row_idx]
                if resp_pos.numel() == 0 or n_valid == 0:
                    train_head_rows.append(
                        sel_lp.new_zeros((resp_pos.numel(), row_k), dtype=torch.float32)
                    )
                else:
                    assert sel_heads is not None
                    row_slice = sel_heads[cursor : cursor + n_valid]
                    if bool(valid.all()):
                        train_head_rows.append(row_slice)
                    else:
                        row_head = sel_heads.new_zeros(
                            (resp_pos.numel(), row_k), dtype=torch.float32
                        )
                        row_head[valid] = row_slice
                        train_head_rows.append(row_head)

            cursor += n_valid

        if batch_indices.numel() == 0 and sel_lp.requires_grad and logprobs:
            logprobs[0] = logprobs[0] + sel_lp.sum()

        if collect_heads:
            return (
                (logprobs, entropy, train_head_rows)
                if calculate_entropy
                else (logprobs, train_head_rows)
            )
        return (logprobs, entropy) if calculate_entropy else logprobs

    def inference_step(
        self,
        batch: DynamicActorBatch,
        compute_ref_logprobs: bool,
    ) -> tuple[TokenRows, Optional[TokenRows]]:
        """Return detached CPU probability rows in the input sequence order."""
        count = len(batch["input_ids"])
        # A DP peer can need more forward calls than this rank has real rows.
        batch = pad_actor_batch_rows(
            batch,
            1,
            torch.distributed.group.WORLD,
            self.torch_platform.current_device(),
        )
        size = self.cfg.algorithm.logprob_forward_micro_batch_size
        split_num = max(1, (len(batch["input_ids"]) + size - 1) // size)
        micro_batches_iter, _, dbs_indices = self._split_to_micro_batch(
            batch,
            self.enable_dynamic_batch_size,
            max_tokens_per_mbs=self.max_tokens_per_mbs,
            split_num=split_num,
        )
        micro_batches = list(micro_batches_iter)

        def forward_rows() -> TokenRows:
            rows = []
            for micro in micro_batches:
                rows.extend(row.detach().cpu() for row in self.forward_batch(micro))
            return restore_ragged_order(rows, dbs_indices)[:count]

        recomputed_logprobs = forward_rows()
        ref_logprobs = None
        if compute_ref_logprobs:
            with cpu_weight_swap(self, self.ref_policy_state_dict, is_fsdp=True):
                ref_logprobs = forward_rows()
        return recomputed_logprobs, ref_logprobs

    def run_inference(
        self,
        input_channel: Channel,
        output_channel: Channel,
        compute_ref_logprobs: bool,
    ):
        """Compute real-length probabilities and retain the balanced group order."""
        batch, results = self.get_step_batch(input_channel)
        self._load_weight_and_optimizer()
        self.model.eval()
        with self.worker_timer(), torch.no_grad():
            probabilities, reference = self.inference_step(batch, compute_ref_logprobs)
        offset = 0
        for result in results:
            end = offset + result.num_sequence
            result.recomputed_logprobs = probabilities[offset:end]
            if reference is not None:
                result.ref_logprobs = reference[offset:end]
            output_channel.put(result)
            offset = end

    def get_response_loss_mask(
        self, m_batch: DynamicActorBatch | dict[str, torch.Tensor]
    ) -> torch.Tensor | TokenRows:
        """Return the full response mask used by dynamic multi-agent rollouts."""
        return m_batch["response_mask"]

    def forward_backward_batch(
        self,
        idx: int,
        m_batch: DynamicActorBatch,
        micro_batch_cnt: int,
        *,
        loss_ctx: Optional[MicrobatchLossContext] = None,
    ) -> dict[str, torch.Tensor]:
        """Run one dynamic-rollout micro-batch with trajectory loss scaling."""
        backward_ctx = self.before_micro_batch(
            self.model,
            is_last_micro_batch=(idx + 1) == micro_batch_cnt,
        )
        device = self.torch_platform.current_device()
        train_head_rows: Optional[list[torch.Tensor]] = None
        if self._score_centering:
            logprobs, entropy, train_head_rows = self.forward_batch(
                m_batch, True, collect_heads=True
            )
        else:
            logprobs, entropy = self.forward_batch(m_batch, True)
        width = (
            max((len(row) for row in logprobs), default=0)
            if self._use_fp32_head
            else self.cfg.actor.model.encoder_seq_length
        )
        outputs = DynamicRolloutResult.materialize_actor_batch(
            {"logprobs": logprobs, "entropy": entropy},
            width,
            0,
            device,
        )
        logprobs, entropy = outputs["logprobs"], outputs["entropy"]
        raw_topk_logprobs = m_batch.get("rollout_topk_logprobs")
        m_batch = DynamicRolloutResult.materialize_actor_batch(
            {
                key: value
                for key, value in m_batch.items()
                if key
                in (
                    "recomputed_logprobs",
                    "rollout_logprobs",
                    "ref_logprobs",
                    "advantages",
                    "loss_scales",
                    "response_mask",
                )
            },
            width,
            0,
            device,
        )
        # batch for backward
        old_logprobs = m_batch.get("recomputed_logprobs")
        if old_logprobs is None:
            old_logprobs = (
                m_batch.get("rollout_logprobs")
                if self._is_reinforce_loss(self.cfg.algorithm)
                else m_batch["rollout_logprobs"]
            )
        advantages = m_batch["advantages"] * m_batch["loss_scales"]
        ref_logprobs = None
        if "ref_logprobs" in m_batch:
            ref_logprobs = m_batch["ref_logprobs"]

        loss_mask = self.get_response_loss_mask(m_batch)
        loss_agg_func = (
            loss_ctx.agg_func if loss_ctx is not None else self.loss_agg_func
        )

        extra_loss_kwargs: dict[str, Any] = {}
        if self._score_centering:
            extra_loss_kwargs.update(
                build_score_centering_kwargs(
                    logprobs,
                    loss_mask,
                    train_head_rows,
                    raw_topk_logprobs,
                    device=device,
                )
            )

        loss, mbs_metrics_data = policy_loss(
            **build_policy_loss_kwargs(
                task_type=self.task_type,
                algorithm_cfg=self.cfg.algorithm,
                loss_agg_func=loss_agg_func,
                logprobs=logprobs,
                old_logprobs=old_logprobs,
                advantages=advantages,
                loss_mask=loss_mask,
                ref_logprobs=ref_logprobs,
                rollout_logprobs=m_batch.get("rollout_logprobs"),
                **extra_loss_kwargs,
            )
        )

        entropy_loss = torch.tensor(0.0, device=loss.device)
        if self.calculate_entropy:
            entropy_loss = loss_agg_func(entropy, loss_mask)
            if self.calculate_entropy_loss:
                loss = loss - self.cfg.algorithm.entropy_bonus * entropy_loss

        kl_loss = torch.tensor(0.0, device=loss.device)
        if self.kl_beta > 0 and ref_logprobs is not None:
            kld = kl_penalty(logprobs, ref_logprobs, self.kl_penalty_type)
            kl_loss = loss_agg_func(kld * m_batch["loss_scales"], loss_mask)
            loss = loss + kl_loss * self.kl_beta

        mbs_metrics_data.update(
            {
                "actor/entropy_loss": entropy_loss.detach(),
                "actor/kl_loss": kl_loss.detach(),
            }
        )
        return self._scale_and_backward_microbatch(
            loss=loss,
            mbs_metrics_data=mbs_metrics_data,
            loss_mask=loss_mask,
            loss_ctx=loss_ctx,
            backward_ctx=backward_ctx,
            m_batch=m_batch,
        )

    def _compute_extra_rollout_metrics(
        self,
        batch: DynamicActorBatch,
        metrics_group: torch.distributed.ProcessGroup,
    ) -> dict[str, float]:
        """Aggregate optional agent-emitted ``extra:*`` scalar rollout metrics across DP ranks."""
        reduce_device: torch.device | str = self.torch_platform.current_device()
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_backend(metrics_group) == "gloo"
        ):
            reduce_device = "cpu"

        extra_metrics: dict[str, float] = {}
        for extra_key, metric_key in (
            ("extra:episode_success", "episode_success"),
            ("extra:progress_score", "progress_score"),
            ("extra:gen_tokens", "gen_tokens"),
            ("extra:query_turns", "query_turns"),
            ("extra:format_errors", "format_errors"),
            ("extra:is_robodojo", "robodojo_ratio"),
        ):
            if extra_key in batch:
                vals = batch[extra_key].to(device=reduce_device, dtype=torch.float64)
                stat = torch.tensor(
                    [float(vals.sum().item()), float(vals.numel())],
                    dtype=torch.float64,
                    device=reduce_device,
                )
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(
                        stat,
                        op=torch.distributed.ReduceOp.SUM,
                        group=metrics_group,
                    )
                if stat[1].item() > 0:
                    extra_metrics[metric_key] = float(stat[0].item() / stat[1].item())

        if "extra:is_robodojo" in batch:
            rd_mask = (
                batch["extra:is_robodojo"].reshape(-1).to(device=reduce_device) > 0.5
            )
            lib_mask = ~rd_mask
            succ_t = (
                batch["extra:episode_success"]
                .reshape(-1)
                .to(device=reduce_device, dtype=torch.float64)
                if "extra:episode_success" in batch
                else None
            )
            tok_t = (
                batch["extra:gen_tokens"]
                .reshape(-1)
                .to(device=reduce_device, dtype=torch.float64)
                if "extra:gen_tokens" in batch
                else None
            )
            prog_t = (
                batch["extra:progress_score"]
                .reshape(-1)
                .to(device=reduce_device, dtype=torch.float64)
                if "extra:progress_score" in batch
                else None
            )
            emb_stats = torch.tensor(
                [
                    float(rd_mask.sum().item()),
                    float(succ_t[rd_mask].sum().item()) if succ_t is not None else 0.0,
                    float(tok_t[rd_mask].sum().item()) if tok_t is not None else 0.0,
                    float(prog_t[rd_mask].sum().item()) if prog_t is not None else 0.0,
                    float(lib_mask.sum().item()),
                    float(succ_t[lib_mask].sum().item()) if succ_t is not None else 0.0,
                    float(tok_t[lib_mask].sum().item()) if tok_t is not None else 0.0,
                ],
                dtype=torch.float64,
                device=reduce_device,
            )
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(
                    emb_stats,
                    op=torch.distributed.ReduceOp.SUM,
                    group=metrics_group,
                )
            rd_n, rd_succ, rd_tok, rd_prog, lib_n, lib_succ, lib_tok = (
                emb_stats.tolist()
            )
            extra_metrics["robodojo/traj_count"] = float(rd_n)
            extra_metrics["libero/traj_count"] = float(lib_n)
            if rd_n > 0:
                if succ_t is not None:
                    extra_metrics["robodojo/episode_success"] = float(rd_succ / rd_n)
                if tok_t is not None:
                    extra_metrics["robodojo/gen_tokens"] = float(rd_tok / rd_n)
                if prog_t is not None:
                    extra_metrics["robodojo/progress_score"] = float(rd_prog / rd_n)
            if lib_n > 0:
                if succ_t is not None:
                    extra_metrics["libero/episode_success"] = float(lib_succ / lib_n)
                if tok_t is not None:
                    extra_metrics["libero/gen_tokens"] = float(lib_tok / lib_n)

        return extra_metrics

    def run_training(
        self,
        input_channel: Channel,
        do_offload: bool = False,
        version: Optional[int] = None,
        payload_channels: Optional[list[Channel]] = None,
    ) -> tuple[dict, list]:
        assert not do_offload, (
            "do_offload argument of run_inference/run_training is not supported in FSDP for now"
        )

        self._payload_channels = payload_channels
        try:
            global_batch, rollout_results = self.get_step_batch(input_channel)
        finally:
            self._payload_channels = None
        if not self._is_reinforce_loss(self.cfg.algorithm):
            assert (
                "recomputed_logprobs" in global_batch
                or "rollout_logprobs" in global_batch
            )

        metrics_group = self.get_rollout_metrics_group(global_batch)
        extra_rollout_metrics = (
            self._compute_extra_rollout_metrics(global_batch, metrics_group)
            if metrics_group is not None
            else None
        )
        flops_calculator = (
            self.flops_calculator
            if self.cfg.actor.get("calculate_flops", False)
            else None
        )
        global_batch, rollout_metrics = prepare_actor_step_batch(
            global_batch,
            algorithm_cfg=self.cfg.algorithm,
            task_type=self.task_type,
            device=self.torch_platform.current_device(),
            dp_group=torch.distributed.group.WORLD,
            dp_world_size=torch.distributed.get_world_size(),
            rollout_batch_size=self.cfg.data.rollout_batch_size,
            sequence_length=self.cfg.actor.model.encoder_seq_length,
            kl_beta=self.reinpp_kl_beta,
            kl_penalty_type=self.kl_penalty_type,
            loss_scale_fns=self.loss_scale_fns,
            pack_traj=self.pack_traj,
            dp_balance_mode="none",
            compute_metrics=(metrics_group is not None),
            metrics_group=metrics_group,
            flops_calculator=flops_calculator,
            rollout_results=rollout_results,
            version=version,
            timer_ctx=self.worker_timer,
        )
        if extra_rollout_metrics:
            if rollout_metrics is None:
                rollout_metrics = {}
            rollout_metrics.update(extra_rollout_metrics)
        del rollout_results

        self._load_weight_and_optimizer()

        global_batch = pad_actor_batch_rows(
            global_batch,
            self.cfg.algorithm.n_minibatches * self.cfg.actor.micro_batch_size,
            torch.distributed.group.WORLD,
            self.torch_platform.current_device(),
        )

        mini_batches = get_iterator_k_split(
            global_batch,
            num_splits=self.cfg.algorithm.n_minibatches,
            shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
            shuffle_seed=self.cfg.actor.seed,
        )

        self.model.train()
        training_metrics_list = []
        with self.worker_timer("run_training"):
            for mini_batch in mini_batches:
                if not mini_batch["input_ids"]:
                    continue
                mean_metric_dict = self.training_step(batch=mini_batch)
                training_metrics_list.append(mean_metric_dict)

            if not self.lr_sched_sync_with_optim:
                self.lr_scheduler.step()

        return rollout_metrics, training_metrics_list

    # Advantages and returns (kept in Stage 1 for direct unit-test compatibility;
    # run_training delegates to prepare_actor_step_batch).
    def compute_advantages_and_returns(
        self, batch: DynamicActorBatch
    ) -> DynamicActorBatch:
        """Compute the advantages and returns.

        Args:
            batch: Real-length token rows and per-sequence metadata.
        """
        with self.worker_timer():
            if batch.get("advantages", None) is None:
                advantages, returns = calculate_adv_and_returns(
                    **build_dynamic_advantage_kwargs(
                        batch,
                        self.cfg.algorithm,
                        task_type=self.task_type,
                        device=self.torch_platform.current_device(),
                        kl_beta=self.reinpp_kl_beta,
                        kl_penalty_type=self.kl_penalty_type,
                        sequence_length=self.cfg.actor.model.encoder_seq_length,
                    )
                )
                batch["advantages"] = [row.detach().cpu() for row in advantages]
                if returns is not None:
                    batch["returns"] = [row.detach().cpu() for row in returns]

        return batch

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

import asyncio
import json
import os
import time
import typing
from contextlib import contextmanager
from dataclasses import dataclass

from omegaconf import DictConfig

from rlinf.config import (
    AGENTIC_SESSION_TASK_TYPES,
    EMBODIED_SESSION_TASK_TYPES,
)
from rlinf.data.schema.reasoning_requests import SeqGroupInfo
from rlinf.scheduler.worker.worker import Worker
from rlinf.utils.logging import get_logger
from rlinf.utils.placement import (
    ModelParallelComponentPlacement,
    RolloutSyncMode,
)
from rlinf.utils.precision import torch_dtype_from_precision

if typing.TYPE_CHECKING:
    import torch
    from vllm.outputs import RequestOutput

    from rlinf.workers.rollout.session_server.agentic_adapter import (
        AgenticSessionAdapter,
        AgenticSessionBackend,
    )
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker
    from rlinf.workers.rollout.vllm.server_worker import VLLMServerWorker


COLOR_END = "\033[0m"


def green(text: str):
    return f"\033[32m{text}\033[0m"


@contextmanager
def sharp_cover(header_text: str, prelen: int = 30, color="\033[32m"):
    len(header_text)
    print("#" * prelen + f" {color}>>> {header_text}{COLOR_END} " + "#" * prelen)

    try:
        yield
    finally:
        print("#" * prelen + f" {color}>>> {header_text}{COLOR_END} " + "#" * prelen)


def print_vllm_outputs(outputs: list["RequestOutput"]):
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        generated_ids = output.outputs[0].token_ids
        print(
            f"{green('Prompt')}         : {prompt!r}",
            f"{green('Generated text')} : {generated_text!r}",
            f"{green('Generated ids')}  : {generated_ids}",
            sep="\n",
        )


def print_multi_outputs(resps_all: list[list["RequestOutput"]]):
    for i, resps in enumerate(resps_all):
        with sharp_cover(f"vllm dp {i}"):
            print_vllm_outputs(resps)


def print_sglang_outputs(prompts, outputs: list[dict], tokenizer):
    output_ids = [output["output_ids"] for output in outputs]
    output_texts = tokenizer.batch_decode(output_ids)
    for p, t, ids in zip(prompts, output_texts, output_ids):
        print(
            f"{green('Prompt')}         : {p!r}",
            f"{green('Generated text')} : {t!r}",
            f"{green('Generated ids')}  : {ids}",
            sep="\n",
        )


def print_multi_sglang_outputs(prompts, outputs: list[list[dict]], tokenizer):
    for i, resps in enumerate(outputs):
        with sharp_cover(f"sglang dp {i}"):
            print_sglang_outputs(prompts, resps, tokenizer)


class RankMapper:
    @staticmethod
    def get_rollout_instance_to_actor_rank_map(
        placement: ModelParallelComponentPlacement,
    ) -> dict[int, int]:
        """Assign one actor to each disaggregated rollout model instance.

        A server receives full weights for all of its TP and PP ranks, so it
        counts as one logical receiver.
        """
        rank_map = DisaggRankMapper.get_rollout_rank_to_actor_rank_map(
            actor_world_size=placement.actor_world_size,
            rollout_tp_size=1,
            rollout_world_size=placement.rollout_num_model_instances,
        )
        return {instance: actor for (instance, _), actor in rank_map.items()}

    @classmethod
    def get_actor_rank_to_rollout_rank_map(
        cls,
        placement: ModelParallelComponentPlacement,
    ) -> dict[int, list[tuple[int, int]]]:
        return cls._get_rank_mapper(
            placement._rollout_sync_mode
        ).get_actor_rank_to_rollout_rank_map(
            placement.actor_tp_size,
            placement.actor_pp_size,
            placement.actor_world_size,
            placement.rollout_tp_size,
            placement.rollout_world_size,
        )

    @classmethod
    def get_rollout_rank_to_actor_rank_map(
        cls, placement: ModelParallelComponentPlacement
    ) -> dict[tuple[int, int], int]:
        return cls._get_rank_mapper(
            placement._rollout_sync_mode
        ).get_rollout_rank_to_actor_rank_map(
            placement.actor_tp_size,
            placement.actor_pp_size,
            placement.actor_world_size,
            placement.rollout_tp_size,
            placement.rollout_world_size,
        )

    @staticmethod
    def _get_rank_mapper(
        rollout_sync_mode: RolloutSyncMode,
    ):
        """
        Get the rank mapper class based on the mode.
        """
        if rollout_sync_mode == RolloutSyncMode.COLLOCATED:
            return CollocateRankMapper
        elif rollout_sync_mode == RolloutSyncMode.DISAGGREGATED:
            return DisaggRankMapper
        else:
            raise ValueError(f"Unsupported mode: {rollout_sync_mode}.")


class CollocateRankMapper(RankMapper):
    @classmethod
    def get_actor_rank_to_rollout_rank_map(
        cls,
        actor_tp_size: int,
        actor_pp_size: int,
        actor_world_size: int,
        rollout_tp_size: int,
        rollout_world_size: int,
    ) -> dict[int, tuple[int, int]]:
        """Map actor 1D rank to rollout transmission 2D rank."""
        return {
            actor_rank: (actor_rank // rollout_tp_size, actor_rank % rollout_tp_size)
            for actor_rank in range(actor_world_size)
        }

    @classmethod
    def get_rollout_rank_to_actor_rank_map(
        cls,
        actor_tp_size: int,
        actor_pp_size: int,
        actor_world_size: int,
        rollout_tp_size: int,
        rollout_world_size: int,
    ):
        """Inverse of get_actor_rank_to_rollout_rank_map."""
        rank_map = cls.get_actor_rank_to_rollout_rank_map(
            actor_tp_size,
            actor_pp_size,
            actor_world_size,
            rollout_tp_size,
            rollout_world_size,
        )
        return {v: k for k, v in rank_map.items()}


class DisaggRankMapper(RankMapper):
    """
    A mapper for disaggregated ranks.
    Used when actor and rollout components use different sets of GPUs.

    Unlike colocated mode, there is no constraint on actor_tp vs rollout_tp:
    each actor rank all-gathers across its TP group (producing the full
    weight) and slices for the target rollout tp rank.
    """

    @classmethod
    def get_actor_rank_to_rollout_rank_map(
        cls,
        actor_tp_size: int = 1,
        actor_pp_size: int = 1,
        actor_world_size: int = 1,
        rollout_tp_size: int = 1,
        rollout_world_size: int = 1,
        rollout_sp_degree: int = 1,
        rollout_dp_size: int = 1,
    ) -> dict[int, list[tuple[int, int]]]:
        """Map actor 1D rank to a list of rollout transmission 2D ranks
        ``(engine_id, rank_in_engine)``. Each receiver has exactly one sender.
        Each instance has ``rollout_dp_size * rollout_tp_size * rollout_sp_degree``
        model ranks. DP counts full replicas, not SRT attention-DP groups.
        """
        ranks_per_instance = rollout_dp_size * rollout_tp_size * rollout_sp_degree
        if (
            rollout_tp_size < 1
            or rollout_sp_degree < 1
            or rollout_dp_size < 1
            or rollout_world_size % ranks_per_instance
        ):
            raise ValueError(
                f"Expected positive rollout_tp_size={rollout_tp_size} and "
                f"rollout_sp_degree={rollout_sp_degree}, rollout_dp_size={rollout_dp_size}, with "
                f"rollout_world_size={rollout_world_size} divisible by "
                f"DP*TP*SP={ranks_per_instance}"
            )
        rank_map = {}
        for actor_rank in range(actor_world_size):
            targets = []
            if actor_world_size <= rollout_world_size:
                # Distribute rollout ranks among actor ranks.
                # When not evenly divisible, the first (remainder) actor ranks get one extra.
                base_targets = rollout_world_size // actor_world_size
                remainder = rollout_world_size % actor_world_size
                if actor_rank < remainder:
                    num_targets = base_targets + 1
                    start = actor_rank * (base_targets + 1)
                else:
                    num_targets = base_targets
                    start = (
                        remainder * (base_targets + 1)
                        + (actor_rank - remainder) * base_targets
                    )
                for i in range(num_targets):
                    rollout_rank = start + i
                    engine_id = rollout_rank // ranks_per_instance
                    rank_in_engine = rollout_rank % ranks_per_instance
                    targets.append((engine_id, rank_in_engine))
            elif actor_rank < rollout_world_size:
                # Each actor rank sends to one rollout rank.
                engine_id = actor_rank // ranks_per_instance
                rank_in_engine = actor_rank % ranks_per_instance
                targets.append((engine_id, rank_in_engine))
            # else: actor has more ranks than rollout, no target.
            rank_map[actor_rank] = targets
        return rank_map

    @classmethod
    def get_rollout_rank_to_actor_rank_map(
        cls,
        actor_tp_size: int = 1,
        actor_pp_size: int = 1,
        actor_world_size: int = 1,
        rollout_tp_size: int = 1,
        rollout_world_size: int = 1,
        rollout_sp_degree: int = 1,
        rollout_dp_size: int = 1,
    ) -> dict[tuple[int, int], int]:
        """Inverse of get_actor_rank_to_rollout_rank_map."""
        rank_map = cls.get_actor_rank_to_rollout_rank_map(
            actor_tp_size,
            actor_pp_size,
            actor_world_size,
            rollout_tp_size,
            rollout_world_size,
            rollout_sp_degree=rollout_sp_degree,
            rollout_dp_size=rollout_dp_size,
        )
        result_map = {}
        for actor_rank, rollout_2d_ranks in rank_map.items():
            for rollout_2d_rank in rollout_2d_ranks:
                result_map[rollout_2d_rank] = actor_rank
        return result_map


def instance_ids_to_entry_process_ranks(dst, placement):
    """Convert RankMapper output into worker send addresses.

    The scheduler child workers of model instance i register under
    ``[i * nnodes, tp_rank]``: their parent is the instance's entry process
    (node_rank == 0), the only process that issues ``init_rlinf_worker``. A
    raw instance id therefore matches the address-path first segment only
    while every instance sits on one node (entry rank == instance id);
    once an instance spans nodes the two diverge.

    Args:
        dst: RankMapper output for one actor rank - a ``(engine_id,
            rank_in_engine)`` tuple (collocated) or a list of such tuples
            (disaggregated).
        placement: The component placement providing
            ``rollout_model_instance_entry_process_rank``.

    Returns:
        The same structure with the first segment replaced by the model
        instance's entry process rank. RankMapper's own semantics are
        unchanged: its inverse map is used on the scheduler side as
        ``rollout_key = (model_instance_id, tp_rank)``, so the instance id
        and the address-path first segment must stay two concepts converted
        exactly here.
    """
    if isinstance(dst, tuple):
        engine_id, rank_in_engine = dst
        return (
            placement.rollout_model_instance_entry_process_rank(engine_id),
            rank_in_engine,
        )
    return [
        (
            placement.rollout_model_instance_entry_process_rank(engine_id),
            rank_in_engine,
        )
        for engine_id, rank_in_engine in dst
    ]


SUPPORTED_LLM_ROLLOUT_BACKENDS = ["vllm", "sglang"]
LLM_ROLLOUT_TASK_TYPES = (*AGENTIC_SESSION_TASK_TYPES, "reasoning_eval")
EMBODIED_ROLLOUT_TASK_TYPES = EMBODIED_SESSION_TASK_TYPES


class RolloutWeightSyncer(typing.Protocol):
    """Uniform actor-to-rollout weight synchronization contract."""

    def sync(
        self,
        state_dict: dict[str, "torch.Tensor"],
        *,
        version: int | None = None,
    ) -> None:
        """Synchronize one sharded actor state dict to the rollout group."""
        ...

    def close(self) -> None:
        """Release any persistent transport resources."""
        ...


class ChannelWeightSyncer:
    """Synchronize sharded FSDP weights over RLinf scheduler channels."""

    def __init__(
        self,
        send_hf_weights: typing.Callable[..., None],
        group_name: str,
        targets: list[tuple[int, int]],
        *,
        use_cuda_ipc: bool,
        sync_precision: int | str | None = None,
    ) -> None:
        self._send_hf_weights = send_hf_weights
        self._group_name = group_name
        self.targets = targets
        self._use_cuda_ipc = use_cuda_ipc
        self._dtype = (
            torch_dtype_from_precision(sync_precision)
            if sync_precision is not None
            else None
        )

    @classmethod
    def from_placement(
        cls,
        rollout: DictConfig,
        placement: ModelParallelComponentPlacement,
        *,
        rank: int,
        sync_precision: int | str | None,
        send_hf_weights: typing.Callable[..., None],
    ) -> "ChannelWeightSyncer":
        """Resolve RankMapper destination ranks and bind channel weight sync."""
        rank_map = RankMapper.get_actor_rank_to_rollout_rank_map(placement)
        raw_dst = instance_ids_to_entry_process_ranks(rank_map[rank], placement)
        targets = raw_dst if placement.is_disaggregated else [raw_dst]
        get_logger().info(f"Actor rank {rank} will send weights to {raw_dst}")
        return cls(
            send_hf_weights,
            rollout.group_name,
            targets,
            use_cuda_ipc=not placement.is_disaggregated,
            sync_precision=sync_precision,
        )

    def sync(
        self,
        state_dict: dict[str, "torch.Tensor"],
        *,
        version: int | None = None,
    ) -> None:
        del version
        self._send_hf_weights(
            state_dict,
            self._group_name,
            self.targets,
            use_cuda_ipc=self._use_cuda_ipc,
            dtype=self._dtype,
            rename_vlm_keys=True,
        )

    def close(self) -> None:
        """Native scheduler channels close with the owning worker."""


def create_rollout_weight_syncer(
    rollout: DictConfig,
    placement: ModelParallelComponentPlacement,
    *,
    rank: int,
    device: int,
    bucket_size: int,
    sync_precision: int | str | None,
    param_names: list[str],
    send_hf_weights: typing.Callable[..., None],
) -> RolloutWeightSyncer:
    """Create the actor-to-rollout weight syncer for the configured backend."""
    rollout_backend = rollout.get("rollout_backend", None)

    if rollout_backend == "vllm":
        backend_type = (rollout.get("vllm") or {}).get("backend_type") or "engine"
        # External vLLM HTTP servers run outside RLinf's worker runtime and
        # receive weights through vLLM's native Weight Transfer Engine
        # (disaggregated NCCL broadcast or collocated CUDA IPC).
        if backend_type == "server":
            from rlinf.workers.rollout.vllm.wte.fsdp import WteWeightSyncer

            return WteWeightSyncer(
                rollout.group_name,
                placement,
                rank=rank,
                device=device,
                bucket_size=bucket_size,
                sync_precision=sync_precision,
                param_names=param_names,
            )
        if backend_type != "engine":
            raise ValueError(
                f"Unsupported rollout.vllm.backend_type {backend_type!r}; "
                "expected 'engine' or 'server'."
            )
        # In-process VLLMWorker embeds RLinf's executor and receives weight
        # buckets over RLinf scheduler channels.
        return ChannelWeightSyncer.from_placement(
            rollout,
            placement,
            rank=rank,
            sync_precision=sync_precision,
            send_hf_weights=send_hf_weights,
        )

    if rollout_backend == "sglang":
        # Both in-process and server-mode SGLang workers embed RLinf's weight
        # receiver and synchronize weights over RLinf scheduler channels.
        return ChannelWeightSyncer.from_placement(
            rollout,
            placement,
            rank=rank,
            sync_precision=sync_precision,
            send_hf_weights=send_hf_weights,
        )

    raise ValueError(
        f"Unsupported rollout_backend {rollout_backend!r} for FSDP weight sync; "
        f"expected one of {SUPPORTED_LLM_ROLLOUT_BACKENDS}."
    )


def get_rollout_backend_worker(cfg: DictConfig) -> type[Worker]:
    """Select the rollout worker class for the configured task and backend.

    All returned rollout workers accept ``(cfg, component_placement)`` (RTC
    evaluation also requires ``RTCEnvWorker``).

    Raises:
        ValueError: The task type, rollout backend, serving mode, or execution
            mode is unsupported.
    """
    runner_cfg = cfg.get("runner") or {}
    rollout_cfg = cfg.get("rollout") or {}
    task_type = runner_cfg.get("task_type")

    if task_type in LLM_ROLLOUT_TASK_TYPES:
        rollout_backend = rollout_cfg.get("rollout_backend", None)
        if rollout_backend is None:
            raise ValueError(
                f"rollout_backend must be specified in the config. Support {', '.join(SUPPORTED_LLM_ROLLOUT_BACKENDS)}."
            )
        if rollout_backend not in SUPPORTED_LLM_ROLLOUT_BACKENDS:
            raise ValueError(
                f"rollout_backend {rollout_backend} is not supported. Support {', '.join(SUPPORTED_LLM_ROLLOUT_BACKENDS)}."
            )
        if rollout_backend == "vllm":
            if (rollout_cfg.get("vllm") or {}).get("backend_type") == "server":
                from rlinf.workers.rollout.vllm.server_worker import VLLMServerWorker

                return VLLMServerWorker
            from rlinf.workers.rollout.vllm.vllm_worker import VLLMWorker

            return VLLMWorker
        sglang_cfg = rollout_cfg.get("sglang") or {}
        serving_mode = sglang_cfg.get("serving_mode", None)
        if serving_mode == "worker_http":
            from rlinf.workers.rollout.sglang.sglang_agent_worker import (
                SGLangAgentWorkerWithHTTPServer,
            )

            return SGLangAgentWorkerWithHTTPServer
        if serving_mode is None:
            from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

            return SGLangWorker
        raise ValueError(
            f"Unsupported sglang serving_mode {serving_mode!r} for "
            f"task_type={task_type!r}; expected None or 'worker_http'."
        )

    if task_type in EMBODIED_ROLLOUT_TASK_TYPES:
        only_eval = bool(
            runner_cfg.get("only_eval", False) or task_type == "embodied_eval"
        )
        rollout_backend = rollout_cfg.get("rollout_backend", "huggingface")

        if (runner_cfg.get("rtc") or {}).get("enabled", False):
            if not only_eval or rollout_backend != "huggingface":
                raise ValueError(
                    "RTC requires huggingface embodied evaluation, got "
                    f"backend={rollout_backend!r}, only_eval={only_eval}"
                )
            from rlinf.workers.rollout.hf.rtc_huggingface_worker import (
                RTCMultiStepRolloutWorker,
            )

            return RTCMultiStepRolloutWorker

        if rollout_backend == "huggingface":
            loss_type = (cfg.get("algorithm") or {}).get("loss_type", None)
            if loss_type == "supermimic":
                from rlinf.workers.rollout.hf.supermimic_rollout_worker import (
                    SuperMimicRolloutWorker,
                )

                return SuperMimicRolloutWorker
            if (
                not only_eval
                and loss_type == "embodied_art"
                and cfg.actor.model.model_type == "openpi"
            ):
                from rlinf.workers.rollout.hf.art_huggingface_worker import (
                    ARTMultiStepRolloutWorker,
                )

                return ARTMultiStepRolloutWorker
            from rlinf.workers.rollout.hf.huggingface_worker import (
                MultiStepRolloutWorker,
            )

            return MultiStepRolloutWorker
        if rollout_backend == "phyai":
            serving_mode = (rollout_cfg.get("phyai") or {}).get(
                "serving_mode", "engine"
            )
            if serving_mode == "engine":
                from rlinf.workers.rollout.phyai import PhyAIRolloutWorker

                return PhyAIRolloutWorker
            if serving_mode == "gateway":
                if not only_eval:
                    raise ValueError("PhyAI Gateway rollout supports evaluation only")
                from rlinf.workers.rollout.phyai.phyai_embodied_worker import (
                    PhyAIGatewayRolloutWorker,
                )

                return PhyAIGatewayRolloutWorker
            raise ValueError(
                f"Unsupported phyai serving_mode {serving_mode!r}; expected 'engine' or 'gateway'."
            )
        if rollout_backend == "sglang":
            sglang_cfg = rollout_cfg.get("sglang") or {}
            serving_mode = sglang_cfg.get("serving_mode")
            if serving_mode not in (None, "embodied"):
                raise ValueError(
                    "Expected sglang.serving_mode='embodied' or unset for embodied "
                    f"rollout, got {serving_mode!r}"
                )
            from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

            return SGLangWorker
        if rollout_backend == "apxinf":
            if not only_eval:
                raise ValueError("Embodied backend 'apxinf' requires evaluation mode")
            from rlinf.workers.rollout.apxinf import ApxInfRolloutWorker

            return ApxInfRolloutWorker
        raise ValueError(
            f"Unsupported embodied rollout backend {rollout_backend!r}; expected huggingface, "
            "phyai, sglang, or apxinf (evaluation only)"
        )

    raise ValueError(
        f"Unsupported runner.task_type {task_type!r} for rollout worker; "
        f"expected one of {LLM_ROLLOUT_TASK_TYPES + EMBODIED_ROLLOUT_TASK_TYPES}"
    )


def get_server_rollout_worker_cls(
    cfg: DictConfig,
) -> type["SGLangWorker | VLLMServerWorker"]:
    """Resolve the HTTP server rollout worker class for asynchronous agent training."""
    from omegaconf import OmegaConf

    backend = OmegaConf.select(cfg, "rollout.rollout_backend", default=None) or "sglang"
    if backend == "sglang":
        from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

        return SGLangWorker
    if backend == "vllm":
        from rlinf.workers.rollout.vllm.server_worker import VLLMServerWorker

        return VLLMServerWorker
    raise ValueError(
        "Async agent training requires rollout.rollout_backend 'sglang' or "
        f"'vllm', found {backend!r}."
    )


def get_agentic_session_backend_cls(
    cfg: DictConfig,
) -> type["AgenticSessionBackend"]:
    """Resolve the control-plane :class:`AgenticSessionBackend` class for ``cfg``."""
    from omegaconf import OmegaConf

    backend = OmegaConf.select(cfg, "rollout.rollout_backend", default=None) or "sglang"
    if backend == "sglang":
        from rlinf.workers.rollout.sglang.agentic_adapter import SGLangSessionBackend

        return SGLangSessionBackend
    if backend == "vllm":
        from rlinf.workers.rollout.vllm.agentic_adapter import VLLMSessionBackend

        return VLLMSessionBackend
    raise ValueError(
        "session_server.enable requires rollout.rollout_backend 'sglang' or "
        f"'vllm', found {backend!r}."
    )


def get_agentic_session_adapter_cls(
    cfg: DictConfig,
) -> type["AgenticSessionAdapter"]:
    """Resolve the data-plane :class:`AgenticSessionAdapter` class for ``cfg``."""
    return get_agentic_session_backend_cls(cfg).adapter_cls


def launch_session_server(cfg: DictConfig, cluster, rollout_placement):
    """Launch the unified session server group and optional router when required."""
    from omegaconf import OmegaConf

    from rlinf.config import resolve_session_task_type

    task_type = resolve_session_task_type(cfg, allow_unknown=True)
    if task_type == "embodied":
        if cfg.rollout.get("rollout_backend") == "sglang":
            from rlinf.workers.rollout.sglang.launcher import (
                launch_sglang_session_server,
            )

            return launch_sglang_session_server(cfg, cluster, rollout_placement)
        return None, None
    if not OmegaConf.select(cfg, "session_server.enable", default=False):
        return None, None
    return get_agentic_session_backend_cls(cfg).launch_session_server(
        cfg, cluster, rollout_placement
    )


class RunningStatusManager:
    def __init__(self):
        self._running_seq_group: dict[SeqGroupInfo, asyncio.Task] = {}
        self._aborted_seq_group: list[SeqGroupInfo] = []
        # SeqGroupInfo that have been completed and sent to actor/inference
        # only retained for debugging
        self._done_seq_group: list[SeqGroupInfo] = []

        # asyncio Events
        # set by scheduler coroutine to prevent rollout coroutine from exiting before potential migrations
        self.exit_rollout_iter = asyncio.Event()

    def add_task(self, seq_group: SeqGroupInfo, task: asyncio.Task):
        assert seq_group not in self._running_seq_group, (
            f"Task for sequence group {seq_group.id} is already running."
        )
        self._running_seq_group[seq_group] = task

    def mark_done(self, seq_group: SeqGroupInfo):
        assert seq_group in self._running_seq_group, (
            f"Task for SeqGroup {seq_group.id} not found. "
            "Check whether it has been added correctly or already marked done."
        )
        assert seq_group not in self._done_seq_group
        self._running_seq_group.pop(seq_group)
        self._done_seq_group.append(seq_group)

    def mark_aborted(self, seq_group: SeqGroupInfo):
        assert seq_group in self._running_seq_group, (
            f"Task for SeqGroup {seq_group.id} not found. "
            "Check whether it has been added correctly or already marked aborted."
        )
        assert seq_group not in self._aborted_seq_group
        self._running_seq_group.pop(seq_group)
        self._aborted_seq_group.append(seq_group)

    async def wait_notification(self):
        """
        Wait until the scheduler notifies that it is safe to continue.
        This is used to prevent the rollout coroutine from exiting before potential migrations.
        """
        await self.exit_rollout_iter.wait()
        self.exit_rollout_iter.clear()

    def notify(self):
        """
        Call by scheduler to notify the rollout to continue.
        This is used to prevent the rollout coroutine from exiting before potential migrations.
        """
        self.exit_rollout_iter.set()

    def clear(self):
        self._running_seq_group.clear()
        self._aborted_seq_group.clear()
        self._done_seq_group.clear()
        self.exit_rollout_iter.clear()

    def empty(self) -> bool:
        return len(self._running_seq_group) == 0 and len(self._done_seq_group) == 0

    def get_running_seq_groups(self) -> list[SeqGroupInfo]:
        return list(self._running_seq_group.keys())

    def get_done_seq_groups(self) -> list[SeqGroupInfo]:
        return self._done_seq_group

    def get_aborted_seq_groups(self) -> list[SeqGroupInfo]:
        return self._aborted_seq_group

    def get_running_tasks(self) -> list[asyncio.Task]:
        return list(self._running_seq_group.values())

    @property
    def num_seq_group_running(self) -> int:
        return len(self._running_seq_group)

    @property
    def num_seq_group_done(self) -> int:
        return len(self._done_seq_group)

    @property
    def num_seq_group_aborted(self) -> int:
        return len(self._aborted_seq_group)

    @property
    def num_seq_group(self) -> int:
        return (
            self.num_seq_group_running
            + self.num_seq_group_done
            + self.num_seq_group_aborted
        )

    @property
    def num_seq_running(self) -> int:
        return sum(sg.num_running for sg in self.get_running_seq_groups())

    @property
    def num_seq_returned(self) -> int:
        return self.num_seq - self.num_seq_running

    @property
    def num_seq(self) -> int:
        return sum(sg.group_size for sg in self.get_running_seq_groups()) + sum(
            sg.group_size for sg in self.get_done_seq_groups()
        )


@dataclass
class RolloutEngineStats:
    num_running_reqs: int = 0
    max_running_reqs: int = 0
    num_used_tokens: int = 0
    max_total_num_tokens: int = 0
    token_usage: float = 0.0
    gen_throughput: float = 0.0
    num_queue_reqs: int = 0


class MetaInfoStatsCollector:
    """Collector for SGLang meta_info statistics

    This collector is only initialized when enabled via configuration.
    Add the following parameters to your generation config section:

    generation:
      collect_meta_stats: true  # Enable meta_info statistics collection
      meta_stats_file: "custom_meta_stats.jsonl"  # Optional: custom output file
      async_meta_stats_file: "custom_async_meta_stats.jsonl"  # Optional: custom async output file
      schedule_meta_stats_file: "custom_schedule_meta_stats.jsonl"  # Optional: custom schedule output file
    """

    def __init__(self, output_file: str):
        self.output_file = output_file
        self.stats_buffer = []
        self.buffer_size = 100  # Write to file every 100 records

        # Ensure output directory exists
        os.makedirs(
            os.path.dirname(self.output_file)
            if os.path.dirname(self.output_file)
            else ".",
            exist_ok=True,
        )

        # Initialize file with header if it doesn't exist
        if not os.path.exists(self.output_file):
            with open(self.output_file, "w") as f:
                f.write("")  # Create empty file

    def collect_batch_stats(self, outputs: list[dict], batch_id: int) -> None:
        """Collect statistics from a batch of SGLang outputs

        Args:
            outputs: List of SGLang output dictionaries
            batch_id: Unique identifier for this batch
        """
        current_time = time.time()

        for req_idx, output in enumerate(outputs):
            try:
                # Extract meta_info
                meta_info = output.get("meta_info", {})

                # Extract the specific metrics you requested
                stats_record = {
                    "timestamp": current_time,
                    "batch_id": batch_id,
                    "request_id": f"batch_{batch_id}_req_{req_idx}",
                    "prompt_tokens": meta_info.get("prompt_tokens", None),
                    "completion_tokens": meta_info.get("completion_tokens", None),
                    "e2e_latency": meta_info.get("e2e_latency", None),
                    "ttft": meta_info.get("ttft", None),
                    # Additional useful meta_info fields (if available)
                    "finish_reason": meta_info.get("finish_reason", {}).get(
                        "type", None
                    ),
                    "total_tokens": (
                        meta_info.get("prompt_tokens", 0)
                        + meta_info.get("completion_tokens", 0)
                    )
                    if meta_info.get("prompt_tokens") is not None
                    and meta_info.get("completion_tokens") is not None
                    else None,
                    # Add any other meta_info fields that might be useful
                    "meta_info_keys": list(
                        meta_info.keys()
                    ),  # For debugging/inspection
                }

                self.stats_buffer.append(stats_record)

            except Exception as e:
                # Log error but continue processing
                error_record = {
                    "timestamp": current_time,
                    "batch_id": batch_id,
                    "request_id": f"batch_{batch_id}_req_{req_idx}",
                    "error": str(e),
                    "output_keys": list(output.keys())
                    if isinstance(output, dict)
                    else "not_dict",
                }
                self.stats_buffer.append(error_record)

        # Write to file if buffer is full
        if len(self.stats_buffer) >= self.buffer_size:
            self._flush_to_file()

    def _flush_to_file(self) -> None:
        """Write buffered statistics to file"""
        if not self.stats_buffer:
            return

        with open(self.output_file, "a") as f:
            for record in self.stats_buffer:
                f.write(json.dumps(record) + "\n")

        print(f"Written {len(self.stats_buffer)} records to {self.output_file}")
        self.stats_buffer = []

    def finalize(self) -> None:
        """Flush any remaining data and close"""
        self._flush_to_file()
        print(f"Finalized stats collection. Data saved to {self.output_file}")

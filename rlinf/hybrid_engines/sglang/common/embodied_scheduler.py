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

"""RLinf embodied control and weight reception for SGLang Diffusion servers."""

import asyncio
import gc
from collections.abc import Collection, Mapping

import torch
from fastapi import HTTPException
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler as _Scheduler
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch

from rlinf.hybrid_engines.sglang.common.http_routes import add_rlinf_routes
from rlinf.hybrid_engines.sglang.common.io_struct import (
    SyncHFWeightInput,
    TaskMethodInput,
    TaskMethodOutput,
)
from rlinf.hybrid_engines.sglang.common.peer_whitelist import (
    EMBODIED_WHITELISTED_PATHS,
)
from rlinf.hybrid_engines.sglang.common.weight_target import receive_hf_weights
from rlinf.hybrid_engines.weight_syncer import WeightSyncer
from rlinf.scheduler import Worker
from rlinf.utils.pinned_offload import pinned_offload_context


class Scheduler(_Scheduler):
    """Receive actor buckets in the process that owns the serving parameters."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rlinf_worker = None
        self._weights_ready = True
        self._sync_failed = False
        self._offloaded_modules: dict[
            str, torch.device | dict[tuple[str, str], torch.device]
        ] = {}
        self._is_offloaded = False
        self.weight_syncer = None
        self.request_handlers.update(
            {
                TaskMethodInput: self.run_task_method,
                SyncHFWeightInput: self.sync_hf_weight,
            }
        )

    def run_task_method(self, requests: list[TaskMethodInput]) -> OutputBatch:
        req = requests[0]
        args, kwargs = req.unpacked_args()
        result = getattr(self, req.method_name)(*args, **kwargs)
        return OutputBatch(
            output=TaskMethodOutput(method_name=req.method_name, result=result)
        )

    def init_rlinf_worker(
        self,
        parent_address,
        weight_reload="sync",
        placement=None,
        config=None,
        model_instance_id=None,
    ) -> None:
        """Initialize evaluation weights or register the actor weight receiver."""
        only_eval = bool(
            weight_reload is None
            or config.runner.get("only_eval", False)
            or config.runner.get("task_type") == "embodied_eval"
        )
        checkpoint = config.runner.get("ckpt_path")
        if hasattr(self, "weight_target") or hasattr(self, "_loaded_checkpoint"):
            if (
                only_eval
                and self._rlinf_worker is None
                and self._weights_ready
                and self._loaded_checkpoint == checkpoint
            ):
                return
            raise RuntimeError("The server's RLinf state is already initialized")
        if only_eval and not checkpoint:
            self._loaded_checkpoint = checkpoint
            self._weights_ready = True
            return
        from rlinf.models.embodiment.sglang_adapter import get_sglang_adapter_cls

        self._weights_ready = False
        adapter_cls = get_sglang_adapter_cls(config.rollout.model.model_type)
        if adapter_cls is None:
            raise ValueError(f"No SGLang adapter for {config.rollout.model.model_type}")
        if not only_eval:
            adapter_cls.validate_training(config)
        self.weight_target = adapter_cls.create_weight_target_from_config(
            self._load_weights,
            self.server_args.model_path,
            model_config=config.rollout.model,
        )
        if only_eval:
            self.weight_target.load_checkpoint(checkpoint)
            self._loaded_checkpoint = checkpoint
            self._weights_ready = True
            return
        from rlinf.workers.rollout.utils import DisaggRankMapper

        ranks_per_instance = placement.rollout_gpus_per_process
        if ranks_per_instance != self.server_args.num_gpus:
            raise ValueError("Server GPU count does not match rollout placement")
        rank = self.worker.rank
        self._rlinf_worker = Worker(
            parent_address=parent_address, world_size=ranks_per_instance, rank=rank
        )
        rank_map = DisaggRankMapper.get_rollout_rank_to_actor_rank_map(
            actor_world_size=placement.get_world_size("actor"),
            rollout_tp_size=placement.rollout_tp_size,
            rollout_world_size=placement.rollout_world_size,
            rollout_sp_degree=placement.rollout_sp_degree,
            rollout_dp_size=placement.rollout_dp_size,
        )
        self.actor_weight_rank = rank_map[(model_instance_id, rank)]
        self._actor_group_name = config.actor.group_name
        if config.get("weight_syncer") is not None:
            self.weight_target.bind_patch_model(
                self.worker.pipeline.get_module(self.weight_target.target_module)
            )
            self.weight_syncer = WeightSyncer.create(config.weight_syncer)
            self._actor_world_size = placement.get_world_size("actor")
            self._patch_metadata_sender = model_instance_id == 0 and rank == 0
        self._weights_ready = False

    async def _sync_patch_weights(self) -> int:
        """Apply the actor's patch inside the process owning serving storage."""
        options = self.weight_syncer.comm_options

        async def recv():
            return await self._rlinf_worker.recv(
                src_group_name=self._actor_group_name,
                src_rank=0,
                async_op=True,
                options=options,
            ).async_wait()

        async def send(metadata):
            if self._patch_metadata_sender:
                for rank in range(self._actor_world_size):
                    await self._rlinf_worker.send(
                        metadata,
                        dst_group_name=self._actor_group_name,
                        dst_rank=rank,
                        async_op=True,
                        options=options,
                    ).async_wait()

        with torch.inference_mode():
            if not self.weight_syncer.receiver_initialized():
                await self.weight_syncer.init_receiver(
                    self.weight_target.state_dict(), recv=recv, send=send
                )
            version = await self.weight_syncer.apply(self.weight_target, recv)
        Worker.torch_platform.current_stream().synchronize()
        return version

    def _load_weights(self, module: str, named_tensors: list) -> None:
        from sglang.multimodal_gen.runtime.post_training.weights_updater import (
            WeightsUpdater,
        )

        success, message = WeightsUpdater(
            self.worker.pipeline
        ).update_weights_from_tensor(named_tensors, target_modules=[module])
        if not success:
            raise RuntimeError(message)

    def _resolve_pipeline_modules(
        self, tags: list[str] | None = None
    ) -> list[tuple[str, torch.nn.Module]]:
        if tags is not None and len(tags) == 0:
            raise ValueError(
                "Expected non-empty embodied offload tags or None, got []."
            )
        modules = getattr(self.worker.pipeline, "modules", None)
        if not isinstance(modules, Mapping):
            if tags is None or "weights" in tags:
                return []
            raise ValueError(
                f"Unknown embodied offload tag {tags[0]!r}; expected one of []"
            )
        available = [
            (name, module)
            for name, module in modules.items()
            if isinstance(module, torch.nn.Module)
        ]
        if tags is None or "weights" in tags:
            return available
        available_map = dict(available)
        selected: list[tuple[str, torch.nn.Module]] = []
        seen: set[str] = set()
        for tag in tags:
            module = available_map.get(tag)
            if module is None:
                raise ValueError(
                    f"Unknown embodied offload tag {tag!r}; expected one of {list(available_map)}"
                )
            if tag not in seen:
                seen.add(tag)
                selected.append((tag, module))
        return selected

    @staticmethod
    def _move_tensor_to_device(
        tensor: torch.Tensor, device: torch.device | str
    ) -> torch.Tensor:
        return tensor.to(torch.device(device))

    @classmethod
    def _move_selected_tensors(
        cls,
        module: torch.nn.Module,
        tensor_devices: Mapping[tuple[str, str], torch.device],
        target_device: torch.device | str | None = None,
    ) -> None:
        seen_params: set[int] = set()
        moved_memo: dict[int, torch.Tensor] = {}
        for (kind, qualname), saved_device in tensor_devices.items():
            dest = saved_device if target_device is None else target_device
            if kind == "param":
                param = module.get_parameter(qualname)
                if id(param) in seen_params:
                    continue
                seen_params.add(id(param))
                orig_data = param.data
                moved = moved_memo.get(id(orig_data))
                if moved is None:
                    moved = cls._move_tensor_to_device(orig_data, dest)
                    moved_memo[id(orig_data)] = moved
                param.data = moved
                if param.grad is not None:
                    orig_grad = param.grad
                    moved_grad = moved_memo.get(id(orig_grad))
                    if moved_grad is None:
                        moved_grad = cls._move_tensor_to_device(orig_grad, dest)
                        moved_memo[id(orig_grad)] = moved_grad
                    param.grad = moved_grad
            else:
                if "." in qualname:
                    parent_name, attr_name = qualname.rsplit(".", 1)
                    parent = module.get_submodule(parent_name)
                else:
                    parent, attr_name = module, qualname
                buf = parent._buffers.get(attr_name)
                if buf is not None:
                    moved = moved_memo.get(id(buf))
                    if moved is None:
                        moved = cls._move_tensor_to_device(buf, dest)
                        moved_memo[id(buf)] = moved
                    parent._buffers[attr_name] = moved

    def _sync_multi_rank_error(self, local_exc: Exception | None) -> None:
        """Propagate offload/resume errors across all ranks of a multi-rank server."""
        from sglang.multimodal_gen.runtime.distributed import get_world_group

        world = get_world_group()
        if (
            world is None
            or getattr(world, "world_size", 1) <= 1
            or getattr(world, "cpu_group", None) is None
        ):
            if local_exc is not None:
                raise local_exc
            return

        import torch.distributed as dist

        rank = getattr(getattr(self, "worker", None), "rank", 0)
        local_msg = (
            None
            if local_exc is None
            else f"rank {rank}: {type(local_exc).__name__}: {local_exc}"
        )
        results = [None] * world.world_size
        try:
            dist.all_gather_object(results, local_msg, group=world.cpu_group)
        except Exception:
            self._weights_ready = False
            self._sync_failed = True
            raise
        errors = [msg for msg in results if msg is not None]
        if errors:
            self._weights_ready = False
            self._sync_failed = True
            if local_exc is not None:
                raise local_exc
            raise RuntimeError(
                f"Embodied server memory occupation failed on peer rank: {errors}; "
                "restart server"
            )

    def release_memory_occupation(
        self, tags: list[str] | None = None
    ) -> dict[str, list[str]]:
        """Offload serving pipeline modules to pinned CPU memory."""
        if self._sync_failed:
            raise RuntimeError(
                "Restart the server after a failed weight synchronization or offload"
            )
        target_modules = self._resolve_pipeline_modules(tags)
        moved = False
        local_exc: Exception | None = None
        try:
            with pinned_offload_context():
                for name, module in target_modules:
                    if name in self._offloaded_modules:
                        continue
                    skip_types = (
                        ("cpu", "meta")
                        if type(module).to is torch.nn.Module.to
                        else ("cpu",)
                    )
                    tensor_devices: dict[tuple[str, str], torch.device] = {}
                    has_skipped_tensor = False
                    for qualname, param in module.named_parameters(
                        recurse=True, remove_duplicate=False
                    ):
                        if param.device.type in skip_types:
                            has_skipped_tensor = True
                        else:
                            tensor_devices[("param", qualname)] = param.device
                    for qualname, buf in module.named_buffers(
                        recurse=True, remove_duplicate=False
                    ):
                        if buf.device.type in skip_types:
                            has_skipped_tensor = True
                        else:
                            tensor_devices[("buffer", qualname)] = buf.device
                    if not tensor_devices:
                        continue
                    unique_devices = set(tensor_devices.values())
                    if not has_skipped_tensor and len(unique_devices) == 1:
                        device = next(iter(unique_devices))
                        module.to("cpu")
                        self._offloaded_modules[name] = device
                    else:
                        self._move_selected_tensors(
                            module, tensor_devices, target_device="cpu"
                        )
                        self._offloaded_modules[name] = tensor_devices
                    moved = True
            if moved:
                Worker.torch_platform.current_stream().synchronize()
                gc.collect()
                Worker.torch_platform.empty_cache()
        except Exception as exc:
            # A failed module.to() can leave tensors on mixed devices.
            self._weights_ready = False
            self._sync_failed = True
            if moved:
                Worker.torch_platform.current_stream().synchronize()
                gc.collect()
                Worker.torch_platform.empty_cache()
            local_exc = exc
        finally:
            self._is_offloaded = bool(self._offloaded_modules)
        self._sync_multi_rank_error(local_exc)
        return {"offloaded": sorted(self._offloaded_modules)}

    def resume_memory_occupation(
        self, tags: list[str] | None = None
    ) -> dict[str, list[str]]:
        """Restore offloaded serving pipeline modules back to their accelerators."""
        if self._sync_failed:
            raise RuntimeError(
                "Restart the server after a failed weight synchronization or offload"
            )
        target_modules = self._resolve_pipeline_modules(tags)
        if not self._offloaded_modules:
            self._is_offloaded = False
            self._sync_multi_rank_error(None)
            return {"resumed": [], "offloaded": []}
        target_names = [
            name for name, _ in target_modules if name in self._offloaded_modules
        ]
        modules = self.worker.pipeline.modules
        resumed: list[str] = []
        local_exc: Exception | None = None
        try:
            for name in target_names:
                saved = self._offloaded_modules[name]
                if isinstance(saved, torch.device):
                    modules[name].to(saved)
                else:
                    self._move_selected_tensors(modules[name], saved)
                self._offloaded_modules.pop(name)
                resumed.append(name)
            if resumed:
                Worker.torch_platform.current_stream().synchronize()
        except Exception as exc:
            self._weights_ready = False
            self._sync_failed = True
            if resumed:
                Worker.torch_platform.current_stream().synchronize()
            local_exc = exc
        finally:
            self._is_offloaded = bool(self._offloaded_modules)
        self._sync_multi_rank_error(local_exc)
        return {
            "resumed": sorted(resumed),
            "offloaded": sorted(self._offloaded_modules),
        }

    def sync_hf_weight(self, requests: list[SyncHFWeightInput]) -> OutputBatch:
        if self._rlinf_worker is None:
            raise RuntimeError(
                "Initialize the server's training weight receiver before sync"
            )
        if self._sync_failed:
            raise RuntimeError(
                "Restart the server after a failed weight synchronization or offload"
            )
        self._weights_ready = False
        import torch.distributed as dist
        from sglang.multimodal_gen.runtime.distributed import get_world_group

        world = get_world_group()
        version = None
        error = None
        try:
            if self.weight_syncer is not None:
                resume_exc: Exception | None = None
                if self._is_offloaded:
                    try:
                        self.resume_memory_occupation()
                    except Exception as exc:
                        resume_exc = exc
                else:
                    try:
                        self._sync_multi_rank_error(None)
                    except Exception as exc:
                        resume_exc = exc
                if resume_exc is not None:
                    raise resume_exc
                version = asyncio.run(self._sync_patch_weights())
            else:

                def _prepare_full_weight_sync() -> None:
                    if self._is_offloaded:
                        self.resume_memory_occupation()
                    self.weight_target.begin_sync(full=True)

                version = receive_hf_weights(
                    self._rlinf_worker,
                    self._actor_group_name,
                    self.actor_weight_rank,
                    self.weight_target.load_state_dict,
                    on_first_bucket=_prepare_full_weight_sync,
                )
                self.weight_target.finish_sync()
            if version is None:
                raise ValueError(
                    "Embodied actor weight buckets must include weight_version"
                )
        except Exception as exc:
            error = f"rank {self.worker.rank}: {type(exc).__name__}: {exc}"
        # All DP replicas must commit the same version before serving resumes.
        results = [None] * world.world_size
        try:
            dist.all_gather_object(results, (version, error), group=world.cpu_group)
        except Exception:
            self._sync_failed = True
            raise
        errors = [message for _, message in results if message is not None]
        if errors or len({v for v, _ in results}) != 1:
            self._sync_failed = True
            raise RuntimeError(
                f"Embodied server weight sync failed: {errors or results}; restart server"
            )
        self._weights_ready = True
        return OutputBatch(output={"version": version})

    def _handle_generation(self, reqs, **kwargs):
        if self._sync_failed:
            raise RuntimeError(
                "Serving weights are unavailable; restart the server after a failed sync or offload"
            )
        if not self._weights_ready:
            raise RuntimeError(
                "Serving weights are unavailable until a complete actor sync succeeds"
            )
        if self._is_offloaded:
            raise RuntimeError(
                "Serving weights are offloaded; resume_memory_occupation before generation"
            )
        return super()._handle_generation(reqs, **kwargs)


class _SchedulerManager:
    """Forward the shared HTTP control API to the embodied scheduler."""

    async def _forward(self, obj):
        from sglang.multimodal_gen.runtime.scheduler_client import (
            async_scheduler_client,
        )

        if async_scheduler_client.server_args.dp_size == 1:
            try:
                results = [await async_scheduler_client.forward(obj)]
            except Exception as exc:
                results = [exc]
        else:
            # Native forward() treats RLinf's custom requests as generation.
            # Send concurrently: initialization and sync use world collectives.
            results = await asyncio.gather(
                *(
                    async_scheduler_client._forward_one(endpoint, obj, None)
                    for endpoint in async_scheduler_client.server_args.scheduler_endpoints
                ),
                return_exceptions=True,
            )
        errors = [
            str(result) if isinstance(result, BaseException) else result.error
            for result in results
            if isinstance(result, BaseException) or result.error
        ]
        if errors:
            raise HTTPException(status_code=500, detail="; ".join(errors))
        return results[0].output

    async def run_task_method(self, obj, request):
        output = await self._forward(obj)
        return (
            output.unpacked_result() if isinstance(output, TaskMethodOutput) else output
        )

    async def sync_hf_weight(self, obj, request):
        return await self._forward(obj)

    async def abort_generation(self, obj, request):
        raise HTTPException(
            status_code=400, detail="Embodied rollout does not support abort"
        )


def create_app(server_args, *, allowed_paths: Collection[str] | None = None):
    from sglang.multimodal_gen.runtime.entrypoints.http_server import (
        create_app as native_create_app,
    )

    effective_paths = (
        EMBODIED_WHITELISTED_PATHS
        if allowed_paths is None
        else (EMBODIED_WHITELISTED_PATHS | frozenset(allowed_paths))
    )
    app = native_create_app(server_args)
    add_rlinf_routes(
        app,
        manager=_SchedulerManager(),
        allowed_paths=effective_paths,
    )
    return app


def run_scheduler_process(*args, **kwargs):
    from sglang.multimodal_gen.runtime.managers.gpu_worker import (
        run_scheduler_process as native_run,
    )

    native_run(*args, **kwargs, scheduler_cls=Scheduler)

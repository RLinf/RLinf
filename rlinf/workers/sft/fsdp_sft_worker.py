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

import dataclasses
import inspect
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from rlinf.algorithms.sft import (
    SftEvalOutput,
    SftLossOutput,
    SftStepContext,
    get_sft_loss_spec,
)
from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.data.sft import (
    ScheduledMicroBatch,
    SftDataScheduler,
    SftDatasetConfig,
    get_sft_dataloader_spec,
    is_stateful_dataloader,
)
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.models import get_model
from rlinf.scheduler import Cluster, Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.utils import clear_memory, get_rng_state, set_rng_state


def _cfg_or_default(cfg: Any, key: str, default: Any) -> Any:
    """Return ``default`` when ``key`` is absent or explicitly ``null`` in YAML."""
    value = cfg.get(key, None)
    return default if value is None else value


def _has_non_empty_paths(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (Sequence, Mapping)):
        return len(value) > 0
    return True


def _validate_reduce_op(metric_key: str, op: str) -> str:
    if op not in ("mean", "sum"):
        raise ValueError(
            f"Unsupported reduce_op {op!r} for metric '{metric_key}'; "
            "expected 'mean' or 'sum'."
        )
    return op


def _infer_batch_size(batch: Any, fallback: int) -> int:
    """Infer sample count from tensors, mappings, dataclasses, or batch tuples."""
    if torch.is_tensor(batch) and batch.ndim > 0:
        return int(batch.shape[0])
    if isinstance(batch, Mapping):
        for key in ("answer", "prompt", "input_ids"):
            if key in batch:
                val = batch[key]
                if torch.is_tensor(val) and val.ndim > 0:
                    return int(val.shape[0])
                if isinstance(val, (list, tuple)):
                    return len(val)
        for val in batch.values():
            if torch.is_tensor(val) and val.ndim > 0:
                return int(val.shape[0])
            if isinstance(val, (list, tuple)):
                return len(val)
        return max(1, int(fallback))
    if isinstance(batch, (tuple, list)):
        # Inspect elements first so standard (inputs, targets) tuples report batch size, not arity.
        for item in batch:
            if torch.is_tensor(item) and item.ndim > 0:
                return int(item.shape[0])
            if isinstance(item, Mapping) or (
                dataclasses.is_dataclass(item) and not isinstance(item, type)
            ):
                inferred = _infer_batch_size(item, 0)
                if inferred > 0:
                    return inferred
        return max(1, int(fallback))
    if dataclasses.is_dataclass(batch) and not isinstance(batch, type):
        for field in dataclasses.fields(batch):
            val = getattr(batch, field.name)
            if torch.is_tensor(val) and val.ndim > 0:
                return int(val.shape[0])
            if isinstance(val, Mapping):
                inferred = _infer_batch_size(val, 0)
                if inferred > 0:
                    return inferred
    return max(1, int(fallback))


class FSDPSftWorker(FSDPModelManager, Worker):
    """FSDP-backed base worker for single- and multi-dataset supervised fine-tuning.

    Owns the sharded model, optimizer, unified ``SftDataScheduler``,
    generalized evaluation loop, and dataloader/RNG checkpoints. Extensions
    can plug in via ``@register_sft_dataloader`` and ``@register_sft_loss``
    without subclassing this worker.
    """

    _data_scheduler: SftDataScheduler | None = None
    _configured_via_train_datasets: bool = False
    _use_registered_loss_for_single_dataset: bool = False
    eval_data_loaders: dict[str, Any] | None = None
    _eval_dataset_configs: dict[str, SftDatasetConfig] | None = None

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)

        self.cfg = cfg
        Worker.torch_platform.set_device(int(os.environ["LOCAL_RANK"]))
        self.device = Worker.torch_platform.current_device()

        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        self.global_batch_size = int(self.cfg.actor.global_batch_size)
        self.micro_batch_size = int(self.cfg.actor.micro_batch_size)
        self.eval_batch_size = int(
            _cfg_or_default(self.cfg.actor, "eval_batch_size", 1)
        )

        assert (
            self.global_batch_size % (self.micro_batch_size * self._world_size) == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"
        self.gradient_accumulation = (
            self.global_batch_size // self.micro_batch_size // self._world_size
        )

        self.data_loader: Any = None
        self.data_config: Any = None
        self.data_iter: Any = None
        self._data_scheduler = None
        self._configured_via_train_datasets = False
        self._use_registered_loss_for_single_dataset = (
            self.cfg.actor.get("sft_loss", None) is not None
        )

        train_datasets_cfg = self.cfg.data.get("train_datasets", None)
        eval_data_paths = self._resolve_eval_data_paths()
        eval_datasets_cfg = self.cfg.data.get("eval_datasets", None)

        if train_datasets_cfg:
            self._init_data_scheduler(train_datasets_cfg)
        elif self.cfg.data.get("train_data_paths", None) is None:
            self.log_warning("train_data_paths is not set, will just eval the model")
            assert _has_non_empty_paths(eval_data_paths) or bool(eval_datasets_cfg), (
                "train_data_paths is not set, val_data_paths, eval_data_paths, "
                "or eval_datasets must be set"
            )
        else:
            train_data_paths = self.cfg.data.train_data_paths
            self.data_loader, self.data_config = self.build_dataloader(
                train_data_paths, eval_dataset=False
            )
            default_loader = str(
                _cfg_or_default(
                    self.cfg.data,
                    "sft_dataloader",
                    _cfg_or_default(self.cfg.actor.model, "model_type", "default"),
                )
            )
            raw_loss_cfg = self.cfg.actor.get("sft_loss_config", None)
            loss_cfg_dict = (
                dict(OmegaConf.to_container(raw_loss_cfg, resolve=True))
                if isinstance(raw_loss_cfg, DictConfig)
                else (dict(raw_loss_cfg) if isinstance(raw_loss_cfg, Mapping) else {})
            )
            single_dataset = SftDatasetConfig(
                name="default",
                dataloader=default_loader,
                data_paths=train_data_paths,
                micro_batches_per_step=self.gradient_accumulation,
                weight=1.0,
                loss=str(_cfg_or_default(self.cfg.actor, "sft_loss", "model_native")),
                loss_weight=1.0,
                loss_config=loss_cfg_dict,
                forward_mode=str(
                    _cfg_or_default(self.cfg.actor, "sft_forward_mode", "sft")
                ),
            )
            self._data_scheduler = SftDataScheduler(
                [(single_dataset, self.data_loader, self.data_config)],
                gradient_accumulation=self.gradient_accumulation,
                schedule="quota",
                seed=int(_cfg_or_default(self.cfg.actor, "seed", 42)),
            )

        self.eval_data_loader = None
        self.eval_data_config = None
        self.eval_data_loaders = {}
        self._eval_dataset_configs = {}
        self._init_eval_dataloaders(eval_data_paths)

        self.global_step = 0
        self._data_epoch = 0
        self._data_iter_offset = 0

    def _resolve_eval_data_paths(self) -> Any:
        val_paths = self.cfg.data.get("val_data_paths", None)
        if _has_non_empty_paths(val_paths):
            return val_paths
        eval_paths = self.cfg.data.get("eval_data_paths", None)
        if _has_non_empty_paths(eval_paths):
            return eval_paths
        return None

    def _init_data_scheduler(self, datasets_cfg: Mapping[str, Any]) -> None:
        self._configured_via_train_datasets = True
        self._data_scheduler = SftDataScheduler.from_config(
            self.cfg,
            datasets_cfg=datasets_cfg,
            world_size=self._world_size,
            rank=self._rank,
            gradient_accumulation=self.gradient_accumulation,
        )
        primary = self._data_scheduler.primary_dataset
        self.data_loader = primary.loader
        self.data_config = primary.data_config
        self.data_iter = primary.iterator

    def _build_dataset_dataloader(
        self, dataset_cfg: SftDatasetConfig, *, eval_dataset: bool = False
    ) -> tuple[Any, Any]:
        dl_spec = get_sft_dataloader_spec(dataset_cfg.dataloader)
        dataloader_sub_cfg = OmegaConf.create(dataset_cfg.dataloader_config)
        return dl_spec.builder(
            self.cfg,
            self._world_size,
            self._rank,
            dataset_cfg.data_paths,
            eval_dataset,
            dataloader_sub_cfg,
        )

    def _init_eval_dataloaders(self, eval_data_paths: Any) -> None:
        eval_datasets_cfg = self.cfg.data.get("eval_datasets", None)
        if eval_datasets_cfg:
            default_dataloader = self.cfg.data.get(
                "sft_dataloader", None
            ) or self.cfg.actor.model.get("model_type", None)
            default_loss = self.cfg.actor.get("sft_loss", None) or "model_native"
            raw_default_loss_cfg = self.cfg.actor.get("sft_loss_config", None)
            default_loss_cfg = (
                OmegaConf.to_container(raw_default_loss_cfg, resolve=True)
                if isinstance(raw_default_loss_cfg, DictConfig)
                else raw_default_loss_cfg
            )
            for ds_name, raw_entry in eval_datasets_cfg.items():
                dataset_cfg = SftDatasetConfig.from_mapping(
                    str(ds_name),
                    raw_entry,
                    default_dataloader=default_dataloader,
                    default_loss=str(default_loss),
                    default_loss_config=(
                        default_loss_cfg
                        if isinstance(default_loss_cfg, Mapping)
                        else None
                    ),
                )
                loader, _ = self._build_dataset_dataloader(
                    dataset_cfg, eval_dataset=True
                )
                self.eval_data_loaders[dataset_cfg.name] = loader
                self._eval_dataset_configs[dataset_cfg.name] = dataset_cfg
            self.eval_data_loader = next(iter(self.eval_data_loaders.values()), None)
            return

        if not _has_non_empty_paths(eval_data_paths):
            return

        if isinstance(eval_data_paths, Mapping):
            for name, paths in eval_data_paths.items():
                loader, _ = self.build_dataloader(paths, eval_dataset=True)
                self.eval_data_loaders[str(name)] = loader
            self.eval_data_loader = next(iter(self.eval_data_loaders.values()), None)
        else:
            self.eval_data_loader, self.eval_data_config = self.build_dataloader(
                eval_data_paths, eval_dataset=True
            )
            self.eval_data_loaders = {"": self.eval_data_loader}

    def _uses_unified_data_checkpoint(self) -> bool:
        if self._data_scheduler is not None:
            return (
                self._configured_via_train_datasets
                or not self._data_scheduler.is_single_dataset
                or self._data_scheduler.has_stateful_loaders()
            )
        return is_stateful_dataloader(self.data_loader)

    def init_worker(self):
        self._infer_total_training_steps()
        self.setup_model_and_optimizer()

        if self.cfg.actor.get("enable_offload", False):
            self.offload_param_and_grad()
            self.offload_optimizer()

    def _infer_total_training_steps(self) -> None:
        """Derive the scheduler horizon from an explicit null config value."""
        optim_cfg = self.cfg.actor.optim
        if (
            "total_training_steps" not in optim_cfg
            or optim_cfg.total_training_steps is not None
        ):
            return

        steps_per_epoch = self.get_max_steps_per_epoch()
        max_epochs = int(_cfg_or_default(self.cfg.runner, "max_epochs", -1))
        max_steps = int(_cfg_or_default(self.cfg.runner, "max_steps", -1))

        step_limits = []
        if max_epochs > 0 and steps_per_epoch > 0:
            step_limits.append(steps_per_epoch * max_epochs)
        if max_steps >= 0:
            step_limits.append(max_steps)

        total_steps = min(step_limits) if step_limits else steps_per_epoch
        optim_cfg.total_training_steps = max(1, total_steps)

    def model_provider_func(self):
        model = get_model(self.cfg.actor.model)
        if model is not None:
            return model
        return super().model_provider_func()

    def set_global_step(self, global_step):
        self.global_step = global_step
        if hasattr(self.model, "set_global_step"):
            self.model.set_global_step(global_step)

    def get_max_steps_per_epoch(self):
        if self._data_scheduler is not None:
            return self._data_scheduler.steps_per_epoch()
        if self.data_loader is not None:
            try:
                return max(1, len(self.data_loader) // self.gradient_accumulation)
            except TypeError:
                return 0
        return 0

    def _onload_for_training(self) -> None:
        if self.cfg.actor.get("enable_offload", False):
            self.load_param_and_grad(self.device)
            self.load_optimizer(self.device)

    def _offload_after_training(self) -> None:
        if self.cfg.actor.get("enable_offload", False):
            self.offload_param_and_grad()
            self.offload_optimizer()

    def _onload_for_eval(self) -> None:
        if self.cfg.actor.get("enable_offload", False):
            self.load_param_and_grad(self.device)

    def _offload_after_eval(self) -> None:
        if self.cfg.actor.get("enable_offload", False):
            self.offload_param_and_grad()

    def _sync_single_dataset_tracking(self) -> None:
        if self._data_scheduler is None:
            return
        primary = self._data_scheduler.primary_dataset
        self._data_epoch = primary.epoch
        self._data_iter_offset = primary.iter_offset
        self.data_iter = primary.iterator

    def _compute_eval_step_output(
        self, batch: Any, *, dataset_cfg: SftDatasetConfig | None, batch_idx: int
    ) -> Any:
        # When eval_datasets are configured and the worker subclass did not override
        # get_eval_model_output(), evaluate directly through the dataset's registered loss.
        # Unwrap WorkerMeta's @functools.wraps decorator before checking override identity.
        subclass_overrides_eval = inspect.unwrap(
            type(self).get_eval_model_output
        ) is not inspect.unwrap(FSDPSftWorker.get_eval_model_output)
        if dataset_cfg is not None and not subclass_overrides_eval:
            loss_spec = get_sft_loss_spec(dataset_cfg.loss)
            ctx = SftStepContext(
                dataset_name=dataset_cfg.name,
                global_step=self.global_step,
                micro_batch_idx=batch_idx,
                gradient_accumulation=1,
                dataset_micro_batches=1,
                forward_mode=dataset_cfg.forward_mode,
                loss_weight=dataset_cfg.loss_weight,
                rank=self._rank,
                world_size=self._world_size,
                device=self.device,
                amp_context=self.amp_context,
                dataloader_config=dataset_cfg.dataloader_config,
                loss_config=dataset_cfg.loss_config,
                is_eval=True,
            )
            with torch.no_grad():
                loss_out = loss_spec.fn(self.model, batch, ctx, self.cfg)
            if not isinstance(loss_out, SftLossOutput):
                raise TypeError(
                    f"Registered SFT loss '{loss_spec.name}' must return SftLossOutput, "
                    f"got {type(loss_out).__name__}."
                )
            eval_metrics = dict(loss_out.metrics)
            if "loss" not in eval_metrics:
                eval_metrics["loss"] = float(loss_out.loss.detach().item())
            return SftEvalOutput(
                metrics=eval_metrics,
                sample_count=_infer_batch_size(batch, self.eval_batch_size),
                reduce_ops=dict(loss_out.reduce_ops),
            )
        return self.get_eval_model_output(batch)

    def _evaluate_single_loader(
        self,
        loader: Any,
        desc: str,
        *,
        dataset_cfg: SftDatasetConfig | None = None,
    ) -> tuple[dict[str, float], set[str]]:
        try:
            total_batches: int | None = len(loader)
        except TypeError:
            total_batches = None

        eval_pbar = tqdm(
            initial=0,
            total=total_batches,
            desc=desc,
            dynamic_ncols=True,
        )

        # Accumulate sample-weighted sums for "mean" metrics and raw sums for "sum"
        # metrics so per-batch sample counts stay exact when drop_last=False.
        mean_weighted_sums: dict[str, float] = {}
        mean_weights: dict[str, float] = {}
        sum_totals: dict[str, float] = {}

        for batch_idx, batch in enumerate(loader):
            raw_output = self._compute_eval_step_output(
                batch, dataset_cfg=dataset_cfg, batch_idx=batch_idx
            )
            eval_pbar.update(1)

            if isinstance(raw_output, SftEvalOutput):
                weight = float(
                    raw_output.sample_count
                    if raw_output.sample_count is not None
                    else _infer_batch_size(batch, self.eval_batch_size)
                )
                for key, value in raw_output.metrics.items():
                    op = _validate_reduce_op(
                        key, raw_output.reduce_ops.get(key, "mean")
                    )
                    if op == "sum":
                        sum_totals[key] = sum_totals.get(key, 0.0) + float(value)
                    else:
                        mean_weighted_sums[key] = (
                            mean_weighted_sums.get(key, 0.0) + float(value) * weight
                        )
                        mean_weights[key] = mean_weights.get(key, 0.0) + weight
            elif isinstance(raw_output, Mapping):
                weight = float(_infer_batch_size(batch, self.eval_batch_size))
                for key, value in raw_output.items():
                    mean_weighted_sums[str(key)] = (
                        mean_weighted_sums.get(str(key), 0.0) + float(value) * weight
                    )
                    mean_weights[str(key)] = mean_weights.get(str(key), 0.0) + weight
            elif isinstance(raw_output, (int, float, np.integer, np.floating)):
                batch_count = float(_infer_batch_size(batch, self.eval_batch_size))
                mean_weighted_sums["eval_accuracy"] = mean_weighted_sums.get(
                    "eval_accuracy", 0.0
                ) + float(raw_output)
                mean_weights["eval_accuracy"] = (
                    mean_weights.get("eval_accuracy", 0.0) + batch_count
                )
            else:
                raise TypeError(
                    "Expected get_eval_model_output() to return SftEvalOutput, "
                    f"Mapping[str, float], or int, got {type(raw_output).__name__}."
                )

        reduced_means = all_reduce_dict(
            mean_weighted_sums, op=torch.distributed.ReduceOp.SUM, align_keys=True
        )
        reduced_weights = all_reduce_dict(
            mean_weights, op=torch.distributed.ReduceOp.SUM, align_keys=True
        )
        reduced_sums = all_reduce_dict(
            sum_totals, op=torch.distributed.ReduceOp.SUM, align_keys=True
        )

        metrics: dict[str, float] = {}
        for key, weighted_total in reduced_means.items():
            denom = max(1.0, float(reduced_weights.get(key, 1.0)))
            metrics[key] = float(weighted_total / denom)
        for key, total in reduced_sums.items():
            metrics[key] = float(total)
        return metrics, set(reduced_sums.keys())

    def run_eval(self):
        loaders = self.eval_data_loaders or {}
        if not loaders and self.eval_data_loader is not None:
            loaders = {"": self.eval_data_loader}
        assert loaders, "eval_data_loader is not set"

        dataset_cfgs = self._eval_dataset_configs or {}

        self._onload_for_eval()
        try:
            with self.worker_timer():
                self.model.eval()
                if len(loaders) == 1 and "" in loaders:
                    metrics, _ = self._evaluate_single_loader(
                        loaders[""], "Evaluate Step"
                    )
                    return metrics

                all_metrics: dict[str, float] = {}
                per_key_values: dict[str, list[float]] = {}
                sum_keys: set[str] = set()
                for ds_name, loader in loaders.items():
                    ds_metrics, ds_sum_keys = self._evaluate_single_loader(
                        loader,
                        f"Evaluate [{ds_name}]",
                        dataset_cfg=dataset_cfgs.get(ds_name),
                    )
                    sum_keys.update(ds_sum_keys)
                    for key, value in ds_metrics.items():
                        all_metrics[f"{ds_name}/{key}"] = value
                        per_key_values.setdefault(key, []).append(value)

                for key, values in per_key_values.items():
                    all_metrics[key] = (
                        float(np.sum(values))
                        if key in sum_keys
                        else float(np.mean(values))
                    )
                return all_metrics
        finally:
            self._offload_after_eval()

    def _compute_micro_batch_loss(
        self, scheduled: ScheduledMicroBatch
    ) -> SftLossOutput:
        assert self._data_scheduler is not None
        ctx = SftStepContext(
            dataset_name=scheduled.dataset_name,
            global_step=self.global_step,
            micro_batch_idx=scheduled.micro_batch_idx,
            gradient_accumulation=self.gradient_accumulation,
            dataset_micro_batches=scheduled.dataset_micro_batches,
            forward_mode=scheduled.dataset_config.forward_mode,
            loss_weight=scheduled.dataset_config.loss_weight,
            rank=self._rank,
            world_size=self._world_size,
            device=self.device,
            amp_context=self.amp_context,
            dataloader_config=scheduled.dataset_config.dataloader_config,
            loss_config=scheduled.dataset_config.loss_config,
        )

        # Dispatch directly via the loss registry whenever configured through
        # data.train_datasets, an explicit actor.sft_loss, or when the subclass
        # did not override get_train_model_output().
        subclass_overrides_train = inspect.unwrap(
            type(self).get_train_model_output
        ) is not inspect.unwrap(FSDPSftWorker.get_train_model_output)
        use_registry_loss = (
            self._configured_via_train_datasets
            or self._use_registered_loss_for_single_dataset
            or not subclass_overrides_train
        )
        if use_registry_loss:
            loss_spec = get_sft_loss_spec(scheduled.dataset_config.loss)
            output = loss_spec.fn(self.model, scheduled.batch, ctx, self.cfg)
            if not isinstance(output, SftLossOutput):
                raise TypeError(
                    f"Registered SFT loss '{loss_spec.name}' must return SftLossOutput, "
                    f"got {type(output).__name__}."
                )
            return output

        raw_out = self.get_train_model_output(scheduled.batch)
        if isinstance(raw_out, SftLossOutput):
            return raw_out
        loss, step_metrics = raw_out
        return SftLossOutput(
            loss=loss,
            metrics={str(k): float(v) for k, v in step_metrics.items()},
        )

    def finalize_train_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        """Optional hook for derived step metrics after cross-rank reduction."""
        return metrics

    def run_training(self):
        assert self._data_scheduler is not None, (
            "Training dataloader is not initialized; set data.train_data_paths "
            "or data.train_datasets."
        )

        self._onload_for_training()
        try:
            with self.worker_timer():
                self.model.train()

                mean_buckets: dict[str, list[float]] = {}
                sum_buckets: dict[str, float] = {}
                multi_dataset = not self._data_scheduler.is_single_dataset
                weighted_total_loss = 0.0

                for scheduled in self._data_scheduler.iter_step(self.global_step):
                    backward_ctx = self.before_micro_batch(
                        self.model,
                        is_last_micro_batch=(scheduled.micro_batch_idx + 1)
                        == self.gradient_accumulation,
                    )

                    loss_out = self._compute_micro_batch_loss(scheduled)
                    loss = loss_out.loss
                    scaled_loss = loss * scheduled.loss_scale
                    weighted_total_loss += (
                        float(loss.detach().item()) * scheduled.loss_scale
                    )

                    with backward_ctx:
                        self.grad_scaler.scale(scaled_loss).backward()

                    step_metrics = dict(loss_out.metrics)
                    if "loss" not in step_metrics:
                        step_metrics["loss"] = float(loss.detach().item())

                    for key, value in step_metrics.items():
                        metric_key = (
                            f"{scheduled.dataset_name}/{key}" if multi_dataset else key
                        )
                        op = _validate_reduce_op(
                            key, loss_out.reduce_ops.get(key, "mean")
                        )
                        if op == "sum":
                            sum_buckets[metric_key] = sum_buckets.get(
                                metric_key, 0.0
                            ) + float(value)
                        else:
                            mean_buckets.setdefault(metric_key, []).append(float(value))

                self._sync_single_dataset_tracking()

                grad_norm, _ = self.optimizer_step()
                self.optimizer.zero_grad(set_to_none=True)

                self.lr_scheduler.step()
                lr_value = float(self.optimizer.param_groups[0]["lr"])
                grad_norm_value = float(grad_norm)

                mean_metrics = {
                    key: float(np.mean(values)) for key, values in mean_buckets.items()
                }
                if multi_dataset:
                    mean_metrics["loss"] = float(weighted_total_loss)
                mean_metrics["learning_rate"] = lr_value
                mean_metrics["grad_norm"] = grad_norm_value

                if self.global_step > 0 and self.global_step % 1000 == 0:
                    clear_memory()

                # Always invoke both aligned reductions unconditionally so ranks with
                # conditional sum metrics never diverge on collective entry.
                reduced_means = all_reduce_dict(
                    mean_metrics, op=torch.distributed.ReduceOp.AVG, align_keys=True
                )
                reduced_sums = all_reduce_dict(
                    sum_buckets, op=torch.distributed.ReduceOp.SUM, align_keys=True
                )
                train_metrics = {**reduced_means, **reduced_sums}
                return self.finalize_train_metrics(train_metrics)
        finally:
            self._offload_after_training()

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        super().save_checkpoint(save_path, step)
        self._save_data_checkpoint(save_path)

    def _save_data_checkpoint(self, save_path: str) -> None:
        """Save per-rank dataset/dataloader positions and RNG state."""
        if not self._uses_unified_data_checkpoint():
            return

        if self._data_scheduler is not None:
            state = self._data_scheduler.state_dict()
        else:
            state = dict(self.data_loader.state_dict())
            state["_rlinf_data_epoch"] = self._data_epoch

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            all_states: list[Any] = [None] * self._world_size
            torch.distributed.all_gather_object(all_states, state)
            if self._rank == 0:
                torch.save(all_states, os.path.join(save_path, "data.pt"))
            torch.distributed.barrier()

            rng_state = get_rng_state()
            all_rng_states: list[Any] = [None] * self._world_size
            torch.distributed.all_gather_object(all_rng_states, rng_state)
            if self._rank == 0:
                torch.save(all_rng_states, os.path.join(save_path, "rng.pt"))
            torch.distributed.barrier()
        else:
            torch.save([state], os.path.join(save_path, "data.pt"))
            torch.save([get_rng_state()], os.path.join(save_path, "rng.pt"))

    def load_checkpoint(self, load_path: str) -> None:
        super().load_checkpoint(load_path)
        self._load_data_checkpoint(load_path)

    def _load_data_checkpoint(self, load_path: str) -> None:
        """Restore per-rank dataset/dataloader positions before RNG state."""
        data_path = os.path.join(load_path, "data.pt")
        if not os.path.exists(data_path):
            return

        if self._data_scheduler is not None:
            all_states = torch.load(data_path, weights_only=False)
            self._data_scheduler.load_state_dict(all_states[self._rank])
            self._sync_single_dataset_tracking()
        elif is_stateful_dataloader(self.data_loader):
            all_states = torch.load(data_path, weights_only=False)
            state = dict(all_states[self._rank])
            self._data_epoch = int(state.pop("_rlinf_data_epoch", 0))
            state.pop("_rlinf_iter_offset", None)
            forward_set_epoch(self.data_loader, self._data_epoch)
            self.data_loader.load_state_dict(state)
            self.data_iter = iter(self.data_loader)
        else:
            return

        rng_path = os.path.join(load_path, "rng.pt")
        if os.path.exists(rng_path):
            all_rng_states = torch.load(rng_path, weights_only=False)
            set_rng_state(all_rng_states[self._rank])

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        """Build a dataloader via the SFT dataloader registry."""
        loader_name = str(
            _cfg_or_default(
                self.cfg.data,
                "sft_dataloader",
                _cfg_or_default(self.cfg.actor.model, "model_type", ""),
            )
        )
        dl_spec = get_sft_dataloader_spec(loader_name)
        return dl_spec.builder(
            self.cfg,
            self._world_size,
            self._rank,
            data_paths,
            eval_dataset,
            OmegaConf.create({}),
        )

    def get_train_model_output(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Default training step invoking the configured registered SFT loss."""
        loss_name = str(_cfg_or_default(self.cfg.actor, "sft_loss", "model_native"))
        loss_spec = get_sft_loss_spec(loss_name)
        raw_loss_cfg = self.cfg.actor.get("sft_loss_config", None)
        loss_cfg_dict = (
            dict(OmegaConf.to_container(raw_loss_cfg, resolve=True))
            if isinstance(raw_loss_cfg, DictConfig)
            else (dict(raw_loss_cfg) if isinstance(raw_loss_cfg, Mapping) else {})
        )
        ctx = SftStepContext(
            dataset_name="default",
            global_step=self.global_step,
            micro_batch_idx=0,
            gradient_accumulation=self.gradient_accumulation,
            dataset_micro_batches=self.gradient_accumulation,
            forward_mode=str(
                _cfg_or_default(self.cfg.actor, "sft_forward_mode", "sft")
            ),
            loss_weight=1.0,
            rank=self._rank,
            world_size=self._world_size,
            device=self.device,
            amp_context=self.amp_context,
            loss_config=loss_cfg_dict,
        )
        loss_out = loss_spec.fn(self.model, batch, ctx, self.cfg)
        return loss_out.loss, loss_out.metrics

    def get_eval_model_output(self, batch: dict[str, Any]):
        raise NotImplementedError(
            "Subclasses must implement get_eval_model_output() or configure "
            "data.eval_datasets to run evaluation."
        )

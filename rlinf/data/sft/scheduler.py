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

"""SFT dataset configuration, multi-dataset batch scheduler, and checkpoint state owner."""

from __future__ import annotations

import difflib
import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from omegaconf import DictConfig, OmegaConf

from rlinf.data.datasets.common.epoch import forward_set_epoch
from rlinf.data.datasets.common.seed import safe_hash
from rlinf.data.sft.registry import get_sft_dataloader_spec
from rlinf.utils.logging import get_logger

try:
    from torchdata.stateful_dataloader import StatefulDataLoader
except ImportError:  # pragma: no cover - optional in minimal CPU environments
    StatefulDataLoader = None

BatchScheduleMode = Literal["quota", "weighted"]

_ALLOWED_DATASET_KEYS: frozenset[str] = frozenset(
    {
        "dataloader",
        "data_paths",
        "micro_batches_per_step",
        "weight",
        "loss",
        "loss_weight",
        "loss_config",
        "forward_mode",
        "dataloader_config",
    }
)


def _require_finite_number(
    value: Any, *, field_name: str, allow_zero: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    if allow_zero:
        if num < 0:
            raise ValueError(f"{field_name} must be >= 0, got {value!r}.")
    elif num <= 0:
        raise ValueError(f"{field_name} must be > 0, got {value!r}.")
    return num


def is_stateful_dataloader(loader: Any) -> bool:
    """Return ``True`` when ``loader`` is a ``torchdata.StatefulDataLoader``."""
    return StatefulDataLoader is not None and isinstance(loader, StatefulDataLoader)


def _loader_num_batches(loader: Any) -> int | None:
    try:
        return len(loader)
    except TypeError:
        return None


@dataclass(frozen=True)
class SftDatasetConfig:
    """Normalized specification for one named training or evaluation SFT dataset."""

    name: str
    dataloader: str
    data_paths: Any = None
    micro_batches_per_step: int = 1
    weight: float = 1.0
    loss: str = "model_native"
    loss_weight: float = 1.0
    loss_config: dict[str, Any] = field(default_factory=dict)
    forward_mode: str = "sft"
    dataloader_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(
        cls,
        name: str,
        raw: Mapping[str, Any],
        *,
        default_dataloader: str | None = None,
        default_loss: str = "model_native",
        default_loss_config: Mapping[str, Any] | None = None,
    ) -> SftDatasetConfig:
        """Validate and normalize a raw YAML mapping into an ``SftDatasetConfig``."""
        if not name:
            raise ValueError("Dataset name must be a non-empty string.")
        data = (
            OmegaConf.to_container(raw, resolve=True)
            if isinstance(raw, DictConfig)
            else dict(raw)
        )
        if not isinstance(data, Mapping):
            raise TypeError(
                f"Expected mapping for dataset '{name}', got {type(data).__name__}."
            )

        unknown_keys = sorted(set(data.keys()) - _ALLOWED_DATASET_KEYS)
        if unknown_keys:
            hints = []
            for key in unknown_keys:
                close = difflib.get_close_matches(
                    key, sorted(_ALLOWED_DATASET_KEYS), n=1, cutoff=0.6
                )
                hint = f" (did you mean '{close[0]}'?)" if close else ""
                hints.append(f"'{key}'{hint}")
            raise ValueError(
                f"Unknown key(s) in dataset '{name}': {', '.join(hints)}. "
                f"Allowed keys: {sorted(_ALLOWED_DATASET_KEYS)}."
            )

        raw_dataloader = data.get("dataloader", None)
        dataloader = default_dataloader if raw_dataloader is None else raw_dataloader
        if not isinstance(dataloader, str) or not dataloader.strip():
            raise ValueError(
                f"dataset '{name}'.dataloader must be a non-empty string, "
                f"got {dataloader!r}."
            )

        raw_mb = data.get("micro_batches_per_step", None)
        mb_per_step = 1 if raw_mb is None else raw_mb
        if isinstance(mb_per_step, bool) or not isinstance(mb_per_step, int):
            raise ValueError(
                f"dataset '{name}'.micro_batches_per_step must be a positive "
                f"integer, got {mb_per_step!r}."
            )
        if mb_per_step <= 0:
            raise ValueError(
                f"dataset '{name}'.micro_batches_per_step must be > 0, "
                f"got {mb_per_step!r}."
            )

        raw_weight = data.get("weight", None)
        weight = _require_finite_number(
            1.0 if raw_weight is None else raw_weight,
            field_name=f"dataset '{name}'.weight",
        )

        raw_loss = data.get("loss", None)
        loss = default_loss if raw_loss is None else raw_loss
        if not isinstance(loss, str) or not loss.strip():
            raise ValueError(
                f"dataset '{name}'.loss must be a non-empty string, got {loss!r}."
            )

        raw_loss_weight = data.get("loss_weight", None)
        loss_weight = _require_finite_number(
            1.0 if raw_loss_weight is None else raw_loss_weight,
            field_name=f"dataset '{name}'.loss_weight",
            allow_zero=True,
        )

        raw_forward_mode = data.get("forward_mode", None)
        forward_mode = "sft" if raw_forward_mode is None else raw_forward_mode
        if not isinstance(forward_mode, str) or not forward_mode.strip():
            raise ValueError(
                f"dataset '{name}'.forward_mode must be a non-empty string, "
                f"got {forward_mode!r}."
            )

        dataloader_cfg = data.get("dataloader_config", None) or {}
        if not isinstance(dataloader_cfg, Mapping):
            raise TypeError(
                f"Expected mapping for dataset '{name}'.dataloader_config, "
                f"got {type(dataloader_cfg).__name__}."
            )

        raw_loss_cfg = data.get("loss_config", None)
        if raw_loss_cfg is None and raw_loss is None and default_loss_config:
            loss_cfg: Mapping[str, Any] = default_loss_config
        else:
            loss_cfg = raw_loss_cfg or {}
        if not isinstance(loss_cfg, Mapping):
            raise TypeError(
                f"Expected mapping for dataset '{name}'.loss_config, "
                f"got {type(loss_cfg).__name__}."
            )

        return cls(
            name=name,
            dataloader=dataloader.strip(),
            data_paths=data.get("data_paths", None),
            micro_batches_per_step=mb_per_step,
            weight=weight,
            loss=loss.strip(),
            loss_weight=loss_weight,
            loss_config=dict(loss_cfg),
            forward_mode=forward_mode.strip(),
            dataloader_config=dict(dataloader_cfg),
        )


@dataclass
class _ManagedDataset:
    """Mutable runtime state for one dataset owned by ``SftDataScheduler``."""

    config: SftDatasetConfig
    loader: Any
    data_config: Any
    iterator: Iterator[Any] | None = None
    epoch: int = 0
    iter_offset: int = 0


@dataclass(frozen=True)
class ScheduledMicroBatch:
    """One scheduled micro-batch yielded within an optimizer step."""

    dataset_name: str
    dataset_config: SftDatasetConfig
    batch: Any
    micro_batch_idx: int
    dataset_micro_batches: int
    loss_scale: float


class SftDataScheduler:
    """Schedule, iterate, and checkpoint 1..K named SFT datasets.

    Iterators are created lazily on first draw so worker initialization (seeding)
    and checkpoint restoration run before ``DataLoader`` worker processes spawn.
    """

    FORMAT_VERSION = 2

    def __init__(
        self,
        datasets: Sequence[tuple[SftDatasetConfig, Any, Any]],
        *,
        gradient_accumulation: int,
        schedule: BatchScheduleMode = "quota",
        seed: int = 42,
    ) -> None:
        if not datasets:
            raise ValueError(
                "Expected at least one dataset in SftDataScheduler, got 0."
            )
        if gradient_accumulation <= 0:
            raise ValueError(
                f"Expected gradient_accumulation > 0, got {gradient_accumulation}."
            )
        if schedule not in ("quota", "weighted"):
            raise ValueError(
                f"Expected schedule to be 'quota' or 'weighted', got {schedule!r}."
            )

        self._gradient_accumulation = int(gradient_accumulation)
        self._schedule: BatchScheduleMode = schedule
        self._seed = int(seed)
        self._datasets: dict[str, _ManagedDataset] = {}

        for dataset_cfg, loader, data_cfg in datasets:
            if dataset_cfg.name in self._datasets:
                raise ValueError(
                    f"Duplicate dataset name '{dataset_cfg.name}' in SftDataScheduler."
                )
            self._datasets[dataset_cfg.name] = _ManagedDataset(
                config=dataset_cfg,
                loader=loader,
                data_config=data_cfg,
            )

        self._dataset_order = list(self._datasets.keys())
        if self._schedule == "quota":
            total_quota = sum(
                self._datasets[name].config.micro_batches_per_step
                for name in self._dataset_order
            )
            if total_quota != self._gradient_accumulation:
                raise ValueError(
                    "In 'quota' batch_schedule mode, sum(micro_batches_per_step) "
                    f"must equal gradient_accumulation ({self._gradient_accumulation}), "
                    f"got {total_quota} across datasets "
                    f"{[(n, self._datasets[n].config.micro_batches_per_step) for n in self._dataset_order]}."
                )
            self._sampling_probs = None
        else:
            raw_weights = np.array(
                [self._datasets[name].config.weight for name in self._dataset_order],
                dtype=np.float64,
            )
            self._sampling_probs = raw_weights / raw_weights.sum()

    @classmethod
    def from_config(
        cls,
        cfg: DictConfig,
        *,
        datasets_cfg: Mapping[str, Any],
        world_size: int,
        rank: int,
        gradient_accumulation: int,
    ) -> SftDataScheduler:
        """Build an ``SftDataScheduler`` from a Hydra ``data.train_datasets`` mapping."""
        raw_schedule = cfg.data.get("batch_schedule", None)
        schedule: BatchScheduleMode = (
            "quota" if raw_schedule is None else str(raw_schedule)
        )
        raw_seed = cfg.actor.get("seed", None)
        seed = 42 if raw_seed is None else int(raw_seed)
        default_dataloader = cfg.data.get(
            "sft_dataloader", None
        ) or cfg.actor.model.get("model_type", None)
        default_loss = cfg.actor.get("sft_loss", None) or "model_native"
        raw_default_loss_cfg = cfg.actor.get("sft_loss_config", None)
        default_loss_cfg = (
            OmegaConf.to_container(raw_default_loss_cfg, resolve=True)
            if isinstance(raw_default_loss_cfg, DictConfig)
            else raw_default_loss_cfg
        )

        built_datasets: list[tuple[SftDatasetConfig, Any, Any]] = []
        for dataset_name, raw_entry in datasets_cfg.items():
            dataset_cfg = SftDatasetConfig.from_mapping(
                str(dataset_name),
                raw_entry,
                default_dataloader=default_dataloader,
                default_loss=str(default_loss),
                default_loss_config=(
                    default_loss_cfg if isinstance(default_loss_cfg, Mapping) else None
                ),
            )
            dl_spec = get_sft_dataloader_spec(dataset_cfg.dataloader)
            dataloader_sub_cfg = OmegaConf.create(dataset_cfg.dataloader_config)
            loader, data_cfg = dl_spec.builder(
                cfg,
                world_size,
                rank,
                dataset_cfg.data_paths,
                False,
                dataloader_sub_cfg,
            )
            built_datasets.append((dataset_cfg, loader, data_cfg))

        return cls(
            built_datasets,
            gradient_accumulation=gradient_accumulation,
            schedule=schedule,
            seed=seed,
        )

    @property
    def is_single_dataset(self) -> bool:
        """Return ``True`` when scheduling exactly one dataset."""
        return len(self._datasets) == 1

    @property
    def dataset_names(self) -> tuple[str, ...]:
        """Return dataset names in declared configuration order."""
        return tuple(self._dataset_order)

    @property
    def schedule(self) -> BatchScheduleMode:
        """Return the active micro-batch scheduling policy."""
        return self._schedule

    @property
    def primary_dataset(self) -> _ManagedDataset:
        """Return the first declared dataset (used for single-dataset compatibility)."""
        return self._datasets[self._dataset_order[0]]

    def get_dataset_loader(self, name: str) -> Any:
        """Return the underlying dataloader for ``name``."""
        return self._datasets[name].loader

    def get_dataset_config(self, name: str) -> SftDatasetConfig:
        """Return the ``SftDatasetConfig`` for ``name``."""
        return self._datasets[name].config

    def get_dataset_epoch(self, name: str) -> int:
        """Return the current epoch counter for ``name``."""
        return self._datasets[name].epoch

    def get_dataset_iter_offset(self, name: str) -> int:
        """Return the current iterator offset within the epoch for ``name``."""
        return self._datasets[name].iter_offset

    def plan_step(self, global_step: int) -> list[str]:
        """Return the ordered list of dataset names for ``global_step``.

        Deterministic across all DP ranks given identical ``(seed, global_step)``.
        """
        if self._schedule == "quota":
            plan: list[str] = []
            for name in self._dataset_order:
                plan.extend([name] * self._datasets[name].config.micro_batches_per_step)
            return plan

        assert self._sampling_probs is not None
        plan = []
        for mb_idx in range(self._gradient_accumulation):
            rng = np.random.default_rng(safe_hash((self._seed, global_step, mb_idx)))
            idx = int(rng.choice(len(self._dataset_order), p=self._sampling_probs))
            plan.append(self._dataset_order[idx])
        return plan

    def _next_batch(self, dataset: _ManagedDataset) -> Any:
        if dataset.iterator is None:
            dataset.iterator = iter(dataset.loader)
        try:
            batch = next(dataset.iterator)
            dataset.iter_offset += 1
            return batch
        except StopIteration:
            dataset.epoch += 1
            get_logger().info(
                "Dataset '%s' exhausted, advancing to epoch %d.",
                dataset.config.name,
                dataset.epoch,
            )
            forward_set_epoch(dataset.loader, dataset.epoch)
            dataset.iterator = iter(dataset.loader)
            try:
                batch = next(dataset.iterator)
            except StopIteration as exc:
                raise ValueError(
                    f"Dataset '{dataset.config.name}' yielded 0 batches after "
                    f"resetting to epoch {dataset.epoch}."
                ) from exc
            dataset.iter_offset = 1
            return batch

    def iter_step(self, global_step: int) -> Iterator[ScheduledMicroBatch]:
        """Yield ``gradient_accumulation`` scheduled micro-batches for one step."""
        plan = self.plan_step(global_step)
        counts = Counter(plan)

        for mb_idx, name in enumerate(plan):
            dataset = self._datasets[name]
            batch = self._next_batch(dataset)
            dataset_mbs = counts[name]
            if self._schedule == "quota":
                loss_scale = (
                    dataset.config.loss_weight / dataset.config.micro_batches_per_step
                )
            else:
                loss_scale = dataset.config.loss_weight / self._gradient_accumulation

            yield ScheduledMicroBatch(
                dataset_name=name,
                dataset_config=dataset.config,
                batch=batch,
                micro_batch_idx=mb_idx,
                dataset_micro_batches=dataset_mbs,
                loss_scale=loss_scale,
            )

    def steps_per_epoch(self) -> int:
        """Estimate optimizer steps per epoch across sized datasets (0 if unsized)."""
        if self._schedule == "quota":
            limits: list[int] = []
            for name in self._dataset_order:
                dataset = self._datasets[name]
                loader_len = _loader_num_batches(dataset.loader)
                if loader_len is None:
                    continue
                if loader_len == 0:
                    raise ValueError(
                        f"Dataset '{name}' dataloader has length 0; expected >= 1 batch."
                    )
                limits.append(
                    max(1, loader_len // dataset.config.micro_batches_per_step)
                )
            return min(limits) if limits else 0

        sized_totals: list[int] = []
        for name in self._dataset_order:
            loader_len = _loader_num_batches(self._datasets[name].loader)
            if loader_len is None:
                continue
            if loader_len == 0:
                raise ValueError(
                    f"Dataset '{name}' dataloader has length 0; expected >= 1 batch."
                )
            sized_totals.append(loader_len)
        if not sized_totals:
            return 0
        return max(1, sum(sized_totals) // self._gradient_accumulation)

    def has_stateful_loaders(self) -> bool:
        """Return ``True`` if any managed dataset uses ``StatefulDataLoader``."""
        return any(
            is_stateful_dataloader(dataset.loader)
            for dataset in self._datasets.values()
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize all dataset positions and ``StatefulDataLoader`` states."""
        if self.is_single_dataset:
            dataset = self.primary_dataset
            if is_stateful_dataloader(dataset.loader):
                state = dict(dataset.loader.state_dict())
                state["_rlinf_data_epoch"] = dataset.epoch
                state["_rlinf_iter_offset"] = dataset.iter_offset
                return state

        datasets_state: dict[str, dict[str, Any]] = {}
        for name in self._dataset_order:
            dataset = self._datasets[name]
            loader_state = (
                dataset.loader.state_dict()
                if is_stateful_dataloader(dataset.loader)
                else None
            )
            datasets_state[name] = {
                "epoch": dataset.epoch,
                "iter_offset": dataset.iter_offset,
                "loader_state": loader_state,
            }
        return {
            "format_version": self.FORMAT_VERSION,
            "datasets": datasets_state,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore all dataset epochs, offsets, and ``StatefulDataLoader`` states."""
        if state.get("format_version") == self.FORMAT_VERSION and "datasets" in state:
            datasets_state = state["datasets"]
            for name in self._dataset_order:
                if name not in datasets_state:
                    raise KeyError(
                        f"Missing dataset '{name}' in checkpoint data state; "
                        f"available datasets: {sorted(datasets_state.keys())}."
                    )
                entry = datasets_state[name]
                self._restore_dataset(
                    self._datasets[name],
                    epoch=int(entry["epoch"]),
                    iter_offset=int(entry.get("iter_offset", 0)),
                    loader_state=entry.get("loader_state"),
                )
            return

        if not self.is_single_dataset:
            raise ValueError(
                "Cannot load legacy single-dataset checkpoint state into a "
                f"{len(self._datasets)}-dataset SftDataScheduler."
            )
        legacy = dict(state)
        epoch = int(legacy.pop("_rlinf_data_epoch", 0))
        iter_offset = int(legacy.pop("_rlinf_iter_offset", 0))
        loader_state = (
            legacy if is_stateful_dataloader(self.primary_dataset.loader) else None
        )
        self._restore_dataset(
            self.primary_dataset,
            epoch=epoch,
            iter_offset=iter_offset,
            loader_state=loader_state,
        )

    @staticmethod
    def _restore_dataset(
        dataset: _ManagedDataset,
        *,
        epoch: int,
        iter_offset: int,
        loader_state: Mapping[str, Any] | None,
    ) -> None:
        # Drop any existing iterator before restoring StatefulDataLoader state.
        dataset.iterator = None
        dataset.epoch = epoch
        dataset.iter_offset = iter_offset
        forward_set_epoch(dataset.loader, epoch)
        if loader_state is not None and is_stateful_dataloader(dataset.loader):
            dataset.loader.load_state_dict(dict(loader_state))
            return

        if iter_offset <= 0:
            return
        iterator = iter(dataset.loader)
        consumed = 0
        for _ in range(iter_offset):
            try:
                next(iterator)
                consumed += 1
            except StopIteration:
                dataset.epoch += 1
                forward_set_epoch(dataset.loader, dataset.epoch)
                iterator = iter(dataset.loader)
                next(iterator)
                consumed = 1
        dataset.iterator = iterator
        dataset.iter_offset = consumed

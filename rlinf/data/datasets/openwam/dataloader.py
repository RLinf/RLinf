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

"""Build an RLinf SFT loader from OpenWAM's native dataset readers."""

from __future__ import annotations

from typing import Any

import torch
from omegaconf import ListConfig, OmegaConf
from torch.utils.data.distributed import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader


def _place_mixture_under_root(dl_cfg: Any, root: str) -> None:
    """Point every enabled mixture source at ``<root>/<name>``.

    OpenWAM's ``MixtureDataset.from_config`` reads ``datasets.<name>.dataset_dir``
    (or ``datasets[i].dataset_dir`` with ``type`` as the name) and ignores a
    top-level ``dataset_dir``, so RLinf's single data root maps to one
    sub-directory per source, named after the source.
    """
    entries = dl_cfg.get("datasets", None)
    if entries is None:
        raise ValueError("OpenWAM mixture dataloader config has no datasets section.")
    if isinstance(entries, ListConfig):
        names = [str(sub.get("type", f"source_{i}")) for i, sub in enumerate(entries)]
        if len(set(names)) != len(names):
            raise ValueError(
                "OpenWAM mixture sources must have distinct types to be placed "
                f"under one root; got {names}. Use the dict layout instead."
            )
        items = list(zip(names, entries))
    else:
        items = [(str(name), sub) for name, sub in entries.items()]
    for name, sub in items:
        if sub is None or not sub.get("enabled", True):
            continue
        sub.dataset_dir = f"{root}/{name}"


def build_openwam_sft_dataloader(
    cfg: Any, world_size: int, rank: int, data_paths: Any, eval_dataset: bool = False
) -> tuple[StatefulDataLoader, dict[str, Any]]:
    """Construct a distributed ``StatefulDataLoader`` yielding lists of native samples."""
    if isinstance(data_paths, (list, tuple, ListConfig)):
        dataset_dirs = [str(path) for path in data_paths if path is not None]
    elif data_paths is None:
        dataset_dirs = []
    else:
        dataset_dirs = [str(data_paths)]
    if not dataset_dirs:
        field = "data.val_data_paths" if eval_dataset else "data.train_data_paths"
        raise ValueError(f"OpenWAM SFT requires {field}.")

    config_path = f"{cfg.actor.model.model_path}/config.yaml"
    native_cfg = OmegaConf.load(config_path)
    if not hasattr(native_cfg, "dataloader"):
        raise ValueError(f"OpenWAM config has no dataloader section: {config_path}")
    native_dl = native_cfg.dataloader.copy()
    split = "val" if eval_dataset else "train"
    native_dl.split = split
    overrides = OmegaConf.select(cfg, "data.openwam", default=None)
    is_mixture = str(native_dl.get("type", "")) == "mixture"

    from openwam.dataloader.registry import build_dataset

    datasets = []
    if is_mixture:
        if len(dataset_dirs) != 1:
            raise ValueError(
                "OpenWAM mixture checkpoints take exactly one data root: each "
                "source datasets.<name> is read from <root>/<name>. Got "
                f"{dataset_dirs}; override single sources with "
                "data.openwam.datasets.<name>.dataset_dir instead."
            )
        dl_cfg = native_dl.copy()
        _place_mixture_under_root(dl_cfg, dataset_dirs[0])
        if overrides is not None:
            dl_cfg = OmegaConf.merge(dl_cfg, overrides)
        datasets.append(build_dataset(dl_cfg, split=split))
    else:
        if overrides is not None:
            native_dl = OmegaConf.merge(native_dl, overrides)
        for dataset_dir in dataset_dirs:
            dl_cfg = native_dl.copy()
            dl_cfg.dataset_dir = dataset_dir
            datasets.append(build_dataset(dl_cfg, split=split))

    per_dataset = {d: len(ds) for d, ds in zip(dataset_dirs, datasets)}
    if sum(per_dataset.values()) == 0:
        raise ValueError(
            f"OpenWAM {split} dataset is empty: {per_dataset}. "
            "Check data paths and the checkpoint's dataloader config."
        )
    dataset = (
        datasets[0] if len(datasets) == 1 else torch.utils.data.ConcatDataset(datasets)
    )
    sampler = DistributedSampler(
        dataset,
        num_replicas=int(world_size),
        rank=int(rank),
        shuffle=not eval_dataset,
        drop_last=not eval_dataset,
        seed=int(OmegaConf.select(cfg, "actor.seed", default=0)),
    )
    batch_size = (
        int(cfg.actor.get("eval_batch_size", cfg.actor.micro_batch_size))
        if eval_dataset
        else int(cfg.actor.micro_batch_size)
    )
    num_workers = int(OmegaConf.select(cfg, "data.num_workers", default=0))
    prefetch_factor = int(OmegaConf.select(cfg, "data.prefetch_factor", default=2))
    loader = StatefulDataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=list,
        pin_memory=True,
        drop_last=not eval_dataset,
        # MixtureDataset reshuffles its index map in set_epoch, which forked
        # persistent workers would never observe.
        persistent_workers=num_workers > 0 and not is_mixture,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )
    if len(loader) == 0 and not eval_dataset:
        raise ValueError(
            "OpenWAM training loader has zero batches: "
            f"num_samples={len(dataset)}, world_size={world_size}, "
            f"batch_size={batch_size}, drop_last=True. "
            "Add more data or reduce the actor world size/batch size."
        )
    return loader, {
        "dataset_type": str(native_dl.type),
        "dataset_dir": dataset_dirs[0] if len(dataset_dirs) == 1 else dataset_dirs,
        "num_samples": len(dataset),
        "num_samples_per_dataset": per_dataset,
    }

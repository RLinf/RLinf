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

"""Flux Action window loading with exact SFT checkpoint continuation."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from omegaconf import ListConfig
from torchdata.stateful_dataloader import StatefulDataLoader


def _generator_seed(seed: int, epoch: int, rank: int) -> int:
    digest = hashlib.sha256(f"{seed}:{epoch}:{rank}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


class Flux3StatefulDataLoader(StatefulDataLoader):
    """Count batches returned to the trainer, excluding worker prefetch."""

    def __init__(self, *args: Any, data_contract: str, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._data_contract = data_contract
        self._batches_consumed = int(self.dataset.skip_batches)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self._count_yielded(super().__iter__())

    def _count_yielded(self, iterator: Iterator[Any]) -> Iterator[dict[str, Any]]:
        for batch in iterator:
            self._batches_consumed += 1
            yield batch

    def __len__(self) -> int:
        return int(self.dataset.batches_per_rank)

    def _set_position(self, epoch: int, batches_consumed: int) -> None:
        if epoch < 0 or not 0 <= batches_consumed <= len(self):
            raise ValueError(
                f"Flux3 data position requires epoch >= 0 and consumed batches in [0, {len(self)}], "
                f"got epoch={epoch}, batches_consumed={batches_consumed}"
            )
        self.dataset.epoch = int(epoch)
        self.dataset.skip_batches = int(batches_consumed)
        self._batches_consumed = int(batches_consumed)
        self.generator.manual_seed(
            _generator_seed(self.dataset.seed, self.dataset.epoch, self.dataset.rank)
        )

    def set_epoch(self, epoch: int) -> None:
        """Start an epoch from its first batch with its deterministic worker seed."""
        self._set_position(epoch, 0)

    def state_dict(self) -> dict[str, Any]:
        """Save the logical data position without starting or snapshotting workers."""
        from flux_action.training.data import DataPosition

        position = DataPosition(
            epoch=int(self.dataset.epoch),
            batches_consumed=self._batches_consumed,
            world_size=int(self.dataset.world_size),
            num_workers=int(self.dataset.num_workers),
            windows_per_rank=int(self.dataset.windows_per_rank),
        )
        return {"position": position.to_dict(), "data_contract": self._data_contract}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore an identical dataset and topology at its next unconsumed batch."""
        from flux_action.training.data import DataPosition

        position = DataPosition.from_dict(state_dict["position"])
        expected_topology = {
            "world_size": int(self.dataset.world_size),
            "num_workers": int(self.dataset.num_workers),
            "windows_per_rank": int(self.dataset.windows_per_rank),
        }
        if not position.matches(**expected_topology):
            actual_topology = {
                "world_size": position.world_size,
                "num_workers": position.num_workers,
                "windows_per_rank": position.windows_per_rank,
            }
            raise ValueError(
                "Flux3 checkpoint data topology differs from this run: "
                f"expected {expected_topology}, got {actual_topology}"
            )
        saved_contract = state_dict["data_contract"]
        if saved_contract != self._data_contract:
            raise ValueError(
                "Flux3 checkpoint data contract differs from this run: "
                f"expected {self._data_contract}, got {saved_contract}"
            )
        super().load_state_dict({})
        self._set_position(position.epoch, position.batches_consumed)


def _data_contract(
    manifest: dict[str, Any],
    *,
    seed: int,
    grad_accumulation: int,
    decoder: str,
    frame_hw: tuple[int, int],
    visits_per_epoch: int,
    n_obs_steps: int | None,
) -> str:
    payload = {
        "manifest": manifest,
        "seed": seed,
        "split": "train",
        "grad_accumulation": grad_accumulation,
        "decoder": decoder,
        "frame_hw": frame_hw,
        "visits_per_epoch": visits_per_epoch,
        "n_obs_steps": n_obs_steps,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_flux3_sft_dataloader(
    cfg: Any,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
) -> tuple[Flux3StatefulDataLoader, dict[str, Any]]:
    """Build one rank's native window loader from an indexed dataset directory."""
    if eval_dataset:
        raise NotImplementedError("Flux3 SFT eval dataloader is not supported yet.")
    if isinstance(data_paths, (list, tuple, ListConfig)):
        paths = [str(path) for path in data_paths if path is not None]
        if len(paths) != 1:
            raise ValueError(
                f"Flux3 SFT requires exactly one index directory, got {paths}"
            )
        index_dir = Path(paths[0])
    elif data_paths is None:
        raise ValueError(
            "Flux3 SFT requires data.train_data_paths to name an index directory."
        )
    else:
        index_dir = Path(str(data_paths))

    native_cfg = cfg.data.get("flux3_action", {})
    source_root = native_cfg.get("source_root")
    if source_root is None:
        raise ValueError(
            "Flux3 SFT requires data.flux3_action.source_root for the source videos; "
            f"the index directory is {index_dir}."
        )

    from flux_action.data.droid.index import ROWS_FILENAME
    from flux_action.data.droid.video import FRAME_HW
    from flux_action.training.data import WindowDataset, load_manifest

    micro_batch_size = int(cfg.actor.micro_batch_size)
    global_batch_size = int(cfg.actor.global_batch_size)
    if micro_batch_size < 1 or global_batch_size % (micro_batch_size * world_size) != 0:
        raise ValueError(
            "Flux3 SFT requires positive actor.micro_batch_size and a global batch divisible "
            f"by micro_batch_size * world_size, got micro={micro_batch_size}, "
            f"global={global_batch_size}, world_size={world_size}"
        )
    grad_accumulation = global_batch_size // micro_batch_size // world_size
    configured_workers = int(cfg.data.get("num_workers", 4))
    if configured_workers < 0:
        raise ValueError(
            f"Flux3 data.num_workers must be non-negative, got {configured_workers}"
        )
    num_workers = max(1, configured_workers)
    seed = int(cfg.actor.seed)
    decoder = str(native_cfg.get("decoder", "ffmpeg"))
    frame_hw = tuple(int(value) for value in native_cfg.get("frame_hw", FRAME_HW))
    if len(frame_hw) != 2:
        raise ValueError(f"Flux3 frame_hw must contain (height, width), got {frame_hw}")
    visits_per_epoch = int(native_cfg.get("visits_per_epoch", 1))
    configured_history = native_cfg.get("n_obs_steps")
    n_obs_steps = int(configured_history) if configured_history is not None else None

    manifest = load_manifest(index_dir / "manifest.json")
    contract = _data_contract(
        manifest,
        seed=seed,
        grad_accumulation=grad_accumulation,
        decoder=decoder,
        frame_hw=frame_hw,
        visits_per_epoch=visits_per_epoch,
        n_obs_steps=n_obs_steps,
    )
    dataset = WindowDataset(
        manifest,
        str(source_root),
        index_dir / ROWS_FILENAME,
        seed=seed,
        epoch=0,
        rank=int(rank),
        world_size=int(world_size),
        num_workers=num_workers,
        windows_per_rank=micro_batch_size,
        skip_batches=0,
        grad_accumulation=grad_accumulation,
        decoder=decoder,
        frame_hw=frame_hw,
        visits_per_epoch=visits_per_epoch,
        split="train",
        n_obs_steps=n_obs_steps,
    )

    from rlinf.models.embodiment.flux3_action.sft_collate import collate_windows

    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": micro_batch_size,
        "drop_last": True,
        "collate_fn": collate_windows,
        "pin_memory": True,
        "num_workers": configured_workers,
        "generator": torch.Generator().manual_seed(_generator_seed(seed, 0, int(rank))),
        "data_contract": contract,
    }
    if configured_workers > 0:
        loader_kwargs.update(
            prefetch_factor=int(cfg.data.get("prefetch_factor", 2)),
            in_order=True,
        )
        if sys.platform.startswith("linux"):
            # The worker is constructed after accelerator setup; forkserver avoids inherited device state.
            loader_kwargs["multiprocessing_context"] = "forkserver"
    loader = Flux3StatefulDataLoader(**loader_kwargs)
    return loader, {
        "dataset_type": "flux_action_window",
        "num_samples": int(dataset.n_positions),
        "num_batches": int(dataset.batches_per_rank),
        "data_contract": contract,
    }

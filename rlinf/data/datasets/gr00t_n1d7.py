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


"""Complete GR00T action windows and the resumable, globally shuffled stream."""

from __future__ import annotations

import hashlib
import inspect
import json
import random
from bisect import bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy, deepcopy
from functools import cache
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.state_action.state_action_processor import StateActionProcessor
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from omegaconf import DictConfig
    from torchdata.stateful_dataloader import StatefulDataLoader

ACTION_CLIP_KEY = "action_clip_outliers"


CAMERAS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
STATE_KEYS = [
    "base_position",
    "base_rotation",
    "end_effector_position_relative",
    "end_effector_rotation_relative",
    "gripper_qpos",
]
ACTION_KEYS = [
    "base_motion",
    "control_mode",
    "end_effector_position",
    "end_effector_rotation",
    "gripper_close",
]
LANGUAGE_KEY = "annotation.human.task_description"


def modality_dict(horizon: int = 40) -> dict:
    """Map one observation to a horizon of chronological actions."""
    return {
        "video": {"delta_indices": [0], "modality_keys": CAMERAS},
        "state": {"delta_indices": [0], "modality_keys": STATE_KEYS},
        "action": {"delta_indices": list(range(horizon)), "modality_keys": ACTION_KEYS},
        "language": {"delta_indices": [0], "modality_keys": [LANGUAGE_KEY]},
    }


class WindowIndex:
    """Map each legal H-frame target to one (episode row, start frame)."""

    def __init__(self, lengths: list[int], horizon: int) -> None:
        if horizon <= 0 or not lengths or any(n < horizon for n in lengths):
            raise ValueError(
                "Expected nonempty episodes with length >= positive horizon"
            )
        self.ends = list(accumulate(n - horizon + 1 for n in lengths))

    def __len__(self) -> int:
        return self.ends[-1]

    def locate(self, index: int) -> tuple[int, int]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = bisect_right(self.ends, index)
        return row, index - (self.ends[row - 1] if row else 0)


class WindowSampler:
    """Shard an infinite shuffled-window stream without dropping epoch tails."""

    def __init__(self, size: int, seed: int, rank: int, world_size: int) -> None:
        if size <= 0 or world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError("Expected positive size/world size and rank in range")
        self.size, self.seed, self.rank, self.world_size = size, seed, rank, world_size

    def __iter__(self) -> _WindowIterator:
        return _WindowIterator(self)

    def state_dict(self) -> dict:
        return {
            "size": self.size,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
        }

    def load_state_dict(self, state: dict) -> None:
        if state != self.state_dict():
            raise ValueError("Window sampler identity changed on resume")


class _WindowIterator:
    def __init__(self, sampler: WindowSampler) -> None:
        self.sampler = sampler
        self.cursor = 0
        self.cached_epoch = -1
        self.order = []

    def __iter__(self) -> _WindowIterator:
        return self

    def __next__(self) -> tuple[int, int]:
        sampler = self.sampler
        position = self.cursor * sampler.world_size + sampler.rank
        epoch, offset = divmod(position, sampler.size)
        if epoch != self.cached_epoch:
            self.order = list(range(sampler.size))
            random.Random(f"{sampler.seed}:{epoch}:window").shuffle(self.order)
            self.cached_epoch = epoch
        result = epoch, self.order[offset]
        self.cursor += 1
        return result

    def state_dict(self) -> dict:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        cursor = state["cursor"]
        if type(cursor) is not int or cursor < 0:
            raise ValueError("Window cursor must be a nonnegative integer")
        self.cursor = cursor
        self.cached_epoch = -1


def sample_seed(seed: int, epoch: int, episode: int, purpose: int = 0) -> int:
    """Return the reproducible seed for a sample and augmentation stream."""
    return int(
        np.random.SeedSequence([seed, epoch, episode, purpose]).generate_state(1)[0]
    )


@contextmanager
def deterministic_augmentation(
    seed: int, processor: Gr00tN1d7Processor
) -> Iterator[None]:
    """An item's augmentation is independent of worker count and prefetch history."""
    py_state, np_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        if hasattr(processor.train_image_transform, "set_random_seed"):
            processor.train_image_transform.set_random_seed(seed)
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def configure_action_clipping(
    bundle: dict, data_config: dict, *, restoring: bool = False
) -> dict:
    """Resolve a new policy or require the checkpoint's saved policy."""
    result = deepcopy(bundle)
    for values in (result, data_config):
        if ACTION_CLIP_KEY in values and type(values[ACTION_CLIP_KEY]) is not bool:
            raise TypeError("action_clip_outliers must be a boolean")
    if ACTION_CLIP_KEY in data_config:
        requested = data_config[ACTION_CLIP_KEY]
        if restoring and (
            ACTION_CLIP_KEY not in result or result[ACTION_CLIP_KEY] != requested
        ):
            raise ValueError(
                "action_clip_outliers conflicts with the checkpoint policy"
            )
        result[ACTION_CLIP_KEY] = requested
    return result


def _allocate_action_processor() -> StateActionProcessor:
    """Allocate a copy without reloading statistics or changing training mode."""
    return object.__new__(_action_processor_type())


@cache
def _action_processor_type() -> type[StateActionProcessor]:
    """Import the optional Isaac-GR00T SDK only when processing actions."""
    from gr00t.configs.data.embodiment_configs import ActionRepresentation
    from gr00t.data.state_action.state_action_processor import StateActionProcessor
    from gr00t.data.utils import unnormalize_values_meanstd

    class ActionClippingProcessor(StateActionProcessor):
        """Keep the saved state policy while selecting action clipping separately."""

        def __reduce__(self):
            # A spawned worker needs a module-level constructor for this lazy subclass.
            return _allocate_action_processor, (), vars(self)

        def __init__(self, *, action_clip_outliers: bool, **kwargs) -> None:
            if type(action_clip_outliers) is not bool:
                raise TypeError("action_clip_outliers must be a boolean")
            self.action_clip_outliers = action_clip_outliers
            super().__init__(**kwargs)

        def apply_action(
            self, action: dict, embodiment_tag: str, state: dict | None = None
        ) -> dict:
            # A shallow view avoids mutating state normalization or concurrent calls.
            action_view = copy(self)
            action_view.clip_outliers = self.action_clip_outliers
            return StateActionProcessor.apply_action(
                action_view, action, embodiment_tag, state=state
            )

        def unapply_action(
            self, action: dict, embodiment_tag: str, state: dict | None = None
        ) -> dict:
            if self.action_clip_outliers:
                return super().unapply_action(action, embodiment_tag, state=state)

            config = self.modality_configs[embodiment_tag]["action"]
            outputs = {}
            mean_std_keys = config.mean_std_embedding_keys or ()
            for key in config.modality_keys:
                if key not in action:
                    raise KeyError(
                        f"Missing action group {key!r} for {embodiment_tag!r}"
                    )
                params = self.norm_params[embodiment_tag]["action"][key]
                if key in mean_std_keys:
                    outputs[key] = unnormalize_values_meanstd(action[key], params)
                else:
                    outputs[key] = (action[key] + 1.0) / 2.0 * (
                        params["max"] - params["min"]
                    ) + params["min"]

            if config.action_configs is not None:
                for key, action_config in zip(
                    config.modality_keys, config.action_configs, strict=True
                ):
                    if (
                        action_config.rep != ActionRepresentation.RELATIVE
                        or not self.use_relative_action
                    ):
                        continue
                    state_key = action_config.state_key or key
                    if state is None or state_key not in state:
                        raise ValueError(
                            f"Expected reference state {state_key!r} for relative action {key!r}"
                        )
                    values = outputs[key]
                    batched = values.ndim == 3
                    if values.ndim not in (2, 3):
                        raise ValueError(
                            "Expected relative actions with shape [T,D] or [B,T,D]"
                        )
                    references = state[state_key]
                    if references.ndim == 2:
                        references = references[None, :]
                    if not batched:
                        values = values[None, :]
                    converted = [
                        self._convert_to_absolute_action(
                            action=value,
                            reference_state=reference[-1],
                            action_type=action_config.type,
                            action_format=action_config.format,
                        )
                        for reference, value in zip(references, values, strict=True)
                    ]
                    outputs[key] = (
                        np.stack(converted, axis=0) if batched else converted[0]
                    )
            return outputs

    return ActionClippingProcessor


def build_action_processor(bundle: dict) -> StateActionProcessor:
    """Build state/action processing without loading images or a backbone.

    Missing action_clip_outliers retains the upstream processor exactly.
    Explicit values govern only action normalization and decoding.
    """
    from gr00t.data.state_action.state_action_processor import StateActionProcessor

    bundle = configure_action_clipping(bundle, {})
    kwargs = {
        name: bundle[name]
        for name in inspect.signature(StateActionProcessor.__init__).parameters
        if name != "self" and name in bundle
    }
    if ACTION_CLIP_KEY not in bundle:
        return StateActionProcessor(**kwargs)
    return _action_processor_type()(
        **kwargs, action_clip_outliers=bundle[ACTION_CLIP_KEY]
    )


def build_processor(
    config: dict, bundle_path: str | None = None
) -> tuple[Gr00tN1d7Processor, LeRobotEpisodeLoader | None, dict]:
    """Build the dataset processor or restore its portable checkpoint bundle."""
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    loader = None
    if bundle_path:
        kwargs = json.loads(Path(bundle_path).read_text())
    else:
        from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
        from gr00t.data.types import ModalityConfig

        base = Path(config["model"]["base_path"])
        if (base / "processor").is_dir():
            base /= "processor"
        kwargs = json.loads((base / "processor_config.json").read_text())[
            "processor_kwargs"
        ]
        modality = modality_dict(config["data"]["action_horizon"])
        loader = LeRobotEpisodeLoader(
            config["data"]["path"],
            {k: ModalityConfig(**v) for k, v in modality.items()},
            video_backend=config["data"]["video_backend"],
        )
        kwargs["modality_configs"] = {"new_embodiment": modality}
        kwargs["statistics"] = {"new_embodiment": loader.get_dataset_statistics()}
        kwargs["embodiment_id_mapping"] = {"new_embodiment": 10}
    kwargs["model_name"] = config["model"]["backbone_path"]
    kwargs["transformers_loading_kwargs"] = {"local_files_only": True}
    for name, parameter in inspect.signature(
        Gr00tN1d7Processor.__init__
    ).parameters.items():
        if name != "self" and parameter.default is not inspect.Parameter.empty:
            kwargs.setdefault(name, parameter.default)

    kwargs = configure_action_clipping(
        kwargs, config.get("data", {}), restoring=bool(bundle_path)
    )
    processor_kwargs = {
        key: value for key, value in kwargs.items() if key != ACTION_CLIP_KEY
    }
    processor = Gr00tN1d7Processor(**processor_kwargs)
    if ACTION_CLIP_KEY in kwargs:
        processor.state_action_processor = build_action_processor(kwargs)
    return processor, loader, kwargs


def validate_action_supervision(step: dict, horizon: int) -> None:
    """Require real targets only within the selected horizon and dimensions."""
    action, mask = step["action"], step["action_mask"]
    if (
        not 1 <= horizon <= 40
        or tuple(action.shape) != (40, 132)
        or tuple(mask.shape) != (40, 132)
    ):
        raise ValueError("Expected a 40 x 132 padded action and a valid horizon")
    expected = torch.zeros_like(mask)
    expected[:horizon, :12] = 1
    if not torch.equal(mask, expected):
        raise ValueError("Action mask must supervise exactly the real action horizon")


class Gr00tSequenceWindowDataset(Dataset):
    """Index every complete sequence by its source episode row and start frame."""

    def __init__(
        self, config: dict, processor: Gr00tN1d7Processor, loader: LeRobotEpisodeLoader
    ) -> None:
        self.config = config
        self.processor = processor
        self.loader = loader
        self.episode_ids = [row["episode_index"] for row in loader.episodes_metadata]
        data = config["data"]
        if data.get("terminal_window_probability", 0.0) != 0.0:
            raise ValueError("sequence_windows requires terminal_window_probability=0")
        self.stride = data["stride"]
        self.max_anchors = data["max_anchors"]
        self.horizon = data["action_horizon"]
        if self.stride < 1 or self.max_anchors < 1 or not 1 <= self.horizon <= 40:
            raise ValueError(
                "Expected positive stride and anchor count and horizon in [1, 40], "
                f"found stride={self.stride}, max_anchors={self.max_anchors}, "
                f"action_horizon={self.horizon}"
            )
        self.span = (self.max_anchors - 1) * self.stride + self.horizon
        lengths = loader.episode_lengths
        for episode, length in zip(self.episode_ids, lengths, strict=True):
            if length < self.span:
                raise ValueError(
                    f"Episode {episode} has {length} frames, shorter than the complete "
                    f"sequence window span of {self.span}"
                )
        self.index = WindowIndex(lengths, self.span)
        self._parquet_cache = {}

    def __len__(self) -> int:
        return len(self.index)

    def describe(self, index: tuple[int, int]) -> dict:
        """Return the window identity, chronological anchors and augmentation seed."""
        epoch, flat = index
        row, start = self.index.locate(flat)
        start = int(start)
        stop = start + self.max_anchors * self.stride
        anchors = list(range(start, stop, self.stride))
        return {
            "epoch": epoch,
            "row": row,
            "episode": self.episode_ids[row],
            "window_index": flat,
            "start": start,
            "anchors": anchors,
            "valid": len(anchors),
            "terminal_aligned": bool(
                start + self.span == self.loader.episode_lengths[row]
            ),
            "augmentation_seed": sample_seed(self.config["seed"], epoch, flat, 2),
        }

    def __getitem__(self, index: tuple[int, int] | int) -> dict:
        """Read a complete window while decoding only its observation anchors."""
        from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
        from gr00t.data.embodiment_tags import EmbodimentTag

        if isinstance(index, int):
            index = (0, index)
        description = self.describe(index)
        row, episode_id = description["row"], description["episode"]
        start = description["start"]
        anchors = np.asarray(description["anchors"], dtype=np.int64)
        offsets = anchors - start
        modality = self.processor.modality_configs["new_embodiment"]
        with deterministic_augmentation(
            description["augmentation_seed"], self.processor
        ):
            if episode_id not in self._parquet_cache:
                length = self.loader.episode_lengths[row]
                episode = self.loader._load_parquet_data(episode_id).iloc[:length]
                if len(episode) != length:
                    raise ValueError("Metadata and parquet episode length differ")
                self._parquet_cache[episode_id] = episode
            window = (
                self._parquet_cache[episode_id]
                .iloc[start : start + self.span]
                .reset_index(drop=True)
                .copy()
            )
            videos = self.loader._load_video_data(episode_id, anchors)
            for camera, frames in videos.items():
                column = [None] * self.span
                for offset, frame in zip(offsets, frames, strict=True):
                    column[int(offset)] = frame
                window[f"video.{camera}"] = column

            steps = []
            for offset in offsets:
                content = extract_step_data(
                    window,
                    int(offset),
                    modality,
                    EmbodimentTag.NEW_EMBODIMENT,
                    allow_padding=False,
                )
                step = self.processor([{"content": content}])
                validate_action_supervision(step, self.horizon)
                steps.append(step)
        valid = torch.ones(self.max_anchors, dtype=torch.bool)
        return {
            "steps": steps,
            "anchor_valid": valid,
            "supervision": valid.clone(),
            "description": description,
        }


class Gr00tSequenceCollator:
    """Flatten observations while keeping the full-window loss denominator."""

    def __init__(self, processor: Gr00tN1d7Processor) -> None:
        self.collator = processor.collator

    def __call__(self, samples: list[dict]) -> dict:
        b, t = len(samples), len(samples[0]["steps"])
        output = dict(
            self.collator([s for sample in samples for s in sample["steps"]])["inputs"]
        )
        # Make flattened Qwen image patches sliceable along the anchor dimension.
        for key in ("pixel_values", "image_grid_thw"):
            tensor = output[key]
            if tensor.shape[0] % (b * t):
                raise ValueError(f"{key} cannot be divided into aligned observations")
            output[key] = tensor.reshape(b * t, -1, *tensor.shape[1:])
        output["anchor_valid"] = torch.stack([x["anchor_valid"] for x in samples])
        output["supervision"] = torch.stack([x["supervision"] for x in samples])
        output["denominator"] = (
            (output["anchor_valid"] & output["supervision"]).sum(1).float()
        )
        output["descriptions"] = [x["description"] for x in samples]
        return output


def segment_batch(batch: dict, start: int, end: int, device: torch.device) -> dict:
    """Move one TBPTT segment to the device with the original loss scale."""
    b, t = batch["anchor_valid"].shape
    output = {}
    for key, value in batch.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key in {"anchor_valid", "supervision"}:
            value = value[:, start:end]
        elif key != "denominator":
            value = value.reshape(b, t, *value.shape[1:])[:, start:end].flatten(0, 1)
            if key in {"pixel_values", "image_grid_thw"}:
                value = value.flatten(0, 1)
        output[key] = value.to(device, non_blocking=True)
    return output


def sequence_policy_seeds(
    batch: dict, start: int, end: int, seed: int, device: torch.device
) -> torch.Tensor:
    """Derive independent per-anchor policy noise without advancing native RNG."""

    b, length = batch["anchor_valid"].shape
    descriptions = batch["descriptions"]
    if len(descriptions) != b or not 0 <= start < end <= length:
        raise ValueError("Policy seeds require valid sequence descriptions and segment")
    result = torch.zeros((b, end - start), dtype=torch.long)
    for row, description in enumerate(descriptions):
        anchors = description["anchors"]
        for index in range(start, end):
            if not batch["anchor_valid"][row, index]:
                continue
            if index >= len(anchors):
                raise ValueError("Valid anchor is missing its sample identity")
            result[row, index - start] = int(
                np.random.SeedSequence(
                    [
                        seed,
                        description["epoch"],
                        description["episode"],
                        anchors[index],
                        90211,
                    ]
                ).generate_state(1)[0]
            )
    return result.to(device=device)


def data_metadata(config: dict) -> dict:
    """Record ordered modalities and the dataset identity for checkpoint validation."""
    root = Path(config["data"]["path"]) / "meta"
    files = [
        "info.json",
        "episodes.jsonl",
        "tasks.jsonl",
        "stats.json",
        "modality.json",
        "embodiment.json",
    ]
    hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    }
    rows = [json.loads(x) for x in (root / "episodes.jsonl").read_text().splitlines()]
    return {
        "sha256": hashes,
        "episodes": rows,
        "camera_order": CAMERAS,
        "state_order": STATE_KEYS,
        "action_order": ACTION_KEYS,
        "modality": modality_dict(config["data"]["action_horizon"]),
    }


def dataset_settings(cfg: DictConfig) -> dict:
    """Resolve sequence data fields without importing a model implementation."""
    from omegaconf import OmegaConf

    return {
        "seed": cfg.actor.seed,
        "model": {
            "base_path": cfg.actor.model.model_path,
            "backbone_path": cfg.actor.model.backbone_model_path,
        },
        "data": {
            **OmegaConf.to_container(cfg.data.robottt, resolve=True),
            "path": cfg.data.train_data_paths,
            "video_backend": cfg.data.video_backend,
        },
    }


def build_gr00t_sequence_window_dataloader(
    cfg: DictConfig, world_size: int, rank: int
) -> tuple[StatefulDataLoader, dict]:
    """Build full microbatches from the checkpointable global sequence stream."""
    from torchdata.stateful_dataloader import StatefulDataLoader

    if cfg.data.robottt.sampling_mode != "sequence_windows":
        raise ValueError(
            "GR00T sequence training requires sampling_mode=sequence_windows"
        )
    settings = dataset_settings(cfg)
    processor, episode_loader, bundle = build_processor(settings)
    processor.train()
    episodes = len(episode_loader.episodes_metadata)
    if episodes != cfg.data.expected_episodes:
        raise ValueError(
            f"Expected {cfg.data.expected_episodes} episodes, found {episodes}"
        )
    dataset = Gr00tSequenceWindowDataset(settings, processor, episode_loader)
    workers = cfg.data.num_workers
    loader = StatefulDataLoader(
        dataset,
        batch_size=cfg.actor.micro_batch_size,
        sampler=WindowSampler(len(dataset), cfg.actor.seed, rank, world_size),
        collate_fn=Gr00tSequenceCollator(processor),
        num_workers=workers,
        generator=torch.Generator().manual_seed(cfg.actor.seed + rank),
        drop_last=False,
        **({"prefetch_factor": cfg.data.prefetch_factor} if workers else {}),
    )
    metadata = data_metadata(settings)
    metadata.update(
        sample_count=len(dataset),
        sample_unit="sequence_window",
        sampling_protocol={
            "mode": "sequence_windows",
            "version": 1,
            "span": dataset.span,
            "stride": dataset.stride,
            "max_anchors": dataset.max_anchors,
            "action_horizon": dataset.horizon,
            "shuffle": "global_window_permutation_per_epoch",
            "rank_sharding": "global_position_mod_world_size",
            "epoch_tail": "carry_into_next_microbatch",
            "augmentation_seed": ["seed", "epoch", "window_index", 2],
        },
    )
    return loader, {"data": metadata, "processor": bundle}

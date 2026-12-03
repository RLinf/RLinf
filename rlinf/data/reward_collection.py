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

"""Multi-camera reward frames and episode-level reward dataset splits."""

import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rlinf.data.datasets.reward_model import RewardDatasetPayload


def active_camera_names(
    camera_serials: Sequence[str | int] | None,
    camera_names: Mapping[str | int, str] | None,
) -> list[str]:
    """Name the enabled cameras in serial order, as the Franka env does.

    A serial without an entry in ``camera_names`` is named ``wrist_<i>``
    (1-based). Entries for serials that are not enabled, which Hydra's
    dictionary merge can leave behind, are ignored.

    Args:
        camera_serials: Enabled camera serials, in order.
        camera_names: Optional serial-to-name mapping.

    Returns:
        One name per enabled serial.
    """
    names = {str(serial): name for serial, name in (camera_names or {}).items()}
    return [
        names.get(str(serial), f"wrist_{index}")
        for index, serial in enumerate(camera_serials or [], start=1)
    ]


def stack_camera_frames(
    frames: Mapping[str, np.ndarray], camera_keys: Sequence[str]
) -> np.ndarray:
    """Stack named uint8 HWC RGB frames into ``[V, H, W, 3]`` in key order.

    Raises:
        KeyError: If a camera in ``camera_keys`` has no frame.
        ValueError: If ``camera_keys`` is empty or repeats a name, or a frame
            is not uint8 HWC RGB.
    """
    if not camera_keys or len(set(camera_keys)) != len(camera_keys):
        raise ValueError(
            f"camera_keys must be non-empty and unique, got {list(camera_keys)}."
        )
    missing = [key for key in camera_keys if key not in frames]
    if missing:
        raise KeyError(
            f"Missing camera frames {missing}; available keys: {sorted(frames)}."
        )
    images = [np.asarray(frames[key]) for key in camera_keys]
    for key, image in zip(camera_keys, images, strict=True):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(
                f"Camera {key}: expected a uint8 [H, W, 3] frame, got "
                f"{image.dtype} {list(image.shape)}."
            )
    return np.stack(images)


def select_reward_images(
    obs: Mapping[str, Any],
    camera_keys: Sequence[str],
    main_key: str,
    available_keys: Sequence[str],
) -> torch.Tensor:
    """Pick the named views of env 0 from a real-world env observation.

    ``RealWorldEnv`` puts ``main_key`` in ``main_images`` and the other
    cameras, sorted by name, in ``extra_view_images``.

    Args:
        obs: Batched observation with ``main_images`` and, for more than one
            camera, ``extra_view_images``.
        camera_keys: Views to return, in order.
        main_key: The env's ``main_image_key``.
        available_keys: Names of every camera the env records.

    Returns:
        A uint8 ``[V, H, W, 3]`` tensor that owns its memory.
    """
    frames = {main_key: np.asarray(obs["main_images"][0])}
    extra_keys = sorted(key for key in available_keys if key != main_key)
    for index, key in enumerate(extra_keys):
        frames[key] = np.asarray(obs["extra_view_images"][0, index])
    return torch.from_numpy(stack_camera_frames(frames, camera_keys)).clone()


def save_reward_episode(
    directory: str,
    episode_id: int,
    images: list[torch.Tensor],
    labels: list[int],
    steps: list[int],
    metadata: dict[str, Any],
) -> None:
    """Write one episode's labeled frames to ``episode_<id>.pt`` atomically.

    Nothing is written for an episode without frames, so an interrupted
    episode keeps whatever frames it has.

    Args:
        directory: Output directory, created if missing.
        episode_id: Episode number; its file must not exist yet.
        images: One reward image per frame.
        labels: Binary label per frame.
        steps: Env step of each frame.
        metadata: Shared metadata, such as ``camera_keys`` and
            ``preprocessing``; ``episode_id`` and ``step_ids`` are added.

    Raises:
        FileExistsError: If the episode file already exists.
    """
    if not images:
        return
    path = Path(directory) / f"episode_{episode_id:06d}.pt"
    if path.exists():
        raise FileExistsError(path)
    payload = RewardDatasetPayload(
        images, labels, {**metadata, "episode_id": episode_id, "step_ids": steps}
    )
    temporary = path.with_name(path.name + ".tmp")
    payload.save(str(temporary))
    temporary.replace(path)


def split_reward_episodes(
    raw_dir: str | Sequence[str],
    output_dir: str,
    val_split: float = 0.2,
    seed: int = 42,
    split_by: str = "episode",
) -> None:
    """Split ``episode_*.pt`` files into ``train.pt`` and ``val.pt``.

    Every labeled frame is kept, and both splits must contain both labels.
    ``split_by="episode"`` keeps each episode in one split, so ``val_split``
    is a fraction of episodes. ``split_by="frame"`` draws about ``val_split``
    of each label's frames, so one episode can appear in both splits.

    Episodes from several directories get new unique IDs, recorded with
    their source file in ``metadata["episode_sources"]``.

    Args:
        raw_dir: One or more directories of ``episode_*.pt`` files.
        output_dir: Directory for ``train.pt`` and ``val.pt``.
        val_split: Validation fraction, between 0 and 1.
        seed: Seed for the split.
        split_by: ``"episode"`` or ``"frame"``.

    Raises:
        ValueError: If the inputs are missing, disagree on ``camera_keys`` or
            ``preprocessing``, or cannot give both splits both labels.
    """
    if not 0 < val_split < 1:
        raise ValueError(f"val_split must be between 0 and 1, got {val_split}.")
    if split_by not in ("episode", "frame"):
        raise ValueError(f"split_by must be 'episode' or 'frame', got {split_by!r}.")
    directories = [raw_dir] if isinstance(raw_dir, (str, Path)) else list(raw_dir)
    paths = set()
    for directory in directories:
        found = list(Path(directory).glob("episode_*.pt"))
        if not found:
            raise ValueError(f"No episode_*.pt files found in {directory}.")
        paths.update(path.resolve() for path in found)
    paths = sorted(paths)
    episodes = [RewardDatasetPayload.load(str(path)) for path in paths]
    if split_by == "episode" and len(episodes) < 2:
        raise ValueError(
            f"An episode split needs at least two episodes, found {len(episodes)}."
        )
    metadata = {
        key: episodes[0].metadata.get(key) for key in ("camera_keys", "preprocessing")
    }
    for path, episode in zip(paths, episodes, strict=True):
        for key, value in metadata.items():
            if episode.metadata.get(key) != value:
                raise ValueError(
                    f"{path} has {key} {episode.metadata.get(key)}, but "
                    f"{paths[0]} has {value}."
                )

    multiple_sources = len({path.parent for path in paths}) > 1
    episode_sources = {}
    seen = set()
    for index, (path, episode) in enumerate(zip(paths, episodes, strict=True)):
        original_id = episode.metadata["episode_id"]
        if (path.parent, original_id) in seen:
            raise ValueError(f"Duplicate episode_id {original_id} in {path.parent}.")
        seen.add((path.parent, original_id))
        episode_id = index if multiple_sources else original_id
        episode.metadata = {**episode.metadata, "episode_id": episode_id}
        episode_sources[str(episode_id)] = {
            "path": str(path),
            "episode_id": original_id,
        }
    metadata["episode_sources"] = episode_sources
    rng = random.Random(seed)

    def flatten(partition: list[RewardDatasetPayload]) -> list[tuple]:
        return [
            (image, label, episode.metadata["episode_id"], step)
            for episode in partition
            for image, label, step in zip(
                episode.images,
                episode.labels,
                episode.metadata["step_ids"],
                strict=True,
            )
        ]

    if split_by == "frame":
        samples = flatten(episodes)
        groups = [[s for s in samples if s[1] == label] for label in (0, 1)]
        if any(len(group) < 2 for group in groups):
            raise ValueError(
                "A frame split needs at least two frames of each label, found "
                f"{len(groups[0])} with label 0 and {len(groups[1])} with label 1."
            )
        train_samples, val_samples = [], []
        for group in groups:
            rng.shuffle(group)
            num_val = min(len(group) - 1, max(1, round(len(group) * val_split)))
            val_samples.extend(group[:num_val])
            train_samples.extend(group[num_val:])
        partitions = (train_samples, val_samples)
    else:
        num_val = min(len(episodes) - 1, max(1, round(len(episodes) * val_split)))
        # Retry seeded shuffles until both splits contain both labels.
        for _ in range(1000):
            rng.shuffle(episodes)
            parts = (episodes[num_val:], episodes[:num_val])
            if all(
                {label for episode in part for label in episode.labels} == {0, 1}
                for part in parts
            ):
                break
        else:
            raise ValueError(
                "Cannot split the episodes so that both splits contain label 0 "
                "and label 1; collect more episodes."
            )
        partitions = tuple(flatten(part) for part in parts)

    for name, samples in zip(("train", "val"), partitions, strict=True):
        rng.shuffle(samples)
        RewardDatasetPayload(
            [sample[0] for sample in samples],
            [sample[1] for sample in samples],
            {
                **metadata,
                "episode_ids": [sample[2] for sample in samples],
                "step_ids": [sample[3] for sample in samples],
                "random_seed": seed,
                "val_split": val_split,
                "split_by": split_by,
            },
        ).save(str(Path(output_dir) / f"{name}.pt"))

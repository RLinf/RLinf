#!/usr/bin/env python3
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

"""Compute LingBot-VLA V2 norm stats for a LeRobot dataset from a robot config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from rlinf.utils.logging import get_logger

logger = get_logger()

PERCENTILES = {"q01": 1, "q99": 99, "q02": 2, "q98": 98}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="LeRobot dataset directory with parquet frames (v2.1 or v3.0).",
    )
    parser.add_argument(
        "--robot-config",
        type=Path,
        required=True,
        help="Robot config YAML; its origin_keys slices define each feature.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path; defaults to the robot config's norm_stats path.",
    )
    parser.add_argument(
        "--min-range",
        type=float,
        default=0.2,
        help="Smallest 1st-99th percentile range kept per dimension.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50,
        help="Action horizon. Stats use each frame's chunk, matching training.",
    )
    return parser.parse_args()


def feature_specs(entries: list[dict]) -> list[dict]:
    """Map each robot-config feature to its slices and relative-action flag."""
    specs = []
    for entry in entries:
        name, spec = next(iter(entry.items()))
        origin = spec["origin_keys"]
        if isinstance(origin, str):
            raise ValueError(
                f"{name} uses a string origin key, which is not supported."
            )
        specs.append(
            {
                "name": name,
                "slices": [
                    (column, int(bounds["start"]), int(bounds["end"]))
                    for item in origin
                    for column, bounds in item.items()
                ],
                "subtract_state": bool(spec.get("subtract_state", False)),
            }
        )
    return specs


def load_columns(root: Path, columns: set[str]) -> dict[str, np.ndarray]:
    """Read the given list columns from every parquet file under ``root/data``."""
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Expected parquet files under {root / 'data'}.")
    columns = set(columns) | {"episode_index", "frame_index"}
    chunks = {column: [] for column in columns}
    for path in files:
        table = pq.read_table(path, columns=sorted(columns))
        for column in columns:
            values = table[column].to_pylist()
            if column in {"episode_index", "frame_index"}:
                chunks[column].append(np.asarray(values, dtype=np.int64))
            else:
                chunks[column].append(np.asarray(values, dtype=np.float64))
    return {column: np.concatenate(parts) for column, parts in chunks.items()}


def assemble(
    data: dict[str, np.ndarray], slices: list[tuple[str, int, int]]
) -> np.ndarray:
    """Concatenate configured column slices into one feature matrix."""
    return np.concatenate(
        [data[column][:, start:end] for column, start, end in slices], axis=1
    )


def episode_slices(
    episode_index: np.ndarray, frame_index: np.ndarray
) -> list[np.ndarray]:
    """Return row indices of each episode in frame order."""
    order = np.lexsort((frame_index, episode_index))
    episodes = []
    start = 0
    ordered_episodes = episode_index[order]
    for end in range(1, len(order) + 1):
        if end == len(order) or ordered_episodes[end] != ordered_episodes[start]:
            episodes.append(order[start:end])
            start = end
    return episodes


def action_windows(values: np.ndarray, chunk_size: int) -> np.ndarray:
    """Return ``[frames, chunk, dim]``, repeating the last frame past the episode."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    padded = np.concatenate(
        [values, np.repeat(values[-1:], chunk_size - 1, axis=0)], axis=0
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, chunk_size, axis=0)
    return np.moveaxis(windows, -1, 1)


def summarize(values: np.ndarray, min_range: float) -> dict[str, list[float]]:
    """Return per-dimension stats, widening near-constant dimensions.

    A dimension whose 1st-99th percentile range is below ``min_range`` would turn
    sensor noise into unit-scale inputs after normalization, so its std is
    floored and its bounds widen to cover the observed min and max, and at least
    ``mean +/- min_range / 2``. Percentile bounds alone would leave rare
    episodes that move such a dimension far outside the normalized range.
    """
    mean = values.mean(axis=0)
    stats = {
        "mean": mean,
        "std": np.maximum(values.std(axis=0), min_range / 4),
        "min": values.min(axis=0),
        "max": values.max(axis=0),
        **{key: np.percentile(values, pct, axis=0) for key, pct in PERCENTILES.items()},
    }
    narrow = stats["q99"] - stats["q01"] < min_range
    wide_low = np.minimum(stats["min"], mean - min_range / 2)
    wide_high = np.maximum(stats["max"], mean + min_range / 2)
    for low, high in (("q01", "q99"), ("q02", "q98")):
        stats[low] = np.where(narrow, wide_low, stats[low])
        stats[high] = np.where(narrow, wide_high, stats[high])
    return {key: value.tolist() for key, value in stats.items()}


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.robot_config.read_text(encoding="utf-8"))
    output = args.output or Path(config["norm_stats"])
    state_specs = feature_specs(config["states"])
    action_specs = feature_specs(config["actions"])
    state_by_name = {spec["name"]: spec for spec in state_specs}
    columns = {
        column for spec in state_specs + action_specs for column, _, _ in spec["slices"]
    }
    data = load_columns(args.dataset_root, columns)
    episodes = episode_slices(data["episode_index"], data["frame_index"])
    norm_stats = {}
    for spec in state_specs:
        values = assemble(data, spec["slices"])
        norm_stats[spec["name"]] = summarize(values, args.min_range)
    for spec in action_specs:
        values = assemble(data, spec["slices"])
        state = None
        if spec["subtract_state"]:
            state_name = spec["name"].replace("action.", "observation.state.")
            if state_name not in state_by_name:
                raise ValueError(f"{spec['name']} has no matching state {state_name}.")
            state = assemble(data, state_by_name[state_name]["slices"])
            if state.shape[-1] != values.shape[-1]:
                raise ValueError(
                    f"{spec['name']} has dim {values.shape[-1]}, "
                    f"but {state_name} has dim {state.shape[-1]}."
                )
        windows = []
        for rows in episodes:
            chunk = action_windows(values[rows], args.chunk_size)
            if state is not None:
                chunk = chunk - state[rows, None, :]
            windows.append(chunk.reshape(-1, chunk.shape[-1]))
        norm_stats[spec["name"]] = summarize(np.concatenate(windows), args.min_range)
    count = len(data["episode_index"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"norm_stats": norm_stats, "count": count}, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Wrote norm stats for %d frames and %d features to %s",
        count,
        len(norm_stats),
        output,
    )


if __name__ == "__main__":
    main()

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

"""Open-loop replay evaluation of a LingBot-VLA V2 checkpoint on a LeRobot dataset."""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from omegaconf import DictConfig, OmegaConf, open_dict
from PIL import Image

from rlinf.utils.logging import get_logger

logger = get_logger()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="LeRobot dataset directory containing data/ and meta/.",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        required=True,
        help="SFT full_weights.pt checkpoint path.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Embodiment model YAML, e.g. examples/embodiment/config/model/lingbotvlav2_r2.yaml.",
    )
    parser.add_argument(
        "--stats",
        type=Path,
        required=True,
        help="Normalization stats JSON used during training.",
    )
    parser.add_argument(
        "--robot-config",
        type=Path,
        default=None,
        help="Robot config YAML matching the dataset schema; defaults to model YAML.",
    )
    parser.add_argument(
        "--training-config",
        type=Path,
        default=None,
        help="LingBot-VLA V2 training YAML; defaults to model YAML.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Foundation Base directory override.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=None,
        help="Qwen3-VL tokenizer directory override.",
    )
    parser.add_argument(
        "--episodes",
        default="all",
        help="'all' or comma-separated episode indices.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=50,
        help="Frames between consecutive open-loop inferences.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Task prompt override; defaults to each episode's dataset task.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--zero-noise",
        action="store_true",
        help="Start flow-ODE denoising from deterministic zeros during evaluation.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a ground-truth vs predicted joint trajectory PNG per episode.",
    )
    return parser.parse_args()


def load_model_config(path: Path, args: argparse.Namespace) -> DictConfig:
    """Resolve the model YAML and apply CLI path overrides."""
    cfg = OmegaConf.load(path)
    merged = OmegaConf.create()
    for parent in [d for d in cfg.pop("defaults", []) if d != "_self_"]:
        merged = OmegaConf.merge(merged, OmegaConf.load(path.parent / f"{parent}.yaml"))
    cfg = OmegaConf.merge(merged, cfg)
    if args.model_path is not None:
        cfg.model_path = str(args.model_path)
    if args.tokenizer_path is not None:
        cfg.tokenizer_path = str(args.tokenizer_path)
    cfg.lingbotvlav2.stats_path = str(args.stats)
    if args.robot_config is not None:
        cfg.lingbotvlav2.robot_config_path = str(args.robot_config)
    if args.training_config is not None:
        cfg.lingbotvlav2.training_config_path = str(args.training_config)
    with open_dict(cfg):
        cfg.eval_seed = int(args.seed)
    if args.zero_noise:
        cfg.lingbotvlav2.eval_zero_noise = True
    return cfg


def parse_robot_schema(
    robot_config_path: Path,
) -> tuple[str, str, int, tuple[str, ...]]:
    """Extract raw state column, action column, action width, and camera columns."""
    robot_cfg = yaml.safe_load(robot_config_path.read_text(encoding="utf-8"))
    state_cols = {
        column
        for entry in robot_cfg["states"]
        for spec in entry.values()
        for item in spec["origin_keys"]
        for column in item
    }
    if len(state_cols) != 1:
        raise ValueError(f"Expected one raw state column, got {sorted(state_cols)}.")

    action_cols: set[str] = set()
    action_end = 0
    for entry in robot_cfg["actions"]:
        spec = next(iter(entry.values()))
        for item in spec["origin_keys"]:
            for column, bounds in item.items():
                action_cols.add(column)
                action_end = max(action_end, int(bounds["end"]))
    if len(action_cols) != 1 or action_end <= 0:
        raise ValueError(
            f"Expected one positive-width raw action column, got {sorted(action_cols)}."
        )

    cameras: list[str] = []
    for entry in robot_cfg["images"]:
        if isinstance(entry, str):
            cameras.append(entry)
        else:
            spec = next(iter(entry.values()))
            cameras.append(str(spec["origin_keys"]))
    if len(cameras) != 3:
        raise ValueError(f"Expected 3 camera columns in robot config, got {cameras}.")
    return next(iter(state_cols)), next(iter(action_cols)), action_end, tuple(cameras)


def load_action_names(root: Path, action_col: str, action_dim: int) -> list[str]:
    """Read human-readable action channel names from ``meta/info.json`` when present."""
    info_path = root / "meta/info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        names = info.get("features", {}).get(action_col, {}).get("names")
        if isinstance(names, list) and len(names) >= action_dim:
            return [str(name) for name in names[:action_dim]]
    return [f"joint_{idx}" for idx in range(action_dim)]


def load_tasks(root: Path) -> dict[int, str]:
    """Load ``task_index -> prompt`` from ``meta/tasks.parquet`` or ``meta/tasks.jsonl``."""
    parquet_path = root / "meta/tasks.parquet"
    if parquet_path.is_file():
        table = pq.read_table(parquet_path)
        if "task" in table.column_names:
            return {
                int(idx): str(task)
                for idx, task in zip(
                    table["task_index"].to_pylist(),
                    table["task"].to_pylist(),
                    strict=True,
                )
            }
        df = table.to_pandas()
        return {int(i): str(t) for t, i in zip(df.index, df["task_index"], strict=True)}

    jsonl_path = root / "meta/tasks.jsonl"
    if jsonl_path.is_file():
        tasks: dict[int, str] = {}
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                tasks[int(row["task_index"])] = str(row["task"])
        return tasks
    raise FileNotFoundError(
        f"Expected meta/tasks.parquet or meta/tasks.jsonl under {root}."
    )


def load_episodes(
    root: Path,
    wanted: list[int] | None,
    state_col: str,
    action_col: str,
    cameras: tuple[str, ...],
) -> dict[int, dict[str, Any]]:
    """Read requested episodes sorted by ``frame_index``."""
    cols = [
        "episode_index",
        "frame_index",
        "task_index",
        state_col,
        action_col,
        *cameras,
    ]
    parts: dict[int, list[Any]] = {}
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"Expected parquet files under {root / 'data'}.")

    for path in files:
        ep_col = pq.read_table(path, columns=["episode_index"])[
            "episode_index"
        ].to_numpy()
        unique_eps = np.unique(ep_col)
        keep = unique_eps if wanted is None else np.intersect1d(unique_eps, wanted)
        if len(keep) == 0:
            continue
        table = pq.read_table(path, columns=cols)
        for ep in keep:
            parts.setdefault(int(ep), []).append(
                table.take(np.nonzero(ep_col == ep)[0])
            )

    if wanted is not None:
        missing = sorted(set(wanted) - set(parts))
        if missing:
            raise ValueError(f"Episodes {missing} not found under {root / 'data'}.")

    episodes: dict[int, dict[str, Any]] = {}
    for ep in sorted(parts):
        data = {col: sum((t[col].to_pylist() for t in parts[ep]), []) for col in cols}
        order = np.argsort(data["frame_index"])
        episodes[ep] = {
            "task_index": int(data["task_index"][order[0]]),
            "state": np.asarray(data[state_col], np.float32)[order],
            "actions": np.asarray(data[action_col], np.float32)[order],
            "images": {cam: [data[cam][i]["bytes"] for i in order] for cam in cameras},
        }
    return episodes


def decode_image(blob: bytes) -> torch.Tensor:
    """Decode raw PNG/JPEG bytes into an HWC uint8 RGB tensor."""
    if isinstance(blob, memoryview):
        blob = blob.tobytes()
    with Image.open(io.BytesIO(blob)) as img:
        return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.uint8).copy())


def plot_episode(
    path: Path,
    gt: np.ndarray,
    steps: list[int],
    preds: list[np.ndarray],
    joint_names: list[str],
) -> None:
    """Save a per-joint ground-truth vs open-loop predicted trajectory figure."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    num_joints = gt.shape[1]
    ncols = 2
    nrows = math.ceil(num_joints / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, max(4, 2.5 * nrows)))
    flat_axes = np.atleast_1d(axes).T.reshape(-1)
    for j in range(num_joints):
        ax = flat_axes[j]
        ax.plot(gt[:, j], color="k", lw=1, label="gt")
        for step, pred in zip(steps, preds, strict=True):
            ax.plot(
                range(step, step + len(pred)),
                pred[:, j],
                color="r",
                alpha=0.6,
                lw=0.8,
            )
        ax.set_title(joint_names[j], fontsize=8)
    for j in range(num_joints, len(flat_axes)):
        flat_axes[j].axis("off")
    flat_axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def run_replay(
    model: Any,
    cfg: DictConfig,
    episodes: dict[int, dict[str, Any]],
    tasks: dict[int, str],
    cameras: tuple[str, ...],
    action_dim: int,
    joint_names: list[str],
    *,
    stride: int,
    prompt_override: str | None,
    out_dir: Path,
    save_plots: bool,
) -> dict[str, Any]:
    """Run open-loop chunked inference across ``episodes`` and write ``summary.json``."""
    if stride < 1:
        raise ValueError(f"Expected stride >= 1, got {stride}.")
    horizon = int(cfg.num_action_chunks)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "model_config.yaml")

    summary: dict[int, dict[str, Any]] = {}
    all_err: list[np.ndarray] = []
    all_first: list[np.ndarray] = []

    for ep, ep_data in episodes.items():
        prompt = prompt_override or tasks[ep_data["task_index"]]
        num_frames = len(ep_data["state"])
        preds: list[np.ndarray] = []
        gts: list[np.ndarray] = []
        steps: list[int] = []
        for t in range(0, num_frames, stride):
            batch = {
                "states": torch.from_numpy(ep_data["state"][t])[None],
                "main_images": decode_image(ep_data["images"][cameras[0]][t])[None],
                "extra_view_images": torch.stack(
                    [decode_image(ep_data["images"][cam][t]) for cam in cameras[1:]]
                )[None],
                "task_descriptions": [prompt],
            }
            with torch.no_grad():
                actions, _ = model.predict_action_batch(batch, mode="eval")
            valid = min(horizon, num_frames - t)
            preds.append(actions[0].float().cpu().numpy()[:valid, :action_dim])
            gts.append(ep_data["actions"][t : t + valid, :action_dim])
            steps.append(t)

        err = np.concatenate([np.abs(p - g) for p, g in zip(preds, gts, strict=True)])
        first = np.stack([np.abs(p[0] - g[0]) for p, g in zip(preds, gts, strict=True)])
        all_err.append(err)
        all_first.append(first)
        summary[ep] = {
            "frames": num_frames,
            "inferences": len(steps),
            "prompt": prompt,
            "mae_all_steps": float(err.mean()),
            "mae_step1": float(first.mean()),
            "per_joint_mae": dict(
                zip(joint_names, err.mean(0).round(4).tolist(), strict=True)
            ),
        }
        np.savez(
            out_dir / f"episode_{ep:03d}.npz",
            steps=steps,
            pred=np.concatenate(preds),
            gt=np.concatenate(gts),
        )
        logger.info(
            "episode %d: frames=%d inferences=%d MAE(all)=%.4f MAE(step1)=%.4f",
            ep,
            num_frames,
            len(steps),
            err.mean(),
            first.mean(),
        )
        if save_plots:
            plot_episode(
                out_dir / f"episode_{ep:03d}.png",
                ep_data["actions"][:, :action_dim],
                steps,
                preds,
                joint_names,
            )

    cat_err = np.concatenate(all_err)
    cat_first = np.concatenate(all_first)
    overall = {
        "episodes": len(episodes),
        "mae_all_steps": float(cat_err.mean()),
        "mae_step1": float(cat_first.mean()),
        "per_joint_mae": dict(
            zip(joint_names, cat_err.mean(0).round(4).tolist(), strict=True)
        ),
    }
    payload = {"overall": overall, "episodes": summary}
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    logger.info(
        "overall (%d episodes): MAE(all)=%.4f MAE(step1)=%.4f -> %s",
        overall["episodes"],
        overall["mae_all_steps"],
        overall["mae_step1"],
        out_dir,
    )
    return payload


def main() -> None:
    args = parse_args()
    from rlinf.models.embodiment.lingbotvlav2 import get_model

    wanted = (
        None
        if args.episodes == "all"
        else [int(x) for x in args.episodes.split(",") if x.strip()]
    )
    cfg = load_model_config(args.model_config, args)
    robot_cfg_path = Path(str(cfg.lingbotvlav2.robot_config_path)).expanduser()
    state_col, action_col, action_dim, cameras = parse_robot_schema(robot_cfg_path)
    tasks = load_tasks(args.dataset)
    episodes = load_episodes(args.dataset, wanted, state_col, action_col, cameras)
    joint_names = load_action_names(args.dataset, action_col, action_dim)
    if episodes:
        cfg.lingbotvlav2.env_state_dim = int(
            next(iter(episodes.values()))["state"].shape[-1]
        )
    model = get_model(cfg, torch_dtype=torch.bfloat16)
    state = torch.load(
        str(args.ckpt.expanduser()),
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    model = model.to(args.device).eval()
    run_replay(
        model,
        cfg,
        episodes,
        tasks,
        cameras,
        action_dim,
        joint_names,
        stride=args.stride,
        prompt_override=args.prompt,
        out_dir=args.out,
        save_plots=args.plot,
    )


if __name__ == "__main__":
    main()

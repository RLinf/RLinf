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

"""Run the native four-channel protocol through RLinf's evaluation launcher."""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from rlinf.envs.sim.bench2dex.evaluation import CHANNELS, normalize_profile
from rlinf.utils.logging import get_logger

logger = get_logger()


def channel_command(
    repo: Path,
    config: str,
    channel: str,
    episodes: int,
    start: int,
    output: Path,
    anchor_dir: Path | None,
    seed: int,
    inv_cov_seed: int,
    split: str,
    overrides: list[str],
    *,
    num_envs: int = 1,
    gpu_ids: Sequence[str] = ("0",),
) -> list[str]:
    """Build one single-channel run with explicit official episode semantics."""
    selected_gpus = parse_gpu_ids(",".join(str(gpu_id) for gpu_id in gpu_ids))
    num_gpus = len(selected_gpus)
    if num_envs < 1 or episodes < 1 or episodes % num_envs:
        raise ValueError(
            f"Expected positive episodes divisible by num_envs, got {episodes}, {num_envs}"
        )
    if num_gpus < 1 or num_envs % num_gpus:
        raise ValueError(
            f"Expected num_envs divisible by num_gpus, got {num_envs}, {num_gpus}"
        )
    profile = normalize_profile(channel)
    if profile != "inv_cov" and anchor_dir is None:
        raise ValueError(
            f"Bench2Dex channel {channel!r} requires an official replay anchor_dir"
        )
    return [
        "bash",
        str(repo / "evaluations/run_eval.sh"),
        "bench2dex",
        config,
        *overrides,
        "~cluster.component_placement",
        r"+cluster.component_placement={env\, rollout:"
        + r"\,".join(selected_gpus)
        + "}",
        f"runner.logger.log_path={output}",
        f"env.eval.rollout_epoch={episodes // num_envs}",
        f"env.eval.total_num_envs={num_envs}",
        "env.eval.auto_reset=false",
        f"env.eval.seed={seed}",
        f"env.eval.init_params.generalization_profile={profile}",
        f"env.eval.init_params.generalization_split={split}",
        f"env.eval.init_params.inv_cov_seed={inv_cov_seed}",
        f"env.eval.init_params.start_episode={start}",
        f"env.eval.init_params.output_dir={output}",
        "env.eval.init_params.episode_manifest=null",
        "env.eval.init_params.anchor_hdf5=null",
        f"env.eval.init_params.anchor_dir={'null' if anchor_dir is None else anchor_dir}",
    ]


def summarize_channel(
    source: Path,
    directories: list[Path],
    output: Path,
    *,
    expected_episodes: int | None = None,
) -> dict:
    """Merge optional process chunks with Bench2Dex's native result writer."""
    if str(source) not in sys.path:
        sys.path.append(str(source))
    from benchmark.results import load_episode_results, write_results

    results = [result for path in directories for result in load_episode_results(path)]
    results.sort(key=lambda result: (result.scene, result.episode_index))
    keys = [(result.scene, result.episode_index) for result in results]
    if len(set(keys)) != len(keys):
        raise ValueError("Expected unique scene/episode indices in Bench2Dex results")
    if expected_episodes is not None and sorted(
        result.episode_index for result in results
    ) != list(range(1, expected_episodes + 1)):
        raise ValueError(
            f"Expected episodes 1..{expected_episodes}, got "
            f"{[result.episode_index for result in results]}"
        )
    policy_name = json.loads((directories[0] / "summary.json").read_text())["metadata"][
        "policy_name"
    ]
    write_results(output, policy_name, results)
    return json.loads((output / "summary.json").read_text())


def parse_gpu_ids(value: str) -> list[str]:
    """Return unique, nonnegative integer GPU IDs from a comma-separated list."""
    ids = [item.strip() for item in str(value).split(",")]
    if not ids or any(not item.isdigit() for item in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Expected unique comma-separated GPU IDs, got {value!r}")
    return ids


def plan_batches(
    num_episodes: int, num_envs: int, num_gpus: int, chunk_size: int
) -> list[tuple[int, int, int, int]]:
    """Split episodes into (start, count, envs, gpus) without exceeding per-GPU density."""
    envs_per_gpu = math.ceil(num_envs / min(num_gpus, num_envs))
    batches, start = [], 1
    while start <= num_episodes:
        budget = min(chunk_size, num_episodes - start + 1)
        width = min(num_envs, budget)
        gpus = min(num_gpus, width)
        envs = gpus * min(envs_per_gpu, width // gpus)
        count = budget - budget % envs
        batches.append((start, count, envs, gpus))
        start += count
    return batches


def batch_directories(directory: Path, num_gpus: int) -> list[Path]:
    """Return the result directories one batch writes."""
    if num_gpus == 1:
        return [directory]
    return [directory / "shards" / f"{rank:06d}" for rank in range(num_gpus)]


def clear_results(directory: Path) -> None:
    """Remove results a previous run left where this batch will write."""
    for name in ("summary.json", "per_episode.jsonl"):
        (directory / name).unlink(missing_ok=True)
    for name in ("shards", "chunks"):
        shutil.rmtree(directory / name, ignore_errors=True)


def evaluate_channel(
    repo: Path,
    args: argparse.Namespace,
    channel: str,
    output: Path,
    env: dict[str, str],
    overrides: list[str],
    source: Path,
) -> tuple[str, dict | None]:
    """Execute one channel's process batches and collect native episode results."""
    channel_dir = output / channel
    clear_results(channel_dir)
    directories = []
    status = "ok"
    for start, count, num_envs, num_gpus in plan_batches(
        args.num_episodes,
        args.num_envs,
        len(args.gpu_ids),
        args.episodes_per_process or args.num_episodes,
    ):
        directory = (
            channel_dir
            if start == 1 and count == args.num_episodes
            else channel_dir / "chunks" / f"{start:06d}"
        )
        command = channel_command(
            repo,
            args.config_name,
            channel,
            count,
            start,
            directory,
            args.anchor_dir.resolve() if args.anchor_dir is not None else None,
            args.seed,
            args.inv_cov_seed,
            args.generalization_split,
            overrides,
            num_envs=num_envs,
            gpu_ids=args.gpu_ids[:num_gpus],
        )
        result = subprocess.run(command, env=env, check=False)
        directories.extend(
            path
            for path in batch_directories(directory, num_gpus)
            if (path / "summary.json").is_file()
        )
        if result.returncode:
            status = "failed"
            break
    try:
        summary = (
            summarize_channel(
                Path(source).resolve(),
                directories,
                channel_dir,
                expected_episodes=args.num_episodes if status == "ok" else None,
            )
            if directories
            else None
        )
    except (ValueError, KeyError, OSError) as exc:
        logger.error(f"Invalid Bench2Dex results: {exc}")
        status, summary = "failed", None
    metadata = summary.get("metadata") if isinstance(summary, dict) else None
    if (
        not isinstance(metadata, dict)
        or metadata.get("n_episodes") != args.num_episodes
    ):
        status = "failed"
    return status, summary


def _nonempty_path(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError("anchor directory path must be non-empty")
    return Path(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_name")
    env_anchor_dir = (os.environ.get("BENCH2DEX_ANCHOR_DIR") or "").strip()
    parser.add_argument(
        "--anchor-dir",
        default=Path(env_anchor_dir) if env_anchor_dir else None,
        type=_nonempty_path,
    )
    parser.add_argument("--num-episodes", default=50, type=int)
    parser.add_argument("--num-envs", default=1, type=int)
    parser.add_argument("--gpu-id", default="0", help="Comma-separated GPU IDs")
    parser.add_argument("--seed", default=100_000_000, type=int)
    parser.add_argument("--inv-cov-seed", default=200_000_000, type=int)
    parser.add_argument(
        "--generalization-split", choices=("seen", "unseen", "all"), default="unseen"
    )
    parser.add_argument("--channels", default=",".join(CHANNELS))
    parser.add_argument("--episodes-per-process", type=int, default=0)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--keep-going", action="store_true")
    args, overrides = parser.parse_known_args()
    channels = args.channels.split(",")
    if any(channel not in CHANNELS for channel in channels) or len(
        set(channels)
    ) != len(channels):
        parser.error(f"Expected unique channels from {CHANNELS}, got {channels}")
    try:
        args.gpu_ids = parse_gpu_ids(args.gpu_id)
    except ValueError as exc:
        parser.error(str(exc))
    if (
        args.num_episodes <= 0
        or args.num_envs <= 0
        or (args.episodes_per_process is not None and args.episodes_per_process < 0)
    ):
        parser.error(
            "num-episodes and num-envs must be positive; episodes-per-process nonnegative"
        )
    needs_anchor_dir = any(channel != "inv_cov" for channel in channels)
    if needs_anchor_dir and (args.anchor_dir is None or not args.anchor_dir.is_dir()):
        parser.error(
            "Set --anchor-dir or BENCH2DEX_ANCHOR_DIR to the official replay anchor directory"
        )
    if args.anchor_dir is not None and not args.anchor_dir.is_dir():
        parser.error(f"Bench2Dex anchor directory does not exist: {args.anchor_dir}")
    source = os.environ.get("BENCH2DEX_PATH")
    if not source:
        parser.error("Set BENCH2DEX_PATH to the Bench2Dex checkout")
    repo = Path(__file__).resolve().parents[2]
    output = (
        args.output_root
        or repo
        / "logs/bench2dex_four_channels"
        / args.config_name
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    failed = False
    with (output / "success_rates.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(
            [
                "channel",
                "status",
                "episodes",
                "successes",
                "success_rate",
                "success_percent",
                "output_dir",
            ]
        )
        for channel in channels:
            channel_dir = output / channel
            status, summary = evaluate_channel(
                repo, args, channel, output, env, overrides, Path(source).resolve()
            )
            raw_metadata = (
                summary.get("metadata") if isinstance(summary, dict) else None
            )
            metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
            core_metrics = (
                summary.get("core_metrics") if isinstance(summary, dict) else None
            )
            completion = (
                core_metrics.get("completion")
                if isinstance(core_metrics, dict)
                else None
            )
            rate = (
                completion.get("success_rate") if isinstance(completion, dict) else None
            )
            episodes = metadata.get("n_episodes")
            successes = metadata.get("successes")
            writer.writerow(
                [
                    channel,
                    status,
                    episodes if episodes is not None else "-",
                    successes if successes is not None else "-",
                    f"{rate:.6f}" if rate is not None else "-",
                    f"{rate * 100:.2f}%" if rate is not None else "-",
                    str(channel_dir),
                ]
            )
            stream.flush()
            if status == "failed":
                failed = True
                if not args.keep_going:
                    break
    logger.info(f"Bench2Dex channel summary: {output / 'success_rates.tsv'}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

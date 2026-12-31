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

"""Write RPent episode tasks from native states, seed tables, or task catalogs."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

EPISODE_SUITES = ("libero_goal", "libero_spatial", "libero_object")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_ROBOPAINT_STAGE_DIRS = {"stage1": 1, "stage2": 2, "stage3": 3}


def state_digest(state) -> str:
    """Hash a native state's dtype, shape and exact values."""
    import numpy as np

    array = np.ascontiguousarray(state)
    return hashlib.sha256(
        str((array.dtype.str, array.shape)).encode() + array.tobytes()
    ).hexdigest()


def unique_states(states) -> list[dict]:
    """Keep original native state IDs, deduplicated within their task."""
    seen, result = set(), []
    for state_id, state in enumerate(states):
        digest = state_digest(state)
        if digest not in seen:
            result.append({"init_state_id": state_id, "state_sha256": digest})
            seen.add(digest)
    return result


def _extract_bddl_language(bddl_path: str, default_language: str) -> str:
    """Match RPent's LIBERO-PRO instructions, which can differ from file names."""
    try:
        text = Path(bddl_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return default_language
    match = re.search(r"\(:language\s+([^\n\r)]+)\)", text)
    if match is None:
        return default_language
    return " ".join(match.group(1).split()) or default_language


def write_libero_tasks(args: argparse.Namespace) -> None:
    """Write the complete native training pool or a fixed regression panel."""
    if args.libero_config_path is not None:
        os.environ["LIBERO_CONFIG_PATH"] = str(args.libero_config_path)
    os.environ["LIBERO_TYPE"] = args.libero_type
    if args.libero_type == "pro":
        from liberopro.liberopro import benchmark
    else:
        from libero.libero import benchmark
    rows, tasks = [], []
    for suite in args.suites:
        bench = benchmark.get_benchmark(suite)()
        for task in range(bench.n_tasks):
            states = bench.get_task_init_states(task)
            available = unique_states(states)
            selected = available
            if args.seeds != "all":
                seeds = parse_seeds(args.seeds)
                if any(seed >= len(states) for seed in seeds):
                    raise ValueError(
                        f"{suite}/t{task} has only {len(states)} native states."
                    )
                selected = [
                    {"init_state_id": seed, "state_sha256": state_digest(states[seed])}
                    for seed in seeds
                ]
            tasks.append(
                {
                    "suite": suite,
                    "task": task,
                    "native_count": len(states),
                    "unique_states": available,
                }
            )
            prompt = bench.get_task(task).language
            if args.libero_type == "pro":
                prompt = _extract_bddl_language(
                    bench.get_task_bddl_file_path(task), prompt
                )
            for entry in selected:
                answer = {
                    "environment": "libero",
                    "suite": suite,
                    "task": task,
                    "seed": entry["init_state_id"],
                    "init_state_id": entry["init_state_id"],
                }
                rows.append(
                    {
                        "prompt": prompt,
                        "answer": json.dumps(answer, sort_keys=True),
                        "query_id": f"{suite}-t{task}-state{entry['init_state_id']}",
                    }
                )
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {
            "libero_type": args.libero_type,
            "suites": args.suites,
            "tasks": tasks,
            "seeds": args.seeds,
            "eval_is_training_pool_regression": True,
        },
    )


def write_robotwin_tasks(args: argparse.Namespace) -> None:
    """Convert the RPent task/seed table to one episode task per scene."""
    seed_table = json.loads(args.robotwin_seeds.read_text(encoding="utf-8"))
    task_config = seed_table["task_config"]
    rows = []
    for task, entries in seed_table["tasks"].items():
        for entry in entries:
            seed = entry["seed"]
            answer = {
                "environment": "robotwin",
                "task_name": task,
                "task_config": task_config,
                "seed": seed,
            }
            if "fallback_seeds" in entry:
                answer["fallback_seeds"] = entry["fallback_seeds"]
            rows.append(
                {
                    "query_id": f"{task_config}-{task}-{seed}",
                    "prompt": entry["task_language"],
                    "answer": json.dumps(answer, sort_keys=True),
                }
            )
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {"task_config": task_config, "source": args.robotwin_seeds.name},
    )


def write_metaworld_tasks(args: argparse.Namespace) -> None:
    """Replay native MT1 indices once per task and partition them by ML45 split."""
    from metaworld import MT1
    from robots.rl.envs.metaworld import initial_scene

    seeds = list(range(50)) if args.seeds == "all" else parse_seeds(args.seeds)
    if any(seed >= 50 for seed in seeds):
        raise ValueError("MetaWorld task indices must be in [0, 49]")
    config = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "rlinf/envs/sim/metaworld/metaworld_config.json"
        ).read_text(encoding="utf-8")
    )
    descriptions = config["TASK_DESCRIPTIONS"]
    pools = {
        "mt50": sorted(descriptions),
        "ml45-train": sorted(config["ML45"]["train"]),
        "ml45-ood": sorted(config["ML45"]["test"]),
    }
    rows = {}
    for name in pools["mt50"]:
        benchmark = MT1(name, seed=0)
        rows[name] = []
        for seed in seeds:
            env, identity = initial_scene(name, seed, benchmark)
            env.close()
            task = {
                "environment": "metaworld",
                "task_name": name,
                "seed": seed,
                "init_state_id": seed,
                "task_index": seed,
            }
            rows[name].append(
                {
                    "query_id": f"metaworld-{name}-s{seed}",
                    "prompt": descriptions[name],
                    "answer": json.dumps(task, sort_keys=True),
                    "initial_state": identity,
                }
            )
    for split, names in pools.items():
        write_task_pool(
            args.output_dir,
            split,
            [row for name in names for row in rows[name]],
            {"environment": "metaworld", "seeds": seeds},
        )


def write_robolab_tasks(args: argparse.Namespace) -> None:
    """Expand the RPent RoboLab catalog into one episode task per task and seed."""
    source = args.robolab_catalog
    raw_catalog = source.read_bytes()
    catalog = json.loads(raw_catalog)
    tasks = catalog["tasks"]
    if not isinstance(tasks, dict) or not tasks or catalog["task_count"] != len(tasks):
        raise ValueError("RoboLab catalog task_count must match a nonempty task map.")
    seeds = parse_seeds(args.seeds)

    rows = []
    for task_name, entry in sorted(tasks.items()):
        instruction = entry.get("instruction") if isinstance(entry, dict) else None
        if (
            not task_name.strip()
            or not isinstance(instruction, str)
            or not instruction.strip()
        ):
            raise ValueError(
                f"RoboLab task {task_name!r} requires a name and instruction."
            )
        for seed in seeds:
            answer = {"environment": "robolab", "task_name": task_name, "seed": seed}
            rows.append(
                {
                    "query_id": f"robolab-{task_name}-seed{seed}",
                    "prompt": instruction,
                    "answer": json.dumps(answer, sort_keys=True),
                }
            )
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {
            "environment": "robolab",
            "source": source.name,
            "source_revision": catalog["source_revision"],
            "source_metadata_sha256": catalog["source_metadata_sha256"],
            "catalog_sha256": hashlib.sha256(raw_catalog).hexdigest(),
            "task_count": len(tasks),
            "seeds": seeds,
        },
    )


def write_maniskill_tasks(args: argparse.Namespace) -> None:
    """Expand the ManiSkill task descriptions over the requested seeds."""
    source = args.maniskill_catalog
    raw = source.read_bytes()
    catalog = json.loads(raw)
    tasks = catalog.get("tasks") if isinstance(catalog, dict) else None
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("ManiSkill catalog requires a nonempty tasks map.")
    seeds = parse_seeds(args.seeds)
    rows = []
    for name, prompt in sorted(tasks.items()):
        if not (name.strip() and isinstance(prompt, str) and prompt.strip()):
            raise ValueError(
                f"maniskill task {name!r} requires a name and instruction."
            )
        for seed in seeds:
            task = {"environment": "maniskill", "task_name": name, "seed": seed}
            rows.append(
                {
                    "query_id": f"maniskill-{name}-seed{seed}",
                    "prompt": prompt,
                    "answer": json.dumps(task, sort_keys=True),
                }
            )
    manifest = {
        "environment": "maniskill",
        "source": source.name,
        "catalog_sha256": hashlib.sha256(raw).hexdigest(),
        "task_count": len(tasks),
        "seeds": seeds,
    }
    write_task_pool(args.output_dir, args.split, rows, manifest)


def write_robodojo_tasks(args: argparse.Namespace) -> None:
    """Expand RoboDojo task names across official seeds (0..2) and layouts (0..19)."""
    source = args.robodojo_tasks
    if source.is_dir():
        task_names = sorted(p.stem for p in source.glob("*.yml") if p.stem != "_task")
    else:
        raw = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            task_names = sorted(raw.get("tasks") or raw.keys())
        elif isinstance(raw, list):
            task_names = sorted(str(x) for x in raw)
        else:
            raise ValueError(f"Unsupported RoboDojo task list format in {source}")
    if not task_names:
        raise ValueError(f"No RoboDojo tasks found in {source}")
    seeds = parse_seeds(args.seeds) if args.seeds != "all" else [0, 1, 2]
    if any(s not in (0, 1, 2) for s in seeds):
        raise ValueError(
            f"RoboDojo official layout groups require seeds in {{0, 1, 2}}, got {seeds}"
        )
    layouts = parse_seeds(args.layouts)
    if any(not (0 <= lay <= 19) for lay in layouts):
        raise ValueError(f"RoboDojo layouts must be in [0, 19], got {layouts}")
    env_cfg_type = str(args.robodojo_env_cfg_type)
    rows = []
    # The released training split groups tasks by seed before shuffling.
    for seed in seeds:
        for task_name in task_names:
            pretty = task_name.replace("_", " ")
            for layout in layouts:
                answer = {
                    "environment": "robodojo",
                    "task_name": task_name,
                    "env_cfg_type": env_cfg_type,
                    "seed": seed,
                    "layout": layout,
                }
                rows.append(
                    {
                        "query_id": f"robodojo-{task_name}-s{seed}-l{layout}",
                        "prompt": f"Complete the tabletop manipulation task: {pretty}.",
                        "answer": json.dumps(answer, sort_keys=True),
                    }
                )
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {
            "environment": "robodojo",
            "env_cfg_type": env_cfg_type,
            "task_count": len(task_names),
            "seeds": seeds,
            "layouts": layouts,
        },
    )


def _robopaint_image(task: dict, path_key: str, digest_key: str) -> tuple[str, str]:
    path = task.get(path_key)
    digest = task.get(digest_key)
    if (
        not isinstance(path, str)
        or "\\" in path
        or ":" in path
        or "\0" in path
        or any(part in {"", ".", ".."} for part in path.split("/"))
    ):
        raise ValueError(f"{path_key} must be a relative POSIX path within the dataset")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise ValueError(f"{digest_key} must be a SHA-256 digest")
    return path, digest.lower()


def _robopaint_catalog_task(task: dict) -> tuple[str, dict]:
    if (
        not isinstance(task, dict)
        or task.get("environment", "robopaint") != "robopaint"
    ):
        raise ValueError("Expected a RoboPaint task object")
    metadata = {}
    for key in ("task_name", "goal", "dataset_version"):
        value = task.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty string")
        metadata[key] = value
    seed = task.get("seed", 107)
    budget = task.get("max_steps_per_attempt", 32)
    attempts = task.get("max_attempts", 1)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if (
        type(attempts) is not int
        or attempts != 1
        or type(budget) is not int
        or not 1 <= budget <= 96
    ):
        raise ValueError("RoboPaint requires one attempt with 1 to 96 native steps")
    reference, digest = _robopaint_image(task, "reference_image", "reference_sha256")
    inferred_stage = _ROBOPAINT_STAGE_DIRS.get(reference.partition("/")[0])
    stage = task.get("stage", inferred_stage)
    if stage is not None and (type(stage) is not int or stage not in (1, 2, 3)):
        raise ValueError("stage must be 1, 2, or 3")
    if inferred_stage is not None and stage != inferred_stage:
        raise ValueError(f"stage {stage} does not match path {reference!r}")
    normalized = {
        "environment": "robopaint",
        **metadata,
        "seed": seed,
        "max_attempts": attempts,
        "max_steps_per_attempt": budget,
        "reference_image": reference,
        "reference_sha256": digest,
    }
    if stage is not None:
        normalized["stage"] = stage
    has_mask = (
        task.get("subject_mask") is not None
        or task.get("subject_mask_sha256") is not None
    )
    if stage in (1, 3) and has_mask:
        raise ValueError(f"Stage {stage} does not use a subject mask")
    if stage == 2 or has_mask:
        mask, mask_digest = _robopaint_image(
            task, "subject_mask", "subject_mask_sha256"
        )
        normalized.update(subject_mask=mask, subject_mask_sha256=mask_digest)
    query_id = (
        f"robopaint:{metadata['dataset_version']}:{metadata['task_name']}:seed{seed}"
    )
    return query_id, normalized


def write_robopaint_tasks(args: argparse.Namespace) -> None:
    """Convert a catalog into ReasoningDataset rows using manifest metadata only."""
    source = args.robopaint_catalog
    raw = source.read_bytes()
    rows, versions, query_ids = [], set(), set()
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            query_id, task = _robopaint_catalog_task(json.loads(line))
            if (
                args.robopaint_stage is not None
                and task.get("stage") != args.robopaint_stage
            ):
                continue
            if query_id in query_ids:
                raise ValueError(f"duplicate task identity {query_id}")
        except ValueError as exc:
            raise ValueError(f"{source}:{number}: {exc}") from exc
        query_ids.add(query_id)
        versions.add(task["dataset_version"])
        rows.append(
            {
                "query_id": query_id,
                "prompt": task["goal"],
                "answer": json.dumps(task, sort_keys=True),
            }
        )
    if not rows:
        raise ValueError(f"{source} contains no RoboPaint tasks")
    write_task_pool(
        args.output_dir,
        args.split,
        rows,
        {
            "environment": "robopaint",
            "source": source.name,
            "catalog_sha256": hashlib.sha256(raw).hexdigest(),
            "task_count": len(rows),
            "dataset_versions": sorted(versions),
        },
    )


def write_task_pool(
    output_dir: Path, split: str, rows: list[dict], manifest: dict
) -> None:
    """Write the task pool and its content digest."""
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{split}.jsonl").write_bytes(payload)
    manifest["files"] = {
        split: {"rows": len(rows), "sha256": hashlib.sha256(payload).hexdigest()}
    }
    (output_dir / f"{split}-manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def parse_seeds(value: str) -> list[int]:
    """Parse nonnegative seed IDs and inclusive ranges without duplicates."""
    seeds = set()
    for part in value.split(","):
        bounds = part.strip().split("-")
        if len(bounds) not in (1, 2) or not all(item.isdecimal() for item in bounds):
            raise ValueError(f"Expected nonnegative seeds/ranges, got {part!r}.")
        first, last = int(bounds[0]), int(bounds[-1])
        if last < first:
            raise ValueError(f"Seed range ends before it starts: {part!r}.")
        seeds.update(range(first, last + 1))
    return sorted(seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--libero-type", choices=("standard", "pro"), default="pro")
    parser.add_argument("--libero-config-path", type=Path)
    parser.add_argument(
        "--suites", nargs="+", default=EPISODE_SUITES, help="LIBERO suite names"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--metaworld", action="store_true", help="Prepare MT50 and ML45 pools"
    )
    mode.add_argument(
        "--robotwin-seeds", type=Path, help="RPent RoboTwin task/seed table"
    )
    mode.add_argument(
        "--maniskill",
        action="store_const",
        dest="maniskill_catalog",
        const=Path(__file__).resolve().parents[3]
        / "rlinf/envs/sim/maniskill/maniskill_tasks.json",
        help="Prepare the default RGB-D ManiSkill tasks",
    )
    mode.add_argument(
        "--maniskill-catalog",
        type=Path,
        help="Prepare ManiSkill tasks from the given JSON catalog",
    )
    mode.add_argument("--robolab-catalog", type=Path, help="RPent RoboLab task catalog")
    mode.add_argument(
        "--robodojo",
        dest="robodojo_tasks",
        type=Path,
        help="RoboDojo task config dir (task/RoboDojo/config) or JSON task list",
    )
    mode.add_argument(
        "--libero-10",
        action="store_true",
        help="Write LIBERO-Long training tasks to libero_10.jsonl for Stage 2",
    )
    mode.add_argument(
        "--robopaint-catalog", type=Path, help="RPent RoboPaint JSONL catalog"
    )
    parser.add_argument(
        "--robopaint-stage",
        type=int,
        choices=(1, 2, 3),
        help="Select one tier from a combined RoboPaint catalog",
    )
    parser.add_argument(
        "--layouts",
        default="0-19",
        help="RoboDojo layout indices or ranges within each seed (0-19)",
    )
    parser.add_argument(
        "--robodojo-env-cfg-type",
        default="arx_x5",
        help="RoboDojo embodiment config type (default: arx_x5)",
    )
    parser.add_argument(
        "--seeds", default="all", help="Native seeds or ranges, e.g. 0-1"
    )
    parser.add_argument(
        "--split", choices=("train", "dev", "test", "eval"), default="train"
    )
    args = parser.parse_args()
    if args.robopaint_stage is not None and args.robopaint_catalog is None:
        parser.error("--robopaint-stage requires --robopaint-catalog")
    if args.metaworld:
        write_metaworld_tasks(args)
    elif args.robolab_catalog is not None:
        if args.seeds == "all":
            parser.error(
                "RoboLab requires explicit --seeds (for example, --seeds 0-2)."
            )
        write_robolab_tasks(args)
    elif args.robodojo_tasks is not None:
        write_robodojo_tasks(args)
    elif args.maniskill_catalog:
        if args.seeds == "all":
            parser.error(
                "ManiSkill requires explicit --seeds (for example, --seeds 0-2)."
            )
        write_maniskill_tasks(args)
    elif args.robotwin_seeds is not None:
        write_robotwin_tasks(args)
    elif args.robopaint_catalog is not None:
        try:
            write_robopaint_tasks(args)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    else:
        if args.libero_10:
            args.suites = ("libero_10",)
            if args.split == "train":
                args.split = "libero_10"
        write_libero_tasks(args)


if __name__ == "__main__":
    main()

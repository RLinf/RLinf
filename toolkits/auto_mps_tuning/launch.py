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

"""Launch single-node RLinf training with explicit or auto-tuned MPS quotas."""

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

from hydra._internal.grammar.utils import escape_special_characters

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rlinf.scheduler.hardware.accelerators.nvidia_mps import MPSConfig
from rlinf.utils.logging import get_logger
from toolkits.auto_mps_tuning.mps import (
    check_mps_prerequisites,
    disabled_mps_environment,
    handle_signals,
    mps_daemon,
    run_child,
)


def _parse_quotas(values: Sequence[str]) -> dict[str, int]:
    groups = {}
    for value in values:
        name, _, cap = value.partition("=")
        name = name.strip()
        if not name or not cap.strip().isdecimal():
            raise ValueError(f"Expected --quota GROUP=PERCENT, got {value!r}")
        if name in groups:
            raise ValueError(f"Duplicate --quota for worker group {name!r}")
        groups[name] = int(cap)
    return groups


def _launch_settings(
    args: argparse.Namespace,
) -> tuple[int | None, dict[str, int], list[int] | None]:
    """Resolve pipeline depth, worker quotas, and GPU indices before starting MPS."""
    if args.recommendation is None:
        stages, indices = None, None
        options = {"worker_groups": _parse_quotas(args.quota)}
    else:
        data = json.loads(args.recommendation.read_text())
        if not isinstance(data, dict) or not isinstance(
            data.get("recommended_mps"), dict
        ):
            raise ValueError("Expected a recommendation with a recommended_mps object")
        stages = data.get("recommended_pipeline_stage_num")
        if type(stages) is not int or stages < 1:
            raise ValueError(
                "recommended_pipeline_stage_num must be a positive integer"
            )
        options = data["recommended_mps"]
        indices = data.get("gpu_indices")

    # The saved pipe is for manual attachment. The launcher always owns a fresh pipe.
    mps = MPSConfig.parse({**options, "pipe_directory": tempfile.gettempdir()})
    if mps is None:
        return stages, {}, None
    if args.gpus is not None:
        indices = [int(index) for index in args.gpus.split(",")]
    if indices is not None and (
        not isinstance(indices, list)
        or not indices
        or any(type(i) is not int or i < 0 for i in indices)
    ):
        raise ValueError("gpu_indices must be a non-empty list of physical GPU indices")
    return stages, mps.worker_groups, indices


def main(argv: Sequence[str] | None = None) -> int:
    """Apply MPS settings as Hydra overrides and return the training exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage=(
            "%(prog)s (--quota GROUP=PERCENT ... | --recommendation FILE) "
            "[--gpus 0,1] -- rlinf train RECIPE ..."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--quota",
        action="append",
        metavar="GROUP=PERCENT",
        help="Set a worker group's thread limit (1-100). Repeat for each group.",
    )
    source.add_argument(
        "--recommendation",
        type=Path,
        metavar="FILE",
        help="Use the pipeline depth and MPS settings from recommendation.json.",
    )
    parser.add_argument(
        "--gpus",
        help="Physical GPUs for MPS, e.g. 0,2 (default: tuned GPUs if recorded, otherwise all)",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("Specify a training command after --")
    try:
        stages, quotas, indices = _launch_settings(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    environment = disabled_mps_environment(args.recommendation or Path.cwd())
    environment["RAY_ADDRESS"] = "local"
    daemon = (
        mps_daemon(None, check_mps_prerequisites(indices)) if quotas else nullcontext()
    )
    with handle_signals(), daemon as service:
        options = "{enabled:false}"
        if service:
            pipe = service["CUDA_MPS_PIPE_DIRECTORY"]
            groups = ",".join(
                f"{escape_special_characters(name)}:{cap}"
                for name, cap in quotas.items()
            )
            options = (
                f"{{enabled:true,pipe_directory:{json.dumps(pipe)},"
                f"worker_groups:{{{groups}}}}}"
            )
        # Clear first: Hydra merges mappings and cannot merge a map into a list.
        overrides = ["++cluster.mps=null", f"++cluster.mps={options}"]
        if stages is not None:
            overrides.append(f"++rollout.pipeline_stage_num={stages}")
        get_logger().info(f"Applying MPS overrides: {' '.join(overrides)}")
        code = run_child([*command, *overrides], environment)
        return code if code >= 0 else 128 - code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)

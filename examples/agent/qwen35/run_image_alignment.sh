#!/usr/bin/env bash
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

set -euo pipefail

if [ $# -eq 0 ] || [[ "$1" == *=* ]] || [[ "$1" == +* ]] || [[ "$1" == ~* ]] || [[ "$1" == -* ]]; then
    CONFIG_NAME="image_alignment"
else
    CONFIG_NAME=$1
    shift
fi

model_raw=""
actor_explicit=0
actor_placement=""
forwarded_args=()
for arg in "$@"; do
    case "$arg" in
        rollout.model.model_path=*)
            model_raw=${arg#rollout.model.model_path=}
            forwarded_args+=("$arg")
            ;;
        cluster.component_placement.actor=*)
            actor_explicit=1
            actor_placement=${arg#cluster.component_placement.actor=}
            ;;
        *)
            forwarded_args+=("$arg")
            ;;
    esac
done
if [[ -z "$model_raw" ]]; then
    echo "usage: bash examples/agent/qwen35/run_image_alignment.sh [CONFIG_NAME] rollout.model.model_path=/path/to/Qwen3.5-4B [hydra overrides...]" >&2
    exit 2
fi

read -r rollout_only check_gpu update_cuda actor_override < <(
    python - "$actor_explicit" "$actor_placement" "${CUDA_VISIBLE_DEVICES:-}" <<'PY'
import sys


def parse_spec(raw: str) -> list[int]:
    gpus: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty GPU token in {raw!r}.")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not all(b.strip().isdigit() for b in bounds):
                raise ValueError(f"Expected a-b GPU range, got {token!r}.")
            start, end = int(bounds[0]), int(bounds[1])
            if end < start:
                raise ValueError(f"Expected ascending GPU range, got {token!r}.")
            gpus.extend(range(start, end + 1))
        else:
            if not token.isdigit():
                raise ValueError(f"Expected integer GPU index, got {token!r}.")
            gpus.append(int(token))
    if len(set(gpus)) != len(gpus):
        raise ValueError(f"Duplicate GPU indices in {raw!r}.")
    return gpus


actor_explicit = sys.argv[1] == "1"
actor_raw = sys.argv[2]
visible_raw = sys.argv[3].strip()

try:
    env_gpus = [int(v.strip()) for v in visible_raw.split(",") if v.strip()] if visible_raw else []
except ValueError:
    print(f"Expected integer GPU indices in CUDA_VISIBLE_DEVICES, got {visible_raw!r}.", file=sys.stderr)
    raise SystemExit(2)
if visible_raw and (any(g < 0 for g in env_gpus) or len(set(env_gpus)) != len(env_gpus)):
    print(f"Expected unique non-negative GPU indices in CUDA_VISIBLE_DEVICES, got {visible_raw!r}.", file=sys.stderr)
    raise SystemExit(2)

if actor_explicit:
    try:
        req = parse_spec(actor_raw)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
    if len(req) not in (1, 2, 8):
        print(f"Expected 1, 2, or 8 GPUs in cluster.component_placement.actor, got {actor_raw!r}.", file=sys.stderr)
        raise SystemExit(2)
    if env_gpus:
        if all(g in env_gpus for g in req):
            selected = req
        elif all(0 <= idx < len(env_gpus) for idx in req):
            selected = [env_gpus[idx] for idx in req]
        else:
            print(
                f"cluster.component_placement.actor={actor_raw!r} does not fit "
                f"CUDA_VISIBLE_DEVICES={visible_raw!r}.",
                file=sys.stderr,
            )
            raise SystemExit(2)
    else:
        selected = req
elif env_gpus:
    if len(env_gpus) in (1, 2, 8):
        selected = env_gpus
    else:
        selected = env_gpus[:2]
else:
    selected = []

if len(selected) == 1:
    print(f"1 {selected[0]} - -")
elif selected:
    cuda_list = ",".join(str(g) for g in selected)
    if selected == list(range(selected[0], selected[-1] + 1)):
        actor_norm = f"{selected[0]}-{selected[-1]}"
    else:
        actor_norm = f"0-{len(selected) - 1}"
    print(f"0 {selected[0]} {cuda_list} {actor_norm}")
else:
    print("0 0 - -")
PY
)

model=$(python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$model_raw")
example_dir=$(cd "$(dirname "$0")" && pwd)
repo_dir=$(cd "$example_dir/../../.." && pwd)
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
run_dir=$(mktemp -d)
trap 'rm -rf -- "$run_dir"' EXIT
export RAY_TMPDIR="$run_dir"
# Keep this single-node example off other Ray clusters on the host.
export RAY_ADDRESS=local
if [[ $rollout_only -eq 1 ]]; then
    CUDA_VISIBLE_DEVICES="$check_gpu" python "$example_dir/check_image_alignment.py" --model "$model"
    exit 0
fi
CUDA_VISIBLE_DEVICES="$check_gpu" python "$example_dir/check_image_alignment.py" --model "$model" --rows "$run_dir/rows.pt"
update_args=(--config-name "$CONFIG_NAME" --rows "$run_dir/rows.pt")
extra_overrides=()
if [[ "$actor_override" != "-" ]]; then
    extra_overrides=("cluster.component_placement.actor=$actor_override")
fi
for role in actor critic; do
    if [[ "$update_cuda" != "-" ]]; then
        CUDA_VISIBLE_DEVICES="$update_cuda" CUDA_DEVICE_MAX_CONNECTIONS=1 \
            python "$example_dir/update_check.py" "${update_args[@]}" --role "$role" ${forwarded_args[@]+"${forwarded_args[@]}"} ${extra_overrides[@]+"${extra_overrides[@]}"} "rollout.model.model_path=$model"
    else
        CUDA_DEVICE_MAX_CONNECTIONS=1 \
            python "$example_dir/update_check.py" "${update_args[@]}" --role "$role" ${forwarded_args[@]+"${forwarded_args[@]}"} ${extra_overrides[@]+"${extra_overrides[@]}"} "rollout.model.model_path=$model"
    fi
done

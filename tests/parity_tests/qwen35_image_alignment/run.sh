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
    CONFIG_NAME=${1%.yaml}
    shift
fi

model_raw=""
has_actor_override=0
forwarded_args=()
for arg in "$@"; do
    case "$arg" in
        rollout.model.model_path=*)
            model_raw=${arg#rollout.model.model_path=}
            ;;
        cluster.component_placement.actor=*)
            has_actor_override=1
            forwarded_args+=("$arg")
            ;;
        *)
            forwarded_args+=("$arg")
            ;;
    esac
done
test_dir=$(cd "$(dirname "$0")" && pwd)
repo_dir=$(cd "$test_dir/../../.." && pwd)
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "$model_raw" ]]; then
    model_raw=$(python -c 'import sys, yaml; cfg = yaml.safe_load(open(sys.argv[1])); print((cfg.get("rollout") or {}).get("model", {}).get("model_path") or "")' "$test_dir/${CONFIG_NAME}.yaml")
fi
if [[ -z "$model_raw" ]]; then
    echo "usage: bash tests/parity_tests/qwen35_image_alignment/run.sh [CONFIG_NAME] rollout.model.model_path=/path/to/Qwen3.5-4B [hydra overrides...]" >&2
    exit 2
fi

model=$(python -c 'from pathlib import Path; import sys; p = Path(sys.argv[1]).expanduser(); print(p.resolve() if p.exists() else sys.argv[1])' "$model_raw")
run_dir=$(mktemp -d)
trap 'rm -rf -- "$run_dir"' EXIT
export RAY_TMPDIR="$run_dir"
# Keep this single-node check off other Ray clusters on the host.
export RAY_ADDRESS=local

first_gpu="0"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES// /}"
    first_gpu="${gpus[0]}"
    if [[ ${#gpus[@]} -eq 1 ]]; then
        CUDA_VISIBLE_DEVICES="$first_gpu" python "$test_dir/check_image_alignment.py" --model "$model"
        echo "1 GPU visible (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES): rollout-only alignment check passed; skipping 2-GPU actor/critic updates."
        exit 0
    fi
    if [[ $has_actor_override -eq 0 && ${#gpus[@]} -ne 2 && ${#gpus[@]} -ne 8 ]]; then
        export CUDA_VISIBLE_DEVICES="${gpus[0]},${gpus[1]}"
    fi
fi

CUDA_VISIBLE_DEVICES="$first_gpu" python "$test_dir/check_image_alignment.py" --model "$model" --rows "$run_dir/rows.pt"
for role in actor critic; do
    CUDA_DEVICE_MAX_CONNECTIONS=1 python "$test_dir/update_check.py" \
        --config-name "$CONFIG_NAME" \
        --rows "$run_dir/rows.pt" \
        --role "$role" \
        ${forwarded_args[@]+"${forwarded_args[@]}"} \
        "rollout.model.model_path=$model"
done

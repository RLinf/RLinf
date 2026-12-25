#!/usr/bin/env bash
# Build the training splits in RUA-R1 Table 8 with the matching simulator SDKs.
set -euo pipefail

root="${RPENT_ROOT:?Set RPENT_ROOT to the shared RUA-R1 workspace}"
assets="$root/assets"
data="$root/data"
paint="$assets/robopaint/robopaint-20261202-v2"
prepare="$root/repos/RLinf/examples/agent/rpent/prepare_tasks.py"
python="$root/envs/rl27/bin/python"

check_rows() {
    local count
    count=$(wc -l < "$data/$1")
    if (( count != $2 )); then
        echo "$1: expected $2 rows, found $count. Check the input split." >&2
        exit 1
    fi
    echo "$1: $2 rows"
}

case "${1:-}" in
    stage1)
        mkdir -p "$assets/libero-config"
        "$root/envs/libero/bin/python" "$prepare" --seeds 0-49 \
            --libero-config-path "$assets/libero-config" --output-dir "$data/libero"
        check_rows libero/train.jsonl 1500
        "$python" "$prepare" --robolab-catalog "$root/repos/RPent/robots/robolab/task_catalog.json" \
            --seeds 0-19 --output-dir "$data/robolab"
        check_rows robolab/train.jsonl 2400
        "$python" "$prepare" --maniskill --seeds 0-49 --output-dir "$data/maniskill"
        check_rows maniskill/train.jsonl 1100
        PYTHONPATH="$root/repos/RPent" "$root/envs/metaworld/bin/python" "$prepare" \
            --metaworld --seeds 0-49 --output-dir "$data/metaworld"
        check_rows metaworld/ml45-train.jsonl 2250
        "$python" "$prepare" --robopaint-catalog "$paint/catalog.jsonl" --robopaint-stage 1 \
            --output-dir "$data/robopaint/stage1"
        check_rows robopaint/stage1/train.jsonl 400
        ;;
    stage2)
        "$root/envs/libero/bin/python" "$prepare" --libero-10 --seeds 0-49 \
            --libero-config-path "$assets/libero-config" --output-dir "$data/libero"
        check_rows libero/libero_10.jsonl 500
        "$python" "$prepare" --robopaint-catalog "$paint/catalog.jsonl" --robopaint-stage 2 \
            --output-dir "$data/robopaint/stage2"
        check_rows robopaint/stage2/train.jsonl 500
        "$python" "$prepare" --robotwin-seeds "$assets/robotwin/train_seeds.json" \
            --output-dir "$data/robotwin"
        check_rows robotwin/train.jsonl 2000
        "$python" "$prepare" --robodojo "$assets/robodojo/task/RoboDojo/config" \
            --layouts 0-19 --output-dir "$data/robodojo"
        check_rows robodojo/train.jsonl 3240
        ;;
    *)
        echo "Usage: bash $0 stage1|stage2" >&2
        exit 2
        ;;
esac

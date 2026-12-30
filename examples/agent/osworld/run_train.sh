#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
CONFIG_NAME="${1:-train_qwen3_5_4b_osworld_async}"
shift || true

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export RLINF_NODE_RANK="${RLINF_NODE_RANK:-0}"
export TOKENIZERS_PARALLELISM=false

python "${SCRIPT_DIR}/train_osworld.py" \
  --config-path "${SCRIPT_DIR}/config" \
  --config-name "${CONFIG_NAME}" \
  "$@"

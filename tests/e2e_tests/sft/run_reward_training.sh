#! /bin/bash
set -x

tabs 4

REPO_PATH="${REPO_PATH:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export REPO_PATH

CONFIG="${1%.yaml}"
shift 1 2>/dev/null || true

export PYTHONPATH="${REPO_PATH}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="$(command -v python || command -v python3)"
"${PYTHON_BIN}" -m rlinf.cli train --family reward "${REPO_PATH}/tests/e2e_tests/sft/${CONFIG}.yaml" "$@"

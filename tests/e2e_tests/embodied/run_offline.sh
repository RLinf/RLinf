#! /bin/bash
set -x

tabs 4

# Default REPO_PATH to repo root when not set (e.g. local run)
REPO_PATH="${REPO_PATH:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export REPO_PATH

CONFIG="${1%.yaml}"
if [[ -n "${2:-}" && "${2:-}" != +* && "${2:-}" != *=* && "${2:-}" != -* && "${2:-}" != ~* ]]; then
    BACKEND=$2
    shift 2
else
    BACKEND="egl"
    shift 1 2>/dev/null || true
fi

export MUJOCO_GL=${BACKEND}
export PYOPENGL_PLATFORM=${BACKEND}
export PYTHONPATH="${REPO_PATH}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="$(command -v python || command -v python3)"
"${PYTHON_BIN}" -m rlinf.cli train --family offline_rl --subgroup embodied "${REPO_PATH}/tests/e2e_tests/embodied/${CONFIG}.yaml" "$@"

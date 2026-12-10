#! /bin/bash
set -x

tabs 4

CONFIG=$1

# $2 is a backend only if it's non-empty and not a hydra override, which is
# either "+key=value" or a plain "key=value".
if [[ -n "${2:-}" && "${2:-}" != +* && "${2:-}" != *=* ]]; then
    BACKEND=$2
    SHIFT_COUNT=2
else
    BACKEND="egl"
    SHIFT_COUNT=1
fi
shift "${SHIFT_COUNT}"

export MUJOCO_GL=${BACKEND}
export PYOPENGL_PLATFORM=${BACKEND}
export PYTHONPATH=${REPO_PATH}:${DREAMZERO_PATH}:$PYTHONPATH

exec python "${REPO_PATH}/examples/sft/train_vla_sft.py" \
    --config-path "${REPO_PATH}/tests/e2e_tests/sft" --config-name "${CONFIG}" "$@"

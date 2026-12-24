#!/usr/bin/env bash
set -euo pipefail
ulimit -n 1048576 2>/dev/null || ulimit -n 65536 2>/dev/null || true

ROOT="${RPENT_ROOT:-/path/to/rpent_ppo}"
PYTHON_BIN="${RPENT_PYTHON:-/opt/venv/reason/bin/python}"
MEGATRON_DIR="${MEGATRON_PATH:-/opt/venv/reason/Megatron-LM}"
export PATH="$(dirname "${PYTHON_BIN}"):/usr/local/cuda/bin:${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/usr/local/cuda/compat:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64}"
export PYTHONPATH="${ROOT}/repos/RLinf:${ROOT}/repos/RPent:${MEGATRON_DIR}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export RLINF_TIMEOUT="${RLINF_TIMEOUT:-201600}"

cd "${ROOT}/repos/RLinf"
exec "${PYTHON_BIN}" examples/agent/rpent/train.py "$@"

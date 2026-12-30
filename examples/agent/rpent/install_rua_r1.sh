#!/usr/bin/env bash
# Shared SGLang environment for RUA-R1 training and evaluation.
set -euo pipefail

root="${RPENT_ROOT:?Set RPENT_ROOT to the RUA-R1 workspace}"
mkdir -p "$root"/{envs,models,assets,data,runs,installer}

# Keep the paper checkout intact while using the installer for SGLang 0.5.22.
git -C "$root/repos/RLinf" archive db099b08b85ae928f0be6f2a811c2feed03f4888 requirements pyproject.toml \
    | tar -x -C "$root/installer"
cd "$root/installer"
unset MEGATRON_PATH
UV_TORCH_BACKEND=cu130 bash requirements/install.sh agentic \
    --engine sglang --sglang 0.5.22 --python 3.12 --no-install-rlinf \
    --venv "$root/envs/rl27" "$@"
"$root/envs/rl27/bin/hf" download Qwen/Qwen3.8-27B --local-dir "$root/models/Qwen3.8-27B"

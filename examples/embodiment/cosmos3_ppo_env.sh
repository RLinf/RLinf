#!/usr/bin/env bash

# Source this file from the PPO checkout; no dependencies or weights are installed.
_wam_ppo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
_wam_ppo_venv="${COSMOS3_PPO_VENV:-/mnt/public/rhy/cosmos_dagger/RLinf/.venv}"
if [[ ! -f "$_wam_ppo_venv/bin/activate" ]]; then
    printf 'WAM PPO environment not found: %s\n' "$_wam_ppo_venv" >&2
    return 1
fi
# The shared venv activation hook overwrites GLVND's vendor list.
_wam_ppo_egl_vendors="${__EGL_VENDOR_LIBRARY_FILENAMES:-}"
source "$_wam_ppo_venv/bin/activate"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$VIRTUAL_ENV/system-libs/usr/bin:$VIRTUAL_ENV/system-libs/bin:$PATH"
export PYTHONPATH="$_wam_ppo_root"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/system-libs/usr/lib/x86_64-linux-gnu:$VIRTUAL_ENV/system-libs/lib/x86_64-linux-gnu:$VIRTUAL_ENV/system-libs/usr/lib:$VIRTUAL_ENV/system-libs/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${_wam_ppo_egl_vendors:-$VIRTUAL_ENV/system-libs/usr/share/glvnd/egl_vendor.d/10_nvidia.json:$VIRTUAL_ENV/system-libs/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
unset _wam_ppo_egl_vendors
# Probe the job container before Ray spawns LIBERO. PyOpenGL selects a platform
# at import time, so EGL and the software fallback need separate processes.
if [[ ${MUJOCO_GL:-egl} != osmesa ]] && MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$VIRTUAL_ENV/bin/python" - <<'PY'
import os
import sys

try:
    from mujoco.egl import create_initialized_egl_device_display, egl_ext
    from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager
    from torch.cuda import device_count

    gpu_ids = NvidiaGPUManager.get_visible_devices() or range(device_count())
    if not gpu_ids:
        raise RuntimeError("no visible CUDA devices")
    for gpu in gpu_ids:
        # Use the same CUDA-to-EGL mapping as the environment workers.
        index = NvidiaGPUManager.get_egl_device_id(gpu)
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu if index is None else index)
        display = create_initialized_egl_device_display()
        if not display:
            raise RuntimeError(f"cannot initialize an EGL display for CUDA device {gpu}")
        try:
            if egl_ext.eglQueryString(display, egl_ext.EGL_VENDOR) != b"NVIDIA":
                raise RuntimeError(f"no NVIDIA EGL display for CUDA device {gpu}")
        finally:
            egl_ext.eglTerminate(display)
except Exception as exc:
    sys.exit(f"[Cosmos3 PPO] GPU rendering unavailable: {exc}")
PY
then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    printf '[Cosmos3 PPO] LIBERO renderer: NVIDIA EGL\n'
else
    unset MUJOCO_EGL_DEVICE_ID EGL_DEVICE_ID
    export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
    # LIBERO already runs one simulator per process.
    export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
    if ! "$VIRTUAL_ENV/bin/python" -c 'from mujoco.osmesa import GLContext; ctx = GLContext(16, 16); ctx.make_current(); ctx.free()'; then
        printf '[Cosmos3 PPO] Cannot initialize the OSMesa software renderer.\n' >&2
        return 1
    fi
    printf '[Cosmos3 PPO] LIBERO renderer: OSMesa (CPU)\n'
fi
export ROBOT_PLATFORM=LIBERO
export LIBERO_CONFIG_PATH="$VIRTUAL_ENV/libero_config"
export LIBERO_ASSET_PATH=/mnt/public/rhy/WAM_create/third_party/LIBERO/libero/libero/assets
export LIBERO_ROOT=/mnt/public/rhy/dataset/LIBERO_LeRobot_v3/libero_10
export COSMOS_FRAMEWORK_PATH="$VIRTUAL_ENV/cosmos-framework"
export COSMOS_TRAINING=1
export COSMOS_DEVICE=cuda
export WAN_VAE_PATH=/mnt/public/rhy/dataset/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
export HF_HOME=/mnt/public/rhy/dataset/hf-cache
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export UV_OFFLINE=1
export UV_PYTHON_DOWNLOADS=never
export RAY_ADDRESS=local
export RAY_AUTH_MODE=token
export RAY_TMPDIR=/tmp/rhy_wam_ppo
unset _wam_ppo_root _wam_ppo_venv

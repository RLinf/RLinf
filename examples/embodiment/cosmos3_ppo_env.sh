#!/usr/bin/env bash

# Source this file from the PPO checkout; no dependencies or weights are installed.
_wam_ppo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
_wam_ppo_venv="${COSMOS3_PPO_VENV:-/mnt/public/rhy/cosmos_dagger/RLinf/.venv}"
# The shared venv activation hook overwrites GLVND's vendor list.
_wam_ppo_egl_vendors="${__EGL_VENDOR_LIBRARY_FILENAMES:-}"
source "$_wam_ppo_venv/bin/activate" || return 1

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$VIRTUAL_ENV/system-libs/usr/bin:$VIRTUAL_ENV/system-libs/bin:$PATH"
export PYTHONPATH="$_wam_ppo_root"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/system-libs/usr/lib/x86_64-linux-gnu:$VIRTUAL_ENV/system-libs/lib/x86_64-linux-gnu:$VIRTUAL_ENV/system-libs/usr/lib:$VIRTUAL_ENV/system-libs/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${_wam_ppo_egl_vendors:-$VIRTUAL_ENV/system-libs/usr/share/glvnd/egl_vendor.d/10_nvidia.json:$VIRTUAL_ENV/system-libs/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
unset _wam_ppo_egl_vendors
# Ray captures the renderer when it starts. Use OSMesa when a worker's GPU
# has no usable NVIDIA EGL display.
if [[ ${MUJOCO_GL:-egl} != osmesa ]] && MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$VIRTUAL_ENV/bin/python" - <<'EGL'
import os

from mujoco.egl import create_initialized_egl_device_display, egl_ext
from torch.cuda import device_count

from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager

devices = NvidiaGPUManager.get_visible_devices() or range(device_count())
for device in devices:
    index = NvidiaGPUManager.get_egl_device_id(device)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(device if index is None else index)
    display = create_initialized_egl_device_display()
    if not display:
        raise SystemExit(1)
    vendor = egl_ext.eglQueryString(display, egl_ext.EGL_VENDOR)
    egl_ext.eglTerminate(display)
    if vendor != b"NVIDIA":
        raise SystemExit(1)
raise SystemExit(0 if devices else 1)
EGL
then
    export MUJOCO_GL=egl
else
    unset MUJOCO_EGL_DEVICE_ID EGL_DEVICE_ID
    export MUJOCO_GL=osmesa
    export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
fi
export PYOPENGL_PLATFORM="$MUJOCO_GL"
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
